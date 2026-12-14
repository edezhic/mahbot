//! Structured-exception containment for the Windows backend: [`guard`] runs one closure inside the
//! C frame in `seh.c` and reports an exception raised inside it as `Err(code)`.
//!
//! The frame has to be C — Rust cannot catch a structured exception — and owns every fault and C++
//! exception thrown across the boundary. It cannot cover a fault on a driver's own internal thread,
//! a Rust panic (which must reach Rust's own handler), a non-error status code (control flow, not
//! failure) or a stack overflow (whose report would allocate and log).
//!
//! A fourth limit lives in `seh.c`'s own record walk: the filter trusts the offsets a recognized
//! throw record carries, and has no frame of its own to catch a bad one.

use std::ffi::c_void;

// `int mb_seh_guard(void (*body)(void *), void *ctx, unsigned long *code)` from `seh.c`; `unsigned
// long` is 32 bits on Windows, hence `u32`. `C-unwind` on both so a panic keeps unwinding to Rust's
// handler.
unsafe extern "C-unwind" {
    fn mb_seh_guard(
        body: extern "C-unwind" fn(*mut c_void),
        ctx: *mut c_void,
        code: *mut u32,
    ) -> i32;
}

struct Slot<F, T> {
    body: Option<F>,
    out: Option<T>,
}

extern "C-unwind" fn run<F: FnOnce() -> T, T>(ctx: *mut c_void) {
    // SAFETY: `guard` hands over the address of its live `Slot<F, T>`, its only use; the slot
    // outlives it.
    let slot = unsafe { &mut *ctx.cast::<Slot<F, T>>() };
    let body = slot
        .body
        .take()
        .expect("the frame calls the body once, after `guard` filled the slot");
    slot.out = Some(body());
}

/// Run `body` in a structured-exception frame; `Err(code)` is an exception it raised. What it was
/// mutating is unknowable after a catch, so fail the call.
pub(super) fn guard<T, F: FnOnce() -> T>(body: F) -> Result<T, u32> {
    let mut slot = Slot {
        body: Some(body),
        out: None,
    };
    let mut code = 0u32;
    // SAFETY: `seh.c` only calls `run` with the context it was given, the out-parameters are live
    // locals, and `run::<F, T>` has the declared shape.
    let caught =
        unsafe { mb_seh_guard(run::<F, T>, (&raw mut slot).cast::<c_void>(), &raw mut code) };
    if caught == 0 {
        // A returning frame ran the body, and `run` is the only writer of `out`.
        Ok(slot
            .out
            .expect("a returning frame always stored the body's value"))
    } else {
        Err(code)
    }
}

#[cfg(test)]
mod tests {
    use super::guard;

    /// Checked against a real fault: a broken frame kills the process.
    #[test]
    fn a_fault_inside_the_guard_is_caught() {
        // A null read is the cheapest real fault.
        let caught = guard(|| unsafe { std::ptr::read_volatile(std::ptr::null::<u8>()) });
        assert!(caught.is_err(), "the shim must report the fault");
        assert_eq!(guard(|| 42), Ok(42));
    }

    /// A C++ exception raised by foreign code is a failed call, not the end of the process; the
    /// record is hand-built in the MSVC ABI's shape.
    #[cfg(all(target_env = "msvc", target_pointer_width = "64"))]
    #[test]
    fn a_foreign_cpp_exception_becomes_a_fault() {
        #[repr(C)]
        struct ThrowInfo {
            attributes: u32,
            unwind: u32,
            forward_compat: u32,
            catchable_types: u32,
        }
        #[repr(C)]
        struct CatchableTypes {
            count: i32,
            first: u32,
        }
        #[repr(C)]
        struct CatchableType {
            properties: u32,
            descriptor: u32,
        }
        #[repr(C)]
        struct TypeDescriptor {
            vtable: usize,
            spare: usize,
            name: [u8; 11],
        }

        unsafe extern "system" {
            fn RaiseException(code: u32, flags: u32, count: u32, arguments: *const usize);
        }

        let descriptor = TypeDescriptor {
            vtable: 0,
            spare: 0,
            name: *b"foreign_ex\0",
        };
        let mut catchable = CatchableType {
            properties: 0,
            descriptor: 0,
        };
        let mut types = CatchableTypes { count: 1, first: 0 };
        let mut info = ThrowInfo {
            attributes: 0,
            unwind: 0,
            forward_compat: 0,
            catchable_types: 0,
        };
        let thrown = 0x2A_u64;
        let addresses = [
            std::ptr::from_ref(&descriptor).addr(),
            std::ptr::from_ref(&catchable).addr(),
            std::ptr::from_ref(&types).addr(),
            std::ptr::from_ref(&info).addr(),
        ];
        // The image base is the lowest of the fabricated records, so every offset is small.
        let base = addresses.into_iter().min().unwrap();
        let offset = |address: usize| u32::try_from(address - base).unwrap();
        catchable.descriptor = offset(std::ptr::from_ref(&descriptor).addr());
        types.first = offset(std::ptr::from_ref(&catchable).addr());
        info.catchable_types = offset(std::ptr::from_ref(&types).addr());
        let arguments = [
            0x1993_0520usize, // EH_MAGIC_NUMBER1
            std::ptr::from_ref(&thrown).addr(),
            std::ptr::from_ref(&info).addr(),
            base,
        ];
        let caught = guard(|| unsafe { RaiseException(0xE06D_7363, 0, 4, arguments.as_ptr()) });
        assert_eq!(caught.unwrap_err(), 0xE06D_7363);
    }

    /// windows-gnu: one code carries every unwind; libstdc++ stores the class as
    /// `0x474E5543432B2B00`, its tag read as a big-endian integer.
    #[cfg(not(target_env = "msvc"))]
    #[test]
    fn a_foreign_cpp_exception_becomes_a_fault() {
        unsafe extern "system" {
            fn RaiseException(code: u32, flags: u32, count: u32, arguments: *const usize);
        }

        let object: [u64; 1] = [u64::from_be_bytes(*b"GNUCC++\0")];
        let arguments = [object.as_ptr().addr()];
        let caught = guard(|| unsafe { RaiseException(0x2047_4343, 0, 1, arguments.as_ptr()) });
        assert_eq!(caught.unwrap_err(), 0x2047_4343);
    }

    /// A Rust panic must reach Rust's own handler, which containing it would prevent.
    #[test]
    fn a_rust_panic_passes_through_the_frame() {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            guard(|| panic!("raised inside the frame"))
        }));
        assert!(
            caught.is_err(),
            "the panic must reach Rust's handler, not become a fault"
        );
    }
}
