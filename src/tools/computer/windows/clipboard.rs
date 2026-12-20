//! Text clipboard access for the Windows backend, on the apartment thread.
//!
//! Reads `CF_UNICODETEXT` through `GetClipboardData`, and writes through `GlobalAlloc` and
//! `SetClipboardData`; an empty or missing clipboard reads as `Ok(String::new())` and writing an
//! empty string empties the clipboard. Every path closes the clipboard through [`ClipboardGuard`].

use super::super::core;
use windows::Win32::Foundation::{GlobalFree, HANDLE, HGLOBAL};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard, SetClipboardData,
};
use windows::Win32::System::Memory::{
    GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock,
};
use windows::Win32::System::Ole::CF_UNICODETEXT;

pub(super) fn get() -> anyhow::Result<String> {
    let _guard = ClipboardGuard::open()?;
    // SAFETY: the clipboard is open for the guard's lifetime; the returned handle belongs to the
    // clipboard and is never freed here.
    let Ok(handle) = (unsafe { GetClipboardData(u32::from(CF_UNICODETEXT.0)) }) else {
        return Ok(String::new());
    };
    let memory = HGLOBAL(handle.0);
    // SAFETY: `memory` is the clipboard's global handle; the pointer stays valid until unlocked.
    let pointer = unsafe { GlobalLock(memory) };
    if pointer.is_null() {
        return Ok(String::new());
    }
    // SAFETY: `memory` is a locked global handle; GlobalSize reports its byte length.
    let bytes = unsafe { GlobalSize(memory) };
    // SAFETY: `pointer` is valid for `bytes` bytes and `u16` alignment is that of the global
    // allocation; the slice does not outlive the lock.
    let units = unsafe { std::slice::from_raw_parts(pointer.cast::<u16>(), bytes / 2) };
    let end = units
        .iter()
        .position(|&unit| unit == 0)
        .unwrap_or(units.len());
    let text = String::from_utf16_lossy(&units[..end]);
    // SAFETY: balances the GlobalLock above; FALSE on the last unlock is normal, not an error.
    let _ = unsafe { GlobalUnlock(memory) };
    Ok(text)
}

pub(super) fn set(text: &str) -> anyhow::Result<()> {
    let _guard = ClipboardGuard::open()?;
    if text.is_empty() {
        // SAFETY: the clipboard is open for the guard's lifetime; EmptyClipboard takes no pointers.
        unsafe { EmptyClipboard() }.map_err(|error| failed("empty the clipboard", error))?;
        return Ok(());
    }
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let bytes = units.len() * std::mem::size_of::<u16>();
    // SAFETY: GMEM_MOVEABLE allocates `bytes`; the wrapper rejects a failed allocation.
    let memory = unsafe { GlobalAlloc(GMEM_MOVEABLE, bytes) }
        .map_err(|error| failed("allocate clipboard memory", error))?;
    // SAFETY: `memory` is a live global allocation from above.
    let pointer = unsafe { GlobalLock(memory) };
    if pointer.is_null() {
        // SAFETY: the clipboard has not taken `memory` yet, so this call still owns it.
        let _ = unsafe { GlobalFree(Some(memory)) };
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            "failed to lock clipboard memory",
        ));
    }
    // SAFETY: `pointer` is valid for `units.len()` `u16` values and `units` is a separate live
    // buffer.
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), pointer.cast::<u16>(), units.len());
    }
    // SAFETY: balances the GlobalLock above; FALSE on the last unlock is normal.
    let _ = unsafe { GlobalUnlock(memory) };
    // SAFETY: the clipboard is open for the guard's lifetime; EmptyClipboard takes no pointers.
    if let Err(error) = unsafe { EmptyClipboard() } {
        // SAFETY: the clipboard never received `memory`, so this call still owns it.
        let _ = unsafe { GlobalFree(Some(memory)) };
        return Err(failed("empty the clipboard", error));
    }
    // SAFETY: the clipboard is open and `memory` is a GMEM_MOVEABLE block; on success ownership
    // passes to the system.
    match unsafe { SetClipboardData(u32::from(CF_UNICODETEXT.0), Some(HANDLE(memory.0))) } {
        Ok(_) => Ok(()),
        Err(error) => {
            // SAFETY: the clipboard refused the handle, so ownership stayed with this call.
            let _ = unsafe { GlobalFree(Some(memory)) };
            Err(failed("write the clipboard", error))
        }
    }
}

fn failed(action: &str, error: impl std::fmt::Display) -> anyhow::Error {
    core::taxonomy_error(core::ERR_DEGRADED, format!("failed to {action}: {error}"))
}

/// Holds the clipboard open for the scope of one operation.
struct ClipboardGuard;

impl ClipboardGuard {
    fn open() -> anyhow::Result<Self> {
        // SAFETY: a NULL owner associates the clipboard with the current task; no pointer crosses.
        unsafe { OpenClipboard(None) }.map_err(|error| failed("open the clipboard", error))?;
        Ok(Self)
    }
}

impl Drop for ClipboardGuard {
    fn drop(&mut self) {
        // SAFETY: `open` succeeded and the clipboard was not closed elsewhere.
        let _ = unsafe { CloseClipboard() };
    }
}
