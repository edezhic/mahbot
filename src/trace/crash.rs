//! Death records: what killed the process, where, and what was mapped there.
//!
//! A handler for every signal that ends a process abnormally by default (`abort`, `SIGBUS`,
//! `SIGSEGV`, `SIGILL`, `SIGFPE`, `SIGQUIT`, `SIGTRAP`, `SIGSYS`) writes the fault facts as one
//! complete event *before* doing anything expensive, then hands the expensive part — naming the
//! file behind the address and capturing a backtrace — to a helper thread it waits for under a
//! bound. If the bound passes, the handler writes one event saying the detail could not be
//! produced and lets the signal's ordinary default action happen: a process that hangs instead of
//! dying is worse than one that dies unexplained.
//!
//! The helper thread starts with [`install`] and reads no environment, so a short-lived command
//! line that faults has one too; the two tunables are parsed before any later `set_var`.
//!
//! The handler then chains to whatever handler was installed before it — the runtime's own
//! stack-overflow handler, so its message survives — and finally restores the default disposition
//! and re-raises, so the operating system's own report still happens and the process is reported as
//! killed by that signal. The record carries the original fault address; the system's report may
//! point at the re-raise instead.
//!
//! The handler runs on the alternate signal stack (`SA_ONSTACK`). Rust's standard library installs
//! one for every thread it starts, directly or through a runtime built on it; a thread created by a
//! third-party library without going through `std::thread` may lack one, and that limit is stated
//! in the settings reference.
//!
//! Once the fault facts are written — and again when a signal re-enters the handler — the handler
//! takes whatever is still unread in the output capture's pipe into the file. That is what keeps
//! the runtime's own last words — the stack-overflow report printed by the handler this one chains
//! to, which then aborts — from dying in the pipe. It is best-effort: the same pipe is drained by
//! the capture's reader thread, so a line can be split across two `output` events and the tail can
//! interleave with lines still queued, and whatever the pipe had already delivered is not there.
//!
//! A panic records the moment it happened; a fault names it as its `panic_time` only when it
//! follows within a few seconds, so a contained panic early in the run is not passed off as the
//! panic behind an unrelated fault hours later.
//!
//! Naming the file behind an address is best-effort: Linux reads `/proc/self/maps`, macOS asks
//! `proc_regionfilename`. Where nothing can name the region, or the platform answers nothing, the
//! record says `no known mapping` rather than leaving the reader to guess whether the lookup was
//! attempted.
//!
//! The module is Unix-only. On other platforms [`install`] does nothing.

#[cfg(unix)]
pub use unix::install;
#[cfg(not(unix))]
pub fn install(_root: Option<std::path::PathBuf>) {}

/// Record the wall-clock time a panic recorded, so a crash record can name it. A no-op where no
/// death records are produced.
pub(crate) fn record_panic_time(secs: i64, nanos: u32) {
    #[cfg(unix)]
    unix::record_panic_time(secs, nanos);
    #[cfg(not(unix))]
    let _ = (secs, nanos);
}

#[cfg(unix)]
mod unix {
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::sync::Once;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};

    use crate::trace::Event;

    /// Signals that end a process abnormally by default. The ones the product deliberately ignores
    /// (`SIGHUP`, `SIGTSTP`, `SIGTTIN`, `SIGTTOU`) are not here. One table, so a signal cannot be
    /// installed, named and described differently in three places.
    struct Signal {
        number: i32,
        /// The word the crash event's header carries.
        name: &'static str,
        /// The human reading the body gives it.
        text: &'static str,
        /// Whether this signal can carry a fault address at all.
        carries_address: bool,
    }

    const SIGNALS: [Signal; 8] = [
        Signal {
            number: libc::SIGABRT,
            name: "SIGABRT",
            text: "abort",
            carries_address: false,
        },
        Signal {
            number: libc::SIGBUS,
            name: "SIGBUS",
            text: "bus error",
            carries_address: true,
        },
        Signal {
            number: libc::SIGSEGV,
            name: "SIGSEGV",
            text: "segmentation fault",
            carries_address: true,
        },
        Signal {
            number: libc::SIGILL,
            name: "SIGILL",
            text: "illegal instruction",
            carries_address: true,
        },
        Signal {
            number: libc::SIGFPE,
            name: "SIGFPE",
            text: "arithmetic fault",
            carries_address: true,
        },
        Signal {
            number: libc::SIGQUIT,
            name: "SIGQUIT",
            text: "quit",
            carries_address: false,
        },
        Signal {
            number: libc::SIGTRAP,
            name: "SIGTRAP",
            text: "trap",
            carries_address: true,
        },
        Signal {
            number: libc::SIGSYS,
            name: "SIGSYS",
            text: "bad system call",
            carries_address: true,
        },
    ];

    /// How long the handler waits for the detail event before letting the signal kill the process.
    const DEFAULT_BOUND_MS: u64 = 2_000;

    /// How long a re-entered handler gives the output writer to hand over what the reader already
    /// took, so the runtime's last words reach the file before the process dies.
    const OUTPUT_GRACE_MS: u64 = 200;

    /// How many bytes the handler takes out of the capture pipe into the file, at most.
    const MAX_DRAIN_BYTES: usize = 64 * 1024;

    /// How many frames a backtrace keeps.
    const MAX_FRAMES: usize = 64;

    /// How long after a panic a fault is still taken to be that panic's death. A panic the process
    /// survived must not be named as the panic time of an unrelated fault later in the run.
    const PANIC_MATCH_MS: u64 = 5_000;

    /// The words both events record a backtrace that could not be produced with.
    const BACKTRACE_MISSING: &str = "backtrace: could not be produced: ";

    /// Said when the helper that names the mapping and walks the frames never started, so neither
    /// the detail event nor a failure for it can arrive.
    const HELPER_MISSING: &str = "the fault recorder's helper is not running";

    /// The storage-root path, in a fixed buffer the handler can read without allocating.
    const PATH_MAX: usize = 4096;

    struct CrashPath(std::cell::UnsafeCell<[u8; PATH_MAX]>);
    // SAFETY: written once before the handler is installed, read-only afterwards.
    unsafe impl Sync for CrashPath {}

    static CRASH_PATH: CrashPath = CrashPath(std::cell::UnsafeCell::new([0; PATH_MAX]));
    static CRASH_PATH_LEN: AtomicUsize = AtomicUsize::new(0);
    static BOUND_MS: AtomicU64 = AtomicU64::new(DEFAULT_BOUND_MS);
    static SLOW_MS: AtomicU64 = AtomicU64::new(0);
    static IN_HANDLER: AtomicBool = AtomicBool::new(false);
    static DONE: AtomicBool = AtomicBool::new(false);
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    static PANIC_SECS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
    static PANIC_NANOS: AtomicU64 = AtomicU64::new(0);
    /// When the panic happened on the monotonic clock, so a fault can tell whether it is close
    /// enough in time to be that panic's death.
    static PANIC_MONO_NANOS: AtomicU64 = AtomicU64::new(0);
    static HELPER_WRITE: AtomicI32 = AtomicI32::new(-1);

    /// The handler that was installed before this one, per [`SIGNALS`] slot.
    static PREVIOUS: [AtomicUsize; SIGNALS.len()] = [const { AtomicUsize::new(0) }; SIGNALS.len()];

    /// The one death the handler publishes to the helper thread. The handler writes it once and
    /// then publishes [`FAULT_SEQ`]; the helper reads the cell only after observing that seq.
    struct FaultCell(std::cell::UnsafeCell<std::mem::MaybeUninit<Fault>>);
    // SAFETY: the handler is the only writer and writes before the seq is published; the helper
    // reads only after observing the seq with `Acquire`.
    unsafe impl Sync for FaultCell {}

    static FAULT: FaultCell =
        FaultCell(std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()));
    static FAULT_SEQ: AtomicU64 = AtomicU64::new(0);

    /// The registers that matter to a stack walk.
    #[derive(Clone, Copy, Default)]
    struct Regs {
        pc: usize,
        sp: usize,
        fp: usize,
        lr: usize,
    }

    /// One death, as the handler saw it.
    #[derive(Clone, Copy)]
    struct Fault {
        signal: i32,
        code: i32,
        /// The faulting address, or `None` when the signal's `siginfo` carries none at all. Zero
        /// is an address — a null dereference has one — and is recorded as such.
        addr: Option<usize>,
        pid: u32,
        tid: u64,
        secs: i64,
        nanos: u32,
        panic_secs: Option<i64>,
        panic_nanos: u32,
        regs: Regs,
        seq: u64,
        suppressed: u64,
    }

    /// Where an address lives: the file and the offset into it.
    #[derive(Debug, Clone)]
    struct Mapping {
        path: String,
        offset: u64,
    }

    /// Record the moment a panic recorded, so a crash record can name exactly it.
    pub(super) fn record_panic_time(secs: i64, nanos: u32) {
        PANIC_NANOS.store(u64::from(nanos), Ordering::Relaxed);
        PANIC_MONO_NANOS.store(mono_nanos(), Ordering::Relaxed);
        PANIC_SECS.store(secs, Ordering::Release);
    }

    /// Install the death recorders and start the detail thread. Idempotent. The thread reads no
    /// environment at all — the two tunables are parsed here, before any later `set_var` — so it is
    /// safe to start before the process environment settles.
    pub fn install(root: Option<PathBuf>) {
        static INSTALLED: Once = Once::new();
        INSTALLED.call_once(|| {
            if let Some(root) = &root {
                store_path(&crate::trace::path(root));
            }
            store_tunables(&tunables());
            install_handlers();
            start_helper(root);
        });
    }

    /// The two seams: how long the handler waits for the detail, and how long the detail is made to
    /// take. Both are read once, by [`install`], so the helper thread touches no environment.
    struct Tunables {
        bound_ms: u64,
        slow_ms: u64,
    }

    fn tunables() -> Tunables {
        Tunables {
            bound_ms: env_ms("MAHBOT_TRACE_CRASH_BOUND_MS").unwrap_or(DEFAULT_BOUND_MS),
            slow_ms: env_ms("MAHBOT_TRACE_CRASH_SLOW_MS").unwrap_or(0),
        }
    }

    fn store_tunables(tunables: &Tunables) {
        BOUND_MS.store(tunables.bound_ms, Ordering::Relaxed);
        SLOW_MS.store(tunables.slow_ms, Ordering::Relaxed);
    }

    /// A millisecond tunable from the environment. The bound test seam and the crash-record tests
    /// both reach it.
    fn env_ms(name: &str) -> Option<u64> {
        ms_value(std::env::var(name).ok().as_deref())
    }

    /// A millisecond tunable from the environment: floored at one, because the handler must wait at
    /// all, and capped, because the bound exists so that a dying process does not hang — an
    /// unbounded value would defeat exactly that.
    fn ms_value(value: Option<&str>) -> Option<u64> {
        value?
            .parse::<u64>()
            .ok()
            .map(|ms| ms.clamp(1, MAX_TUNABLE_MS))
    }

    /// The largest bound or slow step a tunable may ask for.
    const MAX_TUNABLE_MS: u64 = 5_000;

    fn store_path(path: &std::path::Path) {
        use std::os::unix::ffi::OsStrExt as _;
        let bytes = path.as_os_str().as_bytes();
        if bytes.len() + 1 > PATH_MAX {
            return;
        }
        // SAFETY: `install` runs once, before any thread reads the buffer.
        let buffer = unsafe { &mut *CRASH_PATH.0.get() };
        buffer[..bytes.len()].copy_from_slice(bytes);
        buffer[bytes.len()] = 0;
        CRASH_PATH_LEN.store(bytes.len() + 1, Ordering::Release);
    }

    fn install_handlers() {
        for (slot, signal) in SIGNALS.iter().enumerate() {
            // SAFETY: `sigaction` with a zeroed action is well-defined; the mask is empty.
            unsafe {
                let mut action: libc::sigaction = std::mem::zeroed();
                libc::sigemptyset(&raw mut action.sa_mask);
                action.sa_sigaction = handler as *const () as libc::sighandler_t;
                action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                let mut previous: libc::sigaction = std::mem::zeroed();
                libc::sigaction(signal.number, &raw const action, &raw mut previous);
                PREVIOUS[slot].store(previous.sa_sigaction, Ordering::Relaxed);
            }
        }
    }

    fn start_helper(root: Option<PathBuf>) {
        // No root means no file to write the detail into: leaving the helper unstarted is what makes
        // the crash record say the detail was not attempted instead of promising an event that
        // cannot arrive.
        let Some(root) = root else {
            return;
        };
        let mut fds = [0_i32; 2];
        // SAFETY: `pipe` writes two open descriptors into the array.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } == -1 {
            return;
        }
        // Neither end may leak into a child: a child holding the write end would make the helper
        // wait on a pipe its own process no longer owns.
        // SAFETY: `fcntl` with F_SETFD on an open descriptor.
        unsafe {
            libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(fds[1], libc::F_SETFD, libc::FD_CLOEXEC);
        }
        let read_fd = fds[0];
        let spawned = std::thread::Builder::new()
            .name("trace-crash".to_string())
            .spawn(move || helper_loop(read_fd, root));
        match spawned {
            // The write end is published only once the helper exists: the handler reads it as
            // "the helper is running", and a failed spawn must not read as a helper that is.
            Ok(_) => HELPER_WRITE.store(fds[1], Ordering::Release),
            Err(_) => {
                // SAFETY: both descriptors are open and owned here.
                unsafe {
                    libc::close(fds[0]);
                    libc::close(fds[1]);
                }
            }
        }
    }

    /// The signal handler. Everything before the helper wait is async-signal-safe.
    unsafe extern "C" fn handler(
        signal: i32,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        // A fault inside the handler (or a signal raised while it runs) gets the default action
        // at once, so the handler can never recurse into itself. The chained runtime handler's own
        // last words are taken first: a stack overflow's report is printed there and then aborts,
        // which re-enters this handler.
        if IN_HANDLER.swap(true, Ordering::SeqCst) {
            drain_capture();
            sleep_ms(OUTPUT_GRACE_MS);
            // SAFETY: the handler is already running; the default action is the only way out.
            unsafe { default_action(signal) };
        }
        // SAFETY: the kernel supplied this signal's own arguments.
        let fault = unsafe { capture(signal, info, context) };
        let mut buffer = [0_u8; 1024];
        let mut out = Buf::new(&mut buffer);
        render_crash(&mut out, &fault);
        // The fault facts land first, as one complete event; the process's own last words follow.
        write_bytes(out.as_bytes());
        drain_capture();
        publish(&fault);
        DONE.store(false, Ordering::Release);
        wake_helper();
        let helper_running = HELPER_WRITE.load(Ordering::Relaxed) >= 0;
        if helper_running {
            wait_ms(BOUND_MS.load(Ordering::Relaxed));
        }
        // A backtrace that could not be produced is recorded as a failure, so a death with no fault
        // address still names why nothing more could be said.
        if let Some(reason) = detail_failure_reason(helper_running, DONE.load(Ordering::Acquire)) {
            let mut buffer = [0_u8; 512];
            let mut out = Buf::new(&mut buffer);
            render_detail_failure(&mut out, &fault, reason);
            write_bytes(out.as_bytes());
        }
        // SAFETY: the same arguments the kernel handed this handler.
        unsafe {
            chain(signal, info, context);
            default_action(signal);
        }
    }

    /// Why the detail could not be produced, or `None` when it arrived in time.
    fn detail_failure_reason(helper_running: bool, done: bool) -> Option<&'static str> {
        if !helper_running {
            return Some(HELPER_MISSING);
        }
        (!done).then_some("the fault recorder's bound expired")
    }

    unsafe fn capture(
        signal: i32,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) -> Fault {
        let (code, addr) = if info.is_null() {
            (0, None)
        } else {
            // SAFETY: the kernel supplied a valid `siginfo_t` for this signal.
            let info = unsafe { &*info };
            let code = info.si_code;
            // SAFETY: the union is part of a valid `siginfo_t`; the value is used only where
            // `fault_address` says this signal carries one.
            let raw = unsafe { info.si_addr() } as usize;
            (code, fault_address(signal, code, raw))
        };
        let regs = if context.is_null() {
            Regs::default()
        } else {
            // SAFETY: the kernel supplied a valid `ucontext_t` for this signal.
            unsafe { regs_from(context) }
        };
        let (secs, nanos) = now();
        Fault {
            signal,
            code,
            addr,
            pid: std::process::id(),
            tid: thread_id(),
            secs,
            nanos,
            panic_secs: panic_behind_this_fault(),
            panic_nanos: u32::try_from(PANIC_NANOS.load(Ordering::Relaxed)).unwrap_or(0),
            regs,
            seq: SEQUENCE.fetch_add(1, Ordering::Relaxed),
            suppressed: crate::trace::suppressed_total(),
        }
    }

    /// The panic this fault is the death of, or `None` when there is none or it was too long ago to
    /// be one. The panic hook records the moment it ran; a contained panic the process survived must
    /// not be named as the panic behind an unrelated fault later in the run.
    fn panic_behind_this_fault() -> Option<i64> {
        panic_behind(
            PANIC_SECS.load(Ordering::Acquire),
            PANIC_MONO_NANOS.load(Ordering::Relaxed),
            mono_nanos(),
        )
    }

    fn panic_behind(panic_secs: i64, panic_mono: u64, now_mono: u64) -> Option<i64> {
        if panic_secs == 0 {
            return None;
        }
        let elapsed = now_mono.saturating_sub(panic_mono);
        (elapsed <= PANIC_MATCH_MS * 1_000_000).then_some(panic_secs)
    }

    /// The table entry for `signal`, or `None` for one this build does not record.
    fn signal_entry(signal: i32) -> Option<&'static Signal> {
        SIGNALS.iter().find(|entry| entry.number == signal)
    }

    /// The faulting address this `siginfo` carries, or `None` when it carries none: the signal must
    /// be one a fault raises, and the code the kernel's — a positive, fault-class code — rather than
    /// a sender's (`kill` and `tgkill` deliver these same signals with the sender's process id in
    /// that union). Zero is an address like any other — a null dereference has one — so only a
    /// signal with no fault address answers `None`; the mapping lookup then says no region is known
    /// for it.
    fn fault_address(signal: i32, code: i32, raw: usize) -> Option<usize> {
        let fault = signal_entry(signal).is_some_and(|entry| entry.carries_address) && code > 0;
        fault.then_some(raw)
    }

    fn signal_name(signal: i32) -> &'static str {
        signal_entry(signal).map_or("SIGUNKNOWN", |entry| entry.name)
    }

    fn signal_text(signal: i32) -> &'static str {
        signal_entry(signal).map_or("unknown", |entry| entry.text)
    }

    /// The crash event: the fault facts, written before any expensive lookup. Everything the
    /// delivery path needs is in the header; the body adds the human reading and the pointer to the
    /// detail event, never a second copy of a header fact.
    fn render_crash(out: &mut Buf<'_>, fault: &Fault) {
        out.push(crate::trace::HEADER_PREFIX);
        push_timestamp(out, fault.secs, fault.nanos);
        out.push(" ");
        out.push(crate::trace::KIND_CRASH);
        out.push(" lines=2 pid=");
        out.push_u64(u64::from(fault.pid));
        out.push(" seq=");
        out.push_u64(fault.seq);
        out.push(" signal=");
        out.push(signal_name(fault.signal));
        out.push(" signo=");
        out.push_i64(i64::from(fault.signal));
        out.push(" code=");
        out.push_i64(i64::from(fault.code));
        out.push(" addr=");
        match fault.addr {
            Some(addr) => out.push_hex(addr),
            None => out.push("none"),
        }
        out.push(" tid=");
        out.push_hex(usize::try_from(fault.tid).unwrap_or(usize::MAX));
        out.push(" panic_time=");
        match fault.panic_secs {
            Some(secs) => push_timestamp(out, secs, fault.panic_nanos),
            None => out.push("none"),
        }
        out.push(" suppressed=");
        out.push_u64(fault.suppressed);
        out.push("\n");

        out.push(signal_text(fault.signal));
        out.push(", faulting instruction ");
        if fault.regs.pc == 0 {
            out.push("unknown");
        } else {
            out.push_hex(fault.regs.pc);
        }
        out.push("\n");
        // The expensive part is bounded: if the bound passes before it lands, its absence is
        // explained by this line rather than left to guess.
        if HELPER_WRITE.load(Ordering::Relaxed) >= 0 {
            out.push("detail: the mapping and backtrace follow as the event with seq=");
            out.push_u64(fault.seq);
            out.push(", written under a bound\n");
        } else {
            out.push("detail: not attempted (");
            out.push(HELPER_MISSING);
            out.push(")\n");
        }
    }

    /// The event that records why the detail (mapping and backtrace) could not be produced.
    fn render_detail_failure(out: &mut Buf<'_>, fault: &Fault, reason: &str) {
        out.push(crate::trace::HEADER_PREFIX);
        push_timestamp(out, fault.secs, fault.nanos);
        out.push(" ");
        out.push(crate::trace::KIND_BACKTRACE);
        out.push(" lines=1 pid=");
        out.push_u64(u64::from(fault.pid));
        out.push(" seq=");
        out.push_u64(fault.seq);
        out.push(" signal=");
        out.push(signal_name(fault.signal));
        out.push("\n");
        out.push(BACKTRACE_MISSING);
        out.push(reason);
        out.push("\n");
    }

    /// Publish the one death to the helper thread. The cell is written before the seq, which the
    /// helper observes with `Acquire`, so it never reads a partial fault.
    fn publish(fault: &Fault) {
        // SAFETY: the handler is the only writer and writes before publishing the seq.
        unsafe { (*FAULT.0.get()).write(*fault) };
        FAULT_SEQ.store(fault.seq, Ordering::Release);
    }

    fn wake_helper() {
        let fd = HELPER_WRITE.load(Ordering::Relaxed);
        if fd < 0 {
            return;
        }
        let byte = b"x";
        // SAFETY: `write` on an open descriptor is async-signal-safe.
        unsafe { libc::write(fd, byte.as_ptr().cast::<libc::c_void>(), 1) };
    }

    /// Busy-wait in one-millisecond steps, bounded: `nanosleep` is async-signal-safe.
    fn wait_ms(bound: u64) {
        let mut elapsed = 0;
        while !DONE.load(Ordering::Acquire) && elapsed < bound {
            let pause = libc::timespec {
                tv_sec: 0,
                tv_nsec: 1_000_000,
            };
            // SAFETY: a zeroed remaining-time pointer is allowed.
            unsafe { libc::nanosleep(&raw const pause, std::ptr::null_mut()) };
            elapsed += 1;
        }
    }

    /// Call the handler that was installed before this one, so the runtime's own stack-overflow
    /// message is not lost. `SIG_DFL` and `SIG_IGN` are not handlers.
    unsafe fn chain(signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
        let Some(slot) = SIGNALS.iter().position(|held| held.number == signal) else {
            return;
        };
        let previous = PREVIOUS[slot].load(Ordering::Relaxed);
        if previous == 0 || previous == 1 {
            return;
        }
        // SAFETY: the stored value is the `sa_sigaction` the kernel accepted for this signal.
        let previous: unsafe extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void) =
            unsafe { std::mem::transmute(previous) };
        // SAFETY: the same arguments the kernel handed this handler.
        unsafe { previous(signal, info, context) };
    }

    /// Restore the default disposition, unblock the signal and re-raise it, so the process is
    /// reported as killed by that signal and the system's own report still happens.
    unsafe fn default_action(signal: i32) -> ! {
        // SAFETY: `sigaction`, `sigemptyset`, `sigaddset`, `sigprocmask` and `raise` are
        // async-signal-safe.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            libc::sigemptyset(&raw mut action.sa_mask);
            action.sa_sigaction = libc::SIG_DFL;
            libc::sigaction(signal, &raw const action, std::ptr::null_mut());
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&raw mut set);
            libc::sigaddset(&raw mut set, signal);
            libc::sigprocmask(libc::SIG_UNBLOCK, &raw const set, std::ptr::null_mut());
            libc::raise(signal);
            libc::_exit(128 + signal);
        }
    }

    /// Open the file and append the bytes, falling back to the launch's original standard error
    /// when the file cannot be opened — but only when that stream can take a write right now, so a
    /// dying process never blocks on a pipe whose reader has gone.
    fn write_bytes(bytes: &[u8]) {
        let length = CRASH_PATH_LEN.load(Ordering::Acquire);
        let mut wrote = false;
        if length > 0 {
            // SAFETY: the buffer was written once before the handler was installed.
            let path = unsafe { (*CRASH_PATH.0.get()).as_ptr() };
            // SAFETY: `open` and `write` are async-signal-safe; the path is NUL-terminated.
            unsafe {
                let fd = libc::open(
                    path.cast::<libc::c_char>(),
                    libc::O_WRONLY | libc::O_APPEND | libc::O_CREAT | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                );
                if fd >= 0 {
                    wrote = crate::trace::write_line(fd, bytes);
                    libc::close(fd);
                }
            }
        }
        if !wrote {
            let fd = crate::trace::fallback_fd();
            if fd >= 0 && writable_now(fd) {
                crate::trace::write_line(fd, bytes);
            }
        }
    }

    /// Whether a descriptor can take a write right now. `poll` is async-signal-safe, and a
    /// descriptor that is not ready is skipped rather than blocking the dying process.
    fn writable_now(fd: i32) -> bool {
        let mut poll = libc::pollfd {
            fd,
            events: libc::POLLOUT,
            revents: 0,
        };
        // SAFETY: one valid descriptor, and the struct outlives the call.
        let ready = unsafe { libc::poll(&raw mut poll, 1, 0) };
        ready > 0 && poll.revents & libc::POLLOUT != 0
    }

    /// Take what is still unread in the output capture's pipe into the file, one `output` event per
    /// line. Non-blocking and bounded: only bytes already available are read, and the buffers stay
    /// small because this runs on the alternate signal stack. A line longer than the buffer is cut.
    fn drain_capture() {
        let fd = crate::trace::capture_read_fd();
        if fd < 0 {
            return;
        }
        let mut buffer = [0_u8; 1024];
        let mut total = 0_usize;
        while total < MAX_DRAIN_BYTES {
            let mut poll = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one valid descriptor, and the struct outlives the call.
            let ready = unsafe { libc::poll(&raw mut poll, 1, 0) };
            if ready <= 0 {
                break;
            }
            // SAFETY: `read` on an open descriptor is async-signal-safe; the buffer is writable.
            let read =
                unsafe { libc::read(fd, buffer.as_mut_ptr().cast::<libc::c_void>(), buffer.len()) };
            if read <= 0 {
                break;
            }
            let read = usize::try_from(read).unwrap_or(0);
            total += read;
            for line in buffer[..read].split(|byte| *byte == b'\n') {
                if !line.is_empty() {
                    write_output_line(line);
                }
            }
        }
    }

    /// One captured line as an `output` event, in the shape `Event::render` produces. This path may
    /// not allocate, so the header is spelled by hand from the same constants and escape rule.
    fn write_output_line(line: &[u8]) {
        let mut buffer = [0_u8; 1024 + 128];
        let mut out = Buf::new(&mut buffer);
        out.push(crate::trace::HEADER_PREFIX);
        let (secs, nanos) = now();
        push_timestamp(&mut out, secs, nanos);
        out.push(" ");
        out.push(crate::trace::KIND_OUTPUT);
        out.push(" lines=1\n");
        // The writer's own rule, so the line stays part of this event.
        if crate::trace::needs_escape(line) {
            out.push_byte(b'\\');
        }
        for byte in line {
            out.push_byte(*byte);
        }
        out.push("\n");
        write_bytes(out.as_bytes());
    }

    /// Sleep in one-millisecond steps: `nanosleep` is async-signal-safe.
    fn sleep_ms(ms: u64) {
        let pause = libc::timespec {
            tv_sec: 0,
            tv_nsec: 1_000_000,
        };
        for _ in 0..ms {
            // SAFETY: a zeroed remaining-time pointer is allowed.
            unsafe { libc::nanosleep(&raw const pause, std::ptr::null_mut()) };
        }
    }

    /// The helper thread: the expensive, safely-blocking part of a death record.
    #[expect(clippy::needless_pass_by_value)] // the owned root is this thread's own data
    fn helper_loop(read_fd: i32, root: PathBuf) {
        let mut byte = [0_u8; 1];
        loop {
            // SAFETY: `read` on an open descriptor blocks until the handler writes one byte.
            let read = unsafe { libc::read(read_fd, byte.as_mut_ptr().cast::<libc::c_void>(), 1) };
            if read == 0 {
                return;
            }
            if read < 0 {
                // A signal interrupted the read; anything else means the pipe is gone.
                if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return;
            }
            let seq = FAULT_SEQ.swap(0, Ordering::Acquire);
            if seq == 0 {
                continue;
            }
            let fault = published();
            slow_step();
            let body = detail(&fault);
            let _ = crate::trace::record(
                &root,
                Event::new(crate::trace::KIND_BACKTRACE)
                    .field("pid", fault.pid.to_string())
                    .field("seq", fault.seq.to_string())
                    .body(body),
            );
            DONE.store(true, Ordering::Release);
        }
    }

    /// The death the handler published, read only after [`FAULT_SEQ`] was observed.
    fn published() -> Fault {
        // SAFETY: the seq was observed with `Acquire`, so the handler's write happened-before this
        // read; the fault is `Copy`.
        unsafe { (*FAULT.0.get()).assume_init() }
    }

    /// The injected delay before the detail is produced: the seam that makes the handler's bound
    /// reachable, and zero in a normal run.
    fn slow_step() {
        let slow = SLOW_MS.load(Ordering::Relaxed);
        if slow > 0 {
            std::thread::sleep(std::time::Duration::from_millis(slow));
        }
    }

    /// The second event: the file behind the address, and the frames.
    fn detail(fault: &Fault) -> String {
        let mut body = String::new();
        match fault.addr {
            None => body.push_str("mapping: not looked up (the signal carries no address)\n"),
            Some(addr) => match mapping_for(addr) {
                Some(mapping) => {
                    let _ = writeln!(body, "mapping: {}", mapping.path);
                    let _ = writeln!(body, "offset: {:#x}", mapping.offset);
                }
                None => body.push_str("mapping: no known mapping\n"),
            },
        }
        let frames = walk(&fault.regs, MAX_FRAMES);
        if frames.is_empty() {
            body.push_str(BACKTRACE_MISSING);
            body.push_str("no instruction pointer was available\n");
        } else {
            for (index, address) in frames.iter().enumerate() {
                let _ = write!(body, "frame {index}: {address:#x}");
                if let Some(symbol) = symbolize(*address) {
                    body.push(' ');
                    body.push_str(&symbol);
                }
                body.push('\n');
            }
        }
        body
    }

    /// Walk the frame pointer chain of the faulting thread. Runs in the helper thread while the
    /// faulting thread is spinning in [`wait_ms`], not suspended, so the read is best-effort: the
    /// bounds keep a corrupt chain from wandering, and a bad read faults the helper (which the
    /// handler turns into the default action, since the process was dying anyway).
    fn walk(regs: &Regs, max: usize) -> Vec<usize> {
        let mut frames = Vec::new();
        if regs.pc != 0 {
            frames.push(regs.pc);
        }
        if regs.lr != 0 && regs.lr != regs.pc {
            frames.push(regs.lr);
        }
        let mut fp = regs.fp;
        while frames.len() < max && fp != 0 && fp.is_multiple_of(std::mem::align_of::<usize>()) {
            if fp <= regs.sp || fp.saturating_sub(regs.sp) > (8 << 20) {
                break;
            }
            // SAFETY: `fp` lies within the faulting thread's mapped stack, above its stack
            // pointer; the chain is bounded and stops on any non-increasing link.
            let (next, ret) = unsafe {
                (
                    *(fp as *const usize),
                    *((fp + std::mem::size_of::<usize>()) as *const usize),
                )
            };
            if ret != 0 {
                frames.push(ret);
            }
            if next <= fp {
                break;
            }
            fp = next;
        }
        frames
    }

    fn symbolize(address: usize) -> Option<String> {
        // SAFETY: `dladdr` fills the struct; a zero return means nothing was found.
        unsafe {
            let mut info: libc::Dl_info = std::mem::zeroed();
            if libc::dladdr(address as *const libc::c_void, &raw mut info) == 0 {
                return None;
            }
            let symbol = if info.dli_sname.is_null() {
                None
            } else {
                Some(
                    std::ffi::CStr::from_ptr(info.dli_sname)
                        .to_string_lossy()
                        .into_owned(),
                )
            };
            let image = if info.dli_fname.is_null() {
                None
            } else {
                Some(
                    std::ffi::CStr::from_ptr(info.dli_fname)
                        .to_string_lossy()
                        .into_owned(),
                )
            };
            match (symbol, image) {
                (Some(symbol), Some(image)) => Some(format!("{symbol} ({image})")),
                (Some(symbol), None) => Some(symbol),
                (None, Some(image)) => Some(format!("({image})")),
                (None, None) => None,
            }
        }
    }

    /// The file and offset behind `address`, where the platform can say.
    #[cfg(target_os = "linux")]
    fn mapping_for(address: usize) -> Option<Mapping> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        for line in maps.lines() {
            // One malformed line must not stop the lookup for an address a later line maps.
            let mut parts = line.split_whitespace();
            let (Some(range), Some(_perms), Some(offset), Some(_dev), Some(_inode)) = (
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
                parts.next(),
            ) else {
                continue;
            };
            let path = parts.collect::<Vec<_>>().join(" ");
            if path.is_empty() {
                continue;
            }
            let Some((start, end)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start, 16),
                usize::from_str_radix(end, 16),
            ) else {
                continue;
            };
            if address < start || address >= end {
                continue;
            }
            let Ok(base) = u64::from_str_radix(offset, 16) else {
                continue;
            };
            return Some(Mapping {
                path,
                offset: base + u64::try_from(address - start).unwrap_or(0),
            });
        }
        None
    }

    /// macOS: the region from `PROC_PIDREGIONPATHINFO`, the path from `proc_regionfilename`.
    ///
    /// The platform answers for an address that is in no region by returning the first one, so the
    /// region's own bounds decide whether the answer is real. An address outside them is
    /// `no known mapping` rather than a wrong file name.
    #[cfg(target_os = "macos")]
    fn mapping_for(address: usize) -> Option<Mapping> {
        let region = region_info(address)?;
        let base = usize::try_from(region.address).ok()?;
        let size = usize::try_from(region.size).ok()?;
        if address < base || address >= base.saturating_add(size) {
            return None;
        }
        let mut buffer = [0_u8; libc::PATH_MAX as usize];
        // SAFETY: the buffer is writable for its whole length and the pid is our own.
        let length = unsafe {
            libc::proc_regionfilename(
                std::process::id().cast_signed(),
                address as u64,
                buffer.as_mut_ptr().cast::<libc::c_void>(),
                u32::try_from(buffer.len()).unwrap_or(u32::MAX),
            )
        };
        if length <= 0 {
            return None;
        }
        let length = usize::try_from(length).unwrap_or(0);
        let path = String::from_utf8_lossy(&buffer[..length]).into_owned();
        Some(Mapping {
            path,
            offset: region.offset + (address - base) as u64,
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    fn mapping_for(_address: usize) -> Option<Mapping> {
        None
    }

    /// `proc_regioninfo` as XNU lays it out. The fields this module reads are the leading ones;
    /// the trailing padding only has to be large enough for `proc_pidinfo` to accept the buffer.
    #[cfg(target_os = "macos")]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ProcRegionInfo {
        protection: u32,
        max_protection: u32,
        inheritance: u32,
        flags: u32,
        offset: u64,
        behavior: u32,
        user_wired_count: u32,
        user_tag: u32,
        pages_resident: u32,
        pages_shared_now_private: u32,
        pages_swapped_out: u32,
        pages_dirtied: u32,
        ref_count: u32,
        shadow_depth: u32,
        share_mode: u32,
        private_pages_resident: u32,
        shared_pages_resident: u32,
        obj_id: u32,
        depth: u32,
        address: u64,
        size: u64,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct ProcRegionWithPathInfo {
        info: ProcRegionInfo,
        // `vnode_info_path` follows; its exact size is the SDK's, and it is only padding here.
        vnode: [u8; 1200],
    }

    #[cfg(target_os = "macos")]
    fn region_info(address: usize) -> Option<ProcRegionInfo> {
        const PROC_PIDREGIONPATHINFO: i32 = 8;
        let mut info: ProcRegionWithPathInfo = unsafe { std::mem::zeroed() };
        let size = i32::try_from(std::mem::size_of::<ProcRegionWithPathInfo>()).ok()?;
        // SAFETY: `proc_pidinfo` writes at most `size` bytes into `info`.
        let written = unsafe {
            libc::proc_pidinfo(
                std::process::id().cast_signed(),
                PROC_PIDREGIONPATHINFO,
                address as u64,
                (&raw mut info).cast::<libc::c_void>(),
                size,
            )
        };
        if written < i32::try_from(std::mem::size_of::<ProcRegionInfo>()).ok()? {
            return None;
        }
        Some(info.info)
    }

    fn now() -> (i64, u32) {
        // SAFETY: `clock_gettime` fills the struct.
        unsafe {
            let mut ts: libc::timespec = std::mem::zeroed();
            if libc::clock_gettime(libc::CLOCK_REALTIME, &raw mut ts) != 0 {
                return (0, 0);
            }
            (ts.tv_sec, u32::try_from(ts.tv_nsec).unwrap_or(0))
        }
    }

    /// The monotonic clock in nanoseconds: how far apart two moments are, never what time it is.
    fn mono_nanos() -> u64 {
        // SAFETY: `clock_gettime` fills the struct.
        unsafe {
            let mut ts: libc::timespec = std::mem::zeroed();
            if libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts) != 0 {
                return 0;
            }
            u64::try_from(ts.tv_sec)
                .unwrap_or(0)
                .saturating_mul(1_000_000_000)
                .saturating_add(u64::try_from(ts.tv_nsec).unwrap_or(0))
        }
    }

    fn thread_id() -> u64 {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `gettid` takes no arguments and cannot fail.
            unsafe { libc::syscall(libc::SYS_gettid) as u64 }
        }
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `pthread_self` returns the calling thread's own handle.
            unsafe { u64::from(libc::pthread_mach_thread_np(libc::pthread_self())) }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            // SAFETY: `pthread_self` returns the calling thread's own handle.
            unsafe { libc::pthread_self() as u64 }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[expect(clippy::cast_possible_truncation)] // every register is pointer-sized on this target
    unsafe fn regs_from(context: *mut libc::c_void) -> Regs {
        // SAFETY: the kernel supplied a valid `ucontext_t`; its mcontext pointer is valid too.
        unsafe {
            let context = &*(context as *const libc::ucontext_t);
            let state = &(*(context.uc_mcontext)).__ss;
            Regs {
                pc: state.__pc as usize,
                sp: state.__sp as usize,
                fp: state.__fp as usize,
                lr: state.__lr as usize,
            }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    unsafe fn regs_from(context: *mut libc::c_void) -> Regs {
        // SAFETY: the kernel supplied a valid `ucontext_t`; its mcontext pointer is valid too.
        unsafe {
            let context = &*(context as *const libc::ucontext_t);
            let state = &(*(context.uc_mcontext)).__ss;
            Regs {
                pc: state.__rip as usize,
                sp: state.__rsp as usize,
                fp: state.__rbp as usize,
                lr: 0,
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    unsafe fn regs_from(context: *mut libc::c_void) -> Regs {
        // SAFETY: the kernel supplied a valid `ucontext_t`.
        unsafe {
            let context = &*(context as *const libc::ucontext_t);
            let gregs = &context.uc_mcontext.gregs;
            Regs {
                pc: gregs[libc::REG_RIP as usize] as usize,
                sp: gregs[libc::REG_RSP as usize] as usize,
                fp: gregs[libc::REG_RBP as usize] as usize,
                lr: 0,
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    unsafe fn regs_from(context: *mut libc::c_void) -> Regs {
        // SAFETY: the kernel supplied a valid `ucontext_t`.
        unsafe {
            let context = &*(context as *const libc::ucontext_t);
            let mcontext = &context.uc_mcontext;
            Regs {
                pc: mcontext.pc as usize,
                sp: mcontext.sp as usize,
                fp: mcontext.regs[29] as usize,
                lr: mcontext.regs[30] as usize,
            }
        }
    }

    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
    )))]
    unsafe fn regs_from(_context: *mut libc::c_void) -> Regs {
        Regs::default()
    }

    /// A fixed-buffer writer: no allocation is legal in the handler.
    struct Buf<'a> {
        bytes: &'a mut [u8],
        len: usize,
    }

    impl<'a> Buf<'a> {
        fn new(bytes: &'a mut [u8]) -> Self {
            Self { bytes, len: 0 }
        }

        fn push(&mut self, text: &str) {
            for byte in text.bytes() {
                self.push_byte(byte);
            }
        }

        fn push_byte(&mut self, byte: u8) {
            if self.len < self.bytes.len() {
                self.bytes[self.len] = byte;
                self.len += 1;
            }
        }

        fn push_u64(&mut self, value: u64) {
            self.push_padded(value, 0);
        }

        fn push_i64(&mut self, value: i64) {
            if value < 0 {
                self.push_byte(b'-');
            }
            self.push_u64(value.unsigned_abs());
        }

        /// `value` in decimal, left-padded with zeroes to `width`. One digit loop for every number
        /// the dying path writes.
        fn push_padded(&mut self, mut value: u64, width: usize) {
            let mut digits = [0_u8; 20];
            let mut index = digits.len();
            loop {
                index -= 1;
                digits[index] = b'0' + u8::try_from(value % 10).unwrap_or(0);
                value /= 10;
                if value == 0 {
                    break;
                }
            }
            for _ in digits.len() - index..width {
                self.push_byte(b'0');
            }
            for byte in &digits[index..] {
                self.push_byte(*byte);
            }
        }

        fn push_hex(&mut self, value: usize) {
            self.push("0x");
            let digits = b"0123456789abcdef";
            let mut started = false;
            for shift in (0..std::mem::size_of::<usize>() * 2).rev() {
                let digit = (value >> (shift * 4)) & 0xf;
                if digit != 0 || started || shift == 0 {
                    started = true;
                    self.push_byte(digits[digit]);
                }
            }
        }

        fn as_bytes(&self) -> &[u8] {
            &self.bytes[..self.len]
        }
    }

    /// `YYYY-MM-DDTHH:MM:SS.nnnnnnnnn+00:00`, from the epoch, without allocating. The calendar
    /// arithmetic stays hand-rolled: POSIX does not list `gmtime_r` among the async-signal-safe
    /// functions, and this runs in a dying process.
    fn push_timestamp(out: &mut Buf<'_>, secs: i64, nanos: u32) {
        let days = secs.div_euclid(86_400);
        let seconds = u64::try_from(secs.rem_euclid(86_400)).unwrap_or(0);
        let (year, month, day) = civil_from_days(days);
        out.push_padded(year, 4);
        out.push("-");
        out.push_padded(month, 2);
        out.push("-");
        out.push_padded(day, 2);
        out.push("T");
        out.push_padded(seconds / 3_600, 2);
        out.push(":");
        out.push_padded((seconds / 60) % 60, 2);
        out.push(":");
        out.push_padded(seconds % 60, 2);
        out.push(".");
        out.push_padded(u64::from(nanos), 9);
        out.push("+00:00");
    }

    /// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    fn civil_from_days(days: i64) -> (u64, u64, u64) {
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let year = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = if month <= 2 { year + 1 } else { year };
        (
            u64::try_from(year).unwrap_or(0),
            u64::try_from(month).unwrap_or(0),
            u64::try_from(day).unwrap_or(0),
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::util::UnwrapPoison as _;

        /// Puts the handler's tunables and the helper's done flag back when the test ends, panic
        /// included: they are process-global.
        struct TunablesGuard {
            bound_ms: u64,
            slow_ms: u64,
            done: bool,
        }

        impl TunablesGuard {
            fn capture() -> Self {
                Self {
                    bound_ms: BOUND_MS.load(Ordering::Relaxed),
                    slow_ms: SLOW_MS.load(Ordering::Relaxed),
                    done: DONE.load(Ordering::Relaxed),
                }
            }
        }

        impl Drop for TunablesGuard {
            fn drop(&mut self) {
                BOUND_MS.store(self.bound_ms, Ordering::Relaxed);
                SLOW_MS.store(self.slow_ms, Ordering::Relaxed);
                DONE.store(self.done, Ordering::Release);
            }
        }

        /// Clears the crash path and the capture descriptor when the test ends, so no later writer
        /// opens a deleted temporary directory and no later reader polls a closed descriptor.
        struct PathGuard;

        impl Drop for PathGuard {
            fn drop(&mut self) {
                CRASH_PATH_LEN.store(0, Ordering::Release);
                crate::trace::disarm_capture_for_test();
            }
        }

        fn fault(signal: i32, addr: Option<usize>) -> Fault {
            Fault {
                signal,
                code: 1,
                addr,
                pid: 4242,
                tid: 0x1234,
                secs: 1_767_225_600,
                nanos: 123_456_789,
                panic_secs: Some(1_767_225_500),
                panic_nanos: 123_456_789,
                regs: Regs {
                    pc: 0x1000,
                    sp: 0x2000,
                    fp: 0x2000,
                    lr: 0,
                },
                seq: 7,
                suppressed: 2,
            }
        }

        #[test]
        fn a_fault_record_names_the_signal_address_thread_and_time() {
            let mut buffer = [0_u8; 4096];
            let mut out = Buf::new(&mut buffer);
            render_crash(&mut out, &fault(libc::SIGSEGV, Some(0xdead_beef)));
            let text = std::str::from_utf8(out.as_bytes()).unwrap();
            assert!(text.starts_with(crate::trace::HEADER_PREFIX));
            assert!(text.contains(" lines=2 "), "{text}");
            assert!(text.contains("signal=SIGSEGV"), "{text}");
            assert!(text.contains("addr=0xdeadbeef"), "{text}");
            assert!(text.contains("pid=4242"), "{text}");
            assert!(text.contains("seq=7"), "{text}");
            assert!(text.contains("tid=0x1234"), "{text}");
            assert!(
                text.contains("panic_time=2025-12-31T23:58:20.123456789+00:00"),
                "{text}"
            );
            assert!(text.contains("suppressed=2"), "{text}");
            // The body adds the human reading and the detail pointer, not a second copy of a
            // header fact.
            assert!(
                text.contains("segmentation fault, faulting instruction 0x1000"),
                "{text}"
            );
            assert!(text.contains("detail:"), "{text}");
            assert!(!text.contains("fault address:"), "{text}");
            assert!(!text.contains("thread:"), "{text}");
        }

        #[test]
        fn an_address_is_kept_for_a_fault_and_dropped_for_a_signal_from_a_process() {
            // A null dereference has an address: zero is recorded, not turned into "none".
            assert_eq!(fault_address(libc::SIGSEGV, 1, 0), Some(0));
            assert_eq!(fault_address(libc::SIGSEGV, 1, 0xdead), Some(0xdead));
            // `kill` and `tgkill` deliver these same signals with a sender's code (`SI_USER`, zero
            // on every platform here), and the sender's process id sits in that union — which is
            // not an address.
            assert_eq!(fault_address(libc::SIGSEGV, 0, 0x1234), None);
            // A signal no fault raises carries none however it arrived.
            assert_eq!(fault_address(libc::SIGTERM, 1, 0x1234), None);
        }

        #[test]
        fn a_signal_without_an_address_says_so() {
            let mut buffer = [0_u8; 4096];
            let mut out = Buf::new(&mut buffer);
            render_crash(&mut out, &fault(libc::SIGABRT, None));
            let text = std::str::from_utf8(out.as_bytes()).unwrap();
            assert!(text.contains("addr=none"), "{text}");
            assert!(
                text.contains("abort, faulting instruction 0x1000"),
                "{text}"
            );
        }

        #[test]
        fn a_detail_that_could_not_be_produced_is_recorded_as_a_failure() {
            let mut buffer = [0_u8; 512];
            let mut out = Buf::new(&mut buffer);
            render_detail_failure(
                &mut out,
                &fault(libc::SIGSEGV, Some(1)),
                "the bound expired",
            );
            let text = std::str::from_utf8(out.as_bytes()).unwrap();
            assert!(text.starts_with(crate::trace::HEADER_PREFIX));
            assert!(text.contains(" backtrace lines=1 "), "{text}");
            assert!(text.contains("pid=4242"), "{text}");
            assert!(text.contains("seq=7"), "{text}");
            assert!(
                text.contains("backtrace: could not be produced: the bound expired"),
                "{text}"
            );
        }

        #[test]
        fn a_millisecond_tunable_is_parsed_and_never_zero() {
            assert_eq!(ms_value(Some("250")), Some(250));
            // `0` would disarm the bound, so it means the smallest wait that still waits.
            assert_eq!(ms_value(Some("0")), Some(1));
            // A bound no process could outlive is capped: the handler must die, not hang.
            assert_eq!(ms_value(Some("18446744073709551615")), Some(MAX_TUNABLE_MS));
            assert_eq!(ms_value(Some("x")), None);
            assert_eq!(ms_value(None), None);
        }

        #[test]
        #[serial_test::serial(trace_crash)] // DONE/BOUND_MS/SLOW_MS are process-global
        fn the_bound_and_slow_seams_reach_the_handler() {
            let _tunables = TunablesGuard::capture();
            let _guard = crate::util::test::env_lock().lock().unwrap_poison();
            // SAFETY: the lock keeps every other environment reader out for the body of the test.
            unsafe {
                std::env::set_var("MAHBOT_TRACE_CRASH_BOUND_MS", "250");
                std::env::set_var("MAHBOT_TRACE_CRASH_SLOW_MS", "500");
            }
            let parsed = tunables();
            // SAFETY: as above; the variables are this test's own.
            unsafe {
                std::env::remove_var("MAHBOT_TRACE_CRASH_BOUND_MS");
                std::env::remove_var("MAHBOT_TRACE_CRASH_SLOW_MS");
            }
            assert_eq!(parsed.bound_ms, 250);
            assert_eq!(parsed.slow_ms, 500);

            // What `install` stores, and what the handler and the helper thread read back.
            store_tunables(&parsed);
            assert_eq!(BOUND_MS.load(Ordering::Relaxed), 250);
            assert_eq!(SLOW_MS.load(Ordering::Relaxed), 500);
            let started = std::time::Instant::now();
            slow_step();
            assert!(
                started.elapsed() >= std::time::Duration::from_millis(400),
                "the helper's slow step is the parsed value, not the default"
            );

            // The handler's own wait uses the stored bound: a detail that never arrives costs the
            // bound and no more, which is what "ends the process instead of hanging" rests on.
            DONE.store(false, Ordering::Release);
            let started = std::time::Instant::now();
            wait_ms(BOUND_MS.load(Ordering::Relaxed));
            assert!(started.elapsed() < std::time::Duration::from_secs(2));
            // A helper that did arrive ends the wait at once rather than at the bound.
            DONE.store(true, Ordering::Release);
            let started = std::time::Instant::now();
            wait_ms(2_000);
            assert!(started.elapsed() < std::time::Duration::from_millis(100));
        }

        #[test]
        fn a_detail_that_did_not_arrive_names_why() {
            assert_eq!(detail_failure_reason(true, true), None);
            assert_eq!(
                detail_failure_reason(true, false),
                Some("the fault recorder's bound expired")
            );
            assert_eq!(detail_failure_reason(false, false), Some(HELPER_MISSING));
        }

        #[test]
        #[cfg(any(target_os = "linux", target_os = "macos"))] // the only platforms with a lookup
        fn a_known_address_names_its_mapping() {
            static DATA: [u8; 16] = [0; 16];
            let address = DATA.as_ptr() as usize;
            let mapping = mapping_for(address).expect("a static lives in a named mapping");
            assert!(!mapping.path.is_empty());
        }

        #[test]
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        fn an_unmapped_address_answers_no_known_mapping() {
            // Address 1 is below every user mapping on both supported platforms, and a null
            // dereference's address is below them too.
            assert!(mapping_for(1).is_none());
            assert!(mapping_for(0).is_none());
        }

        #[test]
        fn a_panic_is_only_named_by_a_fault_that_follows_soon_after_it() {
            // No panic recorded: nothing to name.
            assert_eq!(panic_behind(0, 0, 1_000_000_000), None);
            // A fault a moment after the panic is its death.
            assert_eq!(
                panic_behind(1_767_225_600, 10_000_000_000, 10_500_000_000),
                Some(1_767_225_600)
            );
            // A contained panic the process survived must not be named hours later.
            assert_eq!(panic_behind(1_767_225_600, 0, 3_600_000_000_000), None);
        }

        #[test]
        #[expect(unused_assignments)] // the chain is read back through a raw address
        fn the_frame_walk_follows_a_synthetic_chain_and_stops_at_the_bound() {
            let mut stack = [0_usize; 64];
            let base = stack.as_mut_ptr() as usize;
            // frame 0 at base: next = base + 16, return = 0x3000
            stack[0] = base + 16;
            stack[1] = 0x3000;
            stack[2] = base + 32;
            stack[3] = 0x4000;
            let regs = Regs {
                pc: 0x2000,
                sp: base - 16,
                fp: base,
                lr: 0,
            };
            let frames = walk(&regs, MAX_FRAMES);
            assert_eq!(frames, [0x2000, 0x3000, 0x4000]);
            let bounded = walk(&regs, 2);
            assert_eq!(bounded.len(), 2);
        }

        #[test]
        fn the_dying_path_and_the_writer_spell_one_instant_the_same_way() {
            // The handler cannot allocate, so it renders its own timestamp; the two must be the
            // same string or the crash record's `panic_time` would not match the panic event's.
            for (secs, nanos) in [
                (0_i64, 0_u32),
                (1_767_225_600, 1),
                (1_767_225_600, 123_456_789),
                (4_102_444_800, 999_999_999),
            ] {
                let mut buffer = [0_u8; 128];
                let mut out = Buf::new(&mut buffer);
                push_timestamp(&mut out, secs, nanos);
                let instant = chrono::DateTime::from_timestamp(secs, nanos).expect("in range");
                assert_eq!(
                    std::str::from_utf8(out.as_bytes()).unwrap(),
                    crate::trace::timestamp(instant)
                );
            }
        }

        #[test]
        fn a_full_fallback_pipe_is_skipped_instead_of_blocking() {
            let mut fds = [0_i32; 2];
            // SAFETY: `pipe` writes two open descriptors into the array.
            assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
            // SAFETY: `fcntl` on an open descriptor; non-blocking so filling it cannot hang here.
            unsafe { libc::fcntl(fds[1], libc::F_SETFL, libc::O_NONBLOCK) };
            assert!(writable_now(fds[1]), "an empty pipe takes a write");
            let chunk = [b'x'; 4096];
            loop {
                // SAFETY: the descriptor is open and the buffer outlives the call.
                let written = unsafe { libc::write(fds[1], chunk.as_ptr().cast(), chunk.len()) };
                if written <= 0 {
                    break;
                }
            }
            assert!(
                !writable_now(fds[1]),
                "a full pipe must be skipped: a dying process cannot wait for a reader"
            );
            // SAFETY: both descriptors are open and owned here.
            unsafe {
                libc::close(fds[0]);
                libc::close(fds[1]);
            }
        }

        #[test]
        #[serial_test::serial(trace_crash)] // CRASH_PATH and the capture descriptor are global
        fn the_drain_takes_the_pipes_unread_lines_into_the_file() {
            let _path = PathGuard;
            let tmp = tempfile::TempDir::new().unwrap();
            store_path(&crate::trace::path(tmp.path()));
            let mut fds = [0_i32; 2];
            // SAFETY: `pipe` writes two open descriptors into the array.
            assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
            // SAFETY: the descriptor is open and the buffer outlives the call.
            unsafe { libc::write(fds[1], b"one\ntwo".as_ptr().cast(), 7) };
            crate::trace::arm_capture_for_test(fds[0]);
            drain_capture();
            // SAFETY: both descriptors are open and owned here.
            unsafe {
                libc::close(fds[0]);
                libc::close(fds[1]);
            }
            let file = std::fs::read_to_string(crate::trace::path(tmp.path())).unwrap();
            let bodies: Vec<&str> = file
                .lines()
                .filter(|line| !line.starts_with(crate::trace::HEADER_PREFIX))
                .collect();
            assert_eq!(bodies, ["one", "two"]);
        }
    }
}
