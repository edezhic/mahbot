//! macOS privacy identity: MahBot's own grants, not its launcher's.
//!
//! macOS charges Accessibility, input posting and Screen Recording to the process's *responsible
//! process* — the terminal that started a bare binary, or the IDE that started it from a shell.
//! The binary carries its own application identity ([`BUNDLE_ID`], embedded from
//! `assets/MahBot-Info.plist` by `build.rs`); [`ensure_own_identity`] re-execs a daemon start with
//! responsibility disclaimed when it inherited another process, so tccd records every grant
//! against MahBot itself. The detached service, its shell commands and the updater's replacement
//! inherit that identity.

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt as _;

/// MahBot's bundle identifier, shared with the embedded `Info.plist`.
pub const BUNDLE_ID: &str = "com.mahbot.app";
/// The name macOS shows in System Settings and permission dialogs.
pub const DISPLAY_NAME: &str = "MahBot";

/// Set on the disclaimed re-exec so it cannot loop if the platform refuses the attribute.
const DISCLAIMED_ENV: &str = "MAHBOT_RESPONSIBILITY_DISCLAIMED";

/// Make this daemon its own responsible process before it takes the instance lock or detaches.
/// A no-op when MahBot already answers for itself and after the one re-exec; a failure leaves the
/// launch as it was and returns the reason for the caller to report and record, since a launch
/// that cannot claim its identity must still serve.
pub fn ensure_own_identity() -> Result<(), String> {
    if std::env::var_os(DISCLAIMED_ENV).is_some() {
        // SAFETY: `main` calls this before any thread exists; the marker belongs to this launch.
        unsafe { std::env::remove_var(DISCLAIMED_ENV) };
        return Ok(());
    }
    if is_own_responsible() {
        return Ok(());
    }
    // `POSIX_SPAWN_SETEXEC` replaces this image on success, so only a refusal gets here.
    reexec_disclaimed().map_err(|e| e.to_string())?;
    Err("the macOS identity re-exec returned without replacing the process".to_string())
}

/// Whether this process is its own responsible process. An absent private symbol is treated as
/// yes: there is no identity to disclaim against.
fn is_own_responsible() -> bool {
    let Some(symbol) = dlsym_symbol(c"responsibility_get_pid_responsible_for_pid") else {
        return true;
    };
    // SAFETY: the symbol is the system's `pid_t responsibility_get_pid_responsible_for_pid(pid_t)`,
    // called with this process's own pid.
    let responsible: unsafe extern "C" fn(libc::pid_t) -> libc::pid_t =
        unsafe { std::mem::transmute(symbol) };
    let own = libc::pid_t::try_from(std::process::id()).unwrap_or(-1);
    // SAFETY: a read-only self-query.
    unsafe { responsible(own) == own }
}

/// Re-exec this image in place with responsibility disclaimed. The process, its pid, its
/// descriptors and its environment (plus the loop marker) stay the same; only the image is
/// replaced, so a terminal launch still detaches afterwards and a readiness pipe stays open.
fn reexec_disclaimed() -> std::io::Result<()> {
    let set_disclaim = dlsym_symbol(c"responsibility_spawnattrs_setdisclaim")
        .ok_or_else(|| std::io::Error::other("the responsibility attribute is unavailable"))?;
    let exe = std::env::current_exe()?;
    let exe_c = CString::new(exe.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::other("the executable path holds a NUL"))?;
    let arg_strings = std::env::args_os()
        .map(|arg| CString::new(arg.as_bytes()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| std::io::Error::other("an argument holds a NUL"))?;
    let mut argv: Vec<*mut libc::c_char> = arg_strings
        .iter()
        .map(|arg| arg.as_ptr().cast_mut())
        .collect();
    argv.push(std::ptr::null_mut());

    let mut env: Vec<CString> = std::env::vars_os()
        .map(|(key, value)| {
            let mut bytes = key.as_bytes().to_vec();
            bytes.push(b'=');
            bytes.extend_from_slice(value.as_bytes());
            CString::new(bytes)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| std::io::Error::other("an environment entry holds a NUL"))?;
    env.push(CString::new(format!("{DISCLAIMED_ENV}=1")).expect("the marker holds no NUL"));
    let mut envp: Vec<*mut libc::c_char> =
        env.iter().map(|entry| entry.as_ptr().cast_mut()).collect();
    envp.push(std::ptr::null_mut());

    let mut attr: libc::posix_spawnattr_t = std::ptr::null_mut();
    // SAFETY: `attr` is initialized before any setter and destroyed on every path that returns.
    let init = unsafe { libc::posix_spawnattr_init(&raw mut attr) };
    if init != 0 {
        return Err(std::io::Error::from_raw_os_error(init));
    }
    let flags = libc::c_short::try_from(libc::POSIX_SPAWN_SETEXEC).expect("SETEXEC fits c_short");
    // SAFETY: `attr` was initialized above.
    let mut outcome = unsafe { libc::posix_spawnattr_setflags(&raw mut attr, flags) };
    if outcome == 0 {
        // SAFETY: `attr` is initialized; the symbol's signature is
        // `int responsibility_spawnattrs_setdisclaim(posix_spawnattr_t *, int)`.
        let disclaim: unsafe extern "C" fn(
            *mut libc::posix_spawnattr_t,
            libc::c_int,
        ) -> libc::c_int = unsafe { std::mem::transmute(set_disclaim) };
        // SAFETY: as above; `1` disclaims responsibility for the spawned image.
        outcome = unsafe { disclaim(&raw mut attr, 1) };
    }
    if outcome == 0 {
        let mut pid: libc::pid_t = 0;
        // SAFETY: every pointer is valid for the call and null file actions inherit every
        // descriptor; `POSIX_SPAWN_SETEXEC` replaces this image and does not return on success.
        outcome = unsafe {
            libc::posix_spawn(
                &raw mut pid,
                exe_c.as_ptr(),
                std::ptr::null(),
                &raw const attr,
                argv.as_ptr(),
                envp.as_ptr(),
            )
        };
    }
    // SAFETY: `attr` is still live and not destroyed on any other returning path.
    unsafe { libc::posix_spawnattr_destroy(&raw mut attr) };
    if outcome == 0 {
        return Err(std::io::Error::other(
            "posix_spawn returned without replacing the process",
        ));
    }
    Err(std::io::Error::from_raw_os_error(outcome))
}

/// A symbol from the process's loaded image, or `None` when this macOS does not export it.
fn dlsym_symbol(name: &'static std::ffi::CStr) -> Option<*mut libc::c_void> {
    // SAFETY: `RTLD_DEFAULT` searches the loaded image for the named symbol.
    let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!symbol.is_null()).then_some(symbol)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plist the build embeds is MahBot's own identity, with the usage strings TCC reads.
    #[test]
    fn the_embedded_identity_is_mahbots_own() {
        let plist = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/assets/MahBot-Info.plist"
        ))
        .expect("the identity plist is in the tree");
        assert!(
            plist.contains(&format!("<string>{BUNDLE_ID}</string>")),
            "{plist}"
        );
        assert!(
            plist.contains(&format!("<string>{DISPLAY_NAME}</string>")),
            "{plist}"
        );
        assert!(plist.contains("NSScreenCaptureUsageDescription"), "{plist}");
        assert!(plist.contains("NSMicrophoneUsageDescription"), "{plist}");
        let (major, minor) = crate::self_update::MACOS_FLOOR;
        assert!(
            plist.contains(&format!("<string>{major}.{minor}</string>")),
            "{plist}"
        );
    }
}
