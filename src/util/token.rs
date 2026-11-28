//! The current process's access token, and the SID bytes of one of its information classes.
//!
//! Two callers read the same facts off this process's own token — the temp root's ownership check
//! (`temp`) and the termination refusal's access list (`process_guard`) — so the two-pass
//! `GetTokenInformation` shape lives here once.

use windows_sys::Win32::Foundation::HANDLE;

/// The current process's access token, opened for querying only. The caller closes it.
pub(crate) fn open_process_token() -> anyhow::Result<HANDLE> {
    use windows_sys::Win32::Security::TOKEN_QUERY;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    // A null handle: `HANDLE` is a pointer in `windows_sys`.
    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: `GetCurrentProcess` is a pseudo-handle (no close needed) and
    // `token` is a distinct local written only by the call.
    let opened = unsafe {
        OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_QUERY,
            std::ptr::addr_of_mut!(token),
        )
    };
    if opened == 0 {
        return Err(anyhow::anyhow!(
            "OpenProcessToken failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(token)
}

/// The SID bytes of a token's `TokenUser`/`TokenOwner` information class, copied out of a two-pass
/// `GetTokenInformation` buffer.
pub(crate) fn token_sid(token: HANDLE, class: i32) -> anyhow::Result<Vec<u8>> {
    use windows_sys::Win32::Security::{GetTokenInformation, PSID};

    let mut len = 0_u32;
    // First pass: the call is expected to fail with ERROR_INSUFFICIENT_BUFFER,
    // so its return value is only informational — `len` is what is used.
    // SAFETY: a null buffer with length 0 is the documented size query.
    unsafe {
        GetTokenInformation(
            token,
            class,
            std::ptr::null_mut(),
            0,
            std::ptr::addr_of_mut!(len),
        );
    }
    if len == 0 {
        return Err(anyhow::anyhow!(
            "GetTokenInformation({class}) size query failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let mut buf = vec![0_u8; len as usize];
    // SAFETY: `buf` is a valid writable allocation of the length just reported.
    let ok = unsafe {
        GetTokenInformation(
            token,
            class,
            buf.as_mut_ptr().cast(),
            len,
            std::ptr::addr_of_mut!(len),
        )
    };
    if ok == 0 {
        return Err(anyhow::anyhow!(
            "GetTokenInformation({class}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: both `TokenUser` (`TOKEN_USER`) and `TokenOwner` (`TOKEN_OWNER`)
    // report a structure whose only leading member is the SID pointer, so the
    // buffer's first word is it. It is read unaligned because the byte buffer
    // carries no alignment guarantee, and the SID it points at lives inside
    // `buf`, which outlives the copy.
    let sid = unsafe { buf.as_ptr().cast::<PSID>().read_unaligned() };
    copy_sid(sid)
}

/// Copy a SID's bytes out of the structure that owns them.
pub(crate) fn copy_sid(sid: windows_sys::Win32::Security::PSID) -> anyhow::Result<Vec<u8>> {
    use windows_sys::Win32::Security::GetLengthSid;

    if sid.is_null() {
        anyhow::bail!("security descriptor reports no owner SID");
    }
    // SAFETY: `sid` points at a valid SID owned by a buffer that outlives this call.
    let len = unsafe { GetLengthSid(sid) };
    if len == 0 {
        return Err(anyhow::anyhow!(
            "GetLengthSid failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `GetLengthSid` reports the SID's byte length and the SID is not
    // mutated for the duration of the copy.
    Ok(unsafe { std::slice::from_raw_parts(sid.cast::<u8>(), len as usize) }.to_vec())
}
