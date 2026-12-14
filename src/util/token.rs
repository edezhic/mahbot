//! The process's access token and a SID out of one of its information classes: two callers read the
//! same facts, so the two-pass `GetTokenInformation` shape lives here once.

use windows_sys::Win32::Foundation::HANDLE;

/// The current process's access token, opened for querying only; the caller closes it.
pub(crate) fn open_process_token() -> anyhow::Result<HANDLE> {
    use windows_sys::Win32::Security::TOKEN_QUERY;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: `GetCurrentProcess` is a pseudo-handle; `token` is a local written only here.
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

pub(crate) fn token_sid(token: HANDLE, class: i32) -> anyhow::Result<Vec<u8>> {
    use windows_sys::Win32::Security::{GetTokenInformation, PSID};

    let mut len = 0_u32;
    // First pass: fails with ERROR_INSUFFICIENT_BUFFER by design; only `len` is used.
    // SAFETY: a null buffer of length 0 is the documented size query.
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
    // SAFETY: `buf` is writable for the length just reported.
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
    // SAFETY: both `TokenUser` (`TOKEN_USER`) and `TokenOwner` (`TOKEN_OWNER`) report a structure
    // whose only leading member is the SID pointer, read unaligned (a byte buffer gives no
    // alignment) out of `buf`, which outlives the copy.
    let sid = unsafe { buf.as_ptr().cast::<PSID>().read_unaligned() };
    copy_sid(sid)
}

pub(crate) fn copy_sid(sid: windows_sys::Win32::Security::PSID) -> anyhow::Result<Vec<u8>> {
    use windows_sys::Win32::Security::GetLengthSid;

    if sid.is_null() {
        anyhow::bail!("security descriptor reports no owner SID");
    }
    // SAFETY: `sid` is a valid SID whose buffer outlives this call.
    let len = unsafe { GetLengthSid(sid) };
    if len == 0 {
        return Err(anyhow::anyhow!(
            "GetLengthSid failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `GetLengthSid` reports the byte length; the SID is not mutated meanwhile.
    Ok(unsafe { std::slice::from_raw_parts(sid.cast::<u8>(), len as usize) }.to_vec())
}
