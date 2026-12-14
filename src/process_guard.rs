//! Windows: refuse termination of the running service to the ordinary context.
//!
//! An agent's shell runs as the service's account, so `taskkill /F /IM mahbot.exe` ends a healthy
//! instance. Once the service owns the storage root it replaces the access list on its own process
//! object: the owning account keeps every right except `PROCESS_TERMINATE` (the liveness query and
//! the shell's memory ceiling keep working), `SYSTEM` and `Administrators` keep full access,
//! nothing else is granted and inheritance is off — no group grant from the token's default
//! descriptor leaves the process killable. A *deny* entry would also deny the elevated
//! token an administrator ends the process with.
//!
//! Not interception — an administrator's kill, a session end and a kill through an earlier handle
//! still go through. Not a sandbox: no token or account is touched. Not a barrier against the
//! owner: with no `OWNER RIGHTS` entry it keeps `WRITE_DAC` and can re-permission, then end it. Not
//! a cover for the rest: only the instance-lock holder applies it. Not a refusal where the ordinary
//! context is already administrative (elevated token, UAC off): that grant is what keeps a wedged
//! instance removable. Windows only: elsewhere `kill` works, and `THREAD_TERMINATE` on a service
//! thread still ends it.

use tracing::{info, warn};

/// What [`apply`] did, for the start-up line [`Report::log`] writes once the logs store can hold
/// it: `Ok` — termination is now withheld from the owning account; `Err` — nothing changed.
#[derive(Clone, Debug)]
pub struct Report(Result<(), String>);

/// `PROCESS_TERMINATE` — the one right the ordinary context loses.
#[cfg(any(windows, test))]
const PROCESS_TERMINATE: u32 = 0x0001;

/// `PROCESS_ALL_ACCESS` — spelled out so the shape is testable everywhere; the Windows build
/// asserts they agree.
#[cfg(any(windows, test))]
const PROCESS_ALL_ACCESS: u32 = 0x001F_FFFF;

#[cfg(windows)]
const _: () = assert!(
    PROCESS_TERMINATE == windows_sys::Win32::System::Threading::PROCESS_TERMINATE
        && PROCESS_ALL_ACCESS == windows_sys::Win32::System::Threading::PROCESS_ALL_ACCESS,
    "the spelled-out access masks must match the platform's"
);

/// The trustees of the service's own process.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trustee {
    /// The account the service runs as — the context an agent's shell runs in too.
    OwningUser,
    /// Log-off, shutdown and restart must always reach the process.
    LocalSystem,
    /// A wedged instance must always be removable.
    Administrators,
}

/// Termination is cleared from the owning account's grant and nothing else.
#[cfg(any(windows, test))]
fn grants() -> [(Trustee, u32); 3] {
    [
        (Trustee::OwningUser, PROCESS_ALL_ACCESS & !PROCESS_TERMINATE),
        (Trustee::LocalSystem, PROCESS_ALL_ACCESS),
        (Trustee::Administrators, PROCESS_ALL_ACCESS),
    ]
}

/// Called once, after the instance owns the storage root; a failure is recorded, never raised.
/// `None` where the platform has no mechanism.
#[must_use]
pub fn apply() -> Option<Report> {
    #[cfg(windows)]
    let report = Some(Report(restrict_termination()));
    #[cfg(not(windows))]
    let report = None;
    report
}

impl Report {
    /// The start-up line: ordinary when applied, a warning when not.
    pub fn log(&self) {
        match &self.0 {
            Ok(()) => info!(
                "Termination of this service is refused to the owning account: PROCESS_TERMINATE \
                 is withheld from its grant and kept by SYSTEM and the Administrators group, while \
                 every other right over the process is left as it was"
            ),
            Err(reason) => warn!(
                %reason,
                "Termination of this service is NOT restricted: the access list could not be \
                 applied, so an ordinary kill still ends it"
            ),
        }
    }
}

/// The applied list, or the reason it could not be applied.
#[cfg(windows)]
fn restrict_termination() -> Result<(), String> {
    use windows_sys::Win32::Foundation::{ERROR_SUCCESS, LocalFree};
    use windows_sys::Win32::Security::Authorization::{
        EXPLICIT_ACCESS_W, NO_MULTIPLE_TRUSTEE, SE_KERNEL_OBJECT, SET_ACCESS, SetEntriesInAclW,
        SetSecurityInfo, TRUSTEE_IS_SID, TRUSTEE_IS_USER, TRUSTEE_IS_WELL_KNOWN_GROUP, TRUSTEE_W,
    };
    use windows_sys::Win32::Security::{
        ACL, DACL_SECURITY_INFORMATION, NO_INHERITANCE, PROTECTED_DACL_SECURITY_INFORMATION, PSID,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let system = Sid::well_known(Sid::LOCAL_SYSTEM)?;
    let administrators = Sid::well_known(Sid::ADMINISTRATORS)?;
    let user = Sid::of_current_user()?;

    // Each entry points into the buffer owning its SID; neither may move.
    let entries: Vec<EXPLICIT_ACCESS_W> = grants()
        .into_iter()
        .map(|(trustee, mask)| {
            let (sid, kind): (PSID, _) = match trustee {
                Trustee::OwningUser => (user.ptr(), TRUSTEE_IS_USER),
                Trustee::LocalSystem => (system.ptr(), TRUSTEE_IS_USER),
                Trustee::Administrators => (administrators.ptr(), TRUSTEE_IS_WELL_KNOWN_GROUP),
            };
            EXPLICIT_ACCESS_W {
                grfAccessPermissions: mask,
                grfAccessMode: SET_ACCESS,
                grfInheritance: NO_INHERITANCE,
                Trustee: TRUSTEE_W {
                    pMultipleTrustee: std::ptr::null_mut(),
                    MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
                    TrusteeForm: TRUSTEE_IS_SID,
                    TrusteeType: kind,
                    ptstrName: sid.cast(),
                },
            }
        })
        .collect();

    let mut acl: *mut ACL = std::ptr::null_mut();
    // SAFETY: every entry points at a SID owned above, alive across the call.
    let built = unsafe {
        SetEntriesInAclW(
            u32::try_from(entries.len()).expect("three entries"),
            entries.as_ptr(),
            std::ptr::null(),
            &raw mut acl,
        )
    };
    if built != ERROR_SUCCESS {
        return Err(format!("SetEntriesInAclW: {}", error_text(built)));
    }
    // SAFETY: `acl` was just allocated; the pseudo-handle carries full access, WRITE_DAC included.
    let applied = unsafe {
        SetSecurityInfo(
            GetCurrentProcess(),
            SE_KERNEL_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            acl,
            std::ptr::null_mut(),
        )
    };
    // SAFETY: `acl` came from `SetEntriesInAclW` and is not used again.
    unsafe { LocalFree(acl.cast()) };
    if applied != ERROR_SUCCESS {
        return Err(format!("SetSecurityInfo: {}", error_text(applied)));
    }
    Ok(())
}

/// A Win32 error code as the system's message for it.
#[cfg(windows)]
fn error_text(code: u32) -> String {
    std::io::Error::from_raw_os_error(code.cast_signed()).to_string()
}

/// One SID's bytes, which an access entry points at.
#[cfg(windows)]
struct Sid {
    bytes: Vec<u8>,
}

#[cfg(windows)]
impl Sid {
    const LOCAL_SYSTEM: windows_sys::Win32::Security::WELL_KNOWN_SID_TYPE =
        windows_sys::Win32::Security::WinLocalSystemSid;
    const ADMINISTRATORS: windows_sys::Win32::Security::WELL_KNOWN_SID_TYPE =
        windows_sys::Win32::Security::WinBuiltinAdministratorsSid;

    fn well_known(kind: windows_sys::Win32::Security::WELL_KNOWN_SID_TYPE) -> Result<Self, String> {
        use windows_sys::Win32::Security::{CreateWellKnownSid, SECURITY_MAX_SID_SIZE};

        let mut bytes = vec![0u8; SECURITY_MAX_SID_SIZE as usize];
        let mut len = SECURITY_MAX_SID_SIZE;
        // SAFETY: the buffer is `SECURITY_MAX_SID_SIZE` bytes and the call writes at most that.
        let created = unsafe {
            CreateWellKnownSid(
                kind,
                std::ptr::null_mut(),
                bytes.as_mut_ptr().cast(),
                &raw mut len,
            )
        };
        if created == 0 {
            return Err(format!(
                "CreateWellKnownSid({kind}): {}",
                std::io::Error::last_os_error()
            ));
        }
        bytes.truncate(len as usize);
        Ok(Self { bytes })
    }

    /// The account this process's own token runs as.
    fn of_current_user() -> Result<Self, String> {
        use crate::util::token::{open_process_token, token_sid};
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::Security::TokenUser;

        let token = open_process_token().map_err(|e| format!("{e:#}"))?;
        let bytes = token_sid(token, TokenUser);
        // SAFETY: the handle came from `open_process_token` and is not used again.
        unsafe { CloseHandle(token) };
        Ok(Self {
            bytes: bytes.map_err(|e| format!("{e:#}"))?,
        })
    }

    /// The SID, for an access entry to point at.
    fn ptr(&self) -> windows_sys::Win32::Security::PSID {
        self.bytes.as_ptr() as windows_sys::Win32::Security::PSID
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Termination is withheld from the owning account alone — over every grant, so a fourth
    /// trustee cannot carry it.
    #[test]
    fn termination_is_the_only_right_the_owning_account_loses() {
        for (trustee, mask) in grants() {
            if matches!(trustee, Trustee::LocalSystem | Trustee::Administrators) {
                assert_eq!(
                    mask, PROCESS_ALL_ACCESS,
                    "{trustee:?} must keep full access"
                );
            } else {
                assert_eq!(
                    mask,
                    PROCESS_ALL_ACCESS & !PROCESS_TERMINATE,
                    "{trustee:?} must keep every right except termination"
                );
            }
        }
    }
}
