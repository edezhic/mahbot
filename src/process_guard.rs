//! Windows: refuse termination of the running service to the ordinary context.
//!
//! An agent's shell runs as the same account as the service, so `taskkill /F /IM mahbot.exe`,
//! `Stop-Process -Name mahbot -Force` and `wmic process … call terminate` all end a healthy
//! instance. Once the service owns the storage root — and before any agent work runs — it replaces
//! the access control list on **its own process object** with an explicit one:
//!
//! - the account it runs as keeps every right it has today except `PROCESS_TERMINATE`, so an
//!   attempt that must open the process to end it is refused, while everything else still works:
//!   the liveness query, the shell's memory ceiling over a run's tree, and a handle a parent
//!   already holds from the spawn it made;
//! - `SYSTEM` and the built-in `Administrators` group keep full access, so log-off, shutdown and
//!   restart still end the service, and an elevated administrator can always end a wedged
//!   instance;
//! - nothing else is granted, and the list is protected from inheritance, so no group grant from
//!   the token's default descriptor leaves the process killable behind a denied user entry.
//!
//! A *deny* entry is the wrong shape: a deny ACE is matched before allow ACEs and matches every
//! token carrying the account, so denying the account the right would also deny the elevated
//! token an administrator ends the process with.
//!
//! # What this is not
//!
//! - Not interception: the attempt is refused by the access check, before anything runs. An
//!   administrator's kill and the system's at a session end still go through, and so does a kill
//!   through a handle opened before the list was applied.
//! - Not a sandbox and not a privilege change: no token, integrity level, AppContainer or account
//!   is touched, and every other right over the process — suspending it, writing to it, reading
//!   it — stays as it was.
//! - Not a barrier against the owner's own rights: the list carries no `OWNER RIGHTS` entry, so
//!   the owning account keeps the implicit `READ_CONTROL` and `WRITE_DAC` and can re-permission
//!   the process and then end it. Accepted, and why the log line claims only what was applied.
//! - Not a cover for the rest of the product: only the process that holds the instance lock
//!   applies it, so CLI front-ends and the verbs dispatched before that lock stay killable, and a
//!   job object the shell holds still ends the whole tree it contains.
//! - Not a refusal where the ordinary context already carries administrative authority: an
//!   elevated installation hands its agent shells an elevated token, and on an account without a
//!   split token (UAC disabled, the built-in Administrator) the ordinary context is an
//!   administrator. Accepted: the grant that keeps a wedged instance removable is the same one
//!   that context matches.
//! - Windows only. macOS and Linux keep what they have: an agent's shell can still `kill` the
//!   service there. Threads are outside a process object's list, so `THREAD_TERMINATE` on one of
//!   the service's threads still ends it.

use tracing::{info, warn};

/// What [`apply`] did, for the start-up line [`Report::log`] writes once the logs store can hold
/// it: `Ok` — the process's own list now withholds termination from the owning account; `Err` —
/// the attempt failed and the service runs exactly as it did before this module existed.
#[derive(Clone, Debug)]
pub struct Report(Result<(), String>);

/// `PROCESS_TERMINATE` — the one right the ordinary context loses.
#[cfg(any(windows, test))]
const PROCESS_TERMINATE: u32 = 0x0001;

/// `PROCESS_ALL_ACCESS` — everything, which the administrative trustees keep and the ordinary
/// context keeps except termination. Spelled out rather than taken from the platform so the shape
/// is testable on every platform; the Windows build asserts the two agree.
#[cfg(any(windows, test))]
const PROCESS_ALL_ACCESS: u32 = 0x001F_FFFF;

#[cfg(windows)]
const _: () = assert!(
    PROCESS_TERMINATE == windows_sys::Win32::System::Threading::PROCESS_TERMINATE
        && PROCESS_ALL_ACCESS == windows_sys::Win32::System::Threading::PROCESS_ALL_ACCESS,
    "the spelled-out access masks must match the platform's"
);

/// The trustees of the service's own process, and the whole of them.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trustee {
    /// The account the service runs as — the context an agent's shell runs in too.
    OwningUser,
    /// The system: log-off, shutdown and restart must always reach the process.
    LocalSystem,
    /// The machine's administrators: a wedged instance must always be removable.
    Administrators,
}

/// The access each trustee is granted. Termination is cleared from the owning account's grant and
/// from nothing else: it keeps the query and read rights the product's own checks use (the
/// liveness query, the shell's memory ceiling) and every other right it has today.
#[cfg(any(windows, test))]
fn grants() -> [(Trustee, u32); 3] {
    [
        (Trustee::OwningUser, PROCESS_ALL_ACCESS & !PROCESS_TERMINATE),
        (Trustee::LocalSystem, PROCESS_ALL_ACCESS),
        (Trustee::Administrators, PROCESS_ALL_ACCESS),
    ]
}

/// Refuse termination of this process to the ordinary context. Called once, after the instance owns
/// the storage root and before any agent work runs; a failure is recorded, never raised, so the
/// service starts exactly as it would have without this module. `None` where the platform has no
/// such mechanism: nothing was attempted and nothing is said.
#[must_use]
pub fn apply() -> Option<Report> {
    #[cfg(windows)]
    let report = Some(Report(restrict_termination()));
    #[cfg(not(windows))]
    let report = None;
    report
}

impl Report {
    /// The start-up line: an ordinary one for the applied list, a warning (the issues view) when it
    /// could not be applied.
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

    // Built after every SID exists and never moved afterwards: each entry points into the buffer
    // that owns its SID.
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
    // SAFETY: every entry points at a SID owned above, all of which outlive the call.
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
    // SAFETY: `acl` is the list the call above just allocated; the process pseudo-handle always
    // carries full access to this process, WRITE_DAC included.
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

/// A Win32 error code as the message the system has for it.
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
        // SAFETY: the buffer is `SECURITY_MAX_SID_SIZE` bytes — what `len` reports — and the call
        // writes at most that.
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

    /// The SID itself, for an access entry to point at. Read-only: the entries are input.
    fn ptr(&self) -> windows_sys::Win32::Security::PSID {
        self.bytes.as_ptr() as windows_sys::Win32::Security::PSID
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Termination is withheld from the owning account and kept by the two trustees that must
    /// always be able to end a wedged instance and to reach the process at a session end — and
    /// nothing else is withheld: the query and read rights the product's own checks open the
    /// service with are kept. Asserted over every grant, so a fourth trustee cannot quietly carry
    /// the right.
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
