//! Start at login: the product's own registration with the operating system.
//!
//! The installer picks the one registration a host gets: the system unit ([`SYSTEM_UNIT`]) on a
//! Linux host with no graphical system, a login entry everywhere else — never both, or two copies
//! start. Each platform keeps one fixed identity, so a start re-points the same entry.

use std::path::Path;

use anyhow::Context as _;

/// The system unit the installer registers on a Linux host with no graphical system.
const SYSTEM_UNIT: &str = "/etc/systemd/system/mahbot.service";

const UNIT_NAME: &str = "mahbot.service";

/// The symlink systemd enables a unit with: a `systemctl disable`d unit keeps its file and boots
/// nothing.
const SYSTEM_UNIT_ENABLED: &str = "/etc/systemd/system/multi-user.target.wants/mahbot.service";

/// Where `systemctl mask --runtime` leaves its link: a mask for the running session only.
const SYSTEM_UNIT_RUNTIME: &str = "/run/systemd/system/mahbot.service";

/// Whether the installer left its unit here at all, a mask included (which registration, not
/// whether enabled).
pub(crate) fn system_unit_installed() -> bool {
    cfg!(target_os = "linux")
        && unit_installed(Path::new(SYSTEM_UNIT), Path::new(SYSTEM_UNIT_RUNTIME))
}

pub(crate) fn system_unit_enabled() -> bool {
    cfg!(target_os = "linux") && Path::new(SYSTEM_UNIT_ENABLED).exists()
}

/// The mask on this host's unit, when the owner put one there: the one state in which nothing
/// registers at login.
pub(crate) fn system_unit_mask() -> Option<Mask> {
    if cfg!(target_os = "linux") {
        host_mask(Path::new(SYSTEM_UNIT), Path::new(SYSTEM_UNIT_RUNTIME))
    } else {
        None
    }
}

const MASKED_AT_LOGIN: &str = "nothing registers at login while the mask stays";

pub(crate) fn masked_at_login(mask: Mask) -> String {
    format!("{MASKED_AT_LOGIN}; run `{}` to undo it", mask.undo())
}

/// Whether the installer's unit is there at all; paths are parameters so a test can use its own.
fn unit_installed(unit: &Path, runtime: &Path) -> bool {
    unit.is_file() || host_mask(unit, runtime).is_some()
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Mask {
    /// A link to `/dev/null` in the unit's own place.
    DevNull,
    /// The same, for the running session only.
    DevNullRuntime,
    /// A link to nothing in the unit's own place: the manager calls it `not-found` and `systemctl
    /// unmask` leaves it.
    Dangling,
    /// The same, for the running session only.
    DanglingRuntime,
}

impl Mask {
    pub(crate) fn undo(self) -> String {
        match self {
            Self::DevNull => format!("sudo systemctl unmask {UNIT_NAME}"),
            Self::DevNullRuntime => format!("sudo systemctl unmask --runtime {UNIT_NAME}"),
            Self::Dangling => format!("sudo rm {SYSTEM_UNIT}"),
            Self::DanglingRuntime => format!("sudo rm {SYSTEM_UNIT_RUNTIME}"),
        }
    }
}

/// The mask the host carries: the unit's own place first, else one that lives only for the running
/// session. A unit file, a directory, an alias link and a broken unit are not masks.
fn host_mask(unit: &Path, runtime: &Path) -> Option<Mask> {
    if let Some(mask) = mask_at(unit, false) {
        return Some(mask);
    }
    if nothing_at(unit) {
        return mask_at(runtime, true);
    }
    None
}

/// The mask `path` is, for the unit's own place or the running session's.
fn mask_at(path: &Path, runtime: bool) -> Option<Mask> {
    // A link's target names its own directory when it is relative, as it does for systemd.
    let target = std::fs::read_link(path).ok()?;
    let target = match path.parent() {
        Some(dir) => dir.join(target),
        None => target,
    };
    if std::fs::canonicalize(&target).is_ok_and(|real| real == Path::new("/dev/null")) {
        Some(if runtime {
            Mask::DevNullRuntime
        } else {
            Mask::DevNull
        })
    } else if nothing_at(&target) {
        Some(if runtime {
            Mask::DanglingRuntime
        } else {
            Mask::Dangling
        })
    } else {
        // A link to a unit that is there is an alias; one unresolvable otherwise is a broken unit,
        // not a mask.
        None
    }
}

fn nothing_at(path: &Path) -> bool {
    matches!(
        std::fs::symlink_metadata(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound
    )
}

/// Keep the system's registration true to the installer's choice and to the running binary; a no-op
/// for a copy built from sources. With the unit in place — masked included — the login entry is
/// only ever removed: one beside it would start two copies.
pub fn reconcile() {
    if !crate::self_update::is_published_copy() {
        return;
    }
    if decision()
        && let Some(mask) = system_unit_mask()
    {
        tracing::info!(
            "MahBot's service unit is masked on this host: {}",
            masked_at_login(mask)
        );
    }
    let outcome = if system_unit_installed() || !decision() {
        platform::remove()
    } else {
        std::env::current_exe()
            .map_err(anyhow::Error::from)
            .and_then(|exe| platform::ensure(&exe))
    };
    if let Err(e) = outcome {
        tracing::warn!(error = %e, "the login registration could not be kept true");
    }
}

/// What a read of the login registration answered; `None` for each = unknown, never "off".
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoginRead {
    pub(crate) registered: Option<bool>,
    pub(crate) mask: Option<Mask>,
}

/// Whether the system reports a registration that will start the product at login, read with the
/// mask that overrides it. A disabled entry and a masked unit read `false`; an unrun probe `None`.
pub(crate) fn read_login() -> LoginRead {
    let mask = system_unit_mask();
    LoginRead {
        registered: if mask.is_some() {
            Some(false)
        } else if system_unit_enabled() {
            Some(true)
        } else {
            platform::registered()
        },
        mask,
    }
}

/// Apply the owner's choice: remove everything, or (re)write the registration and clear a
/// system-side disable. Where the installer left its unit the start is the service manager's to set
/// — the switch cannot enable a disabled unit (that needs root) and must not claim it did.
pub(crate) fn set_enabled(enabled: bool) -> anyhow::Result<Option<bool>> {
    if let Some(mask) = system_unit_mask() {
        anyhow::bail!(
            "MahBot's service unit is masked on this host, so {}",
            masked_at_login(mask)
        );
    }
    if system_unit_installed() {
        anyhow::bail!(
            "MahBot is registered as a system service, and its start is the service manager's to \
             set — run `sudo systemctl {} mahbot.service`",
            if enabled {
                "enable --now"
            } else {
                "disable --now"
            }
        );
    }
    if enabled {
        let exe = std::env::current_exe().context("the running program's path is unknown")?;
        platform::enable(&exe)?;
    } else {
        platform::remove()?;
    }
    Ok(platform::registered())
}

fn decision() -> bool {
    crate::config::flag_on(crate::config::CONFIG.autolaunch().as_deref())
}

/// The one identity the registration has on macOS: the launchd label, and the file that carries it.
#[cfg_attr(not(target_os = "macos"), expect(dead_code))]
const LABEL: &str = "com.mahbot.autostart";

#[cfg_attr(not(target_os = "macos"), expect(dead_code))]
fn xml_escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg_attr(not(target_os = "macos"), expect(dead_code))]
fn plist_text(exe: &Path) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>{label}</string>
	<key>ProgramArguments</key>
	<array>
		<string>{program}</string>
		<string>{login}</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
</dict>
</plist>
"#,
        label = LABEL,
        program = xml_escaped(&exe.to_string_lossy()),
        login = crate::cli::LOGIN_START_ARG,
    )
}

/// Whether a `launchctl print-disabled` dump carries a disable for `label`: a line of the form
/// `"<label>" => disabled` is a disable; `=> enabled` or no line is not.
#[cfg_attr(not(target_os = "macos"), expect(dead_code))]
fn launchctl_override_disabled(dump: &str, label: &str) -> bool {
    let quoted = format!("\"{label}\"");
    dump.lines().any(|line| {
        let Some((name, state)) = line.trim().split_once("=>") else {
            return false;
        };
        name.trim() == quoted && state.trim() == "disabled"
    })
}

/// The XDG autostart entry for `exe`; a disabled entry carries `Hidden` and
/// `X-GNOME-Autostart-enabled`.
#[cfg_attr(not(all(unix, not(target_os = "macos"))), expect(dead_code))]
fn desktop_entry_text(exe: &Path, enabled: bool) -> String {
    let mut text = format!(
        "[Desktop Entry]\nType=Application\nName=MahBot\nComment=Start MahBot at login\nExec={program} {login}\nTerminal=false\nX-GNOME-Autostart-enabled={state}\n",
        program = crate::util::desktop_entry::exec_argument(exe),
        login = crate::cli::LOGIN_START_ARG,
        state = if enabled { "true" } else { "false" },
    );
    if !enabled {
        text.push_str("Hidden=true\n");
    }
    text
}

/// Whether a desktop entry carries the owner's system-side disable (values read
/// case-insensitively).
#[cfg_attr(not(all(unix, not(target_os = "macos"))), expect(dead_code))]
fn desktop_disabled(text: &str) -> bool {
    text.lines().any(|line| {
        let Some((key, value)) = line.split_once('=') else {
            return false;
        };
        let (key, value) = (key.trim(), value.trim());
        match key {
            "Hidden" => value.eq_ignore_ascii_case("true") || value == "1",
            "X-GNOME-Autostart-enabled" => value.eq_ignore_ascii_case("false") || value == "0",
            _ => false,
        }
    })
}

/// The `Run` value's data: the quoted program path (it can hold spaces) and the login word.
#[cfg_attr(not(windows), expect(dead_code))]
fn windows_command(exe: &Path) -> String {
    format!(
        "\"{}\" {}",
        exe.to_string_lossy(),
        crate::cli::LOGIN_START_ARG
    )
}

/// Whether the startup manager's record disables the entry: its first byte is odd when disabled,
/// even when enabled.
#[cfg_attr(not(windows), expect(dead_code))]
fn startup_approved_disabled(record: &[u8]) -> bool {
    record.first().is_some_and(|flag| flag & 1 == 1)
}

/// The startup manager's record for an entry the owner has not disabled: the "enabled" flag and a
/// zeroed `FILETIME`, which the system stamps only when it disables one.
#[cfg_attr(not(windows), expect(dead_code))]
const STARTUP_APPROVED_ENABLED: [u8; 12] = [0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// Write `text` through a temp file and a rename, so a login never reads half a file; the mode is
/// explicit for launchd.
#[cfg(unix)]
fn write_atomic(path: &Path, text: &str) -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = path
        .parent()
        .context("the registration's directory is unknown")?;
    std::fs::create_dir_all(dir)
        .with_context(|| format!("{} could not be created", dir.display()))?;
    let tmp = dir.join(format!(".mahbot-{}.tmp", std::process::id()));
    let outcome = (|| {
        std::fs::write(&tmp, text)
            .with_context(|| format!("{} could not be written", tmp.display()))?;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644))
            .with_context(|| format!("{} could not be given its mode", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("{} could not be put in place", path.display()))
    })();
    if outcome.is_err() {
        // Nothing sweeps this directory, so a failed write must not leave the temp file.
        let _ = std::fs::remove_file(&tmp);
    }
    outcome
}

#[cfg(unix)]
fn remove_file_if_present(path: &Path) -> anyhow::Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("{} could not be removed", path.display())),
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::path::{Path, PathBuf};

    use anyhow::Context as _;

    use super::{LABEL, launchctl_override_disabled, plist_text, remove_file_if_present};

    /// The owner's own uid: the per-user launchd domain is keyed by it.
    fn uid() -> u32 {
        // SAFETY: `getuid` takes no arguments and has no preconditions.
        unsafe { libc::getuid() }
    }

    /// The agent's file under `~/Library/LaunchAgents`.
    fn plist_path() -> anyhow::Result<PathBuf> {
        let home = directories::UserDirs::new()
            .context("the home directory is unknown")?
            .home_dir()
            .to_path_buf();
        Ok(home
            .join("Library")
            .join("LaunchAgents")
            .join(format!("{LABEL}.plist")))
    }

    pub(super) fn registered() -> Option<bool> {
        let path = plist_path().ok()?;
        match std::fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() => {
                // An entry whose disable cannot be read is not known to start anything.
                Some(!disabled_by_system()?)
            }
            Ok(_) => Some(false),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(false),
            Err(_) => None,
        }
    }

    /// Write the agent unless it is already exactly right; the disable lives in launchd's database,
    /// so a rewrite keeps it.
    pub(super) fn ensure(exe: &Path) -> anyhow::Result<()> {
        let path = plist_path()?;
        let text = plist_text(exe);
        if std::fs::read_to_string(&path).is_ok_and(|current| current == text) {
            return Ok(());
        }
        super::write_atomic(&path, &text)
    }

    pub(super) fn enable(exe: &Path) -> anyhow::Result<()> {
        let path = plist_path()?;
        super::write_atomic(&path, &plist_text(exe))?;
        clear_system_disable();
        // The switch reports what the system holds, so the clear is judged by the database, not the
        // exit status. An unreadable database is not a refusal to allow the login item.
        anyhow::ensure!(
            disabled_by_system() != Some(true),
            "macOS still has the login item disabled — allow MahBot in System Settings › General › Login Items"
        );
        Ok(())
    }

    pub(super) fn remove() -> anyhow::Result<()> {
        remove_file_if_present(&plist_path()?)
    }

    /// Whether launchd's override database disables `LABEL` — the state System Settings' "Allow in
    /// the Background" switch writes. `None` when unreadable, which is not "not disabled".
    fn disabled_by_system() -> Option<bool> {
        let output = std::process::Command::new("/bin/launchctl")
            .args(["print-disabled", &format!("gui/{}", uid())])
            .output()
            .ok()?;
        output
            .status
            .success()
            .then(|| launchctl_override_disabled(&String::from_utf8_lossy(&output.stdout), LABEL))
    }

    /// Clear the database's disable. Best effort: the caller judges by what the database then
    /// holds.
    fn clear_system_disable() {
        let result = std::process::Command::new("/bin/launchctl")
            .args(["enable", &format!("gui/{}/{LABEL}", uid())])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        match result {
            Ok(status) if status.success() => {}
            Ok(status) => tracing::debug!(%status, "launchctl could not clear the login disable"),
            Err(e) => {
                tracing::debug!(error = %e, "launchctl could not run to clear the login disable");
            }
        }
    }
}

#[cfg(windows)]
mod platform {
    use std::path::Path;

    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_CREATE_SUB_KEY, KEY_QUERY_VALUE, KEY_SET_VALUE, REG_BINARY,
        REG_OPTION_NON_VOLATILE, REG_SAM_FLAGS, REG_SZ, REG_VALUE_TYPE, RegCloseKey,
        RegCreateKeyExW, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
    };

    use super::{STARTUP_APPROVED_ENABLED, startup_approved_disabled, windows_command};
    use crate::util::registry::{os_reason, utf16_bytes, utf16_text, wide};

    const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    /// The record the system's own startup manager reads and writes; the owner's disable lives
    /// here.
    const APPROVED_KEY: &str =
        r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";
    const VALUE: &str = "MahBot";

    pub(super) fn registered() -> Option<bool> {
        match read(RUN_KEY, VALUE) {
            Ok(None) => Some(false),
            Ok(Some(_)) => disabled_by_system().ok().map(|disabled| !disabled),
            Err(_) => None,
        }
    }

    pub(super) fn ensure(exe: &Path) -> anyhow::Result<()> {
        let want = windows_command(exe);
        if read_string(RUN_KEY, VALUE)?.as_deref() != Some(want.as_str()) {
            write(RUN_KEY, VALUE, REG_SZ, &utf16_bytes(&want))?;
        }
        Ok(())
    }

    /// Write the `Run` value and an enabled startup-manager record — the value alone does not clear
    /// a Task Manager disable.
    pub(super) fn enable(exe: &Path) -> anyhow::Result<()> {
        write(RUN_KEY, VALUE, REG_SZ, &utf16_bytes(&windows_command(exe)))?;
        write(APPROVED_KEY, VALUE, REG_BINARY, &STARTUP_APPROVED_ENABLED)
    }

    /// Remove both values, so a later re-registration is not silently disabled. A missing value is
    /// not an error.
    pub(super) fn remove() -> anyhow::Result<()> {
        delete(RUN_KEY, VALUE)?;
        delete(APPROVED_KEY, VALUE)
    }

    fn disabled_by_system() -> anyhow::Result<bool> {
        Ok(read(APPROVED_KEY, VALUE)?.is_some_and(|record| startup_approved_disabled(&record)))
    }

    fn read(key_path: &str, name: &str) -> anyhow::Result<Option<Vec<u8>>> {
        let Some(key) = open(key_path, KEY_QUERY_VALUE)? else {
            return Ok(None);
        };
        let outcome = query(key, name);
        // SAFETY: `key` came from `open` and nothing uses it after this.
        unsafe { RegCloseKey(key) };
        outcome
    }

    fn read_string(key_path: &str, name: &str) -> anyhow::Result<Option<String>> {
        Ok(read(key_path, name)?.map(|data| utf16_text(&data)))
    }

    fn query(key: HKEY, name: &str) -> anyhow::Result<Option<Vec<u8>>> {
        let name = wide(name);
        let mut kind: REG_VALUE_TYPE = 0;
        let mut size: u32 = 0;
        // SAFETY: a size query — no data pointer — as the API documents.
        let status = unsafe {
            RegQueryValueExW(
                key,
                name.as_ptr(),
                std::ptr::null(),
                &raw mut kind,
                std::ptr::null_mut(),
                &raw mut size,
            )
        };
        if status == ERROR_FILE_NOT_FOUND {
            return Ok(None);
        }
        if status != ERROR_SUCCESS {
            anyhow::bail!(os_reason(
                "a login registration value could not be read",
                status
            ));
        }
        let mut data = vec![0u8; size as usize];
        let mut read = size;
        // SAFETY: `data` holds `size` bytes and `read` tells the API how many of them it may fill.
        let status = unsafe {
            RegQueryValueExW(
                key,
                name.as_ptr(),
                std::ptr::null(),
                &raw mut kind,
                data.as_mut_ptr(),
                &raw mut read,
            )
        };
        if status != ERROR_SUCCESS {
            anyhow::bail!(os_reason(
                "a login registration value could not be read",
                status
            ));
        }
        data.truncate(read as usize);
        Ok(Some(data))
    }

    fn write(key_path: &str, name: &str, kind: REG_VALUE_TYPE, data: &[u8]) -> anyhow::Result<()> {
        let key = create(key_path)?;
        let outcome = store(key, name, kind, data);
        // SAFETY: `key` came from `create` and nothing uses it after this.
        unsafe { RegCloseKey(key) };
        outcome
    }

    fn open(key_path: &str, access: REG_SAM_FLAGS) -> anyhow::Result<Option<HKEY>> {
        let path = wide(key_path);
        let mut key: HKEY = std::ptr::null_mut();
        // SAFETY: `path` is a NUL-terminated UTF-16 string that outlives the call, and `key` is
        // ours to fill.
        let status =
            unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, path.as_ptr(), 0, access, &raw mut key) };
        match status {
            ERROR_SUCCESS => Ok(Some(key)),
            ERROR_FILE_NOT_FOUND => Ok(None),
            _ => anyhow::bail!(os_reason(
                "the login registration's key could not be opened",
                status
            )),
        }
    }

    fn create(key_path: &str) -> anyhow::Result<HKEY> {
        let path = wide(key_path);
        let mut key: HKEY = std::ptr::null_mut();
        let mut disposition = 0;
        // SAFETY: `path` outlives the call, `key` and `disposition` are ours to fill, and the
        // default security attribute is the process's own.
        let status = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                path.as_ptr(),
                0,
                std::ptr::null(),
                REG_OPTION_NON_VOLATILE,
                KEY_QUERY_VALUE | KEY_SET_VALUE | KEY_CREATE_SUB_KEY,
                std::ptr::null(),
                &raw mut key,
                &raw mut disposition,
            )
        };
        if status != ERROR_SUCCESS {
            anyhow::bail!(os_reason(
                "the login registration's key could not be opened",
                status
            ));
        }
        Ok(key)
    }

    fn store(key: HKEY, name: &str, kind: REG_VALUE_TYPE, data: &[u8]) -> anyhow::Result<()> {
        let name = wide(name);
        let Ok(size) = u32::try_from(data.len()) else {
            anyhow::bail!("a login registration value is too long to store");
        };
        // SAFETY: `name` and `data` are the value name and data the API reads, and both outlive the
        // call.
        let status = unsafe { RegSetValueExW(key, name.as_ptr(), 0, kind, data.as_ptr(), size) };
        if status != ERROR_SUCCESS {
            anyhow::bail!(os_reason(
                "a login registration value could not be stored",
                status
            ));
        }
        Ok(())
    }

    fn delete(key_path: &str, name: &str) -> anyhow::Result<()> {
        let Some(key) = open(key_path, KEY_SET_VALUE)? else {
            return Ok(());
        };
        let name = wide(name);
        // SAFETY: `name` is a NUL-terminated UTF-16 value name that outlives the call and `key` is
        // open for writing.
        let status = unsafe { RegDeleteValueW(key, name.as_ptr()) };
        // SAFETY: `key` came from `open` and nothing uses it after this.
        unsafe { RegCloseKey(key) };
        match status {
            ERROR_SUCCESS | ERROR_FILE_NOT_FOUND => Ok(()),
            _ => {
                anyhow::bail!(os_reason(
                    "a login registration value could not be removed",
                    status
                ))
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod platform {
    use std::path::{Path, PathBuf};

    use anyhow::Context as _;

    use super::{desktop_disabled, desktop_entry_text, remove_file_if_present};

    fn entry_path() -> anyhow::Result<PathBuf> {
        let config = directories::BaseDirs::new()
            .context("the config directory is unknown")?
            .config_dir()
            .to_path_buf();
        Ok(config.join("autostart").join("mahbot.desktop"))
    }

    pub(super) fn registered() -> Option<bool> {
        let path = entry_path().ok()?;
        match std::fs::read_to_string(&path) {
            Ok(text) => Some(!desktop_disabled(&text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(false),
            Err(_) => None,
        }
    }

    pub(super) fn ensure(exe: &Path) -> anyhow::Result<()> {
        let path = entry_path()?;
        let current = std::fs::read_to_string(&path).ok();
        let enabled = current
            .as_deref()
            .is_none_or(|text| !desktop_disabled(text));
        let text = desktop_entry_text(exe, enabled);
        if current.as_deref() == Some(text.as_str()) {
            return Ok(());
        }
        super::write_atomic(&path, &text)
    }

    pub(super) fn enable(exe: &Path) -> anyhow::Result<()> {
        let path = entry_path()?;
        super::write_atomic(&path, &desktop_entry_text(exe, true))
    }

    pub(super) fn remove() -> anyhow::Result<()> {
        remove_file_if_present(&entry_path()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The installer's own text, which the tripwires below read.
    fn install_script() -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("install.sh"))
            .expect("install.sh is part of the tree")
    }

    /// Both facts come from the installer's own text: the file says which registration the host
    /// has, the wants symlink whether systemd starts it.
    #[test]
    fn the_system_unit_paths_are_the_installers_own() {
        let installer = install_script();
        let assigned = |prefix: &str| -> String {
            installer
                .lines()
                .find_map(|line| line.trim().strip_prefix(prefix))
                .unwrap_or_else(|| panic!("install.sh must set {prefix}"))
                .trim_matches('"')
                .to_string()
        };
        let name = assigned("UNIT_NAME=");
        let path = assigned("UNIT_PATH=").replace("$UNIT_NAME", &name);
        // The unmask commands name the unit by this word, so it must be the installer's own too.
        assert_eq!(
            UNIT_NAME, name,
            "the product must name the unit as the installer does"
        );
        assert_eq!(
            SYSTEM_UNIT, path,
            "the product must look for the unit where the installer writes it"
        );
        // systemd enables a unit through the wants symlink of the target its [Install] names.
        let target = assigned("WantedBy=");
        assert_eq!(
            SYSTEM_UNIT_ENABLED,
            format!("/etc/systemd/system/{target}.wants/{name}"),
            "the product must read the wants symlink of the target the unit is wanted by"
        );
        // A runtime mask is read from `/run`, the one place systemd writes it.
        assert!(
            installer.contains("UNIT_KEPT_AT=\"/run/systemd/system/$UNIT_NAME\""),
            "the installer must read a runtime mask from the one place systemd writes it"
        );
        assert_eq!(
            SYSTEM_UNIT_RUNTIME,
            format!("/run/systemd/system/{name}"),
            "the product must look for a runtime mask where the installer reads one"
        );
    }

    /// A mask is the owner's decision that the service must not run, and a plain file check reads
    /// it as "no unit here" — so the product counts it as the host's registration.
    #[cfg(unix)]
    #[test]
    fn a_masked_unit_counts_as_installed_and_nothing_else_does() {
        use std::os::unix::fs::symlink;

        let dir = crate::util::test::test_root().join("autostart-mask");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let unit = dir.join("mahbot.service");
        let runtime = dir.join("run-mahbot.service");

        assert!(!unit_installed(&unit, &runtime));
        assert!(host_mask(&unit, &runtime).is_none());

        std::fs::write(&unit, "[Unit]\n").unwrap();
        assert!(unit_installed(&unit, &runtime));
        assert!(host_mask(&unit, &runtime).is_none());

        std::fs::remove_file(&unit).unwrap();
        symlink("/dev/null", &unit).unwrap();
        assert!(unit_installed(&unit, &runtime));
        assert_eq!(
            host_mask(&unit, &runtime).map(Mask::undo).as_deref(),
            Some("sudo systemctl unmask mahbot.service")
        );

        std::fs::create_dir_all(dir.join("dev")).unwrap();
        symlink("/dev/null", dir.join("dev").join("null")).unwrap();
        std::fs::remove_file(&unit).unwrap();
        symlink("dev/null", &unit).unwrap();
        assert!(host_mask(&unit, &runtime).is_some());

        std::fs::remove_file(&unit).unwrap();
        symlink(dir.join("gone.service"), &unit).unwrap();
        assert!(unit_installed(&unit, &runtime));
        assert_eq!(
            host_mask(&unit, &runtime).map(Mask::undo).as_deref(),
            Some("sudo rm /etc/systemd/system/mahbot.service")
        );

        // A runtime-only mask with no unit file behind it is undone by the form that names it.
        std::fs::remove_file(&unit).unwrap();
        symlink("/dev/null", &runtime).unwrap();
        assert!(unit_installed(&unit, &runtime));
        assert_eq!(
            host_mask(&unit, &runtime).map(Mask::undo).as_deref(),
            Some("sudo systemctl unmask --runtime mahbot.service")
        );

        // A unit file beside a runtime mask is the unit systemd loads, so it is not a mask.
        std::fs::write(&unit, "[Unit]\n").unwrap();
        assert!(unit_installed(&unit, &runtime));
        assert!(host_mask(&unit, &runtime).is_none());

        std::fs::remove_file(&unit).unwrap();
        std::fs::write(dir.join("real.service"), "[Unit]\n").unwrap();
        symlink(dir.join("real.service"), &unit).unwrap();
        assert!(unit_installed(&unit, &runtime));
        assert!(host_mask(&unit, &runtime).is_none());

        // A directory at the unit's path is neither unit nor mask, even beside a runtime mask.
        std::fs::remove_file(&unit).unwrap();
        std::fs::create_dir(&unit).unwrap();
        assert!(!unit_installed(&unit, &runtime));
        assert!(host_mask(&unit, &runtime).is_none());

        // Both masks at once: systemd reads the unit's own place first.
        std::fs::remove_dir(&unit).unwrap();
        symlink("/dev/null", &unit).unwrap();
        assert_eq!(
            host_mask(&unit, &runtime).map(Mask::undo).as_deref(),
            Some("sudo systemctl unmask mahbot.service")
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A unit systemd refuses leaves the host registered and unstarted (`WorkingDirectory="$HOME"`
    /// is not unquoted by systemd), and the stop timeout is the product's own drain cap.
    #[test]
    fn the_unit_the_installer_writes_is_one_the_service_manager_will_load() {
        let installer = install_script();
        assert!(
            installer.contains("WorkingDirectory=$HOME"),
            "the unit's working directory must be an unquoted path systemd accepts"
        );
        assert!(
            !installer.contains("WorkingDirectory=\""),
            "a quoted working directory is not an absolute path to systemd, and it refuses the unit"
        );
        assert!(
            installer.contains("TimeoutStopSec=$STOP_TIMEOUT_SECS"),
            "the unit's stop timeout must come from the one variable"
        );
        assert!(
            !installer.contains("TimeoutStopSec=900"),
            "a literal stop timeout would drift from the product's drain cap"
        );
        // The value is the drain cap plus an allowance for the closing steps, so a stop is never
        // ended before the drain had its time.
        assert!(
            installer.contains("STOP_TIMEOUT_SECS=$((DRAIN_CAP_SECS + ")
                && !installer.contains("STOP_TIMEOUT_SECS=$((DRAIN_CAP_SECS + 0))"),
            "the unit's stop timeout must be the product's own drain cap plus a closing allowance"
        );
        let drain_cap = installer
            .lines()
            .find_map(|line| line.trim().strip_prefix("DRAIN_CAP_SECS="))
            .expect("install.sh must set DRAIN_CAP_SECS")
            .trim()
            .parse::<u64>()
            .expect("DRAIN_CAP_SECS is a number of seconds");
        assert_eq!(
            drain_cap,
            crate::agent::DRAIN_CAP_SECS,
            "the unit's stop timeout must not drift from the product's drain cap"
        );
    }
}
