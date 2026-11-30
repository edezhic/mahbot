//! The raw process table the shell's memory watchdog and the `stray_processes` tool both read.
//!
//! The two want different things from it: the watchdog only needs parent links to sum a tree's
//! footprint, while `stray_processes` adds start times, images and command lines of its own. The
//! platform walk is the same, so a fix to the `/proc` parse or the Toolhelp snapshot reaches both.

/// The fields of one `/proc/<pid>/stat` this product reads.
#[cfg(target_os = "linux")]
pub(crate) struct Stat {
    pub ppid: u32,
    /// Clock ticks since boot; a caller that needs an instant converts it.
    pub start_ticks: u64,
    /// The one-letter process state, where `Z` is a zombie.
    pub state: char,
}

/// The parent, start time and state of one process, as `/proc/<pid>/stat` reports them.
#[cfg(target_os = "linux")]
pub(crate) fn stat_fields(pid: u32) -> Option<Stat> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat(&stat)
}

/// The fields from a `/proc/<pid>/stat` body: `comm` (field 2) may itself hold spaces and
/// parentheses, so everything after the last `)` is positional — `state` (field 3) first, then
/// `ppid`, with `starttime` (field 22) twentieth.
#[cfg(target_os = "linux")]
fn parse_stat(stat: &str) -> Option<Stat> {
    let rest = stat.get(stat.rfind(')')? + 1..)?;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    Some(Stat {
        state: fields.first()?.chars().next()?,
        ppid: fields.get(1)?.parse().ok()?,
        start_ticks: fields.get(19)?.parse().ok()?,
    })
}

/// Every process's number and its parent's, from one Toolhelp snapshot. `None` when the snapshot
/// itself fails.
#[cfg(windows)]
pub(crate) fn process_table() -> Option<Vec<(u32, u32)>> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };

    // SAFETY: a whole-system process snapshot. The handle is a real one or the invalid value
    // checked below, and it is closed before this returns.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: all-zero is a valid starting value except `dwSize`, which the call requires to be
    // the struct's own size.
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize =
        u32::try_from(std::mem::size_of::<PROCESSENTRY32W>()).expect("process entry fits in u32");
    let mut out = Vec::new();
    // SAFETY: `snapshot` is live and the entry is sized as the call requires.
    let mut more = unsafe { Process32FirstW(snapshot, std::ptr::addr_of_mut!(entry)) };
    while more != 0 {
        out.push((entry.th32ProcessID, entry.th32ParentProcessID));
        // SAFETY: as above.
        more = unsafe { Process32NextW(snapshot, std::ptr::addr_of_mut!(entry)) };
    }
    // SAFETY: `snapshot` came from the call above and is not used again.
    unsafe { CloseHandle(snapshot) };
    Some(out)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::parse_stat;

    #[test]
    fn a_stat_body_yields_the_parent_start_time_and_state() {
        let stat = "123 (a name (with parens)) S 1 123 123 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 \
                    0 500 0 0";
        let stat = parse_stat(stat).expect("a stat body");
        assert_eq!(stat.ppid, 1);
        assert_eq!(stat.start_ticks, 500);
        assert_eq!(stat.state, 'S');
    }
}
