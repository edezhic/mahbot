//! The raw process-table pieces the shell's watchdog and `stray_processes` share: the Windows
//! snapshot walk and the Linux `/proc/<pid>/stat` parsing, so a fix to either reaches both.

/// The fields of one `/proc/<pid>/stat`.
#[cfg(target_os = "linux")]
pub(crate) struct Stat {
    pub ppid: u32,
    /// Clock ticks since boot.
    pub start_ticks: u64,
    /// State; `Z` is a zombie.
    pub state: char,
}

#[cfg(target_os = "linux")]
pub(crate) fn stat_fields(pid: u32) -> Option<Stat> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat(&stat)
}

/// `comm` may hold spaces and parentheses, so fields are read after the last `)`: `state`, `ppid`,
/// then `starttime` (field 22).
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

/// Every process and its parent; `None` if the snapshot fails.
#[cfg(windows)]
pub(crate) fn process_table() -> Option<Vec<(u32, u32)>> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };

    // SAFETY: a whole-system snapshot; the handle is checked and closed below.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: zero is valid except `dwSize`, set on the next line.
    let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
    entry.dwSize =
        u32::try_from(std::mem::size_of::<PROCESSENTRY32W>()).expect("process entry fits in u32");
    let mut out = Vec::new();
    // SAFETY: `snapshot` is live; the entry is sized.
    let mut more = unsafe { Process32FirstW(snapshot, std::ptr::addr_of_mut!(entry)) };
    while more != 0 {
        out.push((entry.th32ProcessID, entry.th32ParentProcessID));
        // SAFETY: `snapshot` is live; the entry is sized.
        more = unsafe { Process32NextW(snapshot, std::ptr::addr_of_mut!(entry)) };
    }
    // SAFETY: `snapshot` is not used again.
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
