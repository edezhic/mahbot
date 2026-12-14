//! How much memory a command's process tree is holding.
//!
//! The watchdog [`super::run_command_with_timeout`] runs needs one number: the resident memory of
//! the child *and every descendant*, sampled while the command runs, against a ceiling of
//! [`MEMORY_LIMIT_FRACTION`] of physical RAM — the shell tool imposes no memory bound of its own.
//! Only the two queries are per platform: the machine's total and the tree's usage.
//!
//! Everything here fails open: a query that cannot answer returns `None`, a descendant already gone
//! contributes nothing, and no measurement failure ever ends a run — a watchdog that killed a
//! command because it could not read a number would be worse than the unbounded command it stops. A
//! descendant whose parent exited is reparented away and not counted, so the measurement is a lower
//! bound.

#[cfg(any(target_os = "linux", windows))]
use std::collections::HashMap;
#[cfg(any(target_os = "macos", target_os = "linux", windows))]
use std::collections::HashSet;

const MEMORY_LIMIT_FRACTION: f64 = 0.8;

#[must_use]
pub(super) fn default_limit() -> Option<u64> {
    // The share is the only float involved; physical RAM is far below 2^53, so `f64` is exact.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let limit = (physical_memory()? as f64 * MEMORY_LIMIT_FRACTION) as u64;
    Some(limit)
}

#[must_use]
pub(super) fn gib(bytes: u64) -> String {
    const GIB: u64 = 1 << 30;
    let whole = bytes / GIB;
    let tenth = bytes % GIB * 10 / GIB;
    format!("{whole}.{tenth} GiB")
}

pub(super) const TERMINATED: &str = "terminated: ";

/// The one-line memory failure every run shape reports, e.g. `terminated: exceeded memory limit
/// (used ~15.4 GiB of 18.0 GiB)`, spelled once so the tool's error block and a direct run's cannot
/// drift. `used` is reported against total RAM, and against `limit` only when the total cannot be
/// read.
#[must_use]
pub(super) fn exceeded_failure(used: u64, limit: u64) -> String {
    let total = physical_memory().unwrap_or(limit);
    format!(
        "{TERMINATED}exceeded memory limit (used ~{} of {})",
        gib(used),
        gib(total),
    )
}

#[cfg(target_os = "macos")]
#[must_use]
pub(super) fn physical_memory() -> Option<u64> {
    let mut size = 0_u64;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: the name is a NUL-terminated literal; `size` is a live `u64` whose length `len`
    // states; the new-value arguments are null.
    let ok = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            std::ptr::addr_of_mut!(size).cast(),
            std::ptr::addr_of_mut!(len),
            std::ptr::null_mut(),
            0,
        )
    };
    (ok == 0).then_some(size)
}

#[cfg(target_os = "linux")]
#[must_use]
pub(super) fn physical_memory() -> Option<u64> {
    // SAFETY: `sysconf` is a read-only query with no arguments to misuse.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    // SAFETY: as above.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages <= 0 || page_size <= 0 {
        return None;
    }
    Some(
        u64::try_from(pages)
            .ok()?
            .saturating_mul(u64::try_from(page_size).ok()?),
    )
}

#[cfg(windows)]
#[must_use]
pub(super) fn physical_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    // SAFETY: all-zero is the documented starting value; `dwLength` is the struct's size.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength =
        u32::try_from(std::mem::size_of::<MEMORYSTATUSEX>()).expect("memory status fits in u32");
    // SAFETY: `status` is live and its first field states its size.
    let ok = unsafe { GlobalMemoryStatusEx(std::ptr::addr_of_mut!(status)) };
    (ok != 0).then_some(status.ullTotalPhys)
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
#[must_use]
pub(super) fn physical_memory() -> Option<u64> {
    None
}

/// Sum [`process_rss`] over `root` and every pid `children` reaches, or `None` when the root's own
/// reading cannot be had; a pid reached twice is measured once. What a `children` failure costs is
/// per platform.
#[cfg(any(target_os = "macos", target_os = "linux", windows))]
fn sum_tree_rss(root: u32, children: impl Fn(u32) -> Vec<u32>) -> Option<u64> {
    let mut total = process_rss(root)?;
    let mut seen = HashSet::from([root]);
    let mut queue = vec![root];
    while let Some(pid) = queue.pop() {
        for child in children(pid) {
            if !seen.insert(child) {
                continue;
            }
            if let Some(rss) = process_rss(child) {
                total = total.saturating_add(rss);
            }
            queue.push(child);
        }
    }
    Some(total)
}

/// Resident bytes the root and its descendants hold, descended with the kernel's own child listing
/// — macOS has no whole-table snapshot.
#[cfg(target_os = "macos")]
#[must_use]
pub(super) fn tree_rss(root: u32) -> Option<u64> {
    sum_tree_rss(root, children_of)
}

#[cfg(target_os = "linux")]
#[must_use]
pub(super) fn tree_rss(root: u32) -> Option<u64> {
    let children = children_map();
    sum_tree_rss(root, |pid| children.get(&pid).cloned().unwrap_or_default())
}

#[cfg(windows)]
#[must_use]
pub(super) fn tree_rss(root: u32) -> Option<u64> {
    let children = children_map()?;
    sum_tree_rss(root, |pid| children.get(&pid).cloned().unwrap_or_default())
}

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
#[must_use]
pub(super) fn tree_rss(_root: u32) -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn process_rss(pid: u32) -> Option<u64> {
    let id = libc::c_int::try_from(pid).ok()?;
    // SAFETY: all-zero is a valid starting value for the flavor's struct.
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a live `rusage_info_v2`, the flavor the kernel fills into exactly that
    // type.
    let ok = unsafe {
        libc::proc_pid_rusage(
            id,
            libc::RUSAGE_INFO_V2,
            std::ptr::addr_of_mut!(info).cast(),
        )
    };
    (ok == 0).then_some(info.ri_phys_footprint)
}

/// The pids macOS reports as `pid`'s direct children; a refusal yields an empty list (fail open).
#[cfg(target_os = "macos")]
fn children_of(pid: u32) -> Vec<u32> {
    const CHILD_CAPACITY: usize = 1024;

    let Ok(parent) = libc::pid_t::try_from(pid) else {
        return Vec::new();
    };
    let mut buffer: Vec<libc::pid_t> = vec![0; CHILD_CAPACITY];
    let bytes = libc::c_int::try_from(std::mem::size_of_val(buffer.as_slice()))
        .expect("the child buffer fits in a C int");
    // SAFETY: `buffer` is live for the call and `bytes` is exactly its length.
    let written = unsafe { libc::proc_listchildpids(parent, buffer.as_mut_ptr().cast(), bytes) };
    let Ok(filled) = usize::try_from(written) else {
        return Vec::new();
    };
    buffer.truncate(filled.min(CHILD_CAPACITY));
    buffer
        .into_iter()
        .filter_map(|p| u32::try_from(p).ok())
        .collect()
}

#[cfg(target_os = "linux")]
fn process_rss(pid: u32) -> Option<u64> {
    let statm = std::fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
    let mut fields = statm.split_whitespace();
    fields.next()?; // `size` — the resident field is next
    let resident_pages: u64 = fields.next()?.parse().ok()?;
    Some(resident_pages.saturating_mul(page_size()))
}

#[cfg(target_os = "linux")]
fn page_size() -> u64 {
    // SAFETY: `sysconf` is a read-only query with no arguments to misuse.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    // A non-positive answer cannot happen for a valid name; 4 KiB only keeps the sample usable.
    u64::try_from(size).unwrap_or(4096)
}

#[cfg(windows)]
fn process_rss(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_READ,
    };

    // SAFETY: a plain open by pid, asking for the two rights `GetProcessMemoryInfo` documents.
    let process =
        unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, 0, pid) };
    if process.is_null() {
        return None;
    }
    // SAFETY: all-zero is valid; `cb` is set to the struct's size below.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    counters.cb = u32::try_from(std::mem::size_of::<PROCESS_MEMORY_COUNTERS>())
        .expect("memory counters fit in u32");
    // SAFETY: `process` is a live handle and `counters` is sized as stated.
    let ok =
        unsafe { GetProcessMemoryInfo(process, std::ptr::addr_of_mut!(counters), counters.cb) };
    // SAFETY: `process` came from the `OpenProcess` above and is not used again.
    unsafe { CloseHandle(process) };
    if ok == 0 {
        return None;
    }
    u64::try_from(counters.WorkingSetSize).ok()
}

/// Every live pid mapped to its parent's, walked from `/proc`; an unreadable table yields an empty
/// index.
#[cfg(target_os = "linux")]
fn children_map() -> HashMap<u32, Vec<u32>> {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return HashMap::new();
    };
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        if let Some(stat) = crate::util::proc_table::stat_fields(pid) {
            children.entry(stat.ppid).or_default().push(pid);
        }
    }
    children
}

/// Every live process mapped to its parent's, from one Toolhelp snapshot; `None` when it fails.
#[cfg(windows)]
fn children_map() -> Option<HashMap<u32, Vec<u32>>> {
    let entries = crate::util::proc_table::process_table()?;
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for (pid, parent) in entries {
        children.entry(parent).or_default().push(pid);
    }
    Some(children)
}

#[cfg(test)]
mod tests {
    use super::{default_limit, physical_memory};

    #[test]
    fn the_default_limit_is_eighty_percent_of_physical_memory() {
        let Some(total) = physical_memory() else {
            return;
        };
        let limit = default_limit().expect("a known total has a limit");
        // Four fifths, in integer arithmetic so the assertion cannot drift with the float.
        assert_eq!(limit, total.saturating_mul(4) / 5);
    }
}
