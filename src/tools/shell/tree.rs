//! Whole-tree containment for a command run.
//!
//! Ending a run must end everything the run started: a stop — its timeout, the drain bound hit
//! because a leftover held a pipe, or the run being torn down — takes the whole tree on both
//! platforms, and so does an abrupt death of the service where something holds the tree on the
//! run's behalf (a background session's watcher or job handle, and on Windows every run). A
//! *foreground* run that finished on its own is left alone, except that Windows retains the
//! containment ([`Tree::retain_after_completion`]) — as does a run whose stop did not take, since a
//! closed job handle would kill the process the run must report. A *background session*'s leftovers
//! go when its command does.
//!
//! - **unix**: the child leads its own process group from the spawn (`process_group(0)`), so
//!   [`Tree::terminate`] is one best-effort `kill(-pgid, SIGKILL)` per attached member, from one
//!   shared pid list, so a kill guard built before the spawns still ends every member attached
//!   after.
//! - **windows**: one job per run, created with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, each member
//!   assigned by the handle its own spawn returned; descent is inheritance and breakaway is not
//!   permitted. [`Tree::terminate`] ends it with `TerminateJobObject`; closing the last handle ends
//!   every process in it.
//!
//! The platforms keep their own primitive deliberately — a shared seam would put the unix behaviour
//! at risk. A run is one child for the shell tool's ordinary path and one member per plan step
//! ([`super::plan`]).
//!
//! # Windows boundary
//!
//! [`RunOwner`] decides containment, [`RunOwner::Agent`] getting the job, and every production
//! spawn sets `CREATE_NO_WINDOW`, which a console child inherits (`DETACHED_PROCESS` would give it
//! a brand-new visible console). An agent's command also inherits no console for input, so an
//! interactive `set /p`, `pause` or `more` gets no stdin rather than the owner's keystrokes. An
//! assignment that cannot be established is fail-open and logged; a child spawned before it joins
//! can escape, and the guarantee is termination, not a graceful request.

#[cfg(unix)]
use crate::util::UnwrapPoison;

#[cfg(not(unix))]
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
#[cfg(not(unix))]
use std::sync::Arc;
#[cfg(not(unix))]
use std::sync::atomic::{AtomicBool, Ordering};

/// Who owns a run: on Windows the only thing deciding whether it is contained. `Copy` keeps
/// `clippy::needless_pass_by_value` quiet on [`Tree::new`].
#[derive(Clone, Copy)]
pub(super) enum RunOwner {
    /// An agent's work: gets the job.
    Agent,
    /// A user's automation program (`automations::run_program_outcome`). Never given a job; unix
    /// contains it like any run.
    Service,
}

/// Unix containment is the process group the child leads from its spawn.
#[cfg(unix)]
#[derive(Clone)]
pub(super) struct Tree {
    /// The pids of the run's members, each also its own process group's id (`process_group(0)`).
    /// Shared by every clone, so a kill guard built before the spawns still sees a member attached
    /// later.
    pids: std::sync::Arc<std::sync::Mutex<Vec<u32>>>,
}

#[cfg(unix)]
impl Tree {
    /// Nothing to set up before the spawn: the group is a property of the spawn. `_owner` decides
    /// the Windows job only.
    pub(super) fn new(_owner: RunOwner) -> Self {
        Self {
            pids: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Record the just-spawned member's pid, which `process_group(0)` made a group leader. A child
    /// reporting no pid was already reaped.
    pub(super) fn attach(&mut self, child: &tokio::process::Child) {
        if let Some(pid) = child.id() {
            self.pids.lock().unwrap_poison().push(pid);
        }
    }

    /// End every process in the run's groups, the direct children included — which is why a caller
    /// that got `true` only has to reap them. `true` means the groups were signalled, not that
    /// every member died ([`super::stop_leftover`] judges the stop by the capture pipes closing). A
    /// reaped member stays in the list: its group is where anything it left running lives. A fully
    /// gone group frees its pgid for reuse — an accepted window.
    pub(super) fn terminate(&self) -> bool {
        for pid in self.pids.lock().unwrap_poison().iter() {
            super::kill_process_group(*pid, libc::SIGKILL);
        }
        true
    }

    /// Nothing to keep: the group is the kernel's, not a handle we own.
    #[expect(
        clippy::unused_self,
        reason = "the shared call shape consumes the tree; unix has nothing to keep"
    )]
    pub(super) fn retain_after_completion(self) {}
}

/// Windows containment is a job object — see the module docs.
#[cfg(not(unix))]
#[derive(Clone)]
pub(super) struct Tree {
    /// `None` when the run has no containment: a service launch ([`RunOwner::Service`]) or a job
    /// that could not be created or assigned (fail-open).
    job: Option<Arc<Job>>,
}

#[cfg(not(unix))]
impl Tree {
    /// Create the run's job. A job that cannot be created is not a failure to run: the run proceeds
    /// uncontained, with a warning.
    pub(super) fn new(owner: RunOwner) -> Self {
        let job = match owner {
            RunOwner::Service => None,
            RunOwner::Agent => match Job::create() {
                Ok(job) => Some(Arc::new(job)),
                Err(e) => {
                    tracing::warn!(
                        err = %e,
                        "cannot create a job object for this command — it runs without \
                         process-tree containment, as commands did before containment"
                    );
                    None
                }
            },
        };
        Self { job }
    }

    /// Put the just-spawned child in the job, so every descendant it starts is in it too. A refusal
    /// is fail-open, and the reason is logged.
    ///
    /// The child is named by the handle its spawn already holds, never by a fresh open of its pid:
    /// the assignment needs `PROCESS_TERMINATE`, which a restricted process withholds.
    pub(super) fn attach(&mut self, child: &tokio::process::Child) {
        let Some(job) = &self.job else {
            return;
        };
        let attached = child.raw_handle().map_or_else(
            || {
                Err(std::io::Error::other(
                    "the child's process handle is already gone",
                ))
            },
            |process| job.assign(process),
        );
        if let Err(e) = attached {
            tracing::warn!(
                err = %e,
                "cannot put this command's process tree under containment — anything \
                 it left running may outlive it, as it did before containment"
            );
            self.job = None;
        }
    }

    /// End every process in the run's job, the direct child included, which is why a caller that
    /// got `true` only has to reap it. `false` means no job (fail-open) or a failed call, so a
    /// caller still holding the child must end it itself.
    pub(super) fn terminate(&self) -> bool {
        let Some(job) = &self.job else {
            return false;
        };
        job.terminate()
    }

    /// Keep the job's handle for the rest of the process lifetime: a finished run is not a stop,
    /// but the handle must not be closed while the job holds a process. A job that holds nothing is
    /// closed instead.
    ///
    /// The leak is on purpose — do not "fix" it.
    pub(super) fn retain_after_completion(self) {
        let Some(job) = self.job else {
            return;
        };
        if !job.holds_processes() {
            return;
        }
        std::mem::forget(job);
    }
}

#[cfg(not(unix))]
struct Job {
    handle: OwnedHandle,
    /// Set once `TerminateJobObject` succeeded and never cleared: a later call is a cheap no-op,
    /// and a concurrent failure cannot undo the success.
    ended: AtomicBool,
}

#[cfg(not(unix))]
impl Job {
    /// A fresh, empty, unnamed job carrying the module docs' limit.
    fn create() -> std::io::Result<Self> {
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        // SAFETY: an unnamed job with default security is the documented anonymous shape.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let job = Self {
            // SAFETY: the call just returned this owned handle; nothing else holds it.
            handle: unsafe { OwnedHandle::from_raw_handle(handle) },
            ended: AtomicBool::new(false),
        };
        // SAFETY: all-zero is valid for every field of the struct.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the class names the struct passed and the length is its size.
        let configured = unsafe {
            SetInformationJobObject(
                job.raw(),
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                u32::try_from(std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())
                    .expect("job limits fit in u32"),
            )
        };
        if configured == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(job)
    }

    fn raw(&self) -> windows_sys::Win32::Foundation::HANDLE {
        self.handle.as_raw_handle()
    }

    /// Assign a process to the job by the handle its spawn returned (see [`Tree::attach`]).
    fn assign(&self, process: windows_sys::Win32::Foundation::HANDLE) -> std::io::Result<()> {
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;

        // SAFETY: both handles are live for the duration of the call.
        let assigned = unsafe { AssignProcessToJobObject(self.raw(), process) };
        if assigned == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// `TerminateJobObject`: end every process in the job and report whether it succeeded. A job
    /// already ended is reported as ended; a failed call is not remembered.
    fn terminate(&self) -> bool {
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;

        if self.ended.load(Ordering::SeqCst) {
            return true;
        }
        // SAFETY: the handle is live and owned by `self`. The exit code is ours; 1 is non-zero,
        // which is all a process ended this way can report.
        let terminated = unsafe { TerminateJobObject(self.raw(), 1) };
        if terminated == 0 {
            tracing::warn!(
                err = %std::io::Error::last_os_error(),
                "TerminateJobObject failed — this command's processes may survive"
            );
        } else {
            // Only ever set, never cleared: a failure cannot undo a success another thread latched.
            self.ended.store(true, Ordering::SeqCst);
        }
        terminated != 0
    }

    /// Whether the job still holds a live process. A failed query reports `true`: keeping a handle
    /// we cannot inspect is the safe direction.
    fn holds_processes(&self) -> bool {
        use windows_sys::Win32::System::JobObjects::{
            JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, JobObjectBasicAccountingInformation,
            QueryInformationJobObject,
        };

        // SAFETY: all-zero is valid for every field of the struct; the call fills it.
        let mut accounting: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: the class names the struct passed, the length is its size, and no return length
        // is asked for.
        let queried = unsafe {
            QueryInformationJobObject(
                self.raw(),
                JobObjectBasicAccountingInformation,
                std::ptr::from_mut(&mut accounting).cast(),
                u32::try_from(std::mem::size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>())
                    .expect("job accounting fits in u32"),
                std::ptr::null_mut(),
            )
        };
        queried == 0 || accounting.ActiveProcesses > 0
    }
}

#[cfg(test)]
mod tests {
    /// Files that are test-only end to end (`util/test.rs`, `db/store_lock_check.rs`): their spawns
    /// are scaffolding, not commands the service starts.
    const TEST_ONLY_FILES: [&str; 2] = ["src/util/test.rs", "src/db/store_lock_check.rs"];

    /// The verdict on a `#[cfg(...)]` predicate for "can this be the windows production path?":
    /// only `No` lets the sweep ignore the code inside, and anything undecidable is `Unknown` and
    /// swept.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Gate {
        Yes,
        No,
        Unknown,
    }

    /// One leaf for the windows production path: `unix` is never windows, `test` is never
    /// production, `target_os`/`target_family` names windows or not.
    fn gate_atom(predicate: &str) -> Gate {
        let p = predicate.trim();
        if p == "windows" {
            return Gate::Yes;
        }
        if p == "unix" || p == "test" {
            return Gate::No;
        }
        if p.starts_with("target_os") || p.starts_with("target_family") {
            return if p.contains("\"windows\"") {
                Gate::Yes
            } else {
                Gate::No
            };
        }
        Gate::Unknown
    }

    /// One leaf for the stdio rule, which holds in every production build: only an item the test
    /// harness alone compiles is exempt.
    fn production_atom(predicate: &str) -> Gate {
        if predicate.trim() == "test" {
            Gate::No
        } else {
            Gate::Unknown
        }
    }

    fn gate_bound<'a>(predicate: &'a str, name: &str) -> Option<&'a str> {
        predicate.strip_prefix(name)?.strip_circumfix('(', ')')
    }

    /// Split `all`/`any` arguments at nesting depth zero.
    fn gate_args(predicate: &str) -> Vec<&str> {
        let mut args = Vec::new();
        let mut depth = 0_usize;
        let mut quoted = false;
        let mut start = 0_usize;
        for (i, c) in predicate.char_indices() {
            match c {
                '"' => quoted = !quoted,
                '(' if !quoted => depth += 1,
                ')' if !quoted => depth = depth.saturating_sub(1),
                ',' if !quoted && depth == 0 => {
                    args.push(&predicate[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        args.push(&predicate[start..]);
        args.into_iter().map(str::trim).collect()
    }

    /// The verdict on a `#[cfg(...)]` predicate by [Kleene] three-valued logic over the leaves
    /// `leaf` gives ([Kleene]: https://en.wikipedia.org/wiki/Three-valued_logic).
    fn evaluate(predicate: &str, leaf: fn(&str) -> Gate) -> Gate {
        let p = predicate.trim();
        if let Some(inner) = gate_bound(p, "not") {
            return match evaluate(inner, leaf) {
                Gate::Yes => Gate::No,
                Gate::No => Gate::Yes,
                Gate::Unknown => Gate::Unknown,
            };
        }
        if let Some(inner) = gate_bound(p, "all") {
            let mut result = Gate::Yes;
            for arg in gate_args(inner) {
                match evaluate(arg, leaf) {
                    Gate::No => return Gate::No,
                    Gate::Unknown => result = Gate::Unknown,
                    Gate::Yes => {}
                }
            }
            return result;
        }
        if let Some(inner) = gate_bound(p, "any") {
            let mut result = Gate::No;
            for arg in gate_args(inner) {
                match evaluate(arg, leaf) {
                    Gate::Yes => return Gate::Yes,
                    Gate::Unknown => result = Gate::Unknown,
                    Gate::No => {}
                }
            }
            return result;
        }
        leaf(p)
    }

    /// The one creation flag every covered spawn sets.
    const WINDOWLESS_FLAG: &str = "CREATE_NO_WINDOW";

    /// `CREATE_NEW_CONSOLE` is a window by construction; `DETACHED_PROCESS` is forbidden — a
    /// console child of a detached parent gets a brand-new visible console.
    const FORBIDDEN_FLAGS: [&str; 2] = ["CREATE_NEW_CONSOLE", "DETACHED_PROCESS"];

    fn indent(line: &str) -> usize {
        line.len() - line.trim_start().len()
    }

    fn cfg_predicate(line: &str) -> Option<&str> {
        let rest = line.trim_start().strip_prefix("#[cfg(")?;
        Some(&rest[..rest.rfind(')')?])
    }

    /// The lines a `#[cfg(...)]`-gated item spans, starting at its attribute.
    ///
    /// Indentation alone would end the item at the first blank line or at a line at column 0 — and
    /// a gated test module can hold a multi-line string literal of exactly that, leaving the rest
    /// scanned as production code. So the head is walked to the brace that opens the body, and the
    /// item closes at the first line at its own indentation starting with `}`. Both are bounded:
    /// skipping too little is a loud false positive, skipping too much would hide a spawn. A
    /// literal holding such a line still ends the item early, which is the loud direction.
    fn gated_item_end(lines: &[&str], at: usize) -> usize {
        let gate_indent = indent(lines[at]);
        // The item's own attributes and doc comments, then the line that opens it.
        let mut opener = at + 1;
        while opener < lines.len()
            && (lines[opener].trim().is_empty()
                || lines[opener].trim_start().starts_with("//")
                || lines[opener].trim_start().starts_with("#["))
        {
            opener += 1;
        }
        let mut braced = false;
        for start in opener..lines.len() {
            if indent(lines[start]) < gate_indent {
                break;
            }
            let text = lines[start].trim_end();
            if text.ends_with('{') {
                braced = true;
                opener = start;
                break;
            }
            // The item is a statement, or it is complete on this line (`fn f() {}`).
            if text.ends_with('}') || text.ends_with(';') {
                return start + 1;
            }
            // Only a wrapped head reads on, and only onto a more indented line.
            let Some(next) = lines.get(start + 1) else {
                break;
            };
            if next.trim().is_empty()
                || indent(next) < gate_indent
                || next.trim_start().starts_with("//")
            {
                break;
            }
        }
        if braced {
            // `}` alone closes an item, `};` a `let … = { … }` block. Running past the item would
            // hide a spawn, so the search never leaves its indentation.
            for (end, line) in lines.iter().enumerate().skip(opener + 1) {
                if indent(line) == gate_indent && line.trim_start().starts_with('}') {
                    return end + 1;
                }
            }
        }
        let mut end = opener + 1;
        while end < lines.len()
            && (lines[end].trim().is_empty() || indent(lines[end]) > gate_indent)
        {
            end += 1;
        }
        end
    }

    /// The lines the sweep must not read: comments (the docs name the flags), and every
    /// `#[cfg(...)]`-gated item — or the whole file under a file-level `#![cfg(...)]` — the given
    /// leaf rules out.
    fn skipped_lines(lines: &[&str], leaf: fn(&str) -> Gate) -> Vec<bool> {
        let mut skipped: Vec<bool> = lines
            .iter()
            .map(|l| l.trim_start().starts_with("//"))
            .collect();
        if let Some(predicate) = lines.iter().find_map(|line| {
            line.trim()
                .strip_prefix("#![cfg(")
                .and_then(|rest| rest.strip_suffix(")]"))
        }) && evaluate(predicate, leaf) == Gate::No
        {
            return vec![true; lines.len()];
        }
        for (i, text) in lines.iter().enumerate() {
            if cfg_predicate(text).is_some_and(|p| evaluate(p, leaf) == Gate::No) {
                skipped[i..gated_item_end(lines, i)].fill(true);
            }
        }
        skipped
    }

    fn fn_name(line: &str) -> Option<String> {
        let name: String = line
            .split_once("fn ")?
            .1
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        (!name.is_empty()).then_some(name)
    }

    /// The function a line sits in: name, first line, first line after the body.
    fn enclosing_fn(lines: &[&str], at: usize) -> Option<(String, usize, usize)> {
        let start = (0..at).rev().find(|&i| {
            !lines[i].trim_start().starts_with("//")
                && indent(lines[i]) < indent(lines[at])
                && fn_name(lines[i]).is_some()
        })?;
        let mut end = at + 1;
        while end < lines.len()
            && (lines[end].trim().is_empty() || indent(lines[end]) > indent(lines[start]))
        {
            end += 1;
        }
        Some((fn_name(lines[start])?, start, end))
    }

    /// Whether a function body applies the windowless flag: it must sit inside a
    /// `creation_flags(...)` call, so a bare `use …::CREATE_NO_WINDOW` does not count. rustfmt
    /// wraps that call, so the arguments are read to its closing parenthesis.
    fn applies_windowless_flag(body: &str) -> bool {
        let mut rest = body;
        while let Some(at) = rest.find("creation_flags(") {
            let call = &rest[at..];
            let args = &call[..call.find(')').unwrap_or(call.len())];
            if args.contains(WINDOWLESS_FLAG) {
                return true;
            }
            rest = &call["creation_flags(".len()..];
        }
        false
    }

    /// Sites that do not set their own streams, each for a reason: the update hand-off puts the
    /// launch's own streams back; an `exec` site replaces the image with the command whose streams
    /// the caller decided; the two builders return a `Command` their caller configures;
    /// `register_native_host` hands its `Command` to `run_install_step`.
    const STDIO_EXEMPT_SITES: [&str; 5] = [
        "exec_in_place",
        "exec_grep",
        "program_command",
        "program_command_with",
        "register_native_host",
    ];

    /// Whether a spawn site gives its child streams of its own: `.output()` pipes both; otherwise
    /// each stream must be named separately.
    fn sets_child_stdio(body: &str, name: &str) -> bool {
        if STDIO_EXEMPT_SITES.contains(&name) {
            return true;
        }
        if body.contains(".output(") {
            return true;
        }
        body.contains(".stdout(") && body.contains(".stderr(")
    }

    /// Every function that starts a process, named once: the sweep fails on a site this list does
    /// not name, and its length is the count the tree must hold.
    const INVENTORIED_SITES: [&str; 23] = [
        "reported_version_at",
        "spawn",
        "run_tool",
        "reveal_in_file_manager",
        "host_probe",
        "run_cargo_with_timeout",
        "spawn_new_instance_from",
        "verify_cargo_on_path",
        "installed_version",
        "cli_probe",
        "cli_version",
        "register_native_host",
        "run_cli",
        "spawn_cli_with_drain_grace",
        "spawn_chrome_detached",
        "tasklist_has",
        "command_lines",
        "signal",
        "probe_engine",
        "program_command",
        "program_command_with",
        "spawn_local",
        "kill_orphan",
    ];

    /// Tripwire: every process the service starts must be created without a console window and with
    /// stdout and stderr of its own, each named in [`INVENTORIED_SITES`], whose length is the site
    /// count. A child inheriting the service's streams would write into the captured `trace.log`,
    /// and fd 1/2 cannot be marked close-on-exec — so the stdio half is swept in every production
    /// build, the windowless half being the windows path's.
    ///
    /// A source scan, not a proof: it judges per enclosing function and cannot see a `#[cfg]` on a
    /// `mod` declaration elsewhere; a file-level `#![cfg(...)]` inside the file itself is seen.
    #[test]
    fn every_production_spawn_is_windowless() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let inventory = INVENTORIED_SITES;

        let mut sites = 0_usize;
        let mut violations: Vec<String> = Vec::new();
        for file in crate::util::test::rs_files_under(&root.join("src")) {
            let rel = crate::util::test::rel_source_path(root, &file);
            if TEST_ONLY_FILES.contains(&rel.as_str()) {
                continue;
            }
            let content = std::fs::read_to_string(&file).expect("read source file");
            let lines: Vec<&str> = content.lines().collect();
            let skipped = skipped_lines(&lines, gate_atom);
            let production = skipped_lines(&lines, production_atom);
            for (i, text) in lines.iter().enumerate() {
                if skipped[i] && production[i] {
                    continue;
                }
                let starts_process = text.contains("Command::new");
                let reserved = FORBIDDEN_FLAGS.iter().find(|f| text.contains(**f)).copied();
                if !starts_process && reserved.is_none() {
                    continue;
                }
                let Some((name, _, end)) = enclosing_fn(&lines, i) else {
                    violations.push(format!(
                        "{rel}:{}: a process is created outside any function",
                        i + 1
                    ));
                    continue;
                };
                if starts_process {
                    // The windowless rule and its inventory are the windows path's.
                    if !skipped[i] {
                        sites += 1;
                        if !applies_windowless_flag(&lines[i..end].join("\n")) {
                            violations.push(format!(
                                "{rel}:{} `{name}` starts a process without {WINDOWLESS_FLAG}",
                                i + 1
                            ));
                        } else if !inventory.iter().any(|listed| listed == &name) {
                            violations.push(format!(
                                "{rel}:{} `{name}` applies {WINDOWLESS_FLAG} but the covered-site \
                                 inventory does not name it",
                                i + 1
                            ));
                        }
                    }
                    // The stdio rule holds in every production build.
                    if !production[i] && !sets_child_stdio(&lines[i..end].join("\n"), &name) {
                        violations.push(format!(
                            "{rel}:{} `{name}` starts a process without stdout and stderr of \
                             its own — it would write into the service's captured output",
                            i + 1
                        ));
                    }
                }
                if let Some(flag) = reserved
                    && !skipped[i]
                {
                    violations.push(format!(
                        "{rel}:{} `{name}` uses {flag} — a window by construction",
                        i + 1
                    ));
                }
            }
        }

        assert_eq!(
            sites,
            INVENTORIED_SITES.len(),
            "the spawn sweep saw {sites} sites, not the {} the inventory lists — a new site \
             needs the flag and a name in that list, and a scan that stopped reading the \
             tree would find fewer",
            INVENTORIED_SITES.len()
        );
        assert!(
            violations.is_empty(),
            "the service must never put a console window on the screen, and no child may inherit \
             its streams:\n{violations:#?}"
        );
    }

    /// The one line the module docs' premise rests on: this service's own image is windowed because
    /// the crate root says so, and the `not(test)` guard keeps the test harness a console program.
    /// No other lane would notice its removal.
    #[test]
    fn the_binary_is_built_as_a_windowed_image() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/main.rs");
        let source = std::fs::read_to_string(&path).expect("read the binary's crate root");
        let attribute = r#"#![cfg_attr(not(test), windows_subsystem = "windows")]"#;
        assert!(
            source.contains(attribute),
            "{} must carry {attribute} — a Windows launch of the product is \
             console-less because of it, where the test harness keeps its console",
            path.display()
        );
    }
}
