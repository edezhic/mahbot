//! `stray_processes` — the processes belonging to one garbage artifact.
//!
//! The Sanitation role's task is to remove garbage, and a running process can outlive the files
//! it came from: a prototype still serving out of an old tree, or a process that tree spawned and
//! has been running for a day. This tool is the one sanctioned way to see those processes and end
//! them. It is held by the Sanitation role alone — the read-only shell refuses process-ending
//! commands, and every other role that runs one keeps that refusal.
//!
//! A process belongs to the artifact when it runs from it (its working directory, executable or
//! command line names the path), holds one of the artifact's own files open, or was spawned by a
//! process that does. The tool reports those and only those; it never walks the machine's process
//! table as a thing to act on.
//!
//! Two rules are the agent's, stated in the description rather than enforced here: nothing that
//! has been running for less than 24 hours is garbage, and the running service, its agents, other
//! agents' current work and the product's own helpers are never garbage. The tool reports each
//! process's age and refuses only what it must: the service it runs in and that service's
//! parents. `stop` takes the start time `list` reported as an identity witness, so a process
//! number that has been reused is reported instead of ending a stranger.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use async_trait::async_trait;
use serde_json::json;

use crate::Workspace;
use crate::tools::Tool;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix as platform;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as platform;

/// How long a process is given to end after it is asked before the survivors are ended forcibly.
const STOP_GRACE: Duration = Duration::from_secs(5);

/// How long a forced end is given to be observed before the answer reports a survivor.
const FORCE_GRACE: Duration = Duration::from_secs(2);

/// The most the whole ask phase may take, whatever the size of the tree: a wedged ask must not make
/// a large tree look hung, and whatever was not asked in time is ended forcibly.
const ASK_BUDGET: Duration = Duration::from_secs(10);

/// How long a stop gives each of its two phases. Production spends the two constants above
/// unchanged ([`Graces::PRODUCTION`]); a test passes shorter ones, so the escalation it asserts is
/// still the real one — a process that ignores the ask is still ended forcibly — without spending
/// the production grace.
#[derive(Clone, Copy)]
struct Graces {
    /// How long the tree is given after the ask ([`STOP_GRACE`]).
    ask: Duration,
    /// How long the forced end is given to be observed ([`FORCE_GRACE`]).
    force: Duration,
}

impl Graces {
    /// What production spends: [`STOP_GRACE`] and [`FORCE_GRACE`].
    const PRODUCTION: Graces = Graces {
        ask: STOP_GRACE,
        force: FORCE_GRACE,
    };
}

/// One live process as the platform layer reports it.
#[derive(Clone)]
struct Proc {
    pid: u32,
    ppid: u32,
    /// Epoch milliseconds the process started, which is also its identity witness.
    start_ms: u64,
    /// The command line, or the executable when the platform cannot read one.
    command: String,
    /// The working directory where the platform exposes another process's.
    cwd: Option<PathBuf>,
    /// The executable path where the platform exposes it.
    exe: Option<PathBuf>,
    /// Whether this process holds a file under the artifact being examined open.
    holds: bool,
}

/// Why the open-file probe saw only part of the artifact. Both variants are Windows-only: the unix
/// probe reads each process's own descriptor table and so knows exactly what it could not read.
#[cfg_attr(not(windows), expect(dead_code))]
#[derive(Clone, Copy)]
enum Partial {
    /// The walk stopped at its file cap.
    Truncated,
    /// The artifact is gone, so the files under it cannot be named.
    Gone,
}

/// A probe behind the table that did not complete, worded once where the answer is composed. Every
/// variant means the table or the held-file set may be missing a belonging process, so an answer
/// may claim that nothing belongs only when there is no probe at all.
#[cfg_attr(not(windows), expect(dead_code))]
enum Probe {
    /// The command-line probe failed (Windows WMI).
    CommandLines(String),
    /// The open-file probe itself failed.
    HoldersFailed(String),
    /// The open-file probe saw only part of the artifact.
    HoldersPartial(Partial),
    /// This many processes' open files could not be read.
    HoldersUnknown(usize),
}

/// The process table one call read, and the probe failures behind it.
struct Table {
    procs: Vec<Proc>,
    probes: Vec<Probe>,
}

/// The pids the open-file probe found holding the artifact, the pids it could not check, and
/// whether it saw every file.
struct Held {
    pids: HashSet<u32>,
    /// How many processes of our own would not give up their open files.
    unknown: usize,
    partial: Option<Partial>,
}

impl Held {
    /// Nothing found and nothing unreadable.
    fn none() -> Self {
        Held {
            pids: HashSet::new(),
            unknown: 0,
            partial: None,
        }
    }
}

/// One artifact: the spelling the answer names and the spelling a process reports for it.
struct Target {
    /// The spelling the answer names.
    name: PathBuf,
    /// The spelling the kernel and the open-file probe use.
    probe: PathBuf,
}

impl Target {
    /// Every spelling a process may report for the artifact.
    fn spellings(&self) -> Vec<&Path> {
        let mut spellings = vec![self.name.as_path()];
        if self.probe != self.name {
            spellings.push(self.probe.as_path());
        }
        spellings
    }
}

/// How a process belongs to the artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Relation {
    RunsFrom,
    Holds,
    /// The pid of the belonging process this one descends from.
    SpawnedBy(u32),
}

struct Belonging {
    proc: Proc,
    relation: Relation,
}

pub(crate) struct StrayProcessesTool;

#[async_trait]
impl Tool for StrayProcessesTool {
    fn name(&self) -> &'static str {
        "stray_processes"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &json!({
                "action": {
                    "type": "string",
                    "enum": ["list", "stop"],
                    "description": "`list` (the default) reports the processes belonging to the path; `stop` ends one process and what it spawned.",
                },
                "path": {
                    "type": "string",
                    "description": "The garbage artifact the processes belong to — the path the task authorizes cleaning. Relative paths resolve from the workspace.",
                },
                "pid": {
                    "type": "integer",
                    "description": "The process to stop, exactly as `list` reported it. Required for `stop`.",
                },
                "started": {
                    "type": "integer",
                    "description": "The start time `list` reported for that process, in epoch milliseconds. Required for `stop`; it tells a reused process number from the one you listed.",
                },
            }),
            &["path"],
        )
    }

    /// A listing carries the `started` witness `stop` requires; [`render_list`] bounds how much
    /// of the table it prints, so preserving it cannot flood the context.
    fn preserve_full_output(&self) -> bool {
        true
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> Result<String> {
        let action = args
            .get("action")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("list")
            .trim()
            .to_ascii_lowercase();
        let Some(raw_path) = args.get("path").and_then(serde_json::Value::as_str) else {
            return Ok(
                "Nothing was done: `path` is required and names the garbage artifact whose \
                 processes you want."
                    .into(),
            );
        };
        let raw_path = raw_path.trim();
        if raw_path.is_empty() {
            return Ok(
                "Nothing was done: `path` is empty and must name the garbage artifact whose \
                 processes you want."
                    .into(),
            );
        }
        let target = target_for(&ws.path, raw_path);
        match action.as_str() {
            "list" => list(&target).await,
            "stop" => {
                let Some(pid) = args
                    .get("pid")
                    .and_then(as_u64)
                    .and_then(|pid| u32::try_from(pid).ok())
                else {
                    return Ok(
                        "Nothing was stopped: `pid` is required and is the process `list` \
                         reported."
                            .into(),
                    );
                };
                let Some(started) = args.get("started").and_then(as_u64) else {
                    return Ok(
                        "Nothing was stopped: `started` is required and is the start time `list` \
                         reported for that process."
                            .into(),
                    );
                };
                stop(&target, pid, started, Graces::PRODUCTION).await
            }
            other => Ok(format!(
                "Nothing was done: `{other}` is not an action — use `list` or `stop`."
            )),
        }
    }
}

/// A number the model passed, as a JSON number or a numeric string.
fn as_u64(value: &serde_json::Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
}

/// The artifact as absolute path spellings: a relative one resolves from the workspace, as every
/// other tool's does. The probe reads the spelling a process reports — the canonical path, or, for a
/// tree that is already gone, the canonical spelling of its deepest surviving ancestor with the rest
/// appended, because a process keeps reporting the resolved path after the tree under it is deleted.
/// Windows reads the plain spelling: a canonical one is verbatim (`\\?\`), which the Restart
/// Manager does not take.
fn target_for(workspace: &str, raw: &str) -> Target {
    let path = Path::new(raw);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        Path::new(workspace).join(path)
    };
    let name = std::path::absolute(&joined).unwrap_or(joined);
    #[cfg(not(windows))]
    let canonical = std::fs::canonicalize(&name).ok();
    #[cfg(not(windows))]
    let probe = canonical
        .clone()
        .or_else(|| canonical_ancestor(&name))
        .unwrap_or_else(|| name.clone());
    #[cfg(windows)]
    let probe = name.clone();
    Target { name, probe }
}

/// The canonical spelling of a path that may no longer exist: canonicalise the deepest ancestor
/// that does and append the rest. `None` when that yields the path itself.
#[cfg(not(windows))]
fn canonical_ancestor(path: &Path) -> Option<PathBuf> {
    let mut ancestor = path;
    let mut rest = PathBuf::new();
    loop {
        if let Ok(canonical) = std::fs::canonicalize(ancestor) {
            let alias = canonical.join(&rest);
            return (alias != path).then_some(alias);
        }
        rest = Path::new(ancestor.file_name()?).join(&rest);
        ancestor = ancestor.parent()?;
    }
}

async fn list(target: &Target) -> Result<String> {
    let Table {
        mut procs,
        mut probes,
    } = platform::table().await?;
    mark_holders(&mut procs, &target.probe, &mut probes).await;
    Ok(render_list(
        &target.name,
        &belonging(&procs, &target.spellings()),
        &probes,
    ))
}

async fn stop(target: &Target, pid: u32, started: u64, graces: Graces) -> Result<String> {
    let Table {
        mut procs,
        mut probes,
    } = platform::table().await?;
    let Some(current) = procs.iter().find(|proc| proc.pid == pid) else {
        return Ok(with_notes(
            format!("Nothing was stopped: pid {pid} is not in the process table."),
            &probes,
        ));
    };
    if current.start_ms != started {
        return Ok(with_notes(
            format!(
                "Nothing was stopped: pid {pid} now belongs to a different process — the one you \
                 listed started {} ago, this one started {} ago. It runs: {}",
                format_age(age_ms(started)),
                format_age(age_ms(current.start_ms)),
                short_command(&current.command),
            ),
            &probes,
        ));
    }
    let excluded = excluded_pids(&procs);
    if excluded.contains(&pid) {
        return Ok(with_notes(
            format!(
                "Nothing was stopped: pid {pid} is the service this tool runs in, or one of its \
                 parents."
            ),
            &probes,
        ));
    }

    mark_holders(&mut procs, &target.probe, &mut probes).await;
    let tree = tree_of(&procs, pid, &excluded);
    let belongs_now = belonging(&procs, &target.spellings())
        .iter()
        .any(|item| item.proc.pid == pid);
    let before: HashSet<u32> = tree
        .iter()
        .filter(|proc| !still_ours(proc))
        .map(|proc| proc.pid)
        .collect();
    let ask_until = Instant::now() + ASK_BUDGET;
    for proc in tree.iter().rev() {
        if Instant::now() >= ask_until {
            break;
        }
        if !before.contains(&proc.pid) && still_ours(proc) {
            platform::signal(proc.pid, false).await;
        }
    }
    let after_ask = wait_gone(&tree, graces.ask).await;
    for proc in &tree {
        if !after_ask.contains(&proc.pid) && still_ours(proc) {
            platform::signal(proc.pid, true).await;
        }
    }
    let after_force = wait_gone(&tree, graces.force).await;

    Ok(render_stop(
        &target.name,
        pid,
        &tree,
        &Stopped {
            belongs_now,
            before: &before,
            after_ask: &after_ask,
            after_force: &after_force,
        },
        &probes,
    ))
}

/// An answer with the probes behind it appended.
fn with_notes(answer: String, probes: &[Probe]) -> String {
    let mut answer = answer;
    append_probes(&mut answer, probes);
    answer
}

/// Append each probe behind an answer, one note per line.
fn append_probes(answer: &mut String, probes: &[Probe]) {
    for probe in probes {
        let _ = write!(answer, "\n{}\n", render_probe(probe));
    }
}

/// Fold the open-file probe into `procs`, recording what it could not see.
async fn mark_holders(procs: &mut [Proc], target: &Path, probes: &mut Vec<Probe>) {
    match platform::holders(procs, target).await {
        Ok(held) => {
            for proc in procs.iter_mut() {
                proc.holds = held.pids.contains(&proc.pid);
            }
            if held.unknown > 0 {
                probes.push(Probe::HoldersUnknown(held.unknown));
            }
            if let Some(partial) = held.partial {
                probes.push(Probe::HoldersPartial(partial));
            }
        }
        Err(e) => probes.push(Probe::HoldersFailed(e.to_string())),
    }
}

/// A probe failure as the answer words it.
fn render_probe(probe: &Probe) -> String {
    match probe {
        Probe::CommandLines(e) => format!(
            "The command-line probe did not complete: {e}. What each process runs is shown from \
             its image path where it could not."
        ),
        Probe::HoldersFailed(e) => format!(
            "The open-file probe did not complete: {e}. Whether a process holds the artifact's \
             files open could not be checked; what each process runs and who spawned it still \
             identify what they can."
        ),
        Probe::HoldersPartial(Partial::Truncated) => "The open-file probe stopped at its file \
            limit, so a process holding one of the artifact's files open may be among them."
            .to_string(),
        Probe::HoldersPartial(Partial::Gone) => "The artifact no longer exists, so the files its \
            processes hold open cannot be observed on this platform; a process may still hold one \
            open."
            .to_string(),
        Probe::HoldersUnknown(count) => format!(
            "The open files of {count} process(es) could not be read; one holding the artifact's \
             files open may be among them."
        ),
    }
}

/// The artifact's processes, with descendants of a belonging process folded in.
fn belonging(procs: &[Proc], targets: &[&Path]) -> Vec<Belonging> {
    let target_texts: Vec<String> = targets
        .iter()
        .map(|target| normalize_text(&target.to_string_lossy()))
        .collect();
    let excluded = excluded_pids(procs);
    let mut relations: HashMap<u32, Relation> = HashMap::new();
    let mut roots: Vec<u32> = Vec::new();
    for proc in procs {
        if excluded.contains(&proc.pid) {
            continue;
        }
        let runs_from = targets.iter().any(|target| {
            proc.cwd.as_deref().is_some_and(|cwd| under(cwd, target))
                || proc.exe.as_deref().is_some_and(|exe| under(exe, target))
        }) || target_texts
            .iter()
            .any(|target| command_mentions(&proc.command, target));
        if runs_from {
            relations.insert(proc.pid, Relation::RunsFrom);
            roots.push(proc.pid);
        } else if proc.holds {
            relations.insert(proc.pid, Relation::Holds);
            roots.push(proc.pid);
        }
    }

    for (pid, root) in descendants(procs, &roots, &excluded) {
        relations.entry(pid).or_insert(Relation::SpawnedBy(root));
    }

    let by_pid: HashMap<u32, &Proc> = procs.iter().map(|proc| (proc.pid, proc)).collect();
    let mut out: Vec<Belonging> = relations
        .into_iter()
        .filter_map(|(pid, relation)| {
            by_pid.get(&pid).map(|proc| Belonging {
                proc: (*proc).clone(),
                relation,
            })
        })
        .collect();
    out.sort_by_key(|item| item.proc.pid);
    out
}

/// The service this tool runs in and its parents: the one process tree the tool will not end.
/// Ending the service would end the run making the call, and a parent is never the garbage.
fn excluded_pids(procs: &[Proc]) -> HashSet<u32> {
    let parents: HashMap<u32, u32> = procs.iter().map(|proc| (proc.pid, proc.ppid)).collect();
    let mut excluded = HashSet::new();
    let mut pid = std::process::id();
    while excluded.insert(pid) {
        let Some(&parent) = parents.get(&pid) else {
            break;
        };
        if parent == pid || parent == 0 {
            break;
        }
        pid = parent;
    }
    excluded
}

/// The descendants of `roots`, each paired with the root it descends from. A process that started
/// before the parent whose pid it names is an orphan of an earlier process that held that number,
/// not a descendant, so it is skipped. The roots themselves are not returned.
fn descendants(procs: &[Proc], roots: &[u32], excluded: &HashSet<u32>) -> Vec<(u32, u32)> {
    let by_pid: HashMap<u32, &Proc> = procs.iter().map(|proc| (proc.pid, proc)).collect();
    let children = children_map(procs);
    let mut seen: HashSet<u32> = roots.iter().copied().collect();
    let mut queue: VecDeque<(u32, u32)> = roots.iter().map(|&root| (root, root)).collect();
    let mut out = Vec::new();
    while let Some((pid, root)) = queue.pop_front() {
        for &child in children.get(&pid).map_or(&[][..], Vec::as_slice) {
            if excluded.contains(&child) || !seen.insert(child) {
                continue;
            }
            if let (Some(child_proc), Some(parent_proc)) = (by_pid.get(&child), by_pid.get(&pid))
                && child_proc.start_ms < parent_proc.start_ms
            {
                continue;
            }
            out.push((child, root));
            queue.push_back((child, root));
        }
    }
    out
}

/// The named process and every descendant reachable by parent pid, root first. The service and its
/// parents are excluded exactly as `belonging` excludes them, so a stale or reused parent pid that
/// puts a guard process under the named one cannot get it ended.
fn tree_of(procs: &[Proc], root: u32, excluded: &HashSet<u32>) -> Vec<Proc> {
    let by_pid: HashMap<u32, &Proc> = procs.iter().map(|proc| (proc.pid, proc)).collect();
    let Some(root_proc) = by_pid.get(&root) else {
        return Vec::new();
    };
    let mut out = vec![(*root_proc).clone()];
    for (pid, _) in descendants(procs, &[root], excluded) {
        if let Some(proc) = by_pid.get(&pid) {
            out.push((*proc).clone());
        }
    }
    out
}

fn children_map(procs: &[Proc]) -> HashMap<u32, Vec<u32>> {
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for proc in procs {
        children.entry(proc.ppid).or_default().push(proc.pid);
    }
    children
}

/// Whether the process at `pid` is still the one the tree recorded, not a later process that
/// inherited the number.
fn still_ours(proc: &Proc) -> bool {
    platform::identity(proc.pid) == Some(proc.start_ms)
}

/// Wait out a grace period, returning the pids that are gone (or whose number was reused).
async fn wait_gone(tree: &[Proc], grace: Duration) -> HashSet<u32> {
    let deadline = Instant::now() + grace;
    loop {
        let gone: HashSet<u32> = tree
            .iter()
            .filter(|proc| !still_ours(proc))
            .map(|proc| proc.pid)
            .collect();
        if gone.len() == tree.len() || Instant::now() >= deadline {
            return gone;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The most processes one answer prints; a broader artifact is narrowed by the agent rather than
/// flooding the context, and a larger stop tree is summarised while its survivor count still covers
/// all of it.
const MAX_PRINTED: usize = 20;

/// The most of one command line an answer prints.
const MAX_COMMAND_CHARS: usize = 240;

/// With no probe behind the table the empty answer is definite; any probe at all could have hidden
/// a belonging process, so then it says only that none was found.
fn render_list(target: &Path, items: &[Belonging], probes: &[Probe]) -> String {
    let mut out = String::new();
    if items.is_empty() {
        if probes.is_empty() {
            let _ = writeln!(out, "No process belongs to {}.", target.display());
        } else {
            let _ = writeln!(
                out,
                "No process was found that belongs to {}, but a probe did not complete, so one may \
                 have been missed.",
                target.display()
            );
        }
    } else {
        let _ = writeln!(out, "Processes belonging to {}:", target.display());
        for item in items.iter().take(MAX_PRINTED) {
            out.push_str(&render_proc(item));
        }
        let more = items.len().saturating_sub(MAX_PRINTED);
        if more > 0 {
            let _ = writeln!(
                out,
                "\n… and {more} more process(es) belong to this path; name a narrower artifact to \
                 see them."
            );
        }
    }
    append_probes(&mut out, probes);
    out
}

fn render_proc(item: &Belonging) -> String {
    let proc = &item.proc;
    let mut out = format!(
        "\npid {} — parent {} — running {} — started {}\n  command: {}\n",
        proc.pid,
        proc.ppid,
        format_age(age_ms(proc.start_ms)),
        proc.start_ms,
        short_command(&proc.command),
    );
    if let Some(cwd) = &proc.cwd {
        let _ = writeln!(out, "  cwd: {}", cwd.display());
    }
    if let Some(exe) = &proc.exe {
        let _ = writeln!(out, "  exe: {}", exe.display());
    }
    let relation = match item.relation {
        Relation::RunsFrom if proc.holds => {
            "runs from the garbage and holds its own files open".to_string()
        }
        Relation::RunsFrom => "runs from the garbage".to_string(),
        Relation::Holds => "holds the garbage's own files open".to_string(),
        Relation::SpawnedBy(root) => format!("descends from pid {root}"),
    };
    let _ = writeln!(out, "  belongs: {relation}");
    out
}

/// What one `stop` observed, as the answer reports it.
#[derive(Clone, Copy)]
struct Stopped<'a> {
    belongs_now: bool,
    before: &'a HashSet<u32>,
    after_ask: &'a HashSet<u32>,
    after_force: &'a HashSet<u32>,
}

fn render_stop(
    target: &Path,
    pid: u32,
    tree: &[Proc],
    state: &Stopped,
    probes: &[Probe],
) -> String {
    let Stopped {
        belongs_now,
        before,
        after_ask,
        after_force,
    } = *state;
    let mut out = format!(
        "Stop result for pid {pid}, artifact {}:\n",
        target.display()
    );
    if !belongs_now {
        let _ = write!(
            out,
            "Note: the process does not belong to the artifact — not by the path it runs from, \
             not by the files it holds open, and not as a descendant of one that does."
        );
        if !probes.is_empty() {
            let _ = write!(
                out,
                " A probe behind the process table did not complete, so it may still belong \
                 through a relation the probe could not see."
            );
        }
        out.push('\n');
    }
    for proc in tree.iter().take(MAX_PRINTED) {
        let outcome = if before.contains(&proc.pid) {
            "already gone"
        } else if after_ask.contains(&proc.pid) {
            "ended after the ask"
        } else if after_force.contains(&proc.pid) {
            "ended forcibly"
        } else {
            "still running"
        };
        let _ = write!(
            out,
            "\npid {} — running {} — {outcome}\n  command: {}\n",
            proc.pid,
            format_age(age_ms(proc.start_ms)),
            short_command(&proc.command),
        );
    }
    let more = tree.len().saturating_sub(MAX_PRINTED);
    if more > 0 {
        let _ = writeln!(
            out,
            "\n… and {more} more process(es) in the tree are not listed individually."
        );
    }
    let survivors = tree
        .iter()
        .filter(|proc| !after_force.contains(&proc.pid))
        .count();
    if survivors > 0 {
        let _ = write!(
            out,
            "\n{survivors} process(es) in the tree are still running after the forced end.\n"
        );
    }
    append_probes(&mut out, probes);
    out
}

/// A command line as the answer prints it, bounded so one long argument cannot flood the context.
fn short_command(command: &str) -> String {
    if command.is_empty() {
        return "(not readable)".to_string();
    }
    if command.chars().count() <= MAX_COMMAND_CHARS {
        return command.to_string();
    }
    let cut: String = command.chars().take(MAX_COMMAND_CHARS).collect();
    format!("{cut}…")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

fn age_ms(start_ms: u64) -> u64 {
    now_ms().saturating_sub(start_ms)
}

fn format_age(ms: u64) -> String {
    let secs = ms / 1000;
    let days = secs / 86_400;
    let hours = (secs % 86_400) / 3_600;
    let minutes = (secs % 3_600) / 60;
    if days > 0 {
        format!("{days}d {hours}h")
    } else if hours > 0 {
        format!("{hours}h {minutes}m")
    } else if minutes > 0 {
        format!("{minutes}m")
    } else {
        "under a minute".to_string()
    }
}

/// A path as the comparison spells it: the `(deleted)` suffix a unix link reports is not part of
/// the path, and Windows compares case-insensitively with one separator.
fn normalize_text(text: &str) -> String {
    let text = text.strip_suffix(" (deleted)").unwrap_or(text);
    #[cfg(windows)]
    {
        let stripped = crate::util::strip_verbatim_prefix(Path::new(text));
        stripped.to_string_lossy().replace('/', "\\").to_lowercase()
    }
    #[cfg(not(windows))]
    {
        text.to_owned()
    }
}

fn trim_separator(mut text: String) -> String {
    while text.len() > 1 && text.ends_with(std::path::MAIN_SEPARATOR) {
        text.pop();
    }
    text
}

fn under(child: &Path, parent: &Path) -> bool {
    under_text(&child.to_string_lossy(), &parent.to_string_lossy())
}

/// Whether `child` is `parent` or lives under it, as the platform's paths compare.
fn under_text(child: &str, parent: &str) -> bool {
    let child = normalize_text(child);
    let parent = normalize_text(parent);
    !parent.is_empty() && crate::util::is_within(Path::new(&child), Path::new(&parent))
}

/// Whether a command line names the artifact as a whole path, not as a prefix of another one.
fn command_mentions(command: &str, target: &str) -> bool {
    let haystack = normalize_text(command);
    let needle = trim_separator(normalize_text(target));
    if needle.is_empty() {
        return false;
    }
    let mut from = 0;
    let step = needle.chars().next().map_or(1, char::len_utf8);
    while let Some(index) = haystack[from..].find(&needle) {
        let start = from + index;
        let end = start + needle.len();
        let before = haystack[..start].chars().next_back();
        let after = haystack[end..].chars().next();
        let before_ok = before.is_none_or(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    '"' | '\'' | '=' | '(' | '[' | ':' | '<' | '>' | '|' | '&' | ';'
                )
        });
        let after_ok = after.is_none_or(|c| {
            c.is_whitespace() || matches!(c, '"' | '\'' | '/' | '\\' | ')' | ']' | ':' | ',' | ';')
        });
        if before_ok && after_ok {
            return true;
        }
        from = start + step;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn belonging_to(procs: &[Proc], target: &Path) -> Vec<Belonging> {
        belonging(procs, &[target])
    }

    fn proc(pid: u32, parent: u32, cwd: Option<&str>, command: &str) -> Proc {
        Proc {
            pid,
            ppid: parent,
            start_ms: 1_000,
            command: command.to_string(),
            cwd: cwd.map(PathBuf::from),
            exe: None,
            holds: false,
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_deleted_tree_probes_the_spelling_the_kernel_reports() {
        // The agent names the tree through the temporary-directory alias; libproc reports the
        // resolved path, so the probe has to read that one even though the tree is gone.
        let target = target_for("/", "/tmp/mahbot/old");
        assert_eq!(target.probe, PathBuf::from("/private/tmp/mahbot/old"));
        let spellings = target.spellings();
        assert!(spellings.contains(&Path::new("/tmp/mahbot/old")));
        assert!(spellings.contains(&Path::new("/private/tmp/mahbot/old")));
    }

    #[test]
    fn the_tool_loads_its_own_description_asset() {
        // A renamed tool whose asset key did not follow would panic in production; the pointer the
        // description ends with names the tool, so the reference key is checked too.
        let description = StrayProcessesTool.description();
        assert!(!description.trim().is_empty());
        assert!(description.contains("\"stray_processes\""), "{description}");
    }

    #[test]
    fn a_process_running_from_the_artifact_belongs() {
        let target = Path::new("/tmp/mahbot/old");
        let procs = vec![
            proc(10, 1, Some("/tmp/mahbot/old/build"), "make"),
            proc(20, 1, Some("/tmp/elsewhere"), "sleep 30"),
        ];
        let items = belonging_to(&procs, target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].proc.pid, 10);
        assert_eq!(items[0].relation, Relation::RunsFrom);
    }

    #[test]
    fn a_process_running_from_the_artifact_by_its_executable_belongs() {
        let target = Path::new("/tmp/mahbot/old");
        let mut runner = proc(10, 1, Some("/"), "serve");
        runner.exe = Some(PathBuf::from("/tmp/mahbot/old/bin/serve"));
        let items = belonging_to(&[runner], target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].relation, Relation::RunsFrom);
        let text = render_proc(&items[0]);
        assert!(text.contains("exe: /tmp/mahbot/old/bin/serve"), "{text}");
    }

    #[test]
    fn a_process_holding_the_artifacts_files_belongs() {
        let target = Path::new("/tmp/mahbot/old");
        let mut holder = proc(10, 1, Some("/"), "editor");
        holder.holds = true;
        let items = belonging_to(&[holder], target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].relation, Relation::Holds);
    }

    #[test]
    fn the_rendered_relation_names_how_the_process_belongs() {
        let target = Path::new("/tmp/mahbot/old");
        let mut runner = proc(10, 1, Some("/tmp/mahbot/old"), "serve");
        runner.holds = true;
        let mut holder = proc(11, 1, Some("/"), "editor");
        holder.holds = true;
        let child = proc(12, 10, Some("/"), "worker");
        let items = belonging_to(&[runner, holder, child], target);
        let text: String = items.iter().map(render_proc).collect();
        assert!(
            text.contains("runs from the garbage and holds its own files open"),
            "{text}"
        );
        assert!(
            text.contains("holds the garbage's own files open"),
            "{text}"
        );
        assert!(text.contains("descends from pid 10"), "{text}");
    }

    #[test]
    fn a_broad_listing_is_bounded_with_a_remainder_line() {
        let target = Path::new("/tmp/mahbot/old");
        let procs: Vec<Proc> = (1000..)
            .take(MAX_PRINTED + 2)
            .map(|pid| proc(pid, 1, Some("/tmp/mahbot/old"), "serve"))
            .collect();
        let items = belonging_to(&procs, target);
        let text = render_list(target, &items, &[]);
        assert_eq!(text.matches("  belongs:").count(), MAX_PRINTED, "{text}");
        assert!(text.contains("… and 2 more process(es)"), "{text}");
    }

    #[test]
    fn an_empty_listing_that_a_failed_probe_narrowed_claims_no_absence() {
        let target = Path::new("/tmp/mahbot/old");
        let certain = render_list(target, &[], &[]);
        assert!(
            certain.contains("No process belongs to /tmp/mahbot/old."),
            "{certain}"
        );
        let narrowed = render_list(target, &[], &[Probe::HoldersPartial(Partial::Truncated)]);
        assert!(narrowed.contains("may have been missed"), "{narrowed}");
        assert!(!narrowed.contains("No process belongs"), "{narrowed}");
    }

    #[test]
    fn a_stop_that_cannot_be_certain_says_the_process_may_still_belong() {
        let target = Path::new("/tmp/mahbot/old");
        let tree = vec![proc(10, 1, Some("/"), "serve")];
        let empty = HashSet::new();
        let text = render_stop(
            target,
            10,
            &tree,
            &Stopped {
                belongs_now: false,
                before: &empty,
                after_ask: &empty,
                after_force: &empty,
            },
            &[Probe::HoldersUnknown(3)],
        );
        assert!(
            text.contains("A probe behind the process table did not complete"),
            "{text}"
        );
        let plain = render_stop(
            target,
            10,
            &tree,
            &Stopped {
                belongs_now: false,
                before: &empty,
                after_ask: &empty,
                after_force: &empty,
            },
            &[],
        );
        assert!(!plain.contains("did not complete"), "{plain}");
    }

    #[test]
    fn the_service_and_its_parents_are_never_in_a_stop_tree() {
        // The guard process is a child of the named leftover in the table, which is how an
        // unreadable intermediate process makes it reachable. The walk must still leave it out.
        let leftover = proc(999_001, 1, Some("/tmp/mahbot/old"), "serve");
        let mut guard = proc(std::process::id(), 999_001, Some("/"), "mahbot");
        guard.start_ms = 2_000;
        let procs = vec![leftover, guard];
        let excluded = excluded_pids(&procs);
        assert!(excluded.contains(&std::process::id()));
        let tree = tree_of(&procs, 999_001, &excluded);
        assert_eq!(
            tree.len(),
            1,
            "{:?}",
            tree.iter().map(|p| p.pid).collect::<Vec<_>>()
        );
        assert_eq!(tree[0].pid, 999_001);
    }

    #[test]
    fn a_long_command_line_is_cut_in_the_answer() {
        assert_eq!(short_command(""), "(not readable)");
        let command = "x".repeat(MAX_COMMAND_CHARS + 10);
        let text = short_command(&command);
        assert_eq!(text.chars().count(), MAX_COMMAND_CHARS + 1);
        assert!(text.ends_with('…'), "{text}");
    }

    #[test]
    fn a_large_tree_is_summarised_rather_than_listed_whole() {
        let target = Path::new("/tmp/mahbot/old");
        let tree: Vec<Proc> = (1000..)
            .take(MAX_PRINTED + 1)
            .map(|pid| proc(pid, 1, Some("/"), "serve"))
            .collect();
        let empty = HashSet::new();
        let text = render_stop(
            target,
            1,
            &tree,
            &Stopped {
                belongs_now: true,
                before: &empty,
                after_ask: &empty,
                after_force: &empty,
            },
            &[],
        );
        assert!(text.contains("… and 1 more process(es)"), "{text}");
    }

    #[test]
    fn a_command_line_naming_the_artifact_after_a_shell_operator_belongs() {
        let target = Path::new("/tmp/mahbot/old");
        let procs = vec![proc(
            10,
            1,
            Some("/"),
            "sh -c exec 3<>/tmp/mahbot/old/held.txt",
        )];
        let items = belonging_to(&procs, target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].relation, Relation::RunsFrom);
    }

    #[test]
    fn a_command_line_naming_the_artifact_belongs_even_from_another_directory() {
        let target = Path::new("/tmp/mahbot/old");
        let procs = vec![proc(
            10,
            1,
            Some("/"),
            "python3 -m http.server --directory /tmp/mahbot/old 8000",
        )];
        let items = belonging_to(&procs, target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].relation, Relation::RunsFrom);
    }

    #[test]
    fn a_prefix_of_another_path_is_not_the_artifact() {
        let target = Path::new("/tmp/mahbot/old");
        let procs = vec![proc(
            10,
            1,
            Some("/"),
            "python3 -m http.server --directory /tmp/mahbot/older 8000",
        )];
        assert!(belonging_to(&procs, target).is_empty());
    }

    #[test]
    fn a_deleted_working_directory_still_matches() {
        let target = Path::new("/tmp/mahbot/old");
        let procs = vec![proc(10, 1, Some("/tmp/mahbot/old (deleted)"), "serve")];
        let items = belonging_to(&procs, target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].relation, Relation::RunsFrom);
    }

    #[test]
    fn descendants_of_a_belonging_process_belong_through_it() {
        let target = Path::new("/tmp/mahbot/old");
        let procs = vec![
            proc(10, 1, Some("/tmp/mahbot/old"), "serve"),
            proc(11, 10, Some("/"), "worker"),
            proc(12, 11, Some("/var"), "grandchild"),
            proc(20, 1, Some("/var"), "unrelated"),
        ];
        let items = belonging_to(&procs, target);
        let relations: HashMap<u32, Relation> = items
            .into_iter()
            .map(|item| (item.proc.pid, item.relation))
            .collect();
        assert_eq!(relations.get(&10), Some(&Relation::RunsFrom));
        assert_eq!(relations.get(&11), Some(&Relation::SpawnedBy(10)));
        assert_eq!(relations.get(&12), Some(&Relation::SpawnedBy(10)));
        assert!(!relations.contains_key(&20));
    }

    #[test]
    fn the_service_and_its_parents_are_never_listed() {
        let target = Path::new("/tmp/mahbot/old");
        let self_pid = std::process::id();
        let parent = self_pid.saturating_add(1);
        let procs = vec![
            proc(parent, 1, Some("/tmp/mahbot/old"), "terminal"),
            proc(self_pid, parent, Some("/tmp/mahbot/old"), "mahbot"),
            proc(10, self_pid, Some("/tmp/mahbot/old"), "a shell"),
        ];
        let items = belonging_to(&procs, target);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].proc.pid, 10);
    }

    /// The graces production spends, and the budget that bounds the ask phase.
    #[test]
    fn the_production_graces_are_the_ones_a_stop_spends() {
        assert_eq!(Graces::PRODUCTION.ask, Duration::from_secs(5));
        assert_eq!(Graces::PRODUCTION.force, Duration::from_secs(2));
        assert_eq!(ASK_BUDGET, Duration::from_secs(10));
    }

    #[test]
    fn a_child_that_started_before_the_process_naming_its_parent_is_an_orphan() {
        let target = Path::new("/tmp/mahbot/old");
        let mut root = proc(10, 1, Some("/tmp/mahbot/old"), "serve");
        root.start_ms = 5_000;
        let mut orphan = proc(11, 10, Some("/"), "old-orphan");
        orphan.start_ms = 1_000;
        let mut child = proc(12, 10, Some("/"), "real-child");
        child.start_ms = 6_000;
        let pids: Vec<u32> = belonging_to(&[root, orphan, child], target)
            .iter()
            .map(|item| item.proc.pid)
            .collect();
        assert!(pids.contains(&10), "{pids:?}");
        assert!(!pids.contains(&11), "{pids:?}");
        assert!(pids.contains(&12), "{pids:?}");
    }

    #[test]
    fn the_age_reads_in_days_hours_and_minutes() {
        assert_eq!(format_age(2 * 86_400_000 + 3 * 3_600_000), "2d 3h");
        assert_eq!(format_age(3 * 3_600_000 + 4 * 60_000), "3h 4m");
        assert_eq!(format_age(41 * 60_000), "41m");
        assert_eq!(format_age(30_000), "under a minute");
    }

    #[cfg(unix)]
    mod live {
        use super::*;
        use std::process::Stdio;

        fn target(path: &Path) -> Target {
            target_for("/", &path.to_string_lossy())
        }

        fn spawn_in(dir: &Path) -> tokio::process::Child {
            tokio::process::Command::new("sleep")
                .arg("60")
                .current_dir(dir)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn sleep")
        }

        /// The graces a stop in these cases spends: long enough for a real ask to land and a real
        /// escalation to be observed, short enough that neither costs the production wait.
        fn short_graces() -> Graces {
            Graces {
                ask: Duration::from_millis(300),
                force: Duration::from_millis(500),
            }
        }

        /// Wait until the tool's own listing names `pid` with `expected` — the observable the case
        /// below asserts — rather than sleeping a fixed time for the child to have exec'd. Bounded
        /// well past any real start; the assertion that follows is what fails if it never appears.
        async fn wait_listed(pid: u32, dir: &Path, expected: &str) {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let listed = list(&target(dir)).await.expect("list");
                if listed.contains(&format!("pid {pid}")) && listed.contains(expected) {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "pid {pid} never appeared as `{expected}` for {}: {listed}",
                    dir.display()
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }

        #[tokio::test]
        async fn a_process_that_only_holds_the_artifacts_file_is_listed() {
            // The holder runs elsewhere and names nothing in the artifact: only the open file ties
            // it to the garbage.
            let dir = tempfile::tempdir().expect("temp dir");
            let file = dir.path().join("held.txt");
            std::fs::write(&file, b"x").expect("a file to hold");
            let mut child = tokio::process::Command::new("sh")
                .arg("-c")
                .arg(format!("exec 3<{}; sleep 60", file.display()))
                .current_dir(std::env::temp_dir())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn a holder");
            let pid = child.id().expect("pid");
            wait_listed(pid, dir.path(), "holds the garbage's own files open").await;

            let listed = list(&target(dir.path())).await.expect("list");
            assert!(listed.contains(&format!("pid {pid}")), "{listed}");
            assert!(
                listed.contains("holds the garbage's own files open"),
                "{listed}"
            );
            let _ = child.kill().await;
        }

        #[tokio::test]
        async fn a_process_running_from_a_deleted_artifact_is_listed() {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut child = spawn_in(dir.path());
            let pid = child.id().expect("pid");
            wait_listed(pid, dir.path(), "runs from the garbage").await;
            std::fs::remove_dir_all(dir.path()).expect("the artifact is deleted");

            let listed = list(&target(dir.path())).await.expect("list");
            assert!(listed.contains(&format!("pid {pid}")), "{listed}");
            assert!(listed.contains("runs from the garbage"), "{listed}");
            let _ = child.kill().await;
        }

        #[tokio::test]
        async fn a_quiet_artifact_answers_without_a_hedge() {
            // Other users' and system processes are not this table's business: a directory nothing
            // runs from and nothing holds open must answer plainly, not hedge.
            let dir = tempfile::tempdir().expect("temp dir");
            let answer = list(&target(dir.path())).await.expect("list");
            assert!(answer.contains("No process belongs to"), "{answer}");
            assert!(!answer.contains("may have been missed"), "{answer}");
        }

        #[tokio::test]
        async fn a_process_running_from_the_artifact_is_listed_and_stopped() {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut child = spawn_in(dir.path());
            let pid = child.id().expect("pid");
            wait_listed(pid, dir.path(), "runs from the garbage").await;

            let listed = list(&target(dir.path())).await.expect("list");
            assert!(listed.contains(&format!("pid {pid}")), "{listed}");
            assert!(listed.contains("runs from the garbage"), "{listed}");

            let start = platform::identity(pid).expect("start time");
            let answer = stop(&target(dir.path()), pid, start, short_graces())
                .await
                .expect("stop");
            assert!(
                answer.contains("ended after the ask") || answer.contains("already gone"),
                "{answer}"
            );
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
            assert!(platform::identity(pid).is_none(), "{answer}");
        }

        #[tokio::test]
        async fn the_tool_lists_and_stops_through_its_arguments() {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut child = spawn_in(dir.path());
            let pid = child.id().expect("pid");
            wait_listed(pid, dir.path(), "runs from the garbage").await;

            let ws = crate::workspace::test_ws("test");
            let listed = StrayProcessesTool
                .execute(&ws, json!({"path": dir.path()}))
                .await
                .expect("list");
            assert!(listed.contains(&format!("pid {pid}")), "{listed}");

            let start = platform::identity(pid).expect("start time");
            let answer = StrayProcessesTool
                .execute(
                    &ws,
                    json!({"action": "stop", "path": dir.path(), "pid": pid, "started": start}),
                )
                .await
                .expect("stop");
            assert!(answer.contains("ended after the ask"), "{answer}");
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
            assert!(platform::identity(pid).is_none(), "{answer}");
        }

        #[tokio::test]
        async fn a_process_that_ignores_the_ask_is_ended_forcibly() {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut child = tokio::process::Command::new("sh")
                .args(["-c", "trap '' TERM; sleep 60"])
                .current_dir(dir.path())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn a process that ignores TERM");
            let pid = child.id().expect("pid");
            wait_listed(pid, dir.path(), "runs from the garbage").await;

            let start = platform::identity(pid).expect("start time");
            let answer = stop(&target(dir.path()), pid, start, short_graces())
                .await
                .expect("stop");
            assert!(answer.contains("ended forcibly"), "{answer}");
            assert!(platform::identity(pid).is_none(), "{answer}");
            let _ = tokio::time::timeout(Duration::from_secs(5), child.wait()).await;
        }

        #[tokio::test]
        async fn a_reused_number_is_reported_instead_of_stopping_a_stranger() {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut child = spawn_in(dir.path());
            let pid = child.id().expect("pid");
            wait_listed(pid, dir.path(), "runs from the garbage").await;

            let start = platform::identity(pid).expect("start time");
            let answer = stop(
                &target(dir.path()),
                pid,
                start.saturating_add(1),
                short_graces(),
            )
            .await
            .expect("stop");
            assert!(answer.contains("different process"), "{answer}");
            assert!(platform::identity(pid).is_some(), "{answer}");
            child.kill().await.expect("kill");
        }

        #[tokio::test]
        async fn the_service_is_never_stopped() {
            let dir = tempfile::tempdir().expect("temp dir");
            let pid = std::process::id();
            let start = platform::identity(pid).expect("start time");
            let answer = stop(&target(dir.path()), pid, start, short_graces())
                .await
                .expect("stop");
            assert!(answer.contains("service this tool runs in"), "{answer}");
        }
    }
}
