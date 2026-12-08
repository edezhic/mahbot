//! `mahbot bench-openrouter` — standalone OpenRouter provider benchmark CLI.
//!
//! Dispatched from `main()` BEFORE the instance flock is acquired (like `debug` and
//! `__grep-engine`), so it runs while an instance holds the storage location. It
//! never opens a live store: held, it resolves the worker model / provider key
//! through that instance's debug channel; only when nothing holds it does it read
//! the config store directly (ReadOnly|NoLock) — `mahbot debug`'s routing — and a
//! probe that cannot tell refuses instead of opening.
//!
//! `--dry-run` runs the full discovery (models catalog, requested-model endpoints,
//! key envelope) and cost-based provider selection, then emits the canonical plan
//! JSON with ZERO chat-completions calls and no privacy fetch. The default mode adds
//! the TTL-ladder executor: one tokio task per selected provider runs the warmup +
//! ladder rounds against the pinned endpoint, and the run writes report.json /
//! summary.md / providers.json / manifest.json under
//! `<output-dir>/bench-openrouter/<run-ts>/` plus a `latest/` mirror. The report
//! lists, per discovered endpoint, its static price per 1B tokens, the cache-hold
//! result ("does not cache" / TTL hold bucket / "not measured" / one of the two
//! truncation forms), whether it was selected for measurement, and whether using it
//! needs a non-default data-sharing setting.
//!
//! A full default ladder ([`run::DEFAULT_LADDER_SECS`], top rung one hour) sleeps for
//! the sum of its gaps — well over an hour and a half — plus request overhead, so the
//! run takes hours of wall clock and is meant to be started detached;
//! [`run::RUN_DEADLINE_MINS`] bounds it and [`run::OUTER_TIMEOUT`] bounds the process,
//! with the difference left for a request already in flight when the deadline fires.
//!
//! Without `--output-dir` the default is `~/.mahbot/benchmarks/<model-slug>/` — a
//! per-model folder from the model id ([`model_slug`]) — so parallel runs of
//! different models never contend for the output lock. `--output-dir` remains an
//! exact override.
//!
//! Exit codes: `0` dry-run success or a full run whose artifacts were written; `1`
//! hard error (bad key, unaffordable estimate, discovery failure, lock held, write
//! failure) — a full-run abort still writes the partial report first; `2` usage.
//!
//! The harness prompt lives at `src/prompt/bench_openrouter.md` and is loaded
//! through [`bench_system_prompt`], which enforces the "prompts under src/prompt/"
//! rule by construction.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::bail;
use serde_json::json;

use crate::util::lock::InstanceLockState;

mod classify;
mod discovery;
mod privacy;
pub(crate) mod report;
pub(crate) mod run;
mod select;

use crate::bench_openrouter::discovery::{
    DiscoveryClient, DiscoverySnapshot, EndpointInfo, Pricing, discover,
};
use crate::bench_openrouter::select::{
    ExclusionReason, SelectionDecision, SelectionInput, effective_target_count, estimate_cost,
    plan_cost, select_providers,
};

/// Tokens; a provider below this is not benchmarked.
const MIN_CONTEXT: i64 = 128_000;

/// Warmup rounds per provider: establish the base cache before the ladder.
const WARMUP_ROUNDS: usize = 2;

const CHARS_PER_TOKEN: f64 = 4.0;

/// Fixed prompt-history growth (tokens) added to the prefix estimate: the conversation grows across
/// the 2 warmup + N ladder rounds.
const HISTORY_GROWTH_TOKENS: f64 = 3360.0;

/// A CLI failure: `Usage` → exit 2 (with usage on stderr), `Hard` → exit 1.
#[derive(Debug)]
pub(crate) enum CliError {
    Usage(String),
    Hard(String),
}

/// `model` is fully resolved at parse time (flag > env `MAHBOT_BENCH_MODEL` >
/// read-only config-store `worker_model` > `DEFAULT_WORKER_MODEL`); the API key is
/// resolved later (flag > env > config store, hard error when unconfigured) so its
/// error path reports cleanly.
pub(crate) struct BenchOptions {
    pub model: String,
    pub api_key: Option<String>,
    pub cap_usd: f64,
    pub ladder_secs: Vec<u64>,
    pub providers: Option<Vec<String>>,
    pub prefix_chars: usize,
    pub output_dir: PathBuf,
    pub dry_run: bool,
}

/// One lowercase hex digit per 4-bit nibble.
const fn hex_digit(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        _ => (b'a' + n - 10) as char,
    }
}

/// A deterministic, path-safe folder name for the default per-model output
/// directory. Bytes in `[A-Za-z0-9.-]` are kept verbatim, every other byte
/// (including `/` and `_`) becomes `_` + two lowercase hex digits. The mapping is
/// injective because `_` is never kept verbatim (a literal `_` becomes `_5f`), so a
/// slug decodes back unambiguously: `a/b` → `a_2fb`, `a_b` → `a_5fb`, `a-b` → `a-b`.
#[must_use]
fn model_slug(model: &str) -> String {
    let mut slug = String::with_capacity(model.len() + 8);
    for b in model.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'-' => slug.push(b as char),
            _ => {
                slug.push('_');
                slug.push(hex_digit(b >> 4));
                slug.push(hex_digit(b & 0x0f));
            }
        }
    }
    slug
}

/// Fetch the value of `flag` — either the inline `--flag=value` part or the next argument; advances
/// `i` in the latter case.
fn next_value(
    args: &[String],
    i: &mut usize,
    inline: Option<String>,
    flag: &str,
) -> Result<String, CliError> {
    if let Some(v) = inline {
        if v.is_empty() {
            return Err(CliError::Usage(format!(
                "flag {flag} requires a non-empty value"
            )));
        }
        return Ok(v);
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| CliError::Usage(format!("flag {flag} requires a value")))
}

fn parse_ladder(s: &str) -> Result<Vec<u64>, CliError> {
    let vals: Result<Vec<u64>, CliError> = s
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| {
            p.parse::<u64>().map_err(|_| {
                CliError::Usage(format!("invalid --ladder value '{p}' (expected integers)"))
            })
        })
        .collect();
    let vals = vals?;
    if vals.is_empty() {
        return Err(CliError::Usage(
            "--ladder must contain at least one gap (seconds)".to_string(),
        ));
    }
    Ok(vals)
}

impl BenchOptions {
    /// Manual parsing, mirroring the debug subcommand's style; both `--flag value`
    /// and `--flag=value` are accepted. The model lookup is this subcommand's first
    /// store read and runs under `budget` — the command's one read clock
    /// ([`crate::db::read_limit`]), which the caller started and also hands to the
    /// later key lookup.
    pub(crate) fn parse(
        args: &[String],
        budget: &crate::db::read_limit::Budget,
    ) -> Result<Self, CliError> {
        let mut model: Option<String> = None;
        let mut api_key: Option<String> = None;
        let mut cap_usd = 2.00;
        let mut ladder_secs: Vec<u64> = run::DEFAULT_LADDER_SECS.to_vec();
        let mut providers: Option<Vec<String>> = None;
        let mut prefix_chars: usize = 64_000;
        let mut output_dir: Option<PathBuf> = None;
        let mut dry_run = false;

        let mut i = 0;
        while i < args.len() {
            let arg = args[i].clone();
            let (name, inline) = match arg.split_once('=') {
                Some((n, v)) if n.starts_with("--") => (n.to_string(), Some(v.to_string())),
                _ => (arg.clone(), None),
            };
            match name.as_str() {
                "--model" => model = Some(next_value(args, &mut i, inline, "--model")?),
                "--api-key" => api_key = Some(next_value(args, &mut i, inline, "--api-key")?),
                "--cap-usd" => {
                    let v = next_value(args, &mut i, inline, "--cap-usd")?;
                    cap_usd = v.parse::<f64>().map_err(|_| {
                        CliError::Usage(format!(
                            "invalid --cap-usd value '{v}' (expected a number)"
                        ))
                    })?;
                }
                "--ladder" => {
                    let v = next_value(args, &mut i, inline, "--ladder")?;
                    ladder_secs = parse_ladder(&v)?;
                }
                "--providers" => {
                    let v = next_value(args, &mut i, inline, "--providers")?;
                    // An empty list names no tag, so it is no allowlist at all: `--providers ""`
                    // must not silently exempt the run from the twenty-endpoint ceiling.
                    let tags: Vec<String> = v
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .collect();
                    providers = (!tags.is_empty()).then_some(tags);
                }
                "--prefix-chars" => {
                    let v = next_value(args, &mut i, inline, "--prefix-chars")?;
                    prefix_chars = v.parse::<usize>().map_err(|_| {
                        CliError::Usage(format!(
                            "invalid --prefix-chars value '{v}' (expected a non-negative integer)"
                        ))
                    })?;
                }
                "--output-dir" => {
                    let v = next_value(args, &mut i, inline, "--output-dir")?;
                    output_dir = Some(PathBuf::from(v));
                }
                "--dry-run" => {
                    if inline.is_some() {
                        return Err(CliError::Usage("--dry-run takes no value".to_string()));
                    }
                    dry_run = true;
                }
                other if other.starts_with("--") => {
                    return Err(CliError::Usage(format!("unknown flag '{other}'")));
                }
                other => {
                    return Err(CliError::Usage(format!("unexpected argument '{other}'")));
                }
            }
            i += 1;
        }

        // Flags are validated BEFORE anything is read: the model resolution can read
        // the config store (through a running instance), and a usage error must not
        // wait out a read to say so.
        if !cap_usd.is_finite() || cap_usd <= 0.0 {
            return Err(CliError::Usage(
                "--cap-usd must be a positive number".to_string(),
            ));
        }

        let model = match model {
            Some(m) => m,
            None => model_from_env_or_config(budget),
        };
        let output_dir = resolve_output_dir(&model, output_dir)?;

        Ok(Self {
            model,
            api_key,
            cap_usd,
            ladder_secs,
            providers,
            prefix_chars,
            output_dir,
            dry_run,
        })
    }
}

/// `--output-dir` is an exact override; omitted, the default is per model
/// (`~/.mahbot/benchmarks/<model-slug>/`), so parallel runs of different models never
/// contend for the output lock.
fn resolve_output_dir(model: &str, output_dir: Option<PathBuf>) -> Result<PathBuf, CliError> {
    if let Some(dir) = output_dir {
        return Ok(dir);
    }
    let slug = model_slug(model);
    // The slug must be a folder name every platform can create before it is used as one.
    if let Some(problem) = crate::util::folder_name::folder_name_problem(&slug) {
        return Err(CliError::Usage(format!(
            "model '{model}' gives the benchmark folder name '{slug}', which cannot be a folder \
             name on every platform this runs on — {problem}"
        )));
    }
    let root = crate::config::default_config_dir()
        .map_err(|e| CliError::Hard(format!("cannot resolve config dir: {e:#}")))?;
    Ok(root.join("benchmarks").join(slug))
}

/// When `--model` was not given: env `MAHBOT_BENCH_MODEL` > read-only config-store
/// `worker_model` > `DEFAULT_WORKER_MODEL`. Never fails.
fn model_from_env_or_config(budget: &crate::db::read_limit::Budget) -> String {
    if let Ok(m) = std::env::var("MAHBOT_BENCH_MODEL")
        && !m.is_empty()
    {
        return m;
    }
    if let Ok(root) = crate::config::default_config_dir()
        && let Some(m) = read_config_kv(
            &root,
            budget,
            "worker_model",
            &format!(
                "the default worker model ({})",
                crate::config::DEFAULT_WORKER_MODEL
            ),
        )
        && !m.is_empty()
    {
        return m;
    }
    crate::config::DEFAULT_WORKER_MODEL.to_string()
}

/// `--api-key` > `MAHBOT_BENCH_API_KEY` > `OPENROUTER_API_KEY` > read-only
/// config-store `provider_key` > hard error. Returns the key and its source label.
fn resolve_key(
    opts: &BenchOptions,
    budget: &crate::db::read_limit::Budget,
) -> Result<(String, &'static str), CliError> {
    if let Some(k) = &opts.api_key
        && !k.is_empty()
    {
        return Ok((k.clone(), "flag"));
    }
    if let Ok(k) = std::env::var("MAHBOT_BENCH_API_KEY")
        && !k.is_empty()
    {
        return Ok((k, "env"));
    }
    if let Ok(k) = std::env::var("OPENROUTER_API_KEY")
        && !k.is_empty()
    {
        return Ok((k, "env"));
    }
    if let Ok(root) = crate::config::default_config_dir()
        && let Some(k) = read_config_kv(&root, budget, "provider_key", "no usable API key")
        && !k.is_empty()
    {
        return Ok((k, "config"));
    }
    Err(CliError::Hard(
        "no OpenRouter API key — pass --api-key, set MAHBOT_BENCH_API_KEY/OPENROUTER_API_KEY, \
         or configure one in mahbot settings"
            .to_string(),
    ))
}

/// Read one `config_kv` value from the live config store, read-only.
///
/// A store is never opened while an instance holds the storage location:
/// [`Held`](InstanceLockState::Held) routes the lookup through the debug IPC
/// endpoint (the query-only guard `mahbot debug` uses), [`Unknown`](InstanceLockState::Unknown)
/// refuses instead of opening, and only a definitively [`Free`](InstanceLockState::Free)
/// location is opened directly with `ReadOnly|NoLock`.
///
/// Any failure — unreadable store, refused probe, unreachable channel — degrades to
/// `None` rather than failing the run, but never silently: the log is not live this
/// early, so the failure and the `fallback` go to stderr. A not-yet-created config
/// store is `Ok(None)`, not a failure.
fn read_config_kv(
    storage_root: &Path,
    budget: &crate::db::read_limit::Budget,
    key: &str,
    fallback: &str,
) -> Option<String> {
    match read_config_kv_inner(storage_root, budget, key) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(
                "Warning: could not read '{key}' from the mahbot configuration store: {e:#}; \
                 continuing with {fallback}"
            );
            None
        }
    }
}

fn read_config_kv_inner(
    storage_root: &Path,
    budget: &crate::db::read_limit::Budget,
    key: &str,
) -> anyhow::Result<Option<String>> {
    // In the consolidated layout the config store lives in the single domain
    // database; a missing consolidated file means no config store yet.
    let db_path = crate::db::store_db_path(storage_root, "config");
    if !db_path.exists() {
        return Ok(None);
    }
    match crate::util::lock::instance_lock_state_settled(storage_root) {
        InstanceLockState::Held => {
            // The process-ending half of the read limit, armed for the whole exchange
            // — the channel client carries no watchdog itself.
            let read = crate::db::read_limit::Read::over_channel("config", budget);
            let _watchdog = read.arm()?;
            let req = crate::db::ipc::IpcRequest {
                store: "core".to_string(),
                sql: "SELECT value FROM config_kv WHERE key = ?1".to_string(),
                params: vec![crate::db::ipc::WireValue::Text(key.to_string())],
                call: None,
            };
            let resp = crate::db::ipc::ipc_query_sync(storage_root, &req, read)?;
            if let Some(err) = &resp.error {
                bail!("the instance's channel reported a query error: {err}");
            }
            let value = resp.rows.first().and_then(|r| r.first()).map(|v| match v {
                crate::db::ipc::WireValue::Null => String::new(),
                other => other.format(),
            });
            Ok(value.filter(|v| !v.is_empty()))
        }
        InstanceLockState::Free => read_config_kv_file(&db_path, budget, key),
        InstanceLockState::Unknown(e) => {
            bail!(
                "{}",
                crate::util::lock::lock_state_unknown(storage_root, &e)
            )
        }
    }
}

/// Directly from a store file; callers guarantee `db_path` exists, so this does not
/// re-check — a missing file degrades to `Ok(None)` in [`read_config_kv_inner`].
fn read_config_kv_file(
    db_path: &Path,
    budget: &crate::db::read_limit::Budget,
    key: &str,
) -> anyhow::Result<Option<String>> {
    let read = crate::db::read_limit::Read::direct("config", budget);
    let _watchdog = read.arm()?;
    let opts = crate::db::experimental_database_opts();
    let (io, db) = crate::db::debug::open_readonly(db_path, opts)?;
    let conn = crate::db::debug::connect_readonly(&db, db_path)?;
    read_config_value(&conn, &io, key, read)
}

/// Asks the budget as every step comes back, so neither a row nor a "no such key" is
/// reported past the limit; the caller's `Read::arm` keeps the first step off a spent
/// budget. Kept apart from the open so a check can drive it against a store and a
/// budget of its own — this lookup cannot be made to cross a limit by waiting.
fn read_config_value(
    conn: &std::sync::Arc<turso::core::Connection>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    key: &str,
    read: crate::db::read_limit::Read<'_>,
) -> anyhow::Result<Option<String>> {
    let mut stmt = conn
        .query("SELECT value FROM config_kv WHERE key = ?1")
        .map_err(|e| anyhow::anyhow!("config read query failed: {e}"))?
        .ok_or_else(|| anyhow::anyhow!("config read query produced no statement"))?;
    stmt.bind_at(
        std::num::NonZero::new(1).expect("bound parameter index 1 is non-zero"),
        turso::core::Value::Text(turso::core::types::Text::from(key)),
    )?;

    loop {
        let step = stmt
            .step()
            .map_err(|e| anyhow::anyhow!("config read query failed: {e}"))?;
        read.check()?;
        match step {
            turso::core::StepResult::Row => {
                let row = stmt
                    .row()
                    .ok_or_else(|| anyhow::anyhow!("row missing after StepResult::Row"))?;
                let value = row.get_value(0);
                return Ok(match value {
                    turso::core::Value::Text(t) => Some(t.as_str().to_string()),
                    _ => None,
                });
            }
            turso::core::StepResult::Done => return Ok(None),
            turso::core::StepResult::IO
            | turso::core::StepResult::Yield
            | turso::core::StepResult::Sleep { .. } => {
                io.step()
                    .map_err(|e| anyhow::anyhow!("config read I/O step failed: {e}"))?;
            }
            turso::core::StepResult::Interrupt => {
                bail!("{}", crate::db::store::too_heavy_message());
            }
            turso::core::StepResult::Busy => {
                bail!("config store busy; try again later");
            }
        }
    }
}

/// Full `bench-openrouter` CLI entry. Called from `main()` on a current-thread runtime, before the
/// instance flock is acquired. `-h`/`--help` prints usage to stdout and exits 0; usage errors print
/// usage to stderr and exit 2; hard errors exit 1; a successful dry-run exits 0.
pub async fn run_cli() -> i32 {
    let args: Vec<String> = std::env::args().skip(2).collect();

    if args
        .iter()
        .any(|a| a == "-h" || a == "--help" || a.starts_with("--help="))
    {
        print!("{}", usage());
        return 0;
    }

    // The command's read clock, spent by both config lookups — the model resolution
    // inside `parse` and the key resolution in the preamble.
    let budget = crate::db::read_limit::Budget::start();
    let opts = match BenchOptions::parse(&args, &budget) {
        Ok(o) => o,
        Err(e) => return cli_error_exit(e),
    };

    if opts.dry_run {
        dry_run(&opts, &budget).await
    } else {
        full_run(&opts, &budget).await
    }
}

/// Shared by `--help` (stdout) and usage errors (stderr). Built rather than a constant
/// so the read-limit knob and the default ladder are printed from their own definitions and
/// cannot drift from what the run uses.
fn usage() -> String {
    let knob = crate::db::read_limit::ENV;
    let ladder: Vec<String> = run::DEFAULT_LADDER_SECS
        .iter()
        .map(u64::to_string)
        .collect();
    let sleeps: u64 = run::DEFAULT_LADDER_SECS.iter().sum();
    format!(
        "\
mahbot bench-openrouter — OpenRouter provider benchmark

Usage:
  mahbot bench-openrouter [flags]

Two modes:
  --dry-run   Discovery + selection + plan JSON to stdout. ZERO chat calls.
  (default)   Full run: TTL ladder over the selected endpoints, then writes
              report.json / summary.md / providers.json / manifest.json to
              <output-dir>/bench-openrouter/<run-ts>/ with a latest/ mirror.
              Without --output-dir, <output-dir> is per model:
              ~/.mahbot/benchmarks/<model-slug>/ (see --output-dir below).

A full ladder takes well over an hour of wall clock — the default ladder alone
sleeps {sleeps} s — so run it detached, where a caller's own time limit cannot
kill it mid-ladder:
  POSIX:   nohup mahbot bench-openrouter --model <slug> > bench.log 2>&1 &
  Windows: start /b mahbot bench-openrouter --model <slug>
`nohup ... &` survives the terminal closing, not a caller that kills its whole
process group — only a genuinely detached spawn (a double fork; macOS has no
setsid) outlives that.
The run deadline is {} min; a ladder cut short by it is reported as truncated.

Flags:
  --model <slug>         Model id to benchmark. Resolution: --model, env
                         MAHBOT_BENCH_MODEL, config-store worker_model, default.
  --api-key <key>        OpenRouter API key. Resolution: --api-key, env
                         MAHBOT_BENCH_API_KEY, env OPENROUTER_API_KEY,
                         config-store provider_key. Never printed; the manifest
                         stores only '***' for its value.
  --cap-usd <f64>        Total cost cap in USD (default: 2.00). Also sets the
                         per-provider guard (cap x2 / selected count).
  --ladder <csv>         Inactivity-gap ladder in seconds (default: {}).
  --providers <csv>      Provider tag allowlist (e.g. streamlake/fp8,deepseek/auto).
                         An allowlist is exempt from the twenty-endpoint ceiling.
  --prefix-chars <usize> Estimated prompt prefix size in characters (default: 64000).
  --output-dir <dir>     Exact report output directory override. Default:
                         ~/.mahbot/benchmarks/<model-slug>/ — a per-model
                         folder derived from the model id (path-safe, e.g.
                         deepseek_2fdeepseek-v4-flash-0731), so parallel runs
                         of different models never collide on the output lock.
                         Pass --output-dir to give a second run of the same
                         model (e.g. a --providers allowlist re-run) its own
                         directory.
  -h, --help             Print this help and exit.

Config-store reads:
  The --model and --api-key fallbacks above read the config store directly, or
  through a running instance's debug channel. Both are bounded per command by
  {knob} (the same limit `mahbot debug` reads under): a read that fails, or that
  is still running when the limit passes, is reported and the run continues on
  its fallback — a read that never returns ends this command at the limit.

Exit codes:
  0  Success: the artifacts were written and the run was not aborted at run
     level. Each endpoint row is its static price per 1B tokens, its cache-hold
     bucket ('does not cache', a TTL hold like '(5s, 30s]' or '≥1h', 'not
     measured', or a truncation form '≥X (ladder truncated)' / 'not measured
     (ladder truncated)') and whether using it needs a non-default data-sharing
     setting. A run whose rows are marked truncated still exits 0: truncation
     is carried by the artifacts, not by the exit code.
  1  Hard failure (bad key, unaffordable estimate, discovery failure, lock
     held, artifact write failure). A full-run abort (spend cap / deadline /
     auth / quota) still writes the partial report before exiting 1.
  2  Usage error (unknown flag / bad value).

Redaction: the API key is never printed. --api-key / env values are recorded
as '***' in manifest.json; providers.json marks the key payload redacted.

Not implemented (design-only): --from-plan, --max-gap-min, --all-endpoints,
the streaming probe, and the /generation audit.
",
        run::RUN_DEADLINE_MINS,
        ladder.join(","),
    )
}

/// The requested model resolved against the discovery catalog. One lookup serves the plan's
/// `model` block, the run's request parameters and the privacy page, so no two of them can read a
/// different entry.
pub(crate) struct ResolvedModel {
    /// The catalog id the requested model matched, or the requested id when the catalog has none.
    pub id: String,
    pub canonical_slug: Option<String>,
    pub name: Option<String>,
    pub context_length: Option<i64>,
    /// The reasoning effort the run requests: the LAST (lowest) supported effort, or `"low"` for a
    /// model advertising reasoning without a supported-efforts list.
    pub reasoning_effort_used: Option<String>,
    pub supports_tools: bool,
    pub supports_tool_choice: bool,
    pub supports_reasoning_effort: bool,
}

impl ResolvedModel {
    fn resolve(snapshot: &DiscoverySnapshot, requested: &str) -> Self {
        let entry = snapshot.catalog.iter().find(|e| e.id == requested);
        let supported_parameters = entry
            .and_then(|e| e.supported_parameters.as_ref())
            .map_or::<&[String], _>(&[], Vec::as_slice);
        Self {
            id: entry.map_or_else(|| requested.to_string(), |e| e.id.clone()),
            canonical_slug: entry.and_then(|e| e.canonical_slug.clone()),
            name: entry.and_then(|e| e.name.clone()),
            context_length: entry.and_then(|e| e.context_length),
            reasoning_effort_used: entry.and_then(|e| e.reasoning.as_ref()).map(|r| {
                r.supported_efforts
                    .as_ref()
                    .and_then(|efforts| efforts.last().cloned())
                    .unwrap_or_else(|| "low".to_string())
            }),
            supports_tools: supported_parameters.iter().any(|p| p == "tools"),
            supports_tool_choice: supported_parameters.iter().any(|p| p == "tool_choice"),
            supports_reasoning_effort: supported_parameters.iter().any(|p| p == "reasoning_effort"),
        }
    }

    /// The identifier the model page is fetched from: the canonical slug when the catalog names
    /// one, else the resolved id.
    fn page_id(&self) -> &str {
        self.canonical_slug.as_deref().unwrap_or(&self.id)
    }
}

/// Per-endpoint cost estimate + health classification, the estimate flags, the
/// selection decisions, and the plan cost (total estimate + per-provider guard).
pub(crate) struct SelectionBundle {
    inputs: Vec<SelectionInput>,
    flags: Vec<Vec<String>>,
    decisions: Vec<SelectionDecision>,
    total_est: f64,
    per_provider_guard: f64,
}

/// Build the selection bundle: per-endpoint cost estimate + health classification → selection
/// decisions → plan cost.
fn build_selection(opts: &BenchOptions, snapshot: &DiscoverySnapshot) -> SelectionBundle {
    let rounds = rounds_per_provider(&opts.ladder_secs);
    let total_tokens = total_tokens_estimate(opts.prefix_chars, rounds);
    let mut inputs = Vec::with_capacity(snapshot.endpoints.data.endpoints.len());
    let mut flags = Vec::with_capacity(snapshot.endpoints.data.endpoints.len());
    let default_price = Pricing::default();
    for ep in &snapshot.endpoints.data.endpoints {
        let mut f = Vec::new();
        let price = if let Some(p) = &ep.pricing {
            p
        } else {
            f.push("no pricing advertised; estimate assumes zero cost".to_string());
            &default_price
        };
        let est_cost = estimate_cost(price, total_tokens, rounds, &mut f);
        inputs.push(SelectionInput {
            endpoint: ep.clone(),
            est_cost,
        });
        flags.push(f);
    }
    let decisions = select_providers(&inputs, MIN_CONTEXT, opts.providers.as_deref());
    let (total_est, per_provider_guard) = plan_cost(&decisions, &inputs, opts.cap_usd);
    SelectionBundle {
        inputs,
        flags,
        decisions,
        total_est,
        per_provider_guard,
    }
}

/// Everything the dry-run plan and the full-run executor need from the shared preamble: resolved
/// key, discovery snapshot, resolved model, and selection.
struct RunPreamble {
    key: String,
    key_source: &'static str,
    snapshot: DiscoverySnapshot,
    model: ResolvedModel,
    bundle: SelectionBundle,
}

/// Key resolution → discovery → model resolution → selection → affordability preflight.
/// Returns the hard/usage error the callers turn into an exit code.
async fn run_preamble(
    opts: &BenchOptions,
    budget: &crate::db::read_limit::Budget,
) -> Result<RunPreamble, CliError> {
    let (key, key_source) = resolve_key(opts, budget)?;
    let client = DiscoveryClient::new(key.clone());
    let snapshot = discover(&client, &opts.model)
        .await
        .map_err(|e| CliError::Hard(format!("{e:#}")))?;
    let model = ResolvedModel::resolve(&snapshot, &opts.model);
    let bundle = build_selection(opts, &snapshot);
    if let Some(msg) = affordability_preflight(&snapshot, bundle.total_est) {
        return Err(CliError::Hard(msg));
    }
    Ok(RunPreamble {
        key,
        key_source,
        snapshot,
        model,
        bundle,
    })
}

/// Print a CLI error the way run_cli does, and return its exit code.
fn cli_error_exit(e: CliError) -> i32 {
    match e {
        CliError::Usage(msg) => {
            eprintln!("Error: {msg}");
            eprint!("{}", usage());
            2
        }
        CliError::Hard(msg) => {
            eprintln!("Error: {msg}");
            1
        }
    }
}

/// `Some` with a hard-fail message when the estimate exceeds the remaining key limit,
/// `None` otherwise; warns on stderr (non-fatal) above 25% of the remaining limit.
fn affordability_preflight(snapshot: &DiscoverySnapshot, total_est: f64) -> Option<String> {
    let remaining = snapshot.key.limit_remaining?;
    if total_est > remaining {
        return Some(format!(
            "estimated cost ${total_est:.4} exceeds the remaining key limit ${remaining:.4}"
        ));
    }
    if total_est > 0.25 * remaining {
        eprintln!(
            "Warning: estimated cost ${total_est:.4} is more than 25% of the remaining key limit ${remaining:.4}"
        );
    }
    None
}

/// Discovery → selection → plan JSON to stdout; never a chat-completions call, and
/// the resolved API key is never echoed.
async fn dry_run(opts: &BenchOptions, budget: &crate::db::read_limit::Budget) -> i32 {
    let preamble = match run_preamble(opts, budget).await {
        Ok(p) => p,
        Err(e) => return cli_error_exit(e),
    };
    let RunPreamble {
        key: _,
        key_source,
        snapshot,
        model,
        bundle,
    } = preamble;

    let plan = build_plan(&PlanData {
        opts,
        snapshot: &snapshot,
        key_source,
        model: &model,
        bundle: &bundle,
    });
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let _ = writeln!(out, "{plan}");
    0
}

/// The full-run executor: discovery + selection → one task per selected provider (staggered) →
/// TTL-ladder rounds → report artifacts.
///
/// `0` when the artifacts were written and the run was not aborted at run level; `1`
/// on a hard failure or a run-level abort (spend cap / outer deadline / auth /
/// quota) — the partial report is still written first. `2` is not used here.
///
/// The run log gains one `bench [tag] stopped: …` line per endpoint that stops before its ladder
/// ends ([`run::StopLine`]); a panicked task keeps its untagged warning and gains that line.
// One long sequential orchestration; splitting it would obscure the step ordering.
#[expect(clippy::too_many_lines)]
async fn full_run(opts: &BenchOptions, budget: &crate::db::read_limit::Budget) -> i32 {
    use std::time::Duration;

    let preamble = match run_preamble(opts, budget).await {
        Ok(p) => p,
        Err(e) => return cli_error_exit(e),
    };
    let RunPreamble {
        key,
        key_source,
        snapshot,
        model: resolved,
        bundle,
    } = preamble;

    // A run with nothing to measure exits before the lock, the privacy fetch and the output
    // directory: it would spend up to the page timeout on artifacts it can never write.
    let selected: Vec<usize> = bundle
        .decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.selected)
        .map(|(i, _)| i)
        .collect();
    if selected.is_empty() {
        eprintln!(
            "Error: no providers selected for model '{}' — nothing to benchmark (the dry-run plan shows why)",
            opts.model
        );
        return 1;
    }

    let _run_lock = match report::acquire_run_lock(&opts.output_dir) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("Error: {e:#}");
            return 1;
        }
    };

    // The privacy fetch runs once, after discovery and before the run starts, so every artifact
    // written on any exit path already carries a privacy source value. It is fail-soft: a dead or
    // reshaped page yields the explicit unavailable snapshot, never a failed run.
    let endpoint_tags: Vec<String> = snapshot
        .endpoints
        .data
        .endpoints
        .iter()
        .map(|ep| ep.tag.clone())
        .collect();
    let privacy = privacy::resolve(resolved.page_id(), &endpoint_tags).await;

    let run_started = std::time::Instant::now();
    let run_ts = chrono::Utc::now();
    let started_at = run_ts.to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let nonce = format!("{:016x}", rand::random::<u64>());
    let filler = run::generate_filler(opts.prefix_chars);
    let base = run::build_base_prompt(&bench_system_prompt(), &nonce, &filler);

    crate::util::http::install_crypto_provider();
    let client = match reqwest::Client::builder()
        .user_agent(crate::util::http::USER_AGENT)
        .connect_timeout(Duration::from_secs(10))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: failed to build the benchmark HTTP client: {e}");
            return 1;
        }
    };

    let ctx = std::sync::Arc::new(run::RunContext::new(
        run::RunBudget::new(opts.cap_usd, bundle.per_provider_guard),
        run_started + Duration::from_secs(run::RUN_DEADLINE_MINS * 60),
    ));

    let mut tasks = tokio::task::JoinSet::new();
    for (idx, &endpoint_idx) in selected.iter().enumerate() {
        let endpoint = snapshot.endpoints.data.endpoints[endpoint_idx].clone();
        let client = client.clone();
        let key = key.clone();
        let model = opts.model.clone();
        let base = base.clone();
        let reasoning_effort = resolved.reasoning_effort_used.clone();
        let ladder = opts.ladder_secs.clone();
        let ctx = std::sync::Arc::clone(&ctx);
        tasks.spawn(async move {
            // Covers the whole endpoint task — the stagger wait included — so an endpoint whose
            // task dies without a result still says so, at the moment it dies.
            let mut stop_line = run::StopLine::new(endpoint.tag.clone());
            let stagger =
                Duration::from_millis(u64::try_from(200 * idx).unwrap_or(u64::MAX).min(1000));
            tokio::time::sleep(stagger).await;
            run::run_provider(
                &client,
                &key,
                &endpoint,
                &model,
                &base,
                reasoning_effort.as_deref(),
                &ladder,
                &ctx,
                run_started,
                &mut stop_line,
            )
            .await
        });
    }

    let mut provider_runs: Vec<run::ProviderRun> = Vec::new();
    let join = tokio::time::timeout(run::OUTER_TIMEOUT, async {
        while let Some(res) = tasks.join_next().await {
            match res {
                Ok(run) => provider_runs.push(run),
                Err(e) => {
                    eprintln!("Warning: a provider task panicked: {e}");
                }
            }
        }
    })
    .await;
    if join.is_err() {
        ctx.abort(
            run::AbortCause::OuterTimeout,
            format!("outer {}-minute deadline", run::OUTER_TIMEOUT_MINS),
        );
        while let Some(res) = tasks.join_next().await {
            match res {
                Ok(run) => provider_runs.push(run),
                Err(e) => eprintln!("Warning: a provider task panicked: {e}"),
            }
        }
    }

    let abort_reason = ctx.abort_reason();
    let aborted = abort_reason.is_some();

    let finished_at = chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Millis, true);
    let duration_secs = run_started.elapsed().as_secs_f64();
    let exit_code = i32::from(aborted);
    let run_dir = opts
        .output_dir
        .join("bench-openrouter")
        .join(report::run_dir_name(&run_ts));

    let meta = report::RunMeta {
        started_at,
        finished_at,
        duration_secs,
        model: opts.model.clone(),
        key_source: key_source.to_string(),
        cap_usd: opts.cap_usd,
        ladder_secs: opts.ladder_secs.clone(),
        prefix_chars: opts.prefix_chars,
        aborted,
        abort_reason,
        exit_code,
        output_dir: opts.output_dir.clone(),
    };
    let report_json = report::build_report(
        &meta,
        &snapshot.endpoints.data.endpoints,
        &provider_runs,
        &bundle.decisions,
        &privacy,
        &run_dir,
    );
    let summary_md = report::build_summary_md(&meta, &report_json);
    let providers_json = report::providers_snapshot_json(&snapshot, &privacy);
    let manifest = report::build_manifest(
        &std::env::args().collect::<Vec<_>>(),
        opts,
        &meta.key_source,
        &meta.started_at,
        &meta.finished_at,
        meta.duration_secs,
        meta.exit_code,
        meta.aborted,
        meta.abort_reason.as_deref(),
    );
    let paths = report::ArtifactPaths {
        run_dir: run_dir.clone(),
        report: run_dir.join("report.json"),
        summary: run_dir.join("summary.md"),
        providers: run_dir.join("providers.json"),
        manifest: run_dir.join("manifest.json"),
        latest_dir: opts.output_dir.join("bench-openrouter").join("latest"),
    };
    if let Err(e) = report::write_artifacts(
        &paths,
        &report_json,
        &summary_md,
        &providers_json,
        &manifest,
    ) {
        eprintln!("Error: failed to write benchmark artifacts: {e:#}");
        return 1;
    }

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let _ = writeln!(
        out,
        "bench-openrouter: report written to {}",
        run_dir.display()
    );

    if meta.aborted {
        eprintln!(
            "Error: benchmark run aborted: {}",
            meta.abort_reason.as_deref().unwrap_or("unknown reason")
        );
    }
    exit_code
}

/// All inputs the plan builder needs (bundled so `build_plan` is pure and testable without I/O).
pub(crate) struct PlanData<'a> {
    pub opts: &'a BenchOptions,
    pub snapshot: &'a DiscoverySnapshot,
    pub key_source: &'a str,
    pub model: &'a ResolvedModel,
    pub bundle: &'a SelectionBundle,
}

/// 2 warmup rounds (no gap) + one ladder round per entry plus one: the ladder lists
/// inactivity GAPS between rounds, so a gap list of N entries makes [`WARMUP_ROUNDS`] + N + 1
/// requests.
#[must_use]
pub(crate) fn rounds_per_provider(ladder_secs: &[u64]) -> usize {
    WARMUP_ROUNDS + ladder_secs.len() + 1
}

/// Total tokens per provider for the cost estimate: the prefix-size estimate (`prefix_chars /
/// chars-per-token`) across all rounds, plus the fixed prompt-history growth.
#[must_use]
#[expect(clippy::cast_precision_loss)] // usize→f64 exact below 2^53; estimate math
pub(crate) fn total_tokens_estimate(prefix_chars: usize, rounds: usize) -> f64 {
    (prefix_chars as f64 / CHARS_PER_TOKEN) * rounds as f64 + HISTORY_GROWTH_TOKENS
}

/// Canonical dry-run plan JSON; keys are sorted because serde_json's `Map` is a `BTreeMap`.
#[must_use]
pub(crate) fn build_plan(data: &PlanData<'_>) -> serde_json::Value {
    let opts = data.opts;
    let snapshot = data.snapshot;
    let endpoints = &snapshot.endpoints.data.endpoints;
    let decisions = data.bundle.decisions.as_slice();
    let inputs = data.bundle.inputs.as_slice();

    let providers = provider_entries(endpoints, decisions, inputs, &data.bundle.flags);

    let selected_count = decisions.iter().filter(|d| d.selected).count();
    let padding_count = decisions
        .iter()
        .filter(|d| matches!(d.reason, Some(ExclusionReason::Padding)))
        .count();
    let healthy_count = decisions.iter().filter(|d| d.is_healthy()).count();
    // Endpoints the allowlist matches, not allowlist entries: a repeated tag is one endpoint.
    // `BenchOptions::parse` already turned an empty `--providers` into `None`, so an allowlist
    // here always names something.
    let allowlist_matches = opts.providers.as_ref().map(|tags| {
        inputs
            .iter()
            .filter(|i| tags.contains(&i.endpoint.tag))
            .count()
    });
    let target_count = effective_target_count(healthy_count, allowlist_matches);

    let rounds = rounds_per_provider(&opts.ladder_secs);
    let total_delay_secs: u64 = opts.ladder_secs.iter().sum();
    let within_cap = data.bundle.total_est <= opts.cap_usd;

    let model = data.model;

    json!({
        "mode": "dry-run",
        "timestamp": crate::db::now(),
        "model": {
            "requested": opts.model,
            "resolved_id": model.id,
            "canonical_slug": model.canonical_slug,
            "name": model.name,
            "context_length": model.context_length,
            "reasoning_effort_used": model.reasoning_effort_used,
            "supports_tools": model.supports_tools,
            "supports_tool_choice": model.supports_tool_choice,
            "supports_reasoning_effort": model.supports_reasoning_effort,
        },
        "key": {
            "source": data.key_source,
            "valid": true,
            "label": snapshot.key.label,
            "limit": snapshot.key.limit,
            "limit_remaining": snapshot.key.limit_remaining,
            "limit_reset": snapshot.key.limit_reset,
            "is_free_tier": snapshot.key.is_free_tier,
            "redacted": true,
        },
        "discovery": {
            "fetched_at": snapshot.fetched_at,
            "catalog_count": snapshot.catalog.len(),
            "endpoint_count": endpoints.len(),
        },
        "providers": providers,
        "selection": {
            "healthy_count": healthy_count,
            "selected_count": selected_count,
            "padding_count": padding_count,
            "target_count": target_count,
            "min_context": MIN_CONTEXT,
            "allowlist": opts.providers.clone().unwrap_or_default(),
        },
        "schedule": {
            "ladder_secs": opts.ladder_secs,
            "total_delay_secs": total_delay_secs,
            "rounds_per_provider": rounds,
            "warmup_rounds": WARMUP_ROUNDS,
            "concurrent_providers": selected_count,
        },
        "cost": {
            "total_est_usd": data.bundle.total_est,
            "cap_usd": opts.cap_usd,
            "per_provider_guard_usd": data.bundle.per_provider_guard,
            "within_cap": within_cap,
        },
        "request_count": selected_count * rounds,
        "output_dir": opts.output_dir.display().to_string(),
    })
}

/// Selected providers first, sorted by estimated cost ascending; unselected ones keep
/// input order.
fn provider_entries(
    endpoints: &[EndpointInfo],
    decisions: &[SelectionDecision],
    inputs: &[SelectionInput],
    flags: &[Vec<String>],
) -> Vec<serde_json::Value> {
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by(|&a, &b| {
        let (sa, sb) = (decisions[a].selected, decisions[b].selected);
        match (sa, sb) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => inputs[a].est_cost.total_cmp(&inputs[b].est_cost),
            (false, false) => std::cmp::Ordering::Equal,
        }
    });

    order
        .iter()
        .map(|&i| {
            let ep = &endpoints[i];
            let decision = &decisions[i];
            // The ExclusionReason's own text when recorded (e.g. "padding (expected to
            // fail)"), otherwise "selected"/"not selected".
            let selection_reason = decision.reason_text();
            json!({
                "tag": ep.tag,
                "name": ep.name,
                "provider_name": ep.provider_name,
                "quantization": ep.quantization,
                "status": ep.status,
                "supports_implicit_caching": ep.supports_implicit_caching,
                "context_length": ep.context_length,
                "selected": decision.selected,
                "selection_reason": selection_reason,
                "static_price_usd_per_1b": report::static_price_usd_per_1b(ep.pricing.as_ref()),
                "flags": flags[i],
            })
        })
        .collect()
}

/// Loaded from the embedded asset so the "prompts live under src/prompt/" rule holds
/// by construction. Sent by the full-run executor; the dry run never sends it.
#[must_use]
pub(crate) fn bench_system_prompt() -> String {
    crate::prompt::load_prompt("bench_openrouter.md")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The verdict covers a step that yields NOTHING as well as one that yields a
    /// row: with the budget spent, a lookup of an absent key is the limit's failure,
    /// never "no key configured". The budget is spent rather than reached because this
    /// probe cannot be made to cross a limit by waiting, and it is held for this thread
    /// alone ([`crate::db::read_limit::HeldLimit`]).
    #[tokio::test]
    async fn a_spent_budget_fails_the_config_reads_no_row_path() {
        let _held = crate::db::read_limit::HeldLimit::ms(0);
        let (store, dir) = crate::open_test_store!(crate::config_db::ConfigStore, "config");
        // The read-only open below is a second opener of this file, so the fixture's
        // own connection closes first. No key is set, so the lookup ends on the no-row path.
        drop(store);
        let db_path = crate::db::store_db_path(dir.path(), "config");
        let (io, db) =
            crate::db::debug::open_readonly(&db_path, crate::db::experimental_database_opts())
                .expect("open the fixture config store");
        let conn =
            crate::db::debug::connect_readonly(&db, &db_path).expect("connect to the fixture");
        let budget = crate::db::read_limit::Budget::start();
        let read = crate::db::read_limit::Read::direct("config", &budget);
        let err = read_config_value(&conn, &io, "provider_key", read)
            .expect_err("a spent budget must fail the config read, row or no row");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("'config'"),
            "the failure names the target: {msg}"
        );
        assert!(
            msg.contains("0s read limit"),
            "the failure names the limit: {msg}"
        );
    }

    /// With the budget spent it must not even open the store, so a path holding no
    /// store fails with the limit's failure rather than an open error. The budget is
    /// held for this thread alone ([`crate::db::read_limit::HeldLimit`]).
    #[test]
    fn the_direct_config_read_is_bounded_by_the_read_limit() {
        let _held = crate::db::read_limit::HeldLimit::ms(0);
        let dir = tempfile::TempDir::new().expect("temp dir for the config store");
        let budget = crate::db::read_limit::Budget::start();
        let err = read_config_kv_file(&dir.path().join("core.db"), &budget, "worker_model")
            .expect_err("a spent budget must fail the config read");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("'config'"),
            "the failure names the target: {msg}"
        );
        assert!(
            msg.contains("0s read limit"),
            "the failure names the limit: {msg}"
        );
    }

    /// Synthetic: no HTTP, no DBs.
    fn test_snapshot() -> DiscoverySnapshot {
        let models = serde_json::json!({"data": [{
            "id": "acme/model-1",
            "canonical_slug": "acme/model-1",
            "name": "Acme Model 1",
            "context_length": 200_000,
            "reasoning": {"default_effort": "high", "supported_efforts": ["xhigh","high","medium","low"], "mandatory": false},
            "supported_parameters": ["tools", "tool_choice", "reasoning_effort"]
        }]});
        let endpoints = serde_json::json!({"data": {
            "id": "acme/model-1",
            "name": "Acme Model 1",
            "endpoints": [
                {"tag":"acme-a/fp8","name":"Acme A","provider_name":"Acme","status":"0","context_length":200_000,"supports_implicit_caching":true,"quantization":"fp8",
                 "pricing":{"prompt":"0.000002","completion":"0.000008","request":"0","input_cache_read":"0.0000002"}},
                {"tag":"acme-b/fp8","name":"Acme B","provider_name":"Acme","status":"0","context_length":200_000,"supports_implicit_caching":true,"quantization":"fp8",
                 "pricing":{"prompt":"0.000003","completion":"0.000009","request":"0","input_cache_read":"0.0000003"}},
                {"tag":"acme-c/fp8","name":"Acme C","provider_name":"Acme","status":"-10","context_length":200_000,"supports_implicit_caching":false,"quantization":"fp8",
                 "pricing":{"prompt":"0.000004","completion":"0.000010","request":"0","input_cache_read":"0.0000004"}}
            ]
        }});
        let key = serde_json::json!({"data": {
            "limit": 100.0, "limit_remaining": 74.5, "limit_reset": "monthly",
            "usage": 25.5, "is_free_tier": false, "label": "sk-or-bench"
        }});
        DiscoverySnapshot {
            fetched_at: "2026-08-20T00:00:00.000Z".to_string(),
            catalog: serde_json::from_value(models["data"].clone()).expect("catalog fixture"),
            endpoints: serde_json::from_value(endpoints.clone()).expect("endpoints fixture"),
            key: serde_json::from_value(key["data"].clone()).expect("key fixture"),
            raw_models_json: models,
            raw_endpoints_json: endpoints,
            raw_key_json: key,
        }
    }

    fn test_options() -> BenchOptions {
        BenchOptions {
            model: "acme/model-1".to_string(),
            api_key: Some("sk-or-secret-key".to_string()),
            cap_usd: 2.0,
            // The production default ladder, so the request count comes from
            // `rounds_per_provider` rather than a fixture.
            ladder_secs: run::DEFAULT_LADDER_SECS.to_vec(),
            providers: None,
            prefix_chars: 64_000,
            output_dir: PathBuf::from("/tmp/benchmarks"),
            dry_run: true,
        }
    }

    /// Build the plan the way `dry_run` does, so a test never assembles `PlanData` by hand. Uses
    /// the real shared [`build_selection`], so the test exercises the production path.
    fn plan_for(opts: &BenchOptions, snapshot: &DiscoverySnapshot) -> serde_json::Value {
        let bundle = build_selection(opts, snapshot);
        let model = ResolvedModel::resolve(snapshot, &opts.model);
        build_plan(&PlanData {
            opts,
            snapshot,
            key_source: "env",
            model: &model,
            bundle: &bundle,
        })
    }

    #[test]
    fn dry_run_plan_shape() {
        let opts = test_options();
        let snapshot = test_snapshot();
        let rounds = rounds_per_provider(&opts.ladder_secs);
        let plan = plan_for(&opts, &snapshot);

        assert_eq!(plan["mode"], "dry-run");
        // Exactly the specified top-level keys.
        let expected_keys = [
            "mode",
            "timestamp",
            "model",
            "key",
            "discovery",
            "providers",
            "selection",
            "schedule",
            "cost",
            "request_count",
            "output_dir",
        ];
        let object = plan.as_object().expect("plan is an object");
        assert_eq!(
            object.len(),
            expected_keys.len(),
            "unexpected top-level keys"
        );
        for k in expected_keys {
            assert!(object.contains_key(k), "missing top-level key {k}");
        }

        // request_count == selected × rounds (2 warmup + 9 ladder rounds for
        // the default eight-gap ladder).
        let selected_count = plan["selection"]["selected_count"]
            .as_u64()
            .expect("the plan carries selection.selected_count");
        assert_eq!(plan["request_count"], selected_count * rounds as u64);

        // providers array mirrors every endpoint once.
        let providers = plan["providers"].as_array().expect("providers array");
        assert_eq!(providers.len(), 3);
        // One endpoint is unhealthy → padded in, so all 3 are selected.
        assert_eq!(plan["selection"]["selected_count"], 3);
        assert_eq!(plan["selection"]["padding_count"], 1);
        // Selected providers come first, sorted by static price ascending (the
        // fixture has request=0 for all endpoints, so static-price order ==
        // est-cost order).
        let prices: Vec<f64> = providers
            .iter()
            .take_while(|p| p["selected"] == true)
            .map(|p| {
                p["static_price_usd_per_1b"]
                    .as_f64()
                    .expect("selected providers carry a static price")
            })
            .collect();
        assert!(!prices.is_empty(), "selected providers must be priced");
        let mut sorted = prices.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(
            prices, sorted,
            "selected providers must be static-price-ascending"
        );
        assert!(
            providers[0].get("est_cost_usd").is_none(),
            "est_cost_usd must be absent from the plan"
        );

        assert_eq!(plan["key"]["redacted"], true);
        assert!(!plan.to_string().contains("sk-or-secret-key"));
    }

    #[test]
    fn cli_parse_errors() {
        let budget = crate::db::read_limit::Budget::start();
        assert!(matches!(
            BenchOptions::parse(&["--bogus".to_string()], &budget),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            BenchOptions::parse(&["--model".to_string()], &budget),
            Err(CliError::Usage(_))
        ));
        assert!(matches!(
            BenchOptions::parse(&["--cap-usd".to_string(), "abc".to_string()], &budget),
            Err(CliError::Usage(_))
        ));
        for v in ["0", "-1", "nan", "inf"] {
            assert!(
                matches!(
                    BenchOptions::parse(&["--cap-usd".to_string(), v.to_string()], &budget),
                    Err(CliError::Usage(_))
                ),
                "--cap-usd {v} must be rejected"
            );
        }
        assert!(matches!(
            BenchOptions::parse(&["--ladder".to_string(), "0,x".to_string()], &budget),
            Err(CliError::Usage(_))
        ));

        // Usage, so no run derives a folder the platform cannot create.
        for model in [".", "..", "NUL", "acme/."] {
            assert!(
                matches!(
                    BenchOptions::parse(&["--model".to_string(), model.to_string()], &budget),
                    Err(CliError::Usage(_))
                ),
                "--model {model} must be rejected: its benchmark folder name is unusable"
            );
        }
    }

    /// A snapshot with `n` identical healthy endpoints: equal prices, so no cost outlier and the
    /// count rule alone decides the selection.
    fn snapshot_with(n: usize) -> DiscoverySnapshot {
        let endpoints: Vec<serde_json::Value> = (0..n)
            .map(|i| {
                serde_json::json!({
                    "tag": format!("acme-{i}/fp8"),
                    "name": format!("Acme {i}"),
                    "provider_name": format!("Acme {i}"),
                    "status": "0",
                    "context_length": 200_000,
                    "pricing": {
                        "prompt": "0.000002",
                        "completion": "0.000008",
                        "request": "0",
                        "input_cache_read": "0.0000002",
                    },
                })
            })
            .collect();
        let mut snapshot = test_snapshot();
        snapshot.endpoints = serde_json::from_value(serde_json::json!({"data": {
            "endpoints": endpoints,
        }}))
        .expect("endpoints fixture");
        snapshot
    }

    /// The plan's selection follows the same capped rule as the run, and its per-endpoint entry
    /// uses the report's price name and per-1B scale — a plan cannot advertise a target the run
    /// would not use, and it carries no privacy field (it performs no privacy fetch).
    #[test]
    fn plan_selection_is_capped_and_priced_per_billion() {
        let opts = test_options();
        let snapshot = snapshot_with(48);
        let rounds = rounds_per_provider(&opts.ladder_secs);
        assert_eq!(rounds, 11, "2 warmup + 9 ladder rounds");
        let plan = plan_for(&opts, &snapshot);

        assert_eq!(plan["selection"]["healthy_count"], 48);
        assert_eq!(plan["selection"]["target_count"], 20);
        assert_eq!(plan["selection"]["selected_count"], 20);
        assert_eq!(plan["schedule"]["rounds_per_provider"], 11);
        assert_eq!(plan["request_count"], 20 * rounds);

        let entry = &plan["providers"][0];
        assert_eq!(entry["selected"], true);
        assert_eq!(entry["static_price_usd_per_1b"], 296.0);
        assert!(entry.get("static_price_usd_per_m").is_none());

        // No privacy fetch, so no privacy field anywhere in the plan.
        for key in ["privacy", "privacy_source"] {
            assert!(plan.get(key).is_none(), "the plan carries no {key}");
        }
        for entry in plan["providers"].as_array().expect("providers array") {
            assert!(entry.get("privacy_opt_in_required").is_none());
        }
    }

    /// The plan's allowlist branch: an explicit allowlist keeps the 80% rule without the ceiling,
    /// so the plan states the count the run will use. An empty `--providers` is no allowlist
    /// (parse normalizes it), so the ceiling stays on.
    #[test]
    fn plan_allowlist_keeps_the_count_rule_without_the_ceiling() {
        let snapshot = snapshot_with(30);
        let allowlist: Vec<String> = (0..30).map(|i| format!("acme-{i}/fp8")).collect();
        let mut opts = test_options();
        opts.providers = Some(allowlist.clone());
        let plan = plan_for(&opts, &snapshot);
        assert_eq!(plan["selection"]["allowlist"], json!(allowlist));
        assert_eq!(plan["selection"]["healthy_count"], 30);
        assert_eq!(plan["selection"]["target_count"], 24);
        assert_eq!(plan["selection"]["selected_count"], 24);

        // The same pool with no allowlist is capped.
        opts.providers = None;
        let plan = plan_for(&opts, &snapshot);
        assert_eq!(plan["selection"]["target_count"], 20);
        assert_eq!(plan["selection"]["selected_count"], 20);
    }

    /// An empty `--providers` names no tag, so it is no allowlist — otherwise it would silently
    /// exempt the run from the twenty-endpoint ceiling.
    #[test]
    fn an_empty_provider_list_is_no_allowlist() {
        let budget = crate::db::read_limit::Budget::start();
        let parse = |providers: &str| {
            BenchOptions::parse(
                &[
                    "--model".to_string(),
                    "acme/model-1".to_string(),
                    "--providers".to_string(),
                    providers.to_string(),
                ],
                &budget,
            )
            .expect("a valid parse")
        };
        assert!(parse(" , ").providers.is_none());
        assert_eq!(
            parse("a,,b").providers.as_deref(),
            Some(&["a".to_string(), "b".to_string()][..])
        );
    }

    /// The help prints the ladder default and the run deadline from the constants that define
    /// them, and names a concrete detached invocation for both platforms — a run this long only
    /// survives a caller's own time limit when it is started that way.
    #[test]
    fn usage_prints_the_run_shape_and_a_detached_invocation() {
        let text = usage();
        let ladder: Vec<String> = run::DEFAULT_LADDER_SECS
            .iter()
            .map(u64::to_string)
            .collect();
        assert!(
            text.contains(&ladder.join(",")),
            "the ladder default comes from the constant: {text}"
        );
        assert!(
            text.contains(&format!("{} min", run::RUN_DEADLINE_MINS)),
            "the deadline comes from its own constant: {text}"
        );
        assert!(text.contains("nohup mahbot bench-openrouter"), "{text}");
        assert!(text.contains("start /b mahbot bench-openrouter"), "{text}");
    }
}
