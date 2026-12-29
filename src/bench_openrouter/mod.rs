//! `mahbot bench-openrouter` — standalone OpenRouter provider benchmark CLI.
//!
//! Dispatched from `main()` BEFORE the instance flock is acquired (like `debug`), so it runs while
//! an instance holds the storage location. It never opens a live store: held, it resolves the
//! worker model and provider key through that instance's debug channel; only a free location is
//! opened directly (`ReadOnly|NoLock`), and a probe that cannot tell refuses.
//!
//! `--dry-run` runs the full discovery and cost-based selection, then emits the canonical plan JSON
//! with ZERO chat-completions calls and no privacy or ZDR fetch. The default mode first probes each
//! candidate endpoint's image-input support (unless the model itself does not accept images),
//! filters out endpoints that reject images, then runs the TTL-ladder executor — one task per
//! selected provider — and writes the report artifacts under
//! `<output-dir>/bench-openrouter/<run-ts>/` plus a `latest/` mirror. The report lists, per
//! discovered endpoint, its static price per 1B tokens, the cache-hold result, its image-support
//! probe result, whether it was selected for measurement, whether using it needs a non-default
//! data-sharing setting and whether it is ZDR-compatible. A full ladder sleeps over an hour and a half, so start it detached;
//! [`run::RUN_DEADLINE_MINS`] bounds it and [`run::OUTER_TIMEOUT`] the process.
//!
//! Without `--output-dir` the default is `~/.mahbot/benchmarks/<model-slug>/`, so parallel runs of
//! different models never contend for the output lock. Exit codes: `0` success; `1` hard error (a
//! full-run abort still writes the partial report); `2` usage. The harness prompt is
//! `src/prompt/bench_openrouter.md`.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::bail;
use serde_json::json;

use crate::util::lock::InstanceLockState;

mod classify;
mod discovery;
mod image_probe;
mod privacy;
pub(crate) mod report;
pub(crate) mod run;
mod select;
mod zdr;

use crate::bench_openrouter::discovery::{
    DiscoveryClient, DiscoverySnapshot, EndpointInfo, ModelCatalogEntry, Pricing, discover,
};
use crate::bench_openrouter::image_probe::{
    IMAGE_PROBE_BUDGET_USD, ImageProbeOutcome, ImageSupport, probe_candidates,
};
use crate::bench_openrouter::select::{
    ExclusionReason, SelectionDecision, SelectionInput, UsageMix, effective_target_count,
    estimate_cost, plan_cost, select_providers,
};

const MIN_CONTEXT: i64 = 128_000;

const WARMUP_ROUNDS: usize = 2;

const CHARS_PER_TOKEN: f64 = 4.0;

/// Fixed prompt-history growth added to the prefix estimate: the conversation grows across rounds.
const HISTORY_GROWTH_TOKENS: f64 = 3360.0;

/// A CLI failure: `Usage` → exit 2 (with usage on stderr), `Hard` → exit 1.
#[derive(Debug)]
pub(crate) enum CliError {
    Usage(String),
    Hard(String),
}

/// `model` is resolved at parse time (flag > env > read-only config `worker_model` > default); the
/// API key later, so its error path reports cleanly.
pub(crate) struct BenchOptions {
    pub model: String,
    pub api_key: Option<String>,
    pub cap_usd: f64,
    pub ladder_secs: Vec<u64>,
    pub providers: Option<Vec<String>>,
    pub prefix_chars: usize,
    pub usage_mix: UsageMix,
    pub output_dir: PathBuf,
    pub dry_run: bool,
}

const fn hex_digit(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        _ => (b'a' + n - 10) as char,
    }
}

/// A deterministic, path-safe folder name for the default output directory. Bytes in
/// `[A-Za-z0-9.-]` are kept, every other becomes `_` plus two lowercase hex digits — injective,
/// since `_` is never kept (`a_b` is `a_5fb`, never `a_b`).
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
    /// Manual parsing like the debug subcommand: `--flag value` and `--flag=value`. The model
    /// lookup is the first store read and runs under `budget`, the command's one read clock.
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
        let mut usage_mix = UsageMix::default();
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
                    // An empty list names no tag, so it is no allowlist: `--providers ""` must not
                    // exempt the run from the twenty-endpoint ceiling.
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
                "--usage-mix" => {
                    let v = next_value(args, &mut i, inline, "--usage-mix")?;
                    usage_mix = UsageMix::parse(&v).map_err(CliError::Usage)?;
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

        // Flags are validated BEFORE anything is read: a usage error must not wait out a store read
        // to say so.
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
            usage_mix,
            output_dir,
            dry_run,
        })
    }
}

/// `--output-dir` is an exact override; omitted, the default is per model, so parallel runs never
/// contend for the output lock.
fn resolve_output_dir(model: &str, output_dir: Option<PathBuf>) -> Result<PathBuf, CliError> {
    if let Some(dir) = output_dir {
        return Ok(dir);
    }
    let slug = model_slug(model);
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

/// When `--model` was not given: env > read-only `worker_model` > default. Never fails.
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

/// `--api-key` > `MAHBOT_BENCH_API_KEY` > `OPENROUTER_API_KEY` > read-only `provider_key` > hard
/// error; returns the key and its source.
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
/// A store is never opened while an instance holds the location: `Held` routes the lookup through
/// the debug IPC guard, `Unknown` refuses, and only a `Free` location is opened with
/// `ReadOnly|NoLock`. Any failure degrades to `None` rather than failing the run, but never
/// silently: the log is not live this early, so the failure and `fallback` go to stderr. A missing
/// store is `Ok(None)`.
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
    let db_path = crate::db::store_db_path(storage_root, "config");
    if !db_path.exists() {
        return Ok(None);
    }
    match crate::util::lock::instance_lock_state_settled(storage_root) {
        InstanceLockState::Held => {
            let read = crate::db::read_limit::Read::over_channel("config", budget);
            let _watchdog = read.arm()?;
            let req = crate::db::ipc::IpcRequest {
                store: "core".to_string(),
                sql: "SELECT value FROM config_kv WHERE key = ?1".to_string(),
                params: vec![crate::db::ipc::WireValue::Text(key.to_string())],
                call: None,
                takeover: false,
                surface: None,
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

/// Asks the budget as every step comes back, so neither a row nor a "no such key" is reported past
/// the limit; the caller's `Read::arm` keeps the first step off a spent budget. Kept apart from the
/// open so a check can drive it on its own store — this lookup cannot be made to cross a limit by
/// waiting.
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

/// Full CLI entry, called from `main()` before the flock is acquired: `-h` prints usage to stdout
/// and exits 0, usage errors print it to stderr and exit 2, hard errors exit 1.
pub async fn run_cli() -> i32 {
    let args: Vec<String> = std::env::args().skip(2).collect();

    if args
        .iter()
        .any(|a| a == "-h" || a == "--help" || a.starts_with("--help="))
    {
        print!("{}", usage());
        return 0;
    }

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

/// Shared by `--help` and usage errors. Built rather than a constant so the read-limit knob and the
/// ladder print from their own definitions.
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
  (default)   Full run: probe each candidate endpoint's image-input support,
              exclude endpoints that reject images, then the TTL ladder over
              the selected endpoints, then writes report.json / summary.md /
              providers.json / manifest.json to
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
  --usage-mix <c>,<i>,<o> Usage mix as percentages cached,input,output summing
                         to 100 (default: 98.19,1.34,0.47 — measured from
                         OpenRouter's Activity tab over the last month). Sets
                         the blended static prices and the report's usage_mix.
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
     (ladder truncated)'), its image-support probe result (endpoints that
     reject image input are excluded from selection), whether using it needs
     a non-default data-sharing setting and whether it is ZDR-compatible (with
     safety retention noted). A run whose rows are marked truncated
     still exits 0: truncation is carried by the artifacts, not by the exit code.
  1  Hard failure (bad key, unaffordable estimate, discovery failure, lock
     held, artifact write failure). A full-run abort (spend cap / deadline /
     auth / quota) still writes the partial report before exiting 1.
  2  Usage error (unknown flag / bad value).

Redaction: the API key is never printed. --api-key / env values are recorded
as '***' in manifest.json; providers.json keeps the raw /key metadata envelope
verbatim (a usage/limit record, not the secret).

Not implemented (design-only): --from-plan, --max-gap-min, --all-endpoints,
the streaming probe, and the /generation audit.
",
        run::RUN_DEADLINE_MINS,
        ladder.join(","),
    )
}

/// The requested model resolved against the discovery catalog: one lookup serves the plan, the run
/// and the privacy page.
#[expect(clippy::struct_excessive_bools)] // independent catalog capability flags, not a state
pub(crate) struct ResolvedModel {
    pub id: String,
    pub canonical_slug: Option<String>,
    pub name: Option<String>,
    pub context_length: Option<i64>,
    /// The effort the run requests: the LAST supported one, or `"low"` for a model advertising
    /// reasoning without a list.
    pub reasoning_effort_used: Option<String>,
    pub supports_tools: bool,
    pub supports_tool_choice: bool,
    pub supports_reasoning_effort: bool,
    /// Whether the catalog declares image input support; false skips the image probe and its
    /// filtering entirely.
    pub accepts_image_input: bool,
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
            accepts_image_input: entry.is_some_and(ModelCatalogEntry::accepts_image_input),
        }
    }

    fn page_id(&self) -> &str {
        self.canonical_slug.as_deref().unwrap_or(&self.id)
    }
}

/// Per-endpoint estimate and health, the flags, the selection decisions and the plan cost.
pub(crate) struct SelectionBundle {
    inputs: Vec<SelectionInput>,
    flags: Vec<Vec<String>>,
    decisions: Vec<SelectionDecision>,
    total_est: f64,
    per_provider_guard: f64,
}

fn build_selection(
    opts: &BenchOptions,
    snapshot: &DiscoverySnapshot,
    image_support: &[ImageSupport],
) -> SelectionBundle {
    let rounds = rounds_per_provider(&opts.ladder_secs);
    let total_tokens = total_tokens_estimate(opts.prefix_chars, rounds);
    let mut inputs = Vec::with_capacity(snapshot.endpoints.data.endpoints.len());
    let mut flags = Vec::with_capacity(snapshot.endpoints.data.endpoints.len());
    let default_price = Pricing::default();
    for (idx, ep) in snapshot.endpoints.data.endpoints.iter().enumerate() {
        let mut f = Vec::new();
        let price = if let Some(p) = &ep.pricing {
            p
        } else {
            f.push("no pricing advertised; estimate assumes zero cost".to_string());
            &default_price
        };
        let est_cost = estimate_cost(price, total_tokens, rounds, opts.usage_mix, &mut f);
        inputs.push(SelectionInput {
            endpoint: ep.clone(),
            est_cost,
            image_support: image_support
                .get(idx)
                .cloned()
                .unwrap_or(ImageSupport::NotProbed),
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

struct DiscoveryPreamble {
    key: String,
    key_source: &'static str,
    snapshot: DiscoverySnapshot,
    model: ResolvedModel,
    client: DiscoveryClient,
}

async fn discover_preamble(
    opts: &BenchOptions,
    budget: &crate::db::read_limit::Budget,
) -> Result<DiscoveryPreamble, CliError> {
    let (key, key_source) = resolve_key(opts, budget)?;
    let client = DiscoveryClient::new(key.clone());
    let snapshot = discover(&client, &opts.model)
        .await
        .map_err(|e| CliError::Hard(format!("{e:#}")))?;
    let model = ResolvedModel::resolve(&snapshot, &opts.model);
    Ok(DiscoveryPreamble {
        key,
        key_source,
        snapshot,
        model,
        client,
    })
}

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

/// `Some` with a hard-fail message when the estimate exceeds the key limit; warns above 25% of what
/// remains.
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

async fn dry_run(opts: &BenchOptions, budget: &crate::db::read_limit::Budget) -> i32 {
    let preamble = match discover_preamble(opts, budget).await {
        Ok(p) => p,
        Err(e) => return cli_error_exit(e),
    };
    let DiscoveryPreamble {
        key: _,
        key_source,
        snapshot,
        model,
        client: _,
    } = preamble;
    let bundle = build_selection(opts, &snapshot, &[]);
    if let Some(msg) = affordability_preflight(&snapshot, bundle.total_est) {
        return cli_error_exit(CliError::Hard(msg));
    }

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

/// The full-run executor: discovery → image probe → selection → one task per selected provider →
/// TTL-ladder rounds → artifacts. `0` when they were written and the run was not aborted at run
/// level; `1` on a hard failure or a run-level abort (spend cap / deadline / auth / quota), the
/// partial report still written first; `2` is not used here.
///
/// The run log gains one `bench [tag] stopped: …` line per endpoint that stops before its ladder
/// ends ([`run::StopLine`]).
// One long sequential orchestration; splitting it would obscure the step ordering.
#[expect(clippy::too_many_lines)]
async fn full_run(opts: &BenchOptions, budget: &crate::db::read_limit::Budget) -> i32 {
    use std::time::Duration;

    let preamble = match discover_preamble(opts, budget).await {
        Ok(p) => p,
        Err(e) => return cli_error_exit(e),
    };
    let DiscoveryPreamble {
        key,
        key_source,
        snapshot,
        model: resolved,
        client: discovery_client,
    } = preamble;

    // Preliminary selection gates "nothing to benchmark" before any spend. Affordability is
    // checked after image filtering, which can only shrink (or change) the selection.
    let preliminary = build_selection(opts, &snapshot, &[]);
    if !preliminary.decisions.iter().any(|d| d.selected) {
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

    // The privacy and ZDR fetches run once, after discovery and before the run, so every artifact
    // on any exit path carries their sources. Both are fail-soft: a dead source yields the
    // unavailable snapshot.
    let endpoint_tags: Vec<String> = snapshot
        .endpoints
        .data
        .endpoints
        .iter()
        .map(|ep| ep.tag.clone())
        .collect();
    let privacy = privacy::resolve(resolved.page_id(), &endpoint_tags).await;
    let zdr = zdr::resolve(&discovery_client).await;
    // The ZDR list is keyed by the permaslug the endpoints listing reports, not the requested id.
    let zdr_model_id = snapshot
        .endpoints
        .data
        .id
        .as_deref()
        .filter(|id| !id.is_empty())
        .unwrap_or_else(|| resolved.page_id());

    let run_started = std::time::Instant::now();
    let run_ts = chrono::Utc::now();
    let started_at = run_ts.to_rfc3339_opts(chrono::SecondsFormat::Millis, true);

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

    let image_probe = if resolved.accepts_image_input {
        let mut candidates =
            select::candidate_indices(&preliminary.inputs, opts.providers.as_deref());
        // Healthy, cheaper candidates are probed first so a budget stop cannot leave a usable
        // endpoint unprobed while the budget went to a statically excluded one.
        candidates.sort_by(|&a, &b| {
            let ha = preliminary.decisions[a].reason.is_none();
            let hb = preliminary.decisions[b].reason.is_none();
            hb.cmp(&ha).then_with(|| {
                preliminary.inputs[a]
                    .est_cost
                    .total_cmp(&preliminary.inputs[b].est_cost)
            })
        });
        // Its own budget, separate from the ladder's and never larger than the run cap.
        probe_candidates(
            &client,
            &key,
            &snapshot.endpoints.data.endpoints,
            &candidates,
            &opts.model,
            IMAGE_PROBE_BUDGET_USD.min(opts.cap_usd),
        )
        .await
    } else {
        ImageProbeOutcome::not_applied(snapshot.endpoints.data.endpoints.len())
    };

    let bundle = build_selection(opts, &snapshot, &image_probe.results);
    let selected: Vec<usize> = bundle
        .decisions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.selected)
        .map(|(i, _)| i)
        .collect();

    let (provider_runs, aborted, abort_reason) = if let Some(msg) =
        affordability_preflight(&snapshot, bundle.total_est)
    {
        (Vec::new(), true, Some(msg))
    } else if selected.is_empty() {
        eprintln!(
            "Error: no providers selected for model '{}' after image filtering — nothing to benchmark",
            opts.model
        );
        (
            Vec::new(),
            true,
            Some("no providers selected after image filtering".to_string()),
        )
    } else {
        let nonce = format!("{:016x}", rand::random::<u64>());
        let filler = run::generate_filler(opts.prefix_chars);
        let base = run::build_base_prompt(&bench_system_prompt(), &nonce, &filler);
        // The ladder's deadline starts after the probe, so the probe phase cannot eat into it.
        let ladder_started = std::time::Instant::now();
        let ctx = std::sync::Arc::new(run::RunContext::new(
            run::RunBudget::new(opts.cap_usd, bundle.per_provider_guard),
            ladder_started + Duration::from_secs(run::RUN_DEADLINE_MINS * 60),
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
                // Covers the whole endpoint task, stagger wait included, so a task that dies
                // without a result still says so.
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
                    ladder_started,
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
        (provider_runs, aborted, abort_reason)
    };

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
        usage_mix: opts.usage_mix,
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
        &image_probe,
        &privacy,
        &zdr,
        zdr_model_id,
        &run_dir,
    );
    let summary_md = report::build_summary_md(&meta, &report_json);
    let providers_json = report::providers_snapshot_json(&snapshot, &privacy, &zdr);
    let manifest = report::build_manifest(&std::env::args().collect::<Vec<_>>(), opts, &meta);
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

/// All inputs `build_plan` needs, bundled so it stays pure and testable without I/O.
pub(crate) struct PlanData<'a> {
    pub opts: &'a BenchOptions,
    pub snapshot: &'a DiscoverySnapshot,
    pub key_source: &'a str,
    pub model: &'a ResolvedModel,
    pub bundle: &'a SelectionBundle,
}

/// 2 warmup rounds plus one per ladder entry plus one: the ladder lists GAPS, so N gaps make N + 1
/// requests.
#[must_use]
pub(crate) fn rounds_per_provider(ladder_secs: &[u64]) -> usize {
    WARMUP_ROUNDS + ladder_secs.len() + 1
}

/// Total tokens per provider: the prefix estimate across all rounds, plus the fixed prompt-history
/// growth.
#[must_use]
#[expect(clippy::cast_precision_loss)] // usize→f64 exact below 2^53; estimate math
pub(crate) fn total_tokens_estimate(prefix_chars: usize, rounds: usize) -> f64 {
    (prefix_chars as f64 / CHARS_PER_TOKEN) * rounds as f64 + HISTORY_GROWTH_TOKENS
}

/// Canonical dry-run plan JSON; `preserve_order` makes serde_json's `Map` insertion-ordered, and
/// the `json!` literals below fix the key order deterministically.
#[must_use]
pub(crate) fn build_plan(data: &PlanData<'_>) -> serde_json::Value {
    let opts = data.opts;
    let snapshot = data.snapshot;
    let endpoints = &snapshot.endpoints.data.endpoints;
    let decisions = data.bundle.decisions.as_slice();
    let inputs = data.bundle.inputs.as_slice();

    let providers = provider_entries(
        endpoints,
        decisions,
        inputs,
        &data.bundle.flags,
        opts.usage_mix,
    );

    let selected_count = decisions.iter().filter(|d| d.selected).count();
    let padding_count = decisions
        .iter()
        .filter(|d| matches!(d.reason, Some(ExclusionReason::Padding)))
        .count();
    let healthy_count = decisions.iter().filter(|d| d.is_healthy()).count();
    // Endpoints the allowlist matches, not entries: a repeated tag is one endpoint. An empty
    // `--providers` was already turned into `None`.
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
            "accepts_image_input": model.accepts_image_input,
        },
        "key": {
            "source": data.key_source,
            "valid": true,
            "label": snapshot.key.label,
            "limit": snapshot.key.limit,
            "limit_remaining": snapshot.key.limit_remaining,
            "limit_reset": snapshot.key.limit_reset,
            "is_free_tier": snapshot.key.is_free_tier,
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

/// Selected first by estimated cost ascending; unselected keep input order (stable sort).
fn provider_entries(
    endpoints: &[EndpointInfo],
    decisions: &[SelectionDecision],
    inputs: &[SelectionInput],
    flags: &[Vec<String>],
    usage_mix: UsageMix,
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
                "image_support": inputs[i].image_support.label(),
                "static_price_usd_per_1b": report::static_price_usd_per_1b(
                    ep.pricing.as_ref(),
                    usage_mix,
                ),
                "flags": flags[i],
            })
        })
        .collect()
}

/// Loaded from the embedded asset, so the "prompts live under src/prompt/" rule holds. Sent only by
/// the full run.
#[must_use]
pub(crate) fn bench_system_prompt() -> String {
    crate::prompt::load_prompt("bench_openrouter.md")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The verdict covers a step that yields NOTHING as well as one that yields a row: with the
    /// budget spent, a lookup of an absent key is the limit's failure, never "no key configured".
    /// The budget is spent rather than reached (this probe cannot cross a limit by waiting) and
    /// held for this thread alone ([`crate::db::read_limit::HeldLimit`]).
    #[tokio::test]
    async fn a_spent_budget_fails_the_config_reads_no_row_path() {
        let _held = crate::db::read_limit::HeldLimit::ms(0);
        let (store, dir) = crate::open_test_store!(crate::config_db::ConfigStore, "config");
        // The read-only open below is a second opener, so the fixture's connection closes first. No
        // key is set, so the lookup ends on the no-row path.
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
            // The production default ladder, so the count comes from `rounds_per_provider`.
            ladder_secs: run::DEFAULT_LADDER_SECS.to_vec(),
            providers: None,
            prefix_chars: 64_000,
            usage_mix: UsageMix::default(),
            output_dir: PathBuf::from("/tmp/benchmarks"),
            dry_run: true,
        }
    }

    /// Build the plan the way `dry_run` does, through the real [`build_selection`].
    fn plan_for(opts: &BenchOptions, snapshot: &DiscoverySnapshot) -> serde_json::Value {
        let bundle = build_selection(opts, snapshot, &[]);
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
        for v in ["50,50", "-1,51,50", "50,50,1", "0.9819,0.0134,0.0047"] {
            assert!(
                matches!(
                    BenchOptions::parse(&["--usage-mix".to_string(), v.to_string()], &budget),
                    Err(CliError::Usage(_))
                ),
                "--usage-mix {v} must be rejected"
            );
        }
        let opts = BenchOptions::parse(
            &[
                "--model".to_string(),
                "acme/model-1".to_string(),
                "--usage-mix=25,25,50".to_string(),
            ],
            &budget,
        )
        .expect("a valid --usage-mix parses");
        assert_eq!(
            opts.usage_mix,
            UsageMix {
                cached: 0.25,
                input: 0.25,
                output: 0.5
            }
        );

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

    /// `n` identical healthy endpoints: equal prices, so the count rule alone decides.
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

    /// The plan follows the same capped rule as the run and uses the report's price name and per-1B
    /// scale, so it cannot advertise a target the run would not use; it carries no privacy or ZDR
    /// field.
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
        assert_eq!(entry["static_price_usd_per_1b"], 260.78);
        assert!(entry.get("static_price_usd_per_m").is_none());

        for key in ["privacy", "privacy_source", "zdr", "zdr_source"] {
            assert!(plan.get(key).is_none(), "the plan carries no {key}");
        }
        for entry in plan["providers"].as_array().expect("providers array") {
            for key in ["privacy_opt_in_required", "zdr", "zdr_safety_retention"] {
                assert!(entry.get(key).is_none(), "the plan carries no {key}");
            }
        }
    }

    /// An explicit allowlist keeps the 80% rule without the ceiling; an empty `--providers` is no
    /// allowlist, so the ceiling stays.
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

        opts.providers = None;
        let plan = plan_for(&opts, &snapshot);
        assert_eq!(plan["selection"]["target_count"], 20);
        assert_eq!(plan["selection"]["selected_count"], 20);
    }

    /// An endpoint that rejects images is excluded and the selection backfills from the rest.
    #[test]
    fn image_unsupported_endpoints_are_filtered_and_backfilled() {
        let opts = test_options();
        let snapshot = snapshot_with(5);
        let mut support = vec![ImageSupport::NotProbed; 5];
        support[0] = ImageSupport::Unsupported("HTTP 400: image rejected".to_string());
        let bundle = build_selection(&opts, &snapshot, &support);
        assert!(!bundle.decisions[0].selected);
        assert_eq!(
            bundle.decisions[0].reason,
            Some(ExclusionReason::ImageUnsupported)
        );
        // Four healthy remain: target = max(3, ceil(0.8×4)) = 4, so all four are selected.
        assert!(bundle.decisions[1..].iter().all(|d| d.selected));
    }

    #[test]
    fn resolved_model_reports_image_input_support() {
        let mut snapshot = test_snapshot();
        let architecture = |v: serde_json::Value| {
            Some(serde_json::from_value::<discovery::ModelArchitecture>(v).expect("architecture"))
        };
        snapshot.catalog[0].architecture = architecture(serde_json::json!({
            "input_modalities": ["text", "image"]
        }));
        assert!(ResolvedModel::resolve(&snapshot, "acme/model-1").accepts_image_input);
        snapshot.catalog[0].architecture = architecture(serde_json::json!({
            "modality": "text+image->text"
        }));
        assert!(ResolvedModel::resolve(&snapshot, "acme/model-1").accepts_image_input);
        snapshot.catalog[0].architecture = architecture(serde_json::json!({
            "input_modalities": ["text"]
        }));
        assert!(!ResolvedModel::resolve(&snapshot, "acme/model-1").accepts_image_input);
        snapshot.catalog[0].architecture = None;
        assert!(!ResolvedModel::resolve(&snapshot, "acme/model-1").accepts_image_input);
    }

    /// An empty `--providers` names no tag, so it is no allowlist.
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
}
