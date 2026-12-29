//! Report artifacts for `mahbot bench-openrouter` full runs: four per run under
//! `<output-dir>/bench-openrouter/<run-ts>/` — `report.json` (run meta, one entry per discovered
//! endpoint, artifact paths), `summary.md` (meta table, counts and privacy/ZDR notes, endpoint
//! table, methodology, abort note), `providers.json` (the verbatim discovery snapshot — the raw
//! `/key` envelope is a usage/limit metadata record, not the secret — plus derived `privacy` and
//! `zdr` sections) and `manifest.json` (scrubbed argv + env + config + outcome; the key is ALWAYS
//! scrubbed).
//!
//! `<output-dir>` defaults to `~/.mahbot/benchmarks/<model-slug>/`, so parallel runs of different
//! models take separate folders and locks; every artifact is mirrored into
//! `<output-dir>/bench-openrouter/latest/`. [`build_report`] and [`build_summary_md`] are pure;
//! [`build_manifest`] reads the three bench env vars; [`write_artifacts`] and [`acquire_run_lock`]
//! are the I/O boundaries.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::json;

use crate::bench_openrouter::classify::format_duration;
use crate::bench_openrouter::discovery::{DiscoverySnapshot, EndpointInfo, Pricing};
use crate::bench_openrouter::image_probe::{ImageProbeOutcome, ImageSupport};
use crate::bench_openrouter::privacy::{PrivacySnapshot, UNAVAILABLE};
use crate::bench_openrouter::run::ProviderRun;
use crate::bench_openrouter::select::{
    MAX_SELECTED_ENDPOINTS, SelectionDecision, UsageMix, cache_read_price,
};
use crate::bench_openrouter::zdr::{self, ZdrSnapshot};
use crate::bench_openrouter::{
    BenchOptions, WARMUP_ROUNDS, discovery::parse_price, rounds_per_provider,
};

const PRICE_TOKENS: f64 = 1e9;

const PRICE_SCALE: f64 = 1e6;

pub(crate) struct ArtifactPaths {
    pub run_dir: PathBuf,
    pub report: PathBuf,
    pub summary: PathBuf,
    pub providers: PathBuf,
    pub manifest: PathBuf,
    pub latest_dir: PathBuf,
}

/// Run directory name: `%Y%m%d-%H%M%S` (UTC), e.g. `20260820-031200`.
#[must_use]
pub(crate) fn run_dir_name(now: &chrono::DateTime<chrono::Utc>) -> String {
    now.format("%Y%m%d-%H%M%S").to_string()
}

/// Acquire the bench's own run lock, `<output_dir>/bench-openrouter.lock` — never the instance's
/// `mahbot.lock`; the caller keeps the [`File`] alive.
///
/// # Errors
///
/// Fails when the directory or file cannot be created, or [`try_flock`] errors.
pub(crate) fn acquire_run_lock(output_dir: &Path) -> anyhow::Result<std::fs::File> {
    std::fs::create_dir_all(output_dir)?;
    let path = output_dir.join("bench-openrouter.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)?;
    if !crate::util::lock::try_flock(&file)? {
        anyhow::bail!(
            "another bench-openrouter run is in progress (lock: {})",
            path.display()
        );
    }
    Ok(file)
}

/// Write the four artifacts into `run_dir` — JSON pretty-printed, `summary_md` verbatim — and
/// mirror them into `latest_dir`.
///
/// # Errors
///
/// Any directory creation or file write error.
pub(crate) fn write_artifacts(
    paths: &ArtifactPaths,
    report: &serde_json::Value,
    summary_md: &str,
    providers_json: &serde_json::Value,
    manifest: &serde_json::Value,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(&paths.run_dir)?;
    std::fs::create_dir_all(&paths.latest_dir)?;

    std::fs::write(&paths.report, serde_json::to_string_pretty(report)?)?;
    std::fs::write(&paths.summary, summary_md)?;
    std::fs::write(
        &paths.providers,
        serde_json::to_string_pretty(providers_json)?,
    )?;
    std::fs::write(&paths.manifest, serde_json::to_string_pretty(manifest)?)?;

    // Mirror all four into latest/.
    std::fs::copy(&paths.report, paths.latest_dir.join("report.json"))?;
    std::fs::copy(&paths.summary, paths.latest_dir.join("summary.md"))?;
    std::fs::copy(&paths.providers, paths.latest_dir.join("providers.json"))?;
    std::fs::copy(&paths.manifest, paths.latest_dir.join("manifest.json"))?;
    Ok(())
}

/// The run manifest: `args` scrubbed (`--api-key` becomes `"***"`, any `sk-or-` arg replaced),
/// `env` recording the three key entries.
#[must_use]
pub(crate) fn build_manifest(
    args: &[String],
    opts: &BenchOptions,
    meta: &RunMeta,
) -> serde_json::Value {
    let mut scrubbed: Vec<String> = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if let Some((name, value)) = arg.split_once('=')
            && name == "--api-key"
        {
            scrubbed.push(format!("--api-key={}", scrub_value(value)));
            i += 1;
            continue;
        }
        if arg.contains("sk-or-") {
            scrubbed.push("***".to_string());
            i += 1;
            continue;
        }
        scrubbed.push(arg.clone());
        // --api-key VALUE: scrub the following argument.
        if arg == "--api-key"
            && let Some(next) = args.get(i + 1)
        {
            scrubbed.push(scrub_value(next));
            i += 2;
            continue;
        }
        i += 1;
    }

    let mut env = serde_json::Map::new();
    if let Ok(v) = std::env::var("MAHBOT_BENCH_MODEL")
        && !v.is_empty()
    {
        env.insert("MAHBOT_BENCH_MODEL".to_string(), json!(v));
    }
    for name in ["MAHBOT_BENCH_API_KEY", "OPENROUTER_API_KEY"] {
        if std::env::var(name).is_ok_and(|v| !v.is_empty()) {
            env.insert(name.to_string(), json!("***"));
        }
    }

    json!({
        "tool": "bench-openrouter",
        "version": env!("CARGO_PKG_VERSION"),
        "started_at": meta.started_at,
        "finished_at": meta.finished_at,
        "duration_secs": meta.duration_secs,
        "args": scrubbed,
        "env": env,
        "config": {
            "model": opts.model,
            "key_source": meta.key_source,
            "cap_usd": opts.cap_usd,
            "ladder_secs": opts.ladder_secs,
            "providers_allowlist": opts.providers.clone(),
            "prefix_chars": opts.prefix_chars,
            "usage_mix": opts.usage_mix.to_json(),
            "output_dir": opts.output_dir.display().to_string(),
        },
        "outcome": {
            "exit_code": meta.exit_code,
            "aborted": meta.aborted,
            "abort_reason": meta.abort_reason,
        },
    })
}

/// `"***"` for a non-empty key value, the original when empty (no secret to hide).
#[must_use]
fn scrub_value(v: &str) -> String {
    if v.is_empty() {
        v.to_string()
    } else {
        "***".to_string()
    }
}

/// What only the executor knows; everything derivable is derived in [`build_report`].
pub(crate) struct RunMeta {
    pub started_at: String,
    pub finished_at: String,
    pub duration_secs: f64,
    pub model: String,
    pub key_source: String,
    pub cap_usd: f64,
    pub ladder_secs: Vec<u64>,
    pub prefix_chars: usize,
    pub usage_mix: UsageMix,
    pub aborted: bool,
    pub abort_reason: Option<String>,
    pub exit_code: i32,
    pub output_dir: PathBuf,
}

/// The structured report (pure): one entry per endpoint, its cache-hold the run's bucket, else
/// `"not measured"`.
#[must_use]
// The 9-arg signature carries the report's independent per-run inputs; bundling would obscure them.
#[expect(clippy::too_many_arguments)]
pub(crate) fn build_report(
    meta: &RunMeta,
    endpoints: &[EndpointInfo],
    providers: &[ProviderRun],
    decisions: &[SelectionDecision],
    image_probe: &ImageProbeOutcome,
    privacy: &PrivacySnapshot,
    zdr: &ZdrSnapshot,
    zdr_model_id: &str,
    output_dir: &Path,
) -> serde_json::Value {
    let by_tag: HashMap<&str, &ProviderRun> = providers
        .iter()
        .map(|run| (run.tag.as_str(), run))
        .collect();

    let provider_json: Vec<serde_json::Value> = endpoints
        .iter()
        .enumerate()
        .map(|(idx, ep)| {
            let cache_hold = by_tag
                .get(ep.tag.as_str())
                .map_or("not measured", |run| run.cache_hold_bucket.as_str());
            // Decisions and probe results parallel the endpoints: a missing one is a contract break.
            let decision = decisions
                .get(idx)
                .expect("selection decisions parallel the discovered endpoints");
            let image_support = image_probe
                .results
                .get(idx)
                .expect("image probe results parallel the discovered endpoints");
            let zdr_reading =
                zdr.value_for(ep.model_id.as_deref().unwrap_or(zdr_model_id), &ep.tag);
            json!({
                "tag": ep.tag,
                "selected": decision.selected,
                "selection_reason": decision.reason_text(),
                "image_support": image_support.label(),
                "image_support_detail": image_support.detail(),
                "static_price_usd_per_1b": static_price_usd_per_1b(
                    ep.pricing.as_ref(),
                    meta.usage_mix,
                ),
                "cache_hold": cache_hold,
                "privacy_opt_in_required": privacy.value_for(&ep.tag).as_str(),
                "zdr": zdr_reading.as_str(),
                "zdr_safety_retention": zdr_reading.safety_retention(),
            })
        })
        .collect();

    let endpoints_healthy = decisions.iter().filter(|d| d.is_healthy()).count();
    let endpoints_selected = decisions.iter().filter(|d| d.selected).count();
    // False when any selected provider run was truncated; vacuously true when none ran (an early
    // abort).
    let ladder_completed = !providers.iter().any(|run| run.truncated);
    let privacy_source = if privacy.source.is_some() {
        "provider"
    } else {
        UNAVAILABLE
    };
    let supported = image_probe.count(|r| matches!(r, ImageSupport::Supported));
    let unsupported = image_probe.count(ImageSupport::is_unsupported);
    let unknown = image_probe.count(|r| matches!(r, ImageSupport::Unknown(_)));
    let probed = supported + unsupported + unknown;

    json!({
        "run": {
            "started_at": meta.started_at,
            "finished_at": meta.finished_at,
            "duration_secs": meta.duration_secs,
            "model": meta.model,
            "key_source": meta.key_source,
            "cap_usd": meta.cap_usd,
            "ladder_secs": meta.ladder_secs,
            "prefix_chars": meta.prefix_chars,
            "aborted": meta.aborted,
            "abort_reason": meta.abort_reason,
            "exit_code": meta.exit_code,
            "usage_mix": meta.usage_mix.to_json(),
            "privacy_source": privacy_source,
            "zdr_source": zdr.source_label(),
            "ladder_completed": ladder_completed,
            "endpoints_healthy": endpoints_healthy,
            "endpoints_selected": endpoints_selected,
            "image_probe": {
                "applied": image_probe.applied,
                "budget_usd": image_probe.budget_usd,
                "spent_usd": image_probe.spent_usd,
                "probed": probed,
                "supported": supported,
                "unsupported": unsupported,
                "unknown": unknown,
            },
        },
        "providers": provider_json,
        "artifacts": {
            "run_dir": output_dir.display().to_string(),
            "report": "report.json",
            "summary": "summary.md",
            "providers": "providers.json",
            "manifest": "manifest.json",
        },
    })
}

/// The markdown summary (pure): meta table, counts, privacy notes, endpoint table, methodology,
/// abort note.
#[must_use]
#[expect(
    clippy::too_many_lines,      // one sequential document, in reading order
    clippy::cast_precision_loss  // gap seconds (u64) → f64 for the shared duration formatter
)]
pub(crate) fn build_summary_md(meta: &RunMeta, report: &serde_json::Value) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();

    let _ = writeln!(out, "# OpenRouter provider benchmark — {}\n", meta.model);
    let _ = writeln!(out, "| | |\n|---|---|");
    let _ = writeln!(out, "| Started | {} |", meta.started_at);
    let _ = writeln!(out, "| Duration | {:.1} s |", meta.duration_secs);
    let _ = writeln!(out, "| Key source | {} |", meta.key_source);
    let _ = writeln!(out, "| Spend cap | ${:.2} |", meta.cap_usd);
    // The bucket labels' formatter, so a rung reads the same.
    let ladder: Vec<String> = meta
        .ladder_secs
        .iter()
        .map(|&secs| format_duration(secs as f64))
        .collect();
    let _ = writeln!(out, "| Ladder | {} |", ladder.join(", "));
    let _ = writeln!(out, "| Output dir | {} |", meta.output_dir.display());
    if meta.aborted {
        let _ = writeln!(
            out,
            "| Aborted | {} |",
            meta.abort_reason.as_deref().unwrap_or("yes")
        );
    }
    let _ = writeln!(out);

    let _ = writeln!(out, "## Providers\n");
    // Read from the report, so no figure the JSON lacks is stated; a missing key is a contract
    // break.
    let run = &report["run"];
    let usage_mix = &run["usage_mix"];
    let cached_pct = mix_pct_label(
        usage_mix["cached"]
            .as_f64()
            .expect("build_report writes run.usage_mix.cached"),
    );
    let input_pct = mix_pct_label(
        usage_mix["input"]
            .as_f64()
            .expect("build_report writes run.usage_mix.input"),
    );
    let output_pct = mix_pct_label(
        usage_mix["output"]
            .as_f64()
            .expect("build_report writes run.usage_mix.output"),
    );
    let privacy_source = run["privacy_source"]
        .as_str()
        .expect("build_report writes run.privacy_source");
    let zdr_source = run["zdr_source"]
        .as_str()
        .expect("build_report writes run.zdr_source");
    let endpoints_healthy = run["endpoints_healthy"]
        .as_u64()
        .expect("build_report writes run.endpoints_healthy");
    let endpoints_selected = run["endpoints_selected"]
        .as_u64()
        .expect("build_report writes run.endpoints_selected");
    // A dead privacy source must not look like a run where every endpoint was fine.
    if privacy_source == UNAVAILABLE {
        let _ = writeln!(
            out,
            "Privacy source unavailable: every row reads `unknown` for privacy opt-in.\n"
        );
    }
    if zdr_source == zdr::UNAVAILABLE {
        let _ = writeln!(
            out,
            "ZDR endpoint list unavailable: every row reads `unknown` for ZDR.\n"
        );
    }
    // A capped run must not look like one where every endpoint was measured.
    let _ = writeln!(
        out,
        "Healthy endpoints: {endpoints_healthy}; selected for measurement: {endpoints_selected}.\n"
    );
    let image_probe = &run["image_probe"];
    let image_applied = image_probe["applied"]
        .as_bool()
        .expect("build_report writes run.image_probe.applied");
    if image_applied {
        let probed = image_probe["probed"]
            .as_u64()
            .expect("build_report writes run.image_probe.probed");
        let unsupported = image_probe["unsupported"]
            .as_u64()
            .expect("build_report writes run.image_probe.unsupported");
        let spent = image_probe["spent_usd"]
            .as_f64()
            .expect("build_report writes run.image_probe.spent_usd");
        let budget = image_probe["budget_usd"]
            .as_f64()
            .expect("build_report writes run.image_probe.budget_usd");
        let _ = writeln!(
            out,
            "Image probe: {probed} endpoint(s) probed (${spent:.4} of ${budget:.2} budget); \
             {unsupported} rejected image input and were excluded.\n"
        );
    } else {
        let _ = writeln!(
            out,
            "Image probe skipped: the model does not accept image input.\n"
        );
    }
    let _ = writeln!(
        out,
        "| Provider (tag) | Static price ($/1B) | Cache hold | Image support | Selection | Privacy opt-in | ZDR |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---|---|");
    // Same contract as the run keys: a missing row key is a contract break.
    let providers = report["providers"]
        .as_array()
        .expect("build_report writes the providers array");
    for p in providers {
        let tag = p["tag"].as_str().expect("build_report writes row.tag");
        let price = p["static_price_usd_per_1b"]
            .as_f64()
            .map_or_else(|| "n/a".to_string(), |v| format!("{v:.2}"));
        let hold = p["cache_hold"]
            .as_str()
            .expect("build_report writes row.cache_hold");
        let image_support = p["image_support"]
            .as_str()
            .expect("build_report writes row.image_support");
        let selection = p["selection_reason"]
            .as_str()
            .expect("build_report writes row.selection_reason");
        let opt_in = p["privacy_opt_in_required"]
            .as_str()
            .expect("build_report writes row.privacy_opt_in_required");
        let zdr_reading = p["zdr"].as_str().expect("build_report writes row.zdr");
        let zdr_cell = if p["zdr_safety_retention"].as_bool() == Some(true) {
            format!("{zdr_reading} (safety retention)")
        } else {
            zdr_reading.to_string()
        };
        let _ = writeln!(
            out,
            "| {tag} | {price} | {hold} | {image_support} | {selection} | {opt_in} | {zdr_cell} |"
        );
    }
    let _ = writeln!(out);

    // Derived from the ladder, never restated: `rounds_per_provider` owns gaps→rounds.
    let gaps = meta.ladder_secs.len();
    let requests = rounds_per_provider(&meta.ladder_secs);
    let ladder_rounds = requests - WARMUP_ROUNDS;
    let _ = writeln!(
        out,
        "## Methodology\n\n\
         - TTL ladder: per provider, {WARMUP_ROUNDS} byte-identical warmup requests + \
         {ladder_rounds} ladder rounds — the gap-0 probe plus one round per gap ({gaps} gaps, \
         {requests} requests per endpoint including the warmups); the conversation grows one \
         verified tool frame per round. Every selected endpoint walks the whole ladder — there is \
         no early stop on an observed drop.\n\
         - Cache-hold rule: a provider is \"does not cache\" when no warmup-2/ladder round reported \
         cached tokens; otherwise the bucket is the TTL hold from the ladder (interval notation \
         like `(5s, 30s]`, `≤5s`, `≥1h`, `immediate drop`). A row whose ladder ended before its \
         last rung without an observed drop is marked `(ladder truncated)` — it keeps the lower \
         bound the observed rungs give (`≥30m (ladder truncated)`) or reads `not measured (ladder \
         truncated)` when they give none; an observed drop settles the bucket, so such a row is \
         never marked, and a truncated row never claims `does not cache`.\n\
         - Providers that never produced a usable response (warmup or transport failure) are \"not \
         measured\", as are discovered endpoints the selection never picked.\n\
         - Image support: before selection, each candidate endpoint is probed with one image \
         request pinned the same way, under its own probe budget; an endpoint that rejects the \
         image request is excluded regardless of how it was selected. The cache-hold ladder itself \
         stays text-only. Filtering is skipped when the model does not accept image input.\n\
         - Static price: the blended cost of 1B tokens at the {cached_pct}% cached / \
         {input_pct}% input / {output_pct}% output usage mix, volume-independent and without \
         per-request fees; `n/a` when the endpoint's advertised prompt or completion price is \
         absent or unparseable. It assumes the \
         advertised cache-read price applies (the full prompt price stands in where none is \
         advertised), and applies no cache-write fee and no time-of-day price override. The \
         advertised prices are used as listed — they are already net of any discount.\n\
         - Selection: the cheapest `min({MAX_SELECTED_ENDPOINTS}, max(3, ceil(0.8 × healthy)))` \
         healthy endpoints (price outliers excluded unless the pool would fall below three); an \
         explicit `--providers` allowlist keeps the 80% rule without the ceiling.\n\
         - Provider pinning: provider.order pins the endpoint tag, allow_fallbacks=false; the \
         serving provider is verified against the endpoint names (drift retried once, then \
         pin_drift).\n\
         - Retries: bounded (<=3 attempts), fixed sleeps (Retry-After clamped to 5-60 s, else 5 \
         s), never jittered — jitter would corrupt the gap measurement.\n\
         - ZDR: informational only — matched exactly on (model_id, tag) against OpenRouter's ZDR \
         endpoint list (`/endpoints/zdr`). `yes` means the endpoint is listed, `no` that the list \
         was obtained without it, `unknown` that the list could not be obtained. A listed endpoint \
         marked `(safety retention)` (`safety_retention=true`) may retain prompts for abuse \
         prevention. No ZDR routing parameter is sent and selection is unaffected.",
    );
    let _ = writeln!(out);

    if meta.aborted {
        let _ = writeln!(
            out,
            "## Aborted\n\nRun aborted: {}",
            meta.abort_reason.as_deref().unwrap_or("unknown reason")
        );
    }

    out
}

/// A usage-mix fraction as a percent label without float noise (`0.0047` → `0.47`).
fn mix_pct_label(fraction: f64) -> String {
    let s = format!("{:.4}", fraction * 100.0);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Static price per [`PRICE_TOKENS`] tokens at the usage mix, no per-request fee and no discount.
/// `None` when pricing is absent or its prompt/completion price is missing or unparseable.
#[must_use]
pub(crate) fn static_price_usd_per_1b(pricing: Option<&Pricing>, mix: UsageMix) -> Option<f64> {
    let p = pricing?;
    let prompt = p.prompt.as_deref().and_then(parse_price)?;
    // The advertised cache-read price, or the prompt price: the same fallback `estimate_cost` uses.
    let (cache_read, _) = cache_read_price(p, prompt);
    let completion = p.completion.as_deref().and_then(parse_price)?;
    let price = PRICE_TOKENS * mix.blended_price_per_token(cache_read, prompt, completion);
    // Round to micro-dollars: the blend's float noise (`15.399999999999999`) is not a price.
    Some((price * PRICE_SCALE).round() / PRICE_SCALE)
}

/// The discovery snapshot for `providers.json`: the raw discovery payloads verbatim (the `/key`
/// body is a usage/limit envelope, not the secret), plus derived `privacy` and `zdr` sections.
#[must_use]
pub(crate) fn providers_snapshot_json(
    snapshot: &DiscoverySnapshot,
    privacy: &PrivacySnapshot,
    zdr: &ZdrSnapshot,
) -> serde_json::Value {
    json!({
        "fetched_at": snapshot.fetched_at,
        "models": snapshot.raw_models_json,
        "endpoints": snapshot.raw_endpoints_json,
        "key": snapshot.raw_key_json,
        "privacy": {
            "source": privacy.source_label(),
            "entries": privacy.entries,
        },
        "zdr": {
            "source": zdr.source_label(),
            "entries": zdr.entries.as_deref().unwrap_or(&[]),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_openrouter::privacy::PolicyEntry as PrivacyEntry;
    use crate::bench_openrouter::zdr::ZdrEntry as ZdrListEntry;

    /// The manifest leaves the machine, so the key must never appear in it, bare or in an
    /// `--api-key=…` spelling; empty env values resolve as unset at runtime, so they are omitted.
    #[test]
    fn build_manifest_redacts_keys() {
        let args = vec![
            "mahbot".to_string(),
            "bench-openrouter".to_string(),
            "--api-key".to_string(),
            "sk-or-abc123".to_string(),
            "--api-key=sk-or-inline".to_string(),
            "--model".to_string(),
            "acme/m1".to_string(),
            "--output-dir".to_string(),
            "/tmp/out".to_string(),
        ];
        let opts = BenchOptions {
            model: "acme/m1".to_string(),
            api_key: Some("sk-or-abc123".to_string()),
            cap_usd: 2.0,
            ladder_secs: vec![0, 5],
            providers: None,
            prefix_chars: 64_000,
            usage_mix: UsageMix::default(),
            output_dir: PathBuf::from("/tmp/out"),
            dry_run: false,
        };
        let _guard = crate::util::test::env_lock();
        unsafe {
            std::env::set_var("MAHBOT_BENCH_MODEL", "acme/m1");
            std::env::set_var("MAHBOT_BENCH_API_KEY", "");
            std::env::set_var("OPENROUTER_API_KEY", "");
        }
        let manifest = build_manifest(&args, &opts, &meta());
        let s = manifest.to_string();
        assert!(!s.contains("sk-or-"), "manifest leaked a key: {s}");
        assert!(s.contains("\"***\""), "expected redaction markers in {s}");
        assert_eq!(manifest["args"][2], "--api-key");
        assert_eq!(manifest["args"][3], "***");
        assert_eq!(manifest["args"][4], "--api-key=***");
        assert_eq!(manifest["config"]["model"], "acme/m1");
        assert_eq!(manifest["outcome"]["exit_code"], 0);
        assert_eq!(manifest["tool"], "bench-openrouter");
        assert_eq!(
            manifest["env"],
            json!({"MAHBOT_BENCH_MODEL": "acme/m1"}),
            "non-empty env is recorded, empty env is omitted"
        );
        unsafe {
            std::env::remove_var("MAHBOT_BENCH_MODEL");
            std::env::remove_var("MAHBOT_BENCH_API_KEY");
            std::env::remove_var("OPENROUTER_API_KEY");
        }
    }

    fn endpoint(tag: &str, pricing: &serde_json::Value) -> EndpointInfo {
        serde_json::from_value(serde_json::json!({
            "tag": tag,
            "name": tag,
            "provider_name": tag,
            "context_length": 200_000,
            "status": "0",
            "pricing": pricing.clone(),
        }))
        .expect("endpoint fixture")
    }

    fn meta() -> RunMeta {
        RunMeta {
            started_at: "2026-11-14T00:00:00.000Z".to_string(),
            finished_at: "2026-11-14T01:00:00.000Z".to_string(),
            duration_secs: 3600.0,
            model: "acme/m1".to_string(),
            key_source: "env".to_string(),
            cap_usd: 2.0,
            ladder_secs: crate::bench_openrouter::run::DEFAULT_LADDER_SECS.to_vec(),
            prefix_chars: 64_000,
            usage_mix: UsageMix::default(),
            aborted: false,
            abort_reason: None,
            exit_code: 0,
            output_dir: PathBuf::from("/tmp/out"),
        }
    }

    /// At the measured 98.19/1.34/0.47 mix the blend is 2.6078e-7 per token, i.e. $260.78 per 1B.
    fn pricing() -> serde_json::Value {
        serde_json::json!({
            "prompt": "0.000002",
            "completion": "0.000008",
            "request": "0",
            "input_cache_read": "0.0000002",
        })
    }

    fn decisions(selected: &[bool]) -> Vec<SelectionDecision> {
        selected
            .iter()
            .map(|&selected| SelectionDecision {
                selected,
                reason: if selected {
                    None
                } else {
                    Some(crate::bench_openrouter::select::ExclusionReason::NotSelected(9.9))
                },
            })
            .collect()
    }

    fn privacy() -> PrivacySnapshot {
        PrivacySnapshot {
            source: Some("acme/m1-20260101".to_string()),
            entries: vec![
                PrivacyEntry {
                    tag: "acme-a".to_string(),
                    trains: Some(true),
                    publishes: Some(false),
                },
                PrivacyEntry {
                    tag: "acme-b".to_string(),
                    trains: Some(false),
                    publishes: Some(false),
                },
            ],
        }
    }

    fn image_probe(results: Vec<ImageSupport>) -> ImageProbeOutcome {
        ImageProbeOutcome {
            applied: true,
            budget_usd: 0.25,
            spent_usd: 0.001,
            results,
        }
    }

    fn zdr() -> ZdrSnapshot {
        ZdrSnapshot {
            entries: Some(vec![
                ZdrListEntry {
                    model_id: "acme/m1".to_string(),
                    tag: "acme-a".to_string(),
                    safety_retention: true,
                },
                ZdrListEntry {
                    model_id: "acme/m1".to_string(),
                    tag: "acme-c".to_string(),
                    safety_retention: false,
                },
            ]),
        }
    }

    /// The row contract: one object per endpoint with `tag` / `selected` / `selection_reason` /
    /// `image_support` / `image_support_detail` / `static_price_usd_per_1b` / `cache_hold` /
    /// `privacy_opt_in_required` / `zdr` / `zdr_safety_retention`. The rows are the production
    /// cases: measured, selected but truncated, excluded for lacking image support.
    #[test]
    #[expect(clippy::too_many_lines)] // one sequential contract check across all three rows
    fn report_carries_the_artifact_contract() {
        let endpoints = vec![
            endpoint("acme-a", &pricing()),
            endpoint("acme-b", &serde_json::json!({})),
            endpoint("acme-c", &pricing()),
        ];
        let runs = vec![
            ProviderRun {
                tag: "acme-a".to_string(),
                cache_hold_bucket: "≥1h".to_string(),
                truncated: false,
            },
            ProviderRun {
                tag: "acme-b".to_string(),
                cache_hold_bucket: "≥30m (ladder truncated)".to_string(),
                truncated: true,
            },
        ];
        let mut decisions = decisions(&[true, true, false]);
        decisions[2].reason =
            Some(crate::bench_openrouter::select::ExclusionReason::ImageUnsupported);
        let probe = image_probe(vec![
            ImageSupport::Supported,
            ImageSupport::Supported,
            ImageSupport::Unsupported("HTTP 400: image rejected".to_string()),
        ]);
        let report = build_report(
            &meta(),
            &endpoints,
            &runs,
            &decisions,
            &probe,
            &privacy(),
            &zdr(),
            "acme/m1",
            Path::new("/tmp/out/run"),
        );

        assert_eq!(
            report["run"]["usage_mix"],
            json!({"cached": 0.9819, "input": 0.0134, "output": 0.0047})
        );
        assert_eq!(report["run"]["privacy_source"], "provider");
        assert_eq!(report["run"]["zdr_source"], "openrouter");
        assert_eq!(report["run"]["ladder_completed"], false);
        // All three passed the static health gate; the third is excluded for lacking image
        // support, not for health.
        assert_eq!(report["run"]["endpoints_healthy"], 3);
        assert_eq!(report["run"]["endpoints_selected"], 2);
        assert_eq!(report["run"]["image_probe"]["applied"], true);
        assert_eq!(report["run"]["image_probe"]["probed"], 3);
        assert_eq!(report["run"]["image_probe"]["unsupported"], 1);

        let rows = report["providers"].as_array().expect("providers array");
        assert_eq!(rows.len(), 3);
        let mut keys: Vec<&String> = rows[0]
            .as_object()
            .expect("row object")
            .keys()
            .collect::<Vec<_>>();
        keys.sort();
        assert_eq!(
            keys,
            [
                "cache_hold",
                "image_support",
                "image_support_detail",
                "privacy_opt_in_required",
                "selected",
                "selection_reason",
                "static_price_usd_per_1b",
                "tag",
                "zdr",
                "zdr_safety_retention"
            ],
            "the row carries exactly the contracted keys"
        );
        assert_eq!(rows[0]["tag"], "acme-a");
        assert_eq!(rows[0]["selected"], true);
        assert_eq!(rows[0]["selection_reason"], "selected");
        assert_eq!(rows[0]["image_support"], "supported");
        assert_eq!(rows[0]["static_price_usd_per_1b"], 260.78);
        assert_eq!(rows[0]["cache_hold"], "≥1h");
        assert_eq!(rows[0]["privacy_opt_in_required"], "yes");
        assert_eq!(rows[0]["zdr"], "yes");
        assert_eq!(rows[0]["zdr_safety_retention"], true);
        // Selected but cut short: the suffix says so.
        assert_eq!(rows[1]["selected"], true);
        assert_eq!(rows[1]["cache_hold"], "≥30m (ladder truncated)");
        assert_eq!(rows[1]["privacy_opt_in_required"], "no");
        assert_eq!(rows[1]["zdr"], "no");
        assert!(rows[1]["zdr_safety_retention"].is_null());
        // No pricing → null, rendered `n/a`.
        assert!(rows[1]["static_price_usd_per_1b"].is_null());
        // Excluded for lacking image support: the report says why and keeps the probe detail.
        assert_eq!(rows[2]["selected"], false);
        assert_eq!(rows[2]["selection_reason"], "lacks image support");
        assert_eq!(rows[2]["image_support"], "unsupported");
        assert_eq!(rows[2]["image_support_detail"], "HTTP 400: image rejected");
        assert_eq!(rows[2]["cache_hold"], "not measured");
        assert_eq!(rows[2]["privacy_opt_in_required"], "unknown");
        assert_eq!(rows[2]["zdr"], "yes");
        assert_eq!(rows[2]["zdr_safety_retention"], false);

        let summary = build_summary_md(&meta(), &report);
        assert!(
            summary.contains("Image probe: 3 endpoint(s) probed"),
            "{summary}"
        );
        assert!(
            summary.contains(
                "| acme-a | 260.78 | ≥1h | supported | selected | yes | yes (safety retention) |"
            ),
            "{summary}"
        );
        assert!(
            summary.contains(
                "| acme-c | 260.78 | not measured | unsupported | lacks image support | unknown | yes |"
            ),
            "{summary}"
        );
    }

    /// The price is rounded to micro-dollars: the blend's float noise is not a price.
    #[test]
    fn static_price_is_rounded_to_micro_dollars() {
        let flat = endpoint(
            "acme-a",
            &json!({
                "prompt": "0.00000002",
                "completion": "0.00000002",
                "request": "0",
                "input_cache_read": "0.00000001",
            }),
        );
        let pricing = flat.pricing.as_ref().expect("pricing");
        let raw = PRICE_TOKENS * UsageMix::default().blended_price_per_token(1e-8, 2e-8, 2e-8);
        assert_ne!(
            raw, 10.181,
            "the fixture exercises the float noise: {raw:?}"
        );
        assert_eq!(
            static_price_usd_per_1b(Some(pricing), UsageMix::default()),
            Some(10.181),
            "the artifact carries the price, not the noise"
        );
    }

    /// A custom usage mix is reported verbatim and drives the blended static price.
    #[test]
    fn report_uses_the_configured_usage_mix() {
        let mix = UsageMix {
            cached: 0.5,
            input: 0.25,
            output: 0.25,
        };
        let mut meta = meta();
        meta.usage_mix = mix;
        let report = build_report(
            &meta,
            &[endpoint("acme-a", &pricing())],
            &[],
            &decisions(&[true]),
            &image_probe(vec![ImageSupport::Supported]),
            &privacy(),
            &zdr(),
            "acme/m1",
            Path::new("/tmp/out/run"),
        );
        assert_eq!(
            report["run"]["usage_mix"],
            json!({"cached": 0.5, "input": 0.25, "output": 0.25})
        );
        assert_eq!(report["providers"][0]["static_price_usd_per_1b"], 2600.0);
        let summary = build_summary_md(&meta, &report);
        assert!(
            summary.contains("50% cached / 25% input / 25% output usage mix"),
            "{summary}"
        );
    }

    /// An unavailable privacy or ZDR source is a visible line above the table.
    #[test]
    fn summary_names_an_unavailable_privacy_source() {
        let report = build_report(
            &meta(),
            &[endpoint("acme-a", &pricing())],
            &[],
            &decisions(&[true]),
            &image_probe(vec![ImageSupport::Supported]),
            &PrivacySnapshot::unavailable(),
            &ZdrSnapshot::unavailable(),
            "acme/m1",
            Path::new("/tmp/out/run"),
        );
        assert_eq!(report["run"]["privacy_source"], "unavailable");
        assert_eq!(report["run"]["zdr_source"], "unavailable");
        assert_eq!(report["providers"][0]["privacy_opt_in_required"], "unknown");
        assert_eq!(report["providers"][0]["zdr"], "unknown");
        assert!(report["providers"][0]["zdr_safety_retention"].is_null());
        let summary = build_summary_md(&meta(), &report);
        let privacy_note = summary
            .find("Privacy source unavailable")
            .expect("the summary says the privacy source is unavailable");
        let zdr_note = summary
            .find("ZDR endpoint list unavailable")
            .expect("the summary says the ZDR list is unavailable");
        let table = summary
            .find("| Provider (tag)")
            .expect("the summary carries the endpoint table");
        assert!(
            privacy_note < table && zdr_note < table,
            "the notes are above the table: {summary}"
        );
    }

    /// `providers.json` keeps the obtained ZDR list beside the privacy snapshot.
    #[test]
    fn providers_snapshot_carries_the_zdr_section() {
        let snapshot = DiscoverySnapshot {
            fetched_at: "2026-11-14T00:00:00.000Z".to_string(),
            catalog: Vec::new(),
            endpoints: serde_json::from_value(json!({"data": {"endpoints": []}}))
                .expect("endpoints fixture"),
            key: serde_json::from_value(json!({})).expect("key fixture"),
            raw_models_json: json!({"data": []}),
            raw_endpoints_json: json!({"data": {"endpoints": []}}),
            raw_key_json: json!({"data": {}}),
        };
        let providers = providers_snapshot_json(&snapshot, &privacy(), &zdr());
        assert_eq!(providers["key"], snapshot.raw_key_json);
        assert!(providers.get("key_redacted").is_none());
        assert_eq!(providers["zdr"]["source"], "openrouter");
        assert_eq!(
            providers["zdr"]["entries"].as_array().map(Vec::len),
            Some(2)
        );
        assert_eq!(providers["zdr"]["entries"][0]["model_id"], "acme/m1");
        assert_eq!(providers["zdr"]["entries"][0]["tag"], "acme-a");
        assert_eq!(providers["zdr"]["entries"][0]["safety_retention"], true);

        let unavailable =
            providers_snapshot_json(&snapshot, &privacy(), &ZdrSnapshot::unavailable());
        assert_eq!(unavailable["zdr"]["source"], "unavailable");
        assert_eq!(
            unavailable["zdr"]["entries"].as_array().map(Vec::len),
            Some(0)
        );
    }
}
