//! The product's entry point: the pre-lock verb ladder, the service's composition, and the iced
//! window layered on top of it. The service is the product; the window exists only where a
//! graphical system does: a host with no display boots on its own runtime, a desktop runs iced's
//! loop with the same boot as its first task, and a window that cannot be created is recorded while
//! the service carries on. A Unix launch from a terminal detaches before anything else. The bin is
//! built for the Windows GUI subsystem outside tests, so a Windows launch never opens a console:
//! its own prints go through `mahbot::util::print_stdout`/`print_stderr`, where the policy lives.
#![warn(clippy::pedantic)]
#![cfg_attr(not(test), windows_subsystem = "windows")]

use anyhow::Result;
use chrono::{Duration as ChronoDuration, Utc};
use futures_util::FutureExt;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::spawn;
use tracing::{debug, error, info, warn};

use std::borrow::Cow;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use mahbot::agent::message_router;
use mahbot::channels::broadcast_and_persist_incoming_message;
use mahbot::channels::{Channel, ChannelMessage, broadcast_and_persist_notice};
use mahbot::cli::EntryPoint;
use mahbot::gui::{Dashboard, JETBRAINS_MONO, Message as DashboardMessage};
use mahbot::logs::LogStore;
use mahbot::power::Report;
use mahbot::util::UnwrapPoison;
const JETBRAINS_MONO_FONT_BYTES: &[u8] = include_bytes!("gui/JetBrainsMono-Regular.ttf");

const JETBRAINS_MONO_BOLD_FONT_BYTES: &[u8] = include_bytes!("gui/JetBrainsMono-Bold.ttf");

const JETBRAINS_MONO_ITALIC_FONT_BYTES: &[u8] = include_bytes!("gui/JetBrainsMono-Italic.ttf");

/// Set once the boot has begun: a later window failure is a crash to report, not a reason to boot
/// again.
static BOOT_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Run [`bootstrap_mahbot`] with panics turned into `Err`: the dashboard shows a boot error instead
/// of hanging on "Starting…".
async fn bootstrap_mahbot_safe(
    start_paused: bool,
    slowdown: Option<Report>,
    termination: Option<mahbot::process_guard::Report>,
    window: mahbot::service::WindowMode,
) -> Result<LogStore, String> {
    match AssertUnwindSafe(bootstrap_mahbot(
        start_paused,
        slowdown,
        termination,
        window,
    ))
    .catch_unwind()
    .await
    {
        Ok(Ok(store)) => Ok(store),
        Ok(Err(e)) => {
            // A failed boot serves no command-line operation and must not leave a frontend waiting.
            mahbot::cli::mark_unavailable();
            let message = format!("{e:#}");
            mahbot::detach::report_failure(&message);
            Err(message)
        }
        Err(payload) => {
            let message = mahbot::util::panic_message(&*payload);
            let boot_error = mahbot::boot::record_startup_failure(
                "bootstrap",
                mahbot::boot::startup_panic_error(&message),
            );
            mahbot::cli::mark_unavailable();
            let message = format!("{boot_error:#}");
            mahbot::detach::report_failure(&message);
            Err(message)
        }
    }
}

/// Async startup on whichever runtime the service got: iced's with a window, the service's own
/// without. `start_paused` pauses every workspace before the poll loop starts.
async fn bootstrap_mahbot(
    start_paused: bool,
    slowdown: Option<Report>,
    termination: Option<mahbot::process_guard::Report>,
    window: mahbot::service::WindowMode,
) -> Result<LogStore> {
    BOOT_STARTED.store(true, std::sync::atomic::Ordering::SeqCst);
    // Registered before anything else the boot awaits: a stop during boot is a drain from its first
    // instruction. Not in the joined set — a stop is what ends it.
    spawn_stop_listener();
    // Before the config is read: the first credential an installation saves must be checkable
    // before any listener exists.
    mahbot::channels::composition::install();
    mahbot::config::load_or_init()
        .await
        .map_err(|e| mahbot::boot::record_startup_failure("config::load_or_init", e))?;

    // The one supported store order, shared with the store-lock check so the two cannot drift.
    let log_store = mahbot::boot::open_stores().await?;
    // Backfill every managed workspace's shared plans folder; failures are logged, never fatal.
    mahbot::plans::ensure_all().await;

    if let Some(report) = &termination {
        report.log();
    }

    // A host with no graphical system is the service's ordinary home, not a degraded state.
    if let mahbot::service::WindowMode::Headless(reason) = window {
        info!(reason, "MahBot runs as a service without a window");
        mahbot::util::print_stdout(&format!(
            "MahBot runs as a service without a window: {reason}"
        ));
    }

    if let Some(report) = slowdown {
        info!(
            request = report.request,
            result = %report.reply,
            "Platform slowdown exemption requested for the life of the service"
        );
    }

    mahbot::pipeline::chronicle::start_subscriber();

    // Before providers, so API keys and model settings take effect.
    mahbot::config::reload_from_db()
        .await
        .map_err(|e| mahbot::boot::record_startup_failure("config::reload_from_db", e))?;

    // Every start: an install registers the startup entry, an update re-points it, the owner's
    // choice is never overridden.
    mahbot::autostart::reconcile();

    // Speech engines are NOT loaded here: each loads on first use; `speech-model-prefetch` fetches
    // the recognition set and `speech-integrity` hashes present files.
    mahbot::providers::init_global()
        .map_err(|e| mahbot::boot::record_startup_failure("providers::init_global", e))?;

    // Opened at start when the owner has speech output on: a phrase is refused until it is. No
    // model is loaded.
    mahbot::audio::open_speech_output_if_enabled();

    // `mahbot paused`: every workspace is paused while the stores are up and the poll loop is not
    // yet spawned, so its first round finds them paused. A pause that cannot be written fails the
    // launch — the daemon must never come up unpaused.
    if start_paused {
        let workspaces = mahbot::workspace::store()
            .pause_all()
            .await
            .map_err(|e| mahbot::boot::record_startup_failure("workspace::pause_all", e))?;
        info!(
            workspaces,
            "Started with the paused argument: all managed workspaces are on pause"
        );
    }

    // A record a previous process left `launched` is replayed by the recovery, or settled here
    // before it.
    mahbot::jobs::settle_interrupted_records().await;

    spawn_background_tasks(log_store.clone());

    mahbot::cli::mark_ready();

    info!(
        version = mahbot::self_update::VERSION,
        "MahBot initialized — service ready"
    );

    // "Running" is reported only now: the launcher's word means the service is up, not that the
    // lock was taken.
    mahbot::detach::report_running();

    // Detached from startup: a self-hosted start opens before the local Bot API server is
    // published.
    tokio::spawn(mahbot::self_update::announce_startup(start_paused));

    tokio::spawn(mahbot::self_update::announce_update_to_assistant());

    Ok(log_store.as_ref().clone())
}

/// Global `JoinSet` tracking all background task handles for clean shutdown.
static BACKGROUND_TASKS: std::sync::Mutex<Option<JoinSet<()>>> = std::sync::Mutex::new(None);

/// Run `fut` guarded: a panic is caught and logged, never silent, and the future ends with the
/// shutdown token. `name` keys the [`mahbot::services`] record.
async fn guarded<F>(shutdown_token: CancellationToken, name: &'static str, fut: F)
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    mahbot::services::started(name);
    tokio::select! {
        result = AssertUnwindSafe(fut).catch_unwind() => {
            match result {
                Ok(()) => mahbot::services::finished(name, None),
                Err(payload) => {
                    let message = mahbot::util::panic_message(&*payload);
                    error!("Background task panicked [{name}]: {message}");
                    mahbot::services::finished(name, Some(message));
                }
            }
        }
        () = shutdown_token.cancelled() => mahbot::services::finished(name, None),
    }
}

/// Run `fut` until the global shutdown token is cancelled, inside the joined set. The future must
/// return `()` — use [`race_shutdown`](mahbot::shutdown::race_shutdown) to capture a value.
fn spawn_cancellable<F>(
    tasks: &mut JoinSet<()>,
    shutdown_token: &CancellationToken,
    name: &'static str,
    fut: F,
) where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    // Registered before the spawn so the registry lists the service as pending until first poll.
    mahbot::services::register(name);
    tasks.spawn(guarded(shutdown_token.clone(), name, fut));
}

/// The stop listener: the first request begins the drain, a second force-cancels it. Spawned before
/// the boot's first await; not in the joined set.
fn spawn_stop_listener() {
    tokio::spawn(guarded(
        mahbot::shutdown::shutdown_token(),
        "stop-listener",
        async {
            match mahbot::shutdown::wait_for_shutdown_signal().await {
                Ok(cause) => {
                    // Names the request that ended the drain where the platform has one.
                    info!(
                        "{} — force-cancelling drain",
                        cause.unwrap_or("Second signal received")
                    );
                    mahbot::shutdown::force_cancel();
                }
                Err(e) => error!("Signal handler failed to set up: {e}"),
            }
        },
    ));
}

#[expect(clippy::too_many_lines)]
fn spawn_background_tasks(log_store: Arc<mahbot::logs::LogStore>) {
    let mut tasks = JoinSet::<()>::new();
    let shutdown_token = mahbot::shutdown::shutdown_token();

    // The owner's shell environment, re-read every 10 minutes; commands use the reduced fallback
    // until it lands.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "shell-env-read",
        mahbot::shell_env::run_reader_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "session-cleanup",
        run_cleanup_loop(
            "Session cleanup",
            mahbot::jobs::PURGE_CUTOFF_HOURS,
            |cutoff| async move {
                // Stale-job purge FIRST: protected sessions become eligible for the session TTL
                // only after their job rows go.
                let purged = mahbot::jobs::purge_stale_jobs(&cutoff)
                    .await
                    .map_err(|e| e.context("purge stale jobs"))?;
                let cleaned = mahbot::session::cleanup_old_transient_sessions()
                    .await
                    .map_err(|e| e.context("clean up old transient sessions"))?;
                // A named branch is user-facing: it expires on its own week-long clock, and only
                // once no live agent, launched job or deferred envelope still holds it.
                let branches = mahbot::session::cleanup_stale_branches()
                    .await
                    .map_err(|e| e.context("clean up stale branches"))?;
                // Media keep-detection, after the purge so the jobs state is final. Research run
                // folders are NOT swept here.
                let media = mahbot::media_sweep::sweep_media()
                    .await
                    .map_err(|e| e.context("sweep media"))?;
                Ok(purged + cleaned + branches + media)
            },
        ),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "log-cleanup",
        mahbot::log_retention::run_retention_loop(log_store.clone()),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "trace-delivery",
        mahbot::trace::delivery::run_delivery_loop(log_store.clone()),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "handover-record-cleanup",
        run_cleanup_loop(
            "Handover record cleanup",
            mahbot::jobs::RECORD_RETENTION_HOURS,
            mahbot::jobs::purge_expired_records,
        ),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "telegram-bot-api",
        mahbot::telegram_bot_api::run_supervisor(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "chat-history-cap",
        mahbot::channels::run_cap_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "maintainer",
        mahbot::agent::maintainer::run_maintainer_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "archive-cancelled",
        mahbot::pipeline::board::run_archive_cancelled_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "automation-sweep",
        mahbot::automations::run_automation_sweep_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "dead-session-recovery",
        mahbot::session::dead_session::run_dead_session_recovery_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "nightly-check",
        mahbot::workspace::run_nightly_check_loop(),
    );
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "memory-inventory",
        mahbot::memory_inventory::run_memory_inventory_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "temp-cleanup",
        mahbot::temp::run_temp_cleanup_loop(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "low-disk-notice",
        mahbot::disk_notice::run_low_disk_notice_loop(),
    );

    // `mahbot debug` connects to this local socket (UDS on Unix, named pipe on Windows) for
    // read-only SQL while an instance holds the lock.
    let ipc_root = mahbot::config::CONFIG.global_storage_root();
    spawn_cancellable(&mut tasks, &shutdown_token, "debug-ipc", async move {
        mahbot::db::ipc::run_ipc_listener(&ipc_root, log_store.clone()).await;
    });

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "workspace-index-init",
        mahbot::workspace_index::init_all_engines(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "computer-capabilities",
        mahbot::tools::computer::warm_capture_probe(),
    );

    // Keeps the GUI button and the channel's `/update` on the same 10-minute clock.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "update-availability",
        mahbot::self_update::run_update_availability_refresh(),
    );

    // A test-only hook driving a whole update with no window; returns at once unless
    // `MAHBOT_UPDATE_TO_VERSION` named a version. Detached, not `spawn_cancellable`: an update
    // begins the drain and *waits* for the token before checkpointing and releasing the lock, so a
    // task yielding to it would be dropped at the one moment it must keep going.
    tokio::spawn(mahbot::self_update::run_env_named_update());

    // Restarts the chrome relay daemon with bounded backoff; wedges wake it (fail-fast).
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "chrome-daemon",
        mahbot::tools::chrome_daemon::run_watchdog(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "chrome-run-releases",
        mahbot::tools::chrome_release::run_session_release_queue(),
    );

    // Shared start-time policy (`managed_bin::install_on_start`): an absent or non-executable copy
    // is installed at once, one in place is compared with the newest release after boot settles.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "chrome-use-manager",
        mahbot::tools::chrome_daemon::run_chrome_use_management(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "bun-manager",
        mahbot::tools::bun::run_bun_management(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "mcp-supervisor",
        mahbot::mcp::supervisor::run_supervisor(),
    );

    spawn_cancellable(&mut tasks, &shutdown_token, "ffmpeg-install", async {
        mahbot::ffmpeg::install_on_start().await;
    });

    spawn_cancellable(&mut tasks, &shutdown_token, "photocraft-install", async {
        mahbot::photocraft::install_on_start().await;
    });

    spawn_cancellable(&mut tasks, &shutdown_token, "hyperframes-refresh", async {
        mahbot::hyperframes::refresh_on_start().await;
    });

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "speech-integrity",
        mahbot::verify_speech_models_once(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "speech-model-prefetch",
        mahbot::prefetch_speech_models(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "voice-pipeline",
        mahbot::audio::voice::run_voice_pipeline(),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "speech-output-recovery",
        mahbot::audio::run_output_recovery(),
    );

    // Drops an idle speech engine after five minutes; the wake word's listening tier is kept while
    // it is needed.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "speech-idle-release",
        mahbot::run_speech_idle_release(mahbot::audio::voice::listening_tier),
    );

    let rx = init_message_pipeline(&mut tasks, &shutdown_token);

    // Exits only via the shutdown token: `MESSAGE_TX` and the GUI listener hold sender clones.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "message-handler",
        run_message_dispatch_loop(rx),
    );

    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "management",
        mahbot::pipeline::run_management(),
    );

    // The workspace-stop notices a stage's technical death records: rendered per attempt, retried
    // until a Manager turn completes with them. Runs alongside the pipeline.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "workspace-stop-notices",
        mahbot::pipeline::notice::run_delivery_loop(),
    );

    // While the drain flag is set, poll the agent and non-agent call registries: drain-cut jobs
    // stay status='launched' for the boot puller, so a jobs-table count cannot do it. Force-cancel
    // stragglers at the 10-minute cap.
    spawn_cancellable(
        &mut tasks,
        &shutdown_token,
        "drain-watch",
        mahbot::jobs::run_drain_watch(),
    );

    // Periodic WAL checkpoint as hygiene: compacts committed frames and bounds WAL growth and
    // reopen cost. Non-truncating (PASSIVE) below the WAL-size cap — TRUNCATE resets the shared WAL
    // frame index, the live-writer corruption vector, so the engine refuses it while another
    // connection holds the store. Runs on the maintenance connection (`db::Maintenance`) when it
    // can.
    spawn_cancellable(&mut tasks, &shutdown_token, "auto-checkpoint", async {
        loop {
            if !mahbot::shutdown::sleep_or_shutdown_or_drain(Duration::from_mins(10)).await {
                break;
            }
            // The self-update path checkpoints every store itself and cancels the token right
            // after; a round already in flight may finish.
            if mahbot::self_update::update_is_finalizing() {
                break;
            }
            // One hygiene round: WAL checkpoint + integrity verification.
            mahbot::db::checkpoint::periodic_checkpoint_and_verify().await;
        }
    });

    {
        let mut guard = BACKGROUND_TASKS.lock().unwrap_poison();
        let _ = guard.insert(tasks);
    }
}

/// Creates the shared mpsc and broadcast channels and the channel registry, and spawns the
/// listeners.
fn init_message_pipeline(
    tasks: &mut JoinSet<()>,
    cancel: &CancellationToken,
) -> tokio::sync::mpsc::Receiver<ChannelMessage> {
    // All channels push into the same tx; `ChannelMessage.channel` disambiguates origins.
    let (tx, rx) = tokio::sync::mpsc::channel::<ChannelMessage>(100);

    // Global so GuiChannel can forward messages; a local clone registers the listeners below.
    mahbot::MESSAGE_TX
        .set(tx.clone())
        .expect("MESSAGE_TX already set — should be first init");

    let gui_pipeline_tx = tx.clone();

    // Create the chat broadcast channel (capacity 256 for burst tolerance).
    let (chat_tx, _chat_rx) = tokio::sync::broadcast::channel::<mahbot::ChatEvent>(256);
    mahbot::CHAT_BROADCAST
        .set(chat_tx)
        .expect("CHAT_BROADCAST already set — should be first init");

    // Nothing subscribes to CHAT_BROADCAST to speak — the Assistant's `say` tool calls the engine.
    let _ = mahbot::channels::CHANNEL_REGISTRY.set(mahbot::channels::ChannelRegistry::default());

    // A task of its own: the Bot API mode (cloud or local relay) is the owner's, and a switch the
    // last shutdown interrupted is finished before any listener runs. Declared first so a binding
    // reads as "coming up".
    mahbot::channels::lifecycle::declare_configured();
    spawn_cancellable(
        tasks,
        cancel,
        "channel-listener",
        mahbot::channels::composition::serve(tx.clone()),
    );

    // Always — even in dashboard-only mode it is the bridge between the Iced UI and the pipeline.
    {
        use mahbot::channels::GuiChannel;
        let (gui_channel, gui_tx) = GuiChannel::new();
        mahbot::GUI_MESSAGE_TX
            .set(gui_tx)
            .expect("GUI_MESSAGE_TX already set — should be first init");
        let gui_channel: Arc<dyn Channel> = Arc::new(gui_channel);
        mahbot::channels::channel_registry().register(Arc::clone(&gui_channel));
        spawn_cancellable(tasks, cancel, "gui-listener", {
            let channel = Arc::clone(&gui_channel);
            async move {
                let _ = channel.listen(gui_pipeline_tx).await;
            }
        });
    }

    // Routing resolves the "voice" channel name; the voice pipeline runs its own mic loop.
    mahbot::channels::register_global();

    rx
}

/// Tear the service down after its stop: the interface may or may not have taken part.
async fn shutdown_service() {
    // Names the last stop request the platform recorded, keeping the "window close" wording when
    // nothing was. Written before the store closes; a headless run's log ends with it.
    info!(
        "{} — shutting down",
        mahbot::shutdown::exit_trigger().unwrap_or("window close")
    );
    // No force_cancel() here — the token is already cancelled whenever this runs: `save_and_exit`
    // fires it before leaving the iced runtime.
    mahbot::agent::registry::AGENT_REGISTRY.shutdown_all();

    let release = mahbot::tools::chrome_release::flush_ended_run_chrome_releases();
    match mahbot::shutdown::urgent_release_budget() {
        // Only a stop the platform gave a kill deadline to (a Windows console close or session end)
        // bounds the stage before the checkpoint; a cut is best-effort.
        Some(budget) => {
            if tokio::time::timeout(budget, release).await.is_err() {
                warn!("urgent shutdown: browser session release cut at its {budget:?} budget");
            }
        }
        None => release.await,
    }

    // Take the JoinSet out of the lock before awaiting (drop guard).
    let maybe_tasks = {
        let mut guard = BACKGROUND_TASKS.lock().unwrap_poison();
        guard.take()
    };

    // These live on the service's runtime, already gone in the windowed path, so joining them
    // sweeps cancelled work.
    if let Some(mut tasks) = maybe_tasks {
        while let Some(result) = tasks.join_next().await {
            match result {
                Ok(()) => {}
                Err(e) if e.is_cancelled() => {
                    debug!("background task cancelled during shutdown");
                }
                Err(e) => {
                    warn!("background task panicked: {e}");
                }
            }
        }
    }

    // Read after the join, so this reports what really did not stop. A service that died early
    // leaves no trace elsewhere — `guarded` catches its panic.
    let services = mahbot::services::snapshot();
    if !services.is_empty() {
        let failed: Vec<String> = services
            .iter()
            .filter(|service| service.state == mahbot::services::ServiceState::Failed)
            .map(|service| match &service.error {
                Some(error) => format!("{} ({error})", service.name),
                None => service.name.to_string(),
            })
            .collect();
        let count = |state: mahbot::services::ServiceState| {
            services
                .iter()
                .filter(|service| service.state == state)
                .count()
        };
        info!(
            stopped = count(mahbot::services::ServiceState::Stopped),
            still_running = count(mahbot::services::ServiceState::Running)
                + count(mahbot::services::ServiceState::Pending),
            registered = services.len(),
            "background services at shutdown"
        );
        if !failed.is_empty() {
            warn!(services = %failed.join(", "), "background services failed");
        }
    }

    // Single-writer checkpoint: the iced runtime is gone, so no background writer is live.
    mahbot::db::checkpoint::checkpoint_all_databases().await;

    // The local Bot API server is our child: stop it here so no next start adopts it.
    mahbot::telegram_bot_api::stop_for_exit().await;

    // A local MCP server is a child of this process too: it is stopped here, on the closing path.
    mahbot::mcp::supervisor::stop_for_exit().await;

    // The counts of what was suppressed, so the file never understates how often a condition
    // happened.
    if let Some(root) = mahbot::config::storage_root() {
        mahbot::trace::flush_suppressed(&root);
    }

    // Hand the drain's own lines to the store before the runtime that owns the writer goes.
    mahbot::logs::flush_log_writer().await;
}

/// A short-lived current-thread runtime for a command-line entry point.
fn command_line_runtime() -> Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?)
}

/// The words after the command word (`argv[0]` is the binary, `argv[1]` the resolved word).
fn command_line_args() -> Vec<String> {
    std::env::args().skip(2).collect()
}

/// Send the service's stdout and stderr into the trace file. A capture that cannot be installed
/// says so once and owes the line to the activity log.
fn install_capture(storage_root: &std::path::Path) {
    if let Err(e) = mahbot::trace::install_output_capture(storage_root) {
        let line = format!("mahbot: could not capture the service's output: {e}");
        mahbot::trace::fallback_write(&line);
        mahbot::trace::owe_to_activity_log(&line, true);
    }
}

/// How this launch came to exist, for the trace file's one start line. Read once, before the
/// instance lock: a launch the lock turns away writes no start line at all.
#[must_use]
fn launch_provenance(
    login_start: bool,
    start_paused: bool,
    marked: Option<&str>,
) -> mahbot::trace::Launch {
    let invocation = std::env::var("INVOCATION_ID").ok();
    let via = match marked {
        Some("desktop") => "desktop",
        Some("terminal") => "terminal",
        Some(_) => "unknown",
        None if mahbot::self_update::is_handoff() => "update-handoff",
        None if login_start => "login",
        None if invocation.is_some() => "service-manager",
        None => "foreground",
    };
    mahbot::trace::Launch {
        via,
        paused: start_paused,
        invocation,
    }
}

// Deliberately one function: every dispatch is visible in one place. Every entry point the process
// can be launched as is dispatched here.
#[expect(clippy::too_many_lines)]
fn main() -> Result<()> {
    // The process's first write: the inference switches are pinned before any thread exists.
    mahbot::pin_speech_environment();
    // The one TLS crypto provider, installed before anything can build a client (idempotent).
    mahbot::util::http::install_crypto_provider();

    // An argument that cannot be read as text names no entry point and must not be echoed — it may
    // hold a secret. Refused before the ladder reads anything: the text-only reader would panic.
    if std::env::args_os()
        .skip(1)
        .any(|arg| arg.to_str().is_none())
    {
        std::process::exit(mahbot::cli::refuse_non_text_argument());
    }

    // The command table (`mahbot::cli`) holds every first word this build has, hidden verbs
    // included; an unknown word is refused before the temp root and the lock.
    let Some(entry) = mahbot::cli::entry_point(std::env::args().nth(1).as_deref()) else {
        std::process::exit(mahbot::cli::refuse_unknown_entry_point());
    };

    // A macOS daemon claims its own privacy identity before any launcher marker is consumed, so
    // the re-exec keeps the readiness pipe and the launch's provenance.
    #[cfg(target_os = "macos")]
    let identity_failure = if entry.is_daemon() {
        mahbot::macos_identity::ensure_own_identity().err()
    } else {
        None
    };

    // The hand-off marker belongs to this launch alone: cleared before any thread exists, so a
    // spawned shell cannot hand it down — a `mahbot` started from it is an ordinary launch,
    // refused at once rather than waiting out the hand-off.
    mahbot::self_update::take_handoff_marker();
    // The launcher's markers describe this launch alone: removed before any thread exists.
    let launch_marker = mahbot::detach::take_launch_marker();
    let ready_fd = mahbot::detach::take_ready_fd();

    // The death recorders exist before anything can panic or fault, and before the storage root is
    // needed. A process the running service spawns for its own use is not the service.
    if !entry.is_service_child() {
        mahbot::trace::crash::install(mahbot::config::storage_root());
        // Before anything can panic: a death in the interface leaves a record in the trace file.
        mahbot::panic_record::install();
    }

    // Every verb runs its own frontend and exits before the daemon's pre-boot steps.
    let (start_paused, login_start) = match entry {
        // Read-only SQL with no GUI or instance setup — must work WHILE an instance holds the lock,
        // hence before lock acquisition. No tracing init, no Iced.
        EntryPoint::Debug => {
            let rt = command_line_runtime()?;
            match rt.block_on(mahbot::db::debug::run_debug()) {
                Ok(()) => std::process::exit(0),
                Err(e) => {
                    mahbot::util::print_stderr(&format!("Error: {e:#}"));
                    std::process::exit(1);
                }
            }
        }

        // The product's own record, read by tail or byte range. Like `debug`, it must work while an
        // instance holds the lock and it never opens a store.
        EntryPoint::Trace => {
            std::process::exit(mahbot::cli::trace::run(&command_line_args()));
        }

        // Served by the shell tool's transparent grep interception, so also before lock
        // acquisition.
        EntryPoint::GrepEngine => {
            std::process::exit(mahbot::run_grep_engine(&command_line_args()));
        }

        // The shell-env reader spawns this as a child of the owner's shell, so it inherits that
        // environment. It must touch neither the lock nor `temp::init_temp_root()`.
        EntryPoint::EnvDump => {
            std::process::exit(mahbot::shell_env::dump_environment(&command_line_args()));
        }

        // Standalone: must work while another instance holds the lock. It never opens a live store
        // — the config-store lookup goes through that instance's debug channel.
        EntryPoint::BenchOpenRouter => {
            let rt = command_line_runtime()?;
            std::process::exit(rt.block_on(mahbot::bench_openrouter::run_cli()));
        }

        // A recording into text, text into a spoken file. It touches the speech models and the
        // media toolchain, never a store or the settings, so it works while the product is stopped.
        EntryPoint::Audio => {
            let rt = command_line_runtime()?;
            std::process::exit(rt.block_on(mahbot::run_audio_cli(&command_line_args())));
        }

        // Over the shared chrome core, alongside the instance (its own session namespace).
        // chrome-use resolves to the product's own copy.
        EntryPoint::Chrome => {
            let rt = command_line_runtime()?;
            std::process::exit(rt.block_on(mahbot::run_chrome_cli(&command_line_args())));
        }

        // One model conversation from the command line, carried out inside the running product.
        // Its own front end, and it never opens a store.
        EntryPoint::Ask => {
            let rt = command_line_runtime()?;
            std::process::exit(rt.block_on(mahbot::cli::run_ask(&command_line_args())));
        }

        // Frontends onto the product's own tools: the operations run IN the instance.
        EntryPoint::Family(cli) => {
            let rt = command_line_runtime()?;
            std::process::exit(rt.block_on(mahbot::cli::run(cli, &command_line_args())));
        }

        // Print and exit before the temp root and the lock, so they work while an instance holds
        // it.
        EntryPoint::Help => {
            mahbot::util::print_stdout(mahbot::cli::TOP_LEVEL_USAGE);
            return Ok(());
        }
        EntryPoint::Version => {
            mahbot::util::print_stdout(concat!("mahbot ", env!("CARGO_PKG_VERSION")));
            return Ok(());
        }

        // A startup mode, not a command line: the launch continues into the normal GUI startup,
        // pausing every workspace before any background task starts.
        EntryPoint::Paused => (true, false),
        // A login start is an ordinary daemon launch, differing only in the window rule and the
        // second-launch rule below.
        EntryPoint::LoginStart => (false, true),
        // A bare `mahbot`: the daemon.
        EntryPoint::Daemon => (false, false),
    };

    // How this launch came to exist, read once before the lock and before anything it starts can
    // inherit the launcher's marker. Recorded now, so a failure before the start line still says
    // how it happened.
    let launch = launch_provenance(login_start, start_paused, launch_marker.as_deref());
    mahbot::trace::set_launch(launch.clone());

    // From the daemon's first instructions: a hangup or suspending signal must never end the
    // service.
    mahbot::shutdown::install_ignored_signals();

    // Resolved before anything else: it is a pure environment read, the detach hands the terminal
    // back, the lock is acquired under it, and pre-boot steps are recorded against it. The
    // process-global root is not set yet, so an early note that only reached a terminal is lost
    // with it; the durable record in `<root>/trace.log` keeps such a step recoverable.
    let storage_root = mahbot::config::default_config_dir()
        .map_err(|e| mahbot::boot::record_startup_failure("config::default_config_dir", e))?;

    #[cfg(target_os = "macos")]
    if let Some(reason) = identity_failure {
        mahbot::util::print_stderr(&format!(
            "mahbot: could not claim its own macOS privacy identity: {reason}"
        ));
        let _ = mahbot::boot::record_launch_failure(
            &storage_root,
            "macos_identity::ensure_own_identity",
            anyhow::anyhow!("{reason}"),
        );
    }

    // Started from a terminal, the service detaches here: the prompt comes back and it runs in a
    // session of its own with none of the shell's streams; what it prints is captured into
    // `<root>/trace.log` below. A launch the terminal did not start — a pipe, a supervisor, the
    // login registration, the update hand-off — carries on in the foreground. On Windows the
    // capture goes in first: there is no detach, and the streams cache their handle on first use.
    #[cfg(windows)]
    install_capture(&storage_root);
    mahbot::detach::detach_from_terminal(&storage_root, ready_fd)?;
    // On unix the process that survives the detach is the service; elsewhere the detach is a no-op.
    #[cfg(not(windows))]
    install_capture(&storage_root);

    // Asked for before anything else the daemon does, so it holds for the life of the service.
    // Every verb above is dispatched before this point on purpose.
    let slowdown = mahbot::power::exempt_from_slowdown();

    // The service is primary; the window is a layer that exists only where a graphical system does.
    // Read before any window state is touched and before the stop sources ask.
    let window_mode = mahbot::service::detect_window_mode();

    // Subscribe to the platform's stop requests before boot and before the interface exists.
    mahbot::shutdown::install_stop_request_sources(window_mode);

    // ALL instance temp files under one private root (`/tmp/mahbot`, mode 0700; `<user
    // temp>\mahbot` on Windows), with the temp variables pinned to it — BEFORE any temp use.
    mahbot::temp::init_temp_root().map_err(|e| {
        let e = mahbot::boot::record_launch_failure(&storage_root, "temp::init_temp_root", e);
        mahbot::detach::report_failure(&format!("{e:#}"));
        e
    })?;

    // Acquired before the Iced runtime starts and stored in a global so the update flow can release
    // and re-acquire it.
    //
    // A second launch starts no second service and no second window: it asks the running copy to
    // bring its window forward and says how that went — or, when the running copy has no window
    // and this launch is itself windowed, asks it to shut down and takes over as the windowed
    // instance. An update hand-off is not a second launch.
    if let Err(refusal) = mahbot::self_update::acquire_lock(&storage_root) {
        // A login start is not a second launch: the system asked and one is up, so exit 0 quietly.
        if login_start && mahbot::self_update::is_instance_refusal(&refusal) {
            mahbot::detach::report_already_running();
            return Ok(());
        }
        // A second launch of the product: bring the running instance's window forward and say how
        // it went; one that could not be is the launch's whole outcome.
        if !mahbot::self_update::is_handoff() && mahbot::self_update::is_instance_refusal(&refusal)
        {
            match mahbot::db::ipc::raise_window(&storage_root, !window_mode.is_headless()) {
                Ok(mahbot::db::ipc::RaiseOutcome::Raised) => {
                    mahbot::detach::report_raised();
                    return Ok(());
                }
                Ok(mahbot::db::ipc::RaiseOutcome::Takeover) => {
                    // The running copy has no window and is shutting down gracefully; wait for it
                    // to release the lock, then boot as the windowed instance this launch is. A
                    // waiting terminal launcher is told the wait may be long.
                    mahbot::detach::report_takeover();
                    if let Err(e) = mahbot::self_update::acquire_lock_after_takeover(&storage_root)
                    {
                        let sentence = format!("{e:#}");
                        let _ = mahbot::boot::record_launch_failure(
                            &storage_root,
                            "self_update::acquire_lock_after_takeover",
                            e,
                        );
                        mahbot::detach::report_not_raised(&sentence);
                        std::process::exit(1);
                    }
                }
                Err(sentence) => {
                    // The lock turned this launch away and nothing answered: that refusal is the
                    // launch's whole outcome, filed as the failure record it is.
                    let _ = mahbot::boot::record_launch_failure(
                        &storage_root,
                        "db::ipc::raise_window",
                        anyhow::anyhow!("{sentence}"),
                    );
                    mahbot::detach::report_not_raised(&sentence);
                    std::process::exit(1);
                }
            }
        } else {
            let refusal = mahbot::boot::record_launch_failure(
                &storage_root,
                "self_update::acquire_lock",
                refusal,
            );
            // This refusal is the launch's whole answer, said on the waiting terminal; the filed
            // block is the durable half.
            mahbot::detach::report_failure(&format!("{refusal:#}"));
            return Err(refusal);
        }
    }

    // The service owns the root from here; the record says how this launch started.
    let _ = mahbot::trace::record_start(&storage_root, &launch);
    // The waiting launcher's first word: the service is alive and writing its own record.
    mahbot::detach::report_started();

    // The service owns the storage root and no agent work has run yet: from here an ordinary
    // attempt to end this process is refused on Windows. Applied before the window layer, because
    // headless and windowed are one process, and after the lock, so a launch the lock turned away
    // was never protected.
    let termination = mahbot::process_guard::apply();

    // The window is the layer on top of the service this launch decided on.
    if window_mode.is_headless() {
        return run_service_headless(start_paused, slowdown, termination, window_mode);
    }

    // Read persisted window state (sync, before Iced runtime starts).
    let window_state = mahbot::gui::read_window_state();
    // Monitors and the primary work area, read before iced's loop: a saved position must still land
    // on one.
    let desktop = mahbot::gui::screen::Desktop::read();

    // Before the iced application runs (matching LOG_BROADCAST), so the file-change subscription
    // always has a source.
    mahbot::gui::init_git_file_change_tx();
    // Same convention: the pipeline-commit subscription always has a source.
    mahbot::gui::init_git_commit_tx();
    // Same, for the board change subscription: otherwise it ends on the first frame and the board
    // freezes at the initial snapshot (Iced never re-spawns it).
    mahbot::gui::init_board_change_tx();
    // Same immediately-ending-stream rationale, for workspaces/users/user_channels.
    mahbot::gui::init_workspace_tx();
    mahbot::gui::init_users_tx();
    mahbot::gui::init_user_channels_tx();
    // The runtime-change broadcast (agent registry / transcript / voice status), same convention.
    mahbot::gui::init_runtime_event_tx();
    // The voice-recording broadcast the Home composer subscribes to, so a transcript has somewhere
    // to land.
    mahbot::gui::init_recording_tx();

    // The icon on the surfaces the window itself does not carry.
    mahbot::app_icon::install_desktop_integration();

    // The tray icon — the one in-app way back to a window a close hid, and the product's only
    // in-app quit. The channel first, so an early gesture waits.
    mahbot::window_requests::init();

    // The click that brings the window up and the menu that quits. macOS creates the status item on
    // its main thread once iced's loop runs; Windows on its own. Never fatal.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    mahbot::tray::install();

    // A restart the updater made for a hidden window comes back hidden: the window is created
    // invisible until the tray brings it up — or the boot rescue shows it. A login start is hidden
    // too.
    let start_hidden = cfg!(any(target_os = "macos", target_os = "windows"))
        && (mahbot::self_update::starts_hidden() || login_start);
    mahbot::gui::app_window::set_hidden(start_hidden);

    // The exit path persists the last reported size and position; a fresh window's width is settled
    // by the board's first read (see `StartupWidth`).
    let window_settings = dashboard_window_settings(&window_state, &desktop, start_hidden);
    // Window creation is a platform call that panics rather than returning on a broken display
    // (iced_winit does), so the decision to keep serving is made here: a window that cannot be
    // created is recorded and the service runs without it. `contain_panics` keeps the panic off
    // stderr, which would report a fatal-looking crash for a service that goes on serving; it
    // leaves `panic_record`'s durable row instead.
    let boot_termination = termination.clone();
    let run = mahbot::shutdown::contain_panics(|| {
        iced::application(
            move || {
                (
                    Dashboard::loading(&window_state, &desktop),
                    iced::Task::perform(
                        bootstrap_mahbot_safe(
                            start_paused,
                            slowdown,
                            boot_termination.clone(),
                            mahbot::service::WindowMode::Window,
                        ),
                        DashboardMessage::Boot,
                    ),
                )
            },
            Dashboard::update,
            Dashboard::view,
        )
        .title(Dashboard::title)
        .font(iced_fonts::LUCIDE_FONT_BYTES)
        .font(JETBRAINS_MONO_FONT_BYTES)
        .font(JETBRAINS_MONO_BOLD_FONT_BYTES)
        .font(JETBRAINS_MONO_ITALIC_FONT_BYTES)
        .default_font(JETBRAINS_MONO)
        .subscription(Dashboard::subscription)
        .theme(Dashboard::theme)
        .window(window_settings)
        .exit_on_close_request(false)
        .run()
    });

    // No window left to raise: a launch that finds this process afterwards is told so.
    mahbot::window_requests::close();

    // The tray icon goes with the interface: a Windows notification icon would outlive the process.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    mahbot::tray::remove();

    // The interface's own failure, whatever ended it: an error iced returned, or a panic it raised
    // — window creation and the event loop panic on a broken display.
    let failure = match run {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(format!("the interface could not start: {e}")),
        Err(payload) => Some(format!(
            "the interface stopped on a panic: {}",
            mahbot::util::panic_message(&*payload)
        )),
    };
    if let Some(failure) = failure {
        return window_failed(&failure, &storage_root, start_paused, slowdown, termination);
    }

    // The interface ended with the service already drained. Iced dropped its runtime; a short-lived
    // one runs the teardown.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| anyhow::anyhow!("shutdown runtime: {e}"))?;
    rt.block_on(shutdown_service());

    Ok(())
}

/// The runtime the service runs on when no window owns one; multi-threaded like iced's.
fn service_runtime() -> Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?)
}

/// Run the whole service with no window: the same boot, background work and drain, on its own
/// runtime; a failed boot is returned as the failure.
fn run_service_headless(
    start_paused: bool,
    slowdown: Option<Report>,
    termination: Option<mahbot::process_guard::Report>,
    window: mahbot::service::WindowMode,
) -> Result<()> {
    service_runtime()?.block_on(async move {
        if let Err(message) =
            bootstrap_mahbot_safe(start_paused, slowdown, termination, window).await
        {
            // The launcher was already told by the boot's failure path; the process still ends with
            // it.
            return Err(anyhow::anyhow!(message));
        }
        // A signal begins the drain; the drain-watch task cancels the token once no in-flight call
        // remains (or at its cap).
        mahbot::shutdown::shutdown_token().cancelled().await;
        shutdown_service().await;
        Ok(())
    })
}

/// An interface that failed: record why, then keep the service running without it — unless the boot
/// had already begun on the window's runtime, which is gone with it. Filed against the pre-boot
/// root.
fn window_failed(
    failure: &str,
    storage_root: &std::path::Path,
    start_paused: bool,
    slowdown: Option<Report>,
    termination: Option<mahbot::process_guard::Report>,
) -> Result<()> {
    let recorded =
        mahbot::boot::record_launch_failure(storage_root, "gui::run", anyhow::anyhow!("{failure}"));
    if BOOT_STARTED.load(std::sync::atomic::Ordering::SeqCst) {
        error!("{recorded:#} — the service had already begun booting, so the process ends");
        return Err(recorded);
    }
    warn!("{recorded:#} — the service keeps running without a window");
    run_service_headless(
        start_paused,
        slowdown,
        termination,
        mahbot::service::WindowMode::Headless("the interface could not start"),
    )
}

/// The opening geometry (capped to the desktop's work area, position kept only where it lands on a
/// monitor), whether the window opens hidden, the platform's frame, and the icon and announced
/// name.
fn dashboard_window_settings(
    state: &mahbot::gui::WindowState,
    desktop: &mahbot::gui::screen::Desktop,
    start_hidden: bool,
) -> iced::window::Settings {
    iced::window::Settings {
        size: state.opening_size(desktop.work_area_size()),
        position: state.position(desktop),
        // A hidden start is a window that is never shown. macOS shows its own window once the title
        // strip is hidden (`gui::app_window`), so iced leaves it hidden there.
        visible: !start_hidden && cfg!(not(target_os = "macos")),
        min_size: Some(iced::Size::new(
            mahbot::gui::MIN_WINDOW_WIDTH,
            mahbot::gui::MIN_WINDOW_HEIGHT,
        )),
        // Windows keeps no frame and asks the system to round the corners of what is left — a
        // request an older system ignores. macOS keeps its titled window with the strip hidden;
        // Linux keeps its frame.
        decorations: cfg!(not(target_os = "windows")),
        // macOS: the strip draws nothing and the content fills the window; the full-size content
        // view keeps the frame equal to the content rect, so the saved geometry opens as saved.
        #[cfg(target_os = "macos")]
        platform_specific: iced::window::settings::PlatformSpecific {
            title_hidden: true,
            titlebar_transparent: true,
            fullsize_content_view: true,
        },
        // Windows: the whole request — the system's own corners.
        #[cfg(target_os = "windows")]
        platform_specific: iced::window::settings::PlatformSpecific {
            corner_preference: iced::window::settings::platform::CornerPreference::Round,
            ..Default::default()
        },
        // The window's own icon where the platform has one (on Windows the small one); macOS and
        // Wayland carry none.
        icon: mahbot::app_icon::window_icon(),
        // Linux: the announced name a desktop matches against the launcher entry's file name.
        #[cfg(target_os = "linux")]
        platform_specific: iced::window::settings::PlatformSpecific {
            application_id: mahbot::app_icon::LINUX_APP_ID.to_owned(),
            ..Default::default()
        },
        ..iced::window::Settings::default()
    }
}

/// Background cleanup loop adapter — every 10 minutes until cancelled or the graceful drain begins
/// (stale purge must not race it).
async fn run_cleanup_loop<F, Fut>(label: &'static str, cutoff_hours: i64, cleanup: F)
where
    F: Fn(String) -> Fut + Send + 'static,
    Fut: Future<Output = Result<u64>> + Send,
{
    loop {
        if !mahbot::shutdown::sleep_or_shutdown_or_drain(Duration::from_mins(10)).await {
            break;
        }
        let cutoff = (Utc::now() - ChronoDuration::hours(cutoff_hours)).to_rfc3339();
        match cleanup(cutoff).await {
            Ok(n) if n > 0 => tracing::debug!(deleted = n, "{label}: deleted old entries"),
            Ok(_) => tracing::debug!("{label}: nothing to delete"),
            Err(e) => warn!(error = %format!("{e:#}"), "{label} failed: {e}"),
        }
    }
}

async fn run_message_dispatch_loop(mut rx: tokio::sync::mpsc::Receiver<ChannelMessage>) {
    let shutdown_token = mahbot::shutdown::shutdown_token();

    loop {
        let msg = tokio::select! {
            () = shutdown_token.cancelled() => break,
            msg = rx.recv() => match msg {
                Some(msg) => msg,
                None => break,
            },
        };

        // The channel answers its own control input; everything else is the agent's.
        if mahbot::channels::dispatch_control_input(&msg).await {
            mahbot::channels::settle_inbound(
                &msg.channel,
                msg.intake_account.as_deref(),
                &msg.intake,
                msg.inbound_id.as_deref(),
            )
            .await;
        } else {
            spawn(process_channel_message(msg));
        }
    }
}

/// The deterministic durable envelope identity a message stands for: its `inbound_id` when the
/// channel kept one, otherwise one derived from its intake ledger entries, otherwise `None`.
fn pending_envelope_id(
    channel: &str,
    intake_account: Option<&str>,
    intake_ids: &[i64],
    inbound_id: Option<&str>,
) -> Option<String> {
    if let Some(id) = inbound_id {
        return Some(id.to_string());
    }
    if intake_ids.is_empty() {
        return None;
    }
    let mut ids: Vec<i64> = intake_ids.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let ids = ids
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("_");
    Some(format!(
        "inbound:{channel}:{}:{ids}",
        intake_account.unwrap_or("")
    ))
}

/// The raw typed text of each part, so `chat_history` stores what the user wrote, not the enriched
/// form. A dictated message is named without its content: the transcript is not logged.
fn log_originals(parts: &[ChannelMessage]) -> Vec<String> {
    let mut originals = Vec::with_capacity(parts.len());
    for part in parts {
        if part.dictated {
            tracing::info!("💬 [{}] from {}: (dictated)", part.channel, part.user_name);
        } else {
            tracing::info!(
                "💬 [{}] from {}: {}",
                part.channel,
                part.user_name,
                mahbot::util::truncate(&part.content, 80)
            );
        }
        originals.push(part.content.clone());
    }
    originals
}

/// Whether this message was already accepted before a stop: if so, settle the acceptance records
/// it stood for and report it, so the caller skips the duplicate broadcast and routing.
async fn skip_already_accepted(
    user_name: &str,
    channel: &str,
    workspace_name: &str,
    pending_id: Option<&str>,
    intake_account: Option<&str>,
    intake: &[i64],
    inbound_id: Option<&str>,
) -> bool {
    let Some(id) = pending_id else {
        return false;
    };
    let agent_id =
        message_router::user_message_agent_id(user_name, mahbot::Role::Assistant, workspace_name);
    if !message_router::envelope_known(&agent_id, id).await {
        return false;
    }
    tracing::info!(
        channel = %channel,
        id,
        "An already-accepted message was offered again — settling it without a duplicate"
    );
    mahbot::channels::settle_inbound(channel, intake_account, intake, inbound_id).await;
    true
}

#[expect(clippy::too_many_lines)] // one message's broadcast, enrichment and durable routing
async fn process_channel_message(msg: ChannelMessage) {
    // A burst is one message whose `parts` are in send order; a lone message is the one-part case.
    let user_name = msg.user_name.clone();
    let channel = msg.channel.clone();
    let reply_target = msg.reply_target.clone();
    let intake = msg.intake.clone();
    let intake_account = msg.intake_account.clone();
    let inbound_id = msg.inbound_id.clone();
    let mut parts = if msg.parts.is_empty() {
        vec![msg]
    } else {
        msg.parts
    };

    let ws = mahbot::users::resolve_workspace_for_user_name(&user_name).await;

    // Every account routes to the single Assistant role, which always works in the user's personal
    // workspace — resolved before enrichment, so uploads, broadcast, persist and chat_history
    // agree.
    let ws = mahbot::users::effective_workspace_for_role(mahbot::Role::Assistant, ws, &user_name);

    let pending_id = pending_envelope_id(
        &channel,
        intake_account.as_deref(),
        &intake,
        inbound_id.as_deref(),
    );
    if skip_already_accepted(
        &user_name,
        &channel,
        &ws.name,
        pending_id.as_deref(),
        intake_account.as_deref(),
        &intake,
        inbound_id.as_deref(),
    )
    .await
    {
        return;
    }

    // On every part, so downstream broadcasts and chat_history writes carry the effective one.
    for part in &mut parts {
        part.workspace.clone_from(&ws.name);
    }

    // The raw typed text, so chat_history stores what the user wrote, not the enriched form.
    let originals = log_originals(&parts);

    // Before broadcast, so the GUI receives the enriched form instead of raw `[AUDIO:path]`
    // markers. Images become native data-URI parts, videos a workspace copy plus the clip's
    // timeline, a recording a workspace copy plus its transcript. Each part's notices tell the
    // user in the chat it came from that a recording could not be transcribed.
    let notices = futures_util::future::join_all(
        parts
            .iter_mut()
            .map(|part| mahbot::channels::enrich_message(part, Some(ws.as_path()))),
    )
    .await;

    // Each part in send order, so the user's own messages keep their exact appearance while the
    // assistant receives the whole burst as one request.
    let mut links = mahbot::channels::LinkBudget::per_message();
    for ((part, original_content), part_notices) in parts.iter_mut().zip(&originals).zip(notices) {
        // Broadcast/mirror. The owner's bubble shows the display form — a clip's timeline without
        // the frames the model reads as pictures. `persist_content` picks what reaches chat
        // history.
        let display = part.display_content.as_deref().unwrap_or(&part.content);
        let content_for_history = mahbot::channels::persist_content(original_content, display);
        broadcast_and_persist_incoming_message(part, display, &content_for_history).await;
        for notice in part_notices {
            broadcast_and_persist_notice(part, &notice).await;
        }

        // After broadcast, so AI summaries don't appear in the user's own bubble.
        let enriched = mahbot::channels::enrich_links(&part.content, &mut links).await;
        if let Cow::Owned(s) = enriched {
            tracing::info!(
                channel = %part.channel,
                user_name = %part.user_name,
                "Link enricher: prepended URL summaries to message"
            );
            part.content = s;
        }

        // Prepend AFTER link enrichment (so URL summaries never see it) and BEFORE routing.
        if let Some(reply) = part.reply_reference.clone() {
            part.content = mahbot::channels::apply_reply_marker(&part.content, &reply);
        }
    }

    let content = mahbot::channels::compose_group_content(parts);

    // Every account routes to the single Assistant, so there is no role to resolve; each message
    // resolves to a deterministic agent ID and its own consumer loop.
    let retry = PendingRouteRetry {
        content: content.clone(),
        ws_name: ws.name.clone(),
        user_name: user_name.clone(),
        channel: channel.clone(),
        reply_target: Some(reply_target.clone()),
        pending_id: pending_id.clone(),
        intake_account: intake_account.clone(),
        intake: intake.clone(),
        inbound_id: inbound_id.clone(),
    };
    match message_router::route_user_message_with_id(
        content,
        ws.name,
        user_name,
        channel.clone(),
        mahbot::Role::Assistant,
        Some(reply_target),
        pending_id,
    )
    .await
    {
        Ok(()) => {
            mahbot::channels::settle_inbound(
                &channel,
                intake_account.as_deref(),
                &intake,
                inbound_id.as_deref(),
            )
            .await;
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "Failed to route a user message — retrying while its acceptance stays recorded"
            );
            retry_route_user_message(retry);
        }
    }
}

/// The accepted message a failed durable route retries with backoff.
struct PendingRouteRetry {
    content: String,
    ws_name: String,
    user_name: String,
    channel: String,
    reply_target: Option<String>,
    pending_id: Option<String>,
    intake_account: Option<String>,
    intake: Vec<i64>,
    inbound_id: Option<String>,
}

/// Retry a message whose durable routing failed a few times with backoff, then leave its accepted
/// row for boot replay. The deterministic envelope id keeps a retry from duplicating a routed turn.
fn retry_route_user_message(retry: PendingRouteRetry) {
    tokio::spawn(async move {
        let agent_id = message_router::user_message_agent_id(
            &retry.user_name,
            mahbot::Role::Assistant,
            &retry.ws_name,
        );
        for attempt in 1..=5u64 {
            let shutdown = mahbot::shutdown::shutdown_token();
            tokio::select! {
                () = shutdown.cancelled() => return,
                () = tokio::time::sleep(std::time::Duration::from_secs(attempt * 10)) => {}
            }
            match message_router::route_user_message_with_id(
                retry.content.clone(),
                retry.ws_name.clone(),
                retry.user_name.clone(),
                retry.channel.clone(),
                mahbot::Role::Assistant,
                retry.reply_target.clone(),
                retry.pending_id.clone(),
            )
            .await
            {
                Ok(()) => {
                    settle_accepted_route(&retry).await;
                    return;
                }
                Err(e) => {
                    if let Some(id) = retry.pending_id.as_deref()
                        && message_router::envelope_known(&agent_id, id).await
                    {
                        settle_accepted_route(&retry).await;
                        return;
                    }
                    tracing::warn!(
                        error = %e,
                        attempt,
                        "Failed to route a user message — its acceptance stays recorded"
                    );
                }
            }
        }
    });
}

/// Settle the acceptance records a retried message finally routed.
async fn settle_accepted_route(retry: &PendingRouteRetry) {
    mahbot::channels::settle_inbound(
        &retry.channel,
        retry.intake_account.as_deref(),
        &retry.intake,
        retry.inbound_id.as_deref(),
    )
    .await;
}
