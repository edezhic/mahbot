//! Library crate for mahbot — the module tree shared with the binary (`main.rs`).

#![warn(clippy::pedantic)]
// The analyze tool's one large async block needs query depth 256 (the compiler's own figure); a
// crate-level attribute is its only home. Lower it only with a restructure of that block.
#![recursion_limit = "256"]
#![allow(
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    // `assert!(x.is_empty())` reads better; the lint's rewrite spells out `[] as [T; 0]`.
    clippy::assert_is_empty
)]

// One agent's work loop, tool rounds, role metadata and running-agent registry.
pub mod agent;
// Automations that outlive the process, and who is told when one fires.
pub mod automations;
// Admin-defined custom roles: the record, its validation, its tool subset.
pub(crate) mod custom_role;
// The durable rows behind async work, boot recovery and the shutdown drain.
pub mod jobs;
// Branch lifecycle for custom roles and worker branches.
pub(crate) mod launch;
// The durable launch record (`launches` table): the single home of a launch's facts.
pub(crate) mod launch_record;
// The `dispatch` extract schema: the answer returns as JSON matching it.
pub(crate) mod extract;
// `mahbot ask`: one conversation, one answer, from the command line.
pub(crate) mod ask;

// Where parallel participants' answers are merged into one verdict.
pub(crate) mod consensus;
// Tickets from backlog to done: claim, dispatch, bounce handling, pause, and the notice that tells
// a Manager why a stage's technical death stopped it.
pub mod pipeline;

// Git wrappers and diff parsing for the worktree checks, the dashboard and nightly runs; failed
// pull/push/destination probes classified.
pub(crate) mod git;
// Conversation persistence: the in-memory session, its store, the transcript snapshots.
pub mod session;
// The account row, its channel bindings, and the per-channel policy for a binding.
pub mod users;
// The recursive walk of a personal workspace's `notes/` files, shared by the context listing and
// the nightly inventory trigger.
pub(crate) mod personal_notes;
// Per-workspace draft plans folders shared by the admin Assistant and each workspace's Manager.
pub mod plans;
// Workspace records, discovery and analysis, and the editor's open tabs.
pub mod workspace;
// The per-workspace profile: who staffs the staffable stages, what verification judges by.
pub(crate) mod workspace_profile;
// Why a run stopped, and the one place a run's stop is owned.
pub(crate) mod stop;
// Which agent the product is talking to: one type, one formatter, one parse.
pub(crate) mod address;
// What became of a piece of work handed to an agent: the one outcome vocabulary.
pub(crate) mod outcome;
// What one agent invocation works for: its ticket, round, run, launch, chain step or plain turn.
pub(crate) mod work_unit;
// The per-workspace file index shared by search, read, edit and the Git page.
pub mod workspace_index;

// Every agent-callable tool.
pub mod tools;

// The one converter every document read passes through: the engine's reading in the tool answer's
// shape.
pub(crate) mod document;

// The staging root one inbound message's files live under, and the only place they may be touched.
pub mod staging;

// The product's own ffmpeg and ffprobe, never the owner's copy: probing, frames, conversion for the
// recogniser.
pub mod ffmpeg;
// What a video or recording says: frames as pictures of four, a timestamped transcript, sound
// labels, one timeline.
pub(crate) mod media;
// HyperFrames, the HTML renderer: installed by the managed bun, run with its own browser.
pub mod hyperframes;
// PhotoCraft, the vendor's headless image editor: the managed copy and the chain runner.
pub mod photocraft;

// A standalone benchmark for OpenRouter models, run outside the product.
pub mod bench_openrouter;
// Model providers: the OpenAI-compatible client, reasoning replay, error classes, and provider
// selection (the per-model priority list pinned per conversation).
pub mod providers;
// The single retry authority for LLM calls: attempt schedules and backoff.
pub(crate) mod retry;

// The message plane: the `Channel` trait and its services, the product's answers, the lifecycle and
// composition root that name a transport, the transports, and the middle that carries a message.
pub mod channels;
// The intake ledger: a durable record of what a channel's inbound stream handed over, addressed by
// channel name.
pub(crate) mod intake_ledger;
// The self-hosted Telegram Bot API server: a service a transport is served from, with its own
// release stream, supervisor and migration journal.
pub mod telegram_bot_api;

// The `config_kv` and model-routing rows in the domain store.
pub mod config_db;
// All persistence: the Turso layer, schema catalog, change capture and the debug surface.
pub mod db;
// How long each by-product class lives, and the paced sweep that removes it.
pub mod log_retention;
// The logs store: tracing installation, the batched writer and the GUI's live log feed.
pub mod logs;
// The MCP client: connections to Model Context Protocol servers as tools.
pub mod mcp;
// Two row families — one per tool call, one per LLM request.
pub(crate) mod stats;
// Fire-and-forget rows about the product's own work, drained by their own task.
pub(crate) mod telemetry;
// Permanent per-day aggregates of LLM tokens and paid media output.
pub(crate) mod usage;

// The product's artwork, and every surface outside the window that needs it.
pub mod app_icon;
// Spawning chrome-use and keeping its envelope, forms and action registry in one place.
pub(crate) mod chrome;
// Every page and widget of the dashboard, plus the iced application entry.
pub mod gui;
// What a fresh install is walked through before it is usable.
pub(crate) mod onboarding;
// The one setup path: the terminal command's credentials, bot token and owner, in one run.
pub(crate) mod setup;
// The product's settings, changeable without a window: one surface behind the config tool and the
// command line.
pub(crate) mod settings;
// A broadcast that tells the dashboard an in-memory registry changed.
pub(crate) mod runtime_events;
// The macOS menu bar / Windows notification area icon, its click and quit menu.
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub mod tray;
// The ways into the window from outside it — the tray, a second launch — and the product's one
// in-app quit.
pub mod window_requests;

// The operation channel a `mahbot` command line carries into the live instance.
pub mod cli;
// Loading and substitution for the embedded prompt assets.
pub(crate) mod prompt;

// The microphone-to-meaning stack: capture, the voice pipeline, the wake word, the audio output.
pub mod audio;
// The product's own speech engines: recognition, spoken replies, and the model set both read.
pub(crate) mod speech;
// The `mahbot audio` command line: a recording into text, text into a spoken file.
pub(crate) mod audio_cli;

// Handing the terminal back; what the service prints goes to `trace.log`.
pub mod detach;
// How the process comes up: one ordering for every store open.
pub mod boot;
// Whether the service runs with a window.
pub mod service;
// The guarded background tasks: which of them are running, stopped or failed.
pub mod services;
// Defaults, persisted overrides, model routing and the process-global handle.
pub mod config;
// The low-disk notice, raised when free space on the temp volume falls below 5%.
pub mod disk_notice;
// A guest assistant's report of a capability its user needed and the guest toolset lacks.
pub(crate) mod guest_report;
// The nightly memory inventory: an assistant whose memory or notes pass the tidy trigger is asked
// to review and organise them.
pub mod memory_inventory;
// MahBot's own macOS privacy identity: its grants belong to the product, not its launcher.
#[cfg(target_os = "macos")]
pub mod macos_identity;
// Asking the OS not to throttle a daemon whose window is never visible.
pub mod power;
// Start at login: the product's own registration with the operating system.
pub mod autostart;
// Downloading, verifying and swapping in a new version, under the instance lock.
pub mod self_update;
// The owner's own shell environment, re-read in the background.
pub mod shell_env;
// Windows: refusing termination of the running service to the ordinary context.
pub mod process_guard;
// Shutdown and drain: the token, the signal sources and the two-request protocol.
pub mod shutdown;
// The record of a panic: message, place and thread, as one event of the trace file.
pub mod panic_record;
// The record of the product's own life and deaths: one append-only file under the storage root.
pub mod trace;
// Ownership of the daemon's private temp directory, from creation to cleanup.
pub mod temp;
// Who is at the computer right now: the machine-wide active/absent state and its input reader.
pub(crate) mod user_activity;

// The cancel behind a research round, confined to the caller's own runs.
// Stopping a research run on request, and settling runs cancelled earlier.
pub(crate) mod cancel;
// The single release point for a research run's folders, archive and command dump.
pub mod media_sweep;
pub mod research_cleanup;

// Shared helpers: HTTP and TLS, locking, paths, managed binaries, media markers, fixtures.
pub mod util;

/// Hidden grep-engine entry, dispatched from `main()` before the instance lock; the shell tool's
/// grep interception rewrites served invocations to this subcommand of the current binary.
pub use tools::shell::grep_engine::run_engine as run_grep_engine;

/// `mahbot audio` entry, dispatched before the instance lock: neither operation needs the product.
pub use audio_cli::run as run_audio_cli;

/// `mahbot chrome` entry, dispatched before the instance lock.
pub use chrome::cli::run_cli as run_chrome_cli;

/// The speech model integrity check, run once per start in the background.
pub use speech::verify_models_once as verify_speech_models_once;

/// The recognition model set's background fetch, run at every start.
pub use speech::prefetch_recognition as prefetch_speech_models;

/// The speech engine idle release, run as a background task.
pub use speech::run_idle_release as run_speech_idle_release;

/// Pins the speech engines' transcription switches, before any thread exists.
pub use speech::pin_environment as pin_speech_environment;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio::sync::broadcast;

use crate::session::Session;

/// Discovered diagnostic commands; `None` means the tooling was not detected.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub(crate) struct DiagnosticsCommands {
    pub format: Option<String>,
    pub format_check: Option<String>,
    pub lint: Option<String>,
    pub lint_fix: Option<String>,
    pub type_check: Option<String>,
    pub build: Option<String>,
    pub unit_test: Option<String>,
}

impl DiagnosticsCommands {
    /// Must match the array length in [`Self::commands`].
    pub const COMMAND_COUNT: usize = 7;

    /// Label of the `unit-test` slot, spelled once so the label list and [`Self::commands`] cannot
    /// drift.
    pub(crate) const UNIT_TEST_LABEL: &str = "unit-test";

    pub const COMMAND_LABELS: [&str; Self::COMMAND_COUNT] = [
        "format",
        "format-check",
        "lint-fix",
        "lint",
        "type-check",
        "build",
        Self::UNIT_TEST_LABEL,
    ];

    /// Ordered iterator of (label, command) pairs; `None` entries are undiscovered and skipped.
    #[must_use]
    pub fn commands(&self) -> [(&'static str, Option<&str>); Self::COMMAND_COUNT] {
        let commands = [
            self.format.as_deref(),
            self.format_check.as_deref(),
            self.lint_fix.as_deref(),
            self.lint.as_deref(),
            self.type_check.as_deref(),
            self.build.as_deref(),
            self.unit_test.as_deref(),
        ];
        std::array::from_fn(|i| (Self::COMMAND_LABELS[i], commands[i]))
    }

    /// Build from an array of edit buffers (same ordering as [`Self::commands`]); empty strings
    /// become `None`.
    #[must_use]
    pub fn from_buffers(buffers: &[String; Self::COMMAND_COUNT]) -> Self {
        Self {
            format: crate::util::none_if_empty(&buffers[0]),
            format_check: crate::util::none_if_empty(&buffers[1]),
            lint_fix: crate::util::none_if_empty(&buffers[2]),
            lint: crate::util::none_if_empty(&buffers[3]),
            type_check: crate::util::none_if_empty(&buffers[4]),
            build: crate::util::none_if_empty(&buffers[5]),
            unit_test: crate::util::none_if_empty(&buffers[6]),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.commands().iter().all(|(_, cmd)| cmd.is_none())
    }
}

/// Lifecycle status of a workspace, mirroring the `status` column; string conversion happens at the
/// DB boundary only.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Default, strum::Display, strum::EnumString,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum WorkspaceStatus {
    /// Added but discovery has not started.
    #[default]
    Pending,
    Analyzing,
    /// Discovery completed — the workspace is operational.
    Ready,
    /// Discovery failed — the workspace cannot be used.
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct Workspace {
    pub name: String,
    pub path: String,
    pub status: WorkspaceStatus,
    /// Gates the maintainer loop: disabling it cancels a running maintainer, where [`Self::paused`]
    /// is cooperative.
    pub maintenance_enabled: bool,
    /// A strict freeze: no stage advances and every round stops at its next LLM round boundary
    /// until manual resume (nothing in flight is cancelled). Set on technical failures and by a
    /// `mahbot paused` launch. The Manager's triage is exempt so the notice explaining the pause
    /// still lands. Reading outside a ticket — a discovery pass, a research round — is outside it:
    /// the workspace's `status`, not this flag, holds the pipeline out until the first discovery
    /// has run.
    pub paused: bool,
    /// RFC 3339 timestamp of the last completed maintainer run; `None` means never.
    pub maintainer_last_run_at: Option<String>,
    /// JSON blob of discovered dev commands; `None` before the first discovery run.
    pub diagnostics: Option<String>,
    /// The git HEAD captured after the last successful discovery, read by the nightly re-analysis
    /// check.
    pub last_analyzed_commit: Option<String>,
    /// Whether the owner has accepted this workspace's profile. An unconfirmed profile stops the
    /// pipeline; the migration confirms every pre-existing workspace.
    pub profile_confirmed: bool,
    /// The profile fields the owner customised, as JSON; `None` follows every default.
    pub profile: Option<String>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            name: String::default(),
            path: String::default(),
            status: WorkspaceStatus::Pending,
            maintenance_enabled: bool::default(),
            paused: bool::default(),
            maintainer_last_run_at: Option::default(),
            diagnostics: Option::default(),
            last_analyzed_commit: Option::default(),
            profile_confirmed: bool::default(),
            profile: Option::default(),
        }
    }
}

impl Workspace {
    /// The only gate for fresh maintainer runs, in minutes.
    pub const MAINTAINER_DEBOUNCE_MINS: i64 = 5;

    #[must_use]
    pub fn as_path(&self) -> &Path {
        Path::new(&self.path)
    }

    /// A minimal workspace from a filesystem path, named after its last component; also the
    /// not-found fallback.
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        let stored = stored_workspace_path(path);
        Self {
            name: last_path_component(&stored),
            path: stored.to_string_lossy().to_string(),
            ..Default::default()
        }
    }

    #[must_use]
    pub fn display_name(&self) -> String {
        last_path_component(self.as_path())
    }

    /// A per-run workspace (research roots, the temp cleaner, delegation rounds): no `workspaces`
    /// row, and `name` is the search-engine registry key.
    #[must_use]
    pub fn ephemeral_run(name: &str, path: &Path) -> Self {
        Self {
            name: name.to_string(),
            path: stored_workspace_path(path).to_string_lossy().to_string(),
            ..Default::default()
        }
    }
}

/// The path a [`Workspace`] built from a filesystem path stores: canonicalized so containment
/// survives a symlinked base (`/tmp` → `/private/tmp`), or the raw path when it does not exist yet.
pub(crate) fn stored_workspace_path(path: &Path) -> PathBuf {
    crate::util::with_block_in_place(|| {
        std::fs::canonicalize(path).map_or_else(
            |_| path.to_path_buf(),
            |canonical| crate::util::strip_verbatim_prefix(&canonical),
        )
    })
}

fn last_path_component(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

const NANOID_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";

#[must_use]
fn generate_nanoid(length: usize) -> String {
    (0..length)
        .map(|_| {
            let idx = (rand::random::<u8>() % 64) as usize;
            NANOID_ALPHABET[idx] as char
        })
        .collect()
}

/// A 10-char NanoID, ~60 bits entropy.
#[must_use]
pub fn generate_id() -> String {
    generate_nanoid(10)
}

/// A 6-char NanoID (~36 bits), disambiguating retry cycles in parallel dispatches.
#[must_use]
pub(crate) fn generate_suffix() -> String {
    generate_nanoid(6)
}

/// Whether `s` has the shape [`generate_suffix`] produces, so an id family can tell its generated
/// segment from a hand-written one. A shape test, not a validity check.
#[must_use]
pub(crate) fn is_generated_suffix(s: &str) -> bool {
    s.len() == 6 && s.bytes().all(|b| NANOID_ALPHABET.contains(&b))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatDirection {
    User,
    Agent,
    Divider,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ChatEvent {
    Message {
        message_id: String,
        user_name: String,
        content: String,
        direction: ChatDirection,
        timestamp: String,
        channel: String,
        agent_role: Option<String>,
        workspace: String,
        /// Optional ID the GUI sender generated, so the Home page can replace its optimistic
        /// message.
        optimistic_id: Option<String>,
        #[serde(default)]
        reply_reference: Option<crate::channels::ReplyReference>,
    },
    Typing {
        user_name: String,
        is_typing: bool,
        workspace: String,
    },
}

/// Global broadcast for live chat events in the GUI; capacity 256 keeps `Lagged` errors out of
/// burst scenarios.
pub static CHAT_BROADCAST: OnceLock<broadcast::Sender<ChatEvent>> = OnceLock::new();

/// Global sender for the pipeline message channel, set by `init_message_pipeline`.
pub static MESSAGE_TX: OnceLock<tokio::sync::mpsc::Sender<channels::ChannelMessage>> =
    OnceLock::new();

/// Global sender for GUI-to-channel messages, drained by `GuiChannel::listen()` into the pipeline.
pub static GUI_MESSAGE_TX: OnceLock<tokio::sync::mpsc::UnboundedSender<channels::ChannelMessage>> =
    OnceLock::new();

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Serialize,
    Deserialize,
    strum::Display,
    strum::EnumIter,
    strum::IntoStaticStr,
)]
#[strum(serialize_all = "lowercase")]
pub enum Role {
    Manager,
    Engineer,
    Analyst,
    Worker,
    Qa,
    Reviewer,
    Discovery,
    Maintainer,
    Sanitation,
    Assistant,
    Custom,
}

/// The conversation that asked for a launch's answer: a reference to the asking launch or
/// conversation, never a nested copy of its launch snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asker {
    /// Durable id of the asking branch's launch record, when the asker is a launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launch_id: Option<String>,
    /// The asking conversation's address.
    pub agent_id: String,
    /// The role the asking conversation runs as.
    pub role: Role,
    /// The custom role name when the asker is a custom-role branch.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// The named branch identifier, when it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    /// The folder the asking conversation works in.
    pub workspace: String,
}

impl Asker {
    /// The reference to `launch` as an asker working in `workspace`.
    #[must_use]
    pub(crate) fn of(launch: &Launch, workspace: impl Into<String>) -> Self {
        Self {
            launch_id: launch.id.clone(),
            agent_id: launch.agent_id.clone(),
            role: launch.role,
            name: launch.name.clone(),
            identifier: launch.identifier.clone(),
            workspace: workspace.into(),
        }
    }
}

/// One durable launch: a dispatch's facts as they stood at launch. The `launches` table
/// ([`crate::launch_record`]) is its single home — no pending envelope, job row or session
/// metadata keeps a copy. The role's definition is the snapshot here, so a later edit takes effect
/// only on the next launch.
#[derive(Debug, Clone)]
pub struct Launch {
    /// The durable record id (`launches.id`); `None` for an in-memory role snapshot that is not a
    /// durable launch (a staffed stage or a not-yet-handed-over launch).
    pub id: Option<String>,
    /// `custom` for an administrator-defined role, `worker` for a worker branch, or the built-in
    /// role of a plain dispatch.
    pub role: Role,
    pub name: String,
    /// The branch this launch continues; `None` for the record's default branch or a one-off run.
    pub identifier: Option<String>,
    /// The authorial prompt text, taken at launch; empty for a worker branch.
    pub prompt: String,
    /// The chosen subset of the admin Assistant's tools and custom-tool scripts
    /// (`custom:<script>`), taken at launch.
    pub tools: Vec<String>,
    /// The destination address (`role_{name}:{id}`, `rolerun_{name}:{suffix}`, `worker_{branch}` or
    /// a built-in session address).
    pub agent_id: String,
    /// Who receives the answer, as a reference to the asking launch or conversation.
    pub reply_to: Option<Box<Asker>>,
    /// The chain this launch is a step of: the remaining steps and the final recipient, so a
    /// restart resumes it. `None` for an ordinary launch.
    pub chain: Option<Box<crate::launch::Chain>>,
    /// The JSON schema this launch's answer must come back as ([`crate::extract`]); cleared once
    /// its answer is delivered.
    pub extract: Option<crate::extract::Extract>,
    /// Context at launch, recorded with the snapshot for the role.
    pub workspace_name: String,
    pub user_name: String,
    pub channel: String,
    /// Delivered nowhere: no notice, no turn, no failure.
    pub suppressed: bool,
}

impl Launch {
    /// A delegation's view of this launch: the step's chain, extract schema and suppression stay
    /// with the launch itself.
    #[must_use]
    pub(crate) fn delegation_snapshot(&self) -> Self {
        let mut launch = self.clone();
        launch.chain = None;
        launch.extract = None;
        launch.suppressed = false;
        launch
    }

    /// The custom role's own name when this launch runs a custom role.
    #[must_use]
    pub(crate) fn custom_role_name(&self) -> Option<&str> {
        (self.role == Role::Custom && !self.name.is_empty()).then_some(self.name.as_str())
    }
}

impl Role {
    /// The role a dispatched round belongs to: the launch's own, whatever the tool's construction
    /// role was — the job row and result envelope must say so.
    #[must_use]
    pub(crate) fn for_launch(self, launch: Option<&Launch>) -> Self {
        launch.map_or(self, |launch| launch.role)
    }

    /// The owner's own assistant: the one role whose toolset, with admin rights, holds `agents` and
    /// its `for`/`extract` arguments. [`crate::tools::send`] and [`Self::tools`] both ask this.
    #[must_use]
    pub(crate) fn is_owner_assistant(self) -> bool {
        self == Role::Assistant
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ToolCallRecord {
    pub tool_name: String,
    pub arguments: String,
    pub duration_ms: i64,
    pub success: bool,
    pub error_message: Option<String>,
}

/// How a failed agent run was classified at failure time, so a later process-global stop cannot
/// reclassify it.
#[derive(Clone, Copy)]
pub(crate) enum RunFailure {
    /// A genuine technical failure (the pipeline reset/discard path).
    Technical,
}

pub struct Agent {
    /// Session persistence key, also the registry agent ID: `{user}_{ws_name}_{role}`, or a fresh
    /// NanoID for sub-agents and ticket handlers.
    #[expect(clippy::struct_field_names)]
    pub(crate) agent_id: String,
    role: Role,
    /// Keyed by `self.agent_id`.
    pub(crate) session: Session,
    workspace: Arc<crate::Workspace>,
    tools: Vec<Box<dyn crate::Tool>>,
    chrome_sessions: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    /// Cached tool specs — computed once from `tools` at construction time.
    pub(crate) tool_specs: Vec<ToolSpec>,
    /// Everything that can stop this run — the cancel and the workspace pause — owned here and
    /// shared with the registry. See [`crate::stop::Stop`].
    pub(crate) stop: Arc<crate::stop::Stop>,
    /// What this invocation works for: the one descriptor the session, prompt, registry card, log
    /// columns and tool attribution read.
    pub(crate) work: crate::work_unit::WorkUnit,
    /// Generation counter from the registry, for safe deregistration in [`Drop`]; 0 means
    /// unregistered.
    generation: u64,
    /// Per-call tool stats, enqueued for the log store on [`Agent::finalize_session`] — silently
    /// lost if the agent is dropped first.
    tool_stats: std::sync::Mutex<Vec<crate::ToolCallRecord>>,
    /// The user who triggered this run — tools route async sub-agent results back through it.
    pub(crate) user_name: String,
    /// The channel origin (gui, voice, cli, or a transport's name) of the triggering message.
    pub(crate) channel: String,
    /// The provider this run's model calls are pinned to; see [`crate::providers::selection`].
    pub(crate) provider: crate::providers::selection::ProviderSelection,
    /// Mid-work messages (e.g. ticket comments), drained before each LLM call and injected into the
    /// session history.
    pub(crate) incoming_rx:
        Option<tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>>,
    /// The conversation's note inbox: a note pushed here by the router is injected before the next
    /// model call, exactly like a ticket comment. `None` for a run whose registration carries its
    /// own inbox ([`Self::incoming_rx`]).
    pub(crate) note_inbox: Option<std::sync::Arc<crate::agent::message_router::NoteInbox>>,
    /// Round-fixed timestamp for the first user message, so parallel members send byte-identical
    /// task messages.
    pub(crate) round_ts: Option<String>,
    /// Leader-stagger signal, fired after the first LLM call (or when the leader bails at the phase
    /// gate); `None` for non-leader members.
    pub(crate) first_call_notify: Option<std::sync::Arc<tokio::sync::Notify>>,
    /// Raw failure detail from the last run; `None` on success or cancellation.
    pub(crate) failure: Option<String>,
    /// Typed provider failure classification, set with [`Self::failure`]; discovery reads it to
    /// tell provider failures (back to Pending) from genuine ones (Failed).
    pub(crate) failure_class: Option<crate::retry::FailureClass>,
    /// The attempts the failing call made before giving up, set with [`Self::failure_class`].
    pub(crate) failure_attempts: Option<usize>,
    /// The classification captured at failure time, never re-derived.
    pub(crate) run_failure: Option<RunFailure>,
    /// Whether the turn ended via a successful `sleep` call.
    pub(crate) sleep_ended: bool,
    /// Whether this turn's user message was recorded. The personal-workspace change report rides
    /// that message, so a turn that recorded none must not advance the folder's baseline.
    pub(crate) turn_recorded: bool,
    /// The turn settled previously dangling tool results — the trail a resume is recovered from.
    pub(crate) settled_tool_results: bool,
    /// The consumer loop's sink for an answer delivered mid-turn, before the turn continues with
    /// messages that arrived while it was being generated.
    pub(crate) answer_tx:
        Option<tokio::sync::mpsc::UnboundedSender<crate::agent::message_router::TurnAnswer>>,
    /// Every pending-envelope record this turn drained mid-turn (all of them, for confirmation).
    pub(crate) turn_records: Vec<crate::agent::message_router::TurnRecord>,
    /// The drained records not yet covered by a delivered answer.
    pub(crate) unanswered_records: Vec<crate::agent::message_router::TurnRecord>,
    /// The first answer of a direct (sinkless) turn that continued for pending messages, returned
    /// when the turn finally ends so the generated answer is not discarded.
    pub(crate) retained_answer: Option<String>,
    /// Workspace roots of the messages this turn drained itself (notes, ticket comments, awaited
    /// results), so their media markers resolve from their own origins.
    pub(crate) file_roots: Vec<std::path::PathBuf>,
    /// Background shell sessions (Full shell roles only), force-killed on teardown ([`Drop`]).
    background_sessions: std::sync::Arc<crate::tools::shell::BackgroundSessions>,
}

/// Result of a single verification pass (code reviewer or functional tester).
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Verdict {
    /// Quality score from 0 (worst) to 10 (best).
    #[serde(deserialize_with = "de_verdict_score")]
    pub score: u8,
    #[serde(rename = "issues")]
    pub issues_detected: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum IssueGrade {
    Minor,
    Major,
    Blocker,
}

impl IssueGrade {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minor => "minor",
            Self::Major => "major",
            Self::Blocker => "blocker",
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct AnalysisIssue {
    pub text: String,
    pub grade: IssueGrade,
}

/// Score-less analysis verdict: individually-graded issues, minor/major/blocker.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct AnalysisVerdict {
    #[serde(rename = "issues")]
    pub issues_detected: Vec<AnalysisIssue>,
}

/// Whether an aggregated blocker hinders the main implementation path; the human label is emitted
/// at render time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BlockerKind {
    MainPathBlocker,
    RiskEdgeCase,
}

/// Severity of an aggregated blocker. `Ord` uses declaration order so the merge can take the max.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum BlockerSeverity {
    Low,
    Medium,
    High,
    Critical,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct BlockerVerificationItem {
    pub index: usize,
    pub kind: BlockerKind,
    pub severity: BlockerSeverity,
    pub impact: String,
    pub reasoning: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct BlockerVerificationVerdict {
    pub verdicts: Vec<BlockerVerificationItem>,
}

/// Deserialize a verdict score, self-healing common model emissions:
/// - [0,10] passes through, fractional values floor (8.5 → 8);
/// - [11,100] divides by 10 then floors (85 → 8);
/// - integers 101–255 pass through so downstream validation still classifies them out of range;
/// - everything else, the float spellings of that band included, fails closed.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn de_verdict_score<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let value = serde_json::Value::deserialize(deserializer)?;
    let Some(n) = value.as_number() else {
        return Err(D::Error::custom("verdict score must be a number"));
    };
    let f = n
        .as_f64()
        .ok_or_else(|| D::Error::custom("verdict score out of accepted ranges"))?;
    if (0.0..=10.0).contains(&f) {
        Ok(f.floor() as u8)
    } else if (11.0..=100.0).contains(&f) {
        Ok((f / 10.0).floor() as u8)
    } else if (101.0..=255.0).contains(&f) && n.is_i64() {
        // Out-of-range integers pass through for failure-class stability; floats fail closed.
        Ok(f as u8)
    } else {
        Err(D::Error::custom("verdict score out of accepted ranges"))
    }
}

#[cfg(test)]
mod verdict_score_tests {
    use super::*;

    #[test]
    fn verdict_score_accepts_native_and_percent_bands() {
        struct Case {
            json: &'static str,
            expected: Option<u8>,
        }
        let cases = [
            Case {
                json: r#"{"score": 8, "issues": []}"#,
                expected: Some(8),
            },
            Case {
                json: r#"{"score": 10, "issues": []}"#,
                expected: Some(10),
            },
            Case {
                json: r#"{"score": 8.5, "issues": []}"#,
                expected: Some(8),
            },
            Case {
                json: r#"{"score": 10.0, "issues": []}"#,
                expected: Some(10),
            },
            Case {
                json: r#"{"score": 85, "issues": []}"#,
                expected: Some(8),
            },
            Case {
                json: r#"{"score": 11, "issues": []}"#,
                expected: Some(1),
            },
            Case {
                json: r#"{"score": 100, "issues": []}"#,
                expected: Some(10),
            },
            Case {
                json: r#"{"score": 85.5, "issues": []}"#,
                expected: Some(8),
            },
            Case {
                json: r#"{"score": 101, "issues": []}"#,
                expected: Some(101),
            },
            Case {
                json: r#"{"score": 255, "issues": []}"#,
                expected: Some(255),
            },
            Case {
                json: r#"{"score": 101.0, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": 255.0, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": 10.5, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": 10.9, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": -1, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": -1.0, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": 100.5, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": 300, "issues": []}"#,
                expected: None,
            },
            Case {
                json: r#"{"score": "high", "issues": []}"#,
                expected: None,
            },
        ];
        for case in &cases {
            let parsed = serde_json::from_str::<Verdict>(case.json);
            match case.expected {
                Some(score) => assert_eq!(
                    parsed.expect("must deserialize").score,
                    score,
                    "case: {}",
                    case.json
                ),
                None => assert!(parsed.is_err(), "must fail closed: {}", case.json),
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct SanitationVerdict {
    pub pass: bool,
    #[serde(default)]
    pub garbage_files: Vec<String>,
    pub rationale: String,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct EngineerSummary {
    #[serde(default)]
    pub items: Vec<String>,
    #[serde(default)]
    pub reported: Vec<String>,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    /// The tool's standing description: how to use it, why, and one clause about its return shape.
    /// Per-action nuance belongs in `src/prompt/reference/{name}.md`, which the `reference` tool
    /// serves on demand; the description ends with the pointer to it:
    ///
    /// ```text
    /// Full detail: `reference` `{"tool": "<name>"}`.
    /// ```
    ///
    /// The default loads `src/prompt/tool/{name}.md` from the embedded assets and appends that
    /// pointer; a tool composing its own description does the same through
    /// `tools::tool_reference::standing`, except one that carries its own `reference` action and
    /// points at that instead.
    fn description(&self) -> String {
        crate::tools::tool_reference::standing(
            self.name(),
            &crate::prompt::load_prompt(&format!("tool/{}.md", self.name())),
        )
    }
    fn parameters_schema(&self) -> serde_json::Value;
    async fn execute(
        &self,
        ws: &crate::Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String>;

    /// The tool's answer to one operation, with the flag a frontend reads when a partly carried-out
    /// operation must count as a failure.
    async fn execute_answer(
        &self,
        ws: &crate::Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<crate::tools::ToolAnswer> {
        Ok(crate::tools::ToolAnswer {
            text: self.execute(ws, args).await?,
            partial: false,
        })
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name().to_string(),
            description: self.description(),
            parameters: self.parameters_schema(),
        }
    }

    /// Whether a SUCCESSFUL execution ends the run after the current tool round (the `sleep` tool).
    fn ends_turn_on_success(&self) -> bool {
        false
    }

    /// Whether the tool is advertised to the model right now; a tool behind an external service
    /// hides itself while it is down. Read once at agent construction — deliberate, since agents
    /// are short-lived per run and re-checking per turn would add latency.
    fn is_advertised(&self) -> bool {
        true
    }

    /// Whether this tool can run outside an agent turn — as an automation's check, with no
    /// conversation or agent identity behind the call. A tool that reads the turn's identity or
    /// acts through its channel says `false`, so arming it as a trigger is refused.
    fn runs_as_a_check(&self) -> bool {
        true
    }

    /// The prefix wrapping a generated file path in the response, e.g. `"[IMAGE:"`; the full marker
    /// `"{prefix}path]"` is built by `format_media_result`.
    fn media_marker(&self) -> Option<&'static str> {
        None
    }

    /// The arguments a finished call may be recorded with when it carries a credential; `None`
    /// records the call as it was made.
    fn recorded_arguments(&self, _args: &serde_json::Value) -> Option<serde_json::Value> {
        None
    }

    /// Format the media output marker `[TYPE:path]`, the one shape
    /// [`crate::channels::MEDIA_MARKER_RE`] parses.
    fn format_media_result(&self, output_path: &Path) -> String {
        let marker_prefix = self
            .media_marker()
            .expect("media tool must define a media marker");
        format!("{marker_prefix}{}]", output_path.to_string_lossy())
    }

    /// Whether tool output must bypass the default ~5 KB truncation.
    fn preserve_full_output(&self) -> bool {
        false
    }

    /// Format tool results for the conversation history. The default is head+tail truncation via
    /// [`crate::util::truncate_tool_output`]; override to summarize more smartly. A tool whose
    /// every answer must stay whole says so with [`Tool::preserve_full_output`]; one answer that
    /// must not be cut — a media timeline — with [`crate::tools::ToolOutput::preserve_text`].
    fn format_output(&self, output: &str) -> String {
        if self.preserve_full_output() {
            output.to_string()
        } else {
            crate::util::truncate_tool_output(output)
        }
    }

    /// The image payload injected as a synthetic User-role message after this tool's result, so a
    /// vision-capable model sees an on-disk image natively. Safety: the path must pass the same
    /// workspace-boundary validation as [`Tool::execute`] — an arbitrary `[IMAGE:/path]` reference
    /// embedded in model text is never resolved here.
    async fn image_payload(
        &self,
        _ws: &crate::Workspace,
        _args: &serde_json::Value,
    ) -> Option<crate::tools::ImagePayload> {
        None
    }

    /// Execute this tool and return its text with any images it produced — the agent loop's single
    /// entry point for a tool call.
    async fn execute_with_payloads(
        &self,
        ws: &crate::Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<crate::tools::ToolOutput> {
        let text = self.execute(ws, args.clone()).await?;
        Ok(crate::tools::with_image_payload(self, text, ws, &args).await)
    }
}

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Hash,
    Serialize,
    Deserialize,
    strum::Display,
    strum::EnumString,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "lowercase")]
pub(crate) enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    /// Identifies the turn this message was persisted in; shared by every row of one turn.
    #[serde(default, skip_serializing)]
    pub turn_id: Option<String>,
    /// The pending envelope row that produced this message, when one did.
    #[serde(default, skip_serializing)]
    pub pending_job_id: Option<String>,
    /// The phase `jobs.id` a pipeline stage round's task message belongs to.
    #[serde(default, skip_serializing)]
    pub round_job_id: Option<String>,
    /// The message is an agent note: it joins a turn but owns none of its answer or delivery.
    #[serde(default, skip_serializing)]
    pub note: bool,
}

impl ChatMessage {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            turn_id: None,
            pending_job_id: None,
            round_job_id: None,
            note: false,
        }
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            turn_id: None,
            pending_job_id: None,
            round_job_id: None,
            note: false,
        }
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            turn_id: None,
            pending_job_id: None,
            round_job_id: None,
            note: false,
        }
    }

    #[must_use]
    pub fn tool_result(tool_call_id: &str, content: &str) -> Self {
        let payload = ToolResultPayload {
            tool_call_id: tool_call_id.to_string(),
            content: content.to_string(),
        };
        Self {
            role: ChatRole::Tool,
            content: serde_json::to_string(&payload)
                .expect("ToolResultPayload is always serializable"),
            turn_id: None,
            pending_job_id: None,
            round_job_id: None,
            note: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// The payload of a tool-result message, shared by its writer and reader so the field names cannot
/// drift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ToolResultPayload {
    pub tool_call_id: String,
    pub content: String,
}

#[expect(clippy::struct_field_names)]
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Reasoning {
    pub reasoning: Option<String>,
    pub reasoning_content: Option<String>,
    pub reasoning_details: Option<serde_json::Value>,
}

impl Reasoning {
    #[must_use]
    pub fn from_optional_parts(
        reasoning: Option<String>,
        reasoning_content: Option<String>,
        reasoning_details: Option<serde_json::Value>,
    ) -> Option<Self> {
        let details = reasoning_details.filter(|v| !v.is_null());
        let this = Self {
            reasoning,
            reasoning_content,
            reasoning_details: details,
        };
        (!this.is_empty()).then_some(this)
    }

    #[must_use]
    const fn is_empty(&self) -> bool {
        self.reasoning.is_none()
            && self.reasoning_content.is_none()
            && self.reasoning_details.is_none()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ProviderUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cached_input_tokens: Option<u64>,
    /// Prompt tokens not served from cache (prompt_tokens − cached when the provider reports only
    /// the hit side).
    pub cache_miss_tokens: Option<u64>,
    /// Billed cost from `usage.cost` — the invoice amount (OpenRouter-only).
    pub cost: Option<f64>,
    /// Raw `usage.cost_details` breakdown (reference only).
    pub cost_details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ChatResponse {
    pub text: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<ProviderUsage>,
    pub reasoning: Option<Reasoning>,
    /// `choices[0].finish_reason` from the provider envelope (stop/length/tool_calls/…).
    pub finish_reason: Option<String>,
    /// Serving upstream provider — a top-level OpenRouter field absent from its API reference.
    pub upstream_provider: Option<String>,
    /// Provider `system_fingerprint` (eviction/backend-switch attribution).
    pub system_fingerprint: Option<String>,
}

impl ChatResponse {
    #[must_use]
    pub fn text_or_empty(&self) -> &str {
        self.text.as_deref().unwrap_or("")
    }
}

/// The fallback `max_tokens` when a caller sets none: the *generation* limit (32K output tokens),
/// not the context window.
pub(crate) const DEFAULT_MAX_TOKENS: u32 = 32_000;

/// Operation metadata: per-request LLM stats logging, and the conversation identity a provider may
/// need on the wire. Requests without it are neither logged nor given an identity.
#[derive(Debug, Clone)]
pub(crate) struct ChatRequestMeta {
    /// Purpose tag: "agent", "extraction", "summarize", "consolidate", "research_wrap_up", or the
    /// "*-continuation" tag of a reasoning-only-stop recovery.
    pub purpose: &'static str,
    /// The conversation's own stored identifier — the `session_metadata` key, so it resumes under
    /// the same value. Sent as the OpenCode gateway's `x-opencode-session` header.
    pub agent_id: String,
    /// The diagnostic role token (`custom` for a custom role).
    pub role: String,
    /// The usage-accounting role label when it differs from `role` (a custom role's own name, or
    /// `cli` for a command-line ask extraction).
    pub usage_role: Option<String>,
    /// The account recorded for the Assistant role's usage; empty for every other role.
    pub usage_user: String,
    pub workspace: String,
    pub ticket_id: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ChatRequest {
    /// Conversation to send. A provider must never let a model-controlled token in this text reach
    /// its endpoint — see [`crate::util::control_token`].
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolSpec>>,
    pub model: String,
    /// The chat model slot `model` came from; selects the slot's provider priority list.
    pub slot: crate::config::ModelSlot,
    /// Sent as `max_tokens`; omitted when `None` (provider defaults apply).
    pub max_tokens: Option<u32>,
    /// Sent as `reasoning_effort` (xhigh, high, medium, low, minimal); omitted when `None`.
    pub reasoning_effort: Option<String>,
    /// The single provider this call is pinned to; sent as the `provider` routing block when set.
    pub provider: Option<String>,
    pub meta: Option<ChatRequestMeta>,
}

/// Validator for scoped structured extraction: a rejection is a parse failure inside the retry
/// loop. `Send + Sync` because extraction runs inside `join_all` futures.
pub(crate) type ExtractionValidator<T> = dyn Fn(&T) -> Result<(), String> + Send + Sync;

#[async_trait]
pub(crate) trait Provider: Send + Sync {
    /// Single-attempt chat for the outer retry loops in [`crate::retry`]. Contract:
    ///
    /// - **No provider-internal retries** — one HTTP request; the outer loop is the single retry
    ///   authority.
    /// - **No model control token leaves the process** — every text channel is neutralized at the
    ///   outbound boundary ([`crate::util::control_token`]).
    /// - **The conversation identifies itself** — a provider that demands it sends
    ///   [`ChatRequestMeta::agent_id`]; every request names the product in its `User-Agent`.
    /// - **Idle-timeout semantics** — the 600 s idle timeout
    ///   ([`crate::retry::DEFAULT_IDLE_TIMEOUT`]) bounds the TTFB wait and each body-read chunk
    ///   wait, resetting while data flows; no total request timeout applies.
    /// - On failure the [`ScopedCallError`] carries per-attempt diagnostics for the retry trail.
    async fn chat_scoped(
        &self,
        request: ChatRequest,
    ) -> Result<ChatResponse, crate::providers::ScopedCallError>;

    async fn warmup(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A user-defined or community-built capability, from a `SKILL.md` in `<workspace>/skills/<name>/`
/// (or `.claude/skills/`, `.agents/skills/`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Skill {
    pub name: String,
    pub description: String,
    pub location: PathBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field-order mismatch would silently swap one project command for another in the
    /// diagnostics editor.
    #[test]
    fn commands_and_from_buffers_are_consistent() {
        let original = DiagnosticsCommands {
            format: Some("fmt".into()),
            format_check: Some("fmt-check".into()),
            lint_fix: Some("lint-fix".into()),
            lint: Some("lint".into()),
            type_check: Some("type-check".into()),
            build: Some("build".into()),
            unit_test: Some("test".into()),
        };
        let cmds = original.commands();
        let buffers: [String; DiagnosticsCommands::COMMAND_COUNT] =
            std::array::from_fn(|i| cmds[i].1.unwrap_or("").to_string());
        let restored = DiagnosticsCommands::from_buffers(&buffers);
        assert_eq!(restored.format, original.format);
        assert_eq!(restored.format_check, original.format_check);
        assert_eq!(restored.lint_fix, original.lint_fix);
        assert_eq!(restored.lint, original.lint);
        assert_eq!(restored.type_check, original.type_check);
        assert_eq!(restored.build, original.build);
        assert_eq!(restored.unit_test, original.unit_test);
    }
}
