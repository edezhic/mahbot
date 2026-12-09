//! Library crate for mahbot.
//!
//! The binary (`main.rs`) uses the same module tree. This crate root
//! provides the public API for both the dashboard and background agent dispatch.

#![warn(clippy::pedantic)]
// Computing the layout of one large async block — the analyze tool's executor — exceeds the default
// query depth; the compiler's own diagnostic asks for 256, and a crate-level attribute is the only
// place the setting has a home. Lower it only together with a restructure of that block.
#![recursion_limit = "256"]
#![allow(
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::doc_markdown,
    // `assert!(x.is_empty())` is the clearer form; the lint's rewrite spells the
    // empty value out as `[] as [T; 0]`.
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
// The `extract` schema of `send`: the answer comes back as JSON matching it.
pub(crate) mod extract;
// `mahbot ask`: one conversation, one answer, from the command line.
pub(crate) mod ask;

// Where parallel participants' answers are merged into one verdict.
pub(crate) mod consensus;
// Tickets from backlog to done: claim, dispatch, bounce handling, pause, and the notice that tells
// a workspace's Manager why a stage's technical death stopped it.
pub mod pipeline;

// Git wrappers and diff parsing for the worktree checks, the dashboard and nightly runs, plus the
// classification of a failed pull, push or destination probe.
pub(crate) mod git;
// Conversation persistence: the in-memory session, its store, the transcript snapshots.
pub mod session;
// The account row, its channel bindings and the per-channel policy for what a binding may be.
pub mod users;
// Workspace records, discovery and analysis, and the editor's open tabs.
pub mod workspace;
// The per-workspace profile: who staffs the staffable stages, and what verification judges by.
pub(crate) mod workspace_profile;
// Why a run stopped — one vocabulary — and the one place a run's stop is owned.
pub(crate) mod stop;
// Which agent the product is talking to: one type, one formatter, one parse.
pub(crate) mod address;
// What became of one piece of work handed to an agent: the one outcome vocabulary.
pub(crate) mod outcome;
// What one agent invocation works for: its ticket, round, run, launch, chain step or plain turn.
pub(crate) mod work_unit;
// The per-workspace file index shared by search, read, edit and the Git page.
pub mod workspace_index;

// Every agent-callable tool.
pub mod tools;

// The embedded document kit, its `rules.json` vocabulary and the PDF font.
pub(crate) mod docgen;
// The one converter every document read passes through: OOXML, legacy and PDF.
pub(crate) mod document;
// The CFB reader for pre-OOXML Word, Excel and PowerPoint files.
pub(crate) mod legacy;
// The ZIP-package reader for `.docx`, `.xlsx` and `.pptx` parts.
pub(crate) mod ooxml;
// What a PDF says outside its page text: metadata, annotations, AcroForm fields.
pub(crate) mod pdf_marks;
// The printed shape of a converted document: block headers, unit marks, stories.
pub(crate) mod reader_output;

// The staging root where a surface puts the files one inbound message owns, and the only place the
// product may read, copy and delete on that message's behalf.
pub mod staging;

// The product's own ffmpeg and ffprobe, never the owner's copy: probing, frames, and the
// conversion of a recording to the form the recogniser takes.
pub mod ffmpeg;
// What a video or a recording says: frames as pictures of four, a timestamped transcript, sound
// labels, and the one timeline a model reads them as.
pub(crate) mod media;
// HyperFrames, the HTML renderer: installed by the managed bun, run with its own browser.
pub mod hyperframes;
// PhotoCraft, the vendor's headless image editor: the product's managed copy and the chain
// runner that drives it.
pub mod photocraft;

// A standalone benchmark for OpenRouter models, run outside the product.
pub mod bench_openrouter;
// Model providers: the OpenAI-compatible client, reasoning replay, error classes, and provider
// selection — the per-model priority list the product pins one provider from per conversation.
pub mod providers;
// The single retry authority for LLM calls: attempt schedules and backoff.
pub(crate) mod retry;

// The message plane: the copyable channel interface (the `Channel` trait and the services a
// channel is handed), the product's answers to it, the generic lifecycle that serves a transport by
// name and the one composition root that names one, the transports that implement it, and the
// middle that carries a message between a transport, the stores and the GUI.
pub mod channels;
// The intake ledger: the product's durable record of what a channel's inbound stream handed over,
// addressed by channel name so a second channel calls the same operations.
pub(crate) mod intake_ledger;
// The self-hosted Telegram Bot API server: a product service a transport is served from, with its
// own release stream, supervisor and migration journal. Not part of the channel.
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
// The product's settings, changeable without a window: the one surface behind the config tool and
// the command line.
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

// The microphone-to-meaning stack: capture, the voice command pipeline, the wake word, and the
// machine's audio output.
pub mod audio;
// The product's own speech engines on every platform: recognition, spoken replies, and the
// machine-wide model set both read.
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
// The nightly memory inventory: an assistant whose memory has grown past the tidy trigger is
// asked to organise it, well before the render ceiling starts cutting it.
pub mod memory_inventory;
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
// Who is at the computer right now: the machine-wide active/absent state and its
// input reader.
pub(crate) mod user_activity;

// The cancel action behind the `analyze` tool, confined to the caller's own runs.
pub(crate) mod analyze_cancel;
// Stopping a research run on request, and settling runs cancelled earlier.
pub(crate) mod research_cancel;
// The single release point for a research run's folders, archive and command dump.
pub mod research_cleanup;

// Shared helpers: HTTP and TLS, locking, paths, managed binaries, media markers, fixtures.
pub mod util;

/// Hidden grep-engine subcommand entry (dispatched from `main()` before the
/// instance lock; the shell tool's transparent grep interception rewrites
/// served invocations to this subcommand of the current binary).
pub use tools::shell::grep_engine::run_engine as run_grep_engine;

/// `mahbot audio` subcommand entry (dispatched from `main()` before the instance
/// lock — the speech engine's file-into-text and text-into-file operations,
/// neither of which needs the running product).
pub use audio_cli::run as run_audio_cli;

/// `mahbot chrome` subcommand entry (dispatched from `main()` before the
/// instance lock — browser automation that runs alongside the daemon).
pub use chrome::cli::run_cli as run_chrome_cli;

/// The speech model integrity check, run once per start as a background task.
pub use speech::verify_models_once as verify_speech_models_once;

/// The recognition model set's background fetch, run at every start as a background task.
pub use speech::prefetch_recognition as prefetch_speech_models;

/// The speech engine idle release, run as a background task.
pub use speech::run_idle_release as run_speech_idle_release;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio::sync::broadcast;

use crate::session::Session;

/// Discovered diagnostic commands for a workspace; `None` means the tooling was
/// not detected.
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
    /// Number of command categories (must match the array length in [`Self::commands`]).
    pub const COMMAND_COUNT: usize = 7;

    /// Label of the `unit-test` slot. Spelled once so the label list and [`Self::commands`] cannot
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

    /// Ordered iterator of (label, command) pairs. `None` entries are undiscovered — skipped.
    #[must_use]
    pub fn commands(&self) -> [(&'static str, Option<&str>); Self::COMMAND_COUNT] {
        [
            ("format", self.format.as_deref()),
            ("format-check", self.format_check.as_deref()),
            ("lint-fix", self.lint_fix.as_deref()),
            ("lint", self.lint.as_deref()),
            ("type-check", self.type_check.as_deref()),
            ("build", self.build.as_deref()),
            (Self::UNIT_TEST_LABEL, self.unit_test.as_deref()),
        ]
    }

    /// Build `DiagnosticsCommands` from an array of edit buffers (same ordering as
    /// [`Self::commands`]). Empty strings become `None`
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

/// Lifecycle status of a workspace, mirroring the `status` TEXT column in the
/// workspaces table; conversion to/from strings happens at the DB boundary only.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Serialize, Default, strum::Display, strum::EnumString,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum WorkspaceStatus {
    /// Managed workspace added but discovery has not started.
    #[default]
    Pending,
    Analyzing,
    /// Discovery completed successfully — workspace is operational.
    Ready,
    /// Discovery failed — workspace cannot be used.
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct Workspace {
    pub name: String,
    pub path: String,
    pub status: WorkspaceStatus,
    /// Gates the maintainer loop: disabling maintenance cancels a running maintainer outright,
    /// where [`Self::paused`] is cooperative. Persisted with a `DEFAULT 0` schema default.
    pub maintenance_enabled: bool,
    /// A strict freeze: no pipeline stage advances — including the dispatcher finalizers — and
    /// every round the workspace holds on a ticket stops at its next LLM round boundary until manual
    /// resume (no cancel token is fired, so a round in flight finishes its turn first). Set
    /// automatically on technical failures, and by a `mahbot paused` launch, so queued tickets
    /// aren't claimed and don't cascade; lifted by the normal unpause path. It is wider than the
    /// folder's single-writer hold: the reading analysis and verification stages stop too, where a
    /// launch, a chain step and the maintainer stop as well. Reading outside a ticket is outside it:
    /// a discovery pass, the `analyze` tool's rounds and a research run's analysts neither hold the
    /// folder nor stop on a freeze, so the workspace's `status` — not this flag — is what holds the
    /// ticket pipeline out while the first discovery has not run. The Manager's own triage is
    /// exempt, so the notice that explains the pause stays deliverable. The pipeline, a launch, an
    /// agent's own run start, the verification's project commands and the maintainer all ask this
    /// one flag.
    pub paused: bool,
    /// RFC 3339 timestamp of the last completed maintainer run; `None` means never.
    pub maintainer_last_run_at: Option<String>,
    /// JSON blob of discovered dev commands; `None` before the first discovery run.
    pub diagnostics: Option<String>,
    /// Freeform user-curated context notes appended to every agent's system prompt,
    /// max 4000 characters. Survives `rediscover()` — never touched by analysis.
    pub notes: String,
    /// The git HEAD commit captured after the last successful discovery, read by the
    /// nightly re-analysis check; `None` if not a git repository or no commits.
    pub last_analyzed_commit: Option<String>,
    /// Whether the owner has accepted this workspace's profile. An unconfirmed profile stops the
    /// pipeline; the migration confirms every workspace that predates the profile.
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
            notes: String::default(),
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

    /// A minimal Workspace from a filesystem path, named after its last component.
    /// Used by test helpers, personal workspaces and as the not-found fallback.
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        let stored = stored_workspace_path(path);
        Self {
            name: last_path_component(&stored),
            path: stored.to_string_lossy().to_string(),
            ..Default::default()
        }
    }

    /// Return a human-readable display name derived from the workspace path.
    ///
    /// Uses the last path component (directory name).
    #[must_use]
    pub fn display_name(&self) -> String {
        last_path_component(self.as_path())
    }

    /// A per-run workspace (research run roots, the temp cleaner, targeted
    /// delegation rounds). `name` becomes the search-engine registry key (e.g. the
    /// research `job_id`); it has no `workspaces` row and lives as long as its run.
    #[must_use]
    pub fn ephemeral_run(name: &str, path: &Path) -> Self {
        Self {
            name: name.to_string(),
            path: stored_workspace_path(path).to_string_lossy().to_string(),
            ..Default::default()
        }
    }
}

/// The path a [`Workspace`] built from a filesystem path stores: canonicalized, so
/// containment stays correct even when the base is behind a symlink (`/tmp` →
/// `/private/tmp` on macOS), with the platform's verbatim prefix dropped (see
/// [`crate::util::strip_verbatim_prefix`]). Falls back to the raw path when the
/// directory does not exist yet.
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

/// Whether `s` has the shape [`generate_suffix`] produces — the length and the alphabet, which is
/// what lets an id family tell its generated segment from a hand-written one. A shape test, not a
/// validity check: the alphabet includes `_` and `-`.
#[must_use]
pub(crate) fn is_generated_suffix(s: &str) -> bool {
    s.len() == 6 && s.bytes().all(|b| NANOID_ALPHABET.contains(&b))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatDirection {
    User,
    Agent,
    /// Inserted when a user clears their session; rendered as a labelled rule.
    Divider,
}

/// A chat event broadcast to GUI subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ChatEvent {
    /// A complete chat message (user or agent).
    Message {
        message_id: String,
        user_name: String,
        content: String,
        direction: ChatDirection,
        /// ISO-8601.
        timestamp: String,
        channel: String,
        agent_role: Option<String>,
        workspace: String,
        /// Optional ID the GUI sender generated (via `ChannelMessage::optimistic_id`) so the Home
        /// page can replace its optimistic message with the confirmed one.
        optimistic_id: Option<String>,
        #[serde(default)]
        reply_reference: Option<crate::channels::ReplyReference>,
    },
    /// Typing indicator event.
    Typing {
        user_name: String,
        is_typing: bool,
        workspace: String,
    },
}

/// Global broadcast for live chat events in the GUI, set by `init_message_pipeline`.
/// Capacity 256 keeps `Lagged` errors out of burst scenarios.
pub static CHAT_BROADCAST: OnceLock<broadcast::Sender<ChatEvent>> = OnceLock::new();

/// Global sender for the pipeline message channel, set by `init_message_pipeline`;
/// `GuiChannel::listen()` forwards GUI-originated messages through it.
pub static MESSAGE_TX: OnceLock<tokio::sync::mpsc::Sender<channels::ChannelMessage>> =
    OnceLock::new();

/// Global sender for GUI-to-channel messages: the Iced UI pushes `ChannelMessage`
/// values here and `GuiChannel::listen()` drains them into the pipeline.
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

/// A launch: one continuable branch of a custom role, or a worker branch. For a custom
/// role it carries the authorial definition as it stood when the launch was created — a
/// later edit of the record takes effect on the NEXT launch — for a worker branch the
/// definition fields are empty.
///
/// A field this build does not know makes the envelope unreadable rather than silently dropped,
/// so a launch that carried a schema never comes back as an ordinary one returning prose.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    /// `custom` for an administrator-defined role, `worker` for a worker branch.
    /// Envelopes stored before the field existed can only be custom-role launches.
    #[serde(default = "Launch::custom_role_default")]
    pub role: Role,
    /// The custom role's name; empty for a worker branch.
    pub name: String,
    /// The branch this launch continues; `None` for an unnamed branch (the record's
    /// default branch or a one-off run).
    #[serde(default)]
    pub identifier: Option<String>,
    /// The authorial prompt text, taken at launch; empty for a worker branch.
    pub prompt: String,
    /// The chosen subset of the admin Assistant's tools and custom-tool scripts
    /// (`custom:<script>`), taken at launch; empty for a worker branch.
    pub tools: Vec<String>,
    /// The resolved session/branch address (`role_{name}`, `role_{name}:{id}`,
    /// `rolerun_{name}:{suffix}` or `worker_{branch}`).
    pub agent_id: String,
    /// The conversation that asked for this launch's work, so the report returns into
    /// that branch instead of the admin's Assistant. PER-LAUNCH: each use names its
    /// asker, so a later use with a different asker overrides it; `None` for a launch
    /// the owner or an automation started. Boxed because the asker itself holds a
    /// [`crate::Launch`], and `#[serde(default)]` keeps older envelopes decodable.
    #[serde(default)]
    pub reply_to: Option<Box<crate::agent::message_router::Asker>>,
    /// The chain this launch is a step of, when it is one: the remaining steps and the final
    /// recipient, so a restart resumes the chain instead of delivering an intermediate answer.
    /// `None` for every ordinary launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<Box<crate::launch::Chain>>,
    /// The JSON schema this launch's answer must come back as, when its caller asked for one
    /// ([`crate::extract`]). It also rides the branch's conversation (`session_metadata.extract`),
    /// so a turn resumed after a restart still knows what was asked of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract: Option<crate::extract::Extract>,
}

impl Launch {
    /// The role of an envelope stored before the `role` field existed: only a
    /// custom-role launch could have written one.
    fn custom_role_default() -> Role {
        Role::Custom
    }
}

impl Role {
    /// The role a dispatched round belongs to: a round carrying a launch runs as the
    /// launch's own role whatever the tool's construction role was — the launch is the
    /// address authority, and the job row and result envelope must say so.
    #[must_use]
    pub(crate) fn for_launch(self, launch: Option<&Launch>) -> Self {
        launch.map_or(self, |launch| launch.role)
    }

    /// The owner's own assistant — the one role whose toolset, with admin rights, holds the
    /// owner's `send` and with it the `for` and `extract` arguments. A guest's assistant is the same
    /// role without `send` at all, which is why the admin check stays where the toolset is built:
    /// [`crate::tools::send`] asks this for its arguments, and [`Self::tools`] asks it before
    /// handing the `reference` tool the detail, so the argument and the detail it needs can never
    /// diverge.
    #[must_use]
    pub(crate) fn is_owner_assistant(self) -> bool {
        self == Role::Assistant
    }
}

/// One tool invocation's record, handed to the telemetry queue on session finalization.
#[derive(Debug, Clone)]
pub(crate) struct ToolCallRecord {
    pub tool_name: String,
    /// Serialized arguments as JSON, capped for storage.
    pub arguments: String,
    /// Execution duration in milliseconds.
    pub duration_ms: i64,
    pub success: bool,
    /// Error message on failure (`None` on success).
    pub error_message: Option<String>,
}

/// The per-turn state the consumer loop and the post-delivery summarization gate read:
/// [`Agent::work`] fills it, then the per-session consumer loop reads it once the turn is
/// over (see [`crate::agent::Agent::maybe_summarize_after_delivery`]).
#[derive(Default)]
pub(crate) struct TurnState {
    /// The turn settled previously dangling tool results — the trail a resume is
    /// recovered from, which a compaction's retention window would drop.
    pub(crate) settled_tool_results: bool,
    /// An urgent message cut the turn: its session entry is the phrase alone, and the
    /// consumer loop delivers nothing — no chat row, no channel message.
    pub(crate) interrupted: bool,
}

/// How a failed agent run was classified when it failed — the snapshot kept on
/// [`Agent::run_failure`] so later process-global stops cannot reclassify it.
#[derive(Clone, Copy)]
pub(crate) enum RunFailure {
    /// A genuine technical failure (the pipeline reset/discard path).
    Technical,
    /// A cooperative stop (drain, shutdown, pause-freeze, deliberate cancel).
    CooperativeStop,
}

pub struct Agent {
    /// Session persistence key, also the registry agent ID: direct-chat agents use
    /// `{user}_{ws_name}_{role}` (or the deduped `{user}_personal:{role}`), stable
    /// per user+workspace+role; sub-agents and ticket handlers use a fresh NanoID.
    #[expect(clippy::struct_field_names)]
    pub(crate) agent_id: String,
    role: Role,
    /// The agent owns its session — every session method takes the key from
    /// `self.agent_id`.
    pub(crate) session: Session,
    workspace: Arc<crate::Workspace>,
    tools: Vec<Box<dyn crate::Tool>>,
    /// Chrome sessions this run opened, closed through the browser's own extension.
    chrome_sessions: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    /// Cached tool specs — computed once from `tools` at construction time.
    pub(crate) tool_specs: Vec<ToolSpec>,
    /// Everything that can stop this run — the cancel, the turn's interrupt and the workspace
    /// pause — owned in one place and shared with the registry, whose sweeps fire it. See
    /// [`crate::stop::Stop`].
    pub(crate) stop: Arc<crate::stop::Stop>,
    /// What this invocation works for — its ticket, analyze round, research run, launch, chain
    /// step or plain turn. The one descriptor the session, the prompt, the registry card, the
    /// ticket-scoped log columns and the tool attribution read.
    pub(crate) work: crate::work_unit::WorkUnit,
    /// Generation counter from the agent registry, for safe deregistration in [`Drop`];
    /// 0 means not registered (e.g. test agents).
    generation: u64,
    /// Per-call tool stats, enqueued for the log store on
    /// [`Agent::finalize_session`] — silently lost if the agent is dropped first.
    tool_stats: std::sync::Mutex<Vec<crate::ToolCallRecord>>,
    /// The user who triggered this run — tools route async sub-agent results back
    /// through it.
    pub(crate) user_name: String,
    /// The channel origin (gui, voice, cli, or a transport's name) of the triggering message.
    pub(crate) channel: String,
    /// The provider this run's model calls are pinned to; see [`crate::providers::selection`] for
    /// when it moves. `Default` (no provider) until the turn starts.
    pub(crate) provider: crate::providers::selection::ProviderSelection,
    /// Mid-work messages (e.g. ticket comments): `llm_loop` drains this channel before
    /// each LLM call and injects what it finds into the session history.
    pub(crate) incoming_rx:
        Option<tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>>,
    /// Round-fixed timestamp for the first user message, so parallel members send
    /// byte-identical task messages.
    pub(crate) round_ts: Option<String>,
    /// Leader-stagger signal, fired after the agent's first LLM call completes (success
    /// or failure, full retry budget) or when the leader bails at the phase gate before
    /// any LLM call; `None` for non-leader members.
    pub(crate) first_call_notify: Option<std::sync::Arc<tokio::sync::Notify>>,
    /// Raw failure detail from the last run, set by [`crate::agent::run_agent`] on
    /// error; `None` on success or cancellation (callers classify cancellation via the
    /// cancel tokens).
    pub(crate) failure: Option<String>,
    /// Typed provider failure classification, set alongside [`Self::failure`] when the
    /// error chain carries a [`crate::retry::RetryExhausted`]; `None` for runtime
    /// errors, cancellations and successes. Workspace discovery reads it to tell
    /// provider-class failures (workspace returns to Pending) from genuine ones (Failed).
    pub(crate) failure_class: Option<crate::retry::FailureClass>,
    /// The attempts the failing call made before giving up, set alongside
    /// [`Self::failure_class`] when the error chain carries a
    /// [`crate::retry::RetryExhausted`]; `None` when the product cannot say.
    pub(crate) failure_attempts: Option<usize>,
    /// The classification captured at failure time (not re-derived), so a later
    /// process-global stop cannot reclassify the run; `None` on success.
    pub(crate) run_failure: Option<RunFailure>,
    /// Whether the turn ended via a successful `sleep` call.
    pub(crate) sleep_ended: bool,
    /// Whether this turn's user message was recorded. The turn's personal-workspace
    /// change report rides that message, so a turn that recorded none must not advance
    /// the folder's baseline — its changes stay pending for the next recorded message.
    /// Read by [`crate::agent::run_agent`], set in [`crate::Agent::work`].
    pub(crate) turn_recorded: bool,
    /// Per-turn state the consumer loop and the post-delivery gate read — see [`TurnState`].
    pub(crate) turn_state: TurnState,
    /// Background shell sessions (Full shell roles only), force-killed on teardown
    /// ([`Drop`]) — see [`crate::tools::shell::BackgroundSessions`]. Reachable from the
    /// tool-batch context via [`crate::agent::CURRENT_TOOL_BACKGROUND_SESSIONS`].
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
    /// Lowercase label used in the rendered comment.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minor => "minor",
            Self::Major => "major",
            Self::Blocker => "blocker",
        }
    }
}

/// One graded issue from an analysis analyst (score-less analysis verdict).
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct AnalysisIssue {
    pub text: String,
    pub grade: IssueGrade,
}

/// Score-less analysis verdict: a list of individually-graded issues. Unlike the shared `Verdict`
/// (the verification stage's score-based shape), analysis drops the score and grades each issue
/// minor/major/blocker.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct AnalysisVerdict {
    #[serde(rename = "issues")]
    pub issues_detected: Vec<AnalysisIssue>,
}

/// Whether an aggregated blocker hinders the main implementation path or is a real but
/// non-blocking risk/edge case. Any human label is emitted only at render time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BlockerKind {
    MainPathBlocker,
    RiskEdgeCase,
}

/// Severity of an aggregated blocker if left unaddressed. `Ord` uses declaration order
/// so the two-verifier merge can take the max.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum BlockerSeverity {
    Low,
    Medium,
    High,
    Critical,
}

/// One blocker's substance outcome from an escalation analyst.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct BlockerVerificationItem {
    /// 0-based index in the injected list.
    pub index: usize,
    pub kind: BlockerKind,
    pub severity: BlockerSeverity,
    /// What the blocker affects / how it constrains the ticket (required).
    pub impact: String,
    /// Evidence-backed justification (required).
    pub reasoning: String,
}

/// Result of one escalation analyst verifying the aggregated blocker list.
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct BlockerVerificationVerdict {
    /// One item per injected blocker (coverage validated).
    pub verdicts: Vec<BlockerVerificationItem>,
}

/// Deserialize a verdict score, self-healing common model emissions:
/// - [0,10] passes through, fractional values floor (8.5 → 8).
/// - [11,100] divides by 10 then floors (85 → 8, 11 → 1, 100 → 10).
/// - Integers 101–255 pass through so downstream validation keeps classifying them as
///   out-of-range (failure-class stability); the float spellings fail closed.
/// - Everything else fails closed — range checks precede any cast.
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
        // Out-of-range integers pass through for failure-class stability; floats in
        // this band (e.g. 255.0) fail closed.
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
            // The float spellings of that band fail closed — the lexical form decides.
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
    /// Whether the ticket passes sanitation (`true` = clean, `false` = garbage detected).
    pub pass: bool,
    /// List of garbage/unwanted files found (empty when `pass` is `true`).
    #[serde(default)]
    pub garbage_files: Vec<String>,
    pub rationale: String,
}

/// Concise structured summary of an engineer's completed work, extracted from the
/// engineer's session for the ticket comment.
#[derive(Clone, Debug, Deserialize)]
pub(crate) struct EngineerSummary {
    /// Concise bullet points of what was implemented / fixed / executed.
    #[serde(default)]
    pub items: Vec<String>,
    /// Measurements or figures the ticket explicitly asked for.
    #[serde(default)]
    pub reported: Vec<String>,
    /// One short paragraph summarizing the completed work (optional — legacy
    /// extractions and models emitting null leave it absent).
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
    /// Human-readable description of this tool: how to use it, why, and one clause about the shape
    /// of what it returns. Nothing else belongs here — output vocabulary, per-action nuance and
    /// edge cases go into `src/prompt/reference/{name}.md`, which the `reference` tool returns on
    /// demand, and the description ends with the one-line pointer to it:
    ///
    /// ```text
    /// Full detail: `reference` `{"tool": "<name>"}`.
    /// ```
    ///
    /// The default loads `src/prompt/tool/{name}.md` from the embedded prompt assets and appends
    /// that pointer; a tool composing its own description does the same through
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

    /// The tool's answer to one operation, with the flag a frontend that must
    /// treat a partly carried-out operation as a failure reads. The default is
    /// the tool's plain `execute` answer and never partial; a tool whose
    /// operation can be carried out in part overrides it.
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

    /// Whether this tool has side effects that would conflict with parallel execution.
    /// `true` by default (conservative — assume mutating). Return `false` only when a
    /// sibling running at the same time can neither change what this call observes nor
    /// target what it writes: inspection tools qualify, even when they write artifacts of
    /// their own while reading (a shell spill, converted-document files), because each
    /// goes to a path unique to the call. `false` groups the tool for parallel execution
    /// within a single LLM turn.
    fn side_effects(&self) -> bool {
        true
    }

    /// Whether a SUCCESSFUL execution ends the run gracefully after the current tool
    /// round commits (no further LLM call). Failed outcomes never end the turn. This is
    /// the `sleep` tool's trigger.
    fn ends_turn_on_success(&self) -> bool {
        false
    }

    /// Whether the tool should be advertised to the model right now; tools backed by an
    /// external service override this to hide themselves while it is down, so the model
    /// doesn't burn calls against a dead backend.
    ///
    /// Read once when an agent is constructed and kept for its lifetime: an agent
    /// created during an outage permanently lacks the tool, and a long-lived agent keeps
    /// advertising it after the backend dies (its runtime fail-fast then handles that).
    /// Deliberate — agents are short-lived per run, and re-checking per turn would add latency.
    fn is_advertised(&self) -> bool {
        true
    }

    /// Whether this tool can run outside an agent turn — as an automation's check, where there is
    /// no conversation, no round and no agent identity behind the call. `true` by default; a tool
    /// that reads the calling turn's own identity (`tool_identity`, `tool_agent_id`) or that acts
    /// through the turn's channel says `false`, so arming it as a trigger is refused instead of
    /// deleting the automation on its first firing.
    fn runs_as_a_check(&self) -> bool {
        true
    }

    /// The call this tool reads, from any of the spellings it documents: the arguments as the tool
    /// itself normalizes them before dispatching. The default resolves the action envelope every
    /// multi-action tool declares (`tools::flatten_action`), which is also what those tools dispatch
    /// through. A tool whose dispatch reads spellings *beyond* the envelope overrides this, so the
    /// arming check sees the call the tool sees; until it does, the arming check reads such a call
    /// conservatively — it can under-refuse, never refuse a call the tool would run.
    fn normalized_arguments(&self, args: &serde_json::Value) -> anyhow::Result<serde_json::Value> {
        crate::tools::flatten_action(args)
    }

    /// The prefix wrapping a generated file path in the agent's response content, e.g.
    /// `"[IMAGE:"`; the full marker `"{prefix}path]"` is built by `format_media_result`.
    /// Non-media tools leave the default `None`.
    fn media_marker(&self) -> Option<&'static str> {
        None
    }

    /// The arguments a finished call of this tool may be recorded with, when the call carries a
    /// credential: `None` — the default — records the call exactly as it was made.
    ///
    /// A record is a log row kept for hours and never read back, so a tool that takes a credential
    /// answers with as little of the call as names it.
    fn recorded_arguments(&self, _args: &serde_json::Value) -> Option<serde_json::Value> {
        None
    }

    /// Format the media output marker `[TYPE:path]` for a generated file. Single source
    /// of the marker shape parsed by [`crate::channels::MEDIA_MARKER_RE`].
    fn format_media_result(&self, output_path: &Path) -> String {
        let marker_prefix = self
            .media_marker()
            .expect("media tool must define a media marker");
        format!("{marker_prefix}{}]", output_path.to_string_lossy())
    }

    /// Whether tool output must bypass the default ~5 KB truncation (e.g. ticket
    /// details, search results, media markers the LLM needs in full).
    fn preserve_full_output(&self) -> bool {
        false
    }

    /// Format tool results for embedding into the conversation history (native tool-call
    /// mode and degraded text mode alike). The default is head+tail truncation via
    /// [`crate::util::truncate_tool_output`] (a ~5 KB trigger, with the omission marker
    /// additional to it); override to summarize more smartly. A tool whose every answer must be
    /// kept whole says so with [`Tool::preserve_full_output`]; one call whose answer must not be
    /// cut — a media timeline — says so on its own
    /// [`crate::tools::ToolOutput::preserve_text`].
    fn format_output(&self, output: &str) -> String {
        if self.preserve_full_output() {
            output.to_string()
        } else {
            crate::util::truncate_tool_output(output)
        }
    }

    /// The image payload injected as a synthetic User-role message after this tool's
    /// result block, so a vision-capable model sees an on-disk image natively.
    ///
    /// Overridden by read (a raster read) and chrome (screenshots), each re-encoding an
    /// on-disk PNG/JPEG/WebP into a bounded JPEG data-URI; for read this is the only
    /// decode of a native image file, guarded by a file-magic check rather than by the
    /// annotation wording. A converted document's rasters are decoded as it produces
    /// them, and the computer tool captures through [`Tool::execute_with_payloads`]
    /// instead because its attachment can fail and the result must say so. Safety: the
    /// path must obey the same workspace-boundary validation as [`Tool::execute`] — an
    /// arbitrary `[IMAGE:/path]` reference embedded in model text is never resolved here.
    async fn image_payload(
        &self,
        _ws: &crate::Workspace,
        _args: &serde_json::Value,
    ) -> Option<crate::tools::ImagePayload> {
        None
    }

    /// Execute this tool and return its text with any images it produced — the agent
    /// loop's single entry point for a tool call. The default runs [`Tool::execute`] and
    /// pairs the text with [`Tool::image_payload`] (see
    /// [`crate::tools::with_image_payload`]); a tool whose images are a by-product of its
    /// own execution overrides it, so one execution yields both.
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
}

impl ChatMessage {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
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
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// The payload of a tool-result message, shared so the writer
/// (`ChatMessage::tool_result`) and reader (`decode_native_history_message`) cannot
/// drift on field names.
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
    /// Returns `None` when all fields are empty/`None`.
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
    /// Prompt tokens not served from cache (prompt_tokens − cached when the provider
    /// reports only the hit side).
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
    /// Serving upstream provider — top-level OpenRouter response field (undocumented in the API
    /// reference); NULL when omitted.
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

/// The fallback `max_tokens` when a caller sets none: the *generation* limit (32K
/// output tokens), not the context window.
pub(crate) const DEFAULT_MAX_TOKENS: u32 = 32_000;

/// Operation metadata: per-request LLM stats logging (the `llm_requests` table and the
/// `llm_failures` per-attempt trail in logs.db), and the conversation identity a provider may need
/// on the wire. Requests without metadata (test doubles, ad-hoc calls) are neither logged nor given
/// an identity.
#[derive(Debug, Clone)]
pub(crate) struct ChatRequestMeta {
    /// Purpose tag: "agent" (agent loop incl. direct chat / discovery / sub-agents /
    /// maintainer), "extraction", "summarize", "consolidate", "research_wrap_up";
    /// "agent-continuation" / "summarize-continuation" tag the
    /// operation-level reasoning-only-stop recovery issued by
    /// [`crate::agent::Agent::recover_reasoning_only_stop`] — one row per continuation
    /// operation, with `retry_attempts` carrying the attempt count.
    pub purpose: &'static str,
    /// The conversation's own stored identifier — the `session_metadata` key of a durable
    /// conversation, so the same conversation resumes under the same value. Sent as the OpenCode
    /// gateway's `x-opencode-session` header; an operation with no conversation behind it (a verdict,
    /// a grouping) sends the identity it minted for itself.
    pub agent_id: String,
    pub role: String,
    pub workspace: String,
    pub ticket_id: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct ChatRequest {
    /// Conversation to send. A provider must never let a model control token in any of this
    /// text reach its endpoint — see [`crate::util::control_token`]; the OpenAI-compatible
    /// provider applies the substitution at its single outbound boundary.
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolSpec>>,
    pub model: String,
    /// Sent as `max_tokens`; omitted when `None` (provider defaults apply).
    pub max_tokens: Option<u32>,
    /// Sent as `reasoning_effort` (xhigh, high, medium, low, minimal); omitted when
    /// `None` (model defaults apply).
    pub reasoning_effort: Option<String>,
    /// The single provider this call is pinned to — one entry of the model's priority list; sent as
    /// the `provider` routing block when set, omitted when `None` (the router decides). A mid-run
    /// switch rewrites it (see [`crate::providers::selection`]).
    pub provider: Option<String>,
    pub meta: Option<ChatRequestMeta>,
}

/// Validator for scoped structured extraction: rejecting a parsed value (e.g. a verdict
/// score outside [0,10]) is treated as a parse failure inside the extraction retry loop
/// (re-prompted, fail-closed). `Send + Sync` because extraction runs inside `join_all` futures.
pub(crate) type ExtractionValidator<T> = dyn Fn(&T) -> Result<(), String> + Send + Sync;

#[async_trait]
pub(crate) trait Provider: Send + Sync {
    /// Single-attempt chat for the outer retry loops in [`crate::retry`]. Contract:
    ///
    /// - **No provider-internal retries** — exactly one HTTP request; the outer loop is
    ///   the single retry authority.
    /// - **No model control token leaves the process** — every text channel of the request is
    ///   neutralized at the outbound boundary ([`crate::util::control_token`]); a token that
    ///   reaches an endpoint is refused, and the refusal is sticky in the session history.
    /// - **The conversation identifies itself** — a provider whose endpoint demands it (the OpenCode
    ///   gateway's `x-opencode-session`) sends the request's own [`ChatRequestMeta::agent_id`], the
    ///   conversation's stored identifier, and never invents one. Every request names the product
    ///   and its version in its `User-Agent`.
    /// - **Idle-timeout semantics** — the 600 s idle timeout
    ///   ([`crate::retry::DEFAULT_IDLE_TIMEOUT`]) bounds the TTFB wait and each
    ///   body-read chunk wait, resetting while data flows; a stalled connection
    ///   mid-body is the truncation signature this hardening targets. No total request
    ///   timeout applies.
    /// - On failure the returned [`ScopedCallError`] carries per-attempt diagnostics
    ///   (classification, error chain, finish_reason) for the retry trail.
    async fn chat_scoped(
        &self,
        request: ChatRequest,
    ) -> Result<ChatResponse, crate::providers::ScopedCallError>;

    async fn warmup(&self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A user-defined or community-built capability, defined by a `SKILL.md` in
/// `<workspace>/skills/<name>/` (also `.claude/skills/<name>/` and
/// `.agents/skills/<name>/`), providing instructions and context for the agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Skill {
    pub name: String,
    pub description: String,
    pub location: PathBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field-order mismatch would silently swap one project command for another in
    /// the diagnostics editor.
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
