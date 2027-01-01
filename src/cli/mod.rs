//! Command-line frontends onto the RUNNING product.
//!
//! A family here is no second implementation: `mahbot config …`, `users`, `workspace`, `agents`,
//! `edit`, `mcp` and the file families carry the operation into the live instance, where the very
//! tool an agent calls runs it. No store is opened or written here, so there is no second writer
//! and no second copy of any rule. `debug` and `trace` read the product itself and are dispatched
//! before the instance lock, so they answer with the product stopped.
//!
//! A producing family adds a destination — the COMMAND LINE's own operand, never a tool argument
//! ([`FlagKind::Destination`]) — refused where the product's cleanup would later empty it
//! ([`resolve_output_dir`]). It is the directory every produced file goes into.
//!
//! Also here: the readiness signal, [`instance`], the family registry, the command table
//! ([`entry_point`]), argv parsing, help and [`Exit`]. The flag grammar is [`grammar`].
//!
//! A family also takes the CALLER's paths: relative to this command's directory, `~` against home,
//! and a reference file that is missing or unreadable refused as misuse before anything is sent
//! ([`caller_path`], [`resolve_embedded_paths`]) — an empty or http(s) value travels as written.

pub(crate) mod grammar;
pub(crate) mod instance;
pub mod trace;

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::db::ipc::{CallAttempt, CallOutcome, CallRequest, SurfaceAttempt};
use crate::surface::{
    BoardFilter, ChatHistoryQuery, ChatSendRequest, Identity, SurfaceOp, SurfaceRequest,
    SurfaceResponse,
};
use crate::util::lock::InstanceLockState;

/// The product's `--help`: every public entry point must appear here; a test ties the two.
pub const TOP_LEVEL_USAGE: &str = "\
mahbot — autonomous agentic engineering system with a GUI dashboard daemon

Usage:
  mahbot                 Launch the GUI dashboard daemon
  mahbot paused          Launch the daemon with every managed workspace
                         paused (no ticket is claimed or advanced)
  mahbot update          Request a self-update of the RUNNING product — refuse
                         when one is already in progress or none is available,
                         else run it and restart
  mahbot chrome <args>   Browser automation CLI over the shared chrome core
  mahbot debug           Read-only SQL query tool against the live stores
  mahbot trace [flags]   Read the tail or a byte range of the product's own record
                         (trace.log): how it started, what panicked, what faulted
  mahbot bench-openrouter <args>
                         Standalone OpenRouter provider benchmark
  mahbot config <operation> [flags]
                         Read and write the RUNNING product's settings and set it
                         up in one command; 'mahbot config reference' lists every
                         action and field
  mahbot users <operation> [flags]
                         Manage the RUNNING product's accounts, Telegram bindings
                         and tool and MCP grants; 'mahbot users -h' lists every
                         operation and flag
  mahbot workspace <operation> [flags]
                         Work with the RUNNING product's workspaces, their
                         tickets and board, each workspace's own settings and
                         commands, and its profile; 'mahbot workspace reference'
                         lists every action and field
  mahbot agents <operation> [flags]
                         Hand work to any agent — send a message to an assistant,
                         a branch, a manager or a custom role, or start an analysis
                         run, list the active ones, stop one, or read a result —
                         and manage custom roles; the acknowledgement prints the
                         branch name and the message id that 'mahbot agents result
                         --job-id <id>' reads
  mahbot mcp <operation> [flags]
                         Add and connect MCP servers — remote over HTTP or local
                         through bun or uvx — inspect what they offer, and call
                         one of their tools; 'mahbot mcp reference' lists every
                         action and field
  mahbot peers <operation> [flags]
                         Pair with another owner's MahBot instance and message its
                         assistant — invite, accept, confirm, decline, unlock, list,
                         describe, grant or revoke the messaging right, send messages, and show
                         or change the beacon address; 'mahbot peers reference' lists
                         every action and field
  mahbot edit <operation> [flags]
                         Write plain text and produce a document with the RUNNING
                         product's edit tool — create, replace, fill a template,
                         edit an Office file, and every PDF operation
  mahbot read [flags]    Read a file, a folder or an http(s) address with the RUNNING
                         product's own reader — its text, its pictures, or both, in a
                         folder of their own, and a document's page drawn as a picture
  mahbot ask --turn <role>:<content> [--turn …] [--extract <schema>]
                         One conversation, one answer, from the command line — no
                         session, no agent, no tools; the turns are sent in the order
                         given, and --extract asks for the answer as JSON matching a
                         schema
  mahbot chat <operation> [flags]
                         Read or send the RUNNING product's chat — its history, its
                         state, and sending a message as the user or to the user;
                         'mahbot chat -h' lists every operation and flag

Options:
  -h, --help             Print this help and exit
  -V, --version          Print the version and exit

Environment:
  MAHBOT_HEADLESS=1      Run the service without a window, whatever the display
                         says (a graphical host with an unusable one)";

/// The role the command line's own operations are attributed to in usage records.
pub(crate) const ROLE: &str = "cli";

/// The channel one CLI family's operation carries: `mahbot agents` writes the silent agents API
/// channel; no other family writes a message row, so its channel is empty.
#[must_use]
pub(crate) fn channel_for_tool(tool: &str) -> &'static str {
    if tool == "agents" {
        crate::chat::CHANNEL_AGENTS_API
    } else {
        ""
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ServiceState {
    Starting,
    Ready,
    Unavailable,
}

/// The instance's service state as a `watch`, so a waiter wakes the moment it changes. A
/// `OnceLock`, because one process is one instance and this sender never drops.
static SERVICE: OnceLock<tokio::sync::watch::Sender<ServiceState>> = OnceLock::new();

fn service_sender() -> &'static tokio::sync::watch::Sender<ServiceState> {
    SERVICE.get_or_init(|| tokio::sync::watch::channel(ServiceState::Starting).0)
}

pub fn mark_ready() {
    service_sender().send_replace(ServiceState::Ready);
}

pub fn mark_unavailable() {
    service_sender().send_replace(ServiceState::Unavailable);
}

pub(crate) enum ServiceGate {
    Ready,
    Unavailable,
    NotAccepted,
    /// Neither finished nor failed within [`SERVICE_READY_TIMEOUT`] — a wedged boot. Nothing ran.
    StillStarting,
}

/// How an instance-side endpoint answers a gate that is not ready: the one wording and flag set
/// both the call and surface channels use.
pub(crate) struct ServiceRefusal {
    pub message: &'static str,
    pub retry: bool,
    pub unavailable: bool,
    pub not_accepted: bool,
}

impl ServiceGate {
    pub(crate) fn refusal(self) -> Option<ServiceRefusal> {
        let refusal = match self {
            Self::Ready => return None,
            Self::Unavailable => ServiceRefusal {
                message: "the instance did not finish starting up, so it cannot serve \
                          command-line operations",
                retry: false,
                unavailable: true,
                not_accepted: false,
            },
            Self::StillStarting => ServiceRefusal {
                message: "the instance has not finished starting up, so it cannot serve \
                          command-line operations yet — nothing ran; try again once it is up",
                retry: true,
                unavailable: false,
                not_accepted: false,
            },
            Self::NotAccepted => ServiceRefusal {
                message: "the instance is shutting down, so it did not take the operation on — \
                          nothing ran; try again once it is up",
                retry: true,
                unavailable: false,
                not_accepted: true,
            },
        };
        Some(refusal)
    }
}

/// How long an operation waits for the instance to start before it is refused: a wedged boot must
/// not hold the caller with no answer.
const SERVICE_READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Wait until this instance can serve a command-line operation: nothing is served before
/// [`mark_ready`], when the product is still half-built. The wait is bounded by
/// [`SERVICE_READY_TIMEOUT`].
pub(crate) async fn wait_for_service() -> ServiceGate {
    let mut rx = service_sender().subscribe();
    let shutdown = crate::shutdown::shutdown_token();
    let bound = tokio::time::sleep(SERVICE_READY_TIMEOUT);
    tokio::pin!(bound);
    loop {
        if shutdown.is_cancelled() {
            return ServiceGate::NotAccepted;
        }
        match *rx.borrow_and_update() {
            ServiceState::Ready => return ServiceGate::Ready,
            ServiceState::Unavailable => return ServiceGate::Unavailable,
            ServiceState::Starting => {}
        }
        tokio::select! {
            changed = rx.changed() => {
                if changed.is_err() {
                    return ServiceGate::NotAccepted;
                }
            }
            () = shutdown.cancelled() => {
                return ServiceGate::NotAccepted;
            }
            () = &mut bound => {
                return ServiceGate::StillStarting;
            }
        }
    }
}

/// The exit-code classes a command line here separates.
///
/// Who judges separates misuse from failure: what a frontend settles without the target is misuse,
/// everything the TARGET judges is a failed operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Exit {
    Ok = 0,
    /// Not carried out, or carried out only in part, or unknowable after the call went out.
    Failed = 1,
    Environment = 2,
    /// The caller's own mistake: what this command rejects before the product is asked.
    Usage = 3,
}

impl Exit {
    pub(crate) const fn code(self) -> i32 {
        self as i32
    }
}

pub(crate) struct Family {
    pub(crate) word: &'static str,
    pub(crate) tool: &'static str,
    pub(crate) purpose: &'static str,
    pub(crate) surface: Surface,
    /// The family's own `reference` text, as an embedded asset path. Only a family that publishes
    /// one answers `mahbot <word> reference`.
    pub(crate) reference: Option<&'static str>,
}

pub(crate) enum Surface {
    Operations(&'static [Operation]),
    Standalone(&'static [Flag]),
}

#[derive(Clone, Copy)]
pub(crate) struct Operation {
    /// The tool's own `action` value.
    pub(crate) action: &'static str,
    pub(crate) purpose: &'static str,
    /// The flags this operation takes, in the order its help lists them.
    pub(crate) flags: &'static [Flag],
}

/// A table operation with its tool's own action value.
const fn operation(
    action: &'static str,
    purpose: &'static str,
    flags: &'static [Flag],
) -> Operation {
    Operation {
        action,
        purpose,
        flags,
    }
}

/// The sub-command word of one operation, derived so it can never be spelled a way its tool or
/// action is not (`fill_template` → `fill-template`).
fn operation_word(operation: &Operation) -> String {
    operation.action.replace('_', "-")
}

/// Whether this family's operations produce FILES: a producing family has [`FlagKind::Destination`]
/// on at least one operation, and no other family carries one anywhere.
#[must_use]
fn produces_files(family: &Family) -> bool {
    match family.surface {
        Surface::Operations(operations) => operations
            .iter()
            .flat_map(|operation| operation.flags)
            .any(|flag| matches!(flag.kind, FlagKind::Destination)),
        Surface::Standalone(flags) => flags
            .iter()
            .any(|flag| matches!(flag.kind, FlagKind::Destination)),
    }
}

#[must_use]
fn family_syntax(family: &Family) -> String {
    match family.surface {
        Surface::Standalone(_) => format!("mahbot {} [flags]", family.word),
        Surface::Operations(_) => format!("mahbot {} <operation> [flags]", family.word),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Flag {
    /// The tool's own argument name, except [`FlagKind::Destination`]'s `output_dir` — this command
    /// line's own operand; the derived spelling (`ticket_id` → `--ticket-id`) always matches that name.
    pub(crate) arg: &'static str,
    pub(crate) kind: FlagKind,
    pub(crate) purpose: &'static str,
}

/// A table flag with its tool argument, value kind and help.
const fn flag(arg: &'static str, kind: FlagKind, purpose: &'static str) -> Flag {
    Flag { arg, kind, purpose }
}

/// How a flag carries its value — the shape of the tool argument it fills. `./@…` is the literal
/// text beginning with `@`, and — for the kinds that say so ([`Self::has_file_form`]) — `@<file>`
/// IS what that file holds. A kind whose value names a path also RESOLVES it (see [`caller_path`]):
/// a `Path` its one value, a `PathList` every entry, a `Structured` every string its fields name, a
/// `Directory` its folder — and an `UncheckedPath` and an `AddressOrPath` too, minus the proof it
/// is there; an empty or http(s) value travels as written.
#[derive(Clone, Copy)]
pub(crate) enum FlagKind {
    Value,
    /// One value per occurrence taken VERBATIM, with no `@<file>` form: a value that may begin with
    /// `@`, like an npm package name (`--target @scope/server`).
    Text,
    /// One value per occurrence that NAMES A FILE here (`--path report.pdf`), resolved before it is
    /// sent — a relative one against this command's directory, `~` against home — and readable,
    /// which is the caller's misuse; empty or http(s) values travel as written.
    Path,
    /// One path per occurrence that NEED NOT BE THERE YET — a destination the operation creates, or
    /// a folder whose contents are its input. No `@<file>` form.
    UncheckedPath,
    /// One path OR address per occurrence: an address the reader's own test
    /// ([`crate::util::http::address_of`]) recognises travels VERBATIM; anything else resolves as
    /// [`UncheckedPath`](Self::UncheckedPath) does.
    AddressOrPath,
    /// One DIRECTORY per occurrence (`--path ./proj`): resolved as [`Path`](Self::Path) is, and it
    /// must be there — a typo is misuse here, empty or http(s) excepted. No `@<file>` form.
    Directory,
    /// One NUMBER per occurrence (`--limit 5`). A value that is no JSON number travels as text,
    /// so the tool's own refusal is what the caller gets.
    Number,
    /// Repeatable, one array entry per occurrence — taken VERBATIM, so an entry holding a comma is
    /// unambiguous. An EMPTY value is the EMPTY list (`--tools=`). An occurrence starting with `@`
    /// names a FILE holding a JSON array of strings.
    List,
    /// [`List`](Self::List)'s file-naming form: the same array of texts, every entry resolved the
    /// way [`Path`](Self::Path) resolves its one value.
    PathList,
    /// One STRUCTURED value per occurrence: the JSON it is written as, or `@<file>` naming a file
    /// that holds it. A value that is no JSON is sent on verbatim for the tool to judge; a file
    /// that cannot be read is this command line's misuse. Its field names are a REFERENCE FILE's.
    Structured(&'static [&'static str]),
    /// A switch, for a boolean argument: `--full` and `--full=true` are `true`, `--full=false` the
    /// `false` a bare switch cannot carry.
    Present,
    /// The destination of the produced files — the command line's OWN operand, and the single flag
    /// no tool reads. No `@<file>` form.
    Destination,
}

impl FlagKind {
    /// Whether this kind reads its value from the file its `@<file>` form names: the long or
    /// structured kinds have it, the path kinds and the textless ones do not.
    #[must_use]
    const fn has_file_form(&self) -> bool {
        matches!(
            self,
            Self::Value | Self::List | Self::PathList | Self::Structured(_)
        )
    }
}

/// The `read` family's word — the one family whose surface is a READING. The read-only shell
/// refuses it by its own rule, which must not spell it two ways.
pub(crate) const READ_WORD: &str = "read";

const PROFILE_READ: Operation = operation(
    "profile",
    "Read a workspace's profile: who staffs development, the reviewer and the tester, \
     what confirmation puts in force and the project's checks",
    &[flag(
        "workspace",
        FlagKind::Value,
        "The managed workspace whose profile is read",
    )],
);

const PROFILE_CONFIRM: Operation = operation(
    "confirm_profile",
    "Accept a workspace's profile — the pipeline runs from the next stage round",
    &[flag(
        "workspace",
        FlagKind::Value,
        "The managed workspace whose profile is confirmed",
    )],
);

const PROFILE_SET: Operation = operation(
    "set_profile",
    "Change part of a workspace's profile; an unedited field keeps following the \
     default",
    &[
        flag(
            "workspace",
            FlagKind::Value,
            "The managed workspace whose profile changes",
        ),
        flag(
            "stage",
            FlagKind::Value,
            "The stage whose staffing changes: in_development, reviewer or tester",
        ),
        flag(
            "role",
            FlagKind::Value,
            "Who staffs the stage — `builtin` for the shipped role, `none` to drop the \
             reviewer, or one of your custom roles by name",
        ),
        flag(
            "criteria",
            FlagKind::Value,
            "The criteria the reviewer or tester judges by — replaces the shipped list; \
             empty restores it",
        ),
    ],
);

const PROFILE_RESET: Operation = operation(
    "reset_profile",
    "Return every profile field to the shipped default, keeping the confirmation",
    &[flag(
        "workspace",
        FlagKind::Value,
        "The managed workspace whose profile is reset",
    )],
);

/// The work of a `send`: self-contained, because the addressee sees nothing of the caller.
const AGENTS_MESSAGE_FLAG: Flag = flag(
    "message",
    FlagKind::Value,
    "The message: self-contained, because the addressee sees this text and \
     nothing of your conversation (required)",
);

const AGENTS_ADDRESSEE_FLAG: Flag = flag(
    "addressee",
    FlagKind::Value,
    crate::tools::send::ADDRESSEE_FLAG_HELP,
);

const AGENTS_ANALYSIS_FLAG: Flag = flag(
    "analysis",
    FlagKind::Value,
    "Start an analysis run instead of addressing a conversation: 'quick' answers \
     the question directly in one round from two analysts' findings consolidated \
     by a synthesis pass, 'deep' a multi-round investigation; \
     refuses '--addressee', '--branch', '--name' and, for 'deep', '--workspace'",
);

const AGENTS_WORKSPACE_FLAG: Flag = flag(
    "workspace",
    FlagKind::Value,
    "The folder the work runs in: a managed workspace's name (for 'manager' \
     required; for 'branch'/'role' only from inside it), 'personal:<user>', or an \
     absolute directory path. Omit for your own workspace; a 'deep' analysis \
     refuses it",
);

const AGENTS_BRANCH_FLAG: Flag = flag(
    "branch",
    FlagKind::Value,
    "The branch of a 'branch' address (omit for a generated name), or the named \
     branch of a 'role' (ASCII letters, digits, '_' and '-', at most 32 chars)",
);

const AGENTS_NAME_FLAG: Flag = flag(
    "name",
    FlagKind::Value,
    "The custom role of a 'role' address, or the account of an 'assistant' address \
     (omit for your own); for the custom-role operations, the role's name",
);

const AGENTS_FOR_FLAG: Flag = flag(
    "for",
    FlagKind::Value,
    "Where this step's answer goes next, so one call runs a whole chain: a JSON \
     object with an 'addressee' ('branch', 'manager' or 'role'), that address's own \
     'branch', 'name' or 'workspace', and its own 'for' for the step after it — at \
     most ten steps including this call. A step that names no 'workspace' works in \
     the chain's own workspace. Only the final answer arrives; requires an explicit \
     '--addressee'",
);

const AGENTS_EXTRACT_FLAG: Flag = flag(
    "extract",
    FlagKind::Value,
    "JSON schema of the answer — a transformation failure fails the row",
);

const AGENTS_IS_REQUEST_FLAG: Flag = flag(
    "is_request",
    FlagKind::Present,
    "Whether an answer is awaited (default true); write '--is-request=false' to \
     send a message that expects no answer",
);

const AGENTS_AGENT_FLAG: Flag = flag(
    "agent",
    FlagKind::Value,
    "The branch name or the custom role name, as 'mahbot agents list' shows it",
);

const AGENTS_JOB_ID_FLAG: Flag = flag(
    "job_id",
    FlagKind::Value,
    "The message id a send's acknowledgement printed",
);

/// The operation every family that publishes a reference uses; `mcp` lists it last.
const REFERENCE_OPERATION: Operation = operation(
    "reference",
    "Print every action and field of this surface",
    &[],
);

/// The command lines this file fronts: the admin Assistant's own toolset — the tool each family
/// names, and nothing else the owner holds. Words are derived from here, so no surface keeps a
/// stale list.
pub(crate) const FAMILIES: &[Family] = &[
    Family {
        word: "config",
        tool: "config",
        reference: Some("config_reference.md"),
        purpose: "Read and write the running product's settings — provider and endpoint, models, \
         media, web search, Telegram, audio, updates — and set it all up in one command",
        surface: Surface::Operations(&[
            REFERENCE_OPERATION,
            operation(
                "about",
                "Print the product's own README — what this system is, for a machine you \
                 are new to",
                &[],
            ),
            operation(
                "get",
                "Read one setting's effective value, whole",
                &[flag(
                    "setting",
                    FlagKind::Value,
                    "The setting's name — `reference` lists every one; a credential \
                     answers only that it is set, with a hint",
                )],
            ),
            operation(
                "list",
                "Summarise every setting's effective value — a long value is clipped; \
                 credentials left out",
                &[],
            ),
            operation(
                "set",
                "Change one setting; the new value is in use at once, with no restart",
                &[
                    flag(
                        "setting",
                        FlagKind::Value,
                        "The setting to change — `reference` lists every one",
                    ),
                    flag(
                        "value",
                        FlagKind::Value,
                        "Its new value; write `@file` to read a credential from a file",
                    ),
                ],
            ),
            operation(
                crate::setup::ACTION,
                "Set the whole product up in one run — the model provider, the Telegram \
                 bot and which account is the owner — changing only what is given",
                &[
                    flag(
                        "provider_key",
                        FlagKind::Value,
                        "The OpenRouter API key; write `@file` to read it from a file",
                    ),
                    flag(
                        "provider_endpoint",
                        FlagKind::Value,
                        "A custom OpenAI-compatible endpoint URL (an optional key goes \
                         with --provider-endpoint-key)",
                    ),
                    flag(
                        "provider_endpoint_key",
                        FlagKind::Value,
                        "The custom endpoint's own key; write `@file` to read it from a \
                         file",
                    ),
                    flag(
                        "clear_provider_endpoint",
                        FlagKind::Present,
                        "Go back to OpenRouter's own endpoint; the custom key goes with \
                         it",
                    ),
                    flag(
                        "telegram_token",
                        FlagKind::Value,
                        "The Telegram bot token from BotFather; write `@file` to read it \
                         from a file",
                    ),
                    flag(
                        "owner",
                        FlagKind::Value,
                        "The owner's Telegram @username or numeric id — write './@name' \
                         for the '@' spelling, which otherwise names a file",
                    ),
                    flag(
                        "unbind_owner",
                        FlagKind::Present,
                        "Remove the owner's Telegram binding",
                    ),
                ],
            ),
            operation(
                "setup_telegram_bot",
                "Save the Telegram bot token from BotFather",
                &[flag(
                    "token",
                    FlagKind::Value,
                    "The bot token BotFather gave you",
                )],
            ),
            operation(
                "setup_web_search",
                "Choose the web-search provider and store its API key",
                &[
                    flag("provider", FlagKind::Value, "'deepseek' or 'exa'"),
                    flag(
                        "key",
                        FlagKind::Value,
                        "The API key for the chosen provider",
                    ),
                ],
            ),
        ]),
    },
    Family {
        word: "users",
        tool: "users",
        reference: None,
        purpose: "Manage the running product's accounts, Telegram bindings and tool and MCP \
         grants",
        surface: Surface::Operations(&[
            operation(
                "add_user",
                "Create a guest account and, when a Telegram account is named, bind it",
                &[USER_NAME_FLAG, USER_TELEGRAM_FLAG],
            ),
            operation("delete_user", "Delete a guest account", &[USER_FLAG]),
            operation(
                "list_users",
                "List the accounts and their Telegram bindings",
                &[],
            ),
            operation(
                "bind_telegram",
                "Bind a Telegram account — your own, or a guest named with --user",
                &[USER_HANDLE_FLAG, USER_FLAG],
            ),
            operation(
                "unbind_telegram",
                "Remove an account's Telegram binding",
                &[USER_FLAG],
            ),
            operation(
                "grant_tool",
                "Grant a tool entry to a user or a custom role: `agents` with kinds, `image_gen`, \
                 `video_gen`, `custom:<script>` or `mcp:<server>`",
                &[GRANT_USER_FLAG, GRANT_ROLE_FLAG, GRANT_TOOL_FLAG],
            ),
            operation(
                "revoke_tool",
                "Take a granted tool entry back from a user or a custom role",
                &[GRANT_USER_FLAG, GRANT_ROLE_FLAG, GRANT_TOOL_FLAG],
            ),
            operation(
                "list_grants",
                "List the tools granted to a user, or to every user",
                &[LIST_GRANTS_USER_FLAG],
            ),
            operation(
                "grant_mcp",
                "Grant an MCP connection to another account's assistant or to a custom role",
                &[MCP_SERVER_FLAG, GRANT_USER_FLAG, GRANT_ROLE_FLAG],
            ),
            operation(
                "revoke_mcp",
                "Take a granted MCP connection back",
                &[MCP_SERVER_FLAG, GRANT_USER_FLAG, GRANT_ROLE_FLAG],
            ),
        ]),
    },
    Family {
        word: "workspace",
        tool: "workspace",
        reference: Some("workspace_reference.md"),
        purpose: "Work with the running product's workspaces — add, delete or re-analyse one, \
         its commands, its profile and its maintenance — plus their tickets and board",
        surface: Surface::Operations(&[
            REFERENCE_OPERATION,
            operation(
                "list",
                "List the managed workspaces",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "One managed workspace; omit it to list every one",
                )],
            ),
            operation(
                "show",
                "Show one managed workspace: its path, status and commands",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace to show",
                )],
            ),
            operation(
                "add",
                "Add a software project directory as a managed workspace",
                &[
                    flag(
                        "name",
                        FlagKind::Value,
                        "The new workspace's short unique name, used in ticket ids and \
                         the GUI",
                    ),
                    flag(
                        "path",
                        FlagKind::Directory,
                        "Path to the project directory to add",
                    ),
                ],
            ),
            operation(
                "delete",
                "Stop managing a workspace — its folder, repository and tickets stay on \
                 disk",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace to delete",
                )],
            ),
            // `pause` (and `resume`) act on ONE workspace or the whole fleet, told apart by
            // ABSENCE: with no `--workspace` the args carry no `workspace` key at all, and that
            // absence IS the fleet-wide form. Never invent one and never send a `null`.
            operation(
                "pause",
                "Freeze one managed workspace, or every one when none is named",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace to freeze; omit it to freeze EVERY \
                     managed workspace (the fleet-wide pause — every workspace is \
                     written, whatever its status)",
                )],
            ),
            operation(
                "resume",
                "Resume one managed workspace, or every one when none is named",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace to resume; omit it to resume EVERY managed \
                     workspace (the fleet-wide resume — every workspace is written, \
                     whatever its status, and each one's kept messages are answered and \
                     its stopped rounds re-driven)",
                )],
            ),
            operation(
                "maintenance",
                "Turn a workspace's background maintainer on or off",
                &[
                    flag(
                        "workspace",
                        FlagKind::Value,
                        "The managed workspace whose maintainer is set",
                    ),
                    flag(
                        "maintenance",
                        FlagKind::Present,
                        "Run the maintainer; write `--maintenance=false` to stop it",
                    ),
                ],
            ),
            operation(
                "rediscover",
                "Re-analyse a workspace's project layout — discovery starts again beside \
                 the pipeline, which keeps running",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace to re-analyse",
                )],
            ),
            operation(
                "rediscover_diagnostics",
                "Re-detect a workspace's diagnostics commands from its project files, \
                 touching nothing else",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace whose commands are re-detected",
                )],
            ),
            operation(
                "set_diagnostics",
                "Write a workspace's diagnostics commands by hand",
                &[
                    flag(
                        "workspace",
                        FlagKind::Value,
                        "The managed workspace whose commands are written",
                    ),
                    flag(
                        "format",
                        FlagKind::Value,
                        "The format command; omit it to keep the stored one, write \
                         '--format=' to clear it",
                    ),
                    flag(
                        "format_check",
                        FlagKind::Value,
                        "The format-check command; omit it to keep the stored one, write \
                         '--format-check=' to clear it",
                    ),
                    flag(
                        "lint",
                        FlagKind::Value,
                        "The lint command; omit it to keep the stored one, write \
                         '--lint=' to clear it",
                    ),
                    flag(
                        "lint_fix",
                        FlagKind::Value,
                        "The lint-fix command; omit it to keep the stored one, write \
                         '--lint-fix=' to clear it",
                    ),
                    flag(
                        "type_check",
                        FlagKind::Value,
                        "The type-check command; omit it to keep the stored one, write \
                         '--type-check=' to clear it",
                    ),
                    flag(
                        "build",
                        FlagKind::Value,
                        "The build command; omit it to keep the stored one, write \
                         '--build=' to clear it",
                    ),
                    flag(
                        "unit_test",
                        FlagKind::Value,
                        "The unit-test command; omit it to keep the stored one, write \
                         '--unit-test=' to clear it",
                    ),
                ],
            ),
            PROFILE_READ,
            PROFILE_CONFIRM,
            PROFILE_SET,
            PROFILE_RESET,
            operation(
                "archive",
                "Archive a workspace's done and cancelled tickets, or every workspace's \
                 when none is named",
                &[flag(
                    "workspace",
                    FlagKind::Value,
                    "The managed workspace whose tickets are archived; omit it to archive \
                     every workspace's",
                )],
            ),
            operation(
                "board",
                "List the tickets of one workspace, or of every one, by phase",
                &[
                    flag(
                        "workspace",
                        FlagKind::Value,
                        "One managed workspace; omit it to cover every one",
                    ),
                    flag(
                        "phase",
                        FlagKind::Value,
                        "Narrow the listing to one ticket phase (e.g. 'queued', \
                         'in_development', 'done'); omit it for every non-archived ticket",
                    ),
                ],
            ),
            operation(
                "ticket",
                "Show one ticket",
                &[
                    flag(
                        "ticket_id",
                        FlagKind::Value,
                        "The ticket's full id — '<workspace>-<number>', which already \
                         carries its workspace (a bare number is refused)",
                    ),
                    flag(
                        "full",
                        FlagKind::Present,
                        "The ticket whole and unclipped — omitted, the tool's own \
                         default is the clipped form",
                    ),
                ],
            ),
            operation(
                "comment",
                "Leave a clarification note on a ticket",
                &[
                    flag(
                        "ticket_id",
                        FlagKind::Value,
                        "The ticket's full id — '<workspace>-<number>'",
                    ),
                    flag(
                        "content",
                        FlagKind::Value,
                        "The clarification note to leave on the ticket",
                    ),
                ],
            ),
        ]),
    },
    Family {
        word: "agents",
        tool: "agents",
        reference: None,
        purpose: "Hand work to any agent — send a message to an assistant, a branch, a manager \
         or a custom role, or start an analysis run, list the active ones, stop one, or read \
         a result — and manage custom roles. A send's acknowledgement prints the branch name \
         and the message id 'mahbot agents result --job-id <id>' reads",
        surface: Surface::Operations(&[
            operation(
                "send",
                "Hand one message to an addressee or start an analysis run; the \
                 acknowledgement prints the branch name and the message id 'mahbot \
                 agents result --job-id <id>' reads",
                &[
                    AGENTS_MESSAGE_FLAG,
                    AGENTS_ADDRESSEE_FLAG,
                    AGENTS_ANALYSIS_FLAG,
                    AGENTS_BRANCH_FLAG,
                    AGENTS_NAME_FLAG,
                    AGENTS_WORKSPACE_FLAG,
                    AGENTS_FOR_FLAG,
                    AGENTS_EXTRACT_FLAG,
                    AGENTS_IS_REQUEST_FLAG,
                ],
            ),
            operation(
                "list",
                "List the agents working right now with how long they have been working and \
                 their latest action",
                &[],
            ),
            operation(
                "stop",
                "Stop a branch, a role or a message at its next round boundary",
                &[AGENTS_AGENT_FLAG, AGENTS_JOB_ID_FLAG],
            ),
            operation(
                "result",
                "Read a branch's, a role's or a message's state and answer, without \
                 waiting",
                &[AGENTS_AGENT_FLAG, AGENTS_JOB_ID_FLAG],
            ),
            operation(
                "create_custom_role",
                "Create a custom role from a prompt",
                &[
                    CUSTOM_ROLE_NAME_FLAG,
                    CUSTOM_ROLE_PROMPT_FLAG,
                    CUSTOM_ROLE_TOOLS_FLAG,
                    CUSTOM_ROLE_BEHAVIOR_FLAG,
                ],
            ),
            operation(
                "update_custom_role",
                "Change a custom role's prompt, tools or behaviour",
                &[
                    CUSTOM_ROLE_NAME_FLAG,
                    CUSTOM_ROLE_PROMPT_FLAG,
                    CUSTOM_ROLE_TOOLS_FLAG,
                    CUSTOM_ROLE_BEHAVIOR_FLAG,
                ],
            ),
            operation("list_custom_roles", "List the custom roles", &[]),
            operation(
                "delete_custom_role",
                "Delete a custom role",
                &[CUSTOM_ROLE_NAME_FLAG],
            ),
        ]),
    },
    Family {
        word: "edit",
        tool: "edit",
        reference: None,
        purpose: "Write with the running product's edit tool — plain text, and documents: create, \
         replace, fill a template, edit an Office file, and every PDF operation",
        surface: Surface::Operations(&[
            operation(
                "create",
                "Write a new file: a text file, or docx/pptx/pdf blocks or xlsx sheets — \
                 the path's own extension says which",
                &[
                    EDIT_CREATE_PATH_FLAG,
                    DOCUMENT_CONTENT_FLAG,
                    DOCUMENT_SHEETS_FLAG,
                    DOCUMENT_SLIDE_SIZE_FLAG,
                    DOCUMENT_HEADER_FLAG,
                    DOCUMENT_FOOTER_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "replace",
                "Edit a text file in place, replacing a string that matches exactly once \
                 unless --multiple is given",
                &[
                    DOCUMENT_PATH_FLAG,
                    REPLACE_OLD_FLAG,
                    REPLACE_NEW_FLAG,
                    REPLACE_MULTIPLE_FLAG,
                ],
            ),
            operation(
                "fill_template",
                "Fill a copy of your own .docx/.pptx/.xlsx sample's placeholders",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_VALUES_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "docx_edit",
                "Edit a .docx/.docm",
                &[
                    DOCUMENT_PATH_FLAG,
                    IMAGE_EDITS_FLAG,
                    REPLACE_OLD_FLAG,
                    REPLACE_NEW_FLAG,
                    REPLACE_MULTIPLE_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "xlsx_edit",
                "Edit an .xlsx/.xlsm",
                &[
                    DOCUMENT_PATH_FLAG,
                    IMAGE_EDITS_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pptx_edit",
                "Edit a .pptx/.pptm",
                &[
                    DOCUMENT_PATH_FLAG,
                    IMAGE_EDITS_FLAG,
                    REPLACE_OLD_FLAG,
                    REPLACE_NEW_FLAG,
                    REPLACE_MULTIPLE_FLAG,
                    DOCUMENT_SLIDE_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_merge",
                "Merge PDFs into one new file",
                &[
                    DOCUMENT_PATHS_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_split",
                "Split a PDF, one produced file per page entry",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_rotate",
                "Add a rotation to a PDF's pages",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_DEGREES_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_crop",
                "Crop a PDF page's visible area",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_AREA_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_resize",
                "Resize a PDF page, scaling its content to fit",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_WIDTH_FLAG,
                    DOCUMENT_HEIGHT_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_text",
                "Draw text on a PDF's pages, as page content rather than an annotation",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_TEXT_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_X_FLAG,
                    DOCUMENT_Y_FLAG,
                    DOCUMENT_SIZE_FLAG,
                    DOCUMENT_COLOR_FLAG,
                    DOCUMENT_STAMP_FLAG,
                    DOCUMENT_OPACITY_FLAG,
                    DOCUMENT_ROTATE_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_image",
                "Place a PNG or JPEG on a PDF's pages, as page content rather than an \
                 annotation",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_IMAGE_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_X_FLAG,
                    DOCUMENT_Y_FLAG,
                    DOCUMENT_WIDTH_FLAG,
                    DOCUMENT_HEIGHT_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
            operation(
                "pdf_form_fill",
                "Fill a PDF's form fields into a copy",
                &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_VALUES_FLAG,
                    DOCUMENT_FLATTEN_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            ),
        ]),
    },
    Family {
        word: READ_WORD,
        tool: "read",
        reference: None,
        purpose: "Read a file, a folder or an http(s) address with the running product's own \
         reader — its text, its pictures, or both, written into a folder of their own — \
         and draw a document's page as a picture",
        surface: Surface::Standalone(&[
            READ_PATH_FLAG,
            READ_OFFSET_FLAG,
            READ_LIMIT_FLAG,
            READ_AS_FLAG,
            READ_PAGE_FLAG,
            READ_FORMAT_FLAG,
            READ_SIZE_FLAG,
            DOCUMENT_FILE_NAME_FLAG,
            OUTPUT_DIR_FLAG,
        ]),
    },
    Family {
        word: "mcp",
        tool: crate::tools::McpTool::NAME,
        reference: Some("mcp_reference.md"),
        purpose: "Add and connect MCP servers — remote over HTTP or local through bun or uvx — \
         inspect what they offer, and call one of their tools",
        surface: Surface::Operations(&[
            operation(
                "call",
                "Call one tool of a connection and print its answer as it is — a tool that \
                 answers with a failure is a refusal, and a non-text part says where it \
                 was put",
                &[MCP_SERVER_FLAG, MCP_TOOL_FLAG, MCP_ARGUMENTS_FLAG],
            ),
            operation(
                "describe",
                "Show one tool's description and the arguments it takes — their names, \
                 their types and which are required — starting the connection on first \
                 use; without `--tool` the whole catalogue is printed",
                &[MCP_SERVER_FLAG, MCP_TOOL_FLAG],
            ),
            operation(
                "list",
                "List every connection with its state and tool count",
                &[],
            ),
            operation(
                "add",
                "Add a connection: a URL, or a command run on this machine",
                &[
                    MCP_SERVER_FLAG,
                    MCP_TARGET_FLAG,
                    MCP_ARG_FLAG,
                    MCP_ENV_FLAG,
                    MCP_TOKEN_FLAG,
                    MCP_CLIENT_ID_FLAG,
                    MCP_CLIENT_SECRET_FLAG,
                ],
            ),
            operation(
                "update",
                "Change a connection's target, arguments, environment or credentials, \
                 keeping its per-tool switches and grants",
                &[
                    MCP_SERVER_FLAG,
                    MCP_TARGET_FLAG,
                    MCP_ARG_FLAG,
                    MCP_ENV_FLAG,
                    MCP_TOKEN_FLAG,
                    MCP_CLIENT_ID_FLAG,
                    MCP_CLIENT_SECRET_FLAG,
                ],
            ),
            operation(
                "remove",
                "Remove a connection, its credentials and every grant of it",
                &[MCP_SERVER_FLAG],
            ),
            operation("enable", "Enable a disabled connection", &[MCP_SERVER_FLAG]),
            operation(
                "disable",
                "Disable a connection without removing it",
                &[MCP_SERVER_FLAG],
            ),
            operation(
                "tools",
                "List a connection's tools — starting it on first use — or switch one off \
                 or on; omit `--tool` to list every tool",
                &[MCP_SERVER_FLAG, MCP_TOOL_FLAG, MCP_ON_FLAG, MCP_OFF_FLAG],
            ),
            operation(
                "status",
                "One connection in detail — state, address or command, protocol, tools, \
                 credentials and last error",
                &[MCP_SERVER_FLAG],
            ),
            operation(
                "login",
                "Start an OAuth sign-in; prints the address to open and returns at once. A \
                 connection that already works keeps working",
                &[MCP_SERVER_FLAG],
            ),
            operation(
                "logout",
                "Drop a remote connection's credentials and stop a running sign-in; the \
                 next call reconnects. A connection holding none is left alone",
                &[MCP_SERVER_FLAG],
            ),
            operation(
                "search",
                "Search the official MCP registry; a server that offers the current \
                 transport or a package also gets a ready-to-run `add` line",
                &[MCP_QUERY_FLAG],
            ),
            REFERENCE_OPERATION,
        ]),
    },
    Family {
        word: "peers",
        tool: "peers",
        reference: Some("reference/peers.md"),
        purpose: "Pair with another owner's MahBot instance and message its assistant — \
         invite, accept, confirm, decline, unlock, list, describe, grant or revoke \
         the messaging right, send messages, and show or change the beacon address",
        surface: Surface::Operations(&[
            operation(
                "invite",
                "Create (or show the active) invitation token — valid for five minutes; pass \
                 it to the other owner out-of-band",
                &[PEERS_FRESH_FLAG],
            ),
            operation(
                "accept",
                "Enter the invitation token the other owner sent you; pairing starts in the \
                 background",
                &[PEERS_INVITATION_FLAG],
            ),
            operation(
                "confirm",
                "Confirm a pending pairing comparison — only after the owner's explicit \"yes\"",
                &[PEERS_PEER_FLAG],
            ),
            operation(
                "decline",
                "Decline a pending pairing comparison; the attempt ends with nothing paired",
                &[PEERS_PEER_FLAG],
            ),
            operation(
                "unlock",
                "Clear a pairing attempt or failure lock after repeated failed comparisons",
                &[PEERS_PEER_FLAG],
            ),
            operation(
                "list",
                "List every paired peer — name, fingerprint, description, messaging and \
                 connection state, and, when connected, the route (direct or via the beacon)",
                &[],
            ),
            operation(
                "describe",
                "Set or change a peer's local name and free-text description",
                &[PEERS_PEER_FLAG, PEERS_NAME_FLAG, PEERS_DESCRIPTION_FLAG],
            ),
            operation(
                "grant",
                "Grant the messaging right to a peer — the only right",
                &[PEERS_PEER_FLAG, PEERS_RIGHT_FLAG],
            ),
            operation(
                "revoke",
                "Revoke the messaging right from a peer; granting it again re-allows messages and \
                 attachments",
                &[PEERS_PEER_FLAG, PEERS_RIGHT_FLAG],
            ),
            operation(
                "send",
                "Queue a message to a named peer — attachment markers in its text \
                 ([IMAGE:…], [FILE:…], …) become real attachments; text up to 4 MiB",
                &[PEERS_PEER_FLAG, PEERS_TEXT_FLAG],
            ),
            operation(
                "beacon",
                "Show the beacon document address, or set it — `default` restores the built-in \
                 URL",
                &[PEERS_ADDRESS_FLAG],
            ),
            REFERENCE_OPERATION,
        ]),
    },
];

const PEERS_FRESH_FLAG: Flag = flag(
    "fresh",
    FlagKind::Present,
    "Replace the active invitation with a fresh token instead of showing the current one",
);

const PEERS_PEER_FLAG: Flag = flag(
    "peer",
    FlagKind::Value,
    "The peer's local name; on `confirm`, `decline` and `unlock` a fingerprint or a unique \
     prefix (omit it for the pending or most recent attempt)",
);

const PEERS_NAME_FLAG: Flag = flag(
    "name",
    FlagKind::Value,
    "The peer's new local name — short and unique on this machine",
);

const PEERS_DESCRIPTION_FLAG: Flag = flag(
    "description",
    FlagKind::Value,
    "The peer's free-text description: who they are and the boundaries of communication",
);

const PEERS_TEXT_FLAG: Flag = flag(
    "text",
    FlagKind::Value,
    "The message text — [IMAGE:…]/[AUDIO:…]/[VIDEO:…]/[VOICE:…]/[FILE:…] markers in it \
     become real attachments; up to 4 MiB",
);

const PEERS_INVITATION_FLAG: Flag = flag(
    "invitation",
    FlagKind::Value,
    "The `mahbot-invite:…` token the other owner sent you; write `@file` to read it from a \
     file",
);

const PEERS_RIGHT_FLAG: Flag = flag(
    "right",
    FlagKind::Value,
    "The right to grant or revoke; optional — the only value is `messaging`",
);

const PEERS_ADDRESS_FLAG: Flag = flag(
    "address",
    FlagKind::Value,
    "The beacon document URL; `default` restores the built-in one; omit it to show the \
     configured address and listener state",
);

const MCP_SERVER_FLAG: Flag = flag(
    "server",
    FlagKind::Value,
    "The connection's name: 1–64 ASCII letters, digits, '-', '_' or '.', not starting \
     with '.'",
);

const MCP_TARGET_FLAG: Flag = flag(
    "target",
    FlagKind::Text,
    "A remote server's http(s) URL, or a local command (an npm package runs through the \
     product's bun; Python servers use uvx)",
);

const MCP_ARG_FLAG: Flag = flag(
    "arg",
    FlagKind::List,
    "One argument of a local command; repeat once per argument",
);

const MCP_ENV_FLAG: Flag = flag(
    "env",
    FlagKind::List,
    "One environment entry of a local command as KEY=VALUE; repeat once per entry — the \
     value is a credential and is never printed",
);

const MCP_TOKEN_FLAG: Flag = flag(
    "token",
    FlagKind::Value,
    "A static bearer token for a remote server; write `@file` to read it from a file",
);

const MCP_CLIENT_ID_FLAG: Flag = flag(
    "client_id",
    FlagKind::Value,
    "A pre-registered OAuth client id",
);

const MCP_CLIENT_SECRET_FLAG: Flag = flag(
    "client_secret",
    FlagKind::Value,
    "The pre-registered client's secret; write `@file` to read it from a file",
);

const MCP_TOOL_FLAG: Flag = flag(
    "tool",
    FlagKind::Value,
    "The tool to call, describe or switch, as `mahbot mcp tools` lists it",
);

const MCP_ARGUMENTS_FLAG: Flag = flag(
    "arguments",
    FlagKind::Structured(&[]),
    "The tool's arguments as one JSON object, or `@file` naming a file that holds it; \
     `{}` for a tool that takes none",
);

const MCP_ON_FLAG: Flag = flag("on", FlagKind::Present, "Switch the named tool on");

const MCP_OFF_FLAG: Flag = flag("off", FlagKind::Present, "Switch the named tool off");

const MCP_QUERY_FLAG: Flag = flag(
    "query",
    FlagKind::Value,
    "The words to search the MCP registry for",
);

const GRANT_USER_FLAG: Flag = flag(
    "user",
    FlagKind::Value,
    "The account whose assistant receives or loses the grant (give exactly one of --user or \
     --role)",
);

const GRANT_ROLE_FLAG: Flag = flag(
    "role",
    FlagKind::Value,
    "The custom role that receives or loses the grant (give exactly one of --user or --role)",
);

const READ_PATH_FLAG: Flag = flag(
    "path",
    FlagKind::AddressOrPath,
    "The file, folder or http(s) address to read — resolved where this command runs, and \
     read with the owner's own authority",
);

const READ_OFFSET_FLAG: Flag = flag(
    "offset",
    FlagKind::Number,
    "Where the reading starts, counted from 1 (a second from 0): the line (text, source, \
     markdown, an address's text), page (PDF), sheet (Excel), slide (PowerPoint) or \
     second (audio, video); 0 or left out is the beginning",
);

const READ_LIMIT_FLAG: Flag = flag(
    "limit",
    FlagKind::Number,
    "How many of the same unit to read — lines, pages, sheets, slides or seconds; left \
     out reads to the end",
);

const READ_AS_FLAG: Flag = flag(
    "as",
    FlagKind::Value,
    "What to return: `words`, `pictures` or `both`; left out is each kind's own answer. \
     A conversation takes at most 6 pictures from one read and says how many it left \
     out; the folder this command writes has no such limit",
);

const READ_PAGE_FLAG: Flag = flag(
    "page",
    FlagKind::Number,
    "Draw this page of a document or a PDF and return it as a picture; a deck's slides \
     are its pages",
);

const READ_FORMAT_FLAG: Flag = flag(
    "format",
    FlagKind::Value,
    "The format a produced picture is written in: `png`, `jpeg` or `webp`; left out is \
     png",
);

const READ_SIZE_FLAG: Flag = flag(
    "size",
    FlagKind::Value,
    "Resize a produced picture to `<width>x<height>`",
);

const OUTPUT_DIR_FLAG: Flag = flag(
    "output_dir",
    FlagKind::Destination,
    "The directory the operation writes into — the produced file(s), or the one folder \
     they are all in; it must already exist, and it is the directory this command is run \
     in when it is left out",
);

const DOCUMENT_SLIDE_FLAG: Flag = flag(
    "slide",
    FlagKind::Number,
    "The slide a replacement outside the edits array is on, counted from 1",
);

const DOCUMENT_FILE_NAME_FLAG: Flag = flag(
    "file_name",
    FlagKind::Value,
    "The base name of what is produced, without an extension where one is appended; a \
     free name is used, so nothing already there is overwritten",
);

const DOCUMENT_SLIDE_SIZE_FLAG: Flag = flag(
    "size",
    FlagKind::Value,
    "A pptx slide size: widescreen, standard or portrait; unnamed is the tool's own default deck",
);

const DOCUMENT_CONTENT_FLAG: Flag = flag(
    "content",
    FlagKind::Structured(&["image"]),
    "The blocks to lay down, as a JSON array — one object per block, with the \
     'text'/'table'/'image'/'...' kind it names beside its own fields — or, for a text \
     file, its whole content as one string",
);

const DOCUMENT_HEADER_FLAG: Flag = flag(
    "header",
    FlagKind::Value,
    "A created .docx's running header, one paragraph per line; {page} is the page \
     number and {pages} the document's page count",
);

const DOCUMENT_FOOTER_FLAG: Flag = flag(
    "footer",
    FlagKind::Value,
    "A created .docx's running footer, one paragraph per line; {page} is the page \
     number and {pages} the document's page count",
);

const DOCUMENT_SHEETS_FLAG: Flag = flag(
    "sheets",
    FlagKind::Structured(&[]),
    "The worksheets to write, as a JSON array — one object per sheet with its 'name', \
     its 'rows' and its own fields",
);

const DOCUMENT_METADATA_FLAG: Flag = flag(
    "metadata",
    FlagKind::Structured(&[]),
    "A PDF's own description, as a JSON object keyed {{pdf_metadata_fields}}; a named \
     field is set (a date is {{pdf_date_format}}), an empty string clears one, a field \
     you do not name is left as the file has it, and an existing modified date advances \
     to the write",
);

const DOCUMENT_PATH_FLAG: Flag = flag("path", FlagKind::Path, "The input file to work on");

/// `create`'s target: the tool produces the file, so this is what it writes rather than what it
/// reads — it need not exist yet, and `Path`'s readability check would refuse every new file.
const EDIT_CREATE_PATH_FLAG: Flag = flag(
    "path",
    FlagKind::UncheckedPath,
    "The file to write — a text file, or the document to produce, named by its extension: \
     it need not exist yet, and nothing already there is overwritten",
);

const REPLACE_OLD_FLAG: Flag = flag(
    "old_string",
    FlagKind::Value,
    "The text to find; it must match exactly once unless --multiple is given",
);

const REPLACE_NEW_FLAG: Flag = flag(
    "new_string",
    FlagKind::Value,
    "The replacement text; empty deletes",
);

const REPLACE_MULTIPLE_FLAG: Flag = flag(
    "multiple",
    FlagKind::Present,
    "Replace every occurrence; omitted, a text that does not match exactly once is \
     refused instead",
);

const DOCUMENT_PATHS_FLAG: Flag = flag(
    "paths",
    FlagKind::PathList,
    "One input PDF, in the order it must be merged; repeat once per file, or name a \
     file holding them as a JSON array with '@<file>'",
);

const DOCUMENT_PAGES_FLAG: Flag = flag(
    "pages",
    FlagKind::List,
    "One page entry: \"all\", a page, a range, or a comma list like \"1-3,5\" (\"all\" \
     stands alone); repeat once per entry, or name a file holding them as a JSON array \
     with '@<file>'; left out, every page",
);

/// The edit tool's `edits`: its `add_image` names a reference file, resolved where it runs.
const IMAGE_EDITS_FLAG: Flag = flag("edits", FlagKind::Structured(&["image"]), EDITS_PURPOSE);

const EDITS_PURPOSE: &str = "The edits to apply, as a JSON array — one object per edit, naming the \
 operation it is ('format_text', 'set_cell', 'add_slide', …) beside \
 its own fields";

const DOCUMENT_VALUES_FLAG: Flag = flag(
    "values",
    FlagKind::Structured(&[]),
    "The values to write, as a JSON object keyed by placeholder name (or form field \
     name)",
);

const DOCUMENT_DEGREES_FLAG: Flag = flag(
    "degrees",
    FlagKind::Number,
    "The rotation to add, in degrees (a multiple of the tool's own step)",
);

const DOCUMENT_AREA_FLAG: Flag = flag(
    "area",
    FlagKind::Structured(&[]),
    "The area to keep, as a JSON object of x, y, width and height — fractions of the \
     page's visible area, from the displayed top-left",
);

const DOCUMENT_TEXT_FLAG: Flag = flag("text", FlagKind::Value, "The text to draw");

const DOCUMENT_IMAGE_FLAG: Flag = flag("image", FlagKind::Path, "The PNG or JPEG to place");

const DOCUMENT_X_FLAG: Flag = flag("x", FlagKind::Number, "Across the page, in points");

const DOCUMENT_Y_FLAG: Flag = flag("y", FlagKind::Number, "Down the page, in points");

const DOCUMENT_SIZE_FLAG: Flag = flag("size", FlagKind::Number, "The font size, in points");

const DOCUMENT_COLOR_FLAG: Flag = flag("color", FlagKind::Value, "The text colour, as hex digits");

const DOCUMENT_STAMP_FLAG: Flag = flag("stamp", FlagKind::Present, "Draw a box around the text");

const DOCUMENT_OPACITY_FLAG: Flag = flag(
    "opacity",
    FlagKind::Number,
    "Opacity from just above zero to one; unnamed is fully opaque",
);

const DOCUMENT_ROTATE_FLAG: Flag = flag(
    "rotate",
    FlagKind::Number,
    "The text's own rotation, in degrees",
);

const DOCUMENT_WIDTH_FLAG: Flag = flag(
    "width",
    FlagKind::Number,
    "The width, in points: a picture's placed width, or the page width a resize makes",
);

const DOCUMENT_HEIGHT_FLAG: Flag = flag(
    "height",
    FlagKind::Number,
    "The height, in points: a picture's placed height, or the page height a resize makes",
);

const DOCUMENT_FLATTEN_FLAG: Flag = flag(
    "flatten",
    FlagKind::Present,
    "Bake the fields into the page content and remove them",
);

/// The `user` argument of the account actions, shared so they cannot describe it differently.
const USER_FLAG: Flag = flag("user", FlagKind::Value, "The user's name");

const GRANT_TOOL_FLAG: Flag = flag(
    "tool",
    FlagKind::Value,
    "A grant entry — `agents` or `agents:<kinds>` (list, research:quick, send:admin, send:own, \
     send:role:<role-name>), `image_gen`, `video_gen`, `custom:<script>` or `mcp:<server>` for an \
     account; a catalogue tool, `tool:kinds`, `custom:<script>` or `mcp:<server>` for a custom \
     role",
);

/// The `name` argument of `users add_user`.
const USER_NAME_FLAG: Flag = flag(
    "name",
    FlagKind::Value,
    "The new user's display name, which is also their personal workspace folder",
);

/// The `telegram` argument of `users add_user`.
const USER_TELEGRAM_FLAG: Flag = flag(
    "telegram",
    FlagKind::Value,
    "Their Telegram username or their numeric id — omit it to create an account with no \
     binding yet; write './@name' for the '@' spelling, which otherwise names a file",
);

/// The `handle` argument of `users bind_telegram`.
const USER_HANDLE_FLAG: Flag = flag(
    "handle",
    FlagKind::Value,
    "Their Telegram username or numeric id — write './@name' for the '@' spelling, which \
     otherwise names a file",
);

/// The `user` argument of `users list_grants`: optional, so the description says what omitting it
/// lists.
const LIST_GRANTS_USER_FLAG: Flag = flag(
    "user",
    FlagKind::Value,
    "The user's name; omit it to list every user's grants",
);

/// The `name` argument of the custom-role operations.
const CUSTOM_ROLE_NAME_FLAG: Flag = flag(
    "name",
    FlagKind::Value,
    "The custom role's name — ASCII letters, digits, '_' and '-' only, and not a built-in \
     agent namespace",
);

/// The `prompt` argument of the custom-role operations.
const CUSTOM_ROLE_PROMPT_FLAG: Flag = flag(
    "prompt",
    FlagKind::Value,
    "The whole definition of the role: everything it is told besides the folder it works in \
     (omit to leave it as it is when updating)",
);

/// The `tools` argument of the custom-role operations.
const CUSTOM_ROLE_TOOLS_FLAG: Flag = flag(
    "tools",
    FlagKind::List,
    "A tool name, optionally `name:kind1,kind2` for one with kinds, `custom:<script>` for \
     one of your `shared` folder's scripts, or `mcp:<server>` for an existing MCP connection; \
     repeat once per tool (omit for none when creating, or to leave them as they are when \
     updating)",
);

/// The `behavior` argument of the custom-role operations.
const CUSTOM_ROLE_BEHAVIOR_FLAG: Flag = flag(
    "behavior",
    FlagKind::Value,
    "'continuous' (one shared branch of the role) or 'one_off' (runs once and reports back); \
     omit for 'continuous' when creating, or to leave it as it is when updating",
);

/// One of the command lines this module fronts. Opaque on purpose: the gate and the dispatch cannot
/// disagree.
pub struct Cli(&'static Family);

#[must_use]
fn family(word: &str) -> Option<Cli> {
    FAMILIES.iter().find(|family| family.word == word).map(Cli)
}

pub(crate) const LOGIN_START_ARG: &str = "__login-start";

/// One entry point a launch's first word can name: the binary's whole command table. The ladder
/// dispatches on this answer alone, so a word with no variant is refused as the caller's misuse.
pub enum EntryPoint {
    /// `mahbot` with no first word: the dashboard daemon.
    Daemon,
    /// `mahbot paused`: the daemon, with every managed workspace paused before the poll loop
    /// starts.
    Paused,
    /// `mahbot __login-start`: the daemon as the login registration starts it — not a second launch
    /// and it raises nothing, its window hidden until the tray brings it up.
    LoginStart,
    Help,
    Version,
    /// `mahbot debug` — the read-only query tool ([`crate::db::debug`]).
    Debug,
    /// `mahbot trace` — the product's own record, read by tail or byte range.
    Trace,
    GrepEngine,
    EnvDump,
    BenchOpenRouter,
    Chrome,
    Ask,
    /// `mahbot chat` — the user's chat log, state and sending, served on its own branch.
    Chat,
    /// `mahbot update` — request a self-update of the running product.
    Update,
    Family(Cli),
}

impl EntryPoint {
    /// Whether this entry point is one of the hidden verbs the running service spawns for its own
    /// work. It installs neither the death recorder nor the panic hook: nothing the service runs as
    /// part of itself writes into the service's record.
    #[must_use]
    pub fn is_service_child(&self) -> bool {
        matches!(self, Self::GrepEngine | Self::EnvDump)
    }

    /// Whether this entry point is the long-lived service, as opposed to a command that runs its
    /// own frontend and exits.
    #[must_use]
    pub fn is_daemon(&self) -> bool {
        matches!(self, Self::Daemon | Self::Paused | Self::LoginStart)
    }
}

/// Resolve a launch's first word to the entry point it names, or `None` when this build has no such
/// word. The words are compiled in, so an instance takes no part in the answer.
#[must_use]
pub fn entry_point(word: Option<&str>) -> Option<EntryPoint> {
    Some(match word {
        None => EntryPoint::Daemon,
        Some("paused") => EntryPoint::Paused,
        Some(LOGIN_START_ARG) => EntryPoint::LoginStart,
        Some("-h" | "--help") => EntryPoint::Help,
        Some("-V" | "--version") => EntryPoint::Version,
        Some("debug") => EntryPoint::Debug,
        Some("trace") => EntryPoint::Trace,
        Some("__grep-engine") => EntryPoint::GrepEngine,
        Some("__env-dump") => EntryPoint::EnvDump,
        Some("bench-openrouter") => EntryPoint::BenchOpenRouter,
        Some("chrome") => EntryPoint::Chrome,
        Some(crate::ask::OPERATION) => EntryPoint::Ask,
        Some("chat") => EntryPoint::Chat,
        Some("update") => EntryPoint::Update,
        Some(word) => EntryPoint::Family(family(word)?),
    })
}

/// Whether this command line fronts `tool` by name. The instance serves a TOOL by name only for a
/// tool a family fronts, so the tool surface reachable through the channel is exactly these
/// frontends. `ask` has no tool behind it and is served on its own branch, so it is not a tool name
/// here ([`crate::ask::OPERATION`]).
pub(crate) fn fronts_tool(tool: &str) -> bool {
    family_tools().any(|fronted| fronted == tool)
}

/// Every tool the families front, in the families' own order.
fn family_tools() -> impl Iterator<Item = &'static str> {
    FAMILIES.iter().map(|family| family.tool)
}

pub(crate) fn family_words() -> impl Iterator<Item = &'static str> {
    FAMILIES.iter().map(|family| family.word)
}

/// The family words that make files ([`produces_files`]), backticked and slash-joined: derived here
/// alone, so a family added to the registry is named by every read-only surface without an edit.
/// `read` is left out on purpose — its reading reaches any path, so the read-only shell refuses it
/// with a sentence of its own.
pub(crate) fn producing_families() -> String {
    FAMILIES
        .iter()
        .filter(|family| family.word != READ_WORD && produces_files(family))
        .map(|family| format!("`{}`", family.word))
        .collect::<Vec<_>>()
        .join("/")
}

enum Tail {
    Help,
    Call(Parsed),
}

struct Parsed {
    /// The tool's args object: its `action`, plus exactly the flags given.
    /// An absent flag leaves its key ABSENT, never null — the tools tell the two apart, and
    /// `pause`/`resume` read an absent `workspace` as the fleet-wide form.
    args: serde_json::Value,
    /// The directory the produced files must go into, as the caller spelled it — `None` when the
    /// flag was left out. The DESTINATION is not a tool argument.
    output_dir: Option<String>,
}

fn flag_spelling(arg: &str) -> String {
    arg.replace('_', "-")
}

/// Parse one operation's flag tail — the tokens after the operation word. Every reason names a flag
/// and never a VALUE — a mistyped secret must not travel back out — and a token that is no flag is
/// not echoed either. A value the tool refuses travels as written, which is why a `Number` or a
/// `Structured` value that is neither travels as text.
///
/// `action` is the tool's own action, `None` for a standalone family whose tool takes none.
fn parse_flags(
    action: Option<&'static str>,
    operation_word: &str,
    flags: &'static [Flag],
    tokens: &[String],
) -> Result<Tail, String> {
    let mut args = serde_json::Map::new();
    if let Some(action) = action {
        args.insert(
            "action".to_string(),
            serde_json::Value::String(action.to_string()),
        );
    }
    let mut output_dir: Option<String> = None;
    let mut given: Vec<&'static str> = Vec::new();
    let mut lists: Vec<(&'static str, Vec<serde_json::Value>)> = Vec::new();
    let spellings: Vec<String> = flags.iter().map(|flag| flag_spelling(flag.arg)).collect();

    let mut rest = tokens.iter();
    while let Some(token) = rest.next() {
        let (name, inline) = match grammar::read_token(token)? {
            grammar::Token::Help => return Ok(Tail::Help),
            grammar::Token::Flag { name, inline } => (name, inline),
        };
        let Some(index) = spellings.iter().position(|spelling| spelling == name) else {
            return Err(grammar::unknown_flag(name, operation_word));
        };
        let flag = &flags[index];

        if !matches!(flag.kind, FlagKind::List | FlagKind::PathList) {
            if given.contains(&flag.arg) {
                return Err(grammar::repeated_flag(name));
            }
            given.push(flag.arg);
        }

        match flag.kind {
            FlagKind::Present => {
                let value = match inline {
                    Some(text) => text.parse::<bool>().map_err(|_| bool_switch_misuse(name))?,
                    None => true,
                };
                args.insert(flag.arg.to_string(), serde_json::Value::Bool(value));
            }
            FlagKind::Value
            | FlagKind::Text
            | FlagKind::Path
            | FlagKind::UncheckedPath
            | FlagKind::AddressOrPath
            | FlagKind::Directory
            | FlagKind::Number
            | FlagKind::List
            | FlagKind::PathList
            | FlagKind::Structured(_)
            | FlagKind::Destination => {
                let value = grammar::flag_value(name, inline, &mut rest)?;
                take_value(flag, &value, &mut args, &mut lists, &mut output_dir)?;
            }
        }
    }

    for (arg, entries) in lists {
        args.insert(arg.to_string(), serde_json::Value::Array(entries));
    }
    Ok(Tail::Call(Parsed {
        args: serde_json::Value::Object(args),
        output_dir,
    }))
}

/// Put one value-carrying flag's value where it belongs: into the args object for every kind a tool
/// reads, and aside for the destination, which no tool reads. The `@` file form and the `./@…`
/// escape are read off the value once, here.
fn take_value(
    flag: &Flag,
    value: &str,
    args: &mut serde_json::Map<String, serde_json::Value>,
    lists: &mut Vec<(&'static str, Vec<serde_json::Value>)>,
    output_dir: &mut Option<String>,
) -> Result<(), String> {
    let arg = flag.arg.to_string();
    let escaped = value.strip_prefix("./@").map(|rest| format!("@{rest}"));
    let value: &str = escaped.as_deref().unwrap_or(value);
    let file: Option<&str> = if escaped.is_none() && flag.kind.has_file_form() {
        value.strip_prefix('@')
    } else {
        None
    };
    match flag.kind {
        FlagKind::Destination => *output_dir = Some(value.to_string()),
        FlagKind::Value | FlagKind::Text => {
            let held = match file {
                Some(file) => text_from_file(&flag_spelling(flag.arg), file)?,
                None => value.to_string(),
            };
            args.insert(arg, serde_json::Value::String(held));
        }
        FlagKind::Path => {
            args.insert(arg, serde_json::Value::String(caller_path(flag, value)?));
        }
        FlagKind::UncheckedPath => {
            args.insert(arg, serde_json::Value::String(resolved_path(value)));
        }
        FlagKind::AddressOrPath => {
            args.insert(
                arg,
                serde_json::Value::String(caller_address_or_path(value)),
            );
        }
        FlagKind::Directory => {
            args.insert(
                arg,
                serde_json::Value::String(caller_directory(flag, value)?),
            );
        }
        FlagKind::Number => {
            args.insert(arg, number_or_text(value));
        }
        FlagKind::Structured(fields) => {
            let mut structured = match file {
                Some(file) => json_from_file(flag, file)?,
                None => serde_json::from_str(value)
                    .unwrap_or_else(|_| serde_json::Value::String(value.to_string())),
            };
            resolve_embedded_paths(flag, fields, &mut structured)?;
            args.insert(arg, structured);
        }
        FlagKind::List | FlagKind::PathList => {
            // One array entry per occurrence, verbatim: never split on its commas, so
            // `name:kind1,kind2` stays one tool specification. An EMPTY value empties the list as
            // of that point.
            let named = matches!(flag.kind, FlagKind::PathList);
            let entries = if let Some(index) = lists.iter().position(|(held, _)| *held == flag.arg)
            {
                &mut lists[index].1
            } else {
                lists.push((flag.arg, Vec::new()));
                let index = lists.len() - 1;
                &mut lists[index].1
            };
            let mut entry = |value: &str| -> Result<(), String> {
                let held = if named {
                    caller_path(flag, value)?
                } else {
                    value.to_string()
                };
                entries.push(serde_json::Value::String(held));
                Ok(())
            };
            match file {
                Some(file) => {
                    for held in list_entries_from_file(flag, file)? {
                        entry(held.as_str().expect("a list entry is a string"))?;
                    }
                }
                None if value.is_empty() => entries.clear(),
                None => entry(value)?,
            }
        }
        FlagKind::Present => unreachable!("a switch carries no value"),
    }
    Ok(())
}

/// The JSON a `Number` flag carries: the number it is, else the text — whether the tool takes it is
/// the tool's to judge.
fn number_or_text(value: &str) -> serde_json::Value {
    serde_json::from_str::<serde_json::Value>(value)
        .ok()
        .filter(serde_json::Value::is_number)
        .unwrap_or_else(|| serde_json::Value::String(value.to_string()))
}

/// A switch given a value that is no boolean: the form is spelled out, so the caller is told what
/// to write and not only what was wrong.
fn bool_switch_misuse(name: &str) -> String {
    format!("flag '--{name}' is a switch: write it bare for true, or '--{name}=false' for false")
}

/// Whether a value is no path of this command's to resolve: empty, or an http(s) address. It
/// travels as written, and the tool says why it cannot use it.
fn names_no_path(value: &str) -> bool {
    value.is_empty() || crate::util::is_http_url(value)
}

/// A path a flag names, resolved the way every path this command line sends is: `~` expands against
/// home, a relative path resolves in the directory this command was run in.
fn resolved_path(value: &str) -> String {
    if names_no_path(value) {
        return value.to_string();
    }
    resolve_against_cwd(value)
}

fn resolve_against_cwd(value: &str) -> String {
    let expanded = crate::util::expand_tilde(value);
    if expanded.is_absolute() {
        expanded.to_string_lossy().into_owned()
    } else {
        // No working directory to resolve against: the value travels as the caller wrote it, and
        // the product says why it cannot open it.
        std::env::current_dir().map_or_else(
            |_| value.to_string(),
            |here| here.join(expanded).to_string_lossy().into_owned(),
        )
    }
}

fn caller_address_or_path(value: &str) -> String {
    if crate::util::http::address_of(value).is_some() {
        return value.to_string();
    }
    resolved_path(value)
}

/// A REFERENCE path a flag names, as the caller meant it and checked: resolved like every path
/// ([`resolve_against_cwd`]), and the material must be THERE, readable and a REGULAR file. The
/// product reads it with no timeout, so a pipe would hold the daemon forever. Missing or unreadable
/// is misuse; an empty or http(s) value travels as written ([`names_no_path`]).
fn caller_path(flag: &Flag, value: &str) -> Result<String, String> {
    if names_no_path(value) {
        return Ok(value.to_string());
    }
    let path = resolve_against_cwd(value);
    let spelling = flag_spelling(flag.arg);
    let unreadable = |spelling: &str| {
        format!("flag '--{spelling}' names a reference file that is not there or cannot be read")
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return Err(unreadable(&spelling));
    };
    if !meta.is_file() {
        return Err(format!(
            "flag '--{spelling}' names something that is not a regular file; a reference file must \
             be one"
        ));
    }
    if std::fs::File::open(&path).is_err() {
        return Err(unreadable(&spelling));
    }
    Ok(path)
}

/// A DIRECTORY a flag names: resolved like every path ([`resolve_against_cwd`]), and it must be
/// there and be a directory — a typo is misuse; an empty or http(s) value travels as written.
fn caller_directory(flag: &Flag, value: &str) -> Result<String, String> {
    if names_no_path(value) {
        return Ok(value.to_string());
    }
    let path = resolve_against_cwd(value);
    let spelling = flag_spelling(flag.arg);
    match std::fs::metadata(&path) {
        Ok(meta) if meta.is_dir() => Ok(path),
        Ok(_) => Err(format!(
            "flag '--{spelling}' names something that is not a directory"
        )),
        Err(_) => Err(format!(
            "flag '--{spelling}' names a directory that is not there"
        )),
    }
}

/// Resolve every reference file a structured value names under one of `fields`, which the product
/// would otherwise resolve against its OWN directories. Each string there is resolved like a
/// `--path` value.
fn resolve_embedded_paths(
    flag: &Flag,
    fields: &'static [&'static str],
    value: &mut serde_json::Value,
) -> Result<(), String> {
    match value {
        serde_json::Value::Object(members) => {
            for (key, member) in members.iter_mut() {
                if fields.contains(&key.as_str()) {
                    resolve_embedded_path(flag, member)?;
                } else {
                    resolve_embedded_paths(flag, fields, member)?;
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                resolve_embedded_paths(flag, fields, item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// One member a structured value names a reference file under: the string it is, or every string of
/// the array it is.
fn resolve_embedded_path(flag: &Flag, member: &mut serde_json::Value) -> Result<(), String> {
    match member {
        serde_json::Value::String(text) => *text = caller_path(flag, text)?,
        serde_json::Value::Array(items) => {
            for item in items {
                if let serde_json::Value::String(text) = item {
                    *text = caller_path(flag, text)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Upper bound on the file a flag's `@<file>` form may read: a value travels as one argument, so a
/// file far past any command line is a mistaken path.
const MAX_VALUE_FILE_BYTES: u64 = 8 * 1024 * 1024;

/// The text of the file a flag's `@<file>` form names — the ONE read every value form shares. The
/// file must be a REGULAR file of a bounded size: the parse has no timeout, so a pipe would hold
/// the command forever and an endless device would read until memory ran out.
fn value_file_text(spelling: &str, file: &str, what: &str) -> Result<String, String> {
    let unusable = |why: &str| {
        format!(
            "flag '--{spelling}' names a file that {why}; '@<file>' must name a file holding {what}"
        )
    };
    let path = crate::util::expand_tilde(file);
    let Ok(meta) = std::fs::metadata(&path) else {
        return Err(unusable("could not be read"));
    };
    if !meta.is_file() {
        return Err(unusable("is not a regular file"));
    }
    if meta.len() > MAX_VALUE_FILE_BYTES {
        return Err(unusable(&format!(
            "is over {} MB",
            MAX_VALUE_FILE_BYTES / (1024 * 1024)
        )));
    }
    std::fs::read_to_string(&path).map_err(|_| unusable("could not be read"))
}

/// The text the file a value flag's `@<file>` form names holds, without one trailing line break — a
/// file's last newline is the file's, not the value's.
fn text_from_file(spelling: &str, file: &str) -> Result<String, String> {
    let text = value_file_text(spelling, file, "the value")?;
    Ok(text
        .strip_suffix('\n')
        .map_or(text.as_str(), |rest| {
            rest.strip_suffix('\r').unwrap_or(rest)
        })
        .to_string())
}

/// Read the file a `Structured` flag's `@<file>` form names and take the JSON it holds; a file it
/// cannot use is misuse, the reason naming the FLAG, not the path.
fn json_from_file(flag: &Flag, file: &str) -> Result<serde_json::Value, String> {
    let spelling = flag_spelling(flag.arg);
    let text = value_file_text(&spelling, file, "the value")?;
    serde_json::from_str(&text).map_err(|_| {
        format!(
            "flag '--{spelling}' names a file that does not hold the value; '@<file>' must \
             name a file holding it as JSON"
        )
    })
}

fn list_entries_from_file(flag: &Flag, file: &str) -> Result<Vec<serde_json::Value>, String> {
    let spelling = flag_spelling(flag.arg);
    let text = value_file_text(&spelling, file, "the entries as a JSON array")?;
    match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(serde_json::Value::Array(entries))
            if entries.iter().all(serde_json::Value::is_string) =>
        {
            Ok(entries)
        }
        _ => Err(format!(
            "flag '--{spelling}' names a file that does not hold the entries; '@<file>' must name \
             a file holding them as a JSON array of strings"
        )),
    }
}

fn exit_class_help() -> &'static str {
    "\nExit codes:\n  0  the operation was carried out\n  1  the product took the call and it did \
     not go through — it refused the call, carried it out only in part, or the exchange was severed \
     after it went out (an operation that may be under way is never the environment's class)\n  2  \
     the environment — nothing ran: the product is not up, its channel was not reachable, or it was \
     in no state to take the call on\n  3  this command rejected the call itself, before the product \
     was asked\nA script reads the exit code, not the text: a call the product judged prints its own \
     words on stdout — a refusal often beginning \"usage:\" — so the code says whether the operation \
     was carried out, not how far it got.\n"
}

/// What one of these command lines IS — shared by every help. `excepted` qualifies the sentence
/// that asks for the instance.
fn running_contract_help(excepted: &str) -> String {
    format!(
        "\nA frontend onto the RUNNING product, acting with the \
         owner's authority and with no agent session behind it: the operation is carried into the \
         instance that is already up and the product itself runs it there — the same validation, and \
         the same immediate effect (a value it writes is in use at once, with no restart). The product \
         must be running{excepted}: there is no way to run these operations against its stores directly.\n"
    )
}

/// What a static-text operation's help says instead of the running contract: this command answers
/// it itself ([`StaticText`]).
const LOCAL_TEXT_CONTRACT_HELP: &str = "\nA text this command carries itself, printed word for \
     word: it needs no running instance, no lock and no source tree, and the tool of the same \
     surface returns the same text.\n";

/// Where the two streams go — shared by every help, like the contract blocks.
const OUTPUT_HELP: &str = "\nOutput:\n  stdout  the product's answer, word for word\n  stderr  \
     this command's own diagnostics\n";

/// How a value may be given from a file — shared by the family and operation helps, because the
/// form belongs to this command line rather than to any family's flags.
const VALUE_FILE_HELP: &str = "\nValues:\n  A plain value, a list, a path list or a structure may \
     also be given from a FILE by writing `@<file>`: a plain value is the file's whole text (without \
     one trailing line break), while a list, a path list and a structure must hold JSON there. \
     Write `./@…` for a value that itself begins with `@` — the `./` is dropped and no file is read. \
     Every other kind takes no file form: a single path and the destination among them.\n";

fn producing_help() -> String {
    let mut out = String::from("\nWhere produced files go:\n");
    out.push_str(&flag_rows(std::iter::once(&OUTPUT_DIR_FLAG)));
    out.push_str(
        "\nThe names are this command's own: a free one is chosen so nothing already there is \
         overwritten, and an operation producing several files puts all of them there. The \
         destination is refused when it is the product's own data directory or one of its temporary \
         areas, because the product's own cleanup would take a file left there.\n\nPaths:\n  Every \
         path this command takes as a flag — the destination, a reference file, and every path a \
         value carries, a structured value's own included — is resolved where this command runs: a \
         relative one in the directory it was run in, and `~` against your home directory. A path \
         that names a reference file must be there and readable unless empty or an http(s) address.\n",
    );
    out
}

fn family_help(family: &Family) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "mahbot {} — {}", family.word, family.purpose);
    match family.surface {
        Surface::Operations(operations) => {
            // Named from the operation list alone: the help must not load any static text to say
            // which operations skip the instance.
            let static_texts: Vec<String> = operations
                .iter()
                .filter_map(|operation| static_text(family, operation))
                .map(|text| format!("`{}`", text.action()))
                .collect();
            let excepted = match static_texts.as_slice() {
                [] => String::new(),
                [only] => format!(
                    " for everything but {only}, which it prints itself and answers with no instance"
                ),
                many => format!(
                    " for everything but the texts it prints itself, {}, which it answers with no \
                     instance",
                    many.join(" and ")
                ),
            };
            out.push_str(&running_contract_help(&excepted));
            let _ = write!(
                out,
                "\nEvery operation below that crosses to the product is carried out there, by the \
                 same code the owner's assistant runs — so this command line brings no behaviour of \
                 its own."
            );
            let _ = write!(out, "\nUsage: {}\n", family_syntax(family));
            out.push_str("\nOperations:\n");
            out.push_str(&crate::util::aligned_rows(
                operations
                    .iter()
                    .map(|operation| (operation_word(operation), operation.purpose)),
            ));
            if produces_files(family) {
                out.push_str(&producing_help());
            }
            out.push_str(if produces_files(family) {
                "\nFlags:\n  The destination above applies to every operation that carries the \
                 destination flag; every other flag belongs to the operation whose argument it \
                 names.\n\n  -h, --help  Print this help and exit\n"
            } else {
                "\nFlags:\n  None are common to every operation: a flag belongs to the operation \
                 whose argument it names.\n\n  -h, --help  Print this help and exit\n"
            });
        }
        Surface::Standalone(flags) => {
            out.push_str(&running_contract_help(""));
            let _ = write!(out, "\nUsage: {}\n", family_syntax(family));
            if produces_files(family) {
                out.push_str(&producing_help());
            }
            out.push_str("\nFlags:\n");
            out.push_str(&flag_table(flags));
        }
    }
    out.push_str(exit_class_help());
    out.push_str(OUTPUT_HELP);
    out.push_str(VALUE_FILE_HELP);
    // Where the whole surface is written down: the asset a `reference` operation prints, here and
    // with no instance behind it. The hint names `reference` because that is the operation it
    // means.
    if publishes_reference(family) {
        let _ = writeln!(
            out,
            "\nEvery action and field in full: run 'mahbot {} reference'.",
            family.word
        );
    }
    out
}

/// Whether `family` publishes a `reference` — the text its help closes by naming.
fn publishes_reference(family: &Family) -> bool {
    family.reference.is_some()
}

/// A flag's purpose with the shared vocabulary filled in, from the rules themselves, so the help
/// cannot drift from the schema.
fn flag_purpose(flag: &Flag) -> String {
    flag.purpose
        .replace("{{pdf_metadata_fields}}", &pdf_metadata_fields_spelled())
        .replace("{{pdf_date_format}}", crate::document::pdf_date_format())
}

/// The description fields spelled for a model-facing sentence, in the engine's order, each in
/// backticks and joined as a list.
fn pdf_metadata_fields_spelled() -> String {
    let keys: Vec<String> = document_engine::vocabulary::pdf_metadata_fields()
        .iter()
        .map(|field| format!("`{}`", field.key))
        .collect();
    crate::util::listed(&keys, "and")
}

/// One flag as a row of the help table: its spelling with its value, and its purpose.
fn flag_row(flag: &Flag) -> (String, String) {
    let mut spelling = format!("--{}", flag_spelling(flag.arg));
    match flag.kind {
        FlagKind::Value => spelling.push_str(" <value>"),
        FlagKind::Text => spelling.push_str(" <text>"),
        FlagKind::Path
        | FlagKind::UncheckedPath
        | FlagKind::AddressOrPath
        | FlagKind::Directory => {
            spelling.push_str(" <path>");
        }
        FlagKind::Number => spelling.push_str(" <number>"),
        FlagKind::List => spelling.push_str(" <value> (repeatable; empty clears the list)"),
        FlagKind::PathList => {
            spelling.push_str(" <path> (repeatable; empty clears the list)");
        }
        FlagKind::Structured(_) => spelling.push_str(" <json>"),
        FlagKind::Present => spelling.push_str("[=<true|false>]"),
        FlagKind::Destination => spelling.push_str(" <dir>"),
    }
    (spelling, flag_purpose(flag))
}

fn flag_rows<'a>(flags: impl IntoIterator<Item = &'a Flag>) -> String {
    crate::util::aligned_rows(flags.into_iter().map(flag_row))
}

/// The flag table closes with the `-h` row every help carries.
fn flag_table(flags: &[Flag]) -> String {
    crate::util::aligned_rows(
        flags
            .iter()
            .filter(|flag| !matches!(flag.kind, FlagKind::Destination))
            .map(flag_row)
            .chain(std::iter::once((
                "-h, --help".to_string(),
                "Print this help and exit".to_string(),
            ))),
    )
}

/// `mahbot <word> <operation> -h`: what one operation does and the flags it takes — plus the
/// contract it really has.
fn operation_help(family: &Family, operation: &Operation) -> String {
    let word = operation_word(operation);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "mahbot {} {} — {}",
        family.word, word, operation.purpose
    );
    let _ = write!(out, "\nUsage: mahbot {} {} [flags]\n", family.word, word);
    if operation
        .flags
        .iter()
        .any(|flag| matches!(flag.kind, FlagKind::Destination))
    {
        out.push_str(&producing_help());
    }
    out.push_str("\nFlags:\n");
    out.push_str(&flag_table(operation.flags));
    // A static text is answered here, so the running contract would promise an instance this
    // operation never asks for.
    let contract = if static_text(family, operation).is_some() {
        LOCAL_TEXT_CONTRACT_HELP.to_string()
    } else {
        running_contract_help("")
    };
    out.push_str(&contract);
    out.push_str(exit_class_help());
    out.push_str(OUTPUT_HELP);
    out.push_str(VALUE_FILE_HELP);
    out
}

/// The action a family answers with its own reference asset, printed here.
const REFERENCE: &str = "reference";

const ABOUT: &str = "about";

#[derive(Clone, Copy)]
enum StaticText {
    About,
    Family(&'static str),
}

impl StaticText {
    const fn action(self) -> &'static str {
        match self {
            Self::Family(_) => REFERENCE,
            Self::About => ABOUT,
        }
    }

    /// The text itself. Every variant is static, so printing it here is what makes the terminal's
    /// bytes and the tool's the same, and lets it answer with the product stopped.
    fn text(self) -> String {
        match self {
            Self::About => crate::settings::about().to_string(),
            Self::Family(asset) => crate::prompt::load_prompt(asset),
        }
    }
}

/// The static text `operation` answers with — `None` for every operation carried to the running
/// product.
fn static_text(family: &Family, operation: &Operation) -> Option<StaticText> {
    match operation.action {
        REFERENCE => family.reference.map(StaticText::Family),
        ABOUT => Some(StaticText::About),
        _ => None,
    }
}

/// What a static text is printed as: its own bytes without the one trailing line break, which
/// [`crate::util::print_stdout`] puts back.
pub(crate) fn printed_line(text: &str) -> &str {
    text.strip_suffix('\n').unwrap_or(text)
}

/// Run one family's command line, returning the process exit code.
///
/// The product's answer goes to STDOUT exactly as it worded it; everything this command says on its
/// own goes to STDERR, help to stdout, and the exit code is what a script reads ([`Exit`]).
pub async fn run(cli: Cli, args: &[String]) -> i32 {
    let family = cli.0;
    let (parsed, flags) = match family.surface {
        Surface::Operations(operations) => {
            let Some(named) = args.first().map(String::as_str) else {
                return misuse(family.word, "no operation was given");
            };
            if grammar::is_help(named) {
                crate::util::print_stdout(&family_help(family));
                return Exit::Ok.code();
            }
            let Some(operation) = operations
                .iter()
                .find(|operation| operation_word(operation) == named)
            else {
                return misuse(family.word, &format!("unknown operation '{named}'"));
            };
            match parse_flags(Some(operation.action), named, operation.flags, &args[1..]) {
                Ok(Tail::Call(parsed)) => {
                    // Static text — a family's reference or the README — is answered HERE, the
                    // way `-h` is: no storage root, no lock and no call, and both routes print the
                    // same bytes.
                    if let Some(text) = static_text(family, operation) {
                        crate::util::print_stdout(printed_line(&text.text()));
                        return Exit::Ok.code();
                    }
                    (parsed, operation.flags)
                }
                // A `-h` where a flag could stand is this operation's help, turning a would-be
                // usage error into help. Where a VALUE stands it is that value instead.
                Ok(Tail::Help) => {
                    crate::util::print_stdout(&operation_help(family, operation));
                    return Exit::Ok.code();
                }
                Err(reason) => return misuse(family.word, &reason),
            }
        }
        // The family word IS the operation and the tool takes no `action`, so the first token is
        // already a flag: a bare `mahbot read` reads nothing and the product refuses it as the
        // missing path.
        Surface::Standalone(flags) => {
            // A lone `reference` is the family's own on-demand text, answered here the way `-h` is:
            // a word that stands where a flag must, so it can never be a value. Only a family that
            // ships one answers it.
            if args.len() == 1
                && args[0] == REFERENCE
                && let Some(asset) = family.reference
            {
                let text = crate::prompt::load_prompt(asset);
                crate::util::print_stdout(printed_line(&text));
                return Exit::Ok.code();
            }
            match parse_flags(None, family.word, flags, args) {
                Ok(Tail::Call(parsed)) => (parsed, flags),
                Ok(Tail::Help) => {
                    crate::util::print_stdout(&family_help(family));
                    return Exit::Ok.code();
                }
                Err(reason) => return misuse(family.word, &reason),
            }
        }
    };
    let tool = family.tool;

    // The destination, like the words: an operation that writes into it takes it from there, and a
    // place it cannot write into is misuse, judged before the probe.
    let output_dir = match destination(flags, &parsed) {
        Ok(dir) => dir,
        Err(reason) => return misuse(family.word, &reason),
    };

    // These commands act ON the running product and cannot run otherwise, so the storage root and
    // the instance lock are settled before anything is sent.
    let root = match running_root(family.word).await {
        Ok(root) => root,
        Err(code) => return code,
    };

    // The workspace family's board, ticket, comment and archive operations share the main page's
    // typed surface instead of the tool channel.
    if family.word == "workspace" {
        match workspace_surface_request(&parsed.args) {
            Ok(Some(request)) => {
                return run_workspace_surface(family.word, &parsed.args, request, &root).await;
            }
            Ok(None) => {}
            Err(reason) => {
                crate::util::print_stdout(&reason);
                return Exit::Failed.code();
            }
        }
    }

    // The agents family's `list` uses the surface's one active-agents query.
    if family.word == "agents"
        && parsed
            .args
            .get("action")
            .and_then(serde_json::Value::as_str)
            == Some("list")
    {
        return run_agents_list(&root).await;
    }

    let call = CallRequest {
        tool: tool.to_string(),
        args: parsed.args,
        output_dir,
    };
    let decision = verdict(
        family.word,
        crate::db::ipc::ipc_call_with_wait(&root, &call).await,
    );
    report_verdict(decision)
}

/// The running product's storage root, or the class to exit with when there is none to send to.
///
/// The probe is the same fail-closed one `mahbot debug` routes on: an `Unknown` lock is never read
/// as "no instance is running". A FREE lock is not that either — a product restarting releases it
/// for the seconds the replacement needs — so it is ridden out over
/// `MAHBOT_IPC_BOUND_TIMEOUT_SECS`.
async fn running_root(word: &str) -> Result<std::path::PathBuf, i32> {
    let root = match crate::config::default_config_dir() {
        Ok(root) => root,
        Err(e) => {
            crate::util::print_stderr(&format!(
                "mahbot {word}: cannot resolve the storage root: {e:#}"
            ));
            return Err(Exit::Environment.code());
        }
    };
    let deadline = std::time::Instant::now() + crate::db::ipc::ipc_bound_timeout();
    let mut attempt = 0usize;
    loop {
        match crate::util::lock::instance_lock_state_settled(&root) {
            InstanceLockState::Held => return Ok(root),
            InstanceLockState::Free if std::time::Instant::now() >= deadline => {
                crate::util::print_stderr(&format!(
                    "mahbot {word}: no instance is running against {} — these commands act on the \
                     running product: start mahbot and try again",
                    root.display()
                ));
                return Err(Exit::Environment.code());
            }
            InstanceLockState::Unknown(e) if std::time::Instant::now() >= deadline => {
                crate::util::print_stderr(&format!(
                    "mahbot {word}: cannot tell whether a mahbot instance holds {} ({e}) — an \
                     operation is only ever sent to a running product, so none was sent",
                    root.display()
                ));
                return Err(Exit::Environment.code());
            }
            InstanceLockState::Free | InstanceLockState::Unknown(_) => {}
        }
        tokio::time::sleep(crate::db::ipc::retry_backoff(attempt)).await;
        attempt += 1;
    }
}

pub(crate) fn misuse(word: &str, reason: &str) -> i32 {
    crate::util::print_stderr(&format!("mahbot {word}: {reason}"));
    crate::util::print_stderr(&format!("run 'mahbot {word} -h' for usage."));
    Exit::Usage.code()
}

enum AskTail {
    Help,
    Call(serde_json::Value),
}

/// Run `mahbot ask`, returning the process exit code. It judges its own syntax ([`parse_ask`]) and
/// its own answer streams ([`ask_verdict`]).
pub async fn run_ask(args: &[String]) -> i32 {
    let parsed = match parse_ask(args) {
        Ok(AskTail::Help) => {
            crate::util::print_stdout(&ask_help());
            return Exit::Ok.code();
        }
        Ok(AskTail::Call(args)) => args,
        Err(reason) => return misuse(crate::ask::OPERATION, &reason),
    };
    let root = match running_root(crate::ask::OPERATION).await {
        Ok(root) => root,
        Err(code) => return code,
    };
    let call = CallRequest {
        tool: crate::ask::OPERATION.to_string(),
        args: parsed,
        output_dir: None,
    };
    let decision = ask_verdict(crate::db::ipc::ipc_call_with_wait(&root, &call).await);
    report_verdict(decision)
}

/// Parse `mahbot ask`'s own command line. Its `--turn` is bespoke — the value always begins with a
/// role and a colon, and the ordinary list file form does not apply — so this command judges its
/// own syntax. `--extract` keeps the ordinary `@<file>` form, whose unreadable file is this
/// command's misuse.
fn parse_ask(tokens: &[String]) -> Result<AskTail, String> {
    let mut turns: Vec<crate::ask::AskTurn> = Vec::new();
    let mut extract: Option<String> = None;
    let mut rest = tokens.iter();
    while let Some(token) = rest.next() {
        let (name, inline) = match grammar::read_token(token)? {
            grammar::Token::Help => return Ok(AskTail::Help),
            grammar::Token::Flag { name, inline } => (name, inline),
        };
        let value = grammar::flag_value(name, inline, &mut rest)?;
        match name {
            "turn" => turns.push(turn_of(&value)?),
            "extract" => {
                if extract.is_some() {
                    return Err(grammar::repeated_flag(name));
                }
                extract = Some(schema_of(&value, name)?);
            }
            other => return Err(grammar::unknown_flag(other, crate::ask::OPERATION)),
        }
    }
    if turns.is_empty() {
        return Err(
            "no turns were given — one conversation is at least one `--turn <role>:<content>`"
                .to_string(),
        );
    }
    let args = crate::ask::AskArgs { turns, extract };
    Ok(AskTail::Call(serde_json::to_value(args).map_err(|e| {
        format!("the arguments could not be written for the product: {e}")
    })?))
}

/// One `--turn` value: the role, a colon, then literal text or `@<file>`. Only the FIRST colon
/// separates them, so a content may hold colons freely. A relative path resolves where this command
/// runs.
fn turn_of(value: &str) -> Result<crate::ask::AskTurn, String> {
    let (role, content) = value.split_once(':').ok_or_else(|| {
        "a `--turn` value is '<role>:<content>' — the role (system, user or assistant), a colon, \
         then the content"
            .to_string()
    })?;
    if crate::ask::turn_role(role).is_none() {
        return Err(format!(
            "'{role}' is not a turn's role — the roles are {}",
            crate::ask::TURN_ROLES
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if content.is_empty() {
        return Err("a `--turn` content is empty — give it text or `@<file>`".to_string());
    }
    let (text, file) = if let Some(literal) = content.strip_prefix("./@") {
        (Some(format!("@{literal}")), None)
    } else if let Some(file) = content.strip_prefix('@') {
        (None, Some(caller_address_or_path(file)))
    } else {
        (Some(content.to_string()), None)
    };
    Ok(crate::ask::AskTurn {
        role: role.to_string(),
        text,
        file,
    })
}

fn schema_of(value: &str, flag: &str) -> Result<String, String> {
    if let Some(literal) = value.strip_prefix("./@") {
        return Ok(format!("@{literal}"));
    }
    match value.strip_prefix('@') {
        Some(file) => text_from_file(flag, file),
        None => Ok(value.to_string()),
    }
}

/// `ask`'s own reading of one attempt: [`verdict`]'s, except that the cut answer's diagnostic names
/// the cut instead of the generic "carried out only in part".
fn ask_verdict(attempt: CallAttempt) -> Verdict {
    let cut =
        matches!(&attempt, CallAttempt::Answered(reply) if reply.outcome == CallOutcome::Partial);
    let mut decision = verdict(crate::ask::OPERATION, attempt);
    if cut {
        decision.diagnostic = Some(
            "mahbot ask: the model stopped at its output limit, so the answer above is cut and is \
             not the whole answer"
                .to_string(),
        );
    }
    decision
}

/// `mahbot ask -h`: one conversation, one answer, its own streams and exit classes. It states the
/// shared contract, exit classes and output block, so no two helps word the skeleton differently.
fn ask_help() -> String {
    let mut out =
        String::from("mahbot ask — one conversation, one answer, from the command line\n");
    out.push_str(&running_contract_help(""));
    out.push_str(
        "\nUsage: mahbot ask --turn <role>:<content> [--turn <role>:<content> ...] \
         [--extract <schema>]\n\n\
         One conversation sent to the model — retried on failure and continued when a reply \
         carries only reasoning — with no session, no agent, no tools and no saved transcript. \
         The answer is printed on standard output. The turns are sent in the order given, and \
         that order IS the conversation.\n",
    );
    out.push_str(
        "\nFlags:\n  \
         --turn <role>:<content>  One turn — the role (system, user or assistant), a colon, then \
         the content. Repeat it for each turn, in order; only the first colon separates the role \
         from the content. The content is literal text, or `@<file>` naming a file the product's \
         own reader reads — its text, and every picture the reading yields. A picture is attached \
         only in a user turn: a picture in a system or assistant turn is refused. A video becomes \
         its transcript and its frame grids, never a video. Write `./@…` for literal text that \
         itself begins with `@`; a content that does not begin with `@` is literal even when it \
         names an existing file. This flag takes no file form of its own.\n  \
         --extract <schema>       A JSON schema, inline or as `@<file>`: the finished answer is \
         turned into a JSON document matching it by a separate model call. When that document \
         cannot be produced the command fails rather than printing the prose answer.\n  \
         -h, --help               Print this help and exit\n",
    );
    out.push_str(
        "\nModel:\n  Always the worker model slot; there is no flag to choose another. The call \
         uses the product's ordinary retry ladder and per-attempt idle timeout, and it is not \
         cancelled when this command is interrupted.\n",
    );
    out.push_str(
        "\nPaths:\n  A `@` path in a turn is resolved where this command runs — a relative one in \
         the directory it was run in, and `~` against your home directory — never against the \
         running product's own working directory. `--extract @<file>` is the ordinary flag file \
         form and is read here; an unreadable one is this command's misuse, while an unreadable \
         turn file is the product's refusal.\n",
    );
    out.push_str(exit_class_help());
    out.push_str(
        "\nEvery failure leaves standard output empty and its reason on standard error, so a \
         caller reading a pipe can tell an answer from a failure. Two exceptions, both printed on \
         standard output: a schema the product refuses is its own `usage:` sentence, and an answer \
         cut at the model's output limit is printed with the cut reported on standard error.\n",
    );
    out.push_str(OUTPUT_HELP);
    out.push_str(
        "\nThis command writes no files: a picture a reading yields is held for the request and \
         written nowhere you can see.\n",
    );
    out
}

enum ChatTail {
    Surface(SurfaceRequest),
    /// `send as`: a chat message whose local files upload as media before the send.
    ChatSend(Box<ChatSendPlan>),
    /// `send to` stays outside the surface: a system note into a user's chat.
    Call(serde_json::Value),
}

/// A parsed `chat send as`: the text with local file markers removed, and the files to upload.
struct ChatSendPlan {
    identity: Identity,
    text: String,
    uploads: Vec<ChatUpload>,
    reply_to: Option<i64>,
    idempotency_key: Option<String>,
    channel: Option<String>,
    correlation: Option<String>,
}

/// One local file a `chat send as` marker named, to upload before the send.
#[derive(Debug)]
struct ChatUpload {
    kind: crate::surface::MediaKind,
    path: std::path::PathBuf,
    name: String,
}

/// Run `mahbot update`, returning the process exit code: request a self-update of the running
/// product through the surface's update-request operation.
pub async fn run_update(args: &[String]) -> i32 {
    if let Some(first) = args.first() {
        if grammar::is_help(first) {
            crate::util::print_stdout(
                "Usage: mahbot update\n\n\
                 Request a self-update of the running product. Refused when an update is already \
                 in progress or none is available; otherwise the update runs in the background and \
                 restarts the daemon.\n",
            );
            return Exit::Ok.code();
        }
        return misuse("update", "unexpected argument");
    }
    let root = match running_root("update").await {
        Ok(root) => root,
        Err(code) => return code,
    };
    let request = SurfaceRequest {
        identity: Identity::admin(),
        op: SurfaceOp::UpdateRequest { origin: None },
    };
    let attempt = crate::db::ipc::ipc_surface_with_wait(&root, &request).await;
    let decision = surface_verdict("update", attempt, false, |response| {
        if matches!(response, SurfaceResponse::NotAdmin) {
            return Err(crate::self_update::ADMIN_ONLY_CMD_MSG.to_string());
        }
        let outcome = response.into_update_outcome()?;
        match outcome {
            crate::surface::UpdateOutcome::Requested => {
                Ok(crate::self_update::UPDATE_TRIGGERED_MSG.to_string())
            }
            crate::surface::UpdateOutcome::InProgress => {
                Err(crate::self_update::UPDATE_IN_PROGRESS_MSG.to_string())
            }
            crate::surface::UpdateOutcome::Unavailable => {
                Err(crate::self_update::UPDATE_UNAVAILABLE_MSG.to_string())
            }
            crate::surface::UpdateOutcome::CargoMissing { reason } => {
                Err(format!("Cannot start the update: {reason}"))
            }
        }
    });
    report_verdict(decision)
}

/// Run `mahbot chat`, returning the process exit code. It judges its own syntax ([`parse_chat`]).
pub async fn run_chat(args: &[String]) -> i32 {
    let parsed = match parse_chat(args) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            crate::util::print_stdout(&chat_help());
            return Exit::Ok.code();
        }
        Err(reason) => return misuse("chat", &reason),
    };
    let root = match running_root("chat").await {
        Ok(root) => root,
        Err(code) => return code,
    };
    match parsed {
        ChatTail::Surface(request) => {
            let is_read = request.op.is_read();
            let attempt = crate::db::ipc::ipc_surface_with_wait(&root, &request).await;
            report_verdict(surface_verdict(
                "chat",
                attempt,
                is_read,
                render_chat_response,
            ))
        }
        ChatTail::ChatSend(plan) => run_chat_send(&root, *plan).await,
        ChatTail::Call(args) => {
            let call = CallRequest {
                tool: "chat".to_string(),
                args,
                output_dir: None,
            };
            let decision = verdict(
                "chat",
                crate::db::ipc::ipc_call_with_wait(&root, &call).await,
            );
            report_verdict(decision)
        }
    }
}

/// Upload any local files a `chat send as` named, then send the one chat message.
async fn run_chat_send(root: &std::path::Path, plan: ChatSendPlan) -> i32 {
    let mut media = Vec::with_capacity(plan.uploads.len());
    let mut uploaded_ids = Vec::with_capacity(plan.uploads.len());
    for upload in plan.uploads {
        let bytes = match upload_bytes(&upload).await {
            Ok(bytes) => bytes,
            Err(error) => {
                discard_media(root, &plan.identity, &uploaded_ids).await;
                return misuse("chat", &error);
            }
        };
        let request = SurfaceRequest {
            identity: plan.identity.clone(),
            op: SurfaceOp::MediaUpload(crate::surface::MediaUpload {
                kind: upload.kind,
                name: upload.name,
                mime: None,
                bytes,
            }),
        };
        let response = match call_surface_request("chat", root, &request).await {
            Ok(response) => response,
            Err(failure) => {
                if failure.definite {
                    discard_media(root, &plan.identity, &uploaded_ids).await;
                }
                return report_verdict(failure.verdict);
            }
        };
        let SurfaceResponse::MediaUpload(reference) = response else {
            discard_media(root, &plan.identity, &uploaded_ids).await;
            return report_verdict(unexpected_answer_verdict());
        };
        uploaded_ids.push(reference.id.clone());
        media.push(reference);
    }
    let request = SurfaceRequest {
        identity: plan.identity.clone(),
        op: SurfaceOp::ChatSend(ChatSendRequest {
            parts: vec![crate::surface::ChatSendPart {
                text: plan.text,
                media,
                ..crate::surface::ChatSendPart::default()
            }],
            reply_to: plan.reply_to,
            idempotency_key: plan.idempotency_key,
            channel: plan.channel,
            correlation: plan.correlation,
            ..ChatSendRequest::default()
        }),
    };
    let response = match call_surface_request("chat", root, &request).await {
        Ok(response) => response,
        Err(failure) => {
            if failure.definite {
                discard_media(root, &plan.identity, &uploaded_ids).await;
            }
            return report_verdict(failure.verdict);
        }
    };
    // Acceptance consumes the uploads; any other answer — an unknown account or an unexpected
    // response — leaves them unsent, so discard them here.
    if !matches!(
        response,
        SurfaceResponse::ChatSend(crate::surface::ChatSendOutcome::Accepted { .. })
    ) {
        discard_media(root, &plan.identity, &uploaded_ids).await;
    }
    let decision = match render_chat_response(response) {
        Ok(answer) => Verdict {
            answer: Some(answer),
            diagnostic: None,
            code: Exit::Ok,
        },
        Err(error) => Verdict {
            answer: Some(error),
            diagnostic: None,
            code: Exit::Failed,
        },
    };
    report_verdict(decision)
}

/// Best-effort discard of uploads that will not be consumed: after a local upload failure, a
/// definite refusal, or any send outcome other than acceptance; one request for all.
async fn discard_media(root: &std::path::Path, identity: &Identity, media_ids: &[String]) {
    if media_ids.is_empty() {
        return;
    }
    let request = SurfaceRequest {
        identity: identity.clone(),
        op: SurfaceOp::MediaDiscard {
            media_ids: media_ids.to_vec(),
        },
    };
    let _ = crate::db::ipc::ipc_surface_with_wait(root, &request).await;
}

async fn upload_bytes(upload: &ChatUpload) -> Result<Vec<u8>, String> {
    let metadata = tokio::fs::metadata(&upload.path)
        .await
        .map_err(|error| format!("Could not attach {}: {error}", upload.name))?;
    if metadata.len() > crate::util::FILE_MAX_BYTES {
        return Err(format!(
            "{} is too large to attach (maximum {} MB)",
            upload.name,
            crate::util::FILE_MAX_BYTES / (1024 * 1024)
        ));
    }
    tokio::fs::read(&upload.path)
        .await
        .map_err(|error| format!("Could not attach {}: {error}", upload.name))
}

fn render_chat_response(response: SurfaceResponse) -> Result<String, String> {
    match response {
        SurfaceResponse::ChatHistory { messages } => Ok(render_history(&messages)),
        SurfaceResponse::ChatState(state) => Ok(render_state(&state)),
        SurfaceResponse::ChatSend(outcome) => render_chat_send(&outcome),
        _ => Err(UNEXPECTED_ANSWER.to_string()),
    }
}

fn direction_name(direction: crate::ChatDirection) -> &'static str {
    match direction {
        crate::ChatDirection::User => crate::chat::DIRECTION_USER,
        crate::ChatDirection::Agent => crate::chat::DIRECTION_AGENT,
        crate::ChatDirection::System => crate::chat::DIRECTION_SYSTEM,
    }
}

fn render_history(messages: &[crate::surface::ChatMessage]) -> String {
    if messages.is_empty() {
        return "No messages.".to_string();
    }
    messages
        .iter()
        .map(|message| {
            let direction = direction_name(message.direction);
            let mut header = format!(
                "#{} {} {} channel={}",
                message.id, direction, message.created_at, message.channel
            );
            if message.direction == crate::ChatDirection::User {
                let _ = write!(header, " status={}", message.status);
            }
            if let Some(finished) = &message.finished_at {
                let _ = write!(header, " finished={finished}");
            }
            if let Some(reply_to) = message.reply_to {
                let _ = write!(header, " reply-to={reply_to}");
            }
            let _ = write!(header, " thread={}", message.thread);
            format!("{header}\n{}", message.plain_text())
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn render_state(state: &crate::surface::ChatState) -> String {
    let conversation = state.conversation.as_deref().unwrap_or("no chat yet");
    let turn = if state.turn_running {
        "running"
    } else {
        "idle"
    };
    let active_rows = if state.active_rows.is_empty() {
        "0".to_string()
    } else {
        let rows = state
            .active_rows
            .iter()
            .map(|row| format!("#{}:{}", row.id, row.status))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{} ({rows})", state.active_rows.len())
    };
    let live_agents = if state.live { conversation } else { "none" };
    let last_activity = state.activity_at.as_deref().unwrap_or("none");
    format!(
        "chat: {}\nconversation: {conversation}\nturn: {turn}\nactive rows: {active_rows}\n\
         live agents: {live_agents}\nlast activity: {last_activity}\nmessages: {}\ntokens: {}\n\
         context block: {}",
        state.user, state.message_count, state.token_length, state.context_block_len
    )
}

fn render_chat_send(outcome: &crate::surface::ChatSendOutcome) -> Result<String, String> {
    match outcome {
        crate::surface::ChatSendOutcome::Accepted {
            message,
            duplicate,
            notices,
            ..
        } => {
            let mut answer = if *duplicate {
                format!("Already accepted — message id {}.", message.id)
            } else {
                format!("Sent — message id {}.", message.id)
            };
            for notice in notices {
                answer.push('\n');
                answer.push_str(notice);
            }
            Ok(answer)
        }
        crate::surface::ChatSendOutcome::UnknownAccount => {
            Err("the account is not registered with MahBot".to_string())
        }
    }
}

/// Parse `mahbot chat`'s own command line: `history`, `state`, and `send as`/`send to`, each with
/// its own flags and, for sending, the remaining tokens joined as the message text. `Ok(None)` is a
/// help request.
fn parse_chat(tokens: &[String]) -> Result<Option<ChatTail>, String> {
    let mut rest = tokens.iter();
    let Some(operation) = rest.next() else {
        return Err("no operation was given — one of: history, state, send".to_string());
    };
    if grammar::is_help(operation) {
        return Ok(None);
    }
    match operation.as_str() {
        "history" => parse_chat_history(&mut rest),
        "state" => parse_chat_state(&mut rest),
        "send" => {
            let Some(direction) = rest.next() else {
                return Err("`send` needs a direction — 'as' or 'to'".to_string());
            };
            if grammar::is_help(direction) {
                return Ok(None);
            }
            let action = match direction.as_str() {
                "as" => "send_as",
                "to" => "send_to",
                other => {
                    return Err(format!(
                        "unknown send direction '{other}' — use 'as' or 'to'"
                    ));
                }
            };
            parse_chat_send(action, &mut rest)
        }
        other => Err(format!(
            "unknown operation '{other}' — the operations are history, state and send"
        )),
    }
}

fn parse_chat_history(rest: &mut std::slice::Iter<'_, String>) -> Result<Option<ChatTail>, String> {
    let mut user = crate::users::ADMIN_USER_NAME.to_string();
    let mut limit = None;
    let mut before = None;
    let mut after = None;
    let mut thread = None;
    while let Some(token) = rest.next() {
        let (name, inline) = match grammar::read_token(token)? {
            grammar::Token::Help => return Ok(None),
            grammar::Token::Flag { name, inline } => (name, inline),
        };
        let value = grammar::flag_value(name, inline, rest)?;
        match name {
            "user" => user = value,
            "limit" => limit = Some(chat_number(name, &value, "rows")?),
            "before" => before = Some(chat_number(name, &value, "ids")?),
            "after" => after = Some(chat_number(name, &value, "ids")?),
            "thread" => thread = Some(chat_number(name, &value, "ids")?),
            other => return Err(grammar::unknown_flag(other, "chat history")),
        }
    }
    Ok(Some(ChatTail::Surface(SurfaceRequest {
        identity: Identity::for_account(user),
        op: SurfaceOp::ChatHistory {
            query: ChatHistoryQuery {
                limit,
                before,
                after,
                thread,
            },
        },
    })))
}

fn parse_chat_state(rest: &mut std::slice::Iter<'_, String>) -> Result<Option<ChatTail>, String> {
    let mut user = crate::users::ADMIN_USER_NAME.to_string();
    while let Some(token) = rest.next() {
        let (name, inline) = match grammar::read_token(token)? {
            grammar::Token::Help => return Ok(None),
            grammar::Token::Flag { name, inline } => (name, inline),
        };
        let value = grammar::flag_value(name, inline, rest)?;
        match name {
            "user" => user = value,
            other => return Err(grammar::unknown_flag(other, "chat state")),
        }
    }
    Ok(Some(ChatTail::Surface(SurfaceRequest {
        identity: Identity::for_account(user),
        op: SurfaceOp::ChatState,
    })))
}

fn parse_chat_send(
    action: &str,
    rest: &mut std::slice::Iter<'_, String>,
) -> Result<Option<ChatTail>, String> {
    let mut user = crate::users::ADMIN_USER_NAME.to_string();
    let mut reply_to = None;
    let mut idempotency_key = None;
    let mut text: Vec<String> = Vec::new();
    while let Some(token) = rest.next() {
        if grammar::is_help(token) {
            return Ok(None);
        }
        if token == "--" {
            text.extend(rest.cloned());
            break;
        }
        let Ok(grammar::Token::Flag { name, inline }) = grammar::read_token(token) else {
            text.push(token.clone());
            text.extend(rest.cloned());
            break;
        };
        let value = grammar::flag_value(name, inline, rest)?;
        match name {
            "user" => user = value,
            "reply-to" => reply_to = Some(chat_number(name, &value, "ids")?),
            "idempotency-key" => idempotency_key = Some(value),
            other => return Err(grammar::unknown_flag(other, "chat send")),
        }
    }
    if text.is_empty() {
        return Err(
            "no message text was given — the message is one or more tokens after the flags"
                .to_string(),
        );
    }
    let raw_text = text.join(" ");
    if action == "send_to" {
        let mut args = chat_args(action, &user);
        args.insert(
            "text".to_string(),
            serde_json::json!(resolve_chat_media_paths(&raw_text)),
        );
        if let Some(value) = reply_to {
            args.insert("reply_to".to_string(), serde_json::json!(value));
        }
        if let Some(value) = idempotency_key {
            args.insert("idempotency_key".to_string(), serde_json::json!(value));
        }
        return Ok(Some(ChatTail::Call(serde_json::Value::Object(args))));
    }
    let (text, uploads) = split_local_uploads(&raw_text)?;
    Ok(Some(ChatTail::ChatSend(Box::new(ChatSendPlan {
        identity: Identity::for_account(user),
        text,
        uploads,
        reply_to,
        idempotency_key,
        channel: Some(crate::chat::CHANNEL_CHAT_API.to_string()),
        correlation: None,
    }))))
}

/// Split the local-file media markers out of a send's text into uploads; URLs, inline payloads,
/// prose mentions and code stay in the text for the head to classify.
fn split_local_uploads(text: &str) -> Result<(String, Vec<ChatUpload>), String> {
    use crate::channels::marker_scan::{ClassifiedMedia, MarkerEdit, MarkerReplacement, Resolved};
    let mut uploads = Vec::new();
    let mut removals: Vec<(std::ops::Range<usize>, Resolved<()>)> = Vec::new();
    for MarkerEdit { range, replacement } in crate::channels::marker_scan::scan_markers(text, &[]) {
        let MarkerReplacement::Media(ClassifiedMedia::Local { path, kind, name }) = replacement
        else {
            continue;
        };
        let resolved = std::path::PathBuf::from(resolve_against_cwd(&path.to_string_lossy()));
        match std::fs::metadata(&resolved) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => return Err(format!("Cannot attach '{}': not a file", path.display())),
            Err(_) => {
                return Err(format!(
                    "Cannot attach '{}': file not found",
                    path.display()
                ));
            }
        }
        removals.push((range, Resolved::Text(String::new())));
        uploads.push(ChatUpload {
            kind: crate::surface::MediaKind::from_marker(kind),
            path: resolved,
            name,
        });
    }
    let (out, _) = crate::channels::marker_scan::apply_edits(text, removals);
    Ok((out.trim().to_string(), uploads))
}

fn chat_args(action: &str, user: &str) -> serde_json::Map<String, serde_json::Value> {
    let mut args = serde_json::Map::new();
    args.insert("action".to_string(), serde_json::json!(action));
    args.insert("user".to_string(), serde_json::json!(user));
    args
}

fn chat_number(flag: &str, value: &str, unit: &str) -> Result<i64, String> {
    value
        .parse::<i64>()
        .map_err(|_| grammar::bad_number(flag, unit))
}

/// Resolve the relative local paths inside media markers in a message text against this command's
/// directory, so the product reads them where the caller meant. URLs and absolute paths stay as
/// written.
fn resolve_chat_media_paths(text: &str) -> String {
    crate::channels::MEDIA_MARKER_RE
        .replace_all(text, |caps: &regex::Captures<'_>| {
            let (_, path) = crate::channels::parse_media_marker(caps);
            if crate::util::http::address_of(path).is_some()
                || std::path::Path::new(path).is_absolute()
            {
                return caps[0].to_string();
            }
            let kind = caps.name("kind").map_or("", |matched| matched.as_str());
            format!("[{kind}:{}]", resolve_against_cwd(path))
        })
        .into_owned()
}

/// `mahbot chat -h`: the operations, their flags and the shared contract.
fn chat_help() -> String {
    let mut out =
        String::from("mahbot chat — read and send the user's chat in the RUNNING product\n");
    out.push_str(&running_contract_help(""));
    let admin = crate::users::ADMIN_USER_NAME;
    let (default_limit, max_limit) = (crate::chat::DEFAULT_LIMIT, crate::chat::MAX_LIMIT);
    let _ = write!(
        out,
        "\nUsage: mahbot chat history [--user <name>] [--limit N] [--before <id>] \
         [--after <id>] [--thread <id>]\n       \
         mahbot chat state [--user <name>]\n       \
         mahbot chat send as [--user <name>] [--reply-to <id>] \
         [--idempotency-key <key>] <text...>\n       \
         mahbot chat send to [--user <name>] [--reply-to <id>] \
         [--idempotency-key <key>] <text...>\n\n\
         `history` reads the user's visible log, `state` reports whether a turn is running and \
         what is active, and `send as` delivers a message from the user to their assistant while \
         `send to` delivers one to the user from the system. `--user` defaults to `{admin}`.\n\n\
         Operations:\n  \
         history                  The user's visible log, oldest first; default the last {default_limit}\n  \
         state                    The chat state: turn, active rows, live agents and counters\n  \
         send as                  Send a message as the user to their assistant\n  \
         send to                  Send a message to the user from the system\n\n\
         Flags:\n  \
         --user <name>            The account whose chat is read or sent to; default `{admin}`\n  \
         --limit N                history: at most N rows, 1 to {max_limit}; default \
         {default_limit}\n  \
         --before <id>            history: rows before the message with this id\n  \
         --after <id>             history: rows after the message with this id\n  \
         --thread <id>            history: one thread, any row of it\n  \
         --reply-to <id>          send: answer the message with this id\n  \
         --idempotency-key <key>  send: an accepted key makes a repeat a no-op\n  \
         <text...>                send: the message text — the remaining tokens joined by a \
         space; a leading `--` ends the flags; a relative path inside a media marker resolves \
         where this command runs\n  \
         -h, --help               Print this help and exit\n"
    );
    out.push_str(exit_class_help());
    out.push_str(OUTPUT_HELP);
    out
}

/// The directory this call's produced files go into, or `None` when it needs none.
fn destination(flags: &[Flag], parsed: &Parsed) -> Result<Option<String>, String> {
    let writes_into_it = flags
        .iter()
        .any(|flag| matches!(flag.kind, FlagKind::Destination));
    if !writes_into_it {
        return Ok(None);
    }
    resolve_output_dir(parsed.output_dir.as_deref()).map(Some)
}

/// Resolve a producing command's destination — the `--output-dir` value, or the directory this
/// command was run in — into the absolute directory the produced files go into, or the reason it
/// cannot be used. Shared with the `mahbot chrome` screenshot.
///
/// It is resolved where this command runs, never against the product's working directory; it must
/// already exist and must not be a place the product keeps for itself ([`cleanup_governed`]). Every
/// failure is the caller's misuse.
pub(crate) fn resolve_output_dir(named: Option<&str>) -> Result<String, String> {
    let (raw, what) = match named {
        Some(value) => (
            crate::util::expand_tilde(value),
            format!("the destination '{value}'"),
        ),
        None => (
            std::env::current_dir().map_err(|e| {
                format!(
                    "the directory this command was run in cannot be used as the destination: {e}"
                )
            })?,
            "the directory this command was run in".to_string(),
        ),
    };
    let resolved =
        std::fs::canonicalize(&raw).map_err(|e| format!("{what} cannot be used: {e}"))?;
    if !resolved.is_dir() {
        return Err(format!(
            "{what} is not a directory — the destination is the directory the produced files go \
             into"
        ));
    }
    if let Some(place) = cleanup_governed(&resolved) {
        return Err(format!(
            "{what} is {place} — a produced file must go to a directory of your own"
        ));
    }
    // A destination the caller cannot write into is theirs to fix, judged here so the exit code
    // says "your invocation" and nothing is sent.
    #[cfg(unix)]
    if !crate::util::dir_is_writable(&resolved) {
        return Err(format!("{what} cannot be written into"));
    }
    Ok(crate::util::strip_verbatim_prefix(&resolved)
        .to_string_lossy()
        .into_owned())
}

/// The place the product keeps for itself that `dir` lies in, or `None` when the directory is the
/// caller's own. The roots come from [`crate::temp`] — the module that owns where the cleaner may
/// act — plus its data directory, whose `generated`/`uploads` its media sweep empties once a day
/// old. The test is on the RESOLVED path, so a link into one of them is refused all the same.
fn cleanup_governed(dir: &std::path::Path) -> Option<&'static str> {
    const DATA_DIR: &str = "the product's own data directory, where it keeps its own files";
    const TEMP: &str = "the product's own temporary area, which its cleanup keeps empty";
    if let Ok(root) = crate::config::default_config_dir() {
        let root = std::fs::canonicalize(&root).unwrap_or(root);
        if crate::util::is_within(dir, &root) {
            return Some(DATA_DIR);
        }
    }
    if crate::temp::cleanup_scan_roots_unpinned()
        .iter()
        .any(|root| crate::util::is_within(dir, root))
    {
        return Some(TEMP);
    }
    None
}

/// What an argument the process cannot read as text is told — the same sentence everywhere, never
/// naming it: the bytes may be a value the caller meant as a secret.
const NON_TEXT_ARGUMENT: &str = "an argument that is not valid text was given — no entry point \
                                 and no value can be read from it, and it is not printed here; \
                                 check what you passed";

/// Refuse an argument the runner cannot read as text, returning the misuse class — needed before
/// the entry point can be told, since a non-text `argv[1]` names none of them.
#[must_use]
pub fn refuse_non_text_argument() -> i32 {
    crate::util::print_stderr(&format!("mahbot: {NON_TEXT_ARGUMENT}"));
    Exit::Usage.code()
}

/// What a first word no entry point has is told. It is never echoed ([`grammar::read_token`]): a
/// first word is as likely a stray secret as a typo.
const UNKNOWN_ENTRY_POINT: &str = "the first word names no entry point of this build — nothing \
                                   was started; run 'mahbot -h' for the commands this build has";

/// Refuse a first word this build has no entry point for. It must not fall through to the daemon,
/// where it would start one instead of reporting the caller's own mistake.
#[must_use]
pub fn refuse_unknown_entry_point() -> i32 {
    crate::util::print_stderr(&format!("mahbot: {UNKNOWN_ENTRY_POINT}"));
    Exit::Usage.code()
}

struct Verdict {
    /// The product's own answer, printed to stdout verbatim — present whenever it answered the
    /// operation itself, a refusal included.
    answer: Option<String>,
    diagnostic: Option<String>,
    code: Exit,
}

/// Print one verdict's streams and return its exit code.
fn report_verdict(decision: Verdict) -> i32 {
    if let Some(answer) = decision.answer {
        crate::util::print_stdout(&answer);
    }
    if let Some(diagnostic) = decision.diagnostic {
        crate::util::print_stderr(&diagnostic);
    }
    decision.code.code()
}

/// The one wording for an answer that does not match the request the CLI sent.
const UNEXPECTED_ANSWER: &str = "the product returned an unexpected answer";

fn not_served_verdict(word: &str, reason: &str) -> Verdict {
    Verdict {
        answer: None,
        diagnostic: Some(format!("mahbot {word}: {reason}")),
        code: Exit::Environment,
    }
}

fn severed_verdict(word: &str, error: &anyhow::Error) -> Verdict {
    Verdict {
        answer: None,
        diagnostic: Some(format!(
            "mahbot {word}: the outcome of the operation could not be confirmed, so it may \
             have been carried out, and it was deliberately NOT sent again ({error:#})"
        )),
        code: Exit::Failed,
    }
}

fn unexpected_answer_verdict() -> Verdict {
    Verdict {
        answer: Some(UNEXPECTED_ANSWER.to_string()),
        diagnostic: None,
        code: Exit::Failed,
    }
}

/// Decode one answered surface reply, classifying an unreadable answer: a read reports the failure
/// plainly, a command says its outcome could not be confirmed.
fn decode_surface_reply(
    word: &str,
    reply: crate::db::ipc::SurfaceReply,
    is_read: bool,
) -> Result<SurfaceResponse, Verdict> {
    if let Some(raw) = reply.response {
        return serde_json::from_value::<SurfaceResponse>(raw).map_err(|error| {
            if is_read {
                Verdict {
                    answer: Some(format!(
                        "the product returned an answer this command-line version could not \
                         read: {error}"
                    )),
                    diagnostic: None,
                    code: Exit::Failed,
                }
            } else {
                Verdict {
                    answer: None,
                    diagnostic: Some(format!(
                        "mahbot {word}: the outcome of the operation could not be confirmed, so \
                         it may have been carried out, and it was deliberately NOT sent again \
                         (the product's answer could not be read: {error})"
                    )),
                    code: Exit::Failed,
                }
            }
        });
    }
    let error = reply
        .error
        .unwrap_or_else(|| "the product returned no answer".to_string());
    Err(if reply.unavailable || reply.retry {
        Verdict {
            answer: None,
            diagnostic: Some(format!("mahbot {word}: {error}")),
            code: Exit::Environment,
        }
    } else {
        Verdict {
            answer: Some(error),
            diagnostic: None,
            code: Exit::Failed,
        }
    })
}

/// Classify one attempt at a typed surface request, rendering the response through `render`.
fn surface_verdict(
    word: &str,
    attempt: SurfaceAttempt,
    is_read: bool,
    render: impl FnOnce(SurfaceResponse) -> Result<String, String>,
) -> Verdict {
    match attempt {
        SurfaceAttempt::Answered(reply) => match decode_surface_reply(word, reply, is_read) {
            Ok(response) => match render(response) {
                Ok(answer) => Verdict {
                    answer: Some(answer),
                    diagnostic: None,
                    code: Exit::Ok,
                },
                Err(error) => Verdict {
                    answer: Some(error),
                    diagnostic: None,
                    code: Exit::Failed,
                },
            },
            Err(verdict) => verdict,
        },
        SurfaceAttempt::NotServed(reason) => not_served_verdict(word, &reason),
        SurfaceAttempt::Severed(error) => severed_verdict(word, &error),
    }
}

/// A failed surface call: whether the head answered it with an error (the request is no longer in
/// flight, though the operation may have had partial side effects) or the outcome is unknown (the
/// request may still be processed).
struct SurfaceFailure {
    verdict: Verdict,
    definite: bool,
}

/// Run one surface request and decode its answer, or return the classified failure.
async fn call_surface_request(
    word: &str,
    root: &std::path::Path,
    request: &SurfaceRequest,
) -> Result<SurfaceResponse, SurfaceFailure> {
    let is_read = request.op.is_read();
    match crate::db::ipc::ipc_surface_with_wait(root, request).await {
        SurfaceAttempt::Answered(reply) => {
            let definite = reply.definite_refusal;
            decode_surface_reply(word, reply, is_read)
                .map_err(|verdict| SurfaceFailure { verdict, definite })
        }
        SurfaceAttempt::NotServed(reason) => Err(SurfaceFailure {
            verdict: not_served_verdict(word, &reason),
            definite: false,
        }),
        SurfaceAttempt::Severed(error) => Err(SurfaceFailure {
            verdict: severed_verdict(word, &error),
            definite: false,
        }),
    }
}

/// `mahbot agents list` — the surface's active-agents query, rendered the tool's own way.
async fn run_agents_list(root: &std::path::Path) -> i32 {
    let request = SurfaceRequest {
        identity: Identity::admin(),
        op: SurfaceOp::ActiveAgents,
    };
    let attempt = crate::db::ipc::ipc_surface_with_wait(root, &request).await;
    let decision = surface_verdict("agents", attempt, true, |response| match response {
        SurfaceResponse::ActiveAgents { agents } => Ok(crate::tools::agents::render_tool_listing(
            &agents,
            chrono::Utc::now(),
        )),
        _ => Err(UNEXPECTED_ANSWER.to_string()),
    });
    report_verdict(decision)
}

/// Run the workspace family's `board`, `ticket`, `comment` and `archive` operations over the
/// surface.
async fn run_workspace_surface(
    word: &str,
    args: &serde_json::Value,
    request: SurfaceRequest,
    root: &std::path::Path,
) -> i32 {
    let ticket_id = args
        .get("ticket_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let full = args
        .get("full")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let workspace_name = args
        .get("workspace")
        .and_then(serde_json::Value::as_str)
        .map(|name| name.trim().to_string());
    let is_read = request.op.is_read();
    let attempt = crate::db::ipc::ipc_surface_with_wait(root, &request).await;
    let decision = surface_verdict(word, attempt, is_read, |response| match response {
        SurfaceResponse::BoardList { tickets } => {
            Ok(crate::pipeline::board::render_board_listing(&tickets))
        }
        SurfaceResponse::BoardGet {
            ticket: Some(ticket),
        } => Ok(crate::pipeline::board::render_ticket(&ticket, full)),
        SurfaceResponse::BoardGet { ticket: None } => Err(format!("Ticket {ticket_id} not found.")),
        SurfaceResponse::TicketComment { ticket_id } => {
            Ok(format!("Note added to ticket {ticket_id} as 'admin'."))
        }
        SurfaceResponse::TicketArchiveAllCompleted { count } => {
            let noun = if count == 1 { "" } else { "s" };
            Ok(match workspace_name.as_deref() {
                Some(name) => format!("Archived {count} ticket{noun} in workspace '{name}'."),
                None => format!("Archived {count} ticket{noun} across all workspaces."),
            })
        }
        SurfaceResponse::NotAdmin => Err(crate::self_update::ADMIN_ONLY_CMD_MSG.to_string()),
        _ => Err(UNEXPECTED_ANSWER.to_string()),
    });
    report_verdict(decision)
}

/// Translate a `workspace` operation's parsed args into the surface request, or `None` for an
/// operation that stays on the tool channel.
fn workspace_surface_request(args: &serde_json::Value) -> Result<Option<SurfaceRequest>, String> {
    let Some(action) = args.get("action").and_then(serde_json::Value::as_str) else {
        return Ok(None);
    };
    let identity = Identity::admin();
    let op = match action {
        "archive" => SurfaceOp::TicketArchiveAllCompleted {
            workspace: args
                .get("workspace")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string),
        },
        "board" => {
            let workspace = args
                .get("workspace")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string);
            let phase = args.get("phase").and_then(serde_json::Value::as_str);
            let phase =
                crate::pipeline::board::parse_board_phase(phase).map_err(|e| format!("{e:#}"))?;
            SurfaceOp::BoardList {
                filter: BoardFilter {
                    managed_only: true,
                    workspace,
                    phase,
                },
            }
        }
        "ticket" => SurfaceOp::BoardGet {
            ticket_id: args
                .get("ticket_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string(),
            managed_only: true,
        },
        "comment" => SurfaceOp::TicketComment {
            ticket_id: args
                .get("ticket_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string(),
            content: args
                .get("content")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string(),
            managed_only: true,
        },
        _ => return Ok(None),
    };
    Ok(Some(SurfaceRequest { identity, op }))
}

/// Classify one attempt at an operation. A pure function of the attempt, so the decision can be
/// read — and tested — with no socket near it.
///
/// An answer the product gave goes to stdout whatever its outcome: the exit code says whether the
/// operation was carried out. An operation never taken on has no answer: the wording goes to stderr
/// and the class is the environment's. An exchange severed after the frame went out is NOT the
/// environment's — it may have happened — so it is a failed operation.
fn verdict(word: &str, attempt: CallAttempt) -> Verdict {
    match attempt {
        CallAttempt::Answered(reply) => match reply.outcome {
            CallOutcome::Done => Verdict {
                answer: Some(reply.answer),
                diagnostic: None,
                code: Exit::Ok,
            },
            CallOutcome::Partial => Verdict {
                answer: Some(reply.answer),
                diagnostic: Some(format!(
                    "mahbot {word}: the product reports the operation was carried out only in \
                     part — its answer above names the part that did not succeed"
                )),
                code: Exit::Failed,
            },
            CallOutcome::Refused => Verdict {
                answer: Some(reply.answer),
                diagnostic: None,
                code: Exit::Failed,
            },
            // A reason rather than a result: nothing to print on the answer stream. Only `ask`
            // produces it, and it reads as its own verdict would — the reason on stderr, the failed
            // class.
            CallOutcome::Failed => Verdict {
                answer: None,
                diagnostic: Some(format!("mahbot {word}: {}", reply.answer)),
                code: Exit::Failed,
            },
            // A product that did not take the operation on: `Unavailable` reaches the caller as the
            // instance answered it, and `NotAccepted` is folded into `NotServed` by the wire
            // client.
            CallOutcome::NotAccepted | CallOutcome::Unavailable => Verdict {
                answer: None,
                diagnostic: Some(format!("mahbot {word}: {}", reply.answer)),
                code: Exit::Environment,
            },
        },
        // Never reached the product: nothing ran, and this command's wording says what to do next.
        CallAttempt::NotServed(reason) => not_served_verdict(word, &reason),
        // Nothing readable came back after the frame went out: the operation may have been carried
        // out, so this is a failed operation, never the environment's — stated ONCE.
        CallAttempt::Severed(error) => severed_verdict(word, &error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::ipc::CallReply;
    use crate::tools::custom::AccountTools;

    /// Every entry point this build has is discoverable from `mahbot -h`. Resolution is pinned word
    /// by word, and a word with no entry point resolves to nothing rather than falling back to the
    /// daemon.
    #[test]
    fn every_entry_point_resolves_and_is_listed_in_the_top_level_usage() {
        assert!(matches!(entry_point(Some("-h")), Some(EntryPoint::Help)));
        assert!(matches!(
            entry_point(Some("--help")),
            Some(EntryPoint::Help)
        ));
        assert!(matches!(entry_point(Some("-V")), Some(EntryPoint::Version)));
        assert!(matches!(
            entry_point(Some("--version")),
            Some(EntryPoint::Version)
        ));
        assert!(matches!(
            entry_point(Some("paused")),
            Some(EntryPoint::Paused)
        ));
        assert!(matches!(
            entry_point(Some("debug")),
            Some(EntryPoint::Debug)
        ));
        assert!(matches!(
            entry_point(Some("trace")),
            Some(EntryPoint::Trace)
        ));
        assert!(matches!(
            entry_point(Some("__grep-engine")),
            Some(EntryPoint::GrepEngine)
        ));
        assert!(matches!(
            entry_point(Some("__env-dump")),
            Some(EntryPoint::EnvDump)
        ));
        assert!(matches!(
            entry_point(Some(LOGIN_START_ARG)),
            Some(EntryPoint::LoginStart)
        ));
        assert!(matches!(
            entry_point(Some("bench-openrouter")),
            Some(EntryPoint::BenchOpenRouter)
        ));
        assert!(matches!(
            entry_point(Some("chrome")),
            Some(EntryPoint::Chrome)
        ));
        assert!(matches!(entry_point(Some("ask")), Some(EntryPoint::Ask)));
        assert!(matches!(entry_point(Some("chat")), Some(EntryPoint::Chat)));
        assert!(matches!(
            entry_point(Some("update")),
            Some(EntryPoint::Update)
        ));
        for word in [
            "paused",
            "update",
            "chrome",
            "ask",
            "chat",
            "debug",
            "trace",
            "bench-openrouter",
        ] {
            let entry = format!("  mahbot {word} ");
            assert!(
                TOP_LEVEL_USAGE.lines().any(|line| line.starts_with(&entry)),
                "'mahbot {word}' has no entry in the top-level usage"
            );
        }
        for family in FAMILIES {
            assert!(
                matches!(entry_point(Some(family.word)), Some(EntryPoint::Family(_))),
                "'{}' must resolve to its family",
                family.word
            );
            let entry = format!("  {}", family_syntax(family));
            assert!(
                TOP_LEVEL_USAGE.lines().any(|line| line.starts_with(&entry)),
                "'{entry}' has no entry in the top-level usage"
            );
        }
        assert!(matches!(entry_point(None), Some(EntryPoint::Daemon)));
        assert!(entry_point(Some("frobnicate")).is_none());
    }

    fn admin_toolset() -> Vec<Box<dyn crate::Tool>> {
        crate::Role::Assistant.tools(
            &crate::workspace::test_ws("test"),
            &AccountTools::admin(),
            std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
        )
    }

    fn tool_schema(tool: &str) -> serde_json::Value {
        let tools = admin_toolset();
        crate::tools::find_tool(&tools, tool)
            .unwrap_or_else(|| panic!("the admin Assistant must hold '{tool}'"))
            .parameters_schema()
    }

    /// Whether a family's tool is the model's dispatcher rather than the command line's tool: it
    /// advertises exactly the actions the dispatcher declares.
    fn model_dispatcher(family: &Family, schema: &serde_json::Value) -> bool {
        if !matches!(family.surface, Surface::Operations(_)) {
            return false;
        }
        let action = &schema["properties"]["action"];
        if action["enum"].as_array().is_none() && action["oneOf"].as_array().is_none() {
            return false;
        }
        let mut theirs = tool_actions(schema);
        theirs.sort_unstable();
        let mut declared = crate::tools::mcp::MODEL_ACTIONS;
        declared.sort_unstable();
        theirs == declared
    }

    fn tool_actions(schema: &serde_json::Value) -> Vec<&str> {
        let action = &schema["properties"]["action"];
        if let Some(actions) = action["enum"].as_array() {
            return actions
                .iter()
                .map(|action| action.as_str().expect("action words are strings"))
                .collect();
        }
        action["oneOf"]
            .as_array()
            .unwrap_or_else(|| panic!("the tool states its actions as an enum or a oneOf"))
            .iter()
            .flat_map(|entry| {
                entry["properties"]
                    .as_object()
                    .expect("an action entry names the action")
                    .keys()
                    .map(String::as_str)
            })
            .collect()
    }

    fn declares_per_action_arguments(tool: &str) -> bool {
        tool_schema(tool)["properties"]["action"]
            .get("enum")
            .is_none()
    }

    fn argument_schema(
        family: &Family,
        operation: &Operation,
    ) -> serde_json::Map<String, serde_json::Value> {
        let schema = tool_schema(family.tool);
        let top = schema["properties"]
            .as_object()
            .expect("the tool's properties")
            .clone();
        let action = operation.action;
        // An enum-shaped action states only WHICH action runs: its arguments stand beside it at the
        // tool's top level.
        if !declares_per_action_arguments(family.tool) {
            return top.into_iter().filter(|(key, _)| key != "action").collect();
        }
        let entries = schema["properties"]["action"]["oneOf"]
            .as_array()
            .expect("the tool's action entries");
        let entry = entries
            .iter()
            .find_map(|entry| entry["properties"].get(action))
            .unwrap_or_else(|| {
                panic!(
                    "'{}' has no schema entry for action '{action}'",
                    family.tool
                )
            });
        let declared = entry["properties"]
            .as_object()
            .unwrap_or_else(|| panic!("'{action}' must declare its properties"));
        let per_action: Vec<&str> = entries
            .iter()
            .flat_map(|entry| entry["properties"].as_object().into_iter())
            .flat_map(|actions| actions.values())
            .flat_map(|action| action["properties"].as_object().into_iter())
            .flat_map(|properties| properties.keys().map(String::as_str))
            .collect();
        let mut args: serde_json::Map<String, serde_json::Value> = top
            .into_iter()
            .filter(|(key, _)| key != "action" && !per_action.contains(&key.as_str()))
            .collect();
        args.extend(declared.clone());
        // `replace` edits a text file in place and produces nothing, and `create` names its file by
        // `path`, so the command line must not offer a `file_name` flag either action would
        // discard.
        if matches!(action, "replace" | "create") {
            args.remove("file_name");
        }
        args
    }

    /// The words appearing more than once in `words` — a registry bug equality hides.
    fn duplicates<'a>(words: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
        let mut seen: Vec<&'a str> = Vec::new();
        let mut repeated: Vec<&'a str> = Vec::new();
        for word in words {
            if seen.contains(&word) {
                if !repeated.contains(&word) {
                    repeated.push(word);
                }
            } else {
                seen.push(word);
            }
        }
        repeated
    }

    fn operation_of(family_word: &str, operation_word: &str) -> &'static Operation {
        let family = family_of(family_word);
        match family.surface {
            Surface::Operations(operations) => operations
                .iter()
                .find(|entry| super::operation_word(entry) == operation_word)
                .unwrap_or_else(|| {
                    panic!("no 'mahbot {family_word} {operation_word}' command line")
                }),
            Surface::Standalone(_) => panic!("'mahbot {family_word}' has no operation word"),
        }
    }

    fn family_of(family_word: &str) -> &'static Family {
        family(family_word).map_or_else(
            || panic!("'mahbot {family_word}' is no family"),
            |cli| cli.0,
        )
    }

    fn parse(family_word: &str, operation_word: &str, tokens: &[&str]) -> Result<Tail, String> {
        let operation = operation_of(family_word, operation_word);
        parse_flags(
            Some(operation.action),
            operation_word,
            operation.flags,
            &tokens.iter().map(ToString::to_string).collect::<Vec<_>>(),
        )
    }

    fn parsed(family: &str, operation_word: &str, tokens: &[&str]) -> Parsed {
        match parse(family, operation_word, tokens) {
            Ok(Tail::Call(parsed)) => parsed,
            Ok(Tail::Help) => panic!("'{family} {operation_word}' must not ask for help"),
            Err(e) => panic!("'{family} {operation_word}' must parse: {e}"),
        }
    }

    /// The command line and the tools must agree on what exists, in both directions: an operation
    /// the tool cannot run, an action the command line cannot reach, a duplicate on either side.
    #[test]
    fn operations_match_the_tools_own_actions() {
        for family in FAMILIES {
            let Surface::Operations(operations) = family.surface else {
                continue;
            };
            let tool = family.tool;
            let schema = tool_schema(tool);
            let theirs: Vec<&str> = tool_actions(&schema);
            // `archive` is CLI-only over the surface's archive-all operation: the agent-facing
            // workspace tool keeps its own action set. `peers` prints its `reference` from its own
            // asset, served by the shared `reference` tool rather than a `peers` action.
            let ours: Vec<&str> = operations
                .iter()
                .map(|operation| operation.action)
                .filter(|action| !(family.word == "workspace" && *action == "archive"))
                .filter(|action| !(*action == REFERENCE && family.word == "peers"))
                .collect();
            assert!(
                !ours.is_empty(),
                "'{tool}' is fronted by 'mahbot {}' but no operation runs it",
                family.word
            );
            if model_dispatcher(family, &schema) {
                // The model sees the dispatcher and the command line its management set, two
                // surfaces with nothing in common.
                continue;
            }
            assert!(
                duplicates(ours.iter().copied()).is_empty(),
                "the '{}' command line repeats an action of '{tool}'",
                family.word
            );
            assert!(
                duplicates(theirs.iter().copied()).is_empty(),
                "'{tool}' repeats an action"
            );
            let mut theirs: Vec<String> = theirs.into_iter().map(str::to_string).collect();
            let mut ours: Vec<String> = ours.into_iter().map(str::to_string).collect();
            ours.sort_unstable();
            theirs.sort_unstable();
            assert_eq!(
                ours, theirs,
                "'mahbot {}' must expose exactly the actions of its tool '{tool}'",
                family.word
            );
        }
    }

    /// A tool's arguments reach the tool as one JSON object: an inline value that is not a JSON
    /// object is refused before the server is called, while a file that cannot be read or holds no
    /// JSON is this command's misuse.
    #[test]
    fn a_tools_arguments_reach_it_as_one_json_object() {
        use serde_json::json;
        let args = parsed(
            "mcp",
            "call",
            &[
                "--server",
                "gmail",
                "--tool",
                "list_messages",
                "--arguments",
                r#"{"q":"is:unread","maxResults":5}"#,
            ],
        )
        .args;
        assert_eq!(args["action"], json!("call"));
        assert_eq!(args["arguments"]["q"], json!("is:unread"));
        assert_eq!(args["arguments"]["maxResults"], json!(5));

        assert_eq!(
            parsed(
                "mcp",
                "call",
                &["--server", "g", "--tool", "t", "--arguments", "{}"]
            )
            .args["arguments"],
            json!({})
        );
        // Not JSON: forwarded as the string it is — the tool refuses it before the server is
        // called.
        assert_eq!(
            parsed(
                "mcp",
                "call",
                &["--server", "g", "--tool", "t", "--arguments", "not json"]
            )
            .args["arguments"],
            json!("not json")
        );
        // A file this command cannot read is its own misuse, before the product is asked.
        assert!(
            parse(
                "mcp",
                "call",
                &[
                    "--server",
                    "g",
                    "--tool",
                    "t",
                    "--arguments",
                    "@/nonexistent/xyz.json"
                ]
            )
            .is_err()
        );
    }

    /// A line `mahbot mcp search` prints runs as printed: it is split the way a shell would and
    /// handed to the command line's own parser, so every value the registry declares comes back as
    /// itself. A value beginning with `@` is the one the grammar would otherwise read as a file for
    /// `--arg`; the parser is the judge, not the eye, so a drifted printer fails here.
    #[test]
    fn a_printed_mcp_add_line_parses_back_to_what_it_means() {
        use serde_json::json;
        let declared = [
            "@scope/pkg",
            "--python",
            "3.12",
            "a b",
            "it's",
            "x@y",
            "--flag=@value",
        ];
        let package = json!({
            "registryType": "npm",
            "identifier": "@acme/mcp",
            "version": "2.2.0",
            "packageArguments": declared
                .iter()
                .map(|value| json!({"type": "positional", "value": value}))
                .collect::<Vec<_>>(),
            "environmentVariables": [
                {"name": "ACME_KEY", "isRequired": true, "default": "v"},
            ],
        });
        let crate::mcp::registry::AddLine::Command(line) =
            crate::mcp::registry::package_add_line("acme-npm", &package)
        else {
            panic!("an npm package is addable");
        };
        let words = crate::util::test::shell_words(&line);
        assert_eq!(words[..3].join(" "), "mahbot mcp add", "{line}");
        let tokens: Vec<&str> = words[3..].iter().map(String::as_str).collect();
        let args = parsed("mcp", "add", &tokens).args;
        assert_eq!(args["server"], json!("acme-npm"));
        assert_eq!(args["target"], json!("@acme/mcp@2.2.0"));
        assert_eq!(
            args["arg"],
            json!(declared),
            "every argument survives as itself: {line}"
        );
        assert_eq!(args["env"], json!(["ACME_KEY=v"]));
    }

    struct CommandLine {
        called: String,
        arguments: serde_json::Map<String, serde_json::Value>,
        flags: &'static [Flag],
    }

    fn command_lines(family: &'static Family) -> Vec<CommandLine> {
        match family.surface {
            Surface::Operations(operations) => operations
                .iter()
                .filter(|operation| static_text(family, operation).is_none())
                .map(|operation| CommandLine {
                    called: format!("{} {}", family.word, operation_word(operation)),
                    arguments: argument_schema(family, operation),
                    flags: operation.flags,
                })
                .collect(),
            Surface::Standalone(flags) => {
                let tool = family.tool;
                let mut arguments = tool_schema(tool)["properties"]
                    .as_object()
                    .expect("the tool's properties")
                    .clone();
                if tool == "read" {
                    arguments.insert(
                        "file_name".to_string(),
                        serde_json::json!({ "type": "string" }),
                    );
                }
                vec![CommandLine {
                    called: family.word.to_string(),
                    arguments,
                    flags,
                }]
            }
        }
    }

    /// Every argument a tool reads — bar the action — must have a command-line form, so a new
    /// argument cannot arrive with no way to set it.
    #[test]
    fn every_tool_argument_has_a_command_line_form() {
        for family in FAMILIES {
            if model_dispatcher(family, &tool_schema(family.tool)) {
                continue;
            }
            let lines = command_lines(family);
            let tool = family.tool;
            let strict = declares_per_action_arguments(tool);
            let mut reachable: Vec<&str> = Vec::new();
            let mut declared: Vec<&str> = Vec::new();
            for line in &lines {
                let line_reachable: Vec<&str> = line
                    .flags
                    .iter()
                    .filter(|flag| !matches!(flag.kind, FlagKind::Destination))
                    .map(|flag| flag.arg)
                    .collect();
                let line_declared: Vec<&str> = line
                    .arguments
                    .keys()
                    .map(String::as_str)
                    .filter(|key| *key != "action")
                    .collect();
                if strict {
                    for argument in &line_declared {
                        assert!(
                            line_reachable.contains(argument),
                            "'{argument}' of '{tool}' has no command-line form on 'mahbot {}'",
                            line.called
                        );
                    }
                }
                reachable.extend(line_reachable);
                declared.extend(line_declared);
            }
            if !strict {
                for argument in &declared {
                    assert!(
                        reachable.contains(argument),
                        "'{argument}' of '{tool}' has no command-line form on 'mahbot {}'",
                        family.word
                    );
                }
            }
        }
    }

    /// A help states the contract its operation really has and the exit classes.
    fn assert_help_contract(help: &str, is_static: bool) {
        assert!(
            !help.contains("{{"),
            "a help placeholder was not expanded:\n{help}"
        );
        for required in [
            "Exit codes:",
            "0  the operation was carried out",
            "3  this command rejected the call itself, before the product was asked",
            "Output:",
        ] {
            assert!(
                help.contains(required),
                "'{required}' is missing from:\n{help}"
            );
        }
        // Class 1 is a call the product took on and judged, class 2 one it was in no state to take
        // on, and a refusal's own words are on stdout, so the code says whether the operation was
        // carried out.
        for required in [
            "the product took the call and it did not go through",
            "it refused the call",
            "it was in no state to take the call on",
            "a refusal often beginning \"usage:\"",
            "whether the operation was carried out, not how far it got",
        ] {
            assert!(
                help.contains(required),
                "'{required}' is missing from:\n{help}"
            );
        }
        // A static text is printed here and must not claim a running product.
        if is_static {
            assert!(
                help.contains("needs no running instance"),
                "a static text's help must say it needs no instance:\n{help}"
            );
            assert!(
                !help.contains("must be running"),
                "a static text's help must not claim a running product:\n{help}"
            );
        } else {
            for required in ["must be running", "owner's authority"] {
                assert!(
                    help.contains(required),
                    "'{required}' is missing from:\n{help}"
                );
            }
        }
    }

    /// Both helps carry the whole contract — a running product, these commands acting with the
    /// owner's authority, the exit classes. A static text is the exception on both. A standalone
    /// family has no operation help, so its family help carries the usage line and every flag row.
    #[test]
    fn every_help_states_the_contract_it_really_has_and_the_exit_classes() {
        for family in FAMILIES {
            let helps = match family.surface {
                Surface::Operations(operations) => std::iter::once((false, family_help(family)))
                    .chain(operations.iter().map(|operation| {
                        (
                            static_text(family, operation).is_some(),
                            operation_help(family, operation),
                        )
                    }))
                    .collect(),
                Surface::Standalone(flags) => {
                    let help = family_help(family);
                    let usage = format!("Usage: mahbot {} [flags]", family.word);
                    assert!(help.contains(&usage), "'{usage}' is missing from:\n{help}");
                    for flag in flags {
                        let spelling = format!("--{}", flag_spelling(flag.arg));
                        assert!(
                            help.contains(&spelling),
                            "'{spelling}' has no row in:\n{help}"
                        );
                    }
                    vec![(false, help)]
                }
            };
            for (is_static, help) in &helps {
                assert_help_contract(help, *is_static);
            }
            if let Surface::Operations(operations) = family.surface {
                let has_static = operations
                    .iter()
                    .any(|operation| static_text(family, operation).is_some());
                let claim = helps[0]
                    .1
                    .split("\n\n")
                    .find(|paragraph| paragraph.contains("must be running"))
                    .unwrap_or_default();
                assert_eq!(
                    claim.contains("answers with no instance"),
                    has_static,
                    "'mahbot {}': the texts it prints itself must be excepted where the contract is \
                     stated, not a paragraph later:\n{}",
                    family.word,
                    helps[0].1
                );
            }
            let helps: Vec<&String> = helps.iter().map(|(_, help)| help).collect();
            // The family help closes by naming the detailed help where the family publishes one:
            // the same asset its `reference` operation prints.
            let closing = format!(
                "Every action and field in full: run 'mahbot {} reference'.",
                family.word
            );
            if publishes_reference(family) {
                assert!(
                    helps[0].lines().last() == Some(closing.as_str()),
                    "'mahbot {}' must close its help with '{closing}', got:\n{}",
                    family.word,
                    helps[0]
                );
            } else {
                assert!(
                    !helps[0].contains(&closing),
                    "'mahbot {}' publishes no reference, so its help must not name one:\n{}",
                    family.word,
                    helps[0]
                );
            }
            // A producing family states the destination wherever it applies: the family help
            // always, and an operation's own help exactly when that operation carries one.
            if produces_files(family) {
                assert!(
                    helps[0].contains("--output-dir <dir>"),
                    "'mahbot {}' produces files without stating the destination in its help",
                    family.word
                );
                if let Surface::Operations(operations) = family.surface {
                    for (operation, help) in operations.iter().zip(&helps[1..]) {
                        let carries = operation
                            .flags
                            .iter()
                            .any(|flag| matches!(flag.kind, FlagKind::Destination));
                        assert_eq!(
                            help.contains("--output-dir <dir>"),
                            carries,
                            "'mahbot {} {}': the destination row must appear exactly when the \
                             operation carries it",
                            family.word,
                            operation_word(operation)
                        );
                    }
                }
            }
        }
    }

    /// A family publishing `reference` ships the asset it prints, and one without the asset does
    /// not publish the operation — so its `reference` cannot fall through to the running product.
    #[test]
    fn every_reference_operation_has_its_reference_asset() {
        for family in FAMILIES {
            if let Surface::Operations(operations) = family.surface {
                let publishes_operation = operations
                    .iter()
                    .any(|operation| operation.action == REFERENCE);
                assert_eq!(
                    publishes_operation,
                    family.reference.is_some(),
                    "'mahbot {}': the `reference` operation and its asset must come together",
                    family.word
                );
            }
        }
    }

    /// Each family's `reference` operation prints its own surface: the settings text for `config`,
    /// the workspaces text for `workspace`, and the peers reference for `peers`.
    #[test]
    fn each_reference_operation_prints_its_own_surface() {
        let reference = |word: &str| -> String {
            let family = family_of(word);
            static_text(family, operation_of(word, REFERENCE))
                .unwrap_or_else(|| panic!("'mahbot {word} reference' must be answered here"))
                .text()
        };
        assert_eq!(
            reference("config"),
            crate::settings::config_reference(),
            "'mahbot config reference' must print the settings reference"
        );
        assert_eq!(
            reference("workspace"),
            crate::settings::workspace_reference(),
            "'mahbot workspace reference' must print the workspaces reference"
        );
        let peers = reference("peers");
        assert!(
            peers.contains("# peers — reference") && peers.contains("invite"),
            "'mahbot peers reference' must print the peers surface: {peers}"
        );
        assert_ne!(
            reference("config"),
            reference("workspace"),
            "the two surfaces have one text each, never the other's"
        );
    }

    #[test]
    fn parsing_refuses_misuse_without_echoing_a_value() {
        /// One misuse case: the tokens, the flag its reason names, and the values never echoed.
        struct Case {
            family: &'static str,
            operation: &'static str,
            tokens: &'static [&'static str],
            names: &'static str,
            values: &'static [&'static str],
        }
        let cases = [
            Case {
                family: "workspace",
                operation: "list",
                tokens: &["--nope", "VAL1"],
                names: "--nope",
                values: &["VAL1"],
            },
            Case {
                family: "workspace",
                operation: "list",
                tokens: &["--workspace"],
                names: "--workspace",
                values: &[],
            },
            Case {
                family: "workspace",
                operation: "list",
                tokens: &["VAL3"],
                names: "unexpected argument",
                values: &["VAL3"],
            },
            Case {
                family: "workspace",
                operation: "ticket",
                tokens: &["--ticket-id", "proj-7", "--full=VAL4"],
                names: "--full",
                values: &["VAL4"],
            },
            Case {
                family: "users",
                operation: "grant-tool",
                tokens: &["--user", "VAL5", "--user", "VAL6"],
                names: "--user",
                values: &["VAL5", "VAL6"],
            },
        ];
        for Case {
            family,
            operation: operation_word,
            tokens,
            names,
            values,
        } in cases
        {
            let reason = parse(family, operation_word, tokens)
                .err()
                .unwrap_or_else(|| panic!("'{family} {operation_word}' {tokens:?} must be misuse"));
            assert!(
                reason.contains(names),
                "'{family} {operation_word}' must name '{names}', got: {reason}"
            );
            for value in values {
                assert!(
                    !reason.contains(value),
                    "a usage error must never carry '{value}': {reason}"
                );
            }
        }

        let reason = parse(
            "config",
            "setup-telegram-bot",
            &["--token", "SEKRIT", "--nope"],
        )
        .err()
        .expect("a stray flag is misuse");
        assert!(
            !reason.contains("SEKRIT"),
            "a usage error must never carry a value: {reason}"
        );
        // Neither is a secret mistyped as a positional: the token is not echoed.
        let reason = parse("config", "setup-telegram-bot", &["SEKRIT"])
            .err()
            .expect("a stray token is misuse");
        assert!(
            !reason.contains("SEKRIT"),
            "a usage error must never carry a token: {reason}"
        );
    }

    /// A path that need not exist yet resolves where the command runs, and demands nothing of the
    /// filesystem; a reader's address travels verbatim while an absolute path resolves as it is.
    #[test]
    fn a_destination_path_need_not_exist_and_resolves_where_the_command_runs() {
        let here = std::env::current_dir().expect("a working directory");
        let relative = |name: &str| here.join(name).to_string_lossy().into_owned();

        // `edit create` writes its target, so a path that is not there yet is a call, not misuse.
        let p = parsed("edit", "create", &["--path", "fresh.docx"]);
        assert_eq!(p.args["path"], relative("fresh.docx"));
        if let Ok(home) = std::env::var("HOME") {
            let p = parsed("edit", "create", &["--path", "~/fresh.docx"]);
            assert_eq!(
                p.args["path"],
                std::path::Path::new(&home)
                    .join("fresh.docx")
                    .to_string_lossy()
                    .into_owned()
            );
        }

        let Surface::Standalone(flags) = &family_of("read").surface else {
            panic!("'mahbot read' is a standalone family");
        };
        let flags: &'static [Flag] = flags;
        let read = |tokens: &[&str]| -> Parsed {
            let tokens: Vec<String> = tokens.iter().map(ToString::to_string).collect();
            match parse_flags(None, "read", flags, &tokens) {
                Ok(Tail::Call(parsed)) => parsed,
                Ok(Tail::Help) => panic!("'read' must not ask for help"),
                Err(e) => panic!("'read' must parse: {e}"),
            }
        };
        let p = read(&["--path", "https://example.com/a.png"]);
        assert_eq!(p.args["path"], "https://example.com/a.png");
        let absolute = relative("plate.png");
        let p = read(&["--path", &absolute]);
        assert_eq!(p.args["path"], absolute);
    }

    /// A file the caller names must be a REGULAR file it can read: a pipe would hold the command
    /// forever, an endless device would exhaust memory. All of it is judged before anything is
    /// sent, naming the FLAG.
    #[test]
    fn the_file_the_caller_names_must_be_a_regular_file_it_can_read() {
        let reason = parse("edit", "pdf-rotate", &["--path", "./no-such-file-here.pdf"])
            .err()
            .expect("a missing reference file is misuse");
        assert!(reason.contains("--path"), "{reason}");
        assert!(
            !reason.contains("no-such-file-here"),
            "a reason must never carry a path value: {reason}"
        );

        let reason = parse(
            "edit",
            "pdf-merge",
            &[
                "--paths",
                "Cargo.toml",
                "--paths",
                "./no-such-file-here.pdf",
            ],
        )
        .err()
        .expect("one missing entry of a path list is misuse");
        assert!(reason.contains("--paths"), "{reason}");

        // Something that exists but is no regular file is misuse: only metadata is read.
        let dir = crate::util::test::test_root().join("cli-reference-not-a-file");
        std::fs::create_dir_all(&dir).expect("a directory that is no reference file");
        let reason = parse("edit", "pdf-rotate", &["--path", &dir.to_string_lossy()])
            .err()
            .expect("a directory is not a reference file");
        assert!(reason.contains("--path"), "{reason}");
        assert!(reason.contains("regular file"), "{reason}");
        assert!(
            !reason.contains("cli-reference-not-a-file"),
            "a reason must never carry a path value: {reason}"
        );

        // The same rule for a file a VALUE is read from, with a bound on its size since a value
        // travels as one argument.
        let values = crate::util::test::test_root().join("cli-value-file-guards");
        std::fs::create_dir_all(&values).expect("a place for the guard fixtures");
        let reason = parse(
            "config",
            "setup",
            &["--provider-key", &format!("@{}", values.display())],
        )
        .err()
        .expect("a directory is misuse");
        assert!(reason.contains("--provider-key"), "{reason}");
        assert!(reason.contains("regular file"), "{reason}");

        let huge = values.join("huge.txt");
        std::fs::File::create(&huge)
            .and_then(|file| file.set_len(MAX_VALUE_FILE_BYTES + 1))
            .expect("a sparse file past the bound");
        let reason = parse(
            "config",
            "setup",
            &["--provider-key", &format!("@{}", huge.display())],
        )
        .err()
        .expect("a value file past the bound is misuse");
        assert!(reason.contains("over 8 MB"), "{reason}");

        #[cfg(unix)]
        {
            // A pipe would block the read until something writes it.
            let fifo = dir.join("input.pdf");
            let _ = std::fs::remove_file(&fifo);
            let path = std::ffi::CString::new(fifo.to_string_lossy().as_bytes())
                .expect("a path without a NUL");
            // SAFETY: `mkfifo` takes a NUL-terminated path and a mode.
            if unsafe { libc::mkfifo(path.as_ptr(), 0o600) } == 0 {
                let reason = parse("edit", "pdf-rotate", &["--path", &fifo.to_string_lossy()])
                    .err()
                    .expect("a pipe is not a reference file");
                assert!(reason.contains("regular file"), "{reason}");
                let content = format!(
                    r#"[{{"type": "image", "image": "{}"}}]"#,
                    fifo.to_string_lossy()
                );
                let reason = parse(
                    "edit",
                    "create",
                    &["--path", "out.docx", "--content", &content],
                )
                .err()
                .expect("a pipe inside a value is no reference file either");
                assert!(reason.contains("--content"), "{reason}");
                assert!(reason.contains("regular file"), "{reason}");

                let value_fifo = values.join("value.fifo");
                let _ = std::fs::remove_file(&value_fifo);
                let path = std::ffi::CString::new(value_fifo.to_string_lossy().as_bytes())
                    .expect("a path without a NUL");
                // SAFETY: `mkfifo` takes a NUL-terminated path and a mode.
                if unsafe { libc::mkfifo(path.as_ptr(), 0o600) } == 0 {
                    let reason = parse(
                        "config",
                        "setup",
                        &["--provider-key", &format!("@{}", value_fifo.display())],
                    )
                    .err()
                    .expect("a pipe is misuse");
                    assert!(reason.contains("regular file"), "{reason}");
                }
            }
            // An endless device would read until memory runs out.
            let reason = parse("config", "setup", &["--provider-key", "@/dev/zero"])
                .err()
                .expect("a device is misuse");
            assert!(reason.contains("regular file"), "{reason}");
        }
    }

    /// The destination is resolved on this machine, in the directory this command was run in: a
    /// missing one, or one that is no directory, is misuse.
    #[test]
    fn the_destination_is_resolved_and_the_products_own_places_are_refused() {
        // The default destination is the directory this command was run in. A tree under a governed
        // root is refused like any other place — the rule is about the PLACE.
        let cwd = std::env::current_dir().expect("a working directory");
        let cwd_string = cwd.to_string_lossy().into_owned();
        let named = resolve_output_dir(Some(&cwd_string)).ok();
        assert_eq!(resolve_output_dir(None).ok(), named);
        if let Some(resolved) = named {
            assert_eq!(
                resolved,
                crate::util::strip_verbatim_prefix(
                    &std::fs::canonicalize(&cwd).expect("the working directory canonicalizes")
                )
                .to_string_lossy()
                .into_owned()
            );
        }

        // A destination that is not there is misuse, never created.
        let absent = crate::util::test::test_root().join("no-such-destination");
        let reason = resolve_output_dir(Some(&absent.to_string_lossy()))
            .expect_err("a missing destination is misuse");
        assert!(reason.contains("cannot be used"), "{reason}");
        assert!(!absent.exists(), "the command must create no directory");

        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
        let reason = resolve_output_dir(Some(&file.to_string_lossy()))
            .expect_err("a file is not a destination");
        assert!(reason.contains("is not a directory"), "{reason}");

        // The product's own temporary area, however it is spelled — a link into it is refused too.
        // The check is on the RESOLVED path, so a machine without the area has nothing to refuse.
        let temp = std::env::temp_dir();
        if temp.is_dir() {
            let reason = resolve_output_dir(Some(&temp.to_string_lossy()))
                .expect_err("the product's temporary area is refused");
            assert!(reason.contains("temporary area"), "{reason}");
            #[cfg(unix)]
            {
                let link = crate::util::test::test_root().join("cli-destination-link");
                let _ = std::fs::remove_file(&link);
                if std::os::unix::fs::symlink(&temp, &link).is_ok() {
                    let reason = resolve_output_dir(Some(&link.to_string_lossy()))
                        .expect_err("a path resolving into it is refused too");
                    assert!(reason.contains("temporary area"), "{reason}");
                }
            }
        }

        // The product's own data directory, and everything under it. The rule is asserted without
        // the filesystem: a machine without the directory has nothing resolvable inside it.
        let data = crate::config::default_config_dir().expect("the storage root resolves");
        let inside = data.join("somewhere");
        assert!(
            cleanup_governed(&inside).is_some(),
            "the product's own data directory is refused"
        );
        if data.is_dir() {
            let reason = resolve_output_dir(Some(&data.to_string_lossy()))
                .expect_err("the product's data directory is refused");
            assert!(reason.contains("data directory"), "{reason}");
        }
    }

    #[test]
    fn attempt_decisions_map_to_the_documented_streams_and_exit_codes() {
        let done = verdict(
            "config",
            CallAttempt::Answered(CallReply::done("token saved")),
        );
        assert_eq!(done.answer.as_deref(), Some("token saved"));
        assert_eq!(done.diagnostic, None);
        assert_eq!(done.code, Exit::Ok);

        let refused = verdict(
            "config",
            CallAttempt::Answered(CallReply::refused("no such user 'bob'")),
        );
        assert_eq!(refused.answer.as_deref(), Some("no such user 'bob'"));
        assert_eq!(refused.diagnostic, None, "a refusal needs no note of ours");
        assert_eq!(refused.code, Exit::Failed);

        let partial = verdict(
            "workspace",
            CallAttempt::Answered(CallReply::partial("froze 2 of 3")),
        );
        assert_eq!(partial.answer.as_deref(), Some("froze 2 of 3"));
        assert!(
            partial.diagnostic.is_some(),
            "a partly carried-out operation needs its own note"
        );
        assert_eq!(partial.code, Exit::Failed);

        // The two the wire client should never hand over: not taken on, sentence to stderr.
        for reply in [
            CallReply::not_accepted("still starting"),
            CallReply::unavailable("cannot serve operations"),
        ] {
            let wording = reply.answer.clone();
            let decision = verdict("workspace", CallAttempt::Answered(reply));
            assert_eq!(decision.answer, None);
            assert_eq!(
                decision.diagnostic.as_deref(),
                Some(format!("mahbot workspace: {wording}").as_str())
            );
            assert_eq!(decision.code, Exit::Environment);
        }

        let not_served = verdict(
            "workspace",
            CallAttempt::NotServed("no endpoint".to_string()),
        );
        assert_eq!(not_served.answer, None);
        assert_eq!(
            not_served.diagnostic.as_deref(),
            Some("mahbot workspace: no endpoint"),
            "a diagnostic of ours names this command"
        );
        assert_eq!(not_served.code, Exit::Environment);

        let severed = verdict(
            "workspace",
            CallAttempt::Severed(anyhow::anyhow!("the answer could not be read")),
        );
        assert_eq!(severed.answer, None);
        let line = severed.diagnostic.as_deref().expect("a diagnostic");
        assert!(
            line.contains("could not be confirmed") && line.contains("NOT sent again"),
            "an unconfirmed outcome must say plainly what is unknown: {line}"
        );
        assert_eq!(
            line.matches("sent again").count(),
            1,
            "the conclusion is stated once, with the cause beside it: {line}"
        );
        assert_eq!(severed.code, Exit::Failed);
    }

    /// Misuse is exit 3, decided before the environment is touched: no instance here.
    #[tokio::test]
    async fn misuse_is_exit_3_before_the_environment_is_probed() {
        let invocations: [&[&str]; 12] = [
            &["config"],
            &["config", "no-such-operation"],
            &["workspace", "list", "--nope", "x"],
            &["workspace", "list", "--workspace"],
            &["workspace", "list", "proj"],
            &["agents", "--nope"],
            &["edit"],
            &["edit", "no-such-operation"],
            &["users", "grant-tool", "--nope"],
            &["edit", "create", "--nope"],
            &[
                "edit",
                "create",
                "--path",
                "x",
                "--output-dir",
                "/no/such/place",
            ],
            &["workspace", "list", "--output-dir", "/tmp"],
        ];
        for invocation in invocations {
            let args = invocation
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>();
            let cli =
                family(&args[0]).unwrap_or_else(|| panic!("'{}' must be a family word", args[0]));
            let code = run(cli, &args[1..]).await;
            assert_eq!(code, Exit::Usage.code(), "{invocation:?}");
        }
    }

    fn ask_tokens(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(ToString::to_string).collect()
    }

    /// The arguments one `ask` command line carries, read back as the instance reads them — the two
    /// sides of the contract checked against each other.
    fn ask_call(tokens: &[&str]) -> crate::ask::AskArgs {
        match parse_ask(&ask_tokens(tokens)) {
            Ok(AskTail::Call(args)) => {
                serde_json::from_value(args).expect("the arguments are the instance's")
            }
            _ => panic!("{tokens:?} must parse into a call"),
        }
    }

    #[test]
    fn ask_reads_the_file_form_and_its_escape() {
        let args = ask_call(&[
            "--turn",
            "user:./@not-a-file",
            "--turn",
            "user:plain text",
            "--turn",
            "user:@notes.md",
        ]);
        assert_eq!(args.turns[0].text.as_deref(), Some("@not-a-file"));
        assert_eq!(args.turns[1].text.as_deref(), Some("plain text"));
        let expected = std::env::current_dir()
            .expect("a working directory")
            .join("notes.md");
        assert_eq!(
            args.turns[2].file.as_deref(),
            Some(expected.to_string_lossy().as_ref()),
            "a relative `@` resolves where the command runs"
        );
    }

    fn chat_tokens(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(ToString::to_string).collect()
    }

    /// The surface request one `chat` command line carries.
    fn chat_surface(tokens: &[&str]) -> SurfaceRequest {
        match parse_chat(&chat_tokens(tokens)) {
            Ok(Some(ChatTail::Surface(request))) => request,
            _ => panic!("{tokens:?} must parse into a surface request"),
        }
    }

    /// The send plan one `chat send as` command line carries.
    fn chat_send_plan(tokens: &[&str]) -> ChatSendPlan {
        match parse_chat(&chat_tokens(tokens)) {
            Ok(Some(ChatTail::ChatSend(plan))) => *plan,
            _ => panic!("{tokens:?} must parse into a send plan"),
        }
    }
    /// The arguments one `chat send to` command line carries, read back as the instance reads them.
    fn chat_call(tokens: &[&str]) -> serde_json::Value {
        match parse_chat(&chat_tokens(tokens)) {
            Ok(Some(ChatTail::Call(args))) => args,
            _ => panic!("{tokens:?} must parse into a call"),
        }
    }

    #[test]
    fn chat_parses_history_state_and_send_into_the_surface_requests() {
        let history = chat_surface(&["history"]);
        assert_eq!(history.identity.account, "admin");
        let SurfaceOp::ChatHistory { query } = history.op else {
            panic!("history must be a ChatHistory op");
        };
        assert!(query.limit.is_none());

        let history = chat_surface(&[
            "history", "--user", "alice", "--limit", "5", "--before", "10", "--after", "2",
            "--thread", "7",
        ]);
        assert_eq!(history.identity.account, "alice");
        let SurfaceOp::ChatHistory { query } = history.op else {
            panic!("history must be a ChatHistory op");
        };
        assert_eq!(query.limit, Some(5));
        assert_eq!(query.before, Some(10));
        assert_eq!(query.after, Some(2));
        assert_eq!(query.thread, Some(7));

        let state = chat_surface(&["state", "--user=bob"]);
        assert_eq!(state.identity.account, "bob");
        assert!(matches!(state.op, SurfaceOp::ChatState));

        let send_as = chat_send_plan(&[
            "send",
            "as",
            "--user",
            "alice",
            "--reply-to",
            "3",
            "--idempotency-key",
            "k1",
            "hello",
            "world",
        ]);
        assert_eq!(send_as.identity.account, "alice");
        assert_eq!(send_as.text, "hello world");
        assert!(send_as.uploads.is_empty());
        assert_eq!(send_as.reply_to, Some(3));
        assert_eq!(send_as.idempotency_key.as_deref(), Some("k1"));
        assert_eq!(
            send_as.channel.as_deref(),
            Some(crate::chat::CHANNEL_CHAT_API)
        );

        let send_to = chat_call(&["send", "to", "just", "this"]);
        assert_eq!(send_to["action"], "send_to");
        assert_eq!(send_to["user"], "admin");
        assert_eq!(send_to["text"], "just this");
        assert!(send_to.get("reply_to").is_none());
        assert!(send_to.get("idempotency_key").is_none());

        // The core judges the limit's range: the parser hands the number on.
        let history = chat_surface(&["history", "--limit", "0"]);
        let SurfaceOp::ChatHistory { query } = history.op else {
            panic!("history must be a ChatHistory op");
        };
        assert_eq!(query.limit, Some(0));

        // A leading `--` ends the flags, so a message may start with `--`.
        let send_as = chat_send_plan(&["send", "as", "--", "--not-a-flag", "hi"]);
        assert_eq!(send_as.text, "--not-a-flag hi");
    }

    #[test]
    fn chat_send_renders_enrichment_notices() {
        let outcome = crate::surface::ChatSendOutcome::Accepted {
            message: crate::surface::ChatMessage {
                id: 7,
                direction: crate::ChatDirection::User,
                role: None,
                created_at: "2026-01-01T00:00:00Z".to_string(),
                finished_at: None,
                channel: "chat_api".to_string(),
                status: "queued".to_string(),
                reply_to: None,
                thread: 7,
                parts: Vec::new(),
            },
            correlation: None,
            duplicate: false,
            resync: false,
            notices: vec!["the recording could not be transcribed".to_string()],
        };
        let text = render_chat_send(&outcome).expect("rendered");
        assert!(text.contains("Sent — message id 7."), "{text}");
        assert!(
            text.contains("the recording could not be transcribed"),
            "a transcription failure notice must reach the CLI sender: {text}"
        );
    }

    #[test]
    fn chat_refuses_misuse_and_answers_help_at_any_operation() {
        for tokens in [
            Vec::<&str>::new(),
            vec!["bogus"],
            vec!["history", "--limit", "x"],
            vec!["history", "--before", "x"],
            vec!["history", "--bogus", "x"],
            vec!["state", "--limit", "5"],
            vec!["send"],
            vec!["send", "sideways", "hi"],
            vec!["send", "as"],
            vec!["send", "as", "--bogus", "hi"],
            vec!["send", "as", "--reply-to", "x", "hi"],
        ] {
            let owned = chat_tokens(&tokens);
            assert!(
                matches!(parse_chat(&owned), Err(_)),
                "{tokens:?} must be misuse"
            );
        }
        for tokens in [
            vec!["-h"],
            vec!["--help"],
            vec!["history", "-h"],
            vec!["state", "--help"],
            vec!["send", "-h"],
            vec!["send", "as", "--help"],
            vec!["send", "to", "-h"],
        ] {
            let owned = chat_tokens(&tokens);
            assert!(
                matches!(parse_chat(&owned), Ok(None)),
                "{tokens:?} must be help"
            );
        }
    }

    #[test]
    fn chat_send_uploads_local_marker_files_and_leaves_urls_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.txt");
        std::fs::write(&file, b"hi").unwrap();
        let text = format!(
            "look [FILE:{}] [VIDEO:https://example.com/c.mp4]",
            file.display()
        );
        let (text, uploads) = split_local_uploads(&text).expect("split");
        assert_eq!(uploads.len(), 1);
        assert_eq!(uploads[0].path, file);
        assert_eq!(uploads[0].name, "a.txt");
        assert_eq!(uploads[0].kind, crate::surface::MediaKind::File);
        assert!(
            !text.contains(&file.to_string_lossy().to_string()),
            "{text}"
        );
        assert!(text.contains("[VIDEO:https://example.com/c.mp4]"), "{text}");
        let missing = split_local_uploads("[IMAGE:pics/none.png]").unwrap_err();
        assert!(missing.contains("file not found"), "{missing}");
        let subdir = dir.path().join("subdir");
        std::fs::create_dir(&subdir).unwrap();
        let not_file = split_local_uploads(&format!("[FILE:{}]", subdir.display())).unwrap_err();
        assert!(not_file.contains("not a file"), "{not_file}");

        // An explicit path must name the file it means: a misspelled directory is not repaired.
        let uploads_dir = dir.path().join("uploads");
        std::fs::create_dir(&uploads_dir).unwrap();
        std::fs::write(uploads_dir.join("note.txt"), b"hi").unwrap();
        let misspelled = dir.path().join("upload").join("note.txt");
        let misspelled = split_local_uploads(&format!("[FILE:{}]", misspelled.display()))
            .expect_err("a misspelled path is not repaired");
        assert!(misspelled.contains("file not found"), "{misspelled}");

        // Prose mentions and code are not uploads.
        for text in [
            "[FILE:report]",
            "```\n[IMAGE:pics/none.png]\n```",
            "inline `[FILE:pics/none.png]` stays text",
        ] {
            let (left, uploads) = split_local_uploads(text).expect("not a file target");
            assert!(uploads.is_empty(), "{text}");
            assert_eq!(left, text);
        }
    }

    #[test]
    fn workspace_board_ticket_and_comment_map_onto_the_surface() {
        let request = workspace_surface_request(&serde_json::json!({
            "action": "board",
            "workspace": "ws1",
            "phase": "queued",
        }))
        .expect("board request")
        .expect("a surface request");
        let SurfaceOp::BoardList { filter } = request.op else {
            panic!("board must be a BoardList op");
        };
        assert!(filter.managed_only);
        assert_eq!(filter.workspace.as_deref(), Some("ws1"));
        assert_eq!(
            filter.phase,
            Some(crate::pipeline::board::TicketPhase::Queued)
        );

        let request = workspace_surface_request(&serde_json::json!({
            "action": "ticket",
            "ticket_id": "ws1-7",
            "full": true,
        }))
        .expect("ticket request")
        .expect("a surface request");
        assert!(matches!(
            request.op,
            SurfaceOp::BoardGet {
                ticket_id,
                managed_only: true
            } if ticket_id == "ws1-7"
        ));

        let request = workspace_surface_request(&serde_json::json!({
            "action": "comment",
            "ticket_id": "ws1-7",
            "content": "a note",
        }))
        .expect("comment request")
        .expect("a surface request");
        assert!(matches!(
            request.op,
            SurfaceOp::TicketComment {
                ticket_id,
                content,
                managed_only: true
            } if ticket_id == "ws1-7" && content == "a note"
        ));

        let request = workspace_surface_request(&serde_json::json!({
            "action": "archive",
            "workspace": "ws1",
        }))
        .expect("archive request")
        .expect("a surface request");
        assert!(matches!(
            request.op,
            SurfaceOp::TicketArchiveAllCompleted {
                workspace: Some(name),
            } if name == "ws1"
        ));
        let request = workspace_surface_request(&serde_json::json!({ "action": "archive" }))
            .expect("archive all request")
            .expect("a surface request");
        assert!(matches!(
            request.op,
            SurfaceOp::TicketArchiveAllCompleted { workspace: None }
        ));

        // Other workspace operations stay on the tool channel.
        assert!(
            workspace_surface_request(&serde_json::json!({ "action": "list" }))
                .expect("list")
                .is_none()
        );
        assert!(
            workspace_surface_request(
                &serde_json::json!({ "action": "board", "phase": "archived" })
            )
            .is_err(),
            "an archived board query is refused"
        );
    }
}
