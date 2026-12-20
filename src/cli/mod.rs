//! Command-line frontends onto the RUNNING product.
//!
//! A family here is no second implementation: `mahbot config …`, `workspace`, `agents`, `edit`,
//! `mcp` and the file families carry the operation into the live instance, where the very tool an
//! agent calls runs it. No store is opened or written here, so there is no second writer and no
//! second copy of any rule. `debug` and `trace` read the product itself and are dispatched before
//! the instance lock, so they answer with the product stopped.
//!
//! A producing family adds a destination — the COMMAND LINE's own operand, never a tool argument
//! ([`FlagKind::Destination`]) — refused where the product's cleanup would later empty it
//! ([`resolve_output_dir`]). It is the FALLBACK for the place an operation writes into, so an
//! operation whose own [`FlagKind::Output`] always names where its files go declares none.
//!
//! Also here: the readiness signal, [`instance`], the family registry, the command table
//! ([`entry_point`]), argv parsing, help and [`Exit`]. The flag grammar is [`grammar`].
//!
//! A family also takes the CALLER's paths: relative to this command's directory, `~` against home,
//! and a reference file that is missing or unreadable refused as misuse before anything is sent
//! ([`caller_path`], [`resolve_embedded_paths`]).

pub(crate) mod grammar;
pub(crate) mod instance;
pub mod trace;

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::db::ipc::{CallAttempt, CallOutcome, CallRequest};
use crate::util::lock::InstanceLockState;

/// The product's `--help`: every public entry point must appear here; a test ties the two.
pub const TOP_LEVEL_USAGE: &str = "\
mahbot — autonomous agentic engineering system with a GUI dashboard daemon

Usage:
  mahbot                 Launch the GUI dashboard daemon
  mahbot paused          Launch the daemon with every managed workspace
                         paused (no ticket is claimed or advanced)
  mahbot audio <operation> [flags]
                         Speech on the command line: a recording into text, text
                         into a spoken WAV file
  mahbot chrome <args>   Browser automation CLI over the shared chrome core
  mahbot debug           Read-only SQL query tool against the live stores
  mahbot trace [flags]   Read the tail or a byte range of the product's own record
                         (trace.log): how it started, what panicked, what faulted
  mahbot bench-openrouter <args>
                         Standalone OpenRouter provider benchmark
  mahbot config <operation> [flags]
                         Read and write the RUNNING product's settings, set it up
                         in one command, and manage its users, tool grants, web
                         search and custom roles; 'mahbot config reference' lists
                         every action and field
  mahbot workspace <operation> [flags]
                         Work with the RUNNING product's workspaces, their
                         tickets and board, each workspace's own settings and
                         commands, and its profile; 'mahbot workspace reference'
                         lists every action and field
  mahbot agents <operation> [flags]
                         Hand work to any agent — dispatch a message, put a note
                         into a running one, start a research round, list the
                         active ones, stop one, or read a dispatch's result; the
                         acknowledgement prints the branch name and the job id
                         that 'mahbot agents result --job-id <id>' reads
  mahbot mcp <operation> [flags]
                         Add, connect and grant MCP servers — remote over HTTP or
                         local through bun or uvx — inspect what they offer, and
                         call one of their tools; 'mahbot mcp reference' lists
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
  mahbot image gen [flags]
                         Produce a picture with the RUNNING product's picture tool
  mahbot video gen [flags]
                         Produce or edit a clip with the RUNNING product's video
                         tool
  mahbot photocraft <operation> [flags]
                         Edit images deterministically with the RUNNING product's
                         PhotoCraft engine — layered editing with styles, masks and
                         groups, adjustments, filters, geometry, crop, perspective
                         and content-aware work, type, paths, selections and
                         timeline operations, wide format conversion, export
                         options, folder batches and recorded actions;
                         'mahbot photocraft reference' lists every action and field

Options:
  -h, --help             Print this help and exit
  -V, --version          Print the version and exit

Environment:
  MAHBOT_HEADLESS=1      Run the service without a window, whatever the display
                         says (a graphical host with an unusable one)";

/// The transport tag the command line's operations are attributed to: recorded as shell-sent.
pub(crate) const CHANNEL: &str = "cli";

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

/// The exit-code classes a command line here separates — the same numbering `mahbot audio` uses.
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
    /// The tool's own `action` value, or `None` where the tool takes no action (the picture tool
    /// and the video tool): the operation then IS that tool.
    pub(crate) action: Option<&'static str>,
    pub(crate) purpose: &'static str,
    /// The flags this operation takes, in the order its help lists them.
    pub(crate) flags: &'static [Flag],
}

/// The sub-command word of one operation, derived so it can never be spelled a way its tool or
/// action is not (`fill_template` → `fill-template`, `image_gen` in `image` → `gen`).
fn operation_word(family: &Family, operation: &Operation) -> String {
    match operation.action {
        Some(action) => action.replace('_', "-"),
        None => family
            .tool
            .strip_prefix(family.word)
            .unwrap_or(family.tool)
            .trim_start_matches('_')
            .replace('_', "-"),
    }
}

/// The argument carrying the picture tool's generations: its flags are one generation's own
/// settings, so this command builds the single generation it asks for itself.
const GENERATIONS_ARG: &str = "generations";

/// Fold the picture tool's flat flags into the one generation this command asks for, a flag left
/// out left out of the generation too.
fn fold_one_generation(args: &mut serde_json::Value) {
    /// The settings one picture's generation carries — the tool schema's own entries.
    const GENERATION_SETTINGS: &[&str] = &["images", "aspect_ratio", "size"];
    let Some(map) = args.as_object_mut() else {
        return;
    };
    let mut generation = serde_json::Map::new();
    for setting in GENERATION_SETTINGS {
        if let Some(value) = map.remove(*setting) {
            generation.insert((*setting).to_string(), value);
        }
    }
    map.insert(
        GENERATIONS_ARG.to_string(),
        serde_json::Value::Array(vec![generation.into()]),
    );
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
        Surface::Operations([operation]) if operation.action.is_none() => format!(
            "mahbot {} {} [flags]",
            family.word,
            operation_word(family, operation)
        ),
        Surface::Operations(_) => format!("mahbot {} <operation> [flags]", family.word),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Flag {
    /// The tool's own argument name; the command-line spelling is derived from it (`ticket_id` →
    /// `--ticket-id`), so a flag can never be spelled a way the tool does not read.
    pub(crate) arg: &'static str,
    pub(crate) kind: FlagKind,
    pub(crate) purpose: &'static str,
}

/// How a flag carries its value — the shape of the tool argument it fills. `./@…` is the literal
/// text beginning with `@`, and — for the kinds that say so ([`Self::has_file_form`]) — `@<file>`
/// IS what that file holds. A kind whose value names a path also RESOLVES it (see [`caller_path`]):
/// a `Path` its one value, a `PathList` every entry, a `Structured` every string its fields name, a
/// `Directory` its folder — and an `UncheckedPath`, an `Output` and an `AddressOrPath` too, minus
/// the proof it is there.
#[derive(Clone, Copy)]
pub(crate) enum FlagKind {
    Value,
    /// One value per occurrence taken VERBATIM, with no `@<file>` form: a value that may begin with
    /// `@`, like an npm package name (`--target @scope/server`).
    Text,
    /// One value per occurrence that NAMES A FILE here (`--path report.pdf`), resolved before it is
    /// sent: a relative one in the directory this command was run in, `~` against home. It must
    /// also be readable, which is the caller's misuse.
    Path,
    /// One path per occurrence that NEED NOT BE THERE YET — a destination the operation creates, or
    /// a folder whose contents are its input. No `@<file>` form.
    UncheckedPath,
    /// One path OR address per occurrence: an address the reader's own test
    /// ([`crate::util::http::address_of`]) recognises travels VERBATIM; anything else resolves as
    /// [`UncheckedPath`](Self::UncheckedPath) does.
    AddressOrPath,
    /// One DIRECTORY per occurrence (`--path ./proj`): resolved as [`Path`](Self::Path) is, and it
    /// must be there — a typo is misuse here. No `@<file>` form.
    Directory,
    /// One NUMBER per occurrence (`--duration 8`). A value that is no JSON number travels as text,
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
    /// The operation's OWN output flag: one path per occurrence naming where its produced files go.
    /// A call that gives it takes the place from it, so the destination is only the fallback.
    Output,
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

const PROFILE_READ: Operation = Operation {
    action: Some("profile"),
    purpose: "Read a workspace's profile: who staffs development, the reviewer and the tester, \
              what confirmation puts in force and the project's checks",
    flags: &[Flag {
        arg: "workspace",
        kind: FlagKind::Value,
        purpose: "The managed workspace whose profile is read",
    }],
};

const PROFILE_CONFIRM: Operation = Operation {
    action: Some("confirm_profile"),
    purpose: "Accept a workspace's profile — the pipeline runs from the next stage round",
    flags: &[Flag {
        arg: "workspace",
        kind: FlagKind::Value,
        purpose: "The managed workspace whose profile is confirmed",
    }],
};

const PROFILE_SET: Operation = Operation {
    action: Some("set_profile"),
    purpose: "Change part of a workspace's profile; an unedited field keeps following the \
              default",
    flags: &[
        Flag {
            arg: "workspace",
            kind: FlagKind::Value,
            purpose: "The managed workspace whose profile changes",
        },
        Flag {
            arg: "stage",
            kind: FlagKind::Value,
            purpose: "The stage whose staffing changes: in_development, reviewer or tester",
        },
        Flag {
            arg: "role",
            kind: FlagKind::Value,
            purpose: "Who staffs the stage — `builtin` for the shipped role, `none` to drop the \
                      reviewer, or one of your custom roles by name",
        },
        Flag {
            arg: "criteria",
            kind: FlagKind::Value,
            purpose: "The criteria the reviewer or tester judges by — replaces the shipped list; \
                      empty restores it",
        },
    ],
};

const PROFILE_RESET: Operation = Operation {
    action: Some("reset_profile"),
    purpose: "Return every profile field to the shipped default, keeping the confirmation",
    flags: &[Flag {
        arg: "workspace",
        kind: FlagKind::Value,
        purpose: "The managed workspace whose profile is reset",
    }],
};

/// A dispatch's work: the same argument the old `send` family carried.
const AGENTS_MESSAGE_FLAG: Flag = Flag {
    arg: "message",
    kind: FlagKind::Value,
    purpose: "The work to hand over; make it self-contained — the addressee cannot \
              see your conversation (required)",
};

const AGENTS_ADDRESSEE_FLAG: Flag = Flag {
    arg: "addressee",
    kind: FlagKind::Value,
    purpose: crate::tools::send::ADDRESSEE_FLAG_HELP,
};

const AGENTS_PLACE_FLAG: Flag = Flag {
    arg: "place",
    kind: FlagKind::Value,
    purpose: "The folder the addressee works in: for 'manager', the managed \
              workspace to message, by its managed name or its own folder; for \
              'role', a folder path, or 'personal:<user>'; a worker or a worker \
              branch works in a directory outside the managed workspaces (one \
              inside is refused), and a managed workspace is entered from outside \
              its pipeline only through its Manager — a pipeline stage's own \
              dispatch may use its own managed workspace. A step that names no \
              'place' works in the folder the nearest earlier step named — with \
              none named anywhere before it, in your own workspace — and a folder \
              named here is the one the chain's later steps work in when they name \
              none",
};

const AGENTS_BRANCH_FLAG: Flag = Flag {
    arg: "branch",
    kind: FlagKind::Value,
    purpose: "The branch to continue or create — a worker branch's, or a custom \
              role's own named branch (ASCII letters, digits, '_' and '-', at most \
              32 chars)",
};

const AGENTS_NAME_FLAG: Flag = Flag {
    arg: "name",
    kind: FlagKind::Value,
    purpose: "The name the chosen address takes: for 'role', the custom role to \
              start (it must exist); for 'guest', the account name of the guest whose \
              own assistant receives the message",
};

const AGENTS_FOR_FLAG: Flag = Flag {
    arg: "for",
    kind: FlagKind::Value,
    purpose: "Where this step's answer goes next, so one call runs a whole chain: a \
              JSON object with an 'addressee' ('worker', 'worker_branch' or 'role'), \
              that address's own 'place', 'branch' or 'name', and its own 'for' for \
              the step after it — at most ten steps including this call. A step that \
              names no 'place' works in the folder the nearest earlier step named. \
              Only the final answer arrives; requires an explicit '--addressee'",
};

const AGENTS_EXTRACT_FLAG: Flag = Flag {
    arg: "extract",
    kind: FlagKind::Value,
    purpose: "The JSON schema the answer must come back as, inline or as @file: the \
              answer then arrives as that JSON document instead of prose, and when \
              it cannot be produced the whole answer is forwarded unchanged. \
              Available for 'worker', 'worker_branch', 'manager' and 'role' only; \
              requires an explicit '--addressee'",
};

const AGENTS_DELIVER_FLAG: Flag = Flag {
    arg: crate::tools::send::DELIVER_ARG,
    kind: FlagKind::Present,
    purpose: "Deliver the result to its addressee; on by default — write \
              '--deliver=false' to suppress it: nothing is delivered, no notice and no \
              failure, and the answer is readable only with 'mahbot agents result \
              --job-id <id>'. Refused for 'assistant' and 'guest', where the message is the \
              work itself",
};

/// The note a `message` puts into an agent that already exists.
const AGENTS_NOTE_FLAG: Flag = Flag {
    arg: "message",
    kind: FlagKind::Value,
    purpose: "The note to put into the agent at its next round boundary, or as a new turn when \
              idle; make it self-contained — the agent cannot see your conversation (required)",
};

const AGENTS_AGENT_FLAG: Flag = Flag {
    arg: "agent",
    kind: FlagKind::Value,
    purpose: "The branch name or the agent id, as 'mahbot agents list' shows it",
};

const AGENTS_ROLE_NAME_FLAG: Flag = Flag {
    arg: "name",
    kind: FlagKind::Value,
    purpose: "The custom role to start, when the note names no live agent — it must exist",
};

const AGENTS_QUESTION_FLAG: Flag = Flag {
    arg: "message",
    kind: FlagKind::Value,
    purpose: "The question for the analysts (required)",
};

const AGENTS_DEPTH_FLAG: Flag = Flag {
    arg: "depth",
    kind: FlagKind::Value,
    purpose: "'quick' for one round or 'deep' for a multi-round research",
};

const AGENTS_RESEARCH_PLACE_FLAG: Flag = Flag {
    arg: "place",
    kind: FlagKind::Value,
    purpose: "The folder a 'quick' round runs in: a managed workspace name \
              or an absolute path — a managed workspace is entered from \
              outside its pipeline only through its Manager, while a pipeline \
              stage's own quick round may use its own managed workspace; a \
              'deep' round refuses 'place'. Omit it for your own workspace",
};

const AGENTS_JOB_ID_FLAG: Flag = Flag {
    arg: "job_id",
    kind: FlagKind::Value,
    purpose: "The job id a dispatch's acknowledgement printed",
};

/// The command lines this file fronts: the admin Assistant's own toolset — the tool each family
/// names, and nothing else the owner holds. Words are derived from here, so no surface keeps a
/// stale list.
pub(crate) const FAMILIES: &[Family] = &[
    Family {
        word: "config",
        tool: "config",
        reference: None,
        purpose: "Read and write the running product's settings — provider and endpoint, models, \
                  media, web search, Telegram, audio, updates, accounts, grants and custom roles — \
                  and set it all up in one command",
        surface: Surface::Operations(&[
            Operation {
                action: Some("reference"),
                purpose: "Print every action and field of this surface",
                flags: &[],
            },
            Operation {
                action: Some("about"),
                purpose: "Print the product's own README — what this system is, for a machine you \
                          are new to",
                flags: &[],
            },
            Operation {
                action: Some("get"),
                purpose: "Read one setting's effective value, whole",
                flags: &[Flag {
                    arg: "setting",
                    kind: FlagKind::Value,
                    purpose: "The setting's name — `reference` lists every one; a credential \
                              answers only that it is set, with a hint",
                }],
            },
            Operation {
                action: Some("list"),
                purpose: "Summarise every setting's effective value — a long value is clipped; \
                          credentials left out",
                flags: &[],
            },
            Operation {
                action: Some("set"),
                purpose: "Change one setting; the new value is in use at once, with no restart",
                flags: &[
                    Flag {
                        arg: "setting",
                        kind: FlagKind::Value,
                        purpose: "The setting to change — `reference` lists every one",
                    },
                    Flag {
                        arg: "value",
                        kind: FlagKind::Value,
                        purpose: "Its new value; write `@file` to read a credential from a file",
                    },
                ],
            },
            Operation {
                action: Some(crate::setup::ACTION),
                purpose: "Set the whole product up in one run — the model provider, the Telegram \
                          bot and which account is the owner — changing only what is given",
                flags: &[
                    Flag {
                        arg: "provider_key",
                        kind: FlagKind::Value,
                        purpose: "The OpenRouter API key; write `@file` to read it from a file",
                    },
                    Flag {
                        arg: "provider_endpoint",
                        kind: FlagKind::Value,
                        purpose: "A custom OpenAI-compatible endpoint URL (an optional key goes \
                                  with --provider-endpoint-key)",
                    },
                    Flag {
                        arg: "provider_endpoint_key",
                        kind: FlagKind::Value,
                        purpose: "The custom endpoint's own key; write `@file` to read it from a \
                                  file",
                    },
                    Flag {
                        arg: "clear_provider_endpoint",
                        kind: FlagKind::Present,
                        purpose: "Go back to OpenRouter's own endpoint; the custom key goes with \
                                  it",
                    },
                    Flag {
                        arg: "telegram_token",
                        kind: FlagKind::Value,
                        purpose: "The Telegram bot token from BotFather; write `@file` to read it \
                                  from a file",
                    },
                    Flag {
                        arg: "owner",
                        kind: FlagKind::Value,
                        purpose: "The owner's Telegram @username or numeric id — write './@name' \
                                  for the '@' spelling, which otherwise names a file",
                    },
                    Flag {
                        arg: "unbind_owner",
                        kind: FlagKind::Present,
                        purpose: "Remove the owner's Telegram binding",
                    },
                ],
            },
            Operation {
                action: Some("setup_telegram_bot"),
                purpose: "Save the Telegram bot token from BotFather",
                flags: &[Flag {
                    arg: "token",
                    kind: FlagKind::Value,
                    purpose: "The bot token BotFather gave you",
                }],
            },
            Operation {
                action: Some("bind_telegram"),
                purpose: "Bind a Telegram account — your own, or a guest named with --user",
                flags: &[
                    Flag {
                        arg: "handle",
                        kind: FlagKind::Value,
                        purpose: "Their Telegram username or numeric id — write './@name' for the \
                                  '@' spelling, which otherwise names a file",
                    },
                    USER_FLAG,
                ],
            },
            Operation {
                action: Some("unbind_telegram"),
                purpose: "Remove an account's Telegram binding",
                flags: &[USER_FLAG],
            },
            Operation {
                action: Some("add_user"),
                purpose: "Create a guest account and, when a Telegram account is named, bind it",
                flags: &[
                    Flag {
                        arg: "name",
                        kind: FlagKind::Value,
                        purpose: "The new user's display name, which is also their personal \
                                  workspace folder",
                    },
                    Flag {
                        arg: "telegram",
                        kind: FlagKind::Value,
                        purpose: "Their Telegram username or their numeric id — omit it to create \
                                  an account with no binding yet; write './@name' for the '@' \
                                  spelling, which otherwise names a file",
                    },
                ],
            },
            Operation {
                action: Some("delete_user"),
                purpose: "Delete a guest account",
                flags: &[USER_FLAG],
            },
            Operation {
                action: Some("list_users"),
                purpose: "List the accounts and their Telegram bindings",
                flags: &[],
            },
            Operation {
                action: Some("setup_web_search"),
                purpose: "Choose the web-search provider and store its API key",
                flags: &[
                    Flag {
                        arg: "provider",
                        kind: FlagKind::Value,
                        purpose: "'deepseek' or 'exa'",
                    },
                    Flag {
                        arg: "key",
                        kind: FlagKind::Value,
                        purpose: "The API key for the chosen provider",
                    },
                ],
            },
            Operation {
                action: Some("grant_tool"),
                purpose: "Give a user a tool: `agents`, `image_gen`, `video_gen`, or a script in \
                          your `shared` folder",
                flags: &[USER_FLAG, GRANT_TOOL_FLAG],
            },
            Operation {
                action: Some("revoke_tool"),
                purpose: "Take a granted tool back from a user",
                flags: &[USER_FLAG, GRANT_TOOL_FLAG],
            },
            Operation {
                action: Some("list_grants"),
                purpose: "List the tools granted to a user, or to every user",
                flags: &[Flag {
                    arg: "user",
                    kind: FlagKind::Value,
                    purpose: "The user's name; omit it to list every user's grants",
                }],
            },
            Operation {
                action: Some("create_custom_role"),
                purpose: "Create a custom role from a prompt",
                flags: &[
                    Flag {
                        arg: "name",
                        kind: FlagKind::Value,
                        purpose: "The role's name — ASCII letters, digits, '_' and '-' only, and \
                                  not a built-in agent namespace",
                    },
                    Flag {
                        arg: "prompt",
                        kind: FlagKind::Value,
                        purpose: "The whole definition of the role: everything it is told besides \
                                  the folder it works in",
                    },
                    Flag {
                        arg: "tools",
                        kind: FlagKind::List,
                        purpose: "A tool name, optionally `name:kind1,kind2` for one with kinds, \
                                  or `custom:<script>` for one of your `shared` folder's scripts; \
                                  repeat once per tool (omit for none)",
                    },
                    Flag {
                        arg: "behavior",
                        kind: FlagKind::Value,
                        purpose: "'continuous' (one shared branch of the role) or 'one_off' (runs \
                                  once and reports back)",
                    },
                ],
            },
            Operation {
                action: Some("update_custom_role"),
                purpose: "Change a custom role's prompt, tools or behaviour",
                flags: &[
                    Flag {
                        arg: "name",
                        kind: FlagKind::Value,
                        purpose: "The custom role to change",
                    },
                    Flag {
                        arg: "prompt",
                        kind: FlagKind::Value,
                        purpose: "The role's new definition (omit to leave it as it is)",
                    },
                    Flag {
                        arg: "tools",
                        kind: FlagKind::List,
                        purpose: "The role's new tool subset — `name`, `name:kind1,kind2` or \
                                  `custom:<script>` entries; repeat once per tool (omit to leave \
                                  it as it is)",
                    },
                    Flag {
                        arg: "behavior",
                        kind: FlagKind::Value,
                        purpose: "The role's new behaviour: 'continuous' or 'one_off' (omit to \
                                  leave it as it is)",
                    },
                ],
            },
            Operation {
                action: Some("list_custom_roles"),
                purpose: "List the custom roles",
                flags: &[],
            },
            Operation {
                action: Some("delete_custom_role"),
                purpose: "Delete a custom role",
                flags: &[Flag {
                    arg: "name",
                    kind: FlagKind::Value,
                    purpose: "The custom role to delete",
                }],
            },
        ]),
    },
    Family {
        word: "workspace",
        tool: "workspace",
        reference: Some("workspace_reference.md"),
        purpose: "Work with the running product's workspaces — add, delete or re-analyse one, \
                  its commands, its profile, the active project and its maintenance — \
                  plus their tickets and board",
        surface: Surface::Operations(&[
            Operation {
                action: Some("reference"),
                purpose: "Print every action and field of this surface",
                flags: &[],
            },
            Operation {
                action: Some("list"),
                purpose: "List the managed workspaces",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "One managed workspace; omit it to list every one",
                }],
            },
            Operation {
                action: Some("show"),
                purpose: "Show one managed workspace: its path, status and commands",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace to show",
                }],
            },
            Operation {
                action: Some("add"),
                purpose: "Add a software project directory as a managed workspace",
                flags: &[
                    Flag {
                        arg: "name",
                        kind: FlagKind::Value,
                        purpose: "The new workspace's short unique name, used in ticket ids and \
                                  the GUI",
                    },
                    Flag {
                        arg: "path",
                        kind: FlagKind::Directory,
                        purpose: "Path to the project directory to add",
                    },
                ],
            },
            Operation {
                action: Some("delete"),
                purpose: "Stop managing a workspace — its folder, repository and tickets stay on \
                          disk",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace to delete",
                }],
            },
            // `pause` (and `resume`) act on ONE workspace or the whole fleet, told apart by
            // ABSENCE: with no `--workspace` the args carry no `workspace` key at all, and that
            // absence IS the fleet-wide form. Never invent one and never send a `null`.
            Operation {
                action: Some("pause"),
                purpose: "Freeze one managed workspace, or every one when none is named",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace to freeze; omit it to freeze EVERY \
                              managed workspace (the fleet-wide pause — every workspace is \
                              written, whatever its status)",
                }],
            },
            Operation {
                action: Some("resume"),
                purpose: "Resume one managed workspace, or every one when none is named",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace to resume; omit it to resume EVERY managed \
                              workspace (the fleet-wide resume — every workspace is written, \
                              whatever its status, and each one's kept messages are answered and \
                              its stopped rounds re-driven)",
                }],
            },
            Operation {
                action: Some("maintenance"),
                purpose: "Turn a workspace's background maintainer on or off",
                flags: &[
                    Flag {
                        arg: "workspace",
                        kind: FlagKind::Value,
                        purpose: "The managed workspace whose maintainer is set",
                    },
                    Flag {
                        arg: "maintenance",
                        kind: FlagKind::Present,
                        purpose: "Run the maintainer; write `--maintenance=false` to stop it",
                    },
                ],
            },
            Operation {
                action: Some("rediscover"),
                purpose: "Re-analyse a workspace's project layout — discovery starts again beside \
                          the pipeline, which keeps running",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace to re-analyse",
                }],
            },
            Operation {
                action: Some("rediscover_diagnostics"),
                purpose: "Re-detect a workspace's diagnostics commands from its project files, \
                          touching nothing else",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace whose commands are re-detected",
                }],
            },
            Operation {
                action: Some("set_diagnostics"),
                purpose: "Write a workspace's diagnostics commands by hand",
                flags: &[
                    Flag {
                        arg: "workspace",
                        kind: FlagKind::Value,
                        purpose: "The managed workspace whose commands are written",
                    },
                    Flag {
                        arg: "format",
                        kind: FlagKind::Value,
                        purpose: "The format command; omit it to keep the stored one, write \
                                  '--format=' to clear it",
                    },
                    Flag {
                        arg: "format_check",
                        kind: FlagKind::Value,
                        purpose: "The format-check command; omit it to keep the stored one, write \
                                  '--format-check=' to clear it",
                    },
                    Flag {
                        arg: "lint",
                        kind: FlagKind::Value,
                        purpose: "The lint command; omit it to keep the stored one, write \
                                  '--lint=' to clear it",
                    },
                    Flag {
                        arg: "lint_fix",
                        kind: FlagKind::Value,
                        purpose: "The lint-fix command; omit it to keep the stored one, write \
                                  '--lint-fix=' to clear it",
                    },
                    Flag {
                        arg: "type_check",
                        kind: FlagKind::Value,
                        purpose: "The type-check command; omit it to keep the stored one, write \
                                  '--type-check=' to clear it",
                    },
                    Flag {
                        arg: "build",
                        kind: FlagKind::Value,
                        purpose: "The build command; omit it to keep the stored one, write \
                                  '--build=' to clear it",
                    },
                    Flag {
                        arg: "unit_test",
                        kind: FlagKind::Value,
                        purpose: "The unit-test command; omit it to keep the stored one, write \
                                  '--unit-test=' to clear it",
                    },
                ],
            },
            Operation {
                action: Some("use"),
                purpose: "Make a workspace the active project",
                flags: &[Flag {
                    arg: "workspace",
                    kind: FlagKind::Value,
                    purpose: "The managed workspace to make active",
                }],
            },
            PROFILE_READ,
            PROFILE_CONFIRM,
            PROFILE_SET,
            PROFILE_RESET,
            Operation {
                action: Some("board"),
                purpose: "List the tickets of one workspace, or of every one, by phase",
                flags: &[
                    Flag {
                        arg: "workspace",
                        kind: FlagKind::Value,
                        purpose: "One managed workspace; omit it to cover every one",
                    },
                    Flag {
                        arg: "phase",
                        kind: FlagKind::Value,
                        purpose: "Narrow the listing to one ticket phase (e.g. 'queued', \
                                  'in_development', 'done'); omit it for every non-archived ticket",
                    },
                ],
            },
            Operation {
                action: Some("ticket"),
                purpose: "Show one ticket",
                flags: &[
                    Flag {
                        arg: "ticket_id",
                        kind: FlagKind::Value,
                        purpose: "The ticket's full id — '<workspace>-<number>', which already \
                                  carries its workspace (a bare number is refused)",
                    },
                    Flag {
                        arg: "full",
                        kind: FlagKind::Present,
                        purpose: "The ticket whole and unclipped — omitted, the tool's own \
                                  default is the clipped form",
                    },
                ],
            },
            Operation {
                action: Some("comment"),
                purpose: "Leave a clarification note on a ticket",
                flags: &[
                    Flag {
                        arg: "ticket_id",
                        kind: FlagKind::Value,
                        purpose: "The ticket's full id — '<workspace>-<number>'",
                    },
                    Flag {
                        arg: "content",
                        kind: FlagKind::Value,
                        purpose: "The clarification note to leave on the ticket",
                    },
                ],
            },
        ]),
    },
    Family {
        word: "agents",
        tool: "agents",
        reference: None,
        purpose: "Hand work to any agent — dispatch a message, put a note into a running one, \
                  start a research round, list the active ones, stop one, or read a dispatch's \
                  result. A dispatch finishes at once: its answer is injected into your \
                  assistant's conversation at its next round boundary if its turn is still \
                  running, or starts a new turn afterwards, and its acknowledgement prints the \
                  branch name and the job id 'mahbot agents result --job-id <id>' reads",
        surface: Surface::Operations(&[
            Operation {
                action: Some("dispatch"),
                purpose: "Hand one message to an agent and finish — the answer is injected into \
                          your assistant's conversation at its next round boundary if its turn is \
                          still running, or starts a new turn afterwards, and the acknowledgement \
                          prints the branch name and the job id 'mahbot agents result --job-id \
                          <id>' reads",
                flags: &[
                    AGENTS_MESSAGE_FLAG,
                    AGENTS_ADDRESSEE_FLAG,
                    AGENTS_PLACE_FLAG,
                    AGENTS_BRANCH_FLAG,
                    AGENTS_NAME_FLAG,
                    AGENTS_FOR_FLAG,
                    AGENTS_EXTRACT_FLAG,
                    AGENTS_DELIVER_FLAG,
                ],
            },
            Operation {
                action: Some("message"),
                purpose: "Put a note into an agent at its next round boundary, or as a new turn \
                          when idle; a branch that is not running starts with the note as its \
                          first step",
                flags: &[AGENTS_NOTE_FLAG, AGENTS_AGENT_FLAG, AGENTS_ROLE_NAME_FLAG],
            },
            Operation {
                action: Some("research"),
                purpose: "Run a research round over a question and report the findings",
                flags: &[
                    AGENTS_QUESTION_FLAG,
                    AGENTS_DEPTH_FLAG,
                    AGENTS_RESEARCH_PLACE_FLAG,
                ],
            },
            Operation {
                action: Some("list"),
                purpose: "List every active agent and dispatched job with its latest action",
                flags: &[],
            },
            Operation {
                action: Some("stop"),
                purpose: "Stop a branch, a research round or a dispatched job at its next round \
                          boundary; a job id also drops the report it has not delivered",
                flags: &[AGENTS_AGENT_FLAG, AGENTS_JOB_ID_FLAG],
            },
            Operation {
                action: Some("result"),
                purpose: "Read a branch's or a job's state and answer, without waiting",
                flags: &[AGENTS_AGENT_FLAG, AGENTS_JOB_ID_FLAG],
            },
        ]),
    },
    Family {
        word: "edit",
        tool: "edit",
        reference: None,
        purpose: "Write with the running product's edit tool — plain text, and documents: create, \
                  replace, fill a template, edit an Office file, and every PDF operation",
        surface: Surface::Operations(&[
            Operation {
                action: Some("create"),
                purpose: "Write a new file: a text file, or docx/pptx/pdf blocks or xlsx sheets — \
                          the path's own extension says which",
                flags: &[
                    EDIT_CREATE_PATH_FLAG,
                    DOCUMENT_CONTENT_FLAG,
                    DOCUMENT_SHEETS_FLAG,
                    DOCUMENT_SLIDE_SIZE_FLAG,
                    DOCUMENT_HEADER_FLAG,
                    DOCUMENT_FOOTER_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("replace"),
                purpose: "Edit a text file in place, replacing a string that matches exactly once \
                          unless --multiple is given",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    REPLACE_OLD_FLAG,
                    REPLACE_NEW_FLAG,
                    REPLACE_MULTIPLE_FLAG,
                ],
            },
            Operation {
                action: Some("fill_template"),
                purpose: "Fill a copy of your own .docx/.pptx/.xlsx sample's placeholders",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_VALUES_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("docx_edit"),
                purpose: "Edit a .docx/.docm",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    IMAGE_EDITS_FLAG,
                    REPLACE_OLD_FLAG,
                    REPLACE_NEW_FLAG,
                    REPLACE_MULTIPLE_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("xlsx_edit"),
                purpose: "Edit an .xlsx/.xlsm",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    IMAGE_EDITS_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pptx_edit"),
                purpose: "Edit a .pptx/.pptm",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    IMAGE_EDITS_FLAG,
                    REPLACE_OLD_FLAG,
                    REPLACE_NEW_FLAG,
                    REPLACE_MULTIPLE_FLAG,
                    DOCUMENT_SLIDE_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pdf_merge"),
                purpose: "Merge PDFs into one new file",
                flags: &[
                    DOCUMENT_PATHS_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pdf_split"),
                purpose: "Split a PDF, one produced file per page entry",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pdf_rotate"),
                purpose: "Add a rotation to a PDF's pages",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_DEGREES_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pdf_crop"),
                purpose: "Crop a PDF page's visible area",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_AREA_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pdf_resize"),
                purpose: "Resize a PDF page, scaling its content to fit",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_WIDTH_FLAG,
                    DOCUMENT_HEIGHT_FLAG,
                    DOCUMENT_PAGES_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
            Operation {
                action: Some("pdf_text"),
                purpose: "Draw text on a PDF's pages, as page content rather than an annotation",
                flags: &[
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
            },
            Operation {
                action: Some("pdf_image"),
                purpose: "Place a PNG or JPEG on a PDF's pages, as page content rather than an \
                          annotation",
                flags: &[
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
            },
            Operation {
                action: Some("pdf_form_fill"),
                purpose: "Fill a PDF's form fields into a copy",
                flags: &[
                    DOCUMENT_PATH_FLAG,
                    DOCUMENT_VALUES_FLAG,
                    DOCUMENT_FLATTEN_FLAG,
                    DOCUMENT_METADATA_FLAG,
                    DOCUMENT_FILE_NAME_FLAG,
                    OUTPUT_DIR_FLAG,
                ],
            },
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
        word: "image",
        tool: "image_gen",
        reference: None,
        purpose: "Produce a picture with the running product's own picture tool",
        surface: Surface::Operations(&[Operation {
            action: None,
            purpose: "Produce a picture from a description, or from reference pictures",
            flags: &[
                IMAGE_PROMPT_FLAG,
                IMAGE_IMAGES_FLAG,
                IMAGE_ASPECT_RATIO_FLAG,
                IMAGE_SIZE_FLAG,
                OUTPUT_DIR_FLAG,
            ],
        }]),
    },
    Family {
        word: "video",
        tool: "video_gen",
        reference: None,
        purpose: "Produce a clip from a description, or from a reference — a clip to edit, a \
                  picture to start from, or its first and last frames",
        surface: Surface::Operations(&[Operation {
            action: None,
            purpose: "Produce a new clip, or edit a clip the caller references",
            flags: &[
                VIDEO_PROMPT_FLAG,
                VIDEO_URL_FLAG,
                VIDEO_IMAGES_FLAG,
                VIDEO_DURATION_FLAG,
                VIDEO_RESOLUTION_FLAG,
                VIDEO_ASPECT_RATIO_FLAG,
                VIDEO_SIZE_FLAG,
                VIDEO_GENERATE_AUDIO_FLAG,
                VIDEO_SEED_FLAG,
                VIDEO_FIRST_FRAME_FLAG,
                VIDEO_LAST_FRAME_FLAG,
                OUTPUT_DIR_FLAG,
            ],
        }]),
    },
    Family {
        word: "photocraft",
        tool: "photocraft",
        reference: Some("reference/photocraft.md"),
        purpose: "Edit images deterministically with the running product's PhotoCraft engine — \
                  layered editing with styles, masks and groups, adjustments, filters, geometry, \
                  crop, perspective and content-aware work, type, paths, selections and timeline \
                  operations, wide format conversion, export options, folder batches and recorded \
                  actions",
        surface: Surface::Operations(&[
            Operation {
                action: Some("reference"),
                purpose: "Print every action and field of this surface",
                flags: &[],
            },
            Operation {
                action: Some("commands"),
                purpose: "List the engine's full command registry a chain can name, optionally \
                          narrowed by --filter",
                flags: &[PHOTOCRAFT_FILTER_FLAG],
            },
            Operation {
                action: Some("inspect"),
                purpose: "Report a document's size, colour mode, depth, layers and the format its \
                          name gives; --detail adds text runs, anti-aliasing and full layer effects",
                flags: &[PHOTOCRAFT_INPUT_FLAG, PHOTOCRAFT_DETAIL_FLAG],
            },
            Operation {
                action: Some("run"),
                purpose: "Run a chain of engine commands over one document — or over a new canvas \
                          named by --canvas — with export options and PDF import options, into a \
                          new file",
                flags: &[
                    PHOTOCRAFT_INPUT_FLAG,
                    PHOTOCRAFT_CANVAS_FLAG,
                    PHOTOCRAFT_OUTPUT_FLAG,
                    PHOTOCRAFT_CHAIN_FLAG,
                    OUTPUT_DIR_FLAG,
                    PHOTOCRAFT_FORMAT_FLAG,
                    PHOTOCRAFT_QUALITY_FLAG,
                    PHOTOCRAFT_METADATA_FLAG,
                    PHOTOCRAFT_TIFF_LAYERS_FLAG,
                    PHOTOCRAFT_TIFF_COMPRESSION_FLAG,
                    PHOTOCRAFT_TIFF_TRANSPARENCY_FLAG,
                    PHOTOCRAFT_TIFF_PYRAMID_FLAG,
                    PHOTOCRAFT_TGA_BITS_FLAG,
                    PHOTOCRAFT_DPX_BITS_FLAG,
                    PHOTOCRAFT_DDS_COMPRESSION_FLAG,
                    PHOTOCRAFT_DDS_MIPMAPS_FLAG,
                    PHOTOCRAFT_JPEG_FORMAT_FLAG,
                    PHOTOCRAFT_PCRAFT_FULL_COMPOSITE_FLAG,
                    PHOTOCRAFT_NO_MAXIMIZE_COMPATIBILITY_FLAG,
                    PHOTOCRAFT_GPU_FLAG,
                    PHOTOCRAFT_PDF_DPI_FLAG,
                    PHOTOCRAFT_PDF_PAGES_FLAG,
                ],
            },
            Operation {
                action: Some("batch"),
                purpose: "Apply a chain, format conversion or recorded actions file to every \
                          document in a folder, with export options, recursion, naming, \
                          stop-on-error and an error log, writing into --output",
                flags: &[
                    PHOTOCRAFT_INPUT_FLAG,
                    PHOTOCRAFT_OUTPUT_FLAG,
                    PHOTOCRAFT_CHAIN_FLAG,
                    PHOTOCRAFT_FORMAT_FLAG,
                    PHOTOCRAFT_QUALITY_FLAG,
                    PHOTOCRAFT_TIFF_LAYERS_FLAG,
                    PHOTOCRAFT_ACTIONS_FLAG,
                    PHOTOCRAFT_ACTION_NAME_FLAG,
                    PHOTOCRAFT_METADATA_FLAG,
                    PHOTOCRAFT_TIFF_COMPRESSION_FLAG,
                    PHOTOCRAFT_TIFF_TRANSPARENCY_FLAG,
                    PHOTOCRAFT_TIFF_PYRAMID_FLAG,
                    PHOTOCRAFT_TGA_BITS_FLAG,
                    PHOTOCRAFT_DPX_BITS_FLAG,
                    PHOTOCRAFT_DDS_COMPRESSION_FLAG,
                    PHOTOCRAFT_DDS_MIPMAPS_FLAG,
                    PHOTOCRAFT_JPEG_FORMAT_FLAG,
                    PHOTOCRAFT_PCRAFT_FULL_COMPOSITE_FLAG,
                    PHOTOCRAFT_NO_MAXIMIZE_COMPATIBILITY_FLAG,
                    PHOTOCRAFT_GPU_FLAG,
                    PHOTOCRAFT_RECURSIVE_FLAG,
                    PHOTOCRAFT_NAMING_FLAG,
                    PHOTOCRAFT_START_SERIAL_FLAG,
                    PHOTOCRAFT_STOP_ON_ERROR_FLAG,
                    PHOTOCRAFT_ERROR_LOG_FLAG,
                ],
            },
        ]),
    },
    Family {
        word: "mcp",
        tool: crate::tools::McpTool::NAME,
        reference: Some("mcp_reference.md"),
        purpose: "Add, connect and grant MCP servers — remote over HTTP or local through bun or \
                  uvx — inspect what they offer, and call one of their tools",
        surface: Surface::Operations(&[
            Operation {
                action: Some("call"),
                purpose: "Call one tool of a connection and print its answer as it is — a tool that \
                          answers with a failure is a refusal, and a non-text part says where it \
                          was put",
                flags: &[MCP_SERVER_FLAG, MCP_TOOL_FLAG, MCP_ARGUMENTS_FLAG],
            },
            Operation {
                action: Some("describe"),
                purpose: "Show one tool's description and the arguments it takes — their names, \
                          their types and which are required — starting the connection on first \
                          use; without `--tool` the whole catalogue is printed",
                flags: &[MCP_SERVER_FLAG, MCP_TOOL_FLAG],
            },
            Operation {
                action: Some("list"),
                purpose: "List every connection with its state and tool count",
                flags: &[],
            },
            Operation {
                action: Some("add"),
                purpose: "Add a connection: a URL, or a command run on this machine",
                flags: &[
                    MCP_SERVER_FLAG,
                    MCP_TARGET_FLAG,
                    MCP_ARG_FLAG,
                    MCP_ENV_FLAG,
                    MCP_TOKEN_FLAG,
                    MCP_CLIENT_ID_FLAG,
                    MCP_CLIENT_SECRET_FLAG,
                ],
            },
            Operation {
                action: Some("update"),
                purpose: "Change a connection's target, arguments, environment or credentials, \
                          keeping its per-tool switches and grants",
                flags: &[
                    MCP_SERVER_FLAG,
                    MCP_TARGET_FLAG,
                    MCP_ARG_FLAG,
                    MCP_ENV_FLAG,
                    MCP_TOKEN_FLAG,
                    MCP_CLIENT_ID_FLAG,
                    MCP_CLIENT_SECRET_FLAG,
                ],
            },
            Operation {
                action: Some("remove"),
                purpose: "Remove a connection, its credentials and every grant of it",
                flags: &[MCP_SERVER_FLAG],
            },
            Operation {
                action: Some("enable"),
                purpose: "Enable a disabled connection",
                flags: &[MCP_SERVER_FLAG],
            },
            Operation {
                action: Some("disable"),
                purpose: "Disable a connection without removing it",
                flags: &[MCP_SERVER_FLAG],
            },
            Operation {
                action: Some("tools"),
                purpose: "List a connection's tools — starting it on first use — or switch one off \
                          or on; omit `--tool` to list every tool",
                flags: &[MCP_SERVER_FLAG, MCP_TOOL_FLAG, MCP_ON_FLAG, MCP_OFF_FLAG],
            },
            Operation {
                action: Some("status"),
                purpose: "One connection in detail — state, address or command, protocol, tools, \
                          credentials and last error",
                flags: &[MCP_SERVER_FLAG],
            },
            Operation {
                action: Some("login"),
                purpose: "Start an OAuth sign-in; prints the address to open and returns at once. A \
                          connection that already works keeps working",
                flags: &[MCP_SERVER_FLAG],
            },
            Operation {
                action: Some("logout"),
                purpose: "Drop a remote connection's credentials and stop a running sign-in; the \
                          next call reconnects. A connection holding none is left alone",
                flags: &[MCP_SERVER_FLAG],
            },
            Operation {
                action: Some("search"),
                purpose: "Search the official MCP registry; a server that offers the current \
                          transport or a package also gets a ready-to-run `add` line",
                flags: &[MCP_QUERY_FLAG],
            },
            Operation {
                action: Some("grant"),
                purpose: "Grant a connection to another account's assistant or to a custom role",
                flags: &[MCP_SERVER_FLAG, MCP_USER_FLAG, MCP_ROLE_FLAG],
            },
            Operation {
                action: Some("revoke"),
                purpose: "Take a granted connection back",
                flags: &[MCP_SERVER_FLAG, MCP_USER_FLAG, MCP_ROLE_FLAG],
            },
            Operation {
                action: Some("reference"),
                purpose: "Print every action and field of this surface",
                flags: &[],
            },
        ]),
    },
];

const MCP_SERVER_FLAG: Flag = Flag {
    arg: "server",
    kind: FlagKind::Value,
    purpose: "The connection's name: 1–64 ASCII letters, digits, '-', '_' or '.', not starting \
              with '.'",
};

const MCP_TARGET_FLAG: Flag = Flag {
    arg: "target",
    kind: FlagKind::Text,
    purpose: "A remote server's http(s) URL, or a local command (an npm package runs through the \
              product's bun; Python servers use uvx)",
};

const MCP_ARG_FLAG: Flag = Flag {
    arg: "arg",
    kind: FlagKind::List,
    purpose: "One argument of a local command; repeat once per argument",
};

const MCP_ENV_FLAG: Flag = Flag {
    arg: "env",
    kind: FlagKind::List,
    purpose: "One environment entry of a local command as KEY=VALUE; repeat once per entry — the \
              value is a credential and is never printed",
};

const MCP_TOKEN_FLAG: Flag = Flag {
    arg: "token",
    kind: FlagKind::Value,
    purpose: "A static bearer token for a remote server; write `@file` to read it from a file",
};

const MCP_CLIENT_ID_FLAG: Flag = Flag {
    arg: "client_id",
    kind: FlagKind::Value,
    purpose: "A pre-registered OAuth client id",
};

const MCP_CLIENT_SECRET_FLAG: Flag = Flag {
    arg: "client_secret",
    kind: FlagKind::Value,
    purpose: "The pre-registered client's secret; write `@file` to read it from a file",
};

const MCP_TOOL_FLAG: Flag = Flag {
    arg: "tool",
    kind: FlagKind::Value,
    purpose: "The tool to call, describe or switch, as `mahbot mcp tools` lists it",
};

const MCP_ARGUMENTS_FLAG: Flag = Flag {
    arg: "arguments",
    kind: FlagKind::Structured(&[]),
    purpose: "The tool's arguments as one JSON object, or `@file` naming a file that holds it; \
              `{}` for a tool that takes none",
};

const MCP_ON_FLAG: Flag = Flag {
    arg: "on",
    kind: FlagKind::Present,
    purpose: "Switch the named tool on",
};

const MCP_OFF_FLAG: Flag = Flag {
    arg: "off",
    kind: FlagKind::Present,
    purpose: "Switch the named tool off",
};

const MCP_QUERY_FLAG: Flag = Flag {
    arg: "query",
    kind: FlagKind::Value,
    purpose: "The words to search the MCP registry for",
};

const MCP_USER_FLAG: Flag = Flag {
    arg: "user",
    kind: FlagKind::Value,
    purpose: "The account whose assistant receives the connection",
};

const MCP_ROLE_FLAG: Flag = Flag {
    arg: "role",
    kind: FlagKind::Value,
    purpose: "The custom role that receives the connection",
};

const READ_PATH_FLAG: Flag = Flag {
    arg: "path",
    kind: FlagKind::AddressOrPath,
    purpose: "The file, folder or http(s) address to read — resolved where this command runs, and \
              read with the owner's own authority",
};

const READ_OFFSET_FLAG: Flag = Flag {
    arg: "offset",
    kind: FlagKind::Number,
    purpose: "Where the reading starts, counted from 1 (a second from 0): the line (text, source, \
              markdown, an address's text), page (PDF), sheet (Excel), slide (PowerPoint) or \
              second (audio, video); 0 or left out is the beginning",
};

const READ_LIMIT_FLAG: Flag = Flag {
    arg: "limit",
    kind: FlagKind::Number,
    purpose: "How many of the same unit to read — lines, pages, sheets, slides or seconds; left \
              out reads to the end",
};

const READ_AS_FLAG: Flag = Flag {
    arg: "as",
    kind: FlagKind::Value,
    purpose: "What to return: `words`, `pictures` or `both`; left out is each kind's own answer. \
              A conversation takes at most 6 pictures from one read and says how many it left \
              out; the folder this command writes has no such limit",
};

const READ_PAGE_FLAG: Flag = Flag {
    arg: "page",
    kind: FlagKind::Number,
    purpose: "Draw this page of a document or a PDF and return it as a picture; a deck's slides \
              are its pages",
};

const READ_FORMAT_FLAG: Flag = Flag {
    arg: "format",
    kind: FlagKind::Value,
    purpose: "The format a produced picture is written in: `png`, `jpeg` or `webp`; left out is \
              png",
};

const READ_SIZE_FLAG: Flag = Flag {
    arg: "size",
    kind: FlagKind::Value,
    purpose: "Resize a produced picture to `<width>x<height>`",
};

const OUTPUT_DIR_FLAG: Flag = Flag {
    arg: "output_dir",
    kind: FlagKind::Destination,
    purpose: "The directory the operation writes into — the produced file(s), or the one folder \
              they are all in; it must already exist, and it is the directory this command is run \
              in when it is left out. An operation whose own flag names the output takes it from \
              there instead",
};

const DOCUMENT_SLIDE_FLAG: Flag = Flag {
    arg: "slide",
    kind: FlagKind::Number,
    purpose: "The slide a replacement outside the edits array is on, counted from 1",
};

const DOCUMENT_FILE_NAME_FLAG: Flag = Flag {
    arg: "file_name",
    kind: FlagKind::Value,
    purpose: "The base name of what is produced, without an extension where one is appended; a \
              free name is used, so nothing already there is overwritten",
};

const DOCUMENT_SLIDE_SIZE_FLAG: Flag = Flag {
    arg: "size",
    kind: FlagKind::Value,
    purpose: "A pptx slide size: widescreen, standard or portrait; unnamed is the tool's own default deck",
};

const DOCUMENT_CONTENT_FLAG: Flag = Flag {
    arg: "content",
    kind: FlagKind::Structured(&["image"]),
    purpose: "The blocks to lay down, as a JSON array — one object per block, with the \
              'text'/'table'/'image'/'...' kind it names beside its own fields — or, for a text \
              file, its whole content as one string",
};

const DOCUMENT_HEADER_FLAG: Flag = Flag {
    arg: "header",
    kind: FlagKind::Value,
    purpose: "A created .docx's running header, one paragraph per line; {page} is the page \
              number and {pages} the document's page count",
};

const DOCUMENT_FOOTER_FLAG: Flag = Flag {
    arg: "footer",
    kind: FlagKind::Value,
    purpose: "A created .docx's running footer, one paragraph per line; {page} is the page \
              number and {pages} the document's page count",
};

const DOCUMENT_SHEETS_FLAG: Flag = Flag {
    arg: "sheets",
    kind: FlagKind::Structured(&[]),
    purpose: "The worksheets to write, as a JSON array — one object per sheet with its 'name', \
              its 'rows' and its own fields",
};

const DOCUMENT_METADATA_FLAG: Flag = Flag {
    arg: "metadata",
    kind: FlagKind::Structured(&[]),
    purpose: "A PDF's own description, as a JSON object keyed {{pdf_metadata_fields}}; a named \
              field is set (a date is {{pdf_date_format}}), an empty string clears one, a field \
              you do not name is left as the file has it, and an existing modified date advances \
              to the write",
};

const DOCUMENT_PATH_FLAG: Flag = Flag {
    arg: "path",
    kind: FlagKind::Path,
    purpose: "The input file to work on",
};

/// `create`'s target: the tool produces the file, so this is what it writes rather than what it
/// reads — it need not exist yet, and `Path`'s readability check would refuse every new file.
const EDIT_CREATE_PATH_FLAG: Flag = Flag {
    arg: "path",
    kind: FlagKind::UncheckedPath,
    purpose: "The file to write — a text file, or the document to produce, named by its extension: \
              it need not exist yet, and nothing already there is overwritten",
};

const REPLACE_OLD_FLAG: Flag = Flag {
    arg: "old_string",
    kind: FlagKind::Value,
    purpose: "The text to find; it must match exactly once unless --multiple is given",
};

const REPLACE_NEW_FLAG: Flag = Flag {
    arg: "new_string",
    kind: FlagKind::Value,
    purpose: "The replacement text; empty deletes",
};

const REPLACE_MULTIPLE_FLAG: Flag = Flag {
    arg: "multiple",
    kind: FlagKind::Present,
    purpose: "Replace every occurrence; omitted, a text that does not match exactly once is \
              refused instead",
};

const DOCUMENT_PATHS_FLAG: Flag = Flag {
    arg: "paths",
    kind: FlagKind::PathList,
    purpose: "One input PDF, in the order it must be merged; repeat once per file, or name a \
              file holding them as a JSON array with '@<file>'",
};

const DOCUMENT_PAGES_FLAG: Flag = Flag {
    arg: "pages",
    kind: FlagKind::List,
    purpose: "One page entry: \"all\", a page, a range, or a comma list like \"1-3,5\" (\"all\" \
              stands alone); repeat once per entry, or name a file holding them as a JSON array \
              with '@<file>'; left out, every page",
};

/// The edit tool's `edits`: its `add_image` names a reference file, resolved where it runs.
const IMAGE_EDITS_FLAG: Flag = Flag {
    arg: "edits",
    kind: FlagKind::Structured(&["image"]),
    purpose: EDITS_PURPOSE,
};

const EDITS_PURPOSE: &str = "The edits to apply, as a JSON array — one object per edit, naming the \
                              operation it is ('format_text', 'set_cell', 'add_slide', …) beside \
                              its own fields";

const DOCUMENT_VALUES_FLAG: Flag = Flag {
    arg: "values",
    kind: FlagKind::Structured(&[]),
    purpose: "The values to write, as a JSON object keyed by placeholder name (or form field \
              name)",
};

const DOCUMENT_DEGREES_FLAG: Flag = Flag {
    arg: "degrees",
    kind: FlagKind::Number,
    purpose: "The rotation to add, in degrees (a multiple of the tool's own step)",
};

const DOCUMENT_AREA_FLAG: Flag = Flag {
    arg: "area",
    kind: FlagKind::Structured(&[]),
    purpose: "The area to keep, as a JSON object of x, y, width and height — fractions of the \
              page's visible area, from the displayed top-left",
};

const DOCUMENT_TEXT_FLAG: Flag = Flag {
    arg: "text",
    kind: FlagKind::Value,
    purpose: "The text to draw",
};

const DOCUMENT_IMAGE_FLAG: Flag = Flag {
    arg: "image",
    kind: FlagKind::Path,
    purpose: "The PNG or JPEG to place",
};

const DOCUMENT_X_FLAG: Flag = Flag {
    arg: "x",
    kind: FlagKind::Number,
    purpose: "Across the page, in points",
};

const DOCUMENT_Y_FLAG: Flag = Flag {
    arg: "y",
    kind: FlagKind::Number,
    purpose: "Down the page, in points",
};

const DOCUMENT_SIZE_FLAG: Flag = Flag {
    arg: "size",
    kind: FlagKind::Number,
    purpose: "The font size, in points",
};

const DOCUMENT_COLOR_FLAG: Flag = Flag {
    arg: "color",
    kind: FlagKind::Value,
    purpose: "The text colour, as hex digits",
};

const DOCUMENT_STAMP_FLAG: Flag = Flag {
    arg: "stamp",
    kind: FlagKind::Present,
    purpose: "Draw a box around the text",
};

const DOCUMENT_OPACITY_FLAG: Flag = Flag {
    arg: "opacity",
    kind: FlagKind::Number,
    purpose: "Opacity from just above zero to one; unnamed is fully opaque",
};

const DOCUMENT_ROTATE_FLAG: Flag = Flag {
    arg: "rotate",
    kind: FlagKind::Number,
    purpose: "The text's own rotation, in degrees",
};

const DOCUMENT_WIDTH_FLAG: Flag = Flag {
    arg: "width",
    kind: FlagKind::Number,
    purpose: "The width, in points: a picture's placed width, or the page width a resize makes",
};

const DOCUMENT_HEIGHT_FLAG: Flag = Flag {
    arg: "height",
    kind: FlagKind::Number,
    purpose: "The height, in points: a picture's placed height, or the page height a resize makes",
};

const DOCUMENT_FLATTEN_FLAG: Flag = Flag {
    arg: "flatten",
    kind: FlagKind::Present,
    purpose: "Bake the fields into the page content and remove them",
};

const IMAGE_PROMPT_FLAG: Flag = Flag {
    arg: "prompt",
    kind: FlagKind::Value,
    purpose: "The text description of the picture to produce (required)",
};

/// The one generation's reference pictures: given any, it is picture-to-picture.
const IMAGE_IMAGES_FLAG: Flag = Flag {
    arg: "images",
    kind: FlagKind::PathList,
    purpose: "One reference picture, by path; repeat once per picture, or name a file holding \
              them as a JSON array with '@<file>' — given any, the request is \
              picture-to-picture rather than text-to-picture",
};

const IMAGE_ASPECT_RATIO_FLAG: Flag = Flag {
    arg: "aspect_ratio",
    kind: FlagKind::Value,
    purpose: "The aspect ratio, like '16:9', '1:1' or '4:3'",
};

const IMAGE_SIZE_FLAG: Flag = Flag {
    arg: "size",
    kind: FlagKind::Value,
    purpose: "The picture's size — a tier like '1K'/'2K' or explicit pixels like '1024x1024'; \
              a model that cannot express the value is not sent the request",
};

const VIDEO_PROMPT_FLAG: Flag = Flag {
    arg: "prompt",
    kind: FlagKind::Value,
    purpose: "The text description of the clip to produce, or of the edit to apply (required)",
};

const VIDEO_IMAGES_FLAG: Flag = Flag {
    arg: "images",
    kind: FlagKind::PathList,
    purpose: "The path of ONE local picture to start a new clip from — or, with a clip to edit, \
              of a picture guiding the edit: repeat once per picture, up to nine, or name a file \
              holding them as a JSON array with '@<file>'. A new clip's start picture is a local \
              file only; an edit's guiding pictures may also be public https URLs",
};

const VIDEO_DURATION_FLAG: Flag = Flag {
    arg: "duration",
    kind: FlagKind::Number,
    purpose: "The clip's length in seconds — a new clip's, or an edit's; the values the \
              active video model takes are the ones it takes",
};

const VIDEO_RESOLUTION_FLAG: Flag = Flag {
    arg: "resolution",
    kind: FlagKind::Value,
    purpose: "A new clip's resolution, as the model states it — refused with a clip to edit or \
              frame anchors",
};

const VIDEO_ASPECT_RATIO_FLAG: Flag = Flag {
    arg: "aspect_ratio",
    kind: FlagKind::Value,
    purpose: "A new clip's aspect ratio, as the model states it — refused with a clip to edit \
              or frame anchors",
};

const VIDEO_SIZE_FLAG: Flag = Flag {
    arg: "size",
    kind: FlagKind::Value,
    purpose: "A new clip's exact size, as WxH (like '1280x720') — refused with a clip to edit \
              or frame anchors",
};

const VIDEO_GENERATE_AUDIO_FLAG: Flag = Flag {
    arg: "generate_audio",
    kind: FlagKind::Present,
    purpose: "Ask a new clip for an audio track, where the model offers one — omitted, the \
              model's own default applies and `=false` asks for a silent clip; refused with a \
              clip to edit or frame anchors",
};

const VIDEO_SEED_FLAG: Flag = Flag {
    arg: "seed",
    kind: FlagKind::Number,
    purpose: "A new clip's seed for a repeatable generation — refused with a clip to edit or \
              frame anchors",
};

const VIDEO_URL_FLAG: Flag = Flag {
    arg: "video_url",
    kind: FlagKind::Path,
    purpose: "The clip to edit: a local path or a public https URL — given it the call edits \
              that clip; omitted, a new clip is generated; mutually exclusive with the first \
              and last frames",
};

const VIDEO_FIRST_FRAME_FLAG: Flag = Flag {
    arg: "first_frame",
    kind: FlagKind::Path,
    purpose: "The picture to use as the exact first frame, by local path or public https URL — \
              the frame-anchor form, which excludes a clip and reference pictures",
};

const VIDEO_LAST_FRAME_FLAG: Flag = Flag {
    arg: "last_frame",
    kind: FlagKind::Path,
    purpose: "The picture to use as the exact last frame, by local path or public https URL — \
              the frame-anchor form, which excludes a clip and reference pictures",
};

const PHOTOCRAFT_INPUT_FLAG: Flag = Flag {
    arg: "input",
    kind: FlagKind::UncheckedPath,
    purpose: "The document to work on, or with a batch the folder to process",
};

const PHOTOCRAFT_OUTPUT_FLAG: Flag = Flag {
    arg: "output",
    kind: FlagKind::Output,
    purpose: "The file to write, which must not already exist, or with a batch the folder to \
              write into (new or empty); missing parent folders are created",
};

const PHOTOCRAFT_CHAIN_FLAG: Flag = Flag {
    arg: "chain",
    kind: FlagKind::Structured(&[]),
    purpose: "The commands to run, as a JSON array — one object per step with its 'command' id \
              ('filter.sharpen.smartSharpen', 'layer.newAdjustmentLayer.curves') and its \
              'params'; the 'commands' operation lists the registry, and '@<file>' reads the \
              array from a file",
};

const PHOTOCRAFT_CANVAS_FLAG: Flag = Flag {
    arg: "canvas",
    kind: FlagKind::Structured(&[]),
    purpose: "Start from a new document with these JSON parameters instead of opening --input, like \
              '{\"width\": 800, \"height\": 600}'; a fresh output for one is PNG",
};

const PHOTOCRAFT_FILTER_FLAG: Flag = Flag {
    arg: "filter",
    kind: FlagKind::Value,
    purpose: "Text to narrow the command registry by; a narrowed answer adds each match's parameter \
              documentation",
};

const PHOTOCRAFT_FORMAT_FLAG: Flag = Flag {
    arg: "format",
    kind: FlagKind::Value,
    purpose: "The output format extension: names a fresh output's extension, and with --output \
              must match its extension; with a batch and no --chain or --actions it is what a \
              conversion writes",
};

const PHOTOCRAFT_QUALITY_FLAG: Flag = Flag {
    arg: "quality",
    kind: FlagKind::Number,
    purpose: "JPEG or WebP encoder quality, 1 to 100",
};

const PHOTOCRAFT_TIFF_LAYERS_FLAG: Flag = Flag {
    arg: "tiff_layers",
    kind: FlagKind::Present,
    purpose: "Keep layers in TIFF output — a `format` of tif or tiff keeps them anyway",
};

const PHOTOCRAFT_DETAIL_FLAG: Flag = Flag {
    arg: "detail",
    kind: FlagKind::Present,
    purpose: "Also list every text run and paragraph run, anti-aliasing and full layer-effect \
              settings",
};

const PHOTOCRAFT_METADATA_FLAG: Flag = Flag {
    arg: "metadata",
    kind: FlagKind::Value,
    purpose: "Flat export metadata: all keeps XMP, text and EXIF; none omits XMP and text; scrub \
              also omits EXIF",
};

const PHOTOCRAFT_TIFF_COMPRESSION_FLAG: Flag = Flag {
    arg: "tiff_compression",
    kind: FlagKind::Value,
    purpose: "TIFF compression: none, lzw or zip",
};

const PHOTOCRAFT_TIFF_TRANSPARENCY_FLAG: Flag = Flag {
    arg: "tiff_transparency",
    kind: FlagKind::Value,
    purpose: "TIFF Save Transparency: on keeps transparency, off composites over white",
};

const PHOTOCRAFT_TIFF_PYRAMID_FLAG: Flag = Flag {
    arg: "tiff_pyramid",
    kind: FlagKind::Present,
    purpose: "Also write a TIFF image pyramid",
};

const PHOTOCRAFT_TGA_BITS_FLAG: Flag = Flag {
    arg: "tga_bits",
    kind: FlagKind::Number,
    purpose: "TGA bits per pixel: 24 or 32",
};

const PHOTOCRAFT_DPX_BITS_FLAG: Flag = Flag {
    arg: "dpx_bits",
    kind: FlagKind::Number,
    purpose: "DPX bits per sample: 8, 10, 12 or 16",
};

const PHOTOCRAFT_DDS_COMPRESSION_FLAG: Flag = Flag {
    arg: "dds_compression",
    kind: FlagKind::Value,
    purpose: "DDS texture compression: none, bc1, bc2 or bc3",
};

const PHOTOCRAFT_DDS_MIPMAPS_FLAG: Flag = Flag {
    arg: "dds_mipmaps",
    kind: FlagKind::Present,
    purpose: "Also write a DDS texture's full mip chain",
};

const PHOTOCRAFT_JPEG_FORMAT_FLAG: Flag = Flag {
    arg: "jpeg_format",
    kind: FlagKind::Value,
    purpose: "A JPEG's scans: baseline, optimized or progressive",
};

const PHOTOCRAFT_PCRAFT_FULL_COMPOSITE_FLAG: Flag = Flag {
    arg: "pcraft_full_composite",
    kind: FlagKind::Present,
    purpose: "Request the flattened canvas-size composite in .pcraft output",
};

const PHOTOCRAFT_NO_MAXIMIZE_COMPATIBILITY_FLAG: Flag = Flag {
    arg: "no_maximize_compatibility",
    kind: FlagKind::Present,
    purpose: "Write a layered PSD/PSB without the merged image (Maximize Compatibility off)",
};

const PHOTOCRAFT_GPU_FLAG: Flag = Flag {
    arg: "gpu",
    kind: FlagKind::Present,
    purpose: "Prefer GPU rendering, falling back to CPU; --gpu=false forces CPU",
};

const PHOTOCRAFT_PDF_DPI_FLAG: Flag = Flag {
    arg: "pdf_dpi",
    kind: FlagKind::Number,
    purpose: "PDF import resolution in DPI (default 300)",
};

const PHOTOCRAFT_PDF_PAGES_FLAG: Flag = Flag {
    arg: "pdf_pages",
    kind: FlagKind::Value,
    purpose: "PDF pages to import, 1-based: '3' or '2-7' (default all)",
};

const PHOTOCRAFT_ACTIONS_FLAG: Flag = Flag {
    arg: "actions",
    kind: FlagKind::Path,
    purpose: "An existing actions file to play: a .atn, actions.json or droplet",
};

const PHOTOCRAFT_ACTION_NAME_FLAG: Flag = Flag {
    arg: "action_name",
    kind: FlagKind::Value,
    purpose: "With --actions: which named action of the set to play",
};

const PHOTOCRAFT_RECURSIVE_FLAG: Flag = Flag {
    arg: "recursive",
    kind: FlagKind::Present,
    purpose: "Include images in subfolders; every result goes straight into --output, so a later \
              file of the same name replaces an earlier one",
};

const PHOTOCRAFT_NAMING_FLAG: Flag = Flag {
    arg: "naming",
    kind: FlagKind::Value,
    purpose: "Name each result with tokens such as {name}, {serial}, {date} and {ext}",
};

const PHOTOCRAFT_START_SERIAL_FLAG: Flag = Flag {
    arg: "start_serial",
    kind: FlagKind::Number,
    purpose: "First serial number used by --naming (1-4294967295)",
};

const PHOTOCRAFT_STOP_ON_ERROR_FLAG: Flag = Flag {
    arg: "stop_on_error",
    kind: FlagKind::Present,
    purpose: "Stop after the first failed input",
};

const PHOTOCRAFT_ERROR_LOG_FLAG: Flag = Flag {
    arg: "error_log",
    kind: FlagKind::UncheckedPath,
    purpose: "Write failed inputs and reasons to this text file; missing parent folders are created",
};

/// The `user` argument of the account actions, shared by the five that take it so they cannot
/// describe it differently.
const USER_FLAG: Flag = Flag {
    arg: "user",
    kind: FlagKind::Value,
    purpose: "The user's name",
};

const GRANT_TOOL_FLAG: Flag = Flag {
    arg: "tool",
    kind: FlagKind::Value,
    purpose: "The tool's name — `agents`, `image_gen`, `video_gen`, or a script in the 'shared' \
              folder of your personal workspace",
};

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
    Audio,
    Chrome,
    Ask,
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
        Some("audio") => EntryPoint::Audio,
        Some("chrome") => EntryPoint::Chrome,
        Some(crate::ask::OPERATION) => EntryPoint::Ask,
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
    /// The tool's args object: the `action` where the tool takes one, plus exactly the flags given.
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
/// `action` is the tool's own action, and `None` where the tool takes none.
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
            | FlagKind::Output
            | FlagKind::Number
            | FlagKind::List
            | FlagKind::PathList
            | FlagKind::Structured(_)
            | FlagKind::Destination => {
                let value = match inline {
                    Some(value) => value.to_string(),
                    None => rest
                        .next()
                        .cloned()
                        .ok_or_else(|| grammar::flag_value_missing(name))?,
                };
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
        FlagKind::UncheckedPath | FlagKind::Output => {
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
/// is misuse.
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
/// there and be a directory — a typo is misuse.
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

/// How a value may be given from a file — shared by every help, because the form belongs to this
/// command line rather than to any family's flags.
const VALUE_FILE_HELP: &str = "\nValues:\n  A text value, a list or a structure may also be given \
     from a FILE by writing `@<file>`: a text value is the file's whole text (without one trailing \
     line break), while a list and a structure must hold JSON there. Write `./@…` for a value that \
     itself begins with `@` — the `./` is dropped and no file is read. A flag whose value names a \
     file or a directory itself — any path flag, `--path` and `--output-dir` among them — takes no \
     file form.\n";

fn producing_help() -> String {
    let mut out = String::from("\nWhere produced files go:\n");
    out.push_str(&flag_rows(std::iter::once(&OUTPUT_DIR_FLAG)));
    out.push_str(
        "\nThe names are this command's own: a free one is chosen so nothing already there is \
         overwritten, and an operation producing several files puts all of them there — unless a \
         flag of the operation names the output itself, whose own description states the rule. The \
         destination is refused when it is the product's own data directory or one of its temporary \
         areas, because the product's own cleanup would take a file left there.\n\nPaths:\n  Every \
         path this command takes as a flag — the destination, a reference file, and every path a \
         value carries, a structured value's own included — is resolved where this command runs: a \
         relative one in the directory it was run in, and `~` against your home directory. A path \
         that names a reference file must be there and readable.\n",
    );
    out
}

fn family_help(family: &Family) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "mahbot {} — {}", family.word, family.purpose);
    match family.surface {
        Surface::Operations(operations) => {
            // Named from the operation list alone: the help must not load either text to say which
            // operations skip the instance.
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
            let width = operations
                .iter()
                .map(|operation| operation_word(family, operation).len())
                .max()
                .unwrap_or_default();
            for operation in operations {
                let _ = writeln!(
                    out,
                    "  {:<width$}  {}",
                    operation_word(family, operation),
                    operation.purpose
                );
            }
            if produces_files(family) {
                out.push_str(&producing_help());
            }
            out.push_str(if produces_files(family) {
                "\nFlags:\n  The destination above is the fallback for an operation that does not \
                 name its own output; every other flag belongs to the operation whose argument it \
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
            out.push_str("\n  -h, --help  Print this help and exit\n");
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
        || matches!(
            family.surface,
            Surface::Operations(operations)
                if operations
                    .iter()
                    .any(|operation| operation.action == Some(REFERENCE))
        )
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

fn flag_rows<'a>(flags: impl IntoIterator<Item = &'a Flag>) -> String {
    let rows: Vec<(String, String)> = flags
        .into_iter()
        .map(|flag| {
            let mut spelling = format!("--{}", flag_spelling(flag.arg));
            match flag.kind {
                FlagKind::Value => spelling.push_str(" <value>"),
                FlagKind::Text => spelling.push_str(" <text>"),
                FlagKind::Path
                | FlagKind::UncheckedPath
                | FlagKind::AddressOrPath
                | FlagKind::Directory
                | FlagKind::Output => {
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
        })
        .collect();
    let width = rows
        .iter()
        .map(|(spelling, _)| spelling.len())
        .max()
        .unwrap_or_default();
    let mut out = String::new();
    for (spelling, description) in rows {
        let _ = writeln!(out, "  {spelling:<width$}  {description}");
    }
    out
}

fn flag_table(flags: &[Flag]) -> String {
    let flags: Vec<&Flag> = flags
        .iter()
        .filter(|flag| !matches!(flag.kind, FlagKind::Destination))
        .collect();
    if flags.is_empty() {
        return "  none\n".to_string();
    }
    flag_rows(flags)
}

/// `mahbot <word> <operation> -h`: what one operation does and the flags it takes — plus the
/// contract it really has.
fn operation_help(family: &Family, operation: &Operation) -> String {
    let word = operation_word(family, operation);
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

/// The action whose answer is static text this command prints itself: the one embedded reference
/// asset ([`crate::settings::config_reference`]).
const REFERENCE: &str = "reference";

const ABOUT: &str = "about";

#[derive(Clone, Copy)]
enum StaticText {
    Reference,
    About,
    Family(&'static str),
}

impl StaticText {
    const fn action(self) -> &'static str {
        match self {
            Self::Reference | Self::Family(_) => REFERENCE,
            Self::About => ABOUT,
        }
    }

    /// The text itself. Both are static, so printing them here is what makes the terminal's bytes
    /// and the tool's the same, and lets them answer with the product stopped.
    fn text(self) -> String {
        match self {
            Self::Reference => crate::settings::config_reference().to_string(),
            Self::About => crate::settings::about().to_string(),
            Self::Family(asset) => crate::prompt::load_prompt(asset),
        }
    }
}

/// The static text `operation` answers with — `None` for every operation carried to the running
/// product.
fn static_text(family: &Family, operation: &Operation) -> Option<StaticText> {
    match operation.action? {
        REFERENCE => Some(
            family
                .reference
                .map_or(StaticText::Reference, StaticText::Family),
        ),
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
    let (mut parsed, flags) = match family.surface {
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
                .find(|operation| operation_word(family, operation) == named)
            else {
                return misuse(family.word, &format!("unknown operation '{named}'"));
            };
            match parse_flags(operation.action, named, operation.flags, &args[1..]) {
                Ok(Tail::Call(parsed)) => {
                    // Static text — the reference or the README — is answered HERE, the way `-h`
                    // is: no storage root, no lock and no call, and both routes print the same
                    // bytes.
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

    // The picture tool's flags are one generation's settings, and this asks for one picture: it
    // builds that generation itself.
    if tool == "image_gen" {
        fold_one_generation(&mut parsed.args);
    }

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

    let call = CallRequest {
        tool: tool.to_string(),
        args: parsed.args,
        output_dir,
    };
    let decision = verdict(
        family.word,
        crate::db::ipc::ipc_call_with_wait(&root, &call).await,
    );
    if let Some(answer) = decision.answer {
        crate::util::print_stdout(&answer);
    }
    if let Some(diagnostic) = decision.diagnostic {
        crate::util::print_stderr(&diagnostic);
    }
    decision.code.code()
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

fn misuse(word: &str, reason: &str) -> i32 {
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
    if let Some(answer) = decision.answer {
        crate::util::print_stdout(&answer);
    }
    if let Some(diagnostic) = decision.diagnostic {
        crate::util::print_stderr(&diagnostic);
    }
    decision.code.code()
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
        let value = match inline {
            Some(value) => value.to_string(),
            None => rest
                .next()
                .cloned()
                .ok_or_else(|| grammar::flag_value_missing(name))?,
        };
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
         One model request, with no session, no agent, no tools and no saved transcript. The \
         answer is printed on standard output. The turns are sent in the order given, and that \
         order IS the conversation.\n",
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

/// The directory this call's produced files go into, or `None` when it needs none. The destination
/// is the FALLBACK: resolved only when the call left the operation's own [`FlagKind::Output`] out.
fn destination(flags: &[Flag], parsed: &Parsed) -> Result<Option<String>, String> {
    let names_its_own = flags
        .iter()
        .any(|flag| matches!(flag.kind, FlagKind::Output) && parsed.args.get(flag.arg).is_some());
    let writes_into_it = flags
        .iter()
        .any(|flag| matches!(flag.kind, FlagKind::Destination));
    if !writes_into_it || names_its_own {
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
        CallAttempt::NotServed(reason) => Verdict {
            answer: None,
            diagnostic: Some(format!("mahbot {word}: {reason}")),
            code: Exit::Environment,
        },
        // Nothing readable came back after the frame went out: the operation may have been carried
        // out, so this is a failed operation, never the environment's — stated ONCE.
        CallAttempt::Severed(e) => Verdict {
            answer: None,
            diagnostic: Some(format!(
                "mahbot {word}: the outcome of the operation could not be confirmed, so it may \
                 have been carried out, and it was deliberately NOT sent again ({e:#})"
            )),
            code: Exit::Failed,
        },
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
            entry_point(Some("audio")),
            Some(EntryPoint::Audio)
        ));
        assert!(matches!(
            entry_point(Some("chrome")),
            Some(EntryPoint::Chrome)
        ));
        assert!(matches!(entry_point(Some("ask")), Some(EntryPoint::Ask)));
        for word in [
            "paused",
            "audio",
            "chrome",
            "ask",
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
        let Some(action) = operation.action else {
            return top;
        };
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

    fn operation(family_word: &str, operation_word: &str) -> &'static Operation {
        let family = family_of(family_word);
        match family.surface {
            Surface::Operations(operations) => operations
                .iter()
                .find(|entry| super::operation_word(family, entry) == operation_word)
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
        let operation = operation(family_word, operation_word);
        parse_flags(
            operation.action,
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
            let ours: Vec<Option<&str>> = operations
                .iter()
                .map(|operation| operation.action)
                .collect();
            assert!(
                !ours.is_empty(),
                "'{tool}' is fronted by 'mahbot {}' but no operation runs it",
                family.word
            );
            let schema = tool_schema(tool);
            let taken: Vec<&str> = ours.iter().flatten().copied().collect();
            if model_dispatcher(family, &schema) {
                // The model sees the dispatcher and the command line its management set, two
                // surfaces with nothing in common.
                continue;
            }
            if taken.is_empty() {
                assert!(
                    schema["properties"].get("action").is_none(),
                    "'{tool}' takes an `action`, so its operations must name one"
                );
                continue;
            }
            assert_eq!(
                taken.len(),
                ours.len(),
                "one of '{tool}'s command lines names an action where another does not"
            );
            let theirs: Vec<&str> = tool_actions(&schema);
            assert!(
                duplicates(taken.iter().copied()).is_empty(),
                "the '{}' command line repeats an action of '{tool}'",
                family.word
            );
            assert!(
                duplicates(theirs.iter().copied()).is_empty(),
                "'{tool}' repeats an action"
            );
            let mut theirs: Vec<String> = theirs.into_iter().map(str::to_string).collect();
            let mut ours: Vec<String> = taken.into_iter().map(str::to_string).collect();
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
        tool: &'static str,
        arguments: serde_json::Map<String, serde_json::Value>,
        flags: &'static [Flag],
    }

    impl CommandLine {
        /// The argument holding the picture command's one generation, if this is it.
        fn generation(&self) -> Option<&'static str> {
            (self.tool == "image_gen").then_some(super::GENERATIONS_ARG)
        }
    }

    fn command_lines(family: &'static Family) -> Vec<CommandLine> {
        match family.surface {
            Surface::Operations(operations) => operations
                .iter()
                .filter(|operation| static_text(family, operation).is_none())
                .map(|operation| CommandLine {
                    called: format!("{} {}", family.word, operation_word(family, operation)),
                    tool: family.tool,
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
                    tool,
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
                // Its generation argument is this frontend's OWN shape, never a flag.
                let line_reachable: Vec<&str> = line
                    .flags
                    .iter()
                    .filter(|flag| !matches!(flag.kind, FlagKind::Destination))
                    .map(|flag| flag.arg)
                    .chain(line.generation())
                    .collect();
                let line_declared: Vec<&str> = line
                    .arguments
                    .keys()
                    .map(String::as_str)
                    .filter(|key| *key != "action")
                    .chain(line.generation())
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
                            operation_word(family, operation)
                        );
                    }
                }
            }
        }
    }

    /// Each family's `reference` operation prints its own surface and nothing else: the settings
    /// text for `config`, the workspaces text for `workspace`, the photocraft reference for
    /// `photocraft` — the same bytes each tool's `reference` action answers with, since both are
    /// the one embedded asset.
    #[tokio::test]
    async fn each_reference_operation_prints_its_own_surface() {
        let reference = |word: &str| -> String {
            let family = family_of(word);
            static_text(family, operation(word, REFERENCE))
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
        let ws = crate::workspace::test_ws("photocraft-reference");
        let tools = admin_toolset();
        let tool = crate::tools::find_tool(&tools, "photocraft")
            .expect("the admin Assistant must hold 'photocraft'");
        let answered = crate::Tool::execute(tool, &ws, serde_json::json!({"action": "reference"}))
            .await
            .expect("the photocraft reference action answers");
        assert_eq!(
            reference("photocraft"),
            answered,
            "'mahbot photocraft reference' must print what the tool's reference action answers"
        );
        assert_eq!(
            reference("photocraft"),
            crate::prompt::load_prompt("reference/photocraft.md"),
            "'mahbot photocraft reference' must print the photocraft reference"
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
                family: "config",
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

    /// A path that need not exist yet — the photocraft family's `run` output and `batch` folders —
    /// resolves where the command runs, and demands nothing of the filesystem.
    #[test]
    fn a_destination_path_need_not_exist_and_resolves_where_the_command_runs() {
        let here = std::env::current_dir().expect("a working directory");
        let relative = |name: &str| here.join(name).to_string_lossy().into_owned();

        let p = parsed(
            "photocraft",
            "run",
            &["--input", "Cargo.toml", "--output", "out.png"],
        );
        assert_eq!(p.args["output"], relative("out.png"));
        let p = parsed(
            "photocraft",
            "batch",
            &["--input", "photos", "--output", "out", "--format", "png"],
        );
        assert_eq!(p.args["input"], relative("photos"));
        assert_eq!(p.args["output"], relative("out"));
        // `edit create` writes its target, so a path that is not there yet is a call, not misuse.
        let p = parsed("edit", "create", &["--path", "fresh.docx"]);
        assert_eq!(p.args["path"], relative("fresh.docx"));
        let p = parsed(
            "photocraft",
            "inspect",
            &["--input", "https://example.com/a.png"],
        );
        assert_eq!(p.args["input"], "https://example.com/a.png");
        let absolute = relative("plate.psd");
        let p = parsed("photocraft", "inspect", &["--input", &absolute]);
        assert_eq!(p.args["input"], absolute);
        if let Ok(home) = std::env::var("HOME") {
            let p = parsed("photocraft", "run", &["--output", "~/out.png"]);
            assert_eq!(
                p.args["output"],
                std::path::Path::new(&home)
                    .join("out.png")
                    .to_string_lossy()
                    .into_owned()
            );
        }
    }

    /// A file the caller names must be a REGULAR file it can read: a pipe would hold the command
    /// forever, an endless device would exhaust memory. All of it is judged before anything is
    /// sent, naming the FLAG.
    #[test]
    #[expect(clippy::too_many_lines)] // one section per way a named file can be unusable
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

        let p = parsed(
            "video",
            "gen",
            &[
                "--prompt",
                "restyle",
                "--video-url",
                "https://example.test/x.mp4",
            ],
        );
        assert_eq!(p.args["video_url"], "https://example.test/x.mp4");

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
            "image",
            "gen",
            &["--prompt", &format!("@{}", values.display())],
        )
        .err()
        .expect("a directory is misuse");
        assert!(reason.contains("--prompt"), "{reason}");
        assert!(reason.contains("regular file"), "{reason}");

        let huge = values.join("huge.txt");
        std::fs::File::create(&huge)
            .and_then(|file| file.set_len(MAX_VALUE_FILE_BYTES + 1))
            .expect("a sparse file past the bound");
        let reason = parse(
            "image",
            "gen",
            &["--prompt", &format!("@{}", huge.display())],
        )
        .err()
        .expect("a value file past the bound is misuse");
        assert!(reason.contains("over 8 MB"), "{reason}");

        #[cfg(unix)]
        {
            // A pipe would block the read until something writes it.
            let fifo = dir.join("clip.mp4");
            let _ = std::fs::remove_file(&fifo);
            let path = std::ffi::CString::new(fifo.to_string_lossy().as_bytes())
                .expect("a path without a NUL");
            // SAFETY: `mkfifo` takes a NUL-terminated path and a mode.
            if unsafe { libc::mkfifo(path.as_ptr(), 0o600) } == 0 {
                let reason = parse("video", "gen", &["--video-url", &fifo.to_string_lossy()])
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
                        "image",
                        "gen",
                        &["--prompt", &format!("@{}", value_fifo.display())],
                    )
                    .err()
                    .expect("a pipe is misuse");
                    assert!(reason.contains("regular file"), "{reason}");
                }
            }
            // An endless device would read until memory runs out.
            let reason = parse("image", "gen", &["--prompt", "@/dev/zero"])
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
            &["image", "gen", "--nope"],
            &["video", "gen", "--prompt"],
            &[
                "image",
                "gen",
                "--prompt",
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
}
