//! SendTool — hand one message to exactly one addressee.
//!
//! The addressees are the worker, a worker branch, a managed workspace's Manager, a custom role,
//! and — for the owner's Assistant alone — a guest account's own assistant, a one-way handover
//! nothing answers. Every holder declares the `addressee` choice and every call states it; a value
//! outside the holder's set is refused.
//!
//! The command line (`mahbot send`) has no agent session behind it: there the owner's own assistant
//! is an address too (what an unnamed address means), and every handover is durable before that
//! caller is answered. The Engineer's instance addresses a worker only and runs it synchronously;
//! the others dispatch asynchronously, and only the owner's Assistant and its command-line twin may
//! chain with `for` or ask for JSON with `extract`.
//!
//! A call that would start a worker or a custom role first refuses a folder another agent that
//! edits the tree already holds; a reading run holds nothing, so a ticket being analysed or
//! verified never refuses one, and the refusal names which agent holds it (see
//! [`crate::launch::FolderHeld`]).

use crate::prompt::load_prompt;
use crate::tools::Tool;
use crate::{Role, Workspace};
use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// How a worker run is handed over: [`Sync`](DispatchMode::Sync) blocks the caller until the
/// sub-agent completes; [`Async`](DispatchMode::Async) acknowledges and delivers the result later.
/// Only `send`'s worker round has both forms — `analyze` is always asynchronous.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum DispatchMode {
    Sync,
    Async,
}

impl DispatchMode {
    const fn is_async(self) -> bool {
        matches!(self, Self::Async)
    }
}

/// One of `send`'s optional arguments — the shared `message` is not one.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum Argument {
    /// The folder the addressee works in (which project a `manager` call messages).
    Place,
    /// The branch a worker branch or a custom role continues.
    Branch,
    /// The custom role a `role` call starts, or the account a `guest` call hands to.
    Name,
}

impl Argument {
    /// Every optional argument, in the order their descriptions are declared.
    pub(crate) const ALL: [Self; 3] = [Self::Place, Self::Branch, Self::Name];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Place => "place",
            Self::Branch => "branch",
            Self::Name => "name",
        }
    }
}

/// `send`'s chain argument — where this step's answer goes next.
pub(crate) const FOR_ARG: &str = "for";

/// `send`'s delivery switch, the COMMAND LINE's own.
pub(crate) const DELIVER_ARG: &str = "deliver";

/// What one addressee takes besides `message`: the argument, its note.
struct Requirement {
    arg: Argument,
    note: &'static str,
    required: bool,
}

/// Exactly one addressee of a call. [`Self::OFFERED`] is the dispatch tool's own set,
/// [`Self::COMMAND_LINE`] what the command line may name, and [`Self::STRS`] the narrower set a
/// custom role's grant may name.
///
/// The wire spelling is [`Self::as_str`]/[`Self::parse`] alone: serde goes through them, so a
/// stored chain or launch can never spell an address differently from a call.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Addressee {
    /// The owner's own assistant — the command line's default address, never an agent's.
    Assistant,
    /// A single worker run: make one scoped change, report back.
    Worker,
    /// A continuable worker conversation: continue (or create) a named branch.
    WorkerBranch,
    Manager,
    Role,
    /// A guest account's own assistant, named by that account.
    Guest,
}

/// What the command line shows for its `--addressee` flag; it lives beside the vocabulary it
/// describes so the two cannot drift.
pub(crate) const ADDRESSEE_FLAG_HELP: &str = "Who receives it: 'assistant' (your own \
     assistant — the same as naming none), 'worker' (one scoped worker run in the folder \
     `--place` names), 'worker_branch' (a continuable worker conversation, needs \
     `--branch`), 'manager' (the Manager of the project `--place` names — what a script \
     aiming at a project should use), 'role' (a custom role, needs `--name`), or 'guest' \
     (another account's own assistant, one-way — nothing comes back, needs `--name` with \
     that account's name). A step that names no `--place` works in the folder the nearest \
     earlier step named; with none named anywhere before it, it keeps its default — your \
     own workspace. An address takes only its own flags: a flag the address does not take \
     is refused rather than ignored — `--branch` with 'worker', or `--place` with \
     'assistant', fails the call";

impl Addressee {
    pub const ARG: &'static str = "addressee";

    /// Every addressee an agent's holder can have, narrowest first.
    pub const OFFERED: [Self; 5] = [
        Self::Worker,
        Self::WorkerBranch,
        Self::Manager,
        Self::Role,
        Self::Guest,
    ];

    /// Every addressee the COMMAND LINE may name.
    pub const COMMAND_LINE: [Self; 6] = [
        Self::Assistant,
        Self::Worker,
        Self::WorkerBranch,
        Self::Manager,
        Self::Role,
        Self::Guest,
    ];

    /// The grantable addressees in interface order: never `assistant` nor `guest`.
    pub const STRS: &'static [&'static str] = &[
        Self::Worker.as_str(),
        Self::WorkerBranch.as_str(),
        Self::Manager.as_str(),
        Self::Role.as_str(),
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assistant => "assistant",
            Self::Worker => "worker",
            Self::WorkerBranch => "worker_branch",
            Self::Manager => "manager",
            Self::Role => "role",
            Self::Guest => "guest",
        }
    }

    /// Parse a wire spelling of a CALL.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::COMMAND_LINE.into_iter().find(|a| a.as_str() == value)
    }

    /// What this addressee does, in the choice declaration's own words.
    const fn does(self) -> &'static str {
        match self {
            Self::Assistant => "hands the message to your own assistant",
            Self::Worker => "one scoped run",
            Self::WorkerBranch => "a continuable branch",
            Self::Manager => "a workspace's Manager",
            Self::Role => "a custom role",
            Self::Guest => "a guest's assistant",
        }
    }

    /// Whether this addressee takes `arg` besides the shared `message`.
    #[must_use]
    pub(crate) fn takes(self, arg: Argument) -> bool {
        self.requirements()
            .iter()
            .any(|requirement| requirement.arg == arg)
    }

    /// The arguments this addressee cannot do without.
    #[must_use]
    pub(crate) fn requires(self) -> Vec<Argument> {
        self.requirements()
            .iter()
            .filter(|requirement| requirement.required)
            .map(|requirement| requirement.arg)
            .collect()
    }

    /// The arguments this addressee takes besides the shared `message`.
    fn requirements(self) -> &'static [Requirement] {
        /// The worker's folder rule, shared by both worker kinds.
        const OUTSIDE_MANAGED_WORKSPACES: &str = "a folder outside managed workspaces";
        match self {
            // The message is all it takes.
            Self::Assistant => &[],
            Self::Worker => &[Requirement {
                arg: Argument::Place,
                note: OUTSIDE_MANAGED_WORKSPACES,
                required: false,
            }],
            Self::WorkerBranch => &[
                Requirement {
                    arg: Argument::Place,
                    note: OUTSIDE_MANAGED_WORKSPACES,
                    required: false,
                },
                Requirement {
                    arg: Argument::Branch,
                    note: "the branch to continue",
                    required: true,
                },
            ],
            Self::Manager => &[Requirement {
                arg: Argument::Place,
                note: "the managed workspace",
                required: true,
            }],
            Self::Role => &[
                Requirement {
                    arg: Argument::Place,
                    note: "a workspace, path or `personal:<user>`",
                    required: false,
                },
                Requirement {
                    arg: Argument::Branch,
                    note: "a branch of the role",
                    required: false,
                },
                Requirement {
                    arg: Argument::Name,
                    note: "a custom role's name",
                    required: true,
                },
            ],
            Self::Guest => &[Requirement {
                arg: Argument::Name,
                note: "an account name",
                required: true,
            }],
        }
    }

    /// Whether this address returns an answer of its own, which a schema can shape. `guest` and
    /// `assistant` never do, so a schema combined with either is refused whole.
    fn returns_an_answer(self) -> bool {
        matches!(
            self,
            Self::Worker | Self::WorkerBranch | Self::Manager | Self::Role
        )
    }

    /// The choice declaration's clause: what this addressee does.
    fn clause(self) -> String {
        let required: Vec<String> = self
            .requires()
            .into_iter()
            .map(|arg| format!("`{}`", arg.as_str()))
            .collect();
        if required.is_empty() {
            self.does().to_string()
        } else {
            format!("{} ({} required)", self.does(), required.join(", "))
        }
    }
}

impl From<Addressee> for String {
    fn from(addressee: Addressee) -> Self {
        addressee.as_str().to_string()
    }
}

impl TryFrom<String> for Addressee {
    type Error = String;

    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        Self::parse(&value).ok_or_else(|| format!("`{value}` is not an address"))
    }
}

/// One note under its label(s) as the model reads it.
fn labelled(labels: &[&str], note: &str) -> String {
    let names = labels
        .iter()
        .map(|label| format!("`{label}`"))
        .collect::<Vec<_>>()
        .join("/");
    format!("{names}: {note}")
}

pub struct SendTool {
    /// Controls how a worker run is dispatched (see [`DispatchMode`]).
    dispatch_mode: DispatchMode,
    /// The calling agent's role, for routing async results.
    pub caller_role: Role,
    /// The addressees this holder may use, in interface order.
    kinds: Vec<Addressee>,
    /// Whether the optional `place` is accepted.
    accepts_place: bool,
}

impl SendTool {
    /// The Engineer's instance: a worker only, synchronously, no `place`.
    #[must_use]
    pub fn engineer() -> Self {
        Self {
            dispatch_mode: DispatchMode::Sync,
            caller_role: Role::Engineer,
            kinds: vec![Addressee::Worker],
            accepts_place: false,
        }
    }

    /// The admin Assistant's variant: every addressee, asynchronously, with `place`.
    #[must_use]
    pub fn admin(caller_role: Role) -> Self {
        Self {
            dispatch_mode: DispatchMode::Async,
            caller_role,
            kinds: Addressee::OFFERED.to_vec(),
            accepts_place: true,
        }
    }

    /// A custom role's variant: exactly the granted addressees, asynchronously, with the optional
    /// `place`. Never empty — a grant entry naming no kind takes the narrowest addressee
    /// (`worker`), so such a holder never has the `guest` handover.
    #[must_use]
    pub fn granted(kinds: &[Addressee]) -> Self {
        let kinds = if kinds.is_empty() {
            vec![Addressee::Worker]
        } else {
            kinds.to_vec()
        };
        Self {
            dispatch_mode: DispatchMode::Async,
            caller_role: Role::Custom,
            kinds,
            accepts_place: true,
        }
    }

    fn allowed(&self) -> Vec<&'static str> {
        self.kinds.iter().map(|kind| kind.as_str()).collect()
    }

    /// Whether this call is the COMMAND LINE's — the owner acting through `mahbot send`, with no
    /// agent session behind it. Only [`crate::cli::instance`] sets
    /// [`crate::agent::CURRENT_TOOL_COMMAND_LINE`]: nothing a call carries identifies the executor,
    /// since a handed-over message runs the addressee's own turn with the command line's channel.
    fn command_line() -> bool {
        crate::agent::tool_command_line()
    }

    /// Whether this holder's `send` is the owner's Assistant's own surface — the only one that
    /// declares `for` and `extract` — or its command-line twin, which is the same toolset.
    fn owner_surface(&self) -> bool {
        self.caller_role.is_owner_assistant()
    }

    /// An argument that needs an answer must name where it goes.
    fn require_named_addressee(
        args: &serde_json::Value,
        arg: &str,
        consequence: &str,
    ) -> Result<()> {
        if Self::command_line()
            && matches!(
                args.get(Addressee::ARG),
                None | Some(serde_json::Value::Null)
            )
        {
            anyhow::bail!(
                "usage: `{arg}` needs an explicit `{}` — the command line's unnamed address is your \
                 own assistant, which {consequence}",
                Addressee::ARG
            );
        }
        Ok(())
    }

    /// The addressees THIS CALL may name.
    fn addressed(&self) -> Vec<Addressee> {
        if Self::command_line() {
            Addressee::COMMAND_LINE.to_vec()
        } else {
            self.kinds.clone()
        }
    }

    /// The addressee the call must name: absent or null is refused in the choice's own words rather
    /// than taking the narrowest kind, so no caller — not even a holder that can address only one
    /// agent — is handed a silent pick. Absent-means-narrowest stays the rule where the choice only
    /// NARROWS (`analyze`'s depth).
    fn required_addressee(args: &serde_json::Value, held: &[Addressee]) -> Result<Addressee> {
        if matches!(
            args.get(Addressee::ARG),
            None | Some(serde_json::Value::Null)
        ) {
            return Err(anyhow::anyhow!(
                "usage: `{}` is required — it must be one of {}",
                Addressee::ARG,
                held.iter()
                    .map(|addressee| addressee.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        super::chosen_kind(
            args,
            Addressee::ARG,
            held,
            Addressee::as_str,
            Addressee::parse,
        )
    }

    /// The addressee this call names; an unnamed command-line address is the owner's assistant.
    fn addressee(&self, args: &serde_json::Value) -> Result<Addressee> {
        // The command line's rule first: an unnamed address is the owner's assistant.
        if Self::command_line()
            && matches!(
                args.get(Addressee::ARG),
                None | Some(serde_json::Value::Null)
            )
        {
            return Ok(Addressee::Assistant);
        }
        Self::required_addressee(args, &self.addressed())
    }

    /// Refuse an optional argument the chosen address does not take.
    fn refuse_unused(args: &serde_json::Value, addressee: Addressee) -> Result<()> {
        for arg in Argument::ALL {
            let given = args.get(arg.as_str()).is_some_and(|value| !value.is_null());
            if given && !addressee.takes(arg) {
                return Err(anyhow::anyhow!(
                    "usage: `{}` is not an argument of the `{}` address",
                    arg.as_str(),
                    addressee.as_str()
                ));
            }
        }
        Ok(())
    }

    /// Who answers for the handovers: the command line's must be durable, an agent's best-effort.
    fn answered_for() -> crate::agent::message_router::AnsweredFor {
        if Self::command_line() {
            crate::agent::message_router::AnsweredFor::Caller
        } else {
            crate::agent::message_router::AnsweredFor::Nobody
        }
    }

    /// Whether this holder's interface declares `arg`.
    fn declares(&self, arg: Argument) -> bool {
        (arg != Argument::Place || self.accepts_place)
            && self.kinds.iter().any(|addressee| addressee.takes(arg))
    }

    /// The optional argument this call names, `None` when absent or undeclared.
    fn optional<'a>(&self, args: &'a serde_json::Value, arg: Argument) -> Result<Option<&'a str>> {
        if !self.declares(arg) {
            return Ok(None);
        }
        super::get_opt_str_strict(args, arg.as_str())
    }

    /// The optional `place` this call names, `None` when undeclared.
    async fn optional_place(&self, args: &serde_json::Value) -> Result<Option<Workspace>> {
        if self.declares(Argument::Place) {
            super::delegation::resolve(super::delegation::DelegationKind::Worker, args).await
        } else {
            Ok(None)
        }
    }

    /// The schema this call asks its answer to match.
    fn extract(
        &self,
        args: &serde_json::Value,
        addressee: Addressee,
    ) -> Result<Option<crate::extract::Extract>> {
        let Some(raw) = args
            .get(crate::extract::ARG)
            .filter(|value| !value.is_null())
        else {
            return Ok(None);
        };
        if !self.owner_surface() {
            anyhow::bail!(
                "usage: `{}` is not an argument of this tool",
                crate::extract::ARG
            );
        }
        Self::require_named_addressee(args, crate::extract::ARG, "returns no answer of its own")?;
        if !addressee.returns_an_answer() {
            anyhow::bail!(
                "usage: `{}` is not an argument of the `{}` address",
                crate::extract::ARG,
                addressee.as_str()
            );
        }
        Ok(Some(crate::extract::Extract::from_arg(raw)?))
    }

    /// The chain this call starts: read and checked whole before anything runs.
    async fn chain(
        &self,
        args: &serde_json::Value,
        ws: &Workspace,
        addressee: Addressee,
        task: &str,
        extract: Option<&crate::extract::Extract>,
        suppressed: bool,
    ) -> Result<Option<crate::launch::Chain>> {
        let Some(raw) = args.get(FOR_ARG).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        // `for` belongs to the owner's Assistant and its command-line twin alone.
        if !self.owner_surface() {
            anyhow::bail!("usage: `{FOR_ARG}` is not an argument of this tool");
        }
        Self::require_named_addressee(args, FOR_ARG, "can never be a chain step")?;
        let next = super::chain::parse(raw)?;
        let current = crate::launch::Step {
            addressee,
            place: self.optional(args, Argument::Place)?.map(str::to_string),
            branch: self.optional(args, Argument::Branch)?.map(str::to_string),
            name: self.optional(args, Argument::Name)?.map(str::to_string),
            extract: extract.cloned(),
        };
        // Everything knowable is checked now, in step order.
        super::chain::precheck(&current, &next).await?;
        Ok(Some(crate::launch::Chain {
            id: super::chain::id_of(task, &current, &next, suppressed),
            task: task.to_string(),
            user: crate::agent::tool_user_name(),
            channel: crate::agent::tool_channel(),
            workspace: ws.name.clone(),
            // Step one has no earlier step: its own `place` is its folder.
            inherited: None,
            current,
            step: 1,
            next,
            suppressed,
        }))
    }

    /// Whether this call asks that its result be delivered nowhere (the command line's switch).
    fn suppressed(args: &serde_json::Value, addressee: Addressee) -> Result<bool> {
        let Some(deliver) = args.get(DELIVER_ARG).filter(|value| !value.is_null()) else {
            return Ok(false);
        };
        if !Self::command_line() {
            anyhow::bail!("usage: `{DELIVER_ARG}` is not an argument of this tool");
        }
        if !addressee.returns_an_answer() {
            anyhow::bail!(
                "usage: `--{DELIVER_ARG}` is not an argument of the `{}` address — for it the \
                 message is the work itself, so nothing would run",
                addressee.as_str()
            );
        }
        let deliver = deliver
            .as_bool()
            .ok_or_else(|| anyhow::anyhow!("usage: `--{DELIVER_ARG}` takes true or false"))?;
        Ok(!deliver)
    }

    /// The description of one optional argument.
    fn describe(&self, arg: Argument) -> Option<String> {
        if !self.declares(arg) {
            return None;
        }
        let takers: Vec<(Addressee, &'static Requirement)> = Addressee::OFFERED
            .into_iter()
            .filter(|addressee| self.kinds.contains(addressee))
            .filter_map(|addressee| {
                addressee
                    .requirements()
                    .iter()
                    .find(|requirement| requirement.arg == arg)
                    .map(|requirement| (addressee, requirement))
            })
            .collect();
        // Addressees that share a note read as one entry under their joint label.
        let mut grouped: Vec<(Vec<&'static str>, &'static Requirement)> = Vec::new();
        for (addressee, requirement) in &takers {
            let same = grouped
                .iter_mut()
                .find(|(_, held)| held.note == requirement.note);
            match same {
                Some((labels, _)) => labels.push(addressee.as_str()),
                None => grouped.push((vec![addressee.as_str()], requirement)),
            }
        }
        let mut parts: Vec<String> = grouped
            .iter()
            .map(|(labels, requirement)| labelled(labels, requirement.note))
            .collect();
        // A folder named on a step is where the chain's later steps work: only the holder of `for`
        // can name one that moves a chain, so only its `place` says so.
        if arg == Argument::Place && self.owner_surface() {
            parts.push(load_prompt("tool/send_place_chain.md").trim().to_string());
        }
        Some(parts.join("; "))
    }
}

#[async_trait]
impl Tool for SendTool {
    fn name(&self) -> &'static str {
        "send"
    }

    /// A dispatch goes into the calling turn's conversation.
    fn runs_as_a_check(&self) -> bool {
        false
    }

    /// Compose the description from shared fragments.
    fn description(&self) -> String {
        let mut parts = vec![
            load_prompt("tool/send.md"),
            load_prompt("tool/send_addressee.md"),
        ];
        for addressee in Addressee::OFFERED {
            if !self.kinds.contains(&addressee) {
                continue;
            }
            // The worker note differs by dispatch: inline for sync, a `<worker-report>` otherwise.
            let note = match addressee {
                Addressee::Worker if !self.dispatch_mode.is_async() => {
                    load_prompt("tool/send_worker_sync.md")
                }
                other => load_prompt(&format!("tool/send_{}.md", other.as_str())),
            };
            parts.push(labelled(&[addressee.as_str()], &note));
        }
        // Only an async holder returns before the work is done.
        if self.dispatch_mode.is_async() {
            parts.push(load_prompt("tool/send_async.md"));
        }
        // `for` is the owner's Assistant's own argument: one clause here.
        if self.owner_surface() {
            parts.push(labelled(&[FOR_ARG], load_prompt("tool/send_for.md").trim()));
        }
        // `extract` likewise: one clause here, the detail in the on-demand reference.
        if self.owner_surface() {
            parts.push(labelled(
                &[crate::extract::ARG],
                load_prompt("tool/send_extract.md").trim(),
            ));
        }
        // One pointer, last, whatever the holder's addressees and mode assembled above.
        crate::tools::tool_reference::standing(self.name(), &parts.join("\n\n"))
    }
    fn parameters_schema(&self) -> serde_json::Value {
        let mut properties = json!({
            "message": {
                "type": "string",
                "description": "The work to hand over — self-contained: the addressee cannot see this conversation."
            }
        });
        let mut required = vec!["message"];
        // The choice names only the addressees this holder has.
        let clauses: Vec<String> = self
            .kinds
            .iter()
            .map(|addressee| format!("`{}` {}", addressee.as_str(), addressee.clause()))
            .collect();
        properties[Addressee::ARG] = json!({
            "type": "string",
            "enum": self.allowed(),
            "description": format!("Who receives it. {}", clauses.join("; ")),
        });
        required.push(Addressee::ARG);
        // Every optional argument the holder's addressees take.
        for arg in Argument::ALL {
            if let Some(description) = self.describe(arg) {
                properties[arg.as_str()] = json!({
                    "type": "string",
                    "description": description
                });
            }
        }
        // A one-addressee holder states that addressee's required arguments as required.
        if let [only] = self.kinds.as_slice() {
            required.extend(only.requires().into_iter().map(Argument::as_str));
        }
        // The chain argument's shape lives in its description.
        if self.owner_surface() {
            // The command line carries the value as JSON text.
            properties[FOR_ARG] = json!({
                "type": ["object", "string"],
                "description": load_prompt("tool/send_for_schema.md").trim(),
            });
        }
        // Likewise `extract`: an object or its JSON text.
        if self.owner_surface() {
            properties[crate::extract::ARG] = json!({
                "type": ["object", "string"],
                "description": load_prompt("tool/send_extract_schema.md").trim(),
            });
        }
        super::tool_params_schema(&properties, &required)
    }

    #[expect(clippy::too_many_lines)] // one call's whole dispatch: its address, its chain, its path
    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> Result<String> {
        let message = super::get_dispatch_message(&args)?;
        let addressee = self.addressee(&args)?;
        // The command line names address and flags apart.
        if Self::command_line() {
            Self::refuse_unused(&args, addressee)?;
        }
        // The schema, read and validated whole before anything runs.
        let extract = self.extract(&args, addressee)?;
        // The delivery switch, read before dispatch.
        let suppressed = Self::suppressed(&args, addressee)?;
        // A chain replaces the per-addressee acknowledgement.
        if let Some(chain) = self
            .chain(&args, ws, addressee, message, extract.as_ref(), suppressed)
            .await?
        {
            return super::chain::start(chain, ws, Self::answered_for()).await;
        }

        match addressee {
            Addressee::Assistant => {
                // Only the command line reaches this arm.
                let address =
                    crate::address::AgentAddress::assistant(crate::agent::tool_user_name());
                let id = crate::agent::message_router::deliver_command_line_message(
                    message.to_string(),
                    &address.id(),
                )
                .await?;
                Ok(crate::jobs::acknowledged(
                    "Message handed to your assistant, which answers on the channels it \
                     normally uses."
                        .to_string(),
                    id.as_deref(),
                ))
            }
            Addressee::Worker => {
                if !self.dispatch_mode.is_async() {
                    // The Engineer's sync worker run: the report returns inline.
                    crate::launch::refuse_busy_folder(ws).await?;
                    return super::SyncDurableCore::Worker
                        .run_sync_dispatch(ws, message, self.caller_role)
                        .await;
                }
                // A worker round writes outside the managed workspaces.
                let place = self.optional_place(&args).await?;
                crate::launch::refuse_busy_folder(place.as_ref().unwrap_or(ws)).await?;
                let job_id = crate::generate_id();
                let id = if Self::command_line() {
                    // Answered and gone the moment this returns: the rows are written first.
                    crate::tools::implement::hand_over_worker_round(
                        ws,
                        place.as_ref(),
                        message,
                        self.caller_role,
                        &job_id,
                        extract.as_ref(),
                        suppressed,
                    )
                    .await?
                } else {
                    // An agent's own dispatch: its turn is durable already.
                    super::SyncDurableCore::Worker.spawn_dispatch(
                        ws,
                        place.as_ref(),
                        message,
                        self.caller_role,
                        job_id,
                        extract.clone(),
                    );
                    None
                };
                let folder = place
                    .as_ref()
                    .map_or_else(|| ws.path.clone(), |p| p.path.clone());
                let folder = folder.trim_end_matches(std::path::MAIN_SEPARATOR);
                Ok(crate::jobs::acknowledged(
                    format!(
                        "Work handed to a worker in {folder}{}",
                        crate::jobs::arrival(
                            suppressed,
                            "its answer",
                            Some("its report arrives as a <worker-report> message"),
                        )
                    ),
                    id.as_deref(),
                ))
            }
            Addressee::WorkerBranch => {
                let branch = super::get_str(&args, Argument::Branch.as_str())?;
                // A branch is pointed at a folder by the worker's own rule.
                let place = self.optional_place(&args).await?;
                // Read the asker before the launch: the report returns to it.
                let asker = crate::agent::tool_delegation_launch();
                crate::launch::worker_branch(
                    ws,
                    branch,
                    message,
                    place.as_ref(),
                    asker,
                    crate::launch::BusyFolder::Refuse,
                    extract.as_ref(),
                    Self::answered_for(),
                    suppressed,
                )
                .await
            }
            Addressee::Manager => {
                // The calling session's user is who the message is attributed to.
                let user_name = crate::agent::tool_user_name();
                anyhow::ensure!(
                    !user_name.is_empty(),
                    "No user identity available — a message to a project's Manager must run in a \
                     user session or on the command line."
                );
                // Read before any spawn: routes the Manager's answer back here.
                let asker = crate::agent::tool_delegation_launch();
                // A project's Manager cannot do without the project it messages.
                let place = super::get_str(&args, Argument::Place.as_str())?;
                let project = super::delegation::resolve_managed_workspace(place).await?;
                // Envelope wrapping happens only on the routed Manager-bound job.
                let envelope = crate::prompt::substitute(
                    &crate::prompt::load_prompt("assistant_message.md"),
                    &[
                        (
                            "{{user_name}}",
                            super::envelope_attr(user_name.as_str()).as_str(),
                        ),
                        ("{{message}}", message),
                    ],
                );
                let address = crate::address::AgentAddress::manager(&project.name);
                let id = crate::agent::message_router::route_agent_message_to_manager(
                    envelope,
                    project.name.clone(),
                    user_name,
                    &address.id(),
                    asker.map(|launch| crate::agent::message_router::Asker {
                        launch,
                        workspace: ws.name.clone(),
                    }),
                    extract.clone(),
                    Self::answered_for(),
                    suppressed,
                )
                .await?;
                Ok(crate::jobs::acknowledged(
                    format!(
                        "Message handed to the manager of workspace '{}'{}",
                        project.name,
                        crate::jobs::arrival(suppressed, "its answer", None)
                    ),
                    id.as_deref(),
                ))
            }
            Addressee::Role => {
                let name = super::get_str(&args, Argument::Name.as_str())?;
                // Read through the declaring filter.
                let workspace =
                    crate::launch::launch_workspace(self.optional(&args, Argument::Place)?).await?;
                // The answer returns to the agent that launched this role.
                let asker = crate::agent::tool_delegation_launch().map(|launch| {
                    crate::agent::message_router::Asker {
                        launch,
                        workspace: ws.name.clone(),
                    }
                });
                crate::launch::custom_role(
                    name,
                    message,
                    self.optional(&args, Argument::Branch)?,
                    &workspace,
                    asker,
                    crate::launch::BusyFolder::Refuse,
                    extract.as_ref(),
                    Self::answered_for(),
                    suppressed,
                )
                .await
            }
            Addressee::Guest => {
                let name = super::get_str(&args, Argument::Name.as_str())?;
                // The words of what happened here, not the account-creation rule.
                anyhow::ensure!(
                    !crate::users::is_admin_name(name),
                    "'{name}' is your own account — a `guest` call would be your assistant \
                     messaging itself; name a guest account instead"
                );
                // Byte-exact matching: no case or composition folding.
                anyhow::ensure!(
                    crate::users::store().user_exists(name).await?,
                    "no account is named '{name}' — a `guest` call takes an existing account's \
                     name, exactly as it is written"
                );
                let content = crate::prompt::substitute(
                    &crate::prompt::load_prompt("guest_message.md"),
                    &[("{{message}}", message)],
                );
                let address = crate::address::AgentAddress::assistant(name);
                crate::agent::message_router::route_guest_message(
                    content,
                    name,
                    &address.id(),
                    Self::answered_for(),
                )
                .await?;
                Ok(format!(
                    "Message handed to the assistant of '{name}', one-way: it runs as that \
                     guest and nothing comes back."
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Run a dispatch tool the way a turn does: `channel` is the transport the message arrived
    /// over and `agent_id` the session driving the turn — `None` for no session. A turn is an
    /// agent's call whatever carried it, so the command line's marker is NOT set here.
    async fn dispatch_over(
        channel: &str,
        agent_id: Option<&str>,
        tool: &dyn Tool,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        crate::agent::CURRENT_TOOL_USER_NAME
            .scope("admin".to_string(), async {
                crate::agent::CURRENT_TOOL_CHANNEL
                    .scope(channel.to_string(), async {
                        match agent_id {
                            Some(agent_id) => {
                                crate::agent::CURRENT_TOOL_AGENT_ID
                                    .scope(Some(agent_id.to_string()), async {
                                        tool.execute(ws, args).await
                                    })
                                    .await
                            }
                            None => tool.execute(ws, args).await,
                        }
                    })
                    .await
            })
            .await
    }

    /// The transport an agent's own turn arrived over in these tests.
    const TURN_CHANNEL: &str = "gui";

    async fn dispatch(
        tool: &dyn Tool,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        dispatch_over(TURN_CHANNEL, Some("agent_harness"), tool, ws, args).await
    }

    /// Run a dispatch tool the way the COMMAND LINE does: its marker, no session.
    async fn dispatch_command_line(
        tool: &dyn Tool,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        dispatch_command_line_as(crate::users::ADMIN_USER_NAME, tool, ws, args).await
    }

    /// The same call under the identity the caller carries.
    async fn dispatch_command_line_as(
        user: &str,
        tool: &dyn Tool,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        crate::agent::CURRENT_TOOL_COMMAND_LINE
            .scope(true, async {
                crate::agent::CURRENT_TOOL_USER_NAME
                    .scope(user.to_string(), async {
                        crate::agent::CURRENT_TOOL_CHANNEL
                            .scope(crate::cli::CHANNEL.to_string(), async {
                                tool.execute(ws, args).await
                            })
                            .await
                    })
                    .await
            })
            .await
    }

    /// A registered spy consumer for one conversation.
    struct Spy {
        agent_id: String,
        rx: tokio::sync::mpsc::UnboundedReceiver<crate::agent::message_router::AgentJob>,
        unclaimed: Vec<crate::agent::message_router::AgentJob>,
    }

    impl Drop for Spy {
        fn drop(&mut self) {
            crate::agent::message_router::unregister_agent(&self.agent_id);
        }
    }

    impl Spy {
        /// Register this test as the conversation's consumer.
        fn register(agent_id: &str) -> Self {
            Self {
                agent_id: agent_id.to_string(),
                rx: crate::agent::message_router::register_agent(agent_id),
                unclaimed: Vec::new(),
            }
        }

        /// The next job for this conversation, in arrival order.
        async fn next_job(&mut self) -> crate::agent::message_router::AgentJob {
            if self.unclaimed.is_empty() {
                self.receive().await
            } else {
                self.unclaimed.remove(0)
            }
        }

        /// The next job carrying `needle`, matched by content rather than arrival order.
        async fn report(&mut self, needle: &str) -> crate::agent::message_router::AgentJob {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            loop {
                if let Some(at) = self
                    .unclaimed
                    .iter()
                    .position(|job| job.content.contains(needle))
                {
                    return self.unclaimed.remove(at);
                }
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                let job = match tokio::time::timeout(remaining, self.rx.recv()).await {
                    Ok(Some(job)) => job,
                    Ok(None) => panic!("the consumer must still be registered"),
                    Err(elapsed) => {
                        panic!("no routed job carrying {needle:?} arrived within 20s: {elapsed}")
                    }
                };
                self.unclaimed.push(job);
            }
        }

        /// Receive one job, panicking when nothing arrives or the consumer is gone.
        async fn receive(&mut self) -> crate::agent::message_router::AgentJob {
            tokio::time::timeout(std::time::Duration::from_secs(20), self.rx.recv())
                .await
                .expect("a job must be routed within 20s")
                .expect("the consumer must still be registered")
        }

        /// Assert nothing was routed here: a handover is queued before the call returns.
        fn assert_nothing_routed(&mut self) {
            assert!(self.unclaimed.is_empty(), "a job was routed here");
            assert!(self.rx.try_recv().is_err(), "a job was routed here");
        }
    }

    /// The ids of the durable rounds of `kind` ONE PRODUCER's call wrote.
    async fn job_ids_of_kind(kind: &str, channel: &str) -> Vec<String> {
        crate::session::store()
            .conn
            .query(
                "SELECT id FROM jobs WHERE kind = ?1 AND channel = ?2",
                crate::db::params![kind, channel],
            )
            .await
            .unwrap()
            .into_iter()
            .map(|row| row.get::<String>(0).unwrap())
            .collect()
    }

    /// One folder holds one worker: a second `send` there is refused before dispatch.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry, drain)]
    async fn a_busy_folder_is_refused_until_the_running_worker_finishes() {
        use std::sync::Arc;

        crate::util::test::init_management_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let _provider = crate::util::test::install_fake_provider(Arc::new(
            crate::util::test::FakeProvider::new().ok("the work is done"),
        ));
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);

        let home = tempfile::tempdir().unwrap();
        let caller = crate::workspace::test_ws_named(
            home.path().to_str().unwrap(),
            &crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        );
        let dir = tempfile::tempdir().unwrap();
        let folder =
            crate::util::strip_verbatim_prefix(&std::fs::canonicalize(dir.path()).unwrap())
                .to_str()
                .unwrap()
                .to_string();

        let send = SendTool::admin(Role::Assistant);

        // A worker working in that folder, registered the way a running one is.
        let running = format!("busy_folder_{}", crate::generate_suffix());
        let generation = crate::util::test::register_running_agent(
            &running,
            Role::Worker,
            &crate::Workspace::ephemeral_run(&running, dir.path()),
            None,
            None,
        );

        let jobs_before = job_ids_of_kind("implement", TURN_CHANNEL).await;
        // The folder by its RAW temp path: the guard resolves it first.
        let err = dispatch(
            &send,
            &caller,
            json!({
                "message": "write it",
                "addressee": "worker",
                "place": dir.path().to_str().unwrap(),
            }),
        )
        .await
        .expect_err("a worker is already working in that folder");
        assert!(
            err.downcast_ref::<crate::launch::FolderHeld>().is_some(),
            "the refusal is typed, so a caller with no one to refuse (an automation's fire) \
             waits instead of failing the work"
        );
        let err = err.to_string();
        for expected in [
            "usage: a worker is already working in",
            folder.as_str(),
            "the message was not sent",
            "parallel agents that can collide must not be started in one folder",
            "split the work across different folders",
            "wait for the running one to finish",
        ] {
            assert!(
                err.contains(expected),
                "the refusal must say {expected:?}: {err}"
            );
        }
        assert!(
            !job_ids_of_kind("implement", TURN_CHANNEL)
                .await
                .iter()
                .any(|id| !jobs_before.contains(id)),
            "a refused call dispatches nothing: {err}"
        );
        // It is the folder that is busy, not the tool: another folder is fine.
        let elsewhere = tempfile::tempdir().unwrap();
        assert!(
            crate::launch::refuse_busy_folder(&crate::Workspace::ephemeral_run(
                "elsewhere",
                elsewhere.path()
            ))
            .await
            .is_ok(),
            "a folder nothing runs in is never refused"
        );

        // The run finishes — no release, no timeout: the entry is simply gone.
        crate::agent::registry::AGENT_REGISTRY.deregister(&running, generation);

        // What is left is the CALLER's own run.
        let own = format!("busy_folder_own_{}", crate::generate_suffix());
        let own_generation = crate::util::test::register_running_agent(
            &own,
            Role::Custom,
            &crate::Workspace::ephemeral_run(&own, dir.path()),
            None,
            None,
        );
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(own.clone()), async {
                crate::launch::refuse_busy_folder(&crate::Workspace::ephemeral_run(
                    "own",
                    dir.path(),
                ))
                .await
            })
            .await
            .expect("the caller's own run never blocks its own call");
        crate::agent::registry::AGENT_REGISTRY.deregister(&own, own_generation);

        // The very same call to that folder now goes through.
        let mut spy = Spy::register(
            &crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id(),
        );
        dispatch(
            &send,
            &caller,
            json!({ "message": "write it", "addressee": "worker", "place": &folder }),
        )
        .await
        .expect("an idle folder takes a worker");
        let report = spy.report("<worker-report").await;
        assert!(
            report.content.contains(&folder),
            "the worker really ran in that folder: {}",
            report.content
        );
    }

    /// A provider that parks every call until the test opens the gate and then panics.
    struct DyingProvider {
        open: tokio::sync::watch::Receiver<bool>,
    }

    #[async_trait::async_trait]
    impl crate::Provider for DyingProvider {
        async fn chat_scoped(
            &self,
            _request: crate::ChatRequest,
        ) -> Result<crate::ChatResponse, crate::providers::ScopedCallError> {
            let mut open = self.open.clone();
            while !*open.borrow_and_update() {
                if open.changed().await.is_err() {
                    break;
                }
            }
            panic!("the provider blew up")
        }

        async fn warmup(&self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    /// The ids of the `implement` rounds a COMMAND-LINE call wrote: the rounds whose `channel` is
    /// [`crate::cli::CHANNEL`]. An agent's own turn carries that channel when a command-line
    /// message triggered it, so this narrows to a CALL only while no such turn runs.
    async fn command_line_round_ids() -> Vec<String> {
        job_ids_of_kind("implement", crate::cli::CHANNEL).await
    }

    /// The command line's own worker rounds still `launched`.
    async fn launched_command_line_round_ids() -> Vec<String> {
        crate::session::store()
            .conn
            .query(
                "SELECT id FROM jobs WHERE kind = 'implement' AND channel = ?1 \
                 AND status = 'launched'",
                crate::db::params![crate::cli::CHANNEL],
            )
            .await
            .unwrap()
            .into_iter()
            .map(|row| row.get::<String>(0).unwrap())
            .collect()
    }

    /// The id an acknowledgement prints — `(job <id>)`.
    fn ack_job_id(ack: &str) -> Option<String> {
        ack.split("(job ")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .map(str::to_string)
    }

    /// The switch is refused where the message IS the work: suppressing it would suppress the work.
    #[tokio::test]
    async fn the_delivery_switch_is_refused_where_the_message_is_the_work() {
        let ws = crate::workspace::test_ws("/tmp/test_ws_send_deliver_refusal");
        let send = SendTool::admin(Role::Assistant);

        let err = dispatch_command_line(
            &send,
            &ws,
            json!({ "message": "x", "addressee": "assistant", "deliver": false }),
        )
        .await
        .expect_err("the owner's own assistant cannot be told to deliver nothing");
        assert!(
            err.to_string().contains(DELIVER_ARG) && err.to_string().contains("assistant"),
            "the refusal names the switch and the address: {err}"
        );

        let err = dispatch_command_line(
            &send,
            &ws,
            json!({
                "message": "x",
                "addressee": "guest",
                "name": "cli_deliver_guest",
                "deliver": false,
            }),
        )
        .await
        .expect_err("a guest handover is one-way already — its message is the work");
        assert!(
            err.to_string().contains(DELIVER_ARG) && err.to_string().contains("guest"),
            "the refusal names the switch and the address: {err}"
        );

        // The switch is refused whichever value it carries: for these addresses it has nothing to
        // decide.
        let err = dispatch_command_line(
            &send,
            &ws,
            json!({ "message": "x", "addressee": "assistant", "deliver": true }),
        )
        .await
        .expect_err("the switch does not apply to the owner's own assistant at all");
        assert!(err.to_string().contains(DELIVER_ARG), "{err}");

        assert!(
            crate::agent::CURRENT_TOOL_COMMAND_LINE
                .scope(true, async {
                    SendTool::suppressed(&json!({ "deliver": false }), Addressee::Worker)
                })
                .await
                .expect("a worker's answer can be suppressed"),
            "the switch is honoured for an address whose answer is delivered"
        );
    }

    /// A suppressed handover still hands the work over, while its acknowledgement promises no
    /// arrival.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry, drain, handover_records)]
    async fn a_suppressed_command_line_handover_delivers_nothing_back() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "cli_suppress_role",
            "you do the work",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();

        let home = tempfile::tempdir().unwrap();
        // The command line's own workspace: the admin's personal one.
        let caller = crate::workspace::test_ws_named(
            home.path().to_str().unwrap(),
            &crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        );
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut assistant_spy = Spy::register(&assistant);
        let role_agent = crate::address::AgentAddress::custom_role("cli_suppress_role", None).id();
        let mut role_spy = Spy::register(&role_agent);
        let pending_before: std::collections::HashSet<String> =
            crate::jobs::list_pending_jobs(&crate::session::store().conn)
                .await
                .expect("list pending")
                .into_iter()
                .map(|row| row.id)
                .collect();

        let ack = dispatch_command_line(
            &SendTool::admin(Role::Assistant),
            &caller,
            json!({
                "message": "do it quietly",
                "addressee": "role",
                "name": "cli_suppress_role",
                "deliver": false,
            }),
        )
        .await
        .expect("the command line reaches a custom role");
        assert!(
            ack.contains("nothing is delivered"),
            "the acknowledgement must not promise an arrival: {ack}"
        );

        // The work itself still goes: suppression is about the answer, never the message.
        let handed = role_spy.next_job().await;
        assert_eq!(handed.content, "do it quietly");
        assert!(
            handed.suppressed,
            "the envelope carries the caller's choice into the run"
        );
        // Nothing is delivered back, and the record carries the choice.
        assistant_spy.assert_nothing_routed();
        let id = ack_job_id(&ack).expect("the acknowledgement names its record");
        let suppressed = crate::session::store()
            .conn
            .query_optional(
                "SELECT suppressed FROM jobs WHERE id = ?1",
                crate::db::params![id.as_str()],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("read the record row")
            .expect("a record stands under the printed id");
        assert_eq!(suppressed, 1, "the record keeps the caller's choice");

        // Leave the shared store as the harness found it: only the rows this test created.
        for row in crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .expect("list pending")
        {
            if !pending_before.contains(&row.id) {
                crate::jobs::delete_pending_job(&crate::session::store().conn, &row.id)
                    .await
                    .expect("delete the harness's own envelope");
            }
        }
    }

    /// A round that dies in flight reports its failure where its report would have gone.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry, drain)]
    async fn a_round_that_dies_in_flight_reports_its_failure() {
        use std::sync::Arc;

        crate::util::test::init_management_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        // The round parks at its first call until the gate opens.
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
        let _provider =
            crate::util::test::install_fake_provider(Arc::new(DyingProvider { open: gate_rx }));
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);

        let home = tempfile::tempdir().unwrap();
        let caller = crate::workspace::test_ws_named(
            home.path().to_str().unwrap(),
            &crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        );
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut assistant_spy = Spy::register(&assistant);
        let rounds_before = command_line_round_ids().await;

        let ack = dispatch_command_line(
            &SendTool::admin(Role::Assistant),
            &caller,
            json!({ "message": "go", "addressee": "worker" }),
        )
        .await
        .expect("the handover itself succeeds — the round it starts is what dies");
        assert!(ack.contains("<worker-report"), "{ack}");
        let mine: Vec<String> = command_line_round_ids()
            .await
            .into_iter()
            .filter(|id| !rounds_before.contains(id))
            .collect();
        assert_eq!(
            mine.len(),
            1,
            "the ack means the round's own row is down: {mine:?}"
        );

        gate_tx
            .send(true)
            .expect("the dying provider holds the gate");
        let report = assistant_spy.report("<worker-report").await;
        assert!(
            report.content.contains("panicked"),
            "the failure must reach the conversation the report would have: {}",
            report.content
        );

        // Terminalized by that report, never left launched for the next boot to retry it.
        let left = launched_command_line_round_ids().await;
        assert!(
            !left.iter().any(|id| mine.contains(id)),
            "the panicked round's row must not stay launched for the next boot: {left:?}"
        );
        // Reclaim the deferred envelope it delivered, by this round's own id.
        for id in &mine {
            crate::jobs::delete_pending_job(&crate::session::store().conn, id)
                .await
                .expect("delete the harness's own envelope");
        }
    }

    /// The Engineer's sync `send` end to end: the report comes back inline.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry, drain)] // serializes the process-global fake provider + channel registry + shutdown drain flag
    async fn engineer_send_returns_the_worker_report_inline() {
        use std::sync::Arc;

        crate::util::test::init_management_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let _provider = crate::util::test::install_fake_provider(Arc::new(
            crate::util::test::FakeProvider::new().ok("the worker's report"),
        ));

        let ws = crate::workspace::test_ws("/tmp/test_ws_send_engineer_sync");
        let result = dispatch(
            &SendTool::engineer(),
            &ws,
            json!({ "message": "do the thing", "addressee": "worker" }),
        )
        .await
        .expect("the engineer's sync worker dispatch succeeds");

        assert!(
            result.contains("the worker's report"),
            "the worker's report returns inline: {result}"
        );
        assert!(
            !result.contains("<worker-report"),
            "the sync path returns the report itself, never the async envelope: {result}"
        );
        assert!(
            !result.contains("job "),
            "a sync worker dispatch names no job number: {result}"
        );

        // The engineer declares no `place`: naming one is inert and still runs.
        dispatch(
            &SendTool::engineer(),
            &ws,
            json!({ "message": "again", "addressee": "worker", "place": "/no/such/folder" }),
        )
        .await
        .expect("an undeclared argument is inert for the holder that does not declare it");

        // The address is never assumed, not even for the one-addressee holder.
        let err = dispatch(&SendTool::engineer(), &ws, json!({ "message": "again" }))
            .await
            .expect_err("a call that names no addressee is refused");
        let err = err.to_string();
        assert!(
            err.contains("`addressee`") && err.to_lowercase().contains("required"),
            "{err}"
        );
    }

    /// Regression: the manager send stays fully internal, nothing mirrored into chat history.
    #[tokio::test]
    #[serial_test::serial(channel_registry, drain)] // serializes the process-global channel registry + shutdown drain flag
    async fn manager_send_stays_internal() {
        use crate::channels::Channel;
        use crate::util::UnwrapPoison;
        use std::sync::Arc;

        crate::util::test::init_management_test_stores().await;

        let ws =
            crate::util::test::create_test_workspace("/tmp/mahbot/ws_mirror", "ws_mirror").await;

        // A workspace member bound to a spy channel: the removed mirroring would have reached it.
        let store = crate::users::store();
        store.add_user("mirror_user").await.unwrap();
        store
            .set_selected_workspace("mirror_user", Some(&ws.name))
            .await
            .unwrap();
        store
            .bind_channel("mirror_user", "spy", "mirror_user")
            .await
            .unwrap();

        let (spy, sent) = crate::util::test::SpyChannel::new("spy");
        let registry = crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default);
        registry.register(Arc::new(spy) as Arc<dyn Channel>);

        // Register the Manager consumer so the routed envelope lands here.
        let target = crate::address::AgentAddress::manager(&ws.name).id();
        let mut spy = Spy::register(&target);
        let pending_before: std::collections::HashSet<String> =
            crate::jobs::list_pending_jobs(&crate::session::store().conn)
                .await
                .unwrap()
                .into_iter()
                .map(|row| row.id)
                .collect();

        let before = chat_history_rows(&ws.name).await;

        let res = crate::agent::CURRENT_TOOL_USER_NAME
            .scope("mirror_user".to_string(), async {
                crate::agent::CURRENT_TOOL_AGENT_ID
                    .scope(Some("agent_mirror".to_string()), async {
                        SendTool::admin(Role::Assistant)
                            .execute(
                                &ws,
                                json!({
                                    "addressee": "manager",
                                    "place": &ws.name,
                                    "message": "delegated work",
                                }),
                            )
                            .await
                    })
                    .await
            })
            .await;
        assert!(res.is_ok(), "tool must succeed: {:#}", res.unwrap_err());

        // The envelope reached the Manager consumer.
        let job = tokio::time::timeout(std::time::Duration::from_secs(30), spy.next_job())
            .await
            .expect("the manager envelope must be routed within 30s");
        assert_eq!(
            job.kind,
            crate::agent::message_router::MessageKind::AgentMessage
        );
        assert_eq!(job.workspace_name, ws.name);
        assert!(job.content.contains("delegated work"));

        // A durable pending_jobs copy exists for boot resume.
        let pending = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .unwrap();
        assert!(
            pending
                .iter()
                .any(|p| p.target_agent_id == target && p.envelope.contains("delegated work")),
            "durable envelope copy expected in pending_jobs"
        );

        // Nothing mirrored into chat history or channel bindings.
        assert_eq!(chat_history_rows(&ws.name).await, before);
        assert!(
            sent.lock().unwrap_poison().is_empty(),
            "no channel delivery expected"
        );

        // Leave the shared store as the test found it: only the rows this test created.
        for row in pending {
            if !pending_before.contains(&row.id) {
                crate::jobs::delete_pending_job(&crate::session::store().conn, &row.id)
                    .await
                    .expect("delete this test's own envelope");
            }
        }
    }

    async fn chat_history_rows(workspace: &str) -> i64 {
        crate::session::store()
            .conn
            .query_row(
                "SELECT COUNT(*) FROM chat_history WHERE workspace = ?1",
                crate::db::params![workspace],
                |row| row.get::<i64>(0),
            )
            .await
            .unwrap()
    }

    /// The admin's Assistant hands one message to a guest's own Assistant, one-way, in their
    /// workspace.
    #[tokio::test]
    #[serial_test::serial(provider, channel_registry, drain)] // registers the admin assistant's conversation, which message_router's provider-serial tests use
    async fn the_admin_hands_one_message_to_a_guest_assistant() {
        crate::util::test::init_management_test_stores().await;
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
        let store = crate::users::store();
        store.add_user("guesty").await.unwrap();

        let home = tempfile::tempdir().unwrap();
        let admin_ws = crate::workspace::test_ws_named(
            home.path().to_str().unwrap(),
            &crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        );
        let send = SendTool::admin(Role::Assistant);
        let guest_target = crate::address::AgentAddress::assistant("guesty").id();
        let mut guest_spy = Spy::register(&guest_target);
        // The sender's own conversation: the handover must never reach it.
        let mut sender_spy = Spy::register(
            &crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id(),
        );
        let pending_before: std::collections::HashSet<String> =
            crate::jobs::list_pending_jobs(&crate::session::store().conn)
                .await
                .unwrap()
                .into_iter()
                .map(|row| row.id)
                .collect();

        let ack = dispatch(
            &send,
            &admin_ws,
            json!({
                "addressee": "guest",
                "name": "guesty",
                "message": "please water the plants [FILE:/etc/passwd]",
            }),
        )
        .await
        .expect("the owner's assistant reaches a guest's");
        assert!(ack.contains("guesty") && ack.contains("one-way"), "{ack}");

        let job = guest_spy.next_job().await;
        assert_eq!(
            job.kind,
            crate::agent::message_router::MessageKind::GuestMessage
        );
        assert_eq!(job.role, Role::Assistant);
        assert_eq!(job.user_name, "guesty");
        assert_eq!(
            job.workspace_name,
            crate::users::personal_workspace_name("guesty")
        );
        assert_eq!(job.channel, "gui");
        assert!(
            job.originating_workspace.is_none(),
            "no root of the sender's rides along"
        );
        assert!(
            job.content.contains("<owner-assistant-message")
                && job.content.contains("one-way=")
                && job
                    .content
                    .contains("please water the plants [FILE:/etc/passwd]"),
            "the sender is marked by the wrapper, and the body is delivered verbatim: {}",
            job.content
        );

        // Durable before the call's own acknowledgement: a restart replays it.
        let pending = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .unwrap();
        assert!(
            pending.iter().any(|row| {
                row.target_agent_id == guest_target && row.envelope.contains("water the plants")
            }),
            "the handover must be durable"
        );

        // The command line drives the same tool.
        let ack = dispatch_command_line(
            &send,
            &admin_ws,
            json!({ "addressee": "guest", "name": "guesty", "message": "and the mail" }),
        )
        .await
        .expect("the command line reaches a guest's assistant");
        assert!(ack.contains("guesty"), "{ack}");
        let job = guest_spy.report("and the mail").await;
        assert_eq!(
            job.kind,
            crate::agent::message_router::MessageKind::GuestMessage
        );

        // One-way: nothing arrives in the sender's own conversation.
        sender_spy.assert_nothing_routed();

        // The owner's own account is the assistant messaging itself.
        let err = dispatch(
            &send,
            &admin_ws,
            json!({ "addressee": "guest", "name": crate::users::ADMIN_USER_NAME, "message": "hi" }),
        )
        .await
        .expect_err("the admin's own account is refused")
        .to_string();
        assert!(err.contains("your own account"), "{err}");
        // A name no account holds is refused naming it.
        let err = dispatch(
            &send,
            &admin_ws,
            json!({ "addressee": "guest", "name": "nobody_here", "message": "hi" }),
        )
        .await
        .expect_err("an unknown account is refused")
        .to_string();
        assert!(err.contains("nobody_here"), "{err}");
        // Leave the shared store as the test found it: only the rows this test created.
        let after = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .unwrap();
        for row in after {
            if !pending_before.contains(&row.id) {
                crate::jobs::delete_pending_job(&crate::session::store().conn, &row.id)
                    .await
                    .expect("delete this test's own envelope");
            }
        }
    }

    /// A chain belongs to the owner's Assistant and its command-line twin.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_chain_belongs_to_the_owner_assistant_alone() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("send_chain_gate")
                .to_string_lossy(),
            "send_chain_gate_ws",
        )
        .await;
        let next = json!({"addressee": "worker"});

        // The Engineer's worker-only instance has no such argument.
        let err = dispatch(
            &SendTool::engineer(),
            &ws,
            json!({"message": "x", "addressee": "worker", "for": next}),
        )
        .await
        .expect_err("the Engineer refuses `for`")
        .to_string();
        assert!(err.contains("is not an argument"), "{err}");
        assert!(
            !err.contains("chain") && !err.contains("step"),
            "the refusal does not describe the argument: {err}"
        );
        // A custom role holding a grant likewise.
        let err = dispatch(
            &SendTool::granted(&[Addressee::Worker]),
            &ws,
            json!({"message": "x", "addressee": "worker", "for": next}),
        )
        .await
        .expect_err("a granted role refuses `for`")
        .to_string();
        assert!(err.contains("is not an argument"), "{err}");

        // No chain starts with an address that cannot be a step.
        for (addressee, extra) in [
            ("guest", json!({"name": "someone"})),
            ("manager", json!({"place": &ws.name})),
        ] {
            let mut args = json!({"message": "x", "addressee": addressee, "for": next});
            for (key, value) in extra.as_object().expect("object") {
                args[key] = value.clone();
            }
            let err = dispatch(&SendTool::admin(Role::Assistant), &ws, args)
                .await
                .expect_err("a chain cannot start there")
                .to_string();
            assert!(err.contains("cannot"), "{addressee}: {err}");
        }

        // The command line may name the owner's own assistant.
        let err = dispatch_command_line(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({"message": "x", "addressee": "assistant", "for": next}),
        )
        .await
        .expect_err("the assistant cannot start a chain")
        .to_string();
        assert!(err.contains("cannot"), "{err}");

        // The command line's unnamed address is the owner's assistant, never a step.
        let err = dispatch_command_line(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({"message": "x", "for": next}),
        )
        .await
        .expect_err("an unnamed address cannot start a chain")
        .to_string();
        assert!(err.contains("explicit"), "{err}");

        // A step that names no such role is refused whole, before anything runs.
        let err = dispatch(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({
                "message": "x",
                "addressee": "worker",
                "for": {"addressee": "role", "name": "no_such_role_anywhere"},
            }),
        )
        .await
        .expect_err("an unknown role is refused whole")
        .to_string();
        assert!(err.contains("no_such_role_anywhere"), "{err}");

        // `extract` belongs to the same holders.
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        for tool in [
            SendTool::engineer(),
            SendTool::granted(&[Addressee::Worker]),
        ] {
            let err = dispatch(
                &tool,
                &ws,
                json!({"message": "x", "addressee": "worker", "extract": schema}),
            )
            .await
            .expect_err("only the owner's Assistant takes a schema")
            .to_string();
            assert!(err.contains("is not an argument"), "{err}");
            for undescribed in ["schema", "JSON", "answer", "chain"] {
                assert!(
                    !err.contains(undescribed),
                    "the refusal does not describe the argument: {err}"
                );
            }
        }
        // The addresses that return no answer refuse a schema whole, on either path.
        let guest =
            json!({"message": "x", "addressee": "guest", "name": "someone", "extract": schema});
        let err = dispatch(&SendTool::admin(Role::Assistant), &ws, guest.clone())
            .await
            .expect_err("a guest returns no answer to shape")
            .to_string();
        assert!(
            err.contains("`extract`") && err.contains("`guest`"),
            "{err}"
        );
        let err = dispatch_command_line(&SendTool::admin(Role::Assistant), &ws, guest)
            .await
            .expect_err("a guest returns no answer to shape")
            .to_string();
        assert!(
            err.contains("`extract`") && err.contains("`guest`"),
            "{err}"
        );
        let err = dispatch_command_line(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({"message": "x", "addressee": "assistant", "extract": schema}),
        )
        .await
        .expect_err("the owner's own assistant returns no answer to shape")
        .to_string();
        assert!(
            err.contains("`extract`") && err.contains("`assistant`"),
            "{err}"
        );
        // The command line's unnamed address is that assistant.
        let err = dispatch_command_line(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({"message": "x", "extract": schema}),
        )
        .await
        .expect_err("an unnamed address returns no answer to shape")
        .to_string();
        assert!(
            err.contains("explicit") && err.contains("`extract`"),
            "{err}"
        );
    }

    /// A schema is refused by an address that returns no answer.
    #[tokio::test]
    async fn a_guest_address_refuses_a_schema_even_for_the_holder_that_has_it() {
        let ws = crate::workspace::test_ws("send_schema_guest");
        let err = dispatch(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({
                "message": "x",
                "addressee": "guest",
                "name": "no_such_account_anywhere",
                "extract": {"type": "object", "properties": {"a": {"type": "string"}}},
            }),
        )
        .await
        .expect_err("a guest returns no answer to shape")
        .to_string();
        assert!(
            err.contains("`extract`") && err.contains("`guest`"),
            "{err}"
        );
        assert!(
            !err.contains("no_such_account_anywhere"),
            "the schema is refused before the account is even looked up: {err}"
        );
    }

    /// A schema that cannot be enforced is refused whole, before anything runs.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_malformed_schema_is_refused_before_anything_runs() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("send_schema_refused")
                .to_string_lossy(),
            "send_schema_refused_ws",
        )
        .await;
        let conn = &crate::session::store().conn;
        let pending = || async {
            let mut ids: Vec<String> = crate::jobs::list_pending_jobs(conn)
                .await
                .expect("list pending")
                .into_iter()
                .map(|row| row.id)
                .collect();
            ids.sort();
            ids
        };
        let before = pending().await;
        let oversized = format!(
            "{{\"type\":\"string\",\"description\":\"{}\"}}",
            "x".repeat(crate::extract::MAX_TEXT_BYTES)
        );
        for bad in [
            // A keyword this product cannot enforce is refused rather than silently ignored.
            json!({"type": "object", "allOf": []}),
            json!(""),
            json!("not json at all"),
            json!(oversized),
        ] {
            let err = dispatch(
                &SendTool::admin(Role::Assistant),
                &ws,
                json!({"message": "x", "addressee": "worker", "extract": bad}),
            )
            .await
            .expect_err("a schema that cannot be enforced is refused whole")
            .to_string();
            assert!(err.contains("extract"), "{bad}: {err}");
        }
        assert_eq!(before, pending().await, "nothing was dispatched or queued");
    }

    /// A chain whose step would inherit a folder it cannot work in is refused whole, naming both.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_step_that_would_inherit_a_folder_it_cannot_work_in_refuses_the_call() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("send_chain_refused")
                .to_string_lossy(),
            "send_chain_refused_ws",
        )
        .await;
        let managed_dir = crate::util::test::test_root().join("send_chain_refused_project");
        std::fs::create_dir_all(&managed_dir).unwrap();
        let managed = crate::util::test::create_test_workspace(
            &crate::stored_workspace_path(&managed_dir).to_string_lossy(),
            "send_chain_refused_project",
        )
        .await;
        crate::custom_role::create(
            "folder_role",
            "you write",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();
        let conn = &crate::session::store().conn;
        let pending = || async {
            let mut ids: Vec<String> = crate::jobs::list_pending_jobs(conn)
                .await
                .expect("list pending")
                .into_iter()
                .map(|row| row.id)
                .collect();
            ids.sort();
            ids
        };
        let before = pending().await;

        // A role may be pointed at a managed workspace.
        let err = dispatch(
            &SendTool::admin(Role::Assistant),
            &ws,
            json!({
                "message": "write it, then polish it",
                "addressee": "role",
                "name": "folder_role",
                "place": &managed.name,
                "for": {"addressee": "worker"},
            }),
        )
        .await
        .expect_err("a worker cannot inherit a managed workspace")
        .to_string();
        assert!(err.starts_with("usage:"), "{err}");
        assert!(err.contains("step 2 of 2"), "the step is named: {err}");
        assert!(
            err.contains(&managed.name),
            "the folder it would inherit is named: {err}"
        );
        assert!(err.contains("hint:"), "{err}");
        assert_eq!(before, pending().await, "nothing was dispatched or queued");
    }
}
