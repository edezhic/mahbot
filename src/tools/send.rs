//! The `agents send` action: one message handed to one addressee, a run, or a chain.
//!
//! One vocabulary and one row: a send resolves its addressee to a conversation (creating it when
//! absent), inserts one `messages` row addressed to it, and returns the row id. `analysis`
//! starts a `run` conversation instead and places the run's top-level row with `work.analysis`;
//! `for` starts a `chain` conversation whose top-level row carries the plan in `work.chain`.
//!
//! The addressees are exactly the four addressable conversations: `assistant`, `branch`, `manager`
//! and `role`. `stage`, `run`, `chain` and `stage-slot` are not addressable by name.

use anyhow::Result;
use serde_json::{Map, Value, json};

use crate::Workspace;
use crate::agent::chain_engine::{ChainPlan, ChainStep};
use crate::agent_messages::{self, NewMessage};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::targets::{self, Target};
use crate::util::json::{get_opt_bool, get_opt_str_strict};

/// The message text of a `send` (and of a `send` chain or analysis run).
pub(crate) const MESSAGE_ARG: &str = "message";
/// Who receives a `send`: `assistant`, `branch`, `manager` or `role`.
pub(crate) const ADDRESSEE_ARG: &str = "addressee";
/// The branch of a `branch` or `role` send, or of a chain step.
pub(crate) const BRANCH_ARG: &str = "branch";
/// The account of an `assistant` send, or the custom role of a `role` send.
pub(crate) const NAME_ARG: &str = "name";
/// The folder the work runs in.
pub(crate) const WORKSPACE_ARG: &str = "workspace";
/// The analysis mode of a run: `quick` or `deep`.
pub(crate) const ANALYSIS_ARG: &str = "analysis";
/// Whether the sender awaits an answer (default true).
pub(crate) const IS_REQUEST_ARG: &str = "is_request";
/// The chain of steps after this call.
pub(crate) const FOR_ARG: &str = "for";
/// The JSON schema the answer must match.
pub(crate) const EXTRACT_ARG: &str = "extract";
/// Internal: set by a parent, refused on a top-level call.
pub(crate) const STEP_ARG: &str = "step";
/// `stop` / `result`: the branch or role name.
pub(crate) const AGENT_ARG: &str = "agent";
/// `stop` / `result`: the message row id.
pub(crate) const JOB_ID_ARG: &str = "job_id";

/// The longest chain, the call itself included.
pub(crate) const MAX_CHAIN_STEPS: usize = 10;

/// One of the four addressable conversations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Addressee {
    /// An account's own Assistant (`name` = the account, empty = the caller's).
    Assistant,
    /// A worker branch, named by `branch` or generated.
    Branch,
    /// A managed workspace's Manager, named by `workspace`.
    Manager,
    /// A custom role (`name`), optionally its named `branch`.
    Role,
}

impl Addressee {
    /// Every addressee, in interface order.
    pub(crate) const OFFERED: [Self; 4] =
        [Self::Assistant, Self::Branch, Self::Manager, Self::Role];

    /// The wire spellings, in interface order.
    pub(crate) const STRS: [&'static str; 4] = ["assistant", "branch", "manager", "role"];

    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Assistant => "assistant",
            Self::Branch => "branch",
            Self::Manager => "manager",
            Self::Role => "role",
        }
    }

    #[must_use]
    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::OFFERED
            .into_iter()
            .find(|addressee| addressee.as_str() == value)
    }
}

/// The command-line surface of the addressee set, generated from the one table so the prose
/// cannot drift from the vocabulary.
pub(crate) const ADDRESSEE_FLAG_HELP: &str = "Who receives it: 'assistant' (your own assistant, \
     or another account's assistant named by --name), 'branch' (a worker branch named by --branch \
     or generated), 'manager' (a managed workspace's Manager, named by --workspace), or 'role' (a \
     custom role named by --name, optionally its own --branch). An argument the chosen address does \
     not take is refused rather than ignored";

/// The mode of an `analysis` run.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Analysis {
    Quick,
    Deep,
}

impl Analysis {
    /// Every analysis mode, in interface order.
    pub(crate) const ALL: [Self; 2] = [Self::Quick, Self::Deep];

    /// The wire spellings, in interface order.
    pub(crate) const STRS: [&'static str; 2] = ["quick", "deep"];

    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Deep => "deep",
        }
    }

    #[must_use]
    pub(crate) fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|analysis| analysis.as_str() == value)
    }
}

/// What one holder may send to and run.
#[derive(Clone, Debug)]
pub(crate) struct SendPolicy {
    pub addressees: Vec<Addressee>,
    pub analyses: Vec<Analysis>,
    /// The owner's Assistant and its command-line twin: `for`, `extract` and `assistant` are theirs.
    pub owner_surface: bool,
    /// Account-level reach restrictions, `None` for the admin, built-in roles and custom roles.
    pub account: Option<AccountScope>,
}

/// An account Assistant's granted send reach, enforced at execution against the same kinds the
/// schema was built from.
#[derive(Clone, Debug, Default)]
pub(crate) struct AccountScope {
    /// `send:admin` — the admin assistant alone.
    pub admin_assistant: bool,
    /// `send:own` — the account's own assistant, branches, analyses, and stop/result over them.
    pub own: bool,
    /// `send:role:<name>` — the custom roles assigned to this account.
    pub roles: Vec<String>,
}

impl AccountScope {
    /// A `role` send reaches only the custom roles assigned to this account.
    fn ensure_role(&self, role: &str) -> Result<()> {
        anyhow::ensure!(
            self.roles.iter().any(|assigned| assigned == role),
            "usage: this account may not address custom role `{role}` — its assigned roles are {}",
            if self.roles.is_empty() {
                "none".to_string()
            } else {
                self.roles.join(", ")
            }
        );
        Ok(())
    }

    /// Resolve an `assistant` send: the admin assistant with `send:admin`, the account's own with
    /// `send:own`, and nothing else.
    async fn assistant_target(&self, requested: Option<&str>, caller: &Caller) -> Result<String> {
        let target = match requested {
            Some(name) if name == crate::users::ADMIN_USER_NAME && self.admin_assistant => {
                name.to_string()
            }
            Some(name) if name == caller.account && self.own => name.to_string(),
            None if self.own => caller.account.clone(),
            None if self.admin_assistant => crate::users::ADMIN_USER_NAME.to_string(),
            Some(name) => anyhow::bail!(
                "usage: this account's assistant may not address the assistant of `{name}` — it \
                 reaches {}",
                self.assistant_reach()
            ),
            None => anyhow::bail!(
                "usage: this account's assistant may not address an assistant — it holds no \
                 assistant reach"
            ),
        };
        verified_account(&target).await
    }

    fn assistant_reach(&self) -> String {
        let mut allowed = Vec::new();
        if self.admin_assistant {
            allowed.push("the admin assistant (`admin`)".to_string());
        }
        if self.own {
            allowed.push("its own account".to_string());
        }
        if allowed.is_empty() {
            "no assistant".to_string()
        } else {
            allowed.join(", ")
        }
    }
}

/// One parsed `agents send` call.
#[derive(Clone, Debug)]
pub(crate) struct SendRequest {
    pub addressee: Option<Addressee>,
    pub branch: Option<String>,
    pub name: Option<String>,
    pub workspace: Option<String>,
    pub message: String,
    pub extract: Option<Value>,
    /// The nested `for` steps after the call itself.
    pub chain: Vec<ChainStep>,
    pub analysis: Option<Analysis>,
    pub is_request: bool,
}

/// The caller of a tool: the conversation it runs in, the sender its row carries and its account.
#[derive(Clone, Debug)]
pub(crate) struct Caller {
    pub conversation: Option<Conversation>,
    pub sender: String,
    pub account: String,
}

/// Read the caller: the tool's conversation, or the command line's `user:<admin>` sender.
#[must_use]
pub(crate) fn caller() -> Caller {
    if let Some(conv) = crate::agent::tool_conversation() {
        let account = if conv.account.is_empty() {
            crate::agent::tool_user_name()
        } else {
            conv.account.clone()
        };
        Caller {
            sender: conv.id.clone(),
            conversation: Some(conv),
            account,
        }
    } else {
        let user = crate::agent::tool_user_name();
        let user = if user.is_empty() {
            crate::users::ADMIN_USER_NAME.to_string()
        } else {
            user
        };
        Caller {
            conversation: None,
            sender: agent_messages::user_sender(&user),
            account: user,
        }
    }
}

/// The workspace address stored on conversations and rows: a managed workspace's name, a personal
/// key, or a directory's canonical path.
#[must_use]
pub(crate) fn workspace_address(ws: &Workspace) -> String {
    if ws.name.starts_with("dir-") {
        ws.path.clone()
    } else {
        ws.name.clone()
    }
}

fn opt_text(args: &Value, key: &str) -> Result<Option<String>> {
    match get_opt_str_strict(args, key)? {
        None => Ok(None),
        Some(raw) => {
            let trimmed = raw.trim();
            Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
        }
    }
}

/// Parse and validate one `send` call whole, before anything runs.
#[expect(clippy::too_many_lines)] // one call's whole argument validation
pub(crate) fn parse_request(args: &Value, owner_surface: bool) -> Result<SendRequest> {
    let message = super::get_message(args)?.to_string();
    if args.get(STEP_ARG).is_some_and(|value| !value.is_null()) {
        anyhow::bail!("usage: `{STEP_ARG}` is set by a parent chain, not by a top-level call");
    }
    for key in [AGENT_ARG, JOB_ID_ARG] {
        if args.get(key).is_some_and(|value| !value.is_null()) {
            anyhow::bail!("usage: `{key}` is not an argument of `send`");
        }
    }
    let addressee_raw = get_opt_str_strict(args, ADDRESSEE_ARG)?;
    let analysis_raw = get_opt_str_strict(args, ANALYSIS_ARG)?;
    let addressee = addressee_raw
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
        .map(|raw| {
            Addressee::parse(raw).ok_or_else(|| {
                anyhow::anyhow!(
                    "usage: `{ADDRESSEE_ARG}` must be one of {} — got \"{raw}\"",
                    Addressee::STRS.join(", ")
                )
            })
        })
        .transpose()?;
    let analysis = analysis_raw
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
        .map(|raw| {
            Analysis::parse(raw).ok_or_else(|| {
                anyhow::anyhow!(
                    "usage: `{ANALYSIS_ARG}` must be one of {} — got \"{raw}\"",
                    Analysis::STRS.join(", ")
                )
            })
        })
        .transpose()?;
    let branch = opt_text(args, BRANCH_ARG)?;
    let name = opt_text(args, NAME_ARG)?;
    let workspace = opt_text(args, WORKSPACE_ARG)?;
    let is_request_given = args
        .get(IS_REQUEST_ARG)
        .is_some_and(|value| !value.is_null());
    let is_request = get_opt_bool(args, IS_REQUEST_ARG)?.unwrap_or(true);
    let has_for = args.get(FOR_ARG).is_some_and(|value| !value.is_null());
    let has_extract = args.get(EXTRACT_ARG).is_some_and(|value| !value.is_null());

    if has_for || has_extract {
        let arg = if has_for { FOR_ARG } else { EXTRACT_ARG };
        anyhow::ensure!(
            owner_surface,
            "usage: `{arg}` is not an argument of this tool"
        );
    }

    if let Some(analysis) = analysis {
        if addressee.is_some() {
            anyhow::bail!("usage: `{ADDRESSEE_ARG}` is not an argument of an `{ANALYSIS_ARG}` run");
        }
        for (key, given) in [
            (BRANCH_ARG, branch.is_some()),
            (NAME_ARG, name.is_some()),
            (FOR_ARG, has_for),
            (EXTRACT_ARG, has_extract),
            (IS_REQUEST_ARG, is_request_given),
        ] {
            if given {
                anyhow::bail!("usage: `{key}` is not an argument of an `{ANALYSIS_ARG}` run");
            }
        }
        if analysis == Analysis::Deep && workspace.is_some() {
            anyhow::bail!(
                "usage: a `deep` analysis refuses `{WORKSPACE_ARG}` — only `quick` may run in \
                 another folder"
            );
        }
        return Ok(SendRequest {
            addressee: None,
            branch: None,
            name: None,
            workspace,
            message,
            extract: None,
            chain: Vec::new(),
            analysis: Some(analysis),
            is_request: true,
        });
    }

    let Some(addressee) = addressee else {
        anyhow::bail!("usage: `send` needs `{ADDRESSEE_ARG}` or `{ANALYSIS_ARG}`");
    };
    let unused = |arg: &str, given: bool| -> Result<()> {
        if given {
            anyhow::bail!(
                "usage: `{arg}` is not an argument of the `{}` address",
                addressee.as_str()
            );
        }
        Ok(())
    };
    match addressee {
        Addressee::Assistant => {
            unused(BRANCH_ARG, branch.is_some())?;
            unused(WORKSPACE_ARG, workspace.is_some())?;
            unused(FOR_ARG, has_for)?;
            unused(EXTRACT_ARG, has_extract)?;
        }
        Addressee::Branch => {
            unused(NAME_ARG, name.is_some())?;
        }
        Addressee::Manager => {
            unused(BRANCH_ARG, branch.is_some())?;
            unused(NAME_ARG, name.is_some())?;
        }
        Addressee::Role => {
            anyhow::ensure!(
                name.is_some(),
                "usage: a `role` address needs `{NAME_ARG}` — the custom role's name"
            );
        }
    }
    if has_for && is_request_given && !is_request {
        anyhow::bail!(
            "usage: `{FOR_ARG}` builds a chain and always awaits an answer — `{IS_REQUEST_ARG}` \
             cannot be false"
        );
    }
    let extract = match args.get(EXTRACT_ARG).filter(|value| !value.is_null()) {
        Some(raw) => {
            let extract = crate::extract::Extract::from_arg(raw)?;
            Some(serde_json::to_value(&extract)?)
        }
        None => None,
    };
    let chain = match args.get(FOR_ARG).filter(|value| !value.is_null()) {
        Some(raw) => parse_chain(raw)?,
        None => Vec::new(),
    };
    Ok(SendRequest {
        addressee: Some(addressee),
        branch,
        name,
        workspace,
        message,
        extract,
        chain,
        analysis: None,
        is_request,
    })
}

/// Read `for` into the steps after the call. The call itself is step one, so ten steps is nine
/// nested.
pub(crate) fn parse_chain(value: &Value) -> Result<Vec<ChainStep>> {
    let mut steps = Vec::new();
    let mut level = value.clone();
    loop {
        let object = as_object(&level)?;
        steps.push(step_from(&object)?);
        if steps.len() + 1 > MAX_CHAIN_STEPS {
            anyhow::bail!(
                "usage: a chain is at most {MAX_CHAIN_STEPS} steps — the call itself is step one, \
                 so `{FOR_ARG}` may nest at most {} deep",
                MAX_CHAIN_STEPS - 1
            );
        }
        match object.get(FOR_ARG) {
            None | Some(Value::Null) => return Ok(steps),
            Some(next) => level = next.clone(),
        }
    }
}

const CHAIN_KEYS: [&str; 6] = [
    ADDRESSEE_ARG,
    BRANCH_ARG,
    NAME_ARG,
    WORKSPACE_ARG,
    EXTRACT_ARG,
    FOR_ARG,
];

fn as_object(value: &Value) -> Result<Map<String, Value>> {
    let object = match value {
        Value::Object(map) => Some(map.clone()),
        // The command line carries the value as one flag: JSON text is the same value.
        Value::String(text) => serde_json::from_str(text).ok(),
        _ => None,
    };
    object.ok_or_else(|| {
        anyhow::anyhow!(
            "usage: `{FOR_ARG}` must be a JSON object with an `{ADDRESSEE_ARG}` and, when that \
             addressee needs them, `{BRANCH_ARG}`, `{NAME_ARG}` or `{WORKSPACE_ARG}`"
        )
    })
}

fn step_from(object: &Map<String, Value>) -> Result<ChainStep> {
    for key in object.keys() {
        if !CHAIN_KEYS.contains(&key.as_str()) {
            anyhow::bail!(
                "usage: `{FOR_ARG}` has no `{key}` — a step names an `{ADDRESSEE_ARG}` and, when \
                 that addressee needs them, its `{BRANCH_ARG}`, `{NAME_ARG}` or `{WORKSPACE_ARG}`, \
                 plus its own `{FOR_ARG}` and `{EXTRACT_ARG}`"
            );
        }
    }
    let raw = object
        .get(ADDRESSEE_ARG)
        .and_then(Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "usage: every `{FOR_ARG}` step needs an `{ADDRESSEE_ARG}` — `branch`, `manager` \
                 or `role`"
            )
        })?;
    let addressee = Addressee::parse(raw.trim()).ok_or_else(|| {
        anyhow::anyhow!(
            "usage: `{raw}` is not an address — a chain step is `branch`, `manager` or `role`"
        )
    })?;
    anyhow::ensure!(
        addressee != Addressee::Assistant,
        "usage: `assistant` cannot be a chain step — it is the conversation the chain answers to"
    );
    let text = |key: &str| -> Result<Option<String>> {
        match object.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(value)) if value.trim().is_empty() => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.trim().to_string())),
            Some(_) => anyhow::bail!("usage: `{key}` of a chain step must be a string"),
        }
    };
    let branch = text(BRANCH_ARG)?;
    let name = text(NAME_ARG)?;
    let workspace = text(WORKSPACE_ARG)?;
    let extract = match object.get(EXTRACT_ARG).filter(|value| !value.is_null()) {
        Some(raw) => Some(serde_json::to_value(crate::extract::Extract::from_arg(
            raw,
        )?)?),
        None => None,
    };
    match addressee {
        Addressee::Branch => {
            anyhow::ensure!(
                name.is_none(),
                "usage: `{NAME_ARG}` is not an argument of the `branch` address"
            );
        }
        Addressee::Manager => {
            anyhow::ensure!(
                branch.is_none(),
                "usage: `{BRANCH_ARG}` is not an argument of the `manager` address"
            );
            anyhow::ensure!(
                name.is_none(),
                "usage: `{NAME_ARG}` is not an argument of the `manager` address"
            );
        }
        Addressee::Role => {
            anyhow::ensure!(
                name.is_some(),
                "usage: a `role` chain step needs `{NAME_ARG}`"
            );
        }
        Addressee::Assistant => unreachable!("refused above"),
    }
    Ok(ChainStep {
        addressee: addressee.as_str().to_string(),
        branch,
        name,
        workspace,
        extract,
        generated: false,
    })
}

/// Run one `send`: the analysis run, the chain, or the single row.
pub(crate) async fn execute(
    policy: &SendPolicy,
    req: &SendRequest,
    ws: &Workspace,
) -> Result<String> {
    let caller = caller();
    if let Some(analysis) = req.analysis {
        anyhow::ensure!(
            policy.analyses.contains(&analysis),
            "usage: this holder may not run a `{}` analysis — it holds {}",
            analysis.as_str(),
            if policy.analyses.is_empty() {
                "none".to_string()
            } else {
                policy
                    .analyses
                    .iter()
                    .map(|analysis| analysis.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        return execute_analysis(req, analysis, &caller, ws).await;
    }
    let addressee = req.addressee.ok_or_else(|| {
        anyhow::anyhow!("usage: `send` needs `{ADDRESSEE_ARG}` or `{ANALYSIS_ARG}`")
    })?;
    anyhow::ensure!(
        policy.addressees.contains(&addressee),
        "usage: this holder may not send to `{}` — it holds {}",
        addressee.as_str(),
        if policy.addressees.is_empty() {
            "no send address".to_string()
        } else {
            policy
                .addressees
                .iter()
                .map(|addressee| addressee.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    execute_addressed(req, addressee, &caller, ws, policy).await
}

async fn execute_analysis(
    req: &SendRequest,
    analysis: Analysis,
    caller: &Caller,
    ws: &Workspace,
) -> Result<String> {
    let resolved = analysis_workspace(req.workspace.as_deref(), ws).await?;
    let workspace = workspace_address(&resolved);
    let role = run_role(caller);
    let channel = crate::agent::tool_channel();
    let account = caller.account.clone();
    let sender = caller.sender.clone();
    let message = req.message.clone();
    let (run_id, id) = crate::db::write_tx(&crate::session::store().conn, move |tx| {
        let workspace = workspace.clone();
        let role = role.clone();
        let channel = channel.clone();
        let account = account.clone();
        let sender = sender.clone();
        let message = message.clone();
        Box::pin(async move {
            let run = conversations::create_tx(
                tx,
                &NewConversation::new(Kind::Run)
                    .role(role)
                    .workspace(workspace.clone())
                    .account(account.clone()),
            )
            .await?;
            // Only a deep analysis has a run folder; a quick one runs in place.
            let exec_dir = (analysis == Analysis::Deep)
                .then(|| crate::run_folders::run_root_path(&run.id))
                .map(|path| path.display().to_string());
            let work = crate::agent::run_engine::run_work(analysis.as_str(), exec_dir.as_deref());
            let msg = NewMessage::new(run.id.clone(), sender, message)
                .request(true)
                .workspace(workspace)
                .account(account)
                .channel(channel)
                .work(Some(work));
            let id = agent_messages::insert_tx(tx, &msg)
                .await?
                .ok_or_else(|| anyhow::anyhow!("the analysis run row was not recorded"))?;
            Ok((run.id, id))
        })
    })
    .await?;
    crate::agent_messages::wake(&run_id);
    Ok(format!(
        "Started a {} analysis run — run id {run_id}, message id {id}.",
        analysis.as_str()
    ))
}

/// The role a run row records: the caller conversation's role name, `assistant` on the command
/// line.
fn run_role(caller: &Caller) -> String {
    match &caller.conversation {
        Some(conv) if !conv.role.is_empty() => conv.role.clone(),
        Some(conv) => conv.role().map_or_else(
            || conv.kind.as_str().to_string(),
            |role| role.as_str().to_string(),
        ),
        None => "assistant".to_string(),
    }
}

async fn execute_addressed(
    req: &SendRequest,
    addressee: Addressee,
    caller: &Caller,
    ws: &Workspace,
    policy: &SendPolicy,
) -> Result<String> {
    let channel = crate::agent::tool_channel();
    let (target, generated_branch) = resolve_target(req, addressee, caller, ws, policy).await?;
    // A chain replaces the per-addressee acknowledgement.
    if !req.chain.is_empty() {
        return start_chain(req, &target, caller, ws, &channel).await;
    }
    let workspace = target_workspace(&target);
    let work = req
        .extract
        .clone()
        .map(|schema| json!({ "schema": schema }));
    let msg = NewMessage::new(String::new(), caller.sender.clone(), req.message.clone())
        .request(req.is_request)
        .workspace(workspace)
        .channel(channel)
        .work(work);
    let (id, description) = if generated_branch {
        // A generated branch name is redrawn when the shared branch namespace rejects it.
        let (conversation, id) = targets::send_generated_branch(target, msg).await?;
        let id = id.ok_or_else(|| anyhow::anyhow!("the message row was not recorded"))?;
        (id, format!("branch `{}`", conversation.name))
    } else {
        let description = describe_target(&target);
        (place_row(target, msg).await?, description)
    };
    Ok(format!("Sent to {description} — message id {id}."))
}

async fn resolve_target(
    req: &SendRequest,
    addressee: Addressee,
    caller: &Caller,
    ws: &Workspace,
    policy: &SendPolicy,
) -> Result<(Target, bool)> {
    match addressee {
        Addressee::Assistant => Ok((
            Target::Assistant {
                account: resolve_assistant_account(req, caller, policy).await?,
            },
            false,
        )),
        Addressee::Branch => resolve_branch(req, caller, ws).await,
        Addressee::Manager => Ok((resolve_manager(req, caller, ws).await?, false)),
        Addressee::Role => Ok((resolve_role(req, caller, ws, policy).await?, false)),
    }
}

async fn resolve_branch(
    req: &SendRequest,
    caller: &Caller,
    ws: &Workspace,
) -> Result<(Target, bool)> {
    let generated = req.branch.is_none();
    let branch = req
        .branch
        .clone()
        .unwrap_or_else(targets::generated_branch_name);
    let resolved = branch_workspace(req.workspace.as_deref(), ws).await?;
    Ok((
        Target::Branch {
            branch,
            workspace: workspace_address(&resolved),
            account: caller.account.clone(),
            generated,
        },
        generated,
    ))
}

async fn resolve_manager(req: &SendRequest, caller: &Caller, ws: &Workspace) -> Result<Target> {
    ensure_manager_addressee(caller).await?;
    let resolved = manager_workspace(req.workspace.as_deref(), ws).await?;
    Ok(Target::Manager {
        workspace: workspace_address(&resolved),
    })
}

async fn resolve_role(
    req: &SendRequest,
    caller: &Caller,
    ws: &Workspace,
    policy: &SendPolicy,
) -> Result<Target> {
    let role = req
        .name
        .clone()
        .ok_or_else(|| anyhow::anyhow!("usage: a `role` address needs `{NAME_ARG}`"))?;
    if let Some(scope) = &policy.account {
        scope.ensure_role(&role)?;
    }
    anyhow::ensure!(
        crate::custom_role::get(&role).await?.is_some(),
        "usage: no custom role named `{role}`"
    );
    let resolved = branch_workspace(req.workspace.as_deref(), ws).await?;
    Ok(Target::Role {
        role,
        branch: req.branch.clone(),
        workspace: workspace_address(&resolved),
        account: caller.account.clone(),
    })
}

/// Resolve the account whose assistant an `assistant` send addresses, enforcing each holder's
/// reach: an account Assistant only the admin assistant (with `send:admin`) or its own account
/// (with `send:own`); a custom role only accounts it is assigned to; the admin any account.
async fn resolve_assistant_account(
    req: &SendRequest,
    caller: &Caller,
    policy: &SendPolicy,
) -> Result<String> {
    let requested = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty());
    if let Some(scope) = &policy.account {
        return scope.assistant_target(requested, caller).await;
    }
    if policy.owner_surface {
        return owner_assistant_target(requested, caller).await;
    }
    role_assistant_target(caller, requested).await
}

async fn owner_assistant_target(requested: Option<&str>, caller: &Caller) -> Result<String> {
    match requested {
        Some(name) => verified_account(name).await,
        None => Ok(caller.account.clone()),
    }
}

async fn role_assistant_target(caller: &Caller, requested: Option<&str>) -> Result<String> {
    let role = caller
        .conversation
        .as_ref()
        .filter(|conv| {
            matches!(
                conv.kind,
                Kind::Role | Kind::RoleBranch | Kind::RoleRun | Kind::StageSlot
            ) && !conv.role.is_empty()
        })
        .map(|conv| conv.role.clone())
        .ok_or_else(|| anyhow::anyhow!("usage: this holder may not address an assistant"))?;
    let assigned = crate::users::accounts_assigned_role(&role).await?;
    let target = match requested {
        Some(name) => name.to_string(),
        None if assigned.contains(&caller.account) => caller.account.clone(),
        None if assigned.len() == 1 => assigned[0].clone(),
        None => anyhow::bail!(
            "usage: custom role `{role}` is assigned to {} — name the account of the assistant to \
             address with `{NAME_ARG}`",
            if assigned.is_empty() {
                "no account".to_string()
            } else {
                assigned.join(", ")
            }
        ),
    };
    anyhow::ensure!(
        assigned.contains(&target),
        "usage: custom role `{role}` may address only the assistant of an account it is assigned \
         to — `{target}` is not one"
    );
    verified_account(&target).await
}

/// The one validation every assistant target shares: a non-empty existing account name.
async fn verified_account(target: &str) -> Result<String> {
    anyhow::ensure!(
        !target.is_empty(),
        "usage: this turn has no account identity to address"
    );
    anyhow::ensure!(
        crate::users::store().user_exists(target).await?,
        "usage: no account named `{target}`"
    );
    Ok(target.to_string())
}

/// The workspace a resolved target runs in.
fn target_workspace(target: &Target) -> String {
    match target {
        Target::Assistant { account } => crate::users::personal_workspace_name(account),
        Target::Branch { workspace, .. }
        | Target::Manager { workspace }
        | Target::Role { workspace, .. } => workspace.clone(),
    }
}

fn describe_target(target: &Target) -> String {
    match target {
        Target::Assistant { account } => format!("the assistant of `{account}`"),
        Target::Branch { branch, .. } => format!("branch `{branch}`"),
        Target::Manager { workspace } => format!("the Manager of `{workspace}`"),
        Target::Role { role, branch, .. } => match branch {
            Some(branch) => format!("custom role `{role}` branch `{branch}`"),
            None => format!("custom role `{role}`"),
        },
    }
}

async fn place_row(target: Target, msg: NewMessage) -> Result<i64> {
    let (_, id) = targets::send(target, msg).await?;
    id.ok_or_else(|| anyhow::anyhow!("the message row was not recorded"))
}

async fn start_chain(
    req: &SendRequest,
    target: &Target,
    caller: &Caller,
    ws: &Workspace,
    channel: &str,
) -> Result<String> {
    anyhow::ensure!(
        req.is_request,
        "usage: `{FOR_ARG}` builds a chain and always awaits an answer — `{IS_REQUEST_ARG}` \
         cannot be false"
    );
    let workspace = target_workspace(target);
    let mut steps = Vec::with_capacity(req.chain.len() + 1);
    steps.push(ChainStep {
        addressee: target.addressee_str().to_string(),
        branch: match target {
            Target::Branch { branch, .. } => Some(branch.clone()),
            Target::Role { branch, .. } => branch.clone(),
            Target::Assistant { .. } | Target::Manager { .. } => None,
        },
        name: match target {
            Target::Role { role, .. } => Some(role.clone()),
            Target::Assistant { account } => Some(account.clone()),
            Target::Branch { .. } | Target::Manager { .. } => None,
        },
        workspace: Some(workspace.clone()),
        extract: req.extract.clone(),
        generated: req.branch.is_none() && matches!(target, Target::Branch { .. }),
    });
    let nested = resolve_chain_steps(req.chain.clone(), caller, ws).await?;
    steps.extend(nested);
    let plan = ChainPlan {
        task: req.message.clone(),
        user: caller.account.clone(),
        channel: channel.to_string(),
        workspace: workspace.clone(),
        steps,
        cursor: 0,
    };
    let step_count = plan.steps.len();
    let spec = NewConversation::new(Kind::Chain)
        .workspace(workspace.clone())
        .account(caller.account.clone());
    let sender = caller.sender.clone();
    let message = req.message.clone();
    let channel = channel.to_string();
    let (chain_id, id) = crate::db::write_tx(&crate::session::store().conn, move |tx| {
        let spec = spec.clone();
        let plan = plan.clone();
        let sender = sender.clone();
        let message = message.clone();
        let channel = channel.clone();
        let workspace = workspace.clone();
        Box::pin(async move {
            // A branch step with no explicit name gets a generated one now, so the plan the steps
            // are described from carries the same name every step is placed into; a name the
            // shared branch namespace already holds is redrawn.
            let mut plan = plan;
            for step in &mut plan.steps {
                if step.addressee == "branch" && step.branch.as_deref().is_none_or(str::is_empty) {
                    loop {
                        let name = targets::generated_branch_name();
                        let taken = !tx
                            .query(
                                "SELECT 1 FROM conversations WHERE name = ?1 \
                                 AND kind IN ('branch', 'role-branch') LIMIT 1",
                                crate::db::params![name.as_str()],
                            )
                            .await?
                            .is_empty();
                        if !taken {
                            step.branch = Some(name);
                            step.generated = true;
                            break;
                        }
                    }
                }
            }
            let work = json!({ "chain": plan });
            let chain = conversations::create_tx(tx, &spec).await?;
            let msg = NewMessage::new(chain.id.clone(), sender, message)
                .request(true)
                .workspace(workspace)
                .channel(channel)
                .work(Some(work));
            let id = agent_messages::insert_tx(tx, &msg)
                .await?
                .ok_or_else(|| anyhow::anyhow!("the chain row was not recorded"))?;
            Ok((chain.id, id))
        })
    })
    .await?;
    crate::agent_messages::wake(&chain_id);
    Ok(format!(
        "Started a chain of {step_count} steps — chain id {chain_id}, message id {id}."
    ))
}

async fn resolve_chain_steps(
    steps: Vec<ChainStep>,
    caller: &Caller,
    ws: &Workspace,
) -> Result<Vec<ChainStep>> {
    let mut out = Vec::with_capacity(steps.len());
    let mut needs_manager = false;
    for step in steps {
        let addressee = Addressee::parse(&step.addressee)
            .ok_or_else(|| anyhow::anyhow!("usage: `{}` is not a chain address", step.addressee))?;
        match addressee {
            Addressee::Manager => needs_manager = true,
            Addressee::Role => {
                let role = step.name.as_deref().unwrap_or_default();
                anyhow::ensure!(
                    crate::custom_role::get(role).await?.is_some(),
                    "usage: no custom role named `{role}`"
                );
            }
            Addressee::Branch => {}
            Addressee::Assistant => {
                anyhow::bail!("usage: `assistant` cannot be a chain step");
            }
        }
        let workspace = match step.workspace.as_deref() {
            None => None,
            Some(raw) => Some(match addressee {
                Addressee::Manager => workspace_address(&manager_workspace(Some(raw), ws).await?),
                _ => workspace_address(&branch_workspace(Some(raw), ws).await?),
            }),
        };
        out.push(ChainStep { workspace, ..step });
    }
    if needs_manager {
        ensure_manager_addressee(caller).await?;
    }
    Ok(out)
}

async fn managed_name_of(ws: &Workspace) -> Option<String> {
    crate::workspace::get_by_name(&ws.name)
        .await
        .ok()
        .flatten()
        .map(|ws| ws.name)
}

/// The workspace a `branch` or `role` send runs in: the named folder, or the caller's own.
async fn branch_workspace(raw: Option<&str>, caller_ws: &Workspace) -> Result<Workspace> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(caller_ws.clone());
    };
    if raw.starts_with("personal:") {
        return crate::users::resolve_workspace(raw).await?.ok_or_else(|| {
            anyhow::anyhow!("usage: `{WORKSPACE_ARG}` \"{raw}\" names no personal workspace")
        });
    }
    let caller_managed = managed_name_of(caller_ws).await;
    let allow = caller_managed.is_some().then_some(caller_ws);
    crate::tools::delegation::resolve(crate::tools::delegation::DelegationKind::Worker, raw, allow)
        .await?
        .ok_or_else(|| anyhow::anyhow!("usage: `{WORKSPACE_ARG}` is empty"))
}

/// The managed workspace a `manager` send addresses: the named folder, or the caller's own managed
/// workspace.
async fn manager_workspace(raw: Option<&str>, caller_ws: &Workspace) -> Result<Workspace> {
    if let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) {
        crate::tools::delegation::resolve_managed_workspace(raw).await
    } else {
        anyhow::ensure!(
            managed_name_of(caller_ws).await.is_some(),
            "usage: a `manager` address needs `{WORKSPACE_ARG}` — the managed workspace's name \
             or its own folder"
        );
        Ok(caller_ws.clone())
    }
}

/// The folder a `quick` analysis runs in: the named folder, or the caller's own.
async fn analysis_workspace(raw: Option<&str>, caller_ws: &Workspace) -> Result<Workspace> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(caller_ws.clone());
    };
    if raw.starts_with("personal:") {
        return crate::users::resolve_workspace(raw).await?.ok_or_else(|| {
            anyhow::anyhow!("usage: `{WORKSPACE_ARG}` \"{raw}\" names no personal workspace")
        });
    }
    let caller_managed = managed_name_of(caller_ws).await;
    let allow = caller_managed.is_some().then_some(caller_ws);
    crate::tools::delegation::resolve(
        crate::tools::delegation::DelegationKind::Analyze,
        raw,
        allow,
    )
    .await?
    .ok_or_else(|| anyhow::anyhow!("usage: `{WORKSPACE_ARG}` is empty"))
}

/// Who may address a managed workspace's Manager: the command line, the admin assistant, and a
/// custom role (or a stage-slot staffed by one) holding the `agents:send:manager` grant.
async fn ensure_manager_addressee(caller: &Caller) -> Result<()> {
    let Some(conv) = &caller.conversation else {
        return Ok(());
    };
    match conv.kind {
        Kind::Assistant => {
            anyhow::ensure!(
                crate::users::is_admin_name(&conv.account),
                "usage: a guest assistant does not address a workspace's Manager — the owner's \
                 assistant does"
            );
            Ok(())
        }
        Kind::Role | Kind::RoleBranch | Kind::RoleRun | Kind::StageSlot => {
            ensure_role_holds_manager_grant(&conv.role).await
        }
        other => anyhow::bail!(
            "usage: a {} conversation does not address a workspace's Manager — only the admin \
             assistant, the command line, or a custom role holding the `agents:send:manager` \
             grant does",
            other.as_str()
        ),
    }
}

async fn ensure_role_holds_manager_grant(role: &str) -> Result<()> {
    let Some(record) = crate::custom_role::get(role).await? else {
        anyhow::bail!(
            "usage: `{role}` is not a custom role holding the `agents:send:manager` grant"
        );
    };
    anyhow::ensure!(
        role_holds_manager_grant(&record),
        "usage: the custom role `{role}` does not hold the `agents:send:manager` grant"
    );
    Ok(())
}

/// Whether a custom role's stored tool list holds the `agents:send:manager` grant (a legacy
/// `dispatch:manager` spelling included).
#[must_use]
pub(crate) fn role_holds_manager_grant(role: &crate::custom_role::CustomRole) -> bool {
    role.tools.iter().any(|entry| {
        crate::tools::grants::parse_lossy(
            crate::tools::grants::Holder::Role,
            std::slice::from_ref(entry),
        )
        .iter()
        .any(|grant| {
            grant.tool() == Some(crate::tools::agents::NAME)
                && crate::tools::grants::held_kinds(crate::tools::grants::Holder::Role, grant)
                    .iter()
                    .any(|kind| {
                        crate::tools::agents::AgentsKind::parse(kind)
                            == Some(crate::tools::agents::AgentsKind::SendManager)
                    })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[expect(clippy::needless_pass_by_value)]
    fn req(args: Value) -> Result<SendRequest> {
        parse_request(&args, true)
    }

    #[test]
    fn a_send_needs_message_and_an_address_or_analysis() {
        assert!(req(json!({ "message": "hi" })).is_err());
        assert!(req(json!({ "addressee": "branch" })).is_err());
        assert!(req(json!({ "message": "  ", "addressee": "branch" })).is_err());
        let ok = req(json!({ "message": "hi", "addressee": "branch" })).unwrap();
        assert_eq!(ok.addressee, Some(Addressee::Branch));
        assert!(ok.is_request);
    }

    #[test]
    fn analysis_refuses_an_address_and_deep_refuses_a_workspace() {
        let err = req(json!({
            "message": "q", "analysis": "quick", "addressee": "branch"
        }))
        .unwrap_err()
        .to_string();
        assert!(err.contains("addressee"), "{err}");
        let err = req(json!({
            "message": "q", "analysis": "deep", "workspace": "/tmp/x"
        }))
        .unwrap_err()
        .to_string();
        assert!(err.contains("deep"), "{err}");
        let ok =
            req(json!({ "message": "q", "analysis": "quick", "workspace": "/tmp/x" })).unwrap();
        assert_eq!(ok.analysis, Some(Analysis::Quick));
        assert!(req(json!({ "message": "q", "analysis": "wide" })).is_err());
    }

    #[test]
    fn unused_arguments_are_refused_by_address() {
        for args in [
            json!({ "message": "x", "addressee": "assistant", "branch": "b" }),
            json!({ "message": "x", "addressee": "assistant", "workspace": "w" }),
            json!({ "message": "x", "addressee": "assistant", "extract": {} }),
            json!({ "message": "x", "addressee": "branch", "name": "r" }),
            json!({ "message": "x", "addressee": "manager", "branch": "b" }),
            json!({ "message": "x", "addressee": "manager", "name": "n" }),
        ] {
            assert!(req(args.clone()).is_err(), "{args}");
        }
        let err = req(json!({ "message": "x", "addressee": "role" }))
            .unwrap_err()
            .to_string();
        assert!(err.contains("name"), "{err}");
    }

    #[test]
    fn step_is_refused_at_top_level() {
        let err = req(json!({ "message": "x", "addressee": "branch", "step": 2 }))
            .unwrap_err()
            .to_string();
        assert!(err.contains("step"), "{err}");
    }

    #[test]
    fn for_and_extract_belong_to_the_owner_surface_only() {
        assert!(
            parse_request(
                &json!({ "message": "x", "addressee": "branch", "for": {} }),
                false
            )
            .is_err()
        );
        assert!(
            parse_request(
                &json!({ "message": "x", "addressee": "branch", "extract": {} }),
                false
            )
            .is_err()
        );
    }

    #[test]
    fn a_chain_is_at_most_ten_steps_and_reads_nested_for() {
        let mut level = json!({ "addressee": "branch", "branch": "b9" });
        for n in (1..=8).rev() {
            level = json!({ "addressee": "branch", "branch": format!("b{n}"), "for": level });
        }
        let steps = parse_chain(&level).unwrap();
        assert_eq!(steps.len(), 9, "nine nested steps plus the call is ten");
        let too_deep = json!({ "addressee": "branch", "branch": "b10", "for": level });
        assert!(parse_chain(&too_deep).is_err());
    }

    #[test]
    fn a_chain_step_refuses_the_assistant_and_an_unnamed_role() {
        assert!(parse_chain(&json!({ "addressee": "assistant" })).is_err());
        let step = parse_chain(&json!({ "addressee": "branch" })).unwrap();
        assert_eq!(step[0].addressee, "branch");
        assert_eq!(step[0].branch, None);
        assert!(parse_chain(&json!({ "addressee": "role" })).is_err());
        assert!(parse_chain(&json!({ "addressee": "manager", "name": "x" })).is_err());
        let step = parse_chain(&json!({
            "addressee": "role", "name": "r", "branch": "b", "workspace": "/tmp/x"
        }))
        .unwrap();
        assert_eq!(step[0].addressee, "role");
        assert_eq!(step[0].name.as_deref(), Some("r"));
    }

    #[test]
    fn a_chain_always_awaits_an_answer() {
        let err = req(json!({
            "message": "x",
            "addressee": "branch",
            "for": { "addressee": "role", "name": "r" },
            "is_request": false
        }))
        .unwrap_err()
        .to_string();
        assert!(err.contains("is_request"), "{err}");
        let ok = req(json!({
            "message": "x",
            "addressee": "branch",
            "for": { "addressee": "role", "name": "r" },
            "is_request": true
        }))
        .unwrap();
        assert!(ok.is_request);
        assert_eq!(ok.chain.len(), 1);
    }

    #[test]
    fn for_accepts_nine_nested_steps_and_refuses_the_tenth() {
        let mut level = json!({ "addressee": "branch", "branch": "b9" });
        for n in (1..=8).rev() {
            level = json!({ "addressee": "branch", "branch": format!("b{n}"), "for": level });
        }
        let ok = req(json!({
            "message": "x",
            "addressee": "branch",
            "branch": "b1",
            "for": level
        }))
        .unwrap();
        assert_eq!(ok.chain.len(), 9, "nine nested steps plus the call is ten");
        let too_deep = json!({
            "message": "x",
            "addressee": "branch",
            "branch": "b1",
            "for": { "addressee": "branch", "branch": "b10", "for": level }
        });
        assert!(req(too_deep).is_err());
    }

    #[test]
    fn workspace_address_prefers_a_managed_name_and_a_directory_path() {
        let managed = crate::workspace::test_ws_named("/tmp/ws", "proj");
        assert_eq!(workspace_address(&managed), "proj");
        let dir = crate::workspace::test_ws_named("/tmp/ws", "dir-foo-1234");
        assert_eq!(workspace_address(&dir), "/tmp/ws");
    }
}
