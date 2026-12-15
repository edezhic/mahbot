//! Admin-defined custom roles: the record (name, prompt, tool subset, default branching) and its
//! validation. The admin is the only owner; the tool set is the boundary, by design.

use anyhow::Result;

use crate::db;

crate::define_store! {
    pub(crate) static CUSTOM_ROLES: CustomRoleStore,
    expect = "CUSTOM_ROLES not initialized — call init_all_stores() first",
}

crate::columns! {
    CUSTOM_ROLE_COLUMNS [CR] {
        NAME     => "name",
        PROMPT   => "prompt",
        TOOLS    => "tools",
        BEHAVIOR => "behavior",
    }
}

pub(crate) const MAX_ROLE_NAME_CHARS: usize = 32;

/// The profile's staffing tokens: a role so named could never be staffed, since the profile reads
/// it as its shipped role or a dropped slot.
pub(crate) const PROFILE_TOKENS: [&str; 2] = ["builtin", "none"];

pub(crate) const MAX_ROLE_IDENTIFIER_CHARS: usize = 32;

/// How a role branches when a launch names no branch: keep one conversation, or run once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CustomRoleBehavior {
    Continuous,
    OneOff,
}

impl CustomRoleBehavior {
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Continuous => "continuous",
            Self::OneOff => "one_off",
        }
    }

    pub(crate) fn parse(s: &str) -> anyhow::Result<Self> {
        match s {
            "continuous" => Ok(Self::Continuous),
            "one_off" => Ok(Self::OneOff),
            other => anyhow::bail!("unknown custom role behavior '{other}'"),
        }
    }
}

/// The label the settings picker shows — never the stored value.
impl std::fmt::Display for CustomRoleBehavior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Continuous => "Keep one branch",
            Self::OneOff => "One-off run",
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CustomRole {
    pub name: String,
    /// The administrator's authorial text, the whole definition of the role.
    pub prompt: String,
    /// The chosen tool subset, in the [`crate::tools::grants`] grammar.
    pub tools: Vec<String>,
    pub behavior: CustomRoleBehavior,
}

fn custom_role_from_row(row: &db::Row) -> Result<CustomRole> {
    Ok(CustomRole {
        name: row.get(COL_CR_NAME)?,
        prompt: row.get(COL_CR_PROMPT)?,
        tools: decode_tools(&row.get::<String>(COL_CR_TOOLS)?),
        behavior: CustomRoleBehavior::parse(&row.get::<String>(COL_CR_BEHAVIOR)?)?,
    })
}

/// Encode the `tools` column; only this module writes it.
fn encode_tools(tools: &[String]) -> String {
    serde_json::to_string(tools).expect("a tool name list is always serializable")
}

/// Decode the `tools` column; an undecodable value reads as the empty subset rather than failing
/// the listing.
fn decode_tools(raw: &str) -> Vec<String> {
    serde_json::from_str(raw).unwrap_or_default()
}

pub(crate) async fn list() -> Result<Vec<CustomRole>> {
    let sql = format!("SELECT {CUSTOM_ROLE_COLUMNS} FROM custom_roles ORDER BY name ASC");
    let rows = store().conn.query(&sql, db::params![]).await?;
    rows.iter().map(custom_role_from_row).collect()
}

pub(crate) async fn get(name: &str) -> Result<Option<CustomRole>> {
    let sql = format!("SELECT {CUSTOM_ROLE_COLUMNS} FROM custom_roles WHERE name = ?1");
    let rows = store().conn.query(&sql, db::params![name]).await?;
    rows.first().map(custom_role_from_row).transpose()
}

/// Create a custom role. The name must be free (an existing role is never replaced).
pub(crate) async fn create(
    name: &str,
    prompt: &str,
    tools: &[String],
    behavior: CustomRoleBehavior,
) -> Result<()> {
    validate_name(name)?;
    let scripts = available_scripts(tools, &[]).await?;
    validate_tools_against(tools, &[], &scripts)?;
    anyhow::ensure!(
        !prompt.trim().is_empty(),
        "a custom role needs a prompt — the administrator's text is the whole definition"
    );
    anyhow::ensure!(
        get(name).await?.is_none(),
        "a custom role named '{name}' already exists"
    );
    store()
        .conn
        .execute(
            "INSERT INTO custom_roles (name, prompt, tools, behavior, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            db::params![
                name,
                prompt,
                encode_tools(tools),
                behavior.as_str(),
                db::now(),
            ],
        )
        .await?;
    Ok(())
}

pub(crate) async fn update(
    name: &str,
    prompt: Option<&str>,
    tools: Option<&[String]>,
    behavior: Option<CustomRoleBehavior>,
) -> Result<()> {
    let existing = get(name)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no custom role named '{name}'"))?;
    let prompt = prompt.unwrap_or(&existing.prompt);
    anyhow::ensure!(
        !prompt.trim().is_empty(),
        "a custom role needs a prompt — the administrator's text is the whole definition"
    );
    let tools = tools.unwrap_or(&existing.tools);
    let scripts = available_scripts(tools, &existing.tools).await?;
    validate_tools_against(tools, &existing.tools, &scripts)?;
    let behavior = behavior.unwrap_or(existing.behavior);
    store()
        .conn
        .execute(
            "UPDATE custom_roles SET prompt = ?2, tools = ?3, behavior = ?4 WHERE name = ?1",
            db::params![name, prompt, encode_tools(tools), behavior.as_str()],
        )
        .await?;
    Ok(())
}

/// Delete a custom role: drop the record, remove its automations, stop every branch, then tell the
/// owner through his Assistant; `stage_notice` names the stages that staffed it. The record goes
/// FIRST — everything after it is best-effort, so a failure never leaves the role half-removed.
pub(crate) async fn delete(name: &str, stage_notice: &str) -> Result<()> {
    // Check existence FIRST: a nonexistent role must never mutate its automations.
    anyhow::ensure!(get(name).await?.is_some(), "no custom role named '{name}'");
    let deleted = store()
        .conn
        .execute(
            "DELETE FROM custom_roles WHERE name = ?1",
            db::params![name],
        )
        .await?;
    // The existence check above already proved the record.
    anyhow::ensure!(deleted > 0, "no custom role named '{name}'");
    // Past the record: nothing below aborts, so the owner is always told.
    let removed = match crate::automations::delete_automations_for_role(name).await {
        Ok(removed) => removed,
        Err(e) => {
            tracing::warn!(
                role = %name,
                error = %e,
                "Failed to remove a deleted custom role's automations — they are dropped when they fire"
            );
            0
        }
    };
    // A deleted role's branches are never resumed — they have no prompt or tool set left — so stop
    // each one now; a failed stop must not skip the owner notice.
    let branches = match crate::session::store().custom_role_sessions(name).await {
        Ok(branches) => branches,
        Err(e) => {
            tracing::warn!(
                role = %name,
                error = %e,
                "Failed to list a deleted custom role's branches — continuing without stops"
            );
            Vec::new()
        }
    };
    for agent_id in &branches {
        if let Err(e) = crate::launch::stop(agent_id).await {
            tracing::warn!(
                role = %name,
                agent_id = %agent_id,
                error = %e,
                "Failed to stop a branch of the deleted custom role — continuing"
            );
        }
    }
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt("custom_role_deleted.md"),
        &[("{{role}}", name), ("{{stages}}", stage_notice)],
    );
    if let Err(e) = crate::agent::message_router::deliver_assistant_notice(
        &crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id(),
        crate::users::ADMIN_USER_NAME,
        content,
    )
    .await
    {
        tracing::warn!(
            role = %name,
            error = %e,
            "Failed to deliver the custom role deletion notice — routing best-effort"
        );
    }
    tracing::debug!(role = %name, removed, branches = branches.len(), "custom role deleted");
    Ok(())
}

/// Validate a name: ASCII alphanumeric / `_` / `-`, starting with a letter, within
/// [`MAX_ROLE_NAME_CHARS`], outside the built-in namespaces and the staffing tokens.
pub(crate) fn validate_name(name: &str) -> Result<()> {
    validate_segment(name, MAX_ROLE_NAME_CHARS, "a custom role name")?;
    anyhow::ensure!(
        name.starts_with(|c: char| c.is_ascii_alphabetic()),
        "a custom role name must start with a letter — rename it to begin with an ASCII letter"
    );
    anyhow::ensure!(
        !crate::session::custom_role_name_is_reserved(name),
        "a custom role name must not collide with a built-in agent namespace ({}) — choose a \
         name outside that set",
        crate::session::reserved_custom_role_prefixes()
            .map(|prefix| prefix.trim_end_matches('_'))
            .collect::<Vec<_>>()
            .join(", ")
    );
    anyhow::ensure!(
        !PROFILE_TOKENS.contains(&name),
        "a custom role name must not be a profile staffing token ({}) — the profile would read it \
         as its shipped role or a dropped slot, never as a role",
        PROFILE_TOKENS.join(", ")
    );
    Ok(())
}

/// Validate a branch identifier — a worker branch's or a custom role's: ASCII alphanumerics, `_`
/// and `-`, within the branch length. `what` names the caller's own kind of name in the refusal.
pub(crate) fn validate_branch(value: &str, what: &str) -> Result<()> {
    validate_segment(value, MAX_ROLE_IDENTIFIER_CHARS, what)
}

/// The adjectives a generated branch name is built from.
const BRANCH_ADJECTIVES: [&str; 12] = [
    "amber", "brisk", "clever", "dusty", "eager", "fleet", "gentle", "hollow", "ivory", "keen",
    "lunar", "mellow",
];

/// The nouns a generated branch name is built from — [`BRANCH_ADJECTIVES`] × these is the whole
/// name space a generation walks before numbering.
const BRANCH_NOUNS: [&str; 12] = [
    "badger", "comet", "delta", "ember", "falcon", "grove", "harbor", "island", "jetty", "kite",
    "lantern", "meadow",
];

/// How many numbered names a generation tries once every word pair is taken.
const NUMBERED_ATTEMPTS: u16 = 64;

/// The `n`-th generated name, as two words joined by a hyphen: `amber-fox`. Deterministic, so a
/// caller can walk the whole space — and a test can fill it.
#[must_use]
fn word_pair(n: usize) -> String {
    let adjective = BRANCH_ADJECTIVES[n % BRANCH_ADJECTIVES.len()];
    let noun = BRANCH_NOUNS[(n / BRANCH_ADJECTIVES.len()) % BRANCH_NOUNS.len()];
    format!("{adjective}-{noun}")
}

/// A branch name no stored conversation holds: two human-readable words joined by a hyphen, walked
/// from a random start until a free one is found, then numbered once every pair is taken.
///
/// The claim is the guarantee: a name is reserved in the session store as it is chosen — one
/// transactional step, so neither a concurrent dispatch nor a custom role's branch of the same
/// spelling can take it in between.
pub(crate) async fn generated_branch_name() -> Result<String> {
    let space = BRANCH_ADJECTIVES.len() * BRANCH_NOUNS.len();
    let start = (rand::random::<u32>() as usize) % space;
    for offset in 0..space {
        let candidate = word_pair((start + offset) % space);
        if crate::session::store()
            .claim_worker_branch(&candidate)
            .await?
        {
            return Ok(candidate);
        }
    }
    // Every pair is taken — a store full of branches. A numbered name is still a name, and it is
    // still claimed against the store.
    for n in 2..=NUMBERED_ATTEMPTS {
        let candidate = format!("{}-{n}", word_pair(start));
        if crate::session::store()
            .claim_worker_branch(&candidate)
            .await?
        {
            return Ok(candidate);
        }
    }
    anyhow::bail!(
        "every generated branch name is taken — name the branch explicitly with an `_`/`-` \
         identifier of at most {MAX_ROLE_IDENTIFIER_CHARS} characters"
    )
}

/// The name a branch dispatch runs on: the explicit one, validated, or a generated one no
/// conversation holds. `None` and a blank name are the same thing — a caller that named no branch.
pub(crate) async fn resolve_branch_name(explicit: Option<&str>) -> Result<String> {
    match explicit.map(str::trim).filter(|name| !name.is_empty()) {
        Some(name) => {
            validate_branch(name, "a branch name")?;
            Ok(name.to_string())
        }
        None => generated_branch_name().await,
    }
}

/// Shared charset/length check for a name or an identifier.
fn validate_segment(value: &str, max_chars: usize, what: &str) -> Result<()> {
    anyhow::ensure!(!value.is_empty(), "{what} must not be empty — name one");
    anyhow::ensure!(
        value.chars().count() <= max_chars,
        "{what} must be at most {max_chars} characters — shorten it"
    );
    for c in value.chars() {
        anyhow::ensure!(
            c.is_ascii_alphanumeric() || c == '_' || c == '-',
            "{what} may only contain ASCII letters, digits, '_' and '-' — replace every other character"
        );
    }
    Ok(())
}

/// Validate a tool subset against [`crate::Role::custom_role_tool_catalog`] and the scripts usable
/// now; an empty subset is allowed, and names the record ALREADY holds are exempt, so editing
/// another field never drops a tool this installation cannot serve.
pub(crate) fn validate_tools_against(
    tools: &[String],
    held: &[String],
    scripts: &[String],
) -> Result<()> {
    let catalog = crate::Role::custom_role_tool_catalog();
    // `parse()` validates the grammar: unknown or repeated kinds, a kind on a kindless tool, a bad
    // script name.
    let grants = crate::tools::grants::parse(tools)?;
    let held = crate::tools::grants::parse_lossy(held);
    for grant in &grants {
        if held.iter().any(|entry| entry.names_the_same(grant)) {
            continue;
        }
        match grant {
            crate::tools::grants::Grant::Tool { tool, .. } => anyhow::ensure!(
                catalog.contains(&tool.as_str()),
                "tool '{tool}' is not available to a custom role"
            ),
            crate::tools::grants::Grant::Script { name } => anyhow::ensure!(
                scripts.iter().any(|script| script == name),
                "custom tool '{name}' is not available to a custom role"
            ),
            // A connection is validated by shape only: a role may name one that does not exist yet.
            crate::tools::grants::Grant::Connection { server } => {
                crate::tools::mcp::validate_name(server)?;
            }
        }
    }
    Ok(())
}

/// The scripts usable now, read only when the new list names one the record does not hold: a
/// prompt-only edit must not need the folder.
async fn available_scripts(tools: &[String], held: &[String]) -> Result<Vec<String>> {
    let held = crate::tools::grants::parse_lossy(held);
    let needs_folder = crate::tools::grants::parse_lossy(tools)
        .iter()
        .any(|grant| {
            grant.script().is_some() && !held.iter().any(|entry| entry.names_the_same(grant))
        });
    if needs_folder {
        crate::tools::custom::script_names().await
    } else {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_name_accepts_a_good_name_and_rejects_the_rest() {
        assert!(validate_name("briefer").is_ok());
        assert!(validate_name("a_b-1").is_ok());

        assert!(validate_name("1abc").is_err());
        assert!(validate_name(&"a".repeat(MAX_ROLE_NAME_CHARS + 1)).is_err());
        assert!(validate_name("a:b").is_err());
        assert!(validate_name("rolex").is_ok());
        assert!(validate_name("roleplay").is_ok());
        for reserved in ["ticket", "maintainer", "role"] {
            assert!(
                validate_name(reserved).is_err(),
                "'{reserved}' must collide with a built-in namespace"
            );
        }
        for token in PROFILE_TOKENS {
            assert!(
                validate_name(token).is_err(),
                "'{token}' must not name a custom role"
            );
        }
    }

    /// A generated branch name never lands on a branch that already exists — the claim is the
    /// worker family's guarantee, the read is the custom-role family's check — and it always fits
    /// the branch grammar. Every word pair but one is taken, half as a worker branch and half as a
    /// named role branch, so the only name a generation may return is the free one.
    #[tokio::test]
    #[serial_test::serial(transient_purge)]
    async fn a_generated_branch_name_never_lands_on_an_existing_branch() {
        crate::util::test::init_test_stores().await;
        let space = BRANCH_ADJECTIVES.len() * BRANCH_NOUNS.len();
        let free = word_pair(space - 1);
        for n in 0..space - 1 {
            let pair = word_pair(n);
            let agent_id = if n % 2 == 0 {
                crate::address::AgentAddress::worker_branch(pair.clone()).id()
            } else {
                crate::address::AgentAddress::custom_role("namer", Some(&pair)).id()
            };
            crate::session::store()
                .set_branch(&agent_id, None, Some(&pair), None, None, None)
                .await
                .expect("seed a taken branch name");
        }

        let generated = generated_branch_name()
            .await
            .expect("one pair is free, so a generation lands on it");
        assert_eq!(
            generated, free,
            "a generation must skip every taken name, whichever family holds it"
        );
        validate_branch(&generated, "a branch name")
            .expect("a generated name fits the branch grammar");
    }

    /// An explicit name is validated with the same grammar and used as it is; no name at all — or a
    /// blank one — is a generated one.
    #[tokio::test]
    #[serial_test::serial(transient_purge)]
    async fn an_explicit_branch_name_is_validated_and_a_missing_one_generated() {
        crate::util::test::init_test_stores().await;
        assert_eq!(
            resolve_branch_name(Some("  night-shift ")).await.unwrap(),
            "night-shift",
            "an explicit name is trimmed and kept"
        );
        assert!(
            resolve_branch_name(Some("no good")).await.is_err(),
            "an explicit name the grammar refuses is refused"
        );
        for unnamed in [None, Some(""), Some("   ")] {
            let generated = resolve_branch_name(unnamed).await.unwrap();
            validate_branch(&generated, "a branch name")
                .expect("an unnamed branch gets a generated name");
        }
    }

    /// The recovery paths read the stop: the persisted mark and no deferred envelopes.
    #[tokio::test]
    async fn stop_marks_the_branch_and_drops_its_deferred_envelopes() {
        crate::util::test::init_test_stores().await;
        let branch = crate::address::AgentAddress::custom_role("stopper", Some("night")).id();
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &branch,
            crate::Role::Custom.as_str(),
            "work on it",
        )
        .await;
        let job = crate::agent::message_router::AgentJob {
            content: "a late result".to_string(),
            workspace_name: crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            kind: crate::agent::message_router::MessageKind::AnalyzeToolResult,
            role: crate::Role::Custom,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            custom_role: Some(crate::Launch {
                role: crate::Role::Custom,
                name: "stopper".to_string(),
                identifier: Some("night".to_string()),
                prompt: "prompt".to_string(),
                tools: Vec::new(),
                agent_id: branch.clone(),
                reply_to: None,
                chain: None,
                extract: None,
            }),
            reply_to_custom: None,
            urgent: false,
            extract: None,
            suppressed: false,
        };
        crate::agent::message_router::persist_pending(&job, "stop_marker_pending".to_string())
            .await
            .unwrap();

        crate::launch::stop(&branch).await.unwrap();

        assert!(crate::session::store().get_launch_stopped(&branch).await);
        let left = crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .unwrap();
        assert!(
            !left.iter().any(|row| row.id == "stop_marker_pending"),
            "a stopped launch's deferred envelopes are dropped"
        );
    }
}
