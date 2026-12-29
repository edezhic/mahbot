//! Admin-defined custom roles: the record (name, prompt, tool subset, default branching) and its
//! validation. The admin is the only owner; the tool set is the boundary, by design.

use anyhow::Result;

use crate::db;
use crate::workspace_profile::PROFILE_TOKENS;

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
        tools: serde_json::from_str(&row.get::<String>(COL_CR_TOOLS)?)?,
        behavior: CustomRoleBehavior::parse(&row.get::<String>(COL_CR_BEHAVIOR)?)?,
    })
}

/// Encode the `tools` column; only this module writes it.
fn encode_tools(tools: &[String]) -> String {
    serde_json::to_string(tools).expect("a tool name list is always serializable")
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

/// Read one custom role inside the caller's transaction.
pub(crate) async fn get_tx(tx: &crate::db::TxGuard<'_>, name: &str) -> Result<Option<CustomRole>> {
    let sql = format!("SELECT {CUSTOM_ROLE_COLUMNS} FROM custom_roles WHERE name = ?1");
    let rows = tx.query(&sql, db::params![name]).await?;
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
    validate_tools(tools, &[]).await?;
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
            "INSERT INTO custom_roles (name, prompt, tools, behavior) VALUES (?1, ?2, ?3, ?4)",
            db::params![name, prompt, encode_tools(tools), behavior.as_str()],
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
    validate_tools(tools, &existing.tools).await?;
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

/// Delete a custom role: drop the record, delete its conversations (with their sessions and
/// unfinished rows — `role`, `role-branch`, `role-run`, a run of this role, a stage-slot staffed
/// by it) and mark its automations removed in one transaction, then signal the live turns of every
/// conversation whose rows were stopped and tell the owner through the admin Assistant.
/// `stage_notice` names the stages that staffed it.
pub(crate) async fn delete(name: &str, stage_notice: &str) -> Result<()> {
    // Check existence FIRST: a nonexistent role must never mutate its automations.
    anyhow::ensure!(get(name).await?.is_some(), "no custom role named '{name}'");
    let conn = &crate::session::store().conn;
    let role_name = name.to_string();
    let (removed, deleted_ids, stopped, changed_accounts) = crate::db::write_tx(conn, move |tx| {
        let role_name = role_name.clone();
        Box::pin(async move {
            let deleted = tx
                .execute(
                    "DELETE FROM custom_roles WHERE name = ?1",
                    db::params![role_name.as_str()],
                )
                .await?;
            // Guards the race where another delete won between the check and this DELETE.
            anyhow::ensure!(deleted > 0, "no custom role named '{role_name}'");
            let ids: Vec<String> = tx
                .query_map_strict(
                    "SELECT id FROM conversations WHERE role = ?1",
                    db::params![role_name.as_str()],
                    |row| row.get::<String>(0),
                )
                .await?;
            let mut stopped = Vec::new();
            for conv_id in &ids {
                crate::agent_messages::extend_distinct(
                    &mut stopped,
                    crate::conversations::delete_tx(tx, conv_id).await?,
                );
            }
            let removed = tx
                .execute(
                    "UPDATE automations SET status = 'removed' \
                     WHERE role = ?1 AND status = 'active'",
                    db::params![role_name.as_str()],
                )
                .await?;
            let changed_accounts =
                crate::users::revoke_role_assignment_in_tx(tx, &role_name).await?;
            Ok::<(u64, Vec<String>, Vec<String>, Vec<String>), anyhow::Error>((
                removed,
                ids,
                stopped,
                changed_accounts,
            ))
        })
    })
    .await?;
    for conv_id in &deleted_ids {
        crate::conversations::after_delete(conv_id);
    }
    crate::agent_messages::signal_stopped(&stopped);
    crate::agent_messages::settle_cleanups().await;
    let entry = crate::tools::agents::account_role_entry(name);
    for account in &changed_accounts {
        crate::tools::custom::notify_grant_change(account, &entry, false).await;
    }
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt("custom_role_deleted.md"),
        &[("{{role}}", name), ("{{stages}}", stage_notice)],
    );
    if let Err(e) = deliver_admin_note(content).await {
        tracing::warn!(
            role = %name,
            error = %e,
            "Failed to persist the custom role deletion notice — nothing was routed"
        );
    }
    tracing::debug!(
        role = %name,
        removed,
        conversations = deleted_ids.len(),
        "custom role deleted"
    );
    Ok(())
}

/// Deliver a note (`sender = system`, `is_request = false`) into the admin Assistant's conversation.
async fn deliver_admin_note(content: String) -> Result<()> {
    let conv = crate::conversations::ensure_named(
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
            .account(crate::users::ADMIN_USER_NAME),
    )
    .await?;
    let message = crate::agent_messages::NewMessage::new(
        conv.id.clone(),
        crate::agent_messages::SYSTEM,
        content,
    )
    .request(false)
    .workspace(conv.folder())
    .account(crate::users::ADMIN_USER_NAME);
    crate::agent_messages::send(message).await?;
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
        "a custom role name must not collide with a built-in agent namespace or role name ({}) — \
         choose a name outside that set",
        reserved_names()
    );
    anyhow::ensure!(
        !PROFILE_TOKENS.contains(&name),
        "a custom role name must not be a profile staffing token ({}) — the profile would read it \
         as its shipped role or a dropped slot, never as a role",
        PROFILE_TOKENS.join(", ")
    );
    Ok(())
}

/// The reserved names a custom role may not take, for the refusal message: the reserved prefixes
/// and the builtin role names.
fn reserved_names() -> String {
    crate::session::reserved_custom_role_prefixes()
        .map(|prefix| prefix.trim_end_matches('_'))
        .chain(
            crate::session::reserved_builtin_role_names()
                .iter()
                .copied(),
        )
        .collect::<Vec<_>>()
        .join(", ")
}

/// Validate a branch identifier — a worker branch's or a custom role's: ASCII alphanumerics, `_`
/// and `-`, within the branch length. `what` names the caller's own kind of name in the refusal.
pub(crate) fn validate_branch(value: &str, what: &str) -> Result<()> {
    validate_segment(value, MAX_ROLE_IDENTIFIER_CHARS, what)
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
async fn validate_tools(tools: &[String], held: &[String]) -> Result<()> {
    let held = crate::tools::grants::parse_lossy(crate::tools::grants::Holder::Role, held);
    // The folder is read only when the new list names a script the record does not hold — a
    // prompt-only edit must not need it — and before the strict parse so a folder failure keeps
    // beating a grammar error.
    let scripts = if crate::tools::grants::parse_lossy(crate::tools::grants::Holder::Role, tools)
        .iter()
        .any(|grant| {
            grant.script().is_some() && !held.iter().any(|entry| entry.names_the_same(grant))
        }) {
        crate::tools::custom::script_names().await?
    } else {
        Vec::new()
    };
    let catalog = crate::Role::custom_role_tool_catalog();
    // `parse()` validates the grammar: unknown or repeated kinds, a kind on a kindless tool, a bad
    // script name.
    let grants = crate::tools::grants::parse(crate::tools::grants::Holder::Role, tools)?;
    for grant in &grants {
        if held.iter().any(|entry| entry.names_the_same(grant)) {
            continue;
        }
        if let crate::tools::grants::Grant::Tool { tool, .. } = grant {
            anyhow::ensure!(
                catalog.contains(&tool.as_str()),
                "tool '{tool}' is not available to a custom role"
            );
        }
        crate::tools::grants::ensure_targets_exist(
            crate::tools::grants::Holder::Role,
            grant,
            Some(&scripts),
        )
        .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_name_reserves_builtin_role_names_case_insensitively() {
        for name in [
            "engineer",
            "analyst",
            "worker",
            "qa",
            "reviewer",
            "sanitation",
            "assistant",
            "custom",
        ] {
            assert!(validate_name(name).is_err(), "{name}");
            assert!(validate_name(&name.to_ascii_uppercase()).is_err(), "{name}");
            let mixed = format!("{}{}", name[..1].to_ascii_uppercase(), &name[1..]);
            assert!(validate_name(&mixed).is_err(), "{mixed}");
        }
    }

    #[test]
    fn validate_name_reserves_bases_prefixes_and_tokens() {
        for base in [
            "manager",
            "maintainer",
            "discovery",
            "ticket",
            "analyze",
            "research",
            "cleanup",
            "role",
            "rolerun",
        ] {
            assert!(validate_name(base).is_err(), "{base}");
            assert!(validate_name(&format!("{base}_x")).is_err(), "{base}_x");
            assert!(validate_name(&format!("{base}-x")).is_err(), "{base}-x");
        }
        for token in ["builtin", "none", "BUILTIN", "None"] {
            assert!(validate_name(token).is_err(), "{token}");
        }
    }

    #[test]
    fn validate_name_accepts_a_plain_name_and_refuses_bad_shapes() {
        assert!(validate_name("writer").is_ok());
        assert!(validate_name("Writer-1").is_ok());
        assert!(validate_name("writer_2").is_ok());
        assert!(validate_name("").is_err());
        assert!(validate_name("1writer").is_err());
        assert!(validate_name("bad name").is_err());
        assert!(validate_name("writer!").is_err());
        assert!(validate_name(&"a".repeat(MAX_ROLE_NAME_CHARS + 1)).is_err());
    }

    #[test]
    fn validate_branch_checks_charset_and_length() {
        assert!(validate_branch("branch_1", "a branch").is_ok());
        assert!(validate_branch("Branch-2", "a branch").is_ok());
        assert!(validate_branch("", "a branch").is_err());
        assert!(validate_branch("two words", "a branch").is_err());
        assert!(validate_branch("bad/name", "a branch").is_err());
        assert!(validate_branch(&"b".repeat(MAX_ROLE_IDENTIFIER_CHARS + 1), "a branch").is_err());
    }

    #[test]
    fn behavior_parses_round_trips_and_displays() {
        assert_eq!(
            CustomRoleBehavior::parse("continuous").unwrap(),
            CustomRoleBehavior::Continuous
        );
        assert_eq!(
            CustomRoleBehavior::parse("one_off").unwrap(),
            CustomRoleBehavior::OneOff
        );
        assert_eq!(CustomRoleBehavior::Continuous.as_str(), "continuous");
        assert_eq!(CustomRoleBehavior::OneOff.as_str(), "one_off");
        assert!(CustomRoleBehavior::parse("sometimes").is_err());
        assert_eq!(
            CustomRoleBehavior::Continuous.to_string(),
            "Keep one branch"
        );
        assert_eq!(CustomRoleBehavior::OneOff.to_string(), "One-off run");
    }

    #[tokio::test]
    async fn delete_missing_role_is_refused() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let err = delete("no_such_role_probe", "development")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no custom role named"), "{err}");
    }

    #[tokio::test]
    async fn create_refuses_a_missing_mcp_connection() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let name = format!("crole_mcp_{}", crate::generate_id().replace('-', "_"));
        let err = create(
            &name,
            "do things",
            &["mcp:no_such_connection".to_string()],
            CustomRoleBehavior::OneOff,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("no MCP server named"), "{err}");
    }

    #[tokio::test]
    async fn create_and_get_round_trip() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let name = format!("crole_{}", crate::generate_id().replace('-', "_"));
        create(&name, "do things", &[], CustomRoleBehavior::OneOff)
            .await
            .unwrap();
        let role = get(&name).await.unwrap().expect("the created role");
        assert_eq!(role.prompt, "do things");
        assert_eq!(role.behavior, CustomRoleBehavior::OneOff);
        store()
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                db::params![name.as_str()],
            )
            .await
            .unwrap();
    }
}
