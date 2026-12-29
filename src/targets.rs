//! Resolving an addressee to a conversation: the one addressing scheme.
//!
//! Addressees are `assistant`, `branch`, `manager` and `role` (a custom role, optionally its named
//! branch). Code kinds (`stage`, `run`, `chain`) and `stage-slot` are not addressable by name. A
//! branch and a role-branch share ONE name namespace: the unique index
//! `conversations_branch_names` is the atomic claim, and a conflicting explicit name is refused.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::{TxGuard, params};

/// The shared branch-name namespace already holds the requested name: an explicit name is refused
/// with this, a generated one is redrawn by the caller.
#[derive(Debug)]
pub(crate) struct NameTaken(pub(crate) String);

impl std::fmt::Display for NameTaken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "name is taken: {}", self.0)
    }
}

impl std::error::Error for NameTaken {}

/// Whether `err` is the shared branch-name namespace rejecting a name.
pub(crate) fn is_name_taken(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.downcast_ref::<NameTaken>().is_some())
}

/// One resolved addressee request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Target {
    /// The account's own Assistant (`account` empty = the caller's account).
    Assistant { account: String },
    /// A worker branch: an explicit name addresses (or creates) it, a generated one claims a
    /// fresh name and is redrawn on a collision.
    Branch {
        branch: String,
        workspace: String,
        account: String,
        generated: bool,
    },
    /// A managed workspace's Manager.
    Manager { workspace: String },
    /// A custom role, or its named branch.
    Role {
        role: String,
        branch: Option<String>,
        workspace: String,
        account: String,
    },
}

impl Target {
    /// The `addressee` wire spelling.
    #[must_use]
    pub(crate) fn addressee_str(&self) -> &'static str {
        match self {
            Self::Assistant { .. } => "assistant",
            Self::Branch { .. } => "branch",
            Self::Manager { .. } => "manager",
            Self::Role { .. } => "role",
        }
    }
}

/// Resolve `target` to a conversation, creating it when absent. Runs inside the caller's
/// transaction; a conflicting explicit branch name is refused.
#[expect(clippy::too_many_lines)]
pub(crate) async fn resolve_tx(tx: &TxGuard<'_>, target: &Target) -> Result<Conversation> {
    match target {
        Target::Assistant { account } => {
            conversations::ensure_named_tx(
                tx,
                &NewConversation::new(Kind::Assistant).account(account),
            )
            .await
        }
        Target::Manager { workspace } => {
            conversations::ensure_named_tx(
                tx,
                &NewConversation::new(Kind::Manager)
                    .scope(workspace)
                    .workspace(workspace)
                    .account(crate::users::ADMIN_USER_NAME),
            )
            .await
        }
        Target::Branch {
            branch,
            workspace,
            account,
            generated,
        } => {
            if branch.trim().is_empty() {
                bail!("usage: a branch address needs a non-empty `branch` name");
            }
            if !generated && let Some(existing) = branch_by_name(tx, branch).await? {
                if existing.kind == Kind::Branch {
                    if owns_branch(&existing, account, workspace) {
                        return Ok(existing);
                    }
                    return Err(
                        NameTaken(branch_conflict(&existing, branch, account, workspace)).into(),
                    );
                }
                return Err(NameTaken(format!("'{branch}' is a custom role's branch")).into());
            }
            crate::custom_role::validate_branch(branch, "a branch name")?;
            let spec = NewConversation::new(Kind::Branch)
                .name(branch)
                .workspace(workspace)
                .account(account);
            // A generated name claims a fresh conversation: a collision is the caller's signal to
            // redraw, never a silent reuse of an existing branch.
            let claimed = if *generated {
                conversations::create_tx(tx, &spec).await
            } else {
                conversations::ensure_named_tx(tx, &spec).await
            };
            match claimed {
                Ok(conv) => Ok(conv),
                Err(err) if conversations::is_unique_violation(&err) => {
                    if !generated
                        && let Some(existing) = branch_by_name(tx, branch).await?
                        && existing.kind == Kind::Branch
                    {
                        if owns_branch(&existing, account, workspace) {
                            return Ok(existing);
                        }
                        return Err(NameTaken(branch_conflict(
                            &existing, branch, account, workspace,
                        ))
                        .into());
                    }
                    Err(NameTaken(format!("'{branch}' is another conversation's branch")).into())
                }
                Err(err) => Err(err),
            }
        }
        Target::Role {
            role,
            branch,
            workspace,
            account,
        } => {
            if role.trim().is_empty() {
                bail!("usage: a role address needs a non-empty `name`");
            }
            let Some(record) = crate::custom_role::get_tx(tx, role).await? else {
                bail!("usage: no custom role named `{role}`");
            };
            match branch {
                None => {
                    if record.behavior == crate::custom_role::CustomRoleBehavior::OneOff {
                        conversations::create_tx(
                            tx,
                            &NewConversation::new(Kind::RoleRun)
                                .role(role)
                                .workspace(workspace)
                                .account(account),
                        )
                        .await
                    } else {
                        conversations::ensure_named_tx(
                            tx,
                            &NewConversation::new(Kind::Role)
                                .role(role)
                                .workspace(workspace)
                                .account(account),
                        )
                        .await
                    }
                }
                Some(branch) => {
                    if branch.trim().is_empty() {
                        bail!("usage: a named role branch needs a non-empty `branch` name");
                    }
                    if let Some(existing) = branch_by_name(tx, branch).await? {
                        if reuses_role_branch(&existing, role, account, workspace) {
                            return Ok(existing);
                        }
                        return Err(NameTaken(format!(
                            "'{branch}' is another conversation's branch"
                        ))
                        .into());
                    }
                    crate::custom_role::validate_branch(branch, "a branch name")?;
                    match conversations::ensure_named_tx(
                        tx,
                        &NewConversation::new(Kind::RoleBranch)
                            .role(role)
                            .name(branch)
                            .workspace(workspace)
                            .account(account),
                    )
                    .await
                    {
                        Ok(conv) => Ok(conv),
                        Err(err) if conversations::is_unique_violation(&err) => {
                            if let Some(existing) = branch_by_name(tx, branch).await?
                                && reuses_role_branch(&existing, role, account, workspace)
                            {
                                return Ok(existing);
                            }
                            Err(
                                NameTaken(format!("'{branch}' is another conversation's branch"))
                                    .into(),
                            )
                        }
                        Err(err) => Err(err),
                    }
                }
            }
        }
    }
}

/// Whether `existing` belongs to `account` in `workspace`, or the caller is the admin Assistant or
/// the command line, which may continue any branch.
fn owns_branch(existing: &Conversation, account: &str, workspace: &str) -> bool {
    account == crate::users::ADMIN_USER_NAME
        || (existing.account == account && existing.workspace == workspace)
}

/// The refusal for a branch name another holder's conversation already holds.
fn branch_conflict(
    existing: &Conversation,
    branch: &str,
    account: &str,
    workspace: &str,
) -> String {
    if existing.account != account {
        format!("'{branch}' belongs to another account")
    } else if existing.workspace != workspace {
        format!("'{branch}' belongs to another workspace")
    } else {
        format!("'{branch}' is another conversation's branch")
    }
}

/// Whether `existing` is a role branch `role` may reuse: its own account and workspace, or any
/// role branch for the admin Assistant and the command line, as explicit branch names already do.
fn reuses_role_branch(existing: &Conversation, role: &str, account: &str, workspace: &str) -> bool {
    existing.kind == Kind::RoleBranch
        && existing.role == role
        && owns_branch(existing, account, workspace)
}

/// The branch (`branch` or `role-branch`) holding `name`: the shared branch namespace is one name
/// per index `conversations_branch_names`.
async fn branch_by_name(tx: &TxGuard<'_>, name: &str) -> Result<Option<Conversation>> {
    let rows = tx
        .query(
            "SELECT id FROM conversations WHERE name = ?1 AND kind IN ('branch', 'role-branch') \
             LIMIT 1",
            params![name],
        )
        .await?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let id: String = row.get(0)?;
    conversations::get_tx(tx, &id).await
}

/// Whether the shared branch-name namespace already holds `name` for something other than
/// `role`'s own branch: a `branch`, or a `role-branch` of another role. A caller about to arm a
/// named role branch refuses a taken name instead of colliding at fire time.
pub(crate) async fn branch_name_conflict(name: &str, role: &str) -> Result<bool> {
    let rows = crate::session::store()
        .conn
        .query(
            "SELECT kind, role FROM conversations WHERE name = ?1 \
               AND kind IN ('branch', 'role-branch') LIMIT 1",
            params![name],
        )
        .await?;
    let Some(row) = rows.first() else {
        return Ok(false);
    };
    let kind: String = row.get(0)?;
    let holder: String = row.get(1).unwrap_or_default();
    Ok(kind == "branch" || holder != role)
}

/// Resolve `target` on its own transaction.
pub(crate) async fn resolve(target: &Target) -> Result<Conversation> {
    let conn = &crate::session::store().conn;
    let target = target.clone();
    crate::db::write_tx(conn, move |tx| {
        let target = target.clone();
        Box::pin(async move { resolve_tx(tx, &target).await })
    })
    .await
}

/// Resolve `target` and insert the row (`msg.addressee` is filled from the resolved
/// conversation) in ONE transaction, waking the conversation after commit. Returns the resolved
/// conversation and the row id (`None` when an `inbound_id` was already present).
pub(crate) async fn send(
    target: Target,
    msg: crate::agent_messages::NewMessage,
) -> Result<(Conversation, Option<i64>)> {
    let conn = &crate::session::store().conn;
    let (conversation, id) = crate::db::write_tx(conn, move |tx| {
        let target = target.clone();
        let msg = msg.clone();
        Box::pin(async move {
            let conversation = resolve_tx(tx, &target).await?;
            let mut row = msg;
            row.addressee.clone_from(&conversation.id);
            let id = crate::agent_messages::insert_tx(tx, &row).await?;
            Ok::<(Conversation, Option<i64>), anyhow::Error>((conversation, id))
        })
    })
    .await?;
    if id.is_some() {
        crate::agent_messages::wake(&conversation.id);
    }
    Ok((conversation, id))
}

/// How many generated branch names [`send_generated_branch`] tries before giving up.
const GENERATED_BRANCH_ATTEMPTS: usize = 3;

/// [`send`] to a `Branch` target whose name was generated: a collision with the shared branch
/// namespace redraws the name and retries, bounded to [`GENERATED_BRANCH_ATTEMPTS`] (an explicit
/// name is never retried — the conflict is the caller's to see).
pub(crate) async fn send_generated_branch(
    mut target: Target,
    msg: crate::agent_messages::NewMessage,
) -> Result<(Conversation, Option<i64>)> {
    let mut attempt = 1;
    loop {
        match send(target.clone(), msg.clone()).await {
            Err(err) if is_name_taken(&err) && attempt < GENERATED_BRANCH_ATTEMPTS => {
                let Target::Branch { branch, .. } = &mut target else {
                    return Err(err);
                };
                *branch = generated_branch_name();
                attempt += 1;
            }
            other => return other,
        }
    }
}

/// A fresh generated branch name; a collision with `conversations_branch_names` is retried by
/// [`send_generated_branch`] (a NanoID collision is not a real possibility).
#[must_use]
pub(crate) fn generated_branch_name() -> String {
    format!("branch-{}", crate::generate_id())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_addressee_str_spells_every_variant() {
        let targets = [
            (
                Target::Assistant {
                    account: "acct".to_string(),
                },
                "assistant",
            ),
            (
                Target::Branch {
                    branch: "b".to_string(),
                    workspace: "ws".to_string(),
                    account: "acct".to_string(),
                    generated: false,
                },
                "branch",
            ),
            (
                Target::Manager {
                    workspace: "ws".to_string(),
                },
                "manager",
            ),
            (
                Target::Role {
                    role: "writer".to_string(),
                    branch: None,
                    workspace: "ws".to_string(),
                    account: "acct".to_string(),
                },
                "role",
            ),
        ];
        for (target, expected) in targets {
            assert_eq!(target.addressee_str(), expected);
        }
    }

    #[test]
    fn generated_branch_name_has_the_prefix_and_is_unique() {
        let first = generated_branch_name();
        let second = generated_branch_name();
        assert!(first.starts_with("branch-"));
        assert!(first.len() > "branch-".len());
        assert_ne!(first, second);
    }

    #[tokio::test]
    async fn resolve_refuses_an_empty_branch_or_role_name() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let err = resolve(&Target::Branch {
            branch: "  ".to_string(),
            workspace: "ws".to_string(),
            account: "acct".to_string(),
            generated: false,
        })
        .await
        .expect_err("empty branch refused");
        assert!(err.to_string().starts_with("usage:"));
        let err = resolve(&Target::Role {
            role: String::new(),
            branch: None,
            workspace: "ws".to_string(),
            account: "acct".to_string(),
        })
        .await
        .expect_err("empty role refused");
        assert!(err.to_string().starts_with("usage:"));
    }

    #[tokio::test]
    async fn resolve_reuses_named_conversations_and_refuses_conflicting_branches() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let suffix = crate::generate_id();
        let account = format!("target_account_{suffix}");
        let workspace = format!("target_ws_{suffix}");
        let branch_name = format!("branch_{suffix}");
        let writer = format!("writer_{suffix}");
        let other = format!("other_{suffix}");
        for role in [&writer, &other] {
            crate::custom_role::create(
                role,
                "p",
                &[],
                crate::custom_role::CustomRoleBehavior::Continuous,
            )
            .await
            .expect("custom role");
        }

        let assistant = resolve(&Target::Assistant {
            account: account.clone(),
        })
        .await
        .expect("assistant resolves");
        assert_eq!(assistant.kind, Kind::Assistant);
        let again = resolve(&Target::Assistant {
            account: account.clone(),
        })
        .await
        .expect("assistant reuses");
        assert_eq!(again.id, assistant.id);

        let manager = resolve(&Target::Manager {
            workspace: workspace.clone(),
        })
        .await
        .expect("manager resolves");
        assert_eq!(manager.kind, Kind::Manager);

        let branch = resolve(&Target::Branch {
            branch: branch_name.clone(),
            workspace: workspace.clone(),
            account: account.clone(),
            generated: false,
        })
        .await
        .expect("branch resolves");
        assert_eq!(branch.kind, Kind::Branch);
        let same_branch = resolve(&Target::Branch {
            branch: branch_name.clone(),
            workspace: workspace.clone(),
            account: account.clone(),
            generated: false,
        })
        .await
        .expect("branch reuses");
        assert_eq!(same_branch.id, branch.id);

        let err = resolve(&Target::Role {
            role: writer.clone(),
            branch: Some(branch_name.clone()),
            workspace: workspace.clone(),
            account: account.clone(),
        })
        .await
        .expect_err("a branch name taken by a branch is refused");
        assert!(err.to_string().contains("name is taken"));

        let role_branch_name = format!("role_branch_{suffix}");
        let role_branch = resolve(&Target::Role {
            role: writer.clone(),
            branch: Some(role_branch_name.clone()),
            workspace: workspace.clone(),
            account: account.clone(),
        })
        .await
        .expect("role branch resolves");
        assert_eq!(role_branch.kind, Kind::RoleBranch);
        let same_role_branch = resolve(&Target::Role {
            role: writer.clone(),
            branch: Some(role_branch_name.clone()),
            workspace: workspace.clone(),
            account: account.clone(),
        })
        .await
        .expect("role branch reuses");
        assert_eq!(same_role_branch.id, role_branch.id);
        let err = resolve(&Target::Role {
            role: writer.clone(),
            branch: Some(role_branch_name.clone()),
            workspace: workspace.clone(),
            account: format!("other_account_{suffix}"),
        })
        .await
        .expect_err("another account may not join the role branch");
        assert!(err.to_string().contains("name is taken"));
        let err = resolve(&Target::Role {
            role: writer.clone(),
            branch: Some(role_branch_name.clone()),
            workspace: format!("other_ws_{suffix}"),
            account: account.clone(),
        })
        .await
        .expect_err("another workspace may not join the role branch");
        assert!(err.to_string().contains("name is taken"));
        let admin_reuse = resolve(&Target::Role {
            role: writer.clone(),
            branch: Some(role_branch_name.clone()),
            workspace: format!("admin_ws_{suffix}"),
            account: crate::users::ADMIN_USER_NAME.to_string(),
        })
        .await
        .expect("the admin may continue a role branch created under a guest account");
        assert_eq!(admin_reuse.id, role_branch.id);
        let err = resolve(&Target::Role {
            role: other,
            branch: Some(role_branch_name),
            workspace: workspace.clone(),
            account: account.clone(),
        })
        .await
        .expect_err("another role may not claim the branch");
        assert!(err.to_string().contains("name is taken"));
        let err = resolve(&Target::Branch {
            branch: branch_name.clone(),
            workspace: workspace.clone(),
            account: format!("other_account_{suffix}"),
            generated: false,
        })
        .await
        .expect_err("another account may not join the branch");
        assert!(err.to_string().contains("another account"), "{err}");
        let err = resolve(&Target::Branch {
            branch: branch_name.clone(),
            workspace: format!("other_ws_{suffix}"),
            account: account.clone(),
            generated: false,
        })
        .await
        .expect_err("another workspace may not join the branch");
        assert!(err.to_string().contains("another workspace"), "{err}");
        let admin_branch = resolve(&Target::Branch {
            branch: branch_name.clone(),
            workspace: format!("admin_ws_{suffix}"),
            account: crate::users::ADMIN_USER_NAME.to_string(),
            generated: false,
        })
        .await
        .expect("the admin may continue a branch created under a guest account");
        assert_eq!(admin_branch.id, branch.id);

        let err = resolve(&Target::Role {
            role: format!("missing_{suffix}"),
            branch: None,
            workspace: workspace.clone(),
            account: account.clone(),
        })
        .await
        .expect_err("a missing custom role is refused");
        assert!(err.to_string().contains("no custom role named"));

        let conn = &crate::session::store().conn;
        for id in [&assistant.id, &manager.id, &branch.id, &role_branch.id] {
            let tx = conn.begin_tx().await.expect("begin cleanup tx");
            conversations::delete_tx(&tx, id)
                .await
                .expect("delete conversation");
            tx.commit().await.expect("commit cleanup");
        }
    }
}
