//! The product's accounts surface — the admin Assistant's one way to manage users, their Telegram
//! bindings and every grant: tool grants and MCP connections granted to accounts or custom roles
//! through the shared grant grammar. Settings and setup stay in `config`; custom-role definitions
//! live in `agents`.
//!
//! The whole text is the shared `reference/users.md`, served by the `reference` tool; this tool has
//! no `reference` action of its own.
use super::string_property;
use crate::tools::ToolAnswer;
use crate::users::telegram;
use crate::users::{ADMIN_USER_NAME, AddUserOutcome, GrantChange};
use crate::{Tool, Workspace};
use anyhow::anyhow;
use async_trait::async_trait;
use serde_json::json;

fn err(msg: impl Into<String>) -> anyhow::Error {
    anyhow!(msg.into())
}

/// Where the accepted fields are listed: the shared `reference` tool's users detail.
const REFERENCE_HINT: &str = "call `reference` with `tool: \"users\"` for every action and field";

/// The `telegram` field of `add_user`: absent yields `None`, a bare number is the id.
fn optional_binding_value(args: &serde_json::Value, key: &str) -> anyhow::Result<Option<String>> {
    match args.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value) if value.is_i64() || value.is_u64() => Ok(Some(value.to_string())),
        Some(_) => Ok(Some(super::get_str(args, key)?.to_string())),
    }
}

/// The `add_user` answer: the account half is always true; the personal-workspace half is partial
/// only when it did not happen.
fn add_user_answer(outcome: AddUserOutcome, name: &str, answer: String) -> ToolAnswer {
    match outcome {
        AddUserOutcome::Complete => ToolAnswer::done(answer),
        AddUserOutcome::WithoutPersonalWorkspace => ToolAnswer::partial(format!(
            "{answer} {}",
            crate::users::missing_personal_workspace_note(name)
        )),
    }
}

/// This tool's schema, built once: handed out by copy and read by the guard.
fn schema() -> &'static serde_json::Value {
    static SCHEMA: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(build_schema);
    &SCHEMA
}

fn build_schema() -> serde_json::Value {
    super::tool_params_schema(
        &json!({
            "action": {
                "type": "string",
                "enum": [
                    "add_user",
                    "delete_user",
                    "list_users",
                    "bind_telegram",
                    "unbind_telegram",
                    "grant_tool",
                    "revoke_tool",
                    "list_grants",
                    "grant_mcp",
                    "revoke_mcp",
                ],
                "description": "Which action. Call `reference` with `tool: \"users\"` for every action and field in full."
            },
            "name": string_property("(add_user) The account's name, also its folder."),
            "telegram": string_property(
                "(add_user) Its Telegram @username or numeric id; omit for an account with no way \
                 in yet."
            ),
            "handle": string_property(
                "(bind_telegram) The @username or numeric id to bind — the owner's own, or a guest \
                 named by `user`."
            ),
            "user": string_property(
                "(delete_user / unbind_telegram / grant_tool / revoke_tool / grant_mcp / revoke_mcp) \
                 The account. `bind_telegram` defaults to the owner and `list_grants` to every \
                 account; `grant_tool`, `revoke_tool`, `grant_mcp` and `revoke_mcp` take exactly \
                 one of `user` or `role`."
            ),
            "tool": string_property(crate::prompt::load_prompt("tool/users_grant_entry.md").trim_end()),
            "server": string_property(
                "(grant_mcp / revoke_mcp) The MCP connection's name, as the MCP catalogue lists it."
            ),
            "role": string_property(
                "(grant_tool / revoke_tool / grant_mcp / revoke_mcp) The custom role that receives \
                 the grant; give exactly one of `user` or `role`."
            ),
        }),
        &["action"],
    )
}

/// The single target — an account or a custom role — of a grant operation.
enum GrantTarget {
    User(String),
    Role(String),
}

/// Read the one target (`user` or `role`) a grant operation works on.
fn grant_target(args: &serde_json::Value) -> anyhow::Result<GrantTarget> {
    match (
        super::get_opt_named_str(args, "user")?,
        super::get_opt_named_str(args, "role")?,
    ) {
        (Some(user), None) => Ok(GrantTarget::User(user.to_string())),
        (None, Some(role)) => Ok(GrantTarget::Role(role.to_string())),
        _ => Err(err("usage: give exactly one of `user` or `role`")),
    }
}

/// What applying one grant entry did to an account or custom role.
enum GrantOutcome {
    /// The account does not exist; a revoke is a no-op, a grant reports it missing.
    NoTarget,
    Unchanged,
    Changed,
}

/// Apply one entry to an account or custom role, notifying a live session on a change.
async fn apply_grant(
    target: &GrantTarget,
    entry: &str,
    granted: bool,
) -> anyhow::Result<GrantOutcome> {
    match target {
        GrantTarget::User(user) => match crate::users::store()
            .update_grant_entry(user, entry, granted)
            .await?
        {
            GrantChange::NoUser => Ok(GrantOutcome::NoTarget),
            GrantChange::Unchanged => Ok(GrantOutcome::Unchanged),
            GrantChange::Changed => {
                crate::tools::custom::notify_grant_change(user, entry, granted).await;
                Ok(GrantOutcome::Changed)
            }
        },
        GrantTarget::Role(role) => {
            let changed = crate::tools::grants::set_role_grant(role, entry, granted).await?;
            Ok(if changed {
                GrantOutcome::Changed
            } else {
                GrantOutcome::Unchanged
            })
        }
    }
}

/// The one missing-account refusal a grant reports, with its remedy.
fn missing_user_for_grant(user: &str) -> anyhow::Error {
    err(format!(
        "not-found: no user '{user}' — hint: grants need an existing user; create them first"
    ))
}

pub(crate) struct UsersTool;

#[async_trait]
impl Tool for UsersTool {
    fn name(&self) -> &'static str {
        "users"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        schema().clone()
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        Ok(self.answer(args).await?.text)
    }

    async fn execute_answer(
        &self,
        _ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<ToolAnswer> {
        self.answer(args).await
    }
}

impl UsersTool {
    /// The one dispatch both faces of the tool go through: `execute` renders it to its text and
    /// [`Tool::execute_answer`] hands it over with the partiality flag a command-line caller reads.
    ///
    /// `add_user` alone can half-succeed — the account is created whatever happens, its personal
    /// workspace folder separately — so it builds its own answer; every other action happens in
    /// full or fails.
    async fn answer(&self, args: serde_json::Value) -> anyhow::Result<ToolAnswer> {
        super::refuse_unknown_fields(schema(), &args, REFERENCE_HINT)?;
        match super::get_str(&args, "action")? {
            "add_user" => self.answer_add_user(args).await,
            "delete_user" => Ok(ToolAnswer::done(self.exec_delete_user(args).await?)),
            "list_users" => Ok(ToolAnswer::done(self.exec_list_users().await?)),
            "bind_telegram" => Ok(ToolAnswer::done(self.exec_bind_telegram(args).await?)),
            "unbind_telegram" => Ok(ToolAnswer::done(self.exec_unbind_telegram(args).await?)),
            "grant_tool" => Ok(ToolAnswer::done(self.exec_grant_tool(args).await?)),
            "revoke_tool" => Ok(ToolAnswer::done(self.exec_revoke_tool(args).await?)),
            "list_grants" => Ok(ToolAnswer::done(self.exec_list_grants(args).await?)),
            "grant_mcp" => Ok(ToolAnswer::done(self.exec_grant_mcp(args, true).await?)),
            "revoke_mcp" => Ok(ToolAnswer::done(self.exec_grant_mcp(args, false).await?)),
            other => Err(err(format!("unknown action '{other}' — {REFERENCE_HINT}"))),
        }
    }

    /// Remove an account's Telegram binding; idempotent.
    async fn exec_unbind_telegram(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let user = super::get_str(&args, "user")?;
        let store = crate::users::store();
        if !store.user_exists(user).await? {
            return Err(err(format!("not-found: no user '{user}'")));
        }
        Ok(if telegram::unbind(user).await? {
            format!(
                "Unbound {user}'s Telegram account — messages from it no longer reach the service."
            )
        } else {
            format!("{user} held no Telegram binding; nothing was removed.")
        })
    }

    /// Delete an account and its channel bindings, naming what stays on disk.
    async fn exec_delete_user(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let user = super::get_str(&args, "user")?;
        // The admin is the owner: deleting it would take away the only way in.
        if user == ADMIN_USER_NAME {
            return Err(err(format!(
                "'{user}' is the owner's own account and cannot be deleted — bind or unbind it, \
                 but it is the account the service answers"
            )));
        }
        let store = crate::users::store();
        if !store.user_exists(user).await? {
            return Err(err(format!("not-found: no user '{user}'")));
        }
        store.delete_user(user).await?;
        let folder = crate::users::personal_workspace_path(user);
        Ok(format!(
            "Deleted account '{user}' and its channel bindings. What stays on disk: its sessions \
             and chat history, and its personal workspace folder '{}' with everything in it — \
             nothing was removed from there.",
            folder.display()
        ))
    }

    async fn exec_list_users(&self) -> anyhow::Result<String> {
        let users = crate::users::store().list_users().await?;
        if users.is_empty() {
            return Ok("No accounts exist.".to_string());
        }
        Ok(users
            .iter()
            .map(|entry| {
                let binding = match telegram::of(&entry.record.channels) {
                    Some(bound) => telegram::describe(&bound.identifier),
                    None => "no Telegram binding — no way in yet".to_string(),
                };
                let role = if entry.record.name == ADMIN_USER_NAME {
                    "owner"
                } else {
                    "guest"
                };
                format!("{} ({role}): {binding}", entry.record.name)
            })
            .collect::<Vec<String>>()
            .join("\n"))
    }

    /// Bind an account's Telegram identity; the owner's account is the default target. The target
    /// is checked first, so a guessed name is a plain not-found.
    async fn exec_bind_telegram(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let value = optional_binding_value(&args, "handle")?.ok_or_else(|| {
            err("usage: missing required argument \"handle\" — the Telegram @username or numeric id")
        })?;
        let user = super::get_opt_named_str(&args, "user")?.unwrap_or(ADMIN_USER_NAME);
        let store = crate::users::store();
        if !store.user_exists(user).await? {
            return Err(err(format!("not-found: no user '{user}'")));
        }

        let identifier = telegram::bind(user, &value).await?;

        Ok(format!(
            "Bound Telegram {} to '{user}'. Messages sent to the bot from that account will now \
             be routed there{}.",
            telegram::describe(&identifier),
            if user == ADMIN_USER_NAME {
                ""
            } else {
                " — a guest chats with the Assistant agent only"
            }
        ))
    }

    /// Create guest account `name` and bind it when `telegram` is given; the answer is partial when
    /// only the account was made.
    async fn answer_add_user(&self, args: serde_json::Value) -> anyhow::Result<ToolAnswer> {
        let name = super::get_str(&args, "name")?;
        let value = optional_binding_value(&args, "telegram")?;

        // The name IS the admin marker, so the reserved name is refused before any store access.
        crate::users::refuse_admin_name(name)?;

        let store = crate::users::store();
        let exists = store.user_exists(name).await?;
        // A name that exists and already holds a binding cannot be completed by a retry.
        if exists && let Some(existing) = telegram::binding(name).await? {
            return Err(err(format!(
                "A user named '{name}' already exists, with the Telegram binding {} — remove \
                 that binding with `unbind_telegram` first, then attach the new one",
                telegram::describe(&existing)
            )));
        }

        let Some(value) = value else {
            // No binding: the account has no way in until one is attached.
            let outcome = store.add_user(name).await?;
            let answer = if exists {
                format!("The account '{name}' already exists and holds no Telegram binding.")
            } else {
                format!(
                    "Created guest account '{name}' with no Telegram binding — they have no way \
                     in yet. Bind their Telegram account when you know their @username or numeric \
                     id, and ask them to send /start to the bot."
                )
            };
            return Ok(add_user_answer(outcome, name, answer));
        };

        // Guard the reserved sentinel, the service identities, an existing binding and a value
        // owned by another account.
        let identifier = telegram::validate(name, &value).await?;

        let outcome = store.add_user(name).await?;
        telegram::attach(name, &identifier).await?;

        let bound = telegram::describe(&identifier);
        let account = if exists {
            format!("Bound {bound} to the existing user '{name}'.")
        } else {
            format!("Created guest account '{name}' and bound {bound} to them.")
        };
        let answer = format!(
            "{account} Ask them to send /start to the bot in Telegram so the binding takes effect."
        );
        Ok(add_user_answer(outcome, name, answer))
    }

    async fn exec_grant_tool(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let tool = super::get_str(&args, "tool")?;
        let target = grant_target(&args)?;
        // Validation is the store's: an account grant checks the account first, then the entry's
        // grammar and its named targets; a custom role's entries are checked by `set_role_grant`.
        let outcome = apply_grant(&target, tool, true).await?;
        match target {
            GrantTarget::User(user) => {
                if matches!(outcome, GrantOutcome::NoTarget) {
                    return Err(missing_user_for_grant(&user));
                }
                let grants = crate::users::store().get_grants(&user).await?;
                Ok(format!(
                    "Granted tool '{tool}' to '{user}'. Their tools are now: {}.",
                    crate::users::render_grants(&grants)
                ))
            }
            GrantTarget::Role(role) => Ok(if matches!(outcome, GrantOutcome::Changed) {
                format!("Granted tool '{tool}' to custom role '{role}'.")
            } else {
                format!("'{tool}' is already granted to custom role '{role}' — nothing changed.")
            }),
        }
    }

    async fn exec_revoke_tool(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let tool = super::get_str(&args, "tool")?;
        let target = grant_target(&args)?;
        let outcome = apply_grant(&target, tool, false).await?;
        match target {
            GrantTarget::User(user) => {
                match outcome {
                    // A missing user is not an error, but a revoke that touched nothing is a false
                    // confirmation.
                    GrantOutcome::NoTarget => {
                        return Ok(format!("No user '{user}' — nothing was revoked."));
                    }
                    // Likewise a name that was not granted: the answer says nothing was revoked.
                    GrantOutcome::Unchanged => {
                        return Ok(format!(
                            "'{tool}' is not granted to '{user}' — nothing was revoked."
                        ));
                    }
                    GrantOutcome::Changed => {}
                }
                let grants = crate::users::store().get_grants(&user).await?;
                Ok(format!(
                    "Revoked tool '{tool}' from '{user}'. Their tools are now: {}.",
                    crate::users::render_grants(&grants)
                ))
            }
            GrantTarget::Role(role) => Ok(if matches!(outcome, GrantOutcome::Changed) {
                format!("Revoked tool '{tool}' from custom role '{role}'.")
            } else {
                format!("'{tool}' is not granted to custom role '{role}' — nothing was revoked.")
            }),
        }
    }

    async fn exec_list_grants(&self, args: serde_json::Value) -> anyhow::Result<String> {
        // Refuse a wrong-typed user before the store is touched.
        let user = super::get_opt_str_strict(&args, "user")?;
        let store = crate::users::store();
        let Some(user) = user else {
            let all = store.list_grants().await?;
            if all.is_empty() {
                return Ok("No tools are granted to any user.".to_string());
            }
            return Ok(all
                .iter()
                .map(|(user, grants)| format!("{user}: {}", crate::users::render_grants(grants)))
                .collect::<Vec<String>>()
                .join("\n"));
        };
        let grants = store.get_grants(user).await?;
        if grants.is_empty() {
            // "No grants" and "no such user" read the same, and the first would be false.
            if !store.user_exists(user).await? {
                return Ok(format!("No user '{user}' — nothing to list."));
            }
            return Ok(format!("No tools are granted to {user}."));
        }
        Ok(format!("{user}: {}", crate::users::render_grants(&grants)))
    }

    /// Grant or revoke one MCP connection on an account or a custom role; exactly one target.
    async fn exec_grant_mcp(&self, args: serde_json::Value, grant: bool) -> anyhow::Result<String> {
        let server = super::get_str(&args, "server")?;
        let target = grant_target(&args)?;
        let grant_entry = crate::tools::grants::connection_entry(server);
        let outcome = apply_grant(&target, &grant_entry, grant).await?;
        match target {
            GrantTarget::User(user) => match outcome {
                GrantOutcome::NoTarget if grant => Err(missing_user_for_grant(&user)),
                GrantOutcome::NoTarget => Ok(format!("No user '{user}' — nothing was revoked.")),
                GrantOutcome::Unchanged if grant => Ok(format!(
                    "'{server}' is already granted to {user} — nothing changed."
                )),
                GrantOutcome::Unchanged => Ok(format!(
                    "'{server}' is not granted to '{user}' — nothing was revoked."
                )),
                GrantOutcome::Changed if grant => Ok(format!("'{server}' is granted to {user}.")),
                GrantOutcome::Changed => Ok(format!("'{server}' is revoked from {user}.")),
            },
            GrantTarget::Role(role) => {
                Ok(match (grant, matches!(outcome, GrantOutcome::Changed)) {
                    (true, true) => format!("'{server}' is granted to custom role '{role}'."),
                    (true, false) => format!(
                        "'{server}' is already granted to custom role '{role}' — nothing changed."
                    ),
                    (false, true) => format!("'{server}' is revoked from custom role '{role}'."),
                    (false, false) => format!(
                        "'{server}' is not granted to custom role '{role}' — nothing was revoked."
                    ),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::custom::AccountTools;
    use crate::workspace::test_ws;
    use serde_json::json;

    /// A gated built-in granted here reaches the guest's own turn, and a revoke takes it out.
    #[tokio::test]
    async fn a_granted_builtin_reaches_the_guest_turn_and_revoking_takes_it_back() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        let guest = "granted_builtin_guest";
        crate::users::store()
            .add_user(guest)
            .await
            .expect("create the guest account");
        let sessions = std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default());
        // The guest's own turn, built from what the store answers.
        let held = || async {
            crate::Role::Assistant
                .tools(&ws, &AccountTools::of(guest).await, sessions.clone())
                .iter()
                .any(|built| built.name() == "image_gen")
        };

        let answer = tool
            .execute(
                &ws,
                json!({ "action": "grant_tool", "user": guest, "tool": "image_gen" }),
            )
            .await
            .expect("a grant of a gated built-in is recorded");
        assert!(
            answer.contains("Granted tool 'image_gen'"),
            "the answer must report the grant, got: {answer}"
        );
        assert!(
            held().await,
            "the guest's own turn must hold `image_gen` once granted"
        );

        let answer = tool
            .execute(
                &ws,
                json!({ "action": "revoke_tool", "user": guest, "tool": "image_gen" }),
            )
            .await
            .expect("a revocation of a gated built-in is recorded");
        assert!(
            answer.contains("Revoked tool 'image_gen'"),
            "the answer must report the revocation, got: {answer}"
        );
        assert!(
            !held().await,
            "the guest's own turn must not hold `image_gen` once revoked"
        );
    }

    /// A revoke of a name the list does not hold answers honestly.
    #[tokio::test]
    async fn an_unstorable_grant_entry_is_never_reported_as_a_permission() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        let guest = "unstorable_grant_guest";
        crate::users::store()
            .add_user(guest)
            .await
            .expect("create the guest account");

        // A name the list can never hold and one never granted: neither is a revocation.
        for name in ["web_search", "agents:send:branch", "never_granted"] {
            let answer = tool
                .execute(
                    &ws,
                    json!({ "action": "revoke_tool", "user": guest, "tool": name }),
                )
                .await
                .expect("a revoke of an absent grant is answered, not refused");
            assert!(
                answer.contains("nothing was revoked"),
                "'{name}' must not be reported as revoked, got: {answer}"
            );
        }

        // A stored entry the list does not act on still shows, flagged. Seeding it directly bypasses the
        // current grammar, as a store written by an older build can hold it.
        crate::users::store()
            .conn
            .execute(
                "UPDATE users SET granted_tools = ?1 WHERE name = ?2",
                crate::db::params!(
                    serde_json::to_string(&["agents:send:branch"]).unwrap(),
                    guest
                ),
            )
            .await
            .expect("seed the entry the list does not act on");
        let answer = tool
            .execute(&ws, json!({ "action": "list_grants", "user": guest }))
            .await
            .expect("the list is answered");
        assert!(
            answer.contains("agents:send:branch") && answer.contains("granted nothing"),
            "the inert entry must be listed and flagged, got: {answer}"
        );

        // The flagged entry can be revoked by its exact spelling.
        let revoked = tool
            .execute(
                &ws,
                json!({ "action": "revoke_tool", "user": guest, "tool": "agents:send:branch" }),
            )
            .await
            .expect("an inert stored entry is cleanable");
        assert!(
            revoked.contains("Revoked tool 'agents:send:branch'"),
            "the inert entry must be revoked, got: {revoked}"
        );
        let listed = tool
            .execute(&ws, json!({ "action": "list_grants", "user": guest }))
            .await
            .expect("the list is answered");
        assert!(
            listed.contains("No tools are granted to"),
            "the cleaned-up account holds nothing, got: {listed}"
        );
    }

    /// The account lifecycle as an owner meets it: created, bound, listed, unbound, deleted.
    #[tokio::test]
    async fn an_account_lives_through_creation_binding_and_deletion() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        let name = "probe_guest";
        let handle = "77700042";

        let created = tool
            .execute(&ws, json!({ "action": "add_user", "name": name }))
            .await
            .unwrap();
        assert!(created.contains("no way in yet"), "{created}");
        let store = crate::users::store();
        assert!(store.user_exists(name).await.unwrap());
        assert_eq!(
            telegram::binding(name).await.unwrap(),
            None,
            "an account created without a binding holds none"
        );

        let listed = tool
            .execute(&ws, json!({ "action": "list_users" }))
            .await
            .unwrap();
        assert!(
            listed.contains(&format!("{name} (guest): no Telegram binding")),
            "{listed}"
        );

        let bound = tool
            .execute(
                &ws,
                json!({ "action": "bind_telegram", "user": name, "handle": handle }),
            )
            .await
            .unwrap();
        assert!(bound.contains(name) && bound.contains(handle), "{bound}");
        assert_eq!(
            telegram::binding(name).await.unwrap().as_deref(),
            Some(handle)
        );

        // A guessed account is a plain not-found.
        let missing = tool
            .execute(
                &ws,
                json!({ "action": "bind_telegram", "user": "no_such_guest", "handle": "77700043" }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("not-found: no user 'no_such_guest'"),
            "{missing}"
        );

        let unbound = tool
            .execute(&ws, json!({ "action": "unbind_telegram", "user": name }))
            .await
            .unwrap();
        assert!(unbound.contains("no longer reach"), "{unbound}");
        assert_eq!(telegram::binding(name).await.unwrap(), None);

        let deleted = tool
            .execute(&ws, json!({ "action": "delete_user", "user": name }))
            .await
            .unwrap();
        assert!(
            deleted.contains(name) && deleted.contains("personal workspace folder"),
            "a deletion names what it leaves on disk: {deleted}"
        );
        assert!(!store.user_exists(name).await.unwrap());

        let owner = tool
            .execute(
                &ws,
                json!({ "action": "delete_user", "user": ADMIN_USER_NAME }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(owner.contains("cannot be deleted"), "{owner}");
    }

    /// The account is still created and the answer says so, partial.
    #[tokio::test]
    async fn add_user_answers_a_partial_result_when_the_folder_cannot_be_created() {
        crate::util::test::init_test_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        // A file where the folder must go makes `create_dir_all` fail.
        let name = "FolderRefusedGuest";
        let marker = crate::users::personal_workspace_path(name);
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, b"a file, not a folder").unwrap();

        let answer = tool
            .execute_answer(
                &ws,
                json!({ "action": "add_user", "name": name, "telegram": "@folder_refused" }),
            )
            .await
            .unwrap();

        assert!(
            answer.partial,
            "a folder that was not created is not a whole success, got: {}",
            answer.text
        );
        assert!(
            answer
                .text
                .contains("Created guest account 'FolderRefusedGuest'"),
            "the account half must still be reported: {}",
            answer.text
        );
        assert!(
            answer
                .text
                .contains(&crate::users::missing_personal_workspace_note(name)),
            "the partial answer must explain the missing folder: {}",
            answer.text
        );
        assert!(
            crate::users::store().user_exists(name).await.unwrap(),
            "the account exists even though its folder does not"
        );

        std::fs::remove_file(&marker).unwrap();
    }

    /// An MCP grant or revoke that changes nothing says so, for accounts and custom roles alike.
    #[tokio::test]
    async fn an_unchanged_mcp_grant_or_revoke_says_so() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        let server = "probe_mcp_grant";
        crate::mcp::store::store()
            .upsert(
                server,
                crate::mcp::store::ServerKind::Remote,
                "https://example.com/mcp",
                &[],
                &[],
            )
            .await
            .expect("create the connection");
        let guest = "mcp_grant_guest";
        crate::users::store()
            .add_user(guest)
            .await
            .expect("create the guest account");
        let role = "mcp_grant_role";
        crate::custom_role::create(
            role,
            "A probe role.",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .expect("create the custom role");

        for (call, expected) in [
            (
                json!({ "action": "grant_mcp", "server": server, "user": guest }),
                format!("'{server}' is granted to {guest}."),
            ),
            (
                json!({ "action": "grant_mcp", "server": server, "user": guest }),
                "already granted".to_string(),
            ),
            (
                json!({ "action": "revoke_mcp", "server": server, "user": guest }),
                format!("'{server}' is revoked from {guest}."),
            ),
            (
                json!({ "action": "revoke_mcp", "server": server, "user": guest }),
                "nothing was revoked".to_string(),
            ),
            (
                json!({ "action": "grant_mcp", "server": server, "role": role }),
                format!("'{server}' is granted to custom role '{role}'."),
            ),
            (
                json!({ "action": "grant_mcp", "server": server, "role": role }),
                "already granted".to_string(),
            ),
            (
                json!({ "action": "revoke_mcp", "server": server, "role": role }),
                format!("'{server}' is revoked from custom role '{role}'."),
            ),
            (
                json!({ "action": "revoke_mcp", "server": server, "role": role }),
                "nothing was revoked".to_string(),
            ),
        ] {
            let answer = tool
                .execute(&ws, call.clone())
                .await
                .unwrap_or_else(|e| panic!("{call}: {e}"));
            assert!(
                answer.contains(&expected),
                "{call} must answer with '{expected}', got: {answer}"
            );
        }

        let updated = crate::custom_role::get(role)
            .await
            .expect("read the role")
            .expect("the role exists");
        assert!(updated.tools.is_empty(), "the revoked connection is gone");

        // A missing account is a refusal on a grant and an honest "nothing was revoked" on a revoke.
        let err = tool
            .execute(
                &ws,
                json!({ "action": "grant_mcp", "server": server, "user": "no_such_guest" }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("not-found: no user"), "{err}");
        let answer = tool
            .execute(
                &ws,
                json!({ "action": "revoke_mcp", "server": server, "user": "no_such_guest" }),
            )
            .await
            .expect("a missing account is answered, not refused");
        assert!(answer.contains("nothing was revoked"), "{answer}");
    }

    /// Account grants carry `agents` kinds; a kind is added or removed without rewriting the rest,
    /// and `send:role:<name>` assigns an existing custom role.
    #[tokio::test]
    async fn granular_agents_kinds_are_granted_and_revoked_by_kind() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        let guest = "granular_agents_guest";
        crate::users::store().add_user(guest).await.unwrap();
        crate::custom_role::create(
            "granular_probe_role",
            "p",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();

        tool.execute(
            &ws,
            json!({ "action": "grant_tool", "user": guest, "tool": "agents:list,send:admin" }),
        )
        .await
        .expect("the entry is recorded");
        assert_eq!(
            crate::users::store().get_grants(guest).await.unwrap(),
            vec!["agents:list,send:admin".to_string()]
        );

        tool.execute(
            &ws,
            json!({
                "action": "grant_tool",
                "user": guest,
                "tool": "agents:send:role:granular_probe_role"
            }),
        )
        .await
        .expect("the role assignment is recorded");
        let account = AccountTools::of(guest).await;
        assert!(
            account
                .agents_kinds()
                .contains(&crate::tools::agents::AgentsKind::SendRoleNamed(
                    "granular_probe_role".to_string()
                ))
        );
        assert!(
            account
                .agents_kinds()
                .contains(&crate::tools::agents::AgentsKind::SendAdmin),
            "the earlier kind stays"
        );

        tool.execute(
            &ws,
            json!({ "action": "revoke_tool", "user": guest, "tool": "agents:send:admin" }),
        )
        .await
        .expect("one kind is removed");
        assert_eq!(
            crate::users::store().get_grants(guest).await.unwrap(),
            vec!["agents:list,send:role:granular_probe_role".to_string()]
        );

        // A role is granted through the same action.
        tool.execute(
            &ws,
            json!({
                "action": "grant_tool",
                "role": "granular_probe_role",
                "tool": "agents:send:branch"
            }),
        )
        .await
        .expect("a custom role entry is recorded");
        let role = crate::custom_role::get("granular_probe_role")
            .await
            .unwrap()
            .unwrap();
        assert!(
            role.tools.iter().any(|entry| entry == "agents:send:branch"),
            "{:?}",
            role.tools
        );

        // An `mcp:<server>` entry names an existing connection, as `grant_mcp` requires.
        let err = tool
            .execute(
                &ws,
                json!({
                    "action": "grant_tool",
                    "user": guest,
                    "tool": "mcp:no_such_connection"
                }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no MCP server named"), "{err}");
        // A custom role's connection entry names an existing connection too.
        let err = tool
            .execute(
                &ws,
                json!({
                    "action": "grant_tool",
                    "role": "granular_probe_role",
                    "tool": "mcp:no_such_connection"
                }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no MCP server named"), "{err}");
        // The single target is validated before the connection or the entry is looked at.
        for call in [
            json!({ "action": "grant_tool", "tool": "mcp:no_such_connection" }),
            json!({
                "action": "grant_tool",
                "user": guest,
                "role": "granular_probe_role",
                "tool": "mcp:no_such_connection"
            }),
        ] {
            let err = tool.execute(&ws, call).await.unwrap_err().to_string();
            assert!(err.contains("exactly one"), "{err}");
        }
        assert!(
            crate::users::store()
                .get_grants(guest)
                .await
                .unwrap()
                .iter()
                .all(|entry| !entry.contains("no_such_connection")),
            "the refused entry is not recorded"
        );

        // A missing account is reported before an assigned role it names is looked up.
        let err = tool
            .execute(
                &ws,
                json!({
                    "action": "grant_tool",
                    "user": "granular_missing_user",
                    "tool": "agents:send:role:no_such_role"
                }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no user 'granular_missing_user'"), "{err}");
        // The same holds for a missing connection, through either grant action.
        for call in [
            json!({
                "action": "grant_mcp",
                "server": "no_such_connection",
                "user": "granular_missing_user"
            }),
            json!({
                "action": "grant_tool",
                "user": "granular_missing_user",
                "tool": "mcp:no_such_connection"
            }),
        ] {
            let err = tool.execute(&ws, call).await.unwrap_err().to_string();
            assert!(err.contains("no user 'granular_missing_user'"), "{err}");
        }
        let answer = tool
            .execute(
                &ws,
                json!({
                    "action": "revoke_mcp",
                    "server": "no_such_connection",
                    "user": "granular_missing_user"
                }),
            )
            .await
            .expect("a missing account is answered, not refused");
        assert!(answer.contains("nothing was revoked"), "{answer}");

        // A `custom:<script>` grant needs the script the shared folder serves, for either holder.
        let shared = crate::tools::custom::shared_dir();
        std::fs::create_dir_all(&shared).unwrap();
        let script = "granular_probe_script";
        let probe = shared.join(format!("{script}.ts"));
        std::fs::write(&probe, "// @description Granular probe.\n").unwrap();
        tool.execute(
            &ws,
            json!({ "action": "grant_tool", "user": guest, "tool": format!("custom:{script}") }),
        )
        .await
        .expect("an existing script is granted");
        assert!(
            crate::users::store()
                .get_grants(guest)
                .await
                .unwrap()
                .iter()
                .any(|entry| entry == &format!("custom:{script}")),
            "the script entry is recorded"
        );
        let err = tool
            .execute(
                &ws,
                json!({ "action": "grant_tool", "user": guest, "tool": "custom:no_such_script" }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("custom tool 'no_such_script' is not available"),
            "{err}"
        );
        let err = tool
            .execute(
                &ws,
                json!({
                    "action": "grant_tool",
                    "role": "granular_probe_role",
                    "tool": "custom:no_such_script"
                }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("custom tool 'no_such_script' is not available to a custom role"),
            "{err}"
        );
        std::fs::remove_file(&probe).unwrap();
    }
}
