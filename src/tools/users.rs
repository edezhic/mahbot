//! The product's accounts surface — the admin Assistant's one way to manage users, their Telegram
//! bindings and every grant: tool grants to accounts, and MCP connections granted to accounts or
//! custom roles. Settings and setup stay in `config`; custom-role definitions live in `agents`.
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
                 account; `grant_mcp` and `revoke_mcp` take `user` or `role`."
            ),
            "tool": string_property(
                "(grant_tool / revoke_tool) The tool's name — `agents`, `image_gen`, `video_gen`, \
                 or a script in the 'shared' folder of your personal workspace."
            ),
            "server": string_property(
                "(grant_mcp / revoke_mcp) The MCP connection's name, as the MCP catalogue lists it."
            ),
            "role": string_property(
                "(grant_mcp / revoke_mcp) The custom role that receives the connection; give \
                 exactly one of `user` or `role`."
            ),
        }),
        &["action"],
    )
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
        let user = super::get_str(&args, "user")?;
        let tool = super::get_str(&args, "tool")?;
        // A grant names a grantable built-in or a script in the shared folder; a name that could
        // never resolve is a typo.
        if let Some(refusal) = crate::tools::custom::grant_refusal(tool) {
            return Err(err(format!("usage: {refusal}")));
        }

        let store = crate::users::store();
        match store.add_grant(user, tool).await? {
            GrantChange::NoUser => {
                return Err(err(format!(
                    "not-found: no user '{user}' — hint: grants need an existing user; create \
                     them first"
                )));
            }
            // An idempotent re-grant changes nothing to announce.
            GrantChange::Unchanged => {}
            GrantChange::Changed => {
                crate::tools::custom::notify_grant_change(user, tool, true).await;
            }
        }
        let grants = store.get_grants(user).await?;
        Ok(format!(
            "Granted tool '{tool}' to '{user}'. Their tools are now: {}.",
            crate::users::render_grants(&grants)
        ))
    }

    async fn exec_revoke_tool(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let user = super::get_str(&args, "user")?;
        let tool = super::get_str(&args, "tool")?;

        let store = crate::users::store();
        match store.remove_grant(user, tool).await? {
            // A missing user is not an error, but a revoke that touched nothing is a false
            // confirmation.
            GrantChange::NoUser => {
                return Ok(format!("No user '{user}' — nothing was revoked."));
            }
            // Likewise a name that was not granted: the answer says nothing was revoked.
            GrantChange::Unchanged => {
                return Ok(format!(
                    "'{tool}' is not granted to '{user}' — nothing was revoked."
                ));
            }
            GrantChange::Changed => {
                crate::tools::custom::notify_grant_change(user, tool, false).await;
            }
        }
        let grants = store.get_grants(user).await?;
        Ok(format!(
            "Revoked tool '{tool}' from '{user}'. Their tools are now: {}.",
            crate::users::render_grants(&grants)
        ))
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
        crate::mcp::store::store().require(server).await?;
        let grant_entry = crate::tools::grants::connection_entry(server);
        match (
            super::get_opt_named_str(&args, "user")?,
            super::get_opt_named_str(&args, "role")?,
        ) {
            (Some(user), None) => {
                let outcome = if grant {
                    crate::users::store().add_grant(user, &grant_entry).await?
                } else {
                    crate::users::store()
                        .remove_grant(user, &grant_entry)
                        .await?
                };
                match outcome {
                    GrantChange::NoUser if grant => {
                        return Err(err(format!(
                            "not-found: no user '{user}' — hint: grants need an existing user; \
                             create them first"
                        )));
                    }
                    GrantChange::NoUser => {
                        return Ok(format!("No user '{user}' — nothing was revoked."));
                    }
                    GrantChange::Unchanged if grant => {
                        return Ok(format!(
                            "'{server}' is already granted to {user} — nothing changed."
                        ));
                    }
                    GrantChange::Unchanged => {
                        return Ok(format!(
                            "'{server}' is not granted to '{user}' — nothing was revoked."
                        ));
                    }
                    GrantChange::Changed => {
                        // The notice every grant path sends, so a live session is told at once.
                        crate::tools::custom::notify_grant_change(user, &grant_entry, grant).await;
                    }
                }
                Ok(if grant {
                    format!("'{server}' is granted to {user}.")
                } else {
                    format!("'{server}' is revoked from {user}.")
                })
            }
            (None, Some(role)) => {
                let changed =
                    crate::tools::grants::set_role_grant(role, &grant_entry, grant).await?;
                Ok(match (grant, changed) {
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
            _ => Err(err("usage: give exactly one of `user` or `role`")),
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
        let _guard = crate::util::test::lock_and_init_management_stores().await;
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
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let tool = UsersTool;
        let ws = test_ws("/tmp/test_ws");
        let guest = "unstorable_grant_guest";
        crate::users::store()
            .add_user(guest)
            .await
            .expect("create the guest account");

        // A name the list can never hold and one never granted: neither is a revocation.
        for name in ["web_search", "agents:research:quick", "never_granted"] {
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

        // A stored entry the list does not act on still shows, flagged.
        crate::users::store()
            .add_grant(guest, "agents:research:quick")
            .await
            .expect("seed the entry the list does not act on");
        let answer = tool
            .execute(&ws, json!({ "action": "list_grants", "user": guest }))
            .await
            .expect("the list is answered");
        assert!(
            answer.contains("agents:research:quick") && answer.contains("granted nothing"),
            "the inert entry must be listed and flagged, got: {answer}"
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
        let _guard = crate::util::test::lock_and_init_management_stores().await;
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
}
