//! Per-account identity and channel bindings, in two tables of the consolidated database
//! (`core.db`): `users` (`name`, `granted_tools`, `memory_inventory_day`) and `user_channels` (a
//! channel+identifier bound to an account, with its `reply_target`).
//!
//! Identity is independent of any channel: changing a Telegram `@username` changes nothing.
//!
//! The admin is the one account named [`ADMIN_USER_NAME`] ([`is_admin_name`]); every other is a
//! guest, and all route to the single Assistant, so none stores a role.
//!
//! A name is the identity AND the personal-workspace folder, so a new name is refused when it
//! collides with an existing one once case and Unicode composition are ignored. Every account's
//! workspace is `~/.mahbot/userspaces/<name>/`, computed on the fly — no `workspaces` row, no
//! board pipeline, maintainer or diagnostics discovery.

use crate::Role;
use crate::Workspace;
use crate::WorkspaceStatus;
use crate::db::{self, TxGuard};
use crate::util::UnwrapPoison;
use anyhow::{Context as _, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use tracing::{error, warn};

pub(crate) mod telegram;

pub(crate) use telegram::resolve_sender;

/// The app's own admin account, the single owner identity the GUI acts as; seeded by
/// [`UserStore::ensure_admin_user`].
pub(crate) const ADMIN_USER_NAME: &str = "admin";

crate::define_store! {
    pub static USER_STORE: UserStore,
    post_open = ensure_admin_user,
    expect = "USER_STORE not initialized — call init_all_stores() first",
}

/// The global store, or `None` while boot has not brought it up: the bring-up's own failure reports
/// need it before [`USER_STORE`] is set, and [`store`] panics.
#[must_use]
pub(crate) fn store_if_ready() -> Option<&'static UserStore> {
    USER_STORE.get()
}

crate::columns! {
    USERS_COLUMNS [USERS] {
        NAME                => "name",
        GRANTED_TOOLS       => "granted_tools",
    }
}

crate::columns! {
    USER_CHANNEL_COLUMNS [UC] {
        CHANNEL      => "channel",
        IDENTIFIER   => "identifier",
        REPLY_TARGET => "reply_target",
    }
}

/// The row is in place when [`UserStore::add_user`] returns `Ok`; the personal folder is a second
/// thing that call tries, which the name rule or the platform can refuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddUserOutcome {
    Complete,
    WithoutPersonalWorkspace,
}

impl UserStore {
    /// Auto-create the admin account on a fresh database: idempotent, and the product's seeding
    /// path for the reserved name. [`UserStore::add_user`] itself exempts that name from the
    /// collision check, so callers must refuse it first through [`refuse_admin_name`].
    pub(crate) async fn ensure_admin_user(&self) -> Result<()> {
        if !self.user_exists(ADMIN_USER_NAME).await? {
            self.add_user(ADMIN_USER_NAME).await?;
        }
        Ok(())
    }

    /// The seeding path for the admin and for guest callers, who must refuse the reserved name
    /// first and pass the collision rule. Also creates the personal folder with `git init`; a
    /// failure there is reported out of band by [`AddUserOutcome`], never as an `Err` — the account
    /// exists whatever happened. Idempotent: re-adding preserves stored preferences.
    pub async fn add_user(&self, name: &str) -> Result<AddUserOutcome> {
        // Only a name that becomes a new account's folder satisfies the folder rule: a stored
        // account is never re-judged.
        if !self.user_exists(name).await? {
            validate_folder_name(name)?;
            // The admin's own name is exempt: bootstrapping the owner must never fail.
            if !is_admin_name(name) {
                self.refuse_colliding_name(name).await?;
            }
        }
        self.conn
            .execute(
                "INSERT OR IGNORE INTO users (name) VALUES (?1)",
                db::params![name],
            )
            .await?;
        // A failed folder creation is reported out of band, never silently skipped — the caller is
        // told which half it got.
        if let Err(e) = ensure_personal_workspace(name).await {
            self.report_personal_workspace_failure(name, &e).await;
            return Ok(AddUserOutcome::WithoutPersonalWorkspace);
        }
        Ok(AddUserOutcome::Complete)
    }

    /// Refuse a name about to become a NEW account when, with case and Unicode composition ignored
    /// ([`collides_with_existing`]), it is an existing account's or the admin's name: macOS
    /// resolves such spellings to one folder and Windows the case alone.
    async fn refuse_colliding_name(&self, name: &str) -> Result<()> {
        let names = self.user_names().await?;
        // A byte-identical stored name is the idempotent re-add — the one thing this rule never
        // judges — so it is no collision however the reads interleave.
        let judged = names
            .iter()
            .map(String::as_str)
            .filter(|stored| *stored != name);
        if collides_with_existing(name, judged) {
            anyhow::bail!("{}", name_taken_message(name));
        }
        Ok(())
    }

    /// Report a personal workspace whose folder could not be created: a failure-level record plus a
    /// message on the account's channels (or the admin's), so the owner is told rather than left
    /// with a workspace that never exists. The account survives — a complaint, not a refusal. Each
    /// report is claimed once per process.
    pub(crate) async fn report_personal_workspace_failure(
        &self,
        name: &str,
        error: &anyhow::Error,
    ) {
        if claim_report(name, error, "log") {
            error!(
                user_name = %name,
                path = %personal_workspace_path(name).display(),
                error = %error,
                "Personal workspace folder could not be created"
            );
        }
        // Read bindings through `self`, never the global store: this can run inside USER_STORE's
        // bring-up, where `store()` panics.
        let Some((owner, bindings)) = self.owner_report_recipient(name).await else {
            return;
        };
        if !claim_report(name, error, "owner") {
            return;
        }
        if let Err(e) =
            crate::channels::notify_bindings(owner, bindings, owner_message(name, error)).await
        {
            error!(
                user_name = %owner,
                error = %e,
                "Failed to report the personal workspace failure to the owner"
            );
        }
    }

    /// Where `name`'s workspace failure is reported: its own bindings when one can take a message
    /// now, else the admin's; `None` when neither can.
    async fn owner_report_recipient<'a>(
        &self,
        name: &'a str,
    ) -> Option<(&'a str, Vec<ChannelBinding>)> {
        crate::channels::CHANNEL_REGISTRY.get()?;
        // The account's own channels first, then the admin's.
        let candidates: &[&str] = if name == ADMIN_USER_NAME {
            &[name]
        } else {
            &[name, ADMIN_USER_NAME]
        };
        for candidate in candidates {
            // A failed read falls through: the other candidate may still be reachable.
            let Some(bindings) = self.report_bindings(candidate).await else {
                continue;
            };
            if crate::channels::any_reachable(candidate, &bindings) {
                return Some((candidate, bindings));
            }
        }
        None
    }

    /// The channels a workspace-failure report can be addressed to, `None` when the read failed: a
    /// failed read is not "no bindings".
    async fn report_bindings(&self, name: &str) -> Option<Vec<ChannelBinding>> {
        match self.get_user_channels(name).await {
            Ok(bindings) => Some(bindings),
            Err(error) => {
                error!(
                    user_name = %name,
                    %error,
                    "Failed to read an account's channels for a workspace failure report"
                );
                None
            }
        }
    }

    /// Delete an account, its channel bindings, its Assistant conversation and the unfinished work
    /// on its behalf (`account`), addressed to it or running in its personal workspace.
    pub async fn delete_user(&self, name: &str) -> Result<()> {
        let assistant = crate::conversations::find_named(
            &self.conn,
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(name),
        )
        .await?;
        let personal = crate::users::personal_workspace_name(name);
        let assistant_id = assistant.as_ref().map(|conv| conv.id.clone());
        let notify_id = assistant_id.clone();
        let name_owned = name.to_string();
        let conn = &self.conn;
        let stopped = crate::db::write_tx(conn, move |tx| {
            let name = name_owned.clone();
            let personal = personal.clone();
            let assistant_id = assistant_id.clone();
            Box::pin(async move {
                let mut stopped = crate::agent_messages::stop_account_rows_tx(
                    tx,
                    &name,
                    Some("the account was deleted"),
                )
                .await?;
                crate::agent_messages::extend_distinct(
                    &mut stopped,
                    crate::agent_messages::stop_workspace_rows_tx(
                        tx,
                        &personal,
                        Some("the account was deleted"),
                    )
                    .await?,
                );
                tx.execute(
                    "DELETE FROM user_channels WHERE user_name = ?1",
                    db::params![name.as_str()],
                )
                .await?;
                if let Some(conv_id) = assistant_id.as_deref() {
                    crate::agent_messages::extend_distinct(
                        &mut stopped,
                        crate::conversations::delete_tx(tx, conv_id).await?,
                    );
                }
                tx.execute(
                    "DELETE FROM users WHERE name = ?1",
                    db::params![name.as_str()],
                )
                .await?;
                Ok::<Vec<String>, anyhow::Error>(stopped)
            })
        })
        .await?;
        if let Some(conv_id) = notify_id.as_deref() {
            crate::conversations::after_delete(conv_id);
        }
        crate::agent_messages::signal_stopped(&stopped);
        crate::agent_messages::settle_cleanups().await;
        Ok(())
    }

    async fn user_column(&self, column: &str, user_name: &str) -> Result<Option<String>> {
        self.conn
            .query_optional(
                &format!("SELECT {column} FROM users WHERE name = ?1"),
                db::params![user_name],
                |row| row.get::<Option<String>>(0),
            )
            .await
            .map(Option::flatten)
    }

    pub async fn user_exists(&self, name: &str) -> Result<bool> {
        let rows = self
            .conn
            .query("SELECT 1 FROM users WHERE name = ?1", db::params![name])
            .await?;
        Ok(!rows.is_empty())
    }

    async fn user_names(&self) -> Result<Vec<String>> {
        let rows = self
            .conn
            .query("SELECT name FROM users", db::params![])
            .await?;
        let mut names = Vec::with_capacity(rows.len());
        for row in rows {
            names.push(row.get::<String>(0)?);
        }
        Ok(names)
    }

    /// `(channel, identifier)` in that channel's own spelling. INSERT OR REPLACE, so a pair bound
    /// elsewhere is reassigned.
    #[cfg(test)]
    pub async fn bind_channel(
        &self,
        user_name: &str,
        channel: &str,
        identifier: &str,
    ) -> Result<()> {
        self.conn
            .execute(
                "INSERT OR REPLACE INTO user_channels (user_name, channel, identifier) \
                 VALUES (?1, ?2, ?3)",
                db::params![user_name, channel, identifier],
            )
            .await?;
        Ok(())
    }

    pub async fn unbind_channel(
        &self,
        user_name: &str,
        channel: &str,
        identifier: &str,
    ) -> Result<()> {
        self.conn
            .execute(
                "DELETE FROM user_channels WHERE user_name = ?1 AND channel = ?2 AND identifier = ?3",
                db::params![user_name, channel, identifier],
            )
            .await?;
        Ok(())
    }

    pub async fn update_channel_contact(
        &self,
        channel: &str,
        identifier: &str,
        reply_target: &str,
    ) -> Result<()> {
        self.conn
            .execute(
                "UPDATE user_channels SET reply_target = ?1 \
                 WHERE channel = ?2 AND identifier = ?3",
                db::params![reply_target, channel, identifier],
            )
            .await?;
        Ok(())
    }

    pub async fn get_user_channels(&self, user_name: &str) -> Result<Vec<ChannelBinding>> {
        self.conn
            .query_map_strict(
                &format!("SELECT {USER_CHANNEL_COLUMNS} FROM user_channels WHERE user_name = ?1"),
                db::params![user_name],
                |row| {
                    Ok::<_, ::turso::Error>(ChannelBinding {
                        channel: row.get::<String>(COL_UC_CHANNEL)?,
                        identifier: row.get::<String>(COL_UC_IDENTIFIER)?,
                        reply_target: row.get::<Option<String>>(COL_UC_REPLY_TARGET)?,
                    })
                },
            )
            .await
    }

    async fn user_entry_from_row(&self, row: &db::Row) -> Result<UserRecordEntry> {
        let name: String = row.get(COL_USERS_NAME)?;
        // A failed channel read must not render as "no binding": carry it beside the record.
        let (channels, channels_error) = match self.get_user_channels(&name).await {
            Ok(channels) => (channels, None),
            Err(e) => (Vec::new(), Some(e.to_string())),
        };
        Ok(UserRecordEntry {
            record: UserRecord {
                name,
                granted_tools: parse_grants(row.get::<Option<String>>(COL_USERS_GRANTED_TOOLS)?)?,
                channels,
            },
            channels_error,
        })
    }

    /// Shared listing body: run `suffix` (everything after `FROM users`) and collect one
    /// [`UserRecordEntry`] per row with its channel bindings.
    async fn list_users_where(
        &self,
        suffix: &str,
        params: impl db::IntoParams + Send + 'static,
    ) -> Result<Vec<UserRecordEntry>> {
        let sql = format!("SELECT {USERS_COLUMNS} FROM users {suffix}");
        let rows = self.conn.query(&sql, params).await?;
        let mut users = Vec::with_capacity(rows.len());
        for row in rows {
            users.push(self.user_entry_from_row(&row).await?);
        }
        Ok(users)
    }

    pub async fn find_by_name(&self, user_name: &str) -> Result<Option<UserRecord>> {
        self.list_users_where("WHERE name = ?1", db::params![user_name])
            .await
            .map(|users| users.into_iter().next().map(|entry| entry.record))
    }

    pub async fn list_users(&self) -> Result<Vec<UserRecordEntry>> {
        self.list_users_where("", db::params![]).await
    }

    /// The local day (`YYYY-MM-DD`) of the last nightly memory inventory ask, if any.
    pub(crate) async fn memory_inventory_day(&self, name: &str) -> Result<Option<String>> {
        self.user_column("memory_inventory_day", name).await
    }

    /// Every tool granted to `user_name`.
    pub(crate) async fn get_grants(&self, user_name: &str) -> Result<Vec<String>> {
        parse_grants(self.user_column("granted_tools", user_name).await?)
    }

    /// Record one grant entry on `user_name` through the shared grammar: adding a kind unions it
    /// into that tool's existing entry, revoking a kind takes just that kind out, and a bare tool
    /// or a script/connection entry adds or removes the whole entry. A grant's named targets must
    /// exist (a script in the shared folder, an MCP connection, an assigned custom role), and a
    /// missing account is reported before anything the entry refuses.
    pub(crate) async fn update_grant_entry(
        &self,
        user_name: &str,
        entry: &str,
        granted: bool,
    ) -> Result<GrantChange> {
        let entry = entry.to_string();
        // Validate the entry against what exists now, but report a refusal only once the account
        // row is found: a missing account always comes first.
        let refusal = if granted {
            crate::tools::grants::account_entry_problem(&entry).await
        } else {
            crate::tools::grants::connection_revoke_refusal(&entry).await
        };
        self.update_grants(user_name, move |grants| {
            if let Some(refusal) = &refusal {
                anyhow::bail!("{refusal}");
            }
            let next = crate::tools::grants::apply_entry(
                crate::tools::grants::Holder::Account,
                grants,
                &entry,
                granted,
            )?;
            Ok(if *grants == next {
                false
            } else {
                *grants = next;
                true
            })
        })
        .await
    }

    /// Every user with at least one granted tool, by name. The empty-list filter runs in Rust: the
    /// table is tiny.
    pub(crate) async fn list_grants(&self) -> Result<Vec<(String, Vec<String>)>> {
        let rows = self
            .conn
            .query_map_strict(
                "SELECT name, granted_tools FROM users ORDER BY name",
                db::params![],
                |row| -> Result<(String, Vec<String>)> {
                    Ok((
                        row.get::<String>(0)?,
                        parse_grants(row.get::<Option<String>>(1)?)?,
                    ))
                },
            )
            .await?;
        Ok(rows
            .into_iter()
            .filter(|(_, grants)| !grants.is_empty())
            .collect())
    }

    /// Read-modify-write the `users.granted_tools` set in one transaction; `false` skips the write.
    /// A missing row is left untouched, reported from the returned [`GrantChange`]. `mutate`'s own
    /// error aborts the transaction, so a refused entry is reported rather than silently ignored.
    async fn update_grants(
        &self,
        user_name: &str,
        mutate: impl FnMut(&mut Vec<String>) -> Result<bool> + Send + 'static,
    ) -> Result<GrantChange> {
        let conn = &self.conn;
        let user_name = user_name.to_string();
        let mutate = std::sync::Arc::new(Mutex::new(mutate));
        crate::db::write_tx(conn, move |tx| {
            let user_name = user_name.clone();
            let mutate = std::sync::Arc::clone(&mutate);
            Box::pin(async move {
                let rows = tx
                    .query(
                        "SELECT granted_tools FROM users WHERE name = ?1",
                        db::params![user_name.as_str()],
                    )
                    .await?;
                let Some(row) = rows.first() else {
                    return Ok(GrantChange::NoUser);
                };
                let mut grants = parse_grants(row.get::<Option<String>>(0)?)?;
                let changed = {
                    let mut guard = mutate.lock().unwrap_poison();
                    (*guard)(&mut grants)?
                };
                if !changed {
                    return Ok(GrantChange::Unchanged);
                }
                write_grants_tx(tx, &user_name, &mut grants).await?;
                Ok(GrantChange::Changed)
            })
        })
        .await
    }
}

/// The cause, and the single remedy: the name cannot be renamed, so the account has to be removed
/// and added again.
fn owner_message(name: &str, error: &anyhow::Error) -> String {
    let cause = if let Some(problem) = crate::util::folder_name::folder_name_problem(name) {
        format!(
            "the name cannot be a folder name on every platform the service runs on ({problem}), so \
             this account cannot keep a workspace under it — remove the account and add it again \
             under a name the service accepts"
        )
    } else {
        format!(
            "the storage location {} cannot be written ({error}) — check permissions and free \
             space, then try again",
            personal_workspace_path(name).display()
        )
    };
    format!(
        "⚠️ The personal workspace folder for the account '{name}' could not be created, so nothing \
         that account stores in its workspace is kept: {cause}."
    )
}

/// What the caller's answer says about a folder that could not be created: the part that did not
/// happen, no cause and no remedy — another writer can create it later.
#[must_use]
pub(crate) fn missing_personal_workspace_note(name: &str) -> String {
    format!(
        "The personal workspace folder for '{name}' could not be created, so that account has \
         nowhere to keep its workspace files."
    )
}

/// Claimed once per process and per medium, so a report with no way out does not spend the other's;
/// keyed per medium, account and cause.
static REPORTED_WORKSPACE_FAILURES: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// Whether the report has not gone out yet, claiming it for `medium` if so; called only where the
/// report is actually made.
fn claim_report(name: &str, error: &anyhow::Error, medium: &str) -> bool {
    REPORTED_WORKSPACE_FAILURES
        .lock()
        .unwrap_poison()
        .insert(format!("{medium}\u{0}{name}\u{0}{error}"))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum GrantChange {
    /// No such `users` row — nothing was written, and none is inserted.
    NoUser,
    Unchanged,
    Changed,
}

/// Parse the `users.granted_tools` JSON array; NULL is an account with no grants. Any stored text
/// that does not decode as a string array is an error, never a silent empty grant set.
fn parse_grants(raw: Option<String>) -> Result<Vec<String>> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    let mut grants: Vec<String> =
        serde_json::from_str(&raw).context("parse users.granted_tools")?;
    grants.sort();
    grants.dedup();
    Ok(grants)
}

/// `field` MUST be a compile-time string literal to prevent SQL injection.
async fn upsert_user_column(
    tx: &TxGuard<'_>,
    name: &str,
    field: &str,
    value: Option<&str>,
) -> Result<()> {
    tx.upsert_row(
        &format!("UPDATE users SET {field} = ?1 WHERE name = ?2"),
        || db::params![value, name],
        &format!(
            "INSERT INTO users (name, {field}) VALUES (?1, ?2) \
             ON CONFLICT(name) DO NOTHING"
        ),
        db::params![name, value],
    )
    .await?;
    Ok(())
}

/// Record the memory-inventory day inside an existing transaction, so the day and the notice it
/// stands for commit together.
pub(crate) async fn set_memory_inventory_day_in_tx(
    tx: &TxGuard<'_>,
    name: &str,
    day: &str,
) -> Result<()> {
    upsert_user_column(tx, name, "memory_inventory_day", Some(day)).await
}

/// Persist one account's grants inside the caller's transaction, keeping the stored list sorted.
async fn write_grants_tx(
    tx: &TxGuard<'_>,
    user_name: &str,
    grants: &mut Vec<String>,
) -> Result<()> {
    // A push is the one thing that can break the parsed set's sorted order.
    grants.sort();
    tx.execute(
        "UPDATE users SET granted_tools = ?1 WHERE name = ?2",
        db::params![serde_json::to_string(grants)?, user_name],
    )
    .await?;
    Ok(())
}

/// Remove the `agents:send:role:<role>` kind from every account's grants inside the caller's
/// transaction, returning the accounts whose grants changed.
pub(crate) async fn revoke_role_assignment_in_tx(
    tx: &TxGuard<'_>,
    role: &str,
) -> Result<Vec<String>> {
    let entry = crate::tools::agents::account_role_entry(role);
    let rows = tx
        .query("SELECT name, granted_tools FROM users", ())
        .await?;
    let mut changed = Vec::new();
    for row in &rows {
        let name: String = row.get(0)?;
        let grants = match parse_grants(row.get::<Option<String>>(1)?) {
            Ok(grants) => grants,
            Err(error) => {
                warn!(error = %error, user = %name, "Skipped malformed grants while removing a role assignment");
                continue;
            }
        };
        let mut next = crate::tools::grants::apply_entry(
            crate::tools::grants::Holder::Account,
            &grants,
            &entry,
            false,
        )?;
        if next == grants {
            continue;
        }
        write_grants_tx(tx, &name, &mut next).await?;
        changed.push(name);
    }
    Ok(changed)
}

#[derive(Debug, Clone)]
pub struct UserRecord {
    pub name: String,
    /// The `users.granted_tools` JSON array, byte-sorted; a grant recorded for the admin is listed
    /// like any other.
    pub granted_tools: Vec<String>,
    pub channels: Vec<ChannelBinding>,
}

/// One `users` row plus the outcome of its channel read: the domain record is channel-empty both
/// for no bindings and for a failed read.
#[derive(Debug, Clone)]
pub struct UserRecordEntry {
    pub record: UserRecord,
    /// `Some` when the read failed; `record.channels` is then empty.
    pub channels_error: Option<String>,
}

/// An account is the admin exactly when its name is [`ADMIN_USER_NAME`] — no stored flag marks one;
/// a bare untrusted name goes through [`is_admin`].
#[must_use]
pub(crate) fn is_admin_name(name: &str) -> bool {
    name == ADMIN_USER_NAME
}

/// Refuse the reserved admin name on a user-facing path: the admin is created by the product's
/// seeding path ([`UserStore::ensure_admin_user`]), and the name IS the admin marker.
pub(crate) fn refuse_admin_name(name: &str) -> Result<()> {
    if is_admin_name(name) {
        anyhow::bail!(
            "'{ADMIN_USER_NAME}' is the admin account — only guest accounts can be created"
        );
    }
    Ok(())
}

/// The message every taken-name refusal carries, so a surface reports both cases the same way.
pub(crate) fn name_taken_message(name: &str) -> String {
    format!("A user named '{name}' already exists")
}

/// The one place the collision rule lives, judged by [`UserStore::add_user`] and the add-user
/// dialog. The reserved admin name counts whether or not its row is in `existing`, and a
/// byte-identical name collides too — the store's re-add exemption is its own call-site policy.
pub(crate) fn collides_with_existing<'a>(
    name: &str,
    existing: impl IntoIterator<Item = &'a str>,
) -> bool {
    let key = crate::util::caseless_name_key(name);
    std::iter::once(ADMIN_USER_NAME)
        .chain(existing)
        .any(|existing| crate::util::caseless_name_key(existing) == key)
}

/// The name is the only unbounded part of the taken-name line, so this keeps it one line.
const MAX_NAME_IN_REFUSAL_CHARS: usize = 24;

/// `name` as the taken-name line may spell it: the first [`MAX_NAME_IN_REFUSAL_CHARS`], then an
/// ellipsis.
fn one_line_name(name: &str) -> String {
    match name.char_indices().nth(MAX_NAME_IN_REFUSAL_CHARS) {
        Some((end, _)) => format!("{}…", &name[..end]),
        None => name.to_string(),
    }
}

/// The refusals the creation path applies, in order: the reserved admin name and the folder rule,
/// then the collision. `None` when the name may create an account.
pub(crate) fn new_account_name_problem<'a>(
    name: &str,
    existing: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    if is_admin_name(name) {
        return Some(
            "This name cannot be used because it is the admin account's name.".to_string(),
        );
    }
    if let Some(problem) = crate::util::folder_name::folder_name_problem(name) {
        return Some(format!("This name cannot be used because {problem}."));
    }
    if collides_with_existing(name, existing) {
        return Some(name_taken_message(&one_line_name(name)));
    }
    None
}

/// The name is the folder's name verbatim, so it must be creatable on every platform
/// ([`crate::util::folder_name`]).
fn validate_folder_name(name: &str) -> Result<()> {
    let Some(problem) = crate::util::folder_name::folder_name_problem(name) else {
        return Ok(());
    };
    anyhow::bail!(
        "'{name}' cannot be a user name because {problem}. The account name is used verbatim \
         as the name of its personal workspace folder, so it must be creatable on every \
         platform MahBot runs on — pick another name."
    );
}

/// The reserved admin name and the folder rule; the collision needs the store and lives in
/// [`UserStore::add_user`].
pub(crate) fn validate_new_user_name(name: &str) -> Result<()> {
    refuse_admin_name(name)?;
    validate_folder_name(name)
}

#[derive(Debug, Clone)]
pub struct ChannelBinding {
    pub channel: String,
    pub identifier: String,
    pub reply_target: Option<String>,
}

/// The userspaces root, `<storage_root>/userspaces`: one resolution point, shared by
/// [`personal_workspace_path`] and the media sweep. Always a path, because a workspace path cannot
/// say "no root": the storage root when it resolves, else [`fallback_storage_root`].
#[must_use]
pub(crate) fn userspaces_root() -> PathBuf {
    crate::config::storage_root()
        .unwrap_or_else(fallback_storage_root)
        .join("userspaces")
}

/// The last resort: the OS temp directory under the leaf `mahbot_userspaces` — a generic name in a
/// shared directory may belong to another program.
fn fallback_storage_root() -> PathBuf {
    std::env::temp_dir().join("mahbot_userspaces")
}

/// Non-empty, no separators, not a dot entry. Applied on the read side and before creating a
/// folder, so a stored name can never address the userspaces root or another account's directory.
/// A new account's name is refused outright by [`validate_folder_name`], the stricter
/// cross-platform rule.
#[must_use]
pub(crate) fn is_valid_personal_user_name(user_name: &str) -> bool {
    !user_name.trim().is_empty()
        && !user_name.contains(['/', '\\'])
        && !matches!(user_name, "." | "..")
}

/// The product-owned top-level folder names of a personal workspace, as exact on-disk names.
pub(crate) const GENERATED_DIR: &str = "generated";
pub(crate) const UPLOADS_DIR: &str = "uploads";
/// The voice-recordings folder inside a workspace's uploads area.
pub(crate) const VOICE_MESSAGES_DIR: &str = "voice-messages";
pub(crate) const NOTES_DIR: &str = "notes";
pub(crate) const ARCHIVE_DIR: &str = "archive";
/// The Assistant's compaction dumps: non-hidden and open to every tool, hidden only from the
/// visibility blocks.
pub(crate) const COMPACTIONS_DIR: &str = "compactions";
/// The admin's custom-tool catalogue, closed at the top level of a workspace.
pub(crate) const SHARED_DIR: &str = "shared";

/// Top-level folders the media sweep deletes from.
pub(crate) const SWEPT_MEDIA_DIRS: [&str; 2] = [GENERATED_DIR, UPLOADS_DIR];

/// Top-level folders the product owns at the root of a personal workspace.
pub(crate) const PRODUCT_DIRS: [&str; 5] = [
    GENERATED_DIR,
    UPLOADS_DIR,
    NOTES_DIR,
    ARCHIVE_DIR,
    COMPACTIONS_DIR,
];

#[must_use]
pub fn personal_workspace_path(user_name: &str) -> PathBuf {
    userspaces_root().join(user_name)
}

const PERSONAL_WORKSPACE_PREFIX: &str = "personal:";

#[must_use]
pub fn personal_workspace_name(user_name: &str) -> String {
    format!("{PERSONAL_WORKSPACE_PREFIX}{user_name}")
}

/// Creates the directory if missing and runs `git init` only when no repo is present. `Err` when
/// the name cannot be a folder name everywhere or the platform refuses; a `git init` failure only
/// warns.
pub(crate) async fn ensure_personal_workspace(name: &str) -> Result<()> {
    // Containment: a name resolving outside its own folder never reaches the filesystem.
    if !is_valid_personal_user_name(name) {
        anyhow::bail!("'{name}' is not a usable personal-workspace name");
    }
    let path = personal_workspace_path(name);
    if !path.is_dir() {
        // The cross-platform rule where a folder is about to be created: a stored name only THIS
        // platform accepts keeps its folder.
        validate_folder_name(name)?;
        tokio::fs::create_dir_all(&path)
            .await
            .with_context(|| format!("create the folder {}", path.display()))?;
    }
    // Try git init only when there is no repo yet; non-fatal on failure.
    crate::git::commands::init_repo_if_absent(&path).await;
    Ok(())
}

/// Every `workspaces` row except a personal space, name-ordered. Consumers: the Assistant's
/// `workspace` tool and the path tool's admin write policy.
pub async fn managed_workspaces() -> Result<Vec<Workspace>> {
    let store = crate::workspace::WORKSPACES
        .get()
        .ok_or_else(|| anyhow::anyhow!("the workspace store is not open"))?;
    Ok(store
        .list()
        .await?
        .into_iter()
        .filter(|ws| !is_personal_workspace(&ws.name))
        .collect())
}

/// The folder a workspace key resolves to, or `None` when it names no workspace. A failed lookup
/// is skipped, never turned into a literal relative path root.
pub(crate) async fn workspace_root(workspace_name: &str) -> Option<PathBuf> {
    if personal_user_name(workspace_name).is_some_and(|name| !is_valid_personal_user_name(name)) {
        return None;
    }
    match resolve_workspace(workspace_name).await {
        Ok(Some(ws)) => Some(PathBuf::from(ws.path)),
        Ok(None) => {
            tracing::debug!(
                workspace = %workspace_name,
                "workspace not found — marker root skipped"
            );
            None
        }
        Err(error) => {
            tracing::debug!(
                workspace = %workspace_name,
                %error,
                "workspace lookup failed — marker root skipped"
            );
            None
        }
    }
}

/// The workspace keys `user`'s own tasks live in: every folder its conversations and their rows
/// name, in name order. A failed read yields no keys — roots are best effort.
async fn own_task_workspace_keys(user: &str) -> Vec<String> {
    let Some(store) = crate::session::SESSIONS.get() else {
        return Vec::new();
    };
    store
        .conn
        .query_map_strict(
            "SELECT DISTINCT workspace FROM conversations WHERE account = ?1 AND workspace != '' \
             UNION SELECT DISTINCT workspace FROM messages WHERE account = ?1 AND workspace != '' \
             ORDER BY workspace",
            crate::db::params![user],
            |row| row.get::<String>(0),
        )
        .await
        .unwrap_or_default()
}

/// The resolved folders of the workspaces `user`'s own tasks live in, skipping ones that no
/// longer resolve.
pub(crate) async fn own_task_workspace_roots(user: &str) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for key in own_task_workspace_keys(user).await {
        if let Some(root) = workspace_root(&key).await {
            push_unique_root(&mut roots, &root);
        }
    }
    roots
}

/// The account media-marker rules key on: an unattributed (empty) context is the admin's.
pub(crate) fn marker_account(account: &str) -> &str {
    if account.is_empty() {
        ADMIN_USER_NAME
    } else {
        account
    }
}

/// Whether markers in `account`'s text take the admin rule: the admin account and an unattributed
/// context are unrestricted; every other account is a guest.
pub(crate) fn marker_admin(account: &str) -> bool {
    is_admin_name(marker_account(account))
}

/// The account's personal workspace root under the marker rule.
pub(crate) fn marker_personal_root(user: &str) -> PathBuf {
    personal_workspace_path(marker_account(user))
}

/// The one marker-root composition, in lookup order: `context` roots (where relative targets
/// anchor), then the account's personal workspace, and for a guest its own task-workspace roots —
/// the confinement set every guest surface shares. The admin side is not confined by it.
pub(crate) fn compose_marker_roots(
    account: &str,
    context: &[PathBuf],
    guest_task_roots: &[PathBuf],
) -> Vec<PathBuf> {
    let account = marker_account(account);
    let mut roots = Vec::new();
    for root in context {
        push_unique_root(&mut roots, root);
    }
    push_unique_root(&mut roots, &personal_workspace_path(account));
    if !is_admin_name(account) {
        for root in guest_task_roots {
            push_unique_root(&mut roots, root);
        }
    }
    roots
}

/// Resolve `user`'s marker roots: `context` folders first, then the account's personal workspace
/// and, for a guest, its own task-workspace roots read from the store.
pub(crate) async fn marker_roots_for(user: &str, context: &[PathBuf]) -> Vec<PathBuf> {
    let guest_task_roots = if marker_admin(user) {
        Vec::new()
    } else {
        own_task_workspace_roots(marker_account(user)).await
    };
    compose_marker_roots(user, context, &guest_task_roots)
}

/// The filesystem roots outbound media markers resolve against for a delivery to `user`: the
/// resolved folders of `workspaces` in order, then the account's own composition.
pub(crate) async fn delivery_file_roots(user: &str, workspaces: &[String]) -> Vec<PathBuf> {
    let mut context = Vec::new();
    for name in workspaces {
        if let Some(root) = workspace_root(name).await {
            push_unique_root(&mut context, &root);
        }
    }
    marker_roots_for(user, &context).await
}

pub(crate) fn push_unique_root(roots: &mut Vec<PathBuf>, root: &Path) {
    let root = crate::stored_workspace_path(root);
    if !roots.contains(&root) {
        roots.push(root);
    }
}

/// Synthesize a personal workspace (`personal:{user}`) for a name that is not a `workspaces` row:
/// those live at `~/.mahbot/userspaces/<user>/` as ephemeral [`Workspace`] structs. An absolute
/// path to an existing directory is also a legal name, and a managed workspace's own folder
/// resolves to that workspace. `Ok(None)` when it genuinely does not exist.
pub async fn resolve_workspace(workspace_name: &str) -> Result<Option<Workspace>> {
    if let Some(ws) = crate::workspace::get_by_name(workspace_name).await? {
        // A managed row whose name looks personal can only be a legacy row; log it for cleanup.
        if is_personal_workspace(&ws.name) {
            warn!(
                workspace_name = %ws.name,
                "Managed workspace name shadows the personal workspace key 'personal:{{user}}'"
            );
        }
        Ok(Some(ws))
    } else if is_personal_workspace(workspace_name) {
        let user_name = personal_user_name(workspace_name)
            .expect("invariant: is_personal_workspace checked the prefix");
        Ok(Some(personal_workspace_struct(user_name)))
    } else if let Some(ws) = crate::workspace::synthesize_from_path(workspace_name) {
        match crate::workspace::store().get_by_path(&ws.path).await? {
            Some(managed) => Ok(Some(managed)),
            None => Ok(Some(ws)),
        }
    } else {
        Ok(None)
    }
}

#[must_use]
pub(crate) fn personal_workspace_struct(user_name: &str) -> Workspace {
    let mut ws = Workspace::from_path(&personal_workspace_path(user_name));
    ws.name = personal_workspace_name(user_name);
    ws.status = WorkspaceStatus::Ready;
    ws
}

/// The workspace an account's own turns run in: always its personal workspace, computed on the
/// fly with no store read.
#[must_use]
pub fn resolve_workspace_for_user_name(user_name: &str) -> Workspace {
    personal_workspace_struct(user_name)
}

#[must_use]
#[cfg(test)]
fn is_pinned_role(role: Role) -> bool {
    matches!(role, Role::Assistant)
}

/// A pinned role (the Assistant) must never run outside the envelope user's OWN personal workspace:
/// a non-personal workspace is re-pinned, another user's personal one too, and `None` refuses the
/// routing — an empty `user_name` has no identity to pin to.
#[must_use]
#[cfg(test)]
pub(crate) fn enforce_personal_pinning(
    role: Role,
    workspace_name: &str,
    user_name: &str,
) -> Option<String> {
    if !is_pinned_role(role) {
        return Some(workspace_name.to_string());
    }
    if user_name.is_empty() {
        return None;
    }
    Some(personal_workspace_name(user_name))
}

/// The (role, workspace) an account's messages route to — the Assistant in the account's own
/// personal workspace, so ClearChat clears the actual recipient.
#[must_use]
pub fn resolve_session_target(user_name: &str) -> (Role, Workspace) {
    (Role::Assistant, personal_workspace_struct(user_name))
}

/// Matched exactly, or as `target:thread`. First match wins for group chats shared by several
/// users.
pub async fn resolve_user_by_reply_target(channel: &str, target: &str) -> Option<String> {
    let store = USER_STORE.get()?;
    store
        .conn
        .query(
            "SELECT user_name, reply_target FROM user_channels WHERE channel = ?1",
            db::params![channel],
        )
        .await
        .and_then(|rows| {
            let thread_prefix = format!("{target}:");
            for row in rows {
                let user_name: String = row.get(0)?;
                let reply_target: Option<String> = row.get(1)?;
                if let Some(t) = reply_target
                    && (t == target || t.starts_with(&thread_prefix))
                {
                    return Ok(Some(user_name));
                }
            }
            Ok(None)
        })
        .unwrap_or_else(|e| {
            tracing::warn!(error = %e, ?channel, ?target, "Failed to resolve user by reply target");
            None
        })
}

/// Every non-empty reply target bound on `channel`, for a transport refreshing what it registered
/// server-side for its chats; a failed read is logged and answers empty.
pub async fn list_reply_targets(channel: &str) -> Vec<String> {
    let Some(store) = USER_STORE.get() else {
        return Vec::new();
    };
    match store
        .conn
        .query(
            "SELECT DISTINCT reply_target FROM user_channels \
             WHERE channel = ?1 AND reply_target IS NOT NULL",
            db::params![channel],
        )
        .await
    {
        Ok(rows) => rows
            .into_iter()
            .filter_map(|row| row.get::<String>(0).ok())
            .filter(|target| !target.trim().is_empty())
            .collect(),
        Err(e) => {
            warn!(error = %e, channel, "Failed to list channel reply targets");
            Vec::new()
        }
    }
}

/// Exactly when the name is the admin's AND `store` holds its row. A failed read is reported, so a
/// caller can tell "not the admin" from "could not ask"; no store yet answers `false`, which is
/// boot's ordering rather than a failed read.
async fn is_admin_in(store: Option<&UserStore>, user_name: &str) -> Result<bool> {
    if !is_admin_name(user_name) {
        return Ok(false);
    }
    let Some(store) = store else {
        return Ok(false);
    };
    store.user_exists(user_name).await
}

/// Whether `user_name` is the admin — [`is_admin_in`] on the global store, a failed read answering
/// `false`. Never defaults to admin rights.
pub async fn is_admin(user_name: &str) -> bool {
    is_admin_in(USER_STORE.get(), user_name)
        .await
        .unwrap_or_else(|e| {
            warn!(error = %e, user_name, "Failed to read the admin account");
            false
        })
}

/// Whether an account with `user_name` exists (the admin always does). A read fault fails closed
/// (`false`), so an unknown sender gets the single channel reply.
pub async fn account_exists(user_name: &str) -> bool {
    let Some(store) = USER_STORE.get() else {
        return false;
    };
    store.find_by_name(user_name).await.ok().flatten().is_some()
}

/// The tools granted to `user_name`; a failed read is reported, not answered as "no grants".
pub(crate) async fn granted_tools_checked(user_name: &str) -> Result<Vec<String>> {
    let Some(store) = USER_STORE.get() else {
        return Ok(Vec::new());
    };
    store.get_grants(user_name).await
}

/// The guest accounts whose grants assign `role` to them (`agents:send:role:<role>`). The owner's
/// own account is not assignable.
pub(crate) async fn accounts_assigned_role(role: &str) -> Result<Vec<String>> {
    let Some(store) = USER_STORE.get() else {
        return Ok(Vec::new());
    };
    let mut accounts = Vec::new();
    for (user, grants) in store.list_grants().await? {
        if is_admin_name(&user) {
            continue;
        }
        let parsed =
            crate::tools::grants::parse_lossy(crate::tools::grants::Holder::Account, &grants);
        if crate::tools::custom::assigned_roles_of(&parsed)
            .iter()
            .any(|assigned| assigned == role)
        {
            accounts.push(user);
        }
    }
    Ok(accounts)
}

#[must_use]
fn format_grants(grants: &[String]) -> String {
    if grants.is_empty() {
        "none".to_string()
    } else {
        grants.join(", ")
    }
}

/// [`format_grants`] for owner-facing surfaces: a stored name that can never act is named on a
/// second line, with the way out.
#[must_use]
pub(crate) fn render_grants(grants: &[String]) -> String {
    let inert: Vec<&str> = grants
        .iter()
        .filter(|grant| crate::tools::custom::grants_nothing(grant))
        .map(String::as_str)
        .collect();
    let list = format_grants(grants);
    if inert.is_empty() {
        list
    } else {
        format!(
            "{list}\n  ({} granted nothing — revoke to clean up)",
            inert.join(", ")
        )
    }
}

pub async fn update_channel_contact(
    channel: &str,
    identifier: &str,
    reply_target: &str,
) -> Result<()> {
    store()
        .update_channel_contact(channel, identifier, reply_target)
        .await
}

#[must_use]
pub fn personal_user_name(workspace_name: &str) -> Option<&str> {
    workspace_name.strip_prefix(PERSONAL_WORKSPACE_PREFIX)
}

#[must_use]
pub fn is_personal_workspace(workspace_name: &str) -> bool {
    personal_user_name(workspace_name).is_some()
}

#[cfg(test)]
pub(crate) mod test_util {
    use super::*;

    pub(crate) async fn init_test_store() {
        crate::util::test::init_test_stores().await;

        if let Some(store) = USER_STORE.get() {
            store
                .add_user("alice")
                .await
                .expect("failed to add alice to test USER_STORE");
            store
                .add_user("bob")
                .await
                .expect("failed to add bob to test USER_STORE");
            store
                .bind_channel("alice", "telegram", "alice")
                .await
                .expect("failed to bind alice telegram");
            store
                .bind_channel("bob", "telegram", "bob")
                .await
                .expect("failed to bind bob telegram");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The admin test is the name, backed by the row: a guest name, a missing row and a missing
    /// store are never the admin.
    #[tokio::test]
    async fn admin_test_is_the_account_name_backed_by_its_row() {
        let (store, _dir) = crate::open_test_store!(UserStore, "user");
        assert!(
            is_admin_in(Some(&store), ADMIN_USER_NAME)
                .await
                .expect("a readable store answers"),
            "the seeded admin account is the admin"
        );

        store.add_user("guest").await.unwrap();
        assert!(
            !is_admin_in(Some(&store), "guest")
                .await
                .expect("a readable store answers"),
            "a guest account is not the admin"
        );

        store.delete_user(ADMIN_USER_NAME).await.unwrap();
        assert!(
            !is_admin_in(Some(&store), ADMIN_USER_NAME)
                .await
                .expect("a readable store answers"),
            "the admin's name without an account row is not the admin"
        );
        assert!(
            !is_admin_in(None, ADMIN_USER_NAME)
                .await
                .expect("a missing store is not a failed read"),
            "a missing account store is not the admin"
        );
    }

    /// A name the platform cannot turn into a folder is refused before its row exists.
    #[tokio::test]
    async fn add_user_refuses_a_name_that_cannot_be_a_folder() {
        crate::util::test::init_test_stores().await;
        let store = store();
        for name in ["../evil", "a/b", "/tmp/evil", "nul", "trailing."] {
            let err = store.add_user(name).await.unwrap_err();
            assert!(
                err.to_string().contains(name),
                "the refusal must name the offending name: {err}"
            );
            assert!(
                !store.user_exists(name).await.unwrap(),
                "a refused name must not leave an account row"
            );
        }
        assert!(
            !userspaces_root().join("../evil").exists(),
            "a parent reference must not escape the userspaces root"
        );
    }

    /// A name colliding with an existing account's or the admin's once case and composition are
    /// ignored is refused as an exact duplicate is.
    #[tokio::test]
    async fn add_user_refuses_a_name_an_existing_one_matches_ignoring_case_and_composition() {
        let (store, _dir) = crate::open_test_store!(UserStore, "user");
        // Names no other test holds: the userspaces root is shared by every test in this process.
        let composed = "Caf\u{e9}Collide";
        let decomposed = "Cafe\u{301}Collide";
        let ligature = "Liga\u{fb03}Collide";
        store.add_user("AliceCollide").await.unwrap();
        store.add_user(composed).await.unwrap();
        store.add_user("stra\u{df}eCollide").await.unwrap();
        store.add_user(ligature).await.unwrap();

        // Every difference the comparison ignores: case, Unicode composition, and the volume's own
        // full case folding.
        for colliding in [
            "alicecollide",
            "ALICECOLLIDE",
            decomposed,
            "Admin",
            "ADMIN",
            "STRASSECOLLIDE",
            "strassecollide",
            "LigaffiCollide",
        ] {
            let err = store.add_user(colliding).await.unwrap_err().to_string();
            assert_eq!(
                err,
                name_taken_message(colliding),
                "a colliding name must be refused like an exact duplicate"
            );
            assert!(
                !store.user_exists(colliding).await.unwrap(),
                "a refused name must not leave an account row"
            );
        }

        // Nothing half-created: no row and no folder. On a case-insensitive volume a refused
        // spelling's folder would BE the accepted one, so the entry names are checked.
        let folders = userspace_folder_names();
        for accepted in ["AliceCollide", composed, "stra\u{df}eCollide", ligature] {
            assert!(
                folders.iter().any(|folder| folder == accepted),
                "'{accepted}' must keep the folder it was created with: {folders:?}"
            );
        }
        for refused in [
            "ALICECOLLIDE",
            decomposed,
            "strassecollide",
            "LigaffiCollide",
        ] {
            assert!(
                !folders.iter().any(|folder| folder == refused),
                "'{refused}' must not be a folder: {folders:?}"
            );
        }

        // Only the volume's own equivalences are ignored; anything else is accepted verbatim, with
        // its folder.
        store.add_user("AliceCollide2").await.unwrap();
        assert!(
            userspace_folder_names()
                .iter()
                .any(|folder| folder == "AliceCollide2"),
            "an accepted name keeps its account and its folder"
        );
    }

    /// The owner's name is never refused and a stored account is never re-judged: only names about
    /// to be created are judged.
    #[tokio::test]
    async fn add_user_never_refuses_the_admin_or_a_stored_name() {
        let (store, _dir) = crate::open_test_store!(UserStore, "user");
        store.delete_user(ADMIN_USER_NAME).await.unwrap();

        // A case variant of the reserved name is not the owner, and is refused by the reserved name
        // itself.
        let err = store.add_user("Admin").await.unwrap_err().to_string();
        assert_eq!(
            err,
            name_taken_message("Admin"),
            "the reserved owner name must collide even with no row of its own"
        );

        store
            .conn
            .execute(
                "INSERT INTO users (name) VALUES (?1)",
                crate::db::params!["ADMIN"],
            )
            .await
            .unwrap();

        store.ensure_admin_user().await.unwrap();
        assert!(
            store.user_exists(ADMIN_USER_NAME).await.unwrap(),
            "bootstrapping the owner account must never be blocked by the rule"
        );

        store.add_user("ADMIN").await.unwrap();
        assert!(
            store.user_exists("ADMIN").await.unwrap(),
            "a stored name is completed, not re-judged"
        );
    }

    /// The personal-folder names present in the userspaces root, spelled as the filesystem stores
    /// them.
    fn userspace_folder_names() -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(userspaces_root()) else {
            return Vec::new();
        };
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[tokio::test]
    async fn delete_user_removes_channel_rows() {
        crate::util::test::init_test_stores().await;
        let store = store();

        // Deleting the account removes its only child rows, the channel bindings.
        store.add_user("doomed").await.unwrap();
        store.delete_user("doomed").await.unwrap();
        assert!(
            store
                .conn
                .query(
                    "SELECT 1 FROM user_channels WHERE user_name = 'doomed'",
                    crate::db::params![],
                )
                .await
                .unwrap()
                .is_empty(),
            "user_channels rows must be deleted with the user"
        );
        assert!(
            store.find_by_name("doomed").await.unwrap().is_none(),
            "the user row must be deleted"
        );
    }

    /// Custom-tool grants round-trip through the JSON column: byte-sorted, deduped, never inserting
    /// a row.
    #[tokio::test]
    async fn grant_storage_round_trip() {
        crate::util::test::init_test_stores().await;
        let store = store();
        let user = "grant_round_trip";
        store.add_user(user).await.unwrap();
        assert!(
            store.get_grants(user).await.unwrap().is_empty(),
            "a fresh user has no grants"
        );

        // Out-of-order grants land byte-sorted in the row's JSON column.
        store
            .update_grant_entry(user, "video_gen", true)
            .await
            .unwrap();
        store
            .update_grant_entry(user, "image_gen", true)
            .await
            .unwrap();
        let stored: Option<String> = store
            .conn
            .query_row(
                "SELECT granted_tools FROM users WHERE name = ?1",
                db::params![user],
                |row| row.get(0),
            )
            .await
            .unwrap();
        assert_eq!(stored.as_deref(), Some(r#"["image_gen","video_gen"]"#));

        assert_eq!(
            store
                .update_grant_entry(user, "image_gen", true)
                .await
                .unwrap(),
            GrantChange::Unchanged,
            "re-granting a tool the user already holds changes nothing"
        );
        assert_eq!(
            store.get_grants(user).await.unwrap(),
            vec!["image_gen".to_string(), "video_gen".to_string()]
        );
        assert_eq!(
            store
                .find_by_name(user)
                .await
                .unwrap()
                .unwrap()
                .granted_tools,
            vec!["image_gen".to_string(), "video_gen".to_string()]
        );

        // An entry the account grammar refuses is an error, never a silent no-op.
        let refused = store
            .update_grant_entry(user, "agents:send:branch", true)
            .await
            .expect_err("an account cannot hold a custom role send kind");
        assert!(refused.to_string().contains("unknown kind"), "{refused}");
        assert_eq!(
            store.get_grants(user).await.unwrap(),
            vec!["image_gen".to_string(), "video_gen".to_string()],
            "a refused entry leaves the grants untouched"
        );

        // Revoking an absent grant — or revoking from a user without a row — is a silent no-op.
        assert_eq!(
            store
                .update_grant_entry(user, "agents:list", false)
                .await
                .unwrap(),
            GrantChange::Unchanged,
            "revoking a grant the user does not hold changes nothing"
        );
        assert_eq!(
            store
                .update_grant_entry("grant_no_such_user", "image_gen", false)
                .await
                .unwrap(),
            GrantChange::NoUser,
            "revoking from a missing user reports that no row exists"
        );
        assert_eq!(
            store.get_grants(user).await.unwrap(),
            vec!["image_gen".to_string(), "video_gen".to_string()]
        );

        // Granting to a user without a row reports the missing row instead of creating one.
        assert_eq!(
            store
                .update_grant_entry("grant_ghost_user", "image_gen", true)
                .await
                .unwrap(),
            GrantChange::NoUser,
            "granting to an unknown user must report that no row exists"
        );
        assert!(
            store
                .find_by_name("grant_ghost_user")
                .await
                .unwrap()
                .is_none(),
            "a failed grant must not leave a ghost user row"
        );

        // The store is process-wide, so this asserts this user's own entry, not the whole list.
        let listed = store.list_grants().await.unwrap();
        assert!(
            listed.contains(&(
                user.to_string(),
                vec!["image_gen".to_string(), "video_gen".to_string()]
            )),
            "got: {listed:?}"
        );
        assert!(
            listed.iter().all(|(_, grants)| !grants.is_empty()),
            "a user with no grants must not be listed: {listed:?}"
        );
    }

    /// A pinned role always resolves to the account's own personal workspace, re-pinning from a
    /// project or another user's; non-pinned roles pass through.
    #[test]
    fn enforce_personal_pinning_repins_pinned_roles_and_refuses_empty_user() {
        assert_eq!(
            enforce_personal_pinning(Role::Assistant, "proj-ws", "alice"),
            Some("personal:alice".to_string())
        );
        assert_eq!(
            enforce_personal_pinning(Role::Assistant, "personal:alice", "alice"),
            Some("personal:alice".to_string())
        );
        // Another user's personal workspace re-pins to the envelope user's own.
        assert_eq!(
            enforce_personal_pinning(Role::Assistant, "personal:bob", "alice"),
            Some("personal:alice".to_string())
        );
        assert_eq!(
            enforce_personal_pinning(Role::Engineer, "proj-ws", ""),
            Some("proj-ws".to_string())
        );
        assert_eq!(
            enforce_personal_pinning(Role::Assistant, "proj-ws", ""),
            None
        );
    }
}
