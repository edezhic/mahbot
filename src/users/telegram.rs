//! The product's Telegram account-binding policy: how a Telegram identifier is spelled and
//! canonicalised ([`normalize`]), which identities can never belong to a person (the reserved
//! [`SENDER_HANDLE_UNKNOWN`], [`is_service_id`]), that an account holds at most one binding, and
//! the store operations that apply those rules ([`bind`], [`rebind_for_admin`], [`unbind`],
//! [`resolve_sender`]). The account store ([`crate::users`]) itself knows only
//! `(channel, identifier, reply_target)`.

use crate::channels::contract::SENDER_HANDLE_UNKNOWN;
use crate::db::{self, TxGuard};
use crate::users::{ADMIN_USER_NAME, ChannelBinding, UserStore};
use anyhow::Result;

/// The channel this policy is for: the name the transport registers under. Spelled here rather than
/// imported so the account policy carries no dependency on the transport's module — the one that
/// moves into a package — and the composition root pins the two spellings together.
pub(crate) const CHANNEL: &str = "telegram";

/// The account store, or a refusal while boot has not brought it up. These helpers are reached from
/// a GUI task and from the `mahbot_config` tool, so an uninitialised store is an error the surface
/// shows rather than a panic inside the task.
fn store() -> Result<&'static UserStore> {
    crate::users::store_if_ready()
        .ok_or_else(|| anyhow::anyhow!("the account store is not running yet"))
}

/// Telegram's own non-person identities, refused as bindings and as senders: the anonymous
/// group administrator (1087968824), a message attributed to a channel (136817688), and a
/// channel post auto-forwarded into a linked discussion group (777000) — the same number as
/// Telegram's own service account.
const SERVICE_IDS: [&str; 3] = ["1087968824", "136817688", "777000"];

/// The nicknames those identities carry (777000 has none), compared case-insensitively.
const SERVICE_NICKNAMES: [&str; 2] = ["groupanonymousbot", "channel_bot"];

/// How a Telegram binding identifier is written.
enum Key {
    /// Canonical form: digits, no leading `+`, no leading zeros.
    Number(String),
    /// Byte-for-byte as entered or stored.
    Nickname(String),
}

/// The digits of a number-shaped value: after trimming, a single optional leading `+`, nothing but
/// digits.
fn digits(value: &str) -> Option<&str> {
    let digits = value.trim();
    let digits = digits.strip_prefix('+').unwrap_or(digits);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(digits)
}

/// A nickname is never a bare number, so the shape decides: a number-shaped value is a
/// numeric id, canonicalised here so the same number written differently is one value.
/// Anything else keeps its nickname meaning. `None` only for a value that is number-shaped
/// yet nothing but zeros: no person's number.
fn key(value: &str) -> Option<Key> {
    let Some(digits) = digits(value) else {
        return Some(Key::Nickname(value.to_string()));
    };
    let canonical = digits.trim_start_matches('0');
    (!canonical.is_empty()).then(|| Key::Number(canonical.to_string()))
}

/// The canonical form of a numeric id — digits with the leading zeros removed. `None` when the
/// value is not number-shaped or is nothing but zeros.
fn canonical_number(value: &str) -> Option<String> {
    match key(value) {
        Some(Key::Number(number)) => Some(number),
        _ => None,
    }
}

/// Refuses what can never belong to a person: the reserved `unknown` sentinel, Telegram's
/// own service identities under either spelling, and a value of nothing but zeros. A single
/// leading `@` is stripped as it always has been; what remains decides the kind.
pub(crate) fn normalize(value: &str) -> anyhow::Result<String> {
    let trimmed = value.trim();
    let trimmed = trimmed.strip_prefix('@').unwrap_or(trimmed).trim();
    match key(trimmed) {
        Some(Key::Number(id)) => {
            if is_service_id(&id) {
                anyhow::bail!(
                    "'{id}' is a Telegram service identity, not a person — pass the account's \
                     own numeric id or @username instead"
                );
            }
            Ok(id)
        }
        Some(Key::Nickname(nickname)) => {
            if nickname.is_empty() {
                anyhow::bail!(
                    "Telegram binding is empty — pass the account's numeric id or @username"
                );
            }
            if nickname == SENDER_HANDLE_UNKNOWN {
                anyhow::bail!(
                    "'unknown' is a reserved Telegram nickname, not an account — pass the \
                     account's own numeric id or @username instead"
                );
            }
            if is_service_nickname(&nickname) {
                anyhow::bail!(
                    "'@{nickname}' is a Telegram service identity, not a person — pass the \
                     account's own numeric id or @username instead"
                );
            }
            Ok(nickname)
        }
        None => anyhow::bail!(
            "a Telegram id of nothing but zeros is not a person's number — pass the account's \
             numeric id or @username"
        ),
    }
}

/// Whether `id` is one of Telegram's own non-person identities.
fn is_service_id(id: &str) -> bool {
    SERVICE_IDS.contains(&id)
}

fn is_service_nickname(nickname: &str) -> bool {
    let lowercase = nickname.to_ascii_lowercase();
    SERVICE_NICKNAMES.contains(&lowercase.as_str())
}

/// Digits alone, however spelled. A stored value that is number-shaped but nothing but
/// zeros binds nobody; it is still written as a number, so it shows as an id, never `@0`.
pub(crate) fn is_number(identifier: &str) -> bool {
    digits(identifier).is_some()
}

/// Name a Telegram binding in a message a person reads: a nickname keeps the `@` it is entered
/// with; a number is labelled as an id.
pub(crate) fn describe(identifier: &str) -> String {
    if is_number(identifier) {
        format!("id {}", identifier.trim())
    } else {
        format!("@{identifier}")
    }
}

/// The Settings → Users row's label for an account's Telegram binding: the nickname exactly as it
/// has always been shown, a number labelled as an id so it can never read as a nickname.
pub(crate) fn label(identifier: &str) -> String {
    if is_number(identifier) {
        describe(identifier)
    } else {
        identifier.to_string()
    }
}

/// Which of `bindings` is the account's Telegram binding, if it holds one — the first, since a
/// legacy account may hold several.
#[must_use]
pub(crate) fn of(bindings: &[ChannelBinding]) -> Option<&ChannelBinding> {
    bindings.iter().find(|c| c.channel == CHANNEL)
}

/// The refusal for a Telegram value another account already holds: `bind_channel` would silently
/// take that account's routing away. What happened, and a remedy any surface can act on — unbind
/// the binding already in place — because the same text reaches a tool caller, a terminal caller
/// and the desktop's Users page.
fn taken_refusal(identifier: &str, owner: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "{} is already bound to user '{owner}' — a Telegram account reaches one user; unbind it \
         from '{owner}' first",
        describe(identifier)
    )
}

#[derive(Debug, Clone)]
pub struct TelegramMatch {
    pub user_name: String,
    /// The stored identifier of the binding that matched — whose delivery address follows this
    /// sender's conversation.
    pub identifier: String,
    /// The address the binding has earned so far (`None` until that account has written): read
    /// with the match, since the caller's next question is always whether there is one.
    pub reply_target: Option<String>,
}

/// What [`rebind_for_admin`] left behind: the normalized identifier, and whether the store was
/// written at all. A re-run of the value already in place writes nothing; the legacy repair clears
/// a nickname stored as its own address, and says so.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TelegramRebind {
    pub identifier: String,
    pub changed: bool,
}

/// Ready for [`crate::users::UserStore::bind_channel`]. Refuses, in order: a value that can never
/// belong to a person ([`normalize`]); an account that already holds a Telegram binding (at most
/// one — switching ways is remove-then-attach, so re-attaching even the same value is refused);
/// and a value bound to another account (anti-steal: `bind_channel` would silently reassign it).
/// The at-most-one rule is Telegram-only.
///
/// Both refusals say what happened and name a remedy any surface can act on — unbind the
/// binding already in place — because the same text reaches the tool, the command line and the
/// desktop's Users page, and none of them can be named without being wrong on the others.
pub(crate) async fn validate(user_name: &str, value: &str) -> Result<String> {
    let identifier = normalize(value)?;
    if let Some(existing) = binding(user_name).await? {
        anyhow::bail!(
            "'{user_name}' already has a Telegram binding ({}) — an account holds at most one; \
             unbind it first",
            describe(&existing)
        );
    }
    // The at-most-one check above proved this account holds no Telegram row, so an owner
    // found here is always someone else.
    if let Some(owner) = binding_owner(&identifier).await? {
        return Err(taken_refusal(&identifier, &owner));
    }
    Ok(identifier)
}

/// Validate, then record. Returns the normalized identifier (the number itself for a numeric id).
pub(crate) async fn bind(user_name: &str, value: &str) -> Result<String> {
    let identifier = validate(user_name, value).await?;
    attach(user_name, &identifier).await?;
    Ok(identifier)
}

/// The admin's Telegram binding replaced in one step: the same account keeps at most one
/// binding, so this is remove-then-attach rather than the refusal [`validate`] makes for a second
/// attach — in one transaction, so a failed attach cannot leave the admin with no binding at all.
///
/// Idempotent — rebinding the value the admin already holds changes nothing, so a re-run of
/// `mahbot config setup --owner` leaves the binding, and the delivery address it has earned,
/// exactly as they were. The one exception is the legacy repair below, which writes to clear an
/// address an older bind stored as the nickname itself; the returned [`TelegramRebind`] says
/// which of the two happened, so a report of the run stays truthful. A value bound to ANOTHER
/// account is still refused (anti-steal: reattaching would silently take that account's routing
/// away).
pub(crate) async fn rebind_for_admin(value: &str) -> Result<TelegramRebind> {
    let identifier = normalize(value)?;
    if let Some(owner) = binding_owner(&identifier).await?
        && owner != ADMIN_USER_NAME
    {
        return Err(taken_refusal(&identifier, &owner));
    }
    let Some(existing) = binding_row(ADMIN_USER_NAME).await? else {
        attach(ADMIN_USER_NAME, &identifier).await?;
        return Ok(TelegramRebind {
            identifier,
            changed: true,
        });
    };
    // Re-attaching a NUMBER would replace the row and drop the address it has earned, so the
    // value the admin already holds is left exactly as it is. A nickname's own earned address
    // (the chat id its first message recorded) is kept for the same reason; the one write worth
    // making is the legacy repair — an address an older Settings bind stored as the nickname
    // itself — which is cleared so the owner's first message records the real one and confirms
    // the binding the report promised.
    let replaced = existing.identifier != identifier;
    let repaired = !replaced
        && !is_number(&identifier)
        && existing.reply_target.as_deref() == Some(identifier.as_str());
    if !replaced && !repaired {
        return Ok(TelegramRebind {
            identifier,
            changed: false,
        });
    }
    let tx = store()?.conn.begin_tx().await?;
    tx.execute(
        "DELETE FROM user_channels \
         WHERE user_name = ?1 AND channel = 'telegram' AND identifier = ?2",
        db::params![ADMIN_USER_NAME, existing.identifier],
    )
    .await?;
    attach_in(&tx, ADMIN_USER_NAME, &identifier).await?;
    tx.commit().await?;
    Ok(TelegramRebind {
        identifier,
        changed: true,
    })
}

/// Remove an account's Telegram binding, reporting whether one existed. Idempotent: an account
/// with no binding is the state asked for, not a failure.
pub(crate) async fn unbind(user_name: &str) -> Result<bool> {
    let Some(existing) = binding(user_name).await? else {
        return Ok(false);
    };
    store()?
        .unbind_channel(user_name, CHANNEL, &existing)
        .await?;
    Ok(true)
}

/// When `identifier` is a number, that number is also the binding's delivery address: a
/// valid private-chat address from the start (Telegram still forbids a bot to open the
/// conversation until that person writes). A nickname has no address yet, so nothing is
/// recorded for it.
pub(crate) async fn attach(user_name: &str, identifier: &str) -> Result<()> {
    let tx = store()?.conn.begin_tx().await?;
    attach_in(&tx, user_name, identifier).await?;
    tx.commit().await?;
    Ok(())
}

/// The account's Telegram binding identifier, if it holds one. An account holds at most one; a
/// legacy account with several reports the first.
pub(crate) async fn binding(user_name: &str) -> Result<Option<String>> {
    Ok(binding_row(user_name)
        .await?
        .map(|binding| binding.identifier))
}

/// The account's whole Telegram binding row, address included: what a rebind needs to tell a
/// binding already in place from one whose stored address is a legacy artifact.
async fn binding_row(user_name: &str) -> Result<Option<ChannelBinding>> {
    let bindings = store()?.get_user_channels(user_name).await?;
    Ok(of(&bindings).cloned())
}

/// The account that holds `identifier`, under any spelling of the same number, matched as on
/// the sender path.
async fn binding_owner(identifier: &str) -> Result<Option<String>> {
    let matched = match key(identifier) {
        Some(Key::Number(number)) => resolve_user(Some(&number), None).await?,
        _ => resolve_user(None, Some(identifier)).await?,
    };
    Ok(matched.map(|matched| matched.user_name))
}

/// By the sender's OWN identity, never by the conversation the event arrived in: the
/// numeric id first (it belongs to that one person and survives a rename or a dropped
/// nickname), then the nickname, which decides only when no number matches. `nickname` is
/// `None` for a sender Telegram reports without one. The matched binding's stored
/// identifier comes back alongside the account, so the caller refreshes the address that
/// actually matched.
///
/// A stored value is matched by the shape it was meant to have (`00123` is the number
/// 123); one equal to a service identity authorizes nobody.
async fn resolve_user(
    numeric_id: Option<&str>,
    nickname: Option<&str>,
) -> Result<Option<TelegramMatch>> {
    let numeric_id = numeric_id.and_then(canonical_number);
    // A sender that *is* one of Telegram's own non-person identities authorizes nobody, whatever
    // handle it carries: the anonymous group administrator and a channel-attributed post both
    // present a `from` naming a real person.
    if let Some(id) = &numeric_id
        && is_service_id(id)
    {
        return Ok(None);
    }
    let rows = store()?
        .conn
        .query(
            "SELECT user_name, identifier, reply_target FROM user_channels \
             WHERE channel = 'telegram'",
            db::params![],
        )
        .await?;
    let mut nickname_match = None;
    for row in &rows {
        let user_name: String = row.get(0)?;
        let identifier: String = row.get(1)?;
        let reply_target: Option<String> = row.get(2)?;
        match key(&identifier) {
            // A stored service identity authorizes nobody.
            Some(Key::Number(number)) if !is_service_id(&number) => {
                if numeric_id.as_deref() == Some(number.as_str()) {
                    return Ok(Some(TelegramMatch {
                        user_name,
                        identifier,
                        reply_target,
                    }));
                }
            }
            // The reserved sentinel is never a match: a binding with it
            // authorizes nobody.
            Some(Key::Nickname(nick))
                if nick != SENDER_HANDLE_UNKNOWN
                    && nickname_match.is_none()
                    && nickname == Some(nick.as_str()) =>
            {
                nickname_match = Some(TelegramMatch {
                    user_name,
                    identifier,
                    reply_target,
                });
            }
            _ => {}
        }
    }
    Ok(nickname_match)
}

/// Resolve a sender as the product decides them, record the address the message arrived from, and
/// confirm a nickname binding the moment its account first proves it owns it.
///
/// The channel reports only what Telegram told it — the numeric id and the handle; everything that
/// decides which account that is, and what the owner is told, is here. `channel` is where the
/// message arrived, and every record and reply this makes is on that channel — the product resolves
/// a sender on the channel that carried them, never on a name this module assumed.
pub(crate) async fn resolve_sender(
    channel: &str,
    sender: &crate::channels::SenderIdentity,
    address: &str,
) -> Result<Option<String>> {
    if channel != CHANNEL {
        return Ok(None);
    }
    let Some(matched) =
        resolve_user(sender.numeric_id.as_deref(), sender.nickname.as_deref()).await?
    else {
        return Ok(None);
    };
    // A nickname binding starts with no delivery address, so its first message is the moment that
    // account proves it owns the binding — the one moment worth a confirmation, and only to the
    // owner: a guest's first message confirms nothing. Read before the update below writes the
    // address, and read per message: a binding that already had an address (every numeric id, and
    // every account that has written before) never confirms. The address came with the match, so
    // this asks the table nothing.
    let first_contact =
        crate::users::is_admin_name(&matched.user_name) && matched.reply_target.is_none();
    // Update reply_target for future message delivery. The write is what makes the confirmation
    // final: a failed one is logged and the confirmation withheld, so the owner is told the binding
    // is confirmed only once the address that carries the reply is actually stored.
    let recorded =
        crate::users::update_channel_contact(channel, &matched.identifier, address).await;
    if let Err(e) = &recorded {
        tracing::warn!(error = %e, "a Telegram address could not be recorded for delivery");
    }
    if first_contact && recorded.is_ok() {
        // Best-effort: the owner's message is processed whatever the confirmation's own delivery
        // does, so a failed send is only a log line here.
        if let Err(e) = crate::channels::send_text(
            channel,
            address,
            "Owner confirmed — this Telegram account now owns MahBot.",
        )
        .await
        {
            tracing::warn!(error = %e, "the first-contact confirmation could not be sent");
        }
    }
    Ok(Some(matched.user_name))
}

/// [`attach`] inside a transaction: the same two writes, on the guard that holds them.
async fn attach_in(tx: &TxGuard<'_>, user_name: &str, identifier: &str) -> Result<()> {
    tx.execute(
        "INSERT OR REPLACE INTO user_channels (user_name, channel, identifier) \
         VALUES (?1, 'telegram', ?2)",
        db::params![user_name, identifier],
    )
    .await?;
    if is_number(identifier) {
        tx.execute(
            "UPDATE user_channels SET reply_target = ?1 \
             WHERE channel = 'telegram' AND identifier = ?2",
            db::params![identifier, identifier],
        )
        .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::users::UserStore;

    /// Start from no admin binding: the admin row is shared with every other test in this process,
    /// and a rebind's "one row" is only meaningful from a known state.
    async fn clear_admin_bindings() {
        while unbind(ADMIN_USER_NAME).await.unwrap() {}
    }

    /// The owner's Telegram delivery addresses, as the store holds them.
    async fn owner_targets(store: &UserStore) -> Vec<String> {
        store
            .get_user_channels(ADMIN_USER_NAME)
            .await
            .unwrap()
            .into_iter()
            .filter(|binding| binding.channel == CHANNEL)
            .filter_map(|binding| binding.reply_target)
            .collect()
    }

    #[test]
    fn normalize_rules() {
        // Nicknames: trim, one leading '@' stripped, then trimmed again.
        assert_eq!(normalize("alice").unwrap(), "alice");
        assert_eq!(normalize("  alice  ").unwrap(), "alice");
        assert_eq!(normalize("@alice").unwrap(), "alice");
        assert_eq!(normalize(" @ alice ").unwrap(), "alice");
        // Reserved sentinel is rejected (case-sensitively — "Unknown" stays bindable).
        assert!(normalize("unknown").is_err());
        assert!(normalize("   ").is_err());
        assert!(normalize("@").is_err());
        assert_eq!(normalize("Unknown").unwrap(), "Unknown");
        // A nickname can never be a bare number, so digits are the number
        // itself — however they are spelled.
        assert_eq!(normalize("123456789").unwrap(), "123456789");
        assert_eq!(normalize("  +00123 ").unwrap(), "123");
        assert_eq!(normalize("@123").unwrap(), "123");
        assert_eq!(normalize("alice123").unwrap(), "alice123");
        // Nothing but zeros is no person's number.
        assert!(normalize("0").is_err());
        assert!(normalize("000").is_err());
        assert!(normalize("+000").is_err());
        // Telegram's own service identities, under either spelling.
        assert!(normalize("777000").is_err());
        assert!(normalize("1087968824").is_err());
        assert!(normalize("136817688").is_err());
        assert!(normalize("@GroupAnonymousBot").is_err());
        assert!(normalize("channel_bot").is_err());
    }

    #[tokio::test]
    async fn validate_guards() {
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        store.add_user("bind_guard_owner").await.unwrap();
        store
            .bind_channel("bind_guard_owner", CHANNEL, "guard_handle")
            .await
            .unwrap();

        // Anti-steal: a different user cannot take over the handle.
        let err = validate("bind_guard_other", "guard_handle")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("bind_guard_owner"),
            "error must name the current owner: {err}"
        );

        // At-most-one: even re-attaching the identical value is refused, and the refusal names the
        // binding in the way — how to free it belongs to the surface, not to this message.
        let err = validate("bind_guard_owner", "@guard_handle")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("@guard_handle") && err.to_string().contains("at most one"),
            "error must name the existing binding and the rule it breaks: {err}"
        );

        // Reserved sentinel is rejected, fail-closed.
        let err = validate("bind_guard_owner", "unknown").await.unwrap_err();
        assert!(
            err.to_string().contains("reserved"),
            "error must mention 'reserved': {err}"
        );
    }

    /// The admin's binding is replaceable in one step — that is what makes
    /// `mahbot config setup --owner` runnable at any time — while another account's
    /// binding stays untouchable, and a nickname starts with no delivery address so
    /// the first message from that account is what confirms it.
    #[tokio::test]
    async fn rebinding_the_admin_replaces_its_binding_but_never_steals_one() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        store.ensure_admin_user().await.unwrap();
        clear_admin_bindings().await;
        store.add_user("rebind_other").await.unwrap();

        let first = rebind_for_admin("@first_owner").await.unwrap();
        assert_eq!(first.identifier, "first_owner");
        assert!(first.changed, "a first binding is a write");
        assert_eq!(
            binding(ADMIN_USER_NAME).await.unwrap(),
            Some("first_owner".to_string())
        );
        assert!(
            owner_targets(store).await.is_empty(),
            "a nickname has no address until that account writes to the bot"
        );

        // Rebinding the same value is the idempotent re-run of the same command: it writes
        // nothing, so a report of the run says nothing changed.
        let again = rebind_for_admin("first_owner").await.unwrap();
        assert_eq!(again.identifier, "first_owner");
        assert!(!again.changed, "a value already in place is no write");
        assert_eq!(
            store
                .get_user_channels(ADMIN_USER_NAME)
                .await
                .unwrap()
                .iter()
                .filter(|binding| binding.channel == CHANNEL)
                .count(),
            1,
            "a rebind must leave exactly one Telegram row"
        );

        // A different value replaces it rather than joining it.
        let second = rebind_for_admin("second_owner").await.unwrap();
        assert_eq!(second.identifier, "second_owner");
        assert!(second.changed);
        assert_eq!(
            binding(ADMIN_USER_NAME).await.unwrap(),
            Some("second_owner".to_string())
        );

        // A number is its own address from the start.
        let numbered = rebind_for_admin(" 00123 ").await.unwrap();
        assert_eq!(numbered.identifier, "123");
        assert!(numbered.changed);
        assert_eq!(owner_targets(store).await, vec!["123".to_string()]);
        // The idempotent re-run of that same command changes nothing — the address it earned
        // stays, so the owner remains reachable and their next message is no first contact.
        let unchanged = rebind_for_admin("123").await.unwrap();
        assert_eq!(unchanged.identifier, "123");
        assert!(!unchanged.changed);
        assert_eq!(
            owner_targets(store).await,
            vec!["123".to_string()],
            "a same-value rebind must keep the delivery address"
        );

        // Anti-steal: another account's binding is never taken over.
        bind("rebind_other", "someone_else").await.unwrap();
        let err = rebind_for_admin("@someone_else").await.unwrap_err();
        assert!(
            err.to_string().contains("rebind_other"),
            "the refusal must name the account that holds it: {err}"
        );
        assert_eq!(
            binding(ADMIN_USER_NAME).await.unwrap(),
            Some("123".to_string()),
            "a refused rebind must leave the admin's own binding alone"
        );

        // The admin row is shared with every other test in this process: leave it as found.
        unbind(ADMIN_USER_NAME).await.unwrap();
    }

    /// The two writers of the admin's binding agree on what "no address yet" means: a nickname has
    /// none. An address an older Settings bind stored as the nickname itself is cleared by the
    /// idempotent re-run, so the owner's first message records the real one and confirms the
    /// binding the report promised.
    #[tokio::test]
    async fn a_rebind_clears_an_address_stored_as_the_nickname() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        store.ensure_admin_user().await.unwrap();
        clear_admin_bindings().await;
        bind(ADMIN_USER_NAME, "legacy_owner").await.unwrap();
        // What the old Settings bind wrote: the nickname as its own starting address.
        store
            .update_channel_contact(CHANNEL, "legacy_owner", "legacy_owner")
            .await
            .unwrap();
        assert_eq!(owner_targets(store).await, vec!["legacy_owner".to_string()]);

        let repaired = rebind_for_admin("legacy_owner").await.unwrap();
        assert_eq!(repaired.identifier, "legacy_owner");
        assert!(
            repaired.changed,
            "clearing the stored nickname is a write, and the report must say so"
        );
        assert!(
            owner_targets(store).await.is_empty(),
            "a nickname is no delivery address, so the re-run must leave none"
        );

        // With the address gone, the same run is a true no-op.
        let settled = rebind_for_admin("legacy_owner").await.unwrap();
        assert!(!settled.changed);

        // An address the account EARNED at first contact is not the legacy artifact: the same
        // idempotent re-run keeps it, so the owner stays reachable.
        store
            .update_channel_contact(CHANNEL, "legacy_owner", "424242")
            .await
            .unwrap();
        let kept = rebind_for_admin("legacy_owner").await.unwrap();
        assert!(!kept.changed, "an earned address is not a repair");
        assert_eq!(owner_targets(store).await, vec!["424242".to_string()]);

        // The admin row is shared with every other test in this process: leave it as found.
        unbind(ADMIN_USER_NAME).await.unwrap();
    }

    /// Unbinding the admin removes its one Telegram binding and is idempotent: an
    /// admin with no binding is the state the command asks for.
    #[tokio::test]
    async fn unbinding_the_admin_reports_whether_a_binding_was_there() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        store.ensure_admin_user().await.unwrap();
        clear_admin_bindings().await;

        assert!(
            !unbind(ADMIN_USER_NAME).await.unwrap(),
            "nothing was bound, so nothing was removed"
        );

        rebind_for_admin("owner_to_remove").await.unwrap();
        assert!(unbind(ADMIN_USER_NAME).await.unwrap());
        assert_eq!(binding(ADMIN_USER_NAME).await.unwrap(), None);
        assert!(
            !unbind(ADMIN_USER_NAME).await.unwrap(),
            "the second run finds nothing to remove"
        );
    }

    /// A binding by number is kept as the number itself, carries its own
    /// delivery address from the moment it is attached, and matches a sender by
    /// that number.
    #[tokio::test]
    async fn numeric_telegram_bindings_match_by_sender_identity() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        for name in ["num_owner", "nick_owner", "num_taker"] {
            store.add_user(name).await.unwrap();
        }

        bind("nick_owner", "frank").await.unwrap();
        assert_eq!(
            bind("num_owner", " +00123 ").await.unwrap(),
            "123",
            "the number itself is what is kept"
        );
        assert_eq!(
            store.get_user_channels("num_owner").await.unwrap()[0]
                .reply_target
                .as_deref(),
            Some("123"),
            "a number is its own deliverable address"
        );
        // The same number written differently is the same value: another
        // account cannot take it over by spelling it differently.
        let err = validate("num_taker", " 00123 ").await.unwrap_err();
        assert!(
            err.to_string().contains("num_owner"),
            "a differently spelled number is the same binding: {err}"
        );

        // A sender with no nickname is matched by their number alone. (The number outranking a
        // bound nickname is pinned by `a_number_outranks_a_nickname_bound_to_another_account`.)
        let matched = resolve_user(Some("123"), None)
            .await
            .unwrap()
            .expect("the number binds");
        assert_eq!(matched.user_name, "num_owner");
        assert_eq!(matched.identifier, "123");

        // The nickname decides where no number matches.
        let matched = resolve_user(Some("124"), Some("frank"))
            .await
            .unwrap()
            .expect("a nickname-only sender matches their nickname");
        assert_eq!(matched.user_name, "nick_owner");

        // An unbound identity matches nobody.
        assert!(
            resolve_user(Some("124"), Some("frank_ish"))
                .await
                .unwrap()
                .is_none()
        );

        // A stored spelling of the same number is the same binding.
        store
            .unbind_channel("num_owner", CHANNEL, "123")
            .await
            .unwrap();
        store
            .bind_channel("nick_owner", CHANNEL, "00123 ")
            .await
            .unwrap();
        let matched = resolve_user(Some("123"), None)
            .await
            .unwrap()
            .expect("a stored non-canonical spelling is matched as the number");
        assert_eq!(matched.user_name, "nick_owner");

        // A stored service identity authorizes nobody.
        store
            .bind_channel("nick_owner", CHANNEL, "777000")
            .await
            .unwrap();
        assert!(resolve_user(Some("777000"), None).await.unwrap().is_none());

        // A legacy row holding the reserved sentinel stays inert: it is never a
        // nickname match, so a sender reporting that nickname cannot authorize
        // through it.
        store
            .bind_channel("nick_owner", CHANNEL, "unknown")
            .await
            .unwrap();
        assert!(resolve_user(None, Some("unknown")).await.unwrap().is_none());

        // Every row bound here is this test's own, and the store is shared with the other tests
        // in this process: remove them so the numbers they hold bind nobody else.
        for identifier in ["frank", "00123 ", "777000", "unknown"] {
            store
                .unbind_channel("nick_owner", CHANNEL, identifier)
                .await
                .unwrap();
        }
    }

    /// The sender's own number decides over a nickname bound to another account, whichever row
    /// the scan visits first: a rename must never hand a message to the wrong account.
    #[tokio::test]
    async fn a_number_outranks_a_nickname_bound_to_another_account() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        for name in ["num_rank", "nick_rank"] {
            store.add_user(name).await.unwrap();
        }
        // `!` sorts before any digit, so the nickname's row is visited first: returning the first
        // matching row of either kind would hand the message to `nick_rank`.
        bind("num_rank", "27182818").await.unwrap();
        bind("nick_rank", "!ranknick").await.unwrap();
        let sender = crate::channels::SenderIdentity::new(
            Some("27182818".to_string()),
            Some("!ranknick".to_string()),
        );
        assert_eq!(
            resolve_sender(CHANNEL, &sender, "42").await.unwrap(),
            Some("num_rank".to_string()),
            "the number must outrank the nickname"
        );
        for (name, identifier) in [("num_rank", "27182818"), ("nick_rank", "!ranknick")] {
            store
                .unbind_channel(name, CHANNEL, identifier)
                .await
                .unwrap();
        }
    }

    /// A sender that is one of Telegram's own service identities authorizes nobody, whatever
    /// nickname it carries — even one bound to an account.
    #[tokio::test]
    async fn a_service_identity_sender_authorizes_nobody() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        store.add_user("service_owner").await.unwrap();
        bind("service_owner", "!servicebound").await.unwrap();
        for service_id in SERVICE_IDS {
            let sender = crate::channels::SenderIdentity::new(
                Some(service_id.to_string()),
                Some("!servicebound".to_string()),
            );
            assert_eq!(
                resolve_sender(CHANNEL, &sender, "42").await.unwrap(),
                None,
                "{service_id} is a service identity, not a person"
            );
        }
        store
            .unbind_channel("service_owner", CHANNEL, "!servicebound")
            .await
            .unwrap();
    }
}
