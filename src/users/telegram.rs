//! The product's Telegram account-binding policy: how a Telegram identifier is spelled and
//! canonicalised ([`normalize`]), which identities can never belong to a person (the reserved
//! [`SENDER_HANDLE_UNKNOWN`], [`is_service_id`]), that an account holds at most one binding, and
//! the store operations that apply those rules ([`bind`], [`rebind_for_admin`], [`unbind`],
//! [`resolve_sender`]). The account store ([`crate::users`]) knows only `(channel, identifier,
//! reply_target)`.

use crate::channels::contract::SENDER_HANDLE_UNKNOWN;
use crate::db::{self, TxGuard};
use crate::users::{ADMIN_USER_NAME, ChannelBinding, UserStore};
use anyhow::Result;

/// The channel this policy is for, spelled here rather than imported so the account policy carries
/// no dependency on the transport's module; the composition root pins the two spellings together.
pub(crate) const CHANNEL: &str = "telegram";

/// The account store, or a refusal while boot has not brought it up: these helpers are reached from
/// a GUI task and the `mahbot_config` tool, so this is an error the surface shows, not a panic.
fn store() -> Result<&'static UserStore> {
    crate::users::store_if_ready()
        .ok_or_else(|| anyhow::anyhow!("the account store is not running yet"))
}

/// Telegram's own non-person identities, refused as bindings and as senders: the anonymous group
/// administrator (1087968824), a message attributed to a channel (136817688), and a channel post
/// auto-forwarded into a linked discussion group (777000).
const SERVICE_IDS: [&str; 3] = ["1087968824", "136817688", "777000"];

const SERVICE_NICKNAMES: [&str; 2] = ["groupanonymousbot", "channel_bot"];

enum Key {
    Number(String),
    Nickname(String),
}

fn digits(value: &str) -> Option<&str> {
    let digits = value.trim();
    let digits = digits.strip_prefix('+').unwrap_or(digits);
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(digits)
}

/// A nickname is never a bare number, so the shape decides: a number-shaped value is a numeric id,
/// canonicalised so the same number written differently is one value. `None` only for a value that
/// is number-shaped yet nothing but zeros.
fn key(value: &str) -> Option<Key> {
    let Some(digits) = digits(value) else {
        return Some(Key::Nickname(value.to_string()));
    };
    let canonical = digits.trim_start_matches('0');
    (!canonical.is_empty()).then(|| Key::Number(canonical.to_string()))
}

fn canonical_number(value: &str) -> Option<String> {
    match key(value) {
        Some(Key::Number(number)) => Some(number),
        _ => None,
    }
}

/// Refuses what can never belong to a person: the `unknown` sentinel, Telegram's service identities
/// under either spelling, and a value of nothing but zeros. A single leading `@` is stripped.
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

fn is_service_id(id: &str) -> bool {
    SERVICE_IDS.contains(&id)
}

fn is_service_nickname(nickname: &str) -> bool {
    let lowercase = nickname.to_ascii_lowercase();
    SERVICE_NICKNAMES.contains(&lowercase.as_str())
}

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

#[must_use]
pub(crate) fn of(bindings: &[ChannelBinding]) -> Option<&ChannelBinding> {
    bindings.iter().find(|c| c.channel == CHANNEL)
}

/// The refusal for a Telegram value another account already holds, which `bind_channel` would
/// silently take over. It names a remedy any surface can act on — unbind the binding in place —
/// because the same text reaches a tool caller, a terminal caller and the Users page.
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
    pub identifier: String,
    /// The address the binding has earned so far: `None` until that account has written.
    pub reply_target: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TelegramRebind {
    pub identifier: String,
    pub changed: bool,
}

/// Ready for [`crate::users::UserStore::bind_channel`]. Refuses, in order: a value that can never
/// belong to a person ([`normalize`]); an account that already holds a Telegram binding (at most
/// one — switching ways is remove-then-attach, so re-attaching even the same value is refused); and
/// a value bound to another account (anti-steal: `bind_channel` would silently reassign it). The
/// at-most-one rule is Telegram-only.
///
/// Both refusals say what happened and name a remedy any surface can act on — unbind the binding
/// already in place — because the same text reaches the tool, the command line and the Users page,
/// and none of them can be named without being wrong on the others.
pub(crate) async fn validate(user_name: &str, value: &str) -> Result<String> {
    let identifier = normalize(value)?;
    if let Some(existing) = binding(user_name).await? {
        anyhow::bail!(
            "'{user_name}' already has a Telegram binding ({}) — an account holds at most one; \
             unbind it first",
            describe(&existing)
        );
    }
    if let Some(owner) = binding_owner(&identifier).await? {
        return Err(taken_refusal(&identifier, &owner));
    }
    Ok(identifier)
}

pub(crate) async fn bind(user_name: &str, value: &str) -> Result<String> {
    let identifier = validate(user_name, value).await?;
    attach(user_name, &identifier).await?;
    Ok(identifier)
}

/// The admin's Telegram binding replaced in one step: remove-then-attach in ONE transaction rather
/// than the refusal [`validate`] makes for a second attach, so a failed attach cannot leave the
/// admin with no binding. Idempotent — rebinding the value already held keeps the binding and its
/// earned address, except for the legacy repair that clears an address an older bind stored as the
/// nickname itself; [`TelegramRebind`] says which happened. A value bound to ANOTHER account is
/// refused.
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
    // Re-attaching a NUMBER would drop the address it earned, so the value the admin already holds
    // is left as it is; a nickname's earned address is kept likewise. The one write worth making is
    // the legacy repair, cleared so the owner's first message records the real address.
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

pub(crate) async fn unbind(user_name: &str) -> Result<bool> {
    let Some(existing) = binding(user_name).await? else {
        return Ok(false);
    };
    store()?
        .unbind_channel(user_name, CHANNEL, &existing)
        .await?;
    Ok(true)
}

/// A numeric `identifier` is also the binding's delivery address — valid from the start, though
/// Telegram still forbids a bot to open the conversation until that person writes. A nickname has
/// no address yet, so nothing is recorded for it.
pub(crate) async fn attach(user_name: &str, identifier: &str) -> Result<()> {
    let tx = store()?.conn.begin_tx().await?;
    attach_in(&tx, user_name, identifier).await?;
    tx.commit().await?;
    Ok(())
}

pub(crate) async fn binding(user_name: &str) -> Result<Option<String>> {
    Ok(binding_row(user_name)
        .await?
        .map(|binding| binding.identifier))
}

async fn binding_row(user_name: &str) -> Result<Option<ChannelBinding>> {
    let bindings = store()?.get_user_channels(user_name).await?;
    Ok(of(&bindings).cloned())
}

async fn binding_owner(identifier: &str) -> Result<Option<String>> {
    let matched = match key(identifier) {
        Some(Key::Number(number)) => resolve_user(Some(&number), None).await?,
        _ => resolve_user(None, Some(identifier)).await?,
    };
    Ok(matched.map(|matched| matched.user_name))
}

/// By the sender's OWN identity, never by the conversation: the numeric id first (it survives a
/// rename), then the nickname, which decides only when no number matches. The matched binding's
/// stored identifier comes back alongside the account.
///
/// A stored value is matched by the shape it was meant to have (`00123` is the number 123); one
/// equal to a service identity authorizes nobody.
async fn resolve_user(
    numeric_id: Option<&str>,
    nickname: Option<&str>,
) -> Result<Option<TelegramMatch>> {
    let numeric_id = numeric_id.and_then(canonical_number);
    // A sender that *is* one of Telegram's own non-person identities authorizes nobody, whatever
    // handle it carries: the anonymous administrator and a channel post both present a real person.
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
            Some(Key::Number(number)) if !is_service_id(&number) => {
                if numeric_id.as_deref() == Some(number.as_str()) {
                    return Ok(Some(TelegramMatch {
                        user_name,
                        identifier,
                        reply_target,
                    }));
                }
            }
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
/// decides which account that is, and what the owner is told, lives here. Every record and reply
/// this makes is on the channel that carried the message, never on a name this module assumed.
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
    // owner. Read before the update below writes the address: a binding that already had one never
    // confirms, and the address came with the match, so this asks the table nothing.
    let first_contact =
        crate::users::is_admin_name(&matched.user_name) && matched.reply_target.is_none();
    // The write is what makes the confirmation final: a failed one is logged and the confirmation
    // withheld, so the owner hears "confirmed" only once the reply's address is stored.
    let recorded =
        crate::users::update_channel_contact(channel, &matched.identifier, address).await;
    if let Err(e) = &recorded {
        tracing::warn!(error = %e, "a Telegram address could not be recorded for delivery");
    }
    if first_contact && recorded.is_ok() {
        // Best effort: a failed confirmation is logged and the stored address still stands.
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

    /// Start from no admin binding: the admin row is shared with every other test in this process.
    async fn clear_admin_bindings() {
        while unbind(ADMIN_USER_NAME).await.unwrap() {}
    }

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
        assert_eq!(normalize("alice").unwrap(), "alice");
        assert_eq!(normalize("  alice  ").unwrap(), "alice");
        assert_eq!(normalize("@alice").unwrap(), "alice");
        assert_eq!(normalize(" @ alice ").unwrap(), "alice");
        assert!(normalize("unknown").is_err());
        assert!(normalize("   ").is_err());
        assert!(normalize("@").is_err());
        assert_eq!(normalize("Unknown").unwrap(), "Unknown");
        assert_eq!(normalize("123456789").unwrap(), "123456789");
        assert_eq!(normalize("  +00123 ").unwrap(), "123");
        assert_eq!(normalize("@123").unwrap(), "123");
        assert_eq!(normalize("alice123").unwrap(), "alice123");
        assert!(normalize("0").is_err());
        assert!(normalize("000").is_err());
        assert!(normalize("+000").is_err());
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

        let err = validate("bind_guard_other", "guard_handle")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("bind_guard_owner"),
            "error must name the current owner: {err}"
        );

        let err = validate("bind_guard_owner", "@guard_handle")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("@guard_handle") && err.to_string().contains("at most one"),
            "error must name the existing binding and the rule it breaks: {err}"
        );

        let err = validate("bind_guard_owner", "unknown").await.unwrap_err();
        assert!(
            err.to_string().contains("reserved"),
            "error must mention 'reserved': {err}"
        );
    }

    /// The two writers of the admin's binding agree on what "no address yet" means: a nickname has
    /// none. An address an older Settings bind stored as the nickname is cleared by the re-run.
    #[tokio::test]
    async fn a_rebind_clears_an_address_stored_as_the_nickname() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = store().expect("the test store is up");
        store.ensure_admin_user().await.unwrap();
        clear_admin_bindings().await;
        bind(ADMIN_USER_NAME, "legacy_owner").await.unwrap();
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

        unbind(ADMIN_USER_NAME).await.unwrap();
    }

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
