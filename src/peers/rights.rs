//! The peer layer's rights: the «переписка» right (messages and attachments) and the stable local
//! pair binding it is granted on.

use anyhow::{Result, anyhow, bail};
use mahbot_peers::identity::Fingerprint;
use mahbot_peers::peer::{
    Binding, Label, Machine, Operation, Pair, PersonName, Right, RightName, Rights, RightsConfig,
};

use super::{MESSAGING_RIGHT, PAIR_BINDING_LABEL, RIGHT_LABEL};

/// The library's name for the right «переписка».
pub(crate) fn messaging_right_name() -> Result<RightName> {
    RightName::new(MESSAGING_RIGHT)
        .map_err(|error| anyhow!("cannot name the messaging right: {error}"))
}

/// Refuse an owner-supplied right selector other than the one declared right — the visible
/// «переписка» label (messages and attachments) or the library's ASCII identifier, in any case;
/// `None` means that right.
pub(crate) fn validate_right_selector(selector: Option<&str>) -> Result<()> {
    if let Some(selector) = selector.map(str::trim).filter(|value| !value.is_empty()) {
        let key = crate::util::caseless_name_key(selector);
        if key != crate::util::caseless_name_key(RIGHT_LABEL)
            && key != crate::util::caseless_name_key(MESSAGING_RIGHT)
        {
            bail!(
                "unknown right '{selector}' — the only right in this version is «{RIGHT_LABEL}» \
                 (messages and attachments)"
            );
        }
    }
    Ok(())
}

/// The owner's person name for rights changes and clearing a pairing lock.
pub(crate) fn owner_person_name() -> Result<PersonName> {
    PersonName::new(crate::users::ADMIN_USER_NAME)
        .map_err(|error| anyhow!("cannot name the owner: {error}"))
}

/// Grant the «переписка» right to a pair as the owner.
pub(crate) fn grant_messaging_right(rights: &Rights, pair: &Pair) -> Result<()> {
    let right = messaging_right_name()?;
    let by = owner_person_name()?;
    rights
        .grant(pair, right, by, None)
        .map(|_| ())
        .map_err(|error| anyhow!("granting «{RIGHT_LABEL}» failed: {error}"))
}

/// Revoke the «переписка» right from a pair as the owner.
pub(crate) fn withdraw_messaging_right(rights: &Rights, pair: &Pair) -> Result<()> {
    let right = messaging_right_name()?;
    let by = owner_person_name()?;
    rights
        .withdraw(pair, right, by)
        .map(|_| ())
        .map_err(|error| anyhow!("revoking «{RIGHT_LABEL}» failed: {error}"))
}

/// The rights declaration: the one right, guarding both received messages and their attachments.
pub(crate) fn rights_config() -> Result<RightsConfig> {
    let name = messaging_right_name()?;
    Ok(RightsConfig::new()
        .right(name.clone())
        .operation(Operation::ReceiveMessage, name.clone())
        .operation(Operation::ReceiveAttachments, name))
}

/// The stable local binding label of every pair on this machine.
pub(crate) fn binding() -> Result<Binding> {
    let label = Label::new(PAIR_BINDING_LABEL)
        .map_err(|error| anyhow!("cannot name the pair binding: {error}"))?;
    Ok(Binding::new(label))
}

/// The pair handle of a paired record, binding it with this machine's stable label when the
/// record carries none yet.
pub(crate) fn ensure_bound_pair(rights: &Rights, peer: &Fingerprint) -> Result<Pair> {
    if let Some(pair) = rights
        .bound_pair(peer)
        .map_err(|error| anyhow!("reading the pair binding failed: {error}"))?
    {
        return Ok(pair);
    }
    rights
        .bind(peer, binding()?)
        .map_err(|error| anyhow!("binding the pair failed: {error}"))?;
    rights
        .bound_pair(peer)
        .map_err(|error| anyhow!("reading the pair binding failed: {error}"))?
        .ok_or_else(|| anyhow!("the paired record has no binding"))
}

/// State of the «переписка» right on a pair.
pub(crate) enum MessagingRightState {
    Absent,
    Off,
    Live,
}

/// Whether the «переписка» right is among these rights.
pub(crate) fn rights_have_messaging(rows: &[Right]) -> bool {
    rows.iter()
        .any(|right| right.name().as_str() == MESSAGING_RIGHT)
}

/// Read the pair's «переписка» right: never granted, granted but not live, or live.
pub(crate) fn messaging_right_state(rights: &Rights, pair: &Pair) -> Result<MessagingRightState> {
    let rows = rights
        .rights(pair)
        .map_err(|error| anyhow!("reading peer rights failed: {error}"))?;
    if !rights_have_messaging(&rows) {
        return Ok(MessagingRightState::Absent);
    }
    let live = rights
        .live(pair)
        .map_err(|error| anyhow!("reading live peer rights failed: {error}"))?;
    if rights_have_messaging(&live) {
        Ok(MessagingRightState::Live)
    } else {
        Ok(MessagingRightState::Off)
    }
}

/// Whether a paired peer's «переписка» right is live; false when the peer has no binding or no
/// live right. A storage or rights read failure is propagated.
pub(crate) fn peer_messaging_live(machine: &Machine, peer: &Fingerprint) -> Result<bool> {
    let rights = machine.rights();
    let Some(pair) = rights
        .bound_pair(peer)
        .map_err(|error| anyhow!("reading the pair binding failed: {error}"))?
    else {
        return Ok(false);
    };
    Ok(matches!(
        messaging_right_state(rights, &pair)?,
        MessagingRightState::Live
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_right_selector_accepts_the_visible_label_and_identifier_in_any_case() {
        for selector in [
            None,
            Some(""),
            Some("переписка"),
            Some("ПЕРЕПИСКА"),
            Some("messaging"),
            Some("MESSAGING"),
        ] {
            validate_right_selector(selector)
                .unwrap_or_else(|error| panic!("{selector:?}: {error}"));
        }
        assert!(validate_right_selector(Some("переписки")).is_err());
        assert!(validate_right_selector(Some("other")).is_err());
    }
}
