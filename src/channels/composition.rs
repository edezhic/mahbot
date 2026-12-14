//! The composition root: the only place a transport is constructed and registered. Lifecycle serves
//! it by name, dispatch asks the channel a message arrived on, storage knows only `(channel,
//! identifier)`; nothing else names one. Nothing here knows the transport's behaviour, its
//! configuration or any special case of it.

use crate::channels::{ChannelMessage, lifecycle, telegram};

/// Runs before the configuration loads: the first saved credential must be checkable before any
/// listener exists to ask, and the store may already hold one.
pub fn install() {
    let services =
        crate::channels::product::services(telegram::NAME, crate::telegram_bot_api::relay());
    crate::channels::install_credential_owner(telegram::credential_claim(services.clone()));
    lifecycle::register(telegram::NAME, telegram::build);
    lifecycle::install(services);
}

/// Serve it for the life of the process.
pub async fn serve(tx: tokio::sync::mpsc::Sender<ChannelMessage>) {
    telegram::serve(tx).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The policy spells the channel itself, so a drift stops it matching silently.
    #[test]
    fn the_account_policy_names_the_channel_this_root_registers() {
        assert_eq!(crate::users::telegram::CHANNEL, telegram::NAME);
    }
}
