//! The composition root: the one place a transport is constructed and registered.
//!
//! Nothing else in the product names one — [`super::lifecycle`] serves whatever is registered here
//! by name, [`super::dispatch_control_input`] asks the channel a message arrived on, and the
//! storage layer knows only `(channel, identifier)`. Nothing here knows the transport's behaviour,
//! its configuration or any special case of it: when the channel moves into a package of its own,
//! these two functions become that package's registration entry.

use crate::channels::{ChannelMessage, lifecycle, telegram};

/// Install the transport this product serves: its services, its claim on the credential it owns,
/// and the constructor [`lifecycle`] builds it with.
///
/// Before the configuration loads: the first credential an installation saves has to be checkable
/// before any listener exists to ask, and the store may already hold one.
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

    /// The account policy spells the channel itself, so it carries no dependency on the transport's
    /// module; if the two spellings drift apart the policy silently stops matching its messages.
    #[test]
    fn the_account_policy_names_the_channel_this_root_registers() {
        assert_eq!(crate::users::telegram::CHANNEL, telegram::NAME);
    }
}
