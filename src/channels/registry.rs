//! The channel registry: which transports are registered, what a hot reload moved past, and the one
//! global handle the rest of the product reaches them through.
//!
//! Not part of the interface ([`super::contract`]) — this is the product's side of it. Building,
//! registering and retiring a channel is [`super::lifecycle`]'s.

use crate::channels::Channel;
use crate::util::UnwrapPoison;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Registry of all active channels, keyed by [`Channel::name()`], routing outbound replies, agent
/// responses and typing indicators.
#[derive(Default)]
pub struct ChannelRegistry {
    channels: RwLock<HashMap<String, Arc<dyn Channel>>>,
    /// What the replaces under each name have moved past: [`ReplacedChannels`].
    replaced: RwLock<HashMap<String, Arc<ReplacedChannels>>>,
    /// The transports the product is configured to serve, declared before their listeners start
    /// (see [`Self::declare`]).
    declared: Mutex<HashSet<String>>,
    /// The names a notice was dropped for because their transport had not come up yet, and so are
    /// reported once rather than once per notice (see [`Self::note_waiting`]).
    waiting: Mutex<HashSet<String>>,
}

/// The channels a name's replaces have moved past and no replacement has confirmed stopped — what a
/// replacement waits out before it takes over. Held per name by the registry, not by the channels:
/// every replacement landing while an earlier one waits must wait for the same frames.
///
/// An entry stays alive until [`Self::retire`] drops it, and the registry holds one per name for
/// the process's life: a second user of [`ChannelRegistry::replaced`] that records without retiring
/// would pin its channels alive forever. The channel a hand-over is about to start is deliberately
/// left in the list, so an entry may outlive the hand-over that first met it.
#[derive(Default)]
pub(crate) struct ReplacedChannels {
    channels: Mutex<Vec<Arc<dyn Channel>>>,
}

impl ReplacedChannels {
    /// The channels moved past so far, oldest first.
    #[must_use]
    pub(crate) fn snapshot(&self) -> Vec<Arc<dyn Channel>> {
        self.channels.lock().unwrap_poison().clone()
    }

    /// Note a channel the registry has moved past. Recording one twice is a no-op: a save and a
    /// teardown can both move past it, and it must not be waited out twice.
    pub(crate) fn record(&self, channel: Arc<dyn Channel>) {
        let mut held = self.channels.lock().unwrap_poison();
        if !held.iter().any(|held| Arc::ptr_eq(held, &channel)) {
            held.push(channel);
        }
    }

    /// The most recent channel a replace moved past, if any — a read, not a copy of the list.
    #[must_use]
    pub(crate) fn last(&self) -> Option<Arc<dyn Channel>> {
        self.channels.lock().unwrap_poison().last().cloned()
    }

    /// Drop a channel, once a replacement has confirmed it stopped.
    pub(crate) fn retire(&self, channel: &Arc<dyn Channel>) {
        self.channels
            .lock()
            .unwrap_poison()
            .retain(|held| !Arc::ptr_eq(held, channel));
    }
}

impl ChannelRegistry {
    /// Register a channel under its name; a duplicate name is skipped with a warning. A registered
    /// channel is serving, so a notice that was dropped before it came up is no longer waiting on it.
    pub fn register(&self, channel: Arc<dyn Channel>) {
        let name = channel.name().to_string();
        {
            let mut map = self.channels.write().unwrap_poison();
            if let std::collections::hash_map::Entry::Vacant(entry) = map.entry(name.clone()) {
                entry.insert(channel);
            } else {
                tracing::warn!(
                    channel = %name,
                    "Channel registry: duplicate name — skipping register"
                );
            }
        }
        self.note_serving(&name);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Channel>> {
        self.channels.read().unwrap_poison().get(name).cloned()
    }

    /// The channel registered under `name`, or the most recent one a replace moved past. A hot
    /// reload takes the live channel out of the registry for a moment, and exactly then a send has
    /// to reach the instance still winding down instead of finding nothing.
    pub fn get_or_last(&self, name: &str) -> Option<Arc<dyn Channel>> {
        self.get(name).or_else(|| self.last_replaced(name))
    }

    /// The most recent channel a replace moved past under `name`, when there is one. A pure read,
    /// unlike [`Self::replaced`]: a caller on the message path must not create the name's record
    /// for every channel name it sees.
    fn last_replaced(&self, name: &str) -> Option<Arc<dyn Channel>> {
        self.replaced.read().unwrap_poison().get(name)?.last()
    }

    /// Replace a channel, returning the previous one if any and recording it as a channel the new
    /// instance has to wait out (the name's `ReplacedChannels`, via `Self::replaced`). Unlike
    /// [`Self::register`], this **always** inserts. Used to hot-reload a channel without a restart.
    pub fn replace(&self, channel: Arc<dyn Channel>) -> Option<Arc<dyn Channel>> {
        let name = channel.name().to_string();
        let previous = self
            .channels
            .write()
            .unwrap_poison()
            .insert(name.clone(), channel);
        if let Some(previous) = &previous {
            self.replaced(&name).record(Arc::clone(previous));
        }
        self.note_serving(&name);
        previous
    }

    /// What the replaces under `name` have moved past. The same handle every time, so a replacement
    /// landing while an earlier one waits reads — and records into — the same list.
    #[must_use]
    pub(crate) fn replaced(&self, name: &str) -> Arc<ReplacedChannels> {
        if let Some(held) = self.replaced.read().unwrap_poison().get(name) {
            return Arc::clone(held);
        }
        let mut map = self.replaced.write().unwrap_poison();
        Arc::clone(
            map.entry(name.to_string())
                .or_insert_with(|| Arc::new(ReplacedChannels::default())),
        )
    }

    /// Remove a channel only if it is still `expected` — the instance the caller stopped — and
    /// report whether it was. A teardown that runs after the registry has moved on (a new
    /// credential saved while the old listener winds down) must leave the live channel in place, or
    /// every outbound send loses its channel and no later restart reaches the listener actually
    /// running.
    pub fn unregister_if(&self, expected: &Arc<dyn Channel>) -> bool {
        let name = expected.name().to_string();
        let mut map = self.channels.write().unwrap_poison();
        if map
            .get(&name)
            .is_some_and(|current| Arc::ptr_eq(current, expected))
        {
            map.remove(&name);
            true
        } else {
            false
        }
    }

    /// Return a snapshot of all registered channels (name → Arc clone).
    pub fn list(&self) -> Vec<(String, Arc<dyn Channel>)> {
        self.channels
            .read()
            .unwrap_poison()
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect()
    }

    /// Note that `name`'s transport is configured, before its listener has registered anything.
    ///
    /// A live instance appears only once its listener is prepared — a transport served from the
    /// product's own local server waits for that server — so for the first moments of a boot a
    /// binding's channel is absent for two very different reasons: it is coming up, or its transport
    /// has been retired and will never come back. Only the first is worth waiting for, and this is
    /// what tells them apart.
    ///
    /// A declaration also starts a fresh report for a name that was waited on before: a transport
    /// retired and declared again is coming up once more, and its next outage is worth a line.
    pub fn declare(&self, name: &str) {
        self.declared
            .lock()
            .unwrap_poison()
            .insert(name.to_string());
        self.note_serving(name);
    }

    /// Withdraw a declaration: the transport is no longer configured and nothing will register it.
    pub fn undeclare(&self, name: &str) {
        self.declared.lock().unwrap_poison().remove(name);
    }

    /// Withdraw `name`'s declaration unless a channel is registered under it — the teardown's own
    /// question, because a listener that registered while an old one wound down is the live one and
    /// its transport is not retired.
    pub fn undeclare_if_unregistered(&self, name: &str) {
        let channels = self.channels.read().unwrap_poison();
        if channels.contains_key(name) {
            return;
        }
        self.declared.lock().unwrap_poison().remove(name);
    }

    /// Whether `name`'s transport is configured — it may simply not have registered yet.
    #[must_use]
    pub fn declares(&self, name: &str) -> bool {
        self.declared.lock().unwrap_poison().contains(name)
    }

    /// Note that a notice was dropped for `name` because its transport had not come up yet, and
    /// answer whether that is worth a line: only the first drop is.
    pub fn note_waiting(&self, name: &str) -> bool {
        self.waiting.lock().unwrap_poison().insert(name.to_owned())
    }

    /// Note that `name` is serving: it took a delivery, or its transport was declared anew. Its next
    /// outage is worth a line again, so a channel that went away after it came up is never silent
    /// for the rest of the process's life.
    pub fn note_serving(&self, name: &str) {
        self.waiting.lock().unwrap_poison().remove(name);
    }
}

pub static CHANNEL_REGISTRY: OnceLock<ChannelRegistry> = OnceLock::new();

/// The global channel registry. Panics if not initialized — call after bootstrap.
#[must_use]
pub fn channel_registry() -> &'static ChannelRegistry {
    CHANNEL_REGISTRY
        .get()
        .expect("CHANNEL_REGISTRY not initialized — must be set during bootstrap")
}
