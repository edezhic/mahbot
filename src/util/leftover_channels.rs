//! Bounded retention of the output channels a leftover process still holds.
//!
//! Closing a read end would fault the leftover on its next write and kill the process the caller
//! was told about, so the channel stays open. Past [`MAX_RETAINED_CHANNELS`] the OLDEST goes and
//! the newest stays; survival past the cap is not promised. A reader is retained only once its call
//! ENDS, so the cap never aborts an in-flight reader.

use std::collections::VecDeque;
use std::sync::{LazyLock, Mutex};

use crate::util::UnwrapPoison;

pub(crate) const MAX_RETAINED_CHANNELS: usize = 16;

/// Retained reader tasks, oldest first.
static RETAINED: LazyLock<Mutex<VecDeque<tokio::task::JoinHandle<()>>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));

/// Retain a reader after its call returned; finished ones drop first, then the oldest.
pub(crate) fn retain_channel(task: tokio::task::JoinHandle<()>) {
    // A finished reader would displace — and abort — a live channel.
    if task.is_finished() {
        return;
    }
    let mut retained = RETAINED.lock().unwrap_poison();
    retained.retain(|task| !task.is_finished());
    retained.push_back(task);
    while retained.len() > MAX_RETAINED_CHANNELS {
        if let Some(oldest) = retained.pop_front() {
            oldest.abort();
        }
    }
}
