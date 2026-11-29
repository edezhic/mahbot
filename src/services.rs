//! The service registry: the product's long-running background set, in one place, each unit with a
//! lifecycle state.
//!
//! A service is a named unit with a lifecycle: `Pending` until its future is polled, `Running`
//! while it is, `Stopped` when it returned or the stop token cut it, and `Failed` when it panicked.
//! `snapshot()` is the health surface, and the shutdown drain is its one reader today: it reads the
//! registry after joining the set, so it counts what stopped and names what failed — the one trace a
//! panic the guarded wrapper caught leaves.
//!
//! What the registry records is exactly what is spawned through the one guarded wrapper,
//! `main.rs::spawn_cancellable` → `guarded`, which is the product's long-running background set.
//! A task spawned outside that wrapper is deliberately not a service and is not recorded: a
//! pipeline phase body, a per-call task and a raw `tokio::spawn` all run unregistered, and this
//! module says nothing about them.
//!
//! This module is deliberately only a record. It does not own the tasks, cancel them or restart
//! them: the joined set and the shutdown token do that, exactly as before. A name registered twice
//! is one entry, because the name is the identity.

use std::sync::Mutex;

use crate::util::UnwrapPoison;

/// A service's lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceState {
    /// Registered but its future has not been polled yet.
    Pending,
    /// Its future is being polled.
    Running,
    /// Its future returned.
    Stopped,
    /// Its future panicked; [`ServiceStatus::error`] carries the message.
    Failed,
}

/// One registered service, as [`snapshot`] reports it.
#[derive(Debug, Clone)]
pub struct ServiceStatus {
    pub name: &'static str,
    pub state: ServiceState,
    /// The panic message when the state is `Failed`.
    pub error: Option<String>,
}

/// Every registered service, in registration order. A plain `Mutex` rather than a `OnceLock` of a
/// map: the list is short, the order is the spawn order, and registration happens once per task.
static SERVICES: Mutex<Vec<ServiceStatus>> = Mutex::new(Vec::new());

/// Note a service's existence before its future is polled, so it reads as `Pending`.
/// Idempotent by name: registering twice keeps one entry.
pub fn register(name: &'static str) {
    let mut services = SERVICES.lock().unwrap_poison();
    if services.iter().any(|service| service.name == name) {
        return;
    }
    services.push(ServiceStatus {
        name,
        state: ServiceState::Pending,
        error: None,
    });
}

/// Note that a service's future is about to be polled. Called by the spawn helper.
pub fn started(name: &'static str) {
    let mut services = SERVICES.lock().unwrap_poison();
    match services.iter_mut().find(|service| service.name == name) {
        Some(service) => {
            service.state = ServiceState::Running;
            service.error = None;
        }
        None => services.push(ServiceStatus {
            name,
            state: ServiceState::Running,
            error: None,
        }),
    }
}

/// Note that a service's future ended: `error` for a panic, `None` for a clean return.
pub fn finished(name: &'static str, error: Option<String>) {
    let mut services = SERVICES.lock().unwrap_poison();
    let state = if error.is_some() {
        ServiceState::Failed
    } else {
        ServiceState::Stopped
    };
    match services.iter_mut().find(|service| service.name == name) {
        Some(service) => {
            service.state = state;
            service.error = error;
        }
        None => services.push(ServiceStatus { name, state, error }),
    }
}

/// What every registered service is doing right now, in registration order.
#[must_use]
pub fn snapshot() -> Vec<ServiceStatus> {
    SERVICES.lock().unwrap_poison().clone()
}

/// Clear the registry between tests. The state is process-global, so a test that asserts
/// transitions takes [`serial_test::serial`] on the `services` key.
#[cfg(test)]
pub(crate) fn reset() {
    SERVICES.lock().unwrap_poison().clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one entry the registry holds for `name`.
    fn status_of(name: &str) -> ServiceStatus {
        snapshot()
            .into_iter()
            .find(|status| status.name == name)
            .expect("the service is registered")
    }

    /// The whole lifecycle in one walk: a restart is a new run, and its state is not the last
    /// outcome — the error clears on the way in.
    #[test]
    #[serial_test::serial(services)]
    fn the_lifecycle_walks_from_pending_to_failed_and_a_restart_clears_the_error() {
        reset();
        register("alpha");
        let status = status_of("alpha");
        assert_eq!(
            status.state,
            ServiceState::Pending,
            "registered, not yet polled"
        );

        started("alpha");
        let status = status_of("alpha");
        assert_eq!(status.state, ServiceState::Running);

        finished("alpha", None);
        let status = status_of("alpha");
        assert_eq!(status.state, ServiceState::Stopped);
        assert!(status.error.is_none());

        started("alpha");
        let status = status_of("alpha");
        assert_eq!(status.state, ServiceState::Running);

        finished("alpha", Some("boom".to_string()));
        let status = status_of("alpha");
        assert_eq!(status.state, ServiceState::Failed);
        assert_eq!(status.error.as_deref(), Some("boom"));

        started("alpha");
        let status = status_of("alpha");
        assert_eq!(status.state, ServiceState::Running);
        assert!(status.error.is_none(), "a restart is not the old failure");

        reset();
    }

    /// The snapshot is the registration order with one entry per name, and `reset` is what empties
    /// it between tests.
    #[test]
    #[serial_test::serial(services)]
    fn the_snapshot_keeps_registration_order_and_reset_clears_it() {
        reset();
        register("beta");
        register("alpha");
        register("beta");

        let names: Vec<&str> = snapshot().iter().map(|status| status.name).collect();
        assert_eq!(names, ["beta", "alpha"], "one name is one entry");

        reset();
        assert!(snapshot().is_empty());
    }
}
