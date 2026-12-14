//! The service registry: the product's long-running background set, with per-unit lifecycle state.
//!
//! `Pending` until polled, `Running` while it is, `Stopped` when it returned or the stop token cut
//! it, `Failed` when it panicked; the shutdown drain reads `snapshot()` after joining the set. Only
//! what `main.rs::spawn_cancellable` → `guarded` spawns is recorded, and a name registered twice
//! is one entry; a task spawned outside that wrapper — a pipeline phase body, a per-call task, a
//! raw `tokio::spawn` — is deliberately not a service. The module never owns, cancels or restarts
//! tasks.

use std::sync::Mutex;

use crate::util::UnwrapPoison;

/// A service's lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceState {
    /// Registered, not yet polled.
    Pending,
    /// Its future is being polled.
    Running,
    /// Its future returned.
    Stopped,
    /// Panicked; [`ServiceStatus::error`] carries the message.
    Failed,
}

#[derive(Debug, Clone)]
pub struct ServiceStatus {
    pub name: &'static str,
    pub state: ServiceState,
    /// The panic message when `Failed`.
    pub error: Option<String>,
}

/// Every registered service, in registration order. A plain `Mutex` rather than a map: the list is
/// short, its order is the spawn order, and registration happens once per task.
static SERVICES: Mutex<Vec<ServiceStatus>> = Mutex::new(Vec::new());

/// Note a service before its future is polled, so it reads as `Pending`; idempotent by name.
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

/// Note that a service's future is about to be polled.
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

/// What every registered service is doing right now.
#[must_use]
pub fn snapshot() -> Vec<ServiceStatus> {
    SERVICES.lock().unwrap_poison().clone()
}

/// Clear the registry between tests: the state is process-global, so a transition test takes
/// [`serial_test::serial`] on `services`.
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
}
