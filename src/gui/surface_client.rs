//! The GUI's one door onto the surface: the admin request helper and the subscription stream.

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;

use crate::surface::{
    Identity, SubscriptionRequest, SubscriptionTopic, SurfaceEvent, SurfaceEventStream, SurfaceOp,
    SurfaceRequest, SurfaceResponse, SurfaceSnapshot, SurfaceSubscription,
};

/// How long a failed subscription waits before retrying; doubles per consecutive failure.
const RETRY_BACKOFF_MIN: Duration = Duration::from_secs(1);
const RETRY_BACKOFF_MAX: Duration = Duration::from_secs(30);
/// How long a live stream must last before its end is treated as a healthy close and resets the
/// backoff, so a stream that emits one event and immediately ends still backs off.
const HEALTHY_CONNECTION: Duration = Duration::from_secs(10);

fn grow_backoff(backoff: Duration) -> Duration {
    (backoff * 2).min(RETRY_BACKOFF_MAX)
}

/// Where the subscription stream is: attempting a subscribe (after an optional backoff) or live on
/// an event stream.
enum SubscribeState {
    Attempt {
        delay: Option<Duration>,
        backoff: Duration,
    },
    Live {
        events: SurfaceEventStream,
        started: Instant,
        backoff: Duration,
    },
}

/// One admin request against the surface.
pub(crate) async fn request(op: SurfaceOp) -> Result<SurfaceResponse, String> {
    crate::surface::link()
        .request(SurfaceRequest {
            identity: Identity::admin(),
            op,
        })
        .await
}

/// Explicitly discard unsent uploads the user removed or a chat clear left behind.
pub(crate) async fn discard_media(media_ids: Vec<String>) {
    if media_ids.is_empty() {
        return;
    }
    if let Err(error) = request(SurfaceOp::MediaDiscard { media_ids }).await {
        tracing::debug!(%error, "surface: media discard failed");
    }
}

/// Subscribe to `topic` and map its snapshot and events into messages. A failed subscription
/// yields one error message, then resubscribes after a growing backoff; the new snapshot refreshes
/// the client's state.
pub(crate) fn subscribe<Snapshot, Message>(
    topic: SubscriptionTopic,
    pick: fn(SurfaceSnapshot) -> Result<Snapshot, String>,
    snapshot: impl Fn(Snapshot) -> Message + Send + Sync + 'static,
    event: impl Fn(SurfaceEvent) -> Message + Send + Sync + 'static,
    error: impl Fn(String) -> Message + Send + Sync + 'static,
) -> impl futures_util::Stream<Item = Message>
where
    Message: Send + 'static,
{
    let snapshot: Arc<dyn Fn(Snapshot) -> Message + Send + Sync> = Arc::new(snapshot);
    let event: Arc<dyn Fn(SurfaceEvent) -> Message + Send + Sync> = Arc::new(event);
    let error: Arc<dyn Fn(String) -> Message + Send + Sync> = Arc::new(error);
    let request = SubscriptionRequest {
        identity: Identity::admin(),
        topic,
    };
    futures_util::stream::unfold(
        SubscribeState::Attempt {
            delay: None,
            backoff: RETRY_BACKOFF_MIN,
        },
        move |state| {
            let request = request.clone();
            let snapshot = Arc::clone(&snapshot);
            let event = Arc::clone(&event);
            let error = Arc::clone(&error);
            async move {
                match state {
                    SubscribeState::Attempt { delay, backoff } => {
                        if let Some(delay) = delay {
                            tokio::time::sleep(delay).await;
                        }
                        let outcome = crate::surface::link()
                            .subscribe(request.clone())
                            .await
                            .and_then(|SurfaceSubscription { snapshot, events }| {
                                pick(snapshot).map(|initial| (initial, events))
                            });
                        match outcome {
                            Ok((initial, events)) => Some((
                                snapshot(initial),
                                SubscribeState::Live {
                                    events,
                                    started: Instant::now(),
                                    backoff,
                                },
                            )),
                            Err(message) => Some((
                                error(message),
                                SubscribeState::Attempt {
                                    delay: Some(backoff),
                                    backoff: grow_backoff(backoff),
                                },
                            )),
                        }
                    }
                    SubscribeState::Live {
                        mut events,
                        started,
                        backoff,
                    } => {
                        if let Some(surface_event) = events.next().await {
                            Some((
                                event(surface_event),
                                SubscribeState::Live {
                                    events,
                                    started,
                                    backoff,
                                },
                            ))
                        } else {
                            // The stream ended: surface the loss and back off so a stream that ends
                            // immediately cannot spin. A connection that stayed live for a healthy
                            // stretch resets the backoff for its next reconnect.
                            let (delay, next_backoff) = if started.elapsed() >= HEALTHY_CONNECTION {
                                (RETRY_BACKOFF_MIN, RETRY_BACKOFF_MIN)
                            } else {
                                (backoff, grow_backoff(backoff))
                            };
                            Some((
                                error("the subscription stream ended".to_string()),
                                SubscribeState::Attempt {
                                    delay: Some(delay),
                                    backoff: next_backoff,
                                },
                            ))
                        }
                    }
                }
            }
        },
    )
}
