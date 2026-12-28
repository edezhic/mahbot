//! The client side of the surface: one link with request → response and subscribe → event stream.
//!
//! [`LocalLink`] is the in-process link: it dispatches straight to the head dispatcher and bridges
//! the existing in-process change notifications into the event stream. A network link over the same
//! serializable types can replace it without changing the main page.

use std::sync::{Arc, LazyLock};

use async_trait::async_trait;

use super::event::{SubscriptionRequest, SurfaceSubscription};
use super::request::{SurfaceRequest, SurfaceResponse};

/// The one client link onto the surface.
#[async_trait]
pub trait SurfaceLink: Send + Sync {
    /// Send one request and await its typed response.
    async fn request(&self, request: SurfaceRequest) -> Result<SurfaceResponse, String>;
    /// Subscribe to a topic: the snapshot taken after the change source was tapped, plus the
    /// stream of subsequent events.
    async fn subscribe(&self, request: SubscriptionRequest) -> Result<SurfaceSubscription, String>;
    /// Open a media object's file on the client machine.
    async fn open_media(&self, media_id: String) -> Result<(), String>;
}

/// The in-process link: the head lives in this process.
pub struct LocalLink;

#[async_trait]
impl SurfaceLink for LocalLink {
    async fn request(&self, request: SurfaceRequest) -> Result<SurfaceResponse, String> {
        super::head::handle(request).await
    }

    async fn subscribe(&self, request: SubscriptionRequest) -> Result<SurfaceSubscription, String> {
        super::head::subscribe(request).await
    }

    async fn open_media(&self, media_id: String) -> Result<(), String> {
        // Locally the head's file is on this machine: reveal it in the file manager.
        let (_, path) = super::media::resolve(&media_id)
            .await
            .map_err(|e| format!("{e:#}"))?;
        if !path.exists() {
            return Err(format!("File not found: {}", path.display()));
        }
        if !path.is_file() {
            return Err(format!("Not a file: {}", path.display()));
        }
        crate::util::reveal_in_file_manager(&path)
    }
}

/// The process's link: today always the in-process head.
static LINK: LazyLock<Arc<dyn SurfaceLink>> = LazyLock::new(|| Arc::new(LocalLink));

/// The process's link.
#[must_use]
pub fn link() -> Arc<dyn SurfaceLink> {
    Arc::clone(&LINK)
}
