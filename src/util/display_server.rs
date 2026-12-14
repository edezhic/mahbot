//! Linux display server, probed: X advertising `XWAYLAND` is Wayland, otherwise X;
//! `WAYLAND_DISPLAY` decides only with no X.

use std::sync::OnceLock;

use crate::util::with_block_in_place;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisplayServer {
    X11,
    Wayland,
}

static DISPLAY_SERVER: OnceLock<DisplayServer> = OnceLock::new();

/// Cached for the process; a probe that failed is retried by the next caller.
pub(crate) fn display_server() -> Option<DisplayServer> {
    if let Some(known) = DISPLAY_SERVER.get() {
        return Some(*known);
    }
    let probed = with_block_in_place(probe)?;
    let _ = DISPLAY_SERVER.set(probed);
    Some(probed)
}

/// The branch every still and input-idle reading takes.
pub(crate) fn wayland() -> bool {
    display_server() == Some(DisplayServer::Wayland)
}

fn probe() -> Option<DisplayServer> {
    if std::env::var_os("DISPLAY").is_some()
        && let Ok((conn, _screen)) = x11rb::connect(None)
    {
        let xwayland = x11rb::protocol::xproto::query_extension(&conn, b"XWAYLAND")
            .ok()
            .and_then(|cookie| cookie.reply().ok())
            .is_some_and(|reply| reply.present);
        return Some(if xwayland {
            DisplayServer::Wayland
        } else {
            DisplayServer::X11
        });
    }
    std::env::var_os("WAYLAND_DISPLAY").map(|_| DisplayServer::Wayland)
}
