//! Test-only local beacon server: the published `mahbot-peers` far side is the client, so tests
//! drive the beacon wire frames (`internals`) from a loopback QUIC endpoint to exercise the real
//! pairing ceremony without any external service.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mahbot_peers::identity::Fingerprint;
use mahbot_peers::internals::beacon::{
    self, Found, Frame, Handle, Push, Refusal, Request, Response, wire,
};
use mahbot_peers::internals::keyfile::load_or_create;
use mahbot_peers::internals::tls::server_config_anonymous;
use mahbot_peers::peer::{BeaconConfig, FileStorage};

pub(crate) struct TestBeacon {
    pub(crate) address: SocketAddr,
    pub(crate) fingerprint: String,
    endpoint: quinn::Endpoint,
    _storage_root: tempfile::TempDir,
}

impl Drop for TestBeacon {
    fn drop(&mut self) {
        self.endpoint.close(0u32.into(), b"test beacon stopped");
    }
}

impl TestBeacon {
    pub(crate) fn config(&self) -> BeaconConfig {
        BeaconConfig::new(
            self.address,
            Fingerprint::from_hex(&self.fingerprint).expect("beacon fingerprint"),
        )
    }
}

#[derive(Clone)]
struct Registration {
    connection: quinn::Connection,
    address: SocketAddr,
    key: Vec<u8>,
}

struct PendingTunnel {
    send: quinn::SendStream,
    recv: quinn::RecvStream,
}

#[derive(Default)]
struct State {
    handles: HashMap<Handle, Registration>,
    tunnels: HashMap<(Handle, Handle), PendingTunnel>,
}

pub(crate) fn spawn() -> TestBeacon {
    let storage_root = tempfile::TempDir::new().expect("beacon storage root");
    let storage = FileStorage::open(storage_root.path()).expect("open beacon storage");
    let identity = load_or_create(&storage).expect("mint the beacon identity");
    let fingerprint = identity.fingerprint().to_string();
    let tls =
        server_config_anonymous(&identity, beacon::ALPN).expect("build the beacon server tls");
    let quic = quinn::crypto::rustls::QuicServerConfig::try_from(tls)
        .expect("convert the beacon tls to quic");
    let mut config = quinn::ServerConfig::with_crypto(Arc::new(quic));
    config.transport_config(Arc::new(
        beacon::transport_config().expect("build the beacon transport config"),
    ));
    let runtime: Arc<dyn quinn::Runtime> = Arc::new(quinn::TokioRuntime);
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").expect("bind the test beacon");
    let endpoint = quinn::Endpoint::new(
        quinn::EndpointConfig::default(),
        Some(config),
        socket,
        runtime,
    )
    .expect("open the test beacon endpoint");
    let address = endpoint.local_addr().expect("test beacon address");
    let state = Arc::new(Mutex::new(State::default()));
    let accepting = endpoint.clone();
    tokio::spawn(async move {
        while let Some(incoming) = accepting.accept().await {
            let state = state.clone();
            tokio::spawn(async move {
                let Ok(connection) = incoming.await else {
                    return;
                };
                loop {
                    let Ok((send, recv)) = connection.accept_bi().await else {
                        return;
                    };
                    let state = state.clone();
                    let connection = connection.clone();
                    tokio::spawn(async move {
                        handle_request(&state, &connection, send, recv).await;
                    });
                }
            });
        }
    });
    TestBeacon {
        address,
        fingerprint,
        endpoint,
        _storage_root: storage_root,
    }
}

async fn handle_request(
    state: &Arc<Mutex<State>>,
    connection: &quinn::Connection,
    mut send: quinn::SendStream,
    mut recv: quinn::RecvStream,
) {
    let Ok(frame) = Frame::read(&mut recv).await else {
        return;
    };
    let Ok(request) = Request::decode(&frame) else {
        respond(&mut send, &Response::Refused(Refusal::Malformed)).await;
        return;
    };
    match request {
        Request::Register { handle, key } => {
            state.lock().expect("beacon state").handles.insert(
                handle,
                Registration {
                    connection: connection.clone(),
                    address: connection.remote_address(),
                    key,
                },
            );
            respond(
                &mut send,
                &Response::Registered {
                    lifetime: Duration::from_secs(300),
                },
            )
            .await;
        }
        Request::Lookup(handle) => {
            let found = state
                .lock()
                .expect("beacon state")
                .handles
                .get(&handle)
                .map(|registration| Found {
                    address: registration.address,
                    key: registration.key.clone(),
                });
            respond(&mut send, &Response::Address(found)).await;
        }
        Request::ObservedAddress => {
            respond(&mut send, &Response::Observed(connection.remote_address())).await;
        }
        Request::Introduce { to, blob } => {
            let target = state
                .lock()
                .expect("beacon state")
                .handles
                .get(&to)
                .map(|registration| registration.connection.clone());
            let delivered = match target {
                Some(target) => match target.open_uni().await {
                    Ok(mut stream) => {
                        let bytes = Push::Introduction { blob }.encode();
                        wire::write_open(&mut stream, &bytes).await.is_ok()
                            && stream.finish().is_ok()
                    }
                    Err(_) => false,
                },
                None => false,
            };
            let response = if delivered {
                Response::Delivered
            } else {
                Response::UnknownPeer(to)
            };
            respond(&mut send, &response).await;
        }
        Request::Tunnel { from, to } => {
            let pending = state
                .lock()
                .expect("beacon state")
                .tunnels
                .remove(&(to, from));
            if let Some(mut other) = pending {
                let answer = Response::Tunneled.encode();
                let first = wire::write_open(&mut other.send, &answer).await.is_ok();
                let second = wire::write_open(&mut send, &answer).await.is_ok();
                if first && second {
                    tokio::spawn(async move {
                        let first = forward(other.recv, send);
                        let second = forward(recv, other.send);
                        let _ = tokio::join!(first, second);
                    });
                }
            } else {
                state
                    .lock()
                    .expect("beacon state")
                    .tunnels
                    .insert((from, to), PendingTunnel { send, recv });
            }
        }
    }
}

async fn respond(send: &mut quinn::SendStream, response: &Response) {
    let _ = wire::write(send, &response.encode()).await;
}

async fn forward(mut recv: quinn::RecvStream, mut send: quinn::SendStream) {
    let mut buffer = vec![0u8; 16 * 1024];
    while let Ok(Some(read)) = recv.read(&mut buffer).await {
        if send.write_all(&buffer[..read]).await.is_err() {
            break;
        }
    }
    let _ = send.finish();
}
