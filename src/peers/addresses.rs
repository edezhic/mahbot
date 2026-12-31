//! The local interface addresses this machine declares to the peer library, so a paired peer in
//! the same private block can dial directly when the beacon is unreachable.

use std::net::{IpAddr, SocketAddr};

/// This machine's local interface addresses with the peer socket's port: declared to the library
/// so a private LAN address of a paired peer passes its candidate filter when the beacon is
/// unreachable. Falling back to the default-route source keeps platforms without interface
/// enumeration usable.
pub(crate) fn local_declared_addresses(port: u16) -> Vec<SocketAddr> {
    let mut ips = local_interface_ips();
    if ips.is_empty()
        && let Ok(probe) = std::net::UdpSocket::bind("0.0.0.0:0")
        && probe.connect("8.8.8.8:80").is_ok()
        && let Ok(local) = probe.local_addr()
    {
        ips.push(local.ip());
    }
    declared_addresses(port, ips)
}

/// Every address of an up, non-loopback local interface.
#[cfg(unix)]
pub(crate) fn local_interface_ips() -> Vec<IpAddr> {
    let mut ips = Vec::new();
    let mut entries: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: getifaddrs fills a null-terminated linked list owned by libc until freeifaddrs; every
    // pointer is checked against null and read only while that list is live.
    if unsafe { libc::getifaddrs(&raw mut entries) } != 0 {
        return ips;
    }
    let mut current = entries;
    while !current.is_null() {
        // SAFETY: `current` walks the list getifaddrs returned.
        let entry = unsafe { &*current };
        if entry.ifa_flags & (libc::IFF_UP as u32) != 0 && !entry.ifa_addr.is_null() {
            // SAFETY: `ifa_addr` is non-null and points to a sockaddr whose family says which
            // layout it carries.
            let address = entry.ifa_addr;
            match i32::from(unsafe { (*address).sa_family }) {
                libc::AF_INET => {
                    // SAFETY: sa_family says this is sockaddr_in; the list entry may be unaligned.
                    let v4 =
                        unsafe { std::ptr::read_unaligned(address.cast::<libc::sockaddr_in>()) };
                    ips.push(IpAddr::V4(std::net::Ipv4Addr::from(
                        v4.sin_addr.s_addr.to_ne_bytes(),
                    )));
                }
                libc::AF_INET6 => {
                    // SAFETY: sa_family says this is sockaddr_in6; the list entry may be unaligned.
                    let v6 =
                        unsafe { std::ptr::read_unaligned(address.cast::<libc::sockaddr_in6>()) };
                    ips.push(IpAddr::V6(std::net::Ipv6Addr::from(v6.sin6_addr.s6_addr)));
                }
                _ => {}
            }
        }
        current = entry.ifa_next;
    }
    // SAFETY: `entries` was returned by getifaddrs above and is freed once.
    unsafe { libc::freeifaddrs(entries) };
    ips
}

#[cfg(not(unix))]
pub(crate) fn local_interface_ips() -> Vec<IpAddr> {
    Vec::new()
}

/// The candidate addresses to declare for `port`, dropping addresses a peer could not dial.
pub(crate) fn declared_addresses(port: u16, ips: Vec<IpAddr>) -> Vec<SocketAddr> {
    let mut addresses: Vec<SocketAddr> = ips
        .into_iter()
        .filter(|ip| match ip {
            IpAddr::V4(v4) => {
                !v4.is_unspecified()
                    && !v4.is_loopback()
                    && !v4.is_multicast()
                    && !v4.is_link_local()
                    && !v4.is_broadcast()
            }
            IpAddr::V6(v6) => {
                !v6.is_unspecified()
                    && !v6.is_loopback()
                    && !v6.is_multicast()
                    && !v6.is_unicast_link_local()
            }
        })
        .map(|ip| SocketAddr::new(ip, port))
        .collect();
    addresses.sort();
    addresses.dedup();
    addresses
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_addresses_use_the_socket_port_and_drop_unusable_ips() {
        let ip: IpAddr = "192.168.1.20".parse().expect("ip");
        assert_eq!(
            declared_addresses(4433, vec![ip, ip]),
            vec![SocketAddr::new(ip, 4433)]
        );
        assert!(declared_addresses(4433, Vec::new()).is_empty());
        let loopback: IpAddr = "127.0.0.1".parse().expect("ip");
        assert!(declared_addresses(4433, vec![loopback]).is_empty());
        let unspecified: IpAddr = "0.0.0.0".parse().expect("ip");
        assert!(declared_addresses(4433, vec![unspecified]).is_empty());
        let link_local: IpAddr = "169.254.1.2".parse().expect("ip");
        assert!(declared_addresses(4433, vec![link_local]).is_empty());
    }
}
