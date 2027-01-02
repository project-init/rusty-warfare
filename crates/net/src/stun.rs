//! Pure-Rust RFC 5389 STUN Binding client (`XOR-MAPPED-ADDRESS` + `MAPPED-ADDRESS` fallback).
//!
//! Enables zero-server NAT reflexive address discovery directly on the UDP socket handed to
//! `quinn::Endpoint` so the NAT port mapping discovered via STUN is reused by QUIC traffic.
//! Strictly safe Rust (`#![forbid(unsafe_code)]`) with fast bounded timeouts (`<= 1200 ms`)
//! and graceful offline degradation.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::io::ErrorKind;
use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, ToSocketAddrs,
    UdpSocket as StdUdpSocket,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::error::{NetError, shared_ring_crypto_provider};

/// RFC 5389 fixed magic cookie (`0x2112A442`) embedded in bytes `4..8` of every STUN header.
pub const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;

/// Fixed RFC 5389 STUN header size in bytes (`20` bytes).
pub const STUN_HEADER_LEN: usize = 20;

/// RFC 5389 STUN message type for a Binding Request (`0x0001`).
pub const STUN_BINDING_REQUEST: u16 = 0x0001;

/// RFC 5389 STUN message type for a Binding Success Response (`0x0101`).
pub const STUN_BINDING_RESPONSE_SUCCESS: u16 = 0x0101;

/// RFC 5389 attribute type for legacy `MAPPED-ADDRESS` (`0x0001`).
pub const STUN_ATTR_MAPPED_ADDRESS: u16 = 0x0001;

/// RFC 5389 attribute type for `XOR-MAPPED-ADDRESS` (`0x0020`).
pub const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;

/// Default public STUN servers probed for reflexive NAT address discovery.
pub const DEFAULT_STUN_SERVERS: [&str; 3] = [
    "stun.l.google.com:19302",
    "stun1.l.google.com:19302",
    "stun.cloudflare.com:3478",
];

/// Recommended fast STUN discovery timeout (`1000 ms`) balancing WAN RTT with snappy lobby setup.
pub const DEFAULT_STUN_TIMEOUT: Duration = Duration::from_millis(1_000);

/// Hard upper bound (`1200 ms`) enforced by [`crate::transport::QuicP2pEndpoint::bind_with_stun`]
/// so offline environments degrade rapidly without stalling UI or lobby startup.
pub const MAX_STUN_TIMEOUT: Duration = Duration::from_millis(1_200);

const STUN_FAMILY_IPV4: u8 = 0x01;
const STUN_FAMILY_IPV6: u8 = 0x02;
const MAX_STUN_PACKET_BYTES: usize = 1_500;
/// Maximum concurrent DNS hostname resolutions per STUN discovery call (prevents unbounded
/// thread/task spawning if a caller passes a long untrusted server list).
const MAX_STUN_DNS_SERVERS: usize = 8;
/// Maximum direct IP-literal STUN targets probed per discovery call (consistent with
/// `MAX_STUN_DNS_SERVERS * 2`, bounding UDP probe fan-out on oversized server lists).
pub const MAX_STUN_IP_TARGETS: usize = 16;
/// Hard ceiling on total distinct pending STUN targets tracked per discovery call (direct IP
/// literals plus dual-stack DNS-resolved addresses).
const MAX_STUN_TOTAL_TARGETS: usize = MAX_STUN_IP_TARGETS + MAX_STUN_DNS_SERVERS * 2;
/// Process-wide cap on active sync STUN DNS resolver OS threads so repeated offline timeouts
/// cannot accumulate leaked blocking `getaddrinfo` threads.
const MAX_GLOBAL_SYNC_STUN_DNS_THREADS: usize = 8;
/// Upper bound applied to caller-provided STUN `timeout` values before `Instant::checked_add`.
const MAX_STUN_DEADLINE: Duration = Duration::from_secs(300);
/// Maximum malformed/unmatched UDP datagrams discarded per STUN discovery call.
const MAX_DISCARDED_STUN_PACKETS: usize = 256;
/// Short backoff applied after immediate non-timeout UDP `recv_from` errors (e.g. `ECONNREFUSED`)
/// or sustained malformed-packet floods so STUN discovery never busy-spins at 100% CPU.
const STUN_ERROR_BACKOFF: Duration = Duration::from_millis(4);

static TX_ID_COUNTER: AtomicU64 = AtomicU64::new(1);
static ACTIVE_SYNC_STUN_DNS_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Generates a fresh 96-bit RFC 5389 STUN transaction ID using OS hash-state entropy + BLAKE3.
#[must_use]
pub fn generate_transaction_id() -> [u8; 12] {
    let seq = TX_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let now_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let pid = std::process::id();
    let entropy_a = RandomState::new().hash_one(seq);
    let entropy_b = RandomState::new().hash_one(now_nanos);

    let mut os_entropy = [0_u8; 16];
    let _ = shared_ring_crypto_provider()
        .secure_random
        .fill(&mut os_entropy);
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-stun-txid-v2");
    hasher.update(&os_entropy);
    hasher.update(&seq.to_le_bytes());
    hasher.update(&now_nanos.to_le_bytes());
    hasher.update(&pid.to_le_bytes());
    hasher.update(&entropy_a.to_le_bytes());
    hasher.update(&entropy_b.to_le_bytes());
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let mut out = [0_u8; 12];
    out.copy_from_slice(&bytes[..12]);
    out
}

/// Encodes a 20-byte RFC 5389 STUN Binding Request with magic cookie `0x2112A442` and
/// the supplied 96-bit `transaction_id`.
#[must_use]
pub fn encode_binding_request(transaction_id: [u8; 12]) -> [u8; STUN_HEADER_LEN] {
    let mut pkt = [0_u8; STUN_HEADER_LEN];
    pkt[0..2].copy_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    pkt[2..4].copy_from_slice(&0_u16.to_be_bytes());
    pkt[4..8].copy_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt[8..20].copy_from_slice(&transaction_id);
    pkt
}

/// Encodes an RFC 5389 STUN Binding Success Response carrying an `XOR-MAPPED-ADDRESS` attribute
/// for `mapped` (supports both IPv4 and IPv6).
#[must_use]
pub fn encode_xor_mapped_response(transaction_id: [u8; 12], mapped: SocketAddr) -> Vec<u8> {
    let cookie_bytes = STUN_MAGIC_COOKIE.to_be_bytes();
    let cookie_hi = u16::from_be_bytes([cookie_bytes[0], cookie_bytes[1]]);
    let x_port = mapped.port() ^ cookie_hi;

    let mut attr_val = Vec::with_capacity(20);
    match mapped {
        SocketAddr::V4(v4) => {
            attr_val.push(0x00);
            attr_val.push(STUN_FAMILY_IPV4);
            attr_val.extend_from_slice(&x_port.to_be_bytes());
            let ip = v4.ip().octets();
            for i in 0..4 {
                attr_val.push(ip[i] ^ cookie_bytes[i]);
            }
        }
        SocketAddr::V6(v6) => {
            attr_val.push(0x00);
            attr_val.push(STUN_FAMILY_IPV6);
            attr_val.extend_from_slice(&x_port.to_be_bytes());
            let ip = v6.ip().octets();
            for i in 0..4 {
                attr_val.push(ip[i] ^ cookie_bytes[i]);
            }
            for i in 0..12 {
                attr_val.push(ip[4 + i] ^ transaction_id[i]);
            }
        }
    }

    encode_binding_response_with_attr(transaction_id, STUN_ATTR_XOR_MAPPED_ADDRESS, &attr_val)
}

/// Encodes an RFC 5389 STUN Binding Success Response carrying a fallback `MAPPED-ADDRESS`
/// attribute for `mapped` (supports both IPv4 and IPv6).
#[must_use]
pub fn encode_mapped_response(transaction_id: [u8; 12], mapped: SocketAddr) -> Vec<u8> {
    let mut attr_val = Vec::with_capacity(20);
    match mapped {
        SocketAddr::V4(v4) => {
            attr_val.push(0x00);
            attr_val.push(STUN_FAMILY_IPV4);
            attr_val.extend_from_slice(&v4.port().to_be_bytes());
            attr_val.extend_from_slice(&v4.ip().octets());
        }
        SocketAddr::V6(v6) => {
            attr_val.push(0x00);
            attr_val.push(STUN_FAMILY_IPV6);
            attr_val.extend_from_slice(&v6.port().to_be_bytes());
            attr_val.extend_from_slice(&v6.ip().octets());
        }
    }

    encode_binding_response_with_attr(transaction_id, STUN_ATTR_MAPPED_ADDRESS, &attr_val)
}

fn encode_binding_response_with_attr(
    transaction_id: [u8; 12],
    attr_type: u16,
    attr_val: &[u8],
) -> Vec<u8> {
    let pad = (4 - (attr_val.len() % 4)) % 4;
    let body_len = 4_usize.saturating_add(attr_val.len()).saturating_add(pad);
    let body_len_u16 = u16::try_from(body_len).unwrap_or(u16::MAX);
    let attr_len_u16 = u16::try_from(attr_val.len()).unwrap_or(u16::MAX);

    let mut out = Vec::with_capacity(STUN_HEADER_LEN + body_len);
    out.extend_from_slice(&STUN_BINDING_RESPONSE_SUCCESS.to_be_bytes());
    out.extend_from_slice(&body_len_u16.to_be_bytes());
    out.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    out.extend_from_slice(&transaction_id);
    out.extend_from_slice(&attr_type.to_be_bytes());
    out.extend_from_slice(&attr_len_u16.to_be_bytes());
    out.extend_from_slice(attr_val);
    out.resize(STUN_HEADER_LEN + body_len, 0);
    out
}

fn validate_stun_response_header(
    packet: &[u8],
    expected_tx_id: [u8; 12],
) -> Result<usize, NetError> {
    if packet.len() < STUN_HEADER_LEN {
        return Err(NetError::InvalidFrame(format!(
            "STUN packet too short: {} bytes (minimum {STUN_HEADER_LEN})",
            packet.len()
        )));
    }
    let msg_type = u16::from_be_bytes([packet[0], packet[1]]);
    if msg_type != STUN_BINDING_RESPONSE_SUCCESS {
        return Err(NetError::InvalidFrame(format!(
            "unexpected STUN message type 0x{msg_type:04x} (expected 0x{STUN_BINDING_RESPONSE_SUCCESS:04x})"
        )));
    }
    let msg_len = usize::from(u16::from_be_bytes([packet[2], packet[3]]));
    if !msg_len.is_multiple_of(4) {
        return Err(NetError::InvalidFrame(format!(
            "STUN message length {msg_len} is not 4-byte aligned"
        )));
    }
    let total_end = STUN_HEADER_LEN
        .checked_add(msg_len)
        .ok_or_else(|| NetError::InvalidFrame(String::from("STUN length overflow")))?;
    if total_end > packet.len() {
        return Err(NetError::InvalidFrame(format!(
            "STUN body exceeds packet bounds ({total_end} > {})",
            packet.len()
        )));
    }
    if total_end != packet.len() {
        return Err(NetError::InvalidFrame(format!(
            "STUN packet has {} unexpected trailing byte(s)",
            packet.len() - total_end
        )));
    }
    let cookie = u32::from_be_bytes([packet[4], packet[5], packet[6], packet[7]]);
    if cookie != STUN_MAGIC_COOKIE {
        return Err(NetError::InvalidFrame(format!(
            "invalid STUN magic cookie 0x{cookie:08x} (expected 0x{STUN_MAGIC_COOKIE:08x})"
        )));
    }
    if packet[8..20] != expected_tx_id {
        return Err(NetError::InvalidFrame(String::from(
            "STUN transaction ID mismatch",
        )));
    }
    Ok(total_end)
}

/// Parses and validates an RFC 5389 STUN Binding Success Response, verifying the magic cookie
/// (`0x2112A442`) and 96-bit `expected_tx_id`, and extracting `XOR-MAPPED-ADDRESS` (or fallback
/// `MAPPED-ADDRESS`).
///
/// # Errors
/// Returns [`NetError::InvalidFrame`] if the packet is truncated, has trailing bytes, carries
/// the wrong message type, magic cookie, or transaction ID, has malformed TLV padding, or lacks
/// a mapped address attribute.
pub fn parse_binding_response(
    packet: &[u8],
    expected_tx_id: [u8; 12],
) -> Result<SocketAddr, NetError> {
    let total_end = validate_stun_response_header(packet, expected_tx_id)?;

    let mut xor_mapped: Option<SocketAddr> = None;
    let mut mapped: Option<SocketAddr> = None;
    let mut mapped_err: Option<NetError> = None;
    let mut cursor = STUN_HEADER_LEN;

    while cursor < total_end {
        let Some(header_end) = cursor.checked_add(4) else {
            return Err(NetError::InvalidFrame(String::from(
                "STUN attribute cursor overflow",
            )));
        };
        if header_end > total_end {
            return Err(NetError::InvalidFrame(String::from(
                "truncated STUN attribute header",
            )));
        }

        let attr_type = u16::from_be_bytes([packet[cursor], packet[cursor + 1]]);
        let attr_len = usize::from(u16::from_be_bytes([packet[cursor + 2], packet[cursor + 3]]));

        let Some(val_end) = header_end.checked_add(attr_len) else {
            return Err(NetError::InvalidFrame(String::from(
                "STUN attribute length overflow",
            )));
        };
        let padded_len = (attr_len.checked_add(3).ok_or_else(|| {
            NetError::InvalidFrame(String::from("STUN attribute padding overflow"))
        })?) & !3;
        let Some(next_cursor) = header_end.checked_add(padded_len) else {
            return Err(NetError::InvalidFrame(String::from(
                "STUN padded cursor overflow",
            )));
        };
        if val_end > total_end || next_cursor > total_end {
            return Err(NetError::InvalidFrame(format!(
                "STUN attribute 0x{attr_type:04x} overflows message body"
            )));
        }

        let value = &packet[header_end..val_end];
        match attr_type {
            STUN_ATTR_XOR_MAPPED_ADDRESS => {
                xor_mapped = Some(decode_xor_mapped_addr(value, expected_tx_id)?);
            }
            STUN_ATTR_MAPPED_ADDRESS => match decode_mapped_addr(value) {
                Ok(addr) => mapped = Some(addr),
                Err(err) => mapped_err = Some(err),
            },
            _ => {}
        }

        cursor = next_cursor;
    }

    if let Some(addr) = xor_mapped.or(mapped) {
        return Ok(addr);
    }
    if let Some(err) = mapped_err {
        return Err(err);
    }
    Err(NetError::InvalidFrame(String::from(
        "STUN Binding Response missing XOR-MAPPED-ADDRESS and MAPPED-ADDRESS",
    )))
}

fn validate_reflexive_addr(addr: SocketAddr) -> Result<SocketAddr, NetError> {
    let invalid_ip = match addr.ip() {
        IpAddr::V4(v4) => v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast(),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                v4.is_unspecified() || v4.is_multicast() || v4.is_broadcast()
            } else {
                v6.is_unspecified() || v6.is_multicast()
            }
        }
    };
    if addr.port() == 0 || invalid_ip {
        return Err(NetError::InvalidFrame(format!(
            "STUN returned invalid reflexive address {addr}"
        )));
    }
    Ok(addr)
}

fn decode_xor_mapped_addr(value: &[u8], transaction_id: [u8; 12]) -> Result<SocketAddr, NetError> {
    if value.len() < 8 {
        return Err(NetError::InvalidFrame(format!(
            "STUN XOR-MAPPED-ADDRESS too short ({} bytes)",
            value.len()
        )));
    }
    let family = value[1];
    let cookie_bytes = STUN_MAGIC_COOKIE.to_be_bytes();
    let cookie_hi = u16::from_be_bytes([cookie_bytes[0], cookie_bytes[1]]);
    let port = u16::from_be_bytes([value[2], value[3]]) ^ cookie_hi;

    match family {
        STUN_FAMILY_IPV4 => {
            if value.len() != 8 {
                return Err(NetError::InvalidFrame(format!(
                    "STUN IPv4 XOR-MAPPED-ADDRESS expected 8 bytes, got {}",
                    value.len()
                )));
            }
            let ip = Ipv4Addr::new(
                value[4] ^ cookie_bytes[0],
                value[5] ^ cookie_bytes[1],
                value[6] ^ cookie_bytes[2],
                value[7] ^ cookie_bytes[3],
            );
            validate_reflexive_addr(SocketAddr::V4(SocketAddrV4::new(ip, port)))
        }
        STUN_FAMILY_IPV6 => {
            if value.len() != 20 {
                return Err(NetError::InvalidFrame(format!(
                    "STUN IPv6 XOR-MAPPED-ADDRESS expected 20 bytes, got {}",
                    value.len()
                )));
            }
            let mut octets = [0_u8; 16];
            for i in 0..4 {
                octets[i] = value[4 + i] ^ cookie_bytes[i];
            }
            for i in 0..12 {
                octets[4 + i] = value[8 + i] ^ transaction_id[i];
            }
            validate_reflexive_addr(SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::from(octets),
                port,
                0,
                0,
            )))
        }
        other => Err(NetError::InvalidFrame(format!(
            "unsupported STUN address family 0x{other:02x}"
        ))),
    }
}

fn decode_mapped_addr(value: &[u8]) -> Result<SocketAddr, NetError> {
    if value.len() < 8 {
        return Err(NetError::InvalidFrame(format!(
            "STUN MAPPED-ADDRESS too short ({} bytes)",
            value.len()
        )));
    }
    let family = value[1];
    let port = u16::from_be_bytes([value[2], value[3]]);

    match family {
        STUN_FAMILY_IPV4 => {
            if value.len() != 8 {
                return Err(NetError::InvalidFrame(format!(
                    "STUN IPv4 MAPPED-ADDRESS expected 8 bytes, got {}",
                    value.len()
                )));
            }
            let ip = Ipv4Addr::new(value[4], value[5], value[6], value[7]);
            validate_reflexive_addr(SocketAddr::V4(SocketAddrV4::new(ip, port)))
        }
        STUN_FAMILY_IPV6 => {
            if value.len() != 20 {
                return Err(NetError::InvalidFrame(format!(
                    "STUN IPv6 MAPPED-ADDRESS expected 20 bytes, got {}",
                    value.len()
                )));
            }
            let mut octets = [0_u8; 16];
            octets.copy_from_slice(&value[4..20]);
            validate_reflexive_addr(SocketAddr::V6(SocketAddrV6::new(
                Ipv6Addr::from(octets),
                port,
                0,
                0,
            )))
        }
        other => Err(NetError::InvalidFrame(format!(
            "unsupported STUN MAPPED-ADDRESS family 0x{other:02x}"
        ))),
    }
}

struct ReadTimeoutGuard<'a> {
    socket: &'a StdUdpSocket,
    prev_timeout: Option<Duration>,
}

impl Drop for ReadTimeoutGuard<'_> {
    fn drop(&mut self) {
        let _ = self.socket.set_read_timeout(self.prev_timeout);
    }
}

struct CancelFlagGuard(Arc<AtomicBool>);

impl Drop for CancelFlagGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Probes `servers` using an already-bound [`StdUdpSocket`] to discover this socket's public
/// NAT-reflexive [`SocketAddr`] before passing the exact same socket to `quinn::Endpoint`.
///
/// Preserves the socket's previous read timeout on exit, verifies the 96-bit RFC 5389
/// transaction ID and magic cookie on every reply, ignores non-matching/stale UDP datagrams,
/// and enforces `timeout` strictly even when DNS resolution is offline.
///
/// # Errors
/// Returns [`NetError::Timeout`] if no STUN server responds within `timeout`, or [`NetError::Io`]
/// if inspecting the local socket fails.
pub fn discover_public_addr_on_socket(
    socket: &StdUdpSocket,
    servers: &[&str],
    timeout: Duration,
) -> Result<SocketAddr, NetError> {
    discover_public_addr_on_socket_with_resolver(socket, servers, timeout, |host| {
        host.to_socket_addrs().map(Iterator::collect)
    })
}

struct SyncDnsThreadSlotGuard;

impl SyncDnsThreadSlotGuard {
    fn try_acquire() -> Option<Self> {
        let mut cur = ACTIVE_SYNC_STUN_DNS_THREADS.load(Ordering::Relaxed);
        loop {
            if cur >= MAX_GLOBAL_SYNC_STUN_DNS_THREADS {
                return None;
            }
            match ACTIVE_SYNC_STUN_DNS_THREADS.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Self),
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Drop for SyncDnsThreadSlotGuard {
    fn drop(&mut self) {
        ACTIVE_SYNC_STUN_DNS_THREADS.fetch_sub(1, Ordering::AcqRel);
    }
}

fn discover_public_addr_on_socket_with_resolver<F>(
    socket: &StdUdpSocket,
    servers: &[&str],
    timeout: Duration,
    resolver: F,
) -> Result<SocketAddr, NetError>
where
    F: Fn(&str) -> std::io::Result<Vec<SocketAddr>> + Send + Sync + 'static,
{
    if servers.is_empty() || timeout.is_zero() {
        return Err(NetError::Timeout(String::from(
            "STUN discovery skipped (no servers or zero timeout)",
        )));
    }

    let local_is_v6 = socket.local_addr()?.is_ipv6();
    let local_dual_stack =
        local_is_v6 && socket2::SockRef::from(socket).only_v6().ok() == Some(false);
    let prev_timeout = socket.read_timeout().ok().flatten();
    let _guard = ReadTimeoutGuard {
        socket,
        prev_timeout,
    };

    let start = Instant::now();
    let clamped_timeout = timeout.min(MAX_STUN_DEADLINE);
    let deadline = start.checked_add(clamped_timeout).unwrap_or(start);
    let retry_at = start.checked_add(clamped_timeout / 2).unwrap_or(deadline);
    let mut retried = false;

    let mut pending: Vec<([u8; 12], SocketAddr)> = Vec::new();
    let (direct_targets, dns_rx, _dns_cancel) = split_and_resolve_sync_targets_with_resolver(
        servers,
        local_is_v6,
        local_dual_stack,
        resolver,
    );
    for target in direct_targets {
        send_stun_probe_sync(socket, target, &mut pending);
    }

    let mut dns_done = dns_rx.is_none();
    let mut buf = [0_u8; MAX_STUN_PACKET_BYTES];
    let mut discarded_packets = 0_usize;

    loop {
        if !dns_done && let Some(rx) = &dns_rx {
            drain_dns_targets(rx, socket, &mut pending, &mut dns_done);
        }

        let now = Instant::now();
        let Some(remaining) = deadline.checked_duration_since(now) else {
            break;
        };
        if remaining.is_zero() {
            break;
        }

        if pending.is_empty() {
            if dns_done {
                return Err(NetError::Timeout(String::from(
                    "STUN discovery failed: no reachable server addresses resolved",
                )));
            }
            if let Some(rx) = &dns_rx {
                match rx.recv_timeout(remaining.min(Duration::from_millis(50))) {
                    Ok(addrs) => {
                        for addr in addrs {
                            send_stun_probe_sync(socket, addr, &mut pending);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => dns_done = true,
                }
            }
            continue;
        }

        if !retried && now >= retry_at {
            retried = true;
            for &(tx_id, target) in &pending {
                let req = encode_binding_request(tx_id);
                if let Err(err) = socket.send_to(&req, target) {
                    tracing::debug!(%target, %err, "STUN retry probe send failed");
                }
            }
        }

        match poll_stun_socket_once(socket, &pending, remaining, &mut buf) {
            PollStunResult::Matched(reflexive) => return Ok(reflexive),
            PollStunResult::Discarded => {
                discarded_packets = discarded_packets.saturating_add(1);
                if discarded_packets >= MAX_DISCARDED_STUN_PACKETS {
                    return Err(NetError::Timeout(String::from(
                        "STUN discovery exceeded malformed datagram discard cap",
                    )));
                }
                if discarded_packets >= 8 {
                    std::thread::sleep(remaining.min(STUN_ERROR_BACKOFF));
                }
            }
            PollStunResult::NoPacket => {}
        }
    }

    Err(NetError::Timeout(format!(
        "STUN discovery timed out after {} ms across {} server(s)",
        clamped_timeout.as_millis(),
        servers.len()
    )))
}

fn is_forbidden_stun_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    o[0] == 0 || o[0] >= 240 || v4.is_broadcast() || v4.is_multicast() || v4.is_link_local()
}

fn is_forbidden_stun_target(addr: SocketAddr) -> bool {
    if addr.port() == 0 {
        return true;
    }
    match addr.ip() {
        IpAddr::V4(v4) => is_forbidden_stun_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                is_forbidden_stun_ipv4(v4)
            } else {
                let s = v6.segments();
                v6.is_unspecified() || v6.is_multicast() || (s[0] & 0xFFC0) == 0xFE80
            }
        }
    }
}

fn normalize_stun_target(
    addr: SocketAddr,
    local_is_v6: bool,
    local_dual_stack: bool,
) -> Option<SocketAddr> {
    if is_forbidden_stun_target(addr) {
        return None;
    }
    match addr {
        SocketAddr::V4(v4) => {
            if !local_is_v6 {
                Some(addr)
            } else if local_dual_stack {
                Some(SocketAddr::V6(SocketAddrV6::new(
                    v4.ip().to_ipv6_mapped(),
                    v4.port(),
                    0,
                    0,
                )))
            } else {
                None
            }
        }
        SocketAddr::V6(v6) => {
            if local_is_v6 {
                if v6.ip().to_ipv4_mapped().is_some() && !local_dual_stack {
                    None
                } else {
                    Some(addr)
                }
            } else {
                None
            }
        }
    }
}

fn is_ipv4_family_target(target: SocketAddr) -> bool {
    match target {
        SocketAddr::V4(_) => true,
        SocketAddr::V6(v6) => v6.ip().to_ipv4_mapped().is_some(),
    }
}

/// Selects normalized STUN probe targets from a hostname's resolved DNS addresses.
///
/// On a dual-stack socket (`local_is_v6 && local_dual_stack`), emits up to **one** IPv4-mapped
/// target (`::ffff:x.x.x.x`) **and** up to **one** native IPv6 target per hostname (without
/// duplicates) so IPv4-only networks still probe the IPv4 `A` record even when DNS returns
/// `[AAAA, A]` per RFC 6724 (and vice versa on IPv6-only networks).
///
/// On single-stack IPv4 or IPv6-only sockets, preserves single-target selection for the matching
/// address family.
fn select_resolved_stun_targets<I>(
    addrs: I,
    local_is_v6: bool,
    local_dual_stack: bool,
) -> Vec<SocketAddr>
where
    I: IntoIterator<Item = SocketAddr>,
{
    if !(local_is_v6 && local_dual_stack) {
        return addrs
            .into_iter()
            .find_map(|addr| normalize_stun_target(addr, local_is_v6, false))
            .into_iter()
            .collect();
    }

    let mut targets = Vec::with_capacity(2);
    let mut picked_v4 = false;
    let mut picked_v6 = false;
    for addr in addrs {
        let Some(target) = normalize_stun_target(addr, true, true) else {
            continue;
        };
        if is_ipv4_family_target(target) {
            if !picked_v4 {
                picked_v4 = true;
                targets.push(target);
            }
        } else if !picked_v6 {
            picked_v6 = true;
            targets.push(target);
        }
        if picked_v4 && picked_v6 {
            break;
        }
    }
    targets
}

fn split_and_resolve_sync_targets_with_resolver<F>(
    servers: &[&str],
    local_is_v6: bool,
    local_dual_stack: bool,
    resolver: F,
) -> (
    Vec<SocketAddr>,
    Option<mpsc::Receiver<Vec<SocketAddr>>>,
    Option<CancelFlagGuard>,
)
where
    F: Fn(&str) -> std::io::Result<Vec<SocketAddr>> + Send + Sync + 'static,
{
    let mut direct_targets = Vec::new();
    let mut hostnames: Vec<String> = Vec::new();
    for &server in servers {
        if let Ok(addr) = server.parse::<SocketAddr>() {
            if direct_targets.len() < MAX_STUN_IP_TARGETS
                && let Some(target) = normalize_stun_target(addr, local_is_v6, local_dual_stack)
                && !direct_targets.contains(&target)
            {
                direct_targets.push(target);
            }
        } else if hostnames.len() < MAX_STUN_DNS_SERVERS
            && !hostnames.iter().any(|existing| existing == server)
        {
            hostnames.push(server.to_owned());
        }
    }

    if hostnames.is_empty() {
        return (direct_targets, None, None);
    }

    let (tx, rx) = mpsc::channel::<Vec<SocketAddr>>();
    let cancelled = Arc::new(AtomicBool::new(false));
    let resolver = Arc::new(resolver);
    let mut spawned = 0_usize;
    for (idx, host) in hostnames.into_iter().enumerate() {
        let Some(thread_slot) = SyncDnsThreadSlotGuard::try_acquire() else {
            tracing::debug!("sync STUN DNS thread cap reached; skipping additional resolver");
            break;
        };
        let tx_clone = tx.clone();
        let cancel_clone = Arc::clone(&cancelled);
        let resolver_clone = Arc::clone(&resolver);
        if std::thread::Builder::new()
            .name(format!("rw-stun-dns-{idx}"))
            .spawn(move || {
                let _thread_slot = thread_slot;
                if cancel_clone.load(Ordering::Relaxed) {
                    return;
                }
                if let Ok(addrs) = resolver_clone(host.as_str()) {
                    if cancel_clone.load(Ordering::Relaxed) {
                        return;
                    }
                    let targets =
                        select_resolved_stun_targets(addrs, local_is_v6, local_dual_stack);
                    if !targets.is_empty() && !cancel_clone.load(Ordering::Relaxed) {
                        let _ = tx_clone.send(targets);
                    }
                }
            })
            .is_ok()
        {
            spawned = spawned.saturating_add(1);
        }
    }
    drop(tx);
    if spawned == 0 {
        return (direct_targets, None, None);
    }
    (direct_targets, Some(rx), Some(CancelFlagGuard(cancelled)))
}

fn drain_dns_targets(
    rx: &mpsc::Receiver<Vec<SocketAddr>>,
    socket: &StdUdpSocket,
    pending: &mut Vec<([u8; 12], SocketAddr)>,
    dns_done: &mut bool,
) {
    loop {
        match rx.try_recv() {
            Ok(addrs) => {
                for addr in addrs {
                    send_stun_probe_sync(socket, addr, pending);
                }
            }
            Err(mpsc::TryRecvError::Empty) => break,
            Err(mpsc::TryRecvError::Disconnected) => {
                *dns_done = true;
                break;
            }
        }
    }
}

enum PollStunResult {
    Matched(SocketAddr),
    Discarded,
    NoPacket,
}

fn poll_stun_socket_once(
    socket: &StdUdpSocket,
    pending: &[([u8; 12], SocketAddr)],
    remaining: Duration,
    buf: &mut [u8; MAX_STUN_PACKET_BYTES],
) -> PollStunResult {
    let slice = remaining.min(Duration::from_millis(80));
    let _ = socket.set_read_timeout(Some(slice));
    let recv_start = Instant::now();
    match socket.recv_from(buf) {
        Ok((len, src)) => match_pending_response(&buf[..len], src, pending)
            .map_or(PollStunResult::Discarded, PollStunResult::Matched),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
            ) =>
        {
            if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted)
                && recv_start.elapsed() < Duration::from_millis(2)
            {
                std::thread::sleep(remaining.min(STUN_ERROR_BACKOFF));
            }
            PollStunResult::NoPacket
        }
        Err(err) => {
            tracing::debug!(%err, "transient sync STUN UDP recv_from error");
            std::thread::sleep(remaining.min(STUN_ERROR_BACKOFF));
            PollStunResult::NoPacket
        }
    }
}

fn send_stun_probe_sync(
    socket: &StdUdpSocket,
    target: SocketAddr,
    pending: &mut Vec<([u8; 12], SocketAddr)>,
) {
    if pending.len() >= MAX_STUN_TOTAL_TARGETS
        || pending.iter().any(|(_, existing)| *existing == target)
    {
        return;
    }
    let tx_id = generate_transaction_id();
    let req = encode_binding_request(tx_id);
    match socket.send_to(&req, target) {
        Ok(_) => pending.push((tx_id, target)),
        Err(err) => {
            tracing::debug!(%target, %err, "skipping unreachable STUN probe target");
        }
    }
}

/// Async RFC 5389 STUN discovery on an ephemeral UDP socket (`0.0.0.0:0`).
///
/// Resolves `servers` concurrently, sends STUN Binding Requests with verified 96-bit transaction
/// IDs, and returns the first valid reflexive [`SocketAddr`] within `timeout`.
///
/// # Errors
/// Returns [`NetError::Timeout`] if no STUN server responds within `timeout`, or [`NetError::Io`]
/// if binding the ephemeral socket fails.
pub async fn discover_public_addr(
    servers: &[&str],
    timeout: Duration,
) -> Result<SocketAddr, NetError> {
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0);
    let socket = tokio::net::UdpSocket::bind(bind_addr).await?;
    discover_public_addr_on_tokio_socket(&socket, servers, timeout).await
}

/// Async RFC 5389 STUN discovery directly on a bound [`tokio::net::UdpSocket`] (used internally
/// by [`crate::transport::QuicP2pEndpoint::bind_with_stun`] before transferring the same OS socket
/// to `quinn::Endpoint`).
///
/// Immediately probes IP literals and streams per-hostname DNS results concurrently so one slow
/// or blackholed DNS server never head-of-line stalls fast servers.
pub(crate) async fn discover_public_addr_on_tokio_socket(
    socket: &tokio::net::UdpSocket,
    servers: &[&str],
    timeout: Duration,
) -> Result<SocketAddr, NetError> {
    discover_public_addr_on_tokio_socket_with_resolver(
        socket,
        servers,
        timeout,
        |host| async move {
            tokio::net::lookup_host(host.as_str())
                .await
                .map(Iterator::collect)
        },
    )
    .await
}

#[expect(
    clippy::too_many_lines,
    reason = "races immediate IP-literal STUN probes with streaming async DNS resolution and retries"
)]
async fn discover_public_addr_on_tokio_socket_with_resolver<F, Fut>(
    socket: &tokio::net::UdpSocket,
    servers: &[&str],
    timeout: Duration,
    resolver: F,
) -> Result<SocketAddr, NetError>
where
    F: Fn(String) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = std::io::Result<Vec<SocketAddr>>> + Send + 'static,
{
    if servers.is_empty() || timeout.is_zero() {
        return Err(NetError::Timeout(String::from(
            "STUN discovery skipped (no servers or zero timeout)",
        )));
    }

    let local_is_v6 = socket.local_addr()?.is_ipv6();
    let local_dual_stack =
        local_is_v6 && socket2::SockRef::from(socket).only_v6().ok() == Some(false);
    let start = Instant::now();
    let clamped_timeout = timeout.min(MAX_STUN_DEADLINE);
    let deadline = start.checked_add(clamped_timeout).unwrap_or(start);
    let retry_at = start.checked_add(clamped_timeout / 2).unwrap_or(deadline);
    let mut retried = false;

    let mut pending: Vec<([u8; 12], SocketAddr)> = Vec::new();
    let dns_channel_cap = servers.len().clamp(1, MAX_STUN_DNS_SERVERS) * 2;
    let (dns_tx, mut dns_rx) = tokio::sync::mpsc::channel::<SocketAddr>(dns_channel_cap);
    let resolver = Arc::new(resolver);
    let mut seen_direct_targets: Vec<SocketAddr> = Vec::new();
    let mut seen_hosts: Vec<&str> = Vec::new();
    let mut dns_tasks = tokio::task::JoinSet::new();
    let resolve_budget = clamped_timeout.min(Duration::from_millis(600));

    for &server in servers {
        if let Ok(addr) = server.parse::<SocketAddr>() {
            if seen_direct_targets.len() < MAX_STUN_IP_TARGETS
                && let Some(target) = normalize_stun_target(addr, local_is_v6, local_dual_stack)
                && !seen_direct_targets.contains(&target)
            {
                seen_direct_targets.push(target);
                send_stun_probe_async(socket, target, &mut pending).await;
            }
            continue;
        }
        if dns_tasks.len() >= MAX_STUN_DNS_SERVERS || seen_hosts.contains(&server) {
            continue;
        }
        seen_hosts.push(server);
        let server_owned = server.to_owned();
        let tx = dns_tx.clone();
        let resolver_clone = Arc::clone(&resolver);
        dns_tasks.spawn(async move {
            let lookup = tokio::time::timeout(resolve_budget, resolver_clone(server_owned)).await;
            if let Ok(Ok(addrs)) = lookup {
                for target in select_resolved_stun_targets(addrs, local_is_v6, local_dual_stack) {
                    if tx.send(target).await.is_err() {
                        break;
                    }
                }
            }
        });
    }
    drop(dns_tx);
    let mut dns_done = dns_tasks.is_empty();

    let mut buf = [0_u8; MAX_STUN_PACKET_BYTES];
    let mut discarded_packets = 0_usize;
    loop {
        while !dns_done {
            match dns_rx.try_recv() {
                Ok(addr) => send_stun_probe_async(socket, addr, &mut pending).await,
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                    dns_done = true;
                    break;
                }
            }
        }

        let now = Instant::now();
        let Some(remaining) = deadline.checked_duration_since(now) else {
            break;
        };
        if remaining.is_zero() {
            break;
        }

        if pending.is_empty() {
            if dns_done {
                return Err(NetError::Timeout(String::from(
                    "STUN discovery failed: no reachable server addresses resolved",
                )));
            }
            match tokio::time::timeout(remaining, dns_rx.recv()).await {
                Ok(Some(addr)) => send_stun_probe_async(socket, addr, &mut pending).await,
                Ok(None) => dns_done = true,
                Err(_) => break,
            }
            continue;
        }

        if !retried && now >= retry_at {
            retried = true;
            for &(tx_id, target) in &pending {
                let req = encode_binding_request(tx_id);
                if let Err(err) = socket.send_to(&req, target).await {
                    tracing::debug!(%target, %err, "STUN retry probe send failed");
                }
            }
        }

        let wait_slice = if retried {
            remaining
        } else {
            retry_at
                .saturating_duration_since(now)
                .max(Duration::from_millis(20))
                .min(remaining)
        };

        let recv_outcome = if dns_done {
            Some(tokio::time::timeout(wait_slice, socket.recv_from(&mut buf)).await)
        } else {
            tokio::select! {
                recv_res = tokio::time::timeout(wait_slice, socket.recv_from(&mut buf)) => Some(recv_res),
                maybe_addr = dns_rx.recv() => {
                    match maybe_addr {
                        Some(addr) => send_stun_probe_async(socket, addr, &mut pending).await,
                        None => dns_done = true,
                    }
                    None
                }
            }
        };

        if let Some(recv_res) = recv_outcome {
            match recv_res {
                Ok(Ok((len, src))) => {
                    if let Some(reflexive) = match_pending_response(&buf[..len], src, &pending) {
                        return Ok(reflexive);
                    }
                    discarded_packets = discarded_packets.saturating_add(1);
                    if discarded_packets >= MAX_DISCARDED_STUN_PACKETS {
                        return Err(NetError::Timeout(String::from(
                            "STUN discovery exceeded malformed datagram discard cap",
                        )));
                    }
                    if discarded_packets >= 8 {
                        let backoff = deadline
                            .saturating_duration_since(Instant::now())
                            .min(STUN_ERROR_BACKOFF);
                        if !backoff.is_zero() {
                            tokio::time::sleep(backoff).await;
                        }
                    }
                }
                Ok(Err(io_err)) => {
                    tracing::debug!(%io_err, "transient async STUN UDP recv_from error");
                    let backoff = deadline
                        .saturating_duration_since(Instant::now())
                        .min(STUN_ERROR_BACKOFF);
                    if !backoff.is_zero() {
                        tokio::time::sleep(backoff).await;
                    }
                }
                Err(_elapsed) => {}
            }
        }
    }

    Err(NetError::Timeout(format!(
        "STUN discovery timed out after {} ms across {} server(s)",
        clamped_timeout.as_millis(),
        servers.len()
    )))
}

async fn send_stun_probe_async(
    socket: &tokio::net::UdpSocket,
    target: SocketAddr,
    pending: &mut Vec<([u8; 12], SocketAddr)>,
) {
    if pending.len() >= MAX_STUN_TOTAL_TARGETS
        || pending.iter().any(|(_, existing)| *existing == target)
    {
        return;
    }
    let tx_id = generate_transaction_id();
    let req = encode_binding_request(tx_id);
    match socket.send_to(&req, target).await {
        Ok(_) => pending.push((tx_id, target)),
        Err(err) => {
            tracing::debug!(%target, %err, "skipping unreachable STUN probe target");
        }
    }
}

fn socket_addrs_match(a: SocketAddr, b: SocketAddr) -> bool {
    if a.port() != b.port() {
        return false;
    }
    match (a.ip(), b.ip()) {
        (IpAddr::V4(av4), IpAddr::V4(bv4)) => av4 == bv4,
        (IpAddr::V6(av6), IpAddr::V6(bv6)) => av6 == bv6,
        (IpAddr::V4(av4), IpAddr::V6(bv6)) => bv6.to_ipv4_mapped() == Some(av4),
        (IpAddr::V6(av6), IpAddr::V4(bv4)) => av6.to_ipv4_mapped() == Some(bv4),
    }
}

fn match_pending_response(
    packet: &[u8],
    src: SocketAddr,
    pending: &[([u8; 12], SocketAddr)],
) -> Option<SocketAddr> {
    for &(tx_id, target) in pending {
        if !socket_addrs_match(src, target) {
            continue;
        }
        if let Ok(addr) = parse_binding_response(packet, tx_id) {
            return Some(addr);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn stun_codec_xor_mapped_and_mapped_ipv4_ipv6_round_trip() {
        let tx_id = [
            0xB7, 0xE7, 0xA7, 0x01, 0xBC, 0x34, 0xD6, 0x86, 0xFA, 0x87, 0xDF, 0xAE,
        ];
        let req = encode_binding_request(tx_id);
        assert_eq!(req.len(), STUN_HEADER_LEN);
        assert_eq!(&req[0..2], &[0x00, 0x01]);
        assert_eq!(&req[2..4], &[0x00, 0x00]);
        assert_eq!(&req[4..8], &[0x21, 0x12, 0xA4, 0x42]);
        assert_eq!(&req[8..20], &tx_id);

        // IPv4 XOR-MAPPED-ADDRESS round-trip
        let v4 = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 1), 32_853));
        let v4_xor = encode_xor_mapped_response(tx_id, v4);
        assert_eq!(parse_binding_response(&v4_xor, tx_id).unwrap(), v4);

        // IPv6 XOR-MAPPED-ADDRESS round-trip (RFC 5769 test vector address)
        let v6 = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(
                0x2001, 0x0db8, 0x1234, 0x5678, 0x0011, 0x2233, 0x4455, 0x6677,
            ),
            32_853,
            0,
            0,
        ));
        let v6_xor = encode_xor_mapped_response(tx_id, v6);
        assert_eq!(parse_binding_response(&v6_xor, tx_id).unwrap(), v6);

        // Fallback MAPPED-ADDRESS IPv4 & IPv6 round-trip
        let v4_mapped = encode_mapped_response(tx_id, v4);
        assert_eq!(parse_binding_response(&v4_mapped, tx_id).unwrap(), v4);
        let v6_mapped = encode_mapped_response(tx_id, v6);
        assert_eq!(parse_binding_response(&v6_mapped, tx_id).unwrap(), v6);

        // Transaction ID mismatch MUST be rejected
        let mut wrong_tx = tx_id;
        wrong_tx[11] ^= 0xFF;
        assert!(matches!(
            parse_binding_response(&v4_xor, wrong_tx),
            Err(NetError::InvalidFrame(_))
        ));

        // Corrupted magic cookie MUST be rejected
        let mut bad_cookie = v4_xor.clone();
        bad_cookie[4] ^= 0x01;
        assert!(matches!(
            parse_binding_response(&bad_cookie, tx_id),
            Err(NetError::InvalidFrame(_))
        ));
    }

    #[test]
    fn stun_xor_mapped_preferred_over_legacy_mapped_and_skips_padded_attrs() {
        let tx_id = [0x42; 12];
        let legacy_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(10, 0, 0, 2), 11_111));
        let xor_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 9), 54_321));

        // Build a response with: unknown 5-byte SOFTWARE attr (padded to 8) + MAPPED + XOR-MAPPED.
        let mut body = Vec::new();
        // Unknown SOFTWARE attr (0x8022), len 5 -> padded to 8
        body.extend_from_slice(&0x8022_u16.to_be_bytes());
        body.extend_from_slice(&5_u16.to_be_bytes());
        body.extend_from_slice(b"rw1.0");
        body.extend_from_slice(&[0, 0, 0]);

        let legacy_pkt = encode_mapped_response(tx_id, legacy_addr);
        body.extend_from_slice(&legacy_pkt[STUN_HEADER_LEN..]);
        let xor_pkt = encode_xor_mapped_response(tx_id, xor_addr);
        body.extend_from_slice(&xor_pkt[STUN_HEADER_LEN..]);

        let mut combined = Vec::with_capacity(STUN_HEADER_LEN + body.len());
        combined.extend_from_slice(&STUN_BINDING_RESPONSE_SUCCESS.to_be_bytes());
        combined.extend_from_slice(&u16::try_from(body.len()).unwrap().to_be_bytes());
        combined.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        combined.extend_from_slice(&tx_id);
        combined.extend_from_slice(&body);

        assert_eq!(parse_binding_response(&combined, tx_id).unwrap(), xor_addr);
    }

    #[test]
    fn loopback_mock_stun_server_round_trip_tx_mismatch_and_timeout() {
        let expected_reflexive =
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 77), 44_321));

        // 1. Mock server sends a mismatched-tx-id decoy first, then the genuine XOR-MAPPED reply.
        let mock_server =
            UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        mock_server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mock_addr = mock_server.local_addr().unwrap();
        let mock_str = mock_addr.to_string();

        let server_thread = std::thread::spawn(move || {
            let mut buf = [0_u8; 512];
            let (len, peer) = mock_server.recv_from(&mut buf).unwrap();
            assert_eq!(len, STUN_HEADER_LEN);
            assert_eq!(&buf[0..2], &STUN_BINDING_REQUEST.to_be_bytes());
            assert_eq!(&buf[4..8], &STUN_MAGIC_COOKIE.to_be_bytes());
            let mut tx_id = [0_u8; 12];
            tx_id.copy_from_slice(&buf[8..20]);

            // Send bogus wrong-tx-id response first (client MUST ignore it!).
            let mut bad_tx = tx_id;
            bad_tx[0] ^= 0xAA;
            let bogus_addr =
                SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 250), 9_999));
            let decoy = encode_xor_mapped_response(bad_tx, bogus_addr);
            let _ = mock_server.send_to(&decoy, peer);

            // Then send the real XOR-MAPPED-ADDRESS response matching `tx_id`.
            let real = encode_xor_mapped_response(tx_id, expected_reflexive);
            let _ = mock_server.send_to(&real, peer);
        });

        let client_sock =
            UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        let discovered = discover_public_addr_on_socket(
            &client_sock,
            &[mock_str.as_str()],
            Duration::from_millis(600),
        )
        .unwrap();
        assert_eq!(discovered, expected_reflexive);
        server_thread.join().unwrap();

        // 2. Mock server ONLY replies with wrong tx_id -> client MUST reject and time out!
        let bad_server =
            UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        bad_server
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let bad_addr_str = bad_server.local_addr().unwrap().to_string();
        let bad_thread = std::thread::spawn(move || {
            let mut buf = [0_u8; 512];
            if let Ok((len, peer)) = bad_server.recv_from(&mut buf)
                && len >= STUN_HEADER_LEN
            {
                let mut bad_tx = [0_u8; 12];
                bad_tx.copy_from_slice(&buf[8..20]);
                bad_tx[5] ^= 0x55;
                let reply = encode_xor_mapped_response(bad_tx, expected_reflexive);
                let _ = bad_server.send_to(&reply, peer);
            }
        });

        let mismatch_err = discover_public_addr_on_socket(
            &client_sock,
            &[bad_addr_str.as_str()],
            Duration::from_millis(200),
        )
        .unwrap_err();
        assert!(matches!(mismatch_err, NetError::Timeout(_)));
        bad_thread.join().unwrap();

        // 3. Silent/unreachable UDP socket -> times out cleanly within budget!
        let silent_server =
            UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        let silent_str = silent_server.local_addr().unwrap().to_string();
        let started = Instant::now();
        let timeout_err = discover_public_addr_on_socket(
            &client_sock,
            &[silent_str.as_str()],
            Duration::from_millis(180),
        )
        .unwrap_err();
        let elapsed = started.elapsed();
        assert!(matches!(timeout_err, NetError::Timeout(_)));
        assert!(
            elapsed < Duration::from_millis(500),
            "STUN timeout exceeded bound: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn async_discover_public_addr_round_trip_and_fallback_mapped() {
        let expected = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 88), 55_123));
        let mock = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock.local_addr().unwrap().to_string();

        let srv = tokio::spawn(async move {
            let mut buf = [0_u8; 512];
            let (len, peer) = mock.recv_from(&mut buf).await.unwrap();
            assert_eq!(len, STUN_HEADER_LEN);
            let mut tx_id = [0_u8; 12];
            tx_id.copy_from_slice(&buf[8..20]);
            let resp = encode_mapped_response(tx_id, expected);
            mock.send_to(&resp, peer).await.unwrap();
        });

        let got = discover_public_addr(&[mock_addr.as_str()], Duration::from_millis(500))
            .await
            .unwrap();
        assert_eq!(got, expected);
        srv.await.unwrap();
    }

    #[test]
    fn stun_ignores_malformed_legacy_mapped_address_when_xor_mapped_is_valid() {
        let tx_id = [0x73; 12];
        let xor_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 44), 51_234));
        let xor_pkt = encode_xor_mapped_response(tx_id, xor_addr);
        let xor_attr = &xor_pkt[STUN_HEADER_LEN..];

        // Malformed legacy MAPPED-ADDRESS (truncated 4-byte payload, invalid family 0x99).
        let malformed_mapped_attr: [u8; 8] = [
            0x00, 0x01, // STUN_ATTR_MAPPED_ADDRESS
            0x00, 0x04, // length = 4 (too short for IPv4/IPv6!)
            0x00, 0x99, 0x00, 0x00,
        ];

        // Case A: malformed MAPPED-ADDRESS appears BEFORE valid XOR-MAPPED-ADDRESS.
        let mut body_a = Vec::new();
        body_a.extend_from_slice(&malformed_mapped_attr);
        body_a.extend_from_slice(xor_attr);
        let mut pkt_a = Vec::with_capacity(STUN_HEADER_LEN + body_a.len());
        pkt_a.extend_from_slice(&STUN_BINDING_RESPONSE_SUCCESS.to_be_bytes());
        pkt_a.extend_from_slice(&u16::try_from(body_a.len()).unwrap().to_be_bytes());
        pkt_a.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        pkt_a.extend_from_slice(&tx_id);
        pkt_a.extend_from_slice(&body_a);
        assert_eq!(parse_binding_response(&pkt_a, tx_id).unwrap(), xor_addr);

        // Case B: valid XOR-MAPPED-ADDRESS appears BEFORE malformed MAPPED-ADDRESS.
        let mut body_b = Vec::new();
        body_b.extend_from_slice(xor_attr);
        body_b.extend_from_slice(&malformed_mapped_attr);
        let mut pkt_b = Vec::with_capacity(STUN_HEADER_LEN + body_b.len());
        pkt_b.extend_from_slice(&STUN_BINDING_RESPONSE_SUCCESS.to_be_bytes());
        pkt_b.extend_from_slice(&u16::try_from(body_b.len()).unwrap().to_be_bytes());
        pkt_b.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        pkt_b.extend_from_slice(&tx_id);
        pkt_b.extend_from_slice(&body_b);
        assert_eq!(parse_binding_response(&pkt_b, tx_id).unwrap(), xor_addr);

        // Case C: malformed MAPPED-ADDRESS WITHOUT any XOR-MAPPED-ADDRESS must still fail.
        let mut pkt_c = Vec::with_capacity(STUN_HEADER_LEN + malformed_mapped_attr.len());
        pkt_c.extend_from_slice(&STUN_BINDING_RESPONSE_SUCCESS.to_be_bytes());
        pkt_c.extend_from_slice(
            &u16::try_from(malformed_mapped_attr.len())
                .unwrap()
                .to_be_bytes(),
        );
        pkt_c.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
        pkt_c.extend_from_slice(&tx_id);
        pkt_c.extend_from_slice(&malformed_mapped_attr);
        assert!(matches!(
            parse_binding_response(&pkt_c, tx_id),
            Err(NetError::InvalidFrame(_))
        ));
    }

    #[test]
    fn dual_stack_resolution_aaaa_before_a_emits_both_ipv6_and_ipv4_mapped() {
        let v6_a = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1),
            19_302,
            0,
            0,
        ));
        let v6_b = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 2),
            19_302,
            0,
            0,
        ));
        let v4_a = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 10), 19_302));
        let v4_b = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 11), 19_302));
        let v4_a_mapped = SocketAddr::V6(SocketAddrV6::new(
            Ipv4Addr::new(198, 51, 100, 10).to_ipv6_mapped(),
            19_302,
            0,
            0,
        ));

        let rfc6724_order = vec![v6_a, v6_b, v4_a, v4_b];

        // Dual-stack socket MUST emit BOTH the first IPv6 target AND the first IPv4-mapped target.
        let dual_targets = select_resolved_stun_targets(rfc6724_order.clone(), true, true);
        assert_eq!(dual_targets, vec![v6_a, v4_a_mapped]);

        // Sync DNS resolver path emits both families for the same [AAAA, A] hostname.
        let resolver_addrs = rfc6724_order.clone();
        let (direct, dns_rx, _cancel) = split_and_resolve_sync_targets_with_resolver(
            &["stun.rfc6724.test:19302"],
            true,
            true,
            move |_| Ok(resolver_addrs.clone()),
        );
        assert_eq!(direct, Vec::<SocketAddr>::new());
        let rx = dns_rx.unwrap();
        let sync_targets: Vec<SocketAddr> = rx.into_iter().flatten().collect();
        assert_eq!(sync_targets, vec![v6_a, v4_a_mapped]);

        // Single-stack sockets MUST preserve single-family resolution cleanly.
        assert_eq!(
            select_resolved_stun_targets(rfc6724_order.clone(), false, false),
            vec![v4_a]
        );
        assert_eq!(
            select_resolved_stun_targets(rfc6724_order, true, false),
            vec![v6_a]
        );
    }

    #[test]
    fn dual_stack_resolution_a_before_aaaa_emits_both_families_without_duplicates() {
        let v4_a = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 20), 3_478));
        let v4_b = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 21), 3_478));
        let v4_a_mapped = SocketAddr::V6(SocketAddrV6::new(
            Ipv4Addr::new(203, 0, 113, 20).to_ipv6_mapped(),
            3_478,
            0,
            0,
        ));
        let v6_a = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0xaaaa, 0, 0, 0, 0, 1),
            3_478,
            0,
            0,
        ));
        let v6_b = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0xaaaa, 0, 0, 0, 0, 2),
            3_478,
            0,
            0,
        ));

        // [A, A, ::ffff:A, AAAA, AAAA] -> emits [::ffff:A_first, AAAA_first] with no duplicates.
        let v4_first = vec![v4_a, v4_b, v4_a_mapped, v6_a, v6_b];
        let dual_targets = select_resolved_stun_targets(v4_first.clone(), true, true);
        assert_eq!(dual_targets, vec![v4_a_mapped, v6_a]);

        // Sync DNS resolver emits both families without duplicates.
        let resolver_addrs = v4_first.clone();
        let (_, dns_rx, _cancel) = split_and_resolve_sync_targets_with_resolver(
            &["stun.v4first.test:3478"],
            true,
            true,
            move |_| Ok(resolver_addrs.clone()),
        );
        let sync_targets: Vec<SocketAddr> = dns_rx.unwrap().into_iter().flatten().collect();
        assert_eq!(sync_targets, vec![v4_a_mapped, v6_a]);

        // Single-family DNS responses emit only one target with no duplicates.
        assert_eq!(
            select_resolved_stun_targets(vec![v4_a, v4_b], true, true),
            vec![v4_a_mapped]
        );
        assert_eq!(
            select_resolved_stun_targets(vec![v6_a, v6_b], true, true),
            vec![v6_a]
        );
        assert_eq!(
            select_resolved_stun_targets(Vec::<SocketAddr>::new(), true, true),
            Vec::<SocketAddr>::new()
        );

        // IPv6-only socket (IPV6_V6ONLY = true) skips IPv4 and IPv4-mapped targets, selecting native IPv6.
        assert_eq!(
            select_resolved_stun_targets(v4_first, true, false),
            vec![v6_a]
        );
    }

    fn bind_dual_stack_test_socket(nonblocking: bool) -> StdUdpSocket {
        let sock = socket2::Socket::new(
            socket2::Domain::IPV6,
            socket2::Type::DGRAM,
            Some(socket2::Protocol::UDP),
        )
        .unwrap();
        sock.set_only_v6(false).unwrap();
        assert_eq!(sock.only_v6().ok(), Some(false));
        let bind_addr = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0));
        sock.bind(&bind_addr.into()).unwrap();
        sock.set_nonblocking(nonblocking).unwrap();
        let std_sock: StdUdpSocket = sock.into();
        assert!(std_sock.local_addr().unwrap().is_ipv6());
        std_sock
    }

    fn bind_v6_only_test_socket(nonblocking: bool) -> StdUdpSocket {
        let sock = socket2::Socket::new(
            socket2::Domain::IPV6,
            socket2::Type::DGRAM,
            Some(socket2::Protocol::UDP),
        )
        .unwrap();
        sock.set_only_v6(true).unwrap();
        assert_eq!(sock.only_v6().ok(), Some(true));
        let bind_addr = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 0, 0, 0));
        sock.bind(&bind_addr.into()).unwrap();
        sock.set_nonblocking(nonblocking).unwrap();
        sock.into()
    }

    async fn spawn_mock_stun_responder(
        bind_addr: &str,
        reflexive: SocketAddr,
    ) -> (SocketAddr, Arc<AtomicBool>, tokio::task::JoinHandle<()>) {
        let sock = tokio::net::UdpSocket::bind(bind_addr).await.unwrap();
        let addr = sock.local_addr().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let task = tokio::spawn(async move {
            let mut buf = [0_u8; 512];
            while !done_bg.load(Ordering::Relaxed) {
                match tokio::time::timeout(Duration::from_millis(40), sock.recv_from(&mut buf))
                    .await
                {
                    Ok(Ok((len, peer))) if len >= STUN_HEADER_LEN => {
                        let mut tx_id = [0_u8; 12];
                        tx_id.copy_from_slice(&buf[8..20]);
                        let resp = encode_xor_mapped_response(tx_id, reflexive);
                        let _ = sock.send_to(&resp, peer).await;
                    }
                    _ => {}
                }
            }
        });
        (addr, done, task)
    }

    #[tokio::test]
    async fn live_dual_stack_async_stun_discovers_ipv4_with_unreachable_and_silent_ipv6_first() {
        let expected_v4 =
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 91), 49_152));
        let (mock_v4_addr, mock_done, mock_task) =
            spawn_mock_stun_responder("127.0.0.1:0", expected_v4).await;
        let mock_v4_str = mock_v4_addr.to_string();

        let silent_v6 = tokio::net::UdpSocket::bind("[::1]:0").await.unwrap();
        let silent_v6_addr = silent_v6.local_addr().unwrap();
        let silent_v6_str = silent_v6_addr.to_string();
        let silent_v4 = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let silent_v4_addr = silent_v4.local_addr().unwrap();

        let doc_v6 = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1),
            19_302,
            0,
            0,
        ));
        let link_local_v6 = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1),
            19_302,
            0,
            0,
        ));
        let doc_v6_str = doc_v6.to_string();
        let link_local_str = link_local_v6.to_string();

        let ds_tokio = tokio::net::UdpSocket::from_std(bind_dual_stack_test_socket(true)).unwrap();

        // 1. Direct IP literals with unreachable/erroring + silent IPv6 ahead of IPv4 responder.
        let direct_got = discover_public_addr_on_tokio_socket(
            &ds_tokio,
            &[
                link_local_str.as_str(),
                doc_v6_str.as_str(),
                silent_v6_str.as_str(),
                mock_v4_str.as_str(),
            ],
            Duration::from_millis(600),
        )
        .await
        .unwrap();
        assert_eq!(direct_got, expected_v4);

        // 2. Hostname DNS path returning [AAAA (error / unreachable / silent), A (mock_v4)].
        for v6_first in [link_local_v6, doc_v6, silent_v6_addr] {
            let dns_got = discover_public_addr_on_tokio_socket_with_resolver(
                &ds_tokio,
                &["stun.rfc6724.test:19302"],
                Duration::from_millis(600),
                move |_| async move { Ok(vec![v6_first, mock_v4_addr]) },
            )
            .await
            .unwrap();
            assert_eq!(dns_got, expected_v4);
        }

        // 3. Max DNS fanout (8 hostnames x 2 families = 16 targets): IPv6 never crowds out IPv4.
        let fanout_hosts = [
            "stun0.test:19302",
            "stun1.test:19302",
            "stun2.test:19302",
            "stun3.test:19302",
            "stun4.test:19302",
            "stun5.test:19302",
            "stun6.test:19302",
            "stun7.test:19302",
        ];
        let fanout_got = discover_public_addr_on_tokio_socket_with_resolver(
            &ds_tokio,
            &fanout_hosts,
            Duration::from_millis(600),
            move |host| async move {
                if host == "stun7.test:19302" {
                    Ok(vec![silent_v6_addr, mock_v4_addr])
                } else {
                    Ok(vec![silent_v6_addr, silent_v4_addr])
                }
            },
        )
        .await
        .unwrap();
        assert_eq!(fanout_got, expected_v4);

        mock_done.store(true, Ordering::Relaxed);
        mock_task.await.unwrap();
    }

    #[tokio::test]
    async fn live_dual_stack_sync_stun_discovers_ipv4_with_unreachable_and_silent_ipv6_first() {
        let expected_v4 =
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 92), 49_153));
        let (mock_v4_addr, mock_done, mock_task) =
            spawn_mock_stun_responder("127.0.0.1:0", expected_v4).await;
        let mock_v4_str = mock_v4_addr.to_string();

        let silent_v6 = tokio::net::UdpSocket::bind("[::1]:0").await.unwrap();
        let silent_v6_addr = silent_v6.local_addr().unwrap();
        let silent_v6_str = silent_v6_addr.to_string();

        let doc_v6 = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1),
            19_302,
            0,
            0,
        ));
        let link_local_v6 = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 1),
            19_302,
            0,
            0,
        ));
        let doc_v6_str = doc_v6.to_string();
        let link_local_str = link_local_v6.to_string();

        let (direct_res, errv6_res, silentv6_res) = tokio::task::spawn_blocking(move || {
            let ds_std = bind_dual_stack_test_socket(false);
            let direct = discover_public_addr_on_socket(
                &ds_std,
                &[
                    link_local_str.as_str(),
                    doc_v6_str.as_str(),
                    silent_v6_str.as_str(),
                    mock_v4_str.as_str(),
                ],
                Duration::from_millis(600),
            )
            .unwrap();

            let via_err_v6_dns = discover_public_addr_on_socket_with_resolver(
                &ds_std,
                &["stun.errv6.test:19302"],
                Duration::from_millis(600),
                move |_| Ok(vec![link_local_v6, mock_v4_addr]),
            )
            .unwrap();

            let via_silent_v6_dns = discover_public_addr_on_socket_with_resolver(
                &ds_std,
                &["stun.silentv6.test:19302"],
                Duration::from_millis(600),
                move |_| Ok(vec![silent_v6_addr, mock_v4_addr]),
            )
            .unwrap();

            (direct, via_err_v6_dns, via_silent_v6_dns)
        })
        .await
        .unwrap();

        assert_eq!(direct_res, expected_v4);
        assert_eq!(errv6_res, expected_v4);
        assert_eq!(silentv6_res, expected_v4);

        mock_done.store(true, Ordering::Relaxed);
        mock_task.await.unwrap();
    }

    #[tokio::test]
    async fn live_single_stack_ipv4_and_ipv6_only_sockets_preserve_stun_discovery() {
        let expected_v4 =
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 93), 49_154));
        let (mock_v4_addr, v4_done, v4_task) =
            spawn_mock_stun_responder("127.0.0.1:0", expected_v4).await;
        let expected_v6 = SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0x1234, 0, 0, 0, 0, 0x99),
            51_234,
            0,
            0,
        ));
        let (mock_v6_addr, v6_done, v6_task) =
            spawn_mock_stun_responder("[::1]:0", expected_v6).await;

        let silent_v6 = tokio::net::UdpSocket::bind("[::1]:0").await.unwrap();
        let silent_v6_addr = silent_v6.local_addr().unwrap();

        // IPv4-only socket skips AAAA and discovers via A.
        let v4_only_sock = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let got_v4 = discover_public_addr_on_tokio_socket_with_resolver(
            &v4_only_sock,
            &["stun.v4only.test:19302"],
            Duration::from_millis(600),
            move |_| async move { Ok(vec![silent_v6_addr, mock_v4_addr]) },
        )
        .await
        .unwrap();
        assert_eq!(got_v4, expected_v4);

        // IPv6-only socket (IPV6_V6ONLY = true) skips A and discovers via AAAA.
        let v6_only_sock = tokio::net::UdpSocket::from_std(bind_v6_only_test_socket(true)).unwrap();
        let got_v6 = discover_public_addr_on_tokio_socket_with_resolver(
            &v6_only_sock,
            &["stun.v6only.test:19302"],
            Duration::from_millis(600),
            move |_| async move { Ok(vec![mock_v4_addr, mock_v6_addr]) },
        )
        .await
        .unwrap();
        assert_eq!(got_v6, expected_v6);

        v4_done.store(true, Ordering::Relaxed);
        v6_done.store(true, Ordering::Relaxed);
        v4_task.await.unwrap();
        v6_task.await.unwrap();
    }

    #[tokio::test]
    async fn p4nr009_stun_filters_forbidden_targets_deduplicates_and_caps_ip_literals() {
        // 1. Forbidden STUN targets (port 0, 0.0.0.0/8, 240.0.0.0/4, broadcast, multicast,
        //    link-local, IPv4-mapped equivalents, and IPv6 unspecified/multicast/link-local)
        //    are rejected by `normalize_stun_target` on single-stack and dual-stack sockets.
        let forbidden: [SocketAddr; 13] = [
            "0.0.0.0:3478".parse().unwrap(),
            "0.1.2.3:3478".parse().unwrap(),
            "240.0.0.1:3478".parse().unwrap(),
            "255.255.255.255:3478".parse().unwrap(),
            "224.0.0.1:3478".parse().unwrap(),
            "169.254.169.254:3478".parse().unwrap(),
            "198.51.100.1:0".parse().unwrap(),
            "[::]:3478".parse().unwrap(),
            "[ff02::1]:3478".parse().unwrap(),
            "[fe80::1]:3478".parse().unwrap(),
            "[::ffff:0.1.2.3]:3478".parse().unwrap(),
            "[::ffff:240.0.0.1]:3478".parse().unwrap(),
            "[::ffff:169.254.169.254]:3478".parse().unwrap(),
        ];
        for bad in forbidden {
            assert_eq!(
                normalize_stun_target(bad, false, false),
                None,
                "v4 socket must reject forbidden STUN target {bad}"
            );
            assert_eq!(
                normalize_stun_target(bad, true, false),
                None,
                "v6-only socket must reject forbidden STUN target {bad}"
            );
            assert_eq!(
                normalize_stun_target(bad, true, true),
                None,
                "dual-stack socket must reject forbidden STUN target {bad}"
            );
        }

        // Loopback remains permitted for local mock-server tests.
        let lo_v4: SocketAddr = "127.0.0.1:3478".parse().unwrap();
        let lo_v6: SocketAddr = "[::1]:3478".parse().unwrap();
        assert_eq!(normalize_stun_target(lo_v4, false, false), Some(lo_v4));
        assert_eq!(normalize_stun_target(lo_v6, true, false), Some(lo_v6));

        // 2. Async STUN deduplicates repeated IP literals: 10 duplicate entries emit only 1 initial
        //    probe packet before the retry window!
        let counter_sock = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let counter_addr = counter_sock.local_addr().unwrap().to_string();
        let recv_count = Arc::new(AtomicUsize::new(0));
        let recv_count_bg = Arc::clone(&recv_count);
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = Arc::clone(&done);
        let counter_task = tokio::spawn(async move {
            let mut buf = [0_u8; 256];
            while !done_bg.load(Ordering::Relaxed) {
                if let Ok(Ok((len, _))) = tokio::time::timeout(
                    Duration::from_millis(25),
                    counter_sock.recv_from(&mut buf),
                )
                .await
                    && len >= STUN_HEADER_LEN
                {
                    recv_count_bg.fetch_add(1, Ordering::Relaxed);
                }
            }
        });

        let dups: Vec<&str> = vec![counter_addr.as_str(); 10];
        let _ = discover_public_addr(&dups, Duration::from_millis(120)).await;
        done.store(true, Ordering::Relaxed);
        counter_task.await.unwrap();
        // Initial burst (1) + at most 1 retry (1) = <= 2 packets total (never 10 or 20!).
        let seen = recv_count.load(Ordering::Relaxed);
        assert!(
            (1..=2).contains(&seen),
            "duplicate IP literals must be deduplicated (expected 1..=2 probes, got {seen})"
        );

        // 3. Direct IP-literal cap (`MAX_STUN_IP_TARGETS = 16`): placing a valid responder at index
        //    `MAX_STUN_IP_TARGETS` after `MAX_STUN_IP_TARGETS` distinct silent loopback sockets
        //    must NOT probe past the cap on either sync or async paths, while placing it within
        //    the cap succeeds cleanly!
        let expected_reflexive =
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 211), 41_234));
        let (mock_addr, mock_done, mock_task) =
            spawn_mock_stun_responder("127.0.0.1:0", expected_reflexive).await;
        let mut silent_socks = Vec::with_capacity(MAX_STUN_IP_TARGETS);
        let mut server_strings = Vec::with_capacity(MAX_STUN_IP_TARGETS + 1);
        for _ in 0..MAX_STUN_IP_TARGETS {
            let s = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
            server_strings.push(s.local_addr().unwrap().to_string());
            silent_socks.push(s);
        }
        server_strings.push(mock_addr.to_string());
        let server_refs: Vec<&str> = server_strings.iter().map(String::as_str).collect();

        // Sync split caps direct targets to MAX_STUN_IP_TARGETS (mock_addr at index 16 excluded).
        let (sync_direct, _, _) =
            split_and_resolve_sync_targets_with_resolver(&server_refs, false, false, |_| {
                Ok(Vec::new())
            });
        assert_eq!(sync_direct.len(), MAX_STUN_IP_TARGETS);
        assert!(!sync_direct.contains(&mock_addr));

        // Async discovery also skips index 16 (times out without probing mock_addr).
        let capped_err = discover_public_addr(&server_refs, Duration::from_millis(120))
            .await
            .unwrap_err();
        assert!(matches!(capped_err, NetError::Timeout(_)));

        // Replacing slot 15 with mock_addr (total 16 targets) succeeds!
        let mut within_cap = server_refs[..MAX_STUN_IP_TARGETS - 1].to_vec();
        within_cap.push(server_refs[MAX_STUN_IP_TARGETS]);
        let discovered = discover_public_addr(&within_cap, Duration::from_millis(400))
            .await
            .unwrap();
        assert_eq!(discovered, expected_reflexive);

        drop(silent_socks);
        mock_done.store(true, Ordering::Relaxed);
        mock_task.await.unwrap();
    }
}
