//! Serverless Nostr public relay signaling & lobby discovery (`NIP-01` + `k256` Schnorr).
//!
//! Zero self-hosted server and zero user accounts required:
//! - Generates ephemeral `secp256k1` BIP-340 Schnorr keypairs per session.
//! - Kind `30720` ([`NOSTR_KIND_LOBBY_ANNOUNCEMENT`]): parameterized replaceable (`30000..40000`)
//!   public lobby announcement carrying [`LobbyAnnouncement`] + `rw1:` room ticket + mod BLAKE3
//!   hash with canonical `["d", room_code]` tag (stored and served on `REQ` + `EOSE` by compliant
//!   public NIP-01 relays).
//! - Kind `30721` ([`NOSTR_KIND_NAT_SIGNAL_ENVELOPE`]): parameterized replaceable NAT
//!   hole-punching candidate exchange ([`NatSignalEnvelope`]) with canonical
//!   `["d", "<room_code>:<to_peer_hex>"]` and `["p", to_peer_hex]` tags.
//! - Concurrent async WebSocket relay pool (`tokio-tungstenite` + `futures_util::future::join_all`)
//!   reading `RW_NOSTR_RELAYS`, with graceful offline degradation so LAN and Direct Ticket modes
//!   always remain 100% usable.

use core::fmt;
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use futures_util::{SinkExt, StreamExt};
use k256::schnorr::{Signature, SigningKey, VerifyingKey};
use k256::sha2::{Digest, Sha256};
use rw_types::{
    DEFAULT_NOSTR_RELAYS, FogMode, NOSTR_KIND_LOBBY_BEACON, NOSTR_KIND_NAT_SIGNAL,
    NatSignalEnvelope, P2pMode, PeerId, RoomTicket,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::{TcpStream, lookup_host};
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, client_async_tls_with_config};

use crate::error::{
    NetError, bounded_deadline, ensure_rustls_provider, hex_decode_32, hex_decode_64, hex_encode,
    hex32, shared_ring_crypto_provider, unix_timestamp_secs,
};
use crate::lan::{
    LobbyAnnouncement, MAX_TICKET_RW1_BYTES, validate_lobby_announcement,
    validate_peer_endpoint_addr,
};
use crate::transport::MAX_ROOM_CODE_BYTES;

/// Maximum events accepted from a single relay per `REQ` fetch (`DoS` protection if a rogue
/// relay ignores the NIP-01 `limit` field).
pub const MAX_FETCH_EVENTS_PER_RELAY: usize = 128;

/// Maximum untrusted ticket Nostr relay URLs allowed per ticket (`SSRF` / fan-out bound).
pub const MAX_TICKET_NOSTR_RELAYS: usize = 6;

/// Maximum relays queried concurrently by a [`NostrRelayPool`].
pub const MAX_POOL_RELAYS: usize = 16;

/// Maximum endpoint candidates permitted inside a kind `30721` [`NatSignalEnvelope`].
pub const MAX_NAT_SIGNAL_ENDPOINTS: usize = 16;

/// Maximum clock skew in seconds permitted on Nostr event timestamps (`+/-300 s`).
pub const MAX_NOSTR_TIMESTAMP_SKEW_SECS: u64 = 300;

/// Maximum UTF-8 byte length of a single incoming NIP-01 relay text frame (`64 KiB`).
const MAX_RELAY_FRAME_BYTES: usize = 64 * 1024;

/// Maximum NIP-01 tag entries permitted on a verified [`NostrEvent`].
const MAX_NOSTR_EVENT_TAGS: usize = 64;

/// Maximum string elements permitted inside any single NIP-01 tag array.
const MAX_NOSTR_TAG_ELEMENTS: usize = 16;

/// Maximum non-matching / discarded WebSocket frames tolerated per relay read before aborting.
const MAX_DISCARDED_RELAY_FRAMES: usize = 256;

/// Maximum deadline ceiling for single-relay publish/fetch operations.
const MAX_NOSTR_OPERATION_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum grace timeout spent on graceful WebSocket close / `CLOSE` frames before dropping.
const WS_CLOSE_GRACE: Duration = Duration::from_millis(150);

/// Returns `true` iff `raw_url` is a public `wss://` relay URL suitable for dialing from an
/// untrusted `rw1:` ticket (blocks `ws://`, userinfo `@`, `localhost`, local/private/loopback/
/// link-local/unspecified/multicast/CGNAT/reserved IP literals, and single-label intranet hosts).
#[must_use]
pub fn is_allowed_ticket_relay_url(raw_url: &str) -> bool {
    if raw_url.is_empty()
        || raw_url.len() > 256
        || raw_url.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    let Some(prefix) = raw_url.get(..6) else {
        return false;
    };
    if !prefix.eq_ignore_ascii_case("wss://") {
        return false;
    }
    let rest = &raw_url[6..];
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return false;
    }

    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6_str, tail)) = after_open.split_once(']') else {
            return false;
        };
        if !tail.is_empty() {
            let Some(port_str) = tail.strip_prefix(':') else {
                return false;
            };
            if port_str.parse::<u16>().ok().is_none_or(|p| p == 0) {
                return false;
            }
        }
        return ipv6_str
            .parse::<Ipv6Addr>()
            .is_ok_and(|v6| !is_forbidden_relay_ip(IpAddr::V6(v6)));
    }

    let host = if let Some((h, port_str)) = authority.split_once(':') {
        if port_str.contains(':') || port_str.parse::<u16>().ok().is_none_or(|p| p == 0) {
            return false;
        }
        h
    } else {
        authority
    };

    let host_lower = host.trim_end_matches('.').to_ascii_lowercase();
    if host_lower.is_empty()
        || !host_lower
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '.'))
    {
        return false;
    }

    if let Ok(v4) = host_lower.parse::<Ipv4Addr>() {
        return !is_forbidden_relay_ip(IpAddr::V4(v4));
    }

    if host_lower == "localhost" || host_lower.ends_with(".home.arpa") || !host_lower.contains('.')
    {
        return false;
    }

    let mut last_label = "";
    for label in host_lower.split('.') {
        if label.is_empty() || label.len() > 63 || label.starts_with('-') || label.ends_with('-') {
            return false;
        }
        last_label = label;
    }

    if matches!(
        last_label,
        "localhost" | "local" | "internal" | "lan" | "localdomain"
    ) {
        return false;
    }

    // Reject numeric/hex TLDs (also blocks shorthand/octal/hex IPv4 forms like `127.1`, `0177.0.0.1`, `0x7f.1`).
    if last_label.chars().all(|c| c.is_ascii_digit())
        || last_label.starts_with("0x")
        || !last_label.chars().any(|c| c.is_ascii_alphabetic())
    {
        return false;
    }

    true
}

fn canonical_relay_dedup_key(url: &str) -> String {
    if let Some((scheme, rest)) = url.split_once("://") {
        let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let (authority, suffix) = rest.split_at(authority_end);
        format!(
            "{}://{}{}",
            scheme.to_ascii_lowercase(),
            authority.to_ascii_lowercase(),
            suffix
        )
    } else {
        url.to_ascii_lowercase()
    }
}

/// Filters and deduplicates untrusted `rw1:` ticket Nostr relay URLs, keeping only public `wss://`
/// endpoints passing [`is_allowed_ticket_relay_url`] and capping at [`MAX_TICKET_NOSTR_RELAYS`] (`6`).
#[must_use]
pub fn sanitize_ticket_relays<S: AsRef<str>>(relays: &[S]) -> Vec<String> {
    let mut out = Vec::with_capacity(relays.len().min(MAX_TICKET_NOSTR_RELAYS));
    let mut seen_keys: Vec<String> = Vec::with_capacity(relays.len().min(MAX_TICKET_NOSTR_RELAYS));
    for raw in relays {
        if out.len() >= MAX_TICKET_NOSTR_RELAYS {
            break;
        }
        let trimmed = raw.as_ref().trim();
        if is_allowed_ticket_relay_url(trimmed) {
            let key = canonical_relay_dedup_key(trimmed);
            if !seen_keys.iter().any(|existing| existing == &key) {
                seen_keys.push(key);
                out.push(trimmed.to_owned());
            }
        }
    }
    out
}

const fn is_forbidden_relay_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        || o[0] == 0
        || (o[0] == 100 && (o[1] & 0xC0) == 64)
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || (o[0] == 198 && (o[1] & 0xFE) == 18)
        || o[0] >= 240
}

/// Returns `true` if `ip` belongs to a non-public / forbidden SSRF address range
/// (loopback, RFC1918 private, link-local / cloud metadata `169.254.0.0/16`, CGNAT,
/// benchmarking, multicast, unspecified, documentation, IPv4-mapped non-public, or any IPv6
/// outside IANA Global Unicast `2000::/3` / within special-purpose `2000::/3` sub-blocks).
#[must_use]
pub const fn is_forbidden_relay_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_relay_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_forbidden_relay_ipv4(v4);
            }
            let s = v6.segments();
            // Strictly allowlist IANA Global Unicast (`2000::/3`), rejecting `::/96` IPv4-compatible,
            // loopback, ULA, link-local, site-local, multicast, NAT64, discard, SIIT, SRv6, and
            // all unallocated ranges automatically.
            if (s[0] & 0xE000) != 0x2000 {
                return true;
            }
            // Reject special-purpose sub-blocks carved out of `2000::/3`:
            // - Teredo `2001::/32` (RFC 4380)
            (s[0] == 0x2001 && s[1] == 0x0000)
                // - Benchmarking `2001:2::/48` (RFC 5180)
                || (s[0] == 0x2001 && s[1] == 0x0002 && s[2] == 0x0000)
                // - Deprecated ORCHID `2001:10::/28` (RFC 4843) & ORCHIDv2 `2001:20::/28` (RFC 7343)
                || (s[0] == 0x2001 && ((s[1] & 0xFFF0) == 0x0010 || (s[1] & 0xFFF0) == 0x0020))
                // - Documentation `2001:db8::/32` (RFC 3849)
                || (s[0] == 0x2001 && s[1] == 0x0DB8)
                // - 6to4 `2002::/16` (RFC 3056)
                || s[0] == 0x2002
                // - Documentation `3fff::/20` (RFC 9637)
                || (s[0] == 0x3FFF && (s[1] & 0xF000) == 0x0000)
        }
    }
}

struct RelayDialTarget {
    host: String,
    port: u16,
    explicit_loopback_ws: Option<SocketAddr>,
}

fn parse_relay_dial_target(
    raw_url: &str,
    allow_loopback_ws: bool,
) -> Result<RelayDialTarget, String> {
    if raw_url.is_empty()
        || raw_url.len() > 256
        || raw_url.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(String::from("invalid relay URL format"));
    }
    let (is_tls, rest, default_port) = if raw_url
        .get(..6)
        .is_some_and(|p| p.eq_ignore_ascii_case("wss://"))
    {
        (true, &raw_url[6..], 443_u16)
    } else if raw_url
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case("ws://"))
    {
        (false, &raw_url[5..], 80_u16)
    } else {
        return Err(String::from("relay URL must use ws:// or wss:// scheme"));
    };

    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return Err(String::from("invalid relay URL authority"));
    }

    let (host, port, literal_ip): (String, u16, Option<IpAddr>) =
        if let Some(after_open) = authority.strip_prefix('[') {
            let (ipv6_str, tail) = after_open
                .split_once(']')
                .ok_or_else(|| String::from("malformed bracketed IPv6 relay authority"))?;
            let port = if tail.is_empty() {
                default_port
            } else {
                let port_str = tail
                    .strip_prefix(':')
                    .ok_or_else(|| String::from("invalid port separator in IPv6 relay URL"))?;
                let parsed = port_str
                    .parse::<u16>()
                    .map_err(|_| String::from("invalid relay URL port"))?;
                if parsed == 0 {
                    return Err(String::from("relay URL port must be non-zero"));
                }
                parsed
            };
            let v6 = ipv6_str
                .parse::<Ipv6Addr>()
                .map_err(|_| String::from("invalid IPv6 literal in relay URL"))?;
            (ipv6_str.to_owned(), port, Some(IpAddr::V6(v6)))
        } else {
            let (h, port) = if let Some((h, port_str)) = authority.split_once(':') {
                if port_str.contains(':') {
                    return Err(String::from("unexpected colon in relay URL authority"));
                }
                let parsed = port_str
                    .parse::<u16>()
                    .map_err(|_| String::from("invalid relay URL port"))?;
                if parsed == 0 {
                    return Err(String::from("relay URL port must be non-zero"));
                }
                (h, parsed)
            } else {
                (authority, default_port)
            };
            if h.is_empty() {
                return Err(String::from("empty relay URL host"));
            }
            let literal = h.parse::<Ipv4Addr>().ok().map(IpAddr::V4);
            (h.to_owned(), port, literal)
        };

    // Explicit loopback literals (`ws://127.0.0.1:<port>` / `ws://[::1]:<port>`) are ONLY
    // permitted when `allow_loopback_ws` is enabled (local mock relays / explicit local config);
    // all other plaintext `ws://` targets (including public IP literals and DNS hostnames) are
    // rejected unconditionally, and `wss://` URLs NEVER bypass `is_forbidden_relay_ip`.
    if !is_tls {
        if allow_loopback_ws
            && let Some(ip) = literal_ip
            && ip.is_loopback()
        {
            return Ok(RelayDialTarget {
                host,
                port,
                explicit_loopback_ws: Some(SocketAddr::new(ip, port)),
            });
        }
        return Err(String::from("plaintext ws:// relays are forbidden"));
    }
    if let Some(ip) = literal_ip
        && is_forbidden_relay_ip(ip)
    {
        return Err(format!("relay IP {ip} is in a forbidden non-public range"));
    }

    Ok(RelayDialTarget {
        host,
        port,
        explicit_loopback_ws: None,
    })
}

/// Validates EVERY resolved [`SocketAddr`] for a Nostr relay against [`is_forbidden_relay_ip`],
/// preventing DNS-rebinding SSRF attacks (including dual-record public + private responses).
///
/// # Errors
/// Returns a descriptive error string if `addrs` is empty or any resolved IP is forbidden.
pub fn validate_resolved_relay_addrs(
    addrs: &[SocketAddr],
    allow_loopback_only: bool,
) -> Result<Vec<SocketAddr>, String> {
    if addrs.is_empty() {
        return Err(String::from("relay host resolved to zero IP addresses"));
    }
    let mut validated = Vec::with_capacity(addrs.len());
    for &addr in addrs {
        if allow_loopback_only {
            if !addr.ip().is_loopback() {
                return Err(format!(
                    "expected loopback relay IP, got non-loopback {}",
                    addr.ip()
                ));
            }
        } else if is_forbidden_relay_ip(addr.ip()) {
            return Err(format!(
                "relay host resolved to forbidden non-public IP {}",
                addr.ip()
            ));
        }
        if !validated.contains(&addr) {
            validated.push(addr);
        }
    }
    Ok(validated)
}

/// Pre-resolves `raw_url` via DNS (`tokio::net::lookup_host`) and validates EVERY resolved
/// `IpAddr` against [`is_forbidden_relay_ip`] before returning the pinned `SocketAddr` list.
///
/// # Errors
/// Returns a descriptive error string if URL validation, DNS lookup, or IP policy checks fail.
pub async fn resolve_and_validate_relay_addrs(
    raw_url: &str,
    allow_loopback_ws: bool,
) -> Result<Vec<SocketAddr>, String> {
    let target = parse_relay_dial_target(raw_url, allow_loopback_ws)?;
    if let Some(loopback_addr) = target.explicit_loopback_ws {
        return validate_resolved_relay_addrs(&[loopback_addr], true);
    }
    let resolved: Vec<SocketAddr> = lookup_host((target.host.as_str(), target.port))
        .await
        .map_err(|err| format!("DNS resolution failed for '{}': {err}", target.host))?
        .collect();
    validate_resolved_relay_addrs(&resolved, false)
}

/// Interleaves resolved IPv6 and IPv4 relay candidates (Happy Eyeballs style, preserving relative
/// order within each address family and deduplicating) so multiple blackholed `AAAA` records never
/// delay dialing an IPv4 `A` fallback.
#[must_use]
pub fn order_relay_dial_addrs(addrs: &[SocketAddr]) -> Vec<SocketAddr> {
    let mut v6 = Vec::new();
    let mut v4 = Vec::new();
    let first_is_v6 = addrs.first().is_some_and(SocketAddr::is_ipv6);
    for &addr in addrs {
        if addr.is_ipv6() {
            if !v6.contains(&addr) {
                v6.push(addr);
            }
        } else if !v4.contains(&addr) {
            v4.push(addr);
        }
    }
    let mut ordered = Vec::with_capacity(v6.len() + v4.len());
    let (mut primary, mut secondary) = if first_is_v6 {
        (v6.into_iter(), v4.into_iter())
    } else {
        (v4.into_iter(), v6.into_iter())
    };
    loop {
        let a = primary.next();
        let b = secondary.next();
        if let Some(addr) = a {
            ordered.push(addr);
        }
        if let Some(addr) = b {
            ordered.push(addr);
        }
        if a.is_none() && b.is_none() {
            break;
        }
    }
    ordered
}

/// Computes the fair per-address TCP connect timeout across `remaining_addrs` candidates.
///
/// Gives the final candidate the full `remaining` budget, and bounds earlier candidates to
/// `(remaining / remaining_addrs).clamp(min(1.5s, remaining / 2), 4.0s)` so a single blackholed
/// address (e.g. broken IPv6 `AAAA`) never starves subsequent fallback addresses.
#[must_use]
pub fn relay_dial_attempt_timeout(remaining: Duration, remaining_addrs: usize) -> Duration {
    if remaining_addrs <= 1 || remaining.is_zero() {
        return remaining;
    }
    let count = u32::try_from(remaining_addrs).unwrap_or(u32::MAX).max(1);
    let fair_share = remaining / count;
    let min_budget = Duration::from_millis(1_500).min(remaining / 2);
    let max_budget = Duration::from_millis(4_000);
    fair_share.clamp(min_budget, max_budget).min(remaining)
}

async fn connect_relay_candidates_with<F, Fut, T>(
    addrs: &[SocketAddr],
    deadline: Instant,
    mut dial: F,
) -> Result<T, String>
where
    F: FnMut(SocketAddr) -> Fut,
    Fut: std::future::Future<Output = std::io::Result<T>>,
{
    let ordered = order_relay_dial_addrs(addrs);
    if ordered.is_empty() {
        return Err(String::from("connect failed: no relay addresses"));
    }
    let total = ordered.len();
    let mut last_err = String::from("connect failed");
    for (idx, addr) in ordered.into_iter().enumerate() {
        let tcp_rem = deadline.saturating_duration_since(Instant::now());
        if tcp_rem.is_zero() {
            return Err(String::from("connect timed out"));
        }
        let remaining_addrs = total.saturating_sub(idx);
        let attempt_timeout = relay_dial_attempt_timeout(tcp_rem, remaining_addrs);
        match tokio::time::timeout(attempt_timeout, dial(addr)).await {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(err)) => {
                last_err = format!("connect failed: {err}");
            }
            Err(_) => {
                last_err = format!("connect to {addr} timed out");
            }
        }
    }
    Err(last_err)
}

async fn connect_relay_ws(
    url: &str,
    allow_loopback_ws: bool,
    deadline: Instant,
) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>, String> {
    let resolve_rem = deadline.saturating_duration_since(Instant::now());
    if resolve_rem.is_zero() {
        return Err(String::from("connect timed out"));
    }
    let addrs = tokio::time::timeout(
        resolve_rem,
        resolve_and_validate_relay_addrs(url, allow_loopback_ws),
    )
    .await
    .map_err(|_| String::from("connect timed out"))??;

    // Dial directly to the validated SocketAddr(s) so there is zero TOCTOU DNS-rebinding gap,
    // splitting the connect budget across interleaved IPv6/IPv4 addresses, then run TLS/WebSocket
    // upgrade using the original `url` so TLS SNI and HTTP `Host` match.
    let tcp_stream = connect_relay_candidates_with(&addrs, deadline, TcpStream::connect).await?;

    let ws_rem = deadline.saturating_duration_since(Instant::now());
    if ws_rem.is_zero() {
        return Err(String::from("connect timed out"));
    }
    let (ws, _) = tokio::time::timeout(
        ws_rem,
        client_async_tls_with_config(url, tcp_stream, Some(relay_ws_config()), None),
    )
    .await
    .map_err(|_| String::from("connect timed out"))?
    .map_err(|err| format!("connect failed: {err}"))?;
    Ok(ws)
}

fn relay_ws_config() -> WebSocketConfig {
    WebSocketConfig::default()
        .read_buffer_size(MAX_RELAY_FRAME_BYTES)
        .write_buffer_size(MAX_RELAY_FRAME_BYTES)
        .max_message_size(Some(MAX_RELAY_FRAME_BYTES))
        .max_frame_size(Some(MAX_RELAY_FRAME_BYTES))
}

/// Builds the canonical NIP-33 `d` tag for a kind `30721` NAT signaling event:
/// `"<room_code>:<to_peer_hex>"`, preventing multi-peer overwrites when a host signals
/// multiple guests (`2..=10` players) in the same room.
#[must_use]
pub fn nat_signal_d_tag(room_code: &str, to_peer: PeerId) -> String {
    format!("{room_code}:{}", to_peer.to_hex())
}

/// Parameterized replaceable NIP-01 Nostr event kind (`30000..40000`) for public Rusty Warfare
/// lobby announcements, keyed by `["d", room_code]` so compliant relays persist and serve them on `REQ`.
pub const NOSTR_KIND_LOBBY_ANNOUNCEMENT: u16 = NOSTR_KIND_LOBBY_BEACON;

/// Parameterized replaceable NIP-01 Nostr event kind (`30000..40000`) for NAT hole-punching
/// signaling envelopes, keyed by `["d", "<room_code>:<to_peer_hex>"]` so compliant relays persist
/// per-recipient signals and serve them on `REQ`.
pub const NOSTR_KIND_NAT_SIGNAL_ENVELOPE: u16 = NOSTR_KIND_NAT_SIGNAL;

/// Canonical application topic tag (`["t", "rusty-warfare"]`) attached to Nostr events.
pub const NOSTR_APP_TAG: &str = "rusty-warfare";

static EPHEMERAL_KEY_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Ephemeral `secp256k1` BIP-340 Schnorr keypair for accountless Nostr signaling.
#[derive(Clone)]
pub struct NostrKeypair {
    signing_key: SigningKey,
    peer_id: PeerId,
}

impl fmt::Debug for NostrKeypair {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NostrKeypair")
            .field("peer_id", &self.peer_id)
            .finish_non_exhaustive()
    }
}

impl NostrKeypair {
    /// Generates a fresh ephemeral `secp256k1` Schnorr keypair seeded from the OS CSPRNG
    /// (`ring` `SystemRandom` via `rustls` crypto provider) mixed with monotonic/process entropy.
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if OS CSPRNG or key derivation fails.
    pub fn generate_ephemeral() -> Result<Self, NetError> {
        let mut os_entropy = [0_u8; 32];
        shared_ring_crypto_provider()
            .secure_random
            .fill(&mut os_entropy)
            .map_err(|err| NetError::Crypto(format!("OS CSPRNG unavailable: {err:?}")))?;

        let seq = EPHEMERAL_KEY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let now_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0_u128, |d| d.as_nanos());
        let pid = std::process::id();

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rw-nostr-ephemeral-key-v2");
        hasher.update(&os_entropy);
        hasher.update(&seq.to_le_bytes());
        hasher.update(&now_nanos.to_le_bytes());
        hasher.update(&pid.to_le_bytes());
        let seed_bytes = *hasher.finalize().as_bytes();
        Self::from_secret_bytes(seed_bytes)
    }

    /// Constructs a deterministic [`NostrKeypair`] from a `32`-byte secret scalar.
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if `secret` is not a valid non-zero `secp256k1` scalar.
    pub fn from_secret_bytes(secret: [u8; 32]) -> Result<Self, NetError> {
        let signing_key = SigningKey::from_slice(&secret)
            .map_err(|err| NetError::Crypto(format!("invalid secp256k1 secret key: {err}")))?;
        let pk_bytes = signing_key.verifying_key().to_bytes();
        let peer_bytes: [u8; 32] = pk_bytes
            .as_slice()
            .try_into()
            .map_err(|_| NetError::Crypto(String::from("unexpected x-only pubkey length")))?;
        Ok(Self {
            signing_key,
            peer_id: PeerId(peer_bytes),
        })
    }

    /// Returns the `32`-byte x-only public key as a [`PeerId`].
    #[must_use]
    pub const fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    /// Returns the `64`-character lowercase hexadecimal x-only public key.
    #[must_use]
    pub fn pubkey_hex(&self) -> String {
        self.peer_id.to_hex()
    }

    /// Signs a raw `32`-byte NIP-01 event ID using BIP-340 Schnorr (`k256`).
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if signing fails.
    pub fn sign_event_id(&self, event_id: &[u8; 32]) -> Result<[u8; 64], NetError> {
        // Derive deterministic domain-separated auxiliary randomness (BIP-340 compliant).
        let mut aux_hasher = blake3::Hasher::new();
        aux_hasher.update(b"rw-nip01-aux-v1");
        aux_hasher.update(event_id);
        aux_hasher.update(&self.peer_id.0);
        let aux_rand = *aux_hasher.finalize().as_bytes();

        let sig = self
            .signing_key
            .sign_raw(event_id, &aux_rand)
            .map_err(|err| NetError::Crypto(format!("BIP-340 Schnorr sign error: {err}")))?;
        let sig_bytes: [u8; 64] =
            sig.to_bytes().as_slice().try_into().map_err(|_| {
                NetError::Crypto(String::from("unexpected Schnorr signature length"))
            })?;
        Ok(sig_bytes)
    }
}

/// Canonical NIP-01 signed Nostr event JSON object.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NostrEvent {
    /// `64`-char lowercase hex SHA-256 commitment ID.
    pub id: String,
    /// `64`-char lowercase hex `secp256k1` x-only public key.
    pub pubkey: String,
    /// Unix epoch timestamp in seconds.
    pub created_at: u64,
    /// Nostr event kind (e.g. `30720` lobby, `30721` NAT signal).
    pub kind: u16,
    /// Arbitrary NIP-01 string tag arrays.
    pub tags: Vec<Vec<String>>,
    /// UTF-8 event content payload.
    pub content: String,
    /// `128`-char lowercase hex `64`-byte BIP-340 Schnorr signature over `id`.
    pub sig: String,
}

impl NostrEvent {
    /// Computes the exact NIP-01 canonical commitment string:
    /// `[0, "<pubkey>", <created_at>, <kind>, <tags>, "<content>"]`.
    ///
    /// # Errors
    /// Returns [`NetError::Json`] if serialization fails.
    pub fn canonical_commitment(&self) -> Result<String, NetError> {
        let tuple = (
            0_u8,
            &self.pubkey,
            self.created_at,
            self.kind,
            &self.tags,
            &self.content,
        );
        Ok(serde_json::to_string(&tuple)?)
    }

    /// Computes the raw `32`-byte SHA-256 NIP-01 event ID from the canonical commitment.
    ///
    /// # Errors
    /// Returns [`NetError::Json`] if commitment serialization fails.
    pub fn compute_id(&self) -> Result<[u8; 32], NetError> {
        let commitment = self.canonical_commitment()?;
        let digest = Sha256::digest(commitment.as_bytes());
        let id: [u8; 32] = digest
            .as_slice()
            .try_into()
            .map_err(|_| NetError::Crypto(String::from("unexpected SHA-256 output length")))?;
        Ok(id)
    }

    /// Creates and BIP-340 Schnorr signs a new NIP-01 [`NostrEvent`].
    ///
    /// # Errors
    /// Returns [`NetError`] if commitment hashing or Schnorr signing fails.
    pub fn sign_new(
        keypair: &NostrKeypair,
        created_at: u64,
        kind: u16,
        tags: Vec<Vec<String>>,
        content: String,
    ) -> Result<Self, NetError> {
        let mut event = Self {
            id: String::new(),
            pubkey: keypair.pubkey_hex(),
            created_at,
            kind,
            tags,
            content,
            sig: String::new(),
        };
        let id_bytes = event.compute_id()?;
        let sig_bytes = keypair.sign_event_id(&id_bytes)?;
        event.id = hex32(&id_bytes);
        event.sig = hex_encode(&sig_bytes);
        Ok(event)
    }

    /// Verifies both the NIP-01 SHA-256 `id` commitment and the BIP-340 Schnorr signature,
    /// enforcing canonical NIP-01 lowercase hexadecimal encoding for `id`, `pubkey`, and `sig`.
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if any hex field is non-canonical, the ID does not match,
    /// or signature verification fails.
    pub fn verify(&self) -> Result<(), NetError> {
        if self.tags.len() > MAX_NOSTR_EVENT_TAGS {
            return Err(NetError::InvalidFrame(format!(
                "NIP-01 event tag count {} exceeds MAX_NOSTR_EVENT_TAGS ({MAX_NOSTR_EVENT_TAGS})",
                self.tags.len()
            )));
        }
        for tag in &self.tags {
            if tag.len() > MAX_NOSTR_TAG_ELEMENTS {
                return Err(NetError::InvalidFrame(format!(
                    "NIP-01 event tag element count {} exceeds MAX_NOSTR_TAG_ELEMENTS ({MAX_NOSTR_TAG_ELEMENTS})",
                    tag.len()
                )));
            }
        }
        if !is_canonical_lowercase_hex(&self.id, 64) {
            return Err(NetError::Crypto(String::from(
                "NIP-01 event id must be canonical 64-char lowercase hex",
            )));
        }
        if !is_canonical_lowercase_hex(&self.pubkey, 64) {
            return Err(NetError::Crypto(String::from(
                "NIP-01 pubkey must be canonical 64-char lowercase hex",
            )));
        }
        if !is_canonical_lowercase_hex(&self.sig, 128) {
            return Err(NetError::Crypto(String::from(
                "NIP-01 signature must be canonical 128-char lowercase hex",
            )));
        }

        let expected_id = self.compute_id()?;
        if self.id != hex32(&expected_id) {
            return Err(NetError::Crypto(String::from(
                "NIP-01 event id does not match SHA-256 commitment",
            )));
        }

        let pubkey_bytes = hex_decode_32(&self.pubkey)?;
        let verifying_key = VerifyingKey::from_slice(&pubkey_bytes)
            .map_err(|err| NetError::Crypto(format!("invalid Nostr pubkey: {err}")))?;

        let sig_bytes = hex_decode_64(&self.sig)?;
        let signature = Signature::try_from(sig_bytes.as_slice())
            .map_err(|err| NetError::Crypto(format!("invalid Schnorr signature bytes: {err}")))?;

        verifying_key
            .verify_raw(&expected_id, &signature)
            .map_err(|err| NetError::Crypto(format!("Schnorr verification failed: {err}")))?;

        Ok(())
    }
}

fn is_canonical_lowercase_hex(input: &str, expected_len: usize) -> bool {
    input.len() == expected_len
        && input
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Signs a kind `30720` parameterized replaceable public lobby announcement [`NostrEvent`]
/// with canonical `["d", room_code]` and `["fog", "none"|"regular"|"los"]` tags.
///
/// # Errors
/// Returns [`NetError`] if JSON encoding or Schnorr signing fails.
pub fn sign_lobby_announcement(
    keypair: &NostrKeypair,
    announcement: &LobbyAnnouncement,
    created_at: u64,
) -> Result<NostrEvent, NetError> {
    let tags = vec![
        vec![String::from("t"), String::from(NOSTR_APP_TAG)],
        vec![String::from("d"), announcement.room_code.clone()],
        vec![
            String::from("fog"),
            String::from(announcement.fog_mode.as_str()),
        ],
        vec![String::from("rw-mod"), hex32(&announcement.mod_bundle_hash)],
        vec![String::from("rw-map"), hex32(&announcement.map_hash)],
    ];
    let content = serde_json::to_string(announcement)?;
    NostrEvent::sign_new(
        keypair,
        created_at,
        NOSTR_KIND_LOBBY_ANNOUNCEMENT,
        tags,
        content,
    )
}

fn validate_lobby_fog_tag(tags: &[Vec<String>], expected: FogMode) -> Result<(), NetError> {
    let Some(fog_tag) = single_exact_pair_tag_value(tags, "fog")? else {
        return Err(NetError::InvalidFrame(String::from(
            "kind 30720 lobby announcement missing required fog tag",
        )));
    };
    let parsed_fog = match fog_tag {
        "none" => FogMode::None,
        "regular" => FogMode::Regular,
        "los" => FogMode::Los,
        other => {
            return Err(NetError::InvalidFrame(format!(
                "kind 30720 lobby announcement has invalid fog tag '{other}' (expected 'none', 'regular', or 'los')"
            )));
        }
    };
    if parsed_fog != expected {
        return Err(NetError::InvalidFrame(format!(
            "lobby event fog tag '{fog_tag}' does not match signed fog_mode '{}'",
            expected.as_str()
        )));
    }
    Ok(())
}

/// Verifies and decodes a kind `30720` lobby announcement [`NostrEvent`], enforcing cryptographic
/// signer binding (`announcement.host_peer == event.pubkey`), mandatory `d` and `fog` tags,
/// `+/-300s` timestamp skew bounds, `timestamp_unix_s` consistency, and embedded `ticket_rw1`
/// cross-verification (`host_peer`, `room_code`, `map_hash`, `mod_bundle_hash`).
///
/// # Errors
/// Returns [`NetError`] if Schnorr verification fails, event kind is wrong, required tags are
/// missing or inconsistent, timestamp skew or `ticket_rw1` fields disagree with the signed
/// payload, `host_peer` does not match the event signer pubkey, or JSON is invalid.
pub fn parse_lobby_announcement(event: &NostrEvent) -> Result<LobbyAnnouncement, NetError> {
    event.verify()?;
    if event.kind != NOSTR_KIND_LOBBY_ANNOUNCEMENT {
        return Err(NetError::InvalidFrame(format!(
            "unexpected Nostr lobby event kind {}",
            event.kind
        )));
    }
    let now = unix_timestamp_secs();
    if now > 0 && event.created_at.abs_diff(now) > MAX_NOSTR_TIMESTAMP_SKEW_SECS {
        return Err(NetError::InvalidFrame(format!(
            "lobby event created_at {} outside +/-{MAX_NOSTR_TIMESTAMP_SKEW_SECS}s skew window around {now}",
            event.created_at
        )));
    }
    let announcement: LobbyAnnouncement = serde_json::from_str(&event.content)?;
    if announcement.timestamp_unix_s == 0
        || announcement.timestamp_unix_s.abs_diff(event.created_at) > MAX_NOSTR_TIMESTAMP_SKEW_SECS
        || (now > 0 && announcement.timestamp_unix_s.abs_diff(now) > MAX_NOSTR_TIMESTAMP_SKEW_SECS)
    {
        return Err(NetError::InvalidFrame(format!(
            "lobby announcement timestamp_unix_s {} inconsistent with event created_at {}",
            announcement.timestamp_unix_s, event.created_at
        )));
    }
    if announcement.host_peer.to_hex() != event.pubkey {
        return Err(NetError::Crypto(String::from(
            "lobby announcement host_peer does not match Nostr event signer pubkey",
        )));
    }
    let Some(d_tag) = single_tag_value(&event.tags, "d")? else {
        return Err(NetError::InvalidFrame(String::from(
            "kind 30720 lobby announcement missing required d-tag",
        )));
    };
    if d_tag != announcement.room_code {
        return Err(NetError::InvalidFrame(format!(
            "lobby event d-tag '{d_tag}' does not match room_code '{}'",
            announcement.room_code
        )));
    }
    validate_lobby_fog_tag(&event.tags, announcement.fog_mode)?;
    if let Some(mod_tag) = single_tag_value(&event.tags, "rw-mod")?
        && mod_tag != hex32(&announcement.mod_bundle_hash)
    {
        return Err(NetError::InvalidFrame(String::from(
            "lobby event rw-mod tag does not match signed mod_bundle_hash",
        )));
    }
    if let Some(map_tag) = single_tag_value(&event.tags, "rw-map")?
        && map_tag != hex32(&announcement.map_hash)
    {
        return Err(NetError::InvalidFrame(String::from(
            "lobby event rw-map tag does not match signed map_hash",
        )));
    }
    if announcement.ticket_rw1.len() > MAX_TICKET_RW1_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "lobby announcement ticket_rw1 {} bytes exceeds MAX_TICKET_RW1_BYTES ({MAX_TICKET_RW1_BYTES})",
            announcement.ticket_rw1.len()
        )));
    }
    let ticket = RoomTicket::decode_rw1(&announcement.ticket_rw1).map_err(|err| {
        NetError::InvalidFrame(format!("lobby announcement has invalid ticket_rw1: {err}"))
    })?;
    if ticket.host_peer != announcement.host_peer {
        return Err(NetError::Crypto(String::from(
            "lobby ticket_rw1 host_peer does not match announcement host_peer",
        )));
    }
    if ticket.room_code != announcement.room_code {
        return Err(NetError::InvalidFrame(format!(
            "lobby ticket_rw1 room_code '{}' does not match announcement room_code '{}'",
            ticket.room_code, announcement.room_code
        )));
    }
    if ticket.map_hash != announcement.map_hash {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&announcement.map_hash),
            actual: hex32(&ticket.map_hash),
        });
    }
    if ticket.mod_registry_hash != announcement.mod_bundle_hash {
        return Err(NetError::ModRegistryMismatch {
            diff: format!(
                "lobby ticket_rw1 mod_registry_hash {} does not match announcement mod_bundle_hash {}",
                hex32(&ticket.mod_registry_hash),
                hex32(&announcement.mod_bundle_hash)
            ),
        });
    }
    if ticket.mode == P2pMode::LanDiscovery {
        return Err(NetError::InvalidFrame(String::from(
            "Nostr lobby announcement ticket_rw1 must not use LanDiscovery mode",
        )));
    }
    validate_lobby_announcement(&announcement, &ticket, true, "Nostr lobby announcement")?;
    Ok(announcement)
}

/// Signs a kind `30721` parameterized replaceable NAT hole-punching signaling [`NostrEvent`]
/// with per-recipient `["d", "<room_code>:<to_peer_hex>"]` tag so signaling multiple guests
/// in the same room never collides on NIP-33 relays.
///
/// # Errors
/// Returns [`NetError`] if JSON encoding or Schnorr signing fails.
pub fn sign_nat_signal(
    keypair: &NostrKeypair,
    signal: &NatSignalEnvelope,
) -> Result<NostrEvent, NetError> {
    let tags = vec![
        vec![String::from("t"), String::from(NOSTR_APP_TAG)],
        vec![
            String::from("d"),
            nat_signal_d_tag(&signal.room_code, signal.to_peer),
        ],
        vec![String::from("p"), signal.to_peer.to_hex()],
    ];
    let mut normalized;
    let (target_sig, created_at) = if signal.timestamp_unix_s == 0 {
        let now = unix_timestamp_secs();
        normalized = signal.clone();
        normalized.timestamp_unix_s = now;
        (&normalized, now)
    } else {
        (signal, signal.timestamp_unix_s)
    };
    let content = serde_json::to_string(target_sig)?;
    NostrEvent::sign_new(
        keypair,
        created_at,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        tags,
        content,
    )
}

/// Verifies and decodes a kind `30721` NAT signaling [`NostrEvent`], enforcing signer binding
/// (`from_peer == event.pubkey`) and mandatory `d` (`<room_code>:<to_peer_hex>`) and `p` tag
/// consistency with the signed JSON payload.
///
/// # Errors
/// Returns [`NetError`] if Schnorr verification fails, event kind is wrong, required tags are
/// missing or disagree with signed JSON fields, or JSON is invalid.
pub fn parse_nat_signal(event: &NostrEvent) -> Result<NatSignalEnvelope, NetError> {
    event.verify()?;
    if event.kind != NOSTR_KIND_NAT_SIGNAL_ENVELOPE {
        return Err(NetError::InvalidFrame(format!(
            "unexpected Nostr NAT signal event kind {}",
            event.kind
        )));
    }
    let now = unix_timestamp_secs();
    if now > 0 && event.created_at.abs_diff(now) > MAX_NOSTR_TIMESTAMP_SKEW_SECS {
        return Err(NetError::InvalidFrame(format!(
            "NAT signal created_at {} outside +/-{MAX_NOSTR_TIMESTAMP_SKEW_SECS}s skew window around {now}",
            event.created_at
        )));
    }
    let signal: NatSignalEnvelope = serde_json::from_str(&event.content)?;
    if signal.timestamp_unix_s == 0
        || signal.timestamp_unix_s.abs_diff(event.created_at) > MAX_NOSTR_TIMESTAMP_SKEW_SECS
        || (now > 0 && signal.timestamp_unix_s.abs_diff(now) > MAX_NOSTR_TIMESTAMP_SKEW_SECS)
    {
        return Err(NetError::InvalidFrame(format!(
            "NAT signal timestamp_unix_s {} inconsistent with event created_at {}",
            signal.timestamp_unix_s, event.created_at
        )));
    }
    if signal.from_peer.to_hex() != event.pubkey {
        return Err(NetError::Crypto(String::from(
            "NAT signal from_peer does not match Nostr event signer pubkey",
        )));
    }
    if signal.room_code.is_empty()
        || signal.room_code.len() > MAX_ROOM_CODE_BYTES
        || signal.room_code.chars().any(char::is_control)
    {
        return Err(NetError::InvalidFrame(format!(
            "NAT signal room_code length {} out of bounds (1..={MAX_ROOM_CODE_BYTES})",
            signal.room_code.len()
        )));
    }
    if signal.endpoints.len() > MAX_NAT_SIGNAL_ENDPOINTS {
        return Err(NetError::InvalidFrame(format!(
            "NAT signal endpoint count {} exceeds MAX_NAT_SIGNAL_ENDPOINTS ({MAX_NAT_SIGNAL_ENDPOINTS})",
            signal.endpoints.len()
        )));
    }
    for ep in &signal.endpoints {
        let _ = validate_peer_endpoint_addr(ep, true, "NAT signal")?;
    }
    let expected_p = signal.to_peer.to_hex();
    let Some(p_tag) = single_tag_value(&event.tags, "p")? else {
        return Err(NetError::InvalidFrame(String::from(
            "kind 30721 NAT signal missing required p-tag",
        )));
    };
    if p_tag != expected_p {
        return Err(NetError::InvalidFrame(String::from(
            "NAT signal p-tag does not match signed to_peer",
        )));
    }
    let expected_d = nat_signal_d_tag(&signal.room_code, signal.to_peer);
    let Some(d_tag) = single_tag_value(&event.tags, "d")? else {
        return Err(NetError::InvalidFrame(String::from(
            "kind 30721 NAT signal missing required d-tag",
        )));
    };
    if d_tag != expected_d {
        return Err(NetError::InvalidFrame(format!(
            "NAT signal d-tag '{d_tag}' does not match expected '{expected_d}'"
        )));
    }
    Ok(signal)
}

fn single_tag_value<'a>(tags: &'a [Vec<String>], name: &str) -> Result<Option<&'a str>, NetError> {
    let mut found: Option<&'a str> = None;
    for tag in tags {
        if tag.first().is_some_and(|k| k == name) {
            let Some(val) = tag.get(1).map(String::as_str) else {
                return Err(NetError::InvalidFrame(format!(
                    "Nostr event '{name}' tag is missing required value element"
                )));
            };
            if found.is_some() {
                return Err(NetError::InvalidFrame(format!(
                    "Nostr event contains duplicate '{name}' tags"
                )));
            }
            found = Some(val);
        }
    }
    Ok(found)
}

fn single_exact_pair_tag_value<'a>(
    tags: &'a [Vec<String>],
    name: &str,
) -> Result<Option<&'a str>, NetError> {
    let mut found: Option<&'a str> = None;
    for tag in tags {
        if tag.first().is_some_and(|k| k == name) {
            if tag.len() != 2 {
                return Err(NetError::InvalidFrame(format!(
                    "Nostr event '{name}' tag must have exactly 2 elements (got {})",
                    tag.len()
                )));
            }
            if found.is_some() {
                return Err(NetError::InvalidFrame(format!(
                    "Nostr event contains duplicate '{name}' tags"
                )));
            }
            found = Some(tag[1].as_str());
        }
    }
    Ok(found)
}

fn has_tag_value(tags: &[Vec<String>], name: &str, allowed: &[String]) -> bool {
    tags.iter().any(|t| {
        t.first().is_some_and(|k| k == name)
            && t.get(1)
                .is_some_and(|v| allowed.iter().any(|want| want == v))
    })
}

/// Reads configured public Nostr relays from `RW_NOSTR_RELAYS` (capped at [`MAX_POOL_RELAYS`]),
/// falling back to [`DEFAULT_NOSTR_RELAYS`].
#[must_use]
pub fn relays_from_env() -> Vec<String> {
    if let Ok(raw) = std::env::var("RW_NOSTR_RELAYS") {
        let parsed: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .take(MAX_POOL_RELAYS)
            .map(ToOwned::to_owned)
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    DEFAULT_NOSTR_RELAYS
        .iter()
        .take(MAX_POOL_RELAYS)
        .map(|s| (*s).to_owned())
        .collect()
}

/// NIP-01 subscription filter sent inside `["REQ", <sub_id>, <filter>]`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct NostrFilter {
    /// Event kinds to match.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub kinds: Vec<u16>,
    /// Optional `#t` topic tag values.
    #[serde(rename = "#t", skip_serializing_if = "Vec::is_empty", default)]
    pub tag_t: Vec<String>,
    /// Optional `#d` room code tag values.
    #[serde(rename = "#d", skip_serializing_if = "Vec::is_empty", default)]
    pub tag_d: Vec<String>,
    /// Optional `#p` recipient pubkey hex values.
    #[serde(rename = "#p", skip_serializing_if = "Vec::is_empty", default)]
    pub tag_p: Vec<String>,
    /// Optional minimum Unix timestamp (inclusive).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub since: Option<u64>,
    /// Optional maximum number of events to return.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub limit: Option<u32>,
}

impl NostrFilter {
    /// Filter matching active Rusty Warfare lobby announcements (kind `30720`).
    #[must_use]
    pub fn lobbies(since_unix_s: Option<u64>, room_code: Option<&str>) -> Self {
        Self {
            kinds: vec![NOSTR_KIND_LOBBY_ANNOUNCEMENT],
            tag_t: vec![String::from(NOSTR_APP_TAG)],
            tag_d: room_code.map_or_else(Vec::new, |rc| vec![rc.to_owned()]),
            tag_p: Vec::new(),
            since: since_unix_s,
            limit: Some(64),
        }
    }

    /// Filter matching NAT signaling envelopes (kind `30721`) addressed to `recipient`.
    #[must_use]
    pub fn nat_signals_for(recipient: PeerId, room_code: &str, since_unix_s: Option<u64>) -> Self {
        Self {
            kinds: vec![NOSTR_KIND_NAT_SIGNAL_ENVELOPE],
            tag_t: vec![String::from(NOSTR_APP_TAG)],
            tag_d: vec![nat_signal_d_tag(room_code, recipient)],
            tag_p: vec![recipient.to_hex()],
            since: since_unix_s,
            limit: Some(64),
        }
    }

    /// Client-side enforcement of every NIP-01 filter predicate so malicious relays ignoring
    /// subscription filters cannot inject unrelated events from other rooms/peers/sessions.
    #[must_use]
    pub fn matches_event(&self, event: &NostrEvent) -> bool {
        if !self.kinds.is_empty() && !self.kinds.contains(&event.kind) {
            return false;
        }
        if let Some(min_ts) = self.since
            && event.created_at < min_ts
        {
            return false;
        }
        let now = unix_timestamp_secs();
        if now > 0 && event.created_at > now.saturating_add(MAX_NOSTR_TIMESTAMP_SKEW_SECS) {
            return false;
        }
        if !self.tag_t.is_empty() && !has_tag_value(&event.tags, "t", &self.tag_t) {
            return false;
        }
        if !self.tag_d.is_empty() && !has_tag_value(&event.tags, "d", &self.tag_d) {
            return false;
        }
        if !self.tag_p.is_empty() && !has_tag_value(&event.tags, "p", &self.tag_p) {
            return false;
        }
        true
    }
}

/// Decoded relay-to-client NIP-01 message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NostrRelayMessage {
    /// `["EVENT", sub_id, event]`
    Event {
        /// Subscription ID.
        sub_id: String,
        /// Received Nostr event.
        event: Box<NostrEvent>,
    },
    /// `["OK", event_id, accepted, message]`
    Ok {
        /// Event ID acknowledged.
        event_id: String,
        /// `true` if relay accepted the event.
        accepted: bool,
        /// Human-readable relay notice.
        message: String,
    },
    /// `["EOSE", sub_id]`
    Eose {
        /// Subscription ID that completed stored-event replay.
        sub_id: String,
    },
    /// `["NOTICE", message]`
    Notice {
        /// Human-readable relay notice.
        message: String,
    },
    /// `["CLOSED", sub_id, message]`
    Closed {
        /// Subscription ID closed by the relay.
        sub_id: String,
        /// Reason reported by relay.
        message: String,
    },
}

/// Encodes a NIP-01 client `["EVENT", <event>]` WebSocket message.
///
/// # Errors
/// Returns [`NetError::Json`] if serialization fails.
pub fn format_event_message(event: &NostrEvent) -> Result<String, NetError> {
    Ok(serde_json::to_string(&json!(["EVENT", event]))?)
}

/// Encodes a NIP-01 client `["REQ", <sub_id>, <filter>]` WebSocket message.
///
/// # Errors
/// Returns [`NetError::Json`] if serialization fails.
pub fn format_req_message(sub_id: &str, filter: &NostrFilter) -> Result<String, NetError> {
    Ok(serde_json::to_string(&json!(["REQ", sub_id, filter]))?)
}

/// Encodes a NIP-01 client `["CLOSE", <sub_id>]` WebSocket message.
///
/// # Errors
/// Returns [`NetError::Json`] if serialization fails.
pub fn format_close_message(sub_id: &str) -> Result<String, NetError> {
    Ok(serde_json::to_string(&json!(["CLOSE", sub_id]))?)
}

/// Parses a NIP-01 relay-to-client JSON text frame (bounded by `MAX_RELAY_FRAME_BYTES`).
///
/// # Errors
/// Returns [`NetError::InvalidFrame`] or [`NetError::Json`] on oversized or malformed payloads.
pub fn parse_relay_message(raw: &str) -> Result<NostrRelayMessage, NetError> {
    if raw.len() > MAX_RELAY_FRAME_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "NIP-01 relay frame {} bytes exceeds MAX_RELAY_FRAME_BYTES ({MAX_RELAY_FRAME_BYTES})",
            raw.len()
        )));
    }
    let val: Value = serde_json::from_str(raw)?;
    let arr = val
        .as_array()
        .ok_or_else(|| NetError::InvalidFrame(String::from("NIP-01 message must be JSON array")))?;
    let kind = arr
        .first()
        .and_then(Value::as_str)
        .ok_or_else(|| NetError::InvalidFrame(String::from("missing NIP-01 message type")))?;

    match kind {
        "EVENT" => {
            let sub_id = arr
                .get(1)
                .and_then(Value::as_str)
                .ok_or_else(|| NetError::InvalidFrame(String::from("EVENT missing sub_id")))?
                .to_owned();
            let ev_val = arr
                .get(2)
                .cloned()
                .ok_or_else(|| NetError::InvalidFrame(String::from("EVENT missing payload")))?;
            let event: NostrEvent = serde_json::from_value(ev_val)?;
            Ok(NostrRelayMessage::Event {
                sub_id,
                event: Box::new(event),
            })
        }
        "OK" => {
            let event_id = arr
                .get(1)
                .and_then(Value::as_str)
                .ok_or_else(|| NetError::InvalidFrame(String::from("OK missing event_id")))?
                .to_owned();
            let accepted = arr
                .get(2)
                .and_then(Value::as_bool)
                .ok_or_else(|| NetError::InvalidFrame(String::from("OK missing accepted bool")))?;
            let message = match arr.get(3) {
                Some(v) => v
                    .as_str()
                    .ok_or_else(|| {
                        NetError::InvalidFrame(String::from("OK message must be string"))
                    })?
                    .to_owned(),
                None => String::new(),
            };
            Ok(NostrRelayMessage::Ok {
                event_id,
                accepted,
                message,
            })
        }
        "EOSE" => {
            let sub_id = arr
                .get(1)
                .and_then(Value::as_str)
                .ok_or_else(|| NetError::InvalidFrame(String::from("EOSE missing sub_id")))?
                .to_owned();
            Ok(NostrRelayMessage::Eose { sub_id })
        }
        "NOTICE" => {
            let message = arr
                .get(1)
                .and_then(Value::as_str)
                .ok_or_else(|| NetError::InvalidFrame(String::from("NOTICE missing message")))?
                .to_owned();
            Ok(NostrRelayMessage::Notice { message })
        }
        "CLOSED" => {
            let sub_id = arr
                .get(1)
                .and_then(Value::as_str)
                .ok_or_else(|| NetError::InvalidFrame(String::from("CLOSED missing sub_id")))?
                .to_owned();
            let message = match arr.get(2) {
                Some(v) => v
                    .as_str()
                    .ok_or_else(|| {
                        NetError::InvalidFrame(String::from("CLOSED message must be string"))
                    })?
                    .to_owned(),
                None => String::new(),
            };
            Ok(NostrRelayMessage::Closed { sub_id, message })
        }
        other => Err(NetError::InvalidFrame(format!(
            "unrecognized NIP-01 relay message type '{other}'"
        ))),
    }
}

/// Summary of publishing a [`NostrEvent`] across configured public relays.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PublishReport {
    /// Relay URLs that accepted the event.
    pub succeeded_relays: Vec<String>,
    /// Relay URLs that were unreachable or rejected the event, paired with error messages.
    pub failed_relays: Vec<(String, String)>,
}

impl PublishReport {
    /// Returns `true` if at least one relay accepted the event.
    #[must_use]
    pub const fn any_succeeded(&self) -> bool {
        !self.succeeded_relays.is_empty()
    }
}

/// Summary of querying events from configured public relays.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FetchReport {
    /// Deduplicated, Schnorr-verified events received across all reachable relays.
    pub events: Vec<NostrEvent>,
    /// Relays that responded cleanly.
    pub reachable_relays: Vec<String>,
    /// Relays that failed to connect or timed out (offline-safe).
    pub failed_relays: Vec<(String, String)>,
}

/// Pure-Rust async WebSocket client pool for serverless Nostr public relays.
#[derive(Clone, Debug)]
pub struct NostrRelayPool {
    relays: Vec<String>,
    /// Permits explicit `ws://127.0.0.1:<port>` / `ws://[::1]:<port>` literals (for local
    /// mock-relay tests or explicit local config) while ALWAYS rejecting DNS-resolved non-public
    /// IPs (including loopback/private/link-local/metadata via `*.nip.io` DNS rebinding).
    allow_loopback_ws: bool,
}

impl NostrRelayPool {
    /// Creates a relay pool from explicit WebSocket URLs (`ws://` or `wss://`).
    #[must_use]
    pub const fn new(relays: Vec<String>) -> Self {
        Self {
            relays,
            allow_loopback_ws: true,
        }
    }

    /// Configures whether explicit `ws://127.0.0.1` / `ws://[::1]` literals are permitted.
    ///
    /// DNS-resolved private/loopback/link-local/metadata IPs are ALWAYS rejected regardless of
    /// this setting.
    #[must_use]
    pub const fn with_allow_loopback(mut self, allow: bool) -> Self {
        self.allow_loopback_ws = allow;
        self
    }

    /// Creates a relay pool from untrusted ticket relay URLs after filtering through
    /// [`sanitize_ticket_relays`] (public `wss://` only, capped at [`MAX_TICKET_NOSTR_RELAYS`],
    /// and strictly disallowing loopback literals).
    #[must_use]
    pub fn from_ticket_relays<S: AsRef<str>>(relays: &[S]) -> Self {
        Self {
            relays: sanitize_ticket_relays(relays),
            allow_loopback_ws: false,
        }
    }

    /// Creates a relay pool configured from `RW_NOSTR_RELAYS` or [`DEFAULT_NOSTR_RELAYS`]
    /// with loopback plaintext `ws://` disabled by default (secure-by-default for env config).
    #[must_use]
    pub fn from_env() -> Self {
        Self::new(relays_from_env()).with_allow_loopback(false)
    }

    /// Returns the configured relay URLs.
    #[must_use]
    pub fn relays(&self) -> &[String] {
        &self.relays
    }

    /// Publishes a signed [`NostrEvent`] to all configured relays concurrently (up to
    /// [`MAX_POOL_RELAYS`]) with graceful offline handling (worst-case wall time is `timeout`,
    /// not `relays.len() * timeout`).
    ///
    /// Unreachable relays are recorded in [`PublishReport::failed_relays`] without failing
    /// the whole call so LAN and Direct Ticket workflows continue seamlessly offline.
    pub async fn publish_event(&self, event: &NostrEvent, timeout: Duration) -> PublishReport {
        ensure_rustls_provider();
        let mut report = PublishReport::default();
        let wire_msg = match format_event_message(event) {
            Ok(msg) => msg,
            Err(err) => {
                tracing::warn!(%err, "failed to encode Nostr EVENT wire message");
                for url in self.relays.iter().take(MAX_POOL_RELAYS) {
                    report
                        .failed_relays
                        .push((url.clone(), format!("encode failed: {err}")));
                }
                return report;
            }
        };

        let allow_loopback = self.allow_loopback_ws;
        let futs = self.relays.iter().take(MAX_POOL_RELAYS).map(|url| async {
            let res =
                publish_to_single_relay(url, &wire_msg, &event.id, allow_loopback, timeout).await;
            (url.clone(), res)
        });
        for (url, res) in join_all(futs).await {
            match res {
                Ok(()) => report.succeeded_relays.push(url),
                Err(reason) => report.failed_relays.push((url, reason)),
            }
        }
        report
    }

    /// Subscribes and fetches matching events across all configured relays concurrently (up to
    /// [`MAX_POOL_RELAYS`]) until `EOSE` or `timeout` (worst-case wall time is `timeout`, not
    /// `relays.len() * timeout`).
    ///
    /// Every received event is verified via [`NostrFilter::matches_event`] and [`NostrEvent::verify`]
    /// inline before buffering; NIP-33 parameterized replaceable events (both kind `30720` lobbies
    /// and kind `30721` NAT signals) are deduplicated by `(kind, pubkey, d_tag)` keeping the newest.
    pub async fn fetch_events(&self, filter: &NostrFilter, timeout: Duration) -> FetchReport {
        ensure_rustls_provider();
        let mut report = FetchReport::default();
        let sub_id = format!("rw-sub-{}", unix_timestamp_secs());
        let req_msg = match format_req_message(&sub_id, filter) {
            Ok(msg) => msg,
            Err(err) => {
                tracing::warn!(%err, "failed to encode Nostr REQ wire message");
                for url in self.relays.iter().take(MAX_POOL_RELAYS) {
                    report
                        .failed_relays
                        .push((url.clone(), format!("encode failed: {err}")));
                }
                return report;
            }
        };
        let close_msg = format_close_message(&sub_id).unwrap_or_default();

        let allow_loopback = self.allow_loopback_ws;
        let futs = self.relays.iter().take(MAX_POOL_RELAYS).map(|url| async {
            let res = fetch_from_single_relay(
                url,
                &sub_id,
                &req_msg,
                &close_msg,
                filter,
                allow_loopback,
                timeout,
            )
            .await;
            (url.clone(), res)
        });
        let mut dedup: BTreeMap<String, NostrEvent> = BTreeMap::new();
        let mut nip33_events: BTreeMap<(u16, String, String), NostrEvent> = BTreeMap::new();
        for (url, res) in join_all(futs).await {
            match res {
                Ok(events) => {
                    report.reachable_relays.push(url);
                    for ev in events {
                        let is_valid_nip33 = (ev.kind == NOSTR_KIND_LOBBY_ANNOUNCEMENT
                            && parse_lobby_announcement(&ev).is_ok())
                            || (ev.kind == NOSTR_KIND_NAT_SIGNAL_ENVELOPE
                                && parse_nat_signal(&ev).is_ok());
                        if is_valid_nip33 && let Ok(Some(d_tag)) = single_tag_value(&ev.tags, "d") {
                            let key = (ev.kind, ev.pubkey.to_ascii_lowercase(), d_tag.to_owned());
                            let ev_id_lc = ev.id.to_ascii_lowercase();
                            let replace = nip33_events.get(&key).is_none_or(|existing| {
                                ev.created_at > existing.created_at
                                    || (ev.created_at == existing.created_at
                                        && ev_id_lc < existing.id.to_ascii_lowercase())
                            });
                            if replace {
                                nip33_events.insert(key, ev);
                            }
                        } else {
                            dedup.entry(ev.id.to_ascii_lowercase()).or_insert(ev);
                        }
                    }
                }
                Err(reason) => report.failed_relays.push((url, reason)),
            }
        }
        let mut events: Vec<NostrEvent> = dedup.into_values().collect();
        events.extend(nip33_events.into_values());
        report.events = events;
        report
    }

    /// Signs and publishes a [`LobbyAnnouncement`] (kind `30720`) to the relay pool.
    ///
    /// # Errors
    /// Returns [`NetError`] only if local event signing fails; relay failures are returned
    /// inside [`PublishReport`].
    pub async fn publish_lobby(
        &self,
        keypair: &NostrKeypair,
        announcement: &LobbyAnnouncement,
        timeout: Duration,
    ) -> Result<(NostrEvent, PublishReport), NetError> {
        let mut normalized;
        let (target_ann, now) = if announcement.timestamp_unix_s == 0 {
            let ts = unix_timestamp_secs();
            normalized = announcement.clone();
            normalized.timestamp_unix_s = ts;
            (&normalized, ts)
        } else {
            (announcement, announcement.timestamp_unix_s)
        };
        let event = sign_lobby_announcement(keypair, target_ann, now)?;
        let report = self.publish_event(&event, timeout).await;
        Ok((event, report))
    }

    /// Queries active public Rusty Warfare lobbies from configured Nostr relays, enforcing
    /// room code, timestamp, signature, and tag-to-payload consistency client-side and
    /// deduplicating by NIP-33 `(host_peer, room_code)` keeping the newest `created_at`.
    pub async fn discover_lobbies(
        &self,
        since_unix_s: Option<u64>,
        room_code: Option<&str>,
        timeout: Duration,
    ) -> Vec<LobbyAnnouncement> {
        let filter = NostrFilter::lobbies(since_unix_s, room_code);
        let report = self.fetch_events(&filter, timeout).await;
        let mut by_lobby: BTreeMap<(PeerId, String), (u64, String, LobbyAnnouncement)> =
            BTreeMap::new();
        for ev in &report.events {
            if since_unix_s.is_some_and(|min| ev.created_at < min) {
                continue;
            }
            let Ok(ann) = parse_lobby_announcement(ev) else {
                continue;
            };
            if room_code.is_some_and(|rc| ann.room_code != rc) {
                continue;
            }
            let key = (ann.host_peer, ann.room_code.clone());
            let replace = by_lobby.get(&key).is_none_or(|(prev_ts, prev_id, _)| {
                ev.created_at > *prev_ts
                    || (ev.created_at == *prev_ts && ev.id.as_str() < prev_id.as_str())
            });
            if replace {
                by_lobby.insert(key, (ev.created_at, ev.id.clone(), ann));
            }
        }
        by_lobby.into_values().map(|(_, _, ann)| ann).collect()
    }

    /// Signs and publishes a [`NatSignalEnvelope`] (kind `30721`) to the relay pool.
    ///
    /// # Errors
    /// Returns [`NetError`] only if local event signing fails.
    pub async fn send_nat_signal(
        &self,
        keypair: &NostrKeypair,
        signal: &NatSignalEnvelope,
        timeout: Duration,
    ) -> Result<(NostrEvent, PublishReport), NetError> {
        let event = sign_nat_signal(keypair, signal)?;
        let report = self.publish_event(&event, timeout).await;
        Ok((event, report))
    }

    /// Polls NAT signaling envelopes (kind `30721`) addressed to `recipient` for `room_code`,
    /// enforcing recipient, room code, timestamp, and tag consistency client-side and
    /// deduplicating by NIP-33 `(from_peer, room_code, to_peer)` keeping the newest `created_at`.
    pub async fn poll_nat_signals(
        &self,
        recipient: PeerId,
        room_code: &str,
        since_unix_s: Option<u64>,
        timeout: Duration,
    ) -> Vec<NatSignalEnvelope> {
        let filter = NostrFilter::nat_signals_for(recipient, room_code, since_unix_s);
        let report = self.fetch_events(&filter, timeout).await;
        let mut by_sender: BTreeMap<(PeerId, String, PeerId), (u64, String, NatSignalEnvelope)> =
            BTreeMap::new();
        for ev in &report.events {
            if since_unix_s.is_some_and(|min| ev.created_at < min) {
                continue;
            }
            let Ok(sig) = parse_nat_signal(ev) else {
                continue;
            };
            if sig.to_peer != recipient || sig.room_code != room_code {
                continue;
            }
            let key = (sig.from_peer, sig.room_code.clone(), sig.to_peer);
            let replace = by_sender.get(&key).is_none_or(|(prev_ts, prev_id, _)| {
                ev.created_at > *prev_ts
                    || (ev.created_at == *prev_ts && ev.id.as_str() < prev_id.as_str())
            });
            if replace {
                by_sender.insert(key, (ev.created_at, ev.id.clone(), sig));
            }
        }
        by_sender.into_values().map(|(_, _, sig)| sig).collect()
    }
}

async fn publish_to_single_relay(
    url: &str,
    wire_msg: &str,
    expected_event_id: &str,
    allow_loopback_ws: bool,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = bounded_deadline(timeout, MAX_NOSTR_OPERATION_TIMEOUT);
    let mut ws = connect_relay_ws(url, allow_loopback_ws, deadline).await?;

    let send_rem = deadline.saturating_duration_since(Instant::now());
    tokio::time::timeout(send_rem, ws.send(Message::Text(wire_msg.into())))
        .await
        .map_err(|_| String::from("send timed out"))?
        .map_err(|err| format!("send failed: {err}"))?;

    let mut discarded_frames = 0_usize;
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            // Deadline already elapsed: drop the socket immediately without hanging on TCP close.
            return Err(String::from("timed out waiting for OK"));
        }
        let next_frame = tokio::time::timeout(rem, ws.next()).await;
        match next_frame {
            Ok(Some(Ok(Message::Text(txt)))) => {
                if txt.len() > MAX_RELAY_FRAME_BYTES {
                    discarded_frames = discarded_frames.saturating_add(1);
                    if discarded_frames >= MAX_DISCARDED_RELAY_FRAMES {
                        return Err(String::from("relay exceeded discarded frame cap before OK"));
                    }
                    continue;
                }
                if let Ok(NostrRelayMessage::Ok {
                    event_id,
                    accepted,
                    message,
                }) = parse_relay_message(&txt)
                    && event_id == expected_event_id
                {
                    let close_rem = deadline
                        .saturating_duration_since(Instant::now())
                        .min(WS_CLOSE_GRACE);
                    if !close_rem.is_zero() {
                        let _ = tokio::time::timeout(close_rem, ws.close(None)).await;
                    }
                    return if accepted {
                        Ok(())
                    } else {
                        Err(format!("relay rejected event: {message}"))
                    };
                }
                discarded_frames = discarded_frames.saturating_add(1);
                if discarded_frames >= MAX_DISCARDED_RELAY_FRAMES {
                    return Err(String::from("relay exceeded discarded frame cap before OK"));
                }
            }
            Ok(Some(Ok(Message::Ping(_)))) => {
                // `tungstenite` queues automatic Pong replies upon reading Ping frames; count
                // pings toward `discarded_frames` so ping floods cannot hold the socket open.
                discarded_frames = discarded_frames.saturating_add(1);
                if discarded_frames >= MAX_DISCARDED_RELAY_FRAMES {
                    return Err(String::from("relay exceeded discarded frame cap before OK"));
                }
            }
            Ok(Some(Ok(Message::Close(_))) | None) => {
                return Err(String::from("relay closed before OK"));
            }
            Ok(Some(Ok(_))) => {
                discarded_frames = discarded_frames.saturating_add(1);
                if discarded_frames >= MAX_DISCARDED_RELAY_FRAMES {
                    return Err(String::from("relay exceeded discarded frame cap before OK"));
                }
            }
            Ok(Some(Err(err))) => return Err(format!("read error: {err}")),
            Err(_) => {
                return Err(String::from("timed out waiting for OK"));
            }
        }
    }
}

async fn close_relay_ws_gracefully(
    ws: &mut tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    close_msg: &str,
    deadline: Instant,
) {
    let close_rem = deadline
        .saturating_duration_since(Instant::now())
        .min(WS_CLOSE_GRACE);
    if !close_rem.is_zero() {
        if !close_msg.is_empty() {
            let _ = tokio::time::timeout(close_rem, ws.send(Message::Text(close_msg.into()))).await;
        }
        let close_rem2 = deadline
            .saturating_duration_since(Instant::now())
            .min(WS_CLOSE_GRACE);
        if !close_rem2.is_zero() {
            let _ = tokio::time::timeout(close_rem2, ws.close(None)).await;
        }
    }
}

async fn fetch_from_single_relay(
    url: &str,
    sub_id: &str,
    req_msg: &str,
    close_msg: &str,
    filter: &NostrFilter,
    allow_loopback_ws: bool,
    timeout: Duration,
) -> Result<Vec<NostrEvent>, String> {
    let deadline = bounded_deadline(timeout, MAX_NOSTR_OPERATION_TIMEOUT);
    let mut ws = connect_relay_ws(url, allow_loopback_ws, deadline).await?;

    let send_rem = deadline.saturating_duration_since(Instant::now());
    tokio::time::timeout(send_rem, ws.send(Message::Text(req_msg.into())))
        .await
        .map_err(|_| String::from("REQ send timed out"))?
        .map_err(|err| format!("REQ send failed: {err}"))?;

    let mut collected = Vec::new();
    let mut discarded_frames = 0_usize;
    let mut saw_eose = false;
    let mut failure_reason: Option<String> = None;
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            failure_reason = Some(String::from("timed out waiting for EOSE"));
            break;
        }
        if collected.len() >= MAX_FETCH_EVENTS_PER_RELAY {
            break;
        }
        if discarded_frames >= MAX_DISCARDED_RELAY_FRAMES {
            failure_reason = Some(String::from(
                "relay exceeded discarded frame cap before EOSE",
            ));
            break;
        }
        match tokio::time::timeout(rem, ws.next()).await {
            Ok(Some(Ok(Message::Text(txt)))) => {
                if txt.len() > MAX_RELAY_FRAME_BYTES {
                    discarded_frames = discarded_frames.saturating_add(1);
                    continue;
                }
                match parse_relay_message(&txt) {
                    Ok(NostrRelayMessage::Event {
                        sub_id: ev_sub,
                        event,
                    }) if ev_sub == sub_id => {
                        if filter.matches_event(&event) && event.verify().is_ok() {
                            collected.push(*event);
                            if collected.len() >= MAX_FETCH_EVENTS_PER_RELAY {
                                break;
                            }
                        } else {
                            discarded_frames = discarded_frames.saturating_add(1);
                        }
                    }
                    Ok(NostrRelayMessage::Eose { sub_id: eose_sub }) if eose_sub == sub_id => {
                        saw_eose = true;
                        break;
                    }
                    Ok(NostrRelayMessage::Closed {
                        sub_id: closed_sub,
                        message,
                    }) if closed_sub == sub_id => {
                        if collected.is_empty() {
                            failure_reason = Some(format!("relay closed subscription: {message}"));
                        }
                        break;
                    }
                    _ => discarded_frames = discarded_frames.saturating_add(1),
                }
            }
            Ok(Some(Ok(Message::Ping(_)))) => {
                discarded_frames = discarded_frames.saturating_add(1);
            }
            Ok(Some(Ok(Message::Close(_))) | None) => {
                failure_reason = Some(String::from("relay closed connection before EOSE"));
                break;
            }
            Err(_) => {
                failure_reason = Some(String::from("timed out waiting for EOSE"));
                break;
            }
            Ok(Some(Ok(_))) => discarded_frames = discarded_frames.saturating_add(1),
            Ok(Some(Err(err))) => return Err(format!("read error: {err}")),
        }
    }

    close_relay_ws_gracefully(&mut ws, close_msg, deadline).await;
    if !saw_eose
        && collected.is_empty()
        && let Some(reason) = failure_reason
    {
        return Err(reason);
    }
    Ok(collected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_relay_dial_addrs_interleaves_ipv6_and_ipv4_and_deduplicates() {
        let v6_a: SocketAddr = "[2001:db8::1]:443".parse().unwrap();
        let v6_b: SocketAddr = "[2001:db8::2]:443".parse().unwrap();
        let v4_a: SocketAddr = "198.51.100.1:443".parse().unwrap();
        let v4_b: SocketAddr = "198.51.100.2:443".parse().unwrap();

        let ordered = order_relay_dial_addrs(&[v6_a, v6_b, v6_a, v4_a, v4_b, v4_a]);
        assert_eq!(ordered, vec![v6_a, v4_a, v6_b, v4_b]);

        let v4_first = order_relay_dial_addrs(&[v4_a, v4_b, v6_a]);
        assert_eq!(v4_first, vec![v4_a, v6_a, v4_b]);
    }

    #[test]
    fn relay_dial_attempt_timeout_bounds_per_address_fairly() {
        // Last / single address gets full remaining duration.
        assert_eq!(
            relay_dial_attempt_timeout(Duration::from_secs(9), 1),
            Duration::from_secs(9)
        );
        // 10s / 2 -> capped at 4.0s.
        assert_eq!(
            relay_dial_attempt_timeout(Duration::from_secs(10), 2),
            Duration::from_secs(4)
        );
        // 6s / 2 -> 3.0s within [1.5s, 4.0s].
        assert_eq!(
            relay_dial_attempt_timeout(Duration::from_secs(6), 2),
            Duration::from_secs(3)
        );
        // 5s / 4 -> 1.25s raised to 1.5s floor (still <= 5s/2).
        assert_eq!(
            relay_dial_attempt_timeout(Duration::from_secs(5), 4),
            Duration::from_millis(1_500)
        );
        // Short 600ms / 2 -> 300ms (never starves 2nd address!).
        assert_eq!(
            relay_dial_attempt_timeout(Duration::from_millis(600), 2),
            Duration::from_millis(300)
        );
    }

    #[tokio::test]
    async fn blackholed_ipv6_aaaa_never_starves_interleaved_ipv4_fallback() {
        let blackholed_v6_a: SocketAddr = "[2001:db8::1]:443".parse().unwrap();
        let blackholed_v6_b: SocketAddr = "[2001:db8::2]:443".parse().unwrap();
        let healthy_v4: SocketAddr = "198.51.100.7:443".parse().unwrap();

        let started = Instant::now();
        let deadline = started + Duration::from_millis(600);
        let mut attempted = Vec::new();
        let connected = connect_relay_candidates_with(
            &[blackholed_v6_a, blackholed_v6_b, healthy_v4],
            deadline,
            |addr| {
                attempted.push(addr);
                async move {
                    if addr.is_ipv6() {
                        // Simulate a silently blackholed IPv6 route that never responds.
                        futures_util::future::pending::<std::io::Result<SocketAddr>>().await
                    } else {
                        Ok(addr)
                    }
                }
            },
        )
        .await
        .expect("interleaved IPv4 fallback must succeed after IPv6 attempt budget expires");

        assert_eq!(connected, healthy_v4);
        assert_eq!(
            attempted,
            vec![blackholed_v6_a, healthy_v4],
            "must interleave IPv4 immediately after first IPv6 instead of burning budget on 2nd IPv6"
        );
        assert!(
            started.elapsed() < Duration::from_millis(550),
            "fallback must finish well before overall deadline, elapsed={:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn connect_relay_candidates_falls_back_to_live_local_tcp_listener() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let live_addr = listener.local_addr().unwrap();
        // Allocate and immediately drop a closed port to force connection refusal on first candidate.
        let closed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = closed_listener.local_addr().unwrap();
        drop(closed_listener);

        let deadline = Instant::now() + Duration::from_secs(2);
        let stream =
            connect_relay_candidates_with(&[closed_addr, live_addr], deadline, TcpStream::connect)
                .await
                .expect("should fall back from refused first candidate to live second listener");
        assert_eq!(stream.peer_addr().unwrap(), live_addr);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers all 3 fog modes, verbatim room_name preservation, and missing/invalid/mismatched/duplicate fog tag rejections"
    )]
    fn nostr_lobby_announcement_enforces_typed_fog_mode_and_verbatim_room_name() {
        let kp = NostrKeypair::from_secret_bytes([0x5A; 32]).unwrap();
        let now_s = unix_timestamp_secs().max(1_750_000_000);
        let make_ann = |room_name: &str, fog_mode: FogMode| -> LobbyAnnouncement {
            let ticket = RoomTicket {
                version: rw_types::ROOM_TICKET_VERSION,
                room_code: String::from("FOG-NOS1"),
                host_peer: kp.peer_id(),
                mode: rw_types::P2pMode::NostrP2p,
                direct_addrs: vec![String::from("203.0.113.10:37780")],
                nostr_relays: vec![String::from("wss://relay.damus.io")],
                cert_fingerprint: [0x33; 32],
                map_hash: [0x11; 32],
                mod_registry_hash: [0x22; 32],
            };
            LobbyAnnouncement {
                room_code: String::from("FOG-NOS1"),
                room_name: room_name.to_owned(),
                host_name: String::from("Commander"),
                host_peer: kp.peer_id(),
                map_id: String::from("dual_ridge"),
                biome: rw_types::BiomeKind::NeonRidge,
                fog_mode,
                player_count: 1,
                max_players: 4,
                map_hash: [0x11; 32],
                mod_bundle_hash: [0x22; 32],
                quic_addr: String::from("203.0.113.10:37780"),
                ticket_rw1: ticket.encode_rw1().unwrap(),
                timestamp_unix_s: now_s,
            }
        };

        for (mode, expected_tag) in [
            (FogMode::None, "none"),
            (FogMode::Regular, "regular"),
            (FogMode::Los, "los"),
        ] {
            let ann = make_ann("Commander // Dual Ridge", mode);
            let ev = sign_lobby_announcement(&kp, &ann, now_s).unwrap();
            assert!(
                ev.tags
                    .iter()
                    .any(|t| t.len() == 2 && t[0] == "fog" && t[1] == expected_tag),
                "signed kind 30720 event must emit canonical ['fog', '{expected_tag}'] tag"
            );
            let parsed = parse_lobby_announcement(&ev).unwrap();
            assert_eq!(parsed, ann);
            assert_eq!(parsed.fog_mode, mode);
            assert_eq!(parsed.room_name, "Commander // Dual Ridge");
        }

        // Literal `[FOG:LOS]` in `room_name` stays verbatim and NEVER overrides `fog_mode: FogMode::None`.
        let tricky = make_ann("Battle [FOG:LOS]", FogMode::None);
        let tricky_ev = sign_lobby_announcement(&kp, &tricky, now_s).unwrap();
        let parsed_tricky = parse_lobby_announcement(&tricky_ev).unwrap();
        assert_eq!(parsed_tricky.room_name, "Battle [FOG:LOS]");
        assert_eq!(parsed_tricky.fog_mode, FogMode::None);

        // Missing `fog` tag is rejected.
        let mut no_fog_tags = tricky_ev.tags.clone();
        no_fog_tags.retain(|t| t.first().map(String::as_str) != Some("fog"));
        let ev_no_fog = NostrEvent::sign_new(
            &kp,
            now_s,
            NOSTR_KIND_LOBBY_ANNOUNCEMENT,
            no_fog_tags.clone(),
            tricky_ev.content.clone(),
        )
        .unwrap();
        assert!(matches!(
            parse_lobby_announcement(&ev_no_fog),
            Err(NetError::InvalidFrame(_))
        ));

        // Invalid / non-canonical `fog` tag values are rejected.
        for bad_val in ["", "LOS", "OFF", "classic", "unknown"] {
            let mut tags = no_fog_tags.clone();
            tags.push(vec![String::from("fog"), String::from(bad_val)]);
            let ev_bad = NostrEvent::sign_new(
                &kp,
                now_s,
                NOSTR_KIND_LOBBY_ANNOUNCEMENT,
                tags,
                tricky_ev.content.clone(),
            )
            .unwrap();
            assert!(
                matches!(
                    parse_lobby_announcement(&ev_bad),
                    Err(NetError::InvalidFrame(_))
                ),
                "invalid fog tag '{bad_val}' must be rejected"
            );
        }

        // Mismatched `fog` tag (`los`) vs signed JSON (`fog_mode: None`) is rejected.
        let mut mismatch_tags = no_fog_tags.clone();
        mismatch_tags.push(vec![String::from("fog"), String::from("los")]);
        let ev_mismatch = NostrEvent::sign_new(
            &kp,
            now_s,
            NOSTR_KIND_LOBBY_ANNOUNCEMENT,
            mismatch_tags,
            tricky_ev.content.clone(),
        )
        .unwrap();
        assert!(matches!(
            parse_lobby_announcement(&ev_mismatch),
            Err(NetError::InvalidFrame(_))
        ));

        // Duplicate `fog` tags are rejected.
        let mut dup_tags = tricky_ev.tags.clone();
        dup_tags.push(vec![String::from("fog"), String::from("none")]);
        let ev_dup = NostrEvent::sign_new(
            &kp,
            now_s,
            NOSTR_KIND_LOBBY_ANNOUNCEMENT,
            dup_tags,
            tricky_ev.content.clone(),
        )
        .unwrap();
        assert!(matches!(
            parse_lobby_announcement(&ev_dup),
            Err(NetError::InvalidFrame(_))
        ));

        // Trailing element on custom `fog` tag (`["fog", "none", "extra"]`) and 1-element `["fog"]`
        // are strictly rejected, while NIP-01/NIP-33 extensions on standard `d`/`p` tags remain allowed.
        for bad_fog_tag in [
            vec![String::from("fog")],
            vec![
                String::from("fog"),
                String::from("none"),
                String::from("extra"),
            ],
        ] {
            let mut tags = no_fog_tags.clone();
            tags.push(bad_fog_tag);
            let ev_bad_shape = NostrEvent::sign_new(
                &kp,
                now_s,
                NOSTR_KIND_LOBBY_ANNOUNCEMENT,
                tags,
                tricky_ev.content.clone(),
            )
            .unwrap();
            assert!(
                matches!(
                    parse_lobby_announcement(&ev_bad_shape),
                    Err(NetError::InvalidFrame(_))
                ),
                "non-2-element fog tag must be rejected"
            );
        }
        let mut ext_d_tags = tricky_ev.tags.clone();
        for tag in &mut ext_d_tags {
            if tag.first().map(String::as_str) == Some("d") {
                tag.push(String::from("wss://relay.example"));
            }
        }
        let ev_ext_d = NostrEvent::sign_new(
            &kp,
            now_s,
            NOSTR_KIND_LOBBY_ANNOUNCEMENT,
            ext_d_tags,
            tricky_ev.content.clone(),
        )
        .unwrap();
        assert_eq!(parse_lobby_announcement(&ev_ext_d).unwrap(), tricky);

        // JSON payload missing `fog_mode` is rejected even when `['fog', 'none']` tag is present.
        let mut json_val: serde_json::Value = serde_json::from_str(&tricky_ev.content).unwrap();
        json_val.as_object_mut().unwrap().remove("fog_mode");
        let ev_no_json_fog = NostrEvent::sign_new(
            &kp,
            now_s,
            NOSTR_KIND_LOBBY_ANNOUNCEMENT,
            tricky_ev.tags,
            serde_json::to_string(&json_val).unwrap(),
        )
        .unwrap();
        assert!(parse_lobby_announcement(&ev_no_json_fog).is_err());
    }
}
