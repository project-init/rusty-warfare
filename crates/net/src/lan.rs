//! Pure-Rust UDP broadcast LAN auto-discovery (`LobbyAnnouncement` beacons).
//!
//! Enables zero-config local network play with zero internet connectivity:
//! hosts emit compact `postcard`-encoded UDP broadcast beacons carrying room
//! metadata, biome, BLAKE3 mod bundle hash, local QUIC socket address, and
//! embedded `rw1:` room ticket; clients on the same LAN see lobbies immediately.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, SocketAddrV4};
use std::time::{Duration, Instant};

use rw_types::{BiomeKind, FogMode, P2pMode, PeerId, RoomTicket};
use serde::{Deserialize, Serialize};
use socket2::{Domain, Protocol, Socket, Type};
use tokio::net::UdpSocket;
use tokio::sync::watch;
use tokio::time::MissedTickBehavior;

use crate::error::{NetError, bounded_deadline, hex32, unix_timestamp_secs};
use crate::nostr::MAX_TICKET_NOSTR_RELAYS;
use crate::transport::{MAX_MULTIPLAYER_PLAYERS, MAX_ROOM_CODE_BYTES};

/// Default UDP port for Rusty Warfare LAN lobby beacons (matches `P2pTransportConfig`).
pub const DEFAULT_LAN_DISCOVERY_PORT: u16 = 37_778;

/// 4-byte wire magic prefix for LAN lobby beacon datagrams.
pub const LAN_BEACON_MAGIC: [u8; 4] = *b"RWLB";

/// Current LAN beacon wire format version.
pub const LAN_BEACON_VERSION: u8 = 1;

/// Maximum serialized UDP beacon payload size (fits comfortably within standard Ethernet MTU).
pub const MAX_LAN_BEACON_BYTES: usize = 1_400;

/// Maximum number of distinct `(host_peer, room_code)` lobbies retained by [`LanLobbyDirectory`]
/// (bounds memory under LAN UDP beacon floods).
pub const MAX_LAN_LOBBY_ENTRIES: usize = 256;

/// Maximum active LAN lobbies accepted from a single source IP address (blocks single-source
/// table eviction `DoS`).
pub const MAX_LAN_LOBBIES_PER_SOURCE_IP: usize = 8;

/// Maximum byte length of [`LobbyAnnouncement::room_name`] and [`LobbyAnnouncement::host_name`].
pub const MAX_LOBBY_NAME_BYTES: usize = 128;

/// Maximum byte length of [`LobbyAnnouncement::map_id`].
pub const MAX_LOBBY_MAP_ID_BYTES: usize = 128;

/// Maximum byte length of [`LobbyAnnouncement::ticket_rw1`].
pub const MAX_TICKET_RW1_BYTES: usize = 4_096;

/// Maximum direct socket address candidates permitted inside an embedded [`RoomTicket`].
pub const MAX_TICKET_DIRECT_ADDRS: usize = 16;

/// Maximum deadline ceiling for [`LanDiscoveryListener::recv_announcement`].
const MAX_LAN_RECV_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum malformed UDP datagrams discarded per [`LanDiscoveryListener::recv_announcement`] call.
const MAX_DISCARDED_LAN_PACKETS: usize = 512;

/// Short yield/backoff applied during sustained malformed UDP floods on the LAN listener port.
const LAN_INVALID_PACKET_BACKOFF: Duration = Duration::from_millis(1);

/// Public lobby announcement broadcast over LAN UDP or Nostr kind `30720`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LobbyAnnouncement {
    /// Short room code (e.g. `NEON-7X4K`).
    pub room_code: String,
    /// Human-readable lobby title.
    pub room_name: String,
    /// Host player callsign.
    pub host_name: String,
    /// Host cryptographic peer identity.
    pub host_peer: PeerId,
    /// Target map identifier.
    pub map_id: String,
    /// Cyberpunk visual biome of the selected map.
    pub biome: BiomeKind,
    /// Advertised 3-way Fog-of-War mode (`None`, `Regular`, `Los`).
    pub fog_mode: FogMode,
    /// Currently connected player count.
    pub player_count: u8,
    /// Maximum player slots for this match.
    pub max_players: u8,
    /// Expected map BLAKE3 digest.
    pub map_hash: [u8; 32],
    /// Expected mod bundle / [`rw_types::BakedRegistry`] BLAKE3 hash.
    pub mod_bundle_hash: [u8; 32],
    /// Direct host QUIC socket address (`ip:port`).
    pub quic_addr: String,
    /// Compact copy-paste `rw1:` [`rw_types::RoomTicket`] string.
    pub ticket_rw1: String,
    /// Unix epoch timestamp in seconds when the beacon was emitted.
    pub timestamp_unix_s: u64,
}

/// Encodes a [`LobbyAnnouncement`] into a versioned UDP beacon datagram.
///
/// # Errors
/// Returns [`NetError::Codec`] if serialization fails or [`NetError::InvalidFrame`]
/// if the resulting packet exceeds [`MAX_LAN_BEACON_BYTES`].
pub fn encode_beacon(announcement: &LobbyAnnouncement) -> Result<Vec<u8>, NetError> {
    let payload =
        postcard::to_stdvec(announcement).map_err(|err| NetError::Codec(err.to_string()))?;
    let total_len = LAN_BEACON_MAGIC.len() + 1 + payload.len();
    if total_len > MAX_LAN_BEACON_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "LAN beacon payload {total_len} bytes exceeds limit {MAX_LAN_BEACON_BYTES}"
        )));
    }
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(&LAN_BEACON_MAGIC);
    buf.push(LAN_BEACON_VERSION);
    buf.extend_from_slice(&payload);
    Ok(buf)
}

fn is_forbidden_peer_ipv4(v4: Ipv4Addr, reject_link_local: bool) -> bool {
    let o = v4.octets();
    o[0] == 0
        || o[0] >= 240
        || v4.is_broadcast()
        || v4.is_multicast()
        || (reject_link_local && v4.is_link_local())
}

/// Validates a socket address endpoint carried inside a lobby announcement, ticket, or NAT signal.
///
/// Rejects port `0`, unspecified / `0.0.0.0/8` ("this network"), reserved `240.0.0.0/4`,
/// multicast, IPv4 broadcast (`255.255.255.255`), IPv6 unspecified (`::`), and optionally
/// link-local / cloud-metadata addresses (`169.254.0.0/16`, `fe80::/10`).
pub(crate) fn validate_peer_endpoint_addr(
    raw: &str,
    reject_link_local: bool,
    context: &str,
) -> Result<SocketAddr, NetError> {
    let addr: SocketAddr = raw.parse().map_err(|_| {
        NetError::InvalidFrame(format!("{context} contains invalid socket address '{raw}'"))
    })?;
    if addr.port() == 0 {
        return Err(NetError::InvalidFrame(format!(
            "{context} endpoint '{raw}' must have a non-zero port"
        )));
    }
    let forbidden_ip = match addr.ip() {
        IpAddr::V4(v4) => is_forbidden_peer_ipv4(v4, reject_link_local),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                is_forbidden_peer_ipv4(v4, reject_link_local)
            } else {
                let s = v6.segments();
                v6.is_unspecified()
                    || v6.is_multicast()
                    || (reject_link_local && (s[0] & 0xFFC0) == 0xFE80)
            }
        }
    };
    if forbidden_ip {
        return Err(NetError::InvalidFrame(format!(
            "{context} endpoint '{raw}' uses forbidden target IP"
        )));
    }
    Ok(addr)
}

/// Validates bounded string lengths, control characters, player slots, socket addresses, and
/// embedded ticket collections shared by both LAN beacons and Nostr kind `30720` announcements.
pub(crate) fn validate_lobby_announcement(
    announcement: &LobbyAnnouncement,
    ticket: &RoomTicket,
    reject_link_local: bool,
    context: &str,
) -> Result<(), NetError> {
    if announcement.room_code.is_empty()
        || announcement.room_code.len() > MAX_ROOM_CODE_BYTES
        || announcement.room_code.chars().any(char::is_control)
    {
        return Err(NetError::InvalidFrame(format!(
            "{context} room_code length {} out of bounds (1..={MAX_ROOM_CODE_BYTES})",
            announcement.room_code.len()
        )));
    }
    if announcement.room_name.len() > MAX_LOBBY_NAME_BYTES
        || announcement.room_name.chars().any(char::is_control)
    {
        return Err(NetError::InvalidFrame(format!(
            "{context} room_name invalid (len={}, control chars forbidden, max {MAX_LOBBY_NAME_BYTES})",
            announcement.room_name.len()
        )));
    }
    if announcement.host_name.len() > MAX_LOBBY_NAME_BYTES
        || announcement.host_name.chars().any(char::is_control)
    {
        return Err(NetError::InvalidFrame(format!(
            "{context} host_name invalid (len={}, control chars forbidden, max {MAX_LOBBY_NAME_BYTES})",
            announcement.host_name.len()
        )));
    }
    if announcement.map_id.len() > MAX_LOBBY_MAP_ID_BYTES
        || announcement.map_id.chars().any(char::is_control)
    {
        return Err(NetError::InvalidFrame(format!(
            "{context} map_id invalid (len={}, control chars forbidden, max {MAX_LOBBY_MAP_ID_BYTES})",
            announcement.map_id.len()
        )));
    }
    let max_mp = u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10);
    if !(2..=max_mp).contains(&announcement.max_players) {
        return Err(NetError::InvalidFrame(format!(
            "{context} max_players {} out of bounds (2..={max_mp})",
            announcement.max_players
        )));
    }
    if announcement.player_count > announcement.max_players {
        return Err(NetError::InvalidFrame(format!(
            "{context} player_count {} exceeds max_players {}",
            announcement.player_count, announcement.max_players
        )));
    }
    let _ = validate_peer_endpoint_addr(&announcement.quic_addr, reject_link_local, context)?;
    if ticket.direct_addrs.len() > MAX_TICKET_DIRECT_ADDRS {
        return Err(NetError::InvalidFrame(format!(
            "{context} ticket direct_addrs count {} exceeds MAX_TICKET_DIRECT_ADDRS ({MAX_TICKET_DIRECT_ADDRS})",
            ticket.direct_addrs.len()
        )));
    }
    for raw_addr in &ticket.direct_addrs {
        let _ = validate_peer_endpoint_addr(raw_addr, reject_link_local, context)?;
    }
    if ticket.nostr_relays.len() > MAX_TICKET_NOSTR_RELAYS {
        return Err(NetError::InvalidFrame(format!(
            "{context} ticket nostr_relays count {} exceeds MAX_TICKET_NOSTR_RELAYS ({MAX_TICKET_NOSTR_RELAYS})",
            ticket.nostr_relays.len()
        )));
    }
    Ok(())
}

/// Decodes and validates a versioned UDP beacon datagram into a [`LobbyAnnouncement`],
/// enforcing [`MAX_LAN_BEACON_BYTES`], rejecting trailing bytes, and cross-verifying the
/// embedded `ticket_rw1` fields (`host_peer`, `room_code`, `map_hash`, `mod_bundle_hash`,
/// `mode == P2pMode::LanDiscovery`, and empty `nostr_relays`).
///
/// # Errors
/// Returns [`NetError::InvalidFrame`], [`NetError::Crypto`], [`NetError::MapHashMismatch`],
/// [`NetError::ModRegistryMismatch`], or [`NetError::Codec`] on malformed or inconsistent beacons.
pub fn decode_beacon(datagram: &[u8]) -> Result<LobbyAnnouncement, NetError> {
    if datagram.len() > MAX_LAN_BEACON_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "LAN beacon datagram {} bytes exceeds MAX_LAN_BEACON_BYTES ({MAX_LAN_BEACON_BYTES})",
            datagram.len()
        )));
    }
    if datagram.len() < LAN_BEACON_MAGIC.len() + 1 {
        return Err(NetError::InvalidFrame(String::from(
            "LAN beacon datagram too short",
        )));
    }
    let Some(magic) = datagram.get(..LAN_BEACON_MAGIC.len()) else {
        return Err(NetError::InvalidFrame(String::from(
            "missing LAN beacon magic",
        )));
    };
    if magic != LAN_BEACON_MAGIC {
        return Err(NetError::InvalidFrame(String::from(
            "unexpected LAN beacon magic header",
        )));
    }
    let version = datagram.get(LAN_BEACON_MAGIC.len()).copied().unwrap_or(0);
    if version != LAN_BEACON_VERSION {
        return Err(NetError::InvalidFrame(format!(
            "unsupported LAN beacon version {version} (expected {LAN_BEACON_VERSION})"
        )));
    }
    let payload = datagram
        .get(LAN_BEACON_MAGIC.len() + 1..)
        .unwrap_or_default();
    let (announcement, trailing) = postcard::take_from_bytes::<LobbyAnnouncement>(payload)
        .map_err(|err| NetError::Codec(err.to_string()))?;
    if !trailing.is_empty() {
        return Err(NetError::InvalidFrame(format!(
            "LAN beacon has {} unexpected trailing byte(s)",
            trailing.len()
        )));
    }
    if announcement.ticket_rw1.len() > MAX_TICKET_RW1_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "LAN beacon ticket_rw1 {} bytes exceeds MAX_TICKET_RW1_BYTES ({MAX_TICKET_RW1_BYTES})",
            announcement.ticket_rw1.len()
        )));
    }
    let ticket = RoomTicket::decode_rw1(&announcement.ticket_rw1).map_err(|err| {
        NetError::InvalidFrame(format!("LAN beacon has invalid ticket_rw1: {err}"))
    })?;
    if ticket.host_peer != announcement.host_peer {
        return Err(NetError::Crypto(String::from(
            "LAN beacon ticket_rw1 host_peer does not match announcement host_peer",
        )));
    }
    if ticket.room_code != announcement.room_code {
        return Err(NetError::InvalidFrame(format!(
            "LAN beacon ticket_rw1 room_code '{}' does not match announcement room_code '{}'",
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
                "LAN beacon ticket_rw1 mod_registry_hash {} does not match announcement mod_bundle_hash {}",
                hex32(&ticket.mod_registry_hash),
                hex32(&announcement.mod_bundle_hash)
            ),
        });
    }
    if ticket.mode != P2pMode::LanDiscovery {
        return Err(NetError::InvalidFrame(format!(
            "LAN beacon ticket_rw1 mode {:?} must be LanDiscovery",
            ticket.mode
        )));
    }
    if !ticket.nostr_relays.is_empty() {
        return Err(NetError::InvalidFrame(String::from(
            "LAN beacon ticket_rw1 must not advertise Nostr relays",
        )));
    }
    validate_lobby_announcement(&announcement, &ticket, false, "LAN beacon")?;
    Ok(announcement)
}

/// Async UDP broadcast sender for advertising a local Rusty Warfare lobby on the LAN.
#[derive(Debug)]
pub struct LanBroadcaster {
    socket: UdpSocket,
    target_addr: SocketAddr,
}

impl LanBroadcaster {
    /// Binds an ephemeral local UDP socket with `SO_BROADCAST` enabled, targeting
    /// `255.255.255.255:<broadcast_port>`.
    ///
    /// # Errors
    /// Returns [`NetError::Io`] if socket binding or broadcast configuration fails.
    pub async fn bind_broadcast(broadcast_port: u16) -> Result<Self, NetError> {
        let target = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::BROADCAST, broadcast_port));
        Self::bind_to_target(
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)),
            target,
        )
        .await
    }

    /// Binds a broadcaster to `bind_addr` targeting `target_addr` (useful for loopback tests).
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if `bind_addr` and `target_addr` use mismatched IP
    /// families, or [`NetError::Io`] if socket binding fails.
    pub async fn bind_to_target(
        bind_addr: SocketAddr,
        target_addr: SocketAddr,
    ) -> Result<Self, NetError> {
        if bind_addr.is_ipv4() != target_addr.is_ipv4() {
            return Err(NetError::InvalidFrame(format!(
                "LAN broadcaster bind address {bind_addr} and target {target_addr} have mismatched IP families"
            )));
        }
        let socket = UdpSocket::bind(bind_addr).await?;
        if bind_addr.is_ipv4() {
            socket.set_broadcast(true)?;
        }
        Ok(Self {
            socket,
            target_addr,
        })
    }

    /// Returns the local bound socket address.
    ///
    /// # Errors
    /// Returns [`NetError::Io`] if the socket address cannot be queried.
    pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
        Ok(self.socket.local_addr()?)
    }

    /// Broadcasts a single [`LobbyAnnouncement`] datagram to the configured target address.
    ///
    /// # Errors
    /// Returns [`NetError`] if encoding or UDP transmission fails.
    pub async fn broadcast_once(
        &self,
        announcement: &LobbyAnnouncement,
    ) -> Result<usize, NetError> {
        let frame = encode_beacon(announcement)?;
        let sent = self.socket.send_to(&frame, self.target_addr).await?;
        Ok(sent)
    }

    /// Runs a periodic beacon loop until `shutdown_rx` signals `true`.
    ///
    /// Refreshes `announcement.timestamp_unix_s` on every tick and logs/continues on transient
    /// UDP I/O send errors (e.g., temporary Wi-Fi / interface transitions) instead of aborting.
    ///
    /// # Errors
    /// Returns [`NetError`] if beacon serialization itself fails (e.g. oversized announcement).
    pub async fn run_loop(
        self,
        mut announcement: LobbyAnnouncement,
        interval: Duration,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> Result<(), NetError> {
        if *shutdown_rx.borrow() {
            return Ok(());
        }
        let effective_interval = interval.max(Duration::from_millis(50));
        let mut ticker = tokio::time::interval(effective_interval);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            if *shutdown_rx.borrow() {
                break;
            }
            tokio::select! {
                biased;
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
                _ = ticker.tick() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    announcement.timestamp_unix_s = unix_timestamp_secs();
                    match self.broadcast_once(&announcement).await {
                        Ok(_) => {}
                        Err(NetError::Io(err)) => {
                            tracing::warn!(
                                %err,
                                target = %self.target_addr,
                                "transient LAN UDP broadcast error; continuing beacon loop"
                            );
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
        }
        Ok(())
    }
}

/// Discovered LAN lobby entry tracked by [`LanLobbyDirectory`].
#[derive(Clone, Debug)]
pub struct DiscoveredLanLobby {
    /// Decoded lobby announcement payload.
    pub announcement: LobbyAnnouncement,
    /// Observed UDP source address of the beacon.
    pub source_addr: SocketAddr,
    /// Local monotonic timestamp of the last received beacon.
    pub last_seen: Instant,
}

/// Async UDP listener receiving [`LobbyAnnouncement`] beacons from the local network.
#[derive(Debug)]
pub struct LanDiscoveryListener {
    socket: UdpSocket,
}

impl LanDiscoveryListener {
    /// Binds a LAN listener to `bind_addr` (e.g. `0.0.0.0:37778` or `127.0.0.1:0`) with
    /// `SO_REUSEADDR` enabled so dual local clients or overlapping LAN discovery refreshes
    /// coexist cleanly without `EADDRINUSE`.
    ///
    /// # Errors
    /// Returns [`NetError::Io`] if socket creation, option setup, or binding fails.
    #[expect(
        clippy::unused_async,
        clippy::unused_async_trait_impl,
        reason = "preserves public async bind signature across callers while setting SO_REUSEADDR via socket2"
    )]
    pub async fn bind(bind_addr: SocketAddr) -> Result<Self, NetError> {
        let sock = Socket::new(
            Domain::for_address(bind_addr),
            Type::DGRAM,
            Some(Protocol::UDP),
        )?;
        sock.set_reuse_address(true)?;
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "ios",
        ))]
        {
            let _ = sock.set_reuse_port(true);
        }
        sock.bind(&bind_addr.into())?;
        if bind_addr.is_ipv4() {
            sock.set_broadcast(true)?;
        }
        sock.set_nonblocking(true)?;
        let std_sock: std::net::UdpSocket = sock.into();
        let socket = UdpSocket::from_std(std_sock)?;
        Ok(Self { socket })
    }

    /// Returns the actual bound local socket address.
    ///
    /// # Errors
    /// Returns [`NetError::Io`] if the socket address cannot be queried.
    pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
        Ok(self.socket.local_addr()?)
    }

    /// Waits up to `timeout` for the next valid [`LobbyAnnouncement`] datagram.
    ///
    /// Non-Rusty-Warfare or malformed UDP packets on the same port are ignored gracefully.
    ///
    /// # Errors
    /// Returns [`NetError::Timeout`] if no valid beacon arrives within `timeout`, or
    /// [`NetError::Io`] on socket read failure.
    pub async fn recv_announcement(
        &self,
        timeout: Duration,
    ) -> Result<(LobbyAnnouncement, SocketAddr), NetError> {
        let deadline = bounded_deadline(timeout, MAX_LAN_RECV_TIMEOUT);
        let mut buf = [0_u8; MAX_LAN_BEACON_BYTES + 64];
        let mut discarded_packets = 0_usize;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(NetError::Timeout(String::from(
                    "timed out waiting for LAN lobby beacon",
                )));
            }
            let recv_res = tokio::time::timeout(remaining, self.socket.recv_from(&mut buf)).await;
            match recv_res {
                Ok(Ok((len, src))) => {
                    if let Some(slice) = buf.get(..len)
                        && let Ok(announcement) = decode_beacon(slice)
                    {
                        return Ok((announcement, src));
                    }
                    discarded_packets = discarded_packets.saturating_add(1);
                    if discarded_packets >= MAX_DISCARDED_LAN_PACKETS {
                        return Err(NetError::Timeout(String::from(
                            "exceeded malformed LAN UDP datagram discard cap",
                        )));
                    }
                    if discarded_packets >= 8 {
                        let backoff = deadline
                            .saturating_duration_since(Instant::now())
                            .min(LAN_INVALID_PACKET_BACKOFF);
                        if !backoff.is_zero() {
                            tokio::time::sleep(backoff).await;
                        }
                    }
                }
                Ok(Err(err)) => return Err(NetError::Io(err)),
                Err(_) => {
                    return Err(NetError::Timeout(String::from(
                        "timed out waiting for LAN lobby beacon",
                    )));
                }
            }
        }
    }
}

/// TTL-pruned in-memory directory of discovered LAN lobbies keyed by `(host_peer, room_code)`.
#[derive(Debug)]
pub struct LanLobbyDirectory {
    ttl: Duration,
    entries: BTreeMap<(PeerId, String), DiscoveredLanLobby>,
}

impl LanLobbyDirectory {
    /// Creates a new LAN lobby directory with the given entry expiry TTL.
    #[must_use]
    pub const fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: BTreeMap::new(),
        }
    }

    /// Inserts or refreshes a discovered LAN lobby entry, pruning expired entries first,
    /// rejecting cross-IP spoofing overwrites of active entries, enforcing the per-source-IP
    /// quota ([`MAX_LAN_LOBBIES_PER_SOURCE_IP`] = `8`), and enforcing the global
    /// [`MAX_LAN_LOBBY_ENTRIES`] (`256`) capacity bound by evicting the oldest entry.
    pub fn record(&mut self, announcement: LobbyAnnouncement, source_addr: SocketAddr) {
        self.prune_expired();
        let key = (announcement.host_peer, announcement.room_code.clone());
        let src_ip = source_addr.ip();
        if let Some(existing) = self.entries.get(&key) {
            // Prevent an unauthenticated LAN peer on a different IP from hijacking/overwriting
            // an active lobby entry's `quic_addr` or `ticket_rw1`.
            if existing.source_addr.ip() != src_ip {
                tracing::debug!(
                    room = %announcement.room_code,
                    existing_ip = %existing.source_addr.ip(),
                    spoof_ip = %src_ip,
                    "ignoring cross-IP LAN lobby overwrite for active room"
                );
                return;
            }
        } else {
            // Enforce per-source-IP cap: evict only this source IP's oldest entry so one noisy
            // peer can never evict lobbies hosted by other LAN peers.
            let same_ip_count = self
                .entries
                .values()
                .filter(|entry| entry.source_addr.ip() == src_ip)
                .count();
            if same_ip_count >= MAX_LAN_LOBBIES_PER_SOURCE_IP {
                if let Some(oldest_same_ip) = self
                    .entries
                    .iter()
                    .filter(|(_, entry)| entry.source_addr.ip() == src_ip)
                    .min_by_key(|(_, entry)| entry.last_seen)
                    .map(|(k, _)| k.clone())
                {
                    self.entries.remove(&oldest_same_ip);
                }
            } else if self.entries.len() >= MAX_LAN_LOBBY_ENTRIES
                && let Some(oldest_key) = self
                    .entries
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_seen)
                    .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }
        self.entries.insert(
            key,
            DiscoveredLanLobby {
                announcement,
                source_addr,
                last_seen: Instant::now(),
            },
        );
    }

    /// Returns the number of currently active (unexpired) entries stored in this directory.
    #[must_use]
    pub fn len(&self) -> usize {
        let now = Instant::now();
        self.entries
            .values()
            .filter(|entry| now.saturating_duration_since(entry.last_seen) <= self.ttl)
            .count()
    }

    /// Returns `true` if no active (unexpired) entries are currently stored in this directory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Removes entries that have not sent a beacon within the configured TTL.
    pub fn prune_expired(&mut self) {
        let now = Instant::now();
        self.entries
            .retain(|_, entry| now.saturating_duration_since(entry.last_seen) <= self.ttl);
    }

    /// Returns all currently active LAN lobbies in deterministic key order.
    #[must_use]
    pub fn active_lobbies(&self) -> Vec<&DiscoveredLanLobby> {
        let now = Instant::now();
        self.entries
            .values()
            .filter(|entry| now.saturating_duration_since(entry.last_seen) <= self.ttl)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_lan_announcement(room_name: &str, fog_mode: FogMode) -> LobbyAnnouncement {
        let host_peer = PeerId([0x42; 32]);
        let map_hash = [0x11; 32];
        let mod_hash = [0x22; 32];
        let ticket = RoomTicket {
            version: rw_types::ROOM_TICKET_VERSION,
            room_code: String::from("FOG-LAN1"),
            host_peer,
            mode: P2pMode::LanDiscovery,
            direct_addrs: vec![String::from("192.168.1.40:37780")],
            nostr_relays: Vec::new(),
            cert_fingerprint: [0x33; 32],
            map_hash,
            mod_registry_hash: mod_hash,
        };
        LobbyAnnouncement {
            room_code: String::from("FOG-LAN1"),
            room_name: room_name.to_owned(),
            host_name: String::from("Commander"),
            host_peer,
            map_id: String::from("dual_ridge"),
            biome: BiomeKind::NeonRidge,
            fog_mode,
            player_count: 1,
            max_players: 4,
            map_hash,
            mod_bundle_hash: mod_hash,
            quic_addr: String::from("192.168.1.40:37780"),
            ticket_rw1: ticket.encode_rw1().unwrap(),
            timestamp_unix_s: 1_750_000_000,
        }
    }

    #[test]
    fn lan_beacon_roundtrips_typed_fog_mode_without_mutating_room_name() {
        for mode in [FogMode::None, FogMode::Regular, FogMode::Los] {
            let ann = sample_lan_announcement("Commander // Dual Ridge", mode);
            let encoded = encode_beacon(&ann).unwrap();
            let decoded = decode_beacon(&encoded).unwrap();
            assert_eq!(decoded, ann);
            assert_eq!(decoded.fog_mode, mode);
            assert_eq!(decoded.room_name, "Commander // Dual Ridge");
        }

        // Literal `[FOG:LOS]` in `room_name` stays verbatim and NEVER overrides `fog_mode: FogMode::None`.
        let tricky = sample_lan_announcement("Battle [FOG:LOS]", FogMode::None);
        let encoded = encode_beacon(&tricky).unwrap();
        let decoded = decode_beacon(&encoded).unwrap();
        assert_eq!(decoded.room_name, "Battle [FOG:LOS]");
        assert_eq!(decoded.fog_mode, FogMode::None);

        // JSON payload omitting `fog_mode` is strictly rejected (no `#[serde(default)]`).
        let mut json_val: serde_json::Value = serde_json::to_value(&tricky).unwrap();
        json_val.as_object_mut().unwrap().remove("fog_mode");
        assert!(serde_json::from_value::<LobbyAnnouncement>(json_val).is_err());

        // Truncated LAN beacon payload is rejected cleanly.
        assert!(decode_beacon(&encoded[..encoded.len() - 1]).is_err());
    }
}
