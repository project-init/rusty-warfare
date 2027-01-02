//! Direct P2P QUIC transport (`quinn` + ephemeral `rcgen` TLS certs pinned by fingerprint).
//!
//! Features:
//! - Zero central server: ephemeral self-signed `rcgen` certificates whose BLAKE3 DER
//!   fingerprint is pinned inside `rw1:` [`RoomTicket`] and Nostr signaling envelopes.
//! - Direct `rw1:` `RoomTicket` connection + UDP hole-punching burst helper sharing the
//!   bound UDP socket with `quinn::Endpoint`.
//! - Dedicated reliable control bi-stream (handshake, mod-hash diff verification, chat,
//!   match start) + dedicated low-latency turn bi-stream for `60 Hz` [`LockstepTurn`] frames.
//! - Pre-match mod BLAKE3 verification rejecting mismatched mods with an exact
//!   human-readable diff before match start.

use core::fmt;
use std::collections::{BTreeMap, VecDeque};
use std::net::{
    IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket as StdUdpSocket,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use k256::schnorr::{Signature, VerifyingKey};
use k256::sha2::{Digest, Sha256};
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::rustls::client::danger::{
    HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier,
};
use quinn::rustls::crypto::{CryptoProvider, verify_tls12_signature, verify_tls13_signature};
use quinn::rustls::pki_types::{
    CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime,
};
use quinn::rustls::{
    CertificateError, DigitallySignedStruct, Error as RustlsError, SignatureScheme,
};
use quinn::{Connection, Endpoint, RecvStream, SendStream, TransportConfig};
use rw_types::{
    BiomeKind, FogMode, LockstepTurn, NatSignalEnvelope, NatSignalKind, P2pMode,
    P2pTransportConfig, PeerId, PlayerId, ROOM_TICKET_VERSION, RoomTicket, StartingUnitsPreset,
    TeamId, Tick,
};
use serde::{Deserialize, Serialize};
use socket2::{Domain, Protocol, Socket, Type};
use tokio::sync::{Mutex, mpsc, oneshot};

use crate::error::{
    NetError, bounded_deadline, ensure_rustls_provider, hex32, ring_crypto_provider,
    unix_timestamp_secs,
};
use crate::lan::LobbyAnnouncement;
use crate::lockstep::{DesyncReport, MAX_TURN_COMMANDS, validate_lockstep_turn_commands};
use crate::nostr::NostrKeypair;
use crate::stun::{MAX_STUN_TIMEOUT, discover_public_addr_on_tokio_socket};

/// ALPN protocol identifier negotiated over P2P QUIC connections.
pub const RW_QUIC_ALPN: &[u8] = b"rusty-warfare/1";

/// Protocol version checked during the lobby handshake (`1`: epoch-only v1 wire schema).
pub const NET_PROTOCOL_VERSION: u16 = 1;

/// Maximum deadline ceiling for QUIC handshake, connect, and resync operations.
const MAX_TRANSPORT_OPERATION_TIMEOUT: Duration = Duration::from_secs(3_600);

/// Maximum lifetime an unaccepted QUIC connection may sit in the accept pump queue before being
/// closed automatically (prevents server keep-alive PINGs from keeping idle peers alive forever).
const QUIC_ACCEPT_QUEUE_TTL: Duration = Duration::from_secs(15);

/// Maximum players supported in a host-star lockstep multiplayer match (`2..=10`).
pub const MAX_MULTIPLAYER_PLAYERS: usize = 10;

/// Number of distinct palette color slots (`0..MAX_PLAYER_COLOR_INDICES`) synchronized for
/// multiplayer lobby players, matching `CYBERPUNK_HUD.team_palette`.
pub const MAX_PLAYER_COLOR_INDICES: usize = 10;

/// Maximum valid AI difficulty tier code (`0 = VeryEasy ..= 5 = Impossible`) in
/// [`LobbyPeerEntry::ai_difficulty`].
pub const MAX_AI_DIFFICULTY_CODE: u8 = 5;

/// Maximum single framed wire message size (`4 MiB`).
pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Maximum permitted byte length for chat sender callsigns ([`NetMessage::LobbyChat`] and
/// [`NetMessage::InGameChat`]), matching `MAX_LOBBY_CHAT_SENDER_BYTES`.
pub const MAX_CHAT_SENDER_BYTES: usize = 64;

/// Maximum permitted byte length for chat message bodies ([`NetMessage::LobbyChat`] and
/// [`NetMessage::InGameChat`]), matching `MAX_LOBBY_CHAT_TEXT_BYTES`.
pub const MAX_CHAT_TEXT_BYTES: usize = 512;

/// Maximum permitted byte length for [`NetMessage::KickPlayer`] reason strings.
pub const MAX_KICK_REASON_BYTES: usize = 256;

/// Maximum permitted byte length for a handshake display callsign (`HandshakeHello::player_name`).
pub const MAX_PLAYER_NAME_BYTES: usize = MAX_CHAT_SENDER_BYTES;

/// Maximum number of per-mod digest entries permitted in [`HandshakeHello::mods`].
pub const MAX_HANDSHAKE_MODS: usize = 64;

/// Maximum byte length for each string field inside [`ModDigestEntry`].
pub const MAX_MOD_DIGEST_FIELD_BYTES: usize = 128;

/// Maximum permitted byte length for [`RoomPassword`].
pub const MAX_ROOM_PASSWORD_BYTES: usize = 256;

/// Maximum permitted byte length for room codes carried in control messages.
pub const MAX_ROOM_CODE_BYTES: usize = 64;

/// Maximum number of diverged subsystem labels permitted in [`NetMessage::DesyncAlert`].
pub const MAX_DESYNC_SUBSYSTEMS: usize = 8;

/// Maximum byte length for display names inside [`TeamMatchStats`].
pub const MAX_STAT_NAME_BYTES: usize = 128;

/// Maximum number of commands permitted inside a single [`NetMessage::SurrenderTurn`] frame.
pub const MAX_SURRENDER_TURN_COMMANDS: usize = MAX_TURN_COMMANDS;

/// Maximum byte length for a [`NetMessage::HandshakeReject`] reason string.
pub const MAX_HANDSHAKE_REJECT_BYTES: usize = 16 * 1024;

/// Hard upper bound on concurrent in-flight QUIC handshakes accepted by [`QuicP2pEndpoint`].
pub const MAX_IN_FLIGHT_QUIC_HANDSHAKES: usize = 32;

/// Bounded capacity of completed QUIC connections queued by [`QuicP2pEndpoint`]'s accept pump.
pub const MAX_ACCEPTED_QUIC_CONNECTIONS: usize = 32;

/// Per-connection QUIC handshake timeout enforced by the endpoint-owned accept pump so
/// stalled half-open handshakes cannot occupy in-flight slots indefinitely.
const QUIC_IN_FLIGHT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);

/// Per-peer application handshake ceiling covering initial control-stream open + `HandshakeHello`
/// frame receipt in the accept pump and turn-stream `RWT1`/`RWOK` setup in `accept_peer_inner`.
const QUIC_PEER_APP_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Upper bound on an unauthenticated initial handshake control frame (`HandshakeHello` /
/// `AuthenticatedHello` / `PasswordHello`), bounding pre-auth heap allocation per in-flight peer.
const MAX_HANDSHAKE_FRAME_BYTES: usize = 64 * 1024;

/// Chunk size (`1 MiB`) used transparently for oversized [`NetMessage::StateResyncEpoch`] transfers.
pub const STATE_RESYNC_CHUNK_BYTES: usize = 1024 * 1024;

/// Maximum total reassembled [`NetMessage::StateResyncEpoch`] payload (`64 MiB`) for long matches.
pub const MAX_STATE_RESYNC_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of chunks allowed in a single [`NetMessage::StateResyncEpoch`] transfer.
pub const MAX_STATE_RESYNC_CHUNKS: u32 = 64;

/// Per-chunk read timeout enforced while reassembling a chunked [`NetMessage::StateResyncEpoch`]
/// transfer (prevents control-stream lock starvation despite `5s` QUIC keep-alives).
pub const STATE_RESYNC_CHUNK_TIMEOUT: Duration = Duration::from_secs(10);

/// Total transfer deadline enforced across all chunks of a single [`NetMessage::StateResyncEpoch`]
/// transfer.
pub const STATE_RESYNC_TOTAL_TIMEOUT: Duration = Duration::from_secs(60);

/// Recommended minimum total timeout budget (`6 s`) for [`QuicP2pEndpoint::connect_ticket`] so
/// parallel/staggered LAN + WAN QUIC dialing absorbs non-hairpinning NATs and WAN RTT cleanly.
pub const RECOMMENDED_CONNECT_TIMEOUT: Duration = Duration::from_secs(6);

/// Maximum number of ticket candidate addresses raced per [`QuicP2pEndpoint::connect_ticket`] call.
const MAX_DIAL_CANDIDATES: usize = 16;

/// Stagger interval between consecutive QUIC candidate dial launches in [`QuicP2pEndpoint::connect_ticket`].
const DIAL_CANDIDATE_STAGGER: Duration = Duration::from_millis(75);

/// 8-byte magic header for lightweight UDP NAT hole-punching packets.
pub const UDP_PUNCH_MAGIC: [u8; 8] = *b"RWPUNCH1";

/// 4-byte stream header sent on the dedicated turn bi-stream to open it eagerly over QUIC.
const TURN_STREAM_MAGIC: [u8; 4] = *b"RWT1";

/// 4-byte confirmation written by the guest on the turn stream after verifying `HandshakeAccept`.
const TURN_STREAM_ACK: [u8; 4] = *b"RWOK";

/// BIP-340 Schnorr Proof-of-Possession binding a joining or reconnecting peer's [`PeerId`]
/// to the host's pinned TLS certificate fingerprint (prevents Nostr observers from hijacking
/// another player's slot).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PeerAuthProof {
    /// Session/timestamp nonce committed into the signature.
    pub nonce: u64,
    /// `64`-byte BIP-340 Schnorr signature verifying ownership of the claimed [`PeerId`].
    pub signature: Vec<u8>,
}

/// Compact per-mod digest entry exchanged in the handshake to produce exact mismatch diffs.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModDigestEntry {
    /// Mod identifier (e.g. `"core"`).
    pub mod_id: String,
    /// Semantic version string (e.g. `"0.1.0"`).
    pub version: String,
    /// `64`-char BLAKE3 digest hex of the mod folder.
    pub hash_hex: String,
}

/// Initial handshake hello message sent by a joining peer over the QUIC control stream.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HandshakeHello {
    /// Wire protocol version (`NET_PROTOCOL_VERSION`).
    pub protocol_version: u16,
    /// Joining peer's cryptographic [`PeerId`].
    pub peer_id: PeerId,
    /// Joining player's display callsign.
    pub player_name: String,
    /// Joining peer's map BLAKE3 hash.
    pub map_hash: [u8; 32],
    /// Joining peer's baked mod registry BLAKE3 hash.
    pub mod_bundle_hash: [u8; 32],
    /// Individual loaded mod digests for exact human-readable diffing on mismatch.
    pub mods: Vec<ModDigestEntry>,
}

/// Positive handshake acknowledgement returned by the host peer.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct HandshakeAccept {
    /// Host peer's cryptographic [`PeerId`].
    pub host_peer: PeerId,
    /// Assigned player slot for the joining peer.
    pub assigned_player: PlayerId,
    /// Host map BLAKE3 hash.
    pub map_hash: [u8; 32],
    /// Host mod bundle BLAKE3 hash.
    pub mod_bundle_hash: [u8; 32],
}

/// Wire roster entry synchronized across all `2..=10` lobby peers via
/// [`NetMessage::PeerRosterUpdate`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LobbyPeerEntry {
    /// Assigned deterministic player slot (`PlayerId(0)` = host, `1..=9` = joined peers).
    pub player: PlayerId,
    /// Peer cryptographic identity (`PeerId`, zeroed for host-managed AI slots).
    pub peer_id: PeerId,
    /// Display callsign.
    pub player_name: String,
    /// Assigned team slot (`0..=9`).
    pub team: u8,
    /// Whether this peer passed map & mod BLAKE3 verification.
    pub mod_verified: bool,
    /// Whether this peer is marked Ready in the lobby.
    pub ready: bool,
    /// Whether this peer currently has a live QUIC link (`false` while awaiting reconnect).
    pub connected: bool,
    /// Host-managed AI difficulty code (`Some(0..=5)` for AI slots, `None` for human peers).
    #[serde(deserialize_with = "deserialize_required_option")]
    pub ai_difficulty: Option<u8>,
}

impl LobbyPeerEntry {
    /// Returns `true` when this roster entry represents a host-managed AI commander slot.
    #[must_use]
    pub const fn is_ai(&self) -> bool {
        self.ai_difficulty.is_some()
    }
}

fn deserialize_required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// Authoritative multiplayer lobby & match rules synchronized from Host to Guests via
/// [`NetMessage::LobbyRulesSync`] (live lobby edits) and [`NetMessage::StartMatch`] (launch lock).
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors multiplayer lobby rule flags 1:1 across wire sync"
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MatchRulesSync {
    /// Active game mode identifier (e.g. `"standard_skirmish"`, `"hq_assassination"`, `"income_wars"`).
    pub game_mode_id: String,
    /// Preset rules chosen by the host, included in lobby sync and launch.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub mode_rules: Option<rw_types::ModeRules>,
    /// Starting credits per non-observer player (default `4_000`; `0` allowed for `$0` starts).
    pub starting_credits: u32,
    /// Global income multiplier percentage (`100` = `1.0x`, `150` = `1.5x`, `200` = `2.0x`).
    pub income_multiplier_pct: u32,
    /// Mobile unit cap per player (minimum `1`).
    pub unit_cap_per_team: u32,
    /// Whether nuclear silos, nuclear missiles, and experimental death-nukes are enabled.
    pub nukes_enabled: bool,
    /// Whether allied players on the same team share direct unit control.
    pub shared_control: bool,
    /// Authoritative 3-way Fog-of-War mode (`None`, `Regular`, `Los`).
    pub fog_mode: FogMode,
    /// Default starting army for players without an override.
    pub starting_units: StartingUnitsPreset,
    /// Pre-reveals terrain as `Explored` at match start while keeping live unit visibility
    /// governed by [`Self::fog_mode`] (`revealedMap` lobby option).
    pub revealed_map: bool,
    /// Locks lobby team assignments so only the Host may change player teams (`lockTeams`).
    pub lock_teams: bool,
    /// Authoritative room maximum player capacity (`2..=MAX_MULTIPLAYER_PLAYERS`).
    pub max_players: u8,
    /// Host-selected starting armies keyed by player slot, independent of alliance.
    pub player_starting_units: BTreeMap<u8, StartingUnitsPreset>,
    /// Host-authoritative per-player palette color overrides (`player -> 0..MAX_PLAYER_COLOR_INDICES`).
    pub player_colors: BTreeMap<PlayerId, u8>,
}

impl Default for MatchRulesSync {
    fn default() -> Self {
        Self {
            game_mode_id: String::from("standard_skirmish"),
            mode_rules: None,
            starting_credits: 4_000,
            income_multiplier_pct: 100,
            unit_cap_per_team: 1_000,
            nukes_enabled: true,
            shared_control: false,
            fog_mode: FogMode::Los,
            starting_units: StartingUnitsPreset::Default,
            revealed_map: false,
            lock_teams: false,
            max_players: u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10),
            player_starting_units: BTreeMap::new(),
            player_colors: BTreeMap::new(),
        }
    }
}

/// Live per-team match statistics tracked for the post-match Victory / Defeat stats screen.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TeamMatchStats {
    /// Alliance team identifier.
    pub team: TeamId,
    /// Display commander/faction label.
    pub name: String,
    /// Total units and structures built/completed during the match.
    pub units_built: u32,
    /// Total mobile units destroyed by this team.
    pub units_killed: u32,
    /// Total enemy buildings/structures destroyed by this team.
    pub buildings_killed: u32,
    /// Total enemy experimental units/structures destroyed by this team.
    pub experimentals_killed: u32,
    /// Total mobile units lost by this team.
    pub units_lost: u32,
    /// Total buildings/structures lost by this team.
    pub buildings_lost: u32,
    /// Total experimental units/structures lost by this team.
    pub experimentals_lost: u32,
    /// Total enemy units and structures destroyed by this team (combined legacy counter).
    pub enemies_destroyed: u32,
    /// Cumulative credits earned (starting credits + passive income + reclaim).
    pub total_credits_earned: i64,
}

/// A room password sent only inside the pinned connection, never in a ticket or log.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomPassword(pub String);

impl std::fmt::Debug for RoomPassword {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[redacted]")
    }
}

/// Wire protocol messages transmitted over the reliable QUIC control and turn streams.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum NetMessage {
    /// Joining peer handshake hello with map + mod hashes.
    Hello(HandshakeHello),
    /// Host accepts handshake and assigns player slot.
    HandshakeAccept(HandshakeAccept),
    /// Host rejects handshake with an exact human-readable reason/diff.
    HandshakeReject {
        /// Human-readable rejection reason.
        reason: String,
    },
    /// Lobby text chat message.
    LobbyChat {
        /// Sender peer ID.
        from: PeerId,
        /// Display name.
        sender_name: String,
        /// UTF-8 message body.
        text: String,
    },
    /// Player lobby ready toggle.
    ReadyState {
        /// Peer toggling ready status.
        peer: PeerId,
        /// Ready flag.
        ready: bool,
    },
    /// Match start signal with canonical deterministic seed, map ID, and authoritative rules.
    StartMatch {
        /// Deterministic 64-bit RNG seed.
        seed: u64,
        /// Target map ID.
        map_id: String,
        /// Authoritative match rules locked by the Host at launch.
        rules: MatchRulesSync,
    },
    /// RTT measurement ping.
    Ping {
        /// Monotonic ping nonce.
        nonce: u64,
        /// Sender millisecond timestamp.
        sent_ms: u64,
    },
    /// RTT measurement pong.
    Pong {
        /// Echoed ping nonce.
        nonce: u64,
        /// Echoed sender millisecond timestamp.
        echoed_ms: u64,
    },
    /// Broadcast alert when a peer detects a lockstep checksum desync.
    DesyncAlert(DesyncReport),
    /// Host broadcasts the canonical `2..=10` player lobby roster to all connected peers.
    PeerRosterUpdate {
        /// Canonical roster entries ordered by player slot.
        peers: Vec<LobbyPeerEntry>,
    },
    /// Host notifies remaining peers that a player disconnected mid-lobby or mid-match.
    PeerDisconnected {
        /// Disconnected player slot.
        player: PlayerId,
        /// Disconnected peer cryptographic identity.
        peer: PeerId,
        /// Human-readable disconnect reason.
        reason: String,
    },
    /// Authenticated joining handshake carrying a BIP-340 Schnorr [`PeerAuthProof`] bound to the
    /// host's TLS certificate fingerprint (prevents `PeerId` slot hijacking).
    AuthenticatedHello {
        /// Standard handshake payload.
        hello: HandshakeHello,
        /// BIP-340 Schnorr Proof-of-Possession proving ownership of `hello.peer_id`.
        proof: PeerAuthProof,
    },
    /// Authenticated mid-match reconnect request carrying a BIP-340 Schnorr [`PeerAuthProof`]
    /// bound to the host's TLS certificate fingerprint and room code.
    AuthenticatedReconnectRequest {
        /// Reconnecting peer's cryptographic [`PeerId`].
        peer_id: PeerId,
        /// Display callsign.
        player_name: String,
        /// Target room code.
        room_code: String,
        /// Reconnecting peer's map BLAKE3 hash.
        map_hash: [u8; 32],
        /// Reconnecting peer's baked mod registry BLAKE3 hash.
        mod_bundle_hash: [u8; 32],
        /// BIP-340 Schnorr Proof-of-Possession proving ownership of `peer_id`.
        proof: PeerAuthProof,
    },
    /// Host notifies remaining peers that a player disconnected effective at a synchronized
    /// lockstep `effective_tick`, ensuring all peers purge turns from the exact same tick.
    PeerDisconnectedAtTick {
        /// Disconnected player slot.
        player: PlayerId,
        /// Disconnected peer cryptographic identity.
        peer: PeerId,
        /// Exact lockstep tick at and after which `player`'s turns are dropped.
        effective_tick: Tick,
        /// Human-readable disconnect reason.
        reason: String,
    },
    /// Epoch-fenced low-latency `60 Hz` lockstep turn frame preventing pre-resync in-flight turns
    /// on surviving QUIC streams from poisoning a post-`StateResyncEpoch` lockstep buffer.
    EpochTurn {
        /// Monotonic resync epoch (`0` initially, incremented by Host on every `StateResyncEpoch`).
        epoch: u32,
        /// Lockstep turn payload.
        turn: LockstepTurn,
    },
    /// Host-star relayed epoch-fenced [`LockstepTurn`] forwarded from one peer to all other peers.
    EpochRelayedTurn {
        /// Monotonic resync epoch (`0` initially, incremented by Host on every `StateResyncEpoch`).
        epoch: u32,
        /// Relayed lockstep turn payload.
        turn: LockstepTurn,
    },
    /// Epoch-fenced authoritative [`crate::replay::MatchSave`] snapshot and lockstep alignment
    /// establishing `resync_epoch` across all peers so a reconnecting peer restores bit-identically.
    StateResyncEpoch {
        /// Monotonic resync epoch established by this resync (`>= 1`).
        resync_epoch: u32,
        /// Exact simulation tick captured in `save_bytes` where lockstep resumes.
        target_tick: Tick,
        /// Serialized [`crate::replay::MatchSave::to_bytes`] payload (`RWS1` + postcard + BLAKE3).
        save_bytes: Vec<u8>,
        /// Active player slots participating in the resumed lockstep session.
        players: Vec<PlayerId>,
        /// Active `60 Hz` lockstep input delay window at `target_tick`.
        input_delay_ticks: u32,
    },
    /// Chunked transport envelope for large [`Self::StateResyncEpoch`] payloads exceeding
    /// [`STATE_RESYNC_CHUNK_BYTES`] (transparently chunked/reassembled by [`QuicPeerConnection`]).
    StateResyncEpochChunk {
        /// Monotonic resync epoch established by this resync.
        resync_epoch: u32,
        /// Target simulation tick for the resync transfer.
        target_tick: Tick,
        /// Active player slots at `target_tick` (populated in chunk `0`).
        players: Vec<PlayerId>,
        /// Active lockstep input delay ticks at `target_tick`.
        input_delay_ticks: u32,
        /// Zero-based chunk index (`0..total_chunks`).
        chunk_index: u32,
        /// Total number of chunks (`1..=MAX_STATE_RESYNC_CHUNKS`).
        total_chunks: u32,
        /// Exact total byte length of the reassembled `save_bytes`.
        total_bytes: u64,
        /// BLAKE3 digest of the full reassembled `save_bytes`.
        blake3_digest: [u8; 32],
        /// Raw slice of `save_bytes` for this chunk.
        data: Vec<u8>,
    },
    /// Host broadcasts authoritative lobby rule updates (mode, credits, income, unit cap, nukes,
    /// shared control, fog mode, starting units, revealed map, lock teams) live to all connected
    /// Guests before match launch.
    LobbyRulesSync(MatchRulesSync),
    /// In-game text chat message supporting both All-Chat (`team_only == false`) and
    /// Team-Chat (`team_only == true`), routed over the reliable QUIC control stream.
    InGameChat {
        /// Sender display callsign (bounded by [`MAX_CHAT_SENDER_BYTES`]).
        sender_name: String,
        /// Sender's team identifier for Team-Chat routing and HUD team color badges.
        team: TeamId,
        /// `true` for Team-Only chat (`Shift+Enter` / `Y`), `false` for All-Chat (`Enter` / `T`).
        team_only: bool,
        /// UTF-8 message body (bounded by [`MAX_CHAT_TEXT_BYTES`]).
        text: String,
    },
    /// Host kicks `target_player` from the multiplayer battleroom or live match.
    KickPlayer {
        /// Player slot being kicked (`0..MAX_MULTIPLAYER_PLAYERS`).
        target_player: PlayerId,
        /// Human-readable kick reason (bounded by [`MAX_KICK_REASON_BYTES`]).
        reason: String,
    },
    /// Toggles Observer/Spectator state for `player` in the multiplayer battleroom.
    SetSpectator {
        /// Target player slot (`0..MAX_MULTIPLAYER_PLAYERS`).
        player: PlayerId,
        /// `true` to assign Observer/Spectator mode, `false` to restore as active player.
        spectator: bool,
    },
    /// Host returns all connected peers from a finished or aborted match back to the battleroom.
    ReturnToBattleroom,
    /// Guest requests a team slot change in an unlocked multiplayer battleroom
    /// (`!lock_teams && !match_active`).
    RequestTeamChange {
        /// Requested destination team (`0..MAX_MULTIPLAYER_PLAYERS`).
        team: TeamId,
    },
    /// Authenticated join with an optional room password.
    PasswordHello {
        /// Peer identification and manifest.
        hello: HandshakeHello,
        /// Proof of peer identity.
        proof: PeerAuthProof,
        /// Private room credential.
        password: RoomPassword,
    },
    /// Request a vacant map start without changing authenticated peer identity.
    RequestMove(u8),
    /// Host-selected admission lock and map starts by player.
    RoomSetup {
        /// Reject new participants while allowing authenticated reconnects.
        locked: bool,
        /// Overrides of default map slots.
        starts: BTreeMap<PlayerId, u8>,
    },
    /// Initial turn epoch of the next match on retained connections.
    LaunchEpoch(u32),
    /// Host-only stop before the given turn, or resume on `None`.
    MatchPause(Option<Tick>),
    /// Vote by the authenticated sender in the current match.
    SurrenderVote(u32),
    /// Host sends counts only to the voting team. Zero clears the prompt.
    SurrenderProgress {
        /// Distinct eligible votes.
        votes: u8,
        /// Eligible human commanders.
        eligible: u8,
    },
    /// Delivers the deciding host turn and its concessions in one reliable frame.
    SurrenderTurn {
        /// Lockstep epoch.
        epoch: u32,
        /// Required host turn. It is withheld from the separate turn stream.
        turn: LockstepTurn,
        /// Players whose forces will surrender at this step.
        players: Vec<PlayerId>,
    },
    /// Counters accompanying the next authoritative state restore.
    MatchStatistics {
        /// Snapshot tick.
        tick: Tick,
        /// Final result tick if the match has ended.
        result: Option<Tick>,
        /// Counters by alliance.
        teams: BTreeMap<TeamId, TeamMatchStats>,
        /// Counters by commander.
        players: BTreeMap<PlayerId, TeamMatchStats>,
    },
    /// Guest requests a palette color index change in the pre-launch multiplayer battleroom
    /// (`!match_active`).
    RequestColorChange {
        /// Requested palette color index (`0..MAX_PLAYER_COLOR_INDICES`).
        color_index: u8,
    },
}

/// Validates wire size caps on a peer's handshake hello and optional room password.
///
/// # Errors
/// Returns [`NetError::InvalidFrame`] if `player_name`, `mods`, any [`ModDigestEntry`] field,
/// or `password` exceeds its wire cap.
pub fn validate_handshake_bounds(
    hello: &HandshakeHello,
    password: &RoomPassword,
) -> Result<(), NetError> {
    if hello.player_name.len() > MAX_PLAYER_NAME_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "HandshakeHello player_name {} bytes exceeds MAX_PLAYER_NAME_BYTES ({MAX_PLAYER_NAME_BYTES})",
            hello.player_name.len()
        )));
    }
    if hello.mods.len() > MAX_HANDSHAKE_MODS {
        return Err(NetError::InvalidFrame(format!(
            "HandshakeHello mods count {} exceeds MAX_HANDSHAKE_MODS ({MAX_HANDSHAKE_MODS})",
            hello.mods.len()
        )));
    }
    for entry in &hello.mods {
        if entry.mod_id.len() > MAX_MOD_DIGEST_FIELD_BYTES
            || entry.version.len() > MAX_MOD_DIGEST_FIELD_BYTES
            || entry.hash_hex.len() > MAX_MOD_DIGEST_FIELD_BYTES
        {
            return Err(NetError::InvalidFrame(format!(
                "HandshakeHello ModDigestEntry field exceeds MAX_MOD_DIGEST_FIELD_BYTES ({MAX_MOD_DIGEST_FIELD_BYTES})"
            )));
        }
    }
    if password.0.len() > MAX_ROOM_PASSWORD_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "RoomPassword {} bytes exceeds MAX_ROOM_PASSWORD_BYTES ({MAX_ROOM_PASSWORD_BYTES})",
            password.0.len()
        )));
    }
    Ok(())
}

/// Validates player-slot bounds, command count, per-command ownership/tick invariants, and
/// per-command payload vector bounds on a multiplayer [`LockstepTurn`].
///
/// # Errors
/// Returns [`NetError::InvalidFrame`] if `turn.player` is outside `0..MAX_MULTIPLAYER_PLAYERS`
/// or [`validate_lockstep_turn_commands`] rejects any command in `turn`.
pub fn validate_lockstep_turn_bounds(turn: &LockstepTurn) -> Result<(), NetError> {
    if usize::from(turn.player.0) >= MAX_MULTIPLAYER_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "LockstepTurn player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
            turn.player.0
        )));
    }
    validate_lockstep_turn_commands(turn)
}

fn validate_match_rules_sync_bounds(rules: &MatchRulesSync) -> Result<(), NetError> {
    if rules.game_mode_id.len() > MAX_MOD_DIGEST_FIELD_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "MatchRulesSync game_mode_id {} bytes exceeds MAX_MOD_DIGEST_FIELD_BYTES ({MAX_MOD_DIGEST_FIELD_BYTES})",
            rules.game_mode_id.len()
        )));
    }
    if let Some(mode_rules) = rules.mode_rules
        && !(1..=4).contains(&mode_rules.tech_level_cap)
    {
        return Err(NetError::InvalidFrame(format!(
            "MatchRulesSync mode_rules.tech_level_cap {} out of bounds (1..=4)",
            mode_rules.tech_level_cap
        )));
    }
    let max_mp = u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap_or(10);
    if !(2..=max_mp).contains(&rules.max_players) {
        return Err(NetError::InvalidFrame(format!(
            "MatchRulesSync max_players {} out of bounds (2..={max_mp})",
            rules.max_players
        )));
    }
    if rules.player_starting_units.len() > MAX_MULTIPLAYER_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "MatchRulesSync player_starting_units count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
            rules.player_starting_units.len()
        )));
    }
    for &slot in rules.player_starting_units.keys() {
        if usize::from(slot) >= MAX_MULTIPLAYER_PLAYERS {
            return Err(NetError::InvalidFrame(format!(
                "MatchRulesSync player_starting_units slot P{slot} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})"
            )));
        }
    }
    if rules.player_colors.len() > MAX_MULTIPLAYER_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "MatchRulesSync player_colors count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
            rules.player_colors.len()
        )));
    }
    for (&player, &color_index) in &rules.player_colors {
        if usize::from(player.0) >= MAX_MULTIPLAYER_PLAYERS {
            return Err(NetError::InvalidFrame(format!(
                "MatchRulesSync player_colors slot P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                player.0
            )));
        }
        if usize::from(color_index) >= MAX_PLAYER_COLOR_INDICES {
            return Err(NetError::InvalidFrame(format!(
                "MatchRulesSync player_colors color_index {color_index} for P{} out of bounds (0..{MAX_PLAYER_COLOR_INDICES})",
                player.0
            )));
        }
    }
    Ok(())
}

impl NetMessage {
    /// Validates wire size caps and player-slot bounds on handshake, chat, battleroom,
    /// desync, statistics, and surrender control messages.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if a string or collection exceeds its cap, a player or
    /// team slot is outside `0..MAX_MULTIPLAYER_PLAYERS`, or command ownership is inconsistent.
    #[expect(
        clippy::too_many_lines,
        reason = "validates wire bounds across all bounded NetMessage control variants"
    )]
    pub fn validate_control_bounds(&self) -> Result<(), NetError> {
        match self {
            Self::Hello(hello) => validate_handshake_bounds(hello, &RoomPassword::default())?,
            Self::AuthenticatedHello { hello, proof } => {
                validate_handshake_bounds(hello, &RoomPassword::default())?;
                if proof.signature.len() > 64 {
                    return Err(NetError::InvalidFrame(format!(
                        "AuthenticatedHello proof signature {} bytes exceeds 64",
                        proof.signature.len()
                    )));
                }
            }
            Self::PasswordHello {
                hello,
                proof,
                password,
            } => {
                validate_handshake_bounds(hello, password)?;
                if proof.signature.len() > 64 {
                    return Err(NetError::InvalidFrame(format!(
                        "PasswordHello proof signature {} bytes exceeds 64",
                        proof.signature.len()
                    )));
                }
            }
            Self::HandshakeReject { reason } if reason.len() > MAX_HANDSHAKE_REJECT_BYTES => {
                return Err(NetError::InvalidFrame(format!(
                    "HandshakeReject reason {} bytes exceeds MAX_HANDSHAKE_REJECT_BYTES ({MAX_HANDSHAKE_REJECT_BYTES})",
                    reason.len()
                )));
            }
            Self::LobbyChat {
                sender_name, text, ..
            } => {
                if sender_name.len() > MAX_CHAT_SENDER_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "LobbyChat sender_name {} bytes exceeds MAX_CHAT_SENDER_BYTES ({MAX_CHAT_SENDER_BYTES})",
                        sender_name.len()
                    )));
                }
                if text.len() > MAX_CHAT_TEXT_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "LobbyChat text {} bytes exceeds MAX_CHAT_TEXT_BYTES ({MAX_CHAT_TEXT_BYTES})",
                        text.len()
                    )));
                }
            }
            Self::InGameChat {
                sender_name,
                team,
                team_only,
                text,
            } => {
                // Combatant teams are `0..MAX_MULTIPLAYER_PLAYERS`; spectator-only chat uses
                // `TeamId(255)` with `team_only == true` so spectator remarks stay isolated
                // from active combatant team channels.
                let is_spectator_chat = *team == TeamId(255) && *team_only;
                if usize::from(team.0) >= MAX_MULTIPLAYER_PLAYERS && !is_spectator_chat {
                    return Err(NetError::InvalidFrame(format!(
                        "InGameChat team T{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                        team.0
                    )));
                }
                if sender_name.len() > MAX_CHAT_SENDER_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "InGameChat sender_name {} bytes exceeds MAX_CHAT_SENDER_BYTES ({MAX_CHAT_SENDER_BYTES})",
                        sender_name.len()
                    )));
                }
                if text.len() > MAX_CHAT_TEXT_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "InGameChat text {} bytes exceeds MAX_CHAT_TEXT_BYTES ({MAX_CHAT_TEXT_BYTES})",
                        text.len()
                    )));
                }
            }
            Self::StartMatch { map_id, rules, .. } => {
                if map_id.len() > MAX_MOD_DIGEST_FIELD_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "StartMatch map_id {} bytes exceeds MAX_MOD_DIGEST_FIELD_BYTES ({MAX_MOD_DIGEST_FIELD_BYTES})",
                        map_id.len()
                    )));
                }
                validate_match_rules_sync_bounds(rules)?;
            }
            Self::LobbyRulesSync(rules) => {
                validate_match_rules_sync_bounds(rules)?;
            }
            Self::PeerDisconnected { player, reason, .. }
            | Self::PeerDisconnectedAtTick { player, reason, .. } => {
                if usize::from(player.0) >= MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "PeerDisconnected player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                        player.0
                    )));
                }
                if reason.len() > MAX_KICK_REASON_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "PeerDisconnected reason {} bytes exceeds MAX_KICK_REASON_BYTES ({MAX_KICK_REASON_BYTES})",
                        reason.len()
                    )));
                }
            }
            Self::StateResyncEpoch { players, .. }
            | Self::StateResyncEpochChunk { players, .. } => {
                if players.len() > MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "StateResyncEpoch players count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
                        players.len()
                    )));
                }
                for &player in players {
                    if usize::from(player.0) >= MAX_MULTIPLAYER_PLAYERS {
                        return Err(NetError::InvalidFrame(format!(
                            "StateResyncEpoch player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            player.0
                        )));
                    }
                }
            }
            Self::DesyncAlert(report) => {
                if report.diverged_subsystems.len() > MAX_DESYNC_SUBSYSTEMS {
                    return Err(NetError::InvalidFrame(format!(
                        "DesyncAlert diverged_subsystems count {} exceeds MAX_DESYNC_SUBSYSTEMS ({MAX_DESYNC_SUBSYSTEMS})",
                        report.diverged_subsystems.len()
                    )));
                }
                if usize::from(report.peer_a.0) >= MAX_MULTIPLAYER_PLAYERS
                    || usize::from(report.peer_b.0) >= MAX_MULTIPLAYER_PLAYERS
                {
                    return Err(NetError::InvalidFrame(format!(
                        "DesyncAlert peer slots (P{}, P{}) out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                        report.peer_a.0, report.peer_b.0
                    )));
                }
            }
            Self::PeerRosterUpdate { peers } => {
                if peers.len() > MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "PeerRosterUpdate peers count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
                        peers.len()
                    )));
                }
                for entry in peers {
                    if usize::from(entry.player.0) >= MAX_MULTIPLAYER_PLAYERS {
                        return Err(NetError::InvalidFrame(format!(
                            "PeerRosterUpdate player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            entry.player.0
                        )));
                    }
                    if usize::from(entry.team) >= MAX_MULTIPLAYER_PLAYERS {
                        return Err(NetError::InvalidFrame(format!(
                            "PeerRosterUpdate team {} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            entry.team
                        )));
                    }
                    if entry.player_name.len() > MAX_PLAYER_NAME_BYTES {
                        return Err(NetError::InvalidFrame(format!(
                            "PeerRosterUpdate player_name {} bytes exceeds MAX_PLAYER_NAME_BYTES ({MAX_PLAYER_NAME_BYTES})",
                            entry.player_name.len()
                        )));
                    }
                    if let Some(diff_code) = entry.ai_difficulty
                        && diff_code > MAX_AI_DIFFICULTY_CODE
                    {
                        return Err(NetError::InvalidFrame(format!(
                            "PeerRosterUpdate ai_difficulty {diff_code} for P{} out of bounds (0..={MAX_AI_DIFFICULTY_CODE})",
                            entry.player.0
                        )));
                    }
                }
            }
            Self::AuthenticatedReconnectRequest {
                player_name,
                room_code,
                proof,
                ..
            } => {
                if player_name.len() > MAX_PLAYER_NAME_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "AuthenticatedReconnectRequest player_name {} bytes exceeds MAX_PLAYER_NAME_BYTES ({MAX_PLAYER_NAME_BYTES})",
                        player_name.len()
                    )));
                }
                if room_code.len() > MAX_ROOM_CODE_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "AuthenticatedReconnectRequest room_code {} bytes exceeds MAX_ROOM_CODE_BYTES ({MAX_ROOM_CODE_BYTES})",
                        room_code.len()
                    )));
                }
                if proof.signature.len() > 64 {
                    return Err(NetError::InvalidFrame(format!(
                        "AuthenticatedReconnectRequest proof signature {} bytes exceeds 64",
                        proof.signature.len()
                    )));
                }
            }
            Self::KickPlayer {
                target_player,
                reason,
            } => {
                if usize::from(target_player.0) >= MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "KickPlayer target_player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                        target_player.0
                    )));
                }
                if reason.len() > MAX_KICK_REASON_BYTES {
                    return Err(NetError::InvalidFrame(format!(
                        "KickPlayer reason {} bytes exceeds MAX_KICK_REASON_BYTES ({MAX_KICK_REASON_BYTES})",
                        reason.len()
                    )));
                }
            }
            Self::SetSpectator { player, .. }
                if usize::from(player.0) >= MAX_MULTIPLAYER_PLAYERS =>
            {
                return Err(NetError::InvalidFrame(format!(
                    "SetSpectator player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                    player.0
                )));
            }
            Self::RequestTeamChange { team } if usize::from(team.0) >= MAX_MULTIPLAYER_PLAYERS => {
                return Err(NetError::InvalidFrame(format!(
                    "RequestTeamChange team {} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                    team.0
                )));
            }
            Self::RequestColorChange { color_index }
                if usize::from(*color_index) >= MAX_PLAYER_COLOR_INDICES =>
            {
                return Err(NetError::InvalidFrame(format!(
                    "RequestColorChange color_index {color_index} out of bounds (0..{MAX_PLAYER_COLOR_INDICES})"
                )));
            }
            Self::RequestMove(start) if usize::from(*start) >= MAX_MULTIPLAYER_PLAYERS => {
                return Err(NetError::InvalidFrame(format!(
                    "RequestMove start slot {start} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})"
                )));
            }
            Self::RoomSetup { starts, .. } => {
                if starts.len() > MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "RoomSetup starts count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
                        starts.len()
                    )));
                }
                for (&player, &start) in starts {
                    if usize::from(player.0) >= MAX_MULTIPLAYER_PLAYERS {
                        return Err(NetError::InvalidFrame(format!(
                            "RoomSetup player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            player.0
                        )));
                    }
                    if usize::from(start) >= MAX_MULTIPLAYER_PLAYERS {
                        return Err(NetError::InvalidFrame(format!(
                            "RoomSetup start slot {start} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})"
                        )));
                    }
                }
            }
            Self::SurrenderTurn { turn, players, .. } => {
                if players.len() > MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "SurrenderTurn players count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
                        players.len()
                    )));
                }
                for &player in players {
                    if usize::from(player.0) >= MAX_MULTIPLAYER_PLAYERS {
                        return Err(NetError::InvalidFrame(format!(
                            "SurrenderTurn player P{} out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            player.0
                        )));
                    }
                }
                validate_lockstep_turn_bounds(turn)?;
            }
            Self::MatchStatistics { teams, players, .. } => {
                if teams.len() > MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "MatchStatistics teams count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
                        teams.len()
                    )));
                }
                if players.len() > MAX_MULTIPLAYER_PLAYERS {
                    return Err(NetError::InvalidFrame(format!(
                        "MatchStatistics players count {} exceeds MAX_MULTIPLAYER_PLAYERS ({MAX_MULTIPLAYER_PLAYERS})",
                        players.len()
                    )));
                }
                for (&team_id, stats) in teams {
                    if usize::from(team_id.0) >= MAX_MULTIPLAYER_PLAYERS
                        || usize::from(stats.team.0) >= MAX_MULTIPLAYER_PLAYERS
                    {
                        return Err(NetError::InvalidFrame(format!(
                            "MatchStatistics team slot ({}, {}) out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            team_id.0, stats.team.0
                        )));
                    }
                    if stats.name.len() > MAX_STAT_NAME_BYTES {
                        return Err(NetError::InvalidFrame(format!(
                            "MatchStatistics team name {} bytes exceeds MAX_STAT_NAME_BYTES ({MAX_STAT_NAME_BYTES})",
                            stats.name.len()
                        )));
                    }
                }
                for (&player_id, stats) in players {
                    if usize::from(player_id.0) >= MAX_MULTIPLAYER_PLAYERS
                        || usize::from(stats.team.0) >= MAX_MULTIPLAYER_PLAYERS
                    {
                        return Err(NetError::InvalidFrame(format!(
                            "MatchStatistics player/team slot (P{}, T{}) out of bounds (0..{MAX_MULTIPLAYER_PLAYERS})",
                            player_id.0, stats.team.0
                        )));
                    }
                    if stats.name.len() > MAX_STAT_NAME_BYTES {
                        return Err(NetError::InvalidFrame(format!(
                            "MatchStatistics player name {} bytes exceeds MAX_STAT_NAME_BYTES ({MAX_STAT_NAME_BYTES})",
                            stats.name.len()
                        )));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Ephemeral `rcgen` TLS certificate + private key pinned to a [`PeerId`], optionally carrying
/// the peer's [`NostrKeypair`] for BIP-340 Schnorr Proof-of-Possession authentication.
#[derive(Clone)]
pub struct PeerIdentity {
    peer_id: PeerId,
    cert_der: Vec<u8>,
    key_der: Vec<u8>,
    cert_fingerprint: [u8; 32],
    signing_keypair: Option<NostrKeypair>,
}

impl fmt::Debug for PeerIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PeerIdentity")
            .field("peer_id", &self.peer_id)
            .field("cert_fingerprint", &hex32(&self.cert_fingerprint))
            .field("has_signing_keypair", &self.signing_keypair.is_some())
            .finish_non_exhaustive()
    }
}

impl PeerIdentity {
    /// Generates an ephemeral self-signed `rcgen` TLS certificate bound to `peer_id`.
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if `rcgen` certificate generation fails.
    pub fn generate(peer_id: PeerId) -> Result<Self, NetError> {
        let san_host = peer_server_name(peer_id);
        let certified =
            rcgen::generate_simple_self_signed(vec![san_host, String::from("localhost")])
                .map_err(|err| NetError::Crypto(format!("rcgen cert generation failed: {err}")))?;
        let cert_der = certified.cert.der().to_vec();
        let key_der = certified.signing_key.serialize_der();
        let cert_fingerprint = *blake3::hash(&cert_der).as_bytes();
        Ok(Self {
            peer_id,
            cert_der,
            key_der,
            cert_fingerprint,
            signing_keypair: None,
        })
    }

    /// Generates an ephemeral TLS identity paired with `keypair` so handshakes and reconnect
    /// requests automatically attach a cryptographic BIP-340 Schnorr Proof-of-Possession.
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if certificate generation fails.
    pub fn generate_authenticated(keypair: NostrKeypair) -> Result<Self, NetError> {
        let mut id = Self::generate(keypair.peer_id())?;
        id.signing_keypair = Some(keypair);
        Ok(id)
    }

    /// Returns the attached signing keypair if this identity supports Schnorr `PoP` authentication.
    #[must_use]
    pub const fn signing_keypair(&self) -> Option<&NostrKeypair> {
        self.signing_keypair.as_ref()
    }

    /// Returns the peer's [`PeerId`].
    #[must_use]
    pub const fn peer_id(&self) -> PeerId {
        self.peer_id
    }

    /// Returns the `32`-byte BLAKE3 fingerprint of the DER-encoded TLS certificate.
    #[must_use]
    pub const fn cert_fingerprint(&self) -> [u8; 32] {
        self.cert_fingerprint
    }

    /// Builds a `quinn::ServerConfig` using this ephemeral TLS certificate.
    ///
    /// # Errors
    /// Returns [`NetError::Crypto`] if `rustls` or `quinn` server config construction fails.
    pub fn build_server_config(&self) -> Result<quinn::ServerConfig, NetError> {
        ensure_rustls_provider();
        let provider = Arc::new(ring_crypto_provider());
        let cert = CertificateDer::from(self.cert_der.clone());
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(self.key_der.clone()));

        let mut tls_cfg = quinn::rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|err| NetError::Crypto(format!("TLS server protocol config failed: {err}")))?
            .with_no_client_auth()
            .with_single_cert(vec![cert], key)
            .map_err(|err| NetError::Crypto(format!("TLS server cert setup failed: {err}")))?;
        tls_cfg.alpn_protocols = vec![RW_QUIC_ALPN.to_vec()];

        let quic_tls = QuicServerConfig::try_from(tls_cfg)
            .map_err(|err| NetError::Crypto(format!("QuicServerConfig init failed: {err}")))?;
        let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_tls));
        let mut transport = TransportConfig::default();
        transport.keep_alive_interval(Some(Duration::from_secs(5)));
        transport.max_idle_timeout(Some(
            quinn::IdleTimeout::try_from(Duration::from_secs(30))
                .map_err(|err| NetError::Transport(err.to_string()))?,
        ));
        server_cfg.transport_config(Arc::new(transport));
        Ok(server_cfg)
    }
}

/// Builds a `quinn::ClientConfig` that pins the remote peer's exact `32`-byte BLAKE3 cert hash.
///
/// # Errors
/// Returns [`NetError::Crypto`] if TLS client config construction fails.
pub fn build_pinned_client_config(
    expected_cert_fingerprint: [u8; 32],
) -> Result<quinn::ClientConfig, NetError> {
    ensure_rustls_provider();
    let provider = Arc::new(ring_crypto_provider());
    let verifier = Arc::new(PinnedFingerprintVerifier::new(
        expected_cert_fingerprint,
        Arc::clone(&provider),
    ));

    let mut tls_cfg = quinn::rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| NetError::Crypto(format!("TLS client protocol config failed: {err}")))?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    tls_cfg.alpn_protocols = vec![RW_QUIC_ALPN.to_vec()];

    let quic_tls = QuicClientConfig::try_from(tls_cfg)
        .map_err(|err| NetError::Crypto(format!("QuicClientConfig init failed: {err}")))?;
    let mut client_cfg = quinn::ClientConfig::new(Arc::new(quic_tls));
    let mut transport = TransportConfig::default();
    transport.keep_alive_interval(Some(Duration::from_secs(5)));
    transport.max_idle_timeout(Some(
        quinn::IdleTimeout::try_from(Duration::from_secs(30))
            .map_err(|err| NetError::Transport(err.to_string()))?,
    ));
    client_cfg.transport_config(Arc::new(transport));
    Ok(client_cfg)
}

/// Custom `rustls` certificate verifier that enforces exact BLAKE3 certificate fingerprint pinning
/// while still cryptographically verifying TLS 1.3 handshake signatures.
#[derive(Debug)]
struct PinnedFingerprintVerifier {
    expected_fingerprint: [u8; 32],
    provider: Arc<CryptoProvider>,
}

impl PinnedFingerprintVerifier {
    const fn new(expected_fingerprint: [u8; 32], provider: Arc<CryptoProvider>) -> Self {
        Self {
            expected_fingerprint,
            provider,
        }
    }
}

impl ServerCertVerifier for PinnedFingerprintVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, RustlsError> {
        let actual = *blake3::hash(end_entity.as_ref()).as_bytes();
        if actual == self.expected_fingerprint {
            Ok(ServerCertVerified::assertion())
        } else {
            Err(RustlsError::InvalidCertificate(
                CertificateError::ApplicationVerificationFailure,
            ))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, RustlsError> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Detects the host's primary non-loopback LAN IPv4 address via a zero-packet UDP route lookup.
///
/// Returns `None` if the host has no active non-loopback IPv4 route (fully offline).
#[must_use]
pub fn detect_lan_ipv4() -> Option<Ipv4Addr> {
    let sock = StdUdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    for probe in ["192.0.2.1:80", "198.51.100.1:80", "10.255.255.254:80"] {
        if sock.connect(probe).is_ok()
            && let Ok(SocketAddr::V4(v4)) = sock.local_addr()
        {
            let ip = *v4.ip();
            if !ip.is_loopback() && !ip.is_unspecified() {
                return Some(ip);
            }
        }
    }
    None
}

/// Derives the deterministic SNI hostname associated with a [`PeerId`].
#[must_use]
pub fn peer_server_name(peer_id: PeerId) -> String {
    let hex = peer_id.to_hex();
    let short = hex.get(..24).unwrap_or("peer");
    format!("p-{short}.rw.local")
}

/// Formats an exact human-readable diff explaining why two peers' mod bundles disagreed.
#[must_use]
pub fn format_mod_mismatch_diff(
    expected_hash: [u8; 32],
    actual_hash: [u8; 32],
    expected_mods: &[ModDigestEntry],
    actual_mods: &[ModDigestEntry],
) -> String {
    let mut lines = vec![format!(
        "mod bundle BLAKE3 mismatch: host={} vs peer={}",
        hex32(&expected_hash),
        hex32(&actual_hash)
    )];

    let exp_map: BTreeMap<&str, &ModDigestEntry> = expected_mods
        .iter()
        .map(|m| (m.mod_id.as_str(), m))
        .collect();
    let act_map: BTreeMap<&str, &ModDigestEntry> =
        actual_mods.iter().map(|m| (m.mod_id.as_str(), m)).collect();

    let mut any_mod_diff = false;
    for (id, exp) in &exp_map {
        match act_map.get(id) {
            None => {
                any_mod_diff = true;
                lines.push(format!(
                    "  - missing mod '{id}' v{} (host hash {})",
                    exp.version, exp.hash_hex
                ));
            }
            Some(act) => {
                let hash_differs = act.hash_hex != exp.hash_hex;
                let version_differs = !exp.version.is_empty()
                    && !act.version.is_empty()
                    && act.version != exp.version;
                if hash_differs {
                    any_mod_diff = true;
                    lines.push(format!(
                        "  ~ mod '{id}' differs (content bytes differ): host v{} ({}) vs peer v{} ({})",
                        exp.version, exp.hash_hex, act.version, act.hash_hex
                    ));
                } else if version_differs {
                    any_mod_diff = true;
                    lines.push(format!(
                        "  ~ mod '{id}' differs: host v{} ({}) vs peer v{} ({})",
                        exp.version, exp.hash_hex, act.version, act.hash_hex
                    ));
                }
            }
        }
    }
    for (id, act) in &act_map {
        if !exp_map.contains_key(id) {
            any_mod_diff = true;
            lines.push(format!(
                "  + extra mod '{id}' v{} (peer hash {})",
                act.version, act.hash_hex
            ));
        }
    }
    if exp_map.len() == act_map.len() && exp_map.keys().eq(act_map.keys()) {
        let host_order: Vec<&str> = expected_mods.iter().map(|m| m.mod_id.as_str()).collect();
        let peer_order: Vec<&str> = actual_mods.iter().map(|m| m.mod_id.as_str()).collect();
        if host_order != peer_order {
            any_mod_diff = true;
            lines.push(format!(
                "  ! load order differs: host=[{}] vs peer=[{}]",
                host_order.join(", "),
                peer_order.join(", ")
            ));
        }
    }
    if !any_mod_diff && expected_hash != actual_hash {
        lines.push(String::from(
            "  ! mod file hashes match identically; mismatch is due to a baked registry serialization/schema format difference (not changed mod bytes)",
        ));
    }
    lines.join("\n")
}

/// Verifies that a joining peer's [`HandshakeHello`] matches the host's map & mod digests.
///
/// # Errors
/// Returns [`NetError::InvalidFrame`], [`NetError::MapHashMismatch`], or
/// [`NetError::ModRegistryMismatch`] with an exact human-readable diff on mismatch.
pub fn verify_handshake(
    hello: &HandshakeHello,
    expected_map_hash: [u8; 32],
    expected_mod_hash: [u8; 32],
    expected_mods: &[ModDigestEntry],
) -> Result<(), NetError> {
    if hello.protocol_version != NET_PROTOCOL_VERSION {
        return Err(NetError::InvalidFrame(format!(
            "protocol version mismatch: host={NET_PROTOCOL_VERSION}, peer={}",
            hello.protocol_version
        )));
    }
    if hello.map_hash != expected_map_hash {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&expected_map_hash),
            actual: hex32(&hello.map_hash),
        });
    }
    if hello.mod_bundle_hash != expected_mod_hash {
        let diff = format_mod_mismatch_diff(
            expected_mod_hash,
            hello.mod_bundle_hash,
            expected_mods,
            &hello.mods,
        );
        return Err(NetError::ModRegistryMismatch { diff });
    }
    Ok(())
}

/// Validates a [`NetMessage::AuthenticatedReconnectRequest`] payload against the host's active
/// room code, map hash, and baked mod registry hash before transmitting a
/// [`NetMessage::StateResyncEpoch`].
///
/// # Errors
/// Returns [`NetError::HandshakeRejected`], [`NetError::MapHashMismatch`], or
/// [`NetError::ModRegistryMismatch`] on mismatch.
pub fn verify_reconnect_request(
    expected_room_code: &str,
    expected_map_hash: [u8; 32],
    expected_mod_hash: [u8; 32],
    room_code: &str,
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
) -> Result<(), NetError> {
    if room_code != expected_room_code {
        return Err(NetError::HandshakeRejected {
            reason: format!(
                "reconnect room code mismatch: expected '{expected_room_code}', got '{room_code}'"
            ),
        });
    }
    if map_hash != expected_map_hash {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&expected_map_hash),
            actual: hex32(&map_hash),
        });
    }
    if mod_bundle_hash != expected_mod_hash {
        let diff = format_mod_mismatch_diff(expected_mod_hash, mod_bundle_hash, &[], &[]);
        return Err(NetError::ModRegistryMismatch { diff });
    }
    Ok(())
}

fn compute_handshake_pop_digest(
    peer_id: PeerId,
    host_cert_fingerprint: [u8; 32],
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
    nonce: u64,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"rw-handshake-pop-v1");
    hasher.update(peer_id.0);
    hasher.update(host_cert_fingerprint);
    hasher.update(map_hash);
    hasher.update(mod_bundle_hash);
    hasher.update(nonce.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(digest.as_slice());
    out
}

fn compute_reconnect_pop_digest(
    peer_id: PeerId,
    host_cert_fingerprint: [u8; 32],
    room_code: &str,
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
    nonce: u64,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"rw-reconnect-pop-v1");
    hasher.update(peer_id.0);
    hasher.update(host_cert_fingerprint);
    hasher.update((room_code.len() as u64).to_le_bytes());
    hasher.update(room_code.as_bytes());
    hasher.update(map_hash);
    hasher.update(mod_bundle_hash);
    hasher.update(nonce.to_le_bytes());
    let digest = hasher.finalize();
    let mut out = [0_u8; 32];
    out.copy_from_slice(digest.as_slice());
    out
}

fn verify_schnorr_pop(
    peer_id: PeerId,
    digest: &[u8; 32],
    proof: &PeerAuthProof,
) -> Result<(), NetError> {
    let vk = VerifyingKey::from_slice(&peer_id.0)
        .map_err(|err| NetError::Crypto(format!("invalid peer_id pubkey for PoP: {err}")))?;
    let sig = Signature::try_from(proof.signature.as_slice())
        .map_err(|err| NetError::Crypto(format!("invalid PoP Schnorr signature length: {err}")))?;
    vk.verify_raw(digest, &sig)
        .map_err(|err| NetError::Crypto(format!("peer PoP Schnorr verification failed: {err}")))
}

/// Signs a BIP-340 Schnorr Proof-of-Possession binding `keypair.peer_id()` to the host's
/// TLS certificate fingerprint and match digests for [`NetMessage::AuthenticatedHello`].
///
/// # Errors
/// Returns [`NetError::Crypto`] if Schnorr signing fails.
pub fn sign_handshake_proof(
    keypair: &NostrKeypair,
    host_cert_fingerprint: [u8; 32],
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
    nonce: u64,
) -> Result<PeerAuthProof, NetError> {
    let digest = compute_handshake_pop_digest(
        keypair.peer_id(),
        host_cert_fingerprint,
        map_hash,
        mod_bundle_hash,
        nonce,
    );
    let sig = keypair.sign_event_id(&digest)?;
    Ok(PeerAuthProof {
        nonce,
        signature: sig.to_vec(),
    })
}

/// Verifies a [`PeerAuthProof`] attached to [`NetMessage::AuthenticatedHello`].
///
/// # Errors
/// Returns [`NetError::Crypto`] if the peer's public key or Schnorr signature is invalid.
pub fn verify_handshake_proof(
    peer_id: PeerId,
    host_cert_fingerprint: [u8; 32],
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
    proof: &PeerAuthProof,
) -> Result<(), NetError> {
    let digest = compute_handshake_pop_digest(
        peer_id,
        host_cert_fingerprint,
        map_hash,
        mod_bundle_hash,
        proof.nonce,
    );
    verify_schnorr_pop(peer_id, &digest, proof)
}

/// Signs a BIP-340 Schnorr Proof-of-Possession for [`NetMessage::AuthenticatedReconnectRequest`]
/// so public Nostr observers cannot hijack a disconnected player's slot.
///
/// # Errors
/// Returns [`NetError::Crypto`] if Schnorr signing fails.
pub fn sign_reconnect_proof(
    keypair: &NostrKeypair,
    host_cert_fingerprint: [u8; 32],
    room_code: &str,
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
    nonce: u64,
) -> Result<PeerAuthProof, NetError> {
    let digest = compute_reconnect_pop_digest(
        keypair.peer_id(),
        host_cert_fingerprint,
        room_code,
        map_hash,
        mod_bundle_hash,
        nonce,
    );
    let sig = keypair.sign_event_id(&digest)?;
    Ok(PeerAuthProof {
        nonce,
        signature: sig.to_vec(),
    })
}

/// Verifies an authenticated reconnect request's room/map/mod digests AND BIP-340 Schnorr `PoP`.
///
/// # Errors
/// Returns [`NetError::Crypto`], [`NetError::HandshakeRejected`], [`NetError::MapHashMismatch`],
/// or [`NetError::ModRegistryMismatch`] on verification failure.
#[expect(
    clippy::too_many_arguments,
    reason = "complete cryptographic verification of authenticated reconnect request fields"
)]
pub fn verify_authenticated_reconnect_request(
    peer_id: PeerId,
    host_cert_fingerprint: [u8; 32],
    expected_room_code: &str,
    expected_map_hash: [u8; 32],
    expected_mod_hash: [u8; 32],
    room_code: &str,
    map_hash: [u8; 32],
    mod_bundle_hash: [u8; 32],
    proof: &PeerAuthProof,
) -> Result<(), NetError> {
    verify_reconnect_request(
        expected_room_code,
        expected_map_hash,
        expected_mod_hash,
        room_code,
        map_hash,
        mod_bundle_hash,
    )?;
    let digest = compute_reconnect_pop_digest(
        peer_id,
        host_cert_fingerprint,
        room_code,
        map_hash,
        mod_bundle_hash,
        proof.nonce,
    );
    verify_schnorr_pop(peer_id, &digest, proof)
}

/// Builds a lightweight UDP NAT hole-punching packet for simultaneous endpoint punching.
#[must_use]
pub fn encode_udp_punch_packet(room_code: &str, peer_id: PeerId, nonce: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(UDP_PUNCH_MAGIC.len() + 32 + 8 + room_code.len());
    out.extend_from_slice(&UDP_PUNCH_MAGIC);
    out.extend_from_slice(&peer_id.0);
    out.extend_from_slice(&nonce.to_le_bytes());
    out.extend_from_slice(room_code.as_bytes());
    out
}

/// Sends a burst of lightweight UDP hole-punching packets from `socket` to candidate endpoints
/// before starting the QUIC handshake on the same local UDP port.
///
/// # Errors
/// Returns [`NetError::Io`] if sending fails on all attempts.
pub async fn send_udp_hole_punch_burst(
    socket: &StdUdpSocket,
    targets: &[SocketAddr],
    room_code: &str,
    peer_id: PeerId,
    bursts: u8,
    interval: Duration,
) -> Result<usize, NetError> {
    if targets.is_empty() || bursts == 0 {
        return Ok(0);
    }
    let local_is_v6 = socket.local_addr().is_ok_and(|addr| addr.is_ipv6());
    let local_dual_stack =
        local_is_v6 && socket2::SockRef::from(socket).only_v6().ok() == Some(false);
    let mut sent_total = 0_usize;
    let mut last_io_err: Option<std::io::Error> = None;
    for attempt in 0..bursts {
        let packet = encode_udp_punch_packet(room_code, peer_id, u64::from(attempt));
        for &target in targets {
            let effective = match (local_is_v6, local_dual_stack, target) {
                (true, true, SocketAddr::V4(v4)) => {
                    SocketAddr::V6(SocketAddrV6::new(v4.ip().to_ipv6_mapped(), v4.port(), 0, 0))
                }
                (false, _, SocketAddr::V6(v6)) => v6.ip().to_ipv4_mapped().map_or(target, |v4| {
                    SocketAddr::V4(SocketAddrV4::new(v4, v6.port()))
                }),
                _ => target,
            };
            match socket.send_to(&packet, effective) {
                Ok(_) => sent_total = sent_total.saturating_add(1),
                Err(err) => last_io_err = Some(err),
            }
        }
        if attempt + 1 < bursts {
            tokio::time::sleep(interval).await;
        }
    }
    if sent_total == 0
        && let Some(err) = last_io_err
    {
        return Err(NetError::Io(err));
    }
    Ok(sent_total)
}

/// Authenticated direct P2P QUIC peer link with separated control and lockstep turn streams.
#[derive(Debug)]
pub struct QuicPeerConnection {
    connection: Connection,
    remote_peer: PeerId,
    remote_player_name: String,
    assigned_player: PlayerId,
    /// `true` when this side accepted the connection as Host (so `recv_turn_with_epoch` enforces
    /// `turn.player == assigned_player` and rejects client-sent `EpochRelayedTurn`).
    is_host_side: bool,
    /// `true` when the remote peer proved cryptographic ownership of `remote_peer` via
    /// BIP-340 Schnorr Proof-of-Possession during handshake.
    peer_authenticated: bool,
    control_send: Mutex<SendStream>,
    control_recv: Mutex<RecvStream>,
    turn_send: Mutex<SendStream>,
    turn_recv: Mutex<RecvStream>,
}

impl QuicPeerConnection {
    /// Returns the authenticated remote peer's [`PeerId`].
    #[must_use]
    pub const fn remote_peer(&self) -> PeerId {
        self.remote_peer
    }

    /// Returns the remote peer's display callsign provided during handshake.
    #[must_use]
    pub fn remote_player_name(&self) -> &str {
        &self.remote_player_name
    }

    /// Returns the [`PlayerId`] assigned to this connection during handshake.
    #[must_use]
    pub const fn assigned_player(&self) -> PlayerId {
        self.assigned_player
    }

    /// Returns `true` if the remote peer passed BIP-340 Schnorr Proof-of-Possession during handshake.
    #[must_use]
    pub const fn is_peer_authenticated(&self) -> bool {
        self.peer_authenticated
    }

    /// Returns `true` if the underlying QUIC connection has already closed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.connection.close_reason().is_some()
    }

    /// Returns the remote UDP socket address.
    #[must_use]
    pub fn remote_address(&self) -> SocketAddr {
        self.connection.remote_address()
    }

    /// Returns the current QUIC smoothed RTT estimate in milliseconds.
    #[must_use]
    pub fn rtt_ms(&self) -> u32 {
        u32::try_from(self.connection.rtt().as_millis()).unwrap_or(u32::MAX)
    }

    /// Sends a reliable control message (`LobbyChat`, `StartMatch`, `StateResyncEpoch`, etc.).
    ///
    /// Oversized [`NetMessage::StateResyncEpoch`] payloads (e.g. long `4..=10` player matches
    /// beyond [`STATE_RESYNC_CHUNK_BYTES`]) are transparently chunked across bounded frames and
    /// BLAKE3-verified by [`Self::recv_control`].
    ///
    /// # Errors
    /// Returns [`NetError`] on encoding, size cap violation, or QUIC write error.
    pub async fn send_control(&self, message: &NetMessage) -> Result<(), NetError> {
        message.validate_control_bounds()?;
        let mut send = self.control_send.lock().await;
        if let NetMessage::StateResyncEpoch {
            resync_epoch,
            target_tick,
            save_bytes,
            players,
            input_delay_ticks,
        } = message
            && save_bytes.len() > STATE_RESYNC_CHUNK_BYTES
        {
            return write_chunked_state_resync(
                &mut send,
                *resync_epoch,
                *target_tick,
                save_bytes,
                players,
                *input_delay_ticks,
            )
            .await;
        }
        write_framed_message(&mut send, message).await
    }

    /// Receives the next reliable control message from the peer, transparently reassembling
    /// chunked [`NetMessage::StateResyncEpochChunk`] transfers into
    /// [`NetMessage::StateResyncEpoch`] under [`STATE_RESYNC_CHUNK_TIMEOUT`] and
    /// [`STATE_RESYNC_TOTAL_TIMEOUT`] bounds.
    ///
    /// # Errors
    /// Returns [`NetError`] on stream EOF, authority violation, timeout, framing error,
    /// integrity mismatch, or decoding error.
    pub async fn recv_control(&self) -> Result<NetMessage, NetError> {
        self.recv_control_with_resync_timeouts(
            STATE_RESYNC_CHUNK_TIMEOUT,
            STATE_RESYNC_TOTAL_TIMEOUT,
        )
        .await
    }

    /// Receives the next reliable control message using explicit per-chunk and total transfer
    /// timeouts for chunked [`NetMessage::StateResyncEpoch`] reassembly.
    ///
    /// # Errors
    /// Returns [`NetError`] on stream EOF, authority violation, timeout, framing error,
    /// integrity mismatch, or decoding error.
    pub async fn recv_control_with_resync_timeouts(
        &self,
        per_chunk_timeout: Duration,
        total_timeout: Duration,
    ) -> Result<NetMessage, NetError> {
        let mut recv = self.control_recv.lock().await;
        let msg = read_framed_message(&mut recv).await?;
        msg.validate_control_bounds()?;
        if self.is_host_side {
            self.validate_guest_control_authority(&msg)?;
        }
        match msg {
            NetMessage::StateResyncEpochChunk {
                resync_epoch,
                target_tick,
                players,
                input_delay_ticks,
                chunk_index,
                total_chunks,
                total_bytes,
                blake3_digest,
                data,
            } => {
                read_chunked_state_resync(
                    &mut recv,
                    resync_epoch,
                    target_tick,
                    players,
                    input_delay_ticks,
                    chunk_index,
                    total_chunks,
                    total_bytes,
                    blake3_digest,
                    data,
                    per_chunk_timeout,
                    total_timeout,
                )
                .await
            }
            other => Ok(other),
        }
    }

    fn validate_guest_control_authority(&self, msg: &NetMessage) -> Result<(), NetError> {
        match msg {
            NetMessage::LobbyChat { from, .. } => {
                if *from != self.remote_peer {
                    return Err(NetError::InvalidFrame(format!(
                        "peer {} attempted to spoof LobbyChat from {}",
                        self.remote_peer.to_hex(),
                        from.to_hex()
                    )));
                }
                Ok(())
            }
            NetMessage::ReadyState { peer, .. } => {
                if *peer != self.remote_peer {
                    return Err(NetError::InvalidFrame(format!(
                        "peer {} attempted to spoof ReadyState for {}",
                        self.remote_peer.to_hex(),
                        peer.to_hex()
                    )));
                }
                Ok(())
            }
            NetMessage::AuthenticatedReconnectRequest { peer_id, .. } => {
                if *peer_id != self.remote_peer {
                    return Err(NetError::InvalidFrame(format!(
                        "peer {} attempted to spoof AuthenticatedReconnectRequest for {}",
                        self.remote_peer.to_hex(),
                        peer_id.to_hex()
                    )));
                }
                Ok(())
            }
            NetMessage::SetSpectator { player, .. } => {
                if *player != self.assigned_player {
                    return Err(NetError::InvalidFrame(format!(
                        "peer assigned P{} attempted to send SetSpectator for P{}",
                        self.assigned_player.0, player.0
                    )));
                }
                Ok(())
            }
            // NOTE: Host consumers MUST overwrite `InGameChat::{sender_name, team}` from the
            // authenticated connection's authoritative roster entry before displaying or relaying.
            NetMessage::InGameChat { .. }
            | NetMessage::Ping { .. }
            | NetMessage::Pong { .. }
            | NetMessage::DesyncAlert(_)
            | NetMessage::RequestTeamChange { .. }
            | NetMessage::RequestColorChange { .. }
            | NetMessage::RequestMove(_)
            | NetMessage::SurrenderVote(_) => Ok(()),
            _ => Err(NetError::InvalidFrame(String::from(
                "client is forbidden from sending non-guest control frames to host",
            ))),
        }
    }

    /// Sends an epoch-fenced [`LockstepTurn`] over the dedicated turn stream as
    /// [`NetMessage::EpochTurn`].
    ///
    /// # Errors
    /// Returns [`NetError`] on encoding or QUIC write error.
    pub async fn send_turn_with_epoch(
        &self,
        epoch: u32,
        turn: &LockstepTurn,
    ) -> Result<(), NetError> {
        let mut send = self.turn_send.lock().await;
        write_framed_message(
            &mut send,
            &NetMessage::EpochTurn {
                epoch,
                turn: turn.clone(),
            },
        )
        .await
    }

    /// Relays another peer's epoch-fenced [`LockstepTurn`] over the dedicated turn stream as
    /// [`NetMessage::EpochRelayedTurn`] (used by the host in `3..=10` player star topology).
    ///
    /// # Errors
    /// Returns [`NetError`] on encoding or QUIC write error.
    pub async fn send_relayed_turn_with_epoch(
        &self,
        epoch: u32,
        turn: &LockstepTurn,
    ) -> Result<(), NetError> {
        let mut send = self.turn_send.lock().await;
        write_framed_message(
            &mut send,
            &NetMessage::EpochRelayedTurn {
                epoch,
                turn: turn.clone(),
            },
        )
        .await
    }

    /// Receives the next `(resync_epoch, LockstepTurn)` pair from the dedicated turn stream,
    /// strictly enforcing anti-spoofing invariants:
    /// - Every command inside `turn.commands` MUST satisfy `cmd.player == turn.player`.
    /// - On the Host side (`is_host_side`), client-sent [`NetMessage::EpochRelayedTurn`] is
    ///   rejected and direct turns MUST match `self.assigned_player`.
    /// - On the Guest side (`!is_host_side`), incoming turns MUST NOT impersonate this guest's
    ///   own `self.assigned_player`.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] on spoofing or unexpected message variant, or
    /// [`NetError::Transport`] on stream error.
    pub async fn recv_turn_with_epoch(&self) -> Result<(u32, LockstepTurn), NetError> {
        let mut recv = self.turn_recv.lock().await;
        let msg = read_framed_message(&mut recv).await?;
        let (epoch, turn) = match msg {
            NetMessage::EpochTurn { epoch, turn } => (epoch, self.validate_direct_turn(turn)?),
            NetMessage::EpochRelayedTurn { epoch, turn } => {
                (epoch, self.validate_relayed_turn(turn)?)
            }
            other => {
                return Err(NetError::InvalidFrame(format!(
                    "expected EpochTurn or EpochRelayedTurn on turn stream, got {other:?}"
                )));
            }
        };
        validate_lockstep_turn_bounds(&turn)?;
        Ok((epoch, turn))
    }

    fn validate_direct_turn(&self, turn: LockstepTurn) -> Result<LockstepTurn, NetError> {
        if self.is_host_side && turn.player != self.assigned_player {
            return Err(NetError::InvalidFrame(format!(
                "peer assigned P{} attempted to send EpochTurn for P{}",
                self.assigned_player.0, turn.player.0
            )));
        }
        if !self.is_host_side && turn.player == self.assigned_player {
            return Err(NetError::InvalidFrame(format!(
                "remote peer attempted to spoof local guest turn for P{}",
                self.assigned_player.0
            )));
        }
        Ok(turn)
    }

    fn validate_relayed_turn(&self, turn: LockstepTurn) -> Result<LockstepTurn, NetError> {
        if self.is_host_side {
            return Err(NetError::InvalidFrame(String::from(
                "client is forbidden from sending EpochRelayedTurn to host",
            )));
        }
        if turn.player == self.assigned_player {
            return Err(NetError::InvalidFrame(format!(
                "relayed turn attempted to spoof local guest P{}",
                self.assigned_player.0
            )));
        }
        Ok(turn)
    }

    /// Gracefully closes the underlying QUIC connection.
    pub fn close(&self, reason: &str) {
        self.connection.close(0_u32.into(), reason.as_bytes());
    }
}

/// Incoming QUIC peer that completed TLS + control stream open + initial framed `NetMessage`
/// inside [`spawn_quic_accept_pump`] without blocking the sequential `accept_peer_inner` queue.
struct PreHandshakePeer {
    connection: Connection,
    control_send: SendStream,
    control_recv: RecvStream,
    hello_msg: NetMessage,
}

/// Serverless direct P2P QUIC endpoint capable of both hosting and dialing `rw1:` tickets.
#[derive(Debug)]
pub struct QuicP2pEndpoint {
    endpoint: Endpoint,
    local_addr: SocketAddr,
    public_addr: Option<SocketAddr>,
    is_dual_stack: bool,
    identity: PeerIdentity,
    accept_req_tx: Mutex<Option<mpsc::Sender<oneshot::Sender<PreHandshakePeer>>>>,
    in_flight_handshakes: Arc<AtomicUsize>,
}

fn bind_dual_stack_udp_socket(port: u16) -> Result<(StdUdpSocket, bool), NetError> {
    let v6_addr = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, port, 0, 0));
    if let Ok(sock) = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP))
        && sock.set_only_v6(false).is_ok()
        && sock.only_v6().ok() == Some(false)
        && sock.bind(&v6_addr.into()).is_ok()
        && sock.set_nonblocking(true).is_ok()
    {
        return Ok((sock.into(), true));
    }
    let v4_addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, port));
    let std_sock = StdUdpSocket::bind(v4_addr)?;
    std_sock.set_nonblocking(true)?;
    Ok((std_sock, false))
}

fn detect_dual_stack_socket(socket: &StdUdpSocket) -> bool {
    let Ok(local_addr) = socket.local_addr() else {
        return false;
    };
    if !local_addr.is_ipv6() {
        return false;
    }
    socket2::SockRef::from(socket).only_v6().ok() == Some(false)
}

impl QuicP2pEndpoint {
    /// Binds a new QUIC P2P endpoint on `bind_addr` using an ephemeral [`PeerIdentity`].
    ///
    /// # Errors
    /// Returns [`NetError`] if TLS setup or UDP socket binding fails.
    pub fn bind(bind_addr: SocketAddr, identity: PeerIdentity) -> Result<Self, NetError> {
        let std_sock = StdUdpSocket::bind(bind_addr)?;
        std_sock.set_nonblocking(true)?;
        Self::from_udp_socket_with_public_addr(std_sock, identity, None)
    }

    /// Binds a new dual-stack QUIC P2P endpoint on `[::]:<port>` (`IPV6_V6ONLY = false`),
    /// falling back cleanly to `0.0.0.0:<port>` when IPv6 dual-stack sockets are unavailable.
    ///
    /// # Errors
    /// Returns [`NetError`] if TLS setup or both IPv6 and IPv4 UDP binding fail.
    pub fn bind_dual_stack(port: u16, identity: PeerIdentity) -> Result<Self, NetError> {
        let (std_sock, is_dual_stack) = bind_dual_stack_udp_socket(port)?;
        Self::from_udp_socket_inner(std_sock, identity, None, is_dual_stack)
    }

    /// Binds a new dual-stack QUIC P2P endpoint on `[::]:<port>` (falling back cleanly to
    /// `0.0.0.0:<port>`) and probes `stun_servers` on the **exact** bound UDP socket before
    /// attaching `quinn::Endpoint` so NAT mappings share the same port.
    ///
    /// # Errors
    /// Returns [`NetError`] only if TLS setup or local UDP/QUIC socket binding fails.
    pub async fn bind_dual_stack_with_stun(
        port: u16,
        identity: PeerIdentity,
        stun_servers: &[&str],
        stun_timeout: Duration,
    ) -> Result<Self, NetError> {
        let (ep, _) = Self::bind_dual_stack_with_stun_inner(
            port,
            identity,
            stun_servers,
            stun_timeout,
            false,
        )
        .await?;
        Ok(ep)
    }

    /// Binds a new dual-stack QUIC P2P endpoint on `[::]:<port>` (falling back cleanly to
    /// `0.0.0.0:<port>`), probes `stun_servers` on the **exact** bound UDP socket, and also
    /// returns a cloned [`StdUdpSocket`] handle sharing the exact bound OS UDP socket/port so
    /// [`send_udp_hole_punch_burst`] fires `RWPUNCH1` packets over the same NAT mapping.
    ///
    /// # Errors
    /// Returns [`NetError`] only if TLS setup or local UDP/QUIC socket binding fails.
    pub async fn bind_dual_stack_with_stun_and_punch_socket(
        port: u16,
        identity: PeerIdentity,
        stun_servers: &[&str],
        stun_timeout: Duration,
    ) -> Result<(Self, Option<Arc<StdUdpSocket>>), NetError> {
        Self::bind_dual_stack_with_stun_inner(port, identity, stun_servers, stun_timeout, true)
            .await
    }

    async fn bind_dual_stack_with_stun_inner(
        port: u16,
        identity: PeerIdentity,
        stun_servers: &[&str],
        stun_timeout: Duration,
        clone_punch_socket: bool,
    ) -> Result<(Self, Option<Arc<StdUdpSocket>>), NetError> {
        let (std_sock, is_dual_stack) = bind_dual_stack_udp_socket(port)?;
        let tokio_sock = tokio::net::UdpSocket::from_std(std_sock)?;

        let effective_timeout = stun_timeout.min(MAX_STUN_TIMEOUT);
        let public_addr = if stun_servers.is_empty() || effective_timeout.is_zero() {
            None
        } else {
            match discover_public_addr_on_tokio_socket(&tokio_sock, stun_servers, effective_timeout)
                .await
            {
                Ok(addr) => {
                    tracing::debug!(%addr, "STUN discovered reflexive public address (dual-stack)");
                    Some(addr)
                }
                Err(err) => {
                    tracing::debug!(%err, "STUN discovery unavailable; degrading to LAN/direct");
                    None
                }
            }
        };

        let std_sock = tokio_sock.into_std()?;
        let punch_socket = if clone_punch_socket {
            std_sock.try_clone().ok().map(Arc::new)
        } else {
            None
        };
        let ep = Self::from_udp_socket_inner(std_sock, identity, public_addr, is_dual_stack)?;
        Ok((ep, punch_socket))
    }

    /// Binds a new QUIC P2P endpoint on `bind_addr`, probing `stun_servers` on the **exact**
    /// bound UDP socket before attaching `quinn::Endpoint` so NAT mappings share the same port.
    ///
    /// Enforces a fast non-blocking STUN timeout (`<= 1200 ms`, clamped to [`MAX_STUN_TIMEOUT`])
    /// and degrades gracefully offline (`public_addr() == None`) without failing endpoint bind.
    ///
    /// # Errors
    /// Returns [`NetError`] only if TLS setup or local UDP/QUIC socket binding fails.
    pub async fn bind_with_stun(
        bind_addr: SocketAddr,
        identity: PeerIdentity,
        stun_servers: &[&str],
        stun_timeout: Duration,
    ) -> Result<Self, NetError> {
        let std_sock = StdUdpSocket::bind(bind_addr)?;
        std_sock.set_nonblocking(true)?;
        let tokio_sock = tokio::net::UdpSocket::from_std(std_sock)?;

        let effective_timeout = stun_timeout.min(MAX_STUN_TIMEOUT);
        let public_addr = if stun_servers.is_empty() || effective_timeout.is_zero() {
            None
        } else {
            match discover_public_addr_on_tokio_socket(&tokio_sock, stun_servers, effective_timeout)
                .await
            {
                Ok(addr) => {
                    tracing::debug!(%addr, "STUN discovered reflexive public address");
                    Some(addr)
                }
                Err(err) => {
                    tracing::debug!(%err, "STUN discovery unavailable; degrading to LAN/direct");
                    None
                }
            }
        };

        let std_sock = tokio_sock.into_std()?;
        Self::from_udp_socket_with_public_addr(std_sock, identity, public_addr)
    }

    /// Binds a QUIC P2P endpoint onto an existing [`StdUdpSocket`] (e.g. after UDP hole-punching).
    ///
    /// # Errors
    /// Returns [`NetError`] if socket configuration or QUIC endpoint creation fails.
    pub fn from_udp_socket(socket: StdUdpSocket, identity: PeerIdentity) -> Result<Self, NetError> {
        Self::from_udp_socket_with_public_addr(socket, identity, None)
    }

    /// Binds a QUIC P2P endpoint onto an existing [`StdUdpSocket`] carrying an optional
    /// STUN-discovered reflexive `public_addr` (e.g. discovered via
    /// [`crate::stun::discover_public_addr_on_socket`]).
    ///
    /// # Errors
    /// Returns [`NetError`] if socket configuration or QUIC endpoint creation fails.
    pub fn from_udp_socket_with_public_addr(
        socket: StdUdpSocket,
        identity: PeerIdentity,
        public_addr: Option<SocketAddr>,
    ) -> Result<Self, NetError> {
        let is_dual_stack = detect_dual_stack_socket(&socket);
        Self::from_udp_socket_inner(socket, identity, public_addr, is_dual_stack)
    }

    fn from_udp_socket_inner(
        socket: StdUdpSocket,
        identity: PeerIdentity,
        public_addr: Option<SocketAddr>,
        is_dual_stack: bool,
    ) -> Result<Self, NetError> {
        let server_cfg = identity.build_server_config()?;
        let runtime = quinn::default_runtime().ok_or_else(|| {
            NetError::Transport(String::from("no async runtime available for quinn"))
        })?;
        let endpoint = Endpoint::new(
            quinn::EndpointConfig::default(),
            Some(server_cfg),
            socket,
            runtime,
        )?;
        let local_addr = endpoint.local_addr()?;
        Ok(Self {
            endpoint,
            local_addr,
            public_addr,
            is_dual_stack,
            identity,
            accept_req_tx: Mutex::new(None),
            in_flight_handshakes: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// Returns the number of QUIC handshakes currently in flight inside this endpoint's
    /// bounded accept pump (never exceeds [`MAX_IN_FLIGHT_QUIC_HANDSHAKES`]).
    #[must_use]
    pub fn in_flight_handshake_count(&self) -> usize {
        self.in_flight_handshakes.load(Ordering::Relaxed)
    }

    /// Returns `true` if this endpoint is bound on a dual-stack IPv6/IPv4 socket (`[::]:port`
    /// with `IPV6_V6ONLY = false`).
    #[must_use]
    pub const fn is_dual_stack(&self) -> bool {
        self.is_dual_stack
    }

    /// Returns the local UDP socket address bound by this endpoint.
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Returns the STUN-discovered public reflexive UDP address, if available.
    #[must_use]
    pub const fn public_addr(&self) -> Option<SocketAddr> {
        self.public_addr
    }

    /// Returns this endpoint's [`PeerIdentity`].
    #[must_use]
    pub const fn identity(&self) -> &PeerIdentity {
        &self.identity
    }

    /// Returns routable host address candidates for room tickets.
    ///
    /// Prepends the STUN-discovered reflexive [`Self::public_addr`] (if any) ahead of the
    /// detected LAN IPv4 address and `127.0.0.1:<port>` loopback fallback (deduplicated).
    #[must_use]
    pub fn advertised_addrs(&self) -> Vec<String> {
        let mut addrs = Vec::with_capacity(3);
        if let Some(public) = self.public_addr {
            addrs.push(public.to_string());
        }
        if self.local_addr.ip().is_unspecified() {
            let port = self.local_addr.port();
            if !self.local_addr.is_ipv6() || self.is_dual_stack {
                if let Some(lan_ip) = detect_lan_ipv4() {
                    let lan = format!("{lan_ip}:{port}");
                    if !addrs.contains(&lan) {
                        addrs.push(lan);
                    }
                }
                let loopback = format!("127.0.0.1:{port}");
                if !addrs.contains(&loopback) {
                    addrs.push(loopback);
                }
            }
            if self.local_addr.is_ipv6() {
                let loopback = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port).to_string();
                if !addrs.contains(&loopback) {
                    addrs.push(loopback);
                }
            }
        } else {
            let local = self.local_addr.to_string();
            if !addrs.contains(&local) {
                addrs.push(local);
            }
        }
        addrs
    }

    /// Returns the highest-priority advertised address (STUN reflexive public address when
    /// available, otherwise detected LAN IPv4 or local bind address).
    #[must_use]
    pub fn primary_advertised_addr(&self) -> String {
        self.advertised_addrs()
            .into_iter()
            .next()
            .unwrap_or_else(|| self.local_addr.to_string())
    }

    /// Builds a canonical `rw1:` [`RoomTicket`] advertising this host endpoint and cert pin.
    #[must_use]
    pub fn create_ticket(
        &self,
        config: &P2pTransportConfig,
        room_code: impl Into<String>,
        map_hash: [u8; 32],
        mod_registry_hash: [u8; 32],
    ) -> RoomTicket {
        let nostr_relays = if config.mode == P2pMode::NostrP2p {
            config.nostr_relays.clone()
        } else {
            Vec::new()
        };
        RoomTicket {
            version: ROOM_TICKET_VERSION,
            room_code: room_code.into(),
            host_peer: self.identity.peer_id(),
            mode: config.mode,
            direct_addrs: self.advertised_addrs(),
            nostr_relays,
            cert_fingerprint: self.identity.cert_fingerprint(),
            map_hash,
            mod_registry_hash,
        }
    }

    /// Builds a [`LobbyAnnouncement`] for Nostr kind `30720` and LAN UDP beacons, automatically
    /// embedding this endpoint's STUN reflexive [`Self::public_addr`] (ahead of LAN + loopback
    /// fallbacks) into both `quic_addr` and the embedded `rw1:` `ticket_rw1`.
    ///
    /// # Errors
    /// Returns [`NetError::Ticket`] if encoding the embedded `rw1:` ticket fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "canonical lobby announcement builder matching LobbyAnnouncement fields"
    )]
    pub fn create_lobby_announcement(
        &self,
        config: &P2pTransportConfig,
        room_code: impl Into<String>,
        room_name: impl Into<String>,
        host_name: impl Into<String>,
        map_id: impl Into<String>,
        biome: BiomeKind,
        fog_mode: FogMode,
        player_count: u8,
        max_players: u8,
        map_hash: [u8; 32],
        mod_bundle_hash: [u8; 32],
    ) -> Result<LobbyAnnouncement, NetError> {
        let room_code_str = room_code.into();
        let ticket = self.create_ticket(config, room_code_str.clone(), map_hash, mod_bundle_hash);
        let ticket_rw1 = ticket.encode_rw1()?;
        Ok(LobbyAnnouncement {
            room_code: room_code_str,
            room_name: room_name.into(),
            host_name: host_name.into(),
            host_peer: self.identity.peer_id(),
            map_id: map_id.into(),
            biome,
            fog_mode,
            player_count,
            max_players,
            map_hash,
            mod_bundle_hash,
            quic_addr: self.primary_advertised_addr(),
            ticket_rw1,
            timestamp_unix_s: unix_timestamp_secs(),
        })
    }

    /// Builds a Nostr kind `30721` [`NatSignalEnvelope`] automatically populated with this
    /// endpoint's STUN reflexive [`Self::public_addr`] ahead of LAN/loopback candidates and
    /// pinned TLS certificate fingerprint.
    #[must_use]
    pub fn create_nat_signal_envelope(
        &self,
        room_code: impl Into<String>,
        to_peer: PeerId,
        nonce: u64,
        kind: NatSignalKind,
    ) -> NatSignalEnvelope {
        NatSignalEnvelope {
            room_code: room_code.into(),
            from_peer: self.identity.peer_id(),
            to_peer,
            nonce,
            kind,
            endpoints: self.advertised_addrs(),
            cert_fingerprint: self.identity.cert_fingerprint(),
            timestamp_unix_s: unix_timestamp_secs(),
        }
    }

    /// Accepts one incoming QUIC peer connection and runs the map/mod hash verification handshake.
    ///
    /// Rejects any mismatched mod BLAKE3 hash with an exact human-readable diff before returning.
    ///
    /// # Errors
    /// Returns [`NetError`] on timeout, QUIC error, or map/mod hash mismatch.
    pub async fn accept_peer(
        &self,
        expected_map_hash: [u8; 32],
        expected_mod_hash: [u8; 32],
        expected_mods: &[ModDigestEntry],
        assigned_player: PlayerId,
        timeout: Duration,
    ) -> Result<QuicPeerConnection, NetError> {
        self.accept_peer_with_slot_resolver(
            expected_map_hash,
            expected_mod_hash,
            expected_mods,
            |_| Ok(assigned_player),
            timeout,
        )
        .await
    }

    /// Accepts one incoming QUIC peer connection, verifies map/mod hashes (and any attached
    /// BIP-340 Schnorr Proof-of-Possession), and dynamically resolves the peer's [`PlayerId`]
    /// from [`HandshakeHello`] within a single overall `timeout` deadline.
    ///
    /// # Errors
    /// Returns [`NetError`] on timeout, QUIC error, invalid `PoP`, map/mod hash mismatch, or slot rejection.
    pub async fn accept_peer_with_slot_resolver<F>(
        &self,
        expected_map_hash: [u8; 32],
        expected_mod_hash: [u8; 32],
        expected_mods: &[ModDigestEntry],
        resolve_slot: F,
        timeout: Duration,
    ) -> Result<QuicPeerConnection, NetError>
    where
        F: FnOnce(&HandshakeHello) -> Result<PlayerId, String>,
    {
        self.accept_peer_inner(
            expected_map_hash,
            expected_mod_hash,
            expected_mods,
            |hello, _| resolve_slot(hello),
            timeout,
            false,
        )
        .await
    }

    /// Accepts one incoming QUIC peer connection strictly requiring a valid BIP-340 Schnorr
    /// [`PeerAuthProof`] bound to this host's TLS certificate fingerprint (blocks unauthenticated
    /// `PeerId` slot hijacking by public Nostr observers).
    ///
    /// # Errors
    /// Returns [`NetError`] on timeout, QUIC error, missing/invalid Schnorr `PoP`, map/mod mismatch,
    /// or slot rejection.
    pub async fn accept_authenticated_peer_with_slot_resolver<F>(
        &self,
        expected_map_hash: [u8; 32],
        expected_mod_hash: [u8; 32],
        expected_mods: &[ModDigestEntry],
        resolve_slot: F,
        timeout: Duration,
    ) -> Result<QuicPeerConnection, NetError>
    where
        F: FnOnce(&HandshakeHello) -> Result<PlayerId, String>,
    {
        self.accept_peer_inner(
            expected_map_hash,
            expected_mod_hash,
            expected_mods,
            |hello, _| resolve_slot(hello),
            timeout,
            true,
        )
        .await
    }

    /// Checks room credentials and assigns a slot after authenticating the peer.
    ///
    /// # Errors
    /// Returns a handshake error on timeout, invalid identity, or rejected admission.
    pub async fn accept_room_peer<F>(
        &self,
        map: [u8; 32],
        mods: [u8; 32],
        manifest: &[ModDigestEntry],
        admit: F,
        timeout: Duration,
    ) -> Result<QuicPeerConnection, NetError>
    where
        F: FnOnce(&HandshakeHello, &RoomPassword) -> Result<PlayerId, String>,
    {
        self.accept_peer_inner(map, mods, manifest, admit, timeout, true)
            .await
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-deadline QUIC accept + control/PoP handshake + turn stream setup"
    )]
    async fn accept_peer_inner<F>(
        &self,
        expected_map_hash: [u8; 32],
        expected_mod_hash: [u8; 32],
        expected_mods: &[ModDigestEntry],
        resolve_slot: F,
        timeout: Duration,
        require_auth_proof: bool,
    ) -> Result<QuicPeerConnection, NetError>
    where
        F: FnOnce(&HandshakeHello, &RoomPassword) -> Result<PlayerId, String>,
    {
        let deadline = bounded_deadline(timeout, MAX_TRANSPORT_OPERATION_TIMEOUT);

        // Pre-slot-admission loop: the accept pump already runs TLS + control stream open +
        // HandshakeHello reading concurrently per peer, and here we bound turn-stream `RWT1`
        // setup to `QUIC_PEER_APP_HANDSHAKE_TIMEOUT` so a single stalling peer cannot block
        // legitimate peers waiting behind it for the caller's full wait deadline.
        let (
            connection,
            mut control_send,
            control_recv,
            turn_send,
            mut turn_recv,
            hello,
            password,
            peer_authenticated,
            peer_deadline,
        ) = loop {
            let PreHandshakePeer {
                connection,
                mut control_send,
                control_recv,
                hello_msg,
            } = self.accept_next_peer(deadline).await?;
            let peer_deadline = peer_step_deadline(deadline, QUIC_PEER_APP_HANDSHAKE_TIMEOUT);

            let (hello_msg, password) = match hello_msg {
                NetMessage::PasswordHello {
                    hello,
                    proof,
                    password,
                } => (NetMessage::AuthenticatedHello { hello, proof }, password),
                other => (other, RoomPassword::default()),
            };
            let (hello, peer_authenticated) = match hello_msg {
                NetMessage::AuthenticatedHello { hello, proof } => {
                    if let Err(err) = validate_handshake_bounds(&hello, &password) {
                        send_reject_bounded(&mut control_send, err.to_string(), peer_deadline)
                            .await;
                        return Err(err);
                    }
                    if let Err(err) = verify_handshake_proof(
                        hello.peer_id,
                        self.identity.cert_fingerprint(),
                        hello.map_hash,
                        hello.mod_bundle_hash,
                        &proof,
                    ) {
                        send_reject_bounded(&mut control_send, err.to_string(), peer_deadline)
                            .await;
                        return Err(err);
                    }
                    (hello, true)
                }
                NetMessage::Hello(hello) => {
                    if let Err(err) = validate_handshake_bounds(&hello, &password) {
                        send_reject_bounded(&mut control_send, err.to_string(), peer_deadline)
                            .await;
                        return Err(err);
                    }
                    if require_auth_proof {
                        let reason = String::from(
                            "host requires Schnorr Proof-of-Possession (AuthenticatedHello)",
                        );
                        send_reject_bounded(&mut control_send, reason.clone(), peer_deadline).await;
                        return Err(NetError::HandshakeRejected { reason });
                    }
                    (hello, false)
                }
                _ => {
                    let reason = String::from("first control frame must be HandshakeHello");
                    send_reject_bounded(&mut control_send, reason.clone(), peer_deadline).await;
                    return Err(NetError::InvalidFrame(reason));
                }
            };

            if let Err(err) =
                verify_handshake(&hello, expected_map_hash, expected_mod_hash, expected_mods)
            {
                send_reject_bounded(&mut control_send, err.to_string(), peer_deadline).await;
                return Err(err);
            }

            // Validate the dedicated `RWT1` turn stream BEFORE calling `resolve_slot` so a peer
            // that stalls or sends garbage on the turn stream can never allocate or mutate a slot.
            let turn_bi_rem = remaining_deadline(peer_deadline, "turn stream accept")?;
            let (turn_send, mut turn_recv) =
                match tokio::time::timeout(turn_bi_rem, connection.accept_bi()).await {
                    Ok(Ok(streams)) => streams,
                    Ok(Err(err))
                        if connection.close_reason().is_some()
                            && !deadline.saturating_duration_since(Instant::now()).is_zero() =>
                    {
                        tracing::debug!(
                            %err,
                            "skipping QUIC peer that closed before opening RWT1 turn stream"
                        );
                        continue;
                    }
                    Ok(Err(err)) => {
                        return Err(NetError::Transport(format!(
                            "accept turn stream failed: {err}"
                        )));
                    }
                    Err(_) => {
                        connection.close(0_u32.into(), b"turn_stream_timeout");
                        if !deadline.saturating_duration_since(Instant::now()).is_zero() {
                            tracing::debug!(
                                "dropping QUIC peer that stalled before opening RWT1 turn stream"
                            );
                            continue;
                        }
                        return Err(NetError::Timeout(String::from(
                            "turn stream accept timed out",
                        )));
                    }
                };
            let mut magic = [0_u8; 4];
            let turn_hdr_rem = remaining_deadline(peer_deadline, "turn stream header read")?;
            match tokio::time::timeout(turn_hdr_rem, turn_recv.read_exact(&mut magic)).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    return Err(NetError::Transport(format!(
                        "turn stream header read failed: {err}"
                    )));
                }
                Err(_) => {
                    connection.close(0_u32.into(), b"turn_header_timeout");
                    if !deadline.saturating_duration_since(Instant::now()).is_zero() {
                        tracing::debug!(
                            "dropping QUIC peer that stalled writing RWT1 turn stream magic"
                        );
                        continue;
                    }
                    return Err(NetError::Timeout(String::from(
                        "turn stream header timed out",
                    )));
                }
            }
            if magic != TURN_STREAM_MAGIC {
                let reason = String::from("unexpected turn stream magic header");
                send_reject_bounded(&mut control_send, reason.clone(), peer_deadline).await;
                return Err(NetError::InvalidFrame(reason));
            }

            break (
                connection,
                control_send,
                control_recv,
                turn_send,
                turn_recv,
                hello,
                password,
                peer_authenticated,
                peer_deadline,
            );
        };

        let assigned_player = match resolve_slot(&hello, &password) {
            Ok(slot) => slot,
            Err(reason) => {
                send_reject_bounded(&mut control_send, reason.clone(), peer_deadline).await;
                return Err(NetError::HandshakeRejected { reason });
            }
        };

        let accept = HandshakeAccept {
            host_peer: self.identity.peer_id(),
            assigned_player,
            map_hash: expected_map_hash,
            mod_bundle_hash: expected_mod_hash,
        };
        tokio::time::timeout(
            remaining_deadline(peer_deadline, "HandshakeAccept write")?,
            write_framed_message(&mut control_send, &NetMessage::HandshakeAccept(accept)),
        )
        .await
        .map_err(|_| {
            connection.close(0_u32.into(), b"handshake_accept_timeout");
            NetError::Timeout(String::from("HandshakeAccept write timed out"))
        })??;

        // Wait for the guest's 4-byte `RWOK` ack on the turn stream before returning so the host
        // never tears down the connection while `HandshakeAccept` is still in flight.
        let mut ack = [0_u8; 4];
        tokio::time::timeout(
            remaining_deadline(peer_deadline, "turn stream ack read")?,
            turn_recv.read_exact(&mut ack),
        )
        .await
        .map_err(|_| {
            connection.close(0_u32.into(), b"turn_ack_timeout");
            NetError::Timeout(String::from("turn stream ack timed out"))
        })?
        .map_err(|err| NetError::Transport(format!("turn stream ack read failed: {err}")))?;
        if ack != TURN_STREAM_ACK {
            return Err(NetError::InvalidFrame(String::from(
                "unexpected turn stream ack header",
            )));
        }

        Ok(QuicPeerConnection {
            connection,
            remote_peer: hello.peer_id,
            remote_player_name: hello.player_name,
            assigned_player,
            is_host_side: true,
            peer_authenticated,
            control_send: Mutex::new(control_send),
            control_recv: Mutex::new(control_recv),
            turn_send: Mutex::new(turn_send),
            turn_recv: Mutex::new(turn_recv),
        })
    }

    /// Connects directly to a host described by `ticket` (`rw1:` decoded [`RoomTicket`]),
    /// pinning the host's ephemeral TLS certificate fingerprint and completing the mod handshake
    /// within a single overall `timeout` deadline.
    ///
    /// If `self.identity()` carries a [`NostrKeypair`] (via [`PeerIdentity::generate_authenticated`]),
    /// this automatically sends [`NetMessage::AuthenticatedHello`] with a BIP-340 Schnorr `PoP`
    /// bound to `ticket.cert_fingerprint`.
    ///
    /// # Errors
    /// Returns [`NetError`] on connection failure, TLS fingerprint mismatch, timeout, or rejected handshake.
    pub async fn connect_ticket(
        &self,
        ticket: &RoomTicket,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
        local_mods: Vec<ModDigestEntry>,
        player_name: impl Into<String>,
        timeout: Duration,
    ) -> Result<QuicPeerConnection, NetError> {
        self.connect_room(
            ticket,
            local_map_hash,
            local_mod_hash,
            local_mods,
            player_name,
            RoomPassword::default(),
            timeout,
        )
        .await
    }

    /// Joins a pinned room with a password.
    ///
    /// # Errors
    /// Returns a connection or handshake error if the host rejects admission.
    #[allow(clippy::too_many_arguments)]
    #[expect(
        clippy::too_many_lines,
        reason = "single-deadline QUIC dial + control/PoP handshake + RWT1/RWOK turn stream setup"
    )]
    pub async fn connect_room(
        &self,
        ticket: &RoomTicket,
        local_map_hash: [u8; 32],
        local_mod_hash: [u8; 32],
        local_mods: Vec<ModDigestEntry>,
        player_name: impl Into<String>,
        password: RoomPassword,
        timeout: Duration,
    ) -> Result<QuicPeerConnection, NetError> {
        if !password.0.is_empty() && self.identity.signing_keypair().is_none() {
            return Err(NetError::Crypto(String::from(
                "room password requires an authenticated signing keypair",
            )));
        }
        let hello = HandshakeHello {
            protocol_version: NET_PROTOCOL_VERSION,
            peer_id: self.identity.peer_id(),
            player_name: player_name.into(),
            map_hash: local_map_hash,
            mod_bundle_hash: local_mod_hash,
            mods: local_mods,
        };
        validate_handshake_bounds(&hello, &password)?;
        let client_cfg = build_pinned_client_config(ticket.cert_fingerprint)?;
        let server_name = peer_server_name(ticket.host_peer);
        let candidates =
            collect_ticket_candidates(&ticket.direct_addrs, self.local_addr, self.is_dual_stack)?;
        let deadline = bounded_deadline(timeout, MAX_TRANSPORT_OPERATION_TIMEOUT);
        let connection = self
            .dial_candidates(&client_cfg, &server_name, candidates, deadline)
            .await?;

        let (mut control_send, mut control_recv) = tokio::time::timeout(
            remaining_deadline(deadline, "open control stream")?,
            connection.open_bi(),
        )
        .await
        .map_err(|_| NetError::Timeout(String::from("open control stream timed out")))?
        .map_err(|err| NetError::Transport(format!("open control stream failed: {err}")))?;

        let hello_frame = if let Some(kp) = self.identity.signing_keypair() {
            let proof = sign_handshake_proof(
                kp,
                ticket.cert_fingerprint,
                local_map_hash,
                local_mod_hash,
                unix_timestamp_secs(),
            )?;
            if password.0.is_empty() {
                NetMessage::AuthenticatedHello { hello, proof }
            } else {
                NetMessage::PasswordHello {
                    hello,
                    proof,
                    password,
                }
            }
        } else {
            NetMessage::Hello(hello)
        };
        tokio::time::timeout(
            remaining_deadline(deadline, "HandshakeHello write")?,
            write_framed_message(&mut control_send, &hello_frame),
        )
        .await
        .map_err(|_| NetError::Timeout(String::from("HandshakeHello write timed out")))??;

        // Open the dedicated `RWT1` turn stream immediately after `Hello` so the host can
        // validate `RWT1` before allocating a lobby slot. If the host already rejected `Hello`
        // (e.g. mod mismatch) and closed early, still inspect `control_recv` for `HandshakeReject`.
        let turn_setup = async {
            let (mut turn_send, turn_recv) = tokio::time::timeout(
                remaining_deadline(deadline, "open turn stream")?,
                connection.open_bi(),
            )
            .await
            .map_err(|_| NetError::Timeout(String::from("open turn stream timed out")))?
            .map_err(|err| NetError::Transport(format!("open turn stream failed: {err}")))?;
            tokio::time::timeout(
                remaining_deadline(deadline, "turn stream header write")?,
                turn_send.write_all(&TURN_STREAM_MAGIC),
            )
            .await
            .map_err(|_| NetError::Timeout(String::from("turn stream header write timed out")))?
            .map_err(|err| {
                NetError::Transport(format!("turn stream header write failed: {err}"))
            })?;
            Ok::<_, NetError>((turn_send, turn_recv))
        }
        .await;

        let (mut turn_send, turn_recv) = match turn_setup {
            Ok(streams) => streams,
            Err(turn_err) => {
                let probe_rem = deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(500));
                if !probe_rem.is_zero()
                    && let Ok(Ok(msg)) =
                        tokio::time::timeout(probe_rem, read_framed_message(&mut control_recv))
                            .await
                {
                    if let Err(err) = msg.validate_control_bounds() {
                        connection.close(0_u32.into(), b"invalid_handshake_reply");
                        return Err(err);
                    }
                    if let NetMessage::HandshakeReject { reason } = msg {
                        return Err(NetError::HandshakeRejected { reason });
                    }
                }
                return Err(turn_err);
            }
        };

        let reply = tokio::time::timeout(
            remaining_deadline(deadline, "handshake response")?,
            read_framed_message(&mut control_recv),
        )
        .await
        .map_err(|_| NetError::Timeout(String::from("handshake response timed out")))??;
        if let Err(err) = reply.validate_control_bounds() {
            connection.close(0_u32.into(), b"invalid_handshake_reply");
            return Err(err);
        }

        let accept = match reply {
            NetMessage::HandshakeAccept(acc) => acc,
            NetMessage::HandshakeReject { reason } => {
                return Err(NetError::HandshakeRejected { reason });
            }
            other => {
                return Err(NetError::InvalidFrame(format!(
                    "unexpected handshake reply: {other:?}"
                )));
            }
        };
        if let Err(err) = validate_handshake_accept(&accept, ticket, local_map_hash, local_mod_hash)
        {
            connection.close(0_u32.into(), b"invalid_handshake_accept");
            return Err(err);
        }

        tokio::time::timeout(
            remaining_deadline(deadline, "turn stream ack write")?,
            turn_send.write_all(&TURN_STREAM_ACK),
        )
        .await
        .map_err(|_| NetError::Timeout(String::from("turn stream ack write timed out")))?
        .map_err(|err| NetError::Transport(format!("turn stream ack write failed: {err}")))?;

        Ok(QuicPeerConnection {
            connection,
            remote_peer: accept.host_peer,
            remote_player_name: String::from("Host"),
            assigned_player: accept.assigned_player,
            is_host_side: false,
            peer_authenticated: true,
            control_send: Mutex::new(control_send),
            control_recv: Mutex::new(control_recv),
            turn_send: Mutex::new(turn_send),
            turn_recv: Mutex::new(turn_recv),
        })
    }

    async fn accept_next_peer(&self, deadline: Instant) -> Result<PreHandshakePeer, NetError> {
        let mut guard = tokio::time::timeout(
            remaining_deadline(deadline, "waiting for incoming peer")?,
            self.accept_req_tx.lock(),
        )
        .await
        .map_err(|_| NetError::Timeout(String::from("timed out waiting for incoming peer")))?;

        let req_tx = guard.get_or_insert_with(|| {
            spawn_quic_accept_pump(
                self.endpoint.clone(),
                Arc::clone(&self.in_flight_handshakes),
            )
        });

        loop {
            let (reply_tx, reply_rx) = oneshot::channel();
            let send_rem = remaining_deadline(deadline, "waiting for incoming peer")?;
            match tokio::time::timeout(send_rem, req_tx.send(reply_tx)).await {
                Ok(Ok(())) => {}
                Ok(Err(_)) => {
                    return Err(NetError::Transport(String::from("QUIC endpoint closed")));
                }
                Err(_) => {
                    return Err(NetError::Timeout(String::from(
                        "timed out waiting for incoming peer",
                    )));
                }
            }
            let recv_rem = remaining_deadline(deadline, "waiting for incoming peer")?;
            match tokio::time::timeout(recv_rem, reply_rx).await {
                Ok(Ok(peer)) => {
                    if peer.connection.close_reason().is_some() {
                        continue;
                    }
                    return Ok(peer);
                }
                Ok(Err(_)) => {
                    return Err(NetError::Transport(String::from("QUIC endpoint closed")));
                }
                Err(_) => {
                    return Err(NetError::Timeout(String::from(
                        "timed out waiting for incoming peer",
                    )));
                }
            }
        }
    }

    async fn dial_candidates(
        &self,
        client_cfg: &quinn::ClientConfig,
        server_name: &str,
        candidates: Vec<SocketAddr>,
        deadline: Instant,
    ) -> Result<Connection, NetError> {
        let ordered = order_quic_dial_candidates(&candidates);
        if ordered.is_empty() {
            return Err(NetError::Transport(String::from(
                "no QUIC dial candidates available",
            )));
        }

        // Launch interleaved WAN & LAN candidates concurrently with a short stagger so
        // non-hairpinning NAT public IPs never starve LAN/loopback direct joins while WAN
        // peers still connect immediately on the first candidate.
        let mut in_flight = FuturesUnordered::new();
        for (idx, target_addr) in ordered.into_iter().take(MAX_DIAL_CANDIDATES).enumerate() {
            let stagger = DIAL_CANDIDATE_STAGGER.saturating_mul(u32::try_from(idx).unwrap_or(0));
            let endpoint = self.endpoint.clone();
            let cfg = client_cfg.clone();
            let sni = server_name.to_owned();
            in_flight.push(async move {
                if !stagger.is_zero() {
                    tokio::time::sleep(stagger).await;
                }
                match endpoint.connect_with(cfg, target_addr, &sni) {
                    Ok(connecting) => connecting.await.map_err(|err| {
                        NetError::Transport(format!("QUIC connection failed: {err}"))
                    }),
                    Err(err) => Err(NetError::Transport(format!(
                        "QUIC connect_with failed: {err}"
                    ))),
                }
            });
        }

        let mut last_err: Option<NetError> = None;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(last_err
                    .unwrap_or_else(|| NetError::Timeout(String::from("QUIC connect timed out"))));
            }
            match tokio::time::timeout(remaining, in_flight.next()).await {
                Ok(Some(Ok(conn))) => return Ok(conn),
                Ok(Some(Err(err))) => {
                    last_err = Some(err);
                }
                Ok(None) => {
                    return Err(last_err.unwrap_or_else(|| {
                        NetError::Timeout(String::from("QUIC connect timed out"))
                    }));
                }
                Err(_) => {
                    return Err(NetError::Timeout(String::from("QUIC connect timed out")));
                }
            }
        }
    }

    /// Closes the QUIC endpoint cleanly.
    pub fn close(&self) {
        self.endpoint.close(0_u32.into(), b"shutdown");
    }
}

fn validate_handshake_accept(
    accept: &HandshakeAccept,
    ticket: &RoomTicket,
    local_map_hash: [u8; 32],
    local_mod_hash: [u8; 32],
) -> Result<(), NetError> {
    if accept.host_peer != ticket.host_peer {
        return Err(NetError::Crypto(format!(
            "HandshakeAccept host_peer {} does not match ticket host_peer {}",
            accept.host_peer.to_hex(),
            ticket.host_peer.to_hex()
        )));
    }
    if accept.map_hash != local_map_hash {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&local_map_hash),
            actual: hex32(&accept.map_hash),
        });
    }
    if accept.mod_bundle_hash != local_mod_hash {
        return Err(NetError::ModRegistryMismatch {
            diff: format_mod_mismatch_diff(local_mod_hash, accept.mod_bundle_hash, &[], &[]),
        });
    }
    let slot = usize::from(accept.assigned_player.0);
    if slot == 0 || slot >= MAX_MULTIPLAYER_PLAYERS {
        return Err(NetError::InvalidFrame(format!(
            "HandshakeAccept assigned invalid guest player slot P{} (expected 1..{MAX_MULTIPLAYER_PLAYERS})",
            accept.assigned_player.0
        )));
    }
    Ok(())
}

const fn is_local_or_lan_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return v4.is_loopback() || v4.is_private() || v4.is_link_local();
            }
            let s = v6.segments();
            v6.is_loopback() || (s[0] & 0xFE00) == 0xFC00 || (s[0] & 0xFFC0) == 0xFE80
        }
    }
}

/// Interleaves public/WAN and LAN/loopback QUIC candidates (deduplicating and preserving relative
/// order within each class) so staggered parallel dialing always probes both public and LAN paths
/// immediately without a non-hairpinning public IP starving a LAN direct join.
#[must_use]
pub fn order_quic_dial_candidates(candidates: &[SocketAddr]) -> Vec<SocketAddr> {
    let mut public_addrs = Vec::new();
    let mut local_addrs = Vec::new();
    let first_is_local = candidates
        .first()
        .is_some_and(|addr| is_local_or_lan_ip(addr.ip()));
    for &addr in candidates {
        if is_local_or_lan_ip(addr.ip()) {
            if !local_addrs.contains(&addr) {
                local_addrs.push(addr);
            }
        } else if !public_addrs.contains(&addr) {
            public_addrs.push(addr);
        }
    }
    let mut ordered = Vec::with_capacity(public_addrs.len() + local_addrs.len());
    let (mut primary, mut secondary) = if first_is_local {
        (local_addrs.into_iter(), public_addrs.into_iter())
    } else {
        (public_addrs.into_iter(), local_addrs.into_iter())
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

fn collect_ticket_candidates(
    raw_addrs: &[String],
    local_addr: SocketAddr,
    is_dual_stack: bool,
) -> Result<Vec<SocketAddr>, NetError> {
    let local_is_v6 = local_addr.is_ipv6();
    let mut validated = Vec::new();
    for raw in raw_addrs {
        if let Ok(addr) = crate::lan::validate_peer_endpoint_addr(raw, true, "room ticket")
            && !validated.contains(&addr)
        {
            validated.push(addr);
        }
    }
    let mut candidates = if is_dual_stack {
        validated
    } else {
        let same_family: Vec<SocketAddr> = validated
            .iter()
            .copied()
            .filter(|addr| addr.is_ipv6() == local_is_v6)
            .collect();
        if same_family.is_empty() {
            validated
        } else {
            same_family
        }
    };
    // A socket explicitly bound to loopback (`127.0.0.1` / `[::1]`) cannot complete a
    // bidirectional UDP handshake with non-loopback LAN/WAN interfaces on strict BSD/macOS
    // routing stacks; prefer loopback candidates whenever any are present.
    if local_addr.ip().is_loopback() && candidates.iter().any(|addr| addr.ip().is_loopback()) {
        candidates.retain(|addr| addr.ip().is_loopback());
    }
    if candidates.is_empty() {
        return Err(NetError::InvalidFrame(String::from(
            "room ticket contains no valid dialable direct_addrs socket",
        )));
    }
    Ok(candidates)
}

fn peer_step_deadline(overall: Instant, cap: Duration) -> Instant {
    Instant::now()
        .checked_add(cap)
        .map_or(overall, |capped| capped.min(overall))
}

fn remaining_deadline(deadline: Instant, stage: &str) -> Result<Duration, NetError> {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return Err(NetError::Timeout(format!("{stage} timed out")));
    }
    Ok(rem)
}

struct InFlightHandshakeGuard {
    counter: Arc<AtomicUsize>,
}

impl InFlightHandshakeGuard {
    fn acquire(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for InFlightHandshakeGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

fn prune_accept_queue(queue: &mut VecDeque<(PreHandshakePeer, Instant)>) {
    let now = Instant::now();
    queue.retain(|(peer, enqueued_at)| {
        if peer.connection.close_reason().is_some() {
            return false;
        }
        if now.saturating_duration_since(*enqueued_at) >= QUIC_ACCEPT_QUEUE_TTL {
            peer.connection.close(0_u32.into(), b"accept_timeout");
            return false;
        }
        true
    });
}

fn deliver_queued_to_waiter(
    queue: &mut VecDeque<(PreHandshakePeer, Instant)>,
    waiter: &mut Option<oneshot::Sender<PreHandshakePeer>>,
) {
    if waiter.as_ref().is_some_and(oneshot::Sender::is_closed) {
        *waiter = None;
    }
    while waiter.is_some() && !queue.is_empty() {
        let Some(w) = waiter.take() else {
            break;
        };
        let Some((peer, enqueued_at)) = queue.pop_front() else {
            *waiter = Some(w);
            break;
        };
        if peer.connection.close_reason().is_some() {
            *waiter = Some(w);
            continue;
        }
        if let Err(peer) = w.send(peer) {
            queue.push_front((peer, enqueued_at));
        }
    }
}

fn enqueue_or_close_accepted(
    queue: &mut VecDeque<(PreHandshakePeer, Instant)>,
    waiter: &mut Option<oneshot::Sender<PreHandshakePeer>>,
    peer: PreHandshakePeer,
) {
    if peer.connection.close_reason().is_some() {
        return;
    }
    if let Some(w) = waiter.take() {
        if let Err(peer) = w.send(peer) {
            if queue.len() < MAX_ACCEPTED_QUIC_CONNECTIONS {
                queue.push_back((peer, Instant::now()));
            } else {
                peer.connection.close(0_u32.into(), b"accept_queue_full");
            }
        }
        return;
    }
    prune_accept_queue(queue);
    if queue.len() < MAX_ACCEPTED_QUIC_CONNECTIONS {
        queue.push_back((peer, Instant::now()));
    } else {
        peer.connection.close(0_u32.into(), b"accept_queue_full");
    }
}

async fn drive_incoming_pre_handshake(
    incoming: quinn::Incoming,
    in_flight: Arc<AtomicUsize>,
) -> Option<PreHandshakePeer> {
    let _guard = InFlightHandshakeGuard::acquire(in_flight);
    let conn = match tokio::time::timeout(QUIC_IN_FLIGHT_HANDSHAKE_TIMEOUT, incoming).await {
        Ok(Ok(conn)) => conn,
        Ok(Err(err)) => {
            tracing::debug!(%err, "incoming QUIC handshake failed");
            return None;
        }
        Err(_) => {
            tracing::debug!("incoming QUIC handshake timed out in accept pump");
            return None;
        }
    };
    let app_hs = async {
        let (control_send, mut control_recv) = conn
            .accept_bi()
            .await
            .map_err(|err| NetError::Transport(format!("accept control stream failed: {err}")))?;
        let hello_msg =
            read_framed_message_capped(&mut control_recv, MAX_HANDSHAKE_FRAME_BYTES).await?;
        Ok::<PreHandshakePeer, NetError>(PreHandshakePeer {
            connection: conn.clone(),
            control_send,
            control_recv,
            hello_msg,
        })
    };
    match tokio::time::timeout(QUIC_PEER_APP_HANDSHAKE_TIMEOUT, app_hs).await {
        Ok(Ok(peer)) => Some(peer),
        Ok(Err(err)) => {
            tracing::debug!(%err, "dropping incoming QUIC peer before HandshakeHello");
            conn.close(0_u32.into(), b"pre_handshake_error");
            None
        }
        Err(_) => {
            tracing::debug!("incoming QUIC peer timed out before HandshakeHello");
            conn.close(0_u32.into(), b"handshake_timeout");
            None
        }
    }
}

fn spawn_quic_accept_pump(
    endpoint: Endpoint,
    in_flight: Arc<AtomicUsize>,
) -> mpsc::Sender<oneshot::Sender<PreHandshakePeer>> {
    let (req_tx, mut req_rx) = mpsc::channel::<oneshot::Sender<PreHandshakePeer>>(1);
    tokio::spawn(async move {
        let mut pending = FuturesUnordered::new();
        let mut queue: VecDeque<(PreHandshakePeer, Instant)> =
            VecDeque::with_capacity(MAX_ACCEPTED_QUIC_CONNECTIONS);
        let mut waiter: Option<oneshot::Sender<PreHandshakePeer>> = None;
        let mut endpoint_closed = false;

        loop {
            prune_accept_queue(&mut queue);
            deliver_queued_to_waiter(&mut queue, &mut waiter);

            if endpoint_closed && pending.is_empty() && queue.is_empty() {
                break;
            }

            let next_expiry = queue.front().and_then(|(_, enqueued_at)| {
                enqueued_at
                    .checked_add(QUIC_ACCEPT_QUEUE_TTL)
                    .map(tokio::time::Instant::from_std)
            });

            tokio::select! {
                () = async {
                    if let Some(w) = waiter.as_mut() {
                        w.closed().await;
                    }
                }, if waiter.is_some() => {
                    waiter = None;
                }
                maybe_waiter = req_rx.recv(), if waiter.is_none() => {
                    if let Some(w) = maybe_waiter {
                        if !w.is_closed() {
                            waiter = Some(w);
                        }
                    } else {
                        for (peer, _) in queue.drain(..) {
                            peer.connection.close(0_u32.into(), b"endpoint_shutdown");
                        }
                        break;
                    }
                }
                incoming_opt = endpoint.accept(), if !endpoint_closed && pending.len() < MAX_IN_FLIGHT_QUIC_HANDSHAKES => {
                    match incoming_opt {
                        Some(incoming) => {
                            pending.push(drive_incoming_pre_handshake(
                                incoming,
                                Arc::clone(&in_flight),
                            ));
                        }
                        None => {
                            endpoint_closed = true;
                        }
                    }
                }
                Some(peer_opt) = pending.next(), if !pending.is_empty() => {
                    if let Some(peer) = peer_opt {
                        enqueue_or_close_accepted(&mut queue, &mut waiter, peer);
                    }
                }
                () = async {
                    if let Some(expiry) = next_expiry {
                        tokio::time::sleep_until(expiry).await;
                    }
                }, if next_expiry.is_some() => {}
            }
        }
    });
    req_tx
}

fn truncate_utf8_bytes(s: String, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = s;
    out.truncate(end);
    out
}

async fn send_reject_bounded(control_send: &mut SendStream, reason: String, deadline: Instant) {
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem.is_zero() {
        return;
    }
    let reason = truncate_utf8_bytes(reason, MAX_HANDSHAKE_REJECT_BYTES);
    let _ = tokio::time::timeout(
        rem.min(Duration::from_millis(500)),
        write_framed_message(control_send, &NetMessage::HandshakeReject { reason }),
    )
    .await;
    let _ = control_send.finish();
    let stop_rem = deadline
        .saturating_duration_since(Instant::now())
        .min(Duration::from_millis(500));
    if !stop_rem.is_zero() {
        let _ = tokio::time::timeout(stop_rem, control_send.stopped()).await;
    }
}

async fn write_chunked_state_resync(
    send: &mut SendStream,
    resync_epoch: u32,
    target_tick: Tick,
    save_bytes: &[u8],
    players: &[PlayerId],
    input_delay_ticks: u32,
) -> Result<(), NetError> {
    if save_bytes.len() > MAX_STATE_RESYNC_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch payload {} bytes exceeds MAX_STATE_RESYNC_BYTES ({MAX_STATE_RESYNC_BYTES})",
            save_bytes.len()
        )));
    }
    let total_chunks_usize = save_bytes.len().div_ceil(STATE_RESYNC_CHUNK_BYTES).max(1);
    let total_chunks = u32::try_from(total_chunks_usize).map_err(|_| {
        NetError::InvalidFrame(String::from("StateResyncEpoch chunk count overflow"))
    })?;
    if total_chunks > MAX_STATE_RESYNC_CHUNKS {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch chunk count {total_chunks} exceeds MAX_STATE_RESYNC_CHUNKS ({MAX_STATE_RESYNC_CHUNKS})"
        )));
    }
    let blake3_digest = *blake3::hash(save_bytes).as_bytes();
    let total_bytes = save_bytes.len() as u64;

    for (idx, slice) in save_bytes.chunks(STATE_RESYNC_CHUNK_BYTES).enumerate() {
        let chunk_index = u32::try_from(idx)
            .map_err(|_| NetError::InvalidFrame(String::from("chunk index overflow")))?;
        let chunk_players = if idx == 0 {
            players.to_vec()
        } else {
            Vec::new()
        };
        let msg = NetMessage::StateResyncEpochChunk {
            resync_epoch,
            target_tick,
            players: chunk_players,
            input_delay_ticks,
            chunk_index,
            total_chunks,
            total_bytes,
            blake3_digest,
            data: slice.to_vec(),
        };
        write_framed_message(send, &msg).await?;
    }
    Ok(())
}

/// Validates chunk-0 metadata before allocating any reassembly buffer, preventing eager 64 MiB
/// allocation `DoS` from forged `total_chunks` / `total_bytes` headers or undersized chunk 0 frames.
fn validate_chunked_resync_chunk0(
    first_chunk_index: u32,
    total_chunks: u32,
    total_bytes: u64,
    first_data_len: usize,
) -> Result<usize, NetError> {
    if first_chunk_index != 0 {
        return Err(NetError::InvalidFrame(format!(
            "expected StateResyncEpochChunk 0 first, got chunk {first_chunk_index}"
        )));
    }
    if total_chunks == 0 || total_chunks > MAX_STATE_RESYNC_CHUNKS {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch total_chunks {total_chunks} out of bounds (1..={MAX_STATE_RESYNC_CHUNKS})"
        )));
    }
    let expected_len = usize::try_from(total_bytes).map_err(|_| {
        NetError::InvalidFrame(String::from("StateResyncEpoch total_bytes overflow"))
    })?;
    if expected_len == 0 || expected_len > MAX_STATE_RESYNC_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch total_bytes {expected_len} out of bounds (1..={MAX_STATE_RESYNC_BYTES})"
        )));
    }
    let total_chunks_usize = usize::try_from(total_chunks).map_err(|_| {
        NetError::InvalidFrame(String::from("StateResyncEpoch total_chunks overflow"))
    })?;
    let max_possible_len = total_chunks_usize.saturating_mul(STATE_RESYNC_CHUNK_BYTES);
    let min_possible_len = total_chunks_usize
        .saturating_sub(1)
        .saturating_mul(STATE_RESYNC_CHUNK_BYTES)
        .saturating_add(1);
    if expected_len < min_possible_len || expected_len > max_possible_len {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch total_bytes {expected_len} inconsistent with total_chunks {total_chunks} (valid range {min_possible_len}..={max_possible_len})"
        )));
    }
    if first_data_len == 0 || first_data_len > STATE_RESYNC_CHUNK_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch chunk 0 length {first_data_len} out of bounds (1..={STATE_RESYNC_CHUNK_BYTES})"
        )));
    }
    if first_data_len > expected_len {
        return Err(NetError::InvalidFrame(String::from(
            "StateResyncEpoch chunk 0 exceeds declared total_bytes",
        )));
    }
    if total_chunks == 1 && first_data_len != expected_len {
        return Err(NetError::InvalidFrame(format!(
            "single-chunk StateResyncEpoch length {first_data_len} != declared total_bytes {expected_len}"
        )));
    }
    if total_chunks > 1 && first_data_len != STATE_RESYNC_CHUNK_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "multi-chunk StateResyncEpoch chunk 0 length {first_data_len} != STATE_RESYNC_CHUNK_BYTES ({STATE_RESYNC_CHUNK_BYTES})"
        )));
    }
    Ok(expected_len)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "transparent StateResyncEpochChunk reassembly with streaming allocation caps"
)]
async fn read_chunked_state_resync(
    recv: &mut RecvStream,
    resync_epoch: u32,
    target_tick: Tick,
    players: Vec<PlayerId>,
    input_delay_ticks: u32,
    first_chunk_index: u32,
    total_chunks: u32,
    total_bytes: u64,
    blake3_digest: [u8; 32],
    first_data: Vec<u8>,
    per_chunk_timeout: Duration,
    total_timeout: Duration,
) -> Result<NetMessage, NetError> {
    let expected_len = validate_chunked_resync_chunk0(
        first_chunk_index,
        total_chunks,
        total_bytes,
        first_data.len(),
    )?;

    // Never eagerly allocate `expected_len` (up to 64 MiB) from untrusted chunk-0 headers:
    // start bounded by chunk 0 (`<= STATE_RESYNC_CHUNK_BYTES`) and grow as verified chunks arrive.
    let mut reassembled = Vec::with_capacity(first_data.len().min(STATE_RESYNC_CHUNK_BYTES));
    reassembled.extend_from_slice(&first_data);

    let transfer_deadline = bounded_deadline(total_timeout, MAX_TRANSPORT_OPERATION_TIMEOUT);
    for expected_idx in 1..total_chunks {
        let remaining_total = transfer_deadline.saturating_duration_since(Instant::now());
        if remaining_total.is_zero() {
            return Err(NetError::Timeout(format!(
                "StateResyncEpoch total transfer timed out before chunk {expected_idx}/{total_chunks}"
            )));
        }
        let step_timeout = remaining_total.min(per_chunk_timeout);
        let next_msg = tokio::time::timeout(step_timeout, read_framed_message(recv))
            .await
            .map_err(|_| {
                if Instant::now() >= transfer_deadline {
                    NetError::Timeout(format!(
                        "StateResyncEpoch total transfer timed out waiting for chunk {expected_idx}/{total_chunks}"
                    ))
                } else {
                    NetError::Timeout(format!(
                        "StateResyncEpoch chunk {expected_idx}/{total_chunks} read timed out"
                    ))
                }
            })??;
        let (c_epoch, c_tick, c_idx, c_total, c_bytes, c_digest, data) = match next_msg {
            NetMessage::StateResyncEpochChunk {
                resync_epoch,
                target_tick,
                chunk_index,
                total_chunks,
                total_bytes,
                blake3_digest,
                data,
                ..
            } => (
                resync_epoch,
                target_tick,
                chunk_index,
                total_chunks,
                total_bytes,
                blake3_digest,
                data,
            ),
            other => {
                return Err(NetError::InvalidFrame(format!(
                    "expected StateResyncEpochChunk {expected_idx}/{total_chunks}, got {other:?}"
                )));
            }
        };
        if c_epoch != resync_epoch
            || c_idx != expected_idx
            || c_tick != target_tick
            || c_total != total_chunks
            || c_bytes != total_bytes
            || c_digest != blake3_digest
        {
            return Err(NetError::InvalidFrame(format!(
                "inconsistent StateResyncEpochChunk metadata at index {c_idx} (expected {expected_idx})"
            )));
        }
        if data.is_empty() || data.len() > STATE_RESYNC_CHUNK_BYTES {
            return Err(NetError::InvalidFrame(format!(
                "StateResyncEpoch chunk {expected_idx} length {} out of bounds (1..={STATE_RESYNC_CHUNK_BYTES})",
                data.len()
            )));
        }
        if expected_idx + 1 < total_chunks && data.len() != STATE_RESYNC_CHUNK_BYTES {
            return Err(NetError::InvalidFrame(format!(
                "non-final StateResyncEpoch chunk {expected_idx} length {} != STATE_RESYNC_CHUNK_BYTES ({STATE_RESYNC_CHUNK_BYTES})",
                data.len()
            )));
        }
        if reassembled.len().saturating_add(data.len()) > expected_len {
            return Err(NetError::InvalidFrame(String::from(
                "StateResyncEpoch reassembly exceeds declared total_bytes",
            )));
        }
        reassembled.extend_from_slice(&data);
    }

    if reassembled.len() != expected_len {
        return Err(NetError::InvalidFrame(format!(
            "StateResyncEpoch reassembled length {} != declared {expected_len}",
            reassembled.len()
        )));
    }
    let actual_digest = *blake3::hash(&reassembled).as_bytes();
    if actual_digest != blake3_digest {
        return Err(NetError::InvalidFrame(String::from(
            "StateResyncEpoch BLAKE3 integrity digest mismatch across chunks",
        )));
    }
    Ok(NetMessage::StateResyncEpoch {
        resync_epoch,
        target_tick,
        save_bytes: reassembled,
        players,
        input_delay_ticks,
    })
}

async fn write_framed_message(send: &mut SendStream, message: &NetMessage) -> Result<(), NetError> {
    let payload = postcard::to_stdvec(message).map_err(|err| NetError::Codec(err.to_string()))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(NetError::InvalidFrame(format!(
            "outgoing frame {} bytes exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})",
            payload.len()
        )));
    }
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| NetError::InvalidFrame(String::from("frame length overflow")))?;
    send.write_all(&len_u32.to_be_bytes())
        .await
        .map_err(|err| NetError::Transport(format!("QUIC write header failed: {err}")))?;
    send.write_all(&payload)
        .await
        .map_err(|err| NetError::Transport(format!("QUIC write payload failed: {err}")))?;
    Ok(())
}

async fn read_framed_message(recv: &mut RecvStream) -> Result<NetMessage, NetError> {
    read_framed_message_capped(recv, MAX_FRAME_BYTES).await
}

async fn read_framed_message_capped(
    recv: &mut RecvStream,
    max_frame_bytes: usize,
) -> Result<NetMessage, NetError> {
    let mut header = [0_u8; 4];
    recv.read_exact(&mut header)
        .await
        .map_err(|err| NetError::Transport(format!("QUIC read header failed: {err}")))?;
    let frame_len = u32::from_be_bytes(header) as usize;
    if frame_len == 0 || frame_len > max_frame_bytes {
        return Err(NetError::InvalidFrame(format!(
            "incoming frame length {frame_len} out of bounds (1..={max_frame_bytes})"
        )));
    }
    let mut payload = vec![0_u8; frame_len];
    recv.read_exact(&mut payload)
        .await
        .map_err(|err| NetError::Transport(format!("QUIC read payload failed: {err}")))?;
    decode_framed_message(&payload)
}

fn decode_framed_message(payload: &[u8]) -> Result<NetMessage, NetError> {
    match postcard::take_from_bytes::<NetMessage>(payload) {
        Ok((message, [])) => Ok(message),
        Ok((_, trailing)) => Err(NetError::InvalidFrame(format!(
            "trailing bytes ({}) after framed NetMessage payload",
            trailing.len()
        ))),
        Err(err) => Err(NetError::Codec(err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_chunked_resync_chunk0_blocks_eager_allocation_dos_and_inconsistent_bounds() {
        // Exact #223 #12 repro: ~100-byte forged chunk 0 claiming total_chunks=64, total_bytes=64 MiB.
        assert!(matches!(
            validate_chunked_resync_chunk0(0, 64, MAX_STATE_RESYNC_BYTES as u64, 100),
            Err(NetError::InvalidFrame(_))
        ));
        // Forged small chunk 0 claiming 63 MiB + 1 across 64 chunks.
        let min_64 = (63 * STATE_RESYNC_CHUNK_BYTES + 1) as u64;
        assert!(matches!(
            validate_chunked_resync_chunk0(0, 64, min_64, 100),
            Err(NetError::InvalidFrame(_))
        ));
        // Declared total_bytes exceeds total_chunks * STATE_RESYNC_CHUNK_BYTES.
        assert!(matches!(
            validate_chunked_resync_chunk0(
                0,
                2,
                MAX_STATE_RESYNC_BYTES as u64,
                STATE_RESYNC_CHUNK_BYTES
            ),
            Err(NetError::InvalidFrame(_))
        ));
        // Declared total_bytes is <= (total_chunks - 1) * STATE_RESYNC_CHUNK_BYTES.
        assert!(matches!(
            validate_chunked_resync_chunk0(
                0,
                64,
                (2 * STATE_RESYNC_CHUNK_BYTES) as u64,
                STATE_RESYNC_CHUNK_BYTES
            ),
            Err(NetError::InvalidFrame(_))
        ));
        // Non-zero first chunk index, zero/excess chunks, zero/excess total_bytes, bad chunk lengths.
        assert!(
            validate_chunked_resync_chunk0(1, 2, (STATE_RESYNC_CHUNK_BYTES + 1) as u64, 1).is_err()
        );
        assert!(validate_chunked_resync_chunk0(0, 0, 100, 100).is_err());
        assert!(
            validate_chunked_resync_chunk0(
                0,
                MAX_STATE_RESYNC_CHUNKS + 1,
                MAX_STATE_RESYNC_BYTES as u64,
                STATE_RESYNC_CHUNK_BYTES
            )
            .is_err()
        );
        assert!(validate_chunked_resync_chunk0(0, 1, 0, 0).is_err());
        assert!(
            validate_chunked_resync_chunk0(
                0,
                64,
                (MAX_STATE_RESYNC_BYTES + 1) as u64,
                STATE_RESYNC_CHUNK_BYTES
            )
            .is_err()
        );
        assert!(validate_chunked_resync_chunk0(0, 1, 512, 256).is_err());
        assert!(validate_chunked_resync_chunk0(0, 1, 512, 1024).is_err());

        // Valid single-chunk and multi-chunk headers succeed.
        assert_eq!(validate_chunked_resync_chunk0(0, 1, 512, 512).unwrap(), 512);
        let three_chunk_len = 2 * STATE_RESYNC_CHUNK_BYTES + 123;
        assert_eq!(
            validate_chunked_resync_chunk0(0, 3, three_chunk_len as u64, STATE_RESYNC_CHUNK_BYTES)
                .unwrap(),
            three_chunk_len
        );
    }

    #[test]
    fn validate_handshake_accept_rejects_mismatched_host_hashes_and_invalid_slots() {
        let ticket = RoomTicket {
            version: ROOM_TICKET_VERSION,
            room_code: String::from("ROOM-VAL"),
            host_peer: PeerId([0x11; 32]),
            mode: P2pMode::DirectTicket,
            direct_addrs: vec![String::from("127.0.0.1:40000")],
            nostr_relays: Vec::new(),
            cert_fingerprint: [0x22; 32],
            map_hash: [0x33; 32],
            mod_registry_hash: [0x44; 32],
        };
        let valid = HandshakeAccept {
            host_peer: PeerId([0x11; 32]),
            assigned_player: PlayerId(1),
            map_hash: [0x33; 32],
            mod_bundle_hash: [0x44; 32],
        };
        assert!(validate_handshake_accept(&valid, &ticket, [0x33; 32], [0x44; 32]).is_ok());

        let mut bad_host = valid.clone();
        bad_host.host_peer = PeerId([0x99; 32]);
        assert!(matches!(
            validate_handshake_accept(&bad_host, &ticket, [0x33; 32], [0x44; 32]),
            Err(NetError::Crypto(_))
        ));

        let mut bad_map = valid.clone();
        bad_map.map_hash = [0xAA; 32];
        assert!(matches!(
            validate_handshake_accept(&bad_map, &ticket, [0x33; 32], [0x44; 32]),
            Err(NetError::MapHashMismatch { .. })
        ));

        let mut bad_mod = valid.clone();
        bad_mod.mod_bundle_hash = [0xBB; 32];
        assert!(matches!(
            validate_handshake_accept(&bad_mod, &ticket, [0x33; 32], [0x44; 32]),
            Err(NetError::ModRegistryMismatch { .. })
        ));

        let mut slot_zero = valid.clone();
        slot_zero.assigned_player = PlayerId(0);
        assert!(matches!(
            validate_handshake_accept(&slot_zero, &ticket, [0x33; 32], [0x44; 32]),
            Err(NetError::InvalidFrame(_))
        ));

        let mut slot_oob = valid;
        slot_oob.assigned_player = PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap());
        assert!(matches!(
            validate_handshake_accept(&slot_oob, &ticket, [0x33; 32], [0x44; 32]),
            Err(NetError::InvalidFrame(_))
        ));
    }

    #[test]
    fn truncated_postcard_rules_are_rejected() {
        for message in [
            NetMessage::LobbyRulesSync(MatchRulesSync::default()),
            NetMessage::StartMatch {
                seed: 7,
                map_id: "dual_ridge".into(),
                rules: MatchRulesSync::default(),
            },
        ] {
            let mut payload = postcard::to_stdvec(&message).unwrap();
            assert_eq!(decode_framed_message(&payload).unwrap(), message);
            assert_eq!(payload.pop(), Some(0));
            assert!(matches!(
                decode_framed_message(&payload),
                Err(NetError::Codec(_))
            ));
            payload.pop();
            assert!(matches!(
                decode_framed_message(&payload),
                Err(NetError::Codec(_))
            ));
        }
    }

    #[test]
    fn match_rules_sync_requires_all_fields_and_enforces_control_bounds() {
        let def = MatchRulesSync::default();
        assert_eq!(def.starting_units, StartingUnitsPreset::Default);
        assert!(!def.revealed_map);
        assert!(!def.lock_teams);

        // Full current JSON round-trips cleanly.
        let full_json = serde_json::to_string(&def).unwrap();
        let roundtripped: MatchRulesSync = serde_json::from_str(&full_json).unwrap();
        assert_eq!(roundtripped, def);

        // Partial / omitted-tail JSON payload MUST be strictly rejected.
        let partial_json = r#"{
            "game_mode_id": "standard_skirmish",
            "starting_credits": 4000,
            "income_multiplier_pct": 150,
            "unit_cap_per_team": 1000,
            "nukes_enabled": false,
            "shared_control": true,
            "fog_mode": "Regular"
        }"#;
        assert!(serde_json::from_str::<MatchRulesSync>(partial_json).is_err());

        // Omitting even an optional field (`mode_rules`) MUST also be rejected.
        let mut missing_mode_rules: serde_json::Value = serde_json::to_value(&def).unwrap();
        missing_mode_rules
            .as_object_mut()
            .unwrap()
            .remove("mode_rules");
        assert!(serde_json::from_value::<MatchRulesSync>(missing_mode_rules).is_err());

        // Current postcard discriminants after retiring non-epoch variants:
        // LobbyRulesSync=18, InGameChat=19, KickPlayer=20, SetSpectator=21, ReturnToBattleroom=22.
        let rules_bytes =
            postcard::to_stdvec(&NetMessage::LobbyRulesSync(MatchRulesSync::default())).unwrap();
        let chat_bytes = postcard::to_stdvec(&NetMessage::InGameChat {
            sender_name: String::from("Cmdr"),
            team: TeamId(0),
            team_only: true,
            text: String::from("push"),
        })
        .unwrap();
        let kick_bytes = postcard::to_stdvec(&NetMessage::KickPlayer {
            target_player: PlayerId(1),
            reason: String::from("afk"),
        })
        .unwrap();
        let spec_bytes = postcard::to_stdvec(&NetMessage::SetSpectator {
            player: PlayerId(2),
            spectator: true,
        })
        .unwrap();
        let ret_bytes = postcard::to_stdvec(&NetMessage::ReturnToBattleroom).unwrap();
        assert_eq!(rules_bytes[0], 18);
        assert_eq!(chat_bytes[0], 19);
        assert_eq!(kick_bytes[0], 20);
        assert_eq!(spec_bytes[0], 21);
        assert_eq!(ret_bytes[0], 22);

        // Control bounds reject oversized chat/kick strings and out-of-range player slots.
        assert!(
            NetMessage::InGameChat {
                sender_name: "A".repeat(MAX_CHAT_SENDER_BYTES + 1),
                team: TeamId(0),
                team_only: false,
                text: String::from("hi"),
            }
            .validate_control_bounds()
            .is_err()
        );
        assert!(
            NetMessage::InGameChat {
                sender_name: String::from("Host"),
                team: TeamId(0),
                team_only: true,
                text: "x".repeat(MAX_CHAT_TEXT_BYTES + 1),
            }
            .validate_control_bounds()
            .is_err()
        );
        assert!(
            NetMessage::KickPlayer {
                target_player: PlayerId(1),
                reason: "r".repeat(MAX_KICK_REASON_BYTES + 1),
            }
            .validate_control_bounds()
            .is_err()
        );
        assert!(
            NetMessage::KickPlayer {
                target_player: PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()),
                reason: String::from("oob"),
            }
            .validate_control_bounds()
            .is_err()
        );
        assert!(
            NetMessage::SetSpectator {
                player: PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()),
                spectator: true,
            }
            .validate_control_bounds()
            .is_err()
        );
        assert!(
            NetMessage::ReturnToBattleroom
                .validate_control_bounds()
                .is_ok()
        );
    }

    #[test]
    fn wave3b_typed_lobby_rules_color_request_and_ai_slot_bounds() {
        let def = MatchRulesSync::default();
        for required_field in ["max_players", "player_colors"] {
            let mut missing: serde_json::Value = serde_json::to_value(&def).unwrap();
            missing.as_object_mut().unwrap().remove(required_field);
            assert!(
                serde_json::from_value::<MatchRulesSync>(missing).is_err(),
                "omitting MatchRulesSync.{required_field} must be rejected"
            );
        }

        let sample_peer = LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: PeerId([0; 32]),
            player_name: String::from("AI"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: Some(3),
        };
        let mut missing_ai: serde_json::Value = serde_json::to_value(&sample_peer).unwrap();
        missing_ai.as_object_mut().unwrap().remove("ai_difficulty");
        assert!(serde_json::from_value::<LobbyPeerEntry>(missing_ai).is_err());

        for bad_max in [0_u8, 1, u8::try_from(MAX_MULTIPLAYER_PLAYERS + 1).unwrap()] {
            let bad = MatchRulesSync {
                max_players: bad_max,
                ..MatchRulesSync::default()
            };
            assert!(
                NetMessage::LobbyRulesSync(bad)
                    .validate_control_bounds()
                    .is_err()
            );
        }
        let mut oob_color_slot = MatchRulesSync::default();
        oob_color_slot
            .player_colors
            .insert(PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()), 0);
        assert!(
            NetMessage::LobbyRulesSync(oob_color_slot)
                .validate_control_bounds()
                .is_err()
        );
        let mut oob_color_val = MatchRulesSync::default();
        oob_color_val
            .player_colors
            .insert(PlayerId(0), u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap());
        assert!(
            NetMessage::LobbyRulesSync(oob_color_val)
                .validate_control_bounds()
                .is_err()
        );

        assert!(
            NetMessage::RequestColorChange { color_index: 9 }
                .validate_control_bounds()
                .is_ok()
        );
        assert!(
            NetMessage::RequestColorChange {
                color_index: u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap(),
            }
            .validate_control_bounds()
            .is_err()
        );

        assert!(
            NetMessage::PeerRosterUpdate {
                peers: vec![sample_peer.clone()],
            }
            .validate_control_bounds()
            .is_ok()
        );
        let mut bad_ai_peer = sample_peer;
        bad_ai_peer.ai_difficulty = Some(MAX_AI_DIFFICULTY_CODE + 1);
        assert!(
            NetMessage::PeerRosterUpdate {
                peers: vec![bad_ai_peer],
            }
            .validate_control_bounds()
            .is_err()
        );
    }

    #[tokio::test]
    async fn dual_stack_stun_bind_returns_shared_punch_socket_for_ipv4_bursts() {
        let peer_id = PeerId([0xD7; 32]);
        let identity = PeerIdentity::generate(peer_id).unwrap();
        let (ep, punch_socket) = QuicP2pEndpoint::bind_dual_stack_with_stun_and_punch_socket(
            0,
            identity,
            &[],
            Duration::from_millis(50),
        )
        .await
        .unwrap();
        let punch_sock = punch_socket.expect("dual-stack bind must return cloned punch_socket");
        assert_eq!(
            punch_sock.local_addr().unwrap().port(),
            ep.local_addr().port(),
            "punch socket must share exact bound QUIC UDP port"
        );

        let observer =
            StdUdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        observer
            .set_read_timeout(Some(Duration::from_millis(500)))
            .unwrap();
        let observer_addr = observer.local_addr().unwrap();

        let sent = send_udp_hole_punch_burst(
            &punch_sock,
            &[observer_addr],
            "DUAL-PUNCH",
            peer_id,
            2,
            Duration::from_millis(5),
        )
        .await
        .unwrap();
        assert_eq!(sent, 2);

        let mut buf = [0_u8; 128];
        for expected_nonce in 0_u64..2 {
            let (n, src) = observer.recv_from(&mut buf).unwrap();
            assert_eq!(
                src.port(),
                ep.local_addr().port(),
                "RWPUNCH1 datagram must originate from exact bound QUIC UDP port"
            );
            assert_eq!(
                &buf[..n],
                encode_udp_punch_packet("DUAL-PUNCH", peer_id, expected_nonce).as_slice()
            );
        }

        // Also verify IPv4-only fallback socket cleanly unmaps IPv4-mapped IPv6 targets.
        let v4_sender =
            StdUdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
        let mapped_target = SocketAddr::V6(SocketAddrV6::new(
            Ipv4Addr::LOCALHOST.to_ipv6_mapped(),
            observer_addr.port(),
            0,
            0,
        ));
        let mapped_sent = send_udp_hole_punch_burst(
            &v4_sender,
            &[mapped_target],
            "MAPPED-V4",
            peer_id,
            1,
            Duration::ZERO,
        )
        .await
        .unwrap();
        assert_eq!(mapped_sent, 1);
        let (n, _) = observer.recv_from(&mut buf).unwrap();
        assert_eq!(
            &buf[..n],
            encode_udp_punch_packet("MAPPED-V4", peer_id, 0).as_slice()
        );

        ep.close();
    }

    #[test]
    fn net006_decode_framed_message_rejects_trailing_garbage() {
        let ping = NetMessage::Ping {
            nonce: 42,
            sent_ms: 1_234,
        };
        let exact = postcard::to_stdvec(&ping).unwrap();
        assert_eq!(decode_framed_message(&exact).unwrap(), ping);

        // Appending even 1 trailing byte must be rejected with InvalidFrame.
        let mut with_tail = postcard::to_stdvec(&ping).unwrap();
        with_tail.push(0xAA);
        assert!(matches!(
            decode_framed_message(&with_tail),
            Err(NetError::InvalidFrame(_))
        ));

        // Large trailing garbage payload must also be rejected cleanly.
        let mut with_large_tail = postcard::to_stdvec(&ping).unwrap();
        with_large_tail.extend(std::iter::repeat_n(0_u8, 4_096));
        assert!(matches!(
            decode_framed_message(&with_large_tail),
            Err(NetError::InvalidFrame(_))
        ));

        // Truncated LobbyRulesSync (missing the trailing player_starting_units map) and
        // LobbyRulesSync with trailing garbage are both strictly rejected.
        let rules_msg = NetMessage::LobbyRulesSync(MatchRulesSync::default());
        let mut truncated = postcard::to_stdvec(&rules_msg).unwrap();
        assert_eq!(truncated.pop(), Some(0));
        assert!(matches!(
            decode_framed_message(&truncated),
            Err(NetError::Codec(_))
        ));

        let mut rules_with_garbage = postcard::to_stdvec(&rules_msg).unwrap();
        rules_with_garbage.push(0x7F);
        assert!(matches!(
            decode_framed_message(&rules_with_garbage),
            Err(NetError::InvalidFrame(_))
        ));
    }

    #[test]
    fn mod017_format_mod_mismatch_diff_reports_load_order_difference() {
        let core = ModDigestEntry {
            mod_id: String::from("core"),
            version: String::from("1.0.0"),
            hash_hex: String::from("aaaa"),
        };
        let mod_a = ModDigestEntry {
            mod_id: String::from("mod_a"),
            version: String::from("1.0.0"),
            hash_hex: String::from("bbbb"),
        };
        let mod_b = ModDigestEntry {
            mod_id: String::from("mod_b"),
            version: String::from("1.0.0"),
            hash_hex: String::from("cccc"),
        };

        let host_mods = vec![core.clone(), mod_a.clone(), mod_b.clone()];
        let peer_mods = vec![core.clone(), mod_b.clone(), mod_a.clone()];
        let diff = format_mod_mismatch_diff([0x11; 32], [0x22; 32], &host_mods, &peer_mods);
        assert!(
            diff.contains(
                "  ! load order differs: host=[core, mod_a, mod_b] vs peer=[core, mod_b, mod_a]"
            ),
            "expected load-order diff line, got:\n{diff}"
        );

        let hello = HandshakeHello {
            protocol_version: NET_PROTOCOL_VERSION,
            peer_id: PeerId([1; 32]),
            player_name: String::from("peer"),
            map_hash: [0x33; 32],
            mod_bundle_hash: [0x22; 32],
            mods: peer_mods,
        };
        let err = verify_handshake(&hello, [0x33; 32], [0x11; 32], &host_mods).unwrap_err();
        match err {
            NetError::ModRegistryMismatch { diff } => {
                assert!(diff.contains(
                    "  ! load order differs: host=[core, mod_a, mod_b] vs peer=[core, mod_b, mod_a]"
                ));
            }
            other => panic!("expected ModRegistryMismatch, got {other:?}"),
        }

        // When sets differ (missing/extra), do not emit a spurious load-order line.
        let set_diff = format_mod_mismatch_diff([0x11; 32], [0x22; 32], &host_mods, &[core, mod_a]);
        assert!(set_diff.contains("missing mod 'mod_b'"));
        assert!(!set_diff.contains("load order differs"));
    }

    #[test]
    fn phase3_medium7_lobby_rules_and_start_match_enforce_tech_level_cap() {
        for bad_cap in [0_u8, 5, 255] {
            let bad_rules = MatchRulesSync {
                mode_rules: Some(rw_types::ModeRules {
                    tech_level_cap: bad_cap,
                    ..rw_types::ModeRules::default()
                }),
                ..MatchRulesSync::default()
            };
            assert!(
                NetMessage::LobbyRulesSync(bad_rules.clone())
                    .validate_control_bounds()
                    .is_err(),
                "LobbyRulesSync must reject tech_level_cap={bad_cap}"
            );
            assert!(
                NetMessage::StartMatch {
                    seed: 42,
                    map_id: String::from("dual_ridge"),
                    rules: bad_rules,
                }
                .validate_control_bounds()
                .is_err(),
                "StartMatch must reject tech_level_cap={bad_cap}"
            );
        }
        for valid_cap in 1_u8..=4 {
            let ok_rules = MatchRulesSync {
                mode_rules: Some(rw_types::ModeRules {
                    tech_level_cap: valid_cap,
                    ..rw_types::ModeRules::default()
                }),
                ..MatchRulesSync::default()
            };
            assert!(
                NetMessage::LobbyRulesSync(ok_rules.clone())
                    .validate_control_bounds()
                    .is_ok(),
                "LobbyRulesSync must accept tech_level_cap={valid_cap}"
            );
            assert!(
                NetMessage::StartMatch {
                    seed: 42,
                    map_id: String::from("dual_ridge"),
                    rules: ok_rules,
                }
                .validate_control_bounds()
                .is_ok(),
                "StartMatch must accept tech_level_cap={valid_cap}"
            );
        }
    }
}
