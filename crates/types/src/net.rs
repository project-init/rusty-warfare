//! Serverless pure-Rust peer-to-peer multiplayer & Nostr signaling contracts.
//!
//! Zero central or dedicated game server is required, and zero JavaScript/Pear
//! runtimes are used:
//! - [`P2pMode::LanDiscovery`]: UDP LAN broadcast discovery + direct QUIC.
//! - [`P2pMode::DirectTicket`]: Copy-paste `rw1:` tickets over offline LAN/VPN + direct QUIC.
//! - [`P2pMode::NostrP2p`]: Public Nostr relays (`tokio-tungstenite` + `k256` Schnorr)
//!   for serverless lobby discovery, room codes, and NAT hole-punching signaling,
//!   paired with direct P2P QUIC/UDP (`quinn` + `rcgen`).

use core::fmt;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::commands::StampedCommand;
use crate::ids::{PlayerId, Tick};

/// Default lockstep input delay in `60 Hz` ticks (`6` ticks = `100 ms`).
pub const DEFAULT_INPUT_DELAY_TICKS: u32 = 6;

/// Current binary version tag embedded in `rw1:` room tickets.
pub const ROOM_TICKET_VERSION: u8 = 1;

/// Human-facing prefix for compact Rusty Warfare serverless room tickets.
pub const ROOM_TICKET_PREFIX: &str = "rw1:";

/// Maximum encoded byte length permitted by [`RoomTicket::encode_rw1`] and [`RoomTicket::decode_rw1`] (`8 KiB`).
pub const MAX_ROOM_TICKET_ENCODED_BYTES: usize = 8 * 1024;

/// Parameterized replaceable Nostr event kind (NIP-33) for serverless Rusty Warfare lobby beacons.
pub const NOSTR_KIND_LOBBY_BEACON: u16 = 30_720;

/// Parameterized replaceable Nostr event kind (NIP-33) for peer-to-peer NAT hole-punching signaling.
pub const NOSTR_KIND_NAT_SIGNAL: u16 = 30_721;

/// Default public Nostr relays matching `RW_NOSTR_RELAYS` in `mise.toml`.
pub const DEFAULT_NOSTR_RELAYS: [&str; 3] = [
    "wss://relay.damus.io",
    "wss://nos.lol",
    "wss://relay.primal.net",
];

/// Serverless peer-to-peer connectivity mode.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum P2pMode {
    /// Local network UDP broadcast discovery + direct QUIC mesh.
    LanDiscovery,
    /// Copy-paste `rw1:` ticket connection (offline LAN, WireGuard/Tailscale, or port-forward).
    DirectTicket,
    /// Serverless public Nostr relay signaling (WebSocket + Schnorr) + direct QUIC hole-punch.
    #[default]
    NostrP2p,
}

/// `32`-byte peer cryptographic identity (x-only `secp256k1` Nostr pubkey or BLAKE3 key).
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct PeerId(pub [u8; 32]);

impl PeerId {
    /// Encodes the `32`-byte peer key as lowercase hexadecimal (`64` chars).
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.0 {
            let hi = nibble_to_hex(byte >> 4);
            let lo = nibble_to_hex(byte & 0x0F);
            out.push(hi);
            out.push(lo);
        }
        out
    }

    /// Parses a `64`-character hexadecimal [`PeerId`].
    ///
    /// # Errors
    /// Returns [`TicketCodecError::InvalidHex`] if length is not `64` or contains non-hex digits.
    pub fn from_hex(hex_str: &str) -> Result<Self, TicketCodecError> {
        let bytes = hex_str.as_bytes();
        if bytes.len() != 64 {
            return Err(TicketCodecError::InvalidHex);
        }
        let mut out = [0_u8; 32];
        let (pairs, _) = bytes.as_chunks::<2>();
        for (i, &[hi_byte, lo_byte]) in pairs.iter().enumerate() {
            let hi = hex_to_nibble(hi_byte).ok_or(TicketCodecError::InvalidHex)?;
            let lo = hex_to_nibble(lo_byte).ok_or(TicketCodecError::InvalidHex)?;
            out[i] = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

impl fmt::Debug for PeerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PeerId({})", &self.to_hex()[..12])
    }
}

const fn nibble_to_hex(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'a' + (n - 10)) as char,
        _ => '0',
    }
}

const fn hex_to_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Errors encountered while encoding or decoding an `rw1:` [`RoomTicket`] or [`PeerId`].
#[derive(Debug, Error, Eq, PartialEq)]
pub enum TicketCodecError {
    /// Input did not start with `rw1:`.
    #[error("room ticket must start with '{ROOM_TICKET_PREFIX}'")]
    MissingPrefix,
    /// Encoded ticket exceeded [`MAX_ROOM_TICKET_ENCODED_BYTES`].
    #[error("room ticket length {len} exceeds maximum {max} bytes")]
    PayloadTooLarge {
        /// Actual trimmed byte length of the input string.
        len: usize,
        /// Configured upper bound in bytes.
        max: usize,
    },
    /// `Base64URL` payload decoding failed.
    #[error("invalid base64url ticket payload")]
    InvalidBase64,
    /// Postcard binary encoding or decoding failed.
    #[error("ticket binary serialization error: {0}")]
    Postcard(String),
    /// Ticket version byte does not match [`ROOM_TICKET_VERSION`].
    #[error("unsupported room ticket version {found} (expected {ROOM_TICKET_VERSION})")]
    UnsupportedVersion {
        /// Encoded version found in the ticket.
        found: u8,
    },
    /// Invalid hexadecimal string for [`PeerId`].
    #[error("invalid 64-character hex peer id")]
    InvalidHex,
}

/// Compact serverless room ticket exchanged via clipboard (`rw1:...`), LAN beacon, or Nostr.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RoomTicket {
    /// Ticket schema version (`ROOM_TICKET_VERSION`).
    pub version: u8,
    /// Human-readable room code (e.g. `NEON-7X4K`).
    pub room_code: String,
    /// Host peer cryptographic identity.
    pub host_peer: PeerId,
    /// Transport discovery mode.
    pub mode: P2pMode,
    /// Direct socket candidates (`ip:port`) for LAN/VPN/reflexive NAT punch.
    pub direct_addrs: Vec<String>,
    /// Public Nostr relay WebSocket URLs used when `mode == P2pMode::NostrP2p`.
    pub nostr_relays: Vec<String>,
    /// Pinned `32`-byte fingerprint of the host's ephemeral `rcgen` QUIC TLS certificate.
    pub cert_fingerprint: [u8; 32],
    /// Expected map content BLAKE3 digest.
    pub map_hash: [u8; 32],
    /// Expected [`crate::BakedRegistry`] BLAKE3 digest.
    pub mod_registry_hash: [u8; 32],
}

impl RoomTicket {
    /// Serializes this room ticket into the compact `rw1:<base64url>` wire string.
    ///
    /// # Errors
    /// Returns [`TicketCodecError::Postcard`] if binary serialization fails or
    /// [`TicketCodecError::PayloadTooLarge`] if the encoded ticket exceeds
    /// [`MAX_ROOM_TICKET_ENCODED_BYTES`].
    pub fn encode_rw1(&self) -> Result<String, TicketCodecError> {
        let raw =
            postcard::to_stdvec(self).map_err(|err| TicketCodecError::Postcard(err.to_string()))?;
        let b64_len = (raw.len() / 3)
            .saturating_mul(4)
            .saturating_add(match raw.len() % 3 {
                0 => 0,
                1 => 2,
                _ => 3,
            });
        let encoded_len = ROOM_TICKET_PREFIX.len().saturating_add(b64_len);
        if encoded_len > MAX_ROOM_TICKET_ENCODED_BYTES {
            return Err(TicketCodecError::PayloadTooLarge {
                len: encoded_len,
                max: MAX_ROOM_TICKET_ENCODED_BYTES,
            });
        }
        let mut out = String::with_capacity(encoded_len);
        out.push_str(ROOM_TICKET_PREFIX);
        URL_SAFE_NO_PAD.encode_string(raw, &mut out);
        Ok(out)
    }

    /// Parses a compact `rw1:<base64url>` room ticket string.
    ///
    /// # Errors
    /// Returns [`TicketCodecError`] on oversized input, missing prefix, malformed base64url,
    /// corrupted or trailing postcard bytes, or unsupported ticket version.
    pub fn decode_rw1(encoded: &str) -> Result<Self, TicketCodecError> {
        let trimmed = encoded.trim();
        if trimmed.len() > MAX_ROOM_TICKET_ENCODED_BYTES {
            return Err(TicketCodecError::PayloadTooLarge {
                len: trimmed.len(),
                max: MAX_ROOM_TICKET_ENCODED_BYTES,
            });
        }
        let body = trimmed
            .strip_prefix(ROOM_TICKET_PREFIX)
            .ok_or(TicketCodecError::MissingPrefix)?;
        let raw = URL_SAFE_NO_PAD
            .decode(body)
            .map_err(|_| TicketCodecError::InvalidBase64)?;
        let (ticket, remainder): (Self, &[u8]) = postcard::take_from_bytes(&raw)
            .map_err(|err| TicketCodecError::Postcard(err.to_string()))?;
        if !remainder.is_empty() {
            return Err(TicketCodecError::Postcard(format!(
                "unexpected {} trailing byte(s) in room ticket payload",
                remainder.len()
            )));
        }
        if ticket.version != ROOM_TICKET_VERSION {
            return Err(TicketCodecError::UnsupportedVersion {
                found: ticket.version,
            });
        }
        Ok(ticket)
    }
}

/// Signed ephemeral Nostr event advertising a serverless Rusty Warfare lobby on public relays.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NostrLobbyEvent {
    /// Nostr event SHA-256 ID (`32` bytes).
    pub id: [u8; 32],
    /// Ephemeral `secp256k1` x-only publisher key.
    pub pubkey: PeerId,
    /// Unix epoch timestamp in seconds.
    pub created_at: u64,
    /// Nostr event kind ([`NOSTR_KIND_LOBBY_BEACON`]).
    pub kind: u16,
    /// Room code tag (`d` / `rw-room`).
    pub room_code: String,
    /// Display name of host commander.
    pub host_name: String,
    /// Map identifier.
    pub map_id: String,
    /// Required [`crate::BakedRegistry`] BLAKE3 hash.
    pub mod_registry_hash: [u8; 32],
    /// Current connected player count.
    pub player_count: u8,
    /// Maximum player slots.
    pub max_players: u8,
    /// Embedded `rw1:` [`RoomTicket`] string.
    pub ticket_rw1: String,
    /// `64`-byte BIP-340 Schnorr signature bytes.
    pub sig: Vec<u8>,
}

/// Phase of serverless NAT hole-punching signaling over Nostr or LAN.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum NatSignalKind {
    /// Joining peer advertises its local + reflexive UDP endpoints to the host.
    PunchOffer,
    /// Host acknowledges and returns synchronized UDP punch endpoints + start nonce.
    PunchAnswer,
    /// Incremental STUN/reflexive UDP candidate discovered during hole-punching.
    ReflexiveCandidate,
    /// Hint when symmetric NAT blocks direct punch and a manual VPN/DirectTicket is advised.
    DirectTicketFallbackHint,
    /// Lightweight NAT pinhole keep-alive.
    KeepAlive,
}

/// Nostr signaling envelope (`kind = 30_721`) coordinating direct QUIC hole-punching.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct NatSignalEnvelope {
    /// Target room code.
    pub room_code: String,
    /// Sender peer identity.
    pub from_peer: PeerId,
    /// Intended recipient peer identity.
    pub to_peer: PeerId,
    /// Monotonic signaling nonce for replay rejection.
    pub nonce: u64,
    /// Signaling phase.
    pub kind: NatSignalKind,
    /// Candidate `ip:port` UDP sockets to punch simultaneously.
    pub endpoints: Vec<String>,
    /// Sender's pinned `rcgen` QUIC TLS certificate fingerprint.
    pub cert_fingerprint: [u8; 32],
    /// Unix timestamp in seconds.
    pub timestamp_unix_s: u64,
}

/// Configuration for the pure-Rust serverless P2P transport stack (`crates/net`).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct P2pTransportConfig {
    /// Connectivity mode.
    pub mode: P2pMode,
    /// UDP port used for LAN broadcast beacons.
    pub lan_broadcast_port: u16,
    /// Public Nostr relay WebSocket endpoints.
    pub nostr_relays: Vec<String>,
    /// Lockstep command input delay in `60 Hz` ticks (`6` = `100 ms`).
    pub input_delay_ticks: u32,
}

impl Default for P2pTransportConfig {
    fn default() -> Self {
        Self {
            mode: P2pMode::NostrP2p,
            lan_broadcast_port: 37_778,
            nostr_relays: DEFAULT_NOSTR_RELAYS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            input_delay_ticks: DEFAULT_INPUT_DELAY_TICKS,
        }
    }
}

/// Single deterministic lockstep turn payload exchanged between P2P peers over QUIC.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LockstepTurn {
    /// Simulation tick this turn applies to.
    pub tick: Tick,
    /// Active `60 Hz` input delay window (`6` ticks = `100 ms` default).
    pub input_delay_ticks: u32,
    /// Authoritative sender player slot.
    pub player: PlayerId,
    /// Deterministically ordered commands issued by `player` for `tick`.
    pub commands: Vec<StampedCommand>,
    /// Periodic BLAKE3 simulation checksum for immediate desync detection.
    pub checksum: Option<SimChecksums>,
}

/// Subsystem identified when comparing two diverged [`SimChecksums`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum ChecksumSubsystem {
    /// Unit arena state (positions, HP, velocities, orders).
    Units,
    /// Player credits, power, and production queues.
    Economy,
    /// Active projectiles and beams.
    Projectiles,
    /// Deterministic `ChaCha8Rng` stream state.
    Rng,
    /// Sandboxed Luau mod state table.
    ModState,
    /// Overall composite hash mismatch despite matching subsystem hashes.
    Overall,
}

/// Per-subsystem and composite BLAKE3 state digests computed at `60 Hz` checkpoints.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct SimChecksums {
    /// Tick at which these hashes were captured.
    pub tick: Tick,
    /// Composite BLAKE3 digest across tick + all five subsystem hashes.
    pub overall: [u8; 32],
    /// BLAKE3 digest of all live unit state.
    pub units: [u8; 32],
    /// BLAKE3 digest of player economies and queues.
    pub economy: [u8; 32],
    /// BLAKE3 digest of active projectiles.
    pub projectiles: [u8; 32],
    /// BLAKE3 digest of deterministic RNG state.
    pub rng: [u8; 32],
    /// BLAKE3 digest of sandboxed mod state.
    pub mod_state: [u8; 32],
}

impl SimChecksums {
    /// Builds [`SimChecksums`] and computes its canonical composite `overall` BLAKE3 digest.
    #[must_use]
    pub fn compute(
        tick: Tick,
        units: [u8; 32],
        economy: [u8; 32],
        projectiles: [u8; 32],
        rng: [u8; 32],
        mod_state: [u8; 32],
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rw-sim-checksum-v1");
        hasher.update(&tick.0.to_le_bytes());
        hasher.update(&units);
        hasher.update(&economy);
        hasher.update(&projectiles);
        hasher.update(&rng);
        hasher.update(&mod_state);
        let overall = *hasher.finalize().as_bytes();
        Self {
            tick,
            overall,
            units,
            economy,
            projectiles,
            rng,
            mod_state,
        }
    }

    /// Identifies the first subsystem where `self` diverges from `other`, if any.
    #[must_use]
    pub const fn first_divergence(&self, other: &Self) -> Option<ChecksumSubsystem> {
        if bytes32_eq(&self.overall, &other.overall) {
            return None;
        }
        if !bytes32_eq(&self.units, &other.units) {
            return Some(ChecksumSubsystem::Units);
        }
        if !bytes32_eq(&self.economy, &other.economy) {
            return Some(ChecksumSubsystem::Economy);
        }
        if !bytes32_eq(&self.projectiles, &other.projectiles) {
            return Some(ChecksumSubsystem::Projectiles);
        }
        if !bytes32_eq(&self.rng, &other.rng) {
            return Some(ChecksumSubsystem::Rng);
        }
        if !bytes32_eq(&self.mod_state, &other.mod_state) {
            return Some(ChecksumSubsystem::ModState);
        }
        Some(ChecksumSubsystem::Overall)
    }
}

const fn bytes32_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut i = 0;
    while i < 32 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
