//! Shared error types and deterministic hex formatting utilities for `rw-net`.

use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant};

use rw_types::{Tick, TicketCodecError};
use thiserror::Error;

/// Errors raised by the serverless P2P transport, signaling, lockstep, and replay layers.
#[derive(Debug, Error)]
pub enum NetError {
    /// Failed to encode or decode an `rw1:` room ticket or [`rw_types::PeerId`].
    #[error(transparent)]
    Ticket(#[from] TicketCodecError),
    /// Peer attempted to join with a mismatched [`rw_types::BakedRegistry`] hash.
    #[error("mod registry hash mismatch between peers: {diff}")]
    ModRegistryMismatch {
        /// Human-readable summary of mismatched mod digests.
        diff: String,
    },
    /// Peer attempted to join with a mismatched map hash.
    #[error("map content hash mismatch between peers (expected {expected}, got {actual})")]
    MapHashMismatch {
        /// Host expected map hash hex.
        expected: String,
        /// Remote peer map hash hex.
        actual: String,
    },
    /// Lockstep desync detected between two peers at the same tick.
    #[error("lockstep checksum desync at tick {tick:?}: {summary}")]
    DesyncDetected {
        /// First tick where peer checksums diverged.
        tick: Tick,
        /// Human-readable diverged subsystem summary.
        summary: String,
    },
    /// Underlying OS socket or file I/O failure.
    #[error("network I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Binary serialization or deserialization failure (`postcard`).
    #[error("binary framing error: {0}")]
    Codec(String),
    /// JSON serialization or deserialization failure.
    #[error("JSON protocol error: {0}")]
    Json(#[from] serde_json::Error),
    /// Cryptographic key, TLS certificate, or Schnorr signature error.
    #[error("cryptographic verification error: {0}")]
    Crypto(String),
    /// Wire packet failed magic header, version, or size validation.
    #[error("invalid protocol frame: {0}")]
    InvalidFrame(String),
    /// QUIC connection, stream, or handshake error.
    #[error("QUIC transport error: {0}")]
    Transport(String),
    /// Peer rejected the lobby handshake explicitly.
    #[error("handshake rejected by peer: {reason}")]
    HandshakeRejected {
        /// Rejection reason reported by the remote peer.
        reason: String,
    },
    /// Operation timed out waiting for network peer or relay.
    #[error("network operation timed out: {0}")]
    Timeout(String),
    /// Simulation initialization or replay execution error.
    #[error("simulation error: {0}")]
    Sim(String),
}

/// Encodes a `32`-byte digest as lowercase `64`-character hexadecimal.
#[must_use]
pub fn hex32(bytes: &[u8; 32]) -> String {
    hex_encode(bytes)
}

/// Encodes an arbitrary byte slice as lowercase hexadecimal.
#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &byte in bytes {
        out.push(nibble_to_hex(byte >> 4));
        out.push(nibble_to_hex(byte & 0x0F));
    }
    out
}

/// Decodes a hexadecimal string into raw bytes.
///
/// # Errors
/// Returns [`NetError::Crypto`] if the string has odd length or non-hex characters.
pub fn hex_decode(input: &str) -> Result<Vec<u8>, NetError> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return Err(NetError::Crypto(String::from("odd-length hex string")));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let (pairs, _) = bytes.as_chunks::<2>();
    for &[hi_b, lo_b] in pairs {
        let hi = hex_to_nibble(hi_b)
            .ok_or_else(|| NetError::Crypto(String::from("invalid hex digit")))?;
        let lo = hex_to_nibble(lo_b)
            .ok_or_else(|| NetError::Crypto(String::from("invalid hex digit")))?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

/// Decodes a `64`-character hexadecimal string into a fixed `32`-byte array without heap allocation.
///
/// # Errors
/// Returns [`NetError::Crypto`] if length is not `64` or characters are invalid hex.
pub fn hex_decode_32(input: &str) -> Result<[u8; 32], NetError> {
    let bytes = input.as_bytes();
    if bytes.len() != 64 {
        return Err(NetError::Crypto(String::from(
            "expected 32-byte (64-char) hex digest",
        )));
    }
    let mut out = [0_u8; 32];
    let (pairs, _) = bytes.as_chunks::<2>();
    for (slot, &[hi_b, lo_b]) in out.iter_mut().zip(pairs.iter()) {
        let hi = hex_to_nibble(hi_b)
            .ok_or_else(|| NetError::Crypto(String::from("invalid hex digit")))?;
        let lo = hex_to_nibble(lo_b)
            .ok_or_else(|| NetError::Crypto(String::from("invalid hex digit")))?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

/// Decodes a `128`-character hexadecimal string into a fixed `64`-byte array without heap allocation.
///
/// # Errors
/// Returns [`NetError::Crypto`] if length is not `128` or characters are invalid hex.
pub fn hex_decode_64(input: &str) -> Result<[u8; 64], NetError> {
    let bytes = input.as_bytes();
    if bytes.len() != 128 {
        return Err(NetError::Crypto(String::from(
            "expected 64-byte (128-char) hex signature",
        )));
    }
    let mut out = [0_u8; 64];
    let (pairs, _) = bytes.as_chunks::<2>();
    for (slot, &[hi_b, lo_b]) in out.iter_mut().zip(pairs.iter()) {
        let hi = hex_to_nibble(hi_b)
            .ok_or_else(|| NetError::Crypto(String::from("invalid hex digit")))?;
        let lo = hex_to_nibble(lo_b)
            .ok_or_else(|| NetError::Crypto(String::from("invalid hex digit")))?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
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

/// Returns the workspace `rustls` `ring` cryptographic provider used by `quinn`.
#[must_use]
#[expect(
    deprecated,
    reason = "quinn 0.11 enables rustls-ring as the workspace TLS crypto provider"
)]
pub fn ring_crypto_provider() -> quinn::rustls::crypto::CryptoProvider {
    quinn::rustls::crypto::ring::default_provider()
}

/// Returns a process-wide cached `rustls` `ring` cryptographic provider for CSPRNG access
/// without constructing a fresh `CryptoProvider` per call.
#[must_use]
pub(crate) fn shared_ring_crypto_provider() -> &'static quinn::rustls::crypto::CryptoProvider {
    static PROVIDER: OnceLock<quinn::rustls::crypto::CryptoProvider> = OnceLock::new();
    PROVIDER.get_or_init(ring_crypto_provider)
}

/// Installs the default `ring` TLS crypto provider for `rustls` once per process.
pub fn ensure_rustls_provider() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let _ = ring_crypto_provider().install_default();
    });
}

/// Computes an overflow-safe monotonic deadline bounded by `max_timeout`.
#[must_use]
pub(crate) fn bounded_deadline(timeout: Duration, max_timeout: Duration) -> Instant {
    let now = Instant::now();
    let clamped = timeout.min(max_timeout);
    now.checked_add(clamped).unwrap_or(now)
}

/// Returns current Unix timestamp in seconds (`0` if system clock precedes epoch).
#[must_use]
pub fn unix_timestamp_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
