//! Serverless pure-Rust peer-to-peer multiplayer, Nostr signaling, `60 Hz` lockstep,
//! and `.rwr` replay engine for **Rusty Warfare**.
//!
//! Zero central game server, zero JavaScript/Pear runtime:
//! - [`lan`]: Pure-Rust UDP broadcast LAN auto-discovery ([`lan::LobbyAnnouncement`]).
//! - [`nostr`]: Pure-Rust NIP-01 `secp256k1` Schnorr (`k256`) signaling & public lobby
//!   discovery (`kind = 30720` lobbies, `kind = 30721` NAT envelopes)
//!   over public Nostr relays (`tokio-tungstenite`) with concurrent queries & graceful offline fallback.
//! - [`stun`]: Pure-Rust RFC 5389 STUN Binding client (`XOR-MAPPED-ADDRESS` + `MAPPED-ADDRESS`
//!   fallback) probing the exact UDP socket bound by QUIC with fast non-blocking timeouts.
//! - [`transport`]: Direct P2P QUIC (`quinn` + ephemeral `rcgen` TLS certs pinned by
//!   BLAKE3 fingerprint), `rw1:` `RoomTicket` joining, `2..=10` player host-star relay,
//!   mid-match `MatchSave` reconnect resync, UDP hole-punching, and pre-match mod BLAKE3
//!   verification with exact human-readable diffing.
//! - [`lockstep`]: `60 Hz` [`lockstep::LockstepSession`] (`DEFAULT_INPUT_DELAY_TICKS = 6`,
//!   adaptive RTT delay, 60-tick [`rw_types::SimChecksums`] cross-checks, and [`lockstep::DesyncReport`]).
//! - [`mod_bridge`]: Shared [`rw_sim::ModEventSink`] / [`rw_modding::SimModBridge`] adapter
//!   bridging sandboxed Luau mod hooks to `SimWorldView` across replay verification, headless,
//!   and desktop play.
//! - [`replay`]: Compact `postcard`-serialized `.rwr` replays ([`replay::ReplayRecorder`],
//!   [`replay::ReplayPlayer`], [`replay::verify_replay_file`]) and deterministic mid-match
//!   [`replay::MatchSave`] save/load.

#![forbid(unsafe_code)]

pub mod error;
pub mod lan;
pub mod lockstep;
pub mod mod_bridge;
pub mod nostr;
pub mod replay;
pub mod stun;
pub mod transport;

pub use error::{NetError, hex32};
pub use lan::{
    DEFAULT_LAN_DISCOVERY_PORT, DiscoveredLanLobby, LAN_BEACON_MAGIC, LanBroadcaster,
    LanDiscoveryListener, LanLobbyDirectory, LobbyAnnouncement, MAX_LAN_BEACON_BYTES,
    MAX_LAN_LOBBIES_PER_SOURCE_IP, MAX_LAN_LOBBY_ENTRIES, MAX_LOBBY_MAP_ID_BYTES,
    MAX_LOBBY_NAME_BYTES, MAX_TICKET_DIRECT_ADDRS, MAX_TICKET_RW1_BYTES, decode_beacon,
    encode_beacon,
};
pub use lockstep::{
    CHECKSUM_INTERVAL_TICKS, DesyncReport, LockstepBuffer, LockstepSession, LockstepStepOutcome,
    MAX_COMMAND_UNITS, MAX_COMMAND_WAYPOINTS, MAX_TURN_COMMANDS, compare_checksums,
    validate_lockstep_turn_commands,
};
pub use nostr::{
    FetchReport, MAX_FETCH_EVENTS_PER_RELAY, MAX_NAT_SIGNAL_ENDPOINTS,
    MAX_NOSTR_TIMESTAMP_SKEW_SECS, MAX_POOL_RELAYS, MAX_TICKET_NOSTR_RELAYS, NOSTR_APP_TAG,
    NOSTR_KIND_LOBBY_ANNOUNCEMENT, NOSTR_KIND_NAT_SIGNAL_ENVELOPE, NostrEvent, NostrFilter,
    NostrKeypair, NostrRelayMessage, NostrRelayPool, PublishReport, format_close_message,
    format_event_message, format_req_message, is_allowed_ticket_relay_url, is_forbidden_relay_ip,
    nat_signal_d_tag, order_relay_dial_addrs, parse_lobby_announcement, parse_nat_signal,
    parse_relay_message, relay_dial_attempt_timeout, relays_from_env,
    resolve_and_validate_relay_addrs, sanitize_ticket_relays, sign_lobby_announcement,
    sign_nat_signal, validate_resolved_relay_addrs,
};
pub use replay::{
    CommandAuthority, MAX_REPLAY_FILE_BYTES, MAX_REPLAY_PLAYERS, MAX_REPLAY_SANDBOX_SPAWN_COUNT,
    MAX_REPLAY_SANDBOX_SPAWNS, MAX_REPLAY_TICKS, MAX_TEAMS, MAX_TREE_EDITS,
    MAX_WORLD_PENDING_COMMANDS, MatchSave, REPLAY_FORMAT_VERSION, REPLAY_MAGIC, ReplayCommand,
    ReplayFile, ReplayHeader, ReplayPlayer, ReplayRecorder, ReplaySpeed, ReplayTickFrame,
    ReplayVerificationReport, SAVE_FORMAT_VERSION, SAVE_MAGIC, SavedWorldRules,
    normalize_replay_game_mode, validate_replay_command_bounds, verify_replay, verify_replay_file,
    verify_replay_file_with_assets_dir, verify_replay_with_assets,
    verify_replay_with_assets_and_hooks, verify_replay_with_assets_mode_and_hooks,
};
pub use stun::{
    DEFAULT_STUN_SERVERS, DEFAULT_STUN_TIMEOUT, MAX_STUN_IP_TARGETS, MAX_STUN_TIMEOUT,
    STUN_ATTR_MAPPED_ADDRESS, STUN_ATTR_XOR_MAPPED_ADDRESS, STUN_BINDING_REQUEST,
    STUN_BINDING_RESPONSE_SUCCESS, STUN_HEADER_LEN, STUN_MAGIC_COOKIE, discover_public_addr,
    discover_public_addr_on_socket, encode_binding_request, encode_mapped_response,
    encode_xor_mapped_response, generate_transaction_id, parse_binding_response,
};
pub use transport::{
    HandshakeAccept, HandshakeHello, LobbyPeerEntry, MAX_ACCEPTED_QUIC_CONNECTIONS,
    MAX_AI_DIFFICULTY_CODE, MAX_CHAT_SENDER_BYTES, MAX_CHAT_TEXT_BYTES, MAX_DESYNC_SUBSYSTEMS,
    MAX_FRAME_BYTES, MAX_HANDSHAKE_MODS, MAX_HANDSHAKE_REJECT_BYTES, MAX_IN_FLIGHT_QUIC_HANDSHAKES,
    MAX_KICK_REASON_BYTES, MAX_MOD_DIGEST_FIELD_BYTES, MAX_MULTIPLAYER_PLAYERS,
    MAX_PLAYER_COLOR_INDICES, MAX_PLAYER_NAME_BYTES, MAX_ROOM_CODE_BYTES, MAX_ROOM_PASSWORD_BYTES,
    MAX_STAT_NAME_BYTES, MAX_STATE_RESYNC_BYTES, MAX_STATE_RESYNC_CHUNKS,
    MAX_SURRENDER_TURN_COMMANDS, MatchRulesSync, ModDigestEntry, NET_PROTOCOL_VERSION, NetMessage,
    PeerAuthProof, PeerIdentity, QuicP2pEndpoint, QuicPeerConnection, RECOMMENDED_CONNECT_TIMEOUT,
    RW_QUIC_ALPN, STATE_RESYNC_CHUNK_BYTES, STATE_RESYNC_CHUNK_TIMEOUT, STATE_RESYNC_TOTAL_TIMEOUT,
    UDP_PUNCH_MAGIC, build_pinned_client_config, detect_lan_ipv4, encode_udp_punch_packet,
    format_mod_mismatch_diff, order_quic_dial_candidates, peer_server_name,
    send_udp_hole_punch_burst, sign_handshake_proof, sign_reconnect_proof,
    validate_handshake_bounds, validate_lockstep_turn_bounds,
    verify_authenticated_reconnect_request, verify_handshake, verify_handshake_proof,
    verify_reconnect_request,
};

use rw_types::{P2pMode, P2pTransportConfig, PeerId, ROOM_TICKET_VERSION, RoomTicket};

/// Builds a canonical `rw1:` [`RoomTicket`] from local host transport config.
#[must_use]
pub fn build_room_ticket(
    config: &P2pTransportConfig,
    room_code: impl Into<String>,
    host_peer: PeerId,
    direct_addrs: Vec<String>,
    cert_fingerprint: [u8; 32],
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
        host_peer,
        mode: config.mode,
        direct_addrs,
        nostr_relays,
        cert_fingerprint,
        map_hash,
        mod_registry_hash,
    }
}

/// Verifies a joining peer's map & mod registry digests against the host's [`RoomTicket`].
///
/// # Errors
/// Returns [`NetError::MapHashMismatch`] or [`NetError::ModRegistryMismatch`] on mismatch.
pub fn verify_ticket_compatibility(
    ticket: &RoomTicket,
    local_map_hash: [u8; 32],
    local_mod_registry_hash: [u8; 32],
) -> Result<(), NetError> {
    if ticket.map_hash != local_map_hash {
        return Err(NetError::MapHashMismatch {
            expected: hex32(&ticket.map_hash),
            actual: hex32(&local_map_hash),
        });
    }
    if ticket.mod_registry_hash != local_mod_registry_hash {
        return Err(NetError::ModRegistryMismatch {
            diff: format_mod_mismatch_diff(
                ticket.mod_registry_hash,
                local_mod_registry_hash,
                &[],
                &[],
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rw_types::{DEFAULT_INPUT_DELAY_TICKS, LockstepTurn, PlayerId, SimChecksums, Tick};

    use super::*;

    #[test]
    fn lockstep_buffer_waits_for_all_peers_and_detects_desync() {
        let mut buf = LockstepBuffer::new([PlayerId(0), PlayerId(1)], DEFAULT_INPUT_DELAY_TICKS);
        assert_eq!(buf.schedule_tick(Tick(10)), Tick(16));

        let cs_ok = SimChecksums::compute(Tick(16), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
        buf.insert_turn(LockstepTurn {
            tick: Tick(16),
            input_delay_ticks: DEFAULT_INPUT_DELAY_TICKS,
            player: PlayerId(0),
            commands: vec![],
            checksum: Some(cs_ok),
        });
        assert!(!buf.is_tick_ready(Tick(16)));

        buf.insert_turn(LockstepTurn {
            tick: Tick(16),
            input_delay_ticks: DEFAULT_INPUT_DELAY_TICKS,
            player: PlayerId(1),
            commands: vec![],
            checksum: Some(cs_ok),
        });
        assert!(buf.is_tick_ready(Tick(16)));
        assert_eq!(buf.pop_ready_turn(Tick(16)).unwrap(), Some(vec![]));

        // Diverged checksum on the same checkpoint tick (Tick(22)) triggers DesyncDetected
        let cs_ok_22 = SimChecksums::compute(Tick(22), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
        let cs_bad = SimChecksums::compute(Tick(22), [9; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
        buf.insert_turn(LockstepTurn {
            tick: Tick(22),
            input_delay_ticks: DEFAULT_INPUT_DELAY_TICKS,
            player: PlayerId(0),
            commands: vec![],
            checksum: Some(cs_ok_22),
        });
        buf.insert_turn(LockstepTurn {
            tick: Tick(22),
            input_delay_ticks: DEFAULT_INPUT_DELAY_TICKS,
            player: PlayerId(1),
            commands: vec![],
            checksum: Some(cs_bad),
        });
        let err = buf.pop_ready_turn(Tick(22)).unwrap_err();
        assert!(matches!(
            err,
            NetError::DesyncDetected { tick: Tick(22), .. }
        ));
    }
}
