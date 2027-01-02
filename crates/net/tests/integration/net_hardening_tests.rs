//! Targeted protocol, transport, lockstep, replay/save, Nostr, and LAN hardening regressions.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use rw_net::error::{hex_decode_32, hex_decode_64};
use rw_net::lan::{LanBroadcaster, LanDiscoveryListener, LobbyAnnouncement};
use rw_net::lockstep::{
    DesyncReport, LockstepBuffer, LockstepSession, MAX_COMMAND_UNITS, MAX_COMMAND_WAYPOINTS,
    MAX_TURN_COMMANDS, compare_checksums,
};
use rw_net::nostr::{
    NOSTR_KIND_LOBBY_ANNOUNCEMENT, NostrFilter, NostrKeypair, NostrRelayPool,
    is_allowed_ticket_relay_url, is_forbidden_relay_ip, resolve_and_validate_relay_addrs,
    sign_lobby_announcement,
};
use rw_net::replay::{
    CommandAuthority, MAX_INCOME_TRANSITIONS, MAX_REGISTRY_TRANSITIONS, MAX_REPLAY_PLAYERS,
    MAX_TEAMS, MAX_TREE_EDITS, MatchSave, ReplayCommand, ReplayFile, ReplayPlayer, ReplayRecorder,
};
use rw_net::transport::{
    HandshakeAccept, HandshakeHello, LobbyPeerEntry, MAX_DESYNC_SUBSYSTEMS, MAX_HANDSHAKE_MODS,
    MAX_HANDSHAKE_REJECT_BYTES, MAX_IN_FLIGHT_QUIC_HANDSHAKES, MAX_KICK_REASON_BYTES,
    MAX_MOD_DIGEST_FIELD_BYTES, MAX_MULTIPLAYER_PLAYERS, MAX_PLAYER_NAME_BYTES,
    MAX_ROOM_PASSWORD_BYTES, MAX_STAT_NAME_BYTES, MAX_SURRENDER_TURN_COMMANDS, MatchRulesSync,
    ModDigestEntry, NET_PROTOCOL_VERSION, NetMessage, PeerIdentity, QuicP2pEndpoint, RoomPassword,
    TeamMatchStats, sign_reconnect_proof, validate_handshake_bounds,
};
use rw_net::{NetError, hex32};
use rw_sim::{SimWorld, default_cyberpunk_registry};
use rw_types::{
    BiomeKind, LockstepTurn, MatchConfig, P2pMode, P2pTransportConfig, PeerId, PlayerCommand,
    PlayerControl, PlayerId, PlayerSlot, ROOM_TICKET_VERSION, RoomTicket, SIM_TICK_HZ,
    SimChecksums, StampedCommand, TeamId, Tick,
};
use tokio::net::{TcpListener, UdpSocket};
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;

fn sample_announcement_with_mode(
    host_peer: PeerId,
    room_code: &str,
    ts: u64,
    mode: P2pMode,
) -> LobbyAnnouncement {
    let map_hash = [0x11; 32];
    let mod_hash = [0x22; 32];
    let ticket = RoomTicket {
        version: ROOM_TICKET_VERSION,
        room_code: room_code.to_owned(),
        host_peer,
        mode,
        direct_addrs: vec![String::from("127.0.0.1:37777")],
        nostr_relays: Vec::new(),
        cert_fingerprint: [0x33; 32],
        map_hash,
        mod_registry_hash: mod_hash,
    };
    LobbyAnnouncement {
        room_code: room_code.to_owned(),
        room_name: String::from("Hardening Room"),
        host_name: String::from("Host"),
        host_peer,
        map_id: String::from("industrial_flat"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 4,
        map_hash,
        mod_bundle_hash: mod_hash,
        quic_addr: String::from("127.0.0.1:37777"),
        ticket_rw1: ticket.encode_rw1().unwrap(),
        timestamp_unix_s: ts,
    }
}

fn sample_announcement(host_peer: PeerId, room_code: &str, ts: u64) -> LobbyAnnouncement {
    sample_announcement_with_mode(host_peer, room_code, ts, P2pMode::LanDiscovery)
}

#[tokio::test]
async fn quic_accept_pump_preserves_concurrent_joiners_and_caps_inflight_flood() {
    let host_keys = NostrKeypair::from_secret_bytes([0x11; 32]).unwrap();
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_ep = Arc::new(
        QuicP2pEndpoint::bind(
            loopback,
            PeerIdentity::generate_authenticated(host_keys).unwrap(),
        )
        .unwrap(),
    );
    let map_hash = [0xA1; 32];
    let mod_hash = [0xB2; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "CONC-JOIN",
        map_hash,
        mod_hash,
    );

    // 1. Launch 4 concurrent legitimate guests against a single sequential accept loop.
    //    Previously, finishing guest #1 dropped pending FuturesUnordered handshakes for #2..#4.
    let mut guest_tasks = Vec::new();
    for idx in 1_u8..=4 {
        let kp = NostrKeypair::from_secret_bytes([0x20 + idx; 32]).unwrap();
        let ep = QuicP2pEndpoint::bind(loopback, PeerIdentity::generate_authenticated(kp).unwrap())
            .unwrap();
        let ticket_clone = ticket.clone();
        guest_tasks.push(tokio::spawn(async move {
            ep.connect_ticket(
                &ticket_clone,
                map_hash,
                mod_hash,
                Vec::new(),
                format!("Guest{idx}"),
                Duration::from_secs(5),
            )
            .await
        }));
    }

    let mut accepted_names = Vec::new();
    for slot_idx in 1_u8..=4 {
        let conn = host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                move |_| Ok(PlayerId(slot_idx)),
                Duration::from_secs(5),
            )
            .await
            .expect("concurrent legitimate guest must not be dropped by accept pump");
        accepted_names.push(conn.remote_player_name().to_owned());
    }
    assert_eq!(accepted_names.len(), 4);
    for task in guest_tasks {
        let guest_conn = task.await.unwrap().expect("guest connect must succeed");
        guest_conn.close("done");
    }

    // 2. Flood the host UDP port with > MAX_IN_FLIGHT_QUIC_HANDSHAKES half-open QUIC Initial-like
    //    packets from distinct ephemeral sockets and verify in-flight count stays bounded.
    let host_addr = host_ep.local_addr();
    let mut flood_socks = Vec::new();
    for i in 0..(MAX_IN_FLIGHT_QUIC_HANDSHAKES + 16) {
        let sock = UdpSocket::bind(loopback).await.unwrap();
        // Minimal 1200-byte QUIC v1 Initial-shaped packet (triggers quinn Incoming/rejection path).
        let mut pkt = vec![0_u8; 1200];
        pkt[0] = 0xC3; // Long header, Initial
        pkt[1..5].copy_from_slice(&0x0000_0001_u32.to_be_bytes());
        pkt[5] = 8; // DCID len
        pkt[6..14].copy_from_slice(&(i as u64).to_be_bytes());
        let _ = sock.send_to(&pkt, host_addr).await;
        flood_socks.push(sock);
    }

    let flood_accept = host_ep
        .accept_authenticated_peer_with_slot_resolver(
            map_hash,
            mod_hash,
            &[],
            |_| Ok(PlayerId(5)),
            Duration::from_millis(120),
        )
        .await;
    assert!(matches!(flood_accept, Err(NetError::Timeout(_))));
    assert!(
        host_ep.in_flight_handshake_count() <= MAX_IN_FLIGHT_QUIC_HANDSHAKES,
        "in-flight handshakes {} exceeded hard cap {MAX_IN_FLIGHT_QUIC_HANDSHAKES}",
        host_ep.in_flight_handshake_count()
    );
    drop(flood_socks);
    host_ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies full guest->host control authority allowlist and rejected host/handshake/turn variants"
)]
async fn guest_control_authority_enforces_strict_allowlist_and_reconnect_peer_id() {
    let host_keys = NostrKeypair::from_secret_bytes([0x31; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x32; 32]).unwrap();
    let other_keys = NostrKeypair::from_secret_bytes([0x33; 32]).unwrap();
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));

    let host_ep = Arc::new(
        QuicP2pEndpoint::bind(
            loopback,
            PeerIdentity::generate_authenticated(host_keys.clone()).unwrap(),
        )
        .unwrap(),
    );
    let guest_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(guest_keys.clone()).unwrap(),
    )
    .unwrap();
    let map_hash = [0x44; 32];
    let mod_hash = [0x55; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "AUTH-ALLOW",
        map_hash,
        mod_hash,
    );

    let (h_res, g_res) = tokio::join!(
        host_ep.accept_authenticated_peer_with_slot_resolver(
            map_hash,
            mod_hash,
            &[],
            |_| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        guest_ep.connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "Guest1",
            Duration::from_secs(3),
        )
    );
    let host_conn = h_res.unwrap();
    let guest_conn = g_res.unwrap();

    let dummy_cs = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let dummy_turn = LockstepTurn {
        tick: Tick(1),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: Vec::new(),
        checksum: None,
    };
    let dummy_hello = HandshakeHello {
        protocol_version: NET_PROTOCOL_VERSION,
        peer_id: guest_keys.peer_id(),
        player_name: String::from("Guest1"),
        map_hash,
        mod_bundle_hash: mod_hash,
        mods: Vec::new(),
    };

    // Every Host-only, handshake, unauthenticated reconnect, and turn variant MUST be rejected.
    let forbidden_msgs = vec![
        NetMessage::RoomSetup {
            locked: true,
            starts: BTreeMap::new(),
        },
        NetMessage::LaunchEpoch(2),
        NetMessage::MatchPause(Some(Tick(10))),
        NetMessage::SurrenderProgress {
            votes: 1,
            eligible: 1,
        },
        NetMessage::SurrenderTurn {
            epoch: 0,
            turn: dummy_turn.clone(),
            players: vec![PlayerId(1)],
        },
        NetMessage::MatchStatistics {
            tick: Tick(60),
            result: None,
            teams: BTreeMap::new(),
            players: BTreeMap::new(),
        },
        NetMessage::HandshakeAccept(HandshakeAccept {
            host_peer: host_keys.peer_id(),
            assigned_player: PlayerId(1),
            map_hash,
            mod_bundle_hash: mod_hash,
        }),
        NetMessage::LobbyRulesSync(MatchRulesSync::default()),
        NetMessage::PeerRosterUpdate { peers: Vec::new() },
        NetMessage::Hello(dummy_hello.clone()),
        NetMessage::EpochTurn {
            epoch: 0,
            turn: dummy_turn.clone(),
        },
        NetMessage::EpochRelayedTurn {
            epoch: 0,
            turn: dummy_turn,
        },
        // Spoofed AuthenticatedReconnectRequest carrying another peer's ID.
        NetMessage::AuthenticatedReconnectRequest {
            peer_id: other_keys.peer_id(),
            player_name: String::from("Spoofer"),
            room_code: String::from("AUTH-ALLOW"),
            map_hash,
            mod_bundle_hash: mod_hash,
            proof: sign_reconnect_proof(
                &other_keys,
                ticket.cert_fingerprint,
                "AUTH-ALLOW",
                map_hash,
                mod_hash,
                7,
            )
            .unwrap(),
        },
    ];

    for bad_msg in forbidden_msgs {
        let (send_res, recv_res) =
            tokio::join!(guest_conn.send_control(&bad_msg), host_conn.recv_control());
        send_res.unwrap();
        assert!(
            matches!(recv_res, Err(NetError::InvalidFrame(_))),
            "guest control message {bad_msg:?} must be rejected with InvalidFrame, got {recv_res:?}"
        );
    }

    // Legitimate allowlisted Guest->Host control messages MUST succeed.
    let valid_proof = sign_reconnect_proof(
        &guest_keys,
        ticket.cert_fingerprint,
        "AUTH-ALLOW",
        map_hash,
        mod_hash,
        8,
    )
    .unwrap();
    let allowed_msgs = vec![
        NetMessage::Ping {
            nonce: 1,
            sent_ms: 100,
        },
        NetMessage::Pong {
            nonce: 1,
            echoed_ms: 100,
        },
        NetMessage::LobbyChat {
            from: guest_keys.peer_id(),
            sender_name: String::from("Guest1"),
            text: String::from("gl hf"),
        },
        NetMessage::InGameChat {
            sender_name: String::from("Guest1"),
            team: TeamId(1),
            team_only: false,
            text: String::from("gg"),
        },
        NetMessage::ReadyState {
            peer: guest_keys.peer_id(),
            ready: true,
        },
        NetMessage::DesyncAlert(DesyncReport {
            tick: Tick(60),
            peer_a: PlayerId(0),
            peer_b: PlayerId(1),
            diverged_subsystems: vec!["units"],
            checksum_a: dummy_cs,
            checksum_b: dummy_cs,
        }),
        NetMessage::AuthenticatedReconnectRequest {
            peer_id: guest_keys.peer_id(),
            player_name: String::from("Guest1"),
            room_code: String::from("AUTH-ALLOW"),
            map_hash,
            mod_bundle_hash: mod_hash,
            proof: valid_proof,
        },
        NetMessage::SetSpectator {
            player: PlayerId(1),
            spectator: true,
        },
        NetMessage::RequestTeamChange { team: TeamId(2) },
        NetMessage::RequestColorChange { color_index: 4 },
        NetMessage::RequestMove(3),
        NetMessage::SurrenderVote(1),
    ];

    for ok_msg in allowed_msgs {
        let (send_res, recv_res) =
            tokio::join!(guest_conn.send_control(&ok_msg), host_conn.recv_control());
        send_res.unwrap();
        assert_eq!(recv_res.unwrap(), ok_msg);
    }

    guest_conn.close("done");
    host_ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies handshake and control frame bounds across all bounded NetMessage variants"
)]
async fn wire_bounds_reject_oversized_handshake_and_control_payloads() {
    let base_hello = HandshakeHello {
        protocol_version: NET_PROTOCOL_VERSION,
        peer_id: PeerId([0x01; 32]),
        player_name: String::from("Alice"),
        map_hash: [0x10; 32],
        mod_bundle_hash: [0x20; 32],
        mods: Vec::new(),
    };
    assert!(validate_handshake_bounds(&base_hello, &RoomPassword::default()).is_ok());

    let mut bad_name = base_hello.clone();
    bad_name.player_name = "A".repeat(MAX_PLAYER_NAME_BYTES + 1);
    assert!(matches!(
        validate_handshake_bounds(&bad_name, &RoomPassword::default()),
        Err(NetError::InvalidFrame(_))
    ));

    let mut too_many_mods = base_hello.clone();
    too_many_mods.mods = (0..=MAX_HANDSHAKE_MODS)
        .map(|i| ModDigestEntry {
            mod_id: format!("mod_{i}"),
            version: String::from("1.0.0"),
            hash_hex: hex32(&[0xAB; 32]),
        })
        .collect();
    assert!(matches!(
        validate_handshake_bounds(&too_many_mods, &RoomPassword::default()),
        Err(NetError::InvalidFrame(_))
    ));

    let oversized_pw = RoomPassword("p".repeat(MAX_ROOM_PASSWORD_BYTES + 1));
    assert!(matches!(
        validate_handshake_bounds(&base_hello, &oversized_pw),
        Err(NetError::InvalidFrame(_))
    ));

    // RequestMove out of bounds.
    assert!(matches!(
        NetMessage::RequestMove(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap())
            .validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // DesyncAlert with excessive diverged_subsystems.
    let cs = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let bad_desync = NetMessage::DesyncAlert(DesyncReport {
        tick: Tick(60),
        peer_a: PlayerId(0),
        peer_b: PlayerId(1),
        diverged_subsystems: vec!["units"; MAX_DESYNC_SUBSYSTEMS + 1],
        checksum_a: cs,
        checksum_b: cs,
    });
    assert!(matches!(
        bad_desync.validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // RoomSetup with out-of-range start slot.
    let mut bad_starts = BTreeMap::new();
    bad_starts.insert(PlayerId(0), u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap());
    assert!(matches!(
        NetMessage::RoomSetup {
            locked: false,
            starts: bad_starts,
        }
        .validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // MatchStatistics with oversized team name.
    let mut bad_teams = BTreeMap::new();
    bad_teams.insert(
        TeamId(0),
        TeamMatchStats {
            team: TeamId(0),
            name: "T".repeat(MAX_STAT_NAME_BYTES + 1),
            ..TeamMatchStats::default()
        },
    );
    assert!(matches!(
        NetMessage::MatchStatistics {
            tick: Tick(10),
            result: None,
            teams: bad_teams,
            players: BTreeMap::new(),
        }
        .validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // SurrenderTurn with mismatched command player (cmd.player != turn.player).
    let bad_surrender_owner = NetMessage::SurrenderTurn {
        epoch: 1,
        turn: LockstepTurn {
            tick: Tick(50),
            input_delay_ticks: 6,
            player: PlayerId(0),
            commands: vec![StampedCommand {
                tick: Tick(50),
                player: PlayerId(2),
                sequence: 1,
                command: PlayerCommand::Surrender,
            }],
            checksum: None,
        },
        players: vec![PlayerId(2)],
    };
    assert!(matches!(
        bad_surrender_owner.validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // SurrenderTurn exceeding command cap.
    let too_many_surrender_cmds = NetMessage::SurrenderTurn {
        epoch: 1,
        turn: LockstepTurn {
            tick: Tick(50),
            input_delay_ticks: 6,
            player: PlayerId(0),
            commands: (0..=MAX_SURRENDER_TURN_COMMANDS)
                .map(|seq| StampedCommand {
                    tick: Tick(50),
                    player: PlayerId(0),
                    sequence: u32::try_from(seq).unwrap(),
                    command: PlayerCommand::SetShareOptOut { opt_out: false },
                })
                .collect(),
            checksum: None,
        },
        players: vec![PlayerId(1)],
    };
    assert!(matches!(
        too_many_surrender_cmds.validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // PeerRosterUpdate exceeding MAX_MULTIPLAYER_PLAYERS.
    let too_many_peers = (0..=MAX_MULTIPLAYER_PLAYERS)
        .map(|i| LobbyPeerEntry {
            player: PlayerId(u8::try_from(i).unwrap()),
            peer_id: PeerId([u8::try_from(i).unwrap(); 32]),
            player_name: format!("P{i}"),
            team: 0,
            mod_verified: true,
            ready: false,
            connected: true,
            ai_difficulty: None,
        })
        .collect();
    assert!(matches!(
        NetMessage::PeerRosterUpdate {
            peers: too_many_peers,
        }
        .validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));

    // Live QUIC handshake rejection when guest supplies oversized player_name.
    let host_keys = NostrKeypair::from_secret_bytes([0x41; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x42; 32]).unwrap();
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(host_keys).unwrap(),
    )
    .unwrap();
    let guest_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(guest_keys).unwrap(),
    )
    .unwrap();
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "BOUNDS-HS",
        [0x10; 32],
        [0x20; 32],
    );
    // Client-side pre-validation rejects oversized player_name immediately before dialing (`P2NR-034`).
    let client_reject = guest_ep
        .connect_room(
            &ticket,
            [0x10; 32],
            [0x20; 32],
            Vec::new(),
            "X".repeat(MAX_PLAYER_NAME_BYTES + 10),
            RoomPassword::default(),
            Duration::from_secs(3),
        )
        .await;
    assert!(matches!(client_reject, Err(NetError::InvalidFrame(_))));

    // Host-side wire validation also rejects an oversized HandshakeHello sent by a raw QUIC client.
    let raw_client = quinn::Endpoint::client(loopback).unwrap();
    let client_cfg = rw_net::build_pinned_client_config(ticket.cert_fingerprint).unwrap();
    let sni = rw_net::peer_server_name(ticket.host_peer);
    let host_addr = host_ep.local_addr();
    let oversized_hello = NetMessage::Hello(HandshakeHello {
        protocol_version: NET_PROTOCOL_VERSION,
        peer_id: guest_ep.identity().peer_id(),
        player_name: "X".repeat(MAX_PLAYER_NAME_BYTES + 10),
        map_hash: [0x10; 32],
        mod_bundle_hash: [0x20; 32],
        mods: Vec::new(),
    });
    let (h_res, raw_res) = tokio::join!(
        host_ep.accept_room_peer(
            [0x10; 32],
            [0x20; 32],
            &[],
            |_, _| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        async {
            let conn = raw_client
                .connect_with(client_cfg, host_addr, &sni)
                .unwrap()
                .await
                .unwrap();
            let (mut send, _recv) = conn.open_bi().await.unwrap();
            let payload = postcard::to_stdvec(&oversized_hello).unwrap();
            let len_bytes = u32::try_from(payload.len()).unwrap().to_be_bytes();
            send.write_all(&len_bytes).await.unwrap();
            send.write_all(&payload).await.unwrap();
            let _ = send.finish();
            let _ = conn.closed().await;
            Ok::<_, NetError>(())
        }
    );
    assert!(matches!(h_res, Err(NetError::InvalidFrame(_))));
    assert!(raw_res.is_ok());
    raw_client.close(0_u32.into(), b"done");
    host_ep.close();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "simulates 3-player surrender, resync restore, and post-resync lockstep parity"
)]
fn lockstep_session_restores_command_authority_across_resync_without_desync() {
    let mut cfg = MatchConfig::default_skirmish(9001, "resync_authority");
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(2),
            name: String::from("P2"),
            control: PlayerControl::Human,
            color_index: 2,
        },
    ];
    let mut host_world = SimWorld::new(cfg.clone()).unwrap();
    let mut recorder = ReplayRecorder::with_defaults(
        cfg,
        host_world.map().content_hash(),
        host_world.registry().content_hash,
    );
    let players = [PlayerId(0), PlayerId(1), PlayerId(2)];
    let mut host_session = LockstepSession::new(PlayerId(0), players);
    host_session.bootstrap_initial_turns();

    // Run ticks 0..20 with P1 surrendering at tick 10.
    for tick_idx in 0_u64..20 {
        let cur = Tick(tick_idx);
        let h_turns = host_session.produce_local_turns(cur, None);
        assert_eq!(h_turns.len(), 1);
        let target_tick = h_turns[0].tick;
        let p1_cmds = if target_tick == Tick(10) {
            vec![StampedCommand {
                tick: target_tick,
                player: PlayerId(1),
                sequence: 1,
                command: PlayerCommand::Surrender,
            }]
        } else {
            Vec::new()
        };
        host_session
            .receive_remote_turn(LockstepTurn {
                tick: target_tick,
                input_delay_ticks: host_session.input_delay_ticks(),
                player: PlayerId(1),
                commands: p1_cmds,
                checksum: None,
            })
            .unwrap();
        host_session
            .receive_remote_turn(LockstepTurn {
                tick: target_tick,
                input_delay_ticks: host_session.input_delay_ticks(),
                player: PlayerId(2),
                commands: Vec::new(),
                checksum: None,
            })
            .unwrap();
        let out = host_session
            .try_step_world(&mut host_world)
            .unwrap()
            .expect("tick ready");
        let rcmds: Vec<ReplayCommand> = out
            .commands
            .iter()
            .cloned()
            .map(ReplayCommand::Stamped)
            .collect();
        recorder.record_tick(cur, &rcmds, out.checkpoint_checksum);
    }

    assert!(host_session.authority().conceded(PlayerId(1)));
    let save = MatchSave::capture("tick_20_after_surrender", &recorder, &host_world);
    let authority = CommandAuthority::from_recording(&save.replay);
    assert!(authority.conceded(PlayerId(1)));
    assert!(!authority.conceded(PlayerId(0)));
    assert!(!authority.conceded(PlayerId(2)));

    // Plain reset_to_resync_with_epoch clears stale local concessions (rollback safety).
    let mut rollback_session = LockstepSession::new(PlayerId(2), players);
    rollback_session.set_authority(authority.clone());
    assert!(rollback_session.authority().conceded(PlayerId(1)));
    rollback_session.reset_to_resync_with_epoch(Tick(5), players, 6, 1);
    assert!(!rollback_session.authority().conceded(PlayerId(1)));

    // Reconnecting P2 restores world + CommandAuthority via reset_to_resync_with_authority.
    let mut guest_world = save.restore_world(None, None).unwrap();
    let mut guest_session = LockstepSession::new(PlayerId(2), players);
    guest_session.reset_to_resync_with_authority(
        host_world.tick(),
        players,
        6,
        1,
        CommandAuthority::from_recording(&save.replay),
    );
    host_session.resume_after_roster_change_with_authority(
        host_world.tick(),
        &players,
        6,
        1,
        CommandAuthority::from_recording(&save.replay),
    );

    // After resync, P1 submits a post-surrender command; BOTH host and reconnected guest MUST reject it!
    for offset in 0_u64..10 {
        let cur = host_world.tick();
        let h_turns = host_session.produce_local_turns(cur, None);
        let g_turns = guest_session.produce_local_turns(cur, None);
        let target_tick = h_turns[0].tick;
        let rogue_p1_turn = LockstepTurn {
            tick: target_tick,
            input_delay_ticks: 6,
            player: PlayerId(1),
            commands: if offset == 0 {
                vec![StampedCommand {
                    tick: target_tick,
                    player: PlayerId(1),
                    sequence: 99,
                    command: PlayerCommand::SetShareOptOut { opt_out: true },
                }]
            } else {
                Vec::new()
            },
            checksum: None,
        };
        host_session
            .receive_remote_turn_for_epoch(1, g_turns[0].clone())
            .unwrap();
        host_session
            .receive_remote_turn_for_epoch(1, rogue_p1_turn.clone())
            .unwrap();
        guest_session
            .receive_remote_turn_for_epoch(1, h_turns[0].clone())
            .unwrap();
        guest_session
            .receive_remote_turn_for_epoch(1, rogue_p1_turn)
            .unwrap();

        let h_out = host_session
            .try_step_world(&mut host_world)
            .unwrap()
            .unwrap();
        let g_out = guest_session
            .try_step_world(&mut guest_world)
            .unwrap()
            .unwrap();
        assert!(
            h_out.commands.is_empty() && g_out.commands.is_empty(),
            "conceded P1 commands must be rejected identically on both host and resynced guest"
        );
        assert_eq!(host_world.checksums(), guest_world.checksums());
    }
}

#[test]
fn replay_validation_rejects_team255_excess_players_duplicates_and_bad_tick_hz() {
    let base_cfg = MatchConfig::default_skirmish(77, "bounds_check");
    let world = SimWorld::new(base_cfg.clone()).unwrap();
    let rec = ReplayRecorder::with_defaults(
        base_cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let base_replay = rec.finish(world.checksums());

    // 1. TeamId(255) (neutral / 255-grid FogOfWar amplification) rejected.
    let mut team255 = base_replay.clone();
    team255.header.config.players[0].team = TeamId(255);
    assert!(matches!(team255.to_bytes(), Err(NetError::InvalidFrame(_))));

    // 2. TeamId(MAX_TEAMS) rejected.
    let mut team_over = base_replay.clone();
    team_over.header.config.players[0].team = TeamId(MAX_TEAMS);
    assert!(matches!(
        team_over.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Duplicate PlayerId rejected.
    let mut dup_player = base_replay.clone();
    dup_player.header.config.players[1].id = dup_player.header.config.players[0].id;
    assert!(matches!(
        dup_player.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));

    // 4. Excess players (> MAX_REPLAY_PLAYERS) rejected.
    let mut too_many_players = base_replay.clone();
    too_many_players.header.config.players = (0..=MAX_REPLAY_PLAYERS)
        .map(|i| PlayerSlot {
            id: PlayerId(u8::try_from(i).unwrap()),
            team: TeamId(0),
            name: format!("P{i}"),
            control: PlayerControl::Human,
            color_index: u8::try_from(i).unwrap(),
        })
        .collect();
    assert!(matches!(
        too_many_players.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));

    // 5. Non-60 Hz tick_hz rejected.
    let mut bad_hz = base_replay;
    bad_hz.header.config.tick_hz = SIM_TICK_HZ + 1;
    assert!(matches!(bad_hz.to_bytes(), Err(NetError::InvalidFrame(_))));
}

#[test]
fn save_validation_checksum_tick_short_circuit_and_world_rules_roundtrip() {
    // 1. compare_checksums catches differing .tick even if all 6 digest arrays match.
    let cs_a = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let mut cs_b = cs_a;
    cs_b.tick = Tick(61);
    assert!(compare_checksums(Tick(60), PlayerId(0), cs_a, PlayerId(1), cs_b).is_some());

    // 2. MatchSave::capture preserves non-default world rules (max_tech_level, reveal_on_fire,
    //    passive_requires_sight) across to_bytes -> from_bytes -> restore_world(None, None).
    let cfg = MatchConfig::default();
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    world.set_max_tech_level(1);
    world.set_reveal_on_fire(true);
    world.set_passive_requires_sight(true);
    let rec = ReplayRecorder::with_defaults(
        cfg.clone(),
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let save = MatchSave::capture("rules_roundtrip", &rec, &world);
    let captured_rules = save
        .replay
        .header
        .config
        .mode_rules
        .expect("mode_rules synced from world");
    assert_eq!(captured_rules.tech_level_cap, 1);
    assert!(captured_rules.reveal_on_fire);
    assert!(captured_rules.passive_requires_sight);
    assert_eq!(save.replay.header.world_rules, None);
    let bytes = save.to_bytes().unwrap();
    let decoded = MatchSave::from_bytes(&bytes).unwrap();
    let restored = decoded.restore_world(None, None).unwrap();
    assert_eq!(restored.max_tech_level(), 1);
    assert!(restored.reveal_on_fire());
    assert!(restored.passive_requires_sight());
    assert_eq!(restored.checksums(), world.checksums());

    // 3. Mismatched expected_checksum.tick is rejected by validate_save_structure.
    let mut bogus_tick_save = save.clone();
    bogus_tick_save.expected_checksum.tick = Tick(999);
    assert!(matches!(
        bogus_tick_save.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        bogus_tick_save.restore_world(None, None),
        Err(NetError::InvalidFrame(_))
    ));

    // 4. Trailing-byte .rws payload short-circuits cleanly with InvalidFrame.
    let mut trailing_bytes = bytes;
    trailing_bytes.push(0xAA);
    let t0 = Instant::now();
    let trailing_err = MatchSave::from_bytes(&trailing_bytes);
    assert!(matches!(trailing_err, Err(NetError::InvalidFrame(_))));
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "trailing-byte save decode should short-circuit quickly (took {:?})",
        t0.elapsed()
    );

    // 5. Corrupt/garbage payload after RWS1 magic fails fast on prefix check.
    let mut corrupt = rw_net::SAVE_MAGIC.to_vec();
    corrupt.resize(corrupt.len() + 64 * 1024, 0xFF);
    let t1 = Instant::now();
    assert!(MatchSave::from_bytes(&corrupt).is_err());
    assert!(t1.elapsed() < Duration::from_millis(100));

    // 6. World-owned pending commands round-trip cleanly via with_world_pending_commands.
    let mut world_q = SimWorld::new(cfg.clone()).unwrap();
    let rec_q = ReplayRecorder::with_defaults(
        cfg,
        world_q.map().content_hash(),
        world_q.registry().content_hash,
    );
    let queued_cmd = StampedCommand {
        tick: Tick(12),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Surrender,
    };
    world_q.queue_command(queued_cmd.clone()).unwrap();
    let save_q = MatchSave::capture("world_pending", &rec_q, &world_q)
        .with_world_pending_commands(vec![queued_cmd]);
    let raw_q = save_q.to_bytes().unwrap();
    let restored_q = MatchSave::from_bytes(&raw_q)
        .unwrap()
        .restore_world(None, None)
        .unwrap();
    assert_eq!(restored_q.checksums(), world_q.checksums());
}

#[test]
fn recorder_surfaces_transition_cap_overflow_and_allows_same_key_overwrite() {
    let cfg = MatchConfig::default();
    let world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );

    // Fill team income transitions up to MAX_INCOME_TRANSITIONS.
    for i in 0..MAX_INCOME_TRANSITIONS {
        rec.try_record_income_multiplier_transition(Tick(i as u64), TeamId(0), 100)
            .expect("within cap");
    }
    assert!(!rec.can_record_income_multiplier_transition());
    // Overwriting an existing (tick, team) entry at capacity MUST succeed.
    rec.try_record_income_multiplier_transition(
        Tick((MAX_INCOME_TRANSITIONS - 1) as u64),
        TeamId(0),
        200,
    )
    .expect("same-key overwrite at cap must succeed");
    // Distinct 4,097th entry MUST return InvalidFrame and increment dropped_transition_count.
    assert!(matches!(
        rec.try_record_income_multiplier_transition(
            Tick(MAX_INCOME_TRANSITIONS as u64),
            TeamId(0),
            150
        ),
        Err(NetError::InvalidFrame(_))
    ));
    assert_eq!(rec.dropped_transition_count(), 1);

    // Fill player income transitions up to MAX_INCOME_TRANSITIONS.
    for i in 0..MAX_INCOME_TRANSITIONS {
        rec.try_record_player_income_multiplier_transition(Tick(i as u64), PlayerId(0), 100)
            .expect("within cap");
    }
    assert!(!rec.can_record_player_income_multiplier_transition());
    rec.try_record_player_income_multiplier_transition(
        Tick((MAX_INCOME_TRANSITIONS - 1) as u64),
        PlayerId(0),
        175,
    )
    .expect("same-key player overwrite at cap must succeed");
    assert!(matches!(
        rec.try_record_player_income_multiplier_transition(
            Tick(MAX_INCOME_TRANSITIONS as u64),
            PlayerId(0),
            150
        ),
        Err(NetError::InvalidFrame(_))
    ));
    assert_eq!(rec.dropped_transition_count(), 2);

    // Registry transition cap (32).
    let base_reg = default_cyberpunk_registry();
    let mut prev_reg = base_reg;
    for i in 0..MAX_REGISTRY_TRANSITIONS {
        let mut next_reg = prev_reg.clone();
        next_reg.content_hash[0] = next_reg.content_hash[0].wrapping_add(1);
        assert!(
            rec.try_record_registry_transition(Tick(i as u64), &prev_reg, &next_reg)
                .unwrap()
        );
        prev_reg = next_reg;
    }
    let mut overflow_reg = prev_reg.clone();
    overflow_reg.content_hash[0] = overflow_reg.content_hash[0].wrapping_add(1);
    assert!(matches!(
        rec.try_record_registry_transition(
            Tick(MAX_REGISTRY_TRANSITIONS as u64),
            &prev_reg,
            &overflow_reg
        ),
        Err(NetError::InvalidFrame(_))
    ));
    assert_eq!(rec.dropped_transition_count(), 3);
}

#[tokio::test]
async fn nostr_rejects_plaintext_ws_public_ips_and_ipv6_translation_ssrf_targets() {
    // Plaintext ws:// MUST be rejected for public IP literals & DNS hosts in both modes.
    for url in [
        "ws://93.184.216.34:80",
        "ws://[2001:4860:4860::8888]:80",
        "ws://relay.damus.io:80",
        "ws://localhost:8080",
    ] {
        assert!(
            resolve_and_validate_relay_addrs(url, false).await.is_err(),
            "{url} must be rejected when allow_loopback_ws=false"
        );
        assert!(
            resolve_and_validate_relay_addrs(url, true).await.is_err(),
            "{url} must be rejected when allow_loopback_ws=true"
        );
    }
    assert!(
        resolve_and_validate_relay_addrs("ws://127.0.0.1:8080", false)
            .await
            .is_err()
    );
    assert!(
        resolve_and_validate_relay_addrs("ws://127.0.0.1:8080", true)
            .await
            .is_ok()
    );
    assert!(
        resolve_and_validate_relay_addrs("ws://[::1]:8080", true)
            .await
            .is_ok()
    );

    // IPv6 NAT64, 6to4, Teredo, and discard-only prefixes MUST be blocked.
    for forbidden in [
        "64:ff9b::169.254.169.254",
        "64:ff9b::127.0.0.1",
        "64:ff9b:1::10.0.0.1",
        "2002:7f00:0001::1",
        "2002:a9fe:a9fe::1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",
        "100::1",
    ] {
        let ip: IpAddr = IpAddr::V6(forbidden.parse::<Ipv6Addr>().unwrap());
        assert!(
            is_forbidden_relay_ip(ip),
            "IPv6 SSRF translation/special address {forbidden} must be forbidden"
        );
    }
    assert!(!is_forbidden_relay_ip(IpAddr::V6(
        "2606:4700:4700::1111".parse::<Ipv6Addr>().unwrap()
    )));
    assert!(!is_allowed_ticket_relay_url(
        "wss://[64:ff9b::169.254.169.254]/"
    ));
    assert!(!is_allowed_ticket_relay_url("wss://[2002:7f00:1::1]/"));
    assert!(!is_allowed_ticket_relay_url("wss://[2001::1]/"));
}

#[tokio::test]
async fn nostr_fetch_distinguishes_stalled_relays_from_clean_empty_and_rejects_uppercase_hex() {
    // hex_decode_32 / hex_decode_64 check exact length up front, and NostrEvent::verify
    // rejects non-canonical uppercase hex in id, pubkey, or sig.
    assert!(hex_decode_32("aa").is_err());
    assert!(hex_decode_64("bb").is_err());

    let kp = NostrKeypair::from_secret_bytes([0x61; 32]).unwrap();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let ann = sample_announcement_with_mode(kp.peer_id(), "CASE-HEX", now_s, P2pMode::NostrP2p);
    let valid_ev = sign_lobby_announcement(&kp, &ann, now_s).unwrap();
    assert!(valid_ev.verify().is_ok());

    let mut upper_id = valid_ev.clone();
    upper_id.id = upper_id.id.to_ascii_uppercase();
    assert!(upper_id.verify().is_err());

    let mut upper_sig = valid_ev.clone();
    upper_sig.sig = upper_sig.sig.to_ascii_uppercase();
    assert!(upper_sig.verify().is_err());

    let mut upper_pk = valid_ev.clone();
    upper_pk.pubkey = upper_pk.pubkey.to_ascii_uppercase();
    assert!(upper_pk.verify().is_err());

    // Live mock relays for reachability classification and canonical hex verification:
    // 1. Clean empty relay sends EOSE -> classified as reachable.
    let l_empty = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let u_empty = format!("ws://{}", l_empty.local_addr().unwrap());
    let t_empty = tokio::spawn(async move {
        if let Ok((s, _)) = l_empty.accept().await
            && let Ok(mut ws) = accept_async(s).await
            && let Some(Ok(Message::Text(txt))) = ws.next().await
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt)
        {
            let sub = val[1].as_str().unwrap_or("s");
            let eose = serde_json::json!(["EOSE", sub]).to_string();
            let _ = ws.send(Message::Text(eose.into())).await;
        }
    });

    // 2. Stalled relay accepts REQ and never responds -> MUST be classified as failed.
    let l_stall = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let u_stall = format!("ws://{}", l_stall.local_addr().unwrap());
    let t_stall = tokio::spawn(async move {
        if let Ok((s, _)) = l_stall.accept().await
            && let Ok(mut ws) = accept_async(s).await
            && ws.next().await.is_some()
        {
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });

    // 3. Premature-close relay closes before EOSE -> MUST be classified as failed.
    let l_close = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let u_close = format!("ws://{}", l_close.local_addr().unwrap());
    let t_close = tokio::spawn(async move {
        if let Ok((s, _)) = l_close.accept().await
            && let Ok(mut ws) = accept_async(s).await
            && ws.next().await.is_some()
        {
            let _ = ws.close(None).await;
        }
    });

    // 4. Relay returning both canonical event and uppercase-id duplicate -> only 1 canonical event!
    let l_upper = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let u_upper = format!("ws://{}", l_upper.local_addr().unwrap());
    let ev_canon = valid_ev.clone();
    let ev_upper = upper_id;
    let t_upper = tokio::spawn(async move {
        if let Ok((s, _)) = l_upper.accept().await
            && let Ok(mut ws) = accept_async(s).await
            && let Some(Ok(Message::Text(txt))) = ws.next().await
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt)
        {
            let sub = val[1].as_str().unwrap_or("s");
            let m1 = serde_json::json!(["EVENT", sub, ev_upper]).to_string();
            let m2 = serde_json::json!(["EVENT", sub, ev_canon]).to_string();
            let eose = serde_json::json!(["EOSE", sub]).to_string();
            let _ = ws.send(Message::Text(m1.into())).await;
            let _ = ws.send(Message::Text(m2.into())).await;
            let _ = ws.send(Message::Text(eose.into())).await;
        }
    });

    let pool = NostrRelayPool::new(vec![
        u_empty.clone(),
        u_stall.clone(),
        u_close.clone(),
        u_upper.clone(),
    ]);
    let report = pool
        .fetch_events(
            &NostrFilter {
                kinds: vec![NOSTR_KIND_LOBBY_ANNOUNCEMENT],
                ..NostrFilter::default()
            },
            Duration::from_millis(300),
        )
        .await;

    assert!(report.reachable_relays.contains(&u_empty));
    assert!(report.reachable_relays.contains(&u_upper));
    assert!(!report.reachable_relays.contains(&u_stall));
    assert!(!report.reachable_relays.contains(&u_close));
    assert!(report.failed_relays.iter().any(|(u, _)| u == &u_stall));
    assert!(report.failed_relays.iter().any(|(u, _)| u == &u_close));
    assert_eq!(report.events, vec![valid_ev]);

    t_empty.abort();
    t_stall.abort();
    t_close.abort();
    t_upper.abort();
}

#[tokio::test]
async fn lan_broadcaster_guards_zero_interval_and_honors_preset_shutdown() {
    let ann = sample_announcement(PeerId([0x77; 32]), "LAN-ZERO", 1);
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let listener = LanDiscoveryListener::bind(loopback).await.unwrap();
    let target = listener.local_addr().unwrap();

    // 1. Pre-set shutdown signal (`true`) MUST return immediately without emitting any beacon!
    let broadcaster_stopped = LanBroadcaster::bind_to_target(loopback, target)
        .await
        .unwrap();
    let (_tx_pre, rx_pre) = tokio::sync::watch::channel(true);
    let t0 = Instant::now();
    broadcaster_stopped
        .run_loop(ann.clone(), Duration::ZERO, rx_pre)
        .await
        .expect("pre-set shutdown must exit cleanly");
    assert!(t0.elapsed() < Duration::from_millis(100));
    assert!(matches!(
        listener.recv_announcement(Duration::from_millis(80)).await,
        Err(NetError::Timeout(_))
    ));

    // 2. Duration::ZERO interval MUST NOT panic (clamped safely) and shuts down promptly.
    let broadcaster_zero = LanBroadcaster::bind_to_target(loopback, target)
        .await
        .unwrap();
    let (tx_zero, rx_zero) = tokio::sync::watch::channel(false);
    let task = tokio::spawn(broadcaster_zero.run_loop(ann, Duration::ZERO, rx_zero));
    let (received, _) = listener
        .recv_announcement(Duration::from_secs(2))
        .await
        .expect("zero-interval broadcaster must still emit beacon without panicking");
    assert_eq!(received.room_code, "LAN-ZERO");
    let _ = tx_zero.send(true);
    tokio::time::timeout(Duration::from_secs(1), task)
        .await
        .expect("broadcaster must exit promptly on shutdown")
        .unwrap()
        .unwrap();
}

#[test]
fn replay_file_from_bytes_rejects_oversized_and_trailing_bytes() {
    let cfg = MatchConfig::default();
    let world = SimWorld::new(cfg.clone()).unwrap();
    let rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let replay = rec.finish(world.checksums());
    let mut bytes = replay.to_bytes().unwrap();
    bytes.push(0x42);
    assert!(matches!(
        ReplayFile::from_bytes(&bytes),
        Err(NetError::InvalidFrame(_))
    ));
}

#[test]
fn wave_c2_mode_rules_capture_syncs_runtime_setters_and_roundtrips_without_desync() {
    use rw_net::replay::verify_replay_with_assets_and_hooks;

    let cfg = MatchConfig::default_skirmish(9202, "mode_rules_sync");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    // Create recorder BEFORE calling runtime rule setters (the exact drift scenario in T2-M2 / H-23).
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    world.set_max_tech_level(2);
    world.set_reveal_on_fire(true);
    world.set_passive_requires_sight(true);
    rec.record_checkpoint(world.checksums());

    for _ in 0..30 {
        let tick = world.tick();
        world.step_tick();
        rec.record_tick(tick, &[], None);
    }
    rec.record_checkpoint(world.checksums());

    let save = MatchSave::capture("mode_rules_sync", &rec, &world);
    let captured_rules = save
        .replay
        .header
        .config
        .mode_rules
        .expect("MatchSave::capture must sync resolved ModeRules into replay header");
    assert_eq!(captured_rules.tech_level_cap, 2);
    assert!(captured_rules.reveal_on_fire);
    assert!(captured_rules.passive_requires_sight);

    // Header carries resolved mode_rules and emits `world_rules: None` when equal.
    assert_eq!(save.replay.header.world_rules, None);
    let bytes = save.to_bytes().unwrap();

    let decoded = MatchSave::from_bytes(&bytes).unwrap();
    let restored = decoded.restore_world(None, None).unwrap();
    assert_eq!(restored.max_tech_level(), 2);
    assert!(restored.reveal_on_fire());
    assert!(restored.passive_requires_sight());
    assert_eq!(restored.checksums(), world.checksums());

    let verified = verify_replay_with_assets_and_hooks(&decoded.replay, None, None, None).unwrap();
    assert!(verified.passed);
    assert_eq!(verified.final_checksum, world.checksums());
}

#[test]
fn wave_c2_match_save_auto_captures_world_pending_commands_roundtrip() {
    let cfg = MatchConfig::default_skirmish(9203, "auto_pending_cmds");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());

    for _ in 0..10 {
        let tick = world.tick();
        world.step_tick();
        rec.record_tick(tick, &[], None);
    }

    let queued = StampedCommand {
        tick: Tick(world.tick().0 + 5),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::SetShareOptOut { opt_out: true },
    };
    world.queue_command(queued.clone()).unwrap();
    assert!(!world.pending_commands().is_empty());

    // Capture without calling `.with_world_pending_commands(...)` manually.
    let save = MatchSave::capture("auto_pending", &rec, &world);
    assert_eq!(save.world_pending_commands, vec![queued]);

    let bytes = save.to_bytes().unwrap();
    let decoded = MatchSave::from_bytes(&bytes).unwrap();
    let mut restored = decoded.restore_world(None, None).unwrap();
    assert_eq!(restored.checksums(), world.checksums());
    assert_eq!(restored.pending_commands().len(), 1);

    // Stepping past the queued tick executes the pending command identically in both worlds.
    for _ in 0..8 {
        world.step_tick();
        restored.step_tick();
    }
    assert_eq!(restored.checksums(), world.checksums());
    assert!(restored.pending_commands().is_empty());
}

#[test]
fn wave_c2_lockstep_unaligned_remote_checksum_flood_cannot_evict_honest_checkpoint() {
    let mut session = LockstepSession::with_config(
        PlayerId(0),
        vec![PlayerId(0), PlayerId(1), PlayerId(2)],
        2,
        10,
    );
    let honest_cs = SimChecksums::compute(
        Tick(10),
        [0xAA; 32],
        [0xBB; 32],
        [0xCC; 32],
        [0xDD; 32],
        [0xEE; 32],
    );
    let bad_cs = SimChecksums::compute(
        Tick(10),
        [0x11; 32],
        [0xBB; 32],
        [0xCC; 32],
        [0xDD; 32],
        [0xEE; 32],
    );

    // Peer P2 delivers an aligned Tick(10) checksum that diverges from P0's honest state.
    let p2_turn = LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 2,
        player: PlayerId(2),
        commands: Vec::new(),
        checksum: Some(bad_cs),
    };
    session.receive_remote_turn(p2_turn).unwrap();

    // Malicious P1 floods 20 unaligned ticks (Tick(11)..=Tick(30)) trying to evict Tick(10)
    // from the bounded 16-tick checksum history before P0 reaches Tick(10).
    for t in 11_u64..=30 {
        let bogus = SimChecksums::compute(
            Tick(t),
            [0x99; 32],
            [0x99; 32],
            [0x99; 32],
            [0x99; 32],
            [0x99; 32],
        );
        let flood_turn = LockstepTurn {
            tick: Tick(t),
            input_delay_ticks: 2,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: Some(bogus),
        };
        session.receive_remote_turn(flood_turn).unwrap();
    }

    // Local P0 verifies at Tick(10): Tick(10) must STILL be retained and catch P2's mismatch.
    let report = session
        .record_and_verify_checksum(PlayerId(0), honest_cs)
        .expect_err("Tick(10) checkpoint must not be evicted by unaligned remote checksum flood");
    assert_eq!(report.tick, Tick(10));
    assert!(
        report.peer_a == PlayerId(2) || report.peer_b == PlayerId(2),
        "mismatch must implicate diverged peer P2"
    );
}

#[tokio::test]
async fn wave_c2_connect_room_rejects_password_without_signing_keypair() {
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_keys = NostrKeypair::from_secret_bytes([0x41; 32]).unwrap();
    let host = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(host_keys).unwrap(),
    )
    .unwrap();
    let ticket = host.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "PW-CHECK",
        [0x12; 32],
        [0x34; 32],
    );

    // Ephemeral identity has signing_keypair() == None.
    let guest_id = PeerIdentity::generate(PeerId([0x55; 32])).unwrap();
    assert!(guest_id.signing_keypair().is_none());
    let guest = QuicP2pEndpoint::bind(loopback, guest_id).unwrap();

    let res = guest
        .connect_room(
            &ticket,
            [0x12; 32],
            [0x34; 32],
            Vec::new(),
            String::from("UnsignedGuest"),
            RoomPassword(String::from("top-secret")),
            Duration::from_secs(2),
        )
        .await;
    assert!(
        matches!(res, Err(NetError::Crypto(_))),
        "connect_room with password and no signing keypair must return NetError::Crypto, got {res:?}"
    );
}

#[test]
fn wave_c2_saved_view_rejects_non_finite_zoom_center_and_oversized_collections() {
    use rw_net::replay::{
        MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER, MAX_SAVED_VIEW_GROUP_UNITS, PendingAreaOrder,
        SavedView,
    };
    use rw_types::UnitId;

    let cfg = MatchConfig::default_skirmish(9206, "saved_view_bounds");
    let world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    let base_save = MatchSave::capture("view_test", &rec, &world);

    let with_view = |mut save: MatchSave, view: SavedView| -> MatchSave {
        save.view = Some(view);
        save
    };

    let valid_view = SavedView {
        player: PlayerId(0),
        team: TeamId(0),
        center: [120.0, 240.0],
        zoom: 1.5,
        groups: std::array::from_fn(|_| Vec::new()),
        area_orders: BTreeMap::new(),
        outcome_dismissed: false,
    };
    let ok_bytes = with_view(base_save.clone(), valid_view.clone())
        .to_bytes()
        .unwrap();
    assert_eq!(
        MatchSave::from_bytes(&ok_bytes).unwrap().view,
        Some(valid_view.clone())
    );

    for bad_zoom in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.5] {
        let mut bad = valid_view.clone();
        bad.zoom = bad_zoom;
        assert!(matches!(
            with_view(base_save.clone(), bad).to_bytes(),
            Err(NetError::InvalidFrame(_))
        ));
    }

    for bad_center in [[f32::NAN, 0.0], [0.0, f32::INFINITY]] {
        let mut bad = valid_view.clone();
        bad.center = bad_center;
        assert!(matches!(
            with_view(base_save.clone(), bad).to_bytes(),
            Err(NetError::InvalidFrame(_))
        ));
    }

    // Oversized control groups.
    let mut too_many_groups = valid_view.clone();
    too_many_groups.groups[0] = (0..=MAX_SAVED_VIEW_GROUP_UNITS)
        .map(|i| UnitId {
            index: u32::try_from(i).unwrap(),
            generation: 1,
        })
        .collect();
    assert!(matches!(
        with_view(base_save.clone(), too_many_groups).to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));

    // Oversized area orders.
    let mut too_many_orders = valid_view;
    let dummy_order = PendingAreaOrder::Repair(UnitId {
        index: 1,
        generation: 1,
    });
    too_many_orders.area_orders.insert(
        UnitId {
            index: 0,
            generation: 1,
        },
        vec![dummy_order; MAX_SAVED_VIEW_AREA_ORDERS_PER_BUILDER + 1],
    );
    assert!(matches!(
        with_view(base_save, too_many_orders).to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
}

#[tokio::test]
async fn wave_c2_dual_stack_socket_detection_reflects_only_v6_flag() {
    use socket2::{Domain, Protocol, Socket, Type};

    let make_v6 = |only_v6: bool| -> std::net::UdpSocket {
        let sock = Socket::new(Domain::IPV6, Type::DGRAM, Some(Protocol::UDP)).unwrap();
        sock.set_only_v6(only_v6).unwrap();
        let addr: SocketAddr = SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0);
        sock.bind(&addr.into()).unwrap();
        sock.into()
    };

    let dual_sock = make_v6(false);
    let dual_ep = QuicP2pEndpoint::from_udp_socket(
        dual_sock,
        PeerIdentity::generate(PeerId([0x61; 32])).unwrap(),
    )
    .unwrap();
    assert!(dual_ep.is_dual_stack());

    let v6_only_sock = make_v6(true);
    let v6_only_ep = QuicP2pEndpoint::from_udp_socket(
        v6_only_sock,
        PeerIdentity::generate(PeerId([0x62; 32])).unwrap(),
    )
    .unwrap();
    assert!(!v6_only_ep.is_dual_stack());

    let v4_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(PeerId([0x63; 32])).unwrap(),
    )
    .unwrap();
    assert!(!v4_ep.is_dual_stack());
}

#[test]
fn h3_world_queued_command_spanning_intermediate_checkpoint_restores_and_verifies() {
    for with_cp60 in [false, true] {
        let mut cfg = MatchConfig::default_skirmish(89743, "held");
        cfg.mode_rules = Some(rw_types::ModeRules {
            tech_level_cap: 2,
            ..Default::default()
        });
        let mut w = SimWorld::new(cfg.clone()).unwrap();
        let mut rec =
            ReplayRecorder::with_defaults(cfg, w.map().content_hash(), w.registry().content_hash);
        rec.record_checkpoint(w.checksums());

        for i in 0..79 {
            if i == 32 {
                w.queue_command(StampedCommand {
                    tick: Tick(110),
                    player: PlayerId(0),
                    sequence: 7,
                    command: PlayerCommand::SetShareOptOut { opt_out: true },
                })
                .unwrap();
            }
            w.step_tick();
            rec.record_tick(Tick(i), &[], (with_cp60 && i == 59).then(|| w.checksums()));
        }

        // 1. Save BEFORE execution (at tick 79, command scheduled for tick 110).
        let save = MatchSave::capture("across", &rec, &w);
        let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
        let replay_report = rw_net::replay::verify_replay(&decoded.replay).unwrap();
        assert!(
            replay_report.passed,
            "standalone verify_replay failed (with_cp60={with_cp60}): {replay_report:?}"
        );
        assert_eq!(
            replay_report.checkpoints_verified,
            if with_cp60 { 3 } else { 2 },
            "all intermediate and terminal checkpoints must verify"
        );

        let mut restored = decoded.restore_world(None, None).unwrap();
        assert_eq!(restored.max_tech_level(), 2);
        assert_eq!(w.checksums(), restored.checksums());
        assert_eq!(w.pending_commands().len(), 1);
        assert_eq!(restored.pending_commands().len(), 1);

        // 2. Continue both worlds past execution (tick 110) through tick 127.
        let mut rec_after = decoded.resume_recorder(&restored).unwrap();
        for i in 79..127 {
            w.step_tick();
            restored.step_tick();
            rec_after.record_tick(Tick(i), &[], (i == 119).then(|| restored.checksums()));
            assert_eq!(
                w.checksums(),
                restored.checksums(),
                "post-restore divergence at tick {i} (with_cp60={with_cp60})"
            );
        }
        assert!(w.pending_commands().is_empty());
        assert!(restored.pending_commands().is_empty());

        // 3. Save AFTER execution (tick 127) and verify both standalone replay & restore!
        let save_after = MatchSave::capture("after_exec", &rec_after, &restored);
        let decoded_after = MatchSave::from_bytes(&save_after.to_bytes().unwrap()).unwrap();
        let after_report = rw_net::replay::verify_replay(&decoded_after.replay).unwrap();
        assert!(
            after_report.passed,
            "post-execution verify_replay failed (with_cp60={with_cp60}): {after_report:?}"
        );
        let restored_after = decoded_after.restore_world(None, None).unwrap();
        assert_eq!(restored_after.checksums(), w.checksums());
    }
}

#[test]
fn net001_resumed_recorder_finish_and_snapshot_replay_preserve_queued_commands() {
    let mut cfg = MatchConfig::default_skirmish(90101, "net001_resumed_queued");
    cfg.mode_rules = Some(rw_types::ModeRules {
        tech_level_cap: 2,
        ..Default::default()
    });
    let mut w = SimWorld::new(cfg.clone()).unwrap();
    let mut rec =
        ReplayRecorder::with_defaults(cfg, w.map().content_hash(), w.registry().content_hash);
    rec.record_checkpoint(w.checksums());

    for i in 0..79 {
        if i == 32 {
            w.queue_command(StampedCommand {
                tick: Tick(110),
                player: PlayerId(0),
                sequence: 7,
                command: PlayerCommand::SetShareOptOut { opt_out: true },
            })
            .unwrap();
        }
        w.step_tick();
        rec.record_tick(Tick(i), &[], (i == 59).then(|| w.checksums()));
    }

    let save = MatchSave::capture("before_exec", &rec, &w);
    let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
    let mut restored = decoded.restore_world(None, None).unwrap();
    let mut rec_after = decoded.resume_recorder(&restored).unwrap();

    for i in 79..127 {
        w.step_tick();
        restored.step_tick();
        rec_after.record_tick(Tick(i), &[], (i == 119).then(|| restored.checksums()));
    }

    // Both `snapshot_replay` and `finish` must preserve pre-resume queued commands without
    // requiring a `SimWorld` reference.
    let snap_replay = rec_after.snapshot_replay(restored.checksums());
    let snap_report = rw_net::replay::verify_replay(&snap_replay).unwrap();
    assert!(
        snap_report.passed,
        "resumed snapshot_replay failed verification: {snap_report:?}"
    );
    assert_eq!(snap_report.final_checksum, w.checksums());

    let finished_replay = rec_after.finish(restored.checksums());
    let finish_report = rw_net::replay::verify_replay(&finished_replay).unwrap();
    assert!(
        finish_report.passed,
        "resumed finish failed verification: {finish_report:?}"
    );
    assert_eq!(finish_report.final_checksum, w.checksums());
}

#[test]
fn net001_post_init_world_mode_rules_synced_in_snapshot_world_and_finish_world() {
    let cfg = MatchConfig::default_skirmish(90102, "net001_mode_rules_sync");
    assert!(cfg.mode_rules.is_none());
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );

    // Mutate runtime rules AFTER ReplayRecorder::with_defaults.
    world.set_max_tech_level(2);
    world.set_reveal_on_fire(true);
    world.set_passive_requires_sight(true);
    rec.record_checkpoint(world.checksums());

    for i in 0..10 {
        world.step_tick();
        rec.record_tick(Tick(i), &[], None);
    }

    let snap = rec.snapshot_world(&world);
    assert_eq!(snap.header.config.mode_rules, world.config().mode_rules);
    let snap_report = rw_net::replay::verify_replay(&snap).unwrap();
    assert!(
        snap_report.passed,
        "snapshot_world failed to sync post-init mode_rules: {snap_report:?}"
    );

    let finished = rec.finish_world(&world);
    assert_eq!(finished.header.config.mode_rules, world.config().mode_rules);
    let finish_report = rw_net::replay::verify_replay(&finished).unwrap();
    assert!(
        finish_report.passed,
        "finish_world failed to sync post-init mode_rules: {finish_report:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all four lockstep turn validation limits plus exact boundary acceptance"
)]
fn net003_lockstep_buffer_and_session_reject_oversized_and_tick_mismatched_turns() {
    use rw_types::{OrderId, RoutePolicy, UnitId, Vec2Fx};

    let mut buf = LockstepBuffer::new([PlayerId(0), PlayerId(1)], 6);
    let mut session = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);

    // 1. Exceeding MAX_TURN_COMMANDS must be rejected.
    let too_many_cmds = LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: (0..=MAX_TURN_COMMANDS)
            .map(|seq| StampedCommand {
                tick: Tick(10),
                player: PlayerId(1),
                sequence: u32::try_from(seq).unwrap(),
                command: PlayerCommand::Stop { units: Vec::new() },
            })
            .collect(),
        checksum: None,
    };
    assert!(!buf.try_insert_turn(too_many_cmds.clone()));
    assert!(
        !session
            .receive_remote_turn_for_epoch(0, too_many_cmds.clone())
            .unwrap()
    );
    assert!(matches!(
        session.receive_remote_turn_for_epoch_strict(0, too_many_cmds),
        Err(NetError::InvalidFrame(_))
    ));

    // 2. Forged cmd.tick != turn.tick must be rejected.
    let wrong_tick = LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(999_999),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Stop { units: Vec::new() },
        }],
        checksum: None,
    };
    assert!(!buf.try_insert_turn(wrong_tick.clone()));
    assert!(matches!(
        session.receive_remote_turn_for_epoch_strict(0, wrong_tick),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Oversized unit vector in a single command must be rejected.
    let too_many_units = LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(10),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![
                    UnitId {
                        index: 0,
                        generation: 1
                    };
                    MAX_COMMAND_UNITS + 1
                ],
                destination: Vec2Fx::from_ints(10, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }],
        checksum: None,
    };
    assert!(!buf.try_insert_turn(too_many_units.clone()));
    assert!(matches!(
        session.receive_remote_turn_for_epoch_strict(0, too_many_units),
        Err(NetError::InvalidFrame(_))
    ));

    // 4. Oversized waypoints vector in RefineRoute must be rejected.
    let too_many_waypoints = LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(10),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::RefineRoute {
                order_id: OrderId(1),
                units: vec![UnitId {
                    index: 0,
                    generation: 1,
                }],
                waypoints: vec![Vec2Fx::from_ints(1, 1); MAX_COMMAND_WAYPOINTS + 1],
                policy: RoutePolicy::Direct,
            },
        }],
        checksum: None,
    };
    assert!(!buf.try_insert_turn(too_many_waypoints.clone()));
    assert!(matches!(
        session.receive_remote_turn_for_epoch_strict(0, too_many_waypoints),
        Err(NetError::InvalidFrame(_))
    ));

    // 5. Exact boundary values with matching cmd.tick == turn.tick are accepted.
    let valid_boundary = LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(10),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::RefineRoute {
                order_id: OrderId(1),
                units: vec![
                    UnitId {
                        index: 0,
                        generation: 1
                    };
                    MAX_COMMAND_UNITS
                ],
                waypoints: vec![Vec2Fx::from_ints(1, 1); MAX_COMMAND_WAYPOINTS],
                policy: RoutePolicy::Direct,
            },
        }],
        checksum: None,
    };
    assert!(buf.try_insert_turn(valid_boundary.clone()));
    assert!(
        session
            .receive_remote_turn_for_epoch_strict(0, valid_boundary)
            .unwrap()
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises live QUIC turn stream bounds across host and guest directions"
)]
async fn net003_quic_recv_turn_enforces_command_bounds_tick_match_and_guest_player_slot() {
    use rw_types::UnitId;

    let map_hash = [0x31; 32];
    let mod_hash = [0x32; 32];
    let host_key = NostrKeypair::generate_ephemeral().unwrap();
    let guest_key = NostrKeypair::generate_ephemeral().unwrap();
    let host_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate_authenticated(host_key).unwrap(),
    )
    .unwrap();
    let guest_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate_authenticated(guest_key).unwrap(),
    )
    .unwrap();
    let ticket =
        host_ep.create_ticket(&P2pTransportConfig::default(), "NET003", map_hash, mod_hash);

    let (host_res, guest_res) = tokio::join!(
        host_ep.accept_peer(map_hash, mod_hash, &[], PlayerId(1), Duration::from_secs(5)),
        guest_ep.connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "Guest",
            Duration::from_secs(5),
        )
    );
    let host_conn = host_res.unwrap();
    let guest_conn = guest_res.unwrap();

    // 1. Guest sends turn with MAX_TURN_COMMANDS + 1 commands -> host rejects.
    let flood_turn = LockstepTurn {
        tick: Tick(12),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: (0..=MAX_TURN_COMMANDS)
            .map(|seq| StampedCommand {
                tick: Tick(12),
                player: PlayerId(1),
                sequence: u32::try_from(seq).unwrap(),
                command: PlayerCommand::Stop { units: Vec::new() },
            })
            .collect(),
        checksum: None,
    };
    guest_conn
        .send_turn_with_epoch(0, &flood_turn)
        .await
        .unwrap();
    assert!(matches!(
        host_conn.recv_turn_with_epoch().await,
        Err(NetError::InvalidFrame(_))
    ));

    // 2. Guest sends turn with oversized unit payload vector -> host rejects.
    let unit_flood = LockstepTurn {
        tick: Tick(13),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(13),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Stop {
                units: vec![
                    UnitId {
                        index: 1,
                        generation: 1
                    };
                    MAX_COMMAND_UNITS + 1
                ],
            },
        }],
        checksum: None,
    };
    guest_conn
        .send_turn_with_epoch(0, &unit_flood)
        .await
        .unwrap();
    assert!(matches!(
        host_conn.recv_turn_with_epoch().await,
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Guest sends turn with cmd.tick != turn.tick -> host rejects.
    let mismatched_tick = LockstepTurn {
        tick: Tick(14),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(99),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Stop { units: Vec::new() },
        }],
        checksum: None,
    };
    guest_conn
        .send_turn_with_epoch(0, &mismatched_tick)
        .await
        .unwrap();
    assert!(matches!(
        host_conn.recv_turn_with_epoch().await,
        Err(NetError::InvalidFrame(_))
    ));

    // 4. Host sends relayed turn with out-of-range turn.player >= MAX_MULTIPLAYER_PLAYERS -> guest rejects.
    let oob_player_turn = LockstepTurn {
        tick: Tick(15),
        input_delay_ticks: 6,
        player: PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()),
        commands: Vec::new(),
        checksum: None,
    };
    host_conn
        .send_relayed_turn_with_epoch(0, &oob_player_turn)
        .await
        .unwrap();
    assert!(matches!(
        guest_conn.recv_turn_with_epoch().await,
        Err(NetError::InvalidFrame(_))
    ));

    // 5. Valid turn succeeds cleanly on both ends.
    let valid_turn = LockstepTurn {
        tick: Tick(16),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(16),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Stop {
                units: vec![UnitId {
                    index: 1,
                    generation: 1,
                }],
            },
        }],
        checksum: None,
    };
    guest_conn
        .send_turn_with_epoch(0, &valid_turn)
        .await
        .unwrap();
    let (epoch, received) = host_conn.recv_turn_with_epoch().await.unwrap();
    assert_eq!(epoch, 0);
    assert_eq!(received, valid_turn);

    guest_conn.close("done");
    host_conn.close("done");
    guest_ep.close();
    host_ep.close();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 7 team-scoped ReplayCommand discriminants plus live E2E replay"
)]
fn net004_from_sim_command_preserves_team_for_all_7_team_scoped_variants_and_replays_cleanly() {
    use rw_sim::{SimCommand, unit_ids};
    use rw_types::{UnitId, Vec2Fx};

    let u1 = UnitId {
        index: 10,
        generation: 1,
    };
    let u2 = UnitId {
        index: 11,
        generation: 1,
    };
    let u3 = UnitId {
        index: 12,
        generation: 1,
    };
    let team_cmds = [
        SimCommand::CancelUpgrade {
            team: TeamId(1),
            structure: u1,
        },
        SimCommand::CancelConstruction {
            team: TeamId(1),
            structure: u1,
        },
        SimCommand::RepairQueued {
            team: TeamId(1),
            builders: vec![u2],
            target: u1,
            queued: true,
        },
        SimCommand::ReclaimQueued {
            team: TeamId(1),
            builders: vec![u2],
            point: Vec2Fx::from_ints(12, 14),
            queued: false,
        },
        SimCommand::GuardQueued {
            team: TeamId(1),
            units: vec![u2],
            target: u1,
            queued: true,
        },
        SimCommand::LoadTransportQueued {
            team: TeamId(1),
            transport: u3,
            passengers: vec![u2],
            queued: false,
        },
        SimCommand::UnloadTransportQueued {
            team: TeamId(1),
            transport: u3,
            destination: Vec2Fx::from_ints(18, 20),
            queued: true,
        },
    ];
    for (idx, cmd) in team_cmds.iter().enumerate() {
        let rc = ReplayCommand::from_sim_command(Tick(5), PlayerId(0), 1, cmd);
        let bytes = postcard::to_stdvec(&rc).unwrap();
        // Verify backward-compatible appended discriminants 31..=37.
        assert_eq!(bytes[0], u8::try_from(31 + idx).unwrap());
        let decoded: ReplayCommand = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, rc);
        assert_eq!(decoded.to_sim_command(), *cmd);
    }

    // Live simulation + replay verification: Team 1 builder repairs Team 1 CC while
    // `from_sim_command` is called with `PlayerId(0)` (Team 0).
    let cfg = MatchConfig::default_skirmish(90404, "net004_team_repair");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());

    let spawn_t0_cc = SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: Some(PlayerId(0)),
        unit_type: unit_ids::COMMAND_CENTER,
        pos: Vec2Fx::from_ints(50, 50),
        count: 1,
    };
    let spawn_cc = SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: Some(PlayerId(1)),
        unit_type: unit_ids::COMMAND_CENTER,
        pos: Vec2Fx::from_ints(20, 20),
        count: 1,
    };
    let spawn_builder = SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: Some(PlayerId(1)),
        unit_type: unit_ids::BUILDER,
        pos: Vec2Fx::from_ints(18, 20),
        count: 1,
    };
    let _ = world.step(&[spawn_t0_cc.clone(), spawn_cc.clone(), spawn_builder.clone()]);
    rec.record_tick(
        Tick(0),
        &[
            ReplayCommand::from_sim_command(Tick(0), PlayerId(0), 0, &spawn_t0_cc),
            ReplayCommand::from_sim_command(Tick(0), PlayerId(0), 1, &spawn_cc),
            ReplayCommand::from_sim_command(Tick(0), PlayerId(0), 2, &spawn_builder),
        ],
        None,
    );

    let t1_cc = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1) && u.unit_type == unit_ids::COMMAND_CENTER)
        .unwrap()
        .id;
    let t1_builder = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1) && u.unit_type == unit_ids::BUILDER)
        .unwrap()
        .id;

    let dmg = SimCommand::SandboxSetHealth {
        unit: t1_cc,
        hp: 200,
        shield: None,
    };
    let repair = SimCommand::RepairQueued {
        team: TeamId(1),
        builders: vec![t1_builder],
        target: t1_cc,
        queued: false,
    };
    let _ = world.step(&[dmg.clone(), repair.clone()]);
    rec.record_tick(
        Tick(1),
        &[
            ReplayCommand::from_sim_command(Tick(1), PlayerId(0), 0, &dmg),
            ReplayCommand::from_sim_command(Tick(1), PlayerId(0), 1, &repair),
        ],
        None,
    );

    for t in 2..92 {
        world.step_tick();
        rec.record_tick(Tick(t), &[], (t == 91).then(|| world.checksums()));
    }
    let repaired_hp = world.units().get(t1_cc).unwrap().hp;
    assert!(
        repaired_hp > 200,
        "Team 1 builder must actively repair Team 1 CC (hp={repaired_hp})"
    );

    let replay = rec.snapshot_world(&world);
    let report = rw_net::replay::verify_replay(&replay).unwrap();
    assert!(
        report.passed,
        "Team 1 RepairQueued replay must verify bit-identically: {report:?}"
    );

    let save = MatchSave::capture("net004_save", &rec, &world);
    let restored = MatchSave::from_bytes(&save.to_bytes().unwrap())
        .unwrap()
        .restore_world(None, None)
        .unwrap();
    assert_eq!(restored.checksums(), world.checksums());
    assert_eq!(restored.units().get(t1_cc).unwrap().hp, repaired_hp);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "tests oversized and exact-cap HandshakeReject replies over live QUIC"
)]
async fn net005_connect_room_enforces_max_handshake_reject_bytes() {
    let map_hash = [0x51; 32];
    let mod_hash = [0x52; 32];
    let host_key = NostrKeypair::generate_ephemeral().unwrap();
    let guest_key = NostrKeypair::generate_ephemeral().unwrap();
    let host_identity = PeerIdentity::generate_authenticated(host_key).unwrap();
    let server_cfg = host_identity.build_server_config().unwrap();
    let raw_server = quinn::Endpoint::server(
        server_cfg,
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
    )
    .unwrap();
    let server_addr = raw_server.local_addr().unwrap();

    let ticket = RoomTicket {
        version: ROOM_TICKET_VERSION,
        room_code: String::from("NET005"),
        host_peer: host_identity.peer_id(),
        mode: P2pMode::DirectTicket,
        direct_addrs: vec![server_addr.to_string()],
        nostr_relays: Vec::new(),
        cert_fingerprint: host_identity.cert_fingerprint(),
        map_hash,
        mod_registry_hash: mod_hash,
    };
    let guest_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate_authenticated(guest_key).unwrap(),
    )
    .unwrap();

    // Case 1: Malicious host sends HandshakeReject exceeding MAX_HANDSHAKE_REJECT_BYTES ->
    // connect_room MUST reject with InvalidFrame (not HandshakeRejected).
    let oversized_server = tokio::spawn({
        let raw_server = raw_server.clone();
        async move {
            let conn = raw_server.accept().await.unwrap().await.unwrap();
            let (mut send, mut recv) = conn.accept_bi().await.unwrap();
            let mut hdr = [0_u8; 4];
            recv.read_exact(&mut hdr).await.unwrap();
            let len = u32::from_be_bytes(hdr) as usize;
            let mut hello_buf = vec![0_u8; len];
            recv.read_exact(&mut hello_buf).await.unwrap();

            let reject = NetMessage::HandshakeReject {
                reason: "A".repeat(MAX_HANDSHAKE_REJECT_BYTES + 1),
            };
            let payload = postcard::to_stdvec(&reject).unwrap();
            let len_bytes = u32::try_from(payload.len()).unwrap().to_be_bytes();
            send.write_all(&len_bytes).await.unwrap();
            send.write_all(&payload).await.unwrap();
            let _ = send.finish();
            let _ = conn.closed().await;
        }
    });

    let err = guest_ep
        .connect_room(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "Guest",
            RoomPassword::default(),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, NetError::InvalidFrame(_)),
        "expected InvalidFrame for oversized HandshakeReject, got {err:?}"
    );
    oversized_server.await.unwrap();

    // Case 2: Exact MAX_HANDSHAKE_REJECT_BYTES HandshakeReject surfaces as HandshakeRejected.
    let exact_reason = "B".repeat(MAX_HANDSHAKE_REJECT_BYTES);
    let exact_server = tokio::spawn({
        let raw_server = raw_server.clone();
        let exact_reason = exact_reason.clone();
        async move {
            let conn = raw_server.accept().await.unwrap().await.unwrap();
            let (mut send, mut recv) = conn.accept_bi().await.unwrap();
            let mut hdr = [0_u8; 4];
            recv.read_exact(&mut hdr).await.unwrap();
            let len = u32::from_be_bytes(hdr) as usize;
            let mut hello_buf = vec![0_u8; len];
            recv.read_exact(&mut hello_buf).await.unwrap();

            let reject = NetMessage::HandshakeReject {
                reason: exact_reason,
            };
            let payload = postcard::to_stdvec(&reject).unwrap();
            let len_bytes = u32::try_from(payload.len()).unwrap().to_be_bytes();
            send.write_all(&len_bytes).await.unwrap();
            send.write_all(&payload).await.unwrap();
            let _ = send.finish();
            let _ = conn.closed().await;
        }
    });

    let err = guest_ep
        .connect_room(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "Guest",
            RoomPassword::default(),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, NetError::HandshakeRejected { ref reason } if reason == &exact_reason),
        "expected HandshakeRejected at exact cap, got {err:?}"
    );
    exact_server.await.unwrap();

    guest_ep.close();
    raw_server.close(0_u32.into(), b"done");
}

#[tokio::test]
async fn net006_quic_framed_stream_rejects_trailing_garbage() {
    let map_hash = [0x61; 32];
    let mod_hash = [0x62; 32];
    let host_key = NostrKeypair::generate_ephemeral().unwrap();
    let guest_key = NostrKeypair::generate_ephemeral().unwrap();
    let host_identity = PeerIdentity::generate_authenticated(host_key).unwrap();
    let server_cfg = host_identity.build_server_config().unwrap();
    let raw_server = quinn::Endpoint::server(
        server_cfg,
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
    )
    .unwrap();
    let server_addr = raw_server.local_addr().unwrap();

    let ticket = RoomTicket {
        version: ROOM_TICKET_VERSION,
        room_code: String::from("NET006"),
        host_peer: host_identity.peer_id(),
        mode: P2pMode::DirectTicket,
        direct_addrs: vec![server_addr.to_string()],
        nostr_relays: Vec::new(),
        cert_fingerprint: host_identity.cert_fingerprint(),
        map_hash,
        mod_registry_hash: mod_hash,
    };
    let guest_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate_authenticated(guest_key).unwrap(),
    )
    .unwrap();

    let server_task = tokio::spawn({
        let raw_server = raw_server.clone();
        async move {
            let conn = raw_server.accept().await.unwrap().await.unwrap();
            let (mut send, mut recv) = conn.accept_bi().await.unwrap();
            let mut hdr = [0_u8; 4];
            recv.read_exact(&mut hdr).await.unwrap();
            let len = u32::from_be_bytes(hdr) as usize;
            let mut hello_buf = vec![0_u8; len];
            recv.read_exact(&mut hello_buf).await.unwrap();

            let mut payload = postcard::to_stdvec(&NetMessage::HandshakeReject {
                reason: String::from("ok"),
            })
            .unwrap();
            payload.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
            let len_bytes = u32::try_from(payload.len()).unwrap().to_be_bytes();
            send.write_all(&len_bytes).await.unwrap();
            send.write_all(&payload).await.unwrap();
            let _ = send.finish();
            let _ = conn.closed().await;
        }
    });

    let err = guest_ep
        .connect_room(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "Guest",
            RoomPassword::default(),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, NetError::InvalidFrame(_)),
        "expected InvalidFrame for QUIC frame with trailing garbage, got {err:?}"
    );
    server_task.await.unwrap();
    guest_ep.close();
    raw_server.close(0_u32.into(), b"done");
}

#[test]
fn net007_command_authority_handles_enqueue_pending_surrender_and_timeline_step() {
    use rw_sim::{SimCommand, unit_ids};
    use rw_types::{PingKind, Vec2Fx};

    let cfg = MatchConfig::default_skirmish(90707, "net007_queued_surrender");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());

    // Spawn live units for both players so Surrender takes effect cleanly.
    let s0 = SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: Some(PlayerId(0)),
        unit_type: unit_ids::COMMAND_CENTER,
        pos: Vec2Fx::from_ints(10, 10),
        count: 1,
    };
    let s1 = SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: Some(PlayerId(1)),
        unit_type: unit_ids::COMMAND_CENTER,
        pos: Vec2Fx::from_ints(50, 50),
        count: 1,
    };
    let _ = world.step(&[s0.clone(), s1.clone()]);
    rec.record_tick(
        Tick(0),
        &[
            ReplayCommand::from_sim_command(Tick(0), PlayerId(0), 0, &s0),
            ReplayCommand::from_sim_command(Tick(0), PlayerId(1), 1, &s1),
        ],
        None,
    );

    // Queue P1's surrender at tick 1 to execute at tick 5.
    world
        .queue_command(StampedCommand {
            tick: Tick(5),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Surrender,
        })
        .unwrap();

    for t in 1..10 {
        world.step_tick();
        rec.record_tick(Tick(t), &[], (t == 9).then(|| world.checksums()));
    }
    assert!(world.has_surrendered(PlayerId(1)));

    let save = MatchSave::capture("net007_executed", &rec, &world);
    let authority = CommandAuthority::from_recording(&save.replay);
    assert!(
        authority.conceded(PlayerId(1)),
        "CommandAuthority::from_recording must mark executed EnqueuePending(Surrender)"
    );
    assert!(!authority.conceded(PlayerId(0)));

    // Unexecuted future EnqueuePending(Surrender) (tick >= total_ticks) must NOT mark conceded.
    let mut unexecuted_replay = save.replay.clone();
    unexecuted_replay.header.total_ticks = 4;
    assert!(
        !CommandAuthority::from_recording(&unexecuted_replay).conceded(PlayerId(1)),
        "unexecuted future EnqueuePending(Surrender) must not mark player conceded"
    );

    // ReplayTimeline::step must synchronize CommandAuthority when EnqueuePending(Surrender)
    // executes at tick 5 and reject subsequent post-surrender TeamPing commands from P1.
    let mut ping_replay = save.replay.clone();
    ping_replay.checkpoints.clear();
    ping_replay.frames.push(rw_net::replay::ReplayTickFrame {
        tick: Tick(6),
        commands: vec![ReplayCommand::Stamped(StampedCommand {
            tick: Tick(6),
            player: PlayerId(1),
            sequence: 2,
            command: PlayerCommand::TeamPing {
                point: Vec2Fx::from_ints(25, 25),
                kind: PingKind::Alert,
            },
        })],
    });
    let player = ReplayPlayer::new(ping_replay).unwrap();
    let (mut replay_world, mut timeline) = player.into_timeline().unwrap();
    for t in 0..10 {
        let events = timeline.step(&mut replay_world, None).unwrap().unwrap();
        if t < 5 {
            assert!(!timeline.authority().conceded(PlayerId(1)));
        } else {
            assert!(
                timeline.authority().conceded(PlayerId(1)),
                "authority must reflect EnqueuePending(Surrender) starting at execution tick 5 (tick {t})"
            );
        }
        if t == 6 {
            assert!(
                events.pings.is_empty(),
                "post-surrender TeamPing from P1 must be rejected by ReplayTimeline::step"
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests bounds across StartMatch, LobbyRulesSync, PeerDisconnected*, PeerRosterUpdate, and StateResync*"
)]
fn net008_validate_control_bounds_covers_host_emitted_messages() {
    let oob_player = PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap());
    let valid_peer = PeerId([0x88; 32]);

    // StartMatch: oversized map_id and oversized rules.
    assert!(
        NetMessage::StartMatch {
            seed: 1,
            map_id: "m".repeat(MAX_MOD_DIGEST_FIELD_BYTES + 1),
            rules: MatchRulesSync::default(),
        }
        .validate_control_bounds()
        .is_err()
    );
    let bad_rules = MatchRulesSync {
        game_mode_id: "g".repeat(MAX_MOD_DIGEST_FIELD_BYTES + 1),
        ..MatchRulesSync::default()
    };
    assert!(
        NetMessage::StartMatch {
            seed: 1,
            map_id: String::from("ok_map"),
            rules: bad_rules.clone(),
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::LobbyRulesSync(bad_rules)
            .validate_control_bounds()
            .is_err()
    );

    let mut bad_slot_rules = MatchRulesSync::default();
    bad_slot_rules.player_starting_units.insert(
        u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap(),
        rw_types::StartingUnitsPreset::SmallArmy,
    );
    assert!(
        NetMessage::LobbyRulesSync(bad_slot_rules)
            .validate_control_bounds()
            .is_err()
    );

    // PeerDisconnected and PeerDisconnectedAtTick: OOB player and oversized reason.
    assert!(
        NetMessage::PeerDisconnected {
            player: oob_player,
            peer: valid_peer,
            reason: String::from("left"),
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::PeerDisconnected {
            player: PlayerId(1),
            peer: valid_peer,
            reason: "r".repeat(MAX_KICK_REASON_BYTES + 1),
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::PeerDisconnectedAtTick {
            player: oob_player,
            peer: valid_peer,
            effective_tick: Tick(50),
            reason: String::from("left"),
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::PeerDisconnectedAtTick {
            player: PlayerId(1),
            peer: valid_peer,
            effective_tick: Tick(50),
            reason: "r".repeat(MAX_KICK_REASON_BYTES + 1),
        }
        .validate_control_bounds()
        .is_err()
    );

    // PeerRosterUpdate: OOB team slot.
    assert!(
        NetMessage::PeerRosterUpdate {
            peers: vec![LobbyPeerEntry {
                player: PlayerId(0),
                peer_id: valid_peer,
                player_name: String::from("Host"),
                team: u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap(),
                mod_verified: true,
                ready: true,
                connected: true,
                ai_difficulty: None,
            }],
        }
        .validate_control_bounds()
        .is_err()
    );

    // StateResyncEpoch* variants: too many players or OOB player slot.
    let too_many_players: Vec<PlayerId> = (0..=MAX_MULTIPLAYER_PLAYERS)
        .map(|i| PlayerId(u8::try_from(i).unwrap()))
        .collect();
    assert!(
        NetMessage::StateResyncEpoch {
            resync_epoch: 1,
            target_tick: Tick(10),
            save_bytes: Vec::new(),
            players: too_many_players.clone(),
            input_delay_ticks: 6,
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::StateResyncEpoch {
            resync_epoch: 1,
            target_tick: Tick(10),
            save_bytes: Vec::new(),
            players: vec![oob_player],
            input_delay_ticks: 6,
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::StateResyncEpochChunk {
            resync_epoch: 1,
            target_tick: Tick(10),
            players: too_many_players,
            input_delay_ticks: 6,
            chunk_index: 0,
            total_chunks: 1,
            total_bytes: 0,
            blake3_digest: [0; 32],
            data: Vec::new(),
        }
        .validate_control_bounds()
        .is_err()
    );
    assert!(
        NetMessage::StateResyncEpochChunk {
            resync_epoch: 1,
            target_tick: Tick(10),
            players: vec![oob_player],
            input_delay_ticks: 6,
            chunk_index: 0,
            total_chunks: 1,
            total_bytes: 0,
            blake3_digest: [0; 32],
            data: Vec::new(),
        }
        .validate_control_bounds()
        .is_err()
    );

    // Valid host-emitted control messages pass cleanly.
    assert!(
        NetMessage::StartMatch {
            seed: 42,
            map_id: String::from("industrial_flat"),
            rules: MatchRulesSync::default(),
        }
        .validate_control_bounds()
        .is_ok()
    );
    assert!(
        NetMessage::PeerDisconnectedAtTick {
            player: PlayerId(1),
            peer: valid_peer,
            effective_tick: Tick(100),
            reason: String::from("disconnected"),
        }
        .validate_control_bounds()
        .is_ok()
    );
    assert!(
        NetMessage::StateResyncEpoch {
            resync_epoch: 1,
            target_tick: Tick(100),
            save_bytes: Vec::new(),
            players: vec![PlayerId(0), PlayerId(1)],
            input_delay_ticks: 6,
        }
        .validate_control_bounds()
        .is_ok()
    );
}

#[test]
fn net009_validate_replay_structure_enforces_max_tree_edits() {
    use rw_sim::map::MapTreePlacement;
    use rw_sim::world::TreeEdit;
    use rw_types::Vec2Fx;

    let cfg = MatchConfig::default_skirmish(90909, "net009_tree_cap");
    let world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    let mut replay = rec.finish(world.checksums());

    let sample_edit = (
        Tick(0),
        TreeEdit::Spawn(MapTreePlacement {
            pos: Vec2Fx::from_ints(5, 5),
            tree_type: 0,
            sub_type: None,
        }),
    );

    // Exact MAX_TREE_EDITS passes serialization & decoding.
    replay.tree_edits = vec![sample_edit; MAX_TREE_EDITS];
    let ok_bytes = replay.to_bytes().unwrap();
    let decoded = ReplayFile::from_bytes(&ok_bytes).unwrap();
    assert_eq!(decoded.tree_edits.len(), MAX_TREE_EDITS);

    // MAX_TREE_EDITS + 1 must be rejected on both encode and raw decode (even with valid footer).
    replay.tree_edits.push(sample_edit);
    assert!(matches!(replay.to_bytes(), Err(NetError::InvalidFrame(_))));

    let mut raw = rw_net::REPLAY_MAGIC.to_vec();
    raw.extend(postcard::to_stdvec(&replay).unwrap());
    let digest = blake3::hash(&raw);
    raw.extend_from_slice(digest.as_bytes());
    assert!(matches!(
        ReplayFile::from_bytes(&raw),
        Err(NetError::InvalidFrame(_))
    ));
}

#[test]
fn net010_is_forbidden_relay_ip_blocks_siit_ipv4_translated_and_ietf_192_0_0_24() {
    // RFC 2765 / RFC 6890 SIIT IPv4-translated prefix ::ffff:0:0:0/96.
    assert!(is_forbidden_relay_ip(IpAddr::V6(
        "::ffff:0:127.0.0.1".parse().unwrap()
    )));
    assert!(is_forbidden_relay_ip(IpAddr::V6(
        "::ffff:0:169.254.169.254".parse().unwrap()
    )));
    assert!(is_forbidden_relay_ip(IpAddr::V6(
        "::ffff:0:93.184.216.34".parse().unwrap()
    )));
    assert!(!is_allowed_ticket_relay_url(
        "wss://[::ffff:0:169.254.169.254]/"
    ));

    // RFC 6890 IETF protocol assignments 192.0.0.0/24.
    assert!(is_forbidden_relay_ip(IpAddr::V4(Ipv4Addr::new(
        192, 0, 0, 0
    ))));
    assert!(is_forbidden_relay_ip(IpAddr::V4(Ipv4Addr::new(
        192, 0, 0, 1
    ))));
    assert!(is_forbidden_relay_ip(IpAddr::V4(Ipv4Addr::new(
        192, 0, 0, 255
    ))));
    assert!(!is_allowed_ticket_relay_url("wss://192.0.0.1/"));

    // Public IPv4 outside 192.0.0.0/24 remains allowed.
    assert!(!is_forbidden_relay_ip(IpAddr::V4(Ipv4Addr::new(
        192, 0, 1, 1
    ))));
    assert!(!is_forbidden_relay_ip(IpAddr::V4(Ipv4Addr::new(
        93, 184, 216, 34
    ))));
}

#[test]
fn da003_replay_world_propagates_tech_level_cap_from_game_mode_proto() {
    use rw_modding::GameModeProto;
    use rw_modding::schema::ModeSchedule;

    let cfg = MatchConfig::default_skirmish(90303, "da003_tech_cap");
    assert!(cfg.mode_rules.is_none());
    let world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    let replay = rec.finish(world.checksums());

    for (raw_cap, expected_cap) in [(1_u8, 1_u8), (2, 2), (0, 1), (9, 4)] {
        let mode = GameModeProto {
            schedule: ModeSchedule::default(),
            code_name: String::from("custom:t1_cap"),
            display_name: String::from("T1 Cap"),
            description: String::new(),
            starting_credits: 4_000,
            income_multiplier_pct: 100,
            fog_of_war: true,
            fog_mode: None,
            nukes_enabled: true,
            max_players: 2,
            tech_level_cap: raw_cap,
            win_condition: String::from("standard"),
            extra_rules: BTreeMap::new(),
            is_sandbox: Some(false),
            allow_nukes: Some(true),
            experimental_wars: Some(false),
            allow_no_hq_start: false,
        };
        let player =
            ReplayPlayer::with_assets_and_mode(replay.clone(), None, None, Some(mode)).unwrap();
        assert_eq!(
            player.world().max_tech_level(),
            expected_cap,
            "raw tech_level_cap {raw_cap} must clamp and propagate to replay world"
        );
        assert_eq!(
            player.world().config().mode_rules.unwrap().tech_level_cap,
            expected_cap
        );
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end verification of v1 handshake, required StartMatch.rules, epoch 0/stale fencing, auth reconnect, chunk bounds, and strict Nostr 30720/30721 kinds and d-tags"
)]
async fn current_wire_only() {
    use rw_net::nostr::{
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE, NostrEvent, nat_signal_d_tag, parse_lobby_announcement,
        parse_nat_signal, sign_nat_signal,
    };
    use rw_net::transport::{
        MAX_STATE_RESYNC_BYTES, STATE_RESYNC_CHUNK_BYTES, verify_authenticated_reconnect_request,
        verify_handshake,
    };
    use rw_types::{NatSignalEnvelope, NatSignalKind};

    // 1. Exact handshake protocol version (NET_PROTOCOL_VERSION == 1; reject 0, 2, 3, 4, u16::MAX).
    assert_eq!(NET_PROTOCOL_VERSION, 1);
    let map_hash = [0x31; 32];
    let mod_hash = [0x32; 32];
    let base_hello = HandshakeHello {
        protocol_version: NET_PROTOCOL_VERSION,
        peer_id: PeerId([0x33; 32]),
        player_name: String::from("WirePeer"),
        map_hash,
        mod_bundle_hash: mod_hash,
        mods: Vec::new(),
    };
    assert!(verify_handshake(&base_hello, map_hash, mod_hash, &[]).is_ok());
    for bad_ver in [0_u16, 2, 3, 4, u16::MAX] {
        let mut bad_hello = base_hello.clone();
        bad_hello.protocol_version = bad_ver;
        assert!(
            matches!(
                verify_handshake(&bad_hello, map_hash, mod_hash, &[]),
                Err(NetError::InvalidFrame(_))
            ),
            "handshake protocol version {bad_ver} must be rejected"
        );
    }

    // 2. Mandatory StartMatch.rules & strict MatchRulesSync (no partial JSON or truncated postcard).
    let start_msg = NetMessage::StartMatch {
        seed: 77,
        map_id: String::from("dual_ridge"),
        rules: MatchRulesSync::default(),
    };
    let start_bytes = postcard::to_stdvec(&start_msg).unwrap();
    assert_eq!(
        postcard::from_bytes::<NetMessage>(&start_bytes).unwrap(),
        start_msg
    );
    assert!(
        postcard::from_bytes::<NetMessage>(&start_bytes[..start_bytes.len() - 1]).is_err(),
        "truncated StartMatch.rules must fail decode"
    );
    let rules_msg = NetMessage::LobbyRulesSync(MatchRulesSync::default());
    let rules_bytes = postcard::to_stdvec(&rules_msg).unwrap();
    assert!(
        postcard::from_bytes::<NetMessage>(&rules_bytes[..rules_bytes.len() - 1]).is_err(),
        "truncated LobbyRulesSync must fail decode"
    );
    let partial_rules_json = r#"{
        "game_mode_id": "standard_skirmish",
        "starting_credits": 4000,
        "income_multiplier_pct": 100,
        "unit_cap_per_team": 1000,
        "nukes_enabled": true,
        "shared_control": false,
        "fog_mode": "Los"
    }"#;
    assert!(serde_json::from_str::<MatchRulesSync>(partial_rules_json).is_err());

    // 3. Live QUIC epoch 0 turns, stale epoch rejection after StateResyncEpoch, auth reconnect,
    //    and chunked StateResyncEpochChunk bounds + valid multi-chunk reassembly.
    let host_keys = NostrKeypair::generate_ephemeral().unwrap();
    let guest_keys = NostrKeypair::generate_ephemeral().unwrap();
    let attacker_keys = NostrKeypair::generate_ephemeral().unwrap();

    let host_id = PeerIdentity::generate_authenticated(host_keys.clone()).unwrap();
    let guest_id = PeerIdentity::generate_authenticated(guest_keys.clone()).unwrap();
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_ep = QuicP2pEndpoint::bind(loopback, host_id).unwrap();
    let guest_ep = QuicP2pEndpoint::bind(loopback, guest_id).unwrap();
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "WIRE-V1",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(3);
    let (h_res, g_res) = tokio::join!(
        host_ep.accept_authenticated_peer_with_slot_resolver(
            map_hash,
            mod_hash,
            &[],
            |_| Ok(PlayerId(1)),
            timeout,
        ),
        guest_ep.connect_ticket(&ticket, map_hash, mod_hash, Vec::new(), "GuestV1", timeout),
    );
    let host_conn = h_res.unwrap();
    let guest_conn = g_res.unwrap();

    // Valid epoch 0 direct and relayed turns over QUIC.
    let mut host_ls = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    let mut guest_ls = LockstepSession::new(PlayerId(1), [PlayerId(0), PlayerId(1)]);
    host_ls.bootstrap_initial_turns();
    guest_ls.bootstrap_initial_turns();

    let h_turn = host_ls.produce_local_turn(Tick(0), None);
    let g_turn = guest_ls.produce_local_turn(Tick(0), None);
    let (sh, sg, rh, rg) = tokio::join!(
        host_conn.send_turn_with_epoch(0, &h_turn),
        guest_conn.send_turn_with_epoch(0, &g_turn),
        host_conn.recv_turn_with_epoch(),
        guest_conn.recv_turn_with_epoch(),
    );
    sh.unwrap();
    sg.unwrap();
    let (h_rx_ep, h_rx_turn) = rh.unwrap();
    let (g_rx_ep, g_rx_turn) = rg.unwrap();
    assert_eq!(h_rx_ep, 0);
    assert_eq!(g_rx_ep, 0);
    assert!(
        host_ls
            .receive_remote_turn_for_epoch(h_rx_ep, h_rx_turn)
            .unwrap()
    );
    assert!(
        guest_ls
            .receive_remote_turn_for_epoch(g_rx_ep, g_rx_turn)
            .unwrap()
    );

    // Advance to epoch 2: stale epoch 0 & 1 turns are rejected while epoch 2 is accepted.
    host_ls.reset_to_resync_with_epoch(Tick(10), [PlayerId(0), PlayerId(1)], 6, 2);
    guest_ls.reset_to_resync_with_epoch(Tick(10), [PlayerId(0), PlayerId(1)], 6, 2);
    let stale_g_turn = LockstepTurn {
        tick: Tick(16),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: Vec::new(),
        checksum: None,
    };
    assert!(
        !host_ls
            .receive_remote_turn_for_epoch(0, stale_g_turn.clone())
            .unwrap(),
        "stale epoch 0 turn must be fenced after resync to epoch 2"
    );
    assert!(
        !host_ls
            .receive_remote_turn_for_epoch(1, stale_g_turn.clone())
            .unwrap(),
        "stale epoch 1 turn must be fenced after resync to epoch 2"
    );
    assert!(
        host_ls
            .receive_remote_turn_for_epoch(2, stale_g_turn)
            .unwrap(),
        "current epoch 2 turn must be accepted"
    );

    // AuthenticatedReconnectRequest Schnorr PoP acceptance & tampering rejections.
    let valid_proof = sign_reconnect_proof(
        &guest_keys,
        ticket.cert_fingerprint,
        "WIRE-V1",
        map_hash,
        mod_hash,
        55,
    )
    .unwrap();
    assert!(
        verify_authenticated_reconnect_request(
            guest_keys.peer_id(),
            ticket.cert_fingerprint,
            "WIRE-V1",
            map_hash,
            mod_hash,
            "WIRE-V1",
            map_hash,
            mod_hash,
            &valid_proof,
        )
        .is_ok()
    );
    assert!(
        verify_authenticated_reconnect_request(
            attacker_keys.peer_id(),
            ticket.cert_fingerprint,
            "WIRE-V1",
            map_hash,
            mod_hash,
            "WIRE-V1",
            map_hash,
            mod_hash,
            &valid_proof,
        )
        .is_err()
    );
    let mut bad_sig = valid_proof;
    bad_sig.signature[0] ^= 0xFF;
    assert!(
        verify_authenticated_reconnect_request(
            guest_keys.peer_id(),
            ticket.cert_fingerprint,
            "WIRE-V1",
            map_hash,
            mod_hash,
            "WIRE-V1",
            map_hash,
            mod_hash,
            &bad_sig,
        )
        .is_err()
    );

    // Chunk bounds & multi-chunk StateResyncEpoch reassembly.
    let forged_chunk = NetMessage::StateResyncEpochChunk {
        resync_epoch: 2,
        target_tick: Tick(10),
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 6,
        chunk_index: 0,
        total_chunks: 64,
        total_bytes: MAX_STATE_RESYNC_BYTES as u64,
        blake3_digest: [0xEE; 32],
        data: vec![0x42; 64],
    };
    let (send_forged, recv_forged) = tokio::join!(
        host_conn.send_control(&forged_chunk),
        guest_conn.recv_control()
    );
    send_forged.unwrap();
    assert!(matches!(recv_forged, Err(NetError::InvalidFrame(_))));

    let big_save: Vec<u8> = (0..(STATE_RESYNC_CHUNK_BYTES + 2048))
        .map(|i| u8::try_from(i % 239).unwrap_or(0))
        .collect();
    let big_epoch = NetMessage::StateResyncEpoch {
        resync_epoch: 2,
        target_tick: Tick(10),
        save_bytes: big_save.clone(),
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 6,
    };
    let (send_big, recv_big) = tokio::join!(
        host_conn.send_control(&big_epoch),
        guest_conn.recv_control()
    );
    send_big.unwrap();
    assert_eq!(recv_big.unwrap(), big_epoch);

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();

    // 4. ONLY current Nostr kinds 30720 / 30721 and canonical nat_signal_d_tag accepted/queried.
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let ann =
        sample_announcement_with_mode(host_keys.peer_id(), "WIRE-V1", now_s, P2pMode::NostrP2p);
    let valid_lobby = sign_lobby_announcement(&host_keys, &ann, now_s).unwrap();
    assert_eq!(valid_lobby.kind, NOSTR_KIND_LOBBY_ANNOUNCEMENT);
    assert_eq!(parse_lobby_announcement(&valid_lobby).unwrap(), ann);

    for legacy_kind in [29_720_u16, 29_777, 1] {
        let ev = NostrEvent::sign_new(
            &host_keys,
            now_s,
            legacy_kind,
            valid_lobby.tags.clone(),
            valid_lobby.content.clone(),
        )
        .unwrap();
        assert!(
            matches!(
                parse_lobby_announcement(&ev),
                Err(NetError::InvalidFrame(_))
            ),
            "non-30720 lobby kind {legacy_kind} must be rejected"
        );
    }
    let lobby_no_d = NostrEvent::sign_new(
        &host_keys,
        now_s,
        NOSTR_KIND_LOBBY_ANNOUNCEMENT,
        vec![vec![String::from("t"), String::from("rusty-warfare")]],
        valid_lobby.content.clone(),
    )
    .unwrap();
    assert!(parse_lobby_announcement(&lobby_no_d).is_err());

    let nat = NatSignalEnvelope {
        room_code: String::from("WIRE-V1"),
        from_peer: host_keys.peer_id(),
        to_peer: guest_keys.peer_id(),
        nonce: 99,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("203.0.113.5:40000")],
        cert_fingerprint: ticket.cert_fingerprint,
        timestamp_unix_s: now_s,
    };
    let valid_nat = sign_nat_signal(&host_keys, &nat).unwrap();
    assert_eq!(valid_nat.kind, NOSTR_KIND_NAT_SIGNAL_ENVELOPE);
    assert_eq!(parse_nat_signal(&valid_nat).unwrap(), nat);

    for legacy_kind in [29_721_u16, 29_778, 1] {
        let ev = NostrEvent::sign_new(
            &host_keys,
            now_s,
            legacy_kind,
            valid_nat.tags.clone(),
            valid_nat.content.clone(),
        )
        .unwrap();
        assert!(
            matches!(parse_nat_signal(&ev), Err(NetError::InvalidFrame(_))),
            "non-30721 NAT kind {legacy_kind} must be rejected"
        );
    }
    // Bare room_code d-tag MUST be rejected (only nat_signal_d_tag accepted).
    let bare_room_nat = NostrEvent::sign_new(
        &host_keys,
        now_s,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        vec![
            vec![String::from("t"), String::from("rusty-warfare")],
            vec![String::from("d"), String::from("WIRE-V1")],
            vec![String::from("p"), guest_keys.peer_id().to_hex()],
        ],
        valid_nat.content.clone(),
    )
    .unwrap();
    assert!(
        matches!(
            parse_nat_signal(&bare_room_nat),
            Err(NetError::InvalidFrame(_))
        ),
        "bare room_code d-tag on kind 30721 NAT signal must be rejected"
    );
    let nat_missing_p = NostrEvent::sign_new(
        &host_keys,
        now_s,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        vec![
            vec![String::from("t"), String::from("rusty-warfare")],
            vec![
                String::from("d"),
                nat_signal_d_tag("WIRE-V1", guest_keys.peer_id()),
            ],
        ],
        valid_nat.content.clone(),
    )
    .unwrap();
    assert!(parse_nat_signal(&nat_missing_p).is_err());

    let lobby_filter = NostrFilter::lobbies(None, Some("WIRE-V1"));
    assert_eq!(lobby_filter.kinds, vec![NOSTR_KIND_LOBBY_ANNOUNCEMENT]);
    assert_eq!(lobby_filter.tag_d, vec![String::from("WIRE-V1")]);

    let nat_filter = NostrFilter::nat_signals_for(guest_keys.peer_id(), "WIRE-V1", None);
    assert_eq!(nat_filter.kinds, vec![NOSTR_KIND_NAT_SIGNAL_ENVELOPE]);
    assert_eq!(
        nat_filter.tag_d,
        vec![nat_signal_d_tag("WIRE-V1", guest_keys.peer_id())]
    );
    assert!(nat_filter.matches_event(&valid_nat));
    assert!(!nat_filter.matches_event(&bare_room_nat));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end live loopback QUIC test for typed max_players, player_colors, RequestColorChange, AI difficulty bounds, and forged host message rejection"
)]
async fn wave3b_typed_lobby_config_color_requests_and_bounds_over_live_quic() {
    use rw_net::{MAX_AI_DIFFICULTY_CODE, MAX_PLAYER_COLOR_INDICES};

    let host_keys = NostrKeypair::from_secret_bytes([0x91; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x92; 32]).unwrap();
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));

    let host_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(host_keys.clone()).unwrap(),
    )
    .unwrap();
    let guest_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(guest_keys.clone()).unwrap(),
    )
    .unwrap();

    let map_hash = [0x61; 32];
    let mod_hash = [0x62; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W3B-TYPED",
        map_hash,
        mod_hash,
    );

    let (h_res, g_res) = tokio::join!(
        host_ep.accept_authenticated_peer_with_slot_resolver(
            map_hash,
            mod_hash,
            &[],
            |_| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        guest_ep.connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "GuestW3B",
            Duration::from_secs(3),
        ),
    );
    let host_conn = h_res.unwrap();
    let guest_conn = g_res.unwrap();

    // 1. Host -> Guest typed `MatchRulesSync` with `max_players` and `player_colors`.
    let rules = MatchRulesSync {
        max_players: 6,
        player_colors: [(PlayerId(0), 2), (PlayerId(1), 7)].into(),
        ..MatchRulesSync::default()
    };
    let rules_msg = NetMessage::LobbyRulesSync(rules.clone());
    let (s_rules, r_rules) = tokio::join!(
        host_conn.send_control(&rules_msg),
        guest_conn.recv_control()
    );
    s_rules.unwrap();
    assert_eq!(r_rules.unwrap(), rules_msg);

    // 2. Host -> Guest typed `PeerRosterUpdate` with typed AI slot (`ai_difficulty: Some(4)`).
    let roster_msg = NetMessage::PeerRosterUpdate {
        peers: vec![
            LobbyPeerEntry {
                player: PlayerId(0),
                peer_id: host_keys.peer_id(),
                player_name: String::from("Host"),
                team: 0,
                mod_verified: true,
                ready: true,
                connected: true,
                ai_difficulty: None,
            },
            LobbyPeerEntry {
                player: PlayerId(1),
                peer_id: guest_keys.peer_id(),
                player_name: String::from("GuestW3B"),
                team: 1,
                mod_verified: true,
                ready: true,
                connected: true,
                ai_difficulty: None,
            },
            LobbyPeerEntry {
                player: PlayerId(2),
                peer_id: PeerId::default(),
                player_name: String::from("Computer 3 (Very Hard)"),
                team: 0,
                mod_verified: true,
                ready: true,
                connected: true,
                ai_difficulty: Some(4),
            },
        ],
    };
    let (s_roster, r_roster) = tokio::join!(
        host_conn.send_control(&roster_msg),
        guest_conn.recv_control()
    );
    s_roster.unwrap();
    assert_eq!(r_roster.unwrap(), roster_msg);

    // 3. Guest -> Host typed `RequestColorChange` succeeds within palette bounds.
    let color_req = NetMessage::RequestColorChange { color_index: 5 };
    let (s_col, r_col) = tokio::join!(
        guest_conn.send_control(&color_req),
        host_conn.recv_control()
    );
    s_col.unwrap();
    assert_eq!(r_col.unwrap(), color_req);

    // 4. Bounds violations rejected before send (and by validate_control_bounds).
    assert!(matches!(
        guest_conn
            .send_control(&NetMessage::RequestColorChange {
                color_index: u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap(),
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        host_conn
            .send_control(&NetMessage::LobbyRulesSync(MatchRulesSync {
                max_players: 1,
                ..MatchRulesSync::default()
            }))
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        host_conn
            .send_control(&NetMessage::LobbyRulesSync(MatchRulesSync {
                player_colors: [(PlayerId(0), u8::try_from(MAX_PLAYER_COLOR_INDICES).unwrap())]
                    .into(),
                ..MatchRulesSync::default()
            }))
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        host_conn
            .send_control(&NetMessage::PeerRosterUpdate {
                peers: vec![LobbyPeerEntry {
                    player: PlayerId(2),
                    peer_id: PeerId::default(),
                    player_name: String::from("BadAI"),
                    team: 0,
                    mod_verified: true,
                    ready: true,
                    connected: true,
                    ai_difficulty: Some(MAX_AI_DIFFICULTY_CODE + 1),
                }],
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));

    // 5. Guest-forged `LobbyRulesSync` and `PeerRosterUpdate` MUST be rejected by Host `recv_control`.
    for forged in [rules_msg, roster_msg] {
        let (s_bad, r_bad) =
            tokio::join!(guest_conn.send_control(&forged), host_conn.recv_control());
        s_bad.unwrap();
        assert!(matches!(r_bad, Err(NetError::InvalidFrame(_))));
    }

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();
}
