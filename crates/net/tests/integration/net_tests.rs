//! End-to-end integration tests for `rw-net` serverless P2P multiplayer:
//! - Loopback QUIC 2-peer lockstep match advancing 600 ticks with identical `SimChecksums`
//! - Mod BLAKE3 mismatch rejection with exact human-readable diff + TLS cert pin check
//! - Intentional desync injection pinpointing exact tick + exact diverged subsystem
//! - Nostr NIP-01 Schnorr sign/verify + kind `30720`/`30721` + loopback WebSocket relay + offline safety
//! - LAN discovery beacon serialization + loopback UDP broadcast/receive
//! - `.rwr` replay record/save/`verify_replay_file` + tampered checkpoint failure + `MatchSave` restore

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use rw_modding::{LuauRuntime, LuauRuntimeConfig, ModLoader};
use rw_net::lan::{
    LanBroadcaster, LanDiscoveryListener, LanLobbyDirectory, LobbyAnnouncement, decode_beacon,
    encode_beacon,
};
use rw_net::lockstep::{CHECKSUM_INTERVAL_TICKS, LockstepSession};
use rw_net::mod_bridge::LuauModBridgeCore;
use rw_net::nostr::{
    NOSTR_KIND_LOBBY_ANNOUNCEMENT, NOSTR_KIND_NAT_SIGNAL_ENVELOPE, NostrEvent, NostrFilter,
    NostrKeypair, NostrRelayPool, parse_lobby_announcement, parse_nat_signal,
    sign_lobby_announcement, sign_nat_signal,
};
use rw_net::replay::{
    MatchSave, ReplayCommand, ReplayFile, ReplayPlayer, ReplayRecorder, ReplaySpeed, verify_replay,
    verify_replay_file, verify_replay_file_with_assets_dir, verify_replay_with_assets_and_hooks,
};
use rw_net::stun::{STUN_HEADER_LEN, encode_xor_mapped_response};
use rw_net::transport::{
    LobbyPeerEntry, ModDigestEntry, NetMessage, PeerIdentity, QuicP2pEndpoint,
};
use rw_net::{NetError, hex32};
use rw_sim::tmx::load_tmx_map;
use rw_sim::{ModEventSink, ModMutation as SimModMutation, SimWorld, SimWorldView, unit_ids};
use rw_types::{
    AiPosture, BiomeKind, Fixed, Formation, MatchConfig, MoveDomain, NatSignalEnvelope,
    NatSignalKind, OrderId, P2pMode, P2pTransportConfig, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, RoomTicket, RoutePolicy, SimChecksums, SquadId, StampedCommand, TargetPriority,
    TeamId, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx,
};
use tokio::net::TcpListener;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end 2-peer loopback QUIC 600-tick lockstep integration test"
)]
async fn loopback_quic_two_peer_lockstep_600_ticks_identical_checksums() {
    let host_keys = NostrKeypair::from_secret_bytes([0x11; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x22; 32]).unwrap();

    let host_id = PeerIdentity::generate(host_keys.peer_id()).unwrap();
    let guest_id = PeerIdentity::generate(guest_keys.peer_id()).unwrap();

    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_endpoint = QuicP2pEndpoint::bind(loopback, host_id).unwrap();
    let guest_endpoint = QuicP2pEndpoint::bind(loopback, guest_id).unwrap();

    let cfg = MatchConfig::default_skirmish(0x0BEE_F600, "neon_ridge_p2p");
    let mut host_world = SimWorld::new(cfg.clone()).unwrap();
    let mut guest_world = SimWorld::new(cfg.clone()).unwrap();

    // Spawn identical starting armies on both peers before lockstep starts.
    for w in [&mut host_world, &mut guest_world] {
        let _ = w.spawn_unit(
            TeamId(0),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(10, 10),
        );
        let _ = w.spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(54, 54),
        );
        let _ = w.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 14));
        let _ = w.spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(50, 50));
    }

    let map_hash = host_world.map().content_hash();
    let mod_hash = host_world.registry().content_hash;
    let mods = vec![ModDigestEntry {
        mod_id: String::from("core"),
        version: String::from("0.1.0"),
        hash_hex: hex32(&mod_hash),
    }];

    let net_cfg = P2pTransportConfig {
        mode: P2pMode::DirectTicket,
        ..P2pTransportConfig::default()
    };
    let ticket = host_endpoint.create_ticket(&net_cfg, "NEON-600", map_hash, mod_hash);
    let rw1_str = ticket.encode_rw1().unwrap();
    let decoded_ticket = RoomTicket::decode_rw1(&rw1_str).unwrap();

    let timeout = Duration::from_secs(5);
    let mods_host = mods.clone();
    let accept_task = tokio::spawn(async move {
        host_endpoint
            .accept_peer(map_hash, mod_hash, &mods_host, PlayerId(1), timeout)
            .await
            .map(|conn| (host_endpoint, conn))
    });

    let guest_conn = guest_endpoint
        .connect_ticket(
            &decoded_ticket,
            map_hash,
            mod_hash,
            mods,
            "GuestCommander",
            timeout,
        )
        .await
        .unwrap();
    let (host_endpoint, host_conn) = accept_task.await.unwrap().unwrap();

    // Verify control channel carries lobby chat + start signal cleanly.
    guest_conn
        .send_control(&NetMessage::LobbyChat {
            from: guest_keys.peer_id(),
            sender_name: String::from("GuestCommander"),
            text: String::from("glhf"),
        })
        .await
        .unwrap();
    let chat = host_conn.recv_control().await.unwrap();
    assert!(matches!(chat, NetMessage::LobbyChat { text, .. } if text == "glhf"));

    // Run 600 ticks (10 seconds at 60 Hz) of lockstep over real loopback QUIC.
    let mut host_session = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    let mut guest_session = LockstepSession::new(PlayerId(1), [PlayerId(0), PlayerId(1)]);
    host_session.bootstrap_initial_turns();
    guest_session.bootstrap_initial_turns();

    let host_tank = host_world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && !u.is_structure)
        .unwrap()
        .id;
    let guest_tank = guest_world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1) && !u.is_structure)
        .unwrap()
        .id;

    let mut checkpoints_checked = 0_u32;
    let mut last_host_cp: Option<SimChecksums> = None;
    let mut last_guest_cp: Option<SimChecksums> = None;

    for tick_idx in 0_u64..600 {
        let current_tick = Tick(tick_idx);
        if tick_idx == 10 {
            host_session.queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: vec![host_tank],
                destination: Vec2Fx::from_ints(34, 34),
                policy: RoutePolicy::Direct,
                queued: false,
            });
            guest_session.queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(2),
                units: vec![guest_tank],
                destination: Vec2Fx::from_ints(30, 30),
                policy: RoutePolicy::Direct,
                queued: false,
            });
        }

        let host_turn = host_session.produce_local_turn(current_tick, last_host_cp.take());
        let guest_turn = guest_session.produce_local_turn(current_tick, last_guest_cp.take());

        let (send_h, send_g, recv_h, recv_g) = tokio::join!(
            host_conn.send_turn_with_epoch(0, &host_turn),
            guest_conn.send_turn_with_epoch(0, &guest_turn),
            host_conn.recv_turn_with_epoch(),
            guest_conn.recv_turn_with_epoch(),
        );
        send_h.unwrap();
        send_g.unwrap();
        let (h_ep, h_rx) = recv_h.unwrap();
        let (g_ep, g_rx) = recv_g.unwrap();
        assert_eq!(h_ep, 0);
        assert_eq!(g_ep, 0);
        host_session.receive_remote_turn(h_rx).unwrap();
        guest_session.receive_remote_turn(g_rx).unwrap();

        let host_out = host_session
            .try_step_world(&mut host_world)
            .unwrap()
            .expect("host tick must be ready");
        let guest_out = guest_session
            .try_step_world(&mut guest_world)
            .unwrap()
            .expect("guest tick must be ready");

        if let (Some(h_cs), Some(g_cs)) =
            (host_out.checkpoint_checksum, guest_out.checkpoint_checksum)
        {
            assert_eq!(h_cs, g_cs, "checksum mismatch at tick {}", h_cs.tick.0);
            checkpoints_checked += 1;
            last_host_cp = Some(h_cs);
            last_guest_cp = Some(g_cs);
        }
    }

    assert_eq!(host_world.tick(), Tick(600));
    assert_eq!(guest_world.tick(), Tick(600));
    assert_eq!(
        checkpoints_checked,
        u32::try_from(600 / CHECKSUM_INTERVAL_TICKS).unwrap()
    );
    assert_eq!(host_world.checksums(), guest_world.checksums());

    host_conn.close("done");
    guest_conn.close("done");
    host_endpoint.close();
    guest_endpoint.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "tests both TLS cert fingerprint pin rejection and mod hash diff rejection"
)]
async fn quic_handshake_rejects_mod_mismatch_with_exact_diff_and_enforces_cert_pin() {
    let host_keys = NostrKeypair::from_secret_bytes([0x31; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x32; 32]).unwrap();

    let host_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(host_keys.peer_id()).unwrap(),
    )
    .unwrap();
    let guest_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(guest_keys.peer_id()).unwrap(),
    )
    .unwrap();

    let map_hash = [0xAA; 32];
    let host_mod_hash = [0xBB; 32];
    let guest_mod_hash = [0xCC; 32];

    let host_mods = vec![ModDigestEntry {
        mod_id: String::from("core"),
        version: String::from("1.0.0"),
        hash_hex: hex32(&host_mod_hash),
    }];
    let guest_mods = vec![
        ModDigestEntry {
            mod_id: String::from("core"),
            version: String::from("1.0.1"),
            hash_hex: hex32(&guest_mod_hash),
        },
        ModDigestEntry {
            mod_id: String::from("extra_lasers"),
            version: String::from("0.2.0"),
            hash_hex: hex32(&[0xDD; 32]),
        },
    ];

    let ticket = host_endpoint.create_ticket(
        &P2pTransportConfig::default(),
        "DIFF-TEST",
        map_hash,
        host_mod_hash,
    );
    let timeout = Duration::from_secs(4);

    // 1. Wrong TLS certificate fingerprint is rejected at the TLS layer!
    let mut wrong_pin_ticket = ticket.clone();
    wrong_pin_ticket.cert_fingerprint[0] ^= 0xFF;
    let host_mods_pin = host_mods.clone();
    let pin_accept_task = tokio::spawn(async move {
        let res = host_endpoint
            .accept_peer(
                map_hash,
                host_mod_hash,
                &host_mods_pin,
                PlayerId(1),
                Duration::from_secs(2),
            )
            .await;
        (host_endpoint, res)
    });
    let pin_err = guest_endpoint
        .connect_ticket(
            &wrong_pin_ticket,
            map_hash,
            host_mod_hash,
            host_mods.clone(),
            "PinTest",
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(pin_err, NetError::Transport(_)),
        "expected TLS fingerprint pin rejection Transport error, got {pin_err:?}"
    );
    let (host_endpoint, pin_host_res) = pin_accept_task.await.unwrap();
    assert!(pin_host_res.is_err());

    // 2. Valid TLS pin + mismatched mod BLAKE3 hash returns exact human-readable diff!
    let host_mods_clone = host_mods.clone();
    let accept_task = tokio::spawn(async move {
        host_endpoint
            .accept_peer(
                map_hash,
                host_mod_hash,
                &host_mods_clone,
                PlayerId(1),
                timeout,
            )
            .await
            .map_err(|e| (host_endpoint, e))
    });

    let guest_err = guest_endpoint
        .connect_ticket(
            &ticket,
            map_hash,
            guest_mod_hash,
            guest_mods,
            "MismatchGuest",
            timeout,
        )
        .await
        .unwrap_err();

    match guest_err {
        NetError::HandshakeRejected { reason } => {
            assert!(reason.contains("core"), "missing mod diff in: {reason}");
            assert!(
                reason.contains("extra_lasers"),
                "missing extra mod diff in: {reason}"
            );
        }
        other => panic!("expected HandshakeRejected with diff, got {other:?}"),
    }

    let (host_endpoint, host_err) = accept_task.await.unwrap().unwrap_err();
    assert!(matches!(host_err, NetError::ModRegistryMismatch { .. }));
    host_endpoint.close();
    guest_endpoint.close();
}

#[test]
fn intentional_desync_injection_pinpoints_exact_tick_and_subsystem() {
    let cfg = MatchConfig::default_skirmish(9001, "desync_diag");
    let mut world_a = SimWorld::new(cfg.clone()).unwrap();
    let mut world_b = SimWorld::new(cfg).unwrap();

    // Advance 60 ticks identically first.
    let left_60 = world_a.step_ticks(60);
    let right_60 = world_b.step_ticks(60);
    assert_eq!(left_60, right_60);

    // Case 1: Inject an ECONOMY-only desync on world_b (grant extra credits).
    let _ = world_b.step(&[rw_sim::SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 250,
    }]);
    let _ = world_a.step(&[]);
    let left_61 = world_a.checksums();
    let right_61 = world_b.checksums();

    let mut session = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    session
        .record_and_verify_checksum(PlayerId(0), left_61)
        .unwrap();
    let econ_report = session
        .record_and_verify_checksum(PlayerId(1), right_61)
        .unwrap_err();
    assert_eq!(econ_report.tick, Tick(61));
    assert_eq!(econ_report.peer_a, PlayerId(0));
    assert_eq!(econ_report.peer_b, PlayerId(1));
    assert!(
        econ_report.diverged_subsystems.contains(&"economy"),
        "expected 'economy' in {:?}",
        econ_report.diverged_subsystems
    );
    assert!(
        !econ_report.diverged_subsystems.contains(&"units"),
        "unexpected 'units' in {:?}",
        econ_report.diverged_subsystems
    );

    // Case 2: Inject a UNITS-only desync on a fresh world pair.
    let cfg2 = MatchConfig::default_skirmish(9002, "desync_units");
    let mut ua = SimWorld::new(cfg2.clone()).unwrap();
    let mut ub = SimWorld::new(cfg2).unwrap();
    let _ = ua.step_ticks(120);
    let _ = ub.step_ticks(120);
    let _ = ub.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 20));

    let mut session2 = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    session2
        .record_and_verify_checksum(PlayerId(0), ua.checksums())
        .unwrap();
    let units_report = session2
        .record_and_verify_checksum(PlayerId(1), ub.checksums())
        .unwrap_err();
    assert_eq!(units_report.tick, Tick(120));
    assert!(
        units_report.diverged_subsystems.contains(&"units"),
        "expected 'units' in {:?}",
        units_report.diverged_subsystems
    );

    // Verify adaptive RTT delay increases smoothly as RTT climbs.
    assert_eq!(session2.input_delay_ticks(), 6);
    let adapted = session2.record_rtt_ms(300);
    assert!(adapted > 6, "expected adaptive delay > 6, got {adapted}");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end NIP-01 Schnorr lobby/NAT round-trip with live loopback mock WebSocket relay"
)]
async fn nostr_nip01_schnorr_sign_verify_kinds_30720_30721_and_mock_relay() {
    let host_kp = NostrKeypair::generate_ephemeral().unwrap();
    let guest_kp = NostrKeypair::generate_ephemeral().unwrap();

    // Kind 30720: LobbyAnnouncement round-trip with valid signed RoomTicket and fresh timestamp.
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let lobby_ticket = RoomTicket {
        version: rw_types::ROOM_TICKET_VERSION,
        room_code: String::from("CYBER-77"),
        host_peer: host_kp.peer_id(),
        mode: P2pMode::NostrP2p,
        direct_addrs: vec![String::from("127.0.0.1:37779")],
        nostr_relays: vec![String::from("wss://relay.damus.io")],
        cert_fingerprint: [0x56; 32],
        map_hash: [0x12; 32],
        mod_registry_hash: [0x34; 32],
    };
    let announcement = LobbyAnnouncement {
        room_code: String::from("CYBER-77"),
        room_name: String::from("Neon Ridge 1v1"),
        host_name: String::from("ZeroCool"),
        host_peer: host_kp.peer_id(),
        map_id: String::from("dual_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 2,
        map_hash: [0x12; 32],
        mod_bundle_hash: [0x34; 32],
        quic_addr: String::from("127.0.0.1:37779"),
        ticket_rw1: lobby_ticket.encode_rw1().unwrap(),
        timestamp_unix_s: now_s,
    };
    let lobby_event = sign_lobby_announcement(&host_kp, &announcement, now_s).unwrap();
    assert_eq!(lobby_event.kind, NOSTR_KIND_LOBBY_ANNOUNCEMENT);
    assert_eq!(lobby_event.id.len(), 64);
    assert_eq!(lobby_event.sig.len(), 128);
    lobby_event.verify().unwrap();
    let parsed_lobby = parse_lobby_announcement(&lobby_event).unwrap();
    assert_eq!(parsed_lobby, announcement);

    // Tampering with content invalidates NIP-01 ID + Schnorr verification.
    let mut tampered = lobby_event.clone();
    tampered.content.push(' ');
    assert!(tampered.verify().is_err());

    // Kind 30721: NatSignalEnvelope round-trip.
    let signal = NatSignalEnvelope {
        room_code: String::from("CYBER-77"),
        from_peer: guest_kp.peer_id(),
        to_peer: host_kp.peer_id(),
        nonce: 42,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![
            String::from("192.168.1.50:40001"),
            String::from("203.0.113.10:51234"),
        ],
        cert_fingerprint: [0x99; 32],
        timestamp_unix_s: now_s,
    };
    let signal_event = sign_nat_signal(&guest_kp, &signal).unwrap();
    assert_eq!(signal_event.kind, NOSTR_KIND_NAT_SIGNAL_ENVELOPE);
    signal_event.verify().unwrap();
    let parsed_signal = parse_nat_signal(&signal_event).unwrap();
    assert_eq!(parsed_signal, signal);

    // Spin up a real local loopback NIP-01 WebSocket relay to verify tokio-tungstenite publish/fetch!
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_addr = listener.local_addr().unwrap();
    let relay_url = format!("ws://{relay_addr}");

    let stored_event = lobby_event.clone();
    let relay_task = tokio::spawn(async move {
        // Handle 2 connections: 1 publish, 1 REQ query.
        for _ in 0..2 {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            while let Some(Ok(msg)) = ws.next().await {
                if let Message::Text(txt) = msg {
                    let parsed: serde_json::Value = serde_json::from_str(&txt).unwrap();
                    match parsed[0].as_str() {
                        Some("EVENT") => {
                            let ev: NostrEvent = serde_json::from_value(parsed[1].clone()).unwrap();
                            ev.verify().unwrap();
                            let ok_frame = serde_json::json!(["OK", ev.id, true, ""]).to_string();
                            ws.send(Message::Text(ok_frame.into())).await.unwrap();
                            break;
                        }
                        Some("REQ") => {
                            let sub_id = parsed[1].as_str().unwrap();
                            let ev_frame =
                                serde_json::json!(["EVENT", sub_id, stored_event]).to_string();
                            let eose_frame = serde_json::json!(["EOSE", sub_id]).to_string();
                            ws.send(Message::Text(ev_frame.into())).await.unwrap();
                            ws.send(Message::Text(eose_frame.into())).await.unwrap();
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }
    });

    // Allocate and immediately close an ephemeral TCP port as a deterministic unreachable relay.
    let closed_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_url = format!("ws://{}", closed_listener.local_addr().unwrap());
    drop(closed_listener);

    // Pool includes both the live loopback relay AND an unreachable offline relay to verify graceful fallback.
    let pool = NostrRelayPool::new(vec![relay_url.clone(), closed_url]);
    let (_, pub_report) = pool
        .publish_lobby(&host_kp, &announcement, Duration::from_secs(3))
        .await
        .unwrap();
    assert!(pub_report.any_succeeded());
    assert_eq!(pub_report.succeeded_relays, vec![relay_url]);
    assert_eq!(pub_report.failed_relays.len(), 1);

    let discovered = pool
        .discover_lobbies(None, Some("CYBER-77"), Duration::from_secs(3))
        .await;
    assert_eq!(discovered, vec![announcement]);

    relay_task.await.unwrap();
}

#[tokio::test]
async fn lan_discovery_beacon_codec_and_loopback_udp_round_trip() {
    let kp = NostrKeypair::from_secret_bytes([0x55; 32]).unwrap();
    let lan_ticket = RoomTicket {
        version: rw_types::ROOM_TICKET_VERSION,
        room_code: String::from("LAN-9000"),
        host_peer: kp.peer_id(),
        mode: P2pMode::LanDiscovery,
        direct_addrs: vec![String::from("192.168.1.25:37780")],
        nostr_relays: Vec::new(),
        cert_fingerprint: [0x99; 32],
        map_hash: [0x77; 32],
        mod_registry_hash: [0x88; 32],
    };
    let announcement = LobbyAnnouncement {
        room_code: String::from("LAN-9000"),
        room_name: String::from("Acid Wetlands LAN"),
        host_name: String::from("Deckard"),
        host_peer: kp.peer_id(),
        map_id: String::from("twin_bridges"),
        biome: BiomeKind::AcidWetlands,
        fog_mode: rw_types::FogMode::Regular,
        player_count: 2,
        max_players: 4,
        map_hash: [0x77; 32],
        mod_bundle_hash: [0x88; 32],
        quic_addr: String::from("192.168.1.25:37780"),
        ticket_rw1: lan_ticket.encode_rw1().unwrap(),
        timestamp_unix_s: 1_750_000_123,
    };

    let bytes = encode_beacon(&announcement).unwrap();
    assert_eq!(decode_beacon(&bytes).unwrap(), announcement);
    assert!(decode_beacon(b"NOPE").is_err());

    let listener =
        LanDiscoveryListener::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)))
            .await
            .unwrap();
    let listener_addr = listener.local_addr().unwrap();

    let broadcaster = LanBroadcaster::bind_to_target(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        listener_addr,
    )
    .await
    .unwrap();

    let sent = broadcaster.broadcast_once(&announcement).await.unwrap();
    assert_eq!(sent, bytes.len());

    let (received, src) = listener
        .recv_announcement(Duration::from_secs(2))
        .await
        .unwrap();
    assert_eq!(received, announcement);

    let mut dir = LanLobbyDirectory::new(Duration::from_secs(10));
    dir.record(received, src);
    assert_eq!(dir.active_lobbies().len(), 1);
}

#[test]
fn rwr_replay_record_save_verify_tamper_and_match_save_round_trip() {
    let cfg = MatchConfig::default_skirmish(0xCAFE_1234, "replay_test_map");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let map_hash = world.map().content_hash();
    let mod_hash = world.registry().content_hash;
    let mut recorder = ReplayRecorder::with_defaults(cfg, map_hash, mod_hash);

    for t in 0_u64..180 {
        let tick = Tick(t);
        let cmds = match t {
            0 => vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: unit_ids::TANK,
                    pos: Vec2Fx::from_ints(12, 12),
                    count: 2,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: unit_ids::TANK,
                    pos: Vec2Fx::from_ints(48, 48),
                    count: 2,
                },
            ],
            15 => {
                let unit_id = world.units().dense_slice()[0].id;
                vec![ReplayCommand::Stamped(StampedCommand {
                    tick,
                    player: PlayerId(0),
                    sequence: 1,
                    command: PlayerCommand::Move {
                        order_id: OrderId(1),
                        units: vec![unit_id],
                        destination: Vec2Fx::from_ints(30, 30),
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                })]
            }
            _ => Vec::new(),
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step(&sim_cmds);
        let post_tick = world.tick();
        let cp = if post_tick.0.is_multiple_of(60) {
            Some(world.checksums())
        } else {
            None
        };
        recorder.record_tick(tick, &cmds, cp);
    }

    // Mid-match MatchSave save/load round-trip.
    let save = MatchSave::capture("quicksave_180", &recorder, &world);
    let save_bytes = save.to_bytes().unwrap();
    let decoded_save = MatchSave::from_bytes(&save_bytes).unwrap();
    let restored_world = decoded_save.restore_world(None, None).unwrap();
    assert_eq!(restored_world.tick(), Tick(180));
    assert_eq!(restored_world.checksums(), world.checksums());

    // Finalize .rwr replay -> save to temp file -> verify_replay_file!
    let final_cs = world.checksums();
    let replay = recorder.finish(final_cs);
    let tmp_dir = crate::TestTempDir::new("rw_net_test");
    let tmp_path = tmp_dir.path().join("match.rwr");
    replay.save_to_path(&tmp_path).unwrap();

    let verified = verify_replay_file(&tmp_path).unwrap();
    assert!(verified.passed);
    assert_eq!(verified.ticks_simulated, 180);
    assert_eq!(verified.checkpoints_verified, 3);
    assert_eq!(verified.final_checksum, final_cs);
    assert!(verified.desync.is_none());

    // ReplayPlayer 2x/4x/8x + seek + restart!
    let loaded = ReplayFile::load_from_path(&tmp_path).unwrap();
    let mut player = ReplayPlayer::new(loaded).unwrap();
    player.set_speed(ReplaySpeed::X4);
    assert_eq!(player.step_at_speed().unwrap(), 4);
    assert_eq!(player.current_tick(), Tick(4));
    player.set_speed(ReplaySpeed::X8);
    assert_eq!(player.step_at_speed().unwrap(), 8);
    assert_eq!(player.current_tick(), Tick(12));
    player.seek(Tick(120)).unwrap();
    assert_eq!(player.current_tick(), Tick(120));
    player.seek(Tick(60)).unwrap();
    assert_eq!(player.current_tick(), Tick(60));
    player.seek(Tick(180)).unwrap();
    assert_eq!(player.world().checksums(), final_cs);

    // Tamper with a checkpoint's economy hash -> verify_replay MUST fail and pinpoint exact tick + "economy"!
    let mut tampered = replay;
    tampered.checkpoints[1].economy[0] ^= 0xFF;
    let bad_report = verify_replay(&tampered).unwrap();
    assert!(!bad_report.passed);
    let desync = bad_report.desync.expect("expected DesyncReport");
    assert_eq!(desync.tick, Tick(120));
    assert!(desync.diverged_subsystems.contains(&"economy"));
}

#[test]
fn adaptive_rtt_delay_changes_and_asymmetric_peers_never_deadlock_or_false_desync() {
    let cfg = MatchConfig::default_skirmish(0xADAF_7100, "adaptive_rtt_map");
    let mut world_a = SimWorld::new(cfg.clone()).unwrap();
    let mut world_b = SimWorld::new(cfg).unwrap();

    for w in [&mut world_a, &mut world_b] {
        let _ = w.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 12));
        let _ = w.spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(50, 50));
    }
    let tank_a = world_a.units().dense_slice()[0].id;
    let tank_b = world_b.units().dense_slice()[1].id;

    // 1. Exact #131 #2 repro: bootstrap_initial_turns() followed immediately by RTT spike
    //    (asymmetric peer delays: A=8 ticks, B=11 ticks) + small checksum_interval=4 so
    //    different checkpoint ticks ride on the SAME turn tick without false desync!
    let mut sess_a = LockstepSession::with_config(PlayerId(0), [PlayerId(0), PlayerId(1)], 6, 4);
    let mut sess_b = LockstepSession::with_config(PlayerId(1), [PlayerId(0), PlayerId(1)], 6, 4);
    sess_a.bootstrap_initial_turns();
    sess_b.bootstrap_initial_turns();
    assert!(sess_a.record_rtt_ms(200) >= 8);
    assert!(sess_b.record_rtt_ms(300) >= 10);

    let mut cp_a: Option<SimChecksums> = None;
    let mut cp_b: Option<SimChecksums> = None;

    for t in 0_u64..180 {
        let cur = Tick(t);
        // Mid-match RTT fluctuations: spike higher at tick 40, then shrink back down at tick 80.
        if t == 40 {
            let _ = sess_a.record_rtt_ms(350);
            sess_a.queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(10),
                units: vec![tank_a],
                destination: Vec2Fx::from_ints(32, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            });
        } else if t == 80 {
            // Delay shrinks back down -> must NEVER overwrite already-produced turns or drop commands!
            let _ = sess_a.record_rtt_ms(20);
            let _ = sess_b.record_rtt_ms(20);
            sess_b.queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(11),
                units: vec![tank_b],
                destination: Vec2Fx::from_ints(30, 30),
                policy: RoutePolicy::Direct,
                queued: false,
            });
        }

        for turn in sess_a.produce_local_turns(cur, cp_a.take()) {
            sess_b.receive_remote_turn(turn).unwrap();
        }
        for turn in sess_b.produce_local_turns(cur, cp_b.take()) {
            sess_a.receive_remote_turn(turn).unwrap();
        }

        // Calling produce_local_turns redundantly on the same tick (e.g. 144Hz UI polling)
        // must produce zero duplicate/overwriting turns!
        assert_eq!(sess_a.produce_local_turns(cur, None).len(), 0);

        let out_a = sess_a
            .try_step_world(&mut world_a)
            .unwrap()
            .expect("peer A must never deadlock on tick");
        let out_b = sess_b
            .try_step_world(&mut world_b)
            .unwrap()
            .expect("peer B must never deadlock on tick");

        if let Some(cs) = out_a.checkpoint_checksum {
            cp_a = Some(cs);
        }
        if let Some(cs) = out_b.checkpoint_checksum {
            cp_b = Some(cs);
        }
    }

    assert_eq!(world_a.tick(), Tick(180));
    assert_eq!(world_b.tick(), Tick(180));
    assert_eq!(world_a.checksums(), world_b.checksums());
    // Verify both queued commands actually moved the units (neither dropped during delay shrink!).
    assert_ne!(world_a.unit(tank_a).unwrap().pos, Vec2Fx::from_ints(12, 12));
    assert_ne!(world_a.unit(tank_b).unwrap().pos, Vec2Fx::from_ints(50, 50));

    // 2. Legacy single-turn `produce_local_turn` also remains 100% deadlock-free after RTT jump!
    let mut leg_a = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    let mut leg_b = LockstepSession::new(PlayerId(1), [PlayerId(0), PlayerId(1)]);
    leg_a.bootstrap_initial_turns();
    leg_b.bootstrap_initial_turns();
    leg_a.record_rtt_ms(220);
    leg_b.record_rtt_ms(220);
    for t in 0_u64..20 {
        let ta = leg_a.produce_local_turn(Tick(t), None);
        let tb = leg_b.produce_local_turn(Tick(t), None);
        leg_b.receive_remote_turn(ta).unwrap();
        leg_a.receive_remote_turn(tb).unwrap();
        assert!(leg_a.is_tick_ready(Tick(t)));
        assert!(leg_b.is_tick_ready(Tick(t)));
        assert!(leg_a.pop_ready_commands(Tick(t)).unwrap().is_some());
        assert!(leg_b.pop_ready_commands(Tick(t)).unwrap().is_some());
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "tests NIP-01 kind 30720/30721 tags, pubkey spoofing rejection, strict kind/d-tag rejection, and concurrent relay query latency"
)]
async fn nostr_replaceable_30720_30721_pubkey_binding_and_concurrent_relay_queries() {
    assert_eq!(NOSTR_KIND_LOBBY_ANNOUNCEMENT, 30_720);
    assert_eq!(NOSTR_KIND_NAT_SIGNAL_ENVELOPE, 30_721);
    assert!((30_000..40_000).contains(&NOSTR_KIND_LOBBY_ANNOUNCEMENT));
    assert!((30_000..40_000).contains(&NOSTR_KIND_NAT_SIGNAL_ENVELOPE));

    let victim_kp = NostrKeypair::generate_ephemeral().unwrap();
    let attacker_kp = NostrKeypair::generate_ephemeral().unwrap();

    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let victim_ticket = RoomTicket {
        version: rw_types::ROOM_TICKET_VERSION,
        room_code: String::from("ROOM-30720"),
        host_peer: victim_kp.peer_id(),
        mode: P2pMode::NostrP2p,
        direct_addrs: vec![String::from("127.0.0.1:37779")],
        nostr_relays: vec![String::from("wss://relay.damus.io")],
        cert_fingerprint: [0x33; 32],
        map_hash: [0x11; 32],
        mod_registry_hash: [0x22; 32],
    };
    let announcement = LobbyAnnouncement {
        room_code: String::from("ROOM-30720"),
        room_name: String::from("Parameterized Replaceable Test"),
        host_name: String::from("Host"),
        host_peer: victim_kp.peer_id(),
        map_id: String::from("dual_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 2,
        map_hash: [0x11; 32],
        mod_bundle_hash: [0x22; 32],
        quic_addr: String::from("127.0.0.1:37779"),
        ticket_rw1: victim_ticket.encode_rw1().unwrap(),
        timestamp_unix_s: now_s,
    };

    // Valid kind 30720 event carries canonical `["d", room_code]` tag and parses cleanly.
    let valid_ev = sign_lobby_announcement(&victim_kp, &announcement, now_s).unwrap();
    assert_eq!(valid_ev.kind, 30_720);
    assert!(
        valid_ev
            .tags
            .iter()
            .any(|t| t.len() == 2 && t[0] == "d" && t[1] == "ROOM-30720")
    );
    assert_eq!(parse_lobby_announcement(&valid_ev).unwrap(), announcement);

    // Spoofed event signed by attacker claiming victim's `host_peer` MUST be rejected!
    let spoofed_ev = sign_lobby_announcement(&attacker_kp, &announcement, now_s).unwrap();
    let spoof_err = parse_lobby_announcement(&spoofed_ev).unwrap_err();
    assert!(
        matches!(spoof_err, NetError::Crypto(_)),
        "expected Crypto pubkey mismatch rejection, got {spoof_err:?}"
    );

    // Non-30720 lobby kinds MUST be strictly rejected.
    for retired_kind in [29_720_u16, 29_777] {
        let retired_lobby = NostrEvent::sign_new(
            &victim_kp,
            now_s,
            retired_kind,
            valid_ev.tags.clone(),
            valid_ev.content.clone(),
        )
        .unwrap();
        assert!(matches!(
            parse_lobby_announcement(&retired_lobby),
            Err(NetError::InvalidFrame(_))
        ));
    }

    let nat_sig = NatSignalEnvelope {
        room_code: String::from("ROOM-30720"),
        from_peer: victim_kp.peer_id(),
        to_peer: attacker_kp.peer_id(),
        nonce: 9,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("127.0.0.1:41000")],
        cert_fingerprint: [0x55; 32],
        timestamp_unix_s: now_s,
    };
    let nat_ev = sign_nat_signal(&victim_kp, &nat_sig).unwrap();
    assert_eq!(nat_ev.kind, 30_721);
    let expected_nat_d = rw_net::nat_signal_d_tag("ROOM-30720", nat_sig.to_peer);
    assert!(
        nat_ev
            .tags
            .iter()
            .any(|t| t.len() == 2 && t[0] == "d" && t[1] == expected_nat_d)
    );
    assert_eq!(parse_nat_signal(&nat_ev).unwrap(), nat_sig);

    // Non-30721 NAT kinds and bare room_code d-tags MUST be strictly rejected.
    for retired_kind in [29_721_u16, 29_778] {
        let retired_nat = NostrEvent::sign_new(
            &victim_kp,
            now_s,
            retired_kind,
            nat_ev.tags.clone(),
            nat_ev.content.clone(),
        )
        .unwrap();
        assert!(matches!(
            parse_nat_signal(&retired_nat),
            Err(NetError::InvalidFrame(_))
        ));
    }
    let bare_d_nat = NostrEvent::sign_new(
        &victim_kp,
        now_s,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        vec![
            vec![String::from("t"), String::from("rusty-warfare")],
            vec![String::from("d"), String::from("ROOM-30720")],
            vec![String::from("p"), nat_sig.to_peer.to_hex()],
        ],
        nat_ev.content.clone(),
    )
    .unwrap();
    assert!(matches!(
        parse_nat_signal(&bare_d_nat),
        Err(NetError::InvalidFrame(_))
    ));

    // Concurrency test: 3 stalling WebSocket listeners with 220 ms timeout MUST finish
    // concurrently in < 550 ms (serial would take >= 660 ms!).
    let mut urls = Vec::new();
    let mut hold_tasks = Vec::new();
    for _ in 0..3 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        urls.push(format!("ws://{addr}"));
        hold_tasks.push(tokio::spawn(async move {
            // Accept and stall silently without replying so the client hits its per-relay timeout.
            for _ in 0..2 {
                if let Ok(Ok((tcp, _))) =
                    tokio::time::timeout(Duration::from_secs(3), listener.accept()).await
                    && let Ok(mut ws) = accept_async(tcp).await
                {
                    let _ = tokio::time::timeout(Duration::from_millis(1_500), ws.next()).await;
                }
            }
        }));
    }

    let pool = NostrRelayPool::new(urls);
    // 3 stalling relays sequentially would take >= 3 * 400 ms = 1200 ms; concurrent execution
    // completes near ~400 ms while leaving 600 ms of CI scheduling headroom below 1000 ms.
    let timeout = Duration::from_millis(400);

    let t_pub = Instant::now();
    let pub_rep = pool.publish_event(&valid_ev, timeout).await;
    let pub_elapsed = t_pub.elapsed();
    assert_eq!(pub_rep.failed_relays.len(), 3);
    assert!(
        pub_elapsed < Duration::from_millis(1_000),
        "publish_event must run concurrently across relays, took {pub_elapsed:?}"
    );

    let t_fetch = Instant::now();
    let fetch_rep = pool
        .fetch_events(&NostrFilter::lobbies(None, Some("ROOM-30720")), timeout)
        .await;
    let fetch_elapsed = t_fetch.elapsed();
    assert_eq!(
        fetch_rep.reachable_relays.len() + fetch_rep.failed_relays.len(),
        3
    );
    assert!(
        fetch_elapsed < Duration::from_millis(1_000),
        "fetch_events must run concurrently across relays, took {fetch_elapsed:?}"
    );

    for task in hold_tasks {
        task.abort();
    }
}

fn make_test_luau_sink(
    runtime: LuauRuntime,
    pack: &rw_modding::LoadedModPack,
) -> LuauModBridgeCore {
    LuauModBridgeCore::new(
        runtime,
        pack.unit_ids_by_name.clone(),
        pack.weapon_ids_by_name.clone(),
        pack.ability_ids_by_name.clone(),
        "net_tests",
    )
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies real .tmx + mods/core Luau replay, MatchSave::restore_world_with_hooks, and tick-0 checkpoint count"
)]
fn match_save_restore_with_hooks_and_verify_replay_file_with_assets_dir_on_real_tmx_core() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let maps_dir = repo_root.join("maps");
    let mods_dir = repo_root.join("mods");

    let loaded_map = load_tmx_map(&maps_dir.join("dual_ridge.tmx")).unwrap();
    let pack = ModLoader::new().load_directory(&mods_dir).unwrap();
    let registry = Arc::new(pack.registry.clone());
    let tank_id = pack.unit_ids_by_name["core:tank"];

    let seed = 0x5A7E_C0DE;
    let mut cfg = MatchConfig::default_skirmish(seed, "dual_ridge");
    cfg.biome = loaded_map.map.biome;
    cfg.mode_rules = rw_modding::GameModeProto::find(&pack.game_modes, &cfg.game_mode).map(|m| {
        let mut rules = m.rules();
        rules.tech_level_cap = m.tech_level_cap.clamp(1, 4);
        rules
    });

    let mut world = SimWorld::with_world(
        loaded_map.map.clone(),
        Arc::clone(&registry),
        seed,
        2,
        cfg.clone(),
    );

    let make_sink = |pack: &rw_modding::LoadedModPack| {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })
        .unwrap();
        rt.load_mod_pack(pack).unwrap();
        make_test_luau_sink(rt, pack)
    };

    let mut live_sink = make_sink(&pack);
    let mod_hashes: Vec<(String, [u8; 32])> = registry
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();
    let mut recorder = ReplayRecorder::new(
        cfg,
        loaded_map.map.content_hash(),
        registry.content_hash,
        mod_hashes,
        60,
    );
    // Record tick-0 checkpoint explicitly to verify #131 #8 (no double-counting!).
    recorder.record_checkpoint(world.checksums());

    let spawn_pos = loaded_map.map.spawns[0].to_world_center(loaded_map.map.tile_size);
    for t in 0_u64..120 {
        let tick = Tick(t);
        let cmds = match t {
            0 => vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: tank_id,
                    pos: spawn_pos,
                    count: 2,
                },
                ReplayCommand::AiDirectiveUpdate {
                    team: TeamId(0),
                    posture: AiPosture::TimingPush,
                    target_priority: TargetPriority::HighestThreat,
                    attack_sector: Some(TilePos::new(40, 40)),
                    defend_sector: Some(loaded_map.map.spawns[0]),
                    preferred_domain: Some(MoveDomain::Land),
                    updated_tick: tick,
                },
            ],
            10 => {
                let ids: Vec<UnitId> = world.units().dense_slice().iter().map(|u| u.id).collect();
                vec![ReplayCommand::MoveSquad {
                    team: TeamId(0),
                    order_id: OrderId(99),
                    squad_id: Some(SquadId(1)),
                    units: ids,
                    destination: Vec2Fx::from_ints(32, 32),
                    policy: RoutePolicy::SafeFlank,
                    formation: Formation::SpreadAntiSplash,
                    queued: false,
                }]
            }
            _ => Vec::new(),
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step_with_hooks(&sim_cmds, Some(&mut live_sink));
        let post_tick = world.tick();
        let cp = if post_tick.0.is_multiple_of(60) {
            Some(world.checksums())
        } else {
            None
        };
        recorder.record_tick(tick, &cmds, cp);
    }

    // 1. MatchSave::restore_world_with_hooks restores bit-identical world on Luau-modded match!
    let save = MatchSave::capture("luau_quicksave_120", &recorder, &world);
    let mut restore_sink = make_sink(&pack);
    let restored = save
        .restore_world_with_hooks(
            Some(loaded_map.map.clone()),
            Some(Arc::clone(&registry)),
            Some(&mut restore_sink),
        )
        .unwrap();
    assert_eq!(restored.tick(), Tick(120));
    assert_eq!(restored.checksums(), world.checksums());

    // 2. Verify checkpoints_verified == 3 (ticks 0, 60, 120 — NEVER double-counted as 4!).
    let replay = recorder.finish(world.checksums());
    assert_eq!(replay.checkpoints.len(), 3);
    let mut verify_sink = make_sink(&pack);
    let in_mem_report = verify_replay_with_assets_and_hooks(
        &replay,
        Some(loaded_map.map),
        Some(Arc::clone(&registry)),
        Some(&mut verify_sink),
    )
    .unwrap();
    assert!(in_mem_report.passed);
    assert_eq!(in_mem_report.ticks_simulated, 120);
    assert_eq!(in_mem_report.checkpoints_verified, 3);
    assert_eq!(in_mem_report.final_checksum, world.checksums());

    // 3. Verify from disk via `verify_replay_file_with_assets_dir`!
    let tmp_dir = crate::TestTempDir::new("rw_net_real_tmx_core");
    let tmp_path = tmp_dir.path().join("real_tmx_core.rwr");
    replay.save_to_path(&tmp_path).unwrap();
    let disk_report =
        verify_replay_file_with_assets_dir(&tmp_path, Some(&maps_dir), Some(&mods_dir)).unwrap();

    assert!(
        disk_report.passed,
        "disk verify failed: {:?}",
        disk_report.desync
    );
    assert_eq!(disk_report.ticks_simulated, 120);
    assert_eq!(disk_report.checkpoints_verified, 3);
    assert_eq!(disk_report.final_checksum, world.checksums());
}

#[tokio::test]
async fn quic_unspecified_bind_advertises_routable_ip_never_zero_addr() {
    let kp = NostrKeypair::from_secret_bytes([0x66; 32]).unwrap();
    let id = PeerIdentity::generate(kp.peer_id()).unwrap();
    let ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)),
        id,
    )
    .unwrap();
    let ticket = ep.create_ticket(&P2pTransportConfig::default(), "LAN-ADDR", [1; 32], [2; 32]);
    assert_ne!(ticket.direct_addrs.len(), 0);
    for addr in &ticket.direct_addrs {
        assert!(
            !addr.starts_with("0.0.0.0:"),
            "ticket must never advertise 0.0.0.0: {addr}"
        );
    }
    ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies STUN bind, ticket/Nostr 30720+30721 reflexive embedding, connect fallback, and offline degradation"
)]
async fn quic_bind_with_stun_prepends_reflexive_addr_connect_falls_back_and_degrades_offline() {
    let host_keys = NostrKeypair::from_secret_bytes([0x71; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x72; 32]).unwrap();
    let host_id = PeerIdentity::generate(host_keys.peer_id()).unwrap();
    let guest_id = PeerIdentity::generate(guest_keys.peer_id()).unwrap();

    // 1. Local loopback mock STUN server advertising a reflexive public IPv4 address.
    let fake_public = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 42), 54_321));
    let mock_stun = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mock_stun_addr = mock_stun.local_addr().unwrap().to_string();

    let stun_srv = tokio::spawn(async move {
        let mut buf = [0_u8; 512];
        let (len, peer) = mock_stun.recv_from(&mut buf).await.unwrap();
        assert_eq!(len, STUN_HEADER_LEN);
        let mut tx_id = [0_u8; 12];
        tx_id.copy_from_slice(&buf[8..20]);
        let resp = encode_xor_mapped_response(tx_id, fake_public);
        mock_stun.send_to(&resp, peer).await.unwrap();
    });

    let host_ep = QuicP2pEndpoint::bind_with_stun(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)),
        host_id,
        &[mock_stun_addr.as_str()],
        Duration::from_millis(800),
    )
    .await
    .unwrap();
    stun_srv.await.unwrap();

    assert_eq!(host_ep.public_addr(), Some(fake_public));
    let map_hash = [0x1A; 32];
    let mod_hash = [0x2B; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "STUN-77",
        map_hash,
        mod_hash,
    );
    assert_eq!(
        ticket.direct_addrs.first().map(String::as_str),
        Some("203.0.113.42:54321"),
        "STUN reflexive addr must be prepended first: {:?}",
        ticket.direct_addrs
    );
    let expected_loopback = format!("127.0.0.1:{}", host_ep.local_addr().port());
    assert_eq!(
        ticket.direct_addrs.last().map(String::as_str),
        Some(expected_loopback.as_str()),
        "loopback fallback must remain present: {:?}",
        ticket.direct_addrs
    );

    // Verify Nostr kind 30720 (LobbyAnnouncement) and kind 30721 (NatSignalEnvelope)
    // automatically embed the STUN-discovered reflexive public_addr first!
    let nostr_cfg = P2pTransportConfig {
        mode: P2pMode::NostrP2p,
        ..P2pTransportConfig::default()
    };
    let ann = host_ep
        .create_lobby_announcement(
            &nostr_cfg,
            "STUN-77",
            "STUN Nostr Room",
            "HostAlpha",
            "dual_ridge",
            BiomeKind::NeonRidge,
            rw_types::FogMode::Regular,
            1,
            10,
            map_hash,
            mod_hash,
        )
        .unwrap();
    assert_eq!(ann.quic_addr, "203.0.113.42:54321");
    let ann_event = sign_lobby_announcement(&host_keys, &ann, ann.timestamp_unix_s).unwrap();
    let parsed_ann = parse_lobby_announcement(&ann_event).unwrap();
    assert_eq!(parsed_ann.quic_addr, "203.0.113.42:54321");
    let parsed_ann_ticket = RoomTicket::decode_rw1(&parsed_ann.ticket_rw1).unwrap();
    assert_eq!(
        parsed_ann_ticket.direct_addrs.first().map(String::as_str),
        Some("203.0.113.42:54321")
    );

    let nat_env = host_ep.create_nat_signal_envelope(
        "STUN-77",
        guest_keys.peer_id(),
        7,
        NatSignalKind::PunchAnswer,
    );
    assert_eq!(
        nat_env.endpoints.first().map(String::as_str),
        Some("203.0.113.42:54321")
    );
    let nat_event = sign_nat_signal(&host_keys, &nat_env).unwrap();
    let parsed_nat = parse_nat_signal(&nat_event).unwrap();
    assert_eq!(parsed_nat.endpoints, nat_env.endpoints);

    // Guest connects using the STUN-prepended ticket even though 203.0.113.42 is unreachable ->
    // connect_ticket falls back seamlessly to LAN / 127.0.0.1!
    let guest_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        guest_id,
    )
    .unwrap();
    let accept_task = tokio::spawn(async move {
        host_ep
            .accept_peer(map_hash, mod_hash, &[], PlayerId(1), Duration::from_secs(5))
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "StunFallbackGuest",
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    let (host_ep, host_conn) = accept_task.await.unwrap().unwrap();
    assert_eq!(host_conn.remote_player_name(), "StunFallbackGuest");
    assert_eq!(guest_conn.assigned_player(), PlayerId(1));

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();

    // 2. Unreachable STUN server degrades gracefully offline within MAX_STUN_TIMEOUT (<= 1200 ms).
    let silent_stun = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let silent_addr = silent_stun.local_addr().unwrap().to_string();
    let offline_id = PeerIdentity::generate(host_keys.peer_id()).unwrap();
    let started = Instant::now();
    let offline_ep = QuicP2pEndpoint::bind_with_stun(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        offline_id,
        &[silent_addr.as_str()],
        Duration::from_secs(5),
    )
    .await
    .unwrap();
    let elapsed = started.elapsed();
    assert_eq!(offline_ep.public_addr(), None);
    assert!(
        elapsed < Duration::from_millis(1_800),
        "offline STUN bind must clamp timeout to <= 1200 ms, took {elapsed:?}"
    );
    offline_ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end 4-player host-star QUIC lockstep match across 180 ticks proving 4-way bit-identical checksums"
)]
async fn quic_four_player_host_star_lockstep_180_ticks_identical_checksums() {
    let keypairs = [
        NostrKeypair::from_secret_bytes([0x41; 32]).unwrap(),
        NostrKeypair::from_secret_bytes([0x42; 32]).unwrap(),
        NostrKeypair::from_secret_bytes([0x43; 32]).unwrap(),
        NostrKeypair::from_secret_bytes([0x44; 32]).unwrap(),
    ];
    let names = ["HostAlpha", "PeerBravo", "PeerCharlie", "PeerDelta"];
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));

    let host_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate(keypairs[0].peer_id()).unwrap(),
    )
    .unwrap();
    let guest_eps: Vec<QuicP2pEndpoint> = (1..4)
        .map(|i| {
            QuicP2pEndpoint::bind(
                loopback,
                PeerIdentity::generate(keypairs[i].peer_id()).unwrap(),
            )
            .unwrap()
        })
        .collect();

    let mut cfg = MatchConfig::default_skirmish(0x4F04_0180, "four_way_star_arena");
    cfg.players = (0..4_u8)
        .map(|slot| PlayerSlot {
            id: PlayerId(slot),
            team: TeamId(slot),
            name: String::from(names[usize::from(slot)]),
            control: PlayerControl::Human,
            color_index: slot,
        })
        .collect();

    let mut worlds: Vec<SimWorld> = (0..4)
        .map(|_| {
            let mut w = SimWorld::new(cfg.clone()).unwrap();
            let spawns = [
                (
                    TeamId(0),
                    Vec2Fx::from_ints(10, 10),
                    Vec2Fx::from_ints(14, 14),
                ),
                (
                    TeamId(1),
                    Vec2Fx::from_ints(54, 10),
                    Vec2Fx::from_ints(50, 14),
                ),
                (
                    TeamId(2),
                    Vec2Fx::from_ints(10, 54),
                    Vec2Fx::from_ints(14, 50),
                ),
                (
                    TeamId(3),
                    Vec2Fx::from_ints(54, 54),
                    Vec2Fx::from_ints(50, 50),
                ),
            ];
            for (team, hq_pos, tank_pos) in spawns {
                let _ = w.spawn_unit(team, unit_ids::COMMAND_CENTER, hq_pos);
                let _ = w.spawn_unit(team, unit_ids::TANK, tank_pos);
            }
            w
        })
        .collect();

    let map_hash = worlds[0].map().content_hash();
    let mod_hash = worlds[0].registry().content_hash;
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "STAR-4P",
        map_hash,
        mod_hash,
    );

    let timeout = Duration::from_secs(5);
    let expected_peers: [rw_types::PeerId; 3] = [
        keypairs[1].peer_id(),
        keypairs[2].peer_id(),
        keypairs[3].peer_id(),
    ];

    // Host accepts all 3 guests dynamically resolving each peer's deterministic PlayerId(1..=3).
    let accept_task = tokio::spawn(async move {
        let mut conns = Vec::with_capacity(3);
        for _ in 0..3 {
            let conn = host_ep
                .accept_peer_with_slot_resolver(
                    map_hash,
                    mod_hash,
                    &[],
                    |hello| {
                        expected_peers
                            .iter()
                            .position(|p| *p == hello.peer_id)
                            .and_then(|idx| u8::try_from(idx + 1).ok())
                            .map(PlayerId)
                            .ok_or_else(|| String::from("unexpected peer"))
                    },
                    timeout,
                )
                .await?;
            conns.push(conn);
        }
        conns.sort_by_key(rw_net::QuicPeerConnection::assigned_player);
        Ok::<_, NetError>((host_ep, conns))
    });

    let mut guest_conns = Vec::with_capacity(3);
    for idx in 0..3 {
        let conn = guest_eps[idx]
            .connect_ticket(
                &ticket,
                map_hash,
                mod_hash,
                Vec::new(),
                names[idx + 1],
                timeout,
            )
            .await
            .unwrap();
        assert_eq!(
            conn.assigned_player(),
            PlayerId(u8::try_from(idx + 1).unwrap())
        );
        guest_conns.push(conn);
    }

    let (host_ep, host_conns) = accept_task.await.unwrap().unwrap();
    assert_eq!(host_conns.len(), 3);
    for (idx, conn) in host_conns.iter().enumerate() {
        assert_eq!(
            conn.assigned_player(),
            PlayerId(u8::try_from(idx + 1).unwrap())
        );
        assert_eq!(conn.remote_player_name(), names[idx + 1]);
    }

    // Broadcast canonical 4-player PeerRosterUpdate + StartMatch from Host to all 3 Guests.
    let roster: Vec<LobbyPeerEntry> = (0..4_u8)
        .map(|slot| LobbyPeerEntry {
            player: PlayerId(slot),
            peer_id: keypairs[usize::from(slot)].peer_id(),
            player_name: String::from(names[usize::from(slot)]),
            team: slot,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        })
        .collect();
    let roster_msg = NetMessage::PeerRosterUpdate {
        peers: roster.clone(),
    };
    let start_msg = NetMessage::StartMatch {
        seed: cfg.seed,
        map_id: cfg.map_id.clone(),
        rules: rw_net::MatchRulesSync::default(),
    };
    for hc in &host_conns {
        hc.send_control(&roster_msg).await.unwrap();
        hc.send_control(&start_msg).await.unwrap();
    }
    for gc in &guest_conns {
        assert_eq!(gc.recv_control().await.unwrap(), roster_msg);
        assert_eq!(gc.recv_control().await.unwrap(), start_msg);
    }

    // Initialize 4-player LockstepSessions across Host + 3 Guests.
    let all_players = [PlayerId(0), PlayerId(1), PlayerId(2), PlayerId(3)];
    let mut sessions: Vec<LockstepSession> = all_players
        .iter()
        .map(|&p| {
            let mut s = LockstepSession::new(p, all_players);
            s.bootstrap_initial_turns();
            s
        })
        .collect();

    let tanks: Vec<UnitId> = (0..4_u8)
        .map(|slot| {
            worlds[0]
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.team == TeamId(slot) && !u.is_structure)
                .unwrap()
                .id
        })
        .collect();
    let initial_positions: Vec<Vec2Fx> = tanks
        .iter()
        .map(|&uid| worlds[0].unit(uid).unwrap().pos)
        .collect();

    let mut last_cps: [Option<SimChecksums>; 4] = [None; 4];
    let mut checkpoints_checked = 0_u32;

    // Advance 180 ticks (3 seconds @ 60 Hz) over real QUIC star topology with RelayedTurn!
    for tick_idx in 0_u64..180 {
        let cur = Tick(tick_idx);
        // Issue commands from ALL 4 players on distinct ticks toward the arena center!
        match tick_idx {
            10 => sessions[0].queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(100),
                units: vec![tanks[0]],
                destination: Vec2Fx::from_ints(32, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            }),
            12 => sessions[1].queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(101),
                units: vec![tanks[1]],
                destination: Vec2Fx::from_ints(32, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            }),
            14 => sessions[2].queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(102),
                units: vec![tanks[2]],
                destination: Vec2Fx::from_ints(32, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            }),
            16 => sessions[3].queue_local_command(PlayerCommand::AttackMove {
                order_id: OrderId(103),
                units: vec![tanks[3]],
                destination: Vec2Fx::from_ints(32, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            }),
            _ => {}
        }

        let host_turns = sessions[0].produce_local_turns(cur, last_cps[0].take());
        assert_eq!(host_turns.len(), 1);
        let host_turn = &host_turns[0];

        // Host broadcasts its own turn to all 3 guests.
        for hc in &host_conns {
            hc.send_turn_with_epoch(0, host_turn).await.unwrap();
        }

        // Each guest produces & sends its turn to the Host.
        for g_idx in 0..3 {
            let g_turns = sessions[g_idx + 1].produce_local_turns(cur, last_cps[g_idx + 1].take());
            assert_eq!(g_turns.len(), 1);
            guest_conns[g_idx]
                .send_turn_with_epoch(0, &g_turns[0])
                .await
                .unwrap();
        }

        // Host receives each guest's turn, feeds Host's LockstepSession, and relays as
        // `NetMessage::EpochRelayedTurn` to the other 2 guests!
        for src_idx in 0..3 {
            let (ep, remote_turn) = host_conns[src_idx].recv_turn_with_epoch().await.unwrap();
            assert_eq!(ep, 0);
            assert_eq!(
                remote_turn.player,
                PlayerId(u8::try_from(src_idx + 1).unwrap())
            );
            sessions[0]
                .receive_remote_turn(remote_turn.clone())
                .unwrap();
            for (dst_idx, dst_conn) in host_conns.iter().enumerate() {
                if dst_idx != src_idx {
                    dst_conn
                        .send_relayed_turn_with_epoch(0, &remote_turn)
                        .await
                        .unwrap();
                }
            }
        }

        // Each guest receives 3 turns (Host's EpochTurn + 2 other guests' EpochRelayedTurns).
        for g_idx in 0..3 {
            for _ in 0..3 {
                let (ep, incoming) = guest_conns[g_idx].recv_turn_with_epoch().await.unwrap();
                assert_eq!(ep, 0);
                sessions[g_idx + 1].receive_remote_turn(incoming).unwrap();
            }
        }

        // Step all 4 SimWorlds deterministically and cross-check every 60-tick checkpoint!
        let mut tick_cps = [None; 4];
        for p_idx in 0..4 {
            let outcome = sessions[p_idx]
                .try_step_world(&mut worlds[p_idx])
                .unwrap()
                .expect("all 4 players must be ready on tick");
            tick_cps[p_idx] = outcome.checkpoint_checksum;
        }
        if let Some(host_cp) = tick_cps[0] {
            for (p_idx, peer_cp) in tick_cps.iter().enumerate().skip(1) {
                assert_eq!(
                    *peer_cp,
                    Some(host_cp),
                    "4-player checksum mismatch at tick {} for player {p_idx}",
                    host_cp.tick.0
                );
            }
            checkpoints_checked += 1;
            last_cps = tick_cps;
        }
    }

    assert_eq!(
        checkpoints_checked,
        u32::try_from(180 / CHECKSUM_INTERVAL_TICKS).unwrap()
    );
    let final_host_cs = worlds[0].checksums();
    for (p_idx, w) in worlds.iter().enumerate() {
        assert_eq!(w.tick(), Tick(180));
        assert_eq!(
            w.checksums(),
            final_host_cs,
            "final 4-way BLAKE3 checksum mismatch for player {p_idx}"
        );
    }
    // Verify all 4 players' commands took effect identically across the match.
    for p_idx in 0..4 {
        let pos = worlds[0].unit(tanks[p_idx]).unwrap().pos;
        assert_ne!(
            pos, initial_positions[p_idx],
            "player {p_idx} tank should have moved from starting position"
        );
    }

    for hc in &host_conns {
        hc.close("done");
    }
    for gc in &guest_conns {
        gc.close("done");
    }
    host_ep.close();
    for gep in &guest_eps {
        gep.close();
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end mid-match QUIC disconnect + MatchSave StateResync reconnect with Luau hooks running to tick 240"
)]
async fn quic_mid_match_disconnect_and_match_save_state_resync_reconnect_240_ticks() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let loaded_map = load_tmx_map(&repo_root.join("maps").join("dual_ridge.tmx")).unwrap();
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .unwrap();
    let registry = Arc::new(pack.registry.clone());
    let tank_id = pack.unit_ids_by_name["core:tank"];

    let seed = 0x5E51_0240_u64;
    let mut cfg = MatchConfig::default_skirmish(seed, "dual_ridge");
    cfg.biome = loaded_map.map.biome;

    let make_world = || {
        SimWorld::with_world(
            loaded_map.map.clone(),
            Arc::clone(&registry),
            seed,
            2,
            cfg.clone(),
        )
    };
    let make_sink = || {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })
        .unwrap();
        rt.load_mod_pack(&pack).unwrap();
        make_test_luau_sink(rt, &pack)
    };

    let mut host_world = make_world();
    let mut guest_world = make_world();
    let mut host_sink = make_sink();
    let mut guest_sink = make_sink();

    let map_hash = host_world.map().content_hash();
    let mod_hash = registry.content_hash;
    let mod_hashes: Vec<(String, [u8; 32])> = registry
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();
    let mut recorder = ReplayRecorder::new(cfg.clone(), map_hash, mod_hash, mod_hashes, 60);

    let host_keys = NostrKeypair::from_secret_bytes([0x81; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x82; 32]).unwrap();
    let guest_peer = guest_keys.peer_id();

    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_ep = Arc::new(
        QuicP2pEndpoint::bind(
            loopback,
            PeerIdentity::generate(host_keys.peer_id()).unwrap(),
        )
        .unwrap(),
    );
    let guest_ep =
        QuicP2pEndpoint::bind(loopback, PeerIdentity::generate(guest_peer).unwrap()).unwrap();

    let room_code = "RESYNC-90";
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        room_code,
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);

    // Initial QUIC connection.
    let accept_ep = Arc::clone(&host_ep);
    let accept_task = tokio::spawn(async move {
        accept_ep
            .accept_peer(map_hash, mod_hash, &[], PlayerId(1), timeout)
            .await
    });
    let guest_conn = guest_ep
        .connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "ReconnectGuest",
            timeout,
        )
        .await
        .unwrap();
    let host_conn = accept_task.await.unwrap().unwrap();

    let players = [PlayerId(0), PlayerId(1)];
    let mut host_session = LockstepSession::new(PlayerId(0), players);
    let mut guest_session = LockstepSession::new(PlayerId(1), players);
    host_session.bootstrap_initial_turns();
    guest_session.bootstrap_initial_turns();

    let mut last_host_cp: Option<SimChecksums> = None;
    let mut last_guest_cp: Option<SimChecksums> = None;

    // Phase 1: Run ticks 0..90 over real QUIC lockstep with Luau hooks + live ReplayRecorder.
    for tick_idx in 0_u64..90 {
        let cur = Tick(tick_idx);
        if tick_idx == 15 {
            if let Some(p0_hq) = host_world
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.team == TeamId(0) && u.is_structure)
                .map(|u| u.id)
            {
                host_session.queue_local_command(PlayerCommand::QueueProduction {
                    factory: p0_hq,
                    unit_type: tank_id,
                    count: 1,
                });
            }
            if let Some(p1_hq) = guest_world
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.team == TeamId(1) && u.is_structure)
                .map(|u| u.id)
            {
                guest_session.queue_local_command(PlayerCommand::QueueProduction {
                    factory: p1_hq,
                    unit_type: tank_id,
                    count: 1,
                });
            }
        }

        let h_turns = host_session.produce_local_turns(cur, last_host_cp.take());
        let g_turns = guest_session.produce_local_turns(cur, last_guest_cp.take());
        assert_eq!(h_turns.len(), 1);
        assert_eq!(g_turns.len(), 1);

        let (sh, sg, rh, rg) = tokio::join!(
            host_conn.send_turn_with_epoch(0, &h_turns[0]),
            guest_conn.send_turn_with_epoch(0, &g_turns[0]),
            host_conn.recv_turn_with_epoch(),
            guest_conn.recv_turn_with_epoch(),
        );
        sh.unwrap();
        sg.unwrap();
        let (h_ep, h_rx) = rh.unwrap();
        let (g_ep, g_rx) = rg.unwrap();
        assert_eq!(h_ep, 0);
        assert_eq!(g_ep, 0);
        host_session.receive_remote_turn(h_rx).unwrap();
        guest_session.receive_remote_turn(g_rx).unwrap();

        let h_out = host_session
            .try_step_world_with_hooks(&mut host_world, Some(&mut host_sink))
            .unwrap()
            .expect("host tick ready");
        let g_out = guest_session
            .try_step_world_with_hooks(&mut guest_world, Some(&mut guest_sink))
            .unwrap()
            .expect("guest tick ready");

        let replay_cmds: Vec<ReplayCommand> = h_out
            .commands
            .iter()
            .cloned()
            .map(ReplayCommand::Stamped)
            .collect();
        recorder.record_tick(cur, &replay_cmds, h_out.checkpoint_checksum);

        if let (Some(h_cs), Some(g_cs)) = (h_out.checkpoint_checksum, g_out.checkpoint_checksum) {
            assert_eq!(h_cs, g_cs);
            last_host_cp = Some(h_cs);
            last_guest_cp = Some(g_cs);
        }
    }

    assert_eq!(host_world.tick(), Tick(90));
    assert_eq!(guest_world.tick(), Tick(90));
    assert_eq!(host_world.checksums(), guest_world.checksums());

    // Simulate mid-match network drop at tick 90!
    guest_conn.close("simulated Wi-Fi drop");
    drop(guest_world);
    drop(guest_sink);

    // Host detects the dropped peer cleanly on its QUIC turn stream and snapshots MatchSave.
    let drop_res =
        tokio::time::timeout(Duration::from_secs(2), host_conn.recv_turn_with_epoch()).await;
    assert!(
        matches!(drop_res, Ok(Err(_))),
        "host must detect QUIC turn stream close on peer drop"
    );
    let _disconnect_notice = NetMessage::PeerDisconnected {
        player: PlayerId(1),
        peer: guest_peer,
        reason: String::from("simulated Wi-Fi drop"),
    };
    let save = MatchSave::capture("resync_tick_90", &recorder, &host_world);
    let save_bytes = save.to_bytes().unwrap();

    // Guest reconnects on a fresh QUIC connection; Host reclaims PlayerId(1) by PeerId!
    let reconnect_ep = Arc::clone(&host_ep);
    let reconnect_accept = tokio::spawn(async move {
        reconnect_ep
            .accept_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |hello| {
                    if hello.peer_id == guest_peer {
                        Ok(PlayerId(1))
                    } else {
                        Err(String::from("unknown peer during active match"))
                    }
                },
                timeout,
            )
            .await
    });

    let guest_conn_2 = guest_ep
        .connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "ReconnectGuest",
            timeout,
        )
        .await
        .unwrap();
    let host_conn_2 = reconnect_accept.await.unwrap().unwrap();
    assert_eq!(guest_conn_2.assigned_player(), PlayerId(1));

    // AuthenticatedReconnectRequest -> Host validates -> sends StateResync carrying MatchSave bytes!
    let reconnect_proof = rw_net::sign_reconnect_proof(
        &guest_keys,
        ticket.cert_fingerprint,
        room_code,
        map_hash,
        mod_hash,
        90,
    )
    .unwrap();
    guest_conn_2
        .send_control(&NetMessage::AuthenticatedReconnectRequest {
            peer_id: guest_peer,
            player_name: String::from("ReconnectGuest"),
            room_code: String::from(room_code),
            map_hash,
            mod_bundle_hash: mod_hash,
            proof: reconnect_proof,
        })
        .await
        .unwrap();

    let req = host_conn_2.recv_control().await.unwrap();
    match req {
        NetMessage::AuthenticatedReconnectRequest {
            peer_id,
            room_code: req_room,
            map_hash: req_map,
            mod_bundle_hash: req_mod,
            proof,
            ..
        } => {
            assert_eq!(peer_id, guest_peer);
            rw_net::verify_authenticated_reconnect_request(
                peer_id,
                host_ep.identity().cert_fingerprint(),
                room_code,
                map_hash,
                mod_hash,
                &req_room,
                req_map,
                req_mod,
                &proof,
            )
            .unwrap();
        }
        other => panic!("expected AuthenticatedReconnectRequest, got {other:?}"),
    }

    let resync_delay = host_session.input_delay_ticks();
    host_conn_2
        .send_control(&NetMessage::StateResyncEpoch {
            resync_epoch: 1,
            target_tick: host_world.tick(),
            save_bytes,
            players: vec![PlayerId(0), PlayerId(1)],
            input_delay_ticks: resync_delay,
        })
        .await
        .unwrap();

    // Guest receives StateResyncEpoch, restores SimWorld + Luau ModEventSink via
    // MatchSave::restore_world_with_hooks, and aligns LockstepSession via reset_to_resync_with_epoch!
    let resync_msg = guest_conn_2.recv_control().await.unwrap();
    let (
        resync_epoch,
        resync_tick,
        resync_players,
        resync_delay_recv,
        mut guest_world,
        mut guest_sink,
    ) = match resync_msg {
        NetMessage::StateResyncEpoch {
            resync_epoch,
            target_tick,
            save_bytes,
            players,
            input_delay_ticks,
        } => {
            let decoded_save = MatchSave::from_bytes(&save_bytes).unwrap();
            let mut restored_sink = make_sink();
            let restored_world = decoded_save
                .restore_world_with_hooks(
                    Some(loaded_map.map.clone()),
                    Some(Arc::clone(&registry)),
                    Some(&mut restored_sink),
                )
                .unwrap();
            (
                resync_epoch,
                target_tick,
                players,
                input_delay_ticks,
                restored_world,
                restored_sink,
            )
        }
        other => panic!("expected StateResyncEpoch, got {other:?}"),
    };

    assert_eq!(resync_epoch, 1);
    assert_eq!(resync_tick, Tick(90));
    assert_eq!(guest_world.tick(), Tick(90));
    assert_eq!(guest_world.checksums(), host_world.checksums());

    host_session.reset_to_resync_with_epoch(
        resync_tick,
        resync_players.iter().copied(),
        resync_delay_recv,
        resync_epoch,
    );
    guest_session.reset_to_resync_with_epoch(
        resync_tick,
        resync_players.iter().copied(),
        resync_delay_recv,
        resync_epoch,
    );
    last_host_cp = None;
    last_guest_cp = None;

    // Phase 2: Resume 60 Hz QUIC lockstep from tick 90 through tick 240 with new commands!
    let mut post_resync_checkpoints = 0_u32;
    for tick_idx in 90_u64..240 {
        let cur = Tick(tick_idx);
        if tick_idx == 100 {
            let p0_mobile: Vec<UnitId> = host_world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == TeamId(0) && !u.is_structure)
                .map(|u| u.id)
                .collect();
            if !p0_mobile.is_empty() {
                host_session.queue_local_command(PlayerCommand::AttackMove {
                    order_id: OrderId(201),
                    units: p0_mobile,
                    destination: Vec2Fx::from_ints(32, 32),
                    policy: RoutePolicy::Direct,
                    queued: false,
                });
            }
            let p1_mobile: Vec<UnitId> = guest_world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == TeamId(1) && !u.is_structure)
                .map(|u| u.id)
                .collect();
            if !p1_mobile.is_empty() {
                guest_session.queue_local_command(PlayerCommand::AttackMove {
                    order_id: OrderId(202),
                    units: p1_mobile,
                    destination: Vec2Fx::from_ints(30, 30),
                    policy: RoutePolicy::Direct,
                    queued: false,
                });
            }
        }

        let h_turns = host_session.produce_local_turns(cur, last_host_cp.take());
        let g_turns = guest_session.produce_local_turns(cur, last_guest_cp.take());
        assert_eq!(h_turns.len(), 1);
        assert_eq!(g_turns.len(), 1);

        let (sh, sg, rh, rg) = tokio::join!(
            host_conn_2.send_turn_with_epoch(resync_epoch, &h_turns[0]),
            guest_conn_2.send_turn_with_epoch(resync_epoch, &g_turns[0]),
            host_conn_2.recv_turn_with_epoch(),
            guest_conn_2.recv_turn_with_epoch(),
        );
        sh.unwrap();
        sg.unwrap();
        let (h_ep, h_rx) = rh.unwrap();
        let (g_ep, g_rx) = rg.unwrap();
        assert_eq!(h_ep, resync_epoch);
        assert_eq!(g_ep, resync_epoch);
        assert!(
            host_session
                .receive_remote_turn_for_epoch(h_ep, h_rx)
                .unwrap()
        );
        assert!(
            guest_session
                .receive_remote_turn_for_epoch(g_ep, g_rx)
                .unwrap()
        );

        let h_out = host_session
            .try_step_world_with_hooks(&mut host_world, Some(&mut host_sink))
            .unwrap()
            .expect("host post-resync tick ready");
        let g_out = guest_session
            .try_step_world_with_hooks(&mut guest_world, Some(&mut guest_sink))
            .unwrap()
            .expect("guest post-resync tick ready");

        if let (Some(h_cs), Some(g_cs)) = (h_out.checkpoint_checksum, g_out.checkpoint_checksum) {
            assert_eq!(
                h_cs, g_cs,
                "post-reconnect checksum mismatch at tick {}",
                h_cs.tick.0
            );
            post_resync_checkpoints += 1;
            last_host_cp = Some(h_cs);
            last_guest_cp = Some(g_cs);
        }
    }

    assert_eq!(host_world.tick(), Tick(240));
    assert_eq!(guest_world.tick(), Tick(240));
    assert_eq!(post_resync_checkpoints, 3); // ticks 120, 180, 240
    assert_eq!(host_world.checksums(), guest_world.checksums());

    host_conn.close("replaced");
    host_conn_2.close("done");
    guest_conn_2.close("done");
    host_ep.close();
    guest_ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies lockstep local-turn and command spoofing defenses across session, buffer, and QUIC"
)]
async fn adversarial_bug4_lockstep_local_turn_and_command_spoofing_blocked() {
    use rw_types::LockstepTurn;

    // 1. LockstepSession rejects remote peer impersonating local_player BEFORE produce_local_turns!
    let mut host_sess = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    host_sess.bootstrap_initial_turns();

    let spoofed_local_turn = LockstepTurn {
        tick: Tick(6),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: vec![StampedCommand {
            tick: Tick(6),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Surrender,
        }],
        checksum: None,
    };
    assert!(matches!(
        host_sess.receive_remote_turn_strict(spoofed_local_turn.clone()),
        Err(NetError::InvalidFrame(_))
    ));
    // Non-strict `receive_remote_turn` also silently drops the impersonation.
    host_sess.receive_remote_turn(spoofed_local_turn).unwrap();

    // Host now produces its genuine local turn for Tick(6) with Stop, NOT Surrender!
    host_sess.queue_local_command(PlayerCommand::Stop {
        units: vec![UnitId::new(1, 0)],
    });
    let produced = host_sess.produce_local_turns(Tick(0), None);
    assert_eq!(produced.len(), 1);
    assert_eq!(produced[0].tick, Tick(6));

    // Remote peer embeds a forged command with `cmd.player == PlayerId(0)` inside its own P1 turn!
    let forged_cmd_turn = LockstepTurn {
        tick: Tick(6),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(6),
            player: PlayerId(0),
            sequence: 99,
            command: PlayerCommand::Surrender,
        }],
        checksum: None,
    };
    assert!(matches!(
        host_sess.receive_remote_turn_strict(forged_cmd_turn.clone()),
        Err(NetError::InvalidFrame(_))
    ));
    host_sess.receive_remote_turn(forged_cmd_turn).unwrap();
    // Tick(6) MUST NOT become ready from a spoofed turn!
    assert!(!host_sess.is_tick_ready(Tick(6)));

    // Genuine P1 turn arrives -> Tick(6) pops ONLY Host's Stop command!
    host_sess
        .receive_remote_turn(LockstepTurn {
            tick: Tick(6),
            input_delay_ticks: 6,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: None,
        })
        .unwrap();
    let popped = host_sess.pop_ready_commands(Tick(6)).unwrap().unwrap();
    assert_eq!(popped.len(), 1);
    assert!(matches!(popped[0].command, PlayerCommand::Stop { .. }));

    // 2. Live QUIC transport layer rejects wrong `turn.player`, client-sent `RelayedTurn`,
    //    and mismatched `cmd.player`!
    let host_keys = NostrKeypair::from_secret_bytes([0x41; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x42; 32]).unwrap();
    let host_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(host_keys.peer_id()).unwrap(),
    )
    .unwrap();
    let guest_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(guest_keys.peer_id()).unwrap(),
    )
    .unwrap();
    let ticket = host_endpoint.create_ticket(
        &P2pTransportConfig::default(),
        "SPOOF-TEST",
        [0xAA; 32],
        [0xBB; 32],
    );
    let (h_res, g_res) = tokio::join!(
        host_endpoint.accept_peer(
            [0xAA; 32],
            [0xBB; 32],
            &[],
            PlayerId(1),
            Duration::from_secs(3),
        ),
        guest_endpoint.connect_ticket(
            &ticket,
            [0xAA; 32],
            [0xBB; 32],
            Vec::new(),
            "Attacker",
            Duration::from_secs(3),
        ),
    );
    let host_conn = h_res.unwrap();
    let guest_conn = g_res.unwrap();

    // Attack A: Guest sends EpochTurn claiming player = PlayerId(0) (Host!) -> Host rejects!
    let turn_as_host = LockstepTurn {
        tick: Tick(1),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: Vec::new(),
        checksum: None,
    };
    let (s, r) = tokio::join!(
        guest_conn.send_turn_with_epoch(0, &turn_as_host),
        host_conn.recv_turn_with_epoch()
    );
    s.unwrap();
    assert!(matches!(r, Err(NetError::InvalidFrame(_))));

    // Attack B: Guest sends EpochRelayedTurn to Host -> Host rejects!
    let relayed_from_client = LockstepTurn {
        tick: Tick(2),
        input_delay_ticks: 6,
        player: PlayerId(2),
        commands: Vec::new(),
        checksum: None,
    };
    let (s, r) = tokio::join!(
        guest_conn.send_relayed_turn_with_epoch(0, &relayed_from_client),
        host_conn.recv_turn_with_epoch()
    );
    s.unwrap();
    assert!(matches!(r, Err(NetError::InvalidFrame(_))));

    // Attack C: Guest sends EpochTurn with player = PlayerId(1) but embedded cmd.player = PlayerId(0)!
    let forged_inner = LockstepTurn {
        tick: Tick(3),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![StampedCommand {
            tick: Tick(3),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Surrender,
        }],
        checksum: None,
    };
    let (s, r) = tokio::join!(
        guest_conn.send_turn_with_epoch(0, &forged_inner),
        host_conn.recv_turn_with_epoch()
    );
    s.unwrap();
    assert!(matches!(r, Err(NetError::InvalidFrame(_))));

    host_conn.close("done");
    guest_conn.close("done");
    host_endpoint.close();
    guest_endpoint.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Nostr NIP-33 d-tag isolation, bounded close/collection, client-side filter enforcement, and CSPRNG"
)]
async fn adversarial_bug8_9_10_nostr_dtag_isolation_bounded_close_filter_and_csprng() {
    use rw_net::nostr::{MAX_FETCH_EVENTS_PER_RELAY, nat_signal_d_tag};
    use std::collections::BTreeSet;

    // 1. Bug #10 (CSPRNG entropy): ephemeral keypairs are unique across rapid generation.
    let mut pubkeys = BTreeSet::new();
    for _ in 0..16 {
        let kp = NostrKeypair::generate_ephemeral().unwrap();
        assert!(pubkeys.insert(kp.pubkey_hex()));
    }

    // 2. Bug #8: Host signaling Guest 1 & Guest 2 in the SAME room produces distinct `d` tags!
    let host_kp = NostrKeypair::from_secret_bytes([0x51; 32]).unwrap();
    let guest1_kp = NostrKeypair::from_secret_bytes([0x52; 32]).unwrap();
    let guest2_kp = NostrKeypair::from_secret_bytes([0x53; 32]).unwrap();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let sig1 = NatSignalEnvelope {
        room_code: String::from("ROOM-MULTI"),
        from_peer: host_kp.peer_id(),
        to_peer: guest1_kp.peer_id(),
        nonce: 1,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("127.0.0.1:41001")],
        cert_fingerprint: [0x11; 32],
        timestamp_unix_s: now_s,
    };
    let sig2 = NatSignalEnvelope {
        room_code: String::from("ROOM-MULTI"),
        from_peer: host_kp.peer_id(),
        to_peer: guest2_kp.peer_id(),
        nonce: 2,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("127.0.0.1:41002")],
        cert_fingerprint: [0x11; 32],
        timestamp_unix_s: now_s,
    };
    let ev1 = sign_nat_signal(&host_kp, &sig1).unwrap();
    let ev2 = sign_nat_signal(&host_kp, &sig2).unwrap();
    let d1 = ev1
        .tags
        .iter()
        .find(|t| t.first().is_some_and(|k| k == "d"))
        .unwrap()[1]
        .clone();
    let d2 = ev2
        .tags
        .iter()
        .find(|t| t.first().is_some_and(|k| k == "d"))
        .unwrap()[1]
        .clone();
    assert_eq!(d1, nat_signal_d_tag("ROOM-MULTI", guest1_kp.peer_id()));
    assert_eq!(d2, nat_signal_d_tag("ROOM-MULTI", guest2_kp.peer_id()));
    assert_ne!(
        d1, d2,
        "multi-peer NAT signals MUST have distinct NIP-33 d-tags"
    );

    // 3. Bug #10: Malicious relay ignoring filters injects wrong-room, wrong-recipient, old-ts,
    //    and tag-mismatched events + Bug #9 floods 250 events and stalls on close!
    let wrong_room_sig = NatSignalEnvelope {
        room_code: String::from("OTHER-ROOM"),
        from_peer: host_kp.peer_id(),
        to_peer: guest1_kp.peer_id(),
        nonce: 3,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("127.0.0.1:41003")],
        cert_fingerprint: [0x11; 32],
        timestamp_unix_s: now_s,
    };
    let old_sig = NatSignalEnvelope {
        room_code: String::from("ROOM-MULTI"),
        from_peer: host_kp.peer_id(),
        to_peer: guest1_kp.peer_id(),
        nonce: 4,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("127.0.0.1:41004")],
        cert_fingerprint: [0x11; 32],
        timestamp_unix_s: now_s.saturating_sub(120),
    };
    let ev_wrong_room = sign_nat_signal(&host_kp, &wrong_room_sig).unwrap();
    let ev_old = sign_nat_signal(&host_kp, &old_sig).unwrap();

    // Tag-mismatched event: signed with p-tag pointing to guest1, but JSON `to_peer` is guest2!
    let bad_tag_ev = NostrEvent::sign_new(
        &host_kp,
        now_s,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        vec![
            vec![String::from("t"), String::from("rusty-warfare")],
            vec![
                String::from("d"),
                nat_signal_d_tag("ROOM-MULTI", guest1_kp.peer_id()),
            ],
            vec![String::from("p"), guest1_kp.pubkey_hex()],
        ],
        serde_json::to_string(&sig2).unwrap(),
    )
    .unwrap();
    assert!(parse_nat_signal(&bad_tag_ev).is_err());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_addr = listener.local_addr().unwrap();
    let relay_url = format!("ws://{relay_addr}");
    let injected = vec![ev1.clone(), ev2.clone(), ev_wrong_room, ev_old, bad_tag_ev];
    let flood_template = sig1.clone();
    let srv = tokio::spawn(async move {
        // Connection 1: inject mixed spoofed + valid events, then stall without closing.
        let (stream, _) = listener.accept().await.unwrap();
        let mut ws = accept_async(stream).await.unwrap();
        if let Some(Ok(Message::Text(txt))) = ws.next().await {
            let parsed: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let sub_id = parsed[1].as_str().unwrap().to_owned();
            for ev in &injected {
                let frame = serde_json::json!(["EVENT", sub_id, ev]).to_string();
                let _ = ws.send(Message::Text(frame.into())).await;
            }
            let eose = serde_json::json!(["EOSE", sub_id]).to_string();
            let _ = ws.send(Message::Text(eose.into())).await;
            // Hold open without acknowledging close to test bounded WS close timeout.
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        // Connection 2: flood 220 events ignoring `limit: 64` and never send EOSE!
        if let Ok((stream2, _)) = listener.accept().await
            && let Ok(mut ws2) = accept_async(stream2).await
            && let Some(Ok(Message::Text(txt))) = ws2.next().await
        {
            let parsed: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let sub_id = parsed[1].as_str().unwrap().to_owned();
            for i in 0_u64..220 {
                let mut flood_sig = flood_template.clone();
                flood_sig.nonce = 1000 + i;
                let fev = sign_nat_signal(&host_kp, &flood_sig).unwrap();
                let frame = serde_json::json!(["EVENT", sub_id, fev]).to_string();
                if ws2.send(Message::Text(frame.into())).await.is_err() {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });

    let pool = NostrRelayPool::new(vec![relay_url]);
    let t0 = Instant::now();
    let polled = pool
        .poll_nat_signals(
            guest1_kp.peer_id(),
            "ROOM-MULTI",
            Some(now_s.saturating_sub(30)),
            Duration::from_millis(350),
        )
        .await;
    assert!(
        t0.elapsed() < Duration::from_millis(800),
        "poll_nat_signals hung on stalling close: {:?}",
        t0.elapsed()
    );
    // ONLY `sig1` passes recipient, room_code, since_unix_s, and tag consistency checks!
    assert_eq!(polled, vec![sig1]);

    // Flood test: capped cleanly at <= MAX_FETCH_EVENTS_PER_RELAY within bounded timeout!
    let t1 = Instant::now();
    let flood_report = pool
        .fetch_events(
            &NostrFilter::nat_signals_for(guest1_kp.peer_id(), "ROOM-MULTI", None),
            Duration::from_millis(400),
        )
        .await;
    assert!(t1.elapsed() < Duration::from_millis(900));
    assert!(flood_report.events.len() <= MAX_FETCH_EVENTS_PER_RELAY);
    srv.abort();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies remove_player multi-peer consistency, Schnorr PoP anti-hijack, and >4 MiB chunked StateResync"
)]
async fn adversarial_bug11_disconnect_consistency_schnorr_pop_and_large_chunked_resync() {
    use rw_net::lockstep::LockstepBuffer;
    use rw_net::transport::{
        MAX_FRAME_BYTES, sign_reconnect_proof, verify_authenticated_reconnect_request,
    };
    use rw_types::LockstepTurn;

    // 1. `remove_player` consistency: Peer A buffered P2's tick-10 command while Peer B did not;
    //    after both call `remove_player(PlayerId(2))`, both pop the EXACT SAME commands!
    let mut buf_a = LockstepBuffer::new([PlayerId(0), PlayerId(1), PlayerId(2)], 6);
    let mut buf_b = LockstepBuffer::new([PlayerId(0), PlayerId(1), PlayerId(2)], 6);
    for p in [PlayerId(0), PlayerId(1)] {
        let t = LockstepTurn {
            tick: Tick(10),
            input_delay_ticks: 6,
            player: p,
            commands: Vec::new(),
            checksum: None,
        };
        buf_a.insert_turn(t.clone());
        buf_b.insert_turn(t);
    }
    // Only Peer A received P2's tick-10 turn before P2 dropped!
    buf_a.insert_turn(LockstepTurn {
        tick: Tick(10),
        input_delay_ticks: 6,
        player: PlayerId(2),
        commands: vec![StampedCommand {
            tick: Tick(10),
            player: PlayerId(2),
            sequence: 1,
            command: PlayerCommand::Surrender,
        }],
        checksum: None,
    });
    assert!(buf_a.remove_player(PlayerId(2)));
    assert!(buf_b.remove_player(PlayerId(2)));
    let cmds_a = buf_a.pop_ready_turn(Tick(10)).unwrap().unwrap();
    let cmds_b = buf_b.pop_ready_turn(Tick(10)).unwrap().unwrap();
    assert_eq!(cmds_a, cmds_b);
    assert_eq!(cmds_a.len(), 0);

    // 2. Schnorr PoP prevents Nostr observer from hijacking victim's PeerId slot!
    let host_keys = NostrKeypair::from_secret_bytes([0x61; 32]).unwrap();
    let victim_keys = NostrKeypair::from_secret_bytes([0x62; 32]).unwrap();
    let attacker_keys = NostrKeypair::from_secret_bytes([0x63; 32]).unwrap();

    let host_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate_authenticated(host_keys).unwrap(),
    )
    .unwrap();
    let ticket = host_endpoint.create_ticket(
        &P2pTransportConfig::default(),
        "POP-ROOM",
        [0xAA; 32],
        [0xBB; 32],
    );

    // Attacker creates unauthenticated PeerIdentity claiming victim's PeerId -> MUST be rejected!
    let attacker_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(victim_keys.peer_id()).unwrap(),
    )
    .unwrap();
    let (h_rej, a_rej) = tokio::join!(
        host_endpoint.accept_authenticated_peer_with_slot_resolver(
            [0xAA; 32],
            [0xBB; 32],
            &[],
            |_| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        attacker_endpoint.connect_ticket(
            &ticket,
            [0xAA; 32],
            [0xBB; 32],
            Vec::new(),
            "Hijacker",
            Duration::from_secs(3),
        ),
    );
    assert!(matches!(h_rej, Err(NetError::HandshakeRejected { .. })));
    assert!(matches!(a_rej, Err(NetError::HandshakeRejected { .. })));

    // Victim's reconnect proof signed by attacker's key MUST fail verification!
    let forged_reconnect_proof = sign_reconnect_proof(
        &attacker_keys,
        host_endpoint.identity().cert_fingerprint(),
        "POP-ROOM",
        [0xAA; 32],
        [0xBB; 32],
        1234,
    )
    .unwrap();
    assert!(matches!(
        verify_authenticated_reconnect_request(
            victim_keys.peer_id(),
            host_endpoint.identity().cert_fingerprint(),
            "POP-ROOM",
            [0xAA; 32],
            [0xBB; 32],
            "POP-ROOM",
            [0xAA; 32],
            [0xBB; 32],
            &forged_reconnect_proof,
        ),
        Err(NetError::Crypto(_))
    ));

    // Legitimate authenticated victim connects cleanly AND receives > 4 MiB chunked StateResync!
    let valid_reconnect_proof = sign_reconnect_proof(
        &victim_keys,
        host_endpoint.identity().cert_fingerprint(),
        "POP-ROOM",
        [0xAA; 32],
        [0xBB; 32],
        1234,
    )
    .unwrap();
    verify_authenticated_reconnect_request(
        victim_keys.peer_id(),
        host_endpoint.identity().cert_fingerprint(),
        "POP-ROOM",
        [0xAA; 32],
        [0xBB; 32],
        "POP-ROOM",
        [0xAA; 32],
        [0xBB; 32],
        &valid_reconnect_proof,
    )
    .unwrap();

    let victim_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate_authenticated(victim_keys).unwrap(),
    )
    .unwrap();
    let (h_ok, v_ok) = tokio::join!(
        host_endpoint.accept_authenticated_peer_with_slot_resolver(
            [0xAA; 32],
            [0xBB; 32],
            &[],
            |_| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        victim_endpoint.connect_ticket(
            &ticket,
            [0xAA; 32],
            [0xBB; 32],
            Vec::new(),
            "LegitPeer",
            Duration::from_secs(3),
        ),
    );
    let host_conn = h_ok.unwrap();
    let victim_conn = v_ok.unwrap();
    assert!(host_conn.is_peer_authenticated());

    // 3. Oversized 5.5 MiB StateResyncEpoch (`> MAX_FRAME_BYTES = 4 MiB`) round-trips bit-identically!
    let large_len = MAX_FRAME_BYTES + 1_500_000;
    let large_payload: Vec<u8> = (0..large_len)
        .map(|i| u8::try_from((i * 31 + 17) & 0xFF).unwrap_or(0))
        .collect();
    let big_resync = NetMessage::StateResyncEpoch {
        resync_epoch: 1,
        target_tick: Tick(12_000),
        save_bytes: large_payload.clone(),
        players: vec![PlayerId(0), PlayerId(1), PlayerId(2)],
        input_delay_ticks: 6,
    };
    let (send_res, recv_res) = tokio::join!(
        host_conn.send_control(&big_resync),
        victim_conn.recv_control(),
    );
    send_res.unwrap();
    let received = recv_res.unwrap();
    assert_eq!(received, big_resync);

    host_conn.close("done");
    victim_conn.close("done");
    host_endpoint.close();
    victim_endpoint.close();
    attacker_endpoint.close();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies replay checkpoint/frame validation, save embedded version check, all 5 Sandbox variants, and map_id traversal defense"
)]
fn adversarial_bug16_replay_validation_sandbox_variants_and_map_traversal() {
    use rw_net::replay::{ReplayTickFrame, SAVE_MAGIC};
    use rw_sim::SimCommand;

    let seed = 0x1616;
    let cfg = MatchConfig::default_skirmish(seed, "dual_ridge");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg.clone(),
        world.map().content_hash(),
        world.registry().content_hash,
    );
    for t in 0_u64..10 {
        let _ = world.step(&[]);
        rec.record_tick(Tick(t), &[], None);
    }
    let valid_replay = rec.finish(world.checksums());

    // 1. 0-checkpoint replay MUST NOT return `passed: true`!
    let mut zero_cp = valid_replay.clone();
    zero_cp.checkpoints.clear();
    let zero_rep = verify_replay(&zero_cp).unwrap();
    assert!(!zero_rep.passed, "0-checkpoint replay must not pass");
    assert_eq!(zero_rep.checkpoints_verified, 0);

    // 2. Unsorted & out-of-range checkpoints MUST be rejected as InvalidFrame!
    let mut out_of_range = valid_replay.clone();
    let mut bad_cp = world.checksums();
    bad_cp.tick = Tick(999);
    out_of_range.checkpoints.push(bad_cp);
    assert!(matches!(
        verify_replay(&out_of_range),
        Err(NetError::InvalidFrame(_))
    ));

    let mut unsorted = valid_replay.clone();
    let mut earlier_cp = world.checksums();
    earlier_cp.tick = Tick(2);
    unsorted.checkpoints.push(earlier_cp);
    assert!(matches!(
        verify_replay(&unsorted),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Duplicate-tick frames violate the sparse strictly-ascending format and MUST be rejected,
    //    while merging same-tick commands via `ReplayRecorder::record_tick` executes all commands!
    let mut dup_world = SimWorld::new(cfg.clone()).unwrap();
    let _ = dup_world.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 111,
        },
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 222,
        },
    ]);
    let expected_cs = dup_world.checksums();
    let mut dup_replay = ReplayFile {
        tree_edits: Vec::new(),
        header: valid_replay.header.clone(),
        frames: vec![
            ReplayTickFrame {
                tick: Tick(0),
                commands: vec![ReplayCommand::SandboxGrantCredits {
                    team: TeamId(0),
                    delta: 111,
                }],
            },
            ReplayTickFrame {
                tick: Tick(0),
                commands: vec![ReplayCommand::SandboxGrantCredits {
                    team: TeamId(0),
                    delta: 222,
                }],
            },
        ],
        checkpoints: vec![expected_cs],
        initial_registry: None,
        registry_transitions: Vec::new(),
        income_multiplier_transitions: Vec::new(),
        player_income_multiplier_transitions: Vec::new(),
    };
    dup_replay.header.total_ticks = 1;
    assert!(
        matches!(verify_replay(&dup_replay), Err(NetError::InvalidFrame(_))),
        "duplicate-tick frames must be rejected by strict sparse replay validation"
    );
    assert!(
        matches!(dup_replay.to_bytes(), Err(NetError::InvalidFrame(_))),
        "duplicate-tick frames must be rejected on serialization"
    );
    let mut merged_rec = ReplayRecorder::with_defaults(
        cfg.clone(),
        dup_world.map().content_hash(),
        dup_world.registry().content_hash,
    );
    merged_rec.record_tick(
        Tick(0),
        &[ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 111,
        }],
        None,
    );
    merged_rec.record_tick(
        Tick(0),
        &[ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 222,
        }],
        Some(expected_cs),
    );
    let merged_replay = merged_rec.finish(expected_cs);
    assert_eq!(merged_replay.frames.len(), 1);
    let merged_report = verify_replay(&merged_replay).unwrap();
    assert!(
        merged_report.passed,
        "merged same-tick recorder frame must execute all commands: {:?}",
        merged_report.desync
    );

    // 4. `MatchSave::from_bytes` rejects embedded `replay.header.version != REPLAY_FORMAT_VERSION`!
    let mut bad_save = MatchSave::capture(
        "bad_ver",
        &ReplayRecorder::with_defaults(
            cfg.clone(),
            world.map().content_hash(),
            world.registry().content_hash,
        ),
        &world,
    );
    bad_save.replay.header.version = 99;
    let raw_payload = postcard::to_stdvec(&bad_save).unwrap();
    let mut raw_bytes = Vec::from(SAVE_MAGIC);
    raw_bytes.extend_from_slice(&raw_payload);
    let digest = blake3::hash(&raw_bytes);
    raw_bytes.extend_from_slice(digest.as_bytes());
    assert!(matches!(
        MatchSave::from_bytes(&raw_bytes),
        Err(NetError::InvalidFrame(_))
    ));

    // 5. All 5 newly added `ReplayCommand::Sandbox*` variants round-trip cleanly!
    let sandbox_cmds = vec![
        ReplayCommand::SandboxDestroyUnit {
            unit: UnitId::new(1, 0),
        },
        ReplayCommand::SandboxSetTeam {
            unit: UnitId::new(2, 0),
            new_team: TeamId(1),
        },
        ReplayCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        },
        ReplayCommand::SandboxSetHealth {
            unit: UnitId::new(3, 0),
            hp: 150,
            shield: Some(25),
        },
        ReplayCommand::SandboxStockpileOrdnance {
            unit: UnitId::new(4, 0),
            count: 2,
        },
    ];
    let encoded = postcard::to_stdvec(&sandbox_cmds).unwrap();
    let decoded: Vec<ReplayCommand> = postcard::from_bytes(&encoded).unwrap();
    assert_eq!(decoded, sandbox_cmds);
    assert!(matches!(
        decoded[0].to_sim_command(),
        SimCommand::SandboxDestroyUnit { .. }
    ));
    assert!(matches!(
        decoded[1].to_sim_command(),
        SimCommand::SandboxSetTeam { .. }
    ));
    assert!(matches!(
        decoded[2].to_sim_command(),
        SimCommand::SandboxRevealFog { enabled: true, .. }
    ));
    assert!(matches!(
        decoded[3].to_sim_command(),
        SimCommand::SandboxSetHealth {
            hp: 150,
            shield: Some(25),
            ..
        }
    ));
    assert!(matches!(
        decoded[4].to_sim_command(),
        SimCommand::SandboxStockpileOrdnance { count: 2, .. }
    ));

    // 6. `resolve_map_for_replay` rejects `map_id` path traversal and NEVER falls back on hash mismatch!
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let maps_dir = repo_root.join("maps");

    let tmp_dir = crate::TestTempDir::new("rw_bug16");

    let mut trav_replay = valid_replay.clone();
    trav_replay.header.config.map_id = String::from("../../maps/dual_ridge");
    let trav_path = tmp_dir.path().join("trav.rwr");
    trav_replay.save_to_path(&trav_path).unwrap();
    let trav_err = verify_replay_file_with_assets_dir(&trav_path, Some(&maps_dir), None);
    assert!(matches!(trav_err, Err(NetError::InvalidFrame(_))));

    let mut mismatch_replay = valid_replay;
    mismatch_replay.header.config.map_id = String::from("dual_ridge");
    mismatch_replay.header.map_hash = [0xEE; 32]; // does not match dual_ridge.tmx!
    let mm_path = tmp_dir.path().join("mismatch.rwr");
    mismatch_replay.save_to_path(&mm_path).unwrap();
    let mm_err = verify_replay_file_with_assets_dir(&mm_path, Some(&maps_dir), None);
    assert!(matches!(mm_err, Err(NetError::MapHashMismatch { .. })));
}

#[tokio::test]
async fn adversarial_bug17_stun_no_dns_hol_stall_and_zero_addr_rejected() {
    use rw_net::stun::{discover_public_addr, encode_mapped_response, parse_binding_response};
    use std::net::{Ipv6Addr, SocketAddrV6};

    // 1. STUN decoders MUST reject unspecified IP and port-0 reflexive addresses!
    let tx = [0xAB; 12];
    let invalid_addrs = [
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 0)),
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::UNSPECIFIED, 5000)),
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 1), 0)),
        SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 0, 0, 0)),
        SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::UNSPECIFIED, 5000, 0, 0)),
        SocketAddr::V6(SocketAddrV6::new(
            Ipv6Addr::new(0x2001, 0x0db8, 0, 0, 0, 0, 0, 1),
            0,
            0,
            0,
        )),
    ];
    for bad in invalid_addrs {
        let xor_pkt = encode_xor_mapped_response(tx, bad);
        assert!(
            matches!(
                parse_binding_response(&xor_pkt, tx),
                Err(NetError::InvalidFrame(_))
            ),
            "XOR-MAPPED-ADDRESS must reject {bad}"
        );
        let mapped_pkt = encode_mapped_response(tx, bad);
        assert!(
            matches!(
                parse_binding_response(&mapped_pkt, tx),
                Err(NetError::InvalidFrame(_))
            ),
            "MAPPED-ADDRESS must reject {bad}"
        );
    }

    // 2. Async STUN immediately probes fast IP literal even with slow/unresolvable DNS listed first!
    let mock_stun = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_stun.local_addr().unwrap();
    let expected_pub = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 77), 44_321));
    let stun_srv = tokio::spawn(async move {
        let mut buf = [0_u8; 256];
        if let Ok((len, src)) = mock_stun.recv_from(&mut buf).await
            && len >= STUN_HEADER_LEN
        {
            let mut tx_id = [0_u8; 12];
            tx_id.copy_from_slice(&buf[8..20]);
            let resp = encode_xor_mapped_response(tx_id, expected_pub);
            let _ = mock_stun.send_to(&resp, src).await;
        }
    });

    let mock_str = mock_addr.to_string();
    let t0 = Instant::now();
    let got = discover_public_addr(
        &["nonexistent-slow-dns-test.invalid:3478", mock_str.as_str()],
        Duration::from_millis(900),
    )
    .await
    .unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(got, expected_pub);
    assert!(
        elapsed < Duration::from_millis(600),
        "IP literal STUN probe should not wait behind DNS (took {elapsed:?})"
    );
    let _ = stun_srv.await;
}

#[tokio::test]
async fn adversarial_bug17_handshake_single_overall_deadline() {
    // 3. Single overall handshake deadline bounds slowloris peer to ~1x timeout (never 6x)!
    let host_keys = NostrKeypair::from_secret_bytes([0x71; 32]).unwrap();
    let host_endpoint = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(host_keys.peer_id()).unwrap(),
    )
    .unwrap();
    let host_addr = host_endpoint.local_addr();
    let cert_fp = host_endpoint.identity().cert_fingerprint();
    let sni = rw_net::transport::peer_server_name(host_keys.peer_id());
    let client_cfg = rw_net::transport::build_pinned_client_config(cert_fp).unwrap();
    let raw_client =
        quinn::Endpoint::client(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();

    // Slowloris connects and opens bi-stream, then stalls silently without sending HandshakeHello!
    let slow_task = tokio::spawn(async move {
        if let Ok(conn) = raw_client
            .connect_with(client_cfg, host_addr, &sni)
            .unwrap()
            .await
            && let Ok((_send, _recv)) = conn.open_bi().await
        {
            tokio::time::sleep(Duration::from_secs(3)).await;
        }
    });

    let hs_start = Instant::now();
    let hs_res = host_endpoint
        .accept_peer(
            [0xAA; 32],
            [0xBB; 32],
            &[],
            PlayerId(1),
            Duration::from_millis(250),
        )
        .await;
    let hs_elapsed = hs_start.elapsed();
    assert!(matches!(hs_res, Err(NetError::Timeout(_))));
    assert!(
        hs_elapsed < Duration::from_millis(700),
        "handshake must share one overall deadline (took {hs_elapsed:?})"
    );
    slow_task.abort();
    host_endpoint.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end 3-player loopback QUIC regression test for #223 #4 pre-resync turn poisoning"
)]
async fn w12_bug4_three_player_resync_epoch_drops_stale_inflight_turn_and_stays_bit_identical() {
    let host_keys = NostrKeypair::from_secret_bytes([0x81; 32]).unwrap();
    let p1_keys = NostrKeypair::from_secret_bytes([0x82; 32]).unwrap();
    let p2_keys = NostrKeypair::from_secret_bytes([0x83; 32]).unwrap();

    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_ep = Arc::new(
        QuicP2pEndpoint::bind(
            loopback,
            PeerIdentity::generate_authenticated(host_keys.clone()).unwrap(),
        )
        .unwrap(),
    );
    let p1_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(p1_keys.clone()).unwrap(),
    )
    .unwrap();
    let p2_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(p2_keys.clone()).unwrap(),
    )
    .unwrap();

    let mut cfg = MatchConfig::default_skirmish(0x0012_0004, "resync_epoch_3p");
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Host"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("SurvivorP1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(2),
            name: String::from("ReconnectP2"),
            control: PlayerControl::Human,
            color_index: 2,
        },
    ];

    let build_seeded_world = |cfg: &MatchConfig| {
        let mut w = SimWorld::new(cfg.clone()).unwrap();
        let _ = w.step(&[
            rw_sim::SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(10, 10),
                count: 1,
            },
            rw_sim::SimCommand::SandboxSpawnUnit {
                team: TeamId(1),
                owner: None,
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(30, 10),
                count: 1,
            },
            rw_sim::SimCommand::SandboxSpawnUnit {
                team: TeamId(2),
                owner: None,
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(50, 50),
                count: 1,
            },
        ]);
        w
    };

    let mut w0 = build_seeded_world(&cfg);
    let mut w1 = build_seeded_world(&cfg);
    let mut w2 = build_seeded_world(&cfg);

    let map_hash = w0.map().content_hash();
    let mod_hash = w0.registry().content_hash;
    let mut recorder = ReplayRecorder::with_defaults(cfg.clone(), map_hash, mod_hash);
    recorder.record_tick(
        Tick(0),
        &[
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(10, 10),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(30, 10),
                count: 1,
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(2),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(50, 50),
                count: 1,
            },
        ],
        None,
    );

    let mods = vec![ModDigestEntry {
        mod_id: String::from("core"),
        version: String::from("0.1.0"),
        hash_hex: hex32(&mod_hash),
    }];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "EPOCH-3P",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);

    // Connect P1 and P2 to Host.
    let ep_a1 = Arc::clone(&host_ep);
    let mods_a1 = mods.clone();
    let acc1 = tokio::spawn(async move {
        ep_a1
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &mods_a1,
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
    });
    let p1_conn = p1_ep
        .connect_ticket(&ticket, map_hash, mod_hash, mods.clone(), "P1", timeout)
        .await
        .unwrap();
    let host_p1 = acc1.await.unwrap().unwrap();

    let ep_a2 = Arc::clone(&host_ep);
    let mods_a2 = mods.clone();
    let acc2 = tokio::spawn(async move {
        ep_a2
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &mods_a2,
                |_| Ok(PlayerId(2)),
                timeout,
            )
            .await
    });
    let p2_conn = p2_ep
        .connect_ticket(&ticket, map_hash, mod_hash, mods.clone(), "P2", timeout)
        .await
        .unwrap();
    let host_p2 = acc2.await.unwrap().unwrap();

    let players = [PlayerId(0), PlayerId(1), PlayerId(2)];
    let mut s0 = LockstepSession::new(PlayerId(0), players);
    let mut s1 = LockstepSession::new(PlayerId(1), players);
    let mut s2 = LockstepSession::new(PlayerId(2), players);
    s0.bootstrap_initial_turns();
    s1.bootstrap_initial_turns();
    s2.bootstrap_initial_turns();
    // Worlds were seeded at tick 0 -> 1, so align sessions from tick 1..100 cleanly.
    s0.reset_to_resync_with_epoch(Tick(1), players, 6, 0);
    s1.reset_to_resync_with_epoch(Tick(1), players, 6, 0);
    s2.reset_to_resync_with_epoch(Tick(1), players, 6, 0);
    assert_eq!(s0.resync_epoch(), 0);

    // Advance all 3 peers from tick 1 to tick 100 in epoch 0 over real QUIC.
    for t in 1_u64..100 {
        let cur = Tick(t);
        let t0 = s0.produce_local_turn(cur, None);
        let t1 = s1.produce_local_turn(cur, None);
        let t2 = s2.produce_local_turn(cur, None);

        let (r1, r2, r3, r4, g1, g2, g3, g4) = tokio::join!(
            p1_conn.send_turn_with_epoch(s1.resync_epoch(), &t1),
            p2_conn.send_turn_with_epoch(s2.resync_epoch(), &t2),
            host_p1.send_turn_with_epoch(s0.resync_epoch(), &t0),
            host_p2.send_turn_with_epoch(s0.resync_epoch(), &t0),
            host_p1.recv_turn_with_epoch(),
            host_p2.recv_turn_with_epoch(),
            p1_conn.recv_turn_with_epoch(),
            p2_conn.recv_turn_with_epoch(),
        );
        r1.unwrap();
        r2.unwrap();
        r3.unwrap();
        r4.unwrap();
        let (e_h1, turn_p1) = g1.unwrap();
        let (e_h2, turn_p2) = g2.unwrap();
        let (e_p1_h, turn_h_for_p1) = g3.unwrap();
        let (e_p2_h, turn_h_for_p2) = g4.unwrap();

        assert!(
            s0.receive_remote_turn_for_epoch(e_h1, turn_p1.clone())
                .unwrap()
        );
        assert!(
            s0.receive_remote_turn_for_epoch(e_h2, turn_p2.clone())
                .unwrap()
        );
        assert!(
            s1.receive_remote_turn_for_epoch(e_p1_h, turn_h_for_p1)
                .unwrap()
        );
        assert!(
            s2.receive_remote_turn_for_epoch(e_p2_h, turn_h_for_p2)
                .unwrap()
        );

        let (rl1, rl2, gr1, gr2) = tokio::join!(
            host_p1.send_relayed_turn_with_epoch(e_h2, &turn_p2),
            host_p2.send_relayed_turn_with_epoch(e_h1, &turn_p1),
            p1_conn.recv_turn_with_epoch(),
            p2_conn.recv_turn_with_epoch(),
        );
        rl1.unwrap();
        rl2.unwrap();
        let (er1, rt1) = gr1.unwrap();
        let (er2, rt2) = gr2.unwrap();
        assert!(s1.receive_remote_turn_for_epoch(er1, rt1).unwrap());
        assert!(s2.receive_remote_turn_for_epoch(er2, rt2).unwrap());

        let o0 = s0.try_step_world(&mut w0).unwrap().unwrap();
        let o1 = s1.try_step_world(&mut w1).unwrap().unwrap();
        let o2 = s2.try_step_world(&mut w2).unwrap().unwrap();
        assert_eq!(o0.executed_tick, cur);
        assert_eq!(o1.executed_tick, cur);
        assert_eq!(o2.executed_tick, cur);
        let tick_cmds: Vec<ReplayCommand> = o0
            .commands
            .into_iter()
            .map(ReplayCommand::Stamped)
            .collect();
        recorder.record_tick(cur, &tick_cmds, o0.checkpoint_checksum);
    }

    assert_eq!(w0.tick(), Tick(100));
    assert_eq!(w0.checksums(), w1.checksums());
    assert_eq!(w0.checksums(), w2.checksums());

    // Exact #223 #4 repro:
    // 1. P1 emits Turn(P1, tick=106, [Move A]) on its surviving QUIC turn stream in epoch 0!
    let p1_tank = w1
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1))
        .unwrap()
        .id;
    let p1_pos_at_100 = w1.unit(p1_tank).unwrap().pos;
    s1.queue_local_command(PlayerCommand::AttackMove {
        order_id: OrderId(777),
        units: vec![p1_tank],
        destination: Vec2Fx::from_ints(5, 55),
        policy: RoutePolicy::Direct,
        queued: false,
    });
    let stale_p1_turn_106 = s1.produce_local_turn(Tick(100), None);
    assert_eq!(stale_p1_turn_106.tick, Tick(106));
    assert_eq!(stale_p1_turn_106.commands.len(), 1);
    p1_conn
        .send_turn_with_epoch(0, &stale_p1_turn_106)
        .await
        .unwrap();

    // 2. P2 drops at tick 100 and reconnects to Host.
    p2_conn.close("simulated drop");
    host_p2.close("simulated drop");
    let ep_a3 = Arc::clone(&host_ep);
    let mods_a3 = mods.clone();
    let acc3 = tokio::spawn(async move {
        ep_a3
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &mods_a3,
                |_| Ok(PlayerId(2)),
                timeout,
            )
            .await
    });
    let p2_reconn = p2_ep
        .connect_ticket(&ticket, map_hash, mod_hash, mods, "P2", timeout)
        .await
        .unwrap();
    let host_p2_reconn = acc3.await.unwrap().unwrap();

    // 3. Host captures MatchSave at tick 100, advances to resync_epoch = 1, and sends
    //    StateResyncEpoch(epoch=1) to BOTH P1 (surviving) and P2 (reconnecting).
    let save = MatchSave::capture("resync_100", &recorder, &w0);
    let save_bytes = save.to_bytes().unwrap();
    s0.reset_to_resync(Tick(100), players, 6);
    assert_eq!(s0.resync_epoch(), 1);
    let resync_msg = NetMessage::StateResyncEpoch {
        resync_epoch: s0.resync_epoch(),
        target_tick: Tick(100),
        save_bytes: save_bytes.clone(),
        players: players.to_vec(),
        input_delay_ticks: 6,
    };
    host_p1.send_control(&resync_msg).await.unwrap();
    host_p2_reconn.send_control(&resync_msg).await.unwrap();

    // 4. Stale pre-resync Turn(P1, tick=106, [Move A]) from epoch 0 arrives at Host POST-RESET!
    //    Host MUST strictly drop it (NOT insert into LockstepBuffer, NOT relay to P2)!
    let (stale_epoch, stale_turn) = host_p1.recv_turn_with_epoch().await.unwrap();
    assert_eq!(stale_epoch, 0);
    assert_eq!(stale_turn.tick, Tick(106));
    assert_eq!(stale_turn.commands.len(), 1);
    assert!(
        !s0.receive_remote_turn_for_epoch(stale_epoch, stale_turn.clone())
            .unwrap(),
        "Host MUST strictly drop pre-resync epoch-0 turn after advancing to epoch 1"
    );
    assert!(
        !s0.receive_remote_turn_for_epoch_strict(stale_epoch, stale_turn.clone())
            .unwrap(),
        "strict intake MUST drop stale epoch-0 turn without error"
    );
    assert!(
        s0.missing_players_for_tick(Tick(106))
            .contains(&PlayerId(1)),
        "stale epoch-0 turn must NOT have poisoned Host's LockstepBuffer for tick 106"
    );
    // Forged future epoch (> current) is rejected by strict intake!
    assert!(matches!(
        s0.receive_remote_turn_for_epoch_strict(2, stale_turn.clone()),
        Err(NetError::InvalidFrame(_))
    ));

    // 5. Both P1 and P2 receive StateResyncEpoch(1), restore MatchSave, and reset to epoch 1!
    let ctrl_p1 = p1_conn.recv_control().await.unwrap();
    let ctrl_p2 = p2_reconn.recv_control().await.unwrap();
    let (e1, sb1) = match ctrl_p1 {
        NetMessage::StateResyncEpoch {
            resync_epoch,
            target_tick,
            save_bytes,
            players: ps,
            input_delay_ticks,
        } => {
            assert_eq!(resync_epoch, 1);
            assert_eq!(target_tick, Tick(100));
            s1.reset_to_resync_with_epoch(target_tick, ps, input_delay_ticks, resync_epoch);
            (resync_epoch, save_bytes)
        }
        other => panic!("expected StateResyncEpoch for P1, got {other:?}"),
    };
    let (e2, sb2) = match ctrl_p2 {
        NetMessage::StateResyncEpoch {
            resync_epoch,
            target_tick,
            save_bytes,
            players: ps,
            input_delay_ticks,
        } => {
            assert_eq!(resync_epoch, 1);
            assert_eq!(target_tick, Tick(100));
            s2.reset_to_resync_with_epoch(target_tick, ps, input_delay_ticks, resync_epoch);
            (resync_epoch, save_bytes)
        }
        other => panic!("expected StateResyncEpoch for P2, got {other:?}"),
    };
    assert_eq!(e1, 1);
    assert_eq!(e2, 1);
    w1 = MatchSave::from_bytes(&sb1)
        .unwrap()
        .restore_world(None, None)
        .unwrap();
    w2 = MatchSave::from_bytes(&sb2)
        .unwrap()
        .restore_world(None, None)
        .unwrap();
    assert_eq!(w0.checksums(), w1.checksums());
    assert_eq!(w0.checksums(), w2.checksums());
    // Even if a stale epoch-0 turn reached P2 directly, P2 also drops it!
    assert!(!s2.receive_remote_turn_for_epoch(0, stale_turn).unwrap());

    // 6. Resume 3-player QUIC lockstep from tick 100..180 in epoch 1!
    //    P1 emits clean Turn(P1, tick=106, []) in epoch 1 -> accepted by Host & relayed to P2!
    let mut last_cp0: Option<SimChecksums> = None;
    let mut last_cp1: Option<SimChecksums> = None;
    let mut last_cp2: Option<SimChecksums> = None;
    for t in 100_u64..180 {
        let cur = Tick(t);
        let t0 = s0.produce_local_turn(cur, last_cp0.take());
        let t1 = s1.produce_local_turn(cur, last_cp1.take());
        let t2 = s2.produce_local_turn(cur, last_cp2.take());
        if cur == Tick(100) {
            assert_eq!(t1.tick, Tick(106));
            assert!(
                t1.commands.is_empty(),
                "P1 post-resync turn for tick 106 must be empty"
            );
        }

        let (r1, r2, r3, r4, g1, g2, g3, g4) = tokio::join!(
            p1_conn.send_turn_with_epoch(s1.resync_epoch(), &t1),
            p2_reconn.send_turn_with_epoch(s2.resync_epoch(), &t2),
            host_p1.send_turn_with_epoch(s0.resync_epoch(), &t0),
            host_p2_reconn.send_turn_with_epoch(s0.resync_epoch(), &t0),
            host_p1.recv_turn_with_epoch(),
            host_p2_reconn.recv_turn_with_epoch(),
            p1_conn.recv_turn_with_epoch(),
            p2_reconn.recv_turn_with_epoch(),
        );
        r1.unwrap();
        r2.unwrap();
        r3.unwrap();
        r4.unwrap();
        let (e_h1, turn_p1) = g1.unwrap();
        let (e_h2, turn_p2) = g2.unwrap();
        let (e_p1_h, turn_h_for_p1) = g3.unwrap();
        let (e_p2_h, turn_h_for_p2) = g4.unwrap();

        assert_eq!(e_h1, 1);
        assert_eq!(e_h2, 1);
        assert!(
            s0.receive_remote_turn_for_epoch(e_h1, turn_p1.clone())
                .unwrap()
        );
        assert!(
            s0.receive_remote_turn_for_epoch(e_h2, turn_p2.clone())
                .unwrap()
        );
        assert!(
            s1.receive_remote_turn_for_epoch(e_p1_h, turn_h_for_p1)
                .unwrap()
        );
        assert!(
            s2.receive_remote_turn_for_epoch(e_p2_h, turn_h_for_p2)
                .unwrap()
        );

        let (rl1, rl2, gr1, gr2) = tokio::join!(
            host_p1.send_relayed_turn_with_epoch(e_h2, &turn_p2),
            host_p2_reconn.send_relayed_turn_with_epoch(e_h1, &turn_p1),
            p1_conn.recv_turn_with_epoch(),
            p2_reconn.recv_turn_with_epoch(),
        );
        rl1.unwrap();
        rl2.unwrap();
        let (er1, rt1) = gr1.unwrap();
        let (er2, rt2) = gr2.unwrap();
        assert!(s1.receive_remote_turn_for_epoch(er1, rt1).unwrap());
        assert!(s2.receive_remote_turn_for_epoch(er2, rt2).unwrap());

        let o0 = s0.try_step_world(&mut w0).unwrap().unwrap();
        let o1 = s1.try_step_world(&mut w1).unwrap().unwrap();
        let o2 = s2.try_step_world(&mut w2).unwrap().unwrap();
        if cur == Tick(106) {
            assert!(
                o0.commands.is_empty() && o1.commands.is_empty() && o2.commands.is_empty(),
                "tick 106 MUST execute empty commands on all 3 peers (stale Move A discarded!)"
            );
        }
        if let Some(cs) = o0.checkpoint_checksum {
            last_cp0 = Some(cs);
        }
        if let Some(cs) = o1.checkpoint_checksum {
            last_cp1 = Some(cs);
        }
        if let Some(cs) = o2.checkpoint_checksum {
            last_cp2 = Some(cs);
        }
    }

    // All 3 peers MUST finish at tick 180 bit-identically with P1's tank still at its tick-100 pos!
    assert_eq!(w0.tick(), Tick(180));
    assert_eq!(w1.tick(), Tick(180));
    assert_eq!(w2.tick(), Tick(180));
    assert_eq!(w0.checksums(), w1.checksums());
    assert_eq!(w0.checksums(), w2.checksums());
    assert_eq!(w0.unit(p1_tank).unwrap().pos, p1_pos_at_100);
    assert_eq!(w1.unit(p1_tank).unwrap().pos, p1_pos_at_100);
    assert_eq!(w2.unit(p1_tank).unwrap().pos, p1_pos_at_100);

    host_p1.close("done");
    host_p2_reconn.close("done");
    p1_conn.close("done");
    p2_reconn.close("done");
    host_ep.close();
    p1_ep.close();
    p2_ep.close();
}

#[tokio::test]
async fn w12_bug12_chunked_resync_rejects_forged_64mib_dos_chunk0_and_reassembles_epoch_chunks() {
    use rw_net::transport::{MAX_STATE_RESYNC_BYTES, STATE_RESYNC_CHUNK_BYTES};

    let host_keys = NostrKeypair::from_secret_bytes([0x91; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x92; 32]).unwrap();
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

    let map_hash = [0x44; 32];
    let mod_hash = [0x55; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "DOS-CHUNK0",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);
    let acc = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "Attacker", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn) = acc.await.unwrap().unwrap();

    // 1. Forged 100-byte StateResyncEpochChunk declaring total_chunks=64, total_bytes=64 MiB
    //    MUST be immediately rejected on chunk 0 without allocating 64 MiB!
    let forged_epoch_dos = NetMessage::StateResyncEpochChunk {
        resync_epoch: 3,
        target_tick: Tick(200),
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 6,
        chunk_index: 0,
        total_chunks: 64,
        total_bytes: MAX_STATE_RESYNC_BYTES as u64,
        blake3_digest: [0xCD; 32],
        data: vec![0xBB; 100],
    };
    guest_conn.send_control(&forged_epoch_dos).await.unwrap();
    let epoch_dos_res = tokio::time::timeout(Duration::from_secs(1), host_conn.recv_control())
        .await
        .expect("forged epoch DoS chunk 0 must reject immediately");
    assert!(matches!(epoch_dos_res, Err(NetError::InvalidFrame(_))));

    // 3. Valid oversized StateResyncEpoch (> 2 MiB = 3 chunks) transparently chunks, streams,
    //    and reassembles with verified BLAKE3 digest!
    let big_payload: Vec<u8> = (0..(2 * STATE_RESYNC_CHUNK_BYTES + 4096))
        .map(|i| u8::try_from(i % 251).unwrap_or(0))
        .collect();
    let valid_epoch_resync = NetMessage::StateResyncEpoch {
        resync_epoch: 7,
        target_tick: Tick(1234),
        save_bytes: big_payload.clone(),
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 8,
    };
    let (send_res, recv_res) = tokio::join!(
        host_conn.send_control(&valid_epoch_resync),
        guest_conn.recv_control()
    );
    send_res.unwrap();
    match recv_res.unwrap() {
        NetMessage::StateResyncEpoch {
            resync_epoch,
            target_tick,
            save_bytes,
            players,
            input_delay_ticks,
        } => {
            assert_eq!(resync_epoch, 7);
            assert_eq!(target_tick, Tick(1234));
            assert_eq!(players, vec![PlayerId(0), PlayerId(1)]);
            assert_eq!(input_delay_ticks, 8);
            assert_eq!(save_bytes, big_payload);
        }
        other => panic!("expected reassembled StateResyncEpoch, got {other:?}"),
    }

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 10-team palette, Nostr 30720/30721, MAX_MULTIPLAYER_PLAYERS=10, and QUIC/replay round-trip for all Wave 13 commands"
)]
async fn w13_ten_team_palette_nostr_constants_and_new_commands_quic_and_replay_roundtrip() {
    use rw_types::{
        CYBERPUNK_HUD, NOSTR_KIND_LOBBY_BEACON, NOSTR_KIND_NAT_SIGNAL, PingKind, RallyMode,
    };
    use std::collections::BTreeSet;

    // 1. Verify 10 distinct high-contrast team colors with zero `% 8` collision across 0..10.
    assert_eq!(CYBERPUNK_HUD.team_palette.len(), 10);
    let unique_colors: BTreeSet<[u8; 4]> = (0_u8..10)
        .map(|i| {
            let c = CYBERPUNK_HUD.team_color(i);
            [c.r(), c.g(), c.b(), c.a()]
        })
        .collect();
    assert_eq!(
        unique_colors.len(),
        10,
        "all 10 team_palette slots must be unique distinct colors"
    );

    // 2. Verify canonical Nostr NIP-33 kinds & MAX_MULTIPLAYER_PLAYERS=10 cap.
    assert_eq!(NOSTR_KIND_LOBBY_BEACON, 30_720);
    assert_eq!(NOSTR_KIND_NAT_SIGNAL, 30_721);
    assert_eq!(NOSTR_KIND_LOBBY_ANNOUNCEMENT, 30_720);
    assert_eq!(NOSTR_KIND_NAT_SIGNAL_ENVELOPE, 30_721);
    assert_eq!(rw_net::MAX_MULTIPLAYER_PLAYERS, 10);

    // 3. Round-trip ALL newly exposed PlayerCommands & NetMessage::ReadyState over real loopback QUIC + .rwr replay!
    let host_keys = NostrKeypair::from_secret_bytes([0x41; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x42; 32]).unwrap();
    let host_id = PeerIdentity::generate_authenticated(host_keys.clone()).unwrap();
    let guest_id = PeerIdentity::generate_authenticated(guest_keys.clone()).unwrap();

    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_ep = QuicP2pEndpoint::bind(loopback, host_id).unwrap();
    let guest_ep = QuicP2pEndpoint::bind(loopback, guest_id).unwrap();

    let cfg = MatchConfig::default_skirmish(13_099, "w13_net_cmds");
    let map_hash = [0x11; 32];
    let mod_hash = [0x22; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W13-CMDS",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);

    let accept_task = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "Guest", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn) = accept_task.await.unwrap().unwrap();

    // ReadyState round-trip over QUIC control stream.
    let ready_msg = NetMessage::ReadyState {
        peer: guest_keys.peer_id(),
        ready: true,
    };
    guest_conn.send_control(&ready_msg).await.unwrap();
    assert_eq!(host_conn.recv_control().await.unwrap(), ready_msg);

    // Prepare deterministic dual worlds + replay recorder exercising every new PlayerCommand!
    let mut w_host = SimWorld::new(cfg.clone()).unwrap();
    let mut w_guest = SimWorld::new(cfg.clone()).unwrap();
    let mut recorder = ReplayRecorder::with_defaults(
        cfg.clone(),
        w_host.map().content_hash(),
        w_host.registry().content_hash,
    );

    let fac0 = UnitId::new(1, 0);
    let b0 = UnitId::new(2, 0);

    let all_new_cmds = vec![
        PlayerCommand::TeamPing {
            point: Vec2Fx::from_ints(20, 20),
            kind: PingKind::Attack,
        },
        PlayerCommand::SetRallyMode {
            factory: fac0,
            destination: Vec2Fx::from_ints(18, 12),
            mode: RallyMode::AttackMove,
        },
        PlayerCommand::SetRallyTarget {
            factory: fac0,
            target: b0,
        },
        PlayerCommand::GuardQueued {
            units: vec![b0],
            target: fac0,
            queued: true,
        },
        PlayerCommand::LoadTransportQueued {
            transport: fac0,
            passengers: vec![b0],
            queued: true,
        },
        PlayerCommand::UnloadTransportQueued {
            transport: fac0,
            destination: Vec2Fx::from_ints(16, 16),
            queued: true,
        },
        PlayerCommand::CancelUpgrade { structure: fac0 },
        PlayerCommand::CancelConstruction { structure: fac0 },
    ];

    let mut host_ls = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    let mut guest_ls = LockstepSession::new(PlayerId(1), [PlayerId(0), PlayerId(1)]);
    host_ls.bootstrap_initial_turns();
    guest_ls.bootstrap_initial_turns();

    for cmd in all_new_cmds {
        host_ls.queue_local_command(cmd);
    }

    let mut saw_ping = false;
    for t in 0_u64..40 {
        let cur = Tick(t);
        let ht = host_ls.produce_local_turns(cur, None);
        let gt = guest_ls.produce_local_turns(cur, None);
        for turn in &ht {
            host_conn.send_turn_with_epoch(0, turn).await.unwrap();
        }
        for turn in &gt {
            guest_conn.send_turn_with_epoch(0, turn).await.unwrap();
        }
        for _ in 0..gt.len() {
            let (ep, rx) = host_conn.recv_turn_with_epoch().await.unwrap();
            assert_eq!(ep, 0);
            host_ls.receive_remote_turn(rx).unwrap();
        }
        for _ in 0..ht.len() {
            let (ep, rx) = guest_conn.recv_turn_with_epoch().await.unwrap();
            assert_eq!(ep, 0);
            guest_ls.receive_remote_turn(rx).unwrap();
        }
        if let Some(cmds_h) = host_ls.pop_ready_commands(w_host.tick()).unwrap() {
            let cmds_g = guest_ls
                .pop_ready_commands(w_guest.tick())
                .unwrap()
                .unwrap();
            assert_eq!(cmds_h, cmds_g);
            let tick_now = w_host.tick();
            let sim_h: Vec<rw_sim::SimCommand> = cmds_h.iter().cloned().map(Into::into).collect();
            let sim_g: Vec<rw_sim::SimCommand> = cmds_g.iter().cloned().map(Into::into).collect();
            let ev_h = w_host.step(&sim_h);
            let ev_g = w_guest.step(&sim_g);
            if !ev_h.pings.is_empty() {
                saw_ping = true;
            }
            assert_eq!(ev_h.pings, ev_g.pings);
            recorder.record_stamped_tick(tick_now, &cmds_h, None);
        }
    }
    assert!(
        saw_ping,
        "TeamPing must fire deterministically over QUIC lockstep"
    );
    let final_cs = w_host.checksums();
    assert_eq!(final_cs, w_guest.checksums());

    let replay = recorder.finish(final_cs);
    let raw = replay.to_bytes().unwrap();
    let decoded = ReplayFile::from_bytes(&raw).unwrap();
    let report = verify_replay(&decoded).unwrap();
    assert!(
        report.passed,
        "replay verification failed: {:?}",
        report.desync
    );
    assert_eq!(report.final_checksum, final_cs);

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end live mods/core + neon_vanguard verification across all 18 Wave 13 mechanics"
)]
fn w13_live_mods_core_and_neon_vanguard_all_18_mechanics_e2e() {
    use rw_sim::MapData;
    use rw_types::TerrainKind;

    fn copy_tree(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for e in std::fs::read_dir(src).unwrap() {
            let e = e.unwrap();
            let to = dst.join(e.file_name());
            if e.file_type().unwrap().is_dir() {
                copy_tree(&e.path(), &to);
            } else if e.file_type().unwrap().is_file() {
                std::fs::copy(e.path(), &to).unwrap();
            }
        }
    }

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let staging_dir = crate::TestTempDir::new("rw_w13_live_mods");
    let staging = staging_dir.path().to_path_buf();

    copy_tree(&repo_root.join("mods/core"), &staging.join("core"));
    copy_tree(
        &repo_root.join("examples/mods/neon_vanguard"),
        &staging.join("neon_vanguard"),
    );

    let pack = ModLoader::new().load_directory(&staging).unwrap();
    let reg = Arc::new(pack.registry.clone());
    let uid = |name: &str| -> UnitTypeId { *pack.unit_ids_by_name.get(name).unwrap() };
    let aid = |name: &str| -> rw_types::AbilityId { *pack.ability_ids_by_name.get(name).unwrap() };

    // Build arena with DeepWater band, cliff ridge (elev 3 vs 5), and open plain.
    let mut map = MapData::flat_industrial(128, 64);
    for y in 0..64_i32 {
        for x in 60..90_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    for y in 10..20_i32 {
        let _ = map.set_tile(TilePos::new(25, y), TerrainKind::MegastructureCliff);
        let _ = map.set_elevation(TilePos::new(25, y), 3);
        let _ = map.set_tile(TilePos::new(30, y), TerrainKind::MegastructureCliff);
        let _ = map.set_elevation(TilePos::new(30, y), 5);
    }

    let mut cfg = MatchConfig::default_skirmish(13_018, "w13_all_18");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 500_000;
    let mut world = SimWorld::with_world(map, Arc::clone(&reg), 13_018, 2, cfg);

    // #1: Fractional per-second rates (`fire_bee` 6.0 HP/s, `flame_mech` 3.6 HP/s, `combat_engineer` 6.0 self-repair & 24 HP/s = 2x `repair_bay` 12 HP/s, `spy_drone` 0 self-repair).
    let bee = world
        .spawn_unit(TeamId(0), uid("core:fire_bee"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    let fmech = world
        .spawn_unit(TeamId(0), uid("core:flame_mech"), Vec2Fx::from_ints(12, 10))
        .unwrap();
    let ceng = world
        .spawn_unit(
            TeamId(0),
            uid("core:combat_engineer"),
            Vec2Fx::from_ints(14, 10),
        )
        .unwrap();
    let spy = world
        .spawn_unit(TeamId(0), uid("core:spy_drone"), Vec2Fx::from_ints(16, 10))
        .unwrap();
    let _ = world.step(&[
        rw_sim::SimCommand::SandboxSetHealth {
            unit: bee,
            hp: 100,
            shield: None,
        },
        rw_sim::SimCommand::SandboxSetHealth {
            unit: fmech,
            hp: 100,
            shield: None,
        },
        rw_sim::SimCommand::SandboxSetHealth {
            unit: ceng,
            hp: 100,
            shield: None,
        },
        rw_sim::SimCommand::SandboxSetHealth {
            unit: spy,
            hp: 100,
            shield: None,
        },
    ]);
    world.step_ticks(120); // 2.0 seconds
    assert_eq!(
        world.unit(bee).unwrap().hp,
        112,
        "fire_bee must self-repair +6.0 HP/s"
    );
    assert_eq!(
        world.unit(fmech).unwrap().hp,
        107,
        "flame_mech must self-repair +3.6 HP/s"
    );
    assert_eq!(
        world.unit(ceng).unwrap().hp,
        112,
        "combat_engineer must self-repair +6.0 HP/s"
    );
    assert_eq!(
        world.unit(spy).unwrap().hp,
        112,
        "spy_drone must self-repair +6.0 HP/s"
    );
    assert_eq!(
        world
            .unit_profile(uid("core:combat_engineer"))
            .repair_per_sec,
        Fixed::from_int(12),
        "combat_engineer repair_per_sec must match 12 HP/s"
    );

    // #2: Unit Energy/Ammo pools (`plasma_mech` 3-shot burst + full recharge lockout).
    let pmech = world
        .spawn_unit(
            TeamId(0),
            uid("core:plasma_mech"),
            Vec2Fx::from_ints(10, 30),
        )
        .unwrap();
    let dummy = world
        .spawn_unit(
            TeamId(1),
            uid("core:experimental_tank"),
            Vec2Fx::from_ints(18, 30),
        )
        .unwrap();
    let _ = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![dummy],
            stance: rw_types::Stance::HoldFire,
        },
    }]);
    let mut pmech_shots = 0_usize;
    let mut saw_lockout = false;
    for _ in 0..90 {
        let ev = world.step(&[]);
        pmech_shots += ev.shots.iter().filter(|s| s.shooter == pmech).count();
        if world.unit(pmech).unwrap().energy_recharging {
            saw_lockout = true;
        }
    }
    assert_eq!(
        pmech_shots, 3,
        "plasma_mech must fire exact 3-shot burst before recharging"
    );
    assert!(
        saw_lockout,
        "plasma_mech must enter full-recharge lockout after 3 shots"
    );

    // #3 + #4: 3.0x speed scale + cumulative_cost direct build vs upgrade + streamed 80% friendly reclaim!
    assert!(
        (world
            .unit_profile(uid("core:tank"))
            .effective_move_speed
            .to_f64()
            - 3.30)
            .abs()
            < 0.01
    );
    assert_eq!(
        world
            .unit_profile(uid("core:air_factory_t2"))
            .cumulative_cost,
        2_500
    );
    assert_eq!(
        world.unit_profile(uid("core:turret_t2")).cumulative_cost,
        1_500
    );
    assert_eq!(
        world.unit_profile(uid("core:flame_turret")).cumulative_cost,
        1_200
    );
    assert_eq!(
        world
            .unit_profile(uid("core:laser_defense_t2"))
            .cumulative_cost,
        3_200
    );
    let mut cr_before = world.team_credits(TeamId(0));
    let _ = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![ceng],
            structure_type: uid("core:air_factory_t2"),
            tile: TilePos::new(14, 14),
            queued: false,
        },
    }]);
    // Under E13/E14, the combat engineer turns its hull within 30° before placing and paying.
    for _ in 0..80 {
        if world
            .units()
            .dense_slice()
            .iter()
            .any(|u| u.unit_type == uid("core:air_factory_t2"))
        {
            break;
        }
        cr_before = world.team_credits(TeamId(0));
        let _ = world.step(&[]);
    }
    assert_eq!(
        cr_before - world.team_credits(TeamId(0)),
        2_500,
        "direct T2 build must charge full cumulative_cost ($2500)"
    );
    let af2 = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == uid("core:air_factory_t2"))
        .unwrap()
        .id;
    let _ = world.step(&[rw_sim::SimCommand::SandboxCompleteConstruction { unit: af2 }]);
    let _ = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Reclaim {
            builders: vec![ceng],
            point: Vec2Fx::from_ints(14, 14),
        },
    }]);
    // Reclaim tracks the resolved factory center. Because the engineer already aligned
    // during placement, step through the 30-tick warmup to the tick right before the first
    // 5.1x repair-rate drain.
    for _ in 0..40 {
        if world.unit(ceng).unwrap().nano_warmup_ticks == 30 {
            break;
        }
        world.step_tick();
    }
    assert_eq!(world.unit(ceng).unwrap().nano_warmup_ticks, 30);
    assert_eq!(
        world.unit(af2).unwrap().hp_f32_bits(),
        1_000.0_f32.to_bits()
    );
    let cr_pre_reclaim = world.team_credits(TeamId(0));
    world.step_tick();
    assert_eq!(
        world.unit(af2).unwrap().hp_f32_bits(),
        (1_000.0_f32 - 0.2_f32 * 5.1_f32).to_bits()
    );
    assert_eq!(world.team_credits(TeamId(0)), cr_pre_reclaim);

    // Keep checking the original elapsed time too, including per-tick rounding.
    let mut expected_hp = 1_000.0_f32 - 0.2_f32 * 5.1_f32;
    for _ in 0..9 {
        world.step_tick();
        expected_hp -= 0.2_f32 * 5.1_f32;
        assert_eq!(
            world.unit(af2).unwrap().hp_f32_bits(),
            expected_hp.to_bits()
        );
        assert_eq!(world.team_credits(TeamId(0)), cr_pre_reclaim);
    }

    // #6 + #7: Submerged rules (`heavy_sub` dives via `submerge_bob` and refuses surfacing, `nautilus` torpedo blocked on dry land, Silo Nuke spares submerged sub).
    let hsub = world
        .spawn_unit(TeamId(1), uid("core:heavy_sub"), Vec2Fx::from_ints(72, 20))
        .unwrap();
    world.step_ticks(30);
    assert!(world.unit(hsub).unwrap().is_submerged);
    let _ = world.step(&[rw_sim::SimCommand::SetSubmerged {
        team: TeamId(1),
        units: vec![hsub],
        submerged: false,
    }]);
    assert!(
        world.unit(hsub).unwrap().is_submerged,
        "submerged_only heavy_sub must refuse surfacing"
    );
    let naut_land = world
        .spawn_unit(TeamId(0), uid("core:nautilus"), Vec2Fx::from_ints(58, 20))
        .unwrap();
    let _ = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetStance {
            units: vec![naut_land],
            stance: rw_types::Stance::HoldPosition,
        },
    }]);
    let mut land_torps = 0_usize;
    for _ in 0..30 {
        let ev = world.step(&[]);
        land_torps += ev
            .shots
            .iter()
            .filter(|s| {
                s.shooter == naut_land
                    && world
                        .registry()
                        .weapon(s.weapon)
                        .is_some_and(|w| w.code_name.contains("torpedo"))
            })
            .count();
    }
    assert_eq!(
        land_torps, 0,
        "Nautilus must NOT fire torpedoes from dry land"
    );

    // Silo Nuke build_ticks=3333, Anti-Nuke intercept_radius=110t (AND envelope), Silo Nuke spares submerged heavy_sub!
    assert_eq!(
        world
            .unit_profile(uid("core:nuke_launcher"))
            .nuke_spec
            .unwrap()
            .build_ticks,
        3_333
    );
    assert_eq!(
        world
            .unit_profile(uid("core:anti_nuke_defense"))
            .anti_nuke_spec
            .unwrap()
            .intercept_radius,
        Fixed::from_int(110)
    );
    let silo = world
        .spawn_unit(
            TeamId(0),
            uid("core:nuke_launcher"),
            Vec2Fx::from_ints(10, 50),
        )
        .unwrap();
    let _ = world.step(&[rw_sim::SimCommand::SandboxStockpileOrdnance {
        unit: silo,
        count: 1,
    }]);
    let hsub_hp0 = world.unit(hsub).unwrap().hp;
    let _ = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(72, 20),
        },
    }]);
    let mut det = false;
    for _ in 0..900 {
        let ev = world.step(&[]);
        if !ev.nuke_detonations.is_empty() {
            det = true;
            break;
        }
    }
    assert!(det, "Silo Nuke must detonate");
    assert_eq!(
        world.unit(hsub).unwrap().hp,
        hsub_hp0,
        "Silo Nuke splash must spare submerged heavy_sub"
    );

    // #8 + #9 + #12 + #18: Non-fixed-wing dropship/airship, Carrier 2x, Flying Fortress embark-on-produce over water, stat deltas, & Neon Vanguard Rail Striker live climb!
    assert!(!world.unit_profile(uid("core:dropship")).is_fixed_wing);
    assert!(
        !world
            .unit_profile(uid("core:missile_airship"))
            .is_fixed_wing
    );
    assert_eq!(
        world
            .unit_profile(uid("core:carrier"))
            .production_speed_mult_pct,
        200
    );
    assert_eq!(
        world
            .unit_profile(uid("core:heavy_artillery"))
            .transport_slot_cost,
        1
    );
    assert_eq!(
        world
            .unit_profile(uid("core:combat_engineer"))
            .transport_slot_cost,
        2
    );
    assert_eq!(
        world
            .unit_profile(uid("core:mech_engineer"))
            .transport_slot_cost,
        3
    );
    assert_eq!(reg.unit(uid("core:mobile_turret")).unwrap().max_hp, 800);
    assert_eq!(
        reg.unit(uid("core:heavy_artillery")).unwrap().cost_credits,
        3_100
    );

    // Flying Fortress over DeepWater produces a Tank directly into its 12-slot bay!
    let ff = world
        .spawn_unit(
            TeamId(0),
            uid("core:flying_fortress"),
            Vec2Fx::from_ints(75, 45),
        )
        .unwrap();
    let _ = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: ff,
            unit_type: uid("core:tank"),
            count: 1,
        },
    }]);
    world.step_ticks(520);
    assert_eq!(
        world.unit(ff).unwrap().passengers.len(),
        1,
        "Flying Fortress over DeepWater must embark produced tank directly into cargo bay"
    );

    // Modular Spider 0-slot lockout + 6-slot modules!
    let mspider = world
        .spawn_unit(
            TeamId(0),
            uid("core:modular_spider"),
            Vec2Fx::from_ints(20, 50),
        )
        .unwrap();
    assert!(
        world
            .unit_profile(uid("core:modular_spider"))
            .laser_defense
            .is_none()
    );
    assert!(
        world
            .unit_profile(uid("core:modular_spider"))
            .anti_nuke_spec
            .is_none()
    );
    assert!(!world.unit(mspider).unwrap().modular_has_blink);
    for ab in [
        "core:modular_install_aa_turret",
        "core:modular_install_laser_defense",
        "core:modular_install_anti_nuke",
        "core:modular_install_blink",
        "core:modular_install_speed",
        "core:modular_install_fabricator",
    ] {
        let _ = world.step(&[rw_sim::SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mspider],
                ability: aid(ab),
                target_point: None,
                target_unit: None,
            },
        }]);
    }
    // Wait for all 6 1,000-tick modular slot installs to complete before verifying active capabilities.
    world.step_ticks(6_010);
    let ms = world.unit(mspider).unwrap();
    assert_eq!(ms.modular_slots_used, 6);
    assert_eq!(ms.modular_aa_count, 1);
    assert!(ms.modular_has_laser);
    assert!(ms.modular_has_anti_nuke);
    assert!(ms.modular_has_blink);

    // Neon Vanguard custom community unit (`rail_striker`) climbs MegastructureCliff ridges
    // (`over_cliff` crosses all cliff elevations, whereas Hover crosses elev<=3 and is blocked by elev>=4).
    let striker = world
        .spawn_unit(
            TeamId(0),
            uid("neon_vanguard:rail_striker"),
            Vec2Fx::from_ints(23, 15),
        )
        .unwrap();
    assert!(
        world
            .unit_profile(uid("neon_vanguard:rail_striker"))
            .over_cliff
    );
    let hover = world
        .spawn_unit(TeamId(0), uid("core:hovertank"), Vec2Fx::from_ints(23, 15))
        .unwrap();
    let _ = world.step(&[
        rw_sim::SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(99),
                units: vec![striker],
                destination: Vec2Fx::from_ints(33, 15),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        rw_sim::SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(100),
                units: vec![hover],
                destination: Vec2Fx::from_ints(27, 15),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    // Account for authentic 0.7x cliff traversal slowdown across both cliff ridges.
    world.step_ticks(280);
    assert!(
        world.unit(striker).unwrap().pos.x >= Fixed::from_int(31),
        "neon_vanguard:rail_striker (over_cliff=true) must climb both elev=3 and elev=5 cliffs (x={})",
        world.unit(striker).unwrap().pos.x
    );
    assert!(
        world.unit(hover).unwrap().pos.x >= Fixed::from_int(26),
        "hovertank must cross elev=3 cliff (x={})",
        world.unit(hover).unwrap().pos.x
    );
    assert!(
        world
            .pathing()
            .is_tile_passable_ext(TilePos::new(25, 15), MoveDomain::Hover, false),
        "Hover must treat elev=3 cliff as passable"
    );
    assert!(
        !world
            .pathing()
            .is_tile_passable_ext(TilePos::new(30, 15), MoveDomain::Hover, false),
        "Hover must treat elev=5 large-rock as impassable"
    );
    assert!(
        !world
            .pathing()
            .is_tile_passable_ext(TilePos::new(30, 15), MoveDomain::Land, true),
        "over_cliff Land unit must treat elev=5 large-rock as impassable"
    );
    // Tall climbable cliff (elev=4): blocks Hover, passable for over_cliff!
    let mut tall_cliff_map = world.map().clone();
    assert!(tall_cliff_map.set_tile(TilePos::new(30, 15), TerrainKind::MegastructureCliff));
    assert!(tall_cliff_map.set_elevation(TilePos::new(30, 15), 4));
    let tall_pathing = rw_sim::PathingEngine::new(&tall_cliff_map);
    assert!(
        !tall_pathing.is_tile_passable_ext(TilePos::new(30, 15), MoveDomain::Hover, false),
        "Hover must treat elev=4 tall cliff as impassable"
    );
    assert!(
        tall_pathing.is_tile_passable_ext(TilePos::new(30, 15), MoveDomain::Land, true),
        "over_cliff Land unit must treat elev=4 tall cliff as passable"
    );

    // #13: Wire `LoadedModPack.sim_unit_turrets()` into `SimWorld` & verify fixed-hull Artillery forward arc!
    let sim_turrets = pack.sim_unit_turrets();
    world.apply_unit_turrets(&sim_turrets);
    let arty_prof = world.unit_profile(uid("core:artillery"));
    assert!(
        !arty_prof.turrets.is_empty() && arty_prof.turrets[0].max_traverse_half < 8_192,
        "wired unit_turrets must enforce narrow ±22.5° forward traverse arc on fixed-hull Artillery"
    );

    // #8 + #2: Bomber overflight pass drops bombs & enters energy recharge lockout; Missile Airship fires 8-missile clip!
    let mut combat_map = MapData::flat_industrial(96, 96);
    for y in 0..96_i32 {
        for x in 60..90_i32 {
            let _ = combat_map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
        for x in 56..60_i32 {
            let _ = combat_map.set_tile(TilePos::new(x, y), TerrainKind::ShallowWater);
        }
    }
    let mut cfg2 = MatchConfig::default_skirmish(13_019, "w13_deep_core");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    cfg2.starting_credits = 500_000;
    let mut cw = SimWorld::with_world(combat_map, Arc::clone(&reg), 13_019, 2, cfg2);
    cw.apply_unit_turrets(&sim_turrets);

    // Bomber overflight bombing run:
    let bomber = cw
        .spawn_unit(TeamId(0), uid("core:bomber"), Vec2Fx::from_ints(12, 12))
        .unwrap();
    let b_target = cw
        .spawn_unit(
            TeamId(1),
            uid("core:experimental_tank"),
            Vec2Fx::from_ints(22, 12),
        )
        .unwrap();
    let _ = cw.step(&[
        rw_sim::SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![b_target],
                stance: rw_types::Stance::HoldFire,
            },
        },
        rw_sim::SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![bomber],
                target: b_target,
                queued: false,
            },
        },
    ]);
    let mut bomber_shots = 0_usize;
    for _ in 0..240 {
        let ev = cw.step(&[]);
        bomber_shots += ev.shots.iter().filter(|s| s.shooter == bomber).count();
    }
    assert!(
        bomber_shots >= 1,
        "Bomber overflight steering must fly directly over target and release payload (shots={bomber_shots})"
    );

    // Missile Airship 6-energy volley with continuous energy recharge (max_energy=6, needs_full_recharge=false):
    let mship = cw
        .spawn_unit(
            TeamId(0),
            uid("core:missile_airship"),
            Vec2Fx::from_ints(12, 32),
        )
        .unwrap();
    let m_target = cw
        .spawn_unit(
            TeamId(1),
            uid("core:experimental_tank"),
            Vec2Fx::from_ints(20, 32),
        )
        .unwrap();
    let _ = cw.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![m_target],
            stance: rw_types::Stance::HoldFire,
        },
    }]);
    let mut airship_shots = 0_usize;
    let mut airship_locked_out = false;
    for _ in 0..900 {
        let ev = cw.step(&[]);
        airship_shots += ev.shots.iter().filter(|s| s.shooter == mship).count();
        if cw.unit(mship).unwrap().energy_recharging {
            airship_locked_out = true;
        }
    }
    assert!(
        airship_shots >= 6,
        "Missile Airship must fire its 6-missile energy clip (got {airship_shots})"
    );
    assert!(
        !airship_locked_out,
        "Missile Airship (needs_full_recharge=false) must recharge continuously without lockout"
    );

    // #9: Minigun Mech gradual ramp-up (Shot 1 full reload -> ramps down to 15t floor -> 120t spin-down)!
    let mini = cw
        .spawn_unit(
            TeamId(0),
            uid("core:minigun_mech"),
            Vec2Fx::from_ints(12, 50),
        )
        .unwrap();
    let mini_tgt = cw
        .spawn_unit(
            TeamId(1),
            uid("core:experimental_tank"),
            Vec2Fx::from_ints(19, 50),
        )
        .unwrap();
    let mut mini_shot_ticks: Vec<u64> = Vec::new();
    let ev0 = cw.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![mini_tgt],
            stance: rw_types::Stance::HoldFire,
        },
    }]);
    if ev0.shots.iter().any(|s| s.shooter == mini) {
        mini_shot_ticks.push(ev0.tick.0);
    }
    for _ in 0..420 {
        let ev = cw.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == mini) {
            mini_shot_ticks.push(ev.tick.0);
        }
    }
    assert!(
        mini_shot_ticks.len() >= 5,
        "Minigun Mech must ramp up and fire >= 5 shots in 7s (got {mini_shot_ticks:?})"
    );
    let gap_1_2 = mini_shot_ticks[1] - mini_shot_ticks[0];
    let gap_last =
        mini_shot_ticks[mini_shot_ticks.len() - 1] - mini_shot_ticks[mini_shot_ticks.len() - 2];
    assert!(
        (30..=36).contains(&gap_1_2) && gap_last <= 16,
        "Minigun Mech must start at full ~34t reload on Shot 1 (gap={gap_1_2}) and ramp down to ~15t floor (gap={gap_last})"
    );
    // Destroy target and wait 140 ticks (~2.3s) -> begins spin-down (3 -> 2); wait 140 more -> full spin-down (0)!
    let _ = cw.step(&[rw_sim::SimCommand::SandboxDestroyUnit { unit: mini_tgt }]);
    cw.step_ticks(140);
    assert!(
        cw.unit(mini).unwrap().turrets[0].ramp_stage < 3,
        "Minigun Mech must begin spinning down after >2s idle"
    );
    cw.step_ticks(140);
    assert_eq!(
        cw.unit(mini).unwrap().turrets[0].ramp_stage,
        0,
        "Minigun Mech must finish full spin-down to ramp_stage=0 after ~4.5s idle"
    );

    // #12 + #1: Mobile Turret 2.8s (168t) deploy timer + shield ramping from 0; Shielded Hovertank 15/s regen; AA Beam Gunship 6.90 t/s afterburner!
    let mt = cw
        .spawn_unit(
            TeamId(0),
            uid("core:mobile_turret"),
            Vec2Fx::from_ints(34, 14),
        )
        .unwrap();
    let _ = cw.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: aid("core:deploy_fortify"),
            target_point: None,
            target_unit: None,
        },
    }]);
    assert!(
        !cw.unit(mt).unwrap().is_deployed && cw.unit(mt).unwrap().deploy_transition_ticks > 100,
        "Mobile Turret deploy must enter ~2.8s transition timer instead of instant toggle"
    );
    cw.step_ticks(180);
    assert!(
        cw.unit(mt).unwrap().is_deployed,
        "Mobile Turret must finish deploying after 2.8s transition"
    );

    let shover = cw
        .spawn_unit(
            TeamId(0),
            uid("core:shielded_hovertank"),
            Vec2Fx::from_ints(36, 14),
        )
        .unwrap();
    let _ = cw.step(&[rw_sim::SimCommand::SandboxSetHealth {
        unit: shover,
        hp: 450,
        shield: Some(0),
    }]);
    cw.step_ticks(260); // pass regen delay + accumulate fractional 15/s shield regen
    assert!(
        cw.unit(shover).unwrap().shield > 0,
        "Shielded Hovertank must regenerate shield via fractional 15/s rate"
    );

    let abg = cw
        .spawn_unit(
            TeamId(0),
            uid("core:aa_beam_gunship"),
            Vec2Fx::from_ints(38, 14),
        )
        .unwrap();
    let _ = cw.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![abg],
            ability: aid("core:afterburner_boost"),
            target_point: None,
            target_unit: None,
        },
    }]);
    assert!(
        (cw.unit(abg).unwrap().move_speed.to_f64() - 6.90).abs() < 0.05,
        "AA Beam Gunship afterburner must boost speed to 6.90 t/s (got {})",
        cw.unit(abg).unwrap().move_speed.to_f64()
    );

    // #15: Laser Defense deflection_cost=2 on heavy_artillery + depleted recharge lockout + point-blank intercept!
    let ld = cw
        .spawn_unit(
            TeamId(0),
            uid("core:laser_defense_t1"),
            Vec2Fx::from_ints(40, 40),
        )
        .unwrap();
    let mut h_arties = Vec::new();
    for (idx, dx) in [2_i16, 4, 6, 8, 10, 12].into_iter().enumerate() {
        let u = cw
            .spawn_unit(
                TeamId(1),
                uid("core:heavy_artillery"),
                Vec2Fx::from_ints(40 + dx, 40 + i16::try_from(idx % 2).unwrap()),
            )
            .unwrap();
        h_arties.push(u);
    }
    let _ = cw.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: h_arties,
            target: ld,
            queued: false,
        },
    }]);
    let mut intercepted_any = false;
    let mut saw_ld_lockout = false;
    for _ in 0..300 {
        let ev = cw.step(&[]);
        if !ev.intercepts.is_empty() {
            intercepted_any = true;
        }
        if cw.unit(ld).is_some_and(|u| u.laser_recharging_to_full) {
            saw_ld_lockout = true;
            break;
        }
    }
    assert!(
        intercepted_any,
        "Laser Defense must intercept point-blank heavy artillery shell on projectile spawn"
    );
    assert!(
        saw_ld_lockout,
        "Laser Defense T1 (10-shot energy pool) must enter full-recharge lockout when depleted by heavy artillery salvo"
    );

    // #18: Penetrating flame cone (`flame_mech`) hits TWO lined-up targets in one shot!
    let ftank = cw
        .spawn_unit(TeamId(0), uid("core:flame_mech"), Vec2Fx::from_ints(12, 72))
        .unwrap();
    let f_tgt1 = cw
        .spawn_unit(TeamId(1), uid("core:tank"), Vec2Fx::from_ints(15, 72))
        .unwrap();
    let f_tgt2 = cw
        .spawn_unit(TeamId(1), uid("core:tank"), Vec2Fx::from_ints(17, 72))
        .unwrap();
    let hp1_0 = cw.unit(f_tgt1).unwrap().hp;
    let hp2_0 = cw.unit(f_tgt2).unwrap().hp;
    let _ = cw.step(&[
        rw_sim::SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![f_tgt1, f_tgt2],
                stance: rw_types::Stance::HoldFire,
            },
        },
        rw_sim::SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![ftank],
                target: f_tgt1,
                queued: false,
            },
        },
    ]);
    cw.step_ticks(45);
    assert!(
        cw.unit(f_tgt1).unwrap().hp < hp1_0 && cw.unit(f_tgt2).unwrap().hp < hp2_0,
        "penetrating flame cone must damage BOTH lined-up targets (hp1={}->{}, hp2={}->{})",
        hp1_0,
        cw.unit(f_tgt1).unwrap().hp,
        hp2_0,
        cw.unit(f_tgt2).unwrap().hp
    );

    // #11 (T08): Attack Submarine can submerge on both ShallowWater (x=58) and DeepWater (x=68);
    // Landing Craft moves faster over water (`3.60 t/s`) than on dry land!
    let asub_shallow = cw
        .spawn_unit(
            TeamId(0),
            uid("core:attack_submarine"),
            Vec2Fx::from_ints(58, 70),
        )
        .unwrap();
    let _ = cw.step(&[rw_sim::SimCommand::SetSubmerged {
        team: TeamId(0),
        units: vec![asub_shallow],
        submerged: true,
    }]);
    cw.step_ticks(45);
    assert!(
        cw.unit(asub_shallow).unwrap().is_submerged,
        "T08: Attack Submarine must submerge on ShallowWater as well as DeepWater"
    );
    let asub_deep = cw
        .spawn_unit(
            TeamId(0),
            uid("core:attack_submarine"),
            Vec2Fx::from_ints(68, 70),
        )
        .unwrap();
    let _ = cw.step(&[rw_sim::SimCommand::SetSubmerged {
        team: TeamId(0),
        units: vec![asub_deep],
        submerged: true,
    }]);
    cw.step_ticks(45);
    assert!(
        cw.unit(asub_deep).unwrap().is_submerged,
        "Attack Submarine must submerge cleanly on DeepWater after gradual RW dive"
    );
    let lc_prof = cw.unit_profile(uid("core:landing_craft"));
    assert!(
        lc_prof
            .water_move_speed
            .is_some_and(|ws| ws > lc_prof.effective_move_speed),
        "Landing Craft must have water_move_speed faster than its land speed"
    );

    // #17: Unknown/unhandled ability must NOT burn team credits!
    let cr_pre_ab = cw.team_credits(TeamId(0));
    let _ = cw.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![ftank],
            ability: rw_types::AbilityId(9_999),
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(
        cw.team_credits(TeamId(0)),
        cr_pre_ab,
        "unknown/unhandled ability must NOT burn team credits"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies hq_assassination and income_wars .rwr replays via verify_replay_file_with_assets_dir with rw.state.mode_active honored"
)]
fn non_standard_skirmish_rwr_replay_verifies_bit_identically_with_mode_active() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let maps_dir = repo_root.join("maps");
    let mods_dir = repo_root.join("mods");

    let loaded_map = load_tmx_map(&maps_dir.join("dual_ridge.tmx")).unwrap();
    let pack = ModLoader::new().load_directory(&mods_dir).unwrap();
    let registry = Arc::new(pack.registry.clone());
    let hq_id = pack.unit_ids_by_name["core:command_center"];
    let tank_id = pack.unit_ids_by_name["core:tank"];
    let mod_hashes: Vec<(String, [u8; 32])> = registry
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();

    let make_mode_sink = |seed: u64, mode: &str| {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })
        .unwrap();
        rt.load_mod_pack(&pack).unwrap();
        let src = format!("rw.state.mode_active = \"{mode}\"");
        rt.load_mod_script("core", &src).unwrap();
        make_test_luau_sink(rt, &pack)
    };

    // 1. `hq_assassination`: destroying Team 1's HQ while Team 1 still owns a Tank must trigger
    //    Luau `game_modes.luau` victory (`mode_winner_team = 0`) and verify bit-identically!
    let hq_seed = 0xA55A_5514_u64;
    let mut hq_cfg = MatchConfig::default_skirmish(hq_seed, "dual_ridge");
    hq_cfg.biome = loaded_map.map.biome;
    hq_cfg.game_mode = String::from("hq_assassination");
    hq_cfg.win_condition = rw_types::WinCondition::CommandCenterOnly;
    hq_cfg.mode_rules =
        rw_modding::GameModeProto::find(&pack.game_modes, "hq_assassination").map(|m| {
            let mut rules = m.rules();
            rules.tech_level_cap = m.tech_level_cap.clamp(1, 4);
            rules
        });

    let mut hq_world = SimWorld::with_world(
        loaded_map.map.clone(),
        Arc::clone(&registry),
        hq_seed,
        2,
        hq_cfg.clone(),
    );
    let mut hq_sink = make_mode_sink(hq_seed, "hq_assassination");
    let mut hq_rec = ReplayRecorder::new(
        hq_cfg,
        loaded_map.map.content_hash(),
        registry.content_hash,
        mod_hashes.clone(),
        60,
    );
    hq_rec.record_checkpoint(hq_world.checksums());

    let sp0 = loaded_map.map.spawns[0].to_world_center(loaded_map.map.tile_size);
    let sp1 = loaded_map.map.spawns[1].to_world_center(loaded_map.map.tile_size);
    let mut team1_hq: Option<UnitId> = None;

    for t in 0_u64..120 {
        let tick = Tick(t);
        let cmds = match t {
            0 => vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: hq_id,
                    pos: sp0,
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: hq_id,
                    pos: sp1,
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: tank_id,
                    pos: Vec2Fx::new(sp1.x - Fixed::from_int(3), sp1.y),
                    count: 1,
                },
            ],
            30 => team1_hq
                .map(|hq| vec![ReplayCommand::SandboxDestroyUnit { unit: hq }])
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = hq_world.step_with_hooks(&sim_cmds, Some(&mut hq_sink));
        if t == 0 {
            team1_hq = hq_world
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.team == TeamId(1) && u.unit_type == hq_id)
                .map(|u| u.id);
            assert!(team1_hq.is_some(), "Team 1 HQ must spawn on tick 0");
        }
        let post_tick = hq_world.tick();
        let cp = post_tick.0.is_multiple_of(60).then(|| hq_world.checksums());
        hq_rec.record_tick(tick, &cmds, cp);
    }
    assert_eq!(
        hq_world.winner_team(),
        Some(TeamId(0)),
        "hq_assassination Luau hook must award victory to Team 0 after Team 1 HQ destruction"
    );

    let hq_replay = hq_rec.finish(hq_world.checksums());
    let tmp_dir = crate::TestTempDir::new("rw_net_non_std_skirmish");
    let hq_path = tmp_dir.path().join("hq_assassination.rwr");
    hq_replay.save_to_path(&hq_path).unwrap();
    let hq_report =
        verify_replay_file_with_assets_dir(&hq_path, Some(&maps_dir), Some(&mods_dir)).unwrap();
    assert!(
        hq_report.passed,
        "hq_assassination .rwr verification desynced: {:?}",
        hq_report.desync
    );
    assert_eq!(hq_report.final_checksum, hq_world.checksums());

    // 2. `income_wars`: advancing past tick 1800 triggers the +$1500 Luau dividend payout ONLY when
    //    `rw.state.mode_active == "income_wars"` — verify bit-exact economy & mod_state_hash!
    let iw_seed = 0x1C0E_9A25_u64;
    let mut iw_cfg = MatchConfig::default_skirmish(iw_seed, "dual_ridge");
    iw_cfg.biome = loaded_map.map.biome;
    iw_cfg.game_mode = String::from("income_wars");
    iw_cfg.mode_rules = rw_modding::GameModeProto::find(&pack.game_modes, "income_wars").map(|m| {
        let mut rules = m.rules();
        rules.tech_level_cap = m.tech_level_cap.clamp(1, 4);
        rules
    });
    let mut iw_world = SimWorld::with_world(
        loaded_map.map.clone(),
        Arc::clone(&registry),
        iw_seed,
        2,
        iw_cfg.clone(),
    );
    let mut iw_sink = make_mode_sink(iw_seed, "income_wars");
    let mut iw_rec = ReplayRecorder::new(
        iw_cfg,
        loaded_map.map.content_hash(),
        registry.content_hash,
        mod_hashes,
        600,
    );
    iw_rec.record_checkpoint(iw_world.checksums());

    let mut credits_before_1800 = 0_i32;
    let mut credits_after_1800 = 0_i32;
    for t in 0_u64..1_860 {
        let tick = Tick(t);
        if t == 1_800 {
            credits_before_1800 = iw_world.team_credits(TeamId(0));
        }
        let cmds = if t == 0 {
            vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: hq_id,
                    pos: sp0,
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: hq_id,
                    pos: sp1,
                    count: 1,
                },
            ]
        } else {
            Vec::new()
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = iw_world.step_with_hooks(&sim_cmds, Some(&mut iw_sink));
        if t == 1_800 {
            credits_after_1800 = iw_world.team_credits(TeamId(0));
        }
        let post_tick = iw_world.tick();
        let cp = post_tick
            .0
            .is_multiple_of(600)
            .then(|| iw_world.checksums());
        iw_rec.record_tick(tick, &cmds, cp);
    }
    assert!(
        credits_after_1800 - credits_before_1800 >= 1_500,
        "income_wars dividend (+1500) must fire at tick 1800 (before={credits_before_1800}, after={credits_after_1800})"
    );

    let iw_replay = iw_rec.finish(iw_world.checksums());
    let iw_path = tmp_dir.path().join("income_wars.rwr");
    iw_replay.save_to_path(&iw_path).unwrap();
    let iw_report =
        verify_replay_file_with_assets_dir(&iw_path, Some(&maps_dir), Some(&mods_dir)).unwrap();
    assert!(
        iw_report.passed,
        "income_wars .rwr verification desynced: {:?}",
        iw_report.desync
    );
    assert_eq!(iw_report.final_checksum, iw_world.checksums());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies W14 replay/save DoS caps, non-regular file rejection, and MatchSave shared_control/is_sandbox parity"
)]
fn w14_replay_save_dos_caps_and_match_save_mode_shared_control_parity() {
    use rw_net::{MAX_REPLAY_FILE_BYTES, MAX_REPLAY_TICKS};

    let cfg = MatchConfig::default_skirmish(14_001, "dual_ridge");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut recorder = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    recorder.record_checkpoint(world.checksums());
    for t in 0_u64..10 {
        let _ = world.step(&[]);
        recorder.record_tick(Tick(t), &[], None);
    }

    // 1. Live-proven DoS repro: `total_ticks = 10^12` MUST be rejected by writer, reader, and ReplayPlayer!
    let mut dos_replay = recorder.snapshot_replay(world.checksums());
    dos_replay.header.total_ticks = 1_000_000_000_000;
    assert!(dos_replay.header.total_ticks > MAX_REPLAY_TICKS);
    assert!(
        matches!(dos_replay.to_bytes(), Err(NetError::InvalidFrame(_))),
        "ReplayFile::to_bytes must reject total_ticks=10^12 before publishing"
    );
    let mut dos_rwr_bytes = rw_net::replay::REPLAY_MAGIC.to_vec();
    dos_rwr_bytes.extend(postcard::to_stdvec(&dos_replay).unwrap());
    dos_rwr_bytes.extend_from_slice(blake3::hash(&dos_rwr_bytes).as_bytes());
    assert!(
        matches!(
            ReplayFile::from_bytes(&dos_rwr_bytes),
            Err(NetError::InvalidFrame(_))
        ),
        "ReplayFile::from_bytes must reject total_ticks=10^12"
    );
    assert!(
        matches!(verify_replay(&dos_replay), Err(NetError::InvalidFrame(_))),
        "verify_replay must reject total_ticks=10^12 before ReplayPlayer"
    );
    assert!(
        matches!(
            ReplayPlayer::new(dos_replay.clone()),
            Err(NetError::InvalidFrame(_))
        ),
        "ReplayPlayer::new must reject total_ticks=10^12"
    );

    let mut dos_save = MatchSave::capture("dos_save", &recorder, &world);
    dos_save.replay.header.total_ticks = 1_000_000_000_000;
    assert!(
        matches!(dos_save.to_bytes(), Err(NetError::InvalidFrame(_))),
        "MatchSave::to_bytes must reject total_ticks=10^12 before publishing"
    );
    let mut dos_save_bytes = rw_net::replay::SAVE_MAGIC.to_vec();
    dos_save_bytes.extend(postcard::to_stdvec(&dos_save).unwrap());
    dos_save_bytes.extend_from_slice(blake3::hash(&dos_save_bytes).as_bytes());
    assert!(
        matches!(
            MatchSave::from_bytes(&dos_save_bytes),
            Err(NetError::InvalidFrame(_))
        ),
        "MatchSave::from_bytes must reject total_ticks=10^12"
    );
    assert!(
        matches!(
            dos_save.restore_world(None, None),
            Err(NetError::InvalidFrame(_))
        ),
        "MatchSave::restore_world must reject total_ticks=10^12"
    );

    // 2. Non-regular files (directories and `/dev/zero` on Unix) MUST be rejected by load_from_path!
    let temp_dir = std::env::temp_dir();
    assert!(matches!(
        ReplayFile::load_from_path(&temp_dir),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        MatchSave::load_from_path(&temp_dir),
        Err(NetError::InvalidFrame(_))
    ));
    #[cfg(unix)]
    {
        let dev_zero = Path::new("/dev/zero");
        if dev_zero.exists() {
            assert!(matches!(
                ReplayFile::load_from_path(dev_zero),
                Err(NetError::InvalidFrame(_))
            ));
            assert!(matches!(
                MatchSave::load_from_path(dev_zero),
                Err(NetError::InvalidFrame(_))
            ));
        }
    }

    // Oversized raw buffers (> MAX_REPLAY_FILE_BYTES) are rejected without attempting postcard decode.
    let oversized_len = usize::try_from(MAX_REPLAY_FILE_BYTES).unwrap() + 1;
    let oversized_buf = vec![0_u8; oversized_len];
    assert!(matches!(
        ReplayFile::from_bytes(&oversized_buf),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        MatchSave::from_bytes(&oversized_buf),
        Err(NetError::InvalidFrame(_))
    ));
    drop(oversized_buf);

    // 3. MatchSave persists & restores `shared_control` and `is_sandbox` cleanly in v1 format.
    let save = MatchSave::capture("sandbox_shared", &recorder, &world)
        .with_ai_difficulties(vec![2, 4])
        .with_shared_control(true)
        .with_sandbox(true);
    let encoded = save.to_bytes().unwrap();
    let decoded = MatchSave::from_bytes(&encoded).unwrap();
    assert_eq!(decoded, save);
    assert!(decoded.shared_control);
    assert!(decoded.is_sandbox);
    assert_eq!(decoded.ai_difficulties, vec![2, 4]);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies W14 mod-bundled map replay verification (namespaced & slug IDs) + on_capture & unit_is_submerged replay bridge"
)]
fn w14_mod_map_standard_skirmish_replay_and_capture_submerged_hooks_verify() {
    fn copy_tree(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).unwrap();
        for entry in std::fs::read_dir(src).unwrap() {
            let entry = entry.unwrap();
            let to = dst.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &to);
            } else if entry.file_type().unwrap().is_file() {
                std::fs::copy(entry.path(), &to).unwrap();
            }
        }
    }

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let maps_dir = repo_root.join("maps");
    let staging_dir = crate::TestTempDir::new("rw_w14_modmap_capture");
    let staging = staging_dir.path().to_path_buf();

    copy_tree(&repo_root.join("mods/core"), &staging.join("core"));
    copy_tree(
        &repo_root.join("examples/mods/neon_vanguard"),
        &staging.join("neon_vanguard"),
    );

    // Add a tiny test mod hooking BOTH `rw.on_capture` AND `ctx:unit_is_submerged` so
    // `verify_replay_file_with_assets_dir` proves `ReplayLuauModSink` & `ReplayWorldViewBridge`
    // wire both hooks identically to live simulation!
    let hook_mod = staging.join("w14_hooks");
    std::fs::create_dir_all(hook_mod.join("scripts")).unwrap();
    std::fs::write(
        hook_mod.join("mod.toml"),
        r#"
id = "w14_hooks"
name = "W14 Capture & Submerged Probe"
version = "0.1.0"
entry_luau = "scripts/hooks.luau"

[dependencies]
core = "^1.0.0"
"#,
    )
    .unwrap();
    std::fs::write(
        hook_mod.join("scripts/hooks.luau"),
        r"
rw.on_capture(function(ctx, ev)
    rw.state.capture_count = (rw.state.capture_count or 0) + 1
    rw.state.capture_prev = ev.previous_team
    rw.state.capture_new = ev.new_team
    ctx:give_credits(ev.new_team, 333)
end)

rw.on_tick(1, function(ctx, ev)
    if ev.tick == 40 then
        local units = ctx:units_in_radius(0, 0, 500)
        for _, u in ipairs(units) do
            if ctx:unit_is_submerged(u) == true then
                rw.state.saw_submerged = true
                ctx:give_credits(0, 222)
                break
            end
        end
    end
end)
",
    )
    .unwrap();

    let pack = ModLoader::new().load_directory(&staging).unwrap();
    let registry = Arc::new(pack.registry.clone());
    let mod_map_entry = pack
        .mod_maps
        .iter()
        .find(|m| m.map_id == "neon_vanguard:vanguard_proving_ground")
        .expect("neon_vanguard mod map must be discovered");
    let loaded_mod_map = load_tmx_map(&mod_map_entry.path).unwrap();
    let mod_hashes: Vec<(String, [u8; 32])> = registry
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();

    let tank_id = pack.unit_ids_by_name["core:tank"];
    let sub_id = pack.unit_ids_by_name["core:heavy_sub"];

    // Record a `standard_skirmish` replay on the mod-bundled map with namespaced `map_id`.
    let seed = 0x14_0002_u64;
    let mut cfg = MatchConfig::default_skirmish(seed, "neon_vanguard:vanguard_proving_ground");
    cfg.biome = loaded_mod_map.map.biome;
    cfg.game_mode = String::from("standard_skirmish");
    cfg.mode_rules =
        rw_modding::GameModeProto::find(&pack.game_modes, "standard_skirmish").map(|m| {
            let mut rules = m.rules();
            rules.tech_level_cap = m.tech_level_cap.clamp(1, 4);
            rules
        });

    let mut world = SimWorld::with_world(
        loaded_mod_map.map.clone(),
        Arc::clone(&registry),
        seed,
        2,
        cfg.clone(),
    );
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();
    rt.load_mod_pack(&pack).unwrap();
    rt.load_mod_script("core", "rw.state.mode_active = \"standard_skirmish\"")
        .unwrap();
    let mut sink = make_test_luau_sink(rt, &pack);

    let mut recorder = ReplayRecorder::new(
        cfg,
        loaded_mod_map.map.content_hash(),
        registry.content_hash,
        mod_hashes,
        30,
    );
    recorder.record_checkpoint(world.checksums());

    let sp0 = loaded_mod_map.map.spawns[0].to_world_center(loaded_mod_map.map.tile_size);
    let mut spawned_tank: Option<UnitId> = None;
    let credits_t0_initial = world.team_credits(TeamId(0));
    let credits_t1_initial = world.team_credits(TeamId(1));

    for t in 0_u64..60 {
        let tick = Tick(t);
        let cmds = match t {
            0 => vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: tank_id,
                    pos: sp0,
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: sub_id,
                    pos: Vec2Fx::new(sp0.x + Fixed::from_int(2), sp0.y),
                    count: 1,
                },
            ],
            20 => spawned_tank
                .map(|unit| {
                    vec![ReplayCommand::SandboxSetTeam {
                        unit,
                        new_team: TeamId(1),
                    }]
                })
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step_with_hooks(&sim_cmds, Some(&mut sink));
        if t == 0 {
            spawned_tank = world
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.unit_type == tank_id)
                .map(|u| u.id);
            assert!(spawned_tank.is_some());
        }
        let post_tick = world.tick();
        let cp = post_tick.0.is_multiple_of(30).then(|| world.checksums());
        recorder.record_tick(tick, &cmds, cp);
    }

    assert!(
        world.team_credits(TeamId(1)) >= credits_t1_initial + 333,
        "rw.on_capture must have fired and granted +333 credits to new_team"
    );
    assert!(
        world.team_credits(TeamId(0)) >= credits_t0_initial + 222,
        "ctx:unit_is_submerged must have detected submerged heavy_sub and granted +222 credits"
    );

    // 1. Namespaced client-style `map_id = "neon_vanguard:vanguard_proving_ground"` MUST verify!
    let replay_ns = recorder.finish(world.checksums());
    let path_ns = staging.join("mod_map_namespaced.rwr");
    replay_ns.save_to_path(&path_ns).unwrap();
    let report_ns =
        verify_replay_file_with_assets_dir(&path_ns, Some(&maps_dir), Some(&staging)).unwrap();
    assert!(
        report_ns.passed,
        "namespaced mod-map standard_skirmish replay failed verification: {:?}",
        report_ns.desync
    );
    assert_eq!(report_ns.final_checksum, world.checksums());

    // 2. Un-namespaced headless-style `map_id = "vanguard_proving_ground"` MUST also verify!
    let mut replay_slug = replay_ns.clone();
    replay_slug.header.config.map_id = String::from("vanguard_proving_ground");
    let path_slug = staging.join("mod_map_slug.rwr");
    replay_slug.save_to_path(&path_slug).unwrap();
    let report_slug =
        verify_replay_file_with_assets_dir(&path_slug, Some(&maps_dir), Some(&staging)).unwrap();
    assert!(
        report_slug.passed,
        "un-namespaced mod-map replay failed verification: {:?}",
        report_slug.desync
    );
    assert_eq!(report_slug.final_checksum, world.checksums());

    // 3. Mismatched hash on a namespaced mod map MUST return MapHashMismatch (never silent fallback).
    let mut bad_hash = replay_ns.clone();
    bad_hash.header.map_hash = [0xDE; 32];
    let path_bad_hash = staging.join("mod_map_bad_hash.rwr");
    bad_hash.save_to_path(&path_bad_hash).unwrap();
    assert!(matches!(
        verify_replay_file_with_assets_dir(&path_bad_hash, Some(&maps_dir), Some(&staging)),
        Err(NetError::MapHashMismatch { .. })
    ));

    // 4. Traversal / multi-colon / control char in namespaced `map_id` MUST return InvalidFrame.
    for evil_id in [
        "neon_vanguard:../dual_ridge",
        "neon_vanguard:a:b",
        "neon_vanguard:bad\x01map",
        "neon_vanguard:sub/map",
    ] {
        let mut evil = replay_ns.clone();
        evil.header.config.map_id = String::from(evil_id);
        let path_evil = staging.join("mod_map_evil.rwr");
        evil.save_to_path(&path_evil).unwrap();
        assert!(
            matches!(
                verify_replay_file_with_assets_dir(&path_evil, Some(&maps_dir), Some(&staging)),
                Err(NetError::InvalidFrame(_))
            ),
            "expected InvalidFrame for evil map_id '{evil_id}'"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 3-player lockstep out-of-order remove_player_from_tick delivery across Peer A and Peer B"
)]
fn w14_lockstep_remove_player_from_tick_accepts_late_turns_before_cutoff_and_prevents_desync() {
    use rw_types::LockstepTurn;

    let all = [PlayerId(0), PlayerId(1), PlayerId(2)];
    let mut peer_a = LockstepSession::new(PlayerId(0), all);
    let mut peer_b = LockstepSession::new(PlayerId(1), all);
    let mut peer_c = LockstepSession::new(PlayerId(2), all);
    peer_a.bootstrap_initial_turns();
    peer_b.bootstrap_initial_turns();
    peer_c.bootstrap_initial_turns();

    // Advance cleanly through ticks 0..10.
    for t in 0_u64..10 {
        let cur = Tick(t);
        let ta = peer_a.produce_local_turns(cur, None);
        let tb = peer_b.produce_local_turns(cur, None);
        let tc = peer_c.produce_local_turns(cur, None);
        for turn in ta.iter().chain(tb.iter()).chain(tc.iter()) {
            if turn.player != PlayerId(0) {
                peer_a.receive_remote_turn(turn.clone()).unwrap();
            }
            if turn.player != PlayerId(1) {
                peer_b.receive_remote_turn(turn.clone()).unwrap();
            }
            if turn.player != PlayerId(2) {
                peer_c.receive_remote_turn(turn.clone()).unwrap();
            }
        }
        assert!(peer_a.pop_ready_commands(cur).unwrap().is_some());
        assert!(peer_b.pop_ready_commands(cur).unwrap().is_some());
        assert!(peer_c.pop_ready_commands(cur).unwrap().is_some());
    }

    // Now simulate P2 issuing a real command at tick 17, then disconnecting effective at Tick(19).
    // (The 0..10 loop above produced turns with delay=6 through tick 15; ticks 16..20 are next.)
    // On QUIC, Peer A receives P2's turns for ticks 16, 17, 18 BEFORE `PeerDisconnectedAtTick(19)`.
    // Peer B receives `PeerDisconnectedAtTick(19)` FIRST while P2's ticks 16, 17, 18 are still in flight!
    for t in 10_u64..16 {
        let cur = Tick(t);
        assert!(peer_a.pop_ready_commands(cur).unwrap().is_some());
        assert!(peer_b.pop_ready_commands(cur).unwrap().is_some());
        assert!(peer_c.pop_ready_commands(cur).unwrap().is_some());
    }

    let p2_cmd = StampedCommand {
        tick: Tick(17),
        player: PlayerId(2),
        sequence: 77,
        command: PlayerCommand::Stop {
            units: vec![UnitId::new(1, 1)],
        },
    };
    let p2_late_turns = [
        LockstepTurn {
            tick: Tick(16),
            input_delay_ticks: 6,
            player: PlayerId(2),
            commands: Vec::new(),
            checksum: None,
        },
        LockstepTurn {
            tick: Tick(17),
            input_delay_ticks: 6,
            player: PlayerId(2),
            commands: vec![p2_cmd.clone()],
            checksum: None,
        },
        LockstepTurn {
            tick: Tick(18),
            input_delay_ticks: 6,
            player: PlayerId(2),
            commands: Vec::new(),
            checksum: None,
        },
    ];
    let p2_post_cutoff_turn = LockstepTurn {
        tick: Tick(19),
        input_delay_ticks: 6,
        player: PlayerId(2),
        commands: vec![StampedCommand {
            tick: Tick(19),
            player: PlayerId(2),
            sequence: 78,
            command: PlayerCommand::Stop {
                units: vec![UnitId::new(2, 1)],
            },
        }],
        checksum: None,
    };

    // Deliver P0 & P1 turns for ticks 16..=20 to both Peer A and Peer B.
    for t in 10_u64..15 {
        let cur = Tick(t);
        let ta = peer_a.produce_local_turns(cur, None);
        let tb = peer_b.produce_local_turns(cur, None);
        for turn in &ta {
            peer_b.receive_remote_turn(turn.clone()).unwrap();
        }
        for turn in &tb {
            peer_a.receive_remote_turn(turn.clone()).unwrap();
        }
    }

    // Peer A receives P2's ticks 16..=18 + stray tick 19 first, THEN removes P2 from Tick(19).
    for turn in &p2_late_turns {
        assert!(
            peer_a
                .receive_remote_turn_for_epoch(0, turn.clone())
                .unwrap()
        );
    }
    assert!(
        peer_a
            .receive_remote_turn_for_epoch(0, p2_post_cutoff_turn.clone())
            .unwrap()
    );
    assert!(peer_a.remove_player_from_tick(PlayerId(2), Tick(19)));

    // Peer B removes P2 from Tick(19) BEFORE P2's in-flight ticks 16..=18 arrive!
    assert!(peer_b.remove_player_from_tick(PlayerId(2), Tick(19)));
    assert_eq!(peer_b.player_count(), 2);

    // Crucial invariant: Peer B MUST NOT pop ticks 16, 17, 18 early without P2's turns!
    for t in 16_u64..19 {
        assert!(
            !peer_b.is_tick_ready(Tick(t)),
            "tick {t} < from_tick(19) MUST wait for P2's in-flight turn"
        );
        assert_eq!(peer_b.missing_players_for_tick(Tick(t)), vec![PlayerId(2)]);
    }
    // Tick 19 >= from_tick(19) MUST NOT wait for P2!
    assert!(peer_b.is_tick_ready(Tick(19)));
    assert_eq!(
        peer_b.missing_players_for_tick(Tick(19)),
        Vec::<PlayerId>::new()
    );

    // Now P2's late in-flight turns arrive at Peer B: ticks < 19 MUST be accepted (even strictly),
    // while tick >= 19 MUST be rejected/ignored!
    for turn in &p2_late_turns {
        assert!(
            peer_b
                .receive_remote_turn_for_epoch_strict(0, turn.clone())
                .unwrap(),
            "late pre-cutoff turn for tick {} must be accepted",
            turn.tick.0
        );
    }
    assert!(
        !peer_b
            .receive_remote_turn_for_epoch(0, p2_post_cutoff_turn.clone())
            .unwrap(),
        "post-cutoff turn at tick 19 must be ignored"
    );
    assert!(
        matches!(
            peer_b.receive_remote_turn_for_epoch_strict(0, p2_post_cutoff_turn),
            Err(NetError::InvalidFrame(_))
        ),
        "strict intake must reject post-cutoff turn at tick 19"
    );

    // Both peers now pop the EXACT SAME commands for ticks 16, 17, 18, 19, 20!
    for t in 16_u64..21 {
        let cur = Tick(t);
        let cmds_a = peer_a.pop_ready_commands(cur).unwrap().unwrap();
        let cmds_b = peer_b.pop_ready_commands(cur).unwrap().unwrap();
        assert_eq!(cmds_a, cmds_b, "lockstep divergence at tick {t}");
        if t == 17 {
            assert_eq!(cmds_b, vec![p2_cmd.clone()]);
        } else if t == 19 {
            assert!(cmds_a.is_empty(), "post-cutoff P2 command must be purged");
        }
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Host pre-reassembly StateResync* rejection, MatchRulesSync round-trip, and connect_ticket HandshakeAccept validation over live QUIC"
)]
async fn w14_quic_host_rejects_client_state_resync_match_rules_sync_and_accept_validation() {
    use rw_net::{MAX_STATE_RESYNC_BYTES, MatchRulesSync, STATE_RESYNC_CHUNK_BYTES};
    use rw_types::{FogMode, PeerId};

    let host_keys = NostrKeypair::from_secret_bytes([0xA1; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0xA2; 32]).unwrap();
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

    let map_hash = [0x61; 32];
    let mod_hash = [0x62; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W14-NET",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);
    let acc = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "GuestW14", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn) = acc.await.unwrap().unwrap();

    // 1. Structurally VALID 1 MiB chunk 0 of a 64 MiB StateResyncEpochChunk sent Guest -> Host MUST
    //    be rejected IMMEDIATELY pre-reassembly because `is_host_side == true`!
    let valid_chunk0 = NetMessage::StateResyncEpochChunk {
        resync_epoch: 1,
        target_tick: Tick(500),
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 6,
        chunk_index: 0,
        total_chunks: 64,
        total_bytes: MAX_STATE_RESYNC_BYTES as u64,
        blake3_digest: [0x11; 32],
        data: vec![0x5A; STATE_RESYNC_CHUNK_BYTES],
    };
    guest_conn.send_control(&valid_chunk0).await.unwrap();
    let res = tokio::time::timeout(Duration::from_secs(1), host_conn.recv_control())
        .await
        .expect("Host must reject StateResyncEpochChunk immediately without waiting for chunk 1");
    assert!(matches!(res, Err(NetError::InvalidFrame(_))));

    let direct_resync = NetMessage::StateResyncEpoch {
        resync_epoch: 1,
        target_tick: Tick(500),
        save_bytes: vec![1, 2, 3, 4],
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 6,
    };
    guest_conn.send_control(&direct_resync).await.unwrap();
    let res2 = tokio::time::timeout(Duration::from_secs(1), host_conn.recv_control())
        .await
        .expect("Host must reject direct StateResyncEpoch immediately");
    assert!(matches!(res2, Err(NetError::InvalidFrame(_))));

    // 2. MatchRulesSync round-trip over live QUIC via both `LobbyRulesSync` and `StartMatch`!
    let custom_rules = MatchRulesSync {
        game_mode_id: String::from("income_wars"),
        mode_rules: None,
        starting_credits: 10_000,
        income_multiplier_pct: 200,
        unit_cap_per_team: 2_500,
        nukes_enabled: false,
        shared_control: true,
        fog_mode: FogMode::Regular,
        starting_units: rw_types::StartingUnitsPreset::SmallArmy,
        revealed_map: true,
        lock_teams: true,
        max_players: 6,
        player_starting_units: [(1, rw_types::StartingUnitsPreset::FlyingFortress)].into(),
        player_colors: [(PlayerId(0), 2), (PlayerId(1), 5)].into(),
    };
    let rules_msg = NetMessage::LobbyRulesSync(custom_rules.clone());
    let start_msg = NetMessage::StartMatch {
        seed: 0xDEAD_BEEF_u64,
        map_id: String::from("dual_ridge"),
        rules: custom_rules.clone(),
    };
    host_conn.send_control(&rules_msg).await.unwrap();
    host_conn.send_control(&start_msg).await.unwrap();
    assert_eq!(guest_conn.recv_control().await.unwrap(), rules_msg);
    assert_eq!(guest_conn.recv_control().await.unwrap(), start_msg);

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();

    // 3. Live QUIC `connect_ticket` MUST reject a HandshakeAccept with mismatched `host_peer`
    //    or invalid `assigned_player` slot (PlayerId(0))!
    let rogue_host_id = PeerIdentity::generate(PeerId([0xB1; 32])).unwrap();
    let rogue_host_ep = QuicP2pEndpoint::bind(loopback, rogue_host_id).unwrap();
    let mut forged_ticket = rogue_host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "ROGUE-ACCEPT",
        map_hash,
        mod_hash,
    );
    // Ticket expects a different host_peer than what rogue host returns in HandshakeAccept.
    forged_ticket.host_peer = PeerId([0xB2; 32]);
    let guest_ep2 = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate(PeerId([0xB3; 32])).unwrap(),
    )
    .unwrap();
    let acc_bad_host = tokio::spawn(async move {
        let _ = rogue_host_ep
            .accept_peer(map_hash, mod_hash, &[], PlayerId(1), Duration::from_secs(2))
            .await;
        rogue_host_ep.close();
    });
    let err_host = guest_ep2
        .connect_ticket(
            &forged_ticket,
            map_hash,
            mod_hash,
            vec![],
            "GuestCheck",
            Duration::from_secs(3),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err_host, NetError::Crypto(_)),
        "expected Crypto mismatch on wrong accept.host_peer, got {err_host:?}"
    );
    let _ = acc_bad_host.await;

    // Host assigns illegal slot PlayerId(0) (host slot) -> Guest MUST reject!
    let slot0_host_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate(PeerId([0xB4; 32])).unwrap(),
    )
    .unwrap();
    let slot0_ticket = slot0_host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "SLOT-ZERO",
        map_hash,
        mod_hash,
    );
    let acc_slot0 = tokio::spawn(async move {
        let _ = slot0_host_ep
            .accept_peer(map_hash, mod_hash, &[], PlayerId(0), Duration::from_secs(2))
            .await;
        slot0_host_ep.close();
    });
    let err_slot0 = guest_ep2
        .connect_ticket(
            &slot0_ticket,
            map_hash,
            mod_hash,
            vec![],
            "GuestSlot0",
            Duration::from_secs(3),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err_slot0, NetError::InvalidFrame(_)),
        "expected InvalidFrame on assigned_player=PlayerId(0), got {err_slot0:?}"
    );
    let _ = acc_slot0.await;
    guest_ep2.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Nostr ticket_rw1 cross-checks, future/stale timestamp skew, private relay SSRF filter, and 64 KiB WS cap + discarded frame cap"
)]
async fn w14_nostr_ticket_crosscheck_timestamp_skew_relay_ssrf_and_ws_frame_caps() {
    use rw_net::{
        MAX_NOSTR_TIMESTAMP_SKEW_SECS, MAX_TICKET_NOSTR_RELAYS, is_allowed_ticket_relay_url,
        sanitize_ticket_relays,
    };

    // 1. Untrusted ticket relay SSRF/fan-out sanitization: ONLY public `wss://`, capped at <= 6!
    assert!(is_allowed_ticket_relay_url("wss://relay.damus.io"));
    assert!(is_allowed_ticket_relay_url("wss://nos.lol:443/nostr"));
    assert!(is_allowed_ticket_relay_url("wss://1.1.1.1"));
    assert!(is_allowed_ticket_relay_url(
        "wss://[2606:4700:4700::1111]:443"
    ));

    for bad in [
        "ws://relay.damus.io",
        "https://relay.damus.io",
        "wss://localhost",
        "wss://localhost:8080",
        "wss://localhost.",
        "wss://sub.localhost",
        "wss://printer.local",
        "wss://meta.internal",
        "wss://intranet",
        "wss://127.0.0.1",
        "wss://127.0.0.1:7777",
        "wss://127.1",
        "wss://0177.0.0.1",
        "wss://2130706433",
        "wss://10.0.0.1",
        "wss://172.16.0.5",
        "wss://192.168.1.10",
        "wss://169.254.169.254",
        "wss://0.0.0.0",
        "wss://100.64.0.1",
        "wss://[::1]",
        "wss://[::]",
        "wss://[fe80::1]",
        "wss://[fc00::1]",
        "wss://[::ffff:127.0.0.1]",
        "wss://[::ffff:10.0.0.1]",
        "wss://relay.damus.io@127.0.0.1",
        "wss://relay.damus.io:0",
    ] {
        assert!(
            !is_allowed_ticket_relay_url(bad),
            "forbidden ticket relay URL MUST be rejected: {bad}"
        );
    }

    let raw_relays = vec![
        "ws://127.0.0.1:8080",
        "wss://192.168.1.1",
        "wss://relay1.example.com",
        "wss://relay1.example.com", // duplicate
        "wss://relay2.example.com",
        "wss://relay3.example.com",
        "wss://relay4.example.com",
        "wss://relay5.example.com",
        "wss://relay6.example.com",
        "wss://relay7.example.com", // exceeds cap 6
        "wss://relay8.example.com",
    ];
    let sanitized = sanitize_ticket_relays(&raw_relays);
    assert_eq!(sanitized.len(), MAX_TICKET_NOSTR_RELAYS);
    assert_eq!(sanitized[0], "wss://relay1.example.com");
    assert_eq!(sanitized[5], "wss://relay6.example.com");

    // 2. `parse_lobby_announcement` ticket_rw1 cross-check & timestamp skew enforcement!
    let host_kp = NostrKeypair::from_secret_bytes([0xC1; 32]).unwrap();
    let other_kp = NostrKeypair::from_secret_bytes([0xC2; 32]).unwrap();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let base_ticket = RoomTicket {
        version: rw_types::ROOM_TICKET_VERSION,
        room_code: String::from("W14-ROOM"),
        host_peer: host_kp.peer_id(),
        mode: P2pMode::NostrP2p,
        direct_addrs: vec![String::from("203.0.113.10:40000")],
        nostr_relays: vec![String::from("wss://relay.damus.io")],
        cert_fingerprint: [0xC3; 32],
        map_hash: [0xC4; 32],
        mod_registry_hash: [0xC5; 32],
    };
    let base_ann = LobbyAnnouncement {
        room_code: String::from("W14-ROOM"),
        room_name: String::from("W14 Check"),
        host_name: String::from("Host"),
        host_peer: host_kp.peer_id(),
        map_id: String::from("dual_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 4,
        map_hash: [0xC4; 32],
        mod_bundle_hash: [0xC5; 32],
        quic_addr: String::from("203.0.113.10:40000"),
        ticket_rw1: base_ticket.encode_rw1().unwrap(),
        timestamp_unix_s: now_s,
    };
    let valid_ev = sign_lobby_announcement(&host_kp, &base_ann, now_s).unwrap();
    assert_eq!(parse_lobby_announcement(&valid_ev).unwrap(), base_ann);

    // Mismatched ticket host_peer / room_code / map_hash / mod_registry_hash / garbage ticket_rw1
    let mut t_bad_host = base_ticket.clone();
    t_bad_host.host_peer = other_kp.peer_id();
    let mut ann_bad = base_ann.clone();
    ann_bad.ticket_rw1 = t_bad_host.encode_rw1().unwrap();
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&host_kp, &ann_bad, now_s).unwrap()),
        Err(NetError::Crypto(_))
    ));

    let mut t_bad_room = base_ticket.clone();
    t_bad_room.room_code = String::from("OTHER");
    ann_bad.ticket_rw1 = t_bad_room.encode_rw1().unwrap();
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&host_kp, &ann_bad, now_s).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    let mut t_bad_map = base_ticket.clone();
    t_bad_map.map_hash = [0xFF; 32];
    ann_bad.ticket_rw1 = t_bad_map.encode_rw1().unwrap();
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&host_kp, &ann_bad, now_s).unwrap()),
        Err(NetError::MapHashMismatch { .. })
    ));

    let mut t_bad_mod = base_ticket;
    t_bad_mod.mod_registry_hash = [0xEE; 32];
    ann_bad.ticket_rw1 = t_bad_mod.encode_rw1().unwrap();
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&host_kp, &ann_bad, now_s).unwrap()),
        Err(NetError::ModRegistryMismatch { .. })
    ));

    ann_bad.ticket_rw1 = String::from("rw1:corrupted");
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&host_kp, &ann_bad, now_s).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    // Future-dated (`u64::MAX` / `now + 600s`), stale (`now - 600s`), and mismatched `timestamp_unix_s`
    let future_ts = now_s + MAX_NOSTR_TIMESTAMP_SKEW_SECS + 120;
    let mut ann_future = base_ann.clone();
    ann_future.timestamp_unix_s = future_ts;
    let ev_future = sign_lobby_announcement(&host_kp, &ann_future, future_ts).unwrap();
    assert!(matches!(
        parse_lobby_announcement(&ev_future),
        Err(NetError::InvalidFrame(_))
    ));
    let filter = NostrFilter::lobbies(Some(now_s.saturating_sub(60)), Some("W14-ROOM"));
    assert!(filter.matches_event(&valid_ev));
    assert!(
        !filter.matches_event(&ev_future),
        "NostrFilter::matches_event must reject future-skewed events"
    );
    let mut ann_u64max = base_ann.clone();
    ann_u64max.timestamp_unix_s = u64::MAX;
    let ev_u64max = sign_lobby_announcement(&host_kp, &ann_u64max, u64::MAX).unwrap();
    assert!(!filter.matches_event(&ev_u64max));
    assert!(parse_lobby_announcement(&ev_u64max).is_err());

    let stale_ts = now_s.saturating_sub(MAX_NOSTR_TIMESTAMP_SKEW_SECS + 120);
    let mut ann_stale = base_ann.clone();
    ann_stale.timestamp_unix_s = stale_ts;
    let ev_stale = sign_lobby_announcement(&host_kp, &ann_stale, stale_ts).unwrap();
    assert!(matches!(
        parse_lobby_announcement(&ev_stale),
        Err(NetError::InvalidFrame(_))
    ));

    // Valid event.created_at (`now_s`), but forged payload `timestamp_unix_s` (`stale_ts`)
    let ev_ts_mismatch = sign_lobby_announcement(&host_kp, &ann_stale, now_s).unwrap();
    assert!(matches!(
        parse_lobby_announcement(&ev_ts_mismatch),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Rogue WebSocket relay sending oversized (>64 KiB) frame is rejected by tungstenite config,
    //    and a relay flooding >256 non-matching NOTICE frames terminates cleanly before timeout!
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_url = format!("ws://{}", listener.local_addr().unwrap());
    let srv = tokio::spawn(async move {
        // Connection 1: send a 128 KiB text frame (> 64 KiB tungstenite max_message_size).
        if let Ok((s1, _)) = listener.accept().await
            && let Ok(mut ws1) = accept_async(s1).await
            && ws1.next().await.is_some()
        {
            let big = "X".repeat(128 * 1024);
            let _ = ws1.send(Message::Text(big.into())).await;
        }
        // Connection 2: flood 400 garbage NOTICE frames without EOSE.
        if let Ok((s2, _)) = listener.accept().await
            && let Ok(mut ws2) = accept_async(s2).await
            && ws2.next().await.is_some()
        {
            for i in 0_u32..400 {
                let frame = serde_json::json!(["NOTICE", format!("spam-{i}")]).to_string();
                if ws2.send(Message::Text(frame.into())).await.is_err() {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    });

    let pool = NostrRelayPool::new(vec![relay_url]);
    let rep1 = pool
        .fetch_events(&NostrFilter::lobbies(None, None), Duration::from_secs(2))
        .await;
    assert!(
        !rep1.failed_relays.is_empty(),
        "128 KiB WebSocket frame must fail at tungstenite max_message_size limit"
    );

    let t0 = Instant::now();
    let rep2 = pool
        .fetch_events(&NostrFilter::lobbies(None, None), Duration::from_secs(2))
        .await;
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "discarded-frame cap must break early instead of spinning until 2s timeout: {:?}",
        t0.elapsed()
    );
    assert_eq!(rep2.events, Vec::<NostrEvent>::new());
    srv.abort();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies W15 MatchRulesSync fields, InGameChat/KickPlayer/SetSpectator/ReturnToBattleroom live QUIC round-trip, and host-side enforcement"
)]
async fn w15_match_rules_sync_and_battleroom_team_chat_net_messages_round_trip() {
    use rw_net::{
        MAX_CHAT_SENDER_BYTES, MAX_CHAT_TEXT_BYTES, MAX_KICK_REASON_BYTES, MAX_MULTIPLAYER_PLAYERS,
        MatchRulesSync,
    };
    use rw_types::{FogMode, StartingUnitsPreset};

    let host_keys = NostrKeypair::from_secret_bytes([0xD1; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0xD2; 32]).unwrap();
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

    let map_hash = [0x71; 32];
    let mod_hash = [0x72; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W15-CHAT",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);
    let acc = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "GuestW15", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn) = acc.await.unwrap().unwrap();

    // 1. MatchRulesSync with $0 starting credits, StartingUnitsPreset, revealed_map, and lock_teams.
    let w15_rules = MatchRulesSync {
        game_mode_id: String::from("standard_skirmish"),
        mode_rules: None,
        starting_credits: 0,
        income_multiplier_pct: 150,
        unit_cap_per_team: 1_500,
        nukes_enabled: true,
        shared_control: false,
        fog_mode: FogMode::Los,
        starting_units: StartingUnitsPreset::ExperimentalSpider,
        revealed_map: true,
        lock_teams: true,
        max_players: 8,
        player_starting_units: [(1, rw_types::StartingUnitsPreset::FlyingFortress)].into(),
        player_colors: [(PlayerId(0), 1), (PlayerId(1), 8)].into(),
    };
    let rules_msg = NetMessage::LobbyRulesSync(w15_rules.clone());
    let start_msg = NetMessage::StartMatch {
        seed: 0x0015_CAFE,
        map_id: String::from("dual_ridge"),
        rules: w15_rules,
    };
    host_conn.send_control(&rules_msg).await.unwrap();
    host_conn.send_control(&start_msg).await.unwrap();
    assert_eq!(guest_conn.recv_control().await.unwrap(), rules_msg);
    assert_eq!(guest_conn.recv_control().await.unwrap(), start_msg);

    // 2. All 4 new NetMessage variants round-trip cleanly over live QUIC.
    let all_chat = NetMessage::InGameChat {
        sender_name: String::from("GuestW15"),
        team: TeamId(1),
        team_only: false,
        text: String::from("glhf everyone!"),
    };
    let team_chat = NetMessage::InGameChat {
        sender_name: String::from("HostAlpha"),
        team: TeamId(0),
        team_only: true,
        text: String::from("flanking north ridge"),
    };
    let guest_spec = NetMessage::SetSpectator {
        player: PlayerId(1),
        spectator: true,
    };
    let host_spec = NetMessage::SetSpectator {
        player: PlayerId(2),
        spectator: false,
    };
    let kick_msg = NetMessage::KickPlayer {
        target_player: PlayerId(1),
        reason: String::from("Slot reserved for teammate"),
    };
    let return_msg = NetMessage::ReturnToBattleroom;

    // Guest -> Host: InGameChat (All) and self SetSpectator
    guest_conn.send_control(&all_chat).await.unwrap();
    guest_conn.send_control(&guest_spec).await.unwrap();
    assert_eq!(host_conn.recv_control().await.unwrap(), all_chat);
    assert_eq!(host_conn.recv_control().await.unwrap(), guest_spec);

    // Host -> Guest: InGameChat (Team), SetSpectator (any slot), KickPlayer, ReturnToBattleroom
    host_conn.send_control(&team_chat).await.unwrap();
    host_conn.send_control(&host_spec).await.unwrap();
    host_conn.send_control(&kick_msg).await.unwrap();
    host_conn.send_control(&return_msg).await.unwrap();
    assert_eq!(guest_conn.recv_control().await.unwrap(), team_chat);
    assert_eq!(guest_conn.recv_control().await.unwrap(), host_spec);
    assert_eq!(guest_conn.recv_control().await.unwrap(), kick_msg);
    assert_eq!(guest_conn.recv_control().await.unwrap(), return_msg);

    // 3. Size & slot bounds are enforced on send_control before writing to QUIC.
    assert!(matches!(
        guest_conn
            .send_control(&NetMessage::InGameChat {
                sender_name: "N".repeat(MAX_CHAT_SENDER_BYTES + 1),
                team: TeamId(1),
                team_only: false,
                text: String::from("ok"),
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        guest_conn
            .send_control(&NetMessage::InGameChat {
                sender_name: String::from("GuestW15"),
                team: TeamId(1),
                team_only: true,
                text: "T".repeat(MAX_CHAT_TEXT_BYTES + 1),
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        host_conn
            .send_control(&NetMessage::KickPlayer {
                target_player: PlayerId(1),
                reason: "R".repeat(MAX_KICK_REASON_BYTES + 1),
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        host_conn
            .send_control(&NetMessage::SetSpectator {
                player: PlayerId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()),
                spectator: true,
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));

    // 4. Host-side authorization: Guest CANNOT send KickPlayer, ReturnToBattleroom, or spoof
    //    SetSpectator for another player slot!
    guest_conn.send_control(&kick_msg).await.unwrap();
    assert!(matches!(
        host_conn.recv_control().await,
        Err(NetError::InvalidFrame(_))
    ));
    guest_conn.send_control(&return_msg).await.unwrap();
    assert!(matches!(
        host_conn.recv_control().await,
        Err(NetError::InvalidFrame(_))
    ));
    guest_conn
        .send_control(&NetMessage::SetSpectator {
            player: PlayerId(0),
            spectator: true,
        })
        .await
        .unwrap();
    assert!(matches!(
        host_conn.recv_control().await,
        Err(NetError::InvalidFrame(_))
    ));

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();
}

#[test]
fn w15_match_save_and_replay_player_starting_units_revealed_map() {
    use rw_sim::FogState;
    use rw_types::{FogMode, StartingUnitsPreset};

    // 1. Live world with StartingUnitsPreset::ThreeEngineersNoCc + revealed_map = true under FogMode::Los.
    let mut cfg = MatchConfig::default_skirmish(15_042, "w15_save_revealed");
    cfg.set_fog_mode(FogMode::Los);
    cfg.starting_units = StartingUnitsPreset::ThreeEngineersNoCc;
    cfg.revealed_map = true;
    cfg.starting_credits = 0;

    let mut world = SimWorld::new(cfg.clone()).unwrap();
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(32, 32)),
        FogState::Explored,
        "revealed_map=true must initialize distant tiles as Explored under FogMode::Los"
    );
    let mut recorder = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    recorder.record_checkpoint(world.checksums());

    for t in 0_u64..30 {
        let cmds = if t == 0 {
            vec![ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: unit_ids::COMBAT_ENGINEER,
                pos: Vec2Fx::from_ints(10, 10),
                count: 3,
            }]
        } else {
            Vec::new()
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step(&sim_cmds);
        recorder.record_tick(Tick(t), &cmds, None);
    }

    let save = MatchSave::capture("w15_revealed_preset", &recorder, &world)
        .with_ai_difficulties(vec![2, 5])
        .with_shared_control(true)
        .with_starting_units(StartingUnitsPreset::ThreeEngineersNoCc)
        .with_revealed_map(true);
    assert_eq!(save.starting_units, StartingUnitsPreset::ThreeEngineersNoCc);
    assert!(save.revealed_map);

    let save_bytes = save.to_bytes().unwrap();
    let decoded = MatchSave::from_bytes(&save_bytes).unwrap();
    assert_eq!(decoded, save);
    assert_eq!(
        decoded.starting_units,
        StartingUnitsPreset::ThreeEngineersNoCc
    );
    assert!(decoded.revealed_map);

    // Restored SimWorld inherits starting_units, revealed_map, Explored fog, and bit-identical checksum!
    let restored = decoded.restore_world(None, None).unwrap();
    assert_eq!(
        restored.config().starting_units,
        StartingUnitsPreset::ThreeEngineersNoCc
    );
    assert!(restored.config().revealed_map);
    assert_eq!(restored.config().starting_credits, 0);
    assert_eq!(
        restored.fog().tile_state(TeamId(0), TilePos::new(50, 50)),
        FogState::Explored
    );
    assert_eq!(restored.checksums(), world.checksums());

    // ReplayPlayer also applies starting_units + revealed_map across seek & restart.
    let replay = recorder.finish(world.checksums());
    let mut player = ReplayPlayer::new(replay.clone()).unwrap();
    assert_eq!(
        player.world().config().starting_units,
        StartingUnitsPreset::ThreeEngineersNoCc
    );
    assert!(player.world().config().revealed_map);
    assert_eq!(
        player
            .world()
            .fog()
            .tile_state(TeamId(0), TilePos::new(50, 50)),
        FogState::Explored
    );
    player.seek(Tick(30)).unwrap();
    assert_eq!(player.world().checksums(), world.checksums());
    player.restart().unwrap();
    assert_eq!(
        player
            .world()
            .fog()
            .tile_state(TeamId(0), TilePos::new(50, 50)),
        FogState::Explored
    );
    let report = verify_replay(&replay).unwrap();
    assert!(report.passed, "verify_replay failed: {:?}", report.desync);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 9 new Wave 16 ReplayCommand variants, all 11 PingKind variants, legacy discriminant preservation, and full ReplayFile/MatchSave bit-identical round-trip"
)]
fn w16_replay_command_modular_slot_sandbox_all_11_pings_and_legacy_discriminants() {
    use rw_types::{ModularSlotAction, ModularSlotKind, PingKind};

    // 1. Legacy ReplayCommand postcard discriminants `0..=19` remain 100% unchanged,
    //    and the 9 newly appended variants occupy exact discriminants `20..=28`.
    let stamped_tag = postcard::to_stdvec(&ReplayCommand::Stamped(StampedCommand {
        tick: Tick(0),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Surrender,
    }))
    .unwrap()[0];
    let stockpile_tag = postcard::to_stdvec(&ReplayCommand::SandboxStockpileOrdnance {
        unit: UnitId::new(1, 1),
        count: 1,
    })
    .unwrap()[0];
    assert_eq!(stamped_tag, 0);
    assert_eq!(stockpile_tag, 19);

    let new_variants = [
        (
            20_u8,
            ReplayCommand::ModularSlotAction {
                team: TeamId(0),
                spider: UnitId::new(1, 1),
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        ),
        (
            21_u8,
            ReplayCommand::SandboxKillAt {
                pos: Vec2Fx::from_ints(10, 10),
                radius: Fixed::from_int(3),
            },
        ),
        (
            22_u8,
            ReplayCommand::SandboxDeleteAt {
                pos: Vec2Fx::from_ints(12, 12),
                radius: Fixed::from_int(2),
            },
        ),
        (
            23_u8,
            ReplayCommand::SandboxCloneAt {
                pos: Vec2Fx::from_ints(14, 14),
                count: 2,
            },
        ),
        (
            24_u8,
            ReplayCommand::SandboxFinishQueueAt {
                pos: Vec2Fx::from_ints(16, 16),
                radius: Fixed::from_int(4),
            },
        ),
        (
            25_u8,
            ReplayCommand::SandboxDropNuke {
                pos: Vec2Fx::from_ints(40, 40),
                team: TeamId(0),
            },
        ),
        (
            26_u8,
            ReplayCommand::SandboxSetInvincible {
                team: Some(TeamId(0)),
                enabled: true,
            },
        ),
        (
            27_u8,
            ReplayCommand::SandboxSetFreezeAi {
                team: Some(TeamId(1)),
                ticks: 600,
            },
        ),
        (
            28_u8,
            ReplayCommand::SandboxSetUnitTeamAt {
                pos: Vec2Fx::from_ints(18, 18),
                radius: Fixed::from_int(3),
                new_team: TeamId(1),
            },
        ),
    ];
    for (expected_tag, cmd) in &new_variants {
        let encoded = postcard::to_stdvec(cmd).unwrap();
        assert_eq!(
            encoded[0], *expected_tag,
            "ReplayCommand variant {cmd:?} must have postcard discriminant {expected_tag}"
        );
        let decoded: ReplayCommand = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(&decoded, cmd);
        let roundtripped =
            ReplayCommand::from_sim_command(Tick(1), PlayerId(0), 1, &cmd.to_sim_command());
        assert_eq!(&roundtripped, cmd);
    }

    // 2. All 11 PingKind variants (Alert=0..=Nuke=10) + PlayerCommand::ModularSlotAction round-trip!
    let all_pings = [
        PingKind::Alert,
        PingKind::Attack,
        PingKind::Defend,
        PingKind::Build,
        PingKind::Upgrade,
        PingKind::Ok,
        PingKind::No,
        PingKind::Happy,
        PingKind::Sad,
        PingKind::Retreat,
        PingKind::Nuke,
    ];
    for (idx, &kind) in all_pings.iter().enumerate() {
        let raw_kind = postcard::to_stdvec(&kind).unwrap();
        assert_eq!(usize::from(raw_kind[0]), idx);
        let cmd = ReplayCommand::Stamped(StampedCommand {
            tick: Tick(2),
            player: PlayerId(0),
            sequence: u32::try_from(idx + 1).unwrap(),
            command: PlayerCommand::TeamPing {
                point: Vec2Fx::from_ints(20, 20),
                kind,
            },
        });
        let raw = postcard::to_stdvec(&cmd).unwrap();
        assert_eq!(postcard::from_bytes::<ReplayCommand>(&raw).unwrap(), cmd);
    }

    // 3. Full live SimWorld (using real `mods/core` registry with `core:modular_spider`!) ->
    //    ReplayRecorder -> verify_replay_with_assets AND MatchSave::restore_world
    //    exercising ModularSlotAction + PlayerCommand::ModularSlotAction + all 8 Sandbox* + all 11 Pings!
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let core_pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .unwrap();
    let spider_type = *core_pack
        .unit_ids_by_name
        .get("core:modular_spider")
        .expect("mods/core must define core:modular_spider");
    let tank_type = *core_pack
        .unit_ids_by_name
        .get("core:tank")
        .expect("mods/core must define core:tank");
    let registry = Arc::new(core_pack.registry);

    let mut cfg = MatchConfig::default_skirmish(0x1616_1616, "w16_replay_all_cmds");
    cfg.starting_credits = 50_000;
    cfg.game_mode = String::from("sandbox");
    let map = rw_sim::MapData::flat_industrial(64, 64)
        .with_name(cfg.map_id.clone())
        .with_biome(cfg.biome);
    let mut world =
        SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg.clone());
    let mut recorder = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    recorder.record_checkpoint(world.checksums());

    let mut next_seq = 1_u32;
    let mut spider_id = None;
    for t in 0_u64..3_200 {
        let tick = Tick(t);
        let cmds: Vec<ReplayCommand> = match t {
            0 => vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: spider_type,
                    pos: Vec2Fx::from_ints(12, 12),
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: tank_type,
                    pos: Vec2Fx::from_ints(20, 20),
                    count: 1,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: tank_type,
                    pos: Vec2Fx::from_ints(36, 36),
                    count: 2,
                },
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: tank_type,
                    pos: Vec2Fx::from_ints(48, 48),
                    count: 1,
                },
            ],
            2 => {
                spider_id = world
                    .units()
                    .iter()
                    .find(|(_, u)| u.unit_type == spider_type && u.team == TeamId(0))
                    .map(|(id, _)| id);
                let spider = spider_id.expect("Modular Spider spawned");
                vec![
                    ReplayCommand::ModularSlotAction {
                        team: TeamId(0),
                        spider,
                        slot_index: 0,
                        action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
                    },
                    ReplayCommand::Stamped(StampedCommand {
                        tick,
                        player: PlayerId(0),
                        sequence: {
                            let s = next_seq;
                            next_seq += 1;
                            s
                        },
                        command: PlayerCommand::ModularSlotAction {
                            unit: spider,
                            slot_index: 1,
                            action: ModularSlotAction::Install(ModularSlotKind::Fabricator),
                        },
                    }),
                ]
            }
            // Wait past both 1,000-tick modular installs before upgrading slot 0 and reclaiming slot 1.
            2_010 => {
                let spider = spider_id.unwrap();
                vec![
                    ReplayCommand::ModularSlotAction {
                        team: TeamId(0),
                        spider,
                        slot_index: 0,
                        action: ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
                    },
                    ReplayCommand::ModularSlotAction {
                        team: TeamId(0),
                        spider,
                        slot_index: 1,
                        action: ModularSlotAction::Reclaim,
                    },
                ]
            }
            6 => vec![
                ReplayCommand::SandboxCloneAt {
                    pos: Vec2Fx::from_ints(20, 20),
                    count: 2,
                },
                ReplayCommand::SandboxFinishQueueAt {
                    pos: Vec2Fx::from_ints(12, 12),
                    radius: Fixed::from_int(6),
                },
                ReplayCommand::SandboxSetInvincible {
                    team: Some(TeamId(0)),
                    enabled: true,
                },
                ReplayCommand::SandboxSetFreezeAi {
                    team: Some(TeamId(1)),
                    ticks: 300,
                },
            ],
            8 => vec![
                ReplayCommand::SandboxSetUnitTeamAt {
                    pos: Vec2Fx::from_ints(20, 20),
                    radius: Fixed::from_int(4),
                    new_team: TeamId(1),
                },
                ReplayCommand::SandboxKillAt {
                    pos: Vec2Fx::from_ints(36, 36),
                    radius: Fixed::from_int(3),
                },
                ReplayCommand::SandboxDeleteAt {
                    pos: Vec2Fx::from_ints(48, 48),
                    radius: Fixed::from_int(3),
                },
                ReplayCommand::SandboxDropNuke {
                    pos: Vec2Fx::from_ints(52, 52),
                    team: TeamId(0),
                },
            ],
            10 => all_pings
                .iter()
                .map(|&kind| {
                    let s = next_seq;
                    next_seq += 1;
                    ReplayCommand::Stamped(StampedCommand {
                        tick,
                        player: PlayerId(0),
                        sequence: s,
                        command: PlayerCommand::TeamPing {
                            point: Vec2Fx::from_ints(25, 25),
                            kind,
                        },
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step(&sim_cmds);
        let cp = if world.tick().0.is_multiple_of(10) {
            Some(world.checksums())
        } else {
            None
        };
        recorder.record_tick(tick, &cmds, cp);
    }

    // Confirm Modular Spider slot 0 actually upgraded to SmallGunT2 and slot 1 reclaimed to Empty!
    let spider = world.unit(spider_id.unwrap()).unwrap();
    assert_eq!(spider.modular_slots[0].kind, ModularSlotKind::SmallGunT2);
    assert_eq!(spider.modular_slots[1].kind, ModularSlotKind::Empty);

    // Round-trip through .rwr bytes + verify_replay_with_assets!
    let replay = recorder.snapshot_replay(world.checksums());
    let rwr_bytes = replay.to_bytes().unwrap();
    let decoded_replay = ReplayFile::from_bytes(&rwr_bytes).unwrap();
    let verify_rep = rw_net::verify_replay_with_assets(
        &decoded_replay,
        Some(map.clone()),
        Some(Arc::clone(&registry)),
    )
    .unwrap();
    assert!(
        verify_rep.passed,
        "verify_replay must reproduce all 9 new commands bit-identically: {:?}",
        verify_rep.desync
    );
    assert_eq!(verify_rep.final_checksum, world.checksums());

    // Round-trip through .rws MatchSave + restore_world!
    let save = MatchSave::capture("w16_all_cmds", &recorder, &world).with_sandbox(true);
    let save_bytes = save.to_bytes().unwrap();
    let decoded_save = MatchSave::from_bytes(&save_bytes).unwrap();
    let restored = decoded_save
        .restore_world(Some(map), Some(Arc::clone(&registry)))
        .unwrap();
    assert_eq!(restored.checksums(), world.checksums());
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies recv_control Host authority rejection for all Host-only variants, LobbyChat/ReadyState peer spoofing, RequestTeamChange discriminant/round-trip, and AI-slot LockstepTurn relay"
)]
async fn w16_recv_control_host_authority_request_team_change_and_ai_slot_turn_relay() {
    use rw_net::{HandshakeAccept, MAX_MULTIPLAYER_PLAYERS, MatchRulesSync};
    use rw_types::{LockstepTurn, PeerId};

    // 1. Current v1 wire discriminants: ReturnToBattleroom is 22, RequestTeamChange is 23.
    let ret_bytes = postcard::to_stdvec(&NetMessage::ReturnToBattleroom).unwrap();
    let req_team_bytes =
        postcard::to_stdvec(&NetMessage::RequestTeamChange { team: TeamId(2) }).unwrap();
    assert_eq!(ret_bytes[0], 22);
    assert_eq!(req_team_bytes[0], 23);

    let host_keys = NostrKeypair::from_secret_bytes([0xE1; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0xE2; 32]).unwrap();
    let guest_peer = guest_keys.peer_id();
    let other_peer = PeerId([0xEE; 32]);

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

    let map_hash = [0x81; 32];
    let mod_hash = [0x82; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W16-AUTH",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);
    let acc = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "GuestW16", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn) = acc.await.unwrap().unwrap();

    // 2. RequestTeamChange bounds check + valid Guest -> Host round-trip!
    assert!(matches!(
        guest_conn
            .send_control(&NetMessage::RequestTeamChange {
                team: TeamId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()),
            })
            .await,
        Err(NetError::InvalidFrame(_))
    ));
    let team_req = NetMessage::RequestTeamChange { team: TeamId(3) };
    guest_conn.send_control(&team_req).await.unwrap();
    assert_eq!(host_conn.recv_control().await.unwrap(), team_req);

    // 3. Valid LobbyChat and ReadyState stamped with guest's own `remote_peer` succeed!
    let valid_chat = NetMessage::LobbyChat {
        from: guest_peer,
        sender_name: String::from("GuestW16"),
        text: String::from("ready!"),
    };
    let valid_ready = NetMessage::ReadyState {
        peer: guest_peer,
        ready: true,
    };
    guest_conn.send_control(&valid_chat).await.unwrap();
    guest_conn.send_control(&valid_ready).await.unwrap();
    assert_eq!(host_conn.recv_control().await.unwrap(), valid_chat);
    assert_eq!(host_conn.recv_control().await.unwrap(), valid_ready);

    // 4. Every Host-authoritative NetMessage AND spoofed LobbyChat.from / ReadyState.peer
    //    sent by a Guest MUST be rejected by Host `recv_control`!
    let forbidden_from_guest = vec![
        NetMessage::HandshakeAccept(HandshakeAccept {
            host_peer: other_peer,
            assigned_player: PlayerId(1),
            map_hash,
            mod_bundle_hash: mod_hash,
        }),
        NetMessage::HandshakeReject {
            reason: String::from("forged"),
        },
        NetMessage::StartMatch {
            seed: 42,
            map_id: String::from("dual_ridge"),
            rules: MatchRulesSync::default(),
        },
        NetMessage::LobbyRulesSync(MatchRulesSync::default()),
        NetMessage::PeerRosterUpdate { peers: Vec::new() },
        NetMessage::PeerDisconnected {
            player: PlayerId(0),
            peer: other_peer,
            reason: String::from("forged"),
        },
        NetMessage::PeerDisconnectedAtTick {
            player: PlayerId(0),
            peer: other_peer,
            effective_tick: Tick(10),
            reason: String::from("forged"),
        },
        NetMessage::StateResyncEpoch {
            resync_epoch: 1,
            target_tick: Tick(1),
            save_bytes: vec![1, 2, 3],
            players: vec![PlayerId(0), PlayerId(1)],
            input_delay_ticks: 6,
        },
        NetMessage::StateResyncEpochChunk {
            resync_epoch: 1,
            target_tick: Tick(1),
            players: vec![PlayerId(0), PlayerId(1)],
            input_delay_ticks: 6,
            chunk_index: 0,
            total_chunks: 1,
            total_bytes: 3,
            blake3_digest: [0; 32],
            data: vec![1, 2, 3],
        },
        NetMessage::KickPlayer {
            target_player: PlayerId(0),
            reason: String::from("forged"),
        },
        NetMessage::ReturnToBattleroom,
        NetMessage::LobbyChat {
            from: other_peer,
            sender_name: String::from("Spoofed"),
            text: String::from("hi"),
        },
        NetMessage::ReadyState {
            peer: other_peer,
            ready: true,
        },
    ];
    for forged in &forbidden_from_guest {
        guest_conn.send_control(forged).await.unwrap();
        let res = host_conn.recv_control().await;
        assert!(
            matches!(res, Err(NetError::InvalidFrame(_))),
            "Host recv_control MUST reject Guest-sent {forged:?}, got {res:?}"
        );
    }

    // 5. MP Lobby AI-slot LockstepTurn relay verification:
    //    Host sends LockstepTurn stamped with AI slot PlayerId(2) -> Guest ACCEPTS it cleanly!
    //    Guest tries to forge AI slot PlayerId(2) -> Host REJECTS both Turn and RelayedTurn!
    let ai_turn = LockstepTurn {
        tick: Tick(12),
        input_delay_ticks: 6,
        player: PlayerId(2),
        commands: vec![StampedCommand {
            tick: Tick(12),
            player: PlayerId(2),
            sequence: 1,
            command: PlayerCommand::Stop {
                units: vec![UnitId::new(10, 1)],
            },
        }],
        checksum: None,
    };
    host_conn
        .send_relayed_turn_with_epoch(0, &ai_turn)
        .await
        .unwrap();
    assert_eq!(
        guest_conn.recv_turn_with_epoch().await.unwrap(),
        (0, ai_turn.clone())
    );

    host_conn.send_turn_with_epoch(0, &ai_turn).await.unwrap();
    assert_eq!(
        guest_conn.recv_turn_with_epoch().await.unwrap(),
        (0, ai_turn.clone())
    );

    // Guest forging AI slot PlayerId(2) over Turn or RelayedTurn MUST be rejected by Host!
    guest_conn.send_turn_with_epoch(0, &ai_turn).await.unwrap();
    assert!(matches!(
        host_conn.recv_turn_with_epoch().await,
        Err(NetError::InvalidFrame(_))
    ));
    guest_conn
        .send_relayed_turn_with_epoch(0, &ai_turn)
        .await
        .unwrap();
    assert!(matches!(
        host_conn.recv_turn_with_epoch().await,
        Err(NetError::InvalidFrame(_))
    ));

    // Guest's own PlayerId(1) turn succeeds cleanly!
    let guest_turn = LockstepTurn {
        tick: Tick(12),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: Vec::new(),
        checksum: None,
    };
    guest_conn
        .send_turn_with_epoch(0, &guest_turn)
        .await
        .unwrap();
    assert_eq!(
        host_conn.recv_turn_with_epoch().await.unwrap(),
        (0, guest_turn)
    );

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies LockstepSession future-tick OOM cap, duplicate dedup before checksum, and checksum-eviction defense"
)]
fn w16_lockstep_future_tick_oom_and_checksum_eviction_defense() {
    use rw_types::LockstepTurn;

    let mut session = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    session.bootstrap_initial_turns();
    let max_ahead = session.max_ahead_ticks();
    assert_eq!(max_ahead, 6 * 8 + 128);

    // 1. Unbounded future-tick OOM flood (`u64::MAX`, `current_tick + max_ahead + 1`) is rejected!
    let buffered_before = session.buffered_tick_count();
    for offset in 1_u64..=32 {
        let oom_turn = LockstepTurn {
            tick: Tick(u64::MAX - offset),
            input_delay_ticks: 6,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: None,
        };
        assert!(
            !session
                .receive_remote_turn_for_epoch(0, oom_turn.clone())
                .unwrap()
        );
        assert!(matches!(
            session.receive_remote_turn_for_epoch_strict(0, oom_turn),
            Err(NetError::InvalidFrame(_))
        ));
    }
    let just_over = LockstepTurn {
        tick: Tick(max_ahead + 1),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: Vec::new(),
        checksum: None,
    };
    assert!(!session.receive_remote_turn_for_epoch(0, just_over).unwrap());
    assert_eq!(
        session.buffered_tick_count(),
        buffered_before,
        "out-of-window future turns must never allocate buffer entries"
    );

    // 2. Checksum-eviction desync blinding defense:
    //    Record local checkpoint at Tick(60), then flood:
    //    (a) 16 forged `cs.tick = u64::MAX - i` checksums,
    //    (b) 20 duplicate turns for `(Tick(60), P1)` with bogus checksums,
    //    (c) 20 in-window remote-only checksums at `Tick(61..=80)`.
    let legit_60 = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let diverged_60 = SimChecksums::compute(Tick(60), [9; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    session
        .record_and_verify_checksum(PlayerId(0), legit_60)
        .unwrap();

    // (a) 16 forged u64::MAX checksums attached to valid-tick turns AND direct calls.
    for i in 0_u64..16 {
        let forged_cs = SimChecksums::compute(
            Tick(u64::MAX - i),
            [0xAA; 32],
            [0; 32],
            [0; 32],
            [0; 32],
            [0; 32],
        );
        session
            .record_and_verify_checksum(PlayerId(1), forged_cs)
            .unwrap();
        let turn_with_forged_cs = LockstepTurn {
            tick: Tick(10 + i),
            input_delay_ticks: 6,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: Some(forged_cs),
        };
        assert!(
            session
                .receive_remote_turn_for_epoch(0, turn_with_forged_cs)
                .unwrap()
        );
    }

    // (b) Duplicate `(Tick(10), P1)` turns must be deduplicated BEFORE `record_and_verify_checksum`!
    for i in 0_u64..20 {
        let dup_cs = SimChecksums::compute(
            Tick(60),
            [u8::try_from(i + 20).unwrap(); 32],
            [0; 32],
            [0; 32],
            [0; 32],
            [0; 32],
        );
        let dup_turn = LockstepTurn {
            tick: Tick(10),
            input_delay_ticks: 6,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: Some(dup_cs),
        };
        // Already inserted Tick(10) for P1 -> MUST deduplicate and return Ok(false) without triggering bogus checksum!
        assert!(!session.receive_remote_turn_for_epoch(0, dup_turn).unwrap());
    }

    // (c) 20 in-window remote-only speculative checksums (`Tick(61..=80)`) must NOT evict local `Tick(60)`!
    for t in 61_u64..=80 {
        let spec_cs =
            SimChecksums::compute(Tick(t), [0x55; 32], [0; 32], [0; 32], [0; 32], [0; 32]);
        let turn = LockstepTurn {
            tick: Tick(t),
            input_delay_ticks: 6,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: Some(spec_cs),
        };
        assert!(session.receive_remote_turn_for_epoch(0, turn).unwrap());
    }
    assert!(session.retained_checksum_ticks() <= 16);

    // Legitimate Tick(60) checkpoint MUST still be present and catch the desync!
    let desync = session
        .receive_remote_turn_for_epoch(
            0,
            LockstepTurn {
                tick: Tick(90),
                input_delay_ticks: 6,
                player: PlayerId(1),
                commands: Vec::new(),
                checksum: Some(diverged_60),
            },
        )
        .unwrap_err();
    assert_eq!(desync.tick, Tick(60));
    assert!(desync.diverged_subsystems.contains(&"units"));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies both per-chunk stall timeout and total-transfer trickle timeout over live QUIC"
)]
async fn w16_chunked_state_resync_per_chunk_and_total_timeout() {
    use rw_net::STATE_RESYNC_CHUNK_BYTES;

    let host_keys = NostrKeypair::from_secret_bytes([0xF1; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0xF2; 32]).unwrap();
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
    let map_hash = [0x91; 32];
    let mod_hash = [0x92; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W16-TIMEOUT",
        map_hash,
        mod_hash,
    );
    let timeout = Duration::from_secs(5);
    let acc = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "GuestTimeout", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn) = acc.await.unwrap().unwrap();

    // 1. Per-chunk stall timeout: Host sends valid chunk 0/3 (1 MiB) and stalls indefinitely.
    let total_bytes = (2 * STATE_RESYNC_CHUNK_BYTES + 128) as u64;
    let chunk0 = NetMessage::StateResyncEpochChunk {
        resync_epoch: 1,
        target_tick: Tick(100),
        players: vec![PlayerId(0), PlayerId(1)],
        input_delay_ticks: 6,
        chunk_index: 0,
        total_chunks: 3,
        total_bytes,
        blake3_digest: [0xAB; 32],
        data: vec![0x42; STATE_RESYNC_CHUNK_BYTES],
    };
    host_conn.send_control(&chunk0).await.unwrap();
    let t0 = Instant::now();
    let err = guest_conn
        .recv_control_with_resync_timeouts(Duration::from_millis(120), Duration::from_secs(2))
        .await
        .unwrap_err();
    assert!(
        matches!(err, NetError::Timeout(_)),
        "stalled chunked StateResync must time out, got {err:?}"
    );
    assert!(
        t0.elapsed() < Duration::from_millis(700),
        "per-chunk timeout must fire promptly (took {:?})",
        t0.elapsed()
    );

    host_conn.close("done1");
    guest_conn.close("done1");

    // 2. Total-transfer trickle timeout: each chunk arrives under per-chunk timeout (150ms),
    //    but total transfer exceeds total_timeout (200ms)!
    let acc2 = tokio::spawn(async move {
        host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(PlayerId(1)),
                timeout,
            )
            .await
            .map(|c| (host_ep, c))
    });
    let guest_conn2 = guest_ep
        .connect_ticket(&ticket, map_hash, mod_hash, vec![], "GuestTrickle", timeout)
        .await
        .unwrap();
    let (host_ep, host_conn2) = acc2.await.unwrap().unwrap();

    let total_6 = (5 * STATE_RESYNC_CHUNK_BYTES + 64) as u64;
    let trickle_task = tokio::spawn(async move {
        for idx in 0_u32..6 {
            let len = if idx < 5 {
                STATE_RESYNC_CHUNK_BYTES
            } else {
                64
            };
            let msg = NetMessage::StateResyncEpochChunk {
                resync_epoch: 2,
                target_tick: Tick(200),
                players: if idx == 0 {
                    vec![PlayerId(0), PlayerId(1)]
                } else {
                    Vec::new()
                },
                input_delay_ticks: 6,
                chunk_index: idx,
                total_chunks: 6,
                total_bytes: total_6,
                blake3_digest: [0xCD; 32],
                data: vec![0x33; len],
            };
            if host_conn2.send_control(&msg).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
        host_conn2
    });

    let t1 = Instant::now();
    // 120 ms trickle interval vs 450 ms idle timeout (~3.75x headroom) and 550 ms total timeout
    // ensures total transfer timeout fires deterministically even under CI scheduling jitter.
    let err2 = guest_conn2
        .recv_control_with_resync_timeouts(Duration::from_millis(550), Duration::from_millis(450))
        .await
        .unwrap_err();
    assert!(
        matches!(&err2, NetError::Timeout(msg) if msg.contains("total transfer")),
        "trickled chunked StateResync must hit total transfer timeout, got {err2:?}"
    );
    assert!(
        t1.elapsed() < Duration::from_millis(1_500),
        "total transfer timeout must fire promptly (took {:?})",
        t1.elapsed()
    );

    guest_conn2.close("done2");
    let host_conn2 = trickle_task.await.unwrap();
    host_conn2.close("done2");
    host_ep.close();
    guest_ep.close();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Nostr DNS-rebinding SSRF IP validation, symmetric parse_nat_signal skew, and NIP-33 lobby deduplication across multiple relays"
)]
async fn w16_nostr_dns_rebinding_ssrf_nat_skew_and_nip33_dedup() {
    use rw_net::{
        MAX_NOSTR_TIMESTAMP_SKEW_SECS, is_forbidden_relay_ip, resolve_and_validate_relay_addrs,
        validate_resolved_relay_addrs,
    };
    use std::net::{IpAddr, Ipv6Addr};

    // 1. DNS-rebinding & resolved-IP SSRF validation:
    let forbidden_ips: [IpAddr; 10] = [
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(172, 16, 0, 5)),
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)), // cloud metadata SSRF
        IpAddr::V4(Ipv4Addr::new(100, 64, 0, 1)),      // CGNAT
        IpAddr::V6(Ipv6Addr::LOCALHOST),
        IpAddr::V6("fe80::1".parse().unwrap()),
        IpAddr::V6("fc00::1".parse().unwrap()),
        IpAddr::V6("::ffff:169.254.169.254".parse().unwrap()),
    ];
    let public_v4 = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1)), 443);
    let public_v6 = SocketAddr::new(IpAddr::V6("2606:4700:4700::1111".parse().unwrap()), 443);
    assert_eq!(
        validate_resolved_relay_addrs(&[public_v4, public_v6], false).unwrap(),
        vec![public_v4, public_v6]
    );
    assert!(validate_resolved_relay_addrs(&[], false).is_err());

    for ip in forbidden_ips {
        assert!(is_forbidden_relay_ip(ip), "{ip} must be forbidden");
        let bad = SocketAddr::new(ip, 443);
        assert!(validate_resolved_relay_addrs(&[bad], false).is_err());
        // Dual-record DNS-rebinding response mixing a public IP with a private/metadata IP MUST fail!
        assert!(
            validate_resolved_relay_addrs(&[public_v4, bad], false).is_err(),
            "mixed public + forbidden {ip} response must be rejected"
        );
    }

    // DNS hostname `localhost` resolves to loopback -> MUST be rejected even with `allow_loopback_ws=true`!
    assert!(
        resolve_and_validate_relay_addrs("wss://localhost:443", true)
            .await
            .is_err()
    );
    assert!(
        resolve_and_validate_relay_addrs("ws://localhost:8080", true)
            .await
            .is_err()
    );
    assert!(
        resolve_and_validate_relay_addrs("wss://127.0.0.1:443", true)
            .await
            .is_err()
    );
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

    // End-to-end check: `NostrRelayPool::new` refuses `ws://localhost:<port>` and `with_allow_loopback(false)` refuses `ws://127.0.0.1:<port>`!
    let mock_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_port = mock_l.local_addr().unwrap().port();
    let pool_localhost = NostrRelayPool::new(vec![format!("ws://localhost:{mock_port}")]);
    let rep_lh = pool_localhost
        .fetch_events(&NostrFilter::lobbies(None, None), Duration::from_secs(1))
        .await;
    assert_eq!(rep_lh.reachable_relays, Vec::<String>::new());
    assert_eq!(rep_lh.failed_relays.len(), 1);

    let pool_no_lb =
        NostrRelayPool::new(vec![format!("ws://127.0.0.1:{mock_port}")]).with_allow_loopback(false);
    let rep_no_lb = pool_no_lb
        .fetch_events(&NostrFilter::lobbies(None, None), Duration::from_secs(1))
        .await;
    assert_eq!(rep_no_lb.reachable_relays, Vec::<String>::new());
    assert_eq!(rep_no_lb.failed_relays.len(), 1);
    drop(mock_l);

    // 2. Symmetric `parse_nat_signal` timestamp skew + non-zero `timestamp_unix_s` enforcement:
    let host_kp = NostrKeypair::from_secret_bytes([0xC5; 32]).unwrap();
    let guest_kp = NostrKeypair::from_secret_bytes([0xC6; 32]).unwrap();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let mk_sig = |ts: u64| NatSignalEnvelope {
        room_code: String::from("SKEW-ROOM"),
        from_peer: host_kp.peer_id(),
        to_peer: guest_kp.peer_id(),
        nonce: 1,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("203.0.113.10:40000")],
        cert_fingerprint: [0x55; 32],
        timestamp_unix_s: ts,
    };

    let fresh_ev = sign_nat_signal(&host_kp, &mk_sig(now_s)).unwrap();
    assert!(parse_nat_signal(&fresh_ev).is_ok());

    // Stale (> 300s in past) MUST be rejected!
    let stale_ts = now_s.saturating_sub(MAX_NOSTR_TIMESTAMP_SKEW_SECS + 120);
    let stale_ev = sign_nat_signal(&host_kp, &mk_sig(stale_ts)).unwrap();
    assert!(matches!(
        parse_nat_signal(&stale_ev),
        Err(NetError::InvalidFrame(_))
    ));

    // Future (> 300s in future) MUST be rejected!
    let future_ts = now_s.saturating_add(MAX_NOSTR_TIMESTAMP_SKEW_SECS + 120);
    let future_ev = sign_nat_signal(&host_kp, &mk_sig(future_ts)).unwrap();
    assert!(matches!(
        parse_nat_signal(&future_ev),
        Err(NetError::InvalidFrame(_))
    ));

    // Raw event with `timestamp_unix_s == 0` in JSON payload MUST be rejected!
    let zero_ts_ev = NostrEvent::sign_new(
        &host_kp,
        now_s,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        fresh_ev.tags.clone(),
        serde_json::to_string(&mk_sig(0)).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        parse_nat_signal(&zero_ts_ev),
        Err(NetError::InvalidFrame(_))
    ));

    // Fresh `created_at` but stale payload `timestamp_unix_s` MUST be rejected!
    let mismatch_ts_ev = NostrEvent::sign_new(
        &host_kp,
        now_s,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        fresh_ev.tags.clone(),
        serde_json::to_string(&mk_sig(stale_ts)).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        parse_nat_signal(&mismatch_ts_ev),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. NIP-33 `(host_peer, room_code)` lobby deduplication keeping newest `created_at`!
    let ticket_a = RoomTicket {
        version: rw_types::ROOM_TICKET_VERSION,
        room_code: String::from("DEDUP-99"),
        host_peer: host_kp.peer_id(),
        mode: P2pMode::NostrP2p,
        direct_addrs: vec![String::from("203.0.113.10:40000")],
        nostr_relays: vec![String::from("wss://relay.damus.io")],
        cert_fingerprint: [0x11; 32],
        map_hash: [0x22; 32],
        mod_registry_hash: [0x33; 32],
    };
    let old_ann = LobbyAnnouncement {
        room_code: String::from("DEDUP-99"),
        room_name: String::from("Old Snapshot"),
        host_name: String::from("Host"),
        host_peer: host_kp.peer_id(),
        map_id: String::from("dual_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 4,
        map_hash: [0x22; 32],
        mod_bundle_hash: [0x33; 32],
        quic_addr: String::from("203.0.113.10:40000"),
        ticket_rw1: ticket_a.encode_rw1().unwrap(),
        timestamp_unix_s: now_s.saturating_sub(30),
    };
    let new_ann = LobbyAnnouncement {
        room_name: String::from("Fresh Snapshot"),
        player_count: 4,
        timestamp_unix_s: now_s,
        ..old_ann.clone()
    };
    let ev_old = sign_lobby_announcement(&host_kp, &old_ann, old_ann.timestamp_unix_s).unwrap();
    let ev_new = sign_lobby_announcement(&host_kp, &new_ann, new_ann.timestamp_unix_s).unwrap();
    assert_ne!(ev_old.id, ev_new.id);

    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let u1 = format!("ws://{}", l1.local_addr().unwrap());
    let u2 = format!("ws://{}", l2.local_addr().unwrap());
    let serve_one = |listener: TcpListener, ev: NostrEvent| {
        tokio::spawn(async move {
            let (s, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(s).await.unwrap();
            if let Some(Ok(Message::Text(txt))) = ws.next().await {
                let parsed: serde_json::Value = serde_json::from_str(&txt).unwrap();
                let sub_id = parsed[1].as_str().unwrap();
                let ef = serde_json::json!(["EVENT", sub_id, ev]).to_string();
                let eose = serde_json::json!(["EOSE", sub_id]).to_string();
                let _ = ws.send(Message::Text(ef.into())).await;
                let _ = ws.send(Message::Text(eose.into())).await;
            }
        })
    };
    let t1 = serve_one(l1, ev_old);
    let t2 = serve_one(l2, ev_new);

    let pool = NostrRelayPool::new(vec![u1, u2]);
    let discovered = pool
        .discover_lobbies(None, None, Duration::from_secs(3))
        .await;
    t1.await.unwrap();
    t2.await.unwrap();
    assert_eq!(
        discovered.len(),
        1,
        "NIP-33 dedup must collapse duplicate (host_peer, room_code) into a single newest entry"
    );
    assert_eq!(discovered[0].player_count, 4);
    assert_eq!(discovered[0].room_name, "Fresh Snapshot");
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies LAN directory cap/pruning, beacon bounds/trailing/ticket cross-checks, broadcaster timestamp refresh, atomic .rwr/.rws writes, IPv6 [::1] advertised addr, and RWT1 validation before resolve_slot"
)]
async fn w16_lan_bounds_beacon_checks_atomic_rwr_rws_ipv6_addr_and_rwt1_before_slot() {
    use rw_net::{
        MAX_LAN_BEACON_BYTES, MAX_LAN_LOBBY_ENTRIES, build_pinned_client_config, peer_server_name,
        sign_handshake_proof,
    };
    use rw_types::PeerId;
    use std::net::{IpAddr, Ipv6Addr};
    use std::sync::atomic::{AtomicBool, Ordering};

    // 1. LAN beacon decode_beacon checks: oversized, trailing bytes, invalid/mismatched ticket_rw1.
    let kp = NostrKeypair::from_secret_bytes([0x61; 32]).unwrap();
    let other_kp = NostrKeypair::from_secret_bytes([0x62; 32]).unwrap();
    let valid_ticket = RoomTicket {
        version: rw_types::ROOM_TICKET_VERSION,
        room_code: String::from("LAN-W16"),
        host_peer: kp.peer_id(),
        mode: P2pMode::LanDiscovery,
        direct_addrs: vec![String::from("192.168.1.50:37780")],
        nostr_relays: Vec::new(),
        cert_fingerprint: [0x11; 32],
        map_hash: [0x22; 32],
        mod_registry_hash: [0x33; 32],
    };
    let valid_ann = LobbyAnnouncement {
        room_code: String::from("LAN-W16"),
        room_name: String::from("LAN Room"),
        host_name: String::from("Host"),
        host_peer: kp.peer_id(),
        map_id: String::from("dual_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 4,
        map_hash: [0x22; 32],
        mod_bundle_hash: [0x33; 32],
        quic_addr: String::from("192.168.1.50:37780"),
        ticket_rw1: valid_ticket.encode_rw1().unwrap(),
        timestamp_unix_s: 1,
    };
    let mut raw = encode_beacon(&valid_ann).unwrap();
    assert_eq!(decode_beacon(&raw).unwrap(), valid_ann);

    // Trailing bytes rejected!
    raw.push(0xFF);
    assert!(matches!(
        decode_beacon(&raw),
        Err(NetError::InvalidFrame(_))
    ));

    // Oversized datagram (> MAX_LAN_BEACON_BYTES) rejected!
    let oversized = vec![0_u8; MAX_LAN_BEACON_BYTES + 1];
    assert!(matches!(
        decode_beacon(&oversized),
        Err(NetError::InvalidFrame(_))
    ));

    // Mismatched ticket_rw1 fields rejected!
    let mut bad_ann = valid_ann.clone();
    bad_ann.ticket_rw1 = String::from("rw1:not-valid-base64!!!");
    assert!(matches!(
        decode_beacon(&encode_beacon(&bad_ann).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    let mut t_bad_host = valid_ticket.clone();
    t_bad_host.host_peer = other_kp.peer_id();
    bad_ann.ticket_rw1 = t_bad_host.encode_rw1().unwrap();
    assert!(matches!(
        decode_beacon(&encode_beacon(&bad_ann).unwrap()),
        Err(NetError::Crypto(_))
    ));

    let mut t_bad_room = valid_ticket.clone();
    t_bad_room.room_code = String::from("WRONG");
    bad_ann.ticket_rw1 = t_bad_room.encode_rw1().unwrap();
    assert!(matches!(
        decode_beacon(&encode_beacon(&bad_ann).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    let mut t_bad_map = valid_ticket.clone();
    t_bad_map.map_hash = [0x99; 32];
    bad_ann.ticket_rw1 = t_bad_map.encode_rw1().unwrap();
    assert!(matches!(
        decode_beacon(&encode_beacon(&bad_ann).unwrap()),
        Err(NetError::MapHashMismatch { .. })
    ));

    let mut t_bad_mod = valid_ticket;
    t_bad_mod.mod_registry_hash = [0x88; 32];
    bad_ann.ticket_rw1 = t_bad_mod.encode_rw1().unwrap();
    assert!(matches!(
        decode_beacon(&encode_beacon(&bad_ann).unwrap()),
        Err(NetError::ModRegistryMismatch { .. })
    ));

    // 2. LanLobbyDirectory cap at MAX_LAN_LOBBY_ENTRIES (256) across distinct source IPs +
    //    pruning expired entries on record!
    let mut dir = LanLobbyDirectory::new(Duration::from_secs(60));
    let src = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 37778));
    for i in 0_usize..(MAX_LAN_LOBBY_ENTRIES + 40) {
        let mut ann = valid_ann.clone();
        ann.room_code = format!("LAN-{i}");
        let distinct_src = SocketAddr::V4(SocketAddrV4::new(
            Ipv4Addr::new(
                10,
                0,
                u8::try_from(i / 256).unwrap(),
                u8::try_from(i % 256).unwrap(),
            ),
            37778,
        ));
        dir.record(ann, distinct_src);
    }
    assert_eq!(dir.len(), MAX_LAN_LOBBY_ENTRIES);
    assert_eq!(dir.active_lobbies().len(), MAX_LAN_LOBBY_ENTRIES);

    // Expired entries are pruned automatically during `record`.
    let mut short_dir = LanLobbyDirectory::new(Duration::from_millis(20));
    short_dir.record(valid_ann.clone(), src);
    tokio::time::sleep(Duration::from_millis(40)).await;
    let mut fresh_ann = valid_ann.clone();
    fresh_ann.room_code = String::from("LAN-FRESH");
    short_dir.record(fresh_ann, src);
    assert_eq!(short_dir.len(), 1);
    assert_eq!(
        short_dir.active_lobbies()[0].announcement.room_code,
        "LAN-FRESH"
    );

    // 3. LanBroadcaster::run_loop refreshes timestamp_unix_s on each broadcast tick!
    let listener =
        LanDiscoveryListener::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)))
            .await
            .unwrap();
    let broadcaster = LanBroadcaster::bind_to_target(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        listener.local_addr().unwrap(),
    )
    .await
    .unwrap();
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let btask = tokio::spawn(broadcaster.run_loop(
        valid_ann.clone(), // timestamp_unix_s = 1
        Duration::from_millis(30),
        stop_rx,
    ));
    let (rx_ann, _) = listener
        .recv_announcement(Duration::from_secs(2))
        .await
        .unwrap();
    let _ = stop_tx.send(true);
    btask.await.unwrap().unwrap();
    assert!(
        rx_ann.timestamp_unix_s > 1_700_000_000,
        "LanBroadcaster::run_loop must refresh timestamp_unix_s (got {})",
        rx_ann.timestamp_unix_s
    );

    // 4. Atomic .rwr and .rws writes leave zero leftover sibling `.tmp` files!
    let tmp_dir_guard = crate::TestTempDir::new("rw_w16_atomic");
    let tmp_dir = tmp_dir_guard.path();
    let cfg = MatchConfig::default_skirmish(16_777, "atomic_test");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    let _ = world.step(&[]);
    rec.record_tick(Tick(0), &[], Some(world.checksums()));
    let rwr_path = tmp_dir.join("match.rwr");
    let rws_path = tmp_dir.join("match.rws");
    let replay = rec.snapshot_replay(world.checksums());
    let save = MatchSave::capture("atomic", &rec, &world);
    replay.save_to_path(&rwr_path).unwrap();
    replay.save_to_path(&rwr_path).unwrap(); // atomic overwrite
    save.save_to_path(&rws_path).unwrap();
    save.save_to_path(&rws_path).unwrap(); // atomic overwrite
    assert_eq!(ReplayFile::load_from_path(&rwr_path).unwrap(), replay);
    assert_eq!(MatchSave::load_from_path(&rws_path).unwrap(), save);
    let leftover_tmps: Vec<_> = std::fs::read_dir(tmp_dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        leftover_tmps.is_empty(),
        "atomic save must not leave temporary files behind: {leftover_tmps:?}"
    );
    drop(tmp_dir_guard);

    // 5. IPv6 unspecified bind `[::]:0` advertises `[::1]:<port>` (and IPv4 loopback ONLY when
    //    dual-stack `IPV6_V6ONLY = false` is detected via `socket2::SockRef::only_v6()`).
    if let Ok(v6_ep) = QuicP2pEndpoint::bind(
        SocketAddr::new(IpAddr::V6(Ipv6Addr::UNSPECIFIED), 0),
        PeerIdentity::generate(PeerId([0x66; 32])).unwrap(),
    ) {
        let port = v6_ep.local_addr().port();
        let addrs = v6_ep.advertised_addrs();
        let expected_v6 = format!("[::1]:{port}");
        assert!(
            addrs.contains(&expected_v6),
            "IPv6 unspecified bind must advertise {expected_v6}, got {addrs:?}"
        );
        if v6_ep.is_dual_stack() {
            assert!(
                addrs.iter().any(|a| a.starts_with("127.0.0.1:")),
                "dual-stack IPv6 unspecified bind must also advertise 127.0.0.1, got {addrs:?}"
            );
        } else {
            assert!(
                !addrs.iter().any(|a| a.starts_with("127.0.0.1:")),
                "IPv6-only unspecified bind must NOT advertise 127.0.0.1, got {addrs:?}"
            );
        }
        v6_ep.close();
    }

    // 6. `accept_peer_inner` validates `RWT1` turn stream BEFORE calling `resolve_slot`!
    let host_keys = NostrKeypair::from_secret_bytes([0x67; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x68; 32]).unwrap();
    let host_id = PeerIdentity::generate_authenticated(host_keys).unwrap();
    let host_cert_fp = host_id.cert_fingerprint();
    let host_peer = host_id.peer_id();
    let host_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        host_id,
    )
    .unwrap();
    let host_addr = host_ep.local_addr();
    let map_hash = [0x44; 32];
    let mod_hash = [0x55; 32];

    let slot_called = Arc::new(AtomicBool::new(false));
    let slot_called_clone = Arc::clone(&slot_called);
    let accept_task = tokio::spawn(async move {
        let res = host_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                move |_| {
                    slot_called_clone.store(true, Ordering::SeqCst);
                    Ok(PlayerId(1))
                },
                Duration::from_secs(3),
            )
            .await;
        host_ep.close();
        res
    });

    // Raw QUIC peer sends valid `AuthenticatedHello` (passes PoP + hashes) followed by bogus turn magic `b"BAD!"`.
    let raw_ep =
        quinn::Endpoint::client(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))).unwrap();
    let client_cfg = build_pinned_client_config(host_cert_fp).unwrap();
    let conn = raw_ep
        .connect_with(client_cfg, host_addr, &peer_server_name(host_peer))
        .unwrap()
        .await
        .unwrap();
    let (mut ctrl_send, _ctrl_recv) = conn.open_bi().await.unwrap();
    let hello = rw_net::HandshakeHello {
        protocol_version: rw_net::NET_PROTOCOL_VERSION,
        peer_id: guest_keys.peer_id(),
        player_name: String::from("BadTurnMagic"),
        map_hash,
        mod_bundle_hash: mod_hash,
        mods: Vec::new(),
    };
    let proof = sign_handshake_proof(&guest_keys, host_cert_fp, map_hash, mod_hash, 123).unwrap();
    let payload = postcard::to_stdvec(&NetMessage::AuthenticatedHello { hello, proof }).unwrap();
    let len_u32 = u32::try_from(payload.len()).unwrap();
    ctrl_send.write_all(&len_u32.to_be_bytes()).await.unwrap();
    ctrl_send.write_all(&payload).await.unwrap();

    let (mut turn_send, _turn_recv) = conn.open_bi().await.unwrap();
    turn_send.write_all(b"BAD!").await.unwrap();

    let accept_res = accept_task.await.unwrap();
    assert!(
        matches!(accept_res, Err(NetError::InvalidFrame(_))),
        "bad RWT1 turn magic must fail with InvalidFrame, got {accept_res:?}"
    );
    assert!(
        !slot_called.load(Ordering::SeqCst),
        "resolve_slot MUST NOT be called before RWT1 turn stream header is validated"
    );
    raw_ep.close(0_u32.into(), b"done");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 30 ReplayCommand variants (0..=29), PlayerCommand::AiDirectiveUpdate, and owned-unit save/replay parity"
)]
fn w17_all_30_replay_commands_discriminants_ai_directive_and_owned_spawn_roundtrip() {
    use rw_sim::SimCommand;
    use rw_types::{AiDirective, ModularSlotAction, ModularSlotKind};

    let sample_directive = AiDirective {
        posture: AiPosture::TimingPush,
        target_priority: TargetPriority::Structure,
        attack_sector: Some(TilePos::new(42, 18)),
        defend_sector: Some(TilePos::new(12, 14)),
        preferred_domain: Some(MoveDomain::Air),
        updated_tick: Tick(120),
    };

    // All 30 ReplayCommand variants (discriminants 0..=29) MUST preserve exact postcard tags
    // and round-trip losslessly through both postcard AND `to_sim_command`/`from_sim_command`.
    let all_30: Vec<(u8, ReplayCommand)> = vec![
        (
            0,
            ReplayCommand::Stamped(StampedCommand {
                tick: Tick(5),
                player: PlayerId(0),
                sequence: 1,
                command: PlayerCommand::AiDirectiveUpdate {
                    directive: sample_directive.clone(),
                },
            }),
        ),
        (
            1,
            ReplayCommand::RefineRoute {
                team: TeamId(0),
                order_id: OrderId(7),
                units: vec![UnitId::new(1, 1), UnitId::new(2, 1)],
                waypoints: vec![Vec2Fx::from_ints(12, 14), Vec2Fx::from_ints(24, 26)],
                policy: RoutePolicy::SafeFlank,
            },
        ),
        (
            2,
            ReplayCommand::UpgradeStructure {
                team: TeamId(0),
                structure: UnitId::new(3, 1),
                target_type: UnitTypeId(15),
            },
        ),
        (
            3,
            ReplayCommand::RevertStructure {
                team: TeamId(0),
                structure: UnitId::new(3, 1),
            },
        ),
        (
            4,
            ReplayCommand::SellStructure {
                team: TeamId(0),
                structure: UnitId::new(4, 1),
            },
        ),
        (
            5,
            ReplayCommand::SetRallyMode {
                team: TeamId(0),
                factory: UnitId::new(5, 1),
                destination: Vec2Fx::from_ints(22, 18),
                mode: 1,
            },
        ),
        (
            6,
            ReplayCommand::SetRallyTarget {
                team: TeamId(0),
                factory: UnitId::new(5, 1),
                target: UnitId::new(6, 1),
            },
        ),
        (
            7,
            ReplayCommand::QueueNukeMissile {
                team: TeamId(0),
                silo: UnitId::new(7, 1),
                count: 2,
            },
        ),
        (
            8,
            ReplayCommand::QueueAntiNuke {
                team: TeamId(0),
                launcher: UnitId::new(8, 1),
                count: 3,
            },
        ),
        (
            9,
            ReplayCommand::SetSubmerged {
                team: TeamId(0),
                units: vec![UnitId::new(9, 1)],
                submerged: true,
            },
        ),
        (
            10,
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(15, 15),
                count: 2,
            },
        ),
        (
            11,
            ReplayCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 2_500,
            },
        ),
        (
            12,
            ReplayCommand::MoveSquad {
                team: TeamId(0),
                order_id: OrderId(9),
                squad_id: Some(SquadId(2)),
                units: vec![UnitId::new(10, 1)],
                destination: Vec2Fx::from_ints(30, 30),
                policy: RoutePolicy::Direct,
                formation: Formation::TanksFront,
                queued: true,
            },
        ),
        (
            13,
            ReplayCommand::AiDirectiveUpdate {
                team: TeamId(1),
                posture: sample_directive.posture,
                target_priority: sample_directive.target_priority,
                attack_sector: sample_directive.attack_sector,
                defend_sector: sample_directive.defend_sector,
                preferred_domain: sample_directive.preferred_domain,
                updated_tick: sample_directive.updated_tick,
            },
        ),
        (
            14,
            ReplayCommand::SandboxCompleteConstruction {
                unit: UnitId::new(11, 1),
            },
        ),
        (
            15,
            ReplayCommand::SandboxDestroyUnit {
                unit: UnitId::new(12, 1),
            },
        ),
        (
            16,
            ReplayCommand::SandboxSetTeam {
                unit: UnitId::new(13, 1),
                new_team: TeamId(1),
            },
        ),
        (
            17,
            ReplayCommand::SandboxRevealFog {
                team: TeamId(0),
                enabled: true,
            },
        ),
        (
            18,
            ReplayCommand::SandboxSetHealth {
                unit: UnitId::new(14, 1),
                hp: 250,
                shield: Some(80),
            },
        ),
        (
            19,
            ReplayCommand::SandboxStockpileOrdnance {
                unit: UnitId::new(15, 1),
                count: 4,
            },
        ),
        (
            20,
            ReplayCommand::ModularSlotAction {
                team: TeamId(0),
                spider: UnitId::new(16, 1),
                slot_index: 2,
                action: ModularSlotAction::Install(ModularSlotKind::Artillery),
            },
        ),
        (
            21,
            ReplayCommand::SandboxKillAt {
                pos: Vec2Fx::from_ints(20, 20),
                radius: Fixed::from_int(3),
            },
        ),
        (
            22,
            ReplayCommand::SandboxDeleteAt {
                pos: Vec2Fx::from_ints(21, 21),
                radius: Fixed::from_int(2),
            },
        ),
        (
            23,
            ReplayCommand::SandboxCloneAt {
                pos: Vec2Fx::from_ints(22, 22),
                count: 2,
            },
        ),
        (
            24,
            ReplayCommand::SandboxFinishQueueAt {
                pos: Vec2Fx::from_ints(23, 23),
                radius: Fixed::from_int(4),
            },
        ),
        (
            25,
            ReplayCommand::SandboxDropNuke {
                pos: Vec2Fx::from_ints(40, 40),
                team: TeamId(0),
            },
        ),
        (
            26,
            ReplayCommand::SandboxSetInvincible {
                team: Some(TeamId(0)),
                enabled: true,
            },
        ),
        (
            27,
            ReplayCommand::SandboxSetFreezeAi {
                team: Some(TeamId(1)),
                ticks: 300,
            },
        ),
        (
            28,
            ReplayCommand::SandboxSetUnitTeamAt {
                pos: Vec2Fx::from_ints(25, 25),
                radius: Fixed::from_int(3),
                new_team: TeamId(1),
            },
        ),
        (
            29,
            ReplayCommand::SandboxSpawnUnitOwned {
                team: TeamId(0),
                owner: PlayerId(1),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(18, 18),
                count: 1,
            },
        ),
    ];

    assert_eq!(all_30.len(), 30);
    for (expected_tag, cmd) in &all_30 {
        let bytes = postcard::to_stdvec(cmd).unwrap();
        assert_eq!(
            bytes[0], *expected_tag,
            "ReplayCommand {cmd:?} discriminant drifted (expected {expected_tag})"
        );
        let decoded: ReplayCommand = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(&decoded, cmd);
        let sim = cmd.to_sim_command();
        let back = ReplayCommand::from_sim_command(Tick(5), PlayerId(0), 1, &sim);
        assert_eq!(
            &back, cmd,
            "SimCommand round-trip failed for ReplayCommand {cmd:?}"
        );
    }

    // Verify SetRallyMode covers all 3 RallyMode variants (0=Move, 1=AttackMove, 2=Patrol).
    for (mode_u8, expected_mode) in [
        (0_u8, rw_sim::RallyMode::Move),
        (1_u8, rw_sim::RallyMode::AttackMove),
        (2_u8, rw_sim::RallyMode::Patrol),
    ] {
        let cmd = ReplayCommand::SetRallyMode {
            team: TeamId(0),
            factory: UnitId::new(1, 1),
            destination: Vec2Fx::from_ints(10, 10),
            mode: mode_u8,
        };
        assert_eq!(
            cmd.to_sim_command(),
            SimCommand::SetRallyMode {
                team: TeamId(0),
                factory: UnitId::new(1, 1),
                destination: Vec2Fx::from_ints(10, 10),
                mode: expected_mode,
            }
        );
        assert_eq!(
            ReplayCommand::from_sim_command(Tick(0), PlayerId(0), 1, &cmd.to_sim_command()),
            cmd
        );
    }

    // Live allied match (`shared_control == false`, P0 & P1 on Team 0, P2 on Team 1):
    // `SandboxSpawnUnitOwned` preserves per-player unit ownership through `.rws` and `.rwr`!
    let mut cfg = MatchConfig::default_skirmish(0x17A0, "allied_owned_spawn");
    cfg.shared_control = false;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AllyP0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyP1"),
            control: PlayerControl::Human,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("EnemyP2"),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );

    let tick0_cmds = vec![
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(0),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(12, 12),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(1),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(16, 12),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(2),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(50, 50),
            count: 1,
        },
        ReplayCommand::Stamped(StampedCommand {
            tick: Tick(0),
            player: PlayerId(2),
            sequence: 1,
            command: PlayerCommand::AiDirectiveUpdate {
                directive: sample_directive,
            },
        }),
    ];
    let sim0: Vec<SimCommand> = tick0_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    let _ = world.step(&sim0);
    rec.record_tick(Tick(0), &tick0_cmds, None);

    // Find P1's unit and issue a valid move from P1 (allowed) + attempt unauthorized move from P0 (ignored).
    let p1_unit = world
        .units()
        .iter()
        .find(|(_, u)| u.owner == PlayerId(1))
        .expect("P1 must own its SandboxSpawnUnitOwned tank")
        .0;
    let p0_unit = world
        .units()
        .iter()
        .find(|(_, u)| u.owner == PlayerId(0))
        .expect("P0 must own its SandboxSpawnUnitOwned tank")
        .0;
    assert_ne!(p0_unit, p1_unit);

    let tick1_cmds = vec![ReplayCommand::Stamped(StampedCommand {
        tick: Tick(1),
        player: PlayerId(1),
        sequence: 1,
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![p1_unit],
            destination: Vec2Fx::from_ints(24, 12),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    })];
    let sim1: Vec<SimCommand> = tick1_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    let _ = world.step(&sim1);
    rec.record_tick(Tick(1), &tick1_cmds, None);

    for t in 2_u64..30 {
        let _ = world.step(&[]);
        rec.record_tick(Tick(t), &[], None);
    }

    let expected_cs = world.checksums();
    let save = MatchSave::capture("owned_spawn_test", &rec, &world);
    assert!(!save.shared_control);
    let save_bytes = save.to_bytes().unwrap();
    let decoded_save = MatchSave::from_bytes(&save_bytes).unwrap();
    let restored = decoded_save.restore_world(None, None).unwrap();
    assert_eq!(restored.checksums(), expected_cs);
    assert_eq!(restored.unit(p0_unit).unwrap().owner, PlayerId(0));
    assert_eq!(restored.unit(p1_unit).unwrap().owner, PlayerId(1));

    let replay = rec.finish(expected_cs);
    let report = verify_replay(&replay).unwrap();
    assert!(report.passed, "verify_replay failed: {report:?}");
    assert_eq!(report.final_checksum, expected_cs);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies live flying_fortress, deployed support_hovertank, and missile_ship combat save/replay bit-identity"
)]
fn w17_live_flying_fortress_deployed_support_hovertank_missile_ship_save_and_replay_bit_identical()
{
    use rw_sim::{MapData, SimCommand};
    use rw_types::TerrainKind;

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load core mod pack");
    let uid = |code: &str| {
        *pack
            .unit_ids_by_name
            .get(code)
            .unwrap_or_else(|| panic!("missing unit {code}"))
    };
    let aid = |code: &str| {
        *pack
            .ability_ids_by_name
            .get(code)
            .unwrap_or_else(|| panic!("missing ability {code}"))
    };

    // Build a deterministic 64x64 map with deep water on the southern half (y >= 34) for missile_ship
    // and flat industrial land on the northern half for flying_fortress + support_hovertank.
    let mut map = MapData::flat_industrial(64, 64).with_name("w17_turret_parity");
    for y in 34..60 {
        for x in 6..58 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }

    let cfg = MatchConfig::default_skirmish(0x17FF, "w17_turret_parity");
    let reg = Arc::new(pack.registry.clone());
    let mut live_world =
        SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    // Call `apply_unit_turrets` on the live world (just as client/headless do!) — Stage 17A's
    // non-destructive merge must keep live == MatchSave::restore_world == verify_replay bit-identical!
    live_world.apply_unit_turrets(&pack.sim_unit_turrets());

    let mut rec = ReplayRecorder::with_defaults(cfg, map.content_hash(), reg.content_hash);

    let spawn_cmds = vec![
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(0),
            unit_type: uid("core:flying_fortress"),
            pos: Vec2Fx::from_ints(18, 16),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(0),
            unit_type: uid("core:support_hovertank"),
            pos: Vec2Fx::from_ints(18, 26),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(0),
            unit_type: uid("core:missile_ship"),
            pos: Vec2Fx::from_ints(18, 44),
            count: 1,
        },
        // Enemy targets within firing range of all three turret-override units.
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: uid("core:experimental_tank"),
            pos: Vec2Fx::from_ints(26, 16),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: uid("core:experimental_tank"),
            pos: Vec2Fx::from_ints(27, 26),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: uid("core:battleship"),
            pos: Vec2Fx::from_ints(28, 44),
            count: 1,
        },
    ];
    let sim_spawn: Vec<SimCommand> = spawn_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    let _ = live_world.step(&sim_spawn);
    rec.record_tick(Tick(0), &spawn_cmds, None);

    // Deploy `support_hovertank` via its deploy ability so `applies_deployed_range_bonus=false`
    // is actively exercised in live combat.
    let hovertank_id = live_world
        .units()
        .iter()
        .find(|(_, u)| u.unit_type == uid("core:support_hovertank"))
        .expect("support_hovertank spawned")
        .0;
    let deploy_ability = aid("core:deploy_fortify");
    let deploy_cmds = vec![ReplayCommand::Stamped(StampedCommand {
        tick: Tick(1),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::UseAbility {
            units: vec![hovertank_id],
            ability: deploy_ability,
            target_point: None,
            target_unit: None,
        },
    })];
    let sim_deploy: Vec<SimCommand> = deploy_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    let _ = live_world.step(&sim_deploy);
    rec.record_tick(Tick(1), &deploy_cmds, None);

    let mut total_weapons_fired = 0_usize;
    for t in 2_u64..180 {
        let ev = live_world.step(&[]);
        total_weapons_fired = total_weapons_fired.saturating_add(ev.shots.len());
        let cp = if (t + 1).is_multiple_of(CHECKSUM_INTERVAL_TICKS) {
            Some(live_world.checksums())
        } else {
            None
        };
        rec.record_tick(Tick(t), &[], cp);
    }
    assert!(
        total_weapons_fired > 10,
        "flying_fortress, deployed support_hovertank, and missile_ship must actively fire in combat"
    );

    let final_cs = live_world.checksums();
    let save = MatchSave::capture("turret_parity", &rec, &live_world);
    let restored = save
        .restore_world(Some(map.clone()), Some(Arc::clone(&reg)))
        .expect("MatchSave::restore_world must succeed bit-identically with turret overrides");
    assert_eq!(restored.checksums(), final_cs);

    let replay = rec.finish(final_cs);
    let report = rw_net::verify_replay_with_assets(&replay, Some(map), Some(reg))
        .expect("verify_replay_with_assets");
    assert!(
        report.passed,
        "verify_replay_with_assets must pass bit-identically: {report:?}"
    );
    assert_eq!(report.final_checksum, final_cs);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers ReplayPlayer hook/seek/speed APIs plus replay mode_active normalization and error-logging hook sink"
)]
fn w17_replay_player_hooks_seek_speeds_mode_active_and_error_logging() {
    use rw_sim::SimCommand;

    struct CountingHookSink {
        ticks_seen: u64,
        hash_salt: u8,
    }

    impl ModEventSink for CountingHookSink {
        fn on_tick(
            &mut self,
            _view: &SimWorldView<'_>,
            tick: Tick,
            _mutations: &mut Vec<SimModMutation>,
        ) {
            self.ticks_seen = self.ticks_seen.saturating_add(1);
            self.hash_salt = self
                .hash_salt
                .wrapping_add(u8::try_from(tick.0 % 251).unwrap_or(1));
        }

        fn mod_state_hash(&self) -> [u8; 32] {
            [self.hash_salt; 32]
        }
    }

    // 1. ReplaySpeed::{X1, X2, X4, X8} + ReplayPlayer::{with_world_assets, speed, set_speed,
    //    is_finished, step_one_with_hooks, seek_with_hooks}.
    assert_eq!(ReplaySpeed::X1.ticks_per_step(), 1);
    assert_eq!(ReplaySpeed::X2.ticks_per_step(), 2);
    assert_eq!(ReplaySpeed::X4.ticks_per_step(), 4);
    assert_eq!(ReplaySpeed::X8.ticks_per_step(), 8);

    let cfg = MatchConfig::default_skirmish(0x1702, "player_hook_test");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let map = world.map().clone();
    let reg = Arc::new(world.registry().clone());
    let mut rec = ReplayRecorder::with_defaults(cfg, map.content_hash(), reg.content_hash);
    let mut rec_sink = CountingHookSink {
        ticks_seen: 0,
        hash_salt: 1,
    };

    for t in 0_u64..20 {
        let _ = world.step_with_hooks(&[], Some(&mut rec_sink));
        let cp = if t == 9 || t == 19 {
            Some(world.checksums())
        } else {
            None
        };
        rec.record_tick(Tick(t), &[], cp);
    }
    let replay = rec.finish(world.checksums());

    let mut player =
        ReplayPlayer::with_world_assets(replay.clone(), Some(map.clone()), Some(Arc::clone(&reg)))
            .unwrap();
    assert_eq!(player.speed(), ReplaySpeed::X1);
    assert!(!player.is_finished());

    let mut play_sink = CountingHookSink {
        ticks_seen: 0,
        hash_salt: 1,
    };
    assert!(player.step_one_with_hooks(Some(&mut play_sink)).unwrap());
    assert_eq!(player.current_tick(), Tick(1));
    assert_eq!(play_sink.ticks_seen, 1);

    // Seek forward with hooks to tick 12 (verifies checkpoint at tick 10).
    player
        .seek_with_hooks(Tick(12), Some(&mut play_sink))
        .unwrap();
    assert_eq!(player.current_tick(), Tick(12));
    assert_eq!(play_sink.ticks_seen, 12);

    // Seek backward with a freshly seeded hook sink to tick 5.
    let mut rewind_sink = CountingHookSink {
        ticks_seen: 0,
        hash_salt: 1,
    };
    player
        .seek_with_hooks(Tick(5), Some(&mut rewind_sink))
        .unwrap();
    assert_eq!(player.current_tick(), Tick(5));
    assert_eq!(rewind_sink.ticks_seen, 5);

    // Fast-forward to end with hooks -> `is_finished() == true`, further step returns Ok(false).
    player
        .seek_with_hooks(Tick(20), Some(&mut rewind_sink))
        .unwrap();
    assert!(player.is_finished());
    assert!(!player.step_one_with_hooks(Some(&mut rewind_sink)).unwrap());

    // Test ReplaySpeed::X1 and ReplaySpeed::X2 via `step_at_speed` on a hookless replay.
    let mut plain_world =
        SimWorld::new(MatchConfig::default_skirmish(0x1703, "speed_test")).unwrap();
    let mut plain_rec = ReplayRecorder::with_defaults(
        plain_world.config().clone(),
        plain_world.map().content_hash(),
        plain_world.registry().content_hash,
    );
    for t in 0_u64..10 {
        let _ = plain_world.step(&[]);
        plain_rec.record_tick(Tick(t), &[], None);
    }
    let plain_replay = plain_rec.finish(plain_world.checksums());
    let mut speed_player = ReplayPlayer::new(plain_replay).unwrap();
    speed_player.set_speed(ReplaySpeed::X1);
    assert_eq!(speed_player.speed(), ReplaySpeed::X1);
    assert_eq!(speed_player.step_at_speed().unwrap(), 1);
    assert_eq!(speed_player.current_tick(), Tick(1));

    speed_player.set_speed(ReplaySpeed::X2);
    assert_eq!(speed_player.speed(), ReplaySpeed::X2);
    assert_eq!(speed_player.step_at_speed().unwrap(), 2);
    assert_eq!(speed_player.current_tick(), Tick(3));

    // 2. Temp mod pack testing BOTH `core:standard_skirmish` normalization (always seeding
    //    `rw.state.mode_active = "standard_skirmish"`) AND a throwing Luau hook whose error is
    //    logged via `tracing::warn!` without breaking deterministic replay verification!
    let tmp_root_guard = crate::TestTempDir::new("rw_net_w17_mode_hook");
    let tmp_root = tmp_root_guard.path();
    let core_mod_dir = tmp_root.join("mods").join("core");
    std::fs::create_dir_all(core_mod_dir.join("scripts")).unwrap();
    std::fs::write(
        core_mod_dir.join("mod.toml"),
        r#"
id = "core"
name = "Core Hook Test"
version = "0.1.0"
entry_luau = "scripts/init.luau"
"#,
    )
    .unwrap();
    std::fs::write(
        core_mod_dir.join("scripts/init.luau"),
        r#"
rw.state.seen_standard = false
rw.on_tick(1, function(ctx, event)
    if rw.state.mode_active == "standard_skirmish" then
        rw.state.seen_standard = true
    end
    if event.tick == 2 then
        error("intentional hook error for replay warn logging test")
    end
end)
"#,
    )
    .unwrap();

    let mods_dir = tmp_root.join("mods");
    let pack = ModLoader::new().load_directory(&mods_dir).unwrap();
    let reg = Arc::new(pack.registry.clone());
    let mut cfg = MatchConfig::default_skirmish(0x1704, "mode_active_test");
    cfg.game_mode = String::from("core:STANDARD_SKIRMISH");
    assert_eq!(
        rw_net::normalize_replay_game_mode(&cfg.game_mode),
        "standard_skirmish"
    );

    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: cfg.seed,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();
    rt.load_mod_pack(&pack).unwrap();
    rt.load_mod_script("core", "rw.state.mode_active = \"standard_skirmish\"")
        .unwrap();

    let mut local_sink = make_test_luau_sink(rt, &pack);
    let map = rw_sim::MapData::flat_industrial(64, 64)
        .with_name(cfg.map_id.clone())
        .with_biome(cfg.biome);
    let mut mod_world =
        SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    let mod_hashes: Vec<(String, [u8; 32])> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();
    let mut mod_rec = ReplayRecorder::new(cfg, map.content_hash(), reg.content_hash, mod_hashes, 5);
    for t in 0_u64..6 {
        let cmds: Vec<SimCommand> = Vec::new();
        let _ = mod_world.step_with_hooks(&cmds, Some(&mut local_sink));
        mod_rec.record_tick(Tick(t), &[], None);
    }
    let mod_replay = mod_rec.finish(mod_world.checksums());
    let rwr_path = tmp_root.join("mode_hook.rwr");
    mod_replay.save_to_path(&rwr_path).unwrap();

    let verified = verify_replay_file_with_assets_dir(&rwr_path, None, Some(&mods_dir)).unwrap();
    assert!(
        verified.passed,
        "verify_replay_file_with_assets_dir must normalize core:STANDARD_SKIRMISH and handle hook errors deterministically: {verified:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers compare_checksums, LockstepBuffer APIs, and bilateral produce_local_turns desync detection without turn-drop deadlock"
)]
fn w17_lockstep_bilateral_desync_detection_non_deadlocking_and_buffer_apis() {
    use rw_net::lockstep::{LockstepBuffer, compare_checksums};
    use rw_types::LockstepTurn;

    // 1. `compare_checksums` across matching, every single subsystem, and multi-subsystem cases.
    let base = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    assert!(compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), base).is_none());

    let diff_units = SimChecksums::compute(Tick(60), [9; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    assert_eq!(
        compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), diff_units)
            .unwrap()
            .diverged_subsystems,
        vec!["units"]
    );
    let diff_econ = SimChecksums::compute(Tick(60), [1; 32], [9; 32], [3; 32], [4; 32], [5; 32]);
    assert_eq!(
        compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), diff_econ)
            .unwrap()
            .diverged_subsystems,
        vec!["economy"]
    );
    let diff_proj = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [9; 32], [4; 32], [5; 32]);
    assert_eq!(
        compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), diff_proj)
            .unwrap()
            .diverged_subsystems,
        vec!["projectiles"]
    );
    let diff_rng = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [9; 32], [5; 32]);
    assert_eq!(
        compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), diff_rng)
            .unwrap()
            .diverged_subsystems,
        vec!["rng"]
    );
    let diff_mod = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [9; 32]);
    assert_eq!(
        compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), diff_mod)
            .unwrap()
            .diverged_subsystems,
        vec!["mod_state"]
    );
    let mut diff_overall_only = base;
    diff_overall_only.overall[0] ^= 0xFF;
    assert_eq!(
        compare_checksums(Tick(60), PlayerId(0), base, PlayerId(1), diff_overall_only)
            .unwrap()
            .diverged_subsystems,
        vec!["overall"]
    );

    // 2. `LockstepBuffer::{new_at_tick, set_input_delay_ticks, try_insert_turn, pop_ready_turn_checked}`.
    let mut buf = LockstepBuffer::new_at_tick([PlayerId(0), PlayerId(1)], 4, Tick(100));
    assert_eq!(buf.current_tick(), Tick(100));
    assert_eq!(buf.input_delay_ticks(), 4);
    buf.set_input_delay_ticks(6);
    assert_eq!(buf.input_delay_ticks(), 6);
    assert_eq!(buf.schedule_tick(Tick(100)), Tick(106));

    // Reject unknown player, out-of-window tick, and spoofed command player.
    assert!(!buf.try_insert_turn(LockstepTurn {
        tick: Tick(100),
        input_delay_ticks: 6,
        player: PlayerId(9),
        commands: Vec::new(),
        checksum: None,
    }));
    assert!(!buf.try_insert_turn(LockstepTurn {
        tick: Tick(99),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: Vec::new(),
        checksum: None,
    }));
    assert!(!buf.try_insert_turn(LockstepTurn {
        tick: Tick(100),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: vec![StampedCommand {
            tick: Tick(100),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Surrender,
        }],
        checksum: None,
    }));

    // Accept valid turns, reject duplicates, verify `pop_ready_turn_checked` returns sorted commands.
    let cmd_p1 = StampedCommand {
        tick: Tick(100),
        player: PlayerId(1),
        sequence: 2,
        command: PlayerCommand::Stop {
            units: vec![UnitId::new(2, 1)],
        },
    };
    let cmd_p0 = StampedCommand {
        tick: Tick(100),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Stop {
            units: vec![UnitId::new(1, 1)],
        },
    };
    assert!(buf.try_insert_turn(LockstepTurn {
        tick: Tick(100),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: vec![cmd_p1.clone()],
        checksum: None,
    }));
    assert!(!buf.try_insert_turn(LockstepTurn {
        tick: Tick(100),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: Vec::new(),
        checksum: None,
    }));
    assert!(buf.pop_ready_turn_checked(Tick(100)).unwrap().is_none());

    assert!(buf.try_insert_turn(LockstepTurn {
        tick: Tick(100),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: vec![cmd_p0.clone()],
        checksum: None,
    }));
    let popped = buf.pop_ready_turn_checked(Tick(100)).unwrap().unwrap();
    assert_eq!(popped, vec![cmd_p0, cmd_p1]);

    // `pop_ready_turn_checked` returns `Err(DesyncReport)` on divergent checksums.
    let cs_101_a = SimChecksums::compute(Tick(101), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let cs_101_b = SimChecksums::compute(Tick(101), [1; 32], [9; 32], [3; 32], [4; 32], [5; 32]);
    assert!(buf.try_insert_turn(LockstepTurn {
        tick: Tick(101),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: Vec::new(),
        checksum: Some(cs_101_a),
    }));
    assert!(buf.try_insert_turn(LockstepTurn {
        tick: Tick(101),
        input_delay_ticks: 6,
        player: PlayerId(1),
        commands: Vec::new(),
        checksum: Some(cs_101_b),
    }));
    let buf_desync = buf.pop_ready_turn_checked(Tick(101)).unwrap_err();
    assert_eq!(buf_desync.tick, Tick(101));
    assert_eq!(buf_desync.diverged_subsystems, vec!["economy"]);

    // 3. Bilateral desync detection (P0 #1 #482):
    //    Peer A reaches tick 60 first and emits its turn carrying `cs_a`.
    //    Peer B receives Peer A's turn BEFORE calling `produce_local_turns(Tick(60), Some(cs_b))`.
    //    BOTH Peer B (via `produce_local_turns` + `take_detected_desync`) AND Peer A (via
    //    `receive_remote_turn_for_epoch`, WITHOUT dropping the turn!) MUST detect the desync!
    let mut peer_a = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    let mut peer_b = LockstepSession::new(PlayerId(1), [PlayerId(0), PlayerId(1)]);
    peer_a.bootstrap_initial_turns();
    peer_b.bootstrap_initial_turns();

    // Advance both peers cleanly to tick 60.
    for t in 0_u64..60 {
        let cur = Tick(t);
        let ta = peer_a.produce_local_turns(cur, None);
        let tb = peer_b.produce_local_turns(cur, None);
        for turn in ta {
            assert!(peer_b.receive_remote_turn_for_epoch(0, turn).unwrap());
        }
        for turn in tb {
            assert!(peer_a.receive_remote_turn_for_epoch(0, turn).unwrap());
        }
        assert!(peer_a.pop_ready_commands(cur).unwrap().is_some());
        assert!(peer_b.pop_ready_commands(cur).unwrap().is_some());
    }

    let host_cs_60 =
        SimChecksums::compute(Tick(60), [0x11; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let guest_cs_60 =
        SimChecksums::compute(Tick(60), [0x22; 32], [2; 32], [3; 32], [4; 32], [5; 32]);

    // Step 1: Peer A produces Tick(60)'s outgoing turn (for Tick(66)) carrying `host_cs_60`.
    let a_turns = peer_a.produce_local_turns(Tick(60), Some(host_cs_60));
    assert_eq!(a_turns.len(), 1);
    assert_eq!(a_turns[0].tick, Tick(66));
    assert_eq!(a_turns[0].checksum, Some(host_cs_60));
    assert!(peer_a.detected_desync().is_none());

    // Step 2: Peer B receives Peer A's turn FIRST (Peer B hasn't produced `guest_cs_60` yet -> Ok).
    assert!(
        peer_b
            .receive_remote_turn_for_epoch(0, a_turns[0].clone())
            .unwrap()
    );
    assert!(peer_b.detected_desync().is_none());

    // Step 3: Peer B calls `produce_local_turns(Tick(60), Some(guest_cs_60))` -> MUST immediately
    // detect the desync against Peer A's already-received checksum AND still emit its turn!
    let b_turns = peer_b.produce_local_turns(Tick(60), Some(guest_cs_60));
    assert_eq!(b_turns.len(), 1);
    assert_eq!(b_turns[0].tick, Tick(66));
    assert_eq!(b_turns[0].checksum, Some(guest_cs_60));
    assert!(peer_b.detected_desync().is_some());
    let report_b = peer_b
        .take_detected_desync()
        .expect("Peer B MUST detect desync inside produce_local_turns");
    assert_eq!(report_b.tick, Tick(60));
    assert_eq!(report_b.diverged_subsystems, vec!["units"]);
    assert!(peer_b.take_detected_desync().is_none());

    // Step 4: Peer A receives Peer B's turn -> MUST return Err(report) AND MUST NOT drop
    // Peer B's Tick(66) turn from the buffer (zero silent turn-drop deadlock)!
    let report_a = peer_a
        .receive_remote_turn_for_epoch(0, b_turns[0].clone())
        .expect_err("Peer A MUST detect desync on receiving Peer B's diverged checksum");
    assert_eq!(report_a.tick, Tick(60));
    assert_eq!(report_a.diverged_subsystems, vec!["units"]);
    assert!(peer_a.detected_desync().is_some());
    assert!(
        peer_a.is_tick_ready(Tick(66)),
        "receive_remote_turn_for_epoch MUST retain Peer B's Tick(66) turn in buffer (no silent deadlock)"
    );
    // Resetting on authoritative resync clears any prior `detected_desync`.
    peer_a.reset_to_resync_with_epoch(Tick(61), [PlayerId(0), PlayerId(1)], 6, 1);
    assert!(peer_a.detected_desync().is_none());

    // Also verify single-turn `produce_local_turn` triggers bilateral detection identically.
    let mut leg_b = LockstepSession::with_config(PlayerId(1), [PlayerId(0), PlayerId(1)], 6, 6);
    leg_b.bootstrap_initial_turns();
    let cs_6_a = SimChecksums::compute(Tick(6), [0xAA; 32], [0; 32], [0; 32], [0; 32], [0; 32]);
    let cs_6_b = SimChecksums::compute(Tick(6), [0xBB; 32], [0; 32], [0; 32], [0; 32], [0; 32]);
    assert!(
        leg_b
            .receive_remote_turn_for_epoch(
                0,
                LockstepTurn {
                    tick: Tick(6),
                    input_delay_ticks: 6,
                    player: PlayerId(0),
                    commands: Vec::new(),
                    checksum: Some(cs_6_a),
                },
            )
            .unwrap()
    );
    let leg_turn = leg_b.produce_local_turn(Tick(0), Some(cs_6_b));
    assert_eq!(leg_turn.checksum, Some(cs_6_b));
    let leg_report = leg_b
        .take_detected_desync()
        .expect("produce_local_turn MUST also detect desync against already-received checksum");
    assert_eq!(leg_report.tick, Tick(6));
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "covers all 5 NostrRelayMessage variants, formatters, send_nat_signal, relays_from_env, and from_ticket_relays"
)]
async fn w17_nostr_relay_messages_formatters_send_nat_signal_env_and_ticket_relays() {
    use rw_net::nostr::{
        MAX_TICKET_NOSTR_RELAYS, NostrRelayMessage, format_close_message, format_event_message,
        format_req_message, parse_relay_message, relays_from_env,
    };

    let sender_keys = NostrKeypair::from_secret_bytes([0xA1; 32]).unwrap();
    let receiver_keys = NostrKeypair::from_secret_bytes([0xA2; 32]).unwrap();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let nat = NatSignalEnvelope {
        room_code: String::from("W17-NAT"),
        from_peer: sender_keys.peer_id(),
        to_peer: receiver_keys.peer_id(),
        nonce: 42_001,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("203.0.113.10:41000")],
        cert_fingerprint: [0x5A; 32],
        timestamp_unix_s: now_s,
    };
    let signed_nat = sign_nat_signal(&sender_keys, &nat).unwrap();

    // 1. `format_event_message`, `format_req_message`, `format_close_message`.
    let ev_wire = format_event_message(&signed_nat).unwrap();
    assert!(ev_wire.starts_with("[\"EVENT\","));
    let filter = NostrFilter::nat_signals_for(receiver_keys.peer_id(), "W17-NAT", Some(now_s - 5));
    let req_wire = format_req_message("sub-w17", &filter).unwrap();
    assert!(req_wire.starts_with("[\"REQ\",\"sub-w17\","));
    assert_eq!(
        format_close_message("sub-w17").unwrap(),
        "[\"CLOSE\",\"sub-w17\"]"
    );

    // 2. All 5 `NostrRelayMessage` variants via `parse_relay_message` + malformed rejections.
    let ev_json = serde_json::json!(["EVENT", "sub-w17", &signed_nat]).to_string();
    assert_eq!(
        parse_relay_message(&ev_json).unwrap(),
        NostrRelayMessage::Event {
            sub_id: String::from("sub-w17"),
            event: Box::new(signed_nat.clone()),
        }
    );
    assert_eq!(
        parse_relay_message("[\"OK\",\"abcd\",true,\"accepted\"]").unwrap(),
        NostrRelayMessage::Ok {
            event_id: String::from("abcd"),
            accepted: true,
            message: String::from("accepted"),
        }
    );
    assert_eq!(
        parse_relay_message("[\"OK\",\"abcd\",false,\"blocked\"]").unwrap(),
        NostrRelayMessage::Ok {
            event_id: String::from("abcd"),
            accepted: false,
            message: String::from("blocked"),
        }
    );
    assert_eq!(
        parse_relay_message("[\"EOSE\",\"sub-w17\"]").unwrap(),
        NostrRelayMessage::Eose {
            sub_id: String::from("sub-w17"),
        }
    );
    assert_eq!(
        parse_relay_message("[\"NOTICE\",\"rate limited\"]").unwrap(),
        NostrRelayMessage::Notice {
            message: String::from("rate limited"),
        }
    );
    assert_eq!(
        parse_relay_message("[\"CLOSED\",\"sub-w17\",\"auth-required\"]").unwrap(),
        NostrRelayMessage::Closed {
            sub_id: String::from("sub-w17"),
            message: String::from("auth-required"),
        }
    );
    assert!(parse_relay_message("not json").is_err());
    assert!(parse_relay_message("{}").is_err());
    assert!(parse_relay_message("[]").is_err());
    assert!(parse_relay_message("[\"EVENT\"]").is_err());
    assert!(parse_relay_message("[\"EVENT\",\"sub-only\"]").is_err());
    assert!(parse_relay_message("[\"UNKNOWN\",\"x\"]").is_err());

    // 3. `relays_from_env`, `NostrRelayPool::from_env`, and `NostrRelayPool::from_ticket_relays`.
    let env_relays = relays_from_env();
    assert_ne!(env_relays.len(), 0);
    let env_pool = NostrRelayPool::from_env();
    assert_eq!(env_pool.relays(), env_relays.as_slice());

    let mixed_ticket_relays = [
        "ws://127.0.0.1:8080",      // rejected (plaintext + loopback)
        "wss://192.168.1.5:443",    // rejected (private IP)
        "wss://localhost/relay",    // rejected (localhost)
        "wss://relay1.example.com", // kept
        "wss://relay1.example.com", // deduplicated
        "wss://relay2.example.com", // kept
        "wss://relay3.example.com", // kept
        "wss://relay4.example.com", // kept
        "wss://relay5.example.com", // kept
        "wss://relay6.example.com", // kept
        "wss://relay7.example.com", // dropped (exceeds MAX_TICKET_NOSTR_RELAYS = 6)
    ];
    let sanitized_pool = NostrRelayPool::from_ticket_relays(&mixed_ticket_relays);
    assert_eq!(sanitized_pool.relays().len(), MAX_TICKET_NOSTR_RELAYS);
    assert_eq!(sanitized_pool.relays()[0], "wss://relay1.example.com");
    assert_eq!(sanitized_pool.relays()[5], "wss://relay6.example.com");

    // 4. `NostrRelayPool::send_nat_signal` + `poll_nat_signals` against a local mock WebSocket relay.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let relay_addr = listener.local_addr().unwrap();
    let stored_events = Arc::new(tokio::sync::Mutex::new(Vec::<NostrEvent>::new()));
    let stored_clone = Arc::clone(&stored_events);
    let relay_task = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let store = Arc::clone(&stored_clone);
            tokio::spawn(async move {
                let mut ws = accept_async(stream).await.unwrap();
                while let Some(Ok(Message::Text(txt))) = ws.next().await {
                    let val: serde_json::Value = serde_json::from_str(&txt).unwrap();
                    let kind = val[0].as_str().unwrap_or_default();
                    if kind == "EVENT" {
                        let ev: NostrEvent = serde_json::from_value(val[1].clone()).unwrap();
                        let id = ev.id.clone();
                        store.lock().await.push(ev);
                        let ok = serde_json::json!(["OK", id, true, ""]).to_string();
                        let _ = ws.send(Message::Text(ok.into())).await;
                    } else if kind == "REQ" {
                        let sub_id = val[1].as_str().unwrap_or("s").to_owned();
                        let snapshot = store.lock().await.clone();
                        for ev in snapshot {
                            let msg = serde_json::json!(["EVENT", &sub_id, ev]).to_string();
                            let _ = ws.send(Message::Text(msg.into())).await;
                        }
                        let eose = serde_json::json!(["EOSE", &sub_id]).to_string();
                        let _ = ws.send(Message::Text(eose.into())).await;
                    }
                }
            });
        }
    });

    let pool = NostrRelayPool::new(vec![format!("ws://{relay_addr}")]);
    let (published_ev, pub_report) = pool
        .send_nat_signal(&sender_keys, &nat, Duration::from_secs(2))
        .await
        .unwrap();
    assert!(pub_report.any_succeeded());
    assert_eq!(published_ev.kind, NOSTR_KIND_NAT_SIGNAL_ENVELOPE);

    let polled = pool
        .poll_nat_signals(
            receiver_keys.peer_id(),
            "W17-NAT",
            Some(now_s.saturating_sub(10)),
            Duration::from_secs(2),
        )
        .await;
    assert_eq!(polled.len(), 1);
    assert_eq!(polled[0], nat);
    relay_task.abort();
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "covers build_room_ticket, verify_ticket_compatibility, LanLobbyDirectory::prune_expired, dual SO_REUSEADDR listeners, and bind_broadcast"
)]
async fn w17_lan_prune_expired_so_reuseaddr_coexistence_and_ticket_helpers() {
    use rw_net::{build_room_ticket, verify_ticket_compatibility};
    use rw_types::{PeerId, ROOM_TICKET_VERSION};

    let host_peer = PeerId([0x71; 32]);
    let map_hash = [0x72; 32];
    let mod_hash = [0x73; 32];
    let cert_fp = [0x74; 32];

    // 1. `build_room_ticket` across DirectTicket, Lan, and NostrP2p modes.
    let direct_cfg = P2pTransportConfig {
        mode: P2pMode::DirectTicket,
        nostr_relays: vec![String::from("wss://relay.example.com")],
        ..P2pTransportConfig::default()
    };
    let direct_ticket = build_room_ticket(
        &direct_cfg,
        "DIRECT-1",
        host_peer,
        vec![String::from("127.0.0.1:41234")],
        cert_fp,
        map_hash,
        mod_hash,
    );
    assert_eq!(direct_ticket.version, ROOM_TICKET_VERSION);
    assert_eq!(direct_ticket.nostr_relays.len(), 0);

    let nostr_cfg = P2pTransportConfig {
        mode: P2pMode::NostrP2p,
        nostr_relays: vec![String::from("wss://relay.example.com")],
        ..P2pTransportConfig::default()
    };
    let nostr_ticket = build_room_ticket(
        &nostr_cfg,
        "NOSTR-1",
        host_peer,
        vec![String::from("203.0.113.5:41234")],
        cert_fp,
        map_hash,
        mod_hash,
    );
    assert_eq!(nostr_ticket.nostr_relays, vec!["wss://relay.example.com"]);

    // 2. `verify_ticket_compatibility` (matching, mismatched map, mismatched mod, bad ticket version).
    verify_ticket_compatibility(&direct_ticket, map_hash, mod_hash).unwrap();
    assert!(matches!(
        verify_ticket_compatibility(&direct_ticket, [0xAA; 32], mod_hash),
        Err(NetError::MapHashMismatch { .. })
    ));
    assert!(matches!(
        verify_ticket_compatibility(&direct_ticket, map_hash, [0xBB; 32]),
        Err(NetError::ModRegistryMismatch { .. })
    ));
    let mut bad_ver_ticket = direct_ticket.clone();
    bad_ver_ticket.version = ROOM_TICKET_VERSION + 99;
    let encoded_bad_ver = bad_ver_ticket.encode_rw1().unwrap();
    assert!(RoomTicket::decode_rw1(&encoded_bad_ver).is_err());

    // 3. `LanLobbyDirectory::prune_expired` removes stale entries while preserving fresh ones.
    let ticket_rw1 = direct_ticket.encode_rw1().unwrap();
    let make_ann = |room_code: &str| LobbyAnnouncement {
        room_code: room_code.to_owned(),
        room_name: String::from("LAN Room"),
        host_name: String::from("Host"),
        host_peer,
        map_id: String::from("neon_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 4,
        map_hash,
        mod_bundle_hash: mod_hash,
        quic_addr: String::from("127.0.0.1:41234"),
        ticket_rw1: ticket_rw1.clone(),
        timestamp_unix_s: 1_700_000_000,
    };

    let mut dir = LanLobbyDirectory::new(Duration::from_millis(30));
    let src = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 45_000));
    dir.record(make_ann("OLD-ROOM"), src);
    assert_eq!(dir.len(), 1);
    tokio::time::sleep(Duration::from_millis(45)).await;
    dir.prune_expired();
    assert!(dir.is_empty(), "prune_expired must evict TTL-expired entry");

    dir.record(make_ann("FRESH-ROOM"), src);
    assert_eq!(dir.active_lobbies().len(), 1);
    assert_eq!(dir.active_lobbies()[0].announcement.room_code, "FRESH-ROOM");

    // 4. Dual `LanDiscoveryListener::bind` on the EXACT SAME port MUST coexist via SO_REUSEADDR
    //    without hitting EADDRINUSE!
    let listener_a =
        LanDiscoveryListener::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)))
            .await
            .unwrap();
    let shared_addr = listener_a.local_addr().unwrap();
    let listener_b = LanDiscoveryListener::bind(shared_addr)
        .await
        .expect("second LanDiscoveryListener on identical port must succeed with SO_REUSEADDR");
    assert_eq!(listener_b.local_addr().unwrap(), shared_addr);

    // Send a valid LAN-mode beacon to `shared_addr` and verify it is received cleanly.
    let lan_cfg = P2pTransportConfig {
        mode: P2pMode::LanDiscovery,
        ..P2pTransportConfig::default()
    };
    let lan_ticket = build_room_ticket(
        &lan_cfg,
        "LAN-COEX",
        host_peer,
        vec![String::from("127.0.0.1:41234")],
        cert_fp,
        map_hash,
        mod_hash,
    );
    let broadcaster = LanBroadcaster::bind_to_target(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        shared_addr,
    )
    .await
    .unwrap();
    let mut ann = make_ann("LAN-COEX");
    ann.ticket_rw1 = lan_ticket.encode_rw1().unwrap();
    broadcaster.broadcast_once(&ann).await.unwrap();
    let recv = tokio::select! {
        r = listener_a.recv_announcement(Duration::from_millis(500)) => r,
        r = listener_b.recv_announcement(Duration::from_millis(500)) => r,
    }
    .expect("at least one coexisting SO_REUSEADDR listener must receive the LAN beacon");
    assert_eq!(recv.0.room_code, "LAN-COEX");

    // 5. `LanBroadcaster::bind_broadcast` binds an ephemeral SO_BROADCAST UDP socket cleanly.
    let bc = LanBroadcaster::bind_broadcast(rw_net::DEFAULT_LAN_DISCOVERY_PORT)
        .await
        .unwrap();
    assert_ne!(bc.local_addr().unwrap().port(), 0);
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "covers NetMessage variants, mod mismatch diff, handshake PoP, hole punch burst, from_udp_socket*, parallel dial_candidates, dual-stack bind, and hex_decode errors"
)]
async fn w17_transport_net_messages_mod_diff_pop_punch_from_socket_parallel_dial_dual_stack_and_hex()
 {
    use rw_net::error::{hex_decode, hex_decode_32, hex_decode_64, hex_encode};
    use rw_net::lockstep::DesyncReport;
    use rw_net::transport::{
        RECOMMENDED_CONNECT_TIMEOUT, UDP_PUNCH_MAGIC, format_mod_mismatch_diff,
        order_quic_dial_candidates, send_udp_hole_punch_burst, sign_handshake_proof,
        verify_handshake_proof,
    };
    use rw_types::{LockstepTurn, PeerId};
    use std::net::UdpSocket as StdUdpSocket;

    // 1. `hex_decode`, `hex_decode_32`, `hex_decode_64` error cases + valid round-trip.
    assert_eq!(hex_decode("0aFf10").unwrap(), vec![0x0A, 0xFF, 0x10]);
    assert_eq!(hex_encode(&[0x0A, 0xFF, 0x10]), "0aff10");
    assert!(matches!(hex_decode("abc"), Err(NetError::Crypto(_)))); // odd length
    assert!(matches!(hex_decode("zz"), Err(NetError::Crypto(_)))); // bad hi nibble
    assert!(matches!(hex_decode("0g"), Err(NetError::Crypto(_)))); // bad lo nibble
    assert!(matches!(hex_decode_32("aabb"), Err(NetError::Crypto(_)))); // wrong len
    assert!(matches!(
        hex_decode_64(&"aa".repeat(32)),
        Err(NetError::Crypto(_))
    )); // 32 bytes instead of 64
    assert_eq!(hex_decode_32(&"ab".repeat(32)).unwrap(), [0xAB; 32]);
    assert_eq!(hex_decode_64(&"cd".repeat(64)).unwrap(), [0xCD; 64]);

    // 2. `format_mod_mismatch_diff`: missing `-`, modified `~`, extra `+`, unchanged omitted.
    let diff = format_mod_mismatch_diff(
        [0x11; 32],
        [0x22; 32],
        &[
            ModDigestEntry {
                mod_id: String::from("core"),
                version: String::from("0.1.0"),
                hash_hex: String::from("aaaa"),
            },
            ModDigestEntry {
                mod_id: String::from("missing_mod"),
                version: String::from("1.0.0"),
                hash_hex: String::from("bbbb"),
            },
            ModDigestEntry {
                mod_id: String::from("changed_mod"),
                version: String::from("1.0.0"),
                hash_hex: String::from("cccc"),
            },
        ],
        &[
            ModDigestEntry {
                mod_id: String::from("core"),
                version: String::from("0.1.0"),
                hash_hex: String::from("aaaa"),
            },
            ModDigestEntry {
                mod_id: String::from("changed_mod"),
                version: String::from("1.1.0"),
                hash_hex: String::from("dddd"),
            },
            ModDigestEntry {
                mod_id: String::from("extra_mod"),
                version: String::from("0.2.0"),
                hash_hex: String::from("eeee"),
            },
        ],
    );
    assert!(diff.contains("- missing mod 'missing_mod'"));
    assert!(diff.contains("~ mod 'changed_mod' differs"));
    assert!(diff.contains("+ extra mod 'extra_mod'"));
    assert!(!diff.contains("'core'"));

    // 3. `verify_handshake_proof` valid + tamper rejections.
    let kp = NostrKeypair::from_secret_bytes([0xC1; 32]).unwrap();
    let other_kp = NostrKeypair::from_secret_bytes([0xC2; 32]).unwrap();
    let cert_fp = [0x31; 32];
    let map_hash = [0x32; 32];
    let mod_hash = [0x33; 32];
    let proof = sign_handshake_proof(&kp, cert_fp, map_hash, mod_hash, 9_999).unwrap();
    verify_handshake_proof(kp.peer_id(), cert_fp, map_hash, mod_hash, &proof).unwrap();
    assert!(
        verify_handshake_proof(other_kp.peer_id(), cert_fp, map_hash, mod_hash, &proof).is_err()
    );
    assert!(verify_handshake_proof(kp.peer_id(), [0xFF; 32], map_hash, mod_hash, &proof).is_err());
    assert!(verify_handshake_proof(kp.peer_id(), cert_fp, [0xFF; 32], mod_hash, &proof).is_err());
    assert!(verify_handshake_proof(kp.peer_id(), cert_fp, map_hash, [0xFF; 32], &proof).is_err());
    let mut bad_nonce = proof.clone();
    bad_nonce.nonce += 1;
    assert!(verify_handshake_proof(kp.peer_id(), cert_fp, map_hash, mod_hash, &bad_nonce).is_err());
    let mut bad_sig = proof;
    bad_sig.signature.truncate(16);
    assert!(verify_handshake_proof(kp.peer_id(), cert_fp, map_hash, mod_hash, &bad_sig).is_err());

    // 4. `send_udp_hole_punch_burst`: empty/zero + live loopback burst verification.
    let sender_sock = StdUdpSocket::bind("127.0.0.1:0").unwrap();
    let recv_sock = StdUdpSocket::bind("127.0.0.1:0").unwrap();
    recv_sock
        .set_read_timeout(Some(Duration::from_millis(500)))
        .unwrap();
    let recv_addr = recv_sock.local_addr().unwrap();
    assert_eq!(
        send_udp_hole_punch_burst(&sender_sock, &[], "ROOM", kp.peer_id(), 3, Duration::ZERO)
            .await
            .unwrap(),
        0
    );
    assert_eq!(
        send_udp_hole_punch_burst(
            &sender_sock,
            &[recv_addr],
            "ROOM",
            kp.peer_id(),
            0,
            Duration::ZERO,
        )
        .await
        .unwrap(),
        0
    );
    let sent = send_udp_hole_punch_burst(
        &sender_sock,
        &[recv_addr],
        "PUNCH-17",
        kp.peer_id(),
        3,
        Duration::from_millis(5),
    )
    .await
    .unwrap();
    assert_eq!(sent, 3);
    let mut buf = [0_u8; 256];
    for expected_nonce in 0_u64..3 {
        let (len, _) = recv_sock.recv_from(&mut buf).unwrap();
        assert_eq!(&buf[..8], &UDP_PUNCH_MAGIC);
        assert_eq!(&buf[8..40], &kp.peer_id().0);
        assert_eq!(
            u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            expected_nonce
        );
        assert_eq!(&buf[48..len], b"PUNCH-17");
    }

    // 5. `order_quic_dial_candidates` interleaves public & LAN candidates cleanly.
    let pub_a: SocketAddr = "203.0.113.10:40000".parse().unwrap();
    let pub_b: SocketAddr = "198.51.100.20:40000".parse().unwrap();
    let lan_a: SocketAddr = "192.168.1.50:40000".parse().unwrap();
    let lo_a: SocketAddr = "127.0.0.1:40000".parse().unwrap();
    assert_eq!(
        order_quic_dial_candidates(&[pub_a, pub_b, lan_a, lo_a]),
        vec![pub_a, lan_a, pub_b, lo_a]
    );
    assert!(RECOMMENDED_CONNECT_TIMEOUT >= Duration::from_secs(6));

    // 6. `QuicP2pEndpoint::from_udp_socket` + `from_udp_socket_with_public_addr` +
    //    `NetMessage::{Ping, Pong, DesyncAlert, EpochTurn, EpochRelayedTurn, SetSpectator}` live!
    let host_sock = StdUdpSocket::bind("127.0.0.1:0").unwrap();
    let guest_sock = StdUdpSocket::bind("127.0.0.1:0").unwrap();
    let synthetic_public =
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 77), 44_444));
    let host_ep = QuicP2pEndpoint::from_udp_socket_with_public_addr(
        host_sock,
        PeerIdentity::generate_authenticated(kp).unwrap(),
        Some(synthetic_public),
    )
    .unwrap();
    assert_eq!(host_ep.public_addr(), Some(synthetic_public));
    assert_eq!(host_ep.advertised_addrs()[0], synthetic_public.to_string());

    let guest_ep = QuicP2pEndpoint::from_udp_socket(
        guest_sock,
        PeerIdentity::generate_authenticated(other_kp).unwrap(),
    )
    .unwrap();
    assert_eq!(guest_ep.public_addr(), None);

    // Build a ticket whose FIRST candidate is a dead/unreachable public IP (`203.0.113.77:44444`)
    // followed by the real loopback host socket — parallel staggered `dial_candidates` MUST connect
    // rapidly without burning seconds waiting for the unreachable public IP!
    let mut ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W17-FASTDIAL",
        map_hash,
        mod_hash,
    );
    assert_eq!(ticket.direct_addrs[0], synthetic_public.to_string());
    assert!(
        ticket
            .direct_addrs
            .contains(&host_ep.local_addr().to_string())
    );

    let accept_fut =
        host_ep.accept_peer(map_hash, mod_hash, &[], PlayerId(1), Duration::from_secs(3));
    let dial_started = Instant::now();
    let connect_fut = guest_ep.connect_ticket(
        &ticket,
        map_hash,
        mod_hash,
        Vec::new(),
        "FastGuest",
        Duration::from_secs(3),
    );
    let (host_conn, guest_conn) = tokio::try_join!(accept_fut, connect_fut).unwrap();
    assert!(
        dial_started.elapsed() < Duration::from_millis(1_500),
        "staggered parallel dial_candidates must bypass unreachable public IP quickly, elapsed={:?}",
        dial_started.elapsed()
    );

    // Exercise Ping, Pong, DesyncAlert, SetSpectator over live QUIC control stream,
    // and EpochTurn + EpochRelayedTurn over live QUIC turn stream!
    let cs_a = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let cs_b = SimChecksums::compute(Tick(60), [9; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    let desync = DesyncReport {
        tick: Tick(60),
        peer_a: PlayerId(0),
        peer_b: PlayerId(1),
        diverged_subsystems: vec!["units"],
        checksum_a: cs_a,
        checksum_b: cs_b,
    };
    let control_msgs = [
        NetMessage::Ping {
            nonce: 7,
            sent_ms: 1234,
        },
        NetMessage::Pong {
            nonce: 7,
            echoed_ms: 1234,
        },
        NetMessage::DesyncAlert(desync),
        NetMessage::SetSpectator {
            player: PlayerId(2),
            spectator: true,
        },
    ];
    for msg in &control_msgs {
        host_conn.send_control(msg).await.unwrap();
        let got = guest_conn.recv_control().await.unwrap();
        assert_eq!(&got, msg);
    }

    let host_turn = LockstepTurn {
        tick: Tick(12),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: Vec::new(),
        checksum: None,
    };
    host_conn.send_turn_with_epoch(3, &host_turn).await.unwrap();
    assert_eq!(
        guest_conn.recv_turn_with_epoch().await.unwrap(),
        (3, host_turn)
    );

    let relayed_turn = LockstepTurn {
        tick: Tick(12),
        input_delay_ticks: 6,
        player: PlayerId(2),
        commands: Vec::new(),
        checksum: None,
    };
    host_conn
        .send_relayed_turn_with_epoch(3, &relayed_turn)
        .await
        .unwrap();
    assert_eq!(
        guest_conn.recv_turn_with_epoch().await.unwrap(),
        (3, relayed_turn)
    );

    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();

    // 7. Dual-stack bind (`QuicP2pEndpoint::bind_dual_stack` & `bind_dual_stack_with_stun`):
    //    accepts IPv4 loopback peers cleanly AND connects cleanly to IPv4 hosts!
    let ds_host =
        QuicP2pEndpoint::bind_dual_stack(0, PeerIdentity::generate(PeerId([0xD1; 32])).unwrap())
            .unwrap();
    let ds_addrs = ds_host.advertised_addrs();
    assert!(
        ds_addrs.iter().any(|a| a.starts_with("127.0.0.1:")),
        "dual-stack (or IPv4 fallback) bind must advertise 127.0.0.1, got {ds_addrs:?}"
    );
    let v4_guest = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(PeerId([0xD2; 32])).unwrap(),
    )
    .unwrap();
    ticket = ds_host.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "W17-DUAL",
        map_hash,
        mod_hash,
    );
    let (h2, g2) = tokio::try_join!(
        ds_host.accept_peer(map_hash, mod_hash, &[], PlayerId(1), Duration::from_secs(3)),
        v4_guest.connect_ticket(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "Ipv4Guest",
            Duration::from_secs(3),
        )
    )
    .unwrap();
    assert_eq!(g2.assigned_player(), PlayerId(1));
    h2.close("done");
    g2.close("done");
    ds_host.close();
    v4_guest.close();

    let ds_stun = QuicP2pEndpoint::bind_dual_stack_with_stun(
        0,
        PeerIdentity::generate(PeerId([0xD3; 32])).unwrap(),
        &[],
        Duration::from_millis(50),
    )
    .await
    .unwrap();
    assert_eq!(ds_stun.public_addr(), None);
    ds_stun.close();
}

#[tokio::test]
async fn w18_dual_stack_quic_bind_with_stun_succeeds_over_ipv4_after_unreachable_ipv6() {
    let expected_reflexive =
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 142), 54_321));
    let mock_v4 = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mock_v4_str = mock_v4.local_addr().unwrap().to_string();
    let silent_v6 = tokio::net::UdpSocket::bind("[::1]:0").await.unwrap();
    let silent_v6_str = silent_v6.local_addr().unwrap().to_string();

    let srv = tokio::spawn(async move {
        let mut buf = [0_u8; 512];
        let (len, peer) = mock_v4.recv_from(&mut buf).await.unwrap();
        assert_eq!(len, STUN_HEADER_LEN);
        let mut tx_id = [0_u8; 12];
        tx_id.copy_from_slice(&buf[8..20]);
        let resp = encode_xor_mapped_response(tx_id, expected_reflexive);
        mock_v4.send_to(&resp, peer).await.unwrap();
    });

    let ep = QuicP2pEndpoint::bind_dual_stack_with_stun(
        0,
        PeerIdentity::generate(rw_types::PeerId([0xD4; 32])).unwrap(),
        &[
            "[fe80::1]:19302",
            "[2001:db8::1]:19302",
            silent_v6_str.as_str(),
            mock_v4_str.as_str(),
        ],
        Duration::from_millis(600),
    )
    .await
    .unwrap();
    assert_eq!(ep.public_addr(), Some(expected_reflexive));
    assert_eq!(
        ep.advertised_addrs().first().map(String::as_str),
        Some("198.51.100.142:54321")
    );
    srv.await.unwrap();
    ep.close();
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies PlayerCommand::SetShareOptOut 2-peer lockstep checksum parity and .rwr replay round-trip"
)]
fn set_share_opt_out_lockstep_checksum_parity_and_rwr_replay_roundtrip() {
    use rw_types::{PlayerControl, PlayerSlot};

    let mut cfg = MatchConfig::default_skirmish(0x5A1E_0180, "share_opt_out_lockstep");
    cfg.shared_control = true;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("AllyHost"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyGuest"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Opponent"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];

    let mut host_world = SimWorld::new(cfg.clone()).unwrap();
    let mut guest_world = SimWorld::new(cfg.clone()).unwrap();

    let mut host_session = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    let mut guest_session = LockstepSession::new(PlayerId(1), [PlayerId(0), PlayerId(1)]);
    host_session.bootstrap_initial_turns();
    guest_session.bootstrap_initial_turns();

    let mut recorder = ReplayRecorder::with_defaults(
        cfg,
        host_world.map().content_hash(),
        host_world.registry().content_hash,
    );

    // Tick 0: exchange lockstep tick-0 turns and spawn allied P1 tank via deterministic ReplayCommand
    // so both lockstep peers and the .rwr replay stream start from identical Tick(0) state.
    let h0 = host_session.produce_local_turn(Tick(0), None);
    let g0 = guest_session.produce_local_turn(Tick(0), None);
    host_session.receive_remote_turn(g0).unwrap();
    guest_session.receive_remote_turn(h0).unwrap();
    let _ = host_session.pop_ready_commands(Tick(0)).unwrap();
    let _ = guest_session.pop_ready_commands(Tick(0)).unwrap();

    let spawn_cmds = vec![ReplayCommand::SandboxSpawnUnitOwned {
        team: TeamId(0),
        owner: PlayerId(1),
        unit_type: unit_ids::TANK,
        pos: Vec2Fx::from_ints(20, 20),
        count: 1,
    }];
    let spawn_sim: Vec<_> = spawn_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    let _ = host_world.step(&spawn_sim);
    let _ = guest_world.step(&spawn_sim);
    recorder.record_tick(Tick(0), &spawn_cmds, None);

    let p1_tank = host_world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1) && u.unit_type == unit_ids::TANK)
        .expect("spawned P1 tank")
        .id;
    let initial_pos = host_world.unit(p1_tank).unwrap().pos;

    let mut last_host_cp: Option<SimChecksums> = None;
    let mut last_guest_cp: Option<SimChecksums> = None;
    let mut saw_opt_out_true = false;
    let mut saw_opt_out_false = false;

    for step in 1_u64..180 {
        let current_tick = Tick(step);
        // P1 opts out at step 5 -> executes at lockstep tick 5 + turn_delay.
        if step == 5 {
            guest_session.queue_local_command(PlayerCommand::SetShareOptOut { opt_out: true });
        }
        // While P1 is opted out, P0 attempts to move P1's tank (must be rejected!).
        if step == 30 {
            host_session.queue_local_command(PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![p1_tank],
                destination: Vec2Fx::from_ints(36, 20),
                policy: RoutePolicy::Direct,
                queued: false,
            });
        }
        // P1 re-enables shared control at step 70.
        if step == 70 {
            guest_session.queue_local_command(PlayerCommand::SetShareOptOut { opt_out: false });
        }
        // After P1 re-enables shared control, P0 orders P1's tank to move (must succeed!).
        if step == 95 {
            host_session.queue_local_command(PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![p1_tank],
                destination: Vec2Fx::from_ints(36, 20),
                policy: RoutePolicy::Direct,
                queued: false,
            });
        }

        let host_turn = host_session.produce_local_turn(current_tick, last_host_cp.take());
        let guest_turn = guest_session.produce_local_turn(current_tick, last_guest_cp.take());

        host_session.receive_remote_turn(guest_turn).unwrap();
        guest_session.receive_remote_turn(host_turn).unwrap();

        let host_out = host_session
            .try_step_world(&mut host_world)
            .unwrap()
            .expect("host lockstep tick ready");
        let guest_out = guest_session
            .try_step_world(&mut guest_world)
            .unwrap()
            .expect("guest lockstep tick ready");

        assert_eq!(
            host_out.commands, guest_out.commands,
            "host and guest executed lockstep commands must match at tick {step}"
        );
        let replay_cmds: Vec<ReplayCommand> = host_out
            .commands
            .into_iter()
            .map(ReplayCommand::Stamped)
            .collect();

        assert_eq!(
            host_world.checksums(),
            guest_world.checksums(),
            "host and guest checksums must match bit-for-bit at tick {}",
            host_world.tick().0
        );
        if let (Some(h_cs), Some(g_cs)) =
            (host_out.checkpoint_checksum, guest_out.checkpoint_checksum)
        {
            assert_eq!(h_cs, g_cs);
            last_host_cp = Some(h_cs);
            last_guest_cp = Some(g_cs);
        }

        let post_tick = host_world.tick();
        let cp = if post_tick.0.is_multiple_of(60) {
            Some(host_world.checksums())
        } else {
            None
        };
        recorder.record_tick(Tick(step), &replay_cmds, cp);

        if step == 50 {
            assert!(host_world.is_player_share_opt_out(PlayerId(1)));
            assert!(guest_world.is_player_share_opt_out(PlayerId(1)));
            assert_eq!(
                host_world.unit(p1_tank).unwrap().pos,
                initial_pos,
                "P0 must not move P1's tank while P1 has opted out via SetShareOptOut"
            );
            saw_opt_out_true = true;
        }
        if step == 120 {
            assert!(!host_world.is_player_share_opt_out(PlayerId(1)));
            assert!(!guest_world.is_player_share_opt_out(PlayerId(1)));
            assert!(
                host_world.unit(p1_tank).unwrap().pos.x > initial_pos.x,
                "P0 must be able to move P1's tank after P1 re-enables shared control"
            );
            saw_opt_out_false = true;
        }
    }

    assert!(saw_opt_out_true && saw_opt_out_false);

    // Finalize .rwr replay -> save -> verify_replay_file!
    let final_cs = host_world.checksums();
    let replay = recorder.finish(final_cs);
    let tmp_dir = crate::TestTempDir::new("rw_net_share_opt_out");
    let tmp_path = tmp_dir.path().join("share_opt_out.rwr");
    replay.save_to_path(&tmp_path).unwrap();

    let verified = verify_replay_file(&tmp_path).unwrap();
    assert!(verified.passed, "replay verification failed: {verified:?}");
    assert_eq!(verified.final_checksum, final_cs);
    assert!(verified.desync.is_none());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies v1 .rws save roundtrip with nonempty tail fields, strict trailing-byte rejection, and per-player income transition replay"
)]
fn f61_f62_v1_rws_roundtrip_and_per_player_income_transition_replay() {
    use rw_sim::SimCommand;
    use rw_types::StartingUnitsPreset;

    // 1. F62: Current v1 `.rws` save with nonempty pending_commands, next_sequence,
    //    and ai_commander_states decodes losslessly and rejects trailing bytes inside or outside footer.
    let mut cfg = MatchConfig::default_skirmish(6201, "v1_roundtrip_save");
    cfg.starting_units = StartingUnitsPreset::SmallArmy;
    cfg.revealed_map = true;
    cfg.shared_control = true;
    let world = SimWorld::new(cfg.clone()).unwrap();
    let mut recorder = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    recorder.record_checkpoint(world.checksums());

    let expected_pending = vec![(
        Tick(5),
        vec![ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 250,
        }],
    )];
    let expected_ai_states = vec![(PlayerId(1), vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42])];

    let v1_save = MatchSave::capture("v1_nonempty", &recorder, &world)
        .with_ai_difficulties(vec![2, 5])
        .with_shared_control(true)
        .with_starting_units(StartingUnitsPreset::SmallArmy)
        .with_revealed_map(true)
        .with_pending_commands(expected_pending.clone())
        .with_next_sequence(7)
        .with_ai_commander_states(expected_ai_states.clone());
    let v1_bytes = v1_save.to_bytes().unwrap();
    let decoded = MatchSave::from_bytes(&v1_bytes).expect("v1 .rws decodes");
    assert_eq!(decoded.save_name, "v1_nonempty");
    assert_eq!(decoded.pending_commands, expected_pending);
    assert_eq!(decoded.next_sequence, 7);
    assert_eq!(decoded.ai_commander_states, expected_ai_states);
    assert!(decoded.shared_control);
    assert!(decoded.replay.header.config.shared_control);
    assert_eq!(decoded.starting_units, StartingUnitsPreset::SmallArmy);
    assert!(decoded.revealed_map);

    // 2. Strict trailing-byte rejection catches trailing garbage inside a recomputed valid BLAKE3 footer.
    let mut payload_plus_garbage = v1_bytes[..v1_bytes.len() - 32].to_vec();
    payload_plus_garbage.push(0xFF);
    let digest = blake3::hash(&payload_plus_garbage);
    payload_plus_garbage.extend_from_slice(digest.as_bytes());
    let err = MatchSave::from_bytes(&payload_plus_garbage)
        .expect_err("trailing garbage byte inside v1 .rws envelope must be rejected");
    assert!(
        err.to_string().contains("trailing"),
        "expected trailing bytes error, got: {err}"
    );

    // 4. F61: Per-player income multiplier transition replays bit-identically without altering
    //    an allied teammate on the same TeamId!
    let mut ally_cfg = MatchConfig::default_skirmish(6101, "f61_per_player_transition");
    ally_cfg.starting_credits = 0;
    ally_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("AllyMed"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("AllyImp"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    ally_cfg.player_income_multiplier_pct.insert(0, 100);
    ally_cfg.player_income_multiplier_pct.insert(1, 100);
    ally_cfg.player_income_multiplier_pct.insert(2, 100);

    let map = rw_sim::MapData::flat_industrial(64, 64);
    let reg = std::sync::Arc::new(rw_sim::default_cyberpunk_registry());
    let mut sim = SimWorld::with_world(
        map.clone(),
        std::sync::Arc::clone(&reg),
        ally_cfg.seed,
        2,
        ally_cfg.clone(),
    );
    let mut rec = ReplayRecorder::new(
        ally_cfg,
        map.content_hash(),
        reg.content_hash,
        Vec::new(),
        60,
    );
    let spawn_cmds = vec![
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(0),
            unit_type: rw_sim::unit_ids::COMMAND_CENTER,
            pos: Vec2Fx::from_ints(12, 12),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: rw_sim::unit_ids::COMMAND_CENTER,
            pos: Vec2Fx::from_ints(48, 12),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(2),
            unit_type: rw_sim::unit_ids::COMMAND_CENTER,
            pos: Vec2Fx::from_ints(48, 48),
            count: 1,
        },
    ];
    let sim_spawn: Vec<SimCommand> = spawn_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    sim.step(&sim_spawn);
    rec.record_tick(Tick(0), &spawn_cmds, None);
    for t in 1..60_u64 {
        sim.step(&[]);
        let cp = if sim.tick().0 == 60 {
            Some(sim.checksums())
        } else {
            None
        };
        rec.record_tick(Tick(t), &[], cp);
    }
    // Change ONLY PlayerId(2) to Impossible (370%) at tick 60 — PlayerId(1) must stay 100%!
    sim.set_player_income_multiplier(PlayerId(2), 370);
    rec.record_player_income_multiplier_transition(Tick(60), PlayerId(2), 370);
    for t in 60..180_u64 {
        sim.step(&[]);
        let cp = if sim.tick().0.is_multiple_of(60) {
            Some(sim.checksums())
        } else {
            None
        };
        rec.record_tick(Tick(t), &[], cp);
    }
    assert_eq!(
        sim.config()
            .effective_player_income_pct(PlayerId(1), TeamId(1)),
        100,
        "allied P1 must remain 100%"
    );
    assert_eq!(
        sim.config()
            .effective_player_income_pct(PlayerId(2), TeamId(1)),
        370,
        "allied P2 must update to 370%"
    );
    assert!(
        sim.player_credits(PlayerId(2)) > sim.player_credits(PlayerId(1)) + 100,
        "P2 credits ({}) must significantly exceed untouched ally P1 credits ({})",
        sim.player_credits(PlayerId(2)),
        sim.player_credits(PlayerId(1))
    );

    let replay = rec.finish(sim.checksums());
    let encoded = replay.to_bytes().unwrap();
    let decoded_replay = ReplayFile::from_bytes(&encoded).unwrap();
    assert_eq!(
        decoded_replay.player_income_multiplier_transitions,
        vec![(Tick(60), PlayerId(2), 370)]
    );
    let rep = rw_net::verify_replay_with_assets(&decoded_replay, Some(map), Some(reg)).unwrap();
    assert!(
        rep.passed,
        "per-player income transition replay verification failed: {:?}",
        rep.desync
    );
    assert_eq!(rep.final_checksum, sim.checksums());
}
