//! Focused Pass-2 regression tests covering `P2NR-002`..`P2NR-008`, `P2NR-016`..`P2NR-025`,
//! `P2NR-034`, and `P2NR-035` across `crates/net`.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use rw_modding::ModLoader;
use rw_net::error::unix_timestamp_secs;
use rw_net::lan::{
    LanBroadcaster, LanDiscoveryListener, LanLobbyDirectory, LobbyAnnouncement,
    MAX_LAN_LOBBIES_PER_SOURCE_IP, MAX_LOBBY_NAME_BYTES, MAX_TICKET_DIRECT_ADDRS, decode_beacon,
    encode_beacon,
};
use rw_net::lockstep::{
    LockstepSession, MAX_COMMAND_UNITS, MAX_TURN_COMMANDS, validate_lockstep_turn_commands,
};
use rw_net::nostr::{
    MAX_NAT_SIGNAL_ENDPOINTS, NOSTR_KIND_NAT_SIGNAL_ENVELOPE, NostrEvent, NostrFilter,
    NostrKeypair, NostrRelayPool, is_forbidden_relay_ip, nat_signal_d_tag,
    parse_lobby_announcement, parse_nat_signal, parse_relay_message, sanitize_ticket_relays,
    sign_lobby_announcement, sign_nat_signal,
};
use rw_net::replay::{
    CommandAuthority, MatchSave, ReplayRecorder, verify_replay_file_with_assets_dir,
};
use rw_net::stun::{
    discover_public_addr_on_socket, encode_xor_mapped_response, parse_binding_response,
};
use rw_net::transport::{
    MAX_MULTIPLAYER_PLAYERS, NET_PROTOCOL_VERSION, NetMessage, PeerIdentity, QuicP2pEndpoint,
    build_pinned_client_config, peer_server_name, send_udp_hole_punch_burst,
};
use rw_net::{NetError, hex32};
use rw_sim::tmx::load_tmx_map;
use rw_sim::{SimCommand, SimWorld};
use rw_types::{
    BiomeKind, MatchConfig, ModeRules, NatSignalEnvelope, NatSignalKind, P2pMode,
    P2pTransportConfig, PingKind, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    ROOM_TICKET_VERSION, RoomTicket, SimChecksums, TeamId, Tick, UnitId, Vec2Fx,
};
use tokio::net::TcpListener;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn make_valid_lobby(
    kp: &NostrKeypair,
    mode: P2pMode,
    room_code: &str,
    ts: u64,
) -> (RoomTicket, LobbyAnnouncement) {
    let map_hash = [0x12; 32];
    let mod_hash = [0x34; 32];
    let ticket = RoomTicket {
        version: ROOM_TICKET_VERSION,
        room_code: room_code.to_owned(),
        host_peer: kp.peer_id(),
        mode,
        direct_addrs: vec![String::from("127.0.0.1:37777")],
        nostr_relays: Vec::new(),
        cert_fingerprint: [0x56; 32],
        map_hash,
        mod_registry_hash: mod_hash,
    };
    let ann = LobbyAnnouncement {
        room_code: room_code.to_owned(),
        room_name: String::from("Test Lobby"),
        host_name: String::from("Host"),
        host_peer: kp.peer_id(),
        map_id: String::from("dual_ridge"),
        biome: BiomeKind::NeonRidge,
        fog_mode: rw_types::FogMode::Los,
        player_count: 1,
        max_players: 4,
        map_hash,
        mod_bundle_hash: mod_hash,
        quic_addr: String::from("127.0.0.1:37777"),
        ticket_rw1: ticket.encode_rw1().unwrap(),
        timestamp_unix_s: ts,
    };
    (ticket, ann)
}

/// `P2NR-002`: `resolve_map_for_replay` must resolve maps in `maps/campaign/`,
/// `maps/challenge/`, and `maps/survival/` for both `.rwr` verification and `.rws` restore.
#[test]
fn p2nr002_replay_and_save_resolve_campaign_challenge_and_survival_maps() {
    let root = workspace_root();
    let maps_dir = root.join("maps");
    let mods_dir = root.join("mods");
    let pack = ModLoader::new()
        .load_directory(&mods_dir)
        .expect("load core mods");
    let reg = Arc::new(pack.registry.clone());
    let mod_hashes: Vec<(String, [u8; 32])> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();

    let scenario_paths = [
        maps_dir.join("campaign/campaign_m01_dividing_river.tmx"),
        maps_dir.join("challenge/challenge_artillery.tmx"),
        maps_dir.join("survival/survival_surrounded.tmx"),
    ];

    let tmp_dir_guard = crate::TestTempDir::new("rw_p2nr002");
    let tmp_dir = tmp_dir_guard.path();

    for (idx, tmx_path) in scenario_paths.iter().enumerate() {
        let loaded = load_tmx_map(tmx_path).expect("load scenario tmx");
        let seed = 9001 + idx as u64;
        let mut cfg = MatchConfig::default_skirmish(seed, &loaded.metadata.id);
        cfg.biome = loaded.map.biome;
        cfg.mode_rules = pack
            .game_modes
            .iter()
            .find(|m| m.id() == cfg.game_mode)
            .map(|m| {
                let mut rules = m.rules();
                rules.tech_level_cap = m.tech_level_cap.clamp(1, 4);
                rules
            });
        let mut rt = rw_modding::LuauRuntime::new(rw_modding::LuauRuntimeConfig {
            seed,
            ..rw_modding::LuauRuntimeConfig::default()
        })
        .expect("luau runtime");
        rt.load_mod_pack(&pack).expect("load mod pack");
        let _ = rw_modding::seed_game_mode_state(&mut rt, &cfg.game_mode);
        let mut sink = rw_net::mod_bridge::LuauModBridgeCore::new(
            rt,
            pack.unit_ids_by_name.clone(),
            pack.weapon_ids_by_name.clone(),
            pack.ability_ids_by_name.clone(),
            "p2nr002_test",
        );
        let mut world = SimWorld::with_world(
            loaded.map.clone(),
            Arc::clone(&reg),
            cfg.seed,
            2,
            cfg.clone(),
        );
        let mut rec = ReplayRecorder::new(
            cfg,
            loaded.map.content_hash(),
            reg.content_hash,
            mod_hashes.clone(),
            60,
        );
        rec.record_checkpoint(world.checksums());
        for t in 0_u64..15 {
            world.step_with_hooks(&[], Some(&mut sink));
            rec.record_tick(Tick(t), &[], None);
        }

        // Verify `.rws` save restore using `maps_dir` + `mods_dir`.
        let save = MatchSave::capture("scenario_save", &rec, &world);
        let bytes = save.to_bytes().expect("encode .rws");
        let decoded = MatchSave::from_bytes(&bytes).expect("decode .rws");
        let restored = decoded
            .restore_world_with_assets_dir(Some(&maps_dir), Some(&mods_dir))
            .expect("restore scenario .rws");
        assert_eq!(restored.checksums(), world.checksums());

        // Verify `.rwr` file using `maps_dir` + `mods_dir`.
        let rwr_path = tmp_dir.join(format!("scenario_{idx}.rwr"));
        rec.finish(world.checksums())
            .save_to_path(&rwr_path)
            .expect("save .rwr");
        let report =
            verify_replay_file_with_assets_dir(&rwr_path, Some(&maps_dir), Some(&mods_dir))
                .expect("verify scenario .rwr");
        assert!(
            report.passed,
            "scenario replay {:?} must verify cleanly: {:?}",
            tmx_path.file_name(),
            report.desync
        );
    }
}

/// `P2NR-003`: `LockstepSession` chunks `> MAX_TURN_COMMANDS` across ticks without dropping turns,
/// rejects oversized local commands, and bounds `produce_local_turns` to `max_ahead_ticks`.
#[test]
fn p2nr003_lockstep_chunks_overflow_commands_and_bounds_ahead_horizon() {
    let players = [PlayerId(0), PlayerId(1)];
    let mut sess = LockstepSession::new(PlayerId(0), players);
    sess.bootstrap_initial_turns();

    // Queue an oversized single command (> MAX_COMMAND_UNITS) -> dropped before poisoning turns.
    let huge_units: Vec<UnitId> = (0..=MAX_COMMAND_UNITS)
        .map(|i| UnitId::new(u32::try_from(i).unwrap(), 1))
        .collect();
    sess.queue_local_command(PlayerCommand::Stop { units: huge_units });
    assert_eq!(
        sess.produce_local_turns(Tick(0), None)[0].commands.len(),
        0,
        "oversized local command must be rejected upfront"
    );

    // Queue 300 valid commands (> MAX_TURN_COMMANDS = 256) -> chunked as 256 + 44 across ticks.
    for _ in 0..300 {
        sess.queue_local_command(PlayerCommand::SetShareOptOut { opt_out: true });
    }
    let t1 = sess.produce_local_turns(Tick(1), None);
    assert_eq!(t1.len(), 1);
    assert_eq!(t1[0].commands.len(), MAX_TURN_COMMANDS);
    validate_lockstep_turn_commands(&t1[0]).expect("chunk 1 must pass validation");

    let t2 = sess.produce_local_turns(Tick(2), None);
    assert_eq!(t2.len(), 1);
    assert_eq!(t2[0].commands.len(), 44);
    validate_lockstep_turn_commands(&t2[0]).expect("chunk 2 must pass validation");

    // Large current_tick jump must clamp loop to `max_ahead_ticks` and never advance past buffer.
    let max_ahead = sess.max_ahead_ticks();
    let burst = sess.produce_local_turns(Tick(100_000), None);
    assert!(
        (burst.len() as u64) <= max_ahead + 1,
        "produce_local_turns burst {} exceeded max_ahead {max_ahead}",
        burst.len()
    );
    assert_eq!(
        sess.next_local_turn_tick(),
        burst.last().map(|t| t.tick.advancing(1))
    );
}

/// `P2NR-004`: `accept_peer_inner` skips a staggered-dial loser connection that closes before
/// opening a control stream and succeeds on the winning candidate right behind it.
#[tokio::test]
async fn p2nr004_accept_peer_skips_closed_staggered_dial_loser_connection() {
    let host_keys = NostrKeypair::from_secret_bytes([0x61; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x62; 32]).unwrap();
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
    let map_hash = [0xAA; 32];
    let mod_hash = [0xBB; 32];
    let ticket = host_ep.create_ticket(
        &P2pTransportConfig {
            mode: P2pMode::DirectTicket,
            ..P2pTransportConfig::default()
        },
        "STAGGER-OK",
        map_hash,
        mod_hash,
    );

    // Spawn a raw client that completes QUIC TLS handshake and immediately closes without
    // opening any control stream (simulating a losing staggered-dial candidate).
    let raw_client = quinn::Endpoint::client(loopback).unwrap();
    let client_cfg = build_pinned_client_config(ticket.cert_fingerprint).unwrap();
    let sni = peer_server_name(ticket.host_peer);
    let host_addr = host_ep.local_addr();

    let (h_res, g_res) = tokio::join!(
        host_ep.accept_authenticated_peer_with_slot_resolver(
            map_hash,
            mod_hash,
            &[],
            |_| Ok(PlayerId(1)),
            Duration::from_secs(4),
        ),
        async {
            let loser = raw_client
                .connect_with(client_cfg, host_addr, &sni)
                .unwrap()
                .await
                .unwrap();
            loser.close(0_u32.into(), b"staggered_dial_loser");
            tokio::time::sleep(Duration::from_millis(20)).await;
            guest_ep
                .connect_ticket(
                    &ticket,
                    map_hash,
                    mod_hash,
                    Vec::new(),
                    "WinnerGuest",
                    Duration::from_secs(4),
                )
                .await
        }
    );
    let host_conn = h_res.expect("host must skip closed loser and accept winner");
    let guest_conn = g_res.expect("winner guest must connect cleanly");
    assert_eq!(host_conn.remote_player_name(), "WinnerGuest");
    guest_conn.close("done");
    host_conn.close("done");
    raw_client.close(0_u32.into(), b"done");
    guest_ep.close();
    host_ep.close();
}

/// `P2NR-005`: Validates `NatSignalEnvelope.endpoints` cap & target IP filtering, plus
/// `LobbyAnnouncement` / `RoomTicket` string, player slot, and collection bounds.
#[test]
fn p2nr005_nat_signal_and_lobby_announcement_bounds_and_target_validation() {
    let kp = NostrKeypair::from_secret_bytes([0x71; 32]).unwrap();
    let to_peer = NostrKeypair::from_secret_bytes([0x72; 32])
        .unwrap()
        .peer_id();
    let now = unix_timestamp_secs();

    let make_nat = |endpoints: Vec<String>, room_code: &str| {
        let env = NatSignalEnvelope {
            room_code: room_code.to_owned(),
            from_peer: kp.peer_id(),
            to_peer,
            kind: NatSignalKind::PunchOffer,
            endpoints,
            cert_fingerprint: [0x11; 32],
            nonce: 1,
            timestamp_unix_s: now,
        };
        sign_nat_signal(&kp, &env).unwrap()
    };

    // Too many endpoints (> MAX_NAT_SIGNAL_ENDPOINTS = 16).
    let too_many: Vec<String> = (0..=MAX_NAT_SIGNAL_ENDPOINTS)
        .map(|i| format!("203.0.113.10:{}", 40_000 + i))
        .collect();
    assert!(matches!(
        parse_nat_signal(&make_nat(too_many, "ROOM1")),
        Err(NetError::InvalidFrame(_))
    ));

    // Forbidden targets: broadcast, unspecified, multicast, link-local/metadata, port 0, garbage.
    for bad_ep in [
        "255.255.255.255:9",
        "0.0.0.0:37777",
        "224.0.0.1:37777",
        "169.254.169.254:80",
        "[fe80::1]:37777",
        "203.0.113.10:0",
        "not-a-socket",
    ] {
        assert!(
            matches!(
                parse_nat_signal(&make_nat(vec![bad_ep.to_owned()], "ROOM1")),
                Err(NetError::InvalidFrame(_))
            ),
            "NAT signal must reject forbidden endpoint {bad_ep}"
        );
    }

    // Valid endpoints (public + LAN + loopback) pass.
    let valid_ev = make_nat(
        vec![
            String::from("203.0.113.10:40000"),
            String::from("192.168.1.20:40000"),
            String::from("127.0.0.1:40000"),
        ],
        "ROOM1",
    );
    assert_eq!(parse_nat_signal(&valid_ev).unwrap().endpoints.len(), 3);

    // Lobby announcement bounds on Nostr & LAN.
    let (mut ticket, mut ann) = make_valid_lobby(&kp, P2pMode::NostrP2p, "LOB-1", now);
    ann.room_name = "X".repeat(MAX_LOBBY_NAME_BYTES + 1);
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&kp, &ann, now).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    ann.room_name = String::from("OK");
    ann.player_count = 5;
    ann.max_players = 4;
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&kp, &ann, now).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    ann.player_count = 1;
    ann.max_players = u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap() + 1;
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&kp, &ann, now).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    ann.max_players = 4;
    ticket.direct_addrs = (0..=MAX_TICKET_DIRECT_ADDRS)
        .map(|i| format!("203.0.113.10:{}", 37_000 + i))
        .collect();
    ann.ticket_rw1 = ticket.encode_rw1().unwrap();
    assert!(matches!(
        parse_lobby_announcement(&sign_lobby_announcement(&kp, &ann, now).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));
}

/// `P2NR-006`: `Duration::MAX` timeouts must never panic with `Instant + Duration` overflow.
#[tokio::test]
async fn p2nr006_duration_max_deadlines_never_panic() {
    // 1. LanDiscoveryListener::recv_announcement with Duration::MAX (woken by valid beacon).
    let listener =
        LanDiscoveryListener::bind(SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)))
            .await
            .unwrap();
    let target = listener.local_addr().unwrap();
    let kp = NostrKeypair::from_secret_bytes([0x81; 32]).unwrap();
    let (_, ann) = make_valid_lobby(&kp, P2pMode::LanDiscovery, "MAX-DUR", unix_timestamp_secs());
    let bc = LanBroadcaster::bind_to_target(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        target,
    )
    .await
    .unwrap();
    bc.broadcast_once(&ann).await.unwrap();
    let (got, _) = listener.recv_announcement(Duration::MAX).await.unwrap();
    assert_eq!(got.room_code, "MAX-DUR");

    // 2. NostrRelayPool::fetch_events with Duration::MAX on closed port returns cleanly without panic.
    let closed_tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let closed_url = format!("ws://{}", closed_tcp.local_addr().unwrap());
    drop(closed_tcp);
    let pool = NostrRelayPool::new(vec![closed_url]);
    let report = pool
        .fetch_events(&NostrFilter::lobbies(None, None), Duration::MAX)
        .await;
    assert_eq!(report.failed_relays.len(), 1);

    // 3. STUN sync discovery with Duration::MAX against unparseable/missing server returns Err without panic.
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    let stun_res = discover_public_addr_on_socket(&sock, &["[::1]:3478"], Duration::MAX);
    assert!(matches!(stun_res, Err(NetError::Timeout(_))));

    // 4. QuicP2pEndpoint::accept_peer with Duration::MAX on closed endpoint returns Err without panic.
    let host_ep = QuicP2pEndpoint::bind(
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)),
        PeerIdentity::generate(kp.peer_id()).unwrap(),
    )
    .unwrap();
    host_ep.close();
    let acc = host_ep
        .accept_peer([1; 32], [2; 32], &[], PlayerId(1), Duration::MAX)
        .await;
    assert!(acc.is_err());
}

/// `P2NR-007` & `P2NR-025`: `LanLobbyDirectory` blocks cross-IP overwrite & single-source eviction
/// `DoS`; `decode_beacon` requires `LanDiscovery` mode & empty `nostr_relays`; IPv6 LAN binds work.
#[tokio::test]
async fn p2nr007_p2nr025_lan_directory_hardening_and_ipv6_bind() {
    let kp_legit = NostrKeypair::from_secret_bytes([0x91; 32]).unwrap();
    let kp_flood = NostrKeypair::from_secret_bytes([0x92; 32]).unwrap();
    let now = unix_timestamp_secs();

    // 1. decode_beacon rejects non-LanDiscovery mode and non-empty nostr_relays.
    let (_, non_lan) = make_valid_lobby(&kp_legit, P2pMode::NostrP2p, "NOT-LAN", now);
    assert!(matches!(
        decode_beacon(&encode_beacon(&non_lan).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));
    let (mut bad_relays_ticket, mut bad_relays_ann) =
        make_valid_lobby(&kp_legit, P2pMode::LanDiscovery, "REL-LAN", now);
    bad_relays_ticket
        .nostr_relays
        .push(String::from("wss://relay.damus.io"));
    bad_relays_ann.ticket_rw1 = bad_relays_ticket.encode_rw1().unwrap();
    assert!(matches!(
        decode_beacon(&encode_beacon(&bad_relays_ann).unwrap()),
        Err(NetError::InvalidFrame(_))
    ));

    // 2. Cross-IP spoofing overwrite of active room is rejected.
    let mut dir = LanLobbyDirectory::new(Duration::from_secs(60));
    let (_, legit_ann) = make_valid_lobby(&kp_legit, P2pMode::LanDiscovery, "LEGIT-1", now);
    let legit_ip = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 10), 37_778));
    let spoof_ip = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 99), 37_778));
    dir.record(legit_ann.clone(), legit_ip);

    let mut spoof_ann = legit_ann;
    spoof_ann.quic_addr = String::from("192.168.1.99:37777");
    dir.record(spoof_ann, spoof_ip);
    assert_eq!(dir.active_lobbies().len(), 1);
    assert_eq!(
        dir.active_lobbies()[0].announcement.quic_addr,
        "127.0.0.1:37777",
        "cross-IP beacon must not overwrite active room's quic_addr"
    );

    // 3. Single-source flood cannot evict legit_ip's entry and is capped at MAX_LAN_LOBBIES_PER_SOURCE_IP.
    for i in 0..300_usize {
        let (_, flood_ann) =
            make_valid_lobby(&kp_flood, P2pMode::LanDiscovery, &format!("FLOOD-{i}"), now);
        dir.record(flood_ann, spoof_ip);
    }
    assert!(
        dir.active_lobbies()
            .iter()
            .any(|e| e.announcement.room_code == "LEGIT-1"),
        "single-source flood must never evict another IP's legitimate lobby"
    );
    let spoof_count = dir
        .active_lobbies()
        .iter()
        .filter(|e| e.source_addr.ip() == spoof_ip.ip())
        .count();
    assert_eq!(spoof_count, MAX_LAN_LOBBIES_PER_SOURCE_IP);

    // 4. Mismatched IP family rejected in bind_to_target; IPv6 loopback bind succeeds cleanly.
    let v4 = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let v6 = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 37_778, 0, 0));
    assert!(matches!(
        LanBroadcaster::bind_to_target(v4, v6).await,
        Err(NetError::InvalidFrame(_))
    ));
    if let Ok(v6_listener) = LanDiscoveryListener::bind(SocketAddr::V6(SocketAddrV6::new(
        Ipv6Addr::LOCALHOST,
        0,
        0,
        0,
    )))
    .await
    {
        let v6_target = v6_listener.local_addr().unwrap();
        let v6_bc = LanBroadcaster::bind_to_target(
            SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 0, 0, 0)),
            v6_target,
        )
        .await
        .expect("IPv6 LanBroadcaster must bind without SO_BROADCAST failure");
        let (_, v6_ann) = make_valid_lobby(&kp_legit, P2pMode::LanDiscovery, "V6-LAN", now);
        v6_bc.broadcast_once(&v6_ann).await.unwrap();
        let (rx_ann, _) = v6_listener
            .recv_announcement(Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(rx_ann.room_code, "V6-LAN");
    }
}

/// `P2NR-008`: `MatchSave::capture`/`from_bytes` preserves a runtime override back to stock
/// default rules even when `config.mode_rules` had non-default values.
#[test]
fn p2nr008_match_save_preserves_runtime_override_back_to_default_rules() {
    let mut cfg = MatchConfig::default_skirmish(8008, "p2nr008_rules");
    cfg.mode_rules = Some(ModeRules {
        tech_level_cap: 2,
        reveal_on_fire: true,
        passive_requires_sight: true,
        ..ModeRules::default()
    });
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    // Runtime override back to stock defaults (`4`, `false`, `false`)!
    world.set_max_tech_level(4);
    world.set_reveal_on_fire(false);
    world.set_passive_requires_sight(false);

    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    for t in 0_u64..10 {
        world.step(&[]);
        rec.record_tick(Tick(t), &[], None);
    }

    let save = MatchSave::capture("override_to_default", &rec, &world);
    let bytes = save.to_bytes().expect("encode save");
    let decoded = MatchSave::from_bytes(&bytes).expect("decode save");
    let restored = decoded
        .restore_world(None, None)
        .expect("restore save must preserve runtime override back to defaults");
    assert_eq!(restored.max_tech_level(), 4);
    assert!(!restored.reveal_on_fire());
    assert!(!restored.passive_requires_sight());
    assert_eq!(restored.checksums(), world.checksums());
}

/// `P2NR-016`, `P2NR-017`, `P2NR-018`: Lockstep observer resync & desync checksum retention,
/// `InGameChat` team bounds + protocol v1, and observer `SimCommand::TeamPing` gating.
#[test]
fn p2nr016_017_018_lockstep_observer_chat_bounds_and_team_ping_authority() {
    // P2NR-016: Observer / removed seat is not forced back into `expected_players`.
    let mut obs_session =
        LockstepSession::new(PlayerId(2), [PlayerId(0), PlayerId(1), PlayerId(2)]);
    obs_session.reset_to_resync_with_epoch(Tick(10), [PlayerId(0), PlayerId(1)], 6, 1);
    assert_eq!(obs_session.player_count(), 2);
    assert_eq!(obs_session.produce_local_turns(Tick(10), None).len(), 0);

    // P2NR-016: `try_step_world_with_hooks` records local checksum into `peer_checksums` even on desync.
    let cfg = MatchConfig::default_skirmish(1616, "desync_retain");
    let mut world = SimWorld::new(cfg).unwrap();
    let mut ls = LockstepSession::new(PlayerId(0), [PlayerId(0), PlayerId(1)]);
    ls.bootstrap_initial_turns();
    for t in 0_u64..60 {
        let cur = Tick(t);
        let turns = ls.produce_local_turns(cur, None);
        for turn in turns {
            let mut remote = turn;
            remote.player = PlayerId(1);
            if t == 59 {
                remote.checksum = Some(SimChecksums::compute(
                    Tick(60),
                    [0xFF; 32],
                    [0; 32],
                    [0; 32],
                    [0; 32],
                    [0; 32],
                ));
            }
            let _ = ls.receive_remote_turn(remote);
        }
        let step_res = ls.try_step_world(&mut world);
        if t == 59 {
            assert!(
                step_res.is_err(),
                "diverged checksum at tick 60 must report DesyncReport"
            );
            assert!(ls.detected_desync().is_some());
            assert!(ls.retained_checksum_ticks() >= 1);
        } else {
            assert!(step_res.unwrap().is_some());
        }
    }

    // P2NR-017: NET_PROTOCOL_VERSION == 1 and InGameChat validates team bounds.
    assert_eq!(NET_PROTOCOL_VERSION, 1);
    assert!(matches!(
        NetMessage::InGameChat {
            sender_name: String::from("Cmdr"),
            team: TeamId(u8::try_from(MAX_MULTIPLAYER_PLAYERS).unwrap()),
            team_only: true,
            text: String::from("hi"),
        }
        .validate_control_bounds(),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(
        NetMessage::InGameChat {
            sender_name: String::from("Obs"),
            team: TeamId(255),
            team_only: true,
            text: String::from("spectator-only note"),
        }
        .validate_control_bounds()
        .is_ok()
    );

    // P2NR-018: Observer `SimCommand::TeamPing` is rejected consistently with `PlayerCommand::TeamPing`.
    let mut obs_cfg = MatchConfig::default_skirmish(1818, "obs_ping");
    obs_cfg.players.push(PlayerSlot {
        id: PlayerId(2),
        name: String::from("Obs"),
        team: TeamId(0),
        control: PlayerControl::Observer,
        color_index: 2,
    });
    let obs_world = SimWorld::new(obs_cfg).unwrap();
    let mut auth = CommandAuthority::default();
    let mut direct_ping = SimCommand::TeamPing {
        player: PlayerId(2),
        team: TeamId(0),
        point: Vec2Fx::from_ints(10, 10),
        kind: PingKind::Alert,
    };
    let mut player_ping = SimCommand::Player {
        player: PlayerId(2),
        command: PlayerCommand::TeamPing {
            point: Vec2Fx::from_ints(10, 10),
            kind: PingKind::Alert,
        },
    };
    assert!(!auth.admit(&obs_world, &mut direct_ping));
    assert!(!auth.admit(&obs_world, &mut player_ping));
}

/// `P2NR-019`, `P2NR-020`, `P2NR-021`, `P2NR-034`, `P2NR-035`: Nostr tag bounds/dedup,
/// junk-then-stall relay rejection, NIP-33 kind 30721 dedup, IPv6 allowlist, STUN trailing bytes,
/// and `send_udp_hole_punch_burst` error propagation.
#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Nostr tag/relay/IPv6 hardening, STUN framing, and hole-punch error propagation"
)]
async fn p2nr019_020_021_034_035_nostr_stun_and_punch_hardening() {
    let kp = NostrKeypair::from_secret_bytes([0xA1; 32]).unwrap();
    let peer_b = NostrKeypair::from_secret_bytes([0xA2; 32])
        .unwrap()
        .peer_id();
    let now = unix_timestamp_secs();

    // P2NR-019: >64 tags rejected in NostrEvent::verify.
    let many_tags: Vec<Vec<String>> = (0..65)
        .map(|_| vec![String::from("t"), String::from("x")])
        .collect();
    let big_ev = NostrEvent::sign_new(&kp, now, 30_720, many_tags, String::from("{}")).unwrap();
    assert!(matches!(big_ev.verify(), Err(NetError::InvalidFrame(_))));

    // P2NR-019: 1-element tag or duplicate d-tag rejected in parse_nat_signal.
    let env = NatSignalEnvelope {
        room_code: String::from("TAG-DUP"),
        from_peer: kp.peer_id(),
        to_peer: peer_b,
        kind: NatSignalKind::PunchOffer,
        endpoints: vec![String::from("203.0.113.10:40000")],
        cert_fingerprint: [0x22; 32],
        nonce: 2,
        timestamp_unix_s: now,
    };
    let d_val = nat_signal_d_tag(&env.room_code, peer_b);
    let dup_d = NostrEvent::sign_new(
        &kp,
        now,
        NOSTR_KIND_NAT_SIGNAL_ENVELOPE,
        vec![
            vec![String::from("d"), d_val.clone()],
            vec![String::from("d"), String::from("VICTIM")],
            vec![String::from("p"), peer_b.to_hex()],
        ],
        serde_json::to_string(&env).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        parse_nat_signal(&dup_d),
        Err(NetError::InvalidFrame(_))
    ));

    // P2NR-020: Junk-then-stall relay is NOT marked reachable; NIP-33 dedup keeps newest kind 30721.
    let mut forged = sign_nat_signal(&kp, &env).unwrap();
    forged.sig = "0".repeat(128);
    let junk_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let junk_url = format!("ws://{}", junk_listener.local_addr().unwrap());
    let junk_srv = tokio::spawn(async move {
        let (stream, _) = junk_listener.accept().await.unwrap();
        let mut ws = accept_async(stream).await.unwrap();
        if let Some(Ok(Message::Text(txt))) = ws.next().await {
            let parsed: serde_json::Value = serde_json::from_str(&txt).unwrap();
            let sub_id = parsed[1].as_str().unwrap().to_owned();
            // Send 1 forged event with invalid signature, then close without EOSE.
            let frame = serde_json::json!(["EVENT", sub_id, forged]).to_string();
            let _ = ws.send(Message::Text(frame.into())).await;
            let _ = ws.close(None).await;
        }
    });
    let junk_pool = NostrRelayPool::new(vec![junk_url]);
    let junk_report = junk_pool
        .fetch_events(
            &NostrFilter::nat_signals_for(peer_b, "TAG-DUP", None),
            Duration::from_secs(2),
        )
        .await;
    assert_eq!(junk_report.reachable_relays.len(), 0);
    assert_eq!(junk_report.failed_relays.len(), 1);
    junk_srv.await.unwrap();

    // P2NR-020: Kind 30721 NIP-33 dedup across two relays keeps only newest NAT signal.
    let old_env = NatSignalEnvelope {
        endpoints: vec![String::from("203.0.113.10:40001")],
        timestamp_unix_s: now.saturating_sub(20),
        ..env.clone()
    };
    let new_env = NatSignalEnvelope {
        endpoints: vec![String::from("203.0.113.10:40002")],
        timestamp_unix_s: now,
        ..env
    };
    let ev_old = sign_nat_signal(&kp, &old_env).unwrap();
    let ev_new = sign_nat_signal(&kp, &new_env).unwrap();
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let u1 = format!("ws://{}", l1.local_addr().unwrap());
    let u2 = format!("ws://{}", l2.local_addr().unwrap());
    let serve = |listener: TcpListener, ev: NostrEvent| {
        tokio::spawn(async move {
            let (s, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(s).await.unwrap();
            if let Some(Ok(Message::Text(txt))) = ws.next().await {
                let parsed: serde_json::Value = serde_json::from_str(&txt).unwrap();
                let sub_id = parsed[1].as_str().unwrap().to_owned();
                let f1 = serde_json::json!(["EVENT", sub_id, ev]).to_string();
                let f2 = serde_json::json!(["EOSE", sub_id]).to_string();
                let _ = ws.send(Message::Text(f1.into())).await;
                let _ = ws.send(Message::Text(f2.into())).await;
            }
        })
    };
    let s1 = serve(l1, ev_old);
    let s2 = serve(l2, ev_new.clone());
    let pool = NostrRelayPool::new(vec![u1, u2]);
    let sigs = pool
        .poll_nat_signals(peer_b, "TAG-DUP", None, Duration::from_secs(2))
        .await;
    s1.await.unwrap();
    s2.await.unwrap();
    assert_eq!(sigs.len(), 1);
    assert_eq!(sigs[0].endpoints, vec![String::from("203.0.113.10:40002")]);

    // P2NR-021: IPv6 2000::/3 allowlist blocks non-global/special ranges and allows global unicast.
    for forbidden in [
        "::1.1.1.1",
        "2001:2::1",
        "2001:10::1",
        "2001:20::1",
        "3fff::1",
        "5f00::1",
    ] {
        let ip: IpAddr = forbidden.parse().unwrap();
        assert!(
            is_forbidden_relay_ip(ip),
            "IPv6 address {forbidden} must be forbidden"
        );
    }
    assert!(!is_forbidden_relay_ip(
        "2606:4700:4700::1111".parse().unwrap()
    ));

    // P2NR-035: Case-insensitive relay dedup & strict parse_relay_message validation.
    let deduped = sanitize_ticket_relays(&["WSS://Relay.Damus.IO", "wss://relay.damus.io"]);
    assert_eq!(deduped.len(), 1);
    assert!(parse_relay_message("[\"OK\"]").is_err());
    assert!(parse_relay_message("[\"EOSE\"]").is_err());
    assert!(parse_relay_message("[\"NOTICE\"]").is_err());
    assert!(parse_relay_message("[\"CLOSED\"]").is_err());
    assert!(parse_relay_message(&" ".repeat(65 * 1024)).is_err());

    // P2NR-035: STUN rejects trailing bytes and broadcast/multicast reflexive IPs.
    let tx = [0x42; 12];
    let mut stun_pkt = encode_xor_mapped_response(
        tx,
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(203, 0, 113, 1), 12_345)),
    );
    stun_pkt.extend_from_slice(&[0xDE, 0xAD]);
    assert!(matches!(
        parse_binding_response(&stun_pkt, tx),
        Err(NetError::InvalidFrame(_))
    ));
    let mcast_pkt = encode_xor_mapped_response(
        tx,
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(224, 0, 0, 1), 12_345)),
    );
    assert!(matches!(
        parse_binding_response(&mcast_pkt, tx),
        Err(NetError::InvalidFrame(_))
    ));

    // P2NR-034: send_udp_hole_punch_burst returns Err(NetError::Io) when all sends fail
    // (IPv4 socket sending to pure IPv6 target fails with EAFNOSUPPORT / EINVAL).
    let v4_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    let v6_target = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 40_000, 0, 0));
    let punch_res = send_udp_hole_punch_burst(
        &v4_sock,
        &[v6_target],
        "PUNCH-ERR",
        kp.peer_id(),
        1,
        Duration::ZERO,
    )
    .await;
    assert!(matches!(punch_res, Err(NetError::Io(_))));
    let _ = hex32(&[0; 32]);
}
