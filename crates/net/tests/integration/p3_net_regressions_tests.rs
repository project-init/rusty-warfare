//! Pass 3 Wave 3.2A regression tests for `rw-net` (`P3NR-001`..`P3NR-007`, `P3NR-009`, `P3NR-010`).

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket as StdUdpSocket};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rw_net::NetError;
use rw_net::lan::{LobbyAnnouncement, decode_beacon, encode_beacon};
use rw_net::lockstep::LockstepSession;
use rw_net::nostr::{NostrKeypair, parse_lobby_announcement, sign_lobby_announcement};
use rw_net::replay::{
    MAX_PENDING_COMMAND_TICKS, MAX_REPLAY_CHECKPOINTS, MAX_REPLAY_FRAMES, MatchSave, REPLAY_MAGIC,
    ReplayCommand, ReplayFile, ReplayPlayer, ReplayRecorder, SAVE_MAGIC, SavedWorldRules,
};
use rw_net::transport::{
    PeerIdentity, QuicP2pEndpoint, RoomPassword, build_pinned_client_config, peer_server_name,
};
use rw_sim::SimWorld;
use rw_types::{
    BiomeKind, MatchConfig, P2pMode, P2pTransportConfig, PlayerCommand, PlayerId,
    ROOM_TICKET_VERSION, RoomTicket, SimChecksums, TeamId, Tick,
};

fn encode_postcard_varint(mut v: usize, out: &mut Vec<u8>) {
    loop {
        let byte = u8::try_from(v & 0x7F).unwrap();
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// `P3NR-001`: `spawn_quic_accept_pump` clears cancelled/timed-out waiters immediately so
/// repeated idle timeouts never saturate the waiter channel, and dropping `QuicP2pEndpoint`
/// without `.close()` exits the pump and releases the bound OS UDP port cleanly.
#[tokio::test]
async fn p3nr001_accept_pump_exits_and_releases_udp_port_on_drop_after_timeout() {
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let map_hash = [0x11; 32];
    let mod_hash = [0x22; 32];

    // 1. Dropping an endpoint without `.close()` after two consecutive idle timeouts must exit
    //    the accept pump and free the exact bound UDP port so a fresh StdUdpSocket can bind it.
    let leak_host_keys = NostrKeypair::from_secret_bytes([0x31; 32]).unwrap();
    let leak_ep = QuicP2pEndpoint::bind(
        loopback,
        PeerIdentity::generate_authenticated(leak_host_keys).unwrap(),
    )
    .unwrap();
    let bound_port = leak_ep.local_addr().port();

    for _ in 0..2 {
        let res = leak_ep
            .accept_peer(
                map_hash,
                mod_hash,
                &[],
                PlayerId(1),
                Duration::from_millis(25),
            )
            .await;
        assert!(matches!(res, Err(NetError::Timeout(_))));
    }
    drop(leak_ep);

    // Wait briefly for the pump task + quinn EndpointDriver to run their drop poll.
    let mut rebound = None;
    for _ in 0..40 {
        if let Ok(sock) = StdUdpSocket::bind(("127.0.0.1", bound_port)) {
            rebound = Some(sock);
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert!(
        rebound.is_some(),
        "UDP port {bound_port} leaked after dropping QuicP2pEndpoint following timed-out accepts"
    );
    drop(rebound);

    // 2. Repeated idle timeouts (> cap-1 channel depth) must NOT block a subsequent live join.
    let host_keys = NostrKeypair::from_secret_bytes([0x32; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x33; 32]).unwrap();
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
        "P3NR-001",
        map_hash,
        mod_hash,
    );

    for _ in 0..4 {
        let res = host_ep
            .accept_room_peer(
                map_hash,
                mod_hash,
                &[],
                |_, _| Ok(PlayerId(1)),
                Duration::from_millis(20),
            )
            .await;
        assert!(matches!(res, Err(NetError::Timeout(_))));
    }

    let (host_conn, guest_conn) = tokio::try_join!(
        host_ep.accept_room_peer(
            map_hash,
            mod_hash,
            &[],
            |_, _| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        guest_ep.connect_room(
            &ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "PostTimeoutGuest",
            RoomPassword::default(),
            Duration::from_secs(3),
        ),
    )
    .expect("peer must connect cleanly after repeated idle accept timeouts");
    assert_eq!(host_conn.assigned_player(), PlayerId(1));
    assert_eq!(guest_conn.assigned_player(), PlayerId(1));
    host_conn.close("done");
    guest_conn.close("done");
    host_ep.close();
    guest_ep.close();
}

/// `P3NR-002`: Streaming deserialization enforces strict bounds on prefix tags, replay frames,
/// and checkpoints before allocation, and short-circuits trailing-byte empty-checkpoint `.rwr`s.
#[test]
fn p3nr002_bounded_streaming_deserialization_blocks_amplification_and_caps_frames_checkpoints() {
    let wrap_envelope = |magic: [u8; 4], body: &[u8]| -> Vec<u8> {
        let mut out = magic.to_vec();
        out.extend_from_slice(body);
        let digest = blake3::hash(&out);
        out.extend_from_slice(digest.as_bytes());
        out
    };

    let cfg = MatchConfig::default_skirmish(3002, "p3nr002_bounds");
    let world = SimWorld::new(cfg.clone()).unwrap();
    let rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let base_save = MatchSave::capture("p3nr002", &rec, &world);

    // 1. Crafted ~1 MiB v1 `.rws` with `pending_respect_fog` declaring 500,000 empty entries
    //    (exceeds MAX_PENDING_COMMAND_TICKS = 4,096) with a valid BLAKE3 footer must be rejected
    //    immediately during bounded streaming deserialization as InvalidFrame.
    let mut save_body = postcard::to_stdvec(&(
        base_save.version,
        &base_save.save_name,
        base_save.saved_at_unix_s,
        &base_save.replay,
        base_save.expected_checksum,
        &base_save.view,
        base_save.random_starts,
        base_save.sandbox_instant_build,
        &base_save.world_pending_commands,
        &base_save.ai_difficulties,
        base_save.shared_control,
        base_save.is_sandbox,
        base_save.starting_units,
        base_save.revealed_map,
        &base_save.pending_commands,
    ))
    .unwrap();
    let mut tiny_fog_body = save_body.clone();
    encode_postcard_varint(500_000, &mut tiny_fog_body);
    let tiny_fog_bomb = wrap_envelope(SAVE_MAGIC, &tiny_fog_body);
    assert!(matches!(
        MatchSave::from_bytes(&tiny_fog_bomb),
        Err(NetError::InvalidFrame(_) | NetError::Codec(_))
    ));

    encode_postcard_varint(500_000, &mut save_body);
    save_body.resize(save_body.len() + 500_000 * 2, 0x00);
    save_body.extend_from_slice(&[0x00, 0x00]); // next_sequence = 0, empty ai_commander_states
    let fog_bomb = wrap_envelope(SAVE_MAGIC, &save_body);
    assert!(
        matches!(
            MatchSave::from_bytes(&fog_bomb),
            Err(NetError::InvalidFrame(_))
        ),
        "oversized pending_respect_fog must fail bounded streaming deserialization with InvalidFrame"
    );

    // 2. Crafted ~1 MiB `RWR1` v1 replay declaring 500,000 empty tick-0 frames (`[0x00, 0x00]` each)
    //    exceeds MAX_REPLAY_FRAMES and must be rejected immediately during streaming decode.
    let mut empty_replay = rec.finish(world.checksums());
    empty_replay.header.total_ticks = 1;
    empty_replay.checkpoints.clear();
    empty_replay.frames.clear();
    let header_bytes = postcard::to_stdvec(&empty_replay.header).unwrap();

    let mut frame_body = header_bytes.clone();
    frame_body.push(0x00); // 0 tree_edits
    encode_postcard_varint(500_000, &mut frame_body);
    frame_body.resize(frame_body.len() + 500_000 * 2, 0x00);
    frame_body.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00]);
    let frame_bomb = wrap_envelope(REPLAY_MAGIC, &frame_body);
    assert!(
        matches!(
            ReplayFile::from_bytes(&frame_bomb),
            Err(NetError::InvalidFrame(_))
        ),
        "500,000 empty tick-0 frames must be rejected during streaming deserialization"
    );

    // 3. Payload advertising MAX_REPLAY_CHECKPOINTS + 1 checkpoints fails fast without OOM.
    let mut cp_body = header_bytes;
    cp_body.extend_from_slice(&[0x00, 0x00]); // 0 tree_edits, 0 frames
    encode_postcard_varint(MAX_REPLAY_CHECKPOINTS + 1, &mut cp_body);
    let cp_bomb = wrap_envelope(REPLAY_MAGIC, &cp_body);
    assert!(matches!(
        ReplayFile::from_bytes(&cp_bomb),
        Err(NetError::InvalidFrame(_) | NetError::Codec(_))
    ));

    // 4. Empty-checkpoint v1 `.rwr` with 1 trailing garbage byte inside a valid BLAKE3 footer
    //    hits trailing-byte rejection cleanly.
    let mut empty_body = postcard::to_stdvec(&empty_replay).unwrap();
    empty_body.push(0xFF);
    let empty_cp_bytes = wrap_envelope(REPLAY_MAGIC, &empty_body);
    let err = ReplayFile::from_bytes(&empty_cp_bytes)
        .expect_err("empty-checkpoint v1 replay with trailing garbage must be rejected");
    assert!(
        matches!(err, NetError::InvalidFrame(ref msg) if msg.contains("trailing")),
        "expected trailing-bytes InvalidFrame, got: {err:?}"
    );

    // 5. Verify constant sanity: MAX_REPLAY_FRAMES and MAX_PENDING_COMMAND_TICKS stay well-bounded.
    const {
        assert!(MAX_REPLAY_FRAMES < 500_000);
        assert!(MAX_PENDING_COMMAND_TICKS < 500_000);
    }
}

/// `P3NR-003`: Unauthenticated silent/slowloris QUIC peers cannot head-of-line block a legitimate
/// peer waiting to join the lobby.
#[tokio::test]
async fn p3nr003_silent_unauthenticated_peer_cannot_stall_legitimate_join() {
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_keys = NostrKeypair::from_secret_bytes([0x41; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x42; 32]).unwrap();
    let map_hash = [0xA1; 32];
    let mod_hash = [0xB2; 32];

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
        "P3NR-003",
        map_hash,
        mod_hash,
    );

    let host_addr = host_ep.local_addr();
    let client_cfg = build_pinned_client_config(ticket.cert_fingerprint).unwrap();
    let sni = peer_server_name(ticket.host_peer);
    let raw_client = quinn::Endpoint::client(loopback).unwrap();

    // Run host accept concurrently while 3 stalling unauthenticated peers connect FIRST:
    //  - Peer A completes TLS and never opens a stream.
    //  - Peer B completes TLS, opens a control bi-stream, and writes 0 bytes.
    //  - Peer C completes TLS, opens a control bi-stream, writes a 4-byte length prefix, and stalls.
    // Then immediately dial with a legitimate guest and assert it connects well under 3s.
    let (host_conn, (guest_conn, elapsed, stall_conns)) = tokio::try_join!(
        host_ep.accept_room_peer(
            map_hash,
            mod_hash,
            &[],
            |_, _| Ok(PlayerId(1)),
            Duration::from_secs(20),
        ),
        async {
            let stall_a = raw_client
                .connect_with(client_cfg.clone(), host_addr, &sni)
                .unwrap()
                .await
                .unwrap();
            let stall_b = raw_client
                .connect_with(client_cfg.clone(), host_addr, &sni)
                .unwrap()
                .await
                .unwrap();
            let (_b_send, _b_recv) = stall_b.open_bi().await.unwrap();
            let stall_c = raw_client
                .connect_with(client_cfg, host_addr, &sni)
                .unwrap()
                .await
                .unwrap();
            let (mut c_send, _c_recv) = stall_c.open_bi().await.unwrap();
            c_send.write_all(&128_u32.to_be_bytes()).await.unwrap();

            // Give the accept pump a brief moment to ingest all 3 stalling connections first.
            tokio::time::sleep(Duration::from_millis(40)).await;

            let started = Instant::now();
            let guest_conn = guest_ep
                .connect_room(
                    &ticket,
                    map_hash,
                    mod_hash,
                    Vec::new(),
                    "LegitGuest",
                    RoomPassword::default(),
                    Duration::from_secs(6),
                )
                .await?;
            let elapsed = started.elapsed();
            Ok::<_, NetError>((guest_conn, elapsed, (stall_a, stall_b, stall_c, c_send)))
        },
    )
    .expect("legitimate guest must connect despite stalling unauthenticated peers ahead of it");
    assert!(
        elapsed < Duration::from_secs(3),
        "legitimate join must not be stalled behind silent peers (took {elapsed:?})"
    );
    assert_eq!(host_conn.remote_player_name(), "LegitGuest");
    assert_eq!(guest_conn.assigned_player(), PlayerId(1));

    let (stall_a, stall_b, stall_c, c_send) = stall_conns;
    drop(c_send);
    stall_a.close(0_u32.into(), b"done");
    stall_b.close(0_u32.into(), b"done");
    stall_c.close(0_u32.into(), b"done");
    raw_client.close(0_u32.into(), b"done");
    host_conn.close("done");
    guest_conn.close("done");
    guest_ep.close();
    host_ep.close();
}

/// `P3NR-004`: `validate_pending_respect_fog` rejects empty `fog_policy` when `pending_commands`
/// is non-empty, closing the silent downgrade bypass on both `to_bytes()` and raw `.rws` decode.
#[test]
fn p3nr004_validate_pending_respect_fog_rejects_empty_policy_for_nonempty_pending_commands() {
    let cfg = MatchConfig::default_skirmish(3004, "p3nr004_fog");
    let world = SimWorld::new(cfg.clone()).unwrap();
    let rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let non_empty_cmds = vec![(
        Tick(5),
        vec![ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 500,
        }],
    )];

    // 1. `to_bytes()` must reject empty fog_policy paired with non-empty pending_commands.
    let bad_save = MatchSave::capture("empty_pfg", &rec, &world)
        .with_pending_commands(non_empty_cmds.clone())
        .with_pending_respect_fog(Vec::new());
    assert!(
        matches!(bad_save.to_bytes(), Err(NetError::InvalidFrame(_))),
        "empty pending_respect_fog with non-empty pending_commands must fail to_bytes"
    );

    // 2. Raw v1 `.rws` carrying empty `pending_respect_fog` alongside non-empty `pending_commands`
    //    (with a valid BLAKE3 footer) must be rejected by `MatchSave::from_bytes`.
    let mut forged = SAVE_MAGIC.to_vec();
    forged.extend(postcard::to_stdvec(&bad_save).unwrap());
    let digest = blake3::hash(&forged);
    forged.extend_from_slice(digest.as_bytes());
    assert!(
        matches!(
            MatchSave::from_bytes(&forged),
            Err(NetError::InvalidFrame(_))
        ),
        "raw .rws with empty pending_respect_fog and non-empty pending_commands must be rejected"
    );

    // 3. Empty fog_policy paired with empty pending_commands remains valid.
    let both_empty = MatchSave::capture("both_empty", &rec, &world)
        .with_pending_commands(Vec::new())
        .with_pending_respect_fog(Vec::new());
    let empty_bytes = both_empty
        .to_bytes()
        .expect("empty policy + empty pending commands must succeed");
    let decoded_empty = MatchSave::from_bytes(&empty_bytes).expect("decode empty policy save");
    assert_eq!(decoded_empty.pending_commands.len(), 0);
    assert_eq!(decoded_empty.pending_respect_fog.len(), 0);
}

/// `P3NR-005`: `ReplayPlayer` preserves typed `ReplayHeader` world rules across `restart()` and
/// backward `seek()` with zero imperative post-construction patching.
#[test]
fn p3nr005_replay_player_preserves_saved_world_rules_across_restart_and_backward_seek() {
    let cfg = MatchConfig::default_skirmish(3005, "p3nr005_rules");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    world.set_max_tech_level(1);
    world.set_reveal_on_fire(true);
    world.set_passive_requires_sight(true);

    let mut rec = ReplayRecorder::new(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
        Vec::new(),
        20,
    );
    rec.record_checkpoint(world.checksums());
    for t in 0_u64..60 {
        let _ = world.step(&[]);
        let cp = ((t + 1) % 20 == 0).then(|| world.checksums());
        rec.record_tick(Tick(t), &[], cp);
    }

    let save = MatchSave::capture("rules_save", &rec, &world);
    let mode_rules = save
        .replay
        .header
        .config
        .mode_rules
        .expect("synced mode_rules");
    assert_eq!(mode_rules.tech_level_cap, 1);
    assert!(mode_rules.reveal_on_fire);
    assert!(mode_rules.passive_requires_sight);
    assert_eq!(save.replay.header.world_rules, None);

    let save_bytes = save.to_bytes().unwrap();
    let decoded = MatchSave::from_bytes(&save_bytes).unwrap();
    let mut player = ReplayPlayer::new(decoded.replay).unwrap();

    // Seek forward to tick 60 -> rules active immediately from header, zero desync.
    player.seek(Tick(60)).expect("forward seek to tick 60");
    assert_eq!(player.world().max_tech_level(), 1);
    assert!(player.world().reveal_on_fire());
    assert!(player.world().passive_requires_sight());
    assert_eq!(player.world().checksums(), world.checksums());

    // Seek backward to tick 30 -> internally restarts world, preserves rules automatically.
    player.seek(Tick(30)).expect("backward seek to tick 30");
    assert_eq!(player.world().max_tech_level(), 1);
    assert!(player.world().reveal_on_fire());
    assert!(player.world().passive_requires_sight());

    // Explicit `restart()` + seek forward to tick 60 -> still preserves rules & exact checksums.
    player.restart().expect("explicit restart");
    assert_eq!(player.world().max_tech_level(), 1);
    assert!(player.world().reveal_on_fire());
    assert!(player.world().passive_requires_sight());
    player
        .seek(Tick(60))
        .expect("re-seek to tick 60 after restart");
    assert_eq!(player.world().checksums(), world.checksums());

    // Explicit `ReplayHeader.world_rules` override (when `config.mode_rules` is `None`) likewise
    // survives `restart()` and backward `seek()`.
    let mut override_replay = save.replay;
    override_replay.header.config.mode_rules = None;
    override_replay.header.world_rules = Some(SavedWorldRules {
        max_tech_level: 1,
        reveal_on_fire: true,
        passive_requires_sight: true,
    });
    let mut override_player =
        ReplayPlayer::new(ReplayFile::from_bytes(&override_replay.to_bytes().unwrap()).unwrap())
            .unwrap();
    override_player.seek(Tick(60)).unwrap();
    assert_eq!(override_player.world().checksums(), world.checksums());
    override_player.seek(Tick(20)).unwrap();
    assert_eq!(override_player.world().max_tech_level(), 1);
    assert!(override_player.world().reveal_on_fire());
    assert!(override_player.world().passive_requires_sight());
}

/// `P3NR-006`: `collect_ticket_candidates` validates every `RoomTicket::direct_addrs` entry via
/// `validate_peer_endpoint_addr`, blocking port `0`, unspecified, broadcast, multicast, and
/// link-local targets while preserving valid loopback/LAN/WAN candidates.
#[tokio::test]
async fn p3nr006_collect_ticket_candidates_rejects_forbidden_and_link_local_endpoints() {
    let loopback = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0));
    let host_keys = NostrKeypair::from_secret_bytes([0x61; 32]).unwrap();
    let guest_keys = NostrKeypair::from_secret_bytes([0x62; 32]).unwrap();
    let map_hash = [0x61; 32];
    let mod_hash = [0x62; 32];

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

    let forbidden_addrs = vec![
        String::from("0.0.0.0:0"),
        String::from("0.0.0.0:7777"),
        String::from("127.0.0.1:0"),
        String::from("255.255.255.255:7777"),
        String::from("224.0.0.1:7777"),
        String::from("[::]:7777"),
        String::from("[ff02::1]:7777"),
        String::from("169.254.169.254:443"),
        String::from("[fe80::1]:7777"),
    ];

    for mode in [
        P2pMode::DirectTicket,
        P2pMode::NostrP2p,
        P2pMode::LanDiscovery,
    ] {
        let bad_ticket = RoomTicket {
            version: ROOM_TICKET_VERSION,
            room_code: String::from("BAD-ADDRS"),
            host_peer: host_ep.identity().peer_id(),
            mode,
            direct_addrs: forbidden_addrs.clone(),
            nostr_relays: Vec::new(),
            cert_fingerprint: host_ep.identity().cert_fingerprint(),
            map_hash,
            mod_registry_hash: mod_hash,
        };
        let started = Instant::now();
        let res = guest_ep
            .connect_room(
                &bad_ticket,
                map_hash,
                mod_hash,
                Vec::new(),
                "BlockedGuest",
                RoomPassword::default(),
                Duration::from_secs(5),
            )
            .await;
        assert!(
            matches!(res, Err(NetError::InvalidFrame(_))),
            "ticket with only forbidden endpoints must fail immediately as InvalidFrame for {mode:?}, got {res:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "forbidden ticket must be rejected pre-dial without waiting for timeout"
        );
    }

    // Valid loopback address mixed alongside forbidden entries must filter out forbidden entries
    // and still dial the valid loopback host cleanly.
    let mut mixed_addrs = forbidden_addrs;
    mixed_addrs.push(host_ep.local_addr().to_string());
    let mixed_ticket = RoomTicket {
        version: ROOM_TICKET_VERSION,
        room_code: String::from("MIXED-OK"),
        host_peer: host_ep.identity().peer_id(),
        mode: P2pMode::DirectTicket,
        direct_addrs: mixed_addrs,
        nostr_relays: Vec::new(),
        cert_fingerprint: host_ep.identity().cert_fingerprint(),
        map_hash,
        mod_registry_hash: mod_hash,
    };

    let (host_conn, guest_conn) = tokio::try_join!(
        host_ep.accept_room_peer(
            map_hash,
            mod_hash,
            &[],
            |_, _| Ok(PlayerId(1)),
            Duration::from_secs(3),
        ),
        guest_ep.connect_room(
            &mixed_ticket,
            map_hash,
            mod_hash,
            Vec::new(),
            "MixedGuest",
            RoomPassword::default(),
            Duration::from_secs(3),
        ),
    )
    .expect("valid loopback candidate must still connect when forbidden candidates are filtered");
    host_conn.close("done");
    guest_conn.close("done");
    guest_ep.close();
    host_ep.close();
}

/// `P3NR-007`: Nostr kind `30720` lobby announcements reject link-local / cloud metadata IPs
/// (`169.254.x.x`, `fe80::`) in both `quic_addr` and embedded `ticket_rw1.direct_addrs`,
/// matching `parse_nat_signal`, while same-subnet LAN beacons remain unaffected.
#[test]
fn p3nr007_nostr_lobby_announcement_rejects_link_local_endpoints_while_lan_allows_them() {
    let host_kp = NostrKeypair::from_secret_bytes([0x71; 32]).unwrap();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let make_announcement =
        |mode: P2pMode, quic_addr: &str, direct_addrs: Vec<String>| -> LobbyAnnouncement {
            let ticket = RoomTicket {
                version: ROOM_TICKET_VERSION,
                room_code: String::from("P3NR-007"),
                host_peer: host_kp.peer_id(),
                mode,
                direct_addrs,
                nostr_relays: Vec::new(),
                cert_fingerprint: [0x77; 32],
                map_hash: [0x11; 32],
                mod_registry_hash: [0x22; 32],
            };
            LobbyAnnouncement {
                room_code: String::from("P3NR-007"),
                room_name: String::from("LinkLocalTest"),
                host_name: String::from("Host"),
                host_peer: host_kp.peer_id(),
                map_id: String::from("dual_ridge"),
                biome: BiomeKind::NeonRidge,
                fog_mode: rw_types::FogMode::Los,
                player_count: 1,
                max_players: 4,
                map_hash: [0x11; 32],
                mod_bundle_hash: [0x22; 32],
                quic_addr: quic_addr.to_owned(),
                ticket_rw1: ticket.encode_rw1().unwrap(),
                timestamp_unix_s: now,
            }
        };

    // 1. Nostr lobby announcement with link-local IPv4 or IPv6 in `quic_addr` or `direct_addrs`
    //    must be rejected.
    for (quic_addr, direct_addrs) in [
        (
            "169.254.169.254:443",
            vec![String::from("169.254.169.254:443")],
        ),
        (
            "203.0.113.10:37777",
            vec![
                String::from("203.0.113.10:37777"),
                String::from("169.254.169.254:443"),
            ],
        ),
        ("[fe80::1]:37777", vec![String::from("[fe80::1]:37777")]),
        ("203.0.113.10:37777", vec![String::from("[fe80::1]:37777")]),
    ] {
        let ann = make_announcement(P2pMode::NostrP2p, quic_addr, direct_addrs);
        let event = sign_lobby_announcement(&host_kp, &ann, now).unwrap();
        let res = parse_lobby_announcement(&event);
        assert!(
            matches!(res, Err(NetError::InvalidFrame(_))),
            "Nostr lobby announcement with link-local endpoint ({quic_addr}) must be rejected, got {res:?}"
        );
    }

    // 2. Valid public Nostr lobby announcement succeeds.
    let good_nostr = make_announcement(
        P2pMode::NostrP2p,
        "203.0.113.10:37777",
        vec![String::from("203.0.113.10:37777")],
    );
    let good_event = sign_lobby_announcement(&host_kp, &good_nostr, now).unwrap();
    assert_eq!(parse_lobby_announcement(&good_event).unwrap(), good_nostr);

    // 3. Same-subnet LAN beacon with link-local IP remains accepted by `lan::decode_beacon`.
    let lan_ann = make_announcement(
        P2pMode::LanDiscovery,
        "169.254.10.20:37777",
        vec![String::from("169.254.10.20:37777")],
    );
    let datagram = encode_beacon(&lan_ann).unwrap();
    assert_eq!(decode_beacon(&datagram).unwrap(), lan_ann);
}

/// `P3NR-009`: `validate_replay_structure` rejects `header.checkpoint_interval == 0` on both
/// `to_bytes()` and raw `from_bytes()`.
#[test]
fn p3nr009_validate_replay_structure_rejects_zero_checkpoint_interval() {
    let cfg = MatchConfig::default_skirmish(3009, "p3nr009_interval");
    let world = SimWorld::new(cfg.clone()).unwrap();
    let rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let mut replay = rec.finish(world.checksums());
    replay.header.checkpoint_interval = 0;

    assert!(
        matches!(replay.to_bytes(), Err(NetError::InvalidFrame(_))),
        "to_bytes must reject checkpoint_interval == 0"
    );

    let mut raw = REPLAY_MAGIC.to_vec();
    raw.extend(postcard::to_stdvec(&replay).unwrap());
    let digest = blake3::hash(&raw);
    raw.extend_from_slice(digest.as_bytes());
    assert!(
        matches!(ReplayFile::from_bytes(&raw), Err(NetError::InvalidFrame(_))),
        "from_bytes must reject checkpoint_interval == 0"
    );
}

/// `P3NR-010`: `LockstepSession::produce_local_turn` enforces both inactive-player and
/// `max_ahead_ticks` guards so queued commands/checksums are never silently lost.
#[test]
fn p3nr010_produce_local_turn_enforces_inactive_player_and_max_ahead_guards() {
    // 1. `max_ahead_ticks` guard preserves queued commands and checksum until window advances.
    let mut session = LockstepSession::with_config(PlayerId(0), [PlayerId(0), PlayerId(1)], 4, 16);
    session.bootstrap_initial_turns();
    let max_ahead = session.max_ahead_ticks();

    // Fill every permitted tick inside `[0, max_ahead]` while current_tick remains at 0.
    // Bootstrap already populated ticks 0..4, so produce ticks 4..=max_ahead.
    for expected_tick in 4..=max_ahead {
        let turn = session.produce_local_turn(Tick::ZERO, None);
        assert_eq!(turn.tick, Tick(expected_tick));
    }

    // Now next_local_turn_tick == max_ahead + 1 (> current_tick + max_ahead_ticks).
    // Queue a command and checksum; produce_local_turn MUST NOT drop them or advance tick!
    let sentinel_cs = SimChecksums::compute(
        Tick(max_ahead),
        [0x11; 32],
        [0x22; 32],
        [0x33; 32],
        [0x44; 32],
        [0x55; 32],
    );
    session.queue_local_command(PlayerCommand::Surrender);
    let blocked_turn = session.produce_local_turn(Tick::ZERO, Some(sentinel_cs));
    assert_eq!(blocked_turn.tick, Tick(max_ahead + 1));
    assert!(
        blocked_turn.commands.is_empty(),
        "blocked out-of-window turn must not drain pending commands"
    );
    assert!(
        blocked_turn.checksum.is_none(),
        "blocked out-of-window turn must not consume pending checksum"
    );

    // Advance current_tick by 1 (delivering P1's turn for tick 0 and popping tick 0).
    session
        .receive_remote_turn(rw_types::LockstepTurn {
            tick: Tick::ZERO,
            input_delay_ticks: 4,
            player: PlayerId(1),
            commands: Vec::new(),
            checksum: None,
        })
        .unwrap();
    let popped = session.pop_ready_commands(Tick::ZERO).unwrap();
    assert!(popped.is_some());

    // Now `max_ahead + 1` is back inside `[1, 1 + max_ahead]`: the VERY NEXT call must emit
    // tick `max_ahead + 1` with BOTH the preserved command AND preserved checksum!
    let resumed_turn = session.produce_local_turn(Tick(1), None);
    assert_eq!(resumed_turn.tick, Tick(max_ahead + 1));
    assert_eq!(
        resumed_turn.commands.len(),
        1,
        "preserved command must be emitted once window advances"
    );
    assert_eq!(
        resumed_turn.checksum,
        Some(sentinel_cs),
        "preserved checksum must be emitted once window advances"
    );

    // 2. Inactive/observer local player guard (e.g. after resync excluding local player)
    //    must not drain commands or advance next_local_turn_tick.
    let mut inactive = LockstepSession::with_config(PlayerId(1), [PlayerId(0), PlayerId(1)], 4, 16);
    inactive.bootstrap_initial_turns();
    inactive.reset_to_resync_with_epoch(Tick(4), [PlayerId(0)], 4, 1);
    inactive.queue_local_command(PlayerCommand::Surrender);
    let noop = inactive.produce_local_turn(Tick(4), None);
    assert_eq!(noop.commands.len(), 0);
    assert!(noop.checksum.is_none());
    let noop2 = inactive.produce_local_turn(Tick(4), None);
    assert_eq!(
        noop2.tick, noop.tick,
        "inactive player produce_local_turn must not advance next_local_turn_tick"
    );
}
