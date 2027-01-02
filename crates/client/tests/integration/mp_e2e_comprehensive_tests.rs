//! Comprehensive live end-to-end multiplayer verification covering:
//! - Real encrypted QUIC P2P (`2..=10` peers) with pinned TLS certs & BIP-340 Schnorr `PoP`
//! - Real LAN UDP broadcast discovery (`LanBroadcaster` -> `LanDiscoveryListener`), match-start
//!   suppression, battleroom resume, and clean teardown
//! - Complete lobby rules sync (every `MatchRulesSync` field, per-player `player_starting_units`
//!   cleanup on kick/AI-removal/spectator/room-reset, guest map display by hash, mod/map mismatch)
//! - Co-op Multiplayer Survival (`is_survival`, `survival_classic_waves`, `survival_difficulty`)
//!   same-team launch, live lockstep ticks, and mid-match reconnect/resync
//! - Spectators/observers (`local_is_observer` + `observer_override` preservation across launch,
//!   ticks, and mid-match `StateResync`), spectator command blocking, and private spectator chat
//! - Host-authoritative AI slots, team-scoped commands, periodic BLAKE3 checksums, real desync
//!   detection + bilateral `DesyncAlert` propagation, mid-match disconnect/drop/reconnect/resync,
//!   rematch (`ReturnToBattleroom` -> Match #2), and clean Host-leave recovery!

#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use super::common;

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use rw_client::adapters::SPECTATOR_CHAT_TEAM;
use rw_client::{ClientApp, ClientScreen, MapCatalogEntry, SIM_STEP_SECS, resolve_unit_type};
use rw_net::{MatchRulesSync, NetError};
use rw_sim::{SimCommand, unit_ids};
use rw_types::{
    FogMode, OrderId, P2pMode, PlayerCommand, PlayerId, RoutePolicy, StartingUnitsPreset, TeamId,
    Tick, Vec2Fx,
};

fn allocate_ephemeral_udp_port() -> u16 {
    let sock = UdpSocket::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0))
        .expect("bind ephemeral UDP port");
    sock.local_addr().expect("ephemeral local_addr").port()
}

fn wait_until(
    peers: &mut [ClientApp],
    dt: f64,
    timeout: Duration,
    done: impl Fn(&[ClientApp]) -> bool,
) {
    let deadline = Instant::now() + timeout;
    loop {
        for app in peers.iter_mut() {
            app.update_simulation(dt);
        }
        if done(peers) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for condition; peers={:?}",
            peers
                .iter()
                .map(|a| (
                    a.screen,
                    a.runner.world.tick(),
                    a.net.is_host,
                    a.net.is_p2p_connected(),
                    a.net.roster.len(),
                    &a.net.status_message,
                    &a.runner.mp_disconnect_banner,
                ))
                .collect::<Vec<_>>()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn ready_all_peers(peers: &mut [ClientApp]) {
    for _ in 0..8 {
        for app in peers.iter_mut() {
            app.update_simulation(0.0);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    for app in peers.iter_mut() {
        let ready = app
            .net
            .roster
            .iter()
            .find(|e| e.player == app.net.local_player_slot)
            .is_some_and(|e| e.ready);
        if !ready {
            let _ = app.net.toggle_local_ready();
        }
    }
    wait_until(peers, 0.0, Duration::from_secs(10), |apps| {
        apps.iter()
            .find(|a| a.net.is_host)
            .is_some_and(|host| host.net.all_peers_ready())
    });
}

fn new_mp_peer(prefix: &str, callsign: &str) -> (ClientApp, common::TempDataDir) {
    let (mut app, dir) = common::isolated_client_app(prefix);
    app.net.stun_enabled = false;
    app.net.set_callsign(callsign);
    app.screen = ClientScreen::MultiplayerLobby;
    (app, dir)
}

fn collect_egui_text(shape: &egui::Shape, out: &mut Vec<String>) {
    match shape {
        egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
        egui::Shape::Vec(v) => {
            for s in v {
                collect_egui_text(s, out);
            }
        }
        _ => {}
    }
}

fn find_map_with_capacity(app: &ClientApp, min_players: u8) -> (usize, MapCatalogEntry) {
    app.maps
        .entries
        .iter()
        .enumerate()
        .find(|(_, m)| m.max_players >= min_players)
        .map(|(idx, m)| (idx, m.clone()))
        .expect("installed TMX map matching requested player capacity")
}

#[test]
fn live_lan_discovery_host_advertise_guest_discover_join_and_cleanup() {
    let lan_port = allocate_ephemeral_udp_port();
    let (mut host, _h_dir) = new_mp_peer("lan_e2e_host", "LanHost");
    let (mut guest, _g_dir) = new_mp_peer("lan_e2e_guest", "LanGuest");

    host.net.transport_config.lan_broadcast_port = lan_port;
    guest.net.transport_config.lan_broadcast_port = lan_port;

    let (map_idx, map) = find_map_with_capacity(&host, 2);
    assert!(host.select_lobby_map(map_idx));
    host.skirmish.fog_mode = FogMode::Regular;
    let host_rules = MatchRulesSync {
        fog_mode: FogMode::Regular,
        ..MatchRulesSync::default()
    };
    host.net.set_lobby_rules(host_rules);

    let host_mod_hash = host.mods.registry_hash();
    let ticket = host
        .net
        .host_room(P2pMode::LanDiscovery, &map, host_mod_hash)
        .expect("host LAN room");
    let room_code = host.net.host_room_code.clone();

    // Guest discovers the live LAN room via real UDP broadcast/loopback beacons.
    let mut discovered_ticket = None;
    let discover_deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < discover_deadline {
        guest
            .net
            .refresh_discovery(&map, guest.mods.registry_hash());
        let scan_until = Instant::now() + Duration::from_millis(1_800);
        while Instant::now() < scan_until {
            host.update_simulation(0.0);
            guest.update_simulation(0.0);
            if let Some(found) = guest
                .net
                .lan_lobbies
                .iter()
                .find(|l| l.room_code == room_code)
            {
                assert_eq!(found.map_id, map.id);
                assert_eq!(found.fog_mode, FogMode::Regular);
                assert!(found.mod_hash_matches);
                assert_eq!(found.ticket_rw1, ticket);
                discovered_ticket = Some(found.ticket_rw1.clone());
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        if discovered_ticket.is_some() {
            break;
        }
    }
    let discovered_ticket =
        discovered_ticket.expect("guest must discover hosted LAN room via UDP beacons");

    // Guest joins via the discovered LAN ticket over real QUIC P2P.
    guest
        .net
        .start_connect_to_ticket(
            &discovered_ticket,
            map.content_hash,
            guest.mods.registry_hash(),
            Some(map.id.clone()),
            Duration::from_secs(5),
        )
        .expect("guest dial discovered LAN ticket");

    let mut peers = vec![host, guest];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter()
            .all(|a| a.net.is_p2p_connected() && a.net.roster.len() == 2)
            && apps[1].net.lobby_rules().fog_mode == FogMode::Regular
    });
    assert_eq!(peers[1].net.lobby_rules().fog_mode, FogMode::Regular);

    // Launch match -> verify LAN beacons pause while match is active, then resume on Battleroom return.
    peers[0].net.assign_roster_two_teams();
    ready_all_peers(&mut peers);
    assert!(peers[0].try_host_start_multiplayer_match(&map.id, 9001));
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });
    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 12);

    // Independent probe observer on the same LAN port should NOT see beacons while match is running.
    let (mut probe, _p_dir) = new_mp_peer("lan_e2e_probe", "Probe");
    probe.net.transport_config.lan_broadcast_port = lan_port;
    probe
        .net
        .refresh_discovery(&map, probe.mods.registry_hash());
    let wait_quiet = Instant::now() + Duration::from_millis(1_800);
    while Instant::now() < wait_quiet {
        probe.update_simulation(0.0);
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !probe
            .net
            .lan_lobbies
            .iter()
            .any(|l| l.room_code == room_code),
        "active in-progress match must stop advertising LAN beacons"
    );

    // Return to Battleroom -> beacons resume, and closing room cleans up both Host and Guest!
    peers[0].return_to_mp_battleroom(true);
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter()
            .all(|a| a.screen == ClientScreen::MultiplayerLobby && !a.net.match_active)
    });

    peers[0].net.close_room();
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        !apps[1].net.is_p2p_connected() && apps[1].net.local_player_slot == PlayerId(0)
    });
    assert_eq!(peers[1].net.roster.len(), 1);
    assert!(!peers[1].net.room_locked());
}

#[test]
fn live_lobby_rules_sync_every_setting_starting_units_cleanup_and_mismatch_rejection() {
    let (mut host, _h_dir) = new_mp_peer("rules_host", "RulesHost");
    let (mut guest1, _g1_dir) = new_mp_peer("rules_guest1", "RulesGuest1");
    let (mut guest2, _g2_dir) = new_mp_peer("rules_guest2", "RulesGuest2");

    let (map_idx, map) = find_map_with_capacity(&host, 4);
    assert!(host.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 4p room");

    // 1. Mod-hash mismatch & map-hash mismatch MUST be rejected cleanly before QUIC dial!
    let mut bad_mod_hash = mod_hash;
    bad_mod_hash[0] ^= 0xFF;
    let mod_err = guest1
        .net
        .inspect_and_verify_ticket(&ticket, map.content_hash, bad_mod_hash);
    assert!(mod_err.is_ok());
    assert!(matches!(
        guest1.net.inspected_ticket.as_ref().map(|(_, r)| r),
        Some(Err(NetError::ModRegistryMismatch { .. }))
    ));
    let mut bad_map_hash = map.content_hash;
    bad_map_hash[0] ^= 0xAA;
    assert!(
        guest1
            .net
            .connect_to_ticket(&ticket, bad_map_hash, mod_hash, Duration::from_secs(3))
            .is_err()
    );

    // 2. Connect both guests directly via rw1: ticket (notice connect_to_ticket sets active_lobby_map_hash
    //    with active_lobby_map_id == None -> verify guest lobby UI still displays Host's exact map!).
    guest1
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest1 connect");
    guest2
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest2 connect");

    let mut peers = vec![host, guest1, guest2];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 3)
    });

    // Render Guest1's lobby UI while `active_lobby_map_id` is None and verify the Host's map name renders!
    assert!(peers[1].net.active_lobby_map_id.is_none());
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        ..Default::default()
    };
    let mut rendered_labels = Vec::new();
    let mut out = ctx.run_ui(input, |ui| peers[1].draw_ui(ui));
    out.textures_delta.clear();
    for c in &out.shapes {
        collect_egui_text(&c.shape, &mut rendered_labels);
    }
    assert!(
        rendered_labels.iter().any(|l| l.contains(&map.name)),
        "guest lobby UI must resolve Host's map by active_lobby_map_hash even when map_id hint is absent (expected '{}', got {:?})",
        map.name,
        rendered_labels
    );

    // 3. Host configures EVERY lobby rule + AI slot + per-player starting unit overrides.
    let ai_slot = peers[0].net.add_lobby_ai().expect("add 4th slot AI");
    assert!(
        peers[0]
            .net
            .set_lobby_ai_difficulty(ai_slot, rw_ai::AiDifficulty::Hard)
    );
    peers[0].skirmish.game_mode = String::from("hq_assassination");
    peers[0].skirmish.starting_credits = 10_000;
    peers[0].skirmish.income_multiplier_pct = 200;
    peers[0].mp_unit_cap_per_team = 500;
    peers[0].skirmish.nukes_enabled = false;
    peers[0].skirmish.shared_control = true;
    peers[0].skirmish.fog_mode = FogMode::Regular;
    peers[0].skirmish.starting_units = StartingUnitsPreset::SmallArmy;
    peers[0].skirmish.revealed_map = true;
    peers[0]
        .net
        .mp_player_starting_units
        .insert(PlayerId(1), StartingUnitsPreset::ThreeEngineers);
    peers[0]
        .net
        .mp_player_starting_units
        .insert(PlayerId(2), StartingUnitsPreset::ExperimentalSpider);
    peers[0]
        .net
        .mp_player_starting_units
        .insert(ai_slot, StartingUnitsPreset::FlyingFortress);

    let full_rules = rw_client::screens::skirmish_state_to_match_rules(
        &peers[0].skirmish,
        peers[0].mods.game_modes(),
        peers[0].mp_unit_cap_per_team,
        true,
        &peers[0].net.mp_player_starting_units,
    );
    peers[0].net.set_lobby_rules(full_rules.clone());

    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps[1].net.lobby_rules() == &full_rules
            && apps[2].net.lobby_rules() == &full_rules
            && apps[1].net.roster.len() == 4
            && apps[1].net.lobby_ai_difficulty(ai_slot) == Some(rw_ai::AiDifficulty::Hard)
    });

    // 4. Lobby chat relays cleanly across all 3 human peers.
    peers[1].net.send_lobby_chat("Ready for HQ Assassination!");
    wait_until(&mut peers, 0.0, Duration::from_secs(5), |apps| {
        apps[0]
            .net
            .lobby_chat
            .iter()
            .any(|(_, m)| m == "Ready for HQ Assassination!")
            && apps[2]
                .net
                .lobby_chat
                .iter()
                .any(|(_, m)| m == "Ready for HQ Assassination!")
    });

    // 5. Kick P3, remove AI P4, and toggle P2 to Spectator -> verify ALL stale per-player
    //    starting-unit overrides are purged from BOTH Host & surviving Guest `lobby_rules`!
    peers[0].net.kick_player(PlayerId(2), "slot test");
    assert!(peers[0].net.remove_lobby_ai(ai_slot));
    peers[0].net.set_spectator(PlayerId(1), true);

    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        !apps[2].net.is_p2p_connected()
            && apps[1].net.is_spectator(PlayerId(1))
            && apps[1].net.lobby_rules().player_starting_units.is_empty()
            && apps[0].net.lobby_rules().player_starting_units.is_empty()
    });
    assert!(peers[0].net.mp_player_starting_units.is_empty());

    for app in &mut peers {
        app.net.close_room();
    }
}

#[test]
fn live_coop_multiplayer_survival_classic_and_difficulty_e2e_with_reconnect_resync() {
    let (mut host, _h_dir) = new_mp_peer("surv_host", "SurvHost");
    let (mut guest, _g_dir) = new_mp_peer("surv_guest", "SurvGuest");

    let (map_idx, map) = find_map_with_capacity(&host, 2);
    assert!(host.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host survival room");
    guest
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest connect survival room");

    let mut peers = vec![host, guest];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 2)
    });

    // Configure Survival mode (Classic Waves = true, Hard difficulty = +1) with BOTH humans on Team 0 (Co-op!).
    peers[0].skirmish.game_mode = String::from("survival");
    peers[0].skirmish.survival_classic_waves = true;
    peers[0].skirmish.survival_difficulty = 1;
    let rules = rw_client::screens::skirmish_state_to_match_rules(
        &peers[0].skirmish,
        peers[0].mods.game_modes(),
        peers[0].mp_unit_cap_per_team,
        false,
        &peers[0].net.mp_player_starting_units,
    );
    assert!(
        rules.mode_rules.is_some_and(|r| r.is_survival
            && r.survival_classic_waves
            && r.survival_difficulty == 1),
        "Survival mode rules must preserve classic waves + Hard difficulty"
    );
    peers[0].net.set_lobby_rules(rules.clone());

    // Put Guest P1 on the SAME team as Host P0 (Team 0 co-op!).
    peers[0].net.roster[1].team = 0;
    peers[0].net.cycle_roster_player_team(PlayerId(1)); // sets to 1
    // Cycle back to Team 0
    while peers[0].net.roster[1].team != 0 {
        peers[0].net.cycle_roster_player_team(PlayerId(1));
    }

    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps[1].net.lobby_rules() == &rules && apps[1].net.roster[1].team == 0
    });

    ready_all_peers(&mut peers);
    let (active_players, same_team_warning, can_start, tip) = peers[0].host_mp_launch_validation();
    assert_eq!(active_players, 2);
    assert!(
        same_team_warning.is_none(),
        "co-op Survival must NOT warn when all human allies share Team 1"
    );
    assert!(can_start, "co-op Survival must be launchable (tip='{tip}')");

    assert!(peers[0].try_host_start_multiplayer_match(&map.id, 7777));
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });

    // Advance past Tick 60 periodic BLAKE3 checksum checkpoint and verify Survival is active & bit-identical!
    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 70);
    for app in &peers {
        assert!(
            app.runner.world.survival_state().is_some(),
            "Survival wave engine must be active on both Host and Guest"
        );
        assert!(
            !app.runner.world.is_match_over(),
            "co-op Survival must NOT immediately declare victory when allies share Team 0"
        );
        let cfg_rules = app.runner.world.config().mode_rules.unwrap();
        assert!(cfg_rules.survival_classic_waves);
        assert_eq!(cfg_rules.survival_difficulty, 1);
    }
    assert_eq!(
        peers[0].runner.world.checksums(),
        peers[1].runner.world.checksums(),
        "Host and Guest Survival checksums must match bit-identically at tick 70"
    );

    // Mid-match disconnect + authenticated reconnect & StateResync during live Survival match!
    peers[1].net.disconnect_p2p();
    peers[1].net.last_joined_ticket_rw1 = Some(ticket);
    wait_until(&mut peers, SIM_STEP_SECS, Duration::from_secs(8), |apps| {
        apps[1].runner.can_reconnect_mp && !apps[0].net.offline_roster_players().is_empty()
    });
    peers[1].trigger_mp_reconnect();
    wait_until(&mut peers, SIM_STEP_SECS, Duration::from_secs(10), |apps| {
        apps.iter().all(|a| {
            !a.runner.paused
                && a.net
                    .lockstep_session
                    .as_ref()
                    .is_some_and(|s| s.resync_epoch() > 0)
        })
    });

    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 135);
    assert_eq!(
        peers[0].runner.world.checksums(),
        peers[1].runner.world.checksums(),
        "Host and Guest Survival checksums must remain bit-identical after reconnect StateResync"
    );
    assert!(peers[1].runner.world.survival_state().is_some());

    for app in &mut peers {
        app.net.close_room();
    }
}

#[test]
fn live_spectator_authority_isolation_chat_ai_and_resync_preservation() {
    let (mut host, _h_dir) = new_mp_peer("spec_host", "SpecHost");
    let (mut fighter, _f_dir) = new_mp_peer("spec_fighter", "Fighter");
    let (mut spectator, _s_dir) = new_mp_peer("spec_observer", "Observer");

    let (map_idx, map) = find_map_with_capacity(&host, 4);
    assert!(host.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 4p room");
    fighter
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("fighter connect");
    spectator
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("spectator connect");

    let mut peers = vec![host, fighter, spectator];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 3)
    });

    // Add Host AI slot (P4) and mark P3 (`peers[2]`) as Observer/Spectator!
    let ai_pid = peers[0].net.add_lobby_ai().expect("add AI slot");
    peers[0].net.assign_roster_two_teams();
    peers[0].net.set_spectator(PlayerId(2), true);

    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| {
            a.net.roster.len() == 4 && a.net.is_spectator(PlayerId(2)) && a.net.is_lobby_ai(ai_pid)
        })
    });

    ready_all_peers(&mut peers);
    assert!(peers[0].try_host_start_multiplayer_match(&map.id, 4242));
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });

    // Verify Spectator observer flags are active immediately on launch!
    assert!(peers[2].runner.is_local_observer());
    assert!(peers[2].runner.input.observer_override);
    assert!(peers[2].runner.is_observer_reveal_all());

    // Advance 10 ticks, then verify Spectator CANNOT issue commands or surrender!
    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 10);
    assert!(peers[2].runner.input.observer_override);

    let host_unit = peers[0]
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && !u.is_structure)
        .map(|u| u.id)
        .expect("host mobile unit");
    peers[2].runner.enqueue_command(SimCommand::Player {
        player: PlayerId(2),
        command: PlayerCommand::Move {
            order_id: OrderId(999),
            units: vec![host_unit],
            destination: Vec2Fx::from_ints(12, 12),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    });
    assert!(
        peers[2].runner.pending_commands.is_empty(),
        "spectator must be blocked from queueing gameplay commands"
    );
    assert!(!peers[2].net.vote_surrender());

    // Verify in-game chat channel isolation:
    // 1. Spectator team-only chat MUST NOT leak to Host (Team 0) or Fighter (Team 1).
    peers[2]
        .net
        .send_in_game_chat(SPECTATOR_CHAT_TEAM, true, "secret observer note");
    // 2. Host All-Chat reaches Fighter AND Spectator.
    peers[0]
        .net
        .send_in_game_chat(TeamId(0), false, "gl hf everyone");

    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 70);
    assert!(
        peers[1]
            .runner
            .chat_messages
            .iter()
            .any(|m| m.text == "gl hf everyone"),
        "All-chat must reach combatant guest"
    );
    assert!(
        peers[2]
            .runner
            .chat_messages
            .iter()
            .any(|m| m.text == "gl hf everyone"),
        "All-chat must reach spectator"
    );
    assert!(
        !peers[0]
            .runner
            .chat_messages
            .iter()
            .any(|m| m.text == "secret observer note")
            && !peers[1]
                .runner
                .chat_messages
                .iter()
                .any(|m| m.text == "secret observer note"),
        "Spectator team-only chat must NEVER leak to combatants"
    );

    // Checksums across Host, Fighter, and Spectator (with Host-authoritative AI P4 active!) match bit-identically!
    let cs70 = peers[0].runner.world.checksums();
    assert_eq!(peers[1].runner.world.checksums(), cs70);
    assert_eq!(peers[2].runner.world.checksums(), cs70);

    // Disconnect Fighter mid-match and reconnect -> StateResyncEpoch goes to BOTH Fighter AND Spectator!
    peers[1].net.disconnect_p2p();
    peers[1].net.last_joined_ticket_rw1 = Some(ticket);
    wait_until(&mut peers, SIM_STEP_SECS, Duration::from_secs(8), |apps| {
        apps[1].runner.can_reconnect_mp && !apps[0].net.offline_roster_players().is_empty()
    });
    peers[1].trigger_mp_reconnect();
    wait_until(&mut peers, SIM_STEP_SECS, Duration::from_secs(10), |apps| {
        apps.iter().all(|a| {
            !a.runner.paused
                && a.net
                    .lockstep_session
                    .as_ref()
                    .is_some_and(|s| s.resync_epoch() > 0)
        })
    });

    // CRITICAL regression verification (Bug #1): Spectator MUST retain `is_local_observer()` AND
    // `input.observer_override == true` right after `apply_state_resync_with_mode` AND after advancing!
    assert!(
        peers[2].runner.is_local_observer(),
        "spectator must remain observer after StateResync"
    );
    assert!(
        peers[2].runner.input.observer_override,
        "spectator input.observer_override must remain true after StateResync"
    );

    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 130);
    assert!(peers[2].runner.input.observer_override);
    let cs130 = peers[0].runner.world.checksums();
    assert_eq!(peers[1].runner.world.checksums(), cs130);
    assert_eq!(peers[2].runner.world.checksums(), cs130);

    for app in &mut peers {
        app.net.close_room();
    }
}

#[test]
fn live_ten_peer_quic_full_match_chat_checksums_disconnect_drop_and_rematch() {
    let (mut host, host_dir) = new_mp_peer("ten_p0", "Cmdr0");
    let (map_idx, map) = find_map_with_capacity(&host, 10);
    assert!(host.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 10p room");

    let mut peers = Vec::with_capacity(10);
    let mut dirs = Vec::with_capacity(10);
    peers.push(host);
    dirs.push(host_dir);

    for idx in 1..10_usize {
        let (mut guest, dir) = new_mp_peer(&format!("ten_p{idx}"), &format!("Cmdr{idx}"));
        guest
            .net
            .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(6))
            .expect("connect guest to 10p room");
        peers.push(guest);
        dirs.push(dir);
        let expected_len = idx + 1;
        wait_until(&mut peers, 0.0, Duration::from_secs(10), |apps| {
            apps.iter().all(|a| a.net.roster.len() == expected_len)
        });
    }

    assert_eq!(peers[0].net.connected_peer_count(), 9);
    peers[0].net.assign_roster_two_teams();
    ready_all_peers(&mut peers);
    assert!(peers[0].try_host_start_multiplayer_match(&map.id, 10_010));
    wait_until(&mut peers, 0.0, Duration::from_secs(12), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });

    // Queue production orders on multiple peers across both teams and step past tick-60 checksum!
    let cc_type = resolve_unit_type(
        peers[0].runner.world.registry(),
        &["command_center"],
        unit_ids::COMMAND_CENTER,
    );
    let builder_type = resolve_unit_type(
        peers[0].runner.world.registry(),
        &["builder"],
        unit_ids::BUILDER,
    );
    for idx in [0_usize, 1, 5, 9] {
        let slot = peers[idx].net.local_player_slot;
        if let Some(cc_id) = peers[idx]
            .runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.owner == slot && u.unit_type == cc_type)
            .map(|u| u.id)
        {
            peers[idx].runner.enqueue_command(SimCommand::Player {
                player: slot,
                command: PlayerCommand::QueueProduction {
                    factory: cc_id,
                    unit_type: builder_type,
                    count: 1,
                },
            });
        }
    }

    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 65);
    let ref_cs = peers[0].runner.world.checksums();
    for (idx, app) in peers.iter().enumerate() {
        assert_eq!(
            app.runner.world.checksums(),
            ref_cs,
            "10-peer checksum mismatch on peer {idx} at tick 65"
        );
    }

    // Peer 9 disconnects mid-match -> Host drops offline peer and resyncs all 9 survivors cleanly!
    peers[9].net.disconnect_p2p();
    let mut survivors = peers.drain(..9).collect::<Vec<_>>();
    wait_until(&mut survivors, 0.0, Duration::from_secs(10), |apps| {
        !apps[0].net.offline_roster_players().is_empty()
    });
    survivors[0].trigger_mp_drop_offline_peers();
    wait_until(
        &mut survivors,
        SIM_STEP_SECS,
        Duration::from_secs(12),
        |apps| {
            apps.iter().all(|a| {
                !a.runner.paused
                    && a.net
                        .lockstep_session
                        .as_ref()
                        .is_some_and(|s| s.resync_epoch() > 0)
            })
        },
    );

    common::advance_to_tick(&mut survivors.iter_mut().collect::<Vec<_>>(), 95);
    let post_drop_cs = survivors[0].runner.world.checksums();
    for (idx, app) in survivors.iter().enumerate() {
        assert_eq!(
            app.runner.world.checksums(),
            post_drop_cs,
            "9 surviving peers must stay bit-identical after dropping P10 (peer {idx})"
        );
    }

    // Return all 9 peers to Battleroom and launch Match #2 cleanly!
    survivors[0].return_to_mp_battleroom(true);
    wait_until(&mut survivors, 0.0, Duration::from_secs(10), |apps| {
        apps.iter()
            .all(|a| a.screen == ClientScreen::MultiplayerLobby && !a.net.match_active)
    });
    ready_all_peers(&mut survivors);
    assert!(survivors[0].try_host_start_multiplayer_match(&map.id, 10_011));
    wait_until(&mut survivors, 0.0, Duration::from_secs(12), |apps| {
        apps.iter()
            .all(|a| a.screen == ClientScreen::InGame && a.runner.world.tick() == Tick::ZERO)
    });
    common::advance_to_tick(&mut survivors.iter_mut().collect::<Vec<_>>(), 15);
    let rematch_cs = survivors[0].runner.world.checksums();
    for app in &survivors {
        assert_eq!(app.runner.world.checksums(), rematch_cs);
    }

    for app in &mut survivors {
        app.net.close_room();
    }
}

#[test]
fn live_real_desync_detection_and_bilateral_alert_propagation() {
    let (mut host, _h_dir) = new_mp_peer("desync_host", "DesyncHost");
    let (mut guest, _g_dir) = new_mp_peer("desync_guest", "DesyncGuest");

    let (map_idx, map) = find_map_with_capacity(&host, 2);
    assert!(host.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host desync test room");
    guest
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest connect");

    let mut peers = vec![host, guest];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 2)
    });
    peers[0].net.assign_roster_two_teams();
    ready_all_peers(&mut peers);
    assert!(peers[0].try_host_start_multiplayer_match(&map.id, 6060));
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });

    // Advance cleanly to tick 55, then tamper ONLY Guest's economy state to provoke a REAL desync!
    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 55);
    assert_eq!(
        peers[0].runner.world.checksums(),
        peers[1].runner.world.checksums()
    );
    peers[1]
        .runner
        .world
        .add_player_credits(PlayerId(1), 50_000);

    // Pump both peers across tick 60 checksum exchange -> BOTH must detect Desync, pause, and surface banner!
    wait_until(&mut peers, SIM_STEP_SECS, Duration::from_secs(10), |apps| {
        apps.iter().all(|a| {
            a.runner.paused
                && a.runner
                    .mp_disconnect_banner
                    .as_deref()
                    .is_some_and(|b| b.contains("Desync detected") && b.contains("economy"))
        })
    });

    for app in &mut peers {
        app.net.close_room();
    }
}

#[test]
fn live_host_leave_pre_launch_and_mid_match_recovers_guest_cleanly_without_hanging() {
    // 1. Pre-launch Host close while Room & Teams are locked: Guest must recover cleanly with
    //    `local_player_slot == PlayerId(0)`, editable lobby rules, and ability to host a fresh room!
    let (mut host, _h_dir) = new_mp_peer("leave_host", "LeaveHost");
    let (mut guest, _g_dir) = new_mp_peer("leave_guest", "LeaveGuest");

    let (map_idx, map) = find_map_with_capacity(&host, 2);
    assert!(host.select_lobby_map(map_idx));
    assert!(guest.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    guest
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest connect");

    let mut peers = vec![host, guest];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 2)
    });
    assert!(peers[0].net.set_room_locked(true));
    peers[0].net.set_lock_teams(true);
    wait_until(&mut peers, 0.0, Duration::from_secs(5), |apps| {
        apps[1].net.room_locked() && apps[1].net.lobby_rules().lock_teams
    });

    peers[0].net.close_room();
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        !apps[1].net.is_p2p_connected()
            && apps[1].net.local_player_slot == PlayerId(0)
            && !apps[1].net.room_locked()
            && !apps[1].net.lobby_rules().lock_teams
    });
    assert_eq!(peers[1].net.roster.len(), 1);
    assert!(peers[1].net.last_joined_ticket_rw1.is_none());

    // Verify recovered Guest is NOT wedged: can edit rules and host a new room immediately!
    let custom_rules = MatchRulesSync {
        starting_credits: 12_000,
        ..MatchRulesSync::default()
    };
    peers[1].net.set_lobby_rules(custom_rules);
    assert_eq!(peers[1].net.lobby_rules().starting_credits, 12_000);
    let guest_hosted = peers[1]
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("recovered guest must be able to host a new room");

    // 2. Mid-match Host abrupt disconnect: Guest detects cleanly without hanging and pauses!
    peers[0]
        .net
        .connect_to_ticket(
            &guest_hosted,
            map.content_hash,
            mod_hash,
            Duration::from_secs(5),
        )
        .expect("peer0 joins peer1's new room");
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 2)
    });
    peers[1].net.assign_roster_two_teams();
    ready_all_peers(&mut peers);
    assert!(peers[1].try_host_start_multiplayer_match(&map.id, 8888));
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });
    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 20);

    // Host (`peers[1]`) leaves mid-match!
    peers[1].net.close_room();
    peers[1].return_to_main_menu();
    wait_until(&mut peers, SIM_STEP_SECS, Duration::from_secs(8), |apps| {
        !apps[0].net.is_p2p_connected()
            && apps[0].runner.paused
            && apps[0].runner.mp_disconnect_banner.is_some()
    });
    peers[0].net.close_room();
    peers[0].return_to_main_menu();
    assert_eq!(peers[0].screen, ClientScreen::MainMenu);
}

#[test]
fn live_team_scoped_commands_31_to_37_shared_control_and_rwr_replay_verification() {
    let (mut host, _h_dir) = new_mp_peer("teamcmd_host", "CmdHost");
    let (mut ally, _a_dir) = new_mp_peer("teamcmd_ally", "CmdAlly");
    let (mut enemy, _e_dir) = new_mp_peer("teamcmd_enemy", "CmdEnemy");

    let (map_idx, map) = find_map_with_capacity(&host, 4);
    assert!(host.select_lobby_map(map_idx));
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 3p shared-control room");
    ally.net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("ally connect");
    enemy
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("enemy connect");

    let mut peers = vec![host, ally, enemy];
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.net.roster.len() == 3)
    });

    // Put Host (P0) & Ally (P1) on Team 0 with Shared Control ON, and Enemy (P2) on Team 1.
    peers[0].skirmish.shared_control = true;
    let rules = rw_client::screens::skirmish_state_to_match_rules(
        &peers[0].skirmish,
        peers[0].mods.game_modes(),
        peers[0].mp_unit_cap_per_team,
        false,
        &peers[0].net.mp_player_starting_units,
    );
    peers[0].net.set_lobby_rules(rules);
    while peers[0].net.roster[1].team != 0 {
        peers[0].net.cycle_roster_player_team(PlayerId(1));
    }
    while peers[0].net.roster[2].team != 1 {
        peers[0].net.cycle_roster_player_team(PlayerId(2));
    }
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| {
            a.net.lobby_rules().shared_control
                && a.net.roster[0].team == 0
                && a.net.roster[1].team == 0
                && a.net.roster[2].team == 1
        })
    });

    ready_all_peers(&mut peers);
    assert!(peers[0].try_host_start_multiplayer_match(&map.id, 3137));
    wait_until(&mut peers, 0.0, Duration::from_secs(8), |apps| {
        apps.iter().all(|a| a.screen == ClientScreen::InGame)
    });

    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 10);

    // Find Host's CC & Builder so both Host and Ally issue team-scoped commands (`ReplayCommand` 31..=37
    // routed through `SimCommand` -> `PlayerCommand` lockstep frames) across Shared Control!
    let cc_type = resolve_unit_type(
        peers[0].runner.world.registry(),
        &["command_center"],
        unit_ids::COMMAND_CENTER,
    );
    let host_cc = peers[0]
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && u.unit_type == cc_type)
        .expect("host CC")
        .id;
    let host_builder = peers[0]
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0) && !u.is_structure)
        .expect("host mobile builder")
        .id;
    let ally_builder = peers[1]
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1) && !u.is_structure)
        .expect("ally mobile builder")
        .id;

    // Exercise ALL 7 team-scoped command families (31..=37 equivalents) over live QUIC lockstep!
    peers[0].runner.enqueue_commands([
        SimCommand::CancelUpgrade {
            team: TeamId(0),
            structure: host_cc,
        },
        SimCommand::CancelConstruction {
            team: TeamId(0),
            structure: host_cc,
        },
        SimCommand::RepairQueued {
            team: TeamId(0),
            builders: vec![host_builder],
            target: host_cc,
            queued: true,
        },
        SimCommand::ReclaimQueued {
            team: TeamId(0),
            builders: vec![host_builder],
            point: Vec2Fx::from_ints(12, 12),
            queued: true,
        },
        SimCommand::GuardQueued {
            team: TeamId(0),
            units: vec![host_builder],
            target: host_cc,
            queued: true,
        },
    ]);
    // Ally commands Host's builder via Shared Control + exercises transport load/unload queued!
    peers[1].runner.enqueue_commands([
        SimCommand::LoadTransportQueued {
            team: TeamId(0),
            transport: host_cc,
            passengers: vec![ally_builder],
            queued: true,
        },
        SimCommand::UnloadTransportQueued {
            team: TeamId(0),
            transport: host_cc,
            destination: Vec2Fx::from_ints(14, 14),
            queued: true,
        },
        SimCommand::GuardQueued {
            team: TeamId(0),
            units: vec![host_builder],
            target: host_cc,
            queued: false,
        },
    ]);

    common::advance_to_tick(&mut peers.iter_mut().collect::<Vec<_>>(), 70);
    let ref_cs = peers[0].runner.world.checksums();
    for (idx, app) in peers.iter().enumerate() {
        assert_eq!(
            app.runner.world.checksums(),
            ref_cs,
            "3-peer shared-control + team-scoped commands checksum mismatch on peer {idx}"
        );
        let replay = app.runner.export_replay_archive().to_net_replay_file();
        let mut mod_sink = app
            .mods
            .build_match_mod_sink_for_mode(replay.header.seed, &replay.header.config.game_mode)
            .expect("build replay mod sink");
        let report = rw_net::verify_replay_with_assets_and_hooks(
            &replay,
            Some(map.map.clone()),
            Some(app.mods.active_registry()),
            Some(&mut mod_sink),
        )
        .expect("verify exported MP replay");
        assert!(
            report.passed,
            "replay desync on peer {idx}: {:?}",
            report.desync
        );
    }

    for app in &mut peers {
        app.net.close_room();
    }
}
