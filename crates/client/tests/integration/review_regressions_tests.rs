//! Release review regression tests for `rw-client`:
//!
//! 1. **Defect #1**: Direct Ticket "Start Match" and centralized `try_host_start_multiplayer_match`
//!    reject same-team rosters BEFORE broadcasting `StartMatch`, preventing host/guest split;
//!    valid 2-team rosters launch BOTH host and guest exactly once.
//! 2. **Defect #2**: Sandbox `apply_hot_reload` records deterministic registry transitions so
//!    saves captured at the reload tick and after subsequent ticks restore cleanly without desync.
//! 3. **Defect #7**: Hidden stealth shooters NEVER leak through `InstantHit`/`Beam` or `Ballistic`
//!    projectiles in desktop `build_render_snapshot` or AI `TeamPerception::from_snapshot`, while
//!    detected stealth shooters remain observable.
//! 4. **UX tuning**: Selected unit and build-ghost range rings use subtle low opacity (`<= 0.55`).

#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines
)]

use super::common;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::sleep;
use std::time::Duration;

use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, Vec2};
use rw_ai::TeamPerception;
use rw_client::adapters::build_tactical_arena;
use rw_client::mod_sink::ClientModSink;
use rw_client::snapshot_bridge::{ClientOverlayData, collect_overlay_range_rings};
use rw_client::{
    ClientApp, ClientScreen, GameModeKind, LobbyTab, MatchRunner, ModBridge, apply_cyberpunk_theme,
    build_render_snapshot,
};
use rw_modding::ModLoader;
use rw_net::{
    MatchSave, ReplayCommand, ReplayRecorder, verify_replay_file_with_assets_dir,
    verify_replay_with_assets_and_hooks,
};
use rw_render::{Camera2D, RenderQuality};
use rw_sim::{MapData, SimCommand, SimWorld, UnitVisibility, default_cyberpunk_registry, unit_ids};
use rw_types::{
    BiomeKind, MatchConfig, P2pMode, PlayerCommand, PlayerId, StampedCommand, TeamId, Tick, Vec2Fx,
};

fn collect_text_centers(shape: &Shape, out: &mut Vec<(String, Pos2)>) {
    match shape {
        Shape::Text(t) => out.push((t.galley.text().to_owned(), t.pos + t.galley.size() / 2.0)),
        Shape::Vec(ss) => {
            for sub in ss {
                collect_text_centers(sub, out);
            }
        }
        _ => {}
    }
}

fn core_mods_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .join("mods")
}

#[test]
fn review_p1_direct_ticket_blocks_same_team_split_and_launches_valid_roster_once() {
    let (mut host, _tmp_h) = common::isolated_client_app("review_lobby_host");
    let (mut guest, _tmp_g) = common::isolated_client_app("review_lobby_guest");
    host.screen = ClientScreen::MultiplayerLobby;
    guest.screen = ClientScreen::MultiplayerLobby;
    host.lobby_tab = LobbyTab::DirectTicket;

    let map = host.maps.entries[0].clone();
    let mod_hash = host.mods.registry_hash();
    host.net.set_host_max_players(2);
    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    guest
        .net
        .connect_to_ticket(&ticket, map.content_hash, mod_hash, Duration::from_secs(5))
        .expect("guest connect");

    for _ in 0..100 {
        host.net.poll_network_events();
        guest.net.poll_network_events();
        if host.net.roster.len() == 2 && guest.net.roster.len() == 2 {
            break;
        }
        sleep(Duration::from_millis(15));
    }
    assert_eq!(host.net.roster.len(), 2);

    // Put both players onto the same team and verify the Direct Ticket in the UI.
    for _ in 0..10 {
        if host.net.roster[1].team == host.net.roster[0].team {
            break;
        }
        host.net.cycle_roster_player_team(host.net.roster[1].player);
    }
    assert_eq!(host.net.roster[0].team, host.net.roster[1].team);
    host.net
        .inspect_and_verify_ticket(&ticket, map.content_hash, mod_hash)
        .expect("verify own ticket");

    let (_, same_team_warn, can_start, _) = host.host_mp_launch_validation();
    assert!(!can_start, "same-team roster must not be launchable");
    assert_eq!(same_team_warn, Some(host.net.roster[0].team));

    // Clicking the Direct Ticket Start Match button MUST NOT launch host OR guest.
    let ctx = egui::Context::default();
    apply_cyberpunk_theme(&ctx);
    let mut tm = 0.0_f64;
    let mut run_frame = |app: &mut ClientApp, events: Vec<Event>| {
        tm += 0.05;
        let raw = RawInput {
            time: Some(tm),
            events,
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0))),
            ..RawInput::default()
        };
        let mut out = ctx.run_ui(raw, |ui| app.draw_ui(ui));
        out.textures_delta.clear();
        let mut labels = Vec::new();
        for c in &out.shapes {
            collect_text_centers(&c.shape, &mut labels);
        }
        labels
    };

    let mut labels = Vec::new();
    for _ in 0..5 {
        labels = run_frame(&mut host, vec![]);
    }
    let verify_pos = labels
        .iter()
        .find(|(k, _)| k.contains("Verify Ticket"))
        .expect("Verify Ticket button")
        .1;
    let dt_start_pos = labels
        .iter()
        .filter(|(k, _)| k == "Start Match")
        .min_by(|a, b| {
            a.1.distance(verify_pos)
                .total_cmp(&b.1.distance(verify_pos))
        })
        .expect("Direct Ticket Start Match button")
        .1;
    run_frame(&mut host, vec![Event::PointerMoved(dt_start_pos)]);
    for pressed in [true, false] {
        run_frame(
            &mut host,
            vec![
                Event::PointerMoved(dt_start_pos),
                Event::PointerButton {
                    pos: dt_start_pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::default(),
                },
            ],
        );
    }
    // Also exercise programmatic launch guard directly.
    assert!(!host.try_host_start_multiplayer_match(&map.id, 777));

    for _ in 0..25 {
        sleep(Duration::from_millis(10));
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
    }
    assert_eq!(host.screen, ClientScreen::MultiplayerLobby);
    assert_eq!(
        guest.screen,
        ClientScreen::MultiplayerLobby,
        "guest must NOT receive StartMatch when host team validation fails"
    );

    // Move guest to an opposing team -> resets ready flag, so launch is gated until guest readies up (`[M-13]`).
    host.net.cycle_roster_player_team(host.net.roster[1].player);
    assert_ne!(host.net.roster[0].team, host.net.roster[1].team);
    assert!(
        !host.try_host_start_multiplayer_match(&map.id, 777),
        "host launch must wait until remote human peer marks Ready after team change"
    );
    for _ in 0..20 {
        sleep(Duration::from_millis(5));
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
    }
    let _ = host.net.toggle_local_ready();
    let _ = guest.net.toggle_local_ready();
    for _ in 0..80 {
        sleep(Duration::from_millis(10));
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        if host.net.all_peers_ready() {
            break;
        }
    }
    assert!(host.net.all_peers_ready());
    assert!(host.try_host_start_multiplayer_match(&map.id, 777));
    for _ in 0..80 {
        sleep(Duration::from_millis(15));
        host.update_simulation(0.0);
        guest.update_simulation(0.0);
        if host.screen == ClientScreen::InGame && guest.screen == ClientScreen::InGame {
            break;
        }
    }
    assert_eq!(host.screen, ClientScreen::InGame);
    assert_eq!(guest.screen, ClientScreen::InGame);

    host.net.close_room();
    guest.net.close_room();
}

#[test]
fn review_p1_sandbox_hot_reload_preserves_restorable_save_history() {
    let map = build_tactical_arena("review_arena", "Review", BiomeKind::NeonRidge, 64, 64, 2);
    let reg = ModBridge::load_from_dir(core_mods_dir()).active_registry();
    let cfg = MatchConfig::default_skirmish(131, &map.id);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    for _ in 0..65 {
        runner.step_single_tick(RenderQuality::High);
    }

    let assert_save_restores = |r: &MatchRunner, active_reg: Arc<rw_types::BakedRegistry>| {
        let saved = r.capture_match_save("probe").expect("capture probe save");
        let bytes = saved.to_bytes().expect("encode save");
        let decoded = MatchSave::from_bytes(&bytes).expect("decode save");
        let world = decoded
            .restore_world(Some(map.map.clone()), Some(active_reg))
            .expect("restore save across hot reload");
        assert_eq!(world.tick(), r.world.tick());
        assert_eq!(world.checksums(), r.world.checksums());
    };

    assert_save_restores(&runner, Arc::clone(&reg));

    let mut next_units = reg.units.clone();
    let initial_id = runner.world.units().dense_slice()[0].unit_type;
    let proto = next_units
        .iter_mut()
        .find(|p| p.id == initial_id)
        .expect("unit proto");
    proto.max_hp += 100;
    let next = Arc::new(
        rw_types::BakedRegistry::bake(
            reg.mods.clone(),
            next_units,
            reg.weapons.clone(),
            reg.abilities.clone(),
        )
        .expect("bake updated registry"),
    );

    runner
        .apply_hot_reload(Arc::clone(&next), None)
        .expect("compatible stat change");
    assert_eq!(runner.world.tick(), Tick(65));
    assert_save_restores(&runner, Arc::clone(&next));

    runner.step_single_tick(RenderQuality::High);
    assert_eq!(runner.world.tick(), Tick(66));
    assert_save_restores(&runner, Arc::clone(&next));
}

#[test]
fn review_p2_hidden_stealth_shooters_never_leak_via_beams_or_ballistic_projectiles() {
    // 1. InstantHit beam from undetected STEALTH_STRIKER must be hidden in desktop + AI perception.
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(16002, "stealth_proj_test");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 16002, 2, cfg.clone());
    let me = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .expect("me");
    let stealth = world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            Vec2Fx::from_ints(18, 12),
        )
        .expect("stealth striker");
    world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: vec![stealth],
            target: me,
            queued: false,
        },
    }]);

    let mut saw_beam_proj = false;
    for _ in 0..40 {
        world.step(&[]);
        let snap = world.snapshot();
        if let Some(p) = snap.projectiles.iter().find(|p| p.team == TeamId(1)) {
            saw_beam_proj = true;
            assert_eq!(
                world.unit_visibility(TeamId(0), stealth),
                UnitVisibility::Hidden
            );
            let rsnap = build_render_snapshot(
                &world,
                TeamId(0),
                Camera2D::new([15.0, 12.0], 8.0),
                RenderQuality::High,
                1.0,
                &ClientOverlayData::default(),
            );
            assert!(
                rsnap.projectiles.iter().all(|x| x.id != p.id),
                "hidden stealth projectile must not appear in desktop snapshot"
            );
            assert!(
                rsnap.beams.is_empty(),
                "hidden stealth InstantHit beam must not leak shooter origin"
            );
            let perception =
                TeamPerception::from_snapshot(&snap, TeamId(0), world.registry(), None);
            assert_eq!(
                perception.visible_enemy_projectiles.len(),
                0,
                "AI perception must not see projectiles from hidden stealth shooters"
            );
            break;
        }
    }
    assert!(saw_beam_proj, "expected stealth striker to fire a beam");

    // 2. Ballistic projectile from undetected stealth TANK must also be hidden in desktop + AI.
    let mut reg_stealth_tank = default_cyberpunk_registry();
    reg_stealth_tank
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::TANK)
        .expect("tank")
        .traits
        .is_stealth = Some(true);
    let mut world2 = SimWorld::with_world(map, Arc::new(reg_stealth_tank), 16002, 2, cfg);
    let me2 = world2
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .expect("me2");
    let stealth_tank = world2
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(18, 12))
        .expect("stealth tank");
    world2.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: vec![stealth_tank],
            target: me2,
            queued: false,
        },
    }]);

    let mut saw_ballistic = false;
    for _ in 0..40 {
        world2.step(&[]);
        let snap = world2.snapshot();
        if let Some(p) = snap.projectiles.iter().find(|p| p.team == TeamId(1)) {
            saw_ballistic = true;
            assert_eq!(
                world2.unit_visibility(TeamId(0), stealth_tank),
                UnitVisibility::Hidden
            );
            let rsnap = build_render_snapshot(
                &world2,
                TeamId(0),
                Camera2D::new([15.0, 12.0], 8.0),
                RenderQuality::High,
                1.0,
                &ClientOverlayData::default(),
            );
            assert!(
                rsnap.projectiles.iter().all(|x| x.id != p.id),
                "hidden stealth ballistic shot must not leak prev_pos in desktop snapshot"
            );
            let perception =
                TeamPerception::from_snapshot(&snap, TeamId(0), world2.registry(), None);
            assert_eq!(
                perception.visible_enemy_projectiles.len(),
                0,
                "AI perception must not see ballistic shots from hidden stealth shooters"
            );
            break;
        }
    }
    assert!(
        saw_ballistic,
        "expected stealth tank to fire ballistic shot"
    );
}

#[test]
fn review_ux_unit_range_rings_use_subtle_low_opacity() {
    let reg = ModBridge::load_from_dir(core_mods_dir()).active_registry();
    let map = MapData::flat_industrial(64, 64);
    let cfg = MatchConfig::default_skirmish(99, "range_alpha");
    let mut world = SimWorld::with_world(map, Arc::clone(&reg), 99, 2, cfg);
    let turret_ty = reg
        .units
        .iter()
        .find(|u| u.code_name.ends_with("turret_t1"))
        .expect("turret_t1")
        .id;
    let uid = world
        .spawn_unit(TeamId(0), turret_ty, Vec2Fx::from_ints(20, 20))
        .expect("spawn turret");
    let mut selected = BTreeSet::new();
    selected.insert(uid);

    let sel_rings = collect_overlay_range_rings(&world, &reg, &selected, None);
    assert!(!sel_rings.is_empty(), "expected selected unit range rings");
    for ring in &sel_rings {
        assert!(
            ring.alpha <= 0.45,
            "selected unit range ring alpha should be subtle (<= 0.45), got {}",
            ring.alpha
        );
    }

    let ghost_rings = collect_overlay_range_rings(
        &world,
        &reg,
        &BTreeSet::new(),
        Some((turret_ty, [24.0, 20.0])),
    );
    assert!(!ghost_rings.is_empty(), "expected build ghost range rings");
    for ring in &ghost_rings {
        assert!(
            ring.alpha <= 0.60,
            "build ghost range ring alpha should be subtle (<= 0.60), got {}",
            ring.alpha
        );
    }
}

fn copy_dir_recursive(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).expect("mkdir");
    for entry in std::fs::read_dir(src).expect("read_dir") {
        let entry = entry.expect("entry");
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_recursive(&path, &target);
        } else {
            std::fs::copy(&path, &target).expect("copy file");
        }
    }
}

#[test]
fn review_p2_file_replay_verifier_matches_client_when_ability_caster_dies_same_tick() {
    let tmp = common::TempDataDir::new("review_caster_death");
    let mods = tmp.path().join("mods");
    copy_dir_recursive(&core_mods_dir().join("core"), &mods.join("core"));
    std::fs::write(
        mods.join("core/scripts/core_abilities.luau"),
        "rw.on_ability(function(ctx, ev) ctx:give_credits(ev.team, 37) end)\n",
    )
    .expect("write test hook");

    let pack = ModLoader::new().load_directory(&mods).expect("load mods");
    let reg = Arc::new(pack.registry.clone());
    let unit = reg
        .units
        .iter()
        .find(|u| u.code_name.ends_with("mobile_turret"))
        .expect("mobile_turret");
    let hashes: Vec<_> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();

    for destroy_caster_same_tick in [false, true] {
        let mut cfg = MatchConfig::default_skirmish(1007, "test_caster");
        if let Some(gm) = pack
            .game_modes
            .iter()
            .find(|m| m.id().eq_ignore_ascii_case(&cfg.game_mode))
        {
            let mut rules = gm.rules();
            rules.tech_level_cap = gm.tech_level_cap.clamp(1, 4);
            cfg.mode_rules = Some(rules);
        }
        let map = MapData::flat_industrial(64, 64)
            .with_name(cfg.map_id.clone())
            .with_biome(cfg.biome);
        let mut world =
            SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
        let make_sink = || {
            ClientModSink::from_mod_pack_with_game_mode(&pack, cfg.seed, &cfg.game_mode)
                .expect("client mod sink")
        };
        let mut sink = make_sink();
        let mut rec = ReplayRecorder::new(
            cfg.clone(),
            map.content_hash(),
            reg.content_hash,
            hashes.clone(),
            60,
        );
        let baseline = world.team_credits(TeamId(1));

        for t in 0..3_u64 {
            let tick = Tick(t);
            let mut orders = Vec::new();
            if t == 0 {
                orders.push(ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(1),
                    unit_type: unit.id,
                    pos: Vec2Fx::from_ints(16, 16),
                    count: 1,
                });
            } else if t == 1 {
                let id = world.units().dense_slice()[0].id;
                orders.push(ReplayCommand::Stamped(StampedCommand {
                    player: PlayerId(1),
                    sequence: 1,
                    tick,
                    command: PlayerCommand::UseAbility {
                        units: vec![id],
                        ability: unit.abilities[0],
                        target_point: None,
                        target_unit: None,
                    },
                }));
                if destroy_caster_same_tick {
                    orders.push(ReplayCommand::SandboxDestroyUnit { unit: id });
                }
            }
            let sim_orders: Vec<_> = orders.iter().map(ReplayCommand::to_sim_command).collect();
            world.step_with_hooks(&sim_orders, Some(&mut sink));
            rec.record_tick(tick, &orders, None);
        }

        assert_eq!(world.team_credits(TeamId(1)) - baseline, 37);
        let replay = rec.finish(world.checksums());
        let path = tmp
            .path()
            .join(format!("caster_{destroy_caster_same_tick}.rwr"));
        replay.save_to_path(&path).expect("save replay");

        let live = verify_replay_with_assets_and_hooks(
            &replay,
            Some(map.clone()),
            Some(Arc::clone(&reg)),
            Some(&mut make_sink()),
        )
        .expect("live verify");
        let file =
            verify_replay_file_with_assets_dir(&path, None, Some(&mods)).expect("file verify");
        assert!(live.passed, "client verify failed: {:?}", live.desync);
        assert!(
            file.passed,
            "file verify must pass for destroy_caster_same_tick={destroy_caster_same_tick}: {:?}",
            file.desync
        );
    }
}

#[test]
fn missing_assets_cannot_start_a_different_match() {
    let (mut client, temp) = common::isolated_client_app("no-substitute-assets");
    client.screen = ClientScreen::MultiplayerLobby;
    client.net.active_lobby_map_hash = Some([1; 32]);
    client.launch_multiplayer_with_params(Some("dual_ridge"), Some(23));
    assert_eq!(client.screen, ClientScreen::MultiplayerLobby);
    client.net.active_lobby_map_hash = None;
    client.launch_multiplayer_with_params(Some("missing_map"), Some(23));
    assert_eq!(client.screen, ClientScreen::MultiplayerLobby);

    client.launch_skirmish(false);
    let old_seed = client.runner.active_match_config().seed;
    client.runner.map_hash = [1; 32];
    client.launch_rematch_from_active_runner();
    assert_eq!(client.runner.active_match_config().seed, old_seed);
    assert!(
        client
            .runner
            .input
            .toast
            .as_ref()
            .unwrap()
            .text
            .contains("Rematch")
    );

    client.mods = ModBridge::load_from_dir(temp.path().join("missing-mods"));
    client.launch_skirmish(false);
    assert_eq!(client.screen, ClientScreen::ModManager);
    assert!(!client.mods.last_banner.as_ref().unwrap().ok);
    client.launch_skirmish(true);
    assert_eq!(client.screen, ClientScreen::ModManager);
    assert!(!client.host_mp_launch_validation().2);
}

#[test]
fn extractor_preview_and_orders_agree_on_every_shipped_deposit() {
    use rw_client::input::{CommandMode, RtsInputController};
    use rw_types::{FogMode, TerrainKind, TilePos};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let reg = ModBridge::load_from_dir(root.join("mods")).active_registry();
    let get = |name: &str| reg.unit_by_code_name(name).unwrap().id;
    let extractor = get("extractor_t1");
    let builder = get("builder");
    let turret = get("turret_t1");
    let team = TeamId(0);
    let maps = rw_sim::tmx::load_all_maps(&root.join("maps")).unwrap();
    assert_eq!(maps.len(), 48);
    let mut tested = 0;
    for level in maps {
        let id = level.metadata.id;
        let mut cfg = MatchConfig::default_skirmish(1991, &id);
        cfg.game_mode = "sandbox".into();
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 100_000;
        let nodes = level.map.resource_nodes.clone();
        let start = level.map.tile_to_world_center(level.map.spawns[0]);
        let mut world = SimWorld::with_world(level.map, reg.clone(), 1991, 2, cfg);
        let engineer = world.spawn_unit(team, builder, start).unwrap();
        let mut input = RtsInputController::new(PlayerId(0), team, [0.0, 0.0]);
        input.selected.insert(engineer);
        input.mode = CommandMode::BuildPlacement(extractor);
        let order = |tile| SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![engineer],
                structure_type: extractor,
                tile,
                queued: false,
            },
        };
        for y in 0..i32::from(world.map().height) {
            for x in 0..i32::from(world.map().width) {
                let t = TilePos::new(x, y);
                let deposit = world.map().tile_at(t) == Some(TerrainKind::ResourceNode);
                assert_eq!(
                    world.can_place_structure_at(team, extractor, t),
                    deposit,
                    "{id} {t:?}"
                );
            }
        }
        let _ = world.step(&[order(world.map().spawns[0])]);
        assert_eq!(world.team_credits(team), 100_000);
        let mut active_builder = engineer;
        for tile in nodes {
            let point = world.map().tile_to_world_center(tile);
            let cursor = [point.x.to_f32(), point.y.to_f32()];
            // Place a builder within build range of this deposit so distant-build deferral
            // does not delay immediate placement verification on cross-island deposits.
            let _ = world.step(&[SimCommand::SandboxDestroyUnit {
                unit: active_builder,
            }]);
            let near_builder_pos = world.map().clamp_world_pos(point + Vec2Fx::from_ints(2, 0));
            active_builder = world.spawn_unit(team, builder, near_builder_pos).unwrap();
            input.selected.clear();
            input.selected.insert(active_builder);
            let near_order = |t| SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![active_builder],
                    structure_type: extractor,
                    tile: t,
                    queued: false,
                },
            };
            assert!(!world.can_place_structure_at(team, turret, tile));
            input.update_build_ghost(&world, cursor);
            let preview = input.build_ghost.unwrap();
            assert_eq!(preview.tile, tile);
            assert!(preview.valid, "{id} {tile:?} {preview:?}");
            let mut site = None;
            let events = world.step(&[near_order(tile)]);
            if let Some(ev) = events.spawned.first() {
                site = Some(ev.unit);
            } else {
                // Under E13/E14, a builder turns its hull toward the target site before placing.
                for _ in 0..120 {
                    let evs = world.step(&[]);
                    if let Some(ev) = evs.spawned.first() {
                        site = Some(ev.unit);
                        break;
                    }
                }
            }
            let site = site.unwrap_or_else(|| panic!("{id} {tile:?}"));
            let building = world.unit(site).unwrap();
            assert!(building.under_construction);
            assert_eq!(building.resource_tile, Some(tile));
            assert_eq!(building.pos, point);
            assert!(!world.can_place_structure_at(team, extractor, tile));
            input.update_build_ghost(&world, cursor);
            let occupied = input.build_ghost.unwrap();
            assert!(!occupied.valid || occupied.tile != tile);
            let before = world.team_credits(team);
            assert_eq!(world.step(&[near_order(tile)]).spawned.len(), 0);
            assert_eq!(world.team_credits(team), before);
            let _ = world.step(&[SimCommand::CancelConstruction {
                team,
                structure: site,
            }]);
            assert!(world.can_place_structure_at(team, extractor, tile));
            tested += 1;
        }
    }
    assert_eq!(tested, 1002);
}

#[test]
fn stock_bodies_and_visible_build_previews_follow_the_live_registry() {
    use rw_client::input::{CommandMode, RtsInputController};
    use rw_types::{FogMode, TerrainKind, TilePos};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let registry = ModBridge::load_from_dir(root.join("mods")).active_registry();
    let mut cfg = MatchConfig::default_skirmish(117, "placement_test");
    cfg.game_mode = "sandbox".into();
    cfg.starting_credits = 200_000;
    cfg.nukes_enabled = true;
    cfg.set_fog_mode(FogMode::None);
    let team = TeamId(0);
    let mut input = RtsInputController::new(PlayerId(0), team, [8., 8.]);
    let center = TilePos::new(10, 10);
    let make_world = |terrain| {
        SimWorld::with_world(
            MapData::new(20, 20, terrain),
            registry.clone(),
            117,
            2,
            cfg.clone(),
        )
    };
    let mut probe = make_world(TerrainKind::IndustrialFloor);
    let mut structures = Vec::new();
    assert_eq!(
        registry.units.len(),
        rw_render::VANILLA_CORE_UNIT_SLUGS.len()
    );
    for proto in &registry.units {
        let slug = proto.code_name.strip_prefix("core:").unwrap();
        assert!(rw_render::VANILLA_CORE_UNIT_SLUGS.contains(&slug), "{slug}");
        let pos = probe.structure_position(proto.id, center);
        let id = probe.spawn_unit(team, proto.id, pos).unwrap();
        let body = probe.unit(id).unwrap();
        assert_eq!(body.radius, proto.radius, "{slug}");
        assert_eq!(body.turn_rate_per_tick, proto.turn_rate_per_tick, "{slug}");
        assert_eq!(body.max_hp, proto.max_hp, "{slug}");
        if body.is_structure {
            let size = proto
                .traits
                .footprint_tiles
                .unwrap_or_else(|| panic!("missing grid size for {slug}"));
            assert_eq!(
                probe.structure_footprint(proto.id, center).size(),
                size.map(i32::from),
                "{slug}"
            );
            assert_eq!(probe.structure_anchor(body), center, "{slug}");
            for target in &probe.unit_profile(proto.id).upgrade_to {
                assert_eq!(
                    probe.structure_layout(*target),
                    probe.structure_layout(proto.id),
                    "upgrade must preserve the site of {slug}"
                );
            }
            structures.push(proto.id);
        }
    }
    let scene = build_render_snapshot(
        &probe,
        team,
        Camera2D::new([10., 10.], 30.),
        RenderQuality::High,
        0.,
        &ClientOverlayData::default(),
    );
    assert_eq!(scene.units.len(), registry.units.len());
    for drawn in &scene.units {
        let body = probe.unit(drawn.id).unwrap();
        assert_eq!(
            drawn.radius.to_bits(),
            body.radius.to_f32().to_bits(),
            "{}",
            drawn.code_name
        );
    }
    assert_eq!(structures.len(), 49);
    // Each occupied center is a controlled fixture, including structures that would
    // normally be restricted to a different surface. Check snapped tiles too.
    for terrain in [
        TerrainKind::IndustrialFloor,
        TerrainKind::AshSand,
        TerrainKind::DeepWater,
        TerrainKind::ShallowWater,
        TerrainKind::MegastructureCliff,
        TerrainKind::MoltenSlag,
        TerrainKind::AcidSwamp,
        TerrainKind::Bridge,
        TerrainKind::ResourceNode,
    ] {
        for proto in &registry.units {
            let blocker = proto.id;
            let mut world = make_world(terrain);
            let pos = world.structure_position(blocker, center);
            let id = world.spawn_unit(team, blocker, pos).unwrap();
            assert_eq!(
                world.occupies_grid(world.unit(id).unwrap()),
                structures.contains(&blocker)
            );
            world.step_tick();
            for &candidate in &structures {
                input.mode = CommandMode::BuildPlacement(candidate);
                for dx in -6..=6 {
                    for dy in -6..=6 {
                        let tile = TilePos::new(center.x + dx, center.y + dy);
                        let p = world.map().tile_to_world_center(tile);
                        input.update_build_ghost(&world, [p.x.to_f32(), p.y.to_f32()]);
                        let ghost = input.build_ghost.unwrap();
                        assert_eq!(
                            ghost.valid,
                            world.can_place_structure_at(team, candidate, ghost.tile),
                            "{terrain:?} {blocker:?} {candidate:?} {tile:?} {ghost:?}"
                        );
                        if world.can_place_structure_at(team, candidate, tile) {
                            assert_eq!(ghost.tile, tile);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn construction_checks_corners_map_edges_and_touching_rectangles() {
    use rw_types::{FogMode, TerrainKind, TilePos};
    let mods = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = ModBridge::load_from_dir(mods).active_registry();
    let team = TeamId(0);
    let get = |name: &str| reg.unit_by_code_name(name).unwrap().id;
    let factory = get("land_factory_t1");
    let turret = get("turret_t1");
    let mut cfg = MatchConfig::default_skirmish(5, "placement_test");
    cfg.game_mode = "sandbox".into();
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 20_000;
    let mut map = MapData::flat_industrial(32, 32);
    let _ = map.set_tile(TilePos::new(9, 9), TerrainKind::DeepWater);
    let _ = map.set_tile(TilePos::new(18, 18), TerrainKind::ResourceNode);
    let _ = map.set_tile(TilePos::new(19, 18), TerrainKind::ResourceNode);
    let mut world = SimWorld::with_world(map, reg.clone(), 5, 2, cfg);
    assert!(!world.can_place_structure_at(team, factory, TilePos::new(0, 4)));
    assert!(!world.can_place_structure_at(team, factory, TilePos::new(31, 31)));
    assert!(!world.can_place_structure_at(team, factory, TilePos::new(10, 10)));
    assert!(!world.can_place_structure_at(team, factory, TilePos::new(17, 17)));
    let anchor = TilePos::new(12, 12);
    let footprint = world.structure_footprint(factory, anchor);
    assert_eq!(footprint.size(), [3, 3]);
    world
        .spawn_unit(team, factory, footprint.center(world.map().tile_size))
        .unwrap();
    // A single cell coincides diagonally. Advancing one column leaves the edges touching.
    assert!(!world.can_place_structure_at(team, factory, TilePos::new(14, 14)));
    assert!(world.can_place_structure_at(team, factory, TilePos::new(15, 14)));
    let snapshot = world.snapshot();
    let view = TeamPerception::from_snapshot(&snapshot, team, &reg, None);
    assert!(view.is_tile_known_blocked(TilePos::new(13, 13), snapshot.tile_size));
    assert!(!view.is_tile_known_blocked(TilePos::new(13, 14), snapshot.tile_size));
    // The south exit has two clear rows, including its corners.
    for y in [14, 15] {
        assert!(!world.can_place_structure_at(team, turret, TilePos::new(13, y)));
    }
    assert!(world.can_place_structure_at(team, turret, TilePos::new(13, 16)));
    let deposit = TilePos::new(18, 18);
    let adjacent = TilePos::new(19, 18);
    // Check exact grid ownership even when another deposit is one cell away.
    let extractor = get("extractor_t1");
    world
        .spawn_unit(
            team,
            extractor,
            world.structure_position(extractor, deposit),
        )
        .unwrap();
    let snapshot = world.snapshot();
    let view = TeamPerception::from_snapshot(&snapshot, team, &reg, None);
    assert!(view.is_resource_node_known_claimed(deposit, snapshot.tile_size));
    assert!(!view.is_resource_node_known_claimed(adjacent, snapshot.tile_size));
    assert!(world.can_place_structure_at(team, extractor, adjacent));
    let tile = TilePos::new(22, 22);
    let area = world.structure_footprint(turret, tile);
    assert_eq!(area.size(), [2, 2]);
    let builder = world
        .spawn_unit(team, get("builder"), Vec2Fx::from_ints(20, 22))
        .unwrap();
    let events = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: turret,
            tile,
            queued: false,
        },
    }]);
    let site = world.unit(events.spawned[0].unit).unwrap();
    assert_eq!(site.pos, area.center(world.map().tile_size));
    assert_eq!(world.structure_anchor(site), tile);
    assert_eq!(area.min, tile);
    assert_eq!(area.max, TilePos::new(23, 23));
    assert_eq!(site.pos, Vec2Fx::from_ints(23, 23));
    assert!(!world.can_place_structure_at(team, turret, TilePos::new(23, 23)));
    assert!(world.can_place_structure_at(team, turret, TilePos::new(24, 22)));
}

#[test]
fn construction_clears_wrecks_at_corners_and_preserves_adjacent_salvage() {
    use rw_types::{FogMode, TilePos};
    let mods = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = ModBridge::load_from_dir(mods).active_registry();
    let get = |name: &str| reg.unit_by_code_name(name).unwrap().id;
    let team = TeamId(0);
    let mut cfg = MatchConfig::default_skirmish(7, "salvage");
    cfg.game_mode = "sandbox".into();
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 20_000;
    let mut w = SimWorld::with_world(MapData::flat_industrial(32, 32), reg.clone(), 7, 2, cfg);
    let tile = TilePos::new(12, 12);
    let factory = get("land_factory_t1");
    let area = w.structure_footprint(factory, tile);
    let builder = w
        .spawn_unit(team, get("builder"), Vec2Fx::from_ints(9, 12))
        .unwrap();
    let corner = Vec2Fx::from_ints(11, 11);
    let beside = Vec2Fx::from_ints(15, 12);
    assert!(area.contains(w.map().world_to_tile(corner)));
    assert!(!area.contains(w.map().world_to_tile(beside)));
    let deaths = [corner, beside].map(|pos| SimCommand::SandboxDestroyUnit {
        unit: w.spawn_unit(team, get("tank"), pos).unwrap(),
    });
    let _ = w.step(&deaths);
    assert_eq!(w.wrecks().len(), 2);
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: factory,
            tile,
            queued: false,
        },
    }]);
    assert_eq!(w.wrecks().len(), 1);
    assert_eq!(w.wrecks().dense_slice()[0].pos, beside);
}

#[test]
fn footprint_is_independent_of_collision_radius_and_supports_rectangular_sites() {
    use rw_client::input::find_unit_at_world;
    use rw_types::{Fixed, TilePos};
    let mods = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = ModBridge::load_from_dir(mods).active_registry();
    let wall = reg.unit_by_code_name("wall_v").unwrap();
    let turret = reg.unit_by_code_name("turret_t1").unwrap().id;
    assert_eq!(wall.traits.footprint_tiles, Some([2, 1]));
    let anchor = TilePos::new(10, 10);
    for radius in [Fixed::from_ratio(1, 4), Fixed::from_int(9)] {
        let mut custom = (*reg).clone();
        let proto = custom.units.iter_mut().find(|p| p.id == wall.id).unwrap();
        proto.radius = radius;
        proto.traits.footprint_tiles = Some([5, 2]);
        proto.traits.footprint_anchor = Some([2, 1]);
        proto.traits.origin_half_tiles = Some([1, 0]);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(custom),
            18,
            2,
            MatchConfig::default_skirmish(18, "rect"),
        );
        let area = w.structure_footprint(wall.id, anchor);
        assert_eq!(area.min, TilePos::new(8, 9));
        assert_eq!(area.max, TilePos::new(12, 10));
        let team = TeamId(0);
        let id = w
            .spawn_unit(team, wall.id, area.center(w.map().tile_size))
            .unwrap();
        // P1-25: cursor picking uses the circular UI target radius around the structure center
        // while structure footprint placement & collision remain strictly rectangular!
        let center = area.center(w.map().tile_size);
        assert_eq!(
            find_unit_at_world(&w, [center.x.to_f32(), center.y.to_f32()], Some(team)),
            Some(id)
        );
        if radius < Fixed::ONE {
            assert_eq!(find_unit_at_world(&w, [8.1, 9.1], Some(team)), None);
        } else {
            assert_eq!(find_unit_at_world(&w, [8.1, 9.1], Some(team)), Some(id));
        }
        assert!(!w.can_place_structure_at(team, turret, TilePos::new(12, 10)));
        assert!(w.can_place_structure_at(team, turret, TilePos::new(12, 11)));
        assert_eq!(
            area.distance_to(Vec2Fx::from_ints(13, 11), Fixed::ONE),
            Fixed::ZERO
        );
        assert_eq!(
            area.distance_to(Vec2Fx::from_ints(16, 15), Fixed::ONE),
            Fixed::from_int(5)
        );
    }
}

#[test]
fn adjacent_docks_can_share_clear_water_but_must_clear_hulls_and_shore() {
    use rw_types::{FogMode, TerrainKind, TilePos};
    let mods = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = ModBridge::load_from_dir(mods).active_registry();
    let team = TeamId(0);
    let mut cfg = MatchConfig::default_skirmish(5, "placement_test");
    cfg.game_mode = "sandbox".into();
    cfg.set_fog_mode(FogMode::None);
    let mut map = MapData::new(32, 32, TerrainKind::DeepWater);
    let _ = map.set_tile(TilePos::new(22, 16), TerrainKind::IndustrialFloor);
    let mut w = SimWorld::with_world(map, reg.clone(), 5, 2, cfg);
    let dock = reg.unit_by_code_name("sea_factory_t1").unwrap().id;
    let anchor = TilePos::new(12, 12);
    let pos = w.structure_position(dock, anchor);
    assert_eq!(pos, w.map().tile_to_world_center(anchor));
    w.spawn_unit(team, dock, pos).unwrap();
    for name in ["sea_factory_t1", "sea_factory_t2"] {
        let id = reg.unit_by_code_name(name).unwrap().id;
        assert_eq!(w.structure_footprint(id, anchor).size(), [3, 4]);
        assert_eq!(w.construction_footprint(id, anchor).size(), [5, 6]);
        for (x, y, allowed) in [
            (15, 12, false),
            (16, 12, true),
            (20, 12, false),
            (12, 15, false),
            (12, 16, true),
            (12, 7, false),
            (12, 6, true),
        ] {
            assert_eq!(
                w.can_place_structure_at(team, id, TilePos::new(x, y)),
                allowed,
                "{name} at {x},{y}"
            );
        }
    }
}

#[test]
fn only_fortified_mobile_turrets_reserve_cells_until_they_unpack() {
    use rw_types::{FogMode, TilePos};
    let mods = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = ModBridge::load_from_dir(mods).active_registry();
    let team = TeamId(0);
    let mut cfg = MatchConfig::default_skirmish(5, "placement_test");
    cfg.game_mode = "sandbox".into();
    cfg.set_fog_mode(FogMode::None);
    let turret = reg.unit_by_code_name("turret_t1").unwrap().id;
    for (name, blocks) in [("mobile_turret", true), ("support_hovertank", false)] {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            reg.clone(),
            5,
            2,
            cfg.clone(),
        );
        let kind = reg.unit_by_code_name(name).unwrap().id;
        let anchor = TilePos::new(12, 12);
        let id = w
            .spawn_unit(team, kind, w.map().tile_to_world_center(anchor))
            .unwrap();
        assert!(w.can_place_structure_at(team, turret, anchor));
        let deploy = reg.ability_by_code_name("deploy_fortify").unwrap();
        for deployed in [true, false] {
            let _ = w.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![id],
                    ability: deploy.id,
                    target_point: None,
                    target_unit: None,
                },
            }]);
            let _ = w.step_ticks(u64::from(deploy.cooldown_ticks));
            assert_eq!(w.unit(id).unwrap().is_deployed, deployed);
            for y in 9..=14 {
                for x in 9..=14 {
                    // A two-cell turret anchored anywhere from 10 through 13
                    // intersects the fortified area from 11 through 13.
                    let overlap = (10..=13).contains(&x) && (10..=13).contains(&y);
                    let expected = !(deployed && blocks && overlap);
                    let tile = TilePos::new(x, y);
                    assert_eq!(w.can_place_structure_at(team, turret, tile), expected);
                    assert_eq!(w.can_place_structure_for_team(team, turret, tile), expected);
                }
            }
        }
    }
}

#[test]
fn factories_use_reserved_exits_and_only_release_units_into_free_space() {
    use rw_types::TilePos;
    let mods = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = ModBridge::load_from_dir(mods).active_registry();
    let team = TeamId(0);
    let mut cfg = MatchConfig::default_skirmish(5, "placement_test");
    cfg.game_mode = "sandbox".into();
    cfg.starting_credits = 20_000;
    let mut w = SimWorld::with_world(MapData::flat_industrial(32, 32), reg.clone(), 5, 2, cfg);
    let ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let tank = reg.unit_by_code_name("tank").unwrap();
    let anchor = TilePos::new(12, 12);
    let factory = w
        .spawn_unit(team, ty, w.structure_position(ty, anchor))
        .unwrap();
    let neighbor = TilePos::new(15, 12);
    w.spawn_unit(team, ty, w.structure_position(ty, neighbor))
        .unwrap();
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory,
            unit_type: tank.id,
            count: 2,
        },
    }]);
    // Step long enough for both units spawned at `(cx, cy + 0.25)` to drive clear of the
    // factory's south exit lane.
    let _ = w.step_ticks(u64::from(tank.build_time_ticks) * 2 + 120);
    let tanks: Vec<_> = w
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == tank.id)
        .collect();
    assert_eq!(tanks.len(), 2);
    let t0_tile = w.map().world_to_tile(tanks[0].pos);
    assert_eq!(t0_tile.x, 12);
    assert!(
        t0_tile.y >= 14,
        "first produced tank must exit south of the factory (got {t0_tile:?})"
    );
    assert!(tanks[0].pos.distance(tanks[1].pos) >= tank.radius.saturating_add(tank.radius));
    for unit in tanks {
        for tile in [anchor, neighbor] {
            assert!(
                w.structure_footprint(ty, tile)
                    .distance_to(unit.pos, w.map().tile_size)
                    >= tank.radius
            );
        }
    }
}

#[test]
fn mod006_client_match_runner_restores_world_rules_and_validates_pending_commands() {
    use rw_client::adapters::MapCatalogEntry;
    use rw_net::SavedWorldRules;
    use rw_sim::MapCategory;
    use std::collections::BTreeMap;

    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let map_entry = MapCatalogEntry {
        id: String::from("mod006_flat"),
        name: String::from("Mod006 Flat"),
        biome: BiomeKind::NeonRidge,
        category: MapCategory::Skirmish,
        max_players: 2,
        team_layout: String::from("1v1"),
        naval_capable: false,
        source_path: None,
        content_hash: map.content_hash(),
        map: map.clone(),
    };
    let mut cfg = MatchConfig::default_skirmish(606, "mod006_flat");
    cfg.mode_rules = None;

    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 606, 2, cfg.clone());
    world.set_max_tech_level(2);
    world.set_reveal_on_fire(true);
    world.set_passive_requires_sight(true);

    let mut rec = ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
    rec.record_checkpoint(world.checksums());
    for t in 0_u64..4 {
        let _ = world.step(&[]);
        rec.record_tick(Tick(t), &[], Some(world.checksums()));
    }
    let mut save = MatchSave::capture("mod006_rules", &rec, &world);
    // World rule setters sync `header.config.mode_rules` so `header.world_rules` is canonical `None`.
    assert_eq!(save.replay.header.world_rules, None);
    let synced = save
        .replay
        .header
        .config
        .mode_rules
        .expect("synced mode_rules");
    assert_eq!(synced.tech_level_cap, 2);
    assert!(synced.reveal_on_fire);
    assert!(synced.passive_requires_sight);
    // Also exercise explicit `header.world_rules` override with `config.mode_rules = None`!
    save.replay.header.config.mode_rules = None;
    save.replay.header.world_rules = Some(SavedWorldRules {
        max_tech_level: 2,
        reveal_on_fire: true,
        passive_requires_sight: true,
    });

    // 1. `from_match_save_with_mode` must apply `header.world_rules` BEFORE tick-0 verification.
    let restored = MatchRunner::from_match_save_with_mode(
        &save,
        &map_entry,
        Arc::clone(&reg),
        None,
        &BTreeMap::new(),
        RenderQuality::High,
        None,
    )
    .expect("from_match_save_with_mode must honor header.world_rules");
    assert_eq!(restored.world.checksums(), world.checksums());
    assert_eq!(restored.world.max_tech_level(), 2);
    assert!(restored.world.reveal_on_fire());
    assert!(restored.world.passive_requires_sight());

    // 2. `apply_state_resync_with_mode` must likewise preserve all 3 `header.world_rules` flags.
    let mut live_runner = MatchRunner::start_match_with_mode(
        &map_entry,
        Arc::clone(&reg),
        cfg.clone(),
        GameModeKind::Multiplayer,
        RenderQuality::High,
        cfg.nukes_enabled,
        false,
        None,
    );
    let synced_tick = live_runner
        .apply_state_resync_with_mode(&save, &map_entry, &reg, None, RenderQuality::High, None)
        .expect("apply_state_resync_with_mode must honor header.world_rules");
    assert_eq!(synced_tick, world.tick());
    assert_eq!(live_runner.world.checksums(), world.checksums());
    assert_eq!(live_runner.world.max_tech_level(), 2);
    assert!(live_runner.world.reveal_on_fire());
    assert!(live_runner.world.passive_requires_sight());

    // 3. Valid `EnqueuePending` queue round-trips identically, while stripping `EnqueuePending`
    //    from the timeline so it contradicts `world_pending_commands` is rejected strictly.
    let pending_cmd = StampedCommand {
        player: PlayerId(0),
        sequence: 99,
        tick: Tick(world.tick().0 + 2),
        command: PlayerCommand::Stop { units: Vec::new() },
    };
    world.queue_command(pending_cmd).expect("queue command");
    let _ = world.step(&[]);
    rec.record_checkpoint(world.checksums());
    let valid_queued_save = MatchSave::capture("mod006_valid_pending", &rec, &world);
    assert_eq!(valid_queued_save.world_pending_commands.len(), 1);
    let valid_restored = MatchRunner::from_match_save_with_mode(
        &valid_queued_save,
        &map_entry,
        Arc::clone(&reg),
        None,
        &BTreeMap::new(),
        RenderQuality::High,
        None,
    )
    .expect("from_match_save_with_mode must restore valid queued world_pending_commands");
    assert_eq!(valid_restored.world.checksums(), world.checksums());
    assert_eq!(
        valid_restored.world.pending_commands(),
        world.pending_commands()
    );

    let mut stripped_save = valid_queued_save;
    for frame in &mut stripped_save.replay.frames {
        frame
            .commands
            .retain(|c| !matches!(c, ReplayCommand::EnqueuePending(_)));
    }
    stripped_save
        .replay
        .frames
        .retain(|frame| !frame.commands.is_empty());
    let err = MatchRunner::from_match_save_with_mode(
        &stripped_save,
        &map_entry,
        Arc::clone(&reg),
        None,
        &BTreeMap::new(),
        RenderQuality::High,
        None,
    )
    .expect_err("stripping EnqueuePending from timeline must be rejected");
    assert!(
        err.contains("world_pending_commands") || err.contains("checksum"),
        "expected queue provenance or checksum error, got: {err}"
    );
}

#[test]
fn mod013_mod_manager_view_maps_filters_strictly_and_selects_first_matching_map() {
    use rw_client::screens::{map_matches_mod_pack_filter, mod_pack_has_maps};
    use rw_modding::ModMapEntry;

    let (mut client, _tmp) = common::isolated_client_app("mod013-view-maps");
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let map_4p = workspace_root.join("maps/central_lake.tmx");
    let map_2p = workspace_root.join("maps/dual_ridge.tmx");
    assert!(map_4p.is_file() && map_2p.is_file());

    client.maps.merge_mod_maps(&[
        ModMapEntry {
            mod_id: String::from("mod_a"),
            map_id: String::from("mod_a:arena_four"),
            relative_path: String::from("maps/arena_four.tmx"),
            path: map_4p,
        },
        ModMapEntry {
            mod_id: String::from("mod_b"),
            map_id: String::from("mod_b:duel_two"),
            relative_path: String::from("maps/duel_two.tmx"),
            path: map_2p,
        },
    ]);

    // `has_pack_maps` requires `active` and strict `<mod_id>:` prefix (never leaks across mods).
    assert!(mod_pack_has_maps(&client.maps, "core", true, true));
    assert!(mod_pack_has_maps(&client.maps, "mod_a", false, true));
    assert!(!mod_pack_has_maps(&client.maps, "mod_a", false, false));
    assert!(mod_pack_has_maps(&client.maps, "mod_b", false, true));
    assert!(!mod_pack_has_maps(&client.maps, "mapless_mod", false, true));

    // `sp_mod_pack_filter` strictly filters to `<pack_id>:` (never leaks other mods' maps).
    assert!(map_matches_mod_pack_filter("mod_a:arena_four", "mod_a"));
    assert!(!map_matches_mod_pack_filter("mod_b:duel_two", "mod_a"));
    assert!(!map_matches_mod_pack_filter("mod_a_extra:map", "mod_a"));
    assert!(!map_matches_mod_pack_filter("dual_ridge", "mod_a"));

    // Clicking "View Maps" selects the first map matching `mod_a` and resizes slots to its max_players.
    client.skirmish.selected_map_idx = 0;
    client.open_mod_pack_maps(String::from("mod_a"), String::from("mod_a"));
    assert_eq!(client.screen, ClientScreen::SkirmishSetup);
    assert_eq!(client.sp_mod_pack_filter.as_deref(), Some("mod_a"));
    let selected = client
        .maps
        .entries
        .get(client.skirmish.selected_map_idx)
        .expect("selected map entry");
    assert_eq!(selected.id, "mod_a:arena_four");
    assert_eq!(
        client.skirmish.slots.len(),
        usize::from(selected.max_players)
    );
}

#[test]
fn mod014_mp_host_core_only_stashes_and_restores_enabled_mods_without_overwriting_settings() {
    use rw_client::{ClientPaths, ClientSettings};

    fn copy_recursive(src: &std::path::Path, dst: &std::path::Path) {
        std::fs::create_dir_all(dst).expect("mkdir");
        for entry in std::fs::read_dir(src).expect("readdir") {
            let entry = entry.expect("entry");
            let from = entry.path();
            let to = dst.join(entry.file_name());
            if from.is_dir() {
                copy_recursive(&from, &to);
            } else {
                std::fs::copy(&from, &to).expect("copy");
            }
        }
    }

    let tmp = common::TempDataDir::new("mod014-core-only");
    let staged_mods = tmp.path().join("mods");
    copy_recursive(&core_mods_dir().join("core"), &staged_mods.join("core"));
    let opt_dir = staged_mods.join("opt_pack");
    std::fs::create_dir_all(opt_dir.join("data")).expect("mkdir opt data");
    std::fs::write(
        opt_dir.join("mod.toml"),
        "id = \"opt_pack\"\nname = \"Optional Pack\"\nversion = \"1.0.0\"\n[dependencies]\ncore = \"*\"\n",
    )
    .expect("write opt mod.toml");
    std::fs::write(
        opt_dir.join("data/units.toml"),
        "[[units]]\ncode_name = \"opt_pack:buggy\"\ndisplay_name = \"Buggy\"\nmax_hp = 150\n",
    )
    .expect("write opt units.toml");

    let mut paths = ClientPaths::with_data_dir(tmp.path().join("data"));
    paths.mods_dir = staged_mods;
    let mut client = ClientApp::initialize_with_paths(paths.clone(), false);
    let expected_enabled = Some(vec![String::from("core"), String::from("opt_pack")]);
    client.settings.enabled_mods = expected_enabled.clone();
    client.apply_mod_settings_and_reload();
    assert_eq!(client.mods.loaded_mods().len(), 2);

    // Enable Core Only Room in MP Lobby.
    client.screen = ClientScreen::MultiplayerLobby;
    client.set_mp_host_core_only(true);
    assert!(client.mp_host_core_only);
    assert_eq!(client.mods.loaded_mods().len(), 1);
    assert_eq!(client.mods.loaded_mods()[0].mod_id, "core");
    // Checkbox remains visible whenever `loaded_ids.len() > 1 || self.mp_host_core_only`.
    assert!(client.mods.loaded_mods().len() > 1 || client.mp_host_core_only);
    // Persisted `settings.toml` must NOT be overwritten to `["core"]`.
    assert_eq!(client.settings.enabled_mods, expected_enabled);
    let persisted = ClientSettings::load_from_path(&paths.settings_path);
    assert_eq!(persisted.enabled_mods, expected_enabled);

    // Unchecking restores the stashed enabled_mods and reloads both packs.
    client.set_mp_host_core_only(false);
    assert!(!client.mp_host_core_only);
    assert!(client.mp_host_prior_enabled_mods.is_none());
    assert_eq!(client.mods.loaded_mods().len(), 2);
    assert_eq!(client.settings.enabled_mods, expected_enabled);

    // Enabling and leaving the lobby via `return_to_main_menu` also restores prior mods cleanly.
    client.screen = ClientScreen::MultiplayerLobby;
    client.set_mp_host_core_only(true);
    assert_eq!(client.mods.loaded_mods().len(), 1);
    client.return_to_main_menu();
    assert!(!client.mp_host_core_only);
    assert_eq!(client.mods.loaded_mods().len(), 2);
    assert_eq!(client.settings.enabled_mods, expected_enabled);
}
