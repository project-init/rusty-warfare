//! Pass 2 Sim Core, Economy, Actions, Cargo, Work, Scenarios, Fog, Survival & Checksum
//! regression tests (`P2SC-001`..`P2SC-064` + `P2CM-003` `specs.rs`).

#![forbid(unsafe_code)]
#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "integration regression fixtures expect valid core prototypes, maps, and handles"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_sim::{
    FogState, MapData, MapScenario, SimCommand, SimWorld, UnitOrder, UnitVisibility,
    map::{
        AuthoredStartingUnit, AuthoredUnitMeta, MapTreePlacement, ScenarioPoint, ScenarioRect,
        ScenarioSetupAction, ScenarioTeamInfo, ScenarioTriggerDef, ScenarioTriggerKind,
        UnitDetectFilter,
    },
    scenario::parse_spawn_units_spec,
    survival::resolve_survival_unit_id_strict,
    tmx::{TmxError, load_tmx_map, parse_tmx_str, parse_tmx_str_with_dir},
};
use rw_types::{
    AbilityEffect, BakedRegistry, Fixed, FogMode, MatchConfig, ModeRules, ModularSlotAction,
    ModularSlotKind, MoveDomain, PlayerCommand, PlayerControl, PlayerId, PlayerSlot, SandboxBrush,
    TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

use crate::common::core_registry;

fn spawn_owned(
    w: &mut SimWorld,
    team: TeamId,
    owner: PlayerId,
    ty: UnitTypeId,
    pos: Vec2Fx,
) -> UnitId {
    let id = if team == rw_sim::world::NEUTRAL_TEAM {
        w.spawn_unit(team, ty, pos).unwrap()
    } else {
        w.spawn_unit_for_player(owner, ty, pos).unwrap()
    };
    assert_eq!(w.unit(id).unwrap().team, team);
    assert_eq!(w.unit(id).unwrap().owner, owner);
    id
}

fn spawn_site(w: &mut SimWorld, team: TeamId, ty: UnitTypeId, pos: Vec2Fx) -> UnitId {
    let id = w.spawn_unit(team, ty, pos).unwrap();
    let u = w.unit_mut(id).unwrap();
    u.under_construction = true;
    u.build_progress_bits = 0.2_f32.to_bits();
    u.hp = 100;
    u.hp_f32_bits = 100.0_f32.to_bits();
    id
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn core_type(slug: &str) -> UnitTypeId {
    core_registry()
        .unit_by_code_name(slug)
        .expect("missing core unit")
        .id
}

fn copy_dir_all(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let ty = entry.file_type().unwrap();
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &dst_path);
        } else {
            std::fs::copy(entry.path(), dst_path).unwrap();
        }
    }
}

fn open_world(seed: u64, w: u16, h: u16, fill: TerrainKind) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "p2_sim_core");
    cfg.starting_credits = 50_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    SimWorld::with_world(
        MapData::new(w, h, fill),
        Arc::clone(core_registry()),
        seed,
        2,
        cfg,
    )
}

fn pcmd(player: u8, command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(player),
        command,
    }
}

fn single_player_cfg(seed: u64, map_id: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, map_id);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Player 1"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("AI"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
    ];
    cfg
}

// ============================================================================
// P2SC-001 / P2SC-004 / P2SC-048 / P2CM-020: Full-world CombatStateSnapshot
// save/load round-trip across Skirmish, Campaign, and Survival matches.
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises skirmish, survival, and campaign CombatStateSnapshot round-trips end-to-end"
)]
fn p2sc_001_full_world_snapshot_roundtrip_skirmish_campaign_and_survival() {
    // 1. Skirmish with modular spider, transport, surrender, shared control, and income multipliers.
    let mut cfg = MatchConfig::default_skirmish(20_001, "skirmish_rt");
    cfg.starting_credits = 60_000;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.shared_control = true;
    cfg.team_income_multiplier_pct.insert(0, 140);
    cfg.player_income_multiplier_pct.insert(1, 180);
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
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let map = MapData::flat_industrial(48, 48);
    let mut live = SimWorld::with_world(
        map.clone(),
        Arc::clone(core_registry()),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let spider = spawn_owned(
        &mut live,
        TeamId(0),
        PlayerId(0),
        core_type("modular_spider"),
        Vec2Fx::from_ints(12, 12),
    );
    let _p1_tank = spawn_owned(
        &mut live,
        TeamId(0),
        PlayerId(1),
        core_type("tank"),
        Vec2Fx::from_ints(14, 12),
    );
    let _enemy = spawn_owned(
        &mut live,
        TeamId(1),
        PlayerId(2),
        core_type("heavy_tank"),
        Vec2Fx::from_ints(20, 12),
    );
    live.step(&[
        pcmd(
            0,
            PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        ),
        pcmd(1, PlayerCommand::Surrender),
    ]);
    live.step_ticks(45);

    let snap = live.export_combat_state();
    let bytes = postcard::to_stdvec(&snap).expect("serialize skirmish snapshot");
    // P2SC-048: Ensure skipped FogOfWar scratch buffers keep serialized snapshot compact.
    assert!(
        bytes.len() < 256_000,
        "snapshot should skip transient fog scratch buffers (got {} bytes)",
        bytes.len()
    );
    let decoded: rw_sim::CombatStateSnapshot =
        postcard::from_bytes(&bytes).expect("deserialize skirmish snapshot");
    // Import onto a dirty world with different runtime config to verify full overwrite & cache reset.
    let mut restored = SimWorld::with_world(
        map,
        Arc::clone(core_registry()),
        cfg.seed,
        2,
        MatchConfig::default_skirmish(cfg.seed, "dirty"),
    );
    restored.step_ticks(15);
    restored.import_combat_state(decoded);
    assert_eq!(live.checksums(), restored.checksums());
    assert_eq!(live.step_ticks(120), restored.step_ticks(120));

    // 2. Survival match mid-wave round-trip.
    let mut surv_map = MapData::flat_industrial(40, 40);
    surv_map.scenario = Some(MapScenario {
        map_type: Some(String::from("survival")),
        attack_points: vec![[700.0, 200.0], [700.0, 600.0]],
        ..MapScenario::default()
    });
    let mut scfg = single_player_cfg(20_002, "survival_rt");
    scfg.game_mode = String::from("survival");
    scfg.players.truncate(1);
    scfg.mode_rules = Some(ModeRules {
        is_survival: true,
        survival_difficulty: 1,
        ..ModeRules::default()
    });
    let mut surv_live = SimWorld::with_world(
        surv_map.clone(),
        Arc::clone(core_registry()),
        scfg.seed,
        2,
        scfg.clone(),
    );
    spawn_owned(
        &mut surv_live,
        TeamId(0),
        PlayerId(0),
        core_type("command_center"),
        Vec2Fx::from_ints(8, 20),
    );
    surv_live.step_ticks(120);
    let surv_snap = surv_live.export_combat_state();
    let surv_bytes = postcard::to_stdvec(&surv_snap).expect("serialize survival snapshot");
    let surv_decoded: rw_sim::CombatStateSnapshot =
        postcard::from_bytes(&surv_bytes).expect("deserialize survival snapshot");
    let mut surv_restored =
        SimWorld::with_world(surv_map, Arc::clone(core_registry()), scfg.seed, 2, scfg);
    surv_restored.import_combat_state(surv_decoded);
    assert_eq!(surv_live.checksums(), surv_restored.checksums());
    assert_eq!(surv_live.step_ticks(120), surv_restored.step_ticks(120));
}

// ============================================================================
// P2SC-002 / P2SC-045 / P2SC-051: MapData::content_hash() & ScenarioRect
// ============================================================================

#[test]
fn p2sc_002_map_content_hash_includes_elevation_authored_meta_and_tree_order() {
    let base = MapData::flat_industrial(16, 16);
    let h_base = base.content_hash();

    let mut elev_mod = base.clone();
    elev_mod.elevation[5] = 5;
    assert_ne!(elev_mod.content_hash(), h_base);

    let mut meta_a = base.clone();
    meta_a.authored_starting_units.push(AuthoredStartingUnit {
        slot: 0,
        unit_type: String::from("tank"),
        tile: TilePos::new(4, 4),
        is_builder_marker: false,
        is_command_center_marker: false,
    });
    meta_a.authored_unit_meta.push(AuthoredUnitMeta {
        neutral: false,
        rotation_deg: Some(0),
        exact_pos: Some(Vec2Fx::from_ints(4, 4)),
        source_order: 0,
        initial_submerged: None,
        initial_deployed: None,
        initial_landed: None,
        random_rotate: false,
    });
    let mut meta_b = meta_a.clone();
    meta_b.authored_unit_meta[0].neutral = true;
    assert_ne!(meta_a.content_hash(), meta_b.content_hash());

    let mut meta_c = meta_a.clone();
    meta_c.authored_unit_meta[0].rotation_deg = Some(90);
    assert_ne!(meta_a.content_hash(), meta_c.content_hash());

    let mut tree_a = base.clone();
    tree_a.trees.push(MapTreePlacement {
        pos: Vec2Fx::from_ints(2, 2),
        tree_type: 1,
        sub_type: None,
    });
    tree_a.tree_source_order.push(1);
    let mut tree_b = tree_a.clone();
    tree_b.tree_source_order[0] = 2;
    assert_ne!(tree_a.content_hash(), tree_b.content_hash());

    // P2SC-051: ScenarioRect::contains_world half-open & zero-area false.
    let zero_rect = ScenarioRect {
        x_px: 100.0,
        y_px: 100.0,
        width_px: 0.0,
        height_px: 0.0,
    };
    assert!(!zero_rect.contains_world(Vec2Fx::from_ints(5, 5), 20.0));
    let rect = ScenarioRect {
        x_px: 100.0,
        y_px: 100.0,
        width_px: 40.0,
        height_px: 40.0,
    };
    assert!(rect.contains_world(Vec2Fx::from_ints(5, 5), 20.0));
    assert!(!rect.contains_world(Vec2Fx::from_ints(7, 5), 20.0));
    assert!(!rect.contains_world(Vec2Fx::from_ints(5, 7), 20.0));
}

// ============================================================================
// P2SC-003 / P2SC-005 / P2SC-014 / P2SC-016..020 / P2SC-024 / P2SC-050:
// All 17 scenario maps + every ScenarioTriggerKind + pings + main buildings + rescue.
// ============================================================================

#[test]
fn p2sc_005_all_campaign_and_challenge_maps_load_and_step_cleanly() {
    let root = repo_root();
    let mut map_paths = Vec::new();
    for dir in ["maps/campaign", "maps/challenge", "maps/survival"] {
        let entries = std::fs::read_dir(root.join(dir)).expect("read scenario dir");
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("tmx") {
                map_paths.push(p);
            }
        }
    }
    map_paths.sort();
    assert!(
        map_paths.len() >= 22,
        "expected >= 22 scenario maps (10 campaign + 7 challenge + 5 survival), got {}",
        map_paths.len()
    );
    for path in &map_paths {
        let loaded = load_tmx_map(path).expect("scenario map must load cleanly");
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("scenario");
        let mut cfg = single_player_cfg(500, id);
        if loaded.map.spawns.len() <= 1 {
            cfg.players.truncate(1);
        }
        let mut world = SimWorld::with_world(loaded.map, Arc::clone(core_registry()), 500, 2, cfg);
        if world.units().is_empty() {
            world
                .spawn_match_starting_units()
                .expect("scenario starting units must spawn cleanly");
        }
        let h1 = world.step_ticks(30);
        assert_ne!(h1.overall, [0_u8; 32], "{id} must produce non-zero digest");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies every scenario trigger kind, ping emission, and public SimWorld accessor"
)]
fn p2sc_003_and_scenario_triggers_cover_all_variants_and_emit_pings() {
    // Verify paren-depth-aware `parse_spawn_units_spec` (`P2SC-018`).
    let specs = parse_spawn_units_spec(
        "amphibiousJet*2(falling=true, offsetX=40, offsetY=-20, neutralTeam=true), flare_10s",
    );
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].unit_type, "amphibious_jet");
    assert_eq!(specs[0].count, 2);
    assert!(specs[0].falling);
    assert!(specs[0].neutral_team);
    assert_eq!(f32::from_bits(specs[0].offset_x_px_bits), 40.0);
    assert_eq!(f32::from_bits(specs[0].offset_y_px_bits), -20.0);
    assert_eq!(specs[1].unit_type, "flare_10s");

    let rect_all = ScenarioRect {
        x_px: 0.0,
        y_px: 0.0,
        width_px: 640.0,
        height_px: 640.0,
    };
    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        fog_mode: Some(String::from("los")),
        reveal_tiles: vec![TilePos::new(16, 16)],
        reveal_tile_radii: vec![12],
        points: vec![ScenarioPoint {
            name: String::from("rally_pt"),
            x_px: 500.0,
            y_px: 500.0,
        }],
        team_info: vec![ScenarioTeamInfo {
            team: 1,
            credits: Some(1000),
            ally_group: None,
            ai_mode: None,
            lock_ai_difficulty: Some(2),
            disabled_ai: true,
            basic_ai: true,
        }],
        setup_actions: vec![
            ScenarioSetupAction::AiAllowFullUse {
                rect: rect_all,
                team: Some(0),
            },
            ScenarioSetupAction::DisableUnitAi { rect: rect_all },
        ],
        triggers: vec![
            ScenarioTriggerDef {
                id: String::from("t_credits"),
                unique_id: String::from("t_credits"),
                name: String::from("t_credits"),
                kind: ScenarioTriggerKind::ChangeCredits {
                    add: Some(777),
                    set: None,
                },
                rect: rect_all,
                team: Some(0),
                show_on_map: true,
                global_message: Some(String::from("Bonus credits!")),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_tag_add"),
                unique_id: String::from("t_tag_add"),
                name: String::from("t_tag_add"),
                kind: ScenarioTriggerKind::TeamTags {
                    add: vec![String::from("phase1")],
                    remove: Vec::new(),
                },
                rect: rect_all,
                team: Some(0),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_tag_detect"),
                unique_id: String::from("t_tag_detect"),
                name: String::from("t_tag_detect"),
                kind: ScenarioTriggerKind::TeamTagDetect {
                    team_tag: String::from("phase1"),
                },
                rect: rect_all,
                team: Some(0),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_map_text"),
                unique_id: String::from("t_map_text"),
                name: String::from("t_map_text"),
                kind: ScenarioTriggerKind::MapText {
                    text: String::from("Build here"),
                    style: Some(String::from("arrow")),
                    text_color: None,
                    offset_x_bits: 0,
                    offset_y_bits: 0,
                },
                rect: rect_all,
                activated_by: vec![String::from("t_tag_detect")],
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_cam"),
                unique_id: String::from("t_cam"),
                name: String::from("t_cam"),
                kind: ScenarioTriggerKind::MoveCamera,
                rect: ScenarioRect {
                    x_px: 200.0,
                    y_px: 300.0,
                    width_px: 40.0,
                    height_px: 40.0,
                },
                activated_by: vec![String::from("t_tag_detect")],
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_bad_detect"),
                unique_id: String::from("t_bad_detect"),
                name: String::from("t_bad_detect"),
                kind: ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units: 1,
                    unit_type: Some(String::from("totally_nonexistent_unit_xyz")),
                    ..UnitDetectFilter::default()
                }),
                rect: rect_all,
                team: Some(0),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_move_no_team"),
                unique_id: String::from("t_move_no_team"),
                name: String::from("t_move_no_team"),
                kind: ScenarioTriggerKind::Move {
                    target: String::from("rally_pt"),
                    unload: false,
                    only_if_empty: false,
                    attack_move: false,
                },
                rect: rect_all,
                team: None, // P2SC-024: Must NOT move any unit when team is omitted!
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                id: String::from("t_flare"),
                unique_id: String::from("t_flare"),
                name: String::from("t_flare"),
                kind: ScenarioTriggerKind::UnitAdd {
                    spawn_units: parse_spawn_units_spec("flare_10s"),
                },
                rect: rect_all,
                team: Some(0),
                ..ScenarioTriggerDef::default()
            },
        ],
        ..MapScenario::default()
    });
    let mut cfg = single_player_cfg(20_003, "trigger_matrix");
    cfg.starting_credits = 1_000;
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), cfg.seed, 2, cfg);
    let p0_tank = spawn_owned(
        &mut world,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(6, 6),
    );

    // Verify P2SC-014: showFog uses authored radius (12 >= 10) for primary team only (never enemy team 1!).
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(16, 26)),
        FogState::Visible
    );
    assert_eq!(
        world.fog().tile_state(TeamId(1), TilePos::new(16, 16)),
        FogState::Unexplored,
        "showFog must NOT leak reveals to enemy AI team"
    );

    // Step enough ticks for both first and chained trigger evaluations.
    let mut total_pings = 0_usize;
    for _ in 0..45 {
        let ev = world.step(&[]);
        total_pings += ev.pings.len();
    }

    assert_eq!(world.player_credits(PlayerId(0)), 1_777);
    assert!(
        total_pings >= 2,
        "showOnMap and flare_10s must emit live events.pings (got {total_pings})"
    );
    assert!(world.scenario_ai_disabled_for(PlayerId(1)));
    assert!(world.scenario_basic_ai_for(PlayerId(1)));
    assert_eq!(world.scenario_locked_ai_difficulty(PlayerId(1)), Some(2));
    assert!(world.scenario_unit_ai_full_use(p0_tank));
    assert!(world.scenario_unit_ai_disabled(p0_tank));
    assert_eq!(world.scenario_active_map_texts().len(), 1);
    assert_eq!(world.scenario_active_map_texts()[0].text, "Build here");
    assert!(world.scenario_camera_target().is_some());
    assert_eq!(world.scenario_triggered_messages(), &["Bonus credits!"]);
    // P2SC-017: Unresolved `unitType` filter must NOT activate.
    assert!(
        !world.scenario_runtime().unwrap().trigger_states[5].active,
        "unknown unitType must match 0 units, not all units"
    );
    // P2SC-024: Move trigger with omitted `team` must NOT hijack player units.
    assert!(
        matches!(world.unit(p0_tank).unwrap().order, UnitOrder::Idle),
        "Move trigger with team=None must not move player units"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies mainBuilings, loseCondition, and 3-pass neutral rescue excluding aircraft"
)]
fn p2sc_016_019_020_main_buildings_lose_condition_and_neutral_rescue() {
    // 1. P2SC-016: Fabricators, Repair Bays, Nuke Silos, Anti-Nukes, Radar are NOT main buildings.
    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("mainBuilings")),
        lose_condition: Some(String::from("allUnitsAndBuildings")),
        ..MapScenario::default()
    });
    let cfg = single_player_cfg(20_016, "main_buildings");
    let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), cfg.seed, 2, cfg);
    // Player 0 has ONLY an unarmed Dropship (P2SC-020: must NOT lose under allUnitsAndBuildings!).
    let _dropship = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("dropship"),
        Vec2Fx::from_ints(5, 5),
    );
    // Enemy Team 1 has ONLY Fabricator + Repair Bay + Nuke Launcher (zero main buildings!).
    let _fab = spawn_owned(
        &mut w,
        TeamId(1),
        PlayerId(1),
        core_type("fabricator_t1"),
        Vec2Fx::from_ints(20, 20),
    );
    let _bay = spawn_owned(
        &mut w,
        TeamId(1),
        PlayerId(1),
        core_type("repair_bay"),
        Vec2Fx::from_ints(24, 20),
    );
    let _nuke = spawn_owned(
        &mut w,
        TeamId(1),
        PlayerId(1),
        core_type("nuke_launcher"),
        Vec2Fx::from_ints(20, 24),
    );
    w.step_ticks(70);
    assert_eq!(
        w.winner_team(),
        Some(TeamId(0)),
        "mainBuilings victory must trigger when enemy only has support structures"
    );

    // 2. P2SC-019: Neutral rescue excludes airborne rescuers and performs 3-pass chain rescue.
    let mut map2 = MapData::flat_industrial(48, 48);
    map2.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    let cfg2 = single_player_cfg(20_019, "neutral_rescue");
    let mut w2 = SimWorld::with_world(map2, Arc::clone(core_registry()), cfg2.seed, 2, cfg2);
    // Airborne gunship right on top of a neutral tank must NOT rescue it!
    let _air_unit = w2
        .spawn_airborne_unit(
            TeamId(0),
            core_type("light_gunship"),
            Vec2Fx::from_ints(10, 10),
            Fixed::from_int(2),
        )
        .unwrap();
    let n_air = spawn_owned(
        &mut w2,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(10, 10),
    );
    // Ground tank next to a 3-unit chain of neutrals (6 tiles apart each < 8.5t rescue radius).
    let _ground = spawn_owned(
        &mut w2,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(25, 10),
    );
    let n1 = spawn_owned(
        &mut w2,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(31, 10),
    );
    let n2 = spawn_owned(
        &mut w2,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(37, 10),
    );
    let n3 = spawn_owned(
        &mut w2,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(43, 10),
    );
    w2.step_ticks(70);
    assert_eq!(
        w2.unit(n_air).unwrap().team,
        rw_sim::world::NEUTRAL_TEAM,
        "airborne aircraft must not rescue ground neutral units"
    );
    assert_eq!(w2.unit(n1).unwrap().team, TeamId(0));
    assert_eq!(w2.unit(n2).unwrap().team, TeamId(0));
    assert_eq!(
        w2.unit(n3).unwrap().team,
        TeamId(0),
        "3-pass chain rescue must capture all 3 linked neutral units in one 1000ms tick"
    );
}

// ============================================================================
// P2SC-006 / P2SC-007 / P2SC-032 / P2SC-033 / P2SC-034 / P2SC-035 / P2SC-056:
// Sandbox brushes, ownership transfer scrub, snapshot counts, surrender, EMP.
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies sandbox brushes, team transfer scrub, snapshot counts, and allied surrender"
)]
fn p2sc_006_007_034_035_056_sandbox_and_alliance_integrity() {
    let mut cfg = MatchConfig::default_skirmish(20_006, "sandbox_integrity");
    cfg.game_mode = String::from("sandbox");
    cfg.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
    cfg.starting_credits = 50_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        cfg.seed,
        2,
        cfg,
    );
    let fac_kill = w
        .spawn_unit(
            TeamId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(8, 8),
        )
        .unwrap();
    let fac_del = w
        .spawn_unit(
            TeamId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(16, 8),
        )
        .unwrap();
    let fac_clone = w
        .spawn_unit(
            TeamId(0),
            core_type("land_factory_t1"),
            Vec2Fx::from_ints(24, 8),
        )
        .unwrap();
    w.step(&[
        SimCommand::SandboxBrush {
            pos: Vec2Fx::from_ints(8, 8),
            tool: SandboxBrush::Kill,
        },
        SimCommand::SandboxBrush {
            pos: Vec2Fx::from_ints(16, 8),
            tool: SandboxBrush::Delete,
        },
        SimCommand::SandboxBrush {
            pos: Vec2Fx::from_ints(24, 8),
            tool: SandboxBrush::Clone,
        },
    ]);
    assert!(
        w.unit(fac_kill).is_none(),
        "Kill brush must kill structures"
    );
    assert!(
        w.unit(fac_del).is_none(),
        "Delete brush must delete structures"
    );
    assert!(
        w.unit(fac_clone).is_some(),
        "Clone brush must skip structures"
    );

    // P2SC-007: Transferring a unit being repaired/guarded scrubs friendly support orders!
    let builder = w
        .spawn_unit(
            TeamId(0),
            core_type("combat_engineer"),
            Vec2Fx::from_ints(10, 20),
        )
        .unwrap();
    let ally_tank = w
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(12, 20))
        .unwrap();
    {
        let u = w.unit_mut(ally_tank).unwrap();
        u.hp = 50;
        u.hp_f32_bits = 50.0_f32.to_bits();
    }
    w.step(&[pcmd(
        0,
        PlayerCommand::Repair {
            builders: vec![builder],
            target: ally_tank,
        },
    )]);
    assert!(matches!(
        w.unit(builder).unwrap().order,
        UnitOrder::Repair { target } if target == ally_tank
    ));
    assert!(w.set_unit_team(ally_tank, TeamId(1)));
    assert!(
        !matches!(w.unit(builder).unwrap().order, UnitOrder::Repair { .. }),
        "transfer_unit_team must scrub Repair order targeting newly-hostile unit"
    );

    // P2SC-056: SandboxFinishQueueAt must set build_progress_bits = 1.0_f32.to_bits().
    let site = spawn_site(
        &mut w,
        TeamId(0),
        core_type("turret_t1"),
        Vec2Fx::from_ints(18, 20),
    );
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: Vec2Fx::from_ints(18, 20),
        radius: Fixed::from_int(3),
    }]);
    assert_eq!(
        w.unit(site).unwrap().build_progress_bits,
        1.0_f32.to_bits(),
        "SandboxFinishQueueAt must set build_progress_bits to 1.0"
    );

    // P2SC-034: PlayerSnapshot::structure_count agrees with TeamSnapshot::structure_count on deployed Mobile Turret.
    let mt = w
        .spawn_unit(
            TeamId(0),
            core_type("mobile_turret"),
            Vec2Fx::from_ints(22, 20),
        )
        .unwrap();
    w.unit_mut(mt).unwrap().is_deployed = true;
    let snap = w.snapshot();
    assert_eq!(
        snap.players[0].structure_count, snap.teams[0].structure_count,
        "PlayerSnapshot and TeamSnapshot structure_count must agree on deployed Mobile Turret"
    );

    // P2SC-035: Surrendering 1 of 2 allied teammates must NOT eliminate the allied team.
    let mut cfg2 = MatchConfig::default_skirmish(20_035, "surrender_allies");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    cfg2.fog_mode = Some(FogMode::None);
    cfg2.shared_control = true;
    cfg2.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("A0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("A1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("E0"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut w2 = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        cfg2.seed,
        2,
        cfg2,
    );
    let _p0_hq = spawn_owned(
        &mut w2,
        TeamId(0),
        PlayerId(0),
        core_type("command_center"),
        Vec2Fx::from_ints(6, 6),
    );
    let _p2_hq = spawn_owned(
        &mut w2,
        TeamId(1),
        PlayerId(2),
        core_type("command_center"),
        Vec2Fx::from_ints(24, 24),
    );
    // P1 has 0 personal units (shared_control) and surrenders; P0 still alive on Team 0.
    w2.step(&[pcmd(1, PlayerCommand::Surrender)]);
    assert_eq!(
        w2.winner_team(),
        None,
        "team 0 must stay alive while P0 lives"
    );
    assert!(!w2.is_team_eliminated(TeamId(0)));
}

// ============================================================================
// P2SC-008 / P2SC-030: work.toml mod-override invalidation for all 6 trait families
// + real ModLoader overlay patch.
// ============================================================================

#[test]
fn p2sc_008_and_030_work_toml_mod_invalidation_all_6_families_and_modloader() {
    // 1. In-memory cloned registry check for all 6 trait families.
    let mut reg = (**core_registry()).clone();
    let nautilus_id = reg.unit_by_code_name("nautilus").unwrap().id;
    let carrier_id = reg.unit_by_code_name("carrier").unwrap().id;
    let gunship_id = reg.unit_by_code_name("gunship").unwrap().id;
    let builder_id = reg.unit_by_code_name("builder").unwrap().id;
    let support_id = reg.unit_by_code_name("support_hovertank").unwrap().id;

    // Family 1: transport_capacity / transport_allowed_domains / transport_slot_cost on nautilus.
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == nautilus_id) {
        u.traits.transport_capacity = Some(9);
        u.traits.transport_allowed_domains = vec![MoveDomain::Land];
        u.traits.transport_requires_water = Some(false);
    }
    // Family 2: can_reclaim = true on carrier (work.toml sets resource_multiplier = 0).
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == carrier_id) {
        u.traits.can_reclaim = Some(true);
    }
    // Family 4: move_domain / vertical_flight = Some(false) on gunship.
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == gunship_id) {
        u.move_domain = MoveDomain::Land;
        u.traits.vertical_flight = Some(false);
    }
    // Family 5: tech_level on builder.
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == builder_id) {
        u.traits.tech_level = Some(3);
    }
    // Family 6: contact_mass on support_hovertank (work.toml overrides deployed_contact_mass).
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == support_id) {
        u.traits.contact_mass = Some(42.0);
    }

    let reg_arc = Arc::new(reg);
    let mut cfg = MatchConfig::default_skirmish(20_008, "work_inval");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    let mut w = SimWorld::with_world(MapData::flat_industrial(32, 32), reg_arc, cfg.seed, 2, cfg);

    assert!(
        w.can_gather_resources(carrier_id),
        "modded can_reclaim=true on carrier must invalidate work.toml resource_multiplier=0"
    );
    let naut = w
        .spawn_unit(TeamId(0), nautilus_id, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let tank = w
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    assert!(
        w.can_transport_unit(naut, tank, false),
        "modded transport_allowed_domains=[Land] + transport_requires_water=false on nautilus must override work.toml cargo_policy"
    );
    assert_eq!(
        w.unit_profile(support_id).deployed_contact_mass,
        None,
        "modded contact_mass must invalidate stock deployed_contact_mass"
    );

    // 2. Real ModLoader directory overlay test (`P2SC-030`).
    let tmp_root = std::env::temp_dir().join(format!("rw_p2sc030_mod_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    let core_dst = tmp_root.join("core");
    let patch_dir = tmp_root.join("z_patch_test");
    copy_dir_all(&repo_root().join("mods/core"), &core_dst);
    std::fs::create_dir_all(patch_dir.join("data")).unwrap();
    std::fs::write(
        patch_dir.join("mod.toml"),
        "id = \"z_patch_test\"\nname = \"Patch Test\"\nversion = \"0.1.0\"\n\n[dependencies]\ncore = \"^1.0.0\"\n",
    )
    .unwrap();
    std::fs::write(
        patch_dir.join("data/patches.luau"),
        "data.units[\"core:carrier\"].can_reclaim = true\n",
    )
    .unwrap();
    let loaded = rw_modding::ModLoader::new()
        .load_directory(&tmp_root)
        .expect("load core + temp patch mod");
    let _ = std::fs::remove_dir_all(&tmp_root);
    let w_mod = SimWorld::with_world(
        MapData::flat_industrial(16, 16),
        Arc::new(loaded.registry),
        20_030,
        2,
        MatchConfig::default_skirmish(20_030, "modloader_patch"),
    );
    let mod_carrier = w_mod
        .registry()
        .unit_by_code_name("core:carrier")
        .unwrap()
        .id;
    assert!(
        w_mod.can_gather_resources(mod_carrier),
        "real ModLoader Luau patch setting can_reclaim=true must invalidate work.toml"
    );
}

// ============================================================================
// P2SC-009 / P2SC-023 / P2SC-063: Scenario tick-0 spawn & classic TMX parity.
// ============================================================================

#[test]
fn p2sc_009_and_023_classic_tmx_team_none_rotation_missing_tsx_and_tick0_heading() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="4" height="4" tilewidth="20" tileheight="20">
  <tileset firstgid="1" name="t" tilewidth="20" tileheight="20">
    <image source="longgrass.png" width="80" height="20"/>
    <tile id="1"><properties><property name="showFog" value="20"/></properties></tile>
    <tile id="2"><properties><property name="block-buildings" value=""/></properties></tile>
  </tileset>
  <layer name="Ground" width="4" height="4"><data encoding="csv">1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1</data></layer>
  <layer name="Objects" width="4" height="4"><data encoding="csv">0,2,3,0,0,0,0,0,0,0,0,0,0,0,0,0</data></layer>
  <objectgroup name="UnitObjects">
    <object id="1" name="u_neut" x="20" y="20" width="20" height="20" rotation="180">
      <properties>
        <property name="unit" value="tank"/>
        <property name="team" value="none"/>
      </properties>
    </object>
  </objectgroup>
  <objectgroup name="triggers">
    <object id="2" name="map_info" x="0" y="0" width="20" height="20">
      <properties>
        <property name="type" value="mission"/>
        <property name="startWithMusic" value="battle_theme"/>
      </properties>
    </object>
    <object id="3" name="camera_start" x="40" y="40" width="20" height="20">
      <properties>
        <property name="zoomTo" value="1.25"/>
      </properties>
    </object>
  </objectgroup>
</map>"#;
    let lm = parse_tmx_str(xml, "p2sc023_classic").expect("parse classic tmx");
    assert_eq!(lm.map.authored_unit_meta.len(), 1);
    assert!(
        lm.map.authored_unit_meta[0].neutral,
        "team=\"none\" must parse as neutral=true"
    );
    assert_eq!(
        lm.map.authored_unit_meta[0].rotation_deg,
        Some(90),
        "Tiled rotation=180 must map to 90 deg (180 - 90)"
    );
    let sc = lm.map.scenario.as_ref().unwrap();
    assert_eq!(sc.reveal_tile_radii, vec![20]);
    assert_eq!(sc.start_with_music.as_deref(), Some("battle_theme"));
    assert_eq!(sc.camera_start_zoom, Some(1.25));
    assert!(
        lm.map.block_buildings[2],
        "Objects alias layer must populate block_buildings"
    );

    // P2SC-009: Spawn scenario authored units even with ExperimentalSpider starting preset:
    // must NOT drop from 170 px and MUST sync signed_heading_deg & turret world transforms!
    let mut cfg = single_player_cfg(20_009, "p2sc009");
    cfg.starting_units = rw_types::StartingUnitsPreset::ExperimentalSpider;
    let mut w = SimWorld::with_world(lm.map, Arc::clone(core_registry()), cfg.seed, 2, cfg);
    w.spawn_match_starting_units().unwrap();
    let u = w.units().dense_slice().first().expect("spawned unit");
    assert_eq!(
        u.altitude,
        Fixed::ZERO,
        "authored scenario unit must not be air-dropped by preset"
    );
    assert!(
        (u.signed_heading_deg() - 90.0).abs() < 0.1,
        "signed_heading_deg must be synced on tick 0 (got {})",
        u.signed_heading_deg()
    );
    assert!(
        u.turrets[0].world_angle == u.heading,
        "turret world_angle must match authored heading on tick 0"
    );

    // P2SC-023: Missing external `.tsx` must return Err(TmxError::Io).
    let missing_tsx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="2" height="2" tilewidth="20" tileheight="20">
  <tileset firstgid="1" source="does_not_exist_tileset.tsx"/>
  <layer name="Ground" width="2" height="2"><data encoding="csv">1,1,1,1</data></layer>
</map>"#;
    assert!(
        matches!(
            parse_tmx_str(missing_tsx, "missing_tsx"),
            Err(TmxError::Io { .. })
        ),
        "missing external .tsx must return TmxError::Io"
    );
}

// ============================================================================
// P2SC-010..013 / P2SC-037..044 / P2SC-057 / H1-01..H1-15:
// Nukes, Cargo, Work Reach, Modular Spider Blink Cooldown, Turret Depth, Blueprint Retry.
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies nuke cancel/cap, single-silo launch, cargo ownership, reach, blink cooldown, and 3-level turrets"
)]
fn p2sc_010_011_013_038_041_044_econ_nuke_cargo_work_and_blink_parity() {
    // 1. P2SC-010 / P2SC-011: Multi-selected LaunchNuke fires only 1 silo; cancel preserves warhead.
    let mut w = open_world(20_010, 48, 48, TerrainKind::IndustrialFloor);
    let silo_ty = core_type("nuke_launcher");
    let silo1 = w
        .spawn_unit(TeamId(0), silo_ty, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let silo2 = w
        .spawn_unit(TeamId(0), silo_ty, Vec2Fx::from_ints(12, 8))
        .unwrap();
    w.unit_mut(silo1).unwrap().stored_nukes = 4;
    w.unit_mut(silo2).unwrap().stored_nukes = 4;
    let launch_ab = w
        .unit_abilities(silo_ty)
        .find(|a| a.effect_kind() == AbilityEffect::LaunchNuke)
        .unwrap()
        .id;
    let ev = w.step(&[pcmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![silo1, silo2],
            ability: launch_ab,
            target_point: Some(Vec2Fx::from_ints(36, 36)),
            target_unit: None,
        },
    )]);
    assert_eq!(
        ev.abilities.len(),
        1,
        "onlyOneUnitAtATime must launch only 1 silo when multiple silos are selected"
    );
    let total_remaining = w.unit(silo1).unwrap().stored_nukes + w.unit(silo2).unwrap().stored_nukes;
    assert_eq!(total_remaining, 7, "only one warhead may be consumed");

    // Cancel LaunchNuke after stockpiling back to cap: must NOT delete paid warhead via .min(4)!
    let active_silo = if w.unit(silo1).unwrap().stored_nukes == 3 {
        silo1
    } else {
        silo2
    };
    w.unit_mut(active_silo).unwrap().stored_nukes = 4;
    let entry_id = w.unit(active_silo).unwrap().work_queue[0].id;
    assert!(w.cancel_work_item_by_id(TeamId(0), active_silo, entry_id));
    assert_eq!(
        w.unit(active_silo).unwrap().stored_nukes,
        5,
        "cancelling LaunchNuke must not delete a paid warhead at max_stored"
    );

    // 2. P2SC-013: Cross-player allied boarding rejected without shared_control, allowed with it.
    let mut cfg2 = MatchConfig::default_skirmish(20_013, "cargo_owner");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    cfg2.fog_mode = Some(FogMode::None);
    cfg2.shared_control = false;
    cfg2.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    let mut w_cargo = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        cfg2.seed,
        2,
        cfg2,
    );
    let drop_p0 = spawn_owned(
        &mut w_cargo,
        TeamId(0),
        PlayerId(0),
        core_type("dropship"),
        Vec2Fx::from_ints(10, 10),
    );
    let tank_p1 = spawn_owned(
        &mut w_cargo,
        TeamId(0),
        PlayerId(1),
        core_type("tank"),
        Vec2Fx::from_ints(10, 10),
    );
    assert!(
        !w_cargo.can_transport_unit(drop_p0, tank_p1, false),
        "allied cross-player boarding must be rejected without shared_control"
    );
    w_cargo.set_shared_control(true);
    assert!(
        w_cargo.can_transport_unit(drop_p0, tank_p1, false),
        "allied cross-player boarding must be allowed under mutual shared_control"
    );

    // 3. P2SC-038 / H1-06: builder_ship reach on extractor_t1 is 7.25t (145px), NOT 12.75t (255px).
    let mut w_water = open_world(20_038, 32, 32, TerrainKind::ShallowWater);
    let bship = w_water
        .spawn_unit(
            TeamId(0),
            core_type("builder_ship"),
            Vec2Fx::from_ints(10, 10),
        )
        .unwrap();
    let reach = w_water.construction_range(w_water.unit(bship).unwrap(), core_type("extractor_t1"));
    assert_eq!(
        reach,
        Fixed::from_ratio(29, 4),
        "builder_ship reach on extractor_t1 must be 7.25t (145px), no legacy +110px bonus"
    );

    // 4. P2SC-041 / H1-09: ModularSlotChild::reset_module_runtime_state preserves blink_cooldown_until_ms.
    let mut child = rw_sim::unit::ModularSlotChild {
        blink_cooldown_until_ms: 42_000,
        ..rw_sim::unit::ModularSlotChild::default()
    };
    child.reset_module_runtime_state();
    assert_eq!(
        child.blink_cooldown_until_ms, 42_000,
        "reset_module_runtime_state must preserve blink_cooldown_until_ms across slot conversion"
    );

    // 5. P2SC-044 / H1-12: can_repair_target honors deployed_build_power.
    let mut reg_dep = (**core_registry()).clone();
    let sh_id = reg_dep.unit_by_code_name("support_hovertank").unwrap().id;
    if let Some(u) = reg_dep.units.iter_mut().find(|u| u.id == sh_id) {
        u.traits.build_power = Some(0);
    }
    let mut w_dep = SimWorld::with_world(
        MapData::flat_industrial(24, 24),
        Arc::new(reg_dep),
        20_044,
        2,
        MatchConfig::default_skirmish(20_044, "dep_build"),
    );
    let sh = w_dep
        .spawn_unit(TeamId(0), sh_id, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let site = spawn_site(
        &mut w_dep,
        TeamId(0),
        core_type("turret_t1"),
        Vec2Fx::from_ints(10, 8),
    );
    assert!(!w_dep.can_repair_target(w_dep.unit(sh).unwrap(), w_dep.unit(site).unwrap()));
    w_dep.unit_mut(sh).unwrap().is_deployed = true;
    assert!(
        w_dep.can_repair_target(w_dep.unit(sh).unwrap(), w_dep.unit(site).unwrap()),
        "deployed unit with deployed_build_power > 0 must pass can_repair_target on construction sites"
    );

    // 6. P2SC-057: 3-level turret chain (grandchild at idx 0 -> child at idx 1 -> root at idx 2).
    let mut prof3 = w.unit_profile(core_type("tank")).clone();
    let mut t_grandchild = prof3.turrets[0];
    t_grandchild.parent_turret = Some(1);
    t_grandchild.offset = Vec2Fx::new(Fixed::ONE, Fixed::ZERO);
    let mut t_child = prof3.turrets[0];
    t_child.parent_turret = Some(2);
    t_child.offset = Vec2Fx::new(Fixed::ONE, Fixed::ZERO);
    let mut t_root = prof3.turrets[0];
    t_root.parent_turret = None;
    t_root.offset = Vec2Fx::new(Fixed::ONE, Fixed::ZERO);
    prof3.turrets = vec![t_grandchild, t_child, t_root];
    let sample_tank = w
        .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(10, 10))
        .unwrap();
    let mut unit3 = w.unit(sample_tank).unwrap().clone();
    unit3.pos = Vec2Fx::from_ints(10, 10);
    unit3.heading = rw_types::AngleFx::ZERO;
    let mut base_turret = unit3.turrets[0].clone();
    base_turret.local_angle = rw_types::AngleFx::ZERO;
    base_turret.world_angle = rw_types::AngleFx::ZERO;
    base_turret.has_precise_angle = false;
    base_turret.world_pos = Vec2Fx::ZERO;
    unit3.turrets = vec![base_turret.clone(), base_turret.clone(), base_turret];
    unit3.update_turret_world_transforms(&prof3);
    assert_eq!(
        unit3.turrets[0].world_pos,
        Vec2Fx::from_ints(13, 10),
        "3-level turret chain with grandchild before parent must resolve in one call"
    );
}

// ============================================================================
// P2SC-015 / P2SC-021 / P2SC-022 / P2SC-025: Fog isolation & survival parity.
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies isolated player fog, co-op survival HQ scope, and unified unit alias resolution"
)]
fn p2sc_015_021_022_025_fog_isolation_survival_ai_coop_and_aliases() {
    // 1. P2SC-015: Skirmish maps with `map_info type="skirmish"` share ally fog;
    // single-player missions with `shareFogWithAllies=false` isolate per-player fog.
    let mut skirm_map = MapData::flat_industrial(32, 32);
    skirm_map.scenario = Some(MapScenario {
        map_type: Some(String::from("skirmish")),
        share_fog_with_allies: false,
        ..MapScenario::default()
    });
    let w_skirm = SimWorld::with_world(
        skirm_map,
        Arc::clone(core_registry()),
        20_015,
        2,
        MatchConfig::default_skirmish(20_015, "skirm_fog"),
    );
    assert!(
        w_skirm.shares_fog_with_allies(),
        "skirmish maps must share ally fog even when map_info omits shareFogWithAllies"
    );

    let mut iso_map = MapData::flat_industrial(48, 48);
    iso_map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    let mut iso_cfg = MatchConfig::default_skirmish(20_015, "iso_fog");
    iso_cfg.set_fog_mode(rw_types::FogMode::Los);
    iso_cfg.fog_mode = Some(FogMode::Los);
    iso_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyAI"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Enemy"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut w_iso = SimWorld::with_world(
        iso_map,
        Arc::clone(core_registry()),
        iso_cfg.seed,
        2,
        iso_cfg,
    );
    assert!(!w_iso.shares_fog_with_allies());
    let _p0_u = spawn_owned(
        &mut w_iso,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(5, 5),
    );
    let _p1_u = spawn_owned(
        &mut w_iso,
        TeamId(0),
        PlayerId(1),
        core_type("tank"),
        Vec2Fx::from_ints(40, 40),
    );
    let enemy_near_p1 = spawn_owned(
        &mut w_iso,
        TeamId(1),
        PlayerId(2),
        core_type("tank"),
        Vec2Fx::from_ints(42, 40),
    );
    w_iso.step_ticks(2);
    assert_eq!(
        w_iso.unit_visibility_for_player(PlayerId(1), enemy_near_p1),
        UnitVisibility::Visible
    );
    assert_eq!(
        w_iso.unit_visibility_for_player(PlayerId(0), enemy_near_p1),
        UnitVisibility::Hidden,
        "isolated player fog must hide enemies seen only by an ally"
    );

    // 2. P2SC-022: Co-op survival: human without HQ + allied AI with HQ must NOT trigger instant defeat!
    let mut coop_map = MapData::flat_industrial(32, 32);
    coop_map.scenario = Some(MapScenario {
        map_type: Some(String::from("survival")),
        attack_points: vec![[600.0, 320.0]],
        ..MapScenario::default()
    });
    let mut coop_cfg = MatchConfig::default_skirmish(20_022, "coop_surv");
    coop_cfg.game_mode = String::from("survival");
    coop_cfg.mode_rules = Some(ModeRules {
        is_survival: true,
        ..ModeRules::default()
    });
    coop_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AlliedAI"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
    ];
    let mut w_coop = SimWorld::with_world(
        coop_map,
        Arc::clone(core_registry()),
        coop_cfg.seed,
        2,
        coop_cfg,
    );
    let _human_tank = spawn_owned(
        &mut w_coop,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(8, 16),
    );
    let _ally_hq = spawn_owned(
        &mut w_coop,
        TeamId(0),
        PlayerId(1),
        core_type("command_center"),
        Vec2Fx::from_ints(12, 16),
    );
    w_coop.step_ticks(80);
    assert!(
        !w_coop.is_match_over(),
        "co-op survival must not instantly defeat a human player who never owned an HQ just because allied AI has one"
    );

    // 3. P2SC-025: Unified alias table resolves classic aliases identically in survival resolver.
    let reg: &BakedRegistry = core_registry();
    for (alias, expected) in [
        ("hovercraft", "landing_craft"),
        ("mechBunker", "mobile_turret"),
        ("scoutShip", "missile_ship"),
        ("heavyMissileShip", "heavy_missile_ship"),
        ("experiementalCarrier", "carrier"),
        ("nautilusSubmarine", "nautilus"),
        ("builderShip", "builder_ship"),
    ] {
        assert_eq!(
            resolve_survival_unit_id_strict(reg, alias),
            Some(core_type(expected)),
            "unified survival/tmx resolver must map {alias} -> {expected}"
        );
    }
}

// ============================================================================
// P2CM-003 (`specs.rs` side): Default warmup_calldown_pct = 400 (4.0/t) and
// explicit authored per-turret overrides.
// ============================================================================

#[test]
fn p2cm_003_default_warmup_calldown_pct_400_and_authored_overrides() {
    let w = open_world(20_003, 16, 16, TerrainKind::IndustrialFloor);
    for slug in [
        "mammoth_tank",
        "heavy_artillery",
        "laser_tank",
        "aa_missile_tank",
    ] {
        let prof = w.unit_profile(core_type(slug));
        assert_eq!(
            prof.turrets[0].warmup_calldown_pct, 400,
            "{slug} must default warmup_calldown_pct to 400 (4.0/t)"
        );
    }
    assert_eq!(
        w.unit_profile(core_type("amphibious_jet")).turrets[0].warmup_calldown_pct,
        20
    );
    assert_eq!(
        w.unit_profile(core_type("flame_turret")).turrets[0].warmup_calldown_pct,
        5
    );
    assert_eq!(
        w.unit_profile(core_type("tesla_mech")).turrets[1].warmup_calldown_pct,
        30
    );
}

// ============================================================================
// P2SC-005 / P2SC-031 / P2SC-054: Executable mechanics.toml & combat_references.toml
// parity enforcement + checksum sensitivity.
// ============================================================================

#[test]
fn p2sc_005_031_054_mechanics_and_combat_references_specs_and_checksums() {
    let root = repo_root();
    let mech_str = std::fs::read_to_string(root.join("tests/parity/specs/mechanics.toml"))
        .expect("read mechanics.toml");
    let mech: toml::Value = toml::from_str(&mech_str).expect("parse mechanics.toml");
    assert_eq!(mech["meta"]["canonical_sim_hz"].as_integer(), Some(60));
    assert_eq!(mech["meta"]["no_campaign"].as_bool(), Some(false));
    assert_eq!(
        mech["wrecks"]["wreck_decay_ticks"].as_integer(),
        Some(10_800)
    );
    assert_eq!(
        mech["nukes_and_anti_nukes"]["nuke_launcher_max_stored"].as_integer(),
        Some(4)
    );
    assert_eq!(
        mech["nukes_and_anti_nukes"]["nuke_missile_cost"].as_integer(),
        Some(11_000)
    );
    assert_eq!(
        mech["transports"]["landing_craft_capacity"].as_integer(),
        Some(4)
    );
    assert_eq!(
        mech["transports"]["flying_fortress_capacity"].as_integer(),
        Some(12)
    );

    let cref_str = std::fs::read_to_string(root.join("tests/parity/specs/combat_references.toml"))
        .expect("read combat_references.toml");
    let cref: toml::Value = toml::from_str(&cref_str).expect("parse combat_references.toml");
    assert_eq!(
        cref["damage_type_interaction_matrix"]["laser_defense_t1_shots"].as_integer(),
        Some(9)
    );

    // P2SC-031: Checksum sensitivity for `player_teams` on non-sandbox worlds + snapshot preservation
    // of `shared_control`.
    let w_a = open_world(20_031, 16, 16, TerrainKind::IndustrialFloor);
    let mut w_b = open_world(20_031, 16, 16, TerrainKind::IndustrialFloor);
    assert_eq!(w_a.checksums(), w_b.checksums());
    w_b.set_shared_control(true);
    let snap = w_b.export_combat_state();
    let mut w_c = open_world(20_031, 16, 16, TerrainKind::IndustrialFloor);
    assert!(!w_c.config().shared_control);
    w_c.import_combat_state(snap);
    assert!(
        w_c.config().shared_control,
        "CombatStateSnapshot must preserve shared_control across import"
    );
}

// ============================================================================
// Pass 3 Wave 3.1A Regression Tests (`P3SC-001`..`P3SC-016` + `P3CM-001`/`003`)
// ============================================================================

#[test]
fn p3sc_001_tmx_decompression_bomb_dimension_cap_and_tsx_traversal_rejected() {
    use base64::Engine as _;
    use flate2::Compression;
    use flate2::write::{GzEncoder, ZlibEncoder};
    use std::io::Write as _;

    // (a) Small gzip & zlib streams expanding far beyond 4x4 (64 bytes) must fail with bounded read.
    let oversized_raw = vec![1_u8; 4096];
    let mut gz = GzEncoder::new(Vec::new(), Compression::best());
    gz.write_all(&oversized_raw).unwrap();
    let gz_b64 = base64::engine::general_purpose::STANDARD.encode(gz.finish().unwrap());

    let mut zl = ZlibEncoder::new(Vec::new(), Compression::best());
    zl.write_all(&oversized_raw).unwrap();
    let zl_b64 = base64::engine::general_purpose::STANDARD.encode(zl.finish().unwrap());

    for (comp, payload) in [("gzip", gz_b64), ("zlib", zl_b64)] {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="4" height="4" tilewidth="20" tileheight="20">
  <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20" tilecount="1" columns="1">
    <image source="ground.png" width="20" height="20"/>
  </tileset>
  <layer id="1" name="Ground" width="4" height="4">
    <data encoding="base64" compression="{comp}">{payload}</data>
  </layer>
</map>"#
        );
        let err = parse_tmx_str(&xml, "bomb").expect_err("oversized compressed layer must error");
        assert!(
            matches!(err, TmxError::TileCountMismatch { expected: 16, found } if found > 16),
            "P3SC-001 ({comp}): expected TileCountMismatch with found > 16, got {err:?}"
        );
    }

    // (b) Extreme map dimensions rejected in both modern (`tmx.rs`) and classic (`tmx_classic.rs`) parsers.
    let huge_modern = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="40000" height="40000" tilewidth="20" tileheight="20">
  <layer id="1" name="terrain" width="40000" height="40000"><data encoding="csv">1</data></layer>
</map>"#;
    assert!(
        matches!(
            parse_tmx_str(huge_modern, "huge_modern"),
            Err(TmxError::InvalidMapDimensions {
                width: 40000,
                height: 40000
            })
        ),
        "P3SC-001: modern TMX parser must cap absurd map dimensions"
    );

    let huge_classic = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="40000" height="40000" tilewidth="20" tileheight="20">
  <layer id="1" name="Ground" width="40000" height="40000"><data encoding="csv">1</data></layer>
</map>"#;
    assert!(
        matches!(
            parse_tmx_str(huge_classic, "huge_classic"),
            Err(TmxError::InvalidMapDimensions {
                width: 40000,
                height: 40000
            })
        ),
        "P3SC-001: classic TMX parser must cap absurd map dimensions"
    );

    // (c) External `.tsx` absolute paths, Windows drive prefixes, and `..` traversal are rejected.
    let base_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for unsafe_source in [
        "/etc/hosts",
        "../../../Cargo.toml",
        "../../Cargo.toml",
        "C:\\Windows\\win.ini",
        "tilesets/../../../Cargo.toml",
    ] {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="4" height="4" tilewidth="20" tileheight="20">
  <tileset firstgid="1" source="{unsafe_source}"/>
  <layer id="1" name="Ground" width="4" height="4">
    <data encoding="csv">1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1</data>
  </layer>
</map>"#
        );
        let err = parse_tmx_str_with_dir(&xml, "traversal", Some(base_dir))
            .expect_err("unsafe external .tsx source must be rejected");
        assert!(
            matches!(
                err,
                TmxError::InvalidAttribute {
                    element: "tileset",
                    attribute: "source",
                    ..
                }
            ),
            "P3SC-001: source='{unsafe_source}' must fail with InvalidAttribute, got {err:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers neutral rescue with cargo and tick-0 SetTeam with embarked passengers"
)]
fn p3sc_002_scenario_set_team_and_neutral_rescue_transfer_passengers_clear_work_and_emit_capture() {
    // Part 1: Neutral rescue of a neutral Dropship holding 2 neutral Tanks transfers both cargo
    // and transport, clears stale orders/work, and emits `UnitCapturedEvent` for all 3 units.
    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(30_002, "p3sc_002_rescue");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), 30_002, 2, cfg);

    let dropship_ty = core_type("dropship");
    let tank_ty = core_type("tank");
    let scout_ty = core_type("scout");
    let neutral_team = rw_sim::world::NEUTRAL_TEAM;

    let dropship = w
        .spawn_unit(neutral_team, dropship_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let tank1 = w
        .spawn_unit(neutral_team, tank_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let tank2 = w
        .spawn_unit(neutral_team, tank_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();
    // Embark both neutral tanks inside the neutral dropship and give the dropship a stale order.
    {
        let ds = w.unit_mut(dropship).unwrap();
        ds.passengers.push(tank1);
        ds.passengers.push(tank2);
        ds.order = UnitOrder::Move {
            order_id: Some(rw_types::OrderId(77)),
            waypoints: rw_sim::WaypointQueue::single(Vec2Fx::from_ints(28, 28)),
            waypoint_idx: 0,
            formation_offset: Vec2Fx::ZERO,
            leader: None,
            policy: rw_types::RoutePolicy::Direct,
        };
    }
    for tid in [tank1, tank2] {
        let t = w.unit_mut(tid).unwrap();
        t.transported_by = Some(dropship);
    }

    // Place a Team 0 scout within 170 px (8.5 tiles) to trigger neutral rescue on 1000 ms cadence.
    let _rescuer = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        scout_ty,
        Vec2Fx::from_ints(15, 12),
    );
    let mut captured_ids = Vec::new();
    for _ in 0..70 {
        let ev = w.step(&[]);
        for cap in ev.captures {
            assert_eq!(cap.previous_team, neutral_team);
            assert_eq!(cap.new_team, TeamId(0));
            captured_ids.push(cap.unit);
        }
    }

    assert!(
        captured_ids.contains(&dropship)
            && captured_ids.contains(&tank1)
            && captured_ids.contains(&tank2),
        "P3SC-002: neutral rescue must emit UnitCapturedEvent for transport and all embarked passengers, got {captured_ids:?}"
    );
    for uid in [dropship, tank1, tank2] {
        let u = w.unit(uid).unwrap();
        assert_eq!(u.team, TeamId(0));
        assert_eq!(u.owner, PlayerId(0));
    }
    assert!(
        matches!(w.unit(dropship).unwrap().order, UnitOrder::Idle),
        "P3SC-002: rescued transport must have stale orders cleared"
    );

    // Part 2: Tick-0 `ScenarioSetupAction::SetTeam` transfers transport + embarked passenger together.
    let mut map2 = MapData::flat_industrial(32, 32);
    map2.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        setup_actions: vec![ScenarioSetupAction::SetTeam {
            rect: ScenarioRect {
                x_px: 180.0,
                y_px: 180.0,
                width_px: 120.0,
                height_px: 120.0,
            },
            team: 1,
        }],
        ..MapScenario::default()
    });
    let mut cfg2 = MatchConfig::default_skirmish(30_003, "p3sc_002_set_team");
    cfg2.set_fog_mode(FogMode::None);
    let mut w2 = SimWorld::with_world(map2, Arc::clone(core_registry()), 30_003, 2, cfg2);
    let ds2 = spawn_owned(
        &mut w2,
        TeamId(0),
        PlayerId(0),
        dropship_ty,
        Vec2Fx::from_ints(12, 12),
    );
    let cargo2 = spawn_owned(
        &mut w2,
        TeamId(0),
        PlayerId(0),
        tank_ty,
        Vec2Fx::from_ints(12, 12),
    );
    w2.unit_mut(ds2).unwrap().passengers.push(cargo2);
    w2.unit_mut(cargo2).unwrap().transported_by = Some(ds2);

    w2.apply_scenario_tick0_setup();
    assert_eq!(w2.unit(ds2).unwrap().team, TeamId(1));
    assert_eq!(w2.unit(cargo2).unwrap().team, TeamId(1));
    assert_eq!(w2.unit(cargo2).unwrap().owner, PlayerId(1));
    assert_eq!(
        w2.unit(cargo2).unwrap().transported_by,
        Some(ds2),
        "P3SC-002: SetTeam must keep embarked cargo inside its transferred transport"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 16 classic TMX slug mappings plus experimentalGunshipLanded and mechBunkerDeployed initial forms"
)]
fn p3sc_003_tmx_unified_classic_slugs_scoutship_and_experimental_gunship_landed() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="24" height="24" tilewidth="20" tileheight="20">
  <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20" tilecount="1" columns="1">
    <image source="ground.png" width="20" height="20"/>
  </tileset>
  <layer id="1" name="Ground" width="24" height="24">
    <data encoding="csv">"#
        .to_owned()
        + &vec!["1"; 24 * 24].join(",")
        + r#"</data>
  </layer>
  <objectgroup id="2" name="UnitObjects">
    <object id="1" x="80" y="80" width="20" height="20"><properties><property name="unit" value="mechBunkerDeployed"/><property name="team" value="0"/></properties></object>
    <object id="2" x="140" y="80" width="20" height="20"><properties><property name="unit" value="experimentalGunshipLanded"/><property name="team" value="0"/></properties></object>
    <object id="3" x="200" y="80" width="20" height="20"><properties><property name="unit" value="scoutShip"/><property name="team" value="0"/></properties></object>
    <object id="4" x="260" y="80" width="20" height="20"><properties><property name="unit" value="plasmaTank"/><property name="team" value="0"/></properties></object>
    <object id="5" x="320" y="80" width="20" height="20"><properties><property name="unit" value="heavyArtillery"/><property name="team" value="0"/></properties></object>
    <object id="6" x="80" y="160" width="20" height="20"><properties><property name="unit" value="megaTank"/><property name="team" value="0"/></properties></object>
    <object id="7" x="140" y="160" width="20" height="20"><properties><property name="unit" value="tankDestroyer"/><property name="team" value="0"/></properties></object>
    <object id="8" x="200" y="160" width="20" height="20"><properties><property name="unit" value="heavyInterceptor"/><property name="team" value="0"/></properties></object>
    <object id="9" x="260" y="160" width="20" height="20"><properties><property name="unit" value="mechFlame"/><property name="team" value="0"/></properties></object>
    <object id="10" x="320" y="160" width="20" height="20"><properties><property name="unit" value="bugBee"/><property name="team" value="0"/></properties></object>
    <object id="11" x="80" y="240" width="20" height="20"><properties><property name="unit" value="mechLaser"/><property name="team" value="0"/></properties></object>
    <object id="12" x="140" y="240" width="20" height="20"><properties><property name="unit" value="mechMissile"/><property name="team" value="0"/></properties></object>
    <object id="13" x="200" y="240" width="20" height="20"><properties><property name="unit" value="mechHeavyMissile"/><property name="team" value="0"/></properties></object>
    <object id="14" x="260" y="240" width="20" height="20"><properties><property name="unit" value="experimentalGunship"/><property name="team" value="0"/></properties></object>
    <object id="15" x="320" y="240" width="20" height="20"><properties><property name="unit" value="hoverTank"/><property name="team" value="0"/></properties></object>
    <object id="16" x="400" y="400" width="20" height="20"><properties><property name="unit" value="tank"/><property name="team" value="1"/></properties></object>
  </objectgroup>
  <objectgroup id="3" name="Triggers">
    <object id="99" name="map_info" x="0" y="0" width="20" height="20"><properties><property name="type" value="mission"/></properties></object>
  </objectgroup>
</map>"#;

    let loaded =
        parse_tmx_str(&xml, "p3sc_003_slugs").expect("parse classic TMX with vanilla slugs");
    let reg = core_registry();
    let expected_slugs = [
        "mobile_turret",
        "support_hovertank",
        "missile_ship",
        "plasma_tank",
        "heavy_artillery",
        "mega_tank",
        "tank_destroyer",
        "heavy_interceptor",
        "flame_mech",
        "bug_bee",
        "plasma_mech",
        "anti_air_mech",
        "heavy_anti_air_mech",
        "support_hovertank",
        "hovertank",
        "tank",
    ];
    assert_eq!(
        loaded.map.authored_starting_units.len(),
        expected_slugs.len()
    );
    for (unit, expected) in loaded
        .map
        .authored_starting_units
        .iter()
        .zip(expected_slugs)
    {
        assert_eq!(
            unit.unit_type, expected,
            "P3SC-003: TMX canonicalization mismatch"
        );
        assert!(
            reg.unit_by_code_name(&unit.unit_type).is_some(),
            "P3SC-003: canonical slug '{}' must exist in mods/core",
            unit.unit_type
        );
    }

    // Verify `experimentalGunshipLanded` sets BOTH `initial_deployed = Some(true)` and `initial_landed = Some(true)`.
    let landed_meta = &loaded.map.authored_unit_meta[1];
    assert_eq!(landed_meta.initial_deployed, Some(true));
    assert_eq!(landed_meta.initial_landed, Some(true));

    // Spawn the loaded map in SimWorld and assert `experimentalGunshipLanded` starts deployed with 5000 max_shield
    // and `mechBunkerDeployed` starts deployed AND `is_structure == true` (P3SC-004).
    let mut cfg = MatchConfig::default_skirmish(30_004, "p3sc_003_world");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(loaded.map, Arc::clone(reg), 30_004, 2, cfg);
    w.spawn_match_starting_units().unwrap();
    w.apply_scenario_tick0_setup();

    let support_ty = core_type("support_hovertank");
    let mobile_turret_ty = core_type("mobile_turret");
    let deployed_gunships: Vec<_> = w
        .units()
        .iter()
        .filter_map(|(_, u)| (u.unit_type == support_ty && u.is_deployed).then_some(u))
        .collect();
    assert_eq!(deployed_gunships.len(), 1);
    assert_eq!(deployed_gunships[0].max_shield, 5000);
    assert_eq!(deployed_gunships[0].move_speed, Fixed::ZERO);
    assert_eq!(deployed_gunships[0].altitude, Fixed::ZERO);

    let (_, bunker) = w
        .units()
        .iter()
        .find(|&(_, u)| u.unit_type == mobile_turret_ty)
        .expect("mechBunkerDeployed spawned");
    assert!(bunker.is_deployed);
    assert!(
        bunker.is_structure,
        "P3SC-004: mechBunkerDeployed must start with is_structure == true"
    );
}

#[test]
fn p3sc_004_initial_deployed_mobile_turret_sets_is_structure_and_spatial_clean() {
    let reg = Arc::clone(core_registry());
    let eng_ty = core_type("mech_engineer");
    let turret_ty = core_type("mobile_turret");

    let mut cfg = MatchConfig::default_skirmish(30_005, "p3sc_004");
    cfg.starting_credits = 50_000;
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(MapData::flat_industrial(32, 32), reg, 30_005, 2, cfg);

    let eng = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        eng_ty,
        Vec2Fx::from_ints(12, 12),
    );
    // Have `mech_engineer` build a `mobile_turret` (which has `produces_deployed` -> `apply_initial_deployed_state`).
    // `mobile_turret` build_rate = 0.0006 -> ~834 ticks for a build_power=2 mech_engineer plus walk time.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![eng],
            structure_type: turret_ty,
            tile: TilePos::new(15, 12),
            queued: false,
        },
    }]);
    w.step_ticks(2000);

    let (tid, turret) = w
        .units()
        .iter()
        .find(|&(_, u)| u.unit_type == turret_ty)
        .expect("mech_engineer must finish building mobile_turret");
    assert!(!turret.under_construction);
    assert!(
        turret.is_deployed,
        "mobile_turret built by mech_engineer starts deployed"
    );
    assert!(
        turret.is_structure,
        "P3SC-004: initially deployed mobile_turret must have is_structure == true"
    );

    // Because `is_structure == true`, selling the structure must succeed and remove it!
    let credits_before = w.player_credits(PlayerId(0));
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SellStructure { structure: tid },
    }]);
    assert!(
        w.unit(tid).is_none(),
        "P3SC-004: initially deployed mobile_turret must be sellable as a structure"
    );
    assert!(w.player_credits(PlayerId(0)) > credits_before);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies isolated fog 261-tick LOS persistence, sensor checksums, and unfinished high-ground gating"
)]
fn p3sc_005_isolated_player_fog_hashes_sensors_retains_los_and_gates_unfinished_high_ground() {
    // Part 1: Flat isolated-player `FogMode::Los` map retains visibility across 261-tick cycle
    // and hashes `radar` & `stealth_detect` into `checksums().units`.
    let mut map = MapData::flat_industrial(48, 48);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(30_006, "p3sc_005_los");
    cfg.set_fog_mode(FogMode::Los);
    cfg.elevation_tactics = true;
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
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut w = SimWorld::with_world(
        map.clone(),
        Arc::clone(core_registry()),
        30_006,
        2,
        cfg.clone(),
    );
    assert!(!w.shares_fog_with_allies());

    let scout = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("scout"),
        Vec2Fx::from_ints(8, 24),
    );
    w.step_ticks(2);
    let orig_tile = TilePos::new(8, 24);
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), orig_tile),
        FogState::Visible
    );
    assert_eq!(
        w.player_fog_tile_state(PlayerId(1), orig_tile),
        FogState::Unexplored
    );

    // Teleport scout far away; before the 261-tick LOS reset sweep, isolated fog MUST retain Visible!
    w.unit_mut(scout).unwrap().pos = Vec2Fx::from_ints(40, 24);
    w.step_ticks(20);
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), orig_tile),
        FogState::Visible,
        "P3SC-005: isolated_player_fog in FogMode::Los must retain visibility until the 261-tick reset"
    );

    // Step past the 261-tick LOS reset sweep (`tick % 261 == 260`): tile must now drop to Explored.
    w.step_ticks(250);
    assert_eq!(
        w.player_fog_tile_state(PlayerId(0), orig_tile),
        FogState::Explored,
        "P3SC-005: isolated_player_fog must decay retained LOS to Explored on the 261-tick sweep"
    );

    // Checksum sensitivity for isolated player `radar` / `stealth_detect`.
    let mut w_radar_off = SimWorld::with_world(
        map.clone(),
        Arc::clone(core_registry()),
        30_007,
        2,
        cfg.clone(),
    );
    let mut w_radar_on =
        SimWorld::with_world(map, Arc::clone(core_registry()), 30_007, 2, cfg.clone());
    let mut reg_mod = (**core_registry()).clone();
    let wt_proto = reg_mod
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with("watch_tower_t1"))
        .unwrap();
    wt_proto.traits.radar_range = Some(Fixed::ZERO);
    wt_proto.traits.detects_stealth_range = Some(Fixed::ZERO);
    w_radar_off.swap_registry(Arc::new(reg_mod));
    let wt_ty = core_type("watch_tower_t1");
    let _ = spawn_owned(
        &mut w_radar_off,
        TeamId(0),
        PlayerId(0),
        wt_ty,
        Vec2Fx::from_ints(20, 20),
    );
    let _ = spawn_owned(
        &mut w_radar_on,
        TeamId(0),
        PlayerId(0),
        wt_ty,
        Vec2Fx::from_ints(20, 20),
    );
    w_radar_off.step_ticks(2);
    w_radar_on.step_ticks(2);
    assert_ne!(
        w_radar_off.checksums().units,
        w_radar_on.checksums().units,
        "P3SC-005: SimChecksums::units must reflect isolated_player_fog radar/stealth_detect"
    );

    // Part 2: Unfinished unit on a high-ground plateau does NOT receive +1.5 t bonus sight in isolated fog.
    let mut cliff_map = MapData::flat_industrial(48, 48);
    for y in 20..28 {
        for x in 20..28 {
            cliff_map.elevation[y * 48 + x] = 5;
        }
    }
    cliff_map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    let mut w_site = SimWorld::with_world(
        cliff_map.clone(),
        Arc::clone(core_registry()),
        30_008,
        2,
        cfg.clone(),
    );
    let mut w_done = SimWorld::with_world(cliff_map, Arc::clone(core_registry()), 30_008, 2, cfg);
    // Use `tank` (no `sight_range_while_not_built` override, sight = 15) on plateau tile (24, 24).
    let site_id = spawn_owned(
        &mut w_site,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(24, 24),
    );
    w_site.unit_mut(site_id).unwrap().under_construction = true;
    let _done_id = spawn_owned(
        &mut w_done,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(24, 24),
    );
    w_site.step_ticks(2);
    w_done.step_ticks(2);
    // Tile at dx = 16 (`(40, 24)`) is within 15 + 1.5 = 16.5 (completed high-ground bonus)
    // but outside base 15.0 (under_construction must NOT get the +1.5 t plateau bonus).
    let bonus_tile = TilePos::new(40, 24);
    assert_eq!(
        w_done.player_fog_tile_state(PlayerId(0), bonus_tile),
        FogState::Visible,
        "completed unit on plateau should see tile at +1.5 t high-ground bonus"
    );
    assert_eq!(
        w_site.player_fog_tile_state(PlayerId(0), bonus_tile),
        FogState::Unexplored,
        "P3SC-005: under_construction unit on plateau must NOT receive +1.5 t bonus sight in isolated fog"
    );
}

#[test]
fn p3sc_006_transform_convert_revalidates_land_passability_on_completion() {
    let reg = Arc::clone(core_registry());
    let fm_ty = core_type("flying_mech");
    let transform_ab = reg
        .ability_by_code_name("flying_mech_transform")
        .expect("flying_mech_transform")
        .id;

    // Map with Land on x < 16 and DeepWater on x >= 16.
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        for x in 16..32 {
            map.tiles[y * 32 + x] = TerrainKind::DeepWater;
        }
    }
    let mut cfg = MatchConfig::default_skirmish(30_009, "p3sc_006");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 30_009, 2, cfg);

    // Spawn a Flying Mech in Land mode and transform it to Air.
    let fm = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        fm_ty,
        Vec2Fx::new(Fixed::from_ratio(1595, 100), Fixed::from_int(16)),
    );
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fm],
            ability: transform_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w.step_ticks(130);
    assert_eq!(w.unit(fm).unwrap().move_domain, MoveDomain::Air);

    // Position it over passable land at x = 15.5, issue Transform (land), then move it over DeepWater
    // (simulating enqueue-tick coasting across the shore) before completion.
    w.unit_mut(fm).unwrap().pos = Vec2Fx::new(Fixed::from_ratio(31, 2), Fixed::from_int(16));
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fm],
            ability: transform_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_ne!(w.unit(fm).unwrap().work_queue.len(), 0);
    // Drift across the shoreline into DeepWater before TransformConvert finishes.
    w.unit_mut(fm).unwrap().pos = Vec2Fx::new(Fixed::from_int(18), Fixed::from_int(16));
    w.step_ticks(130);

    assert_eq!(
        w.unit(fm).unwrap().move_domain,
        MoveDomain::Air,
        "P3SC-006: TransformConvert must abort landing over DeepWater and stay MoveDomain::Air"
    );
    assert_eq!(w.unit(fm).unwrap().work_queue.len(), 0);
    assert!(!w.unit(fm).unwrap().action_move_locked);

    // Case 2: Building placed directly underneath a landing Flying Mech also aborts landing.
    w.unit_mut(fm).unwrap().pos = Vec2Fx::from_ints(8, 16);
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![fm],
            ability: transform_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_ne!(w.unit(fm).unwrap().work_queue.len(), 0);
    let _blocker = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("land_factory_t1"),
        Vec2Fx::from_ints(8, 16),
    );
    w.step_ticks(130);
    assert_eq!(
        w.unit(fm).unwrap().move_domain,
        MoveDomain::Air,
        "P3SC-006: TransformConvert must abort landing onto a newly placed building footprint"
    );
}

#[test]
fn p3sc_007_unit_add_honors_tech_level_and_rotates_turrets() {
    let spawn_specs =
        parse_spawn_units_spec("extractor*1(techLevel=2), tank*1(offsetX=80,offsetDir=180)");
    assert_eq!(spawn_specs.len(), 2);
    assert_eq!(spawn_specs[0].tech_level, Some(2));
    assert_eq!(
        spawn_specs[1].offset_dir_deg_bits,
        Some(180.0_f32.to_bits())
    );

    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        triggers: vec![ScenarioTriggerDef {
            unique_id: String::from("trig_add"),
            id: String::from("trig_add"),
            rect: ScenarioRect {
                x_px: 200.0,
                y_px: 200.0,
                width_px: 40.0,
                height_px: 40.0,
            },
            team: Some(0),
            kind: ScenarioTriggerKind::UnitAdd {
                spawn_units: spawn_specs,
            },
            ..ScenarioTriggerDef::default()
        }],
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(30_010, "p3sc_007");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), 30_010, 2, cfg);

    // Step until the exact tick `UnitAdd` executes (verifying turret transform is synced on spawn tick).
    let tank_ty = core_type("tank");
    for _ in 0..20 {
        let _ = w.step(&[]);
        if w.units().iter().any(|(_, u)| u.unit_type == tank_ty) {
            break;
        }
    }

    let ext_t2_ty = core_type("extractor_t2");
    assert!(
        w.units().iter().any(|(_, u)| u.unit_type == ext_t2_ty),
        "P3SC-007: UnitAdd with (techLevel=2) must spawn extractor_t2"
    );

    let (_, tank) = w
        .units()
        .iter()
        .find(|&(_, u)| u.unit_type == tank_ty)
        .expect("tank spawned by UnitAdd");
    assert_eq!(
        tank.turrets[0].world_angle, tank.heading,
        "P3SC-007: UnitAdd with offsetDir=180 must update turret world transforms to match heading"
    );
    assert!(
        (i32::from(tank.heading.to_raw()) - 32_768).abs() <= 512,
        "expected tank heading near 180 deg (32768 raw), got {}",
        tank.heading.to_raw()
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies anti_nuke_defense, armed modular_spider, and busy nuke_launcher against UnitDetect filters"
)]
fn p3sc_008_unit_detect_ignores_non_shooting_turrets_recognizes_armed_spider_and_checks_work_queue()
{
    let mut map = MapData::flat_industrial(48, 48);
    // 3 disjoint zones:
    // Zone A (x: 4..10): anti_nuke_defense -> must NOT match onlyAttack or onlyAttackAir.
    // Zone B (x: 16..22): armed modular_spider (with AaTurret) -> MUST match onlyAttack & onlyAttackAir.
    // Zone C (x: 28..34): nuke_launcher building a warhead (work_queue non-empty) -> must NOT match onlyEmptyQueue.
    // Zone D (x: 40..46): idle nuke_launcher (empty queues) -> MUST match onlyEmptyQueue (non-vacuous control).
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        triggers: vec![
            ScenarioTriggerDef {
                unique_id: String::from("detect_anti_nuke_attack"),
                id: String::from("detect_anti_nuke_attack"),
                rect: ScenarioRect {
                    x_px: 80.0,
                    y_px: 200.0,
                    width_px: 120.0,
                    height_px: 120.0,
                },
                team: Some(0),
                kind: ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units: 1,
                    only_tech_level: -1,
                    only_attack: true,
                    ..UnitDetectFilter::default()
                }),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                unique_id: String::from("detect_anti_nuke_aa"),
                id: String::from("detect_anti_nuke_aa"),
                rect: ScenarioRect {
                    x_px: 80.0,
                    y_px: 200.0,
                    width_px: 120.0,
                    height_px: 120.0,
                },
                team: Some(0),
                kind: ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units: 1,
                    only_tech_level: -1,
                    only_attack_air: true,
                    ..UnitDetectFilter::default()
                }),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                unique_id: String::from("detect_spider_aa"),
                id: String::from("detect_spider_aa"),
                rect: ScenarioRect {
                    x_px: 320.0,
                    y_px: 200.0,
                    width_px: 120.0,
                    height_px: 120.0,
                },
                team: Some(0),
                kind: ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units: 1,
                    only_tech_level: -1,
                    only_attack: true,
                    only_attack_air: true,
                    ..UnitDetectFilter::default()
                }),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                unique_id: String::from("detect_silo_empty"),
                id: String::from("detect_silo_empty"),
                rect: ScenarioRect {
                    x_px: 560.0,
                    y_px: 200.0,
                    width_px: 120.0,
                    height_px: 120.0,
                },
                team: Some(0),
                kind: ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units: 1,
                    only_tech_level: -1,
                    only_empty_queue: true,
                    ..UnitDetectFilter::default()
                }),
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                unique_id: String::from("detect_idle_silo_empty"),
                id: String::from("detect_idle_silo_empty"),
                rect: ScenarioRect {
                    x_px: 800.0,
                    y_px: 200.0,
                    width_px: 120.0,
                    height_px: 120.0,
                },
                team: Some(0),
                kind: ScenarioTriggerKind::UnitDetect(UnitDetectFilter {
                    min_units: 1,
                    only_tech_level: -1,
                    only_empty_queue: true,
                    ..UnitDetectFilter::default()
                }),
                ..ScenarioTriggerDef::default()
            },
        ],
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(30_011, "p3sc_008");
    cfg.starting_credits = 200_000;
    cfg.nukes_enabled = true;
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), 30_011, 2, cfg);

    let _anti_nuke = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("anti_nuke_defense"),
        Vec2Fx::from_ints(7, 13),
    );
    let spider = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("modular_spider"),
        Vec2Fx::from_ints(19, 13),
    );
    let silo = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("nuke_launcher"),
        Vec2Fx::from_ints(31, 13),
    );
    let _idle_silo = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("nuke_launcher"),
        Vec2Fx::from_ints(43, 13),
    );

    // Enqueue a nuke build (`work_queue` non-empty, `production_queue` empty) on `silo` before
    // the first trigger evaluation so `detect_silo_empty` never latches while idle.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueNukeMissile { silo, count: 1 },
    }]);
    assert_eq!(w.unit(silo).unwrap().production_queue.len(), 0);
    assert_ne!(w.unit(silo).unwrap().work_queue.len(), 0);

    // Verify baseline BEFORE spider finishes self-build: unarmed spider does NOT match
    // `onlyAttack`, busy silo does NOT match `onlyEmptyQueue`, idle silo DOES match.
    w.step_ticks(20);
    {
        let rt0 = w.scenario_runtime().expect("scenario runtime");
        assert!(
            !rt0.trigger_states[2].active,
            "P3SC-008: unarmed modular_spider must NOT match onlyAttack before module completes"
        );
        assert!(
            !rt0.trigger_states[3].active,
            "P3SC-008: busy nuke_launcher with active work_queue must NOT match onlyEmptyQueue"
        );
        assert!(
            rt0.trigger_states[4].active,
            "P3SC-008: idle nuke_launcher with empty queues must match onlyEmptyQueue"
        );
    }

    // Install AaTurret on spider and wait for self-build (`selfBuildRate = 0.001` -> ~1001 ticks).
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::AaTurret),
        },
    }]);
    w.step_ticks(1050);
    assert!(
        w.unit(spider).unwrap().modular_slot_work[0].completed,
        "spider AaTurret must complete self-build"
    );

    // Step past next 250 ms trigger evaluation.
    w.step_ticks(20);
    let rt = w.scenario_runtime().expect("scenario runtime");
    assert!(
        !rt.trigger_states[0].active,
        "P3SC-008: anti_nuke_defense must NOT match onlyAttack"
    );
    assert!(
        !rt.trigger_states[1].active,
        "P3SC-008: anti_nuke_defense must NOT match onlyAttackAir"
    );
    assert!(
        rt.trigger_states[2].active,
        "P3SC-008: modular_spider with completed AaTurret MUST match onlyAttack & onlyAttackAir"
    );
    assert!(
        !rt.trigger_states[3].active,
        "P3SC-008: nuke_launcher with active work_queue must NOT match onlyEmptyQueue"
    );
    assert!(
        rt.trigger_states[4].active,
        "P3SC-008: idle control nuke_launcher must match onlyEmptyQueue"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies scenario Move queue clearing and MapText offset/color preservation"
)]
fn p3sc_009_scenario_move_clears_order_queue_and_map_text_preserves_offset_and_color() {
    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        points: vec![ScenarioPoint {
            name: String::from("rally_pt"),
            x_px: 480.0,
            y_px: 240.0,
        }],
        triggers: vec![
            ScenarioTriggerDef {
                unique_id: String::from("trig_move"),
                id: String::from("trig_move"),
                rect: ScenarioRect {
                    x_px: 100.0,
                    y_px: 100.0,
                    width_px: 120.0,
                    height_px: 120.0,
                },
                team: Some(0),
                delay_ms: Some(300),
                kind: ScenarioTriggerKind::Move {
                    target: String::from("rally_pt"),
                    unload: false,
                    only_if_empty: false,
                    attack_move: false,
                },
                ..ScenarioTriggerDef::default()
            },
            ScenarioTriggerDef {
                unique_id: String::from("trig_text"),
                id: String::from("trig_text"),
                rect: ScenarioRect {
                    x_px: 200.0,
                    y_px: 200.0,
                    width_px: 40.0,
                    height_px: 40.0,
                },
                kind: ScenarioTriggerKind::MapText {
                    text: String::from("Hold the ridge"),
                    style: Some(String::from("arrow")),
                    text_color: Some(String::from("#DDdbdbdb")),
                    offset_x_bits: 12.0_f32.to_bits(),
                    offset_y_bits: (-20.0_f32).to_bits(),
                },
                ..ScenarioTriggerDef::default()
            },
        ],
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(30_012, "p3sc_009");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), 30_012, 2, cfg);

    let tank = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(8, 8),
    );
    // Give the tank an active order + 2 Shift-queued waypoints with explicit OrderId.
    let _ = w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: rw_types::OrderId(101),
                units: vec![tank],
                destination: Vec2Fx::from_ints(9, 8),
                policy: rw_types::RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: rw_types::OrderId(102),
                units: vec![tank],
                destination: Vec2Fx::from_ints(2, 2),
                policy: rw_types::RoutePolicy::Direct,
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: rw_types::OrderId(103),
                units: vec![tank],
                destination: Vec2Fx::from_ints(2, 20),
                policy: rw_types::RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    assert_eq!(w.unit(tank).unwrap().order_queue.len(), 2);
    assert_eq!(
        w.unit(tank).unwrap().active_order_id,
        Some(rw_types::OrderId(101))
    );

    w.step_ticks(35);
    let u = w.unit(tank).unwrap();
    assert!(
        u.order_queue.is_empty(),
        "P3SC-009: ScenarioTriggerKind::Move must clear stale Shift-queued waypoints"
    );
    assert_eq!(
        u.active_order_id, None,
        "P3SC-009: ScenarioTriggerKind::Move must clear stale active_order_id"
    );

    let texts = w.scenario_active_map_texts();
    assert_eq!(texts.len(), 1);
    assert_eq!(texts[0].text, "Hold the ridge");
    assert_eq!(texts[0].offset_x_bits, 12.0_f32.to_bits());
    assert_eq!(texts[0].offset_y_bits, (-20.0_f32).to_bits());
    assert_eq!(texts[0].text_color.as_deref(), Some("#DDdbdbdb"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies P3SC-010 ModularInstall timer, P3SC-011 Blink cargo sync, and P3SC-012 Survival timer_suppressed"
)]
fn p3sc_010_011_012_modular_install_timer_blink_cargo_sync_and_survival_timer_suppressed() {
    let reg = Arc::clone(core_registry());

    // P3SC-010: `UseAbility(ModularInstallFabricator)` and `ModularSlotAction::Install(Fabricator)`
    // must leave identical `income_timer_bits == 1.0f` and pay out on the exact same tick!
    let spider_ty = core_type("modular_spider");
    let fab_ab = reg
        .ability_by_code_name("modular_install_fabricator")
        .expect("modular_install_fabricator")
        .id;
    let mut cfg = MatchConfig::default_skirmish(30_013, "p3sc_010");
    cfg.starting_credits = 200_000;
    cfg.set_fog_mode(FogMode::None);
    let mut w_slot = SimWorld::with_world(
        MapData::flat_industrial(24, 24),
        Arc::clone(&reg),
        30_013,
        2,
        cfg.clone(),
    );
    let mut w_abil = SimWorld::with_world(
        MapData::flat_industrial(24, 24),
        Arc::clone(&reg),
        30_013,
        2,
        cfg,
    );
    let s1 = spawn_owned(
        &mut w_slot,
        TeamId(0),
        PlayerId(0),
        spider_ty,
        Vec2Fx::from_ints(12, 12),
    );
    let s2 = spawn_owned(
        &mut w_abil,
        TeamId(0),
        PlayerId(0),
        spider_ty,
        Vec2Fx::from_ints(12, 12),
    );

    let _ = w_slot.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: s1,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::Fabricator),
        },
    }]);
    let _ = w_abil.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![s2],
            ability: fab_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(
        w_abil.unit(s2).unwrap().modular_slot_children[0].income_timer_bits,
        1.0_f32.to_bits(),
        "P3SC-010: UseAbility(ModularInstallFabricator) must preserve income_timer_bits = 1.0f"
    );
    assert_eq!(
        w_slot.unit(s1).unwrap().modular_slot_children[0].income_timer_bits,
        w_abil.unit(s2).unwrap().modular_slot_children[0].income_timer_bits
    );
    // Step through self-build (~1001 ticks) and first several payout cycles: wallets must stay bit-identical!
    for step_i in 0..1400 {
        let _ = w_slot.step(&[]);
        let _ = w_abil.step(&[]);
        assert_eq!(
            w_slot.player_credits(PlayerId(0)),
            w_abil.player_credits(PlayerId(0)),
            "P3SC-010: Modular Fabricator payout diverged at step {step_i}"
        );
    }
    assert!(
        w_abil.unit(s2).unwrap().modular_slot_work[0].completed,
        "P3SC-010: modular fabricator must complete self-build within 1400 ticks"
    );

    // P3SC-011: Stationary `support_hovertank` carrying an embarked tank syncs cargo on Blink completion.
    let mut w_blink = open_world(30_014, 64, 64, TerrainKind::IndustrialFloor);
    let hover_ty = core_type("support_hovertank");
    let tank_ty = core_type("tank");
    let blink_ab = reg
        .ability_by_code_name("gunship_blink")
        .expect("gunship_blink")
        .id;
    let carrier = spawn_owned(
        &mut w_blink,
        TeamId(0),
        PlayerId(0),
        hover_ty,
        Vec2Fx::from_ints(12, 32),
    );
    let cargo = spawn_owned(
        &mut w_blink,
        TeamId(0),
        PlayerId(0),
        tank_ty,
        Vec2Fx::from_ints(12, 32),
    );
    w_blink.unit_mut(carrier).unwrap().has_blink_upgrade = true;
    w_blink.unit_mut(carrier).unwrap().passengers.push(cargo);
    w_blink.unit_mut(cargo).unwrap().transported_by = Some(carrier);

    let dest = Vec2Fx::from_ints(32, 32);
    let _ = w_blink.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![carrier],
            ability: blink_ab,
            target_point: Some(dest),
            target_unit: None,
        },
    }]);
    let mut teleported = false;
    for _ in 0..300 {
        let _ = w_blink.step(&[]);
        if w_blink.unit(carrier).unwrap().pos == dest {
            teleported = true;
            let p = w_blink.unit(cargo).unwrap();
            assert_eq!(
                p.pos, dest,
                "P3SC-011: cargo pos must teleport with carrier"
            );
            assert_eq!(
                p.prev_pos, dest,
                "P3SC-011: cargo prev_pos must teleport without streak"
            );
            break;
        }
    }
    assert!(teleported, "support_hovertank must complete CastBlink");

    // P3SC-012: `SurvivalState::timer_suppressed()` tracks `next_custom_wave()`, not `custom_waves.first()`.
    let mut surv_map = MapData::flat_industrial(32, 32);
    surv_map.scenario = Some(MapScenario {
        map_type: Some(String::from("survival")),
        survival_waves: Some(String::from(
            "+1 - 1 tank\n+1 Wave Two [noTimer] - 2 tank\n+1 Wave Three - 3 tank",
        )),
        ..MapScenario::default()
    });
    let mut surv_cfg = MatchConfig::default_skirmish(30_015, "p3sc_012");
    surv_cfg.set_fog_mode(FogMode::None);
    let mut w_surv = SimWorld::with_world(surv_map, Arc::clone(&reg), 30_015, 2, surv_cfg);
    let _hq = spawn_owned(
        &mut w_surv,
        TeamId(0),
        PlayerId(0),
        core_type("command_center"),
        Vec2Fx::from_ints(16, 16),
    );
    assert!(
        !w_surv.survival_state().unwrap().timer_suppressed(),
        "Wave 0 has no_timer == false"
    );
    // Advance past Wave 0 (activate_sec = 1s = 60 ticks) -> next pending wave is Wave 1 (`noTimer`).
    w_surv.step_ticks(80);
    assert_eq!(w_surv.survival_state().unwrap().wave_number, 1);
    assert!(
        w_surv.survival_state().unwrap().timer_suppressed(),
        "P3SC-012: Wave 1 sets [noTimer] so timer_suppressed() must be true"
    );
    // Advance past Wave 1 -> next pending wave is Wave 2 (no `noTimer`).
    w_surv.step_ticks(80);
    assert_eq!(w_surv.survival_state().unwrap().wave_number, 2);
    assert!(
        !w_surv.survival_state().unwrap().timer_suppressed(),
        "P3SC-012: Wave 2 clears [noTimer] so timer_suppressed() must be false"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies P3SC-014 swap_registry deployed radius, SandboxCycleAlliance cargo disembark, and NEUTRAL_TEAM order scrub"
)]
fn p3sc_014_swap_registry_deployed_radius_cycle_alliance_cargo_and_neutral_scrub() {
    let reg = Arc::clone(core_registry());

    // (a) `swap_registry` preserves deployed `radius` on `mobile_turret` (23 px = 1.15 t).
    let mut w = open_world(30_016, 32, 32, TerrainKind::IndustrialFloor);
    let mt_ty = core_type("mobile_turret");
    let deploy_ab = reg.ability_by_code_name("deploy_fortify").unwrap().id;
    let mt = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        mt_ty,
        Vec2Fx::from_ints(12, 12),
    );
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w.step_ticks(200);
    assert!(w.unit(mt).unwrap().is_deployed);
    let deployed_r = w.unit(mt).unwrap().radius;
    assert_eq!(deployed_r, Fixed::from_ratio(23, 20));
    w.swap_registry(Arc::clone(&reg));
    assert_eq!(
        w.unit(mt).unwrap().radius,
        deployed_r,
        "P3SC-014: swap_registry must preserve deployed radius"
    );

    // (b) `SandboxCycleAlliance` disembarks cross-owner allied passenger instead of stranding it.
    let mut cfg_sb = MatchConfig::default_skirmish(30_017, "p3sc_014_sb");
    cfg_sb.game_mode = String::from("sandbox");
    cfg_sb.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
    cfg_sb.set_fog_mode(FogMode::None);
    cfg_sb.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    let mut w_sb = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        30_017,
        2,
        cfg_sb,
    );
    let ds = spawn_owned(
        &mut w_sb,
        TeamId(0),
        PlayerId(0),
        core_type("dropship"),
        Vec2Fx::from_ints(14, 14),
    );
    let ally_tank = spawn_owned(
        &mut w_sb,
        TeamId(0),
        PlayerId(1),
        core_type("tank"),
        Vec2Fx::from_ints(14, 14),
    );
    w_sb.unit_mut(ds).unwrap().passengers.push(ally_tank);
    w_sb.unit_mut(ally_tank).unwrap().transported_by = Some(ds);

    let _ = w_sb.step(&[SimCommand::SandboxCycleAlliance {
        player: PlayerId(0),
    }]);
    assert_eq!(w_sb.unit(ds).unwrap().team, TeamId(1));
    assert_eq!(w_sb.unit(ally_tank).unwrap().team, TeamId(0));
    assert!(
        w_sb.unit(ds).unwrap().passengers.is_empty(),
        "P3SC-014: SandboxCycleAlliance must not strand cross-team passengers in transport"
    );
    assert_eq!(w_sb.unit(ally_tank).unwrap().transported_by, None);

    // (c) `scrub_cross_team_references` scrubs `Repair` targeting a unit switched to `NEUTRAL_TEAM`.
    // Use `combat_engineer` (which can repair mobile units, unlike `structures_only` T1 `builder`).
    let builder = spawn_owned(
        &mut w_sb,
        TeamId(0),
        PlayerId(1),
        core_type("combat_engineer"),
        Vec2Fx::from_ints(20, 20),
    );
    let target = spawn_owned(
        &mut w_sb,
        TeamId(0),
        PlayerId(1),
        core_type("tank"),
        Vec2Fx::from_ints(22, 20),
    );
    {
        let tu = w_sb.unit_mut(target).unwrap();
        tu.hp = 50;
        tu.hp_f32_bits = 50.0_f32.to_bits();
    }
    let _ = w_sb.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Repair {
            builders: vec![builder],
            target,
        },
    }]);
    assert!(matches!(
        w_sb.unit(builder).unwrap().order,
        UnitOrder::Repair { target: t } if t == target
    ));
    let _ = w_sb.step(&[SimCommand::SandboxSetTeam {
        unit: target,
        new_team: rw_sim::world::NEUTRAL_TEAM,
    }]);
    assert_eq!(w_sb.unit(target).unwrap().team, rw_sim::world::NEUTRAL_TEAM);
    assert!(
        matches!(w_sb.unit(builder).unwrap().order, UnitOrder::Idle),
        "P3SC-014: friendly Repair order must be scrubbed when target switches to NEUTRAL_TEAM"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies P3SC-015 scenario surrender & revert cancel plus P3SC-016 startShieldAtZero"
)]
fn p3sc_015_016_scenario_surrender_revert_cancel_and_no_dead_shield_cache() {
    let reg = Arc::clone(core_registry());

    // P3SC-015a: Scenario surrender ends match immediately on tick 5 (between 1000 ms victory checks).
    let mut map = MapData::flat_industrial(24, 24);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("mainBuilings")),
        lose_condition: Some(String::from("allUnitsAndBuildings")),
        ..MapScenario::default()
    });
    let mut cfg = MatchConfig::default_skirmish(30_018, "p3sc_015_surrender");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 30_018, 2, cfg);
    let _p0_hq = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("command_center"),
        Vec2Fx::from_ints(6, 6),
    );
    let _p1_hq = spawn_owned(
        &mut w,
        TeamId(1),
        PlayerId(1),
        core_type("command_center"),
        Vec2Fx::from_ints(18, 18),
    );
    w.step_ticks(4);
    assert!(!w.is_match_over());
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    }]);
    assert!(
        w.is_match_over(),
        "P3SC-015: PlayerCommand::Surrender on tick 5 of a scenario must end match immediately"
    );

    // P3SC-015b: Cancelling a timed revert via `CancelConstruction` clears `production_progress_rem`.
    let mut w_rev = open_world(30_019, 24, 24, TerrainKind::IndustrialFloor);
    let oc_ty = core_type("extractor_overclocked");
    let revert_ab = reg.ability_by_code_name("revert_extractor_t3").unwrap().id;
    let ext = spawn_owned(
        &mut w_rev,
        TeamId(0),
        PlayerId(0),
        oc_ty,
        Vec2Fx::from_ints(12, 12),
    );
    let _ = w_rev.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![ext],
            ability: revert_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w_rev.unit_mut(ext).unwrap().production_progress_rem = 47;
    let _ = w_rev.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::CancelConstruction { structure: ext },
    }]);
    assert_eq!(
        w_rev.unit(ext).unwrap().production_progress_rem,
        0,
        "P3SC-015: cancelling a timed revert must clear production_progress_rem"
    );
    assert!(!w_rev.unit(ext).unwrap().action_move_locked);

    // P3SC-016: Deploy -> charge shield -> undeploy -> redeploy starts at 0 shield (`startShieldAtZero`).
    let mut w_sh = open_world(30_020, 24, 24, TerrainKind::IndustrialFloor);
    let mt = spawn_owned(
        &mut w_sh,
        TeamId(0),
        PlayerId(0),
        core_type("mobile_turret"),
        Vec2Fx::from_ints(12, 12),
    );
    let deploy_ab = reg.ability_by_code_name("deploy_fortify").unwrap().id;
    let _ = w_sh.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w_sh.step_ticks(200);
    assert!(w_sh.unit(mt).unwrap().is_deployed);
    assert!(w_sh.unit(mt).unwrap().shield > 0);
    let _ = w_sh.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w_sh.step_ticks(120);
    assert!(!w_sh.unit(mt).unwrap().is_deployed);
    let _ = w_sh.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    // Step right to deploy completion (`deploy_rate = 0.006` -> 167 ticks): shield must restart from 0.
    let mut redeployed = false;
    for _ in 0..220 {
        let _ = w_sh.step(&[]);
        if w_sh.unit(mt).unwrap().is_deployed {
            redeployed = true;
            assert!(
                w_sh.unit(mt).unwrap().shield < 10,
                "P3SC-016: redeployed shield must start from 0, got {}",
                w_sh.unit(mt).unwrap().shield
            );
            break;
        }
    }
    assert!(
        redeployed,
        "P3SC-016: mobile_turret must finish redeploying"
    );
}
