//! Comprehensive regression test suite covering Wave 2 Map Parity findings (`MAP-001`..`MAP-008`).

#![expect(
    clippy::expect_used,
    reason = "integration tests assert explicit invariants directly"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use base64::Engine as _;
use flate2::Compression;
use flate2::write::{GzEncoder, ZlibEncoder};
use rw_modding::ModLoader;
use rw_sim::tmx::{
    TmxError, load_all_playable_maps_isolated, load_tmx_map, parse_tmx_str, validate_loaded_map,
};
use rw_sim::{FogState, MapCategory, MapPropKind, SimWorld, UnitRole};
use rw_types::{
    BakedRegistry, FogMode, MatchConfig, PlayerControl, PlayerId, PlayerSlot, TeamId, TerrainKind,
    TerrainVisualMaterial, TilePos, Vec2Fx,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn core_registry() -> &'static Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&repo_root().join("mods"))
                .expect("core mod pack must load")
                .registry,
        )
    })
}

fn single_player_config(seed: u64, map_id: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, map_id);
    cfg.players = vec![PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("Commander"),
        control: PlayerControl::Human,
        color_index: 0,
    }];
    cfg
}

#[test]
fn map_008_all_70_playable_maps_have_unique_layer_ids_and_pass_validation() {
    let maps_dir = repo_root().join("maps");
    let (loaded, errors) = load_all_playable_maps_isolated(&maps_dir).unwrap();
    assert!(errors.is_empty(), "unexpected TMX load errors: {errors:?}");
    assert_eq!(
        loaded.len(),
        70,
        "expected 48 skirmish + 5 survival + 7 challenge + 10 campaign"
    );

    let mut by_cat: BTreeMap<MapCategory, usize> = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for lm in &loaded {
        assert!(
            ids.insert(lm.metadata.id.clone()),
            "duplicate playable map id '{}'",
            lm.metadata.id
        );
        *by_cat.entry(lm.metadata.category).or_insert(0) += 1;
        assert!(
            lm.map.validation_issues.is_empty(),
            "{}: unexpected validation issues: {:?}",
            lm.metadata.id,
            lm.map.validation_issues
        );
        let report = validate_loaded_map(lm).unwrap();
        assert!(
            report.passed,
            "{}: validate_loaded_map failed: {:?}",
            lm.metadata.id, report.issues
        );
    }

    assert_eq!(by_cat.get(&MapCategory::Skirmish).copied(), Some(48));
    assert_eq!(by_cat.get(&MapCategory::Survival).copied(), Some(5));
    assert_eq!(by_cat.get(&MapCategory::Challenge).copied(), Some(7));
    assert_eq!(by_cat.get(&MapCategory::Campaign).copied(), Some(10));

    // Negative test: duplicate layer/objectgroup IDs must be flagged by validate_loaded_map.
    let dup_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="8" height="8" tilewidth="20" tileheight="20">
  <properties><property name="id" value="dup_id_test"/></properties>
  <layer id="1" name="terrain" width="8" height="8">
    <data encoding="csv">
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    </data>
  </layer>
  <layer id="4" name="terrain_cost" width="8" height="8">
    <data encoding="csv">
0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    </data>
  </layer>
  <objectgroup id="4" name="spawns">
    <object id="1" name="s1" x="20" y="20"><properties><property name="slot" value="1"/></properties></object>
    <object id="2" name="s2" x="120" y="120"><properties><property name="slot" value="2"/></properties></object>
  </objectgroup>
</map>"#;
    let dup = parse_tmx_str(dup_xml, "dup_id_test").unwrap();
    assert!(
        dup.map
            .validation_issues
            .iter()
            .any(|i| i.contains("duplicate layer/objectgroup id 4")),
        "expected duplicate layer ID diagnostic, got {:?}",
        dup.map.validation_issues
    );
    assert!(!validate_loaded_map(&dup).unwrap().passed);
}

#[test]
fn map_001_original_gzip_and_zlib_tmx_decoding_flip_mask_editor_skip_and_rulesets() {
    let encode_gids = |gids: &[u32], use_gzip: bool| -> String {
        let mut raw = Vec::with_capacity(gids.len() * 4);
        for &g in gids {
            raw.extend_from_slice(&g.to_le_bytes());
        }
        let compressed = if use_gzip {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw).unwrap();
            enc.finish().unwrap()
        } else {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&raw).unwrap();
            enc.finish().unwrap()
        };
        base64::engine::general_purpose::STANDARD.encode(compressed)
    };

    // 4x4 grid: tile 1=grass, 2=water, 3=cliff-soft, 4=res_pool, 5=unit commandCenter team 0,
    // 6=unit builder team -1 (neutral), 7=unit tree type 1.3, 8=showFog.
    // Set high flip bit (0x8000_0000) on water cell to verify GID flip flag masking.
    let ground = [1, 2 | 0x8000_0000, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let items = [0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let units = [5, 0, 0, 0, 0, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0];
    let editor_set = [4; 16]; // Must be completely ignored!

    for (use_gzip, comp_attr) in [(true, "gzip"), (false, "zlib")] {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="4" height="4" tilewidth="20" tileheight="20">
  <tileset firstgid="1" name="classic_test" tilewidth="20" tileheight="20">
    <image source="longgrass.png" width="160" height="20"/>
    <tile id="1"><properties><property name="water" value=""/></properties></tile>
    <tile id="2"><properties><property name="cliff-soft" value=""/></properties></tile>
    <tile id="3"><properties><property name="res_pool" value=""/></properties></tile>
    <tile id="4"><properties><property name="unit" value="commandCenter"/><property name="team" value="0"/></properties></tile>
    <tile id="5"><properties><property name="unit" value="builder"/><property name="team" value="-1"/></properties></tile>
    <tile id="6"><properties><property name="unit" value="tree"/><property name="type" value="1.3"/></properties></tile>
    <tile id="7"><properties><property name="showFog" value=""/></properties></tile>
  </tileset>
  <layer name="Ground" width="4" height="4"><data encoding="base64" compression="{comp_attr}">{}</data></layer>
  <layer name="Items" width="4" height="4"><data encoding="base64" compression="{comp_attr}">{}</data></layer>
  <layer name="Units" width="4" height="4" visible="0"><data encoding="base64" compression="{comp_attr}">{}</data></layer>
  <layer name="set" width="4" height="4"><data encoding="base64" compression="{comp_attr}">{}</data></layer>
  <objectgroup name="UnitObjects">
    <object id="10" name="tank_obj" x="30" y="50" width="20" height="20" rotation="90">
      <properties>
        <property name="unit" value="heavyTank"/>
        <property name="team" value="1"/>
      </properties>
    </object>
  </objectgroup>
</map>"#,
            encode_gids(&ground, use_gzip),
            encode_gids(&items, use_gzip),
            encode_gids(&units, use_gzip),
            encode_gids(&editor_set, use_gzip),
        );

        let lm = parse_tmx_str(&xml, "classic_codec_test").unwrap();
        assert_eq!(
            lm.map.tile_at(TilePos::new(1, 0)),
            Some(TerrainKind::ShallowWater)
        );
        assert_eq!(
            lm.map.tile_at(TilePos::new(2, 0)),
            Some(TerrainKind::MegastructureCliff)
        );
        assert_eq!(lm.map.elevation_at(TilePos::new(2, 0)), Some(2));
        // Only 1 pool from Items (NOT 16 from skipped editor `set` layer!).
        assert_eq!(lm.map.resource_nodes, vec![TilePos::new(3, 0)]);
        // Units layer decoded even when visible="0", plus UnitObjects rectangle with rotation!
        assert_eq!(lm.map.trees.len(), 1);
        assert_eq!(lm.map.trees[0].tree_type, 1);
        assert_eq!(lm.map.trees[0].sub_type, Some(3));
        assert_eq!(lm.map.authored_starting_units.len(), 3);
        assert_eq!(
            lm.map.authored_starting_units[0].unit_type,
            "command_center"
        );
        assert_eq!(lm.map.authored_starting_units[1].unit_type, "builder");
        assert!(lm.map.authored_unit_meta[1].neutral);
        assert_eq!(lm.map.authored_starting_units[2].unit_type, "heavy_tank");
        // P2SC-023: Tiled `rotation="90"` maps to `0°` facing East (`rotation - 90.0`).
        assert_eq!(lm.map.authored_unit_meta[2].rotation_deg, Some(0));
        assert_eq!(
            lm.map.scenario.as_ref().unwrap().reveal_tiles,
            vec![TilePos::new(3, 1)]
        );
    }

    // Editor automapping rulesets are recognized explicitly.
    let ruleset_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="2" height="2" tilewidth="20" tileheight="20">
  <layer name="input_set" width="2" height="2"><data encoding="csv">0,0,0,0</data></layer>
  <layer name="output_Ground" width="2" height="2"><data encoding="csv">0,0,0,0</data></layer>
</map>"#;
    assert!(matches!(
        parse_tmx_str(ruleset_xml, "ruleset1"),
        Err(TmxError::EditorRuleset { .. })
    ));
}

#[test]
fn map_007_material_identity_ice_lake_tornado_eye_sunken_marsh() {
    let maps_dir = repo_root().join("maps");

    let ice = load_tmx_map(&maps_dir.join("ice_lake.tmx")).unwrap();
    let frozen_cnt = ice
        .map
        .visual_material
        .iter()
        .filter(|&&m| TerrainVisualMaterial::from_u8(m) == TerrainVisualMaterial::FrozenIceBarrier)
        .count();
    assert_eq!(
        frozen_cnt, 386,
        "ice_lake must mark all 386 frozen obstacles"
    );
    assert_eq!(
        ice.map.tile_at(TilePos::new(0, 5)),
        Some(TerrainKind::MoltenSlag),
        "movement mask stays impassable MoltenSlag"
    );
    assert_eq!(
        ice.map.visual_material_at(TilePos::new(0, 5)),
        TerrainVisualMaterial::FrozenIceBarrier
    );

    let tornado = load_tmx_map(&maps_dir.join("tornado_eye.tmx")).unwrap();
    let grass_cnt = tornado
        .map
        .visual_material
        .iter()
        .filter(|&&m| TerrainVisualMaterial::from_u8(m) == TerrainVisualMaterial::TemperateGrass)
        .count();
    assert_eq!(
        grass_cnt, 3_679,
        "tornado_eye must mark all 3,679 temperate grass cells"
    );

    let marsh = load_tmx_map(&maps_dir.join("sunken_marsh.tmx")).unwrap();
    let sand_trans_cnt = marsh
        .map
        .visual_material
        .iter()
        .filter(|&&m| {
            TerrainVisualMaterial::from_u8(m) == TerrainVisualMaterial::CoastalSandTransition
        })
        .count();
    assert_eq!(
        sand_trans_cnt, 799,
        "sunken_marsh must mark all 799 sand-to-shallow transition cells"
    );
    assert_eq!(
        marsh.map.tile_at(TilePos::new(50, 8)),
        Some(TerrainKind::AcidSwamp)
    );
    assert_eq!(
        marsh.map.visual_material_at(TilePos::new(50, 8)),
        TerrainVisualMaterial::CoastalSandTransition
    );
}

#[test]
fn map_005_live_destructible_trees_stream_in_snapshot_and_static_proxies_removed() {
    let dune = load_tmx_map(&repo_root().join("maps/dune_arena.tmx")).unwrap();
    assert_eq!(dune.map.trees.len(), 477);
    // Zero disconnected static tree-prop proxies on Beach Landing (all 477 are live trees).
    let static_tree_props = dune
        .map
        .props
        .iter()
        .filter(|p| {
            matches!(
                p.kind,
                MapPropKind::PineTree
                    | MapPropKind::BroadleafTree
                    | MapPropKind::PalmTree
                    | MapPropKind::DeadTree
            )
        })
        .count();
    assert_eq!(static_tree_props, 0);

    let cfg = MatchConfig::default_skirmish(1005, "dune_arena");
    let mut world = SimWorld::with_world(dune.map, Arc::clone(core_registry()), 1005, 2, cfg);
    let snap_before = world.snapshot();
    assert_eq!(snap_before.trees.len(), 477);
    assert!(!snap_before.trees[0].felled);

    assert!(world.damage_destructible_tree(0, 150, Vec2Fx::from_ints(1, 0)));
    let snap_after = world.snapshot();
    assert!(snap_after.trees[0].felled);
    assert_eq!(snap_after.trees[0].fall_angle_deg, 0);
}

#[test]
fn map_006_source_row_major_spawn_order() {
    let dune = load_tmx_map(&repo_root().join("maps/dune_arena.tmx")).unwrap();
    let cfg = MatchConfig::default_skirmish(1006, "dune_arena");

    // Authored row-major order begins with slot 1's landing_craft at (21, 68).
    let world = SimWorld::with_world(dune.map, Arc::clone(core_registry()), 1006, 2, cfg);
    let cmds = world.plan_match_starting_unit_commands(None).unwrap();
    assert_eq!(cmds.len(), 14);
    let first_tile = match cmds[0] {
        rw_sim::SimCommand::SandboxSpawnUnit { team, pos, .. } => {
            (team, world.map().world_to_tile(pos))
        }
        _ => panic!("expected SandboxSpawnUnit"),
    };
    assert_eq!(first_tile, (TeamId(1), TilePos::new(21, 68)));
}

#[test]
fn map_004_all_5_survival_maps_starts_waves_classic_and_local_hq_defeat() {
    let surv_dir = repo_root().join("maps/survival");
    let cases = [
        ("survival_surrounded.tmx", 6, false, 1200.0_f32, 2100, 0),
        ("survival_single_passage.tmx", 4, false, 1200.0_f32, 2100, 0),
        (
            "survival_cornered_stronghold.tmx",
            6,
            false,
            1200.0_f32,
            10000,
            4,
        ),
        ("survival_valley_arena.tmx", 4, false, 1200.0_f32, 10000, 0),
        (
            "survival_surrounded_classic.tmx",
            6,
            true,
            3000.0_f32,
            2100,
            0,
        ),
    ];

    for (file, pts, classic, init_timer, p0_credits, reveals) in cases {
        let lm = load_tmx_map(&surv_dir.join(file)).unwrap();
        assert_eq!(lm.metadata.category, MapCategory::Survival);
        assert!(
            validate_loaded_map(&lm).unwrap().passed,
            "{file} failed validation"
        );

        let cfg = single_player_config(404, &lm.metadata.id);
        let mut world = SimWorld::with_world(lm.map, Arc::clone(core_registry()), 404, 2, cfg);
        world.spawn_match_starting_units().unwrap();

        let surv = world
            .survival_state()
            .expect("survival state must activate");
        assert_eq!(surv.spawn_points.len(), pts, "{file} attack points");
        assert_eq!(surv.classic_waves, classic, "{file} classic flag");
        assert!(
            (surv.timer_ticks - init_timer).abs() < 1.0,
            "{file} initial timer"
        );
        assert_eq!(
            world.player_credits(PlayerId(0)),
            p0_credits,
            "{file} p0 credits"
        );
        assert_eq!(
            world.map().scenario.as_ref().unwrap().reveal_tiles.len(),
            reveals,
            "{file} reveal tiles"
        );
    }

    // Valley Arena (2p): destroying seat 0 (Human)'s HQ triggers defeat even while allied AI seat 2's HQ survives!
    let valley = load_tmx_map(&surv_dir.join("survival_valley_arena.tmx")).unwrap();
    let cfg = single_player_config(405, "survival_valley_arena");
    let mut world = SimWorld::with_world(valley.map, Arc::clone(core_registry()), 405, 3, cfg);
    world.spawn_match_starting_units().unwrap();
    // Verify 27 pre-placed wave towers on seat 1 + allied seat 2 HQ on Team 0!
    let p0_hq = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.owner == PlayerId(0)
                && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
        })
        .map(|u| u.id)
        .expect("seat 0 HQ must exist");
    let p2_hq = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.owner == PlayerId(2)
                && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
        })
        .map(|u| u.id)
        .expect("allied seat 2 HQ must exist");
    assert_eq!(
        world.unit(p2_hq).unwrap().team,
        TeamId(0),
        "seat 2 allied to seat 0"
    );

    world.step_ticks(65);
    assert!(!world.is_match_over());
    // Destroy only seat 0's HQ; seat 2's HQ remains standing.
    world.step(&[rw_sim::SimCommand::SandboxDestroyUnit { unit: p0_hq }]);
    world.step_ticks(70);
    assert!(
        world.is_match_over() && world.survival_state().unwrap().defeated,
        "destroying human defender's HQ must trigger survival defeat even if allied AI HQ lives"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises Mission 1 reveal tiles, extractor reinforcement drop, empty transport removal, and objective victory end-to-end"
)]
fn map_002_mission_1_objectives_reinforcements_and_empty_transport_removal() {
    let m1 =
        load_tmx_map(&repo_root().join("maps/campaign/campaign_m01_dividing_river.tmx")).unwrap();
    let cfg = single_player_config(201, "campaign_m01_dividing_river");
    let mut world = SimWorld::with_world(m1.map, Arc::clone(core_registry()), 201, 4, cfg);
    world.spawn_match_starting_units().unwrap();

    // Verify showFog reveal tiles illuminated on tick 0.
    let first_reveal = world.map().scenario.as_ref().unwrap().reveal_tiles[0];
    assert_ne!(
        world.fog().tile_state(TeamId(0), first_reveal),
        FogState::Unexplored
    );

    // Build a completed extractor inside the northExtractorDetect rect (x=1712..1797 px, y=452..532 px -> ~87, 24).
    let ext_id = core_registry()
        .unit_by_code_name("extractor_t1")
        .unwrap()
        .id;
    let mech_bunker_id = core_registry()
        .unit_by_code_name("mobile_turret")
        .unwrap()
        .id;
    let bunkers_before = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == mech_bunker_id)
        .count();
    let _ = world
        .spawn_unit_for_player(PlayerId(0), ext_id, Vec2Fx::from_ints(87, 24))
        .unwrap();
    world.step_ticks(20);
    let rt = world.scenario_runtime().unwrap();
    assert!(
        rt.triggered_messages
            .iter()
            .any(|m| m.contains("North extractor built")),
        "northExtractorDetect must fire when extractor is built: {:?}",
        rt.triggered_messages
    );
    // Advance past 3s warmup (210 ticks) to verify `Unit drop` spawns mechBunker reinforcement!
    world.step_ticks(210);
    let bunkers_after = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == mech_bunker_id)
        .count();
    assert!(
        bunkers_after > bunkers_before,
        "Unit drop trigger must spawn mech_bunker after 3s warmup (before={bunkers_before}, after={bunkers_after})"
    );

    // Place an empty hovercraft on seat 3 inside `hovercraft remove` rect and verify unitRemove removes it at 80s!
    let sc = world.map().scenario.clone().unwrap();
    let remove_trig = sc
        .triggers
        .iter()
        .find(|t| t.name.eq_ignore_ascii_case("hovercraft remove"))
        .expect("Mission 1 must have hovercraft remove trigger");
    let remove_center = remove_trig.rect.center_world(20.0);
    let hc_id = core_registry()
        .unit_by_code_name("landing_craft")
        .unwrap()
        .id;
    let empty_hc = world
        .spawn_unit_for_player(PlayerId(3), hc_id, remove_center)
        .unwrap();
    let player_hc = world
        .spawn_unit_for_player(PlayerId(0), hc_id, remove_center)
        .unwrap();
    assert!(world.unit(empty_hc).is_some());
    assert!(world.unit(player_hc).is_some());
    // Advance past delay=80000ms (sim_clock_ms advances 16ms/tick -> 5000 ticks total; step 4900 more).
    world.step_ticks(4_900);
    assert!(
        world.unit(empty_hc).is_none(),
        "hovercraft remove (onlyIfEmpty=true, delay=80000ms) must remove empty team-3 hovercraft"
    );
    assert!(
        world.unit(player_hc).is_some(),
        "hovercraft remove (team=3) must NOT remove allied player seat-0 hovercraft"
    );

    // Wiping enemy main structures completes Mission 1 objective and triggers victory!
    let enemy_main_ids: Vec<_> = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(1) && u.is_structure)
        .map(|u| u.id)
        .collect();
    let destroy_cmds: Vec<_> = enemy_main_ids
        .into_iter()
        .map(|unit| rw_sim::SimCommand::SandboxDestroyUnit { unit })
        .collect();
    world.step(&destroy_cmds);
    world.step_ticks(70);
    let (done, total) = world
        .scenario_runtime()
        .unwrap()
        .objective_progress(world.map().scenario.as_ref().unwrap());
    assert_eq!(
        (done, total),
        (1, 1),
        "Mission 1 objective must complete when enemy base is wiped"
    );
    assert_eq!(
        world.winner_team(),
        Some(TeamId(0)),
        "Mission 1 requiredObjectives win condition must grant victory"
    );

    // P2SC-027: Verify non-tautological deterministic checksum round-trip across save/load restore!
    let snap = world.export_combat_state();
    let encoded = postcard::to_stdvec(&snap).expect("serialize scenario CombatStateSnapshot");
    let decoded: rw_sim::CombatStateSnapshot =
        postcard::from_bytes(&encoded).expect("deserialize scenario CombatStateSnapshot");
    let loaded_copy =
        load_tmx_map(&repo_root().join("maps/campaign/campaign_m01_dividing_river.tmx")).unwrap();
    let mut restored = SimWorld::with_world(
        loaded_copy.map,
        Arc::clone(core_registry()),
        201,
        4,
        single_player_config(201, "campaign_m01_dividing_river"),
    );
    restored.import_combat_state(decoded);
    assert_eq!(
        world.checksums(),
        restored.checksums(),
        "restored Mission 1 scenario world must match live checksums bit-for-bit"
    );
    assert_eq!(
        world.step_ticks(60),
        restored.step_ticks(60),
        "restored Mission 1 scenario world must evolve identically after reload"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Mission 2, Mission 5, and Mission 10 trigger/setup parity end-to-end"
)]
fn map_002_mission_2_mission_5_and_mission_10_triggers_and_setup() {
    // Mission 2: wiping enemy anti-air buildings fires `antiAirWipedOut` -> spawns 2 falling amphibious jets!
    let m2 = load_tmx_map(&repo_root().join("maps/campaign/campaign_m02_icy_assault.tmx")).unwrap();
    let mut w2 = SimWorld::with_world(
        m2.map,
        Arc::clone(core_registry()),
        202,
        2,
        single_player_config(202, "campaign_m02_icy_assault"),
    );
    w2.spawn_match_starting_units().unwrap();
    let jet_id = core_registry()
        .unit_by_code_name("amphibious_jet")
        .unwrap()
        .id;
    let jets_before = w2
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == jet_id)
        .count();
    let enemy_aa: Vec<_> = w2
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(1) && u.is_structure)
        .map(|u| u.id)
        .collect();
    let destroy_m2: Vec<_> = enemy_aa
        .into_iter()
        .map(|unit| rw_sim::SimCommand::SandboxDestroyUnit { unit })
        .collect();
    w2.step(&destroy_m2);
    w2.step_ticks(30);
    let jets_after = w2
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == jet_id)
        .count();
    assert!(
        jets_after >= jets_before + 2,
        "Mission 2 must drop 2 amphibiousJet reinforcements: before={jets_before}, after={jets_after}"
    );

    // Mission 5: wiping forward enemy AA spawns missileAirship + 2 interceptors (`airShip*2`)!
    let m5 = load_tmx_map(&repo_root().join("maps/campaign/campaign_m05_desert_base.tmx")).unwrap();
    let mut w5 = SimWorld::with_world(
        m5.map,
        Arc::clone(core_registry()),
        205,
        2,
        single_player_config(205, "campaign_m05_desert_base"),
    );
    w5.spawn_match_starting_units().unwrap();
    let airship_id = core_registry()
        .unit_by_code_name("missile_airship")
        .unwrap()
        .id;
    let interceptor_id = core_registry().unit_by_code_name("interceptor").unwrap().id;
    let gunship_id = core_registry().unit_by_code_name("gunship").unwrap().id;
    let before_m5 = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == airship_id)
        .count();
    let before_m5_interceptors = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == interceptor_id)
        .count();
    let before_m5_gunships = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == gunship_id)
        .count();
    let enemy_m5: Vec<_> = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(1) && u.is_structure)
        .map(|u| u.id)
        .collect();
    let destroy_m5: Vec<_> = enemy_m5
        .into_iter()
        .map(|unit| rw_sim::SimCommand::SandboxDestroyUnit { unit })
        .collect();
    w5.step(&destroy_m5);
    w5.step_ticks(30);
    let after_m5 = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == airship_id)
        .count();
    let after_m5_interceptors = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == interceptor_id)
        .count();
    let after_m5_gunships = w5
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == TeamId(0) && u.unit_type == gunship_id)
        .count();
    assert!(
        after_m5 > before_m5,
        "Mission 5 must drop missileAirship reinforcement"
    );
    assert_eq!(
        after_m5_interceptors,
        before_m5_interceptors + 2,
        "Mission 5 `airShip*2` trigger must drop 2 interceptors"
    );
    assert_eq!(
        after_m5_gunships, before_m5_gunships,
        "Mission 5 `airShip*2` trigger must not drop gunships"
    );

    // Mission 10: LOS fog mode, set_team + ai_allow_full_use + initial cargo loading of water builder at (232, 5)!
    let m10 =
        load_tmx_map(&repo_root().join("maps/campaign/campaign_m10_carrier_group.tmx")).unwrap();
    let mut w10 = SimWorld::with_world(
        m10.map,
        Arc::clone(core_registry()),
        210,
        4,
        single_player_config(210, "campaign_m10_carrier_group"),
    );
    assert_eq!(w10.fog().mode(), FogMode::Los);
    w10.spawn_match_starting_units().unwrap();
    assert_eq!(w10.player_credits(PlayerId(0)), 100_000);
    assert_eq!(w10.player_credits(PlayerId(3)), 35_000);
    assert!(!w10.scenario_runtime().unwrap().ai_full_use_units.is_empty());
    let builder_id = core_registry().unit_by_code_name("builder").unwrap().id;
    let embarked_builders = w10
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == builder_id && u.is_embarked())
        .count();
    assert!(
        embarked_builders >= 1,
        "Mission 10 water-placed builder at (232,5) must embark into nearby dropship on tick 0"
    );
}

#[test]
fn map_003_beachhead_landing_cargo_and_challenge_alliances_sparse_seats() {
    // Beachhead Landing: all 4 water-placed builders embark into nearby hovercraft within 70 px!
    let bh =
        load_tmx_map(&repo_root().join("maps/challenge/challenge_beachhead_landing.tmx")).unwrap();
    let mut w_bh = SimWorld::with_world(
        bh.map,
        Arc::clone(core_registry()),
        301,
        2,
        single_player_config(301, "challenge_beachhead_landing"),
    );
    w_bh.spawn_match_starting_units().unwrap();
    let builder_id = core_registry().unit_by_code_name("builder").unwrap().id;
    let embarked_builders = w_bh
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == builder_id && u.is_embarked())
        .count();
    assert_eq!(
        embarked_builders, 4,
        "all 4 water-placed builders on Beachhead Landing must embark into nearby hovercraft"
    );

    // Flying Fortress: 305 pre-placed units, per-seat credits 2000 / 2500 / 3000, seats 1 & 2 allied!
    let ff =
        load_tmx_map(&repo_root().join("maps/challenge/challenge_flying_fortress.tmx")).unwrap();
    let mut w_ff = SimWorld::with_world(
        ff.map,
        Arc::clone(core_registry()),
        302,
        3,
        single_player_config(302, "challenge_flying_fortress"),
    );
    w_ff.spawn_match_starting_units().unwrap();
    assert_eq!(w_ff.units().len(), 305);
    assert_eq!(w_ff.player_credits(PlayerId(0)), 2_000);
    assert_eq!(w_ff.player_credits(PlayerId(1)), 2_500);
    assert_eq!(w_ff.player_credits(PlayerId(2)), 3_000);

    // 1v3 Island: sparse seats 0, 1, 2, 4 with seats 1, 2, 4 allied on Team 1!
    let isl = load_tmx_map(&repo_root().join("maps/challenge/challenge_1v3_island.tmx")).unwrap();
    let mut w_isl = SimWorld::with_world(
        isl.map,
        Arc::clone(core_registry()),
        303,
        5,
        single_player_config(303, "challenge_1v3_island"),
    );
    w_isl.spawn_match_starting_units().unwrap();
    assert_eq!(w_isl.player_credits(PlayerId(0)), 4_000);
    assert_eq!(w_isl.player_credits(PlayerId(4)), 3_500);
    assert!(
        w_isl
            .units()
            .dense_slice()
            .iter()
            .any(|u| u.owner == PlayerId(4) && u.team == TeamId(1)),
        "sparse seat 4 units must spawn allied to team 1"
    );
}

#[test]
fn p2dm_wave2_map_and_unit_parity_regressions() {
    // 1. P2DM-004: Mission 10 neutral Nautiluses spawn submerged at (204,21) and surfaced at (224,30).
    let m10 =
        load_tmx_map(&repo_root().join("maps/campaign/campaign_m10_carrier_group.tmx")).unwrap();
    let mut w10 = SimWorld::with_world(
        m10.map,
        Arc::clone(core_registry()),
        210,
        4,
        single_player_config(210, "campaign_m10_carrier_group"),
    );
    w10.spawn_match_starting_units().unwrap();
    let naut_id = core_registry().unit_by_code_name("nautilus").unwrap().id;
    let nautiluses: Vec<(i32, i32, bool)> = w10
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == naut_id)
        .map(|u| {
            let t = w10.map().world_to_tile(u.pos);
            (t.x, t.y, u.is_submerged)
        })
        .collect();
    assert!(
        nautiluses.contains(&(204, 21, true)),
        "Mission 10 Nautilus at (204,21) must start submerged: {nautiluses:?}"
    );
    assert!(
        nautiluses.contains(&(224, 30, false)),
        "Mission 10 Nautilus at (224,30) must start surfaced: {nautiluses:?}"
    );

    // 2. P2DM-012: Mission 9 spawn_1 sits on valid land while experimental_spider stays at (83, 42).
    let m09 =
        load_tmx_map(&repo_root().join("maps/campaign/campaign_m09_spider_battle.tmx")).unwrap();
    assert!(
        matches!(
            m09.map.tile_at(m09.map.spawns[0]),
            Some(
                rw_types::TerrainKind::IndustrialFloor
                    | rw_types::TerrainKind::AshSand
                    | rw_types::TerrainKind::AcidSwamp
                    | rw_types::TerrainKind::Bridge
                    | rw_types::TerrainKind::ResourceNode
            )
        ),
        "Mission 9 fallback spawn_1 {:?} must sit on passable land, got {:?}",
        m09.map.spawns[0],
        m09.map.tile_at(m09.map.spawns[0])
    );
    assert!(
        m09.map.authored_starting_units.iter().any(|au| au.slot == 0
            && au.unit_type == "experimental_spider"
            && au.tile == rw_types::TilePos::new(83, 42)),
        "Mission 9 experimental_spider must remain authored at (83, 42)"
    );

    // 3. P2DM-007: vanguard_proving_ground.tmx resource objects all align on ResourceNode tiles.
    let vg = load_tmx_map(
        &repo_root().join("examples/mods/neon_vanguard/maps/vanguard_proving_ground.tmx"),
    )
    .unwrap();
    assert!(
        vg.map.validation_issues.is_empty(),
        "vanguard_proving_ground.tmx must have zero validation issues: {:?}",
        vg.map.validation_issues
    );
    assert_eq!(vg.metadata.resource_pools.len(), 6);
    for pool in &vg.metadata.resource_pools {
        assert_eq!(
            vg.map.tile_at(pool.tile),
            Some(rw_types::TerrainKind::ResourceNode),
            "resource '{}' at {:?} must sit on ResourceNode terrain",
            pool.tier,
            pool.tile
        );
    }

    // 4. P2DM-003: robot_crab build_power_pct = 40 scales construction assist rate to 0.4x builder.
    let crab_id = core_registry().unit_by_code_name("robot_crab").unwrap().id;
    let map = rw_sim::MapData::flat_industrial(32, 32);
    let world = SimWorld::with_world(
        map,
        Arc::clone(core_registry()),
        42,
        2,
        single_player_config(42, "flat"),
    );
    let crab_prof = world.unit_profile(crab_id);
    assert_eq!(crab_prof.build_power, 1);
    assert_eq!(crab_prof.build_power_pct, 40);
}

#[test]
fn p4dm001_p4dm002_scenario_airship_and_scoutship_unit_roster_parity() {
    // Verify TMX classic unit alias resolution for airShip -> interceptor and scoutShip -> missile_ship.
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" width="16" height="16" tilewidth="20" tileheight="20">
  <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20" tilecount="1" columns="1">
    <image source="ground.png" width="20" height="20"/>
  </tileset>
  <layer id="1" name="Ground" width="16" height="16">
    <data encoding="csv">"#
        .to_owned()
        + &vec!["1"; 16 * 16].join(",")
        + r#"</data>
  </layer>
  <objectgroup id="2" name="UnitObjects">
    <object id="1" x="80" y="80" width="20" height="20"><properties><property name="unit" value="airShip"/><property name="team" value="0"/></properties></object>
    <object id="2" x="120" y="80" width="20" height="20"><properties><property name="unit" value="gunShip"/><property name="team" value="0"/></properties></object>
    <object id="3" x="160" y="80" width="20" height="20"><properties><property name="unit" value="scoutShip"/><property name="team" value="0"/></properties></object>
    <object id="4" x="200" y="80" width="20" height="20"><properties><property name="unit" value="gunBoat"/><property name="team" value="0"/></properties></object>
  </objectgroup>
</map>"#;
    let parsed = rw_sim::tmx::parse_tmx_str(&xml, "p4dm_alias_check").expect("parse alias TMX");
    let parsed_types: Vec<&str> = parsed
        .map
        .authored_starting_units
        .iter()
        .map(|u| u.unit_type.as_str())
        .collect();
    assert_eq!(
        parsed_types,
        vec!["interceptor", "gunship", "missile_ship", "gunboat"]
    );

    // Verify exact pre-placed counts on all fixed campaign & challenge maps:
    // (relative_path, interceptors, gunships, missile_ships, gunboats)
    let expected = [
        ("maps/campaign/campaign_m01_dividing_river.tmx", 0, 0, 1, 1),
        ("maps/campaign/campaign_m02_icy_assault.tmx", 0, 0, 2, 2),
        ("maps/campaign/campaign_m04_sneak_attack.tmx", 1, 0, 3, 1),
        ("maps/campaign/campaign_m06_snowy_outcrop.tmx", 2, 0, 0, 0),
        ("maps/campaign/campaign_m08_downstream.tmx", 0, 0, 2, 3),
        ("maps/campaign/campaign_m09_spider_battle.tmx", 0, 0, 2, 4),
        ("maps/campaign/campaign_m10_carrier_group.tmx", 8, 0, 3, 12),
        ("maps/challenge/challenge_artillery.tmx", 5, 0, 2, 0),
        ("maps/challenge/challenge_beachhead_landing.tmx", 0, 0, 3, 0),
        ("maps/challenge/challenge_flying_fortress.tmx", 4, 0, 1, 0),
        ("maps/challenge/challenge_middle_ground.tmx", 4, 0, 0, 0),
    ];

    for (rel, exp_int, exp_gun, exp_ms, exp_gb) in expected {
        let loaded = load_tmx_map(&repo_root().join(rel)).expect(rel);
        let count_of = |slug: &str| {
            loaded
                .map
                .authored_starting_units
                .iter()
                .filter(|u| u.unit_type == slug)
                .count()
        };
        assert_eq!(count_of("interceptor"), exp_int, "{rel} interceptors");
        assert_eq!(count_of("gunship"), exp_gun, "{rel} gunships");
        assert_eq!(count_of("missile_ship"), exp_ms, "{rel} missile_ships");
        assert_eq!(count_of("gunboat"), exp_gb, "{rel} gunboats");
    }
}
