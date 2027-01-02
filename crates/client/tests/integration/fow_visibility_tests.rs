//! Comprehensive Fog-of-War & Visibility Parity tests for `rw-client`.
//!
//! Verifies all Stage 5B client/HUD/minimap/input/replay/audio `FoW` invariants:
//! 1. Build-placement ghost over `FogState::Unexplored` ALWAYS returns `UNEXPLORED TERRITORY`
//!    (even directly over a hidden `ResourceNode`, shoreline, or enemy building), while
//!    `FogState::Explored` checks only static rules without revealing hidden enemy structures.
//! 2. `OrderRipple` shows own clicks into pitch-black shroud and hides enemy clicks on visible tiles.
//! 3. Cloaked `actor_stealth` VFX & SFX are suppressed without `stealth_detect` and shown with
//!    `stealth_detect` (while friendly cloaked units always render/play).
//! 4. `RememberedStructure` appears in `RenderSnapshot.fog_ghosts` in explored fog and vanishes
//!    when re-scouted empty, plus `SandboxRevealFog` lifts shroud even without `overlays.reveal_all_fog`.
//! 5. Post-match `match_outcome.is_some()` reveals all fog across battlefield, minimap, and hover;
//!    Replay `observer_team` switcher switches `active_viewer_team()` and authentic fog perspective.
//! 6. `FogMode::{None, Regular, Los}` round-trips through Skirmish & MP lobby setup into `MatchConfig`
//!    and over lobby beacons/config sync.
//! 7. `FogTemporalSmoother` converges smoothly without unexplored drift and snaps on reset;
//!    `sample_minimap_block` preserves narrow corridors & scouted nodes without leaking shroud;
//!    enemy nuke launch NEVER leaks fogged aim coordinates via Spacebar jump!

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;

use super::common;

use rw_client::adapters::{
    ModBridge, ReplayArchive, SmartPathBridge, build_tactical_arena, resolve_unit_type,
};
use rw_client::audio::{SfxCue, SynthAudioEngine};
use rw_client::hud::sample_minimap_block;
use rw_client::input::{CommandMode, vec2_from_f32};
use rw_client::match_runner::{MatchOutcome, MatchRunner};
use rw_client::snapshot_bridge::{
    ClientOverlayData, FogTemporalSmoother, build_render_snapshot,
    build_render_snapshot_from_world_snap,
};
use rw_client::state::{GameModeKind, SkirmishSetupState};
use rw_render::{Camera2D, FogVisibility, RenderFogGrid, RenderQuality};
use rw_sim::{
    ExplosionTier, FogState, SimCommand, VisualEffectKind, VisualEffectSnapshot,
    default_cyberpunk_registry, unit_ids,
};
use rw_types::{
    AngleFx, BiomeKind, Fixed, FogMode, Formation, MatchConfig, OrderId, PlayerCommand, PlayerId,
    Rgba8, RoutePolicy, TeamId, TerrainKind, TilePos, WeaponVisualStyle,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn core_mods_and_reg() -> (ModBridge, Arc<rw_types::BakedRegistry>) {
    let mods = ModBridge::load_from_dir(workspace_root().join("mods"));
    let reg = mods.active_registry();
    (mods, reg)
}

#[test]
#[allow(clippy::too_many_lines)]
fn p0_build_ghost_blocks_unexplored_resource_nodes_and_hides_explored_enemy_buildings() {
    let (_mods, reg) = core_mods_and_reg();
    let mut map = build_tactical_arena(
        "fow_build_ghost_fairness",
        "FoW Build Ghost Fairness",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    // Place a hidden ResourceNode and DeepWater tile deep inside unexplored shroud
    let hidden_node_tile = TilePos::new(50, 50);
    let hidden_water_tile = TilePos::new(52, 50);
    let hidden_land_tile = TilePos::new(54, 50);
    map.map
        .set_tile(hidden_node_tile, TerrainKind::ResourceNode);
    map.map.set_tile(hidden_water_tile, TerrainKind::DeepWater);
    map.map
        .set_tile(hidden_land_tile, TerrainKind::IndustrialFloor);

    let mut cfg = MatchConfig::default_skirmish(9001, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    let extractor_ty =
        resolve_unit_type(&reg, &["extractor_t1", "extractor"], unit_ids::EXTRACTOR_T1);
    let sea_fac_ty = resolve_unit_type(
        &reg,
        &["sea_factory_t1", "sea_factory"],
        unit_ids::LAND_FACTORY,
    );
    let land_fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);

    assert_eq!(
        runner.world.fog().tile_state(TeamId(0), hidden_node_tile),
        FogState::Unexplored
    );

    // Sweeping Extractor over an UNEXPLORED ResourceNode MUST return `UNEXPLORED TERRITORY`
    // (NEVER turning green or returning "MUST PLACE ON RESOURCE NODE" on shroud!)
    let node_world = runner.world.map().tile_to_world_center(hidden_node_tile);
    let water_world = runner.world.map().tile_to_world_center(hidden_water_tile);
    let land_world = runner.world.map().tile_to_world_center(hidden_land_tile);

    for (structure_ty, pos) in [
        (extractor_ty, [node_world.x.to_f32(), node_world.y.to_f32()]),
        (extractor_ty, [land_world.x.to_f32(), land_world.y.to_f32()]),
        (sea_fac_ty, [water_world.x.to_f32(), water_world.y.to_f32()]),
        (land_fac_ty, [land_world.x.to_f32(), land_world.y.to_f32()]),
    ] {
        runner.input.mode = CommandMode::BuildPlacement(structure_ty);
        runner
            .input
            .update_build_ghost_with_rules(&runner.world, pos, true);
        let ghost = runner.input.build_ghost.expect("build ghost populated");
        assert!(
            !ghost.valid,
            "Build ghost over Unexplored shroud MUST be invalid"
        );
        assert_eq!(
            ghost.invalid_reason,
            Some("UNEXPLORED TERRITORY"),
            "Build ghost over Unexplored shroud MUST ALWAYS return UNEXPLORED TERRITORY"
        );
    }

    // Now scout the area, remove the scout so tiles become Explored (not Visible),
    // and spawn a hidden enemy LandFactory on `hidden_land_tile` and Extractor on `hidden_node_tile`.
    let scout = runner
        .world
        .spawn_unit(
            TeamId(0),
            tank_ty,
            vec2_from_f32([land_world.x.to_f32(), land_world.y.to_f32() - 2.0]),
        )
        .expect("spawn scout");
    runner.step_single_tick(RenderQuality::High);
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: scout });
    common::step_through_los_sweep(&mut runner, hidden_land_tile, 111);
    assert_eq!(
        runner.world.fog().tile_state(TeamId(0), hidden_node_tile),
        FogState::Explored
    );

    // Spawn hidden enemy buildings AFTER vision left -> still hidden in Explored fog!
    let _enemy_fac = runner
        .world
        .spawn_unit(TeamId(1), land_fac_ty, land_world)
        .expect("spawn hidden enemy factory");
    let _enemy_ext = runner
        .world
        .spawn_unit(TeamId(1), extractor_ty, node_world)
        .expect("spawn hidden enemy extractor");
    runner.step_single_tick(RenderQuality::High);

    // Explored open land with hidden enemy factory MUST remain valid (no probing leak!)
    runner.input.mode = CommandMode::BuildPlacement(land_fac_ty);
    runner.input.update_build_ghost_with_rules(
        &runner.world,
        [land_world.x.to_f32(), land_world.y.to_f32()],
        true,
    );
    assert!(
        runner.input.build_ghost.expect("ghost").valid,
        "Hidden enemy factory on Explored tile MUST NOT flip build ghost red"
    );

    // Explored ResourceNode with hidden enemy extractor MUST remain valid (no probing leak!)
    runner.input.mode = CommandMode::BuildPlacement(extractor_ty);
    runner.input.update_build_ghost_with_rules(
        &runner.world,
        [node_world.x.to_f32(), node_world.y.to_f32()],
        true,
    );
    assert!(
        runner.input.build_ghost.expect("ghost").valid,
        "Hidden enemy extractor on Explored resource node MUST NOT flip build ghost red"
    );
}

#[test]
fn p1_order_ripple_shows_own_clicks_in_shroud_and_hides_enemy_clicks_on_visible_tiles() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "fow_order_ripple",
        "FoW Order Ripple",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(9002, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let own_tank = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([10.5, 10.5]))
        .expect("spawn own tank");
    let enemy_tank = runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([14.5, 10.5]))
        .expect("spawn enemy tank in sight");
    runner.step_single_tick(RenderQuality::High);

    // Pitch-black Unexplored target for Team 0's click, and Visible tile for Team 1's click!
    let unexplored_dest = vec2_from_f32([56.5, 56.5]);
    let visible_dest = vec2_from_f32([12.5, 10.5]);
    assert_eq!(
        runner
            .world
            .fog()
            .tile_state(TeamId(0), runner.world.map().world_to_tile(unexplored_dest)),
        FogState::Unexplored
    );
    assert_eq!(
        runner
            .world
            .fog()
            .tile_state(TeamId(0), runner.world.map().world_to_tile(visible_dest)),
        FogState::Visible
    );

    // Issue Team 0 MoveSquad into pitch-black shroud AND Team 1 MoveSquad onto Team 0's Visible tile!
    runner.enqueue_command(SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: OrderId(10),
        squad_id: None,
        units: vec![own_tank],
        destination: unexplored_dest,
        policy: RoutePolicy::Direct,
        formation: Formation::TanksFront,
        queued: false,
    });
    runner.enqueue_command(SimCommand::MoveSquad {
        team: TeamId(1),
        order_id: OrderId(11),
        squad_id: None,
        units: vec![enemy_tank],
        destination: visible_dest,
        policy: RoutePolicy::Direct,
        formation: Formation::TanksFront,
        queued: false,
    });
    runner.step_single_tick(RenderQuality::High);

    let snap = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert!(
        snap.order_ripples
            .iter()
            .any(|r| (r.pos[0] - 56.5).abs() < 0.25 && (r.pos[1] - 56.5).abs() < 0.25),
        "Team 0's OWN click into pitch-black unexplored shroud MUST show its OrderRipple"
    );
    assert!(
        snap.order_ripples
            .iter()
            .all(|r| (r.pos[0] - 12.5).abs() > 0.5 || (r.pos[1] - 10.5).abs() > 0.5),
        "Team 1's enemy OrderRipple on a Visible tile MUST NEVER leak to Team 0!"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p1_cloaked_vfx_and_sfx_suppressed_without_detector_and_shown_with_detector() {
    let (_mods, base_reg) = core_mods_and_reg();
    // Core `spy_drone` is non-stealth; enable `is_stealth` on a cloned test registry
    // prototype to verify cloaked enemy VFX & death SFX suppression without a detector!
    let mut reg_owned = (*base_reg).clone();
    if let Some(proto) = reg_owned
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with("spy_drone"))
    {
        proto.traits.is_stealth = Some(true);
    }
    let reg = Arc::new(reg_owned);
    let map = build_tactical_arena(
        "fow_stealth_vfx_sfx",
        "FoW Stealth VFX SFX",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(9003, &map.id);
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let watch_tower_ty = resolve_unit_type(&reg, &["watch_tower_t1"], unit_ids::AA_TURRET);
    let spy_drone_ty = resolve_unit_type(&reg, &["spy_drone"], unit_ids::GUNSHIP);

    // Place a friendly tank (normal sight, NO stealth_detect) seeing `(32.5, 32.5)`.
    let visible_pos = vec2_from_f32([32.5, 32.5]);
    let _scout_tank = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([28.5, 32.5]))
        .expect("spawn scout tank");
    for _ in 0..8 {
        runner.step_single_tick(RenderQuality::High);
    }
    let vis_tile = runner.world.map().world_to_tile(visible_pos);
    assert_eq!(
        runner.world.fog().tile_state(TeamId(0), vis_tile),
        FogState::Visible
    );
    assert!(
        !runner
            .world
            .fog()
            .is_tile_stealth_detected(TeamId(0), vis_tile),
        "Tank alone must not grant stealth detection at (32, 32)"
    );

    // 1. Test ALL 6 VFX kinds with `actor_stealth: true` from enemy Team 1 on the Visible tile!
    let mut sim_snap = runner.world.snapshot();
    sim_snap.active_effects.clear();
    let stealth_effects = vec![
        VisualEffectSnapshot {
            kind: VisualEffectKind::MuzzleFlash {
                pos: visible_pos,
                angle: AngleFx::ZERO,
                style: WeaponVisualStyle::PlasmaBolt,
            },
            age_ticks: 0,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        },
        VisualEffectSnapshot {
            kind: VisualEffectKind::LightningArc {
                from: visible_pos,
                to: vec2_from_f32([30.5, 32.5]),
                seed: 7,
            },
            age_ticks: 0,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        },
        VisualEffectSnapshot {
            kind: VisualEffectKind::FlameStream {
                from: visible_pos,
                to: vec2_from_f32([30.5, 32.5]),
            },
            age_ticks: 0,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        },
        VisualEffectSnapshot {
            kind: VisualEffectKind::BeamFlash {
                from: visible_pos,
                to: vec2_from_f32([30.5, 32.5]),
                color: Rgba8::from_rgb(0x00, 0xFF, 0xFF),
                width: Fixed::from_ratio(1, 4),
            },
            age_ticks: 0,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        },
        VisualEffectSnapshot {
            kind: VisualEffectKind::Explosion {
                pos: visible_pos,
                radius: Fixed::from_int(2),
                tier: ExplosionTier::Medium,
            },
            age_ticks: 0,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        },
        VisualEffectSnapshot {
            kind: VisualEffectKind::WaterWake {
                pos: visible_pos,
                angle: AngleFx::ZERO,
                is_dive: false,
            },
            age_ticks: 0,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        },
    ];
    sim_snap.active_effects.extend(stealth_effects.clone());

    // Without detector -> ZERO enemy cloaked VFX leak!
    let hidden_snap = build_render_snapshot_from_world_snap(
        &runner.world,
        &sim_snap,
        &reg,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert_eq!(hidden_snap.muzzle_flashes.len(), 0);
    assert_eq!(hidden_snap.beams.len(), 0);
    assert_eq!(hidden_snap.flame_streams.len(), 0);
    assert_eq!(hidden_snap.explosions.len(), 0);
    assert_eq!(hidden_snap.water_wakes.len(), 0);

    // Own team's cloaked VFX ALWAYS show (even without detector)!
    let mut own_snap_in = sim_snap.clone();
    for fx in &mut own_snap_in.active_effects {
        fx.actor_team = Some(TeamId(0));
    }
    let own_snap = build_render_snapshot_from_world_snap(
        &runner.world,
        &own_snap_in,
        &reg,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert_eq!(own_snap.muzzle_flashes.len(), 1);
    assert_eq!(own_snap.beams.len(), 2);
    assert_eq!(own_snap.flame_streams.len(), 1);
    assert_eq!(own_snap.explosions.len(), 1);
    assert_eq!(own_snap.water_wakes.len(), 1);

    // 2. Test cloaked enemy unit death SFX WITHOUT detector -> MUST NOT play Explosion SFX!
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    runner.input.camera.center = [32.5, 32.5];
    let hidden_spy = runner
        .world
        .spawn_unit(TeamId(1), spy_drone_ty, visible_pos)
        .expect("spawn cloaked enemy spy drone");
    assert!(
        runner.world.unit(hidden_spy).expect("spy").is_stealth,
        "spy_drone must be stealth-cloaked"
    );
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: hidden_spy });
    runner.advance(
        1.0 / 60.0 + 0.001,
        RenderQuality::High,
        &mut path_bridge,
        &mut audio,
    );
    assert_ne!(
        audio.last_cue,
        Some(SfxCue::Explosion),
        "Cloaked enemy unit dying without stealth_detect MUST NOT leak Explosion SFX!"
    );

    // 3. Now add a friendly Watch Tower (detects_stealth_range = 22.0) covering (32.5, 32.5)!
    let _detector = runner
        .world
        .spawn_unit(TeamId(0), watch_tower_ty, vec2_from_f32([26.5, 32.5]))
        .expect("spawn watch tower detector");
    for _ in 0..8 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert!(
        runner
            .world
            .fog()
            .is_tile_stealth_detected(TeamId(0), vis_tile),
        "Watch Tower must provide stealth_detect coverage at (32, 32)"
    );

    // With detector -> ALL 6 cloaked enemy VFX ARE now shown!
    let detected_snap = build_render_snapshot_from_world_snap(
        &runner.world,
        &sim_snap,
        &reg,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert_eq!(detected_snap.muzzle_flashes.len(), 1);
    assert_eq!(detected_snap.beams.len(), 2);
    assert_eq!(detected_snap.flame_streams.len(), 1);
    assert_eq!(detected_snap.explosions.len(), 1);
    assert_eq!(detected_snap.water_wakes.len(), 1);

    // And cloaked enemy death SFX WITH detector DOES play Explosion SFX!
    audio.last_cue = None;
    let detected_spy = runner
        .world
        .spawn_unit(TeamId(1), spy_drone_ty, visible_pos)
        .expect("spawn detected cloaked spy drone");
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: detected_spy });
    runner.advance(
        1.0 / 60.0 + 0.001,
        RenderQuality::High,
        &mut path_bridge,
        &mut audio,
    );
    assert_eq!(
        audio.last_cue,
        Some(SfxCue::Explosion),
        "Detected cloaked enemy death MUST emit Explosion SFX"
    );

    // 4. Test cloaked enemy WeaponFiredEvent SFX (`actor_stealth == true`) using `STEALTH_STRIKER`:
    //    Fires in normal sight WITHOUT detector -> must NOT emit weapon SFX!
    //    Then add a stealth detector (`COMBAT_ENGINEER`) -> weapon SFX DOES emit!
    let cyber_reg = Arc::new(default_cyberpunk_registry());
    let mut cfg_shot = MatchConfig::default_skirmish(9033, &map.id);
    cfg_shot.elevation_tactics = true;
    cfg_shot.set_fog_mode(FogMode::Los);
    let mut shot_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&cyber_reg),
        cfg_shot,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    shot_runner.step_single_tick(RenderQuality::High);
    shot_runner.input.camera.center = [32.5, 32.5];
    let target_unit = shot_runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([29.5, 32.5]))
        .expect("spawn target tank");
    let stealth_shooter = shot_runner
        .world
        .spawn_unit(
            TeamId(1),
            unit_ids::STEALTH_STRIKER,
            vec2_from_f32([33.5, 32.5]),
        )
        .expect("spawn stealth striker");
    assert!(
        shot_runner
            .world
            .unit(stealth_shooter)
            .expect("stealth striker")
            .is_stealth
    );
    shot_runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: vec![stealth_shooter],
            target: target_unit,
            queued: false,
        },
    });
    let mut audio_no_det = SynthAudioEngine::default();
    let mut path_bridge_shot = SmartPathBridge::new(true, false);
    for _ in 0..40 {
        shot_runner.advance(
            1.0 / 60.0 + 0.001,
            RenderQuality::High,
            &mut path_bridge_shot,
            &mut audio_no_det,
        );
    }
    assert!(
        audio_no_det.last_cue.is_none(),
        "Cloaked enemy WeaponFiredEvent without detector MUST NOT leak weapon SFX (got {:?})",
        audio_no_det.last_cue
    );

    // Now add a friendly stealth detector (`COMBAT_ENGINEER`) covering `(33.5, 32.5)` -> weapon SFX DOES play!
    let _det = shot_runner
        .world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            vec2_from_f32([31.5, 32.5]),
        )
        .expect("spawn stealth detector");
    let mut audio_with_det = SynthAudioEngine::default();
    let mut heard_weapon = false;
    for _ in 0..90 {
        shot_runner.advance(
            1.0 / 60.0 + 0.001,
            RenderQuality::High,
            &mut path_bridge_shot,
            &mut audio_with_det,
        );
        if audio_with_det.last_cue.is_some() {
            heard_weapon = true;
            break;
        }
    }
    assert!(
        heard_weapon,
        "Detected cloaked enemy firing MUST emit spatial weapon SFX"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p1_remembered_structure_fog_ghosts_and_sandbox_reveal_fog_lift_shroud() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "fow_memory_ghosts",
        "FoW Memory Ghosts",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(9004, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let enemy_tile = TilePos::new(48, 48);
    let enemy_pos = runner.world.map().tile_to_world_center(enemy_tile);

    // Spawn enemy factory in unexplored fog -> not remembered yet!
    let enemy_fac = runner
        .world
        .spawn_unit(TeamId(1), fac_ty, enemy_pos)
        .expect("spawn enemy factory");
    runner.step_single_tick(RenderQuality::High);
    let snap0 = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert_eq!(snap0.fog_ghosts.len(), 0);

    // Scout reveals the enemy factory -> live RenderUnit visible, NO ghost while actively Visible!
    let scout = runner
        .world
        .spawn_unit(
            TeamId(0),
            tank_ty,
            vec2_from_f32([enemy_pos.x.to_f32() - 3.0, enemy_pos.y.to_f32()]),
        )
        .expect("spawn scout");
    for _ in 0..8 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(
        runner.world.fog().tile_state(TeamId(0), enemy_tile),
        FogState::Visible
    );
    let snap_visible = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert!(
        snap_visible.units.iter().any(|u| u.id == enemy_fac),
        "Live enemy factory must appear while tile is Visible"
    );
    assert!(
        snap_visible.fog_ghosts.is_empty(),
        "Ghost must NOT double-render while tile is actively Visible"
    );

    // The first LOS sweep after the scout dies replaces the live unit with a ghost.
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: scout });
    common::step_through_los_sweep(&mut runner, enemy_tile, 111);
    let snap_explored = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert!(
        snap_explored.units.iter().all(|u| u.id != enemy_fac),
        "Live enemy factory must be hidden once vision leaves"
    );
    let ghost = snap_explored
        .fog_ghosts
        .iter()
        .find(|g| g.unit_type == fac_ty && g.team == TeamId(1))
        .expect("RememberedStructure must appear in snapshot.fog_ghosts when tile is Explored");
    assert!((ghost.pos[0] - enemy_pos.x.to_f32()).abs() < 0.05);
    assert!((ghost.pos[1] - enemy_pos.y.to_f32()).abs() < 0.05);
    assert_ne!(ghost.code_name, "");

    // Destroy enemy factory while tile is still Explored -> ghost MUST persist until re-scouted!
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: enemy_fac });
    for _ in 0..8 {
        runner.step_single_tick(RenderQuality::High);
    }
    let snap_still_memory = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert!(
        snap_still_memory
            .fog_ghosts
            .iter()
            .any(|g| g.unit_type == fac_ty && g.team == TeamId(1)),
        "Fog memory ghost must persist while enemy building dies unseen in explored fog"
    );

    // Re-scout empty tile -> remembered ghost MUST vanish!
    let scout2 = runner
        .world
        .spawn_unit(
            TeamId(0),
            tank_ty,
            vec2_from_f32([enemy_pos.x.to_f32() - 3.0, enemy_pos.y.to_f32()]),
        )
        .expect("spawn second scout");
    for _ in 0..8 {
        runner.step_single_tick(RenderQuality::High);
    }
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: scout2 });
    common::step_through_los_sweep(&mut runner, enemy_tile, 111 + 261);
    let snap_cleared = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData::default(),
    );
    assert!(
        snap_cleared.fog_ghosts.is_empty(),
        "Ghost must vanish permanently once empty tile is re-scouted"
    );

    // SandboxRevealFog lifts shroud cleanly EVEN when `overlays.reveal_all_fog == false`!
    runner.enqueue_command(SimCommand::SandboxRevealFog {
        team: TeamId(0),
        enabled: true,
    });
    runner.step_single_tick(RenderQuality::High);
    assert!(runner.world.fog().is_reveal_all(TeamId(0)));
    let snap_sandbox_reveal = build_render_snapshot(
        &runner.world,
        TeamId(0),
        Camera2D::default(),
        RenderQuality::High,
        1.0,
        &ClientOverlayData {
            reveal_all_fog: false,
            ..ClientOverlayData::default()
        },
    );
    assert!(
        snap_sandbox_reveal.fog.is_none(),
        "SandboxRevealFog MUST lift snapshot.fog shroud even when overlays.reveal_all_fog == false"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p1_post_match_reveal_and_replay_team_perspective_switcher() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "fow_postmatch_replay",
        "FoW Postmatch Replay",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(9005, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    for _ in 0..10 {
        runner.step_single_tick(RenderQuality::High);
    }

    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let hidden_enemy = runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([56.5, 56.5]))
        .expect("spawn shrouded enemy");
    runner.refresh_snapshot_now(RenderQuality::High);
    assert!(runner.curr_snapshot.fog.is_some());
    assert!(!runner.effective_reveal_all_fog());
    assert!(
        runner
            .curr_snapshot
            .units
            .iter()
            .all(|u| u.id != hidden_enemy),
        "Before match ends, shrouded enemy must stay hidden"
    );

    // 1. Post-match Victory/Defeat/Draw automatically lifts ALL fog for "CONTINUE / INSPECT"!
    for outcome in [
        MatchOutcome::Victory {
            winner_team: TeamId(0),
        },
        MatchOutcome::Defeat {
            winner_team: Some(TeamId(1)),
        },
        MatchOutcome::Draw,
    ] {
        runner.force_match_outcome(outcome);
        assert!(runner.is_observer_reveal_all());
        assert!(runner.effective_reveal_all_fog());
        runner.refresh_snapshot_now(RenderQuality::High);
        assert!(
            runner.curr_snapshot.fog.is_none(),
            "Post-match outcome {outcome:?} MUST lift fog shroud"
        );
        assert!(
            runner
                .curr_snapshot
                .units
                .iter()
                .any(|u| u.id == hidden_enemy),
            "Post-match outcome {outcome:?} MUST reveal previously shrouded enemy units"
        );
    }

    // 2. Export `.rwr` replay and test ALL | T0 | T1 perspective switcher + backward scrub persistence!
    let archive: ReplayArchive = runner.export_replay_archive();
    let mut replay =
        MatchRunner::start_replay(&map, Arc::clone(&reg), archive, RenderQuality::High);
    replay.scrub_replay_to_tick(8, RenderQuality::High);
    assert_eq!(replay.participating_teams(), vec![TeamId(0), TeamId(1)]);

    // Default Replay perspective is ALL (full reveal)
    assert!(replay.replay.observer_reveal_fog);
    assert!(replay.curr_snapshot.fog.is_none());
    let all_unit_count = replay.curr_snapshot.units.len();
    assert!(all_unit_count >= 2);

    // Switch to Team 0 authentic FoW perspective
    replay.set_replay_perspective(Some(TeamId(0)), RenderQuality::High);
    assert!(!replay.replay.observer_reveal_fog);
    assert_eq!(replay.active_viewer_team(), TeamId(0));
    assert!(replay.curr_snapshot.fog.is_some());
    assert!(
        replay
            .curr_snapshot
            .units
            .iter()
            .any(|u| u.team == TeamId(0)),
        "Team 0 perspective must show Team 0's own units"
    );
    assert!(
        replay
            .curr_snapshot
            .units
            .iter()
            .all(|u| u.team == TeamId(0)),
        "Team 0 perspective on a 64x64 map at tick 8 must hide shrouded Team 1 base"
    );

    // Switch to Team 1 authentic FoW perspective
    replay.set_replay_perspective(Some(TeamId(1)), RenderQuality::High);
    assert!(!replay.replay.observer_reveal_fog);
    assert_eq!(replay.active_viewer_team(), TeamId(1));
    assert!(replay.curr_snapshot.fog.is_some());
    assert!(
        replay
            .curr_snapshot
            .units
            .iter()
            .any(|u| u.team == TeamId(1)),
        "Team 1 perspective must show Team 1's own units"
    );
    assert!(
        replay
            .curr_snapshot
            .units
            .iter()
            .all(|u| u.team == TeamId(1)),
        "Team 1 perspective on a 64x64 map at tick 8 must hide shrouded Team 0 base"
    );

    // Backward scrub MUST preserve `replay.observer_team == TeamId(1)` and `!observer_reveal_fog`!
    replay.scrub_replay_to_tick(2, RenderQuality::High);
    assert_eq!(replay.active_viewer_team(), TeamId(1));
    assert!(!replay.replay.observer_reveal_fog);
    assert!(replay.curr_snapshot.fog.is_some());

    // Switch back to ALL
    replay.set_replay_perspective(None, RenderQuality::High);
    assert!(replay.replay.observer_reveal_fog);
    assert!(replay.curr_snapshot.fog.is_none());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all fog modes plus MP roster validation"
)]
fn p1_fog_modes_none_regular_los_roundtrip_skirmish_mp_and_beacons() {
    let (_mods, reg) = core_mods_and_reg();
    let map = build_tactical_arena(
        "fow_modes_roundtrip",
        "FoW Modes Roundtrip",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );

    // 1. SkirmishSetupState -> MatchConfig -> SimWorld round-trip for all 3 FogModes
    for mode in [FogMode::None, FogMode::Regular, FogMode::Los] {
        let setup = SkirmishSetupState {
            fog_mode: mode,
            ..SkirmishSetupState::default()
        };
        let cfg = setup.to_match_config(&map.id, map.biome);
        assert_eq!(cfg.effective_fog_mode(), mode);
        assert_eq!(cfg.fog_mode, Some(mode));

        let runner = MatchRunner::start_match(
            &map,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        assert_eq!(runner.world.fog().mode(), mode);
        assert_eq!(runner.world.config().effective_fog_mode(), mode);

        // Typed LAN beacon & Nostr kind 30720 announcement round-trip without mutating `room_name`.
        let kp = rw_net::NostrKeypair::from_secret_bytes([0x47; 32]).expect("nostr keypair");
        let now_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_secs();
        let make_ann = |p2p_mode, addr: &str, room_name: &str, fog_mode| {
            let ticket = rw_types::RoomTicket {
                version: rw_types::ROOM_TICKET_VERSION,
                room_code: String::from("FOG-RT1"),
                host_peer: kp.peer_id(),
                mode: p2p_mode,
                direct_addrs: vec![addr.to_owned()],
                nostr_relays: Vec::new(),
                cert_fingerprint: [0x22; 32],
                map_hash: map.content_hash,
                mod_registry_hash: reg.content_hash,
            };
            rw_net::LobbyAnnouncement {
                room_code: String::from("FOG-RT1"),
                room_name: room_name.to_owned(),
                host_name: String::from("Commander"),
                host_peer: kp.peer_id(),
                map_id: map.id.clone(),
                biome: map.biome,
                fog_mode,
                player_count: 1,
                max_players: 2,
                map_hash: map.content_hash,
                mod_bundle_hash: reg.content_hash,
                quic_addr: addr.to_owned(),
                ticket_rw1: ticket.encode_rw1().expect("encode ticket"),
                timestamp_unix_s: now_s,
            }
        };
        let lan_ann = make_ann(
            rw_types::P2pMode::LanDiscovery,
            "192.168.1.44:37780",
            "Commander // Dual Ridge",
            mode,
        );
        let decoded_lan = rw_net::decode_beacon(&rw_net::encode_beacon(&lan_ann).unwrap()).unwrap();
        assert_eq!(decoded_lan.fog_mode, mode);
        assert_eq!(decoded_lan.room_name, "Commander // Dual Ridge");

        let nostr_ann = make_ann(
            rw_types::P2pMode::NostrP2p,
            "203.0.113.44:37780",
            "Commander // Dual Ridge",
            mode,
        );
        let nostr_ev = rw_net::sign_lobby_announcement(&kp, &nostr_ann, now_s).unwrap();
        let decoded_nostr = rw_net::parse_lobby_announcement(&nostr_ev).unwrap();
        assert_eq!(decoded_nostr.fog_mode, mode);
        assert_eq!(decoded_nostr.room_name, "Commander // Dual Ridge");
    }

    // Literal `room_name = "Battle [FOG:LOS]"` stays verbatim and NEVER overrides typed `FogMode::None`.
    {
        let kp = rw_net::NostrKeypair::from_secret_bytes([0x48; 32]).expect("nostr keypair");
        let now_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("unix epoch")
            .as_secs();
        let lan_ticket = rw_types::RoomTicket {
            version: rw_types::ROOM_TICKET_VERSION,
            room_code: String::from("FOG-LIT1"),
            host_peer: kp.peer_id(),
            mode: rw_types::P2pMode::LanDiscovery,
            direct_addrs: vec![String::from("192.168.1.45:37780")],
            nostr_relays: Vec::new(),
            cert_fingerprint: [0x22; 32],
            map_hash: map.content_hash,
            mod_registry_hash: reg.content_hash,
        };
        let lan_tricky = rw_net::LobbyAnnouncement {
            room_code: String::from("FOG-LIT1"),
            room_name: String::from("Battle [FOG:LOS]"),
            host_name: String::from("Commander"),
            host_peer: kp.peer_id(),
            map_id: map.id.clone(),
            biome: map.biome,
            fog_mode: FogMode::None,
            player_count: 1,
            max_players: 2,
            map_hash: map.content_hash,
            mod_bundle_hash: reg.content_hash,
            quic_addr: String::from("192.168.1.45:37780"),
            ticket_rw1: lan_ticket.encode_rw1().unwrap(),
            timestamp_unix_s: now_s,
        };
        let decoded_lan =
            rw_net::decode_beacon(&rw_net::encode_beacon(&lan_tricky).unwrap()).unwrap();
        assert_eq!(decoded_lan.room_name, "Battle [FOG:LOS]");
        assert_eq!(decoded_lan.fog_mode, FogMode::None);

        let nostr_ticket = rw_types::RoomTicket {
            mode: rw_types::P2pMode::NostrP2p,
            direct_addrs: vec![String::from("203.0.113.45:37780")],
            ..lan_ticket
        };
        let nostr_tricky = rw_net::LobbyAnnouncement {
            quic_addr: String::from("203.0.113.45:37780"),
            ticket_rw1: nostr_ticket.encode_rw1().unwrap(),
            ..lan_tricky
        };
        let nostr_ev = rw_net::sign_lobby_announcement(&kp, &nostr_tricky, now_s).unwrap();
        let decoded_nostr = rw_net::parse_lobby_announcement(&nostr_ev).unwrap();
        assert_eq!(decoded_nostr.room_name, "Battle [FOG:LOS]");
        assert_eq!(decoded_nostr.fog_mode, FogMode::None);
    }

    // 2. FogMode::Regular keeps explored tiles permanently Visible after scout leaves!
    let reg_setup = SkirmishSetupState {
        fog_mode: FogMode::Regular,
        ..SkirmishSetupState::default()
    };
    let reg_cfg = reg_setup.to_match_config(&map.id, map.biome);
    let mut reg_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        reg_cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let scout = reg_runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([44.5, 44.5]))
        .expect("spawn scout");
    reg_runner.step_single_tick(RenderQuality::High);
    reg_runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: scout });
    for _ in 0..8 {
        reg_runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(
        reg_runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(44, 44)),
        FogState::Visible,
        "FogMode::Regular must keep explored tiles permanently Visible"
    );
    assert_eq!(
        reg_runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(62, 62)),
        FogState::Unexplored,
        "FogMode::Regular must keep untouched tiles Unexplored"
    );

    // 3. Multiplayer lobby `active_lobby_fog_mode` overrides local skirmish default into MatchConfig!
    // Also verify A0222: an incomplete guest roster (<2 connected peers) defers launch instead of
    // fabricating synthetic Human + AI seats, and a subsequent valid roster launches cleanly.
    let (mut app, _tmp_data) = common::isolated_client_app("fow_mp_lobby_fog");
    app.skirmish.fog_mode = FogMode::Los;
    app.net.active_lobby_fog_mode = Some(FogMode::Regular);
    app.launch_multiplayer_with_params(None, Some(4242));
    assert!(
        app.net
            .status_message
            .contains("Waiting for complete multiplayer roster"),
        "A0222: incomplete guest roster must defer launch without fabricating seats, got {:?}",
        app.net.status_message
    );
    app.net.roster = vec![
        rw_net::LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: rw_types::PeerId([1; 32]),
            player_name: String::from("Host"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        rw_net::LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: rw_types::PeerId([2; 32]),
            player_name: String::from("Guest"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];
    app.launch_multiplayer_with_params(None, Some(4242));
    assert_eq!(
        app.runner.world.config().effective_fog_mode(),
        FogMode::Regular,
        "MP launch MUST honor synced active_lobby_fog_mode into MatchConfig & SimWorld"
    );
    assert_eq!(app.runner.world.fog().mode(), FogMode::Regular);

    // 4. Live QUIC typed LobbyRulesSync / StartMatch.rules carries FogMode exclusively;
    //    legacy LobbyChat `[RW_LOBBY_CFG]fog=...` text MUST NOT override synced fog mode.
    let mod_hash = [0x42; 32];
    let mut host_net = rw_client::NetBridge::new(Vec::new(), &map, mod_hash);
    host_net.stun_enabled = false;
    let ticket = host_net
        .host_room(rw_types::P2pMode::DirectTicket, &map, mod_hash)
        .expect("host fog room");

    let mut guest_net = rw_client::NetBridge::new(Vec::new(), &map, mod_hash);
    guest_net.stun_enabled = false;
    guest_net
        .connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("guest connects");

    for _ in 0..80 {
        host_net.poll_network_events();
        guest_net.poll_network_events();
        if host_net.connected_peer_count() == 1 && guest_net.roster.len() == 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host_net.connected_peer_count(), 1);

    let mut regular_rules = host_net.lobby_rules().clone();
    regular_rules.fog_mode = FogMode::Regular;
    host_net.set_lobby_rules(regular_rules);
    for _ in 0..60 {
        host_net.poll_network_events();
        guest_net.poll_network_events();
        if guest_net.lobby_rules().fog_mode == FogMode::Regular {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(guest_net.lobby_rules().fog_mode, FogMode::Regular);
    assert_eq!(guest_net.active_lobby_fog_mode, Some(FogMode::Regular));

    // Sending a legacy `[RW_LOBBY_CFG]fog=none` string over LobbyChat must NOT mutate fog mode.
    host_net.send_lobby_chat("[RW_LOBBY_CFG]fog=none");
    for _ in 0..30 {
        host_net.poll_network_events();
        guest_net.poll_network_events();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        guest_net.lobby_rules().fog_mode,
        FogMode::Regular,
        "LobbyChat fog text must not alter typed lobby_rules.fog_mode"
    );
    assert_eq!(
        guest_net.active_lobby_fog_mode,
        Some(FogMode::Regular),
        "LobbyChat fog text must not alter active_lobby_fog_mode"
    );

    // Host StartMatch delivers mandatory MatchRulesSync directly into Guest state.
    let mut none_rules = host_net.lobby_rules().clone();
    none_rules.fog_mode = FogMode::None;
    host_net.set_lobby_rules(none_rules);
    host_net.send_start_match(9999, map.id.clone());
    let mut guest_launch = None;
    for _ in 0..80 {
        host_net.poll_network_events();
        guest_net.poll_network_events();
        if let Some(launch) = guest_net.take_pending_match_launch() {
            guest_launch = Some(launch);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(guest_launch, Some((Some(map.id.clone()), Some(9999))));
    assert_eq!(guest_net.lobby_rules().fog_mode, FogMode::None);
    assert_eq!(guest_net.active_lobby_fog_mode, Some(FogMode::None));

    host_net.close_room();
    guest_net.close_room();
}

#[test]
#[allow(clippy::too_many_lines)]
fn p2_temporal_fog_smoother_minimap_sampling_and_safe_nuke_spacebar_jump() {
    // 1. FogTemporalSmoother: snaps on init/reset, smoothly lerps transitions, never drifts unexplored!
    let mut smoother = FogTemporalSmoother::new();
    let grid0 = RenderFogGrid {
        width: 2,
        height: 2,
        cell_size: 1.0,
        cells: vec![
            FogVisibility::Unexplored as u8,
            FogVisibility::Explored as u8,
            FogVisibility::Visible as u8,
            FogVisibility::Unexplored as u8,
        ],
    };
    let snap0 = smoother
        .update(Some(&grid0), 1.0 / 60.0)
        .expect("initial snap")
        .to_vec();
    assert_eq!(
        snap0,
        vec![0, 128, 255, 0],
        "First update must snap immediately"
    );

    // Transition cell 0: 0 -> 255, cell 2: 255 -> 128, cell 3 stays 0 (Unexplored)
    let grid1 = RenderFogGrid {
        width: 2,
        height: 2,
        cell_size: 1.0,
        cells: vec![
            FogVisibility::Visible as u8,
            FogVisibility::Explored as u8,
            FogVisibility::Explored as u8,
            FogVisibility::Unexplored as u8,
        ],
    };
    let mid = smoother
        .update(Some(&grid1), 1.0 / 60.0)
        .expect("smooth step")
        .to_vec();
    assert!(
        mid[0] > 0 && mid[0] < 255,
        "Unexplored->Visible transition must interpolate smoothly, got {}",
        mid[0]
    );
    assert!(
        mid[2] > 128 && mid[2] < 255,
        "Visible->Explored transition must interpolate smoothly, got {}",
        mid[2]
    );
    assert_eq!(mid[3], 0, "Unexplored shroud MUST remain locked at exact 0");

    // After ~0.6s at 60 FPS, converges cleanly to exact targets
    for _ in 0..45 {
        let _ = smoother.update(Some(&grid1), 1.0 / 60.0);
    }
    let converged = smoother.snapshot_bytes(4).expect("converged bytes");
    assert_eq!(converged, vec![255, 128, 128, 0]);

    // Reset snaps instantaneously on next update (even with dt = 0.0)
    smoother.reset();
    let snapped_back = smoother
        .update(Some(&grid0), 0.0)
        .expect("post-reset snap")
        .to_vec();
    assert_eq!(snapped_back, vec![0, 128, 255, 0]);

    // 2. Minimap block downsampling (`sample_minimap_block`):
    //    - Pure unexplored 4x4 block containing hidden ResourceNode -> stays Unexplored!
    //    - Narrow explored corridor in same 4x4 block -> Explored, NEVER picking unexplored node!
    //    - Scouted ResourceNode inside 4x4 block -> prioritized over IndustrialFloor!
    let (_mods, reg) = core_mods_and_reg();
    let mut map = build_tactical_arena(
        "fow_minimap_and_nuke",
        "FoW Minimap & Nuke",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    // Block A: (40..44, 40..44) with a ResourceNode at (43, 43)
    for y in 40..44 {
        for x in 40..44 {
            map.map
                .set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    map.map
        .set_tile(TilePos::new(43, 43), TerrainKind::ResourceNode);

    let mut cfg = MatchConfig::default_skirmish(9006, &map.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    // Pure unexplored block containing hidden ResourceNode at (43, 43)
    let (k_unexp, f_unexp) = sample_minimap_block(
        runner.world.map(),
        runner.world.fog(),
        TeamId(0),
        false,
        40,
        40,
        4,
        4,
    )
    .expect("valid block");
    assert_eq!(f_unexp, FogState::Unexplored);
    assert_ne!(
        k_unexp,
        TerrainKind::ResourceNode,
        "Unexplored block MUST NEVER leak hidden ResourceNode"
    );

    // Reveal the entire 4x4 block with a scout -> ResourceNode at (43, 43) MUST be prioritized!
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let _scout = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([42.5, 42.5]))
        .expect("spawn scout");
    runner.step_single_tick(RenderQuality::High);
    let (k_vis, f_vis) = sample_minimap_block(
        runner.world.map(),
        runner.world.fog(),
        TeamId(0),
        false,
        40,
        40,
        4,
        4,
    )
    .expect("valid block");
    assert_eq!(f_vis, FogState::Visible);
    assert_eq!(
        k_vis,
        TerrainKind::ResourceNode,
        "Priority-terrain downsampling MUST preserve scouted ResourceNode inside 4x4 block"
    );

    // 3. Safe Nuke Spacebar Jump:
    //    Enemy silo in Unexplored shroud fires at an Unexplored target -> NukeWarning plays,
    //    but `input.last_event_world_pos` MUST NOT leak the fogged target coordinate!
    let silo_ty = resolve_unit_type(&reg, &["nuke_launcher"], unit_ids::NUKE_SILO);

    // Fresh match with Team 0 at bottom-left and shrouded enemy silo at top-right (58, 58)
    let mut cfg2 = MatchConfig::default_skirmish(9007, &map.id);
    cfg2.set_fog_mode(FogMode::Los);
    let mut nuke_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg2,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    nuke_runner.step_single_tick(RenderQuality::High);

    let enemy_silo_pos = vec2_from_f32([58.5, 58.5]);
    // Must exceed Nuke Launcher `min_range = 22.5` tiles (`24.0` tiles away) while staying Unexplored!
    let fogged_nuke_target = vec2_from_f32([34.5, 58.5]);
    assert_eq!(
        nuke_runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(58, 58)),
        FogState::Unexplored
    );
    assert_eq!(
        nuke_runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(34, 58)),
        FogState::Unexplored
    );

    let enemy_silo = nuke_runner
        .world
        .spawn_unit(TeamId(1), silo_ty, enemy_silo_pos)
        .expect("spawn shrouded enemy silo");
    nuke_runner.enqueue_command(SimCommand::SandboxStockpileOrdnance {
        unit: enemy_silo,
        count: 2,
    });
    nuke_runner.step_single_tick(RenderQuality::High);
    nuke_runner.input.last_event_world_pos = None;
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    // Enemy fires nuke at a shrouded tile -> warning plays after 210t launch prep, Spacebar jump stays None!
    nuke_runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::LaunchNuke {
            silo: enemy_silo,
            target: fogged_nuke_target,
        },
    });
    for _ in 0..220 {
        nuke_runner.advance(
            1.0 / 60.0 + 0.001,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
        if audio.last_cue == Some(SfxCue::NukeWarning) {
            break;
        }
    }
    assert_eq!(
        audio.last_cue,
        Some(SfxCue::NukeWarning),
        "Global nuclear launch warning SFX must still play"
    );
    assert!(
        nuke_runner.input.last_event_world_pos.is_none(),
        "Enemy nuke targeting fogged territory from shrouded silo MUST NOT leak aim tile via Spacebar!"
    );

    // Enemy fires second nuke at Team 0's VISIBLE tile -> Spacebar jump DOES record visible target!
    let visible_target = nuke_runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0))
        .expect("team 0 unit")
        .pos;
    assert_eq!(
        nuke_runner.world.fog().tile_state(
            TeamId(0),
            nuke_runner.world.map().world_to_tile(visible_target)
        ),
        FogState::Visible
    );
    audio.last_cue = None;
    nuke_runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::LaunchNuke {
            silo: enemy_silo,
            target: visible_target,
        },
    });
    for _ in 0..220 {
        nuke_runner.advance(
            1.0 / 60.0 + 0.001,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
        if nuke_runner.input.last_event_world_pos.is_some() {
            break;
        }
    }
    let recorded = nuke_runner
        .input
        .last_event_world_pos
        .expect("Visible incoming nuke target MUST record Spacebar tactical jump");
    assert!((recorded[0] - visible_target.x.to_f32()).abs() < 0.25);
    assert!((recorded[1] - visible_target.y.to_f32()).abs() < 0.25);

    // 4. Minimap block downsampling with narrow 1-tile Explored corridor next to an Unexplored
    //    ResourceNode MUST reveal the Explored corridor WITHOUT leaking the Unexplored node!
    let mut map_narrow = build_tactical_arena(
        "fow_narrow_corridor",
        "FoW Narrow Corridor",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    for y in 40..44 {
        for x in 40..44 {
            map_narrow
                .map
                .set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    // Put ResourceNode at far corner (43, 43) and stamp only (40, 40) visible via a 1-tile check
    map_narrow
        .map
        .set_tile(TilePos::new(43, 43), TerrainKind::ResourceNode);
    let mut fog_narrow = rw_sim::FogOfWar::with_mode(&map_narrow.map, 2, FogMode::Los);
    fog_narrow.begin_refresh();
    fog_narrow.stamp_observer(
        TeamId(0),
        map_narrow.map.tile_to_world_center(TilePos::new(40, 40)),
        Fixed::from_int(1),
        Fixed::ZERO,
        Fixed::ZERO,
    );
    assert_eq!(
        fog_narrow.tile_state(TeamId(0), TilePos::new(40, 40)),
        FogState::Visible
    );
    assert_eq!(
        fog_narrow.tile_state(TeamId(0), TilePos::new(43, 43)),
        FogState::Unexplored
    );
    let (k_corridor, f_corridor) =
        sample_minimap_block(&map_narrow.map, &fog_narrow, TeamId(0), false, 40, 40, 4, 4)
            .expect("corridor block");
    assert_eq!(f_corridor, FogState::Visible);
    assert_eq!(
        k_corridor,
        TerrainKind::IndustrialFloor,
        "Narrow visible tile in 4x4 block MUST NOT leak unexplored ResourceNode in the same block"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p3cu_002_isolated_per_player_fog_closes_minimap_ghost_vfx_audio_nuke_rally_and_socket_leaks() {
    let (_mods, reg) = core_mods_and_reg();
    let mut map_entry = build_tactical_arena(
        "p3cu002_isolated_fog",
        "P3CU-002 Isolated Fog",
        BiomeKind::NeonRidge,
        80,
        80,
        2,
    );
    map_entry.map.scenario = Some(rw_sim::map::MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        ..Default::default()
    });
    // Place two allied players (Player 0 and Player 1) on TeamId(0) at opposite corners, plus an enemy on TeamId(1).
    let mut cfg = MatchConfig::default_skirmish(3002, &map_entry.id);
    cfg.set_fog_mode(FogMode::Los);
    cfg.elevation_tactics = true;
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1-Ally"),
            control: rw_types::PlayerControl::Human,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2-Enemy"),
            control: rw_types::PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    assert!(
        !runner.world.shares_fog_with_allies(),
        "mission map with share_fog_with_allies=false must isolate per-player fog"
    );

    // Capture initial spawn unit IDs so we can replace them cleanly WITHOUT triggering match-over
    let initial_destroy_cmds: Vec<_> = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .map(|u| SimCommand::SandboxDestroyUnit { unit: u.id })
        .collect();

    let builder_ty = common::require_unit_type(&reg, &["builder"]);
    let turret_ty = common::require_unit_type(&reg, &["turret_t1"]);
    let factory_ty = common::require_unit_type(&reg, &["land_factory_t1", "land_factory"]);
    let tank_ty = common::require_unit_type(&reg, &["tank"]);
    let radar_ty = common::require_unit_type(&reg, &["watch_tower_t1", "radar"]);
    let spider_ty = common::require_unit_type(&reg, &["modular_spider"]);
    let enemy_silo_ty = common::require_unit_type(&reg, &["nuke_launcher"]);

    let p0_tile = TilePos::new(10, 10);
    let ally_tile = TilePos::new(64, 64);
    let p0_builder = runner
        .world
        .spawn_unit_for_player(
            PlayerId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(p0_tile),
        )
        .expect("spawn P0 builder");
    let p0_factory = runner
        .world
        .spawn_unit_for_player(
            PlayerId(0),
            factory_ty,
            map_entry.map.tile_to_world_center(TilePos::new(14, 10)),
        )
        .expect("spawn P0 factory");
    let p1_ally_unit = runner
        .world
        .spawn_unit_for_player(
            PlayerId(1),
            tank_ty,
            map_entry.map.tile_to_world_center(ally_tile),
        )
        .expect("spawn P1 ally tank");
    // Give P1 a stealth detector at ally_tile too (so team-wide stealth_detect is active there, NOT P0!)
    let _p1_radar = runner
        .world
        .spawn_unit_for_player(
            PlayerId(1),
            radar_ty,
            map_entry.map.tile_to_world_center(TilePos::new(62, 64)),
        )
        .expect("spawn P1 radar");
    let enemy_silo = runner
        .world
        .spawn_unit_for_player(
            PlayerId(2),
            enemy_silo_ty,
            map_entry.map.tile_to_world_center(TilePos::new(72, 72)),
        )
        .expect("spawn enemy silo");
    // Now remove only the initial spawn units so both teams remain alive and fog refreshes cleanly
    runner.world.step(&initial_destroy_cmds);
    runner.step_single_tick(RenderQuality::High);

    assert_eq!(
        runner.world.player_fog_tile_state(PlayerId(0), ally_tile),
        FogState::Unexplored
    );
    assert_eq!(
        runner.world.player_fog_tile_state(PlayerId(1), ally_tile),
        FogState::Visible
    );

    // (a) Minimap: P0 sees Unexplored at ally-only tile; P1 sees Visible
    let (_, _, p0_minimap_fog) = rw_client::hud::sample_minimap_block_for_world(
        &runner.world,
        TeamId(0),
        Some(PlayerId(0)),
        false,
        false,
        usize::try_from(ally_tile.x).unwrap(),
        usize::try_from(ally_tile.y).unwrap(),
        1,
        1,
    )
    .expect("p0 minimap block");
    let (_, _, p1_minimap_fog) = rw_client::hud::sample_minimap_block_for_world(
        &runner.world,
        TeamId(0),
        Some(PlayerId(1)),
        false,
        false,
        usize::try_from(ally_tile.x).unwrap(),
        usize::try_from(ally_tile.y).unwrap(),
        1,
        1,
    )
    .expect("p1 minimap block");
    assert_eq!(
        p0_minimap_fog,
        FogState::Unexplored,
        "P3CU-002: minimap MUST NOT leak ally-only vision under isolated per-player fog"
    );
    assert_eq!(p1_minimap_fog, FogState::Visible);

    // (b) Build ghost validation & per-cell overlays at ally-only tile must return Unexplored for P0
    runner.input.local_player = PlayerId(0);
    runner.input.local_team = TeamId(0);
    runner.input.selected.clear();
    runner.input.selected.insert(p0_builder);
    runner.input.mode = CommandMode::BuildPlacement(turret_ty);
    let ally_world = map_entry.map.tile_to_world_center(ally_tile);
    runner.input.update_build_ghost(
        &runner.world,
        [ally_world.x.to_f32(), ally_world.y.to_f32()],
    );
    let ghost = runner.input.build_ghost.expect("build ghost populated");
    assert!(
        !ghost.valid,
        "P3CU-002: build ghost over ally-only explored tile must be rejected for isolated P0"
    );
    assert_eq!(ghost.invalid_reason, Some("UNEXPLORED TERRITORY"));

    let cells = rw_client::input::evaluate_build_ghost_cells_for_viewer(
        &runner.world,
        TeamId(0),
        Some(PlayerId(0)),
        false,
        false,
        turret_ty,
        ally_tile,
        &[],
    );
    assert!(
        cells
            .iter()
            .all(|c| c.state == rw_client::input::BuildCellState::Unexplored),
        "P3CU-002: per-cell build ghost overlay must mark ally-only tiles Unexplored for P0"
    );

    // (c) Snapshot bridge: ally-only stealth VFX & ally rally target must NOT leak to P0
    runner.world.unit_mut(p0_factory).unwrap().rally_target = Some(p1_ally_unit);
    let mut sim_snap = runner.world.snapshot();
    sim_snap.active_effects.push(VisualEffectSnapshot {
        kind: VisualEffectKind::MuzzleFlash {
            pos: ally_world,
            angle: AngleFx::ZERO,
            style: WeaponVisualStyle::PlasmaBolt,
        },
        age_ticks: 0,
        max_ticks: 6,
        actor_team: Some(TeamId(1)),
        actor_stealth: true,
        actor_pos: Some(ally_world),
    });
    sim_snap.active_effects.push(VisualEffectSnapshot {
        kind: VisualEffectKind::Explosion {
            pos: ally_world,
            radius: Fixed::from_int(2),
            tier: ExplosionTier::Medium,
        },
        age_ticks: 0,
        max_ticks: 8,
        actor_team: Some(TeamId(0)),
        actor_stealth: true,
        actor_pos: Some(ally_world),
    });
    let mut overlays = ClientOverlayData {
        viewer_player: Some(PlayerId(0)),
        ..Default::default()
    };
    overlays.selected_units.insert(p0_factory);
    let render_snap = build_render_snapshot_from_world_snap(
        &runner.world,
        &sim_snap,
        &reg,
        TeamId(0),
        Camera2D::new([32.0, 32.0], 20.0),
        RenderQuality::High,
        1.0,
        &overlays,
    );
    assert!(
        render_snap.muzzle_flashes.is_empty(),
        "P3CU-002: enemy stealth VFX detected only by ally P1 must NOT leak to isolated P0"
    );
    assert!(
        render_snap.explosions.is_empty(),
        "P3CU-002: ally stealth VFX outside P0 sight/detection must NOT leak to isolated P0"
    );
    assert!(
        render_snap.rally_lines.is_empty(),
        "P3CU-002: rally line to shrouded ally unit must NOT leak under isolated per-player fog"
    );

    // (d) MatchRunner spatial audio / nuke-jump: enemy nuke launched at ally_tile must NOT leak jump pos to P0
    runner.world.unit_mut(enemy_silo).unwrap().stored_nukes = 1;
    runner.input.last_event_world_pos = None;
    runner.enqueue_command(SimCommand::Player {
        player: PlayerId(2),
        command: PlayerCommand::LaunchNuke {
            silo: enemy_silo,
            target: ally_world,
        },
    });
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    for _ in 0..4 {
        runner.advance(
            1.0 / 60.0 + 0.001,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
    }
    assert!(
        runner.input.last_event_world_pos.is_none(),
        "P3CU-002: nuke launch onto ally-only visible tile must NOT leak Spacebar jump coordinate to isolated P0"
    );

    // (e) Paused Sandbox `FOG: ON` (`suppress_sim_reveal_all == true`) blocks shrouded modular socket picking
    let mut sb_cfg = MatchConfig::default_skirmish(30021, &map_entry.id);
    sb_cfg.set_fog_mode(FogMode::Los);
    let mut sb_runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        sb_cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    sb_runner.step_single_tick(RenderQuality::High);
    let spider = sb_runner
        .world
        .spawn_unit(
            TeamId(1),
            spider_ty,
            map_entry.map.tile_to_world_center(TilePos::new(50, 50)),
        )
        .expect("spawn enemy modular spider");
    let scout = sb_runner
        .world
        .spawn_unit(
            TeamId(0),
            tank_ty,
            map_entry.map.tile_to_world_center(TilePos::new(10, 10)),
        )
        .expect("spawn friendly tank");
    sb_runner.world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(1),
        spider,
        slot_index: 5,
        action: rw_types::ModularSlotAction::Install(rw_types::ModularSlotKind::ShieldGen),
    }]);
    sb_runner.world.step_ticks(1200);
    // Pause Sandbox and toggle Fog: On (`suppress_sim_reveal_all == true`) BEFORE the sim ticks!
    sb_runner.paused = true;
    sb_runner.set_sandbox_fog_disabled(false, RenderQuality::High);
    assert!(sb_runner.suppress_sim_reveal_all());

    let socket_pos = sb_runner
        .world
        .unit(spider)
        .unwrap()
        .modular_slot_world_pos(5);
    let socket_pt = [socket_pos.x.to_f32(), socket_pos.y.to_f32()];
    sb_runner.input.selected.clear();
    sb_runner.input.selected.insert(scout);
    let out = sb_runner.input.right_click_order(
        &mut sb_runner.world,
        &mut path_bridge,
        socket_pt,
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(
        !out.commands.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::AttackTarget { .. }
                    | PlayerCommand::AttackAttachment { .. },
                ..
            }
        )),
        "P3CU-002: paused Sandbox FOG: ON must block shrouded enemy modular socket picking (got {:?})",
        out.commands
    );
}

#[test]
fn p3cu_006_paused_sandbox_revealed_map_fog_on_preserves_explored_minimap_and_build_ghost() {
    let (_mods, reg) = core_mods_and_reg();
    let map_entry = build_tactical_arena(
        "p3cu006_revealed_sb",
        "P3CU-006 Revealed Sandbox",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(3006, &map_entry.id);
    cfg.set_fog_mode(FogMode::Los);
    cfg.revealed_map = true;
    let mut runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    // Sandbox starts with fog disabled (`reveal_all = true` in sim); pause and enable Fog: On
    // so `suppress_sim_reveal_all()` becomes `true` before the pending `SandboxRevealFog` ticks.
    runner.step_single_tick(RenderQuality::High);
    runner.paused = true;
    runner.set_sandbox_fog_disabled(false, RenderQuality::High);
    assert!(runner.suppress_sim_reveal_all());

    let far_tile = TilePos::new(48, 48);
    assert!(runner.world.fog().is_terrain_revealed());

    // 1. Minimap must render `Explored` (dimmed terrain), NOT `Unexplored` solid black shroud!
    let (_, _, minimap_fog) = rw_client::hud::sample_minimap_block_for_world(
        &runner.world,
        TeamId(0),
        Some(PlayerId(0)),
        false,
        true,
        usize::try_from(far_tile.x).unwrap(),
        usize::try_from(far_tile.y).unwrap(),
        1,
        1,
    )
    .expect("minimap block");
    assert_eq!(
        minimap_fog,
        FogState::Explored,
        "P3CU-006: paused Sandbox with revealed_map=true + FOG: ON must render Explored on minimap"
    );

    // 2. Build ghost candidate on out-of-sight revealed tile must be Valid (not UNEXPLORED TERRITORY)
    let builder_ty = common::require_unit_type(&reg, &["builder"]);
    let turret_ty = common::require_unit_type(&reg, &["turret_t1"]);
    let builder = runner
        .world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(8, 8)),
        )
        .expect("spawn builder");
    runner.world.set_player_credits(PlayerId(0), 50_000);
    runner.input.selected.clear();
    runner.input.selected.insert(builder);
    runner.input.mode = CommandMode::BuildPlacement(turret_ty);
    let far_world = map_entry.map.tile_to_world_center(far_tile);
    runner
        .input
        .update_build_ghost(&runner.world, [far_world.x.to_f32(), far_world.y.to_f32()]);
    let ghost = runner.input.build_ghost.expect("build ghost");
    assert!(
        ghost.valid,
        "P3CU-006: paused Sandbox with revealed_map=true + FOG: ON must allow build ghost on revealed tile (got {:?})",
        ghost.invalid_reason
    );
}
