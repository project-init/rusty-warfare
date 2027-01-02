//! Wave 18 Stage 18A visual & renderer regression tests:
//! 1. `[UI P2-1a]` `heavy_tank` compact secondary AA pod (`MegaTankAaPod`, no overlapping main cannon).
//! 2. `[UI P2-1b]` `flame_mech` single centered upper torso + two independent mirrored left/right
//!    arm flamer turrets (`MechFlame` / `MechFlameRight`) with aligned flame muzzle flashes.
//! 3. `[UI P2-1c]` Grounded walker legs guard (`SUB_WALKER_LEGS` suppressed for airborne
//!    `flying_mech`, elevated units `altitude >= 0.25`, submerged `nautilus`, and deployed
//!    bunker `mobile_turret`, while undeployed `mobile_turret` walks cleanly without foundation pad).
//! 4. `[UI P2-1d]` `anti_nuke_defense` ice-blue defensive ready pulse (`[0.20, 0.80, 1.0]`) vs
//!    `nuke_launcher` crimson pulse (`[1.0, 0.14, 0.42]`) across CPU and GPU.
//! 5. `[UI P2-2]` World-space `production_progress` bar on all non-factory producers
//!    (`command_center`, `carrier`, `flying_fortress`, `nautilus`, `heavy_missile_ship`) and
//!    upgrading/reverting structures (`extractor_*`, `fabricator_*`, `turret_*`, `laser_defense_*`),
//!    stacked cleanly with zero overlap against HP, shield, and `special_charge_frac` bars.

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::float_cmp
)]

use std::collections::HashMap;

use rw_render::batch::{
    KIND_ORDNANCE, KIND_OVERLAY, KIND_SHADOW_GLOW, KIND_TURRET, KIND_UNIT_HULL, SUB_DEPLOY_RING,
    SUB_DIVE_RIPPLE, SUB_FOUNDATION_PAD, SUB_MUZZLE_FLASH, SUB_STATUS_BAR, SUB_STRUCTURE_PULSE,
    SUB_WALKER_LEGS,
};
use rw_render::unit_atlas::{FIRST_CUSTOM_TILE, FIRST_TURRET_TILE, TILE_SIZE, fnv1a_64};
use rw_render::{
    Camera2D, ChassisShape, MuzzleFlashStyle, RenderQuality, RenderSnapshot, RenderTurret,
    RenderUnit, TurretArchetype, UnitAtlas, interpolate_snapshots, prepare_frame,
    prepare_frame_with_unit_names, render_snapshot_software, render_snapshot_to_rgba,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, MoveDomain, PERF_BUDGETS, StrategicIcon, TeamId, TerrainKind, Tick,
    UnitId,
};

use crate::sample_rgba;

fn mean_rgb_channel_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff_sum = 0_u64;
    let mut px_count = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        diff_sum += u64::from(pa[0].abs_diff(pb[0]))
            + u64::from(pa[1].abs_diff(pb[1]))
            + u64::from(pa[2].abs_diff(pb[2]));
        px_count += 1;
    }
    if px_count == 0 {
        return 0.0;
    }
    diff_sum as f64 / (px_count as f64 * 3.0)
}

fn tile_pixel_at_local(tile_rgba: &[u8], lx: f32, ly: f32) -> [u8; 4] {
    let px = (64.0 + lx * 60.0)
        .round()
        .clamp(0.0, (TILE_SIZE - 1) as f32) as u32;
    let py = (64.0 + ly * 60.0)
        .round()
        .clamp(0.0, (TILE_SIZE - 1) as f32) as u32;
    sample_rgba(tile_rgba, TILE_SIZE, px, py)
}

#[test]
fn w18_heavy_tank_secondary_turret_uses_compact_aa_pod_without_overlapping_main_cannon() {
    let atlas = UnitAtlas::generate_default();
    let entry = atlas
        .entry_by_slug("heavy_tank")
        .expect("heavy_tank atlas entry");
    assert_eq!(
        entry.turret_tile,
        Some(TurretArchetype::HeavyTank.tile_index()),
        "heavy_tank primary turret must remain HeavyTank"
    );
    assert_eq!(
        entry.secondary_turret_tile,
        Some(TurretArchetype::MegaTankAaPod.tile_index()),
        "heavy_tank secondary turret must use compact MegaTankAaPod instead of duplicating HeavyTank"
    );
    assert_ne!(entry.turret_tile, entry.secondary_turret_tile);

    let radius = 0.75_f32;
    let heavy_tank = RenderUnit {
        id: UnitId::new(10, 0),
        code_name: "core:heavy_tank".to_owned(),
        team: TeamId(0),
        pos: [16.0, 16.0],
        heading: 0.25,
        radius,
        tier: 2,
        chassis_shape: ChassisShape::HeavyTank,
        turrets: vec![
            RenderTurret {
                offset: [0.0, 0.0],
                angle: 0.25,
                barrel_length: 0.90,
                recoil: 0.25,
                muzzle_flash: 0.85,
                muzzle_style: MuzzleFlashStyle::Cannon,
                ..Default::default()
            },
            RenderTurret {
                offset: [0.20, 0.20],
                angle: -0.95,
                barrel_length: 0.90,
                recoil: 0.50,
                muzzle_flash: 0.85,
                muzzle_style: MuzzleFlashStyle::Missile,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let snap = RenderSnapshot {
        tick: Tick(10),
        time_secs: 1.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 48.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![heavy_tank],
        ..Default::default()
    };

    let prep = prepare_frame(&snap, 256, 256);
    assert!(prep.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let turrets: Vec<_> = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .collect();
    let flashes: Vec<_> = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
        .collect();

    assert_eq!(turrets.len(), 2, "heavy_tank must emit 2 distinct turrets");
    assert_eq!(flashes.len(), 2, "heavy_tank must emit 2 muzzle flashes");
    assert_eq!(
        turrets[0].subkind(),
        TurretArchetype::HeavyTank.tile_index()
    );
    assert_eq!(
        turrets[1].subkind(),
        TurretArchetype::MegaTankAaPod.tile_index()
    );
    assert!(
        turrets[1].transform[2] < turrets[0].transform[2] * 0.70,
        "heavy_tank secondary AA pod extent ({}) must stay compact compared to primary turret ({})",
        turrets[1].transform[2],
        turrets[0].transform[2]
    );
    assert!(
        (turrets[1].transform[2] - (radius * 0.52)).abs() < 0.02,
        "heavy_tank AA pod extent must equal ~0.52 * radius"
    );

    // Verify HUD thumbnail + GPU/CPU pixel parity.
    let thumb = atlas.compose_unit_thumbnail_rgba("heavy_tank", [0x00, 0xF0, 0xFF], 64);
    assert_eq!(thumb.len(), 64 * 64 * 4);
    assert!(
        thumb
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 200)
            .count()
            > 1_000
    );

    let (cpu_rgba, cpu_stats) = render_snapshot_software(&snap, 256, 256);
    let (gpu_rgba, gpu_stats) = render_snapshot_to_rgba(&snap, 256, 256).expect("heavy_tank GPU");
    assert_eq!(cpu_stats.draw_calls, gpu_stats.draw_calls);
    assert!(
        mean_rgb_channel_diff(&cpu_rgba, &gpu_rgba) < 4.5,
        "heavy_tank dual-turret GPU/CPU parity diverged"
    );
}

#[test]
fn w18_flame_mech_single_centered_torso_and_independent_twin_flamer_arms() {
    let atlas = UnitAtlas::generate_default();
    assert_eq!(TurretArchetype::COUNT, 69);
    assert!(
        usize::from(FIRST_TURRET_TILE) + TurretArchetype::COUNT <= usize::from(FIRST_CUSTOM_TILE),
        "all 69 bespoke turret sprites must stay strictly below FIRST_CUSTOM_TILE"
    );

    let entry = atlas
        .entry_by_slug("flame_mech")
        .expect("flame_mech atlas entry");
    assert_eq!(
        entry.turret_at(0),
        None,
        "slot 0 torso_pivot (can_shoot=false) must not paint a duplicate turret"
    );
    assert_eq!(
        entry.turret_at(1),
        Some(TurretArchetype::MechFlame.tile_index())
    );
    assert_eq!(
        entry.turret_at(2),
        Some(TurretArchetype::MechFlameRight.tile_index())
    );

    // 1. Chassis tile must contain the single centered upper torso + glowing central reactor core!
    let hull_tile = atlas.extract_tile_rgba(entry.chassis_tile);
    let torso_core = tile_pixel_at_local(&hull_tile, -0.06, 0.0);
    assert!(
        torso_core[2] >= 200 && torso_core[3] >= 240,
        "flame_mech hull must paint the single centered upper torso reactor core (got {torso_core:?})"
    );

    // 2. Left & right arm turret tiles must be distinct mirrored single-arm gauntlets with NO
    //    bulky duplicated upper torso at y = ±0.36!
    let left_arm = atlas.extract_tile_rgba(TurretArchetype::MechFlame.tile_index());
    let right_arm = atlas.extract_tile_rgba(TurretArchetype::MechFlameRight.tile_index());
    assert_ne!(
        fnv1a_64(&left_arm),
        fnv1a_64(&right_arm),
        "left and right flame_mech arm gauntlets must be mirrored (distinct chirality)"
    );

    // No duplicated torso body protruding out to (±0.38) around the shoulder pivot.
    assert_eq!(
        tile_pixel_at_local(&left_arm, -0.12, -0.38)[3],
        0,
        "left arm turret must not paint a full duplicated torso"
    );
    assert_eq!(
        tile_pixel_at_local(&left_arm, -0.12, 0.38)[3],
        0,
        "left arm turret must not paint a full duplicated torso"
    );
    assert_eq!(
        tile_pixel_at_local(&right_arm, -0.12, -0.38)[3],
        0,
        "right arm turret must not paint a full duplicated torso"
    );
    assert_eq!(
        tile_pixel_at_local(&right_arm, -0.12, 0.38)[3],
        0,
        "right arm turret must not paint a full duplicated torso"
    );

    // Centered flamer barrel + glowing igniter nozzle must be opaque along y = 0.0.
    assert!(tile_pixel_at_local(&left_arm, 0.40, 0.0)[3] >= 240);
    assert!(tile_pixel_at_local(&left_arm, 0.78, 0.0)[2] >= 200);
    assert!(tile_pixel_at_local(&right_arm, 0.40, 0.0)[3] >= 240);
    assert!(tile_pixel_at_local(&right_arm, 0.78, 0.0)[2] >= 200);

    // Outboard heat-shield neon trim sits on +0.23 for left arm and -0.23 for right arm.
    assert!(
        tile_pixel_at_local(&left_arm, 0.18, 0.23)[1] >= 180,
        "left arm outboard neon trim must lie on +Y flank"
    );
    assert!(
        tile_pixel_at_local(&right_arm, 0.18, -0.23)[1] >= 180,
        "right arm outboard neon trim must lie on -Y flank"
    );

    // 3. Verify two independent ±22.5° arm turrets sit cleanly on opposite shoulders, recoil
    //    independently, and align flame muzzle flashes directly to each arm's nozzle tip!
    let radius = 1.25_f32;
    let flame_mech = RenderUnit {
        id: UnitId::new(20, 0),
        code_name: "core:flame_mech".to_owned(),
        team: TeamId(0),
        pos: [16.0, 16.0],
        heading: 0.0,
        radius,
        tier: 2,
        chassis_shape: ChassisShape::Spider,
        is_walker: true,
        turrets: vec![
            // [0] torso_pivot (can_shoot=false) — must be skipped!
            RenderTurret {
                offset: [0.0, 0.0],
                angle: 0.0,
                barrel_length: 1.4,
                recoil: 0.0,
                muzzle_flash: 0.0,
                muzzle_style: MuzzleFlashStyle::Flame,
                ..Default::default()
            },
            // [1] left_flamer (+Y flank)
            RenderTurret {
                offset: [0.25, 0.55],
                angle: 0.32, // +18.3° independent left-arm aim
                barrel_length: 1.4,
                recoil: 0.30,
                muzzle_flash: 0.90,
                muzzle_style: MuzzleFlashStyle::Flame,
                ..Default::default()
            },
            // [2] right_flamer (-Y flank)
            RenderTurret {
                offset: [0.25, -0.55],
                angle: -0.28, // -16.0° independent right-arm aim
                barrel_length: 1.4,
                recoil: 0.75,
                muzzle_flash: 0.90,
                muzzle_style: MuzzleFlashStyle::Flame,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let snap = RenderSnapshot {
        tick: Tick(20),
        time_secs: 1.5,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 44.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![flame_mech],
        ..Default::default()
    };

    let prep = prepare_frame(&snap, 256, 256);
    let hulls: Vec<_> = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_UNIT_HULL)
        .collect();
    let turrets: Vec<_> = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .collect();
    let flashes: Vec<_> = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
        .collect();

    assert_eq!(hulls.len(), 1, "single centered flame_mech torso hull");
    assert_eq!(turrets.len(), 2, "two independent arm flamer turrets");
    assert_eq!(flashes.len(), 2, "two aligned arm flame muzzle flashes");
    assert_eq!(
        turrets[0].subkind(),
        TurretArchetype::MechFlame.tile_index()
    );
    assert_eq!(
        turrets[1].subkind(),
        TurretArchetype::MechFlameRight.tile_index()
    );

    // Arms mounted cleanly on opposite shoulders (`+Y` and `-Y`) without overlapping across torso.
    assert!(
        turrets[0].transform[1] > 16.0 + radius * 0.30,
        "left arm must mount on +Y shoulder (got y={})",
        turrets[0].transform[1]
    );
    assert!(
        turrets[1].transform[1] < 16.0 - radius * 0.30,
        "right arm must mount on -Y shoulder (got y={})",
        turrets[1].transform[1]
    );
    assert!(
        (turrets[0].transform[2] - radius * 0.62).abs() < 0.02
            && (turrets[1].transform[2] - radius * 0.62).abs() < 0.02,
        "both flame_mech arm gauntlets must use compact ~0.62*radius extent"
    );

    // Independent aim angles & recoil kickbacks preserved.
    assert!((turrets[0].rot_kind[0] - 0.32_f32.cos()).abs() < 1e-4);
    assert!((turrets[0].rot_kind[1] - 0.32_f32.sin()).abs() < 1e-4);
    assert!((turrets[1].rot_kind[0] - (-0.28_f32).cos()).abs() < 1e-4);
    assert!((turrets[1].rot_kind[1] - (-0.28_f32).sin()).abs() < 1e-4);
    assert!((turrets[0].params[2] - 0.30 * 0.55).abs() < 1e-4);
    assert!((turrets[1].params[2] - 0.75 * 0.55).abs() < 1e-4);

    // Both flame muzzle flashes sit dead-center on each arm's nozzle tip.
    let tip_frac = entry.turret_tip_x.clamp(0.35, 0.94);
    for i in 0..2 {
        let t = turrets[i];
        let f = flashes[i];
        let (t_cos, t_sin) = (t.rot_kind[0], t.rot_kind[1]);
        let expected_x =
            t.transform[0] + t_cos * (tip_frac * t.transform[2] + f.transform[2] * 0.34);
        let expected_y =
            t.transform[1] + t_sin * (tip_frac * t.transform[2] + f.transform[2] * 0.34);
        let err = (f.transform[0] - expected_x).hypot(f.transform[1] - expected_y);
        assert!(
            err < 1e-3,
            "flame_mech arm {i} muzzle flash misaligned with nozzle tip (err={err:.5})"
        );
    }

    // Verify thumbnail & GPU/CPU pixel parity.
    let thumb = atlas.compose_unit_thumbnail_rgba("flame_mech", [0xFF, 0x6B, 0x00], 64);
    assert_eq!(thumb.len(), 64 * 64 * 4);
    assert!(
        thumb
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 200)
            .count()
            > 1_000
    );

    let (cpu_rgba, _) = render_snapshot_software(&snap, 256, 256);
    let (gpu_rgba, _) = render_snapshot_to_rgba(&snap, 256, 256).expect("flame_mech GPU");
    assert!(
        mean_rgb_channel_diff(&cpu_rgba, &gpu_rgba) < 4.5,
        "flame_mech GPU/CPU parity diverged"
    );
}

#[test]
fn w18_walker_legs_guard_airborne_flying_mech_submerged_nautilus_and_mobile_turret() {
    let base_snap = |units: Vec<RenderUnit>| RenderSnapshot {
        tick: Tick(30),
        time_secs: 2.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 32.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units,
        ..Default::default()
    };

    let count_sub = |snap: &RenderSnapshot, kind: u8, sub: u8| -> usize {
        prepare_frame(snap, 256, 256)
            .instances
            .iter()
            .filter(|i| i.kind() == kind && i.subkind() == sub)
            .count()
    };

    // 1. Airborne `flying_mech`: ZERO ground walker legs & ZERO walking hull sway!
    let flying_mech_air = RenderUnit {
        id: UnitId::new(1, 0),
        code_name: "core:flying_mech".to_owned(),
        pos: [16.0, 16.0],
        altitude: 1.6,
        heading: 0.5,
        radius: 1.25,
        domain: MoveDomain::Air,
        chassis_shape: ChassisShape::Spider,
        is_walker: true,
        speed: 3.0,
        walk_phase_rad: 1.25,
        ..Default::default()
    };
    let air_snap = base_snap(vec![flying_mech_air.clone()]);
    assert_eq!(
        count_sub(&air_snap, KIND_SHADOW_GLOW, SUB_WALKER_LEGS),
        0,
        "airborne flying_mech must NOT emit ground SUB_WALKER_LEGS"
    );
    let air_hull = prepare_frame(&air_snap, 256, 256)
        .instances
        .into_iter()
        .find(|i| i.kind() == KIND_UNIT_HULL)
        .expect("airborne flying_mech hull");
    assert!(
        (air_hull.rot_kind[0] - 0.5_f32.cos()).abs() < 1e-4
            && (air_hull.rot_kind[1] - 0.5_f32.sin()).abs() < 1e-4,
        "airborne flying_mech must not apply ground-stride hull sway"
    );

    // 2. Elevated land takeoff (`altitude >= 0.25`) must also suppress ground walker legs.
    let mut flying_mech_takeoff = flying_mech_air.clone();
    flying_mech_takeoff.domain = MoveDomain::Land;
    flying_mech_takeoff.altitude = 0.30;
    assert_eq!(
        count_sub(
            &base_snap(vec![flying_mech_takeoff]),
            KIND_SHADOW_GLOW,
            SUB_WALKER_LEGS
        ),
        0,
        "unit with altitude >= 0.25 must NOT emit ground SUB_WALKER_LEGS"
    );

    // 3. Landed `flying_mech` (`domain: Land, altitude: 0.0`): DOES animate ground walker legs!
    let mut flying_mech_landed = flying_mech_air;
    flying_mech_landed.domain = MoveDomain::Land;
    flying_mech_landed.altitude = 0.0;
    assert_eq!(
        count_sub(
            &base_snap(vec![flying_mech_landed]),
            KIND_SHADOW_GLOW,
            SUB_WALKER_LEGS
        ),
        1,
        "landed flying_mech must animate SUB_WALKER_LEGS"
    );

    // 4. Submerged `nautilus`: ZERO walker legs, while dive ripple still renders!
    let nautilus_sub = RenderUnit {
        id: UnitId::new(2, 0),
        code_name: "core:nautilus".to_owned(),
        pos: [16.0, 16.0],
        altitude: 0.0,
        heading: 0.0,
        radius: 1.8,
        domain: MoveDomain::Amphibious,
        chassis_shape: ChassisShape::Experimental,
        is_walker: true,
        is_submerged: true,
        in_water: true,
        speed: 1.2,
        walk_phase_rad: 0.9,
        ..Default::default()
    };
    let nautilus_sub_snap = base_snap(vec![nautilus_sub.clone()]);
    assert_eq!(
        count_sub(&nautilus_sub_snap, KIND_SHADOW_GLOW, SUB_WALKER_LEGS),
        0,
        "submerged nautilus must NOT animate ground SUB_WALKER_LEGS underwater"
    );
    assert_eq!(
        count_sub(&nautilus_sub_snap, KIND_SHADOW_GLOW, SUB_DIVE_RIPPLE),
        1,
        "submerged nautilus must keep SUB_DIVE_RIPPLE"
    );

    // 5. Surfaced/landed `nautilus` (`is_submerged: false`): DOES animate walker legs!
    let mut nautilus_land = nautilus_sub;
    nautilus_land.is_submerged = false;
    nautilus_land.in_water = false;
    assert_eq!(
        count_sub(
            &base_snap(vec![nautilus_land]),
            KIND_SHADOW_GLOW,
            SUB_WALKER_LEGS
        ),
        1,
        "surfaced/landed nautilus must animate SUB_WALKER_LEGS"
    );

    // 6. Undeployed `mobile_turret` (once excluded from ChassisShape::Turret -> ChassisShape::Spider):
    //    walks cleanly with SUB_WALKER_LEGS + bob/sway and ZERO sliding concrete foundation pad!
    let mobile_turret_walk = RenderUnit {
        id: UnitId::new(3, 0),
        code_name: "core:mobile_turret".to_owned(),
        pos: [16.0, 16.0],
        heading: 0.0,
        radius: 1.45,
        domain: MoveDomain::Land,
        chassis_shape: ChassisShape::Spider,
        is_walker: true,
        is_structure: false,
        is_deployed: false,
        speed: 0.8,
        walk_phase_rad: 0.95,
        turrets: vec![RenderTurret::default()],
        ..Default::default()
    };
    let mt_walk_snap = base_snap(vec![mobile_turret_walk.clone()]);
    let mt_walk_prep = prepare_frame(&mt_walk_snap, 256, 256);
    assert_eq!(
        count_sub(&mt_walk_snap, KIND_SHADOW_GLOW, SUB_FOUNDATION_PAD),
        0,
        "undeployed mobile_turret must emit ZERO sliding foundation pads"
    );
    assert_eq!(
        count_sub(&mt_walk_snap, KIND_SHADOW_GLOW, SUB_WALKER_LEGS),
        1,
        "undeployed mobile_turret must emit articulated SUB_WALKER_LEGS"
    );
    let mt_walk_hull = mt_walk_prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_UNIT_HULL)
        .expect("mobile_turret hull");
    assert!(
        mt_walk_hull.transform[1] < 16.0 - 1e-3 && mt_walk_hull.rot_kind[1].abs() > 0.02,
        "undeployed walking mobile_turret must exhibit walker bob & stride sway"
    );

    // Defensive check: even if a legacy caller passes ChassisShape::Turret on mobile_turret
    // (`is_structure: false`), it still emits ZERO sliding foundation pads.
    let mut mobile_turret_legacy = mobile_turret_walk.clone();
    mobile_turret_legacy.chassis_shape = ChassisShape::Turret;
    assert_eq!(
        count_sub(
            &base_snap(vec![mobile_turret_legacy]),
            KIND_SHADOW_GLOW,
            SUB_FOUNDATION_PAD
        ),
        0,
        "mobile_turret must never paint a static concrete foundation pad"
    );

    // 7. Deployed `mobile_turret`: renders anchored SUB_DEPLOY_RING bunker stance, suppresses
    //    walking legs & walking hull sway!
    let mut mobile_turret_deployed = mobile_turret_walk;
    mobile_turret_deployed.is_deployed = true;
    mobile_turret_deployed.speed = 0.0;
    let mt_dep_snap = base_snap(vec![mobile_turret_deployed]);
    let mt_dep_prep = prepare_frame(&mt_dep_snap, 256, 256);
    assert_eq!(
        count_sub(&mt_dep_snap, KIND_SHADOW_GLOW, SUB_DEPLOY_RING),
        1,
        "deployed mobile_turret must render SUB_DEPLOY_RING bunker stance"
    );
    assert_eq!(
        count_sub(&mt_dep_snap, KIND_SHADOW_GLOW, SUB_WALKER_LEGS),
        0,
        "deployed mobile_turret must not animate walking legs over bunker stabilizers"
    );
    let mt_dep_hull = mt_dep_prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_UNIT_HULL)
        .expect("deployed mobile_turret hull");
    assert!(
        (mt_dep_hull.transform[1] - 16.0).abs() < 1e-4 && mt_dep_hull.rot_kind[1].abs() < 1e-4,
        "deployed mobile_turret bunker stance must stay planted with zero walking bob/sway"
    );

    // GPU vs CPU parity check on deployed mobile_turret.
    let (cpu_rgba, _) = render_snapshot_software(&mt_dep_snap, 256, 256);
    let (gpu_rgba, _) = render_snapshot_to_rgba(&mt_dep_snap, 256, 256).expect("mobile_turret GPU");
    assert!(
        mean_rgb_channel_diff(&cpu_rgba, &gpu_rgba) < 4.5,
        "deployed mobile_turret GPU/CPU parity diverged"
    );
}

#[test]
fn w18_anti_nuke_defense_ice_blue_ready_pulse_vs_nuke_launcher_crimson_pulse() {
    let anti_nuke = RenderUnit {
        id: UnitId::new(40, 0),
        code_name: "core:anti_nuke_defense".to_owned(),
        pos: [12.0, 16.0],
        radius: 1.6,
        tier: 3,
        chassis_shape: ChassisShape::NukeSilo,
        strategic_icon: StrategicIcon::Nuclear,
        is_structure: true,
        special_charge_frac: 1.0,
        ..Default::default()
    };
    let nuke_silo = RenderUnit {
        id: UnitId::new(41, 0),
        code_name: "core:nuke_launcher".to_owned(),
        pos: [20.0, 16.0],
        radius: 1.6,
        tier: 4,
        chassis_shape: ChassisShape::NukeSilo,
        strategic_icon: StrategicIcon::Nuclear,
        is_structure: true,
        special_charge_frac: 1.0,
        ..Default::default()
    };

    let snap = RenderSnapshot {
        tick: Tick(50),
        time_secs: 0.24, // sin(time * 6.5) ≈ +1.0 for peak pulse core visibility
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![anti_nuke.clone(), nuke_silo.clone()],
        ..Default::default()
    };

    let prep = prepare_frame(&snap, 256, 256);
    let pulses: Vec<_> = prep.instances
        [prep.ranges.ordnance_additive.start as usize..prep.ranges.ordnance_additive.end as usize]
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_STRUCTURE_PULSE)
        .collect();
    assert_eq!(
        pulses.len(),
        2,
        "both anti_nuke_defense and nuke_launcher must emit pulses"
    );

    let an_pulse = pulses
        .iter()
        .find(|i| (i.transform[0] - 12.0).abs() < 0.2)
        .expect("anti_nuke_defense pulse");
    let nl_pulse = pulses
        .iter()
        .find(|i| (i.transform[0] - 20.0).abs() < 0.2)
        .expect("nuke_launcher pulse");

    // Ice-blue `[0.20, 0.80, 1.0]` for anti_nuke_defense!
    assert!(
        (an_pulse.color_primary[0] - 0.20).abs() < 1e-3
            && (an_pulse.color_primary[1] - 0.80).abs() < 1e-3
            && (an_pulse.color_primary[2] - 1.00).abs() < 1e-3,
        "anti_nuke_defense pulse must be ice-blue [0.20, 0.80, 1.0], got {:?}",
        an_pulse.color_primary
    );
    // Crimson red `[1.0, 0.14, 0.42]` for nuke_launcher!
    assert!(
        (nl_pulse.color_primary[0] - 1.00).abs() < 1e-3
            && (nl_pulse.color_primary[1] - 0.14).abs() < 1e-3
            && (nl_pulse.color_primary[2] - 0.42).abs() < 1e-3,
        "nuke_launcher pulse must stay crimson [1.0, 0.14, 0.42], got {:?}",
        nl_pulse.color_primary
    );

    // Also verify detection via `unit_code_names` HashMap when `unit.code_name` is empty!
    let mut map_snap = snap.clone();
    map_snap.units[0].code_name.clear();
    map_snap.units[1].code_name.clear();
    let mut names = HashMap::new();
    names.insert(UnitId::new(40, 0), "core:anti_nuke_defense".to_owned());
    names.insert(UnitId::new(41, 0), "core:nuke_launcher".to_owned());
    let map_prep = prepare_frame_with_unit_names(&map_snap, &names, 256, 256);
    let map_an_pulse = map_prep
        .instances
        .iter()
        .find(|i| {
            i.kind() == KIND_SHADOW_GLOW
                && i.subkind() == SUB_STRUCTURE_PULSE
                && (i.transform[0] - 12.0).abs() < 0.2
        })
        .expect("anti_nuke pulse via unit_code_names");
    assert!(
        (map_an_pulse.color_primary[0] - 0.20).abs() < 1e-3
            && (map_an_pulse.color_primary[1] - 0.80).abs() < 1e-3
            && (map_an_pulse.color_primary[2] - 1.00).abs() < 1e-3,
        "anti_nuke_defense resolved via unit_code_names must emit ice-blue pulse"
    );

    // Pixel-level verification on BOTH CPU and GPU: anti_nuke pulse adds vivid blue/cyan glow
    // while nuke_launcher pulse adds vivid crimson/red glow!
    let mut an_only = snap.clone();
    an_only.camera = Camera2D::new([12.0, 16.0], 40.0);
    an_only.units = vec![anti_nuke.clone()];
    let mut an_no_pulse = an_only.clone();
    an_no_pulse.units[0].chassis_shape = ChassisShape::Turret;
    an_no_pulse.units[0].special_charge_frac = 0.0;

    let mut nl_only = snap.clone();
    nl_only.camera = Camera2D::new([20.0, 16.0], 40.0);
    nl_only.units = vec![nuke_silo];
    let mut nl_no_pulse = nl_only.clone();
    nl_no_pulse.units[0].chassis_shape = ChassisShape::Turret;
    nl_no_pulse.units[0].special_charge_frac = 0.0;

    let (an_cpu, _) = render_snapshot_software(&an_only, 256, 256);
    let (an_base_cpu, _) = render_snapshot_software(&an_no_pulse, 256, 256);
    let (an_gpu, _) = render_snapshot_to_rgba(&an_only, 256, 256).expect("anti_nuke GPU");
    let (an_base_gpu, _) =
        render_snapshot_to_rgba(&an_no_pulse, 256, 256).expect("anti_nuke base GPU");

    let (nl_cpu, _) = render_snapshot_software(&nl_only, 256, 256);
    let (nl_base_cpu, _) = render_snapshot_software(&nl_no_pulse, 256, 256);
    let (nl_gpu, _) = render_snapshot_to_rgba(&nl_only, 256, 256).expect("nuke_launcher GPU");
    let (nl_base_gpu, _) =
        render_snapshot_to_rgba(&nl_no_pulse, 256, 256).expect("nuke_launcher base GPU");

    let channel_gain = |a: &[u8], b: &[u8]| -> [i64; 3] {
        let mut sums = [0_i64; 3];
        for y in 72..184_u32 {
            for x in 72..184_u32 {
                let pa = sample_rgba(a, 256, x, y);
                let pb = sample_rgba(b, 256, x, y);
                for c in 0..3 {
                    sums[c] += (i64::from(pa[c]) - i64::from(pb[c])).max(0);
                }
            }
        }
        sums
    };

    for (label, an_px, an_b, nl_px, nl_b) in [
        ("CPU", &an_cpu, &an_base_cpu, &nl_cpu, &nl_base_cpu),
        ("GPU", &an_gpu, &an_base_gpu, &nl_gpu, &nl_base_gpu),
    ] {
        let an_gain = channel_gain(an_px, an_b);
        let nl_gain = channel_gain(nl_px, nl_b);
        assert!(
            an_gain[2] > 15_000
                && an_gain[2] > an_gain[0] * 18 / 10
                && an_gain[1] > an_gain[0] * 15 / 10,
            "{label}: anti_nuke_defense pulse must be distinctly ice-blue (gain RGB={an_gain:?})"
        );
        assert!(
            nl_gain[0] > 15_000 && nl_gain[0] > nl_gain[2] * 18 / 10,
            "{label}: nuke_launcher pulse must stay distinctly crimson-red (gain RGB={nl_gain:?})"
        );
    }

    assert!(
        mean_rgb_channel_diff(&an_cpu, &an_gpu) < 4.5,
        "anti_nuke_defense pulse GPU/CPU parity diverged"
    );
}

#[test]
fn w18_non_factory_producers_and_upgrading_structures_world_space_progress_bars() {
    let cyan = CYBERPUNK_HUD.accent_cyan.to_f32_array();
    let amber = CYBERPUNK_HUD.energy_amber.to_f32_array();
    let shield_col = CYBERPUNK_HUD.shield_cyan.to_f32_array();

    let is_near_rgb = |rgba: [f32; 4], target: [f32; 4]| -> bool {
        (rgba[0] - target[0]).abs() < 0.02
            && (rgba[1] - target[1]).abs() < 0.02
            && (rgba[2] - target[2]).abs() < 0.02
    };

    let bars_for = |unit: RenderUnit| -> Vec<rw_render::GpuInstance> {
        let snap = RenderSnapshot {
            tick: Tick(60),
            time_secs: 1.0,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::new([16.0, 16.0], 32.0),
            map_width: 32,
            map_height: 32,
            terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
            units: vec![unit],
            ..Default::default()
        };
        let prep = prepare_frame(&snap, 256, 256);
        assert!(prep.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
        prep.instances
            .into_iter()
            .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
            .collect()
    };

    let assert_non_overlapping_stack = |label: &str, bars: &[rw_render::GpuInstance]| {
        for pair in bars.windows(2) {
            let lower_y_top = pair[0].transform[1] - pair[0].transform[3];
            let upper_y_bot = pair[1].transform[1] + pair[1].transform[3];
            assert!(
                upper_y_bot < lower_y_top,
                "{label}: stacked bars overlapped (upper_bot={upper_y_bot:.4} >= lower_top={lower_y_top:.4})"
            );
        }
    };

    // 1. `carrier`: shield + production_progress + special_charge_frac (anti-nuke) -> 3 non-overlapping bars (full-HP omits HP bar under D19)!
    let carrier_bars = bars_for(RenderUnit {
        id: UnitId::new(1, 0),
        code_name: "core:carrier".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.8,
        domain: MoveDomain::Naval,
        chassis_shape: ChassisShape::NavalShip,
        shield_frac: 0.75,
        special_charge_frac: 0.60,
        production_progress: 0.55,
        ..Default::default()
    });
    assert_eq!(
        carrier_bars.len(),
        3,
        "full-HP carrier with shield + production + anti-nuke must emit 3 distinct secondary bars (D19)"
    );
    assert_non_overlapping_stack("carrier", &carrier_bars);
    assert!(is_near_rgb(carrier_bars[0].color_primary, shield_col));
    assert!(is_near_rgb(carrier_bars[1].color_primary, cyan));
    assert!((carrier_bars[1].params[0] - 0.55).abs() < 1e-4);
    assert!(is_near_rgb(carrier_bars[2].color_primary, amber));
    assert!((carrier_bars[2].params[0] - 0.60).abs() < 1e-4);

    // 2. `command_center`, `flying_fortress`, `nautilus`, `heavy_missile_ship`:
    let cc_bars = bars_for(RenderUnit {
        id: UnitId::new(2, 0),
        code_name: "core:command_center".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.5,
        chassis_shape: ChassisShape::Factory,
        strategic_icon: StrategicIcon::Defense,
        is_structure: true,
        production_progress: 0.42,
        ..Default::default()
    });
    assert_eq!(cc_bars.len(), 1);
    assert!(is_near_rgb(cc_bars[0].color_primary, cyan));
    assert!((cc_bars[0].params[0] - 0.42).abs() < 1e-4);

    let ff_bars = bars_for(RenderUnit {
        id: UnitId::new(3, 0),
        code_name: "core:flying_fortress".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.9,
        domain: MoveDomain::Air,
        altitude: 2.2,
        chassis_shape: ChassisShape::Experimental,
        production_progress: 0.30,
        ..Default::default()
    });
    assert_eq!(ff_bars.len(), 1);
    assert!(is_near_rgb(ff_bars[0].color_primary, cyan));
    assert!((ff_bars[0].params[0] - 0.30).abs() < 1e-4);

    let nautilus_unit = RenderUnit {
        id: UnitId::new(4, 0),
        code_name: "core:nautilus".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.8,
        domain: MoveDomain::Amphibious,
        chassis_shape: ChassisShape::Experimental,
        special_charge_frac: 0.50,
        production_progress: 0.72,
        ..Default::default()
    };
    let naut_bars = bars_for(nautilus_unit.clone());
    assert_eq!(
        naut_bars.len(),
        2,
        "full-HP nautilus producing while recharging energy must emit cyan prod + amber energy (D19)"
    );
    assert_non_overlapping_stack("nautilus", &naut_bars);
    assert!(is_near_rgb(naut_bars[0].color_primary, cyan));
    assert!((naut_bars[0].params[0] - 0.72).abs() < 1e-4);
    assert!(is_near_rgb(naut_bars[1].color_primary, amber));
    assert!((naut_bars[1].params[0] - 0.50).abs() < 1e-4);

    let hms_bars = bars_for(RenderUnit {
        id: UnitId::new(5, 0),
        code_name: "core:heavy_missile_ship".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.4,
        domain: MoveDomain::Naval,
        chassis_shape: ChassisShape::NavalShip,
        special_charge_frac: 0.40,
        production_progress: 0.80,
        ..Default::default()
    });
    assert_eq!(hms_bars.len(), 2);
    assert_non_overlapping_stack("heavy_missile_ship", &hms_bars);
    assert!(is_near_rgb(hms_bars[0].color_primary, cyan));
    assert!((hms_bars[0].params[0] - 0.80).abs() < 1e-4);
    assert!(is_near_rgb(hms_bars[1].color_primary, amber));

    // 3. Upgrading / reverting resource structures (`extractor_t1`, `fabricator_t1`):
    //    MUST show cyan upgrade/revert bar without emitting a spurious amber bar from resource pulse!
    let ext_upg_bars = bars_for(RenderUnit {
        id: UnitId::new(6, 0),
        code_name: "core:extractor_t1".to_owned(),
        pos: [16.0, 16.0],
        radius: 0.9,
        chassis_shape: ChassisShape::Extractor,
        strategic_icon: StrategicIcon::Resource,
        is_structure: true,
        special_charge_frac: 0.85, // active extractor pulse
        production_progress: 0.35, // active upgrade / revert
        ..Default::default()
    });
    assert_eq!(
        ext_upg_bars.len(),
        1,
        "full-HP upgrading/reverting extractor must emit cyan progress bar ONLY (no bogus amber pulse or full-HP bar)"
    );
    assert!(is_near_rgb(ext_upg_bars[0].color_primary, cyan));
    assert!((ext_upg_bars[0].params[0] - 0.35).abs() < 1e-4);

    let ext_idle_bars = bars_for(RenderUnit {
        id: UnitId::new(7, 0),
        code_name: "core:extractor_t1".to_owned(),
        pos: [16.0, 16.0],
        radius: 0.9,
        chassis_shape: ChassisShape::Extractor,
        strategic_icon: StrategicIcon::Resource,
        is_structure: true,
        special_charge_frac: 0.85,
        production_progress: 0.0,
        ..Default::default()
    });
    assert_eq!(ext_idle_bars.len(), 0, "idle extractor emits 0 status bars");

    let fab_upg_bars = bars_for(RenderUnit {
        id: UnitId::new(8, 0),
        code_name: "core:fabricator_t1".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.1,
        chassis_shape: ChassisShape::Factory,
        strategic_icon: StrategicIcon::Resource,
        is_structure: true,
        special_charge_frac: 0.85,
        production_progress: 0.50,
        ..Default::default()
    });
    assert_eq!(fab_upg_bars.len(), 1);
    assert!(is_near_rgb(fab_upg_bars[0].color_primary, cyan));

    // 4. Upgrading turret / laser_defense_t1 (both upgrade progress AND capacitor bar):
    let ld_upg_bars = bars_for(RenderUnit {
        id: UnitId::new(9, 0),
        code_name: "core:laser_defense_t1".to_owned(),
        pos: [16.0, 16.0],
        radius: 0.95,
        chassis_shape: ChassisShape::Turret,
        is_structure: true,
        special_charge_frac: 0.55,
        production_progress: 0.62,
        ..Default::default()
    });
    assert_eq!(ld_upg_bars.len(), 2);
    assert_non_overlapping_stack("laser_defense_upgrade", &ld_upg_bars);
    assert!(is_near_rgb(ld_upg_bars[0].color_primary, cyan));
    assert!((ld_upg_bars[0].params[0] - 0.62).abs() < 1e-4);
    assert!(is_near_rgb(ld_upg_bars[1].color_primary, amber));

    // 5. Verify `interpolate_snapshots` interpolates `production_progress`, `Default` is `0.0`,
    //    and non-finite / negative values safely suppress the progress bar.
    assert_eq!(RenderUnit::default().production_progress, 0.0);
    let mut prev_u = nautilus_unit.clone();
    prev_u.production_progress = 0.20;
    let mut curr_u = nautilus_unit.clone();
    curr_u.production_progress = 0.80;
    let prev_snap = RenderSnapshot {
        units: vec![prev_u],
        ..Default::default()
    };
    let curr_snap = RenderSnapshot {
        units: vec![curr_u],
        ..Default::default()
    };
    let mid = interpolate_snapshots(&prev_snap, &curr_snap, 0.5);
    assert!(
        (mid.units[0].production_progress - 0.50).abs() < 1e-4,
        "interpolate_snapshots must smoothly interpolate production_progress"
    );

    let nan_prod_bars = bars_for(RenderUnit {
        id: UnitId::new(10, 0),
        code_name: "core:carrier".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.8,
        production_progress: f32::NAN,
        ..Default::default()
    });
    assert_eq!(
        nan_prod_bars.len(),
        0,
        "NaN production_progress must emit 0 bars"
    );

    // 6. Pixel-level verification on BOTH CPU and GPU for non-factory producer (`nautilus`)
    //    displaying crisp cyan progress bar alongside amber energy bar!
    let prod_snap = RenderSnapshot {
        tick: Tick(65),
        time_secs: 1.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 34.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![nautilus_unit],
        ..Default::default()
    };
    let mut idle_naut_snap = prod_snap.clone();
    idle_naut_snap.units[0].production_progress = 0.0;
    idle_naut_snap.units[0].special_charge_frac = 0.0;

    let (cpu_prod, cpu_stats) = render_snapshot_software(&prod_snap, 256, 256);
    let (cpu_idle, _) = render_snapshot_software(&idle_naut_snap, 256, 256);
    let (gpu_prod, gpu_stats) = render_snapshot_to_rgba(&prod_snap, 256, 256).expect("naut GPU");
    let (gpu_idle, _) = render_snapshot_to_rgba(&idle_naut_snap, 256, 256).expect("naut idle GPU");

    assert_eq!(cpu_stats.draw_calls, gpu_stats.draw_calls);
    assert!(cpu_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

    for (label, p_px, i_px) in [("CPU", &cpu_prod, &cpu_idle), ("GPU", &gpu_prod, &gpu_idle)] {
        let mut cyan_bar_px = 0_usize;
        for y in 0..80_u32 {
            for x in 40..216_u32 {
                let p = sample_rgba(p_px, 256, x, y);
                let q = sample_rgba(i_px, 256, x, y);
                let delta = u16::from(p[0].abs_diff(q[0]))
                    + u16::from(p[1].abs_diff(q[1]))
                    + u16::from(p[2].abs_diff(q[2]));
                if delta > 60 && p[1] > 160 && p[2] > 180 && p[0] < 80 {
                    cyan_bar_px += 1;
                }
            }
        }
        assert!(
            cyan_bar_px >= 60,
            "{label}: non-factory producer nautilus must render vivid cyan progress bar pixels (got {cyan_bar_px})"
        );
    }

    assert!(
        mean_rgb_channel_diff(&cpu_prod, &gpu_prod) < 4.5,
        "non-factory progress bar GPU/CPU parity diverged"
    );
}
