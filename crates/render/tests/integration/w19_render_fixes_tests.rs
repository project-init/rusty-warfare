//! Regression test suite for renderer defects `RND-001` .. `RND-009`.
//!
//! Covers:
//! - `RND-001`: Live `mods/core` multi-turret slot alignment (3–10 slots, `can_shoot = false`
//!   pivots, compact scales, underwater flash suppression) and unlimited `build_atlas` turret slots.
//! - `RND-002`: Offset building overlay alignment (`push_unit_overlays`) and 3x3 / 2x2 / modded
//!   data-driven `building_rect` footprints.
//! - `RND-003`: `max_texture_dimension_2d` guard in live `render_to_view` /
//!   `render_to_view_with_presentation`.
//! - `RND-004`: GPU `instance_buf` hysteresis shrinking, `fog_tex` shrink-on-disable, and
//!   `reset_match_resources()`.
//! - `RND-005`: Preserving vanilla primary `turret_tile` when a mod overrides hull PNG + slot >= 1
//!   turret PNG.
//! - `RND-006`: `SharedMapStatic` + `prepare_frame_with_shared_map`, `interpolate_snapshots_into`
//!   static buffer reuse & sorted-merge parity, and `PreparedFrame::write_instance_bytes_into`.
//! - `RND-007`: `upload_unit_atlas(&self)` generation invalidation + structured surface errors.
//! - `RND-008`: `always_show_hp_bars` damaged-unit semantics alignment.
//! - `RND-009`: Non-finite `camera.center` void guard (CPU + sanitized uniforms) and `NaN`
//!   `unit.speed` zero-throttle guard.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use rw_render::batch::{
    KIND_ORDNANCE, KIND_OVERLAY, KIND_SHADOW_GLOW, KIND_TURRET, KIND_UNIT_HULL, SUB_FOUNDATION_PAD,
    SUB_GROUP_BADGE, SUB_MUZZLE_FLASH, SUB_SELECTION_BRACKET, SUB_STATUS_BAR,
};
use rw_render::unit_atlas::FIRST_CUSTOM_TILE;
use rw_render::{
    Camera2D, FogVisibility, MuzzleFlashStyle, RenderBudgetError, RenderError, RenderFogGrid,
    RenderMapProp, RenderProjectile, RenderPropKind, RenderShield, RenderSnapshot, RenderTurret,
    RenderUnit, SharedMapStatic, TurretArchetype, UnitAtlas, ViewerPresentation, active_unit_atlas,
    build_unit_atlas_from_registry, compute_terrain_fingerprint, global_unit_atlas,
    interpolate_snapshots, interpolate_snapshots_into, prepare_frame, prepare_frame_with_atlas,
    prepare_frame_with_shared_map, render_prepared_to_rgba, render_snapshot_software,
    write_rgba_png,
};
use rw_types::{
    BiomeKind, ChassisSilhouette, Fixed, MoveDomain, ProjectileId, ProjectileKind, Rgba8,
    StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, TurretProto, UnitId, UnitProto,
    UnitTraitsProto, UnitTypeId, UnitVisualProto, WeaponVisualStyle,
};

fn make_temp_dir(tag: &str) -> crate::TestTempDir {
    crate::TestTempDir::new(&format!("rw_render_w19_{tag}"))
}

fn write_solid_png(path: &std::path::Path, rgba: [u8; 4], w: u32, h: u32) {
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        pixels.extend_from_slice(&rgba);
    }
    write_rgba_png(&pixels, w, h, path).expect("write test png");
}

fn turret_proto(name: &str) -> TurretProto {
    TurretProto {
        name: name.to_owned(),
        ..TurretProto::default()
    }
}

fn unit_proto(id: u16, code_name: &str, traits: UnitTraitsProto) -> UnitProto {
    UnitProto {
        id: UnitTypeId(id),
        code_name: code_name.to_owned(),
        display_name: code_name.to_owned(),
        move_domain: MoveDomain::Land,
        max_hp: 500,
        max_shield: 0,
        cost_credits: 500,
        build_time_ticks: 300,
        move_speed: Fixed::from_int(2),
        turn_rate_per_tick: 1000,
        radius: Fixed::ONE,
        sight_range: Fixed::from_int(14),
        weapons: Vec::new(),
        abilities: Vec::new(),
        visual: UnitVisualProto {
            silhouette: ChassisSilhouette::TrackedHull,
            primary_gunmetal: Rgba8::from_rgb(0x1D, 0x24, 0x32),
            secondary_plate: Rgba8::from_rgb(0x2F, 0x39, 0x4D),
            neon_accent: Rgba8::from_rgb(0xFF, 0x00, 0xCC),
            emissive_intensity: Fixed::ONE,
            trail_style: TrailStyle::SlagSpark,
            strategic_icon: StrategicIcon::Tank,
            scale: Fixed::ONE,
            sprite: None,
        },
        traits,
    }
}

fn firing_turrets(count: usize) -> Vec<RenderTurret> {
    (0..count)
        .map(|i| RenderTurret {
            offset: [0.0, 0.0],
            angle: 0.15 * i as f32,
            barrel_length: 1.5,
            muzzle_flash: 0.9,
            muzzle_style: MuzzleFlashStyle::Cannon,
            ..Default::default()
        })
        .collect()
}

struct MultiTurretCase {
    slug: &'static str,
    radius: f32,
    sim_count: usize,
    is_submerged: bool,
    expected_archs: &'static [TurretArchetype],
    expected_flashes: usize,
    max_extent: f32,
}

#[test]
fn rnd_001_live_mods_core_multi_turret_slots_scales_pivots_and_flashes() {
    let cases = [
        // [0]=nano_turret(P), [1]=blaster_turret, [2]=torpedo_tube(UW)
        MultiTurretCase {
            slug: "combat_engineer",
            radius: 0.85,
            sim_count: 3,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::CombatEngineer,
                TurretArchetype::EngineerTube,
            ],
            expected_flashes: 1,
            max_extent: 0.85 * 0.80,
        },
        // [0]=flak_pivot(P), [1..=2]=flak_pod_l/r, [3]=antisub_tubes(UW), [4..=5]=plasma
        MultiTurretCase {
            slug: "carrier",
            radius: 2.65,
            sim_count: 6,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::CarrierAa,
                TurretArchetype::CarrierAa,
                TurretArchetype::SubDefenseLauncher,
                TurretArchetype::CarrierDefense,
                TurretArchetype::CarrierDefense,
            ],
            expected_flashes: 4,
            max_extent: 2.65 * 0.46,
        },
        // [0]=nano_pivot(P), [1..=6]=surface_salvo_1..6 (surfaced -> all 6 flash)
        MultiTurretCase {
            slug: "nautilus",
            radius: 1.80,
            sim_count: 7,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::NautilusPod,
                TurretArchetype::NautilusPod,
                TurretArchetype::NautilusTube,
                TurretArchetype::NautilusTube,
                TurretArchetype::NautilusTube,
                TurretArchetype::NautilusTube,
            ],
            expected_flashes: 6,
            max_extent: 1.80 * 0.40,
        },
        // Submerged nautilus suppresses all 6 surface muzzle flashes
        MultiTurretCase {
            slug: "nautilus",
            radius: 1.80,
            sim_count: 7,
            is_submerged: true,
            expected_archs: &[
                TurretArchetype::NautilusPod,
                TurretArchetype::NautilusPod,
                TurretArchetype::NautilusTube,
                TurretArchetype::NautilusTube,
                TurretArchetype::NautilusTube,
                TurretArchetype::NautilusTube,
            ],
            expected_flashes: 0,
            max_extent: 1.80 * 0.40,
        },
        // [0]=torso_pivot(P), [1]=left_flamer, [2]=right_flamer
        MultiTurretCase {
            slug: "flame_mech",
            radius: 1.25,
            sim_count: 3,
            is_submerged: false,
            expected_archs: &[TurretArchetype::MechFlame, TurretArchetype::MechFlameRight],
            expected_flashes: 2,
            max_extent: 1.25 * 0.65,
        },
        // [0]=coax_gun, [1]=flak_pivot(P), [2]=flak_right, [3]=flak_left
        MultiTurretCase {
            slug: "heavy_anti_air_mech",
            radius: 1.10,
            sim_count: 4,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::MechHeavy,
                TurretArchetype::MechHeavyAa,
                TurretArchetype::MechHeavyAa,
            ],
            expected_flashes: 3,
            max_extent: 1.10 * 0.58,
        },
        // [0..=3]=cannon_fl/fr/rl/rr, [4..=7]=base_*(P), [8..=9]=antiair1/2
        MultiTurretCase {
            slug: "experimental_tank",
            radius: 1.85,
            sim_count: 10,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::ExpTankQuad,
                TurretArchetype::ExpTankQuad,
                TurretArchetype::ExpTankQuad,
                TurretArchetype::ExpTankQuad,
                TurretArchetype::AaSamT2,
                TurretArchetype::AaSamT2,
            ],
            expected_flashes: 6,
            max_extent: 1.85 * 0.45,
        },
        // [0]=fore_main, [1]=aft_main, [2]=torpedo_tubes(UW), [3..=4]=aa_missile_1/2
        MultiTurretCase {
            slug: "heavy_battleship",
            radius: 2.00,
            sim_count: 5,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::NavalHeavyBattleship,
                TurretArchetype::NavalCasemate,
                TurretArchetype::SubDefenseLauncher,
                TurretArchetype::CarrierAa,
                TurretArchetype::CarrierAa,
            ],
            expected_flashes: 4,
            max_extent: 2.00 * 0.65,
        },
        // [0]=nano(P), [1]=laser_def(P), [2..=3]=small_laser_1/2, [4]=main_cannon, [5]=base(P)
        MultiTurretCase {
            slug: "experimental_spider",
            radius: 1.95,
            sim_count: 6,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::ExpSpiderPlasma,
                TurretArchetype::ExpSpiderPlasma,
                TurretArchetype::ExpSpiderMortar,
            ],
            expected_flashes: 3,
            max_extent: 1.95 * 0.70,
        },
        // [0]=blink(P), [1]=nano(P), [2..=3]=plasma_l/r, [4]=heavy_main, [5]=anti_nuke(P)
        MultiTurretCase {
            slug: "support_hovertank",
            radius: 2.25,
            sim_count: 6,
            is_submerged: false,
            expected_archs: &[
                TurretArchetype::SupportProjector,
                TurretArchetype::SupportProjector,
                TurretArchetype::HoverSupport,
            ],
            expected_flashes: 3,
            max_extent: 2.25 * 0.70,
        },
        // [0]=pivot(P), [1..=2]=right/left pods
        MultiTurretCase {
            slug: "aa_turret_t2",
            radius: 0.80,
            sim_count: 3,
            is_submerged: false,
            expected_archs: &[TurretArchetype::AaSamT2, TurretArchetype::AaSamT2],
            expected_flashes: 2,
            max_extent: 0.80 * 0.62,
        },
        // [0]=barrel, [1]=turret_base(P)
        MultiTurretCase {
            slug: "mammoth_tank",
            radius: 1.10,
            sim_count: 2,
            is_submerged: false,
            expected_archs: &[TurretArchetype::MammothTank],
            expected_flashes: 1,
            max_extent: 1.10 * 0.92,
        },
    ];

    for MultiTurretCase {
        slug,
        radius,
        sim_count,
        is_submerged,
        expected_archs,
        expected_flashes,
        max_extent,
    } in cases
    {
        let snap = RenderSnapshot {
            camera: Camera2D::new([16.0, 16.0], 24.0),
            map_width: 32,
            map_height: 32,
            units: vec![RenderUnit {
                id: UnitId::new(1, 0),
                code_name: format!("core:{slug}"),
                pos: [16.0, 16.0],
                radius,
                is_submerged,
                turrets: firing_turrets(sim_count),
                ..Default::default()
            }],
            ..Default::default()
        };
        let prep = prepare_frame(&snap, 256, 256);
        let turrets: Vec<_> = prep
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_TURRET)
            .collect();
        let flashes = prep
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
            .count();

        let expected_tiles: Vec<u8> = expected_archs.iter().map(|a| a.tile_index()).collect();
        let actual_tiles: Vec<u8> = turrets.iter().map(|i| i.subkind()).collect();
        assert_eq!(
            actual_tiles, expected_tiles,
            "{slug} (sub={is_submerged}): turret tiles diverged from live mods/core layout"
        );
        assert_eq!(
            flashes, expected_flashes,
            "{slug} (sub={is_submerged}): muzzle flash count diverged"
        );
        for (i, inst) in turrets.iter().enumerate() {
            assert!(
                inst.transform[2] <= max_extent + 0.02,
                "{slug} visible turret {i} oversized: extent={} > max {max_extent}",
                inst.transform[2]
            );
        }
    }
}

#[test]
fn rnd_001_build_atlas_supports_more_than_four_custom_turret_slots() {
    let dir = make_temp_dir("slots_gt4");
    let png_slot4 = dir.path().join("slot4.png");
    let png_slot8 = dir.path().join("slot8.png");
    write_solid_png(&png_slot4, [255, 80, 40, 255], 32, 32);
    write_solid_png(&png_slot8, [40, 220, 255, 255], 32, 32);

    let proto = unit_proto(
        901,
        "core:experimental_tank",
        UnitTraitsProto {
            turrets: vec![
                turret_proto("cannon_fl"),
                turret_proto("cannon_fr"),
                turret_proto("cannon_rl"),
                turret_proto("cannon_rr"),
                turret_proto("base_fl"),
                turret_proto("base_fr"),
                turret_proto("base_rl"),
                turret_proto("base_rr"),
                turret_proto("antiair1"),
                turret_proto("antiair2"),
            ],
            ..UnitTraitsProto::default()
        },
    );

    let mut turret_paths = BTreeMap::new();
    turret_paths.insert((UnitTypeId(901), "base_fl".to_owned()), png_slot4);
    turret_paths.insert((UnitTypeId(901), "antiair1".to_owned()), png_slot8);

    let (atlas, warnings) =
        build_unit_atlas_from_registry(&[proto], &BTreeMap::new(), &turret_paths);
    assert!(
        warnings.is_empty(),
        "slots >= 4 must be supported with zero warnings (got {warnings:?})"
    );
    let entry = atlas
        .entry_by_slug("experimental_tank")
        .expect("experimental_tank entry");
    let t4 = entry.turret_at(4).expect("slot 4 custom tile");
    let t8 = entry.turret_at(8).expect("slot 8 custom tile");
    assert!(t4 >= FIRST_CUSTOM_TILE);
    assert!(t8 >= FIRST_CUSTOM_TILE);
    assert_ne!(t4, t8);
    // Unoverridden vanilla slots must stay intact!
    assert_eq!(
        entry.turret_at(0),
        Some(TurretArchetype::ExpTankQuad.tile_index())
    );
    assert_eq!(
        entry.turret_at(9),
        Some(TurretArchetype::AaSamT2.tile_index())
    );

    let snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        units: vec![RenderUnit {
            id: UnitId::new(9, 0),
            code_name: "core:experimental_tank".to_owned(),
            pos: [16.0, 16.0],
            radius: 1.85,
            turrets: firing_turrets(10),
            ..Default::default()
        }],
        ..Default::default()
    };
    let prep = prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
        &snap, None, &atlas, 256, 256,
    );
    let rendered_tiles: Vec<u8> = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .map(rw_render::GpuInstance::subkind)
        .collect();
    assert!(rendered_tiles.contains(&t4));
    assert!(rendered_tiles.contains(&t8));
}

#[test]
fn rnd_002_offset_building_overlays_and_3x3_2x2_data_driven_footprints() {
    // 1. Offset buildings: selection bracket, HP/build bars, and control-group badge MUST center
    //    on the visual `building_transform` center, NOT raw `unit.pos`!
    let tile_size = 2.0_f32;
    for (slug, delta, footprint) in [
        ("supply_depot", [-0.5_f32, -0.5], [2.0_f32, 2.0]),
        ("supply_depot_t2", [-0.5, -0.5], [2.0, 2.0]),
        ("wall_v", [0.5, 0.0], [2.0, 1.0]),
        ("sea_factory_t1", [0.0, 0.5], [3.0, 4.0]),
        ("sea_factory_t2", [0.0, 0.5], [3.0, 4.0]),
        ("laboratory", [0.0, 0.5], [5.0, 5.0]),
    ] {
        let origin = [10.0_f32, 10.0];
        let center_x = origin[0] + delta[0] * tile_size;
        let center_y = origin[1] + delta[1] * tile_size;
        let half_w = footprint[0] * tile_size * 0.5;
        let half_h = footprint[1] * tile_size * 0.5;

        let snap = RenderSnapshot {
            camera: Camera2D::new(origin, 28.0),
            tile_size,
            units: vec![RenderUnit {
                id: UnitId::new(1, 0),
                code_name: format!("core:{slug}"),
                pos: origin,
                radius: 1.0,
                is_structure: true,
                selected: true,
                control_group: Some(3),
                hp_frac: 0.6,
                build_frac: 0.5,
                ..Default::default()
            }],
            ..Default::default()
        };
        let prep = prepare_frame(&snap, 400, 400);

        let bracket = prep
            .instances
            .iter()
            .find(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_SELECTION_BRACKET)
            .expect("selection bracket");
        assert!(
            (bracket.transform[0] - center_x).abs() < 1e-4
                && (bracket.transform[1] - center_y).abs() < 1e-4,
            "{slug} selection bracket not aligned to building_transform center"
        );
        assert!(
            (bracket.transform[2] - half_w * 1.10).abs() < 1e-4
                && (bracket.transform[3] - half_h * 1.10).abs() < 1e-4,
            "{slug} selection bracket extent must match rectangular building footprint"
        );

        let bars: Vec<_> = prep
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
            .collect();
        assert!(bars.len() >= 2, "{slug} expected HP + build bars");
        for bar in bars {
            assert!(
                (bar.transform[0] - center_x).abs() < 1e-4,
                "{slug} status bar X misaligned: got {}, expected {center_x}",
                bar.transform[0]
            );
            assert!(
                bar.transform[1] < center_y - half_h,
                "{slug} status bar must sit above visual building top"
            );
        }

        let badge = prep
            .instances
            .iter()
            .find(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_GROUP_BADGE)
            .expect("control group badge");
        assert!(
            (badge.transform[0] - (center_x + bracket.transform[2] * 0.88)).abs() < 1e-4
                && (badge.transform[1] - (center_y - bracket.transform[3] * 0.88)).abs() < 1e-4,
            "{slug} control-group badge misaligned"
        );
    }

    // 2. Missing 3x3 and 2x2 core structures stay grid-aligned (heading=0) with exact footprint!
    for (slug, fp) in [
        ("command_center", 3.0_f32),
        ("land_factory_t1", 3.0),
        ("land_factory_t2", 3.0),
        ("air_factory_t1", 3.0),
        ("air_factory_t2", 3.0),
        ("repair_bay", 3.0),
        ("turret_t1", 2.0),
        ("turret_t2", 2.0),
        ("turret_t3", 2.0),
        ("flame_turret", 2.0),
        ("artillery_turret_t1", 2.0),
        ("artillery_turret_t2", 2.0),
        ("lightning_turret_t1", 2.0),
        ("lightning_turret_t2", 2.0),
        ("aa_turret_t1", 2.0),
        ("aa_turret_t2", 2.0),
        ("aa_turret_t3", 2.0),
        ("flak_turret", 2.0),
        ("laser_defense_t1", 2.0),
        ("laser_defense_t2", 2.0),
    ] {
        let snap = RenderSnapshot {
            camera: Camera2D::new([10.0, 10.0], 24.0),
            tile_size: 1.0,
            units: vec![RenderUnit {
                id: UnitId::new(2, 0),
                code_name: format!("core:{slug}"),
                pos: [10.0, 10.0],
                radius: 1.5,
                heading: 0.7,
                is_structure: true,
                build_frac: 1.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let prep = prepare_frame(&snap, 320, 320);
        let hull = prep
            .instances
            .iter()
            .find(|i| i.kind() == KIND_UNIT_HULL)
            .expect("hull");
        assert!(
            hull.rot_kind[1].abs() < 1e-5,
            "{slug} must stay grid-aligned (no rotation)"
        );
        let expected_half = fp * 0.5;
        assert!(
            (hull.transform[2] - expected_half).abs() < 1e-4
                && (hull.transform[3] - expected_half).abs() < 1e-4,
            "{slug} hull half-extent {}x{} != {expected_half}",
            hull.transform[2],
            hull.transform[3]
        );
        let pad = prep
            .instances
            .iter()
            .find(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_FOUNDATION_PAD)
            .expect("foundation pad");
        assert!(
            pad.transform[2] <= expected_half + 1e-4 && pad.transform[3] <= expected_half + 1e-4,
            "{slug} foundation pad overflows occupied footprint"
        );
    }

    // 3. Data-driven custom modded building footprint via `build_unit_atlas_from_registry`!
    let custom_bldg = unit_proto(
        950,
        "my_mod:cyber_bunker",
        UnitTraitsProto {
            is_structure: Some(true),
            footprint_tiles: Some([4, 2]),
            footprint_anchor: Some([0, 0]),
            origin_half_tiles: Some([1, 1]),
            ..UnitTraitsProto::default()
        },
    );
    let (atlas, warnings) =
        build_unit_atlas_from_registry(&[custom_bldg], &BTreeMap::new(), &BTreeMap::new());
    assert_eq!(warnings, Vec::<String>::new());
    let snap = RenderSnapshot {
        camera: Camera2D::new([10.0, 10.0], 24.0),
        tile_size: 2.0,
        units: vec![RenderUnit {
            id: UnitId::new(3, 0),
            code_name: "my_mod:cyber_bunker".to_owned(),
            pos: [10.0, 10.0],
            radius: 1.0,
            heading: 0.9,
            is_structure: true,
            selected: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    let prep = prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
        &snap, None, &atlas, 320, 320,
    );
    let hull = prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_UNIT_HULL)
        .expect("custom building hull");
    // dx = 4*0.5 - 0 - 0.5 = +1.5 tiles (+3.0 world at tile_size=2.0), dy = 2*0.5 - 0 - 0.5 = +0.5 (+1.0 world)
    assert!((hull.transform[0] - 13.0).abs() < 1e-4);
    assert!((hull.transform[1] - 11.0).abs() < 1e-4);
    assert!((hull.transform[2] - 4.0).abs() < 1e-4);
    assert!((hull.transform[3] - 2.0).abs() < 1e-4);
    assert!(hull.rot_kind[1].abs() < 1e-5);
}

#[test]
fn rnd_003_render_to_view_validates_max_texture_dimension_2d() {
    crate::run_headless_gpu_test(|renderer| {
        let max_dim = renderer.device().limits().max_texture_dimension_2d;
        let target = renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("rnd003-target"),
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());

        // Oversized terrain width must return Err(TextureDimensionExceeded) instead of panicking!
        let huge_terrain = RenderSnapshot {
            map_width: max_dim + 1,
            map_height: 1,
            ..Default::default()
        };
        let err_view = renderer.render_to_view(&view, &huge_terrain, 64, 64);
        assert!(
            matches!(
                err_view,
                Err(RenderError::Budget(
                    RenderBudgetError::TextureDimensionExceeded { .. }
                ))
            ),
            "render_to_view must reject oversized terrain dimension, got {err_view:?}"
        );

        // Oversized fog dimension via `render_to_view_with_presentation` must also return Budget error!
        let huge_fog = RenderSnapshot {
            map_width: 16,
            map_height: 16,
            fog: Some(RenderFogGrid::filled(
                max_dim + 1,
                1,
                1.0,
                FogVisibility::Visible,
            )),
            ..Default::default()
        };
        let pres = ViewerPresentation::default();
        let err_pres =
            renderer.render_to_view_with_presentation(&view, &huge_fog, 64, 64, TeamId(0), &pres);
        assert!(
            matches!(
                err_pres,
                Err(RenderError::Budget(
                    RenderBudgetError::TextureDimensionExceeded { .. }
                ))
            ),
            "render_to_view_with_presentation must reject oversized fog dimension, got {err_pres:?}"
        );
        Ok(())
    });
}

#[test]
fn rnd_004_reset_match_resources_and_fog_disable_release_high_water_vram() {
    crate::run_headless_gpu_test(|renderer| {
        let spike_snap = RenderSnapshot {
            camera: Camera2D::new([32.0, 32.0], 8.0),
            map_width: 64,
            map_height: 64,
            fog: Some(RenderFogGrid::filled(64, 64, 1.0, FogVisibility::Explored)),
            units: (0..4_500_u32)
                .map(|i| RenderUnit {
                    id: UnitId::new(i + 1, 0),
                    code_name: "core:tank".to_owned(),
                    pos: [28.0 + (i % 64) as f32 * 0.12, 28.0 + (i / 64) as f32 * 0.11],
                    radius: 0.4,
                    turrets: vec![RenderTurret::default()],
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let (_, spike_stats) = renderer
            .render_to_rgba(&spike_snap, 128, 128)
            .expect("spike frame");
        assert!(spike_stats.instance_count > 8_192);

        // Explicit match reset drops high-water buffers back to baseline immediately.
        renderer.reset_match_resources();
        let calm_snap = RenderSnapshot {
            camera: Camera2D::new([8.0, 8.0], 16.0),
            map_width: 16,
            map_height: 16,
            units: vec![RenderUnit {
                id: UnitId::new(1, 0),
                pos: [8.0, 8.0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let cold_estimate = prepare_frame(&calm_snap, 128, 128).vram_estimate_bytes;
        let (_, after_reset) = renderer
            .render_to_rgba(&calm_snap, 128, 128)
            .expect("calm frame after reset");
        assert_eq!(after_reset.vram_estimate_bytes, cold_estimate);
        Ok(())
    });
}

#[test]
fn rnd_005_vanilla_hull_override_plus_secondary_turret_preserves_primary_turret() {
    let dir = make_temp_dir("rnd005");
    let custom_hull = dir.path().join("heavy_tank_hull.png");
    let custom_aa = dir.path().join("heavy_tank_aa.png");
    write_solid_png(&custom_hull, [180, 40, 220, 255], 32, 32);
    write_solid_png(&custom_aa, [40, 240, 120, 255], 32, 32);

    // 1. Vanilla `core:heavy_tank` overriding hull + slot 1 (`secondary`) MUST preserve slot 0!
    let vanilla_override = unit_proto(
        200,
        "core:heavy_tank",
        UnitTraitsProto {
            turrets: vec![turret_proto("main"), turret_proto("secondary")],
            ..UnitTraitsProto::default()
        },
    );
    // 2. Brand-new custom unit with ONLY slot 1 (`secondary`) keeps slot 0 empty (`None`)!
    let new_custom = unit_proto(
        201,
        "my_mod:offset_turret_unit",
        UnitTraitsProto {
            turrets: vec![turret_proto("pivot"), turret_proto("secondary")],
            ..UnitTraitsProto::default()
        },
    );

    let mut hulls = BTreeMap::new();
    hulls.insert(UnitTypeId(200), custom_hull.clone());
    hulls.insert(UnitTypeId(201), custom_hull);
    let mut turrets = BTreeMap::new();
    turrets.insert((UnitTypeId(200), "secondary".to_owned()), custom_aa.clone());
    turrets.insert((UnitTypeId(201), "secondary".to_owned()), custom_aa);

    let (atlas, warnings) =
        build_unit_atlas_from_registry(&[vanilla_override, new_custom], &hulls, &turrets);
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

    let ht = atlas.entry_by_slug("heavy_tank").expect("heavy_tank");
    assert!(ht.chassis_tile >= FIRST_CUSTOM_TILE);
    assert_eq!(
        ht.turret_tile,
        Some(TurretArchetype::HeavyTank.tile_index()),
        "overriding vanilla hull + slot 1 turret must NOT wipe vanilla primary turret"
    );
    assert!(
        ht.secondary_turret_tile
            .is_some_and(|t| t >= FIRST_CUSTOM_TILE)
    );

    let custom = atlas
        .entry_by_slug("my_mod:offset_turret_unit")
        .expect("new custom unit");
    assert_eq!(
        custom.turret_tile, None,
        "brand-new custom unit with named slot 1 only must keep slot 0 empty"
    );
    assert!(
        custom
            .secondary_turret_tile
            .is_some_and(|t| t >= FIRST_CUSTOM_TILE)
    );
}

#[test]
fn rnd_006_shared_map_static_reuse_interpolation_and_instance_staging() {
    let base = RenderSnapshot {
        tick: Tick(10),
        time_secs: 1.0,
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([16.0, 16.0], 20.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        elevation: vec![3_u8; 32 * 32],
        road_mask: vec![0_u8; 32 * 32],
        props: vec![RenderMapProp {
            pos: [12.0, 12.0],
            kind: RenderPropKind::PineTree,
            scale: 1.0,
            variant: 0,
        }],
        units: vec![
            RenderUnit {
                id: UnitId::new(1, 0),
                pos: [10.0, 10.0],
                heading: 0.0,
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(5, 0),
                pos: [20.0, 10.0],
                heading: 0.5,
                ..Default::default()
            },
        ],
        projectiles: vec![RenderProjectile {
            id: ProjectileId::new(7, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [12.0, 12.0],
            prev_pos: [11.0, 12.0],
            angle: 0.0,
            radius: 0.15,
            trail_width: 0.08,
            neon_glow: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            age_secs: 0.2,
            arc_height: 0.0,
            is_torpedo: false,
        }],
        shields: vec![RenderShield {
            unit_id: Some(UnitId::new(1, 0)),
            pos: [10.0, 10.0],
            radius: 1.2,
            strength_frac: 0.8,
            ..Default::default()
        }],
        ..Default::default()
    };

    let mut next = base.clone();
    next.tick = Tick(11);
    next.time_secs = 2.0;
    next.units[0].pos = [14.0, 10.0];
    next.units[1].pos = [22.0, 14.0];
    next.projectiles[0].pos = [16.0, 12.0];
    next.shields[0].pos = [14.0, 10.0];

    // 1. `interpolate_snapshots_into` matches `interpolate_snapshots` AND reuses static Vec buffers!
    let expected = interpolate_snapshots(&base, &next, 0.5);
    let mut reusable = base.clone();
    let terrain_ptr_before = reusable.terrain.as_ptr();
    let elev_ptr_before = reusable.elevation.as_ptr();
    let road_ptr_before = reusable.road_mask.as_ptr();
    let props_ptr_before = reusable.props.as_ptr();
    interpolate_snapshots_into(&base, &next, 0.5, &mut reusable);
    assert_eq!(reusable, expected);
    assert_eq!(reusable.terrain.as_ptr(), terrain_ptr_before);
    assert_eq!(reusable.elevation.as_ptr(), elev_ptr_before);
    assert_eq!(reusable.road_mask.as_ptr(), road_ptr_before);
    assert_eq!(reusable.props.as_ptr(), props_ptr_before);

    // 2. Unsorted fallback path produces identical interpolation!
    let mut unsorted_prev = base.clone();
    unsorted_prev.units.reverse();
    let unsorted_interp = interpolate_snapshots(&unsorted_prev, &next, 0.5);
    assert_eq!(unsorted_interp.units, expected.units);

    // 3. `SharedMapStatic` + `prepare_frame_with_shared_map` matches fingerprint & hits cache!
    let shared: SharedMapStatic = base.extract_shared_map();
    assert_eq!(shared.fingerprint, compute_terrain_fingerprint(&base));
    let atlas = global_unit_atlas();
    let frame_a = prepare_frame_with_shared_map(&base, &shared, atlas, 128, 128);
    let frame_b = prepare_frame_with_shared_map(&next, &shared, atlas, 128, 128);
    assert!(Arc::ptr_eq(&frame_a.terrain_rgba, &frame_b.terrain_rgba));
    assert_eq!(frame_a.terrain_fingerprint, shared.fingerprint);
    assert_eq!(frame_b.terrain_fingerprint, shared.fingerprint);

    // 4. `write_instance_bytes_into` reuses staging capacity and matches `instance_bytes()`!
    let mut staging = Vec::new();
    frame_a.write_instance_bytes_into(&mut staging);
    assert_eq!(staging, frame_a.instance_bytes());
    let cap_after_first = staging.capacity();
    let ptr_after_first = staging.as_ptr();
    frame_b.write_instance_bytes_into(&mut staging);
    assert_eq!(staging, frame_b.instance_bytes());
    assert_eq!(staging.capacity(), cap_after_first);
    assert_eq!(staging.as_ptr(), ptr_after_first);
}

#[test]
fn rnd_007_upload_unit_atlas_invalidates_generation_and_surface_errors_are_structured() {
    let _atlas_lock = crate::lock_global_atlas();
    for err in [
        RenderError::SurfaceLost,
        RenderError::SurfaceOutdated,
        RenderError::SurfaceTimeout,
        RenderError::SurfaceOccluded,
    ] {
        assert_ne!(err.to_string(), "");
    }

    crate::run_headless_gpu_test(|renderer| {
        let active = active_unit_atlas();
        let _ = renderer.sync_unit_atlas(&active);
        assert_eq!(renderer.uploaded_atlas_generation(), active.generation());

        // Manual upload of a custom atlas MUST invalidate cached generation so sync_unit_atlas restores!
        let custom = UnitAtlas::generate_default();
        renderer.upload_unit_atlas(&custom);
        assert_eq!(renderer.uploaded_atlas_generation(), u64::MAX);
        assert!(
            renderer.sync_unit_atlas(&active),
            "sync_unit_atlas must re-upload active atlas after manual upload_unit_atlas(&custom)"
        );
        assert_eq!(renderer.uploaded_atlas_generation(), active.generation());
        Ok(())
    });
}

#[test]
fn rnd_009_nan_camera_center_void_and_nan_unit_speed_zero_throttle() {
    // 1. `build_uniforms` sanitizes NaN camera center to finite 0.0.
    let nan_cam_snap = RenderSnapshot {
        camera: Camera2D::new([f32::NAN, 10.0], 16.0),
        map_width: 16,
        map_height: 16,
        terrain: vec![TerrainKind::IndustrialFloor; 16 * 16],
        ..Default::default()
    };
    let prep = prepare_frame(&nan_cam_snap, 64, 64);
    assert!(prep.uniforms.camera[0].is_finite());
    assert!(prep.uniforms.camera[1].is_finite());
    let (rgba, _) = render_snapshot_software(&nan_cam_snap, 64, 64);
    assert_eq!(rgba.len(), 64 * 64 * 4);

    // 2. Even if a PreparedFrame directly carries NaN camera coordinates, CPU terrain pass
    //    must output exact out-of-map dark void [0.04, 0.06, 0.08, 1.0] (~[10, 15, 20, 255]).
    let mut raw_nan_frame = prepare_frame(&RenderSnapshot::default(), 16, 16);
    raw_nan_frame.uniforms.camera[0] = f32::NAN;
    let (void_rgba, _) = render_prepared_to_rgba(&raw_nan_frame);
    for px in void_rgba.as_chunks::<4>().0 {
        assert_eq!(
            *px,
            [10, 15, 20, 255],
            "NaN camera coordinate must hit out_of_map void color"
        );
    }

    // 3. `unit.speed = NaN` must quantize throttle bits to 0 (NOT 12 / 0.8)!
    let nan_speed_snap = RenderSnapshot {
        camera: Camera2D::new([8.0, 8.0], 24.0),
        units: vec![RenderUnit {
            id: UnitId::new(1, 0),
            code_name: "core:tank".to_owned(),
            pos: [8.0, 8.0],
            speed: f32::NAN,
            hp_frac: 1.0,
            afterburner_active: false,
            primary_color: Rgba8::from_rgb(0x40, 0x50, 0x60),
            ..Default::default()
        }],
        ..Default::default()
    };
    let speed_prep = prepare_frame(&nan_speed_snap, 128, 128);
    let hull = speed_prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_UNIT_HULL)
        .expect("tank hull");
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let packed_motion = hull.color_accent[3].round() as u16;
    let throttle_nibble = (packed_motion >> 3) & 0xF;
    assert_eq!(
        throttle_nibble, 0,
        "NaN unit.speed must produce 0 throttle bits, got {throttle_nibble}"
    );
}
