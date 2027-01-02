//! Wave 17 Stage 17A visual regression & complete `rw-render` coverage tests:
//! 1. All-6-biome GPU-vs-CPU pixel parity suite (`NeonRidge`, `SlagCaldera`, `AshDesert`,
//!    `AcidWetlands`, `DarkArchipelago`, `ToxicHighlands`).
//! 2. Zero rogue `LightTank` turrets on all 14 turretless vanilla units (preserving custom mods).
//! 3. Multi-turret surface hardware and submerged launch flash suppression.
//! 4. `modular_spider` 6-socket hex chassis sprite, 6-turret hex fan + aligned muzzle flashes +
//!    6-slot recoil interpolation, and world-space cyan factory production/queue bar (GPU + CPU).
//! 5. Budget & `RenderError` paths (`DrawCallBudgetExceeded`, `VramBudgetExceeded`,
//!    `TextureDimensionExceeded`, `Io`, `PngEncode`).
//! 6. Custom mod PNG atlas GPU-vs-CPU parity (`upload_unit_atlas`, `render_to_rgba_with_atlas`,
//!    `render_to_rgba_with_unit_names`, `software::render_prepared_to_rgba_with_atlas`).
//! 7. `snapshot.rs` & `batch.rs` edge-case unit coverage (`screen_to_world`,
//!    `visible_world_bounds`, `sample_visibility`, `safe_zoom`, `safe_dpi_scale`, `wrap_angle_pi`,
//!    `prepare_frame_with_atlas`, `estimate_vram_bytes`, `ground_and_props_range`, `non_empty_count`).

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::float_cmp
)]

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};
use std::fs;

use rw_render::batch::{
    BatchRanges, KIND_ORDNANCE, KIND_OVERLAY, KIND_TURRET, KIND_UNIT_HULL, SUB_MUZZLE_FLASH,
    SUB_STATUS_BAR,
};
use rw_render::unit_atlas::{ATLAS_DIM, TILE_SIZE, TILES_PER_ROW};
use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, FogVisibility, MuzzleFlashStyle, RangeRingKind,
    RenderBudgetError, RenderError, RenderExplosion, RenderFogGhost, RenderFogGrid, RenderMapProp,
    RenderPropKind, RenderQuality, RenderRadarBlip, RenderRangeRing, RenderShield, RenderSnapshot,
    RenderTurret, RenderUnit, RenderWorkBeam, TurretArchetype, UnitAtlas, WorkBeamKind,
    estimate_vram_bytes, interpolate_snapshots, lerp_angle_shortest, load_png_file_to_rgba,
    prepare_frame, prepare_frame_with_atlas, prepare_frame_with_unit_names,
    render_prepared_to_rgba_with_atlas, render_snapshot_software, render_snapshot_to_png,
    render_snapshot_to_rgba, render_snapshot_to_rgba_with_atlas,
    render_snapshot_to_rgba_with_unit_names, validate_offscreen_dimensions,
    validate_prepared_budgets, wrap_angle_pi, write_rgba_png,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, ChassisSilhouette, Fixed, MoveDomain, PERF_BUDGETS, Rgba8,
    StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, UnitId, UnitTypeId, UnitVisualProto,
};

const ALL_SIX_BIOMES: [BiomeKind; 6] = [
    BiomeKind::NeonRidge,
    BiomeKind::SlagCaldera,
    BiomeKind::AshDesert,
    BiomeKind::AcidWetlands,
    BiomeKind::DarkArchipelago,
    BiomeKind::ToxicHighlands,
];

const ALL_14_TURRETLESS_VANILLA_UNITS: [&str; 14] = [
    "nuke_launcher",
    "anti_nuke_defense",
    "interceptor",
    "heavy_interceptor",
    "bomber",
    "fire_bee",
    "helicopter",
    "amphibious_jet",
    "missile_airship",
    "scout",
    "mech_engineer",
    "underwater_probe",
    "attack_submarine",
    "heavy_sub",
];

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

fn build_rich_biome_scene(biome: BiomeKind) -> RenderSnapshot {
    let w = 32_u32;
    let h = 32_u32;
    let total = (w * h) as usize;
    let mut terrain = vec![TerrainKind::IndustrialFloor; total];
    let mut elevation = vec![1_u8; total];
    let mut road_mask = vec![0_u8; total];

    let special_liquid = match biome {
        BiomeKind::SlagCaldera => TerrainKind::MoltenSlag,
        BiomeKind::AcidWetlands => TerrainKind::AcidSwamp,
        _ => TerrainKind::DeepWater,
    };

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            // Water/liquid channel down the middle with shallows on its shores.
            if (13..=17).contains(&x) {
                terrain[idx] = if x == 13 || x == 17 {
                    if special_liquid == TerrainKind::DeepWater {
                        TerrainKind::ShallowWater
                    } else {
                        special_liquid
                    }
                } else {
                    special_liquid
                };
                elevation[idx] = 0;
            } else if x >= 24 && y <= 10 {
                // Elevated cliff plateau in the NE corner.
                terrain[idx] = if x == 24 || y == 10 {
                    TerrainKind::MegastructureCliff
                } else {
                    TerrainKind::AshSand
                };
                elevation[idx] = 3;
            } else if y >= 22 && x <= 10 {
                terrain[idx] = TerrainKind::AshSand;
                elevation[idx] = 2;
            }
            // Horizontal bridge crossing the channel across rows 15..=16.
            if (15..=16).contains(&y) && (12..=18).contains(&x) {
                terrain[idx] = TerrainKind::Bridge;
                elevation[idx] = 1;
            }
            // Paved highway approaching the bridge.
            if (15..=16).contains(&y) && ((6..12).contains(&x) || (19..26).contains(&x)) {
                road_mask[idx] = 2;
            }
        }
    }
    terrain[(9 * w + 9) as usize] = TerrainKind::ResourceNode;

    let biome_prop = match biome {
        BiomeKind::SlagCaldera => RenderPropKind::LavaVent,
        BiomeKind::ToxicHighlands => RenderPropKind::IceSpire,
        BiomeKind::AcidWetlands => RenderPropKind::MarshReeds,
        BiomeKind::DarkArchipelago => RenderPropKind::PalmTree,
        BiomeKind::AshDesert => RenderPropKind::RockOutcrop,
        BiomeKind::NeonRidge => RenderPropKind::PineTree,
    };

    let props = vec![
        RenderMapProp {
            pos: [10.5, 12.5],
            kind: biome_prop,
            scale: 1.0,
            variant: 0,
        },
        RenderMapProp {
            pos: [22.0, 12.0],
            kind: RenderPropKind::Boulder,
            scale: 1.05,
            variant: 1,
        },
        RenderMapProp {
            pos: [21.5, 19.5],
            kind: RenderPropKind::MountainPeak,
            scale: 1.2,
            variant: 0,
        },
        RenderMapProp {
            pos: [11.5, 19.0],
            kind: RenderPropKind::Crater,
            scale: 0.95,
            variant: 2,
        },
        RenderMapProp {
            pos: [19.5, 14.0],
            kind: RenderPropKind::RuinWall,
            scale: 1.0,
            variant: 0,
        },
        RenderMapProp {
            pos: [15.5, 17.6],
            kind: RenderPropKind::BridgePiling,
            scale: 0.85,
            variant: 0,
        },
    ];

    // Fog grid: left/center Visible, upper-right Explored (with fog ghost), far-right Unexplored.
    let mut fog = RenderFogGrid::filled(w, h, 1.0, FogVisibility::Visible);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if x >= 23 {
                fog.cells[idx] = FogVisibility::Unexplored as u8;
            } else if x >= 19 && y <= 14 {
                fog.cells[idx] = FogVisibility::Explored as u8;
            }
        }
    }

    let units = vec![
        // Land tank with rotating turret + muzzle flash
        RenderUnit {
            id: UnitId::new(1, 0),
            code_name: "core:tank".to_owned(),
            team: TeamId(0),
            pos: [11.5, 15.5],
            heading: 0.1,
            radius: 0.85,
            chassis_shape: ChassisShape::Tank,
            selected: true,
            hp_frac: 0.82,
            turrets: vec![RenderTurret {
                angle: 0.15,
                barrel_length: 0.95,
                recoil: 0.45,
                muzzle_flash: 0.75,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: CYBERPUNK_HUD.accent_cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        // Producing factory with cyan world-space queue bar
        RenderUnit {
            id: UnitId::new(2, 0),
            code_name: "core:land_factory_t1".to_owned(),
            team: TeamId(0),
            pos: [9.5, 17.5],
            radius: 1.25,
            chassis_shape: ChassisShape::Factory,
            strategic_icon: StrategicIcon::Factory,
            is_structure: true,
            build_frac: 1.0,
            special_charge_frac: 0.62,
            ..Default::default()
        },
        // Extractor on resource node
        RenderUnit {
            id: UnitId::new(3, 0),
            code_name: "core:extractor_t2".to_owned(),
            team: TeamId(0),
            pos: [9.5, 9.5],
            radius: 0.95,
            chassis_shape: ChassisShape::Extractor,
            strategic_icon: StrategicIcon::Resource,
            is_structure: true,
            special_charge_frac: 0.85,
            ..Default::default()
        },
        // Air gunship casting shadow + spinning rotor
        RenderUnit {
            id: UnitId::new(4, 0),
            code_name: "core:gunship".to_owned(),
            team: TeamId(0),
            pos: [14.5, 12.5],
            altitude: 1.8,
            heading: -0.35,
            radius: 0.9,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            rotor_blades: 1,
            rotor_angle_rad: 0.9,
            speed: 3.0,
            turrets: vec![RenderTurret {
                angle: -0.35,
                ..Default::default()
            }],
            ..Default::default()
        },
        // Naval heavy battleship on water channel
        RenderUnit {
            id: UnitId::new(5, 0),
            code_name: "core:heavy_battleship".to_owned(),
            team: TeamId(1),
            pos: [15.5, 20.0],
            heading: -1.45,
            radius: 1.25,
            tier: 3,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::NavalShip,
            in_water: true,
            speed: 1.6,
            turrets: vec![
                RenderTurret {
                    offset: [0.5, 0.0],
                    angle: -1.2,
                    ..Default::default()
                },
                RenderTurret {
                    offset: [-0.4, 0.0],
                    angle: -1.6,
                    ..Default::default()
                },
                // Concealed torpedo tube (skipped cleanly!)
                RenderTurret {
                    offset: [0.0, 0.25],
                    angle: -1.45,
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
        // Builder emitting work beam
        RenderUnit {
            id: UnitId::new(6, 0),
            code_name: "core:builder".to_owned(),
            team: TeamId(0),
            pos: [11.8, 17.6],
            heading: PI,
            radius: 0.72,
            chassis_shape: ChassisShape::Builder,
            ..Default::default()
        },
    ];

    RenderSnapshot {
        tick: Tick(120),
        time_secs: 2.0,
        biome,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 18.0),
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        elevation,
        road_mask,
        props,
        units,
        work_beams: vec![RenderWorkBeam {
            start: [11.8, 17.6],
            end: [9.5, 17.5],
            kind: WorkBeamKind::Repair,
            intensity: 0.95,
        }],
        shields: vec![RenderShield {
            unit_id: Some(UnitId::new(1, 0)),
            pos: [11.5, 15.5],
            radius: 1.6,
            strength_frac: 0.85,
            hit_flash: 0.6,
            hit_angle: 0.4,
            color: CYBERPUNK_HUD.shield_cyan,
        }],
        explosions: vec![RenderExplosion {
            pos: [16.5, 15.5],
            radius: 2.2,
            progress: 0.42,
            kind: ExplosionKind::Medium,
            primary_color: Rgba8::from_rgb(0xFF, 0x6A, 0x1A),
            core_color: Rgba8::from_rgb(0xFF, 0xF4, 0xCC),
        }],
        fog: Some(fog),
        fog_ghosts: vec![RenderFogGhost {
            unit_type: UnitTypeId(10),
            code_name: "core:land_factory_t2".to_owned(),
            team: TeamId(1),
            pos: [20.5, 12.0],
            radius: 1.35,
            is_complete: true,
        }],
        radar_blips: vec![RenderRadarBlip {
            pos: [24.0, 16.0],
            team: TeamId(1),
            domain: MoveDomain::Land,
            pulse_phase: 0.35,
            color: CYBERPUNK_HUD.accent_amber,
        }],
        range_rings: vec![
            RenderRangeRing {
                pos: [11.5, 15.5],
                radius_tiles: 4.5,
                kind: RangeRingKind::Attack,
                dashed: false,
                alpha: 0.85,
            },
            RenderRangeRing {
                pos: [9.5, 17.5],
                radius_tiles: 3.5,
                kind: RangeRingKind::AntiNuke,
                dashed: true,
                alpha: 0.75,
            },
        ],
        ..Default::default()
    }
}

#[test]
fn w17_all_six_biomes_gpu_vs_cpu_pixel_parity() {
    let width = 256_u32;
    let height = 256_u32;
    let mut biome_cpu_frames: Vec<(BiomeKind, Vec<u8>)> = Vec::with_capacity(ALL_SIX_BIOMES.len());

    for biome in ALL_SIX_BIOMES {
        let snap = build_rich_biome_scene(biome);
        let (cpu_rgba, cpu_stats) = render_snapshot_software(&snap, width, height);
        assert!(
            cpu_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
            "{biome:?}: CPU draw_calls={} exceeded max {}",
            cpu_stats.draw_calls,
            PERF_BUDGETS.max_draw_calls_per_frame
        );
        assert!(
            cpu_stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
            "{biome:?}: VRAM estimate exceeded 150 MiB"
        );

        let (gpu_rgba, gpu_stats) = render_snapshot_to_rgba(&snap, width, height)
            .unwrap_or_else(|e| panic!("{biome:?}: offscreen render failed: {e}"));

        assert_eq!(
            gpu_stats.draw_calls, cpu_stats.draw_calls,
            "{biome:?}: GPU vs CPU draw_calls mismatch"
        );
        let mean_diff = mean_rgb_channel_diff(&cpu_rgba, &gpu_rgba);
        assert!(
            mean_diff < 5.0,
            "{biome:?}: GPU (used_gpu={}) vs CPU pixel parity diverged (mean_channel_diff={mean_diff:.3})",
            gpu_stats.used_gpu
        );

        biome_cpu_frames.push((biome, cpu_rgba));
    }

    // Verify every pair of biomes renders a clearly distinct palette & scene (no aliased biomes).
    for i in 0..biome_cpu_frames.len() {
        for j in (i + 1)..biome_cpu_frames.len() {
            let (b_a, ref px_a) = biome_cpu_frames[i];
            let (b_b, ref px_b) = biome_cpu_frames[j];
            let pair_diff = mean_rgb_channel_diff(px_a, px_b);
            assert!(
                pair_diff > 3.0,
                "biomes {b_a:?} and {b_b:?} rendered too similarly (mean_diff={pair_diff:.3})"
            );
        }
    }
}

#[test]
fn w17_turretless_vanilla_units_emit_zero_turret_instances_while_custom_mod_turrets_preserved() {
    // 1. All 14 turretless vanilla units must emit ZERO KIND_TURRET instances even when SimWorld
    //    exports non-empty `unit.turrets` weapon mounts!
    let mut units = Vec::with_capacity(ALL_14_TURRETLESS_VANILLA_UNITS.len());
    let mut name_map = HashMap::with_capacity(ALL_14_TURRETLESS_VANILLA_UNITS.len());
    for (idx, &slug) in ALL_14_TURRETLESS_VANILLA_UNITS.iter().enumerate() {
        let uid = UnitId::new((idx as u32) + 10, 0);
        let col = (idx % 5) as f32;
        let row = (idx / 5) as f32;
        name_map.insert(uid, format!("core:{slug}"));
        units.push(RenderUnit {
            id: uid,
            code_name: format!("core:{slug}"),
            team: TeamId(0),
            pos: [6.0 + col * 4.5, 6.0 + row * 5.0],
            radius: 1.0,
            turrets: vec![
                RenderTurret {
                    offset: [0.0, 0.0],
                    angle: 0.4,
                    barrel_length: 1.1,
                    muzzle_flash: 0.8,
                    ..Default::default()
                },
                RenderTurret {
                    offset: [0.2, 0.15],
                    angle: -0.3,
                    barrel_length: 0.9,
                    muzzle_flash: 0.0,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
    }

    let snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 12.0], 18.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units,
        ..Default::default()
    };

    let prep_embedded = prepare_frame(&snap, 512, 384);
    let turret_count_embedded = prep_embedded
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .count();
    let hull_count_embedded = prep_embedded
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_UNIT_HULL)
        .count();
    assert_eq!(
        hull_count_embedded,
        ALL_14_TURRETLESS_VANILLA_UNITS.len(),
        "all 14 turretless vanilla unit hulls must render"
    );
    assert_eq!(
        turret_count_embedded, 0,
        "all 14 turretless vanilla units must emit ZERO KIND_TURRET instances"
    );

    // Also verify when code_name comes exclusively from `unit_code_names` HashMap.
    let mut snap_via_map = snap.clone();
    for u in &mut snap_via_map.units {
        u.code_name.clear();
    }
    let prep_via_map = prepare_frame_with_unit_names(&snap_via_map, &name_map, 512, 384);
    let turret_count_map = prep_via_map
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .count();
    assert_eq!(
        turret_count_map, 0,
        "all 14 turretless vanilla units resolved via unit_code_names must emit ZERO KIND_TURRET"
    );

    // 2. Verify custom modded units WITH registered turrets still emit their custom turret tile!
    let mut custom_atlas = UnitAtlas::generate_default();
    let visual = UnitVisualProto {
        silhouette: ChassisSilhouette::TrackedHull,
        primary_gunmetal: Rgba8::from_rgb(0x20, 0x26, 0x34),
        secondary_plate: Rgba8::from_rgb(0x36, 0x42, 0x58),
        neon_accent: Rgba8::from_rgb(0x00, 0xFF, 0xAA),
        emissive_intensity: Fixed::ONE,
        trail_style: TrailStyle::SlagSpark,
        strategic_icon: StrategicIcon::Tank,
        scale: Fixed::ONE,
        sprite: None,
    };
    let proc_entry = custom_atlas.register_custom_unit("w17_mod:rail_crawler", &visual);
    let proc_turret_tile = proc_entry
        .turret_tile
        .expect("procedural custom unit has turret tile");

    let hull_rgba = vec![210_u8; 32 * 32 * 4];
    let turret_rgba = vec![180_u8; 32 * 32 * 4];
    let png_entry = custom_atlas.register_custom_unit_rgba(
        "w17_mod:custom_bomber_gunship",
        &hull_rgba,
        32,
        32,
        Some((&turret_rgba, 32, 32)),
        Some(&visual),
    );
    let png_turret_tile = png_entry
        .turret_tile
        .expect("custom RGBA unit with turret PNG has turret tile");

    // Turretless custom RGBA mod unit (turret_rgba = None) must emit ZERO KIND_TURRET.
    let turretless_mod_entry = custom_atlas.register_custom_unit_rgba(
        "w17_mod:unarmed_drone",
        &hull_rgba,
        32,
        32,
        None,
        Some(&visual),
    );
    assert!(turretless_mod_entry.turret_tile.is_none());

    let mod_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![
            RenderUnit {
                id: UnitId::new(201, 0),
                code_name: "w17_mod:rail_crawler".to_owned(),
                pos: [12.0, 16.0],
                turrets: vec![RenderTurret::default()],
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(202, 0),
                code_name: "w17_mod:custom_bomber_gunship".to_owned(),
                pos: [16.0, 16.0],
                turrets: vec![RenderTurret::default()],
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(203, 0),
                code_name: "w17_mod:unarmed_drone".to_owned(),
                pos: [20.0, 16.0],
                turrets: vec![RenderTurret::default()],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let mod_prep = prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
        &mod_snap,
        None,
        &custom_atlas,
        320,
        240,
    );
    let mod_turret_tiles: Vec<u8> = mod_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .map(rw_render::GpuInstance::subkind)
        .collect();
    assert_eq!(
        mod_turret_tiles,
        vec![proc_turret_tile, png_turret_tile],
        "custom mod turrets must render while turretless custom mod skips KIND_TURRET"
    );
}

#[test]
fn w17_multi_turret_deck_tubes_and_underwater_flash_suppression() {
    // 1. Carrier (exact live mods/core 6-turret layout:
    //    [0]=flak_pivot(can_shoot=false), [1]=flak_pod_l, [2]=flak_pod_r,
    //    [3]=antisub_tubes(underwater), [4]=starboard_plasma, [5]=port_plasma)
    let carrier_radius = 2.65_f32;
    let carrier = RenderUnit {
        id: UnitId::new(1, 0),
        code_name: "core:carrier".to_owned(),
        pos: [16.0, 16.0],
        radius: carrier_radius,
        tier: 4,
        domain: MoveDomain::Naval,
        chassis_shape: ChassisShape::NavalShip,
        in_water: true,
        turrets: vec![
            // [0] flak_pivot (can_shoot=false) -> skipped, no turret or flash
            RenderTurret {
                offset: [-0.95, 0.0],
                angle: 0.3,
                muzzle_flash: 0.95,
                ..Default::default()
            },
            // [1] flak_pod_l
            RenderTurret {
                offset: [-0.45, 0.25],
                angle: 0.3,
                muzzle_flash: 0.85,
                ..Default::default()
            },
            // [2] flak_pod_r
            RenderTurret {
                offset: [-0.45, -0.25],
                angle: 0.3,
                muzzle_flash: 0.85,
                ..Default::default()
            },
            // [3] antisub_tubes (deck tube rotates, torpedo launches below waterline)
            RenderTurret {
                offset: [0.0, 0.0],
                angle: 0.0,
                muzzle_flash: 0.95,
                ..Default::default()
            },
            // [4] starboard_plasma
            RenderTurret {
                offset: [-0.20, 0.85],
                angle: 1.5,
                muzzle_flash: 0.85,
                ..Default::default()
            },
            // [5] port_plasma
            RenderTurret {
                offset: [-0.20, -0.85],
                angle: -1.5,
                muzzle_flash: 0.85,
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let carrier_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 28.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::DeepWater; 32 * 32],
        units: vec![carrier],
        ..Default::default()
    };
    let carrier_prep = prepare_frame(&carrier_snap, 256, 256);
    let carrier_turrets: Vec<_> = carrier_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .collect();
    let carrier_flashes: Vec<_> = carrier_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
        .collect();
    assert_eq!(
        carrier_turrets.len(),
        5,
        "carrier must skip flak_pivot [0] and render all 5 live mounts [1..=5]"
    );
    assert_eq!(
        carrier_flashes.len(),
        4,
        "carrier must omit surface muzzle flash for flak_pivot [0] and underwater antisub_tubes [3]"
    );
    assert_eq!(
        carrier_turrets[2].params[3], 0.0,
        "no embedded flash on the torpedo tube (3rd visible turret = slot 3)"
    );
    assert_eq!(
        carrier_turrets[0].subkind(),
        TurretArchetype::CarrierAa.tile_index()
    );
    assert_eq!(
        carrier_turrets[1].subkind(),
        TurretArchetype::CarrierAa.tile_index()
    );
    assert_eq!(
        carrier_turrets[2].subkind(),
        TurretArchetype::SubDefenseLauncher.tile_index()
    );
    assert_eq!(
        carrier_turrets[3].subkind(),
        TurretArchetype::CarrierDefense.tile_index()
    );
    assert_eq!(
        carrier_turrets[4].subkind(),
        TurretArchetype::CarrierDefense.tile_index()
    );
    assert!(
        (carrier_turrets[3].transform[2] - carrier_radius * 0.44).abs() < 0.02
            && (carrier_turrets[4].transform[2] - carrier_radius * 0.44).abs() < 0.02,
        "carrier broadside plasma turrets [4..=5] must use clean ~0.44*radius scale"
    );
    assert!(
        (carrier_turrets[0].transform[2] - carrier_radius * 0.34).abs() < 0.02
            && (carrier_turrets[1].transform[2] - carrier_radius * 0.34).abs() < 0.02,
        "carrier AA SAM pods [1..=2] must use compact ~0.34*radius scale"
    );

    // 2. Live mods/core multi-turret layouts & underwater launch suppression on
    //    heavy_battleship (5), nautilus (7, surfaced & submerged), missile_ship (2),
    //    and combat_engineer (3)!
    let cases: [(&str, usize, bool, Vec<u8>, usize); 5] = [
        (
            "heavy_battleship",
            5,
            false,
            vec![
                TurretArchetype::NavalHeavyBattleship.tile_index(),
                TurretArchetype::NavalCasemate.tile_index(),
                TurretArchetype::SubDefenseLauncher.tile_index(),
                TurretArchetype::CarrierAa.tile_index(),
                TurretArchetype::CarrierAa.tile_index(),
            ],
            4,
        ),
        (
            "nautilus",
            7,
            false,
            vec![
                TurretArchetype::NautilusPod.tile_index(),
                TurretArchetype::NautilusPod.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
            ],
            6,
        ),
        (
            "nautilus",
            7,
            true,
            vec![
                TurretArchetype::NautilusPod.tile_index(),
                TurretArchetype::NautilusPod.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
                TurretArchetype::NautilusTube.tile_index(),
            ],
            0,
        ),
        (
            "missile_ship",
            2,
            false,
            vec![
                TurretArchetype::NavalMissile.tile_index(),
                TurretArchetype::SubDefenseLauncher.tile_index(),
            ],
            1,
        ),
        (
            "combat_engineer",
            3,
            false,
            vec![
                TurretArchetype::CombatEngineer.tile_index(),
                TurretArchetype::EngineerTube.tile_index(),
            ],
            1,
        ),
    ];

    for (slug, sim_turret_count, is_submerged, expected_tiles, expected_flashes) in cases {
        let unit = RenderUnit {
            id: UnitId::new(50, 0),
            code_name: format!("core:{slug}"),
            pos: [16.0, 16.0],
            radius: 1.25,
            is_submerged,
            turrets: (0..sim_turret_count)
                .map(|idx| RenderTurret {
                    offset: [0.3 - idx as f32 * 0.15, 0.0],
                    angle: 0.2 * idx as f32,
                    muzzle_flash: 0.9,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let snap = RenderSnapshot {
            camera: Camera2D::new([16.0, 16.0], 24.0),
            map_width: 32,
            map_height: 32,
            terrain: vec![TerrainKind::DeepWater; 32 * 32],
            units: vec![unit],
            ..Default::default()
        };
        let prep = prepare_frame(&snap, 256, 256);
        let tiles: Vec<u8> = prep
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_TURRET)
            .map(rw_render::GpuInstance::subkind)
            .collect();
        let flashes = prep
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
            .count();
        assert_eq!(
            tiles, expected_tiles,
            "{slug} (sub={is_submerged}): wrong turret tiles"
        );
        assert_eq!(
            flashes, expected_flashes,
            "{slug} (sub={is_submerged}): wrong surface muzzle flash count"
        );
    }

    // 3. GPU vs CPU render parity check on carrier scene.
    let (cpu_rgba, _) = render_snapshot_software(&carrier_snap, 256, 256);
    let (gpu_rgba, _) = render_snapshot_to_rgba(&carrier_snap, 256, 256).expect("carrier GPU");
    let diff = mean_rgb_channel_diff(&cpu_rgba, &gpu_rgba);
    assert!(
        diff < 4.5,
        "carrier multi-turret GPU/CPU parity diverged: mean_diff={diff:.3}"
    );
}

#[test]
fn w17_modular_spider_six_hex_sockets_aligned_muzzle_flashes_recoil_and_factory_queue_bar() {
    // 1. Verify `paint_modular_spider` paints 6 glowing hexagonal hardpoint sockets on the chassis!
    let atlas = UnitAtlas::generate_default();
    let spider_entry = atlas
        .entry_by_slug("modular_spider")
        .expect("modular_spider atlas entry");
    let tile_col = u32::from(spider_entry.chassis_tile) % TILES_PER_ROW;
    let tile_row = u32::from(spider_entry.chassis_tile) / TILES_PER_ROW;
    let ox = tile_col * TILE_SIZE;
    let oy = tile_row * TILE_SIZE;

    let hex_sockets: [(f32, f32); 6] = [
        (0.34, -0.25),
        (0.34, 0.25),
        (0.0, -0.41),
        (0.0, 0.41),
        (-0.34, -0.25),
        (-0.34, 0.25),
    ];
    for (idx, &(sx, sy)) in hex_sockets.iter().enumerate() {
        // TileCanvas maps [-1, 1] -> 64.0 + v * 60.0 (preserving 2px+ transparent guard border).
        let px = (64.0 + sx * 60.0)
            .round()
            .clamp(0.0, (TILE_SIZE - 1) as f32) as u32;
        let py = (64.0 + sy * 60.0)
            .round()
            .clamp(0.0, (TILE_SIZE - 1) as f32) as u32;
        let off = (((oy + py) * ATLAS_DIM + (ox + px)) * 4) as usize;
        let px_rgba = &atlas.pixels[off..off + 4];
        assert!(
            px_rgba[2] >= 200 && px_rgba[3] >= 240,
            "modular_spider hex socket #{idx} at ({sx}, {sy}) must have bright emissive core (rgba={px_rgba:?})"
        );
    }

    // 2. Verify all 6 Modular Spider turrets animate recoil (slots 0..6) AND share exact world-mount
    //    + extent math with muzzle flash emission (both hex-fanned and explicit offsets)!
    let spider_radius = 2.0_f32;
    let styles = [
        MuzzleFlashStyle::Cannon,
        MuzzleFlashStyle::Artillery,
        MuzzleFlashStyle::Tesla,
        MuzzleFlashStyle::Missile,
        MuzzleFlashStyle::Laser,
        MuzzleFlashStyle::Minigun,
    ];
    let recoils = [0.10_f32, 0.25, 0.45, 0.65, 0.80, 0.95];
    let angles = [0.0_f32, 0.55, 1.25, -0.8, -1.9, 2.5];

    let spider_fanned = RenderUnit {
        id: UnitId::new(42, 0),
        code_name: "core:modular_spider".to_owned(),
        pos: [16.0, 16.0],
        heading: 0.35,
        radius: spider_radius,
        chassis_shape: ChassisShape::Spider,
        turrets: (0..6)
            .map(|i| RenderTurret {
                offset: [-0.25, 0.0], // coincident -> triggers 6-slot hex fan!
                angle: angles[i],
                barrel_length: 1.6,
                barrel_width: 0.2,
                barrel_count: 2,
                recoil: recoils[i],
                muzzle_flash: 0.92,
                muzzle_style: styles[i],
                accent_color: CYBERPUNK_HUD.accent_cyan,
            })
            .collect(),
        ..Default::default()
    };

    let spider_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 32.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![spider_fanned.clone()],
        ..Default::default()
    };
    let spider_prep = prepare_frame(&spider_snap, 320, 320);
    let turrets: Vec<_> = spider_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .collect();
    let flashes: Vec<_> = spider_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
        .collect();
    assert_eq!(turrets.len(), 6, "all 6 modular_spider turrets emitted");
    assert_eq!(
        flashes.len(),
        6,
        "all 6 modular_spider muzzle flashes emitted"
    );

    let tip_frac = spider_entry.turret_tip_x.clamp(0.35, 0.94);
    for i in 0..6 {
        let t = turrets[i];
        let f = flashes[i];
        let extent = t.transform[2];
        assert!(
            (extent - spider_radius * 0.42).abs() < 1e-4,
            "slot {i} extent={extent} must equal 0.42 * radius"
        );
        // Verify per-slot recoil passed into shader params[2] for all 6 slots (including slots 4 & 5!).
        assert!(
            (t.params[2] - recoils[i] * 0.55).abs() < 1e-4,
            "slot {i} recoil param mismatch: got {}, expected {}",
            t.params[2],
            recoils[i] * 0.55
        );
        // Verify muzzle flash center sits strictly on the turret's firing axis right at its barrel tip!
        let (t_cos, t_sin) = (t.rot_kind[0], t.rot_kind[1]);
        let flash_half_len = f.transform[2];
        let expected_tip_x = t.transform[0] + t_cos * (tip_frac * extent + flash_half_len * 0.34);
        let expected_tip_y = t.transform[1] + t_sin * (tip_frac * extent + flash_half_len * 0.34);
        let err = (f.transform[0] - expected_tip_x).hypot(f.transform[1] - expected_tip_y);
        assert!(
            err < 1e-3,
            "modular_spider slot {i} muzzle flash misaligned with hex-fanned turret tip (err={err:.5})"
        );
    }

    // Also verify explicit sim `modular_spider_slot_offset` coordinates align all 6 flashes cleanly!
    let sim_hex_offsets: [[f32; 2]; 6] = [
        [0.55, -0.45],
        [0.55, 0.45],
        [0.0, -0.70],
        [0.0, 0.70],
        [-0.55, -0.45],
        [-0.55, 0.45],
    ];
    let mut explicit_snap = spider_snap.clone();
    for (i, t) in explicit_snap.units[0].turrets.iter_mut().enumerate() {
        t.offset = sim_hex_offsets[i];
    }
    let explicit_prep = prepare_frame(&explicit_snap, 320, 320);
    let exp_turrets: Vec<_> = explicit_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .collect();
    let exp_flashes: Vec<_> = explicit_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_ORDNANCE && i.subkind() == SUB_MUZZLE_FLASH)
        .collect();
    assert_eq!(exp_turrets.len(), 6);
    assert_eq!(exp_flashes.len(), 6);
    for i in 0..6 {
        let t = exp_turrets[i];
        let f = exp_flashes[i];
        let (t_cos, t_sin) = (t.rot_kind[0], t.rot_kind[1]);
        let expected_tip_x =
            t.transform[0] + t_cos * (tip_frac * t.transform[2] + f.transform[2] * 0.34);
        let expected_tip_y =
            t.transform[1] + t_sin * (tip_frac * t.transform[2] + f.transform[2] * 0.34);
        let err = (f.transform[0] - expected_tip_x).hypot(f.transform[1] - expected_tip_y);
        assert!(
            err < 1e-3,
            "explicit-offset modular_spider slot {i} muzzle flash misaligned (err={err:.5})"
        );
    }

    // Verify 6-slot recoil interpolation in `interpolate_snapshots` across slots 0..6.
    let mut spider_next = spider_snap.clone();
    for (i, t) in spider_next.units[0].turrets.iter_mut().enumerate() {
        t.recoil = (recoils[i] * 0.5).clamp(0.0, 1.0);
    }
    let mid_snap = interpolate_snapshots(&spider_snap, &spider_next, 0.5);
    assert_eq!(mid_snap.units[0].turrets.len(), 6);
    for (i, t) in mid_snap.units[0].turrets.iter().enumerate() {
        let expected = recoils[i] * 0.75;
        assert!(
            (t.recoil - expected).abs() < 1e-4,
            "interpolated slot {i} recoil={} expected {expected}",
            t.recoil
        );
    }

    // 3. World-space factory production/queue progress bar rendering on GPU + CPU!
    let producing_factory = RenderUnit {
        id: UnitId::new(80, 0),
        code_name: "core:land_factory_t1".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.4,
        chassis_shape: ChassisShape::Factory,
        strategic_icon: StrategicIcon::Factory,
        is_structure: true,
        hp_frac: 1.0,
        build_frac: 1.0,           // completed factory (NOT under construction!)
        special_charge_frac: 0.65, // active unit production progress!
        ..Default::default()
    };
    let mut idle_factory = producing_factory.clone();
    idle_factory.special_charge_frac = 0.0;

    let mut under_const_factory = producing_factory.clone();
    under_const_factory.build_frac = 0.45;
    under_const_factory.special_charge_frac = 0.0;

    let fabricator = RenderUnit {
        id: UnitId::new(81, 0),
        code_name: String::new(), // resolved via HashMap!
        pos: [10.0, 16.0],
        radius: 1.2,
        chassis_shape: ChassisShape::Factory,
        is_structure: true,
        build_frac: 1.0,
        special_charge_frac: 0.85,
        ..Default::default()
    };
    let anti_nuke = RenderUnit {
        id: UnitId::new(82, 0),
        code_name: "core:anti_nuke_defense".to_owned(),
        pos: [22.0, 16.0],
        radius: 1.2,
        chassis_shape: ChassisShape::NukeSilo,
        is_structure: true,
        build_frac: 1.0,
        special_charge_frac: 0.50,
        ..Default::default()
    };

    let producing_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 40.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![producing_factory],
        ..Default::default()
    };
    let idle_snap = RenderSnapshot {
        units: vec![idle_factory],
        ..producing_snap.clone()
    };
    let under_const_snap = RenderSnapshot {
        units: vec![under_const_factory],
        ..producing_snap.clone()
    };

    let prep_prod = prepare_frame(&producing_snap, 256, 256);
    let prod_bars: Vec<_> = prep_prod
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
        .collect();
    assert_eq!(
        prod_bars.len(),
        1,
        "completed full-HP producing factory must emit only its cyan production queue bar (D19)"
    );
    let queue_bar = prod_bars[0];
    let cyan = CYBERPUNK_HUD.accent_cyan.to_f32_array();
    assert!(
        (queue_bar.color_primary[0] - cyan[0]).abs() < 0.02
            && (queue_bar.color_primary[1] - cyan[1]).abs() < 0.02
            && (queue_bar.color_primary[2] - cyan[2]).abs() < 0.02,
        "factory production queue bar must use crisp cyan accent color"
    );
    assert!((queue_bar.params[0] - 0.65).abs() < 1e-4);
    let prod_hull = prep_prod
        .instances
        .iter()
        .find(|i| i.kind() == KIND_UNIT_HULL)
        .expect("factory hull");
    assert!(
        (prod_hull.params[1] - 1.0).abs() < 1e-4,
        "completed producing factory hull must stay solid (no construction hologram)"
    );

    let prep_idle = prepare_frame(&idle_snap, 256, 256);
    assert_eq!(
        prep_idle
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
            .count(),
        0,
        "idle full-HP unselected factory must emit 0 status bars"
    );

    let prep_const = prepare_frame(&under_const_snap, 256, 256);
    let const_bars: Vec<_> = prep_const
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
        .collect();
    assert_eq!(const_bars.len(), 1);
    let amber = CYBERPUNK_HUD.energy_amber.to_f32_array();
    assert!(
        (const_bars[0].color_primary[0] - amber[0]).abs() < 0.02,
        "under-construction factory must keep amber construction bar"
    );

    // Fabricator (resolved via unit_code_names) must NOT emit a production queue bar; anti_nuke MUST emit its charge bar!
    let mut name_map = HashMap::new();
    name_map.insert(UnitId::new(81, 0), "core:fabricator_t2".to_owned());
    let aux_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 18.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![fabricator, anti_nuke],
        ..Default::default()
    };
    let aux_prep = prepare_frame_with_unit_names(&aux_snap, &name_map, 320, 240);
    let aux_bars = aux_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
        .count();
    assert_eq!(
        aux_bars, 1,
        "only anti_nuke_defense (charge bar; full-HP omits HP bar under D19) should emit a bar; fabricator must emit 0"
    );

    // Pixel-level proof on BOTH GPU and CPU: producing factory displays vivid cyan bar pixels above hull!
    let (cpu_prod, _) = render_snapshot_software(&producing_snap, 256, 256);
    let (cpu_idle, _) = render_snapshot_software(&idle_snap, 256, 256);
    let (gpu_prod, _) = render_snapshot_to_rgba(&producing_snap, 256, 256).expect("prod GPU");
    let (gpu_idle, _) = render_snapshot_to_rgba(&idle_snap, 256, 256).expect("idle GPU");

    for (label, prod_px, idle_px) in [("CPU", &cpu_prod, &cpu_idle), ("GPU", &gpu_prod, &gpu_idle)]
    {
        let mut cyan_bar_px = 0_usize;
        // Status bar band sits strictly above the factory (`y < 60` in screen space around center x=128).
        for y in 20..70_u32 {
            for x in 60..196_u32 {
                let p = sample_rgba(prod_px, 256, x, y);
                let q = sample_rgba(idle_px, 256, x, y);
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
            "{label}: producing factory must render vivid cyan world-space queue bar pixels (got {cyan_bar_px})"
        );
    }
    let parity = mean_rgb_channel_diff(&cpu_prod, &gpu_prod);
    assert!(
        parity < 4.0,
        "factory queue bar GPU/CPU parity diverged: mean_diff={parity:.3}"
    );
}

#[test]
fn w17_budget_errors_and_render_error_paths() {
    // 1. RenderBudgetError::DrawCallBudgetExceeded via validate_prepared_budgets.
    let mut prep_too_many_draws = prepare_frame(&RenderSnapshot::default(), 128, 128);
    prep_too_many_draws.draw_calls = PERF_BUDGETS.max_draw_calls_per_frame + 5;
    assert!(!prep_too_many_draws.within_budgets());
    assert!(matches!(
        validate_prepared_budgets(&prep_too_many_draws),
        Err(RenderError::Budget(
            RenderBudgetError::DrawCallBudgetExceeded { planned, limit }
        )) if planned == PERF_BUDGETS.max_draw_calls_per_frame + 5
            && limit == PERF_BUDGETS.max_draw_calls_per_frame
    ));

    // 2. RenderBudgetError::VramBudgetExceeded via validate_prepared_budgets.
    let oversized_vram_prep = prepare_frame(&RenderSnapshot::default(), 8_192, 4_096);
    assert!(matches!(
        validate_prepared_budgets(&oversized_vram_prep),
        Err(RenderError::Budget(
            RenderBudgetError::VramBudgetExceeded { .. }
        ))
    ));

    // 3. RenderBudgetError::TextureDimensionExceeded (viewport too large).
    assert!(validate_offscreen_dimensions(8_192, 8_192, 8_192).is_ok());
    assert!(matches!(
        validate_offscreen_dimensions(8_193, 64, 8_192),
        Err(RenderError::Budget(
            RenderBudgetError::TextureDimensionExceeded {
                width: 8_193,
                height: 64,
                max_dimension: 8_192,
            }
        ))
    ));
    assert!(matches!(
        validate_offscreen_dimensions(64, 9_000, 8_192),
        Err(RenderError::Budget(
            RenderBudgetError::TextureDimensionExceeded {
                width: 64,
                height: 9_000,
                max_dimension: 8_192,
            }
        ))
    ));

    // 4. RenderError::Io (invalid write path where parent is a regular file) & RenderError::PngEncode.
    let temp_root = crate::TestTempDir::new("rw_render_w17_err");
    let blocker_file = temp_root.path().join("not_a_dir");
    fs::write(&blocker_file, b"x").expect("create blocker file");
    let invalid_png_path = blocker_file.join("impossible.png");

    let io_err = write_rgba_png(&[0_u8; 16], 2, 2, &invalid_png_path);
    assert!(
        matches!(io_err, Err(RenderError::Io(_))),
        "writing PNG beneath a regular file must fail with RenderError::Io, got {io_err:?}"
    );
    let snap_io_err = render_snapshot_to_png(&RenderSnapshot::default(), 64, 64, &invalid_png_path);
    assert!(
        matches!(snap_io_err, Err(RenderError::Io(_))),
        "render_snapshot_to_png to invalid path must fail with RenderError::Io, got {snap_io_err:?}"
    );

    let encode_path = temp_root.path().join("truncated.png");
    let encode_err = write_rgba_png(&[0_u8; 8], 4, 4, &encode_path);
    assert!(
        matches!(encode_err, Err(RenderError::PngEncode(_))),
        "truncated RGBA buffer must fail with RenderError::PngEncode, got {encode_err:?}"
    );

    // 5. Verify clean Display formatting across all RenderError variants.
    let all_errs = [
        RenderError::AdapterUnavailable,
        RenderError::DeviceRequest("mock device".to_owned()),
        RenderError::SurfaceAcquire("mock surface".to_owned()),
        RenderError::SurfaceLost,
        RenderError::SurfaceOutdated,
        RenderError::SurfaceTimeout,
        RenderError::SurfaceOccluded,
        RenderError::BufferMap("mock map".to_owned()),
        RenderError::PngEncode("mock png".to_owned()),
        RenderError::Budget(RenderBudgetError::DrawCallBudgetExceeded {
            planned: 25,
            limit: 20,
        }),
    ];
    for err in &all_errs {
        assert_ne!(err.to_string(), "");
    }
}

#[test]
fn w17_custom_mod_png_atlas_gpu_vs_cpu_parity() {
    // Build real PNG files on disk for a custom mod hull + primary turret + secondary turret.
    let temp_root = crate::TestTempDir::new("rw_render_w17_mod_atlas");

    let dim = 64_u32;
    let mut hull_rgba = vec![0_u8; (dim * dim * 4) as usize];
    let mut turret1_rgba = vec![0_u8; (dim * dim * 4) as usize];
    let mut turret2_rgba = vec![0_u8; (dim * dim * 4) as usize];

    for y in 0..dim {
        for x in 0..dim {
            let idx = ((y * dim + x) * 4) as usize;
            let dx = x as f32 - 31.5;
            let dy = y as f32 - 31.5;
            // Bold diamond hull with vivid green-cyan trim.
            if dx.abs() + dy.abs() < 24.0 {
                hull_rgba[idx] = 175;
                hull_rgba[idx + 1] = 240;
                hull_rgba[idx + 2] = 95;
                hull_rgba[idx + 3] = 255;
            }
            // Forward heavy twin-bar primary turret.
            if (-10.0..=26.0).contains(&dx) && dy.abs() < 7.5 {
                turret1_rgba[idx] = 245;
                turret1_rgba[idx + 1] = 90;
                turret1_rgba[idx + 2] = 255;
                turret1_rgba[idx + 3] = 255;
            }
            // Compact circular secondary AA pod.
            if dx.hypot(dy) < 12.0 {
                turret2_rgba[idx] = 255;
                turret2_rgba[idx + 1] = 215;
                turret2_rgba[idx + 2] = 40;
                turret2_rgba[idx + 3] = 255;
            }
        }
    }

    let hull_path = temp_root.path().join("prism_hull.png");
    let turret1_path = temp_root.path().join("prism_turret1.png");
    let turret2_path = temp_root.path().join("prism_turret2.png");
    write_rgba_png(&hull_rgba, dim, dim, &hull_path).expect("write hull png");
    write_rgba_png(&turret1_rgba, dim, dim, &turret1_path).expect("write turret1 png");
    write_rgba_png(&turret2_rgba, dim, dim, &turret2_path).expect("write turret2 png");

    let (dec_hull, hw, hh) = load_png_file_to_rgba(&hull_path).expect("decode hull png");
    let (dec_t1, t1w, t1h) = load_png_file_to_rgba(&turret1_path).expect("decode turret1 png");
    let (dec_t2, t2w, t2h) = load_png_file_to_rgba(&turret2_path).expect("decode turret2 png");
    assert_eq!((hw, hh), (dim, dim));
    assert_eq!((t1w, t1h), (dim, dim));
    assert_eq!((t2w, t2h), (dim, dim));

    let mut custom_atlas = UnitAtlas::generate_default();
    let entry = custom_atlas.register_custom_unit_rgba(
        "w17_mod:prism_crawler",
        &dec_hull,
        hw,
        hh,
        Some((&dec_t1, t1w, t1h)),
        None,
    );
    let sec_tile = custom_atlas
        .register_custom_secondary_turret_rgba("w17_mod:prism_crawler", &dec_t2, t2w, t2h)
        .expect("register secondary custom turret");
    let primary_tile = entry.turret_tile.expect("primary custom turret tile");
    assert_ne!(entry.chassis_tile, primary_tile);
    assert_ne!(entry.chassis_tile, sec_tile);
    assert_ne!(primary_tile, sec_tile);

    let uid = UnitId::new(700, 0);
    let mut name_map = HashMap::new();
    name_map.insert(uid, "w17_mod:prism_crawler".to_owned());

    let snap = RenderSnapshot {
        biome: BiomeKind::DarkArchipelago,
        camera: Camera2D::new([16.0, 16.0], 36.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![RenderUnit {
            id: uid,
            code_name: String::new(),
            team: TeamId(0),
            pos: [16.0, 16.0],
            heading: 0.2,
            radius: 1.4,
            turrets: vec![
                RenderTurret {
                    offset: [0.3, 0.0],
                    angle: 0.4,
                    ..Default::default()
                },
                RenderTurret {
                    offset: [-0.4, 0.0],
                    angle: -0.6,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };

    let prep_custom = prepare_frame_with_atlas(&snap, Some(&name_map), &custom_atlas, 256, 256);
    let (cpu_custom, cpu_stats) = render_prepared_to_rgba_with_atlas(&prep_custom, &custom_atlas);

    // Exercise free-function `render_snapshot_to_rgba_with_atlas`.
    let (free_gpu_custom, free_stats) =
        render_snapshot_to_rgba_with_atlas(&snap, Some(&name_map), &custom_atlas, 256, 256)
            .expect("render_snapshot_to_rgba_with_atlas");
    assert_eq!(free_stats.draw_calls, cpu_stats.draw_calls);
    let free_diff = mean_rgb_channel_diff(&cpu_custom, &free_gpu_custom);
    assert!(
        free_diff < 4.0,
        "custom mod PNG atlas free-fn GPU/CPU parity diverged: mean_diff={free_diff:.3}"
    );

    // Exercise direct `CyberpunkRenderer::{upload_unit_atlas, sync_unit_atlas, render_to_rgba_with_atlas, render_to_rgba_with_unit_names}`!
    let mut vanilla_map = HashMap::new();
    vanilla_map.insert(uid, "core:tank".to_owned());
    let mut direct_pair: Option<(Vec<u8>, Vec<u8>)> = None;
    crate::run_headless_gpu_test(|renderer| {
        renderer.upload_unit_atlas(&custom_atlas);
        assert!(
            renderer.sync_unit_atlas(&custom_atlas),
            "first sync of custom atlas after upload must track generation"
        );
        assert!(
            !renderer.sync_unit_atlas(&custom_atlas),
            "second sync of same generation must skip upload"
        );
        let (gpu_custom, gpu_stats) = renderer
            .render_to_rgba_with_atlas(&snap, Some(&name_map), &custom_atlas, 256, 256)
            .expect("CyberpunkRenderer::render_to_rgba_with_atlas");
        assert!(gpu_stats.used_gpu);
        let direct_diff = mean_rgb_channel_diff(&cpu_custom, &gpu_custom);
        assert!(
            direct_diff < 4.0,
            "CyberpunkRenderer custom mod PNG atlas GPU/CPU parity diverged: mean_diff={direct_diff:.3}"
        );

        // Compare against default vanilla atlas via `render_to_rgba_with_unit_names` — custom PNG must look visibly distinct!
        let (gpu_vanilla, _) = renderer
            .render_to_rgba_with_unit_names(&snap, &vanilla_map, 256, 256)
            .expect("CyberpunkRenderer::render_to_rgba_with_unit_names");
        direct_pair = Some((gpu_custom, gpu_vanilla));
        Ok(())
    });
    if let Some((gpu_custom, gpu_vanilla)) = direct_pair {
        let (free_vanilla, _) =
            render_snapshot_to_rgba_with_unit_names(&snap, &vanilla_map, 256, 256)
                .expect("render_snapshot_to_rgba_with_unit_names");
        assert!(mean_rgb_channel_diff(&gpu_vanilla, &free_vanilla) < 2.0);
        let custom_vs_vanilla = mean_rgb_channel_diff(&gpu_custom, &gpu_vanilla);
        assert!(
            custom_vs_vanilla > 2.5,
            "custom mod PNG sprite must visibly differ from vanilla tank (diff={custom_vs_vanilla:.3})"
        );
    }
}

#[test]
fn w17_snapshot_math_edge_cases_and_batch_helpers() {
    // 1. Camera2D: screen_to_world / world_to_screen / physical projections / visible_world_bounds / safe_zoom.
    let cam = Camera2D::new([32.5, 48.25], 20.0);
    let vp = [1_280.0_f32, 720.0];
    for &world in &[[0.0_f32, 0.0], [32.5, 48.25], [-12.5, 99.75], [250.0, 12.0]] {
        let scr = cam.world_to_screen(world, vp);
        let back = cam.screen_to_world(scr, vp);
        assert!((back[0] - world[0]).abs() < 1e-4 && (back[1] - world[1]).abs() < 1e-4);

        for &dpi in &[0.5_f32, 1.0, 1.5, 2.0, 4.5, f32::NAN, -2.0, f32::INFINITY] {
            let p_scr = cam.world_to_physical_screen(world, vp, dpi);
            let p_back = cam.physical_screen_to_world(p_scr, vp, dpi);
            assert!(
                (p_back[0] - world[0]).abs() < 1e-3 && (p_back[1] - world[1]).abs() < 1e-3,
                "physical projection round-trip failed for dpi={dpi}"
            );
        }
    }

    let bounds = cam.visible_world_bounds(vp);
    assert!((bounds[0] - (32.5 - 32.0)).abs() < 1e-4);
    assert!((bounds[2] - (32.5 + 32.0)).abs() < 1e-4);
    assert!((bounds[1] - (48.25 - 18.0)).abs() < 1e-4);
    assert!((bounds[3] - (48.25 + 18.0)).abs() < 1e-4);

    // safe_zoom edge cases (negative, zero, NaN, +inf, -inf).
    assert_eq!(Camera2D::new([0.0, 0.0], 0.0).safe_zoom(), 0.25);
    assert_eq!(Camera2D::new([0.0, 0.0], -10.0).safe_zoom(), 0.25);
    assert_eq!(Camera2D::new([0.0, 0.0], f32::NAN).safe_zoom(), 0.25);
    assert_eq!(
        Camera2D::new([0.0, 0.0], f32::NEG_INFINITY).safe_zoom(),
        0.25
    );
    let inf_zoom = Camera2D::new([0.0, 0.0], f32::INFINITY).safe_zoom();
    assert!(inf_zoom.is_finite() && inf_zoom >= 24.0);
    assert_eq!(Camera2D::new([0.0, 0.0], 32.0).safe_zoom(), 32.0);

    // strategic_blend curve monotonicity & extremes.
    assert_eq!(Camera2D::new([0.0, 0.0], 4.0).strategic_blend(), 1.0);
    assert_eq!(Camera2D::new([0.0, 0.0], 16.0).strategic_blend(), 0.0);
    assert!((Camera2D::new([0.0, 0.0], 8.0).strategic_blend() - 0.5).abs() < 1e-4);

    // 2. RenderSnapshot::safe_dpi_scale edge cases.
    for &(raw, expected) in &[
        (1.0_f32, 1.0),
        (2.0, 2.0),
        (0.1, 0.5),
        (12.0, 6.0),
        (0.0, 1.0),
        (-1.5, 1.0),
        (f32::NAN, 1.0),
        (f32::INFINITY, 1.0),
        (f32::NEG_INFINITY, 1.0),
    ] {
        let snap = RenderSnapshot {
            dpi_scale: raw,
            ..Default::default()
        };
        assert_eq!(snap.safe_dpi_scale(), expected, "safe_dpi_scale({raw})");
    }

    // 3. RenderFogGrid::sample_visibility edge cases & bilinear interpolation.
    let empty_fog = RenderFogGrid {
        width: 0,
        height: 4,
        cell_size: 1.0,
        cells: Vec::new(),
    };
    assert_eq!(empty_fog.sample_visibility([2.0, 2.0]), 1.0);
    let nan_cell_fog = RenderFogGrid {
        width: 2,
        height: 2,
        cell_size: f32::NAN,
        cells: vec![0, 1, 2, 2],
    };
    assert_eq!(nan_cell_fog.sample_visibility([1.0, 1.0]), 1.0);

    let grid = RenderFogGrid {
        width: 2,
        height: 2,
        cell_size: 2.0,
        cells: vec![
            FogVisibility::Unexplored as u8,
            FogVisibility::Explored as u8,
            FogVisibility::Explored as u8,
            FogVisibility::Visible as u8,
        ],
    };
    assert_eq!(grid.sample_visibility([f32::NAN, 1.0]), 1.0);
    assert_eq!(grid.sample_visibility([1.0, f32::INFINITY]), 1.0);
    assert!((grid.sample_visibility([1.0, 1.0]) - 0.0).abs() < 1e-4);
    assert!((grid.sample_visibility([3.0, 1.0]) - 0.5).abs() < 1e-4);
    assert!((grid.sample_visibility([3.0, 3.0]) - 1.0).abs() < 1e-4);
    assert!((grid.sample_visibility([2.0, 2.0]) - 0.5).abs() < 1e-4);
    // Out-of-bounds clamping stays finite and matches corner cells.
    assert!((grid.sample_visibility([-100.0, -100.0]) - 0.0).abs() < 1e-4);
    assert!((grid.sample_visibility([100.0, 100.0]) - 1.0).abs() < 1e-4);

    // 4. wrap_angle_pi & lerp_angle_shortest edge cases (including NaN / ±Inf).
    for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let w = wrap_angle_pi(bad);
        assert!(w.is_finite() && w == 0.0, "wrap_angle_pi({bad}) = {w}");
    }
    assert!((wrap_angle_pi(0.0) - 0.0).abs() < 1e-5);
    assert!((wrap_angle_pi(-PI) - PI).abs() < 1e-5);
    assert!((wrap_angle_pi(PI) - PI).abs() < 1e-5);
    assert!((wrap_angle_pi(3.0 * PI) - PI).abs() < 1e-4);
    assert!((wrap_angle_pi(-2.5 * PI) - (-0.5 * PI)).abs() < 1e-4);
    for &angle in &[-100.0_f32, -TAU, -0.5, 0.5, TAU, 100.0] {
        let w = wrap_angle_pi(angle);
        assert!(
            w > -PI && w <= PI,
            "wrap_angle_pi({angle})={w} out of (-PI, PI]"
        );
    }
    let crossed = lerp_angle_shortest(PI - 0.2, -PI + 0.2, 0.5);
    assert!(
        (crossed.abs() - PI).abs() < 1e-3,
        "shortest arc across ±PI must cross PI, got {crossed}"
    );

    // 5. batch.rs helpers: estimate_vram_bytes, BatchRanges::{ground_and_props_range, non_empty_count}.
    let vram_small = estimate_vram_bytes(640, 360, 64 * 64 * 4, 64 * 64, 100);
    let vram_large = estimate_vram_bytes(1_920, 1_080, 256 * 256 * 4, 256 * 256, 20_000);
    let vram_4k = estimate_vram_bytes(3_840, 2_160, 384 * 384 * 4, 384 * 384, 30_000);
    assert!(vram_small < vram_large && vram_large < vram_4k);
    assert!(vram_4k < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024);

    // Empty ranges -> 0 draw calls.
    let empty_ranges = BatchRanges::default();
    assert!(empty_ranges.ground_and_props_contiguous());
    assert_eq!(empty_ranges.ground_and_props_range(), 0..0);
    assert_eq!(empty_ranges.non_empty_count(), 0);

    // Contiguous ground_props + ground + map_props coalesces into 1 draw call!
    let coalesced = BatchRanges {
        ground_props_alpha: 0..4,
        ground_alpha: 4..10,
        map_props_alpha: 10..15,
        underlay_additive: 15..20,
        unit_hulls: 20..30,
        ordnance_additive: 30..35,
        shields_shockwaves: 35..35,
        seen_shells: 35..35,
        overlays_alpha: 35..42,
        strategic_icons: 42..42,
    };
    assert!(coalesced.ground_and_props_contiguous());
    assert_eq!(coalesced.ground_and_props_range(), 0..15);
    assert_eq!(coalesced.non_empty_count(), 5); // 1 coalesced + underlay + unit_hulls + ordnance + overlays

    // Non-contiguous ground/prop ranges count separately (3 draw calls instead of 1).
    let split = BatchRanges {
        ground_props_alpha: 0..4,
        ground_alpha: 5..10,
        map_props_alpha: 12..15,
        ..BatchRanges::default()
    };
    assert!(!split.ground_and_props_contiguous());
    assert_eq!(split.non_empty_count(), 3);

    // Also verify zero duplicate turret tiles across `TurretArchetype::from_index(0..COUNT)`.
    let mut tile_ids = HashSet::new();
    for idx in 0..TurretArchetype::COUNT {
        let arch = TurretArchetype::from_index(idx).expect("valid turret archetype index");
        assert!(tile_ids.insert(arch.tile_index()));
    }
    assert!(TurretArchetype::from_index(TurretArchetype::COUNT).is_none());
}
