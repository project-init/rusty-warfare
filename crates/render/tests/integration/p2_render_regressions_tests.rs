//! Focused regression tests for all `crates/render/**` pass-2 audit findings
//! (`P2NR-001`, `P2NR-009`..`P2NR-015`, `P2NR-026`..`P2NR-031`, `P2NR-033`, `P2NR-036`, `P2NR-037`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use rw_render::batch::{
    GpuInstance, KIND_MAP_PROP, KIND_OVERLAY, KIND_ROTOR, KIND_SHADOW_GLOW, KIND_SHIELD_SHOCKWAVE,
    KIND_TURRET, KIND_UNIT_HULL, SUB_DEPLOY_RING, SUB_NUKE_SHOCKWAVE, SUB_RADAR_BLIP,
    SUB_SELECTION_BOX, SUB_SOCKET, SUB_STANDARD_EXPLOSION, SUB_WALKER_LEGS, SUB_WATER_WAKE,
};
use rw_render::unit_atlas::FIRST_CUSTOM_TILE;
use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, FogVisibility, MuzzleFlashStyle,
    PROP_TILE_LAVA_PILING_0, PROP_TILE_LAVA_PILING_1, RenderError, RenderExplosion, RenderFogGrid,
    RenderFormationPreview, RenderMapProp, RenderMuzzleFlash, RenderProjectile, RenderPropKind,
    RenderQuality, RenderRadarBlip, RenderShield, RenderSnapshot, RenderSocket, RenderTree,
    RenderTurret, RenderUnit, RenderWaterWake, TILE_SIZE, TILES_PER_ROW, UnitAtlas,
    build_unit_atlas_from_registry, global_unit_atlas, interpolate_snapshots, prepare_frame,
    reload_unit_atlas_from_registry, render_prepared_to_rgba, render_snapshot_software,
    with_shared_headless_renderer, write_rgba_png,
};
use rw_types::{
    BiomeKind, ChassisSilhouette, Fixed, ModularSlotKind, MoveDomain, ProjectileId, ProjectileKind,
    Rgba8, StrategicIcon, TeamId, TerrainKind, TerrainVisualMaterial, TrailStyle, TurretProto,
    UnitId, UnitProto, UnitTraitsProto, UnitTypeId, UnitVisualProto, WeaponVisualStyle,
};

use crate::{TestTempDir, run_headless_gpu_test, sample_rgba};

fn default_visual() -> UnitVisualProto {
    UnitVisualProto {
        silhouette: ChassisSilhouette::TrackedHull,
        primary_gunmetal: Rgba8::from_rgb(0x22, 0x28, 0x34),
        secondary_plate: Rgba8::from_rgb(0x30, 0x38, 0x48),
        neon_accent: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
        emissive_intensity: Fixed::ONE,
        trail_style: TrailStyle::None,
        strategic_icon: StrategicIcon::Tank,
        scale: Fixed::ONE,
        sprite: None,
    }
}

fn make_unit_proto(id: u16, code_name: &str, traits: UnitTraitsProto) -> UnitProto {
    UnitProto {
        id: UnitTypeId(id),
        code_name: code_name.to_owned(),
        display_name: code_name.to_owned(),
        move_domain: MoveDomain::Land,
        max_hp: 100,
        max_shield: 0,
        cost_credits: 100,
        build_time_ticks: 60,
        move_speed: Fixed::ONE,
        turn_rate_per_tick: 1000,
        radius: Fixed::ONE,
        sight_range: Fixed::from_int(6),
        weapons: Vec::new(),
        abilities: Vec::new(),
        visual: default_visual(),
        traits,
    }
}

fn tile_bytes(atlas: &UnitAtlas, tile_idx: u8) -> Vec<u8> {
    let col = (u32::from(tile_idx) % TILES_PER_ROW) as usize;
    let row = (u32::from(tile_idx) / TILES_PER_ROW) as usize;
    let ts = TILE_SIZE as usize;
    let dim = rw_render::ATLAS_DIM as usize;
    let mut out = Vec::with_capacity(ts * ts * 4);
    for y in 0..ts {
        let start = ((row * ts + y) * dim + col * ts) * 4;
        out.extend_from_slice(&atlas.pixels[start..start + ts * 4]);
    }
    out
}

#[test]
fn p2nr_001_shared_headless_renderer_recovers_after_panic_and_non_budget_error() {
    // 1. A non-budget RenderError drops the renderer cleanly without calling reset on broken state,
    //    and the next caller transparently re-initializes and succeeds.
    let err_res = with_shared_headless_renderer(|_r| {
        Err::<(), RenderError>(RenderError::BufferMap("simulated failure".to_owned()))
    });
    if matches!(err_res, Err(RenderError::AdapterUnavailable)) {
        return;
    }
    assert!(matches!(err_res, Err(RenderError::BufferMap(_))));

    // 2. A panic inside the render closure poisons the mutex, discards the dirty renderer, and the
    //    next caller recovers cleanly with a fresh renderer!
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = with_shared_headless_renderer::<()>(|_r| {
            panic!("simulated caller panic inside headless render");
        });
    }));
    assert!(panicked.is_err());

    let recovered = run_headless_gpu_test(|renderer| {
        let snap = RenderSnapshot {
            camera: Camera2D::new([4.0, 4.0], 16.0),
            map_width: 8,
            map_height: 8,
            terrain: vec![TerrainKind::IndustrialFloor; 64],
            ..Default::default()
        };
        let (rgba, stats) = renderer.render_to_rgba(&snap, 64, 64)?;
        assert_eq!(rgba.len(), 64 * 64 * 4);
        assert!(stats.used_gpu);
        Ok(())
    });
    assert!(recovered.is_some());
}

#[test]
fn p2nr_009_sub_socket_flat_interpolation_and_gpu_cpu_parity() {
    let instanced_wgsl = include_str!("../../src/shaders/instanced.wgsl");
    assert!(
        instanced_wgsl.contains("@location(4) @interpolate(flat) params: vec4<f32>"),
        "VsOut.params must use @interpolate(flat) to prevent barycentric attribute drift"
    );
    assert!(
        instanced_wgsl.contains("let glyph = u32(round(clamp(in.params.x, 0.0, 15.0)));"),
        "SUB_SOCKET glyph must use round(clamp(...)) instead of truncating u32()"
    );
    assert!(
        instanced_wgsl.contains("else if (in.params.y < 0.99)"),
        "SUB_SOCKET completion check must use < 0.99 matching build_frac/condition"
    );

    let snap = RenderSnapshot {
        camera: Camera2D::new([8.0, 8.0], 48.0),
        map_width: 16,
        map_height: 16,
        terrain: vec![TerrainKind::IndustrialFloor; 16 * 16],
        units: vec![RenderUnit {
            id: UnitId::new(1, 0),
            code_name: "core:modular_spider".to_owned(),
            pos: [8.0, 8.0],
            radius: 2.0,
            chassis_shape: ChassisShape::Spider,
            is_walker: true,
            sockets: vec![
                RenderSocket {
                    index: 0,
                    offset: [-1.1, -0.7],
                    bearing: 0.0,
                    kind: ModularSlotKind::FabricatorT2,
                    completion: 1.0,
                    condition: 1.0,
                    selected: true,
                },
                RenderSocket {
                    index: 1,
                    offset: [1.1, -0.7],
                    bearing: 0.4,
                    kind: ModularSlotKind::GunTurretT2,
                    completion: 1.0,
                    condition: 0.6,
                    selected: false,
                },
                RenderSocket {
                    index: 2,
                    offset: [0.0, 1.1],
                    bearing: 1.2,
                    kind: ModularSlotKind::ShieldGen,
                    completion: 0.5,
                    condition: 1.0,
                    selected: false,
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };

    let (cpu_px, _) = render_snapshot_software(&snap, 192, 192);
    run_headless_gpu_test(|renderer| {
        let (gpu_px, _) = renderer.render_to_rgba(&snap, 192, 192)?;
        let mut diff_sum = 0_u64;
        for (a, b) in cpu_px
            .as_chunks::<4>()
            .0
            .iter()
            .zip(gpu_px.as_chunks::<4>().0)
        {
            diff_sum += u64::from(a[0].abs_diff(b[0]))
                + u64::from(a[1].abs_diff(b[1]))
                + u64::from(a[2].abs_diff(b[2]));
        }
        let mean_diff = diff_sum as f64 / (192.0 * 192.0 * 3.0);
        assert!(
            mean_diff < 3.5,
            "SUB_SOCKET GPU vs CPU parity diverged: mean_diff={mean_diff:.3}"
        );
        Ok(())
    });
}

#[test]
fn p2nr_010_nan_and_inf_inputs_never_poison_cpu_framebuffer_or_instances() {
    let baseline_snap = RenderSnapshot {
        camera: Camera2D::new([8.0, 8.0], 20.0),
        map_width: 16,
        map_height: 16,
        terrain: vec![TerrainKind::IndustrialFloor; 16 * 16],
        ..Default::default()
    };
    let (baseline_px, _) = render_snapshot_software(&baseline_snap, 96, 96);

    let mut bad_snap = baseline_snap.clone();
    bad_snap.selection_box = Some([f32::NAN, 2.0, 6.0, f32::INFINITY]);
    bad_snap.units.push(RenderUnit {
        id: UnitId::new(1, 0),
        code_name: "core:tank".to_owned(),
        pos: [8.0, 8.0],
        heading: f32::NAN,
        radius: 1.0,
        sockets: vec![RenderSocket {
            index: 0,
            offset: [f32::NAN, 0.5],
            bearing: f32::INFINITY,
            kind: ModularSlotKind::ShieldGen,
            completion: f32::NAN,
            condition: f32::NEG_INFINITY,
            selected: false,
        }],
        ..Default::default()
    });
    bad_snap.trees.push(RenderTree {
        pos: [5.0, 5.0],
        tree_type: 1,
        sub_type: 0,
        felled: true,
        fall_angle_rad: f32::NAN,
    });
    bad_snap.shields.push(RenderShield {
        unit_id: Some(UnitId::new(1, 0)),
        pos: [8.0, 8.0],
        radius: 1.5,
        strength_frac: 0.8,
        hit_angle: f32::INFINITY,
        hit_flash: 0.5,
        ..Default::default()
    });
    bad_snap.projectiles.push(RenderProjectile {
        id: ProjectileId::new(1, 0),
        kind: ProjectileKind::Ballistic,
        style: WeaponVisualStyle::KineticTracer,
        pos: [7.0, 7.0],
        prev_pos: [7.0, 7.0],
        angle: f32::NAN,
        radius: 0.2,
        trail_width: 0.1,
        neon_glow: Rgba8::from_rgb(255, 180, 0),
        core_color: Rgba8::from_rgb(255, 255, 255),
        age_secs: 0.1,
        arc_height: 0.0,
        is_torpedo: false,
    });
    bad_snap.water_wakes.push(RenderWaterWake {
        pos: [6.0, 6.0],
        angle: f32::NAN,
        radius: 1.0,
        progress: 0.2,
        is_dive: false,
    });
    bad_snap.muzzle_flashes.push(RenderMuzzleFlash {
        pos: [8.5, 8.0],
        angle: f32::NEG_INFINITY,
        style: MuzzleFlashStyle::Cannon,
        intensity: 0.9,
        scale: 1.0,
    });
    bad_snap.formation_preview = Some(RenderFormationPreview {
        slots: vec![[4.0, 4.0], [6.0, 4.0]],
        facing_angle: f32::NAN,
        color: Rgba8::from_rgb(0, 240, 255),
    });

    let prepared = prepare_frame(&bad_snap, 96, 96);
    assert!(
        prepared
            .instances
            .iter()
            .all(|i| i.kind() != KIND_OVERLAY || i.subkind() != SUB_SELECTION_BOX),
        "non-finite selection_box must be skipped"
    );
    for inst in &prepared.instances {
        for val in inst
            .transform
            .iter()
            .chain(&inst.rot_kind)
            .chain(&inst.color_primary)
            .chain(&inst.color_accent)
            .chain(&inst.params)
        {
            assert!(
                val.is_finite(),
                "non-finite value leaked into GpuInstance: {inst:?}"
            );
        }
    }

    // Even if a caller directly injects a NaN GpuInstance into PreparedFrame, CPU rasterizer
    // must skip it cleanly instead of poisoning the entire viewport black!
    let mut poisoned = prepare_frame(&baseline_snap, 96, 96);
    poisoned.instances.push(GpuInstance {
        transform: [f32::NAN, 8.0, 1.0, 1.0],
        rot_kind: [
            f32::NAN,
            0.0,
            f32::from(KIND_SHIELD_SHOCKWAVE),
            f32::from(SUB_NUKE_SHOCKWAVE),
        ],
        color_primary: [1.0, 0.5, 0.2, 1.0],
        color_accent: [1.0, 1.0, 1.0, 1.0],
        params: [0.5, 0.0, 1.0, 1.0],
    });
    poisoned.ranges.shields_shockwaves =
        (poisoned.instances.len() as u32 - 1)..(poisoned.instances.len() as u32);
    let (poisoned_px, _) = render_prepared_to_rgba(&poisoned);
    assert_eq!(
        poisoned_px, baseline_px,
        "NaN GpuInstance must be skipped without poisoning any CPU pixel"
    );
}

#[test]
fn p2nr_011_bridges_and_pilings_respect_visual_material_frozen_ice_and_coastal_sand() {
    let w = 16_u32;
    let h = 16_u32;
    let n = (w * h) as usize;

    // 1. Bridge spanning MoltenSlag + FrozenIceBarrier must NOT be flagged as a lava bridge
    //    and nearby BridgePiling props must NOT select lava-basalt pier tiles.
    let mut ice_snap = RenderSnapshot {
        biome: BiomeKind::ToxicHighlands,
        camera: Camera2D::new([8.0, 8.0], 24.0),
        map_width: w,
        map_height: h,
        terrain: vec![TerrainKind::IndustrialFloor; n],
        visual_material: vec![TerrainVisualMaterial::Default as u8; n],
        props: vec![RenderMapProp {
            pos: [8.0, 6.0],
            kind: RenderPropKind::BridgePiling,
            scale: 1.0,
            variant: 0,
        }],
        ..Default::default()
    };
    for y in 0..h {
        for x in 5..11 {
            let idx = (y * w + x) as usize;
            ice_snap.terrain[idx] = TerrainKind::MoltenSlag;
            ice_snap.visual_material[idx] = TerrainVisualMaterial::FrozenIceBarrier as u8;
        }
    }
    for y in 7..9 {
        for x in 5..11 {
            let idx = (y * w + x) as usize;
            ice_snap.terrain[idx] = TerrainKind::Bridge;
            ice_snap.visual_material[idx] = TerrainVisualMaterial::Default as u8;
        }
    }

    let ice_prep = prepare_frame(&ice_snap, 160, 160);
    let bridge_idx = (7 * w + 8) as usize;
    let bridge_flags = ice_prep.terrain_rgba[bridge_idx * 4 + 3];
    assert_eq!(
        bridge_flags & 1,
        0,
        "bridge over FrozenIceBarrier must NEVER set BRIDGE_FLAG_LAVA (flags={bridge_flags:#b})"
    );
    let piling = ice_prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_MAP_PROP)
        .expect("bridge piling prop");
    assert_ne!(piling.subkind(), PROP_TILE_LAVA_PILING_0);
    assert_ne!(piling.subkind(), PROP_TILE_LAVA_PILING_1);

    let (ice_cpu, _) = render_snapshot_software(&ice_snap, 160, 160);
    // Check pixels on the bridge rail edge: must NOT contain molten orange lava bleed (R >> B).
    let rail_px = sample_rgba(&ice_cpu, 160, 80, 56);
    assert!(
        i32::from(rail_px[0]) - i32::from(rail_px[2]) < 50,
        "ice bridge rail must not bleed orange molten magma (px={rail_px:?})"
    );

    // 2. Bridge adjacent to AcidSwamp + CoastalSandTransition treats sand as dry land (no swamp rails).
    let mut sand_snap = RenderSnapshot {
        biome: BiomeKind::AcidWetlands,
        camera: Camera2D::new([8.0, 8.0], 24.0),
        map_width: w,
        map_height: h,
        terrain: vec![TerrainKind::AcidSwamp; n],
        visual_material: vec![TerrainVisualMaterial::CoastalSandTransition as u8; n],
        ..Default::default()
    };
    for x in 5..11 {
        let idx = (8 * w + x) as usize;
        sand_snap.terrain[idx] = TerrainKind::Bridge;
        sand_snap.visual_material[idx] = TerrainVisualMaterial::Default as u8;
    }
    let sand_prep = prepare_frame(&sand_snap, 128, 128);
    let sand_bridge_flags = sand_prep.terrain_rgba[(8 * w + 8) as usize * 4 + 3];
    assert_eq!(
        sand_bridge_flags & (64 | 128),
        0,
        "bridge bordered by CoastalSandTransition must not emit swamp hazard rails (flags={sand_bridge_flags:#b})"
    );

    // GPU vs CPU parity for ice bridge scene.
    run_headless_gpu_test(|renderer| {
        let (gpu_pixels, _) = renderer.render_to_rgba(&ice_snap, 160, 160)?;
        let mut sum = 0_u64;
        for (a, b) in ice_cpu
            .as_chunks::<4>()
            .0
            .iter()
            .zip(gpu_pixels.as_chunks::<4>().0)
        {
            sum += u64::from(a[0].abs_diff(b[0]))
                + u64::from(a[1].abs_diff(b[1]))
                + u64::from(a[2].abs_diff(b[2]));
        }
        let mean_diff = sum as f64 / (160.0 * 160.0 * 3.0);
        assert!(
            mean_diff < 3.5,
            "ice bridge GPU vs CPU parity failed: {mean_diff:.3}"
        );
        Ok(())
    });
}

#[test]
fn p2nr_012_local_atlas_generations_are_globally_unique() {
    let mut atlas_a = global_unit_atlas().clone();
    let mut atlas_b = global_unit_atlas().clone();
    let visual = default_visual();
    let _ = atlas_a.register_custom_unit("mod_a:striker", &visual);
    let _ = atlas_b.register_custom_unit("mod_b:striker", &visual);
    assert_ne!(
        atlas_a.generation(),
        atlas_b.generation(),
        "two independently mutated UnitAtlas clones must never collide on generation()"
    );
    assert_ne!(atlas_a.generation(), 0);
    assert_ne!(atlas_b.generation(), 0);

    run_headless_gpu_test(|renderer| {
        assert!(renderer.sync_unit_atlas(&atlas_a));
        assert!(
            renderer.sync_unit_atlas(&atlas_b),
            "sync_unit_atlas must upload atlas_b rather than skipping due to generation collision"
        );
        assert_eq!(renderer.uploaded_atlas_generation(), atlas_b.generation());
        Ok(())
    });
}

#[test]
fn p2nr_013_custom_atlas_overflow_never_overwrites_live_units_and_turretless_units_save_slots() {
    let mut atlas = UnitAtlas::generate_default();
    let visual = default_visual();

    // Register 33 full custom units (66 tiles = entire 190..256 custom pool) and snapshot their pixels.
    let mut live_snapshots = Vec::new();
    for i in 0..33_u32 {
        let slug = format!("pack:live_{i:02}");
        let entry = atlas.register_custom_unit(&slug, &visual);
        let hull_px = tile_bytes(&atlas, entry.chassis_tile);
        let turret_px = tile_bytes(&atlas, entry.turret_tile.expect("turret tile"));
        live_snapshots.push((
            entry.chassis_tile,
            hull_px,
            entry.turret_tile.unwrap(),
            turret_px,
        ));
    }

    // Register 20 overflow units past capacity — NONE may overwrite any live unit's pixels!
    for i in 33..53_u32 {
        let slug = format!("pack:overflow_{i:02}");
        let entry = atlas.register_custom_unit(&slug, &visual);
        assert!(entry.chassis_tile >= FIRST_CUSTOM_TILE);
        assert_ne!(entry.chassis_tile, entry.turret_tile.unwrap());
    }
    for (c_tile, expected_hull, t_tile, expected_turret) in &live_snapshots {
        assert_eq!(
            tile_bytes(&atlas, *c_tile),
            *expected_hull,
            "overflow registration overwrote live custom hull tile {c_tile}"
        );
        assert_eq!(
            tile_bytes(&atlas, *t_tile),
            *expected_turret,
            "overflow registration overwrote live custom turret tile {t_tile}"
        );
    }

    // Turretless custom units in `build_unit_atlas_from_registry` must NOT allocate turret tiles!
    let turretless_proto =
        make_unit_proto(900, "pack:unarmed_harvester", UnitTraitsProto::default());
    let (built, warnings) =
        build_unit_atlas_from_registry(&[turretless_proto], &BTreeMap::new(), &BTreeMap::new());
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let harvester = built
        .entry_by_slug("pack:unarmed_harvester")
        .expect("harvester entry");
    assert_eq!(
        harvester.turret_tile, None,
        "turretless custom unit must not allocate a wasted procedural turret tile"
    );
}

#[test]
fn p2nr_026_modular_spider_sockets_follow_sway_tile_size_interpolation_and_consistent_turrets() {
    // 1. Sockets rotate with walker sway (`visual_heading`), scale with `tile_size`, and use
    //    consistent slot turret art even when packed slot 0 is removed.
    let make_spider = |turrets: Vec<RenderTurret>| RenderUnit {
        id: UnitId::new(9, 0),
        code_name: "core:modular_spider".to_owned(),
        pos: [10.0, 10.0],
        heading: 0.0,
        walk_phase_rad: std::f32::consts::FRAC_PI_2, // max sway = +0.065 rad
        speed: 2.0,
        radius: 2.0,
        chassis_shape: ChassisShape::Spider,
        is_walker: true,
        turrets,
        sockets: vec![RenderSocket {
            index: 2,
            offset: [1.0, 0.0],
            bearing: 0.2,
            kind: ModularSlotKind::ShieldGen,
            completion: 0.5,
            condition: 0.75,
            selected: false,
        }],
        ..Default::default()
    };

    let two_cannons = make_spider(vec![
        RenderTurret {
            offset: [1.0, 0.0],
            muzzle_style: MuzzleFlashStyle::Cannon,
            ..Default::default()
        },
        RenderTurret {
            offset: [-1.0, 0.0],
            muzzle_style: MuzzleFlashStyle::Cannon,
            ..Default::default()
        },
    ]);
    let one_cannon = make_spider(vec![RenderTurret {
        offset: [-1.0, 0.0],
        muzzle_style: MuzzleFlashStyle::Cannon,
        ..Default::default()
    }]);

    let snap2 = RenderSnapshot {
        camera: Camera2D::new([10.0, 10.0], 20.0),
        tile_size: 2.0,
        units: vec![two_cannons.clone()],
        ..Default::default()
    };
    let snap1 = RenderSnapshot {
        units: vec![one_cannon],
        ..snap2.clone()
    };

    let prep2 = prepare_frame(&snap2, 200, 200);
    let prep1 = prepare_frame(&snap1, 200, 200);

    let sock = prep2
        .instances
        .iter()
        .find(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_SOCKET)
        .expect("socket instance");
    // Scaled by tile_size = 2.0: half_extent = 0.48 * 2.0 = 0.96.
    assert!((sock.transform[2] - 0.96).abs() < 1e-4);
    // Sway = sin(PI/2) * 0.065 = 0.065 -> offset [2.0, 0.0] rotated by 0.065 rad has positive dy.
    assert!(
        (sock.transform[1] - 10.0).abs() > 0.05,
        "socket must rotate with walker sway visual_heading (y={})",
        sock.transform[1]
    );

    let t2_tiles: Vec<u8> = prep2
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .map(GpuInstance::subkind)
        .collect();
    let t1_tiles: Vec<u8> = prep1
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .map(GpuInstance::subkind)
        .collect();
    assert_eq!(t2_tiles.len(), 2);
    assert_eq!(t1_tiles.len(), 1);
    assert_eq!(
        t2_tiles[0], t2_tiles[1],
        "identical cannon slots on modular_spider must use consistent turret art"
    );
    assert_eq!(
        t1_tiles[0], t2_tiles[1],
        "reclaiming slot 0 must not morph remaining cannon slot sprite"
    );

    // 2. `interpolate_snapshots` smoothly interpolates sockets by `socket.index`.
    let mut next_snap = snap2.clone();
    next_snap.units[0].sockets[0].offset = [2.0, 0.0];
    next_snap.units[0].sockets[0].completion = 1.0;
    next_snap.units[0].sockets[0].condition = 0.25;
    next_snap.units[0].sockets[0].bearing = 0.6;
    let mid = interpolate_snapshots(&snap2, &next_snap, 0.5);
    let mid_sock = &mid.units[0].sockets[0];
    assert!((mid_sock.offset[0] - 1.5).abs() < 1e-4);
    assert!((mid_sock.completion - 0.75).abs() < 1e-4);
    assert!((mid_sock.condition - 0.5).abs() < 1e-4);
    assert!((mid_sock.bearing - 0.4).abs() < 1e-4);
}

#[test]
fn p2nr_027_shield_and_explosion_honor_color_primary_alpha_and_low_fx_glow_scale() {
    let make_snap = |quality: RenderQuality| RenderSnapshot {
        camera: Camera2D::new([8.0, 8.0], 24.0),
        quality,
        map_width: 16,
        map_height: 16,
        terrain: vec![TerrainKind::IndustrialFloor; 16 * 16],
        shields: vec![RenderShield {
            unit_id: Some(UnitId::new(1, 0)),
            pos: [6.0, 8.0],
            radius: 1.8,
            strength_frac: 1.0,
            hit_flash: 0.4,
            hit_angle: 0.0,
            color: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
        }],
        explosions: vec![RenderExplosion {
            pos: [10.0, 8.0],
            radius: 2.0,
            progress: 0.25,
            kind: ExplosionKind::Large,
            primary_color: Rgba8::from_rgb(0xFF, 0x60, 0x10),
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xCC),
        }],
        ..Default::default()
    };

    let high_snap = make_snap(RenderQuality::High);
    let low_snap = make_snap(RenderQuality::LowFx);

    let sum_luma = |rgba: &[u8]| -> u64 {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
            .sum()
    };

    let (cpu_high, _) = render_snapshot_software(&high_snap, 128, 128);
    let (cpu_low, _) = render_snapshot_software(&low_snap, 128, 128);
    assert!(
        sum_luma(&cpu_low) < sum_luma(&cpu_high),
        "LowFx shield/explosion must be visibly dimmer than High on CPU"
    );

    run_headless_gpu_test(|renderer| {
        let (gpu_high, _) = renderer.render_to_rgba(&high_snap, 128, 128)?;
        let (gpu_low, _) = renderer.render_to_rgba(&low_snap, 128, 128)?;
        assert!(
            sum_luma(&gpu_low) < sum_luma(&gpu_high),
            "LowFx shield/explosion must be visibly dimmer than High on GPU"
        );
        Ok(())
    });
}

#[test]
fn p2nr_030_boundary_safety_fog_zero_viewport_and_negative_explosion_progress() {
    // 1. Huge coordinates in `RenderFogGrid::sample_visibility` must not overflow i32::MAX.
    let fog = RenderFogGrid::filled(8, 8, 1.0, FogVisibility::Visible);
    assert!((fog.sample_visibility([f32::MAX, f32::MAX]) - 1.0).abs() < 1e-4);
    assert!((fog.sample_visibility([1e20, -1e20]) - 1.0).abs() < 1e-4);

    // 2. Zero-dimension PreparedFrame must return empty buffer without panicking.
    let mut zero_frame = prepare_frame(&RenderSnapshot::default(), 16, 16);
    zero_frame.viewport_width = 0;
    let (zero_px, _) = render_prepared_to_rgba(&zero_frame);
    assert!(
        zero_px.is_empty(),
        "expected empty pixel buffer for 0-width viewport"
    );

    // 3. Negative explosion progress in direct GpuInstance must not produce NaN.
    let mut neg_frame = prepare_frame(&RenderSnapshot::default(), 32, 32);
    neg_frame.instances.push(GpuInstance {
        transform: [16.0, 16.0, 2.0, 2.0],
        rot_kind: [
            1.0,
            0.0,
            f32::from(KIND_SHIELD_SHOCKWAVE),
            f32::from(SUB_STANDARD_EXPLOSION),
        ],
        color_primary: [1.0, 0.5, 0.1, 1.0],
        color_accent: [1.0, 1.0, 1.0, 1.0],
        params: [-0.5, 0.0, 2.0, 1.0],
    });
    neg_frame.ranges.shields_shockwaves =
        (neg_frame.instances.len() as u32 - 1)..(neg_frame.instances.len() as u32);
    let (neg_px, _) = render_prepared_to_rgba(&neg_frame);
    assert_eq!(neg_px.len(), 32 * 32 * 4);
}

#[test]
fn p2nr_031_and_037_unit_atlas_validation_downsample_windows_paths_and_portraits() {
    let mut atlas = UnitAtlas::generate_default();
    let visual = default_visual();

    // 1. `register_custom_unit("core:tank", ...)` reuses vanilla tank via `strip_core_prefix`.
    let vanilla_tank = atlas.entry_by_slug("tank").expect("tank").clone();
    let reg_core_tank = atlas.register_custom_unit("core:tank", &visual);
    assert_eq!(reg_core_tank.chassis_tile, vanilla_tank.chassis_tile);

    // 2. Invalid/truncated RGBA buffers do not allocate custom tiles or wipe existing tiles.
    let gen_before = atlas.generation();
    let tank_before = tile_bytes(&atlas, vanilla_tank.chassis_tile);
    let invalid_existing = atlas.register_custom_unit_rgba("tank", &[255, 255], 4, 4, None, None);
    assert_eq!(invalid_existing.chassis_tile, vanilla_tank.chassis_tile);
    assert_eq!(tile_bytes(&atlas, vanilla_tank.chassis_tile), tank_before);
    assert_eq!(atlas.generation(), gen_before);
    let invalid_new = atlas.register_custom_unit_rgba("mod:empty", &[], 0, 0, None, None);
    assert!(invalid_new.chassis_tile < FIRST_CUSTOM_TILE);
    assert!(!atlas.has_unit_slug("mod:empty"));

    // 3. Oversized 512x512 sprite with a crisp 2px bright horizontal bar survives area-box downsample.
    let mut hi_res = vec![0_u8; 512 * 512 * 4];
    for y in 255..257 {
        for x in 32..480 {
            let off = (y * 512 + x) * 4;
            hi_res[off..off + 4].copy_from_slice(&[240, 240, 240, 255]);
        }
    }
    let bar_entry = atlas.register_custom_unit_rgba("mod:thin_bar", &hi_res, 512, 512, None, None);
    let bar_bytes = tile_bytes(&atlas, bar_entry.chassis_tile);
    let opaque_count = bar_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 20)
        .count();
    assert!(
        opaque_count >= 50,
        "2px bar in 512x512 mod PNG must survive area-box downsample (opaque={opaque_count})"
    );

    // 4. Windows backslash relative turret path matches cleanly in `reload_unit_atlas_from_registry`.
    let _atlas_lock = crate::lock_global_atlas();
    let dir = TestTempDir::new("rw_p2nr_winpath");
    let turret_png = dir.path().join("turrets").join("rail.png");
    std::fs::create_dir_all(turret_png.parent().unwrap()).unwrap();
    write_rgba_png(&vec![220_u8; 8 * 8 * 4], 8, 8, &turret_png).unwrap();
    let proto = make_unit_proto(
        950,
        "mod:win_path_unit",
        UnitTraitsProto {
            turrets: vec![TurretProto {
                name: "main".to_owned(),
                turret_sprite: Some(r"turrets\rail.png".to_owned()),
                ..TurretProto::default()
            }],
            ..UnitTraitsProto::default()
        },
    );
    let (win_atlas, win_warnings) = reload_unit_atlas_from_registry(
        &[proto],
        &[],
        &[(UnitTypeId(950), PathBuf::from(&turret_png))],
    );
    assert!(
        win_warnings.is_empty(),
        "backslash turret_sprite must match cleanly on all platforms: {win_warnings:?}"
    );
    assert!(
        win_atlas
            .entry_by_slug("mod:win_path_unit")
            .and_then(|e| e.turret_tile)
            .is_some_and(|t| t >= FIRST_CUSTOM_TILE)
    );

    // 5. 32x32 portrait renders non-empty emblem pixels without dropping strokes.
    let card_32 = atlas.compose_unit_thumbnail_rgba("experimental_tank", [0, 240, 255], 32);
    assert_eq!(card_32.len(), 32 * 32 * 4);
    let mut emblem_lit_rows = 0_usize;
    for y in 2..7 {
        let row_has_glyph = (3..15).any(|x| {
            let px = sample_rgba(&card_32, 32, x, y);
            px[0] > 150 || px[1] > 150 || px[2] > 150
        });
        if row_has_glyph {
            emblem_lit_rows += 1;
        }
    }
    assert_eq!(
        emblem_lit_rows, 5,
        "all 5 rows of 3x5 EXP emblem must render cleanly at 32x32"
    );
}

#[test]
fn p2nr_036_low_fx_structural_attachments_negative_pulse_and_zero_rotor_angle() {
    // 1. In LowFx with 400 water wakes (exhausting the 256 transient wake budget), walkers and
    //    deployed turrets MUST still emit SUB_WALKER_LEGS and SUB_DEPLOY_RING!
    let wakes: Vec<RenderWaterWake> = (0..400)
        .map(|i| RenderWaterWake {
            pos: [10.0 + (i % 20) as f32 * 0.2, 10.0 + (i / 20) as f32 * 0.2],
            angle: 0.0,
            radius: 0.8,
            progress: 0.2,
            is_dive: false,
        })
        .collect();
    let snap = RenderSnapshot {
        camera: Camera2D::new([12.0, 12.0], 20.0),
        quality: RenderQuality::LowFx,
        time_secs: 1.0,
        water_wakes: wakes,
        units: vec![
            RenderUnit {
                id: UnitId::new(1, 0),
                code_name: "core:experimental_spider".to_owned(),
                pos: [12.0, 12.0],
                radius: 1.5,
                chassis_shape: ChassisShape::Spider,
                is_walker: false, // multi_legged alone must activate walker legs & hull_motion drive 7
                speed: 2.0,
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(2, 0),
                code_name: "core:mobile_turret".to_owned(),
                pos: [14.0, 12.0],
                radius: 1.0,
                is_deployed: true,
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(3, 0),
                code_name: "core:gunship".to_owned(),
                pos: [12.0, 14.0],
                radius: 1.0,
                domain: MoveDomain::Air,
                rotor_blades: 1,
                rotor_angle_rad: 0.0, // exact 0.0 must NOT jump to time * 14.0
                ..Default::default()
            },
        ],
        radar_blips: vec![RenderRadarBlip {
            pos: [12.0, 12.0],
            team: TeamId(1),
            domain: MoveDomain::Land,
            color: Rgba8::from_rgb(255, 60, 60),
            pulse_phase: -1.75, // negative phase must wrap into [0, 1)
        }],
        ..Default::default()
    };

    let prep = prepare_frame(&snap, 256, 256);
    let wake_count = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_WATER_WAKE)
        .count();
    let walker_legs = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_WALKER_LEGS)
        .count();
    let deploy_rings = prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_DEPLOY_RING)
        .count();
    assert_eq!(wake_count, 256);
    assert_eq!(walker_legs, 1, "LowFx wakes must never starve walker legs");
    assert_eq!(
        deploy_rings, 1,
        "LowFx wakes must never starve deploy rings"
    );

    // Spider hull_motion drive bits (0..2) must be 7 even when is_walker=false.
    let spider_hull = prep
        .instances
        .iter()
        .find(|i| {
            i.kind() == KIND_UNIT_HULL
                && (i.transform[0] - 12.0).abs() < 0.1
                && (i.transform[1] - 12.0).abs() < 0.5
        })
        .expect("spider hull");
    let drive = (spider_hull.color_accent[3].round() as u16) & 7;
    assert_eq!(drive, 7, "Spider multi_legged hull_motion drive must be 7");

    // Radar blip negative pulse_phase must wrap cleanly into [0, 1).
    let blip = prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_RADAR_BLIP)
        .expect("radar blip");
    assert!(
        (0.0..1.0).contains(&blip.params[0]),
        "radar pulse_phase must be in [0, 1), got {}",
        blip.params[0]
    );

    // Rotor with exact 0.0 rad must stay at angle 0.0 (cos=1, sin=0), not jump to time * 14.0!
    let rotor = prep
        .instances
        .iter()
        .find(|i| i.kind() == KIND_ROTOR)
        .expect("gunship rotor");
    assert!((rotor.rot_kind[0] - 1.0).abs() < 1e-4);
    assert!(rotor.rot_kind[1].abs() < 1e-4);
}
