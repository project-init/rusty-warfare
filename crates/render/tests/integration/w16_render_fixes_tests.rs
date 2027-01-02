//! Wave 16 Stage 16A regression tests for `rw-render`:
//! 1. WGSL spec-UB elimination: 0 `pow(negative, 2.0)` calls (`sq`) & 0 unguarded `atan2(0, 0)` calls (`safe_atan2`).
//! 2. `UnitAtlas` custom mod pool exhaustion warning & secondary turret self-collision guard (`chassis_tile` + `turret_tile`).
//! 3. Bounded `load_png_file_to_rgba` reader eliminating metadata-vs-read TOCTOU / special-file OOM.
//! 4. Multi-select `SUB_RANGE_RING` interior fill attenuation on both GPU & CPU (zero wash-out, crisp perimeters).
//! 5. Zero-copy `Arc<[u8]>` terrain cache hits + exact chunked fingerprinting + raised `max_ground_fx` (`4_096` High / `256` `LowFx`).
//! 6. Offscreen GPU `max_texture_dimension_2d` budget guard (never panics in `create_texture`) & 4K Hi-Res VRAM compliance.
//! 7. `ModularSpider` compact hex-ring multi-turrets, `hp_frac` NaN guard, `sanitize_dpi_scale(4.5)`, and CPU/GPU wreck + railgun parity.

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]

use std::collections::HashSet;
use std::f32::consts::TAU;
use std::sync::Arc;

use rw_render::batch::{
    KIND_OVERLAY, KIND_SHADOW_GLOW, KIND_TURRET, SUB_RANGE_RING, SUB_STATUS_BAR, SUB_WATER_WAKE,
};
use rw_render::snapshot::sanitize_dpi_scale;
use rw_render::unit_atlas::{FIRST_CUSTOM_TILE, FIRST_TURRET_TILE, MAX_ATLAS_TILES, fnv1a_64};
use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, MAX_MOD_PNG_FILE_BYTES, MuzzleFlashStyle, RangeRingKind,
    RenderBudgetError, RenderError, RenderExplosion, RenderMuzzleFlash, RenderProjectile,
    RenderQuality, RenderRangeRing, RenderShield, RenderSnapshot, RenderThreatZone, RenderTurret,
    RenderUnit, RenderWorkBeam, RenderWreck, TurretArchetype, UnitAtlas, VANILLA_CORE_UNIT_SLUGS,
    WorkBeamKind, compute_terrain_fingerprint, load_png_file_to_rgba, prepare_frame,
    render_snapshot_software, render_snapshot_to_rgba, validate_offscreen_dimensions,
    validate_prepared_budgets, write_rgba_png,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, ChassisSilhouette, Fixed, MoveDomain, PERF_BUDGETS, ProjectileId,
    ProjectileKind, Rgba8, StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, UnitId,
    UnitVisualProto, WeaponVisualStyle,
};

use crate::sample_rgba;

#[test]
fn w16_wgsl_shaders_have_zero_ub_pow_or_unguarded_atan2_and_render_cleanly() {
    let instanced_wgsl = include_str!("../../src/shaders/instanced.wgsl");
    let terrain_wgsl = include_str!("../../src/shaders/terrain.wgsl");
    let fog_wgsl = include_str!("../../src/shaders/fog.wgsl");

    // 1. Static source audit: helper definitions present.
    assert!(
        instanced_wgsl.contains("fn sq(x: f32) -> f32"),
        "instanced.wgsl must define `fn sq(x: f32) -> f32`"
    );
    assert!(
        instanced_wgsl.contains("fn safe_atan2(y: f32, x: f32) -> f32"),
        "instanced.wgsl must define `fn safe_atan2`"
    );
    assert!(
        terrain_wgsl.contains("fn safe_atan2(y: f32, x: f32) -> f32"),
        "terrain.wgsl must define `fn safe_atan2`"
    );

    // 2. Zero `pow(..., 2.0)` anywhere in any shader.
    for (name, src) in [
        ("instanced.wgsl", instanced_wgsl),
        ("terrain.wgsl", terrain_wgsl),
        ("fog.wgsl", fog_wgsl),
    ] {
        for (line_no, line) in src.lines().enumerate() {
            assert!(
                !(line.contains("pow(") && line.contains(", 2.0)")),
                "{name}:{} still contains pow(..., 2.0): {line}",
                line_no + 1
            );
            // Every raw `atan2(` call must be inside `safe_atan2` (not called directly).
            let stripped = line.replace("safe_atan2(", "");
            if stripped.contains("atan2(") {
                assert!(
                    line.contains("near_zero"),
                    "{name}:{} contains unguarded atan2(...): {line}",
                    line_no + 1
                );
            }
        }
    }

    // 3. Live GPU + CPU render exercising EVERY fixed shockwave, flash, shield ripple,
    //    resource socket, dashed ring, and center pixel `(0, 0)`!
    let mut terrain = vec![TerrainKind::IndustrialFloor; 32 * 32];
    terrain[16 * 32 + 16] = TerrainKind::ResourceNode;
    let snap = RenderSnapshot {
        tick: Tick(100),
        time_secs: 2.25,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain,
        units: vec![
            RenderUnit {
                id: UnitId::new(1, 0),
                code_name: "gunship".to_owned(),
                pos: [12.0, 12.0],
                radius: 0.9,
                domain: MoveDomain::Air,
                rotor_blades: 4,
                hovered: true,
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(2, 0),
                code_name: "mobile_turret".to_owned(),
                pos: [20.0, 12.0],
                radius: 0.9,
                is_deployed: true,
                ..Default::default()
            },
            RenderUnit {
                id: UnitId::new(3, 0),
                code_name: "nuke_launcher".to_owned(),
                pos: [16.0, 10.0],
                radius: 1.2,
                chassis_shape: ChassisShape::NukeSilo,
                strategic_icon: StrategicIcon::Nuclear,
                special_charge_frac: 1.0,
                is_structure: true,
                ..Default::default()
            },
        ],
        shields: vec![RenderShield {
            unit_id: Some(UnitId::new(2, 0)),
            pos: [20.0, 12.0],
            radius: 2.2,
            strength_frac: 0.85,
            hit_flash: 0.80,
            hit_angle: 0.35,
            color: Rgba8::from_rgb(0x20, 0xE8, 0xFF),
        }],
        explosions: vec![
            RenderExplosion {
                pos: [14.0, 18.0],
                radius: 3.6,
                progress: 0.45,
                kind: ExplosionKind::NukeShockwave,
                primary_color: Rgba8::from_rgb(0xFF, 0x2A, 0x85),
                core_color: Rgba8::from_rgb(0xFF, 0xE0, 0x80),
            },
            RenderExplosion {
                pos: [19.0, 18.0],
                radius: 2.8,
                progress: 0.40,
                kind: ExplosionKind::AntiNukeIntercept,
                primary_color: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
                core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            },
            RenderExplosion {
                pos: [12.0, 20.0],
                radius: 2.0,
                progress: 0.50,
                kind: ExplosionKind::FlakBurst,
                primary_color: Rgba8::from_rgb(0xFF, 0x90, 0x20),
                core_color: Rgba8::from_rgb(0xFF, 0xF0, 0xC0),
            },
            RenderExplosion {
                pos: [21.0, 20.0],
                radius: 2.0,
                progress: 0.50,
                kind: ExplosionKind::LaserDeflect,
                primary_color: Rgba8::from_rgb(0x30, 0xB8, 0xFF),
                core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            },
            RenderExplosion {
                pos: [16.0, 21.0],
                radius: 3.0,
                progress: 0.50,
                kind: ExplosionKind::Experimental,
                primary_color: Rgba8::from_rgb(0xFF, 0x55, 0x10),
                core_color: Rgba8::from_rgb(0xFF, 0xF5, 0xCC),
            },
        ],
        muzzle_flashes: vec![
            RenderMuzzleFlash {
                pos: [11.0, 16.0],
                angle: 0.0,
                style: MuzzleFlashStyle::Railgun,
                intensity: 0.95,
                scale: 1.2,
            },
            RenderMuzzleFlash {
                pos: [14.0, 16.0],
                angle: 0.5,
                style: MuzzleFlashStyle::Artillery,
                intensity: 0.95,
                scale: 1.4,
            },
            RenderMuzzleFlash {
                pos: [18.0, 16.0],
                angle: 1.0,
                style: MuzzleFlashStyle::Laser,
                intensity: 0.95,
                scale: 1.2,
            },
        ],
        work_beams: vec![RenderWorkBeam {
            start: [10.0, 14.0],
            end: [14.0, 14.0],
            kind: WorkBeamKind::Build,
            intensity: 1.0,
        }],
        threat_zones: vec![RenderThreatZone {
            center: [16.0, 16.0],
            radius: 4.5,
            severity: 0.75,
            is_anti_air: true,
            color: Rgba8::from_rgb(0xFF, 0x2B, 0x67),
        }],
        range_rings: vec![RenderRangeRing {
            pos: [16.0, 16.0],
            radius_tiles: 5.0,
            kind: RangeRingKind::AntiNuke,
            dashed: true,
            alpha: 0.85,
        }],
        ..Default::default()
    };

    let (cpu_rgba, _) = render_snapshot_software(&snap, 320, 320);
    let (gpu_rgba, _) = render_snapshot_to_rgba(&snap, 320, 320)
        .expect("GPU shader pipeline must compile & render");

    // Verify bright non-corrupted pixels inside the nuke shockwave interior (center around x=112, y=208).
    let mut cpu_bright = 0_usize;
    let mut gpu_bright = 0_usize;
    for py in 150..270_u32 {
        for px in 70..250_u32 {
            let c = sample_rgba(&cpu_rgba, 320, px, py);
            let g = sample_rgba(&gpu_rgba, 320, px, py);
            if u16::from(c[0]) + u16::from(c[1]) + u16::from(c[2]) > 380 {
                cpu_bright += 1;
            }
            if u16::from(g[0]) + u16::from(g[1]) + u16::from(g[2]) > 380 {
                gpu_bright += 1;
            }
        }
    }
    assert!(
        cpu_bright >= 400 && gpu_bright >= 400,
        "shockwave/flash VFX must produce vivid pixels on both CPU ({cpu_bright}) and GPU ({gpu_bright})"
    );
}

#[test]
fn w16_unit_atlas_custom_pool_wrap_never_self_collides_secondary_turret() {
    let mut atlas = UnitAtlas::generate_default();
    let visual = UnitVisualProto {
        silhouette: ChassisSilhouette::TrackedHull,
        primary_gunmetal: Rgba8::from_rgb(0x1D, 0x24, 0x32),
        secondary_plate: Rgba8::from_rgb(0x2F, 0x39, 0x4D),
        neon_accent: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
        emissive_intensity: Fixed::ONE,
        trail_style: TrailStyle::SlagSpark,
        strategic_icon: StrategicIcon::Tank,
        scale: Fixed::ONE,
        sprite: None,
    };

    // Exhaust the entire dynamic custom slot pool (190..256 = 66 tiles = 33 pairs) and force wraps.
    for i in 0..64_u32 {
        let entry = atlas.register_custom_unit(&format!("custom_pack:mod_unit_{i}"), &visual);
        assert!(entry.chassis_tile >= FIRST_CUSTOM_TILE);
        let turret = entry.turret_tile.expect("procedural custom turret");
        assert!(turret >= FIRST_CUSTOM_TILE);
        assert_ne!(
            entry.chassis_tile, turret,
            "wrapped custom unit must never collide hull and primary turret"
        );
    }

    // Now register 100 custom RGBA units with hull + primary turret + secondary turret AFTER pool
    // exhaustion and verify secondary turret NEVER collides with EITHER hull OR primary turret!
    let hull_rgba = vec![200_u8; 16 * 16 * 4];
    let turret1_rgba = vec![120_u8; 16 * 16 * 4];
    let turret2_rgba = vec![240_u8; 16 * 16 * 4];

    for i in 0..100_u32 {
        let slug = format!("mega_mod:triple_turret_tank_{i}");
        let entry = atlas.register_custom_unit_rgba(
            &slug,
            &hull_rgba,
            16,
            16,
            Some((&turret1_rgba, 16, 16)),
            Some(&visual),
        );
        let hull_tile = entry.chassis_tile;
        let t1_tile = entry.turret_tile.expect("primary turret tile");
        assert!(hull_tile >= FIRST_CUSTOM_TILE);
        assert!(t1_tile >= FIRST_CUSTOM_TILE);
        assert_ne!(hull_tile, t1_tile);

        // Snapshot hull tile bytes before registering secondary turret.
        let hull_col = u32::from(hull_tile) % rw_render::TILES_PER_ROW;
        let hull_row = u32::from(hull_tile) / rw_render::TILES_PER_ROW;
        let sample_off = (((hull_row * rw_render::TILE_SIZE + 64) * rw_render::ATLAS_DIM
            + (hull_col * rw_render::TILE_SIZE + 64))
            * 4) as usize;
        let hull_center_before = atlas.pixels[sample_off..sample_off + 4].to_vec();

        let t2_tile = atlas
            .register_custom_secondary_turret_rgba(&slug, &turret2_rgba, 16, 16)
            .expect("secondary turret tile");
        assert!(t2_tile >= FIRST_CUSTOM_TILE);
        assert_ne!(
            t2_tile, hull_tile,
            "slug '{slug}': wrapped secondary turret tile {t2_tile} collided with own chassis_tile {hull_tile}!"
        );
        assert_ne!(
            t2_tile, t1_tile,
            "slug '{slug}': wrapped secondary turret tile {t2_tile} collided with own primary turret_tile {t1_tile}!"
        );

        // Own hull tile pixels must remain completely untouched.
        let hull_center_after = &atlas.pixels[sample_off..sample_off + 4];
        assert_eq!(
            hull_center_after,
            hull_center_before.as_slice(),
            "slug '{slug}': registering secondary turret corrupted own chassis pixels"
        );

        // Re-registering primary turret must also never collide with hull or secondary turret.
        let t1_again = atlas
            .register_custom_turret_rgba(&slug, &turret1_rgba, 16, 16)
            .expect("primary turret re-register");
        assert_ne!(t1_again, hull_tile);
        assert_ne!(t1_again, t2_tile);
    }
}

#[test]
fn w16_png_loader_bounded_read_rejects_oversized_and_special_files() {
    let tmp_dir = crate::TestTempDir::new("rw_w16_png_test");

    // 1. Valid PNG succeeds.
    let valid_path = tmp_dir.path().join("valid.png");
    let pixels = vec![0x80_u8; 8 * 8 * 4];
    write_rgba_png(&pixels, 8, 8, &valid_path).expect("write valid PNG");
    let (decoded, w, h) = load_png_file_to_rgba(&valid_path).expect("load valid PNG");
    assert_eq!((w, h), (8, 8));
    assert_eq!(decoded.len(), 8 * 8 * 4);

    // 2. Regular file exceeding MAX_MOD_PNG_FILE_BYTES is cleanly rejected.
    let oversized_path = tmp_dir.path().join("oversized.png");
    let oversized_len = usize::try_from(MAX_MOD_PNG_FILE_BYTES).unwrap_or(0) + 16;
    std::fs::write(&oversized_path, vec![0_u8; oversized_len]).expect("write oversized file");
    let err = load_png_file_to_rgba(&oversized_path).expect_err("oversized file must fail");
    assert!(
        err.contains("exceeds maximum"),
        "expected size-limit error, got: {err}"
    );

    // 3. Special infinite stream (`/dev/zero`, where metadata().len() == 0) is strictly bounded by
    //    `Read::take(MAX_MOD_PNG_FILE_BYTES + 1)` and fails immediately without OOM!
    #[cfg(unix)]
    {
        let dev_zero = std::path::Path::new("/dev/zero");
        if dev_zero.exists() {
            let err = load_png_file_to_rgba(dev_zero)
                .expect_err("/dev/zero must be rejected by bounded take reader");
            assert!(
                err.contains("exceeds maximum"),
                "expected bounded read rejection on /dev/zero, got: {err}"
            );
        }
    }
}

#[test]
fn w16_sub_range_ring_multi_select_attenuates_interior_fill_on_gpu_and_cpu() {
    let map_w = 48_u32;
    let map_h = 48_u32;
    let base_snap = RenderSnapshot {
        tick: Tick(20),
        time_secs: 1.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([24.0, 24.0], 14.0),
        map_width: map_w,
        map_height: map_h,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize],
        ..Default::default()
    };

    // Single ring -> full interior fill weight (`1.0`).
    let mut one_ring_snap = base_snap.clone();
    one_ring_snap.range_rings.push(RenderRangeRing {
        pos: [24.0, 24.0],
        radius_tiles: 9.0,
        kind: RangeRingKind::Attack,
        dashed: false,
        alpha: 0.75,
    });
    let prep_one = prepare_frame(&one_ring_snap, 320, 320);
    let one_inst = prep_one
        .instances
        .iter()
        .find(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_RANGE_RING)
        .expect("1 range ring instance");
    assert!((one_inst.color_accent[3] - 1.0).abs() < 1e-4);

    // 4 rings -> `1 / sqrt(4) = 0.5` interior fill weight.
    let mut four_ring_snap = base_snap.clone();
    for i in 0..4 {
        four_ring_snap.range_rings.push(RenderRangeRing {
            pos: [23.5 + (i as f32) * 0.3, 24.0],
            radius_tiles: 9.0,
            kind: RangeRingKind::Attack,
            dashed: false,
            alpha: 0.75,
        });
    }
    let prep_four = prepare_frame(&four_ring_snap, 320, 320);
    let four_inst = prep_four
        .instances
        .iter()
        .find(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_RANGE_RING)
        .expect("4 range ring instances");
    assert!(
        (four_inst.color_accent[3] - 0.5).abs() < 1e-3,
        "expected 4-ring fill weight 0.5, got {}",
        four_inst.color_accent[3]
    );

    // 48 overlapping rings -> interior fill disabled (`0.0`), perimeter stays crisp!
    let mut multi_snap = base_snap.clone();
    for i in 0..48_u32 {
        let row = (i / 8) as f32 - 2.5;
        let col = (i % 8) as f32 - 3.5;
        multi_snap.range_rings.push(RenderRangeRing {
            pos: [24.0 + col * 0.12, 24.0 + row * 0.12],
            radius_tiles: 9.0,
            kind: RangeRingKind::Attack,
            dashed: false,
            alpha: 0.75,
        });
    }
    let prep_multi = prepare_frame(&multi_snap, 320, 320);
    let multi_rings: Vec<_> = prep_multi
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_RANGE_RING)
        .collect();
    assert_eq!(multi_rings.len(), 48);
    for inst in &multi_rings {
        assert_eq!(
            inst.color_accent[3], 0.0,
            "48 overlapping range rings must disable interior fill (`fill_weight == 0.0`)"
        );
        assert!(
            inst.color_primary[3] >= 0.30,
            "perimeter alpha must remain legible (>= 0.30), got {}",
            inst.color_primary[3]
        );
    }

    let (base_cpu, _) = render_snapshot_software(&base_snap, 320, 320);
    let (multi_cpu, _) = render_snapshot_software(&multi_snap, 320, 320);
    let (base_gpu, _) = render_snapshot_to_rgba(&base_snap, 320, 320).expect("GPU base");
    let (multi_gpu, _) = render_snapshot_to_rgba(&multi_snap, 320, 320).expect("GPU multi");

    // Check center 40×40 patch (well inside all 48 ring radii, far from any perimeter!):
    // Average red-channel delta must be ~0 (not washed out to +160!).
    let mut cpu_center_delta = 0_i64;
    let mut gpu_center_delta = 0_i64;
    let mut center_samples = 0_i64;
    for py in 140..180_u32 {
        for px in 140..180_u32 {
            let bc = sample_rgba(&base_cpu, 320, px, py);
            let mc = sample_rgba(&multi_cpu, 320, px, py);
            cpu_center_delta += i64::from(mc[0].abs_diff(bc[0]));

            let bg = sample_rgba(&base_gpu, 320, px, py);
            let mg = sample_rgba(&multi_gpu, 320, px, py);
            gpu_center_delta += i64::from(mg[0].abs_diff(bg[0]));
            center_samples += 1;
        }
    }
    assert!(
        cpu_center_delta / center_samples <= 2,
        "CPU 48-ring interior must not wash out (mean delta = {})",
        cpu_center_delta / center_samples
    );
    assert!(
        gpu_center_delta / center_samples <= 2,
        "GPU 48-ring interior must not wash out (mean delta = {})",
        gpu_center_delta / center_samples
    );

    // Outer perimeter at radius ~9 tiles must still be clearly visible on BOTH CPU and GPU!
    let mut cpu_perim = 0_usize;
    let mut gpu_perim = 0_usize;
    for step in 0..180_u32 {
        let ang = (step as f32 / 180.0) * TAU;
        let wx = 24.0 + ang.cos() * 9.0;
        let wy = 24.0 + ang.sin() * 9.0;
        let scr = multi_snap.camera.world_to_screen([wx, wy], [320.0, 320.0]);
        let px = scr[0].round().clamp(1.0, 318.0) as u32;
        let py = scr[1].round().clamp(1.0, 318.0) as u32;
        let bc = sample_rgba(&base_cpu, 320, px, py);
        let mc = sample_rgba(&multi_cpu, 320, px, py);
        if i32::from(mc[0]) - i32::from(bc[0]) > 40 {
            cpu_perim += 1;
        }
        let bg = sample_rgba(&base_gpu, 320, px, py);
        let mg = sample_rgba(&multi_gpu, 320, px, py);
        if i32::from(mg[0]) - i32::from(bg[0]) > 40 {
            gpu_perim += 1;
        }
    }
    assert!(
        cpu_perim >= 80 && gpu_perim >= 80,
        "48-ring outer perimeter must remain crisp on CPU ({cpu_perim}/180) and GPU ({gpu_perim}/180)"
    );
}

#[test]
fn w16_arc_terrain_cache_zero_copy_hit_exact_invalidation_and_ground_fx_cap() {
    let map_w = 384_u32;
    let map_h = 384_u32;
    let total = (map_w as usize) * (map_h as usize);
    let mut snap = RenderSnapshot {
        tick: Tick(1),
        time_secs: 0.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([192.0, 192.0], 16.0),
        map_width: map_w,
        map_height: map_h,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; total],
        elevation: vec![3_u8; total],
        road_mask: vec![0_u8; total],
        ..Default::default()
    };

    let f1 = prepare_frame(&snap, 640, 360);
    let f2 = prepare_frame(&snap, 640, 360);

    assert!(
        Arc::ptr_eq(&f1.terrain_rgba, &f2.terrain_rgba),
        "terrain cache hit must return zero-copy Arc::clone for terrain_rgba"
    );
    assert!(Arc::ptr_eq(&f1.terrain_codes, &f2.terrain_codes));
    assert!(Arc::ptr_eq(&f1.terrain_elevation, &f2.terrain_elevation));
    assert!(Arc::ptr_eq(&f1.terrain_roads, &f2.terrain_roads));

    // Mutate single tile in-place across terrain, elevation, and road_mask (including non-8-aligned
    // indices!) and prove fingerprint invalidates immediately — zero stale cache!
    let fp0 = compute_terrain_fingerprint(&snap);
    snap.terrain[total - 3] = TerrainKind::MoltenSlag;
    let fp_terrain = compute_terrain_fingerprint(&snap);
    assert_ne!(fp_terrain, fp0);
    let f3 = prepare_frame(&snap, 640, 360);
    assert!(!Arc::ptr_eq(&f1.terrain_rgba, &f3.terrain_rgba));

    snap.elevation[12_345] = 5;
    let fp_elev = compute_terrain_fingerprint(&snap);
    assert_ne!(fp_elev, fp_terrain);
    let f4 = prepare_frame(&snap, 640, 360);
    assert!(!Arc::ptr_eq(&f3.terrain_rgba, &f4.terrain_rgba));

    snap.road_mask[total - 1] = 2;
    let fp_road = compute_terrain_fingerprint(&snap);
    assert_ne!(fp_road, fp_elev);
    let f5 = prepare_frame(&snap, 640, 360);
    assert!(!Arc::ptr_eq(&f4.terrain_rgba, &f5.terrain_rgba));

    // Verify raised High ground-FX cap (4_096) and LowFx cap (256) stay well within budgets!
    let mut naval_snap = RenderSnapshot {
        tick: Tick(50),
        time_secs: 5.0,
        biome: BiomeKind::DarkArchipelago,
        quality: RenderQuality::High,
        camera: Camera2D::new([32.0, 32.0], 10.0),
        map_width: 64,
        map_height: 64,
        tile_size: 1.0,
        terrain: vec![TerrainKind::DeepWater; 64 * 64],
        units: (0..3_000_u32)
            .map(|i| RenderUnit {
                id: UnitId::new(i + 1, 0),
                code_name: "gunboat".to_owned(),
                pos: [12.0 + (i % 40) as f32, 12.0 + (i / 40) as f32 * 0.5],
                radius: 0.6,
                domain: MoveDomain::Naval,
                speed: 2.5,
                in_water: true,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };

    let high_prep = prepare_frame(&naval_snap, 1_920, 1_080);
    let high_wakes = high_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_WATER_WAKE)
        .count();
    assert!(
        high_wakes > 2_048 && high_wakes <= 4_096,
        "High quality should raise ground FX cap above 2048 up to 4096 (got {high_wakes})"
    );
    validate_prepared_budgets(&high_prep).expect("3k-unit High ground FX must fit desktop budgets");

    naval_snap.quality = RenderQuality::LowFx;
    let low_prep = prepare_frame(&naval_snap, 1_920, 1_080);
    let low_wakes = low_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_WATER_WAKE)
        .count();
    assert_eq!(
        low_wakes, 256,
        "LowFx quality should cap ground FX cleanly at 256 (got {low_wakes})"
    );
}

#[test]
fn w16_offscreen_max_texture_dimension_guard_and_4k_budget() {
    // 1. Direct guard helper rejects dimensions above GPU limit.
    let err = validate_offscreen_dimensions(16_384, 100, 8_192)
        .expect_err("width > max_texture_dimension_2d must return Budget error");
    assert!(matches!(
        err,
        RenderError::Budget(RenderBudgetError::TextureDimensionExceeded {
            width: 16_384,
            height: 100,
            max_dimension: 8_192
        })
    ));
    let err_h = validate_offscreen_dimensions(100, 16_384, 8_192)
        .expect_err("height > max_texture_dimension_2d must return Budget error");
    assert!(matches!(
        err_h,
        RenderError::Budget(RenderBudgetError::TextureDimensionExceeded {
            width: 100,
            height: 16_384,
            max_dimension: 8_192
        })
    ));
    assert!(validate_offscreen_dimensions(3_840, 2_160, 8_192).is_ok());

    // 2. Confirm 4K (3840×2160 = 2x 1080p Hi-Res screenshot) on a 384×384 map stays comfortably
    //    inside the 150 MiB desktop VRAM budget.
    let snap_4k = RenderSnapshot {
        map_width: 384,
        map_height: 384,
        terrain: vec![TerrainKind::IndustrialFloor; 384 * 384],
        units: (0..5_000_u32)
            .map(|i| RenderUnit {
                id: UnitId::new(i + 1, 0),
                code_name: "tank".to_owned(),
                pos: [(i % 380) as f32 + 2.0, (i / 380) as f32 + 2.0],
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    let prep_4k = prepare_frame(&snap_4k, 3_840, 2_160);
    validate_prepared_budgets(&prep_4k)
        .expect("4K (3840x2160) offscreen screenshot on 384x384 map must fit 150 MiB budget");
    assert!(
        prep_4k.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "4K VRAM estimate={} exceeded budget",
        prep_4k.vram_estimate_bytes
    );

    // 3. Live GPU check: narrow strip wider than `max_texture_dimension_2d` (fits easily in 150 MiB
    //    VRAM!) must return `Err(RenderError::Budget(TextureDimensionExceeded))` instead of panicking!
    crate::run_headless_gpu_test(|renderer| {
        let max_dim = renderer.device().limits().max_texture_dimension_2d;
        let oversized_w = max_dim.saturating_add(64);
        let strip_snap = RenderSnapshot::default();
        let res = renderer.render_to_rgba(&strip_snap, oversized_w, 64);
        assert!(
            matches!(
                res,
                Err(RenderError::Budget(
                    RenderBudgetError::TextureDimensionExceeded {
                        width,
                        height: 64,
                        max_dimension
                    }
                )) if width == oversized_w && max_dimension == max_dim
            ),
            "expected TextureDimensionExceeded for {oversized_w}x64 (max={max_dim}), got: {res:?}"
        );
        Ok(())
    });
}

#[test]
fn w16_modular_spider_turrets_hp_nan_guard_dpi_scale_and_cpu_parity() {
    // 1. ModularSpider 6-slot turrets scale down cleanly (~unit.radius * 0.42), fan around the hex
    //    chassis when offsets coincide, and pick distinct turret tiles per weapon style.
    let spider_radius = 2.0_f32;
    let styles = [
        MuzzleFlashStyle::Cannon,
        MuzzleFlashStyle::Artillery,
        MuzzleFlashStyle::Tesla,
        MuzzleFlashStyle::Missile,
        MuzzleFlashStyle::Laser,
        MuzzleFlashStyle::Minigun,
    ];
    let spider = RenderUnit {
        id: UnitId::new(42, 0),
        code_name: "modular_spider".to_owned(),
        pos: [16.0, 16.0],
        radius: spider_radius,
        chassis_shape: ChassisShape::Spider,
        turrets: styles
            .iter()
            .map(|&muzzle_style| RenderTurret {
                offset: [-0.25, 0.0],
                angle: 0.25,
                barrel_length: 1.6,
                barrel_width: 0.2,
                barrel_count: 2,
                recoil: 0.0,
                muzzle_flash: 0.0,
                muzzle_style,
                accent_color: Rgba8(0),
            })
            .collect(),
        ..Default::default()
    };
    let spider_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 32.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![spider],
        ..Default::default()
    };
    let spider_prep = prepare_frame(&spider_snap, 320, 320);
    let spider_turrets: Vec<_> = spider_prep
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_TURRET)
        .collect();
    assert_eq!(spider_turrets.len(), 6);
    let mut tile_set = HashSet::new();
    for (idx, inst) in spider_turrets.iter().enumerate() {
        assert!(
            inst.transform[2] <= spider_radius * 0.45 && inst.transform[2] >= spider_radius * 0.38,
            "modular_spider slot turret {idx} extent {} should be ~0.42*radius ({})",
            inst.transform[2],
            spider_radius * 0.42
        );
        tile_set.insert(inst.subkind());
        for other in spider_turrets.iter().skip(idx + 1) {
            let dist = (inst.transform[0] - other.transform[0])
                .hypot(inst.transform[1] - other.transform[1]);
            assert!(
                dist > spider_radius * 0.45,
                "modular_spider slot turrets must sit cleanly separated around hex chassis (dist={dist})"
            );
        }
    }
    assert_eq!(
        tile_set.len(),
        6,
        "distinct modular_spider weapon styles should resolve distinct turret tiles"
    );

    // 2. Non-finite `hp_frac` (and shield/build/special) must NEVER emit NaN into GpuInstance!
    let nan_snap = RenderSnapshot {
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        always_show_hp_bars: true,
        units: vec![RenderUnit {
            id: UnitId::new(77, 0),
            code_name: "tank".to_owned(),
            pos: [16.0, 16.0],
            hp_frac: f32::NAN,
            trailing_hp_frac: Some(f32::NAN),
            shield_frac: f32::NAN,
            build_frac: f32::NAN,
            special_charge_frac: f32::NAN,
            selected: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    for zoom in [24.0_f32, 2.0_f32] {
        let mut s = nan_snap.clone();
        s.camera.zoom = zoom;
        let prep = prepare_frame(&s, 320, 320);
        if zoom > 10.0 {
            let status_bars: Vec<_> = prep
                .instances
                .iter()
                .filter(|i| i.kind() == KIND_OVERLAY && i.subkind() == SUB_STATUS_BAR)
                .collect();
            assert!(!status_bars.is_empty(), "expected HP status bar");
        }
        for inst in &prep.instances {
            for v in inst
                .transform
                .iter()
                .chain(inst.rot_kind.iter())
                .chain(inst.color_primary.iter())
                .chain(inst.color_accent.iter())
                .chain(inst.params.iter())
            {
                assert!(v.is_finite(), "NaN/inf leaked into GpuInstance: {inst:?}");
            }
        }
    }

    // 3. `sanitize_dpi_scale` supports 300% OS HiDPI × 1.5x UI scale = 4.5 (up to 6.0)!
    assert!((sanitize_dpi_scale(4.5) - 4.5).abs() < 1e-6);
    assert!((sanitize_dpi_scale(6.0) - 6.0).abs() < 1e-6);
    assert!((sanitize_dpi_scale(9.0) - 6.0).abs() < 1e-6);
    assert!((sanitize_dpi_scale(0.1) - 0.5).abs() < 1e-6);
    assert!((sanitize_dpi_scale(f32::NAN) - 1.0).abs() < 1e-6);

    let cam = Camera2D::new([20.0, 20.0], 18.0);
    let phys_vp = [1_280.0 * 4.5, 720.0 * 4.5];
    let pt = [25.25_f32, 17.75_f32];
    let scr = cam.world_to_physical_screen(pt, phys_vp, 4.5);
    let back = cam.physical_screen_to_world(scr, phys_vp, 4.5);
    assert!(
        (back[0] - pt[0]).abs() < 1e-3 && (back[1] - pt[1]).abs() < 1e-3,
        "4.5x HiDPI world<->screen picking roundtrip failed: {back:?} vs {pt:?}"
    );

    // 4. CPU software parity: time-pulsing wreck embers (`software.rs:1497` == `instanced.wgsl:318`).
    let mut wreck_snap = RenderSnapshot {
        time_secs: 0.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::LowFx, // omit rising smoke so we isolate wreck hull ember pulse!
        camera: Camera2D::new([12.0, 12.0], 64.0),
        map_width: 24,
        map_height: 24,
        terrain: vec![TerrainKind::IndustrialFloor; 24 * 24],
        wrecks: vec![RenderWreck {
            code_name: None,
            pos: [12.0, 12.0],
            heading: 0.0,
            radius: 1.4,
            chassis_shape: ChassisShape::HeavyTank,
            smoke_intensity: 1.0,
        }],
        ..Default::default()
    };
    let (wreck_t0, _) = render_snapshot_software(&wreck_snap, 200, 200);
    wreck_snap.time_secs = 0.70; // ~pi radians shift at 4.5 rad/s -> clear ember modulation
    let (wreck_t1, _) = render_snapshot_software(&wreck_snap, 200, 200);
    let wreck_diff_px = wreck_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(wreck_t1.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a[0].abs_diff(b[0]) > 10)
        .count();
    assert!(
        wreck_diff_px >= 200,
        "CPU wreck embers must pulse over time (matching instanced.wgsl:318), diff_px={wreck_diff_px}"
    );

    // 5. CPU software parity: RailgunSlug electromagnetic rings scale with `fx_intensity`
    //    (`software.rs:1925` == `instanced.wgsl:691`).
    let mut rail_snap = RenderSnapshot {
        time_secs: 0.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 12.0], 56.0),
        map_width: 24,
        map_height: 24,
        terrain: vec![TerrainKind::IndustrialFloor; 24 * 24],
        projectiles: vec![RenderProjectile {
            id: ProjectileId::new(1, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::RailgunSlug,
            pos: [12.0, 12.0],
            prev_pos: [10.0, 12.0],
            angle: 0.0,
            radius: 0.35,
            neon_glow: Rgba8::from_rgb(0x00, 0xE8, 0xFF),
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            trail_width: 0.45,
            age_secs: 0.1,
            arc_height: 0.0,
            is_torpedo: false,
        }],
        ..Default::default()
    };
    let (rail_high, _) = render_snapshot_software(&rail_snap, 240, 160);
    rail_snap.quality = RenderQuality::LowFx;
    let (rail_low, _) = render_snapshot_software(&rail_snap, 240, 160);
    let high_sum: u64 = rail_high
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| u64::from(px[1]) + u64::from(px[2]))
        .sum();
    let low_sum: u64 = rail_low
        .as_chunks::<4>()
        .0
        .iter()
        .map(|px| u64::from(px[1]) + u64::from(px[2]))
        .sum();
    assert!(
        high_sum > low_sum + 2_000,
        "CPU RailgunSlug shock rings must scale with fx_intensity (High={high_sum} vs LowFx={low_sum})"
    );
}

#[test]
fn w16_supply_depot_t2_bespoke_sprite_atlas_bounds_and_distinct_render() {
    let atlas = UnitAtlas::generate_default();

    // 1. Exact 121-unit core roster & non-overlapping atlas tile regions:
    //    hulls 0..121, turrets 121..190, dynamic custom pool 190..256 (66 tiles).
    assert_eq!(VANILLA_CORE_UNIT_SLUGS.len(), 121);
    assert!(VANILLA_CORE_UNIT_SLUGS.contains(&"supply_depot_t2"));
    let total_builtin_hulls = VANILLA_CORE_UNIT_SLUGS.len();
    assert_eq!(atlas.unique_unit_count(), total_builtin_hulls);
    assert!(
        total_builtin_hulls <= usize::from(FIRST_TURRET_TILE),
        "built-in hulls ({total_builtin_hulls}) must stay below FIRST_TURRET_TILE ({FIRST_TURRET_TILE})"
    );
    assert!(
        usize::from(FIRST_TURRET_TILE) + TurretArchetype::COUNT <= usize::from(FIRST_CUSTOM_TILE),
        "bespoke turrets must stay below FIRST_CUSTOM_TILE ({FIRST_CUSTOM_TILE})"
    );
    assert_eq!(
        MAX_ATLAS_TILES.saturating_sub(usize::from(FIRST_CUSTOM_TILE)),
        66
    );

    // 2. `supply_depot_t2` resolves cleanly to its own bespoke tile distinct from T1 `supply_depot`.
    let t1 = atlas
        .entry_by_slug("supply_depot")
        .expect("supply_depot present");
    let t2 = atlas
        .entry_by_slug("supply_depot_t2")
        .expect("supply_depot_t2 present");
    let t2_prefixed = atlas
        .entry_by_slug("core:supply_depot_t2")
        .expect("core:supply_depot_t2 present");
    let t2_alias = atlas
        .entry_by_slug("supplydepott2")
        .expect("supplydepott2 alias present");

    assert_eq!(t2.chassis_tile, t2_prefixed.chassis_tile);
    assert_eq!(t2.chassis_tile, t2_alias.chassis_tile);
    assert_ne!(
        t2.chassis_tile, t1.chassis_tile,
        "supply_depot_t2 must have its own dedicated atlas tile distinct from T1 supply_depot"
    );
    assert!(t2.chassis_tile < FIRST_TURRET_TILE);
    assert!(t2.turret_tile.is_none());
    assert!(t2.secondary_turret_tile.is_none());
    assert_eq!(t2.signature_color, Rgba8::from_rgb(0xFF, 0xD7, 0x00));
    assert!(t2.emissive_intensity > t1.emissive_intensity);

    // 3. Tile pixels & composed HUD thumbnails are rich, team-tinted, and unmistakably distinct.
    let tile_t1 = atlas.extract_tile_rgba(t1.chassis_tile);
    let tile_t2 = atlas.extract_tile_rgba(t2.chassis_tile);
    assert_ne!(fnv1a_64(&tile_t1), fnv1a_64(&tile_t2));

    let opaque_t2 = tile_t2
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 200)
        .count();
    assert!(
        opaque_t2 >= 4_000,
        "supply_depot_t2 fortified bunker should have dense opaque silhouette (opaque_t2={opaque_t2})"
    );
    let tile_diff_px = tile_t1
        .as_chunks::<4>()
        .0
        .iter()
        .zip(tile_t2.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 20
                || a[1].abs_diff(b[1]) > 20
                || a[2].abs_diff(b[2]) > 20
                || a[3].abs_diff(b[3]) > 20
        })
        .count();
    assert!(
        tile_diff_px >= 2_500,
        "supply_depot_t2 sprite must differ clearly from T1 supply_depot (tile_diff_px={tile_diff_px})"
    );

    let team_cyan = [
        CYBERPUNK_HUD.team_color(0).r(),
        CYBERPUNK_HUD.team_color(0).g(),
        CYBERPUNK_HUD.team_color(0).b(),
    ];
    let team_magenta = [
        CYBERPUNK_HUD.team_color(1).r(),
        CYBERPUNK_HUD.team_color(1).g(),
        CYBERPUNK_HUD.team_color(1).b(),
    ];
    let thumb_t1 = atlas.compose_unit_thumbnail_rgba("supply_depot", team_cyan, 48);
    let thumb_t2_cyan = atlas.compose_unit_thumbnail_rgba("supply_depot_t2", team_cyan, 48);
    let thumb_t2_mag = atlas.compose_unit_thumbnail_rgba("supply_depot_t2", team_magenta, 48);
    assert_ne!(fnv1a_64(&thumb_t1), fnv1a_64(&thumb_t2_cyan));
    let thumb_team_diff = thumb_t2_cyan
        .as_chunks::<4>()
        .0
        .iter()
        .zip(thumb_t2_mag.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
        })
        .count();
    assert!(
        thumb_team_diff >= 150,
        "supply_depot_t2 thumbnail must strongly reflect team neon tint (diff={thumb_team_diff})"
    );

    // 4. Side-by-side battlefield render parity (CPU + GPU) distinguishes T1 vs T2 cleanly.
    let make_snap = |slug: &str| RenderSnapshot {
        tick: Tick(1),
        time_secs: 1.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([8.0, 8.0], 52.0),
        map_width: 16,
        map_height: 16,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 16 * 16],
        units: vec![RenderUnit {
            id: UnitId::new(1, 0),
            code_name: format!("core:{slug}"),
            team: TeamId(0),
            pos: [8.0, 8.0],
            heading: 0.0,
            radius: 1.2,
            tier: if slug.ends_with("_t2") { 2 } else { 1 },
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            strategic_icon: StrategicIcon::Resource,
            primary_color: Rgba8::from_rgb(0x16, 0x1B, 0x26),
            secondary_color: Rgba8::from_rgb(0x27, 0x31, 0x42),
            accent_color: CYBERPUNK_HUD.team_palette[0],
            hp_frac: 1.0,
            build_frac: 1.0,
            ..Default::default()
        }],
        ..Default::default()
    };

    let (cpu_t1, _) = render_snapshot_software(&make_snap("supply_depot"), 192, 192);
    let (cpu_t2, _) = render_snapshot_software(&make_snap("supply_depot_t2"), 192, 192);
    let cpu_diff = cpu_t1
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cpu_t2.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 18 || a[1].abs_diff(b[1]) > 18 || a[2].abs_diff(b[2]) > 18
        })
        .count();
    assert!(
        cpu_diff >= 800,
        "CPU battlefield render of supply_depot_t2 must be clearly distinct from T1 (cpu_diff={cpu_diff})"
    );

    let (gpu_t1, _) = render_snapshot_to_rgba(&make_snap("supply_depot"), 192, 192)
        .expect("GPU render supply_depot");
    let (gpu_t2, _) = render_snapshot_to_rgba(&make_snap("supply_depot_t2"), 192, 192)
        .expect("GPU render supply_depot_t2");
    let gpu_diff = gpu_t1
        .as_chunks::<4>()
        .0
        .iter()
        .zip(gpu_t2.as_chunks::<4>().0.iter())
        .filter(|(a, b)| {
            a[0].abs_diff(b[0]) > 18 || a[1].abs_diff(b[1]) > 18 || a[2].abs_diff(b[2]) > 18
        })
        .count();
    assert!(
        gpu_diff >= 800,
        "GPU battlefield render of supply_depot_t2 must be clearly distinct from T1 (gpu_diff={gpu_diff})"
    );
}
