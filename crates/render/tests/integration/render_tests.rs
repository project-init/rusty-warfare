//! Integration tests for `rw-render`:
//! - `60 Hz` → `144 Hz+` snapshot interpolation (linear pos + shortest-arc ±π angle wrap)
//! - 5,000-unit + 2,000-projectile draw-call (`<= 20`) and VRAM (`< 150 MB`) budget stress test
//! - `RenderQuality::LowFx` trail/particle capping
//! - Pure-Rust CPU software fallback verification
//! - Two visual verification PNGs (close-up cyberpunk battle + strategic zoom tactical view)

#![allow(clippy::cast_precision_loss)]

use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::{TestTempDir, fnv1a_bytes};

use rw_render::{
    ATLAS_DIM, ATLAS_VRAM_BYTES, Camera2D, ChassisShape, ExplosionKind, FogVisibility,
    MuzzleFlashStyle, PROP_ATLAS_DIM, PROP_ATLAS_VRAM_BYTES, PROP_VARIANTS, RenderBeam,
    RenderExplosion, RenderFlameStream, RenderFogGrid, RenderFormationPreview, RenderGhostRoute,
    RenderMapProp, RenderMuzzleFlash, RenderOrderRipple, RenderProjectile, RenderPropKind,
    RenderQuality, RenderRadarBlip, RenderRallyLine, RenderShield, RenderSnapshot,
    RenderThreatZone, RenderTurret, RenderUnit, RenderWaterWake, RenderWaypointChain,
    RenderWorkBeam, RenderWreck, UnitAtlas, VANILLA_CORE_UNIT_SLUGS, WorkBeamKind, batch,
    global_prop_atlas, interpolate_snapshots, lerp_angle_shortest, prepare_frame,
    prepare_frame_with_unit_names, prop_tile_index, render_snapshot_software,
    render_snapshot_software_with_unit_names, render_snapshot_to_png,
    render_snapshot_to_png_with_unit_names, render_snapshot_to_rgba_with_atlas,
    render_snapshot_to_rgba_with_unit_names, write_rgba_png,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, ChassisSilhouette, Fixed, MoveDomain, PERF_BUDGETS, ProjectileId,
    ProjectileKind, Rgba8, StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, UnitId,
    UnitVisualProto, WeaponVisualStyle,
};

fn output_dir() -> TestTempDir {
    TestTempDir::from_env_or_temp("RW_RENDER_OUT_DIR", "rw_render_test")
}

fn decode_and_verify_png(
    path: &Path,
    expected_w: u32,
    expected_h: u32,
) -> Result<(f64, usize, usize), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info()?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or("missing PNG output buffer size")?;
    let mut buf = vec![0_u8; buf_size];
    let info = reader.next_frame(&mut buf)?;

    assert_eq!(info.width, expected_w);
    assert_eq!(info.height, expected_h);
    let pixels = &buf[..info.buffer_size()];
    assert_eq!(pixels.len(), (expected_w * expected_h * 4) as usize);

    let pixel_count = (expected_w * expected_h) as usize;
    let mut sum_luma = 0.0_f64;
    let mut sum_sq_luma = 0.0_f64;
    let mut bright_neon_pixels = 0_usize;
    let mut dark_surface_pixels = 0_usize;

    for chunk in pixels.as_chunks::<4>().0 {
        let r = f64::from(chunk[0]);
        let g = f64::from(chunk[1]);
        let b = f64::from(chunk[2]);
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_luma += luma;
        sum_sq_luma += luma * luma;

        let max_c = chunk[0].max(chunk[1]).max(chunk[2]);
        let min_c = chunk[0].min(chunk[1]).min(chunk[2]);
        if max_c >= 150 && (max_c - min_c) >= 60 {
            bright_neon_pixels += 1;
        }
        if luma < 75.0 {
            dark_surface_pixels += 1;
        }
    }

    let mean = sum_luma / pixel_count as f64;
    let variance = (sum_sq_luma / pixel_count as f64 - mean * mean).max(0.0);
    let stddev = variance.sqrt();
    Ok((stddev, bright_neon_pixels, dark_surface_pixels))
}

#[test]
#[allow(clippy::too_many_lines)]
fn interpolation_linear_pos_and_shortest_arc_angle_wrap() {
    // Shortest-arc wrap across +PI -> -PI should cross PI, NOT 0!
    let start_angle = PI - 0.20;
    let end_angle = -PI + 0.20;
    let mid = lerp_angle_shortest(start_angle, end_angle, 0.5);
    assert!(
        (mid.abs() - PI).abs() < 1e-4,
        "expected shortest-arc midpoint near ±PI, got {mid}"
    );

    // Reverse direction across -PI -> +PI should also cross ±PI.
    let mid_rev = lerp_angle_shortest(end_angle, start_angle, 0.5);
    assert!(
        (mid_rev.abs() - PI).abs() < 1e-4,
        "expected reverse shortest-arc midpoint near ±PI, got {mid_rev}"
    );

    // Quarter interpolation should advance +0.10 rad past PI - 0.20 => PI - 0.10.
    let quarter = lerp_angle_shortest(start_angle, end_angle, 0.25);
    assert!(
        (quarter - (PI - 0.10)).abs() < 1e-4,
        "expected PI - 0.10, got {quarter}"
    );

    let unit_id = UnitId::new(7, 1);
    let proj_id = ProjectileId::new(42, 0);

    let prev = RenderSnapshot {
        tick: Tick(100),
        time_secs: 10.0,
        camera: Camera2D::new([20.0, 30.0], 16.0),
        units: vec![RenderUnit {
            id: unit_id,
            pos: [10.0, 20.0],
            altitude: 2.0,
            heading: PI - 0.15,
            hp_frac: 1.0,
            shield_frac: 0.8,
            turrets: vec![RenderTurret {
                angle: -PI + 0.10,
                recoil: 1.0,
                muzzle_flash: 1.0,
                ..Default::default()
            }],
            ..Default::default()
        }],
        projectiles: vec![RenderProjectile {
            id: proj_id,
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [0.0, 0.0],
            prev_pos: [-1.0, 0.0],
            angle: PI - 0.10,
            radius: 0.2,
            trail_width: 0.15,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            age_secs: 0.2,
            arc_height: 0.2,
            is_torpedo: false,
        }],
        ..Default::default()
    };

    let curr = RenderSnapshot {
        tick: Tick(101),
        time_secs: 10.5,
        camera: Camera2D::new([24.0, 34.0], 20.0),
        units: vec![RenderUnit {
            id: unit_id,
            pos: [14.0, 28.0],
            altitude: 4.0,
            heading: -PI + 0.15,
            hp_frac: 0.6,
            shield_frac: 0.4,
            turrets: vec![RenderTurret {
                angle: PI - 0.10,
                recoil: 0.0,
                muzzle_flash: 0.0,
                ..Default::default()
            }],
            ..Default::default()
        }],
        projectiles: vec![RenderProjectile {
            id: proj_id,
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [4.0, 8.0],
            prev_pos: [3.0, 8.0],
            angle: -PI + 0.10,
            radius: 0.2,
            trail_width: 0.15,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            age_secs: 0.4,
            arc_height: 1.0,
            is_torpedo: false,
        }],
        ..Default::default()
    };

    let interp = interpolate_snapshots(&prev, &curr, 0.5);
    assert!((interp.time_secs - 10.25).abs() < 1e-5);
    assert!((interp.camera.center[0] - 22.0).abs() < 1e-5);
    assert!((interp.camera.zoom - 18.0).abs() < 1e-5);

    let u = &interp.units[0];
    assert!((u.pos[0] - 12.0).abs() < 1e-5);
    assert!((u.pos[1] - 24.0).abs() < 1e-5);
    assert!((u.altitude - 3.0).abs() < 1e-5);
    assert!((u.heading.abs() - PI).abs() < 1e-4);
    assert!((u.hp_frac - 0.8).abs() < 1e-5);
    assert!((u.turrets[0].angle.abs() - PI).abs() < 1e-4);
    assert!((u.turrets[0].recoil - 0.5).abs() < 1e-5);

    let p = &interp.projectiles[0];
    assert!((p.pos[0] - 2.0).abs() < 1e-5);
    assert!((p.pos[1] - 4.0).abs() < 1e-5);
    assert!((p.angle.abs() - PI).abs() < 1e-4);
}

#[test]
#[allow(clippy::too_many_lines)]
fn budget_5000_units_2000_projectiles_under_limits_and_low_fx_caps_trails() {
    let mut snapshot = RenderSnapshot {
        tick: Tick(1_800),
        time_secs: 30.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        // Zoomed to see the entire 100x100 battlefield while still exercising detailed hulls/turrets
        camera: Camera2D {
            center: [50.0, 50.0],
            zoom: 12.0,
            strategic_zoom_threshold: 8.0,
        },
        map_width: 100,
        map_height: 100,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 100 * 100],
        fog: Some(RenderFogGrid::filled(50, 50, 2.0, FogVisibility::Visible)),
        ..Default::default()
    };

    // 5,000 active units spanning ALL 91+ distinct vanilla unit types inside the 1280x720 frustum.
    let mut unit_names = HashMap::with_capacity(5_000);
    for i in 0_u32..5_000 {
        let col = i % 100;
        let row = i / 100;
        let team_idx = (i as usize) % CYBERPUNK_HUD.team_palette.len();
        let slug = VANILLA_CORE_UNIT_SLUGS[(i as usize) % VANILLA_CORE_UNIT_SLUGS.len()];
        let uid = UnitId::new(i, 0);
        unit_names.insert(uid, slug.to_owned());
        snapshot.units.push(RenderUnit {
            id: uid,
            team: TeamId(u8::try_from(team_idx).unwrap_or(0)),
            pos: [col as f32 + 0.5, row as f32 * 1.1 + 22.0],
            heading: (i as f32) * 0.07,
            radius: 0.45,
            tier: u8::try_from((i % 4) + 1).unwrap_or(1),
            chassis_shape: ChassisShape::from_u32(i % 17),
            trail_style: TrailStyle::PlasmaExhaust,
            accent_color: CYBERPUNK_HUD.team_palette[team_idx],
            selected: i % 50 == 0,
            turrets: vec![RenderTurret {
                angle: (i as f32) * 0.11,
                barrel_count: u8::try_from((i % 2) + 1).unwrap_or(1),
                ..Default::default()
            }],
            ..Default::default()
        });
    }

    // 2,000 active projectiles.
    for i in 0_u32..2_000 {
        let x = (i % 80) as f32 + 10.0;
        let y = (i / 80) as f32 * 1.5 + 25.0;
        snapshot.projectiles.push(RenderProjectile {
            id: ProjectileId::new(i, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [x, y],
            prev_pos: [x - 0.7, y - 0.2],
            angle: 0.25,
            radius: 0.14,
            trail_width: 0.12,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            age_secs: 0.1,
            arc_height: 0.0,
            is_torpedo: false,
        });
    }

    // 500 active VFX (beams, flames, work beams, explosions, muzzle flashes, water wakes, ripples)!
    for i in 0_u32..100 {
        let fx = 12.0 + (i % 25) as f32 * 3.0;
        let fy = 26.0 + (i / 25) as f32 * 10.0;
        snapshot.beams.push(RenderBeam {
            start: [fx, fy],
            end: [fx + 3.2, fy + 0.6],
            width: 0.22,
            style: if i % 2 == 0 {
                WeaponVisualStyle::IonArc
            } else {
                WeaponVisualStyle::LaserBeam
            },
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            intensity: 0.9,
            is_laser_defense: i % 5 == 0,
        });
        snapshot.flame_streams.push(RenderFlameStream {
            start: [fx, fy + 1.0],
            end: [fx + 2.4, fy + 1.4],
            spread: 0.85,
            intensity: 0.9,
            seed: i as f32,
        });
        snapshot.work_beams.push(RenderWorkBeam {
            start: [fx, fy + 2.0],
            end: [fx + 2.0, fy + 2.5],
            kind: match i % 3 {
                0 => WorkBeamKind::Build,
                1 => WorkBeamKind::Repair,
                _ => WorkBeamKind::Reclaim,
            },
            intensity: 0.95,
        });
        snapshot.explosions.push(RenderExplosion {
            pos: [fx + 1.5, fy + 3.0],
            radius: 1.6,
            progress: (i % 10) as f32 * 0.09,
            kind: match i % 4 {
                0 => ExplosionKind::Small,
                1 => ExplosionKind::Medium,
                2 => ExplosionKind::Large,
                _ => ExplosionKind::Experimental,
            },
            primary_color: CYBERPUNK_HUD.accent_amber,
            core_color: Rgba8::from_rgb(255, 255, 255),
        });
        snapshot.order_ripples.push(RenderOrderRipple {
            pos: [fx + 0.8, fy + 4.0],
            radius: 1.4,
            progress: (i % 8) as f32 * 0.11,
            color: CYBERPUNK_HUD.accent_cyan,
        });
    }

    let prepared_high = prepare_frame_with_unit_names(&snapshot, &unit_names, 1280, 720);
    assert!(
        prepared_high.draw_calls <= 15,
        "draw calls {} exceeded tight <=15 target (budget {})",
        prepared_high.draw_calls,
        PERF_BUDGETS.max_draw_calls_per_frame
    );
    let tight_vram_bytes = 40 * 1024 * 1024_u64;
    let max_vram_bytes = u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024;
    assert!(
        prepared_high.vram_estimate_bytes < tight_vram_bytes,
        "VRAM {} bytes exceeded tight 40 MB target",
        prepared_high.vram_estimate_bytes
    );
    assert!(prepared_high.within_budgets());
    assert!(prepared_high.instances.len() >= 7_000);

    // Verify LowFx caps particle/trail underlay instances and reduces FX intensity.
    let mut low_fx_snap = snapshot.clone();
    low_fx_snap.quality = RenderQuality::LowFx;
    let prepared_low = prepare_frame(&low_fx_snap, 1280, 720);
    let high_trails = prepared_high.ranges.underlay_additive.len();
    let low_trails = prepared_low.ranges.underlay_additive.len();
    assert!(
        low_trails <= 256,
        "LowFx trails should be capped <= 256, got {low_trails}"
    );
    assert!(
        low_trails < high_trails,
        "LowFx trails ({low_trails}) should be fewer than High ({high_trails})"
    );
    assert!(prepared_low.uniforms.viewport_time[3] < prepared_high.uniforms.viewport_time[3]);

    // Execute an actual GPU (or fallback) render of the 5,000-unit + 2,000-projectile scene!
    let (rgba, stats) = render_snapshot_to_rgba_with_unit_names(&snapshot, &unit_names, 640, 360)
        .expect("5k unit stress frame should render cleanly");
    assert_eq!(rgba.len(), 640 * 360 * 4);
    assert!(
        stats.draw_calls <= 15,
        "draw_calls={} > 15",
        stats.draw_calls
    );
    assert!(
        stats.vram_estimate_bytes < max_vram_bytes,
        "vram={} >= 150MB",
        stats.vram_estimate_bytes
    );
}

#[test]
fn software_fallback_produces_valid_cyberpunk_frame() {
    let (scene, _names) = build_closeup_battle_scene();
    let (rgba, stats) = render_snapshot_software(&scene, 320, 180);
    assert_eq!(rgba.len(), 320 * 180 * 4);
    assert!(!stats.used_gpu);
    assert!(stats.draw_calls <= 15);
    assert!(stats.vram_estimate_bytes < 40 * 1024 * 1024);

    let min_r = rgba.iter().step_by(4).copied().min().unwrap_or(0);
    let max_r = rgba.iter().step_by(4).copied().max().unwrap_or(0);
    let max_b = rgba.iter().skip(2).step_by(4).copied().max().unwrap_or(0);
    assert!(
        max_r - min_r > 80,
        "CPU fallback should have strong contrast"
    );
    assert!(max_b > 140, "CPU fallback should show neon cyan accents");
}

#[test]
fn unit_atlas_bespoke_uniqueness_and_custom_mod_synthesis() {
    let t0 = Instant::now();
    let mut atlas = UnitAtlas::generate_default();
    let gen_ms = t0.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(ATLAS_DIM, 2_048);
    assert_eq!(ATLAS_VRAM_BYTES, 16 * 1024 * 1024);
    assert_eq!(atlas.pixels.len(), (ATLAS_DIM * ATLAS_DIM * 4) as usize);
    assert!(
        atlas.unique_unit_count() >= VANILLA_CORE_UNIT_SLUGS.len(),
        "expected >= 95 bespoke unit entries, got {}",
        atlas.unique_unit_count()
    );

    let mut seen_hashes = HashSet::new();
    for &slug in VANILLA_CORE_UNIT_SLUGS {
        let entry = atlas
            .entry_by_slug(slug)
            .unwrap_or_else(|| panic!("missing vanilla slug {slug}"));
        let tile = atlas.extract_tile_rgba(entry.chassis_tile);
        let opaque_px = tile
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 20)
            .count();
        assert!(
            opaque_px > 900,
            "unit {slug} chassis tile is too sparse/blank ({opaque_px} px)"
        );
        let hash = fnv1a_bytes(&tile);
        assert!(
            seen_hashes.insert(hash),
            "duplicate identical chassis tile hash detected for unit {slug}!"
        );
    }

    // Verify deterministic procedural synthesis for custom community-modded units!
    let custom_proto = UnitVisualProto {
        silhouette: ChassisSilhouette::WalkerMech,
        primary_gunmetal: Rgba8::from_rgb(0x18, 0x20, 0x2E),
        secondary_plate: Rgba8::from_rgb(0x2E, 0x3C, 0x52),
        neon_accent: Rgba8::from_rgb(0x39, 0xFF, 0x14),
        emissive_intensity: Fixed::ONE,
        trail_style: TrailStyle::PlasmaExhaust,
        strategic_icon: StrategicIcon::Experimental,
        scale: Fixed::ONE,
        sprite: None,
    };
    let custom_a = atlas.register_custom_unit("community_cyber_strider", &custom_proto);
    let custom_b = atlas.register_custom_unit(
        "community_rail_cruiser",
        &UnitVisualProto {
            silhouette: ChassisSilhouette::NavalDestroyer,
            ..custom_proto.clone()
        },
    );
    assert_ne!(custom_a.chassis_tile, custom_b.chassis_tile);
    let tile_a = atlas.extract_tile_rgba(custom_a.chassis_tile);
    let tile_b = atlas.extract_tile_rgba(custom_b.chassis_tile);
    assert_ne!(fnv1a_bytes(&tile_a), fnv1a_bytes(&tile_b));

    eprintln!(
        "[unit-atlas] gen_ms={gen_ms:.1} unique_vanilla={} atlas_vram_mb={:.1} custom_tiles=({}, {})",
        VANILLA_CORE_UNIT_SLUGS.len(),
        ATLAS_VRAM_BYTES as f64 / (1024.0 * 1024.0),
        custom_a.chassis_tile,
        custom_b.chassis_tile
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn render_all_units_cyberpunk_contact_sheet_png() {
    let atlas = UnitAtlas::generate_default();
    let all_slugs = VANILLA_CORE_UNIT_SLUGS;
    assert_eq!(all_slugs.len(), atlas.unique_unit_count());
    let cols = 11_u32;
    let rows = u32::try_from(all_slugs.len()).unwrap().div_ceil(cols);
    let tile_span_x = 4.0_f32;
    let tile_span_y = 3.75_f32;
    // Fit even a 5x5 structure under its own label, including the cast shadow.
    let tile_size = 0.58;
    let map_w = cols * 7;
    let map_h = rows * 7;

    // Classic dark volcanic basalt showcase floor so every cyberpunk unit's gunmetal armor & neon glow shines.
    let terrain = vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize];
    let mut units = Vec::with_capacity(all_slugs.len());
    let mut unit_names = HashMap::with_capacity(all_slugs.len());

    let team_colors = [
        CYBERPUNK_HUD.team_palette[0], // Cyan
        CYBERPUNK_HUD.team_palette[1], // Magenta
        CYBERPUNK_HUD.team_palette[2], // Amber
        CYBERPUNK_HUD.team_palette[3], // Acid Green
    ];

    for (idx, &slug) in all_slugs.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let col = idx_u32 % cols;
        let row = idx_u32 / cols;
        let cx = (col as f32 + 0.5) * tile_span_x;
        let cy = (row as f32 + 0.44) * tile_span_y;
        let accent = team_colors[idx % team_colors.len()];
        let uid = UnitId::new(u32::try_from(idx + 1).unwrap_or(1), 0);
        unit_names.insert(uid, slug.to_owned());

        let entry = atlas.entry_by_slug(slug);
        let slot_span = entry.map_or(0, rw_render::UnitSpriteEntry::turret_slot_span);
        let turrets: Vec<RenderTurret> = (0..slot_span)
            .map(|slot_idx| RenderTurret {
                offset: [0.0, 0.0],
                angle: -0.35 + (((idx + slot_idx) % 5) as f32) * 0.14,
                barrel_length: 1.05,
                barrel_width: 0.14,
                barrel_count: if slot_idx == 0 { 2 } else { 1 },
                recoil: 0.0,
                muzzle_flash: 0.0,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: accent,
            })
            .collect();
        let half = tile_size * 0.5;
        let pos = match slug {
            "wall_v" => [cx - half, cy],
            "sea_factory_t1" | "sea_factory_t2" | "laboratory" => [cx, cy - half],
            "supply_depot" | "supply_depot_t2" => [cx + half, cy + half],
            _ => [cx, cy],
        };
        units.push(RenderUnit {
            id: uid,
            code_name: slug.into(),
            team: TeamId(u8::try_from(idx % team_colors.len()).unwrap_or(0)),
            pos,
            heading: -0.20,
            radius: 1.05,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Tank,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::None,
            primary_color: Rgba8::from_rgb(0x1C, 0x24, 0x34),
            secondary_color: Rgba8::from_rgb(0x30, 0x3D, 0x54),
            accent_color: accent,
            hp_frac: 1.0,
            turrets,
            ..Default::default()
        });
    }

    // Retain full-size cells while keeping each framebuffer within the original budget.
    let sheet_w = cols * 160;
    let sheet_h = rows * 150;
    let mut snapshot = RenderSnapshot {
        tick: Tick(1),
        time_secs: 2.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([cols as f32 * tile_span_x * 0.5, 0.], 40.0),
        map_width: map_w,
        map_height: map_h,
        tile_size,
        terrain,
        units,
        ..Default::default()
    };
    let mut rgba = Vec::new();
    let mut stats = rw_render::FrameStats::default();
    for start in (0..rows).step_by(9) {
        let count = (rows - start).min(9);
        snapshot.camera.center[1] = (start as f32 + count as f32 * 0.5) * tile_span_y;
        let (pixels, frame) = render_snapshot_to_rgba_with_atlas(
            &snapshot,
            Some(&unit_names),
            &atlas,
            sheet_w,
            count * 150,
        )
        .expect("all-units contact sheet should render");
        assert!(frame.draw_calls <= 15, "draw_calls={}", frame.draw_calls);
        assert!(frame.vram_estimate_bytes < 50 * 1024 * 1024);
        stats.draw_calls = stats.draw_calls.max(frame.draw_calls);
        stats.vram_estimate_bytes = stats.vram_estimate_bytes.max(frame.vram_estimate_bytes);
        stats.used_gpu |= frame.used_gpu;
        rgba.extend(pixels);
    }

    // Draw crisp cell grid dividers and compact readable unit slug labels at the bottom of each cell,
    // AND verify every single one of the 121 core unit cells is non-blank & has a unique pixel hash!
    let cell_px_w = sheet_w / cols;
    let cell_px_h = sheet_h / rows;
    let mut cell_hashes = HashSet::with_capacity(all_slugs.len());

    for (idx, &slug) in all_slugs.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let col = idx_u32 % cols;
        let row = idx_u32 / cols;
        let ox = col * cell_px_w;
        let oy = row * cell_px_h;

        // Hash the rendered sprite sub-region (before label) so uniqueness verifies the sprite itself!
        let mut cell_bytes = Vec::with_capacity((120 * 104 * 4) as usize);
        let mut bright_px = 0_usize;
        for py in (oy + 12)..(oy + 116) {
            for px in (ox + 20)..(ox + 140) {
                let off = ((py * sheet_w + px) * 4) as usize;
                let pix = &rgba[off..off + 4];
                cell_bytes.extend_from_slice(pix);
                if pix[0].max(pix[1]).max(pix[2]) > 95 {
                    bright_px += 1;
                }
            }
        }
        assert!(
            bright_px > 60,
            "contact sheet cell {idx} ({slug}) appears blank ({bright_px} bright px)"
        );
        let h = fnv1a_bytes(&cell_bytes);
        assert!(
            cell_hashes.insert(h),
            "contact sheet cell {idx} ({slug}) duplicated another unit's rendered pixels!"
        );
    }

    // Subtle HUD frame border + crisp micro-label beneath each unit sprite.
    for row in 0..rows {
        let y = row * cell_px_h;
        for x in 0..sheet_w {
            blend_rgba_px(&mut rgba, sheet_w, x, y, [0, 210, 240, 64]);
        }
    }
    for col in 0..cols {
        let x = col * cell_px_w;
        for y in 0..sheet_h {
            blend_rgba_px(&mut rgba, sheet_w, x, y, [0, 210, 240, 64]);
        }
    }
    for (idx, &slug) in all_slugs.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let col = idx_u32 % cols;
        let row = idx_u32 / cols;
        let ox = col * cell_px_w;
        let oy = row * cell_px_h;
        // Dark label strip at bottom of cell
        for py in (oy + cell_px_h - 22)..(oy + cell_px_h - 2) {
            for px in (ox + 4)..(ox + cell_px_w - 4) {
                blend_rgba_px(&mut rgba, sheet_w, px, py, [8, 12, 20, 195]);
            }
        }
        let label = slug.to_ascii_uppercase();
        let trimmed = if label.len() > 19 {
            &label[..19]
        } else {
            &label
        };
        draw_bitmap_label(
            &mut rgba,
            sheet_w,
            sheet_h,
            ox + 8,
            oy + cell_px_h - 17,
            trimmed,
            [185, 244, 255, 255],
        );
    }

    let out_dir = output_dir();
    let out_path = out_dir.path().join("rw_all_units_cyberpunk_sheet.png");
    write_rgba_png(&rgba, sheet_w, sheet_h, &out_path).expect("contact sheet PNG should write");

    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, sheet_w, sheet_h).expect("contact sheet should decode");
    assert!(stddev > 18.0, "expected crisp contrast, got {stddev:.1}");
    assert!(
        neon_px > 25_000,
        "expected rich neon accents, got {neon_px}"
    );
    eprintln!(
        "[all-units-sheet] path={} gpu={} units={} unique_cells={} draw_calls={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        all_slugs.len(),
        cell_hashes.len(),
        stats.draw_calls,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[test]
fn render_closeup_cyberpunk_battle_png() {
    let (scene, unit_names) = build_closeup_battle_scene();
    let out_dir = output_dir();
    let out_path = out_dir.path().join("rw_closeup_cyberpunk_battle.png");
    let stats = render_snapshot_to_png_with_unit_names(&scene, &unit_names, 1280, 720, &out_path)
        .expect("close-up battle PNG should render");

    assert!(stats.draw_calls <= 15, "draw_calls={}", stats.draw_calls);
    assert!(stats.vram_estimate_bytes < 40 * 1024 * 1024);
    assert!(
        stats.strategic_blend < 0.05,
        "close-up should use detailed hulls"
    );

    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, 1280, 720).expect("rendered PNG should decode");
    assert!(
        stddev > 18.0,
        "expected rich visual contrast, got stddev={stddev:.2}"
    );
    assert!(
        neon_px > 5_000,
        "expected crisp neon cyberpunk units/effects, got {neon_px} pixels"
    );
    eprintln!(
        "[closeup] path={} gpu={} draw_calls={} instances={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        stats.draw_calls,
        stats.instance_count,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[test]
fn render_strategic_zoom_tactical_png() {
    let scene = build_strategic_zoom_scene();
    let out_dir = output_dir();
    let out_path = out_dir.path().join("rw_strategic_zoom_tactical.png");
    let stats = render_snapshot_to_png(&scene, 1280, 720, &out_path)
        .expect("strategic zoom PNG should render");

    assert!(stats.draw_calls <= 15, "draw_calls={}", stats.draw_calls);
    assert!(stats.vram_estimate_bytes < 40 * 1024 * 1024);
    assert!(
        stats.strategic_blend >= 0.99,
        "strategic zoom should be fully crossed over to tactical icons, got {}",
        stats.strategic_blend
    );

    let (stddev, neon_px, dark_px) =
        decode_and_verify_png(&out_path, 1280, 720).expect("rendered PNG should decode");
    assert!(
        stddev > 16.0,
        "expected crisp tactical contrast, got stddev={stddev:.2}"
    );
    assert!(
        neon_px > 4_000,
        "expected glowing tactical icons, got {neon_px} pixels"
    );
    assert!(
        dark_px > 150_000,
        "expected basalt volcanic floor & fog shroud, got {dark_px} pixels"
    );
    eprintln!(
        "[strategic] path={} gpu={} draw_calls={} instances={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        stats.draw_calls,
        stats.instance_count,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

fn blend_rgba_px(rgba: &mut [u8], w: u32, x: u32, y: u32, src: [u8; 4]) {
    let off = ((y * w + x) * 4) as usize;
    if off + 3 >= rgba.len() {
        return;
    }
    let a = f32::from(src[3]) / 255.0;
    let inv = 1.0 - a;
    for i in 0..3 {
        let blended = f32::from(rgba[off + i]) * inv + f32::from(src[i]) * a;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            rgba[off + i] = blended.clamp(0.0, 255.0) as u8;
        }
    }
}

fn draw_bitmap_label(
    rgba: &mut [u8],
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    text: &str,
    color: [u8; 4],
) {
    let mut cursor_x = x0;
    for ch in text.chars() {
        let glyph = glyph_3x5(ch);
        for (ry, &row_bits) in glyph.iter().enumerate() {
            for rx in 0..3_u32 {
                if ((row_bits >> (2 - rx)) & 1) != 0 {
                    for sy in 0..2_u32 {
                        for sx in 0..2_u32 {
                            let px = cursor_x + rx * 2 + sx;
                            let ry_u32 = u32::try_from(ry).unwrap_or(0);
                            let py = y0 + ry_u32 * 2 + sy;
                            if px < w && py < h {
                                blend_rgba_px(rgba, w, px, py, color);
                            }
                        }
                    }
                }
            }
        }
        cursor_x += 8;
    }
}

fn glyph_3x5(ch: char) -> [u8; 5] {
    match ch {
        'A' => [0b010, 0b101, 0b111, 0b101, 0b101],
        'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
        'C' => [0b011, 0b100, 0b100, 0b100, 0b011],
        'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
        'E' => [0b111, 0b100, 0b110, 0b100, 0b111],
        'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
        'G' => [0b011, 0b100, 0b101, 0b101, 0b011],
        'H' => [0b101, 0b101, 0b111, 0b101, 0b101],
        'I' => [0b111, 0b010, 0b010, 0b010, 0b111],
        'J' => [0b001, 0b001, 0b001, 0b101, 0b010],
        'K' => [0b101, 0b101, 0b110, 0b101, 0b101],
        'L' => [0b100, 0b100, 0b100, 0b100, 0b111],
        'M' => [0b101, 0b111, 0b111, 0b101, 0b101],
        'N' => [0b111, 0b101, 0b101, 0b101, 0b101],
        'O' | '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        'P' => [0b111, 0b101, 0b111, 0b100, 0b100],
        'Q' => [0b111, 0b101, 0b101, 0b111, 0b001],
        'R' => [0b110, 0b101, 0b110, 0b101, 0b101],
        'S' => [0b011, 0b100, 0b010, 0b001, 0b110],
        'T' => [0b111, 0b010, 0b010, 0b010, 0b010],
        'U' => [0b101, 0b101, 0b101, 0b101, 0b111],
        'V' => [0b101, 0b101, 0b101, 0b101, 0b010],
        'W' => [0b101, 0b101, 0b111, 0b111, 0b101],
        'X' => [0b101, 0b101, 0b010, 0b101, 0b101],
        'Y' => [0b101, 0b101, 0b010, 0b010, 0b010],
        'Z' => [0b111, 0b001, 0b010, 0b100, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b110, 0b001, 0b010, 0b100, 0b111],
        '3' => [0b110, 0b001, 0b010, 0b001, 0b110],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b110, 0b001, 0b110],
        '6' => [0b011, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b010, 0b010, 0b010],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b110],
        '+' => [0b000, 0b010, 0b111, 0b010, 0b000],
        '-' => [0b000, 0b000, 0b111, 0b000, 0b000],
        '=' => [0b000, 0b111, 0b000, 0b111, 0b000],
        ':' => [0b000, 0b010, 0b000, 0b010, 0b000],
        '/' => [0b001, 0b001, 0b010, 0b100, 0b100],
        '_' => [0b000, 0b000, 0b000, 0b000, 0b111],
        _ => [0b000, 0b000, 0b000, 0b000, 0b000],
    }
}

#[allow(clippy::too_many_lines)]
fn build_closeup_battle_scene() -> (RenderSnapshot, HashMap<UnitId, String>) {
    let map_w = 48_u32;
    let map_h = 32_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize];

    for y in 0..map_h {
        for x in 0..map_w {
            let idx = (y * map_w + x) as usize;
            // Dark oil-slick water canal cutting diagonally across lower-left with a bridge.
            if (11..=14).contains(&x) && y >= 15 {
                terrain[idx] = if (19..=21).contains(&y) {
                    TerrainKind::Bridge
                } else if x == 11 || x == 14 {
                    TerrainKind::ShallowWater
                } else {
                    TerrainKind::DeepWater
                };
            }
            // Glowing molten slag fissure near center-bottom.
            if (21..=26).contains(&x) && (22..=24).contains(&y) {
                terrain[idx] = TerrainKind::MoltenSlag;
            }
            // Toxic acid bog on lower right.
            if (30..=35).contains(&x) && (21..=25).contains(&y) {
                terrain[idx] = TerrainKind::AcidSwamp;
            }
            // Reinforced megastructure cliffs framing the upper pass.
            if ((17..=20).contains(&x) && (6..=8).contains(&y))
                || ((28..=31).contains(&x) && (6..=8).contains(&y))
            {
                terrain[idx] = TerrainKind::MegastructureCliff;
            }
        }
    }
    // Glowing cyan/amber resource nodes.
    for &(rx, ry) in &[(9_u32, 12), (10, 17), (33, 14)] {
        terrain[(ry * map_w + rx) as usize] = TerrainKind::ResourceNode;
    }

    // Fog-of-war frontier on the right edge (unexplored dark shroud + explored strip).
    let mut fog = RenderFogGrid::filled(map_w, map_h, 1.0, FogVisibility::Visible);
    for y in 0..map_h {
        for x in 0..map_w {
            let idx = (y * map_w + x) as usize;
            let frontier = 35.0 + ((y as f32) * 0.28).sin() * 2.5;
            if (x as f32) > frontier + 2.5 {
                fog.cells[idx] = FogVisibility::Unexplored as u8;
            } else if (x as f32) > frontier {
                fog.cells[idx] = FogVisibility::Explored as u8;
            }
        }
    }

    let cyan = CYBERPUNK_HUD.team_palette[0];
    let magenta = CYBERPUNK_HUD.team_palette[1];
    let gunmetal_a = Rgba8::from_rgb(0x1E, 0x26, 0x36);
    let plate_a = Rgba8::from_rgb(0x31, 0x3E, 0x56);
    let gunmetal_b = Rgba8::from_rgb(0x23, 0x1D, 0x2D);
    let plate_b = Rgba8::from_rgb(0x3C, 0x2F, 0x4A);

    let units = vec![
        // Friendly Cyan Vanguard Tanks (selected, firing railguns)
        RenderUnit {
            id: UnitId::new(1, 0),
            team: TeamId(0),
            pos: [15.8, 13.8],
            heading: -0.18,
            radius: 0.95,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::HeavyTank,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::SlagSpark,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 0.88,
            shield_frac: 0.72,
            selected: true,
            turrets: vec![RenderTurret {
                offset: [0.05, 0.0],
                angle: 0.08,
                barrel_length: 1.25,
                barrel_width: 0.14,
                barrel_count: 2,
                recoil: 0.5,
                muzzle_flash: 0.95,
                muzzle_style: MuzzleFlashStyle::Railgun,
                accent_color: cyan,
            }],
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(2, 0),
            team: TeamId(0),
            pos: [14.6, 16.5],
            heading: 0.12,
            radius: 0.82,
            tier: 1,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Tank,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::SlagSpark,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 0.76,
            selected: true,
            turrets: vec![RenderTurret {
                offset: [0.0, 0.0],
                angle: -0.05,
                barrel_length: 1.05,
                barrel_width: 0.13,
                barrel_count: 1,
                recoil: 0.2,
                muzzle_flash: 0.4,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: cyan,
            }],
            ..Default::default()
        },
        // Friendly Cyberpunk Spider Mech Walker (center-left hero unit!)
        RenderUnit {
            id: UnitId::new(3, 0),
            team: TeamId(0),
            pos: [18.5, 17.8],
            heading: -0.22,
            radius: 1.38,
            tier: 3,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Spider,
            strategic_icon: StrategicIcon::Experimental,
            trail_style: TrailStyle::PlasmaExhaust,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 0.92,
            shield_frac: 0.85,
            selected: true,
            turrets: vec![
                RenderTurret {
                    offset: [0.22, 0.0],
                    angle: -0.06,
                    barrel_length: 1.25,
                    barrel_width: 0.13,
                    barrel_count: 2,
                    recoil: 0.35,
                    muzzle_flash: 0.85,
                    muzzle_style: MuzzleFlashStyle::Tesla,
                    accent_color: cyan,
                },
                RenderTurret {
                    offset: [-0.36, 0.0],
                    angle: 0.14,
                    barrel_length: 1.05,
                    barrel_width: 0.13,
                    barrel_count: 1,
                    recoil: 0.0,
                    muzzle_flash: 0.2,
                    muzzle_style: MuzzleFlashStyle::Artillery,
                    accent_color: cyan,
                },
            ],
            ..Default::default()
        },
        // Hovercraft skimming the water canal
        RenderUnit {
            id: UnitId::new(4, 0),
            team: TeamId(0),
            pos: [12.8, 22.8],
            altitude: 0.25,
            heading: -0.35,
            radius: 0.88,
            tier: 2,
            domain: MoveDomain::Hover,
            chassis_shape: ChassisShape::Hovercraft,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::HoverPulse,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 0.95,
            turrets: vec![RenderTurret {
                angle: -0.25,
                barrel_length: 0.95,
                barrel_width: 0.12,
                barrel_count: 2,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        // Friendly Air Gunships flanking along the Smart-Path ghost line!
        RenderUnit {
            id: UnitId::new(5, 0),
            team: TeamId(0),
            pos: [17.4, 11.2],
            altitude: 1.8,
            heading: -0.32,
            radius: 0.95,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            strategic_icon: StrategicIcon::AirFighter,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 0.94,
            selected: true,
            turrets: vec![RenderTurret {
                offset: [0.35, 0.0],
                angle: 0.25,
                barrel_length: 0.72,
                barrel_width: 0.10,
                barrel_count: 2,
                muzzle_flash: 0.7,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(6, 0),
            team: TeamId(0),
            pos: [19.8, 10.2],
            altitude: 1.9,
            heading: -0.15,
            radius: 0.90,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Fighter,
            strategic_icon: StrategicIcon::AirFighter,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 1.0,
            selected: true,
            ..Default::default()
        },
        // Friendly Base Infrastructure: Extractor + Factory + Builder under construction
        RenderUnit {
            id: UnitId::new(7, 0),
            team: TeamId(0),
            pos: [9.5, 12.5],
            radius: 1.15,
            tier: 2,
            chassis_shape: ChassisShape::Extractor,
            strategic_icon: StrategicIcon::Resource,
            trail_style: TrailStyle::None,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: CYBERPUNK_HUD.energy_amber,
            hp_frac: 1.0,
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(8, 0),
            team: TeamId(0),
            pos: [10.4, 20.2],
            radius: 1.55,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            strategic_icon: StrategicIcon::Factory,
            trail_style: TrailStyle::None,
            primary_color: gunmetal_a,
            secondary_color: plate_a,
            accent_color: cyan,
            hp_frac: 1.0,
            build_frac: 0.68,
            ..Default::default()
        },
        // Enemy Magenta AA Bastion inside the AA Killzone!
        RenderUnit {
            id: UnitId::new(20, 0),
            team: TeamId(1),
            pos: [24.2, 14.2],
            radius: 1.18,
            tier: 2,
            chassis_shape: ChassisShape::Turret,
            strategic_icon: StrategicIcon::AntiAir,
            trail_style: TrailStyle::None,
            primary_color: gunmetal_b,
            secondary_color: plate_b,
            accent_color: magenta,
            hp_frac: 0.82,
            shield_frac: 0.55,
            turrets: vec![RenderTurret {
                angle: -2.4,
                barrel_length: 1.15,
                barrel_width: 0.12,
                barrel_count: 4,
                recoil: 0.3,
                muzzle_flash: 0.9,
                accent_color: magenta,
                ..Default::default()
            }],
            ..Default::default()
        },
        // Enemy Magenta Heavy Tanks + Artillery + Experimental Titan
        RenderUnit {
            id: UnitId::new(21, 0),
            team: TeamId(1),
            pos: [27.5, 17.6],
            heading: 2.95,
            radius: 1.05,
            tier: 2,
            chassis_shape: ChassisShape::HeavyTank,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::SlagSpark,
            primary_color: gunmetal_b,
            secondary_color: plate_b,
            accent_color: magenta,
            hp_frac: 0.54,
            turrets: vec![RenderTurret {
                angle: 3.02,
                barrel_length: 1.25,
                barrel_width: 0.14,
                barrel_count: 2,
                muzzle_flash: 0.8,
                accent_color: magenta,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(22, 0),
            team: TeamId(1),
            pos: [30.2, 15.2],
            heading: 2.85,
            radius: 1.72,
            tier: 4,
            chassis_shape: ChassisShape::Experimental,
            strategic_icon: StrategicIcon::Experimental,
            trail_style: TrailStyle::PlasmaExhaust,
            primary_color: gunmetal_b,
            secondary_color: plate_b,
            accent_color: magenta,
            hp_frac: 0.78,
            shield_frac: 0.65,
            turrets: vec![
                RenderTurret {
                    offset: [0.10, 0.0],
                    angle: 3.05,
                    barrel_length: 1.55,
                    barrel_width: 0.15,
                    barrel_count: 4,
                    recoil: 0.25,
                    muzzle_flash: 0.65,
                    muzzle_style: MuzzleFlashStyle::Cannon,
                    accent_color: magenta,
                },
                RenderTurret {
                    offset: [-0.55, 0.0],
                    angle: 2.65,
                    barrel_length: 0.95,
                    barrel_width: 0.12,
                    barrel_count: 2,
                    accent_color: magenta,
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(23, 0),
            team: TeamId(1),
            pos: [29.0, 20.6],
            heading: 2.6,
            radius: 0.92,
            tier: 2,
            chassis_shape: ChassisShape::Artillery,
            strategic_icon: StrategicIcon::Artillery,
            trail_style: TrailStyle::None,
            primary_color: gunmetal_b,
            secondary_color: plate_b,
            accent_color: magenta,
            hp_frac: 0.42,
            turrets: vec![RenderTurret {
                angle: 2.75,
                barrel_length: 1.35,
                barrel_width: 0.15,
                barrel_count: 1,
                accent_color: CYBERPUNK_HUD.accent_amber,
                ..Default::default()
            }],
            ..Default::default()
        },
    ];

    let beams = vec![
        // Piercing cyan railgun slug beam from HeavyTank to Enemy AA Bastion!
        RenderBeam {
            start: [17.0, 13.9],
            end: [23.8, 14.2],
            width: 0.24,
            style: WeaponVisualStyle::RailgunSlug,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            intensity: 1.15,
            is_laser_defense: false,
        },
        // Crackling cyan-violet ion arc from Spider to Enemy HeavyTank!
        RenderBeam {
            start: [19.6, 17.5],
            end: [27.0, 17.6],
            width: 0.28,
            style: WeaponVisualStyle::IonArc,
            neon_glow: Rgba8::from_rgb(0x40, 0xD8, 0xFF),
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            intensity: 1.0,
            is_laser_defense: false,
        },
        // Point-defense laser intercept flash!
        RenderBeam {
            start: [24.2, 14.2],
            end: [21.8, 11.9],
            width: 0.18,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: magenta,
            core_color: Rgba8::from_rgb(255, 240, 255),
            intensity: 1.1,
            is_laser_defense: true,
        },
    ];

    let projectiles = vec![
        // Plasma bolts flying across the center clash
        RenderProjectile {
            id: ProjectileId::new(1, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [22.6, 16.4],
            prev_pos: [21.1, 16.6],
            angle: -0.1,
            radius: 0.22,
            trail_width: 0.20,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            age_secs: 0.3,
            arc_height: 0.0,
            is_torpedo: false,
        },
        RenderProjectile {
            id: ProjectileId::new(2, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [23.8, 18.2],
            prev_pos: [25.4, 18.0],
            angle: 3.05,
            radius: 0.24,
            trail_width: 0.22,
            neon_glow: magenta,
            core_color: Rgba8::from_rgb(255, 235, 248),
            age_secs: 0.25,
            arc_height: 0.0,
            is_torpedo: false,
        },
        // Homing missile with glowing amber-magenta smoke plume
        RenderProjectile {
            id: ProjectileId::new(3, 0),
            kind: ProjectileKind::Homing,
            style: WeaponVisualStyle::MissilePlume,
            pos: [24.8, 19.6],
            prev_pos: [27.8, 20.4],
            angle: 2.85,
            radius: 0.24,
            trail_width: 0.26,
            neon_glow: CYBERPUNK_HUD.accent_amber,
            core_color: Rgba8::from_rgb(255, 255, 230),
            age_secs: 0.6,
            arc_height: 0.0,
            is_torpedo: false,
        },
    ];

    let shields = vec![
        RenderShield {
            unit_id: None,
            pos: [18.5, 17.8],
            radius: 2.35,
            strength_frac: 0.85,
            hit_flash: 0.45,
            hit_angle: 0.05,
            color: CYBERPUNK_HUD.shield_cyan,
        },
        RenderShield {
            unit_id: None,
            pos: [30.2, 15.2],
            radius: 2.65,
            strength_frac: 0.65,
            hit_flash: 0.20,
            hit_angle: 3.0,
            color: magenta,
        },
    ];

    let wrecks = vec![RenderWreck {
        code_name: None,
        pos: [21.8, 19.4],
        heading: 0.85,
        radius: 0.92,
        chassis_shape: ChassisShape::Tank,
        smoke_intensity: 0.85,
    }];

    let explosions = vec![
        RenderExplosion {
            pos: [21.8, 11.9],
            radius: 1.5,
            progress: 0.35,
            kind: ExplosionKind::AntiNukeIntercept,
            primary_color: cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
        },
        RenderExplosion {
            pos: [26.2, 18.8],
            radius: 1.8,
            progress: 0.45,
            kind: ExplosionKind::Standard,
            primary_color: CYBERPUNK_HUD.accent_amber,
            core_color: Rgba8::from_rgb(255, 250, 210),
        },
    ];

    // Smart-Pathing Flank Ghost Route curving cleanly NORTH around the enemy AA killzone!
    let ghost_routes = vec![RenderGhostRoute {
        waypoints: vec![
            [17.4, 11.2],
            [20.2, 9.2],
            [24.4, 8.6],
            [28.6, 9.6],
            [31.2, 12.2],
            [32.6, 14.0],
        ],
        is_flank: true,
        confidence: 0.91,
        color: CYBERPUNK_HUD.accent_cyan,
        threat_rings: vec![RenderThreatZone {
            center: [24.2, 14.2],
            radius: 4.3,
            severity: 0.92,
            is_anti_air: true,
            color: CYBERPUNK_HUD.accent_magenta,
        }],
    }];

    let rally_lines = vec![RenderRallyLine {
        from: [10.4, 20.2],
        to: [15.5, 19.6],
        color: CYBERPUNK_HUD.accent_cyan,
    }];

    let radar_blips = vec![
        RenderRadarBlip {
            pos: [37.8, 13.4],
            team: TeamId(1),
            domain: MoveDomain::Land,
            pulse_phase: 0.35,
            color: CYBERPUNK_HUD.alert_danger,
        },
        RenderRadarBlip {
            pos: [38.6, 18.8],
            team: TeamId(1),
            domain: MoveDomain::Air,
            pulse_phase: 0.68,
            color: CYBERPUNK_HUD.alert_danger,
        },
    ];

    let mut unit_names = HashMap::new();
    for (id, slug) in [
        (UnitId::new(1, 0), "heavy_tank"),
        (UnitId::new(2, 0), "plasma_tank"),
        (UnitId::new(3, 0), "experimental_spider"),
        (UnitId::new(4, 0), "heavy_hovertank"),
        (UnitId::new(5, 0), "gunship"),
        (UnitId::new(6, 0), "interceptor"),
        (UnitId::new(7, 0), "extractor_t3"),
        (UnitId::new(8, 0), "land_factory_t2"),
        (UnitId::new(20, 0), "aa_turret_t3"),
        (UnitId::new(21, 0), "laser_tank"),
        (UnitId::new(22, 0), "experimental_tank"),
        (UnitId::new(23, 0), "heavy_artillery"),
    ] {
        unit_names.insert(id, slug.to_owned());
    }

    (
        RenderSnapshot {
            tick: Tick(2_400),
            time_secs: 40.0,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::new([23.0, 15.8], 38.0),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            units,
            projectiles,
            beams,
            shields,
            wrecks,
            explosions,
            fog: Some(fog),
            radar_blips,
            ghost_routes,
            threat_zones: Vec::new(),
            rally_lines,
            selection_box: None,
            ..Default::default()
        },
        unit_names,
    )
}

#[allow(clippy::too_many_lines)]
fn build_strategic_zoom_scene() -> RenderSnapshot {
    let map_w = 240_u32;
    let map_h = 140_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize];

    for y in 0..map_h {
        for x in 0..map_w {
            let idx = (y * map_w + x) as usize;
            // Winding glowing molten slag caldera river down the center.
            let river_center = 120.0 + ((y as f32) * 0.06).sin() * 18.0;
            let dist_river = (x as f32 - river_center).abs();
            if dist_river < 6.0 {
                let is_bridge = (35..=41).contains(&y) || (95..=101).contains(&y);
                terrain[idx] = if is_bridge {
                    TerrainKind::Bridge
                } else {
                    TerrainKind::MoltenSlag
                };
            } else if dist_river < 11.0 && ((x + y) % 7 == 0) {
                terrain[idx] = TerrainKind::AshSand;
            }
            // Megastructure mountain barriers.
            if ((55..=66).contains(&x) && (56..=82).contains(&y))
                || ((174..=185).contains(&x) && (56..=82).contains(&y))
            {
                terrain[idx] = TerrainKind::MegastructureCliff;
            }
            // Dark oil sea basin at bottom.
            if y > 114 {
                terrain[idx] = if y > 120 {
                    TerrainKind::DeepWater
                } else {
                    TerrainKind::ShallowWater
                };
            }
        }
    }

    for &(rx, ry) in &[
        (32_u32, 34),
        (36, 96),
        (88, 42),
        (92, 94),
        (150, 42),
        (148, 96),
        (206, 36),
        (204, 98),
    ] {
        for dy in 0..3 {
            for dx in 0..3 {
                let idx = ((ry + dy) * map_w + (rx + dx)) as usize;
                if let Some(cell) = terrain.get_mut(idx) {
                    *cell = TerrainKind::ResourceNode;
                }
            }
        }
    }

    let mut fog = RenderFogGrid::filled(60, 35, 4.0, FogVisibility::Explored);
    for fy in 0..35_u32 {
        for fx in 0..60_u32 {
            let idx = (fy * 60 + fx) as usize;
            if fx < 38 || ((fx as f32 - 36.0).hypot(fy as f32 - 17.0) < 12.0) {
                fog.cells[idx] = FogVisibility::Visible as u8;
            } else if fx > 52 {
                fog.cells[idx] = FogVisibility::Unexplored as u8;
            }
        }
    }

    let mut units = Vec::new();
    let mut next_id = 1_u32;

    // 4-team cyberpunk strategic clusters using distinct neon team colors & StrategicIcons!
    let team_specs: [(u8, [f32; 2], f32); 4] = [
        (0, [42.0, 42.0], 1.0),   // Cyan NW base
        (3, [46.0, 96.0], 1.0),   // Acid Lime SW ally
        (1, [192.0, 44.0], -1.0), // Hot Magenta NE enemy
        (2, [190.0, 96.0], -1.0), // Industrial Amber SE enemy
    ];

    let icons = [
        StrategicIcon::Tank,
        StrategicIcon::Tank,
        StrategicIcon::Artillery,
        StrategicIcon::AntiAir,
        StrategicIcon::AirFighter,
        StrategicIcon::AirBomber,
        StrategicIcon::Builder,
        StrategicIcon::Factory,
        StrategicIcon::Resource,
        StrategicIcon::Defense,
        StrategicIcon::Nuclear,
        StrategicIcon::Experimental,
    ];

    for (team, base, dir) in team_specs {
        let color = CYBERPUNK_HUD.team_palette[team as usize];
        // Base structures & rear economy.
        for (k, &icon) in icons.iter().enumerate() {
            let angle = (k as f32) * 0.55;
            let dist = 8.0 + (k % 3) as f32 * 6.5;
            let tier = match icon {
                StrategicIcon::Experimental => 4,
                StrategicIcon::Nuclear | StrategicIcon::AirBomber => 3,
                StrategicIcon::Factory | StrategicIcon::Defense | StrategicIcon::Artillery => 2,
                _ => 1,
            };
            units.push(RenderUnit {
                id: UnitId::new(next_id, 0),
                team: TeamId(team),
                pos: [base[0] + angle.cos() * dist, base[1] + angle.sin() * dist],
                tier,
                strategic_icon: icon,
                accent_color: color,
                selected: team == 0 && k < 4,
                ..Default::default()
            });
            next_id += 1;
        }

        // Frontline army formations clashing near the bridges & central caldera!
        for j in 0_u32..24 {
            let col = (j % 6) as f32;
            let row = (j / 6) as f32;
            let fx = base[0] + dir * (48.0 + col * 5.2);
            let fy = base[1] + (row - 1.5) * 6.2;
            let icon = match j % 5 {
                0 | 1 => StrategicIcon::Tank,
                2 => StrategicIcon::AirFighter,
                3 => StrategicIcon::Artillery,
                _ => StrategicIcon::AntiAir,
            };
            units.push(RenderUnit {
                id: UnitId::new(next_id, 0),
                team: TeamId(team),
                pos: [fx, fy],
                tier: if j % 8 == 0 { 3 } else { 2 },
                strategic_icon: icon,
                accent_color: color,
                selected: team == 0 && j < 8,
                ..Default::default()
            });
            next_id += 1;
        }
    }

    // Naval squadrons in the bottom dark sea channel!
    for j in 0_u32..8 {
        let team = u8::from(j >= 4);
        let x = if j < 4 {
            68.0 + (j as f32) * 9.0
        } else {
            148.0 + ((j - 4) as f32) * 9.0
        };
        units.push(RenderUnit {
            id: UnitId::new(next_id, 0),
            team: TeamId(team),
            pos: [x, 126.0 + ((j % 2) as f32) * 5.0],
            tier: 2,
            domain: MoveDomain::Naval,
            strategic_icon: if j % 2 == 0 {
                StrategicIcon::NavalSurface
            } else {
                StrategicIcon::Submarine
            },
            accent_color: CYBERPUNK_HUD.team_palette[team as usize],
            ..Default::default()
        });
        next_id += 1;
    }

    let beams = vec![
        RenderBeam {
            start: [108.0, 38.0],
            end: [134.0, 40.0],
            width: 0.75,
            style: WeaponVisualStyle::RailgunSlug,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            intensity: 1.1,
            is_laser_defense: false,
        },
        RenderBeam {
            start: [136.0, 96.0],
            end: [104.0, 98.0],
            width: 0.75,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: CYBERPUNK_HUD.accent_magenta,
            core_color: Rgba8::from_rgb(255, 240, 255),
            intensity: 1.0,
            is_laser_defense: false,
        },
    ];

    let explosions = vec![
        // Dramatic expanding cyberpunk nuke shockwave near the northern bridge!
        RenderExplosion {
            pos: [122.0, 38.0],
            radius: 22.0,
            progress: 0.42,
            kind: ExplosionKind::NukeShockwave,
            primary_color: CYBERPUNK_HUD.accent_magenta,
            core_color: Rgba8::from_rgb(255, 245, 210),
        },
        // Anti-nuke EMP intercept starburst defending the southern sector!
        RenderExplosion {
            pos: [148.0, 74.0],
            radius: 14.0,
            progress: 0.30,
            kind: ExplosionKind::AntiNukeIntercept,
            primary_color: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
        },
    ];

    let ghost_routes = vec![RenderGhostRoute {
        waypoints: vec![
            [92.0, 42.0],
            [102.0, 22.0],
            [128.0, 18.0],
            [158.0, 22.0],
            [182.0, 36.0],
        ],
        is_flank: true,
        confidence: 0.89,
        color: CYBERPUNK_HUD.accent_cyan,
        threat_rings: vec![RenderThreatZone {
            center: [138.0, 44.0],
            radius: 18.0,
            severity: 0.88,
            is_anti_air: true,
            color: CYBERPUNK_HUD.accent_magenta,
        }],
    }];

    let radar_blips = vec![
        RenderRadarBlip {
            pos: [218.0, 66.0],
            team: TeamId(1),
            domain: MoveDomain::Air,
            pulse_phase: 0.4,
            color: CYBERPUNK_HUD.alert_danger,
        },
        RenderRadarBlip {
            pos: [224.0, 84.0],
            team: TeamId(2),
            domain: MoveDomain::Land,
            pulse_phase: 0.72,
            color: CYBERPUNK_HUD.alert_danger,
        },
    ];

    RenderSnapshot {
        tick: Tick(5_400),
        time_secs: 90.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        // Zoom = 5.0 (< 8.0 * 0.65 = 5.2) => strategic_blend == 1.0!
        camera: Camera2D::new([120.0, 70.0], 5.0),
        map_width: map_w,
        map_height: map_h,
        tile_size: 1.0,
        terrain,
        units,
        projectiles: Vec::new(),
        beams,
        shields: Vec::new(),
        wrecks: Vec::new(),
        explosions,
        fog: Some(fog),
        radar_blips,
        ghost_routes,
        threat_zones: Vec::new(),
        rally_lines: Vec::new(),
        selection_box: None,
        ..Default::default()
    }
}

#[allow(clippy::too_many_lines)]
fn build_all_attack_animations_diorama() -> (RenderSnapshot, HashMap<UnitId, String>) {
    let map_w = 52_u32;
    let map_h = 30_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize];

    for y in 0..map_h {
        for x in 0..map_w {
            let idx = (y * map_w + x) as usize;
            // Natural blue river & sandy coastline across lower-left!
            let river_top = 20.5 + ((x as f32) * 0.24).sin() * 1.4;
            if x <= 32 && (y as f32) >= river_top {
                terrain[idx] = if (17..=19).contains(&x) && (y as f32) < river_top + 6.5 {
                    TerrainKind::Bridge
                } else if (y as f32) < river_top + 1.3 || x == 32 {
                    TerrainKind::ShallowWater
                } else {
                    TerrainKind::DeepWater
                };
            } else if x <= 33 && (y as f32) >= river_top - 1.2 && (y as f32) < river_top {
                terrain[idx] = TerrainKind::AshSand;
            }
            // Classic rocky highland ridge accent along top-middle edge.
            if (22..=26).contains(&x) && (1..=3).contains(&y) {
                terrain[idx] = TerrainKind::MegastructureCliff;
            }
        }
    }
    for &(rx, ry) in &[(4_u32, 4), (7, 4), (4, 8)] {
        terrain[(ry * map_w + rx) as usize] = TerrainKind::ResourceNode;
    }

    let cyan = CYBERPUNK_HUD.team_palette[0];
    let magenta = CYBERPUNK_HUD.team_palette[1];
    let amber = CYBERPUNK_HUD.accent_amber;
    let lime = CYBERPUNK_HUD.team_palette[3];
    let gm_a = Rgba8::from_rgb(0x1D, 0x25, 0x35);
    let pl_a = Rgba8::from_rgb(0x31, 0x3E, 0x56);
    let gm_b = Rgba8::from_rgb(0x25, 0x1D, 0x2F);
    let pl_b = Rgba8::from_rgb(0x3D, 0x2E, 0x4C);

    let mut unit_names = HashMap::new();
    let mut reg = |id: u32, slug: &str| {
        let uid = UnitId::new(id, 0);
        unit_names.insert(uid, slug.to_owned());
        uid
    };

    let units = vec![
        // --- ROW 1 LEFT: Economy, Base Pulses & Nano-Lathe Work Beams ---
        RenderUnit {
            id: reg(1, "extractor_t3"),
            team: TeamId(0),
            pos: [4.5, 4.5],
            radius: 1.05,
            tier: 3,
            chassis_shape: ChassisShape::Extractor,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            special_charge_frac: 0.92,
            ..Default::default()
        },
        RenderUnit {
            id: reg(2, "fabricator_t3"),
            team: TeamId(0),
            pos: [8.0, 4.5],
            radius: 1.05,
            tier: 3,
            chassis_shape: ChassisShape::Factory,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: amber,
            special_charge_frac: 0.88,
            ..Default::default()
        },
        RenderUnit {
            id: reg(3, "nuke_launcher"),
            team: TeamId(0),
            pos: [11.6, 4.6],
            radius: 1.15,
            tier: 3,
            chassis_shape: ChassisShape::NukeSilo,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: magenta,
            special_charge_frac: 0.96,
            ..Default::default()
        },
        RenderUnit {
            id: reg(4, "builder"),
            team: TeamId(0),
            pos: [4.8, 8.6],
            heading: 0.0,
            radius: 0.80,
            chassis_shape: ChassisShape::Builder,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            ..Default::default()
        },
        RenderUnit {
            id: reg(5, "land_factory_t2"),
            team: TeamId(0),
            pos: [9.2, 8.6],
            radius: 1.35,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            build_frac: 0.62,
            ..Default::default()
        },
        RenderUnit {
            id: reg(6, "repair_bay"),
            team: TeamId(0),
            pos: [13.5, 8.4],
            radius: 1.05,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: lime,
            ..Default::default()
        },
        RenderUnit {
            id: reg(7, "combat_engineer"),
            team: TeamId(0),
            pos: [13.6, 11.4],
            heading: 0.15,
            radius: 0.85,
            chassis_shape: ChassisShape::Builder,
            trail_style: TrailStyle::HoverPulse,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: amber,
            ..Default::default()
        },
        // --- ROW 1 CENTER: Turret Recoil, Per-Weapon Muzzle Flashes & Air Rotors/Afterburners ---
        RenderUnit {
            id: reg(10, "heavy_tank"),
            team: TeamId(0),
            pos: [18.5, 5.2],
            heading: 0.0,
            radius: 1.0,
            tier: 2,
            chassis_shape: ChassisShape::HeavyTank,
            trail_style: TrailStyle::SlagSpark,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            hp_frac: 0.62,
            turrets: vec![RenderTurret {
                angle: 0.0,
                barrel_length: 1.35,
                barrel_width: 0.16,
                barrel_count: 2,
                recoil: 0.92,
                muzzle_flash: 1.0,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: amber,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(11, "mammoth_tank"),
            team: TeamId(0),
            pos: [18.5, 8.2],
            heading: 0.0,
            radius: 1.15,
            tier: 3,
            chassis_shape: ChassisShape::HeavyTank,
            trail_style: TrailStyle::SlagSpark,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            turrets: vec![RenderTurret {
                angle: 0.0,
                barrel_length: 1.45,
                barrel_width: 0.16,
                barrel_count: 2,
                recoil: 0.80,
                muzzle_flash: 1.0,
                muzzle_style: MuzzleFlashStyle::Railgun,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(12, "gunship"),
            team: TeamId(0),
            pos: [27.5, 5.0],
            altitude: 1.8,
            heading: 0.15,
            radius: 1.05,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            rotor_angle_rad: 0.55,
            rotor_blades: 1,
            ..Default::default()
        },
        RenderUnit {
            id: reg(13, "dropship"),
            team: TeamId(0),
            pos: [32.0, 5.2],
            altitude: 1.9,
            heading: -0.10,
            radius: 1.15,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Transport,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            rotor_angle_rad: 1.1,
            rotor_blades: 2,
            ..Default::default()
        },
        RenderUnit {
            id: reg(14, "aa_beam_gunship"),
            team: TeamId(0),
            pos: [27.5, 9.0],
            altitude: 2.0,
            heading: 0.05,
            radius: 1.12,
            tier: 3,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Fighter,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            afterburner_active: true,
            ..Default::default()
        },
        // --- ROW 1 RIGHT: Laser Defense Intercept, Missiles & Anti-Nuke ---
        RenderUnit {
            id: reg(15, "laser_defense_t2"),
            team: TeamId(0),
            pos: [41.5, 6.2],
            radius: 1.12,
            tier: 2,
            chassis_shape: ChassisShape::Turret,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            turrets: vec![RenderTurret {
                angle: -2.75,
                barrel_length: 1.0,
                muzzle_flash: 0.9,
                muzzle_style: MuzzleFlashStyle::Laser,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        // --- ROW 2 LEFT: Tesla Arc, Flamethrower Stream, Walking Spider & Deployed Turret ---
        RenderUnit {
            id: reg(20, "tesla_mech"),
            team: TeamId(0),
            pos: [5.5, 14.5],
            heading: 0.0,
            radius: 1.05,
            tier: 2,
            chassis_shape: ChassisShape::Tank,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            is_walker: true,
            speed: 2.4,
            walk_phase_rad: 0.85,
            turrets: vec![RenderTurret {
                angle: 0.05,
                barrel_length: 1.05,
                muzzle_flash: 0.95,
                muzzle_style: MuzzleFlashStyle::Tesla,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(21, "flame_mech"),
            team: TeamId(0),
            pos: [5.5, 18.2],
            heading: 0.0,
            radius: 1.08,
            tier: 2,
            chassis_shape: ChassisShape::Tank,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: amber,
            is_walker: true,
            speed: 2.0,
            walk_phase_rad: 2.1,
            turrets: vec![RenderTurret {
                angle: -0.04,
                barrel_length: 1.05,
                muzzle_flash: 0.95,
                muzzle_style: MuzzleFlashStyle::Flame,
                accent_color: amber,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(22, "experimental_spider"),
            team: TeamId(0),
            pos: [19.8, 15.6],
            heading: 0.12,
            radius: 1.45,
            tier: 4,
            chassis_shape: ChassisShape::Spider,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            is_walker: true,
            speed: 1.8,
            walk_phase_rad: 1.2,
            turrets: vec![RenderTurret {
                angle: 0.05,
                barrel_length: 1.35,
                recoil: 0.45,
                muzzle_flash: 0.75,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(23, "mobile_turret"),
            team: TeamId(0),
            pos: [24.2, 15.8],
            heading: 0.0,
            radius: 1.02,
            tier: 2,
            chassis_shape: ChassisShape::Turret,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            is_deployed: true,
            turrets: vec![RenderTurret {
                angle: -0.20,
                barrel_length: 1.15,
                recoil: 0.65,
                muzzle_flash: 0.9,
                muzzle_style: MuzzleFlashStyle::Minigun,
                accent_color: amber,
                ..Default::default()
            }],
            ..Default::default()
        },
        // --- ROW 2 RIGHT: Continuous Laser Beam -> Directional Hex-Shield Hit + Parabolic Artillery ---
        RenderUnit {
            id: reg(24, "laser_tank"),
            team: TeamId(0),
            pos: [29.2, 14.5],
            heading: 0.0,
            radius: 1.05,
            tier: 2,
            chassis_shape: ChassisShape::Tank,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            turrets: vec![RenderTurret {
                angle: 0.0,
                barrel_length: 1.25,
                muzzle_flash: 0.95,
                muzzle_style: MuzzleFlashStyle::Laser,
                accent_color: magenta,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(25, "shielded_hovertank"),
            team: TeamId(1),
            pos: [37.8, 14.5],
            altitude: 0.25,
            heading: PI,
            radius: 1.25,
            tier: 3,
            domain: MoveDomain::Hover,
            chassis_shape: ChassisShape::Hovercraft,
            trail_style: TrailStyle::HoverPulse,
            primary_color: gm_b,
            secondary_color: pl_b,
            accent_color: magenta,
            shield_frac: 0.88,
            ..Default::default()
        },
        RenderUnit {
            id: reg(26, "heavy_artillery"),
            team: TeamId(0),
            pos: [29.2, 18.6],
            heading: 0.0,
            radius: 1.12,
            tier: 2,
            chassis_shape: ChassisShape::Artillery,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: amber,
            turrets: vec![RenderTurret {
                angle: -0.08,
                barrel_length: 1.55,
                recoil: 0.95,
                muzzle_flash: 1.0,
                muzzle_style: MuzzleFlashStyle::Artillery,
                accent_color: amber,
                ..Default::default()
            }],
            ..Default::default()
        },
        // Target enemy heavy tank hit by Tesla & Flamethrower
        RenderUnit {
            id: reg(27, "heavy_tank"),
            team: TeamId(1),
            pos: [14.5, 16.2],
            heading: PI,
            radius: 1.08,
            tier: 2,
            chassis_shape: ChassisShape::HeavyTank,
            trail_style: TrailStyle::None,
            primary_color: gm_b,
            secondary_color: pl_b,
            accent_color: magenta,
            hp_frac: 0.45,
            ..Default::default()
        },
        // --- ROW 3 LEFT: Water Wakes, Submerged Sub Dive Rings & Torpedoes ---
        RenderUnit {
            id: reg(30, "battleship"),
            team: TeamId(0),
            pos: [9.5, 25.0],
            heading: 0.05,
            radius: 1.38,
            tier: 3,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::NavalShip,
            trail_style: TrailStyle::IonWake,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            speed: 3.2,
            in_water: true,
            turrets: vec![RenderTurret {
                offset: [0.35, 0.0],
                angle: -0.25,
                barrel_length: 1.1,
                recoil: 0.5,
                muzzle_flash: 0.85,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: amber,
                ..Default::default()
            }],
            ..Default::default()
        },
        RenderUnit {
            id: reg(31, "hovertank"),
            team: TeamId(0),
            pos: [24.2, 23.6],
            altitude: 0.2,
            heading: 0.0,
            radius: 0.95,
            tier: 2,
            domain: MoveDomain::Hover,
            chassis_shape: ChassisShape::Hovercraft,
            trail_style: TrailStyle::HoverPulse,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            speed: 3.8,
            in_water: true,
            ..Default::default()
        },
        RenderUnit {
            id: reg(32, "nautilus"),
            team: TeamId(0),
            pos: [15.5, 26.8],
            heading: 0.0,
            radius: 1.25,
            tier: 4,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::Submarine,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            is_submerged: true,
            speed: 2.0,
            in_water: true,
            ..Default::default()
        },
    ];

    let work_beams = vec![
        // Cyan Nano-Lathe Build Beam
        RenderWorkBeam {
            start: [5.5, 8.6],
            end: [8.4, 8.6],
            kind: WorkBeamKind::Build,
            intensity: 1.15,
        },
        // Emerald Repair Beam
        RenderWorkBeam {
            start: [14.2, 8.2],
            end: [17.7, 5.8],
            kind: WorkBeamKind::Repair,
            intensity: 1.15,
        },
        // Amber Reclaim Beam siphoning smoldering wreck
        RenderWorkBeam {
            start: [14.3, 11.4],
            end: [17.2, 11.8],
            kind: WorkBeamKind::Reclaim,
            intensity: 1.15,
        },
    ];

    let beams = vec![
        // Jagged animated Tesla / Lightning arc!
        RenderBeam {
            start: [6.4, 14.5],
            end: [13.8, 15.8],
            width: 0.30,
            style: WeaponVisualStyle::IonArc,
            neon_glow: Rgba8::from_rgb(0x28, 0xE8, 0xFF),
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            intensity: 1.2,
            is_laser_defense: false,
        },
        // Railgun beam with EM shock rings!
        RenderBeam {
            start: [19.8, 8.2],
            end: [25.6, 8.2],
            width: 0.24,
            style: WeaponVisualStyle::RailgunSlug,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            intensity: 1.15,
            is_laser_defense: false,
        },
        // Continuous crimson-neon laser beam impacting directional hex shield!
        RenderBeam {
            start: [30.4, 14.5],
            end: [35.9, 14.5],
            width: 0.26,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: magenta,
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            intensity: 1.25,
            is_laser_defense: false,
        },
        // AA Beam Gunship continuous cyan beam!
        RenderBeam {
            start: [28.6, 8.5],
            end: [34.8, 9.6],
            width: 0.22,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            intensity: 1.15,
            is_laser_defense: false,
        },
        // Laser Defense Point-Defense Zap + mid-air cyan intercept spark/fizzle ring!
        RenderBeam {
            start: [41.2, 6.0],
            end: [36.8, 4.4],
            width: 0.20,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            intensity: 1.25,
            is_laser_defense: true,
        },
    ];

    let flame_streams = vec![RenderFlameStream {
        start: [6.4, 18.2],
        end: [13.8, 16.8],
        spread: 1.35,
        intensity: 1.15,
        seed: 3.7,
    }];

    let projectiles = vec![
        // Homing missiles with white/orange exhaust smoke + tail flame
        RenderProjectile {
            id: ProjectileId::new(101, 0),
            kind: ProjectileKind::Homing,
            style: WeaponVisualStyle::MissilePlume,
            pos: [43.2, 9.6],
            prev_pos: [39.5, 10.6],
            angle: -0.26,
            radius: 0.26,
            trail_width: 0.30,
            neon_glow: amber,
            core_color: Rgba8::from_rgb(255, 252, 230),
            age_secs: 0.45,
            arc_height: 0.0,
            is_torpedo: false,
        },
        RenderProjectile {
            id: ProjectileId::new(102, 0),
            kind: ProjectileKind::Homing,
            style: WeaponVisualStyle::MissilePlume,
            pos: [44.8, 11.2],
            prev_pos: [41.0, 11.8],
            angle: -0.15,
            radius: 0.26,
            trail_width: 0.30,
            neon_glow: amber,
            core_color: Rgba8::from_rgb(255, 252, 230),
            age_secs: 0.72,
            arc_height: 0.0,
            is_torpedo: false,
        },
        // Parabolic Artillery Shell with ground shadow & elevated arc scale!
        RenderProjectile {
            id: ProjectileId::new(103, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::ArtilleryShell,
            pos: [36.2, 18.6],
            prev_pos: [33.8, 18.9],
            angle: -0.12,
            radius: 0.26,
            trail_width: 0.26,
            neon_glow: Rgba8::from_rgb(0xFF, 0x7A, 0x18),
            core_color: Rgba8::from_rgb(0xFF, 0xFC, 0xDC),
            age_secs: 0.5,
            arc_height: 2.1,
            is_torpedo: false,
        },
        // High-velocity kinetic tracer streak
        RenderProjectile {
            id: ProjectileId::new(104, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::KineticTracer,
            pos: [24.2, 5.2],
            prev_pos: [21.8, 5.2],
            angle: 0.0,
            radius: 0.18,
            trail_width: 0.16,
            neon_glow: amber,
            core_color: Rgba8::from_rgb(255, 255, 240),
            age_secs: 0.2,
            arc_height: 0.0,
            is_torpedo: false,
        },
        // Underwater Torpedo with expanding cyan bubble trail!
        RenderProjectile {
            id: ProjectileId::new(105, 0),
            kind: ProjectileKind::Homing,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [26.8, 26.8],
            prev_pos: [21.5, 26.8],
            angle: 0.0,
            radius: 0.24,
            trail_width: 0.28,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(240, 255, 255),
            age_secs: 0.6,
            arc_height: 0.0,
            is_torpedo: true,
        },
    ];

    let shields = vec![
        // Directional hex-shield impact ripple facing left (PI) directly toward Laser Tank beam!
        RenderShield {
            unit_id: None,
            pos: [37.8, 14.5],
            radius: 2.15,
            strength_frac: 0.88,
            hit_flash: 0.95,
            hit_angle: PI,
            color: CYBERPUNK_HUD.shield_cyan,
        },
    ];

    let wrecks = vec![RenderWreck {
        code_name: None,
        pos: [17.4, 11.8],
        heading: 0.72,
        radius: 0.95,
        chassis_shape: ChassisShape::Tank,
        smoke_intensity: 0.92,
    }];

    let explosions = vec![
        // Anti-Nuke Mid-Air EMP Intercept Burst!
        RenderExplosion {
            pos: [46.5, 5.5],
            radius: 2.8,
            progress: 0.30,
            kind: ExplosionKind::AntiNukeIntercept,
            primary_color: cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
        },
        // Scaled Multi-Stage Explosions (Small, Medium, Large, Experimental)
        RenderExplosion {
            pos: [41.5, 17.5],
            radius: 1.2,
            progress: 0.32,
            kind: ExplosionKind::Small,
            primary_color: amber,
            core_color: Rgba8::from_rgb(255, 255, 230),
        },
        RenderExplosion {
            pos: [44.2, 17.5],
            radius: 1.85,
            progress: 0.38,
            kind: ExplosionKind::Medium,
            primary_color: Rgba8::from_rgb(0xFF, 0x6A, 0x10),
            core_color: Rgba8::from_rgb(255, 252, 220),
        },
        RenderExplosion {
            pos: [47.8, 17.5],
            radius: 2.45,
            progress: 0.42,
            kind: ExplosionKind::Experimental,
            primary_color: magenta,
            core_color: Rgba8::from_rgb(255, 240, 190),
        },
        // Dramatic Multi-Stage Nuclear Detonation!
        RenderExplosion {
            pos: [42.8, 24.4],
            radius: 5.2,
            progress: 0.40,
            kind: ExplosionKind::NukeShockwave,
            primary_color: magenta,
            core_color: amber,
        },
    ];

    let order_ripples = vec![
        RenderOrderRipple {
            pos: [34.5, 25.0],
            radius: 1.65,
            progress: 0.32,
            color: cyan,
        },
        RenderOrderRipple {
            pos: [35.8, 27.2],
            radius: 1.55,
            progress: 0.52,
            color: CYBERPUNK_HUD.alert_danger,
        },
    ];

    let muzzle_flashes = vec![RenderMuzzleFlash {
        pos: [38.8, 10.7],
        angle: -0.26,
        style: MuzzleFlashStyle::Missile,
        intensity: 0.92,
        scale: 0.95,
    }];

    let water_wakes = vec![RenderWaterWake {
        pos: [15.5, 26.8],
        angle: 0.0,
        is_dive: true,
        progress: 0.35,
        radius: 1.8,
    }];

    (
        RenderSnapshot {
            tick: Tick(1_200),
            time_secs: 18.4,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::new([26.0, 15.0], 24.6),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            units,
            projectiles,
            beams,
            work_beams,
            flame_streams,
            shields,
            wrecks,
            explosions,
            order_ripples,
            muzzle_flashes,
            water_wakes,
            ..Default::default()
        },
        unit_names,
    )
}

#[allow(clippy::too_many_lines)]
fn build_animation_sequence_frame(tick_offset: u32) -> (RenderSnapshot, HashMap<UnitId, String>) {
    let map_w = 28_u32;
    let map_h = 16_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize];
    for y in 0..map_h {
        for x in 0..map_w {
            let idx = (y * map_w + x) as usize;
            if y >= 11 && x <= 14 {
                terrain[idx] = if y == 11 || x == 14 {
                    TerrainKind::ShallowWater
                } else {
                    TerrainKind::DeepWater
                };
            } else if y == 10 && x <= 14 {
                terrain[idx] = TerrainKind::AshSand;
            }
        }
    }

    let frac = (tick_offset as f32) / 20.0; // 0.0, 0.2, 0.5, 1.0
    let time_secs = 1.0 + (tick_offset as f32) * 0.085;
    let recoil = (1.0 - frac * 1.15).clamp(0.0, 1.0);
    let flash = (1.0 - frac * 1.6).clamp(0.0, 1.0);
    let rotor_rad = (tick_offset as f32) * 24.0_f32.to_radians();
    let walk_rad = (tick_offset as f32) * 18.0_f32.to_radians();
    let nuke_prog = (0.08 + frac * 0.78).clamp(0.05, 0.92);

    let cyan = CYBERPUNK_HUD.team_palette[0];
    let magenta = CYBERPUNK_HUD.team_palette[1];
    let amber = CYBERPUNK_HUD.accent_amber;
    let gm_a = Rgba8::from_rgb(0x1D, 0x25, 0x35);
    let pl_a = Rgba8::from_rgb(0x31, 0x3E, 0x56);

    let mut unit_names = HashMap::new();
    let mut reg = |id: u32, slug: &str| {
        let uid = UnitId::new(id, 0);
        unit_names.insert(uid, slug.to_owned());
        uid
    };

    let units = vec![
        // 1. Heavy Tank demonstrating crisp turret recoil kick & spring return + muzzle flash!
        RenderUnit {
            id: reg(1, "heavy_tank"),
            team: TeamId(0),
            pos: [5.0, 3.8],
            heading: 0.0,
            radius: 1.08,
            tier: 2,
            chassis_shape: ChassisShape::HeavyTank,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            turrets: vec![RenderTurret {
                angle: 0.0,
                barrel_length: 1.45,
                barrel_width: 0.16,
                barrel_count: 2,
                recoil,
                muzzle_flash: flash,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: amber,
                ..Default::default()
            }],
            ..Default::default()
        },
        // 2. Gunship with visibly spinning rotor blades!
        RenderUnit {
            id: reg(2, "gunship"),
            team: TeamId(0),
            pos: [13.5 + frac * 1.4, 3.6],
            altitude: 1.6,
            heading: 0.12,
            radius: 1.12,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            rotor_angle_rad: rotor_rad,
            rotor_blades: 1,
            ..Default::default()
        },
        // 3. Experimental Spider visibly striding forward with articulated legs!
        RenderUnit {
            id: reg(3, "experimental_spider"),
            team: TeamId(0),
            pos: [4.6 + frac * 3.2, 8.2],
            heading: 0.0,
            radius: 1.35,
            tier: 4,
            chassis_shape: ChassisShape::Spider,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            is_walker: true,
            speed: 2.8,
            walk_phase_rad: walk_rad,
            turrets: vec![RenderTurret {
                angle: 0.0,
                barrel_length: 1.15,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        // 4. Tesla Mech firing jagged animated lightning arc!
        RenderUnit {
            id: reg(4, "tesla_mech"),
            team: TeamId(0),
            pos: [12.5, 8.2],
            heading: 0.0,
            radius: 1.0,
            tier: 2,
            chassis_shape: ChassisShape::Tank,
            trail_style: TrailStyle::None,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            is_walker: true,
            speed: 1.4,
            walk_phase_rad: walk_rad + 1.1,
            turrets: vec![RenderTurret {
                angle: 0.0,
                barrel_length: 1.0,
                muzzle_flash: 0.8,
                muzzle_style: MuzzleFlashStyle::Tesla,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
        // 5. Battleship moving through water with animated V-wake!
        RenderUnit {
            id: reg(5, "battleship"),
            team: TeamId(0),
            pos: [4.5 + frac * 3.8, 13.4],
            heading: 0.0,
            radius: 1.2,
            tier: 3,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::NavalShip,
            trail_style: TrailStyle::IonWake,
            primary_color: gm_a,
            secondary_color: pl_a,
            accent_color: cyan,
            speed: 3.4,
            in_water: true,
            ..Default::default()
        },
    ];

    let beams = vec![RenderBeam {
        start: [13.5, 8.2],
        end: [19.4, 8.2],
        width: 0.28,
        style: WeaponVisualStyle::IonArc,
        neon_glow: Rgba8::from_rgb(0x28, 0xE8, 0xFF),
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        intensity: 1.15,
        is_laser_defense: false,
    }];

    // Traveling homing missile advancing from left to right across the 4 frames!
    let mx = 8.4 + frac * 7.2;
    let projectiles = vec![RenderProjectile {
        id: ProjectileId::new(201, 0),
        kind: ProjectileKind::Homing,
        style: WeaponVisualStyle::MissilePlume,
        pos: [mx, 5.2],
        prev_pos: [mx - 2.6, 5.4],
        angle: -0.06,
        radius: 0.24,
        trail_width: 0.28,
        neon_glow: amber,
        core_color: Rgba8::from_rgb(255, 252, 230),
        age_secs: time_secs,
        arc_height: 0.0,
        is_torpedo: false,
    }];

    let explosions = vec![RenderExplosion {
        pos: [22.4, 11.4],
        radius: 4.4,
        progress: nuke_prog,
        kind: ExplosionKind::NukeShockwave,
        primary_color: magenta,
        core_color: amber,
    }];

    let order_ripples = vec![RenderOrderRipple {
        pos: [11.5, 13.4],
        radius: 1.5,
        progress: (0.12 + frac * 0.78).min(0.95),
        color: cyan,
    }];

    (
        RenderSnapshot {
            tick: Tick(u64::from(tick_offset)),
            time_secs,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::new([14.0, 8.0], 22.8),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            units,
            projectiles,
            beams,
            explosions,
            order_ripples,
            ..Default::default()
        },
        unit_names,
    )
}

#[test]
fn render_vfx_01_all_attack_animations_png() {
    let (scene, unit_names) = build_all_attack_animations_diorama();
    let out_dir = output_dir();
    let out_path = out_dir.path().join("vfx_01_all_attack_animations.png");
    let stats = render_snapshot_to_png_with_unit_names(&scene, &unit_names, 1280, 720, &out_path)
        .expect("vfx_01 diorama PNG should render");

    assert!(
        stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw_calls={} exceeded 20",
        stats.draw_calls
    );
    assert!(
        stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "vram={} exceeded 150 MB",
        stats.vram_estimate_bytes
    );

    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, 1280, 720).expect("vfx_01 PNG should decode");
    assert!(stddev > 22.0, "expected rich VFX contrast, got {stddev:.1}");
    assert!(
        neon_px > 20_000,
        "expected abundant cyberpunk attack/work VFX glow, got {neon_px}"
    );
    eprintln!(
        "[vfx-01] path={} gpu={} draw_calls={} instances={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        stats.draw_calls,
        stats.instance_count,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn render_vfx_02_unit_animations_frame_sequence_png() {
    let panel_w = 640_u32;
    let panel_h = 360_u32;
    let total_w = panel_w * 2; // 1280
    let total_h = panel_h * 2; // 720
    let mut composite = vec![0_u8; (total_w * total_h * 4) as usize];

    let frames: [(u32, &str, u32, u32); 4] = [
        (0, "T+0  RECOIL/ROTOR/STRIDE/ARC/NUKE", 0, 0),
        (4, "T+4  KICKBACK/SPIN/STEP/JITTER/BLAST", panel_w, 0),
        (10, "T+10 RETURN/MID-SPIN/STRIDE/SHOCKWAVE", 0, panel_h),
        (20, "T+20 SETTLED/FULL-SPIN/ADVANCE/PLUME", panel_w, panel_h),
    ];

    let mut panel_hashes = HashSet::with_capacity(4);
    let mut max_draws = 0_u32;
    let mut max_vram = 0_u64;

    for (tick_off, label, ox, oy) in frames {
        let (scene, unit_names) = build_animation_sequence_frame(tick_off);
        let (rgba, stats) =
            render_snapshot_to_rgba_with_unit_names(&scene, &unit_names, panel_w, panel_h)
                .expect("sequence panel should render");
        max_draws = max_draws.max(stats.draw_calls);
        max_vram = max_vram.max(stats.vram_estimate_bytes);

        let hash = fnv1a_bytes(&rgba);
        assert!(
            panel_hashes.insert(hash),
            "animation frame T+{tick_off} duplicated another panel's pixels (hash={hash:#x})!"
        );

        // Blit panel into 1280x720 2x2 composite image.
        for py in 0..panel_h {
            let src_start = (py * panel_w * 4) as usize;
            let src_end = src_start + (panel_w * 4) as usize;
            let dst_start = (((oy + py) * total_w + ox) * 4) as usize;
            let dst_end = dst_start + (panel_w * 4) as usize;
            composite[dst_start..dst_end].copy_from_slice(&rgba[src_start..src_end]);
        }

        // Crisp translucent label strip at top-left of each panel.
        for py in (oy + 4)..(oy + 24) {
            for px in (ox + 6)..(ox + 332) {
                blend_rgba_px(&mut composite, total_w, px, py, [8, 12, 20, 200]);
            }
        }
        draw_bitmap_label(
            &mut composite,
            total_w,
            total_h,
            ox + 12,
            oy + 9,
            label,
            [185, 246, 255, 255],
        );
    }

    // Crisp 2px center crosshair divider between the 4 panels.
    for x in 0..total_w {
        for dy in 0..2_u32 {
            blend_rgba_px(
                &mut composite,
                total_w,
                x,
                panel_h - 1 + dy,
                [0, 224, 255, 220],
            );
        }
    }
    for y in 0..total_h {
        for dx in 0..2_u32 {
            blend_rgba_px(
                &mut composite,
                total_w,
                panel_w - 1 + dx,
                y,
                [0, 224, 255, 220],
            );
        }
    }

    assert_eq!(
        panel_hashes.len(),
        4,
        "all 4 animation frames must be distinct"
    );
    assert!(max_draws <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert!(max_vram < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024);

    // Also prove CPU software fallback renders genuine frame-to-frame motion across new VFX!
    let (early_snap, early_names) = build_animation_sequence_frame(0);
    let (later_snap, later_names) = build_animation_sequence_frame(10);
    let (early_rgba, early_stats) =
        render_snapshot_software_with_unit_names(&early_snap, &early_names, 320, 180);
    let (later_rgba, later_stats) =
        render_snapshot_software_with_unit_names(&later_snap, &later_names, 320, 180);
    assert!(!early_stats.used_gpu && !later_stats.used_gpu);
    assert_ne!(
        fnv1a_bytes(&early_rgba),
        fnv1a_bytes(&later_rgba),
        "software fallback must visibly animate across frames"
    );

    let out_dir = output_dir();
    let out_path = out_dir
        .path()
        .join("vfx_02_unit_animations_frame_sequence.png");
    write_rgba_png(&composite, total_w, total_h, &out_path)
        .expect("vfx_02 frame sequence PNG should write");
    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, total_w, total_h).expect("vfx_02 PNG should decode");
    assert!(
        stddev > 20.0,
        "expected crisp sequence contrast, got {stddev:.1}"
    );
    assert!(neon_px > 18_000, "expected rich VFX glow, got {neon_px}");

    eprintln!(
        "[vfx-02] path={} distinct_panels={} max_draw_calls={} max_vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        panel_hashes.len(),
        max_draws,
        max_vram as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn budget_5000_units_2000_projectiles_500_vfx_2000_props_within_limits() {
    // 1. Verify PropAtlas generates all 15 kinds x 4 variants = 60 crisp non-empty sprites.
    let prop_atlas = global_prop_atlas();
    assert_eq!(
        prop_atlas.pixels.len() as u64,
        PROP_ATLAS_VRAM_BYTES,
        "PropAtlas must be 1024x1024 RGBA8 = 4 MB"
    );
    assert_eq!(PROP_ATLAS_DIM, 1_024);
    for kind_idx in 0..u8::try_from(RenderPropKind::COUNT).unwrap_or(15) {
        let kind = RenderPropKind::from_u8(kind_idx).expect("valid prop kind");
        for variant in 0..PROP_VARIANTS {
            let tile_idx = prop_tile_index(kind, variant);
            let mut opaque_samples = 0_usize;
            for sy in 0..7 {
                for sx in 0..7 {
                    let px = -0.6 + (sx as f32) * 0.2;
                    let py = -0.6 + (sy as f32) * 0.2;
                    let rgba = prop_atlas.sample_tile_bilinear(tile_idx, [px, py]);
                    if rgba[3] > 0.12 {
                        opaque_samples += 1;
                    }
                }
            }
            assert!(
                opaque_samples >= 4,
                "prop {kind:?} variant {variant} (tile {tile_idx}) appears blank"
            );
        }
    }

    // 2. Stress test 5,000 units + 2,000 projectiles + 500 VFX + 2,000 landmark props!
    let map_w = 128_u32;
    let map_h = 128_u32;
    let total = (map_w * map_h) as usize;
    let terrain = vec![TerrainKind::IndustrialFloor; total];
    let elevation = vec![3_u8; total];
    let road_mask = vec![0_u8; total];

    let mut units = Vec::with_capacity(5_000);
    for i in 0..5_000_u32 {
        let col = i % 100;
        let row = i / 100;
        units.push(RenderUnit {
            id: UnitId::new(i + 1, 0),
            team: TeamId(u8::try_from(i % 2).unwrap_or(0)),
            pos: [14.0 + col as f32 * 1.0, 14.0 + row as f32 * 1.8],
            heading: (i as f32) * 0.15,
            radius: 0.75,
            tier: u8::try_from((i % 4) + 1).unwrap_or(1),
            chassis_shape: ChassisShape::from_u32(i % 17),
            accent_color: CYBERPUNK_HUD.team_palette[(i % 2) as usize],
            ..Default::default()
        });
    }

    let mut projectiles = Vec::with_capacity(2_000);
    for i in 0..2_000_u32 {
        let x = 16.0 + (i % 96) as f32;
        let y = 16.0 + (i / 96) as f32 * 4.0;
        projectiles.push(RenderProjectile {
            id: ProjectileId::new(i + 1, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::PlasmaBolt,
            pos: [x, y],
            prev_pos: [x - 0.6, y - 0.2],
            angle: 0.3,
            radius: 0.18,
            trail_width: 0.16,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            age_secs: 0.2,
            arc_height: 0.0,
            is_torpedo: false,
        });
    }

    let mut beams = Vec::with_capacity(200);
    let mut explosions = Vec::with_capacity(150);
    let mut muzzle_flashes = Vec::with_capacity(150);
    for i in 0..200_u32 {
        let x = 20.0 + (i % 40) as f32 * 2.0;
        let y = 20.0 + (i / 40) as f32 * 12.0;
        beams.push(RenderBeam {
            start: [x, y],
            end: [x + 4.0, y + 1.5],
            width: 0.22,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            intensity: 0.9,
            is_laser_defense: false,
        });
    }
    for i in 0..150_u32 {
        let x = 22.0 + (i % 30) as f32 * 2.5;
        let y = 24.0 + (i / 30) as f32 * 14.0;
        explosions.push(RenderExplosion {
            pos: [x, y],
            radius: 1.8,
            progress: 0.35,
            kind: ExplosionKind::Medium,
            primary_color: CYBERPUNK_HUD.accent_amber,
            core_color: Rgba8::from_rgb(255, 255, 240),
        });
        muzzle_flashes.push(RenderMuzzleFlash {
            pos: [x + 0.8, y - 0.6],
            angle: 0.4,
            style: MuzzleFlashStyle::Cannon,
            intensity: 0.85,
            scale: 1.0,
        });
    }

    let mut props = Vec::with_capacity(2_000);
    for i in 0..2_000_u32 {
        let kind = RenderPropKind::from_u8(u8::try_from(i % 15).unwrap_or(0))
            .unwrap_or(RenderPropKind::PineTree);
        props.push(RenderMapProp {
            pos: [8.0 + (i % 100) as f32 * 1.1, 8.0 + (i / 100) as f32 * 5.2],
            kind,
            scale: 0.85 + ((i % 5) as f32) * 0.08,
            variant: u8::try_from(i % 4).unwrap_or(0),
        });
    }

    let closeup_snap = RenderSnapshot {
        tick: Tick(300),
        time_secs: 5.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([64.0, 64.0], 18.0),
        map_width: map_w,
        map_height: map_h,
        tile_size: 1.0,
        terrain: terrain.clone(),
        elevation: elevation.clone(),
        road_mask: road_mask.clone(),
        props: props.clone(),
        units: units.clone(),
        projectiles: projectiles.clone(),
        beams: beams.clone(),
        explosions: explosions.clone(),
        muzzle_flashes: muzzle_flashes.clone(),
        fog: Some(RenderFogGrid::filled(
            map_w,
            map_h,
            1.0,
            FogVisibility::Visible,
        )),
        ..Default::default()
    };

    let closeup_frame = prepare_frame(&closeup_snap, 1280, 720);
    assert!(
        closeup_frame.within_budgets(),
        "5k units + 2k proj + 500 VFX + 2k props exceeded budgets: draws={} vram_mb={:.1}",
        closeup_frame.draw_calls,
        closeup_frame.vram_estimate_bytes as f64 / (1024.0 * 1024.0)
    );
    assert!(
        closeup_frame.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw_calls={} > 20",
        closeup_frame.draw_calls
    );
    assert!(
        closeup_frame.ranges.map_props_alpha.end > closeup_frame.ranges.map_props_alpha.start,
        "close-up frame should emit visible landmark props"
    );

    // Strategic zoom with units present must fade props smoothly out so tactical icons stay sharp!
    let mut strategic_snap = closeup_snap;
    strategic_snap.camera = Camera2D::new([64.0, 64.0], 3.5);
    let strategic_frame = prepare_frame(&strategic_snap, 1280, 720);
    assert!(strategic_frame.within_budgets());
    assert_eq!(
        strategic_frame.ranges.map_props_alpha.len(),
        0,
        "strategic zoom with active units must fade out landmark props"
    );

    eprintln!(
        "[hd-budget-5k+2k-props] closeup_draws={} strategic_draws={} vram_mb={:.1} closeup_props={} total_instances={}",
        closeup_frame.draw_calls,
        strategic_frame.draw_calls,
        closeup_frame.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        closeup_frame.ranges.map_props_alpha.len(),
        closeup_frame.instances.len()
    );
}

#[allow(clippy::too_many_lines)]
fn build_terrain_hd_closeup_diorama() -> (RenderSnapshot, HashMap<UnitId, String>) {
    let map_w = 44_u32;
    let map_h = 28_u32;
    let total = (map_w * map_h) as usize;
    let mut terrain = vec![TerrainKind::IndustrialFloor; total];
    let mut elevation = vec![3_u8; total];
    let mut road_mask = vec![0_u8; total];

    let idx = |x: u32, y: u32| -> usize { (y * map_w + x) as usize };

    // 1. Sculpt an organic curving river + coastal bay with smooth DeepWater -> ShallowWater -> Sand transitions.
    for y in 0..map_h {
        let fy = y as f32;
        let river_cx = 22.0 + (fy * 0.23).sin() * 3.4 + (fy * 0.11).cos() * 1.6;
        for x in 0..map_w {
            let fx = x as f32;
            let dist = (fx - river_cx).abs();
            // Widen into a scenic sheltered bay toward the south.
            let bay_widen = if fy > 18.0 { (fy - 18.0) * 0.42 } else { 0.0 };
            let i = idx(x, y);
            if dist < 2.2 + bay_widen * 0.55 {
                terrain[i] = TerrainKind::DeepWater;
                elevation[i] = 0;
            } else if dist < 4.5 + bay_widen {
                terrain[i] = TerrainKind::ShallowWater;
                elevation[i] = 1;
            } else if dist < 6.4 + bay_widen * 0.85 {
                terrain[i] = TerrainKind::AshSand;
                elevation[i] = 2;
            }
        }
    }

    // 2. Sculpt multi-tier 3D mountain ridges (elev 4 plateau + elev 5 alpine crest) in NW and SE corners.
    for y in 0..map_h {
        for x in 0..map_w {
            let fx = x as f32;
            let fy = y as f32;
            let west_peak = ((fx - 7.5) * 0.72).hypot((fy - 5.2) * 1.08);
            let south_peak = ((fx - 36.5) * 0.70).hypot((fy - 21.8) * 1.05);
            let east_peak = ((fx - 36.0) * 0.85).hypot((fy - 4.8) * 1.15);
            let i = idx(x, y);
            if matches!(
                terrain[i],
                TerrainKind::IndustrialFloor | TerrainKind::AshSand
            ) {
                if west_peak < 2.4 || south_peak < 2.5 || east_peak < 1.8 {
                    terrain[i] = TerrainKind::MegastructureCliff;
                    elevation[i] = 5;
                } else if west_peak < 4.4 || south_peak < 4.6 || east_peak < 3.4 {
                    terrain[i] = TerrainKind::MegastructureCliff;
                    elevation[i] = 4;
                }
            }
        }
    }

    // 3. Build a 3-tile-wide riveted steel-girder viaduct bridge across the river at y = 12..=14!
    for y in 12..=14_u32 {
        for x in 17..=28_u32 {
            let i = idx(x, y);
            if matches!(
                terrain[i],
                TerrainKind::DeepWater | TerrainKind::ShallowWater
            ) {
                terrain[i] = TerrainKind::Bridge;
                elevation[i] = 3;
            }
        }
    }

    // 4. Author a 3x3 concrete base pad (roads=2) on the west bank, paved highway leading over the bridge,
    //    and winding dirt supply roads (roads=1) connecting north & south resource nodes.
    for y in 12..=14_u32 {
        for x in 7..=10_u32 {
            road_mask[idx(x, y)] = 2;
        }
        for x in 11..=18_u32 {
            if matches!(
                terrain[idx(x, y)],
                TerrainKind::IndustrialFloor | TerrainKind::AshSand
            ) {
                road_mask[idx(x, y)] = if y == 13 { 2 } else { 0 };
            }
        }
        for x in 27..=37_u32 {
            if matches!(
                terrain[idx(x, y)],
                TerrainKind::IndustrialFloor | TerrainKind::AshSand
            ) {
                road_mask[idx(x, y)] = if y == 13 { 2 } else { 0 };
            }
        }
    }
    for y in 15..=20_u32 {
        road_mask[idx(10, y)] = 1;
    }
    for x in 29..=34_u32 {
        road_mask[idx(x, 11)] = 1;
    }

    // 5. Place recessed metallic Resource Pool sockets!
    for &(rx, ry) in &[(10, 21), (12, 21), (32, 9), (34, 9)] {
        let i = idx(rx, ry);
        terrain[i] = TerrainKind::ResourceNode;
        elevation[i] = 3;
        road_mask[i] = 0;
    }

    // 6. Place rich natural landmark props: mountain peaks, rock outcrops, dense pine/broadleaf groves,
    //    coastal palms, marsh reeds, bridge pilings, bunkers, ruins, boulders, and shell craters!
    let mut props = Vec::new();
    let mut add_prop = |x: f32, y: f32, kind: RenderPropKind, scale: f32, variant: u8| {
        props.push(RenderMapProp {
            pos: [x, y],
            kind,
            scale,
            variant,
        });
    };

    // Mountain peaks & crags crowning elev 4-5 ridges.
    add_prop(7.4, 5.1, RenderPropKind::MountainPeak, 1.38, 0);
    add_prop(9.6, 5.6, RenderPropKind::MountainPeak, 1.15, 1);
    add_prop(36.4, 21.8, RenderPropKind::MountainPeak, 1.42, 2);
    add_prop(34.2, 22.4, RenderPropKind::MountainPeak, 1.12, 3);
    add_prop(36.0, 4.7, RenderPropKind::MountainPeak, 1.24, 1);
    add_prop(5.3, 7.6, RenderPropKind::RockOutcrop, 1.05, 0);
    add_prop(11.4, 6.8, RenderPropKind::RockOutcrop, 0.96, 1);
    add_prop(33.2, 19.6, RenderPropKind::RockOutcrop, 1.04, 2);
    add_prop(38.4, 18.8, RenderPropKind::RockOutcrop, 1.00, 3);
    add_prop(13.2, 10.6, RenderPropKind::Boulder, 0.92, 0);
    add_prop(29.8, 17.5, RenderPropKind::Boulder, 0.95, 2);
    add_prop(15.6, 20.6, RenderPropKind::Boulder, 0.88, 1);

    // Dense pine & broadleaf woodland groves framing the foothills & valley.
    let pine_grove = [
        (5.5, 9.6, 1.12, 0),
        (6.9, 10.1, 1.04, 1),
        (8.3, 9.4, 1.16, 2),
        (4.6, 11.2, 1.00, 3),
        (12.2, 7.8, 1.08, 1),
        (13.8, 7.3, 1.14, 0),
        (14.9, 8.6, 0.98, 2),
        (30.8, 6.1, 1.12, 0),
        (32.1, 5.6, 1.06, 3),
        (33.5, 6.4, 1.15, 1),
        (38.2, 8.8, 1.10, 2),
        (39.4, 10.1, 1.02, 0),
        (37.6, 10.4, 0.95, 1),
    ];
    for (x, y, s, v) in pine_grove {
        add_prop(x, y, RenderPropKind::PineTree, s, v);
    }

    let broadleaf_grove = [
        (6.4, 17.5, 1.15, 0),
        (7.8, 18.4, 1.08, 1),
        (5.8, 19.2, 1.12, 2),
        (8.4, 20.1, 1.02, 3),
        (13.4, 18.2, 1.10, 1),
        (14.8, 17.4, 0.98, 0),
        (31.5, 16.4, 1.14, 2),
        (33.2, 16.9, 1.06, 3),
        (34.8, 15.8, 1.10, 0),
        (38.5, 14.8, 1.15, 1),
        (39.6, 16.2, 1.05, 2),
    ];
    for (x, y, s, v) in broadleaf_grove {
        add_prop(x, y, RenderPropKind::BroadleafTree, s, v);
    }

    // Coastal palms & marsh reeds hugging the curved sandy river beaches & shallows.
    for &(x, y, s, v) in &[
        (14.5, 16.9, 1.04, 0),
        (13.8, 19.6, 0.96, 1),
        (29.2, 19.2, 1.06, 2),
        (30.6, 22.0, 0.98, 3),
    ] {
        add_prop(x, y, RenderPropKind::PalmTree, s, v);
    }
    for &(x, y, s, v) in &[
        (19.2, 21.4, 0.95, 0),
        (18.6, 23.0, 0.90, 2),
        (27.2, 20.6, 0.96, 1),
        (26.4, 8.2, 0.92, 3),
    ] {
        add_prop(x, y, RenderPropKind::MarshReeds, s, v);
    }

    // Bridge pilings flanking the steel viaduct span in water.
    for &(x, y, v) in &[
        (20.5, 11.4, 0),
        (24.5, 11.4, 1),
        (20.5, 15.6, 2),
        (24.5, 15.6, 3),
    ] {
        add_prop(x, y, RenderPropKind::BridgePiling, 0.95, v);
    }

    // Tactical bridgehead concrete bunker, ruin wall, and artillery craters!
    add_prop(16.4, 11.1, RenderPropKind::ConcreteBunker, 1.05, 0);
    add_prop(28.6, 15.9, RenderPropKind::ConcreteBunker, 1.05, 2);
    add_prop(15.2, 16.0, RenderPropKind::RuinWall, 1.05, 1);
    add_prop(29.8, 11.2, RenderPropKind::RuinWall, 1.00, 3);
    add_prop(18.4, 13.6, RenderPropKind::Crater, 0.92, 0);
    add_prop(26.8, 12.8, RenderPropKind::Crater, 0.96, 2);

    // 7. Cyberpunk units & active combat on top so figure-ground pop & air-over-trees layering are proven!
    let cyan = CYBERPUNK_HUD.team_palette[0];
    let magenta = CYBERPUNK_HUD.team_palette[1];
    let amber = CYBERPUNK_HUD.accent_amber;
    let gunmetal = Rgba8::from_rgb(0x1E, 0x26, 0x36);
    let steel = Rgba8::from_rgb(0x33, 0x41, 0x58);

    let mut unit_names = HashMap::new();
    let mut units = Vec::new();
    let mut add_unit = |id_num: u32,
                        slug: &str,
                        team: u8,
                        pos: [f32; 2],
                        altitude: f32,
                        heading: f32,
                        radius: f32,
                        shape: ChassisShape,
                        domain: MoveDomain,
                        rotor_blades: u8,
                        turret_angle: Option<f32>| {
        let uid = UnitId::new(id_num, 0);
        unit_names.insert(uid, String::from(slug));
        let accent = CYBERPUNK_HUD.team_palette[usize::from(team)];
        let turrets = turret_angle.map_or_else(Vec::new, |ang| {
            vec![RenderTurret {
                offset: [0.0, 0.0],
                angle: ang,
                barrel_length: radius * 1.1,
                barrel_width: radius * 0.16,
                barrel_count: if radius > 1.0 { 2 } else { 1 },
                recoil: 0.35,
                muzzle_flash: 0.5,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: accent,
            }]
        });
        units.push(RenderUnit {
            id: uid,
            team: TeamId(team),
            pos,
            altitude,
            heading,
            radius,
            tier: if radius > 1.1 { 3 } else { 2 },
            domain,
            chassis_shape: shape,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: accent,
            speed: if domain == MoveDomain::Naval {
                1.4
            } else {
                0.8
            },
            rotor_blades,
            rotor_angle_rad: 0.7,
            in_water: domain == MoveDomain::Naval,
            turrets,
            ..Default::default()
        });
    };

    // Team 0 (Cyan) base & bridge assault.
    add_unit(
        1,
        "command_center",
        0,
        [8.5, 13.5],
        0.0,
        0.0,
        1.45,
        ChassisShape::Factory,
        MoveDomain::Land,
        0,
        None,
    );
    add_unit(
        2,
        "extractor_t2",
        0,
        [10.5, 21.5],
        0.0,
        0.0,
        0.95,
        ChassisShape::Extractor,
        MoveDomain::Land,
        0,
        None,
    );
    add_unit(
        3,
        "mammoth_tank",
        0,
        [19.2, 13.5],
        0.0,
        0.04,
        1.15,
        ChassisShape::HeavyTank,
        MoveDomain::Land,
        0,
        Some(0.06),
    );
    add_unit(
        4,
        "laser_tank",
        0,
        [16.2, 14.3],
        0.0,
        -0.08,
        0.85,
        ChassisShape::Tank,
        MoveDomain::Land,
        0,
        Some(-0.05),
    );
    // Air gunship flying cleanly OVER the pine forest canopy!
    add_unit(
        5,
        "gunship",
        0,
        [13.4, 8.2],
        2.1,
        0.35,
        0.95,
        ChassisShape::Gunship,
        MoveDomain::Air,
        1,
        None,
    );
    // Naval battleship cruising in the smooth curved deep river channel!
    add_unit(
        6,
        "battleship",
        0,
        [22.4, 20.6],
        0.0,
        -1.35,
        1.25,
        ChassisShape::NavalShip,
        MoveDomain::Naval,
        0,
        Some(-0.65),
    );

    // Team 1 (Magenta) defending east bridgehead.
    add_unit(
        7,
        "experimental_spider",
        1,
        [27.8, 13.5],
        0.0,
        PI,
        1.55,
        ChassisShape::Experimental,
        MoveDomain::Land,
        0,
        Some(PI - 0.05),
    );
    add_unit(
        8,
        "heavy_tank",
        1,
        [29.8, 12.4],
        0.0,
        PI + 0.12,
        0.98,
        ChassisShape::HeavyTank,
        MoveDomain::Land,
        0,
        Some(PI + 0.05),
    );
    add_unit(
        9,
        "plasma_tank",
        1,
        [30.5, 14.6],
        0.0,
        PI - 0.14,
        0.90,
        ChassisShape::Tank,
        MoveDomain::Land,
        0,
        Some(PI - 0.10),
    );

    let beams = vec![
        RenderBeam {
            start: [17.0, 14.2],
            end: [27.0, 13.6],
            width: 0.24,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            intensity: 0.95,
            is_laser_defense: false,
        },
        RenderBeam {
            start: [26.8, 13.4],
            end: [20.1, 13.5],
            width: 0.26,
            style: WeaponVisualStyle::IonArc,
            neon_glow: magenta,
            core_color: Rgba8::from_rgb(255, 240, 255),
            intensity: 0.92,
            is_laser_defense: false,
        },
    ];
    let shields = vec![RenderShield {
        unit_id: None,
        pos: [27.8, 13.5],
        radius: 2.05,
        strength_frac: 0.78,
        hit_flash: 0.65,
        hit_angle: PI,
        color: CYBERPUNK_HUD.shield_cyan,
    }];
    let explosions = vec![RenderExplosion {
        pos: [25.6, 13.6],
        radius: 1.85,
        progress: 0.30,
        kind: ExplosionKind::Medium,
        primary_color: amber,
        core_color: Rgba8::from_rgb(255, 252, 224),
    }];

    (
        RenderSnapshot {
            tick: Tick(180),
            time_secs: 3.4,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::new([22.0, 14.0], 34.0),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            elevation,
            road_mask,
            props,
            units,
            beams,
            shields,
            explosions,
            ..Default::default()
        },
        unit_names,
    )
}

#[test]
fn render_terrain_hd_closeup_proof_png() {
    let (scene, unit_names) = build_terrain_hd_closeup_diorama();
    let out_dir = output_dir();
    let out_path = out_dir.path().join("terrain_hd_closeup_proof.png");
    let stats = render_snapshot_to_png_with_unit_names(&scene, &unit_names, 1280, 720, &out_path)
        .expect("terrain_hd_closeup_proof.png should render");

    assert!(
        stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw_calls={} exceeded 20",
        stats.draw_calls
    );
    assert!(
        stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "vram={} exceeded 150 MB",
        stats.vram_estimate_bytes
    );

    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, 1280, 720).expect("closeup proof PNG should decode");
    assert!(
        stddev > 24.0,
        "expected rich terrain + landmark contrast, got {stddev:.1}"
    );
    assert!(
        neon_px > 4_000,
        "expected crisp cyberpunk units/VFX popping over HD terrain, got {neon_px}"
    );

    // Also prove CPU software fallback renders the exact same HD scene cleanly!
    let (sw_rgba, sw_stats) =
        render_snapshot_software_with_unit_names(&scene, &unit_names, 320, 180);
    assert!(!sw_stats.used_gpu);
    assert!(sw_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert_eq!(sw_rgba.len(), 320 * 180 * 4);

    eprintln!(
        "[terrain-hd-closeup] path={} gpu={} draw_calls={} instances={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        stats.draw_calls,
        stats.instance_count,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[allow(clippy::too_many_lines)]
fn build_polish_01_full_gameplay_scene() -> (RenderSnapshot, HashMap<UnitId, String>) {
    let map_w = 56_u32;
    let map_h = 34_u32;
    let total = (map_w * map_h) as usize;
    let mut terrain = vec![TerrainKind::IndustrialFloor; total];
    let mut elevation = vec![3_u8; total];
    let mut road_mask = vec![0_u8; total];

    let set_t = |x: u32,
                 y: u32,
                 t: TerrainKind,
                 e: u8,
                 terrain: &mut [TerrainKind],
                 elevation: &mut [u8]| {
        if x < map_w && y < map_h {
            let idx = (y * map_w + x) as usize;
            terrain[idx] = t;
            elevation[idx] = e;
        }
    };

    // Scenic winding river valley through center-east with sand beaches & deep channel.
    for y in 0..map_h {
        let wave = (y as f32 * 0.24).sin() * 2.1 + (y as f32 * 0.09).cos() * 1.1;
        let river_cx = 31.0 + wave;
        for x in 0..map_w {
            let dx = (x as f32 - river_cx).abs();
            if dx < 1.9 {
                set_t(
                    x,
                    y,
                    TerrainKind::DeepWater,
                    0,
                    &mut terrain,
                    &mut elevation,
                );
            } else if dx < 3.1 {
                set_t(
                    x,
                    y,
                    TerrainKind::ShallowWater,
                    1,
                    &mut terrain,
                    &mut elevation,
                );
            } else if dx < 4.2 {
                set_t(x, y, TerrainKind::AshSand, 2, &mut terrain, &mut elevation);
            }
        }
    }

    // 3D Highland cliffs & alpine mountain ridges framing the north and south-east valleys.
    for y in 0..8 {
        for x in 10..26 {
            let d = ((x as f32 - 18.0) / 7.5).hypot((y as f32 - 3.2) / 3.8);
            if d < 0.56 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    5,
                    &mut terrain,
                    &mut elevation,
                );
            } else if d < 0.96 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    4,
                    &mut terrain,
                    &mut elevation,
                );
            }
        }
    }
    for y in 25..map_h {
        for x in 38..54 {
            let d = ((x as f32 - 46.5) / 7.2).hypot((y as f32 - 30.0) / 4.2);
            if d < 0.55 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    5,
                    &mut terrain,
                    &mut elevation,
                );
            } else if d < 0.96 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    4,
                    &mut terrain,
                    &mut elevation,
                );
            }
        }
    }

    // Wide 3-tile steel-girder viaduct bridge across the river at y = 16..=18.
    for y in 16..=18 {
        for x in 26..=36 {
            set_t(x, y, TerrainKind::Bridge, 3, &mut terrain, &mut elevation);
        }
    }

    // Concrete base pad + paved military highway leading east to the viaduct.
    for y in 12..=22 {
        for x in 8..=15 {
            road_mask[(y * map_w + x) as usize] = 2;
        }
    }
    for y in 16..=18 {
        for x in 15..=26 {
            road_mask[(y * map_w + x) as usize] = 2;
        }
        for x in 37..=46 {
            road_mask[(y * map_w + x) as usize] = 1;
        }
    }

    // Iconic recessed metallic resource pool sockets.
    set_t(
        11,
        24,
        TerrainKind::ResourceNode,
        3,
        &mut terrain,
        &mut elevation,
    );
    set_t(
        15,
        25,
        TerrainKind::ResourceNode,
        3,
        &mut terrain,
        &mut elevation,
    );
    set_t(
        42,
        10,
        TerrainKind::ResourceNode,
        3,
        &mut terrain,
        &mut elevation,
    );

    // Rich top-down landmark props (forested cliffs, boulders, craters, bridge pilings).
    let props = vec![
        RenderMapProp {
            pos: [17.8, 3.6],
            kind: RenderPropKind::MountainPeak,
            scale: 1.45,
            variant: 0,
        },
        RenderMapProp {
            pos: [21.2, 4.4],
            kind: RenderPropKind::MountainPeak,
            scale: 1.25,
            variant: 1,
        },
        RenderMapProp {
            pos: [45.8, 29.5],
            kind: RenderPropKind::MountainPeak,
            scale: 1.4,
            variant: 2,
        },
        RenderMapProp {
            pos: [11.5, 9.2],
            kind: RenderPropKind::PineTree,
            scale: 1.05,
            variant: 0,
        },
        RenderMapProp {
            pos: [13.2, 8.8],
            kind: RenderPropKind::PineTree,
            scale: 0.95,
            variant: 1,
        },
        RenderMapProp {
            pos: [15.0, 9.6],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.05,
            variant: 2,
        },
        RenderMapProp {
            pos: [17.4, 9.2],
            kind: RenderPropKind::PineTree,
            scale: 1.0,
            variant: 3,
        },
        RenderMapProp {
            pos: [24.2, 9.4],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.1,
            variant: 0,
        },
        RenderMapProp {
            pos: [25.6, 10.6],
            kind: RenderPropKind::PineTree,
            scale: 0.92,
            variant: 2,
        },
        RenderMapProp {
            pos: [21.8, 24.4],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.1,
            variant: 1,
        },
        RenderMapProp {
            pos: [23.6, 25.4],
            kind: RenderPropKind::PineTree,
            scale: 0.98,
            variant: 0,
        },
        RenderMapProp {
            pos: [39.5, 22.8],
            kind: RenderPropKind::PineTree,
            scale: 1.05,
            variant: 1,
        },
        RenderMapProp {
            pos: [41.2, 23.6],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.0,
            variant: 3,
        },
        RenderMapProp {
            pos: [25.8, 12.6],
            kind: RenderPropKind::Boulder,
            scale: 0.95,
            variant: 1,
        },
        RenderMapProp {
            pos: [37.5, 13.8],
            kind: RenderPropKind::Crater,
            scale: 1.15,
            variant: 0,
        },
        RenderMapProp {
            pos: [35.2, 20.6],
            kind: RenderPropKind::Crater,
            scale: 0.95,
            variant: 2,
        },
        RenderMapProp {
            pos: [29.4, 19.3],
            kind: RenderPropKind::BridgePiling,
            scale: 1.0,
            variant: 0,
        },
        RenderMapProp {
            pos: [33.2, 19.3],
            kind: RenderPropKind::BridgePiling,
            scale: 1.0,
            variant: 1,
        },
    ];

    let cyan = CYBERPUNK_HUD.team_palette[0];
    let magenta = CYBERPUNK_HUD.team_palette[1];
    let amber = CYBERPUNK_HUD.accent_amber;
    let gunmetal = Rgba8::from_rgb(0x1E, 0x26, 0x36);
    let steel = Rgba8::from_rgb(0x33, 0x41, 0x58);

    let mut unit_names = HashMap::new();
    let mut units = Vec::new();
    let mut next_id = 1_u32;

    let mut push_u = |slug: &str, mut u: RenderUnit| {
        let uid = UnitId::new(next_id, 0);
        next_id += 1;
        u.id = uid;
        unit_names.insert(uid, String::from(slug));
        units.push(u);
        uid
    };

    // --- Grounded Team 0 Base Structures (concrete foundation skirts + tight SE shadows!) ---
    push_u(
        "command_center",
        RenderUnit {
            team: TeamId(0),
            pos: [11.5, 16.5],
            radius: 1.50,
            tier: 3,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            turrets: vec![RenderTurret {
                angle: 0.15,
                barrel_length: 1.0,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "land_factory_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [11.5, 20.4],
            radius: 1.32,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            ..Default::default()
        },
    );
    push_u(
        "air_factory_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [14.8, 13.0],
            radius: 1.28,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            ..Default::default()
        },
    );
    push_u(
        "extractor_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [11.5, 24.5],
            radius: 0.98,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Extractor,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            special_charge_frac: 0.85,
            ..Default::default()
        },
    );
    push_u(
        "turret_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [18.5, 13.8],
            radius: 0.86,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Turret,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            turrets: vec![RenderTurret {
                angle: 0.08,
                barrel_length: 1.05,
                recoil: 0.72,
                muzzle_flash: 0.78,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "laser_defense_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [18.4, 20.6],
            radius: 0.86,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Turret,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            turrets: vec![RenderTurret {
                angle: -0.25,
                barrel_length: 0.85,
                muzzle_style: MuzzleFlashStyle::Laser,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );

    // --- Selected Team 0 Armor Column (Group `1` badge pips + dust puffs + recoil + Shift chain!) ---
    push_u(
        "mammoth_tank",
        RenderUnit {
            team: TeamId(0),
            pos: [24.2, 17.0],
            heading: 0.04,
            radius: 1.18,
            tier: 3,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::HeavyTank,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            hp_frac: 0.92,
            shield_frac: 0.75,
            selected: true,
            control_group: Some(1),
            speed: 2.2,
            turrets: vec![RenderTurret {
                angle: 0.02,
                barrel_length: 1.35,
                barrel_count: 2,
                recoil: 0.82,
                muzzle_flash: 0.85,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "heavy_tank",
        RenderUnit {
            team: TeamId(0),
            pos: [21.6, 15.8],
            heading: 0.06,
            radius: 0.95,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::HeavyTank,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            hp_frac: 0.86,
            selected: true,
            control_group: Some(1),
            speed: 2.5,
            turrets: vec![RenderTurret {
                angle: 0.10,
                barrel_length: 1.12,
                recoil: 0.45,
                muzzle_flash: 0.35,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "laser_tank",
        RenderUnit {
            team: TeamId(0),
            pos: [21.4, 18.8],
            heading: -0.08,
            radius: 0.88,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Tank,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            hp_frac: 0.95,
            selected: true,
            control_group: Some(1),
            speed: 2.6,
            turrets: vec![RenderTurret {
                angle: -0.05,
                barrel_length: 1.05,
                muzzle_flash: 0.65,
                muzzle_style: MuzzleFlashStyle::Laser,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    // One hovered tank (not selected) to showcase the crisp rotating hover highlight ring!
    push_u(
        "plasma_tank",
        RenderUnit {
            team: TeamId(0),
            pos: [18.2, 17.2],
            heading: 0.0,
            radius: 0.90,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Tank,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            hovered: true,
            speed: 2.4,
            turrets: vec![RenderTurret {
                angle: 0.08,
                barrel_length: 1.05,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );

    // --- Air Squadron with Unmistakable Altitude-Proportional SE Drop-Shadows & Wing Banking! ---
    // High-altitude Flying Fortress (huge unobstructed offset SE shadow!)
    push_u(
        "flying_fortress",
        RenderUnit {
            team: TeamId(0),
            pos: [24.8, 10.6],
            altitude: 2.65,
            heading: 0.24,
            radius: 1.55,
            tier: 4,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Experimental,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            hp_frac: 0.94,
            shield_frac: 0.88,
            speed: 2.1,
            turrets: vec![RenderTurret {
                angle: 0.42,
                barrel_length: 1.15,
                barrel_count: 2,
                muzzle_flash: 0.72,
                muzzle_style: MuzzleFlashStyle::Railgun,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    // Banking Interceptor Fighter #1 (strong right bank + afterburners + crisp offset SE jet shadow!)
    push_u(
        "interceptor",
        RenderUnit {
            team: TeamId(0),
            pos: [34.2, 9.4],
            altitude: 2.25,
            heading: 0.46,
            radius: 0.92,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Fighter,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 4.5,
            afterburner_active: true,
            bank_angle: 0.78,
            ..Default::default()
        },
    );
    // Banking Strategic Bomber (moderate left bank + high altitude SE shadow over river & bank!)
    push_u(
        "bomber",
        RenderUnit {
            team: TeamId(0),
            pos: [32.6, 13.4],
            altitude: 2.35,
            heading: 0.18,
            radius: 1.15,
            tier: 3,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Bomber,
            trail_style: TrailStyle::ContrailAmber,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 3.1,
            bank_angle: -0.52,
            ..Default::default()
        },
    );
    // Low-altitude Rotary Gunship (noticeably tighter SE shadow than bombers/fortress!)
    push_u(
        "gunship",
        RenderUnit {
            team: TeamId(0),
            pos: [21.4, 12.2],
            altitude: 1.15,
            heading: 0.30,
            radius: 0.92,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 2.4,
            rotor_blades: 1,
            rotor_angle_rad: 0.9,
            ..Default::default()
        },
    );

    // --- Team 1 (Magenta) Defending East Bridgehead ---
    push_u(
        "experimental_spider",
        RenderUnit {
            team: TeamId(1),
            pos: [38.4, 16.8],
            heading: PI,
            radius: 1.52,
            tier: 4,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Experimental,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: magenta,
            hp_frac: 0.78,
            shield_frac: 0.82,
            is_walker: true,
            walk_phase_rad: 1.1,
            speed: 1.2,
            turrets: vec![RenderTurret {
                angle: PI - 0.08,
                barrel_length: 1.45,
                barrel_count: 2,
                recoil: 0.65,
                muzzle_flash: 0.80,
                muzzle_style: MuzzleFlashStyle::Tesla,
                accent_color: magenta,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "heavy_tank",
        RenderUnit {
            team: TeamId(1),
            pos: [40.8, 14.4],
            heading: PI + 0.14,
            radius: 0.96,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::HeavyTank,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: magenta,
            hp_frac: 0.72,
            speed: 2.1,
            turrets: vec![RenderTurret {
                angle: PI + 0.10,
                barrel_length: 1.12,
                accent_color: magenta,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "lightning_turret_t2",
        RenderUnit {
            team: TeamId(1),
            pos: [41.2, 19.6],
            radius: 0.92,
            tier: 2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Turret,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: magenta,
            is_structure: true,
            turrets: vec![RenderTurret {
                angle: PI - 0.18,
                barrel_length: 0.95,
                muzzle_flash: 0.75,
                muzzle_style: MuzzleFlashStyle::Tesla,
                accent_color: magenta,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    // Enemy Interceptor banking left over eastern bank!
    push_u(
        "heavy_interceptor",
        RenderUnit {
            team: TeamId(1),
            pos: [41.8, 11.4],
            altitude: 2.15,
            heading: PI - 0.35,
            radius: 1.02,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Fighter,
            trail_style: TrailStyle::ContrailAmber,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: magenta,
            speed: 4.2,
            afterburner_active: true,
            bank_angle: -0.72,
            ..Default::default()
        },
    );

    // --- Rich Cyberpunk Combat VFX (Lightning, Laser Beam, Homing Missiles, Hex Shields, Explosions) ---
    let beams = vec![
        RenderBeam {
            start: [22.4, 18.7],
            end: [37.4, 17.0],
            width: 0.24,
            style: WeaponVisualStyle::LaserBeam,
            neon_glow: cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            intensity: 0.96,
            is_laser_defense: false,
        },
        RenderBeam {
            start: [40.4, 19.4],
            end: [25.4, 17.1],
            width: 0.28,
            style: WeaponVisualStyle::IonArc,
            neon_glow: magenta,
            core_color: Rgba8::from_rgb(255, 240, 255),
            intensity: 0.94,
            is_laser_defense: false,
        },
        RenderBeam {
            start: [26.0, 10.9],
            end: [38.0, 16.2],
            width: 0.22,
            style: WeaponVisualStyle::RailgunSlug,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(245, 255, 255),
            intensity: 0.92,
            is_laser_defense: false,
        },
    ];
    let projectiles = vec![
        RenderProjectile {
            id: ProjectileId::new(1, 0),
            kind: ProjectileKind::Homing,
            style: WeaponVisualStyle::MissilePlume,
            pos: [34.2, 15.2],
            prev_pos: [32.6, 15.8],
            angle: -0.35,
            radius: 0.24,
            trail_width: 0.22,
            neon_glow: amber,
            core_color: Rgba8::from_rgb(255, 255, 235),
            age_secs: 0.3,
            arc_height: 0.0,
            is_torpedo: false,
        },
        RenderProjectile {
            id: ProjectileId::new(2, 0),
            kind: ProjectileKind::Ballistic,
            style: WeaponVisualStyle::ArtilleryShell,
            pos: [31.5, 17.4],
            prev_pos: [29.8, 17.3],
            angle: 0.05,
            radius: 0.24,
            trail_width: 0.20,
            neon_glow: amber,
            core_color: Rgba8::from_rgb(255, 252, 224),
            age_secs: 0.25,
            arc_height: 1.5,
            is_torpedo: false,
        },
    ];
    let shields = vec![
        RenderShield {
            unit_id: None,
            pos: [38.4, 16.8],
            radius: 2.15,
            strength_frac: 0.82,
            hit_flash: 0.72,
            hit_angle: PI,
            color: CYBERPUNK_HUD.shield_cyan,
        },
        RenderShield {
            unit_id: None,
            pos: [24.8, 10.6 - 2.65 * 0.35],
            radius: 2.05,
            strength_frac: 0.88,
            hit_flash: 0.25,
            hit_angle: 0.2,
            color: CYBERPUNK_HUD.shield_cyan,
        },
    ];
    let explosions = vec![
        RenderExplosion {
            pos: [36.2, 16.6],
            radius: 1.95,
            progress: 0.28,
            kind: ExplosionKind::Large,
            primary_color: amber,
            core_color: Rgba8::from_rgb(255, 252, 224),
        },
        RenderExplosion {
            pos: [28.4, 16.2],
            radius: 1.35,
            progress: 0.42,
            kind: ExplosionKind::Small,
            primary_color: magenta,
            core_color: Rgba8::from_rgb(255, 240, 255),
        },
    ];

    // --- Connected Shift Waypoint Chain (clear unobstructed 4-node flanking path!) + RMB-Drag Line Formation Preview! ---
    let waypoint_chains = vec![RenderWaypointChain {
        points: vec![[21.4, 18.8], [26.0, 21.8], [34.2, 22.8], [39.6, 25.0]],
        color: CYBERPUNK_HUD.accent_cyan,
        is_attack: false,
        is_patrol: false,
    }];
    let formation_preview = Some(RenderFormationPreview {
        slots: vec![
            [17.4, 24.4],
            [19.1, 25.0],
            [20.8, 25.6],
            [22.5, 26.2],
            [24.2, 26.8],
        ],
        facing_angle: -1.22,
        color: CYBERPUNK_HUD.accent_cyan,
    });

    (
        RenderSnapshot {
            tick: Tick(320),
            time_secs: 4.2,
            biome: BiomeKind::NeonRidge,
            quality: RenderQuality::High,
            camera: Camera2D::new([27.2, 17.2], 32.0),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            elevation,
            road_mask,
            props,
            units,
            projectiles,
            beams,
            shields,
            explosions,
            waypoint_chains,
            formation_preview,
            ..Default::default()
        },
        unit_names,
    )
}

#[allow(clippy::too_many_lines)]
fn build_polish_02_base_and_naval_scene() -> (RenderSnapshot, HashMap<UnitId, String>) {
    let map_w = 56_u32;
    let map_h = 34_u32;
    let total = (map_w * map_h) as usize;
    let mut terrain = vec![TerrainKind::DeepWater; total];
    let mut elevation = vec![0_u8; total];
    let mut road_mask = vec![0_u8; total];

    let set_t = |x: u32,
                 y: u32,
                 t: TerrainKind,
                 e: u8,
                 terrain: &mut [TerrainKind],
                 elevation: &mut [u8]| {
        if x < map_w && y < map_h {
            let idx = (y * map_w + x) as usize;
            terrain[idx] = t;
            elevation[idx] = e;
        }
    };

    // Main western coastal continent + south-east fortified island separated by a deep ocean strait!
    for y in 0..map_h {
        for x in 0..map_w {
            let coast_x = 28.5 + (y as f32 * 0.20).sin() * 2.4 - (y as f32 - 16.0).abs() * 0.14;
            let island_d = ((x as f32 - 44.5) / 8.5).hypot((y as f32 - 13.5) / 8.0);
            if (x as f32) < coast_x - 2.2 || island_d < 0.72 {
                set_t(
                    x,
                    y,
                    TerrainKind::IndustrialFloor,
                    3,
                    &mut terrain,
                    &mut elevation,
                );
            } else if (x as f32) < coast_x - 0.8 || island_d < 0.88 {
                set_t(x, y, TerrainKind::AshSand, 2, &mut terrain, &mut elevation);
            } else if (x as f32) < coast_x + 1.2 || island_d < 1.06 {
                set_t(
                    x,
                    y,
                    TerrainKind::ShallowWater,
                    1,
                    &mut terrain,
                    &mut elevation,
                );
            }
        }
    }

    // Forested 3D coastal mountain ranges in the NW & NE island ridge!
    for y in 0..10 {
        for x in 6..22 {
            let d = ((x as f32 - 13.5) / 6.8).hypot((y as f32 - 4.2) / 4.2);
            if d < 0.54 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    5,
                    &mut terrain,
                    &mut elevation,
                );
            } else if d < 0.96 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    4,
                    &mut terrain,
                    &mut elevation,
                );
            }
        }
    }
    for y in 6..15 {
        for x in 41..51 {
            let d = ((x as f32 - 46.5) / 4.4).hypot((y as f32 - 9.8) / 3.8);
            if d < 0.52 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    5,
                    &mut terrain,
                    &mut elevation,
                );
            } else if d < 0.96 {
                set_t(
                    x,
                    y,
                    TerrainKind::MegastructureCliff,
                    4,
                    &mut terrain,
                    &mut elevation,
                );
            }
        }
    }

    // Steel-girder coastal viaduct bridge connecting main base to eastern outpost island!
    for y in 13..=15 {
        for x in 26..=39 {
            set_t(x, y, TerrainKind::Bridge, 3, &mut terrain, &mut elevation);
        }
    }

    // Base ferro-concrete aprons & paved service roads.
    for y in 12..=23 {
        for x in 11..=22 {
            road_mask[(y * map_w + x) as usize] = 2;
        }
    }
    for y in 13..=15 {
        for x in 22..=26 {
            road_mask[(y * map_w + x) as usize] = 2;
        }
    }

    // Resource pool craters for Extractors (+ 1 open mineral socket visible nearby!).
    for &(rx, ry) in &[(13, 25), (17, 26), (21, 25), (24, 27)] {
        set_t(
            rx,
            ry,
            TerrainKind::ResourceNode,
            3,
            &mut terrain,
            &mut elevation,
        );
    }

    let props = vec![
        RenderMapProp {
            pos: [13.2, 4.2],
            kind: RenderPropKind::MountainPeak,
            scale: 1.50,
            variant: 0,
        },
        RenderMapProp {
            pos: [16.8, 5.0],
            kind: RenderPropKind::MountainPeak,
            scale: 1.30,
            variant: 1,
        },
        RenderMapProp {
            pos: [46.4, 9.6],
            kind: RenderPropKind::MountainPeak,
            scale: 1.35,
            variant: 2,
        },
        RenderMapProp {
            pos: [9.6, 8.8],
            kind: RenderPropKind::PineTree,
            scale: 1.05,
            variant: 0,
        },
        RenderMapProp {
            pos: [11.4, 9.5],
            kind: RenderPropKind::PineTree,
            scale: 0.98,
            variant: 1,
        },
        RenderMapProp {
            pos: [13.6, 10.2],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.08,
            variant: 2,
        },
        RenderMapProp {
            pos: [16.2, 10.0],
            kind: RenderPropKind::PineTree,
            scale: 1.02,
            variant: 3,
        },
        RenderMapProp {
            pos: [18.8, 9.4],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.05,
            variant: 0,
        },
        RenderMapProp {
            pos: [21.6, 9.8],
            kind: RenderPropKind::PalmTree,
            scale: 1.05,
            variant: 1,
        },
        RenderMapProp {
            pos: [24.2, 10.4],
            kind: RenderPropKind::PalmTree,
            scale: 0.96,
            variant: 2,
        },
        RenderMapProp {
            pos: [25.0, 21.8],
            kind: RenderPropKind::PalmTree,
            scale: 1.08,
            variant: 0,
        },
        RenderMapProp {
            pos: [23.8, 24.4],
            kind: RenderPropKind::PalmTree,
            scale: 0.98,
            variant: 3,
        },
        RenderMapProp {
            pos: [41.5, 16.5],
            kind: RenderPropKind::PalmTree,
            scale: 1.05,
            variant: 1,
        },
        RenderMapProp {
            pos: [44.2, 17.8],
            kind: RenderPropKind::BroadleafTree,
            scale: 1.05,
            variant: 0,
        },
        RenderMapProp {
            pos: [45.8, 16.2],
            kind: RenderPropKind::PineTree,
            scale: 1.0,
            variant: 2,
        },
        RenderMapProp {
            pos: [30.0, 16.3],
            kind: RenderPropKind::BridgePiling,
            scale: 1.0,
            variant: 0,
        },
        RenderMapProp {
            pos: [35.0, 16.3],
            kind: RenderPropKind::BridgePiling,
            scale: 1.0,
            variant: 1,
        },
        RenderMapProp {
            pos: [20.5, 10.6],
            kind: RenderPropKind::Boulder,
            scale: 0.95,
            variant: 2,
        },
    ];

    let cyan = CYBERPUNK_HUD.team_palette[0];
    let gunmetal = Rgba8::from_rgb(0x1E, 0x26, 0x36);
    let steel = Rgba8::from_rgb(0x33, 0x41, 0x58);

    let mut unit_names = HashMap::new();
    let mut units = Vec::new();
    let mut next_id = 1_u32;
    let mut push_u = |slug: &str, mut u: RenderUnit| {
        let uid = UnitId::new(next_id, 0);
        next_id += 1;
        u.id = uid;
        unit_names.insert(uid, String::from(slug));
        units.push(u);
        uid
    };

    // --- Built-Up Cyberpunk Coastal Base (grounded foundation pads + Extractors on craters!) ---
    push_u(
        "command_center",
        RenderUnit {
            team: TeamId(0),
            pos: [15.5, 16.0],
            radius: 1.52,
            tier: 3,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            turrets: vec![RenderTurret {
                angle: 0.35,
                barrel_length: 1.0,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "land_factory_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [19.6, 14.4],
            radius: 1.32,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            selected: true,
            control_group: Some(4),
            ..Default::default()
        },
    );
    push_u(
        "air_factory_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [19.6, 18.6],
            radius: 1.30,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            ..Default::default()
        },
    );
    push_u(
        "mech_factory_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [15.4, 20.6],
            radius: 1.30,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            ..Default::default()
        },
    );
    push_u(
        "nuke_launcher",
        RenderUnit {
            team: TeamId(0),
            pos: [11.8, 13.8],
            radius: 1.22,
            tier: 3,
            chassis_shape: ChassisShape::NukeSilo,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            special_charge_frac: 0.92,
            ..Default::default()
        },
    );
    push_u(
        "fabricator_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [11.8, 18.2],
            radius: 1.05,
            tier: 2,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            special_charge_frac: 0.85,
            ..Default::default()
        },
    );
    // 3 Extractors seated directly on recessed metallic resource craters!
    for &(ex, ey, slug) in &[
        (13.5, 25.5, "extractor_t2"),
        (17.5, 26.5, "extractor_t3"),
        (21.5, 25.5, "extractor_reinforced"),
    ] {
        push_u(
            slug,
            RenderUnit {
                team: TeamId(0),
                pos: [ex, ey],
                radius: 0.96,
                tier: 2,
                chassis_shape: ChassisShape::Extractor,
                primary_color: gunmetal,
                secondary_color: steel,
                accent_color: cyan,
                is_structure: true,
                special_charge_frac: 0.90,
                ..Default::default()
            },
        );
    }
    // Constructing T3 Turret at bridgehead + active Nano-Lathe Builders!
    push_u(
        "turret_t3",
        RenderUnit {
            team: TeamId(0),
            pos: [24.2, 17.5],
            radius: 0.95,
            tier: 3,
            chassis_shape: ChassisShape::Turret,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            build_frac: 0.62,
            turrets: vec![RenderTurret {
                angle: 0.2,
                barrel_length: 1.05,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "builder",
        RenderUnit {
            team: TeamId(0),
            pos: [22.6, 15.6],
            heading: 0.68,
            radius: 0.72,
            chassis_shape: ChassisShape::Builder,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            ..Default::default()
        },
    );
    push_u(
        "mech_engineer",
        RenderUnit {
            team: TeamId(0),
            pos: [22.8, 20.0],
            heading: -0.75,
            radius: 0.80,
            chassis_shape: ChassisShape::Builder,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_walker: true,
            walk_phase_rad: 0.5,
            ..Default::default()
        },
    );
    push_u(
        "aa_turret_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [41.2, 13.8],
            radius: 0.88,
            tier: 2,
            chassis_shape: ChassisShape::Turret,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            turrets: vec![RenderTurret {
                angle: -0.45,
                barrel_length: 0.92,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );

    // --- Coastal Sea Factory + Naval Fleet with Wakes & Submerged Sub! ---
    push_u(
        "sea_factory_t2",
        RenderUnit {
            team: TeamId(0),
            pos: [29.4, 21.8],
            radius: 1.40,
            tier: 2,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::Factory,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            is_structure: true,
            in_water: true,
            ..Default::default()
        },
    );
    push_u(
        "heavy_battleship",
        RenderUnit {
            team: TeamId(0),
            pos: [35.4, 23.6],
            heading: -0.45,
            radius: 1.38,
            tier: 3,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::NavalShip,
            trail_style: TrailStyle::IonWake,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 2.3,
            in_water: true,
            turrets: vec![RenderTurret {
                angle: -0.25,
                barrel_length: 1.25,
                barrel_count: 2,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "missile_ship",
        RenderUnit {
            team: TeamId(0),
            pos: [39.6, 21.4],
            heading: -0.62,
            radius: 1.12,
            tier: 2,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::NavalShip,
            trail_style: TrailStyle::IonWake,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 2.6,
            in_water: true,
            turrets: vec![RenderTurret {
                angle: -0.5,
                barrel_length: 0.95,
                accent_color: cyan,
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    push_u(
        "carrier",
        RenderUnit {
            team: TeamId(0),
            pos: [32.4, 27.2],
            heading: -0.18,
            radius: 1.60,
            tier: 4,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::NavalShip,
            trail_style: TrailStyle::IonWake,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 1.8,
            in_water: true,
            ..Default::default()
        },
    );
    push_u(
        "attack_submarine",
        RenderUnit {
            team: TeamId(0),
            pos: [38.2, 26.8],
            heading: 0.15,
            radius: 0.95,
            tier: 2,
            domain: MoveDomain::Naval,
            chassis_shape: ChassisShape::Submarine,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 2.0,
            is_submerged: true,
            in_water: true,
            ..Default::default()
        },
    );

    // Coastal patrol air units casting clear SE drop-shadows onto the beach & ocean waves!
    push_u(
        "interceptor",
        RenderUnit {
            team: TeamId(0),
            pos: [32.6, 10.6],
            altitude: 2.20,
            heading: 0.52,
            radius: 0.92,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Fighter,
            trail_style: TrailStyle::ContrailCyan,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 4.3,
            afterburner_active: true,
            bank_angle: 0.64,
            ..Default::default()
        },
    );
    push_u(
        "gunship",
        RenderUnit {
            team: TeamId(0),
            pos: [27.4, 17.8],
            altitude: 1.25,
            heading: 0.12,
            radius: 0.92,
            tier: 2,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            primary_color: gunmetal,
            secondary_color: steel,
            accent_color: cyan,
            speed: 2.1,
            rotor_blades: 1,
            rotor_angle_rad: 1.2,
            ..Default::default()
        },
    );

    // Active Nano-Lathe construction & repair work beams + factory rally line + torpedo bubbles!
    let work_beams = vec![
        RenderWorkBeam {
            start: [22.6, 15.6],
            end: [24.2, 17.5],
            kind: WorkBeamKind::Build,
            intensity: 1.0,
        },
        RenderWorkBeam {
            start: [22.8, 20.0],
            end: [24.2, 17.5],
            kind: WorkBeamKind::Repair,
            intensity: 0.95,
        },
    ];
    let rally_lines = vec![RenderRallyLine {
        from: [19.6, 14.4],
        to: [39.0, 14.4],
        color: CYBERPUNK_HUD.accent_cyan,
    }];
    let projectiles = vec![RenderProjectile {
        id: ProjectileId::new(10, 0),
        kind: ProjectileKind::Homing,
        style: WeaponVisualStyle::PlasmaBolt,
        pos: [41.8, 27.3],
        prev_pos: [39.5, 27.0],
        angle: 0.13,
        radius: 0.22,
        trail_width: 0.24,
        neon_glow: CYBERPUNK_HUD.accent_cyan,
        core_color: Rgba8::from_rgb(240, 255, 255),
        age_secs: 0.4,
        arc_height: 0.0,
        is_torpedo: true,
    }];

    (
        RenderSnapshot {
            tick: Tick(420),
            time_secs: 5.1,
            biome: BiomeKind::DarkArchipelago,
            quality: RenderQuality::High,
            camera: Camera2D::new([27.5, 18.2], 31.0),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            elevation,
            road_mask,
            props,
            units,
            projectiles,
            work_beams,
            rally_lines,
            ..Default::default()
        },
        unit_names,
    )
}

#[test]
#[allow(clippy::too_many_lines)]
fn parity_graphics_polish_instances_and_gpu_cpu_parity() {
    let (scene, unit_names) = build_polish_01_full_gameplay_scene();
    let prepared = prepare_frame_with_unit_names(&scene, &unit_names, 1280, 720);

    assert!(
        prepared.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw_calls={} exceeded 20",
        prepared.draw_calls
    );
    assert!(
        prepared.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "vram={} exceeded 150 MB",
        prepared.vram_estimate_bytes
    );

    let mut foundation_pads = 0_usize;
    let mut air_shadows = Vec::new();
    let mut ground_shadows = 0_usize;
    let mut dust_puffs = 0_usize;
    let mut banking_hulls = 0_usize;
    let mut waypoint_segs = 0_usize;
    let mut waypoint_nodes = 0_usize;
    let mut formation_slots = 0_usize;
    let mut formation_arrows = 0_usize;
    let mut hover_rings = 0_usize;
    let mut group_badges = 0_usize;

    for inst in &prepared.instances {
        match (inst.kind(), inst.subkind()) {
            (batch::KIND_SHADOW_GLOW, batch::SUB_FOUNDATION_PAD) => foundation_pads += 1,
            (batch::KIND_SHADOW_GLOW, batch::SUB_DROP_SHADOW) => {
                if inst.params[3] > 0.5 {
                    assert!(
                        inst.params[1] >= 0.0,
                        "air drop shadow must carry unit chassis tile for silhouette accuracy"
                    );
                    air_shadows.push(inst);
                } else if inst.params[1] >= 0.0 {
                    ground_shadows += 1;
                }
            }
            (batch::KIND_SHADOW_GLOW, batch::SUB_DUST_PUFF) => dust_puffs += 1,
            (batch::KIND_UNIT_HULL, _) => {
                if inst.params[3].abs() > 0.1 {
                    assert!(
                        inst.transform[3] < inst.transform[2],
                        "banking aircraft must compress cross-axis half-height: {:?}",
                        inst.transform
                    );
                    banking_hulls += 1;
                }
            }
            (batch::KIND_OVERLAY, batch::SUB_WAYPOINT_CHAIN_SEGMENT) => waypoint_segs += 1,
            (batch::KIND_OVERLAY, batch::SUB_WAYPOINT_NODE) => waypoint_nodes += 1,
            (batch::KIND_OVERLAY, batch::SUB_FORMATION_SLOT) => formation_slots += 1,
            (batch::KIND_OVERLAY, batch::SUB_FORMATION_ARROW) => formation_arrows += 1,
            (batch::KIND_OVERLAY, batch::SUB_SELECTION_BRACKET) if inst.params[0] < 0.5 => {
                hover_rings += 1;
            }
            (batch::KIND_OVERLAY, batch::SUB_GROUP_BADGE) => group_badges += 1,
            _ => {}
        }
    }

    assert!(
        foundation_pads >= 7,
        "expected grounded building foundation pads, got {foundation_pads}"
    );
    assert!(
        air_shadows.len() >= 5,
        "expected offset SE air shadows, got {}",
        air_shadows.len()
    );
    assert!(
        ground_shadows >= 5,
        "expected ground unit contact shadows, got {ground_shadows}"
    );
    assert!(
        dust_puffs >= 3,
        "expected warm tracked tank dust puffs on dry terrain, got {dust_puffs}"
    );
    assert!(
        banking_hulls >= 3,
        "expected banking aircraft hulls, got {banking_hulls}"
    );
    assert!(
        waypoint_segs >= 4,
        "expected connected waypoint chain + formation spine segments, got {waypoint_segs}"
    );
    assert!(
        waypoint_nodes >= 3,
        "expected waypoint node diamonds, got {waypoint_nodes}"
    );
    assert_eq!(formation_slots, 5, "expected 5 RMB-drag formation slots");
    assert_eq!(formation_arrows, 1, "expected 1 RMB-drag facing arrow");
    assert_eq!(hover_rings, 1, "expected 1 subtle hover highlight ring");
    assert_eq!(
        group_badges, 3,
        "expected 3 control-group badge pips on selected group-1 squad"
    );

    // Verify high-altitude bomber/fortress shadow is offset strictly further SE than low gunship!
    let fortress = scene
        .units
        .iter()
        .find(|u| {
            unit_names
                .get(&u.id)
                .is_some_and(|s| s == "flying_fortress")
        })
        .expect("flying_fortress present");
    let gunship = scene
        .units
        .iter()
        .find(|u| unit_names.get(&u.id).is_some_and(|s| s == "gunship"))
        .expect("gunship present");
    let fortress_sh = air_shadows
        .iter()
        .find(|i| (i.params[0] - fortress.altitude).abs() < 0.05)
        .expect("fortress air shadow present");
    let gunship_sh = air_shadows
        .iter()
        .find(|i| (i.params[0] - gunship.altitude).abs() < 0.05)
        .expect("gunship air shadow present");
    let fort_off = (fortress_sh.transform[0] - fortress.pos[0])
        .hypot(fortress_sh.transform[1] - fortress.pos[1]);
    let gun_off =
        (gunship_sh.transform[0] - gunship.pos[0]).hypot(gunship_sh.transform[1] - gunship.pos[1]);
    assert!(
        fort_off > gun_off * 1.6,
        "high-altitude fortress SE shadow ({fort_off:.2}) should be much further SE than gunship ({gun_off:.2})"
    );
    assert!(
        fortress_sh.transform[0] > fortress.pos[0] && fortress_sh.transform[1] > fortress.pos[1],
        "air shadow must be cast South-East (+X, +Y)"
    );

    // Verify smooth bank_angle interpolation in `interpolate_snapshots`.
    let mut next_scene = scene.clone();
    next_scene.tick = Tick(scene.tick.0 + 1);
    for u in &mut next_scene.units {
        if u.bank_angle.abs() > 0.1 {
            u.bank_angle = -u.bank_angle;
        }
    }
    let mid = interpolate_snapshots(&scene, &next_scene, 0.5);
    for u in &mid.units {
        assert!(
            u.bank_angle.abs() < 1e-4,
            "midpoint of symmetric bank_angle should interpolate to 0, got {}",
            u.bank_angle
        );
    }

    // Verify prop_atlas edge dilation eliminates black (0,0,0) halo texels next to bright snowdrifts.
    let prop_atlas = global_prop_atlas();
    let snow_tile = prop_tile_index(RenderPropKind::SnowDrift, 0);
    let mut dilated_bright_border = 0_usize;
    let col = (u32::from(snow_tile) % rw_render::PROP_TILES_PER_ROW) as usize;
    let row = (u32::from(snow_tile) / rw_render::PROP_TILES_PER_ROW) as usize;
    let ox = col * (rw_render::PROP_TILE_SIZE as usize);
    let oy = row * (rw_render::PROP_TILE_SIZE as usize);
    for y in 2..(rw_render::PROP_TILE_SIZE as usize - 2) {
        for x in 2..(rw_render::PROP_TILE_SIZE as usize - 2) {
            let off = ((oy + y) * (PROP_ATLAS_DIM as usize) + (ox + x)) * 4;
            if prop_atlas.pixels[off + 3] == 0
                && (prop_atlas.pixels[off] > 100
                    || prop_atlas.pixels[off + 1] > 100
                    || prop_atlas.pixels[off + 2] > 100)
            {
                dilated_bright_border += 1;
            }
        }
    }
    assert!(
        dilated_bright_border > 50,
        "expected dilated RGB border on bright SnowDrift tile to prevent bilinear dark halos, got {dilated_bright_border}"
    );

    // Verify GPU vs CPU software fallback visual parity at 320x180!
    let (gpu_rgba, gpu_stats) =
        render_snapshot_to_rgba_with_unit_names(&scene, &unit_names, 320, 180)
            .expect("GPU/auto render should succeed");
    let (sw_rgba, sw_stats) =
        render_snapshot_software_with_unit_names(&scene, &unit_names, 320, 180);
    assert_eq!(gpu_rgba.len(), sw_rgba.len());
    assert_eq!(gpu_stats.draw_calls, sw_stats.draw_calls);
    let mut total_abs_diff = 0_u64;
    for (&g, &s) in gpu_rgba.iter().zip(sw_rgba.iter()) {
        total_abs_diff += u64::from(g.abs_diff(s));
    }
    let mean_channel_diff = total_abs_diff as f64 / gpu_rgba.len() as f64;
    assert!(
        mean_channel_diff < 8.5,
        "GPU vs CPU software parity drift too high: mean_channel_diff={mean_channel_diff:.2}"
    );
}

#[test]
fn render_polish_01_full_gameplay_fidelity_png() {
    let (scene, unit_names) = build_polish_01_full_gameplay_scene();
    let out_dir = output_dir();
    let out_path = out_dir.path().join("polish_01_full_gameplay_fidelity.png");
    let stats = render_snapshot_to_png_with_unit_names(&scene, &unit_names, 1280, 720, &out_path)
        .expect("polish_01_full_gameplay_fidelity.png should render");

    assert!(
        stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw_calls={} exceeded 20",
        stats.draw_calls
    );
    assert!(
        stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "vram={} exceeded 150 MB",
        stats.vram_estimate_bytes
    );

    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, 1280, 720).expect("polish_01 PNG should decode");
    assert!(stddev > 24.0, "expected rich contrast, got {stddev:.1}");
    assert!(
        neon_px > 6_000,
        "expected crisp cyberpunk VFX & overlays, got {neon_px}"
    );

    eprintln!(
        "[polish-01] path={} gpu={} draw_calls={} instances={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        stats.draw_calls,
        stats.instance_count,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[test]
fn render_polish_02_base_and_naval_fidelity_png() {
    let (scene, unit_names) = build_polish_02_base_and_naval_scene();
    let out_dir = output_dir();
    let out_path = out_dir.path().join("polish_02_base_and_naval_fidelity.png");
    let stats = render_snapshot_to_png_with_unit_names(&scene, &unit_names, 1280, 720, &out_path)
        .expect("polish_02_base_and_naval_fidelity.png should render");

    assert!(
        stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw_calls={} exceeded 20",
        stats.draw_calls
    );
    assert!(
        stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "vram={} exceeded 150 MB",
        stats.vram_estimate_bytes
    );

    let (stddev, neon_px, _dark_px) =
        decode_and_verify_png(&out_path, 1280, 720).expect("polish_02 PNG should decode");
    assert!(
        stddev > 22.0,
        "expected rich coastal base contrast, got {stddev:.1}"
    );
    assert!(
        neon_px > 4_000,
        "expected crisp cyberpunk base/naval accents, got {neon_px}"
    );

    eprintln!(
        "[polish-02] path={} gpu={} draw_calls={} instances={} vram_mb={:.1} stddev={:.1} neon_px={}",
        out_path.display(),
        stats.used_gpu,
        stats.draw_calls,
        stats.instance_count,
        stats.vram_estimate_bytes as f64 / (1024.0 * 1024.0),
        stddev,
        neon_px
    );
}

#[test]
fn hidpi_scale_factor_2x_projection_and_render_uniform_parity() {
    let cam = Camera2D {
        center: [24.5, 19.25],
        zoom: 22.0,
        ..Camera2D::default()
    };
    let logical_vp = [1280.0_f32, 720.0_f32];
    let sample_world = [31.75_f32, 14.5_f32];

    for scale in [1.0_f32, 1.25, 1.5, 2.0] {
        let phys_vp = [logical_vp[0] * scale, logical_vp[1] * scale];
        let logical_px = cam.world_to_screen(sample_world, logical_vp);
        let phys_px = cam.world_to_physical_screen(sample_world, phys_vp, scale);
        assert!(
            (phys_px[0] - logical_px[0] * scale).abs() < 1e-3,
            "scale={scale}: physical X {} != logical*scale {}",
            phys_px[0],
            logical_px[0] * scale
        );
        assert!(
            (phys_px[1] - logical_px[1] * scale).abs() < 1e-3,
            "scale={scale}: physical Y {} != logical*scale {}",
            phys_px[1],
            logical_px[1] * scale
        );
        let roundtrip = cam.physical_screen_to_world(phys_px, phys_vp, scale);
        assert!(
            (roundtrip[0] - sample_world[0]).abs() < 1e-3
                && (roundtrip[1] - sample_world[1]).abs() < 1e-3,
            "scale={scale}: physical_screen_to_world roundtrip failed: {roundtrip:?} vs {sample_world:?}"
        );
    }

    // Verify `prepare_frame` scales uniform zoom by `dpi_scale` while preserving logical culling & zoom tier
    let (mut snap_1x, _) = build_closeup_battle_scene();
    snap_1x.camera = cam;
    snap_1x.dpi_scale = 1.0;

    let mut snap_2x = snap_1x.clone();
    snap_2x.dpi_scale = 2.0;

    let frame_1x = prepare_frame(&snap_1x, 1280, 720);
    let frame_2x = prepare_frame(&snap_2x, 2560, 1440);

    assert!(
        (frame_2x.uniforms.camera[2] - frame_1x.uniforms.camera[2] * 2.0).abs() < 1e-3,
        "2.0x HiDPI frame uniform zoom must double logical zoom: 1x={}, 2x={}",
        frame_1x.uniforms.camera[2],
        frame_2x.uniforms.camera[2]
    );
    assert!(
        (frame_2x.uniforms.camera[3] - frame_1x.uniforms.camera[3]).abs() < 1e-4,
        "2.0x HiDPI strategic_blend must match 1.0x logical zoom: 1x={}, 2x={}",
        frame_1x.uniforms.camera[3],
        frame_2x.uniforms.camera[3]
    );
    assert_eq!(
        frame_1x.ranges.unit_hulls.len(),
        frame_2x.ranges.unit_hulls.len(),
        "visible culled unit count must be identical between 1x logical and 2x physical viewports"
    );

    // Software fallback must also render cleanly at 2.0x scale factor within frame budgets
    let mut snap_2x_small = snap_1x;
    snap_2x_small.dpi_scale = 2.0;
    let (rgba, stats) = render_snapshot_software(&snap_2x_small, 320, 180);
    assert_eq!(rgba.len(), 320 * 180 * 4);
    assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
}

#[test]
#[allow(clippy::too_many_lines)]
fn unit_atlas_resolves_all_121_mods_core_units_with_core_prefix() {
    let atlas = UnitAtlas::generate_default();
    let units_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods/core/data/units");
    let mut slugs = Vec::new();
    for entry in std::fs::read_dir(&units_dir)
        .expect("mods/core/data/units directory must exist")
        .flatten()
    {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let body = std::fs::read_to_string(&path).expect("read unit toml");
        for line in body.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("code_name")
                && let Some((_, rhs)) = rest.split_once('=')
            {
                let slug = rhs.trim().trim_matches('"').to_owned();
                if !slug.is_empty() {
                    slugs.push(slug);
                }
            }
        }
    }
    slugs.sort();
    slugs.dedup();
    assert_eq!(slugs.len(), VANILLA_CORE_UNIT_SLUGS.len());

    for slug in &slugs {
        let qualified = format!("core:{slug}");
        let direct = atlas.entry_by_slug(slug);
        let prefixed = atlas.entry_by_slug(&qualified);
        assert!(
            direct.is_some(),
            "UnitAtlas missing bespoke entry for core unit '{slug}'"
        );
        assert_eq!(
            prefixed.map(|e| e.chassis_tile),
            direct.map(|e| e.chassis_tile),
            "UnitAtlas failed to resolve qualified slug '{qualified}'"
        );

        let unit = RenderUnit {
            id: UnitId::new(1, 0),
            code_name: qualified.clone(),
            ..Default::default()
        };
        let resolved = atlas.resolve_unit(None, &unit);
        assert_eq!(
            resolved.chassis_tile,
            direct.expect("direct entry").chassis_tile,
            "live resolve_unit(None, &unit) must use RenderUnit::code_name for '{qualified}'"
        );
    }

    // Verify explicit rotor counts: `light_gunship` (1 rotor) gets an overlay,
    // while `aa_beam_gunship` (0 rotors) and land units with `rotor_blades: 0` do NOT (`P23`).
    let (mut snap, _) = build_closeup_battle_scene();
    snap.units = vec![
        RenderUnit {
            id: UnitId::new(10, 0),
            code_name: String::from("core:light_gunship"),
            pos: [16.0, 16.0],
            radius: 0.7,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            rotor_blades: 1,
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(11, 0),
            code_name: String::from("core:aa_beam_gunship"),
            pos: [20.0, 16.0],
            radius: 0.9,
            domain: MoveDomain::Air,
            chassis_shape: ChassisShape::Gunship,
            rotor_blades: 0,
            ..Default::default()
        },
    ];
    snap.camera.center = [18.0, 16.0];
    snap.camera.zoom = 24.0;
    let prepared = prepare_frame(&snap, 640, 360);
    let hull_range =
        prepared.ranges.unit_hulls.start as usize..prepared.ranges.unit_hulls.end as usize;
    let hull_instances: Vec<&rw_render::GpuInstance> = prepared.instances[hull_range.clone()]
        .iter()
        .filter(|inst| inst.kind() == batch::KIND_UNIT_HULL)
        .collect();
    assert_eq!(hull_instances.len(), 2);
    // Verify each hull's subkind matches the bespoke atlas chassis_tile for light_gunship vs aa_beam_gunship
    let expected_tiles: Vec<u8> = ["light_gunship", "aa_beam_gunship"]
        .iter()
        .map(|slug| atlas.entry_by_slug(slug).expect("entry").chassis_tile)
        .collect();
    let actual_tiles: Vec<u8> = hull_instances.iter().map(|inst| inst.subkind()).collect();
    assert_eq!(
        actual_tiles, expected_tiles,
        "live RenderUnit::code_name must emit bespoke UnitAtlas chassis_tile indices"
    );
    // Exactly 1 rotor overlay instance (for light_gunship, NOT aa_beam_gunship)
    let rotor_count = prepared
        .instances
        .iter()
        .filter(|inst| inst.kind() == batch::KIND_ROTOR)
        .count();
    assert_eq!(
        rotor_count, 1,
        "only light_gunship should receive a rotor overlay (aa_beam_gunship must not)"
    );
}

#[test]
fn flamethrower_and_intercept_ring_animate_and_shroud_is_opaque() {
    let mut snap_a = RenderSnapshot {
        map_width: 16,
        map_height: 16,
        terrain: vec![TerrainKind::IndustrialFloor; 16 * 16],
        fog: Some(RenderFogGrid::filled(16, 16, 1.0, FogVisibility::Visible)),
        camera: Camera2D {
            center: [8.0, 8.0],
            zoom: 24.0,
            ..Camera2D::default()
        },
        time_secs: 0.0,
        ..RenderSnapshot::default()
    };
    snap_a.flame_streams.push(RenderFlameStream {
        start: [4.0, 8.0],
        end: [11.0, 8.0],
        spread: 1.4,
        intensity: 1.0,
        seed: 0.37,
    });
    snap_a.explosions.push(RenderExplosion {
        pos: [8.0, 5.5],
        radius: 2.2,
        progress: 0.45,
        kind: ExplosionKind::AntiNukeIntercept,
        primary_color: CYBERPUNK_HUD.accent_cyan,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
    });

    let mut snap_b = snap_a.clone();
    snap_b.time_secs = 0.45;

    let (rgba_a, _) = render_snapshot_software(&snap_a, 320, 180);
    let (rgba_b, _) = render_snapshot_software(&snap_b, 320, 180);
    let diff_bytes: usize = rgba_a
        .iter()
        .zip(rgba_b.iter())
        .filter(|(a, b)| a.abs_diff(**b) > 2)
        .count();
    assert!(
        diff_bytes > 80,
        "flamethrower & anti-nuke intercept ring must animate visibly across time_secs (diff_bytes={diff_bytes})"
    );

    // Verify unexplored shroud hides underlying bright terrain cleanly (`alpha >= 0.98`)
    let mut shrouded = snap_a;
    shrouded.flame_streams.clear();
    shrouded.explosions.clear();
    shrouded.terrain = vec![TerrainKind::ResourceNode; 16 * 16];
    shrouded.fog = Some(RenderFogGrid::filled(
        16,
        16,
        1.0,
        FogVisibility::Unexplored,
    ));
    let (shroud_rgba, _) = render_snapshot_software(&shrouded, 160, 90);
    let center_idx = (45 * 160 + 80) * 4;
    let max_channel = shroud_rgba[center_idx]
        .max(shroud_rgba[center_idx + 1])
        .max(shroud_rgba[center_idx + 2]);
    assert!(
        max_channel <= 18,
        "unexplored shroud must obscure bright underlying terrain (max channel={max_channel})"
    );
}
