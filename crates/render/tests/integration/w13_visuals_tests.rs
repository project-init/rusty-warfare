//! Comprehensive Stage 2B visual parity, custom mod PNG atlas reload, HUD sprite thumbnail,
//! terrain fidelity (cliffs, lava vs water bridges, wide bridge centerlines, biome mountain peaks,
//! lava-safe piers), weapon VFX, 10-team color, and static terrain cache tests for `rw-render`.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use crate::sample_rgba;

use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, FogVisibility, KIND_FOG_GHOST, MuzzleFlashStyle,
    PROP_TILE_LAVA_PILING_0, PROP_TILE_MOUNTAIN_ALPINE_SNOW, PROP_TILE_MOUNTAIN_TROPICAL,
    RenderFogGhost, RenderFogGrid, RenderMapProp, RenderPropKind, RenderQuality, RenderSnapshot,
    RenderTurret, RenderUnit, UnitAtlas, VANILLA_CORE_UNIT_SLUGS, active_unit_atlas,
    active_unit_atlas_generation, batch, compute_terrain_fingerprint, effective_unit_team_color,
    flame_cone_from_weapon_visual, global_prop_atlas, impact_ring_from_weapon_visual,
    interpolate_snapshots, load_png_file_to_rgba, muzzle_flash_from_weapon_visual, prepare_frame,
    prop_tile_index, prop_tile_index_for_biome, reload_unit_atlas_from_registry,
    reload_unit_atlas_with_mods, render_snapshot_software, render_snapshot_to_rgba,
    render_team_color, reset_active_unit_atlas, weapon_visual_muzzle_palette,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, ChassisSilhouette, Fixed, MoveDomain, PERF_BUDGETS, Rgba8,
    StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, UnitId, UnitProto, UnitTraitsProto,
    UnitTypeId, UnitVisualProto, WeaponVisualProto, WeaponVisualStyle,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_custom_png_mod_sprite_reload_and_generation_bump() {
    let _atlas_lock = crate::lock_global_atlas();
    let root = workspace_root();
    let hull_path = root.join("examples/mods/neon_vanguard/assets/rail_striker.png");
    let turret_path = root.join("examples/mods/neon_vanguard/assets/rail_turret.png");
    assert!(
        hull_path.exists() && turret_path.exists(),
        "examples/mods/neon_vanguard PNG assets must exist at {} and {}",
        hull_path.display(),
        turret_path.display()
    );

    let (hull_rgba, hw, hh) = load_png_file_to_rgba(&hull_path).expect("decode rail_striker.png");
    let (turret_rgba, tw, th) =
        load_png_file_to_rgba(&turret_path).expect("decode rail_turret.png");
    assert_eq!((hw, hh), (64, 64));
    assert_eq!((tw, th), (64, 64));

    let gen_before = active_unit_atlas_generation();
    let reloaded = reload_unit_atlas_with_mods(
        &[("neon_vanguard:rail_striker".to_owned(), hull_rgba, hw, hh)],
        &[("neon_vanguard:rail_striker".to_owned(), turret_rgba, tw, th)],
    );
    let gen_after = active_unit_atlas_generation();
    assert!(
        gen_after > gen_before,
        "reload_unit_atlas_with_mods must bump atlas generation ({gen_before} -> {gen_after})"
    );
    assert_eq!(reloaded.generation(), gen_after);

    // Must resolve by both namespaced slug and short tail slug.
    let entry_full = reloaded
        .entry_by_slug("neon_vanguard:rail_striker")
        .expect("rail_striker must be registered");
    let entry_short = reloaded
        .entry_by_slug("rail_striker")
        .expect("short slug rail_striker must also resolve");
    assert_eq!(entry_full.chassis_tile, entry_short.chassis_tile);
    assert!(entry_full.chassis_tile >= rw_render::unit_atlas::FIRST_CUSTOM_TILE);
    let turret_tile = entry_full
        .turret_tile
        .expect("rail_striker custom turret tile must be assigned");
    assert!(turret_tile >= rw_render::unit_atlas::FIRST_CUSTOM_TILE);

    // Extracted tiles must be crisp and non-empty.
    let hull_tile_px = reloaded.extract_tile_rgba(entry_full.chassis_tile);
    let opaque_hull = hull_tile_px
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] > 20)
        .count();
    assert!(
        opaque_hull > 400,
        "custom hull PNG tile should contain crisp visible pixels (got {opaque_hull})"
    );
    let turret_tile_px = reloaded.extract_tile_rgba(turret_tile);
    let opaque_turret = turret_tile_px
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[3] > 20)
        .count();
    assert!(
        opaque_turret > 150,
        "custom turret PNG tile should contain crisp visible pixels (got {opaque_turret})"
    );

    // Also test direct registry-path reload helper (`LoadedModPack` integration path).
    let custom_proto = UnitProto {
        id: UnitTypeId(99),
        code_name: "neon_vanguard:rail_striker".to_owned(),
        display_name: "Rail Striker".to_owned(),
        move_domain: MoveDomain::Amphibious,
        max_hp: 1600,
        max_shield: 400,
        cost_credits: 2400,
        build_time_ticks: 1440,
        move_speed: Fixed::from_int(3),
        turn_rate_per_tick: 1200,
        radius: Fixed::ONE,
        sight_range: Fixed::from_int(18),
        weapons: Vec::new(),
        abilities: Vec::new(),
        visual: UnitVisualProto {
            silhouette: ChassisSilhouette::WalkerMech,
            primary_gunmetal: Rgba8::from_rgb(0x12, 0x18, 0x26),
            secondary_plate: Rgba8::from_rgb(0x25, 0x31, 0x47),
            neon_accent: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
            emissive_intensity: Fixed::ONE,
            trail_style: TrailStyle::PlasmaExhaust,
            strategic_icon: StrategicIcon::Tank,
            scale: Fixed::ONE,
            sprite: Some("assets/rail_striker.png".to_owned()),
        },
        traits: UnitTraitsProto::default(),
    };
    let (reg_atlas, warnings) = reload_unit_atlas_from_registry(
        &[custom_proto],
        &[(UnitTypeId(99), hull_path)],
        &[(UnitTypeId(99), turret_path)],
    );
    assert!(
        warnings.is_empty(),
        "valid neon_vanguard PNGs should reload with zero warnings: {warnings:?}"
    );
    assert!(reg_atlas.generation() > gen_after);
    assert!(
        reg_atlas
            .entry_by_slug("neon_vanguard:rail_striker")
            .is_some()
    );

    // GPU renderer auto-syncs when active atlas generation bumps (if wgpu adapter exists).
    if crate::run_headless_gpu_test(|gpu| {
        let _ = gpu.sync_unit_atlas(&reg_atlas);
        assert_eq!(gpu.uploaded_atlas_generation(), reg_atlas.generation());
        let reset = reset_active_unit_atlas();
        assert!(reset.generation() > reg_atlas.generation());
        assert!(
            gpu.sync_unit_atlas(&reset),
            "GPU renderer must upload refreshed UnitAtlas when generation increments"
        );
        assert_eq!(gpu.uploaded_atlas_generation(), reset.generation());
        assert!(
            !gpu.sync_unit_atlas(&reset),
            "GPU renderer must skip upload when generation is unchanged"
        );
        Ok(())
    })
    .is_none()
    {
        let _ = reset_active_unit_atlas();
    }
    assert!(active_unit_atlas().entry_by_slug("tank").is_some());
}

#[test]
fn w13_compose_unit_thumbnail_rgba_all_121_core_units_and_team_tints() {
    let atlas = UnitAtlas::generate_default();
    assert_eq!(VANILLA_CORE_UNIT_SLUGS.len(), 121);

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
    let size = 48_u32;
    let expected_bytes = (size as usize) * (size as usize) * 4;

    let mut distinct_hashes = HashSet::new();
    for &slug in VANILLA_CORE_UNIT_SLUGS {
        let thumb_a = atlas.compose_unit_thumbnail_rgba(slug, team_cyan, size);
        let thumb_b = atlas.compose_unit_thumbnail_rgba(slug, team_magenta, size);
        assert_eq!(thumb_a.len(), expected_bytes);
        assert_eq!(thumb_b.len(), expected_bytes);

        // Crisp alpha: transparent outer rounded corner (0, 0) + opaque interior center (24, 24).
        let corner = sample_rgba(&thumb_a, size, 0, 0);
        let center = sample_rgba(&thumb_a, size, size / 2, size / 2);
        assert_eq!(
            corner[3], 0,
            "thumbnail '{slug}' outer rounded corner should have clean transparent alpha"
        );
        assert!(
            center[3] >= 245,
            "thumbnail '{slug}' interior center must be crisp opaque (alpha={})",
            center[3]
        );

        // Distinct team tint pixels between Team 0 (cyan) and Team 1 (magenta).
        let diff_px = thumb_a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(thumb_b.as_chunks::<4>().0.iter())
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) > 15 || a[1].abs_diff(b[1]) > 15 || a[2].abs_diff(b[2]) > 15
            })
            .count();
        assert!(
            diff_px >= 80,
            "thumbnail '{slug}' must clearly reflect team tint across teams (diff_px={diff_px})"
        );

        // Non-empty foreground luminance over the dark card.
        let bright_px = thumb_a
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 200 && (u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2])) > 140)
            .count();
        assert!(
            bright_px >= 100,
            "thumbnail '{slug}' must contain a crisp visible unit silhouette (bright_px={bright_px})"
        );

        distinct_hashes.insert(rw_render::unit_atlas::fnv1a_64(&thumb_a));
    }

    assert_eq!(
        distinct_hashes.len(),
        121,
        "all 121 vanilla core units must produce 121 unique sprite thumbnails"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_lava_bridge_has_zero_water_or_wet_sand_bleed_and_wide_bridge_single_centerline() {
    // 24x24 volcanic map with a 4-tile-wide horizontal bridge crossing a MoltenSlag lava river!
    let w = 24_u32;
    let h = 24_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (w * h) as usize];
    for y in 0..h {
        for x in 8..16 {
            terrain[(y * w + x) as usize] = TerrainKind::MoltenSlag;
        }
    }
    // 4-tile-wide horizontal bridge across y = 10..14, x = 8..16.
    for y in 10..14 {
        for x in 8..16 {
            terrain[(y * w + x) as usize] = TerrainKind::Bridge;
        }
    }

    let lava_snap = RenderSnapshot {
        tick: Tick(10),
        time_secs: 1.5,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 12.0], 24.0),
        dpi_scale: 1.0,
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain: terrain.clone(),
        ..RenderSnapshot::default()
    };

    // Inspect prepared metadata on the 4-tile-wide lava bridge!
    let prepared = prepare_frame(&lava_snap, 320, 320);
    let flag_at =
        |tx: u32, ty: u32| -> u8 { prepared.terrain_rgba[((ty * w + tx) as usize) * 4 + 3] };

    for y in 10..14 {
        for x in 8..16 {
            let flags = flag_at(x, y);
            assert_ne!(
                flags & 1,
                0,
                "lava bridge ({x},{y}) must set BRIDGE_FLAG_LAVA"
            );
            assert_eq!(
                flags & 2,
                0,
                "lava bridge ({x},{y}) must NEVER set BRIDGE_FLAG_WATER"
            );
            assert_eq!(
                flags & 4,
                0,
                "horizontal lava bridge ({x},{y}) must detect horizontal axis"
            );
        }
    }
    // 4-tile wide bridge (even width): ONLY rows 11 (bot-edge) and 12 (top-edge) draw the SINGLE
    // geometric centerline; rows 10 and 13 draw outer rails ONLY (zero stacked centerlines!).
    assert_eq!(
        flag_at(12, 10) & (8 | 16 | 32),
        0,
        "row 10 must have no centerline"
    );
    assert_ne!(flag_at(12, 10) & 64, 0, "row 10 must have outer top rail");
    assert_ne!(
        flag_at(12, 11) & 16,
        0,
        "row 11 must carry upper half of single centerline"
    );
    assert_ne!(
        flag_at(12, 12) & 32,
        0,
        "row 12 must carry lower half of single centerline"
    );
    assert_eq!(
        flag_at(12, 13) & (8 | 16 | 32),
        0,
        "row 13 must have no centerline"
    );
    assert_ne!(
        flag_at(12, 13) & 128,
        0,
        "row 13 must have outer bottom rail"
    );

    // Render lava bridge scene and verify ZERO blue water bleed around the lava bridge!
    let (lava_rgba, lava_stats) = render_snapshot_software(&lava_snap, 288, 288);
    assert!(lava_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

    let blue_water_pixels = lava_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[2] > p[0].saturating_add(25) && p[2] > 90)
        .count();
    assert_eq!(
        blue_water_pixels, 0,
        "lava-bridge map must have ZERO blue water bleed pixels (found {blue_water_pixels})"
    );
    let molten_pixels = lava_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 160 && p[0] > p[2].saturating_add(90))
        .count();
    assert!(
        molten_pixels > 500,
        "molten lava river must glow vividly beneath and beside the lava bridge (found {molten_pixels})"
    );

    // Contrast with an identical geometry water bridge on Temperate Grassland!
    let mut water_terrain = vec![TerrainKind::IndustrialFloor; (w * h) as usize];
    for y in 0..h {
        for x in 8..16 {
            water_terrain[(y * w + x) as usize] = TerrainKind::DeepWater;
        }
    }
    for y in 10..14 {
        for x in 8..16 {
            water_terrain[(y * w + x) as usize] = TerrainKind::Bridge;
        }
    }
    let water_snap = RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        terrain: water_terrain,
        ..lava_snap
    };
    let water_prep = prepare_frame(&water_snap, 288, 288);
    let wb_flags = water_prep.terrain_rgba[((11 * w + 12) as usize) * 4 + 3];
    assert_ne!(wb_flags & 2, 0, "water bridge must set BRIDGE_FLAG_WATER");
    assert_eq!(
        wb_flags & 1,
        0,
        "water bridge must not set BRIDGE_FLAG_LAVA"
    );

    let (water_rgba, _) = render_snapshot_software(&water_snap, 288, 288);
    let water_blue_pixels = water_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[2] > p[0].saturating_add(25) && p[2] > 90)
        .count();
    assert!(
        water_blue_pixels > 1000,
        "water-bridge map must render vivid blue water beneath/beside the span (found {water_blue_pixels})"
    );
}

#[test]
fn w13_strict_cliff_wall_masking_never_renders_walkable_elev4_as_rock_wall() {
    // 20x20 Temperate Grassland map where walkable `IndustrialFloor` tiles have `elevation = 4`
    // (reproducing `.tmx` 1-tile high-ground rings hugging cliffs from audit #251 #3).
    let w = 20_u32;
    let h = 20_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (w * h) as usize];
    let mut elevation = vec![4_u8; (w * h) as usize];
    // Right half (x >= 12) is actual `MegastructureCliff`, left half (x < 12) is walkable `IndustrialFloor`
    // STILL carrying `elevation = 4`!
    for y in 0..h {
        for x in 12..w {
            terrain[(y * w + x) as usize] = TerrainKind::MegastructureCliff;
            elevation[(y * w + x) as usize] = 4;
        }
    }

    let snap = RenderSnapshot {
        tick: Tick(5),
        time_secs: 0.5,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([10.0, 10.0], 24.0),
        dpi_scale: 1.0,
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        elevation,
        ..RenderSnapshot::default()
    };
    let (rgba, _) = render_snapshot_software(&snap, 240, 240);

    // Sample walkable IndustrialFloor(elev=4) at world x=6, y=10 (screen x ~ 24, y ~ 120):
    // must be lush green Temperate grassland (`g > r` and `g > b`), NOT grey/brown cliff rock!
    let walkable_px = sample_rgba(&rgba, 240, 30, 120);
    assert!(
        walkable_px[1] > walkable_px[0].saturating_add(15)
            && walkable_px[1] > walkable_px[2].saturating_add(25),
        "walkable elev=4 IndustrialFloor must render lush green grass, NOT rock cliff wall! px={walkable_px:?}"
    );

    // Sample actual MegastructureCliff at world x=15, y=10 (screen x ~ 216, y ~ 120):
    // must be rocky brownish-grey (`r >= g`, NOT lush green grass)!
    let cliff_px = sample_rgba(&rgba, 240, 220, 120);
    assert!(
        cliff_px[0] >= cliff_px[1].saturating_sub(6),
        "MegastructureCliff must render rocky cliff terrain, px={cliff_px:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_biome_matched_mountain_peaks_and_lava_safe_basalt_piers() {
    let prop_atlas = global_prop_atlas();

    // Helper: count bright white snow-like pixels (`r > 205 && g > 205 && b > 205`) inside a tile.
    let count_snow_pixels = |tile_idx: u8| -> usize {
        let mut count = 0_usize;
        for gy in 0..32 {
            for gx in 0..32 {
                #[allow(clippy::cast_precision_loss)]
                let px = (gx as f32 + 0.5) / 16.0 - 1.0;
                #[allow(clippy::cast_precision_loss)]
                let py = (gy as f32 + 0.5) / 16.0 - 1.0;
                let c = prop_atlas.sample_tile_bilinear(tile_idx, [px, py]);
                if c[3] > 0.5 && c[0] > 0.78 && c[1] > 0.78 && c[2] > 0.78 {
                    count += 1;
                }
            }
        }
        count
    };

    // Snow/Arctic (`ToxicHighlands`) peak MUST have bright alpine snowpack.
    let snow_tile = prop_tile_index_for_biome(
        RenderPropKind::MountainPeak,
        0,
        BiomeKind::ToxicHighlands,
        false,
    );
    assert_eq!(snow_tile, PROP_TILE_MOUNTAIN_ALPINE_SNOW);
    assert!(
        count_snow_pixels(snow_tile) >= 20,
        "Snow/Arctic mountain peak must display crisp alpine snowpack"
    );

    // Tropical (`DarkArchipelago`), Volcanic (`SlagCaldera`), Desert (`AshDesert`),
    // Temperate (`NeonRidge`), and Wetlands (`AcidWetlands`) peaks MUST have ZERO white snowpack!
    for biome in [
        BiomeKind::DarkArchipelago,
        BiomeKind::SlagCaldera,
        BiomeKind::AshDesert,
        BiomeKind::NeonRidge,
        BiomeKind::AcidWetlands,
    ] {
        let tile = prop_tile_index_for_biome(RenderPropKind::MountainPeak, 0, biome, false);
        let snow_px = count_snow_pixels(tile);
        assert_eq!(
            snow_px, 0,
            "biome {biome:?} MountainPeak (tile {tile}) must NOT have white alpine snow (found {snow_px} snow samples)"
        );
    }
    assert_eq!(
        prop_tile_index_for_biome(
            RenderPropKind::MountainPeak,
            0,
            BiomeKind::DarkArchipelago,
            false
        ),
        PROP_TILE_MOUNTAIN_TROPICAL
    );

    // Lava-safe BridgePiling (tiles 62..=63) must have ZERO blue/white water foam pixels!
    let lava_pier_tile = prop_tile_index_for_biome(
        RenderPropKind::BridgePiling,
        0,
        BiomeKind::SlagCaldera,
        true,
    );
    assert_eq!(lava_pier_tile, PROP_TILE_LAVA_PILING_0);
    let mut blue_foam_samples = 0_usize;
    let mut basalt_samples = 0_usize;
    for gy in 0..32 {
        for gx in 0..32 {
            #[allow(clippy::cast_precision_loss)]
            let px = (gx as f32 + 0.5) / 16.0 - 1.0;
            #[allow(clippy::cast_precision_loss)]
            let py = (gy as f32 + 0.5) / 16.0 - 1.0;
            let c = prop_atlas.sample_tile_bilinear(lava_pier_tile, [px, py]);
            if c[3] > 0.2 {
                if c[2] > c[0] + 0.08 && c[2] > 0.60 {
                    blue_foam_samples += 1;
                }
                if c[0] < 0.45 && c[1] < 0.40 && c[2] < 0.40 {
                    basalt_samples += 1;
                }
            }
        }
    }
    assert_eq!(
        blue_foam_samples, 0,
        "lava bridge piling must have ZERO blue/white water foam pixels"
    );
    assert!(
        basalt_samples > 100,
        "lava bridge piling must render solid dark basalt pier geometry (got {basalt_samples})"
    );

    // Verify `prepare_frame` automatically routes BridgePiling near MoltenSlag to lava-safe basalt pier!
    let mut terrain = vec![TerrainKind::MoltenSlag; 16 * 16];
    terrain[8 * 16 + 8] = TerrainKind::Bridge;
    let lava_prop_snap = RenderSnapshot {
        biome: BiomeKind::SlagCaldera,
        camera: Camera2D::new([8.5, 8.5], 24.0),
        map_width: 16,
        map_height: 16,
        tile_size: 1.0,
        terrain,
        props: vec![RenderMapProp {
            pos: [8.5, 7.5],
            kind: RenderPropKind::BridgePiling,
            scale: 1.0,
            variant: 0,
        }],
        ..RenderSnapshot::default()
    };
    let prepared = prepare_frame(&lava_prop_snap, 256, 256);
    assert!(
        prepared.ranges.ground_props_alpha.end > prepared.ranges.ground_props_alpha.start,
        "BridgePiling flat ground prop must emit in ground_props_alpha before ground_alpha"
    );
    let prop_inst = prepared.instances[prepared.ranges.ground_props_alpha.start as usize];
    assert_eq!(
        prop_inst.subkind(),
        PROP_TILE_LAVA_PILING_0,
        "BridgePiling near MoltenSlag must automatically select lava-safe basalt pier tile"
    );
    assert_ne!(
        prop_inst.subkind(),
        prop_tile_index(RenderPropKind::BridgePiling, 0),
        "BridgePiling near MoltenSlag must NOT use water-foam piling tile"
    );
}

#[test]
fn w13_static_terrain_cache_hits_and_skips_redundant_gpu_uploads() {
    let w = 24_u32;
    let h = 24_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (w * h) as usize];
    terrain[5 * 24 + 5] = TerrainKind::ResourceNode;
    let snap = RenderSnapshot {
        tick: Tick(1),
        time_secs: 0.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 12.0], 20.0),
        dpi_scale: 1.0,
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        ..RenderSnapshot::default()
    };

    let fp1 = compute_terrain_fingerprint(&snap);
    let f1 = prepare_frame(&snap, 320, 180);
    let f2 = prepare_frame(&snap, 320, 180);

    assert_eq!(f1.terrain_fingerprint, fp1);
    assert_eq!(f2.terrain_fingerprint, fp1);
    assert!(
        Arc::ptr_eq(&f1.terrain_rgba, &f2.terrain_rgba),
        "consecutive prepare_frame calls on identical static terrain must hit terrain cache"
    );

    // Mutating terrain changes fingerprint immediately.
    let mut mutated = snap.clone();
    mutated.terrain[10 * 24 + 10] = TerrainKind::MoltenSlag;
    let fp_mut = compute_terrain_fingerprint(&mutated);
    assert_ne!(
        fp_mut, fp1,
        "changing a terrain tile must change terrain fingerprint"
    );

    // Verify GPU CyberpunkRenderer skips redundant `queue.write_texture` across static frames!
    crate::run_headless_gpu_test(|renderer| {
        let base_uploads = renderer.terrain_upload_count();
        let (_, stats1) = renderer.render_to_rgba(&snap, 160, 120).expect("frame 1");
        assert_eq!(renderer.terrain_upload_count(), base_uploads + 1);
        assert!(stats1.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

        let mut moved_cam = snap.clone();
        moved_cam.time_secs = 2.5;
        moved_cam.camera.center = [14.0, 11.0];
        let _ = renderer
            .render_to_rgba(&moved_cam, 160, 120)
            .expect("frame 2");
        let _ = renderer
            .render_to_rgba(&moved_cam, 160, 120)
            .expect("frame 3");
        assert_eq!(
            renderer.terrain_upload_count(),
            base_uploads + 1,
            "static terrain must NOT re-upload to GPU across consecutive frames"
        );

        let _ = renderer
            .render_to_rgba(&mutated, 160, 120)
            .expect("frame 4 mutated map");
        assert_eq!(
            renderer.terrain_upload_count(),
            base_uploads + 2,
            "mutated terrain fingerprint must trigger exactly one fresh GPU upload"
        );
        Ok(())
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_ten_distinct_team_colors_weapon_visuals_flame_cone_and_draw_call_budget() {
    // 1. All 10 teams (0..=9) must have 10 unique neon colors with zero `% 8` wrap collision!
    let mut unique_team_colors = HashSet::new();
    let mut units = Vec::with_capacity(10);
    for team_idx in 0..10_u8 {
        let col = render_team_color(TeamId(team_idx));
        assert!(
            unique_team_colors.insert(col),
            "team {team_idx} collided with an earlier team color {col:?}"
        );
        #[allow(clippy::cast_precision_loss)]
        let x = 6.0 + f32::from(team_idx % 5) * 4.0;
        #[allow(clippy::cast_precision_loss)]
        let y = 8.0 + f32::from(team_idx / 5) * 5.0;
        let mut unit = RenderUnit {
            id: UnitId::new(u32::from(team_idx) + 1, 1),
            code_name: "core:plasma_mech".to_owned(),
            team: TeamId(team_idx),
            pos: [x, y],
            radius: 0.9,
            chassis_shape: ChassisShape::Spider,
            is_walker: true,
            // Leave accent_color at 0 for teams 8 & 9 to verify automatic 10-team fallback!
            accent_color: if team_idx >= 8 { Rgba8(0) } else { col },
            special_charge_frac: 0.62, // Energy/ammo recharge bar visible!
            is_deployed: team_idx == 9,
            selected: team_idx == 0 || team_idx == 8,
            turrets: vec![
                // [0] plasma_torso (can_shoot=false pivot)
                RenderTurret::default(),
                // [1] plasma_cannon (live firing weapon)
                RenderTurret {
                    angle: 0.25,
                    muzzle_flash: 0.9,
                    muzzle_style: MuzzleFlashStyle::Railgun,
                    accent_color: Rgba8::from_rgb(0xFF, 0x00, 0xE6),
                    ..RenderTurret::default()
                },
            ],
            ..RenderUnit::default()
        };
        assert_eq!(effective_unit_team_color(&unit), col);
        if team_idx < 8 {
            unit.accent_color = col;
        }
        units.push(unit);
    }
    assert_eq!(unique_team_colors.len(), 10);

    // 2. Wire WeaponVisualProto.{muzzle_flash, impact_ring} & penetrating flame cone VFX.
    let rail_visual = WeaponVisualProto {
        style: WeaponVisualStyle::RailgunSlug,
        neon_glow: Rgba8::from_rgb(0x00, 0xE5, 0xFF),
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        muzzle_flash: Rgba8::from_rgb(0xAA, 0x22, 0xFF),
        impact_ring: Rgba8::from_rgb(0x22, 0xFF, 0x99),
        trail_width: Fixed::from_ratio(1, 4),
        emissive_intensity: Fixed::from_ratio(3, 2),
        sfx: None,
    };
    let (mf_prim, _, mf_scale) = weapon_visual_muzzle_palette(&rail_visual);
    assert!(
        mf_prim[0] > 0.6 && mf_prim[2] > 0.9,
        "muzzle_flash color honored"
    );
    assert!(mf_scale > 1.2);
    let mf = muzzle_flash_from_weapon_visual([10.0, 10.0], 0.0, &rail_visual, "railgun", 0.95, 1.0);
    assert_eq!(mf.style, MuzzleFlashStyle::Railgun);

    let impact = impact_ring_from_weapon_visual(
        [16.0, 12.0],
        2.4,
        0.35,
        ExplosionKind::Medium,
        &rail_visual,
    );
    assert_eq!(impact.primary_color, rail_visual.impact_ring);

    let flame_visual = WeaponVisualProto {
        style: WeaponVisualStyle::PlasmaBolt,
        neon_glow: Rgba8::from_rgb(0xFF, 0x55, 0x00),
        core_color: Rgba8::from_rgb(0xFF, 0xF0, 0x90),
        muzzle_flash: Rgba8::from_rgb(0xFF, 0x80, 0x10),
        impact_ring: Rgba8::from_rgb(0xFF, 0x40, 0x00),
        trail_width: Fixed::from_ratio(1, 2),
        emissive_intensity: Fixed::ONE,
        sfx: None,
    };
    let flame = flame_cone_from_weapon_visual([8.0, 12.0], [15.0, 12.0], 1.0, 1.7, &flame_visual);

    let snap = RenderSnapshot {
        tick: Tick(42),
        time_secs: 1.2,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([13.0, 11.0], 22.0),
        dpi_scale: 1.0,
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units,
        muzzle_flashes: vec![mf],
        explosions: vec![impact],
        flame_streams: vec![flame],
        ..RenderSnapshot::default()
    };

    let prepared = prepare_frame(&snap, 320, 200);
    assert!(
        prepared.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame,
        "draw calls {} exceeded budget {}",
        prepared.draw_calls,
        PERF_BUDGETS.max_draw_calls_per_frame
    );
    assert!(
        prepared.within_budgets(),
        "frame must fit VRAM & draw-call budgets"
    );

    // Verify flame cone emitted both pilot ignition flare + volumetric cone in ordnance_additive!
    assert!(
        prepared.ranges.ordnance_additive.len() >= 12,
        "ordnance batch must contain turret flashes, standalone flash, and flame cone + pilot flare"
    );

    // Verify BOTH software and GPU/fallback render cleanly with zero budget violations!
    let (sw_rgba, sw_stats) = render_snapshot_software(&snap, 320, 200);
    assert_eq!(sw_rgba.len(), 320 * 200 * 4);
    assert!(sw_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

    let (gpu_or_sw_rgba, gpu_stats) =
        render_snapshot_to_rgba(&snap, 320, 200).expect("render_snapshot_to_rgba succeeds");
    assert_eq!(gpu_or_sw_rgba.len(), 320 * 200 * 4);
    assert!(gpu_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert!(
        gpu_stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024,
        "VRAM {} must stay strictly below {} MB",
        gpu_stats.vram_estimate_bytes,
        PERF_BUDGETS.max_vram_mb
    );
}

#[test]
fn w13_fow_unexplored_shroud_is_exact_pitch_black_cpu_and_gpu() {
    // High-contrast map mixing bright lava, glowing resource nodes, cliffs, water, props, and a ghost
    // underneath 100% unexplored shroud: BOTH CPU and GPU must output exact RGB (0, 0, 0) everywhere!
    let w = 16_u32;
    let h = 16_u32;
    let mut terrain = Vec::with_capacity((w * h) as usize);
    let mut elevation = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let (kind, elev) = match (x / 4, y / 4) {
                (0, _) => (TerrainKind::MegastructureCliff, 5),
                (1, _) => (TerrainKind::MoltenSlag, 1),
                (2, _) => (TerrainKind::ResourceNode, 3),
                _ if y < 8 => (TerrainKind::DeepWater, 0),
                _ => (TerrainKind::ShallowWater, 1),
            };
            terrain.push(kind);
            elevation.push(elev);
        }
    }

    let snap = RenderSnapshot {
        tick: Tick(12),
        time_secs: 2.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([8.0, 8.0], 16.0),
        dpi_scale: 1.0,
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        elevation,
        props: vec![RenderMapProp {
            pos: [6.0, 6.0],
            kind: RenderPropKind::LavaVent,
            scale: 1.2,
            variant: 1,
        }],
        fog: Some(RenderFogGrid::filled(w, h, 1.0, FogVisibility::Unexplored)),
        fog_ghosts: vec![RenderFogGhost {
            unit_type: UnitTypeId(1),
            code_name: "core:command_center".to_owned(),
            team: TeamId(1),
            pos: [10.0, 8.0],
            radius: 1.5,
            is_complete: true,
        }],
        ..RenderSnapshot::default()
    };

    let (cpu_rgba, cpu_stats) = render_snapshot_software(&snap, 160, 160);
    assert!(cpu_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert!(cpu_stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024);
    for (idx, px) in cpu_rgba.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(
            (px[0], px[1], px[2]),
            (0, 0, 0),
            "CPU unexplored shroud leaked non-black pixel at idx={idx}: {px:?}"
        );
    }

    let (gpu_rgba, gpu_stats) =
        render_snapshot_to_rgba(&snap, 160, 160).expect("GPU/fallback render succeeds");
    assert!(gpu_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert!(gpu_stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024);
    for (idx, px) in gpu_rgba.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(
            (px[0], px[1], px[2]),
            (0, 0, 0),
            "GPU unexplored shroud leaked non-black pixel at idx={idx} (used_gpu={}): {px:?}",
            gpu_stats.used_gpu
        );
    }
}

#[test]
fn w13_fow_explored_dimmed_memory_vs_visible_and_unexplored_parity() {
    let w = 24_u32;
    let h = 12_u32;
    let terrain = vec![TerrainKind::IndustrialFloor; (w * h) as usize];
    let mut fog = RenderFogGrid::filled(w, h, 1.0, FogVisibility::Unexplored);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            fog.cells[idx] = if x < 8 {
                FogVisibility::Unexplored as u8
            } else if x < 16 {
                FogVisibility::Explored as u8
            } else {
                FogVisibility::Visible as u8
            };
        }
    }

    let snap = RenderSnapshot {
        tick: Tick(25),
        time_secs: 1.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 6.0], 12.0),
        dpi_scale: 1.0,
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        fog: Some(fog),
        ..RenderSnapshot::default()
    };

    let (cpu_rgba, _) = render_snapshot_software(&snap, 288, 144);
    let (gpu_rgba, gpu_stats) =
        render_snapshot_to_rgba(&snap, 288, 144).expect("GPU/fallback render succeeds");

    let avg_luma_region = |rgba: &[u8], x0: u32, x1: u32| -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0_u32;
        for y in 40..104 {
            for x in x0..x1 {
                let px = sample_rgba(rgba, 288, x, y);
                sum += f32::from(px[0]) + f32::from(px[1]) + f32::from(px[2]);
                count += 3;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        {
            sum / count.max(1) as f32
        }
    };

    for (label, rgba) in [("CPU", &cpu_rgba), ("GPU", &gpu_rgba)] {
        let unexp_luma = avg_luma_region(rgba, 8, 64);
        let expl_luma = avg_luma_region(rgba, 116, 172);
        let vis_luma = avg_luma_region(rgba, 224, 280);
        assert!(
            unexp_luma < 0.001,
            "{label}: interior unexplored strip must be exact pitch black (avg={unexp_luma:.4})"
        );
        assert!(
            expl_luma > 12.0,
            "{label}: explored strip must remain readable non-black memory (avg={expl_luma:.2})"
        );
        assert!(
            expl_luma < vis_luma * 0.72,
            "{label}: explored strip ({expl_luma:.2}) must be distinctly dimmed vs visible ({vis_luma:.2})"
        );
    }

    // Verify unified UV clamping & fog curve parity between GPU and CPU.
    let total_diff: u64 = cpu_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(gpu_rgba.as_chunks::<4>().0.iter())
        .map(|(a, b)| {
            u64::from(a[0].abs_diff(b[0]))
                + u64::from(a[1].abs_diff(b[1]))
                + u64::from(a[2].abs_diff(b[2]))
        })
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let mean_diff = total_diff as f64 / (288.0 * 144.0 * 3.0);
    assert!(
        mean_diff < 3.0,
        "GPU (used_gpu={}) and CPU fog pass parity diverged: mean_diff={mean_diff:.3}",
        gpu_stats.used_gpu
    );
}

#[test]
fn w13_fow_smooth_tent_blur_and_fog_smooth_direct_interpolation() {
    let w = 16_u32;
    let h = 16_u32;
    let mut fog = RenderFogGrid::filled(w, h, 1.0, FogVisibility::Unexplored);
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            fog.cells[idx] = if x < 6 {
                FogVisibility::Unexplored as u8
            } else if x < 11 {
                FogVisibility::Explored as u8
            } else {
                FogVisibility::Visible as u8
            };
        }
    }

    let snap = RenderSnapshot {
        map_width: w,
        map_height: h,
        terrain: vec![TerrainKind::IndustrialFloor; (w * h) as usize],
        fog: Some(fog.clone()),
        camera: Camera2D::new([8.0, 8.0], 16.0),
        ..RenderSnapshot::default()
    };

    let prepared = prepare_frame(&snap, 256, 256);
    assert_eq!(prepared.fog_texels.len(), (w * h) as usize);

    // Every Unexplored cell must remain strictly `0` (zero brightness bleed into unexplored shroud!).
    for y in 0..h {
        for x in 0..6 {
            let tex = prepared.fog_texels[(y * w + x) as usize];
            assert_eq!(
                tex, 0,
                "unexplored cell ({x},{y}) must stay strictly 0 after 3x3 tent blur, got {tex}"
            );
        }
    }
    // Interior Explored stays 128, interior Visible stays 255.
    assert_eq!(prepared.fog_texels[(8 * w + 8) as usize], 128);
    assert_eq!(prepared.fog_texels[(8 * w + 14) as usize], 255);
    // Border between Explored (x=10) and Visible (x=11) produces smooth intermediate tent values!
    let expl_edge = prepared.fog_texels[(8 * w + 10) as usize];
    let vis_edge = prepared.fog_texels[(8 * w + 11) as usize];
    assert!(
        expl_edge > 128 && expl_edge < vis_edge && vis_edge < 255,
        "3x3 tent blur must smooth explored/visible edge: expl_edge={expl_edge}, vis_edge={vis_edge}"
    );

    // Verify `snapshot.fog_smooth` accepts client temporal interpolation texels directly
    // and `interpolate_snapshots` interpolates `fog_smooth` cleanly!
    let mut smooth_prev = vec![0_u8; (w * h) as usize];
    let mut smooth_curr = vec![0_u8; (w * h) as usize];
    for y in 0..h {
        for x in 6..w {
            let idx = (y * w + x) as usize;
            smooth_prev[idx] = 128;
            smooth_curr[idx] = 255;
        }
    }
    let prev_snap = RenderSnapshot {
        fog_smooth: Some(smooth_prev),
        ..snap.clone()
    };
    let curr_snap = RenderSnapshot {
        fog_smooth: Some(smooth_curr),
        ..snap
    };
    let mid_snap = interpolate_snapshots(&prev_snap, &curr_snap, 0.5);
    let mid_prepared = prepare_frame(&mid_snap, 256, 256);
    assert_eq!(
        mid_prepared.fog_texels[(8 * w + 2) as usize],
        0,
        "unexplored fog_smooth cell must remain 0"
    );
    let mid_val = mid_prepared.fog_texels[(8 * w + 12) as usize];
    assert!(
        (185..=198).contains(&mid_val),
        "interpolated fog_smooth midpoint should be ~192, got {mid_val}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_fow_fog_ghosts_render_dimmed_hologram_cpu_and_gpu_parity() {
    let w = 20_u32;
    let h = 16_u32;
    let mut fog = RenderFogGrid::filled(w, h, 1.0, FogVisibility::Explored);
    for y in 0..h {
        for x in 15..w {
            fog.cells[(y * w + x) as usize] = FogVisibility::Unexplored as u8;
        }
    }

    let base_snap = RenderSnapshot {
        tick: Tick(50),
        time_secs: 3.0,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([10.0, 8.0], 16.0),
        dpi_scale: 1.0,
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; (w * h) as usize],
        fog: Some(fog),
        ..RenderSnapshot::default()
    };

    let mut ghost_snap = base_snap.clone();
    ghost_snap.fog_ghosts = vec![
        RenderFogGhost {
            unit_type: UnitTypeId(1),
            code_name: "core:command_center".to_owned(),
            team: TeamId(1),
            pos: [5.5, 8.0],
            radius: 1.4,
            is_complete: true,
        },
        RenderFogGhost {
            unit_type: UnitTypeId(10),
            code_name: "land_factory_t1".to_owned(),
            team: TeamId(2),
            pos: [10.5, 8.0],
            radius: 1.2,
            is_complete: false,
        },
        // Placed deep inside unexplored strip (x=17.5): must NEVER leak through pitch-black shroud!
        RenderFogGhost {
            unit_type: UnitTypeId(1),
            code_name: "command_center".to_owned(),
            team: TeamId(1),
            pos: [17.5, 8.0],
            radius: 1.2,
            is_complete: true,
        },
    ];

    let prepared = prepare_frame(&ghost_snap, 320, 256);
    assert!(prepared.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert!(prepared.within_budgets());

    let ghost_instances = prepared
        .instances
        .iter()
        .filter(|inst| inst.kind() == KIND_FOG_GHOST)
        .count();
    assert_eq!(ghost_instances, 3, "expected 3 KIND_FOG_GHOST instances");
    // Verify ZERO ground shadow, ZERO rotating turret, ZERO live HP bar overlays emitted for ghosts!
    assert_eq!(
        prepared
            .instances
            .iter()
            .filter(|inst| matches!(
                inst.kind(),
                batch::KIND_TURRET | batch::KIND_SHADOW_GLOW | batch::KIND_OVERLAY
            ))
            .count(),
        0,
        "fog ghosts must NEVER emit rotating turrets, ground shadows, or live HP bar overlays"
    );

    let (sw_base, _) = render_snapshot_software(&base_snap, 320, 256);
    let (sw_ghost, _) = render_snapshot_software(&ghost_snap, 320, 256);
    let (hw_base, _) = render_snapshot_to_rgba(&base_snap, 320, 256).expect("base GPU render");
    let (hw_ghost, gpu_stats) =
        render_snapshot_to_rgba(&ghost_snap, 320, 256).expect("ghost GPU render");
    assert!(gpu_stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    assert!(gpu_stats.vram_estimate_bytes < u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024);

    for (label, base, with_ghosts) in [("CPU", &sw_base, &sw_ghost), ("GPU", &hw_base, &hw_ghost)] {
        // Count changed pixels around the two explored ghosts (x in 56..204, y in 92..164).
        let mut changed_px = 0_usize;
        let mut blue_gain_sum = 0_i64;
        for y in 92..164 {
            for x in 56..204 {
                let b = sample_rgba(base, 320, x, y);
                let g = sample_rgba(with_ghosts, 320, x, y);
                let delta = b[0].abs_diff(g[0]) + b[1].abs_diff(g[1]) + b[2].abs_diff(g[2]);
                if delta >= 10 {
                    changed_px += 1;
                    blue_gain_sum += i64::from(g[2]) - i64::from(b[2]);
                }
            }
        }
        assert!(
            changed_px >= 120,
            "{label}: explored fog ghosts must render visibly on screen (changed_px={changed_px})"
        );
        assert!(
            blue_gain_sum > 0,
            "{label}: fog ghosts should impart cool cyan/slate hologram tint (blue_gain_sum={blue_gain_sum})"
        );

        // Verify ghost placed inside Unexplored strip (x >= 260 on 320px screen -> world x >= 16.25)
        // stays 100% pitch black RGB (0, 0, 0)!
        for y in 96..160 {
            for x in 264..312 {
                let px = sample_rgba(with_ghosts, 320, x, y);
                assert_eq!(
                    (px[0], px[1], px[2]),
                    (0, 0, 0),
                    "{label}: ghost inside unexplored shroud leaked at ({x},{y}): {px:?}"
                );
            }
        }
    }

    // Verify GPU/CPU parity on the fog-ghost hologram shader!
    let total_diff: u64 = sw_ghost
        .as_chunks::<4>()
        .0
        .iter()
        .zip(hw_ghost.as_chunks::<4>().0.iter())
        .map(|(a, b)| {
            u64::from(a[0].abs_diff(b[0]))
                + u64::from(a[1].abs_diff(b[1]))
                + u64::from(a[2].abs_diff(b[2]))
        })
        .sum();
    #[allow(clippy::cast_precision_loss)]
    let mean_diff = total_diff as f64 / (320.0 * 256.0 * 3.0);
    assert!(
        mean_diff < 3.5,
        "GPU (used_gpu={}) and CPU fog-ghost rendering diverged: mean_diff={mean_diff:.3}",
        gpu_stats.used_gpu
    );
}
