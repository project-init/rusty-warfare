//! Stage 2A regression tests covering all verified `rw-render` red-team fixes (#335 / #339).

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::f32::consts::PI;

use rw_render::{
    Camera2D, ChassisShape, MAX_MOD_PNG_FILE_BYTES, RenderBudgetError, RenderError, RenderMapProp,
    RenderPropKind, RenderQuality, RenderShield, RenderSnapshot, RenderTurret, RenderUnit,
    RenderWreck, UnitAtlas, batch, decode_png_to_rgba, interpolate_snapshots,
    load_png_file_to_rgba, prepare_frame, reload_unit_atlas_from_registry,
    reload_unit_atlas_with_mods, render_snapshot_software, render_snapshot_to_rgba,
    unit_atlas::FIRST_CUSTOM_TILE,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, ChassisSilhouette, Fixed, MoveDomain, PERF_BUDGETS, Rgba8,
    StrategicIcon, TeamId, TerrainKind, Tick, TrailStyle, UnitId, UnitProto, UnitTraitsProto,
    UnitTypeId, UnitVisualProto,
};

fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = png_crc32(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Crafts a minimal valid PNG header claiming arbitrary IHDR dimensions (`width x height`)
/// without allocating the image buffer — simulating a community mod PNG decompression bomb.
fn craft_ihdr_bomb_png(width: u32, height: u32) -> Vec<u8> {
    let mut png = Vec::new();
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_png_chunk(&mut png, *b"IHDR", &ihdr);
    push_png_chunk(
        &mut png,
        *b"IDAT",
        &[0x78, 0x9C, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    );
    push_png_chunk(&mut png, *b"IEND", &[]);
    png
}

fn encode_solid_rgba_png(w: u32, h: u32, color: [u8; 4]) -> Result<Vec<u8>, png::EncodingError> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    let mut pixels = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for _ in 0..(w as usize * h as usize) {
        pixels.extend_from_slice(&color);
    }
    writer.write_image_data(&pixels)?;
    drop(writer);
    Ok(out)
}

fn make_mod_proto(id: u16, code_name: &str) -> UnitProto {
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
        traits: UnitTraitsProto::default(),
    }
}

use crate::{TestTempDir, sample_rgba};

#[test]
fn w14_unit_atlas_u16_wraps_cleanly_past_tile_255_for_many_custom_mods() {
    // 1. Procedural custom registration (>33 units = >66 tiles, exhausting 190..256).
    let mut atlas = UnitAtlas::generate_default();
    let visual = make_mod_proto(500, "pack:unit").visual;
    let mut overflow_chassis_tiles = HashSet::new();
    let mut overflow_turret_tiles = HashSet::new();

    for i in 0..64_u32 {
        let slug = format!("mega_pack:custom_unit_{i:03}");
        let entry = atlas.register_custom_unit(&slug, &visual);
        let turret = entry
            .turret_tile
            .expect("procedural custom unit must assign turret tile");
        assert!(
            entry.chassis_tile >= FIRST_CUSTOM_TILE,
            "unit {i} chassis tile {} must stay inside custom pool",
            entry.chassis_tile
        );
        assert!(
            turret >= FIRST_CUSTOM_TILE,
            "unit {i} turret tile {turret} must stay inside custom pool"
        );
        assert_ne!(
            entry.chassis_tile, turret,
            "unit {i} turret must NEVER overwrite its own hull tile ({})",
            entry.chassis_tile
        );
        if i >= 52 {
            overflow_chassis_tiles.insert(entry.chassis_tile);
            overflow_turret_tiles.insert(turret);
        }
    }
    assert!(
        overflow_chassis_tiles.len() >= 6,
        "overflowed procedural chassis tiles must wrap across custom pool, not saturate at 255 (got {overflow_chassis_tiles:?})"
    );
    assert!(
        overflow_turret_tiles.len() >= 6,
        "overflowed procedural turret tiles must wrap across custom pool, not saturate at 255 (got {overflow_turret_tiles:?})"
    );

    // 2. Custom RGBA hull + turret registration (>55 units, testing `allocate_custom_tile`).
    let mut rgba_atlas = UnitAtlas::generate_default();
    let solid_hull = vec![200_u8; 8 * 8 * 4];
    let solid_turret = vec![120_u8; 8 * 8 * 4];
    let mut overflow_rgba_hulls = HashSet::new();
    let mut overflow_rgba_turrets = HashSet::new();

    for i in 0..64_u32 {
        let slug = format!("png_pack:striker_{i:03}");
        let entry = rgba_atlas.register_custom_unit_rgba(
            &slug,
            &solid_hull,
            8,
            8,
            Some((&solid_turret, 8, 8)),
            None,
        );
        let turret = entry
            .turret_tile
            .expect("RGBA custom unit with turret must assign turret tile");
        assert!(entry.chassis_tile >= FIRST_CUSTOM_TILE);
        assert!(turret >= FIRST_CUSTOM_TILE);
        assert_ne!(
            entry.chassis_tile, turret,
            "RGBA unit {i} turret must NEVER overwrite its own hull tile ({})",
            entry.chassis_tile
        );
        if i >= 52 {
            overflow_rgba_hulls.insert(entry.chassis_tile);
            overflow_rgba_turrets.insert(turret);
        }
    }
    assert!(
        overflow_rgba_hulls.len() >= 6,
        "overflowed RGBA hull tiles must spread across 190..256 (got {overflow_rgba_hulls:?})"
    );
    assert!(
        overflow_rgba_turrets.len() >= 6,
        "overflowed RGBA turret tiles must spread across 190..256 (got {overflow_rgba_turrets:?})"
    );
}

#[test]
fn w14_png_decoder_rejects_decompression_bombs_and_oversized_files() {
    let _atlas_lock = crate::lock_global_atlas();
    // 1. 32768x32768 PNG header bomb (would allocate 4 GiB+ without header guard).
    let bomb_32k = craft_ihdr_bomb_png(32_768, 32_768);
    let err = decode_png_to_rgba(&bomb_32k).expect_err("32768x32768 PNG bomb must be rejected");
    assert!(
        err.contains("2048") || err.contains("exceed"),
        "expected dimension limit error, got: {err}"
    );

    // 2. Just-over-limit 2049x64 PNG must be rejected.
    let bomb_2049 = craft_ihdr_bomb_png(2_049, 64);
    assert!(
        decode_png_to_rgba(&bomb_2049).is_err(),
        "2049x64 PNG must be rejected"
    );

    // 3. Oversized file (> 8 MiB) on disk must be rejected before reading into memory.
    let tmp_dir = TestTempDir::new("rw_w14_png_guard");
    let oversized_path = tmp_dir.path().join("oversized.png");
    let bomb_path = tmp_dir.path().join("bomb_32k.png");

    let oversized_file = std::fs::File::create(&oversized_path).expect("create oversized file");
    oversized_file
        .set_len(MAX_MOD_PNG_FILE_BYTES + 1)
        .expect("set oversized sparse length");
    drop(oversized_file);

    let size_err = load_png_file_to_rgba(&oversized_path)
        .expect_err("files larger than 8 MiB must be rejected before read");
    assert!(
        size_err.contains("8 MiB") || size_err.contains("exceeds maximum"),
        "expected 8 MiB file-size error, got: {size_err}"
    );

    // 4. `reload_unit_atlas_from_registry` collects bomb error into `sprite_warnings` safely.
    std::fs::write(&bomb_path, &bomb_32k).expect("write bomb png");
    let proto = make_mod_proto(601, "evil_mod:bomb_tank");
    let (atlas, warnings) =
        reload_unit_atlas_from_registry(&[proto], &[(UnitTypeId(601), bomb_path.clone())], &[]);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("evil_mod:bomb_tank") && w.contains("2048")),
        "reload_unit_atlas_from_registry must report PNG bomb in sprite_warnings (got {warnings:?})"
    );
    assert!(
        atlas.entry_by_slug("evil_mod:bomb_tank").is_some(),
        "mod unit must still receive safe procedural fallback entry when PNG is rejected"
    );
}

#[test]
fn w14_live_render_to_view_does_not_hard_fail_at_high_res_while_render_to_rgba_enforces_budgets() {
    let snap = RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        ..RenderSnapshot::default()
    };

    // Apple 6K (6016x3384) and dual-4K (7680x2160) exceed the 150 MiB desktop benchmark budget.
    let prepared_6k = prepare_frame(&snap, 6016, 3384);
    assert!(
        !prepared_6k.within_budgets(),
        "6016x3384 VRAM estimate should exceed 150 MiB benchmark limit"
    );
    let prepared_dual4k = prepare_frame(&snap, 7680, 2160);
    assert!(
        !prepared_dual4k.within_budgets(),
        "7680x2160 VRAM estimate should exceed 150 MiB benchmark limit"
    );

    // Strict offscreen/benchmark API MUST still reject >150 MiB VRAM budgets.
    let err = render_snapshot_to_rgba(&snap, 6016, 3384)
        .expect_err("render_snapshot_to_rgba must strictly enforce PERF_BUDGETS");
    assert!(
        matches!(
            err,
            RenderError::Budget(RenderBudgetError::VramBudgetExceeded { .. })
        ),
        "expected VramBudgetExceeded, got {err:?}"
    );

    // Live `render_to_view` MUST log a warning and succeed rather than freezing the window blank!
    crate::run_headless_gpu_test(|renderer| {
        let max_dim = renderer.device().limits().max_texture_dimension_2d;
        // 4096x4096 framebuffer estimate = 128 MiB + ~25 MiB static = ~153 MiB >= 150 MiB.
        if max_dim >= 4096 {
            let over_budget_prep = prepare_frame(&snap, 4096, 4096);
            assert!(!over_budget_prep.within_budgets());

            let rgba_err = renderer
                .render_to_rgba(&snap, 4096, 4096)
                .expect_err("render_to_rgba must remain strictly budget-checked");
            assert!(matches!(
                rgba_err,
                RenderError::Budget(RenderBudgetError::VramBudgetExceeded { .. })
            ));

            let tex = renderer.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("rw-w14-live-view-test"),
                size: wgpu::Extent3d {
                    width: 4096,
                    height: 4096,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let stats = renderer
                .render_to_view(&view, &snap, 4096, 4096)
                .expect("live render_to_view must NEVER hard-fail when VRAM exceeds 150 MiB");
            assert!(stats.used_gpu);
            assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
        }
        Ok(())
    });
}

#[test]
fn w14_unit_atlas_namespace_isolation_prevents_my_mod_tank_from_overwriting_core_tank() {
    let _atlas_lock = crate::lock_global_atlas();
    let baseline = UnitAtlas::generate_default();
    let vanilla_tank = baseline
        .entry_by_slug("core:tank")
        .expect("core:tank must resolve to vanilla tank")
        .clone();
    let vanilla_hull_px = baseline.extract_tile_rgba(vanilla_tank.chassis_tile);
    let vanilla_turret_px = baseline.extract_tile_rgba(
        vanilla_tank
            .turret_tile
            .expect("vanilla tank has turret tile"),
    );

    // Unregistered `my_mod:tank` MUST NOT falsely resolve to vanilla `tank`.
    assert!(
        baseline.entry_by_slug("my_mod:tank").is_none(),
        "unregistered non-core namespace must not alias vanilla tank"
    );

    // 1. Direct custom RGBA registration for `my_mod:tank` must leave `core:tank` untouched.
    let mut atlas = UnitAtlas::generate_default();
    let magenta_hull = [255_u8, 0, 220, 255].repeat(32 * 32);
    let yellow_turret = [255_u8, 240, 0, 255].repeat(32 * 32);
    let mod_entry = atlas.register_custom_unit_rgba(
        "my_mod:tank",
        &magenta_hull,
        32,
        32,
        Some((&yellow_turret, 32, 32)),
        None,
    );
    assert!(mod_entry.chassis_tile >= FIRST_CUSTOM_TILE);
    assert_ne!(mod_entry.chassis_tile, vanilla_tank.chassis_tile);
    assert_ne!(mod_entry.turret_tile, vanilla_tank.turret_tile);

    let after_core = atlas
        .entry_by_slug("core:tank")
        .expect("core:tank must still exist");
    let after_bare = atlas
        .entry_by_slug("tank")
        .expect("bare tank must still exist");
    assert_eq!(after_core.chassis_tile, vanilla_tank.chassis_tile);
    assert_eq!(after_core.turret_tile, vanilla_tank.turret_tile);
    assert_eq!(after_bare.chassis_tile, vanilla_tank.chassis_tile);
    assert_eq!(
        atlas.extract_tile_rgba(after_core.chassis_tile),
        vanilla_hull_px
    );
    assert_eq!(
        atlas.extract_tile_rgba(after_core.turret_tile.expect("turret")),
        vanilla_turret_px
    );

    // 2. `reload_unit_atlas_with_mods` must also keep `my_mod:tank` isolated from `core:tank`.
    let reloaded = reload_unit_atlas_with_mods(
        &[("my_mod:tank".to_owned(), magenta_hull.clone(), 32, 32)],
        &[("my_mod:tank".to_owned(), yellow_turret.clone(), 32, 32)],
    );
    let r_core = reloaded.entry_by_slug("core:tank").expect("core:tank");
    let r_mod = reloaded.entry_by_slug("my_mod:tank").expect("my_mod:tank");
    assert_eq!(r_core.chassis_tile, vanilla_tank.chassis_tile);
    assert_eq!(r_core.turret_tile, vanilla_tank.turret_tile);
    assert_ne!(r_mod.chassis_tile, vanilla_tank.chassis_tile);
    assert!(r_mod.turret_tile.expect("mod turret") >= FIRST_CUSTOM_TILE);

    // 3. `reload_unit_atlas_from_registry` with a turret-only mod PNG on `my_mod:tank`
    //    (no hull PNG) MUST register a new procedural hull for `my_mod:tank` and attach the
    //    custom turret to `my_mod:tank` WITHOUT mutating vanilla `core:tank`!
    let tmp_dir = crate::TestTempDir::new("rw_w14_ns_test");
    let turret_png_path = tmp_dir.path().join("mod_tank_turret.png");
    std::fs::write(
        &turret_png_path,
        encode_solid_rgba_png(16, 16, [255, 220, 0, 255]).expect("encode turret png"),
    )
    .expect("write turret png");

    let mod_tank = make_mod_proto(777, "my_mod:tank");
    let (reg_atlas, warnings) = reload_unit_atlas_from_registry(
        &[mod_tank],
        &[],
        &[(UnitTypeId(777), turret_png_path.clone())],
    );
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    let reg_core = reg_atlas.entry_by_slug("core:tank").expect("core:tank");
    let reg_mod = reg_atlas.entry_by_slug("my_mod:tank").expect("my_mod:tank");
    assert_eq!(reg_core.chassis_tile, vanilla_tank.chassis_tile);
    assert_eq!(reg_core.turret_tile, vanilla_tank.turret_tile);
    assert_eq!(
        reg_atlas.extract_tile_rgba(reg_core.turret_tile.expect("core turret")),
        vanilla_turret_px
    );
    assert!(reg_mod.chassis_tile >= FIRST_CUSTOM_TILE);
    assert!(reg_mod.turret_tile.expect("mod turret") >= FIRST_CUSTOM_TILE);
    assert_ne!(reg_mod.turret_tile, reg_core.turret_tile);
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_unit_domain_z_sort_draws_air_over_ground_turret_and_sub_under_surface() {
    // Deliberately submit units in worst raw order: Air first, Ground second, Submerged last!
    let air_gunship = RenderUnit {
        id: UnitId::new(1, 0),
        code_name: "core:bomber".to_owned(),
        team: TeamId(0),
        pos: [16.0, 16.0],
        altitude: 0.0,
        heading: 0.0,
        radius: 1.4,
        domain: MoveDomain::Air,
        chassis_shape: ChassisShape::Bomber,
        primary_color: Rgba8::from_rgb(0x10, 0x70, 0xFF),
        accent_color: Rgba8::from_rgb(0x00, 0xF5, 0xFF),
        ..Default::default()
    };
    let ground_tank = RenderUnit {
        id: UnitId::new(2, 0),
        code_name: "core:heavy_tank".to_owned(),
        team: TeamId(1),
        pos: [16.0, 16.0],
        altitude: 0.0,
        heading: 0.0,
        radius: 1.2,
        domain: MoveDomain::Land,
        chassis_shape: ChassisShape::HeavyTank,
        primary_color: Rgba8::from_rgb(0x80, 0x10, 0x10),
        secondary_color: Rgba8::from_rgb(0xFF, 0x20, 0x20),
        accent_color: Rgba8::from_rgb(0xFF, 0x10, 0x10),
        turrets: vec![RenderTurret {
            offset: [0.0, 0.0],
            angle: 0.0,
            barrel_length: 1.6,
            barrel_width: 0.35,
            barrel_count: 2,
            accent_color: Rgba8::from_rgb(0xFF, 0x15, 0x15),
            ..Default::default()
        }],
        ..Default::default()
    };
    let submerged_sub = RenderUnit {
        id: UnitId::new(3, 0),
        code_name: "core:attack_submarine".to_owned(),
        team: TeamId(2),
        pos: [16.0, 16.0],
        altitude: 0.0,
        heading: 0.0,
        radius: 1.1,
        domain: MoveDomain::Naval,
        chassis_shape: ChassisShape::Submarine,
        is_submerged: true,
        accent_color: Rgba8::from_rgb(0x20, 0xFF, 0x40),
        ..Default::default()
    };

    let snap = RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([16.0, 16.0], 40.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![air_gunship, ground_tank, submerged_sub],
        ..RenderSnapshot::default()
    };

    let atlas = UnitAtlas::generate_default();
    let sub_tile = atlas
        .entry_by_slug("attack_submarine")
        .expect("sub")
        .chassis_tile;
    let tank_tile = atlas
        .entry_by_slug("heavy_tank")
        .expect("tank")
        .chassis_tile;
    let bomber_tile = atlas.entry_by_slug("bomber").expect("bomber").chassis_tile;

    let prepared = prepare_frame(&snap, 256, 256);
    assert!(
        prepared.draw_calls <= 10,
        "draw_calls={} should stay <= 10",
        prepared.draw_calls
    );

    let unit_slice = &prepared.instances
        [prepared.ranges.unit_hulls.start as usize..prepared.ranges.unit_hulls.end as usize];
    let kinds_and_sub: Vec<(u8, u8)> = unit_slice
        .iter()
        .map(|inst| (inst.kind(), inst.subkind()))
        .collect();

    let sub_pos = kinds_and_sub
        .iter()
        .position(|&(k, s)| k == batch::KIND_UNIT_HULL && s == sub_tile)
        .expect("sub hull emitted");
    let tank_hull_pos = kinds_and_sub
        .iter()
        .position(|&(k, s)| k == batch::KIND_UNIT_HULL && s == tank_tile)
        .expect("tank hull emitted");
    let tank_turret_pos = kinds_and_sub
        .iter()
        .position(|&(k, _)| k == batch::KIND_TURRET)
        .expect("tank turret emitted");
    let bomber_pos = kinds_and_sub
        .iter()
        .position(|&(k, s)| k == batch::KIND_UNIT_HULL && s == bomber_tile)
        .expect("bomber hull emitted");

    assert!(
        sub_pos < tank_hull_pos,
        "submerged submarine ({sub_pos}) must render BEFORE ground tank hull ({tank_hull_pos})"
    );
    assert!(
        tank_hull_pos < tank_turret_pos,
        "tank hull ({tank_hull_pos}) must render BEFORE its own turret ({tank_turret_pos})"
    );
    assert!(
        tank_turret_pos < bomber_pos,
        "ground tank turret ({tank_turret_pos}) must render BEFORE overhead aircraft hull ({bomber_pos})"
    );

    // Visual pixel verification: rendering air bomber + ground tank at identical center must show
    // cyan-tinted bomber pixels on top of the red ground tank turret!
    let (rgba, stats) = render_snapshot_software(&snap, 256, 256);
    assert!(stats.draw_calls <= 10);
    let mut cyan_over_red_pixels = 0_usize;
    let mut red_dominant_pixels = 0_usize;
    for y in 112..144_u32 {
        for x in 112..144_u32 {
            let p = sample_rgba(&rgba, 256, x, y);
            if p[2] > p[0].saturating_add(30) {
                cyan_over_red_pixels += 1;
            }
            if p[0] > p[2].saturating_add(40) {
                red_dominant_pixels += 1;
            }
        }
    }
    assert!(
        cyan_over_red_pixels > red_dominant_pixels,
        "overhead cyan bomber must visually occlude ground red tank turret at overlap center (cyan={cyan_over_red_pixels}, red={red_dominant_pixels})"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_flat_ground_props_draw_before_walker_legs_shadows_and_wrecks() {
    let crater = RenderMapProp {
        pos: [16.0, 16.0],
        kind: RenderPropKind::Crater,
        scale: 1.6,
        variant: 0,
    };
    let snow_drift = RenderMapProp {
        pos: [14.0, 16.0],
        kind: RenderPropKind::SnowDrift,
        scale: 1.0,
        variant: 1,
    };
    let marsh_reeds = RenderMapProp {
        pos: [18.0, 16.0],
        kind: RenderPropKind::MarshReeds,
        scale: 1.0,
        variant: 2,
    };
    let piling = RenderMapProp {
        pos: [16.0, 14.0],
        kind: RenderPropKind::BridgePiling,
        scale: 1.0,
        variant: 0,
    };
    let pine = RenderMapProp {
        pos: [20.0, 16.0],
        kind: RenderPropKind::PineTree,
        scale: 1.0,
        variant: 0,
    };
    let peak = RenderMapProp {
        pos: [12.0, 16.0],
        kind: RenderPropKind::MountainPeak,
        scale: 1.0,
        variant: 0,
    };
    let boulder = RenderMapProp {
        pos: [16.0, 19.0],
        kind: RenderPropKind::Boulder,
        scale: 1.0,
        variant: 0,
    };

    let walker_mech = RenderUnit {
        id: UnitId::new(10, 0),
        code_name: "core:experimental_spider".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.35,
        domain: MoveDomain::Land,
        chassis_shape: ChassisShape::Spider,
        is_walker: true,
        speed: 2.5,
        walk_phase_rad: 0.75,
        primary_color: Rgba8::from_rgb(0xEE, 0xF5, 0xFF),
        accent_color: Rgba8::from_rgb(0x00, 0xFF, 0xFF),
        ..Default::default()
    };
    let wreck = RenderWreck {
        code_name: None,
        pos: [14.0, 16.0],
        heading: 0.4,
        radius: 1.0,
        chassis_shape: ChassisShape::Tank,
        smoke_intensity: 0.7,
    };

    let snap = RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([16.0, 16.0], 36.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        props: vec![pine, crater, peak, snow_drift, boulder, marsh_reeds, piling],
        units: vec![walker_mech.clone()],
        wrecks: vec![wreck],
        ..RenderSnapshot::default()
    };

    let prepared = prepare_frame(&snap, 256, 256);
    assert!(prepared.ranges.ground_and_props_contiguous());
    assert_eq!(
        prepared.ranges.ground_props_alpha.len(),
        4,
        "exactly the 4 flat ground props (Crater, SnowDrift, MarshReeds, BridgePiling) belong in ground_props_alpha"
    );
    assert_eq!(
        prepared.ranges.map_props_alpha.len(),
        3,
        "exactly the 3 elevated props (PineTree, MountainPeak, Boulder) belong in map_props_alpha"
    );
    assert!(
        prepared.ranges.ground_props_alpha.end <= prepared.ranges.ground_alpha.start,
        "flat ground props must finish strictly BEFORE ground_alpha (walker legs, wrecks, shadows)"
    );
    assert!(
        prepared.ranges.ground_alpha.end <= prepared.ranges.map_props_alpha.start,
        "ground_alpha must finish strictly BEFORE tall/elevated map_props_alpha"
    );
    assert!(
        prepared.draw_calls <= 10,
        "coalesced ground+props pass must keep draw_calls <= 10 (got {})",
        prepared.draw_calls
    );

    // Visual pixel verification: a spider walking over a crater must visibly show its bright cyan
    // articulated walker legs (`SUB_WALKER_LEGS`) ON TOP of the crater (not buried beneath it!).
    let crater_only = RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([16.0, 16.0], 48.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        props: vec![crater],
        ..RenderSnapshot::default()
    };
    let mut crater_with_walker = crater_only.clone();
    crater_with_walker.units = vec![walker_mech];

    let (base_rgba, _) = render_snapshot_software(&crater_only, 256, 256);
    let (with_legs_rgba, _) = render_snapshot_software(&crater_with_walker, 256, 256);

    // Check ring outside the torso hull (`r ~ 1.35 * 1.28 * 48 ≈ 83px` radius; check 55..98px ring
    // where spider legs extend over the crater!).
    let mut visible_leg_pixels = 0_usize;
    for y in 32..224_u16 {
        for x in 32..224_u16 {
            let dx = f32::from(x) - 128.0;
            let dy = f32::from(y) - 128.0;
            let dist = dx.hypot(dy);
            if (58.0..=104.0).contains(&dist) {
                let a = sample_rgba(&base_rgba, 256, u32::from(x), u32::from(y));
                let b = sample_rgba(&with_legs_rgba, 256, u32::from(x), u32::from(y));
                let diff = i32::from(b[0].abs_diff(a[0]))
                    + i32::from(b[1].abs_diff(a[1]))
                    + i32::from(b[2].abs_diff(a[2]));
                if diff > 45 {
                    visible_leg_pixels += 1;
                }
            }
        }
    }
    assert!(
        visible_leg_pixels > 40,
        "mech/spider walker legs must render visibly ON TOP of the crater (visible_leg_pixels={visible_leg_pixels})"
    );
}

#[test]
fn w14_interpolate_snapshots_guards_nan_and_interpolates_shields_by_unit_id() {
    let uid = UnitId::new(42, 1);
    let prev = RenderSnapshot {
        tick: Tick(10),
        time_secs: 1.0,
        camera: Camera2D::new([10.0, 20.0], 18.0),
        units: vec![RenderUnit {
            id: uid,
            pos: [10.0, 20.0],
            altitude: 2.0,
            ..Default::default()
        }],
        shields: vec![RenderShield {
            unit_id: Some(uid),
            pos: [10.0, 19.3],
            radius: 2.0,
            strength_frac: 0.4,
            hit_flash: 0.2,
            hit_angle: 3.0,
            color: CYBERPUNK_HUD.shield_cyan,
        }],
        ..RenderSnapshot::default()
    };
    let curr = RenderSnapshot {
        tick: Tick(11),
        time_secs: 2.0,
        camera: Camera2D::new([20.0, 30.0], 26.0),
        units: vec![RenderUnit {
            id: uid,
            pos: [14.0, 28.0],
            altitude: 2.4,
            ..Default::default()
        }],
        shields: vec![
            RenderShield {
                unit_id: Some(uid),
                pos: [14.0, 27.16],
                radius: 3.0,
                strength_frac: 0.8,
                hit_flash: 1.0,
                hit_angle: -3.0,
                color: CYBERPUNK_HUD.shield_cyan,
            },
            RenderShield {
                unit_id: None,
                pos: [50.0, 60.0],
                radius: 1.8,
                strength_frac: 0.9,
                hit_flash: 0.0,
                hit_angle: 0.5,
                color: CYBERPUNK_HUD.shield_cyan,
            },
        ],
        ..RenderSnapshot::default()
    };

    // 1. Non-finite alpha guards (NaN / +inf -> curr, -inf -> prev; zero NaN propagation!).
    let nan_res = interpolate_snapshots(&prev, &curr, f32::NAN);
    assert!(nan_res.time_secs.is_finite());
    assert!(nan_res.camera.center[0].is_finite() && nan_res.camera.zoom.is_finite());
    assert_eq!(nan_res.tick, curr.tick);
    assert_eq!(nan_res.units[0].pos, curr.units[0].pos);
    assert_eq!(nan_res.shields[0].pos, curr.shields[0].pos);

    let pos_inf = interpolate_snapshots(&prev, &curr, f32::INFINITY);
    assert_eq!(pos_inf.tick, curr.tick);

    let neg_inf = interpolate_snapshots(&prev, &curr, f32::NEG_INFINITY);
    assert_eq!(neg_inf.tick, prev.tick);

    // 2. Smooth midpoint shield interpolation matched by `unit_id`, preserving `unit_id: None` shields.
    let mid = interpolate_snapshots(&prev, &curr, 0.5);
    assert_eq!(mid.shields.len(), 2);
    let s0 = &mid.shields[0];
    assert_eq!(s0.unit_id, Some(uid));
    assert!((s0.pos[0] - 12.0).abs() < 1e-4, "shield x={}", s0.pos[0]);
    assert!((s0.pos[1] - 23.23).abs() < 1e-4, "shield y={}", s0.pos[1]);
    assert!((s0.radius - 2.5).abs() < 1e-4);
    assert!((s0.strength_frac - 0.6).abs() < 1e-4);
    assert!((s0.hit_flash - 0.6).abs() < 1e-4);
    // Shortest arc between +3.0 and -3.0 passes through ±PI (~3.14159), NOT 0.0!
    assert!(
        s0.hit_angle.abs() > PI - 0.05,
        "shield hit_angle must interpolate along shortest arc across ±PI (got {})",
        s0.hit_angle
    );

    let s1 = &mid.shields[1];
    assert_eq!(s1.unit_id, None);
    assert_eq!(s1.pos, [50.0, 60.0]);
}

#[test]
fn w14_structure_pulse_cores_render_in_ordnance_additive_visibly_over_opaque_hulls() {
    let make_silo = |charge: f32| RenderUnit {
        id: UnitId::new(1, 0),
        code_name: "core:nuke_launcher".to_owned(),
        pos: [16.0, 16.0],
        radius: 1.5,
        domain: MoveDomain::Land,
        chassis_shape: ChassisShape::NukeSilo,
        is_structure: true,
        special_charge_frac: charge,
        ..Default::default()
    };
    let extractor = RenderUnit {
        id: UnitId::new(2, 0),
        code_name: "core:extractor_t2".to_owned(),
        pos: [22.0, 16.0],
        radius: 1.3,
        domain: MoveDomain::Land,
        chassis_shape: ChassisShape::Extractor,
        is_structure: true,
        special_charge_frac: 0.9,
        ..Default::default()
    };
    let fabricator = RenderUnit {
        id: UnitId::new(3, 0),
        code_name: "core:fabricator_t2".to_owned(),
        pos: [10.0, 16.0],
        radius: 1.3,
        domain: MoveDomain::Land,
        chassis_shape: ChassisShape::Factory,
        is_structure: true,
        special_charge_frac: 0.8,
        ..Default::default()
    };

    let snap = RenderSnapshot {
        biome: BiomeKind::NeonRidge,
        time_secs: 0.24, // sin(time * 6.5) ≈ +1.0 for peak Nuke Silo core pulse
        camera: Camera2D::new([16.0, 16.0], 32.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        units: vec![make_silo(1.0), extractor, fabricator],
        ..RenderSnapshot::default()
    };

    let prepared = prepare_frame(&snap, 256, 256);
    let underlay_pulses = prepared.instances[prepared.ranges.underlay_additive.start as usize
        ..prepared.ranges.underlay_additive.end as usize]
        .iter()
        .filter(|i| {
            i.kind() == batch::KIND_SHADOW_GLOW && i.subkind() == batch::SUB_STRUCTURE_PULSE
        })
        .count();
    let overlay_pulses = prepared.instances[prepared.ranges.ordnance_additive.start as usize
        ..prepared.ranges.ordnance_additive.end as usize]
        .iter()
        .filter(|i| {
            i.kind() == batch::KIND_SHADOW_GLOW && i.subkind() == batch::SUB_STRUCTURE_PULSE
        })
        .count();
    assert_eq!(
        underlay_pulses, 0,
        "SUB_STRUCTURE_PULSE must not be buried in underlay_additive beneath opaque hulls"
    );
    assert_eq!(
        overlay_pulses, 3,
        "all 3 structure pulse cores (Nuke Silo, Extractor, Fabricator) must emit in ordnance_additive"
    );

    // Pixel proof: a Nuke Silo with high pulse charge produces a bright crimson/amber glowing core
    // directly over the center of its opaque hull compared to a standard Factory with 0 charge!
    let mut silo_snap = snap.clone();
    silo_snap.camera = Camera2D::new([16.0, 16.0], 48.0);
    silo_snap.units = vec![make_silo(1.0)];

    let mut unpulsed_silo = silo_snap.clone();
    // Same exact silo sprite (`core:nuke_launcher`), but using ChassisShape::Tank so no structure pulse fires.
    unpulsed_silo.units[0].chassis_shape = ChassisShape::Tank;
    unpulsed_silo.units[0].special_charge_frac = 0.0;

    let (pulsed_rgba, _) = render_snapshot_software(&silo_snap, 192, 192);
    let (plain_rgba, _) = render_snapshot_software(&unpulsed_silo, 192, 192);

    // Measure RGB brightness strictly INSIDE the opaque Nuke Silo hull (`radius * 1.28 * 48 ≈ 92px`,
    // checking `±44px` around center `96`, covering the dark launch pit + warhead core).
    let mut pulsed_luma = 0_u64;
    let mut plain_luma = 0_u64;
    for y in 52..140_u32 {
        for x in 52..140_u32 {
            let p = sample_rgba(&pulsed_rgba, 192, x, y);
            let q = sample_rgba(&plain_rgba, 192, x, y);
            pulsed_luma += u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]);
            plain_luma += u64::from(q[0]) + u64::from(q[1]) + u64::from(q[2]);
        }
    }
    assert!(
        pulsed_luma > plain_luma + 100_000,
        "Nuke Silo central pulsing core must glow visibly on top of opaque hull interior (pulsed_luma={pulsed_luma}, plain_luma={plain_luma})"
    );
}

#[test]
fn w14_gpu_vs_cpu_negative_coord_terrain_noise_parity() {
    // Ocean waves (`v_across = wx * -0.4695 + wy * 0.8829`), mountain ridges (`wx * 2.1 - wy * 1.2`),
    // and lava flow (`wy * 0.62 - time * 0.08`) feed negative coordinates into `hash21`.
    let w = 24_u32;
    let h = 24_u32;
    let mut terrain = vec![TerrainKind::DeepWater; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if (8..16).contains(&x) {
                terrain[idx] = TerrainKind::MegastructureCliff;
            } else if x >= 16 {
                terrain[idx] = TerrainKind::MoltenSlag;
            }
        }
    }
    let snap = RenderSnapshot {
        tick: Tick(12),
        time_secs: 4.5,
        biome: BiomeKind::NeonRidge,
        camera: Camera2D::new([12.0, 12.0], 20.0),
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        ..RenderSnapshot::default()
    };

    let (cpu_rgba, cpu_stats) = render_snapshot_software(&snap, 160, 160);
    crate::run_headless_gpu_test(|renderer| {
        let (gpu_rgba, gpu_stats) = renderer
            .render_to_rgba(&snap, 160, 160)
            .expect("GPU terrain parity render");
        assert_eq!(gpu_stats.draw_calls, cpu_stats.draw_calls);
        let mut total_abs_diff = 0_u64;
        for (a, b) in cpu_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(gpu_rgba.as_chunks::<4>().0)
        {
            for c in 0..3 {
                total_abs_diff += u64::from(a[c].abs_diff(b[c]));
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let mean_channel_diff = total_abs_diff as f64 / (160.0 * 160.0 * 3.0);
        assert!(
            mean_channel_diff < 3.0,
            "GPU vs CPU negative-coord ocean/cliff/lava terrain parity diverged: mean_channel_diff={mean_channel_diff:.3}"
        );
        Ok(())
    });
}

#[test]
fn w14_swamp_bridges_exclude_water_flag_and_render_without_ocean_beaches_or_foam() {
    let w = 24_u32;
    let h = 24_u32;
    let mut terrain = vec![TerrainKind::IndustrialFloor; (w * h) as usize];
    for y in 0..h {
        for x in 8..16 {
            terrain[(y * w + x) as usize] = TerrainKind::AcidSwamp;
        }
    }
    for y in 10..14 {
        for x in 8..16 {
            terrain[(y * w + x) as usize] = TerrainKind::Bridge;
        }
    }

    let swamp_snap = RenderSnapshot {
        tick: Tick(10),
        time_secs: 1.5,
        biome: BiomeKind::AcidWetlands,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 12.0], 24.0),
        map_width: w,
        map_height: h,
        tile_size: 1.0,
        terrain,
        ..RenderSnapshot::default()
    };

    let prepared = prepare_frame(&swamp_snap, 288, 288);
    let flag_at =
        |tx: u32, ty: u32| -> u8 { prepared.terrain_rgba[((ty * w + tx) as usize) * 4 + 3] };

    for y in 10..14 {
        for x in 8..16 {
            let flags = flag_at(x, y);
            assert_eq!(
                flags & 2,
                0,
                "AcidSwamp bridge ({x},{y}) must NEVER set BRIDGE_FLAG_WATER (flags={flags:#04x})"
            );
            assert_eq!(
                flags & 1,
                0,
                "AcidSwamp bridge ({x},{y}) must NEVER set BRIDGE_FLAG_LAVA (flags={flags:#04x})"
            );
            assert_eq!(
                flags & 4,
                0,
                "horizontal AcidSwamp bridge ({x},{y}) must detect horizontal orientation"
            );
        }
    }
    // Outer guardrails must still trigger along AcidSwamp edges (rows 10 and 13).
    assert_ne!(
        flag_at(12, 10) & 64,
        0,
        "swamp bridge top outer edge must keep guardrail flag"
    );
    assert_ne!(
        flag_at(12, 13) & 128,
        0,
        "swamp bridge bottom outer edge must keep guardrail flag"
    );

    let (rgba, stats) = render_snapshot_software(&swamp_snap, 288, 288);
    assert!(stats.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);

    // Verify ZERO blue ocean pixels and ZERO bright white coastal surf foam pixels!
    let blue_ocean_pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[2] > p[0].saturating_add(25) && p[2] > 90)
        .count();
    let bright_foam_pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 180 && p[1] > 200 && p[2] > 185)
        .count();
    assert_eq!(
        blue_ocean_pixels, 0,
        "AcidSwamp bridge must render ZERO blue ocean water pixels (found {blue_ocean_pixels})"
    );
    assert_eq!(
        bright_foam_pixels, 0,
        "AcidSwamp bridge must render ZERO bright coastal surf foam pixels (found {bright_foam_pixels})"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn named_turret_art_tracks_declared_offsets_and_preserves_gaps() {
    use rw_render::build_unit_atlas_from_registry;
    use std::collections::BTreeMap;

    let _atlas_lock = crate::lock_global_atlas();

    let dir = crate::TestTempDir::new("rw_mounts");
    let red = dir.path().join("red.png");
    let cyan = dir.path().join("cyan.png");
    std::fs::write(&red, encode_solid_rgba_png(8, 8, [255, 0, 0, 255]).unwrap()).unwrap();
    std::fs::write(
        &cyan,
        encode_solid_rgba_png(8, 8, [0, 255, 255, 255]).unwrap(),
    )
    .unwrap();
    let mut unit = make_mod_proto(700, "pack:turrets");
    unit.traits.turrets = ["rail", "aa", "aft", "deck", "fifth"]
        .map(|name| rw_types::TurretProto {
            name: name.to_owned(),
            ..rw_types::TurretProto::default()
        })
        .to_vec();
    let id = unit.id;
    let hull = BTreeMap::from([(id, red.clone())]);
    let paths = BTreeMap::from([
        ((id, "aa".into()), cyan.clone()),
        ((id, "deck".into()), red.clone()),
    ]);
    let (atlas, errors) =
        build_unit_atlas_from_registry(std::slice::from_ref(&unit), &hull, &paths);
    assert!(errors.is_empty(), "{errors:?}");
    let entry = atlas.entry_by_slug(&unit.code_name).unwrap();
    assert_eq!(entry.turret_at(0), None);
    assert_eq!(entry.turret_at(2), None);
    let snap = RenderSnapshot {
        camera: Camera2D::new([8., 8.], 24.),
        units: vec![RenderUnit {
            code_name: unit.code_name.clone(),
            pos: [8., 8.],
            turrets: [-2., -1., 0., 1., 2.]
                .map(|x| RenderTurret {
                    offset: [x, 0.],
                    ..RenderTurret::default()
                })
                .to_vec(),
            ..RenderUnit::default()
        }],
        ..RenderSnapshot::default()
    };
    let frame = rw_render::prepare_frame_with_atlas::<std::collections::hash_map::RandomState>(
        &snap, None, &atlas, 160, 96,
    );
    let guns: Vec<_> = frame
        .instances
        .iter()
        .filter(|i| i.kind() == batch::KIND_TURRET)
        .collect();
    assert_eq!(guns.len(), 2);
    for (gun, slot, x) in [(guns[0], 1, 7.), (guns[1], 3, 9.)] {
        assert_eq!(Some(gun.subkind()), entry.turret_at(slot));
        assert!((gun.transform[0] - x).abs() < 0.001);
    }
    let draw = |handle: &UnitAtlas| {
        rw_render::render_snapshot_software_with_atlas(&snap, handle, 160, 96).0
    };
    let before = draw(&atlas);
    // The legacy desktop bridge supplies resolved paths with no mount names.
    unit.traits.turrets[1].turret_sprite = Some("cyan.png".into());
    unit.traits.turrets[3].turret_sprite = Some("red.png".into());
    let (legacy, errors) = reload_unit_atlas_from_registry(
        std::slice::from_ref(&unit),
        &[(id, red.clone())],
        &[(id, red.clone()), (id, cyan.clone())],
    );
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(before, draw(&legacy));
    unit.traits.turrets[1].name = "zz".into();
    let renamed = BTreeMap::from([
        ((id, "zz".into()), cyan.clone()),
        ((id, "deck".into()), red.clone()),
    ]);
    let (new_atlas, errors) =
        build_unit_atlas_from_registry(std::slice::from_ref(&unit), &hull, &renamed);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(atlas.pixels, new_atlas.pixels);
    assert_eq!(before, draw(&new_atlas));
    let swapped = BTreeMap::from([
        ((id, "zz".into()), red.clone()),
        ((id, "deck".into()), cyan.clone()),
        ((id, "gone".into()), cyan.clone()),
        ((id, "fifth".into()), cyan),
    ]);
    let (changed, errors) = build_unit_atlas_from_registry(&[unit], &hull, &swapped);
    // Only unknown mount `"gone"` warns; slot 4 (`"fifth"`) is now supported with no 4-slot cap!
    assert_eq!(errors.len(), 1, "unexpected warnings: {errors:?}");
    assert!(
        changed
            .entry_by_slug("pack:turrets")
            .and_then(|e| e.turret_at(4))
            .is_some(),
        "slot 4 ('fifth') must be registered without 4-slot cap"
    );
    let after = draw(&changed);
    for x in [56, 104] {
        assert_ne!(
            sample_rgba(&before, 160, x, 48),
            sample_rgba(&after, 160, x, 48)
        );
    }
}

#[test]
fn concurrent_match_atlases_keep_distinct_hulls_and_invalid_art_falls_back() {
    use rw_render::{build_unit_atlas_from_registry, render_snapshot_software_with_atlas};
    use std::collections::BTreeMap;

    let dir = crate::TestTempDir::new("rw_matches");
    let unit = make_mod_proto(702, "pack:shared");
    let snap = RenderSnapshot {
        camera: Camera2D::new([4., 4.], 32.),
        units: vec![RenderUnit {
            code_name: unit.code_name.clone(),
            pos: [4., 4.],
            ..RenderUnit::default()
        }],
        ..RenderSnapshot::default()
    };
    let build = |paths| {
        build_unit_atlas_from_registry(std::slice::from_ref(&unit), &paths, &BTreeMap::new())
    };
    let (fallback, warnings) = build(BTreeMap::new());
    assert!(warnings.is_empty(), "{warnings:?}");
    let path = dir.path().join("hull.png");
    let changed = |bytes: Vec<u8>| {
        std::fs::write(&path, bytes).unwrap();
        build(BTreeMap::from([(unit.id, path.clone())]))
    };
    let (cyan, warnings) = changed(encode_solid_rgba_png(16, 16, [0, 255, 255, 255]).unwrap());
    assert!(warnings.is_empty(), "{warnings:?}");
    let (coral, warnings) = changed(encode_solid_rgba_png(16, 16, [255, 127, 80, 255]).unwrap());
    assert!(warnings.is_empty(), "{warnings:?}");
    let (invalid, warnings) = changed(vec![0; 12]);
    assert_eq!(warnings.len(), 1);
    drop(dir);
    let render = |atlas: &UnitAtlas| render_snapshot_software_with_atlas(&snap, atlas, 96, 96).0;
    let (a, b) = std::thread::scope(|scope| {
        let a = scope.spawn(|| render(&cyan));
        let b = scope.spawn(|| render(&coral));
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_ne!(a, b);
    assert_ne!(a, render(&fallback));
    assert_ne!(b, render(&fallback));
    assert_eq!(render(&invalid), render(&fallback));
    assert_eq!(a, render(&cyan));
}
