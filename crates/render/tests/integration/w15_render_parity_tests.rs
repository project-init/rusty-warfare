//! Wave 15A regression tests for `rw-render`:
//! 1. Seven procedural cyberpunk unit hull + turret sprites & atlas headroom.
//! 2. Live world-space `RenderRangeRing` / `RangeRingKind` rendering on GPU & CPU (0 extra draw calls).
//! 3. `350×350`, `384×384`, `270×80`, and `270×110` large/wide-aspect map budget & far-corner parity.
//! 4. Optional HUD/overlay flags: `trailing_hp_frac`, `always_show_hp_bars`, `show_unit_waypoints`.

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

use rw_render::batch::{KIND_OVERLAY, SUB_RANGE_RING, SUB_STATUS_BAR, SUB_WAYPOINT_CHAIN_SEGMENT};
use rw_render::unit_atlas::{
    ATLAS_DIM, FIRST_CUSTOM_TILE, FIRST_TURRET_TILE, MAX_ATLAS_TILES, TILE_SIZE, TILES_PER_ROW,
    fnv1a_64,
};
use rw_render::{
    Camera2D, ChassisShape, FogVisibility, MuzzleFlashStyle, RangeRingKind, RenderFogGrid,
    RenderQuality, RenderRangeRing, RenderSnapshot, RenderTurret, RenderUnit, RenderWaypointChain,
    UnitAtlas, VANILLA_CORE_UNIT_SLUGS, interpolate_snapshots, prepare_frame,
    render_snapshot_software, render_snapshot_to_rgba, validate_prepared_budgets,
};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, MoveDomain, PERF_BUDGETS, Rgba8, StrategicIcon, TeamId, TerrainKind,
    Tick, TrailStyle, UnitId,
};

const NEW_W15_UNITS: [&str; 7] = [
    "robot_crab",
    "flying_mech",
    "laboratory",
    "mega_tank",
    "tank_destroyer",
    "supply_depot",
    "wall_v",
];

use crate::sample_rgba;

fn tile_opaque_and_hash(atlas: &UnitAtlas, tile_idx: u8) -> (usize, u64) {
    let col = u32::from(tile_idx) % TILES_PER_ROW;
    let row = u32::from(tile_idx) / TILES_PER_ROW;
    let ox = col * TILE_SIZE;
    let oy = row * TILE_SIZE;
    let mut tile_bytes = Vec::with_capacity((TILE_SIZE * TILE_SIZE * 4) as usize);
    let mut opaque = 0_usize;
    for dy in 0..TILE_SIZE {
        for dx in 0..TILE_SIZE {
            let off = (((oy + dy) * ATLAS_DIM + (ox + dx)) * 4) as usize;
            let px = &atlas.pixels[off..off + 4];
            tile_bytes.extend_from_slice(px);
            if px[3] > 200 {
                opaque += 1;
            }
        }
    }
    (opaque, fnv1a_64(&tile_bytes))
}

#[test]
fn w15_seven_new_unit_sprites_unique_tiles_turrets_and_custom_slot_headroom() {
    let atlas = UnitAtlas::generate_default();

    // Verify atlas headroom: 256 total tiles with >= 64 dynamic custom mod slots.
    assert_eq!(MAX_ATLAS_TILES, 256);
    let custom_slots = MAX_ATLAS_TILES.saturating_sub(usize::from(FIRST_CUSTOM_TILE));
    assert!(
        custom_slots >= 64,
        "must preserve >= 64 custom mod slots (FIRST_CUSTOM_TILE={FIRST_CUSTOM_TILE}, slots={custom_slots})"
    );
    assert_eq!(VANILLA_CORE_UNIT_SLUGS.len(), 121);

    let total_builtin_hulls = VANILLA_CORE_UNIT_SLUGS.len();
    assert!(
        total_builtin_hulls <= usize::from(FIRST_TURRET_TILE),
        "built-in hull tiles ({total_builtin_hulls}) must stay below FIRST_TURRET_TILE ({FIRST_TURRET_TILE})"
    );

    // Hash every built-in hull tile to ensure ZERO duplicate silhouettes.
    let mut all_hull_hashes = HashSet::with_capacity(total_builtin_hulls);
    let mut all_hull_tiles = HashSet::with_capacity(total_builtin_hulls);
    for &slug in VANILLA_CORE_UNIT_SLUGS {
        let entry = atlas
            .entry_by_slug(slug)
            .unwrap_or_else(|| panic!("missing built-in unit '{slug}'"));
        assert!(
            entry.chassis_tile < FIRST_TURRET_TILE,
            "built-in unit '{slug}' hull tile {} must be < FIRST_TURRET_TILE ({FIRST_TURRET_TILE})",
            entry.chassis_tile
        );
        assert!(
            all_hull_tiles.insert(entry.chassis_tile),
            "built-in unit '{slug}' shares hull tile {}",
            entry.chassis_tile
        );
        let (opaque_px, hash) = tile_opaque_and_hash(&atlas, entry.chassis_tile);
        assert!(
            opaque_px >= 600,
            "built-in unit '{slug}' hull tile has too few opaque pixels ({opaque_px})"
        );
        assert!(
            all_hull_hashes.insert(hash),
            "built-in unit '{slug}' has duplicate hull tile pixels"
        );
    }

    // Fallback/baseline tiles that none of the 7 new units may alias.
    let baseline_tiles: HashSet<u8> = [
        "tank",
        "heavy_tank",
        "experimental_spider",
        "land_factory_t1",
        "turret_t1",
        "command_center",
    ]
    .iter()
    .map(|slug| {
        atlas
            .entry_by_slug(slug)
            .expect("baseline slug present")
            .chassis_tile
    })
    .collect();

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

    let mut new_hull_tiles = HashSet::new();
    let mut new_turret_tiles = HashSet::new();

    for &slug in &NEW_W15_UNITS {
        let entry = atlas
            .entry_by_slug(slug)
            .unwrap_or_else(|| panic!("new W15 unit '{slug}' missing from atlas"));
        let prefixed = atlas
            .entry_by_slug(&format!("core:{slug}"))
            .unwrap_or_else(|| panic!("prefixed 'core:{slug}' missing from atlas"));
        assert_eq!(entry.chassis_tile, prefixed.chassis_tile);

        let unit = RenderUnit {
            code_name: format!("core:{slug}"),
            ..Default::default()
        };
        let resolved = atlas.resolve_unit(None, &unit);
        assert_eq!(
            resolved.chassis_tile, entry.chassis_tile,
            "resolve_unit for '{slug}' fell back instead of using bespoke tile"
        );
        assert!(
            !baseline_tiles.contains(&entry.chassis_tile),
            "new W15 unit '{slug}' must not alias fallback tile {}",
            entry.chassis_tile
        );
        assert!(
            new_hull_tiles.insert(entry.chassis_tile),
            "new W15 unit '{slug}' must have a unique hull tile"
        );

        let (opaque_px, _) = tile_opaque_and_hash(&atlas, entry.chassis_tile);
        assert!(
            opaque_px >= 900,
            "new W15 unit '{slug}' hull should have rich silhouette detail (opaque_px={opaque_px})"
        );

        match slug {
            "robot_crab" | "flying_mech" | "tank_destroyer" => {
                let turret = entry
                    .turret_tile
                    .unwrap_or_else(|| panic!("armed unit '{slug}' must have a bespoke turret"));
                assert!(
                    (FIRST_TURRET_TILE..FIRST_CUSTOM_TILE).contains(&turret),
                    "'{slug}' turret tile {turret} must lie in {FIRST_TURRET_TILE}..{FIRST_CUSTOM_TILE}"
                );
                assert!(
                    new_turret_tiles.insert(turret),
                    "'{slug}' must have a unique turret tile"
                );
                let (t_opaque, _) = tile_opaque_and_hash(&atlas, turret);
                assert!(
                    t_opaque >= 200,
                    "'{slug}' turret tile must have visible painted geometry (opaque={t_opaque})"
                );
            }
            "mega_tank" => {
                let primary = entry
                    .turret_tile
                    .expect("mega_tank must have primary dual-cannon turret");
                let secondary = entry
                    .secondary_turret_tile
                    .expect("mega_tank must have secondary AA missile pod turret");
                assert!((FIRST_TURRET_TILE..FIRST_CUSTOM_TILE).contains(&primary));
                assert!((FIRST_TURRET_TILE..FIRST_CUSTOM_TILE).contains(&secondary));
                assert_ne!(primary, secondary);
                assert!(new_turret_tiles.insert(primary));
                assert!(new_turret_tiles.insert(secondary));
            }
            "laboratory" | "supply_depot" | "wall_v" => {
                assert!(
                    entry.turret_tile.is_none(),
                    "unarmed structure '{slug}' should not mount a rotating turret"
                );
            }
            _ => unreachable!(),
        }

        // Verify distinct team-tinted HUD thumbnails.
        let thumb_a = atlas.compose_unit_thumbnail_rgba(slug, team_cyan, 48);
        let thumb_b = atlas.compose_unit_thumbnail_rgba(slug, team_magenta, 48);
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
            "new W15 unit '{slug}' thumbnail must display clear team tinting (diff_px={diff_px})"
        );
    }

    // Verify canonical aliases resolve to their matching bespoke entries.
    for &(alias, canonical) in &[
        ("robot_crab_water", "robot_crab"),
        ("robotcrab", "robot_crab"),
        ("mech_flying", "flying_mech"),
        ("mech_flying_landed", "flying_mech"),
        ("mech_flying_takeoff", "flying_mech"),
        ("megatank", "mega_tank"),
        ("tankdestroyer", "tank_destroyer"),
        ("supplydepot", "supply_depot"),
        ("supplydepott2", "supply_depot_t2"),
        ("wall", "wall_v"),
        ("cyber_wall", "wall_v"),
    ] {
        let a = atlas
            .entry_by_slug(alias)
            .unwrap_or_else(|| panic!("alias '{alias}' missing"));
        let c = atlas
            .entry_by_slug(canonical)
            .unwrap_or_else(|| panic!("canonical '{canonical}' missing"));
        assert_eq!(
            a.chassis_tile, c.chassis_tile,
            "alias '{alias}' must resolve to '{canonical}'"
        );
    }

    // Render all 7 new units side-by-side on both GPU and CPU to prove visible crisp output.
    let map_w = 32_u32;
    let map_h = 16_u32;
    let mut units = Vec::with_capacity(NEW_W15_UNITS.len());
    for (idx, &slug) in NEW_W15_UNITS.iter().enumerate() {
        let entry = atlas.entry_by_slug(slug).expect("entry present");
        let mut turrets = Vec::new();
        if entry.turret_tile.is_some() {
            turrets.push(RenderTurret {
                offset: if entry.secondary_turret_tile.is_some() {
                    [0.3, 0.0]
                } else {
                    [0.0, 0.0]
                },
                angle: -0.3,
                barrel_length: 1.0,
                barrel_width: 0.14,
                barrel_count: 2,
                recoil: 0.0,
                muzzle_flash: 0.0,
                muzzle_style: MuzzleFlashStyle::Cannon,
                accent_color: CYBERPUNK_HUD.team_palette[0],
            });
        }
        if entry.secondary_turret_tile.is_some() {
            turrets.push(RenderTurret {
                offset: [-0.3, 0.0],
                angle: 0.25,
                barrel_length: 0.8,
                barrel_width: 0.12,
                barrel_count: 1,
                recoil: 0.0,
                muzzle_flash: 0.0,
                muzzle_style: MuzzleFlashStyle::Missile,
                accent_color: CYBERPUNK_HUD.team_palette[0],
            });
        }
        units.push(RenderUnit {
            id: UnitId::new(u32::try_from(idx + 1).unwrap_or(1), 0),
            code_name: slug.to_owned(),
            team: TeamId(0),
            pos: [4.0 + (idx as f32) * 4.0, 8.0],
            radius: 1.1,
            tier: 2,
            domain: if slug == "flying_mech" {
                MoveDomain::Air
            } else {
                MoveDomain::Land
            },
            chassis_shape: ChassisShape::Tank,
            strategic_icon: StrategicIcon::Tank,
            trail_style: TrailStyle::None,
            accent_color: CYBERPUNK_HUD.team_palette[0],
            turrets,
            ..Default::default()
        });
    }
    let snap = RenderSnapshot {
        tick: Tick(10),
        time_secs: 1.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 8.0], 24.0),
        map_width: map_w,
        map_height: map_h,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize],
        units,
        ..Default::default()
    };

    let (cpu_rgba, cpu_stats) = render_snapshot_software(&snap, 768, 384);
    let (gpu_rgba, gpu_stats) =
        render_snapshot_to_rgba(&snap, 768, 384).expect("GPU render of 7 W15 units");
    assert!(cpu_stats.draw_calls <= 10);
    assert!(gpu_stats.draw_calls <= 10);

    // Check every unit's projected screen center has bright hull pixels on both CPU and GPU.
    for (idx, &slug) in NEW_W15_UNITS.iter().enumerate() {
        let scr = snap
            .camera
            .world_to_screen([4.0 + (idx as f32) * 4.0, 8.0], [768.0, 384.0]);
        let cx = scr[0].round().clamp(32.0, 735.0) as u32;
        let cy = scr[1].round().clamp(32.0, 351.0) as u32;
        let mut cpu_bright = 0_usize;
        let mut gpu_bright = 0_usize;
        for py in (cy - 22)..=(cy + 22) {
            for px in (cx - 22)..=(cx + 22) {
                let cp = sample_rgba(&cpu_rgba, 768, px, py);
                let gp = sample_rgba(&gpu_rgba, 768, px, py);
                if cp[0].max(cp[1]).max(cp[2]) > 90 {
                    cpu_bright += 1;
                }
                if gp[0].max(gp[1]).max(gp[2]) > 90 {
                    gpu_bright += 1;
                }
            }
        }
        assert!(
            cpu_bright >= 40,
            "CPU render for new W15 unit '{slug}' looks blank ({cpu_bright} bright px)"
        );
        assert!(
            gpu_bright >= 40,
            "GPU render for new W15 unit '{slug}' looks blank ({gpu_bright} bright px)"
        );
    }
}

#[test]
fn w15_range_rings_render_visibly_on_gpu_and_cpu_with_zero_extra_draw_calls() {
    let map_w = 64_u32;
    let map_h = 36_u32;
    let view_w = 960_u32;
    let view_h = 540_u32;
    let base_snap = RenderSnapshot {
        tick: Tick(42),
        time_secs: 2.5,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([32.0, 18.0], 15.0),
        map_width: map_w,
        map_height: map_h,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; (map_w * map_h) as usize],
        units: vec![RenderUnit {
            id: UnitId::new(1, 0),
            code_name: "mega_tank".to_owned(),
            team: TeamId(0),
            pos: [32.0, 18.0],
            selected: true,
            hp_frac: 0.9,
            ..Default::default()
        }],
        ..Default::default()
    };

    let base_prep = prepare_frame(&base_snap, view_w, view_h);
    let base_draws = base_prep.draw_calls;
    assert!(
        base_draws <= 10,
        "baseline draw calls ({base_draws}) exceeded 10"
    );

    let ring_specs: [(RangeRingKind, [f32; 2], f32, bool); 6] = [
        (RangeRingKind::Attack, [12.0, 11.0], 5.5, false),
        (RangeRingKind::AntiAir, [32.0, 11.0], 5.5, false),
        (RangeRingKind::BuildRepair, [52.0, 11.0], 5.5, false),
        (RangeRingKind::LaserDefense, [20.0, 26.0], 5.5, false),
        (RangeRingKind::AntiNuke, [44.0, 26.0], 6.0, true),
        (RangeRingKind::Shield, [32.0, 26.0], 4.5, false),
    ];

    let mut rings_snap = base_snap.clone();
    rings_snap.range_rings = ring_specs
        .iter()
        .map(|&(kind, pos, radius_tiles, dashed)| RenderRangeRing {
            pos,
            radius_tiles,
            kind,
            dashed,
            alpha: 0.95,
        })
        .collect();

    let rings_prep = prepare_frame(&rings_snap, view_w, view_h);
    validate_prepared_budgets(&rings_prep).expect("range rings frame passes budgets");
    assert_eq!(
        rings_prep.draw_calls, base_draws,
        "adding RenderRangeRing instances must add ZERO extra draw calls"
    );
    assert!(rings_prep.draw_calls <= 10);

    let ov = &rings_prep.ranges.overlays_alpha;
    let ring_inst_count = rings_prep.instances[(ov.start as usize)..(ov.end as usize)]
        .iter()
        .filter(|inst| inst.kind() == KIND_OVERLAY && inst.subkind() == SUB_RANGE_RING)
        .count();
    assert_eq!(
        ring_inst_count, 6,
        "expected exactly 6 SUB_RANGE_RING overlay instances"
    );

    let (base_cpu, _) = render_snapshot_software(&base_snap, view_w, view_h);
    let (rings_cpu, _) = render_snapshot_software(&rings_snap, view_w, view_h);
    let (base_gpu, _) =
        render_snapshot_to_rgba(&base_snap, view_w, view_h).expect("GPU baseline render");
    let (rings_gpu, _) =
        render_snapshot_to_rgba(&rings_snap, view_w, view_h).expect("GPU rings render");

    // Verify all 6 rings render crisply with expected neon chromaticity on BOTH CPU and GPU!
    for &(kind, center, radius, _dashed) in &ring_specs {
        let mut cpu_diff_px = 0_usize;
        let mut gpu_diff_px = 0_usize;
        let mut cpu_rgb_sum = [0_i64; 3];
        let mut gpu_rgb_sum = [0_i64; 3];

        // Sample 180 points around the ring perimeter (+ 1px radial neighborhood to catch AA peak).
        for step in 0..180_u32 {
            let angle = (step as f32 / 180.0) * TAU;
            let wx = center[0] + angle.cos() * radius;
            let wy = center[1] + angle.sin() * radius;
            let scr = rings_snap
                .camera
                .world_to_screen([wx, wy], [view_w as f32, view_h as f32]);
            let px = scr[0].round().clamp(1.0, (view_w - 2) as f32) as u32;
            let py = scr[1].round().clamp(1.0, (view_h - 2) as f32) as u32;

            let bc = sample_rgba(&base_cpu, view_w, px, py);
            let rc = sample_rgba(&rings_cpu, view_w, px, py);
            let dc = [
                i64::from(rc[0]) - i64::from(bc[0]),
                i64::from(rc[1]) - i64::from(bc[1]),
                i64::from(rc[2]) - i64::from(bc[2]),
            ];
            if dc[0].abs() + dc[1].abs() + dc[2].abs() > 28 {
                cpu_diff_px += 1;
                cpu_rgb_sum[0] += dc[0].max(0);
                cpu_rgb_sum[1] += dc[1].max(0);
                cpu_rgb_sum[2] += dc[2].max(0);
            }

            let bg = sample_rgba(&base_gpu, view_w, px, py);
            let rg = sample_rgba(&rings_gpu, view_w, px, py);
            let dg = [
                i64::from(rg[0]) - i64::from(bg[0]),
                i64::from(rg[1]) - i64::from(bg[1]),
                i64::from(rg[2]) - i64::from(bg[2]),
            ];
            if dg[0].abs() + dg[1].abs() + dg[2].abs() > 28 {
                gpu_diff_px += 1;
                gpu_rgb_sum[0] += dg[0].max(0);
                gpu_rgb_sum[1] += dg[1].max(0);
                gpu_rgb_sum[2] += dg[2].max(0);
            }
        }

        assert!(
            cpu_diff_px >= 60,
            "CPU range ring {kind:?} not sufficiently visible around perimeter ({cpu_diff_px}/180)"
        );
        assert!(
            gpu_diff_px >= 60,
            "GPU range ring {kind:?} not sufficiently visible around perimeter ({gpu_diff_px}/180)"
        );

        for (backend, rgb) in [("CPU", cpu_rgb_sum), ("GPU", gpu_rgb_sum)] {
            match kind {
                RangeRingKind::Attack => assert!(
                    rgb[0] > rgb[2] * 2,
                    "{backend} Attack ring should be red-orange dominant (rgb={rgb:?})"
                ),
                RangeRingKind::AntiAir | RangeRingKind::Shield => assert!(
                    rgb[1] + rgb[2] > rgb[0] * 2,
                    "{backend} AntiAir ring should be cyan dominant (rgb={rgb:?})"
                ),
                RangeRingKind::BuildRepair => assert!(
                    rgb[1] > rgb[0] && rgb[1] > rgb[2],
                    "{backend} BuildRepair ring should be emerald-green dominant (rgb={rgb:?})"
                ),
                RangeRingKind::LaserDefense => assert!(
                    rgb[2] > rgb[0] * 2,
                    "{backend} LaserDefense ring should be electric-blue dominant (rgb={rgb:?})"
                ),
                RangeRingKind::AntiNuke => assert!(
                    rgb[0] > rgb[2] * 2 && rgb[1] > rgb[2],
                    "{backend} AntiNuke ring should be amber dominant (rgb={rgb:?})"
                ),
            }
        }
    }

    // Verify dashed AntiNuke ring actually modulates brightness around perimeter vs solid ring!
    let mut solid_antinuke_snap = base_snap.clone();
    solid_antinuke_snap.range_rings = vec![RenderRangeRing {
        pos: [44.0, 26.0],
        radius_tiles: 6.0,
        kind: RangeRingKind::AntiNuke,
        dashed: false,
        alpha: 0.95,
    }];
    let (solid_cpu, _) = render_snapshot_software(&solid_antinuke_snap, view_w, view_h);
    let (solid_gpu, _) =
        render_snapshot_to_rgba(&solid_antinuke_snap, view_w, view_h).expect("GPU solid ring");

    let mut cpu_gap_samples = 0_usize;
    let mut gpu_gap_samples = 0_usize;
    for step in 0..180_u32 {
        let angle = (step as f32 / 180.0) * TAU;
        let wx = 44.0 + angle.cos() * 6.0;
        let wy = 26.0 + angle.sin() * 6.0;
        let scr = rings_snap
            .camera
            .world_to_screen([wx, wy], [view_w as f32, view_h as f32]);
        let px = scr[0].round().clamp(1.0, (view_w - 2) as f32) as u32;
        let py = scr[1].round().clamp(1.0, (view_h - 2) as f32) as u32;

        let sc = sample_rgba(&solid_cpu, view_w, px, py);
        let dc = sample_rgba(&rings_cpu, view_w, px, py);
        if i32::from(sc[0]) - i32::from(dc[0]) > 35 {
            cpu_gap_samples += 1;
        }

        let sg = sample_rgba(&solid_gpu, view_w, px, py);
        let dg = sample_rgba(&rings_gpu, view_w, px, py);
        if i32::from(sg[0]) - i32::from(dg[0]) > 35 {
            gpu_gap_samples += 1;
        }
    }
    assert!(
        cpu_gap_samples >= 20,
        "CPU dashed AntiNuke ring must have visible dash gaps vs solid ring (gaps={cpu_gap_samples})"
    );
    assert!(
        gpu_gap_samples >= 20,
        "GPU dashed AntiNuke ring must have visible dash gaps vs solid ring (gaps={gpu_gap_samples})"
    );
}

#[test]
fn w15_large_384_and_wide_aspect_maps_pass_budgets_and_render_far_corners() {
    let map_cases: [(&str, u32, u32, [f32; 2]); 4] = [
        ("many_islands_large_350x350", 350, 350, [334.0, 334.0]),
        ("max_supported_384x384", 384, 384, [368.0, 368.0]),
        ("wide_aspect_270x80", 270, 80, [258.0, 66.0]),
        ("wide_aspect_270x110", 270, 110, [258.0, 96.0]),
    ];

    for (label, map_w, map_h, corner_cam) in map_cases {
        let cell_count = (map_w as usize) * (map_h as usize);
        let mut terrain = vec![TerrainKind::IndustrialFloor; cell_count];
        let mut elevation = vec![1_u8; cell_count];
        let mut road_mask = vec![0_u8; cell_count];

        // Paint distinct MoltenSlag lava basin in the far corner (well past tile 256!)
        // so rendering proves zero 256 coordinate clamping and zero square-map clipping.
        let fx0 = (corner_cam[0] as u32).saturating_sub(8);
        let fx1 = (corner_cam[0] as u32 + 8).min(map_w);
        let fy0 = (corner_cam[1] as u32).saturating_sub(8);
        let fy1 = (corner_cam[1] as u32 + 8).min(map_h);
        for y in fy0..fy1 {
            for x in fx0..fx1 {
                let idx = (y * map_w + x) as usize;
                terrain[idx] = TerrainKind::MoltenSlag;
                elevation[idx] = 0;
            }
        }
        // Add a road strip near the far corner as well.
        for x in fx0.saturating_sub(6)..fx0 {
            let idx = ((fy0 + 2).min(map_h - 1) * map_w + x) as usize;
            road_mask[idx] = 1;
        }

        // Fog grid matching the full non-square or large map extent (2-tile cells).
        let fog_w = map_w.div_ceil(2);
        let fog_h = map_h.div_ceil(2);
        let fog = RenderFogGrid::filled(fog_w, fog_h, 2.0, FogVisibility::Visible);

        // Scatter 160 units across the full map including the far corner.
        let mut units = Vec::with_capacity(160);
        for i in 0..160_u32 {
            let ux = if i < 12 {
                corner_cam[0] - 4.0 + (i % 4) as f32 * 2.5
            } else {
                ((i * 23) % (map_w - 8) + 4) as f32
            };
            let uy = if i < 12 {
                corner_cam[1] - 4.0 + (i / 4) as f32 * 2.5
            } else {
                ((i * 19) % (map_h - 8) + 4) as f32
            };
            units.push(RenderUnit {
                id: UnitId::new(i + 1, 0),
                code_name: NEW_W15_UNITS[(i as usize) % NEW_W15_UNITS.len()].to_owned(),
                team: TeamId(u8::try_from(i % 2).unwrap_or(0)),
                pos: [ux, uy],
                radius: 0.9,
                selected: i == 0,
                ..Default::default()
            });
        }

        let snap = RenderSnapshot {
            tick: Tick(120),
            time_secs: 4.0,
            biome: BiomeKind::SlagCaldera,
            quality: RenderQuality::High,
            camera: Camera2D::new(corner_cam, 18.0),
            map_width: map_w,
            map_height: map_h,
            tile_size: 1.0,
            terrain,
            elevation,
            road_mask,
            fog: Some(fog),
            units,
            range_rings: vec![RenderRangeRing {
                pos: corner_cam,
                radius_tiles: 5.0,
                kind: RangeRingKind::Attack,
                dashed: false,
                alpha: 0.85,
            }],
            ..Default::default()
        };

        // 1. Validate desktop performance budgets at BOTH 1280×720 and 1920×1080.
        let max_vram_bytes = u64::from(PERF_BUDGETS.max_vram_mb) * 1024 * 1024;
        for (vw, vh) in [(1_280_u32, 720_u32), (1_920_u32, 1_080_u32)] {
            let prep = prepare_frame(&snap, vw, vh);
            validate_prepared_budgets(&prep).unwrap_or_else(|err| {
                panic!("{label} @ {vw}x{vh} failed validate_prepared_budgets: {err}")
            });
            assert!(
                prep.draw_calls <= 10,
                "{label} @ {vw}x{vh} draw_calls={} exceeded 10",
                prep.draw_calls
            );
            assert!(
                prep.vram_estimate_bytes < max_vram_bytes,
                "{label} @ {vw}x{vh} VRAM={} exceeded budget {max_vram_bytes}",
                prep.vram_estimate_bytes,
            );
        }

        // 2. Render far-corner camera on BOTH GPU and CPU and verify vivid molten lava pixels
        // (proving far coordinates > 256 and wide aspect ratios sample the exact terrain cell!).
        let (cpu_rgba, cpu_stats) = render_snapshot_software(&snap, 320, 240);
        let (gpu_rgba, gpu_stats) = render_snapshot_to_rgba(&snap, 320, 240)
            .unwrap_or_else(|err| panic!("GPU render failed for {label}: {err}"));
        assert!(cpu_stats.draw_calls <= 10);
        assert!(gpu_stats.draw_calls <= 10);

        let mut cpu_lava_px = 0_usize;
        let mut gpu_lava_px = 0_usize;
        for py in 70..170_u32 {
            for px in 100..220_u32 {
                let cp = sample_rgba(&cpu_rgba, 320, px, py);
                let gp = sample_rgba(&gpu_rgba, 320, px, py);
                if cp[0] > 140 && cp[0] > cp[2].saturating_add(60) {
                    cpu_lava_px += 1;
                }
                if gp[0] > 140 && gp[0] > gp[2].saturating_add(60) {
                    gpu_lava_px += 1;
                }
            }
        }
        assert!(
            cpu_lava_px >= 400,
            "{label}: CPU far-corner render did not show lava basin past tile 256 (lava_px={cpu_lava_px})"
        );
        assert!(
            gpu_lava_px >= 400,
            "{label}: GPU far-corner render did not show lava basin past tile 256 (lava_px={gpu_lava_px})"
        );
    }
}

#[test]
fn w15_hud_overlay_flags_trailing_hp_always_show_hp_and_waypoints() {
    // 1. Compile-time Serialize + Deserialize contract & Default backward-compat values.
    fn assert_serde_contract<
        T: serde::Serialize + serde::de::DeserializeOwned + Clone + PartialEq,
    >() {
    }
    assert_serde_contract::<RangeRingKind>();
    assert_serde_contract::<RenderRangeRing>();
    assert_serde_contract::<RenderUnit>();
    assert_serde_contract::<RenderSnapshot>();

    let default_unit = RenderUnit::default();
    assert_eq!(default_unit.trailing_hp_frac, None);

    let default_snap = RenderSnapshot::default();
    assert_eq!(default_snap.range_rings, Vec::new());
    assert!(!default_snap.always_show_hp_bars);
    assert!(default_snap.show_unit_waypoints);

    // 2. Verify RangeRingKind color/code defaults and RenderRangeRing equality/clone contract.
    let ring_sample = RenderRangeRing {
        pos: [14.5, 22.25],
        radius_tiles: 18.0,
        kind: RangeRingKind::AntiNuke,
        dashed: true,
        alpha: 0.85,
    };
    assert_eq!(ring_sample.clone(), ring_sample);
    assert_eq!(RangeRingKind::Attack.as_u8(), 0);
    assert_eq!(RangeRingKind::AntiAir.as_u8(), 1);
    assert_eq!(RangeRingKind::BuildRepair.as_u8(), 2);
    assert_eq!(RangeRingKind::LaserDefense.as_u8(), 3);
    assert_eq!(RangeRingKind::AntiNuke.as_u8(), 4);

    // 3. Interpolation of trailing_hp_frac, moving range_rings, and overlay flags.
    let from = RenderSnapshot {
        tick: Tick(1),
        time_secs: 1.0,
        always_show_hp_bars: false,
        show_unit_waypoints: true,
        units: vec![RenderUnit {
            id: UnitId::new(7, 0),
            pos: [10.0, 10.0],
            hp_frac: 0.60,
            trailing_hp_frac: Some(0.90),
            ..Default::default()
        }],
        range_rings: vec![RenderRangeRing {
            pos: [10.0, 10.0],
            radius_tiles: 6.0,
            kind: RangeRingKind::Attack,
            dashed: false,
            alpha: 0.60,
        }],
        ..Default::default()
    };
    let to = RenderSnapshot {
        tick: Tick(2),
        time_secs: 2.0,
        always_show_hp_bars: true,
        show_unit_waypoints: false,
        units: vec![RenderUnit {
            id: UnitId::new(7, 0),
            pos: [12.0, 10.0],
            hp_frac: 0.40,
            trailing_hp_frac: Some(0.70),
            ..Default::default()
        }],
        range_rings: vec![RenderRangeRing {
            pos: [12.0, 10.0],
            radius_tiles: 8.0,
            kind: RangeRingKind::Attack,
            dashed: false,
            alpha: 1.0,
        }],
        ..Default::default()
    };
    let mid = interpolate_snapshots(&from, &to, 0.5);
    assert!(mid.always_show_hp_bars);
    assert!(!mid.show_unit_waypoints);
    assert!(
        (mid.units[0].trailing_hp_frac.unwrap_or(0.0) - 0.80).abs() < 1e-4,
        "expected interpolated trailing_hp_frac=0.80, got {:?}",
        mid.units[0].trailing_hp_frac
    );
    assert_eq!(mid.range_rings.len(), 1);
    assert!((mid.range_rings[0].pos[0] - 11.0).abs() < 1e-4);
    assert!((mid.range_rings[0].radius_tiles - 7.0).abs() < 1e-4);
    assert!((mid.range_rings[0].alpha - 0.80).abs() < 1e-4);

    // 4. `always_show_hp_bars` toggles SUB_STATUS_BAR for unselected 100%-HP units.
    let mut flag_snap = RenderSnapshot {
        tick: Tick(5),
        time_secs: 1.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 12.0], 36.0),
        map_width: 24,
        map_height: 24,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 24 * 24],
        units: vec![RenderUnit {
            id: UnitId::new(11, 0),
            code_name: "tank_destroyer".to_owned(),
            pos: [12.0, 12.0],
            hp_frac: 1.0,
            selected: false,
            hovered: false,
            trailing_hp_frac: None,
            ..Default::default()
        }],
        waypoint_chains: vec![RenderWaypointChain {
            points: vec![[12.0, 12.0], [15.0, 12.0], [15.0, 15.0]],
            color: Rgba8::from_rgb(0x00, 0xF0, 0xFF),
            is_attack: false,
            is_patrol: false,
        }],
        always_show_hp_bars: false,
        show_unit_waypoints: true,
        ..Default::default()
    };

    let count_sub = |prep: &rw_render::PreparedFrame, sub: u8| -> usize {
        let ov = &prep.ranges.overlays_alpha;
        prep.instances[(ov.start as usize)..(ov.end as usize)]
            .iter()
            .filter(|inst| inst.kind() == KIND_OVERLAY && inst.subkind() == sub)
            .count()
    };

    // 4. Stock `showHp` (`always_show_hp_bars`): full-HP units emit zero HP bars even when
    // enabled or selected; damaged units (even 209/210) emit HP bars when selected or enabled
    // and hide them when unselected with the option off (D19).
    let prep_default = prepare_frame(&flag_snap, 480, 360);
    assert_eq!(
        count_sub(&prep_default, SUB_STATUS_BAR),
        0,
        "full-HP unselected unit should hide HP bar when always_show_hp_bars=false"
    );
    assert!(
        count_sub(&prep_default, SUB_WAYPOINT_CHAIN_SEGMENT) >= 2,
        "waypoint chains should emit segments when show_unit_waypoints=true"
    );

    flag_snap.always_show_hp_bars = true;
    flag_snap.show_unit_waypoints = false;
    let prep_full_enabled = prepare_frame(&flag_snap, 480, 360);
    assert_eq!(
        count_sub(&prep_full_enabled, SUB_STATUS_BAR),
        0,
        "full-HP unselected unit hides HP bar even when always_show_hp_bars=true (stock D19)"
    );
    assert_eq!(
        count_sub(&prep_full_enabled, SUB_WAYPOINT_CHAIN_SEGMENT),
        0,
        "waypoint chains must be suppressed when show_unit_waypoints=false"
    );

    // Slightly damaged (209/210): hidden when unselected + off; shown when enabled or selected.
    flag_snap.units[0].hp_frac = 209.0 / 210.0;
    flag_snap.always_show_hp_bars = false;
    assert_eq!(
        count_sub(&prepare_frame(&flag_snap, 480, 360), SUB_STATUS_BAR),
        0,
        "slightly damaged unselected unit hides HP bar when always_show_hp_bars=false"
    );
    flag_snap.always_show_hp_bars = true;
    assert_eq!(
        count_sub(&prepare_frame(&flag_snap, 480, 360), SUB_STATUS_BAR),
        1,
        "slightly damaged unselected unit emits HP bar when always_show_hp_bars=true"
    );
    flag_snap.always_show_hp_bars = false;
    flag_snap.units[0].selected = true;
    assert_eq!(
        count_sub(&prepare_frame(&flag_snap, 480, 360), SUB_STATUS_BAR),
        1,
        "slightly damaged selected unit emits HP bar even when always_show_hp_bars=false"
    );

    // 5. `trailing_hp_frac` draws a visible warm trailing damage segment on BOTH GPU and CPU!
    let mut no_trail_snap = RenderSnapshot {
        tick: Tick(9),
        time_secs: 1.0,
        biome: BiomeKind::SlagCaldera,
        quality: RenderQuality::High,
        camera: Camera2D::new([12.0, 12.0], 56.0),
        map_width: 24,
        map_height: 24,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 24 * 24],
        units: vec![RenderUnit {
            id: UnitId::new(20, 0),
            code_name: "mega_tank".to_owned(),
            pos: [12.0, 12.0],
            radius: 1.2,
            hp_frac: 0.30,
            trailing_hp_frac: None,
            selected: true,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut with_trail_snap = no_trail_snap.clone();
    with_trail_snap.units[0].trailing_hp_frac = Some(0.85);

    let prep_no_trail = prepare_frame(&no_trail_snap, 320, 320);
    let prep_with_trail = prepare_frame(&with_trail_snap, 320, 320);
    assert_eq!(
        count_sub(&prep_no_trail, SUB_STATUS_BAR),
        count_sub(&prep_with_trail, SUB_STATUS_BAR),
        "trailing_hp_frac must pack into existing SUB_STATUS_BAR with zero extra instances"
    );
    assert_eq!(prep_no_trail.draw_calls, prep_with_trail.draw_calls);

    // Verify trailing_hp_frac on an unselected damaged unit renders when `showHp` is enabled.
    no_trail_snap.always_show_hp_bars = true;
    no_trail_snap.units[0].selected = false;
    no_trail_snap.units[0].hp_frac = 0.30;
    with_trail_snap.always_show_hp_bars = true;
    with_trail_snap.units[0].selected = false;
    with_trail_snap.units[0].hp_frac = 0.30;

    let (cpu_no_trail, _) = render_snapshot_software(&no_trail_snap, 320, 320);
    let (cpu_with_trail, _) = render_snapshot_software(&with_trail_snap, 320, 320);
    let (gpu_no_trail, _) =
        render_snapshot_to_rgba(&no_trail_snap, 320, 320).expect("GPU no-trail render");
    let (gpu_with_trail, _) =
        render_snapshot_to_rgba(&with_trail_snap, 320, 320).expect("GPU with-trail render");

    // Measure warm trailing-damage pixels in the upper half of the frame (above unit center y=160).
    let mut cpu_trail_px = 0_usize;
    let mut gpu_trail_px = 0_usize;
    for py in 30..150_u32 {
        for px in 90..230_u32 {
            let ca = sample_rgba(&cpu_no_trail, 320, px, py);
            let cb = sample_rgba(&cpu_with_trail, 320, px, py);
            if i32::from(cb[0]) - i32::from(ca[0]) > 45 && cb[0] > 160 && cb[1] > 120 {
                cpu_trail_px += 1;
            }
            let ga = sample_rgba(&gpu_no_trail, 320, px, py);
            let gb = sample_rgba(&gpu_with_trail, 320, px, py);
            if i32::from(gb[0]) - i32::from(ga[0]) > 45 && gb[0] > 160 && gb[1] > 120 {
                gpu_trail_px += 1;
            }
        }
    }
    assert!(
        cpu_trail_px >= 40,
        "CPU trailing_hp_frac bar segment must be visibly brighter (trail_px={cpu_trail_px})"
    );
    assert!(
        gpu_trail_px >= 40,
        "GPU trailing_hp_frac bar segment must be visibly brighter (trail_px={gpu_trail_px})"
    );
}
