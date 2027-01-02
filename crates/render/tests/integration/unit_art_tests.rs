//! The baked art must stay inside the bilinear sampling guard, including moving weapon mounts.
use rw_render::batch::{
    KIND_ROTOR, KIND_SHADOW_GLOW, KIND_TURRET, KIND_UNIT_HULL, KIND_WRECK, SUB_DROP_SHADOW,
    SUB_FOUNDATION_PAD, SUB_WALKER_LEGS, WreckHull, prepare_frame_with_wreck_hulls,
};
use rw_render::{
    Camera2D, RenderQuality, RenderSnapshot, RenderUnit, RenderWorkBeam, TILE_SIZE,
    TurretArchetype, VANILLA_CORE_UNIT_SLUGS, WorkBeamKind, global_unit_atlas,
    render_snapshot_software, unit_atlas::fnv1a_64,
};
use rw_render::{ChassisShape, RenderTurret, RenderWreck, prepare_frame};
use rw_types::{MoveDomain, TerrainKind};
use std::collections::HashSet;

#[test]
fn stock_atlas_has_no_additional_unit_models() {
    let atlas = global_unit_atlas();
    assert_eq!(atlas.unique_unit_count(), VANILLA_CORE_UNIT_SLUGS.len());
    let fortress = atlas.entry_by_slug("flying_fortress").unwrap();
    for alias in ["experimental_dropship", "experimentalDropship"] {
        assert_eq!(
            atlas.entry_by_slug(alias).unwrap().chassis_tile,
            fortress.chassis_tile
        );
    }
    for slug in [
        "heavy_mech",
        "sub_turret",
        "shield_generator",
        "anti_sub_turret",
        "sea_turret",
    ] {
        assert!(atlas.entry_by_slug(slug).is_none(), "{slug}");
    }
}

#[test]
fn hulls_and_rotating_mounts_are_unique_and_leave_a_transparent_gutter() {
    let atlas = global_unit_atlas();
    let hulls = VANILLA_CORE_UNIT_SLUGS
        .iter()
        .map(|name| atlas.entry_by_slug(name).unwrap().chassis_tile);
    let mounts =
        (0..TurretArchetype::COUNT).map(|i| TurretArchetype::from_index(i).unwrap().tile_index());
    let mut seen = HashSet::new();
    let size = TILE_SIZE as usize;
    for id in hulls.chain(mounts) {
        let tile = atlas.extract_tile_rgba(id);
        assert!(seen.insert(fnv1a_64(&tile)), "duplicate tile {id}");
        let mut area = 0;
        for (i, px) in tile.as_chunks::<4>().0.iter().enumerate() {
            if px[3] == 0 {
                continue;
            }
            let (x, y) = (i % size, i / size);
            assert!(
                (2..size - 2).contains(&x) && (2..size - 2).contains(&y),
                "tile {id} bleeds into the sampling guard at {x},{y}"
            );
            area += 1;
        }
        assert!(area > 500, "missing hardware in tile {id}");
    }
}

fn check_mechanisms(mut draw: impl FnMut(&RenderSnapshot) -> Vec<u8>) {
    let mut scene = RenderSnapshot {
        camera: Camera2D::new([10., 10.], 44.),
        quality: RenderQuality::High,
        time_secs: 1.25,
        units: vec![RenderUnit {
            code_name: "core:tank".into(),
            pos: [10., 10.],
            radius: 1.,
            hp_frac: 1.,
            build_frac: 1.,
            ..Default::default()
        }],
        ..Default::default()
    };
    // Inspect the body, excluding health and queue bars. Freeze time to isolate the
    // state-driven changes from ambient light pulses and terrain motion.
    let center = |frame: &[u8]| {
        let mut bytes = Vec::new();
        for row in frame.as_chunks::<{ 160 * 4 }>().0.iter().skip(38).take(84) {
            bytes.extend_from_slice(&row[40 * 4..120 * 4]);
        }
        fnv1a_64(&bytes)
    };
    let idle = center(&draw(&scene));
    scene.units[0].speed = 5.;
    assert_ne!(idle, center(&draw(&scene)), "treads do not engage");
    scene.units[0].speed = 0.;
    let mut stages = HashSet::from([idle]);
    for hp in [0.85, 0.63, 0.35, 0.12] {
        scene.units[0].hp_frac = hp;
        assert!(
            stages.insert(center(&draw(&scene))),
            "damage stage missing at {hp}"
        );
    }
    scene.units[0].hp_frac = 1.;
    assert_eq!(idle, center(&draw(&scene)), "healed unit retained damage");
    scene.units[0].code_name = "core:land_factory_t1".into();
    scene.units[0].is_structure = true;
    let factory = center(&draw(&scene));
    scene.units[0].production_progress = 0.5;
    assert_ne!(factory, center(&draw(&scene)), "factory weld front missing");
    scene.units.clear();
    let mut effects = HashSet::new();
    for kind in [
        WorkBeamKind::Build,
        WorkBeamKind::Repair,
        WorkBeamKind::Reclaim,
    ] {
        scene.work_beams = vec![RenderWorkBeam {
            start: [8.8, 10.],
            end: [11.2, 10.],
            kind,
            intensity: 1.,
        }];
        scene.time_secs = 1.25;
        let a = center(&draw(&scene));
        assert!(effects.insert(a), "indistinguishable work beams");
        scene.time_secs = 1.39;
        assert_ne!(a, center(&draw(&scene)), "static work beam");
    }
}

#[test]
fn software_mechanisms_react_to_drive_repair_and_production() {
    check_mechanisms(|s| render_snapshot_software(s, 160, 160).0);
}

#[test]
fn gpu_mechanisms_react_to_drive_repair_and_production() {
    crate::run_headless_gpu_test(|renderer| {
        check_mechanisms(|s| renderer.render_to_rgba(s, 160, 160).unwrap().0);
        Ok(())
    });
}

#[test]
fn buildings_match_occupied_cells_even_at_nonunit_tile_size() {
    let atlas = global_unit_atlas();
    for (slug, delta, footprint) in [
        ("wall_v", [0.5, 0.], [2., 1.]),
        ("sea_factory_t1", [0., 0.5], [3., 4.]),
        ("sea_factory_t2", [0., 0.5], [3., 4.]),
        ("supply_depot", [-0.5; 2], [2.; 2]),
        ("supply_depot_t2", [-0.5; 2], [2.; 2]),
        ("laboratory", [0., 0.5], [5.; 2]),
        ("experimental_factory", [0.; 2], [5.; 2]),
        ("command_center", [0.; 2], [3.; 2]),
        ("land_factory_t1", [0.; 2], [3.; 2]),
        ("land_factory_t2", [0.; 2], [3.; 2]),
        ("air_factory_t1", [0.; 2], [3.; 2]),
        ("air_factory_t2", [0.; 2], [3.; 2]),
        ("repair_bay", [0.; 2], [3.; 2]),
        ("mech_factory_t1", [0.; 2], [3.; 2]),
        ("mech_factory_t2", [0.; 2], [3.; 2]),
        ("nuke_launcher", [0.; 2], [3.; 2]),
        ("anti_nuke_defense", [0.; 2], [3.; 2]),
        ("fabricator_t1", [0.; 2], [3.; 2]),
        ("fabricator_t2", [0.; 2], [3.; 2]),
        ("fabricator_t3", [0.; 2], [3.; 2]),
        ("watch_tower_t1", [0.; 2], [3.; 2]),
        ("watch_tower_t2", [0.; 2], [3.; 2]),
        ("extractor_t1", [0.; 2], [1.; 2]),
        ("extractor_t2", [0.; 2], [1.; 2]),
        ("extractor_t3", [0.; 2], [1.; 2]),
        ("extractor_reinforced", [0.; 2], [1.; 2]),
        ("extractor_overclocked", [0.; 2], [1.; 2]),
    ] {
        let scene = RenderSnapshot {
            camera: Camera2D::new([10., 10.], 28.),
            tile_size: 2.,
            units: vec![RenderUnit {
                code_name: format!("core:{slug}"),
                pos: [10., 10.],
                radius: 0.9,
                heading: 1.25,
                is_structure: true,
                build_frac: 1.,
                ..Default::default()
            }],
            ..Default::default()
        };
        let batch = prepare_frame(&scene, 400, 400);
        let hull = batch
            .instances
            .iter()
            .find(|i| i.kind() == KIND_UNIT_HULL)
            .unwrap();
        let tile = atlas.extract_tile_rgba(hull.subkind());
        assert!(hull.rot_kind[1].abs() < 1e-5, "{slug} rotated off the grid");
        for axis in 0..2 {
            let center = 10. + 2. * delta[axis];
            assert!(
                (hull.transform[axis] - center).abs() < 1e-5,
                "{slug} center"
            );
            let half = hull.transform[axis + 2];
            let limit = footprint[axis];
            if slug.starts_with("extractor_") {
                assert!((1.05..=1.18).contains(&half));
            } else {
                assert!((half - limit).abs() < 1e-5, "{slug} extent");
            }
            // Check painted bounds as well as the quad, including the outline.
            let mut ends = [0_f32; 2];
            for (idx, px) in tile.as_chunks::<4>().0.iter().enumerate() {
                if px[3] == 0 {
                    continue;
                }
                let coord = if axis == 0 { idx % 128 } else { idx / 128 };
                let px = f32::from(u8::try_from(coord).unwrap());
                ends[0] = ends[0].max(64. - px);
                ends[1] = ends[1].max(px - 63.);
            }
            for extent in ends {
                let fill = extent * half / (64. * limit);
                assert!(
                    (0.78..=1.).contains(&fill),
                    "{slug} axis {axis} fill {fill}"
                );
            }
            for pad in batch
                .instances
                .iter()
                .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_FOUNDATION_PAD)
            {
                assert!(
                    (pad.transform[axis] - center).abs() < 1e-5 && pad.transform[axis + 2] <= limit,
                    "{slug} pad"
                );
            }
        }
    }
}

#[test]
fn minified_checker_and_its_coverage_average_match_on_both_backends() {
    // A tilted, subpixel-aligned hull samples several different parts of the seams.
    // Every level below the original should be identical despite opposite neighbors.
    let scene = RenderSnapshot {
        camera: Camera2D::new([10., 10.], 13.),
        units: vec![RenderUnit {
            code_name: "tank".into(),
            pos: [10.01, 10.03],
            heading: 0.37,
            radius: 0.37,
            ..Default::default()
        }],
        ..Default::default()
    };
    let make = |checker: bool| {
        let mut atlas = rw_render::UnitAtlas::generate_default();
        atlas.pixels.fill(if checker { 255 } else { 0 });
        let tile = u32::from(atlas.entry_by_slug("tank").unwrap().chassis_tile);
        let ox = tile % rw_render::TILES_PER_ROW * TILE_SIZE;
        let oy = tile / rw_render::TILES_PER_ROW * TILE_SIZE;
        for y in oy..oy + TILE_SIZE {
            for x in ox..ox + TILE_SIZE {
                let offset = ((y * rw_render::ATLAS_DIM + x) * 4) as usize;
                let pixel = if !checker {
                    [100, 255, 0, 128]
                } else if (x + y) % 2 == 0 {
                    [100, 255, 0, 255]
                } else {
                    [255, 0, 255, 0]
                };
                atlas.pixels[offset..offset + 4].copy_from_slice(&pixel);
            }
        }
        atlas
    };
    let checker = make(true);
    let flat = make(false);
    let frame = prepare_frame(&scene, 48, 48);
    let cpu = |atlas| rw_render::render_prepared_to_rgba_with_atlas(&frame, atlas).0;
    assert_eq!(fnv1a_64(&cpu(&checker)), fnv1a_64(&cpu(&flat)));
    crate::run_headless_gpu_test(|renderer| {
        let mut gpu = |atlas| {
            renderer
                .render_to_rgba_with_atlas::<std::hash::RandomState>(&scene, None, atlas, 48, 48)
                .unwrap()
                .0
        };
        assert_eq!(fnv1a_64(&gpu(&checker)), fnv1a_64(&gpu(&flat)));
        Ok(())
    });
}

#[test]
fn portrait_emblems_stay_crisp_and_role_edges_keep_their_signature_color() {
    let atlas = global_unit_atlas();
    let mut masks = std::collections::BTreeMap::new();
    for entry in &atlas.entries {
        let card = atlas.compose_unit_thumbnail_rgba(&entry.code_name, [0, 240, 255], 48);
        let pixel = |x: usize, y: usize| card.as_chunks::<4>().0[y * 48 + x];
        let role = entry.signature_color;
        assert_eq!(
            pixel(46, 24),
            [role.r(), role.g(), role.b(), 255],
            "{}",
            entry.code_name
        );
        let mut mask = 0_u64;
        for y in 3..8 {
            for x in 4..15 {
                let [r, g, b, _] = pixel(x, y);
                mask = mask * 2 + u64::from(r.min(g).min(b) > 180);
            }
        }
        assert!(mask.count_ones() >= 12);
        assert_eq!(
            *masks.entry(entry.portrait_emblem).or_insert(mask),
            mask,
            "{}",
            entry.code_name
        );
    }
    assert_eq!(masks.values().collect::<HashSet<_>>().len(), 5);
}

#[test]
fn every_deck_mount_is_visible_in_world_and_at_48_pixels() {
    let mut atlas = global_unit_atlas().clone();
    for (slug, sim_count, visible_slots) in [
        ("carrier", 6, vec![1, 2, 3, 4, 5]),
        ("heavy_battleship", 5, vec![0, 1, 2, 3, 4]),
        ("combat_engineer", 3, vec![1, 2]),
        ("missile_ship", 2, vec![0, 1]),
        ("nautilus", 7, vec![1, 2, 3, 4, 5, 6]),
        ("support_hovertank", 6, vec![2, 3, 4]),
    ] {
        let entry = atlas.entry_by_slug(slug).unwrap().clone();
        let scene = RenderSnapshot {
            camera: Camera2D::new([10., 10.], 40.),
            units: vec![RenderUnit {
                pos: [10., 10.],
                radius: 1.7,
                code_name: slug.into(),
                turrets: vec![RenderTurret::default(); sim_count],
                ..Default::default()
            }],
            ..Default::default()
        };
        let frame = prepare_frame(&scene, 240, 240);
        let mounts: Vec<_> = frame
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_TURRET)
            .collect();
        assert_eq!(mounts.len(), visible_slots.len(), "{slug}");
        let portrait = |atlas: &rw_render::UnitAtlas| {
            atlas.compose_unit_thumbnail_rgba(slug, [12, 220, 235], 48)
        };
        let full = portrait(&atlas);
        let idx = usize::from(entry.visual_id.0);
        for (i, (&slot_idx, m)) in visible_slots.iter().zip(mounts.iter()).enumerate() {
            assert_eq!(Some(m.subkind()), entry.turret_at(slot_idx));
            for prev in &mounts[..i] {
                let dist =
                    (m.transform[0] - prev.transform[0]).hypot(m.transform[1] - prev.transform[1]);
                assert!(
                    dist > (m.transform[2] + prev.transform[2]) * 0.45,
                    "{slug} mounts overlap"
                );
            }
            let model = &mut atlas.entries[idx];
            model.set_turret_at(slot_idx, None);
            let reduced = portrait(&atlas);
            let changed = full
                .as_chunks::<4>()
                .0
                .iter()
                .zip(reduced.as_chunks::<4>().0.iter())
                .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > 20))
                .count();
            assert!(
                changed >= 8,
                "{slug} mount slot {slot_idx} only changed {changed} pixels"
            );
            atlas.entries[idx] = entry.clone();
        }
    }
}

#[test]
fn wreck_identity_survives_culling_and_invalid_masks_fall_back_to_shape() {
    let atlas = global_unit_atlas();
    let tile = |name| atlas.entry_by_slug(name).unwrap().chassis_tile;
    let snapshot = RenderSnapshot {
        camera: Camera2D::new([12., 10.], 32.),
        wrecks: [-200., 6., 9., 12., 15., 18.]
            .map(|x| RenderWreck {
                code_name: None,
                pos: [x, 10.],
                heading: 0.,
                radius: 1.,
                smoke_intensity: 0.,
                chassis_shape: ChassisShape::Tank,
            })
            .into(),
        ..Default::default()
    };
    let hulls = [
        None,
        Some(WreckHull::CodeName("core:laser_tank")),
        Some(WreckHull::Tile(tile("plasma_tank"))),
        Some(WreckHull::CodeName("unknown:laser_tank")),
        Some(WreckHull::Tile(TurretArchetype::CarrierAa.tile_index())),
    ];
    let frame = prepare_frame_with_wreck_hulls::<std::hash::RandomState>(
        &snapshot, None, &hulls, atlas, 500, 160,
    );
    let masks: Vec<_> = frame
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_WRECK)
        .map(rw_render::GpuInstance::subkind)
        .collect();
    assert_eq!(
        masks,
        ["laser_tank", "plasma_tank", "tank", "tank", "tank"].map(tile)
    );
}

#[test]
fn related_units_differ_in_outline_without_paint_or_lighting() {
    let atlas = global_unit_atlas();
    let mask = |slug| atlas.extract_tile_rgba(atlas.entry_by_slug(slug).unwrap().chassis_tile);
    for (a, b) in [
        ("artillery", "heavy_artillery"),
        ("tank_destroyer", "laser_tank"),
        ("plasma_tank", "mammoth_tank"),
        ("anti_air_mech", "heavy_anti_air_mech"),
        ("anti_air_mech", "mech_engineer"),
        ("anti_air_mech", "mobile_turret"),
        ("heavy_anti_air_mech", "mech_engineer"),
        ("heavy_anti_air_mech", "mobile_turret"),
        ("mech_engineer", "mobile_turret"),
        ("tesla_mech", "plasma_mech"),
        ("artillery_mech", "minigun_mech"),
        ("shielded_hovertank", "support_hovertank"),
        ("gunship", "light_gunship"),
        ("missile_ship", "heavy_missile_ship"),
    ] {
        let delta = mask(a)
            .as_chunks::<4>()
            .0
            .iter()
            .zip(mask(b).as_chunks::<4>().0.iter())
            .filter(|(left, right)| (left[3] >= 128) != (right[3] >= 128))
            .count();
        assert!(delta > 500, "{a} / {b}: {delta} silhouette pixels");
    }
}

#[test]
fn moving_hardware_has_ground_contacts_and_air_shadows() {
    for (slug, count) in [("flying_fortress", 4), ("missile_airship", 2)] {
        let scene = RenderSnapshot {
            camera: Camera2D::new([10., 10.], 30.),
            units: vec![RenderUnit {
                code_name: slug.into(),
                pos: [10., 10.],
                radius: 1.,
                domain: MoveDomain::Air,
                altitude: 2.,
                heading: 0.4,
                bank_angle: 0.3,
                turrets: vec![RenderTurret::default()],
                ..Default::default()
            }],
            ..Default::default()
        };
        let frame = prepare_frame(&scene, 256, 256);
        let shadows: Vec<_> = frame
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_DROP_SHADOW)
            .collect();
        let rotors: Vec<_> = frame
            .instances
            .iter()
            .filter(|i| i.kind() == KIND_ROTOR)
            .collect();
        assert_eq!(rotors.len(), count);
        assert_eq!(
            shadows.iter().filter(|s| s.params[1] < 0.).count(),
            2 * count
        );
        if slug == "flying_fortress" {
            assert!(shadows.iter().any(|s| {
                (s.params[1] - f32::from(TurretArchetype::FlyingFortressGun.tile_index())).abs()
                    < 0.01
            }));
        }
        for rotor in rotors {
            assert!(
                shadows
                    .iter()
                    .any(|s| s.params[1] < 0. && (s.rot_kind[0] - rotor.rot_kind[0]).abs() < 0.001)
            );
        }
    }
    for slug in ["experimental_spider", "modular_spider", "robot_crab"] {
        let snapshot = RenderSnapshot {
            camera: Camera2D::new([10., 10.], 30.),
            units: vec![RenderUnit {
                code_name: slug.into(),
                chassis_shape: ChassisShape::Spider,
                is_walker: true,
                pos: [10., 10.],
                radius: 1.,
                speed: 2.,
                ..Default::default()
            }],
            ..Default::default()
        };
        let frame = prepare_frame(&snapshot, 128, 128);
        let legs = frame
            .instances
            .iter()
            .find(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_WALKER_LEGS)
            .unwrap();
        assert!((legs.params[1] - 3.).abs() < 0.001 && legs.params[2] > 0.5);
    }
}

#[test]
fn depth_bands_cliff_tiers_and_resource_rim_read_on_both_backends() {
    let bands = [
        (TerrainKind::ShallowWater, 1),
        (TerrainKind::DeepWater, 0),
        (TerrainKind::MegastructureCliff, 2),
        (TerrainKind::MegastructureCliff, 4),
        (TerrainKind::MegastructureCliff, 5),
        (TerrainKind::ResourceNode, 3),
    ];
    let (terrain, elevation) = (0..72).map(|i| bands[i % 18 / 3]).unzip();
    let mut scene = RenderSnapshot {
        map_width: 18,
        map_height: 4,
        tile_size: 1.,
        terrain,
        elevation,
        ..Default::default()
    };
    let mut gpu_frames = Vec::new();
    crate::run_headless_gpu_test(|renderer| {
        for zoom in [8_u16, 32] {
            let mut zoomed = scene.clone();
            zoomed.camera = Camera2D::new([9., 2.], f32::from(zoom));
            let width = 18 * u32::from(zoom);
            let height = 4 * u32::from(zoom);
            gpu_frames.push((
                zoom,
                renderer.render_to_rgba(&zoomed, width, height).unwrap().0,
            ));
        }
        Ok(())
    });
    for zoom in [8_u16, 32] {
        scene.camera = Camera2D::new([9., 2.], f32::from(zoom));
        let width = 18 * u32::from(zoom);
        let height = 4 * u32::from(zoom);
        let check = |rgba: &[u8]| {
            let scale = usize::from(zoom);
            let pixel = |x: usize, y: usize| {
                let i = (y * width as usize + x) * 4;
                [
                    i32::from(rgba[i]),
                    i32::from(rgba[i + 1]),
                    i32::from(rgba[i + 2]),
                ]
            };
            let mean = |band: usize| {
                let mut total = 0;
                for y in scale..2 * scale {
                    for x in scale..2 * scale {
                        total += pixel(band * 3 * scale + x, y).iter().sum::<i32>();
                    }
                }
                total / i32::from(zoom).pow(2)
            };
            assert!(mean(0) > mean(1) + 90, "ambiguous water at {zoom}");
            assert!(mean(2) > mean(3) + 35, "soft shelf lost at {zoom}");
            assert!(mean(4) > mean(3) + 25, "summit lost at {zoom}");
            let center = 16 * scale + scale / 2;
            let row = scale + scale / 2;
            let rim_green = (center..center + scale / 2)
                .map(|x| pixel(x, row)[1])
                .max()
                .unwrap();
            assert!(rim_green >= 210, "dim resource deposit at {zoom}");
            if zoom == 32 {
                let rim = pixel(center + 9, row);
                let pit = pixel(center + 6, row);
                assert!(
                    rim[1] > pit[1] + 110 && rim[1] > rim[0] + 110,
                    "rim {rim:?}, pit {pit:?}"
                );
            }
        };
        check(&render_snapshot_software(&scene, width, height).0);
        if let Some((_, gpu_rgba)) = gpu_frames.iter().find(|(z, _)| *z == zoom) {
            check(gpu_rgba);
        }
    }
}
