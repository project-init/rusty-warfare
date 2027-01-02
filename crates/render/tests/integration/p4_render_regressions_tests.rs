//! Pass 4 Wave 4.2A regression tests for `rw-render` (`P4NR-004`, `P4NR-005`, `P4NR-007`).

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::collections::HashMap;

use rw_render::batch::{
    KIND_ORDNANCE, KIND_SHADOW_GLOW, SUB_STRUCTURE_PULSE, prepare_frame_with_presentation,
    prepare_frame_with_presentation_and_shared_map,
};
use rw_render::{
    Camera2D, ChassisShape, FogVisibility, RangeRingKind, RenderFogGhost, RenderFogGrid,
    RenderMapProp, RenderProjectile, RenderPropKind, RenderQuality, RenderRangeRing,
    RenderSnapshot, RenderTree, RenderUnit, RenderWreck, ViewerPresentation, global_unit_atlas,
    prepare_frame, prepare_frame_with_shared_map, prepare_frame_with_unit_names,
    render_prepared_to_rgba,
};
use rw_types::{
    BiomeKind, MoveDomain, ProjectileId, ProjectileKind, Rgba8, StrategicIcon, TeamId, TerrainKind,
    Tick, TrailStyle, UnitId, WeaponVisualStyle,
};

/// `P4NR-004`: Producing factories and Command Centers must NEVER emit gold Fabricator
/// `SUB_STRUCTURE_PULSE` rings when `special_charge_frac` mirrors `production_progress`;
/// only Extractors, Fabricators, and Nuke/Anti-Nuke silos emit `SUB_STRUCTURE_PULSE`.
#[test]
fn p4nr004_producing_factories_do_not_emit_spurious_gold_fabricator_pulse() {
    let producing_factory_slugs = [
        "core:land_factory_t1",
        "core:land_factory_t2",
        "core:air_factory_t1",
        "core:sea_factory_t1",
        "core:mech_factory_t1",
        "core:experimental_land_factory",
        "core:command_center",
    ];
    let mut factory_units = Vec::new();
    for (idx, slug) in producing_factory_slugs.iter().enumerate() {
        let offset_x = f32::from(u16::try_from(idx).unwrap()) * 4.0;
        factory_units.push(RenderUnit {
            id: UnitId::new(u32::try_from(idx + 1).unwrap(), 0),
            code_name: (*slug).to_owned(),
            pos: [8.0 + offset_x, 16.0],
            radius: 1.4,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            strategic_icon: StrategicIcon::Factory,
            is_structure: true,
            special_charge_frac: 0.65,
            production_progress: 0.65,
            ..Default::default()
        });
    }

    let factory_snap = RenderSnapshot {
        tick: Tick(40),
        time_secs: 0.5,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([20.0, 16.0], 20.0),
        map_width: 48,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 48 * 32],
        units: factory_units.clone(),
        ..Default::default()
    };

    let prep_factories = prepare_frame(&factory_snap, 320, 240);
    let factory_pulses = prep_factories
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_STRUCTURE_PULSE)
        .count();
    assert_eq!(
        factory_pulses, 0,
        "producing factories and Command Centers must emit 0 SUB_STRUCTURE_PULSE instances"
    );

    // Also verify when `code_name` is supplied via `unit_code_names` map instead of `unit.code_name`.
    let mut map_snap = factory_snap.clone();
    let mut name_map = HashMap::new();
    for u in &mut map_snap.units {
        name_map.insert(u.id, std::mem::take(&mut u.code_name));
    }
    let prep_mapped = prepare_frame_with_unit_names(&map_snap, &name_map, 320, 240);
    let mapped_pulses = prep_mapped
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_STRUCTURE_PULSE)
        .count();
    assert_eq!(
        mapped_pulses, 0,
        "producing factories resolved via unit_code_names must emit 0 SUB_STRUCTURE_PULSE instances"
    );

    // Meanwhile, Fabricators, Extractors, Nuke Silos, and Anti-Nuke silos MUST still emit pulses!
    let resource_and_silo_units = vec![
        RenderUnit {
            id: UnitId::new(100, 0),
            code_name: String::from("core:fabricator_t1"),
            pos: [10.0, 16.0],
            radius: 1.3,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            strategic_icon: StrategicIcon::Resource,
            is_structure: true,
            special_charge_frac: 0.65,
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(101, 0),
            code_name: String::from("core:fabricator_t2"),
            pos: [15.0, 16.0],
            radius: 1.3,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Factory,
            strategic_icon: StrategicIcon::Factory, // slug alone identifies fabricator!
            is_structure: true,
            special_charge_frac: 0.55,
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(102, 0),
            code_name: String::from("core:extractor_t1"),
            pos: [20.0, 16.0],
            radius: 1.2,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::Extractor,
            strategic_icon: StrategicIcon::Resource,
            is_structure: true,
            special_charge_frac: 0.0,
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(103, 0),
            code_name: String::from("core:nuke_launcher"),
            pos: [25.0, 16.0],
            radius: 1.5,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::NukeSilo,
            strategic_icon: StrategicIcon::Nuclear,
            is_structure: true,
            special_charge_frac: 0.8,
            ..Default::default()
        },
        RenderUnit {
            id: UnitId::new(104, 0),
            code_name: String::from("core:anti_nuke_defense"),
            pos: [30.0, 16.0],
            radius: 1.5,
            domain: MoveDomain::Land,
            chassis_shape: ChassisShape::NukeSilo,
            strategic_icon: StrategicIcon::Nuclear,
            is_structure: true,
            special_charge_frac: 0.9,
            ..Default::default()
        },
    ];
    let mut mixed_snap = factory_snap;
    mixed_snap.units.extend(resource_and_silo_units);
    let prep_mixed = prepare_frame(&mixed_snap, 320, 240);
    let mixed_pulses = prep_mixed
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_SHADOW_GLOW && i.subkind() == SUB_STRUCTURE_PULSE)
        .count();
    assert_eq!(
        mixed_pulses, 5,
        "only the 2 Fabricators, 1 Extractor, 1 Nuke Silo, and 1 Anti-Nuke silo must emit pulses"
    );
}

/// `P4NR-005`: `prepare_frame_with_shared_map` and `prepare_frame_with_presentation_and_shared_map`
/// on a stripped `RenderSnapshot` (with empty static terrain/props and default `biome`/`tile_size`)
/// must match `prepare_frame` / `prepare_frame_with_presentation` on the full snapshot identically!
#[test]
fn p4nr005_prepare_frame_with_shared_map_matches_full_snapshot_on_stripped_snapshot() {
    let map_w = 24_u32;
    let map_h = 24_u32;
    let total = (map_w * map_h) as usize;

    for biome in [BiomeKind::AshDesert, BiomeKind::SlagCaldera] {
        let mut terrain = vec![TerrainKind::AshSand; total];
        let mut visual_material = vec![0_u8; total];
        // Water pocket at tiles (4..8, 4..8) and molten slag pocket at tiles (14..18, 14..18).
        for y in 4..8_usize {
            for x in 4..8_usize {
                terrain[y * map_w as usize + x] = TerrainKind::ShallowWater;
            }
        }
        for y in 14..18_usize {
            for x in 14..18_usize {
                terrain[y * map_w as usize + x] = TerrainKind::MoltenSlag;
                visual_material[y * map_w as usize + x] = 0;
            }
        }

        let tile_size = 1.5_f32;
        let props = vec![
            RenderMapProp {
                pos: [16.0 * tile_size, 16.0 * tile_size],
                kind: RenderPropKind::BridgePiling,
                variant: 1,
                scale: 1.1,
            },
            RenderMapProp {
                pos: [6.0 * tile_size, 6.0 * tile_size],
                kind: RenderPropKind::BridgePiling,
                variant: 0,
                scale: 1.0,
            },
            RenderMapProp {
                pos: [10.0 * tile_size, 10.0 * tile_size],
                kind: RenderPropKind::Boulder,
                variant: 2,
                scale: 1.2,
            },
            RenderMapProp {
                pos: [12.0 * tile_size, 8.0 * tile_size],
                kind: RenderPropKind::Crater,
                variant: 3,
                scale: 0.9,
            },
        ];

        let full = RenderSnapshot {
            tick: Tick(120),
            time_secs: 2.0,
            biome,
            quality: RenderQuality::High,
            camera: Camera2D::new([12.0 * tile_size, 12.0 * tile_size], 12.0),
            map_width: map_w,
            map_height: map_h,
            tile_size,
            terrain,
            elevation: vec![1_u8; total],
            road_mask: vec![0_u8; total],
            visual_material,
            props,
            trees: vec![
                RenderTree {
                    pos: [9.0 * tile_size, 11.0 * tile_size],
                    tree_type: 1,
                    sub_type: 2,
                    felled: false,
                    fall_angle_rad: 0.0,
                },
                RenderTree {
                    pos: [11.0 * tile_size, 11.0 * tile_size],
                    tree_type: 0,
                    sub_type: 1,
                    felled: true,
                    fall_angle_rad: 0.7,
                },
            ],
            units: vec![
                // Tracked tank moving across dry sand -> triggers `is_dry_dust_terrain` & biome dust tint!
                RenderUnit {
                    id: UnitId::new(1, 0),
                    code_name: String::from("core:tank"),
                    team: TeamId(0),
                    pos: [10.0 * tile_size, 12.0 * tile_size],
                    radius: 0.85,
                    speed: 2.2,
                    heading: 0.3,
                    domain: MoveDomain::Land,
                    chassis_shape: ChassisShape::Tank,
                    ..Default::default()
                },
                // Hovercraft over water tiles (5.5, 5.5) with `in_water = false` -> triggers `is_water_tile_at`!
                RenderUnit {
                    id: UnitId::new(2, 0),
                    code_name: String::from("core:hover_tank"),
                    team: TeamId(0),
                    pos: [5.5 * tile_size, 5.5 * tile_size],
                    radius: 0.85,
                    speed: 2.5,
                    heading: 0.5,
                    domain: MoveDomain::Hover,
                    in_water: false,
                    trail_style: TrailStyle::IonWake,
                    chassis_shape: ChassisShape::Hovercraft,
                    ..Default::default()
                },
                // Building using `building_transform` with `tile_size`.
                RenderUnit {
                    id: UnitId::new(3, 0),
                    code_name: String::from("core:land_factory_t1"),
                    team: TeamId(0),
                    pos: [13.0 * tile_size, 10.0 * tile_size],
                    radius: 1.5,
                    domain: MoveDomain::Land,
                    chassis_shape: ChassisShape::Factory,
                    is_structure: true,
                    selected: true,
                    ..Default::default()
                },
            ],
            wrecks: vec![RenderWreck {
                pos: [12.0 * tile_size, 13.0 * tile_size],
                radius: 1.2,
                heading: 0.4,
                code_name: Some(String::from("core:land_factory_t1")),
                smoke_intensity: 0.5,
                ..Default::default()
            }],
            fog_ghosts: vec![RenderFogGhost {
                pos: [15.0 * tile_size, 10.0 * tile_size],
                radius: 1.4,
                team: TeamId(1),
                code_name: String::from("core:land_factory_t1"),
                is_complete: true,
                ..Default::default()
            }],
            range_rings: vec![RenderRangeRing {
                pos: [13.0 * tile_size, 10.0 * tile_size],
                radius_tiles: 5.0,
                kind: RangeRingKind::Attack,
                dashed: false,
                alpha: 0.7,
            }],
            fog: Some(RenderFogGrid {
                width: map_w,
                height: map_h,
                cell_size: tile_size,
                cells: vec![FogVisibility::Visible as u8; total],
            }),
            ..Default::default()
        };

        let shared_map = full.extract_shared_map();
        assert_eq!(shared_map.props.len(), full.props.len());

        // Strip ALL static map fields from the per-frame snapshot (simulating zero-clone 144 Hz usage).
        let mut stripped = full.clone();
        stripped.map_width = 0;
        stripped.map_height = 0;
        stripped.tile_size = 1.0;
        stripped.biome = BiomeKind::NeonRidge;
        stripped.terrain.clear();
        stripped.elevation.clear();
        stripped.road_mask.clear();
        stripped.visual_material.clear();
        stripped.props.clear();

        let atlas = global_unit_atlas();
        let expected = prepare_frame(&full, 320, 240);
        let actual = prepare_frame_with_shared_map(&stripped, &shared_map, atlas, 320, 240);

        assert!(
            expected.ranges.ground_props_alpha.len() + expected.ranges.map_props_alpha.len() >= 4,
            "test fixture must exercise static map props"
        );
        assert_eq!(actual.uniforms, expected.uniforms);
        assert_eq!(actual.terrain_width, expected.terrain_width);
        assert_eq!(actual.terrain_height, expected.terrain_height);
        assert_eq!(actual.terrain_fingerprint, expected.terrain_fingerprint);
        assert_eq!(actual.terrain_rgba, expected.terrain_rgba);
        assert_eq!(actual.ranges, expected.ranges);
        assert_eq!(actual.instances, expected.instances);
        assert_eq!(actual.draw_calls, expected.draw_calls);
        assert_eq!(actual.vram_estimate_bytes, expected.vram_estimate_bytes);

        let (rgba_expected, _) = render_prepared_to_rgba(&expected);
        let (rgba_actual, _) = render_prepared_to_rgba(&actual);
        assert_eq!(
            rgba_actual, rgba_expected,
            "CPU software output must match bit-for-bit between full and stripped+SharedMapStatic ({biome:?})"
        );

        // Also verify presentation-filtered shared-map entrypoint!
        let pres = ViewerPresentation::default();
        let pres_expected =
            prepare_frame_with_presentation(&full, atlas, 320, 240, TeamId(0), &pres);
        let pres_actual = prepare_frame_with_presentation_and_shared_map(
            &stripped,
            &shared_map,
            atlas,
            320,
            240,
            TeamId(0),
            &pres,
        );
        assert_eq!(pres_actual.uniforms, pres_expected.uniforms);
        assert_eq!(pres_actual.ranges, pres_expected.ranges);
        assert_eq!(pres_actual.instances, pres_expected.instances);
    }
}

/// `P4NR-007`: Non-finite (`NaN`, `+Inf`, `-Inf`) and negative `RenderProjectile::arc_height`
/// values must be sanitized to `>= 0.0` finite values so zero `NaN`/`Inf` floats leak into
/// projectile transforms and negative values never shift shells downward.
#[test]
fn p4nr007_non_finite_and_negative_projectile_arc_height_sanitized() {
    let make_proj = |id: u32, arc_height: f32| RenderProjectile {
        id: ProjectileId::new(id, 1),
        kind: ProjectileKind::Ballistic,
        style: WeaponVisualStyle::ArtilleryShell,
        pos: [16.0, 16.0],
        prev_pos: [15.0, 16.0],
        angle: 0.0,
        radius: 0.3,
        trail_width: 0.25,
        age_secs: 0.4,
        arc_height,
        is_torpedo: false,
        core_color: Rgba8::from_rgb(255, 240, 180),
        neon_glow: Rgba8::from_rgb(255, 140, 40),
    };

    let make_snap = |projs: Vec<RenderProjectile>| RenderSnapshot {
        tick: Tick(10),
        time_secs: 0.5,
        biome: BiomeKind::NeonRidge,
        quality: RenderQuality::High,
        camera: Camera2D::new([16.0, 16.0], 24.0),
        map_width: 32,
        map_height: 32,
        tile_size: 1.0,
        terrain: vec![TerrainKind::IndustrialFloor; 32 * 32],
        projectiles: projs,
        ..Default::default()
    };

    // 1. NaN, +Inf, -Inf, and negative arc_height must emit ONLY finite GPU instance floats.
    let bad_snap = make_snap(vec![
        make_proj(1, f32::NAN),
        make_proj(2, f32::INFINITY),
        make_proj(3, f32::NEG_INFINITY),
        make_proj(4, -5.0),
    ]);
    let prep_bad = prepare_frame(&bad_snap, 256, 256);
    let ordnance_count = prep_bad
        .instances
        .iter()
        .filter(|i| i.kind() == KIND_ORDNANCE)
        .count();
    assert_eq!(
        ordnance_count, 4,
        "all 4 projectiles must still emit sanitized ordnance instances"
    );
    for (idx, inst) in prep_bad.instances.iter().enumerate() {
        for field in [
            inst.transform,
            inst.rot_kind,
            inst.color_primary,
            inst.color_accent,
            inst.params,
        ] {
            for val in field {
                assert!(
                    val.is_finite(),
                    "instance {idx} leaked non-finite float {val} from bad arc_height: {inst:?}"
                );
            }
        }
    }

    // 2. Negative `arc_height = -5.0` and `f32::NAN` must both match `arc_height = 0.0` exactly
    //    (clamped to 0.0, never shifting the projectile downward!).
    let zero_prep = prepare_frame(&make_snap(vec![make_proj(10, 0.0)]), 256, 256);
    let neg_prep = prepare_frame(&make_snap(vec![make_proj(10, -5.0)]), 256, 256);
    let nan_prep = prepare_frame(&make_snap(vec![make_proj(10, f32::NAN)]), 256, 256);
    let inf_prep = prepare_frame(&make_snap(vec![make_proj(10, f32::INFINITY)]), 256, 256);
    assert_eq!(neg_prep.instances, zero_prep.instances);
    assert_eq!(nan_prep.instances, zero_prep.instances);
    assert_eq!(inf_prep.instances, zero_prep.instances);

    // 3. Above-fog `seen_shells` path via `ViewerPresentation` also stays 100% finite!
    let mut fog_snap = make_snap(vec![make_proj(20, f32::NAN)]);
    fog_snap.fog = Some(RenderFogGrid {
        width: 32,
        height: 32,
        cell_size: 1.0,
        cells: vec![FogVisibility::Visible as u8; 32 * 32],
    });
    let mut pres = ViewerPresentation::default();
    pres.record_presented(TeamId(0), &fog_snap, 256, 256);
    let atlas = global_unit_atlas();
    let prep_seen = prepare_frame_with_presentation(&fog_snap, atlas, 256, 256, TeamId(0), &pres);
    assert_eq!(prep_seen.ranges.seen_shells.len(), 1);
    let seen_inst = prep_seen.instances[prep_seen.ranges.seen_shells.start as usize];
    for val in seen_inst.transform {
        assert!(val.is_finite(), "seen_shells transform must be finite");
    }
}
