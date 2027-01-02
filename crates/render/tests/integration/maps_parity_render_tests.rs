//! Renderer regression tests for Wave 2 Map Parity (`MAP-005` live destructible trees,
//! `MAP-007` per-cell visual material identity across software/GPU packing & interpolation).

use rw_render::{
    Camera2D, RenderSnapshot, RenderTree, compute_terrain_fingerprint, interpolate_snapshots_into,
    prepare_frame, render_snapshot_software,
};
use rw_types::{BiomeKind, TerrainKind, TerrainVisualMaterial};

fn flat_snapshot(
    width: u32,
    height: u32,
    biome: BiomeKind,
    terrain: TerrainKind,
    vmat: TerrainVisualMaterial,
) -> RenderSnapshot {
    let n = (width as usize) * (height as usize);
    RenderSnapshot {
        map_width: width,
        map_height: height,
        biome,
        terrain: vec![terrain; n],
        elevation: vec![0; n],
        road_mask: vec![0; n],
        visual_material: vec![vmat as u8; n],
        camera: Camera2D {
            center: [6.0, 6.0],
            zoom: 24.0,
            ..Camera2D::default()
        },
        ..RenderSnapshot::default()
    }
}

fn center_avg_rgb(rgba: &[u8], width: u32, height: u32) -> (f32, f32, f32) {
    let mut red = 0.0_f32;
    let mut green = 0.0_f32;
    let mut blue = 0.0_f32;
    let mut count = 0.0_f32;
    for py in (height / 4)..(3 * height / 4) {
        for px in (width / 4)..(3 * width / 4) {
            let idx = ((py * width + px) * 4) as usize;
            red += f32::from(rgba[idx]);
            green += f32::from(rgba[idx + 1]);
            blue += f32::from(rgba[idx + 2]);
            count += 1.0;
        }
    }
    (red / count, green / count, blue / count)
}

#[test]
fn map_005_live_destructible_trees_batch_and_render_standing_vs_felled() {
    let mut standing = flat_snapshot(
        12,
        12,
        BiomeKind::NeonRidge,
        TerrainKind::IndustrialFloor,
        TerrainVisualMaterial::Default,
    );
    standing.trees.push(RenderTree {
        pos: [6.0, 6.0],
        tree_type: 1,
        sub_type: 2,
        felled: false,
        fall_angle_rad: 0.0,
    });

    let mut felled = standing.clone();
    felled.trees[0].felled = true;
    felled.trees[0].fall_angle_rad = core::f32::consts::FRAC_PI_4;

    let frame_standing = prepare_frame(&standing, 160, 160);
    assert!(
        !frame_standing.ranges.map_props_alpha.is_empty(),
        "standing live tree must emit canopy instance into map_props_alpha"
    );
    assert!(
        frame_standing.ranges.ground_props_alpha.is_empty(),
        "standing live tree must not emit fallen log into ground_props_alpha"
    );

    let frame_felled = prepare_frame(&felled, 160, 160);
    assert!(
        frame_felled.ranges.map_props_alpha.is_empty(),
        "felled live tree must not emit standing canopy into map_props_alpha"
    );
    assert!(
        !frame_felled.ranges.ground_props_alpha.is_empty(),
        "felled live tree must emit fallen log into ground_props_alpha"
    );

    let (rgba_standing, _) = render_snapshot_software(&standing, 160, 160);
    let (rgba_felled, _) = render_snapshot_software(&felled, 160, 160);
    let diff_pixels = rgba_standing
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_felled.as_chunks::<4>().0.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        diff_pixels > 50,
        "felling a live destructible tree must visibly change rendered pixels (diff={diff_pixels})"
    );

    // Interpolation preserves live trees and visual material across frames.
    let mut interp = RenderSnapshot::default();
    interpolate_snapshots_into(&standing, &felled, 0.75, &mut interp);
    assert_eq!(interp.trees.len(), 1);
    assert!(interp.trees[0].felled);
    assert!((interp.trees[0].fall_angle_rad - core::f32::consts::FRAC_PI_4).abs() < 1e-4);
}

#[test]
#[allow(clippy::too_many_lines)]
fn map_007_visual_material_identity_in_software_renderer_and_terrain_fingerprint() {
    // 1. Ice Lake frozen obstacles: MoltenSlag + FrozenIceBarrier renders cool icy blue, NOT orange lava.
    let lava_default = flat_snapshot(
        12,
        12,
        BiomeKind::ToxicHighlands,
        TerrainKind::MoltenSlag,
        TerrainVisualMaterial::Default,
    );
    let ice_barrier = flat_snapshot(
        12,
        12,
        BiomeKind::ToxicHighlands,
        TerrainKind::MoltenSlag,
        TerrainVisualMaterial::FrozenIceBarrier,
    );
    assert_ne!(
        compute_terrain_fingerprint(&lava_default),
        compute_terrain_fingerprint(&ice_barrier),
        "terrain fingerprint must include visual_material overrides"
    );
    let (lr, _, lb) = center_avg_rgb(
        &render_snapshot_software(&lava_default, 128, 128).0,
        128,
        128,
    );
    let (ir, _, ib) = center_avg_rgb(
        &render_snapshot_software(&ice_barrier, 128, 128).0,
        128,
        128,
    );
    assert!(
        lr > lb + 25.0,
        "default MoltenSlag should render warm lava (r={lr}, b={lb})"
    );
    assert!(
        ib > ir + 15.0,
        "FrozenIceBarrier should render cool blue ice (r={ir}, b={ib})"
    );

    // 2. Tornado Eye grass cells: ToxicHighlands + Plain + TemperateGrass renders green, NOT bright snow.
    let snow_plain = flat_snapshot(
        12,
        12,
        BiomeKind::ToxicHighlands,
        TerrainKind::IndustrialFloor,
        TerrainVisualMaterial::Default,
    );
    let grass_plain = flat_snapshot(
        12,
        12,
        BiomeKind::ToxicHighlands,
        TerrainKind::IndustrialFloor,
        TerrainVisualMaterial::TemperateGrass,
    );
    let (sr, sg, sb) = center_avg_rgb(&render_snapshot_software(&snow_plain, 128, 128).0, 128, 128);
    let (gr, gg, gb) = center_avg_rgb(
        &render_snapshot_software(&grass_plain, 128, 128).0,
        128,
        128,
    );
    assert!(
        sr > 160.0 && sg > 160.0 && sb > 160.0,
        "ToxicHighlands default plain is snow ({sr},{sg},{sb})"
    );
    assert!(
        gg > gr + 15.0 && gg > gb + 15.0,
        "TemperateGrass override must render green ({gr},{gg},{gb})"
    );

    // 3. Sunken Marsh sand-to-shallow transitions: AcidWetlands + AcidSwamp + CoastalSandTransition renders warm sand.
    let acid_default = flat_snapshot(
        12,
        12,
        BiomeKind::AcidWetlands,
        TerrainKind::AcidSwamp,
        TerrainVisualMaterial::Default,
    );
    let sand_trans = flat_snapshot(
        12,
        12,
        BiomeKind::AcidWetlands,
        TerrainKind::AcidSwamp,
        TerrainVisualMaterial::CoastalSandTransition,
    );
    let (ar, ag, _) = center_avg_rgb(
        &render_snapshot_software(&acid_default, 128, 128).0,
        128,
        128,
    );
    let (cr, cg, cb) = center_avg_rgb(&render_snapshot_software(&sand_trans, 128, 128).0, 128, 128);
    assert!(ag > ar, "default AcidSwamp is greenish ({ar},{ag})");
    assert!(
        cr > cb + 15.0 && cr >= cg - 10.0,
        "CoastalSandTransition must render warm sand ({cr},{cg},{cb})"
    );

    // 4. ShallowWaterSurface override: DeepWater + ShallowWaterSurface matches ShallowWater without
    //    the dark DeepWater shelf seam (`P2NR-028` / `P2NR-032`).
    let deep_default = flat_snapshot(
        12,
        12,
        BiomeKind::DarkArchipelago,
        TerrainKind::DeepWater,
        TerrainVisualMaterial::Default,
    );
    let shallow_default = flat_snapshot(
        12,
        12,
        BiomeKind::DarkArchipelago,
        TerrainKind::ShallowWater,
        TerrainVisualMaterial::Default,
    );
    let shallow_override = flat_snapshot(
        12,
        12,
        BiomeKind::DarkArchipelago,
        TerrainKind::DeepWater,
        TerrainVisualMaterial::ShallowWaterSurface,
    );
    assert_ne!(
        compute_terrain_fingerprint(&deep_default),
        compute_terrain_fingerprint(&shallow_override),
        "terrain fingerprint must distinguish ShallowWaterSurface from default DeepWater"
    );
    let (shallow_px, _) = render_snapshot_software(&shallow_default, 128, 128);
    let (override_px, _) = render_snapshot_software(&shallow_override, 128, 128);
    let (deep_px, _) = render_snapshot_software(&deep_default, 128, 128);
    let shallow_vs_override = mean_rgb_diff(&shallow_px, &override_px);
    let deep_vs_override = mean_rgb_diff(&deep_px, &override_px);
    assert!(
        shallow_vs_override < 0.5,
        "DeepWater + ShallowWaterSurface must match ShallowWater without +0.18 shelf bias seam (diff={shallow_vs_override:.3})"
    );
    assert!(
        deep_vs_override > 15.0,
        "DeepWater + ShallowWaterSurface must look distinctly brighter than default DeepWater (diff={deep_vs_override:.3})"
    );
}

fn mean_rgb_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        sum += u64::from(pa[0].abs_diff(pb[0]))
            + u64::from(pa[1].abs_diff(pb[1]))
            + u64::from(pa[2].abs_diff(pb[2]));
        count += 3;
    }
    #[allow(clippy::cast_precision_loss)]
    {
        sum as f64 / count.max(1) as f64
    }
}

#[test]
fn map_005_and_map_007_gpu_vs_cpu_parity() {
    let mut trees_scene = flat_snapshot(
        12,
        12,
        BiomeKind::NeonRidge,
        TerrainKind::IndustrialFloor,
        TerrainVisualMaterial::Default,
    );
    trees_scene.trees.push(RenderTree {
        pos: [5.0, 6.0],
        tree_type: 1,
        sub_type: 0,
        felled: false,
        fall_angle_rad: 0.0,
    });
    trees_scene.trees.push(RenderTree {
        pos: [7.5, 6.0],
        tree_type: 2,
        sub_type: 1,
        felled: true,
        fall_angle_rad: 0.65,
    });

    let scenarios = [
        ("map005_standing_and_felled_trees", trees_scene),
        (
            "map007_frozen_ice_barrier",
            flat_snapshot(
                12,
                12,
                BiomeKind::ToxicHighlands,
                TerrainKind::MoltenSlag,
                TerrainVisualMaterial::FrozenIceBarrier,
            ),
        ),
        (
            "map007_temperate_grass",
            flat_snapshot(
                12,
                12,
                BiomeKind::ToxicHighlands,
                TerrainKind::IndustrialFloor,
                TerrainVisualMaterial::TemperateGrass,
            ),
        ),
        (
            "map007_coastal_sand_transition",
            flat_snapshot(
                12,
                12,
                BiomeKind::AcidWetlands,
                TerrainKind::AcidSwamp,
                TerrainVisualMaterial::CoastalSandTransition,
            ),
        ),
        (
            "map007_shallow_water_surface",
            flat_snapshot(
                12,
                12,
                BiomeKind::DarkArchipelago,
                TerrainKind::DeepWater,
                TerrainVisualMaterial::ShallowWaterSurface,
            ),
        ),
    ];

    crate::run_headless_gpu_test(|renderer| {
        for (label, snap) in &scenarios {
            let (cpu_px, _) = render_snapshot_software(snap, 128, 128);
            let (gpu_px, _) = renderer.render_to_rgba(snap, 128, 128)?;
            let diff = mean_rgb_diff(&cpu_px, &gpu_px);
            assert!(
                diff < 3.5,
                "GPU vs CPU parity failed for {label}: mean_rgb_diff={diff:.3}"
            );
        }
        Ok(())
    });
}
