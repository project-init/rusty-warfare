//! Viewer-filtered overhead and projectile presentation on both rasterizers.

use rw_render::{
    Camera2D, FogVisibility, RenderFogGrid, RenderProjectile, RenderSnapshot, RenderUnit,
    TransportOccupancy, ViewerPresentation, active_unit_atlas, batch,
    prepare_frame_with_presentation, render_prepared_to_rgba_with_atlas,
};
use rw_types::{ProjectileId, ProjectileKind, Rgba8, TeamId, UnitId, WeaponVisualStyle};

fn snapshot() -> RenderSnapshot {
    RenderSnapshot {
        camera: Camera2D::new([16., 16.], 24.),
        ..RenderSnapshot::default()
    }
}

#[test]
fn cargo_slots_follow_selection_and_health_setting_only() {
    let atlas = active_unit_atlas();
    let id = UnitId::new(15, 3);
    let mut view = ViewerPresentation::default();
    let mut frame = snapshot();
    frame.units.push(RenderUnit {
        id,
        code_name: "dropship".into(),
        pos: [16., 16.],
        altitude: 0.6,
        hp_frac: 0.75,
        shield_frac: 0.5,
        production_progress: 0.4,
        ..RenderUnit::default()
    });
    for selected in [true, false] {
        for always in [true, false] {
            frame.units[0].selected = selected;
            frame.always_show_hp_bars = always;
            for (used, capacity) in [(0, 0), (0, 4), (1, 4), (3, 4), (4, 4), (9, 4), (11, 12)] {
                view.transports
                    .insert(id, TransportOccupancy { used, capacity });
                let prepared =
                    prepare_frame_with_presentation(&frame, &atlas, 128, 128, TeamId(0), &view);
                let slots: Vec<_> = prepared
                    .instances
                    .iter()
                    .filter(|i| {
                        i.kind() == batch::KIND_OVERLAY && i.subkind() == batch::SUB_CARGO_SLOTS
                    })
                    .collect();
                assert_eq!(
                    slots.len(),
                    usize::from((always || selected) && capacity != 0)
                );
                if let Some(slot) = slots.first() {
                    assert!((slot.params[0] - f32::from(used.min(capacity))).abs() < f32::EPSILON);
                    assert!((slot.params[1] - f32::from(capacity)).abs() < f32::EPSILON);
                    for bar in prepared.instances.iter().filter(|i| {
                        i.kind() == batch::KIND_OVERLAY && i.subkind() == batch::SUB_STATUS_BAR
                    }) {
                        assert!(
                            (slot.transform[1] - bar.transform[1]).abs()
                                >= slot.transform[3] + bar.transform[3]
                        );
                    }
                }
            }
        }
    }
    frame.units[0].selected = true;
    frame.units[0].id = UnitId::new(15, 4);
    let redacted = prepare_frame_with_presentation(&frame, &atlas, 128, 128, TeamId(0), &view);
    assert!(
        !redacted
            .instances
            .iter()
            .any(|i| i.kind() == batch::KIND_OVERLAY && i.subkind() == batch::SUB_CARGO_SLOTS)
    );
}

#[test]
fn slot_interiors_fill_from_left_to_right_on_both_paths() {
    let atlas = active_unit_atlas();
    let mut frame = snapshot();
    frame.always_show_hp_bars = true;
    frame.units.push(RenderUnit {
        pos: [16., 16.],
        radius: 1.,
        ..RenderUnit::default()
    });
    let mut view = ViewerPresentation::default();
    let mut last: Option<(Vec<u8>, Option<Vec<u8>>)> = None;
    for used in [0, 1, 4] {
        view.transports
            .insert(frame.units[0].id, TransportOccupancy { used, capacity: 4 });
        let prepared = prepare_frame_with_presentation(&frame, &atlas, 128, 128, TeamId(0), &view);
        let cpu = render_prepared_to_rgba_with_atlas(&prepared, &atlas).0;
        let device = crate::run_headless_gpu_test(|gpu| {
            gpu.render_to_rgba_with_presentation(&frame, 128, 128, TeamId(0), &view)
                .map(|(px, _)| px)
        });
        if let Some((prev_cpu, prev_device)) = last {
            check_fill(&prev_cpu, &cpu, used);
            if let (Some(a), Some(b)) = (prev_device.as_ref(), device.as_ref()) {
                check_fill(a, b, used);
            }
        }
        last = Some((cpu, device));
    }
}

fn check_fill(before: &[u8], after: &[u8], used: u16) {
    let changed: Vec<_> = before
        .as_chunks::<4>()
        .0
        .iter()
        .zip(after.as_chunks::<4>().0.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| i % 128)
        .collect();
    assert!(!changed.is_empty(), "expected slot fill for {used}");
    if used == 1 {
        assert!(changed.iter().all(|x| *x < 53));
    } else {
        assert!(changed.iter().all(|x| *x >= 53));
    }
}

#[test]
fn shell_history_requires_an_actual_in_view_draw_and_expires() {
    let mut frame = snapshot();
    let team = TeamId(2);
    let id = ProjectileId::new(7, 3);
    let mut history = ViewerPresentation::default();
    let atlas = active_unit_atlas();
    frame.projectiles.push(RenderProjectile {
        id,
        kind: ProjectileKind::Ballistic,
        style: WeaponVisualStyle::ArtilleryShell,
        pos: [16., 16.],
        prev_pos: [15., 16.],
        angle: 0.,
        radius: 0.25,
        trail_width: 0.14,
        neon_glow: Rgba8::from_rgb(255, 200, 0),
        core_color: Rgba8::from_rgb(255, 255, 255),
        age_secs: 0.2,
        arc_height: 0.,
        is_torpedo: false,
    });
    frame.fog = Some(RenderFogGrid::filled(64, 64, 1., FogVisibility::Visible));
    frame.camera.center = [22., 16.];
    history.record_presented(team, &frame, 128, 128);
    assert!(!history.has_seen_shell(team, id));
    frame.camera.center = [16., 16.];
    let grid = frame.fog.as_mut().unwrap();
    grid.cells[16 * 64 + 16] = FogVisibility::Explored as u8;
    assert!(grid.sample_visibility([16., 16.]) > 0.5);
    history.record_presented(team, &frame, 128, 128);
    assert!(!history.has_seen_shell(team, id));
    frame.fog.as_mut().unwrap().cells[16 * 64 + 16] = FogVisibility::Visible as u8;
    let visible = prepare_frame_with_presentation(&frame, &atlas, 128, 128, team, &history);
    assert_eq!(visible.ranges.ordnance_additive.len(), 1);
    let _ = render_prepared_to_rgba_with_atlas(&visible, &atlas);
    history.record_presented(team, &frame, 128, 128);
    assert!(history.has_seen_shell(team, id));
    assert!(!history.has_seen_shell(TeamId(1), id));
    frame.fog = Some(RenderFogGrid::filled(64, 64, 1., FogVisibility::Unexplored));
    for viewer in [TeamId(1), team] {
        let prepared = prepare_frame_with_presentation(&frame, &atlas, 128, 128, viewer, &history);
        assert_eq!(
            prepared.ranges.seen_shells.len(),
            usize::from(viewer == team)
        );
        assert_eq!(
            prepared.ranges.ordnance_additive.len(),
            usize::from(viewer != team)
        );
        let lit = |pixels: &[u8]| pixels.as_chunks::<4>().0.iter().any(|p| p[0] > 0);
        assert_eq!(
            lit(&render_prepared_to_rgba_with_atlas(&prepared, &atlas).0),
            viewer == team
        );
        if let Some(gpu_px) = crate::run_headless_gpu_test(|gpu| {
            gpu.render_to_rgba_with_presentation(&frame, 128, 128, viewer, &history)
                .map(|(px, _)| px)
        }) {
            assert_eq!(lit(&gpu_px), viewer == team);
        }
    }
    frame.camera.center = [32., 32.];
    history.record_presented(team, &frame, 128, 128);
    assert!(history.has_seen_shell(team, id));
    assert!(!history.has_seen_shell(team, ProjectileId::new(7, 4)));
    frame.camera.center = [16., 16.];
    for kind in [
        ProjectileKind::Beam,
        ProjectileKind::InstantHit,
        ProjectileKind::Homing,
        ProjectileKind::Nuke,
        ProjectileKind::AntiNuke,
    ] {
        frame.projectiles[0].kind = kind;
        let prepared = prepare_frame_with_presentation(&frame, &atlas, 128, 128, team, &history);
        assert!(prepared.ranges.seen_shells.is_empty());
    }
    frame.projectiles.clear();
    history.record_presented(team, &frame, 128, 128);
    assert!(!history.has_seen_shell(team, id));
}

#[test]
fn prepare_frame_with_presentation_and_shared_map_reuses_static_fingerprint() {
    let mut frame = snapshot();
    let team = TeamId(0);
    let mut history = ViewerPresentation::default();
    let atlas = active_unit_atlas();
    let shared_map = rw_render::SharedMapStatic::from_snapshot(&frame);
    frame.fog = Some(RenderFogGrid::filled(64, 64, 1., FogVisibility::Visible));

    let prepared = rw_render::prepare_frame_with_presentation_and_shared_map(
        &frame,
        &shared_map,
        &atlas,
        128,
        128,
        team,
        &history,
    );
    assert_eq!(prepared.terrain_fingerprint, shared_map.fingerprint);
    assert_eq!(prepared.viewport_width, 128);
    assert_eq!(prepared.viewport_height, 128);
    history.record_presented(team, &frame, 128, 128);
    let prepared_again = rw_render::prepare_frame_with_presentation_and_shared_map(
        &frame,
        &shared_map,
        &atlas,
        128,
        128,
        team,
        &history,
    );
    assert_eq!(prepared_again.terrain_fingerprint, shared_map.fingerprint);
}
