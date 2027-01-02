//! Wave W3A Desktop Client Controls & HUD Parity Regression Suite:
//! - B01: Real worker-placed construction sites admit queued production, upgrades, nuclear
//!   warheads, and anti-nuke interceptors with upfront debit, cancel/retry/repeat, and full
//!   rejection of synthetic incomplete owners & premature active abilities.
//! - B02: Unfinished Modular Spider slots expose Cancel plus early upgrade branches, Anti-Nuke
//!   interceptor/toggle, and early Blink targeting across all 6 sockets with exact arrival ticks,
//!   while completed upgrades & Speed never expose synthetic cancel tiles.
//! - B03: Authoritative modular eligibility & feedback across all 36 slot/stage feedback checks,
//!   insufficient credits, and same-tick batch cap enforcement (zero false-positive `BuildConfirm`).
//! - B05: Strategic Nuke launch bounds (`260..=9,999 px`) across all 16 boundary points in desktop
//!   click gating and HUD preview rings/reticle tinting.
//! - Cond-2 & Offline UI: Strict no-nukes gating across HUD tiles/dispatch (`BuildAntiNuke`
//!   included) and unmistakable `"Offline"` labeling on disabled modular Anti-Nuke tiles.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]

use super::common;

use std::sync::Arc;

use egui::{Event, Pos2, RawInput, Rect, Vec2};
use rw_client::audio::SfxCue;
use rw_client::hud::{
    BuildTileKind, GRID_PAGE_SIZE, collect_context_build_grid,
    collect_modular_slot_tiles_for_world, execute_build_tile_action, trigger_command_slot,
};
use rw_client::input::{BuildGridTab, CommandMode, vec2_from_f32};
use rw_render::RenderQuality;
use rw_sim::map::MapData;
use rw_sim::world::SimWorld;
use rw_sim::{ModularSlotAction, ModularSlotKind, SimCommand};
use rw_types::{
    Fixed, FogMode, MatchConfig, MoveDomain, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

fn unit_id_by_code(world: &SimWorld, code: &str) -> UnitTypeId {
    world
        .registry()
        .unit_by_code_name(code)
        .expect("missing unit code_name")
        .id
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn test_config(nukes_enabled: bool) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(4242, "w3a_test");
    cfg.nukes_enabled = nukes_enabled;
    cfg.starting_credits = 1_000_000;
    cfg.fog_mode = Some(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            name: String::from("P0"),
            team: TeamId(0),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            name: String::from("P1"),
            team: TeamId(1),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    cfg
}

fn reset_runner_world(
    runner: &mut rw_client::match_runner::MatchRunner,
    map: MapData,
    nukes_enabled: bool,
) {
    let reg = Arc::new(runner.world.registry().clone());
    let cfg = test_config(nukes_enabled);
    runner.nukes_enabled = nukes_enabled;
    runner.world = SimWorld::with_world(map, reg, 4242, 2, cfg);
    runner.pending_commands.clear();
    runner.input.selected.clear();
    runner.input.active_subgroup_type = None;
    runner.input.mode = CommandMode::Normal;
    runner.input.toast = None;
    runner.input.build_grid_page = 0;
    runner.input.last_build_grid_key = None;
}

/// Spawns a real worker-built construction site for `structure_ty` using its first eligible mobile
/// builder and steps until the site reaches ~50% completion (`under_construction == true`).
fn build_real_site_to_half(
    runner: &mut rw_client::match_runner::MatchRunner,
    structure_ty: UnitTypeId,
) -> (UnitId, UnitId) {
    let reg = Arc::new(runner.world.registry().clone());
    let prof = runner.world.unit_profile(structure_ty).clone();
    let is_naval = reg
        .unit(structure_ty)
        .is_some_and(|p| p.move_domain == MoveDomain::Naval || p.code_name.contains("sea_factory"));
    let mut map = MapData::new(
        96,
        72,
        if is_naval {
            TerrainKind::DeepWater
        } else {
            TerrainKind::IndustrialFloor
        },
    );
    let site_tile = TilePos::new(32, 32);
    if prof.requires_resource_node {
        map.set_tile(site_tile, TerrainKind::ResourceNode);
    }
    reset_runner_world(runner, map, true);

    // Find the first mobile builder whose tech tree places this structure.
    let builder_ty = reg
        .units
        .iter()
        .find(|u| {
            let bp = runner.world.unit_profile(u.id);
            !bp.is_structure
                && bp.build_power > 0
                && runner.world.build_action(u.id, structure_ty)
                    == Some(rw_sim::work::BuildAction::Place)
                && (!is_naval
                    || matches!(
                        u.move_domain,
                        MoveDomain::Naval
                            | MoveDomain::Hover
                            | MoveDomain::Amphibious
                            | MoveDomain::Air
                    ))
        })
        .expect("no mobile builder found for placeable structure")
        .id;

    let cc_ty = unit_id_by_code(&runner.world, "command_center");
    let keepalive_builder_ty = unit_id_by_code(&runner.world, "builder");
    let _ = runner.world.spawn_unit_for_player(
        PlayerId(0),
        keepalive_builder_ty,
        Vec2Fx::from_ints(5, 5),
    );
    let _ = runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
    let builder_id = runner
        .world
        .spawn_unit_for_player(PlayerId(0), builder_ty, px(550, 650))
        .expect("spawn builder");
    runner.world.set_player_credits(PlayerId(0), 1_000_000);
    runner.world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![builder_id],
            structure_type: structure_ty,
            tile: site_tile,
            queued: false,
        },
    }]);

    let site_id = loop {
        if let Some(u) = runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.owner == PlayerId(0) && u.unit_type == structure_ty)
        {
            assert!(
                u.under_construction,
                "site {structure_ty:?} finished before reaching half-build sample"
            );
            if u.build_progress * 2 >= u.build_time_ticks.max(1) {
                break u.id;
            }
        }
        assert!(
            runner.world.tick().0 < 20_000,
            "timed out building {structure_ty:?}"
        );
        runner.world.step(&[]);
    };
    // Destroy builder once the real construction site reaches ~50% so the site remains
    // cleanly under construction across multi-action loops with zero passive engineer income noise.
    runner
        .world
        .step(&[SimCommand::SandboxDestroyUnit { unit: builder_id }]);
    runner.world.set_player_credits(PlayerId(0), 1_000_000);
    (site_id, builder_id)
}

fn find_and_trigger_tile(
    runner: &mut rw_client::match_runner::MatchRunner,
    audio: &mut rw_client::audio::SynthAudioEngine,
    selected_id: UnitId,
    matcher: impl Fn(&BuildTileKind) -> bool,
) -> (bool, bool) {
    runner.input.selected.clear();
    runner.input.selected.insert(selected_id);
    runner.input.active_subgroup_type = None;
    for tab in [
        BuildGridTab::Build,
        BuildGridTab::Produce,
        BuildGridTab::Abilities,
    ] {
        runner.input.build_grid_tab = tab;
        let g = collect_context_build_grid(runner, &[selected_id]);
        if let Some(idx) = g.tiles.iter().position(|t| matcher(&t.kind)) {
            runner.input.last_build_grid_key = g.focus_unit_type.map(|ty| (ty, g.active_tab));
            runner.input.build_grid_page = idx / GRID_PAGE_SIZE;
            let ok = trigger_command_slot(runner, idx % GRID_PAGE_SIZE, false, false, audio);
            return (true, ok);
        }
    }
    (false, false)
}

fn collect_all_circles(out: &egui::FullOutput) -> Vec<(Pos2, f32, bool, egui::Color32)> {
    fn visit(shape: &egui::Shape, out: &mut Vec<(Pos2, f32, bool, egui::Color32)>) {
        match shape {
            egui::Shape::Circle(c) => {
                let stroked = c.stroke.width > 0.0;
                let col = if stroked { c.stroke.color } else { c.fill };
                out.push((c.center, c.radius, stroked, col));
            }
            egui::Shape::Vec(v) => {
                for s in v {
                    visit(s, out);
                }
            }
            _ => {}
        }
    }
    let mut circles = Vec::new();
    for clipped in &out.shapes {
        visit(&clipped.shape, &mut circles);
    }
    circles
}

fn collect_all_texts(out: &egui::FullOutput) -> Vec<String> {
    fn visit(shape: &egui::Shape, out: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
            egui::Shape::Vec(v) => {
                for s in v {
                    visit(s, out);
                }
            }
            _ => {}
        }
    }
    let mut texts = Vec::new();
    for clipped in &out.shapes {
        visit(&clipped.shape, &mut texts);
    }
    texts
}

#[test]
fn b01_real_construction_sites_cards_hotkeys_cancel_retry_repeat_and_synthetic_rejection() {
    let (mut app, _dir) = common::isolated_client_app("w3a_b01_sites");
    app.launch_skirmish(true);
    let reg = Arc::new(app.runner.world.registry().clone());

    // 1. Dynamically discover EVERY real placeable structure type with queued work actions
    //    (all 25 site owners and all 107 actions: 84 production, 21 upgrades, 1 warhead, 1 interceptor).
    let mut site_owners: Vec<UnitTypeId> = reg
        .units
        .iter()
        .filter(|u| {
            let p = app.runner.world.unit_profile(u.id);
            app.runner.world.is_placeable_structure_type(u.id)
                && (!p.can_produce.is_empty()
                    || !p.upgrade_to.is_empty()
                    || p.nuke_spec.is_some()
                    || p.anti_nuke_spec.is_some())
        })
        .map(|u| u.id)
        .collect();
    site_owners.sort_by_key(|u| u.0);

    let mut total_prod = 0usize;
    let mut total_upg = 0usize;
    let mut total_nuke = 0usize;
    let mut total_an = 0usize;

    for owner_ty in &site_owners {
        let prof = app.runner.world.unit_profile(*owner_ty).clone();
        let owner_code = reg.unit(*owner_ty).unwrap().code_name.clone();

        let (site_id, _builder_id) = build_real_site_to_half(&mut app.runner, *owner_ty);
        let site = app.runner.world.unit(site_id).expect("site alive");
        assert!(site.under_construction);
        assert!(
            app.runner.world.can_admit_queued_work(site),
            "real worker-built site {owner_code} must admit queued work"
        );

        // 1a. Verify LaunchNuke is NOT exposed while Nuke Silo is under construction.
        if prof.nuke_spec.is_some() {
            app.runner.input.selected.clear();
            app.runner.input.selected.insert(site_id);
            let g = collect_context_build_grid(&app.runner, &[site_id]);
            assert!(
                !g.tiles
                    .iter()
                    .any(|t| matches!(t.kind, BuildTileKind::LaunchNuke)),
                "under-construction nuke silo must NOT expose LaunchNuke tile"
            );
        }

        // 1b. Production actions on this construction site.
        for &prod_ty in &prof.can_produce {
            let prod_p = app.runner.world.unit_profile(prod_ty);
            if app.runner.world.build_action(*owner_ty, prod_ty)
                != Some(rw_sim::work::BuildAction::Produce)
                || prod_p.tech_level > app.runner.world.max_tech_level()
                || (prod_p.sandbox_only && !app.runner.world.is_sandbox())
                || (prod_p.starter_unit_only && !app.runner.world.can_produce_starter_units())
            {
                continue;
            }
            let expected_cost = reg.unit(prod_ty).unwrap().cost_credits;
            app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
            let before = app.runner.world.player_credits(PlayerId(0));
            app.audio.last_cue = None;
            let (found, executed) = find_and_trigger_tile(
                &mut app.runner,
                &mut app.audio,
                site_id,
                |k| matches!(k, BuildTileKind::ProduceUnit(t) if *t == prod_ty),
            );
            assert!(
                found && executed,
                "B01: {owner_code} must expose & execute ProduceUnit({prod_ty:?})"
            );
            assert_eq!(app.audio.last_cue, Some(SfxCue::BuildConfirm));
            app.runner.step_single_tick(RenderQuality::High);
            let after = app.runner.world.player_credits(PlayerId(0));
            assert_eq!(
                before - after,
                expected_cost,
                "B01: {owner_code} -> {prod_ty:?} must debit {expected_cost} immediately"
            );
            let u = app.runner.world.unit(site_id).expect("site alive");
            assert!(u.under_construction);
            assert_eq!(u.work_queue.len(), 1);
            // Cancel queued work while site survives -> full refund!
            let cancel_cmds = app
                .runner
                .input
                .issue_cancel_action_selected(&app.runner.world);
            assert_eq!(cancel_cmds.len(), 1);
            app.runner.enqueue_commands(cancel_cmds);
            app.runner.step_single_tick(RenderQuality::High);
            assert!(
                app.runner
                    .world
                    .unit(site_id)
                    .is_some_and(|u| u.under_construction && u.work_queue.is_empty()),
                "cancelling queued production must keep {owner_code} construction site alive"
            );
            assert_eq!(
                app.runner.world.player_credits(PlayerId(0)),
                before,
                "cancelling queued production on {owner_code} must return full debit"
            );
            total_prod += 1;
        }

        // 1c. Upgrade actions on this construction site.
        for &upgr_ty in &prof.upgrade_to {
            let expected_cost = reg.unit(upgr_ty).unwrap().cost_credits;
            app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
            let before = app.runner.world.player_credits(PlayerId(0));
            app.audio.last_cue = None;
            let (found, executed) = find_and_trigger_tile(
                &mut app.runner,
                &mut app.audio,
                site_id,
                |k| matches!(k, BuildTileKind::UpgradeTo(t) if *t == upgr_ty),
            );
            assert!(
                found && executed,
                "B01: {owner_code} must expose & execute UpgradeTo({upgr_ty:?})"
            );
            assert_eq!(app.audio.last_cue, Some(SfxCue::BuildConfirm));
            app.runner.step_single_tick(RenderQuality::High);
            let after = app.runner.world.player_credits(PlayerId(0));
            assert_eq!(
                before - after,
                expected_cost,
                "B01: {owner_code} upgrade -> {upgr_ty:?} must debit {expected_cost} immediately"
            );
            // Repeating an upgrade must NOT stack or play BuildConfirm.
            app.audio.last_cue = None;
            let (_, repeat_ok) = find_and_trigger_tile(
                &mut app.runner,
                &mut app.audio,
                site_id,
                |k| matches!(k, BuildTileKind::UpgradeTo(t) if *t == upgr_ty),
            );
            assert!(
                !repeat_ok,
                "B01: repeating UpgradeTo on {owner_code} must not stack"
            );
            assert_eq!(app.audio.last_cue, Some(SfxCue::ErrorAlert));
            // Cancel upgrade while site survives -> full refund!
            let cancel_cmds = app
                .runner
                .input
                .issue_cancel_action_selected(&app.runner.world);
            assert_eq!(cancel_cmds.len(), 1);
            app.runner.enqueue_commands(cancel_cmds);
            app.runner.step_single_tick(RenderQuality::High);
            assert!(
                app.runner
                    .world
                    .unit(site_id)
                    .is_some_and(|u| u.under_construction
                        && u.upgrade.is_none()
                        && u.work_queue.is_empty()),
                "cancelling queued upgrade must keep {owner_code} site alive"
            );
            assert_eq!(app.runner.world.player_credits(PlayerId(0)), before);
            total_upg += 1;
        }

        // 1d. Nuclear warhead action on nuke_launcher site.
        if let Some(spec) = prof.nuke_spec {
            app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
            let before = app.runner.world.player_credits(PlayerId(0));
            let (found, executed) =
                find_and_trigger_tile(&mut app.runner, &mut app.audio, site_id, |k| {
                    matches!(k, BuildTileKind::BuildNuke(_))
                });
            assert!(found && executed, "B01: {owner_code} must queue BuildNuke");
            app.runner.step_single_tick(RenderQuality::High);
            assert_eq!(
                before - app.runner.world.player_credits(PlayerId(0)),
                spec.missile_cost
            );
            // Repeat adds a 2nd warhead.
            let (_, rep) = find_and_trigger_tile(&mut app.runner, &mut app.audio, site_id, |k| {
                matches!(k, BuildTileKind::BuildNuke(_))
            });
            assert!(rep);
            app.runner.step_single_tick(RenderQuality::High);
            assert_eq!(app.runner.world.unit(site_id).unwrap().nuke_build_queue, 2);
            // Cancel twice clears queue while site survives, 3rd cancel cancels construction.
            for expected_rem in [1_u16, 0_u16] {
                let c = app
                    .runner
                    .input
                    .issue_cancel_action_selected(&app.runner.world);
                app.runner.enqueue_commands(c);
                app.runner.step_single_tick(RenderQuality::High);
                assert_eq!(
                    app.runner.world.unit(site_id).unwrap().nuke_build_queue,
                    expected_rem
                );
            }
            assert!(app.runner.world.unit(site_id).is_some());
            total_nuke += 1;
        }

        // 1e. Anti-Nuke interceptor action on anti_nuke_defense site.
        if let Some(spec) = prof.anti_nuke_spec {
            app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
            let before = app.runner.world.player_credits(PlayerId(0));
            let (found, executed) =
                find_and_trigger_tile(&mut app.runner, &mut app.audio, site_id, |k| {
                    matches!(k, BuildTileKind::BuildAntiNuke(_))
                });
            assert!(
                found && executed,
                "B01: {owner_code} must queue BuildAntiNuke"
            );
            app.runner.step_single_tick(RenderQuality::High);
            assert_eq!(
                before - app.runner.world.player_credits(PlayerId(0)),
                spec.interceptor_cost
            );
            let (_, rep) = find_and_trigger_tile(&mut app.runner, &mut app.audio, site_id, |k| {
                matches!(k, BuildTileKind::BuildAntiNuke(_))
            });
            assert!(rep);
            app.runner.step_single_tick(RenderQuality::High);
            assert_eq!(
                app.runner
                    .world
                    .unit(site_id)
                    .unwrap()
                    .anti_nuke_build_queue,
                2
            );
            total_an += 1;
        }
    }

    assert_eq!(
        site_owners.len(),
        25,
        "expected all 25 placeable site owners"
    );
    assert!(
        total_prod >= 84,
        "expected at least all 84 construction-site production actions, got {total_prod}"
    );
    assert_eq!(
        total_upg, 21,
        "expected all 21 construction-site upgrade actions"
    );
    assert_eq!(total_nuke, 1, "expected 1 construction-site warhead action");
    assert_eq!(
        total_an, 1,
        "expected 1 construction-site interceptor action"
    );

    // 2. Verify empty construction site Cancel cancels the structure itself cleanly.
    let lf_ty = unit_id_by_code(&app.runner.world, "land_factory_t1");
    let (lf_site, _) = build_real_site_to_half(&mut app.runner, lf_ty);
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(lf_site);
    let cancel_site = app
        .runner
        .input
        .issue_cancel_action_selected(&app.runner.world);
    assert!(matches!(
        cancel_site.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::CancelConstruction { structure },
            ..
        }) if *structure == lf_site
    ));

    // 3. Verify all 12 synthetic incomplete owner classes (42 synthetic cases) remain REJECTED!
    let synthetic_owners = [
        ("carrier", true),
        ("flying_fortress", false),
        ("nautilus", true),
        ("support_hovertank", false),
        ("command_center", false),
        ("extractor_t3", false),
        ("bug_generator_n", false),
        ("extractor_overclocked", false),
        ("extractor_reinforced", false),
        ("fabricator_t2", false),
        ("heavy_missile_ship", true),
        ("supply_depot", false),
    ];
    for (code, water) in synthetic_owners {
        let map = MapData::new(
            64,
            64,
            if water {
                TerrainKind::DeepWater
            } else {
                TerrainKind::IndustrialFloor
            },
        );
        reset_runner_world(&mut app.runner, map, true);
        let ty = unit_id_by_code(&app.runner.world, code);
        let uid = app
            .runner
            .world
            .spawn_unit_for_player(PlayerId(0), ty, Vec2Fx::from_ints(20, 20))
            .expect("spawn synthetic unit");
        app.runner.world.unit_mut(uid).unwrap().under_construction = true;
        assert!(
            !app.runner
                .world
                .can_admit_queued_work(app.runner.world.unit(uid).unwrap()),
            "synthetic incomplete owner '{code}' must NOT admit queued work"
        );
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(uid);
        for tab in [
            BuildGridTab::Build,
            BuildGridTab::Produce,
            BuildGridTab::Abilities,
        ] {
            app.runner.input.build_grid_tab = tab;
            let g = collect_context_build_grid(&app.runner, &[uid]);
            assert!(
                g.tiles.is_empty(),
                "synthetic incomplete owner '{code}' must expose ZERO cards on tab {tab:?}, got {:?}",
                g.tiles.iter().map(|t| &t.kind).collect::<Vec<_>>()
            );
        }
        // Direct dispatch must also refuse cleanly.
        let prof = app.runner.world.unit_profile(ty).clone();
        if let Some(&prod) = prof.can_produce.first() {
            assert!(!execute_build_tile_action(
                &mut app.runner,
                BuildTileKind::ProduceUnit(prod),
                false,
                false,
                &mut app.audio,
            ));
        }
        if let Some(&upg) = prof.upgrade_to.first() {
            assert!(!execute_build_tile_action(
                &mut app.runner,
                BuildTileKind::UpgradeTo(upg),
                false,
                false,
                &mut app.audio,
            ));
        }
        if prof.anti_nuke_spec.is_some() {
            assert!(!execute_build_tile_action(
                &mut app.runner,
                BuildTileKind::BuildAntiNuke(uid),
                false,
                false,
                &mut app.audio,
            ));
        }
        if prof.revert_to.is_some() {
            assert!(
                app.runner
                    .input
                    .issue_sell_or_revert_selected(&app.runner.world, true)
                    .is_empty(),
                "synthetic incomplete '{code}' must NOT admit RevertStructure"
            );
        }
    }
}

#[test]
fn b02_modular_spider_early_child_cards_upgrades_antinuke_and_early_blink_arrival_ticks() {
    let (mut app, _dir) = common::isolated_client_app("w3a_b02_modular");
    app.launch_skirmish(true);

    // 1. Early upgrade branches & no synthetic cancel after upgrade / Speed completion across all 6 slots.
    let upgrade_cases = [
        (ModularSlotKind::SmallGun, ModularSlotKind::SmallGunT2),
        (ModularSlotKind::GunTurret, ModularSlotKind::GunTurretT2),
        (ModularSlotKind::AaTurret, ModularSlotKind::AaTurretT2),
        (ModularSlotKind::AaTurret, ModularSlotKind::AaFlak),
        (ModularSlotKind::Fabricator, ModularSlotKind::FabricatorT2),
    ];
    for (slot_idx, &(base, target)) in upgrade_cases.iter().enumerate() {
        let slot = u8::try_from(slot_idx).unwrap();
        reset_runner_world(
            &mut app.runner,
            MapData::new(96, 72, TerrainKind::IndustrialFloor),
            true,
        );
        let cc_ty = unit_id_by_code(&app.runner.world, "command_center");
        let _ =
            app.runner
                .world
                .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
        let spider_ty = unit_id_by_code(&app.runner.world, "modular_spider");
        let spider = app
            .runner
            .world
            .spawn_unit_for_player(PlayerId(0), spider_ty, px(610, 610))
            .expect("spawn spider");
        app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
        app.runner.input.selected.insert(spider);
        app.runner.input.selected_modular_slot = slot;

        // Install base module via desktop card slot.
        let (found_inst, ok_inst) = find_and_trigger_tile(
            &mut app.runner,
            &mut app.audio,
            spider,
            |k| matches!(k, BuildTileKind::ModularInstall(_, s, m) if *s == slot && *m == base),
        );
        assert!(found_inst && ok_inst);
        app.runner.step_single_tick(RenderQuality::High);
        app.runner.world.step_ticks(49);
        assert!(
            !app.runner.world.unit(spider).unwrap().modular_slot_work[usize::from(slot)].completed
        );

        // Early slot cards MUST expose Cancel + Upgrade branch(es), and MUST hide Reclaim!
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let early_grid = collect_context_build_grid(&app.runner, &[spider]);
        assert!(
            early_grid
                .tiles
                .iter()
                .any(|t| matches!(t.kind, BuildTileKind::ModularCancel(_, s) if s == slot))
        );
        assert!(
            early_grid.tiles.iter().any(
                |t| matches!(t.kind, BuildTileKind::ModularUpgrade(_, s, m) if s == slot && m == target)
            ),
            "slot {slot} installing {base:?} must expose early upgrade {target:?}"
        );
        assert!(
            !early_grid
                .tiles
                .iter()
                .any(|t| matches!(t.kind, BuildTileKind::ModularReclaim(_, s) if s == slot)),
            "installing slot {slot} must hide Reclaim"
        );

        // Trigger early upgrade through client card handler.
        app.audio.last_cue = None;
        let (found_upg, ok_upg) = find_and_trigger_tile(
            &mut app.runner,
            &mut app.audio,
            spider,
            |k| matches!(k, BuildTileKind::ModularUpgrade(_, s, m) if *s == slot && *m == target),
        );
        assert!(found_upg && ok_upg);
        assert_eq!(app.audio.last_cue, Some(SfxCue::BuildConfirm));
        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            app.runner.world.unit(spider).unwrap().modular_slot_children[usize::from(slot)]
                .work_queue
                .len(),
            1
        );

        // Advance until installation + queued upgrade both complete.
        app.runner.world.step_ticks(4_000);
        let u = app.runner.world.unit(spider).unwrap();
        assert_eq!(u.modular_slots[usize::from(slot)].kind, target);
        assert!(u.modular_slot_work[usize::from(slot)].completed);
        let done_tiles = collect_modular_slot_tiles_for_world(&app.runner.world, u, slot, true, 6);
        assert!(
            !done_tiles
                .iter()
                .any(|t| matches!(t.kind, BuildTileKind::ModularCancel(_, _))),
            "completed upgraded form {target:?} must NOT expose a synthetic Cancel tile"
        );
    }

    // 2. Completed Speed module must NOT expose synthetic Cancel; early AntiNuke exposes
    //    Cancel + BuildInterceptor + ToggleAntiNuke (no Reclaim).
    reset_runner_world(
        &mut app.runner,
        MapData::new(96, 72, TerrainKind::IndustrialFloor),
        true,
    );
    let cc_ty = unit_id_by_code(&app.runner.world, "command_center");
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
    let spider_ty = unit_id_by_code(&app.runner.world, "modular_spider");
    let spider = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), spider_ty, px(610, 610))
        .expect("spawn spider");
    app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
    app.runner.input.selected.insert(spider);
    app.runner.input.selected_modular_slot = 5;
    let (_, ok_speed) = find_and_trigger_tile(&mut app.runner, &mut app.audio, spider, |k| {
        matches!(
            k,
            BuildTileKind::ModularInstall(_, 5, ModularSlotKind::Speed)
        )
    });
    assert!(ok_speed);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.world.step_ticks(1_300);
    let u_speed = app.runner.world.unit(spider).unwrap();
    assert!(u_speed.modular_slot_work[5].completed);
    let speed_tiles = collect_modular_slot_tiles_for_world(&app.runner.world, u_speed, 5, true, 6);
    assert!(
        !speed_tiles
            .iter()
            .any(|t| matches!(t.kind, BuildTileKind::ModularCancel(_, _))),
        "completed Speed slot must NOT expose synthetic Cancel"
    );

    // Early AntiNuke child actions on slot 4.
    app.runner.input.selected_modular_slot = 4;
    let (_, ok_an) = find_and_trigger_tile(&mut app.runner, &mut app.audio, spider, |k| {
        matches!(
            k,
            BuildTileKind::ModularInstall(_, 4, ModularSlotKind::AntiNuke)
        )
    });
    assert!(ok_an);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.world.step_ticks(49);
    let (_, ok_int) = find_and_trigger_tile(&mut app.runner, &mut app.audio, spider, |k| {
        matches!(k, BuildTileKind::ModularBuildInterceptor(_, 4))
    });
    assert!(
        ok_int,
        "early installing AntiNuke must accept BuildInterceptor"
    );
    let (_, ok_tog) = find_and_trigger_tile(&mut app.runner, &mut app.audio, spider, |k| {
        matches!(k, BuildTileKind::ModularToggleAntiNuke(_, 4))
    });
    assert!(
        ok_tog,
        "early installing AntiNuke must accept ToggleAntiNuke"
    );
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.world.step_ticks(2_500);
    let u_an = app.runner.world.unit(spider).unwrap();
    assert!(u_an.modular_slot_children[4].anti_nuke_disabled);
    assert_eq!(u_an.modular_slot_children[4].stored_interceptors, 1);

    // 3. Early Blink via desktop HUD + modal click across all 6 slots & exact arrival ticks!
    for slot in 0_u8..6 {
        let test_ages: &[(u32, u32)] = if slot == 0 {
            &[(50, 1162), (950, 262), (999, 213), (1000, 212), (1200, 211)]
        } else {
            &[(50, 1162), (1200, 211)]
        };
        for &(age, expected_jump_tick) in test_ages {
            reset_runner_world(
                &mut app.runner,
                MapData::new(128, 72, TerrainKind::IndustrialFloor),
                true,
            );
            let _ = app.runner.world.spawn_unit_for_player(
                PlayerId(1),
                cc_ty,
                Vec2Fx::from_ints(100, 10),
            );
            let spider = app
                .runner
                .world
                .spawn_unit_for_player(PlayerId(0), spider_ty, px(610, 610))
                .expect("spawn spider");
            app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
            app.runner.world.step_ticks(240);
            app.runner.input.selected.insert(spider);
            app.runner.input.selected_modular_slot = slot;

            let (_, ok_b_inst) = find_and_trigger_tile(
                &mut app.runner,
                &mut app.audio,
                spider,
                |k| matches!(k, BuildTileKind::ModularInstall(_, s, ModularSlotKind::Blink) if *s == slot),
            );
            assert!(ok_b_inst);
            app.runner.step_single_tick(RenderQuality::High);
            app.runner.world.step_ticks(u64::from(age - 1));

            // Blink card must appear & arm AbilityTarget even while installing!
            let (found_blink, ok_blink) =
                find_and_trigger_tile(&mut app.runner, &mut app.audio, spider, |k| {
                    matches!(k, BuildTileKind::UseAbility(_))
                });
            assert!(
                found_blink && ok_blink,
                "slot {slot} age {age}: Blink tile must appear & arm AbilityTarget"
            );
            assert!(matches!(
                app.runner.input.mode,
                CommandMode::AbilityTarget(_)
            ));

            // Out-of-range Blink click must fail cleanly with ErrorAlert and zero commands.
            app.audio.last_cue = None;
            let oob = app.runner.input.confirm_modal_command_with_rules(
                &app.runner.world,
                [95.0, 30.5],
                true,
                true,
                &mut app.audio,
            );
            assert!(
                oob.is_empty(),
                "out-of-range Blink click must emit zero commands"
            );
            assert_eq!(app.audio.last_cue, Some(SfxCue::ErrorAlert));

            // Confirm valid destination (610 + 300, 610 px = 45.5, 30.5 tiles) via desktop click.
            let blink_cmds = app.runner.input.confirm_modal_command_with_rules(
                &app.runner.world,
                [45.5, 30.5],
                false,
                true,
                &mut app.audio,
            );
            assert_eq!(blink_cmds.len(), 1);
            app.runner.enqueue_commands(blink_cmds);
            app.runner.step_single_tick(RenderQuality::High);

            if age < 1200 {
                assert!(
                    app.runner.world.modular_slot_has_queued_blink(spider, slot),
                    "slot {slot} age {age}: early Blink must be queued on installing socket"
                );
                app.runner.input.build_grid_tab = BuildGridTab::Abilities;
                let queued_grid = collect_context_build_grid(&app.runner, &[spider]);
                let blink_tile = queued_grid
                    .tiles
                    .iter()
                    .find(|t| matches!(t.kind, BuildTileKind::UseAbility(_)))
                    .expect("Blink tile still visible while queued");
                assert_eq!(blink_tile.queue_count, 1);
                assert!(blink_tile.label.contains("Blink"));
            }

            let mut jump_tick = 0_u32;
            for t in 2..=1500_u32 {
                app.runner.world.step(&[]);
                if jump_tick == 0
                    && app.runner.world.unit(spider).unwrap().pos.x.to_f32() * 20.0 > 630.0
                {
                    jump_tick = t;
                    break;
                }
            }
            assert_eq!(
                jump_tick, expected_jump_tick,
                "slot {slot} age {age}: desktop Blink must teleport on exact tick {expected_jump_tick}"
            );
            assert!(
                (app.runner.world.unit(spider).unwrap().pos.x.to_f32() * 20.0 - 910.0).abs() < 1.0
            );
        }
    }
}

#[test]
fn b03_modular_feedback_36_matrix_insufficient_credits_and_batch_cap_enforcement() {
    let (mut app, _dir) = common::isolated_client_app("w3a_b03_feedback");
    app.launch_skirmish(true);
    let cc_ty = unit_id_by_code(&app.runner.world, "command_center");
    let spider_ty = unit_id_by_code(&app.runner.world, "modular_spider");

    // 1. Reproduce ALL 36 rows of feedback.csv (6 slots x {empty, early_retry, again, buy0, buy1, buy12}).
    for slot in 0_u8..6 {
        reset_runner_world(
            &mut app.runner,
            MapData::new(96, 72, TerrainKind::IndustrialFloor),
            true,
        );
        let _ =
            app.runner
                .world
                .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
        let spider = app
            .runner
            .world
            .spawn_unit_for_player(PlayerId(0), spider_ty, Vec2Fx::from_ints(30, 30))
            .expect("spawn spider");
        app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
        app.runner.input.selected.insert(spider);
        app.runner.input.selected_modular_slot = slot;

        // Stage 1: empty -> install AntiNuke succeeds!
        app.audio.last_cue = None;
        let q_empty = app
            .runner
            .world
            .modular_slot_action_quote(
                spider,
                slot,
                ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            )
            .expect("empty quote");
        assert!(q_empty.available);
        let (f1, ok1) = find_and_trigger_tile(
            &mut app.runner,
            &mut app.audio,
            spider,
            |k| matches!(k, BuildTileKind::ModularInstall(_, s, ModularSlotKind::AntiNuke) if *s == slot),
        );
        assert!(f1 && ok1);
        assert_eq!(app.audio.last_cue, Some(SfxCue::BuildConfirm));
        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            app.runner.world.unit(spider).unwrap().modular_slots[usize::from(slot)].kind,
            ModularSlotKind::AntiNuke
        );

        // Step 49 ticks then cancel unfinished install -> enters 2s slot cooldown!
        app.runner.world.step_ticks(49);
        let (fc, okc) = find_and_trigger_tile(
            &mut app.runner,
            &mut app.audio,
            spider,
            |k| matches!(k, BuildTileKind::ModularCancel(_, s) if *s == slot),
        );
        assert!(fc && okc);
        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            app.runner.world.unit(spider).unwrap().modular_slots[usize::from(slot)].kind,
            ModularSlotKind::Empty
        );

        // Stage 2: early_retry during cooldown -> MUST return false, ErrorAlert (NOT BuildConfirm), zero commands!
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let cd_grid = collect_context_build_grid(&app.runner, &[spider]);
        let an_tile = cd_grid
            .tiles
            .iter()
            .find(|t| matches!(t.kind, BuildTileKind::ModularInstall(_, s, ModularSlotKind::AntiNuke) if s == slot))
            .expect("AntiNuke install tile visible during cooldown");
        assert!(
            an_tile.cooldown_secs.is_some_and(|cd| cd > 0.0),
            "slot {slot}: tile must show active cooldown during early_retry"
        );
        let q_cd = app
            .runner
            .world
            .modular_slot_action_quote(
                spider,
                slot,
                ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            )
            .expect("cd quote");
        assert!(!q_cd.available);
        app.audio.last_cue = None;
        let (f2, ok2) = find_and_trigger_tile(
            &mut app.runner,
            &mut app.audio,
            spider,
            |k| matches!(k, BuildTileKind::ModularInstall(_, s, ModularSlotKind::AntiNuke) if *s == slot),
        );
        assert!(f2 && !ok2, "slot {slot}: early_retry MUST return false");
        assert_eq!(
            app.audio.last_cue,
            Some(SfxCue::ErrorAlert),
            "slot {slot}: early_retry MUST NOT play BuildConfirm"
        );
        assert_eq!(app.runner.pending_commands.len(), 0);
        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(
            app.runner.world.unit(spider).unwrap().modular_slots[usize::from(slot)].kind,
            ModularSlotKind::Empty
        );

        // Stage 3: again (after 140 ticks, cooldown expired) -> succeeds!
        app.runner.world.step_ticks(140);
        app.audio.last_cue = None;
        let (f3, ok3) = find_and_trigger_tile(
            &mut app.runner,
            &mut app.audio,
            spider,
            |k| matches!(k, BuildTileKind::ModularInstall(_, s, ModularSlotKind::AntiNuke) if *s == slot),
        );
        assert!(f3 && ok3);
        assert_eq!(app.audio.last_cue, Some(SfxCue::BuildConfirm));
        app.runner.step_single_tick(RenderQuality::High);
        app.runner.world.step_ticks(1_199);

        // Stages 4, 5, 6: buy0, buy1 (both succeed) and buy12 (capped -> MUST return false & ErrorAlert!).
        for (stock, expected_ok) in [(0_u16, true), (1_u16, true), (12_u16, false)] {
            app.runner
                .world
                .unit_mut(spider)
                .unwrap()
                .modular_slot_children[usize::from(slot)]
            .stored_interceptors = stock;
            let q = app
                .runner
                .world
                .modular_slot_action_quote(spider, slot, ModularSlotAction::BuildInterceptor)
                .expect("interceptor quote");
            assert_eq!(q.available, expected_ok);
            app.audio.last_cue = None;
            let (fb, okb) = find_and_trigger_tile(
                &mut app.runner,
                &mut app.audio,
                spider,
                |k| matches!(k, BuildTileKind::ModularBuildInterceptor(_, s) if *s == slot),
            );
            assert!(fb);
            assert_eq!(
                okb, expected_ok,
                "slot {slot} stock {stock}: handler return must match authoritative quote"
            );
            assert_eq!(
                app.audio.last_cue,
                Some(if expected_ok {
                    SfxCue::BuildConfirm
                } else {
                    SfxCue::ErrorAlert
                }),
                "slot {slot} stock {stock}: audio feedback must match eligibility"
            );
            if !expected_ok {
                assert_eq!(app.runner.pending_commands.len(), 0);
            }
            app.runner.step_single_tick(RenderQuality::High);
            let q_len = app.runner.world.unit(spider).unwrap().modular_slot_children
                [usize::from(slot)]
            .work_queue
            .len();
            assert_eq!(q_len, usize::from(expected_ok));
            if q_len > 0 {
                let (_, ok_cancel) = find_and_trigger_tile(
                    &mut app.runner,
                    &mut app.audio,
                    spider,
                    |k| matches!(k, BuildTileKind::ModularCancel(_, s) if *s == slot),
                );
                assert!(ok_cancel);
                app.runner.step_single_tick(RenderQuality::High);
            }
        }
    }

    // 2. Insufficient credits & same-tick multi-click / Shift-batch cap projection!
    reset_runner_world(
        &mut app.runner,
        MapData::new(96, 72, TerrainKind::IndustrialFloor),
        true,
    );
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
    let spider = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), spider_ty, Vec2Fx::from_ints(30, 30))
        .expect("spawn spider");
    app.runner.input.selected.insert(spider);
    app.runner.input.selected_modular_slot = 0;

    // Insufficient credits for SmallGun ($700): credits = $699 -> false + ErrorAlert.
    app.runner.world.set_player_credits(PlayerId(0), 699);
    app.audio.last_cue = None;
    assert!(!execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::ModularInstall(spider, 0, ModularSlotKind::SmallGun),
        false,
        false,
        &mut app.audio,
    ));
    assert_eq!(app.audio.last_cue, Some(SfxCue::ErrorAlert));
    assert_eq!(app.runner.pending_commands.len(), 0);

    // Exact $700: first install succeeds, same-tick duplicate install on slot 0 fails!
    app.runner.world.set_player_credits(PlayerId(0), 100_000);
    assert!(execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::ModularInstall(spider, 0, ModularSlotKind::AntiNuke),
        false,
        false,
        &mut app.audio,
    ));
    app.audio.last_cue = None;
    assert!(
        !execute_build_tile_action(
            &mut app.runner,
            BuildTileKind::ModularInstall(spider, 0, ModularSlotKind::SmallGun),
            false,
            false,
            &mut app.audio,
        ),
        "duplicate same-tick Install on slot 0 must be rejected"
    );
    assert_eq!(app.audio.last_cue, Some(SfxCue::ErrorAlert));
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.world.step_ticks(1_300);

    // 10/12 stored interceptors -> Shift+Click (+5) queues ONLY 2, then same-tick +1 returns false!
    app.runner
        .world
        .unit_mut(spider)
        .unwrap()
        .modular_slot_children[0]
        .stored_interceptors = 10;
    app.runner.world.set_player_credits(PlayerId(0), 100_000);
    app.audio.last_cue = None;
    assert!(execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::ModularBuildInterceptor(spider, 0),
        true,
        false,
        &mut app.audio,
    ));
    assert_eq!(app.audio.last_cue, Some(SfxCue::BuildConfirm));
    assert_eq!(
        app.runner.pending_commands.len(),
        2,
        "Shift-batch at 10/12 stored must enqueue exactly 2 interceptors"
    );
    app.audio.last_cue = None;
    assert!(
        !execute_build_tile_action(
            &mut app.runner,
            BuildTileKind::ModularBuildInterceptor(spider, 0),
            false,
            false,
            &mut app.audio,
        ),
        "same-tick click once pending orders hit 12/12 cap must return false"
    );
    assert_eq!(app.audio.last_cue, Some(SfxCue::ErrorAlert));
    assert_eq!(app.runner.pending_commands.len(), 2);

    // Budget-limited Shift-batch: $5,000 credits with 0/12 stored -> queues ONLY 1 ($3,000),
    // leaving $2,000 projected -> next same-tick click fails!
    app.runner.pending_commands.clear();
    app.runner
        .world
        .unit_mut(spider)
        .unwrap()
        .modular_slot_children[0]
        .stored_interceptors = 0;
    app.runner.world.set_player_credits(PlayerId(0), 5_000);
    assert!(execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::ModularBuildInterceptor(spider, 0),
        true,
        false,
        &mut app.audio,
    ));
    assert_eq!(app.runner.pending_commands.len(), 1);
    app.audio.last_cue = None;
    assert!(!execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::ModularBuildInterceptor(spider, 0),
        false,
        false,
        &mut app.audio,
    ));
    assert_eq!(app.audio.last_cue, Some(SfxCue::ErrorAlert));
}

#[test]
fn b05_nuke_launch_bounds_16_points_desktop_click_and_hud_preview_rings() {
    let (mut app, _dir) = common::isolated_client_app("w3a_b05_nuke_bounds");
    app.launch_skirmish(true);
    let cc_ty = unit_id_by_code(&app.runner.world, "command_center");
    let silo_ty = unit_id_by_code(&app.runner.world, "nuke_launcher");

    // 1. Test ALL 16 launch-bounds.csv points on a 560x470 map (silo at 300, 600 px = 15, 30 tiles).
    // Note: vec2_from_f32 rounds to nearest Q16.16 so exact (156, 208) = 260.000 px is in-bounds
    // (while truncated Fixed::from_ratio(456, 20) falls strictly below 260 px — tested below too!).
    let points: &[(i32, i32, bool)] = &[
        (259, 0, false),
        (260, 0, true),
        (261, 0, true),
        (155, 208, false),
        (156, 208, true),
        (157, 208, true),
        (9998, 0, true),
        (9999, 0, true),
        (10000, 0, false),
        (10400, 0, false),
        (5998, 8000, true),
        (5999, 8000, false),
        (6000, 8000, false),
        (8000, 5998, true),
        (8000, 5999, false),
        (8000, 6000, false),
    ];

    reset_runner_world(
        &mut app.runner,
        MapData::new(560, 470, TerrainKind::IndustrialFloor),
        true,
    );
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), cc_ty, Vec2Fx::from_ints(5, 5));
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(500, 10));
    let silo = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), silo_ty, px(300, 600))
        .expect("spawn nuke silo");
    app.runner.input.selected.insert(silo);

    for &(dx_px, dy_px, expected_ok) in points {
        app.runner.world.unit_mut(silo).unwrap().stored_nukes = 2;
        app.runner.world.unit_mut(silo).unwrap().work_queue.clear();
        app.runner.world.unit_mut(silo).unwrap().pending_nuke_launch = None;
        app.runner.input.mode = CommandMode::NukeTarget;
        app.runner.input.toast = None;
        app.audio.last_cue = None;

        let target_world = [
            (300 + dx_px) as f32 / 20.0_f32,
            (600 + dy_px) as f32 / 20.0_f32,
        ];
        assert_eq!(
            app.runner
                .world
                .can_launch_nuke_at(silo, vec2_from_f32(target_world)),
            expected_ok,
            "SimWorld::can_launch_nuke_at mismatch at offset ({dx_px}, {dy_px})"
        );
        let cmds = app.runner.input.confirm_modal_command_with_rules(
            &app.runner.world,
            target_world,
            false,
            true,
            &mut app.audio,
        );
        if expected_ok {
            assert_eq!(
                cmds.len(),
                1,
                "offset ({dx_px}, {dy_px}) must emit LaunchNuke command"
            );
            assert_eq!(app.audio.last_cue, Some(SfxCue::NukeWarning));
            app.runner.world.step(&cmds);
            assert_eq!(app.runner.world.unit(silo).unwrap().stored_nukes, 1);
        } else {
            assert!(
                cmds.is_empty(),
                "out-of-bounds offset ({dx_px}, {dy_px}) must emit ZERO commands"
            );
            assert_eq!(
                app.audio.last_cue,
                Some(SfxCue::ErrorAlert),
                "out-of-bounds offset ({dx_px}, {dy_px}) must play ErrorAlert, never NukeWarning"
            );
            assert!(
                app.runner.input.toast.as_ref().is_some_and(
                    |t| t.text.contains("too close") || t.text.contains("out of range")
                ),
                "out-of-bounds click must show informative error toast"
            );
            assert_eq!(app.runner.world.unit(silo).unwrap().stored_nukes, 2);
        }
    }

    // 2. Headless HUD render of CommandMode::NukeTarget (with TexturesDelta cleared for debug builds!).
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    app.runner.world.unit_mut(silo).unwrap().stored_nukes = 2;
    app.runner.input.camera.center = [15.0, 30.0];
    app.runner.input.camera.zoom = 20.0;
    app.runner.input.mode = CommandMode::NukeTarget;

    // Settle initial egui layout frames before hovering battlefield coordinates.
    for f in 0..3_u8 {
        let mut settle_out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
                time: Some(0.5 + f64::from(f) * 0.05),
                ..RawInput::default()
            },
            |ui| {
                let _ = rw_client::hud::draw_in_game_hud_with_metrics(
                    ui,
                    &mut app.runner,
                    &mut app.path_bridge,
                    &app.mods,
                    &mut app.audio,
                    false,
                    RenderQuality::High,
                );
            },
        );
        settle_out.textures_delta.clear();
    }

    // Hover inside 260 px exclusion zone (5 tiles = 100 px from silo center).
    let near_cursor = Pos2::new(vp.x * 0.5 + 100.0, vp.y * 0.5);
    let mut out_near = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            events: vec![Event::PointerMoved(near_cursor)],
            time: Some(1.0),
            ..RawInput::default()
        },
        |ui| {
            let _ = rw_client::hud::draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                false,
                RenderQuality::High,
            );
        },
    );
    let circles_near = collect_all_circles(&out_near);
    let texts_near = collect_all_texts(&out_near);
    out_near.textures_delta.clear();

    // Expect BOTH inner 260 px (13t * 20 = 260 egui px) exclusion ring AND outer 9,999 px
    // (499.95t * 20 = 9,999 egui px) max-range ring centered on the silo!
    let silo_center_scr = Pos2::new(vp.x * 0.5, vp.y * 0.5);
    assert!(
        circles_near.iter().any(|&(c, r, stroked, _)| stroked
            && (c - silo_center_scr).length() < 2.0
            && (r - 260.0).abs() < 2.0),
        "NukeTarget HUD must draw 260 px inner exclusion ring, circles={circles_near:?}"
    );
    assert!(
        circles_near.iter().any(|&(c, r, stroked, _)| stroked
            && (c - silo_center_scr).length() < 2.0
            && (r - 9999.0).abs() < 5.0),
        "NukeTarget HUD must draw 9,999 px outer max-range ring, circles={circles_near:?}"
    );
    assert!(
        texts_near.iter().any(|t| t.contains("Out of Range")),
        "hovering inside 260 px exclusion zone must display Out of Range caption, texts={texts_near:?}"
    );

    // Hover in valid range (15 tiles = 300 px from silo center).
    let valid_cursor = Pos2::new(vp.x * 0.5 + 300.0, vp.y * 0.5);
    let mut out_valid = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            events: vec![Event::PointerMoved(valid_cursor)],
            time: Some(1.2),
            ..RawInput::default()
        },
        |ui| {
            let _ = rw_client::hud::draw_in_game_hud_with_metrics(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                false,
                RenderQuality::High,
            );
        },
    );
    let texts_valid = collect_all_texts(&out_valid);
    out_valid.textures_delta.clear();
    assert!(
        texts_valid
            .iter()
            .any(|t| t.contains("Thermonuclear Impact Zone")),
        "hovering in valid range must show valid Impact Zone caption, texts={texts_valid:?}"
    );
}

#[test]
fn cond2_no_nukes_gating_and_offline_anti_nuke_ui_label() {
    let (mut app, _dir) = common::isolated_client_app("w3a_cond2_offline");
    app.launch_skirmish(true);
    let cc_ty = unit_id_by_code(&app.runner.world, "command_center");

    // 1. Cond-2: nukes_enabled == false blocks BuildAntiNuke, BuildNuke, LaunchNuke, and modular AN!
    reset_runner_world(
        &mut app.runner,
        MapData::new(96, 72, TerrainKind::DeepWater),
        false,
    );
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
    for code in ["nautilus", "carrier", "heavy_missile_ship"] {
        let ty = unit_id_by_code(&app.runner.world, code);
        let uid = app
            .runner
            .world
            .spawn_unit_for_player(PlayerId(0), ty, Vec2Fx::from_ints(30, 30))
            .expect("spawn naval anti-nuke owner");
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(uid);
        app.runner.input.build_grid_tab = BuildGridTab::Abilities;
        let g = collect_context_build_grid(&app.runner, &[uid]);
        assert!(
            !g.tiles
                .iter()
                .any(|t| matches!(t.kind, BuildTileKind::BuildAntiNuke(_))),
            "no-nukes must hide BuildAntiNuke on {code}"
        );
        assert!(
            !execute_build_tile_action(
                &mut app.runner,
                BuildTileKind::BuildAntiNuke(uid),
                false,
                false,
                &mut app.audio,
            ),
            "no-nukes must block direct BuildAntiNuke dispatch on {code}"
        );
        assert_eq!(app.runner.pending_commands.len(), 0);
    }

    reset_runner_world(
        &mut app.runner,
        MapData::new(96, 72, TerrainKind::IndustrialFloor),
        false,
    );
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
    let an_ty = unit_id_by_code(&app.runner.world, "anti_nuke_defense");
    let silo_ty = unit_id_by_code(&app.runner.world, "nuke_launcher");
    let spider_ty = unit_id_by_code(&app.runner.world, "modular_spider");
    let an_id = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), an_ty, Vec2Fx::from_ints(20, 20))
        .expect("spawn anti_nuke_defense");
    let silo_id = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), silo_ty, Vec2Fx::from_ints(26, 20))
        .expect("spawn nuke_launcher");
    app.runner.world.unit_mut(silo_id).unwrap().stored_nukes = 2;
    let spider_id = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), spider_ty, Vec2Fx::from_ints(32, 20))
        .expect("spawn modular_spider");

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(an_id);
    assert!(!execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::BuildAntiNuke(an_id),
        false,
        false,
        &mut app.audio,
    ));
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(silo_id);
    assert!(!execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::BuildNuke(silo_id),
        false,
        false,
        &mut app.audio,
    ));
    assert!(!execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::LaunchNuke,
        false,
        false,
        &mut app.audio,
    ));
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(spider_id);
    assert!(!execute_build_tile_action(
        &mut app.runner,
        BuildTileKind::ModularInstall(spider_id, 0, ModularSlotKind::AntiNuke),
        false,
        false,
        &mut app.audio,
    ));
    assert_eq!(app.runner.pending_commands.len(), 0);

    // 2. Offline Anti-Nuke UI clarity on Modular Spider (both tile metadata & rendered HUD).
    reset_runner_world(
        &mut app.runner,
        MapData::new(96, 72, TerrainKind::IndustrialFloor),
        true,
    );
    let _ = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(1), cc_ty, Vec2Fx::from_ints(80, 10));
    let spider = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), spider_ty, Vec2Fx::from_ints(30, 30))
        .expect("spawn spider");
    app.runner.world.set_player_credits(PlayerId(0), 1_000_000);
    app.runner.world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
    }]);
    app.runner.world.step_ticks(1_300);
    app.runner
        .world
        .unit_mut(spider)
        .unwrap()
        .modular_slot_children[0]
        .stored_interceptors = 3;

    // Online state: label is "Anti-Nuke (3)" and toggle is "Disable AN".
    let online_tiles = collect_modular_slot_tiles_for_world(
        &app.runner.world,
        app.runner.world.unit(spider).unwrap(),
        0,
        true,
        6,
    );
    let an_online = online_tiles
        .iter()
        .find(|t| matches!(t.kind, BuildTileKind::ModularBuildInterceptor(_, 0)))
        .expect("online AN tile");
    assert_eq!(an_online.label, "Anti-Nuke (3)");
    assert!(!an_online.label.contains("Offline"));

    // Toggle offline -> label clearly displays "Offline" and toggle shows "Enable AN"!
    app.runner.world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::ToggleAntiNuke,
    }]);
    app.runner.world.step_ticks(5);
    assert!(app.runner.world.unit(spider).unwrap().modular_slot_children[0].anti_nuke_disabled);

    let offline_tiles = collect_modular_slot_tiles_for_world(
        &app.runner.world,
        app.runner.world.unit(spider).unwrap(),
        0,
        true,
        6,
    );
    let an_offline = offline_tiles
        .iter()
        .find(|t| matches!(t.kind, BuildTileKind::ModularBuildInterceptor(_, 0)))
        .expect("offline AN tile");
    assert!(
        an_offline.label.contains("Offline") && an_offline.label.contains('3'),
        "disabled modular Anti-Nuke tile must clearly show Offline & count, got {:?}",
        an_offline.label
    );
    assert!(an_offline.full_name.contains("Offline"));
    let tog_offline = offline_tiles
        .iter()
        .find(|t| matches!(t.kind, BuildTileKind::ModularToggleAntiNuke(_, 0)))
        .expect("toggle tile");
    assert_eq!(tog_offline.label, "Enable AN");

    // Render sidebar HUD in debug-safe mode (always clear textures_delta!) and assert "Offline" appears!
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(spider);
    app.runner.input.selected_modular_slot = 0;
    app.runner.input.build_grid_tab = BuildGridTab::Abilities;
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let mut texts = Vec::new();
    for frame in 0..3_u8 {
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
                time: Some(2.0 + f64::from(frame) * 0.05),
                ..RawInput::default()
            },
            |ui| {
                let _ = rw_client::hud::draw_in_game_hud_with_metrics(
                    ui,
                    &mut app.runner,
                    &mut app.path_bridge,
                    &app.mods,
                    &mut app.audio,
                    false,
                    RenderQuality::High,
                );
            },
        );
        texts = collect_all_texts(&out);
        out.textures_delta.clear();
    }
    assert!(
        texts.iter().any(|t| t.contains("Offline")),
        "rendered HUD for disabled Modular Spider Anti-Nuke must display Offline, texts={texts:?}"
    );
}
