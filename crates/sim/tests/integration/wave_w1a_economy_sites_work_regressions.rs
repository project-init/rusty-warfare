//! Comprehensive Wave W1A regression tests for economy, construction-site queues,
//! binary32 construction progress, Nautilus dry-land stowage, Carrier/Robot Crab warmup
//! and tool slew, Carrier live-unit reclaim, typed Extractor revert cancel, and Supply
//! Depot reclaim price basis.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::SimCommand;
use rw_sim::map::MapData;
use rw_sim::work::BuildAction;
use rw_sim::world::SimWorld;
use rw_types::{
    AngleFx, BakedRegistry, CancelWorkTarget, Fixed, FogMode, MatchConfig, MoveDomain, OrderId,
    PlayerCommand, PlayerId, RoutePolicy, TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

const TEAM0: TeamId = TeamId(0);
const TEAM1: TeamId = TeamId(1);
const P0: PlayerId = PlayerId(0);

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let mods_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let pack = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load core mod pack");
        Arc::new(pack.registry)
    }))
}

fn uid(reg: &BakedRegistry, slug: &str) -> UnitTypeId {
    reg.units
        .iter()
        .find(|u| u.code_name == slug || u.code_name.ends_with(&format!(":{slug}")))
        .unwrap_or_else(|| panic!("missing core unit '{slug}'"))
        .id
}

fn slug_of(reg: &BakedRegistry, id: UnitTypeId) -> &str {
    let raw = &reg.unit(id).expect("valid unit type").code_name;
    raw.strip_prefix("core:").unwrap_or(raw)
}

fn base_config(seed: u64, sandbox: bool) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, "w1a_regression");
    cfg.starting_credits = 500_000;
    cfg.nukes_enabled = true;
    cfg.set_fog_mode(FogMode::None);
    if sandbox {
        cfg.game_mode = String::from("sandbox");
    }
    cfg
}

fn make_mixed_map() -> MapData {
    // Left half (x < 24): water; right half (x >= 24): flat land; resource node at (34, 24).
    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48_i32 {
        for x in 0..24_i32 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    map.set_tile(TilePos::new(34, 24), TerrainKind::ResourceNode);
    map
}

fn pcmd(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: P0,
        command,
    }
}

fn add_f32_n(step: f32, n: u32) -> u32 {
    let mut acc = 0.0_f32;
    for _ in 0..n {
        acc += step;
    }
    acc.to_bits()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SiteAction {
    Produce(UnitTypeId),
    Upgrade(UnitTypeId),
    Revert,
    BuildNuke,
    BuildAntiNuke,
}

impl SiteAction {
    fn price(self, world: &SimWorld, reg: &BakedRegistry, owner_type: UnitTypeId) -> i32 {
        match self {
            Self::Produce(t) | Self::Upgrade(t) => reg.unit(t).unwrap().cost_credits,
            Self::Revert => 0,
            Self::BuildNuke => {
                world
                    .unit_profile(owner_type)
                    .nuke_spec
                    .unwrap()
                    .missile_cost
            }
            Self::BuildAntiNuke => {
                world
                    .unit_profile(owner_type)
                    .anti_nuke_spec
                    .unwrap()
                    .interceptor_cost
            }
        }
    }

    fn queue_command(self, site: UnitId) -> SimCommand {
        match self {
            Self::Produce(unit_type) => pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type,
                count: 1,
            }),
            Self::Upgrade(target_type) => pcmd(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type,
            }),
            Self::Revert => pcmd(PlayerCommand::RevertStructure { structure: site }),
            Self::BuildNuke => pcmd(PlayerCommand::QueueNukeMissile {
                silo: site,
                count: 1,
            }),
            Self::BuildAntiNuke => pcmd(PlayerCommand::QueueAntiNuke {
                launcher: site,
                count: 1,
            }),
        }
    }

    fn cancel_command(self, site: UnitId) -> SimCommand {
        let action = match self {
            Self::Produce(t) => CancelWorkTarget::ProduceUnit(t),
            Self::Upgrade(t) => CancelWorkTarget::Upgrade(t),
            Self::Revert => CancelWorkTarget::Revert,
            Self::BuildNuke => CancelWorkTarget::BuildNuke,
            Self::BuildAntiNuke => CancelWorkTarget::BuildAntiNuke,
        };
        pcmd(PlayerCommand::CancelWorkAction {
            factory: site,
            action,
        })
    }

    fn is_upgrade(self) -> bool {
        matches!(self, Self::Upgrade(_) | Self::Revert)
    }
}

fn collect_site_actions(
    world: &SimWorld,
    reg: &BakedRegistry,
    owner_type: UnitTypeId,
) -> Vec<SiteAction> {
    let profile = world.unit_profile(owner_type);
    let mut actions = Vec::new();
    for &upg in &profile.upgrade_to {
        actions.push(SiteAction::Upgrade(upg));
    }
    if profile.revert_to.is_some() {
        actions.push(SiteAction::Revert);
    }
    for &prod in &profile.can_produce {
        let pp = world.unit_profile(prod);
        if !pp.is_structure
            && (!pp.sandbox_only || world.is_sandbox())
            && (!pp.starter_unit_only || world.can_produce_starter_units())
        {
            actions.push(SiteAction::Produce(prod));
        }
    }
    if profile.nuke_spec.is_some() {
        actions.push(SiteAction::BuildNuke);
    }
    if profile.anti_nuke_spec.is_some() {
        actions.push(SiteAction::BuildAntiNuke);
    }
    let _ = reg;
    actions
}

/// Helper: place a real construction site using an eligible worker and advance it until its
/// fractional completion reaches at least `target_frac` (keeping it `under_construction`).
fn place_site_and_advance_to(
    world: &mut SimWorld,
    reg: &BakedRegistry,
    worker_type: UnitTypeId,
    site_type: UnitTypeId,
    target_frac: f32,
) -> (UnitId, Option<UnitId>) {
    let profile = world.unit_profile(site_type).clone();
    let proto = reg.unit(site_type).unwrap();
    let tile = if profile.requires_resource_node {
        TilePos::new(34, 24)
    } else if proto.move_domain == MoveDomain::Naval {
        TilePos::new(12, 24)
    } else {
        TilePos::new(32, 32)
    };
    let center = world.structure_position(site_type, tile);
    let worker_range = world.unit_profile(worker_type).build_range;
    let offset_x = if worker_range < Fixed::from_int(2) {
        Fixed::from_ratio(1, 2)
    } else {
        Fixed::from_int(2)
    };
    let worker_pos = center - Vec2Fx::new(offset_x, Fixed::ZERO);
    let worker_id = world.spawn_unit(TEAM0, worker_type, worker_pos).unwrap();
    let mut ev = world.step(&[pcmd(PlayerCommand::BuildStructure {
        builders: vec![worker_id],
        structure_type: site_type,
        tile,
        queued: false,
    })]);
    let mut site_id = ev
        .spawned
        .iter()
        .find(|s| s.unit_type == site_type && s.under_construction)
        .map(|s| s.unit);
    for _ in 0..120 {
        if site_id.is_some() {
            break;
        }
        ev = world.step(&[]);
        site_id = ev
            .spawned
            .iter()
            .find(|s| s.unit_type == site_type && s.under_construction)
            .map(|s| s.unit);
    }
    let site_id = site_id.unwrap_or_else(|| {
        panic!(
            "worker '{}' failed to place construction site '{}'",
            slug_of(reg, worker_type),
            slug_of(reg, site_type)
        )
    });
    let live_worker = world.unit(worker_id).map(|_| worker_id);
    for _ in 0..8_000 {
        let u = world.unit(site_id).expect("site alive");
        assert!(u.under_construction, "site completed before target_frac");
        let frac = f32::from_bits(u.build_progress_bits);
        if frac >= target_frac {
            return (site_id, live_worker);
        }
        world.step_tick();
    }
    panic!(
        "site '{}' never reached {target_frac}",
        slug_of(reg, site_type)
    );
}

fn find_worker_for_site(
    world: &SimWorld,
    reg: &BakedRegistry,
    site_type: UnitTypeId,
) -> UnitTypeId {
    // Prefer standard builders matching stock worker order.
    for preferred in [
        "builder",
        "combat_engineer",
        "bug_fly",
        "experimental_spider",
        "support_hovertank",
        "builder_ship",
        "mech_engineer",
    ] {
        let wid = uid(reg, preferred);
        let wp = world.unit_profile(wid);
        if !wp.is_structure
            && wp.build_power > 0
            && wp.can_build_structures
            && wp.can_build.contains(&site_type)
        {
            return wid;
        }
    }
    panic!("no eligible worker found for '{}'", slug_of(reg, site_type));
}

fn step_to_completion(world: &mut SimWorld, site_id: UnitId) -> u64 {
    for _ in 0..10_000 {
        world.step_tick();
        if !world.unit(site_id).expect("site alive").under_construction {
            return world.tick().0;
        }
    }
    panic!("site {site_id:?} never completed");
}

#[test]
fn b01_all_25_real_sites_107_actions_debit_wait_start_cancel_retry_repeat() {
    let reg = core_registry();
    let probe_world = SimWorld::with_world(
        make_mixed_map(),
        Arc::clone(&reg),
        101,
        2,
        base_config(101, false),
    );

    let mut owners: Vec<UnitTypeId> = Vec::new();
    let mut cases: Vec<(UnitTypeId, SiteAction)> = Vec::new();
    for proto in &reg.units {
        if !probe_world.is_placeable_structure_type(proto.id) {
            continue;
        }
        let actions = collect_site_actions(&probe_world, &reg, proto.id);
        if actions.is_empty() {
            continue;
        }
        owners.push(proto.id);
        for action in actions {
            cases.push((proto.id, action));
        }
    }

    assert_eq!(
        owners.len(),
        25,
        "expected exact 25 real construction-site owners"
    );
    let prod_count = cases
        .iter()
        .filter(|(_, a)| matches!(a, SiteAction::Produce(_)))
        .count();
    let upg_count = cases
        .iter()
        .filter(|(_, a)| matches!(a, SiteAction::Upgrade(_)))
        .count();
    let ammo_count = cases
        .iter()
        .filter(|(_, a)| matches!(a, SiteAction::BuildNuke | SiteAction::BuildAntiNuke))
        .count();
    assert_eq!(prod_count, 84, "expected 84 unit production site orders");
    assert_eq!(upg_count, 21, "expected 21 structure upgrade site orders");
    assert_eq!(ammo_count, 2, "expected 2 ordnance site orders");
    assert_eq!(
        cases.len(),
        107,
        "expected exact 107 real site action shapes"
    );

    for (idx, &(owner_type, action)) in cases.iter().enumerate() {
        let owner_slug = slug_of(&reg, owner_type);
        let worker_type = find_worker_for_site(&probe_world, &reg, owner_type);

        // First measure the exact first productive step on an already-completed control owner
        // so every single one of the 107 shapes is verified bit-for-bit without hardcoded tables.
        let control_first_bits = {
            let mut ctrl = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                10_000 + idx as u64,
                2,
                base_config(10_000 + idx as u64, false),
            );
            let pos = if reg.unit(owner_type).unwrap().move_domain == MoveDomain::Naval {
                Vec2Fx::from_ints(12, 24)
            } else {
                Vec2Fx::from_ints(32, 32)
            };
            let site = ctrl.spawn_unit(TEAM0, owner_type, pos).unwrap();
            ctrl.step(&[action.queue_command(site)]);
            ctrl.unit(site).unwrap().work_queue[0].progress_bits
        };
        let control_first_step = f32::from_bits(control_first_bits);
        assert!(
            control_first_step > 0.0_f32 && control_first_step < 1.0_f32,
            "control step invalid for {owner_slug} {action:?}: {control_first_step}"
        );
        // Spot-check canonical exact steps from the spec.
        if owner_slug == "land_factory_t1"
            && matches!(action, SiteAction::Produce(p) if slug_of(&reg, p) == "tank")
        {
            assert_eq!(control_first_bits, 0.002_f32.to_bits());
        }
        if owner_slug == "nuke_launcher" && matches!(action, SiteAction::BuildNuke) {
            assert_eq!(control_first_bits, 0.0003_f32.to_bits());
        }
        if owner_slug == "anti_nuke_defense" && matches!(action, SiteAction::BuildAntiNuke) {
            assert_eq!(control_first_bits, 0.0007_f32.to_bits());
        }

        // Now run the REAL construction-site test at 50% progress (with income multiplier 0 so
        // builder passive income cannot obscure exact 0-net-debit accounting).
        let mut site_cfg = base_config(20_000 + idx as u64, false);
        site_cfg.income_multiplier_pct = 0;
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            20_000 + idx as u64,
            2,
            site_cfg,
        );
        let (site_id, _worker) =
            place_site_and_advance_to(&mut w, &reg, worker_type, owner_type, 0.50);
        let price = action.price(&w, &reg, owner_type);
        let credits_before = w.player_credits(P0);

        // 1. Queue at 50%: immediate debit + waiting (-1.0) progress.
        w.step(&[action.queue_command(site_id)]);
        assert_eq!(
            credits_before - w.player_credits(P0),
            price,
            "{owner_slug} {action:?}: immediate debit mismatch"
        );
        {
            let site = w.unit(site_id).unwrap();
            assert!(site.under_construction);
            assert_eq!(site.work_queue.len(), 1, "{owner_slug} {action:?}");
            assert_eq!(
                site.work_queue[0].progress_bits,
                (-1.0_f32).to_bits(),
                "{owner_slug} {action:?} must remain waiting (-1.0) on queue tick"
            );
        }

        // 2. Stay waiting across subsequent construction ticks.
        w.step_ticks(5);
        {
            let site = w.unit(site_id).unwrap();
            assert!(site.under_construction);
            assert_eq!(
                site.work_queue[0].progress_bits,
                (-1.0_f32).to_bits(),
                "{owner_slug} {action:?} must stay waiting (-1.0) while unfinished"
            );
        }

        // 3. Cancel while unfinished -> 0 net debit & empty queue, then retry succeeds.
        w.step(&[action.cancel_command(site_id)]);
        assert_eq!(
            w.player_credits(P0),
            credits_before,
            "{owner_slug} {action:?}: cancel must refund 100% to 0 net debit"
        );
        assert!(
            w.unit(site_id).unwrap().work_queue.is_empty(),
            "{owner_slug} {action:?}: cancel must clear queue"
        );
        w.step(&[action.queue_command(site_id)]);
        assert_eq!(credits_before - w.player_credits(P0), price);
        assert_eq!(w.unit(site_id).unwrap().work_queue.len(), 1);

        // 4. Repeat while unfinished: +1 stacking for all 86 prod/ammo vs non-stacking for all 21 upgrades.
        w.step(&[action.queue_command(site_id)]);
        if action.is_upgrade() {
            assert_eq!(
                w.unit(site_id).unwrap().work_queue.len(),
                1,
                "{owner_slug} {action:?}: upgrade must not stack"
            );
            assert_eq!(credits_before - w.player_credits(P0), price);
        } else {
            assert_eq!(
                w.unit(site_id).unwrap().work_queue.len(),
                2,
                "{owner_slug} {action:?}: production/ammo must stack +1"
            );
            assert_eq!(credits_before - w.player_credits(P0), price * 2);
            // Withdraw the second repeat so we inspect the head cleanly through completion.
            w.step(&[action.cancel_command(site_id)]);
            assert_eq!(w.unit(site_id).unwrap().work_queue.len(), 1);
            assert_eq!(credits_before - w.player_credits(P0), price);
        }

        // 5. Complete construction: first productive update happens on the EXACT completion tick!
        let _done_tick = step_to_completion(&mut w, site_id);
        assert_eq!(
            w.unit(site_id).unwrap().work_queue[0].progress_bits,
            control_first_bits,
            "{owner_slug} {action:?}: completion-tick progress must match exact first step"
        );

        // 6. Five ticks after completion (6 productive updates total): exact binary32 carry.
        w.step_ticks(5);
        assert_eq!(
            w.unit(site_id).unwrap().work_queue[0].progress_bits,
            add_f32_n(control_first_step, 6),
            "{owner_slug} {action:?}: +5 ticks progress mismatch"
        );
    }
}

#[test]
fn b01_early_timing_sweep_10_50_95_and_completed_controls() {
    let reg = core_registry();
    let sweep_cases = [
        (
            "land_factory_t1",
            SiteAction::Produce(uid(&reg, "tank")),
            350,
            0.002_f32,
        ),
        (
            "air_factory_t1",
            SiteAction::Produce(uid(&reg, "helicopter")),
            700,
            0.0012_f32,
        ),
        (
            "land_factory_t1",
            SiteAction::Upgrade(uid(&reg, "land_factory_t2")),
            2_000,
            0.0004_f32,
        ),
        (
            "air_factory_t1",
            SiteAction::Upgrade(uid(&reg, "air_factory_t2")),
            1_500,
            0.0004_f32,
        ),
        ("nuke_launcher", SiteAction::BuildNuke, 11_000, 0.0003_f32),
        (
            "anti_nuke_defense",
            SiteAction::BuildAntiNuke,
            4_000,
            0.0007_f32,
        ),
    ];

    for (owner_slug, action, expected_price, expected_step) in sweep_cases {
        let owner_type = uid(&reg, owner_slug);
        let builder_type = uid(&reg, "builder");
        for frac in [0.10_f32, 0.50_f32, 0.95_f32] {
            let mut sweep_cfg = base_config(301, false);
            sweep_cfg.income_multiplier_pct = 0;
            let mut w = SimWorld::with_world(make_mixed_map(), Arc::clone(&reg), 301, 2, sweep_cfg);
            let (site_id, _) =
                place_site_and_advance_to(&mut w, &reg, builder_type, owner_type, frac);
            let before = w.player_credits(P0);
            w.step(&[action.queue_command(site_id)]);
            assert_eq!(before - w.player_credits(P0), expected_price);
            assert_eq!(
                w.unit(site_id).unwrap().work_queue[0].progress_bits,
                (-1.0_f32).to_bits(),
                "{owner_slug} @ {frac}: must wait before completion"
            );
            let _ = step_to_completion(&mut w, site_id);
            assert_eq!(
                w.unit(site_id).unwrap().work_queue[0].progress_bits,
                expected_step.to_bits(),
                "{owner_slug} @ {frac}: completion tick must match exact first step"
            );
            w.step_ticks(5);
            assert_eq!(
                w.unit(site_id).unwrap().work_queue[0].progress_bits,
                add_f32_n(expected_step, 6),
                "{owner_slug} @ {frac}: +5 tick progress mismatch"
            );
        }

        // 100% completed control starts immediately on the queue tick itself.
        let mut ctrl = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            302,
            2,
            base_config(302, false),
        );
        let site = ctrl
            .spawn_unit(TEAM0, owner_type, Vec2Fx::from_ints(32, 32))
            .unwrap();
        let before = ctrl.player_credits(P0);
        ctrl.step(&[action.queue_command(site)]);
        assert_eq!(before - ctrl.player_credits(P0), expected_price);
        assert_eq!(
            ctrl.unit(site).unwrap().work_queue[0].progress_bits,
            expected_step.to_bits()
        );
    }
}

#[test]
fn b01_edge_cases_mixed_orders_affordability_caps_pause_death_cancel_reclaim_sell_ownership_and_replay()
 {
    let reg = core_registry();
    let builder_t = uid(&reg, "builder");
    let lf1_t = uid(&reg, "land_factory_t1");
    let lf2_t = uid(&reg, "land_factory_t2");
    let tank_t = uid(&reg, "tank");
    let heavy_tank_t = uid(&reg, "heavy_tank");

    // 1. Simultaneous mixed orders [Tank, Upgrade T2, Tank] + Pause/Resume mid-construction.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            401,
            2,
            base_config(401, false),
        );
        let (site, worker_opt) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.50);
        let worker = worker_opt.unwrap();
        let before = w.player_credits(P0);
        w.step(&[
            pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type: tank_t,
                count: 1,
            }),
            pcmd(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type: lf2_t,
            }),
            pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type: tank_t,
                count: 1,
            }),
            // Pause builder mid-construction.
            pcmd(PlayerCommand::Stop {
                units: vec![worker],
            }),
        ]);
        assert_eq!(before - w.player_credits(P0), 350 + 2_000 + 350);
        assert_eq!(w.unit(site).unwrap().work_queue.len(), 3);
        w.step_ticks(250);
        // Still paused -> still under construction, head still waiting at -1.0!
        assert!(w.unit(site).unwrap().under_construction);
        assert_eq!(
            w.unit(site).unwrap().work_queue[0].progress_bits,
            (-1.0_f32).to_bits()
        );
        // Resume builder and finish construction + Tank 1 + Upgrade T2 + Tank 2.
        w.step(&[pcmd(PlayerCommand::Repair {
            builders: vec![worker],
            target: site,
        })]);
        let _ = step_to_completion(&mut w, site);
        assert_eq!(
            w.unit(site).unwrap().work_queue[0].progress_bits,
            0.002_f32.to_bits()
        );
        // Advance until all 3 queued orders finish: 2 Tanks spawned and factory is now T2.
        let mut tanks_spawned = 0_u32;
        let mut upgraded = false;
        for _ in 0..4_500 {
            let ev = w.step(&[]);
            for p in &ev.production_completed {
                if p.unit_type == tank_t {
                    tanks_spawned += 1;
                }
                if p.is_upgrade && p.unit_type == lf2_t {
                    upgraded = true;
                }
            }
            if w.unit(site).unwrap().work_queue.is_empty() {
                break;
            }
        }
        assert_eq!(tanks_spawned, 2);
        assert!(upgraded);
        assert_eq!(w.unit(site).unwrap().unit_type, lf2_t);
    }

    // 2. Affordability & partial count + unit cap enforcement on construction sites.
    {
        let mut cfg = base_config(402, false);
        cfg.unit_cap_per_team = 2; // 1 builder + room for 1 more mobile unit!
        let mut w = SimWorld::with_world(make_mixed_map(), Arc::clone(&reg), 402, 2, cfg);
        let (site, _) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.50);
        // Insufficient credits (349 < 350): rejected cleanly with 0 debit.
        w.set_player_credits(P0, 349);
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: site,
            unit_type: tank_t,
            count: 1,
        })]);
        assert_eq!(w.player_credits(P0), 349);
        assert_eq!(w.unit(site).unwrap().work_queue.len(), 0);

        // Enough credits for 5 Tanks, but cap room is 1 -> queues exactly 1 Tank!
        w.set_player_credits(P0, 5_000);
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: site,
            unit_type: tank_t,
            count: 5,
        })]);
        assert_eq!(w.unit(site).unwrap().work_queue.len(), 1);
        assert_eq!(w.player_credits(P0), 5_000 - 350);

        // At unit cap: upgrade is still admitted while a 2nd Tank is blocked.
        w.step(&[
            pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type: tank_t,
                count: 1,
            }),
            pcmd(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type: lf2_t,
            }),
        ]);
        assert_eq!(w.unit(site).unwrap().work_queue.len(), 2);
        assert_eq!(w.player_credits(P0), 5_000 - 350 - 2_000);
    }

    // 3. Site death in combat -> exact once-only refund of queued items.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            403,
            2,
            base_config(403, false),
        );
        let (site, _) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.50);
        let before_queue = w.player_credits(P0);
        w.step(&[
            pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type: tank_t,
                count: 2,
            }),
            pcmd(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type: lf2_t,
            }),
        ]);
        assert_eq!(before_queue - w.player_credits(P0), 2_700);
        // Spawn enemy Heavy Tank right beside the unfinished site and destroy it in combat.
        let site_pos = w.unit(site).unwrap().pos;
        let killer = w
            .spawn_unit(TEAM1, heavy_tank_t, site_pos + Vec2Fx::from_ints(3, 0))
            .unwrap();
        w.step(&[
            SimCommand::SandboxSetHealth {
                unit: site,
                hp: 1,
                shield: None,
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![killer],
                    target: site,
                    queued: false,
                },
            },
        ]);
        for _ in 0..120 {
            if w.unit(site).is_none() {
                break;
            }
            w.step_tick();
        }
        assert!(w.unit(site).is_none(), "site must be destroyed in combat");
        assert_eq!(
            w.player_credits(P0),
            before_queue,
            "site combat death must refund all queued credits exactly once"
        );
    }

    // 4. Site CancelConstruction -> exact once-only refund of site paid cost + queued items.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            404,
            2,
            base_config(404, false),
        );
        let start_credits = w.player_credits(P0);
        let (site, _) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.50);
        let site_cost = reg.unit(lf1_t).unwrap().cost_credits;
        assert_eq!(start_credits - w.player_credits(P0), site_cost);
        w.step(&[
            pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type: tank_t,
                count: 2,
            }),
            pcmd(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type: lf2_t,
            }),
        ]);
        assert_eq!(start_credits - w.player_credits(P0), site_cost + 2_700);
        w.step(&[pcmd(PlayerCommand::CancelConstruction { structure: site })]);
        assert!(w.unit(site).is_none());
        assert_eq!(
            w.player_credits(P0),
            start_credits,
            "CancelConstruction must refund site cost + queued items exactly once"
        );
    }

    // 5. Site Reclaim -> exact once-only refund of reclaim payout + queued items.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            405,
            2,
            base_config(405, false),
        );
        let (site, worker_opt) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.60);
        let worker = worker_opt.unwrap();
        let after_site_place = w.player_credits(P0);
        let site_cost = reg.unit(lf1_t).unwrap().cost_credits;
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: site,
            unit_type: tank_t,
            count: 2,
        })]);
        assert_eq!(after_site_place - w.player_credits(P0), 700);
        w.step(&[pcmd(PlayerCommand::ReclaimTarget {
            builders: vec![worker],
            target_wreck: None,
            target_unit: Some(site),
            queued: false,
        })]);
        for _ in 0..400 {
            if w.unit(site).is_none() {
                break;
            }
            w.step_tick();
        }
        assert!(w.unit(site).is_none());
        let expected_reclaim = (site_cost * 80) / 100;
        assert_eq!(
            w.player_credits(P0),
            after_site_place + expected_reclaim,
            "reclaiming site must pay 80% reclaim + 100% queued refund exactly once"
        );
    }

    // 6. Site SellStructure -> exact once-only refund of site cost + queued items.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            406,
            2,
            base_config(406, false),
        );
        let start_credits = w.player_credits(P0);
        let (site, _) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.50);
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: site,
            unit_type: tank_t,
            count: 2,
        })]);
        w.step(&[pcmd(PlayerCommand::SellStructure { structure: site })]);
        assert!(w.unit(site).is_none());
        assert_eq!(
            w.player_credits(P0),
            start_credits,
            "SellStructure on unfinished site must refund site cost + queued items exactly once"
        );
    }

    // 7. Site ownership change -> original payer refunded 100% once-only, new team gets empty queue.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            407,
            2,
            base_config(407, false),
        );
        let (site, _) = place_site_and_advance_to(&mut w, &reg, builder_t, lf1_t, 0.50);
        let before_queue = w.player_credits(P0);
        let p1_before = w.player_credits(PlayerId(1));
        w.step(&[
            pcmd(PlayerCommand::QueueProduction {
                factory: site,
                unit_type: tank_t,
                count: 1,
            }),
            pcmd(PlayerCommand::UpgradeStructure {
                structure: site,
                target_type: lf2_t,
            }),
        ]);
        assert_eq!(before_queue - w.player_credits(P0), 2_350);
        assert!(w.set_unit_team(site, TEAM1));
        assert_eq!(
            w.player_credits(P0),
            before_queue,
            "ownership transfer must refund original payer 100%"
        );
        assert_eq!(w.player_credits(PlayerId(1)), p1_before);
        let u = w.unit(site).unwrap();
        assert_eq!(u.team, TEAM1);
        assert_eq!(u.work_queue.len(), 0);
        assert_eq!(u.production_queue.len(), 0);
        assert!(u.upgrade.is_none());
    }

    // 8. Dual-world replay determinism across site placement, early queueing, completion, and spawn.
    {
        let run = || {
            let mut w = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                408,
                2,
                base_config(408, false),
            );
            let tile = TilePos::new(32, 32);
            let center = w.structure_position(lf1_t, tile);
            let b = w
                .spawn_unit(TEAM0, builder_t, center - Vec2Fx::from_ints(2, 0))
                .unwrap();
            let ev = w.step(&[pcmd(PlayerCommand::BuildStructure {
                builders: vec![b],
                structure_type: lf1_t,
                tile,
                queued: false,
            })]);
            let site = ev.spawned[0].unit;
            let mut hashes = Vec::new();
            for tick in 0..1_600 {
                if tick == 400 {
                    w.step(&[
                        pcmd(PlayerCommand::QueueProduction {
                            factory: site,
                            unit_type: tank_t,
                            count: 1,
                        }),
                        pcmd(PlayerCommand::UpgradeStructure {
                            structure: site,
                            target_type: lf2_t,
                        }),
                    ]);
                } else {
                    w.step_tick();
                }
                if tick % 200 == 0 || tick == 1_032 || tick == 1_033 || tick == 1_599 {
                    hashes.push(w.checksums());
                }
            }
            hashes
        };
        assert_eq!(
            run(),
            run(),
            "early construction-site queues must be bit-identical across replays"
        );
    }
}

#[test]
fn b01_all_42_synthetic_incomplete_owners_rejected() {
    let reg = core_registry();
    let synthetic_slugs = [
        "bug_generator_n",
        "carrier",
        "flying_fortress",
        "heavy_missile_ship",
        "nautilus",
        "support_hovertank",
        "extractor_t3",
        "extractor_overclocked",
        "extractor_reinforced",
        "fabricator_t2",
        "command_center",
        "supply_depot",
    ];
    let mut total_rejected_actions = 0_usize;

    for slug in synthetic_slugs {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            501,
            2,
            base_config(501, false),
        );
        let owner_type = uid(&reg, slug);
        assert!(
            !w.is_placeable_structure_type(owner_type),
            "synthetic owner '{slug}' must NOT be classified as a placeable structure"
        );
        let pos = if reg.unit(owner_type).unwrap().move_domain == MoveDomain::Naval {
            Vec2Fx::from_ints(12, 24)
        } else {
            Vec2Fx::from_ints(32, 32)
        };
        let unit_id = w
            .spawn_unit_under_construction_for_test(TEAM0, owner_type, pos)
            .unwrap();
        let actions = collect_site_actions(&w, &reg, owner_type);
        assert!(
            !actions.is_empty(),
            "expected at least one queue action on synthetic owner '{slug}'"
        );
        for action in actions {
            let before = w.player_credits(P0);
            w.step(&[action.queue_command(unit_id)]);
            assert_eq!(
                w.player_credits(P0),
                before,
                "synthetic incomplete '{slug}' must debit 0 for {action:?}"
            );
            let u = w.unit(unit_id).unwrap();
            assert!(
                u.work_queue.is_empty() && u.production_queue.is_empty() && u.upgrade.is_none(),
                "synthetic incomplete '{slug}' must admit 0 queued entries for {action:?}"
            );
            total_rejected_actions += 1;
        }
    }
    assert_eq!(
        total_rejected_actions, 42,
        "expected exact 42 synthetic incomplete action shapes rejected"
    );
}

trait SpawnUnderConstructionExt {
    fn spawn_unit_under_construction_for_test(
        &mut self,
        team: TeamId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
    ) -> Option<UnitId>;
}

impl SpawnUnderConstructionExt for SimWorld {
    fn spawn_unit_under_construction_for_test(
        &mut self,
        team: TeamId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
    ) -> Option<UnitId> {
        let id = self.spawn_unit(team, unit_type, pos)?;
        self.set_unit_under_construction_for_test(id);
        Some(id)
    }
}

trait UnderConstructionTestMut {
    fn set_unit_under_construction_for_test(&mut self, id: UnitId);
}

impl UnderConstructionTestMut for SimWorld {
    fn set_unit_under_construction_for_test(&mut self, id: UnitId) {
        if let Some(u) = self.unit_mut_for_test_or_sandbox(id) {
            u.under_construction = true;
            u.build_progress = u.build_time_ticks / 2;
            u.build_progress_bits = 0.5_f32.to_bits();
        }
    }
}

trait UnitMutForTest {
    fn unit_mut_for_test_or_sandbox(&mut self, id: UnitId) -> Option<&mut rw_sim::UnitState>;
}

impl UnitMutForTest for SimWorld {
    fn unit_mut_for_test_or_sandbox(&mut self, id: UnitId) -> Option<&mut rw_sim::UnitState> {
        self.unit_mut(id)
    }
}

#[test]
fn v07_binary32_construction_live_builds_turret_controls_extractor_range_and_mixed_interrupted() {
    let reg = core_registry();

    // Helper: place aligned in-range site on tick 1 and return (first_work_tick, completion_tick).
    let measure_live_build = |worker_slug: &str, site_slug: &str, tile: TilePos| -> (u64, u64) {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            601,
            2,
            base_config(601, false),
        );
        let wid = uid(&reg, worker_slug);
        let sid = uid(&reg, site_slug);
        let center = w.structure_position(sid, tile);
        let worker = w
            .spawn_unit(TEAM0, wid, center - Vec2Fx::from_ints(2, 0))
            .unwrap();
        let ev = w.step(&[pcmd(PlayerCommand::BuildStructure {
            builders: vec![worker],
            structure_type: sid,
            tile,
            queued: false,
        })]);
        let site = ev.spawned[0].unit;
        let mut first_work = None;
        for _ in 0..8_000 {
            w.step_tick();
            let u = w.unit(site).unwrap();
            if first_work.is_none() && u.build_progress_bits > 0 {
                first_work = Some(w.tick().0);
            }
            if !u.under_construction {
                return (first_work.expect("observed work"), w.tick().0);
            }
        }
        panic!("{worker_slug} -> {site_slug} never completed");
    };

    // 1. All 5 live builds (previously off by -1 tick under integer rounding).
    assert_eq!(
        measure_live_build("builder", "land_factory_t1", TilePos::new(32, 32)),
        (33, 1033)
    );
    assert_eq!(
        measure_live_build("builder", "air_factory_t1", TilePos::new(32, 32)),
        (33, 1033)
    );
    assert_eq!(
        measure_live_build("builder", "repair_bay", TilePos::new(32, 32)),
        (33, 1033)
    );
    assert_eq!(
        measure_live_build("combat_engineer", "repair_bay", TilePos::new(32, 32)),
        (33, 533)
    );
    let (me_start, me_end) =
        measure_live_build("mech_engineer", "repair_bay", TilePos::new(32, 32));
    assert_eq!(
        me_end - me_start + 1,
        501,
        "mech_engineer -> repair_bay must take exact 501 active ticks"
    );

    // 2. All 3 turret controls (must keep exact 1250 active ticks — no blanket +1!).
    for (worker_slug, turret_slug) in [
        ("builder", "turret_t1"),
        ("builder", "aa_turret_t1"),
        ("combat_engineer", "turret_t2"),
    ] {
        let (start, end) = measure_live_build(worker_slug, turret_slug, TilePos::new(32, 32));
        assert_eq!(
            end - start + 1,
            1_250,
            "{worker_slug} -> {turret_slug} control must remain exact 1250 active ticks"
        );
    }

    // 3. Experimental Factory binary32 rate (0.00035 / 2 = 0.000175 -> 5715 / 2858 active ticks).
    let (ef_b_start, ef_b_end) =
        measure_live_build("builder", "experimental_factory", TilePos::new(32, 32));
    assert_eq!(ef_b_end - ef_b_start + 1, 5_715);
    let (ef_ce_start, ef_ce_end) = measure_live_build(
        "combat_engineer",
        "experimental_factory",
        TilePos::new(32, 32),
    );
    assert_eq!(ef_ce_end - ef_ce_start + 1, 2_858);

    // 4. Construction range on Extractors vs Sea Factories (naval +110 px bonus gated on worker domain).
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            602,
            2,
            base_config(602, false),
        );
        let b = w
            .spawn_unit(TEAM0, uid(&reg, "builder"), Vec2Fx::from_ints(30, 24))
            .unwrap();
        let ce = w
            .spawn_unit(
                TEAM0,
                uid(&reg, "combat_engineer"),
                Vec2Fx::from_ints(30, 26),
            )
            .unwrap();
        let bs = w
            .spawn_unit(TEAM0, uid(&reg, "builder_ship"), Vec2Fx::from_ints(18, 24))
            .unwrap();
        let ext1 = uid(&reg, "extractor_t1");
        let sea1 = uid(&reg, "sea_factory_t1");
        assert_eq!(
            w.construction_range(w.unit(b).unwrap(), ext1),
            w.unit_profile(uid(&reg, "builder")).build_range,
            "land Builder must NOT get +110px naval bonus for Extractor"
        );
        assert_eq!(
            w.construction_range(w.unit(ce).unwrap(), ext1),
            w.unit_profile(uid(&reg, "combat_engineer")).build_range,
            "land Combat Engineer must NOT get +110px naval bonus for Extractor"
        );
        assert_eq!(
            w.construction_range(w.unit(bs).unwrap(), ext1),
            w.unit_profile(uid(&reg, "builder_ship")).build_range,
            "P2SC-038/H1-06: naval Builder Ship uses exact 7.25t (145px) reach on overridden Extractor (no legacy +110px bonus)"
        );
        assert_eq!(
            w.construction_range(w.unit(b).unwrap(), sea1),
            w.unit_profile(uid(&reg, "builder")).build_range + Fixed::from_ratio(11, 2),
            "land Builder must keep +110px bonus for Sea Factory"
        );
    }

    // 5. Mixed builders (Builder + Combat Engineer -> 0.001 + 0.002 = 0.003/tick), interrupted/resumed,
    //    and partially reclaimed/resumed sites preserve exact binary32 fractional carry.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            603,
            2,
            base_config(603, false),
        );
        let lf1 = uid(&reg, "land_factory_t1");
        let tile = TilePos::new(32, 32);
        let center = w.structure_position(lf1, tile);
        let b1 = w
            .spawn_unit(
                TEAM0,
                uid(&reg, "builder"),
                center - Vec2Fx::from_ints(2, 0),
            )
            .unwrap();
        let ce = w
            .spawn_unit(
                TEAM0,
                uid(&reg, "combat_engineer"),
                center - Vec2Fx::from_ints(2, 1),
            )
            .unwrap();
        let ev = w.step(&[pcmd(PlayerCommand::BuildStructure {
            builders: vec![b1],
            structure_type: lf1,
            tile,
            queued: false,
        })]);
        let site = ev.spawned[0].unit;
        w.step(&[pcmd(PlayerCommand::Repair {
            builders: vec![ce],
            target: site,
        })]);
        // Pause both mid-build, partially reclaim with b1, then resume both to completion!
        w.step_ticks(200);
        let before_pause = w.unit(site).unwrap().build_progress_bits;
        assert!(f32::from_bits(before_pause) > 0.45_f32 && f32::from_bits(before_pause) < 0.75_f32);
        w.step(&[pcmd(PlayerCommand::Stop {
            units: vec![b1, ce],
        })]);
        w.step_ticks(20);
        assert_eq!(w.unit(site).unwrap().build_progress_bits, before_pause);
        w.step(&[pcmd(PlayerCommand::ReclaimTarget {
            builders: vec![b1],
            target_wreck: None,
            target_unit: Some(site),
            queued: false,
        })]);
        w.step_ticks(50);
        let after_reclaim = w.unit(site).unwrap().build_progress_bits;
        assert!(
            f32::from_bits(after_reclaim) < f32::from_bits(before_pause),
            "partial reclaim must reduce fractional progress"
        );
        w.step(&[pcmd(PlayerCommand::Repair {
            builders: vec![b1, ce],
            target: site,
        })]);
        let _ = step_to_completion(&mut w, site);
        assert!(!w.unit(site).unwrap().under_construction);
    }

    // 6. Fractional build power (Robot Crab 40% assisting a site: step = 0.001 * 0.4 = 0.0004).
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            604,
            2,
            base_config(604, false),
        );
        let lf1 = uid(&reg, "land_factory_t1");
        let tile = TilePos::new(32, 32);
        let center = w.structure_position(lf1, tile);
        let b = w
            .spawn_unit(
                TEAM0,
                uid(&reg, "builder"),
                center - Vec2Fx::from_ints(2, 0),
            )
            .unwrap();
        let ev = w.step(&[pcmd(PlayerCommand::BuildStructure {
            builders: vec![b],
            structure_type: lf1,
            tile,
            queued: false,
        })]);
        let site = ev.spawned[0].unit;
        w.step(&[pcmd(PlayerCommand::Stop { units: vec![b] })]);
        let crab = w
            .spawn_unit(
                TEAM0,
                uid(&reg, "robot_crab"),
                center - Vec2Fx::from_ints(3, 0),
            )
            .unwrap();
        w.step(&[pcmd(PlayerCommand::Repair {
            builders: vec![crab],
            target: site,
        })]);
        // 30 warmup ticks + 1st work tick -> exact 0.001 * 0.4 = 0.00040000002_f32.
        w.step_ticks(30);
        assert_eq!(w.unit(site).unwrap().build_progress_bits, 0);
        w.step_tick();
        let expected_step = (0.001_f32 * (40.0_f32 / 100.0_f32)).to_bits();
        assert_eq!(w.unit(site).unwrap().build_progress_bits, expected_step);
    }
}

#[test]
fn i02_nautilus_dry_land_production_stowage_water_return_controls_and_full_bay() {
    let reg = core_registry();
    let naut_t = uid(&reg, "nautilus");
    let products = [
        "hovertank",
        "underwater_probe",
        "gunboat",
        "missile_ship",
        "builder_ship",
    ];

    // 1. All 5 products on dry land stow into cargo bay and survive walking back into water!
    for prod_slug in products {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            701,
            2,
            base_config(701, false),
        );
        let prod_t = uid(&reg, prod_slug);
        let land_pos = Vec2Fx::from_ints(28, 24);
        let naut = w.spawn_unit(TEAM0, naut_t, land_pos).unwrap();
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: naut,
            unit_type: prod_t,
            count: 1,
        })]);
        let mut spawned = None;
        for _ in 0..1_200 {
            let ev = w.step(&[]);
            if let Some(done) = ev
                .production_completed
                .iter()
                .find(|p| p.unit_type == prod_t)
            {
                spawned = Some(done.unit);
                break;
            }
        }
        let child =
            spawned.unwrap_or_else(|| panic!("Nautilus on dry land stalled on {prod_slug}"));
        assert_eq!(
            w.unit(naut).unwrap().passengers,
            vec![child],
            "Nautilus on dry land must stow {prod_slug} into cargo"
        );
        assert_eq!(w.unit(child).unwrap().transported_by, Some(naut));

        // Walk back into water (x = 18) and verify cargo is retained & unloadable over water.
        w.step(&[pcmd(PlayerCommand::Move {
            units: vec![naut],
            order_id: OrderId(1),
            destination: Vec2Fx::from_ints(18, 24),
            policy: RoutePolicy::Direct,
            queued: false,
        })]);
        for _ in 0..1_500 {
            w.step_tick();
            if w.unit(naut).unwrap().pos.x <= Fixed::from_int(20) {
                break;
            }
        }
        assert!(
            w.unit(naut).unwrap().pos.x <= Fixed::from_int(20),
            "Nautilus must reach water"
        );
        assert_eq!(
            w.unit(naut).unwrap().passengers,
            vec![child],
            "Nautilus must retain {prod_slug} cargo upon entering water"
        );
        w.step(&[pcmd(PlayerCommand::UnloadTransport {
            transport: naut,
            destination: w.unit(naut).unwrap().pos,
        })]);
        for _ in 0..90 {
            w.step_tick();
            if w.unit(naut).unwrap().passengers.is_empty() {
                break;
            }
        }
        assert!(
            w.unit(naut).unwrap().passengers.is_empty(),
            "Nautilus must unload stowed {prod_slug} once returned to water"
        );
        assert_eq!(w.unit(child).unwrap().transported_by, None);
    }

    // 2. Surfaced water control launches outside (not stowed).
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            702,
            2,
            base_config(702, false),
        );
        let naut = w
            .spawn_unit(TEAM0, naut_t, Vec2Fx::from_ints(12, 24))
            .unwrap();
        let gunboat_t = uid(&reg, "gunboat");
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: naut,
            unit_type: gunboat_t,
            count: 1,
        })]);
        let mut spawned = None;
        for _ in 0..400 {
            let ev = w.step(&[]);
            if let Some(done) = ev.production_completed.first() {
                spawned = Some(done.unit);
                break;
            }
        }
        let child = spawned.expect("surfaced Nautilus launches Gunboat");
        assert_eq!(w.unit(naut).unwrap().passengers.len(), 0);
        assert_eq!(w.unit(child).unwrap().transported_by, None);
    }

    // 3. Submerged control stows into cargo bay.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            703,
            2,
            base_config(703, false),
        );
        let naut = w
            .spawn_unit(TEAM0, naut_t, Vec2Fx::from_ints(12, 24))
            .unwrap();
        w.step(&[pcmd(PlayerCommand::SetSubmerged {
            units: vec![naut],
            submerged: true,
        })]);
        for _ in 0..200 {
            w.step_tick();
            if w.unit(naut).unwrap().is_submerged {
                break;
            }
        }
        assert!(w.unit(naut).unwrap().is_submerged);
        let gunboat_t = uid(&reg, "gunboat");
        w.step(&[pcmd(PlayerCommand::QueueProduction {
            factory: naut,
            unit_type: gunboat_t,
            count: 1,
        })]);
        for _ in 0..400 {
            w.step_tick();
            if !w.unit(naut).unwrap().passengers.is_empty() {
                break;
            }
        }
        assert_eq!(w.unit(naut).unwrap().passengers.len(), 1);
    }

    // 4. Sequential dry-land production + full cargo bay (3 slots) holds 4th + 100% cancel refund
    //    + manual boarding remains blocked on dry land.
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            704,
            2,
            base_config(704, false),
        );
        let land_pos = Vec2Fx::from_ints(32, 24);
        let naut = w.spawn_unit(TEAM0, naut_t, land_pos).unwrap();
        let hover_outside = w
            .spawn_unit(
                TEAM0,
                uid(&reg, "hovertank"),
                land_pos + Vec2Fx::from_ints(2, 0),
            )
            .unwrap();
        // Manual boarding on dry land must remain blocked (distinct from factory stowage!).
        assert!(!w.can_transport_unit(naut, hover_outside, false));
        w.step(&[pcmd(PlayerCommand::LoadTransport {
            transport: naut,
            passengers: vec![hover_outside],
        })]);
        w.step_ticks(30);
        assert_eq!(w.unit(naut).unwrap().passengers.len(), 0);

        // Queue 4 units sequentially on dry land: 3 stow, 4th holds at 100%, cancel refunds 100%.
        let gunboat_t = uid(&reg, "gunboat");
        let probe_t = uid(&reg, "underwater_probe");
        let hover_t = uid(&reg, "hovertank");
        w.step(&[
            pcmd(PlayerCommand::QueueProduction {
                factory: naut,
                unit_type: gunboat_t,
                count: 1,
            }),
            pcmd(PlayerCommand::QueueProduction {
                factory: naut,
                unit_type: probe_t,
                count: 1,
            }),
            pcmd(PlayerCommand::QueueProduction {
                factory: naut,
                unit_type: hover_t,
                count: 1,
            }),
            pcmd(PlayerCommand::QueueProduction {
                factory: naut,
                unit_type: gunboat_t,
                count: 1,
            }),
        ]);
        w.step_ticks(1_200);
        let n = w.unit(naut).unwrap();
        assert_eq!(n.passengers.len(), 3, "first 3 dry-land products must stow");
        assert_eq!(
            n.work_queue.len(),
            1,
            "4th product must hold while cargo bay is full"
        );
        assert_eq!(n.work_queue[0].progress_bits, 1.0_f32.to_bits());
        let credits_before_cancel = w.player_credits(P0);
        w.step(&[pcmd(PlayerCommand::CancelWorkAction {
            factory: naut,
            action: CancelWorkTarget::ProduceUnit(gunboat_t),
        })]);
        assert_eq!(w.unit(naut).unwrap().work_queue.len(), 0);
        assert_eq!(
            w.player_credits(P0) - credits_before_cancel,
            reg.unit(gunboat_t).unwrap().cost_credits,
            "canceling held 4th product must refund 100%"
        );
    }
}

#[test]
fn i05_carrier_and_robot_crab_30_tick_warmup_tool_slew_and_combat_engineer_control() {
    let reg = core_registry();
    let carrier_t = uid(&reg, "carrier");
    let crab_t = uid(&reg, "robot_crab");
    let ce_t = uid(&reg, "combat_engineer");
    let tank_t = uid(&reg, "tank");
    let heavy_tank_t = uid(&reg, "heavy_tank");
    let gunboat_t = uid(&reg, "gunboat");

    let run_work_probe = |worker_t: UnitTypeId,
                          target_t: UnitTypeId,
                          dist_px: i64,
                          facing_away: bool,
                          is_reclaim: bool,
                          start_hp: Option<i32>,
                          max_ticks: u64|
     -> (Option<u64>, Option<u64>, Option<u32>) {
        // Place worker over water at (23, 24) = 460 px if naval, so +80..+120 px lands ashore at x=540..580 px;
        // if target is naval too (gunboat), place both in deep water at (12, 24).
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            801,
            2,
            base_config(801, false),
        );
        let worker_naval = reg.unit(worker_t).unwrap().move_domain == MoveDomain::Naval;
        let target_naval = reg.unit(target_t).unwrap().move_domain == MoveDomain::Naval;
        let base_pos = if worker_naval && target_naval {
            Vec2Fx::from_ints(12, 24)
        } else if worker_naval {
            Vec2Fx::from_ints(22, 24)
        } else {
            Vec2Fx::from_ints(30, 30)
        };
        let target_pos = base_pos + Vec2Fx::new(Fixed::from_ratio(dist_px, 20), Fixed::ZERO);
        let worker = w.spawn_unit(TEAM0, worker_t, base_pos).unwrap();
        let target = w.spawn_unit(TEAM0, target_t, target_pos).unwrap();
        if facing_away {
            w.unit_mut(worker).unwrap().heading = AngleFx::HALF_TURN;
        }
        let mut cmds = Vec::new();
        if let Some(hp) = start_hp {
            cmds.push(SimCommand::SandboxSetHealth {
                unit: target,
                hp,
                shield: None,
            });
        }
        cmds.push(if is_reclaim {
            pcmd(PlayerCommand::ReclaimTarget {
                builders: vec![worker],
                target_wreck: None,
                target_unit: Some(target),
                queued: false,
            })
        } else {
            pcmd(PlayerCommand::Repair {
                builders: vec![worker],
                target,
            })
        });
        let initial_hp = start_hp.unwrap_or_else(|| w.unit(target).unwrap().max_hp);
        let initial_bits = (initial_hp as f32).to_bits();
        let mut first_work = None;
        let mut finish_tick = None;
        for tick in 1..=max_ticks {
            if tick == 1 {
                w.step(&cmds);
            } else {
                w.step_tick();
            }
            match w.unit(target) {
                None => {
                    if first_work.is_none() {
                        first_work = Some(tick);
                    }
                    finish_tick = Some(tick);
                    break;
                }
                Some(t) => {
                    let bits = t.hp_f32_bits();
                    if first_work.is_none() && bits != initial_bits {
                        first_work = Some(tick);
                    }
                    if !is_reclaim && t.hp >= t.max_hp {
                        finish_tick = Some(tick);
                        break;
                    }
                }
            }
        }
        let final_hp_bits = w.unit(target).map(rw_sim::UnitState::hp_f32_bits);
        (first_work, finish_tick, final_hp_bits)
    };

    // 1. Carrier aligned (0 deg) at 80/100/120 px: first work tick 32, exact repair & reclaim finish ticks!
    for dist_px in [80, 100, 120] {
        let (start, end, _) =
            run_work_probe(carrier_t, tank_t, dist_px, false, false, Some(105), 360);
        assert_eq!(
            (start, end),
            (Some(32), Some(241)),
            "Carrier aligned repair Tank @ {dist_px}px"
        );
        let (r_start, r_end, _) =
            run_work_probe(carrier_t, tank_t, dist_px, false, true, None, 360);
        assert_eq!(
            (r_start, r_end),
            (Some(32), Some(140)),
            "Carrier aligned reclaim Tank @ {dist_px}px"
        );
        let (hr_start, hr_end, _) =
            run_work_probe(carrier_t, heavy_tank_t, dist_px, false, true, None, 360);
        assert_eq!(
            (hr_start, hr_end),
            (Some(32), Some(267)),
            "Carrier aligned reclaim Heavy Tank @ {dist_px}px"
        );
        let (gr_start, gr_end, _) =
            run_work_probe(carrier_t, gunboat_t, dist_px, false, true, None, 360);
        assert_eq!(
            (gr_start, gr_end),
            (Some(32), Some(132)),
            "Carrier aligned reclaim Gunboat @ {dist_px}px"
        );
    }

    // 2. Carrier facing away (180 deg) at 80/100/120 px: exact tool slew ticks 119/123/125!
    for (dist_px, exp_start, exp_repair_end, exp_reclaim_end) in [
        (80, 119, 328, 201),
        (100, 123, 332, 205),
        (120, 125, 334, 207),
    ] {
        let (start, end, _) =
            run_work_probe(carrier_t, tank_t, dist_px, true, false, Some(105), 400);
        assert_eq!(
            (start, end),
            (Some(exp_start), Some(exp_repair_end)),
            "Carrier facing away repair Tank @ {dist_px}px"
        );
        let (r_start, r_end, _) = run_work_probe(carrier_t, tank_t, dist_px, true, true, None, 400);
        assert_eq!(
            (r_start, r_end),
            (Some(exp_start), Some(exp_reclaim_end)),
            "Carrier facing away reclaim Tank @ {dist_px}px"
        );
    }

    // 3. Robot Crab aligned & facing away at 80/100 px: 30-tick warmup & 4 deg/t tool slew!
    for dist_px in [80, 100] {
        let (start, end, _) = run_work_probe(crab_t, tank_t, dist_px, false, false, Some(105), 360);
        assert_eq!(
            (start, end),
            (Some(32), Some(294)),
            "Robot Crab aligned repair Tank @ {dist_px}px"
        );
        let (ht_start, _, ht_hp_360) =
            run_work_probe(crab_t, heavy_tank_t, dist_px, false, false, Some(300), 360);
        assert_eq!(ht_start, Some(32));
        let hp_360 = f32::from_bits(ht_hp_360.unwrap());
        assert!(
            (hp_360 - 431.598_f32).abs() < 0.01_f32,
            "Robot Crab Heavy Tank repair HP at 360 expected ~431.598, got {hp_360}"
        );
        let (r_start, r_end, _) = run_work_probe(crab_t, tank_t, dist_px, false, true, None, 360);
        assert_eq!(
            (r_start, r_end),
            (Some(32), Some(150)),
            "Robot Crab aligned reclaim Tank @ {dist_px}px"
        );
        let (hr_start, hr_end, _) =
            run_work_probe(crab_t, heavy_tank_t, dist_px, false, true, None, 360);
        assert_eq!(
            (hr_start, hr_end),
            (Some(32), Some(326)),
            "Robot Crab aligned reclaim Heavy Tank @ {dist_px}px"
        );

        // Facing away (180 deg): 150 deg / 4 deg/t = 38 slew ticks -> first work on tick 69!
        let (fa_start, fa_end, _) =
            run_work_probe(crab_t, tank_t, dist_px, true, false, Some(105), 400);
        assert_eq!(
            (fa_start, fa_end),
            (Some(69), Some(331)),
            "Robot Crab facing away repair Tank @ {dist_px}px"
        );
        let (far_start, far_end, _) =
            run_work_probe(crab_t, tank_t, dist_px, true, true, None, 400);
        assert_eq!(
            (far_start, far_end),
            (Some(69), Some(171)),
            "Robot Crab facing away reclaim Tank @ {dist_px}px"
        );
    }

    // 4. Combat Engineer control (aligned & facing away preserved identically!).
    let (ce_a_start, ce_a_end, _) = run_work_probe(ce_t, tank_t, 80, false, true, None, 360);
    assert_eq!((ce_a_start, ce_a_end), (Some(32), Some(237)));
    let (ce_fa_start, ce_fa_end, _) = run_work_probe(ce_t, tank_t, 80, true, true, None, 360);
    assert_eq!((ce_fa_start, ce_fa_end), (Some(111), Some(316)));
}

#[test]
fn i06_carrier_live_unit_reclaim_all_18_cases_and_independent_permissions() {
    let reg = core_registry();
    let carrier_t = uid(&reg, "carrier");
    let tank_t = uid(&reg, "tank");
    let heavy_tank_t = uid(&reg, "heavy_tank");
    let gunboat_t = uid(&reg, "gunboat");

    // 1. All 18 cases (3 targets x 3 distances x 2 headings) via BOTH coordinate & explicit target!
    let mut verified = 0_u32;
    for target_t in [tank_t, heavy_tank_t, gunboat_t] {
        let target_naval = reg.unit(target_t).unwrap().move_domain == MoveDomain::Naval;
        for dist_px in [80_i64, 100, 120] {
            for facing_away in [false, true] {
                for explicit_target in [false, true] {
                    let mut w = SimWorld::with_world(
                        make_mixed_map(),
                        Arc::clone(&reg),
                        901,
                        2,
                        base_config(901, false),
                    );
                    let base_pos = if target_naval {
                        Vec2Fx::from_ints(12, 24)
                    } else {
                        Vec2Fx::from_ints(22, 24)
                    };
                    let target_pos =
                        base_pos + Vec2Fx::new(Fixed::from_ratio(dist_px, 20), Fixed::ZERO);
                    let carrier = w.spawn_unit(TEAM0, carrier_t, base_pos).unwrap();
                    let target = w.spawn_unit(TEAM0, target_t, target_pos).unwrap();
                    if facing_away {
                        w.unit_mut(carrier).unwrap().heading = AngleFx::HALF_TURN;
                    }
                    let credits_before = w.player_credits(P0);
                    let cmd = if explicit_target {
                        pcmd(PlayerCommand::ReclaimTarget {
                            builders: vec![carrier],
                            target_wreck: None,
                            target_unit: Some(target),
                            queued: false,
                        })
                    } else {
                        pcmd(PlayerCommand::Reclaim {
                            builders: vec![carrier],
                            point: target_pos,
                        })
                    };
                    w.step(&[cmd]);
                    let mut removed_tick = None;
                    for tick in 2..=360 {
                        w.step_tick();
                        if w.unit(target).is_none() {
                            removed_tick = Some(tick);
                            break;
                        }
                    }
                    let tick = removed_tick.unwrap_or_else(|| {
                        panic!(
                            "Carrier failed reclaim: target={} dist={dist_px} away={facing_away} explicit={explicit_target}",
                            slug_of(&reg, target_t)
                        )
                    });
                    if target_t == tank_t && dist_px == 80 && !facing_away {
                        assert_eq!(
                            tick, 140,
                            "aligned 80px Tank reclaim must finish on tick 140"
                        );
                    }
                    let expected_refund = (reg.unit(target_t).unwrap().cost_credits * 80) / 100;
                    assert!(
                        w.player_credits(P0) >= credits_before + expected_refund,
                        "Carrier reclaim must pay 80% reclaim credit refund"
                    );
                }
                verified += 1;
            }
        }
    }
    assert_eq!(verified, 18);

    // 2. Carrier permissions remain independent: NO construction, NO resource gathering, NO wreck salvage!
    {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            902,
            2,
            base_config(902, false),
        );
        let carrier_profile = w.unit_profile(carrier_t).clone();
        // DA-001 / I06: Carrier has `can_reclaim = false` (no deposit gathering or wreck salvage),
        // while its repair tool still permits dismantling friendly live units.
        assert!(!carrier_profile.can_reclaim);
        assert!(!carrier_profile.can_build_structures);
        assert_eq!(carrier_profile.build_power, 0);
        assert_eq!(carrier_profile.can_build.len(), 0);
        assert!(!w.can_gather_resources(carrier_t));
        assert_eq!(w.build_action(carrier_t, uid(&reg, "turret_t1")), None);
        assert_eq!(
            w.build_action(carrier_t, uid(&reg, "interceptor")),
            Some(BuildAction::Produce)
        );

        let carrier = w
            .spawn_unit(TEAM0, carrier_t, Vec2Fx::from_ints(22, 24))
            .unwrap();
        // Cannot build structures.
        let before_units = w.team_unit_count(TEAM0);
        w.step(&[pcmd(PlayerCommand::BuildStructure {
            builders: vec![carrier],
            structure_type: uid(&reg, "turret_t1"),
            tile: TilePos::new(26, 24),
            queued: false,
        })]);
        w.step_ticks(40);
        assert_eq!(w.team_unit_count(TEAM0), before_units);

        // Cannot gather deposits (`credits_crates` / `crystal_mid`).
        let deposit_pos = Vec2Fx::from_ints(26, 24);
        let deposit = w
            .spawn_unit(TEAM0, uid(&reg, "credits_crates"), deposit_pos)
            .unwrap();
        assert!(!w.can_reclaim_unit(w.unit(carrier).unwrap(), w.unit(deposit).unwrap()));
        w.step(&[pcmd(PlayerCommand::ReclaimTarget {
            builders: vec![carrier],
            target_wreck: None,
            target_unit: Some(deposit),
            queued: false,
        })]);
        w.step_ticks(60);
        assert_eq!(w.unit(deposit).unwrap().hp, w.unit(deposit).unwrap().max_hp);

        // Cannot salvage wrecks, AND coordinate click on a Tank near a wreck still reclaims the Tank!
        let doomed = w
            .spawn_unit(TEAM1, heavy_tank_t, Vec2Fx::from_ints(26, 26))
            .unwrap();
        w.step(&[SimCommand::SandboxSetHealth {
            unit: doomed,
            hp: 1,
            shield: None,
        }]);
        // Destroy doomed unit with an allied Heavy Tank to create a real wreck.
        let killer = w
            .spawn_unit(TEAM0, heavy_tank_t, Vec2Fx::from_ints(28, 26))
            .unwrap();
        w.step(&[pcmd(PlayerCommand::AttackTarget {
            units: vec![killer],
            target: doomed,
            queued: false,
        })]);
        for _ in 0..80 {
            w.step_tick();
            if !w.wrecks().is_empty() {
                break;
            }
        }
        let (wreck_id, wreck_credits_before) = w
            .wrecks()
            .iter()
            .next()
            .map(|(id, wr)| (id, wr.remaining_credits))
            .unwrap();
        w.step(&[pcmd(PlayerCommand::ReclaimTarget {
            builders: vec![carrier],
            target_wreck: Some(wreck_id),
            target_unit: None,
            queued: false,
        })]);
        w.step_ticks(60);
        assert_eq!(
            w.wrecks().get(wreck_id).map(|wr| wr.remaining_credits),
            Some(wreck_credits_before),
            "Carrier must not salvage wrecks"
        );

        // Coordinate reclaim on a friendly Tank near the wreck (off the deposit tile) still selects and reclaims the Tank!
        let tank_pos = Vec2Fx::from_ints(26, 22);
        let ally_tank = w.spawn_unit(TEAM0, tank_t, tank_pos).unwrap();
        w.step(&[pcmd(PlayerCommand::Reclaim {
            builders: vec![carrier],
            point: tank_pos,
        })]);
        for _ in 0..200 {
            w.step_tick();
            if w.unit(ally_tank).is_none() {
                break;
            }
        }
        assert!(
            w.unit(ally_tank).is_none(),
            "Carrier coordinate reclaim on friendly Tank near a wreck must reclaim the Tank"
        );
    }
}

#[test]
fn i07_typed_extractor_revert_cancellation_and_controls() {
    let reg = core_registry();
    let ext_t2 = uid(&reg, "extractor_t2");
    let ext_t3 = uid(&reg, "extractor_t3");
    let ext_oc = uid(&reg, "extractor_overclocked");
    let ext_rf = uid(&reg, "extractor_reinforced");
    let lf1 = uid(&reg, "land_factory_t1");
    let lf2 = uid(&reg, "land_factory_t2");

    // 1. Both Overclocked & Reinforced Extractors: CancelWorkAction(Revert) cancels queued revert!
    for (slug, unit_t, expected_refund) in [
        ("extractor_overclocked", ext_oc, 4_000),
        ("extractor_reinforced", ext_rf, 2_000),
    ] {
        // Case A: CancelWorkAction(Revert) cancels cleanly.
        {
            let mut w = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                1_001,
                2,
                base_config(1_001, false),
            );
            let ext = w
                .spawn_unit(TEAM0, unit_t, Vec2Fx::from_ints(34, 24))
                .unwrap();
            w.step(&[pcmd(PlayerCommand::RevertStructure { structure: ext })]);
            assert_eq!(
                w.unit(ext).unwrap().work_queue.len(),
                1,
                "{slug} revert queued"
            );
            w.step_ticks(20);
            w.step(&[pcmd(PlayerCommand::CancelWorkAction {
                factory: ext,
                action: CancelWorkTarget::Revert,
            })]);
            let u = w.unit(ext).unwrap();
            assert!(
                u.work_queue.is_empty(),
                "{slug} CancelWorkAction(Revert) must clear work_queue"
            );
            assert_eq!(u.production_queue.len(), 0);
            assert!(u.upgrade.is_none());
            assert_eq!(u.unit_type, unit_t);
        }

        // Case B: CancelUpgrade control cancels cleanly.
        {
            let mut w = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                1_002,
                2,
                base_config(1_002, false),
            );
            let ext = w
                .spawn_unit(TEAM0, unit_t, Vec2Fx::from_ints(34, 24))
                .unwrap();
            w.step(&[pcmd(PlayerCommand::RevertStructure { structure: ext })]);
            w.step(&[pcmd(PlayerCommand::CancelUpgrade { structure: ext })]);
            assert_eq!(w.unit(ext).unwrap().work_queue.len(), 0);
            assert!(w.unit(ext).unwrap().upgrade.is_none());
        }

        // Case C: CancelWorkAction(Upgrade(extractor_t3)) control cancels cleanly.
        {
            let mut w = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                1_003,
                2,
                base_config(1_003, false),
            );
            let ext = w
                .spawn_unit(TEAM0, unit_t, Vec2Fx::from_ints(34, 24))
                .unwrap();
            w.step(&[pcmd(PlayerCommand::RevertStructure { structure: ext })]);
            w.step(&[pcmd(PlayerCommand::CancelWorkAction {
                factory: ext,
                action: CancelWorkTarget::Upgrade(ext_t3),
            })]);
            assert_eq!(w.unit(ext).unwrap().work_queue.len(), 0);
        }

        // Case D: No-cancel control completes revert to T3 and pays flat refund.
        {
            let mut w = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                1_004,
                2,
                base_config(1_004, false),
            );
            let ext = w
                .spawn_unit(TEAM0, unit_t, Vec2Fx::from_ints(34, 24))
                .unwrap();
            w.step(&[pcmd(PlayerCommand::RevertStructure { structure: ext })]);
            let before_complete = w.player_credits(P0);
            for _ in 0..3_200 {
                w.step_tick();
                if w.unit(ext).unwrap().unit_type == ext_t3 {
                    break;
                }
            }
            assert_eq!(w.unit(ext).unwrap().unit_type, ext_t3);
            assert!(
                w.player_credits(P0) >= before_complete + expected_refund,
                "{slug} completed revert must credit flat refund {expected_refund}"
            );
        }
    }

    // 2. Unrelated queued upgrades (Extractor T2 -> T3, Land Factory T1 -> T2) are NOT touched by Revert cancel!
    for (owner_t, target_t) in [(ext_t2, ext_t3), (lf1, lf2)] {
        let mut w = SimWorld::with_world(
            make_mixed_map(),
            Arc::clone(&reg),
            1_005,
            2,
            base_config(1_005, false),
        );
        let s = w
            .spawn_unit(TEAM0, owner_t, Vec2Fx::from_ints(34, 24))
            .unwrap();
        w.step(&[pcmd(PlayerCommand::UpgradeStructure {
            structure: s,
            target_type: target_t,
        })]);
        assert_eq!(w.unit(s).unwrap().work_queue.len(), 1);
        w.step(&[pcmd(PlayerCommand::CancelWorkAction {
            factory: s,
            action: CancelWorkTarget::Revert,
        })]);
        assert_eq!(
            w.unit(s).unwrap().work_queue.len(),
            1,
            "CancelWorkAction(Revert) must NOT cancel ordinary upgrades"
        );
        assert!(w.unit(s).unwrap().upgrade.is_some());
    }
}

#[test]
fn a02_supply_depot_reclaim_basis_and_four_other_t2_structure_controls() {
    let reg = core_registry();
    let builder_t = uid(&reg, "builder");

    let reclaim_structure =
        |unit_t: UnitTypeId, upgrade_t: Option<UnitTypeId>, naval: bool| -> (i32, i32, i32) {
            let mut w = SimWorld::with_world(
                make_mixed_map(),
                Arc::clone(&reg),
                1_101,
                2,
                base_config(1_101, true),
            );
            let pos = if naval {
                Vec2Fx::from_ints(12, 24)
            } else {
                Vec2Fx::from_ints(32, 24)
            };
            let s = w.spawn_unit(TEAM0, unit_t, pos).unwrap();
            let worker_t = if naval {
                uid(&reg, "builder_ship")
            } else {
                builder_t
            };
            let worker = w
                .spawn_unit(TEAM0, worker_t, pos - Vec2Fx::from_ints(3, 0))
                .unwrap();

            let mut upgrade_debit = 0_i32;
            if let Some(upg_t) = upgrade_t {
                // Verify queued upgrade cancel refunds 100% of upgrade cost first!
                let before_q = w.player_credits(P0);
                w.step(&[pcmd(PlayerCommand::UpgradeStructure {
                    structure: s,
                    target_type: upg_t,
                })]);
                upgrade_debit = before_q - w.player_credits(P0);
                w.step(&[pcmd(PlayerCommand::CancelUpgrade { structure: s })]);
                assert_eq!(
                    w.player_credits(P0),
                    before_q,
                    "queued upgrade cancel must refund 100%"
                );

                // Now actually perform and complete the upgrade!
                w.step(&[pcmd(PlayerCommand::UpgradeStructure {
                    structure: s,
                    target_type: upg_t,
                })]);
                for _ in 0..4_000 {
                    w.step_tick();
                    if w.unit(s).unwrap().unit_type == upg_t {
                        break;
                    }
                }
                assert_eq!(w.unit(s).unwrap().unit_type, upg_t);
            }

            let wreck_val = w
                .unit_profile(w.unit(s).unwrap().unit_type)
                .wreck_credit_value;
            let before_reclaim = w.player_credits(P0);
            w.step(&[pcmd(PlayerCommand::ReclaimTarget {
                builders: vec![worker],
                target_wreck: None,
                target_unit: Some(s),
                queued: false,
            })]);
            for _ in 0..4_500 {
                w.step_tick();
                if w.unit(s).is_none() {
                    break;
                }
            }
            assert!(w.unit(s).is_none(), "structure must be reclaimed");
            let reclaim_payout = w.player_credits(P0) - before_reclaim;
            (upgrade_debit, reclaim_payout, wreck_val)
        };

    // 1. Supply Depot T1 -> reclaim 800; Supply Depot T1 upgraded to T2 -> costs 1,000,
    //    reclaims for 800 (declared_price = 1,000), wreck value preserved at 700!
    let sd1 = uid(&reg, "supply_depot");
    let sd2 = uid(&reg, "supply_depot_t2");
    let (_, sd1_reclaim, sd1_wreck) = reclaim_structure(sd1, None, false);
    assert_eq!(sd1_reclaim, 800);
    assert_eq!(sd1_wreck, 350);

    let (sd2_upg_cost, sd2_reclaim, sd2_wreck) = reclaim_structure(sd1, Some(sd2), false);
    assert_eq!(sd2_upg_cost, 1_000);
    assert_eq!(
        sd2_reclaim, 800,
        "upgraded Supply Depot T2 must reclaim for 800"
    );
    assert_eq!(
        sd2_wreck, 700,
        "Supply Depot T2 wreck value (35% of 2000) must be preserved"
    );

    // 2. All 4 other T2 structure pairs retain their full cumulative reclaim payout after real upgrade!
    let controls = [
        ("land_factory_t1", "land_factory_t2", false, 2_000, 2_160), // (700 + 2000) * 0.8 = 2160
        ("air_factory_t1", "air_factory_t2", false, 1_500, 2_000),   // (1000 + 1500) * 0.8 = 2000
        ("sea_factory_t1", "sea_factory_t2", true, 2_000, 2_400),    // (1000 + 2000) * 0.8 = 2400
        ("laser_defense_t1", "laser_defense_t2", false, 2_000, 2_560), // (1200 + 2000) * 0.8 = 2560
    ];
    for (t1_slug, t2_slug, naval, expected_upg_cost, expected_t2_reclaim) in controls {
        let t1 = uid(&reg, t1_slug);
        let t2 = uid(&reg, t2_slug);
        let (upg_cost, t2_reclaim, _) = reclaim_structure(t1, Some(t2), naval);
        assert_eq!(
            upg_cost, expected_upg_cost,
            "{t1_slug} -> {t2_slug} upgrade cost"
        );
        assert_eq!(
            t2_reclaim, expected_t2_reclaim,
            "{t2_slug} must retain cumulative reclaim payout {expected_t2_reclaim}"
        );
    }
}
