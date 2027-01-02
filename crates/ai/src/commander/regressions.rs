use super::*;
use rw_sim::SimWorld;
use rw_types::{FogMode, MatchConfig, TerrainKind};
use std::path::Path;
use std::sync::OnceLock;

fn core() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .unwrap()
                .registry,
        )
    }))
}

fn world(map: MapData) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(1, "planning");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 30_000;
    SimWorld::with_world(map, core(), cfg.seed, 2, cfg)
}

fn spawn(w: &mut SimWorld, team: u8, slug: &str, x: i32, y: i32) -> UnitId {
    let ty = w.registry().unit_by_code_name(slug).unwrap().id;
    w.spawn_unit(
        TeamId(team),
        ty,
        w.map().tile_to_world_center(TilePos::new(x, y)),
    )
    .unwrap()
}

fn stock(tier: AiDifficulty) -> AiCommander {
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(tier);
    ai.set_stock_tactics(true);
    ai.directive.posture = AiPosture::TimingPush;
    ai
}

fn base(x: i32) -> SimWorld {
    let mut w = world(MapData::flat_industrial(96, 64));
    spawn(&mut w, 0, "command_center", x, 15);
    spawn(&mut w, 0, "land_factory_t1", x - 6, 10);
    spawn(&mut w, 0, "builder", x + 3, 15);
    w.step(&[]);
    w
}

fn structures(cmds: &[SimCommand]) -> Vec<(UnitTypeId, TilePos)> {
    cmds.iter()
        .filter_map(|cmd| match cmd {
            SimCommand::Player {
                command:
                    PlayerCommand::BuildStructure {
                        structure_type,
                        tile,
                        ..
                    },
                ..
            } => Some((*structure_type, *tile)),
            _ => None,
        })
        .collect()
}

#[test]
fn stock_checks_construction_only_after_accumulated_service() {
    let w = base(17);
    let mut ai = stock(AiDifficulty::Impossible);
    ai.directive.posture = AiPosture::CounterAir;
    let mut snap = w.snapshot();
    let early = ai.run_economy_loop_with_map(&snap, w.registry(), &[], Some(w.map()));
    assert!(structures(&early).is_empty(), "{early:?}");
    snap.tick = Tick(55);
    let due = ai.run_economy_loop_with_map(&snap, w.registry(), &[], Some(w.map()));
    assert!(!structures(&due).is_empty(), "{due:?}");
}

#[test]
fn stock_aa_limit_counts_upgrades_at_the_active_base() {
    // P2AH-027: Classic stock AI allows 4 AA turrets on `Impossible`, 3 on other tiers.
    for (tier, cap) in [(AiDifficulty::Medium, 3), (AiDifficulty::Impossible, 4)] {
        for (count, remote) in [(2, false), (3, false), (4, false), (3, true)] {
            let mut w = base(17);
            if remote {
                spawn(&mut w, 0, "extractor_t1", 65, 16);
            }
            for i in 0..count {
                let slug = match i {
                    0 => "aa_turret_t2",
                    1 => "aa_turret_t3",
                    2 => "flak_turret",
                    _ => "aa_turret_t1",
                };
                spawn(&mut w, 0, slug, (if remote { 60 } else { 10 }) + i * 3, 21);
            }
            let aa = w.registry().unit_by_code_name("aa_turret_t1").unwrap().id;
            let mut ai = stock(tier);
            ai.directive.posture = AiPosture::CounterAir;
            let mut snap = w.snapshot();
            snap.tick = Tick(55);
            let cmds = ai.run_economy_loop_with_map(&snap, w.registry(), &[], Some(w.map()));

            assert_eq!(
                structures(&cmds).iter().any(|(ty, _)| *ty == aa),
                remote || usize::try_from(count).unwrap() < cap,
                "{tier:?} {count} {cmds:?}"
            );
        }
    }
}

#[test]
fn native_construction_records_the_anchor_across_zone_boundaries() {
    for x in [17, 22] {
        let mut w = base(x);
        spawn(&mut w, 0, "builder", x + 4, 18);
        let mut ai =
            AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Impossible);
        ai.directive.posture = AiPosture::CounterAir;
        let snap = w.snapshot();
        let cmds = ai.run_economy_loop_with_map(&snap, w.registry(), &[], Some(w.map()));
        assert_eq!(structures(&cmds).len(), 1);
        let key = zone_bucket(TilePos::new(x, 15));
        assert_eq!(
            ai.last_zone_build_tick.get(&key),
            Some(&snap.tick),
            "{cmds:?}"
        );
        let mut saved = stock(AiDifficulty::VeryEasy);
        saved
            .restore_from_state_bytes(&ai.to_state_bytes().unwrap())
            .unwrap();
        let interval = saved.difficulty().zone_build_cooldown_ticks();
        assert!(zone_cooling(
            &saved.last_zone_build_tick,
            key,
            snap.tick.advancing(interval - 1),
            interval
        ));
        assert!(!zone_cooling(
            &saved.last_zone_build_tick,
            key,
            snap.tick.advancing(interval),
            interval
        ));
    }
}

#[test]
fn quiet_stock_base_reserves_reachable_defenders() {
    for count in [3, 6, 7, 8, 9] {
        let mut w = base(17);
        for i in 0..count {
            spawn(&mut w, 0, "tank", 17 + i, 20);
        }
        let mut snap = w.snapshot();
        snap.tick = Tick(5000);
        let mut ai = stock(AiDifficulty::Medium);
        let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
        assert_eq!(
            ai.stock.defenders.len(),
            usize::try_from(count).unwrap().min(8)
        );
        // P2AH-065: Only allocate a new assault group & increment `attack_wave_count` when at
        // least one surplus combat recruit exists beyond home `defenders`.
        assert_eq!(ai.attack_wave_count, u32::from(count > 8));
        assert!(
            !cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::AttackMove { .. },
                    ..
                }
            )),
            "{count} {cmds:?}"
        );
    }
}

#[test]
fn rear_mount_blink_is_in_range_after_snapping() {
    let mut w = world(MapData::flat_industrial(96, 64));
    let spider = spawn(&mut w, 0, "modular_spider", 20, 20);
    let mut snap = w.snapshot();
    let u = snap.units.iter_mut().find(|u| u.id == spider).unwrap();
    u.modular_slots[4].kind = ModularSlotKind::Blink;
    u.heading = rw_types::AngleFx::ZERO;
    let u = &snap.units[0];
    let perception = TeamPerception::from_snapshot(&snap, TeamId(0), w.registry(), None);
    let catalog = RegistryCatalog::from_registry(w.registry());
    let origin = u.pos + rw_sim::specs::modular_spider_attachment_offset(4);
    let ab = w
        .unit_abilities(u.unit_type)
        .find(|ab| ab.effect_kind() == rw_types::AbilityEffect::Blink)
        .unwrap();
    let pt = choose_tactical_blink_target(
        u,
        u.pos + Vec2Fx::from_ints(35, 0),
        &snap,
        Some(w.map()),
        &perception,
        &catalog,
        ab,
        None,
    )
    .unwrap();
    assert!(
        origin.distance(pt) <= Fixed::from_int(35),
        "{origin:?} {pt:?}"
    );
}

#[test]
fn fractional_factory_candidate() {
    let mut w = base(17);
    spawn(&mut w, 0, "land_factory_t1", 23, 9);
    w.set_player_income_multiplier(PlayerId(0), 125);
    for _ in 0..40 {
        w.step(&[]);
    }
    let pid = PlayerId(0);
    w.add_player_credits(pid, 15_000 - w.player_credits(pid));
    assert_eq!(w.player_credits(pid), 15_000);
    assert!(
        w.player_credit_bits(pid) > 15_000_f64.to_bits(),
        "{:?}",
        f64::from_bits(w.player_credit_bits(pid))
    );
    let snap = w.snapshot();
    assert_eq!(snap.players[0].credits, 15_000);
    assert!(has_fraction(w.player_credit_bits(pid)));
    let mut snap = snap;
    snap.tick = Tick(52);
    let exp = w
        .registry()
        .unit_by_code_name("experimental_factory")
        .unwrap()
        .id;
    let mut ai = stock(AiDifficulty::Impossible);
    let mut balance = w.player_credits(pid);
    let cmds = ai.plan_economy(
        &snap,
        w.registry(),
        &[],
        Some(w.map()),
        Some(&w),
        &mut balance,
    );
    assert!(
        structures(&cmds).iter().any(|&(ty, _)| ty == exp),
        "{cmds:?}"
    );
    w.set_player_credits(pid, 15_000);
    assert!(!has_fraction(w.player_credit_bits(pid)));
    let mut ai = stock(AiDifficulty::Impossible);
    let mut balance = w.player_credits(pid);
    let cmds = ai.plan_economy(
        &snap,
        w.registry(),
        &[],
        Some(w.map()),
        Some(&w),
        &mut balance,
    );
    assert!(!structures(&cmds).iter().any(|&(ty, _)| ty == exp));
}

#[test]
fn neutral_sites_and_cloak_edges_never_enter_target_memory() {
    let mut w = base(17);
    let enemy = spawn(&mut w, 1, "tank", 21, 18);
    let hidden = spawn(&mut w, 1, "spy_drone", 19, 14);
    let mut snap = w.snapshot();
    snap.elevation_tactics = true;
    snap.units
        .iter_mut()
        .find(|u| u.id == hidden)
        .unwrap()
        .is_stealth = true;
    let mut mem = IntelMemory::new();
    for name in ["crystal_mid", "credits_crates"] {
        let mut site = snap.units[0].clone();
        site.id = UnitId::new(120, 1);
        site.team = rw_sim::world::NEUTRAL_TEAM;
        site.owner = rw_sim::world::NEUTRAL_OWNER;
        site.unit_type = w.registry().unit_by_code_name(name).unwrap().id;
        snap.units.push(site);
        let view = TeamPerception::from_snapshot(&snap, TeamId(0), w.registry(), Some(&mut mem));
        assert_eq!(
            view.visible_enemies
                .iter()
                .map(|e| e.id)
                .collect::<Vec<_>>(),
            [enemy]
        );
        assert_eq!(mem.len(), 1);
        snap.fog[0].reveal_all = false;
        snap.fog[0].radar.fill(u64::MAX);
        snap.fog[0].visible.fill(0);
        let radar = TeamPerception::from_snapshot(&snap, TeamId(0), w.registry(), Some(&mut mem));
        assert_eq!(radar.radar_blips.len(), 1);
        assert_eq!(radar.remembered_enemies[0].unit_id, enemy);
        snap.fog[0].reveal_all = true;
        snap.units.pop();
    }
    snap.fog[0].stealth_detect.fill(u64::MAX);
    let seen = TeamPerception::from_snapshot(&snap, TeamId(0), w.registry(), Some(&mut mem));
    assert!(seen.visible_enemies.iter().any(|u| u.id == hidden));
    snap.fog[0].stealth_detect.fill(0);
    let _ = TeamPerception::from_snapshot(&snap, TeamId(0), w.registry(), Some(&mut mem));
    assert!(!mem.contacts().any(|e| e.unit_id == hidden));
}

fn menu(only: &str, cost: i32) -> BakedRegistry {
    let mut reg = (*core()).clone();
    let id = reg.unit_by_code_name(only).unwrap().id;
    let fac = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    for u in &mut reg.units {
        if u.id == id {
            u.cost_credits = cost;
        }
        if u.id == fac {
            u.traits.can_produce = vec![id];
        }
    }
    BakedRegistry::bake(reg.mods, reg.units, reg.weapons, reg.abilities).unwrap()
}

#[test]
fn warm_catalog_tracks_replaced_and_restored_recipes_in_all_tiers() {
    let w = base(17);
    let mut snap = w.snapshot();
    let tank = menu("tank", 300);
    let artillery = menu("artillery", 300);
    for tier in AiDifficulty::ALL {
        let mut ai = stock(tier);
        for (reg, name) in [(&tank, "tank"), (&artillery, "artillery"), (&tank, "tank")] {
            snap.tick = snap.tick.advancing(3000);
            let cmds = ai.run_economy_loop_with_map(&snap, reg, &[], Some(w.map()));
            let expected = reg.unit_by_code_name(name).unwrap().id;
            assert!(cmds.iter().any(|c|matches!(c,SimCommand::Player{command:PlayerCommand::QueueProduction{factory,unit_type,..},..} if *factory==snap.units[1].id && *unit_type==expected)),"{tier:?} {name} {cmds:?}");
        }
    }
}

#[test]
fn price_never_promotes_a_declared_tier() {
    for price in [1199, 1200, 3999, 4000, 10_000, 20_000] {
        let reg = menu("tank", price);
        let catalog = RegistryCatalog::from_registry(&reg);
        for proto in &reg.units {
            let e = catalog.get(proto.id).unwrap();
            assert_eq!(
                e.tech_tier,
                UnitSimProfile::derive_from_proto_in_registry(proto, &reg).tech_tier,
                "{}",
                e.code_name
            );
        }
        let tank = catalog.by_code_name("core:tank").unwrap();
        assert!(!tank.is_experimental);
        let w = base(17);
        let mut ai =
            AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryEasy);
        let cmds = ai.run_economy_loop_with_map(&w.snapshot(), &reg, &[], Some(w.map()));
        assert!(cmds.iter().any(|c|matches!(c,SimCommand::Player{command:PlayerCommand::QueueProduction{unit_type,..},..} if *unit_type==tank.id)),"{price} {cmds:?}");
    }
}

#[test]
fn assist_uses_the_underpass_and_respects_solid_banks() {
    for barrier in [
        TerrainKind::Bridge,
        TerrainKind::IndustrialFloor,
        TerrainKind::DeepWater,
    ] {
        let mut map = MapData::new(64, 40, TerrainKind::DeepWater);
        for y in 0..40 {
            for x in 30..33 {
                map.set_tile(TilePos::new(x, y), barrier);
            }
        }
        let mut w = world(map);
        let id = spawn(&mut w, 0, "gunboat", 22, 20);
        spawn(&mut w, 0, "gunboat", 42, 20);
        let mut assist = crate::MicroAssist::new(TeamId(0), true);
        let mut snap = w.snapshot();
        assist.observe_damage_tick(&snap);
        snap.units.iter_mut().find(|u| u.id == id).unwrap().hp = 10;
        snap.tick = snap.tick.advancing(1);
        let acts = assist.evaluate_with_map(
            &snap,
            w.registry(),
            None,
            &std::collections::BTreeSet::new(),
            Some(w.map()),
        );
        assert_eq!(
            acts.len(),
            usize::from(barrier != TerrainKind::IndustrialFloor),
            "{barrier:?}"
        );
    }
}

fn has_cast(c: &SimCommand) -> bool {
    matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::UseAbility { .. },
            ..
        }
    )
}

#[test]
fn pods_use_one_owner_budget_and_retry_unaccepted_requests() {
    let mut w = world(MapData::flat_industrial(80, 64));
    for y in [20, 22, 24, 26] {
        spawn(&mut w, 0, "nautilus", 20, y);
    }
    spawn(&mut w, 1, "tank", 29, 20);
    w.step(&[]);
    // P2AH-020 / P2AH-056: Derive pod & anti-nuke costs dynamically from the loaded registry
    // rather than relying on the removed hardcoded `$16,000` credit floor!
    let naut_ty = w.registry().unit_by_code_name("nautilus").unwrap().id;
    let pod_cost = w
        .unit_abilities(naut_ty)
        .find(|ab| ab.effect_kind() == rw_types::AbilityEffect::SpawnPods)
        .unwrap()
        .energy_cost;
    let anti_cost = rw_sim::UnitSimProfile::derive_from_proto_in_registry(
        w.registry().unit(naut_ty).unwrap(),
        w.registry(),
    )
    .anti_nuke_spec
    .unwrap()
    .interceptor_cost;

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut snap = w.snapshot();
    snap.players[0].credits = 0;
    snap.teams[0].credits = 30_000;
    let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    assert!(!cmds.iter().any(has_cast));
    assert_eq!(ai.export_state().ability_cooldowns.len(), 0);

    // Loop 1 ordnance spend deducts from the same owner budget passed into Loop 2.
    w.set_player_credits(PlayerId(0), anti_cost);
    let mut armed = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let queued = armed.tick_with_world(&w.snapshot(), &w, &[], true);
    assert!(queued.iter().any(|c| matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::QueueAntiNuke { .. },
            ..
        }
    )));
    assert!(!queued.iter().any(has_cast));

    // With exactly `pod_cost` available, only 1 of the 4 Nautiluses may cast.
    w.set_player_credits(PlayerId(0), pod_cost);
    ai.set_nukes_enabled(false);
    let cmds = ai.tick_with_world(&w.snapshot(), &w, &[], true);
    assert_eq!(cmds.iter().filter(|c| has_cast(c)).count(), 1, "{cmds:?}");
    assert_eq!(ai.export_state().ability_cooldowns.len(), 0);
    // Simulate another buyer taking the funds before the request executes.
    w.set_player_credits(PlayerId(0), 0);
    assert_eq!(w.step(&cmds).abilities.len(), 0);
    w.set_player_credits(PlayerId(0), pod_cost);
    let retry = ai.tick_with_world(&w.snapshot(), &w, &[], true);
    assert_eq!(w.step(&retry).abilities.len(), 1);
    assert_eq!(w.player_credits(PlayerId(0)), 0);
    ai.tick_with_world(&w.snapshot(), &w, &[], true);
    assert_eq!(ai.export_state().ability_cooldowns.len(), 1);
}

#[test]
fn dive_requires_water_and_excludes_pending_and_submerged_pods() {
    for ground in [
        TerrainKind::IndustrialFloor,
        TerrainKind::ShallowWater,
        TerrainKind::DeepWater,
        TerrainKind::Bridge,
    ] {
        let mut map = MapData::new(80, 64, TerrainKind::DeepWater);
        for y in 12..38 {
            map.set_tile(TilePos::new(20, y), ground);
        }
        let mut w = world(map);
        let naut = spawn(&mut w, 0, "nautilus", 20, 20);
        spawn(&mut w, 1, "battleship", 29, 20);
        w.step(&[]);
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        let cmds = ai.tick_with_world(&w.snapshot(), &w, &[], true);
        let wet = ground != TerrainKind::IndustrialFloor;
        assert_eq!(
            cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::SetSubmerged {
                        submerged: true,
                        ..
                    },
                    ..
                }
            )),
            wet,
            "{ground:?} {cmds:?}"
        );
        if wet {
            assert!(!cmds.iter().any(has_cast));
            w.step(&cmds);
            assert!(w.unit(naut).unwrap().submerge_target);
            for _ in 0..165 {
                if ai.is_due_at(w.tick()) {
                    let cmds = ai.tick_with_world(&w.snapshot(), &w, &[], false);
                    assert!(!cmds.iter().any(has_cast), "{ground:?} {cmds:?}");
                }
                w.step(&[]);
            }
            assert!(w.unit(naut).unwrap().is_submerged);
        }
    }
}

#[test]
fn dune_arena_forces_make_contact() {
    for (tier, stock_mode, seed) in [
        (AiDifficulty::Hard, true, 44_437),
        (AiDifficulty::Hard, true, 453),
        (AiDifficulty::Medium, false, 881),
    ] {
        check_fleet_contact(tier, stock_mode, seed);
    }
}
fn check_fleet_contact(tier: AiDifficulty, stock_mode: bool, seed: u64) {
    let map = rw_sim::tmx::load_tmx_map(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps/dune_arena.tmx"),
    )
    .unwrap()
    .map;
    let mut cfg = MatchConfig::default_skirmish(seed, "dune_arena");
    cfg.set_fog_mode(FogMode::Los);
    cfg.starting_credits = 4000;
    let mut ais = Vec::new();
    for p in &mut cfg.players {
        p.control = rw_types::PlayerControl::Ai;
        cfg.player_income_multiplier_pct
            .insert(p.id.0, tier.income_multiplier_pct());
        let mut ai = AiCommander::new(p.team, p.id).with_difficulty(tier);
        ai.set_stock_tactics(stock_mode);
        ais.push(ai);
    }
    let mut w = SimWorld::with_world(map, core(), cfg.seed, 2, cfg);
    w.spawn_match_starting_units().unwrap();
    for _ in 0..24_000 {
        let mut cmds = Vec::new();
        if ais.iter().any(|ai| ai.is_due_at(w.tick())) {
            let snap = w.snapshot();
            for ai in &mut ais {
                if ai.is_due_at(w.tick()) {
                    cmds.extend(ai.tick_with_world(&snap, &w, &w.map().resource_nodes, false));
                }
            }
        }
        if !w.step(&cmds).shots.is_empty() {
            return;
        }
    }
    panic!(
        "{tier:?} {stock_mode} {seed} no shots in 24,000 ticks, groups {:?}",
        ais[0].stock
    );
}

#[test]
fn landing_craft_unload_only_across_a_traversable_route() {
    for blocked in [true, false] {
        let mut map = MapData::new(50, 32, TerrainKind::DeepWater);
        for y in 0..32 {
            for x in (4..=14).chain(32..=42) {
                map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
            }
            if blocked {
                map.set_tile(TilePos::new(25, y), TerrainKind::MegastructureCliff);
            }
        }
        let mut w = world(map);
        spawn(&mut w, 0, "command_center", 7, 15);
        let craft = spawn(&mut w, 0, "landing_craft", 11, 15);
        let tank = spawn(&mut w, 0, "tank", 12, 15);
        spawn(&mut w, 1, "extractor_t1", 37, 15);
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        let mut boarded = false;
        let mut delivered = false;
        for _ in 0..3000 {
            let mut cmds = Vec::new();
            if ai.is_due_at(w.tick()) {
                let snap = w.snapshot();
                cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
                if cmds.iter().any(|c| {
                    matches!(
                        c,
                        SimCommand::Player {
                            command: PlayerCommand::UnloadTransport { .. },
                            ..
                        }
                    )
                }) {
                    assert!(w.unit(craft).unwrap().pos.x >= Fixed::from_int(32));
                }
            }
            w.step(&cmds);
            let u = w.unit(tank).unwrap();
            if u.transported_by.is_some() {
                boarded = true;
            } else if boarded {
                assert!(u.pos.x >= Fixed::from_int(32), "{:?}", u.pos);
                delivered = true;
                break;
            }
        }
        assert_eq!(boarded, !blocked);
        assert_eq!(delivered, !blocked);
    }
}

#[test]
fn deterministic_picker_uses_known_local_and_distant_pools_at_service() {
    for node in [TilePos::new(28, 30), TilePos::new(98, 87)] {
        let mut map = MapData::flat_industrial(128, 112);
        map.set_tile(node, TerrainKind::ResourceNode);
        let mut w = world(map);
        spawn(&mut w, 0, "command_center", 32, 33);
        spawn(&mut w, 0, "builder", 35, 36);
        let mut snap = w.snapshot();
        snap.tick = Tick(52);
        let extractor = w.registry().unit_by_code_name("extractor_t1").unwrap().id;
        for tier in AiDifficulty::ALL {
            let mut ai = stock(tier);
            let cmds = ai.run_economy_loop_with_map(&snap, w.registry(), &[node], Some(w.map()));
            assert!(
                structures(&cmds).contains(&(extractor, node)),
                "{tier:?} {cmds:?}"
            );
            let repeat = ai.run_economy_loop_with_map(&snap, w.registry(), &[node], Some(w.map()));
            assert_eq!(structures(&repeat).len(), 0);
        }
    }
}

fn sea_front() -> SimWorld {
    let mut map = MapData::flat_industrial(100, 70);
    for y in 30..70 {
        for x in (0..=45).chain(52..100) {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = world(map);
    spawn(&mut w, 0, "command_center", 10, 15);
    w
}

fn attacking(cmds: &[SimCommand], id: UnitId) -> Option<Vec2Fx> {
    cmds.iter().find_map(|c| match c {
        SimCommand::Player {
            command:
                PlayerCommand::AttackMove {
                    units, destination, ..
                },
            ..
        } if units.contains(&id) => Some(*destination),
        _ => None,
    })
}

#[test]
fn naval_cohorts_require_connected_recruits_and_a_reachable_firing_tile() {
    let mut w = sea_front();
    let mut ships = Vec::new();
    for x in [10, 12, 14, 16, 55] {
        ships.push(spawn(&mut w, 0, "gunboat", x, 39));
    }
    spawn(&mut w, 1, "gunboat", 78, 43);
    spawn(&mut w, 1, "command_center", 40, 5);
    let mut ai = stock(AiDifficulty::Medium);
    let mut snap = w.snapshot();
    for tick in [5000, 6100] {
        snap.tick = Tick(tick);
        let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
        assert!(
            ships.iter().all(|&id| attacking(&cmds, id).is_none()),
            "{cmds:?}"
        );
        assert!(ai.stock.assaults.iter().all(|g| !g.launched));
    }
    spawn(&mut w, 0, "gunboat", 18, 39);
    snap = w.snapshot();
    for tick in [6200, 7200] {
        snap.tick = Tick(tick);
        let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
        assert!(
            ships.iter().all(|&id| attacking(&cmds, id).is_none()),
            "{cmds:?}"
        );
    }
    assert!(ai.stock.assaults.iter().any(|g| g.launched));
    assert_eq!(ai.attack_wave_count, 0);
    let target = spawn(&mut w, 1, "tank", 39, 28);
    snap = w.snapshot();
    snap.tick = Tick(7300);
    let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    let pt = attacking(&cmds, ships[0]).unwrap();
    assert_eq!(
        w.map().tile_at(TilePos::from_world(pt, snap.tile_size)),
        Some(TerrainKind::DeepWater)
    );
    // P2AH-045: Firing point must lie within gunboat weapon reach (preferring standoff over
    // point-blank coastal range).
    let gunboat_proto = w.registry().unit_by_code_name("gunboat").unwrap();
    let max_reach = gunboat_proto
        .weapons
        .iter()
        .filter_map(|&wid| w.registry().weapon(wid))
        .map(|wp| {
            let prof = rw_sim::WeaponSimProfile::derive_from_proto(wp);
            wp.reach_from_center(
                prof.effective_range,
                w.registry().unit_by_code_name("tank").unwrap().radius,
            )
        })
        .max()
        .unwrap();
    assert!(
        pt.distance(w.unit(target).unwrap().pos) <= max_reach,
        "firing point {pt:?} must be within weapon reach {max_reach:?} of target"
    );
    assert!(attacking(&cmds, ships[4]).is_none());
    assert_eq!(ai.attack_wave_count, 0);
}

#[test]
fn stock_land_release_is_independent_of_a_lone_ship_and_survives_restore() {
    let mut w = sea_front();
    let boat = spawn(&mut w, 0, "gunboat", 10, 39);
    let soldiers: Vec<_> = (0..11)
        .map(|i| spawn(&mut w, 0, "tank", 8 + i, 20))
        .collect();
    spawn(&mut w, 1, "tank", 42, 28);
    let mut ai = stock(AiDifficulty::Medium);
    let mut snap = w.snapshot();
    snap.tick = Tick(5000);
    ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    assert_eq!(ai.stock.defenders, soldiers[..8]);
    assert_eq!(ai.attack_wave_count, 1);
    let mut restored = stock(AiDifficulty::Medium);
    restored
        .restore_from_state_bytes(&ai.to_state_bytes().unwrap())
        .unwrap();
    for tick in [5999, 6000, 6500] {
        snap.tick = Tick(tick);
        let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
        assert_eq!(
            cmds,
            restored.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()))
        );
        assert_eq!(ai.export_state(), restored.export_state());
        assert_eq!(
            attacking(&cmds, soldiers[10]).is_some(),
            tick >= 6000,
            "{tick} {cmds:?}"
        );
        assert!(attacking(&cmds, boat).is_none());
        assert_eq!(ai.attack_wave_count, 1);
    }
    snap.units.retain(|u| u.id != soldiers[10]);
    snap.tick = Tick(7100);
    ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    assert_eq!(ai.attack_wave_count, 2);
    assert!(ai.stock.assaults.iter().all(|g| !g.launched));
}

#[test]
fn mounted_blink_requires_completion_and_starts_an_accepted_cast() {
    for slot_index in [0, 4] {
        let mut w = world(MapData::flat_industrial(96, 64));
        let spider = spawn(&mut w, 0, "modular_spider", 20, 20);
        let ty = w.unit(spider).unwrap().unit_type;
        let mut ab = w
            .unit_abilities(ty)
            .find(|a| a.effect_kind() == rw_types::AbilityEffect::Blink)
            .unwrap()
            .clone();
        let catalog = RegistryCatalog::from_registry(w.registry());
        let pick = |w: &SimWorld, ab: &rw_types::AbilityProto| {
            let snap = w.snapshot();
            let unit = &snap.units[0];
            let perception = TeamPerception::from_snapshot(&snap, TeamId(0), w.registry(), None);
            choose_tactical_blink_target(
                unit,
                unit.pos + Vec2Fx::from_ints(35, 0),
                &snap,
                Some(w.map()),
                &perception,
                &catalog,
                ab,
                Some(w),
            )
        };
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index,
                action: rw_types::ModularSlotAction::Install(ModularSlotKind::Blink),
            },
        }]);
        assert_eq!(pick(&w, &ab), None);
        w.step_ticks(u64::from(ModularSlotKind::SELF_BUILD_TICKS) + 1);
        assert!(w.unit(spider).unwrap().modular_has_blink);
        let initial = pick(&w, &ab).unwrap();
        assert!(w.can_activate_ability(spider, &ab, Some(initial), false));
        spawn(
            &mut w,
            0,
            "turret_t1",
            initial.x.to_int_floor(),
            initial.y.to_int_floor(),
        );
        let dest = pick(&w, &ab).unwrap();
        assert_ne!(initial, dest);
        let events = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: ab.id,
                target_point: Some(dest),
                target_unit: None,
            },
        }]);
        assert_eq!(events.abilities.len(), 1);
        assert!(w.unit(spider).unwrap().blink_cast_ticks > 0);
        w.step_ticks(210);
        assert_eq!(w.unit(spider).unwrap().pos, dest);
        assert!(
            w.unit(spider)
                .unwrap()
                .ability_cooldowns
                .iter()
                .any(|&t| t > 0)
        );
        // P2AH-020: While the only Blink socket is on 30s cooldown, `blink_origins` filters it
        // out so `choose_tactical_blink_target` returns `None` instead of clamping to an unusable socket!
        ab.range = Fixed::from_int(13);
        assert_eq!(pick(&w, &ab), None);
        // Once the 30s socket cooldown expires, short-range origin selection works cleanly.
        w.step_ticks(1_850);
        let short = pick(&w, &ab).unwrap();
        assert!(
            w.unit(spider)
                .unwrap()
                .ability_origins(rw_types::AbilityEffect::Blink, 6)
                .any(|origin| origin.distance(short) <= ab.range)
        );
    }
}

#[test]
fn stalled_survey_chooses_new_water_and_preserves_the_detour_on_restore() {
    let mut w = sea_front();
    let lead = spawn(&mut w, 0, "gunboat", 12, 34);
    for x in [14, 16, 18, 20] {
        spawn(&mut w, 0, "gunboat", x, 34);
    }
    let mut snap = w.snapshot();
    snap.fog[0].reveal_all = false;
    snap.fog[0].explored.fill(0);
    let mut ai = stock(AiDifficulty::Hard);
    snap.tick = Tick(5000);
    ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    snap.tick = Tick(6000);
    let first = attacking(
        &ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map())),
        lead,
    )
    .unwrap();
    snap.tick = Tick(6600);
    let second = attacking(
        &ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map())),
        lead,
    )
    .unwrap();
    assert!(first.distance(second) > Fixed::from_int(4));
    let mut restored = stock(AiDifficulty::Hard);
    restored
        .restore_from_state_bytes(&ai.to_state_bytes().unwrap())
        .unwrap();
    snap.tick = Tick(6700);
    assert_eq!(
        attacking(
            &restored.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map())),
            lead
        ),
        Some(second)
    );
}

#[test]
fn defense_cohort_handles_a_raid_and_excludes_isolated_reinforcements() {
    let mut map = MapData::flat_industrial(96, 64);
    for y in 0..64 {
        map.set_tile(TilePos::new(40, y), TerrainKind::DeepWater);
    }
    let mut w = world(map);
    spawn(&mut w, 0, "command_center", 15, 15);
    let isolated = spawn(&mut w, 0, "tank", 55, 15);
    let defenders: Vec<_> = (0..7)
        .map(|i| spawn(&mut w, 0, "tank", 10 + i, 20))
        .collect();
    let mut ai = stock(AiDifficulty::Hard);
    let mut snap = w.snapshot();
    snap.tick = Tick(5000);
    ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    assert_eq!(ai.stock.defenders, defenders);
    assert!(!ai.stock.defenders.contains(&isolated));
    let raid = spawn(&mut w, 1, "tank", 22, 20);
    snap = w.snapshot();
    snap.tick = Tick(5200);
    let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    assert_eq!(
        attacking(&cmds, defenders[0]),
        Some(w.unit(raid).unwrap().pos)
    );
    snap.units.retain(|u| u.id != raid);
    snap.tick = Tick(5400);
    let cmds = ai.run_tactics_loop_with_map(&snap, w.registry(), Some(w.map()));
    assert_eq!(attacking(&cmds, defenders[0]), None);
    assert_eq!(ai.stock.defenders, defenders);
}

#[test]
fn volcano_crater_loaded_craft_keeps_cargo_when_the_objective_is_cut_off() {
    let map = rw_sim::tmx::load_tmx_map(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps/volcano_crater.tmx"),
    )
    .unwrap()
    .map;
    let mut w = world(map);
    let craft = spawn(&mut w, 0, "landing_craft", 68, 6);
    let tank = spawn(&mut w, 0, "tank", 68, 6);
    spawn(&mut w, 1, "tank", 75, 75);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: craft,
            passengers: vec![tank],
        },
    }]);
    w.step_ticks(60);
    assert_eq!(w.unit(tank).unwrap().transported_by, Some(craft));
    let mut ai = stock(AiDifficulty::Hard);
    for _ in 0..8 {
        let cmds = ai.run_tactics_loop_with_map(&w.snapshot(), w.registry(), Some(w.map()));
        assert!(
            !cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::UnloadTransport { .. },
                    ..
                }
            )),
            "{cmds:?}"
        );
        w.step(&cmds);
        w.step_ticks(72);
        assert_eq!(w.unit(tank).unwrap().transported_by, Some(craft));
    }
}

#[test]
fn detector_fringe_and_neutral_sites_do_not_change_orders() {
    let mut defs = (*core()).clone();
    let drone = defs.unit_by_code_name("spy_drone").unwrap().id;
    defs.units
        .iter_mut()
        .find(|u| u.id == drone)
        .unwrap()
        .traits
        .is_stealth = Some(true);
    let registry =
        Arc::new(BakedRegistry::bake(defs.mods, defs.units, defs.weapons, defs.abilities).unwrap());
    for mode in [FogMode::None, FogMode::Regular, FogMode::Los] {
        let mut cfg = MatchConfig::default_skirmish(1, "fringe");
        cfg.set_fog_mode(mode);
        cfg.elevation_tactics = true;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(72, 72),
            Arc::clone(&registry),
            cfg.seed,
            2,
            cfg,
        );
        spawn(&mut w, 0, "command_center", 30, 30);
        for x in 24..32 {
            spawn(&mut w, 0, "tank", x, 25);
        }
        let mut excluded = vec![
            spawn(&mut w, 1, "crystal_mid", 30, 24),
            spawn(&mut w, 1, "credits_crates", 29, 24),
        ];
        for &id in &excluded {
            assert_eq!(w.unit(id).unwrap().team, rw_sim::world::NEUTRAL_TEAM);
        }
        for sign in [-1, 1] {
            let offset = Vec2Fx::new(
                Fixed::from_ratio(211 * sign, 20),
                Fixed::from_ratio(111 * sign, 20),
            );
            let pos = TilePos::new(30, 30).to_world_center(Fixed::ONE) + offset;
            excluded.push(w.spawn_unit(TeamId(1), drone, pos).unwrap());
        }
        let seen = spawn(&mut w, 1, "spy_drone", 38, 35);
        w.step(&[]);
        for &id in &excluded[2..] {
            assert_eq!(
                w.unit_visibility(TeamId(0), id),
                rw_sim::UnitVisibility::Hidden
            );
        }
        assert_eq!(
            w.unit_visibility(TeamId(0), seen),
            rw_sim::UnitVisibility::Visible
        );
        let snap = w.snapshot();
        let mut control = snap.clone();
        control.units.retain(|u| !excluded.contains(&u.id));
        let view = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
        assert_eq!(
            view.visible_enemies
                .iter()
                .map(|u| u.id)
                .collect::<Vec<_>>(),
            [seen]
        );
        for stock_mode in [false, true] {
            let orders = |snapshot: &WorldRenderSnapshot| {
                let mut ai = stock(AiDifficulty::Hard);
                ai.set_stock_tactics(stock_mode);
                ai.tick_with_world(snapshot, &w, &[], true)
            };
            assert_eq!(orders(&snap), orders(&control), "{mode:?} {stock_mode}");
        }
    }
}

#[test]
fn unplaced_build_blueprint_reserves_credits_and_planned_structure_slots() {
    // Part A: An en-route unplaced BuildBlueprint has not yet debited credits in SimWorld.
    // The next economy tick must reserve its unpaid cost so upgrades/production cannot starve
    // the arriving builder into a low-credit blueprint timeout.
    {
        let mut map = MapData::flat_industrial(64, 64);
        let node_tile = TilePos::new(34, 15);
        map.resource_nodes.push(node_tile);
        let mut cfg = MatchConfig::default_skirmish(7, "blueprint_reserve");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 1_800;
        let mut w = SimWorld::with_world(map, core(), cfg.seed, 2, cfg);
        spawn(&mut w, 0, "command_center", 15, 15);
        spawn(&mut w, 0, "extractor_t1", 12, 15);
        spawn(&mut w, 0, "land_factory_t1", 15, 11);
        for dx in 0..6 {
            spawn(&mut w, 0, "tank", 12 + dx, 20);
        }
        let b1 = spawn(&mut w, 0, "builder", 18, 15);
        w.step(&[]);

        let ext_ty = w.registry().unit_by_code_name("extractor_t1").unwrap().id;
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        ai.directive.posture = AiPosture::Boom;
        let cmds1 = vec![SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![b1],
                structure_type: ext_ty,
                tile: node_tile,
                queued: false,
            },
        }];
        w.step(&cmds1);
        assert_eq!(
            w.team_credits(TeamId(0)),
            1_800,
            "BuildBlueprint must remain unpaid while builder walks to remote node"
        );
        ai.assigned_build_targets.insert(b1, node_tile);
        ai.assigned_build_types.insert(b1, ext_ty);

        let mut snap = w.snapshot();
        snap.tick = Tick(91);
        let cmds2 = ai.run_economy_loop_with_map(&snap, w.registry(), &[node_tile], Some(w.map()));
        assert!(
            !cmds2.iter().any(|c| matches!(
                c,
                SimCommand::UpgradeStructure { .. }
                    | SimCommand::Player {
                        command: PlayerCommand::UpgradeStructure { .. },
                        ..
                    }
            )),
            "AI must reserve the unpaid $700 blueprint before issuing a $1,200 upgrade out of $1,800: {cmds2:?}"
        );
    }

    // Part B: An en-route unplaced Fabricator blueprint must reserve its planned cap slot so
    // a second idle builder does not receive a duplicate Fabricator build order on the next tick.
    {
        let mut cfg = MatchConfig::default_skirmish(8, "blueprint_fab_slot");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 10_000;
        let mut w =
            SimWorld::with_world(MapData::flat_industrial(64, 64), core(), cfg.seed, 2, cfg);
        spawn(&mut w, 0, "command_center", 20, 20);
        spawn(&mut w, 0, "land_factory_t1", 16, 16);
        spawn(&mut w, 0, "land_factory_t1", 24, 16);
        for dx in 0..4 {
            spawn(&mut w, 0, "extractor_t1", 14 + dx * 4, 26);
        }
        let b1 = spawn(&mut w, 0, "builder", 28, 20);
        let _b2 = spawn(&mut w, 0, "builder", 22, 22);
        w.step(&[]);

        let fab_ty = w.registry().unit_by_code_name("fabricator_t1").unwrap().id;
        let fab_tile = TilePos::new(10, 20);
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![b1],
                structure_type: fab_ty,
                tile: fab_tile,
                queued: false,
            },
        }]);

        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Easy);
        ai.directive.posture = AiPosture::Boom;
        ai.assigned_build_targets.insert(b1, fab_tile);
        ai.assigned_build_types.insert(b1, fab_ty);

        let mut snap = w.snapshot();
        snap.tick = Tick(91);
        let cmds = ai.run_economy_loop_with_map(&snap, w.registry(), &[], Some(w.map()));
        assert!(
            !structures(&cmds).iter().any(|(ty, _)| *ty == fab_ty),
            "Easy (max_fabricators=1) must not queue a duplicate Fabricator while one is already en route: {cmds:?}"
        );
    }
}

#[test]
fn strategic_nuke_selection_respects_max_launch_range_for_visible_and_remembered_targets() {
    let mut w = world(MapData::flat_industrial(560, 64));
    let silo = spawn(&mut w, 0, "nuke_launcher", 15, 31);
    w.unit_mut(silo).expect("silo").stored_nukes = 1;
    let inner = spawn(&mut w, 1, "command_center", 380, 31);
    let outer = spawn(&mut w, 1, "command_center", 535, 31);

    let silo_pos = w.unit(silo).expect("silo").pos;
    let inner_pos = w.unit(inner).expect("inner cc").pos;
    let outer_pos = w.unit(outer).expect("outer cc").pos;
    assert!(w.can_launch_nuke_at(silo, inner_pos));
    assert!(!w.can_launch_nuke_at(silo, outer_pos));

    let cat = RegistryCatalog::from_registry(w.registry());
    let silo_ty = w.unit(silo).expect("silo").unit_type;
    let silo_entry = cat.get(silo_ty).expect("silo catalog entry");
    let (min_px, max_px) = w.nuke_launch_range_bounds_px(silo_ty).expect("sim bounds");
    assert_eq!(fixed_to_px_f32(silo_entry.nuke_min_range), min_px);
    assert_eq!(silo_entry.nuke_max_range_px(), max_px);

    let snap = w.snapshot();
    let enemies: Vec<&UnitSnapshot> = snap.units.iter().filter(|u| u.team == TeamId(1)).collect();
    let own: Vec<&UnitSnapshot> = snap.units.iter().filter(|u| u.team == TeamId(0)).collect();
    let only_outer: Vec<&UnitSnapshot> =
        enemies.iter().copied().filter(|u| u.id == outer).collect();

    // Visible cluster branch selects valid 7,300 px target and rejects out-of-range-only sets.
    let best_visible = select_best_nuke_cluster(
        &enemies,
        &own,
        &cat,
        silo_pos,
        silo_pos,
        min_px,
        max_px,
        snap.tile_size,
    )
    .expect("must select valid visible target");
    assert_eq!(best_visible.0, inner_pos);
    assert!(w.can_launch_nuke_at(silo, best_visible.0));
    assert_eq!(
        select_best_nuke_cluster(
            &only_outer,
            &own,
            &cat,
            silo_pos,
            silo_pos,
            min_px,
            max_px,
            snap.tile_size,
        ),
        None
    );

    // Remembered structure branch applies identical launch bounds before scoring.
    let cc_ty = w.unit(inner).expect("inner").unit_type;
    let cc_cost =
        u32::try_from(cat.get(cc_ty).expect("cc entry").cost_credits.max(0)).unwrap_or(3_000);
    let mk_contact = |unit_id: UnitId, pos: Vec2Fx| RememberedContact {
        unit_id,
        unit_type: cc_ty,
        team: TeamId(1),
        pos,
        tile: w.map().world_to_tile(pos),
        is_structure: true,
        move_domain: MoveDomain::Land,
        cost_credits: cc_cost,
        last_seen_tick: Tick(1),
    };
    let rem_both = [mk_contact(inner, inner_pos), mk_contact(outer, outer_pos)];
    let best_rem = select_best_remembered_nuke_target(
        &rem_both,
        &[],
        &own,
        &cat,
        silo_pos,
        silo_pos,
        min_px,
        max_px,
        snap.tile_size,
    )
    .expect("must select valid remembered structure");
    assert_eq!(best_rem.0, inner_pos);
    assert!(w.can_launch_nuke_at(silo, best_rem.0));
    assert_eq!(
        select_best_remembered_nuke_target(
            &[mk_contact(outer, outer_pos)],
            &[],
            &own,
            &cat,
            silo_pos,
            silo_pos,
            min_px,
            max_px,
            snap.tile_size,
        ),
        None
    );
}

#[test]
fn tactical_loop_launches_nuke_within_bounds_and_skips_out_of_range_only() {
    let mut w = world(MapData::flat_industrial(560, 64));
    let silo = spawn(&mut w, 0, "nuke_launcher", 15, 31);
    w.unit_mut(silo).expect("silo").stored_nukes = 1;
    let inner = spawn(&mut w, 1, "command_center", 380, 31);
    let _outer = spawn(&mut w, 1, "command_center", 535, 31);
    let inner_pos = w.unit(inner).expect("inner cc").pos;

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_tactics_loop_with_map(&w.snapshot(), w.registry(), Some(w.map()));
    let launched = cmds.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::LaunchNuke { target, .. },
            ..
        } => Some(*target),
        _ => None,
    });
    assert_eq!(launched, Some(inner_pos));

    let mut w_far = world(MapData::flat_industrial(560, 64));
    let silo_far = spawn(&mut w_far, 0, "nuke_launcher", 15, 31);
    w_far.unit_mut(silo_far).expect("silo_far").stored_nukes = 1;
    let _outer_only = spawn(&mut w_far, 1, "command_center", 535, 31);
    let mut ai_far = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds_far =
        ai_far.run_tactics_loop_with_map(&w_far.snapshot(), w_far.registry(), Some(w_far.map()));
    assert!(!cmds_far.iter().any(|c| matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::LaunchNuke { .. },
            ..
        }
    )));
}

#[test]
fn p3ah008_freeze_thaw_cycles_keep_commander_and_stock_effective_tick_in_sync() {
    let mut ai = stock(AiDifficulty::Hard);
    assert_eq!(
        ai.effective_tick(Tick(50)),
        ai.stock.effective_tick(Tick(50))
    );

    // Single-tick freeze + immediate thaw on the same tick must add 0 drift to both.
    ai.set_frozen_at(Tick(100), true);
    assert_eq!(
        ai.effective_tick(Tick(100)),
        ai.stock.effective_tick(Tick(100)),
        "P3AH-008: freeze entry must not shift stock.frozen_offset ahead by +1"
    );
    ai.set_frozen_at(Tick(100), false);
    assert_eq!(ai.frozen_offset, 0);
    assert_eq!(
        ai.effective_tick(Tick(100)),
        ai.stock.effective_tick(Tick(100))
    );

    // Multi-tick freeze with repeated same-tick observations and skipped ticks on thaw.
    for cycle in 0_u64..5 {
        let start = 200 + cycle * 40;
        ai.set_frozen_at(Tick(start), true);
        ai.set_frozen_at(Tick(start), true);
        ai.set_frozen_at(Tick(start + 7), true);
        ai.set_frozen_at(Tick(start + 15), false);
        assert_eq!(
            ai.effective_tick(Tick(start + 20)),
            ai.stock.effective_tick(Tick(start + 20)),
            "P3AH-008: freeze/thaw cycle {cycle} drifted stock effective_tick"
        );
    }
    assert_eq!(ai.frozen_offset, 5 * 15);
    assert_eq!(ai.effective_tick(Tick(500)), Tick(500 - 5 * 15));
    assert_eq!(ai.stock.effective_tick(Tick(500)), Tick(500 - 5 * 15));
}

#[test]
fn p3ah009_unit_milestone_saving_still_repairs_damaged_structures_without_spending() {
    let mut cfg = MatchConfig::default_skirmish(3009, "p3ah009");
    cfg.set_fog_mode(FogMode::None);
    // Low credits below `tech_reserve + 700` while saving for `FirstT2Factory`, so
    // `skip_builds_for_unit_milestone` is true.
    cfg.starting_credits = 800;
    let mut w = SimWorld::with_world(MapData::flat_industrial(64, 64), core(), cfg.seed, 2, cfg);
    let cc = spawn(&mut w, 0, "command_center", 16, 16);
    spawn(&mut w, 0, "extractor_t1", 12, 16);
    spawn(&mut w, 0, "extractor_t1", 12, 20);
    spawn(&mut w, 0, "extractor_t1", 12, 24);
    spawn(&mut w, 0, "land_factory_t1", 20, 14);
    spawn(&mut w, 0, "air_factory_t1", 20, 20);
    let builder = spawn(&mut w, 0, "builder", 18, 16);
    spawn(&mut w, 1, "command_center", 52, 52);

    // Damage friendly Command Center to 50% HP so idle builder should repair it at zero cost.
    let half_hp = w.unit(cc).expect("cc").max_hp / 2;
    w.unit_mut(cc).expect("cc").hp = half_hp;
    w.step(&[]);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let snap = w.snapshot();
    let cmds = ai.run_economy_loop_with_map(&snap, w.registry(), &[], Some(w.map()));

    assert!(
        structures(&cmds).is_empty(),
        "P3AH-009: milestone-saving AI must not spend credits on new structures: {cmds:?}"
    );
    assert!(
        cmds.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::Repair { builders, target }
                    | PlayerCommand::RepairQueued { builders, target, .. },
                ..
            } if builders.contains(&builder) && *target == cc
        )),
        "P3AH-009: idle builder must still issue zero-cost Repair during milestone saving: {cmds:?}"
    );
}

#[test]
fn p3ah012_snapshot_only_install_blink_emitted_at_most_once() {
    let mut w = world(MapData::flat_industrial(48, 48));
    spawn(&mut w, 0, "command_center", 12, 12);
    let gunship = spawn(&mut w, 0, "support_hovertank", 16, 16);
    spawn(&mut w, 1, "command_center", 36, 36);
    w.step(&[]);

    let reg = w.registry();
    let blink_install_id = reg
        .abilities
        .iter()
        .find(|a| a.effect_kind() == rw_types::AbilityEffect::InstallBlink)
        .expect("install_blink ability")
        .id;

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut snap = w.snapshot();
    let mut install_count = 0_usize;
    for tick in (30_u64..=1_500).step_by(30) {
        snap.tick = Tick(tick);
        // Snapshot-only path (`world == None`): `UnitSnapshot` lacks `has_blink_upgrade`.
        let cmds = ai.run_economy_loop_with_map(&snap, reg, &[], Some(w.map()));
        install_count += cmds
            .iter()
            .filter(|cmd| {
                matches!(
                    cmd,
                    SimCommand::Player {
                        command: PlayerCommand::UseAbility { units, ability, .. },
                        ..
                    } if units.contains(&gunship) && *ability == blink_install_id
                )
            })
            .count();
    }

    assert_eq!(
        install_count, 1,
        "P3AH-012: snapshot-only AI must emit InstallBlink at most once per unit (no 600t spam loop)"
    );
}

#[test]
fn p3ah013_combat_ability_casters_not_truncated_by_four_healers() {
    let mut reg = (*core()).clone();
    let heal_id = reg
        .abilities
        .iter()
        .find(|a| a.effect_kind() == rw_types::AbilityEffect::AreaHeal)
        .expect("area_heal ability")
        .id;
    let emp_id = reg
        .abilities
        .iter()
        .find(|a| a.effect_kind() == rw_types::AbilityEffect::Emp)
        .expect("emp ability")
        .id;

    // Give `tank` AreaHeal and `heavy_tank` Emp so 4 healers have lower UnitIds than 1 EMP caster.
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let heavy_ty = reg.unit_by_code_name("heavy_tank").expect("heavy_tank").id;
    reg.units
        .iter_mut()
        .find(|u| u.id == tank_ty)
        .expect("tank proto")
        .abilities
        .push(heal_id);
    reg.units
        .iter_mut()
        .find(|u| u.id == heavy_ty)
        .expect("heavy proto")
        .abilities
        .push(emp_id);

    let reg = Arc::new(reg);
    let mut cfg = MatchConfig::default_skirmish(3013, "p3ah013");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 10_000;
    let mut w = SimWorld::with_world(MapData::flat_industrial(48, 48), reg, cfg.seed, 2, cfg);

    // Spawn 4 AreaHeal units first (lower UnitIds), then 1 EMP caster (higher UnitId) in the same squad.
    for i in 0..4 {
        let _ = w.spawn_unit(
            TeamId(0),
            tank_ty,
            w.map().tile_to_world_center(TilePos::new(16 + i, 16)),
        );
    }
    let emp_caster = w
        .spawn_unit(
            TeamId(0),
            heavy_ty,
            w.map().tile_to_world_center(TilePos::new(20, 16)),
        )
        .expect("emp caster");
    // Nearby enemy squad within engagement range.
    let _ = w.spawn_unit(
        TeamId(1),
        tank_ty,
        w.map().tile_to_world_center(TilePos::new(23, 16)),
    );
    w.step(&[]);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let cmds = ai.run_tactics_loop_with_map(&w.snapshot(), w.registry(), Some(w.map()));
    assert!(
        cmds.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::UseAbility { units, ability, .. },
                ..
            } if units.contains(&emp_caster) && *ability == emp_id
        )),
        "P3AH-013: 4 lower-UnitId healers must not truncate the 5th squad unit's combat Emp cast: {cmds:?}"
    );
}

#[test]
fn p3ah014_remembered_nuke_target_prefers_high_value_cluster_over_farther_lone_turret() {
    let mut w = world(MapData::flat_industrial(128, 64));
    let silo = spawn(&mut w, 0, "nuke_launcher", 12, 32);
    let silo_pos = w.unit(silo).expect("silo").pos;
    let cat = RegistryCatalog::from_registry(w.registry());
    let silo_ty = w.unit(silo).expect("silo").unit_type;
    let (min_px, max_px) = w.nuke_launch_range_bounds_px(silo_ty).expect("sim bounds");

    let cc_ty = w.registry().unit_by_code_name("command_center").unwrap().id;
    let fac_ty = w
        .registry()
        .unit_by_code_name("land_factory_t1")
        .unwrap()
        .id;
    let tur_ty = w.registry().unit_by_code_name("turret_t1").unwrap().id;
    let snap = w.snapshot();
    let own: Vec<&UnitSnapshot> = snap.units.iter().filter(|u| u.team == TeamId(0)).collect();

    let mk = |idx: u32, unit_type: UnitTypeId, x: i32, y: i32, cost_credits: u32| {
        let pos = w.map().tile_to_world_center(TilePos::new(x, y));
        RememberedContact {
            unit_id: UnitId::new(idx, 1),
            unit_type,
            team: TeamId(1),
            pos,
            tile: TilePos::new(x, y),
            is_structure: true,
            move_domain: MoveDomain::Land,
            cost_credits,
            last_seen_tick: Tick(1),
        }
    };

    // High-value cluster at x = 52 (distance 40 tiles from base/silo at x = 12):
    // CC ($3000) + 3 factories ($700 each) = $5100 within 10-tile blast radius.
    let cluster_cc = mk(10, cc_ty, 52, 32, 3_000);
    let cluster_f1 = mk(11, fac_ty, 54, 32, 700);
    let cluster_f2 = mk(12, fac_ty, 52, 35, 700);
    let cluster_f3 = mk(13, fac_ty, 50, 32, 700);
    // Single farther lone turret at x = 90 (distance 78 tiles from base/silo): $300.
    let lone_turret = mk(14, tur_ty, 90, 32, 300);
    let lone_turret_pos = lone_turret.pos;

    let remembered = [cluster_cc, cluster_f1, cluster_f2, cluster_f3, lone_turret];
    let (target_pos, total_val, count) = select_best_remembered_nuke_target(
        &remembered,
        &[],
        &own,
        &cat,
        silo_pos,
        silo_pos,
        min_px,
        max_px,
        snap.tile_size,
    )
    .expect("must select remembered nuke target");

    assert_ne!(
        target_pos, lone_turret_pos,
        "P3AH-014: must NOT target the farther lone turret over the high-value base cluster"
    );
    assert_eq!(
        count, 4,
        "P3AH-014: expected all 4 cluster structures in blast radius"
    );
    assert_eq!(total_val, 5_100);
}
