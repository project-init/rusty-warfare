//! End-to-end action, weapon, form and editor regressions.
#![expect(
    clippy::expect_used,
    reason = "stock registry and live fixture handles"
)]
use rw_modding::ModLoader;
use rw_sim::{ActionAvailability, MapData, SimCommand, SimWorld, UnitOrder};
use rw_types::{
    AbilityEffect, AbilityId, BakedRegistry, Fixed, FogMode, MatchConfig,
    ModularSlotAction as Action, ModularSlotKind as Kind, OrderId, PlayerCommand, PlayerId,
    ProjectileKind, RoutePolicy, SandboxBrush, TeamId, TerrainKind, UnitId, Vec2Fx,
};
use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

fn world(terrain: TerrainKind) -> SimWorld {
    world_with_fog(terrain, FogMode::None)
}
fn world_with_fog(terrain: TerrainKind, mode: FogMode) -> SimWorld {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    let reg = CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("core mod")
                .registry,
        )
    });
    let mut cfg = MatchConfig::default_skirmish(42, "actions");
    cfg.set_fog_mode(mode);
    cfg.starting_credits = 1_000_000;
    cfg.nukes_enabled = true;
    let mut w = SimWorld::with_world(MapData::new(80, 80, terrain), Arc::clone(reg), 42, 2, cfg);
    w.set_game_mode_flags(Some(true), Some(true), None);
    w
}
fn at(x: i16) -> Vec2Fx {
    Vec2Fx::from_ints(x, 35)
}
fn spawn(w: &mut SimWorld, team: u8, code: &str, x: i16) -> UnitId {
    let ty = w.registry().unit_by_code_name(code).expect(code).id;
    w.spawn_unit(TeamId(team), ty, at(x)).expect("spawn")
}
fn cmd(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}
fn slot(spider: UnitId, slot_index: u8, action: Action) -> SimCommand {
    SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index,
        action,
    }
}
fn ability(w: &SimWorld, id: UnitId, effect: AbilityEffect) -> AbilityId {
    w.unit_abilities(w.unit(id).expect("caster").unit_type)
        .find(|a| a.effect_kind() == effect)
        .expect("ability")
        .id
}
fn cast(units: Vec<UnitId>, ability: AbilityId, target_point: Option<Vec2Fx>) -> SimCommand {
    cmd(PlayerCommand::UseAbility {
        units,
        ability,
        target_point,
        target_unit: None,
    })
}
fn brush(tool: SandboxBrush, pos: Vec2Fx) -> SimCommand {
    SimCommand::SandboxBrush { tool, pos }
}

#[test]
fn uba001_directed_fire_tracks_live_socket_and_rejects_stale_installation() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let target = spawn(&mut w, 0, "modular_spider", 40);
    w.step(&[slot(target, 4, Action::Install(Kind::Fabricator))]);
    w.step_ticks(1200);
    let generation = w.unit(target).expect("spider").attachments[4].generation;
    assert!(generation > 0);
    let pos = w
        .attachment_target(TeamId(1), target, 4, generation)
        .expect("visible");
    assert!(
        w.attachment_target(TeamId(0), target, 4, generation)
            .is_none()
    );
    assert!(w.attachment_target(TeamId(1), target, 3, 0).is_none());
    assert!(w.attachment_target(TeamId(1), target, 6, 0).is_none());
    w.set_unit_signed_heading_deg(target, 90.0);
    assert_ne!(
        Some(pos),
        w.attachment_target(TeamId(1), target, 4, generation)
    );
    let gun = spawn(&mut w, 1, "tank", 35);
    let attack = SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackAttachment {
            units: vec![gun],
            target,
            slot: 4,
            generation,
            queued: false,
        },
    };
    w.step(&[attack]);
    assert!(matches!(
        w.unit(gun).expect("gun").order,
        UnitOrder::AttackAttachment { slot: 4, .. }
    ));
    for _ in 0..200 {
        w.step(&[]);
        if w.projectiles()
            .dense_slice()
            .iter()
            .any(|p| p.source == gun && p.target_slot == Some(4))
        {
            break;
        }
    }
    assert!(
        w.projectiles()
            .dense_slice()
            .iter()
            .any(|p| p.source == gun && p.target_slot == Some(4))
    );
    // P2SC-028: Zero Modular Spider's 5000 shield so the directed-fire shell directly damages
    // attachment socket 4, then trigger a real reclaim + reinstall lifecycle to verify generation
    // invalidation.
    {
        let spider_u = w.unit_mut(target).expect("spider");
        spider_u.shield = 0;
        spider_u.shield_regen_accum = 0;
    }
    let hp_before = w.unit(target).expect("spider").modular_slots[4].hp;
    w.step_ticks(40);
    let hp_after = w.unit(target).expect("spider").modular_slots[4].hp;
    assert!(
        hp_after < hp_before,
        "directed fire must actually damage attachment socket 4 ({hp_before} -> {hp_after})"
    );
    w.step(&[slot(target, 4, Action::Reclaim)]);
    w.step_ticks(220);
    w.step(&[slot(target, 4, Action::Install(Kind::Fabricator))]);
    w.step_ticks(1200);
    let next_gen = w.unit(target).expect("spider").attachments[4].generation;
    assert!(
        next_gen > generation,
        "reclaim + reinstall must naturally advance socket generation"
    );
    assert!(
        w.attachment_target(TeamId(1), target, 4, generation)
            .is_none()
    );
    assert!(!matches!(
        w.unit(gun).expect("gun").order,
        UnitOrder::AttackAttachment { .. }
    ));
}

#[test]
fn uba002_single_blink_and_explicit_socket_never_falls_back() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let first = spawn(&mut w, 0, "support_hovertank", 25);
    let second = spawn(&mut w, 0, "support_hovertank", 35);
    for id in [first, second] {
        w.unit_mut(id).expect("support").has_blink_upgrade = true;
    }
    let blink = ability(&w, first, AbilityEffect::Blink);
    w.step(&[cast(vec![second, first], blink, Some(at(30)))]);
    assert!(w.unit(first).expect("first").blink_cast_ticks > 0);
    assert_eq!(w.unit(second).expect("second").blink_cast_ticks, 0);
    let spider = spawn(&mut w, 0, "modular_spider", 55);
    w.step(&[
        slot(spider, 0, Action::Install(Kind::Blink)),
        slot(spider, 5, Action::Install(Kind::Blink)),
    ]);
    w.step_ticks(1200);
    let bound = cmd(PlayerCommand::BlinkFromSlot {
        spider,
        slot: 5,
        destination: at(65),
    });
    w.step(std::slice::from_ref(&bound));
    assert!(w.modular_slot_blink_cooldown_ms(spider, 5) > 0);
    w.step(&[bound]);
    assert_eq!(w.modular_slot_blink_cooldown_ms(spider, 0), 0);
}

#[test]
fn uba003_004_all_launchers_bind_the_interceptor_and_fire_from_their_muzzle() {
    for heading in [0., 90.] {
        for (code, forward, side) in [
            ("carrier", -19, 0),
            ("support_hovertank", -19, 0),
            ("nautilus", 21, 7),
            ("anti_nuke_defense", 0, -11),
            ("modular_spider", 0, 0),
        ] {
            let mut w = world(TerrainKind::DeepWater);
            let launcher = spawn(&mut w, 0, code, 50);
            if code == "modular_spider" {
                w.step(&[slot(launcher, 4, Action::Install(Kind::AntiNuke))]);
                w.step_ticks(1200);
            }
            w.set_unit_signed_heading_deg(launcher, heading);
            if code == "nautilus" && heading > 0. {
                w.step(&[cmd(PlayerCommand::SetSubmerged {
                    units: vec![launcher],
                    submerged: true,
                })]);
                w.step_ticks(250);
                assert!(w.unit(launcher).expect("nautilus").is_submerged);
            }
            let silo = spawn(&mut w, 1, "nuke_launcher", 10);
            w.step(&[
                SimCommand::SandboxStockpileOrdnance {
                    unit: silo,
                    count: 1,
                },
                SimCommand::SandboxStockpileOrdnance {
                    unit: launcher,
                    count: 1,
                },
            ]);
            w.step(&[SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: at(50),
                },
            }]);
            for _ in 0..400 {
                w.step(&[]);
                if w.projectiles()
                    .dense_slice()
                    .iter()
                    .any(|p| p.kind == ProjectileKind::AntiNuke)
                {
                    break;
                }
            }
            let p = w
                .projectiles()
                .dense_slice()
                .iter()
                .find(|p| p.kind == ProjectileKind::AntiNuke)
                .expect(code);
            assert_eq!(
                (p.damage, p.splash_damage, p.splash_radius),
                (600, Some(100), Fixed::from_int(3))
            );
            let u = w.unit(launcher).expect(code);
            assert!(
                !w.unit_profile(u.unit_type)
                    .turrets
                    .iter()
                    .any(|t| t.can_shoot && t.weapon_id == p.weapon_id)
            );
            if code == "modular_spider" {
                assert!(
                    (p.origin_pos.distance(u.modular_slot_world_pos(4)).to_f32() - 0.05).abs()
                        < 0.001
                );
            } else {
                if code == "nautilus" && heading > 0. {
                    assert!(p.altitude < Fixed::ZERO);
                }
                let (forward, side) = if heading > 0. && code != "anti_nuke_defense" {
                    (-side, forward)
                } else {
                    (forward, side)
                };
                let expected = u.pos
                    + Vec2Fx::new(Fixed::from_ratio(forward, 20), Fixed::from_ratio(side, 20));
                assert!(
                    p.origin_pos.distance(expected).to_f32() < 0.005,
                    "{code} {:?} {expected:?}",
                    p.origin_pos
                );
            }
        }
    }
}

#[test]
fn uba005_surviving_pivot_keeps_clamped_reload_and_barrel() {
    for (base, next, start, limit) in [
        (Kind::GunTurret, Kind::GunTurretT2, 12, 12),
        (Kind::GunTurret, Kind::GunTurretT2, 19, 13),
        (Kind::SmallGun, Kind::SmallGunT2, 79, 30),
    ] {
        let mut w = world(TerrainKind::IndustrialFloor);
        let spider = spawn(&mut w, 0, "modular_spider", 40);
        w.step(&[slot(spider, 3, Action::Install(base))]);
        w.step_ticks(1200);
        w.step(&[slot(spider, 3, Action::Upgrade(next))]);
        let u = w.unit_mut(spider).expect("spider");
        u.modular_slot_children[3].work_queue[0].progress_bits = 1f32.to_bits();
        let t = u
            .turrets
            .iter_mut()
            .find(|t| t.attachment == Some(3))
            .expect("pivot");
        t.reload_remaining = start;
        t.barrel_odd = true;
        w.step(&[]);
        let u = w.unit(spider).expect("spider");
        assert_eq!(u.modular_slots[3].kind, next);
        let t = u
            .turrets
            .iter()
            .find(|t| t.attachment == Some(3))
            .expect("pivot");
        assert!(t.barrel_odd);
        assert!(
            (limit - 1..=limit).contains(&t.reload_remaining),
            "{:?}",
            t.reload_remaining
        );
    }
}

#[test]
fn uba006_nautilus_conversion_leads_physical_depth_in_both_directions() {
    let mut w = world(TerrainKind::DeepWater);
    let id = spawn(&mut w, 0, "nautilus", 25);
    let passenger = spawn(&mut w, 0, "hovertank", 31);
    let pod = ability(&w, id, AbilityEffect::SpawnPods);
    let toggle = |submerged| {
        cmd(PlayerCommand::SetSubmerged {
            units: vec![id],
            submerged,
        })
    };
    let state = |w: &SimWorld| {
        let u = w.unit(id).expect("nautilus");
        (
            w.unit_profile(u.unit_type).submerged_form(u),
            u.is_submerged,
        )
    };
    assert!(w.can_transport_unit(id, passenger, false));
    w.step(&[toggle(true)]);
    for _ in 0..150 {
        if state(&w).0 {
            break;
        }
        w.step(&[]);
    }
    assert_eq!(state(&w), (true, false));
    assert!(!w.can_transport_unit(id, passenger, false));
    assert_eq!(
        w.action_availability(id, pod, None, None),
        ActionAvailability::Hidden
    );
    w.step_ticks(180);
    assert_eq!(state(&w), (true, true));
    w.step(&[toggle(false)]);
    assert_eq!(state(&w), (false, true));
    assert!(w.can_transport_unit(id, passenger, false));
    assert_eq!(
        w.action_availability(id, pod, None, None),
        ActionAvailability::NeedsPoint
    );
}

#[test]
fn uba007_dive_intent_and_shallow_negative_height_shorten_jet_range() {
    let mut w = world(TerrainKind::DeepWater);
    let id = spawn(&mut w, 0, "amphibious_jet", 25);
    for (dive, height, short) in [
        (false, 10., false),
        (true, 10., true),
        (false, -0.5, true),
        (false, 0., false),
    ] {
        let u = w.unit_mut(id).expect("jet");
        u.submerge_target = dive;
        u.set_live_height_px(height);
        let u = w.unit(id).expect("jet");
        assert!(!u.is_submerged);
        assert_eq!(
            w.unit_profile(u.unit_type).live_range_override(u),
            short.then_some(Fixed::from_int(5))
        );
    }
}

#[test]
fn uba008_mobile_generator_upgrade_locks_only_while_active() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let id = spawn(&mut w, 0, "bug_generator_n", 30);
    let target_type = w
        .registry()
        .unit_by_code_name("bug_generator_n_t2")
        .expect("T2")
        .id;
    let upgrade = cmd(PlayerCommand::UpgradeStructure {
        structure: id,
        target_type,
    });
    let movement = cmd(PlayerCommand::Move {
        units: vec![id],
        destination: at(60),
        queued: false,
        order_id: OrderId(1),
        policy: RoutePolicy::Direct,
    });
    w.step(std::slice::from_ref(&movement));
    w.step_ticks(55);
    let credits = w.player_credits(PlayerId(0));
    w.step(std::slice::from_ref(&upgrade));
    let locked = w.unit(id).expect("generator").pos;
    assert!(w.unit(id).expect("generator").action_move_locked);
    w.step(&[movement]);
    w.step_ticks(15);
    assert_eq!(w.unit(id).expect("generator").pos, locked);
    w.step(&[cmd(PlayerCommand::CancelUpgrade { structure: id })]);
    assert!(!w.unit(id).expect("generator").action_move_locked);
    assert!(w.player_credits(PlayerId(0)) >= credits);
    w.step_ticks(50);
    let pos = w.unit(id).expect("generator").pos;
    assert_ne!(pos, locked);
    w.step(&[upgrade]);
    w.step(&[brush(SandboxBrush::FinishQueue, pos)]);
    let u = w.unit(id).expect("generator");
    assert_eq!(u.unit_type, target_type);
    assert!(!u.action_move_locked);
}

#[test]
fn uba009_support_mass_and_both_rest_angles_are_form_specific() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let id = spawn(&mut w, 0, "support_hovertank", 30);
    let p = w.unit_profile(w.unit(id).expect("support").unit_type);
    assert_eq!((p.mass(false), p.mass(true)), (90_000, 180_000));
    let mut angles: Vec<_> = p
        .turrets
        .iter()
        .filter_map(|t| t.deployed_idle_angle_deg)
        .collect();
    angles.sort_unstable();
    assert_eq!(angles, [-40, 40]);
    let deploy = cast(vec![id], ability(&w, id, AbilityEffect::DeployToggle), None);
    w.step(std::slice::from_ref(&deploy));
    w.step_ticks(200);
    let u = w.unit(id).expect("deployed");
    let p = w.unit_profile(u.unit_type);
    assert_eq!(p.mass(u.is_deployed), 180_000);
    for (spec, t) in p.turrets.iter().zip(&u.turrets) {
        if let Some(angle) = spec.deployed_idle_angle_deg {
            let expected = rw_types::AngleFx::from_degrees_int(i32::from(angle));
            assert!(
                u.heading
                    .shortest_delta(t.world_angle)
                    .abs_diff(expected.to_raw().cast_signed())
                    < 100
            );
        }
    }
    w.step(&[deploy]);
    w.step_ticks(200);
    let u = w.unit(id).expect("mobile");
    assert_eq!(w.unit_profile(u.unit_type).mass(u.is_deployed), 90_000);
}

#[test]
fn uba010_stock_sweeps_actually_advance() {
    for code in [
        "turret_t1",
        "turret_t2",
        "turret_t3",
        "basic_mech",
        "mobile_turret",
        "aa_beam_gunship",
    ] {
        let mut w = world(TerrainKind::IndustrialFloor);
        let id = spawn(&mut w, 0, code, 30);
        let u = w.unit(id).expect(code);
        assert!(
            w.unit_profile(u.unit_type)
                .turrets
                .iter()
                .any(|t| t.idle_sweep.is_some()),
            "{code}"
        );
        let initial_angles: Vec<_> = w
            .unit(id)
            .expect(code)
            .turrets
            .iter()
            .map(|t| t.world_angle)
            .collect();
        w.step_ticks(400);
        let u_after = w.unit(id).expect(code);
        assert!(
            u_after
                .turrets
                .iter()
                .any(|t| t.idle_sweep_timer_bits != 0 || t.idle_sweep_offset_bits != 0),
            "{code}"
        );
        assert!(
            u_after
                .turrets
                .iter()
                .zip(initial_angles.iter())
                .any(|(t, &init)| t.world_angle != init),
            "{code}: idle sweep must visibly rotate turret world_angle"
        );
    }
}

#[test]
fn uba011_deployment_turns_to_nearest_axis_without_waiting() {
    let mut durations = Vec::new();
    for (start, end) in [(35., 0.), (150., 180.)] {
        let mut w = world(TerrainKind::IndustrialFloor);
        let id = spawn(&mut w, 0, "mobile_turret", 30);
        w.set_unit_signed_heading_deg(id, start);
        w.step(&[cast(
            vec![id],
            ability(&w, id, AbilityEffect::DeployToggle),
            None,
        )]);
        let mut duration = 1;
        while !w.unit(id).expect("turret").is_deployed && duration < 400 {
            w.step(&[]);
            duration += 1;
        }
        assert!(duration < 400);
        let heading = w.unit(id).expect("turret").signed_heading_deg();
        assert!((heading.abs() - end).abs() < 0.1, "{heading}");
        durations.push(duration);
    }
    assert_eq!(durations[0], durations[1]);
}

#[test]
fn uba013_advertised_abilities_obey_terrain_form_and_point() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let id = spawn(&mut w, 0, "nautilus", 18);
    assert!(!w.can_toggle_submerge(id));
    let support = spawn(&mut w, 0, "support_hovertank", 30);
    let blink = ability(&w, support, AbilityEffect::Blink);
    assert_eq!(
        w.action_availability(support, blink, None, None),
        ActionAvailability::Hidden
    );
    w.unit_mut(support).expect("support").has_blink_upgrade = true;
    assert_eq!(
        w.action_availability(support, blink, None, None),
        ActionAvailability::NeedsPoint
    );
    assert_eq!(
        w.action_availability(support, blink, Some(at(40)), None),
        ActionAvailability::Valid
    );
    w.unit_mut(support).expect("support").is_deployed = true;
    assert!(matches!(
        w.action_availability(support, blink, None, None),
        ActionAvailability::Locked(_)
    ));
    let mut water = world(TerrainKind::DeepWater);
    let mech = spawn(&mut water, 0, "flying_mech", 40);
    let transform = ability(&water, mech, AbilityEffect::Transform);
    water.unit_mut(mech).expect("mech").move_domain = rw_types::MoveDomain::Air;
    assert!(matches!(
        water.action_availability(mech, transform, None, None),
        ActionAvailability::Locked(_)
    ));
}

#[test]
fn uba015_brush_uses_open_radius_and_five_fresh_mobile_parents() {
    for tool in [
        SandboxBrush::Kill,
        SandboxBrush::Delete,
        SandboxBrush::Clone,
    ] {
        let mut w = world(TerrainKind::IndustrialFloor);
        let site = spawn(&mut w, 0, "land_factory_t1", 30);
        let edge = spawn(&mut w, 0, "builder", 33);
        w.unit_mut(edge).expect("builder").pos =
            at(30) + Vec2Fx::new(Fixed::from_ratio(5, 2), Fixed::ZERO);
        for _ in 0..6 {
            let id = spawn(&mut w, 0, "tank", 30);
            w.unit_mut(id).expect("tank").hp = 1;
        }
        w.step(&[brush(tool, at(30))]);
        assert!(w.unit(edge).is_some());
        if tool == SandboxBrush::Clone {
            assert!(w.unit(site).is_some());
            assert_eq!(w.units().len(), 258);
            assert_eq!(
                w.units().dense_slice().iter().filter(|u| u.hp == 1).count(),
                6
            );
        } else {
            // P2SC-006: Kill and Delete brushes include structures (sandbox brush parity).
            assert!(w.unit(site).is_none());
            assert_eq!(w.units().len(), 1);
        }
    }
}

#[test]
fn uba016_finish_queue_completes_one_head_and_nearby_child() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let spider = spawn(&mut w, 0, "modular_spider", 50);
    w.step(&[slot(spider, 4, Action::Install(Kind::AntiNuke))]);
    w.step_ticks(1200);
    let factory = spawn(&mut w, 0, "land_factory_t1", 20);
    let unit_type = w.registry().unit_by_code_name("tank").expect("tank").id;
    w.step(&[
        cmd(PlayerCommand::QueueProduction {
            factory,
            unit_type,
            count: 3,
        }),
        slot(spider, 4, Action::BuildInterceptor),
        slot(spider, 4, Action::BuildInterceptor),
    ]);
    let child_pos = w.unit(spider).expect("spider").modular_slot_world_pos(4);
    let events = w.step(&[
        brush(SandboxBrush::FinishQueue, at(20)),
        brush(SandboxBrush::FinishQueue, child_pos),
    ]);
    assert_eq!(events.production_completed.len(), 1);
    assert_eq!(w.unit(factory).expect("factory").production_queue.len(), 2);
    let child = &w.unit(spider).expect("spider").modular_slot_children[4];
    assert_eq!(child.stored_interceptors, 1);
    assert_eq!(child.work_queue.len(), 1);
    assert_eq!(w.step(&[]).production_completed.len(), 0);
}

#[test]
fn uba017_cycle_reconciles_orders_and_preserves_player_identity() {
    let mut w = world(TerrainKind::IndustrialFloor);
    let a = spawn(&mut w, 0, "tank", 30);
    let b = spawn(&mut w, 1, "tank", 35);
    let cycle = SimCommand::SandboxCycleAlliance {
        player: PlayerId(0),
    };
    w.step(&[cmd(PlayerCommand::AttackTarget {
        units: vec![a],
        target: b,
        queued: false,
    })]);
    w.step(std::slice::from_ref(&cycle));
    let u = w.unit(a).expect("tank");
    assert_eq!(u.owner, PlayerId(0));
    assert_eq!(u.team, TeamId(1));
    assert!(!matches!(u.order, UnitOrder::AttackTarget { .. }));
    assert!(u.primary_target.is_none());
    for n in [2, 3, 4, 0] {
        w.step(std::slice::from_ref(&cycle));
        let u = w.unit(a).expect("tank");
        assert_eq!((u.team, u.owner), (TeamId(n), PlayerId(0)));
        assert!(SimWorld::are_teams_hostile(
            u.team,
            w.unit(b).expect("other tank").team
        ));
    }
    w.set_game_mode_flags(Some(false), None, None);
    w.step(&[cycle]);
    assert_eq!(w.unit(a).expect("tank").team, TeamId(0));
}

#[test]
fn uba017_join_and_leave_rebuilds_live_vision_and_keeps_paid_work() {
    let mut w = world_with_fog(TerrainKind::IndustrialFloor, FogMode::Los);
    let factory = spawn(&mut w, 0, "land_factory_t1", 10);
    let unit_type = w.registry().unit_by_code_name("tank").expect("tank").id;
    spawn(&mut w, 1, "tank", 65);
    w.step(&[cmd(PlayerCommand::QueueProduction {
        factory,
        unit_type,
        count: 2,
    })]);
    let tile = w.map().world_to_tile(at(65));
    let sees =
        |w: &SimWorld| w.player_fog_tile_state(PlayerId(0), tile) == rw_sim::fog::FogState::Visible;
    assert!(!sees(&w));
    let cycle = SimCommand::SandboxCycleAlliance {
        player: PlayerId(0),
    };
    w.step(std::slice::from_ref(&cycle));
    assert!(sees(&w));
    w.step(&[cycle]);
    assert!(!sees(&w));
    let u = w.unit(factory).expect("factory");
    assert_eq!(u.owner, PlayerId(0));
    assert_eq!(u.production_queue.len(), 2);
}
