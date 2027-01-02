//! Batch F1a parity regressions: unified producer work queue, millisecond clock cooldowns,
//! conversions, dive/surface state machine, ordnance construction/withdrawal, multi-launch silos,
//! route retention, phase-locked movement holds, and Bug Bee Stop policy (`T01`–`T08`, `T19`, `T20`, `T23`).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use std::path::Path;
use std::sync::{Arc, LazyLock};

use rw_modding::ModLoader;
use rw_sim::{ActionWorkKind, MapData, SimCommand, SimWorld, UnitOrder, cooldown_duration_ms};
use rw_types::{
    AbilityId, BakedRegistry, Fixed, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId,
    RoutePolicy, TeamId, TerrainKind, UnitId, UnitTypeId, Vec2Fx,
};

static CORE: LazyLock<Arc<BakedRegistry>> = LazyLock::new(|| {
    Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("core registry")
            .registry,
    )
});

fn uid(slug: &str) -> UnitTypeId {
    CORE.unit_by_code_name(slug)
        .unwrap_or_else(|| panic!("missing unit {slug}"))
        .id
}

fn aid(slug: &str) -> AbilityId {
    CORE.ability_by_code_name(slug)
        .unwrap_or_else(|| panic!("missing ability {slug}"))
        .id
}

fn px(x: f64, y: f64) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x / 20.0 * f64::from(Fixed::SCALE)).round() as i32),
        Fixed::from_raw((y / 20.0 * f64::from(Fixed::SCALE)).round() as i32),
    )
}

fn world_on(terrain: TerrainKind, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_f1a");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 500_000;
    cfg.unit_cap_per_team = 500;
    cfg.nukes_enabled = true;
    let map = MapData::new(160, 160, terrain);
    let mut w = SimWorld::with_world(map, Arc::clone(&CORE), seed, 2, cfg);
    // Keep enemy HQ alive far away so match never terminates early.
    w.spawn_unit(
        TeamId(1),
        uid("command_center"),
        Vec2Fx::from_ints(150, 150),
    )
    .expect("enemy hq");
    w.spawn_unit(TeamId(0), uid("command_center"), Vec2Fx::from_ints(10, 10))
        .expect("ally hq");
    w
}

fn use_ab(unit: UnitId, ability: AbilityId, target: Option<Vec2Fx>) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![unit],
            ability,
            target_point: target,
            target_unit: None,
        },
    }
}

#[test]
fn t01_conversion_availability_and_exact_durations() {
    // Mobile Turret: deploy 0.006 -> 167; reverse unavailable before completion, accepted 168 -> 268.
    let mut w = world_on(TerrainKind::IndustrialFloor, 101);
    let mt = w
        .spawn_unit(TeamId(0), uid("mobile_turret"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    let deploy = aid("deploy_fortify");
    w.step(&[use_ab(mt, deploy, None)]);
    for t in 2..=166 {
        w.step_tick();
        assert!(
            !w.unit(mt).unwrap().is_deployed,
            "mobile_turret must not deploy before tick 167 (tick {t})"
        );
    }
    // Reverse attempt before completion must be rejected without canceling deploy.
    w.step(&[use_ab(mt, deploy, None)]);
    assert!(
        w.unit(mt).unwrap().is_deployed,
        "mobile_turret must finish deploy at tick 167"
    );
    // Tick 168: accept reverse (0.010 -> 101 updates, finishes at 168 + 101 - 1 = 268).
    w.step(&[use_ab(mt, deploy, None)]);
    for t in 169..=267 {
        w.step_tick();
        assert!(
            w.unit(mt).unwrap().is_deployed,
            "mobile_turret must stay deployed until tick 268 (tick {t})"
        );
    }
    w.step_tick();
    assert!(
        !w.unit(mt).unwrap().is_deployed,
        "mobile_turret undeploy must finish at tick 268"
    );

    // Support Hovertank: 3s at ×3 -> 61 ticks each way (deploy 61, undeploy 122).
    let mut w2 = world_on(TerrainKind::IndustrialFloor, 102);
    let sh = w2
        .spawn_unit(
            TeamId(0),
            uid("support_hovertank"),
            Vec2Fx::from_ints(40, 40),
        )
        .unwrap();
    w2.step(&[use_ab(sh, deploy, None)]);
    w2.step_ticks(59);
    assert!(!w2.unit(sh).unwrap().is_deployed);
    w2.step_tick();
    assert!(
        w2.unit(sh).unwrap().is_deployed,
        "support_hovertank deploy must finish at tick 61"
    );
    w2.step(&[use_ab(sh, deploy, None)]);
    w2.step_ticks(59);
    assert!(w2.unit(sh).unwrap().is_deployed);
    w2.step_tick();
    assert!(
        !w2.unit(sh).unwrap().is_deployed,
        "support_hovertank undeploy must finish at tick 122"
    );

    // Flying Mech: 0.009 each -> 112 / 224.
    let mut w3 = world_on(TerrainKind::IndustrialFloor, 103);
    let fm = w3
        .spawn_unit(TeamId(0), uid("flying_mech"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    let tf = aid("flying_mech_transform");
    w3.step(&[use_ab(fm, tf, None)]);
    w3.step_ticks(110);
    assert_eq!(w3.unit(fm).unwrap().move_domain, rw_types::MoveDomain::Land);
    w3.step_tick();
    assert_eq!(
        w3.unit(fm).unwrap().move_domain,
        rw_types::MoveDomain::Air,
        "flying_mech takeoff must finish at tick 112"
    );
    w3.step(&[use_ab(fm, tf, None)]);
    w3.step_ticks(110);
    assert_eq!(w3.unit(fm).unwrap().move_domain, rw_types::MoveDomain::Air);
    w3.step_tick();
    assert_eq!(
        w3.unit(fm).unwrap().move_domain,
        rw_types::MoveDomain::Land,
        "flying_mech landing must finish at tick 224"
    );
}

#[test]
fn t02_t08_unified_dive_surface_and_shallow_submarine() {
    // T08: Attack Submarine on ShallowWater and DeepWater starts underwater, surfaces at 95, dives at 198.
    for terrain in [TerrainKind::ShallowWater, TerrainKind::DeepWater] {
        for use_toggle in [false, true] {
            let mut w = world_on(terrain, 201);
            let sub = w
                .spawn_unit(
                    TeamId(0),
                    uid("attack_submarine"),
                    Vec2Fx::from_ints(50, 50),
                )
                .unwrap();
            w.step_ticks(240);
            assert!(
                w.unit(sub).unwrap().is_submerged,
                "attack_submarine must settle underwater on {terrain:?}"
            );
            let cmd = |want_sub: bool| {
                if use_toggle {
                    use_ab(sub, aid("submerge_toggle"), None)
                } else {
                    SimCommand::Player {
                        player: PlayerId(0),
                        command: PlayerCommand::SetSubmerged {
                            units: vec![sub],
                            submerged: want_sub,
                        },
                    }
                }
            };
            let mut surface_tick = None;
            w.step(&[cmd(false)]);
            if !w.unit(sub).unwrap().is_submerged {
                surface_tick = Some(1_u32);
            }
            for t in 2..=165_u32 {
                w.step_tick();
                if surface_tick.is_none() && !w.unit(sub).unwrap().is_submerged {
                    surface_tick = Some(t);
                }
            }
            assert_eq!(
                surface_tick,
                Some(95),
                "attack_submarine surface tick on {terrain:?} toggle={use_toggle}"
            );
            let mut dive_tick = None;
            w.step(&[cmd(true)]);
            for t in 167..=240_u32 {
                w.step_tick();
                if dive_tick.is_none() && w.unit(sub).unwrap().is_submerged {
                    dive_tick = Some(t);
                }
            }
            assert_eq!(
                dive_tick,
                Some(198),
                "attack_submarine dive tick on {terrain:?} toggle={use_toggle}"
            );
        }
    }

    // T02: Amphibious Jet Dive at 1 -> Q at 75; opposite at 166 -> surfaces at 236 via both APIs.
    for use_toggle in [false, true] {
        let mut w = world_on(TerrainKind::DeepWater, 203);
        let jet = w
            .spawn_unit(TeamId(0), uid("amphibious_jet"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        w.step_ticks(240);
        assert!(
            !w.unit(jet).unwrap().is_submerged,
            "amphibious_jet must settle airborne"
        );
        let cmd = |want_sub: bool| {
            if use_toggle {
                use_ab(jet, aid("submerge_toggle"), None)
            } else {
                SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::SetSubmerged {
                        units: vec![jet],
                        submerged: want_sub,
                    },
                }
            }
        };
        w.step(&[cmd(true)]);
        let mut dive_q = None;
        for t in 2..=165_u32 {
            w.step_tick();
            if dive_q.is_none() && w.unit(jet).unwrap().is_submerged {
                dive_q = Some(t);
            }
        }
        assert_eq!(
            dive_q,
            Some(75),
            "amphibious_jet dive Q tick (toggle={use_toggle})"
        );
        w.step(&[cmd(false)]);
        let mut surf_q = None;
        for t in 167..=260_u32 {
            w.step_tick();
            if surf_q.is_none() && !w.unit(jet).unwrap().is_submerged {
                surf_q = Some(t);
            }
        }
        assert_eq!(
            surf_q,
            Some(236),
            "amphibious_jet surface Q tick (toggle={use_toggle})"
        );
    }

    // T02: Nautilus Dive at 1 -> Q at 143; reverse at 131 hidden/rejected without canceling Dive;
    // reverse at 136 available before depth cross; reverse at 166 -> surfaces at 188.
    for use_toggle in [false, true] {
        let mut w = world_on(TerrainKind::DeepWater, 202);
        let naut = w
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        w.step_ticks(240);
        let cmd = |want_sub: bool| {
            if use_toggle {
                use_ab(naut, aid("submerge_toggle"), None)
            } else {
                SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::SetSubmerged {
                        units: vec![naut],
                        submerged: want_sub,
                    },
                }
            }
        };
        w.step(&[cmd(true)]);
        let mut dive_q = None;
        for t in 2..=165_u32 {
            if t == 131 {
                // Reverse while still converting must be rejected without canceling Dive.
                w.step(&[cmd(false)]);
            } else {
                w.step_tick();
            }
            if dive_q.is_none() && w.unit(naut).unwrap().is_submerged {
                dive_q = Some(t);
            }
        }
        assert_eq!(
            dive_q,
            Some(143),
            "nautilus dive Q tick (toggle={use_toggle})"
        );
        let mut surf_q = None;
        w.step(&[cmd(false)]);
        for t in 167..=220_u32 {
            w.step_tick();
            if surf_q.is_none() && !w.unit(naut).unwrap().is_submerged {
                surf_q = Some(t);
            }
        }
        assert_eq!(
            surf_q,
            Some(188),
            "nautilus surface Q tick (toggle={use_toggle})"
        );
    }
}

#[test]
fn t03_nautilus_preserves_paid_scout_work_across_conversion() {
    let scout = aid("launch_scout_bot");
    let submerge = aid("submerge_toggle");
    let target = Vec2Fx::from_ints(60, 50);

    // Case A: Dive 1, Launch 101 -> Dive finishes 135 (Q 143), Launch completes 240 (135 + 105).
    {
        let mut w = world_on(TerrainKind::DeepWater, 301);
        let naut = w
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        w.step(&[use_ab(naut, submerge, None)]);
        w.step_ticks(99);
        let credits_before_launch = w.player_credits(PlayerId(0));
        w.step(&[use_ab(naut, scout, Some(target))]);
        // Nautilus generates passive income each tick; verify exact 250 debit relative to same-tick income.
        let mut ctrl = world_on(TerrainKind::DeepWater, 301);
        let ctrl_naut = ctrl
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        ctrl.step(&[use_ab(ctrl_naut, submerge, None)]);
        ctrl.step_ticks(100);
        assert_eq!(
            ctrl.player_credits(PlayerId(0)) - w.player_credits(PlayerId(0)),
            250,
            "scout launch must debit exactly 250 credits relative to dive-only control"
        );
        let _ = credits_before_launch;
        let mut launch_tick = None;
        for t in 102..=260_u32 {
            let before_proj = w.projectiles().len();
            w.step_tick();
            if launch_tick.is_none() && w.projectiles().len() > before_proj {
                launch_tick = Some(t);
            }
        }
        assert_eq!(
            launch_tick,
            Some(240),
            "Dive 1 + Launch 101 releases at 240"
        );
    }

    // Case B: Launch 1, Dive 31 -> Launch progresses 30 ticks, Dive preempts 135 ticks (ends 165),
    // Launch resumes with saved progress and completes at 240 (30 + 135 + 75).
    {
        let mut w = world_on(TerrainKind::DeepWater, 302);
        let naut = w
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        w.step_ticks(240);
        let mut ctrl = world_on(TerrainKind::DeepWater, 302);
        let ctrl_naut = ctrl
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        ctrl.step_ticks(240);
        w.step(&[use_ab(naut, scout, Some(target))]);
        ctrl.step_tick();
        assert_eq!(
            ctrl.player_credits(PlayerId(0)) - w.player_credits(PlayerId(0)),
            250
        );
        let _ = ctrl_naut;
        w.step_ticks(29);
        w.step(&[use_ab(naut, submerge, None)]);
        let mut dive_q = None;
        let mut launch_tick = None;
        for t in 32..=260_u32 {
            let before_proj = w.projectiles().len();
            w.step_tick();
            if dive_q.is_none() && w.unit(naut).unwrap().is_submerged {
                dive_q = Some(t);
            }
            if launch_tick.is_none() && w.projectiles().len() > before_proj {
                launch_tick = Some(t);
            }
        }
        assert_eq!(dive_q, Some(173), "Launch 1 + Dive 31 crosses Q at 173");
        assert_eq!(launch_tick, Some(240), "Launch 1 + Dive 31 releases at 240");
        ctrl.step_ticks(259);
        assert_eq!(
            ctrl.player_credits(PlayerId(0)) - w.player_credits(PlayerId(0)),
            250
        );
    }

    // Case C: Dive 1, Launch 151 (already converted to submerged form) -> rejected, zero debit.
    {
        let mut w = world_on(TerrainKind::DeepWater, 303);
        let naut = w
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        let mut ctrl = world_on(TerrainKind::DeepWater, 303);
        let ctrl_naut = ctrl
            .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
            .unwrap();
        w.step(&[use_ab(naut, submerge, None)]);
        ctrl.step(&[use_ab(ctrl_naut, submerge, None)]);
        w.step_ticks(149);
        ctrl.step_ticks(149);
        w.step(&[use_ab(naut, scout, Some(target))]);
        ctrl.step_tick();
        assert_eq!(
            w.player_credits(PlayerId(0)),
            ctrl.player_credits(PlayerId(0)),
            "hidden Launch after Dive conversion must be rejected with zero debit"
        );
    }
}

#[test]
fn t04_sim_clock_ms_cooldown_start_on_completion() {
    assert_eq!(cooldown_duration_ms(25.0), 25_000);
    assert_eq!(cooldown_duration_ms(30.0), 29_999);

    // Afterburner: cast tick 1 -> completes tick 1 -> repeat at 1501 rejected -> ready at 1564.
    let mut w = world_on(TerrainKind::IndustrialFloor, 401);
    let gunship = w
        .spawn_unit(TeamId(0), uid("aa_beam_gunship"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    let ab = aid("afterburner_boost");
    let ev1 = w.step(&[use_ab(gunship, ab, None)]);
    assert_eq!(ev1.abilities.len(), 1);
    w.step_ticks(1499);
    let ev1501 = w.step(&[use_ab(gunship, ab, None)]);
    assert!(
        ev1501.abilities.is_empty(),
        "repeat afterburner at tick 1501 must be rejected"
    );
    w.step_ticks(61);
    let ev1563 = w.step(&[use_ab(gunship, ab, None)]);
    assert!(
        ev1563.abilities.is_empty(),
        "repeat afterburner at tick 1563 must still be on cooldown"
    );
    let ev1564 = w.step(&[use_ab(gunship, ab, None)]);
    assert_eq!(
        ev1564.abilities.len(),
        1,
        "afterburner must become ready at exact tick 1564"
    );

    // Support Blink: install blink first, cast at 1051 -> finishes 1120 -> ready at 2683.
    let mut w2 = world_on(TerrainKind::IndustrialFloor, 402);
    let sh = w2
        .spawn_unit(
            TeamId(0),
            uid("support_hovertank"),
            Vec2Fx::from_ints(40, 40),
        )
        .unwrap();
    w2.step(&[use_ab(sh, aid("gunship_install_blink"), None)]);
    w2.step_ticks(1049);
    assert!(w2.unit(sh).unwrap().has_blink_upgrade);
    let blink = aid("gunship_blink");
    let dest = Vec2Fx::from_ints(50, 40);
    let ev_cast = w2.step(&[use_ab(sh, blink, Some(dest))]); // tick 1051
    assert_eq!(ev_cast.abilities.len(), 1);
    w2.step_ticks(68); // tick 1119
    assert_eq!(w2.unit(sh).unwrap().pos, Vec2Fx::from_ints(40, 40));
    w2.step_tick(); // tick 1120
    assert_eq!(
        w2.unit(sh).unwrap().pos,
        dest,
        "support blink must complete at tick 1120"
    );
    w2.step_ticks(1561); // tick 2681
    assert!(
        w2.step(&[use_ab(sh, blink, Some(Vec2Fx::from_ints(60, 40)))])
            .abilities
            .is_empty(),
        "support blink must still be on cooldown at tick 2682"
    );
    assert_eq!(
        w2.step(&[use_ab(sh, blink, Some(Vec2Fx::from_ints(60, 40)))])
            .abilities
            .len(),
        1,
        "support blink must become ready at exact tick 2683"
    );

    // Nautilus Scout: cast tick 1 -> completes 105 -> 1801 rejected -> ready at 1980.
    let mut w3 = world_on(TerrainKind::DeepWater, 403);
    let naut = w3
        .spawn_unit(TeamId(0), uid("nautilus"), Vec2Fx::from_ints(50, 50))
        .unwrap();
    let scout = aid("launch_scout_bot");
    let target = Vec2Fx::from_ints(60, 50);
    assert_eq!(
        w3.step(&[use_ab(naut, scout, Some(target))])
            .abilities
            .len(),
        1
    );
    w3.step_ticks(103); // tick 104
    assert_eq!(w3.projectiles().len(), 0);
    w3.step_tick(); // tick 105
    assert!(!w3.projectiles().is_empty(), "scout must fire at tick 105");
    w3.step_ticks(1695); // tick 1800
    assert!(
        w3.step(&[use_ab(naut, scout, Some(target))])
            .abilities
            .is_empty(),
        "scout at tick 1801 must be rejected"
    );
    w3.step_ticks(177); // tick 1978
    assert!(
        w3.step(&[use_ab(naut, scout, Some(target))])
            .abilities
            .is_empty(),
        "scout at tick 1979 must still be on cooldown"
    );
    assert_eq!(
        w3.step(&[use_ab(naut, scout, Some(target))])
            .abilities
            .len(),
        1,
        "scout must become ready at exact tick 1980"
    );
}

#[test]
fn t05_t06_shared_producer_work_queue_and_withdrawal() {
    // 1. Silo 3 rounds -> 3334 / 6668 / 10002.
    let mut w = world_on(TerrainKind::IndustrialFloor, 501);
    let silo = w
        .spawn_unit(TeamId(0), uid("nuke_launcher"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueNukeMissile { silo, count: 3 },
    }]);
    let mut milestones = Vec::new();
    let mut prev = 0_u16;
    for t in 2..=10_010_u32 {
        w.step_tick();
        let cur = w.unit(silo).unwrap().stored_nukes;
        if cur > prev {
            milestones.push(t);
            prev = cur;
        }
    }
    assert_eq!(milestones, vec![3334, 6668, 10002]);

    // 2. Mixed queue on Carrier (anti-nuke first then Bomber): 2000 / 4000, and cancel at 99 -> refund 6000, Bomber at 2099.
    {
        let mut wc = world_on(TerrainKind::DeepWater, 502);
        let carrier = wc
            .spawn_unit(TeamId(0), uid("carrier"), Vec2Fx::from_ints(60, 60))
            .unwrap();
        wc.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueAntiNuke {
                    launcher: carrier,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: carrier,
                    unit_type: uid("bomber"),
                    count: 1,
                },
            },
        ]);
        let mut ammo_done = None;
        let mut bomber_done = None;
        for t in 2..=4100_u32 {
            let ev = wc.step(&[]);
            if ammo_done.is_none() && wc.unit(carrier).unwrap().stored_anti_nukes == 1 {
                ammo_done = Some(t);
            }
            if bomber_done.is_none() && !ev.production_completed.is_empty() {
                bomber_done = Some(t);
            }
        }
        assert_eq!((ammo_done, bomber_done), (Some(2000), Some(4000)));
    }
    {
        let mut wc = world_on(TerrainKind::DeepWater, 503);
        let carrier = wc
            .spawn_unit(TeamId(0), uid("carrier"), Vec2Fx::from_ints(60, 60))
            .unwrap();
        wc.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueAntiNuke {
                    launcher: carrier,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: carrier,
                    unit_type: uid("bomber"),
                    count: 1,
                },
            },
        ]);
        wc.step_ticks(98); // tick 99
        let credits_before_cancel = wc.player_credits(PlayerId(0));
        let entry_id = wc.unit(carrier).unwrap().work_queue[0].id;
        assert!(wc.cancel_work_item_by_id(TeamId(0), carrier, entry_id));
        assert!(
            !wc.cancel_work_item_by_id(TeamId(0), carrier, entry_id),
            "stale entry_id must not refund twice"
        );
        assert_eq!(wc.player_credits(PlayerId(0)), credits_before_cancel + 6000);
        let mut bomber_done = None;
        for t in 100..=2200_u32 {
            let ev = wc.step(&[]);
            if bomber_done.is_none() && !ev.production_completed.is_empty() {
                bomber_done = Some(t);
            }
        }
        assert_eq!(bomber_done, Some(2099));
        assert_eq!(wc.unit(carrier).unwrap().stored_anti_nukes, 0);
    }

    // 3. Support Hovertank mixed queue: anti-nuke (1429) then Add Blink (1001) -> 1429 / 2430.
    {
        let mut ws = world_on(TerrainKind::IndustrialFloor, 504);
        let sh = ws
            .spawn_unit(
                TeamId(0),
                uid("support_hovertank"),
                Vec2Fx::from_ints(50, 50),
            )
            .unwrap();
        ws.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueAntiNuke {
                    launcher: sh,
                    count: 1,
                },
            },
            use_ab(sh, aid("gunship_install_blink"), None),
        ]);
        let mut ammo_done = None;
        let mut blink_done = None;
        for t in 2..=2500_u32 {
            ws.step_tick();
            if ammo_done.is_none() && ws.unit(sh).unwrap().stored_anti_nukes == 1 {
                ammo_done = Some(t);
            }
            if blink_done.is_none() && ws.unit(sh).unwrap().has_blink_upgrade {
                blink_done = Some(t);
            }
        }
        assert_eq!((ammo_done, blink_done), (Some(1429), Some(2430)));
    }
}

#[test]
fn t07_multiple_nuke_launches_preempt_and_resume_manufacturing() {
    let mut w = world_on(TerrainKind::IndustrialFloor, 701);
    let silo = w
        .spawn_unit(TeamId(0), uid("nuke_launcher"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    // Min range check: 259 px rejected, 260 px accepted.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueNukeMissile { silo, count: 2 },
    }]);
    w.step_ticks(6667);
    assert_eq!(w.unit(silo).unwrap().stored_nukes, 2);

    // 259 px east from (800, 800) -> (1059, 800): rejected.
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: px(1059.0, 800.0),
        },
    }]);
    assert_eq!(
        w.unit(silo).unwrap().stored_nukes,
        2,
        "259 px target must be rejected"
    );

    // Queue two launches (260 px and 261 px) back-to-back -> releases at +210 and +420.
    let base_tick = w.tick().0;
    w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: px(1060.0, 800.0),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: px(1061.0, 800.0),
            },
        },
    ]);
    assert_eq!(w.unit(silo).unwrap().stored_nukes, 0);
    let mut releases = Vec::new();
    for _ in 1..=430 {
        let before = w.projectiles().len();
        w.step_tick();
        if w.projectiles().len() > before {
            releases.push(w.tick().0 - base_tick);
        }
    }
    assert_eq!(releases, vec![210, 420]);

    // Build 1 on tick 1, Launch on tick 101 -> release at 310, build finishes at 3544.
    let mut w2 = world_on(TerrainKind::IndustrialFloor, 702);
    let silo2 = w2
        .spawn_unit(TeamId(0), uid("nuke_launcher"), Vec2Fx::from_ints(40, 40))
        .unwrap();
    // Pre-seed 1 stored nuke so we can queue BuildNuke on tick 1 and Launch on tick 101.
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueNukeMissile {
            silo: silo2,
            count: 1,
        },
    }]);
    w2.step_ticks(3333);
    assert_eq!(w2.unit(silo2).unwrap().stored_nukes, 1);

    let t0 = w2.tick().0;
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueNukeMissile {
            silo: silo2,
            count: 1,
        },
    }]);
    w2.step_ticks(99); // +100
    w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo: silo2,
            target: Vec2Fx::from_ints(100, 40),
        },
    }]); // +101
    let mut release_dt = None;
    let mut build_dt = None;
    for _ in 102..=3600 {
        let before_p = w2.projectiles().len();
        w2.step_tick();
        let dt = w2.tick().0 - t0;
        if release_dt.is_none() && w2.projectiles().len() > before_p {
            release_dt = Some(dt);
        }
        if build_dt.is_none() && w2.unit(silo2).unwrap().stored_nukes == 1 {
            build_dt = Some(dt);
        }
    }
    assert_eq!(release_dt, Some(310));
    assert_eq!(build_dt, Some(3544));
}

#[test]
fn t19_t20_cast_retains_route_and_phase_locked_cannot_move() {
    let scout = aid("launch_scout_bot");
    let start = px(1510.0, 2210.0);
    let move_goal = px(1910.0, 2210.0);
    let pod_target = px(1810.0, 2210.0);

    // Case 1 (T19): Move 1, Launch 2 -> waypoint retained on 2 and 106, x ≈ 1510.009 held through 106.
    {
        let mut w = world_on(TerrainKind::DeepWater, 1901);
        let naut = w.spawn_unit(TeamId(0), uid("nautilus"), start).unwrap();
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![naut],
                destination: move_goal,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step(&[use_ab(naut, scout, Some(pod_target))]); // tick 2
        let x2 = w.unit(naut).unwrap().pos.x.to_f64() * 20.0;
        assert!(
            (x2 - 1510.009).abs() < 0.01,
            "tick 2 must allow first step (~1510.009), got {x2}"
        );
        assert!(matches!(
            w.unit(naut).unwrap().order,
            UnitOrder::Move { .. }
        ));
        w.step_ticks(104); // tick 106 (completion at 106, lock persists through 106!)
        let x106 = w.unit(naut).unwrap().pos.x.to_f64() * 20.0;
        assert!(
            (x106 - x2).abs() < 0.005,
            "x must stay locked at {x2} through tick 106, got {x106}"
        );
        assert!(matches!(
            w.unit(naut).unwrap().order,
            UnitOrder::Move { .. }
        ));
        w.step_ticks(109); // tick 215
        let x215 = w.unit(naut).unwrap().pos.x.to_f64() * 20.0;
        assert!(
            x215 > 1550.0,
            "nautilus must resume retained Move after launch (got x215={x215})"
        );
    }

    // Case 2 (T20): Launch 1, Move 2 -> held at exact 1510.0 through 105 and 106, then moves.
    {
        let mut w = world_on(TerrainKind::DeepWater, 1902);
        let naut = w.spawn_unit(TeamId(0), uid("nautilus"), start).unwrap();
        w.step(&[use_ab(naut, scout, Some(pod_target))]); // tick 1
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![naut],
                destination: move_goal,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]); // tick 2
        w.step_ticks(104); // tick 106
        let x106 = w.unit(naut).unwrap().pos.x.to_f64() * 20.0;
        assert!(
            (x106 - 1510.0).abs() < 0.001,
            "launch 1 + move 2 must stay at 1510.0 through tick 106, got {x106}"
        );
        w.step_ticks(109); // tick 215
        let x215 = w.unit(naut).unwrap().pos.x.to_f64() * 20.0;
        assert!(
            x215 > 1550.0,
            "nautilus must execute retained Move after unlock (got x215={x215})"
        );
    }
}

#[test]
fn t23_bug_bee_explode_survives_stop_and_withdraws_explicitly() {
    let explode = rw_sim::specs::BUG_BEE_EXPLODE;

    // 1. Stop does NOT cancel Bug Bee's Explode fuse — completes at exact tick 61.
    {
        let mut w = world_on(TerrainKind::IndustrialFloor, 2301);
        let bee = w
            .spawn_unit(TeamId(0), uid("bug_bee"), Vec2Fx::from_ints(40, 40))
            .unwrap();
        // Unarmed enemy structure 70 px east (within 100 px ground blast, outside bee melee range).
        let target = w
            .spawn_unit(
                TeamId(1),
                uid("land_factory_t1"),
                Vec2Fx::new(
                    Fixed::from_int(40) + Fixed::from_ratio(70, 20),
                    Fixed::from_int(40),
                ),
            )
            .unwrap();
        let hp0 = w.unit(target).unwrap().hp;
        w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![bee],
                    stance: rw_types::Stance::HoldFire,
                },
            },
            use_ab(bee, explode, None),
        ]); // tick 1
        w.step_ticks(19); // tick 20
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop { units: vec![bee] },
        }]); // tick 21
        w.step_ticks(39); // tick 60
        assert!(w.unit(bee).is_some(), "bee must still be alive at tick 60");
        w.step_tick(); // tick 61
        assert!(
            w.unit(bee).is_none(),
            "bee must detonate at exact tick 61 even after Stop"
        );
        assert!(
            w.unit(target).unwrap().hp < hp0,
            "detonation must deal ground area damage"
        );
    }

    // 2. Explicit queue withdrawal cancels fuse cleanly with zero detonation and zero HP loss.
    {
        let mut w = world_on(TerrainKind::IndustrialFloor, 2302);
        let bee = w
            .spawn_unit(TeamId(0), uid("bug_bee"), Vec2Fx::from_ints(40, 40))
            .unwrap();
        let hp0 = w.unit(bee).unwrap().hp;
        w.step(&[use_ab(bee, explode, None)]);
        w.step_ticks(20);
        assert!(w.cancel_newest_work_item(TeamId(0), bee, |k| {
            matches!(k, ActionWorkKind::BugBeeExplode { .. })
        }));
        w.step_ticks(80);
        assert_eq!(w.unit(bee).unwrap().hp, hp0);
    }
}
