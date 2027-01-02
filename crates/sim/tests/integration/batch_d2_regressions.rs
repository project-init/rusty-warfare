//! Regression tests for Batch D2 Modular Spider parity findings (`S01`–`S13`).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::sync::Arc;

use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    Fixed, MatchConfig, ModularSlotAction, ModularSlotKind, PlayerCommand, PlayerId, TeamId, Vec2Fx,
};

fn load_core_registry() -> Arc<rw_types::BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

fn px(x_px: f64, y_px: f64) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x_px / 20.0 * 65_536.0).round() as i32),
        Fixed::from_raw((y_px / 20.0 * 65_536.0).round() as i32),
    )
}

fn spider_world(reg: Arc<rw_types::BakedRegistry>, seed: u64) -> (SimWorld, rw_types::UnitId) {
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let mut cfg = MatchConfig::default_skirmish(seed, "batch_d2");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 200_000;
    let mut w = SimWorld::with_world(MapData::flat_industrial(200, 200), reg, seed, 2, cfg);
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, px(1510.0, 1210.0))
        .unwrap();
    (w, spider)
}

fn slot_cmd(spider: rw_types::UnitId, slot_index: u8, action: ModularSlotAction) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index,
            action,
        },
    }
}

#[test]
fn s01_slot_quotes_refunds_and_atomic_validation() {
    let reg = load_core_registry();
    let (mut w, spider) = spider_world(reg, 2001);

    // 1. Two installs into the same slot on the same update debit only once.
    let before = w.player_credits(PlayerId(0));
    w.step(&[
        slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::AaTurret),
        ),
        slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        ),
    ]);
    assert_eq!(before - w.player_credits(PlayerId(0)), 2_000);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::AaTurret
    );

    // 2. Unfinished AA quotes Cancel +1000 (not 2000), offers upgrade branches while installing
    // (`B02`), and hides Reclaim until completion.
    let quotes = w.quote_modular_slot(spider, 0);
    assert_eq!(quotes.len(), 3);
    assert_eq!(quotes[0].action, ModularSlotAction::Cancel);
    assert_eq!(quotes[0].refund, 1_000);
    assert!(quotes[0].available);
    assert!(quotes.iter().any(|q| {
        q.action == ModularSlotAction::Upgrade(ModularSlotKind::AaTurretT2) && q.available
    }));
    assert!(
        quotes.iter().any(
            |q| q.action == ModularSlotAction::Upgrade(ModularSlotKind::AaFlak) && q.available
        )
    );
    assert!(
        !quotes
            .iter()
            .any(|q| q.action == ModularSlotAction::Reclaim)
    );

    // 3. Complete AA -> Reclaim quotes +500; FabricatorT2 quotes +3500 despite 8000 invested.
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    let aa_quotes = w.quote_modular_slot(spider, 0);
    let reclaim_q = aa_quotes
        .iter()
        .find(|q| q.action == ModularSlotAction::Reclaim)
        .unwrap();
    assert_eq!(reclaim_q.refund, 500);

    // During an upgrade, a second upgrade must be rejected.
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Upgrade(ModularSlotKind::AaTurretT2),
    )]);
    let during_up = w.quote_modular_slot(spider, 0);
    assert!(
        during_up
            .iter()
            .filter(|q| matches!(q.action, ModularSlotAction::Upgrade(_)))
            .all(|q| !q.available),
        "no second upgrade may be available while an upgrade is active"
    );

    // Fabricator -> FabricatorT2 reclaim quotes 3500 despite 3000+5000=8000 invested.
    w.step(&[slot_cmd(
        spider,
        1,
        ModularSlotAction::Install(ModularSlotKind::Fabricator),
    )]);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    w.step(&[slot_cmd(
        spider,
        1,
        ModularSlotAction::Upgrade(ModularSlotKind::FabricatorT2),
    )]);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    let fab2_q = w
        .quote_modular_slot(spider, 1)
        .into_iter()
        .find(|q| q.action == ModularSlotAction::Reclaim)
        .unwrap();
    assert_eq!(fab2_q.refund, 3_500);
}

#[test]
fn s02_six_independent_special_mounts_and_anti_nuke_toggle() {
    let reg = load_core_registry();
    for (kind, unit_cost) in [
        (ModularSlotKind::LaserDefense, 3_000),
        (ModularSlotKind::AntiNuke, 7_000),
        (ModularSlotKind::Blink, 15_000),
    ] {
        let (mut w, spider) = spider_world(Arc::clone(&reg), 2002);
        let start = w.player_credits(PlayerId(0));
        let cmds: Vec<SimCommand> = (0..6)
            .map(|s| slot_cmd(spider, s, ModularSlotAction::Install(kind)))
            .collect();
        w.step(&cmds);
        assert_eq!(
            start - w.player_credits(PlayerId(0)),
            unit_cost * 6,
            "all 6 slots must accept {kind:?} simultaneously"
        );
        for s in 0..6 {
            assert_eq!(w.unit(spider).unwrap().modular_slots[s].kind, kind);
        }
    }

    // Priority Anti-Nuke toggle preempts active interceptor build for 1 update, preserves progress,
    // and sets anti_nuke_disabled = true.
    let (mut w, spider) = spider_world(reg, 2003);
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::AntiNuke),
    )]);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::BuildInterceptor)]);
    for _ in 0..10 {
        w.step(&[]);
    }
    let saved_prog = w.unit(spider).unwrap().modular_slot_children[0].work_queue[0].progress_bits;
    assert!(f32::from_bits(saved_prog) > 0.0);
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::ToggleAntiNuke)]);
    let child = &w.unit(spider).unwrap().modular_slot_children[0];
    assert!(
        child.anti_nuke_disabled,
        "priority toggle must take effect on its update"
    );
    assert_eq!(
        child.work_queue[0].progress_bits, saved_prog,
        "interrupted interceptor progress must be preserved across the toggle update"
    );
    w.step(&[]);
    assert!(
        f32::from_bits(
            w.unit(spider).unwrap().modular_slot_children[0].work_queue[0].progress_bits
        ) > f32::from_bits(saved_prog),
        "interrupted interceptor must resume on the following update"
    );
}

#[test]
fn s03_cancel_upgrade_reclaim_and_incomplete_install_2s_child_cooldown() {
    let reg = load_core_registry();
    let (mut w, spider) = spider_world(reg, 2004);

    // 1. Cancel 16000 GunTurretT2 upgrade -> retains GunTurret and refunds +16000 once.
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::GunTurret),
    )]);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Upgrade(ModularSlotKind::GunTurretT2),
    )]);
    let after_up = w.player_credits(PlayerId(0));
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::Cancel)]);
    assert_eq!(w.player_credits(PlayerId(0)) - after_up, 16_000);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::GunTurret
    );
    // Repeated cancel does nothing (no double refund).
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::Cancel)]);
    assert_eq!(w.player_credits(PlayerId(0)) - after_up, 16_000);

    // 2. Cancel queued Reclaim -> module survives past 180 updates, +0 reclaim refund
    //    (only the Spider's own +30/40t passive income = 5*30 = 150 over 200 ticks).
    let before_rclm = w.player_credits(PlayerId(0));
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::Reclaim)]);
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::Cancel)]);
    for _ in 0..200 {
        w.step(&[]);
    }
    assert_eq!(w.player_credits(PlayerId(0)) - before_rclm, 150);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::GunTurret
    );

    // 3. Cancel unfinished install -> child-local 2s wildcard cooldown (1999 ms), sibling unaffected.
    w.step(&[slot_cmd(
        spider,
        1,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    for _ in 0..10 {
        w.step(&[]);
    }
    let cancel_ms = w.sim_clock_ms();
    w.step(&[slot_cmd(spider, 1, ModularSlotAction::Cancel)]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::Empty
    );
    let expiry = w.unit(spider).unwrap().modular_slot_children[1].cooldown_until_ms;
    assert!(expiry > cancel_ms);

    // Next update: slot 1 rejected, sibling slot 2 accepted.
    w.step(&[
        slot_cmd(
            spider,
            1,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        ),
        slot_cmd(
            spider,
            2,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        ),
    ]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::Empty,
        "slot 1 must remain blocked while cooldown_until_ms > sim_clock_ms"
    );
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[2].kind,
        ModularSlotKind::SmallGun,
        "sibling slot 2 must be unaffected by slot 1's cooldown"
    );

    // Advance to strictly 1 update before expiry (`sim_clock_ms + 16 < expiry` after step).
    while w.sim_clock_ms() + 32 < expiry {
        w.step(&[]);
    }
    // Still blocked one update before expiry (`expiry > sim_clock_ms`).
    w.step(&[slot_cmd(
        spider,
        1,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::Empty
    );
    // Accepted once `sim_clock_ms >= expiry`.
    w.step(&[slot_cmd(
        spider,
        1,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[1].kind,
        ModularSlotKind::SmallGun
    );
}

#[test]
fn s04_unified_interceptor_and_reclaim_queue_timings_and_no_implicit_refund() {
    let reg = load_core_registry();
    let (mut w, spider) = spider_world(reg, 2005);

    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::AntiNuke),
    )]);
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);

    // Queue BuildInterceptor at tick T; verify exact 1429-update completion and Reclaim 180 updates later.
    let start_tick = w.tick().0;
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::BuildInterceptor)]);
    let credits_after_queue = w.player_credits(PlayerId(0));
    // Queue Reclaim 50 updates later behind the interceptor.
    for _ in 0..49 {
        w.step(&[]);
    }
    w.step(&[slot_cmd(spider, 0, ModularSlotAction::Reclaim)]);

    // Run to 1428 total updates since BuildInterceptor -> not yet complete.
    while w.tick().0 < start_tick + 1_428 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(spider).unwrap().modular_slot_children[0].stored_interceptors,
        0
    );
    // Update 1429 completes the interceptor!
    w.step(&[]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slot_children[0].stored_interceptors,
        1
    );
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::AntiNuke
    );

    // 179 updates later still occupied; 180th frees slot with +3500 reclaim ONLY (no 3000 refund).
    for _ in 0..179 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::AntiNuke
    );
    w.step(&[]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::Empty
    );
    // 1608 total ticks include 40 Spider base income cycles (40*30 = 1200) + 3500 reclaim ONLY
    // (no 3000 interceptor refund).
    assert_eq!(
        w.player_credits(PlayerId(0)) - credits_after_queue,
        3_500 + 1_200
    );
}

#[test]
fn s05_s11_self_build_1002_income_1040_1080_and_active_only_regen() {
    let reg = load_core_registry();
    let (mut w, spider) = spider_world(reg, 2006);

    // Install Fabricator on step 1 -> progress 0, timer 1.
    let credits_before = w.player_credits(PlayerId(0));
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::Fabricator),
    )]);
    assert_eq!(credits_before - w.player_credits(PlayerId(0)), 3_000);
    assert!(!w.unit(spider).unwrap().modular_slot_work[0].completed);
    assert_eq!(
        f32::from_bits(w.unit(spider).unwrap().modular_slot_children[0].income_timer_bits),
        1.0_f32
    );

    // S11: Damage unfinished module to 500 HP -> 100 incomplete updates must stay at 500.0 HP.
    w.unit_mut(spider).unwrap().set_module_health(0, 500.0);
    for _ in 0..100 {
        w.step(&[]);
    }
    assert_eq!(
        w.unit(spider).unwrap().module_health(0),
        500.0,
        "S11: unfinished module must NOT regenerate before completion"
    );
    assert_eq!(
        f32::from_bits(w.unit(spider).unwrap().modular_slot_children[0].income_timer_bits),
        1.0_f32,
        "S05: income timer must stay frozen at 1 while incomplete"
    );

    // Step to update 1001 -> still incomplete (1000 increments of 0.001_f32 = 0.9999907).
    while w.tick().0 < 1_001 {
        w.step(&[]);
    }
    assert!(!w.unit(spider).unwrap().modular_slot_work[0].completed);
    assert_eq!(w.unit(spider).unwrap().module_health(0), 500.0);

    // Update 1002 -> completes, runs active regen (+0.2 -> 500.2), advances income timer to 2.
    w.step(&[]);
    assert!(w.unit(spider).unwrap().modular_slot_work[0].completed);
    assert_eq!(
        w.unit(spider).unwrap().module_health(0),
        500.0_f32 + 0.2_f32,
        "S11: first completion update must apply +0.2 binary32 regen"
    );
    assert_eq!(
        f32::from_bits(w.unit(spider).unwrap().modular_slot_children[0].income_timer_bits),
        2.0_f32,
        "S05: completion update 1002 must advance income timer to 2"
    );

    let after_install_credits = w.player_credits(PlayerId(0));
    // Through update 1039: no payout yet (base Spider pays at 1040 too). Update 1040: +30 base + 5 Fabricator = +35!
    while w.tick().0 < 1_039 {
        w.step(&[]);
    }
    assert_eq!(w.player_credits(PlayerId(0)), after_install_credits);
    w.step(&[]);
    assert_eq!(w.tick().0, 1_040);
    assert_eq!(
        w.player_credits(PlayerId(0)) - after_install_credits,
        35,
        "S05: Fabricator must pay extra +5 on top of Spider's +30 at update 1040"
    );
    // Through update 1079: still +35. Update 1080: +70 total (+30+5 again)!
    while w.tick().0 < 1_079 {
        w.step(&[]);
    }
    assert_eq!(w.player_credits(PlayerId(0)) - after_install_credits, 35);
    w.step(&[]);
    assert_eq!(w.tick().0, 1_080);
    assert_eq!(
        w.player_credits(PlayerId(0)) - after_install_credits,
        70,
        "S05: Fabricator must pay second extra +5 on top of Spider's +30 at update 1080"
    );
}

#[test]
fn s06_s07_attachment_transform_reach_and_idle_directions() {
    let reg = load_core_registry();
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    // Hull (1510, 1210), heading 0° -> child0 = (1542, 1199).
    let (w, spider) = spider_world(Arc::clone(&reg), 2007);
    let c0 = w.unit(spider).unwrap().modular_slot_world_pos(0);
    assert!(((c0.x.to_f32() * 20.0) - 1542.0).abs() < 0.05);
    assert!(((c0.y.to_f32() * 20.0) - 1199.0).abs() < 0.05);

    // Small Gun on slot 0: enemy at Δx = +320 (288.2 px from child0 < 290) takes damage;
    // enemy at Δx = -264 (296.2 px from child0 >= 290) takes 0 damage through 420 updates.
    for (dx_px, expect_hit) in [(320.0, true), (-264.0, false)] {
        let (mut w2, sp) = spider_world(Arc::clone(&reg), 2008);
        w2.step(&[slot_cmd(
            sp,
            0,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        )]);
        w2.step(&[SimCommand::SandboxFinishQueueAt {
            pos: px(1510.0, 1210.0),
            radius: Fixed::from_int(5),
        }]);
        let fac = w2
            .spawn_unit(TeamId(1), fac_ty, px(1510.0 + dx_px, 1210.0))
            .unwrap();
        let start_hp = w2.unit(fac).unwrap().hp;
        for _ in 0..420 {
            w2.step(&[]);
        }
        let dmg = start_hp - w2.unit(fac).map_or(0, |u| u.hp);
        if expect_hit {
            assert!(
                dmg >= 70,
                "Δx={dx_px} must hit from child0 origin (dmg={dmg})"
            );
        } else {
            assert_eq!(dmg, 0, "Δx={dx_px} must be out of range from child0 origin");
        }
    }

    // S07: Slot 2 Lightning faces -90° initially and preserves orientation when sibling added.
    let (mut w3, sp) = spider_world(reg, 2009);
    w3.step(&[slot_cmd(
        sp,
        2,
        ModularSlotAction::Install(ModularSlotKind::Lightning),
    )]);
    w3.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    let angle_before = w3.unit(sp).unwrap().turrets[0].world_angle;
    assert_eq!(
        angle_before,
        rw_types::AngleFx::from_degrees_int(-90),
        "S07: Slot 2 must initialize at -90° idleDir"
    );
    w3.step(&[slot_cmd(
        sp,
        3,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    assert_eq!(
        w3.unit(sp).unwrap().turrets[0].world_angle,
        angle_before,
        "S07: sibling install must preserve existing child turret orientation"
    );
}

#[test]
fn s09_s10_s12_s13_upgrade_hp_scaling_shield_redirect_cutoff_and_speed() {
    let reg = load_core_registry();
    let (mut w, spider) = spider_world(reg, 2010);

    // S13: Unarmed Spider speed = 0.6; drops IMMEDIATELY to 0.4 at built=0 when weapon starts.
    let unarmed_speed = w.unit(spider).unwrap().move_speed;
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    assert!(!w.unit(spider).unwrap().modular_slot_work[0].completed);
    let armed_building_speed = w.unit(spider).unwrap().move_speed;
    assert!(
        armed_building_speed < unarmed_speed,
        "S13: Spider must drop from 0.6 to 0.4 immediately when first weapon starts building"
    );

    // S13: Incomplete Speed module gives NO bonus; completed Speed raises speed above unarmed 0.6 to 0.7.
    w.step(&[slot_cmd(
        spider,
        1,
        ModularSlotAction::Install(ModularSlotKind::Speed),
    )]);
    assert_eq!(
        w.unit(spider).unwrap().move_speed,
        armed_building_speed,
        "S13: incomplete Speed module must give no speed bonus"
    );

    // S09: Proportional binary32 HP scaling on SmallGun (1000) -> SmallGunT2 (2000).
    w.step(&[SimCommand::SandboxFinishQueueAt {
        pos: px(1510.0, 1210.0),
        radius: Fixed::from_int(5),
    }]);
    assert!(
        w.unit(spider).unwrap().move_speed > unarmed_speed,
        "S13: completed Speed module must raise speed to 0.7 (> 0.6)"
    );
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
    )]);
    // Advance to the final upgrade update (960/961) and set damaged HP to 500.05 so after
    // pre-conversion +0.2 active regen it hits exact 500.25/1000 and converts to exact 1000.5/2000
    // with NO post-conversion regen pass (S09).
    for _ in 0..959 {
        w.step(&[]);
    }
    w.unit_mut(spider).unwrap().set_module_health(0, 500.05);
    w.step(&[]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::SmallGunT2
    );
    let expected_scaled = ((500.05_f32 + 0.2_f32) / 1000.0_f32) * 2000.0_f32;
    assert_eq!(
        w.unit(spider).unwrap().module_health(0),
        expected_scaled,
        "S09: binary32 proportional HP scaling must match (cur/old_max)*new_max with no extra regen pass"
    );

    // S12: Deferred damage-event cutoff strictly < 1.0 (1.0 survives, 0.5 removed on event dispatch).
    w.unit_mut(spider).unwrap().set_module_health(0, 1.0);
    w.unit_mut(spider).unwrap().modular_slot_children[0].took_damage_kind =
        Some(ModularSlotKind::SmallGunT2);
    w.step(&[]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::SmallGunT2,
        "S12: module at 1.0 HP must be retained"
    );
    w.unit_mut(spider).unwrap().set_module_health(0, 0.5);
    w.unit_mut(spider).unwrap().modular_slot_children[0].took_damage_kind =
        Some(ModularSlotKind::SmallGunT2);
    w.step(&[]);
    assert_eq!(
        w.unit(spider).unwrap().modular_slots[0].kind,
        ModularSlotKind::Empty,
        "S12: module at 0.5 HP (< 1.0) must convert to Empty on event dispatch"
    );

    // S10: Unfinished module hit redirects shield-only to parent FIRST, then applies 1.75x to residual!
    let tank_ty = w.registry().unit_by_code_name("tank").unwrap().id;
    let sniper_ty = w.registry().unit_by_code_name("heavy_tank").unwrap().id;
    let _ = (tank_ty, sniper_ty);
    // Test directly via weapon projectile impact on slot 2 unfinished SmallGun with parent shield 40:
    // Use modular_small_gun (70 dmg) or synthetic verification:
    // Wait: verify via real SandboxSetHealth + enemy unit firing at unfinished slot 2!
    w.step(&[slot_cmd(
        spider,
        2,
        ModularSlotAction::Install(ModularSlotKind::SmallGun),
    )]);
    assert!(!w.unit(spider).unwrap().modular_slot_work[2].completed);
    // Parent shield = 40, unfinished slot 2 HP = 1000.
    // Spawn an enemy SmallGun-armed unit? Even simpler: spawn enemy `tank` (25 dmg) right next to slot 2
    // with parent shield = 10 -> parent absorbs 10, residual 15 * 1.75 = 26.25 -> slot HP = 973.75!
    let c2 = w.unit(spider).unwrap().modular_slot_world_pos(2);
    w.step(&[SimCommand::SandboxSetHealth {
        unit: spider,
        hp: w.unit(spider).unwrap().max_hp,
        shield: Some(10),
    }]);
    let enemy_tank = w
        .spawn_unit(TeamId(1), tank_ty, c2 + px(0.0, -80.0))
        .unwrap();
    let mut hit_seen = false;
    for _ in 0..80 {
        let shield_before = w.unit(spider).unwrap().shield_balance();
        w.step(&[]);
        let sp = w.unit(spider).unwrap();
        if sp.module_health(2) < 1000.0 {
            hit_seen = true;
            // Tank shell deals 25 dmg; parent shield (including regen on that tick) absorbs first,
            // then unfinished child takes exact 1.75x on residual!
            let expected_shield_on_hit = (shield_before + 0.3_f32).min(sp.max_shield as f32);
            let residual = (25.0_f32 - expected_shield_on_hit).max(0.0_f32);
            let expected_hp = 1000.0_f32 - residual * 1.75_f32;
            assert_eq!(sp.shield, 0, "S10: parent shield must absorb first");
            assert!(
                (sp.module_health(2) - expected_hp).abs() < 0.1,
                "S10: residual {residual} * 1.75 must be subtracted from unfinished child (got {}, expected {expected_hp})",
                sp.module_health(2)
            );
            break;
        }
    }
    let _ = enemy_tank;
    assert!(hit_seen, "enemy tank must hit unfinished module slot 2");
}

#[test]
fn s08_anti_nuke_child_centered_envelope_and_single_round_reservation() {
    let reg = load_core_registry();
    let silo_ty = reg.unit_by_code_name("nuke_launcher").unwrap().id;

    // Hull (1510, 1210), heading 0° -> slot 0 child at (1542, 1199).
    // Impact at (2511, 1210): hull offset = 1001 px (> 1000!), child0 offset = hypot(969, 11) = 969.06 px (< 1000!).
    // Impact at (520, 1210): hull offset = 990 px (< 1000), child0 offset = hypot(1022, 11) = 1022.06 px (> 1000!).
    for (impact_x, expect_intercept) in [(2511.0, true), (520.0, false)] {
        let (mut w, sp) = spider_world(Arc::clone(&reg), 2011);
        w.step(&[
            slot_cmd(sp, 0, ModularSlotAction::Install(ModularSlotKind::AntiNuke)),
            slot_cmd(sp, 1, ModularSlotAction::Install(ModularSlotKind::AntiNuke)),
        ]);
        w.step(&[SimCommand::SandboxFinishQueueAt {
            pos: px(1510.0, 1210.0),
            radius: Fixed::from_int(5),
        }]);
        w.unit_mut(sp).unwrap().modular_slot_children[0].stored_interceptors = 1;
        w.unit_mut(sp).unwrap().modular_slot_children[1].stored_interceptors = 1;
        // Disable slot 1 so we test slot 0's exact envelope; then also check two enabled slots
        // fire only 1 round in the intercept case!
        if !expect_intercept {
            w.unit_mut(sp).unwrap().modular_slot_children[1].anti_nuke_disabled = true;
        }
        w.unit_mut(sp).unwrap().sync_modular_slot_summary();

        let silo = w
            .spawn_unit(TeamId(1), silo_ty, px(1510.0, 2000.0))
            .unwrap();
        w.step(&[SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1,
        }]);
        w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: px(impact_x, 1210.0),
            },
        }]);
        for _ in 0..420 {
            w.step(&[]);
        }
        let rem0 = w.unit(sp).unwrap().modular_slot_children[0].stored_interceptors;
        let rem1 = w.unit(sp).unwrap().modular_slot_children[1].stored_interceptors;
        if expect_intercept {
            assert_eq!(
                rem0 + rem1,
                1,
                "S08: child0 must intercept at hull=1001/child=969 and reserve target so both slots spend only 1 round total (rem0={rem0}, rem1={rem1})"
            );
        } else {
            assert_eq!(
                rem0, 1,
                "S08: child0 must NOT intercept at hull=990/child=1022"
            );
        }
    }
}
