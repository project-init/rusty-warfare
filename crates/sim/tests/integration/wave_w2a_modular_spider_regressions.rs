//! Comprehensive regression suite for Wave W2A Modular Spider parity (`B02`, `I04`, `A01`, `I10`, `A06`).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::assert_is_empty
)]

use std::collections::BTreeSet;
use std::sync::Arc;

use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    AbilityEffect, AbilityId, Fixed, MatchConfig, ModularSlotAction, ModularSlotCancelKind,
    ModularSlotKind, OrderId, PlayerCommand, PlayerId, ProjectileId, RoutePolicy, SimChecksums,
    TeamId, UnitId, Vec2Fx,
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

fn world_with_spider(
    reg: Arc<rw_types::BakedRegistry>,
    width: u16,
    height: u16,
    spider_pos_px: (f64, f64),
    seed: u64,
) -> (SimWorld, UnitId) {
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let mut cfg = MatchConfig::default_skirmish(seed, "wave_w2a");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 1_000_000;
    let mut w = SimWorld::with_world(MapData::flat_industrial(width, height), reg, seed, 2, cfg);
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, px(spider_pos_px.0, spider_pos_px.1))
        .unwrap();
    (w, spider)
}

fn slot_cmd(spider: UnitId, slot_index: u8, action: ModularSlotAction) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index,
            action,
        },
    }
}

fn blink_ability_id(w: &SimWorld, spider: UnitId) -> AbilityId {
    let ut = w.unit(spider).unwrap().unit_type;
    w.unit_abilities(ut)
        .find(|a| a.effect_kind() == AbilityEffect::Blink)
        .expect("modular spider blink ability")
        .id
}

fn blink_cmd(spider: UnitId, ability: AbilityId, target: Vec2Fx) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability,
            target_point: Some(target),
            target_unit: None,
        },
    }
}

fn exact_hp(u: &rw_sim::UnitState) -> f32 {
    f32::from_bits(u.hp_f32_bits())
}

// ================================================================================================
// B02 — Early Attached Child Actions & Early Blink Across All 6 Slots
// ================================================================================================

#[test]
fn b02_early_upgrades_interceptor_toggle_and_speed_across_all_6_slots() {
    let reg = load_core_registry();

    // All 5 upgrade branches across all 6 physical sockets queued while installing (age 50).
    let upgrade_branches: [(ModularSlotKind, ModularSlotKind, i32, i32, u32); 5] = [
        (
            ModularSlotKind::SmallGun,
            ModularSlotKind::SmallGunT2,
            700,
            3_000,
            961,
        ),
        (
            ModularSlotKind::GunTurret,
            ModularSlotKind::GunTurretT2,
            2_000,
            16_000,
            961,
        ),
        (
            ModularSlotKind::AaTurret,
            ModularSlotKind::AaTurretT2,
            2_000,
            16_000,
            961,
        ),
        (
            ModularSlotKind::AaTurret,
            ModularSlotKind::AaFlak,
            2_000,
            10_000,
            961,
        ),
        (
            ModularSlotKind::Fabricator,
            ModularSlotKind::FabricatorT2,
            3_000,
            5_000,
            480,
        ),
    ];

    for slot_idx in 0_u8..6 {
        for &(base_kind, upg_kind, base_cost, upg_cost, upg_ticks) in &upgrade_branches {
            let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 100);
            let start_credits = w.player_credits(PlayerId(0));

            w.step(&[slot_cmd(
                spider,
                slot_idx,
                ModularSlotAction::Install(base_kind),
            )]);
            assert_eq!(w.player_credits(PlayerId(0)), start_credits - base_cost);
            assert!(w.can_execute_modular_slot_action(
                spider,
                slot_idx,
                ModularSlotAction::Upgrade(upg_kind)
            ));
            assert!(
                w.modular_slot_action_quote(spider, slot_idx, ModularSlotAction::Reclaim)
                    .is_none(),
                "Reclaim must stay hidden while slot {slot_idx} is installing"
            );

            w.step_ticks(49);
            assert!(!w.unit(spider).unwrap().modular_slot_work[usize::from(slot_idx)].completed);

            // Queue upgrade while installing at age 50.
            let credits_before_upg = w.player_credits(PlayerId(0));
            w.step(&[slot_cmd(
                spider,
                slot_idx,
                ModularSlotAction::Upgrade(upg_kind),
            )]);
            assert_eq!(
                w.player_credits(PlayerId(0)),
                credits_before_upg - upg_cost,
                "early upgrade on slot {slot_idx} ({upg_kind:?}) must debit immediately"
            );
            // Second upgrade must be blocked while queue is non-empty.
            assert!(!w.can_execute_modular_slot_action(
                spider,
                slot_idx,
                ModularSlotAction::Upgrade(upg_kind)
            ));

            // Queued upgrade must remain at zero progress until self-build completes on tick 1002.
            w.step_ticks(950); // total 1001 ticks since install (still incomplete)
            {
                let u = w.unit(spider).unwrap();
                assert!(!u.modular_slot_work[usize::from(slot_idx)].completed);
                assert_eq!(
                    u.modular_slot_children[usize::from(slot_idx)].work_queue[0].progress_bits,
                    0
                );
            }

            // Tick 1002 finishes self-build AND starts upgrade tick 1.
            w.step_ticks(1);
            {
                let u = w.unit(spider).unwrap();
                assert!(u.modular_slot_work[usize::from(slot_idx)].completed);
                assert_eq!(u.modular_slots[usize::from(slot_idx)].kind, base_kind);
                assert!(
                    u.modular_slot_children[usize::from(slot_idx)].work_queue[0].progress_bits > 0
                );
            }

            // Run until upgrade completes cleanly into the ordinary completed upgraded archetype.
            w.step_ticks(u64::from(upg_ticks) + 5);
            let u = w.unit(spider).unwrap();
            assert_eq!(
                u.modular_slots[usize::from(slot_idx)].kind,
                upg_kind,
                "slot {slot_idx} must convert to {upg_kind:?}"
            );
            assert!(u.modular_slot_work[usize::from(slot_idx)].completed);
            assert!(
                u.modular_slot_children[usize::from(slot_idx)]
                    .work_queue
                    .is_empty()
            );
        }

        // Anti-Nuke: queue BuildInterceptor AND ToggleAntiNuke during installation on all 6 slots.
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 200);
        w.step(&[slot_cmd(
            spider,
            slot_idx,
            ModularSlotAction::Install(ModularSlotKind::AntiNuke),
        )]);
        assert!(w.can_execute_modular_slot_action(
            spider,
            slot_idx,
            ModularSlotAction::BuildInterceptor
        ));
        assert!(w.can_execute_modular_slot_action(
            spider,
            slot_idx,
            ModularSlotAction::ToggleAntiNuke
        ));
        w.step_ticks(49);
        let credits_before_ammo = w.player_credits(PlayerId(0));
        w.step(&[
            slot_cmd(spider, slot_idx, ModularSlotAction::BuildInterceptor),
            slot_cmd(spider, slot_idx, ModularSlotAction::ToggleAntiNuke),
        ]);
        assert_eq!(
            w.player_credits(PlayerId(0)),
            credits_before_ammo - 3_000,
            "early BuildInterceptor must debit 3000 immediately on slot {slot_idx}"
        );
        // Stay waiting until completion tick 1002.
        w.step_ticks(950);
        {
            let c = &w.unit(spider).unwrap().modular_slot_children[usize::from(slot_idx)];
            assert!(!c.anti_nuke_disabled);
            assert_eq!(c.stored_interceptors, 0);
        }
        // Tick 1002: completion executes priority ToggleAntiNuke first.
        w.step_ticks(1);
        {
            let c = &w.unit(spider).unwrap().modular_slot_children[usize::from(slot_idx)];
            assert!(
                c.anti_nuke_disabled,
                "queued toggle must apply on slot {slot_idx} completion"
            );
            assert_eq!(c.stored_interceptors, 0);
        }
        // Next 1435 ticks finish interceptor construction.
        w.step_ticks(1_435);
        {
            let c = &w.unit(spider).unwrap().modular_slot_children[usize::from(slot_idx)];
            assert_eq!(
                c.stored_interceptors, 1,
                "queued interceptor must deliver on slot {slot_idx}"
            );
            assert!(c.work_queue.is_empty());
        }
    }

    // Ordinary Speed install completes cleanly at 1.0 and grants 0.7 chassis speed.
    let (mut w, spider) = world_with_spider(reg, 128, 72, (610.0, 610.0), 300);
    let unarmed_speed = w.unit(spider).unwrap().base_move_speed;
    w.step(&[slot_cmd(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::Speed),
    )]);
    w.step_ticks(1_000);
    assert!(!w.unit(spider).unwrap().modular_slot_work[0].completed);
    assert_eq!(w.unit(spider).unwrap().modular_speed_modules, 0);
    w.step_ticks(1);
    let u = w.unit(spider).unwrap();
    assert!(u.modular_slot_work[0].completed);
    assert_eq!(u.modular_speed_modules, 1);
    assert!(u.base_move_speed > unarmed_speed);
}

#[test]
fn b02_early_blink_all_24_cases_and_6_completed_controls() {
    let reg = load_core_registry();
    let dest = px(910.0, 610.0);

    // 24 early Blink cases (6 slots x ages 50, 950, 999, 1000) + 6 completed controls (age 1200).
    let age_expected_tick: [(u64, u64); 5] = [
        (50, 1_162),
        (950, 262),
        (999, 213),
        (1_000, 212),
        (1_200, 211),
    ];

    for slot_idx in 0_u8..6 {
        for &(age, expected_move_tick) in &age_expected_tick {
            let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 400);
            let ab = blink_ability_id(&w, spider);
            assert!(!w.can_queue_modular_blink(spider, Some(dest)));

            // Install Blink on tick 1 and advance `age - 1` more ticks so age ticks have elapsed.
            w.step(&[slot_cmd(
                spider,
                slot_idx,
                ModularSlotAction::Install(ModularSlotKind::Blink),
            )]);
            w.step_ticks(age - 1);

            assert!(
                w.can_queue_modular_blink_on_slot(spider, slot_idx, Some(dest)),
                "slot {slot_idx} at age {age} must accept Blink"
            );
            assert!(w.can_queue_modular_blink(spider, Some(dest)));

            // Issue Blink on probe tick 1 and measure the exact tick when spider moves from 610 -> 910.
            let mut moved_tick = None;
            for t in 1..=1_400_u64 {
                if t == 1 {
                    w.step(&[blink_cmd(spider, ab, dest)]);
                    if age < 1_002 {
                        assert!(
                            w.modular_slot_has_queued_blink(spider, slot_idx),
                            "slot {slot_idx} age {age} must persist queued Blink"
                        );
                        // Duplicate early Blink on the same slot must be rejected.
                        assert!(!w.can_queue_modular_blink_on_slot(spider, slot_idx, Some(dest)));
                        // Cooldown must NOT start until execution on completion tick.
                        assert_eq!(w.modular_slot_blink_cooldown_ms(spider, slot_idx), 0);
                    }
                } else {
                    w.step_ticks(1);
                }
                let x_px = f64::from(w.unit(spider).unwrap().pos.x.to_raw()) / 65_536.0 * 20.0;
                if (x_px - 910.0).abs() < 0.5 {
                    moved_tick = Some(t);
                    break;
                }
            }
            assert_eq!(
                moved_tick,
                Some(expected_move_tick),
                "slot {slot_idx} age {age} must teleport on exact tick {expected_move_tick}"
            );
            assert!(!w.modular_slot_has_queued_blink(spider, slot_idx));
            assert!(
                w.modular_slot_blink_cooldown_ms(spider, slot_idx) > 0,
                "30s per-slot cooldown must be active after Blink execution"
            );
        }
    }

    // Cancelling an installing Blink slot with a queued Blink must drop the Blink so the spider stays put.
    {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 401);
        let ab = blink_ability_id(&w, spider);
        w.step(&[slot_cmd(
            spider,
            2,
            ModularSlotAction::Install(ModularSlotKind::Blink),
        )]);
        w.step_ticks(49);
        w.step(&[blink_cmd(spider, ab, dest)]);
        assert!(w.modular_slot_has_queued_blink(spider, 2));
        w.step(&[slot_cmd(spider, 2, ModularSlotAction::Cancel)]);
        assert!(!w.modular_slot_has_queued_blink(spider, 2));
        w.step_ticks(1_300);
        let x_px = f64::from(w.unit(spider).unwrap().pos.x.to_raw()) / 65_536.0 * 20.0;
        assert!(
            (x_px - 610.0).abs() < 0.5,
            "cancelled Blink must not teleport"
        );
    }

    // Out-of-range (>700 px from socket) target is rejected.
    {
        let (mut w, spider) = world_with_spider(reg, 128, 72, (610.0, 610.0), 402);
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::Blink),
        )]);
        w.step_ticks(50);
        assert!(!w.can_queue_modular_blink_on_slot(spider, 0, Some(px(1_600.0, 610.0))));
    }
}

#[test]
fn b02_cancel_refund_save_load_and_replay_determinism() {
    let reg = load_core_registry();

    // Exact once-only cancel refunds for unfinished slots with queued work:
    // SmallGun (700) + SmallGunT2 (3000) = 3700
    // AaTurret (declared 1000, paid 2000) + AaTurretT2 (16000) = 17000
    // AntiNuke (7000) + BuildInterceptor (3000) = 10000
    let cancel_cases: [(ModularSlotKind, ModularSlotAction, i32); 3] = [
        (
            ModularSlotKind::SmallGun,
            ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
            3_700,
        ),
        (
            ModularSlotKind::AaTurret,
            ModularSlotAction::Upgrade(ModularSlotKind::AaTurretT2),
            17_000,
        ),
        (
            ModularSlotKind::AntiNuke,
            ModularSlotAction::BuildInterceptor,
            10_000,
        ),
    ];
    for (base_kind, queued_action, expected_refund) in cancel_cases {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 500);
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Install(base_kind))]);
        w.step_ticks(20);
        w.step(&[slot_cmd(spider, 0, queued_action)]);
        let quote = w
            .modular_slot_action_quote(spider, 0, ModularSlotAction::Cancel)
            .expect("cancel quote");
        assert_eq!(quote.refund, expected_refund);
        let before = w.player_credits(PlayerId(0));
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Cancel)]);
        assert_eq!(w.player_credits(PlayerId(0)) - before, expected_refund);
        assert_eq!(
            w.unit(spider).unwrap().modular_slots[0].kind,
            ModularSlotKind::Empty
        );
        // Second cancel must be a no-op (never double-refunds).
        let after_first = w.player_credits(PlayerId(0));
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Cancel)]);
        assert_eq!(w.player_credits(PlayerId(0)), after_first);
    }

    // CancelKind while installing pops ONLY the queued upgrade and keeps base installation alive.
    {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 501);
        w.step(&[slot_cmd(
            spider,
            1,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        )]);
        w.step_ticks(50);
        w.step(&[slot_cmd(
            spider,
            1,
            ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
        )]);
        let before = w.player_credits(PlayerId(0));
        w.step(&[slot_cmd(
            spider,
            1,
            ModularSlotAction::CancelKind(ModularSlotCancelKind::Upgrade(
                ModularSlotKind::SmallGunT2,
            )),
        )]);
        assert_eq!(w.player_credits(PlayerId(0)) - before, 3_000);
        assert_eq!(
            w.unit(spider).unwrap().modular_slots[1].kind,
            ModularSlotKind::SmallGun
        );
        assert!(!w.unit(spider).unwrap().modular_slot_work[1].completed);
        w.step_ticks(960);
        let u = w.unit(spider).unwrap();
        assert_eq!(u.modular_slots[1].kind, ModularSlotKind::SmallGun);
        assert!(u.modular_slot_work[1].completed);
    }

    // Save/load mid-install-queue AND replay determinism check (`SimChecksums`).
    let run_scenario = |roundtrip_at_tick_100: bool| -> (SimChecksums, Vec2Fx, i32) {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 502);
        let ab = blink_ability_id(&w, spider);
        w.step(&[
            slot_cmd(
                spider,
                0,
                ModularSlotAction::Install(ModularSlotKind::SmallGun),
            ),
            slot_cmd(
                spider,
                1,
                ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            ),
            slot_cmd(
                spider,
                2,
                ModularSlotAction::Install(ModularSlotKind::Blink),
            ),
        ]);
        w.step_ticks(49);
        w.step(&[
            slot_cmd(
                spider,
                0,
                ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
            ),
            slot_cmd(spider, 1, ModularSlotAction::BuildInterceptor),
            slot_cmd(spider, 1, ModularSlotAction::ToggleAntiNuke),
            blink_cmd(spider, ab, px(910.0, 610.0)),
        ]);
        w.step_ticks(50);
        if roundtrip_at_tick_100 {
            let bytes = postcard::to_stdvec(w.unit(spider).unwrap()).expect("serialize unit");
            let restored: rw_sim::UnitState =
                postcard::from_bytes(&bytes).expect("deserialize unit");
            *w.unit_mut(spider).unwrap() = restored;
        }
        w.step_ticks(2_500);
        let u = w.unit(spider).unwrap();
        assert_eq!(u.modular_slots[0].kind, ModularSlotKind::SmallGunT2);
        assert_eq!(u.modular_slot_children[1].stored_interceptors, 1);
        assert!(u.modular_slot_children[1].anti_nuke_disabled);
        (w.checksums(), u.pos, w.player_credits(PlayerId(0)))
    };

    let (cs_a, pos_a, cred_a) = run_scenario(false);
    let (cs_b, pos_b, cred_b) = run_scenario(false);
    let (cs_rt, pos_rt, cred_rt) = run_scenario(true);
    assert_eq!(cs_a, cs_b, "replay must be bit-identical");
    assert_eq!(pos_a, pos_b);
    assert_eq!(cred_a, cred_b);
    assert_eq!(
        cs_a, cs_rt,
        "save/load mid-install-queue must preserve exact checksums"
    );
    assert_eq!(pos_a, pos_rt);
    assert_eq!(cred_a, cred_rt);
    assert_eq!(pos_a, px(910.0, 610.0));
}

// ================================================================================================
// I04 — Reclaim Queued Behind Module Upgrade Must Not Delete Upgraded Module
// ================================================================================================

#[test]
fn i04_reclaim_queued_behind_upgrade_is_dropped_on_conversion_across_all_5_branches() {
    let reg = load_core_registry();
    let branches: [(ModularSlotKind, ModularSlotKind, u64); 5] = [
        (ModularSlotKind::SmallGun, ModularSlotKind::SmallGunT2, 961),
        (
            ModularSlotKind::GunTurret,
            ModularSlotKind::GunTurretT2,
            961,
        ),
        (ModularSlotKind::AaTurret, ModularSlotKind::AaTurretT2, 961),
        (ModularSlotKind::AaTurret, ModularSlotKind::AaFlak, 961),
        (
            ModularSlotKind::Fabricator,
            ModularSlotKind::FabricatorT2,
            480,
        ),
    ];

    for (base_kind, upg_kind, upg_ticks) in branches {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 600);
        // Install on tick 1, wait until tick 1100 (completed), queue upgrade at 1101, reclaim at 1151.
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Install(base_kind))]);
        w.step_ticks(1_099);
        assert!(w.unit(spider).unwrap().modular_slot_work[0].completed);

        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Upgrade(upg_kind))]);
        w.step_ticks(49);
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Reclaim)]);
        // Both commands accepted into queue before conversion.
        assert_eq!(
            w.unit(spider).unwrap().modular_slot_children[0]
                .work_queue
                .len(),
            2
        );

        let credits_before_conv = w.player_credits(PlayerId(0));
        w.step_ticks(upg_ticks + 300);
        let u = w.unit(spider).unwrap();
        assert_eq!(
            u.modular_slots[0].kind, upg_kind,
            "{upg_kind:?} must survive after upgrade completes"
        );
        assert!(u.modular_slot_children[0].work_queue.is_empty());

        // Control: FabricatorT2 keeps generating passive income; weapons pay zero reclaim salvage.
        if upg_kind == ModularSlotKind::FabricatorT2 {
            assert!(
                w.player_credits(PlayerId(0)) > credits_before_conv,
                "FabricatorT2 must continue generating income"
            );
        } else {
            let delta = w.player_credits(PlayerId(0)) - credits_before_conv;
            // Only the spider's own passive chassis income (30/40t) accrues — zero reclaim payout!
            let max_chassis_income = ((upg_ticks + 300) / 40 + 2) as i32 * 30;
            assert!(
                delta <= max_chassis_income,
                "dropped reclaim must not pay salvage (delta={delta}, max={max_chassis_income})"
            );
        }

        // Control 1: Reclaim issued AFTER conversion completes still reclaims the upgraded module!
        let expected_reclaim = upg_kind.reclaim_refund(u.modular_slots[0].paid_cost);
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Reclaim)]);
        let before_rec = w.player_credits(PlayerId(0));
        w.step_ticks(185);
        assert_eq!(
            w.unit(spider).unwrap().modular_slots[0].kind,
            ModularSlotKind::Empty
        );
        assert!(w.player_credits(PlayerId(0)) - before_rec >= expected_reclaim);
    }

    // Control 2: Cancelling the upgrade leaves queued Reclaim intact and reclaims the T1 module.
    {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 601);
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        )]);
        w.step_ticks(1_050);
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Upgrade(ModularSlotKind::SmallGunT2),
        )]);
        w.step_ticks(20);
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Reclaim)]);
        // Cancel specifically the Upgrade so Reclaim moves to head.
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::CancelKind(ModularSlotCancelKind::Upgrade(
                ModularSlotKind::SmallGunT2,
            )),
        )]);
        w.step_ticks(185);
        assert_eq!(
            w.unit(spider).unwrap().modular_slots[0].kind,
            ModularSlotKind::Empty
        );
    }

    // Control 3: AntiNuke BuildInterceptor + Reclaim (no conversion!) builds 1 interceptor then reclaims.
    {
        let (mut w, spider) = world_with_spider(reg, 128, 72, (610.0, 610.0), 602);
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::AntiNuke),
        )]);
        w.step_ticks(1_050);
        w.step(&[
            slot_cmd(spider, 0, ModularSlotAction::BuildInterceptor),
            slot_cmd(spider, 0, ModularSlotAction::Reclaim),
        ]);
        w.step_ticks(1_435);
        assert_eq!(
            w.unit(spider).unwrap().modular_slot_children[0].stored_interceptors,
            1
        );
        assert_eq!(
            w.unit(spider).unwrap().modular_slots[0].kind,
            ModularSlotKind::AntiNuke
        );
        w.step_ticks(185);
        assert_eq!(
            w.unit(spider).unwrap().modular_slots[0].kind,
            ModularSlotKind::Empty
        );
    }
}

// ================================================================================================
// A01 — Shield Generator Pulse Timing, Off-Phase Installs, Cancellation & Anti-Abuse
// ================================================================================================

#[test]
fn a01_shield_generator_pulse_schedule_cancellation_and_anti_abuse() {
    let reg = load_core_registry();

    // Helper: spawn spider with shield lowered to 500.0 and record ticks where shield jumps by >= 10.
    let run_shield = |install_schedule: &[(u64, u8)],
                      cancel_at: Option<(u64, &[u8])>,
                      total_ticks: u64|
     -> (Vec<(u64, f32)>, f32) {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 700);
        let max_hp = w.unit(spider).unwrap().max_hp;
        let mut pulses = Vec::new();
        let mut prev = 500.0_f32;
        for t in 1..=total_ticks {
            let mut cmds = Vec::new();
            if t == 1 {
                cmds.push(SimCommand::SandboxSetHealth {
                    unit: spider,
                    hp: max_hp,
                    shield: Some(500),
                });
            }
            for &(tick_at, s_idx) in install_schedule {
                if tick_at == t {
                    cmds.push(slot_cmd(
                        spider,
                        s_idx,
                        ModularSlotAction::Install(ModularSlotKind::ShieldGen),
                    ));
                }
            }
            if let Some((ct, slots)) = cancel_at
                && ct == t
            {
                for &s_idx in slots {
                    cmds.push(slot_cmd(spider, s_idx, ModularSlotAction::Cancel));
                }
            }
            w.step(&cmds);
            let cur = w.unit(spider).unwrap().shield_balance();
            let jump = cur - prev;
            if jump >= 10.0 {
                pulses.push((t, (jump - 0.3_f32).round()));
            }
            prev = cur;
        }
        (pulses, prev)
    };

    // 0 ShieldGens: zero pulses, steady 0.3/tick chassis regen.
    let (p0, s0_end) = run_shield(&[], None, 1_305);
    assert!(p0.is_empty());
    assert!((s0_end - (500.0 + 1_305.0 * 0.3)).abs() < 0.2);

    // 1 ShieldGen: pulses on ticks 1, 1061, 1121, 1181, 1241, 1301 (+30 each).
    let (p1, _) = run_shield(&[(1, 0)], None, 1_305);
    assert_eq!(
        p1,
        vec![
            (1, 30.0),
            (1_061, 30.0),
            (1_121, 30.0),
            (1_181, 30.0),
            (1_241, 30.0),
            (1_301, 30.0),
        ]
    );

    // 2 simultaneous ShieldGens: +60 on exact same schedule.
    let (p2, _) = run_shield(&[(1, 0), (1, 1)], None, 1_200);
    assert_eq!(
        p2,
        vec![(1, 60.0), (1_061, 60.0), (1_121, 60.0), (1_181, 60.0)]
    );

    // 6 simultaneous ShieldGens: +180 on exact same schedule.
    let (p6, _) = run_shield(
        &[(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5)],
        None,
        1_200,
    );
    assert_eq!(
        p6,
        vec![(1, 180.0), (1_061, 180.0), (1_121, 180.0), (1_181, 180.0)]
    );

    // Off-phase installs (ticks 1, 24, 61): each slot maintains its own independent phase.
    let (poff, _) = run_shield(&[(1, 0), (24, 1), (61, 2)], None, 1_190);
    assert_eq!(
        poff,
        vec![
            (1, 30.0),
            (24, 30.0),
            (61, 30.0),
            (1_061, 30.0),
            (1_084, 30.0),
            (1_121, 60.0), // slot 0 (1061+60) AND slot 2 (61+1001+59) coincide on tick 1121!
            (1_144, 30.0),
            (1_181, 60.0),
        ]
    );

    // Cancellation at tick 51 (1, 2, 6 modules): retains tick-1 pulse (+30/+60/+180) with zero later pulses.
    let (_, base_150) = run_shield(&[], None, 150);
    for (count, slots) in [
        (1, &[0_u8][..]),
        (2, &[0, 1][..]),
        (6, &[0, 1, 2, 3, 4, 5][..]),
    ] {
        let installs: Vec<(u64, u8)> = slots.iter().map(|&s| (1, s)).collect();
        let (pc, shield_150) = run_shield(&installs, Some((51, slots)), 150);
        assert_eq!(pc, vec![(1, 30.0 * count as f32)]);
        assert!(
            ((shield_150 - base_150) - 30.0 * count as f32).abs() < 0.05,
            "cancelled {count} ShieldGen(s) must retain exact tick-1 pulse at tick 150"
        );
    }

    // Anti-abuse repeated install/cancel on the same slot: persistent auto_trigger_cooldown blocks
    // infinite free shield farming across repeated install -> cancel -> cooldown -> reinstall cycles!
    {
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 701);
        let max_hp = w.unit(spider).unwrap().max_hp;
        w.step(&[
            SimCommand::SandboxSetHealth {
                unit: spider,
                hp: max_hp,
                shield: Some(500),
            },
            slot_cmd(
                spider,
                0,
                ModularSlotAction::Install(ModularSlotKind::ShieldGen),
            ),
        ]);
        assert!((w.unit(spider).unwrap().shield_balance() - 530.3).abs() < 0.05);
        w.step_ticks(49);
        w.step(&[slot_cmd(spider, 0, ModularSlotAction::Cancel)]);
        w.step_ticks(130); // clear 2s reinstall cooldown
        let before_reinstall = w.unit(spider).unwrap().shield_balance();
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::ShieldGen),
        )]);
        let after_reinstall = w.unit(spider).unwrap().shield_balance();
        assert!(
            (after_reinstall - before_reinstall) < 1.0,
            "re-installing cancelled ShieldGen on same slot must NOT grant another free +30 pulse (delta={})",
            after_reinstall - before_reinstall
        );
    }

    // Full shield clamps cleanly to 5000 without overflow and resumes pulsing once damaged.
    {
        let (mut w, spider) = world_with_spider(reg, 128, 72, (610.0, 610.0), 702);
        let max_hp = w.unit(spider).unwrap().max_hp;
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::ShieldGen),
        )]);
        assert!((w.unit(spider).unwrap().shield_balance() - 5_000.0).abs() < 0.01);
        w.step_ticks(1_049); // completed at 1002; cooldown ticking toward 1061 (currently at t=1050)
        w.step(&[SimCommand::SandboxSetHealth {
            unit: spider,
            hp: max_hp,
            shield: Some(4_000),
        }]); // t=1051
        let mut pulsed_at = None;
        let mut prev = w.unit(spider).unwrap().shield_balance();
        for t in 1_052..=1_100_u64 {
            w.step_ticks(1);
            let cur = w.unit(spider).unwrap().shield_balance();
            if cur - prev >= 10.0 {
                pulsed_at = Some(t);
                break;
            }
            prev = cur;
        }
        assert_eq!(pulsed_at, Some(1_061));
    }
}

// ================================================================================================
// I10 — All 9 Armed Module Kinds x 6 Physical Slots Combat Timing Parity
// ================================================================================================

struct ModuleShotReport {
    first_shot: Option<u32>,
    first_life: Option<u32>,
    hits: Vec<(u32, f32)>,
    final_hp: f32,
}

fn run_module_shot_trial(
    reg: Arc<rw_types::BakedRegistry>,
    base_kind: ModularSlotKind,
    upgrade_kind: Option<ModularSlotKind>,
    slot_idx: u8,
    dx_px: f64,
    target_code: &str,
) -> ModuleShotReport {
    let target_ty = reg.unit_by_code_name(target_code).unwrap().id;
    let (mut w, spider) = world_with_spider(reg, 128, 72, (1510.0, 1210.0), 800);
    w.step_ticks(240);
    w.step(&[slot_cmd(
        spider,
        slot_idx,
        ModularSlotAction::Install(base_kind),
    )]);
    w.step_ticks(1_099);
    if let Some(upg) = upgrade_kind {
        w.step(&[slot_cmd(spider, slot_idx, ModularSlotAction::Upgrade(upg))]);
        w.step_ticks(1_099);
    } else {
        w.step_ticks(1_100);
    }

    let victim = w
        .spawn_unit(TeamId(1), target_ty, px(1510.0 + dx_px, 1210.0))
        .unwrap();
    let mut prev_hp = exact_hp(w.unit(victim).unwrap());
    let mut seen: BTreeSet<ProjectileId> = BTreeSet::new();
    let mut first_shot = None;
    let mut first_life = None;
    let mut hits = Vec::new();

    for t in 1..=540_u32 {
        w.step_ticks(1);
        for p in w.projectiles().dense_slice() {
            if p.source == spider && seen.insert(p.id) && first_shot.is_none() {
                first_shot = Some(t);
                first_life = Some(p.remaining_ticks);
            }
        }
        let cur_hp = w.unit(victim).map_or(0.0_f32, exact_hp);
        if cur_hp < prev_hp {
            hits.push((t, prev_hp - cur_hp));
            prev_hp = cur_hp;
        }
        if w.unit(victim).is_none() {
            break;
        }
    }
    let final_hp = w.unit(victim).map_or(0.0_f32, exact_hp);
    ModuleShotReport {
        first_shot,
        first_life,
        hits,
        final_hp,
    }
}

#[test]
fn i10_all_9_armed_modules_across_6_slots_exact_combat_parity() {
    let reg = load_core_registry();

    // 1. SmallGun slot 0 at 120 px: exact shot tick 22, hit tick 28, life 69, 7 hits = 710 HP!
    let sg0 = run_module_shot_trial(
        reg.clone(),
        ModularSlotKind::SmallGun,
        None,
        0,
        120.0,
        "land_factory_t1",
    );
    assert_eq!(sg0.first_shot, Some(22), "SmallGun slot 0 first shot");
    assert_eq!(sg0.first_life, Some(69), "SmallGun projectile life");
    assert_eq!(sg0.hits[0].0, 28, "SmallGun slot 0 first hit");
    assert!((sg0.final_hp - 710.0).abs() < 0.01);

    // 2. SmallGun across all 6 slots: exact per-slot scan phase & turn-accel slew ordering!
    let expected_sg_first_shots: [u32; 6] = [22, 7, 51, 43, 49, 67];
    for slot in 0_u8..6 {
        let rep = run_module_shot_trial(
            reg.clone(),
            ModularSlotKind::SmallGun,
            None,
            slot,
            120.0,
            "land_factory_t1",
        );
        let got = rep.first_shot.expect("SmallGun must fire");
        assert!(
            got.abs_diff(expected_sg_first_shots[usize::from(slot)]) <= 1,
            "SmallGun slot {slot}: got first shot {got}, expected ~{}",
            expected_sg_first_shots[usize::from(slot)]
        );
        assert_eq!(rep.first_life, Some(69));
    }

    // 3. Artillery slot 0 at 120 px: exact shot tick 44, hit tick 46, life 79, 440 HP!
    let art0 = run_module_shot_trial(
        reg.clone(),
        ModularSlotKind::Artillery,
        None,
        0,
        120.0,
        "land_factory_t1",
    );
    assert_eq!(art0.first_shot, Some(44), "Artillery slot 0 first shot");
    assert_eq!(art0.first_life, Some(79), "Artillery projectile life");
    assert_eq!(art0.hits[0].0, 46, "Artillery slot 0 first hit");
    assert!((art0.final_hp - 440.0).abs() < 0.01);

    // 4. Lightning slot 0 at 120 px: exact hit tick 49, life 24, 65 dmg/shot (50% building mult), 940 HP!
    let ltn0 = run_module_shot_trial(
        reg.clone(),
        ModularSlotKind::Lightning,
        None,
        0,
        120.0,
        "land_factory_t1",
    );
    assert_eq!(ltn0.first_shot, Some(49), "Lightning slot 0 first shot");
    assert_eq!(ltn0.first_life, Some(24), "Lightning beam life");
    assert_eq!(ltn0.hits[0].0, 49, "Lightning instant hit");
    assert!((ltn0.hits[0].1 - 65.0).abs() < 0.01);
    assert!((ltn0.final_hp - 940.0).abs() < 0.01);

    // 5. All remaining 6 armed modules across all 6 slots (SmallGunT2, GunTurret, GunTurretT2, AaTurret, AaTurretT2, AaFlak).
    let remaining: [(ModularSlotKind, Option<ModularSlotKind>, &str, u32); 6] = [
        (
            ModularSlotKind::SmallGun,
            Some(ModularSlotKind::SmallGunT2),
            "land_factory_t1",
            69,
        ),
        (ModularSlotKind::GunTurret, None, "land_factory_t1", 59),
        (
            ModularSlotKind::GunTurret,
            Some(ModularSlotKind::GunTurretT2),
            "land_factory_t1",
            59,
        ),
        (ModularSlotKind::AaTurret, None, "spy_drone", 239),
        (
            ModularSlotKind::AaTurret,
            Some(ModularSlotKind::AaTurretT2),
            "spy_drone",
            239,
        ),
        (
            ModularSlotKind::AaTurret,
            Some(ModularSlotKind::AaFlak),
            "spy_drone",
            239,
        ),
    ];
    for (base_kind, upg_kind, target_code, expected_life) in remaining {
        for slot in 0_u8..6 {
            let rep =
                run_module_shot_trial(reg.clone(), base_kind, upg_kind, slot, 120.0, target_code);
            assert!(
                rep.first_shot.is_some(),
                "{base_kind:?}/{upg_kind:?} slot {slot} must fire at {target_code}"
            );
            assert_eq!(
                rep.first_life,
                Some(expected_life),
                "{base_kind:?}/{upg_kind:?} slot {slot} projectile life"
            );
            assert!(
                !rep.hits.is_empty(),
                "{base_kind:?}/{upg_kind:?} slot {slot} must damage {target_code}"
            );
        }
    }

    // 6. AaTurret idleSweep asymmetry: slot 3 (-45 deg sweep brings +90 resting angle toward 0 deg)
    // engages significantly earlier than slot 2 (-45 deg sweep moves -90 resting angle to -135 deg)!
    let aa2 = run_module_shot_trial(
        reg.clone(),
        ModularSlotKind::AaTurret,
        None,
        2,
        120.0,
        "spy_drone",
    );
    let aa3 = run_module_shot_trial(
        reg.clone(),
        ModularSlotKind::AaTurret,
        None,
        3,
        120.0,
        "spy_drone",
    );
    assert!(
        aa3.first_shot.unwrap() + 30 < aa2.first_shot.unwrap(),
        "AaTurret slot 3 ({:?}) must engage far earlier than slot 2 ({:?}) due to idleSweep phase",
        aa3.first_shot,
        aa2.first_shot
    );

    // 7. AaFlak slots 4 & 5 at dx=180 are 200.25 px away (>= 200 px range) -> zero shots!
    for rear_slot in [4_u8, 5] {
        let flak_far = run_module_shot_trial(
            reg.clone(),
            ModularSlotKind::AaTurret,
            Some(ModularSlotKind::AaFlak),
            rear_slot,
            180.0,
            "spy_drone",
        );
        assert!(
            flak_far.first_shot.is_none(),
            "AaFlak slot {rear_slot} at dx=180 must be strictly out of 200px range"
        );
    }

    // 8. AaFlak shot 1 hits dead center (100.0 dmg) and shots 2+ exercise aim_offset splash falloff.
    let flak0 = run_module_shot_trial(
        reg,
        ModularSlotKind::AaTurret,
        Some(ModularSlotKind::AaFlak),
        0,
        120.0,
        "spy_drone",
    );
    assert!((flak0.hits[0].1 - 100.0).abs() < 0.01);
    assert_eq!(
        flak0.hits[1].0 - flak0.hits[0].0,
        55,
        "AaFlak twin salvo stagger"
    );
    assert!(
        flak0.hits.iter().skip(2).any(|&(_, dmg)| dmg < 89.4),
        "AaFlak follow-up shots must exhibit aim-offset splash falloff ({:?})",
        flak0.hits
    );
}

// ================================================================================================
// A06 — Creation-Order-Independent Target Selection Across All Slots, Distances, Sides & Motion
// ================================================================================================

#[derive(Debug, PartialEq)]
struct SelectionOutcome {
    small_gun_shots: Vec<(u32, &'static str)>,
    aa_shots: Vec<(u32, &'static str)>,
    factory_hp: i32,
    drone_hp_tenths: i32,
}

fn run_selection_case(
    reg: &Arc<rw_types::BakedRegistry>,
    dist_px: f64,
    gslot: u8,
    sign: f64,
    drone_first: bool,
    factory_x_px: f64,
) -> SelectionOutcome {
    let factory_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let drone_ty = reg.unit_by_code_name("spy_drone").unwrap().id;
    let (mut w, spider) = world_with_spider(Arc::clone(reg), 128, 72, (610.0, 610.0), 900);
    w.step_ticks(240);
    let aslot = (gslot + 3) % 6;
    w.step(&[
        slot_cmd(
            spider,
            gslot,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        ),
        slot_cmd(
            spider,
            aslot,
            ModularSlotAction::Install(ModularSlotKind::AaTurret),
        ),
    ]);
    w.step_ticks(1_200);

    let (factory, drone) = if drone_first {
        let c = w
            .spawn_unit(TeamId(1), drone_ty, px(610.0, 610.0 + sign * dist_px))
            .unwrap();
        let b = w
            .spawn_unit(TeamId(1), factory_ty, px(factory_x_px, 610.0))
            .unwrap();
        (b, c)
    } else {
        let b = w
            .spawn_unit(TeamId(1), factory_ty, px(factory_x_px, 610.0))
            .unwrap();
        let c = w
            .spawn_unit(TeamId(1), drone_ty, px(610.0, 610.0 + sign * dist_px))
            .unwrap();
        (b, c)
    };

    let sg_wid = reg
        .unit_by_code_name("modular_spider")
        .unwrap()
        .traits
        .module_weapon_ids[&ModularSlotKind::SmallGun];
    let mut seen: BTreeSet<ProjectileId> = BTreeSet::new();
    let mut small_gun_shots = Vec::new();
    let mut aa_shots = Vec::new();

    for t in 1..=240_u32 {
        w.step_ticks(1);
        for p in w.projectiles().dense_slice() {
            if p.source == spider && seen.insert(p.id) {
                let label = if p.target_unit == Some(factory) {
                    "factory"
                } else if p.target_unit == Some(drone) {
                    "drone"
                } else {
                    "other"
                };
                if p.weapon_id == sg_wid {
                    small_gun_shots.push((t, label));
                } else {
                    aa_shots.push((t, label));
                }
            }
        }
    }
    SelectionOutcome {
        small_gun_shots,
        aa_shots,
        factory_hp: w.unit(factory).map_or(0, |u| u.hp),
        drone_hp_tenths: w
            .unit(drone)
            .map_or(0, |u| (exact_hp(u) * 10.0).round() as i32),
    }
}

#[test]
fn a06_creation_order_independent_selection_sides_altitude_and_motion() {
    let reg = load_core_registry();

    // 1. Full 48-case matrix: 4 distances x 6 opposing slot pairs x 2 signs, BOTH creation orders!
    for &dist in &[80.0_f64, 120.0, 160.0, 460.0] {
        for gslot in 0_u8..6 {
            for &sign in &[-1.0_f64, 1.0] {
                let fwd = run_selection_case(&reg, dist, gslot, sign, false, 730.0);
                let rev = run_selection_case(&reg, dist, gslot, sign, true, 730.0);
                assert_eq!(
                    fwd, rev,
                    "selection MUST be creation-order independent at dist={dist}, gslot={gslot}, sign={sign}"
                );
                assert!(
                    !fwd.small_gun_shots.is_empty(),
                    "SmallGun must engage at dist={dist}, gslot={gslot}, sign={sign}"
                );
                if (dist - 120.0).abs() < 0.1 {
                    // Equal 120px distance from parent: drone (cell_x=7) beats factory (cell_x=9)
                    // in ALL 12/12 cases regardless of creation order!
                    assert_eq!(
                        fwd.small_gun_shots.last().unwrap().1,
                        "drone",
                        "SmallGun must settle on drone at dist=120, gslot={gslot}, sign={sign} (shots={:?})",
                        fwd.small_gun_shots
                    );
                    if gslot <= 1 {
                        // Slots 0 & 1 scan at tick 18 (factory closer to front socket) before
                        // parent overrides to drone on tick 21 -> shot 1 factory, shot 2+ drone!
                        assert_eq!(fwd.small_gun_shots[0].1, "factory");
                        assert_eq!(fwd.small_gun_shots[1].1, "drone");
                    }
                } else if (dist - 80.0).abs() < 0.1 {
                    assert_eq!(fwd.small_gun_shots.last().unwrap().1, "drone");
                } else {
                    assert_eq!(fwd.small_gun_shots.last().unwrap().1, "factory");
                }
                if dist <= 290.0 {
                    assert!(
                        !fwd.aa_shots.is_empty()
                            && fwd.aa_shots.iter().all(|&(_, lbl)| lbl == "drone"),
                        "AA must target rising Spy Drone once airborne at dist={dist}"
                    );
                } else {
                    assert!(fwd.aa_shots.is_empty(), "AA must ignore drone at dist=460");
                }
            }
        }
    }

    // 2. Reversed sides: factory WEST at x=490 (cell_x=6 < drone cell_x=7) wins ties in BOTH orders!
    for gslot in 0_u8..6 {
        let fwd = run_selection_case(&reg, 120.0, gslot, -1.0, false, 490.0);
        let rev = run_selection_case(&reg, 120.0, gslot, -1.0, true, 490.0);
        assert_eq!(
            fwd, rev,
            "reversed-side selection must be creation-order independent"
        );
        assert_eq!(
            fwd.small_gun_shots.last().unwrap().1,
            "factory",
            "factory on west side (smaller cell_x) must win 120px tie on slot {gslot}"
        );
    }

    // 3. Moving targets: a heavy tank driving into range next to a decoy building is engaged
    // identically regardless of creation order once it enters scan range.
    let run_moving = |mover_first: bool| -> &'static str {
        let tank_ty = reg.unit_by_code_name("heavy_tank").unwrap().id;
        let factory_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
        let (mut w, spider) = world_with_spider(reg.clone(), 128, 72, (610.0, 610.0), 910);
        w.step(&[slot_cmd(
            spider,
            0,
            ModularSlotAction::Install(ModularSlotKind::SmallGun),
        )]);
        w.step_ticks(1_050);

        let (mover, stationary) = if mover_first {
            let m = w.spawn_unit(TeamId(1), tank_ty, px(930.0, 610.0)).unwrap();
            let s = w
                .spawn_unit(TeamId(1), factory_ty, px(930.0, 560.0))
                .unwrap();
            (m, s)
        } else {
            let s = w
                .spawn_unit(TeamId(1), factory_ty, px(930.0, 560.0))
                .unwrap();
            let m = w.spawn_unit(TeamId(1), tank_ty, px(930.0, 610.0)).unwrap();
            (m, s)
        };
        w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![mover],
                destination: px(760.0, 610.0),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(160);
        let chosen = w.unit(spider).unwrap().turrets[0].target.unwrap();
        if chosen == mover {
            "mover"
        } else if chosen == stationary {
            "stationary"
        } else {
            "other"
        }
    };
    assert_eq!(run_moving(false), "mover");
    assert_eq!(run_moving(true), "mover");
}
