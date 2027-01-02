//! Wave A2 Stock AI upgrade priority probability gate regression tests (P1-26).

#![expect(
    clippy::too_many_lines,
    reason = "parity gate tests assert exact threshold boundaries and determinism"
)]

use std::{path::Path, sync::Arc};

use rw_ai::{
    AiCommander, AiDifficulty, MODULAR_SPIDER_ANTI_NUKE_AI_UPGRADE_PRIORITY,
    MODULAR_SPIDER_EMPTY_SLOT_AI_UPGRADE_PRIORITY, StockUpgradeContext, stock_upgrade_gate_accepts,
    stock_upgrade_threshold,
};
use rw_modding::ModLoader;
use rw_sim::{MapData, SimWorld};
use rw_types::{MatchConfig, PlayerId, TeamId, Vec2Fx};

#[test]
fn p1_26_stock_upgrade_threshold_and_draw_boundaries() {
    let base_ctx = StockUpgradeContext {
        wealthy: false,
        air_factory_count: 0,
        t2_air_factory_count: 0,
        upgradeable_extractor_count: 0,
    };

    // Stock modular spider constants match authored values (20.0 and 40.0).
    assert_eq!(MODULAR_SPIDER_EMPTY_SLOT_AI_UPGRADE_PRIORITY, 20.0_f32);
    assert_eq!(MODULAR_SPIDER_ANTI_NUKE_AI_UPGRADE_PRIORITY, 40.0_f32);

    // Priority 0 skips before consuming any draw.
    let mut draws = 0_u32;
    assert!(!stock_upgrade_gate_accepts(
        Some(0.0_f32),
        false,
        false,
        base_ctx,
        || {
            draws += 1;
            99
        }
    ));
    assert_eq!(draws, 0, "priority 0 must skip without consuming a draw");

    // Verify exact boundaries outside special branches:
    // 0.2 (20%) -> threshold 80: 80 rejects, 81 accepts.
    assert_eq!(
        stock_upgrade_threshold(Some(20.0), false, false, base_ctx),
        Some(80.0)
    );
    assert!(!stock_upgrade_gate_accepts(
        Some(20.0),
        false,
        false,
        base_ctx,
        || 80
    ));
    assert!(stock_upgrade_gate_accepts(
        Some(20.0),
        false,
        false,
        base_ctx,
        || 81
    ));

    // 0.4 (40%) -> threshold 60: 60 rejects, 61 accepts.
    assert_eq!(
        stock_upgrade_threshold(Some(40.0), false, false, base_ctx),
        Some(60.0)
    );
    assert!(!stock_upgrade_gate_accepts(
        Some(40.0),
        false,
        false,
        base_ctx,
        || 60
    ));
    assert!(stock_upgrade_gate_accepts(
        Some(40.0),
        false,
        false,
        base_ctx,
        || 61
    ));

    // 1.0 (100%) -> floored at 10: 10 rejects, 11 accepts.
    assert_eq!(
        stock_upgrade_threshold(Some(100.0), false, false, base_ctx),
        Some(10.0)
    );
    assert!(!stock_upgrade_gate_accepts(
        Some(100.0),
        false,
        false,
        base_ctx,
        || 10
    ));
    assert!(stock_upgrade_gate_accepts(
        Some(100.0),
        false,
        false,
        base_ctx,
        || 11
    ));

    // Default (None -> 6%) -> threshold 94: 94 rejects, 95 accepts.
    assert_eq!(
        stock_upgrade_threshold(None, false, false, base_ctx),
        Some(94.0)
    );
    assert!(!stock_upgrade_gate_accepts(
        None,
        false,
        false,
        base_ctx,
        || 94
    ));
    assert!(stock_upgrade_gate_accepts(
        None,
        false,
        false,
        base_ctx,
        || 95
    ));

    // Wealthy predicate (>= 30,000 credits) subtracts 4 from threshold: 80 - 4 = 76.
    let wealthy_ctx = StockUpgradeContext {
        wealthy: true,
        ..base_ctx
    };
    assert_eq!(
        stock_upgrade_threshold(Some(20.0), false, false, wealthy_ctx),
        Some(76.0)
    );
    assert!(!stock_upgrade_gate_accepts(
        Some(20.0),
        false,
        false,
        wealthy_ctx,
        || 76
    ));
    assert!(stock_upgrade_gate_accepts(
        Some(20.0),
        false,
        false,
        wealthy_ctx,
        || 77
    ));

    // Default-only special adjustments apply when priority is None, never overriding explicit priority.
    let ext_ctx = StockUpgradeContext {
        upgradeable_extractor_count: 1,
        ..base_ctx
    };
    assert_eq!(
        stock_upgrade_threshold(None, true, false, ext_ctx),
        Some(50.0),
        "default extractor branch must set threshold to 50"
    );
    assert_eq!(
        stock_upgrade_threshold(Some(20.0), true, false, ext_ctx),
        Some(80.0),
        "explicit priority must bypass default-only extractor branch"
    );

    let air_ctx = StockUpgradeContext {
        air_factory_count: 1,
        t2_air_factory_count: 0,
        ..base_ctx
    };
    assert_eq!(
        stock_upgrade_threshold(None, false, true, air_ctx),
        Some(40.0)
    );
    assert_eq!(
        stock_upgrade_threshold(None, false, false, air_ctx),
        Some(99.0)
    );
    assert_eq!(
        stock_upgrade_threshold(Some(20.0), false, true, air_ctx),
        Some(80.0),
        "explicit priority must bypass default-only air-factory branch"
    );

    // Negative / non-finite priorities fall back to the default 6% branch (threshold 94.0),
    // and wealthy+default extractor/air branches still take precedence over wealthy -4.
    assert_eq!(
        stock_upgrade_threshold(Some(-5.0), false, false, base_ctx),
        Some(94.0)
    );
    assert_eq!(
        stock_upgrade_threshold(Some(f32::NAN), false, false, base_ctx),
        Some(94.0)
    );
    assert_eq!(
        stock_upgrade_threshold(Some(f32::NEG_INFINITY), false, false, base_ctx),
        Some(94.0)
    );
    assert_eq!(
        stock_upgrade_threshold(Some(f32::INFINITY), false, false, base_ctx),
        Some(94.0)
    );
    let wealthy_ext_ctx = StockUpgradeContext {
        wealthy: true,
        upgradeable_extractor_count: 1,
        ..base_ctx
    };
    assert_eq!(
        stock_upgrade_threshold(None, true, false, wealthy_ext_ctx),
        Some(50.0),
        "default extractor branch sets 50.0 even when wealthy"
    );
    let wealthy_air_ctx = StockUpgradeContext {
        wealthy: true,
        air_factory_count: 1,
        t2_air_factory_count: 0,
        ..base_ctx
    };
    assert_eq!(
        stock_upgrade_threshold(None, false, true, wealthy_air_ctx),
        Some(40.0),
        "default air-factory branch sets 40.0 even when wealthy"
    );
}

#[test]
fn p1_26_commander_stock_upgrade_rng_state_restore_is_deterministic() {
    let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let reg = Arc::new(
        ModLoader::new()
            .load_directory(&mods_dir)
            .expect("core mods")
            .registry,
    );
    let mut cfg = MatchConfig::default_skirmish(2601, "p1_26_ai");
    cfg.nukes_enabled = true;
    cfg.starting_credits = 50_000;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        2601,
        2,
        cfg,
    );
    let cc_ty = reg.unit_by_code_name("command_center").unwrap().id;
    let silo_ty = reg.unit_by_code_name("nuke_launcher").unwrap().id;
    let ext_ty = reg.unit_by_code_name("extractor_t1").unwrap().id;
    w.spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();
    w.spawn_unit(TeamId(0), silo_ty, Vec2Fx::from_ints(16, 12))
        .unwrap();
    w.spawn_unit(TeamId(0), ext_ty, Vec2Fx::from_ints(12, 18))
        .unwrap();
    w.spawn_unit(TeamId(1), cc_ty, Vec2Fx::from_ints(50, 50))
        .unwrap();
    w.step_ticks(30);

    let snap = w.snapshot();
    let mut ai_a = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    ai_a.set_stock_tactics(true);
    ai_a.set_stock_upgrade_rng_state(0x1234_5678_9ABC_DEF0);
    let saved_state = ai_a.stock_upgrade_rng_state();
    let saved_bytes = ai_a.to_state_bytes().expect("serialize stock commander");
    let cmds_a = ai_a.tick_with_world(&snap, &w, &[], false);
    let after_a = ai_a.stock_upgrade_rng_state();
    assert_ne!(
        after_a, saved_state,
        "stock upgrade RNG must actually advance when evaluating nuke silo and upgradeable structures"
    );

    let mut ai_b = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    ai_b.set_stock_tactics(true);
    ai_b.set_stock_upgrade_rng_state(saved_state);
    let cmds_b = ai_b.tick_with_world(&snap, &w, &[], false);
    let after_b = ai_b.stock_upgrade_rng_state();

    let mut ai_c = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    ai_c.restore_from_state_bytes(&saved_bytes)
        .expect("restore stock commander from state bytes");
    let cmds_c = ai_c.tick_with_world(&snap, &w, &[], false);
    let after_c = ai_c.stock_upgrade_rng_state();

    assert_eq!(
        cmds_a, cmds_b,
        "restored RNG state must replay identical commands"
    );
    assert_eq!(
        after_a, after_b,
        "restored RNG state must advance identically"
    );
    assert_eq!(
        cmds_a, cmds_c,
        "to_state_bytes/restore_from_state_bytes must replay identical commands"
    );
    assert_eq!(
        after_a, after_c,
        "to_state_bytes/restore_from_state_bytes must advance RNG identically"
    );
}
