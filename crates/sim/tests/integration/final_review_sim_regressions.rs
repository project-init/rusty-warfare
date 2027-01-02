//! Simulation and core-data parity regression suite covering:
//! - H2: `apply_unit_turrets` hot-cache coherence (submerged weapon swap & unchanged-count multi-mount overrides)
//! - H3: Team transfer clears early `queued_blink` and work mirrors (including embarked passengers)
//! - H4: Heavy Tank shared physical turret yaw & velocity across ground-to-air target lift-off
//! - H5: Support Hovertank twin linked plasma mounts & main cannon parameters (mobile + deployed)
//! - M1: Generic `UseAbility(modular_install_*)` respects the 2-second cancellation cooldown
//! - M4: In-flight missile continues tracking and dealing direct vertical-contact damage to a diving Heavy Sub
//! - M5: `AttackTarget` reverse eligibility uses actual path node count (`nautilus` 260 px west, `tank` 140 px west)
//! - M6: `SimChecksums` hashes modular child `laser_recharging_to_full`

#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "integration parity tests unwrap fixture setup and verify exact combat and state invariants"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    AbilityEffect, AbilityId, BakedRegistry, Fixed, FogMode, MatchConfig, ModularSlotAction,
    ModularSlotKind, PlayerCommand, PlayerControl, PlayerId, PlayerSlot, TeamId, TerrainKind,
    UnitId, UnitTypeId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core mod pack");
        Arc::new(pack.registry)
    }))
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn px_f64(x_px: f64, y_px: f64) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x_px / 20.0 * 65_536.0).round() as i32),
        Fixed::from_raw((y_px / 20.0 * 65_536.0).round() as i32),
    )
}

fn audit_cfg(seed: u64, name: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, name);
    cfg.starting_credits = 1_000_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    cfg.nukes_enabled = true;
    cfg.players = (0..3)
        .map(|i| PlayerSlot {
            id: PlayerId(i),
            name: format!("p{i}"),
            team: TeamId(i % 2),
            control: PlayerControl::Human,
            color_index: i,
        })
        .collect();
    cfg
}

fn cmd(player: u8, command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(player),
        command,
    }
}

fn spawn(world: &mut SimWorld, player: u8, slug: &str, pos: Vec2Fx) -> UnitId {
    let ty = world
        .registry()
        .unit_by_code_name(slug)
        .expect("missing unit")
        .id;
    world
        .spawn_unit_for_player(PlayerId(player), ty, pos)
        .expect("spawn unit")
}

fn hp_f32(world: &SimWorld, id: UnitId) -> f32 {
    world
        .unit(id)
        .map_or(0.0, |u| f32::from_bits(u.hp_f32_bits()))
}

struct ScenarioOutcome {
    end_hp: f32,
    damage_ticks: Vec<u32>,
    flight_starts: Vec<u32>,
    actor_pos_at_60: Option<(f32, f32, f32)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "parameterized combat scenario runner matches standard matrix columns"
)]
fn run_scenario(
    reg: &Arc<BakedRegistry>,
    actor_slug: &str,
    submerge_actor: bool,
    water: bool,
    target_slug: &str,
    distance_px: i64,
    angle_deg: i64,
    ticks: u32,
) -> ScenarioOutcome {
    let terrain = if water {
        TerrainKind::DeepWater
    } else {
        TerrainKind::IndustrialFloor
    };
    let mut w = SimWorld::with_world(
        MapData::new(128, 72, terrain),
        Arc::clone(reg),
        123,
        2,
        audit_cfg(123, "audit"),
    );
    let a = spawn(&mut w, 0, actor_slug, px(610, 610));
    if submerge_actor {
        w.step(&[cmd(
            0,
            PlayerCommand::SetSubmerged {
                units: vec![a],
                submerged: true,
            },
        )]);
        w.step_ticks(299);
    }
    let (dx, dy) = match angle_deg {
        0 => (distance_px, 0),
        90 => (0, distance_px),
        _ => (-distance_px, 0),
    };
    let b = spawn(&mut w, 1, target_slug, px(610 + dx, 610 + dy));
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![a],
            target: b,
            queued: false,
        },
    );
    let mut prev_hp = hp_f32(&w, b);
    let mut damage_ticks = Vec::new();
    let mut flight_starts = Vec::new();
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let mut actor_pos_at_60 = None;

    for t in 1..=ticks {
        let _ = w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        if t == 60
            && let Some(u) = w.unit(a)
        {
            actor_pos_at_60 = Some((
                u.pos.x.to_f32() * 20.0,
                u.pos.y.to_f32() * 20.0,
                u.signed_heading_deg(),
            ));
        }
        for q in w.projectiles().dense_slice() {
            if q.source == a && seen.insert(q.spawn_seq) {
                flight_starts.push(t);
            }
        }
        let now_hp = hp_f32(&w, b);
        if now_hp < prev_hp {
            damage_ticks.push(t);
        }
        prev_hp = now_hp;
        if w.unit(b).is_none() {
            break;
        }
    }
    ScenarioOutcome {
        end_hp: prev_hp,
        damage_ticks,
        flight_starts,
        actor_pos_at_60,
    }
}

#[test]
fn h2_apply_unit_turrets_rebuilds_hot_cache_for_submerged_swap_and_multimount() {
    let pack = ModLoader::new()
        .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
        .expect("load core mod pack");
    let mut reg = pack.registry;
    let nautilus = reg
        .units
        .iter_mut()
        .find(|u| u.code_name.ends_with("nautilus"))
        .expect("nautilus");
    let nautilus_id = nautilus.id;
    let supplied_turrets = nautilus.traits.turrets.clone();
    let expected_sub_weapon = nautilus.weapons[1];
    for t in &mut nautilus.traits.turrets {
        t.submerged_weapon_index = None;
    }
    let reg = Arc::new(
        BakedRegistry::bake(reg.mods, reg.units, reg.weapons, reg.abilities).expect("rebake"),
    );

    // (a) Submerged weapon swap via apply_unit_turrets works immediately without set_work_rules.
    let mut map = MapData::flat_industrial(64, 64);
    map.tiles.fill(TerrainKind::DeepWater);
    let mut w = SimWorld::with_world(
        map,
        Arc::clone(&reg),
        23,
        2,
        MatchConfig::default_skirmish(23, "cache_sub"),
    );
    w.apply_unit_turrets(&BTreeMap::from([(nautilus_id, supplied_turrets)]));
    let sub = w
        .spawn_unit(
            TeamId(0),
            nautilus_id,
            Vec2Fx::new(Fixed::from_int(21), Fixed::from_int(21)),
        )
        .expect("spawn nautilus");
    assert_eq!(
        w.unit_profile(nautilus_id).turrets[1].submerged_weapon_id,
        Some(expected_sub_weapon)
    );
    w.step(&[cmd(
        0,
        PlayerCommand::SetSubmerged {
            units: vec![sub],
            submerged: true,
        },
    )]);
    w.step_ticks(300);
    assert!(
        w.unit(sub).expect("sub").is_submerged,
        "Nautilus must stay submerged during combat swap check"
    );
    let after_override = w.unit(sub).expect("sub").turrets[1].weapon_id;
    w.set_work_rules(nautilus_id, w.work_rules(nautilus_id));
    w.step(&[]);
    let after_work_rules = w.unit(sub).expect("sub").turrets[1].weapon_id;
    assert_eq!(after_override, expected_sub_weapon);
    assert_eq!(after_override, after_work_rules);

    // (b) Unchanged-count multi-mount override keeps range, aggro domain, and danger threat coherent.
    let core = core_registry();
    let ht_proto = core
        .unit_by_code_name("heavy_tank")
        .expect("heavy_tank")
        .clone();
    let ht_id: UnitTypeId = ht_proto.id;
    assert_eq!(ht_proto.traits.turrets.len(), 2);
    // Replace mount 0 (ground cannon) with mount 1's AA weapon index while keeping count == 2:
    // both mounts now target Air only (no ground/surface weapon, ground DPS drops to 0).
    let mut aa_only_turrets = ht_proto.traits.turrets.clone();
    aa_only_turrets[0].weapon_index = 1;
    let build_pair = |refresh_rules: bool| {
        let mut cfg = audit_cfg(24, "cache_multi");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core),
            24,
            2,
            cfg,
        );
        world.apply_unit_turrets(&BTreeMap::from([(ht_id, aa_only_turrets.clone())]));
        if refresh_rules {
            world.set_work_rules(ht_id, world.work_rules(ht_id));
        }
        let ht = world
            .spawn_unit(TeamId(0), ht_id, px(400, 400))
            .expect("spawn heavy_tank");
        let enemy_ground = spawn(&mut world, 1, "land_factory_t1", px(500, 400));
        (world, ht, enemy_ground)
    };
    let (mut w2, ht, enemy_ground) = build_pair(false);
    let (mut w2_ref, _, enemy_ground_ref) = build_pair(true);
    // Step both worlds and verify neither engages the ground target and both have identical checksums.
    w2.step_ticks(30);
    w2_ref.step_ticks(30);
    assert_eq!(
        hp_f32(&w2, enemy_ground),
        hp_f32(&w2_ref, enemy_ground_ref),
        "unchanged-count multi-mount override must match refreshed cache behavior"
    );
    assert_eq!(
        w2.checksums(),
        w2_ref.checksums(),
        "hot cache after apply_unit_turrets must match rebuilt cache"
    );
    assert_eq!(
        w2.unit(ht).expect("ht").turrets[0].weapon_id,
        ht_proto.weapons[1]
    );
}

#[test]
fn h3_team_transfer_clears_early_queued_blink_on_unit_and_passengers() {
    let reg = core_registry();
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(128, 72),
        Arc::clone(&reg),
        413,
        2,
        audit_cfg(413, "capture_blink"),
    );
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, px_f64(610.0, 610.0))
        .unwrap();
    let blink_ab: AbilityId = w
        .unit_abilities(spider_ty)
        .find(|a| a.effect_kind() == AbilityEffect::Blink)
        .expect("blink ability")
        .id;
    w.step(&[cmd(
        0,
        PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 2,
            action: ModularSlotAction::Install(ModularSlotKind::Blink),
        },
    )]);
    w.step_ticks(37);
    w.step(&[cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![spider],
            ability: blink_ab,
            target_point: Some(px_f64(883.0, 610.0)),
            target_unit: None,
        },
    )]);
    assert!(w.modular_slot_has_queued_blink(spider, 2));
    assert!(w.set_unit_team(spider, TeamId(1)));
    assert!(
        !w.modular_slot_has_queued_blink(spider, 2),
        "queued_blink must be cleared immediately on team transfer"
    );
    // P2SC-027: Also verify embarking a Blink-queued unit inside a transport and transferring
    // the carrier clears queued_blink and active orders on the embarked passenger too.
    let carrier_ty = reg.unit_by_code_name("flying_fortress").unwrap().id;
    let carrier = w
        .spawn_unit(TeamId(0), carrier_ty, px_f64(1200.0, 610.0))
        .unwrap();
    let embarked_spider = w
        .spawn_unit(TeamId(0), spider_ty, px_f64(1200.0, 610.0))
        .unwrap();
    w.step(&[cmd(
        0,
        PlayerCommand::ModularSlotAction {
            unit: embarked_spider,
            slot_index: 1,
            action: ModularSlotAction::Install(ModularSlotKind::Blink),
        },
    )]);
    w.step_ticks(20);
    w.step(&[cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![embarked_spider],
            ability: blink_ab,
            target_point: Some(px_f64(1450.0, 610.0)),
            target_unit: None,
        },
    )]);
    assert!(w.modular_slot_has_queued_blink(embarked_spider, 1));
    // Embark spider into carrier directly to test carrier-level team transfer recursion.
    w.unit_mut(carrier)
        .unwrap()
        .passengers
        .push(embarked_spider);
    w.unit_mut(embarked_spider).unwrap().transported_by = Some(carrier);
    assert!(w.set_unit_team(carrier, TeamId(1)));
    assert_eq!(w.unit(embarked_spider).unwrap().team, TeamId(1));
    assert!(
        !w.modular_slot_has_queued_blink(embarked_spider, 1),
        "carrier team transfer must clear queued_blink on embarked passengers"
    );
    w.step_ticks(1210);
    let u = w.unit(spider).unwrap();
    assert_eq!(u.team, TeamId(1));
    assert_eq!(
        u.pos,
        px_f64(610.0, 610.0),
        "captured Spider must not execute previous owner's early Blink"
    );
}

#[test]
fn m1_generic_modular_install_respects_cancel_cooldown_and_uses_other_empty_slot() {
    let reg = core_registry();
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(128, 72),
        Arc::clone(&reg),
        415,
        2,
        audit_cfg(415, "generic_cooldown"),
    );
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, px_f64(610.0, 610.0))
        .unwrap();
    let install_ab_proto = w
        .unit_abilities(spider_ty)
        .find(|ab| ab.effect_kind() == AbilityEffect::ModularInstallSmallGun)
        .expect("modular_install_small_gun")
        .clone();
    let install_ab = install_ab_proto.id;

    // Install and cancel slot 0 -> slot 0 enters 2s cooldown.
    w.step(&[cmd(
        0,
        PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
        },
    )]);
    w.step(&[cmd(
        0,
        PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::Cancel,
        },
    )]);
    assert!(!w.can_execute_modular_slot_action(
        spider,
        0,
        ModularSlotAction::Install(ModularSlotKind::SmallGun)
    ));
    assert!(
        w.can_activate_ability(spider, &install_ab_proto, None, false),
        "other empty off-cooldown slots remain eligible"
    );

    // Generic UseAbility must skip cooling-down slot 0 and install in slot 1.
    w.step(&[cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![spider],
            ability: install_ab,
            target_point: None,
            target_unit: None,
        },
    )]);
    let u = w.unit(spider).unwrap();
    assert!(
        !u.modular_slots[0].is_occupied(),
        "slot 0 on cooldown must stay empty"
    );
    assert_eq!(
        u.modular_slots[1].kind,
        ModularSlotKind::SmallGun,
        "generic install must pick next eligible empty slot 1"
    );

    // Now install and cancel all remaining slots 1..6 so ALL empty slots are cooling down.
    for slot in 1_u8..6 {
        if slot > 1 {
            w.step(&[cmd(
                0,
                PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index: slot,
                    action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
                },
            )]);
        }
        w.step(&[cmd(
            0,
            PlayerCommand::ModularSlotAction {
                unit: spider,
                slot_index: slot,
                action: ModularSlotAction::Cancel,
            },
        )]);
    }
    assert!(
        !w.can_activate_ability(spider, &install_ab_proto, None, false),
        "quote must reject when every empty slot is on cooldown"
    );
    let credits_before = w.player_credits(PlayerId(0));
    w.step(&[cmd(
        0,
        PlayerCommand::UseAbility {
            units: vec![spider],
            ability: install_ab,
            target_point: None,
            target_unit: None,
        },
    )]);
    assert_eq!(
        w.player_credits(PlayerId(0)),
        credits_before,
        "rejected generic install must charge zero credits"
    );
    assert!(
        w.unit(spider)
            .unwrap()
            .modular_slots
            .iter()
            .all(|s| !s.is_occupied()),
        "all cooling-down slots must remain empty"
    );
}

#[test]
fn m6_checksums_include_child_laser_recharging_to_full() {
    let reg = core_registry();
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(128, 72),
        Arc::clone(&reg),
        417,
        2,
        audit_cfg(417, "checksum_laser"),
    );
    let spider = w
        .spawn_unit(TeamId(0), spider_ty, px_f64(610.0, 610.0))
        .unwrap();
    w.step(&[cmd(
        0,
        PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
        },
    )]);
    w.step_ticks(1100);
    {
        let c = &mut w.unit_mut(spider).unwrap().modular_slot_children[0];
        c.laser_energy_micros /= 2;
        assert!(c.laser_energy_micros > 0);
        c.laser_recharging_to_full = false;
    }
    let cs_before = w.checksums();
    w.unit_mut(spider).unwrap().modular_slot_children[0].laser_recharging_to_full = true;
    let cs_after = w.checksums();
    assert_ne!(
        cs_before, cs_after,
        "toggling child laser_recharging_to_full must change SimChecksums"
    );
}

#[test]
fn h4_heavy_tank_preserves_turret_turn_across_target_liftoff() {
    let reg = core_registry();

    // East control (yaw 165): immediate engagement matches exact launch & damage schedules.
    let y165 = run_scenario(&reg, "heavy_tank", false, false, "spy_drone", 100, 0, 240);
    assert_eq!(y165.flight_starts, vec![1, 71, 141, 211]);
    assert_eq!(y165.damage_ticks, vec![18, 119, 190]);
    assert!(
        (y165.end_hp - 1372.1946).abs() < 0.01,
        "y165={}",
        y165.end_hp
    );

    // 90-degree liftoff (yaw 166): mount preserves accumulated yaw/velocity across AA switch.
    let y166 = run_scenario(&reg, "heavy_tank", false, false, "spy_drone", 100, 90, 240);
    assert_eq!(y166.flight_starts, vec![43, 113, 183]);
    assert_eq!(y166.damage_ticks, vec![89, 161, 232]);
    assert!(
        (y166.end_hp - 1365.0963).abs() < 0.01,
        "y166={}",
        y166.end_hp
    );

    // Long 90-degree and 180-degree horizons retain all expected volleys without dropped hits.
    let l28 = run_scenario(&reg, "heavy_tank", false, false, "spy_drone", 100, 90, 900);
    assert_eq!(l28.flight_starts.len(), 13);
    assert_eq!(l28.damage_ticks.len(), 12);
    assert!((l28.end_hp - 981.0802).abs() < 0.05, "l28={}", l28.end_hp);

    let l29 = run_scenario(&reg, "heavy_tank", false, false, "spy_drone", 100, 180, 900);
    assert_eq!(l29.flight_starts.len(), 12);
    assert_eq!(l29.damage_ticks.len(), 12);
    assert!((l29.end_hp - 977.981).abs() < 0.05, "l29={}", l29.end_hp);
}

#[test]
fn h5_support_hovertank_two_linked_plasma_mounts_and_main_gun() {
    let reg = core_registry();

    // Ground targets (yaw 264..266): authentic linked plasma mounts & main gun accel/barrel.
    let y264 = run_scenario(
        &reg,
        "support_hovertank",
        false,
        false,
        "land_factory_t1",
        100,
        0,
        240,
    );
    assert_eq!(y264.end_hp, 0.0, "y264 should destroy stationary factory");
    assert_eq!(&y264.flight_starts[..3], &[19, 23, 26]);

    let y265 = run_scenario(
        &reg,
        "support_hovertank",
        false,
        false,
        "land_factory_t1",
        100,
        90,
        240,
    );
    assert!(
        (y265.end_hp - 16.85289).abs() < 0.01,
        "y265 stationary factory at 90 deg must survive at ~16.853 HP, got {}",
        y265.end_hp
    );

    let y266 = run_scenario(
        &reg,
        "support_hovertank",
        false,
        false,
        "land_factory_t1",
        100,
        180,
        240,
    );
    assert!(
        (y266.end_hp - 115.0805).abs() < 0.05,
        "y266 HP mismatch: {}",
        y266.end_hp
    );

    // Air targets (yaw 267..269): two linked plasma emitters at x=+-13, y=30, idle +-22 deg, delay 7.
    let y267 = run_scenario(
        &reg,
        "support_hovertank",
        false,
        false,
        "spy_drone",
        100,
        0,
        240,
    );
    assert_eq!(&y267.flight_starts[..2], &[15, 24]);
    assert!(
        (y267.end_hp - 891.89465).abs() < 0.01,
        "y267 HP mismatch: {}",
        y267.end_hp
    );

    let y268 = run_scenario(
        &reg,
        "support_hovertank",
        false,
        false,
        "spy_drone",
        100,
        90,
        240,
    );
    assert_eq!(&y268.flight_starts[..3], &[49, 63, 70]);
    assert!(
        (y268.end_hp - 993.19556).abs() < 0.05,
        "y268 HP mismatch: {}",
        y268.end_hp
    );

    let y269 = run_scenario(
        &reg,
        "support_hovertank",
        false,
        false,
        "spy_drone",
        100,
        180,
        240,
    );
    assert_eq!(&y269.flight_starts[..2], &[80, 89]);
    assert!(
        (y269.end_hp - 1094.3965).abs() < 0.05,
        "y269 HP mismatch: {}",
        y269.end_hp
    );
}

#[test]
fn m4_airborne_missile_tracks_and_hits_diving_submarine_without_submerged_acquisition() {
    let reg = core_registry();

    // Yaw 225..227: already-launched surface missile lands 62 dmg on diving Heavy Sub, then torpedo follows.
    let y225 = run_scenario(&reg, "missile_ship", false, true, "heavy_sub", 100, 0, 240);
    assert_eq!(y225.damage_ticks, vec![89, 218]);
    assert!((y225.end_hp - 896.0).abs() < 0.01, "y225={}", y225.end_hp);

    let y226 = run_scenario(&reg, "missile_ship", false, true, "heavy_sub", 100, 90, 240);
    assert_eq!(y226.damage_ticks, vec![94, 221]);
    assert!((y226.end_hp - 896.0).abs() < 0.01, "y226={}", y226.end_hp);

    let y227 = run_scenario(
        &reg,
        "missile_ship",
        false,
        true,
        "heavy_sub",
        100,
        180,
        240,
    );
    assert_eq!(y227.damage_ticks, vec![104, 225]);
    assert!((y227.end_hp - 896.0).abs() < 0.01, "y227={}", y227.end_hp);

    // Control: a non-torpedo surface unit (Tank) must still never acquire an already-submerged sub.
    let mut map = MapData::new(128, 72, TerrainKind::IndustrialFloor);
    for y in 0..72 {
        for x in 32..128 {
            map.set_tile(rw_types::TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 123, 2, audit_cfg(123, "sub_acq"));
    let sub = spawn(&mut w, 1, "heavy_sub", px(710, 610));
    w.step_ticks(120);
    assert!(
        w.unit(sub).expect("sub").is_submerged,
        "heavy_sub must finish diving before surface-only acquisition control"
    );
    let tank = spawn(&mut w, 0, "tank", px(610, 610));
    let hp_before = hp_f32(&w, sub);
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![tank],
            target: sub,
            queued: false,
        },
    );
    w.step(&[atk]);
    w.step_ticks(120);
    assert_eq!(
        hp_f32(&w, sub),
        hp_before,
        "surface-only Tank must not acquire an already-submerged submarine"
    );
}

#[test]
fn m5_nautilus_and_tank_approach_movement_matches_reference() {
    let reg = core_registry();

    // Aim 23: Submerged Nautilus attacking Builder Ship 260 px west turns in place instead of reversing.
    let aim23 = run_scenario(&reg, "nautilus", true, true, "builder_ship", 260, 180, 600);
    let (x60, y60, hdg60) = aim23.actor_pos_at_60.expect("tick 60 pose");
    assert!(
        (x60 - 610.0).abs() < 0.05 && (y60 - 610.0).abs() < 0.05,
        "aim23 pos@60=({x60},{y60})"
    );
    assert!((hdg60 - (-41.2)).abs() < 0.2, "aim23 hdg@60={hdg60}");
    assert_eq!(aim23.flight_starts.first().copied(), Some(299));
    assert!(
        (aim23.end_hp - 250.0).abs() < 0.01,
        "aim23 hp={}",
        aim23.end_hp
    );

    // Aim 100..101 (100 px controls) remain exact.
    let aim100 = run_scenario(&reg, "tank", false, false, "land_factory_t1", 100, 90, 600);
    assert_eq!(aim100.flight_starts[0], 24);
    assert!(
        (aim100.end_hp - 1000.0).abs() < 0.01,
        "aim100 hp={}",
        aim100.end_hp
    );

    let aim101 = run_scenario(&reg, "tank", false, false, "land_factory_t1", 100, 180, 600);
    assert_eq!(aim101.flight_starts[0], 44);
    assert!(
        (aim101.end_hp - 1000.0).abs() < 0.01,
        "aim101 hp={}",
        aim101.end_hp
    );

    // Aim 104 (140 px west): exact 7 hits and 1025 HP by tick 600.
    let aim104 = run_scenario(&reg, "tank", false, false, "land_factory_t1", 140, 180, 600);
    assert_eq!(
        aim104.damage_ticks.len(),
        7,
        "aim104 dmg={:?}",
        aim104.damage_ticks
    );
    assert!(
        (aim104.end_hp - 1025.0).abs() < 0.01,
        "aim104 hp={}",
        aim104.end_hp
    );
}
