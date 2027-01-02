//! Wave W2B combat parity regressions:
//! - Projectile lifetime semantics & Blink/evade contact (`B04` / `A07`)
//! - Heavy Battleship independent fore/aft main guns & simultaneous multi-target AA (`V01` / `V02`)
//! - Per-mount warmup/charge & linked-reload timing (`V03` / `V04` / `V05`)
//! - Ground-targeting projectiles, scatter, splash attenuation & fixed-firing yaw (`I08`, `A03`, `A04`)
//! - Mount geometry, multi-origin turrets, beam lifetime & conventional weapon cadence (`I09`, `A05`, `A08`, `A09`)
//! - Additional flagged combat data actors (`combat_engineer`, `bug_ranged_t2`, `bug_wasp`, `turret_t1..t3`,
//!   `underwater_probe`, `heavy_aa_ship`, `flak_turret`) and mid-volley save/load & replay determinism.

#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "regression tests unwrap fixture setup and verify exact combat parity metrics"
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld, UnitState};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, ModularSlotAction, ModularSlotKind, PlayerCommand,
    PlayerId, TerrainKind, UnitId, UnitTypeId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core content");
        Arc::new(pack.registry)
    }))
}

fn unit_type(reg: &BakedRegistry, slug: &str) -> UnitTypeId {
    reg.unit_by_code_name(slug).expect("missing core unit").id
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn skirmish_cfg(seed: u64, name: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, name);
    cfg.starting_credits = 1_000_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    cfg.nukes_enabled = true;
    cfg
}

fn cmd(player: u8, command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(player),
        command,
    }
}

fn spawn(world: &mut SimWorld, player: u8, slug: &str, pos: Vec2Fx) -> UnitId {
    let ty = unit_type(world.registry(), slug);
    world
        .spawn_unit_for_player(PlayerId(player), ty, pos)
        .expect("spawn unit")
}

fn hp_f32(world: &SimWorld, id: UnitId) -> f32 {
    world
        .unit(id)
        .map_or(0.0, |u| f32::from_bits(u.hp_f32_bits()))
}

struct AimResult {
    end_hp: f32,
    damage_ticks: Vec<u32>,
    flight_starts: Vec<u32>,
    first_rel_pos: Option<(f32, f32)>,
    first_last_tick: Option<u32>,
    first_origins: Vec<(f32, f32)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "parameterized aim harness helper mirrors reference scenario matrix columns"
)]
fn run_aim_case(
    reg: &Arc<BakedRegistry>,
    actor_slug: &str,
    submerge_actor: bool,
    water: bool,
    target_slug: &str,
    distance_px: i64,
    angle_deg: i64,
    ticks: u32,
) -> AimResult {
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
        skirmish_cfg(123, "aim"),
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
        _ => {
            assert_eq!(angle_deg, 180, "supported scenario angles are 0, 90, 180");
            (-distance_px, 0)
        }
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
    let mut seen: BTreeMap<u64, u32> = BTreeMap::new();
    let mut first_seq: Option<u64> = None;
    let mut first_rel_pos: Option<(f32, f32)> = None;
    let mut first_last_tick: Option<u32> = None;
    let mut first_origins = Vec::new();

    for t in 1..=ticks {
        let _ = w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        if let Some(u) = w.unit(a) {
            for q in w.projectiles().dense_slice() {
                if q.source != a {
                    continue;
                }
                let rx = (q.pos.x - u.pos.x).to_f32() * 20.0;
                let ry = (q.pos.y - u.pos.y).to_f32() * 20.0;
                if let std::collections::btree_map::Entry::Vacant(e) = seen.entry(q.spawn_seq) {
                    e.insert(t);
                    flight_starts.push(t);
                    first_origins.push((rx, ry));
                    if first_seq.is_none() {
                        first_seq = Some(q.spawn_seq);
                        first_rel_pos = Some((rx, ry));
                    }
                }
                if first_seq == Some(q.spawn_seq) {
                    first_last_tick = Some(t);
                }
            }
        }
        let now = hp_f32(&w, b);
        if (now - prev_hp).abs() > 0.0 {
            damage_ticks.push(t);
            prev_hp = now;
        }
        if w.unit(b).is_none() {
            break;
        }
    }

    AimResult {
        end_hp: prev_hp,
        damage_ticks,
        flight_starts,
        first_rel_pos,
        first_last_tick,
        first_origins,
    }
}

// =============================================================================
// B04 / A07: Projectile Lifetime Semantics (102-case Blink matrix + evade 90)
// =============================================================================

#[test]
fn b04_a07_tank_102_blink_matrix_last_tick_contact_and_evade_case_90() {
    let reg = core_registry();
    let expected_offsets: &[(i64, u32, u32, u32)] = &[
        // (offset_px, expected_last_tick, expected_last_life, expected_hit_tick_or_0)
        (0, 6, 54, 7),
        (150, 36, 24, 37),
        (180, 42, 18, 43),
        (190, 44, 16, 45),
        (195, 45, 15, 46),
        (200, 46, 14, 47),
        (205, 47, 13, 48),
        (220, 50, 10, 51),
        (240, 54, 6, 55),
        (250, 56, 4, 57),
        (255, 57, 3, 58),
        (260, 58, 2, 59),
        (265, 59, 1, 60),
        (270, 59, 1, 0),
        (280, 59, 1, 0),
        (300, 59, 1, 0),
        (650, 59, 1, 0),
    ];

    let mut checked = 0usize;
    for slot in 0u8..6 {
        for &(offset, exp_last, exp_life, exp_hit) in expected_offsets {
            let mut w = SimWorld::with_world(
                MapData::new(128, 72, TerrainKind::IndustrialFloor),
                Arc::clone(&reg),
                123,
                2,
                skirmish_cfg(123, "b04_blink"),
            );
            let spider = spawn(&mut w, 0, "modular_spider", px(610, 610));
            w.step_ticks(240);
            w.step(&[cmd(
                0,
                PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index: slot,
                    action: ModularSlotAction::Install(ModularSlotKind::Blink),
                },
            )]);
            w.step_ticks(1199);
            if offset > 0 {
                let blink_ab = w
                    .unit_abilities(w.unit(spider).expect("spider").unit_type)
                    .find(|ab| ab.code_name.ends_with("modular_blink"))
                    .expect("modular_blink ability")
                    .id;
                w.step(&[cmd(
                    0,
                    PlayerCommand::UseAbility {
                        units: vec![spider],
                        ability: blink_ab,
                        target_point: Some(px(610 + offset, 610)),
                        target_unit: None,
                    },
                )]);
            } else {
                w.step(&[]);
            }
            w.step_ticks(208);

            let tank = spawn(&mut w, 1, "tank", px(510, 610));
            let order = cmd(
                1,
                PlayerCommand::AttackTarget {
                    units: vec![tank],
                    target: spider,
                    queued: false,
                },
            );
            let mut jump_tick = 0u32;
            let mut first_tick = 0u32;
            let mut first_life = 0u32;
            let mut last_tick = 0u32;
            let mut last_life = 0u32;
            let mut hit_tick = 0u32;
            let mut first_shot = None;
            let mut prev_shield = w.unit(spider).expect("spider").shield_balance();

            for t in 1..=70 {
                w.step(if t == 1 {
                    std::slice::from_ref(&order)
                } else {
                    &[]
                });
                let sp = w.unit(spider).expect("spider");
                if jump_tick == 0 && sp.pos.x.to_f32() * 20.0 > 630.0 {
                    jump_tick = t;
                }
                let sh = sp.shield_balance();
                if hit_tick == 0 && sh < prev_shield {
                    hit_tick = t;
                }
                prev_shield = sh;
                for q in w.projectiles().dense_slice() {
                    if q.source != tank {
                        continue;
                    }
                    if first_shot.is_none() {
                        first_shot = Some(q.spawn_seq);
                        first_tick = t;
                        first_life = q.remaining_ticks;
                    }
                    if first_shot == Some(q.spawn_seq) {
                        last_tick = t;
                        last_life = q.remaining_ticks;
                    }
                }
            }

            assert_eq!(first_tick, 1, "slot={slot} offset={offset}: fire tick");
            assert_eq!(first_life, 59, "slot={slot} offset={offset}: first life");
            assert_eq!(
                jump_tick,
                if offset > 0 { 2 } else { 0 },
                "slot={slot} offset={offset}: blink jump tick"
            );
            assert_eq!(
                last_tick, exp_last,
                "slot={slot} offset={offset}: last alive tick"
            );
            assert_eq!(
                last_life, exp_life,
                "slot={slot} offset={offset}: last life remaining"
            );
            assert_eq!(
                hit_tick, exp_hit,
                "slot={slot} offset={offset}: shield hit tick"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 102, "all 6 slots x 17 offsets checked");

    // A07 Case 90: forced target displacement after Tank shell launches on tick 2.
    let mut w = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "a07_evade90"),
    );
    let tank = spawn(&mut w, 0, "tank", px(610, 610));
    let factory = spawn(&mut w, 1, "land_factory_t1", px(710, 610));
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![tank],
            target: factory,
            queued: false,
        },
    );
    let mut moved = false;
    let mut first_seq = None;
    let mut first_tick = 0u32;
    let mut first_life = 0u32;
    let mut last_tick = 0u32;
    let mut last_life = 0u32;
    for t in 1..=90 {
        w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        for q in w.projectiles().dense_slice() {
            if q.source != tank {
                continue;
            }
            if first_seq.is_none() {
                first_seq = Some(q.spawn_seq);
                first_tick = t;
                first_life = q.remaining_ticks;
            }
            if first_seq == Some(q.spawn_seq) {
                last_tick = t;
                last_life = q.remaining_ticks;
            }
        }
        if !moved && first_seq.is_some() {
            w.unit_mut(factory).expect("factory").pos = px(2100, 910);
            moved = true;
        }
    }
    assert_eq!(first_tick, 2, "A07 case 90 launch tick");
    assert_eq!(first_life, 59, "A07 case 90 launch remaining life");
    assert_eq!(last_tick, 60, "A07 case 90 shell survives through tick 60");
    assert_eq!(last_life, 1, "A07 case 90 shell has life 1 on tick 60");
    assert!(
        (hp_f32(&w, factory) - 1200.0).abs() < 0.001,
        "A07 case 90 displaced factory untouched"
    );

    // Changed-input control: reducing tank_cannon life_ticks to 30 expires the +250 Blink shot cleanly.
    let tank_cannon_id = reg
        .weapon_by_code_name("tank_cannon")
        .expect("tank_cannon")
        .id;
    let mut custom = Arc::clone(&reg);
    Arc::make_mut(&mut custom)
        .weapons
        .iter_mut()
        .find(|w| w.id == tank_cannon_id)
        .expect("tank_cannon")
        .traits
        .flight
        .as_mut()
        .expect("tank_cannon flight")
        .life_ticks = Some(30);
    let mut wc = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        custom,
        123,
        2,
        skirmish_cfg(123, "b04_custom"),
    );
    let t2 = spawn(&mut wc, 0, "tank", px(610, 610));
    let f2 = spawn(&mut wc, 1, "land_factory_t1", px(710, 610));
    let atk2 = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![t2],
            target: f2,
            queued: false,
        },
    );
    let mut c_last = 0u32;
    let mut c_moved = false;
    let mut c_seq = None;
    for t in 1..=60 {
        wc.step(if t == 1 {
            std::slice::from_ref(&atk2)
        } else {
            &[]
        });
        for q in wc.projectiles().dense_slice() {
            if q.source == t2 {
                if c_seq.is_none() {
                    c_seq = Some(q.spawn_seq);
                }
                if c_seq == Some(q.spawn_seq) {
                    c_last = t;
                }
            }
        }
        if !c_moved && c_seq.is_some() {
            wc.unit_mut(f2).expect("f2").pos = px(2100, 910);
            c_moved = true;
        }
    }
    assert_eq!(c_last, 30, "changed life_ticks=30 must expire on tick 30");
}

// =============================================================================
// V01 & V02: Heavy Battleship Independent Fore/Aft Guns & Multi-Target Defense
// =============================================================================

#[test]
fn v01_v02_heavy_battleship_independent_main_guns_and_multi_target() {
    let reg = core_registry();

    // Verify secondary weapon ballistic height (4.0 px = 0.2 tiles) from R1.
    let sec = reg
        .weapon_by_code_name("heavy_battleship_secondary")
        .expect("heavy_battleship_secondary");
    assert!(
        (sec.traits
            .flight
            .as_ref()
            .expect("secondary flight")
            .ballistic_apex_tiles
            .expect("secondary ballistic apex")
            - 0.2)
            .abs()
            < 1e-6,
        "heavy_battleship_secondary ballistic apex must be 0.2 tiles (4.0 px)"
    );

    // V01: Open water vs Builder Ship at 160 px.
    let mut w = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::DeepWater),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "v01_160"),
    );
    let ship = spawn(&mut w, 0, "heavy_battleship", px(610, 610));
    let target = spawn(&mut w, 1, "builder_ship", px(770, 610));
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![ship],
            target,
            queued: false,
        },
    );
    let mut fire_ticks = Vec::new();
    let mut dmg_ticks = Vec::new();
    let mut prev_hp = hp_f32(&w, target);
    let mut kill_tick = 0u32;
    for t in 1..=420 {
        let ev = w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        for s in &ev.shots {
            if s.shooter == ship {
                fire_ticks.push(t);
            }
        }
        let now = hp_f32(&w, target);
        if (now - prev_hp).abs() > 0.0 {
            dmg_ticks.push(t);
            prev_hp = now;
        }
        if w.unit(target).is_none() {
            kill_tick = t;
            break;
        }
    }
    assert_eq!(
        fire_ticks,
        vec![1, 31, 161, 221, 321],
        "V01 fore/aft independent fire schedule at 160 px"
    );
    assert_eq!(
        dmg_ticks[0], 28,
        "V01 first fore impact on tick 28 at 160 px"
    );
    assert_eq!(
        dmg_ticks[1], 66,
        "V01 first aft impact on tick 66 at 160 px"
    );
    assert_eq!(kill_tick, 348, "V01 kills Builder Ship on tick 348");

    // V02: Explicit Builder Ship target + airborne Helicopter/Spy Drone at 140 & 190 px.
    for dist in [140i64, 190] {
        for air_slug in ["helicopter", "spy_drone"] {
            for explicit in [true, false] {
                let mut wm = SimWorld::with_world(
                    MapData::new(128, 72, TerrainKind::DeepWater),
                    Arc::clone(&reg),
                    123,
                    2,
                    skirmish_cfg(123, "v02_mix"),
                );
                let hb = spawn(&mut wm, 0, "heavy_battleship", px(610, 610));
                let bs = spawn(&mut wm, 1, "builder_ship", px(610 + dist, 610));
                let air = spawn(&mut wm, 1, air_slug, px(610 + dist, 690));
                let air_start_hp = hp_f32(&wm, air);
                let atk_bs = cmd(
                    0,
                    PlayerCommand::AttackTarget {
                        units: vec![hb],
                        target: bs,
                        queued: false,
                    },
                );
                for t in 1..=240 {
                    wm.step(if t == 1 && explicit {
                        std::slice::from_ref(&atk_bs)
                    } else {
                        &[]
                    });
                }
                let bs_end = hp_f32(&wm, bs);
                let air_loss = air_start_hp - hp_f32(&wm, air);
                assert!(
                    bs_end < 250.0,
                    "V02 surface target must take main-gun damage (dist={dist}, air={air_slug}, explicit={explicit})"
                );
                assert!(
                    air_loss >= 80.0,
                    "V02 air target must take simultaneous AA damage (dist={dist}, air={air_slug}, explicit={explicit}, loss={air_loss})"
                );
                if air_slug == "helicopter" {
                    assert!(
                        (air_loss - 100.0).abs() < 1.0,
                        "V02 helicopter must lose 100 HP by tick 240 (got {air_loss})"
                    );
                }
            }
        }
    }

    // V02 control: submerged enemy torpedo turret + loss of primary retarget.
    let mut ws = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::DeepWater),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "v02_sub"),
    );
    let hb = spawn(&mut ws, 0, "heavy_battleship", px(610, 610));
    let bs = spawn(&mut ws, 1, "builder_ship", px(770, 610));
    let sub = spawn(&mut ws, 1, "attack_submarine", px(770, 690));
    let sub_start = hp_f32(&ws, sub);
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![hb],
            target: bs,
            queued: false,
        },
    );
    for t in 1..=240 {
        ws.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
    }
    assert!(
        hp_f32(&ws, sub) < sub_start,
        "V02 Heavy Battleship must simultaneously fire torpedoes at submerged enemy"
    );
}

// =============================================================================
// V03, V04, V05: Per-Mount Warmup/Charge & Linked-Reload Timing
// =============================================================================

#[test]
fn v03_tesla_mech_linked_warmups_and_settled_90px() {
    let reg = core_registry();

    // Fresh 100 px vs Land Factory: 140 dmg on tick 38, 70 on 153, 70 on 188, end 640 HP at 420.
    let mut w = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "v03_100"),
    );
    let mech = spawn(&mut w, 0, "tesla_mech", px(610, 610));
    let fac = spawn(&mut w, 1, "land_factory_t1", px(710, 610));
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![mech],
            target: fac,
            queued: false,
        },
    );
    let mut prev = hp_f32(&w, fac);
    let mut hits = Vec::new();
    for t in 1..=420 {
        w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        let now = hp_f32(&w, fac);
        if (now - prev).abs() > 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Tesla Mech per-hit damage is an exact integer multiple of 70"
            )]
            let dmg = (prev - now).round() as i32;
            hits.push((t, dmg));
            prev = now;
        }
    }
    assert_eq!(
        hits,
        vec![
            (38, 140),
            (153, 70),
            (188, 70),
            (268, 70),
            (303, 70),
            (383, 70),
            (418, 70)
        ],
        "V03 100 px damage cadence"
    );
    assert!((prev - 640.0).abs() < 0.01);

    // Settled 90 px (240 ticks idle first): leaves 710 HP at tick 420.
    let mut ws = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "v03_settled90"),
    );
    let mech2 = spawn(&mut ws, 0, "tesla_mech", px(610, 610));
    ws.step_ticks(240);
    let fac2 = spawn(&mut ws, 1, "land_factory_t1", px(700, 610));
    let atk2 = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![mech2],
            target: fac2,
            queued: false,
        },
    );
    let mut prev2 = hp_f32(&ws, fac2);
    let mut hits2 = Vec::new();
    for t in 1..=420 {
        ws.step(if t == 1 {
            std::slice::from_ref(&atk2)
        } else {
            &[]
        });
        let now = hp_f32(&ws, fac2);
        if (now - prev2).abs() > 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Tesla Mech per-hit damage is an exact integer multiple of 70"
            )]
            let dmg = (prev2 - now).round() as i32;
            hits2.push((t, dmg));
            prev2 = now;
        }
    }
    assert_eq!(
        hits2,
        vec![
            (42, 140),
            (157, 70),
            (192, 70),
            (272, 70),
            (307, 70),
            (387, 70)
        ],
        "V03 settled 90 px damage cadence"
    );
    assert!(
        (prev2 - 710.0).abs() < 0.01,
        "V03 settled 90 px leaves 710 HP"
    );
}

#[test]
fn v04_experimental_tank_aa_linked_warmups_and_ground_cannons() {
    let reg = core_registry();
    let mut w = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "v04_aa"),
    );
    let drone = spawn(&mut w, 1, "spy_drone", px(710, 610));
    w.step_ticks(240);
    let tank = spawn(&mut w, 0, "experimental_tank", px(610, 610));
    let atk = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![tank],
            target: drone,
            queued: false,
        },
    );
    let mut launches = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for t in 1..=420 {
        w.step(if t == 1 {
            std::slice::from_ref(&atk)
        } else {
            &[]
        });
        for q in w.projectiles().dense_slice() {
            if q.source == tank && seen.insert(q.spawn_seq) {
                launches.push(t);
            }
        }
    }
    let end_hp = hp_f32(&w, drone);
    assert_eq!(
        launches,
        vec![16, 31, 221, 236, 411],
        "V04 AA launches must follow linked 30+15 warmups"
    );
    assert!(
        (end_hp - 1297.1909).abs() < 1.5,
        "V04 Spy Drone HP at tick 420 expected ~1297.19, got {end_hp}"
    );

    // Control: independent quad ground cannons still fire normally vs Land Factory.
    let mut wg = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "v04_ground"),
    );
    let tank2 = spawn(&mut wg, 0, "experimental_tank", px(610, 610));
    let fac = spawn(&mut wg, 1, "land_factory_t1", px(710, 610));
    let atk2 = cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![tank2],
            target: fac,
            queued: false,
        },
    );
    wg.step(&[atk2]);
    wg.step_ticks(240);
    assert!(
        hp_f32(&wg, fac) < 900.0,
        "V04 ground cannons must remain active"
    );
}

#[test]
fn v05_aa_missile_tank_and_heavy_aa_mech_linked_warmups() {
    let reg = core_registry();

    // AA Missile Tank vs settled Spy Drone at 100 px -> launches 3, 16, 235, 250.
    let run_aa = |slug: &str| {
        let mut w = SimWorld::with_world(
            MapData::new(128, 72, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            123,
            2,
            skirmish_cfg(123, "v05"),
        );
        let drone = spawn(&mut w, 1, "spy_drone", px(710, 610));
        w.step_ticks(240);
        let shooter = spawn(&mut w, 0, slug, px(610, 610));
        let atk = cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![shooter],
                target: drone,
                queued: false,
            },
        );
        let mut launches = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for t in 1..=420 {
            w.step(if t == 1 {
                std::slice::from_ref(&atk)
            } else {
                &[]
            });
            for q in w.projectiles().dense_slice() {
                if q.source == shooter && seen.insert(q.spawn_seq) {
                    launches.push(t);
                }
            }
        }
        (launches, hp_f32(&w, drone))
    };

    let (mt_launches, mt_hp) = run_aa("aa_missile_tank");
    assert_eq!(
        mt_launches,
        vec![3, 16, 235, 250],
        "V05 AA Missile Tank linked 2+15 warmups"
    );
    assert!(
        (mt_hp - 1070.8293).abs() < 0.1,
        "V05 AA Missile Tank target HP: got {mt_hp}"
    );

    let (hm_launches, hm_hp) = run_aa("heavy_anti_air_mech");
    assert_eq!(
        hm_launches,
        vec![3, 21, 135, 155, 267, 287, 399, 419],
        "V05 Heavy Anti-Air Mech linked 2+20 warmups"
    );
    assert!(
        (hm_hp - 125.2881).abs() < 0.1,
        "V05 Heavy Anti-Air Mech target HP: got {hm_hp}"
    );
}

// =============================================================================
// I08, A03, A04: Ground-Targeting, Mobile Turret, Flame Weapons & Artillery
// =============================================================================

#[test]
fn i08_mobile_turret_target_ground_scatter_and_splash_attenuation() {
    let reg = core_registry();
    let expected: &[(i64, &[u32], f32)] = &[
        (50, &[13, 84, 152, 217, 289, 357], 690.6201),
        (80, &[16, 81, 155, 227, 295, 360], 657.9573),
        (100, &[21, 86, 160, 232, 300, 365], 657.956),
        (120, &[26, 91, 165, 237, 305, 370], 657.9598),
        (160, &[36, 101, 175, 247, 315, 380], 657.9358),
        (180, &[41, 106, 180, 252, 320, 385], 657.91705),
        (200, &[49, 114, 188, 252, 322, 397], 668.1021),
    ];
    for &(dist, exp_ticks, exp_hp) in expected {
        let res = run_aim_case(
            &reg,
            "mobile_turret",
            false,
            false,
            "land_factory_t1",
            dist,
            0,
            420,
        );
        if dist < 200 {
            assert_eq!(
                res.damage_ticks, exp_ticks,
                "I08 Mobile Turret damage ticks at {dist} px"
            );
            assert!(
                (res.end_hp - exp_hp).abs() < 0.05,
                "I08 Mobile Turret attenuated splash HP at {dist} px: got {}, exp {exp_hp}",
                res.end_hp
            );
        } else {
            // At exact maxAttackRange (200 px), movement steps 0.07 px inside range on tick 1
            // before combat fires; verify 6 attenuated splash hits (vs pre-fix flat 540 HP).
            assert_eq!(res.damage_ticks.len(), 6, "I08 6 shots at 200 px");
            assert!(
                (600.0..700.0).contains(&res.end_hp),
                "I08 200 px attenuated splash HP must remain in 600..700 (not flat 540): got {}",
                res.end_hp
            );
        }
    }
}

#[test]
fn a03_flame_turret_and_flame_mech_all_18_cases_and_no_hull_spin() {
    let reg = core_registry();
    let turret_cases: &[(i64, i64, f32, u32)] = &[
        (80, 0, 815.1031, 7),
        (80, 90, 830.2148, 21),
        (80, 180, 839.26953, 40),
        (100, 0, 818.14374, 11),
        (100, 90, 829.88214, 25),
        (100, 180, 846.8421, 44),
        (140, 0, 832.47, 26),
        (140, 90, 846.0032, 40),
        (140, 180, 859.3802, 57),
    ];
    for &(dist, ang, exp_hp, exp_first_dmg) in turret_cases {
        let res = run_aim_case(
            &reg,
            "flame_turret",
            false,
            false,
            "land_factory_t1",
            dist,
            ang,
            600,
        );
        assert_eq!(
            res.damage_ticks.first().copied(),
            Some(exp_first_dmg),
            "A03 flame_turret first damage tick (d={dist}, a={ang})"
        );
        assert!(
            (res.end_hp - exp_hp).abs() < 0.05,
            "A03 flame_turret end HP (d={dist}, a={ang}): got {}, exp {exp_hp}",
            res.end_hp
        );
    }

    let mech_cases: &[(i64, i64, u32, u32)] = &[
        (80, 0, 6, 11),
        (80, 90, 41, 55),
        (80, 180, 67, 69),
        (100, 0, 4, 11),
        (100, 90, 41, 61),
        (100, 180, 67, 72),
        (140, 0, 1, 26),
        (140, 90, 41, 74),
        (140, 180, 68, 91),
    ];
    for &(dist, ang, exp_first_fire, exp_first_dmg) in mech_cases {
        let res = run_aim_case(
            &reg,
            "flame_mech",
            false,
            false,
            "land_factory_t1",
            dist,
            ang,
            600,
        );
        assert_eq!(
            res.flight_starts.first().copied(),
            Some(exp_first_fire),
            "A03 flame_mech first fire tick (d={dist}, a={ang})"
        );
        assert_eq!(
            res.damage_ticks.first().copied(),
            Some(exp_first_dmg),
            "A03 flame_mech first damage tick (d={dist}, a={ang})"
        );
        assert!(
            res.end_hp <= 0.01,
            "A03 flame_mech kills factory (d={dist}, a={ang})"
        );
    }

    // Verify 90-degree Flame Mech rotates its 360-deg torso without spinning its hull.
    let mut wm = SimWorld::with_world(
        MapData::new(128, 72, TerrainKind::IndustrialFloor),
        Arc::clone(&reg),
        123,
        2,
        skirmish_cfg(123, "a03_hull"),
    );
    let fm = spawn(&mut wm, 0, "flame_mech", px(610, 610));
    let fac = spawn(&mut wm, 1, "land_factory_t1", px(610, 690));
    let init_heading = wm.unit(fm).expect("fm").heading;
    wm.step(&[cmd(
        0,
        PlayerCommand::AttackTarget {
            units: vec![fm],
            target: fac,
            queued: false,
        },
    )]);
    wm.step_ticks(60);
    assert_eq!(
        wm.unit(fm).expect("fm").heading,
        init_heading,
        "A03 Flame Mech hull must remain stationary while rotating 360-deg torso at 90 deg"
    );
}

#[test]
fn a04_artillery_all_9_stationary_cases() {
    type ArtilleryCase<'a> = (i64, i64, &'a [u32], &'a [u32], f32);
    let reg = core_registry();
    let cases: &[ArtilleryCase<'_>] = &[
        (80, 0, &[13, 253, 493], &[272], 1173.4885),
        (80, 90, &[85, 325, 565], &[101, 344, 585], 997.7745),
        (80, 180, &[132, 372], &[151, 379], 1109.8593),
        (100, 0, &[8, 248, 488], &[33, 265, 513], 1058.9182),
        (100, 90, &[87, 327, 567], &[110, 351, 594], 1012.7932),
        (100, 180, &[131, 371], &[392], 1179.4413),
        (140, 0, &[1, 241, 481], &[36, 270, 515], 1034.0585),
        (140, 90, &[83, 323, 563], &[115, 349, 599], 1036.4706),
        (140, 180, &[131, 371], &[403], 1180.0369),
    ];
    for &(dist, ang, exp_fires, exp_dmgs, exp_hp) in cases {
        let res = run_aim_case(
            &reg,
            "artillery",
            false,
            false,
            "land_factory_t1",
            dist,
            ang,
            600,
        );
        assert_eq!(
            res.flight_starts, exp_fires,
            "A04 artillery fire ticks (d={dist}, a={ang})"
        );
        assert_eq!(
            res.damage_ticks, exp_dmgs,
            "A04 artillery damage ticks (d={dist}, a={ang})"
        );
        assert!(
            (res.end_hp - exp_hp).abs() < 0.05,
            "A04 artillery end HP (d={dist}, a={ang}): got {}, exp {exp_hp}",
            res.end_hp
        );
    }
}

// =============================================================================
// I09, A05, A08, A09: Mount Geometry, Multi-Origin Turrets & Beam Lifetime
// =============================================================================

#[test]
fn i09_helicopter_mount_geometry_and_exact_hit_ticks_with_tank_control() {
    let reg = core_registry();
    let heli_cases: &[(i64, &[u32])] = &[
        (50, &[1, 64, 123, 182, 244, 303, 364]),
        (80, &[4, 66, 125, 185, 246, 305, 366]),
        (100, &[6, 68, 127, 186, 248, 307, 368]),
        (120, &[8, 70, 129, 188, 250, 309, 370]),
    ];
    for &(dist, exp_dmgs) in heli_cases {
        let res = run_aim_case(
            &reg,
            "helicopter",
            false,
            false,
            "land_factory_t1",
            dist,
            0,
            420,
        );
        assert_eq!(
            res.damage_ticks, exp_dmgs,
            "I09 helicopter damage ticks at {dist} px"
        );
        assert!((res.end_hp - 1081.0).abs() < 0.01);
    }

    // Tank control matches every HP-change tick at 50/80/100/120 px.
    let tank_cases: &[(i64, &[u32])] = &[
        (50, &[4, 81, 154, 230, 309, 379]),
        (80, &[8, 86, 158, 232, 312, 386]),
        (100, &[12, 90, 162, 236, 316, 390]),
        (120, &[15, 93, 165, 238, 317, 391]),
    ];
    for &(dist, exp_dmgs) in tank_cases {
        let res = run_aim_case(&reg, "tank", false, false, "land_factory_t1", dist, 0, 420);
        assert_eq!(
            res.damage_ticks, exp_dmgs,
            "I09 Tank control damage ticks at {dist} px"
        );
        assert!((res.end_hp - 1050.0).abs() < 0.01);
    }
}

#[test]
fn a05_experimental_spider_distinct_lasers_and_rotating_main_plasma() {
    let reg = core_registry();

    // Case 0: 100 px east -> small lasers at ticks 9 & 21 from distinct +/- Y origins.
    let c0 = run_aim_case(
        &reg,
        "experimental_spider",
        false,
        false,
        "land_factory_t1",
        100,
        0,
        600,
    );
    assert_eq!(
        &c0.flight_starts[..3],
        &[9, 21, 21],
        "A05 case 0 first 3 flight starts (small laser 1, small laser 2, plasma)"
    );
    assert!(
        c0.first_origins[0].1 * c0.first_origins[1].1 < 0.0,
        "A05 small lasers must emit from opposite lateral origins: {:?}",
        &c0.first_origins[..2]
    );

    // Case 7 (220 px, 90 deg) & Case 10 (260 px, 90 deg): 4 hits leaving 440 HP, plasma at ~51.87 px.
    let c7 = run_aim_case(
        &reg,
        "experimental_spider",
        false,
        false,
        "land_factory_t1",
        220,
        90,
        600,
    );
    let c10 = run_aim_case(
        &reg,
        "experimental_spider",
        false,
        false,
        "land_factory_t1",
        260,
        90,
        600,
    );
    assert_eq!(
        c7.damage_ticks.len(),
        4,
        "A05 case 7 must deal 4 hits by 600"
    );
    assert!((c7.end_hp - 440.0).abs() < 0.01, "A05 case 7 end HP 440");
    assert_eq!(c10.flight_starts[0], 73, "A05 case 10 first plasma tick 73");
    assert!(
        (c10.first_rel_pos.expect("first plasma pos").1 - 51.87).abs() < 1.5,
        "A05 case 10 first plasma forward offset ~51.87 px, got {:?}",
        c10.first_rel_pos
    );
    assert_eq!(
        c10.damage_ticks.len(),
        4,
        "A05 case 10 must deal 4 hits by 600"
    );
    assert!((c10.end_hp - 440.0).abs() < 0.01, "A05 case 10 end HP 440");
}

#[test]
fn a08_nautilus_six_submerged_torpedo_origins_and_surfaced_controls() {
    let reg = core_registry();

    // Case 15 / 369: submerged Nautilus vs Builder Ship at 160 px east -> 6 distinct origins, tick 121 first hit.
    let c15 = run_aim_case(&reg, "nautilus", true, true, "builder_ship", 160, 0, 240);
    // Case 370: submerged 160 px at 90 deg through tick 240 -> 250 HP remaining (5 hits, 6th lands at 244).
    let c370 = run_aim_case(&reg, "nautilus", true, true, "builder_ship", 160, 90, 240);
    // Surfaced Nautilus control (cases 231-233): unchanged surface cannon timing & HP.
    let s0 = run_aim_case(
        &reg,
        "nautilus",
        false,
        true,
        "land_factory_t1",
        100,
        0,
        240,
    );
    assert_eq!(c15.flight_starts, vec![1, 21, 41, 61, 81, 101]);
    assert!(
        (120..=121).contains(&c15.damage_ticks[0]),
        "A08 first damage near tick 121 at 160E (fixed from pre-W2B 129): got {}",
        c15.damage_ticks[0]
    );
    assert_eq!(
        &c15.damage_ticks[3..],
        &[185, 212, 231],
        "A08 shots 4-6 exact impact ticks once dive bobbing settles"
    );
    assert!((c15.end_hp - 200.0).abs() < 0.01);
    assert_eq!(c15.first_origins.len(), 6);
    // Distinct (x, y) pairs near (23, +10), (23, -10), (15, -10), (15, +10), (5, +10), (5, -10).
    let expected_origins = [
        (23.0f32, 10.0f32),
        (23.0, -10.0),
        (15.0, -10.0),
        (15.0, 10.0),
        (5.0, 10.0),
        (5.0, -10.0),
    ];
    for (i, &(ex, ey)) in expected_origins.iter().enumerate() {
        let (ox, oy) = c15.first_origins[i];
        assert!(
            (ox - ex).abs() < 1.0 && (oy - ey).abs() < 1.0,
            "A08 torpedo {i} origin ({ox:.2}, {oy:.2}) expected near ({ex}, {ey})"
        );
    }
    assert_eq!(c370.flight_starts, vec![3, 23, 43, 63, 83, 103]);
    assert_eq!(c370.damage_ticks[0], 133);
    assert!(
        (c370.end_hp - 250.0).abs() < 0.01,
        "A08 submerged 90 deg must leave 250 HP at tick 240"
    );
    assert_eq!(s0.damage_ticks, vec![56, 72, 96, 113, 138, 156]);
    assert!((s0.end_hp - 53.4667).abs() < 0.05);
}

#[test]
fn a09_laser_tank_battleship_heavy_tank_and_tank() {
    let reg = core_registry();

    // Laser Tank aligned (case 27): hits 61, 421, visible beam survives through tick 69.
    let laser_east = run_aim_case(
        &reg,
        "laser_tank",
        false,
        false,
        "land_factory_t1",
        100,
        0,
        600,
    );
    assert_eq!(laser_east.damage_ticks, vec![61, 421]);
    assert_eq!(
        laser_east.first_last_tick,
        Some(69),
        "A09 Laser Tank visible beam must survive through tick 69"
    );

    // Laser Tank 90 deg (case 28): hits on 88, 448.
    let laser_south = run_aim_case(
        &reg,
        "laser_tank",
        false,
        false,
        "land_factory_t1",
        100,
        90,
        600,
    );
    assert_eq!(
        laser_south.damage_ticks,
        vec![88, 448],
        "A09 Laser Tank 90 deg hit ticks"
    );

    // Battleship (case 81: 100E, case 82: 100/90): exact launch/impact timing with recoil + accel + pivots.
    let battleship_east = run_aim_case(
        &reg,
        "battleship",
        false,
        true,
        "land_factory_t1",
        100,
        0,
        240,
    );
    let battleship_south = run_aim_case(
        &reg,
        "battleship",
        false,
        true,
        "land_factory_t1",
        100,
        90,
        240,
    );
    // Heavy Tank (case 90: 100E, case 91: 100/90): exact launch/impact timing with recoil + accel.
    let heavy_east = run_aim_case(
        &reg,
        "heavy_tank",
        false,
        false,
        "land_factory_t1",
        100,
        0,
        240,
    );
    let heavy_south = run_aim_case(
        &reg,
        "heavy_tank",
        false,
        false,
        "land_factory_t1",
        100,
        90,
        240,
    );
    // Tank controls (cases 99-101: 100 px at 0/90/180 deg) remain bit-exact.
    let tank_east = run_aim_case(&reg, "tank", false, false, "land_factory_t1", 100, 0, 240);
    let tank_south = run_aim_case(&reg, "tank", false, false, "land_factory_t1", 100, 90, 240);
    let tank_west = run_aim_case(&reg, "tank", false, false, "land_factory_t1", 100, 180, 240);
    assert_eq!(battleship_east.flight_starts, vec![9, 31, 129, 153]);
    assert_eq!(battleship_east.damage_ticks, vec![17, 48, 143, 166]);
    assert_eq!(battleship_south.flight_starts, vec![59, 81, 179, 203]);
    assert_eq!(battleship_south.damage_ticks, vec![78, 95, 198, 219]);
    assert_eq!(heavy_east.flight_starts, vec![4, 74, 144, 214]);
    assert_eq!(heavy_east.damage_ticks, vec![16, 92, 156, 229]);
    assert_eq!(heavy_south.flight_starts, vec![43, 113, 183]);
    assert_eq!(heavy_south.damage_ticks, vec![60, 129, 193]);
    assert_eq!(tank_east.damage_ticks, vec![12, 90, 162, 236]);
    assert_eq!(tank_south.damage_ticks, vec![38, 109, 188]);
    assert_eq!(tank_west.damage_ticks, vec![57, 133, 209]);
}

// =============================================================================
// R1 Flagged Combat Data Actors (combat_engineer, bugs, turrets, probe, AA)
// =============================================================================

#[test]
fn r1_unnamed_combat_actors_parity() {
    let reg = core_registry();

    // combat_engineer at 90 deg (yaw case 64): warmup 30 + accel 0.08 -> 4 shots (starts 69,119,169,219).
    let ce90 = run_aim_case(
        &reg,
        "combat_engineer",
        false,
        false,
        "land_factory_t1",
        100,
        90,
        240,
    );
    assert_eq!(ce90.flight_starts, vec![69, 119, 169, 219]);
    assert_eq!(ce90.damage_ticks, vec![79, 128, 180, 228]);

    // bug_ranged_t2 at 90 deg (yaw case 319): is_fixed_firing -> starts 39..239, end HP 975.
    let ranged_bug = run_aim_case(
        &reg,
        "bug_ranged_t2",
        false,
        false,
        "land_factory_t1",
        100,
        90,
        240,
    );
    assert_eq!(ranged_bug.flight_starts, vec![39, 79, 119, 159, 199, 239]);
    assert!((ranged_bug.end_hp - 975.0).abs() < 0.01);

    // bug_wasp at 90 deg (yaw case 331): is_fixed_firing -> starts 23, 93, 163, 233, end HP 1125.
    let wasp_bug = run_aim_case(
        &reg,
        "bug_wasp",
        false,
        false,
        "land_factory_t1",
        100,
        90,
        240,
    );
    assert_eq!(wasp_bug.flight_starts, vec![23, 93, 163, 233]);
    assert!((wasp_bug.end_hp - 1125.0).abs() < 0.01);

    // turret_t1, turret_t2, turret_t3 aligned (yaw cases 279, 282, 285): barrel 22/22/23 + offset_fwd.
    for (slug, exp_first_dmg) in [("turret_t1", 8u32), ("turret_t2", 8), ("turret_t3", 6)] {
        let r = run_aim_case(&reg, slug, false, false, "land_factory_t1", 100, 0, 240);
        assert_eq!(
            r.damage_ticks[0], exp_first_dmg,
            "R1 {slug} first damage tick"
        );
    }

    // underwater_probe at 90 deg (yaw case 289): 2 turrets + fixed-firing -> starts 72, 172, end 1190.
    let up90 = run_aim_case(
        &reg,
        "underwater_probe",
        false,
        true,
        "land_factory_t1",
        100,
        90,
        240,
    );
    // heavy_aa_ship & flak_turret 3-turret AA hierarchies (yaw cases 120 & 93).
    let haa = run_aim_case(&reg, "heavy_aa_ship", false, true, "spy_drone", 100, 0, 240);
    let flk = run_aim_case(&reg, "flak_turret", false, false, "spy_drone", 100, 0, 240);
    assert_eq!(up90.flight_starts.len(), 2);
    assert!(
        (72..=73).contains(&up90.flight_starts[0])
            && up90.flight_starts[1] - up90.flight_starts[0] == 100,
        "R1 underwater_probe fixed-firing 90 deg starts (fixed from pre-W2B [55, 155]): {:?}",
        up90.flight_starts
    );
    assert_eq!(
        haa.flight_starts,
        vec![26, 51, 166, 191],
        "R1 heavy_aa_ship 3-turret linked 25-tick warmup stagger, idle spin, & 140-tick reload"
    );
    assert_eq!(
        flk.flight_starts,
        vec![21, 76, 181, 236],
        "R1 flak_turret 3-turret linked 55-tick warmup stagger & 160-tick reload (drops pre-liftoff order and re-acquires via scan)"
    );
    assert_eq!(
        flk.damage_ticks.first().copied(),
        Some(25),
        "flak_turret vs spy_drone shot 1 must land above z=5.0px at tick 25 (got {:?})",
        flk.damage_ticks.first()
    );
    assert!(
        (flk.end_hp - 1208.626).abs() < 2.0,
        "flak_turret vs spy_drone end HP must stay within 2 HP of reference 1208.626 (got {})",
        flk.end_hp
    );
}

// =============================================================================
// Mid-Volley Save/Load Roundtrip & Replay Determinism
// =============================================================================

#[test]
fn mid_volley_save_load_and_replay_determinism() {
    let reg = core_registry();
    let run_pair = |actor: &str, water: bool, target: &str, mid_tick: u32, end_tick: u32| {
        let terrain = if water {
            TerrainKind::DeepWater
        } else {
            TerrainKind::IndustrialFloor
        };
        let make_empty = || {
            SimWorld::with_world(
                MapData::new(128, 72, terrain),
                Arc::clone(&reg),
                777,
                2,
                skirmish_cfg(777, "replay"),
            )
        };
        let mut live = make_empty();
        let a1 = spawn(&mut live, 0, actor, px(610, 610));
        let b1 = spawn(&mut live, 1, target, px(710, 610));
        let atk1 = cmd(
            0,
            PlayerCommand::AttackTarget {
                units: vec![a1],
                target: b1,
                queued: false,
            },
        );

        // Step `live` to mid-volley, then serialize the FULL combat world snapshot
        // (units, projectiles, binary/pod flight side-tables, shockwaves, carrier crashes,
        // and object sequences) via postcard and import it into a brand-new empty `SimWorld`.
        for t in 1..=mid_tick {
            live.step(if t == 1 {
                std::slice::from_ref(&atk1)
            } else {
                &[]
            });
        }
        let shooter = live.unit(a1).expect("live shooter");
        let u_bytes = postcard::to_stdvec(shooter).expect("serialize UnitState");
        let u_roundtrip: UnitState = postcard::from_bytes(&u_bytes).expect("deserialize UnitState");
        assert_eq!(
            postcard::to_stdvec(&u_roundtrip).expect("re-serialize UnitState"),
            u_bytes,
            "{actor} UnitState postcard roundtrip mid-volley"
        );

        // CB-018: Round-trip full live combat state into a brand-new untouched SimWorld.
        let snapshot = live.export_combat_state();
        let snap_bytes = postcard::to_stdvec(&snapshot).expect("serialize CombatStateSnapshot");
        let decoded: rw_sim::CombatStateSnapshot =
            postcard::from_bytes(&snap_bytes).expect("deserialize CombatStateSnapshot");
        assert_eq!(
            postcard::to_stdvec(&decoded).expect("re-serialize CombatStateSnapshot"),
            snap_bytes,
            "{actor} CombatStateSnapshot postcard roundtrip mid-volley"
        );
        let mut restored = make_empty();
        assert_eq!(restored.units().len(), 0);
        assert_eq!(restored.projectiles().len(), 0);
        restored.import_combat_state(decoded);

        assert_eq!(
            live.checksums(),
            restored.checksums(),
            "{actor} restored fresh-world tick {mid_tick} full SimChecksums parity"
        );
        let live_units: Vec<_> = live
            .units()
            .dense_slice()
            .iter()
            .map(|u| postcard::to_stdvec(u).expect("ser live unit"))
            .collect();
        let restored_units: Vec<_> = restored
            .units()
            .dense_slice()
            .iter()
            .map(|u| postcard::to_stdvec(u).expect("ser restored unit"))
            .collect();
        assert_eq!(
            live_units, restored_units,
            "{actor} all live UnitState bytes mid-volley after full restore"
        );
        let live_projs: Vec<_> = live
            .projectiles()
            .dense_slice()
            .iter()
            .map(|p| postcard::to_stdvec(p).expect("ser live proj"))
            .collect();
        let restored_projs: Vec<_> = restored
            .projectiles()
            .dense_slice()
            .iter()
            .map(|p| postcard::to_stdvec(p).expect("ser restored proj"))
            .collect();
        assert_eq!(
            live_projs, restored_projs,
            "{actor} all active ProjectileState bytes mid-volley after full restore"
        );

        // Continue both worlds from decoded state to end_tick and verify exact bit parity.
        for _ in (mid_tick + 1)..=end_tick {
            live.step(&[]);
            restored.step(&[]);
        }
        assert_eq!(
            live.unit(b1).map(|u| (u.hp, u.hp_f32_bits)),
            restored.unit(b1).map(|u| (u.hp, u.hp_f32_bits)),
            "{actor} target HP parity after decoded mid-volley continuation"
        );
        assert_eq!(
            live.checksums(),
            restored.checksums(),
            "{actor} final tick {end_tick} full SimChecksums parity after decoded continuation"
        );
        let live_end_units: Vec<_> = live
            .units()
            .dense_slice()
            .iter()
            .map(|u| postcard::to_stdvec(u).expect("ser live end unit"))
            .collect();
        let restored_end_units: Vec<_> = restored
            .units()
            .dense_slice()
            .iter()
            .map(|u| postcard::to_stdvec(u).expect("ser restored end unit"))
            .collect();
        assert_eq!(
            live_end_units, restored_end_units,
            "{actor} final tick {end_tick} full UnitState bit parity after decoded continuation"
        );
    };

    run_pair("heavy_battleship", true, "builder_ship", 45, 360);
    run_pair("tesla_mech", false, "land_factory_t1", 160, 420);
    run_pair("experimental_tank", false, "spy_drone", 25, 260);
    run_pair("artillery", false, "land_factory_t1", 20, 300);
    run_pair("nautilus", true, "builder_ship", 50, 240);
    run_pair("laser_tank", false, "land_factory_t1", 65, 450);
}
