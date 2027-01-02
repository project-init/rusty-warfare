//! Automated Combat & Mechanics Specification Test Suite.
//!
//! Loads the REAL `mods/core` 121-unit `BakedRegistry` + Luau scripts (`core_abilities.luau` and
//! `game_modes.luau`) and executes:
//! - Counter hypotheses and simulation controls parsed live from `tests/parity/specs/combat_matchups.toml`
//! - Damage-type interaction matrix (lightning shield bypass + 0.5x vs buildings + ignores LD,
//!   beam 0.75x vs shields + ignores LD, instant laser & flame ignore LD)
//! - Economy, upgrade/revert, 1.75x incomplete building damage, nukes & anti-nukes,
//!   fog/stealth/submerged detection, transports, and live `SimWorld::step_with_hooks` Luau execution.

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools
)]

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_headless::LuauModSink;
use rw_modding::{LoadedModPack, LuauRuntime, LuauRuntimeConfig, ModLoader};
use rw_sim::{
    ExplosionTier, MapData, OrderRippleKind, SimCommand, SimWorld, UnitRole, VisualEffectKind,
    work_beam_kind,
};
use rw_types::{
    AbilityId, BakedRegistry, Fixed, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy,
    TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};
use serde::Deserialize;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load_core_pack() -> LoadedModPack {
    let root = repo_root();
    ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load cleanly")
}

fn core_unit_id(pack: &LoadedModPack, slug: &str) -> UnitTypeId {
    let key = format!("core:{slug}");
    *pack
        .unit_ids_by_name
        .get(&key)
        .unwrap_or_else(|| panic!("missing core unit '{key}'"))
}

fn make_arena_world(
    registry: Arc<BakedRegistry>,
    naval: bool,
    fog_with_sensors: bool,
    seed: u64,
) -> SimWorld {
    let map = arena_map(if naval {
        Arena::SubmergedAttacker
    } else {
        Arena::Land
    });
    let mut cfg = MatchConfig::default_skirmish(seed, "parity_arena");
    cfg.set_fog_mode(if fog_with_sensors {
        rw_types::FogMode::Los
    } else {
        rw_types::FogMode::None
    });
    cfg.elevation_tactics = fog_with_sensors;
    cfg.starting_credits = 50_000;
    SimWorld::with_world(map, registry, seed, 2, cfg)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "small arena coordinates fit cleanly in Q16.16 Fixed"
)]
fn fx(v: f32) -> Fixed {
    Fixed::from_raw((v * 65_536.0_f32).round() as i32)
}

fn vec2_fx(x: f32, y: f32) -> Vec2Fx {
    Vec2Fx::new(fx(x), fx(y))
}

fn arena_map(arena: Arena) -> MapData {
    let mut map = MapData::flat_industrial(64, 64).with_name("parity_arena");
    match arena {
        Arena::Land => {}
        Arena::Coast => {
            for y in 0..64 {
                for x in 32..64 {
                    let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
                }
            }
        }
        Arena::SubmergedAttacker | Arena::SubmergedDefender => {
            for y in 0..64 {
                for x in 0..64 {
                    let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
                }
            }
        }
    }
    let _ = map.set_tile(TilePos::new(10, 10), TerrainKind::ResourceNode);
    map
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CombatSpec {
    matchups: Vec<Matchup>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Matchup {
    id: String,
    provenance: Provenance,
    attacker: String,
    attacker_count: u16,
    defender: String,
    defender_count: u16,
    deployment: Deployment,
    orders: Orders,
    seed: u64,
    max_ticks: u64,
    objective: Objective,
    expected_winner: String,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Provenance {
    DesignRule,
    Wiki,
    SimulationControl,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Deployment {
    arena: Arena,
    attacker_x: f32,
    separation: f32,
    attacker_spacing: Option<f32>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Arena {
    Land,
    Coast,
    SubmergedAttacker,
    SubmergedDefender,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Orders {
    AttackMove,
    Hold,
    AttackTarget,
    RetreatReattack,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Objective {
    Elimination {
        shots_to_kill: Option<usize>,
    },
    LightningBuilding {
        first_hit: i32,
        damage_percent: u16,
    },
    Interception {
        minimum_intercepts: usize,
    },
    Overload {},
    DamageAdvantage {
        incoming_hit: i32,
        exceed_ratio: u16,
    },
}

fn combat_spec() -> CombatSpec {
    let raw = fs::read_to_string(repo_root().join("tests/parity/specs/combat_matchups.toml"))
        .expect("read combat_matchups.toml");
    toml::from_str(&raw).expect("parse typed combat matchups")
}

impl Matchup {
    fn validate(&self) -> Result<TeamId, String> {
        if self.attacker == self.defender {
            return Err("expected_winner would be ambiguous".into());
        }
        let expected = if self.expected_winner == self.attacker {
            TeamId(0)
        } else if self.expected_winner == self.defender {
            TeamId(1)
        } else {
            return Err(format!(
                "expected_winner '{}' is not a participant",
                self.expected_winner
            ));
        };
        if !(1..=36_000).contains(&self.max_ticks) {
            return Err("max_ticks outside arena limits".into());
        }
        let d = self.deployment;
        if !(d.attacker_x > 0.0 && d.separation > 0.0 && d.attacker_x + d.separation < 64.0) {
            return Err("invalid deployment coordinates".into());
        }
        if self.attacker_count == 1 && d.attacker_spacing.is_some() {
            return Err("unused attacker_spacing for a single unit".into());
        }
        let duel = self.attacker_count == 1 && self.defender_count == 1;
        if !duel
            && (!matches!(
                self.objective,
                Objective::Elimination {
                    shots_to_kill: None
                } | Objective::Overload {}
            ) || matches!(self.orders, Orders::AttackTarget | Orders::RetreatReattack))
        {
            return Err("objective or orders require attacker_count = defender_count = 1".into());
        }
        match self.objective {
            Objective::Elimination {
                shots_to_kill: Some(shots),
            } if shots == 0 || expected != TeamId(0) => {
                return Err("shots_to_kill requires an attacker victory and positive count".into());
            }
            Objective::LightningBuilding {
                first_hit,
                damage_percent,
            } if first_hit <= 0
                || damage_percent == 0
                || d.arena != Arena::Land
                || self.orders != Orders::Hold =>
            {
                return Err("invalid lightning building check".into());
            }
            Objective::DamageAdvantage {
                incoming_hit,
                exceed_ratio,
            } if incoming_hit <= 0
                || exceed_ratio == 0
                || d.arena != Arena::SubmergedAttacker
                || self.orders != Orders::Hold =>
            {
                return Err(
                    "damage advantage requires a submerged attacker holding position".into(),
                );
            }
            Objective::Overload {}
                if self.defender_count != 1 || self.orders != Orders::AttackMove =>
            {
                return Err("overload requires attack move against one defense".into());
            }
            Objective::Interception {
                minimum_intercepts: 0,
            } => return Err("minimum_intercepts must be positive".into()),
            _ => {}
        }
        if matches!(self.orders, Orders::AttackTarget | Orders::RetreatReattack)
            && !matches!(self.objective, Objective::Elimination { .. })
        {
            return Err("targeted sorties require elimination".into());
        }
        Ok(expected)
    }
}

fn deploy(
    world: &mut SimWorld,
    pack: &LoadedModPack,
    team: TeamId,
    slug: &str,
    count: u16,
    x: f32,
    spacing: f32,
) -> Result<Vec<UnitId>, String> {
    let ty = pack
        .unit_ids_by_name
        .get(&format!("core:{slug}"))
        .ok_or_else(|| format!("unknown participant '{slug}'"))?;
    let half = f32::from(count.saturating_sub(1)) * 0.5;
    if count == 0 || !(spacing > 0.0 && half * spacing < 32.0) {
        return Err(format!("invalid count or spacing for {count}x {slug}"));
    }
    (0..count)
        .map(|i| {
            let y = 32.0 + (f32::from(i) - half) * spacing;
            world
                .spawn_unit(team, *ty, vec2_fx(x, y))
                .ok_or_else(|| format!("cannot spawn {slug}"))
        })
        .collect()
}

fn attack_target(attacker: UnitId, defender: UnitId) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![attacker],
            target: defender,
            queued: false,
        },
    }
}

fn opening_orders(case: &Matchup, attackers: &[UnitId], defenders: &[UnitId]) -> Vec<SimCommand> {
    let mut commands = Vec::new();
    let d = case.deployment;
    if matches!(d.arena, Arena::SubmergedAttacker | Arena::SubmergedDefender) {
        let (team, units) = if d.arena == Arena::SubmergedAttacker {
            (TeamId(0), attackers)
        } else {
            (TeamId(1), defenders)
        };
        commands.push(SimCommand::SetSubmerged {
            team,
            units: units.to_vec(),
            submerged: true,
        });
    }
    match case.orders {
        Orders::Hold => {}
        Orders::AttackTarget | Orders::RetreatReattack => {
            commands.push(attack_target(attackers[0], defenders[0]));
        }
        Orders::AttackMove => {
            for (player, units, x) in [
                (0, attackers, d.attacker_x + d.separation),
                (1, defenders, d.attacker_x),
            ] {
                commands.push(SimCommand::Player {
                    player: PlayerId(player),
                    command: PlayerCommand::AttackMove {
                        order_id: OrderId(u64::from(player) + 1),
                        units: units.to_vec(),
                        destination: vec2_fx(x, 32.0),
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                });
            }
        }
    }
    commands
}

#[derive(Default)]
struct Sorties {
    retreating: bool,
    reattacks: usize,
}

impl Sorties {
    fn next(&mut self, world: &SimWorld, bomber: UnitId, target: UnitId) -> Option<SimCommand> {
        let b = world.unit(bomber)?;
        let t = world.unit(target)?;
        if !self.retreating
            && b.bomber_overflight_ticks == 0
            && (b.energy_recharging || b.energy < Fixed::ONE)
        {
            self.retreating = true;
            let safe_x = if b.pos.x >= t.pos.x { 58 } else { 6 };
            return Some(SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(world.tick().0 + 100),
                    units: vec![bomber],
                    destination: Vec2Fx::from_ints(safe_x, 32),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            });
        }
        if self.retreating && !b.energy_recharging && b.energy >= b.max_energy {
            self.retreating = false;
            self.reattacks += 1;
            return Some(attack_target(bomber, target));
        }
        None
    }
}

fn run_matchup(pack: &LoadedModPack, case: &Matchup) -> Result<u64, String> {
    let expected = case.validate()?;
    let d = case.deployment;
    let mut cfg = MatchConfig::default_skirmish(case.seed, "parity_arena");
    cfg.win_condition = rw_types::WinCondition::Annihilation;
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.elevation_tactics = false;
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(
        arena_map(d.arena),
        Arc::new(pack.registry.clone()),
        case.seed,
        2,
        cfg,
    );
    let attackers = deploy(
        &mut world,
        pack,
        TeamId(0),
        &case.attacker,
        case.attacker_count,
        d.attacker_x,
        d.attacker_spacing.unwrap_or(1.4),
    )?;
    let defenders = deploy(
        &mut world,
        pack,
        TeamId(1),
        &case.defender,
        case.defender_count,
        d.attacker_x + d.separation,
        1.4,
    )?;
    let (a, b) = (attackers[0], defenders[0]);
    let defender = world.unit(b).ok_or("missing defender")?;
    let initial_hp = defender.hp;
    if matches!(case.objective, Objective::LightningBuilding { .. }) && !defender.is_structure {
        return Err("lightning check requires a structure".into());
    }
    let mut commands = opening_orders(case, &attackers, &defenders);
    let mut sorties = Sorties::default();
    let (mut shots, mut intercepts) = (0, 0);
    let (mut outgoing, mut incoming) = (0_i64, 0_i64);
    let mut lightning_hit = false;
    let mut overloaded = false;
    let diving: &[UnitId] = match d.arena {
        Arena::Land | Arena::Coast => &[],
        Arena::SubmergedAttacker => &attackers,
        Arena::SubmergedDefender => &defenders,
    };
    let mut submerged = diving.is_empty();
    for tick in 1..=case.max_ticks {
        let ev = world.step(&commands);
        commands.clear();
        // A dive order can take multiple updates to reach operating depth.
        submerged |= diving
            .iter()
            .all(|&id| world.unit(id).is_some_and(|u| u.is_submerged));
        overloaded |= world.unit(b).is_some_and(|u| u.laser_recharging_to_full);
        shots += ev
            .shots
            .iter()
            .filter(|s| s.actor_team == TeamId(0))
            .count();
        intercepts += ev.intercepts.len();
        for hit in &ev.damages {
            match case.objective {
                Objective::LightningBuilding {
                    first_hit,
                    damage_percent,
                } if !lightning_hit && hit.target == b && hit.attacker == Some(a) => {
                    let weapon = hit
                        .weapon
                        .and_then(|id| pack.registry.weapon(id))
                        .ok_or("missing weapon")?;
                    if tick > 120
                        || weapon.traits.is_lightning != Some(true)
                        || hit.hull_damage != first_hit
                        || i64::from(first_hit) * 100
                            != i64::from(weapon.damage) * i64::from(damage_percent)
                    {
                        return Err(format!(
                            "wrong lightning damage {} at tick {tick}",
                            hit.hull_damage
                        ));
                    }
                    lightning_hit = true;
                }
                Objective::DamageAdvantage { incoming_hit, .. } => {
                    if hit.target == a && hit.attacker == Some(b) {
                        if hit.hull_damage != incoming_hit {
                            return Err(format!("unexpected anti-sub hit {}", hit.hull_damage));
                        }
                        incoming += i64::from(hit.hull_damage);
                    } else if hit.target == b && hit.attacker == Some(a) {
                        outgoing += i64::from(hit.hull_damage);
                    }
                }
                _ => {}
            }
        }
        if world.is_match_over() {
            break;
        }
        if case.orders == Orders::RetreatReattack {
            commands.extend(sorties.next(&world, a, b));
        }
    }
    if !submerged {
        return Err("submerged deployment failed".into());
    }
    if case.orders == Orders::RetreatReattack && sorties.reattacks == 0 {
        return Err("no retreat and reattack completed".into());
    }
    let winner = match case.objective {
        Objective::Elimination { shots_to_kill } => {
            if let Some(required) = shots_to_kill
                && shots != required
            {
                return Err(format!("expected {required} shots to kill, got {shots}"));
            }
            world.winner_team()
        }
        Objective::LightningBuilding { .. } => {
            if !lightning_hit {
                return Err("no lightning damage recorded".into());
            }
            world.winner_team()
        }
        Objective::Overload {} => {
            if !overloaded || intercepts == 0 {
                return Err("laser defense never intercepted and depleted".into());
            }
            world.winner_team()
        }
        Objective::Interception { minimum_intercepts } => {
            // A defensive win means holding at full HP for the entire barrage.
            if intercepts < minimum_intercepts
                || world.tick().0 != case.max_ticks
                || world.unit(b).is_none_or(|u| u.hp != initial_hp)
            {
                return Err(format!(
                    "defense failed after {intercepts} interceptions at {:?}",
                    world.tick()
                ));
            }
            Some(TeamId(1))
        }
        Objective::DamageAdvantage { exceed_ratio, .. } => {
            if incoming == 0
                || outgoing <= incoming * i64::from(exceed_ratio)
                || world.tick().0 != case.max_ticks
            {
                return Err(format!(
                    "expected damage advantage, outgoing={outgoing} incoming={incoming}"
                ));
            }
            Some(TeamId(0))
        }
    };
    if winner != Some(expected) {
        return Err(format!(
            "expected_winner '{}' ({expected:?}), got {winner:?} after {} ticks (shots={shots}, attacker_hp={:?}, defender_hp={:?})",
            case.expected_winner,
            world.tick().0,
            world.unit(a).map(|u| u.hp),
            world.unit(b).map(|u| u.hp),
        ));
    }
    Ok(world.tick().0)
}

#[test]
fn parity_all_21_combat_matchups_execute_live_on_mods_core() {
    let pack = load_core_pack();
    let spec = combat_spec();
    let mut ids = BTreeSet::new();
    for case in &spec.matchups {
        assert!(
            !case.id.trim().is_empty() && ids.insert(&case.id),
            "invalid or duplicate id: {}",
            case.id
        );
    }
    let hypotheses: Vec<_> = spec
        .matchups
        .iter()
        .filter(|case| case.provenance != Provenance::SimulationControl)
        .collect();
    assert_eq!(hypotheses.len(), 21);
    for case in hypotheses {
        run_matchup(&pack, case).unwrap_or_else(|err| panic!("{}: {err}", case.id));
    }
}

#[test]
fn combat_simulation_controls() {
    let pack = load_core_pack();
    let spec = combat_spec();
    let controls: Vec<_> = spec
        .matchups
        .iter()
        .filter(|case| case.provenance == Provenance::SimulationControl)
        .collect();
    assert_eq!(controls.len(), 3);
    for case in controls {
        let ticks = run_matchup(&pack, case).unwrap_or_else(|err| panic!("{}: {err}", case.id));
        if matches!(case.objective, Objective::Overload {}) {
            let swarm = spec.matchups.iter().find(|row| row.id == SWARM).unwrap();
            assert_eq!(case.attacker_count, 1);
            assert_eq!(swarm.attacker_count, 10);
            assert_eq!(
                (&case.attacker, &case.defender),
                (&swarm.attacker, &swarm.defender)
            );
            let swarm_ticks = run_matchup(&pack, swarm).unwrap();
            assert!(
                swarm_ticks < ticks,
                "swarm took {swarm_ticks} ticks versus {ticks} solo"
            );
        }
    }
}

const BOMBER: &str = "experimental_bomber_vs_unsupported_experimental_tank";
const SWARM: &str = "naval_swarm_light_gunship_drains_laser_defense";
const SALVOS: &str = "naval_laser_defense_counters_heavy_missile_ship";

fn expect_rejected(id: &str, change: impl FnOnce(&mut Matchup), reason: &str) {
    let pack = load_core_pack();
    let mut case = combat_spec()
        .matchups
        .into_iter()
        .find(|case| case.id == id)
        .unwrap();
    run_matchup(&pack, &case).expect("unmodified case must pass");
    change(&mut case);
    let error = run_matchup(&pack, &case).expect_err("mutation must be detected");
    assert!(
        error.contains(reason),
        "{id}: expected '{reason}', got '{error}'"
    );
}

#[test]
fn combat_rejects_reversed_bomber_victory() {
    expect_rejected(
        BOMBER,
        |case| case.expected_winner.clone_from(&case.defender),
        "expected_winner 'experimental_tank'",
    );
}

#[test]
fn combat_rejects_bomber_against_999_defenders() {
    expect_rejected(
        BOMBER,
        |case| case.defender_count = 999,
        "defender_count = 1",
    );
}

#[test]
fn combat_rejects_reversed_swarm_victory() {
    expect_rejected(
        SWARM,
        |case| case.expected_winner.clone_from(&case.defender),
        "expected_winner 'laser_defense_t1'",
    );
}

#[test]
fn combat_rejects_reversed_interception_victory() {
    expect_rejected(
        SALVOS,
        |case| case.expected_winner.clone_from(&case.attacker),
        "expected_winner 'heavy_missile_ship'",
    );
}

#[test]
fn combat_rejects_unknown_winner_even_when_defender_wins() {
    expect_rejected(
        "bomber_vs_aa_turret_t3",
        |case| case.expected_winner = "unrelated".into(),
        "not a participant",
    );
}

#[test]
fn combat_schema_rejects_unused_fields_missing_counts_and_incompatible_orders() {
    let raw =
        fs::read_to_string(repo_root().join("tests/parity/specs/combat_matchups.toml")).unwrap();
    let doc: toml::Value = toml::from_str(&raw).unwrap();
    let mut row = doc["matchups"][0].clone();
    row["objective"]
        .as_table_mut()
        .unwrap()
        .insert("minimum_intercepts".into(), 8.into());
    assert!(
        row.try_into::<Matchup>()
            .unwrap_err()
            .to_string()
            .contains("minimum_intercepts")
    );
    let mut row = doc["matchups"][0].clone();
    row.as_table_mut().unwrap().remove("attacker_count");
    assert!(
        row.try_into::<Matchup>()
            .unwrap_err()
            .to_string()
            .contains("attacker_count")
    );
    expect_rejected(
        SALVOS,
        |case| case.orders = Orders::RetreatReattack,
        "require elimination",
    );
}

#[test]
fn parity_damage_interaction_matrix_on_mods_core() {
    let pack = load_core_pack();
    let reg = Arc::new(pack.registry.clone());

    // 1. Beam vs shields 0.75x multiplier (aa_beam_gunship raw=22 -> 16 shield dmg per beam tick)
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 101);
        let beam = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "aa_beam_gunship"),
                Vec2Fx::from_ints(28, 32),
            )
            .expect("spawn aa_beam_gunship");
        let interceptor = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "heavy_interceptor"),
                Vec2Fx::from_ints(33, 32),
            )
            .expect("spawn heavy_interceptor");
        let mut first_shield_dmg = None;
        let mut shield_after_first = None;
        for _ in 0..60 {
            let ev = world.step(&[]);
            for d in &ev.damages {
                if d.target == interceptor && d.attacker == Some(beam) {
                    first_shield_dmg = Some((d.shield_damage, d.hull_damage));
                    shield_after_first = world.units().get(interceptor).map(|u| u.shield);
                    break;
                }
            }
            if first_shield_dmg.is_some() {
                break;
            }
        }
        assert_eq!(
            first_shield_dmg,
            Some((17, 0)),
            "AA Beam Gunship must deal exact 0.75x (22 * 0.75 = 16.5) binary32 shield damage (450.0 -> 433.5, integer delta 17)"
        );
        assert_eq!(
            shield_after_first,
            Some(433),
            "Heavy Interceptor shield must drop from 450.0 to 433.5 (truncated 433) after one 16.5-damage hit"
        );
    }

    // 2. Flame, Instant Laser, and Lightning ALL ignore Laser Defense (0 intercepts)
    for attacker_slug in ["flame_turret", "laser_tank", "mammoth_tank"] {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 102);
        let _atk = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, attacker_slug),
                Vec2Fx::from_ints(28, 32),
            )
            .expect("spawn attacker");
        let ld = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "laser_defense_t1"),
                Vec2Fx::from_ints(33, 32),
            )
            .expect("spawn laser_defense_t1");
        let init_hp = world.unit(ld).expect("ld").hp;
        let mut intercepts = 0_usize;
        for _ in 0..180 {
            let ev = world.step(&[]);
            intercepts += ev.intercepts.len();
        }
        assert_eq!(
            intercepts, 0,
            "{attacker_slug} must ignore Laser Defense (got {intercepts} intercepts)"
        );
        assert!(
            world.unit(ld).is_none_or(|u| u.hp < init_hp),
            "{attacker_slug} must damage laser_defense_t1 through its point defense"
        );
    }
}

#[test]
fn parity_economy_nuke_fog_transport_and_luau_hooks_on_mods_core() {
    let pack = load_core_pack();
    // ModLoader must load BOTH core_abilities.luau and game_modes.luau automatically!
    assert_eq!(
        pack.runtime_scripts.len(),
        2,
        "mods/core must load both core_abilities.luau and game_modes.luau"
    );

    // Build a test-scoped clone of `pack.registry` that adds ONE synthetic modded stealth recon
    // unit (`test:cloaked_recon`, `is_stealth = true`) and attaches `core:overcharge_shield` onto
    // `plasma_tank` so we can verify both modded stealth FOW detection and the preserved
    // `core_abilities.luau` hook end-to-end without altering core `mods/core` stats.
    let mut test_registry = pack.registry.clone();
    let spy_proto = test_registry
        .unit(core_unit_id(&pack, "spy_drone"))
        .expect("spy_drone proto")
        .clone();
    let cloaked_recon_id =
        UnitTypeId(u16::try_from(test_registry.units.len()).expect("unit count fits in u16"));
    let mut cloaked_proto = spy_proto;
    cloaked_proto.id = cloaked_recon_id;
    cloaked_proto.code_name = String::from("test:cloaked_recon");
    cloaked_proto.traits.is_stealth = Some(true);
    test_registry.units.push(cloaked_proto);
    let overcharge_id: AbilityId = *pack
        .ability_ids_by_name
        .get("core:overcharge_shield")
        .expect("overcharge_shield ability");
    let plasma_type_id = core_unit_id(&pack, "plasma_tank");
    if let Some(p) = test_registry.units.get_mut(usize::from(plasma_type_id.0))
        && !p.abilities.contains(&overcharge_id)
    {
        p.abilities.push(overcharge_id);
    }

    let reg = Arc::new(test_registry);
    let mut world = make_arena_world(Arc::clone(&reg), false, true, 202);

    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 202,
        ..LuauRuntimeConfig::default()
    })
    .expect("init LuauRuntime");
    rt.load_mod_pack(&pack).expect("load mods/core Luau pack");
    let mut sink = LuauModSink::new(rt, pack.unit_ids_by_name.clone());

    // 1. Economy income (40-tick RW cycle = 1.5x per 60-tick second) & T3 extractor branch revert (50% refund)
    let _cc = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "command_center"),
            Vec2Fx::from_ints(12, 12),
        )
        .expect("spawn cc");
    let ext = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "extractor_t1"),
            Vec2Fx::from_ints(10, 10),
        )
        .expect("spawn extractor_t1");
    let _ce = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "combat_engineer"),
            Vec2Fx::from_ints(14, 12),
        )
        .expect("spawn combat_engineer");
    let _carrier = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "carrier"),
            Vec2Fx::from_ints(16, 12),
        )
        .expect("spawn carrier");
    let _spider = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "modular_spider"),
            Vec2Fx::from_ints(18, 12),
        )
        .expect("spawn modular_spider");

    // 18 (CC) + 8 (Ext T1) + 1 (Combat Engineer) + 8 (Carrier) + 30 (Modular Spider) = $65/cycle -> $97/s!
    assert_eq!(world.team_income_per_cycle(TeamId(0)), 65);
    assert_eq!(world.team_income_per_sec(TeamId(0)), 97);

    // Upgrade T1 -> T2 -> T3 -> Overclocked -> Revert to T3 (50% of $8,000 = $4,000 refund)
    for target_slug in ["extractor_t2", "extractor_t3", "extractor_overclocked"] {
        let _ = world.step_with_hooks(
            &[SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: ext,
                target_type: core_unit_id(&pack, target_slug),
            }],
            Some(&mut sink),
        );
        let _ = world.step_with_hooks(
            &[SimCommand::SandboxCompleteConstruction { unit: ext }],
            Some(&mut sink),
        );
    }
    // Overclocked adds +22 over T1 -> 65 + 22 = $87/cycle -> $130/s!
    assert_eq!(world.team_income_per_cycle(TeamId(0)), 87);
    assert_eq!(world.team_income_per_sec(TeamId(0)), 130);
    let pre_revert = world.team_credits(TeamId(0));
    let _ = world.step_with_hooks(
        &[SimCommand::RevertStructure {
            team: TeamId(0),
            structure: ext,
        }],
        Some(&mut sink),
    );
    assert!(
        world.unit(ext).expect("ext").upgrade.is_some(),
        "timed revert_structure (3_000 ticks for Overclocked) must start an active revert conversion"
    );
    assert_eq!(world.team_credits(TeamId(0)), pre_revert);
    let _ = world.step_with_hooks(
        &[SimCommand::SandboxCompleteConstruction { unit: ext }],
        Some(&mut sink),
    );
    assert_eq!(world.team_credits(TeamId(0)), pre_revert + 4_000);
    assert_eq!(world.team_income_per_cycle(TeamId(0)), 77);
    assert_eq!(world.team_income_per_sec(TeamId(0)), 115);

    // 2. Strategic Nuke intercepted by Anti-Nuke Defense
    let silo = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "nuke_launcher"),
            Vec2Fx::from_ints(12, 20),
        )
        .expect("spawn nuke_launcher");
    let anti = world
        .spawn_unit(
            TeamId(1),
            core_unit_id(&pack, "anti_nuke_defense"),
            Vec2Fx::from_ints(50, 20),
        )
        .expect("spawn anti_nuke_defense");
    let _ = world.step_with_hooks(
        &[
            SimCommand::QueueNukeMissile {
                team: TeamId(0),
                silo,
                count: 1,
            },
            SimCommand::QueueAntiNuke {
                team: TeamId(1),
                launcher: anti,
                count: 1,
            },
        ],
        Some(&mut sink),
    );
    for _ in 0..3_350 {
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert_eq!(world.unit(silo).expect("silo").stored_nukes, 1);
    assert_eq!(world.unit(anti).expect("anti").stored_anti_nukes, 1);

    let _ = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::from_ints(50, 20),
            },
        }],
        Some(&mut sink),
    );
    let mut nuke_intercepted = false;
    let mut nuke_detonated = false;
    for _ in 0..700 {
        let ev = world.step_with_hooks(&[], Some(&mut sink));
        if !ev.intercepts.is_empty() {
            nuke_intercepted = true;
        }
        if !ev.nuke_detonations.is_empty() {
            nuke_detonated = true;
        }
    }
    assert!(
        nuke_intercepted,
        "anti_nuke_defense must intercept incoming nuke"
    );
    assert!(!nuke_detonated, "intercepted nuke must NOT detonate");

    // 3. Transport capacity & passenger death rule (`flying_fortress` cap=12, `experimental_spider` slot=8)
    let ff_profile = world.unit_profile(core_unit_id(&pack, "flying_fortress"));
    assert_eq!(ff_profile.transport_capacity, 12);
    let lc_profile = world.unit_profile(core_unit_id(&pack, "landing_craft"));
    assert_eq!(lc_profile.transport_capacity, 4);
    let naut_profile = world.unit_profile(core_unit_id(&pack, "nautilus"));
    assert_eq!(naut_profile.transport_capacity, 3);
    let spider_profile = world.unit_profile(core_unit_id(&pack, "experimental_spider"));
    assert_eq!(spider_profile.transport_slot_cost, 8);

    let dropship = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "dropship"),
            Vec2Fx::from_ints(24, 24),
        )
        .expect("spawn dropship");
    let tank = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "tank"),
            Vec2Fx::from_ints(24, 24),
        )
        .expect("spawn tank");
    let _ = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: dropship,
                passengers: vec![tank],
            },
        }],
        Some(&mut sink),
    );
    for _ in 0..120 {
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert!(
        world.unit(tank).expect("tank").is_embarked(),
        "dropship must descend to land and embark tank within ~110 ticks"
    );
    let _ = world.step_with_hooks(
        &[SimCommand::SandboxDestroyUnit { unit: dropship }],
        Some(&mut sink),
    );
    assert!(
        world.unit(tank).is_none(),
        "passenger must die when transport is destroyed"
    );

    // 4. Fog & Stealth detection (modded `is_stealth = true` hidden without detector, revealed by `watch_tower_t1`)
    let spy = world
        .spawn_unit(TeamId(1), cloaked_recon_id, Vec2Fx::from_ints(42, 42))
        .expect("spawn cloaked_recon");
    let _spotter = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "tank"),
            Vec2Fx::from_ints(40, 42),
        )
        .expect("spawn tank");
    for _ in 0..12 {
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert_ne!(
        world.unit_visibility(TeamId(0), spy),
        rw_sim::UnitVisibility::Visible,
        "cloaked stealth unit must be hidden from ordinary units"
    );
    let _tower = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "watch_tower_t1"),
            Vec2Fx::from_ints(40, 40),
        )
        .expect("spawn watch_tower_t1");
    for _ in 0..12 {
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert_eq!(
        world.unit_visibility(TeamId(0), spy),
        rw_sim::UnitVisibility::Visible,
        "watch_tower_t1 must reveal cloaked stealth unit"
    );

    // 5. Live Luau ability hook execution via `SimWorld::step_with_hooks`
    let plasma = world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "plasma_tank"),
            Vec2Fx::from_ints(20, 20),
        )
        .expect("spawn plasma_tank");
    let _ = world.step_with_hooks(
        &[SimCommand::SandboxSetHealth {
            unit: plasma,
            hp: 200,
            shield: Some(0),
        }],
        Some(&mut sink),
    );
    let overcharge_id: AbilityId = *pack
        .ability_ids_by_name
        .get("core:overcharge_shield")
        .expect("overcharge_shield ability");
    let _ = world.step_with_hooks(
        &[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![plasma],
                ability: overcharge_id,
                target_point: None,
                target_unit: None,
            },
        }],
        Some(&mut sink),
    );
    let post_shield = world.unit(plasma).expect("plasma").shield;
    assert!(
        post_shield > 0,
        "core_abilities.luau overcharge_shield must boost plasma_tank shield via step_with_hooks (got {post_shield})"
    );
    let total_hooks: u64 = sink.profiler_stats().values().map(|s| s.hook_calls).sum();
    assert!(
        total_hooks > 0,
        "LuauModSink profiler must record live hook_calls during SimWorld::step_with_hooks"
    );

    // Silence unused import check if UnitId isn't directly typed
    let _: UnitId = plasma;
}

#[test]
fn parity_signature_core_unit_mechanics_on_mods_core() {
    let pack = load_core_pack();
    let reg = Arc::new(pack.registry.clone());

    let ability_id = |slug: &str| -> AbilityId {
        let key = format!("core:{slug}");
        *pack
            .ability_ids_by_name
            .get(&key)
            .unwrap_or_else(|| panic!("missing core ability '{key}'"))
    };

    // 1. Mobile Turret deploy/undeploy mode (0 -> 500 shield, 0.40 -> 0 speed, 200px -> 240px range)
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 301);
        let mt = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "mobile_turret"),
                Vec2Fx::from_ints(20, 32),
            )
            .expect("spawn mobile_turret");
        // Place enemy at 11.5 tiles (beyond undeployed 10.0-tile range, within deployed 12.0-tile range).
        let target = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "extractor_t1"),
                vec2_fx(31.5, 32.0),
            )
            .expect("spawn target");
        assert_eq!(world.unit(mt).expect("mt").max_shield, 0);
        assert!(!world.unit(mt).expect("mt").is_deployed);
        for _ in 0..40 {
            let _ = world.step(&[]);
        }
        assert_eq!(
            world.unit(target).expect("target").hp,
            800,
            "undeployed Mobile Turret (range 10.0) must not reach target at 11.5 tiles"
        );

        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: ability_id("deploy_fortify"),
                target_point: None,
                target_unit: None,
            },
        }]);
        // Authentic 2.8s (168t) deploy transition before locking down and ramping shield from 0.
        assert!(!world.unit(mt).expect("mt transitioning").is_deployed);
        for _ in 0..170 {
            let _ = world.step(&[]);
        }
        let deployed = world.unit(mt).expect("mt deployed");
        assert!(deployed.is_deployed);
        assert_eq!(deployed.move_speed, Fixed::ZERO);
        assert_eq!(deployed.max_shield, 500);
        assert!(
            deployed.shield < 500,
            "shield must ramp up from 0 rather than instant-pop"
        );

        for _ in 0..90 {
            let _ = world.step(&[]);
        }
        assert!(
            world.unit(target).is_none_or(|u| u.hp < 800),
            "deployed Mobile Turret (range 12.0) must engage target at 11.5 tiles"
        );

        // Wait for deploy cooldown then undeploy cleanly (1.7s = 102t undeploy transition)
        for _ in 0..300 {
            let _ = world.step(&[]);
        }
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: ability_id("deploy_fortify"),
                target_point: None,
                target_unit: None,
            },
        }]);
        for _ in 0..105 {
            let _ = world.step(&[]);
        }
        let undeployed = world.unit(mt).expect("mt undeployed");
        assert!(!undeployed.is_deployed);
        assert!(undeployed.move_speed > Fixed::ZERO);
        assert_eq!(undeployed.max_shield, 0);
    }

    // 2. Support Hovertank deploy mode (0 shield while mobile -> 5000 shield deployed,
    //    60/s deployed regen, 3.0s = 180t deploy, no Laser Defense, Anti-Nuke)
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 302);
        let sh = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "support_hovertank"),
                Vec2Fx::from_ints(30, 30),
            )
            .expect("spawn support_hovertank");
        let sh_profile = world.unit_profile(core_unit_id(&pack, "support_hovertank"));
        assert_eq!(world.unit(sh).expect("sh").max_shield, 0);
        assert!(sh_profile.anti_nuke_spec.is_some());
        assert!(sh_profile.laser_defense.is_none());
        assert!(!sh_profile.laser_defense_only_when_deployed);
        assert!(
            !sh_profile.can_reclaim,
            "support_hovertank must NOT have can_reclaim = true"
        );
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh],
                ability: ability_id("deploy_fortify"),
                target_point: None,
                target_unit: None,
            },
        }]);
        for _ in 0..185 {
            let _ = world.step(&[]);
        }
        let sh_dep = world.unit(sh).expect("sh deployed");
        assert!(sh_dep.is_deployed);
        assert_eq!(sh_dep.move_speed, Fixed::ZERO);
        assert_eq!(sh_dep.max_shield, 5_000);
        // Verify deployed shield regeneration accelerates to 60/s (vs 15/s mobile).
        let _ = world.step(&[SimCommand::SandboxSetHealth {
            unit: sh,
            hp: 8_000,
            shield: Some(1_000),
        }]);
        for _ in 0..60 {
            let _ = world.step(&[]);
        }
        assert!(
            world.unit(sh).expect("sh regen").shield >= 1_055,
            "deployed Support Hovertank must regenerate shield at 60/s"
        );
    }

    // 3. Nautilus submerge/surface weapon swap + Launch Scout Bot (2x robot_crab pods) + Transport(3) + RW Anti-Nuke ($6,000, max 4, 55t/25t)
    {
        let mut world = make_arena_world(Arc::clone(&reg), true, false, 303);
        let naut = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "nautilus"),
                Vec2Fx::from_ints(28, 32),
            )
            .expect("spawn nautilus");
        let naut_profile = world.unit_profile(core_unit_id(&pack, "nautilus"));
        let naut_anti = naut_profile
            .anti_nuke_spec
            .expect("Nautilus carries Anti-Nuke launcher");
        assert_eq!(naut_anti.interceptor_cost, 6_000);
        assert_eq!(naut_anti.max_stored, 4);
        assert_eq!(naut_anti.intercept_radius, Fixed::from_int(55));
        assert_eq!(naut_anti.target_intercept_radius, Fixed::from_int(25));
        assert_eq!(naut_profile.transport_capacity, 3);

        // Launch scout pods while surfaced (105t immobile cast; launching is forbidden while
        // submerged), then submerge (135t immobile dive) before engaging with 50-dmg torpedoes!
        let crab_type = core_unit_id(&pack, "robot_crab");
        let mut spawned_crabs = 0_usize;
        let ev0 = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: ability_id("launch_scout_bot"),
                target_point: Some(Vec2Fx::from_ints(26, 24)),
                target_unit: None,
            },
        }]);
        spawned_crabs += ev0
            .spawned
            .iter()
            .filter(|s| s.unit_type == crab_type && s.team == TeamId(0))
            .count();
        for _ in 0..110 {
            let ev = world.step(&[]);
            spawned_crabs += ev
                .spawned
                .iter()
                .filter(|s| s.unit_type == crab_type && s.team == TeamId(0))
                .count();
        }
        let ev_sub = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: ability_id("submerge_toggle"),
                target_point: None,
                target_unit: None,
            },
        }]);
        spawned_crabs += ev_sub
            .spawned
            .iter()
            .filter(|s| s.unit_type == crab_type && s.team == TeamId(0))
            .count();
        for _ in 0..142 {
            let ev = world.step(&[]);
            spawned_crabs += ev
                .spawned
                .iter()
                .filter(|s| s.unit_type == crab_type && s.team == TeamId(0))
                .count();
        }
        assert!(
            world.unit(naut).expect("naut").is_submerged,
            "Nautilus must complete gradual RW submerge dive within 142 ticks"
        );
        let enemy_ship = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "heavy_battleship"),
                Vec2Fx::from_ints(34, 32),
            )
            .expect("spawn enemy heavy_battleship");
        // Submerged Nautilus must fire ONLY 50-dmg torpedoes (never 215-dmg surfaced salvos)
        // and its launch_scout_bot pods must spawn 3 playable `robot_crab` units on impact!
        let mut saw_torpedo = false;
        for _ in 0..120 {
            let ev = world.step(&[]);
            spawned_crabs += ev
                .spawned
                .iter()
                .filter(|s| s.unit_type == crab_type && s.team == TeamId(0))
                .count();
            for d in &ev.damages {
                if d.target == enemy_ship && d.attacker == Some(naut) {
                    assert_eq!(
                        d.hull_damage, 50,
                        "submerged Nautilus must only fire 50-dmg torpedoes"
                    );
                    saw_torpedo = true;
                }
            }
        }
        assert!(saw_torpedo, "submerged Nautilus must fire torpedo salvo");
        assert_eq!(
            spawned_crabs, 3,
            "Nautilus launch_scout_bot must deploy 3 playable robot_crab units"
        );
    }

    // 4. Modular Spider 6-slot modules (Fabricator +$5/cycle, Gun Turret mounts weapon & slows speed,
    //    3.5s/210t Blink) + Death Nuke (4400 dmg)
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 304);
        let spider = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "modular_spider"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn modular_spider");
        // Base 30/cycle -> 45/s (40-tick RW cycle = 1.5x/s).
        assert_eq!(world.team_income_per_cycle(TeamId(0)), 30);
        assert_eq!(world.total_team_income_per_sec(TeamId(0)), 45);
        let _ = world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![spider],
                    ability: ability_id("modular_install_fabricator"),
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![spider],
                    ability: ability_id("modular_install_turret"),
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![spider],
                    ability: ability_id("modular_install_blink"),
                    target_point: None,
                    target_unit: None,
                },
            },
        ]);
        // Wait for all 3 queued 1,000-tick modular installs to complete before casting Blink.
        world.step_ticks(3_005);
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: ability_id("modular_blink"),
                target_point: Some(Vec2Fx::from_ints(32, 20)),
                target_unit: None,
            },
        }]);
        let s = world.unit(spider).expect("spider");
        assert_eq!(s.modular_slots_used, 3);
        assert_eq!(s.modular_turret_count, 1);
        assert_eq!(world.team_income_per_cycle(TeamId(0)), 35);
        assert_eq!(world.total_team_income_per_sec(TeamId(0)), 52);
        assert!(
            (s.move_speed.to_f64() - 1.20).abs() < 0.01,
            "armed Modular Spider speed must drop from 1.80 to 1.20 (0.40 * 3.0 RW scale), got {}",
            s.move_speed.to_f64()
        );
        assert!(
            s.blink_cast_ticks > 0,
            "Blink must channel for 3.5s (210 ticks) before teleporting"
        );
        for _ in 0..215 {
            let _ = world.step(&[]);
        }
        let s_blinked = world.unit(spider).expect("spider after blink");
        assert!(
            (s_blinked.pos.x.to_f64() - 32.0).abs() < 0.1,
            "Modular Spider Blink Core must teleport to target_point after 3.5s channel, got x={}",
            s_blinked.pos.x.to_f64()
        );

        // Death nuke damages nearby surface enemy when Modular Spider is destroyed (4400 dmg)
        let victim = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "heavy_tank"),
                Vec2Fx::from_ints(34, 20),
            )
            .expect("spawn victim");
        let tough_victim = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "experimental_tank"),
                Vec2Fx::from_ints(33, 20),
            )
            .expect("spawn experimental_tank");
        let tough_start_hp = world.unit(tough_victim).expect("tough").hp;
        let _ = world.step(&[]); // refresh spatial grid
        let ev = world.step(&[SimCommand::SandboxDestroyUnit { unit: spider }]);
        assert!(
            !ev.nuke_detonations.is_empty(),
            "Modular Spider destruction must trigger death nuke"
        );
        // Nuclear shockwave expands over 75 ticks (1.25 s).
        for _ in 0..80 {
            let _ = world.step(&[]);
        }
        assert!(
            world.unit(victim).is_none(),
            "Modular Spider death nuke must destroy adjacent 600-HP Heavy Tank"
        );
        let tough_after = world
            .unit(tough_victim)
            .expect("6000-HP Experimental Tank survives 4400-dmg death nuke");
        let dmg_taken = tough_start_hp - tough_after.hp;
        assert!(
            (4_000..=4_400).contains(&dmg_taken),
            "Modular Spider death nuke must deal ~4400 damage (not 5400), got dmg={dmg_taken} (start={tough_start_hp}, after={})",
            tough_after.hp
        );
    }

    // 5. Carrier auto-repair aura + Anti-Nuke + Laser Defense + Flying Fortress transport & self-repair
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 305);
        let _carrier = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "carrier"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn carrier");
        let wounded = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "heavy_tank"),
                Vec2Fx::from_ints(23, 20),
            )
            .expect("spawn wounded ally");
        let ff = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "flying_fortress"),
                Vec2Fx::from_ints(40, 40),
            )
            .expect("spawn flying_fortress");
        let passenger = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "tank"),
                Vec2Fx::from_ints(40, 40),
            )
            .expect("spawn passenger tank");
        let _ = world.step(&[
            SimCommand::SandboxSetHealth {
                unit: wounded,
                hp: 200,
                shield: None,
            },
            SimCommand::SandboxSetHealth {
                unit: ff,
                hp: 2_000,
                shield: None,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LoadTransport {
                    transport: ff,
                    passengers: vec![passenger],
                },
            },
        ]);
        for _ in 0..150 {
            let _ = world.step(&[]);
        }
        assert!(
            world.unit(wounded).expect("wounded").hp > 200,
            "Carrier built-in Repair Bay aura must passively heal nearby wounded allies"
        );
        assert!(
            world.unit(passenger).expect("passenger").is_embarked(),
            "Flying Fortress must embark ground passengers cleanly"
        );
        assert!(
            world.unit(ff).expect("ff").hp > 2_000,
            "Flying Fortress must passively self-repair its own hull"
        );
    }

    // 6. Shielded Hovertank continuous beam (0.75x vs shields, ignores Laser Defense) + AA Beam Gunship Afterburner
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 306);
        let sh = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "shielded_hovertank"),
                Vec2Fx::from_ints(28, 32),
            )
            .expect("spawn shielded_hovertank");
        let ld = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "laser_defense_t1"),
                Vec2Fx::from_ints(33, 32),
            )
            .expect("spawn laser_defense_t1");
        let mut intercepts = 0_usize;
        let mut hit_ld = false;
        for _ in 0..60 {
            let ev = world.step(&[]);
            intercepts += ev.intercepts.len();
            if ev
                .damages
                .iter()
                .any(|d| d.target == ld && d.attacker == Some(sh))
            {
                hit_ld = true;
            }
        }
        assert_eq!(
            intercepts, 0,
            "Shielded Hovertank beam must ignore Laser Defense"
        );
        assert!(hit_ld, "Shielded Hovertank continuous beam must hit target");

        // AA Beam Gunship Afterburner: speed 1.00 -> 2.30 & disables weapons for 6s
        let beam = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "aa_beam_gunship"),
                Vec2Fx::from_ints(10, 10),
            )
            .expect("spawn aa_beam_gunship");
        let _enemy_air = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "spy_drone"),
                Vec2Fx::from_ints(14, 10),
            )
            .expect("spawn enemy spy_drone");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![beam],
                ability: ability_id("afterburner_boost"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert!((world.unit(beam).expect("beam").move_speed.to_f64() - 6.90).abs() < 0.02);
        let mut shots_during_boost = 0_usize;
        for _ in 0..30 {
            let ev = world.step(&[]);
            shots_during_boost += ev.shots.iter().filter(|s| s.shooter == beam).count();
        }
        assert_eq!(
            shots_during_boost, 0,
            "AA Beam Gunship weapons must be disabled while Afterburner is active"
        );
    }

    // 7. Complete Turret & AA Turret Upgrade Trees + Lightning Turret 0.5x vs Buildings
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 307);
        let t1_prof = world.unit_profile(core_unit_id(&pack, "turret_t1"));
        assert_eq!(
            t1_prof.upgrade_to.len(),
            4,
            "turret_t1 must branch to turret_t2, flame_turret, artillery_turret_t1, lightning_turret_t1"
        );
        let aa1_prof = world.unit_profile(core_unit_id(&pack, "aa_turret_t1"));
        assert_eq!(
            aa1_prof.upgrade_to.len(),
            2,
            "aa_turret_t1 must branch to aa_turret_t2 and flak_turret"
        );
        let aa2_prof = world.unit_profile(core_unit_id(&pack, "aa_turret_t2"));
        assert_eq!(
            aa2_prof.upgrade_to.len(),
            1,
            "aa_turret_t2 must upgrade to aa_turret_t3"
        );

        let lt = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "lightning_turret_t1"),
                Vec2Fx::from_ints(28, 32),
            )
            .expect("spawn lightning_turret_t1");
        let enemy_bldg = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "turret_t2"),
                Vec2Fx::from_ints(33, 32),
            )
            .expect("spawn enemy turret_t2");
        let mut lt_dmg = None;
        for _ in 0..120 {
            let ev = world.step(&[]);
            if let Some(d) = ev
                .damages
                .iter()
                .find(|d| d.target == enemy_bldg && d.attacker == Some(lt))
            {
                lt_dmg = Some(d.hull_damage);
                break;
            }
        }
        // Lightning Turret T1 raw=150 -> 0.5x vs grounded building = 75 damage!
        assert_eq!(
            lt_dmg,
            Some(75),
            "Lightning Turret must deal 0.5x damage against grounded structures"
        );
    }

    // 8. Repair Bay passive AoE repair aura
    {
        let mut world = make_arena_world(Arc::clone(&reg), false, false, 308);
        let _bay = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "repair_bay"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn repair_bay");
        let turret = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "turret_t1"),
                Vec2Fx::from_ints(24, 20),
            )
            .expect("spawn turret_t1");
        let _ = world.step(&[SimCommand::SandboxSetHealth {
            unit: turret,
            hp: 300,
            shield: None,
        }]);
        // Wait past Repair Bay's >40t idle scan timer so autonomous repair activates.
        for _ in 0..60 {
            let _ = world.step(&[]);
        }
        assert!(
            world.unit(turret).expect("turret").hp > 300,
            "Repair Bay must passively repair nearby damaged structures"
        );
    }
}

#[test]
fn all_core_units_buildable_or_accounted_for() {
    let pack = load_core_pack();
    assert_eq!(pack.registry.units.len(), 121);

    let reg = Arc::new(pack.registry.clone());
    let world = make_arena_world(Arc::clone(&reg), false, false, 0x9191_0001);

    // BFS starting strictly from `command_center` across `can_build`, `can_produce`, and `upgrade_to`.
    let cc_id = core_unit_id(&pack, "command_center");
    let mut visited: BTreeSet<UnitTypeId> = BTreeSet::new();
    let mut queue: VecDeque<UnitTypeId> = VecDeque::new();
    visited.insert(cc_id);
    queue.push_back(cc_id);

    while let Some(uid) = queue.pop_front() {
        let profile = world.unit_profile(uid);
        for &next in profile
            .can_build
            .iter()
            .chain(profile.can_produce.iter())
            .chain(profile.upgrade_to.iter())
        {
            if visited.insert(next) {
                queue.push_back(next);
            }
        }
    }

    // The editor also has a separate bug production tree and two deposits.
    let editor_extras: BTreeSet<_> = [
        "bug_spore",
        "bug_melee_small",
        "bug_melee",
        "ladybug",
        "bug_fly",
        "bug_pickup",
        "bug_ranged",
        "bug_bee",
        "bug_wasp",
        "bug_melee_large",
        "bug_generator_n",
        "bug_ranged_t2",
        "bug_generator_n_t2",
        "bug_melee_t31",
        "bug_nest",
        "bug_turret",
        "bug_extractor",
        "bug_extractor_t2",
        "bug_generator",
        "bug_generator_t2",
        "credits_crates",
        "crystal_mid",
    ]
    .into_iter()
    .map(|slug| core_unit_id(&pack, slug))
    .collect();
    assert_eq!(editor_extras.len(), 22);
    assert!(visited.is_disjoint(&editor_extras));

    // The standard roster remains split into three groups.
    //   - 91 units reachable via `command_center` build/produce/upgrade tree
    //   - 1 ability-spawned unit (`core:robot_crab` via Nautilus `launch_scout_bot`)
    //   - 7 `sandbox_only` editor/sandbox units (`flying_mech`, `laboratory`, `mega_tank`,
    //     `tank_destroyer`, `supply_depot`, `supply_depot_t2`, `wall_v`)
    let mut sandbox_only_count = 0_usize;
    let mut spawned_count = 0_usize;
    let mut unexpected_missing: Vec<String> = Vec::new();
    for proto in &pack.registry.units {
        if visited.contains(&proto.id) || editor_extras.contains(&proto.id) {
            continue;
        }
        let profile = world.unit_profile(proto.id);
        if profile.sandbox_only {
            sandbox_only_count += 1;
        } else if proto.code_name == "core:robot_crab" {
            spawned_count += 1;
        } else {
            unexpected_missing.push(proto.code_name.clone());
        }
    }
    assert!(
        unexpected_missing.is_empty(),
        "found {} unexpected orphan/unbuildable units: {unexpected_missing:?}",
        unexpected_missing.len()
    );
    assert_eq!(
        visited.len(),
        91,
        "all 91 standard tech-tree units must be reachable"
    );
    assert_eq!(
        spawned_count, 1,
        "expected 1 ability-spawned unit (core:robot_crab)"
    );
    assert_eq!(sandbox_only_count, 7, "expected 7 sandbox_only units");

    // Verify every single UnitSimProfile resolves cleanly with complete turrets, weapons, and roles.
    for proto in &pack.registry.units {
        let profile = world.unit_profile(proto.id);
        assert!(
            profile.turrets.len() >= proto.weapons.len(),
            "{}: turret count ({}) must be >= weapon count ({})",
            proto.code_name,
            profile.turrets.len(),
            proto.weapons.len()
        );
        for turret in &profile.turrets {
            assert!(
                proto.weapons.contains(&turret.weapon_id),
                "{}: turret weapon {:?} not in proto.weapons",
                proto.code_name,
                turret.weapon_id
            );
            assert!(
                turret.turn_rate_per_tick > 0 || turret.slave || turret.firing_arc_half >= 32_768,
                "{}: non-slave turret must have positive turn rate or omnidirectional fixed launch arc",
                proto.code_name
            );
            assert!(turret.recoil_distance >= Fixed::ZERO);
            assert!(turret.recoil_recovery_per_tick > Fixed::ZERO);
            let w_proto = pack
                .registry
                .weapon(turret.weapon_id)
                .expect("valid weapon in BakedRegistry");
            assert!(w_proto.damage > 0);
            assert!(w_proto.range > Fixed::ZERO);
        }
        for &wid in &proto.weapons {
            assert!(
                profile
                    .turrets
                    .iter()
                    .any(|t| t.weapon_id == wid || t.submerged_weapon_id == Some(wid)),
                "{}: proto weapon {:?} has no mounted turret",
                proto.code_name,
                wid
            );
        }
        if profile.role == UnitRole::Factory {
            assert!(
                !profile.can_produce.is_empty(),
                "factory {} must declare explicit producible units",
                proto.code_name
            );
        }
        if profile.role == UnitRole::Builder {
            assert!(
                !profile.can_build.is_empty(),
                "builder {} must declare explicit constructible structures",
                proto.code_name
            );
        }
    }

    // Smoke-verify live match build + upgrade + production execution from command_center!
    let mut cfg = MatchConfig::default_skirmish(0x9191_0002, "parity_arena");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 500_000;
    cfg.game_mode = String::from("sandbox");
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..Default::default()
    });
    let mut live = SimWorld::with_world(
        MapData::flat_industrial(64, 64).with_name("parity_arena"),
        Arc::clone(&reg),
        0x9191_0002,
        2,
        cfg,
    );
    let cc = live
        .spawn_unit(TeamId(0), cc_id, Vec2Fx::from_ints(12, 12))
        .expect("spawn command_center");
    let builder_type = core_unit_id(&pack, "builder");
    let _ = live.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: cc,
            unit_type: builder_type,
            count: 1,
        },
    }]);
    let mut produced_builder = None;
    for _ in 0..600 {
        let ev = live.step(&[]);
        if let Some(prod) = ev
            .production_completed
            .iter()
            .find(|p| p.unit_type == builder_type)
        {
            produced_builder = Some(prod.unit);
            break;
        }
    }
    let builder = produced_builder.expect("command_center must produce builder");

    // Builder constructs Land Factory T1 -> upgrades to T2 -> produces Combat Engineer -> builds Experimental Factory -> produces Modular Spider!
    let lf1_type = core_unit_id(&pack, "land_factory_t1");
    let lf2_type = core_unit_id(&pack, "land_factory_t2");
    let ce_type = core_unit_id(&pack, "combat_engineer");
    let ef_type = core_unit_id(&pack, "experimental_factory");
    let ms_type = core_unit_id(&pack, "modular_spider");

    // Placement range is measured to the site center. Both builders leave
    // their producer outside that range and must approach before placing.
    // The new order retains the launch timer. The producer occupies grid
    // cells without pushing the builder out along a collision normal.
    let place_factory =
        |world: &mut SimWorld, builder, structure_type, tile, _expected_ticks: u32| {
            let center = world.structure_position(structure_type, tile);
            let range = world
                .unit_profile(world.unit(builder).unwrap().unit_type)
                .build_range;
            let grace = world.unit(builder).unwrap().exit_grace_ticks;
            assert!(grace > 0);
            assert!(world.unit(builder).unwrap().pos.distance(center) > range);
            let order = SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![builder],
                    structure_type,
                    tile,
                    queued: false,
                },
            };
            assert_eq!(world.step(&[order]).spawned, []);
            let mut elapsed = 0_u16;
            loop {
                elapsed += 1;
                let unit = world.unit(builder).unwrap();
                assert_eq!(unit.exit_grace_ticks, grace.saturating_sub(elapsed));
                assert_eq!(unit.pending_sep_disp, Vec2Fx::ZERO);
                if unit.pos.distance(center) <= range {
                    assert!(unit.prev_pos.distance(center) > range);
                    break;
                }
                assert!(
                    elapsed < 120,
                    "builder did not reach {tile:?} within 120 approach ticks"
                );
                assert_eq!(world.step(&[]).spawned, []);
            }
            // Under E13/E14, once in range the builder aligns within 30° before placing.
            let mut placed_site = None;
            for _ in 0..80 {
                let ev = world.step(&[]);
                if let Some(site) = ev.spawned.first() {
                    assert_eq!(site.unit_type, structure_type);
                    assert_eq!(site.pos, center);
                    assert!(site.under_construction);
                    placed_site = Some(site.unit);
                    break;
                }
            }
            placed_site.expect("factory site on arrival and alignment")
        };
    let lf = place_factory(&mut live, builder, lf1_type, TilePos::new(16, 12), 22);
    let _ = live.step(&[SimCommand::SandboxCompleteConstruction { unit: lf }]);
    let _ = live.step(&[SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: lf,
        target_type: lf2_type,
    }]);
    let _ = live.step(&[SimCommand::SandboxCompleteConstruction { unit: lf }]);
    assert_eq!(live.unit(lf).expect("lf").unit_type, lf2_type);

    let _ = live.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: lf,
            unit_type: ce_type,
            count: 1,
        },
    }]);
    let mut produced_ce = None;
    for _ in 0..2_100 {
        let ev = live.step(&[]);
        if let Some(prod) = ev
            .production_completed
            .iter()
            .find(|p| p.unit_type == ce_type)
        {
            produced_ce = Some(prod.unit);
            break;
        }
    }
    let ce = produced_ce.expect("land_factory_t2 must produce combat_engineer");

    // The Combat Engineer slides toward the site while its hull turns.
    let ef = place_factory(&mut live, ce, ef_type, TilePos::new(22, 12), 38);
    let _ = live.step(&[SimCommand::SandboxCompleteConstruction { unit: ef }]);
    let _ = live.step(&[SimCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 100_000,
    }]);
    let _ = live.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: ef,
            unit_type: ms_type,
            count: 1,
        },
    }]);
    assert_eq!(
        live.unit(ef).expect("ef").production_queue.len(),
        1,
        "experimental_factory must accept modular_spider production"
    );
}

#[test]
fn combat_and_work_animations_emit_telemetry() {
    let pack = load_core_pack();
    let reg = Arc::new(pack.registry.clone());

    let run_scenario = |seed: u64| -> (rw_types::SimChecksums, rw_sim::WorldRenderSnapshot) {
        let mut map = MapData::flat_industrial(64, 64).with_name("anim_telemetry_arena");
        // Water band along y=48..58 for naval wake & submarine dive tests.
        for y in 48..58 {
            for x in 4..60 {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let _ = map.set_tile(TilePos::new(8, 8), TerrainKind::ResourceNode);
        let mut cfg = MatchConfig::default_skirmish(seed, "anim_telemetry_arena");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 200_000;
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), seed, 2, cfg);

        let ability_id = |slug: &str| -> AbilityId {
            let key = format!("core:{slug}");
            *pack
                .ability_ids_by_name
                .get(&key)
                .unwrap_or_else(|| panic!("missing core ability '{key}'"))
        };

        // 1. Extractor pulse + Nuke charge + Builder nano-lathe (build) + Repair Bay
        let ext = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "extractor_t1"),
                Vec2Fx::from_ints(8, 8),
            )
            .expect("spawn extractor");
        let builder = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "builder"),
                Vec2Fx::from_ints(11, 10),
            )
            .expect("spawn builder");
        let repair_bay = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "repair_bay"),
                Vec2Fx::from_ints(4, 24),
            )
            .expect("spawn repair_bay");
        let wounded_ally = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "heavy_tank"),
                Vec2Fx::from_ints(7, 24),
            )
            .expect("spawn wounded ally");
        let reclaimer = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "builder"),
                Vec2Fx::from_ints(4, 30),
            )
            .expect("spawn reclaimer");
        let doomed_wreck_src = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "heavy_tank"),
                Vec2Fx::from_ints(6, 30),
            )
            .expect("spawn wreck source");

        // 2. Combat animations: Cannon (heavy_tank), Tesla (tesla_mech), Flame (flame_mech),
        //    Laser Beam (laser_tank), Laser Defense intercept (heavy_missile_ship vs laser_defense_t1),
        //    Directional shield hit (plasma_tank target).
        let cannon_tank = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "heavy_tank"),
                Vec2Fx::from_ints(24, 14),
            )
            .expect("spawn heavy_tank");
        let tesla = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "tesla_mech"),
                Vec2Fx::from_ints(24, 18),
            )
            .expect("spawn tesla_mech");
        let flamer = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "flame_mech"),
                Vec2Fx::from_ints(24, 22),
            )
            .expect("spawn flame_mech");
        let laser = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "laser_tank"),
                Vec2Fx::from_ints(24, 26),
            )
            .expect("spawn laser_tank");
        let shielded_enemy = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "shielded_hovertank"),
                Vec2Fx::from_ints(29, 20),
            )
            .expect("spawn shielded_hovertank");

        // Laser defense intercept lane
        let _missile_ship = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "heavy_missile_ship"),
                Vec2Fx::from_ints(14, 52),
            )
            .expect("spawn heavy_missile_ship");
        let _ld = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "laser_defense_t1"),
                Vec2Fx::from_ints(26, 46),
            )
            .expect("spawn laser_defense_t1");

        // 3. Movement, rotor, deploy, afterburner, submerge & water wake
        let spider = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "experimental_spider"),
                Vec2Fx::from_ints(10, 34),
            )
            .expect("spawn spider");
        let heli = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "helicopter"),
                Vec2Fx::from_ints(10, 38),
            )
            .expect("spawn helicopter");
        let mobile_turret = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "mobile_turret"),
                Vec2Fx::from_ints(10, 42),
            )
            .expect("spawn mobile_turret");
        let beam_gunship = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "aa_beam_gunship"),
                Vec2Fx::from_ints(14, 38),
            )
            .expect("spawn aa_beam_gunship");
        let gunboat = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "gunboat"),
                Vec2Fx::from_ints(36, 52),
            )
            .expect("spawn gunboat");
        let sub = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "attack_submarine"),
                Vec2Fx::from_ints(42, 52),
            )
            .expect("spawn attack_submarine");

        // 4. Nuke detonation & Anti-Nuke interception (respecting 13.0t nuke min_range
        //    and 50t anti-nuke target_intercept_radius!)
        let silo_a = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "nuke_launcher"),
                Vec2Fx::from_ints(4, 4),
            )
            .expect("spawn nuke_launcher A");
        let silo_b = world
            .spawn_unit(
                TeamId(0),
                core_unit_id(&pack, "nuke_launcher"),
                Vec2Fx::from_ints(34, 60),
            )
            .expect("spawn nuke_launcher B");
        let anti = world
            .spawn_unit(
                TeamId(1),
                core_unit_id(&pack, "anti_nuke_defense"),
                Vec2Fx::from_ints(60, 60),
            )
            .expect("spawn anti_nuke_defense");

        let _ = world.step(&[
            SimCommand::SandboxSetHealth {
                unit: wounded_ally,
                hp: 120,
                shield: None,
            },
            SimCommand::SandboxDestroyUnit {
                unit: doomed_wreck_src,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Reclaim {
                    builders: vec![reclaimer],
                    point: Vec2Fx::from_ints(6, 30),
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![builder],
                    structure_type: core_unit_id(&pack, "turret_t1"),
                    tile: TilePos::new(13, 10),
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(101),
                    units: vec![spider],
                    destination: Vec2Fx::from_ints(20, 34),
                    policy: RoutePolicy::SafeFlank,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(102),
                    units: vec![gunboat],
                    destination: Vec2Fx::from_ints(52, 52),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackMove {
                    order_id: OrderId(103),
                    units: vec![heli],
                    destination: Vec2Fx::from_ints(18, 38),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![mobile_turret],
                    ability: ability_id("deploy_fortify"),
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![beam_gunship],
                    ability: ability_id("afterburner_boost"),
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::SetSubmerged {
                team: TeamId(0),
                units: vec![sub],
                submerged: true,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: silo_a,
                count: 1,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: silo_b,
                count: 1,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: anti,
                count: 1,
            },
        ]);

        // Launch silo_b (dist 26t >= 13.0t) straight into anti-nuke coverage at (60, 60), and
        // silo_a (dist 24t >= 13.0t) to (28, 4) which is 64.5t (> 50t) outside anti-nuke coverage!
        let _ = world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo: silo_b,
                    target: Vec2Fx::from_ints(60, 60),
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo: silo_a,
                    target: Vec2Fx::from_ints(28, 4),
                },
            },
        ]);

        // Telemetry observation flags across 240 ticks (4 seconds)
        let mut saw_recoil = false;
        let mut saw_walk_phase = false;
        let mut saw_rotor = false;
        let mut saw_shield_flash = false;
        let mut saw_build_beam = false;
        let mut saw_repair_beam = false;
        let mut saw_reclaim_beam = false;
        let mut saw_deployed = false;
        let mut saw_submerged = false;
        let mut saw_afterburner = false;
        let mut saw_nuke_charge = false;
        let mut saw_extractor_pulse = false;
        let mut saw_moving = false;

        let mut saw_muzzle = false;
        let mut saw_lightning = false;
        let mut saw_flame = false;
        let mut saw_beam = false;
        let mut saw_explosion_std = false;
        let mut saw_explosion_nuke = false;
        let mut saw_explosion_antinuke = false;
        let mut saw_explosion_laser_deflect = false;
        let mut saw_wake_surface = false;
        let mut saw_wake_dive = false;
        let mut saw_order_move = false;
        let mut saw_order_attack = false;
        let mut saw_order_flank = false;

        // Inspect initial snapshot right after commands (catches OrderRipple, dive ripple, deploy, afterburner, nuke charge)
        let initial_snap = world.snapshot();
        for fx in &initial_snap.active_effects {
            match fx.kind {
                VisualEffectKind::WaterWake { is_dive: true, .. } => saw_wake_dive = true,
                VisualEffectKind::OrderRipple {
                    kind: OrderRippleKind::Move,
                    ..
                } => saw_order_move = true,
                VisualEffectKind::OrderRipple {
                    kind: OrderRippleKind::Attack,
                    ..
                } => saw_order_attack = true,
                VisualEffectKind::OrderRipple {
                    kind: OrderRippleKind::SmartFlank,
                    ..
                } => saw_order_flank = true,
                _ => {}
            }
        }
        // Queue a nuke on silo_a to observe nuke_charge_pct > 0 while building too
        let _ = world.step(&[SimCommand::QueueNukeMissile {
            team: TeamId(0),
            silo: silo_a,
            count: 1,
        }]);

        for _ in 0..650 {
            let _ = world.step(&[]);
            let snap = world.snapshot();
            for u in &snap.units {
                if (u.id == cannon_tank || u.id == tesla || u.id == flamer || u.id == laser)
                    && u.turret_recoil_pct[0] > 0
                {
                    saw_recoil = true;
                }
                if u.id == spider && u.walk_phase_deg > 0 {
                    saw_walk_phase = true;
                }
                if u.id == spider && u.is_moving {
                    saw_moving = true;
                }
                if u.id == heli && u.rotor_angle_deg > 0 {
                    saw_rotor = true;
                }
                if u.id == shielded_enemy && u.shield_hit_flash_pct > 0 {
                    saw_shield_flash = true;
                }
                if u.id == builder
                    && u.work_beam_target.is_some()
                    && u.work_beam_kind == work_beam_kind::BUILD
                {
                    saw_build_beam = true;
                }
                if u.id == repair_bay
                    && u.work_beam_target.is_some()
                    && u.work_beam_kind == work_beam_kind::REPAIR
                {
                    saw_repair_beam = true;
                }
                if u.id == reclaimer
                    && u.work_beam_target.is_some()
                    && u.work_beam_kind == work_beam_kind::RECLAIM
                {
                    saw_reclaim_beam = true;
                }
                if u.id == mobile_turret && u.is_deployed {
                    saw_deployed = true;
                }
                if u.id == sub && u.is_submerged {
                    saw_submerged = true;
                }
                if u.id == beam_gunship && u.afterburner_active {
                    saw_afterburner = true;
                }
                if u.id == silo_a && u.nuke_charge_pct > 0 {
                    saw_nuke_charge = true;
                }
                if u.id == ext && u.extractor_pulse_deg > 0 {
                    saw_extractor_pulse = true;
                }
            }
            for fx in &snap.active_effects {
                match fx.kind {
                    VisualEffectKind::MuzzleFlash { .. } => saw_muzzle = true,
                    VisualEffectKind::LightningArc { .. } => saw_lightning = true,
                    VisualEffectKind::FlameStream { .. } => saw_flame = true,
                    VisualEffectKind::BeamFlash { .. } => saw_beam = true,
                    VisualEffectKind::Explosion { tier, .. } => match tier {
                        ExplosionTier::Nuke => saw_explosion_nuke = true,
                        ExplosionTier::AntiNukeIntercept => saw_explosion_antinuke = true,
                        ExplosionTier::LaserDeflect => saw_explosion_laser_deflect = true,
                        ExplosionTier::Small
                        | ExplosionTier::Medium
                        | ExplosionTier::Large
                        | ExplosionTier::Experimental => saw_explosion_std = true,
                    },
                    VisualEffectKind::WaterWake { is_dive, .. } => {
                        if is_dive {
                            saw_wake_dive = true;
                        } else {
                            saw_wake_surface = true;
                        }
                    }
                    VisualEffectKind::OrderRipple { kind, .. } => match kind {
                        OrderRippleKind::Move => saw_order_move = true,
                        OrderRippleKind::Attack => saw_order_attack = true,
                        OrderRippleKind::SmartFlank => saw_order_flank = true,
                    },
                }
            }
        }

        assert!(saw_recoil, "expected non-zero turret_recoil_pct");
        assert!(saw_walk_phase, "expected non-zero walk_phase_deg on spider");
        assert!(saw_moving, "expected is_moving=true on moving spider");
        assert!(saw_rotor, "expected non-zero rotor_angle_deg on helicopter");
        assert!(
            saw_shield_flash,
            "expected non-zero shield_hit_flash_pct on shielded target"
        );
        assert!(saw_build_beam, "expected builder nano-lathe BUILD beam");
        assert!(
            saw_repair_beam,
            "expected repair bay nano-lathe REPAIR beam"
        );
        assert!(saw_reclaim_beam, "expected builder nano-lathe RECLAIM beam");
        assert!(saw_deployed, "expected is_deployed=true on mobile_turret");
        assert!(
            saw_submerged,
            "expected is_submerged=true on attack_submarine"
        );
        assert!(
            saw_afterburner,
            "expected afterburner_active=true on aa_beam_gunship"
        );
        assert!(saw_nuke_charge, "expected non-zero nuke_charge_pct on silo");
        assert!(
            saw_extractor_pulse,
            "expected non-zero extractor_pulse_deg on extractor"
        );

        assert!(saw_muzzle, "expected VisualEffectKind::MuzzleFlash");
        assert!(saw_lightning, "expected VisualEffectKind::LightningArc");
        assert!(saw_flame, "expected VisualEffectKind::FlameStream");
        assert!(saw_beam, "expected VisualEffectKind::BeamFlash");
        assert!(saw_explosion_std, "expected standard Explosion");
        assert!(saw_explosion_nuke, "expected ExplosionTier::Nuke");
        assert!(
            saw_explosion_antinuke,
            "expected ExplosionTier::AntiNukeIntercept"
        );
        assert!(
            saw_explosion_laser_deflect,
            "expected ExplosionTier::LaserDeflect"
        );
        assert!(
            saw_wake_surface,
            "expected surface VisualEffectKind::WaterWake"
        );
        assert!(saw_wake_dive, "expected dive VisualEffectKind::WaterWake");
        assert!(saw_order_move, "expected OrderRippleKind::Move");
        assert!(saw_order_attack, "expected OrderRippleKind::Attack");
        assert!(saw_order_flank, "expected OrderRippleKind::SmartFlank");

        (world.checksums(), world.snapshot())
    };

    // Deterministic BLAKE3 parity across two independent runs!
    let (cs_a, snap_a) = run_scenario(0xA11_A418);
    let (cs_b, snap_b) = run_scenario(0xA11_A418);
    assert_eq!(
        cs_a, cs_b,
        "animation telemetry BLAKE3 checksums must match"
    );
    assert_eq!(
        snap_a, snap_b,
        "full WorldRenderSnapshot with animation telemetry must be bit-identical"
    );
}

#[test]
fn parity_fixed_wing_banking_orbit_vs_rotary_hover_multi_turret_and_carrier_healing() {
    let pack = load_core_pack();
    let reg = Arc::new(pack.registry.clone());

    // 1. Fixed-wing banking, forward airspeed & circle-strafe orbit vs rotary gunship hover!
    let mut air_world = make_arena_world(Arc::clone(&reg), false, false, 0x7077_0001);
    let interceptor_ty = core_unit_id(&pack, "interceptor");
    let bomber_ty = core_unit_id(&pack, "bomber");
    let gunship_ty = core_unit_id(&pack, "gunship");
    let fortress_ty = core_unit_id(&pack, "flying_fortress");
    let interceptor = air_world
        .spawn_airborne_unit(
            TeamId(0),
            interceptor_ty,
            vec2_fx(20.0, 20.0),
            air_world.unit_profile(interceptor_ty).cruise_altitude,
        )
        .expect("spawn interceptor");
    let bomber = air_world
        .spawn_airborne_unit(
            TeamId(0),
            bomber_ty,
            vec2_fx(20.0, 44.0),
            air_world.unit_profile(bomber_ty).cruise_altitude,
        )
        .expect("spawn bomber");
    let gunship = air_world
        .spawn_airborne_unit(
            TeamId(0),
            gunship_ty,
            vec2_fx(44.0, 20.0),
            air_world.unit_profile(gunship_ty).cruise_altitude,
        )
        .expect("spawn gunship");
    // Keep the stationary Fortress airborne throughout the dogfight check (`G01`/`G06`
    // otherwise land an idle Fortress over land so it becomes a ground target).
    let mut flying = air_world.unit_profile(fortress_ty).clone();
    flying.land_on_ground = false;
    air_world.set_unit_profile(fortress_ty, flying);
    let enemy_air_target = air_world
        .spawn_airborne_unit(
            TeamId(1),
            fortress_ty,
            vec2_fx(26.0, 20.0),
            air_world.unit_profile(fortress_ty).cruise_altitude,
        )
        .expect("spawn flying fortress");
    let enemy_ground_target = air_world
        .spawn_unit(
            TeamId(1),
            core_unit_id(&pack, "command_center"),
            vec2_fx(48.0, 20.0),
        )
        .expect("spawn command center");

    // Verify altitude_q8 tiers distinguish high-alt bomber/fortress > jet > rotary gunship > ground!
    let snap0 = air_world.snapshot();
    let alt_bomber = snap0
        .units
        .iter()
        .find(|u| u.id == bomber)
        .expect("bomber snap")
        .altitude_q8;
    let alt_jet = snap0
        .units
        .iter()
        .find(|u| u.id == interceptor)
        .expect("jet snap")
        .altitude_q8;
    let alt_gunship = snap0
        .units
        .iter()
        .find(|u| u.id == gunship)
        .expect("gunship snap")
        .altitude_q8;
    let alt_ground = snap0
        .units
        .iter()
        .find(|u| u.id == enemy_ground_target)
        .expect("ground snap")
        .altitude_q8;
    assert_eq!(alt_ground, 0);
    assert!(
        alt_bomber > alt_jet && alt_jet > alt_gunship && alt_gunship > 0,
        "altitude_q8 tiers must order bomber ({alt_bomber}) > interceptor ({alt_jet}) > gunship ({alt_gunship}) > 0"
    );

    let interceptor_start = air_world.unit(interceptor).expect("interceptor").pos;
    let bomber_start = air_world.unit(bomber).expect("bomber").pos;
    let enemy_air_hp_before = air_world.unit(enemy_air_target).expect("enemy air").hp;
    let _ = air_world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![interceptor],
                target: enemy_air_target,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![bomber],
                target: enemy_ground_target,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![gunship],
                target: enemy_ground_target,
                queued: false,
            },
        },
    ]);

    let mut bomber_obs = 0_u32;
    let mut bomber_active_obs = 0_u32;
    let mut bomber_min_pass_speed = Fixed::MAX;
    let mut bomber_max_pass_speed = Fixed::ZERO;
    let mut interceptor_obs = 0_u32;
    let mut interceptor_hold_ticks = 0_u32;
    let mut interceptor_max_drift = Fixed::ZERO;
    let mut gunship_obs = 0_u32;
    let mut gunship_hovered_ticks = 0_u32;
    for tick in 0..120 {
        air_world.step_tick();
        if let Some(b) = air_world.unit(bomber) {
            bomber_obs += 1;
            let spd = b.vel.length();
            if spd > bomber_max_pass_speed {
                bomber_max_pass_speed = spd;
            }
            if tick >= 60 {
                bomber_active_obs += 1;
                if spd < bomber_min_pass_speed {
                    bomber_min_pass_speed = spd;
                }
            }
        }
        if tick >= 25 {
            if let Some(j) = air_world.unit(interceptor) {
                interceptor_obs += 1;
                let drift = j.pos.distance(interceptor_start);
                if drift > interceptor_max_drift {
                    interceptor_max_drift = drift;
                }
                if j.vel == Vec2Fx::ZERO && j.bank_angle_q8 == 0 {
                    interceptor_hold_ticks += 1;
                }
            }
            if let Some(g) = air_world.unit(gunship) {
                gunship_obs += 1;
                if g.vel == Vec2Fx::ZERO && g.bank_angle_q8 == 0 {
                    gunship_hovered_ticks += 1;
                }
            }
        }
    }
    let bomber_end_pos = air_world
        .unit(bomber)
        .expect("bomber must remain alive during pass")
        .pos;
    let bomber_travel = bomber_end_pos.distance(bomber_start);
    let enemy_air_hp_after = air_world.unit(enemy_air_target).map_or(0, |u| u.hp);
    assert_eq!(
        interceptor_obs, 95,
        "interceptor must be observed across all 95 settled ticks"
    );
    assert!(
        interceptor_hold_ticks >= 90 && interceptor_max_drift <= Fixed::from_ratio(1, 2),
        "interceptor in range must hold its firing position steadily (hold_ticks={interceptor_hold_ticks}, max_drift={interceptor_max_drift:?})"
    );
    assert!(
        enemy_air_hp_after < enemy_air_hp_before,
        "interceptor must damage airborne target while holding firing position ({enemy_air_hp_after:?} vs {enemy_air_hp_before:?})"
    );
    assert_eq!(
        bomber_obs, 120,
        "bomber must be observed across all 120 simulation ticks"
    );
    assert_eq!(
        bomber_active_obs, 60,
        "bomber must be observed across all 60 ticks of the active pass window (ticks 60..120)"
    );
    assert!(
        bomber_min_pass_speed > Fixed::from_ratio(1, 2)
            && bomber_max_pass_speed > Fixed::from_int(1)
            && bomber_travel > Fixed::from_int(2),
        "fixed-wing bomber must sustain forward pass airspeed without stalling (min={bomber_min_pass_speed:?}, max={bomber_max_pass_speed:?}, travel={bomber_travel:?})"
    );
    assert_eq!(
        gunship_obs, 95,
        "rotary gunship must be observed across all 95 settled ticks"
    );
    assert!(
        gunship_hovered_ticks >= 90,
        "rotary gunship must hover steadily in place (vel=0, bank=0) while engaging (hovered_ticks={gunship_hovered_ticks})"
    );

    // 2. Experimental Tank independent dual-turret firing (quad ground cannon + AA SAM simultaneously!)
    let mut dual_world = make_arena_world(Arc::clone(&reg), false, false, 0x7077_0002);
    let exp_tank = dual_world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "experimental_tank"),
            vec2_fx(32.0, 32.0),
        )
        .expect("spawn experimental_tank");
    let enemy_tank = dual_world
        .spawn_unit(
            TeamId(1),
            core_unit_id(&pack, "mammoth_tank"),
            vec2_fx(38.0, 32.0),
        )
        .expect("spawn mammoth_tank");
    // Keep one surface target and one airborne target throughout the dual-lock check.
    // A stationary Fortress on this terrain otherwise starts on the ground.
    let fortress = core_unit_id(&pack, "flying_fortress");
    let mut flying = dual_world.unit_profile(fortress).clone();
    flying.land_on_ground = false;
    dual_world.set_unit_profile(fortress, flying);
    let enemy_flyer = dual_world
        .spawn_unit(TeamId(1), fortress, vec2_fx(32.0, 26.0))
        .expect("spawn flying_fortress");

    let mut exp_dual_targets = false;
    let mut exp_fired_weapons = Vec::new();
    for _ in 0..90 {
        let ev = dual_world.step(&[]);
        if let Some(u) = dual_world.unit(exp_tank)
            && u.turrets.iter().any(|t| t.target == Some(enemy_tank))
            && u.turrets.iter().any(|t| t.target == Some(enemy_flyer))
        {
            exp_dual_targets = true;
        }
        for s in ev.shots {
            if s.shooter == exp_tank && !exp_fired_weapons.contains(&s.weapon) {
                exp_fired_weapons.push(s.weapon);
            }
        }
    }
    assert!(
        exp_dual_targets && exp_fired_weapons.len() >= 2,
        "Experimental Tank primary ground cannon and secondary AA rack must independently lock & fire simultaneously"
    );

    // 3. Heavy Mammoth/Experimental tank acceleration vs nimble Tank ramp-up on `mods/core`!
    let mut accel_world = make_arena_world(Arc::clone(&reg), false, false, 0x7077_0003);
    let light_tank = accel_world
        .spawn_unit(TeamId(0), core_unit_id(&pack, "tank"), vec2_fx(10.0, 20.0))
        .expect("spawn tank");
    let exp_titan = accel_world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "experimental_tank"),
            vec2_fx(10.0, 30.0),
        )
        .expect("spawn experimental_tank");
    let _ = accel_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![light_tank, exp_titan],
            destination: vec2_fx(50.0, 25.0),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    accel_world.step_ticks(12);
    let light_frac = accel_world
        .unit(light_tank)
        .unwrap()
        .vel
        .length()
        .saturating_div(accel_world.unit(light_tank).unwrap().move_speed);
    let titan_frac = accel_world
        .unit(exp_titan)
        .unwrap()
        .vel
        .length()
        .saturating_div(accel_world.unit(exp_titan).unwrap().move_speed);
    assert!(
        light_frac > titan_frac,
        "nimble Tank ({light_frac:?}) must reach higher fraction of top speed faster than Experimental Tank ({titan_frac:?})"
    );

    // 4. Aircraft Carrier Repair Bay aura (30 HP/s, transport_capacity = 0) & shield regen!
    let mut heal_world = make_arena_world(reg, true, false, 0x7077_0004);
    let carrier_type = core_unit_id(&pack, "carrier");
    assert_eq!(
        heal_world.unit_profile(carrier_type).transport_capacity,
        0,
        "Aircraft Carrier has transport_capacity = 0 (repairs nearby aircraft via Repair Bay aura)"
    );
    let _carrier = heal_world
        .spawn_unit(TeamId(0), carrier_type, vec2_fx(24.0, 24.0))
        .expect("spawn carrier");
    let jet = heal_world
        .spawn_unit(
            TeamId(0),
            core_unit_id(&pack, "heavy_interceptor"),
            vec2_fx(25.0, 24.0),
        )
        .expect("spawn heavy_interceptor");
    let _ = heal_world.step(&[SimCommand::SandboxSetHealth {
        unit: jet,
        hp: 40,
        shield: Some(50),
    }]);
    heal_world.step_ticks(90);
    let healed_jet = heal_world.unit(jet).expect("jet alive near carrier");
    assert!(
        healed_jet.hp > 40 && healed_jet.shield > 50,
        "Carrier Repair Bay aura must heal nearby aircraft HP ({}) while shield regenerates ({})",
        healed_jet.hp,
        healed_jet.shield
    );
}
