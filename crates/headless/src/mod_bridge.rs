//! Bridge connecting `rw-modding`'s sandboxed [`LuauRuntime`] to `rw-sim`'s [`ModEventSink`]
//! via [`rw_net::mod_bridge::LuauModBridgeCore`], and running active Luau sandbox kill-switch
//! verification for `validate_assets`.

use std::collections::BTreeMap;

use rw_modding::{
    LoadedModPack, LuauRuntime, LuauRuntimeConfig, ModError, ModProfilerStats, STRIPPED_GLOBALS,
    STRIPPED_STDLIB_MEMBERS,
};
use rw_net::mod_bridge::LuauModBridgeCore;
use rw_sim::events::{
    AbilityUsedEvent, DamageEvent, ProductionCompletedEvent, UnitCapturedEvent, UnitDeathEvent,
    UnitSpawnedEvent, WeaponFiredEvent,
};
use rw_sim::{ModEventSink, ModMutation as SimModMutation, SimWorldView};
use rw_types::{AbilityId, Tick, UnitTypeId, WeaponId};
use serde::{Deserialize, Serialize};

/// Headless [`ModEventSink`] driving a live [`LuauRuntime`] inside [`rw_sim::SimWorld::step_with_hooks`].
#[derive(Debug)]
pub struct LuauModSink {
    core: LuauModBridgeCore,
}

impl LuauModSink {
    /// Creates a new [`LuauModSink`] around an initialized [`LuauRuntime`].
    #[must_use]
    pub fn new(runtime: LuauRuntime, unit_ids_by_name: BTreeMap<String, UnitTypeId>) -> Self {
        Self::with_registries(runtime, unit_ids_by_name, BTreeMap::new(), BTreeMap::new())
    }

    /// Creates a new [`LuauModSink`] carrying full unit, weapon, and ability name maps.
    #[must_use]
    pub fn with_registries(
        runtime: LuauRuntime,
        unit_ids_by_name: BTreeMap<String, UnitTypeId>,
        weapon_ids_by_name: BTreeMap<String, WeaponId>,
        ability_ids_by_name: BTreeMap<String, AbilityId>,
    ) -> Self {
        Self {
            core: LuauModBridgeCore::new(
                runtime,
                unit_ids_by_name,
                weapon_ids_by_name,
                ability_ids_by_name,
                "headless",
            ),
        }
    }

    /// Creates a new [`LuauModSink`] wired with all name tables from a [`LoadedModPack`].
    #[must_use]
    pub fn from_pack(runtime: LuauRuntime, pack: &LoadedModPack) -> Self {
        Self::with_registries(
            runtime,
            pack.unit_ids_by_name.clone(),
            pack.weapon_ids_by_name.clone(),
            pack.ability_ids_by_name.clone(),
        )
    }

    /// Returns per-mod profiler stats captured by the embedded [`LuauRuntime`].
    #[must_use]
    pub fn profiler_stats(&self) -> &BTreeMap<String, ModProfilerStats> {
        self.core.profiler_stats()
    }

    /// Returns current Luau VM heap usage in bytes.
    #[must_use]
    pub fn memory_used_bytes(&self) -> usize {
        self.core.memory_used_bytes()
    }

    /// Returns total Luau hook errors logged by this sink.
    #[must_use]
    pub const fn hook_error_count(&self) -> u64 {
        self.core.hook_error_count()
    }

    /// Evaluates a read-only Luau boolean expression against `mod_id`'s isolated runtime state.
    ///
    /// # Errors
    /// Returns [`ModError`] if the expression fails to compile or execute.
    pub fn eval_bool(&mut self, mod_id: &str, expr: &str) -> Result<bool, ModError> {
        self.core.eval_bool(mod_id, expr)
    }
}

impl ModEventSink for LuauModSink {
    fn on_match_start(
        &mut self,
        view: &SimWorldView<'_>,
        map_width: u32,
        map_height: u32,
        team_count: u8,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core
            .on_match_start(view, map_width, map_height, team_count, mutations);
    }

    fn on_spawn(
        &mut self,
        view: &SimWorldView<'_>,
        event: &UnitSpawnedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_spawn(view, event, mutations);
    }

    fn on_build_complete(
        &mut self,
        view: &SimWorldView<'_>,
        event: &ProductionCompletedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_build_complete(view, event, mutations);
    }

    fn on_death(
        &mut self,
        view: &SimWorldView<'_>,
        event: &UnitDeathEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_death(view, event, mutations);
    }

    fn on_damage(
        &mut self,
        view: &SimWorldView<'_>,
        event: &DamageEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_damage(view, event, mutations);
    }

    fn on_fire(
        &mut self,
        view: &SimWorldView<'_>,
        event: &WeaponFiredEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_fire(view, event, mutations);
    }

    fn on_ability(
        &mut self,
        view: &SimWorldView<'_>,
        event: &AbilityUsedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_ability(view, event, mutations);
    }

    fn on_capture(
        &mut self,
        view: &SimWorldView<'_>,
        event: &UnitCapturedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_capture(view, event, mutations);
    }

    fn on_tick(
        &mut self,
        view: &SimWorldView<'_>,
        tick: Tick,
        mutations: &mut Vec<SimModMutation>,
    ) {
        self.core.on_tick(view, tick, mutations);
    }

    fn mod_state_hash(&self) -> [u8; 32] {
        self.core.mod_state_hash()
    }
}

/// Active sandbox security & determinism audit results reported by `validate_assets`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SandboxCheckReport {
    /// `true` if every dangerous global/member in `STRIPPED_GLOBALS` and `STRIPPED_STDLIB_MEMBERS` evaluates to `nil`.
    pub stripped_globals_verified: bool,
    /// `true` if per-mod isolated environments block protected global overwrites, isolate mod-private globals,
    /// and block generalized table iteration bypasses.
    pub env_isolation_verified: bool,
    /// `true` if an infinite-loop script cleanly trips `ModError::InstructionLimitExceeded`.
    pub instruction_kill_switch_verified: bool,
    /// Number of stripped globals checked.
    pub stripped_globals_count: usize,
    /// Any sandbox failure diagnostics.
    pub errors: Vec<String>,
}

/// Verifies that [`LuauRuntime`] enforces stripped globals, per-mod environment isolation,
/// generalized-iteration blocking, and the instruction kill-switch.
#[must_use]
pub fn run_sandbox_kill_switch_checks() -> SandboxCheckReport {
    let mut errors = Vec::new();
    let cfg = LuauRuntimeConfig {
        seed: 0x5A1D_B042,
        instruction_limit: 5_000,
        ..LuauRuntimeConfig::default()
    };

    let total_stripped = STRIPPED_GLOBALS.len() + STRIPPED_STDLIB_MEMBERS.len();
    let Ok(mut rt) = LuauRuntime::new(cfg) else {
        return SandboxCheckReport {
            stripped_globals_verified: false,
            env_isolation_verified: false,
            instruction_kill_switch_verified: false,
            stripped_globals_count: total_stripped,
            errors: vec![String::from("failed to initialize LuauRuntime")],
        };
    };

    let mut stripped_ok = true;
    for required_env_escape in ["getfenv", "setfenv"] {
        if !STRIPPED_GLOBALS.contains(&required_env_escape) {
            stripped_ok = false;
            errors.push(format!(
                "STRIPPED_GLOBALS is missing required env escape global '{required_env_escape}'"
            ));
        }
    }
    for &global in STRIPPED_GLOBALS
        .iter()
        .chain(STRIPPED_STDLIB_MEMBERS.iter())
    {
        let expr = format!("{global} == nil");
        match rt.eval_bool("sandbox_audit", &expr) {
            Ok(true) => {}
            Ok(false) => {
                stripped_ok = false;
                errors.push(format!("unsafe global '{global}' is NOT stripped"));
            }
            Err(err) => {
                stripped_ok = false;
                errors.push(format!("failed checking global '{global}': {err}"));
            }
        }
    }

    // Verify per-mod isolated environments reject protected global tampering, isolate mod-private
    // globals across mods, and keep generalized table iteration blocked.
    let mut env_isolation_ok = true;
    for (label, script) in [
        ("rw overwrite", "rw = {}"),
        ("tostring overwrite", "tostring = function() return 'x' end"),
        ("_G write", "_G.rw = {}"),
        (
            "generalized iteration bypass",
            "for k, v in (function() repeat until if true then true else true return {a=1,b=2} end)() do end",
        ),
    ] {
        if rt.load_mod_script("sandbox_tamper", script).is_ok() {
            env_isolation_ok = false;
            errors.push(format!("sandbox allowed {label}: `{script}`"));
        }
    }
    match rt.load_mod_script("sandbox_iso_a", "isolated_mod_a_only = 42") {
        Ok(()) => match rt.eval_bool("sandbox_iso_b", "isolated_mod_a_only == nil") {
            Ok(true) => {}
            Ok(false) => {
                env_isolation_ok = false;
                errors.push(String::from(
                    "mod-private global leaked across isolated mod environments",
                ));
            }
            Err(err) => {
                env_isolation_ok = false;
                errors.push(format!("cross-mod isolation check failed: {err}"));
            }
        },
        Err(err) => {
            env_isolation_ok = false;
            errors.push(format!(
                "isolated mod-private global assignment failed unexpectedly: {err}"
            ));
        }
    }

    let kill_switch_ok = match rt.load_mod_script("sandbox_audit", "while true do end") {
        Err(ModError::InstructionLimitExceeded { .. }) => true,
        Ok(()) => {
            errors.push(String::from(
                "infinite loop did NOT trip instruction kill-switch",
            ));
            false
        }
        Err(other) => {
            errors.push(format!(
                "infinite loop returned unexpected error instead of InstructionLimitExceeded: {other}"
            ));
            false
        }
    };

    SandboxCheckReport {
        stripped_globals_verified: stripped_ok,
        env_isolation_verified: env_isolation_ok,
        instruction_kill_switch_verified: kill_switch_ok,
        stripped_globals_count: total_stripped,
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_types::{TeamId, Vec2Fx};

    #[test]
    fn sandbox_kill_switch_checks_verify_getfenv_setfenv_and_env_isolation() {
        assert!(STRIPPED_GLOBALS.contains(&"getfenv"));
        assert!(STRIPPED_GLOBALS.contains(&"setfenv"));
        let report = run_sandbox_kill_switch_checks();
        assert!(
            report.stripped_globals_verified,
            "stripped globals check failed: {:?}",
            report.errors
        );
        assert!(
            report.env_isolation_verified,
            "env isolation check failed: {:?}",
            report.errors
        );
        assert!(
            report.instruction_kill_switch_verified,
            "instruction kill-switch check failed: {:?}",
            report.errors
        );
        assert_eq!(
            report.stripped_globals_count,
            STRIPPED_GLOBALS.len() + STRIPPED_STDLIB_MEMBERS.len()
        );
        assert!(report.stripped_globals_count >= 22);
        assert!(report.errors.is_empty(), "errors: {:?}", report.errors);
    }

    #[test]
    fn luau_mod_sink_wires_on_capture_and_unit_is_submerged() {
        use std::sync::Arc;

        use rw_sim::{MapData, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
        use rw_types::{MatchConfig, TerrainKind, TilePos};

        let mut map = MapData::flat_industrial(32, 32);
        for y in 12..=20 {
            for x in 12..=20 {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let reg = Arc::new(default_cyberpunk_registry());
        let cfg = MatchConfig::default_skirmish(777, "mod_bridge_capture_submerged");
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 777, 2, cfg);

        let tank = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8))
            .expect("spawn tank");
        let sub = world
            .spawn_unit(TeamId(0), unit_ids::SUBMARINE, Vec2Fx::from_ints(16, 16))
            .expect("spawn sub");

        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed: 777,
            ..LuauRuntimeConfig::default()
        })
        .expect("luau runtime");
        let script = format!(
            r"
            rw.state.captures = 0
            rw.state.sub_was_submerged = false
            rw.state.sub_was_surfaced = false
            rw.on_capture(function(ctx, ev)
                if ev.previous_team == 0 and ev.new_team == 1 then
                    rw.state.captures = rw.state.captures + 1
                    ctx:give_credits(1, 321)
                end
            end)
            rw.on_tick(1, function(ctx, _tick)
                local sub_state = ctx:unit_is_submerged({{ index = {}, generation = {} }})
                if sub_state == true then
                    rw.state.sub_was_submerged = true
                elseif sub_state == false then
                    rw.state.sub_was_surfaced = true
                end
            end)
            ",
            sub.index, sub.generation
        );
        rt.load_mod_script("bridge_test", &script)
            .expect("load bridge test script");

        let mut sink = LuauModSink::new(rt, BTreeMap::new());
        let credits_before = world.team_credits(TeamId(1));

        // 1. Submerge the submarine and transfer tank from team 0 -> team 1 to trigger on_capture.
        let _ = world.step_with_hooks(
            &[
                SimCommand::SetSubmerged {
                    team: TeamId(0),
                    units: vec![sub],
                    submerged: true,
                },
                SimCommand::SandboxSetTeam {
                    unit: tank,
                    new_team: TeamId(1),
                },
            ],
            Some(&mut sink),
        );
        // Step through gradual RW submarine dive (~38t) so `on_tick` observes submerged == true,
        // then surface (~105t) so `on_tick` observes submerged == false.
        for _ in 0..45 {
            let _ = world.step_with_hooks(&[], Some(&mut sink));
        }
        let _ = world.step_with_hooks(
            &[SimCommand::SetSubmerged {
                team: TeamId(0),
                units: vec![sub],
                submerged: false,
            }],
            Some(&mut sink),
        );
        for _ in 0..120 {
            let _ = world.step_with_hooks(&[], Some(&mut sink));
        }

        assert_eq!(
            world.team_credits(TeamId(1)) - credits_before,
            321,
            "rw.on_capture must execute via LuauModSink and apply credit mutation"
        );
        assert!(
            sink.eval_bool("bridge_test", "rw.state.captures == 1")
                .expect("eval captures")
        );
        assert!(
            sink.eval_bool(
                "bridge_test",
                "rw.state.sub_was_submerged and rw.state.sub_was_surfaced"
            )
            .expect("eval submerged")
        );
    }

    #[test]
    fn luau_mod_sink_logs_hook_errors_and_avoids_bogus_team0_on_dead_ability_caster() {
        use std::sync::Arc;

        use rw_sim::{MapData, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
        use rw_types::{AbilityId, MatchConfig, PlayerCommand, PlayerId};

        let map = MapData::flat_industrial(32, 32);
        let mut reg_val = default_cyberpunk_registry();
        let ab_id = reg_val.abilities.first().map_or(AbilityId(0), |a| a.id);
        if let Some(tank_proto) = reg_val.units.iter_mut().find(|u| u.id == unit_ids::TANK)
            && !tank_proto.abilities.contains(&ab_id)
        {
            tank_proto.abilities.push(ab_id);
        }
        let reg = Arc::new(reg_val);
        let cfg = MatchConfig::default_skirmish(778, "mod_bridge_err_and_dead_caster");
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 778, 2, cfg);

        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed: 778,
            ..LuauRuntimeConfig::default()
        })
        .expect("luau runtime");
        rt.load_mod_script(
            "faulty_mod",
            r#"
            rw.on_tick(1, function(_ctx, _tick)
                error("intentional w17 hook error")
            end)
            "#,
        )
        .expect("load faulty hook");
        rt.load_mod_script(
            "ability_observer",
            r"
            rw.state.last_ability_team = -1
            rw.state.ability_calls = 0
            rw.on_ability(function(_ctx, ev)
                rw.state.last_ability_team = ev.team
                rw.state.ability_calls = rw.state.ability_calls + 1
            end)
            ",
        )
        .expect("load ability observer");

        let mut sink = LuauModSink::new(rt, BTreeMap::new());

        // Spawn a Team 1 tank via step_with_hooks so sink knows its team, then cast ability AND
        // destroy it on the SAME tick -> `on_ability` MUST see `ev.team == 1` (NOT bogus TeamId(0))!
        let _ = world.step_with_hooks(
            &[SimCommand::SandboxSpawnUnit {
                team: TeamId(1),
                owner: Some(PlayerId(1)),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(16, 16),
                count: 1,
            }],
            Some(&mut sink),
        );
        let t1_tank = world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == TeamId(1))
            .expect("spawned team 1 tank")
            .id;

        let _ = world.step_with_hooks(
            &[
                SimCommand::Player {
                    player: PlayerId(1),
                    command: PlayerCommand::UseAbility {
                        units: vec![t1_tank],
                        ability: ab_id,
                        target_point: Some(Vec2Fx::from_ints(17, 16)),
                        target_unit: None,
                    },
                },
                SimCommand::SandboxDestroyUnit { unit: t1_tank },
            ],
            Some(&mut sink),
        );

        assert!(
            world.unit(t1_tank).is_none(),
            "team 1 caster must be destroyed on the same tick"
        );
        assert!(
            sink.hook_error_count() >= 1,
            "LuauModSink must record/log report.errors from throwing hooks"
        );
        assert!(
            sink.eval_bool(
                "ability_observer",
                "rw.state.ability_calls == 1 and rw.state.last_ability_team == 1"
            )
            .expect("eval ability team"),
            "same-tick dead Team 1 caster must report ev.team == 1, NEVER bogus TeamId(0)"
        );
    }

    #[test]
    fn w18_on_ability_dispatches_preexisting_same_tick_dead_caster_via_event_team() {
        use std::sync::Arc;

        use rw_sim::{MapData, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
        use rw_types::{AbilityId, MatchConfig, PlayerCommand, PlayerId};

        let map = MapData::flat_industrial(32, 32);
        let mut reg_val = default_cyberpunk_registry();
        let ab_id = reg_val.abilities.first().map_or(AbilityId(0), |a| a.id);
        if let Some(tank_proto) = reg_val.units.iter_mut().find(|u| u.id == unit_ids::TANK)
            && !tank_proto.abilities.contains(&ab_id)
        {
            tank_proto.abilities.push(ab_id);
        }
        let reg = Arc::new(reg_val);
        let cfg = MatchConfig::default_skirmish(18_008, "w18_preexisting_dead_caster");
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 18_008, 2, cfg);

        // Spawn Team 1 caster directly BEFORE LuauModSink is ever constructed (simulating
        // pre-existing starting units or loaded saves with zero prior sink events!).
        let preexisting_t1 = world
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(16, 16))
            .expect("spawn preexisting team 1 tank");

        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed: 18_008,
            ..LuauRuntimeConfig::default()
        })
        .expect("luau runtime");
        rt.load_mod_script(
            "w18_ability_observer",
            r"
            rw.state.calls = 0
            rw.state.team = -1
            rw.on_ability(function(_ctx, ev)
                rw.state.calls = rw.state.calls + 1
                rw.state.team = ev.team
            end)
            ",
        )
        .expect("load w18 observer");
        let mut sink = LuauModSink::new(rt, BTreeMap::new());

        // Cast ability AND destroy the pre-existing caster on the very first hooked tick!
        let _ = world.step_with_hooks(
            &[
                SimCommand::Player {
                    player: PlayerId(1),
                    command: PlayerCommand::UseAbility {
                        units: vec![preexisting_t1],
                        ability: ab_id,
                        target_point: Some(Vec2Fx::from_ints(17, 16)),
                        target_unit: None,
                    },
                },
                SimCommand::SandboxDestroyUnit {
                    unit: preexisting_t1,
                },
            ],
            Some(&mut sink),
        );

        assert!(world.unit(preexisting_t1).is_none());
        assert_eq!(sink.hook_error_count(), 0);
        assert!(
            sink.eval_bool(
                "w18_ability_observer",
                "rw.state.calls == 1 and rw.state.team == 1"
            )
            .expect("eval ability team"),
            "LuauModSink::on_ability must read event.caster_team directly without shadow caches"
        );
    }
}
