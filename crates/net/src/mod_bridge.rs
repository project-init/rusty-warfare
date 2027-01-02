//! Shared canonical [`rw_sim::ModEventSink`] and [`rw_modding::SimModBridge`] adapter
//! bridging `rw-modding`'s sandboxed [`LuauRuntime`] to `rw-sim`'s `SimWorldView`.
//!
//! Used by `rw-net` (replay verification), `rw-headless` (MCP/CLI), and `rw-client` (desktop)
//! so every Luau query, hook dispatch, and mutation translation has a single source of truth.

use std::collections::BTreeMap;

use rw_modding::{
    AbilityEvent, BuildCompleteEvent, CaptureEvent, DamageEvent as ModDamageEvent, DeathEvent,
    FireEvent, HookError, LoadedModPack, LuauRuntime, MatchStartEvent, ModError,
    ModMutation as LuauModMutation, ModProfilerStats,
    NotificationSeverity as ModNotificationSeverity, SimModBridge, SpawnEvent, UnitFilter,
    seed_game_mode_state,
};
use rw_sim::events::{
    AbilityUsedEvent, DamageEvent, ProductionCompletedEvent, UnitCapturedEvent, UnitDeathEvent,
    UnitSpawnedEvent, WeaponFiredEvent,
};
use rw_sim::{ModEventSink, ModMutation as SimModMutation, SimWorldView};
use rw_types::{
    AbilityId, Fixed, PlayerId, TeamId, TerrainKind, Tick, UnitId, UnitTypeId, Vec2Fx, WeaponId,
};

/// Read-only adapter exposing [`SimWorldView`] to `rw_modding::LuauRuntime` via [`SimModBridge`].
#[derive(Debug)]
pub struct SimWorldViewBridge<'a> {
    /// Live read-only simulation world view.
    pub view: &'a SimWorldView<'a>,
    /// Optional unit code-name map from the loaded mod pack.
    pub unit_ids_by_name: Option<&'a BTreeMap<String, UnitTypeId>>,
    /// Optional weapon code-name map from the loaded mod pack.
    pub weapon_ids_by_name: Option<&'a BTreeMap<String, WeaponId>>,
    /// Optional ability code-name map from the loaded mod pack.
    pub ability_ids_by_name: Option<&'a BTreeMap<String, AbilityId>>,
}

impl SimModBridge for SimWorldViewBridge<'_> {
    fn current_tick(&self) -> Tick {
        self.view.tick()
    }

    fn active_players(&self) -> Option<Vec<PlayerId>> {
        Some(self.view.active_players())
    }

    fn units_in_radius(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        filter: Option<UnitFilter>,
    ) -> Vec<UnitId> {
        let mut ids = self.view.units_in_radius(center, radius);
        if let Some(f) = filter {
            ids.retain(|&id| {
                let team = self.view.unit_team(id);
                let vitals = self.view.unit_vitals(id);
                if let Some(req_team) = f.team
                    && team != Some(req_team)
                {
                    return false;
                }
                if let Some(ex_team) = f.exclude_team
                    && team == Some(ex_team)
                {
                    return false;
                }
                if let Some(req_domain) = f.domain
                    && self.view.unit_move_domain(id) != Some(req_domain)
                {
                    return false;
                }
                if let Some(req_type) = f.unit_type
                    && self.view.unit_type(id) != Some(req_type)
                {
                    return false;
                }
                if let Some(min_hp) = f.min_hp
                    && vitals.is_none_or(|(hp, _, _, _)| hp < min_hp)
                {
                    return false;
                }
                if let Some(max_hp) = f.max_hp
                    && vitals.is_none_or(|(hp, _, _, _)| hp > max_hp)
                {
                    return false;
                }
                true
            });
        }
        ids
    }

    fn unit_hp(&self, unit: UnitId) -> Option<i32> {
        self.view.unit_vitals(unit).map(|(hp, _, _, _)| hp)
    }

    fn unit_max_hp(&self, unit: UnitId) -> Option<i32> {
        self.view.unit_vitals(unit).map(|(_, max_hp, _, _)| max_hp)
    }

    fn unit_shield(&self, unit: UnitId) -> Option<i32> {
        self.view.unit_vitals(unit).map(|(_, _, shield, _)| shield)
    }

    fn unit_team(&self, unit: UnitId) -> Option<TeamId> {
        self.view.unit_team(unit)
    }

    fn unit_position(&self, unit: UnitId) -> Option<Vec2Fx> {
        self.view.unit_pos(unit)
    }

    fn unit_type(&self, unit: UnitId) -> Option<UnitTypeId> {
        self.view.unit_type(unit)
    }

    fn team_credits(&self, team: TeamId) -> i32 {
        self.view.team_credits(team)
    }

    fn resolve_unit_type(&self, code_name: &str) -> Option<UnitTypeId> {
        self.view.resolve_unit_type(code_name).or_else(|| {
            self.unit_ids_by_name
                .and_then(|m| m.get(code_name).copied())
        })
    }

    fn resolve_weapon(&self, code_name: &str) -> Option<WeaponId> {
        self.view.resolve_weapon(code_name).or_else(|| {
            self.weapon_ids_by_name
                .and_then(|m| m.get(code_name).copied())
        })
    }

    fn resolve_ability(&self, code_name: &str) -> Option<AbilityId> {
        self.view.resolve_ability(code_name).or_else(|| {
            self.ability_ids_by_name
                .and_then(|m| m.get(code_name).copied())
        })
    }

    fn unit_code_name(&self, unit: UnitId) -> Option<String> {
        self.view.unit_code_name(unit).map(str::to_owned)
    }

    fn unit_is_submerged(&self, unit: UnitId) -> Option<bool> {
        self.view.unit_is_submerged(unit)
    }

    fn uses_hq_victory(&self) -> Option<bool> {
        Some(self.view.uses_hq_victory())
    }

    fn map_size(&self) -> (u32, u32) {
        self.view.map_size()
    }

    fn terrain_at(&self, pos: Vec2Fx) -> Option<String> {
        self.view.terrain_at(pos).map(terrain_kind_slug)
    }
}

/// Canonical snake-case terrain identifier exposed to Luau scripts.
#[must_use]
pub fn terrain_kind_slug(kind: TerrainKind) -> String {
    String::from(match kind {
        TerrainKind::IndustrialFloor => "industrial_floor",
        TerrainKind::AshSand => "ash_sand",
        TerrainKind::DeepWater => "deep_water",
        TerrainKind::ShallowWater => "shallow_water",
        TerrainKind::MegastructureCliff => "megastructure_cliff",
        TerrainKind::MoltenSlag => "molten_slag",
        TerrainKind::AcidSwamp => "acid_swamp",
        TerrainKind::Bridge => "bridge",
        TerrainKind::ResourceNode => "resource_node",
    })
}

/// Translates Luau mod hook outputs into deterministic [`SimModMutation`] values.
pub fn extend_sim_mutations(
    out: &mut Vec<SimModMutation>,
    incoming: Vec<LuauModMutation>,
    player_credits: Vec<(PlayerId, i32)>,
) {
    for (player, delta) in player_credits {
        out.push(SimModMutation::GivePlayerCredits { player, delta });
    }
    for m in incoming {
        let converted = match m {
            LuauModMutation::AddShield { unit, amount } => SimModMutation::AddShield {
                target: unit,
                amount,
            },
            LuauModMutation::SetShield { unit, amount } => SimModMutation::SetShield {
                target: unit,
                amount,
            },
            LuauModMutation::HealUnit { unit, amount } => SimModMutation::HealUnit {
                target: unit,
                amount,
            },
            LuauModMutation::DestroyUnit { unit } => SimModMutation::DestroyUnit { target: unit },
            LuauModMutation::SpawnUnit {
                unit_type,
                team,
                position,
            } => SimModMutation::SpawnUnit {
                team,
                unit_type,
                pos: position,
            },
            LuauModMutation::DealDamage {
                target,
                amount,
                source,
                shield_pierce,
            } => SimModMutation::DealDamage {
                target,
                amount,
                shield_pierce_pct: if shield_pierce { 100 } else { 0 },
                source,
            },
            LuauModMutation::GiveCredits { team, amount } => SimModMutation::GiveCredits {
                team,
                delta: amount,
            },
            LuauModMutation::SetWinner { team } => SimModMutation::SetWinner { team },
            LuauModMutation::SetDraw => SimModMutation::SetDraw,
            LuauModMutation::EmitNotification {
                team,
                title,
                message,
                severity,
            } => SimModMutation::EmitNotification {
                team,
                title,
                message,
                severity: match severity {
                    ModNotificationSeverity::Info => 0,
                    ModNotificationSeverity::Warning => 1,
                    ModNotificationSeverity::Alert => 2,
                    ModNotificationSeverity::Critical => 3,
                },
            },
        };
        out.push(converted);
    }
}

#[derive(Debug)]
struct ModNameTables {
    units: BTreeMap<String, UnitTypeId>,
    weapons: BTreeMap<String, WeaponId>,
    abilities: BTreeMap<String, AbilityId>,
}

impl ModNameTables {
    const fn view_bridge<'a>(&'a self, view: &'a SimWorldView<'a>) -> SimWorldViewBridge<'a> {
        SimWorldViewBridge {
            view,
            unit_ids_by_name: Some(&self.units),
            weapon_ids_by_name: Some(&self.weapons),
            ability_ids_by_name: Some(&self.abilities),
        }
    }
}

/// Reusable [`ModEventSink`] implementation driving a [`LuauRuntime`] across desktop, headless,
/// and replay verification without duplicating hook dispatch or mutation translation.
#[derive(Debug)]
pub struct LuauModBridgeCore {
    runtime: LuauRuntime,
    names: ModNameTables,
    hook_error_count: u64,
    log_context: &'static str,
}

impl LuauModBridgeCore {
    /// Constructs a bridge around an initialized [`LuauRuntime`] and optional lookup tables.
    #[must_use]
    pub const fn new(
        runtime: LuauRuntime,
        unit_ids_by_name: BTreeMap<String, UnitTypeId>,
        weapon_ids_by_name: BTreeMap<String, WeaponId>,
        ability_ids_by_name: BTreeMap<String, AbilityId>,
        log_context: &'static str,
    ) -> Self {
        Self {
            runtime,
            names: ModNameTables {
                units: unit_ids_by_name,
                weapons: weapon_ids_by_name,
                abilities: ability_ids_by_name,
            },
            hook_error_count: 0,
            log_context,
        }
    }

    /// Refreshes handle lookup tables without replacing live hooks, globals, or RNG state.
    pub fn bind_names(&mut self, pack: &LoadedModPack) {
        self.runtime.bind_mod_pack_names(pack);
        self.names.units.clone_from(&pack.unit_ids_by_name);
        self.names.weapons.clone_from(&pack.weapon_ids_by_name);
        self.names.abilities.clone_from(&pack.ability_ids_by_name);
    }

    /// Re-seeds `rw.state.mode_active` via [`seed_game_mode_state`].
    ///
    /// # Errors
    /// Returns an error string if the Luau VM fails to update `rw.state.mode_active`.
    pub fn reseed_game_mode(&mut self, game_mode: &str) -> Result<String, String> {
        seed_game_mode_state(&mut self.runtime, game_mode).map_err(|err| err.to_string())
    }

    /// Returns the currently active `rw.state.mode_active` slug stored inside the Luau VM.
    #[must_use]
    pub fn game_mode_active(&self) -> Option<String> {
        self.runtime.game_mode_active()
    }

    /// Returns per-mod profiler stats captured by the embedded [`LuauRuntime`].
    #[must_use]
    pub fn profiler_stats(&self) -> &BTreeMap<String, ModProfilerStats> {
        self.runtime.profiler_stats()
    }

    /// Returns current Luau VM heap usage in bytes.
    #[must_use]
    pub fn memory_used_bytes(&self) -> usize {
        self.runtime.memory_used_bytes()
    }

    /// Returns total Luau hook errors logged by this bridge.
    #[must_use]
    pub const fn hook_error_count(&self) -> u64 {
        self.hook_error_count
    }

    /// Evaluates a read-only Luau boolean expression against `mod_id`'s isolated runtime state.
    ///
    /// # Errors
    /// Returns [`ModError`] if the expression fails to compile or execute.
    pub fn eval_bool(&mut self, mod_id: &str, expr: &str) -> Result<bool, ModError> {
        self.runtime.eval_bool(mod_id, expr)
    }

    fn record_and_log_errors(&mut self, tick: Tick, errors: &[HookError]) {
        for err in errors {
            self.hook_error_count = self.hook_error_count.saturating_add(1);
            tracing::warn!(
                tick = tick.0,
                context = self.log_context,
                mod_id = %err.mod_id,
                hook = err.hook_name,
                error = %err.error,
                "Luau mod hook execution error"
            );
        }
    }
}

impl ModEventSink for LuauModBridgeCore {
    fn on_match_start(
        &mut self,
        view: &SimWorldView<'_>,
        map_width: u32,
        map_height: u32,
        team_count: u8,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_match_start(
            &bridge,
            MatchStartEvent {
                tick: view.tick(),
                map_width,
                map_height,
                team_count,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_spawn(
        &mut self,
        view: &SimWorldView<'_>,
        event: &UnitSpawnedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_spawn(
            &bridge,
            SpawnEvent {
                unit: event.unit,
                unit_type: event.unit_type,
                team: event.team,
                position: event.pos,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_build_complete(
        &mut self,
        view: &SimWorldView<'_>,
        event: &ProductionCompletedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_build_complete(
            &bridge,
            BuildCompleteEvent {
                unit: event.unit,
                unit_type: event.unit_type,
                team: event.team,
                builder: event.builder,
                position: event.pos,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_death(
        &mut self,
        view: &SimWorldView<'_>,
        event: &UnitDeathEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_death(
            &bridge,
            DeathEvent {
                unit: event.unit,
                unit_type: event.unit_type,
                team: event.team,
                killer: event.killer,
                position: event.pos,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_damage(
        &mut self,
        view: &SimWorldView<'_>,
        event: &DamageEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_damage(
            &bridge,
            ModDamageEvent {
                target: event.target,
                attacker: event.attacker,
                amount: event.shield_damage.saturating_add(event.hull_damage),
                weapon: event.weapon,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_fire(
        &mut self,
        view: &SimWorldView<'_>,
        event: &WeaponFiredEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_fire(
            &bridge,
            FireEvent {
                kind: event.kind,
                unit: event.shooter,
                weapon: event.weapon,
                target_unit: event.target_unit,
                target_point: event.target_pos,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_ability(
        &mut self,
        view: &SimWorldView<'_>,
        event: &AbilityUsedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_ability(
            &bridge,
            AbilityEvent {
                parameters: event.parameters,
                caster: event.caster,
                team: event.caster_team,
                ability: event.ability,
                target_point: event.target_point,
                target_unit: event.target_unit,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_capture(
        &mut self,
        view: &SimWorldView<'_>,
        event: &UnitCapturedEvent,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_capture(
            &bridge,
            CaptureEvent {
                unit: event.unit,
                previous_team: event.previous_team,
                new_team: event.new_team,
                position: event.pos,
            },
        );
        self.record_and_log_errors(view.tick(), &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn on_tick(
        &mut self,
        view: &SimWorldView<'_>,
        tick: Tick,
        mutations: &mut Vec<SimModMutation>,
    ) {
        let bridge = self.names.view_bridge(view);
        let report = self.runtime.dispatch_tick(&bridge, tick);
        self.record_and_log_errors(tick, &report.errors);
        extend_sim_mutations(mutations, report.mutations, report.player_credits);
    }

    fn mod_state_hash(&self) -> [u8; 32] {
        self.runtime.mod_state_hash()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
    use rw_types::MatchConfig;

    use super::*;

    #[test]
    fn terrain_kind_slug_covers_all_variants() {
        assert_eq!(
            terrain_kind_slug(TerrainKind::IndustrialFloor),
            "industrial_floor"
        );
        assert_eq!(terrain_kind_slug(TerrainKind::AshSand), "ash_sand");
        assert_eq!(terrain_kind_slug(TerrainKind::DeepWater), "deep_water");
        assert_eq!(
            terrain_kind_slug(TerrainKind::ShallowWater),
            "shallow_water"
        );
        assert_eq!(
            terrain_kind_slug(TerrainKind::MegastructureCliff),
            "megastructure_cliff"
        );
        assert_eq!(terrain_kind_slug(TerrainKind::MoltenSlag), "molten_slag");
        assert_eq!(terrain_kind_slug(TerrainKind::AcidSwamp), "acid_swamp");
        assert_eq!(terrain_kind_slug(TerrainKind::Bridge), "bridge");
        assert_eq!(
            terrain_kind_slug(TerrainKind::ResourceNode),
            "resource_node"
        );
    }

    #[test]
    fn extend_sim_mutations_translates_player_credits_and_all_mutations() {
        let mut out = Vec::new();
        let unit = UnitId::new(0, 1);
        let pos = Vec2Fx::from_ints(4, 5);
        extend_sim_mutations(
            &mut out,
            vec![
                LuauModMutation::AddShield { unit, amount: 25 },
                LuauModMutation::SetShield { unit, amount: 50 },
                LuauModMutation::HealUnit { unit, amount: 10 },
                LuauModMutation::DestroyUnit { unit },
                LuauModMutation::SpawnUnit {
                    unit_type: UnitTypeId(1),
                    team: TeamId(0),
                    position: pos,
                },
                LuauModMutation::DealDamage {
                    target: unit,
                    amount: 42,
                    source: None,
                    shield_pierce: true,
                },
                LuauModMutation::GiveCredits {
                    team: TeamId(1),
                    amount: 300,
                },
                LuauModMutation::SetWinner { team: TeamId(0) },
                LuauModMutation::SetDraw,
                LuauModMutation::EmitNotification {
                    team: Some(TeamId(0)),
                    title: String::from("T"),
                    message: String::from("M"),
                    severity: ModNotificationSeverity::Critical,
                },
            ],
            vec![(PlayerId(1), 150)],
        );
        assert_eq!(out.len(), 11);
        assert!(matches!(
            out[0],
            SimModMutation::GivePlayerCredits {
                player: PlayerId(1),
                delta: 150
            }
        ));
        assert!(matches!(
            out[6],
            SimModMutation::DealDamage {
                amount: 42,
                shield_pierce_pct: 100,
                ..
            }
        ));
        assert!(matches!(
            out[10],
            SimModMutation::EmitNotification { severity: 3, .. }
        ));
    }

    #[test]
    fn view_bridge_prefers_live_swapped_registry_over_stale_cached_names() {
        struct ProbeSink {
            stale_units: BTreeMap<String, UnitTypeId>,
            resolved: Option<UnitTypeId>,
        }
        impl ModEventSink for ProbeSink {
            fn on_tick(
                &mut self,
                view: &SimWorldView<'_>,
                _tick: Tick,
                _mutations: &mut Vec<SimModMutation>,
            ) {
                let bridge = SimWorldViewBridge {
                    view,
                    unit_ids_by_name: Some(&self.stale_units),
                    weapon_ids_by_name: None,
                    ability_ids_by_name: None,
                };
                self.resolved = bridge.resolve_unit_type("swapped_sentinel");
            }
        }

        let base_reg = default_cyberpunk_registry();
        let map = MapData::flat_industrial(32, 32);
        let config = MatchConfig::default_skirmish(77, "bridge_test");
        let mut world =
            SimWorld::with_world(map, Arc::new(base_reg.clone()), config.seed, 2, config);

        let mut swapped = base_reg;
        let custom_id = UnitTypeId(999);
        let mut proto = swapped.units[0].clone();
        proto.id = custom_id;
        proto.code_name = String::from("swapped_sentinel");
        swapped.units.push(proto);
        world.swap_registry(Arc::new(swapped));

        let mut stale_units = BTreeMap::new();
        stale_units.insert(String::from("swapped_sentinel"), UnitTypeId(1));

        let mut probe = ProbeSink {
            stale_units,
            resolved: None,
        };
        world.step_with_hooks(&[], Some(&mut probe));
        assert_eq!(
            probe.resolved,
            Some(custom_id),
            "live swapped SimWorldView registry must take precedence over stale cached name map"
        );
    }
}
