//! Live client-side [`rw_sim::ModEventSink`] bridging `rw-modding`'s sandboxed [`LuauRuntime`]
//! into `MatchRunner`'s `60 Hz` `SimWorld::step_with_hooks` execution loop via the shared
//! [`rw_net::mod_bridge::LuauModBridgeCore`].

use rw_modding::{
    LoadedModPack, LuauRuntime, LuauRuntimeConfig, ModProfilerStats, seed_game_mode_state,
};
use rw_net::mod_bridge::LuauModBridgeCore;
use rw_sim::events::{
    AbilityUsedEvent, DamageEvent, ProductionCompletedEvent, UnitCapturedEvent, UnitDeathEvent,
    UnitSpawnedEvent, WeaponFiredEvent,
};
use rw_sim::{ModEventSink, ModMutation as SimModMutation, SimWorldView};
use rw_types::Tick;

/// Match-scoped deterministic Luau mod runtime sink executing `mods/core/scripts/*.luau`
/// (and any loaded community mod scripts) on every `60 Hz` client simulation tick.
#[derive(Debug)]
pub struct ClientModSink {
    core: LuauModBridgeCore,
    tech_level_cap: u8,
    load_diagnostics: Vec<String>,
}

impl ClientModSink {
    /// Initializes a deterministic [`ClientModSink`] from a validated [`LoadedModPack`] and `seed`.
    ///
    /// # Errors
    /// Returns an error string if the sandboxed Luau VM or `"core"` mod scripts fail to initialize.
    pub fn from_mod_pack(pack: &LoadedModPack, seed: u64) -> Result<Self, String> {
        Self::from_mod_pack_with_game_mode(pack, seed, "standard_skirmish")
    }

    /// Initializes a deterministic [`ClientModSink`] from a validated [`LoadedModPack`], `seed`,
    /// and active game mode slug (`rw.state.mode_active`), isolating broken community mod scripts
    /// so `"core"` always loads cleanly.
    ///
    /// # Errors
    /// Returns an error string if the sandboxed Luau VM or `"core"` mod scripts fail to initialize.
    pub fn from_mod_pack_with_game_mode(
        pack: &LoadedModPack,
        seed: u64,
        game_mode: &str,
    ) -> Result<Self, String> {
        let mut runtime = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })
        .map_err(|err| err.to_string())?;
        let raw_diagnostics = runtime
            .load_mod_pack_isolated(pack)
            .map_err(|err| err.to_string())?;
        let mut load_diagnostics = Vec::with_capacity(raw_diagnostics.len());
        for diag in raw_diagnostics {
            let line = format!("mod '{}' script isolated: {}", diag.mod_id, diag.message);
            tracing::warn!(
                mod_id = %diag.mod_id,
                error = %diag.message,
                "isolated failing community mod script in ClientModSink"
            );
            load_diagnostics.push(line);
        }
        if let Err(err) = seed_game_mode_state(&mut runtime, game_mode) {
            tracing::warn!(
                game_mode,
                error = %err,
                "failed to seed rw.state.mode_active in ClientModSink"
            );
        }
        let tech_level_cap = rw_modding::GameModeProto::find(&pack.game_modes, game_mode)
            .map_or(4, |gm| gm.tech_level_cap.clamp(1, 4));
        Ok(Self {
            core: LuauModBridgeCore::new(
                runtime,
                pack.unit_ids_by_name.clone(),
                pack.weapon_ids_by_name.clone(),
                pack.ability_ids_by_name.clone(),
                "client",
            ),
            tech_level_cap,
            load_diagnostics,
        })
    }

    /// Non-fatal diagnostics from isolated community mod scripts encountered during initialization.
    #[must_use]
    pub fn load_diagnostics(&self) -> &[String] {
        &self.load_diagnostics
    }

    /// Maximum tech level (`1..=4`) declared by the active game mode preset (`RC1525`).
    #[must_use]
    pub const fn tech_level_cap(&self) -> u8 {
        self.tech_level_cap
    }

    /// Refreshes handle lookup tables without replacing hooks, globals or RNG state.
    pub(crate) fn bind_names(&mut self, pack: &LoadedModPack) {
        self.core.bind_names(pack);
    }

    /// Re-seeds `rw.state.mode_active` via canonical [`rw_modding::seed_game_mode_state`]
    /// (e.g. after a live Sandbox mod hot-reload).
    ///
    /// # Errors
    /// Returns an error string if the Luau VM fails to update `rw.state.mode_active`.
    pub fn reseed_game_mode(&mut self, game_mode: &str) -> Result<String, String> {
        self.core.reseed_game_mode(game_mode)
    }

    /// Returns the currently active `rw.state.mode_active` slug stored inside the Luau VM.
    #[must_use]
    pub fn game_mode_active(&self) -> Option<String> {
        self.core.game_mode_active()
    }

    /// Returns per-mod Luau execution profiler statistics for the `F3` overlay.
    #[must_use]
    pub fn profiler_stats(&self) -> Vec<(String, ModProfilerStats)> {
        self.core
            .profiler_stats()
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect()
    }
}

impl ModEventSink for ClientModSink {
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::adapters::{ModBridge, build_tactical_arena};
    use rw_modding::ModLoader;
    use rw_sim::SimWorld;
    use rw_types::{AbilityId, BiomeKind, MatchConfig, TeamId, UnitId};

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "rw_mod_sink_w17_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    struct DeadCasterAbilityProbe<'a> {
        inner: &'a mut ClientModSink,
        dead_caster: UnitId,
        caster_team: TeamId,
        observed_mutations: Vec<SimModMutation>,
    }

    impl ModEventSink for DeadCasterAbilityProbe<'_> {
        fn on_tick(
            &mut self,
            view: &SimWorldView<'_>,
            _tick: Tick,
            mutations: &mut Vec<SimModMutation>,
        ) {
            assert!(view.unit_team(self.dead_caster).is_none());
            let before = mutations.len();
            self.inner.on_ability(
                view,
                &AbilityUsedEvent {
                    parameters: rw_types::AbilityParameters::default(),
                    caster: self.dead_caster,
                    caster_team: self.caster_team,
                    ability: AbilityId(1),
                    target_point: None,
                    target_unit: None,
                },
                mutations,
            );
            self.observed_mutations = mutations[before..].to_vec();
        }
    }

    #[test]
    fn w17_game_mode_seeding_hook_error_resilience_and_dead_caster_safety() {
        // 1. Canonical `seed_game_mode_state` + `reseed_game_mode` normalization
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let bridge = ModBridge::load_from_dir(&mods_dir);
        let pack = bridge.mod_pack().expect("loaded core mod pack");
        let mut sink =
            ClientModSink::from_mod_pack_with_game_mode(pack, 1701, "core:STANDARD_SKIRMISH")
                .expect("core mod pack initializes ClientModSink");
        assert_eq!(
            sink.game_mode_active().as_deref(),
            Some("standard_skirmish")
        );
        let reseeded = sink
            .reseed_game_mode("core:INCOME_WARS")
            .expect("reseed_game_mode succeeds");
        assert_eq!(reseeded, "income_wars");
        assert_eq!(sink.game_mode_active().as_deref(), Some("income_wars"));

        // 2. Luau hook errors in a faulty mod never panic and log cleanly via `log_hook_errors`,
        //    AND `on_ability` with a same-tick-dead caster dispatches using `event.caster_team`
        //    (matching headless `.rwr` parity without fabricating `TeamId(0)`).
        let temp_root = unique_temp_dir("faulty_hook");
        let test_mod_dir = temp_root.join("w17_test_mod");
        fs::create_dir_all(test_mod_dir.join("scripts")).expect("create scripts dir");
        fs::write(
            test_mod_dir.join("mod.toml"),
            r#"
id = "w17_test_mod"
name = "W17 Test Mod"
version = "0.1.0"
author = "test"
description = "Unit test mod for hook error logging and dead-caster on_ability safety"
entry_luau = "scripts/main.luau"
"#,
        )
        .expect("write mod.toml");
        fs::write(
            test_mod_dir.join("scripts").join("main.luau"),
            r#"
rw.on_tick(1, function(ctx, ev)
    error("intentional_w17_tick_error")
end)
rw.on_ability(function(ctx, ev)
    ctx:give_credits(ev.team, 99999)
end)
"#,
        )
        .expect("write main.luau");

        let custom_pack = ModLoader::new()
            .load_directory(&temp_root)
            .expect("load temp test mod");
        let mut custom_sink =
            ClientModSink::from_mod_pack_with_game_mode(&custom_pack, 1702, "sandbox")
                .expect("initialize custom ClientModSink");
        assert_eq!(custom_sink.game_mode_active().as_deref(), Some("sandbox"));

        let arena =
            build_tactical_arena("sink_arena", "Sink Arena", BiomeKind::NeonRidge, 32, 32, 2);
        let cfg = MatchConfig::default_skirmish(1702, &arena.id);
        let reg = Arc::new(custom_pack.registry.clone());
        let mut world = SimWorld::with_world(arena.map, reg, 1702, 2, cfg);

        // `step_with_hooks` triggers `on_tick`, hitting the intentional Luau error without panicking!
        let _ = world.step_with_hooks(&[], Some(&mut custom_sink));
        assert!(
            !custom_sink.profiler_stats().is_empty(),
            "profiler must record hook invocation even when script throws"
        );

        // Same-tick-dead caster in `on_ability` MUST still dispatch using `event.caster_team`
        // (client <-> headless `.rwr` parity, never skipping and never fabricating TeamId(0))!
        let mut probe = DeadCasterAbilityProbe {
            inner: &mut custom_sink,
            dead_caster: UnitId::new(9_999, 99),
            caster_team: TeamId(0),
            observed_mutations: Vec::new(),
        };
        let _ = world.step_with_hooks(&[], Some(&mut probe));
        assert_eq!(
            probe.observed_mutations,
            vec![SimModMutation::GiveCredits {
                team: TeamId(0),
                delta: 99_999,
            }],
            "on_ability with same-tick-dead caster must dispatch using event.caster_team"
        );

        let mut probe_team2 = DeadCasterAbilityProbe {
            inner: &mut custom_sink,
            dead_caster: UnitId::new(9_998, 99),
            caster_team: TeamId(2),
            observed_mutations: Vec::new(),
        };
        let _ = world.step_with_hooks(&[], Some(&mut probe_team2));
        assert_eq!(
            probe_team2.observed_mutations,
            vec![SimModMutation::GiveCredits {
                team: TeamId(2),
                delta: 99_999,
            }],
            "on_ability with same-tick-dead caster must preserve exact non-zero event.caster_team"
        );

        let _ = fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn w18_on_ability_same_tick_dead_caster_parity() {
        let temp_root = unique_temp_dir("w18_dead_caster_parity");
        let test_mod_dir = temp_root.join("w18_ability_mod");
        fs::create_dir_all(test_mod_dir.join("scripts")).expect("create scripts dir");
        fs::write(
            test_mod_dir.join("mod.toml"),
            r#"
id = "w18_ability_mod"
name = "W18 Dead Caster Ability Parity"
version = "0.1.0"
author = "test"
description = "Verifies ClientModSink::on_ability dispatches same-tick-dead casters using event.caster_team"
entry_luau = "scripts/main.luau"
"#,
        )
        .expect("write mod.toml");
        fs::write(
            test_mod_dir.join("scripts").join("main.luau"),
            r"
rw.on_ability(function(ctx, ev)
    ctx:give_credits(ev.team, 777)
end)
",
        )
        .expect("write main.luau");

        let pack = ModLoader::new()
            .load_directory(&temp_root)
            .expect("load temp ability mod");
        let mut sink =
            ClientModSink::from_mod_pack_with_game_mode(&pack, 1808, "standard_skirmish")
                .expect("init ClientModSink");

        let arena = build_tactical_arena("w18_mod", "W18 Mod", BiomeKind::NeonRidge, 32, 32, 2);
        let cfg = MatchConfig::default_skirmish(1808, &arena.id);
        let reg = Arc::new(pack.registry.clone());
        let mut world = SimWorld::with_world(arena.map, reg, 1808, 2, cfg);

        // Despawned/dead caster on TeamId(1) must still fire `rw.on_ability` with exact `TeamId(1)`!
        let mut probe = DeadCasterAbilityProbe {
            inner: &mut sink,
            dead_caster: UnitId::new(42_424, 7),
            caster_team: TeamId(1),
            observed_mutations: Vec::new(),
        };
        let _ = world.step_with_hooks(&[], Some(&mut probe));
        assert_eq!(
            probe.observed_mutations,
            vec![SimModMutation::GiveCredits {
                team: TeamId(1),
                delta: 777,
            }],
            "same-tick-dead caster must dispatch on_ability with exact event.caster_team"
        );

        let _ = fs::remove_dir_all(&temp_root);
    }
}
