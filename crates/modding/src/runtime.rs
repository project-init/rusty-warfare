//! Stage 2 sandboxed deterministic Luau runtime (`LuauRuntime`).
//!
//! Executes mod gameplay scripts inside a hardened Luau VM with:
//! - Stripped unsafe/non-deterministic globals (`os`, `io`, `debug`, `package`, `dofile`,
//!   `loadfile`, `collectgarbage`, `math.random`, `math.randomseed`, `tick`, `clock`).
//! - Seeded deterministic `ChaCha8Rng` (`rw.rng_next_u32()`, `rw.rng_range(min, max)`).
//! - Deterministic sorted iteration (`rw.sorted_pairs(tbl)`).
//! - Hard memory allocation cap (`set_memory_limit`, default `16 MiB`).
//! - Hard instruction budget kill-switch (`set_interrupt`, default `50,000`).
//! - Event bus (`rw.on_spawn`, `rw.on_death`, `rw.on_damage`, `rw.on_fire`,
//!   `rw.on_ability`, `rw.on_capture`, `rw.on_build_complete`, `rw.on_match_start`,
//!   `rw.on_tick`, `rw.on_mode_payout`) backed by [`SimModBridge`]
//!   and atomic per-hook [`ModMutation`] buffering.
//! - Per-mod profiler telemetry ([`ModProfilerStats`]) and canonical lockstep
//!   BLAKE3 state hashing ([`LuauRuntime::mod_state_hash`]).

use core::cell::{Cell, OnceCell, RefCell};
use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::time::Instant;

use mlua::{Function, Lua, RegistryKey, Table, UserData, UserDataMethods, Value};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rw_types::{
    AbilityId, Fixed, MoveDomain, PlayerId, TeamId, Tick, UnitId, UnitTypeId, Vec2Fx, WeaponId,
};
use serde::{Deserialize, Serialize};

use crate::error::ModError;
use crate::loader::{LoadedModPack, ModDiagnostic};
use crate::sandbox::{
    InterruptGuard, LuauRuntimeConfig, build_protected_globals, collect_canonical_cfunc_names,
    create_isolated_env, create_sandboxed_lua, hash_runtime_state_and_mod_envs,
    prepare_runtime_source, prepare_sandboxed_source, translate_lua_error,
};
use crate::schema::{GameModeProto, ModeSchedule, f64_to_fixed, parse_move_domain};
use crate::transaction::{UndoLog, install_runtime_guards};

/// Hard per-hook mutation count cap preventing host Rust heap OOM.
pub const MAX_MUTATIONS_PER_HOOK: usize = 512;

/// Hard per-hook mutation payload byte cap (`64 KiB`) preventing Rust heap string OOM.
pub const MAX_MUTATION_BYTES_PER_HOOK: usize = 64 * 1024;

/// Hard per-dispatch mutation count cap across all hooks in a single event dispatch.
pub const MAX_MUTATIONS_PER_DISPATCH: usize = 4_096;

/// Hard per-dispatch mutation payload byte cap (`512 KiB`) across a single event dispatch.
pub const MAX_MUTATION_BYTES_PER_DISPATCH: usize = 512 * 1024;

/// Maximum UTF-8 byte length of a mod-emitted notification title.
pub const MAX_NOTIFICATION_TITLE_BYTES: usize = 128;

/// Maximum UTF-8 byte length of a mod-emitted notification message body.
pub const MAX_NOTIFICATION_MESSAGE_BYTES: usize = 1_024;

/// Maximum hooks a single mod may register across all event buses during script load.
pub const MAX_HOOKS_PER_MOD: usize = 64;

/// Maximum total hooks across all loaded mods.
pub const MAX_TOTAL_HOOKS: usize = 512;

/// Base Rust-heap accounting footprint per buffered [`ModMutation`].
const MUTATION_BASE_FOOTPRINT_BYTES: usize = 64;

/// Filter criteria for `ctx:units_in_radius(x, y, radius, filter?)`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct UnitFilter {
    /// Include only units belonging to this team.
    pub team: Option<TeamId>,
    /// Exclude units belonging to this team.
    pub exclude_team: Option<TeamId>,
    /// Include only units matching this movement domain.
    pub domain: Option<MoveDomain>,
    /// Include only units of this prototype ID.
    pub unit_type: Option<UnitTypeId>,
    /// Minimum current HP (inclusive).
    pub min_hp: Option<i32>,
    /// Maximum current HP (inclusive).
    pub max_hp: Option<i32>,
}

/// Severity level for mod-emitted tactical HUD notifications.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum NotificationSeverity {
    /// Informational telemetry message.
    #[default]
    Info,
    /// Tactical warning (amber).
    Warning,
    /// High-priority combat alert (magenta).
    Alert,
    /// Critical danger alert (red).
    Critical,
}

/// Deterministic simulation mutation buffered by a Luau hook for `rw-sim` to apply.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ModMutation {
    /// Grant shield points to a live unit.
    AddShield {
        /// Target unit handle.
        unit: UnitId,
        /// Shield points to add (clamped by sim).
        amount: i32,
    },
    /// Spawn a new unit at a world position.
    SpawnUnit {
        /// Unit prototype ID to spawn.
        unit_type: UnitTypeId,
        /// Owning team.
        team: TeamId,
        /// World-space spawn position (`Q16.16`).
        position: Vec2Fx,
    },
    /// Deal deterministic damage to a unit.
    DealDamage {
        /// Victim unit handle.
        target: UnitId,
        /// Damage amount (`> 0`).
        amount: i32,
        /// Optional attacking unit handle.
        source: Option<UnitId>,
        /// If `true`, bypasses energy shields.
        shield_pierce: bool,
    },
    /// Grant (or deduct) team credits.
    GiveCredits {
        /// Target team.
        team: TeamId,
        /// Signed credit delta.
        amount: i32,
    },
    /// Emit a HUD notification banner.
    EmitNotification {
        /// Optional target team (`None` broadcasts to all teams).
        team: Option<TeamId>,
        /// Short notification title.
        title: String,
        /// Notification message body.
        message: String,
        /// HUD accent severity.
        severity: NotificationSeverity,
    },
    /// Heal a live unit's hit points (clamped to `max_hp`).
    HealUnit {
        /// Target unit handle.
        unit: UnitId,
        /// Positive HP amount to restore.
        amount: i32,
    },
    /// Immediately destroy a live unit.
    DestroyUnit {
        /// Target unit handle.
        unit: UnitId,
    },
    /// Set a live unit's current shield points (clamped to `[0, max_shield]`).
    SetShield {
        /// Target unit handle.
        unit: UnitId,
        /// Desired shield points.
        amount: i32,
    },
    /// Declare an authoritative match winner from a custom game mode script.
    SetWinner {
        /// Winning team identifier.
        team: TeamId,
    },
    /// Declare the match an authoritative draw from a custom game mode script.
    SetDraw,
}

/// Read-only simulation bridge exposed to Luau hooks via `HookContext`.
pub trait SimModBridge {
    /// Current deterministic `60 Hz` simulation tick.
    fn current_tick(&self) -> Tick;

    /// Returns unit handles within `radius` of `center` matching optional `filter`,
    /// sorted deterministically (e.g. by `UnitId`).
    fn units_in_radius(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        filter: Option<UnitFilter>,
    ) -> Vec<UnitId>;

    /// Returns a live unit's current HP, or `None` if dead/invalid.
    fn unit_hp(&self, unit: UnitId) -> Option<i32>;

    /// Returns a live unit's maximum HP, or `None` if dead/invalid.
    fn unit_max_hp(&self, unit: UnitId) -> Option<i32> {
        let _ = unit;
        None
    }

    /// Returns a live unit's current shield points, or `None` if dead/invalid.
    fn unit_shield(&self, unit: UnitId) -> Option<i32> {
        let _ = unit;
        None
    }

    /// Returns a live unit's owning team, or `None` if dead/invalid.
    fn unit_team(&self, unit: UnitId) -> Option<TeamId> {
        let _ = unit;
        None
    }

    /// Returns a live unit's world position, or `None` if dead/invalid.
    fn unit_position(&self, unit: UnitId) -> Option<Vec2Fx> {
        let _ = unit;
        None
    }

    /// Returns a live unit's prototype type ID, or `None` if dead/invalid.
    fn unit_type(&self, unit: UnitId) -> Option<UnitTypeId> {
        let _ = unit;
        None
    }

    /// Returns whether a live unit is currently submerged underwater, or `None` if dead/invalid.
    fn unit_is_submerged(&self, unit: UnitId) -> Option<bool> {
        let _ = unit;
        None
    }

    /// Returns a team's current credit balance.
    fn team_credits(&self, team: TeamId) -> i32;

    /// Current eligible, independently funded players, excluding observers and
    /// eliminated or surrendered slots. Return `Some(vec![])` if none qualify.
    /// Hosts with only a shared treasury per team may leave this as `None`.
    /// Player-aware hosts must apply [`DispatchReport::player_credits`].
    fn active_players(&self) -> Option<Vec<PlayerId>> {
        None
    }

    /// Resolves a unit `code_name` (e.g. `"core:heavy_tank"`) to its baked [`UnitTypeId`].
    fn resolve_unit_type(&self, code_name: &str) -> Option<UnitTypeId> {
        let _ = code_name;
        None
    }

    /// Resolves a weapon `code_name` (e.g. `"core:plasma_cannon"`) to its baked [`WeaponId`].
    fn resolve_weapon(&self, code_name: &str) -> Option<WeaponId> {
        let _ = code_name;
        None
    }

    /// Resolves an ability `code_name` (e.g. `"core:emp_pulse"`) to its baked [`AbilityId`].
    fn resolve_ability(&self, code_name: &str) -> Option<AbilityId> {
        let _ = code_name;
        None
    }

    /// Returns the canonical `code_name` of a live unit's prototype (e.g. `"core:command_center"`).
    fn unit_code_name(&self, unit: UnitId) -> Option<String> {
        let _ = unit;
        None
    }

    /// Resolved victory condition, if a match is attached to this bridge.
    fn uses_hq_victory(&self) -> Option<bool> {
        None
    }

    /// Returns the map grid dimensions `(width, height)` in tiles.
    fn map_size(&self) -> (u32, u32) {
        (0, 0)
    }

    /// Returns the terrain kind name at world coordinate `pos` (e.g. `"plain"`, `"deep_water"`).
    fn terrain_at(&self, pos: Vec2Fx) -> Option<String> {
        let _ = pos;
        None
    }
}

/// Event payload delivered to `rw.on_spawn` callbacks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SpawnEvent {
    /// Spawned unit handle.
    pub unit: UnitId,
    /// Spawned unit prototype ID.
    pub unit_type: UnitTypeId,
    /// Owning team.
    pub team: TeamId,
    /// World spawn coordinates.
    pub position: Vec2Fx,
}

/// Event payload delivered to `rw.on_death` callbacks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DeathEvent {
    /// Destroyed unit handle.
    pub unit: UnitId,
    /// Destroyed unit prototype ID.
    pub unit_type: UnitTypeId,
    /// Owning team of destroyed unit.
    pub team: TeamId,
    /// Optional killer unit handle.
    pub killer: Option<UnitId>,
    /// World position of death.
    pub position: Vec2Fx,
}

/// Event payload delivered to `rw.on_damage` callbacks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct DamageEvent {
    /// Damaged unit handle.
    pub target: UnitId,
    /// Optional attacking unit handle.
    pub attacker: Option<UnitId>,
    /// Raw damage dealt.
    pub amount: i32,
    /// Optional weapon prototype ID.
    pub weapon: Option<WeaponId>,
}

/// Event payload delivered to `rw.on_fire` callbacks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FireEvent {
    /// Projectile class captured by the simulation on release.
    pub kind: rw_types::ProjectileKind,
    /// Firing unit handle.
    pub unit: UnitId,
    /// Fired weapon prototype ID.
    pub weapon: WeaponId,
    /// Optional targeted unit handle.
    pub target_unit: Option<UnitId>,
    /// World aim/impact coordinate.
    pub target_point: Vec2Fx,
}

/// Event payload delivered to `rw.on_ability` callbacks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AbilityEvent {
    /// Effective parameters captured at cast time.
    pub parameters: rw_types::AbilityParameters,
    /// Casting unit handle.
    pub caster: UnitId,
    /// Caster team.
    pub team: TeamId,
    /// Activated ability prototype ID.
    pub ability: AbilityId,
    /// Optional world target coordinate.
    pub target_point: Option<Vec2Fx>,
    /// Optional target unit handle.
    pub target_unit: Option<UnitId>,
}

/// Event payload delivered to `rw.on_capture` callbacks.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CaptureEvent {
    /// Captured structure/unit handle.
    pub unit: UnitId,
    /// Previous owning team.
    pub previous_team: TeamId,
    /// New owning team.
    pub new_team: TeamId,
    /// World position of captured entity.
    pub position: Vec2Fx,
}

/// Event payload delivered to `rw.on_build_complete` callbacks when construction finishes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct BuildCompleteEvent {
    /// Completed structure or produced unit handle.
    pub unit: UnitId,
    /// Prototype ID of the completed unit or structure.
    pub unit_type: UnitTypeId,
    /// Owning team.
    pub team: TeamId,
    /// Optional builder or factory handle that completed construction.
    pub builder: Option<UnitId>,
    /// World position of the completed entity.
    pub position: Vec2Fx,
}

/// Event payload delivered to `rw.on_match_start` callbacks on initial match startup.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MatchStartEvent {
    /// Initial match tick (usually `0`).
    pub tick: Tick,
    /// Map width in tiles.
    pub map_width: u32,
    /// Map height in tiles.
    pub map_height: u32,
    /// Number of active teams in the match.
    pub team_count: u8,
}

/// Per-mod CPU timing and fault telemetry displayed in the Sandbox/Debug HUD.
///
/// Wall-clock timings are purely observational HUD metrics and are NEVER included
/// in [`LuauRuntime::mod_state_hash`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModProfilerStats {
    /// Cumulative execution time across all hook calls in microseconds.
    pub total_us: u64,
    /// Execution time accumulated during the current/last tick in microseconds.
    pub last_tick_us: u64,
    /// Peak single hook call duration in microseconds.
    pub peak_us: u64,
    /// Total number of hook invocations executed.
    pub hook_calls: u64,
    /// Total number of hook invocations that errored or tripped safety limits.
    pub errors: u64,
}

/// Fault recorded when a single mod hook fails during event dispatch.
#[derive(Debug)]
pub struct HookError {
    /// Offending mod ID.
    pub mod_id: String,
    /// Event hook name (`"on_spawn"`, `"on_tick"`, etc.).
    pub hook_name: &'static str,
    /// Structured [`ModError`] reason.
    pub error: ModError,
}

/// Output of dispatching a simulation event across all registered mod hooks.
#[derive(Debug, Default)]
pub struct DispatchReport {
    /// Deterministic mutations buffered by all succeeding hooks in load order.
    pub mutations: Vec<ModMutation>,
    /// Individual wallet grants, committed in callback order. Team grants
    /// remain separate and keep their shared-treasury semantics.
    pub player_credits: Vec<(PlayerId, i32)>,
    /// Isolated errors raised by misbehaving hooks (whose partial mutations were rolled back).
    pub errors: Vec<HookError>,
}

/// Canonical fallback game mode slug when an empty or invalid mode name is supplied.
pub const DEFAULT_GAME_MODE_ID: &str = "standard_skirmish";

/// Normalizes a raw or namespaced game mode identifier (e.g. `"core:hq_assassination"`,
/// `"  Income_Wars "`, `"standard_skirmish"`, or `""`) into a canonical lowercase mode slug
/// (e.g. `"hq_assassination"`, `"income_wars"`, `"standard_skirmish"`).
///
/// Strips any optional `<mod_id>:` namespace prefix, keeps ASCII alphanumeric / `_` / `-`
/// characters lowercased, and falls back to [`DEFAULT_GAME_MODE_ID`] if empty.
#[must_use]
pub fn normalize_game_mode_id(mode: &str) -> String {
    let trimmed = mode.trim();
    let bare = trimmed.rsplit_once(':').map_or(trimmed, |(_, tail)| tail);
    let normalized: String = bare
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if normalized.is_empty() {
        String::from(DEFAULT_GAME_MODE_ID)
    } else {
        normalized
    }
}

/// Canonical helper seeding `rw.state.mode_active` on `runtime` for ANY game mode
/// (including `"standard_skirmish"`), ensuring `rw-modding`, `rw-net`, `rw-headless`,
/// and `rw-client` never diverge on mode normalization or `mod_state_hash()`.
///
/// Returns the normalized game mode slug written into `rw.state.mode_active`.
///
/// # Errors
/// Returns [`ModError`] if updating `rw.state.mode_active` fails (e.g. VM memory limit).
pub fn seed_game_mode_state(runtime: &mut LuauRuntime, mode: &str) -> Result<String, ModError> {
    runtime.seed_game_mode_state(mode)
}

/// Deterministic RNG state shared with `rw.rng_next_u32()` and `rw.rng_range(min, max)`.
#[derive(Clone)]
struct RngState {
    seed: u64,
    rng: ChaCha8Rng,
    calls: u64,
}

impl RngState {
    fn new(seed: u64) -> Self {
        Self {
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            calls: 0,
        }
    }

    fn next_u32(&mut self) -> u32 {
        self.calls = self.calls.saturating_add(1);
        self.rng.next_u32()
    }

    fn next_range_i64(&mut self, min: i64, max: i64) -> Option<i64> {
        if min > max {
            return None;
        }
        if min == max {
            return Some(min);
        }
        let span_u64 = max.abs_diff(min);
        if span_u64 == u64::MAX {
            let hi = u64::from(self.next_u32());
            let lo = u64::from(self.next_u32());
            let bits = (hi << 32) | lo;
            return Some(i64::from_le_bytes(bits.to_le_bytes()));
        }
        let width = span_u64.saturating_add(1);
        let offset = if let Ok(w32) = u32::try_from(width) {
            let zone = u32::MAX - (u32::MAX % w32);
            loop {
                let sample = self.next_u32();
                if sample < zone {
                    break u64::from(sample % w32);
                }
            }
        } else {
            let zone = u64::MAX - (u64::MAX % width);
            loop {
                let hi = u64::from(self.next_u32());
                let lo = u64::from(self.next_u32());
                let sample = (hi << 32) | lo;
                if sample < zone {
                    break sample % width;
                }
            }
        };
        let min_i128 = i128::from(min);
        let result = min_i128 + i128::from(offset);
        i64::try_from(result).ok()
    }
}

struct RegisteredHook {
    mod_id: String,
    func: RegistryKey,
    /// An absent interval follows the selected mode's payout schedule.
    interval_ticks: Option<u64>,
}

#[derive(Default)]
struct HookRegistry {
    spawn: Vec<RegisteredHook>,
    death: Vec<RegisteredHook>,
    damage: Vec<RegisteredHook>,
    fire: Vec<RegisteredHook>,
    ability: Vec<RegisteredHook>,
    capture: Vec<RegisteredHook>,
    build_complete: Vec<RegisteredHook>,
    match_start: Vec<RegisteredHook>,
    tick: Vec<RegisteredHook>,
}

#[derive(Copy, Clone, Default)]
struct HookRegistrySnapshot {
    spawn: usize,
    death: usize,
    damage: usize,
    fire: usize,
    ability: usize,
    capture: usize,
    build_complete: usize,
    match_start: usize,
    tick: usize,
}

impl HookRegistry {
    fn total_len(&self) -> usize {
        self.spawn.len()
            + self.death.len()
            + self.damage.len()
            + self.fire.len()
            + self.ability.len()
            + self.capture.len()
            + self.build_complete.len()
            + self.match_start.len()
            + self.tick.len()
    }

    fn count_for_mod(&self, mod_id: &str) -> usize {
        let count_in = |list: &[RegisteredHook]| list.iter().filter(|h| h.mod_id == mod_id).count();
        count_in(&self.spawn)
            + count_in(&self.death)
            + count_in(&self.damage)
            + count_in(&self.fire)
            + count_in(&self.ability)
            + count_in(&self.capture)
            + count_in(&self.build_complete)
            + count_in(&self.match_start)
            + count_in(&self.tick)
    }

    fn snapshot(&self) -> HookRegistrySnapshot {
        HookRegistrySnapshot {
            spawn: self.spawn.len(),
            death: self.death.len(),
            damage: self.damage.len(),
            fire: self.fire.len(),
            ability: self.ability.len(),
            capture: self.capture.len(),
            build_complete: self.build_complete.len(),
            match_start: self.match_start.len(),
            tick: self.tick.len(),
        }
    }

    fn rollback_to(&mut self, lua: &Lua, snap: HookRegistrySnapshot) {
        let drain_back = |list: &mut Vec<RegisteredHook>, keep: usize| {
            for removed in list.drain(keep..) {
                let _ = lua.remove_registry_value(removed.func);
            }
        };
        drain_back(&mut self.spawn, snap.spawn);
        drain_back(&mut self.death, snap.death);
        drain_back(&mut self.damage, snap.damage);
        drain_back(&mut self.fire, snap.fire);
        drain_back(&mut self.ability, snap.ability);
        drain_back(&mut self.capture, snap.capture);
        drain_back(&mut self.build_complete, snap.build_complete);
        drain_back(&mut self.match_start, snap.match_start);
        drain_back(&mut self.tick, snap.tick);
    }

    fn rollback_mod_to(&mut self, lua: &Lua, mod_id: &str, snap: HookRegistrySnapshot) {
        let remove_from = |list: &mut Vec<RegisteredHook>, start: usize| {
            let mut idx = start;
            while idx < list.len() {
                if list[idx].mod_id == mod_id {
                    let removed = list.remove(idx);
                    let _ = lua.remove_registry_value(removed.func);
                } else {
                    idx += 1;
                }
            }
        };
        remove_from(&mut self.spawn, snap.spawn);
        remove_from(&mut self.death, snap.death);
        remove_from(&mut self.damage, snap.damage);
        remove_from(&mut self.fire, snap.fire);
        remove_from(&mut self.ability, snap.ability);
        remove_from(&mut self.capture, snap.capture);
        remove_from(&mut self.build_complete, snap.build_complete);
        remove_from(&mut self.match_start, snap.match_start);
        remove_from(&mut self.tick, snap.tick);
    }
}

/// Cached prototype name <-> ID lookup tables populated by [`LuauRuntime::load_mod_pack`],
/// acting as an automatic deterministic fallback for `ctx:resolve_*` / `ctx:unit_code_name`.
#[derive(Clone, Debug, Default)]
struct RuntimeRegistryCache {
    unit_ids_by_name: BTreeMap<String, UnitTypeId>,
    unit_names_by_id: BTreeMap<UnitTypeId, String>,
    weapon_ids_by_name: BTreeMap<String, WeaponId>,
    ability_ids_by_name: BTreeMap<String, AbilityId>,
}

// Qualified names are exact. Prefer the caller's pack, then core. Only
// an unambiguous suffix can name a prototype in an unrelated pack.
fn resolve_script_ref<T: Copy>(
    map: &BTreeMap<String, T>,
    caller: &str,
    code: &str,
    host: impl Fn(&str) -> Option<T>,
) -> mlua::Result<Option<T>> {
    if code.contains(':') {
        return Ok(host(code).or_else(|| map.get(code).copied()));
    }
    let local = format!("{caller}:{code}");
    let core_name = format!("core:{code}");
    for key in [&local, &core_name] {
        if let Some(id) = host(key).or_else(|| map.get(key).copied()) {
            return Ok(Some(id));
        }
    }
    if let Some(&id) = map.get(code) {
        return Ok(Some(id));
    }
    let mut matches = map
        .iter()
        .filter(|(key, _)| key.split_once(':').is_some_and(|(_, name)| name == code));
    if let Some((first, &id)) = matches.next() {
        if let Some((second, _)) = matches.next() {
            return Err(mlua::Error::runtime(format!(
                "ambiguous reference '{code}': qualify as '{first}' or '{second}'"
            )));
        }
        return Ok(Some(id));
    }
    Ok(host(code))
}

/// Bounded Rust-heap mutation accumulator for a single hook invocation.
struct MutationBuffer {
    items: Vec<ModMutation>,
    player_credits: Vec<(PlayerId, i32)>,
    bytes: usize,
    max_items: usize,
    max_bytes: usize,
}

impl MutationBuffer {
    fn new(max_items: usize, max_bytes: usize) -> Self {
        Self {
            items: Vec::new(),
            player_credits: Vec::new(),
            bytes: 0,
            max_items,
            max_bytes,
        }
    }

    fn check_capacity(&self, extra_bytes: usize) -> mlua::Result<usize> {
        if self.items.len() + self.player_credits.len() >= self.max_items {
            return Err(mlua::Error::runtime(format!(
                "mutation buffer count cap ({}) exceeded",
                self.max_items
            )));
        }
        let next_bytes = self
            .bytes
            .saturating_add(MUTATION_BASE_FOOTPRINT_BYTES)
            .saturating_add(extra_bytes);
        if next_bytes > self.max_bytes {
            return Err(mlua::Error::runtime(format!(
                "mutation buffer byte cap ({}) exceeded",
                self.max_bytes
            )));
        }
        Ok(next_bytes)
    }

    fn push_checked(&mut self, mutation: ModMutation, extra_bytes: usize) -> mlua::Result<()> {
        let next_bytes = self.check_capacity(extra_bytes)?;
        self.items.push(mutation);
        self.bytes = next_bytes;
        Ok(())
    }
}

/// Scoped userdata exposed as `ctx` to Luau event hooks.
struct ScopedHookContext<'a> {
    bridge: &'a dyn SimModBridge,
    caller: &'a str,
    registry_cache: &'a RuntimeRegistryCache,
    mutations: &'a RefCell<MutationBuffer>,
    players: OnceCell<Option<BTreeSet<PlayerId>>>,
    tick: Tick,
}

impl ScopedHookContext<'_> {
    fn players(&self) -> Option<&BTreeSet<PlayerId>> {
        self.players
            .get_or_init(|| {
                self.bridge
                    .active_players()
                    .map(|owners| owners.into_iter().filter(|p| p.0 != u8::MAX).collect())
            })
            .as_ref()
    }

    fn live_unit(&self, handle: &Value) -> mlua::Result<Option<UnitId>> {
        let unit = parse_unit_id(handle)?;
        Ok(self.bridge.unit_hp(unit).map(|_| unit))
    }
}

impl UserData for ScopedHookContext<'_> {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        add_context_read_methods(methods);
        add_economy_read_methods(methods);
        add_context_registry_and_map_methods(methods);
        add_context_mutation_methods(methods);
    }
}

fn add_context_read_methods<'a, M: UserDataMethods<ScopedHookContext<'a>>>(methods: &mut M) {
    methods.add_method("is_alive", |_, this, unit: Value| {
        Ok(this.bridge.unit_hp(parse_unit_id(&unit)?).is_some())
    });
    methods.add_method("tick", |_, this, ()| Ok(this.tick.0));

    methods.add_method(
        "units_in_radius",
        |lua, this, (x, y, radius, filter_val): (f64, f64, f64, Option<Table>)| {
            let cx = f64_to_fixed(x, "ctx:units_in_radius.x")
                .map_err(|e| mlua::Error::runtime(e.to_string()))?;
            let cy = f64_to_fixed(y, "ctx:units_in_radius.y")
                .map_err(|e| mlua::Error::runtime(e.to_string()))?;
            let rad = f64_to_fixed(radius, "ctx:units_in_radius.radius")
                .map_err(|e| mlua::Error::runtime(e.to_string()))?;
            let filter = match filter_val {
                Some(tbl) => Some(parse_unit_filter(&tbl, this)?),
                None => None,
            };
            let center = Vec2Fx::new(cx, cy);
            let mut units = this.bridge.units_in_radius(center, rad, filter);
            units.retain(|&unit| {
                this.bridge.unit_hp(unit).is_some()
                    && this
                        .bridge
                        .unit_position(unit)
                        .is_none_or(|p| p.distance(center) <= rad)
            });
            let out = lua.create_table_with_capacity(units.len(), 0)?;
            for (idx, u) in units.into_iter().enumerate() {
                out.raw_set(idx + 1, unit_id_to_lua(lua, u)?)?;
            }
            Ok(out)
        },
    );

    methods.add_method("unit_hp", |_, this, unit_val: Value| {
        let unit = parse_unit_id(&unit_val)?;
        Ok(this.bridge.unit_hp(unit))
    });

    methods.add_method("unit_max_hp", |_, this, unit_val: Value| {
        Ok(this
            .live_unit(&unit_val)?
            .and_then(|u| this.bridge.unit_max_hp(u)))
    });

    methods.add_method("unit_shield", |_, this, unit_val: Value| {
        Ok(this
            .live_unit(&unit_val)?
            .and_then(|u| this.bridge.unit_shield(u)))
    });

    methods.add_method("unit_team", |_, this, unit_val: Value| {
        Ok(this
            .live_unit(&unit_val)?
            .and_then(|u| this.bridge.unit_team(u))
            .map(|t| t.0))
    });

    methods.add_method("unit_position", |lua, this, unit_val: Value| {
        match this
            .live_unit(&unit_val)?
            .and_then(|u| this.bridge.unit_position(u))
        {
            Some(pos) => Ok(Some(vec2_to_lua(lua, pos)?)),
            None => Ok(None),
        }
    });

    methods.add_method("unit_type", |_, this, unit_val: Value| {
        Ok(this
            .live_unit(&unit_val)?
            .and_then(|u| this.bridge.unit_type(u))
            .map(|t| t.0))
    });

    methods.add_method("unit_is_submerged", |_, this, unit_val: Value| {
        Ok(this
            .live_unit(&unit_val)?
            .and_then(|u| this.bridge.unit_is_submerged(u)))
    });
}
fn add_economy_read_methods<'a, M: UserDataMethods<ScopedHookContext<'a>>>(methods: &mut M) {
    // On reload the host may attach after the first spawn events. Return
    // team IDs directly so large armies don't require one Lua table per unit.
    methods.add_method("teams_with_units", |lua, this, ()| {
        let (width, height) = this.bridge.map_size();
        let center = Vec2Fx::new(
            Fixed::from_ratio(i64::from(width), 2),
            Fixed::from_ratio(i64::from(height), 2),
        );
        let radius = if (width, height) == (0, 0) {
            Fixed::MAX
        } else {
            center.x.saturating_add(center.y)
        };
        let teams = this
            .bridge
            .units_in_radius(center, radius, None)
            .into_iter()
            .filter(|&unit| this.bridge.unit_hp(unit).is_some())
            .filter_map(|unit| this.bridge.unit_team(unit).map(|team| team.0))
            .collect::<BTreeSet<_>>();
        lua.create_sequence_from(teams)
    });

    methods.add_method("active_players", |lua, this, ()| {
        this.players()
            .map(|players| lua.create_sequence_from(players.iter().map(|p| p.0)))
            .transpose()
    });

    methods.add_method("team_credits", |_, this, team: u8| {
        Ok(this.bridge.team_credits(TeamId(team)))
    });
}

fn add_context_registry_and_map_methods<'a, M: UserDataMethods<ScopedHookContext<'a>>>(
    methods: &mut M,
) {
    methods.add_method("resolve_unit_type", |_, this, code: String| {
        let resolved = resolve_script_ref(
            &this.registry_cache.unit_ids_by_name,
            this.caller,
            &code,
            |key| this.bridge.resolve_unit_type(key),
        )?;
        Ok(resolved.map(|id| id.0))
    });

    methods.add_method("resolve_weapon", |_, this, code: String| {
        let resolved = resolve_script_ref(
            &this.registry_cache.weapon_ids_by_name,
            this.caller,
            &code,
            |key| this.bridge.resolve_weapon(key),
        )?;
        Ok(resolved.map(|id| id.0))
    });

    methods.add_method("resolve_ability", |_, this, code: String| {
        let resolved = resolve_script_ref(
            &this.registry_cache.ability_ids_by_name,
            this.caller,
            &code,
            |key| this.bridge.resolve_ability(key),
        )?;
        Ok(resolved.map(|id| id.0))
    });

    methods.add_method("unit_code_name", |_, this, target: Value| match &target {
        Value::Integer(i) => {
            if let Ok(raw) = u16::try_from(*i) {
                return Ok(this
                    .registry_cache
                    .unit_names_by_id
                    .get(&UnitTypeId(raw))
                    .cloned());
            }
            Ok(None)
        }
        Value::Number(n)
            if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u16::MAX) =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "n is explicitly checked as an integer within [0, u16::MAX]"
            )]
            let raw = *n as u16;
            Ok(this
                .registry_cache
                .unit_names_by_id
                .get(&UnitTypeId(raw))
                .cloned())
        }
        _ => {
            let Some(unit) = this.live_unit(&target)? else {
                return Ok(None);
            };
            let resolved = this.bridge.unit_code_name(unit).or_else(|| {
                this.bridge
                    .unit_type(unit)
                    .and_then(|ut| this.registry_cache.unit_names_by_id.get(&ut).cloned())
            });
            Ok(resolved)
        }
    });

    methods.add_method("uses_hq_victory", |_, this, ()| {
        Ok(this.bridge.uses_hq_victory())
    });

    methods.add_method("map_size", |lua, this, ()| {
        let (width, height) = this.bridge.map_size();
        let tbl = lua.create_table_with_capacity(0, 2)?;
        tbl.set("width", width)?;
        tbl.set("height", height)?;
        tbl.set_readonly(true);
        Ok(tbl)
    });

    methods.add_method("terrain_at", |_, this, (x, y): (f64, f64)| {
        let fx =
            f64_to_fixed(x, "ctx:terrain_at.x").map_err(|e| mlua::Error::runtime(e.to_string()))?;
        let fy =
            f64_to_fixed(y, "ctx:terrain_at.y").map_err(|e| mlua::Error::runtime(e.to_string()))?;
        Ok(this.bridge.terrain_at(Vec2Fx::new(fx, fy)))
    });
}

fn add_context_mutation_methods<'a, M: UserDataMethods<ScopedHookContext<'a>>>(methods: &mut M) {
    add_unit_mutation_methods(methods);
    add_economy_and_notification_methods(methods);
}

#[expect(
    clippy::too_many_lines,
    reason = "registers all 6 scoped unit mutation methods (add_shield, spawn_unit, heal_unit, destroy_unit, set_shield, deal_damage)"
)]
fn add_unit_mutation_methods<'a, M: UserDataMethods<ScopedHookContext<'a>>>(methods: &mut M) {
    methods.add_method("add_shield", |_, this, (unit_val, amount): (Value, i32)| {
        if amount < 0 {
            return Err(mlua::Error::runtime(format!(
                "ctx:add_shield: amount must be >= 0, got {amount}"
            )));
        }
        let unit = parse_unit_id(&unit_val)?;
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(ModMutation::AddShield { unit, amount }, 0)
    });

    methods.add_method(
        "spawn_unit",
        |_, this, (unit_type_val, team, x, y): (Value, u8, f64, f64)| {
            let unit_type = resolve_lua_unit_type(this, &unit_type_val)?;
            let fx = f64_to_fixed(x, "ctx:spawn_unit.x")
                .map_err(|e| mlua::Error::runtime(e.to_string()))?;
            let fy = f64_to_fixed(y, "ctx:spawn_unit.y")
                .map_err(|e| mlua::Error::runtime(e.to_string()))?;
            let mut buf = this
                .mutations
                .try_borrow_mut()
                .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
            buf.push_checked(
                ModMutation::SpawnUnit {
                    unit_type,
                    team: TeamId(team),
                    position: Vec2Fx::new(fx, fy),
                },
                0,
            )
        },
    );

    methods.add_method("heal_unit", |_, this, (unit_val, amount): (Value, i32)| {
        if amount <= 0 {
            return Err(mlua::Error::runtime(format!(
                "ctx:heal_unit: amount must be > 0, got {amount}"
            )));
        }
        let unit = parse_unit_id(&unit_val)?;
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(ModMutation::HealUnit { unit, amount }, 0)
    });

    methods.add_method("destroy_unit", |_, this, unit_val: Value| {
        let unit = parse_unit_id(&unit_val)?;
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(ModMutation::DestroyUnit { unit }, 0)
    });

    methods.add_method("set_shield", |_, this, (unit_val, amount): (Value, i32)| {
        if amount < 0 {
            return Err(mlua::Error::runtime(format!(
                "ctx:set_shield: amount must be >= 0, got {amount}"
            )));
        }
        let unit = parse_unit_id(&unit_val)?;
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(ModMutation::SetShield { unit, amount }, 0)
    });

    methods.add_method(
        "deal_damage",
        |_,
         this,
         (target_val, amount, source_val, shield_pierce): (
            Value,
            i32,
            Option<Value>,
            Option<bool>,
        )| {
            if amount <= 0 {
                return Err(mlua::Error::runtime(format!(
                    "ctx:deal_damage: amount must be > 0, got {amount}"
                )));
            }
            let target = parse_unit_id(&target_val)?;
            let source = match source_val {
                Some(v) if !v.is_nil() => Some(parse_unit_id(&v)?),
                _ => None,
            };
            let mut buf = this
                .mutations
                .try_borrow_mut()
                .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
            buf.push_checked(
                ModMutation::DealDamage {
                    target,
                    amount,
                    source,
                    shield_pierce: shield_pierce.unwrap_or(false),
                },
                0,
            )
        },
    );
}

fn add_economy_and_notification_methods<'a, M: UserDataMethods<ScopedHookContext<'a>>>(
    methods: &mut M,
) {
    methods.add_method("give_player_credits", |_, this, (id, amount): (u8, i32)| {
        let player = PlayerId(id);
        if !this
            .players()
            .is_some_and(|players| players.contains(&player))
        {
            return Err(mlua::Error::runtime(format!("inactive player {id}")));
        }
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.bytes = buf.check_capacity(0)?;
        buf.player_credits.push((player, amount));
        Ok(())
    });

    methods.add_method("give_credits", |_, this, (team, amount): (u8, i32)| {
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(
            ModMutation::GiveCredits {
                team: TeamId(team),
                amount,
            },
            0,
        )
    });

    methods.add_method(
        "emit_notification",
        |_,
         this,
         (message_lua, team, title_lua, severity_lua): (
            mlua::LuaString,
            Option<u8>,
            Option<mlua::LuaString>,
            Option<mlua::LuaString>,
        )| {
            let msg_bytes_len = message_lua.as_bytes().len();
            if msg_bytes_len > MAX_NOTIFICATION_MESSAGE_BYTES {
                return Err(mlua::Error::runtime(format!(
                    "ctx:emit_notification: message length ({msg_bytes_len} bytes) exceeds limit ({MAX_NOTIFICATION_MESSAGE_BYTES} bytes)"
                )));
            }
            let title_bytes_len = title_lua
                .as_ref()
                .map_or(3, |s| s.as_bytes().len());
            if title_bytes_len > MAX_NOTIFICATION_TITLE_BYTES {
                return Err(mlua::Error::runtime(format!(
                    "ctx:emit_notification: title length ({title_bytes_len} bytes) exceeds limit ({MAX_NOTIFICATION_TITLE_BYTES} bytes)"
                )));
            }
            let severity_owned = match severity_lua {
                Some(ref s) => Some(s.to_str()?.to_owned()),
                None => None,
            };
            let severity = parse_notification_severity(severity_owned.as_deref())?;
            let extra_bytes = msg_bytes_len.saturating_add(title_bytes_len);

            let mut buf = this
                .mutations
                .try_borrow_mut()
                .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
            // Validate capacity BEFORE allocating Rust `String`s on the host heap.
            let _ = buf.check_capacity(extra_bytes)?;

            let message = message_lua.to_str()?.to_owned();
            let title = match title_lua {
                Some(ref s) => s.to_str()?.to_owned(),
                None => String::from("Mod"),
            };
            buf.push_checked(
                ModMutation::EmitNotification {
                    team: team.map(TeamId),
                    title,
                    message,
                    severity,
                },
                extra_bytes,
            )
        },
    );

    methods.add_method("set_winner", |_, this, team: u8| {
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(ModMutation::SetWinner { team: TeamId(team) }, 0)
    });

    methods.add_method("set_draw", |_, this, ()| {
        let mut buf = this
            .mutations
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant mutation buffer borrow"))?;
        buf.push_checked(ModMutation::SetDraw, 0)
    });
}

fn resolve_lua_unit_type(this: &ScopedHookContext<'_>, val: &Value) -> mlua::Result<UnitTypeId> {
    let check_exists = |id: u16| -> mlua::Result<UnitTypeId> {
        let uid = UnitTypeId(id);
        if this.registry_cache.unit_names_by_id.is_empty()
            || this.registry_cache.unit_names_by_id.contains_key(&uid)
        {
            Ok(uid)
        } else {
            Err(mlua::Error::runtime(format!("unknown unit type id {id}")))
        }
    };
    match val {
        Value::Integer(i) => {
            let id = u16::try_from(*i)
                .map_err(|_| mlua::Error::runtime(format!("unit_type {i} out of u16 range")))?;
            check_exists(id)
        }
        Value::Number(n) => {
            if !n.is_finite() || n.fract() != 0.0 || *n < 0.0 || *n > f64::from(u16::MAX) {
                return Err(mlua::Error::runtime(format!(
                    "unit_type {n} must be an integer in 0..={}",
                    u16::MAX
                )));
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "n is explicitly checked as an integer within [0, u16::MAX]"
            )]
            check_exists(*n as u16)
        }
        Value::String(s) => {
            let name = s.to_str()?;
            resolve_script_ref(
                &this.registry_cache.unit_ids_by_name,
                this.caller,
                &name,
                |key| this.bridge.resolve_unit_type(key),
            )?
            .ok_or_else(|| mlua::Error::runtime(format!("unknown unit type '{name}'")))
        }
        other => Err(mlua::Error::runtime(format!(
            "spawn_unit expects integer ID or code_name string, got {}",
            other.type_name()
        ))),
    }
}

fn parse_notification_severity(raw: Option<&str>) -> mlua::Result<NotificationSeverity> {
    match raw {
        None | Some("info" | "Info") => Ok(NotificationSeverity::Info),
        Some("warning" | "Warning") => Ok(NotificationSeverity::Warning),
        Some("alert" | "Alert") => Ok(NotificationSeverity::Alert),
        Some("critical" | "Critical") => Ok(NotificationSeverity::Critical),
        Some(other) => Err(mlua::Error::runtime(format!(
            "unknown notification severity '{other}'"
        ))),
    }
}

/// RAII guard ensuring hook registration is only open during `load_mod_script`.
struct RegistrationWindow<'a>(&'a Cell<bool>);

impl Drop for RegistrationWindow<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

struct ModEnvEntry {
    env: RegistryKey,
    locals: RegistryKey,
}

struct IsolatedModRollback {
    mod_id: String,
    rng: RngState,
    undo: UndoLog,
}

/// Sandboxed deterministic Stage 2 Luau runtime hosting mod gameplay scripts and hooks.
pub struct LuauRuntime {
    lua: Lua,
    config: LuauRuntimeConfig,
    guard: InterruptGuard,
    rng: Rc<RefCell<RngState>>,
    hooks: Rc<RefCell<HookRegistry>>,
    active_mod: Rc<RefCell<String>>,
    registration_open: Rc<Cell<bool>>,
    state_table_key: RegistryKey,
    protected_globals_key: RegistryKey,
    cfunc_names: BTreeMap<usize, String>,
    mod_envs: BTreeMap<String, ModEnvEntry>,
    profiler: BTreeMap<String, ModProfilerStats>,
    last_profiled_tick: Option<Tick>,
    registry_cache: RuntimeRegistryCache,
    game_modes: Vec<GameModeProto>,
    active_schedule: Option<ModeSchedule>,
    undo: Rc<RefCell<Option<UndoLog>>>,
    record_capture: Function,
    track: Function,
    getters: Table,
    equal: Function,
    exhausted: BTreeMap<String, Tick>,
    restore_failed: Cell<bool>,
}

impl fmt::Debug for LuauRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuauRuntime")
            .field("config", &self.config)
            .field("memory_used_bytes", &self.lua.used_memory())
            .field("profiler", &self.profiler)
            .finish_non_exhaustive()
    }
}

impl LuauRuntime {
    /// Creates a new hardened, deterministic Luau runtime with the supplied configuration.
    ///
    /// # Errors
    /// Returns [`ModError`] if VM initialization or memory-limit setup fails.
    pub fn new(config: LuauRuntimeConfig) -> Result<Self, ModError> {
        let undo = Rc::new(RefCell::new(None));
        let (lua, guard, base_globals, guards) =
            create_sandboxed_lua(config, |lua| install_runtime_guards(lua, Rc::clone(&undo)))?;
        let equal = base_globals
            .get("rawequal")
            .map_err(|err| translate_lua_error("vm_init", &lua, None, config, &err))?;
        let rng = Rc::new(RefCell::new(RngState::new(config.seed)));
        let hooks = Rc::new(RefCell::new(HookRegistry::default()));
        let active_mod = Rc::new(RefCell::new(String::from("runtime")));
        let registration_open = Rc::new(Cell::new(false));

        let (state_table_key, rw_tbl) = install_rw_api(
            &lua,
            &rng,
            &hooks,
            &active_mod,
            &registration_open,
            guards.sorted,
            guards.state,
        )
        .map_err(|err| translate_lua_error("vm_init", &lua, Some(&guard), config, &err))?;

        let protected_globals =
            build_protected_globals(&lua, &base_globals, &[("rw", Value::Table(rw_tbl))])
                .map_err(|err| translate_lua_error("vm_init", &lua, Some(&guard), config, &err))?;
        // Release temporary library and compiler allocations before the first script.
        lua.gc_collect()
            .map_err(|err| translate_lua_error("vm_init", &lua, None, config, &err))?;
        let cfunc_names = collect_canonical_cfunc_names(&protected_globals)
            .map_err(|err| translate_lua_error("vm_init", &lua, None, config, &err))?;
        let protected_globals_key = lua
            .create_registry_value(protected_globals)
            .map_err(|err| translate_lua_error("vm_init", &lua, Some(&guard), config, &err))?;

        Ok(Self {
            lua,
            config,
            guard,
            rng,
            hooks,
            active_mod,
            registration_open,
            state_table_key,
            protected_globals_key,
            cfunc_names,
            mod_envs: BTreeMap::new(),
            profiler: BTreeMap::new(),
            last_profiled_tick: None,
            registry_cache: RuntimeRegistryCache::default(),
            game_modes: Vec::new(),
            active_schedule: None,
            undo,
            record_capture: guards.record,
            track: guards.track,
            getters: guards.getters,
            equal,
            exhausted: BTreeMap::new(),
            restore_failed: Cell::new(false),
        })
    }

    fn resolve_mod_env(&self, mod_id: &str) -> Result<(Table, Option<Table>, bool), ModError> {
        if let Some(entry) = self.mod_envs.get(mod_id) {
            let env = self
                .lua
                .registry_value::<Table>(&entry.env)
                .map_err(|err| {
                    translate_lua_error(mod_id, &self.lua, Some(&self.guard), self.config, &err)
                })?;
            return Ok((env, None, true));
        }
        let protected = self
            .lua
            .registry_value::<Table>(&self.protected_globals_key)
            .map_err(|err| {
                translate_lua_error(mod_id, &self.lua, Some(&self.guard), self.config, &err)
            })?;
        let (env, locals) = create_isolated_env(&self.lua, &protected).map_err(|err| {
            translate_lua_error(mod_id, &self.lua, Some(&self.guard), self.config, &err)
        })?;
        Ok((env, Some(locals), false))
    }

    fn ensure_state_healthy(&self, mod_id: &str) -> Result<(), ModError> {
        if self.restore_failed.get() {
            return Err(ModError::ScriptError {
                mod_id: mod_id.to_owned(),
                message: String::from("failed to restore script state: runtime reload required"),
            });
        }
        Ok(())
    }

    /// Normalizes `mode` via [`normalize_game_mode_id`] and writes it into `rw.state.mode_active`
    /// for all modes (including `"standard_skirmish"`).
    ///
    /// Returns the normalized game mode slug written into `rw.state.mode_active`.
    ///
    /// # Errors
    /// Returns [`ModError`] if updating `rw.state` fails or VM rollback previously failed.
    pub fn seed_game_mode_state(&mut self, mode: &str) -> Result<String, ModError> {
        self.ensure_state_healthy("core")?;
        let mut normalized = normalize_game_mode_id(mode);
        let selected = GameModeProto::find(&self.game_modes, mode.trim())
            .or_else(|| GameModeProto::find(&self.game_modes, &mode.trim().to_ascii_lowercase()));
        if let Some(mode) = selected {
            mode.id().clone_into(&mut normalized);
        }
        let state_tbl = self
            .lua
            .registry_value::<Table>(&self.state_table_key)
            .map_err(|err| {
                translate_lua_error("core", &self.lua, Some(&self.guard), self.config, &err)
            })?;
        state_tbl
            .raw_set("mode_active", normalized.as_str())
            .map_err(|err| {
                translate_lua_error("core", &self.lua, Some(&self.guard), self.config, &err)
            })?;
        self.active_schedule = Some(selected.map(|m| m.schedule).unwrap_or_default());
        Ok(normalized)
    }

    /// Reads the current `rw.state.mode_active` string if present.
    #[must_use]
    pub fn game_mode_active(&self) -> Option<String> {
        let state_tbl = self
            .lua
            .registry_value::<Table>(&self.state_table_key)
            .ok()?;
        state_tbl.raw_get::<Option<String>>("mode_active").ok()?
    }

    /// Returns the runtime configuration.
    #[must_use]
    pub const fn config(&self) -> LuauRuntimeConfig {
        self.config
    }

    /// Returns current memory allocated inside the Luau VM in bytes.
    #[must_use]
    pub fn memory_used_bytes(&self) -> usize {
        self.lua.used_memory()
    }

    /// Loads and executes a mod's Luau script, attributing registered hooks to `mod_id`.
    ///
    /// # Errors
    /// Returns [`ModError`] on syntax error, runtime error, instruction-limit trip,
    /// memory-limit breach, or prior unrecoverable rollback failure.
    pub fn load_mod_script(&mut self, mod_id: &str, script_src: &str) -> Result<(), ModError> {
        self.ensure_state_healthy(mod_id)?;
        if mod_id == "core" {
            return self.load_script(mod_id, script_src);
        }
        // Standalone loads need the same transaction boundary as isolated packs.
        let snapshot = self.hooks.borrow().snapshot();
        let had_env = self.mod_envs.contains_key(mod_id);
        let rng = self.rng.borrow().clone();
        let undo = self
            .snapshot_script_state()
            .map_err(|err| translate_lua_error(mod_id, &self.lua, None, self.config, &err))?;
        self.undo.replace(Some(undo));
        let result = self.load_script(mod_id, script_src);
        let undo = self.undo.take();
        let result = result.and_then(|()| self.check_load_commit(mod_id, undo.as_ref()));
        if result.is_err() {
            self.rollback_registration(mod_id, snapshot, had_env);
            self.rng.replace(rng);
            if let Some(log) = undo {
                log.restore(&self.lua)
                    .inspect_err(|_| self.restore_failed.set(true))
                    .map_err(|err| {
                        translate_lua_error(mod_id, &self.lua, None, self.config, &err)
                    })?;
            }
        }
        result
    }

    fn check_load_commit(&self, mod_id: &str, undo: Option<&UndoLog>) -> Result<(), ModError> {
        let result = match undo.and_then(UndoLog::capture_error) {
            Some(err) => Err(err),
            None => self.validate_commit(),
        };
        result.map_err(|err| translate_lua_error(mod_id, &self.lua, None, self.config, &err))
    }

    fn rollback_registration(
        &mut self,
        mod_id: &str,
        snapshot: HookRegistrySnapshot,
        had_env: bool,
    ) {
        self.hooks
            .borrow_mut()
            .rollback_mod_to(&self.lua, mod_id, snapshot);
        if !had_env && let Some(entry) = self.mod_envs.remove(mod_id) {
            let _ = self.lua.remove_registry_value(entry.env);
            let _ = self.lua.remove_registry_value(entry.locals);
        }
    }

    fn load_script(&mut self, mod_id: &str, script_src: &str) -> Result<(), ModError> {
        self.profiler.entry(mod_id.to_owned()).or_default();
        let prepared_src = prepare_runtime_source(mod_id, script_src)?;
        let (env, locals_opt, existed) = self.resolve_mod_env(mod_id)?;
        let hook_snap = self.hooks.try_borrow().ok().map(|reg| reg.snapshot());

        if let Ok(mut active) = self.active_mod.try_borrow_mut() {
            mod_id.clone_into(&mut active);
        }
        self.registration_open.set(true);
        let _reg_window = RegistrationWindow(&self.registration_open);

        self.guard.arm(self.config.instruction_limit);
        let result = self
            .lua
            .load(&prepared_src)
            .set_name(format!("@{mod_id}/init.luau"))
            .set_environment(env.clone())
            .call::<Function>(())
            .and_then(|chunk| chunk.call::<()>((&self.record_capture, &self.equal, &self.track)));
        self.guard.disarm();

        let tripped = self.guard.is_tripped();
        if tripped || result.is_err() {
            if let Some(snap) = hook_snap
                && let Ok(mut reg) = self.hooks.try_borrow_mut()
            {
                reg.rollback_to(&self.lua, snap);
            }
            if let Some(stats) = self.profiler.get_mut(mod_id) {
                stats.errors = stats.errors.saturating_add(1);
            }
            if tripped {
                return Err(ModError::InstructionLimitExceeded {
                    mod_id: mod_id.to_owned(),
                    limit: self.config.instruction_limit,
                });
            }
            if let Err(err) = result {
                return Err(translate_lua_error(
                    mod_id,
                    &self.lua,
                    Some(&self.guard),
                    self.config,
                    &err,
                ));
            }
        }
        if !existed {
            let locals_tbl = locals_opt.ok_or_else(|| ModError::ScriptError {
                mod_id: mod_id.to_owned(),
                message: String::from("missing isolated mod locals table"),
            })?;
            let env_key = self.lua.create_registry_value(env).map_err(|err| {
                translate_lua_error(mod_id, &self.lua, Some(&self.guard), self.config, &err)
            })?;
            let locals_key = match self.lua.create_registry_value(locals_tbl) {
                Ok(key) => key,
                Err(err) => {
                    let _ = self.lua.remove_registry_value(env_key);
                    return Err(translate_lua_error(
                        mod_id,
                        &self.lua,
                        Some(&self.guard),
                        self.config,
                        &err,
                    ));
                }
            };
            self.mod_envs.insert(
                mod_id.to_owned(),
                ModEnvEntry {
                    env: env_key,
                    locals: locals_key,
                },
            );
        }
        Ok(())
    }

    /// Populates the internal prototype name <-> ID cache used as fallback for
    /// `ctx:resolve_unit_type`, `ctx:resolve_weapon`, `ctx:resolve_ability`, and `ctx:unit_code_name`.
    pub fn bind_mod_pack_names(&mut self, pack: &LoadedModPack) {
        self.game_modes.clone_from(&pack.game_modes);
        self.active_schedule = None;
        self.registry_cache.unit_ids_by_name = pack.unit_ids_by_name.clone();
        self.registry_cache.unit_names_by_id = pack
            .unit_ids_by_name
            .iter()
            .map(|(name, &id)| (id, name.clone()))
            .collect();
        self.registry_cache.weapon_ids_by_name = pack.weapon_ids_by_name.clone();
        self.registry_cache.ability_ids_by_name = pack.ability_ids_by_name.clone();
    }

    /// Loads every Stage 2 runtime script from a baked [`LoadedModPack`] in topological order.
    ///
    /// # Errors
    /// Returns [`ModError`] if any mod script fails to compile or initialize, or if VM
    /// rollback previously failed.
    pub fn load_mod_pack(&mut self, pack: &LoadedModPack) -> Result<(), ModError> {
        self.ensure_state_healthy("core")?;
        self.bind_mod_pack_names(pack);
        for script in &pack.runtime_scripts {
            self.load_mod_script(&script.mod_id, &script.source)?;
        }
        Ok(())
    }

    // One graph for state and all environments preserves aliases across mods.
    fn snapshot_script_state(&self) -> mlua::Result<UndoLog> {
        let mut undo = UndoLog::default();
        undo.capture(self.lua.registry_value(&self.state_table_key)?)?;
        for entry in self.mod_envs.values() {
            undo.capture_locals(self.lua.registry_value(&entry.locals)?)?;
        }
        Ok(undo)
    }

    // A script may invoke a closure published by an earlier mod.
    // Record its captured variables in the same load transaction.
    fn load_isolated_script(
        &mut self,
        script: &crate::LoadedRuntimeScript,
        rollback: Option<&mut IsolatedModRollback>,
    ) -> Result<(), ModError> {
        let Some(rb) = rollback else {
            return self.load_mod_script(&script.mod_id, &script.source);
        };
        self.undo.replace(Some(std::mem::take(&mut rb.undo)));
        let result = self.load_script(&script.mod_id, &script.source);
        if let Some(log) = self.undo.take() {
            rb.undo = log;
        }
        result?;
        self.check_load_commit(&script.mod_id, Some(&rb.undo))
    }

    fn rollback_isolated_script_failure(
        &mut self,
        script: &crate::LoadedRuntimeScript,
        err: ModError,
        mod_snap: Option<(HookRegistrySnapshot, bool)>,
        rollback: Option<IsolatedModRollback>,
    ) -> Result<ModDiagnostic, ModError> {
        if let Some((snap, had_env)) = mod_snap {
            self.rollback_registration(&script.mod_id, snap, had_env);
        }
        let rollback_res = if let Some(rb) = rollback {
            self.rng.replace(rb.rng);
            rb.undo
                .restore(&self.lua)
                .inspect_err(|_| self.restore_failed.set(true))
        } else {
            let _ = self.lua.gc_collect();
            let _ = self.lua.gc_collect();
            Ok(())
        };
        if let Err(restore_err) = rollback_res {
            tracing::error!(
                mod_id = %script.mod_id,
                script = %script.relative_path,
                error = %err,
                restore_error = %restore_err,
                "failed to restore script state after isolated mod failure; aborting further loads"
            );
            return Err(ModError::ScriptError {
                mod_id: script.mod_id.clone(),
                message: format!(
                    "runtime script '{}': {err}, failed to restore script state (runtime reload required): {restore_err}",
                    script.relative_path
                ),
            });
        }
        if script.mod_id == "core" {
            return Err(err);
        }
        tracing::warn!(
            mod_id = %script.mod_id,
            script = %script.relative_path,
            error = %err,
            "isolated failing community mod script and rolled back rw.state/RNG/hooks"
        );
        Ok(ModDiagnostic {
            mod_id: script.mod_id.clone(),
            message: format!("runtime script '{}': {err}", script.relative_path),
            skipped: true,
        })
    }

    /// Loads Stage 2 runtime scripts from `pack` with per-mod error isolation for community mods.
    ///
    /// Hook tables, `rw.state`, deterministic `ChaCha8Rng`, and per-mod globals are snapshotted
    /// before each mod's script sequence so if any script of a mod fails, ALL hooks, `rw.state`
    /// mutations, RNG draws, and globals produced by that mod's earlier scripts are rolled back
    /// cleanly and its remaining scripts are skipped.
    /// Errors in `"core"` still return `Err`; errors in non-`"core"` mods are returned as
    /// [`ModDiagnostic`] entries without preventing healthy mods from running.
    ///
    /// # Errors
    /// Returns [`ModError`] if a `"core"` runtime script fails, if rollback restoration fails
    /// (corrupting VM state), or if the VM is already poisoned by a prior rollback failure.
    pub fn load_mod_pack_isolated(
        &mut self,
        pack: &LoadedModPack,
    ) -> Result<Vec<ModDiagnostic>, ModError> {
        self.ensure_state_healthy("core")?;
        self.bind_mod_pack_names(pack);
        let mut diagnostics = Vec::new();
        let mut failed_mods: BTreeSet<String> = BTreeSet::new();
        let mut mod_snapshots: BTreeMap<String, (HookRegistrySnapshot, bool)> = BTreeMap::new();
        let mut active_rollback: Option<IsolatedModRollback> = None;

        for script in &pack.runtime_scripts {
            if failed_mods.contains(&script.mod_id) {
                continue;
            }
            if !mod_snapshots.contains_key(&script.mod_id) {
                let hook_snap = self
                    .hooks
                    .try_borrow()
                    .map_or_else(|_| HookRegistrySnapshot::default(), |reg| reg.snapshot());
                let had_env = self.mod_envs.contains_key(&script.mod_id);
                mod_snapshots.insert(script.mod_id.clone(), (hook_snap, had_env));
            }
            if script.mod_id != "core"
                && active_rollback
                    .as_ref()
                    .is_none_or(|rb| rb.mod_id != script.mod_id)
            {
                drop(active_rollback.take());
                match self.snapshot_script_state() {
                    Ok(undo) => {
                        active_rollback = Some(IsolatedModRollback {
                            mod_id: script.mod_id.clone(),
                            rng: self.rng.borrow().clone(),
                            undo,
                        });
                    }
                    Err(snap_err) => {
                        tracing::warn!(
                            mod_id = %script.mod_id,
                            script = %script.relative_path,
                            error = %snap_err,
                            "skipping isolated community mod script because rollback snapshot capture failed"
                        );
                        failed_mods.insert(script.mod_id.clone());
                        diagnostics.push(ModDiagnostic {
                            mod_id: script.mod_id.clone(),
                            message: format!(
                                "runtime script '{}': skipped because isolation rollback snapshot could not be captured: {snap_err}",
                                script.relative_path
                            ),
                            skipped: true,
                        });
                        continue;
                    }
                }
            }

            if let Err(err) = self.load_isolated_script(script, active_rollback.as_mut()) {
                let diag = self.rollback_isolated_script_failure(
                    script,
                    err,
                    mod_snapshots.get(&script.mod_id).copied(),
                    active_rollback.take(),
                )?;
                failed_mods.insert(script.mod_id.clone());
                diagnostics.push(diag);
            }
        }
        Ok(diagnostics)
    }

    /// Evaluates a sandboxed Luau expression returning a boolean (primarily for diagnostics/tests).
    ///
    /// # Errors
    /// Returns [`ModError`] if the expression fails, trips sandbox safety limits, or VM
    /// rollback previously failed.
    pub fn eval_bool(&mut self, mod_id: &str, expr: &str) -> Result<bool, ModError> {
        self.ensure_state_healthy(mod_id)?;
        let prepared = prepare_sandboxed_source(mod_id, expr)?;
        let (env, _, _) = self.resolve_mod_env(mod_id)?;
        self.guard.arm(self.config.instruction_limit);
        let result = self
            .lua
            .load(&prepared)
            .set_name(format!("@{mod_id}/eval.luau"))
            .set_environment(env)
            .eval::<bool>();
        self.guard.disarm();
        if self.guard.is_tripped() {
            return Err(ModError::InstructionLimitExceeded {
                mod_id: mod_id.to_owned(),
                limit: self.config.instruction_limit,
            });
        }
        result.map_err(|err| {
            translate_lua_error(mod_id, &self.lua, Some(&self.guard), self.config, &err)
        })
    }

    /// Evaluates a sandboxed Luau expression returning a string (primarily for diagnostics/tests).
    ///
    /// # Errors
    /// Returns [`ModError`] if the expression fails, trips sandbox safety limits, or VM
    /// rollback previously failed.
    pub fn eval_string(&mut self, mod_id: &str, expr: &str) -> Result<String, ModError> {
        self.ensure_state_healthy(mod_id)?;
        let prepared = prepare_sandboxed_source(mod_id, expr)?;
        let (env, _, _) = self.resolve_mod_env(mod_id)?;
        self.guard.arm(self.config.instruction_limit);
        let result = self
            .lua
            .load(&prepared)
            .set_name(format!("@{mod_id}/eval.luau"))
            .set_environment(env)
            .eval::<String>();
        self.guard.disarm();
        if self.guard.is_tripped() {
            return Err(ModError::InstructionLimitExceeded {
                mod_id: mod_id.to_owned(),
                limit: self.config.instruction_limit,
            });
        }
        result.map_err(|err| {
            translate_lua_error(mod_id, &self.lua, Some(&self.guard), self.config, &err)
        })
    }

    /// Resets per-tick profiler counters (`last_tick_us`) at the start of a simulation tick
    /// before `on_spawn`/`on_damage`/`on_death`/`on_fire`/`on_ability`/`on_tick` execute.
    pub fn begin_tick_profile(&mut self) {
        for stats in self.profiler.values_mut() {
            stats.last_tick_us = 0;
        }
        self.last_profiled_tick = None;
    }

    fn maybe_reset_tick_profiler(&mut self, tick: Tick) {
        if self.last_profiled_tick != Some(tick) {
            for stats in self.profiler.values_mut() {
                stats.last_tick_us = 0;
            }
            self.last_profiled_tick = Some(tick);
        }
    }

    /// Returns per-mod profiler metrics (`µs/tick`, peak, hook call counts, errors).
    #[must_use]
    pub fn profiler_stats(&self) -> &BTreeMap<String, ModProfilerStats> {
        &self.profiler
    }

    /// Advances the deterministic runtime RNG by one `u32` (matching `rw.rng_next_u32()`).
    #[must_use]
    pub fn rng_next_u32(&mut self) -> u32 {
        self.rng
            .try_borrow_mut()
            .map_or(0, |mut state| state.next_u32())
    }

    fn build_event_table_with_gc_recovery<F>(
        &mut self,
        hook_name: &'static str,
        builder: F,
    ) -> Result<Table, DispatchReport>
    where
        F: Fn(&Lua) -> mlua::Result<Table>,
    {
        match builder(&self.lua) {
            Ok(tbl) => Ok(tbl),
            Err(first_err) => {
                // Reclaim transient Luau garbage so temporary GC pressure never permanently
                // locks out event hook dispatch.
                let _ = self.lua.gc_collect();
                match builder(&self.lua) {
                    Ok(tbl) => Ok(tbl),
                    Err(err) => {
                        let translated = translate_lua_error(
                            "runtime",
                            &self.lua,
                            Some(&self.guard),
                            self.config,
                            &err,
                        );
                        tracing::warn!(
                            hook = hook_name,
                            first_error = %first_err,
                            error = %translated,
                            "Luau event table allocation failed even after gc_collect()"
                        );
                        let mut report = DispatchReport::default();
                        report.errors.push(HookError {
                            mod_id: String::from("runtime"),
                            hook_name,
                            error: translated,
                        });
                        Err(report)
                    }
                }
            }
        }
    }

    /// Dispatches `rw.on_spawn` hooks.
    pub fn dispatch_spawn(
        &mut self,
        bridge: &dyn SimModBridge,
        event: SpawnEvent,
    ) -> DispatchReport {
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_spawn", |lua| build_spawn_event(lua, event))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.spawn, None);
        self.run_hooks(bridge, "on_spawn", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_death` hooks.
    pub fn dispatch_death(
        &mut self,
        bridge: &dyn SimModBridge,
        event: DeathEvent,
    ) -> DispatchReport {
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_death", |lua| build_death_event(lua, event))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.death, None);
        self.run_hooks(bridge, "on_death", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_damage` hooks.
    pub fn dispatch_damage(
        &mut self,
        bridge: &dyn SimModBridge,
        event: DamageEvent,
    ) -> DispatchReport {
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_damage", |lua| build_damage_event(lua, event))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.damage, None);
        self.run_hooks(bridge, "on_damage", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_fire` hooks.
    pub fn dispatch_fire(&mut self, bridge: &dyn SimModBridge, event: FireEvent) -> DispatchReport {
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_fire", |lua| build_fire_event(lua, event))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.fire, None);
        self.run_hooks(bridge, "on_fire", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_ability` hooks.
    pub fn dispatch_ability(
        &mut self,
        bridge: &dyn SimModBridge,
        event: AbilityEvent,
    ) -> DispatchReport {
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_ability", |lua| build_ability_event(lua, event))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.ability, None);
        self.run_hooks(bridge, "on_ability", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_capture` hooks.
    pub fn dispatch_capture(
        &mut self,
        bridge: &dyn SimModBridge,
        event: CaptureEvent,
    ) -> DispatchReport {
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_capture", |lua| build_capture_event(lua, event))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.capture, None);
        self.run_hooks(bridge, "on_capture", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_build_complete` hooks when construction or production completes.
    pub fn dispatch_build_complete(
        &mut self,
        bridge: &dyn SimModBridge,
        event: BuildCompleteEvent,
    ) -> DispatchReport {
        let event_tbl = match self.build_event_table_with_gc_recovery("on_build_complete", |lua| {
            build_build_complete_event(lua, event)
        }) {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.build_complete, None);
        self.run_hooks(bridge, "on_build_complete", &hooks, &event_tbl)
    }

    /// Dispatches `rw.on_match_start` hooks at match initialization.
    pub fn dispatch_match_start(
        &mut self,
        bridge: &dyn SimModBridge,
        event: MatchStartEvent,
    ) -> DispatchReport {
        let event_tbl = match self.build_event_table_with_gc_recovery("on_match_start", |lua| {
            build_match_start_event(lua, event)
        }) {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        let hooks = self.snapshot_hooks(|r| &r.match_start, None);
        self.run_hooks(bridge, "on_match_start", &hooks, &event_tbl)
    }

    /// Dispatches periodic hooks and exact mode payouts at the absolute simulation tick.
    pub fn dispatch_tick(&mut self, bridge: &dyn SimModBridge, tick: Tick) -> DispatchReport {
        self.maybe_reset_tick_profiler(tick);
        // Standalone hosts can set mode_active directly while loading a pack.
        let schedule = self.active_schedule.unwrap_or_else(|| {
            self.game_mode_active()
                .and_then(|id| GameModeProto::find(&self.game_modes, &id))
                .map(|m| m.schedule)
                .unwrap_or_default()
        });
        let due = ModeSchedule {
            dividend: schedule.dividend.filter(|s| s.due(tick.0)),
            escalation: schedule.escalation.filter(|s| s.due(tick.0)),
        };
        let hooks = self.snapshot_hooks(|r| &r.tick, Some((tick, due != ModeSchedule::default())));
        if hooks.is_empty() {
            return DispatchReport::default();
        }
        let event_tbl = match self
            .build_event_table_with_gc_recovery("on_tick", |lua| build_tick_event(lua, tick, due))
        {
            Ok(tbl) => tbl,
            Err(report) => return report,
        };
        self.run_hooks(bridge, "on_tick", &hooks, &event_tbl)
    }

    /// Computes the deterministic digest of persistent state, registered callbacks and RNG.
    /// A failed read emits a diagnostic and a reserved failure digest. Use
    /// [`Self::try_mod_state_hash`] to handle errors directly.
    #[must_use]
    pub fn mod_state_hash(&self) -> [u8; 32] {
        self.try_mod_state_hash().unwrap_or_else(|err| {
            tracing::error!(error = %err, "incomplete script state digest");
            *blake3::hash(b"rw-mod-state-incomplete").as_bytes()
        })
    }

    /// Computes a digest only if the entire state graph can be read.
    ///
    /// # Errors
    /// Returns an error for unavailable state or an exceeded traversal budget.
    pub fn try_mod_state_hash(&self) -> Result<[u8; 32], ModError> {
        self.state_digest()
            .map_err(|err| translate_lua_error("runtime", &self.lua, None, self.config, &err))
    }

    fn state_digest(&self) -> mlua::Result<[u8; 32]> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"rw-mod-state-v2");
        let rng = self.rng.try_borrow().map_err(mlua::Error::external)?;
        hasher.update(&rng.seed.to_le_bytes());
        hasher.update(&rng.rng.get_word_pos().to_le_bytes());
        hasher.update(&rng.calls.to_le_bytes());

        let state_tbl = self.lua.registry_value(&self.state_table_key)?;
        let mut mod_locals = Vec::with_capacity(self.mod_envs.len());
        for (mod_id, entry) in &self.mod_envs {
            mod_locals.push((mod_id.as_str(), self.lua.registry_value(&entry.locals)?));
        }
        let reg = self.hooks.try_borrow().map_err(mlua::Error::external)?;
        let mut hooks = Vec::with_capacity(reg.total_len());
        for (kind, group) in [
            &reg.spawn,
            &reg.death,
            &reg.damage,
            &reg.fire,
            &reg.ability,
            &reg.capture,
            &reg.build_complete,
            &reg.match_start,
            &reg.tick,
        ]
        .into_iter()
        .enumerate()
        {
            for hook in group {
                hooks.push((
                    kind,
                    hook.mod_id.as_str(),
                    hook.interval_ticks,
                    self.lua.registry_value(&hook.func)?,
                ));
            }
        }
        hash_runtime_state_and_mod_envs(
            state_tbl,
            &self.getters,
            &hooks,
            &mod_locals,
            &self.cfunc_names,
            &mut hasher,
        )?;
        Ok(*hasher.finalize().as_bytes())
    }

    fn validate_commit(&self) -> mlua::Result<()> {
        let state = self.lua.registry_value::<Table>(&self.state_table_key)?;
        if state.is_readonly() || state.metatable().is_some() {
            return Err(mlua::Error::runtime(
                "shared rw.state must remain writable and have no metatable",
            ));
        }
        self.state_digest().map(|_| ())
    }

    fn snapshot_hooks(
        &self,
        selector: impl FnOnce(&HookRegistry) -> &[RegisteredHook],
        tick_filter: Option<(Tick, bool)>,
    ) -> Vec<(String, Function)> {
        let Ok(reg) = self.hooks.try_borrow() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in selector(&reg) {
            if let Some((tick, payout)) = tick_filter
                && !entry
                    .interval_ticks
                    .map_or(payout, |period| tick.0.is_multiple_of(period))
            {
                continue;
            }
            if let Ok(func) = self.lua.registry_value::<Function>(&entry.func) {
                out.push((entry.mod_id.clone(), func));
            }
        }
        out
    }

    fn call_transaction(
        &self,
        bridge: &dyn SimModBridge,
        caller: &str,
        func: &Function,
        event: &Table,
        mutations: &RefCell<MutationBuffer>,
    ) -> mlua::Result<()> {
        if self.restore_failed.get() {
            return Err(mlua::Error::runtime(
                "failed to restore script state: runtime reload required",
            ));
        }
        let undo = self.snapshot_script_state()?;
        let rng = self.rng.borrow().clone();
        self.undo.replace(Some(undo));
        let result = self.lua.scope(|scope| {
            let ctx = scope.create_userdata(ScopedHookContext {
                caller,
                bridge,
                registry_cache: &self.registry_cache,
                mutations,
                players: OnceCell::new(),
                tick: bridge.current_tick(),
            })?;
            func.call::<()>((ctx, event.clone()))
        });
        self.guard.disarm();
        let undo = self.undo.take();
        let result = result.and_then(|()| match undo.as_ref().and_then(UndoLog::capture_error) {
            Some(error) => Err(error),
            None if self.guard.is_tripped() => Ok(()),
            None => self.validate_commit(),
        });
        if result.is_err() || self.guard.is_tripped() {
            self.rng.replace(rng);
            if let Some(log) = undo {
                log.restore(&self.lua)
                    .inspect_err(|_| self.restore_failed.set(true))?;
            }
        }
        result
    }

    fn run_hooks(
        &mut self,
        bridge: &dyn SimModBridge,
        hook_name: &'static str,
        hooks: &[(String, Function)],
        event_tbl: &Table,
    ) -> DispatchReport {
        let mut report = DispatchReport::default();
        let tick = bridge.current_tick();
        self.maybe_reset_tick_profiler(tick);
        let mut dispatch_bytes: usize = 0;

        // Ensure hook registration stays strictly closed throughout event dispatch.
        self.registration_open.set(false);

        for (mod_id, func) in hooks {
            let remaining_items = MAX_MUTATIONS_PER_DISPATCH
                .saturating_sub(report.mutations.len() + report.player_credits.len())
                .min(MAX_MUTATIONS_PER_HOOK);
            let remaining_bytes = MAX_MUTATION_BYTES_PER_DISPATCH
                .saturating_sub(dispatch_bytes)
                .min(MAX_MUTATION_BYTES_PER_HOOK);
            let hook_mutations =
                RefCell::new(MutationBuffer::new(remaining_items, remaining_bytes));

            let start = Instant::now();
            self.guard.arm(self.config.instruction_limit);

            let call_res = if self.exhausted.get(mod_id) == Some(&tick) {
                Err(mlua::Error::MemoryError(
                    "mod exhausted the sandbox allocation limit".into(),
                ))
            } else {
                self.call_transaction(bridge, mod_id, func, event_tbl, &hook_mutations)
            };
            self.guard.disarm();
            let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);

            let stats = self.profiler.entry(mod_id.clone()).or_default();
            stats.hook_calls = stats.hook_calls.saturating_add(1);
            stats.total_us = stats.total_us.saturating_add(elapsed_us);
            stats.last_tick_us = stats.last_tick_us.saturating_add(elapsed_us);
            stats.peak_us = stats.peak_us.max(elapsed_us);

            // Check `guard.is_tripped()` EVEN ON `Ok(())` so `pcall`/`xpcall` can never
            // swallow `InstructionLimitExceeded` or commit partial mutations!
            if self.guard.is_tripped() {
                stats.errors = stats.errors.saturating_add(1);
                let error = ModError::InstructionLimitExceeded {
                    mod_id: mod_id.clone(),
                    limit: self.config.instruction_limit,
                };
                tracing::warn!(
                    mod_id = %mod_id,
                    hook = hook_name,
                    error = %error,
                    "Luau hook exceeded instruction budget; partial mutations rolled back"
                );
                report.errors.push(HookError {
                    mod_id: mod_id.clone(),
                    hook_name,
                    error,
                });
                continue;
            }

            match call_res {
                Ok(()) => {
                    let committed = hook_mutations.into_inner();
                    dispatch_bytes = dispatch_bytes.saturating_add(committed.bytes);
                    report.mutations.extend(committed.items);
                    report.player_credits.extend(committed.player_credits);
                }
                Err(err) => {
                    stats.errors = stats.errors.saturating_add(1);
                    let translated = translate_lua_error(
                        mod_id,
                        &self.lua,
                        Some(&self.guard),
                        self.config,
                        &err,
                    );
                    // A hook that exhausted the VM must not repeatedly
                    // starve other subscribers. Retry on the next simulation tick.
                    if matches!(translated, ModError::MemoryLimitExceeded { .. }) {
                        self.exhausted.insert(mod_id.clone(), tick);
                    }
                    tracing::warn!(
                        mod_id = %mod_id,
                        hook = hook_name,
                        error = %translated,
                        "Luau hook execution failed; partial mutations rolled back"
                    );
                    report.errors.push(HookError {
                        mod_id: mod_id.clone(),
                        hook_name,
                        error: translated,
                    });
                }
            }
        }

        report
    }
}

fn install_rw_api(
    lua: &Lua,
    rng: &Rc<RefCell<RngState>>,
    hooks: &Rc<RefCell<HookRegistry>>,
    active_mod: &Rc<RefCell<String>>,
    registration_open: &Rc<Cell<bool>>,
    sorted_pairs: Function,
    state_tbl: Table,
) -> mlua::Result<(RegistryKey, Table)> {
    let rw = lua.create_table()?;

    // Persistent mod state table hashed by `mod_state_hash()`.
    let state_table_key = lua.create_registry_value(state_tbl.clone())?;
    rw.set("state", state_tbl)?;

    // Deterministic sorted table iteration.
    rw.set("sorted_pairs", sorted_pairs)?;

    // Deterministic ChaCha8Rng bindings.
    {
        let rng_ref = Rc::clone(rng);
        let next_u32 = lua.create_function(move |_, ()| {
            let mut state = rng_ref
                .try_borrow_mut()
                .map_err(|_| mlua::Error::runtime("re-entrant RNG borrow"))?;
            Ok(state.next_u32())
        })?;
        rw.set("rng_next_u32", next_u32)?;
    }

    {
        let rng_ref = Rc::clone(rng);
        let rng_range = lua.create_function(move |_, (min, max): (i64, i64)| {
            let mut state = rng_ref
                .try_borrow_mut()
                .map_err(|_| mlua::Error::runtime("re-entrant RNG borrow"))?;
            state.next_range_i64(min, max).ok_or_else(|| {
                mlua::Error::runtime(format!("rw.rng_range: invalid bounds ({min}, {max})"))
            })
        })?;
        rw.set("rng_range", rng_range)?;
    }

    // Event hook registrations (strictly gated to script load window + bounded count caps).
    install_hook_registrations(lua, &rw, hooks, active_mod, registration_open)?;

    // Freeze `rw` namespace table so mods cannot replace `rw.state`, attach a malicious
    // `__index` metatable, or tamper with deterministic RNG / hook registration functions.
    // (`rw.state` itself remains mutable for persistent mod state storage.)
    rw.set_readonly(true);
    Ok((state_table_key, rw))
}

#[allow(clippy::too_many_lines)]
fn install_hook_registrations(
    lua: &Lua,
    rw: &Table,
    hooks: &Rc<RefCell<HookRegistry>>,
    active_mod: &Rc<RefCell<String>>,
    registration_open: &Rc<Cell<bool>>,
) -> mlua::Result<()> {
    register_simple_hook(
        lua,
        rw,
        "on_spawn",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.spawn,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_death",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.death,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_damage",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.damage,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_fire",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.fire,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_ability",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.ability,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_capture",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.capture,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_build_complete",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.build_complete,
    )?;
    register_simple_hook(
        lua,
        rw,
        "on_match_start",
        hooks,
        active_mod,
        registration_open,
        |r| &mut r.match_start,
    )?;

    let hooks_ref = Rc::clone(hooks);
    let mod_ref = Rc::clone(active_mod);
    let open_ref = Rc::clone(registration_open);
    let register_tick = move |lua: &Lua, interval: Option<u64>, func: Function| {
        if !open_ref.get() {
            return Err(mlua::Error::runtime(
                "rw.on_tick: hooks may only be registered during mod script load",
            ));
        }
        if interval == Some(0) {
            return Err(mlua::Error::runtime(
                "rw.on_tick: interval_ticks must be >= 1",
            ));
        }
        let mod_id = mod_ref
            .try_borrow()
            .map_or_else(|_| String::from("unknown"), |s| s.clone());
        let mut reg = hooks_ref
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant hook registration"))?;
        enforce_hook_registration_caps(&reg, &mod_id)?;
        let key = lua.create_registry_value(func)?;
        reg.tick.push(RegisteredHook {
            mod_id,
            func: key,
            interval_ticks: interval,
        });
        Ok(())
    };
    let periodic = register_tick.clone();
    rw.set(
        "on_tick",
        lua.create_function(move |lua, (interval, func): (u64, Function)| {
            periodic(lua, Some(interval), func)
        })?,
    )?;
    rw.set(
        "on_mode_payout",
        lua.create_function(move |lua, func: Function| register_tick(lua, None, func))?,
    )
}

fn enforce_hook_registration_caps(reg: &HookRegistry, mod_id: &str) -> mlua::Result<()> {
    if reg.total_len() >= MAX_TOTAL_HOOKS {
        return Err(mlua::Error::runtime(format!(
            "global hook registration cap ({MAX_TOTAL_HOOKS}) exceeded"
        )));
    }
    if reg.count_for_mod(mod_id) >= MAX_HOOKS_PER_MOD {
        return Err(mlua::Error::runtime(format!(
            "mod '{mod_id}' exceeded per-mod hook registration cap ({MAX_HOOKS_PER_MOD})"
        )));
    }
    Ok(())
}

fn register_simple_hook(
    lua: &Lua,
    rw: &Table,
    name: &'static str,
    hooks: &Rc<RefCell<HookRegistry>>,
    active_mod: &Rc<RefCell<String>>,
    registration_open: &Rc<Cell<bool>>,
    select: fn(&mut HookRegistry) -> &mut Vec<RegisteredHook>,
) -> mlua::Result<()> {
    let hooks_ref = Rc::clone(hooks);
    let mod_ref = Rc::clone(active_mod);
    let open_ref = Rc::clone(registration_open);
    let func = lua.create_function(move |lua, callback: Function| {
        if !open_ref.get() {
            return Err(mlua::Error::runtime(format!(
                "rw.{name}: hooks may only be registered during mod script load"
            )));
        }
        let mod_id = mod_ref
            .try_borrow()
            .map_or_else(|_| String::from("unknown"), |s| s.clone());
        let mut reg = hooks_ref
            .try_borrow_mut()
            .map_err(|_| mlua::Error::runtime("re-entrant hook registration"))?;
        enforce_hook_registration_caps(&reg, &mod_id)?;
        let key = lua.create_registry_value(callback)?;
        select(&mut reg).push(RegisteredHook {
            mod_id,
            func: key,
            interval_ticks: Some(1),
        });
        Ok(())
    })?;
    rw.set(name, func)
}

fn unit_id_to_lua(lua: &Lua, unit: UnitId) -> mlua::Result<Table> {
    let tbl = lua.create_table_with_capacity(0, 2)?;
    tbl.set("index", unit.index)?;
    tbl.set("generation", unit.generation)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn vec2_to_lua(lua: &Lua, pos: Vec2Fx) -> mlua::Result<Table> {
    let tbl = lua.create_table_with_capacity(0, 2)?;
    tbl.set("x", pos.x.to_f64())?;
    tbl.set("y", pos.y.to_f64())?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn parse_unit_id(val: &Value) -> mlua::Result<UnitId> {
    match val {
        Value::Table(tbl) => {
            let index: u32 = tbl.get("index")?;
            let generation: u32 = tbl.get::<Option<u32>>("generation")?.unwrap_or(1);
            Ok(UnitId::new(index, generation))
        }
        other => Err(mlua::Error::runtime(format!(
            "expected unit handle table {{ index, generation }}, got {}",
            other.type_name()
        ))),
    }
}

fn parse_unit_filter(tbl: &Table, this: &ScopedHookContext<'_>) -> mlua::Result<UnitFilter> {
    let team = tbl.get::<Option<u8>>("team")?.map(TeamId);
    let exclude_team = tbl.get::<Option<u8>>("exclude_team")?.map(TeamId);
    let domain = match tbl.get::<Option<String>>("domain")? {
        Some(raw) => Some(
            parse_move_domain(&raw, "UnitFilter.domain")
                .map_err(|e| mlua::Error::runtime(e.to_string()))?,
        ),
        None => None,
    };
    let unit_type = match tbl.get::<Value>("unit_type")? {
        Value::Nil => None,
        other => Some(resolve_lua_unit_type(this, &other)?),
    };
    let min_hp = tbl.get::<Option<i32>>("min_hp")?;
    let max_hp = tbl.get::<Option<i32>>("max_hp")?;
    Ok(UnitFilter {
        team,
        exclude_team,
        domain,
        unit_type,
        min_hp,
        max_hp,
    })
}

fn build_spawn_event(lua: &Lua, event: SpawnEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("unit", unit_id_to_lua(lua, event.unit)?)?;
    tbl.set("unit_type", event.unit_type.0)?;
    tbl.set("team", event.team.0)?;
    tbl.set("position", vec2_to_lua(lua, event.position)?)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_death_event(lua: &Lua, event: DeathEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("unit", unit_id_to_lua(lua, event.unit)?)?;
    tbl.set("unit_type", event.unit_type.0)?;
    tbl.set("team", event.team.0)?;
    if let Some(killer) = event.killer {
        tbl.set("killer", unit_id_to_lua(lua, killer)?)?;
    }
    tbl.set("position", vec2_to_lua(lua, event.position)?)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_damage_event(lua: &Lua, event: DamageEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("target", unit_id_to_lua(lua, event.target)?)?;
    if let Some(attacker) = event.attacker {
        tbl.set("attacker", unit_id_to_lua(lua, attacker)?)?;
    }
    tbl.set("amount", event.amount)?;
    if let Some(weapon) = event.weapon {
        tbl.set("weapon", weapon.0)?;
    }
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_fire_event(lua: &Lua, event: FireEvent) -> mlua::Result<Table> {
    use rw_types::ProjectileKind;
    let tbl = lua.create_table()?;
    tbl.set("unit", unit_id_to_lua(lua, event.unit)?)?;
    tbl.set("weapon", event.weapon.0)?;
    tbl.set(
        "kind",
        match event.kind {
            ProjectileKind::Ballistic => "ballistic",
            ProjectileKind::Homing => "homing",
            ProjectileKind::Beam => "beam",
            ProjectileKind::InstantHit => "instant_hit",
            ProjectileKind::Nuke => "nuke",
            ProjectileKind::AntiNuke => "anti_nuke",
        },
    )?;
    if let Some(target) = event.target_unit {
        tbl.set("target_unit", unit_id_to_lua(lua, target)?)?;
    }
    tbl.set("target_point", vec2_to_lua(lua, event.target_point)?)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_ability_event(lua: &Lua, event: AbilityEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("caster", unit_id_to_lua(lua, event.caster)?)?;
    tbl.set("team", event.team.0)?;
    tbl.set("ability", event.ability.0)?;
    let p = event.parameters;
    tbl.set("effect", p.effect.as_str())?;
    tbl.set("range", p.range.to_f64())?;
    tbl.set("effect_amount", p.amount)?;
    tbl.set("effect_radius", p.radius.to_f64())?;
    tbl.set("shield_damage_mult_pct", p.shield_damage_mult_pct)?;
    tbl.set("energy_cost", p.energy_cost)?;
    tbl.set("cooldown_ticks", p.cooldown_ticks)?;
    tbl.set("cast_ticks", p.cast_ticks)?;
    tbl.set("spawn_count", p.spawn_count)?;
    if let Some(point) = event.target_point {
        tbl.set("target_point", vec2_to_lua(lua, point)?)?;
    }
    if let Some(target) = event.target_unit {
        tbl.set("target_unit", unit_id_to_lua(lua, target)?)?;
    }
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_capture_event(lua: &Lua, event: CaptureEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("unit", unit_id_to_lua(lua, event.unit)?)?;
    tbl.set("previous_team", event.previous_team.0)?;
    tbl.set("new_team", event.new_team.0)?;
    tbl.set("position", vec2_to_lua(lua, event.position)?)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_build_complete_event(lua: &Lua, event: BuildCompleteEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("unit", unit_id_to_lua(lua, event.unit)?)?;
    tbl.set("unit_type", event.unit_type.0)?;
    tbl.set("team", event.team.0)?;
    if let Some(builder) = event.builder {
        tbl.set("builder", unit_id_to_lua(lua, builder)?)?;
    }
    tbl.set("position", vec2_to_lua(lua, event.position)?)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_match_start_event(lua: &Lua, event: MatchStartEvent) -> mlua::Result<Table> {
    let tbl = lua.create_table()?;
    tbl.set("tick", event.tick.0)?;
    tbl.set("map_width", event.map_width)?;
    tbl.set("map_height", event.map_height)?;
    tbl.set("team_count", event.team_count)?;
    tbl.set_readonly(true);
    Ok(tbl)
}

fn build_tick_event(lua: &Lua, tick: Tick, due: ModeSchedule) -> mlua::Result<Table> {
    let tbl = lua.create_table_with_capacity(0, 1)?;
    tbl.set("tick", tick.0)?;
    if let Some(s) = due.dividend {
        tbl.set("dividend_interval_ticks", s.interval.get())?;
        tbl.set("dividend_credits", s.credits)?;
    }
    if let Some(s) = due.escalation {
        tbl.set("sudden_death_tick", s.first_tick)?;
        tbl.set("escalation_interval_ticks", s.interval.get())?;
        tbl.set("escalation_credit_bonus", s.credits)?;
    }
    tbl.set_readonly(true);
    Ok(tbl)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::LoadedRuntimeScript;
    use rw_types::BakedRegistry;

    struct NullBridge;

    impl SimModBridge for NullBridge {
        fn current_tick(&self) -> Tick {
            Tick(1)
        }
        fn units_in_radius(&self, _: Vec2Fx, _: Fixed, _: Option<UnitFilter>) -> Vec<UnitId> {
            Vec::new()
        }
        fn unit_hp(&self, _: UnitId) -> Option<i32> {
            None
        }
        fn team_credits(&self, _: TeamId) -> i32 {
            0
        }
    }

    fn empty_pack(runtime_scripts: Vec<LoadedRuntimeScript>) -> LoadedModPack {
        let registry = BakedRegistry::bake(vec![], vec![], vec![], vec![]).unwrap();
        LoadedModPack {
            registry,
            manifests: vec![],
            game_modes: vec![],
            unit_turrets: BTreeMap::new(),
            unit_ids_by_name: BTreeMap::new(),
            weapon_ids_by_name: BTreeMap::new(),
            ability_ids_by_name: BTreeMap::new(),
            runtime_scripts,
            bundle_hash: [0; 32],
            mod_diagnostics: vec![],
            unit_sprites: BTreeMap::new(),
            turret_sprites: BTreeMap::new(),
            weapon_sfx: BTreeMap::new(),
            mod_maps: vec![],
        }
    }

    fn script(mod_id: &str, src: &str) -> LoadedRuntimeScript {
        LoadedRuntimeScript {
            mod_id: mod_id.to_owned(),
            relative_path: format!("scripts/{mod_id}.luau"),
            source: src.to_owned(),
            content_hash: [0; 32],
        }
    }

    fn install_fault_injecting_equal(rt: &mut LuauRuntime, fail_flag: Rc<Cell<bool>>) {
        let orig = rt.equal.clone();
        rt.equal = rt
            .lua
            .create_function(move |_, (a, b): (Value, Value)| {
                if fail_flag.get() {
                    return Err(mlua::Error::runtime("injected undo restore failure"));
                }
                orig.call::<bool>((a, b))
            })
            .unwrap();
    }

    fn assert_all_entry_points_fail_closed(rt: &mut LuauRuntime) {
        let empty = empty_pack(vec![]);
        for res in [
            rt.load_mod_script("core", "rw.state.x = 1"),
            rt.load_mod_script("other", "rw.state.x = 1"),
            rt.load_mod_pack(&empty),
            rt.load_mod_pack_isolated(&empty).map(|_| ()),
            rt.eval_bool("core", "return true").map(|_| ()),
            rt.eval_string("core", "return 'ok'").map(|_| ()),
            rt.seed_game_mode_state("standard_skirmish").map(|_| ()),
        ] {
            let err = res.expect_err("entry point must fail closed once restore_failed is set");
            assert!(
                matches!(err, ModError::ScriptError { ref message, .. } if message.contains("runtime reload required")),
                "unexpected fail-closed error: {err:?}"
            );
        }
        let report = rt.dispatch_tick(&NullBridge, Tick(1));
        assert_eq!(report.errors.len(), 1);
        assert!(
            matches!(report.errors[0].error, ModError::ScriptError { ref message, .. } if message.contains("runtime reload required")),
            "dispatch_tick must fail closed once restore_failed is set: {:?}",
            report.errors
        );
    }

    #[test]
    fn p3dm003_restore_failure_in_load_mod_script_latches_and_fails_closed() {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
        let fail_equal = Rc::new(Cell::new(false));
        install_fault_injecting_equal(&mut rt, Rc::clone(&fail_equal));

        rt.load_mod_script(
            "core",
            "local counter = 0\nrw.state.bump = function() counter += 1 end\nrw.on_tick(1, function() end)",
        )
        .unwrap();

        fail_equal.set(true);
        let err = rt
            .load_mod_script("bad_mod", "rw.state.bump()\nerror('mod boom')")
            .expect_err("rollback restore failure must propagate");
        assert!(
            err.to_string().contains("injected undo restore failure"),
            "unexpected error: {err}"
        );
        assert!(
            rt.restore_failed.get(),
            "load_mod_script must latch restore_failed on UndoLog::restore failure"
        );
        assert_all_entry_points_fail_closed(&mut rt);
    }

    #[test]
    fn p3dm003_restore_failure_in_load_mod_pack_isolated_latches_and_aborts_remaining_mods() {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
        let fail_equal = Rc::new(Cell::new(false));
        install_fault_injecting_equal(&mut rt, Rc::clone(&fail_equal));

        rt.load_mod_script(
            "core",
            "local counter = 0\nrw.state.bump = function() counter += 1 end\nrw.on_tick(1, function() end)",
        )
        .unwrap();

        let pack = empty_pack(vec![
            script("mod_bad", "rw.state.bump()\nerror('isolated boom')"),
            script("mod_after", "rw.state.after_ran = true"),
        ]);

        fail_equal.set(true);
        let err = rt
            .load_mod_pack_isolated(&pack)
            .expect_err("isolated rollback restore failure must abort with Err");
        assert!(
            matches!(err, ModError::ScriptError { ref mod_id, ref message }
                if mod_id == "mod_bad"
                    && message.contains("failed to restore script state")
                    && message.contains("injected undo restore failure")),
            "unexpected isolated restore failure error: {err:?}"
        );
        assert!(
            rt.restore_failed.get(),
            "load_mod_pack_isolated must latch restore_failed on UndoLog::restore failure"
        );

        let state_tbl = rt.lua.registry_value::<Table>(&rt.state_table_key).unwrap();
        let after_ran: Option<bool> = state_tbl.raw_get("after_ran").unwrap();
        assert_eq!(
            after_ran, None,
            "subsequent community mod MUST NOT execute after rollback restoration failed"
        );
        assert_all_entry_points_fail_closed(&mut rt);
    }
}
