//! Deterministic mod hook interface (`ModEventSink`) for `rw-modding` integration.
//!
//! Sandboxed Luau scripts observe simulation lifecycle events through a read-only
//! [`SimWorldView`] and append deterministic [`ModMutation`] records that [`crate::SimWorld`]
//! applies in canonical order at the end of the hook phase.

use std::collections::BTreeSet;

use rw_types::{
    AbilityId, BakedRegistry, Fixed, MoveDomain, PlayerControl, PlayerId, PlayerSlot, TeamId,
    TerrainKind, Tick, UnitId, UnitTypeId, Vec2Fx, WeaponId,
};

use crate::arena::UnitArena;
use crate::events::{
    AbilityUsedEvent, DamageEvent, ProductionCompletedEvent, UnitCapturedEvent, UnitDeathEvent,
    UnitSpawnedEvent, WeaponFiredEvent,
};
use crate::map::MapData;
use crate::spatial::SpatialGrid;
use crate::unit::UnitState;

/// Deterministic mutation requested by a mod hook callback.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModMutation {
    /// Spawn a new unit at `pos` for `team`.
    SpawnUnit {
        /// Owning team.
        team: TeamId,
        /// Prototype ID.
        unit_type: UnitTypeId,
        /// World position.
        pos: Vec2Fx,
    },
    /// Apply direct damage to a live unit.
    DealDamage {
        /// Target unit handle.
        target: UnitId,
        /// Positive damage amount.
        amount: i32,
        /// Shield bypass percentage (`0..=100`).
        shield_pierce_pct: u16,
        /// Optional attacker attribution.
        source: Option<UnitId>,
    },
    /// Restore hull HP to a live unit (clamped to `max_hp`).
    HealUnit {
        /// Target unit handle.
        target: UnitId,
        /// Hit points to restore.
        amount: i32,
    },
    /// Restore energy shield points to a live unit (clamped to `max_shield`).
    AddShield {
        /// Target unit handle.
        target: UnitId,
        /// Shield points to add.
        amount: i32,
    },
    /// Add or subtract credits from a team's treasury.
    GiveCredits {
        /// Target team.
        team: TeamId,
        /// Signed credit delta.
        delta: i32,
    },
    /// Add or subtract credits from an individual player's treasury.
    GivePlayerCredits {
        /// Target player.
        player: PlayerId,
        /// Signed credit delta.
        delta: i32,
    },
    /// Emit a HUD notification message.
    EmitNotification {
        /// Optional recipient team (`None` = all).
        team: Option<TeamId>,
        /// Short title banner.
        title: String,
        /// Notification text.
        message: String,
        /// Severity (`0=info`, `1=warning`, `2=alert`, `3=critical`).
        severity: u8,
    },
    /// Immediately destroy a live unit.
    DestroyUnit {
        /// Target unit handle.
        target: UnitId,
    },
    /// Directly set a live unit's energy shield points (clamped to `[0, max_shield]`).
    SetShield {
        /// Target unit handle.
        target: UnitId,
        /// Desired shield points.
        amount: i32,
    },
    /// Declare an authoritative match winner from a custom game mode script.
    SetWinner {
        /// Winning team identifier.
        team: TeamId,
    },
    /// Declare an authoritative draw from a custom game mode script.
    SetDraw,
}

/// Read-only deterministic query view passed to [`ModEventSink`] callbacks.
#[derive(Debug)]
pub struct SimWorldView<'a> {
    pub(crate) tick: Tick,
    pub(crate) hq_victory: bool,
    pub(crate) units: &'a UnitArena<UnitState>,
    pub(crate) spatial: &'a SpatialGrid,
    pub(crate) team_credits: &'a [i32],
    pub(crate) players: &'a [PlayerSlot],
    pub(crate) surrendered_players: &'a BTreeSet<PlayerId>,
    pub(crate) registry: &'a BakedRegistry,
    pub(crate) map: &'a MapData,
}

impl SimWorldView<'_> {
    /// Current `60 Hz` simulation tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Eligible active players for player-scoped credit grants (`P01`), excluding observers,
    /// surrendered seats, and players without live units.
    #[must_use]
    pub fn active_players(&self) -> Vec<PlayerId> {
        let mut live_owners = BTreeSet::new();
        for u in self.units.dense_slice() {
            if u.team.0 != u8::MAX {
                live_owners.insert(u.owner);
            }
        }
        let mut out: Vec<PlayerId> = self
            .players
            .iter()
            .filter(|slot| {
                slot.control != PlayerControl::Observer
                    && !self.surrendered_players.contains(&slot.id)
                    && live_owners.contains(&slot.id)
            })
            .map(|slot| slot.id)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Returns a unit's current `(hp, max_hp, shield, max_shield)` if alive.
    #[must_use]
    pub fn unit_vitals(&self, unit: UnitId) -> Option<(i32, i32, i32, i32)> {
        let u = self.units.get(unit)?;
        Some((u.hp, u.max_hp, u.shield, u.max_shield))
    }

    /// Returns a unit's world position if alive.
    #[must_use]
    pub fn unit_pos(&self, unit: UnitId) -> Option<Vec2Fx> {
        self.units.get(unit).map(|u| u.pos)
    }

    /// Returns a unit's owning team if alive.
    #[must_use]
    pub fn unit_team(&self, unit: UnitId) -> Option<TeamId> {
        self.units.get(unit).map(|u| u.team)
    }

    /// Returns a unit's prototype type ID if alive.
    #[must_use]
    pub fn unit_type(&self, unit: UnitId) -> Option<UnitTypeId> {
        self.units.get(unit).map(|u| u.unit_type)
    }

    /// Returns a unit's locomotion domain if alive.
    #[must_use]
    pub fn unit_move_domain(&self, unit: UnitId) -> Option<MoveDomain> {
        self.units.get(unit).map(|u| u.move_domain)
    }

    /// Returns whether a live unit is currently submerged (`Some(true)` if underwater).
    #[must_use]
    pub fn unit_is_submerged(&self, unit: UnitId) -> Option<bool> {
        self.units.get(unit).map(|u| u.is_submerged)
    }

    /// Returns current credits for `team`.
    #[must_use]
    pub fn team_credits(&self, team: TeamId) -> i32 {
        self.team_credits
            .get(usize::from(team.0))
            .copied()
            .unwrap_or(0)
    }

    /// Queries all live units within `radius` of `center`, sorted deterministically by [`UnitId`].
    #[must_use]
    pub fn units_in_radius(&self, center: Vec2Fx, radius: Fixed) -> Vec<UnitId> {
        let mut out = Vec::new();
        self.spatial.query_radius_sorted(center, radius, &mut out);
        out
    }

    /// Resolves a unit `code_name` (exact or unscoped) against the active [`BakedRegistry`].
    #[must_use]
    pub fn resolve_unit_type(&self, code_name: &str) -> Option<UnitTypeId> {
        self.registry.unit_by_code_name(code_name).map(|u| u.id)
    }

    /// Resolves a weapon `code_name` (exact or unscoped) against the active [`BakedRegistry`].
    #[must_use]
    pub fn resolve_weapon(&self, code_name: &str) -> Option<WeaponId> {
        self.registry.weapon_by_code_name(code_name).map(|w| w.id)
    }

    /// Resolves an ability `code_name` (exact or unscoped) against the active [`BakedRegistry`].
    #[must_use]
    pub fn resolve_ability(&self, code_name: &str) -> Option<AbilityId> {
        self.registry.ability_by_code_name(code_name).map(|a| a.id)
    }

    /// Returns the canonical `code_name` of a live unit's prototype, if alive.
    #[must_use]
    pub fn unit_code_name(&self, unit: UnitId) -> Option<&str> {
        let ut = self.units.get(unit)?.unit_type;
        self.registry.unit(ut).map(|p| p.code_name.as_str())
    }

    /// Whether losing a team's last completed headquarters eliminates it.
    #[must_use]
    pub const fn uses_hq_victory(&self) -> bool {
        self.hq_victory
    }

    /// Returns the map grid dimensions `(width, height)` in tiles.
    #[must_use]
    pub const fn map_size(&self) -> (u32, u32) {
        (self.map.width as u32, self.map.height as u32)
    }

    /// Returns the [`TerrainKind`] at world coordinate `pos`, or `None` if out of bounds.
    #[must_use]
    pub fn terrain_at(&self, pos: Vec2Fx) -> Option<TerrainKind> {
        let tile = self.map.world_to_tile(pos);
        self.map.tile_at(tile)
    }
}

/// Deterministic callback sink implemented by `rw-modding` (or test harnesses) to observe
/// simulation events and enqueue [`ModMutation`]s.
pub trait ModEventSink {
    /// Called after a unit spawns.
    fn on_spawn(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &UnitSpawnedEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called after a unit dies.
    fn on_death(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &UnitDeathEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called after damage is applied to a unit.
    fn on_damage(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &DamageEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called after a turret discharges a weapon.
    fn on_fire(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &WeaponFiredEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called after an ability is activated.
    fn on_ability(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &AbilityUsedEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called after a unit or structure changes owning team (capture or team transfer).
    fn on_capture(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &UnitCapturedEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called after a structure completes construction/upgrade or a factory finishes producing a unit.
    fn on_build_complete(
        &mut self,
        _view: &SimWorldView<'_>,
        _event: &ProductionCompletedEvent,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called once on the initial match tick (`tick == 0`) before the first `on_tick`.
    fn on_match_start(
        &mut self,
        _view: &SimWorldView<'_>,
        _map_width: u32,
        _map_height: u32,
        _team_count: u8,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Called once per `60 Hz` tick after simulation systems advance.
    fn on_tick(
        &mut self,
        _view: &SimWorldView<'_>,
        _tick: Tick,
        _mutations: &mut Vec<ModMutation>,
    ) {
    }

    /// Canonical BLAKE3 digest of persistent mod runtime state for lockstep checksums.
    fn mod_state_hash(&self) -> [u8; 32] {
        *blake3::hash(b"rw-mod-state-empty-v1").as_bytes()
    }
}
