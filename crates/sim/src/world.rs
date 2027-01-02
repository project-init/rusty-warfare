//! Core deterministic `60 Hz` [`SimWorld`] orchestration, command execution, checksums, and snapshots.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rw_types::{
    AbilityId, AbilityProto, AngleFx, BakedRegistry, Fixed, FogMode, Formation, MatchConfig,
    MoveDomain, OrderId, PlayerCommand, PlayerId, ProjectileKind, SIM_TICK_HZ, SimChecksums,
    StampedCommand, Stance, StartingUnitsPreset, TargetPriority, TeamId, TerrainKind, Tick,
    TilePos, UnitBehavior, UnitId, UnitTypeId, Vec2Fx, WeaponId, WinCondition,
};

use crate::SimError;
use crate::arena::{ProjectileArena, UnitArena, WreckArena};
use crate::commands::{AiDirective, ModularSlotAction, RallyMode, SimCommand};
use crate::events::{
    AbilityUsedEvent, NukeDetonationEvent, ProductionCompletedEvent, SimNotification,
    TeamPingEvent, TickEvents, UnitCapturedEvent, UnitDeathEvent, UnitSpawnedEvent,
};
use crate::fog::{FogOfWar, RememberedStructure, UnitVisibility};
use crate::hooks::{ModEventSink, ModMutation, SimWorldView};
use crate::map::MapData;
use crate::pathing::PathingEngine;
use crate::projectile::ProjectileState;
use crate::snapshot::{
    ExplosionTier, OrderRippleKind, ProjectileSnapshot, TeamSnapshot, TreeSnapshot, TurretSnapshot,
    UnitSnapshot, VisualEffectKind, VisualEffectSnapshot, WorldRenderSnapshot, WreckSnapshot,
    work_beam_kind,
};
use crate::spatial::SpatialGrid;
use crate::specs::{
    EXPLODE, ExtractorBranch, UnitRole, UnitSimProfile, WeaponSimProfile,
    default_cyberpunk_registry,
};
use crate::unit::precision::{Double, Single};
use crate::unit::{
    MAX_ORDER_QUEUE, ModularSlotKind, ModularSlotPendingAction, ModularSlotState, ModularSlotWork,
    ReclaimTarget, TurretState, UnitOrder, UnitState,
};
use crate::wreck::WreckState;

/// Fog-of-war refresh cadence (`6` ticks = `10 Hz`) for sub-ms `5,000`-unit performance.
const FOG_REFRESH_INTERVAL: u64 = 6;
/// Hard deterministic cap on concurrent short-lived VFX tracked in `SimWorld`.
const MAX_ACTIVE_EFFECTS: usize = 1_024;

/// Map resources belong to no playable team.
pub const NEUTRAL_TEAM: TeamId = TeamId(u8::MAX);
/// No player owns a neutral map resource.
pub const NEUTRAL_OWNER: PlayerId = PlayerId(u8::MAX);

/// Fast direct-indexed threshold for `UnitTypeId` / `WeaponId` hot-path lookup tables.
const FAST_ID_TABLE_CAP: usize = 512;

/// Deterministic `O(1)` lookup table for dense small integer IDs with [`BTreeMap`] overflow
/// for arbitrary high modded IDs (`>= 512`).
#[derive(Clone, Debug)]
pub(crate) struct IdTable<T> {
    fast: Vec<Option<T>>,
    overflow: BTreeMap<u16, T>,
}

impl<T> IdTable<T> {
    pub(crate) fn new() -> Self {
        Self {
            fast: Vec::new(),
            overflow: BTreeMap::new(),
        }
    }

    pub(crate) fn insert(&mut self, id: u16, value: T) {
        let idx = usize::from(id);
        if idx < FAST_ID_TABLE_CAP {
            if self.fast.len() <= idx {
                self.fast.resize_with(idx + 1, || None);
            }
            self.fast[idx] = Some(value);
        } else {
            self.overflow.insert(id, value);
        }
    }

    #[inline]
    pub(crate) fn get(&self, id: u16) -> Option<&T> {
        let idx = usize::from(id);
        if idx < self.fast.len() {
            self.fast[idx].as_ref()
        } else if idx < FAST_ID_TABLE_CAP {
            None
        } else {
            self.overflow.get(&id)
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, id: u16) -> Option<&mut T> {
        let idx = usize::from(id);
        if idx < self.fast.len() {
            self.fast[idx].as_mut()
        } else if idx < FAST_ID_TABLE_CAP {
            None
        } else {
            self.overflow.get_mut(&id)
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (u16, &T)> {
        self.fast
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                slot.as_ref()
                    .and_then(|value| u16::try_from(idx).ok().map(|id| (id, value)))
            })
            .chain(self.overflow.iter().map(|(&id, value)| (id, value)))
    }
}

/// Precomputed per-weapon DPS channels for zero-division `DangerMap` updates.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct WeaponThreatInfo {
    pub(crate) is_strategic: bool,
    pub(crate) effective_range: Fixed,
    pub(crate) ground_dps: u32,
    pub(crate) air_dps: u32,
    pub(crate) naval_dps: u32,
}

impl WeaponThreatInfo {
    #[must_use]
    pub(crate) fn from_proto_and_profile(w: &rw_types::WeaponProto, wp: &WeaponSimProfile) -> Self {
        let is_strategic = matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke);
        let reload = w.reload_ticks.max(1);
        let scaled_dmg = w.damage.max(0);
        let dps = if is_strategic {
            0
        } else {
            u32::try_from(scaled_dmg)
                .unwrap_or(0)
                .saturating_mul(SIM_TICK_HZ)
                / reload
        };
        let ground_dps = if w.can_target_domains.contains(&MoveDomain::Land)
            || w.can_target_domains.contains(&MoveDomain::Hover)
            || w.can_target_domains.contains(&MoveDomain::Amphibious)
        {
            dps
        } else {
            0
        };
        let air_dps = if w.can_target_domains.contains(&MoveDomain::Air) {
            dps
        } else {
            0
        };
        let naval_dps = if w.can_target_domains.contains(&MoveDomain::Naval) {
            dps
        } else {
            0
        };
        Self {
            is_strategic,
            effective_range: wp.effective_range,
            ground_dps,
            air_dps,
            naval_dps,
        }
    }
}

/// A falling transport is no longer a live combatant. Cargo remains embarked
/// until impact, even if the carrier's arena index is reused in the meantime.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct CarrierCrash {
    pub(crate) creation_seq: u64,
    pub(crate) carrier: UnitId,
    pub(crate) domain: MoveDomain,
    pub(crate) unit_type: UnitTypeId,
    pub(crate) pos: Vec2Fx,
    pub(crate) vel: Vec2Fx,
    pub(crate) heading: AngleFx,
    pub(crate) height_px: Fixed,
    pub(crate) fall_speed: Fixed,
    pub(crate) passengers: Vec<UnitId>,
    pub(crate) killer: Option<UnitId>,
    pub(crate) killer_team: Option<TeamId>,
}

/// Serializable snapshot of live combat world state (units, projectiles, flight side-tables,
/// active expanding shockwaves, carrier crashes, retired pod sources, economy, RNG, and sequences)
/// for deterministic mid-volley save/load verification (`CB-018`).
#[expect(
    clippy::struct_excessive_bools,
    reason = "combat state snapshot mirrors independent SimWorld boolean flags"
)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CombatStateSnapshot {
    pub(crate) tick: Tick,
    pub(crate) sim_clock_ms: i32,
    pub(crate) last_victory_check_ms: i32,
    pub(crate) executed_commands: u64,
    pub(crate) rng_samples: u64,
    pub(crate) rng_word_pos: u128,
    pub(crate) fog_dirty: bool,
    pub(crate) match_start_dispatched: bool,
    pub(crate) has_pending_modular_damage: bool,
    pub(crate) game_mode_flags: rw_types::ModeRules,
    pub(crate) units: UnitArena<UnitState>,
    pub(crate) active_effects: Vec<VisualEffectSnapshot>,
    pub(crate) wrecks: WreckArena<WreckState>,
    pub(crate) winner_team: Option<TeamId>,
    pub(crate) is_draw: bool,
    pub(crate) match_over_tick: Option<Tick>,
    pub(crate) next_internal_order_id: u64,
    pub(crate) pending_commands: BTreeMap<Tick, Vec<rw_types::StampedCommand>>,
    pub(crate) projectiles: ProjectileArena<ProjectileState>,
    pub(crate) pod_flights:
        Vec<Option<(rw_types::ProjectileId, crate::projectile::PodFlightState)>>,
    pub(crate) binary_flights:
        Vec<Option<(rw_types::ProjectileId, crate::projectile::BinaryFlightState)>>,
    pub(crate) active_nuke_waves: Vec<NukeShockwave>,
    pub(crate) carrier_crashes: Vec<CarrierCrash>,
    pub(crate) bomber_states: Vec<Option<(UnitId, BomberRunState)>>,
    pub(crate) attack_paths: Vec<Option<(UnitId, AttackPathState)>>,
    pub(crate) recent_transport_exits: Vec<(UnitId, UnitId, u8)>,
    pub(crate) retired_pod_sources: BTreeMap<UnitId, crate::combat::PodSource>,
    pub(crate) pending_scout_releases: Vec<(UnitId, Vec2Fx, UnitTypeId, u16)>,
    pub(crate) ground_marks: Vec<GroundMark>,
    pub(crate) trees: Vec<DestructibleTree>,
    pub(crate) emitters: Vec<ExplosionEmitter>,
    pub(crate) parked_density_tick: Option<u64>,
    pub(crate) parked_density: Vec<i8>,
    pub(crate) team_credits: Vec<i32>,
    pub(crate) team_invincible: Vec<bool>,
    pub(crate) team_ai_freeze_ticks: Vec<u32>,
    pub(crate) eliminated_teams: Vec<bool>,
    pub(crate) out_of_production_teams: Vec<bool>,
    pub(crate) ever_had_units: Vec<bool>,
    pub(crate) ever_had_command_center: Vec<bool>,
    pub(crate) player_credits: BTreeMap<PlayerId, CreditBalance>,
    pub(crate) owner_history: BTreeMap<PlayerId, OwnerHistory>,
    pub(crate) pending_spawn_events: Vec<UnitSpawnedEvent>,
    pub(crate) pending_hook_deaths: Vec<UnitDeathEvent>,
    pub(crate) pending_capture_events: Vec<UnitCapturedEvent>,
    pub(crate) pending_hook_damages: Vec<crate::events::DamageEvent>,
    pub(crate) pending_hook_builds: Vec<crate::events::ProductionCompletedEvent>,
    pub(crate) fog: FogOfWar,
    pub(crate) danger_maps: crate::pathing::danger_map::DangerMapStore,
    pub(crate) pending_death_heat: Vec<Vec<(TilePos, u16)>>,
    pub(crate) object_seq: u64,
    pub(crate) next_work_item_id: u64,
    player_alliances: BTreeMap<PlayerId, TeamId>,
    pub(crate) scenario_runtime: Option<Box<crate::scenario::ScenarioRuntime>>,
    pub(crate) survival_state: Option<Box<crate::survival::SurvivalState>>,
    pub(crate) surrendered_players: BTreeSet<PlayerId>,
    pub(crate) ai_directives: Vec<AiDirective>,
    pub(crate) mod_state_hash: [u8; 32],
    pub(crate) player_spawn_tiles: BTreeMap<PlayerId, TilePos>,
    pub(crate) team_income_multiplier_pct: BTreeMap<u8, u16>,
    pub(crate) player_income_multiplier_pct: BTreeMap<u8, u16>,
    pub(crate) share_opt_out_players: BTreeSet<u8>,
    pub(crate) shared_control: bool,
    /// Terminal defeat latch independent of `winner_team`.
    pub(crate) match_defeated: bool,
    /// World-owned out-of-tick destructible tree edit log.
    pub(crate) tree_edit_log: Vec<(Tick, TreeEdit)>,
    /// World-owned queued lockstep command provenance log.
    pub(crate) queued_command_log: Vec<(Tick, rw_types::StampedCommand)>,
}

/// Active expanding area shockwave (`75` ticks for nuclear blasts, `35` ticks for Fabricator deaths).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct NukeShockwave {
    pub(crate) team: TeamId,
    pub(crate) source: Option<UnitId>,
    pub(crate) source_owner: Option<PlayerId>,
    pub(crate) pos: Vec2Fx,
    pub(crate) blast_radius: Fixed,
    pub(crate) core_damage: i32,
    pub(crate) born_tick: Tick,
    pub(crate) defer_first_tick: bool,
    pub(crate) age_ticks: u16,
    pub(crate) duration_ticks: u16,
    pub(crate) impact_height_px: f32,
    pub(crate) area_domain: rw_types::AreaDamageDomain,
    pub(crate) friendly_fire: bool,
    pub(crate) hits_underwater_always: bool,
    pub(crate) already_hit: Vec<crate::combat::CombatTarget>,
    pub(crate) already_hit_trees: Vec<u32>,
}

/// Returns the canonical starting unit composition for `preset`
/// on a standard single-builder map (excluding any map-specific `extra_starting_units`).
#[must_use]
pub const fn canonical_starting_units_for_preset(
    preset: StartingUnitsPreset,
) -> &'static [(&'static str, u32)] {
    match preset {
        StartingUnitsPreset::Default => &[("command_center", 1), ("builder", 1)],
        StartingUnitsPreset::SmallArmy => {
            &[("command_center", 1), ("builder", 3), ("heavy_tank", 3)]
        }
        StartingUnitsPreset::ThreeEngineers => &[("command_center", 1), ("combat_engineer", 3)],
        StartingUnitsPreset::ThreeEngineersNoCc => &[("combat_engineer", 3)],
        StartingUnitsPreset::ExperimentalSpider => &[("experimental_spider", 1)],
        StartingUnitsPreset::ModularSpider => &[("modular_spider", 1)],
        StartingUnitsPreset::FlyingFortress => &[("flying_fortress", 1)],
        StartingUnitsPreset::SupportHovertank => &[("support_hovertank", 1)],
        StartingUnitsPreset::CustomNone => &[],
    }
}

impl DestructibleTree {
    fn shift_fallen_center(&mut self) {
        if matches!(self.tree_type, 1 | 2) {
            let [c, s] = crate::pixel::direction_deg(f32::from_bits(self.fall_angle_bits));
            self.pos = self.anchor
                + Vec2Fx::new(crate::pixel::tiles(c * 12.0), crate::pixel::tiles(s * 12.0));
        }
    }
}

/// A destructible tree with a stable trunk anchor and a movable center.
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DestructibleTree {
    /// Stable index in map and spawn order.
    pub id: u32,
    /// World-wide creation order.
    pub creation_seq: u64,
    /// Original trunk position used for tile bucket membership.
    pub anchor: Vec2Fx,
    /// Current center, including displacement on falling.
    pub pos: Vec2Fx,
    /// Remaining health, including any overkill.
    pub hp: i32,
    /// Single-precision tree health, including fractional contact damage.
    pub hp_bits: u32,
    /// Initial health.
    pub max_hp: i32,
    /// Whether the trunk has stopped obstructing movement.
    pub felled: bool,
    /// Fall direction in degrees measured from positive X.
    pub fall_angle_deg: i16,
    /// Exact single-precision fall angle in degrees (`A0005`: 12 px fallen center offset).
    pub fall_angle_bits: u32,
    /// Authored family.
    pub tree_type: u8,
    /// Optional authored variant.
    pub sub_type: Option<u8>,
}

/// Explicit edits between updates. Movement contacts are reproduced by simulation.
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum TreeEdit {
    /// Add a new stationary trunk.
    Spawn(crate::map::MapTreePlacement),
    /// Apply a one-off impact to an existing tree.
    Damage {
        id: u32,
        damage: i32,
        push_dir: Vec2Fx,
    },
}

#[derive(Debug, Default)]
struct TreeEditLog {
    recording: bool,
    edits: Vec<(Tick, TreeEdit)>,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "quantize authored decimals to six places"
)]
fn ability_millionths(value: f32) -> i64 {
    (f64::from(value.clamp(0.0, 32_767.0)) * 1_000_000.0).round() as i64
}

fn ability_fixed(value: f32) -> Fixed {
    Fixed::from_ratio(ability_millionths(value), 1_000_000)
}

fn cast_ticks(ticks: Option<u32>) -> u16 {
    u16::try_from(ticks.unwrap_or_default()).unwrap_or(u16::MAX)
}

fn transform_ticks(ab: &AbilityProto) -> u16 {
    if let Some(rate) = ab.build_speed_rate {
        // Express the rate as millionths of one action per tick. Bound the
        // accumulation to durations representable by the simulation timer.
        let step = u32::try_from(ability_millionths(rate.min(1.0))).unwrap_or_default();
        if step == 0 {
            return 0;
        }
        if step < 16 {
            return u16::MAX;
        }
        return cast_ticks(Some(crate::specs::accumulated_rate_ticks(
            1_000_000,
            step * 100,
        )));
    }
    cast_ticks(ab.cast_ticks)
}

fn boost_ticks(ab: &AbilityProto, max_energy: Fixed) -> u16 {
    let drain = ab
        .boost_energy_drain_per_tick
        .map_or(Fixed::ZERO, ability_fixed);
    if drain <= Fixed::ZERO || max_energy <= Fixed::ZERO {
        return cast_ticks(ab.cast_ticks);
    }
    // Revert on the update after the last energy is consumed.
    let ticks = max_energy
        .to_raw()
        .unsigned_abs()
        .div_ceil(drain.to_raw().unsigned_abs());
    cast_ticks(Some(ticks.saturating_add(1)))
}

fn max_target_radius(registry: &BakedRegistry) -> Fixed {
    registry
        .units
        .iter()
        .map(|u| u.radius.max(u.traits.deployed_radius.unwrap_or_default()))
        .max()
        .unwrap_or_default()
        .max(crate::unit::MODULE_RADIUS)
}

struct WeaponTables {
    profiles: IdTable<WeaponSimProfile>,
    indices: IdTable<usize>,
    threats: IdTable<WeaponThreatInfo>,
}

fn weapon_tables(registry: &BakedRegistry) -> WeaponTables {
    let mut tables = WeaponTables {
        profiles: IdTable::new(),
        indices: IdTable::new(),
        threats: IdTable::new(),
    };
    for (idx, w) in registry.weapons.iter().enumerate() {
        let mut wp = WeaponSimProfile::derive_from_proto(w);
        if let Some(ref child_name) = w.traits.spawn_on_expiry_weapon {
            wp.spawn_on_expiry_weapon = registry
                .weapon_by_code_name(child_name)
                .map(|child| child.id);
        }
        tables
            .threats
            .insert(w.id.0, WeaponThreatInfo::from_proto_and_profile(w, &wp));
        tables.profiles.insert(w.id.0, wp);
        tables.indices.insert(w.id.0, idx);
    }
    tables
}

/// A selection is an ordered set of generational handles.
pub(crate) fn selection(ids: &[UnitId]) -> impl Iterator<Item = UnitId> + '_ {
    let mut seen = std::collections::BTreeSet::new();
    let ordered = ids.windows(2).all(|pair| pair[0] < pair[1]);
    ids.iter()
        .copied()
        .filter(move |id| ordered || seen.insert(*id))
}

/// Precomputed `O(1)` hot-path prototype summary indexed by `UnitTypeId`, avoiding repeated
/// `O(log N)` registry binary searches in movement, aggro scans, and danger-map updates.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "precomputed O(1) movement, aggro, and combat fast-path flags for unit prototypes"
)]
pub(crate) struct UnitHotCache {
    pub(crate) proto_idx: usize,
    pub(crate) proto_move_domain: MoveDomain,
    pub(crate) default_move_speed: Fixed,
    pub(crate) default_turn_rate_per_tick: u16,
    pub(crate) base_motion_form: crate::work::MotionForm,
    pub(crate) has_dynamic_motion_form: bool,
    pub(crate) has_hover_bob: bool,
    pub(crate) has_submerge_bob: bool,
    pub(crate) has_body_tool: bool,
    pub(crate) turret_rotate_with_body: bool,
    pub(crate) hull_synced_turret_mask: u16,
    pub(crate) aggro_fast_engage_ok: bool,
    pub(crate) primary_fast_engage_ok: bool,
    pub(crate) is_native_ramping_hover: bool,
    pub(crate) needs_shield_repair_tick: bool,
    pub(crate) has_turret_hierarchy: bool,
    pub(crate) turrets_topo_ordered: bool,
    pub(crate) base_max_weapon_range: Fixed,
    /// Precomputed `AttackMove` acquisition radius (`[other/melee, Defensive, Aggressive]`).
    pub(crate) attack_move_scan_r: [Fixed; 3],
    pub(crate) base_aggro_domain_mask: u8,
    pub(crate) has_water_only_weapon: bool,
    pub(crate) has_submerged_weapon_swap: bool,
    pub(crate) has_live_range_override: bool,
    pub(crate) is_nautilus: bool,
    pub(crate) has_radar_or_detect: bool,
    pub(crate) is_fixed_firing: bool,
    pub(crate) turret_count: usize,
    pub(crate) first_weapon_id: WeaponId,
    pub(crate) base_ground_dps: u32,
    pub(crate) base_air_dps: u32,
    pub(crate) base_naval_dps: u32,
    pub(crate) base_threat_range: Fixed,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "precomputes surfaced movement, range, aggro, and threat summaries once per registry load"
)]
fn build_unit_hot_cache(
    registry: &BakedRegistry,
    unit_profiles: &IdTable<UnitSimProfile>,
    default_unit_profile: &UnitSimProfile,
    work_rules: &IdTable<crate::work::WorkRules>,
    weapon_profiles: &IdTable<WeaponSimProfile>,
    weapon_proto_indices: &IdTable<usize>,
    default_weapon_profile: &WeaponSimProfile,
    weapon_threat_info: &IdTable<WeaponThreatInfo>,
) -> IdTable<UnitHotCache> {
    let mut cache = IdTable::new();
    for (proto_idx, proto) in registry.units.iter().enumerate() {
        let profile = unit_profiles
            .get(proto.id.0)
            .unwrap_or(default_unit_profile);
        let rules = work_rules.get(proto.id.0);
        let default_move_speed = profile.effective_move_speed;
        let default_turn_rate_per_tick = proto.turn_rate_per_tick;

        let mut base_motion_form = rules.and_then(|r| r.motion).unwrap_or_else(|| {
            let eff_spd_f = crate::pixel::scalar(default_move_speed);
            let speed_px = eff_spd_f / 3.0_f32;
            let traits = &proto.traits;
            let turn_rate_deg = traits.turn_rate_deg_per_tick.unwrap_or_else(|| {
                f32::from(default_turn_rate_per_tick) * (360.0_f32 / 65_536.0_f32)
            });
            let gliding = traits
                .move_sliding_mode
                .unwrap_or(!profile.turn_before_move);
            let accel = traits
                .move_acceleration
                .or_else(|| {
                    (profile.accel_per_sec > Fixed::ZERO && eff_spd_f > 0.0_f32).then(|| {
                        if gliding {
                            crate::pixel::scalar(profile.accel_per_sec) / (180.0_f32 * 1.41_f32)
                        } else {
                            crate::pixel::scalar(profile.accel_per_sec) / (eff_spd_f * 60.0_f32)
                        }
                    })
                })
                .unwrap_or(0.07_f32);
            let decel = traits
                .move_deceleration
                .or_else(|| {
                    (profile.decel_per_sec > Fixed::ZERO && eff_spd_f > 0.0_f32).then(|| {
                        if gliding {
                            crate::pixel::scalar(profile.decel_per_sec) / (180.0_f32 * 1.41_f32)
                        } else {
                            crate::pixel::scalar(profile.decel_per_sec) / (eff_spd_f * 60.0_f32)
                        }
                    })
                })
                .unwrap_or(0.12_f32);
            crate::work::MotionForm {
                speed_px,
                turn_rate_deg,
                turn_accel_deg: match profile.steering_model {
                    rw_types::SteeringModel::SlidingAircraft => 0.04_f32,
                    rw_types::SteeringModel::Tracked => 0.25_f32,
                    _ => -1.0_f32,
                },
                accel,
                decel,
                reverse_pct: rules.map_or(0.0_f32, |r| r.reverse_speed_pct()),
                gliding,
                independent_bearing: gliding,
            }
        });
        if proto.traits.steering_model == Some(rw_types::SteeringModel::Standard) {
            base_motion_form.turn_accel_deg = -1.0_f32;
        }

        let has_hover_bob = rules.is_some_and(|r| r.hover_bob.is_some());
        let has_submerge_bob = rules.is_some_and(|r| r.submerge_bob.is_some());
        let has_body_tool = rules.is_some_and(|r| r.tool.is_some_and(|t| t.body));
        let turret_rotate_with_body =
            rules.is_none_or(|r| r.turret_rotate_with_body.unwrap_or(true));
        let has_height_gated_lift = rules
            .and_then(|r| r.lift)
            .or_else(|| {
                (profile.vertical_flight && proto.move_domain == MoveDomain::Air)
                    .then(crate::work::Lift::default)
            })
            .is_some_and(|l| l.move_height > 0.0_f32);
        let has_dynamic_motion_form = profile.dive_model != crate::specs::DiveModel::None
            || rules.is_some_and(|r| r.water_form.is_some())
            || profile.water_move_speed.is_some()
            || profile.over_cliff
            || has_height_gated_lift
            || profile.max_module_slots > 0;
        let mut hull_synced_turret_mask = 0_u16;
        for (i, ts) in profile.turrets.iter().enumerate().take(16) {
            if profile.is_fixed_firing
                || (ts.max_traverse_half < 32_768 && !ts.slave && ts.parent_turret.is_none())
            {
                hull_synced_turret_mask |= 1_u16 << i;
            }
        }
        let is_native_ramping_hover = profile.turrets.first().is_some_and(|t| {
            weapon_profiles
                .get(t.weapon_id.0)
                .is_some_and(|wp| wp.continuous_ramping_beam)
        });
        let needs_shield_repair_tick = profile.self_repair_per_sec > Fixed::ZERO
            || profile.laser_defense.is_some()
            || profile.max_module_slots > 0;
        let has_turret_hierarchy = profile
            .turrets
            .iter()
            .any(|s| s.parent_turret.is_some() || s.slave);
        let turrets_topo_ordered = profile
            .turrets
            .iter()
            .enumerate()
            .all(|(idx, s)| s.parent_turret.is_none_or(|p| p < idx));

        let mut base_max_weapon_range = Fixed::ZERO;
        let mut base_aggro_domain_mask = 0_u8;
        let mut has_water_only_weapon = false;
        let mut aggro_fast_engage_ok = profile.can_attack_not_touching_water;
        let mut any_shooting_turret = false;
        let mut primary_fast_engage_ok = profile.can_attack_not_touching_water;
        let has_submerged_weapon_swap = profile
            .turrets
            .iter()
            .any(|ts| ts.submerged_weapon_id.is_some());
        let mut base_ground_dps = 0_u32;
        let mut base_air_dps = 0_u32;
        let mut base_naval_dps = 0_u32;
        let mut base_threat_range = Fixed::ZERO;
        let turret_count = profile.turrets.len();
        let first_weapon_id = profile
            .turrets
            .first()
            .map_or(WeaponId(0), |ts| ts.weapon_id);

        for ts in &profile.turrets {
            // P3CM-001: Skip non-shooting pivot/nano/base turrets (`can_shoot == false`) so they
            // never leak into weapon range, aggro domain masks, or DangerMap DPS.
            if !ts.can_shoot {
                continue;
            }
            any_shooting_turret = true;
            let wid = ts.weapon_id;
            let w_opt = weapon_proto_indices
                .get(wid.0)
                .and_then(|&idx| registry.weapons.get(idx));
            let is_strategic = w_opt
                .is_some_and(|w| matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke));
            if !is_strategic {
                let wp = weapon_profiles
                    .get(wid.0)
                    .copied()
                    .unwrap_or(*default_weapon_profile);
                // P3CM-003: `UnitHotCache` describes surfaced combat readiness; skip weapons that
                // require the shooter to be submerged (`weapon_usable_in_submerge_state(false, wp)`).
                if !wp.requires_shooter_submerged {
                    if wp.effective_range > base_max_weapon_range {
                        base_max_weapon_range = wp.effective_range;
                    }
                    if let Some(w) = w_opt {
                        let is_water_only_domains =
                            !w.can_target_domains.contains(&MoveDomain::Land)
                                && !w.can_target_domains.contains(&MoveDomain::Hover)
                                && !w.can_target_domains.contains(&MoveDomain::Air);
                        if wp.requires_shooter_in_water
                            || wp.submerged_target_only
                            || is_water_only_domains
                            || !ts.can_attack_not_touching_water.unwrap_or(true)
                        {
                            aggro_fast_engage_ok = false;
                            primary_fast_engage_ok = false;
                        }
                        if !profile.is_fixed_firing
                            && ts.parent_turret.is_none()
                            && ts.max_traverse_half < 32_768
                        {
                            primary_fast_engage_ok = false;
                        }
                        if wp.requires_shooter_in_water {
                            has_water_only_weapon = true;
                        } else {
                            for &domain in &w.can_target_domains {
                                base_aggro_domain_mask |= 1_u8 << (domain as u8);
                            }
                            if wp.hits_submerged {
                                base_aggro_domain_mask |= crate::spatial::SUBMERGED_MASK_BIT;
                            }
                        }
                    }
                    // Surfaced `UnitHotCache` threat stats must only accumulate
                    // weapons eligible when surfaced (`!wp.requires_shooter_submerged`).
                    if let Some(info) = weapon_threat_info.get(wid.0)
                        && !info.is_strategic
                    {
                        if info.effective_range > base_threat_range {
                            base_threat_range = info.effective_range;
                        }
                        base_ground_dps = base_ground_dps.saturating_add(info.ground_dps);
                        base_air_dps = base_air_dps.saturating_add(info.air_dps);
                        base_naval_dps = base_naval_dps.saturating_add(info.naval_dps);
                    }
                }
            }
        }
        if !any_shooting_turret {
            primary_fast_engage_ok = false;
        }
        let base_px = crate::pixel::pixels(base_max_weapon_range);
        let am_base_px = (base_px + 20.0_f32).max(190.0_f32);
        let attack_move_scan_r = [
            crate::pixel::tiles(am_base_px + profile.melee_engage_range_px()),
            crate::pixel::tiles(am_base_px + 150.0_f32),
            crate::pixel::tiles(am_base_px + 180.0_f32),
        ];
        let has_live_range_override = profile.submerged_range_override.is_some();
        let is_nautilus = profile.dive_model == crate::specs::DiveModel::Nautilus;
        let has_radar_or_detect =
            profile.radar_range > Fixed::ZERO || profile.detects_stealth_range > Fixed::ZERO;
        let is_fixed_firing = profile.is_fixed_firing;

        cache.insert(
            proto.id.0,
            UnitHotCache {
                proto_idx,
                proto_move_domain: proto.move_domain,
                default_move_speed,
                default_turn_rate_per_tick,
                base_motion_form,
                has_dynamic_motion_form,
                has_hover_bob,
                has_submerge_bob,
                has_body_tool,
                turret_rotate_with_body,
                hull_synced_turret_mask,
                aggro_fast_engage_ok,
                primary_fast_engage_ok,
                is_native_ramping_hover,
                needs_shield_repair_tick,
                has_turret_hierarchy,
                turrets_topo_ordered,
                base_max_weapon_range,
                attack_move_scan_r,
                base_aggro_domain_mask,
                has_water_only_weapon,
                has_submerged_weapon_swap,
                has_live_range_override,
                is_nautilus,
                has_radar_or_detect,
                is_fixed_firing,
                turret_count,
                first_weapon_id,
                base_ground_dps,
                base_air_dps,
                base_naval_dps,
                base_threat_range,
            },
        );
    }
    cache
}

fn derive_unit_profiles(registry: &BakedRegistry) -> IdTable<UnitSimProfile> {
    let mut unit_profiles = IdTable::new();
    for proto in &registry.units {
        unit_profiles.insert(
            proto.id.0,
            UnitSimProfile::derive_from_proto_in_registry(proto, registry),
        );
    }
    unit_profiles
}

fn compute_has_non_air_jet_model(
    registry: &BakedRegistry,
    unit_profiles: &IdTable<UnitSimProfile>,
) -> bool {
    unit_profiles.iter().any(|(id, profile)| {
        profile.combat_layer_model == crate::specs::CombatLayerModel::NativeAmphibiousJet
            && registry
                .unit(UnitTypeId(id))
                .is_none_or(|proto| proto.move_domain != MoveDomain::Air)
    })
}

fn compute_placeable_structure_types(
    registry: &BakedRegistry,
    unit_profiles: &IdTable<UnitSimProfile>,
) -> IdTable<bool> {
    let mut table = IdTable::new();
    for proto in &registry.units {
        let Some(worker) = unit_profiles.get(proto.id.0) else {
            continue;
        };
        if worker.is_structure || worker.build_power == 0 || !worker.can_build_structures {
            continue;
        }
        for &target in &worker.can_build {
            if unit_profiles.get(target.0).is_some_and(|t| t.is_structure) {
                table.insert(target.0, true);
            }
        }
    }
    table
}

/// Positive finite binary64 bits sort in the same order as their values.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct CreditBalance(u64);

impl CreditBalance {
    fn new(amount: i32) -> Self {
        Self(Double::integer(amount.max(0).cast_unsigned()))
    }

    pub(crate) fn whole(self) -> i32 {
        Double::whole(self.0)
    }

    fn adjust(&mut self, delta: i32) {
        self.0 = Double::combine(self.0, Double::integer(delta.unsigned_abs()), delta < 0)
            .min(Self::new(i32::MAX).0);
    }

    pub(crate) fn deposit_income(&mut self, bits: u32, negative: bool) {
        self.0 = Double::combine(self.0, Single::scaled_double(bits, 1), negative)
            .min(Self::new(999_999_999).0);
    }
}

/// Persistent bomber attack-run state (`G27`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct BomberRunState {
    /// Cached approach bearing in degrees (binary32 bits), `-999.0` when unset.
    pub(crate) approach_bearing_bits: u32,
    /// `true` while executing the 600 px turnaround leg away from the target.
    pub(crate) retreating: bool,
    /// `true` once a target-death rescan found no replacement.
    pub(crate) search_exhausted: bool,
    /// Last known target world position (retained across target death while retreating).
    pub(crate) last_target_pos: Vec2Fx,
    /// `true` once `last_target_pos` has been recorded.
    pub(crate) has_last_target_pos: bool,
}

impl Default for BomberRunState {
    fn default() -> Self {
        Self {
            approach_bearing_bits: (-999.0_f32).to_bits(),
            retreating: false,
            search_exhausted: false,
            last_target_pos: Vec2Fx::ZERO,
            has_last_target_pos: false,
        }
    }
}

/// Persistent attack-approach path state (`G02`/`G03`/`G08`): tracks active waypoint nodes
/// and 1-tick path readiness latency for non-air `AttackTarget` orders.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct AttackPathState {
    /// Remaining world-space path nodes in traversal order.
    pub(crate) nodes: Vec<Vec2Fx>,
    /// Target position when `nodes` was planned.
    pub(crate) planned_target: Vec2Fx,
    /// Remaining ticks until periodic replan.
    pub(crate) refresh_ticks: u16,
    /// `true` on the planning tick before the first path nodes become active.
    pub(crate) pending_first_tick: bool,
}

/// Category for ground scorch marks (`A0047`/`A0048`/`A0051`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum GroundMarkCategory {
    /// Standard unit/limb death scorch mark (`25 px` outer bound, `5 px` inner bound).
    Normal,
    /// Nuclear crater scorch mark (`45 px` outer bound, `5 px` inner bound).
    Nuclear,
}

/// Admitted ground scorch mark tracked for spatial occupancy and shared object-ID allocation
/// (`A0047`/`A0048`/`A0051`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GroundMark {
    pub creation_seq: u64,
    pub x_bits: u32,
    pub y_bits: u32,
    pub category: GroundMarkCategory,
    pub variation: u8,
    pub width_px: u16,
    pub height_px: u16,
}

/// A bounded-lived world emitter, independent of graphics visibility and particle budgets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExplosionEmitter {
    pub creation_seq: u64,
    pub pos: Vec2Fx,
    pub kind: EmitterKind,
    pub remaining_ticks: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum EmitterKind {
    Smoke,
    Ash,
}

#[derive(Clone, Copy, Debug, Default)]
struct Presence {
    live: bool,
    production: bool,
    headquarters: bool,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct OwnerHistory {
    pub(crate) wiped_out: bool,
    pub(crate) lost_production: bool,
    pub(crate) ever_had_command_center: bool,
}

/// Complete deterministic `60 Hz` Rusty Warfare simulation world.
type LiveStructureRecord = (
    UnitId,
    UnitTypeId,
    TeamId,
    Vec2Fx,
    bool,
    bool,
    bool,
    TilePos,
    u8,
);

/// Boxed per-tick reusable scratch buffers (`PERF-6`) kept out-of-line so `SimWorld` stays
/// compact on the stack while eliminating per-tick heap allocations across movement, combat,
/// projectiles, economy, and footprint syncing. Excluded from serde/checksums.
#[derive(Debug, Default)]
pub(crate) struct TickScratchBuffers {
    pub(crate) aggro_candidates: Vec<(UnitId, Vec2Fx, u64)>,
    pub(crate) embarks: Vec<(UnitId, UnitId, bool)>,
    pub(crate) unloads: Vec<UnitId>,
    pub(crate) moved_transports: Vec<(UnitId, Vec2Fx)>,
    pub(crate) arrival_cascades: Vec<UnitId>,
    pub(crate) sep_overflow: Vec<(u64, u32, bool)>,
    pub(crate) ready_releases: Vec<(UnitId, usize, crate::unit::PendingRelease, bool)>,
    pub(crate) immediate_damages: Vec<crate::combat::PendingDamage>,
    pub(crate) instant_splashes: Vec<crate::combat::PendingInstantSplash>,
    pub(crate) splash_hits: Vec<(crate::combat::CombatTarget, crate::combat::DamageAmount)>,
    pub(crate) proj_to_remove: Vec<rw_types::ProjectileId>,
    pub(crate) proj_detonations: Vec<crate::combat::PendingDetonation>,
    pub(crate) proj_deferred_damages: Vec<crate::combat::PendingDamage>,
    pub(crate) expired_energy_units: Vec<UnitId>,
    pub(crate) expired_wrecks: Vec<crate::WreckId>,
    pub(crate) modular_ids: Vec<UnitId>,
    pub(crate) builder_ids: Vec<UnitId>,
    pub(crate) pre_combat_owners: Vec<Option<(u32, PlayerId, TeamId)>>,
    pub(crate) building_footprints: Vec<crate::StructureFootprint>,
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent replay, fog, and world flags"
)]
#[derive(Debug)]
pub struct SimWorld {
    pub(crate) config: MatchConfig,
    pub(crate) map: MapData,
    game_mode_flags: rw_types::ModeRules,
    trees: Vec<DestructibleTree>,
    tree_tile_buckets: Vec<Vec<usize>>,
    tree_log: TreeEditLog,
    pub(crate) registry: Arc<BakedRegistry>,
    pub(crate) unit_profiles: IdTable<UnitSimProfile>,
    pub(crate) unit_hot_cache: IdTable<UnitHotCache>,
    pub(crate) has_non_air_jet_model: bool,
    pub(crate) placeable_structure_types: IdTable<bool>,
    pub(crate) work_rules: IdTable<crate::work::WorkRules>,
    pub(crate) turret_kinematics: IdTable<crate::work::UnitTurretKinematics>,
    pub(crate) cargo_forms: IdTable<crate::cargo::Forms>,
    pub(crate) limb_rigs: IdTable<crate::limbs::UnitRigSet>,
    pub(crate) ground_marks: Vec<GroundMark>,
    /// Coarse 3-tile (`60 px`) spatial buckets indexing `ground_marks` for O(1) spacing checks (`SC-022`).
    ground_mark_buckets: Vec<Vec<usize>>,
    ground_mark_bucket_cols: usize,
    ground_mark_bucket_rows: usize,
    emitters: Vec<ExplosionEmitter>,
    pub(crate) max_target_radius: Fixed,
    pub(crate) weapon_profiles: IdTable<WeaponSimProfile>,
    pub(crate) weapon_proto_indices: IdTable<usize>,
    pub(crate) weapon_threat_info: IdTable<WeaponThreatInfo>,
    pub(crate) default_unit_profile: UnitSimProfile,
    pub(crate) default_weapon_profile: WeaponSimProfile,
    /// Native Detonator explosion ability with a registry-safe non-colliding ID (`RC1688`).
    detonate_ability: AbilityProto,
    pub(crate) tick: Tick,
    pub(crate) sim_clock_ms: i32,
    pub(crate) next_work_item_id: u64,
    pub(crate) pending_scout_releases: Vec<(UnitId, Vec2Fx, UnitTypeId, u16)>,
    pub(crate) retired_pod_sources: BTreeMap<UnitId, crate::combat::PodSource>,
    /// O(1) slot-indexed multi-stage scout-pod flight side-table (`CB-020`).
    pub(crate) pod_flights:
        Vec<Option<(rw_types::ProjectileId, crate::projectile::PodFlightState)>>,
    /// O(1) slot-indexed binary32 projectile flight side-table (`G15`, `G28`, `G29`, `G32`, `G36`–`G40`).
    pub(crate) binary_flights:
        Vec<Option<(rw_types::ProjectileId, crate::projectile::BinaryFlightState)>>,
    /// Active post-unload pair-separation suppression entries `(passenger, carrier, ticks)` (`T21`).
    pub(crate) recent_transport_exits: Vec<(UnitId, UnitId, u8)>,
    /// Active bomber attack-run states indexed by `UnitId::index` for O(1) lookup (`G27`, `SC-022`).
    pub(crate) bomber_states: Vec<Option<(UnitId, BomberRunState)>>,
    /// Active non-air attack-approach paths indexed by `UnitId::index` for O(1) lookup (`G02`/`G03`/`G08`, `SC-022`).
    pub(crate) attack_paths: Vec<Option<(UnitId, AttackPathState)>>,
    last_victory_check_ms: i32,
    pub(crate) seed: u64,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) rng_samples: u64,
    pub(crate) player_teams: BTreeMap<PlayerId, TeamId>,
    pub(crate) player_credits: BTreeMap<PlayerId, CreditBalance>,
    /// Active tick-0 starting spawn tile recorded per non-neutral player (`RC3144`–`3146`, `RC3159`).
    pub(crate) player_spawn_tiles: BTreeMap<PlayerId, TilePos>,
    /// Players who have committed an individual surrender (`N12`, `N13`, `R16`, `P01`).
    pub(crate) surrendered_players: BTreeSet<PlayerId>,
    pub(crate) team_credits: Vec<i32>,
    pub(crate) team_invincible: Vec<bool>,
    pub(crate) team_ai_freeze_ticks: Vec<u32>,
    pub(crate) ai_directives: Vec<AiDirective>,
    pub(crate) units: UnitArena<UnitState>,
    pub(crate) projectiles: ProjectileArena<ProjectileState>,
    object_seq: u64,
    pub(crate) active_nuke_waves: Vec<NukeShockwave>,
    pub(crate) in_instant_shot_pass: bool,
    pub(crate) carrier_crashes: Vec<CarrierCrash>,
    pub(crate) wrecks: WreckArena<WreckState>,
    pub(crate) active_effects: Vec<VisualEffectSnapshot>,
    pub(crate) spatial: SpatialGrid,
    pub(crate) fog: FogOfWar,
    pub(crate) fog_dirty: bool,
    pub(crate) pathing: PathingEngine,
    pub(crate) pending_death_heat: Vec<Vec<(TilePos, u16)>>,
    pub(crate) pending_commands: BTreeMap<Tick, Vec<StampedCommand>>,
    pub(crate) queued_command_log: Vec<(Tick, StampedCommand)>,
    pub(crate) pending_spawn_events: Vec<UnitSpawnedEvent>,
    pub(crate) pending_hook_deaths: Vec<UnitDeathEvent>,
    pub(crate) pending_capture_events: Vec<UnitCapturedEvent>,
    pub(crate) pending_hook_damages: Vec<crate::events::DamageEvent>,
    pub(crate) pending_hook_builds: Vec<crate::events::ProductionCompletedEvent>,
    pub(crate) executed_commands: u64,
    pub(crate) mod_state_hash: [u8; 32],
    pub(crate) winner_team: Option<TeamId>,
    pub(crate) is_draw: bool,
    pub(crate) match_defeated: bool,
    pub(crate) match_over_tick: Option<Tick>,
    pub(crate) eliminated_teams: Vec<bool>,
    /// Stage-1 defeat tracking: teams that lost all factories, command centers, and builders while
    /// still retaining surviving combat units (used for RW two-stage warning under `Annihilation`).
    pub(crate) out_of_production_teams: Vec<bool>,
    pub(crate) ever_had_units: Vec<bool>,
    pub(crate) owner_history: BTreeMap<PlayerId, OwnerHistory>,
    pub(crate) ever_had_command_center: Vec<bool>,
    pub(crate) match_start_dispatched: bool,
    pub(crate) next_internal_order_id: u64,
    pub(crate) min_land_elevation: u8,
    pub(crate) elevation_span: u8,
    /// Reusable flat `4x4`-tile cluster grid for zero-alloc `tick_danger_maps`.
    pub(crate) scratch_danger_clusters: Vec<Option<crate::pathing::ThreatSource>>,
    pub(crate) scratch_danger_threats: Vec<crate::pathing::ThreatSource>,
    pub(crate) scratch_danger_threats1: Vec<crate::pathing::ThreatSource>,
    /// Reusable L2-resident compact body table for pairwise contact separation (`buffer_contacts`).
    pub(crate) scratch_contact_bodies: Vec<crate::movement::ContactScratch>,
    /// Parallel cold write-only last-contact IDs populated during `buffer_contacts`.
    pub(crate) scratch_contact_last: Vec<u32>,
    /// Reusable dense leader-membership bitset for `tick_movement`.
    pub(crate) scratch_multi_unit_leaders: Vec<bool>,
    /// Reusable air-separation neighbor scratch buffer (`SC-031`).
    pub(crate) scratch_air_neighbors: Vec<Vec2Fx>,
    /// Reusable classic path solver for `tick_movement` (`SC-031`).
    pub(crate) scratch_classic_solver: crate::pathing::ClassicPathSolver,
    /// Reusable sparse boarding targets `(dense_idx, transport_id)` for `buffer_contacts` (`SC-031`).
    pub(crate) scratch_boarding_targets: Vec<(usize, UnitId)>,
    /// Reusable scratch list of standoff candidates in `resolve_firing_approach_pos` (`SC-013`).
    pub(crate) scratch_approach_candidates: Vec<(u64, u64, TilePos)>,
    /// O(1) slot-indexed cached firing approach `(attacker, target, target_tile, standoff_pos)` (`SC-013`).
    pub(crate) cached_firing_approach: Vec<Option<(UnitId, UnitId, TilePos, Vec2Fx)>>,
    /// Reusable single-pass live structure summary for `sync_all_remembered_structures` (`SC-022`/`EM-015`).
    scratch_live_structures: Vec<LiveStructureRecord>,
    /// Reusable per-team visible structure list for `sync_all_remembered_structures`.
    scratch_visible_structures: Vec<RememberedStructure>,
    /// Units whose `work_queue[0]` (`ProduceUnit`) already stepped in `tick_factories` this tick (`CB-015`).
    pub(crate) scratch_factory_stepped: Vec<UnitId>,
    /// Reusable creation-order projectile traversal list (`CB-003`/`CB-020`).
    pub(crate) scratch_proj_order: Vec<(u64, rw_types::ProjectileId)>,
    /// Reusable scratch hit list for `tick_laser_defense` (`CB-020`).
    pub(crate) scratch_laser_hits: Vec<(
        UnitId,
        TeamId,
        bool,
        Vec2Fx,
        rw_types::ProjectileId,
        ProjectileKind,
        Vec2Fx,
    )>,
    /// Reusable scratch pending deflection HP map for `tick_laser_defense` (`CB-020`).
    pub(crate) scratch_laser_pending_hp: Vec<(rw_types::ProjectileId, i32)>,
    /// Reusable scratch hit buffer for `tick_nuke_shockwaves` (`CB-020`).
    pub(crate) scratch_nuke_hits: Vec<(crate::combat::CombatTarget, crate::combat::DamageAmount)>,
    /// Boxed reusable per-tick movement, combat, economy, and footprint scratch buffers (`PERF-6`).
    pub(crate) tick_scratch: Box<TickScratchBuffers>,
    /// Dirty flag set whenever a Modular Spider child records a deferred `tookDamage` event.
    pub(crate) has_pending_modular_damage: bool,
    /// Derived deterministic signature of all currently grid-occupying structures/deployed units
    /// used to keep `pathing`'s dynamic building obstacle mask synchronized in O(1) when unchanged.
    pub(crate) building_obstacles_sig: u64,
    /// `true` when any structure or deployed grid-occupier may have been added, removed, or
    /// toggled since the last `sync_pathing_building_obstacles` pass.
    pub(crate) building_obstacles_dirty: bool,
    /// `true` when `self.spatial`'s combat tables (`nodes`, `cell_team_mask`, `cell_domain_mask`,
    /// `enemy_row_bits`) already reflect every live unit's current state without needing a
    /// start-of-tick rebuild.
    pub(crate) spatial_combat_clean: bool,
    /// Cached Nautilus presence tracker (`0` = unknown, `1` = none alive, `2` = may exist).
    pub(crate) nautilus_presence: u8,
    /// Cached non-air parked-unit density grid (`M18`: refreshed on the fixed density-grid cadence).
    pub(crate) parked_density: Vec<i8>,
    /// Tick at which `parked_density` was last refreshed (`None` = never refreshed).
    pub(crate) parked_density_tick: Option<u64>,
    /// Telemetry counter of multi-target fallback spatial traversals performed in the last tick
    /// (diagnostic only; never hashed into lockstep checksums).
    pub last_multi_target_fallback_scans: u32,
    /// Active Survival Wave Mode scheduler state (`None` for plain skirmish/sandbox matches).
    pub(crate) survival_state: Option<Box<crate::survival::SurvivalState>>,
    /// Active scripted Campaign/Challenge/Survival scenario trigger runtime (`MAP-002`).
    pub(crate) scenario_runtime: Option<Box<crate::scenario::ScenarioRuntime>>,
    /// `Arc`-shared scenario definition cached once at world creation to avoid per-tick deep clones (`P2SC-046`).
    pub(crate) cached_scenario: Option<Arc<crate::map::MapScenario>>,
}

mod sandbox;

/// Read-only result for a card, shortcut or targeting cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionAvailability {
    /// The current form has no such command.
    Hidden,
    /// The command exists but cannot execute.
    Locked(&'static str),
    /// The caster is ready to receive a point.
    NeedsPoint,
    /// The action can execute with the supplied arguments.
    Valid,
}

impl ActionAvailability {
    /// Whether the user may begin or confirm this action.
    #[must_use]
    pub const fn available(self) -> bool {
        matches!(self, Self::NeedsPoint | Self::Valid)
    }
}

/// Work and cargo policy follows conversion immediately, even before crossing the waterline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TransportForm {
    Land,
    Surface,
    Submerged,
}

impl SimWorld {
    pub(crate) fn transport_form(&self, u: &UnitState) -> TransportForm {
        if self.submerged_form(u) {
            TransportForm::Submerged
        } else if self.is_water_or_under_bridge_at(u.pos) {
            TransportForm::Surface
        } else {
            TransportForm::Land
        }
    }

    /// Creates a deterministic `60 Hz` [`SimWorld`] from a [`MatchConfig`] alone using a
    /// `64x64` industrial baseline map and [`default_cyberpunk_registry`].
    ///
    /// Preserves seamless compatibility with `rw-headless` MCP tools and `rw-client`.
    ///
    /// # Errors
    /// Returns [`SimError::InvalidTickRate`] if `config.tick_hz != SIM_TICK_HZ`.
    pub fn new(config: MatchConfig) -> Result<Self, SimError> {
        if config.tick_hz != SIM_TICK_HZ {
            return Err(SimError::InvalidTickRate {
                found: config.tick_hz,
            });
        }
        let max_team = config
            .players
            .iter()
            .map(|p| p.team.0)
            .max()
            .unwrap_or(1)
            .saturating_add(1)
            .max(2);
        let map = MapData::flat_industrial(64, 64)
            .with_name(config.map_id.clone())
            .with_biome(config.biome);
        let registry = Arc::new(default_cyberpunk_registry());
        let seed = config.seed;
        Ok(Self::with_world(map, registry, seed, max_team, config))
    }

    /// Creates a full Wave 1 deterministic `60 Hz` [`SimWorld`] from explicit map, baked registry,
    /// RNG seed, team count, and match configuration.
    #[expect(
        clippy::too_many_lines,
        reason = "constructs all deterministic world subsystems in one atomic constructor"
    )]
    #[must_use]
    pub fn with_world(
        map: MapData,
        registry: Arc<BakedRegistry>,
        seed: u64,
        team_count: u8,
        config: MatchConfig,
    ) -> Self {
        let mut game_mode_flags = config.mode_rules.unwrap_or_default();
        game_mode_flags.tech_level_cap = game_mode_flags.tech_level_cap.clamp(1, 4);
        let mode_id = config
            .game_mode
            .rsplit(':')
            .next()
            .unwrap_or(&config.game_mode)
            .trim();
        let mode_is_survival = game_mode_flags.is_survival
            || (config.mode_rules.is_none() && mode_id.eq_ignore_ascii_case("survival"));
        let map_is_survival = map
            .scenario
            .as_ref()
            .is_some_and(crate::map::MapScenario::is_survival);
        let survival_active = mode_is_survival || map_is_survival;
        let survival_seat = survival_active
            .then(|| crate::survival::resolve_wave_seat(&config.players, map.scenario.as_ref()));

        // Resolve scenario seat -> (PlayerId, TeamId) mapping honoring `team_info` alliances,
        // sparse seats (e.g. `1v3 Island` slots 0, 1, 2, 4), and survival wave seat (`MAP-003`/`MAP-004`).
        let mut seat_to_player: BTreeMap<u8, (PlayerId, TeamId)> = BTreeMap::new();
        for slot in &config.players {
            seat_to_player.insert(slot.id.0, (slot.id, slot.team));
        }
        let is_non_skirmish = map
            .scenario
            .as_ref()
            .is_some_and(crate::map::MapScenario::is_non_skirmish_scenario);
        if let Some(sc) = &map.scenario {
            let human_count = config
                .players
                .iter()
                .filter(|p| p.control == rw_types::PlayerControl::Human)
                .count();
            let is_singleplayer_non_skirmish = is_non_skirmish && human_count <= 1;
            // In single-player non-skirmish maps, seat 3 defaults to ally group 0 prior to
            // `team_info` overrides (only when seat 3 actually appears in config, team_info, or
            // authored starting units).
            let seat3_used = seat_to_player.contains_key(&3)
                || sc.team_info.iter().any(|ti| ti.team == 3)
                || map
                    .authored_starting_units
                    .iter()
                    .enumerate()
                    .any(|(idx, u)| {
                        u.slot == 3 && !map.authored_unit_meta.get(idx).is_some_and(|m| m.neutral)
                    });
            if is_singleplayer_non_skirmish && seat3_used {
                let existing_pid = seat_to_player.get(&3).map_or(PlayerId(3), |&(p, _)| p);
                seat_to_player.insert(3, (existing_pid, TeamId(0)));
            }
            for ti in &sc.team_info {
                let is_wave = ti
                    .ai_mode
                    .as_deref()
                    .is_some_and(|m| m.trim().eq_ignore_ascii_case("survival"));
                let (pid, tid) = if is_wave && let Some(seat) = survival_seat {
                    (seat.player, seat.team)
                } else {
                    let existing_pid = seat_to_player
                        .get(&ti.team)
                        .map_or(PlayerId(ti.team), |&(p, _)| p);
                    let resolved_team = if let Some(ag) = ti.ally_group {
                        TeamId(ag)
                    } else if is_singleplayer_non_skirmish && ti.team == 3 {
                        TeamId(0)
                    } else if is_non_skirmish {
                        TeamId(ti.team)
                    } else {
                        seat_to_player
                            .get(&ti.team)
                            .map_or(TeamId(ti.team), |&(_, t)| t)
                    };
                    (existing_pid, resolved_team)
                };
                seat_to_player.insert(ti.team, (pid, tid));
            }
        }

        let scenario_max_team = seat_to_player
            .values()
            .map(|&(_, tid)| tid.0.saturating_add(1))
            .max()
            .unwrap_or(0);
        let scenario_max_slot = map
            .authored_starting_units
            .iter()
            .enumerate()
            .filter(|(idx, _)| !map.authored_unit_meta.get(*idx).is_some_and(|m| m.neutral))
            .map(|(_, au)| {
                seat_to_player
                    .get(&au.slot)
                    .map_or(au.slot, |&(_, tid)| tid.0)
                    .saturating_add(1)
            })
            .max()
            .unwrap_or(0);

        let effective_teams = team_count
            .max(
                config
                    .players
                    .iter()
                    .map(|p| p.team.0.saturating_add(1))
                    .max()
                    .unwrap_or(2),
            )
            .max(survival_seat.map_or(0, |seat| seat.team.0.saturating_add(1)))
            .max(if is_non_skirmish {
                scenario_max_team.max(scenario_max_slot)
            } else {
                0
            })
            .max(1);

        let unit_profiles = derive_unit_profiles(&registry);
        let has_non_air_jet_model = compute_has_non_air_jet_model(&registry, &unit_profiles);
        let placeable_structure_types =
            compute_placeable_structure_types(&registry, &unit_profiles);
        let work_rules = crate::work::bind(&registry);
        let turret_kinematics = crate::work::bind_turret_kinematics(&registry);
        let cargo_forms = crate::cargo::bind(&registry);
        let limb_rigs = crate::work::bind_rigs(&registry);
        let weapons = weapon_tables(&registry);

        let mut player_teams = BTreeMap::new();
        let mut player_credits = BTreeMap::new();
        for slot in &config.players {
            let team = if is_non_skirmish {
                seat_to_player
                    .get(&slot.id.0)
                    .map_or(slot.team, |&(_, tid)| tid)
            } else {
                slot.team
            };
            player_teams.insert(slot.id, team);
            let initial = if slot.control == rw_types::PlayerControl::Observer {
                0
            } else {
                config.starting_credits
            };
            player_credits.insert(slot.id, CreditBalance::new(initial));
        }
        if is_non_skirmish {
            for &(pid, tid) in seat_to_player.values() {
                player_teams.insert(pid, tid);
                player_credits
                    .entry(pid)
                    .or_insert_with(|| CreditBalance::new(config.starting_credits));
            }
        }
        if let Some(seat) = survival_seat
            && seat.created_missing_side
        {
            player_teams.entry(seat.player).or_insert(seat.team);
            player_credits
                .entry(seat.player)
                .or_insert_with(|| CreditBalance::new(0));
        }
        for idx in 0..effective_teams {
            let pid = PlayerId(idx);
            let tid = TeamId(idx);
            if let std::collections::btree_map::Entry::Vacant(e) = player_teams.entry(pid) {
                e.insert(tid);
                let team_has_player = config
                    .players
                    .iter()
                    .any(|s| s.team == tid && s.control != rw_types::PlayerControl::Observer);
                let is_auto_wave_seat = survival_seat.is_some_and(|seat| seat.team == tid);
                player_credits.insert(
                    pid,
                    CreditBalance::new(if team_has_player || is_auto_wave_seat {
                        0
                    } else {
                        config.starting_credits
                    }),
                );
            }
        }
        if let Some(sc) = &map.scenario {
            for ti in &sc.team_info {
                if let Some(cr) = ti.credits {
                    if is_non_skirmish && let Some(&(pid, _)) = seat_to_player.get(&ti.team) {
                        if !config
                            .players
                            .iter()
                            .any(|s| s.id == pid && s.control == rw_types::PlayerControl::Observer)
                        {
                            player_credits.insert(pid, CreditBalance::new(cr));
                        }
                    } else {
                        let target_tid = TeamId(ti.team);
                        for (&pid, &tid) in &player_teams {
                            if tid == target_tid
                                && !config.players.iter().any(|s| {
                                    s.id == pid && s.control == rw_types::PlayerControl::Observer
                                })
                            {
                                player_credits.insert(pid, CreditBalance::new(cr));
                            }
                        }
                    }
                }
            }
        }

        let tc = usize::from(effective_teams);
        let mut team_credits = vec![0_i32; tc];
        for (&pid, &bal) in &player_credits {
            let is_obs = config
                .players
                .iter()
                .any(|s| s.id == pid && s.control == rw_types::PlayerControl::Observer);
            if !is_obs
                && let Some(&tid) = player_teams.get(&pid)
                && let Some(slot) = team_credits.get_mut(usize::from(tid.0))
            {
                *slot = slot.saturating_add(bal.whole());
            }
        }
        let spatial = SpatialGrid::new(
            map.world_width(),
            map.world_height(),
            map.tile_size.saturating_mul(Fixed::from_int(4)),
        );
        let mut effective_fog_mode = config.effective_fog_mode();
        if let Some(fog_str) = map.scenario.as_ref().and_then(|sc| sc.fog_mode.as_deref()) {
            match fog_str.trim().to_ascii_lowercase().as_str() {
                "none" => effective_fog_mode = FogMode::None,
                "los" if effective_fog_mode != FogMode::None => effective_fog_mode = FogMode::Los,
                "map" if config.fog_mode.is_none() => {
                    effective_fog_mode = FogMode::Regular;
                }
                _ => {}
            }
        }
        let mut fog = FogOfWar::with_elevation_tactics(
            &map,
            effective_teams,
            effective_fog_mode,
            config.elevation_tactics,
        );
        if config.revealed_map {
            fog.set_terrain_revealed(true);
        }
        let pathing = PathingEngine::new(&map);

        let default_unit_profile = UnitSimProfile::derive_from_proto(&rw_types::UnitProto {
            id: UnitTypeId(0),
            code_name: String::from("fallback"),
            display_name: String::from("Fallback"),
            move_domain: rw_types::MoveDomain::Land,
            max_hp: 100,
            max_shield: 0,
            cost_credits: 100,
            build_time_ticks: 60,
            move_speed: Fixed::from_int(4),
            turn_rate_per_tick: 512,
            radius: Fixed::HALF,
            sight_range: Fixed::from_int(10),
            weapons: Vec::new(),
            abilities: Vec::new(),
            visual: rw_types::UnitVisualProto {
                silhouette: rw_types::ChassisSilhouette::TrackedHull,
                primary_gunmetal: rw_types::Rgba8::from_rgb(0x20, 0x24, 0x30),
                secondary_plate: rw_types::Rgba8::from_rgb(0x30, 0x38, 0x48),
                neon_accent: rw_types::CYBERPUNK_HUD.accent_cyan,
                emissive_intensity: Fixed::ONE,
                trail_style: rw_types::TrailStyle::None,
                strategic_icon: rw_types::StrategicIcon::Tank,
                scale: Fixed::ONE,
                sprite: None,
            },
            traits: rw_types::UnitTraitsProto::default(),
        });
        let default_weapon_profile = WeaponSimProfile::default();
        let unit_hot_cache = build_unit_hot_cache(
            &registry,
            &unit_profiles,
            &default_unit_profile,
            &work_rules,
            &weapons.profiles,
            &weapons.indices,
            &default_weapon_profile,
            &weapons.threats,
        );
        let min_land_elevation = map.min_land_elevation();
        let (min_elev, max_elev) = map
            .elevation
            .iter()
            .fold((u8::MAX, 0_u8), |(lo, hi), &e| (lo.min(e), hi.max(e)));
        let elevation_span = max_elev.saturating_sub(min_elev);

        let primary_player = config
            .players
            .iter()
            .find(|s| s.control == rw_types::PlayerControl::Human)
            .or_else(|| {
                config
                    .players
                    .iter()
                    .find(|s| s.control != rw_types::PlayerControl::Observer)
            })
            .map_or(PlayerId(0), |s| s.id);
        let primary_team = player_teams
            .get(&primary_player)
            .copied()
            .unwrap_or(TeamId(0));
        let cached_scenario = map.scenario.clone().map(Arc::new);
        let scenario_runtime = cached_scenario.as_ref().map(|sc| {
            Box::new(crate::scenario::ScenarioRuntime::from_scenario(
                sc,
                seat_to_player,
                primary_player,
                primary_team,
            ))
        });

        let survival_state = survival_seat.map(|seat| {
            Box::new(crate::survival::SurvivalState::new(
                &map,
                &registry,
                &config.players,
                seat,
                game_mode_flags.survival_classic_waves,
                i32::from(game_mode_flags.survival_difficulty),
            ))
        });
        let ground_mark_bucket_cols = map.width_usize().div_ceil(3).max(1);
        let ground_mark_bucket_rows = map.height_usize().div_ceil(3).max(1);
        let mut world = Self {
            game_mode_flags,
            trees: Vec::with_capacity(map.trees.len()),
            tree_tile_buckets: vec![Vec::new(); map.tiles.len()],
            tree_log: TreeEditLog::default(),
            config: MatchConfig {
                mode_rules: config.mode_rules.map(|_| game_mode_flags),
                unit_cap_per_team: config.effective_unit_cap(),
                tick_hz: SIM_TICK_HZ,
                fog_mode: Some(effective_fog_mode),
                ..config
            },
            map,
            max_target_radius: max_target_radius(&registry),
            detonate_ability: Self::resolve_detonate_ability(&registry),
            registry,
            unit_profiles,
            unit_hot_cache,
            has_non_air_jet_model,
            placeable_structure_types,
            work_rules,
            turret_kinematics,
            cargo_forms,
            limb_rigs,
            ground_marks: Vec::new(),
            ground_mark_buckets: vec![
                Vec::new();
                ground_mark_bucket_cols
                    .saturating_mul(ground_mark_bucket_rows)
            ],
            ground_mark_bucket_cols,
            ground_mark_bucket_rows,
            emitters: Vec::new(),
            weapon_profiles: weapons.profiles,
            weapon_proto_indices: weapons.indices,
            weapon_threat_info: weapons.threats,
            default_unit_profile,
            default_weapon_profile,
            tick: Tick::ZERO,
            sim_clock_ms: 0,
            next_work_item_id: 0,
            pending_scout_releases: Vec::new(),
            retired_pod_sources: BTreeMap::new(),
            pod_flights: Vec::new(),
            binary_flights: Vec::new(),
            recent_transport_exits: Vec::new(),
            bomber_states: Vec::new(),
            attack_paths: Vec::new(),
            last_victory_check_ms: -1_000,
            seed,
            rng: ChaCha8Rng::seed_from_u64(seed),
            rng_samples: 0,
            player_teams,
            player_credits,
            player_spawn_tiles: BTreeMap::new(),
            surrendered_players: BTreeSet::new(),
            team_credits,
            team_invincible: vec![false; tc],
            team_ai_freeze_ticks: vec![0; tc],
            ai_directives: vec![AiDirective::default(); tc],
            units: UnitArena::with_capacity(256),
            projectiles: ProjectileArena::with_capacity(256),
            object_seq: 0,
            active_nuke_waves: Vec::new(),
            in_instant_shot_pass: false,
            carrier_crashes: Vec::new(),
            wrecks: WreckArena::with_capacity(128),
            active_effects: Vec::with_capacity(64),
            spatial,
            fog,
            fog_dirty: true,
            pathing,
            pending_death_heat: vec![Vec::new(); tc],
            pending_commands: BTreeMap::new(),
            queued_command_log: Vec::new(),
            pending_spawn_events: Vec::new(),
            pending_hook_deaths: Vec::new(),
            pending_capture_events: Vec::new(),
            pending_hook_damages: Vec::new(),
            pending_hook_builds: Vec::new(),
            executed_commands: 0,
            mod_state_hash: *blake3::hash(b"rw-mod-state-empty-v1").as_bytes(),
            winner_team: None,
            is_draw: false,
            match_defeated: false,
            match_over_tick: None,
            eliminated_teams: vec![false; tc],
            out_of_production_teams: vec![false; tc],
            ever_had_units: vec![false; tc],
            owner_history: BTreeMap::new(),
            ever_had_command_center: vec![false; tc],
            match_start_dispatched: false,
            next_internal_order_id: 1_000_000,
            min_land_elevation,
            elevation_span,
            scratch_danger_clusters: Vec::new(),
            scratch_danger_threats: Vec::with_capacity(128),
            scratch_danger_threats1: Vec::new(),
            scratch_contact_bodies: Vec::new(),
            scratch_contact_last: Vec::new(),
            scratch_multi_unit_leaders: Vec::new(),
            scratch_air_neighbors: Vec::new(),
            scratch_classic_solver: crate::pathing::ClassicPathSolver::default(),
            scratch_boarding_targets: Vec::new(),
            scratch_approach_candidates: Vec::new(),
            cached_firing_approach: Vec::new(),
            scratch_live_structures: Vec::new(),
            scratch_visible_structures: Vec::new(),
            scratch_factory_stepped: Vec::new(),
            scratch_proj_order: Vec::new(),
            scratch_laser_hits: Vec::new(),
            scratch_laser_pending_hp: Vec::new(),
            scratch_nuke_hits: Vec::new(),
            tick_scratch: Box::default(),
            has_pending_modular_damage: false,
            building_obstacles_sig: 0,
            building_obstacles_dirty: true,
            spatial_combat_clean: false,
            nautilus_presence: 1,
            parked_density: Vec::new(),
            parked_density_tick: None,
            last_multi_target_fallback_scans: 0,
            survival_state,
            scenario_runtime,
            cached_scenario,
        };
        if world.map.tree_source_order.len() == world.map.trees.len()
            && !world.map.tree_source_order.is_empty()
        {
            let mut order: Vec<usize> = (0..world.map.trees.len()).collect();
            order.sort_by_key(|&i| (world.map.tree_source_order[i], i));
            for idx in order {
                let tree = world.map.trees[idx];
                world.spawn_destructible_tree(tree.pos, tree.tree_type, tree.sub_type);
            }
        } else {
            for idx in 0..world.map.trees.len() {
                let tree = world.map.trees[idx];
                world.spawn_destructible_tree(tree.pos, tree.tree_type, tree.sub_type);
            }
        }
        if let Some(sc) = world.cached_scenario.clone()
            && !sc.reveal_tiles.is_empty()
        {
            world.apply_scenario_reveal_tiles(&sc.reveal_tiles, &sc.reveal_tile_radii);
        }
        // Automatically enforce scenario `team_info.lockAiDifficulty` passive income
        // multipliers for all non-human, non-observer seats immediately at world construction.
        if let Some(rt) = &world.scenario_runtime {
            let locked: Vec<(PlayerId, i32)> = rt
                .locked_ai_difficulties
                .iter()
                .map(|(&p, &d)| (p, d))
                .collect();
            for (pid, raw_lock) in locked {
                if !world.is_player_human_or_observer(pid) {
                    let mult = crate::scenario::ScenarioAiDifficulty::from_lock_level(raw_lock)
                        .income_multiplier_pct();
                    world
                        .config
                        .player_income_multiplier_pct
                        .insert(pid.0, mult);
                }
            }
        }
        world.tree_log.recording = true;
        world
    }

    /// Explicit tree edits for save games and replay recording.
    #[must_use]
    pub fn tree_edits(&self) -> &[(Tick, TreeEdit)] {
        &self.tree_log.edits
    }

    /// Applies the active game mode's baked rules, falling back per omitted flag.
    pub fn set_game_mode_flags(
        &mut self,
        is_sandbox: Option<bool>,
        allow_nukes: Option<bool>,
        experimental_wars: Option<bool>,
    ) {
        let defaults = rw_types::ModeRules::default();
        self.game_mode_flags = rw_types::ModeRules {
            is_sandbox: is_sandbox.unwrap_or(defaults.is_sandbox),
            allow_nukes: allow_nukes.unwrap_or(defaults.allow_nukes),
            experimental_wars: experimental_wars.unwrap_or(defaults.experimental_wars),
            ..self.game_mode_flags
        };
        self.config.mode_rules = Some(self.game_mode_flags);
    }

    /// Maximum buildable/producible unit `tech_level` allowed by the active game mode (`1..=4`, default `4`).
    #[must_use]
    pub const fn max_tech_level(&self) -> u8 {
        self.game_mode_flags.tech_level_cap
    }

    /// Sets the active game mode's maximum allowed `tech_level` (`1..=4`).
    pub fn set_max_tech_level(&mut self, cap: u8) {
        self.game_mode_flags.tech_level_cap = cap.clamp(1, 4);
        self.config.mode_rules = Some(self.game_mode_flags);
    }

    /// Returns whether firing from inside fog reveals non-stealth shooters (`V01`; stock default `false`).
    #[must_use]
    pub const fn reveal_on_fire(&self) -> bool {
        self.game_mode_flags.reveal_on_fire
    }

    /// Enables or disables temporary reveal-on-fire visibility (`V01`).
    pub const fn set_reveal_on_fire(&mut self, enabled: bool) {
        self.game_mode_flags.reveal_on_fire = enabled;
        self.config.mode_rules = Some(self.game_mode_flags);
    }

    /// Returns whether ordinary autonomous targeting requires terrain sight (`V02`; stock default `false`).
    #[must_use]
    pub const fn passive_requires_sight(&self) -> bool {
        self.game_mode_flags.passive_requires_sight
    }

    /// Enables or disables requiring terrain sight for ordinary autonomous targeting (`V02`).
    pub const fn set_passive_requires_sight(&mut self, enabled: bool) {
        self.game_mode_flags.passive_requires_sight = enabled;
        self.config.mode_rules = Some(self.game_mode_flags);
    }

    /// Whether the active game mode enables sandbox rules.
    #[must_use]
    pub const fn is_sandbox(&self) -> bool {
        self.game_mode_flags.is_sandbox
    }

    /// Mode-level nuclear permission, independent of the match's silo toggle.
    #[must_use]
    pub const fn nukes_allowed(&self) -> bool {
        self.game_mode_flags.allow_nukes
    }

    /// Whether production may include starting-army-only units.
    #[must_use]
    pub const fn can_produce_starter_units(&self) -> bool {
        self.is_sandbox() || self.game_mode_flags.experimental_wars
    }

    /// Live and felled trees in stable spawn order.
    #[must_use]
    pub fn trees(&self) -> &[DestructibleTree] {
        &self.trees
    }

    /// Persistent impact records in creation order.
    #[must_use]
    pub fn ground_marks(&self) -> &[GroundMark] {
        &self.ground_marks
    }

    #[must_use]
    pub fn explosion_emitters(&self) -> &[ExplosionEmitter] {
        &self.emitters
    }

    pub(crate) fn spawn_explosion_emitters(&mut self, pos: Vec2Fx) {
        for (kind, remaining_ticks) in [(EmitterKind::Smoke, 280), (EmitterKind::Ash, 330)] {
            let creation_seq = self.allocate_object();
            self.emitters.push(ExplosionEmitter {
                creation_seq,
                pos,
                kind,
                remaining_ticks,
            });
        }
    }

    /// Count of admitted permanent ground marks on the battlefield.
    #[must_use]
    pub const fn ground_mark_count(&self) -> usize {
        self.ground_marks.len()
    }

    /// Indices of stationary trunks in a tile, including felled entries.
    #[must_use]
    pub fn tree_indices_in_tile(&self, tx: i32, ty: i32) -> &[usize] {
        self.map
            .tile_index(TilePos::new(tx, ty))
            .and_then(|idx| self.tree_tile_buckets.get(idx))
            .map_or(&[], Vec::as_slice)
    }

    /// Object numbers span all arenas and are never returned to the allocator.
    pub(crate) fn allocate_object(&mut self) -> u64 {
        self.object_seq += 1;
        self.object_seq
    }

    /// Evaluates strict per-axis ground scorch mark occupancy (`outer = 25 px` normal / `45 px`
    /// nuclear, `inner = 5 px`, requiring `< 3` outer and `0` inner same-category marks) and
    /// allocates one shared object ID on admission (`A0047`/`A0048`/`A0051`).
    pub(crate) fn try_add_ground_mark(
        &mut self,
        x_px: f32,
        y_px: f32,
        category: GroundMarkCategory,
    ) -> bool {
        let outer = match category {
            GroundMarkCategory::Normal => 25.0_f32,
            GroundMarkCategory::Nuclear => 45.0_f32,
        };
        let inner = 5.0_f32;
        let mut outer_count = 0_u32;
        let mut inner_count = 0_u32;
        let cols = self.ground_mark_bucket_cols;
        let rows = self.ground_mark_bucket_rows;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped bucket indices fit cleanly in isize"
        )]
        let (cx, cy) = (
            ((x_px / 60.0_f32).floor() as isize).clamp(0, cols.saturating_sub(1).cast_signed()),
            ((y_px / 60.0_f32).floor() as isize).clamp(0, rows.saturating_sub(1).cast_signed()),
        );
        let x_min = (cx - 1).max(0).cast_unsigned();
        let x_max = (cx + 1)
            .min(cols.saturating_sub(1).cast_signed())
            .cast_unsigned();
        let y_min = (cy - 1).max(0).cast_unsigned();
        let y_max = (cy + 1)
            .min(rows.saturating_sub(1).cast_signed())
            .cast_unsigned();
        for by in y_min..=y_max {
            let row_off = by * cols;
            for bx in x_min..=x_max {
                if let Some(bucket) = self.ground_mark_buckets.get(row_off + bx) {
                    for &mark_idx in bucket {
                        let Some(mark) = self.ground_marks.get(mark_idx) else {
                            continue;
                        };
                        if mark.category != category {
                            continue;
                        }
                        let dx = (f32::from_bits(mark.x_bits) - x_px).abs();
                        let dy = (f32::from_bits(mark.y_bits) - y_px).abs();
                        if dx < outer && dy < outer {
                            outer_count += 1;
                            if dx < inner && dy < inner {
                                inner_count += 1;
                            }
                        }
                    }
                }
            }
        }
        if outer_count >= 3 || inner_count >= 1 {
            return false;
        }
        let creation_seq = self.allocate_object();
        let (variation, width_px, height_px) = match category {
            GroundMarkCategory::Normal => {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the variation stream uses the low word of seed and tick"
                )]
                let frame_tick = (self.tick.0 as i32).wrapping_add(1);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the variation stream uses the low word of seed and tick"
                )]
                let draw = crate::combat::unit_scatter_rand(
                    self.seed as i32,
                    frame_tick,
                    creation_seq.cast_signed(),
                    x_px,
                    y_px,
                    0,
                    0,
                    4,
                    0,
                );
                (u8::try_from(draw).unwrap_or_default(), 50, 40)
            }
            GroundMarkCategory::Nuclear => (0, 180, 160),
        };
        let mark_idx = self.ground_marks.len();
        self.ground_marks.push(GroundMark {
            creation_seq,
            variation,
            width_px,
            height_px,
            x_bits: x_px.to_bits(),
            y_bits: y_px.to_bits(),
            category,
        });
        let b_idx = cy.cast_unsigned() * cols + cx.cast_unsigned();
        if let Some(bucket) = self.ground_mark_buckets.get_mut(b_idx) {
            bucket.push(mark_idx);
        }
        true
    }

    /// Fells all standing destructible trees whose center falls inside the expanded structure
    /// placement rectangle `[min_x..=max_x, min_y..=max_y]` (`SC-019`).
    pub(crate) fn fell_trees_in_rect(
        &mut self,
        clear_area: crate::StructureFootprint,
        min_x: Fixed,
        min_y: Fixed,
        max_x: Fixed,
        max_y: Fixed,
    ) {
        if self.trees.is_empty() {
            return;
        }
        let mut to_fell: Vec<usize> = Vec::new();
        for ty in clear_area.min.y.saturating_sub(1)..=clear_area.max.y.saturating_add(1) {
            for tx in clear_area.min.x.saturating_sub(1)..=clear_area.max.x.saturating_add(1) {
                let Some(tile_idx) = self.map.tile_index(TilePos::new(tx, ty)) else {
                    continue;
                };
                if let Some(bucket) = self.tree_tile_buckets.get(tile_idx) {
                    for &tree_idx in bucket {
                        if let Some(tree) = self.trees.get(tree_idx)
                            && !tree.felled
                            && tree.pos.x >= min_x
                            && tree.pos.x <= max_x
                            && tree.pos.y >= min_y
                            && tree.pos.y <= max_y
                        {
                            to_fell.push(tree_idx);
                        }
                    }
                }
            }
        }
        to_fell.sort_unstable();
        to_fell.dedup();
        for tree_idx in to_fell {
            let dmg = self
                .trees
                .get(tree_idx)
                .map_or(100, |t| t.hp.max(t.max_hp).max(100));
            let _ = self.damage_destructible_tree(
                tree_idx,
                dmg,
                Vec2Fx::new(Fixed::ZERO, Fixed::NEG_ONE),
            );
        }
    }

    /// Adds a standing tree and returns its stable zero-based ID.
    pub fn spawn_destructible_tree(
        &mut self,
        pos: Vec2Fx,
        tree_type: u8,
        sub_type: Option<u8>,
    ) -> u32 {
        let pos = self.map.clamp_world_pos(pos);
        if self.tree_log.recording {
            self.tree_log.edits.push((
                self.tick,
                TreeEdit::Spawn(crate::map::MapTreePlacement {
                    pos,
                    tree_type,
                    sub_type,
                }),
            ));
        }
        let idx = self.trees.len();
        let id = u32::try_from(idx).unwrap_or(u32::MAX);
        let creation_seq = self.allocate_object();
        self.trees.push(DestructibleTree {
            anchor: pos,
            id,
            creation_seq,
            pos,
            hp: 100,
            hp_bits: 100_f32.to_bits(),
            max_hp: 100,
            felled: false,
            fall_angle_deg: -90,
            fall_angle_bits: (-90.0_f32).to_bits(),
            tree_type,
            sub_type,
        });
        if let Some(tile) = self.map.tile_index(self.map.world_to_tile(pos)) {
            self.tree_tile_buckets[tile].push(idx);
        }
        id
    }

    /// Applies contact damage. Returns true only on the killing hit.
    /// `push_dir` points from the pushing unit towards the trunk.
    pub fn damage_destructible_tree(&mut self, idx: usize, dmg: i32, push_dir: Vec2Fx) -> bool {
        let Some(tree) = self.trees.get_mut(idx) else {
            return false;
        };
        if tree.felled || dmg <= 0 {
            return false;
        }
        if self.tree_log.recording {
            self.tree_log.edits.push((
                self.tick,
                TreeEdit::Damage {
                    id: tree.id,
                    damage: dmg,
                    push_dir,
                },
            ));
        }
        self.hit_tree(idx, f32::from_bits(Single::from_int(dmg)), push_dir)
    }

    pub(crate) fn hit_tree(&mut self, idx: usize, damage: f32, push_dir: Vec2Fx) -> bool {
        let tree = &mut self.trees[idx];
        let remaining = f32::from_bits(tree.hp_bits) - damage;
        tree.hp_bits = remaining.to_bits();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "nearest whole HP for display"
        )]
        {
            tree.hp = remaining.round() as i32;
        }
        if remaining > 0.0 {
            return false;
        }
        tree.felled = true;
        let dx = push_dir.x.to_f32();
        let dy = push_dir.y.to_f32();
        let deg_f32 = crate::pixel::bearing_degrees(dx, dy);
        tree.fall_angle_bits = deg_f32.to_bits();
        tree.shift_fallen_center();
        let angle = u32::from(push_dir.angle().to_raw());
        tree.fall_angle_deg =
            i16::try_from(((angle * 360 + 32_768) >> 16) % 360).unwrap_or_default();
        true
    }

    /// Applies area-blast damage to a standing tree (`G16`), felling it away from `blast_pos`
    /// (`bearing(treeXY, blastXY) + 180°`) on its lethal hit.
    pub(crate) fn damage_tree_from_blast(
        &mut self,
        idx: usize,
        damage: f32,
        blast_pos: Vec2Fx,
    ) -> bool {
        let Some(tree) = self.trees.get_mut(idx) else {
            return false;
        };
        if tree.felled || damage <= 0.0_f32 {
            return false;
        }
        let remaining = f32::from_bits(tree.hp_bits) - damage;
        tree.hp_bits = remaining.to_bits();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "nearest whole HP for display"
        )]
        {
            tree.hp = remaining.round() as i32;
        }
        if remaining > 0.0_f32 {
            return false;
        }
        tree.felled = true;
        let deg =
            (crate::pixel::heading_degrees(blast_pos - tree.pos) + 180.0_f32).rem_euclid(360.0_f32);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "wrapped degrees in [0, 360) fit cleanly in i16"
        )]
        {
            tree.fall_angle_bits = deg.to_bits();
            tree.shift_fallen_center();
            tree.fall_angle_deg = (deg.round() as i16) % 360;
        }
        true
    }

    /// Collects tree state independently of unit and combat snapshots.
    #[must_use]
    pub fn tree_snapshots(&self) -> Vec<TreeSnapshot> {
        self.trees
            .iter()
            .map(|t| TreeSnapshot {
                id: t.id,
                pos: t.pos,
                hp: t.hp,
                max_hp: t.max_hp,
                felled: t.felled,
                fall_angle_deg: t.fall_angle_deg,
                tree_type: t.tree_type,
                sub_type: t.sub_type,
            })
            .collect()
    }

    /// Returns the authoritative winning team once match victory is decided.
    #[must_use]
    pub const fn winner_team(&self) -> Option<TeamId> {
        self.winner_team
    }

    /// Returns `true` if the match ended in a draw.
    #[must_use]
    pub const fn is_draw(&self) -> bool {
        self.is_draw
    }

    /// Returns `true` if the match ended in terminal defeat (including solo mission loss with
    /// no opposing team to declare winner, or an explicit `Lose` scenario trigger).
    #[must_use]
    pub const fn is_defeat(&self) -> bool {
        self.match_defeated
    }

    /// Returns `true` if a winner, draw, or terminal defeat has been declared.
    #[must_use]
    pub const fn is_match_over(&self) -> bool {
        self.winner_team.is_some() || self.is_draw || self.match_defeated
    }

    /// Returns `true` if `team` has been eliminated under the active [`WinCondition`].
    #[must_use]
    pub fn is_team_eliminated(&self, team: TeamId) -> bool {
        self.eliminated_teams
            .get(usize::from(team.0))
            .copied()
            .unwrap_or(false)
    }

    /// Returns `true` if `team` has lost all factories, command centers, and builders while still
    /// keeping surviving units on the field (Stage-1 defeat state).
    #[must_use]
    pub fn is_team_out_of_production(&self, team: TeamId) -> bool {
        self.out_of_production_teams
            .get(usize::from(team.0))
            .copied()
            .unwrap_or(false)
    }

    /// Returns `true` if `player` has committed an individual surrender (`N12`/`R16`).
    #[must_use]
    pub fn has_surrendered(&self, player: PlayerId) -> bool {
        self.surrendered_players.contains(&player)
    }

    /// Returns the deterministic set of players who have committed an individual surrender.
    #[must_use]
    pub const fn surrendered_players(&self) -> &BTreeSet<PlayerId> {
        &self.surrendered_players
    }

    /// Returns `true` if `player` occupies a passive [`rw_types::PlayerControl::Observer`] slot.
    #[must_use]
    pub fn is_player_observer(&self, player: PlayerId) -> bool {
        self.config
            .players
            .iter()
            .any(|slot| slot.id == player && slot.control == rw_types::PlayerControl::Observer)
    }

    /// Returns `true` if `player` occupies a [`rw_types::PlayerControl::Human`] or
    /// [`rw_types::PlayerControl::Observer`] slot.
    #[must_use]
    pub fn is_player_human_or_observer(&self, player: PlayerId) -> bool {
        self.config.players.iter().any(|slot| {
            slot.id == player
                && matches!(
                    slot.control,
                    rw_types::PlayerControl::Human | rw_types::PlayerControl::Observer
                )
        })
    }

    /// Returns the live mobile unit count for `team` (including embarked passengers and deployed
    /// mobile units, excluding authored structures; `SC-003`).
    #[must_use]
    pub fn team_unit_count(&self, team: TeamId) -> u32 {
        let mut count = 0_u32;
        for u in self.units.dense_slice() {
            if u.team == team && self.unit_counts_toward_cap(u) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Returns whether `u` counts toward the player's unit cap (`RC1642`: deployed mobile
    /// units retain unit-cap counting even when temporarily flagged as structures).
    #[inline]
    #[must_use]
    pub fn unit_counts_toward_cap(&self, u: &UnitState) -> bool {
        !self.profile_for(u.unit_type).is_structure
    }

    /// Returns the live mobile unit count owned by `player` (including embarked passengers
    /// and deployed mobile units, excluding authored structures).
    #[must_use]
    pub fn player_unit_count(&self, player: PlayerId) -> u32 {
        let mut count = 0_u32;
        for u in self.units.dense_slice() {
            if u.owner == player && self.unit_counts_toward_cap(u) {
                count = count.saturating_add(1);
            }
        }
        count
    }

    /// Returns the total unit-cap count for `player`: live cap-counted units owned by `player`
    /// (including embarked passengers and deployed mobile units) PLUS queued non-upgrade unit
    /// items in `player`'s factories.
    #[must_use]
    pub fn player_unit_and_queue_count(&self, player: PlayerId) -> u32 {
        let mut count = 0_u32;
        for u in self.units.dense_slice() {
            if u.owner != player {
                continue;
            }
            if self.unit_counts_toward_cap(u) {
                count = count.saturating_add(1);
            }
            let queued = u32::try_from(
                u.production_queue
                    .iter()
                    .filter(|item| !item.is_upgrade)
                    .count(),
            )
            .unwrap_or(u32::MAX);
            count = count.saturating_add(queued);
        }
        count
    }

    /// Returns the total unit-cap count for `team`: live cap-counted units (including embarked
    /// passengers and deployed mobile units) PLUS all queued non-upgrade items across `team`'s
    /// factory production queues (`SC-003`).
    #[must_use]
    pub fn team_unit_and_queue_count(&self, team: TeamId) -> u32 {
        let mut count = 0_u32;
        for u in self.units.dense_slice() {
            if u.team != team {
                continue;
            }
            if self.unit_counts_toward_cap(u) {
                count = count.saturating_add(1);
            }
            let queued = u32::try_from(
                u.production_queue
                    .iter()
                    .filter(|item| !item.is_upgrade)
                    .count(),
            )
            .unwrap_or(u32::MAX);
            count = count.saturating_add(queued);
        }
        count
    }

    /// Returns `true` if Sandbox god-mode invincibility is enabled for `team`.
    #[must_use]
    pub fn is_team_invincible(&self, team: TeamId) -> bool {
        self.team_invincible
            .get(usize::from(team.0))
            .copied()
            .unwrap_or(false)
    }

    /// Returns `true` if AI execution is currently frozen for `team` via `SandboxSetFreezeAi`.
    #[must_use]
    pub fn is_ai_frozen(&self, team: TeamId) -> bool {
        self.ai_freeze_ticks(team) > 0
    }

    /// Returns remaining AI freeze ticks for `team` (`0` = unfrozen, `u32::MAX` = indefinite).
    #[must_use]
    pub fn ai_freeze_ticks(&self, team: TeamId) -> u32 {
        self.team_ai_freeze_ticks
            .get(usize::from(team.0))
            .copied()
            .unwrap_or(0)
    }

    /// Spawns initial match armies for all configured teams/spawns according to
    /// [`MatchConfig::starting_units`] (`Default`, `SmallArmy`, `ThreeEngineers`,
    /// `ThreeEngineersNoCc`, `ExperimentalSpider`) plus any map-authored
    /// Returns the canonical starting unit composition for `preset`
    /// (excluding any map-specific `extra_starting_units`).
    #[must_use]
    pub const fn canonical_starting_units_for_preset(
        preset: StartingUnitsPreset,
    ) -> &'static [(&'static str, u32)] {
        canonical_starting_units_for_preset(preset)
    }

    /// Spawns canonical starting forces for every non-observer player slot according to
    /// [`MatchConfig::effective_starting_units`] (honoring exact map-authored starting unit
    /// positions in [`MapData::authored_starting_units`] when present, or falling back to
    /// [`MapData::spawns`] + [`MapData::extra_starting_units`]).
    ///
    /// # Errors
    /// Reports unresolved references before spawning or a failed placement.
    pub fn spawn_match_starting_units(&mut self) -> Result<(), SimError> {
        let planned = self.plan_match_starting_unit_commands(None)?;
        let mut spawned_ids = Vec::with_capacity(planned.len());
        let is_authored_scenario = !self.map.authored_starting_units.is_empty()
            && self
                .map
                .scenario
                .as_ref()
                .is_some_and(crate::map::MapScenario::is_non_skirmish_scenario);
        for cmd in planned {
            if let SimCommand::SandboxSpawnUnit {
                team,
                owner,
                unit_type,
                pos,
                ..
            } = cmd
            {
                let eff_owner = owner.unwrap_or_else(|| self.default_owner_for_team(team));
                let uid = self
                    .spawn_unit_with_owner(team, eff_owner, unit_type, pos)
                    .ok_or(SimError::StartingPlacementFailed(unit_type))?;
                if !is_authored_scenario {
                    let preset = self.config.effective_starting_units(eff_owner);
                    self.apply_starting_preset_drop_state(uid, preset);
                }
                spawned_ids.push(uid);
            }
        }
        let _ = spawned_ids;
        self.apply_scenario_tick0_setup();
        self.fog_dirty = true;
        Ok(())
    }

    /// Applies stock starting-unit orientation (`90°`) and drop-in height (`170 px` = `8.5 t`,
    /// initial fall speed `1.5 px/t`) for opted-in custom starting presets (`P10`).
    pub fn apply_starting_preset_drop_state(&mut self, id: UnitId, preset: StartingUnitsPreset) {
        self.spatial_combat_clean = false;
        if !matches!(
            preset,
            StartingUnitsPreset::ExperimentalSpider
                | StartingUnitsPreset::ModularSpider
                | StartingUnitsPreset::FlyingFortress
                | StartingUnitsPreset::SupportHovertank
        ) {
            return;
        }
        let Some(unit_type) = self.units.get(id).map(|u| u.unit_type) else {
            return;
        };
        let profile = self.profile_for(unit_type).clone();
        if profile.is_structure {
            return;
        }
        let start_falling = self.work_rules(unit_type).start_falling_when_starting_unit;
        if let Some(u) = self.units.get_mut(id) {
            u.heading = AngleFx::QUARTER_TURN;
            u.motion.signed_heading_bits = Some(90.0_f32.to_bits());
            if start_falling {
                u.altitude = Fixed::from_ratio(17, 2); // 170 px = 8.5 tiles
                u.vertical_flight = Some(Box::new(crate::unit::VerticalFlight {
                    height_px: Fixed::from_int(170),
                    height_bits: 170.0_f32.to_bits(),
                    fall_speed: Fixed::from_ratio(3, 2), // 1.5 px/tick
                    fall_speed_bits: 1.5_f32.to_bits(),
                    phase: 0,
                    idle_ticks: 0,
                    bob_phase_deg_bits: 0,
                    approach: crate::unit::Approach::default(),
                }));
            }
            u.update_turret_world_transforms(&profile);
        }
    }

    /// Counts how many active (non-observer) seats in `players` actually require a generic
    /// map spawn marker from `self.map.spawns`.
    ///
    /// On standard skirmish maps, every active seat requires a usable map start marker.
    /// On scripted non-skirmish scenario maps (`Campaign` / `Challenge` / `Survival`), seats
    /// covered by `authored_starting_units` or the dedicated Survival wave seat do not consume
    /// a generic spawn marker, so 1-start scripted maps cleanly accept 1 active human seat or
    /// authored scenario rosters without false validation rejections.
    #[must_use]
    pub fn seats_requiring_spawn_marker(&self, players: &[rw_types::PlayerSlot]) -> usize {
        let is_scenario = self
            .map
            .scenario
            .as_ref()
            .is_some_and(crate::map::MapScenario::is_non_skirmish_scenario);
        let active = players
            .iter()
            .filter(|p| p.control != rw_types::PlayerControl::Observer);
        if !is_scenario {
            return active.count();
        }
        let survival_wave_player = self.survival_state.as_ref().map(|s| s.wave_player);
        if !self.map.authored_starting_units.is_empty() {
            let has_meta =
                self.map.authored_unit_meta.len() == self.map.authored_starting_units.len();
            let authored_slots: BTreeSet<u8> = self
                .map
                .authored_starting_units
                .iter()
                .enumerate()
                .filter(|(idx, _)| !(has_meta && self.map.authored_unit_meta[*idx].neutral))
                .map(|(_, au)| au.slot)
                .collect();
            return active
                .filter(|p| !authored_slots.contains(&p.id.0) && Some(p.id) != survival_wave_player)
                .count();
        }
        active
            .filter(|p| Some(p.id) != survival_wave_player)
            .count()
    }

    /// Shared dry-run validator for map starts, seat caps, static footprints, and collisions (`P02`/`P28`).
    ///
    /// # Errors
    /// Returns [`SimError::InvalidStartingSetup`] or [`SimError::InvalidStartingUnit`] before any world mutation.
    pub fn validate_starting_setup(
        &self,
        players: &[rw_types::PlayerSlot],
        mode_max_players: Option<u8>,
    ) -> Result<Vec<SimCommand>, SimError> {
        if let Some(first_issue) = self.map.validation_issues.first() {
            return Err(SimError::InvalidStartingSetup(first_issue.clone()));
        }
        let active_count = players
            .iter()
            .filter(|p| p.control != rw_types::PlayerControl::Observer)
            .count();
        if let Some(mode_cap) = mode_max_players
            && active_count > usize::from(mode_cap)
        {
            return Err(SimError::InvalidStartingSetup(format!(
                "active player count {active_count} exceeds game mode maximum {mode_cap}"
            )));
        }
        let needed_markers = self.seats_requiring_spawn_marker(players);
        if !self.map.spawns.is_empty() && needed_markers > self.map.spawns.len() {
            return Err(SimError::InvalidStartingSetup(format!(
                "active player count {needed_markers} exceeds usable map starts ({})",
                self.map.spawns.len()
            )));
        }
        let is_scenario = self
            .map
            .scenario
            .as_ref()
            .is_some_and(crate::map::MapScenario::is_non_skirmish_scenario);
        let cmds = self.plan_match_starting_unit_commands_for_players(players, None)?;
        let mut placed_structures: Vec<(crate::StructureFootprint, UnitTypeId, Vec2Fx)> =
            Vec::new();
        for cmd in &cmds {
            let SimCommand::SandboxSpawnUnit { unit_type, pos, .. } = *cmd else {
                continue;
            };
            let tile = self.map.world_to_tile(pos);
            if !self.map.in_bounds(tile) {
                return Err(SimError::InvalidStartingSetup(format!(
                    "starting unit {unit_type:?} at ({}, {}) is out of bounds",
                    tile.x, tile.y
                )));
            }
            let profile = self.profile_for(unit_type);
            if !is_scenario && profile.is_structure {
                let fp = self.structure_footprint(unit_type, tile);
                let domain = self
                    .registry
                    .unit(unit_type)
                    .map_or(MoveDomain::Land, |p| p.move_domain);
                for ty in fp.min.y..=fp.max.y {
                    for tx in fp.min.x..=fp.max.x {
                        let tpos = TilePos::new(tx, ty);
                        let Some(terrain) = self.map.tile_at(tpos) else {
                            return Err(SimError::InvalidStartingSetup(format!(
                                "starting structure {unit_type:?} footprint extends out of bounds at ({tx}, {ty})"
                            )));
                        };
                        let legal = match domain {
                            MoveDomain::Naval => matches!(
                                terrain,
                                rw_types::TerrainKind::DeepWater
                                    | rw_types::TerrainKind::ShallowWater
                            ),
                            MoveDomain::Hover | MoveDomain::Amphibious | MoveDomain::Air => true,
                            MoveDomain::Land => !matches!(
                                terrain,
                                rw_types::TerrainKind::DeepWater
                                    | rw_types::TerrainKind::MegastructureCliff
                            ),
                        };
                        if !legal {
                            return Err(SimError::InvalidStartingSetup(format!(
                                "starting structure {unit_type:?} placed on illegal terrain {terrain:?} at ({tx}, {ty})"
                            )));
                        }
                    }
                }
                for (prev_fp, _, prev_pos) in &placed_structures {
                    let overlaps = fp.min.x <= prev_fp.max.x
                        && fp.max.x >= prev_fp.min.x
                        && fp.min.y <= prev_fp.max.y
                        && fp.max.y >= prev_fp.min.y;
                    if overlaps || *prev_pos == pos {
                        return Err(SimError::InvalidStartingSetup(format!(
                            "starting structure {unit_type:?} overlaps another starting structure near ({}, {})",
                            tile.x, tile.y
                        )));
                    }
                }
                placed_structures.push((fp, unit_type, pos));
            }
        }
        Ok(cmds)
    }

    // Presets and map markers use explicit identifiers. Only a unique objective
    // can satisfy the headquarters role in a pack with a renamed headquarters.
    pub(crate) fn starting_type(&self, reference: &str) -> Result<UnitTypeId, SimError> {
        if let Some(unit) = self.registry.unit_by_code_name(reference) {
            return Ok(unit.id);
        }
        let units = &self.registry.units;
        if matches!(reference, "command_center" | "core:command_center") {
            let mut objectives = units
                .iter()
                .filter(|u| self.profile_for(u.id).role == UnitRole::CommandCenter);
            if let Some(unit) = objectives.next()
                && objectives.next().is_none()
            {
                return Ok(unit.id);
            }
        }
        Err(SimError::InvalidStartingUnit(reference.to_owned()))
    }

    /// Computes the exact list of canonical [`SimCommand::SandboxSpawnUnit`] commands spawned by
    /// [`Self::spawn_match_starting_units`] for the match's configured players.
    ///
    /// # Errors
    /// Fails the entire plan on an unresolved starting unit.
    pub fn plan_match_starting_unit_commands(
        &self,
        random_starts_seed: Option<u64>,
    ) -> Result<Vec<SimCommand>, SimError> {
        self.plan_match_starting_unit_commands_for_players(&self.config.players, random_starts_seed)
    }

    /// Computes canonical starting-unit [`SimCommand::SandboxSpawnUnit`] commands for `players`
    /// using the exact authored map positions and opening-preset rules of
    /// [`Self::spawn_match_starting_units`].
    ///
    /// # Errors
    /// Fails the entire plan on an unresolved starting unit.
    pub fn plan_match_starting_unit_commands_for_players(
        &self,
        players: &[rw_types::PlayerSlot],
        random_starts_seed: Option<u64>,
    ) -> Result<Vec<SimCommand>, SimError> {
        if let Some(first_issue) = self.map.validation_issues.first() {
            return Err(SimError::InvalidStartingSetup(first_issue.clone()));
        }
        let active_players: Vec<&rw_types::PlayerSlot> = players
            .iter()
            .filter(|p| p.control != rw_types::PlayerControl::Observer)
            .collect();
        let needed_markers = self.seats_requiring_spawn_marker(players);
        if !self.map.spawns.is_empty() && needed_markers > self.map.spawns.len() {
            return Err(SimError::InvalidStartingSetup(format!(
                "active player count {needed_markers} exceeds usable map starts ({})",
                self.map.spawns.len()
            )));
        }
        let spawn_pool_len = self.map.spawns.len().max(active_players.len());
        let mut spawn_indices: Vec<usize> = (0..spawn_pool_len).collect();
        if let Some(seed) = random_starts_seed
            && spawn_indices.len() > 1
        {
            let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
            let mut next_u64 = || {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            for i in (1..spawn_indices.len()).rev() {
                let j = usize::try_from(next_u64() % ((i as u64) + 1)).unwrap_or(0);
                spawn_indices.swap(i, j);
            }
        }

        let team_spawns: Vec<(u8, TeamId, PlayerId, TilePos)> = if players.is_empty() {
            self.map
                .spawns
                .iter()
                .enumerate()
                .filter_map(|(idx, &tile)| {
                    let tb = u8::try_from(idx).ok()?;
                    Some((tb, TeamId(tb), PlayerId(tb), tile))
                })
                .collect()
        } else {
            active_players
                .iter()
                .enumerate()
                .map(|(idx, slot)| {
                    let mapped_idx = spawn_indices.get(idx).copied().unwrap_or(idx);
                    let slot_idx = u8::try_from(mapped_idx).unwrap_or(u8::MAX);
                    (
                        slot_idx,
                        slot.team,
                        slot.id,
                        self.spawn_tile_for_slot(slot_idx),
                    )
                })
                .collect()
        };

        self.plan_match_starting_unit_commands_for_spawns(&team_spawns)
    }

    /// Plans deterministic tick-0 starting forces for explicit occupied `(map_slot, player)` seats
    /// without resolving authored units on vacant interior map positions.
    ///
    /// # Errors
    /// Returns [`SimError::InvalidStartingSetup`] if the map itself has validation issues,
    /// an occupied seat is out of range, or an occupied seat references an unknown unit type.
    pub fn plan_match_starting_unit_commands_for_seated_players(
        &self,
        seated: &[(u8, rw_types::PlayerSlot)],
    ) -> Result<Vec<SimCommand>, SimError> {
        if let Some(first_issue) = self.map.validation_issues.first() {
            return Err(SimError::InvalidStartingSetup(first_issue.clone()));
        }
        let mut seen_slots = BTreeSet::new();
        let mut team_spawns = Vec::with_capacity(seated.len());
        for (slot_idx, slot) in seated {
            if slot.control == rw_types::PlayerControl::Observer {
                continue;
            }
            if !seen_slots.insert(*slot_idx) {
                return Err(SimError::InvalidStartingSetup(format!(
                    "duplicate map start slot {slot_idx}"
                )));
            }
            if !self.map.spawns.is_empty() && usize::from(*slot_idx) >= self.map.spawns.len() {
                return Err(SimError::InvalidStartingSetup(format!(
                    "assigned start slot {} exceeds usable map starts ({})",
                    slot_idx,
                    self.map.spawns.len()
                )));
            }
            team_spawns.push((
                *slot_idx,
                slot.team,
                slot.id,
                self.spawn_tile_for_slot(*slot_idx),
            ));
        }
        self.plan_match_starting_unit_commands_for_spawns(&team_spawns)
    }

    fn spawn_tile_for_slot(&self, slot_idx: u8) -> TilePos {
        self.map
            .spawns
            .get(usize::from(slot_idx))
            .copied()
            .unwrap_or_else(|| {
                let w = i32::from(self.map.width).max(16);
                let h = i32::from(self.map.height).max(16);
                if slot_idx.is_multiple_of(2) {
                    TilePos::new(8.min(w - 2), (8 + i32::from(slot_idx) * 4).min(h - 2))
                } else {
                    TilePos::new((w - 8).max(2), (h - 8 - i32::from(slot_idx) * 4).max(2))
                }
            })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles authored map starting units and all opening presets per occupied start slot"
    )]
    fn plan_match_starting_unit_commands_for_spawns(
        &self,
        team_spawns: &[(u8, TeamId, PlayerId, TilePos)],
    ) -> Result<Vec<SimCommand>, SimError> {
        // Scripted Campaign / Challenge / Survival scenario maps instantiate their full pre-placed
        // forces directly in authored source order independently of skirmish preset replacement (`MAP-003`).
        if self
            .map
            .scenario
            .as_ref()
            .is_some_and(crate::map::MapScenario::is_non_skirmish_scenario)
            && !self.map.authored_starting_units.is_empty()
        {
            let has_meta =
                self.map.authored_unit_meta.len() == self.map.authored_starting_units.len();
            let mut indices: Vec<usize> = (0..self.map.authored_starting_units.len()).collect();
            indices.sort_by_key(|&i| {
                let ord = if has_meta {
                    self.map.authored_unit_meta[i].source_order
                } else {
                    0
                };
                let au = &self.map.authored_starting_units[i];
                (ord, au.tile.y, au.tile.x, i)
            });
            let mut cmds = Vec::with_capacity(indices.len());
            for idx in indices {
                let au = &self.map.authored_starting_units[idx];
                let utype = self.starting_type(&au.unit_type)?;
                let is_struct = self.profile_for(utype).is_structure;
                let meta = has_meta.then(|| self.map.authored_unit_meta[idx]);
                let world_pos = if let Some(exact) = meta.and_then(|m| m.exact_pos) {
                    self.map.clamp_world_pos(exact)
                } else if is_struct {
                    self.structure_position(utype, au.tile)
                } else {
                    self.map.tile_to_world_center(au.tile)
                };
                let (owner, team) = if meta.is_some_and(|m| m.neutral) {
                    (NEUTRAL_OWNER, NEUTRAL_TEAM)
                } else {
                    self.resolve_scenario_seat(i16::from(au.slot))
                };
                cmds.push(SimCommand::SandboxSpawnUnit {
                    team,
                    owner: Some(owner),
                    unit_type: utype,
                    pos: world_pos,
                    count: 1,
                });
            }
            return Ok(cmds);
        }

        let extra_units: Vec<(UnitTypeId, u16)> = self
            .map
            .extra_starting_units
            .iter()
            .filter(|(_, count)| *count > 0)
            .map(|(slug, count)| self.starting_type(slug).map(|id| (id, *count)))
            .collect::<Result<_, _>>()?;

        let has_meta = self.map.authored_unit_meta.len() == self.map.authored_starting_units.len();
        let mut ordered_authored_cmds: Vec<((u32, i32, i32, usize), SimCommand)> = Vec::new();
        let mut preset_bonus_cmds: Vec<SimCommand> = Vec::new();
        let mut cmds = Vec::with_capacity(team_spawns.len() * 4);
        for &(slot_idx, team, owner, spawn_tile) in team_spawns {
            let preset = self.config.effective_starting_units(owner);

            let slot_authored: Vec<(usize, &crate::map::AuthoredStartingUnit)> = self
                .map
                .authored_starting_units
                .iter()
                .enumerate()
                .filter(|(idx, u)| {
                    u.slot == slot_idx && !(has_meta && self.map.authored_unit_meta[*idx].neutral)
                })
                .collect();

            if !slot_authored.is_empty() {
                let keep_first_cc = matches!(
                    preset,
                    StartingUnitsPreset::Default
                        | StartingUnitsPreset::SmallArmy
                        | StartingUnitsPreset::ThreeEngineers
                );
                let keep_first_builder = matches!(
                    preset,
                    StartingUnitsPreset::Default | StartingUnitsPreset::SmallArmy
                );

                let mut seen_first_builder = false;
                let mut seen_first_cc = false;
                let mut builder_anchor: Option<Vec2Fx> = None;
                let mut cc_anchor: Option<Vec2Fx> = None;

                for &(orig_idx, au) in &slot_authored {
                    let utype = self.starting_type(&au.unit_type)?;
                    let is_struct = self.profile_for(utype).is_structure;
                    let world_pos = if has_meta
                        && let Some(exact) = self.map.authored_unit_meta[orig_idx].exact_pos
                    {
                        self.map.clamp_world_pos(exact)
                    } else if is_struct {
                        self.structure_position(utype, au.tile)
                    } else {
                        self.map.tile_to_world_center(au.tile)
                    };

                    if au.is_builder_marker && !seen_first_builder {
                        seen_first_builder = true;
                        builder_anchor = Some(world_pos);
                        if !keep_first_builder {
                            continue;
                        }
                    }
                    if au.is_command_center_marker && !seen_first_cc {
                        seen_first_cc = true;
                        cc_anchor = Some(world_pos);
                        if !keep_first_cc {
                            continue;
                        }
                    }
                    let cmd = SimCommand::SandboxSpawnUnit {
                        team,
                        owner: Some(owner),
                        unit_type: utype,
                        pos: world_pos,
                        count: 1,
                    };
                    let ord = if has_meta {
                        self.map.authored_unit_meta[orig_idx].source_order
                    } else {
                        0
                    };
                    ordered_authored_cmds.push(((ord, au.tile.y, au.tile.x, orig_idx), cmd));
                }

                let anchor = builder_anchor
                    .or(cc_anchor)
                    .unwrap_or_else(|| self.map.tile_to_world_center(spawn_tile));
                let step = Fixed::from_ratio(5, 2); // 50 px = 2.5 tiles
                let bonus_out = &mut preset_bonus_cmds;
                match preset {
                    StartingUnitsPreset::Default | StartingUnitsPreset::CustomNone => {}
                    StartingUnitsPreset::SmallArmy => {
                        let b_id = self.starting_type("builder")?;
                        for dx in [-step, step] {
                            // Preserve exact stock formation offsets so terrain correction never
                            // collapses multiple starting units onto the same anchor point (`P11`).
                            let pos = self.map.clamp_world_pos(Vec2Fx::new(
                                anchor.x.saturating_add(dx),
                                anchor.y,
                            ));
                            bonus_out.push(SimCommand::SandboxSpawnUnit {
                                team,
                                owner: Some(owner),
                                unit_type: b_id,
                                pos,
                                count: 1,
                            });
                        }
                        let ht_id = self.starting_type("heavy_tank")?;
                        for dx in [-step, Fixed::ZERO, step] {
                            let pos = self.map.clamp_world_pos(Vec2Fx::new(
                                anchor.x.saturating_add(dx),
                                anchor.y.saturating_add(step),
                            ));
                            bonus_out.push(SimCommand::SandboxSpawnUnit {
                                team,
                                owner: Some(owner),
                                unit_type: ht_id,
                                pos,
                                count: 1,
                            });
                        }
                    }
                    StartingUnitsPreset::ThreeEngineers
                    | StartingUnitsPreset::ThreeEngineersNoCc => {
                        let ce_id = self.starting_type("combat_engineer")?;
                        for dx in [-step, Fixed::ZERO, step] {
                            let pos = self.map.clamp_world_pos(Vec2Fx::new(
                                anchor.x.saturating_add(dx),
                                anchor.y.saturating_add(step),
                            ));
                            bonus_out.push(SimCommand::SandboxSpawnUnit {
                                team,
                                owner: Some(owner),
                                unit_type: ce_id,
                                pos,
                                count: 1,
                            });
                        }
                    }
                    StartingUnitsPreset::ExperimentalSpider
                    | StartingUnitsPreset::ModularSpider
                    | StartingUnitsPreset::FlyingFortress
                    | StartingUnitsPreset::SupportHovertank => {
                        let slug = preset.as_str();
                        let uid_type = self.starting_type(slug)?;
                        let pos = self.resolve_starting_spawn_pos(anchor, anchor, uid_type);
                        bonus_out.push(SimCommand::SandboxSpawnUnit {
                            team,
                            owner: Some(owner),
                            unit_type: uid_type,
                            pos,
                            count: 1,
                        });
                    }
                }
                continue;
            }

            // Fallback for synthetic / unauthored maps without `<objectgroup name="starting_units">`.
            let preset_units: Vec<(UnitTypeId, u16)> = canonical_starting_units_for_preset(preset)
                .iter()
                .map(|&(slug, count)| {
                    self.starting_type(slug)
                        .map(|id| (id, u16::try_from(count).unwrap_or(u16::MAX)))
                })
                .collect::<Result<_, _>>()?;

            let center = self.map.tile_to_world_center(spawn_tile);
            let mut extras_for_team: Vec<(UnitTypeId, u16)> = Vec::new();
            for &(utype, count) in &preset_units {
                if self.profile_for(utype).role == UnitRole::CommandCenter {
                    let cc_pos = self.structure_position(utype, spawn_tile);
                    for _ in 0..count {
                        cmds.push(SimCommand::SandboxSpawnUnit {
                            team,
                            owner: Some(owner),
                            unit_type: utype,
                            pos: cc_pos,
                            count: 1,
                        });
                    }
                } else {
                    extras_for_team.push((utype, count));
                }
            }
            extras_for_team.extend_from_slice(&extra_units);

            let mut seq = 0_usize;
            for (utype, count) in extras_for_team {
                for _ in 0..count {
                    let ang = AngleFx::from_raw(
                        u16::try_from(seq.saturating_mul(10_922) & 0xFFFF).unwrap_or(0),
                    );
                    let ring = Fixed::from_int(3 + i16::try_from((seq / 6) * 2).unwrap_or(0));
                    let desired = self
                        .map
                        .clamp_world_pos(center + Vec2Fx::from_angle(ang).scale(ring));
                    let pos = self.resolve_starting_spawn_pos(desired, center, utype);
                    cmds.push(SimCommand::SandboxSpawnUnit {
                        team,
                        owner: Some(owner),
                        unit_type: utype,
                        pos,
                        count: 1,
                    });
                    seq = seq.saturating_add(1);
                }
            }
        }
        if !ordered_authored_cmds.is_empty() || !preset_bonus_cmds.is_empty() {
            ordered_authored_cmds.sort_by_key(|(key, _)| *key);
            let mut combined = Vec::with_capacity(
                ordered_authored_cmds.len() + preset_bonus_cmds.len() + cmds.len(),
            );
            combined.extend(ordered_authored_cmds.into_iter().map(|(_, cmd)| cmd));
            combined.extend(preset_bonus_cmds);
            combined.extend(cmds);
            return Ok(combined);
        }
        Ok(cmds)
    }

    fn resolve_starting_spawn_pos(
        &self,
        desired: Vec2Fx,
        fallback_center: Vec2Fx,
        utype: UnitTypeId,
    ) -> Vec2Fx {
        let domain = self
            .registry
            .unit(utype)
            .map_or(MoveDomain::Land, |u| u.move_domain);
        let over_cliff = self.profile_for(utype).over_cliff;
        if self.is_pos_passable_ext(desired, domain, over_cliff) {
            desired
        } else {
            self.find_nearest_passable_pos_near_ext(
                desired,
                fallback_center,
                domain,
                over_cliff,
                10,
            )
            .or_else(|| {
                self.find_nearest_passable_pos_near_ext(
                    fallback_center,
                    fallback_center,
                    domain,
                    over_cliff,
                    16,
                )
            })
            .unwrap_or(fallback_center)
        }
    }

    /// Non-destructively merges external declarative turret metadata (e.g. from
    /// `LoadedModPack::unit_turrets`) onto matching [`UnitSimProfile`]s, preserving
    /// codename turret overrides (`linked_reload_turret`, `warmup_ticks`,
    /// `applies_deployed_range_bonus`, `parent_turret`, `max_traverse_half`, `base_angle_offset`)
    /// so live matches, `.rws` saves, MP `StateResyncEpoch`, and `.rwr` replays stay bit-identical.
    pub fn apply_unit_turrets(
        &mut self,
        unit_turrets: &BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>>,
    ) {
        let mut updated = false;
        for (&uid, protos) in unit_turrets {
            if protos.is_empty() {
                continue;
            }
            let Some(uproto) = self.registry.unit(uid) else {
                continue;
            };
            if let Some(profile) = self.unit_profiles.get_mut(uid.0) {
                crate::specs::merge_turret_protos_into_profile(uproto, protos, profile);
                let kin = crate::work::bind_unit_turret_kinematics_from_protos(
                    &self.registry,
                    uproto,
                    protos,
                )
                .unwrap_or_default();
                self.turret_kinematics.insert(uid.0, kin);
                updated = true;
            }
        }
        if updated {
            self.rebuild_unit_hot_cache();
        }
    }

    /// Updates [`MatchConfig::shared_control`] dynamically (e.g. from lobby/save synchronization).
    pub const fn set_shared_control(&mut self, shared_control: bool) {
        self.config.shared_control = shared_control;
    }

    /// Updates whether `player` has opted out of shared allied control (`-share off`).
    pub fn set_player_share_opt_out(&mut self, player: PlayerId, opt_out: bool) {
        if opt_out {
            self.config.share_opt_out_players.insert(player.0);
        } else {
            self.config.share_opt_out_players.remove(&player.0);
        }
    }

    /// Returns `true` if `player` opted out of shared allied control (`-share off`).
    #[must_use]
    pub fn is_player_share_opt_out(&self, player: PlayerId) -> bool {
        self.config.is_player_share_opt_out(player)
    }

    /// Returns `true` if `player` on `team` is authorized to issue commands to `u`:
    /// always allowed for the owning player, or for an allied teammate when `shared_control`
    /// is enabled and the unit's owner has not opted out via `-share off`.
    #[inline]
    #[must_use]
    pub fn player_can_control_unit(&self, player: PlayerId, team: TeamId, u: &UnitState) -> bool {
        u.team != NEUTRAL_TEAM
            && u.team.0 == team.0
            && (u.owner.0 == player.0
                || (self.config.shared_control && !self.is_player_share_opt_out(u.owner)))
    }

    /// Returns the match configuration.
    #[must_use]
    pub const fn config(&self) -> &MatchConfig {
        &self.config
    }

    /// Current deterministic `60 Hz` tick.
    #[must_use]
    pub const fn tick(&self) -> Tick {
        self.tick
    }

    /// Current simulation clock in milliseconds (advances `16.666666 ms` per update).
    #[must_use]
    pub const fn sim_clock_ms(&self) -> i32 {
        self.sim_clock_ms
    }

    /// Total number of commands executed so far.
    #[must_use]
    pub const fn executed_commands(&self) -> u64 {
        self.executed_commands
    }

    /// Sets a live unit's signed heading in degrees, preserving sign history for initial pathing (`M04`).
    pub fn set_unit_signed_heading_deg(&mut self, id: UnitId, deg: f32) -> bool {
        let Some(u) = self.units.get_mut(id) else {
            return false;
        };
        u.set_signed_heading_deg(deg);
        true
    }

    /// Returns a reference to the map data.
    #[must_use]
    pub const fn map(&self) -> &MapData {
        &self.map
    }

    /// Returns a reference to the immutable baked content registry.
    #[must_use]
    pub fn registry(&self) -> &BakedRegistry {
        &self.registry
    }

    pub(crate) fn battery(weapon: &rw_types::WeaponProto) -> rw_types::WeaponBattery {
        weapon
            .traits
            .battery
            .unwrap_or(rw_types::WeaponBattery::Standard)
    }

    pub(crate) fn behavior(proto: &rw_types::UnitProto) -> UnitBehavior {
        proto.traits.behavior.unwrap_or(UnitBehavior::Standard)
    }

    pub(crate) fn unit_behavior(&self, ty: UnitTypeId) -> UnitBehavior {
        self.unit_proto(ty)
            .map_or(UnitBehavior::Standard, Self::behavior)
    }

    /// Resolves the registry-safe non-colliding `AbilityId` for the Detonator action (`DA-012`/`RC1688`).
    /// Prefers an authored `bug_bee_explode` ability declared in `registry`, falling back to a
    /// non-colliding synthetic ID only for historical/custom registries without one.
    #[must_use]
    pub fn resolve_detonate_ability_id(registry: &BakedRegistry) -> AbilityId {
        if let Some(authored) = registry
            .abilities
            .iter()
            .find(|a| a.effect.as_deref() == Some("bug_bee_explode"))
        {
            return authored.id;
        }
        let mut id = EXPLODE.id;
        if registry.ability(id).is_some() {
            for raw in (0..u16::MAX).rev() {
                let candidate = AbilityId(raw);
                if registry.ability(candidate).is_none() {
                    id = candidate;
                    break;
                }
            }
        }
        id
    }

    fn resolve_detonate_ability(registry: &BakedRegistry) -> AbilityProto {
        let id = Self::resolve_detonate_ability_id(registry);
        if let Some(authored) = registry.ability(id) {
            return authored.clone();
        }
        let mut proto = (*EXPLODE).clone();
        proto.id = id;
        proto
    }

    /// Returns the active ability ID for the native Detonator explode action (`RC1688`).
    #[must_use]
    pub const fn detonate_ability_id(&self) -> AbilityId {
        self.detonate_ability.id
    }

    /// Resolves a command ability, giving registered content priority over native actions.
    #[must_use]
    pub fn ability(&self, id: AbilityId) -> Option<&AbilityProto> {
        self.registry
            .ability(id)
            .or_else(|| (id == self.detonate_ability.id).then_some(&self.detonate_ability))
    }

    /// Ordered ability slots accepted by `UseAbility`, including native unit actions.
    pub fn unit_abilities(&self, ty: UnitTypeId) -> impl Iterator<Item = &AbilityProto> {
        self.registry.unit(ty).into_iter().flat_map(|proto| {
            let explode = Self::behavior(proto) == UnitBehavior::Detonator
                && self.registry.ability(self.detonate_ability.id).is_none();
            proto
                .abilities
                .iter()
                .filter_map(|&id| self.registry.ability(id))
                .chain(explode.then_some(&self.detonate_ability))
        })
    }

    /// Returns a reference to the deterministic fog-of-war state.
    #[must_use]
    pub const fn fog(&self) -> &FogOfWar {
        &self.fog
    }

    /// Returns a reference to the integrated [`PathingEngine`].
    #[must_use]
    pub const fn pathing(&self) -> &PathingEngine {
        &self.pathing
    }

    /// Returns a mutable reference to the integrated [`PathingEngine`].
    pub const fn pathing_mut(&mut self) -> &mut PathingEngine {
        &mut self.pathing
    }

    /// Returns the active [`UnitSimProfile`] for `unit_type`.
    #[must_use]
    pub fn unit_profile(&self, unit_type: UnitTypeId) -> &UnitSimProfile {
        self.unit_profiles
            .get(unit_type.0)
            .unwrap_or(&self.default_unit_profile)
    }

    /// Returns `true` iff `unit_type` is a structure placeable as a construction site by at
    /// least one mobile builder in the active registry.
    #[must_use]
    pub fn is_placeable_structure_type(&self, unit_type: UnitTypeId) -> bool {
        self.placeable_structure_types
            .get(unit_type.0)
            .copied()
            .unwrap_or(false)
    }

    /// Returns `true` iff `u` may admit queued production, upgrade, or ordnance work.
    /// Real worker-placed construction sites admit eligible queued actions immediately and
    /// hold them unstarted until construction finishes; synthetic incomplete owners do not.
    #[must_use]
    pub fn can_admit_queued_work(&self, u: &UnitState) -> bool {
        if u.is_embarked() {
            return false;
        }
        if !u.under_construction {
            return true;
        }
        u.is_structure && self.is_placeable_structure_type(u.unit_type)
    }

    /// Atomically swaps the active [`BakedRegistry`], rebuilds unit/weapon simulation profiles,
    /// and reconciles all live units' stats (`max_hp`, `max_shield`, `base_move_speed`,
    /// `sight_range`, `radius`, `turn_rate_per_tick`, `turrets`) for live mod hot-reload.
    #[expect(
        clippy::too_many_lines,
        reason = "reconciles unit profiles, vertical flight, health/shield/energy, and modular slots atomically"
    )]
    pub fn swap_registry(&mut self, registry: Arc<BakedRegistry>) {
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        self.nautilus_presence = 0;
        let unit_profiles = derive_unit_profiles(&registry);
        let has_non_air_jet_model = compute_has_non_air_jet_model(&registry, &unit_profiles);
        let placeable_structure_types =
            compute_placeable_structure_types(&registry, &unit_profiles);
        let work_rules = crate::work::bind(&registry);
        let turret_kinematics = crate::work::bind_turret_kinematics(&registry);
        let cargo_forms = crate::cargo::bind(&registry);
        let limb_rigs = crate::work::bind_rigs(&registry);
        let registry_changed = self.registry.content_hash != registry.content_hash;
        let weapons = weapon_tables(&registry);
        self.max_target_radius = max_target_radius(&registry);
        self.detonate_ability = Self::resolve_detonate_ability(&registry);
        self.registry = registry;
        self.has_non_air_jet_model = has_non_air_jet_model;
        self.placeable_structure_types = placeable_structure_types;
        self.unit_profiles = unit_profiles;
        self.work_rules = work_rules;
        self.turret_kinematics = turret_kinematics;
        self.cargo_forms = cargo_forms;
        for unit in self.units.dense_slice_mut() {
            let changed = self.limb_rigs.get(unit.unit_type.0) != limb_rigs.get(unit.unit_type.0);
            if changed {
                unit.limbs = None;
            } else if let Some(state) = &unit.limbs {
                let keep = limb_rigs.get(unit.unit_type.0).is_some_and(|rigs| {
                    let profile = self
                        .unit_profiles
                        .get(unit.unit_type.0)
                        .unwrap_or(&self.default_unit_profile);
                    let (form, active_rig) = crate::limbs::resolve_unit_limb_rig(
                        unit,
                        rigs,
                        profile,
                        &self.map,
                        &self.pathing,
                    );
                    active_rig.is_some_and(|rig| {
                        state.form == form
                            && (state.feet.is_empty() || state.feet.len() == rig.limbs().len())
                    })
                });
                if !keep {
                    unit.limbs = None;
                }
            }
        }
        self.limb_rigs = limb_rigs;
        self.weapon_profiles = weapons.profiles;
        self.weapon_proto_indices = weapons.indices;
        self.weapon_threat_info = weapons.threats;
        self.rebuild_unit_hot_cache();

        let mut modular_ids: Vec<UnitId> = Vec::new();
        for u in self.units.dense_slice_mut() {
            let Some(proto) = self.registry.unit(u.unit_type) else {
                continue;
            };
            let profile = self
                .unit_profiles
                .get(u.unit_type.0)
                .unwrap_or(&self.default_unit_profile);
            let work_rules = self.work_rules.get(u.unit_type.0);
            let uses_vertical_flight = profile.vertical_flight
                || work_rules
                    .is_some_and(|rules| rules.hover_bob.is_some() || rules.submerge_bob.is_some());

            if uses_vertical_flight != u.vertical_flight.is_some() {
                u.vertical_flight = uses_vertical_flight
                    .then(|| Box::new(crate::unit::VerticalFlight::at_altitude(u.altitude)));
            }
            let old_max_hp = u.max_hp;
            let new_max_hp = proto.max_hp.max(1);
            u.max_hp = new_max_hp;
            if u.is_alive_hp()
                && ((!u.under_construction && u.hp >= old_max_hp) || u.hp >= new_max_hp)
            {
                u.set_hp(new_max_hp);
            }

            let old_max_shield = u.max_shield;
            let new_max_shield = if u.is_deployed && profile.deployed_max_shield > 0 {
                profile.deployed_max_shield
            } else {
                proto.max_shield.max(0)
            };
            u.max_shield = new_max_shield;
            if !u.under_construction && old_max_shield > 0 && u.shield >= old_max_shield {
                u.set_shield(new_max_shield);
            } else {
                u.set_shield_balance(u.shield_balance());
            }

            // An airborne walker still has the walking form's registry entry.
            let converted =
                u.move_domain == MoveDomain::Air && proto.move_domain == MoveDomain::Land;
            if !converted {
                u.base_move_speed = profile.effective_move_speed;
                u.turn_rate_per_tick = proto.turn_rate_per_tick;
            }
            if !u.is_deployed
                && u.deploy_transition_ticks == 0
                && u.afterburner_ticks == 0
                && u.transform_ticks == 0
                && profile.max_module_slots == 0
            {
                u.move_speed = u.base_move_speed;
            }
            // P3SC-014: Preserve deployed collision radius across registry hot-reloads.
            u.radius = if u.is_deployed {
                profile.deployed_radius.unwrap_or(proto.radius)
            } else {
                proto.radius
            };
            u.sight_range = proto.sight_range;
            u.build_time_ticks = proto.build_time_ticks.max(1);
            u.max_energy = profile.max_energy;
            u.set_energy_balance(u.energy_balance());
            u.ability_cooldowns.resize(proto.abilities.len(), 0);
            u.ability_cooldown_until_ms.resize(proto.abilities.len(), 0);

            if profile.max_module_slots > 0 {
                modular_ids.push(u.id);
            } else {
                if u.modular_slots_used > 0
                    || u.modular_has_laser
                    || u.modular_has_anti_nuke
                    || u.modular_slots.iter().any(ModularSlotState::is_occupied)
                {
                    Self::clear_unit_modular_slots_from(u, 0);
                }
                let mut reconciled = Vec::with_capacity(profile.turrets.len());
                for (t_idx, spec) in profile.turrets.iter().enumerate() {
                    if let Some(prev) = u.turrets.get(t_idx) {
                        let mut next_t = prev.clone();
                        next_t.weapon_id = spec.weapon_id;
                        reconciled.push(next_t);
                    } else {
                        reconciled.push(TurretState::new(
                            spec.weapon_id,
                            spec.base_angle_offset,
                            u.heading,
                            u.pos,
                        ));
                    }
                }
                u.turrets = reconciled;
                u.update_turret_world_transforms(profile);
            }
        }
        if registry_changed {
            self.has_pending_modular_damage = true;
        }
        for mid in modular_ids {
            self.sync_modular_spider_state(mid);
        }
        self.fog_dirty = true;
    }

    /// Overrides the [`UnitSimProfile`] for a [`UnitTypeId`].
    pub fn set_unit_profile(&mut self, unit_type: UnitTypeId, profile: UnitSimProfile) {
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        self.nautilus_presence = 0;
        let reconciled_kin = crate::work::reconcile_turret_kinematics_for_profile(
            self.turret_kinematics.get(unit_type.0),
            &profile,
        );
        if let Some(kin) = reconciled_kin {
            self.turret_kinematics.insert(unit_type.0, kin);
        } else if self.turret_kinematics.get(unit_type.0).is_some() {
            self.turret_kinematics
                .insert(unit_type.0, crate::work::UnitTurretKinematics::default());
        }
        self.unit_profiles.insert(unit_type.0, profile);
        self.has_non_air_jet_model =
            compute_has_non_air_jet_model(&self.registry, &self.unit_profiles);
        self.placeable_structure_types =
            compute_placeable_structure_types(&self.registry, &self.unit_profiles);
        self.rebuild_unit_hot_cache();
    }

    /// Set the aim spread for subsequent draws on one mount, as a
    /// nonnegative fraction of target radius. None restores the default.
    pub fn set_mount_aim_spread(
        &mut self,
        unit: UnitId,
        index: usize,
        spread: Option<f32>,
    ) -> bool {
        if spread.is_some_and(|v| !v.is_finite() || v < 0.0) {
            return false;
        }
        let Some(mount) = self
            .units
            .get_mut(unit)
            .and_then(|u| u.turrets.get_mut(index))
        else {
            return false;
        };
        mount.aim_spread = spread.map(f32::to_bits);
        true
    }

    /// Sets the local facing angle of one mounted turret and refreshes its world angle.
    pub fn set_turret_local_angle(
        &mut self,
        unit: UnitId,
        index: usize,
        local_angle: AngleFx,
    ) -> bool {
        let Some(u) = self.units.get_mut(unit) else {
            return false;
        };
        let heading = u.heading;
        let Some(mount) = u.turrets.get_mut(index) else {
            return false;
        };
        mount.local_angle = local_angle;
        mount.world_angle = AngleFx::from_raw(heading.to_raw().wrapping_add(local_angle.to_raw()));
        mount.has_precise_angle = false;
        mount.idle_recenter_ticks = 70;
        true
    }

    /// Override the initial and full-strength ages for beams on this mount.
    /// Zero duration gives full strength from the first update.
    pub fn set_mount_beam_ramp(
        &mut self,
        unit: UnitId,
        index: usize,
        ages: Option<(u32, u32)>,
    ) -> bool {
        let Some(mount) = self
            .units
            .get_mut(unit)
            .and_then(|u| u.turrets.get_mut(index))
        else {
            return false;
        };
        mount.beam_ramp = ages;
        true
    }

    /// Overrides the [`WeaponSimProfile`] for a [`WeaponId`].
    pub fn set_weapon_profile(&mut self, weapon_id: WeaponId, profile: WeaponSimProfile) {
        let threat = self
            .weapon_proto(weapon_id)
            .map(|w| WeaponThreatInfo::from_proto_and_profile(w, &profile));
        self.weapon_profiles.insert(weapon_id.0, profile);
        if let Some(info) = threat {
            self.weapon_threat_info.insert(weapon_id.0, info);
        } else if let Some(info) = self.weapon_threat_info.get_mut(weapon_id.0) {
            info.effective_range = profile.effective_range;
        }
        self.rebuild_unit_hot_cache();
    }

    /// Updates the canonical mod state digest included in [`SimChecksums::mod_state`].
    pub const fn set_mod_state_hash(&mut self, hash: [u8; 32]) {
        self.mod_state_hash = hash;
    }

    /// Current independent credit balance for a player slot.
    #[must_use]
    pub fn credits(&self, player: PlayerId) -> Option<i32> {
        self.player_credits
            .get(&player)
            .copied()
            .map(CreditBalance::whole)
    }

    /// Spendable whole credits for `player` (`0` if unknown).
    #[must_use]
    pub fn player_credits(&self, player: PlayerId) -> i32 {
        self.credits(player).unwrap_or_default()
    }

    /// Exact wallet balance in IEEE-754 binary64 bits, including fractional income.
    #[must_use]
    pub fn player_credit_bits(&self, player: PlayerId) -> u64 {
        self.player_credits
            .get(&player)
            .copied()
            .unwrap_or_default()
            .0
    }

    /// Replaces the entire wallet, clearing any previous fractional balance.
    pub fn set_player_credits(&mut self, player: PlayerId, credits: i32) {
        self.player_credits
            .insert(player, CreditBalance::new(credits));
        self.sync_team_credits();
    }

    /// Adds (or subtracts) whole credits while preserving the fractional balance.
    pub fn add_player_credits(&mut self, player: PlayerId, delta: i32) {
        self.player_credits.entry(player).or_default().adjust(delta);
        self.sync_team_credits();
    }

    pub(crate) fn pay_reclaim(&mut self, player: PlayerId, price: i32) -> i32 {
        // Widen the binary32 refund factor before multiplying by the price.
        let refund = Single::scaled_double(0.8_f32.to_bits(), price.max(0).cast_unsigned());
        let balance = self.player_credits.entry(player).or_default();
        let before = balance.whole();
        balance.0 = Double::combine(balance.0, refund, false).min(CreditBalance::new(i32::MAX).0);
        let after = balance.whole();
        self.sync_team_credits();
        after.saturating_sub(before).max(0)
    }

    /// Attempts to deduct `cost` credits from the exact wallet balance.
    pub fn try_spend_player_credits(&mut self, player: PlayerId, cost: i32) -> bool {
        if cost <= 0 {
            return true;
        }
        if self.player_credit_bits(player) < CreditBalance::new(cost).0 {
            return false;
        }
        self.add_player_credits(player, -cost);
        true
    }

    /// Updates a single player's passive income multiplier percentage in [`MatchConfig`]
    /// deterministically, always keeping explicit `100%` entries so allied team overrides
    /// cannot leak onto players with an explicit normal rate, while preserving any map-authored
    /// `team_info.lockAiDifficulty` override for AI players.
    pub fn set_player_income_multiplier(&mut self, player: PlayerId, multiplier_pct: u16) {
        let effective = if self.is_player_human_or_observer(player) {
            multiplier_pct
        } else if let Some(raw_lock) = self.scenario_locked_ai_difficulty(player) {
            crate::scenario::ScenarioAiDifficulty::from_lock_level(raw_lock).income_multiplier_pct()
        } else {
            multiplier_pct
        };
        self.config
            .player_income_multiplier_pct
            .insert(player.0, effective);
    }

    pub(crate) fn sync_team_credits(&mut self) {
        self.team_credits.fill(0);
        for (&pid, &bal) in &self.player_credits {
            if self.is_player_observer(pid) {
                continue;
            }
            if let Some(&tid) = self.player_teams.get(&pid)
                && let Some(slot) = self.team_credits.get_mut(usize::from(tid.0))
            {
                *slot = slot.saturating_add(bal.whole());
            }
        }
    }

    /// Aggregate credit balance for `team` (sum of all non-observer players on `team`).
    #[must_use]
    pub fn team_credits(&self, team: TeamId) -> i32 {
        self.team_credits
            .get(usize::from(team.0))
            .copied()
            .unwrap_or(0)
    }

    /// Returns the total effective passive income per second for `team`, including dynamic
    /// `Modular Spider` fabricator modules and global/per-team income multipliers.
    #[must_use]
    pub fn total_team_income_per_sec(&self, team: TeamId) -> i32 {
        self.team_income_per_sec(team)
    }

    /// Returns the stored [`AiDirective`] for `team`.
    #[must_use]
    pub fn ai_directive(&self, team: TeamId) -> Option<&AiDirective> {
        self.ai_directives.get(usize::from(team.0))
    }

    /// Looks up a live unit by handle.
    #[must_use]
    pub fn unit(&self, id: UnitId) -> Option<&UnitState> {
        self.units.get(id)
    }

    /// Mutable reference to a live [`UnitState`] (for harness/scenario setup and inspection).
    #[must_use]
    pub fn unit_mut(&mut self, id: UnitId) -> Option<&mut UnitState> {
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        self.nautilus_presence = 0;
        self.units.get_mut(id)
    }

    /// Read-only access to the packed unit arena.
    #[must_use]
    pub const fn units(&self) -> &UnitArena<UnitState> {
        &self.units
    }

    /// Inserts or replaces the `O(1)` slot-indexed binary32 flight state for `id`.
    #[inline]
    pub(crate) fn insert_binary_flight(
        &mut self,
        id: rw_types::ProjectileId,
        state: crate::projectile::BinaryFlightState,
    ) {
        let idx = id.index as usize;
        if idx >= self.binary_flights.len() {
            self.binary_flights.resize(idx + 1, None);
        }
        self.binary_flights[idx] = Some((id, state));
    }

    /// Returns the live binary32 flight state for `id` in `O(1)` time.
    #[inline]
    pub(crate) fn get_binary_flight(
        &self,
        id: rw_types::ProjectileId,
    ) -> Option<&crate::projectile::BinaryFlightState> {
        self.binary_flights
            .get(id.index as usize)
            .and_then(|slot| slot.as_ref())
            .filter(|(stored, _)| *stored == id)
            .map(|(_, bf)| bf)
    }

    /// Returns a mutable reference to the live binary32 flight state for `id` in `O(1)` time.
    #[inline]
    pub(crate) fn get_binary_flight_mut(
        &mut self,
        id: rw_types::ProjectileId,
    ) -> Option<&mut crate::projectile::BinaryFlightState> {
        self.binary_flights
            .get_mut(id.index as usize)
            .and_then(|slot| slot.as_mut())
            .filter(|(stored, _)| *stored == id)
            .map(|(_, bf)| bf)
    }

    /// Inserts or replaces the `O(1)` slot-indexed scout-pod flight state for `id` (`CB-020`).
    #[inline]
    pub(crate) fn insert_pod_flight(
        &mut self,
        id: rw_types::ProjectileId,
        state: crate::projectile::PodFlightState,
    ) {
        let idx = id.index as usize;
        if idx >= self.pod_flights.len() {
            self.pod_flights.resize(idx + 1, None);
        }
        self.pod_flights[idx] = Some((id, state));
    }

    /// Returns the live scout-pod flight state for `id` in `O(1)` time (`CB-020`).
    #[inline]
    pub(crate) fn get_pod_flight(
        &self,
        id: rw_types::ProjectileId,
    ) -> Option<&crate::projectile::PodFlightState> {
        self.pod_flights
            .get(id.index as usize)
            .and_then(|slot| slot.as_ref())
            .filter(|(stored, _)| *stored == id)
            .map(|(_, pf)| pf)
    }

    /// Returns a mutable reference to the live scout-pod flight state for `id` in `O(1)` time (`CB-020`).
    #[inline]
    pub(crate) fn get_pod_flight_mut(
        &mut self,
        id: rw_types::ProjectileId,
    ) -> Option<&mut crate::projectile::PodFlightState> {
        self.pod_flights
            .get_mut(id.index as usize)
            .and_then(|slot| slot.as_mut())
            .filter(|(stored, _)| *stored == id)
            .map(|(_, pf)| pf)
    }

    /// Clears stale entries from the `pod_flights` side-table after projectile removal (`CB-020`).
    pub(crate) fn prune_dead_pod_flights(&mut self) {
        let projectiles = &self.projectiles;
        for slot in &mut self.pod_flights {
            if let Some((id, _)) = slot
                && projectiles.get(*id).is_none()
            {
                *slot = None;
            }
        }
    }

    /// Clears stale entries from the `binary_flights` side-table after projectile removal.
    pub(crate) fn prune_dead_binary_flights(&mut self) {
        let projectiles = &self.projectiles;
        for slot in &mut self.binary_flights {
            if let Some((id, _)) = slot
                && projectiles.get(*id).is_none()
            {
                *slot = None;
            }
        }
    }

    /// Exports full live unit, projectile, flight side-table, shockwave, and sequence state
    /// for mid-volley save/load round-trip verification (`CB-018`).
    #[must_use]
    pub fn export_combat_state(&self) -> CombatStateSnapshot {
        CombatStateSnapshot {
            tick: self.tick,
            sim_clock_ms: self.sim_clock_ms,
            last_victory_check_ms: self.last_victory_check_ms,
            executed_commands: self.executed_commands,
            rng_samples: self.rng_samples,
            rng_word_pos: self.rng.get_word_pos(),
            fog_dirty: self.fog_dirty,
            match_start_dispatched: self.match_start_dispatched,
            has_pending_modular_damage: self.has_pending_modular_damage,
            game_mode_flags: self.game_mode_flags,
            units: self.units.clone(),
            active_effects: self.active_effects.clone(),
            wrecks: self.wrecks.clone(),
            winner_team: self.winner_team,
            is_draw: self.is_draw,
            match_over_tick: self.match_over_tick,
            next_internal_order_id: self.next_internal_order_id,
            pending_commands: self.pending_commands.clone(),
            projectiles: self.projectiles.clone(),
            pod_flights: self.pod_flights.clone(),
            binary_flights: self.binary_flights.clone(),
            active_nuke_waves: self.active_nuke_waves.clone(),
            carrier_crashes: self.carrier_crashes.clone(),
            bomber_states: self.bomber_states.clone(),
            attack_paths: self.attack_paths.clone(),
            recent_transport_exits: self.recent_transport_exits.clone(),
            retired_pod_sources: self.retired_pod_sources.clone(),
            pending_scout_releases: self.pending_scout_releases.clone(),
            ground_marks: self.ground_marks.clone(),
            trees: self.trees.clone(),
            emitters: self.emitters.clone(),
            parked_density_tick: self.parked_density_tick,
            parked_density: self.parked_density.clone(),
            team_credits: self.team_credits.clone(),
            team_invincible: self.team_invincible.clone(),
            team_ai_freeze_ticks: self.team_ai_freeze_ticks.clone(),
            eliminated_teams: self.eliminated_teams.clone(),
            out_of_production_teams: self.out_of_production_teams.clone(),
            ever_had_units: self.ever_had_units.clone(),
            ever_had_command_center: self.ever_had_command_center.clone(),
            player_credits: self.player_credits.clone(),
            owner_history: self.owner_history.clone(),
            pending_spawn_events: self.pending_spawn_events.clone(),
            pending_hook_deaths: self.pending_hook_deaths.clone(),
            pending_capture_events: self.pending_capture_events.clone(),
            pending_hook_damages: self.pending_hook_damages.clone(),
            pending_hook_builds: self.pending_hook_builds.clone(),
            fog: self.fog.clone(),
            danger_maps: self.pathing.danger.clone(),
            pending_death_heat: self.pending_death_heat.clone(),
            object_seq: self.object_seq,
            next_work_item_id: self.next_work_item_id,
            player_alliances: self.player_teams.clone(),
            scenario_runtime: self.scenario_runtime.clone(),
            survival_state: self.survival_state.clone(),
            surrendered_players: self.surrendered_players.clone(),
            ai_directives: self.ai_directives.clone(),
            mod_state_hash: self.mod_state_hash,
            player_spawn_tiles: self.player_spawn_tiles.clone(),
            team_income_multiplier_pct: self.config.team_income_multiplier_pct.clone(),
            player_income_multiplier_pct: self.config.player_income_multiplier_pct.clone(),
            share_opt_out_players: self.config.share_opt_out_players.clone(),
            shared_control: self.config.shared_control,
            match_defeated: self.match_defeated,
            tree_edit_log: self.tree_log.edits.clone(),
            queued_command_log: self.queued_command_log.clone(),
        }
    }

    /// Restores full live unit, projectile, flight side-table, shockwave, and sequence state
    /// from a serialized [`CombatStateSnapshot`] (`CB-018`).
    #[expect(
        clippy::too_many_lines,
        reason = "atomically imports every deterministic world subsystem and rebuilds derived caches"
    )]
    pub fn import_combat_state(&mut self, state: CombatStateSnapshot) {
        self.tick = state.tick;
        self.sim_clock_ms = state.sim_clock_ms;
        self.last_victory_check_ms = state.last_victory_check_ms;
        self.executed_commands = state.executed_commands;
        self.rng_samples = state.rng_samples;
        self.rng.set_word_pos(state.rng_word_pos);
        self.match_start_dispatched = state.match_start_dispatched;
        self.has_pending_modular_damage = state.has_pending_modular_damage;
        self.game_mode_flags = state.game_mode_flags;
        self.units = state.units;
        self.active_effects = state.active_effects;
        self.wrecks = state.wrecks;
        self.winner_team = state.winner_team;
        self.is_draw = state.is_draw;
        self.match_over_tick = state.match_over_tick;
        self.next_internal_order_id = state.next_internal_order_id;
        self.pending_commands = state.pending_commands;
        self.projectiles = state.projectiles;
        self.pod_flights = state.pod_flights;
        self.binary_flights = state.binary_flights;
        self.active_nuke_waves = state.active_nuke_waves;
        self.carrier_crashes = state.carrier_crashes;
        self.bomber_states = state.bomber_states;
        self.attack_paths = state.attack_paths;
        self.recent_transport_exits = state.recent_transport_exits;
        self.retired_pod_sources = state.retired_pod_sources;
        self.pending_scout_releases = state.pending_scout_releases;
        self.ground_marks = state.ground_marks;
        self.trees = state.trees;
        for bucket in &mut self.tree_tile_buckets {
            bucket.clear();
        }
        for (idx, tree) in self.trees.iter().enumerate() {
            if let Some(tile_idx) = self.map.tile_index(self.map.world_to_tile(tree.anchor))
                && let Some(bucket) = self.tree_tile_buckets.get_mut(tile_idx)
            {
                bucket.push(idx);
            }
        }
        for bucket in &mut self.ground_mark_buckets {
            bucket.clear();
        }
        for (idx, mark) in self.ground_marks.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped non-negative bucket coordinates fit in usize"
            )]
            let bx = ((f32::from_bits(mark.x_bits) / 60.0_f32).floor().max(0.0) as usize)
                .min(self.ground_mark_bucket_cols.saturating_sub(1));
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped non-negative bucket coordinates fit in usize"
            )]
            let by = ((f32::from_bits(mark.y_bits) / 60.0_f32).floor().max(0.0) as usize)
                .min(self.ground_mark_bucket_rows.saturating_sub(1));
            if let Some(bucket) = self
                .ground_mark_buckets
                .get_mut(by * self.ground_mark_bucket_cols + bx)
            {
                bucket.push(idx);
            }
        }
        self.emitters = state.emitters;
        self.parked_density_tick = state.parked_density_tick;
        self.parked_density = state.parked_density;
        self.team_credits = state.team_credits;
        self.team_invincible = state.team_invincible;
        self.team_ai_freeze_ticks = state.team_ai_freeze_ticks;
        self.eliminated_teams = state.eliminated_teams;
        self.out_of_production_teams = state.out_of_production_teams;
        self.ever_had_units = state.ever_had_units;
        self.ever_had_command_center = state.ever_had_command_center;
        self.player_credits = state.player_credits;
        self.player_teams = state.player_alliances;
        for p in &mut self.config.players {
            p.team = self
                .player_teams
                .get(&p.id)
                .copied()
                .unwrap_or(TeamId(p.id.0));
        }
        self.owner_history = state.owner_history;
        self.pending_spawn_events = state.pending_spawn_events;
        self.pending_hook_deaths = state.pending_hook_deaths;
        self.pending_capture_events = state.pending_capture_events;
        self.pending_hook_damages = state.pending_hook_damages;
        self.pending_hook_builds = state.pending_hook_builds;
        self.fog = state.fog;
        self.fog.rehydrate_scratch_after_deserialize(&self.map);
        self.fog_dirty = state.fog_dirty;
        // P2CM-020: Reinitialize pathing caches cleanly so stale danger-weighted flowfields and
        // `last_score` cannot survive across snapshot import onto a reused `SimWorld`.
        self.pathing = PathingEngine::new(&self.map);
        self.pathing.danger = state.danger_maps;
        self.pending_death_heat = state.pending_death_heat;
        self.object_seq = state.object_seq;
        self.next_work_item_id = state.next_work_item_id;
        // P2SC-001: Sync mode_rules, clear stale firing-approach cache, and unconditionally
        // overwrite every extended world field so dirty destination worlds retain zero stale state.
        self.config.mode_rules = Some(state.game_mode_flags);
        self.cached_firing_approach.clear();
        self.scenario_runtime = state.scenario_runtime;
        self.survival_state = state.survival_state;
        self.surrendered_players = state.surrendered_players;
        self.ai_directives = state.ai_directives;
        self.mod_state_hash = state.mod_state_hash;
        self.player_spawn_tiles = state.player_spawn_tiles;
        self.config.team_income_multiplier_pct = state.team_income_multiplier_pct;
        self.config.player_income_multiplier_pct = state.player_income_multiplier_pct;
        self.config.share_opt_out_players = state.share_opt_out_players;
        self.config.shared_control = state.shared_control;
        self.match_defeated = state.match_defeated;
        self.tree_log.edits = state.tree_edit_log;
        self.tree_log.recording = true;
        self.queued_command_log = state.queued_command_log;
        self.building_obstacles_sig = u64::MAX;
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        self.nautilus_presence = 0;
        self.rebuild_spatial_grid();
        self.sync_pathing_building_obstacles();
        for unit in self.units.dense_slice_mut() {
            if let Some(state) = &unit.limbs {
                let keep = self.limb_rigs.get(unit.unit_type.0).is_some_and(|rigs| {
                    let profile = self
                        .unit_profiles
                        .get(unit.unit_type.0)
                        .unwrap_or(&self.default_unit_profile);
                    let (form, active_rig) = crate::limbs::resolve_unit_limb_rig(
                        unit,
                        rigs,
                        profile,
                        &self.map,
                        &self.pathing,
                    );
                    active_rig.is_some_and(|rig| {
                        state.form == form
                            && (state.feet.is_empty() || state.feet.len() == rig.limbs().len())
                    })
                });
                if !keep {
                    unit.limbs = None;
                }
            }
        }
    }

    /// Returns a mutable reference to an active projectile by generational handle.
    pub fn projectile_mut(&mut self, id: rw_types::ProjectileId) -> Option<&mut ProjectileState> {
        self.projectiles.get_mut(id)
    }

    /// Read-only access to the packed projectile arena.
    #[must_use]
    pub const fn projectiles(&self) -> &ProjectileArena<ProjectileState> {
        &self.projectiles
    }

    /// Inserts a projectile into the world's arena with the next monotonic object sequence.
    pub fn insert_projectile(
        &mut self,
        build: impl FnOnce(rw_types::ProjectileId, u64) -> ProjectileState,
    ) -> Option<rw_types::ProjectileId> {
        let seq = self.allocate_object();
        self.projectiles.insert_with(|id| build(id, seq))
    }

    /// Read-only access to the packed wreck arena.
    #[must_use]
    pub const fn wrecks(&self) -> &WreckArena<WreckState> {
        &self.wrecks
    }

    /// Evaluates whether `viewer` can see `target_id` under Fog/Radar/Stealth/Fire-Reveal rules.
    #[must_use]
    pub fn unit_visibility(&self, viewer: TeamId, target_id: UnitId) -> UnitVisibility {
        let Some(u) = self.units.get(target_id) else {
            return UnitVisibility::Hidden;
        };
        if u.is_embarked() {
            return UnitVisibility::Hidden;
        }
        self.fog.unit_visibility_with_id(
            viewer,
            target_id,
            u.team,
            u.pos,
            u.is_stealth,
            u.is_submerged,
        )
    }

    /// Evaluates whether `viewer` can see `target_id` using raw stamped masks while ignoring
    /// any pending `SandboxRevealFog` (`reveal_all`) override (`V06`/`P05`/`V14`).
    #[must_use]
    pub fn unit_visibility_ignoring_reveal_all(
        &self,
        viewer: TeamId,
        target_id: UnitId,
    ) -> UnitVisibility {
        let Some(u) = self.units.get(target_id) else {
            return UnitVisibility::Hidden;
        };
        if u.is_embarked() {
            return UnitVisibility::Hidden;
        }
        self.fog.unit_visibility_ignoring_reveal_all(
            viewer,
            target_id,
            u.team,
            u.pos,
            u.is_stealth,
            u.is_submerged,
        )
    }

    /// Evaluates whether an active projectile/beam `proj` is observable by `viewer_team` under
    /// shared Fog-of-War, Stealth, and Submergence source-visibility rules.
    ///
    /// Guarantees desktop rendering, headless PNG rendering, and AI perception never leak
    /// hidden stealth or submerged shooters through beam origins or ballistic `prev_pos` trails.
    #[must_use]
    pub fn is_projectile_visible(
        &self,
        viewer_team: TeamId,
        proj: &ProjectileSnapshot,
        reveal_all_override: bool,
    ) -> bool {
        self.is_projectile_visible_with_seen(viewer_team, proj, reveal_all_override, false)
    }

    /// Projectile visibility check with optional viewer prior-draw memory (`V13`).
    #[must_use]
    pub fn is_projectile_visible_with_seen(
        &self,
        viewer_team: TeamId,
        proj: &ProjectileSnapshot,
        reveal_all_override: bool,
        already_seen: bool,
    ) -> bool {
        // Strategic nukes and anti-nuke interceptors are always visible in fog:
        // strategic nukes and anti-nuke interceptors set `alwaysVisibleInFog: true`.
        if proj.team == viewer_team
            || reveal_all_override
            || self.fog.is_explicit_reveal_all(viewer_team)
            || matches!(proj.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke)
        {
            return true;
        }
        if let Some(shooter) = self.units.get(proj.source).filter(|u| !u.is_embarked()) {
            if (shooter.is_stealth || shooter.is_submerged)
                && self.unit_visibility(viewer_team, shooter.id) != UnitVisibility::Visible
            {
                return false;
            }
        } else if proj.source_stealth {
            let src_tile = self.map.world_to_tile(proj.source_pos);
            if !self.fog.is_tile_stealth_detected(viewer_team, src_tile) {
                return false;
            }
        } else if proj.source_submerged && self.fog.mode() != FogMode::None {
            let src_tile = self.map.world_to_tile(proj.source_pos);
            if !self.fog.is_tile_visible(viewer_team, src_tile) {
                return false;
            }
        }
        if self.fog.mode() == FogMode::None {
            return true;
        }
        if already_seen && proj.kind == ProjectileKind::Ballistic {
            return true;
        }
        let is_beam = matches!(proj.kind, ProjectileKind::Beam | ProjectileKind::InstantHit);
        let pos_vis = self
            .fog
            .is_tile_visible(viewer_team, self.map.world_to_tile(proj.pos))
            || self
                .fog
                .is_tile_visible(viewer_team, self.map.world_to_tile(proj.prev_pos));
        let target_vis = is_beam
            && self
                .fog
                .is_tile_visible(viewer_team, self.map.world_to_tile(proj.target_pos));
        pos_vis || target_vis
    }

    /// Updates a single team's passive income multiplier percentage in [`MatchConfig`]
    /// deterministically (`100` removes the per-team override), leaving per-player overrides intact.
    pub fn set_team_income_multiplier(&mut self, team: TeamId, multiplier_pct: u16) {
        if multiplier_pct == 100 {
            self.config.team_income_multiplier_pct.remove(&team.0);
        } else {
            self.config
                .team_income_multiplier_pct
                .insert(team.0, multiplier_pct);
        }
    }

    /// Spawns a completed unit directly into the world (convenience for map setup & tests).
    pub fn spawn_unit(
        &mut self,
        team: TeamId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
    ) -> Option<UnitId> {
        let default_owner = self.default_owner_for_team(team);
        self.spawn_unit_with_owner(team, default_owner, unit_type, pos)
    }

    /// Place an aircraft already in flight during map setup. Normal placement
    /// and factory launches use the airframe's authored starting height.
    pub fn spawn_airborne_unit(
        &mut self,
        team: TeamId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
        altitude: Fixed,
    ) -> Option<UnitId> {
        if self.registry.unit(unit_type)?.move_domain != MoveDomain::Air || altitude <= Fixed::ZERO
        {
            return None;
        }
        let id = self.spawn_unit(team, unit_type, pos)?;
        let unit = self.units.get_mut(id)?;
        unit.altitude = altitude;
        if let Some(flight) = &mut unit.vertical_flight {
            **flight = crate::unit::VerticalFlight::at_altitude(altitude);
        }
        Some(id)
    }

    /// Spawns a completed unit owned by a specific `player` slot (resolving their team cleanly).
    pub fn spawn_unit_for_player(
        &mut self,
        player: PlayerId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
    ) -> Option<UnitId> {
        let team = self.team_for_player(player);
        self.spawn_unit_with_owner(team, player, unit_type, pos)
    }

    fn spawn_unit_with_owner(
        &mut self,
        team: TeamId,
        owner: PlayerId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
    ) -> Option<UnitId> {
        let mut events = TickEvents::new(self.tick);
        let id = self.spawn_unit_internal_owned(team, owner, unit_type, pos, false, &mut events)?;
        self.pending_spawn_events.extend(events.spawned);
        if let Some(u) = self.units.get(id) {
            let profile = self
                .unit_profiles
                .get(u.unit_type.0)
                .unwrap_or(&self.default_unit_profile);
            let obs_tile = self
                .map
                .clamp_tile(TilePos::from_world(u.pos, self.map.tile_size));
            let obs_elev = self.map.elevation_at(obs_tile).unwrap_or(1);
            let is_air = u.move_domain == MoveDomain::Air;
            let sight = if self.config.elevation_tactics
                && !u.under_construction
                && !is_air
                && obs_elev > self.min_land_elevation
            {
                u.sight_range.saturating_add(Fixed::from_ratio(3, 2))
            } else {
                u.sight_range
            };
            let (radar, detect) =
                crate::fog::sensor_ranges(self.config.elevation_tactics, u, profile);
            self.fog.reset_sight_dedup();
            self.fog
                .stamp_observer_with_los(u.team, u.pos, sight, radar, detect, obs_elev, is_air);
        }
        self.fog_dirty = true;
        Some(id)
    }

    /// Enqueues a lockstep [`StampedCommand`] for execution at `cmd.tick`.
    ///
    /// # Errors
    /// Returns [`SimError::StaleCommandTick`] if `cmd.tick < self.tick`.
    pub fn queue_command(&mut self, cmd: StampedCommand) -> Result<(), SimError> {
        if cmd.tick < self.tick {
            return Err(SimError::StaleCommandTick {
                command_tick: cmd.tick,
                current_tick: self.tick,
            });
        }
        self.queued_command_log.push((self.tick, cmd.clone()));
        self.pending_commands.entry(cmd.tick).or_default().push(cmd);
        Ok(())
    }

    /// Returns queued future-tick commands currently held by this world.
    #[must_use]
    pub const fn pending_commands(&self) -> &BTreeMap<Tick, Vec<StampedCommand>> {
        &self.pending_commands
    }

    /// Returns the ordered `(enqueued_at, command)` log of all commands enqueued via
    /// [`Self::queue_command`] for deterministic replay and save restoration across checkpoints.
    #[must_use]
    pub fn queued_command_log(&self) -> &[(Tick, StampedCommand)] {
        &self.queued_command_log
    }

    /// Advances the simulation by one `60 Hz` tick, executing `commands` plus any queued
    /// lockstep commands scheduled for the current tick.
    pub fn step(&mut self, commands: &[SimCommand]) -> TickEvents {
        self.step_with_hooks(commands, None)
    }

    /// Advances the simulation by one `60 Hz` tick with an optional [`ModEventSink`] for `rw-modding`.
    #[expect(
        clippy::too_many_lines,
        reason = "master deterministic 60 Hz simulation step pipeline"
    )]
    pub fn step_with_hooks(
        &mut self,
        commands: &[SimCommand],
        sink: Option<&mut dyn ModEventSink>,
    ) -> TickEvents {
        let mut events = TickEvents::new(self.tick);
        self.tree_log.recording = false;
        let has_mod_sink = sink.is_some();

        // 0. Age and expire short-lived visual effects & finite Sandbox AI freeze timers.
        self.tick_visual_effects();
        self.tick_carrier_crashes(&mut events);
        for freeze in &mut self.team_ai_freeze_ticks {
            if *freeze > 0 && *freeze < u32::MAX {
                *freeze = freeze.saturating_sub(1);
            }
        }

        // Round the sum to binary32 before discarding fractional milliseconds.
        // At larger clock values even the integral increment changes.
        let elapsed = Single::add(
            Single::from_int(self.sim_clock_ms),
            16.666_666_f32.to_bits(),
        );
        self.sim_clock_ms = Single::whole(u64::from(elapsed));
        let scheduled = self.sim_clock_ms > self.last_victory_check_ms.saturating_add(1_000);
        if scheduled {
            self.last_victory_check_ms = self.sim_clock_ms;
        }
        let check_victory = scheduled;

        // 1. Drain lockstep StampedCommands scheduled for this tick in canonical order.
        let mut surrender_occurred = false;
        if let Some(mut stamped) = self.pending_commands.remove(&self.tick) {
            if !stamped.is_empty() {
                self.spatial_combat_clean = false;
                self.building_obstacles_dirty = true;
            }
            stamped.sort_by_key(|c| (c.player, c.sequence));
            for sc in stamped {
                let sim_cmd = SimCommand::from(sc);
                if self.command_counts_as_executed(&sim_cmd) {
                    self.executed_commands = self.executed_commands.saturating_add(1);
                }
                surrender_occurred |= self.apply_command(&sim_cmd, has_mod_sink, &mut events);
            }
        }

        // 2. Apply direct SimCommands passed into `step`.
        if !commands.is_empty() {
            self.spatial_combat_clean = false;
            self.building_obstacles_dirty = true;
        }
        for cmd in commands {
            if self.command_counts_as_executed(cmd) {
                self.executed_commands = self.executed_commands.saturating_add(1);
            }
            surrender_occurred |= self.apply_command(cmd, has_mod_sink, &mut events);
        }
        if self.tick == Tick::ZERO {
            self.spatial_combat_clean = false;
            self.building_obstacles_dirty = true;
            self.apply_scenario_tick0_setup();
        }

        // 3. Advance deterministic RNG stream (keeps lockstep entropy advancing uniformly).
        let _entropy = self.rng.next_u64();
        self.rng_samples = self.rng_samples.saturating_add(1);

        // 4. Rebuild spatial grid & refresh fog of war / danger maps.
        // Pre-movement only queries `nodes` (never `sep_xyr`/`sep_nodes`), while `buffer_contacts`
        // builds the full separation tables at the end of `tick_movement`.
        if !self.spatial_combat_clean {
            self.rebuild_spatial_grid_combat();
        }
        let reset_los = self.fog.los_reset_due(self.tick);
        if self.fog_dirty
            || reset_los
            || (!self.fog.tracks_tile_crossings()
                && self.tick.0.is_multiple_of(FOG_REFRESH_INTERVAL))
            || (self.fog.has_any_shooter_reveals()
                && self.fog.has_expired_shooter_reveals(self.tick))
            || (self.fog.has_any_temp_area_reveals()
                && self.fog.has_expired_temp_area_reveals(self.tick))
        {
            self.refresh_fog_of_war(reset_los);
            self.fog_dirty = false;
        } else {
            self.fog.set_current_tick(self.tick);
        }
        self.tick_danger_maps();

        // 5. Advance core gameplay systems in canonical order.
        if self.building_obstacles_dirty {
            self.sync_pathing_building_obstacles();
        }
        let econ_spawned = events.spawned.len();
        let econ_completed = events.production_completed.len();
        let econ_deaths = events.deaths.len();
        let econ_units = self.units.len();
        let leaders_precomputed = self.tick_economy(&mut events);
        let econ_mutated = events.spawned.len() != econ_spawned
            || events.production_completed.len() != econ_completed
            || events.deaths.len() != econ_deaths
            || self.units.len() != econ_units;
        if econ_mutated || self.building_obstacles_dirty {
            self.building_obstacles_dirty = true;
            self.sync_pathing_building_obstacles();
        }
        self.tick_movement(&mut events, leaders_precomputed && !econ_mutated);
        // T01–T07, T19, T20, T23: Unified producer work queue runs after movement so
        // `whenBuilding_cannotMove` latches on the active head through its completion tick.
        let producer_mutated = self.tick_producer_work(&mut events);
        if producer_mutated {
            self.building_obstacles_dirty = true;
        }
        // Apply tile crossings on the movement tick, after any pre-movement LOS sweep.
        if self.fog_dirty && self.fog.tracks_tile_crossings() {
            self.refresh_fog_of_war(false);
            self.fog_dirty = false;
        }
        // `buffer_contacts` already rebuilt `self.spatial` with identical classification whenever
        // `units.len() > 1`; skip redundant combat rebuild if producer work changed nothing.
        if producer_mutated || self.units.len() <= 1 {
            self.rebuild_spatial_grid_combat();
        }
        let combat_deaths_before = events.deaths.len();
        let combat_spawned_before = events.spawned.len();
        let combat_captures_before = events.captures.len();
        let combat_shots_before = events.shots.len();
        let combat_units_before = self.units.len();
        let track_isolated_shooters = !self.shares_fog_with_allies() && self.reveal_on_fire();
        let mut pre_combat_owners = core::mem::take(&mut self.tick_scratch.pre_combat_owners);
        if track_isolated_shooters {
            let mut max_idx = 0_usize;
            for u in self.units.dense_slice() {
                max_idx = max_idx.max(u.id.index as usize + 1);
            }
            pre_combat_owners.clear();
            pre_combat_owners.resize(max_idx, None);
            for u in self.units.dense_slice() {
                pre_combat_owners[u.id.index as usize] = Some((u.id.generation, u.owner, u.team));
            }
        }
        self.tick_combat(&mut events);
        if track_isolated_shooters {
            for shot in &events.shots[combat_shots_before..] {
                if shot.actor_stealth {
                    continue;
                }
                let Some(target_uid) = shot.target_unit else {
                    continue;
                };
                if self.units.get(shot.shooter).is_none() {
                    continue;
                }
                let victim = pre_combat_owners
                    .get(target_uid.index as usize)
                    .and_then(|entry| *entry)
                    .filter(|&(gen_id, _, _)| gen_id == target_uid.generation)
                    .map(|(_, owner, team)| (owner, team))
                    .or_else(|| self.units.get(target_uid).map(|t| (t.owner, t.team)));
                if let Some((victim_owner, victim_team)) = victim
                    && victim_team != shot.actor_team
                {
                    let shooter_tile = self
                        .map
                        .clamp_tile(self.map.world_to_tile(shot.shooter_pos));
                    if self
                        .fog
                        .isolated_player_tile_state(victim_owner, victim_team, shooter_tile)
                        == crate::fog::FogState::Visible
                    {
                        self.fog.record_isolated_shooter_reveal_timer(
                            victim_owner,
                            shot.shooter,
                            self.tick,
                        );
                    } else {
                        self.fog.record_isolated_shooter_reveal(
                            victim_owner,
                            shot.shooter,
                            shot.shooter_pos,
                            self.tick,
                        );
                    }
                }
            }
        }
        self.tick_scratch.pre_combat_owners = pre_combat_owners;
        let combat_deaths = events.deaths.len() != combat_deaths_before;
        let combat_spawned = events.spawned.len() != combat_spawned_before;
        let combat_captures = events.captures.len() != combat_captures_before;
        let combat_unit_delta = self.units.len() != combat_units_before;
        if combat_deaths
            || combat_spawned
            || combat_captures
            || combat_unit_delta
            || !self.carrier_crashes.is_empty()
        {
            self.spatial_combat_clean = false;
            let grid_occupier_died = combat_deaths
                && events.deaths[combat_deaths_before..].iter().any(|ev| {
                    let prof = self.profile_for(ev.unit_type);
                    prof.is_structure
                        || prof.can_deploy
                        || self
                            .unit_proto(ev.unit_type)
                            .is_some_and(|p| p.traits.footprint_tiles.is_some())
                });
            let unexpected_unit_delta = combat_unit_delta
                && combat_units_before
                    .saturating_sub(events.deaths.len().saturating_sub(combat_deaths_before))
                    != self.units.len();
            if grid_occupier_died
                || combat_spawned
                || combat_captures
                || unexpected_unit_delta
                || !self.carrier_crashes.is_empty()
            {
                self.building_obstacles_dirty = true;
            }
        }
        self.tick_unit_animation_phases(&mut events);
        if self.survival_state.is_some() {
            self.tick_survival(&mut events);
            self.spatial_combat_clean = false;
            self.building_obstacles_dirty = true;
        }

        // 6. Dispatch deterministic mod hook observations & apply returned mutations (with bounded
        //    follow-up cascade so script-induced kills/spawns also notify mode hooks like `game_modes.luau`).
        if let Some(hook) = sink {
            self.spatial_combat_clean = false;
            self.building_obstacles_dirty = true;
            self.rebuild_spatial_grid_combat();
            let mut spawn_cursor = 0_usize;
            let mut capture_cursor = 0_usize;
            let mut damage_cursor = 0_usize;
            let mut shot_cursor = 0_usize;
            let mut ability_cursor = 0_usize;
            let mut build_cursor = 0_usize;
            let mut tick_dispatched = false;

            for _pass in 0..16 {
                let mut pending_spawns = core::mem::take(&mut self.pending_spawn_events);
                let mut pending_deaths = core::mem::take(&mut self.pending_hook_deaths);
                let mut pending_captures = core::mem::take(&mut self.pending_capture_events);
                let mut pending_damages = core::mem::take(&mut self.pending_hook_damages);
                let mut pending_builds = core::mem::take(&mut self.pending_hook_builds);
                let mut mutations = Vec::new();
                let dispatch_match_start = !self.match_start_dispatched;
                self.match_start_dispatched = true;
                {
                    let view = SimWorldView {
                        tick: self.tick,
                        hq_victory: self.config.win_condition == WinCondition::CommandCenterOnly
                            && !self.is_sandbox(),
                        units: &self.units,
                        spatial: &self.spatial,
                        team_credits: &self.team_credits,
                        players: &self.config.players,
                        surrendered_players: &self.surrendered_players,
                        registry: &self.registry,
                        map: &self.map,
                    };
                    if dispatch_match_start {
                        let tc_u8 = u8::try_from(self.team_credits.len()).unwrap_or(2);
                        hook.on_match_start(
                            &view,
                            u32::from(self.map.width),
                            u32::from(self.map.height),
                            tc_u8,
                            &mut mutations,
                        );
                    }
                    for ev in pending_spawns.drain(..) {
                        if !ev.under_construction {
                            hook.on_spawn(&view, &ev, &mut mutations);
                        }
                    }
                    for ev in events.spawned.get(spawn_cursor..).unwrap_or(&[]) {
                        if !ev.under_construction {
                            hook.on_spawn(&view, ev, &mut mutations);
                        }
                    }
                    for ev in pending_captures.drain(..) {
                        hook.on_capture(&view, &ev, &mut mutations);
                    }
                    for ev in events.captures.get(capture_cursor..).unwrap_or(&[]) {
                        hook.on_capture(&view, ev, &mut mutations);
                    }
                    for ev in pending_builds.drain(..) {
                        hook.on_build_complete(&view, &ev, &mut mutations);
                    }
                    for ev in events
                        .production_completed
                        .get(build_cursor..)
                        .unwrap_or(&[])
                    {
                        hook.on_build_complete(&view, ev, &mut mutations);
                    }
                    for ev in pending_damages.drain(..) {
                        hook.on_damage(&view, &ev, &mut mutations);
                    }
                    for ev in events.damages.get(damage_cursor..).unwrap_or(&[]) {
                        hook.on_damage(&view, ev, &mut mutations);
                    }
                    for ev in pending_deaths.drain(..) {
                        hook.on_death(&view, &ev, &mut mutations);
                    }
                    for ev in events.shots.get(shot_cursor..).unwrap_or(&[]) {
                        hook.on_fire(&view, ev, &mut mutations);
                    }
                    for ev in events.abilities.get(ability_cursor..).unwrap_or(&[]) {
                        hook.on_ability(&view, ev, &mut mutations);
                    }
                    if !tick_dispatched {
                        hook.on_tick(&view, self.tick, &mut mutations);
                        tick_dispatched = true;
                    }
                }
                spawn_cursor = events.spawned.len();
                capture_cursor = events.captures.len();
                build_cursor = events.production_completed.len();
                damage_cursor = events.damages.len();
                shot_cursor = events.shots.len();
                ability_cursor = events.abilities.len();

                if mutations.is_empty() {
                    break;
                }
                self.apply_mod_mutations(mutations, &mut events);
                // Refresh spatial index between cascade passes so script radius queries
                // agree with direct unit lookups after hook-driven spawns/deaths (P09).
                self.rebuild_spatial_grid();
                if spawn_cursor == events.spawned.len()
                    && capture_cursor == events.captures.len()
                    && build_cursor == events.production_completed.len()
                    && damage_cursor == events.damages.len()
                    && shot_cursor == events.shots.len()
                    && ability_cursor == events.abilities.len()
                    && self.pending_spawn_events.is_empty()
                    && self.pending_hook_deaths.is_empty()
                    && self.pending_capture_events.is_empty()
                    && self.pending_hook_damages.is_empty()
                    && self.pending_hook_builds.is_empty()
                {
                    break;
                }
            }
            // Carry any residual post-cap hook events into the next tick so a legal
            // cascade never loses hook observations permanently (P08, SC-046).
            if spawn_cursor < events.spawned.len() {
                self.pending_spawn_events
                    .extend_from_slice(&events.spawned[spawn_cursor..]);
            }
            if capture_cursor < events.captures.len() {
                self.pending_capture_events
                    .extend_from_slice(&events.captures[capture_cursor..]);
            }
            if damage_cursor < events.damages.len() {
                self.pending_hook_damages
                    .extend_from_slice(&events.damages[damage_cursor..]);
            }
            if build_cursor < events.production_completed.len() {
                self.pending_hook_builds
                    .extend_from_slice(&events.production_completed[build_cursor..]);
            }
            self.mod_state_hash = hook.mod_state_hash();
        } else {
            self.pending_spawn_events.clear();
            self.pending_hook_deaths.clear();
            self.pending_capture_events.clear();
            self.pending_hook_damages.clear();
            self.pending_hook_builds.clear();
        }

        // Damage sources that still update the whole HP and fixed-point
        // fraction directly must leave a consistent binary32 snapshot.
        for damage in &events.damages {
            if damage.hull_damage > 0
                && let Some(target) = self.units.get_mut(damage.target)
            {
                target.hp_f32_bits = target.hp_f32_bits();
            }
        }

        // 6.5 Scripted Campaign/Challenge/Survival scenario trigger graph (`250 ms` cadence, `MAP-002`).
        self.step_scenario_triggers(&mut events);

        // 7. Authoritative victory/defeat evaluation (honors `WinCondition`, scenario rules, and Luau `set_winner`/`set_draw`).
        self.evaluate_victory_conditions(check_victory, surrender_occurred, &mut events);

        self.tick = self.tick.next();
        self.tree_log.recording = true;
        events
    }

    /// Whether the owner has already been wiped out at a victory check.
    #[must_use]
    pub fn owner_wiped_out(&self, owner: PlayerId) -> bool {
        self.owner_history
            .get(&owner)
            .is_some_and(|state| state.wiped_out)
    }

    /// Record loss once per owner. Team availability remains a live HUD value.
    fn victory_presence(&mut self, check: bool, events: &mut TickEvents) -> [Presence; 256] {
        let mut owners = [Presence::default(); 256];
        let mut teams = [Presence::default(); 256];
        let mut team_has_any_live_owner = [false; 256];
        for unit in self.units.dense_slice() {
            if unit.team == NEUTRAL_TEAM || unit.owner == NEUTRAL_OWNER || unit.under_construction {
                continue;
            }
            let facts = &mut owners[usize::from(unit.owner.0)];
            facts.live = true;
            if !self.surrendered_players.contains(&unit.owner) {
                team_has_any_live_owner[usize::from(unit.team.0)] = true;
            }
            if facts.production
                && (facts.headquarters
                    || self.config.win_condition != WinCondition::CommandCenterOnly)
            {
                continue;
            }
            let p = self.profile_for(unit.unit_type);
            facts.headquarters |= p.role == UnitRole::CommandCenter;
            facts.production |= matches!(
                p.role,
                UnitRole::CommandCenter | UnitRole::Factory | UnitRole::Builder
            ) || p.is_builder_for_victory
                || !p.can_produce.is_empty()
                || (!p.is_structure && !p.can_build.is_empty());
        }
        for (&owner, history) in &mut self.owner_history {
            let team = self
                .player_teams
                .get(&owner)
                .copied()
                .unwrap_or(TeamId(owner.0));
            let facts = owners[usize::from(owner.0)];
            // SC-023: Under `shared_control`, an individual player is not marked wiped out
            // while an allied non-surrendered teammate on the same team still has live units
            // (unless this player explicitly surrendered).
            let ally_alive_shared = self.config.shared_control
                && !self.surrendered_players.contains(&owner)
                && team_has_any_live_owner[usize::from(team.0)];
            if check && !facts.live && !ally_alive_shared {
                history.wiped_out = true;
            }
            if history.wiped_out {
                continue;
            }
            if facts.live && !facts.production && !history.lost_production {
                history.lost_production = true;
                if self.config.win_condition == WinCondition::Annihilation {
                    events.notifications.push(SimNotification {
                        team: None,
                        title: String::from("PRODUCTION LOST"),
                        message: format!(
                            "Player {} lost all production. Surviving units remain active!",
                            u16::from(owner.0) + 1
                        ),
                        severity: 2,
                    });
                }
            }
            let aggregate = &mut teams[usize::from(team.0)];
            aggregate.live |= facts.live;
            aggregate.production |= facts.production;
            aggregate.headquarters |= facts.headquarters;
            if facts.headquarters {
                history.ever_had_command_center = true;
            }
            if self.config.win_condition == WinCondition::CommandCenterOnly
                && facts.headquarters
                && let Some(ever) = self.ever_had_command_center.get_mut(usize::from(team.0))
            {
                *ever = true;
            }
        }
        teams
    }

    #[expect(
        clippy::too_many_lines,
        reason = "victory evaluation checks all 3 rules with stack-allocated team presence arrays"
    )]
    fn evaluate_victory_conditions(
        &mut self,
        check_victory: bool,
        surrender_occurred: bool,
        events: &mut TickEvents,
    ) {
        if self.survival_state.is_some() {
            if !self.is_sandbox() {
                self.evaluate_survival_victory(check_victory || surrender_occurred, events);
            }
            return;
        }
        if !self.is_sandbox()
            && self.evaluate_scenario_victory(check_victory, surrender_occurred, events)
        {
            return;
        }
        if self.is_match_over()
            || self.config.win_condition == WinCondition::CustomScript
            || self.is_sandbox()
        {
            return;
        }
        // SC-022: Fixed stack arrays avoid per-tick heap allocations at 5,000 units.
        let mut participants = [0_usize; 256];
        let mut participant_count = 0_usize;
        for (idx, &had) in self.ever_had_units.iter().enumerate() {
            if had && participant_count < participants.len() {
                participants[participant_count] = idx;
                participant_count += 1;
            }
        }
        if participant_count < 2 {
            return;
        }
        let presence = self.victory_presence(check_victory, events);
        let no_hq_opening =
            self.game_mode_flags.allow_no_hq_start && !self.ever_had_command_center.contains(&true);
        let mut alive_teams = [TeamId(0); 256];
        let mut alive_count = 0_usize;
        let team_check = check_victory || surrender_occurred;
        for &team_idx in &participants[..participant_count] {
            let Ok(tb) = u8::try_from(team_idx) else {
                continue;
            };
            let team = TeamId(tb);
            let Presence {
                live: has_any_unit,
                production: has_production,
                headquarters,
            } = presence[team_idx];
            let stage1_out = !has_production && has_any_unit;
            if let Some(slot) = self.out_of_production_teams.get_mut(team_idx) {
                *slot = stage1_out;
            }
            let was_eliminated = self
                .eliminated_teams
                .get(team_idx)
                .copied()
                .unwrap_or(false);
            let alive = if was_eliminated {
                // Once a team is defeated under a skirmish/production win condition,
                // defeat remains latched even if an unfinished site completes later.
                false
            } else {
                match self.config.win_condition {
                    WinCondition::AllFactoriesAndBuilders => has_production,
                    WinCondition::CommandCenterOnly => {
                        headquarters || (no_hq_opening && has_any_unit)
                    }
                    WinCondition::Annihilation => has_any_unit,
                    WinCondition::CustomScript => true,
                }
            };
            let should_latch_team = if check_victory {
                true
            } else if surrender_occurred && !alive {
                // SC-023 / P2SC-035: On a surrender tick outside the 1000ms cadence, only mark a
                // team eliminated if every non-observer owner on that team has surrendered (never
                // eliminating an allied team when only one teammate surrendered or an unrelated
                // team transiently lacking live units mid-construction).
                let mut team_owners = 0_usize;
                let mut all_surrendered = true;
                for slot in &self.config.players {
                    if slot.control == rw_types::PlayerControl::Observer {
                        continue;
                    }
                    let slot_team = self
                        .player_teams
                        .get(&slot.id)
                        .copied()
                        .unwrap_or(slot.team);
                    if slot_team == team {
                        team_owners += 1;
                        if !self.surrendered_players.contains(&slot.id) {
                            all_surrendered = false;
                            break;
                        }
                    }
                }
                if team_owners == 0 {
                    for &owner in self.owner_history.keys() {
                        let owner_team = self
                            .player_teams
                            .get(&owner)
                            .copied()
                            .unwrap_or(TeamId(owner.0));
                        if owner_team == team {
                            team_owners += 1;
                            if !self.surrendered_players.contains(&owner) {
                                all_surrendered = false;
                                break;
                            }
                        }
                    }
                }
                team_owners > 0 && all_surrendered
            } else {
                false
            };
            if should_latch_team
                && !alive
                && let Some(slot) = self.eliminated_teams.get_mut(team_idx)
            {
                *slot = true;
            }
            let effective_alive = if check_victory {
                alive
            } else {
                // On an off-cadence surrender tick, keep non-eliminated teams that haven't fully
                // surrendered alive until the 1000ms victory clock evaluates them.
                alive
                    || !self
                        .eliminated_teams
                        .get(team_idx)
                        .copied()
                        .unwrap_or(false)
            };
            if effective_alive && alive_count < alive_teams.len() {
                alive_teams[alive_count] = team;
                alive_count += 1;
            }
        }
        if team_check && alive_count == 1 {
            self.winner_team = Some(alive_teams[0]);
            self.match_over_tick = Some(self.tick);
        } else if team_check && alive_count == 0 {
            // G51: Simultaneous elimination draws sample on the same scheduled victory clock
            // as single-winner outcomes across all non-script victory modes.
            self.eliminated_teams.clone_from(&self.ever_had_units);
            self.is_draw = true;
            self.match_over_tick = Some(self.tick);
        }
    }

    /// Advances the simulation by one `60 Hz` tick with no direct commands.
    pub fn step_tick(&mut self) {
        let _ = self.step(&[]);
    }

    /// Advances the simulation by `count` ticks and returns the resulting [`SimChecksums`].
    pub fn step_ticks(&mut self, count: u64) -> SimChecksums {
        for _ in 0..count {
            self.step_tick();
        }
        self.checksums()
    }

    /// Computes canonical per-subsystem and composite BLAKE3 [`SimChecksums`].
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "computes deterministic BLAKE3 digests across all simulation subsystems in one pass"
    )]
    pub fn checksums(&self) -> SimChecksums {
        // Units + wrecks + fog + pathing digest.
        let mut unit_hasher = blake3::Hasher::new();
        unit_hasher.update(b"rw-units-v5");
        self.units.hash_allocator(&mut unit_hasher);
        self.wrecks.hash_allocator(&mut unit_hasher);
        unit_hasher.update(&self.next_work_item_id.to_le_bytes());
        unit_hasher.update(&[
            u8::from(self.has_pending_modular_damage),
            u8::from(self.match_start_dispatched),
        ]);
        hash_state(&mut unit_hasher, &self.game_mode_flags);
        // P2SC-031: Always hash player_teams, player_spawn_tiles, and
        // pending_scout_releases in current digests. (`config.shared_control` is
        // intentionally excluded so `MatchSave::with_shared_control` metadata toggles do not
        // invalidate tick-0 replay checkpoints, while `CombatStateSnapshot` preserves it.)
        hash_state(&mut unit_hasher, &self.player_teams);
        hash_state(&mut unit_hasher, &self.player_spawn_tiles);
        hash_state(&mut unit_hasher, &self.pending_scout_releases);
        hash_state(&mut unit_hasher, &self.owner_history);
        hash_state(&mut unit_hasher, &self.pending_spawn_events);
        hash_state(&mut unit_hasher, &self.pending_hook_deaths);
        hash_state(&mut unit_hasher, &self.pending_capture_events);
        hash_state(&mut unit_hasher, &self.pending_hook_damages);
        hash_state(&mut unit_hasher, &self.pending_hook_builds);
        if let Some(rt) = &self.scenario_runtime {
            rt.hash_into(&mut unit_hasher);
        }
        unit_hasher.update(&[self.map.biome as u8]);
        unit_hasher.update(&self.sim_clock_ms.to_le_bytes());
        unit_hasher.update(&self.last_victory_check_ms.to_le_bytes());
        match self.parked_density_tick {
            Some(tick_val) => {
                unit_hasher.update(&[1]);
                unit_hasher.update(&tick_val.to_le_bytes());
                let mut chunk = [0_u8; 256];
                for slice in self.parked_density.chunks(chunk.len()) {
                    for (dst, &src) in chunk.iter_mut().zip(slice.iter()) {
                        *dst = src.to_ne_bytes()[0];
                    }
                    unit_hasher.update(&chunk[..slice.len()]);
                }
            }
            None => {
                unit_hasher.update(&[0]);
            }
        }
        unit_hasher.update(&self.pathing.blake3_hash());
        unit_hasher.update(&self.fog.blake3_hash());
        for u in self.units.dense_slice() {
            unit_hasher.update(&u.id.index.to_le_bytes());
            unit_hasher.update(&u.id.generation.to_le_bytes());
            unit_hasher.update(&u.unit_type.0.to_le_bytes());
            unit_hasher.update(&[
                u.team.0,
                u.owner.0,
                u.move_domain as u8,
                u.stance as u8,
                u.formation as u8,
                u.target_priority as u8,
                u8::from(u.under_construction),
                u8::from(u.is_submerged),
                u8::from(u.is_deployed),
                u8::from(u.deploy_target_state),
                u8::from(u.energy_recharging),
                u8::from(u.laser_recharging_to_full),
                u.modular_slots_used,
                u.modular_turret_count,
                u.modular_aa_count,
                u8::from(u.modular_has_laser),
                u8::from(u.modular_has_anti_nuke),
                u8::from(u.modular_has_blink),
                u.modular_speed_modules,
                u8::from(u.transform_target_air),
                u8::from(u.is_stealth),
                u8::from(u.is_structure),
                u8::from(u.submerge_target),
                u8::try_from(u.unload_cooldown_ticks).unwrap_or(u8::MAX),
                u.scan_phase,
                u.orbit_dir.to_le_bytes()[0],
            ]);
            unit_hasher.update(&u.unload_cooldown_ticks.to_le_bytes());
            unit_hasher.update(&u.submerge_depth.to_raw().to_le_bytes());
            unit_hasher.update(&u.max_hp.to_le_bytes());
            unit_hasher.update(&u.max_shield.to_le_bytes());
            unit_hasher.update(&u.base_move_speed.to_raw().to_le_bytes());
            unit_hasher.update(&u.radius.to_raw().to_le_bytes());
            unit_hasher.update(&u.sight_range.to_raw().to_le_bytes());
            unit_hasher.update(&u.build_time_ticks.to_le_bytes());
            unit_hasher.update(&u.paid_cost.to_le_bytes());
            unit_hasher.update(&u.max_energy.to_raw().to_le_bytes());
            unit_hasher.update(&u.laser_recharge.to_le_bytes());
            unit_hasher.update(&u.modular_damage_bonus_pct.to_le_bytes());
            unit_hasher.update(&u.anchor_pos.x.to_raw().to_le_bytes());
            unit_hasher.update(&u.anchor_pos.y.to_raw().to_le_bytes());
            match u.transported_by {
                Some(tb) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&tb.index.to_le_bytes());
                    unit_hasher.update(&tb.generation.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            match u.resource_tile {
                Some(rt) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&rt.x.to_le_bytes());
                    unit_hasher.update(&rt.y.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            match u.active_order_id {
                Some(oid) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&oid.0.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            match u.sticky_repair_target {
                Some(srt) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&srt.index.to_le_bytes());
                    unit_hasher.update(&srt.generation.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&u.deploy_transition_ticks.to_le_bytes());
            unit_hasher.update(&u.energy.to_raw().to_le_bytes());
            unit_hasher.update(&u.laser_energy_micros.to_le_bytes());
            unit_hasher.update(&u.laser_charges.to_le_bytes());
            unit_hasher.update(&u.laser_cooldown.to_le_bytes());
            unit_hasher.update(&u.kills.to_le_bytes());
            unit_hasher.update(&u.blink_cast_ticks.to_le_bytes());
            unit_hasher.update(&u.blink_install_ticks.to_le_bytes());
            unit_hasher.update(&u.transform_ticks.to_le_bytes());
            unit_hasher.update(&u.production_progress_rem.to_le_bytes());
            match u.blink_target {
                Some(bt) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&bt.x.to_raw().to_le_bytes());
                    unit_hasher.update(&bt.y.to_raw().to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&[u8::from(u.has_blink_upgrade), u.bomber_overflight_ticks]);
            for slot in &u.modular_slots {
                unit_hasher.update(&[slot.kind as u8]);
                unit_hasher.update(&slot.hp.to_le_bytes());
                unit_hasher.update(&slot.max_hp.to_le_bytes());
                unit_hasher.update(&slot.paid_cost.to_le_bytes());
                unit_hasher.update(&slot.hp_heal_accum.to_le_bytes());
            }
            for remainder in [
                u.motion.travel[0],
                u.motion.travel[1],
                u.motion.yaw,
                u.motion.lift,
            ] {
                unit_hasher.update(&remainder.to_le_bytes());
            }
            for axis in u.motion.drive_pos {
                unit_hasher.update(&axis.to_le_bytes());
            }
            unit_hasher.update(&u.motion.throttle.to_le_bytes());
            unit_hasher.update(&u.leg_ticks.to_le_bytes());
            unit_hasher.update(&u.blocked_ticks.to_le_bytes());
            unit_hasher.update(&[u.regroup_ticks]);
            unit_hasher.update(&u.near_goal_ticks.to_le_bytes());
            unit_hasher.update(&u.exit_grace_ticks.to_le_bytes());
            unit_hasher.update(&[
                u8::from(u.exit_producer.is_some()),
                u8::from(u.exit_planned),
            ]);
            if let Some(producer) = u.exit_producer {
                unit_hasher.update(&producer.index.to_le_bytes());
                unit_hasher.update(&producer.generation.to_le_bytes());
            }
            unit_hasher.update(&u.hp_f32_bits().to_le_bytes());
            unit_hasher.update(&u.shield_balance().to_le_bytes());
            unit_hasher.update(&u.energy_balance().to_le_bytes());
            for (idx, slot) in u.modular_slots.iter().enumerate() {
                if slot.is_occupied() {
                    unit_hasher.update(&u.module_health(idx).to_le_bytes());
                }
                let c = &u.modular_slot_children[idx];
                unit_hasher.update(&c.build_fraction_bits.to_le_bytes());
                unit_hasher.update(&c.income_timer_bits.to_le_bytes());
                unit_hasher.update(&c.cooldown_until_ms.to_le_bytes());
                unit_hasher.update(&c.stored_interceptors.to_le_bytes());
                unit_hasher.update(&[u8::from(c.anti_nuke_disabled)]);
                unit_hasher.update(&c.laser_energy_micros.to_le_bytes());
                unit_hasher.update(&c.laser_cooldown.to_le_bytes());
                unit_hasher.update(
                    &u32::try_from(c.work_queue.len())
                        .unwrap_or(u32::MAX)
                        .to_le_bytes(),
                );
                for item in &c.work_queue {
                    match item.kind {
                        crate::unit::ModularSlotQueueKind::Upgrade(k) => {
                            unit_hasher.update(&[k as u8]);
                        }
                        crate::unit::ModularSlotQueueKind::BuildInterceptor => {
                            unit_hasher.update(&[200]);
                        }
                        crate::unit::ModularSlotQueueKind::Reclaim => {
                            unit_hasher.update(&[201]);
                        }
                        crate::unit::ModularSlotQueueKind::ToggleAntiNuke => {
                            unit_hasher.update(&[202]);
                        }
                    }
                    unit_hasher.update(&item.paid_credits.to_le_bytes());
                    unit_hasher.update(&item.progress_bits.to_le_bytes());
                }
                match c.queued_blink {
                    Some(qb) => {
                        unit_hasher.update(&[1]);
                        unit_hasher.update(&qb.target.x.to_raw().to_le_bytes());
                        unit_hasher.update(&qb.target.y.to_raw().to_le_bytes());
                        unit_hasher.update(&qb.ability_id.0.to_le_bytes());
                    }
                    None => {
                        unit_hasher.update(&[0]);
                    }
                }
                unit_hasher.update(&c.blink_cooldown_until_ms.to_le_bytes());
                unit_hasher.update(&c.auto_trigger_cooldown.to_le_bytes());
                unit_hasher.update(&[
                    u8::from(c.install_auto_trigger_pending),
                    u8::from(c.laser_recharging_to_full),
                    c.scan_ticks,
                    c.assign_ticks,
                ]);
                match c.target {
                    Some(tid) => {
                        unit_hasher.update(&[1]);
                        unit_hasher.update(&tid.index.to_le_bytes());
                        unit_hasher.update(&tid.generation.to_le_bytes());
                    }
                    None => {
                        unit_hasher.update(&[0]);
                    }
                }
                unit_hasher.update(&[c.target_slot.unwrap_or(u8::MAX)]);
                unit_hasher.update(&c.idle_sweep_timer_bits.to_le_bytes());
                unit_hasher.update(&c.idle_sweep_offset_bits.to_le_bytes());
                unit_hasher.update(&c.turret_lock_ticks.to_le_bytes());
                unit_hasher.update(&[
                    c.took_damage_kind.map_or(u8::MAX, |k| k as u8),
                    c.laser_active_ticks,
                ]);
            }
            unit_hasher.update(&u.unload_remaining_bits.to_le_bytes());
            unit_hasher.update(&u.turn_rate_per_tick.to_le_bytes());
            unit_hasher.update(&[
                u8::from(u.action_move_locked),
                u.wall_clear_streak,
                u8::from(u.formation_leader_reverse_ok),
            ]);
            unit_hasher.update(&u.wall_block_ticks.to_le_bytes());
            unit_hasher.update(&u.order_age_ticks.to_le_bytes());
            match u.formation_bearing_deg_bits {
                Some(bits) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&bits.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            match u.last_completed_order_id {
                Some(oid) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&oid.0.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&u.prev_pos.x.to_raw().to_le_bytes());
            unit_hasher.update(&u.prev_pos.y.to_raw().to_le_bytes());
            unit_hasher.update(&u.shield_hit_angle.to_raw().to_le_bytes());
            match u.work_beam_target {
                Some(wbt) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&wbt.x.to_raw().to_le_bytes());
                    unit_hasher.update(&wbt.y.to_raw().to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            hash_state(&mut unit_hasher, &u.limbs);
            hash_state(&mut unit_hasher, &u.work_queue);
            hash_state(&mut unit_hasher, &u.modular_slot_work);
            hash_state(&mut unit_hasher, &u.ability_cooldown_until_ms);
            if u.mining_credit_bits != 0 {
                unit_hasher.update(b"mining");
                unit_hasher.update(&u.mining_credit_bits.to_le_bytes());
            }
            if u.bee_explode_ticks > 0 {
                unit_hasher.update(b"explode");
                unit_hasher.update(&u.bee_explode_ticks.to_le_bytes());
            }
            if let Some(launch) = u.pending_nuke_launch {
                unit_hasher.update(b"launch");
                unit_hasher.update(&launch.target.x.to_raw().to_le_bytes());
                unit_hasher.update(&launch.target.y.to_raw().to_le_bytes());
                unit_hasher.update(&launch.ticks_remaining.to_le_bytes());
                unit_hasher.update(&launch.weapon_id.0.to_le_bytes());
            }
            unit_hasher.update(&u.creation_seq.to_le_bytes());
            unit_hasher.update(&[u.laser_active_ticks]);
            for attachment in &u.attachments {
                unit_hasher.update(&attachment.creation_seq.to_le_bytes());
                unit_hasher.update(&attachment.rng_counter.to_le_bytes());
                if attachment.generation != 0 {
                    unit_hasher.update(&attachment.generation.to_le_bytes());
                }
            }
            unit_hasher.update(&u.rng_counter.to_le_bytes());
            unit_hasher.update(&[u.target_scan_ticks, u8::from(u.spawn_tick == self.tick)]);
            unit_hasher.update(&u.target_assign_ticks.to_le_bytes());
            match u.primary_target {
                Some(pt) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&pt.index.to_le_bytes());
                    unit_hasher.update(&pt.generation.to_le_bytes());
                    match u.primary_target_slot {
                        Some(slot) => {
                            unit_hasher.update(&[1, slot]);
                        }
                        None => {
                            unit_hasher.update(&[0]);
                        }
                    }
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            if let Some(flight) = u.vertical_flight.as_deref() {
                if flight.approach.refresh != 0
                    || flight.approach.waypoint
                    || flight.approach.moving
                {
                    unit_hasher.update(&flight.approach.refresh.to_le_bytes());
                    unit_hasher.update(&[
                        u8::from(flight.approach.waypoint),
                        u8::from(flight.approach.moving),
                    ]);
                }
                unit_hasher.update(&flight.height_px.to_raw().to_le_bytes());
                unit_hasher.update(&[u8::from(flight.height_bits != 0)]);
                if flight.height_bits != 0 {
                    unit_hasher.update(&flight.height_bits.to_le_bytes());
                }
                unit_hasher.update(&flight.fall_speed.to_raw().to_le_bytes());
                unit_hasher.update(&[flight.phase, flight.idle_ticks]);
                unit_hasher.update(&flight.fall_speed_bits.to_le_bytes());
                unit_hasher.update(&flight.bob_phase_deg_bits.to_le_bytes());
            }
            if u.shield_flash_accum_bits != 0 {
                unit_hasher.update(b"shfl");
                unit_hasher.update(&u.shield_flash_accum_bits.to_le_bytes());
            }
            if let Some(bits) = u.exact_height_px_bits {
                unit_hasher.update(b"hpx");
                unit_hasher.update(&bits.to_le_bytes());
            }
            unit_hasher.update(&u.pending_sep_disp.x.to_raw().to_le_bytes());
            unit_hasher.update(&u.pending_sep_disp.y.to_raw().to_le_bytes());
            if u.afterburner_ticks > 0 {
                unit_hasher.update(&u.boost_energy_drain_per_tick.to_raw().to_le_bytes());
            }
            if let Some((unit, count)) = u.scout_bot_payload {
                unit_hasher.update(b"pods");
                unit_hasher.update(&unit.0.to_le_bytes());
                unit_hasher.update(&count.to_le_bytes());
                unit_hasher.update(&u.scout_bot_cast_ticks.to_le_bytes());
                if let Some(target) = u.scout_bot_target {
                    unit_hasher.update(&target.x.to_raw().to_le_bytes());
                    unit_hasher.update(&target.y.to_raw().to_le_bytes());
                }
            }
            for &timer in &u.modular_slot_income_timers {
                unit_hasher.update(&timer.to_le_bytes());
            }
            unit_hasher.update(&u.income_timer_ticks.to_le_bytes());
            unit_hasher.update(&[u8::from(u.construction_rate.is_some())]);
            if let Some(rate) = u.construction_rate {
                unit_hasher.update(&rate.to_le_bytes());
            }
            unit_hasher.update(&u.nano_warmup_ticks.to_le_bytes());
            unit_hasher.update(&[u.reclaim_order_ticks]);
            unit_hasher.update(&[u8::from(u.nano_beam_active)]);
            if let Some((angle, speed)) = u.tool_motion {
                unit_hasher.update(b"tool");
                unit_hasher.update(&angle.to_le_bytes());
                unit_hasher.update(&speed.to_le_bytes());
            }
            unit_hasher.update(&[u8::from(u.repair_scan_timer_ticks > 0)]);
            if u.repair_scan_timer_ticks > 0 {
                unit_hasher.update(&u.repair_scan_timer_ticks.to_le_bytes());
            }
            if u.alternate_exit {
                unit_hasher.update(b"alternate");
            }
            if u.unloading_active {
                unit_hasher.update(b"unld");
            }
            unit_hasher.update(&u.afterburner_ticks.to_le_bytes());
            unit_hasher.update(&u.modular_bonus_income.to_le_bytes());
            unit_hasher.update(&u.pos.x.to_raw().to_le_bytes());
            unit_hasher.update(&u.pos.y.to_raw().to_le_bytes());
            unit_hasher.update(&u.vel.x.to_raw().to_le_bytes());
            unit_hasher.update(&u.vel.y.to_raw().to_le_bytes());
            unit_hasher.update(&u.heading.to_raw().to_le_bytes());
            unit_hasher.update(&u.altitude.to_raw().to_le_bytes());
            unit_hasher.update(&u.move_speed.to_raw().to_le_bytes());
            unit_hasher.update(&u.hp.to_le_bytes());
            unit_hasher.update(&u.shield.to_le_bytes());
            unit_hasher.update(&u.hp_heal_accum.to_le_bytes());
            unit_hasher.update(&u.shield_regen_accum.to_le_bytes());
            unit_hasher.update(&[u8::from(u.last_damaged_tick.is_some())]);
            unit_hasher.update(&[u8::from(u.last_damaged_ms.is_some())]);
            unit_hasher.update(&u.last_damaged_ms.unwrap_or_default().to_le_bytes());
            unit_hasher.update(&[
                u8::from(u.guard_moving),
                u8::from(u.guard_returning),
                u8::from(u.had_prev_move_req),
            ]);
            unit_hasher.update(&u.patrol_assigned_tick.to_le_bytes());
            if let Some(bits) = u.motion.signed_heading_bits {
                unit_hasher.update(&[1]);
                unit_hasher.update(&bits.to_le_bytes());
            } else {
                unit_hasher.update(&[0]);
            }
            unit_hasher.update(&u.motion.yaw_vel_bits.to_le_bytes());
            unit_hasher.update(&u.motion.move_dir_bits.to_le_bytes());
            unit_hasher.update(&u.motion.vel_px_bits[0].to_le_bytes());
            unit_hasher.update(&u.motion.vel_px_bits[1].to_le_bytes());
            unit_hasher.update(&[u8::from(u.motion.reversing)]);
            if let Some(ct) = u.motion.last_contact_tick {
                unit_hasher.update(&[1]);
                unit_hasher.update(&ct.to_le_bytes());
            } else {
                unit_hasher.update(&[0]);
            }
            match u.motion.last_contact_id {
                Some(cid) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&cid.index.to_le_bytes());
                    unit_hasher.update(&cid.generation.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            match u.motion.last_contact_tree {
                Some(tree_idx) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&u64::try_from(tree_idx).unwrap_or(u64::MAX).to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&u.last_damaged_tick.unwrap_or_default().to_le_bytes());
            match u.last_attacker {
                Some(att) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&att.index.to_le_bytes());
                    unit_hasher.update(&att.generation.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&u.build_progress.to_le_bytes());
            if u.under_construction {
                unit_hasher.update(&u.build_progress_bits.to_le_bytes());
            }
            unit_hasher.update(&u.stored_nukes.to_le_bytes());
            unit_hasher.update(&u.nuke_build_queue.to_le_bytes());
            unit_hasher.update(&u.nuke_build_progress.to_le_bytes());
            unit_hasher.update(&u.stored_anti_nukes.to_le_bytes());
            unit_hasher.update(&u.anti_nuke_build_queue.to_le_bytes());
            unit_hasher.update(&u.anti_nuke_build_progress.to_le_bytes());
            match u.rally_point {
                Some((rp, mode)) => {
                    unit_hasher.update(&[1, mode as u8]);
                    unit_hasher.update(&rp.x.to_raw().to_le_bytes());
                    unit_hasher.update(&rp.y.to_raw().to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            match u.rally_target {
                Some(rt) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&rt.index.to_le_bytes());
                    unit_hasher.update(&rt.generation.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&u.walk_phase_deg.to_le_bytes());
            unit_hasher.update(&u.rotor_angle_deg.to_le_bytes());
            unit_hasher.update(&u.extractor_pulse_deg.to_le_bytes());
            unit_hasher.update(&[
                u.shield_hit_flash_pct,
                u.work_beam_kind,
                u.bank_angle_q8.to_le_bytes()[0],
            ]);
            hash_unit_order(&mut unit_hasher, &u.order);
            unit_hasher.update(
                &u32::try_from(u.order_queue.len())
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
            for queued in &u.order_queue {
                hash_unit_order(&mut unit_hasher, queued);
            }
            unit_hasher.update(&u32::try_from(u.passengers.len()).unwrap_or(0).to_le_bytes());
            for &pid in &u.passengers {
                unit_hasher.update(&pid.index.to_le_bytes());
                unit_hasher.update(&pid.generation.to_le_bytes());
            }
            unit_hasher.update(&u32::try_from(u.turrets.len()).unwrap_or(0).to_le_bytes());
            for t in &u.turrets {
                unit_hasher.update(&t.weapon_id.0.to_le_bytes());
                unit_hasher.update(&t.local_angle.to_raw().to_le_bytes());
                unit_hasher.update(&t.world_angle.to_raw().to_le_bytes());
                unit_hasher.update(&t.reload_remaining.to_le_bytes());
                unit_hasher.update(&t.warmup_progress.to_le_bytes());
                unit_hasher.update(&[t.ramp_stage]);
                unit_hasher.update(&t.ramp_decay_ticks.to_le_bytes());
                unit_hasher.update(&t.ramp_warmup_ticks.to_le_bytes());
                unit_hasher.update(&[t.attachment.unwrap_or(u8::MAX)]);
                unit_hasher.update(&[t.assignment_ticks, u8::from(t.barrel_odd)]);
                unit_hasher.update(&t.reload_remaining_f32_bits.to_le_bytes());
                unit_hasher.update(&t.warmup_f32_bits.to_le_bytes());
                unit_hasher.update(&t.yaw_vel_f32_bits.to_le_bytes());
                unit_hasher.update(&t.idle_recenter_ticks.to_le_bytes());
                unit_hasher.update(&t.recoil_delay_f32_bits.to_le_bytes());
                if let Some((initial, duration)) = t.beam_ramp {
                    unit_hasher.update(b"ramp");
                    unit_hasher.update(&initial.to_le_bytes());
                    unit_hasher.update(&duration.to_le_bytes());
                }
                if let Some(bits) = t.aim_spread {
                    unit_hasher.update(b"spread");
                    unit_hasher.update(&bits.to_le_bytes());
                }
                if let Some((target, slot, lock)) = t.aim_lock {
                    unit_hasher.update(&target.index.to_le_bytes());
                    unit_hasher.update(&target.generation.to_le_bytes());
                    unit_hasher.update(&[slot.unwrap_or(u8::MAX)]);
                    unit_hasher.update(b"lock");
                    lock.hash_into(&mut unit_hasher);
                }
                for release in &t.pending_releases {
                    unit_hasher.update(b"release");
                    unit_hasher.update(&release.remaining_ticks.to_le_bytes());
                    unit_hasher.update(&release.beam_life.to_le_bytes());
                    unit_hasher.update(&[release.emitter, release.target_slot.unwrap_or(u8::MAX)]);
                    unit_hasher.update(&release.target.index.to_le_bytes());
                    unit_hasher.update(&release.target.generation.to_le_bytes());
                    unit_hasher.update(&release.aim_offset.x.to_raw().to_le_bytes());
                    unit_hasher.update(&release.aim_offset.y.to_raw().to_le_bytes());
                    if let Some(lock) = release.lock {
                        unit_hasher.update(b"lock");
                        lock.hash_into(&mut unit_hasher);
                    }
                    unit_hasher.update(&[
                        u8::from(release.energy_already_debited),
                        u8::from(release.latched_barrel_odd),
                    ]);
                }
                unit_hasher.update(&[u8::from(t.has_precise_angle)]);
                unit_hasher.update(&t.world_angle_f32_bits.to_le_bytes());
                unit_hasher.update(&[t.target_slot.unwrap_or(u8::MAX)]);
                unit_hasher.update(&[u8::from(t.aim_offset != Vec2Fx::ZERO)]);
                if t.aim_offset != Vec2Fx::ZERO {
                    unit_hasher.update(&t.aim_offset.x.to_raw().to_le_bytes());
                    unit_hasher.update(&t.aim_offset.y.to_raw().to_le_bytes());
                }
                unit_hasher.update(&t.recoil_offset.to_raw().to_le_bytes());
                unit_hasher.update(&[t.recoil_pct]);
                unit_hasher.update(&t.idle_sweep_timer_bits.to_le_bytes());
                unit_hasher.update(&t.idle_sweep_offset_bits.to_le_bytes());
                match t.last_beam_proj {
                    Some(pid) => {
                        unit_hasher.update(&[1]);
                        unit_hasher.update(&pid.index.to_le_bytes());
                        unit_hasher.update(&pid.generation.to_le_bytes());
                    }
                    None => {
                        unit_hasher.update(&[0]);
                    }
                }
                match t.target {
                    Some(tid) => {
                        unit_hasher.update(&[1]);
                        unit_hasher.update(&tid.index.to_le_bytes());
                        unit_hasher.update(&tid.generation.to_le_bytes());
                    }
                    None => {
                        unit_hasher.update(&[0]);
                    }
                }
            }
            unit_hasher.update(
                &u32::try_from(u.ability_cooldowns.len())
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
            for &cd in &u.ability_cooldowns {
                unit_hasher.update(&cd.to_le_bytes());
            }
        }
        unit_hasher.update(
            &u32::try_from(self.active_effects.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for w in self.wrecks.dense_slice() {
            unit_hasher.update(&w.creation_seq.to_le_bytes());
            unit_hasher.update(&w.id.index.to_le_bytes());
            unit_hasher.update(&w.id.generation.to_le_bytes());
            unit_hasher.update(&w.unit_type.0.to_le_bytes());
            unit_hasher.update(&w.pos.x.to_raw().to_le_bytes());
            unit_hasher.update(&w.pos.y.to_raw().to_le_bytes());
            unit_hasher.update(&w.heading.to_raw().to_le_bytes());
            unit_hasher.update(&w.remaining_credits.to_le_bytes());
            unit_hasher.update(&w.max_credits.to_le_bytes());
            unit_hasher.update(&w.decay_ticks.to_le_bytes());
        }
        unit_hasher.update(&[
            self.winner_team.map_or(u8::MAX, |t| t.0),
            u8::from(self.is_draw),
            u8::from(self.match_defeated),
        ]);
        match self.match_over_tick {
            Some(mt) => {
                unit_hasher.update(&[1]);
                unit_hasher.update(&mt.0.to_le_bytes());
            }
            None => {
                unit_hasher.update(&[0]);
            }
        }
        unit_hasher.update(&self.next_internal_order_id.to_le_bytes());
        unit_hasher.update(
            &u32::try_from(self.pending_death_heat.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for team_heat in &self.pending_death_heat {
            unit_hasher.update(&u32::try_from(team_heat.len()).unwrap_or(0).to_le_bytes());
            for &(tile, heat) in team_heat {
                unit_hasher.update(&tile.x.to_le_bytes());
                unit_hasher.update(&tile.y.to_le_bytes());
                unit_hasher.update(&heat.to_le_bytes());
            }
        }
        unit_hasher.update(
            &u32::try_from(self.pending_commands.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for (&cmd_tick, cmds) in &self.pending_commands {
            unit_hasher.update(&cmd_tick.0.to_le_bytes());
            unit_hasher.update(&u32::try_from(cmds.len()).unwrap_or(0).to_le_bytes());
            for sc in cmds {
                if let Ok(bytes) = postcard::to_stdvec(sc) {
                    unit_hasher.update(&u32::try_from(bytes.len()).unwrap_or(0).to_le_bytes());
                    unit_hasher.update(&bytes);
                }
            }
        }
        for &elim in &self.eliminated_teams {
            unit_hasher.update(&[u8::from(elim)]);
        }
        for &oop in &self.out_of_production_teams {
            unit_hasher.update(&[u8::from(oop)]);
        }
        for &had in &self.ever_had_units {
            unit_hasher.update(&[u8::from(had)]);
        }
        for &had_cc in &self.ever_had_command_center {
            unit_hasher.update(&[u8::from(had_cc)]);
        }
        for &inv in &self.team_invincible {
            unit_hasher.update(&[u8::from(inv)]);
        }
        for &frz in &self.team_ai_freeze_ticks {
            unit_hasher.update(&frz.to_le_bytes());
        }
        for wave in &self.active_nuke_waves {
            unit_hasher.update(&[wave.team.0, wave.source_owner.map_or(u8::MAX, |o| o.0)]);
            match wave.source {
                Some(src) => {
                    unit_hasher.update(&[1]);
                    unit_hasher.update(&src.index.to_le_bytes());
                    unit_hasher.update(&src.generation.to_le_bytes());
                }
                None => {
                    unit_hasher.update(&[0]);
                }
            }
            unit_hasher.update(&wave.age_ticks.to_le_bytes());
            unit_hasher.update(&wave.duration_ticks.to_le_bytes());
            unit_hasher.update(&wave.pos.x.to_raw().to_le_bytes());
            unit_hasher.update(&wave.pos.y.to_raw().to_le_bytes());
            unit_hasher.update(&wave.blast_radius.to_raw().to_le_bytes());
            unit_hasher.update(&wave.core_damage.to_le_bytes());
            unit_hasher.update(
                &u32::try_from(wave.already_hit.len())
                    .unwrap_or(0)
                    .to_le_bytes(),
            );
            for &hid in &wave.already_hit {
                unit_hasher.update(&hid.unit.index.to_le_bytes());
                unit_hasher.update(&hid.unit.generation.to_le_bytes());
                unit_hasher.update(&[hid.slot.unwrap_or(u8::MAX)]);
            }
            unit_hasher.update(&wave.born_tick.0.to_le_bytes());
            unit_hasher.update(&wave.impact_height_px.to_bits().to_le_bytes());
            unit_hasher.update(&[
                wave.area_domain as u8,
                u8::from(wave.friendly_fire),
                u8::from(wave.hits_underwater_always),
                u8::from(wave.defer_first_tick),
            ]);
            for &tid in &wave.already_hit_trees {
                unit_hasher.update(&tid.to_le_bytes());
            }
        }
        for &(pid, cid, ticks) in &self.recent_transport_exits {
            unit_hasher.update(b"rexit");
            unit_hasher.update(&pid.index.to_le_bytes());
            unit_hasher.update(&pid.generation.to_le_bytes());
            unit_hasher.update(&cid.index.to_le_bytes());
            unit_hasher.update(&cid.generation.to_le_bytes());
            unit_hasher.update(&[ticks]);
        }
        for &(uid, bstate) in self.bomber_states.iter().flatten() {
            unit_hasher.update(b"bomber");
            unit_hasher.update(&uid.index.to_le_bytes());
            unit_hasher.update(&uid.generation.to_le_bytes());
            unit_hasher.update(&bstate.approach_bearing_bits.to_le_bytes());
            unit_hasher.update(&[
                u8::from(bstate.retreating),
                u8::from(bstate.search_exhausted),
                u8::from(bstate.has_last_target_pos),
            ]);
            unit_hasher.update(&bstate.last_target_pos.x.to_raw().to_le_bytes());
            unit_hasher.update(&bstate.last_target_pos.y.to_raw().to_le_bytes());
        }
        for (uid, apath) in self.attack_paths.iter().flatten() {
            unit_hasher.update(b"apath");
            unit_hasher.update(&uid.index.to_le_bytes());
            unit_hasher.update(&uid.generation.to_le_bytes());
            unit_hasher.update(&apath.planned_target.x.to_raw().to_le_bytes());
            unit_hasher.update(&apath.planned_target.y.to_raw().to_le_bytes());
            unit_hasher.update(&apath.refresh_ticks.to_le_bytes());
            unit_hasher.update(&[u8::from(apath.pending_first_tick)]);
            unit_hasher.update(
                &u32::try_from(apath.nodes.len())
                    .unwrap_or_default()
                    .to_le_bytes(),
            );
            for node in &apath.nodes {
                unit_hasher.update(&node.x.to_raw().to_le_bytes());
                unit_hasher.update(&node.y.to_raw().to_le_bytes());
            }
        }
        for crash in &self.carrier_crashes {
            unit_hasher.update(&crash.creation_seq.to_le_bytes());
            unit_hasher.update(b"carrier-crash");
            unit_hasher.update(&[crash.domain as u8]);
            unit_hasher.update(&crash.unit_type.0.to_le_bytes());
            unit_hasher.update(&crash.heading.to_raw().to_le_bytes());
            for v in [
                crash.pos.x,
                crash.pos.y,
                crash.vel.x,
                crash.vel.y,
                crash.height_px,
                crash.fall_speed,
            ] {
                unit_hasher.update(&v.to_raw().to_le_bytes());
            }
            unit_hasher.update(&[
                crash.killer_team.map_or(u8::MAX, |t| t.0),
                u8::from(crash.killer.is_some()),
            ]);
            unit_hasher.update(
                &u32::try_from(crash.passengers.len())
                    .unwrap_or_default()
                    .to_le_bytes(),
            );
            for id in std::iter::once(crash.carrier)
                .chain(crash.killer)
                .chain(crash.passengers.iter().copied())
            {
                unit_hasher.update(&id.index.to_le_bytes());
                unit_hasher.update(&id.generation.to_le_bytes());
            }
        }
        if let Some(ref survival) = self.survival_state {
            survival.hash_into(&mut unit_hasher);
        }
        if !self.trees.is_empty() {
            unit_hasher.update(b"rw-trees-v1");
            for tree in &self.trees {
                unit_hasher.update(&tree.creation_seq.to_le_bytes());
                unit_hasher.update(&tree.id.to_le_bytes());
                hash_state(&mut unit_hasher, &tree.anchor);
                unit_hasher.update(&tree.pos.x.to_raw().to_le_bytes());
                unit_hasher.update(&tree.pos.y.to_raw().to_le_bytes());
                unit_hasher.update(&tree.hp.to_le_bytes());
                unit_hasher.update(&tree.hp_bits.to_le_bytes());
                unit_hasher.update(&tree.max_hp.to_le_bytes());
                unit_hasher.update(&tree.fall_angle_deg.to_le_bytes());
                unit_hasher.update(&tree.fall_angle_bits.to_le_bytes());
                unit_hasher.update(&[
                    u8::from(tree.felled),
                    tree.tree_type,
                    u8::from(tree.sub_type.is_some()),
                    tree.sub_type.unwrap_or_default(),
                ]);
            }
        }
        // SC-001: Always hash `ground_marks` and `emitters` in current digests even on treeless maps.
        unit_hasher.update(b"rw-marks-emitters-v1");
        unit_hasher.update(&(self.ground_marks.len() as u64).to_le_bytes());
        hash_state(&mut unit_hasher, &self.emitters);
        for mark in &self.ground_marks {
            unit_hasher.update(&mark.creation_seq.to_le_bytes());
            unit_hasher.update(&[mark.variation]);
            unit_hasher.update(&mark.width_px.to_le_bytes());
            unit_hasher.update(&mark.height_px.to_le_bytes());
            unit_hasher.update(&mark.x_bits.to_le_bytes());
            unit_hasher.update(&mark.y_bits.to_le_bytes());
            unit_hasher.update(&[mark.category as u8]);
        }
        let units = *unit_hasher.finalize().as_bytes();

        // Economy + production queues + AI directives digest.
        let mut econ_hasher = blake3::Hasher::new();
        econ_hasher.update(b"rw-econ-v3");
        econ_hasher.update(&self.executed_commands.to_le_bytes());
        for (idx, &credits) in self.team_credits.iter().enumerate() {
            econ_hasher.update(&u32::try_from(idx).unwrap_or(0).to_le_bytes());
            econ_hasher.update(&credits.to_le_bytes());
        }
        for (&pid, &credits) in &self.player_credits {
            econ_hasher.update(&[pid.0]);
            econ_hasher.update(&credits.0.to_le_bytes());
        }
        econ_hasher.update(
            &u32::try_from(self.config.player_income_multiplier_pct.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for (&player_raw, &mult_pct) in &self.config.player_income_multiplier_pct {
            econ_hasher.update(&[player_raw]);
            econ_hasher.update(&mult_pct.to_le_bytes());
        }
        econ_hasher.update(
            &u32::try_from(self.config.share_opt_out_players.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for &opt_out_player in &self.config.share_opt_out_players {
            econ_hasher.update(&[opt_out_player]);
        }
        econ_hasher.update(
            &u32::try_from(self.config.team_income_multiplier_pct.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for (&team_raw, &mult_pct) in &self.config.team_income_multiplier_pct {
            econ_hasher.update(&[team_raw]);
            econ_hasher.update(&mult_pct.to_le_bytes());
        }
        for (idx, dir) in self.ai_directives.iter().enumerate() {
            econ_hasher.update(&u32::try_from(idx).unwrap_or(0).to_le_bytes());
            econ_hasher.update(&[
                dir.posture as u8,
                dir.target_priority as u8,
                dir.preferred_domain.map_or(u8::MAX, |d| d as u8),
            ]);
            match dir.attack_sector {
                Some(t) => {
                    econ_hasher.update(&[1]);
                    econ_hasher.update(&t.x.to_le_bytes());
                    econ_hasher.update(&t.y.to_le_bytes());
                }
                None => {
                    econ_hasher.update(&[0]);
                }
            }
            match dir.defend_sector {
                Some(t) => {
                    econ_hasher.update(&[1]);
                    econ_hasher.update(&t.x.to_le_bytes());
                    econ_hasher.update(&t.y.to_le_bytes());
                }
                None => {
                    econ_hasher.update(&[0]);
                }
            }
            econ_hasher.update(&dir.updated_tick.0.to_le_bytes());
        }
        for u in self.units.dense_slice() {
            if !u.production_queue.is_empty() || u.upgrade.is_some() {
                econ_hasher.update(&u.id.index.to_le_bytes());
                econ_hasher.update(
                    &u32::try_from(u.production_queue.len())
                        .unwrap_or(u32::MAX)
                        .to_le_bytes(),
                );
                for item in &u.production_queue {
                    econ_hasher.update(&item.unit_type.0.to_le_bytes());
                    econ_hasher.update(&item.paid_credits.to_le_bytes());
                    econ_hasher.update(&item.progress_ticks.to_le_bytes());
                    econ_hasher.update(&item.total_ticks.to_le_bytes());
                    econ_hasher.update(&[u8::from(item.is_upgrade)]);
                    econ_hasher.update(&[u8::from(item.progress_bits.is_some())]);
                    if let Some(bits) = item.progress_bits {
                        econ_hasher.update(&bits.to_le_bytes());
                    }
                }
                econ_hasher.update(&[u8::from(u.upgrade.is_some())]);
                if let Some(upg) = u.upgrade {
                    econ_hasher.update(&upg.target_type.0.to_le_bytes());
                    econ_hasher.update(&upg.paid_credits.to_le_bytes());
                    econ_hasher.update(&upg.progress_ticks.to_le_bytes());
                    econ_hasher.update(&upg.total_ticks.to_le_bytes());
                }
            }
        }
        if !self.surrendered_players.is_empty() {
            econ_hasher.update(b"surrendered");
            for &p in &self.surrendered_players {
                econ_hasher.update(&[p.0]);
            }
        }
        let economy = *econ_hasher.finalize().as_bytes();

        // Projectiles digest.
        let mut proj_hasher = blake3::Hasher::new();
        proj_hasher.update(b"rw-projectiles-v4");
        self.projectiles.hash_allocator(&mut proj_hasher);
        hash_state(&mut proj_hasher, &self.retired_pod_sources);
        proj_hasher.update(&self.object_seq.to_le_bytes());
        for p in self.projectiles.dense_slice() {
            proj_hasher.update(&p.spawn_seq.to_le_bytes());
            // A0006/A0008: Hash `prev_pos` because snapshot visibility and AI threat queries
            // inspect the projectile's previous-tick segment.
            proj_hasher.update(&p.prev_pos.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.prev_pos.y.to_raw().to_le_bytes());
            proj_hasher.update(&[u8::from(p.apex_reached)]);
            proj_hasher.update(&p.drift_phase.unwrap_or(u16::MAX).to_le_bytes());
            proj_hasher.update(&[p.target_slot.unwrap_or(u8::MAX)]);
            proj_hasher.update(&p.tracking_offset.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.tracking_offset.y.to_raw().to_le_bytes());
            if let Some(beam) = p.beam {
                proj_hasher.update(b"beam");
                proj_hasher.update(&beam.mount.to_le_bytes());
                proj_hasher.update(&[beam.emitter, u8::from(beam.attached)]);
                proj_hasher.update(&beam.ramp_ticks.to_le_bytes());
                proj_hasher.update(&beam.attachment.to_le_bytes());
                proj_hasher.update(&beam.target_attachment.to_le_bytes());
                proj_hasher.update(&[
                    u8::from(beam.is_instant_reusable),
                    u8::from(beam.move_with_parent),
                    u8::from(beam.aim_feedback),
                ]);
                proj_hasher.update(&beam.sweep_phase_bits.to_le_bytes());
                proj_hasher.update(&beam.sweep_age_bits.to_le_bytes());
                proj_hasher.update(&beam.sweep_offset_x_bits.to_le_bytes());
                proj_hasher.update(&beam.sweep_offset_y_bits.to_le_bytes());
                proj_hasher.update(&beam.sweep_offset_px_bits.to_le_bytes());
                proj_hasher.update(&beam.sweep_offset_from_target_radius_bits.to_le_bytes());
                proj_hasher.update(&beam.sweep_speed_bits.to_le_bytes());
                proj_hasher.update(&beam.origin_z_px_bits.to_le_bytes());
            }
            if let Some(flight) = p.strategic_flight {
                for value in [
                    flight.acceleration,
                    flight.max_speed,
                    flight.move_height,
                    flight.apex,
                ] {
                    proj_hasher.update(&value.to_raw().to_le_bytes());
                }
                proj_hasher.update(&flight.expansion_ticks.to_le_bytes());
                proj_hasher.update(&[
                    u8::from(flight.fog_reveal_triggered),
                    u8::from(flight.f32_initialized),
                ]);
                proj_hasher.update(&flight.x_bits.to_le_bytes());
                proj_hasher.update(&flight.y_bits.to_le_bytes());
                proj_hasher.update(&flight.z_bits.to_le_bytes());
                proj_hasher.update(&flight.speed_bits.to_le_bytes());
            }
            if let Some(flight) = p.ground_flight {
                for value in flight
                    .pos
                    .into_iter()
                    .chain(flight.target)
                    .chain([flight.height])
                {
                    proj_hasher.update(&value.to_le_bytes());
                }
            }
            if let Some(pf) = self.get_pod_flight(p.id) {
                proj_hasher.update(b"podf");
                proj_hasher.update(&pf.spread_px_bits.to_le_bytes());
                for w in [
                    pf.x_bits,
                    pf.y_bits,
                    pf.height_bits,
                    pf.az_bits,
                    pf.speed_bits,
                    pf.max_speed_bits,
                    pf.accel_bits,
                    pf.life_bits,
                    pf.age_bits,
                    pf.turn_rate_bits,
                    pf.near_turn_rate_bits,
                    pf.ballistic_delay_bits,
                    pf.ballistic_apex_bits,
                    pf.aim_x_bits,
                    pf.aim_y_bits,
                    pf.wobble_phase_bits,
                ] {
                    proj_hasher.update(&w.to_le_bytes());
                }
                proj_hasher.update(&[u8::from(pf.apex_reached)]);
            }
            if let Some(bf) = self.get_binary_flight(p.id) {
                proj_hasher.update(b"binf");
                for w in [
                    bf.x_bits,
                    bf.y_bits,
                    bf.z_bits,
                    bf.w_bits,
                    bf.az_bits,
                    bf.speed_bits,
                    bf.max_speed_bits,
                    bf.accel_bits,
                    bf.aim_x_bits,
                    bf.aim_y_bits,
                    bf.aim_z_bits,
                    bf.life_bits,
                    bf.age_bits,
                    bf.turn_rate_bits,
                    bf.near_turn_rate_bits,
                    bf.delay_height_bits,
                    bf.apex_bits,
                    bf.descent_radius_sq_bits,
                    bf.fixed_arc_rate_bits,
                    bf.gravity_bits,
                    bf.true_gravity_bits,
                    bf.wobble_amp_bits,
                    bf.wobble_period_bits,
                    bf.wobble_phase_bits,
                ] {
                    proj_hasher.update(&w.to_le_bytes());
                }
                proj_hasher.update(&[
                    u8::from(bf.apex_reached),
                    u8::from(bf.target_ground),
                    u8::from(bf.has_arc),
                ]);
            }
            proj_hasher.update(&p.source_pos.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.source_pos.y.to_raw().to_le_bytes());
            proj_hasher.update(&p.source_creation_seq.to_le_bytes());
            proj_hasher.update(&p.source_rng_counter.to_le_bytes());
            proj_hasher.update(&[p.expiry_depth, u8::from(p.weapon_authored)]);
            proj_hasher.update(&p.id.index.to_le_bytes());
            proj_hasher.update(&p.id.generation.to_le_bytes());
            proj_hasher.update(&p.weapon_id.0.to_le_bytes());
            proj_hasher.update(&p.source.index.to_le_bytes());
            proj_hasher.update(&p.source.generation.to_le_bytes());
            proj_hasher.update(&[
                p.kind as u8,
                p.team.0,
                p.source_owner.map_or(u8::MAX, |o| o.0),
                u8::from(p.source_stealth),
                u8::from(p.source_submerged),
                u8::from(p.deflectable),
                u8::from(p.area_damage_no_falloff),
                u8::from(p.hits_submerged),
                u8::from(p.splash_hits_all_domains),
                u8::from(p.is_flame),
                u8::from(p.is_air_target_only),
                u8::from(p.friendly_fire),
            ]);
            proj_hasher.update(&p.damage.to_le_bytes());
            proj_hasher.update(&p.deflection_hp_centi.to_le_bytes());
            proj_hasher.update(&p.elapsed_ticks.to_le_bytes());
            proj_hasher.update(&p.speed.to_raw().to_le_bytes());
            proj_hasher.update(&p.splash_radius.to_raw().to_le_bytes());
            proj_hasher.update(&p.altitude.to_raw().to_le_bytes());
            proj_hasher.update(&p.shield_pierce_pct.to_le_bytes());
            proj_hasher.update(&p.building_damage_mult_pct.to_le_bytes());
            proj_hasher.update(&p.shield_damage_mult_pct.to_le_bytes());
            proj_hasher.update(&p.shield_defection_mult_pct.to_le_bytes());
            proj_hasher.update(&p.armour_ignore_amount.to_le_bytes());
            proj_hasher.update(&p.splash_damage.unwrap_or(-1).to_le_bytes());
            proj_hasher.update(&p.homing_turn_rate.to_le_bytes());
            proj_hasher.update(&p.origin_pos.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.origin_pos.y.to_raw().to_le_bytes());
            proj_hasher.update(&p.pos.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.pos.y.to_raw().to_le_bytes());
            proj_hasher.update(&p.vel.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.vel.y.to_raw().to_le_bytes());
            proj_hasher.update(&p.target_pos.x.to_raw().to_le_bytes());
            proj_hasher.update(&p.target_pos.y.to_raw().to_le_bytes());
            match p.target_unit {
                Some(tid) => {
                    proj_hasher.update(&[1]);
                    proj_hasher.update(&tid.index.to_le_bytes());
                    proj_hasher.update(&tid.generation.to_le_bytes());
                }
                None => {
                    proj_hasher.update(&[0]);
                }
            }
            match p.target_nuke {
                Some(nid) => {
                    proj_hasher.update(&[1]);
                    proj_hasher.update(&nid.index.to_le_bytes());
                    proj_hasher.update(&nid.generation.to_le_bytes());
                }
                None => {
                    proj_hasher.update(&[0]);
                }
            }
            match p.spawn_unit_on_impact {
                Some(ut) => {
                    proj_hasher.update(&[1]);
                    proj_hasher.update(&ut.0.to_le_bytes());
                    proj_hasher.update(&[match p.pod_stage {
                        None => 0,
                        Some(crate::projectile::PodStage::Launch) => 1,
                        Some(crate::projectile::PodStage::Terminal) => 2,
                    }]);
                }
                None => {
                    proj_hasher.update(&[0]);
                }
            }
            proj_hasher.update(&p.remaining_ticks.to_le_bytes());
        }
        let projectiles = *proj_hasher.finalize().as_bytes();

        // RNG digest.
        let mut rng_hasher = blake3::Hasher::new();
        rng_hasher.update(b"rw-rng-v1");
        rng_hasher.update(&self.seed.to_le_bytes());
        rng_hasher.update(&self.rng_samples.to_le_bytes());
        rng_hasher.update(&self.rng.get_word_pos().to_le_bytes());
        rng_hasher.update(&[u8::from(self.fog_dirty)]);
        let rng = *rng_hasher.finalize().as_bytes();

        SimChecksums::compute(
            self.tick,
            units,
            economy,
            projectiles,
            rng,
            self.mod_state_hash,
        )
    }

    /// Exports a full [`WorldRenderSnapshot`] for `rw-render`, `rw-ai`, and `rw-headless`.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "serializes all world subsystems into one self-contained snapshot"
    )]
    pub fn snapshot(&self) -> WorldRenderSnapshot {
        let mut units = Vec::with_capacity(self.units.len());
        let team_count = self.team_credits.len();
        let mut unit_counts = vec![0_u32; team_count];
        let mut struct_counts = vec![0_u32; team_count];

        for u in self.units.dense_slice() {
            // SC-003: Count team mobile units via `unit_counts_toward_cap` (deployed mobiles count
            // as units) and BEFORE skipping embarked passengers so `TeamSnapshot::unit_count`
            // matches `PlayerSnapshot::unit_count` and `team_unit_count`.
            let counts_as_unit = self.unit_counts_toward_cap(u);
            if counts_as_unit && let Some(slot) = unit_counts.get_mut(usize::from(u.team.0)) {
                *slot = slot.saturating_add(1);
            } else if !counts_as_unit
                && let Some(slot) = struct_counts.get_mut(usize::from(u.team.0))
            {
                *slot = slot.saturating_add(1);
            }
            if u.is_embarked() {
                continue;
            }
            let pct = if u.under_construction {
                let total = u.build_time_ticks.max(1);
                u8::try_from(u64::from(u.build_progress).saturating_mul(100) / u64::from(total))
                    .unwrap_or(100)
                    .min(100)
            } else {
                100
            };
            let mut turret_recoil_pct = [0_u8; 6];
            for (slot, t) in turret_recoil_pct.iter_mut().zip(u.turrets.iter()) {
                *slot = t.recoil_pct;
            }
            let profile = self.profile_for(u.unit_type);
            let nuke_charge_pct = if let Some(spec) = profile.nuke_spec {
                if u.stored_nukes > 0 {
                    100
                } else if u.nuke_build_queue > 0 {
                    u8::try_from(
                        u64::from(u.nuke_build_progress).saturating_mul(100)
                            / u64::from(spec.build_ticks.max(1)),
                    )
                    .unwrap_or(100)
                    .min(100)
                } else {
                    0
                }
            } else if let Some(spec) =
                self.effective_anti_nuke_spec(u.unit_type, u.modular_has_anti_nuke)
            {
                if u.stored_anti_nukes > 0 {
                    100
                } else if u.anti_nuke_build_queue > 0 {
                    u8::try_from(
                        u64::from(u.anti_nuke_build_progress).saturating_mul(100)
                            / u64::from(spec.build_ticks.max(1)),
                    )
                    .unwrap_or(100)
                    .min(100)
                } else {
                    0
                }
            } else {
                0
            };
            let is_moving = u.vel.length_sq_raw() > 16 || u.pos != u.prev_pos;
            let queued_waypoints = self.unit_waypoint_chain(u.id);
            let turrets = u
                .turrets
                .iter()
                .map(|t| TurretSnapshot {
                    weapon_id: t.weapon_id,
                    world_pos: t.world_pos,
                    world_angle: t.world_angle,
                    recoil_offset: t.recoil_offset,
                })
                .collect();
            let altitude = profile.rendered_altitude(u.altitude);
            units.push(UnitSnapshot {
                creation_seq: u.creation_seq,
                laser_active_ticks: u.laser_active_ticks,
                id: u.id,
                unit_type: u.unit_type,
                team: u.team,
                owner: u.owner,
                pos: u.pos,
                prev_pos: u.prev_pos,
                vel: u.vel,
                heading: u.heading,
                altitude,
                hp: u.hp,
                max_hp: u.max_hp,
                shield: u.shield,
                max_shield: u.max_shield,
                build_progress_pct: pct,
                is_structure: u.is_structure,
                is_stealth: u.is_stealth,
                is_submerged: u.is_submerged,
                is_deployed: u.is_deployed,
                afterburner_active: u.afterburner_ticks > 0,
                is_moving,
                move_domain: u.move_domain,
                stance: u.stance,
                active_order_id: u.active_order_id,
                has_active_order: !matches!(u.order, UnitOrder::Idle) || !u.order_queue.is_empty(),
                turrets,
                turret_recoil_pct,
                walk_phase_deg: u.walk_phase_deg,
                rotor_angle_deg: u.rotor_angle_deg,
                shield_hit_flash_pct: u.shield_hit_flash_pct,
                shield_hit_angle: u.shield_hit_angle,
                work_beam_target: u.work_beam_target,
                work_beam_kind: u.work_beam_kind,
                nuke_charge_pct,
                extractor_pulse_deg: u.extractor_pulse_deg,
                stored_nukes: u.stored_nukes,
                stored_anti_nukes: u.stored_anti_nukes,
                passenger_count: u16::try_from(u.passengers.len()).unwrap_or(u16::MAX),
                bank_angle_q8: u.bank_angle_q8,
                altitude_q8: UnitState::quantize_altitude(altitude),
                queued_waypoints,
                kills: u.kills,
                armour: profile.armour,
                energy: u.energy,
                energy_max: u.max_energy,
                modular_slots: *u.modular_slots,
            });
        }

        let projectiles = self
            .projectiles
            .dense_slice()
            .iter()
            .map(|p| ProjectileSnapshot {
                creation_seq: p.spawn_seq,
                apex_reached: p.apex_reached,
                id: p.id,
                weapon_id: p.weapon_id,
                kind: p.kind,
                team: p.team,
                source: p.source,
                source_stealth: p.source_stealth,
                source_submerged: p.source_submerged,
                source_pos: p.source_pos,
                pos: p.pos,
                prev_pos: p.prev_pos,
                vel: p.vel,
                target_pos: p.target_pos,
                splash_radius: p.splash_radius,
            })
            .collect();

        let wrecks = self
            .wrecks
            .dense_slice()
            .iter()
            .map(|w| WreckSnapshot {
                id: w.id,
                unit_type: w.unit_type,
                pos: w.pos,
                heading: w.heading,
                remaining_credits: w.remaining_credits,
                max_credits: w.max_credits,
            })
            .collect();

        let mut teams = Vec::with_capacity(team_count);
        let mut fog = Vec::with_capacity(team_count);
        for idx in 0..team_count {
            let Ok(tb) = u8::try_from(idx) else {
                continue;
            };
            let team = TeamId(tb);
            teams.push(TeamSnapshot {
                team,
                credits: self.team_credits(team),
                income_per_sec: self.total_team_income_per_sec(team),
                unit_count: unit_counts.get(idx).copied().unwrap_or(0),
                structure_count: struct_counts.get(idx).copied().unwrap_or(0),
                directive: self.ai_directives.get(idx).cloned().unwrap_or_default(),
            });
            if let Some(tf_snap) = self.fog.team_fog_snapshot(team) {
                fog.push(tf_snap);
            }
        }

        // P2SC-034: Single O(U) pass for per-player unit and structure counts using the same
        // `!unit_counts_toward_cap` classification as `TeamSnapshot::structure_count`.
        let mut player_struct_counts: BTreeMap<PlayerId, u32> = BTreeMap::new();
        for u in self.units.dense_slice() {
            if !self.unit_counts_toward_cap(u) {
                let entry = player_struct_counts.entry(u.owner).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        let players: Vec<crate::snapshot::PlayerSnapshot> = self
            .config
            .players
            .iter()
            .map(|slot| crate::snapshot::PlayerSnapshot {
                player: slot.id,
                team: slot.team,
                credits: self.player_credits(slot.id),
                income_per_sec: self.player_income_per_sec(slot.id),
                unit_count: self.player_unit_count(slot.id),
                structure_count: player_struct_counts.get(&slot.id).copied().unwrap_or(0),
                unit_and_queue_count: self.player_unit_and_queue_count(slot.id),
            })
            .collect();

        WorldRenderSnapshot {
            tick: self.tick,
            sim_clock_ms: self.sim_clock_ms,
            last_victory_check_ms: self.last_victory_check_ms,
            map_width: self.map.width,
            map_height: self.map.height,
            tile_size: self.map.tile_size,
            biome: self.map.biome,
            elevation_tactics: self.config.elevation_tactics,
            elevation: self.map.elevation.clone(),
            road_mask: self.map.road_mask.clone(),
            visual_material: self.map.visual_material.clone(),
            props: self.map.props.clone(),
            trees: self
                .trees
                .iter()
                .map(|t| crate::snapshot::TreeSnapshot {
                    id: t.id,
                    pos: t.pos,
                    hp: t.hp,
                    max_hp: t.max_hp,
                    felled: t.felled,
                    fall_angle_deg: t.fall_angle_deg,
                    tree_type: t.tree_type,
                    sub_type: t.sub_type,
                })
                .collect(),
            units,
            projectiles,
            wrecks,
            active_effects: self.active_effects.clone(),
            teams,
            players,
            fog,
            unit_cap_per_team: self.config.unit_cap_per_team,
            max_tech_level: self.game_mode_flags.tech_level_cap,
            active_spawns: self.player_spawn_tiles.values().copied().collect(),
            checksums: self.checksums(),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "central deterministic command router dispatching all SimCommand and PlayerCommand variants"
    )]
    fn apply_command(
        &mut self,
        cmd: &SimCommand,
        has_mod_sink: bool,
        events: &mut TickEvents,
    ) -> bool {
        match cmd {
            SimCommand::Player { player, command } => {
                let team = self.team_for_player(*player);
                return self.apply_player_command(*player, team, command, has_mod_sink, events);
            }
            SimCommand::MoveSquad {
                team,
                order_id,
                units,
                destination,
                policy,
                formation,
                queued,
                ..
            } => {
                self.handle_squad_move(
                    *team,
                    *order_id,
                    units,
                    *destination,
                    *policy,
                    *formation,
                    false,
                    *queued,
                    events,
                );
            }
            SimCommand::RefineRoute {
                team,
                order_id,
                units,
                waypoints,
                policy,
            } => {
                self.handle_refine_route(*team, *order_id, units, waypoints, *policy);
            }
            SimCommand::UpgradeStructure {
                team,
                structure,
                target_type,
            } => {
                self.handle_upgrade_structure(*team, *structure, *target_type);
            }
            SimCommand::RevertStructure { team, structure } => {
                self.handle_revert_structure(*team, *structure);
            }
            SimCommand::SellStructure { team, structure } => {
                self.handle_sell_structure(*team, *structure);
            }
            SimCommand::CancelUpgrade { team, structure } => {
                self.handle_cancel_upgrade(*team, *structure);
            }
            SimCommand::CancelConstruction { team, structure } => {
                self.handle_cancel_construction(*team, *structure);
            }
            SimCommand::RepairQueued {
                team,
                builders,
                target,
                queued,
            } => {
                self.handle_repair_command(
                    *team,
                    &selection(builders).collect::<Vec<_>>(),
                    *target,
                    *queued,
                );
            }
            SimCommand::ReclaimQueued {
                team,
                builders,
                point,
                queued,
            } => {
                self.handle_reclaim_command(
                    *team,
                    &selection(builders).collect::<Vec<_>>(),
                    *point,
                    *queued,
                );
            }
            SimCommand::SetRallyMode {
                team,
                factory,
                destination,
                mode,
            } => {
                let clamped = self.map.clamp_world_pos(*destination);
                let is_producer = self.units.get(*factory).is_some_and(|u| {
                    let p = self.profile_for(u.unit_type);
                    !p.can_produce.is_empty()
                        || matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                });
                if is_producer
                    && let Some(f) = self.units.get_mut(*factory)
                    && f.team == *team
                {
                    f.rally_point = Some((clamped, *mode));
                    f.rally_target = None;
                }
            }
            SimCommand::SetRallyTarget {
                team,
                factory,
                target,
            } => {
                let valid_target = self
                    .units
                    .get(*target)
                    .is_some_and(|t| t.team == *team && !t.is_embarked());
                let is_producer = self.units.get(*factory).is_some_and(|u| {
                    let p = self.profile_for(u.unit_type);
                    !p.can_produce.is_empty()
                        || matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                });
                if valid_target
                    && is_producer
                    && let Some(f) = self.units.get_mut(*factory)
                    && f.team == *team
                {
                    f.rally_target = Some(*target);
                    f.rally_point = None;
                }
            }
            SimCommand::TeamPing {
                team,
                player,
                point,
                kind,
            } => {
                if !self.is_player_observer(*player) {
                    events.pings.push(TeamPingEvent {
                        team: *team,
                        player: *player,
                        point: self.map.clamp_world_pos(*point),
                        kind: *kind,
                    });
                }
            }
            SimCommand::GuardQueued {
                team,
                units,
                target,
                queued,
            } => {
                for uid in selection(units) {
                    if self.units.get(uid).is_some_and(|u| {
                        u.team == *team
                            && !u.is_structure
                            && !u.is_embarked()
                            && !u.is_deployed
                            && u.deploy_transition_ticks == 0
                    }) {
                        self.assign_unit_order(
                            uid,
                            UnitOrder::Guard { target: *target },
                            None,
                            *queued,
                        );
                    }
                }
            }
            SimCommand::LoadTransportQueued {
                team,
                transport,
                passengers,
                queued,
            } => {
                self.handle_load_transport(*team, *transport, passengers, *queued);
            }
            SimCommand::UnloadTransportQueued {
                team,
                transport,
                destination,
                queued,
            } => {
                self.handle_unload_transport(*team, *transport, *destination, *queued);
            }
            SimCommand::QueueNukeMissile { team, silo, count } => {
                self.handle_queue_nuke_missile(*team, *silo, *count);
            }
            SimCommand::QueueAntiNuke {
                team,
                launcher,
                count,
            } => {
                self.handle_queue_anti_nuke(*team, *launcher, *count);
            }
            SimCommand::SetSubmerged {
                team,
                units,
                submerged,
            } => {
                self.handle_set_submerged(
                    *team,
                    &selection(units).collect::<Vec<_>>(),
                    *submerged,
                    events,
                );
            }
            SimCommand::AiDirectiveUpdate { team, directive } => {
                if let Some(slot) = self.ai_directives.get_mut(usize::from(team.0)) {
                    let mut updated = directive.clone();
                    updated.updated_tick = self.tick;
                    *slot = updated;
                }
            }
            SimCommand::SandboxSpawnUnit {
                team,
                owner,
                unit_type,
                pos,
                count,
            } => {
                let eff_owner = owner.unwrap_or_else(|| self.default_owner_for_team(*team));
                let n = (*count).max(1);
                for i in 0..n {
                    let jitter = Vec2Fx::new(
                        Fixed::from_int(i16::try_from(i % 8).unwrap_or(0)),
                        Fixed::from_int(i16::try_from(i / 8).unwrap_or(0)),
                    );
                    let spawn_pos = self.map.clamp_world_pos(*pos + jitter);
                    let _ = self.spawn_unit_internal_owned(
                        *team, eff_owner, *unit_type, spawn_pos, false, events,
                    );
                }
            }
            SimCommand::SandboxDestroyUnit { unit } => {
                if self.spatial.is_empty() && !self.units.is_empty() {
                    self.rebuild_spatial_grid();
                }
                self.destroy_unit(*unit, None, events);
            }
            SimCommand::SandboxGrantCredits { team, delta } => {
                let owner = self.default_owner_for_team(*team);
                self.add_player_credits(owner, *delta);
                Self::record_credit_earning(
                    events,
                    owner,
                    *team,
                    *delta,
                    crate::events::CreditEarningKind::SandboxGrant,
                );
            }
            SimCommand::SandboxSetTeam { unit, new_team } => {
                let _ = self.transfer_unit_team(*unit, *new_team, events);
            }
            SimCommand::SandboxRevealFog { team, enabled } => {
                self.fog.set_reveal_all(*team, *enabled);
                self.fog_dirty = true;
            }
            SimCommand::SandboxSetHealth { unit, hp, shield } => {
                if let Some(u) = self.units.get_mut(*unit) {
                    u.set_hp((*hp).clamp(1, u.max_hp));
                    if let Some(sh) = shield {
                        u.set_shield(*sh);
                    }
                }
            }
            SimCommand::SandboxCompleteConstruction { unit } => {
                let upgrade_info = self
                    .units
                    .get(*unit)
                    .and_then(|u| u.upgrade.map(|up| (u.unit_type, up.target_type)));
                if let Some(u) = self.units.get_mut(*unit)
                    && u.under_construction
                {
                    u.under_construction = false;
                    u.build_progress = u.build_time_ticks;
                    u.build_progress_bits = 1.0_f32.to_bits();
                    u.set_hp(u.max_hp);
                    u.set_shield(u.max_shield);
                    let completed_ev = UnitSpawnedEvent {
                        unit: u.id,
                        unit_type: u.unit_type,
                        team: u.team,
                        pos: u.pos,
                        under_construction: false,
                    };
                    let prod_ev = ProductionCompletedEvent {
                        producer: u.id,
                        builder: None,
                        pos: u.pos,
                        unit: u.id,
                        unit_type: u.unit_type,
                        team: u.team,
                        is_upgrade: false,
                    };
                    self.pending_spawn_events.push(completed_ev);
                    events.production_completed.push(prod_ev);
                    self.fog_dirty = true;
                } else if let Some((_cur_type, target_type)) = upgrade_info {
                    if let Some(u) = self.units.get_mut(*unit) {
                        u.production_queue.retain(|item| !item.is_upgrade);
                        u.upgrade = None;
                    }
                    self.complete_structure_upgrade_or_revert(*unit, target_type, events);
                }
                self.finish_sandbox_work(*unit, upgrade_info.is_some());
            }
            SimCommand::SandboxStockpileOrdnance { unit, count } => {
                let Some((utype, mod_anti_nuke)) = self
                    .units
                    .get(*unit)
                    .map(|u| (u.unit_type, u.modular_has_anti_nuke))
                else {
                    return false;
                };
                let nuke_spec = self.profile_for(utype).nuke_spec;
                let anti_nuke_spec = self.effective_anti_nuke_spec(utype, mod_anti_nuke);
                if let Some(u) = self.units.get_mut(*unit) {
                    if let Some(spec) = nuke_spec {
                        u.stored_nukes = u.stored_nukes.saturating_add(*count).min(spec.max_stored);
                    }
                    if mod_anti_nuke {
                        let max_slot = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored;
                        for s_idx in 0..6 {
                            if u.modular_slots[s_idx].kind == ModularSlotKind::AntiNuke
                                && u.modular_slot_work[s_idx].completed
                            {
                                let child = &mut u.modular_slot_children[s_idx];
                                child.stored_interceptors = child
                                    .stored_interceptors
                                    .saturating_add(*count)
                                    .min(max_slot);
                            }
                        }
                        u.sync_modular_slot_summary();
                    } else if let Some(spec) = anti_nuke_spec {
                        u.stored_anti_nukes = u
                            .stored_anti_nukes
                            .saturating_add(*count)
                            .min(spec.max_stored);
                    }
                }
            }
            SimCommand::ModularSlotAction {
                team,
                spider,
                slot_index,
                action,
            } => {
                let _ = self.handle_modular_slot_action(*team, *spider, *slot_index, *action);
            }
            SimCommand::SandboxBrush { pos, tool } => {
                if self.is_sandbox() {
                    self.apply_sandbox_brush(*pos, *tool, events);
                }
            }
            SimCommand::SandboxCycleAlliance { player } => {
                if self.is_sandbox() {
                    self.cycle_alliance(*player);
                }
            }
            SimCommand::SandboxKillAt { pos, radius } => {
                if self.spatial.is_empty() && !self.units.is_empty() {
                    self.rebuild_spatial_grid();
                }
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| !u.is_embarked() && pos.distance_sq_raw(u.pos) <= r_sq)
                    .map(|u| u.id)
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    self.destroy_unit(uid, None, events);
                }
            }
            SimCommand::SandboxDeleteAt { pos, radius } => {
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| !u.is_embarked() && pos.distance_sq_raw(u.pos) <= r_sq)
                    .map(|u| u.id)
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    // Administrative deletion retires descendants before their carriers.
                    let mut pending = vec![(uid, false)];
                    while let Some((id, visited)) = pending.pop() {
                        if !visited
                            && let Some(u) = self.units.get(id)
                            && !u.passengers.is_empty()
                        {
                            pending.push((id, true));
                            pending.extend(u.passengers.iter().rev().map(|&child| (child, false)));
                        } else {
                            self.remove_unit_without_wreck(id);
                        }
                    }
                }
            }
            SimCommand::SandboxCloneAt { pos, count } => {
                let max_r_raw = u128::from(Fixed::from_int(3).to_raw().unsigned_abs());
                let max_r_sq = max_r_raw.saturating_mul(max_r_raw);
                let nearest = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| !u.is_embarked() && pos.distance_sq_raw(u.pos) <= max_r_sq)
                    .min_by_key(|u| (pos.distance_sq_raw(u.pos), u.id))
                    .cloned();
                if let Some(src) = nearest {
                    let over_cliff = self.profile_for(src.unit_type).over_cliff;
                    let can_deploy = self.profile_for(src.unit_type).can_deploy;
                    let max_module_slots = self.profile_for(src.unit_type).max_module_slots;
                    let cloned_deployed = src.is_deployed && can_deploy;
                    let n = (*count).max(1);
                    for i in 0..n {
                        let jitter = Vec2Fx::new(
                            Fixed::from_int(1 + i16::try_from(i % 8).unwrap_or(0)),
                            Fixed::from_int(i16::try_from(i / 8).unwrap_or(0)),
                        );
                        let raw_pos = self.map.clamp_world_pos(src.pos + jitter);
                        let Some(spawn_pos) = self.find_nearest_passable_pos_near_ext(
                            raw_pos,
                            src.pos,
                            src.move_domain,
                            over_cliff,
                            8,
                        ) else {
                            continue;
                        };
                        if let Some(cloned_id) = self.spawn_unit_internal_owned(
                            src.team,
                            src.owner,
                            src.unit_type,
                            spawn_pos,
                            src.under_construction,
                            events,
                        ) {
                            if cloned_deployed {
                                // P4SC-002: Synchronize deployed `is_structure`, `radius`,
                                // `max_shield`, speed, and pathing obstacles BEFORE restoring
                                // shield balance.
                                self.apply_initial_deployed_state(cloned_id);
                            }
                            if let Some(cloned) = self.units.get_mut(cloned_id) {
                                cloned.max_hp = src.max_hp;
                                cloned.set_hp_f32_bits(src.hp_f32_bits());
                                if !cloned_deployed {
                                    cloned.max_shield = src.max_shield;
                                }
                                cloned.set_shield_balance(src.shield_balance());
                                cloned.under_construction = src.under_construction;
                                cloned.build_progress = src.build_progress;
                                cloned.build_progress_bits = src.build_progress_bits;
                                // P4SC-002: Reset transient in-flight work-queue transition timers
                                // on the empty-queue clone so clones are never soft-locked.
                                cloned.is_deployed = cloned_deployed;
                                cloned.deploy_transition_ticks = 0;
                                cloned.deploy_target_state = cloned_deployed;
                                cloned.is_submerged = src.is_submerged;
                                cloned.submerge_depth = src.submerge_depth;
                                cloned.submerge_target = src.submerge_target;
                                cloned.has_blink_upgrade = src.has_blink_upgrade;
                                cloned.blink_install_ticks = 0;
                                cloned.transform_ticks = 0;
                                cloned.transform_target_air = src.move_domain == MoveDomain::Air;
                                cloned.blink_cast_ticks = 0;
                                cloned.blink_target = None;
                                cloned.scout_bot_cast_ticks = 0;
                                cloned.scout_bot_target = None;
                                cloned.afterburner_ticks = 0;
                                cloned.bee_explode_ticks = 0;
                                cloned.action_move_locked = false;
                                if max_module_slots > 0 {
                                    // P4SC-002: Preserve completed installed modules cleanly
                                    // without cloning unpaid/in-progress child work queues.
                                    let limit = usize::from(max_module_slots).min(6);
                                    for s_idx in 0..limit {
                                        if src.modular_slots[s_idx].is_occupied()
                                            && src.modular_slot_work[s_idx].completed
                                        {
                                            cloned.modular_slots[s_idx] = src.modular_slots[s_idx];
                                            cloned.module_hp_bits[s_idx] =
                                                src.module_hp_bits[s_idx];
                                            cloned.modular_slot_work[s_idx] =
                                                crate::unit::ModularSlotWork::completed();
                                            cloned.modular_slot_income_timers[s_idx] =
                                                src.modular_slot_income_timers[s_idx];
                                            let dst_child =
                                                &mut cloned.modular_slot_children[s_idx];
                                            *dst_child = src.modular_slot_children[s_idx].clone();
                                            dst_child.build_fraction_bits = 1.0_f32.to_bits();
                                            dst_child.work_queue.clear();
                                            dst_child.queued_blink = None;
                                            dst_child.cooldown_until_ms = 0;
                                            dst_child.blink_cooldown_until_ms = 0;
                                            dst_child.took_damage_kind = None;
                                            dst_child.install_auto_trigger_pending = false;
                                            dst_child.target = None;
                                            dst_child.target_slot = None;
                                        }
                                    }
                                }
                                cloned.nano_warmup_ticks = src.nano_warmup_ticks;
                                cloned.nano_beam_active = src.nano_beam_active;
                                cloned.tool_motion = src.tool_motion;
                                cloned.alternate_exit = src.alternate_exit;
                                cloned.move_domain = src.move_domain;
                                cloned.turn_rate_per_tick = src.turn_rate_per_tick;
                                cloned.base_move_speed = src.base_move_speed;
                                cloned.move_speed = if cloned_deployed {
                                    Fixed::ZERO
                                } else {
                                    src.base_move_speed
                                };
                                cloned.altitude = src.altitude;
                                cloned.vertical_flight.clone_from(&src.vertical_flight);
                                cloned.set_energy_balance(src.energy_balance());
                                cloned.laser_energy_micros = src.laser_energy_micros;
                                cloned.laser_recharge = src.laser_recharge;
                                cloned.laser_recharging_to_full = src.laser_recharging_to_full;
                                cloned.stored_nukes = src.stored_nukes;
                                cloned.stored_anti_nukes = src.stored_anti_nukes;
                            }
                            if max_module_slots > 0 {
                                self.sync_modular_spider_state(cloned_id);
                            }
                            if cloned_deployed {
                                self.building_obstacles_dirty = true;
                                self.sync_pathing_building_obstacles();
                            }
                        }
                    }
                }
            }
            SimCommand::SandboxFinishQueueAt { pos, radius } => {
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| !u.is_embarked() && pos.distance_sq_raw(u.pos) <= r_sq)
                    .map(|u| u.id)
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    let Some((owner, under_c, upg_target)) = self.units.get(uid).map(|u| {
                        (
                            u.owner,
                            u.under_construction,
                            u.upgrade.map(|up| up.target_type),
                        )
                    }) else {
                        continue;
                    };
                    if under_c && let Some(u) = self.units.get_mut(uid) {
                        u.under_construction = false;
                        u.build_progress = u.build_time_ticks;
                        u.build_progress_bits = 1.0_f32.to_bits();
                        u.set_hp(u.max_hp);
                        u.set_shield(u.max_shield);
                        self.pending_spawn_events.push(UnitSpawnedEvent {
                            unit: u.id,
                            unit_type: u.unit_type,
                            team: u.team,
                            pos: u.pos,
                            under_construction: false,
                        });
                        events.production_completed.push(ProductionCompletedEvent {
                            producer: u.id,
                            builder: None,
                            pos: u.pos,
                            unit: u.id,
                            unit_type: u.unit_type,
                            team: u.team,
                            is_upgrade: false,
                        });
                        self.fog_dirty = true;
                    }
                    if let Some(target_type) = upg_target {
                        if let Some(u) = self.units.get_mut(uid) {
                            u.production_queue.retain(|item| !item.is_upgrade);
                            u.upgrade = None;
                        }
                        self.complete_structure_upgrade_or_revert(uid, target_type, events);
                    }
                    // Finish any in-progress Modular Spider slot builds/upgrades/reclaims.
                    let mut modular_refund = 0_i32;
                    let mut modular_changed = false;
                    let mut sandbox_blinks: Vec<(usize, Vec2Fx, rw_types::AbilityId)> = Vec::new();
                    if let Some(u) = self.units.get_mut(uid) {
                        for s_idx in 0..6 {
                            if !u.modular_slots[s_idx].is_occupied() {
                                continue;
                            }
                            if !u.modular_slot_work[s_idx].completed {
                                u.modular_slot_work[s_idx].completed = true;
                                u.modular_slot_work[s_idx].build_progress_ticks =
                                    ModularSlotKind::SELF_BUILD_TICKS;
                                u.modular_slot_children[s_idx].build_fraction_bits =
                                    1.0_f32.to_bits();
                                if u.modular_slots[s_idx].kind == ModularSlotKind::LaserDefense {
                                    u.modular_slot_children[s_idx].laser_energy_micros =
                                        crate::specs::MODULAR_SPIDER_LASER_SPEC.max_energy_micros;
                                }
                                modular_changed = true;
                            }
                            if let Some(qb) = u.modular_slot_children[s_idx].queued_blink.take() {
                                sandbox_blinks.push((s_idx, qb.target, qb.ability_id));
                                modular_changed = true;
                            }
                            let queue =
                                core::mem::take(&mut u.modular_slot_children[s_idx].work_queue);
                            let mut q_iter = queue.into_iter();
                            while let Some(item) = q_iter.next() {
                                match item.kind {
                                    crate::unit::ModularSlotQueueKind::Upgrade(target_kind) => {
                                        let old_slot = u.modular_slots[s_idx];
                                        let cur_hp = u.module_health(s_idx);
                                        #[expect(
                                            clippy::cast_precision_loss,
                                            reason = "module max HP <= 3000 is exact in binary32"
                                        )]
                                        let old_max = old_slot.max_hp as f32;
                                        #[expect(
                                            clippy::cast_precision_loss,
                                            reason = "module max HP <= 3000 is exact in binary32"
                                        )]
                                        let new_max = target_kind.max_hp() as f32;
                                        let scaled = if old_max > 0.0_f32 {
                                            (cur_hp / old_max) * new_max
                                        } else {
                                            new_max
                                        };
                                        let total_paid =
                                            old_slot.paid_cost.saturating_add(item.paid_credits);
                                        u.modular_slots[s_idx] =
                                            ModularSlotState::installed(target_kind, total_paid);
                                        u.set_module_health(s_idx, scaled);
                                        u.modular_slot_work[s_idx] = ModularSlotWork::completed();
                                        // I04: Drop and refund old-form queued actions on conversion.
                                        for remaining in q_iter {
                                            modular_refund = modular_refund
                                                .saturating_add(remaining.paid_credits);
                                        }
                                        modular_changed = true;
                                        break;
                                    }
                                    crate::unit::ModularSlotQueueKind::BuildInterceptor => {
                                        let cap =
                                            crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored;
                                        let c = &mut u.modular_slot_children[s_idx];
                                        c.stored_interceptors =
                                            c.stored_interceptors.saturating_add(1).min(cap);
                                        modular_changed = true;
                                    }
                                    crate::unit::ModularSlotQueueKind::ToggleAntiNuke => {
                                        let c = &mut u.modular_slot_children[s_idx];
                                        c.anti_nuke_disabled = !c.anti_nuke_disabled;
                                        modular_changed = true;
                                    }
                                    crate::unit::ModularSlotQueueKind::Reclaim => {
                                        let s = u.modular_slots[s_idx];
                                        modular_refund = modular_refund
                                            .saturating_add(s.kind.reclaim_refund(s.paid_cost));
                                        for remaining in q_iter {
                                            modular_refund = modular_refund
                                                .saturating_add(remaining.paid_credits);
                                        }
                                        u.modular_slots[s_idx] = ModularSlotState::empty();
                                        u.module_hp_bits[s_idx] = 0;
                                        u.modular_slot_work[s_idx] = ModularSlotWork::idle();
                                        u.modular_slot_income_timers[s_idx] = 0;
                                        let c = &mut u.modular_slot_children[s_idx];
                                        c.build_fraction_bits = 0;
                                        c.income_timer_bits = 0;
                                        c.reset_module_runtime_state();
                                        modular_changed = true;
                                        break;
                                    }
                                }
                            }
                            if u.modular_slots[s_idx].is_occupied() {
                                u.modular_slot_work[s_idx] = ModularSlotWork::completed();
                            }
                        }
                    }
                    if modular_refund > 0 {
                        self.add_player_credits(owner, modular_refund);
                    }
                    if modular_changed {
                        self.sync_modular_spider_state(uid);
                    }
                    for (s_idx, target, ability_id) in sandbox_blinks {
                        self.dispatch_modular_blink_cast(uid, owner, s_idx, target, ability_id);
                    }
                    self.finish_sandbox_work(uid, upg_target.is_some());
                    self.finish_factory_queue(uid, events);
                }
            }
            SimCommand::SandboxDropNuke { pos, team } => {
                let clamped = self.map.clamp_world_pos(*pos);
                self.spawn_sandbox_drop_nuke(*team, clamped);
            }
            SimCommand::SandboxSetInvincible { team, enabled } => {
                if let Some(t) = team {
                    if let Some(slot) = self.team_invincible.get_mut(usize::from(t.0)) {
                        *slot = *enabled;
                    }
                } else {
                    self.team_invincible.fill(*enabled);
                }
            }
            SimCommand::SandboxSetFreezeAi { team, ticks } => {
                if let Some(t) = team {
                    if let Some(slot) = self.team_ai_freeze_ticks.get_mut(usize::from(t.0)) {
                        *slot = *ticks;
                    }
                } else {
                    self.team_ai_freeze_ticks.fill(*ticks);
                }
            }
            SimCommand::SandboxSetUnitTeamAt {
                pos,
                radius,
                new_team,
            } => {
                let r_raw = u128::from((*radius).max(Fixed::ZERO).to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| !u.is_embarked() && pos.distance_sq_raw(u.pos) <= r_sq)
                    .map(|u| u.id)
                    .collect();
                targets.sort_unstable();
                for uid in targets {
                    let _ = self.transfer_unit_team(uid, *new_team, events);
                }
            }
        }
        false
    }

    fn command_counts_as_executed(&self, cmd: &SimCommand) -> bool {
        if let SimCommand::Player { player, .. } = cmd
            && (self.is_player_observer(*player) || self.has_surrendered(*player))
        {
            return false;
        }
        true
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all rw_types::PlayerCommand variants cleanly"
    )]
    fn apply_player_command(
        &mut self,
        player: PlayerId,
        team: TeamId,
        command: &PlayerCommand,
        has_mod_sink: bool,
        events: &mut TickEvents,
    ) -> bool {
        // Passive spectators / MCP observers and surrendered players may never mutate gameplay state (N12).
        if self.is_player_observer(player) || self.has_surrendered(player) {
            return false;
        }
        let filter_owned = |ids: &[UnitId]| -> Vec<UnitId> {
            selection(ids)
                .filter(|&uid| {
                    self.units
                        .get(uid)
                        .is_some_and(|u| self.player_can_control_unit(player, team, u))
                })
                .collect()
        };
        let can_control = |uid: UnitId| -> bool {
            self.units
                .get(uid)
                .is_some_and(|u| self.player_can_control_unit(player, team, u))
        };
        match command {
            PlayerCommand::Move {
                order_id,
                units,
                destination,
                policy,
                queued,
            } => {
                let allowed = filter_owned(units);
                if allowed.is_empty() {
                    return false;
                }
                let formation = allowed
                    .first()
                    .and_then(|&id| self.units.get(id))
                    .map_or(Formation::Default, |u| u.formation);
                self.handle_squad_move(
                    team,
                    *order_id,
                    &allowed,
                    *destination,
                    *policy,
                    formation,
                    false,
                    *queued,
                    events,
                );
            }
            PlayerCommand::AttackMove {
                order_id,
                units,
                destination,
                policy,
                queued,
            } => {
                let allowed = filter_owned(units);
                if allowed.is_empty() {
                    return false;
                }
                let formation = allowed
                    .first()
                    .and_then(|&id| self.units.get(id))
                    .map_or(Formation::Default, |u| u.formation);
                self.handle_squad_move(
                    team,
                    *order_id,
                    &allowed,
                    *destination,
                    *policy,
                    formation,
                    true,
                    *queued,
                    events,
                );
            }
            PlayerCommand::Patrol {
                units,
                destination,
                queued,
            } => {
                let clamped_dest = self.map.clamp_world_pos(*destination);
                for uid in selection(units) {
                    let Some((domain, over_cliff, ok)) = self.units.get(uid).map(|u| {
                        (
                            u.move_domain,
                            self.profile_for(u.unit_type).over_cliff,
                            self.player_can_control_unit(player, team, u)
                                && !u.is_structure
                                && !u.is_embarked()
                                && !u.is_deployed
                                && u.deploy_transition_ticks == 0,
                        )
                    }) else {
                        continue;
                    };
                    if ok {
                        // Snap impassable Patrol targets to nearest passable tile for this domain.
                        let snapped_dest =
                            if self.is_pos_passable_ext(clamped_dest, domain, over_cliff) {
                                clamped_dest
                            } else {
                                self.find_nearest_passable_pos_near_ext(
                                    clamped_dest,
                                    clamped_dest,
                                    domain,
                                    over_cliff,
                                    16,
                                )
                                .unwrap_or(clamped_dest)
                            };
                        self.assign_unit_order(
                            uid,
                            UnitOrder::Patrol {
                                waypoints: vec![snapped_dest],
                                waypoint_idx: 0,
                            },
                            None,
                            *queued,
                        );
                    }
                }
            }
            PlayerCommand::Stop { units } => {
                let allowed = filter_owned(units);
                for uid in allowed {
                    if let Some(u) = self.units.get_mut(uid) {
                        u.clear_orders();
                        u.anchor_pos = u.pos;
                        for t in &mut u.turrets {
                            t.pending_releases.clear();
                            t.aim_lock = None;
                            t.assignment_ticks = 0;
                            t.target = None;
                            t.target_slot = None;
                        }
                        u.primary_target = None;
                        u.primary_target_slot = None;
                    }
                    self.clear_bomber_state(uid);
                }
            }
            PlayerCommand::AttackAttachment {
                units,
                target,
                slot,
                generation,
                queued,
            } => {
                let Some(pos) = self.attachment_target(team, *target, *slot, *generation) else {
                    return false;
                };
                let mut issued = false;
                for uid in selection(units) {
                    if self.units.get(uid).is_some_and(|u| {
                        self.player_can_control_unit(player, team, u) && !u.is_embarked()
                    }) {
                        self.assign_unit_order(
                            uid,
                            UnitOrder::AttackAttachment {
                                target: *target,
                                slot: *slot,
                                generation: *generation,
                            },
                            None,
                            *queued,
                        );
                        issued = true;
                    }
                }
                if issued {
                    self.emit_visual_effect(
                        VisualEffectKind::OrderRipple {
                            team,
                            pos,
                            kind: OrderRippleKind::Attack,
                        },
                        24,
                        Some(team),
                        false,
                        events,
                    );
                }
            }
            PlayerCommand::AttackTarget {
                units,
                target,
                queued,
            } => {
                if self
                    .units
                    .get(*target)
                    .is_none_or(|t| !Self::are_teams_hostile(team, t.team))
                {
                    return false;
                }
                let mut ordered_any = false;
                for uid in selection(units) {
                    if self.units.get(uid).is_some_and(|u| {
                        self.player_can_control_unit(player, team, u) && !u.is_embarked()
                    }) {
                        self.assign_unit_order(
                            uid,
                            UnitOrder::AttackTarget { target: *target },
                            None,
                            *queued,
                        );
                        ordered_any = true;
                    }
                }
                if ordered_any
                    && self.unit_visibility(team, *target) == UnitVisibility::Visible
                    && let Some(t_pos) = self.units.get(*target).map(|u| u.pos)
                {
                    self.emit_visual_effect(
                        VisualEffectKind::OrderRipple {
                            team,
                            pos: t_pos,
                            kind: OrderRippleKind::Attack,
                        },
                        20,
                        Some(team),
                        false,
                        events,
                    );
                }
            }
            PlayerCommand::Guard { units, target } => {
                for uid in selection(units) {
                    if self.units.get(uid).is_some_and(|u| {
                        self.player_can_control_unit(player, team, u)
                            && !u.is_structure
                            && !u.is_embarked()
                            && !u.is_deployed
                            && u.deploy_transition_ticks == 0
                    }) {
                        self.assign_unit_order(
                            uid,
                            UnitOrder::Guard { target: *target },
                            None,
                            false,
                        );
                    }
                }
            }
            PlayerCommand::BuildStructure {
                builders,
                structure_type,
                tile,
                queued,
            } => {
                let allowed = filter_owned(builders);
                if !allowed.is_empty() {
                    self.handle_build_structure(
                        player,
                        team,
                        &allowed,
                        *structure_type,
                        *tile,
                        *queued,
                        events,
                    );
                }
            }
            PlayerCommand::QueueProduction {
                factory,
                unit_type,
                count,
            } => {
                if can_control(*factory) {
                    self.handle_queue_production(team, *factory, *unit_type, *count);
                }
            }
            PlayerCommand::CancelProduction {
                factory,
                slot_index,
            } => {
                if can_control(*factory) {
                    self.handle_cancel_production(team, *factory, *slot_index);
                }
            }
            PlayerCommand::SetRally {
                factory,
                destination,
            } => {
                let clamped = self.map.clamp_world_pos(*destination);
                let is_producer = self.units.get(*factory).is_some_and(|u| {
                    let p = self.profile_for(u.unit_type);
                    !p.can_produce.is_empty()
                        || matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                });
                if is_producer
                    && can_control(*factory)
                    && let Some(f) = self.units.get_mut(*factory)
                {
                    f.rally_point = Some((clamped, RallyMode::Move));
                    f.rally_target = None;
                }
            }
            PlayerCommand::SetRallyMode {
                factory,
                destination,
                mode,
            } => {
                let clamped = self.map.clamp_world_pos(*destination);
                let is_producer = self.units.get(*factory).is_some_and(|u| {
                    let p = self.profile_for(u.unit_type);
                    !p.can_produce.is_empty()
                        || matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                });
                if is_producer
                    && can_control(*factory)
                    && let Some(f) = self.units.get_mut(*factory)
                {
                    f.rally_point = Some((clamped, *mode));
                    f.rally_target = None;
                }
            }
            PlayerCommand::SetRallyTarget { factory, target } => {
                let valid_target = self
                    .units
                    .get(*target)
                    .is_some_and(|t| t.team == team && !t.is_embarked());
                let is_producer = self.units.get(*factory).is_some_and(|u| {
                    let p = self.profile_for(u.unit_type);
                    !p.can_produce.is_empty()
                        || matches!(p.role, UnitRole::Factory | UnitRole::CommandCenter)
                });
                if valid_target
                    && is_producer
                    && can_control(*factory)
                    && let Some(f) = self.units.get_mut(*factory)
                {
                    f.rally_target = Some(*target);
                    f.rally_point = None;
                }
            }
            PlayerCommand::TeamPing { point, kind } => {
                events.pings.push(TeamPingEvent {
                    team,
                    player,
                    point: self.map.clamp_world_pos(*point),
                    kind: *kind,
                });
            }
            PlayerCommand::GuardQueued {
                units,
                target,
                queued,
            } => {
                for uid in selection(units) {
                    if self.units.get(uid).is_some_and(|u| {
                        self.player_can_control_unit(player, team, u)
                            && !u.is_structure
                            && !u.is_embarked()
                            && !u.is_deployed
                            && u.deploy_transition_ticks == 0
                    }) {
                        self.assign_unit_order(
                            uid,
                            UnitOrder::Guard { target: *target },
                            None,
                            *queued,
                        );
                    }
                }
            }
            PlayerCommand::LoadTransportQueued {
                transport,
                passengers,
                queued,
            } => {
                let allowed = filter_owned(passengers);
                if !allowed.is_empty() {
                    self.handle_load_transport(team, *transport, &allowed, *queued);
                }
            }
            PlayerCommand::UnloadTransportNow { transports }
            | PlayerCommand::CancelUnloadTransport { transports } => {
                let start = matches!(command, PlayerCommand::UnloadTransportNow { .. });
                for id in filter_owned(transports) {
                    self.set_unloading(id, start);
                }
            }
            PlayerCommand::UnloadTransportQueued {
                transport,
                destination,
                queued,
            } => {
                if can_control(*transport) {
                    self.handle_unload_transport(team, *transport, *destination, *queued);
                }
            }
            PlayerCommand::SetFormation { units, formation } => {
                let allowed = filter_owned(units);
                for uid in allowed {
                    if let Some(u) = self.units.get_mut(uid) {
                        u.formation = *formation;
                    }
                }
            }
            PlayerCommand::SetStance { units, stance } => {
                let allowed = filter_owned(units);
                let cease_fire = !Self::stance_allows_combat(*stance);
                for uid in allowed {
                    if let Some(u) = self.units.get_mut(uid) {
                        u.stance = *stance;
                        u.anchor_pos = u.pos;
                        if cease_fire {
                            for t in &mut u.turrets {
                                t.target = None;
                                t.target_slot = None;
                                t.aim_lock = None;
                                t.pending_releases.clear();
                                t.assignment_ticks = 0;
                            }
                        }
                    }
                }
            }
            PlayerCommand::BlinkFromSlot {
                spider,
                slot,
                destination,
            } => {
                let Some(u) = self.units.get(*spider) else {
                    return false;
                };
                let Some((_, ab)) = self.modular_blink_ability_info(u.unit_type) else {
                    return false;
                };
                let owner = u.owner;
                if !self.player_can_control_unit(player, team, u)
                    || self.action_availability(*spider, ab.id, Some(*destination), Some(*slot))
                        != ActionAvailability::Valid
                    || (ab.energy_cost > 0 && !self.try_spend_player_credits(owner, ab.energy_cost))
                {
                    return false;
                }
                self.apply_native_ability(
                    team,
                    *spider,
                    &ab,
                    Some(*destination),
                    Some(*slot),
                    events,
                );
                events.abilities.push(AbilityUsedEvent {
                    caster: *spider,
                    caster_team: team,
                    ability: ab.id,
                    parameters: ab.parameters(),
                    target_point: Some(*destination),
                    target_unit: None,
                });
            }
            PlayerCommand::UseAbility {
                units,
                ability,
                target_point,
                target_unit,
            } => {
                let Some(ab_proto) = self.ability(*ability).cloned() else {
                    return false;
                };
                let mut ordered;
                let single_unit_at_a_time = matches!(
                    ab_proto.effect_kind(),
                    rw_types::AbilityEffect::Blink | rw_types::AbilityEffect::LaunchNuke
                );
                let candidates = if single_unit_at_a_time {
                    ordered = units.clone();
                    ordered.sort_unstable();
                    &ordered
                } else {
                    units
                };
                for uid in selection(candidates) {
                    let Some((u_ok, u_owner, u_type, u_under, u_embarked)) =
                        self.units.get(uid).map(|u| {
                            (
                                self.player_can_control_unit(player, team, u),
                                u.owner,
                                u.unit_type,
                                u.under_construction,
                                u.is_embarked(),
                            )
                        })
                    else {
                        continue;
                    };
                    if !u_ok || u_under || u_embarked {
                        continue;
                    }
                    let ab_idx = self.unit_abilities(u_type).position(|a| a.id == *ability);
                    let Some(slot_idx) = ab_idx else {
                        continue;
                    };
                    // Only baked abilities have cooldown slots. Native actions
                    // such as Explode track their own cast state. Modular Spider Blink and
                    // per-socket install/upgrade/reclaim actions enforce child-local cooldowns
                    // inside `can_activate_ability` without parent-wide lockouts (`B02`, `P4SC-003`).
                    let effect = ab_proto.effect_kind();
                    let has_modular_slots = self.profile_for(u_type).max_module_slots > 0;
                    let bypass_parent_cooldown = has_modular_slots
                        && (effect == rw_types::AbilityEffect::Blink
                            || is_modular_slot_ability_effect(effect));
                    let ready =
                        bypass_parent_cooldown || self.is_unit_ability_ready_ms(uid, slot_idx);
                    if !ready {
                        continue;
                    }
                    if !self.can_activate_ability(uid, &ab_proto, *target_point, has_mod_sink) {
                        continue;
                    }
                    if ab_proto.energy_cost > 0
                        && !self.try_spend_player_credits(u_owner, ab_proto.energy_cost)
                    {
                        continue;
                    }
                    self.apply_native_ability(team, uid, &ab_proto, *target_point, None, events);
                    // T04 / P4SC-003: Instant abilities start their millisecond cooldown upon
                    // immediate completion; queued actions start cooldown on queue completion;
                    // conversions and modular socket actions carry zero parent-wide cooldown.
                    let start_now = !is_modular_slot_ability_effect(effect)
                        && !matches!(
                            effect,
                            rw_types::AbilityEffect::DeployToggle
                                | rw_types::AbilityEffect::Transform
                                | rw_types::AbilityEffect::SubmergeToggle
                                | rw_types::AbilityEffect::InstallBlink
                                | rw_types::AbilityEffect::SpawnPods
                                | rw_types::AbilityEffect::BugBeeExplode
                                | rw_types::AbilityEffect::LaunchNuke
                                | rw_types::AbilityEffect::Revert
                                | rw_types::AbilityEffect::Blink
                        );
                    if start_now {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "cooldown tick counts fit cleanly in binary32"
                        )]
                        let cd_secs = ab_proto.cooldown_ticks as f32 / 60.0_f32;
                        let cd_ms = crate::actions::cooldown_duration_ms(cd_secs);
                        self.start_ability_cooldown_ms(uid, *ability, cd_ms);
                    }
                    events.abilities.push(AbilityUsedEvent {
                        caster: uid,
                        caster_team: team,
                        ability: *ability,
                        parameters: ab_proto.parameters(),
                        target_point: *target_point,
                        target_unit: *target_unit,
                    });
                    if single_unit_at_a_time {
                        break;
                    }
                }
            }
            PlayerCommand::Repair { builders, target } => {
                let allowed = filter_owned(builders);
                if !allowed.is_empty() {
                    self.handle_repair_command(team, &allowed, *target, false);
                }
            }
            PlayerCommand::Reclaim { builders, point } => {
                let allowed = filter_owned(builders);
                if !allowed.is_empty() {
                    self.handle_reclaim_command(team, &allowed, *point, false);
                }
            }
            PlayerCommand::LoadTransport {
                transport,
                passengers,
            } => {
                let allowed = filter_owned(passengers);
                if !allowed.is_empty() {
                    self.handle_load_transport(team, *transport, &allowed, false);
                }
            }
            PlayerCommand::UnloadTransport {
                transport,
                destination,
            } => {
                if can_control(*transport) {
                    self.handle_unload_transport(team, *transport, *destination, false);
                }
            }
            PlayerCommand::LaunchNuke { silo, target } => {
                if can_control(*silo) && self.nukes_allowed() && self.config.nukes_enabled {
                    let _ = self.handle_launch_nuke(team, *silo, *target, events);
                }
            }
            PlayerCommand::RefineRoute {
                order_id,
                units,
                waypoints,
                policy,
            } => {
                let allowed = if units.is_empty() {
                    self.units
                        .dense_slice()
                        .iter()
                        .filter(|u| {
                            self.player_can_control_unit(player, team, u)
                                && u.active_order_id == Some(*order_id)
                        })
                        .map(|u| u.id)
                        .collect()
                } else {
                    filter_owned(units)
                };
                if !allowed.is_empty() {
                    self.handle_refine_route(team, *order_id, &allowed, waypoints, *policy);
                }
            }
            PlayerCommand::MoveSquad {
                order_id,
                units,
                destination,
                policy,
                formation,
                queued,
            } => {
                let allowed = filter_owned(units);
                if !allowed.is_empty() {
                    self.handle_squad_move(
                        team,
                        *order_id,
                        &allowed,
                        *destination,
                        *policy,
                        *formation,
                        false,
                        *queued,
                        events,
                    );
                }
            }
            PlayerCommand::UpgradeStructure {
                structure,
                target_type,
            } => {
                if can_control(*structure) {
                    self.handle_upgrade_structure(team, *structure, *target_type);
                }
            }
            PlayerCommand::RevertStructure { structure } => {
                if can_control(*structure) {
                    self.handle_revert_structure(team, *structure);
                }
            }
            PlayerCommand::SellStructure { structure } => {
                if can_control(*structure) {
                    self.handle_sell_structure(team, *structure);
                }
            }
            PlayerCommand::CancelUpgrade { structure } => {
                if can_control(*structure) {
                    self.handle_cancel_upgrade(team, *structure);
                }
            }
            PlayerCommand::CancelConstruction { structure } => {
                if can_control(*structure) {
                    self.handle_cancel_construction(team, *structure);
                }
            }
            PlayerCommand::QueueNukeMissile { silo, count } => {
                if can_control(*silo) {
                    self.handle_queue_nuke_missile(team, *silo, *count);
                }
            }
            PlayerCommand::QueueAntiNuke { launcher, count } => {
                if can_control(*launcher) {
                    self.handle_queue_anti_nuke(team, *launcher, *count);
                }
            }
            PlayerCommand::SetSubmerged { units, submerged } => {
                let allowed = filter_owned(units);
                if !allowed.is_empty() {
                    self.handle_set_submerged(team, &allowed, *submerged, events);
                }
            }
            PlayerCommand::Surrender => {
                // Scope strictly to the surrendering player's own units (never allied teammates!)
                // and suppress death-nukes so conceding cannot nuke friendly bases.
                let registered_non_observer = self.config.players.iter().any(|slot| {
                    slot.id == player && slot.control != rw_types::PlayerControl::Observer
                });
                if !registered_non_observer || self.surrendered_players.contains(&player) {
                    return false;
                }
                let team_has_live_units = self
                    .units
                    .dense_slice()
                    .iter()
                    .any(|u| u.team == team && u.is_alive_hp());
                let owned_units: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| u.owner == player)
                    .map(|u| u.id)
                    .collect();
                // SA002/ECC030: Safely disembark allied (non-conceding) passengers before
                // destroying the surrendering player's carriers so teammates' cargo survives.
                for &cid in &owned_units {
                    let Some((c_pos, allied_cargo)) = self.units.get(cid).map(|c| {
                        let allied: Vec<UnitId> = c
                            .passengers
                            .iter()
                            .copied()
                            .filter(|&pid| self.units.get(pid).is_some_and(|p| p.owner != player))
                            .collect();
                        (c.pos, allied)
                    }) else {
                        continue;
                    };
                    if allied_cargo.is_empty() {
                        continue;
                    }
                    if let Some(c) = self.units.get_mut(cid) {
                        c.passengers.retain(|pid| !allied_cargo.contains(pid));
                    }
                    let carrier_tile = self.map.clamp_tile(self.map.world_to_tile(c_pos));
                    for pid in allied_cargo {
                        let p_info = self
                            .units
                            .get(pid)
                            .map(|p| (p.move_domain, self.profile_for(p.unit_type).over_cliff));
                        let drop_pos = p_info
                            .and_then(|(dom, cliff)| {
                                self.find_nearest_passable_tile_within_ext(
                                    carrier_tile,
                                    dom,
                                    cliff,
                                    4,
                                )
                            })
                            .map_or(c_pos, |t| self.map.tile_to_world_center(t));
                        self.detach_cargo(pid, drop_pos);
                    }
                }
                let had_units = !owned_units.is_empty();
                for uid in owned_units {
                    self.destroy_unit_inner(uid, None, false, events);
                }
                let newly_surrendered = self.surrendered_players.insert(player);
                self.owner_history.entry(player).or_default().wiped_out = true;
                return had_units
                    || (newly_surrendered && self.config.shared_control && team_has_live_units);
            }
            PlayerCommand::RepairQueued {
                builders,
                target,
                queued,
            } => {
                let allowed = filter_owned(builders);
                if !allowed.is_empty() {
                    self.handle_repair_command(team, &allowed, *target, *queued);
                }
            }
            PlayerCommand::ReclaimQueued {
                builders,
                point,
                queued,
            } => {
                let allowed = filter_owned(builders);
                if !allowed.is_empty() {
                    self.handle_reclaim_command(team, &allowed, *point, *queued);
                }
            }
            PlayerCommand::ModularSlotAction {
                unit,
                slot_index,
                action,
            } => {
                if can_control(*unit) {
                    let _ = self.handle_modular_slot_action(team, *unit, *slot_index, *action);
                }
            }
            PlayerCommand::AiDirectiveUpdate { directive } => {
                if let Some(slot) = self.ai_directives.get_mut(usize::from(team.0)) {
                    let mut updated = directive.clone();
                    updated.updated_tick = self.tick;
                    *slot = updated;
                }
            }
            PlayerCommand::SetShareOptOut { opt_out } => {
                self.set_player_share_opt_out(player, *opt_out);
            }
            PlayerCommand::DesktopMove {
                order_id,
                units,
                destination,
                policy,
                formation,
                attack_move,
                queued,
                replace_near_tail,
            } => {
                let allowed = filter_owned(units);
                if !allowed.is_empty() {
                    self.handle_squad_move_ext(
                        team,
                        *order_id,
                        &allowed,
                        *destination,
                        *policy,
                        *formation,
                        *attack_move,
                        *queued,
                        *replace_near_tail,
                        events,
                    );
                }
            }
            PlayerCommand::PickupPassenger {
                transports,
                passenger,
                queued,
            } => {
                let allowed = filter_owned(transports);
                if !allowed.is_empty() {
                    self.handle_pickup_passenger(team, &allowed, *passenger, *queued);
                }
            }
            PlayerCommand::ReclaimTarget {
                builders,
                target_wreck,
                target_unit,
                queued,
            } => {
                let allowed = filter_owned(builders);
                if !allowed.is_empty() {
                    self.handle_reclaim_target_command(
                        team,
                        &allowed,
                        *target_wreck,
                        *target_unit,
                        *queued,
                    );
                }
            }
            PlayerCommand::CancelWorkAction { factory, action } => {
                if can_control(*factory) {
                    self.handle_cancel_work_action(team, *factory, *action);
                }
            }
        }
        false
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches all deterministic ModMutation variants in canonical order"
    )]
    fn apply_mod_mutations(&mut self, mutations: Vec<ModMutation>, events: &mut TickEvents) {
        for m in mutations {
            match m {
                ModMutation::SpawnUnit {
                    team,
                    unit_type,
                    pos,
                } => {
                    // RC1598: Only spawn onto represented teams (or Neutral); reject unrepresented
                    // team IDs rather than silently assigning an unrelated player's owner slot.
                    if team == NEUTRAL_TEAM || self.player_teams.values().any(|&t| t == team) {
                        let clamped = self.map.clamp_world_pos(pos);
                        let _ = self.spawn_unit_internal(team, unit_type, clamped, false, events);
                    }
                }
                ModMutation::DealDamage {
                    target,
                    amount,
                    shield_pierce_pct,
                    source,
                } => {
                    self.apply_damage(target, source, amount, shield_pierce_pct, events);
                }
                ModMutation::HealUnit { target, amount } => {
                    if amount > 0
                        && let Some(u) = self.units.get_mut(target)
                    {
                        u.add_hp_f32_bits(Single::from_int(amount));
                    }
                }
                ModMutation::AddShield { target, amount } => {
                    if amount > 0
                        && let Some(u) = self.units.get_mut(target)
                    {
                        u.set_shield_balance(
                            u.shield_balance() + f32::from_bits(Single::from_int(amount)),
                        );
                    }
                }
                ModMutation::SetShield { target, amount } => {
                    if let Some(u) = self.units.get_mut(target) {
                        u.set_shield(amount);
                    }
                }
                ModMutation::DestroyUnit { target } => {
                    self.destroy_unit(target, None, events);
                }
                ModMutation::SetWinner { .. } | ModMutation::SetDraw
                    if self.config.win_condition != WinCondition::CustomScript => {}
                ModMutation::SetWinner { team } => {
                    if team != NEUTRAL_TEAM && self.player_teams.values().any(|&t| t == team) {
                        if !self.is_match_over() {
                            self.winner_team = Some(team);
                            self.match_over_tick = Some(self.tick);
                        } else if !self.is_draw
                            && self.match_over_tick == Some(self.tick)
                            && self.winner_team != Some(team)
                        {
                            self.winner_team = None;
                            self.is_draw = true;
                        }
                    }
                }
                ModMutation::SetDraw => {
                    if !self.is_match_over() || self.match_over_tick == Some(self.tick) {
                        self.winner_team = None;
                        self.is_draw = true;
                        self.match_over_tick = Some(self.tick);
                    }
                }
                ModMutation::GiveCredits { team, delta } => {
                    if self.player_teams.values().any(|&t| t == team) {
                        let owner = self.default_owner_for_team(team);
                        self.add_player_credits(owner, delta);
                        Self::record_credit_earning(
                            events,
                            owner,
                            team,
                            delta,
                            crate::events::CreditEarningKind::ScriptGrant,
                        );
                    }
                }
                ModMutation::GivePlayerCredits { player, delta } => {
                    if !self.is_player_observer(player)
                        && !self.has_surrendered(player)
                        && self.player_credits.contains_key(&player)
                    {
                        self.add_player_credits(player, delta);
                        Self::record_credit_earning(
                            events,
                            player,
                            self.team_for_player(player),
                            delta,
                            crate::events::CreditEarningKind::ScriptGrant,
                        );
                    }
                }
                ModMutation::EmitNotification {
                    team,
                    title,
                    message,
                    severity,
                } => {
                    events.notifications.push(SimNotification {
                        team,
                        title,
                        message,
                        severity,
                    });
                }
            }
        }
    }

    pub(crate) fn spawn_unit_internal(
        &mut self,
        team: TeamId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
        under_construction: bool,
        events: &mut TickEvents,
    ) -> Option<UnitId> {
        let owner = self.default_owner_for_team(team);
        self.spawn_unit_internal_owned(team, owner, unit_type, pos, under_construction, events)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "initializes complete UnitState from UnitProto and UnitSimProfile"
    )]
    pub(crate) fn spawn_unit_internal_owned(
        &mut self,
        team: TeamId,
        owner: PlayerId,
        unit_type: UnitTypeId,
        pos: Vec2Fx,
        under_construction: bool,
        events: &mut TickEvents,
    ) -> Option<UnitId> {
        let proto = self.registry.unit(unit_type)?.clone();
        let profile = self.profile_for(unit_type).clone();
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        if profile.dive_model == crate::specs::DiveModel::Nautilus {
            self.nautilus_presence = 2;
        }
        let (team, owner, under_construction) =
            if matches!(Self::behavior(&proto), UnitBehavior::Deposit { .. }) {
                (NEUTRAL_TEAM, NEUTRAL_OWNER, false)
            } else {
                (team, owner, under_construction)
            };
        let clamped_pos = self.map.clamp_world_pos(pos);
        if self.tick == Tick::ZERO && team != NEUTRAL_TEAM {
            self.player_spawn_tiles.entry(owner).or_insert_with(|| {
                let spawn_tile = TilePos::from_world(clamped_pos, self.map.tile_size);
                self.map
                    .spawns
                    .iter()
                    .copied()
                    .filter(|sp| sp.x.abs_diff(spawn_tile.x).max(sp.y.abs_diff(spawn_tile.y)) <= 6)
                    .min_by_key(|sp| {
                        let dx = i64::from(sp.x) - i64::from(spawn_tile.x);
                        let dy = i64::from(sp.y) - i64::from(spawn_tile.y);
                        dx * dx + dy * dy
                    })
                    .unwrap_or(spawn_tile)
            });
        }
        let can_dive_at_spawn = if proto.move_domain == MoveDomain::Naval {
            if profile.dive_model == crate::specs::DiveModel::Submarine {
                self.is_water_or_under_bridge_at(clamped_pos)
            } else {
                self.is_deep_water_at(clamped_pos)
            }
        } else {
            self.is_water_or_under_bridge_at(clamped_pos)
        };
        let work_rules_birth = self.work_rules(unit_type);
        let custom_submerge_birth = work_rules_birth.submerge_bob.is_some();
        let starts_submerged = !custom_submerge_birth
            && (profile.submerged_only || (profile.starts_submerged && can_dive_at_spawn));
        let auto_dive = !starts_submerged
            && (custom_submerge_birth || (profile.auto_dives_on_spawn && can_dive_at_spawn));
        let eff_speed = profile.effective_move_speed;

        let initial_hp = proto.max_hp.max(1);
        let initial_shield = if under_construction {
            0
        } else {
            proto.max_shield.max(0)
        };
        let vertical_flight = profile.vertical_flight;
        let starts_landed = (profile.starts_landed_over_land
            || (vertical_flight && profile.land_on_ground))
            && !self.is_water_or_under_bridge_at(clamped_pos)
            && self.is_pos_passable_ext(clamped_pos, MoveDomain::Land, false);
        let construction_rate = if under_construction {
            let rules = self.work_rules(unit_type);
            let divisor = 1
                << rules
                    .construction_level
                    .unwrap_or(profile.tech_level)
                    .saturating_sub(1)
                    .min(2);
            if let Some(rate) = rules
                .build_rate
                .filter(|&rate| crate::work::valid_rate(rate))
            {
                Some(Single::divide_by_int(rate.to_bits(), divisor))
            } else if profile.is_structure
                && let Some(ticks) = profile.direct_build_time_ticks
            {
                Some(Single::ratio(1, ticks.max(1)))
            } else {
                let base = Single::ratio(
                    1,
                    profile
                        .direct_build_time_ticks
                        .unwrap_or(proto.build_time_ticks)
                        .max(1),
                );
                Some(Single::divide_by_int(base, divisor))
            }
        } else {
            None
        };
        let work_rules = self.work_rules(unit_type);
        let initial_alt = if let Some(lift) = work_rules.lift {
            crate::pixel::tiles(lift.starting_height_offset)
        } else if work_rules.hover_bob.is_some()
            || custom_submerge_birth
            || starts_submerged
            || starts_landed
            || (vertical_flight && proto.move_domain != MoveDomain::Air)
        {
            Fixed::ZERO
        } else {
            profile.cruise_altitude
        };
        let laser_charges = profile.laser_defense.map_or(0, |spec| spec.max_charges);
        let laser_energy_micros = profile
            .laser_defense
            .map_or(0, |spec| spec.max_energy_micros);

        let turrets: Vec<TurretState> = profile
            .turrets
            .iter()
            .map(|spec| {
                TurretState::new(
                    spec.weapon_id,
                    spec.base_angle_offset,
                    AngleFx::ZERO,
                    clamped_pos,
                )
            })
            .collect();

        let ability_cooldowns = vec![0; proto.abilities.len()];
        let creation_seq = self.allocate_object();
        let attachments = (0..profile.max_module_slots)
            .map(|_| crate::unit::AttachmentState {
                generation: 0,
                creation_seq: self.allocate_object(),
                rng_counter: 0,
            })
            .collect();
        let unit_id = self.units.insert_with(|id| {
            let mut u = UnitState {
                id,
                unit_type,
                team,
                owner,
                pos: clamped_pos,
                prev_pos: clamped_pos,
                creation_seq,
                attachments,
                rng_counter: 0,
                spawn_tick: self.tick,
                target_scan_ticks: 0,
                target_assign_ticks: 0,
                primary_target: None,
                primary_target_slot: None,
                vertical_flight: (vertical_flight
                    || work_rules.hover_bob.is_some()
                    || custom_submerge_birth)
                    .then(|| Box::new(crate::unit::VerticalFlight::at_altitude(initial_alt))),
                pending_sep_disp: Vec2Fx::ZERO,
                boost_energy_drain_per_tick: Fixed::ZERO,
                scout_bot_payload: None,
                bee_explode_ticks: 0,
                mining_credit_bits: 0,
                vel: Vec2Fx::ZERO,
                heading: AngleFx::ZERO,
                altitude: initial_alt,
                hp: initial_hp,
                hp_f32_bits: Single::from_int(initial_hp),
                max_hp: proto.max_hp.max(1),
                shield: initial_shield,
                max_shield: proto.max_shield.max(0),
                hp_heal_accum: 0,
                shield_regen_accum: 0,
                shield_bits: Single::from_int(initial_shield),
                energy_bits: profile.max_energy.to_f32().to_bits(),
                module_hp_bits: crate::unit::LazySlotArray::empty(),
                energy: profile.max_energy,
                max_energy: profile.max_energy,
                energy_recharging: false,
                last_damaged_tick: None,
                last_damaged_ms: None,
                guard_moving: true,
                guard_returning: false,
                had_prev_move_req: false,
                patrol_assigned_tick: 0,
                motion: crate::unit::MotionRemainder::default(),
                near_goal_ticks: 0,
                exit_producer: None,
                exit_grace_ticks: 0,
                exit_planned: false,
                leg_ticks: 0,
                blocked_ticks: 0,
                regroup_ticks: 0,
                last_attacker: None,
                kills: 0,
                move_domain: proto.move_domain,
                radius: proto.radius,
                move_speed: eff_speed,
                base_move_speed: eff_speed,
                turn_rate_per_tick: proto.turn_rate_per_tick,
                sight_range: proto.sight_range,
                is_structure: profile.is_structure,
                under_construction,
                build_progress_bits: 0,
                construction_rate,
                build_progress: if under_construction {
                    0
                } else {
                    proto.build_time_ticks
                },
                build_time_ticks: if let Some(rate) = construction_rate {
                    crate::specs::upgrade_ticks(f32::from_bits(rate))
                } else if under_construction {
                    profile
                        .direct_build_time_ticks
                        .or(profile.production_time_ticks_override)
                        .unwrap_or(proto.build_time_ticks)
                        .max(1)
                } else {
                    proto.build_time_ticks.max(1)
                },
                is_stealth: profile.is_stealth,
                is_submerged: starts_submerged,
                submerge_depth: if starts_submerged {
                    Fixed::from_int(-8)
                } else if auto_dive {
                    Fixed::ZERO
                } else {
                    Fixed::ONE
                },
                exact_height_px_bits: None,
                submerge_target: starts_submerged || auto_dive,
                sticky_repair_target: None,
                is_deployed: false,
                deploy_transition_ticks: 0,
                deploy_target_state: false,
                afterburner_ticks: 0,
                blink_cast_ticks: 0,
                blink_target: None,
                blink_install_ticks: 0,
                has_blink_upgrade: false,
                transform_ticks: 0,
                transform_target_air: proto.move_domain == MoveDomain::Air,
                production_progress_rem: 0,
                bomber_overflight_ticks: 0,
                modular_slots: crate::unit::LazySlotArray::empty(),
                modular_slot_work: crate::unit::LazySlotArray::empty(),
                modular_slot_children: crate::unit::LazySlotArray::empty(),
                work_queue: Vec::new(),
                action_move_locked: false,
                ability_cooldown_until_ms: vec![0; proto.abilities.len()],
                limbs: None,
                modular_slot_income_timers: crate::unit::LazySlotArray::empty(),
                income_timer_ticks: 0,
                repair_scan_timer_ticks: 0,
                nano_warmup_ticks: 0,
                reclaim_order_ticks: 0,
                nano_beam_active: false,
                tool_motion: None,
                alternate_exit: false,
                scout_bot_cast_ticks: 0,
                scout_bot_target: None,
                modular_slots_used: 0,
                modular_bonus_income: 0,
                modular_damage_bonus_pct: 0,
                modular_turret_count: 0,
                modular_aa_count: 0,
                modular_has_laser: false,
                modular_has_anti_nuke: false,
                modular_has_blink: false,
                modular_speed_modules: 0,
                stance: Stance::HoldPosition,
                formation: Formation::Default,
                target_priority: TargetPriority::Nearest,
                anchor_pos: clamped_pos,
                order: UnitOrder::Idle,
                order_queue: Vec::new(),
                active_order_id: None,
                turrets,
                production_queue: Vec::new(),
                rally_point: None,
                rally_target: None,
                upgrade: None,
                laser_charges,
                laser_energy_micros,
                laser_cooldown: 0,
                laser_active_ticks: 0,
                laser_recharge: 0,
                laser_recharging_to_full: false,
                paid_cost: profile.cumulative_cost,
                unload_cooldown_ticks: 0,
                unloading_active: false,
                unload_remaining_bits: 0,
                stored_nukes: 0,
                pending_nuke_launch: None,
                nuke_build_queue: 0,
                nuke_build_progress: 0,
                stored_anti_nukes: 0,
                anti_nuke_build_queue: 0,
                anti_nuke_build_progress: 0,
                passengers: Vec::new(),
                transported_by: None,
                ability_cooldowns,
                resource_tile: None,
                scan_phase: u8::try_from(id.index % 6).unwrap_or(0),
                walk_phase_deg: 0,
                rotor_angle_deg: 0,
                shield_hit_flash_pct: 0,
                shield_flash_accum_bits: 0,
                shield_hit_angle: AngleFx::ZERO,
                work_beam_target: None,
                work_beam_kind: work_beam_kind::NONE,
                repair_beam_strands: None,
                extractor_pulse_deg: 0,
                bank_angle_q8: 0,
                orbit_dir: if (id.index & 1) == 0 { 1 } else { -1 },
                wall_block_ticks: 0,
                wall_clear_streak: 0,
                order_age_ticks: 0,
                formation_leader_reverse_ok: false,
                formation_bearing_deg_bits: None,
                last_completed_order_id: None,
            };
            u.update_turret_world_transforms(&profile);
            u
        })?;

        if team != NEUTRAL_TEAM {
            self.owner_history.entry(owner).or_default();
        }
        if let Some(slot) = self.ever_had_units.get_mut(usize::from(team.0)) {
            *slot = true;
        }
        if !under_construction && profile.role == UnitRole::CommandCenter {
            if let Some(slot) = self.ever_had_command_center.get_mut(usize::from(team.0)) {
                *slot = true;
            }
            if team != NEUTRAL_TEAM {
                self.owner_history
                    .entry(owner)
                    .or_default()
                    .ever_had_command_center = true;
            }
        }
        self.fog_dirty = true;
        events.spawned.push(UnitSpawnedEvent {
            unit: unit_id,
            unit_type,
            team,
            pos: clamped_pos,
            under_construction,
        });
        Some(unit_id)
    }

    /// Transfers a live unit (and any embarked passengers) to `new_team`, queuing a deterministic
    /// [`UnitCapturedEvent`] so [`ModEventSink::on_capture`] observes the transfer on the next hook pass.
    pub fn set_unit_team(&mut self, unit: UnitId, new_team: TeamId) -> bool {
        let mut tmp_events = TickEvents::new(self.tick);
        let changed = self.transfer_unit_team(unit, new_team, &mut tmp_events);
        if changed {
            self.spatial_combat_clean = false;
        }
        self.pending_capture_events.extend(tmp_events.captures);
        changed
    }

    /// Clears all team-bound orders, combat targets, pending shots, rally targets, and active
    /// ability/nuke windups when a unit changes team ownership (`SC-002`).
    fn clear_team_bound_state_on_transfer(&mut self, unit: UnitId) {
        self.clear_bomber_state(unit);
        self.pending_scout_releases
            .retain(|(uid, _, _, _)| *uid != unit);
        if let Some(u) = self.units.get_mut(unit) {
            u.clear_orders();
            u.last_completed_order_id = None;
            u.primary_target = None;
            u.primary_target_slot = None;
            u.last_attacker = None;
            u.rally_point = None;
            u.rally_target = None;
            u.pending_nuke_launch = None;
            u.blink_cast_ticks = 0;
            u.blink_target = None;
            u.scout_bot_cast_ticks = 0;
            u.scout_bot_target = None;
            u.scout_bot_payload = None;
            u.bee_explode_ticks = 0;
            u.mining_credit_bits = 0;
            for t in &mut u.turrets {
                t.target = None;
                t.target_slot = None;
                t.aim_lock = None;
                t.pending_releases.clear();
                t.assignment_ticks = 0;
            }
            if u.modular_slot_children.is_allocated() {
                for c in &mut u.modular_slot_children {
                    c.target = None;
                    c.target_slot = None;
                    c.queued_blink = None;
                }
            }
        }
    }

    fn transfer_captured_passengers(
        &mut self,
        passengers: Vec<UnitId>,
        new_team: TeamId,
        new_owner: PlayerId,
    ) -> Vec<UnitCapturedEvent> {
        let mut passenger_captures = Vec::new();
        let mut descendants = passengers
            .into_iter()
            .collect::<std::collections::VecDeque<_>>();
        while let Some(pid) = descendants.pop_front() {
            let p_info = self
                .units
                .get(pid)
                .map(|p| (p.team, p.owner, p.pos, p.passengers.clone()));
            let Some((prev_p_team, prev_p_owner, p_pos, sub_passengers)) = p_info else {
                continue;
            };
            descendants.extend(sub_passengers);
            if prev_p_team != new_team || prev_p_owner != new_owner {
                self.refund_and_clear_queued_work(pid);
                self.clear_team_bound_state_on_transfer(pid);
                if let Some(p) = self.units.get_mut(pid) {
                    p.team = new_team;
                    p.owner = new_owner;
                }
                if prev_p_team != new_team {
                    passenger_captures.push(UnitCapturedEvent {
                        unit: pid,
                        previous_team: prev_p_team,
                        new_team,
                        pos: p_pos,
                    });
                }
            }
            self.fog.clear_unit_sight_stamp(pid);
        }
        passenger_captures
    }

    pub(crate) fn transfer_unit_team(
        &mut self,
        unit: UnitId,
        new_team: TeamId,
        events: &mut TickEvents,
    ) -> bool {
        let new_owner = self.default_owner_for_team(new_team);
        self.transfer_unit_ownership_inner(unit, new_owner, new_team, false, Some(events))
    }

    /// Authoritative unit ownership/team transfer shared by `transfer_unit_team` and scenario
    /// `set_team` / neutral rescue (`P3SC-002`).
    pub(crate) fn transfer_unit_ownership_inner(
        &mut self,
        unit: UnitId,
        new_owner: PlayerId,
        new_team: TeamId,
        allow_from_neutral: bool,
        events: Option<&mut TickEvents>,
    ) -> bool {
        let info = self.units.get(unit).map(|u| {
            (
                u.team,
                u.owner,
                u.pos,
                u.move_domain,
                u.passengers.clone(),
                u.transported_by,
            )
        });
        let Some((old_team, old_owner, orig_pos, domain, passengers, transported_by)) = info else {
            return false;
        };
        if !allow_from_neutral {
            if old_team == new_team || old_team == NEUTRAL_TEAM {
                return false;
            }
            if new_team != NEUTRAL_TEAM && usize::from(new_team.0) >= self.team_credits.len() {
                return false;
            }
        } else if old_team == new_team && old_owner == new_owner {
            return false;
        }
        self.refund_and_clear_queued_work(unit);
        self.clear_team_bound_state_on_transfer(unit);
        if let Some(u) = self.units.get_mut(unit) {
            u.team = new_team;
            u.owner = new_owner;
        }
        self.fog.clear_unit_sight_stamp(unit);
        let mut final_pos = orig_pos;
        // Synchronize all embarked passengers recursively when a transport switches ownership/team.
        let passenger_captures = self.transfer_captured_passengers(passengers, new_team, new_owner);
        // If an embarked passenger is individually switched away from its transport's
        // team, cleanly disembark it so enemy passengers never ride inside friendly craft.
        if let Some(tr_id) = transported_by
            && let Some((tr_team, tr_pos)) = self.units.get(tr_id).map(|t| (t.team, t.pos))
            && tr_team != new_team
        {
            if let Some(tr) = self.units.get_mut(tr_id) {
                tr.passengers.retain(|&pid| pid != unit);
                if tr.passengers.is_empty() {
                    tr.end_unload();
                }
            }
            let drop_pos = if self.is_pos_passable(tr_pos, domain) {
                tr_pos
            } else {
                self.find_nearest_passable_pos_near(tr_pos, tr_pos, domain, 4)
                    .unwrap_or(tr_pos)
            };
            self.detach_cargo(unit, drop_pos);
            if let Some(u) = self.units.get_mut(unit) {
                u.vel = Vec2Fx::ZERO;
            }
            final_pos = drop_pos;
        }
        if new_team != NEUTRAL_TEAM {
            self.owner_history.entry(new_owner).or_default();
            if let Some(slot) = self.ever_had_units.get_mut(usize::from(new_team.0)) {
                *slot = true;
            }
        }
        if self.units.get(unit).is_some_and(|u| {
            !u.under_construction && self.profile_for(u.unit_type).role == UnitRole::CommandCenter
        }) {
            if let Some(slot) = self
                .ever_had_command_center
                .get_mut(usize::from(new_team.0))
            {
                *slot = true;
            }
            if new_team != NEUTRAL_TEAM {
                self.owner_history
                    .entry(new_owner)
                    .or_default()
                    .ever_had_command_center = true;
            }
        }
        self.scrub_cross_team_references();
        if let Some(ev) = events
            && old_team != new_team
        {
            ev.captures.push(UnitCapturedEvent {
                unit,
                previous_team: old_team,
                new_team,
                pos: final_pos,
            });
            ev.captures.extend(passenger_captures);
        }
        self.fog_dirty = true;
        self.spatial_combat_clean = false;
        true
    }

    /// Scrubs stale hostile-on-friendly combat targets/orders AND non-friendly
    /// (hostile or `NEUTRAL_TEAM`) support/transport/rally orders across all live units
    /// after an alliance or team change (`P2SC-007`, `P3SC-014`).
    pub(crate) fn scrub_cross_team_references(&mut self) {
        let teams: BTreeMap<UnitId, TeamId> = self
            .units
            .dense_slice()
            .iter()
            .map(|u| (u.id, u.team))
            .collect();
        let mut advance = Vec::new();
        for u in self.units.dense_slice_mut() {
            let team = u.team;
            let allied = |id: UnitId| {
                teams
                    .get(&id)
                    .is_some_and(|&other| !Self::are_teams_hostile(team, other))
            };
            let not_same_team = |id: UnitId| teams.get(&id).is_some_and(|&other| other != team);
            let invalid_order = |order: &UnitOrder| match *order {
                UnitOrder::AttackTarget { target } | UnitOrder::AttackAttachment { target, .. } => {
                    allied(target)
                }
                UnitOrder::Guard { target }
                | UnitOrder::Repair { target }
                | UnitOrder::Build { target }
                | UnitOrder::BoardTransport { transport: target }
                | UnitOrder::PickupPassenger { passenger: target } => not_same_team(target),
                _ => false,
            };
            u.order_queue.retain(|order| !invalid_order(order));
            if invalid_order(&u.order) {
                advance.push(u.id);
            }
            if u.rally_target.is_some_and(not_same_team) {
                u.rally_target = None;
            }
            if u.sticky_repair_target.is_some_and(not_same_team) {
                u.sticky_repair_target = None;
            }
            u.target_scan_ticks = 0;
            u.target_assign_ticks = 0;
            u.drop_locks(|id, _| allied(id));
        }
        for id in advance {
            self.advance_unit_order_queue(id);
        }
    }

    pub(crate) fn transform_unit_type_with_hp_mode(
        &mut self,
        unit_id: UnitId,
        target_type: UnitTypeId,
        proportional_hp: bool,
    ) -> Option<TeamId> {
        let had_laser_defense = self
            .units
            .get(unit_id)
            .is_some_and(|u| self.profile_for(u.unit_type).laser_defense.is_some());
        let proto = self.registry.unit(target_type)?.clone();
        let profile = self.profile_for(target_type).clone();
        let u = self.units.get_mut(unit_id)?;
        let team = u.team;
        let old_max_hp = u.max_hp.max(1);
        let new_max_hp = proto.max_hp.max(1);
        let health = u.hp_f32_bits();
        let scaled_hp = if proportional_hp {
            Single::multiply(
                Single::divide_by_int(health, old_max_hp.cast_unsigned()),
                Single::from_int(new_max_hp),
            )
        } else {
            Single::add(health, Single::from_int((new_max_hp - old_max_hp).max(0)))
        };

        let old_max_shield = u.max_shield.max(0);
        let new_max_shield = proto.max_shield.max(0);
        let points = |n| f32::from_bits(Single::from_int(n));
        let scaled_shield = if proportional_hp {
            if old_max_shield > 0 {
                u.shield_balance() * points(new_max_shield) / points(old_max_shield)
            } else {
                0.0
            }
        } else {
            u.shield_balance() + points(new_max_shield.saturating_sub(old_max_shield))
        };

        u.unit_type = target_type;
        u.max_hp = new_max_hp;
        u.set_hp_f32_bits(scaled_hp);
        u.max_shield = new_max_shield;
        u.set_shield_balance(scaled_shield);
        u.radius = proto.radius;
        u.move_domain = proto.move_domain;
        u.vertical_flight = profile
            .vertical_flight
            .then(|| Box::new(crate::unit::VerticalFlight::at_altitude(u.altitude)));
        u.base_move_speed = profile.effective_move_speed;
        if !u.is_deployed && u.deploy_transition_ticks == 0 && u.afterburner_ticks == 0 {
            u.move_speed = profile.effective_move_speed;
        }
        u.max_energy = profile.max_energy;
        u.set_energy_balance(u.energy_balance());
        u.turn_rate_per_tick = proto.turn_rate_per_tick;
        u.sight_range = proto.sight_range;
        u.is_structure = profile.is_structure;
        if profile.requires_resource_node {
            if u.resource_tile.is_none() {
                u.resource_tile = Some(self.map.world_to_tile(u.pos));
            }
        } else {
            u.resource_tile = None;
        }
        u.build_time_ticks = proto.build_time_ticks.max(1);
        u.is_stealth = profile.is_stealth;
        // SC-018: Preserve Laser Defense capacitor energy, recharge lockout, and cooldown across
        // T1->T2 upgrades; only initialize a full capacitor when newly acquiring laser defense.
        if had_laser_defense && let Some(new_spec) = profile.laser_defense {
            u.laser_energy_micros = u.laser_energy_micros.clamp(0, new_spec.max_energy_micros);
            u.laser_charges = new_spec
                .remaining_shots(u.laser_energy_micros)
                .min(new_spec.max_charges);
        } else {
            u.laser_charges = profile.laser_defense.map_or(0, |spec| spec.max_charges);
            u.laser_energy_micros = profile
                .laser_defense
                .map_or(0, |spec| spec.max_energy_micros);
            u.laser_cooldown = 0;
            u.laser_active_ticks = 0;
            if profile.dive_model != crate::specs::DiveModel::Nautilus {
                u.laser_recharge = 0;
            }
            u.laser_recharging_to_full = false;
        }
        u.paid_cost = profile.cumulative_cost;
        u.ability_cooldowns = vec![0; proto.abilities.len()];
        u.ability_cooldown_until_ms = vec![0; proto.abilities.len()];
        u.bee_explode_ticks = 0;
        u.upgrade = None;
        u.turrets = profile
            .turrets
            .iter()
            .map(|spec| TurretState::new(spec.weapon_id, spec.base_angle_offset, u.heading, u.pos))
            .collect();
        u.update_turret_world_transforms(&profile);
        self.fog_dirty = true;
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        self.nautilus_presence = 0;
        Some(team)
    }

    fn handle_repair_command(
        &mut self,
        team: TeamId,
        builders: &[UnitId],
        target: UnitId,
        queued: bool,
    ) {
        for &bid in builders {
            if bid == target {
                continue;
            }
            let valid = self.units.get(bid).is_some_and(|b| {
                b.team == team
                    && self
                        .units
                        .get(target)
                        .is_some_and(|t| self.can_repair_target(b, t))
            });
            if valid {
                self.assign_unit_order(bid, UnitOrder::Repair { target }, None, queued);
            }
        }
    }

    fn handle_reclaim_command(
        &mut self,
        team: TeamId,
        builders: &[UnitId],
        point: Vec2Fx,
        queued: bool,
    ) {
        let point = self.map.clamp_world_pos(point);
        let eligible = |b: &UnitState| b.team == team && self.can_reclaim_actor(b);
        // Resolve a group click once. Different tool ranges must not give
        // members of the same group different kinds of work at the same site.
        let workers: Vec<_> = builders
            .iter()
            .filter_map(|&id| self.units.get(id))
            .filter(|b| eligible(b))
            .map(|b| {
                let p = self.profile_for(b.unit_type);
                (
                    b.id,
                    self.builder_range(b),
                    p.can_reclaim && p.build_power > 0,
                )
            })
            .collect();
        let Some(range) = workers.iter().map(|&(_, range, _)| range).max() else {
            return;
        };
        let allow_wrecks = workers.iter().any(|&(_, _, can_wreck)| can_wreck);
        let target = self.select_reclaim_target(team, point, range, allow_wrecks);
        for (bid, _, _) in workers {
            if let Some(object) = target
                && self
                    .units
                    .get(bid)
                    .and_then(|b| self.reclaim_position(b, object))
                    .is_none()
            {
                continue;
            }
            self.assign_unit_order(bid, UnitOrder::Reclaim { point, target }, None, queued);
        }
    }

    fn handle_reclaim_target_command(
        &mut self,
        team: TeamId,
        builders: &[UnitId],
        target_wreck: Option<crate::WreckId>,
        target_unit: Option<UnitId>,
        queued: bool,
    ) {
        let resolved = if let Some(wid) = target_wreck {
            self.wrecks.get(wid).and_then(|w| {
                (w.remaining_credits > 0
                    && w.decay_ticks > 0
                    && self
                        .fog
                        .is_tile_visible(team, self.map.world_to_tile(w.pos)))
                .then_some((ReclaimTarget::Wreck(wid), w.pos))
            })
        } else if let Some(uid) = target_unit {
            self.units.get(uid).and_then(|u| {
                if u.is_embarked()
                    || u.hp_f32_bits() == 0
                    || self.unit_visibility(team, uid) != UnitVisibility::Visible
                {
                    return None;
                }
                let kind = if u.team == NEUTRAL_TEAM
                    && matches!(
                        self.unit_behavior(u.unit_type),
                        UnitBehavior::Deposit { .. }
                    ) {
                    ReclaimTarget::Deposit(uid)
                } else {
                    ReclaimTarget::Structure(uid)
                };
                Some((kind, u.pos))
            })
        } else {
            None
        };
        let Some((target, point)) = resolved else {
            return;
        };
        let workers: Vec<UnitId> = builders
            .iter()
            .filter_map(|&id| self.units.get(id))
            .filter(|b| {
                b.team == team
                    && self.can_reclaim_actor(b)
                    && self.reclaim_position(b, target).is_some()
            })
            .map(|b| b.id)
            .collect();
        for bid in workers {
            self.assign_unit_order(
                bid,
                UnitOrder::Reclaim {
                    point,
                    target: Some(target),
                },
                None,
                queued,
            );
        }
    }

    fn finish_sandbox_work(&mut self, id: UnitId, upgrade_completed: bool) {
        use crate::ActionWorkKind::{BuildAntiNuke, BuildNuke, ProduceUnit};
        let Some((ty, modular)) = self
            .units
            .get(id)
            .map(|u| (u.unit_type, u.modular_has_anti_nuke))
        else {
            return;
        };
        let nuke = self.profile_for(ty).nuke_spec;
        let anti = self.effective_anti_nuke_spec(ty, modular);
        let speed = self.producer_factory_speed(ty);
        if let Some(u) = self.units.get_mut(id) {
            if let Some(spec) = nuke {
                u.stored_nukes = u
                    .stored_nukes
                    .saturating_add(u.nuke_build_queue)
                    .min(spec.max_stored);
                u.nuke_build_queue = 0;
                u.nuke_build_progress = 0;
            }
            if let Some(spec) = anti {
                u.stored_anti_nukes = u
                    .stored_anti_nukes
                    .saturating_add(u.anti_nuke_build_queue)
                    .min(spec.max_stored);
                u.anti_nuke_build_queue = 0;
                u.anti_nuke_build_progress = 0;
            }
            u.work_queue.retain(|item| match item.kind {
                BuildNuke => nuke.is_none(),
                BuildAntiNuke => anti.is_none(),
                ProduceUnit {
                    is_upgrade: true, ..
                } => !upgrade_completed,
                _ => true,
            });
            crate::actions::sync_unit_work_mirrors(u, speed);
        }
    }

    /// Consume a live unit once, reporting its death to both simulation and mod listeners.
    pub(crate) fn consume_unit(&mut self, id: UnitId, events: &mut TickEvents) {
        self.remove_without_wreck(id, Some(events));
    }

    pub(crate) fn remove_unit_without_wreck(&mut self, unit_id: UnitId) -> bool {
        self.remove_without_wreck(unit_id, None)
    }

    /// Retire an arena handle and its per-unit bookkeeping for every removal cause.
    pub(crate) fn take_unit(&mut self, id: UnitId) -> Option<UnitState> {
        let unit = self.units.remove(id)?;
        if unit.under_construction && unit.team != NEUTRAL_TEAM {
            self.refund_removed_unit_queued_work(&unit);
        }
        self.clear_bomber_state(id);
        self.fog.clear_unit_sight_stamp(id);
        self.recent_transport_exits
            .retain(|&(p, t, _)| p != id && t != id);
        self.pending_scout_releases.retain(|r| r.0 != id);
        if self.pod_flights.iter().flatten().any(|(pid, _)| {
            self.projectiles.get(*pid).is_some_and(|p| {
                p.source == id && p.pod_stage == Some(crate::projectile::PodStage::Launch)
            })
        }) {
            self.retired_pod_sources
                .insert(id, crate::combat::PodSource::from(&unit));
        }
        if let Some(parent) = unit.transported_by.and_then(|tr| self.units.get_mut(tr)) {
            parent.passengers.retain(|&pid| pid != id);
            if parent.passengers.is_empty() {
                parent.end_unload();
            }
        }
        let _ = self.fog.remove_shooter_reveal(id);
        self.fog_dirty = true;
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        if self.profile_for(unit.unit_type).dive_model == crate::specs::DiveModel::Nautilus {
            self.nautilus_presence = 0;
        }
        Some(unit)
    }

    /// Synchronize the complete cargo tree with its root, retaining all parent links.
    pub(crate) fn sync_cargo_positions(&mut self, root: UnitId, pos: Vec2Fx, teleport: bool) {
        let Some(carrier) = self.units.get(root) else {
            return;
        };
        let mut pending = carrier.passengers.clone();
        while let Some(id) = pending.pop() {
            if let Some(u) = self.units.get_mut(id) {
                u.prev_pos = if teleport { pos } else { u.pos };
                u.pos = pos;
                u.anchor_pos = pos;
                pending.extend_from_slice(&u.passengers);
            }
        }
    }

    pub(crate) fn detach_cargo(&mut self, id: UnitId, pos: Vec2Fx) {
        if let Some(p) = self.units.get_mut(id) {
            p.transported_by = None;
            p.pos = pos;
            p.prev_pos = pos;
            p.anchor_pos = pos;
            p.pending_sep_disp = Vec2Fx::ZERO;
            self.fog.clear_unit_sight_stamp(id);
            self.spatial_combat_clean = false;
            self.sync_cargo_positions(id, pos, true);
        }
    }

    /// Detach at the same raw aft point. The caller processes lethal cargo
    /// iteratively, so each nested carrier applies its own survival rule.
    pub(crate) fn release_manifest(
        &mut self,
        carrier_type: UnitTypeId,
        passengers: Vec<UnitId>,
        aft: Vec2Fx,
    ) -> Vec<UnitId> {
        if passengers.is_empty() {
            return passengers;
        }
        let lethal = self.profile_for(carrier_type).kill_passengers_on_death;
        for &pid in &passengers {
            self.detach_cargo(pid, aft);
        }
        if lethal { passengers } else { Vec::new() }
    }

    fn remove_without_wreck(
        &mut self,
        unit_id: UnitId,
        mut events: Option<&mut TickEvents>,
    ) -> bool {
        let Some(removed) = self.take_unit(unit_id) else {
            return false;
        };
        if !removed.under_construction && removed.team != NEUTRAL_TEAM {
            self.refund_removed_unit_queued_work(&removed);
        }
        if !removed.passengers.is_empty() {
            let pos = removed.cargo_release_position();
            let mut pending = self.release_manifest(removed.unit_type, removed.passengers, pos);
            while let Some(pid) = pending.pop() {
                if let Some(child) = self.take_unit(pid) {
                    if !child.under_construction && child.team != NEUTRAL_TEAM {
                        self.refund_removed_unit_queued_work(&child);
                    }
                    if !child.passengers.is_empty() {
                        let aft = child.cargo_release_position();
                        pending.extend(self.release_manifest(
                            child.unit_type,
                            child.passengers,
                            aft,
                        ));
                    }
                    // SC-020: Notify death listeners and mod hooks for lethal passenger removals.
                    if !child.under_construction {
                        let death = UnitDeathEvent {
                            unit: child.id,
                            unit_type: child.unit_type,
                            team: child.team,
                            pos: child.pos,
                            killer: None,
                            killer_team: None,
                            actor_stealth: child.is_stealth,
                        };
                        if let Some(ev) = events.as_deref_mut() {
                            ev.deaths.push(death.clone());
                        }
                        self.pending_hook_deaths.push(death);
                    }
                }
            }
        }
        if !removed.under_construction {
            let death = UnitDeathEvent {
                unit: removed.id,
                unit_type: removed.unit_type,
                team: removed.team,
                pos: removed.pos,
                killer: None,
                killer_team: None,
                actor_stealth: removed.is_stealth,
            };
            if let Some(events) = events {
                events.deaths.push(death.clone());
            }
            self.pending_hook_deaths.push(death);
        }
        self.fog_dirty = true;
        self.spatial_combat_clean = false;
        self.building_obstacles_dirty = true;
        true
    }

    pub(crate) fn rebuild_spatial_grid(&mut self) {
        let has_non_air_jet_model = self.has_non_air_jet_model;
        let profiles = &self.unit_profiles;
        let default_profile = &self.default_unit_profile;
        let work_rules = &self.work_rules;
        self.spatial
            .rebuild_from_units_classified(self.units.dense_slice(), true, |u| {
                if !has_non_air_jet_model
                    && u.move_domain != MoveDomain::Air
                    && !u.is_submerged
                    && u.altitude == Fixed::ZERO
                    && u.submerge_depth == Fixed::ZERO
                    && u.exact_height_px_bits.is_none()
                    && u.vertical_flight.is_none()
                {
                    (u.move_domain, false)
                } else {
                    let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
                    let rules = work_rules.get(u.unit_type.0);
                    crate::combat::classify_unit_for_spatial(u, profile, rules)
                }
            });
        self.spatial_combat_clean = true;
    }

    /// Synchronizes `PathingEngine`'s dynamic building obstacle grid whenever any grid-occupying
    /// structure or deployed bunker unit is placed, destroyed, sold, or changes deployment state.
    pub(crate) fn sync_pathing_building_obstacles(&mut self) {
        self.building_obstacles_dirty = false;
        // Compute an order-independent deterministic signature over all grid-occupying entities.
        let mut count = 0_u64;
        let mut xor_sig = 0_u64;
        let mut add_sig = 0_u64;
        for u in self.units.dense_slice() {
            if !self.occupies_grid(u) {
                continue;
            }
            let fp = self.occupied_cells(u);
            let lo_coords = ((u64::from(fp.min.x.cast_unsigned()) & 0xFFFF) << 16)
                | (u64::from(fp.min.y.cast_unsigned()) & 0xFFFF);
            let hi_coords = ((u64::from(fp.max.x.cast_unsigned()) & 0xFFFF) << 16)
                | (u64::from(fp.max.y.cast_unsigned()) & 0xFFFF);
            let mut h = (u64::from(u.unit_type.0) << 32) ^ lo_coords ^ hi_coords.rotate_left(21);
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 30;
            count = count.saturating_add(1);
            xor_sig ^= h;
            add_sig = add_sig.wrapping_add(h);
        }
        let sig = if count == 0 {
            0
        } else {
            (xor_sig ^ add_sig.rotate_left(17) ^ count.wrapping_mul(0xBF58_476D_1CE4_E5B9)).max(1)
        };
        if sig == self.building_obstacles_sig {
            return;
        }
        self.building_obstacles_sig = sig;
        let mut footprints = core::mem::take(&mut self.tick_scratch.building_footprints);
        footprints.clear();
        for u in self.units.dense_slice() {
            if self.occupies_grid(u) {
                footprints.push(self.occupied_cells(u));
            }
        }
        let _ = self.pathing.set_building_obstacles(&footprints);
        self.tick_scratch.building_footprints = footprints;
    }

    pub(crate) fn rebuild_spatial_grid_combat(&mut self) {
        let has_non_air_jet_model = self.has_non_air_jet_model;
        let profiles = &self.unit_profiles;
        let default_profile = &self.default_unit_profile;
        let work_rules = &self.work_rules;
        self.spatial
            .rebuild_from_units_classified(self.units.dense_slice(), false, |u| {
                if !has_non_air_jet_model
                    && u.move_domain != MoveDomain::Air
                    && !u.is_submerged
                    && u.altitude == Fixed::ZERO
                    && u.submerge_depth == Fixed::ZERO
                    && u.exact_height_px_bits.is_none()
                    && u.vertical_flight.is_none()
                {
                    (u.move_domain, false)
                } else {
                    let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
                    let rules = work_rules.get(u.unit_type.0);
                    crate::combat::classify_unit_for_spatial(u, profile, rules)
                }
            });
        self.spatial_combat_clean = true;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "fog refresh coordinates shared team fog, isolated player fog, temp reveals, and shooter reveals"
    )]
    fn refresh_fog_of_war(&mut self, reset_los: bool) {
        let team_count = self.team_credits.len();
        // Reconcile outgoing visibility and visibly destroyed buildings BEFORE LOS invalidation
        // wipes `visible`/`retained_visible`, so buildings destroyed in sight never return as ghosts (`V09`).
        if self.fog.has_any_remembered_structures()
            && (reset_los || !self.fog.tracks_tile_crossings())
        {
            self.sync_all_remembered_structures(team_count);
        }
        self.fog.begin_world_refresh(reset_los);
        if self.fog.has_any_shooter_reveals() {
            let _ = self.fog.prune_expired_shooter_reveals(self.tick);
        } else {
            self.fog.set_current_tick(self.tick);
        }
        if self.fog.has_any_temp_area_reveals() {
            let _ = self.fog.prune_expired_temp_area_reveals(self.tick);
        }
        let has_cliffs = self.config.elevation_tactics && self.fog.has_cliffs();
        let mut has_any_structure = false;

        if has_cliffs {
            for team_idx in 0..team_count {
                let Ok(tb) = u8::try_from(team_idx) else {
                    continue;
                };
                let team = TeamId(tb);
                self.fog.reset_sight_dedup();
                for u in self.units.dense_slice() {
                    if u.is_structure {
                        has_any_structure = true;
                    }
                    if u.team != team || u.is_embarked() {
                        continue;
                    }
                    let profile = self.profile_for(u.unit_type);
                    let is_air = u.move_domain == MoveDomain::Air;
                    let (obs_elev, sight) =
                        self.observer_elevation_and_sight(u, profile, has_cliffs);
                    let (radar, detect) =
                        crate::fog::sensor_ranges(self.config.elevation_tactics, u, profile);
                    self.fog.stamp_observer_with_los(
                        team, u.pos, sight, radar, detect, obs_elev, is_air,
                    );
                }
            }
        } else {
            // Fast single-pass flat-map observer collection + horizontal run-merged stamping.
            let elev_tactics = self.config.elevation_tactics;
            for u in self.units.dense_slice() {
                if u.is_structure {
                    has_any_structure = true;
                }
                if u.is_embarked() {
                    continue;
                }
                let need_profile = u.under_construction
                    || (elev_tactics
                        && self
                            .unit_hot_cache
                            .get(u.unit_type.0)
                            .is_none_or(|hot| hot.has_radar_or_detect));
                let (sight, radar, detect) = if need_profile {
                    let profile = self
                        .unit_profiles
                        .get(u.unit_type.0)
                        .unwrap_or(&self.default_unit_profile);
                    let sight = if u.under_construction {
                        profile.sight_range_while_not_built.unwrap_or(u.sight_range)
                    } else {
                        u.sight_range
                    };
                    let (radar, detect) = crate::fog::sensor_ranges(elev_tactics, u, profile);
                    (sight, radar, detect)
                } else {
                    (u.sight_range, Fixed::ZERO, Fixed::ZERO)
                };
                self.fog.queue_flat_observer(u, sight, radar, detect);
            }
            self.fog.flush_flat_observers_to_visible_and_explored();
        }

        // P2SC-047: Retain visible tiles once per team after all cliff-map observers are stamped.
        if self.fog.has_cliffs() {
            self.fog.finish_regular_retain();
        }

        // SC-039: Stamp temporary area reveals (e.g. nuke reveal) BEFORE temporary shooter
        // mini-bubbles so `FogMode::Regular` never promotes transient shooter bubbles to permanent sight.
        if self.fog.has_any_temp_area_reveals() {
            self.fog.stamp_temp_area_reveals(self.tick);
        }

        // Re-stamp active temporary shooter-reveal mini-bubbles for non-stealth units firing from fog.
        if self.fog.has_any_shooter_reveals() {
            self.fog.restamp_active_shooter_reveals(&self.units);
        }

        // SC-042 / P2SC-015 / P3SC-005: When a non-skirmish scenario disables ally fog sharing
        // (`share_fog_with_allies == false`), maintain full isolated per-player fog grids with
        // identical elevation, high-ground sight, and 261-tick `FogMode::Los` persistence rules.
        if !self.shares_fog_with_allies() {
            self.fog.begin_isolated_player_refresh(reset_los);
            for u in self.units.dense_slice() {
                if u.is_embarked() || u.team == NEUTRAL_TEAM {
                    continue;
                }
                let profile = self
                    .unit_profiles
                    .get(u.unit_type.0)
                    .unwrap_or(&self.default_unit_profile);
                let is_air = u.move_domain == MoveDomain::Air;
                let (obs_elev, sight) = self.observer_elevation_and_sight(u, profile, has_cliffs);
                let (radar, detect) =
                    crate::fog::sensor_ranges(self.config.elevation_tactics, u, profile);
                self.fog.stamp_isolated_player_observer_full(
                    u.owner, u.pos, sight, radar, detect, obs_elev, is_air,
                );
            }
            // Retain observer vision BEFORE stamping transient area/shooter reveals so
            // `FogMode::Los` never leaks temporary reveals into retained visibility (`P3SC-005`).
            self.fog.finish_isolated_player_refresh();
            if self.fog.has_any_temp_area_reveals() {
                self.fog
                    .stamp_temp_area_reveals_isolated(self.tick, &self.player_teams);
            }
            if self.fog.has_any_isolated_shooter_reveals() {
                self.fog
                    .restamp_active_shooter_reveals_isolated(&self.units, &self.player_teams);
            }
        }

        if has_any_structure || self.fog.has_any_remembered_structures() {
            self.sync_all_remembered_structures(team_count);
        }
    }

    /// Computes canonical observer `(elevation, effective_sight_range)` shared by team fog and
    /// isolated per-player fog (`P3SC-005`), gating the `+1.5 t` high-ground bonus on completed
    /// ground units standing on cliffs/plateaus above `min_land_elevation`.
    fn observer_elevation_and_sight(
        &self,
        u: &UnitState,
        profile: &UnitSimProfile,
        has_cliffs: bool,
    ) -> (u8, Fixed) {
        let is_air = u.move_domain == MoveDomain::Air;
        let (obs_elev, base_sight) = if is_air {
            (self.min_land_elevation, u.sight_range)
        } else {
            let obs_tile = self.map.clamp_tile(self.map.world_to_tile(u.pos));
            let elev = self.map.elevation_at(obs_tile).unwrap_or(1);
            let sight = if has_cliffs && !u.under_construction && elev > self.min_land_elevation {
                u.sight_range.saturating_add(Fixed::from_ratio(3, 2))
            } else {
                u.sight_range
            };
            (elev, sight)
        };
        let sight = if u.under_construction {
            profile.sight_range_while_not_built.unwrap_or(base_sight)
        } else {
            base_sight
        };
        (obs_elev, sight)
    }

    /// Returns whether allied players on the same team share fog-of-war in this match (`SC-042`, `P2SC-015`).
    /// Skirmish maps (`map_type == "skirmish"`) and maps without a scenario share ally fog;
    /// non-skirmish scenarios isolate per-player fog unless `share_fog_with_allies == true`.
    #[must_use]
    pub fn shares_fog_with_allies(&self) -> bool {
        let Some(scenario) = self.map.scenario.as_ref() else {
            return true;
        };
        if scenario
            .map_type
            .as_deref()
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("skirmish"))
        {
            return true;
        }
        scenario.share_fog_with_allies
    }

    /// Registers a temporary circular area fog reveal routed to `player` (and `player`'s team),
    /// ensuring isolated per-player fog grids reveal the area only for the intended viewer.
    pub fn add_temp_area_reveal_for_player(
        &mut self,
        player: PlayerId,
        pos: Vec2Fx,
        radius_tiles: i32,
        duration_ticks: u64,
    ) {
        let team = self.team_for_player(player);
        self.fog.add_temp_area_reveal_for_viewer(
            team,
            Some(player),
            pos,
            radius_tiles,
            duration_ticks,
            self.tick,
        );
        self.fog_dirty = true;
    }

    /// Queries tile fog visibility for a specific `player`, honoring `MapScenario::share_fog_with_allies`
    /// when a scenario isolates allied players' fog (`SC-042`, `P2SC-015`).
    #[must_use]
    pub fn player_fog_tile_state(&self, player: PlayerId, tile: TilePos) -> crate::fog::FogState {
        let team = self.team_for_player(player);
        if self.shares_fog_with_allies() {
            self.fog.tile_state(team, tile)
        } else {
            self.fog.isolated_player_tile_state(player, team, tile)
        }
    }

    /// Queries unit fog visibility for a specific `player`, honoring isolated per-player fog when
    /// active (`P2SC-015`).
    #[must_use]
    pub fn unit_visibility_for_player(
        &self,
        observer: PlayerId,
        target: UnitId,
    ) -> crate::fog::UnitVisibility {
        self.unit_visibility_for_player_inner(observer, target, false)
    }

    /// Queries unit fog visibility for a specific `player` while ignoring any pending
    /// `SandboxRevealFog` (`reveal_all`) override.
    #[must_use]
    pub fn unit_visibility_for_player_ignoring_reveal_all(
        &self,
        observer: PlayerId,
        target: UnitId,
    ) -> crate::fog::UnitVisibility {
        self.unit_visibility_for_player_inner(observer, target, true)
    }

    fn unit_visibility_for_player_inner(
        &self,
        observer: PlayerId,
        target: UnitId,
        ignore_reveal_all: bool,
    ) -> crate::fog::UnitVisibility {
        let Some(u) = self.units.get(target) else {
            return crate::fog::UnitVisibility::Hidden;
        };
        if u.is_embarked() {
            return crate::fog::UnitVisibility::Hidden;
        }
        let team = self.team_for_player(observer);
        if self.shares_fog_with_allies() {
            return if ignore_reveal_all {
                self.fog.unit_visibility_ignoring_reveal_all(
                    team,
                    target,
                    u.team,
                    u.pos,
                    u.is_stealth,
                    u.is_submerged,
                )
            } else {
                self.fog.unit_visibility_with_id(
                    team,
                    target,
                    u.team,
                    u.pos,
                    u.is_stealth,
                    u.is_submerged,
                )
            };
        }
        if u.owner == observer {
            return crate::fog::UnitVisibility::Visible;
        }
        self.fog.isolated_player_unit_visibility_inner(
            observer,
            team,
            Some(u.id),
            u.pos,
            u.is_stealth,
            u.is_submerged,
            ignore_reveal_all,
        )
    }

    fn sync_all_remembered_structures(&mut self, team_count: usize) {
        // SC-022 / EM-015: Collect live unembarked structures once in a single O(U) pass into a
        // reusable scratch buffer before evaluating per-team visibility.
        let mut live_structures = core::mem::take(&mut self.scratch_live_structures);
        live_structures.clear();
        for u in self.units.dense_slice() {
            if !u.is_structure || u.is_embarked() {
                continue;
            }
            let footprint = self.occupied_cells(u);
            let tile = self.map.clamp_tile(self.structure_anchor(u));
            let [width, height] = footprint.size();
            let footprint_tiles = u8::try_from(width.max(height)).unwrap_or(1);
            live_structures.push((
                u.id,
                u.unit_type,
                u.team,
                u.pos,
                u.is_stealth,
                u.is_submerged,
                !u.under_construction,
                tile,
                footprint_tiles,
            ));
        }

        let mut visible_structures = core::mem::take(&mut self.scratch_visible_structures);
        for team_idx in 0..team_count {
            let Ok(tb) = u8::try_from(team_idx) else {
                continue;
            };
            let team = TeamId(tb);
            visible_structures.clear();
            for &(
                uid,
                unit_type,
                u_team,
                pos,
                is_stealth,
                is_submerged,
                is_complete,
                tile,
                footprint_tiles,
            ) in &live_structures
            {
                if u_team == team {
                    continue;
                }
                if self.fog.unit_visibility_with_id(
                    team,
                    uid,
                    u_team,
                    pos,
                    is_stealth,
                    is_submerged,
                ) == UnitVisibility::Visible
                {
                    visible_structures.push(RememberedStructure {
                        unit_type,
                        team: u_team,
                        tile,
                        world_pos: pos,
                        footprint_tiles,
                        is_complete,
                    });
                }
            }
            self.fog
                .sync_remembered_structures(team, &visible_structures);
        }
        self.scratch_visible_structures = visible_structures;
        self.scratch_live_structures = live_structures;
    }

    /// Returns the remaining active and Shift-queued world-space waypoints for `unit_id`
    /// (used by renderers/overlays to draw connected Shift waypoint chains).
    #[must_use]
    pub fn unit_waypoint_chain(&self, unit_id: UnitId) -> Vec<Vec2Fx> {
        let Some(u) = self.units.get(unit_id) else {
            return Vec::new();
        };
        if matches!(u.order, UnitOrder::Idle) && u.order_queue.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(1 + u.order_queue.len());
        self.push_order_waypoints(u.team, &u.order, &mut out);
        for queued in &u.order_queue {
            self.push_order_waypoints(u.team, queued, &mut out);
        }
        out
    }

    fn push_order_waypoints(&self, viewer: TeamId, order: &UnitOrder, out: &mut Vec<Vec2Fx>) {
        match order {
            UnitOrder::Idle => {}
            UnitOrder::Move {
                waypoints,
                waypoint_idx,
                formation_offset,
                ..
            }
            | UnitOrder::AttackMove {
                waypoints,
                waypoint_idx,
                formation_offset,
                ..
            } => {
                let last = waypoints.len().saturating_sub(1);
                for (i, &wp) in waypoints.iter().enumerate().skip(*waypoint_idx) {
                    if i == last && *formation_offset != Vec2Fx::ZERO {
                        out.push(self.map.clamp_world_pos(wp + *formation_offset));
                    } else {
                        out.push(wp);
                    }
                }
            }
            UnitOrder::Patrol {
                waypoints,
                waypoint_idx,
            } => {
                if !waypoints.is_empty() {
                    let n = waypoints.len();
                    for step in 0..n {
                        if let Some(&wp) = waypoints.get((*waypoint_idx + step) % n) {
                            out.push(wp);
                        }
                    }
                }
            }
            UnitOrder::AttackAttachment {
                target,
                slot,
                generation,
            } => {
                if let Some(pos) = self.attachment_target(viewer, *target, *slot, *generation) {
                    out.push(pos);
                }
            }
            UnitOrder::AttackTarget { target }
            | UnitOrder::Guard { target }
            | UnitOrder::Build { target }
            | UnitOrder::Repair { target }
            | UnitOrder::BoardTransport { transport: target }
            | UnitOrder::PickupPassenger { passenger: target } => {
                // A queued order can outlive sight of its target. Keep the order
                // intact, but never expose a hidden position to the overlay or AI.
                if self.unit_visibility(viewer, *target) == UnitVisibility::Visible
                    && let Some(t) = self.units.get(*target)
                {
                    out.push(t.pos);
                }
            }
            UnitOrder::BuildBlueprint {
                tile,
                structure_type,
                ..
            } => {
                out.push(self.structure_position(*structure_type, *tile));
            }
            UnitOrder::Reclaim { point, .. } => out.push(*point),
            UnitOrder::UnloadAt { destination } => out.push(*destination),
        }
    }

    /// Returns `true` when two teams are mutually hostile (neither neutral, distinct alliances; O04).
    #[inline]
    #[must_use]
    pub const fn are_teams_hostile(a: TeamId, b: TeamId) -> bool {
        a.0 != NEUTRAL_TEAM.0 && b.0 != NEUTRAL_TEAM.0 && a.0 != b.0
    }

    /// Returns `true` when `stance` permits combat acquisition, pursuit, and weapon discharge (O06).
    #[inline]
    #[must_use]
    pub const fn stance_allows_combat(stance: rw_types::Stance) -> bool {
        !matches!(
            stance,
            rw_types::Stance::HoldFire | rw_types::Stance::ReturnFire
        )
    }

    /// Returns `true` when a unit type permits retaining Guard even if hostile (O11).
    #[inline]
    #[must_use]
    pub fn unit_can_be_guarded(&self, unit_type: UnitTypeId) -> bool {
        !self.work_rules(unit_type).cannot_be_guarded
    }

    /// Returns `true` when two unshifted Move/AttackMove coordinates lie within `±3 px` (`0.15 t`)
    /// on both axes for desktop Shift-click tail replacement (O09).
    #[inline]
    #[must_use]
    pub fn should_replace_near_tail(old_dest: Vec2Fx, new_dest: Vec2Fx) -> bool {
        let dx = i64::from((old_dest.x - new_dest.x).to_raw()).abs();
        let dy = i64::from((old_dest.y - new_dest.y).to_raw()).abs();
        // 3 px = 3/20 tiles -> |delta_raw| * 20 <= 3 * 65_536.
        dx.saturating_mul(20) <= 3 * 65_536 && dy.saturating_mul(20) <= 3 * 65_536
    }

    pub(crate) fn assign_unit_order(
        &mut self,
        unit_id: UnitId,
        order: UnitOrder,
        order_id: Option<OrderId>,
        queued: bool,
    ) {
        self.assign_unit_order_with_near_replace(unit_id, order, order_id, queued, false);
    }

    /// Removes any active bomber attack-run or attack-approach path state for `unit_id` in O(1) (`SC-022`).
    pub(crate) fn clear_bomber_state(&mut self, unit_id: UnitId) {
        let slot = unit_id.index as usize;
        if let Some(entry) = self.bomber_states.get_mut(slot)
            && entry.is_some_and(|(id, _)| id == unit_id)
        {
            *entry = None;
        }
        self.clear_attack_path(unit_id);
    }

    /// Returns a reference to `unit_id`'s bomber attack-run state in O(1) (`SC-022`).
    pub(crate) fn get_bomber_state(&self, unit_id: UnitId) -> Option<&BomberRunState> {
        let slot = unit_id.index as usize;
        self.bomber_states
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|(id, _)| *id == unit_id)
            .map(|(_, state)| state)
    }

    /// Removes any active non-air attack-approach path for `unit_id` in O(1) (`SC-022`).
    pub(crate) fn clear_attack_path(&mut self, unit_id: UnitId) {
        let slot = unit_id.index as usize;
        if let Some(entry) = self.attack_paths.get_mut(slot)
            && entry.as_ref().is_some_and(|(id, _)| *id == unit_id)
        {
            *entry = None;
        }
        if let Some(entry) = self.cached_firing_approach.get_mut(slot)
            && entry.is_some_and(|(id, _, _, _)| id == unit_id)
        {
            *entry = None;
        }
    }

    /// Returns a mutable reference to `unit_id`'s attack-approach path state in O(1), creating an
    /// empty entry if absent (`SC-022`).
    pub(crate) fn attack_path_mut(&mut self, unit_id: UnitId) -> &mut AttackPathState {
        let slot = unit_id.index as usize;
        if self.attack_paths.len() <= slot {
            self.attack_paths.resize_with(slot + 1, || None);
        }
        let needs_init = self.attack_paths[slot]
            .as_ref()
            .is_none_or(|(id, _)| *id != unit_id);
        if needs_init {
            self.attack_paths[slot] = Some((unit_id, AttackPathState::default()));
        }
        &mut self.attack_paths[slot]
            .get_or_insert_with(|| (unit_id, AttackPathState::default()))
            .1
    }

    /// Returns a mutable reference to `unit_id`'s bomber attack-run state in O(1), creating a
    /// fresh default entry if absent (`SC-022`).
    pub(crate) fn bomber_state_mut(&mut self, unit_id: UnitId) -> &mut BomberRunState {
        let slot = unit_id.index as usize;
        if self.bomber_states.len() <= slot {
            self.bomber_states.resize(slot + 1, None);
        }
        let needs_init = self.bomber_states[slot].is_none_or(|(id, _)| id != unit_id);
        if needs_init {
            self.bomber_states[slot] = Some((unit_id, BomberRunState::default()));
        }
        &mut self.bomber_states[slot]
            .get_or_insert((unit_id, BomberRunState::default()))
            .1
    }

    pub(crate) fn assign_unit_order_with_near_replace(
        &mut self,
        unit_id: UnitId,
        order: UnitOrder,
        order_id: Option<OrderId>,
        queued: bool,
        replace_near_tail: bool,
    ) -> bool {
        let tick = self.tick.0;
        let mut reset_bomber = false;
        let mut accepted = false;
        if let Some(u) = self.units.get_mut(unit_id) {
            if queued && !matches!(u.order, UnitOrder::Idle) {
                if replace_near_tail
                    && let UnitOrder::Move {
                        waypoints: ref new_wps,
                        ..
                    }
                    | UnitOrder::AttackMove {
                        waypoints: ref new_wps,
                        ..
                    } = order
                    && let Some(&new_dest) = new_wps.last()
                {
                    let tail_matches = match u.order_queue.last().unwrap_or(&u.order) {
                        UnitOrder::Move { waypoints, .. }
                        | UnitOrder::AttackMove { waypoints, .. } => waypoints
                            .last()
                            .is_some_and(|&old| Self::should_replace_near_tail(old, new_dest)),
                        _ => false,
                    };
                    if tail_matches {
                        if u.order_queue.is_empty() {
                            u.reset_order_progress();
                            u.order = order;
                            u.active_order_id = order_id;
                        } else {
                            u.order_queue.pop();
                            u.order_queue.push(order);
                        }
                        return true;
                    }
                }
                // O01: Flatten every player leg (including Patrol) into one bounded 29-item queue
                // (1 active + MAX_ORDER_QUEUE = 28 waiting).
                if u.order_queue.len() < MAX_ORDER_QUEUE {
                    u.order_queue.push(order);
                    accepted = true;
                }
            } else {
                u.reset_order_progress();
                reset_bomber = true;
                if matches!(order, UnitOrder::Patrol { .. }) {
                    u.patrol_assigned_tick = tick;
                }
                u.order = order;
                u.order_queue.clear();
                u.active_order_id = order_id;
                accepted = true;
            }
        }
        if reset_bomber {
            self.clear_bomber_state(unit_id);
        }
        accepted
    }

    pub(crate) fn advance_unit_order_queue(&mut self, unit_id: UnitId) {
        let tick = self.tick.0;
        self.clear_bomber_state(unit_id);
        if let Some(u) = self.units.get_mut(unit_id) {
            if matches!(
                u.order,
                UnitOrder::Move { .. } | UnitOrder::AttackMove { .. }
            ) {
                u.last_completed_order_id = u.active_order_id;
            }
            u.reset_order_progress();
            if u.order_queue.is_empty() {
                u.order = UnitOrder::Idle;
                u.active_order_id = None;
                u.anchor_pos = u.pos;
            } else {
                let next = u.order_queue.remove(0);
                if matches!(next, UnitOrder::Patrol { .. }) {
                    u.patrol_assigned_tick = tick;
                }
                u.active_order_id = match &next {
                    UnitOrder::Move { order_id, .. } | UnitOrder::AttackMove { order_id, .. } => {
                        *order_id
                    }
                    _ => None,
                };
                u.formation_leader_reverse_ok = match &next {
                    UnitOrder::Move { leader, .. } | UnitOrder::AttackMove { leader, .. } => {
                        leader.is_none() || *leader == Some(unit_id)
                    }
                    _ => false,
                };
                u.order = next;
            }
        }
    }

    pub(crate) fn default_owner_for_team(&self, team: TeamId) -> PlayerId {
        self.config
            .players
            .iter()
            .find(|slot| slot.team == team && slot.control != rw_types::PlayerControl::Observer)
            .or_else(|| self.config.players.iter().find(|slot| slot.team == team))
            .map_or(PlayerId(team.0), |slot| slot.id)
    }

    fn begin_installation(&mut self, spider: UnitId, index: usize) {
        let Some(socket) = self
            .units
            .get_mut(spider)
            .and_then(|u| u.attachments.get_mut(index))
        else {
            return;
        };
        let replacement = socket.generation != 0;
        socket.generation = socket.generation.wrapping_add(1);
        if replacement {
            for u in self.units.dense_slice_mut() {
                u.drop_locks(|id, slot| id == spider && slot.map(usize::from) == Some(index));
            }
        }
    }

    /// Live position of a visible hostile installation with matching generation.
    #[must_use]
    pub fn attachment_target(
        &self,
        viewer: TeamId,
        target: UnitId,
        slot: u8,
        generation: u32,
    ) -> Option<Vec2Fx> {
        let u = self.units.get(target)?;
        if u.is_embarked()
            || !Self::are_teams_hostile(viewer, u.team)
            || u.attachments.get(usize::from(slot))?.generation != generation
            || self.unit_visibility(viewer, target) != UnitVisibility::Visible
        {
            return None;
        }
        let pos = u.target_position(Some(slot))?;
        (self.fog.unit_visibility_with_id(
            viewer,
            target,
            u.team,
            pos,
            u.is_stealth,
            u.is_submerged,
        ) == UnitVisibility::Visible)
            .then_some(pos)
    }

    pub(crate) fn team_for_player(&self, player: PlayerId) -> TeamId {
        self.player_teams
            .get(&player)
            .copied()
            .unwrap_or(TeamId(player.0))
    }

    #[inline]
    pub(crate) fn is_water_or_under_bridge_at(&self, pos: Vec2Fx) -> bool {
        is_water_or_under_bridge_tile(&self.map, &self.pathing, pos)
    }

    #[inline]
    pub(crate) fn is_over_liquid_at(&self, pos: Vec2Fx) -> bool {
        let raw_tile = self.map.world_to_tile(pos);
        let Some(terrain) = self.map.tile_at(raw_tile) else {
            return true;
        };
        matches!(
            terrain,
            TerrainKind::ShallowWater | TerrainKind::DeepWater | TerrainKind::MoltenSlag
        ) || self.pathing.is_water_bridge_tile(raw_tile)
    }

    #[inline]
    pub(crate) fn is_deep_water_at(&self, pos: Vec2Fx) -> bool {
        let tile = self.map.clamp_tile(self.map.world_to_tile(pos));
        self.map.tile_at(tile) == Some(TerrainKind::DeepWater)
    }

    fn handle_set_submerged(
        &mut self,
        team: TeamId,
        units: &[UnitId],
        submerged: bool,
        events: &mut TickEvents,
    ) {
        for &uid in units {
            if self.units.get(uid).is_none_or(|u| u.team != team) {
                continue;
            }
            let _ = self.apply_submerge_request(uid, submerged, events);
        }
    }

    #[inline]
    pub(crate) fn record_credit_earning(
        events: &mut TickEvents,
        player: PlayerId,
        team: TeamId,
        amount: i32,
        kind: crate::events::CreditEarningKind,
    ) {
        if amount > 0 {
            events
                .credit_earnings
                .push(crate::events::CreditEarnedEvent {
                    player,
                    team,
                    amount,
                    kind,
                });
        }
    }

    #[inline]
    pub(crate) fn profile_for(&self, unit_type: UnitTypeId) -> &UnitSimProfile {
        self.unit_profiles
            .get(unit_type.0)
            .unwrap_or(&self.default_unit_profile)
    }

    #[inline]
    #[must_use]
    pub fn weapon_profile_for(&self, weapon_id: WeaponId) -> WeaponSimProfile {
        self.weapon_profiles
            .get(weapon_id.0)
            .copied()
            .unwrap_or(self.default_weapon_profile)
    }

    #[inline]
    pub(crate) fn weapon_proto(&self, weapon_id: WeaponId) -> Option<&rw_types::WeaponProto> {
        self.weapon_proto_indices
            .get(weapon_id.0)
            .and_then(|&idx| self.registry.weapons.get(idx))
    }

    #[inline]
    pub(crate) fn unit_proto(&self, unit_type: UnitTypeId) -> Option<&rw_types::UnitProto> {
        self.unit_hot_cache
            .get(unit_type.0)
            .and_then(|hot| self.registry.units.get(hot.proto_idx))
            .or_else(|| self.registry.unit(unit_type))
    }

    pub(crate) fn rebuild_unit_hot_cache(&mut self) {
        self.unit_hot_cache = build_unit_hot_cache(
            &self.registry,
            &self.unit_profiles,
            &self.default_unit_profile,
            &self.work_rules,
            &self.weapon_profiles,
            &self.weapon_proto_indices,
            &self.default_weapon_profile,
            &self.weapon_threat_info,
        );
    }

    pub(crate) fn emit_visual_effect(
        &mut self,
        kind: VisualEffectKind,
        max_ticks: u16,
        actor_team: Option<TeamId>,
        actor_stealth: bool,
        events: &mut TickEvents,
    ) {
        self.emit_visual_effect_from_actor(
            kind,
            max_ticks,
            actor_team,
            actor_stealth,
            None,
            events,
        );
    }

    pub(crate) fn emit_visual_effect_from_actor(
        &mut self,
        kind: VisualEffectKind,
        max_ticks: u16,
        actor_team: Option<TeamId>,
        actor_stealth: bool,
        actor_pos: Option<Vec2Fx>,
        events: &mut TickEvents,
    ) {
        let fx = VisualEffectSnapshot {
            kind,
            age_ticks: 0,
            max_ticks: max_ticks.max(1),
            actor_team,
            actor_stealth,
            actor_pos,
        };
        events.visual_effects.push(fx.clone());
        if self.active_effects.len() < MAX_ACTIVE_EFFECTS {
            self.active_effects.push(fx);
        } else if let Some(slot) = self.active_effects.iter_mut().find(|existing| {
            !matches!(
                existing.kind,
                VisualEffectKind::Explosion {
                    tier: crate::snapshot::ExplosionTier::Nuke,
                    ..
                }
            )
        }) {
            *slot = fx;
        }
    }

    fn tick_visual_effects(&mut self) {
        self.emitters.retain_mut(|e| {
            e.remaining_ticks -= 1;
            e.remaining_ticks > 0
        });
        for fx in &mut self.active_effects {
            fx.age_ticks = fx.age_ticks.saturating_add(1);
        }
        self.active_effects.retain(|fx| fx.age_ticks < fx.max_ticks);
    }

    fn tick_unit_animation_phases(&mut self, events: &mut TickEvents) {
        let profiles = &self.unit_profiles;
        let default_profile = &self.default_unit_profile;
        let has_rigs = !self.limb_rigs.fast.is_empty() || !self.limb_rigs.overflow.is_empty();
        for u in self.units.dense_slice_mut() {
            let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
            if has_rigs && let Some(rigs) = self.limb_rigs.get(u.unit_type.0) {
                let (form, active_rig) =
                    crate::limbs::resolve_unit_limb_rig(u, rigs, profile, &self.map, &self.pathing);
                match active_rig {
                    Some(rig) => rig.update_for_form(u, form, &self.map, 1.0, events),
                    None => {
                        u.limbs = None;
                    }
                }
            }
            if u.under_construction || u.is_embarked() {
                continue;
            }
            if profile.has_rotor {
                let next_rotor = u.rotor_angle_deg.wrapping_add(24);
                u.rotor_angle_deg = if next_rotor >= 360 {
                    next_rotor - 360
                } else {
                    next_rotor
                };
            }
            match profile.role {
                UnitRole::Extractor { tier, branch } => {
                    let step = if branch == ExtractorBranch::Overclocked {
                        18
                    } else {
                        u16::from(tier).saturating_mul(4).saturating_add(2)
                    };
                    u.extractor_pulse_deg = (u.extractor_pulse_deg.wrapping_add(step)) % 360;
                }
                UnitRole::Fabricator { tier } => {
                    let step = u16::from(tier).saturating_mul(4).saturating_add(2);
                    u.extractor_pulse_deg = (u.extractor_pulse_deg.wrapping_add(step)) % 360;
                }
                _ => {}
            }
        }
    }

    /// Query the mounted action without committing resources or changing a queue.
    #[must_use]
    pub fn action_availability(
        &self,
        uid: UnitId,
        ability: AbilityId,
        point: Option<Vec2Fx>,
        slot: Option<u8>,
    ) -> ActionAvailability {
        use ActionAvailability::{Hidden, Locked, NeedsPoint, Valid};
        use rw_types::AbilityEffect as E;
        let Some(u) = self.units.get(uid) else {
            return Hidden;
        };
        let Some((index, ab)) = self
            .unit_abilities(u.unit_type)
            .enumerate()
            .find(|(_, a)| a.id == ability)
        else {
            return Hidden;
        };
        let profile = self.profile_for(u.unit_type);
        let effect = ab.effect_kind();
        let modular = effect == E::Blink && profile.max_module_slots > 0;
        if slot.is_some() && !modular {
            return Hidden;
        }
        match effect {
            E::SpawnPods if self.submerged_form(u) => return Hidden,
            E::BugBeeExplode if u.bee_explode_ticks != 0 => return Hidden,
            E::SubmergeToggle
                if profile.dive_model == crate::specs::DiveModel::Nautilus
                    && self.transport_form(u) == TransportForm::Land =>
            {
                return Hidden;
            }
            E::Blink if !modular && !u.has_blink_upgrade => return Hidden,
            E::InstallBlink if u.has_blink_upgrade => return Hidden,
            E::CancelAfterburner if u.afterburner_ticks == 0 => return Hidden,
            E::Afterburner if u.afterburner_ticks > 0 => return Hidden,
            E::Unavailable => return Hidden,
            _ => {}
        }
        if u.under_construction || u.is_embarked() {
            return Locked("Unit unavailable");
        }
        if ab.energy_cost > 0 && self.player_credits(u.owner) < ab.energy_cost {
            return Locked("Insufficient credits");
        }
        let modular_slot_effect =
            profile.max_module_slots > 0 && is_modular_slot_ability_effect(effect);
        if !modular && !modular_slot_effect && !self.is_unit_ability_ready_ms(uid, index) {
            return Locked("Cooling down");
        }
        if modular {
            if !u
                .modular_slots
                .iter()
                .any(|s| s.kind == ModularSlotKind::Blink)
            {
                return Hidden;
            }
            if !slot.map_or_else(
                || self.can_queue_modular_blink(uid, point),
                |s| self.can_queue_modular_blink_on_slot(uid, s, point),
            ) {
                return Locked("Blink module unavailable or destination blocked");
            }
        } else if effect == E::Blink
            && (u.is_deployed
                || u.deploy_transition_ticks != 0
                || u.blink_cast_ticks != 0
                || u.work_queue.iter().any(|item| {
                    matches!(
                        item.kind,
                        crate::actions::ActionWorkKind::DeployConvert { .. }
                            | crate::actions::ActionWorkKind::CastBlink { .. }
                    )
                }))
        {
            return Locked("Blink requires an idle, mobile caster");
        }
        if effect == E::SpawnPods && u.scout_bot_cast_ticks != 0 {
            return Locked("Already launching");
        }
        if effect == E::LaunchNuke
            && (u.stored_nukes == 0 || !self.nukes_allowed() || !self.config.nukes_enabled)
        {
            return Locked("No warhead available");
        }
        if ab.requires_target() && point.is_none() {
            return NeedsPoint;
        }
        if self.can_activate_ability(uid, ab, point, false) {
            Valid
        } else if effect == E::Transform && u.move_domain == MoveDomain::Air {
            Locked("Landing blocked")
        } else if point.is_some() {
            Locked("Target blocked or out of range")
        } else {
            Locked("Action unavailable")
        }
    }

    /// Whether a dedicated dive or surface command can be issued.
    #[must_use]
    pub fn can_toggle_submerge(&self, uid: UnitId) -> bool {
        self.units.get(uid).is_some_and(|u| {
            let profile = self.profile_for(u.unit_type);
            let sub = if profile.dive_model == crate::specs::DiveModel::Nautilus {
                match self.transport_form(u) {
                    TransportForm::Land => return false,
                    TransportForm::Surface => false,
                    TransportForm::Submerged => true,
                }
            } else {
                u.submerge_target
            };
            !profile.submerged_only && self.can_request_submerge(uid, !sub)
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates feasibility and preconditions for all core and modular abilities before spending credits or cooldowns"
    )]
    #[must_use]
    pub fn can_activate_ability(
        &self,
        uid: UnitId,
        ab_proto: &AbilityProto,
        target_point: Option<Vec2Fx>,
        has_mod_sink: bool,
    ) -> bool {
        use rw_types::AbilityEffect as E;
        let Some(u) = self.units.get(uid) else {
            return false;
        };
        if u.under_construction || u.is_embarked() {
            return false;
        }
        let base_ability = ab_proto.effect_kind();
        if ab_proto.requires_target() && target_point.is_none() {
            return false;
        }
        let profile = self.profile_for(u.unit_type);
        if let Some(kind) = base_ability.module_weapon_slot()
            && !self
                .registry
                .unit(u.unit_type)
                .is_some_and(|p| p.supports_module(kind))
        {
            return false;
        }
        let eff_range = ab_proto.range;
        let is_modular_blink = base_ability == E::Blink && profile.max_module_slots > 0;
        if !is_modular_blink
            && !matches!(base_ability, E::SpawnPods | E::LaunchNuke)
            && eff_range > Fixed::ZERO
            && let Some(pt) = target_point
            && !u
                .ability_origins(base_ability, profile.max_module_slots)
                .any(|origin| origin.distance(pt) <= eff_range)
        {
            return false;
        }

        let max_mod_slots = usize::from(profile.max_module_slots).min(6);
        match base_ability {
            E::DeployToggle => {
                if !profile.can_deploy || u.deploy_transition_ticks != 0 {
                    return false;
                }
                // SA052: Deploy/Undeploy is mutually exclusive with an active or queued Blink cast.
                if u.blink_cast_ticks > 0
                    || u.work_queue
                        .iter()
                        .any(|i| matches!(i.kind, crate::actions::ActionWorkKind::CastBlink { .. }))
                {
                    return false;
                }
                true
            }
            E::Transform => {
                if transform_ticks(ab_proto) == 0
                    || u.transform_ticks > 0
                    || u.is_deployed
                    || u.deploy_transition_ticks > 0
                {
                    return false;
                }
                if u.move_domain == MoveDomain::Air {
                    self.map.tile_at(self.map.world_to_tile(u.pos)).is_some()
                        && self.is_pos_passable_ext(u.pos, MoveDomain::Land, false)
                } else {
                    true
                }
            }
            E::SubmergeToggle => {
                if !profile.can_submerge || profile.submerged_only {
                    return false;
                }
                let next_sub = if profile.dive_model == crate::specs::DiveModel::Nautilus {
                    !self.submerged_form(u)
                } else {
                    !u.submerge_target
                };
                self.can_request_submerge(uid, next_sub)
            }
            E::Revert => {
                !u.is_embarked()
                    && profile.revert_to.is_some()
                    && u.upgrade.is_none()
                    && u.production_queue.len() < crate::unit::MAX_PRODUCTION_QUEUE
                    && !u.production_queue.iter().any(|item| item.is_upgrade)
            }
            E::ModularInstallSmallGun
            | E::ModularInstallTurret
            | E::ModularInstallArtillery
            | E::ModularInstallLightning
            | E::ModularInstallAaTurret
            | E::ModularInstallFabricator
            | E::ModularInstallShieldGen
            | E::ModularInstallSpeed
            | E::ModularInstallLaserDefense
            | E::ModularInstallBlink => self
                .first_eligible_empty_modular_slot(u, max_mod_slots)
                .is_some(),
            E::ModularInstallAntiNuke => {
                (self.nukes_allowed() && self.config.nukes_enabled)
                    && self
                        .first_eligible_empty_modular_slot(u, max_mod_slots)
                        .is_some()
            }
            E::ModularUpgradeSmallGunT2 => {
                max_mod_slots > 0
                    && (0..max_mod_slots).any(|idx| {
                        u.modular_slots[idx].kind == ModularSlotKind::SmallGun
                            && u.modular_slot_children[idx].work_queue.is_empty()
                            && u.modular_slot_children[idx].cooldown_until_ms <= self.sim_clock_ms
                    })
            }
            E::ModularUpgradeTurretT2 => {
                max_mod_slots > 0
                    && (0..max_mod_slots).any(|idx| {
                        u.modular_slots[idx].kind == ModularSlotKind::GunTurret
                            && u.modular_slot_children[idx].work_queue.is_empty()
                            && u.modular_slot_children[idx].cooldown_until_ms <= self.sim_clock_ms
                    })
            }
            E::ModularUpgradeAaTurretT2 | E::ModularUpgradeAaFlak => {
                max_mod_slots > 0
                    && (0..max_mod_slots).any(|idx| {
                        u.modular_slots[idx].kind == ModularSlotKind::AaTurret
                            && u.modular_slot_children[idx].work_queue.is_empty()
                            && u.modular_slot_children[idx].cooldown_until_ms <= self.sim_clock_ms
                    })
            }
            E::ModularUpgradeFabricatorT2 => {
                max_mod_slots > 0
                    && (0..max_mod_slots).any(|idx| {
                        u.modular_slots[idx].kind == ModularSlotKind::Fabricator
                            && u.modular_slot_children[idx].work_queue.is_empty()
                            && u.modular_slot_children[idx].cooldown_until_ms <= self.sim_clock_ms
                    })
            }
            E::ModularReclaimSlot => {
                max_mod_slots > 0
                    && (0..max_mod_slots).any(|idx| {
                        let s = u.modular_slots[idx];
                        let w = u.modular_slot_work[idx];
                        let c = &u.modular_slot_children[idx];
                        s.is_occupied()
                            && c.cooldown_until_ms <= self.sim_clock_ms
                            && (!w.completed
                                || !c
                                    .work_queue
                                    .iter()
                                    .any(|i| i.kind == crate::unit::ModularSlotQueueKind::Reclaim))
                    })
            }
            E::Blink => {
                let Some(dest) = target_point else {
                    return false;
                };
                if ab_proto.blink_cast_ticks.is_none_or(|t| t == 0) {
                    return false;
                }
                if max_mod_slots > 0 {
                    return self
                        .find_modular_blink_slot(uid, Some(dest), eff_range)
                        .is_some();
                }
                let deploy_pending = u.work_queue.iter().any(|w| {
                    matches!(w.kind, crate::actions::ActionWorkKind::DeployConvert { .. })
                });
                u.has_blink_upgrade
                    && !u.is_deployed
                    && u.deploy_transition_ticks == 0
                    && !deploy_pending
                    && u.blink_cast_ticks == 0
                    && self.is_modular_blink_target_clear(uid, self.map.clamp_world_pos(dest))
            }
            E::InstallBlink => {
                !u.has_blink_upgrade
                    && u.blink_install_ticks == 0
                    && ab_proto.blink_install_ticks.is_some_and(|t| t > 0)
            }
            E::Afterburner => u.afterburner_ticks == 0 && boost_ticks(ab_proto, u.max_energy) > 0,
            E::CancelAfterburner => u.afterburner_ticks > 0,
            E::LaunchNuke => {
                (self.nukes_allowed() && self.config.nukes_enabled)
                    && profile.nuke_spec.is_some()
                    && u.stored_nukes > 0
                    && target_point
                        .is_some_and(|pt| self.nuke_launch_target_in_range(u, pt, Some(eff_range)))
            }
            E::SpawnPods => {
                // T09: Explicit in-bounds ground point within inclusive squared limiting range
                // (500 px for Nautilus) and HOVER-passable including live buildings.
                let target_ok = target_point.is_some_and(|pt| {
                    let tile = self.map.world_to_tile(pt);
                    if self.map.tile_at(tile).is_none() {
                        return false;
                    }
                    let limit_px = crate::pixel::pixels(ab_proto.range);
                    if limit_px > 0.0_f32 {
                        let dx = crate::pixel::pixels(pt.x) - crate::pixel::pixels(u.pos.x);
                        let dy = crate::pixel::pixels(pt.y) - crate::pixel::pixels(u.pos.y);
                        if dx * dx + dy * dy > limit_px * limit_px {
                            return false;
                        }
                    }
                    if !self
                        .pathing
                        .is_tile_passable_ext(tile, MoveDomain::Hover, false)
                    {
                        return false;
                    }
                    !self.units.dense_slice().iter().any(|other| {
                        self.occupies_grid(other)
                            && self
                                .structure_layout(other.unit_type)
                                .blocking(self.structure_anchor(other), MoveDomain::Hover)
                                .contains(tile)
                    })
                });
                !self.submerged_form(u)
                    && u.scout_bot_cast_ticks == 0
                    && target_ok
                    && ab_proto.cast_ticks.is_some_and(|t| t > 0)
                    && ab_proto.spawn_count.unwrap_or(1) > 0
                    && ab_proto
                        .spawn_unit
                        .as_deref()
                        .and_then(|code| self.registry.unit_by_code_name(code))
                        .is_some()
            }
            E::BugBeeExplode => {
                self.unit_behavior(u.unit_type) == UnitBehavior::Detonator
                    && ab_proto.cast_ticks.is_some_and(|t| t > 0)
                    && !u.turrets.is_empty()
            }
            E::Emp => target_point.is_some(),
            E::ShieldBoost => u.max_shield > 0,
            E::AreaHeal | E::EmpOvercharge => true,
            E::Script => has_mod_sink,
            E::Unavailable => false,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "deterministic native dispatcher for core signature unit abilities"
    )]
    fn apply_native_ability(
        &mut self,
        team: TeamId,
        uid: UnitId,
        ab_proto: &AbilityProto,
        target_point: Option<Vec2Fx>,
        bound_slot: Option<u8>,
        events: &mut TickEvents,
    ) {
        use rw_types::AbilityEffect as E;
        let params = ab_proto.parameters();
        let base_ability = ab_proto.effect_kind();
        let Some((unit_type, pos)) = self.units.get(uid).map(|u| (u.unit_type, u.pos)) else {
            return;
        };
        let profile = self.profile_for(unit_type).clone();
        let proto_shield = self
            .registry
            .unit(unit_type)
            .map_or(0, |p| p.max_shield.max(0));

        match base_ability {
            E::BugBeeExplode => {
                let owner = self.units.get(uid).map_or(PlayerId(0), |u| u.owner);
                let ticks = cast_ticks(ab_proto.cast_ticks).max(1);
                let rate = 1.0_f32 / f32::from(ticks);
                self.enqueue_work_item(
                    uid,
                    crate::actions::ActionWorkItem::new(
                        0,
                        crate::actions::ActionWorkKind::BugBeeExplode {
                            ability_id: ab_proto.id,
                        },
                        0,
                        owner,
                        rate,
                        false,
                        true,
                        false,
                    ),
                );
            }
            E::DeployToggle if profile.can_deploy => {
                if self.units.get(uid).is_some_and(|u| {
                    u.blink_cast_ticks > 0
                        || u.work_queue.iter().any(|i| {
                            matches!(i.kind, crate::actions::ActionWorkKind::CastBlink { .. })
                        })
                }) {
                    return;
                }
                let (next_deployed, u_owner) = self
                    .units
                    .get(uid)
                    .map_or((false, PlayerId(0)), |u| (!u.is_deployed, u.owner));
                let duration = if next_deployed {
                    profile.effective_deploy_ticks()
                } else {
                    profile.effective_undeploy_ticks()
                };
                if duration == 0 {
                    let (proto_is_structure, deployed_is_building) =
                        self.registry.unit(unit_type).map_or((false, false), |pr| {
                            (
                                pr.traits.is_structure.unwrap_or(false),
                                pr.traits.footprint_tiles.is_some(),
                            )
                        });
                    let mut structure_changed = false;
                    if let Some(u) = self.units.get_mut(uid) {
                        let prev_structure = u.is_structure;
                        u.is_deployed = next_deployed;
                        if deployed_is_building {
                            u.is_structure = if next_deployed {
                                true
                            } else {
                                proto_is_structure
                            };
                        }
                        structure_changed = u.is_structure != prev_structure;
                        self.spatial_combat_clean = false;
                        self.building_obstacles_dirty = true;
                        if next_deployed {
                            u.move_speed = Fixed::ZERO;
                            u.vel = Vec2Fx::ZERO;
                            u.clear_orders();
                            if profile.deployed_max_shield > 0
                                && u.max_shield < profile.deployed_max_shield
                            {
                                u.max_shield = profile.deployed_max_shield;
                                u.set_shield(0);
                            }
                        } else {
                            u.move_speed = u.base_move_speed;
                            u.max_shield = proto_shield;
                            u.set_shield_balance(u.shield_balance());
                        }
                    }
                    if structure_changed {
                        self.sync_pathing_building_obstacles();
                    }
                } else {
                    // T01: Authoritative deploy/undeploy rate from `WorkRules` (fallback to 1 / ticks).
                    let wr = self.work_rules(unit_type);
                    let (rate, high_priority) = if profile.deploy_uses_factory_speed {
                        let base_ticks = if next_deployed {
                            profile.deploy_ticks
                        } else {
                            profile.undeploy_ticks
                        };
                        (1.0_f32 / f32::from(base_ticks.max(1)), true)
                    } else if next_deployed {
                        (
                            wr.deploy_rate.unwrap_or_else(|| {
                                1.0_f32 / f32::from(profile.deploy_ticks.max(1))
                            }),
                            false,
                        )
                    } else {
                        (
                            wr.undeploy_rate.unwrap_or_else(|| {
                                1.0_f32 / f32::from(profile.undeploy_ticks.max(1))
                            }),
                            false,
                        )
                    };
                    let deploy_cancelable = self
                        .registry
                        .unit(unit_type)
                        .is_none_or(|pr| pr.traits.footprint_tiles.is_none());
                    self.enqueue_work_item(
                        uid,
                        crate::actions::ActionWorkItem::new(
                            0,
                            crate::actions::ActionWorkKind::DeployConvert {
                                target_deployed: next_deployed,
                            },
                            0,
                            u_owner,
                            rate,
                            high_priority,
                            deploy_cancelable,
                            next_deployed,
                        ),
                    );
                }
                if profile.deploy_ticks == 0
                    && self
                        .units
                        .get(uid)
                        .is_some_and(|u| u.is_deployed && self.occupies_grid(u))
                    && let Some(clear_area) = self.units.get(uid).map(|u| {
                        let anchor = self.structure_anchor(u);
                        self.construction_footprint(u.unit_type, anchor)
                    })
                {
                    let overlapping_wrecks: Vec<_> = self
                        .wrecks
                        .dense_slice()
                        .iter()
                        .filter(|w| clear_area.contains(self.map.world_to_tile(w.pos)))
                        .map(|w| w.id)
                        .collect();
                    for wid in overlapping_wrecks {
                        let _ = self.wrecks.remove(wid);
                    }
                }
            }
            E::SubmergeToggle if profile.can_submerge && !profile.submerged_only => {
                let next_sub = self.units.get(uid).is_some_and(|u| {
                    if profile.dive_model == crate::specs::DiveModel::Nautilus {
                        !self.submerged_form(u)
                    } else {
                        !u.submerge_target
                    }
                });
                let _ = self.apply_submerge_request(uid, next_sub, events);
            }
            E::Transform => {
                let can_land = self.map.tile_at(self.map.world_to_tile(pos)).is_some()
                    && self.is_pos_passable_ext(pos, MoveDomain::Land, false);
                let Some((to_air, u_owner)) = self
                    .units
                    .get(uid)
                    .filter(|u| u.transform_ticks == 0)
                    .map(|u| (u.move_domain != MoveDomain::Air, u.owner))
                else {
                    return;
                };
                if to_air || can_land {
                    let rate = ab_proto
                        .build_speed_rate
                        .filter(|&r| r > 0.0_f32)
                        .unwrap_or_else(|| 1.0_f32 / f32::from(transform_ticks(ab_proto).max(1)));
                    self.enqueue_work_item(
                        uid,
                        crate::actions::ActionWorkItem::new(
                            0,
                            crate::actions::ActionWorkKind::TransformConvert { target_air: to_air },
                            0,
                            u_owner,
                            rate,
                            false,
                            true,
                            true,
                        ),
                    );
                }
            }
            E::Afterburner => {
                if let Some(u) = self.units.get_mut(uid) {
                    u.afterburner_ticks = boost_ticks(ab_proto, u.max_energy);
                    u.boost_energy_drain_per_tick = ab_proto
                        .boost_energy_drain_per_tick
                        .map_or(Fixed::ZERO, ability_fixed);
                    if u.max_energy > Fixed::ZERO {
                        u.set_energy_balance(u.max_energy.to_f32());
                        u.energy_recharging = false;
                    }
                    if let Some(mult) = ab_proto.boost_speed_mult {
                        u.move_speed = u.base_move_speed.saturating_mul(ability_fixed(mult));
                    }
                    if let Some(rate) = ab_proto.boost_turn_rate_deg_per_tick {
                        let raw = (ability_millionths(rate) * 65_536 + 180_000_000) / 360_000_000;
                        u.turn_rate_per_tick = u16::try_from(raw).unwrap_or(u16::MAX);
                    }
                }
            }
            E::CancelAfterburner => {
                let base_turn = self
                    .registry
                    .unit(unit_type)
                    .map_or(0, |p| p.turn_rate_per_tick);
                if let Some(u) = self.units.get_mut(uid) {
                    u.afterburner_ticks = 0;
                    if u.max_energy > Fixed::ZERO {
                        u.set_energy_balance(u.max_energy.to_f32());
                        u.energy_recharging = false;
                    }
                    if !u.is_deployed && u.deploy_transition_ticks == 0 {
                        u.move_speed = u.base_move_speed;
                    }
                    u.turn_rate_per_tick = base_turn;
                }
            }
            E::Revert => {
                self.handle_revert_structure_with_events(team, uid, Some(events));
            }
            E::LaunchNuke => {
                if let Some(dest) = target_point {
                    let _ = self.handle_launch_nuke(team, uid, dest, events);
                }
            }
            E::ShieldBoost => {
                if let Some(u) = self.units.get_mut(uid)
                    && u.max_shield > 0
                {
                    u.set_shield_balance(
                        u.shield_balance() + f32::from_bits(Single::from_int(params.amount)),
                    );
                }
            }
            E::Emp | E::EmpOvercharge => {
                // EMP drains shields and deals light
                // hull shock. Scans `self.units` directly so tick-0 / pre-rebuild casts never read
                // an empty or stale spatial grid.
                let center = target_point.map_or(pos, |pt| self.map.clamp_world_pos(pt));
                let radius = params.radius;
                let r_raw = u128::from(radius.to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let mut targets: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        Self::are_teams_hostile(team, u.team)
                            && !u.is_embarked()
                            && !u.is_submerged
                            && center.distance_sq_raw(u.pos) <= r_sq
                    })
                    .map(|u| u.id)
                    .collect();
                targets.sort_unstable();
                for tid in targets {
                    self.apply_damage_with_modifiers(
                        tid,
                        Some(uid),
                        None,
                        params.amount,
                        0,
                        100,
                        params.shield_damage_mult_pct,
                        events,
                    );
                }
            }
            E::AreaHeal => {
                // Restores hull HP to the caster and nearby damaged allies around target/caster
                // using the exact resolved `params.amount` (`P13`).
                if params.amount > 0 {
                    let center = target_point.map_or(pos, |pt| self.map.clamp_world_pos(pt));
                    let heal_bits = Single::from_int(params.amount);
                    if let Some(u) = self.units.get_mut(uid) {
                        u.add_hp_f32_bits(heal_bits);
                    }
                    let r_raw = u128::from(params.radius.to_raw().unsigned_abs());
                    let r_sq = r_raw.saturating_mul(r_raw);
                    for ally in self.units.dense_slice_mut() {
                        if ally.team == team
                            && ally.id != uid
                            && !ally.under_construction
                            && !ally.is_embarked()
                            && ally.hp < ally.max_hp
                            && center.distance_sq_raw(ally.pos) <= r_sq
                        {
                            ally.add_hp_f32_bits(heal_bits);
                        }
                    }
                }
            }
            E::ModularInstallSmallGun
            | E::ModularInstallTurret
            | E::ModularInstallArtillery
            | E::ModularInstallLightning
            | E::ModularInstallAaTurret
            | E::ModularInstallFabricator
            | E::ModularInstallShieldGen
            | E::ModularInstallLaserDefense
            | E::ModularInstallAntiNuke
            | E::ModularInstallSpeed
            | E::ModularInstallBlink
                if profile.max_module_slots > 0 =>
            {
                let kind = match base_ability {
                    E::ModularInstallSmallGun => ModularSlotKind::SmallGun,
                    E::ModularInstallTurret => ModularSlotKind::GunTurret,
                    E::ModularInstallArtillery => ModularSlotKind::Artillery,
                    E::ModularInstallLightning => ModularSlotKind::Lightning,
                    E::ModularInstallAaTurret => ModularSlotKind::AaTurret,
                    E::ModularInstallFabricator => ModularSlotKind::Fabricator,
                    E::ModularInstallShieldGen => ModularSlotKind::ShieldGen,
                    E::ModularInstallLaserDefense => ModularSlotKind::LaserDefense,
                    E::ModularInstallAntiNuke => ModularSlotKind::AntiNuke,
                    E::ModularInstallSpeed => ModularSlotKind::Speed,
                    _ => ModularSlotKind::Blink,
                };
                let max_slots = usize::from(profile.max_module_slots).min(6);
                let paid = ab_proto.energy_cost.max(0);
                if let Some(empty_idx) = self
                    .units
                    .get(uid)
                    .and_then(|u| self.first_eligible_empty_modular_slot(u, max_slots))
                {
                    self.begin_installation(uid, empty_idx);
                    if let Some(u) = self.units.get_mut(uid) {
                        u.modular_slots[empty_idx] = ModularSlotState::installed(kind, paid);
                        u.modular_slot_work[empty_idx] = ModularSlotWork::starting();
                        u.modular_slot_income_timers[empty_idx] =
                            u16::from(kind != ModularSlotKind::ShieldGen);
                        let child = &mut u.modular_slot_children[empty_idx];
                        // P3SC-010: Reset runtime state BEFORE initializing `income_timer_bits = 1.0f`
                        // so Modular Fabricator payouts align with `handle_modular_slot_action`.
                        child.reset_module_runtime_state();
                        child.build_fraction_bits = 0;
                        child.income_timer_bits = 1.0_f32.to_bits();
                        child.work_queue.clear();
                        if kind == ModularSlotKind::ShieldGen {
                            child.install_auto_trigger_pending = true;
                        }
                    }
                    self.sync_modular_spider_state(uid);
                }
            }
            E::ModularUpgradeSmallGunT2
            | E::ModularUpgradeTurretT2
            | E::ModularUpgradeAaTurretT2
            | E::ModularUpgradeAaFlak
            | E::ModularUpgradeFabricatorT2
                if profile.max_module_slots > 0 =>
            {
                let target_kind = match base_ability {
                    E::ModularUpgradeSmallGunT2 => ModularSlotKind::SmallGunT2,
                    E::ModularUpgradeTurretT2 => ModularSlotKind::GunTurretT2,
                    E::ModularUpgradeAaTurretT2 => ModularSlotKind::AaTurretT2,
                    E::ModularUpgradeAaFlak => ModularSlotKind::AaFlak,
                    _ => ModularSlotKind::FabricatorT2,
                };
                if let Some(req) = target_kind.required_base_slot()
                    && let Some(slot_idx) = self.units.get(uid).and_then(|u| {
                        let max_s = usize::from(profile.max_module_slots).min(6);
                        (0..max_s)
                            .find(|&idx| {
                                u.modular_slots[idx].kind == req
                                    && u.modular_slot_work[idx].completed
                                    && u.modular_slot_children[idx].work_queue.is_empty()
                                    && u.modular_slot_children[idx].cooldown_until_ms
                                        <= self.sim_clock_ms
                            })
                            .or_else(|| {
                                (0..max_s).find(|&idx| {
                                    u.modular_slots[idx].kind == req
                                        && !u.modular_slot_work[idx].completed
                                        && u.modular_slot_children[idx].work_queue.is_empty()
                                        && u.modular_slot_children[idx].cooldown_until_ms
                                            <= self.sim_clock_ms
                                })
                            })
                    })
                    && let Some(u) = self.units.get_mut(uid)
                {
                    let paid = ab_proto.energy_cost.max(0);
                    u.modular_slot_children[slot_idx].work_queue.push(
                        crate::unit::ModularSlotQueueItem {
                            kind: crate::unit::ModularSlotQueueKind::Upgrade(target_kind),
                            paid_credits: paid,
                            progress_bits: 0,
                        },
                    );
                    let work = &mut u.modular_slot_work[slot_idx];
                    let total_ticks = crate::unit::ModularSlotQueueKind::Upgrade(target_kind)
                        .nominal_ticks()
                        .max(1);
                    work.pending_action = Some(ModularSlotPendingAction::Upgrade(target_kind));
                    work.action_progress_ticks = 0;
                    work.action_total_ticks = total_ticks;
                    work.action_paid_credits = paid;
                    if work.completed {
                        work.just_started = false;
                    }
                }
            }
            E::ModularReclaimSlot if profile.max_module_slots > 0 => {
                let max_slots = usize::from(profile.max_module_slots).min(6);
                if let Some(slot_idx) = self.units.get(uid).and_then(|u| {
                    (0..max_slots).rev().find(|&idx| {
                        u.modular_slots[idx].is_occupied()
                            && u.modular_slot_children[idx].cooldown_until_ms <= self.sim_clock_ms
                            && (!u.modular_slot_work[idx].completed
                                || !u.modular_slot_children[idx]
                                    .work_queue
                                    .iter()
                                    .any(|i| i.kind == crate::unit::ModularSlotQueueKind::Reclaim))
                    })
                }) {
                    let _ = self.handle_modular_slot_action(
                        team,
                        uid,
                        u8::try_from(slot_idx).unwrap_or(0),
                        ModularSlotAction::Reclaim,
                    );
                }
            }
            E::InstallBlink => {
                let owner = self.units.get(uid).map_or(PlayerId(0), |u| u.owner);
                let base_ticks = cast_ticks(ab_proto.blink_install_ticks).max(1);
                let rate = 1.0_f32 / f32::from(base_ticks);
                self.enqueue_work_item(
                    uid,
                    crate::actions::ActionWorkItem::new(
                        0,
                        crate::actions::ActionWorkKind::InstallBlink,
                        ab_proto.energy_cost,
                        owner,
                        rate,
                        false,
                        true,
                        false,
                    ),
                );
            }
            E::Blink => {
                if let Some(dest) = target_point {
                    let clamped = self.map.clamp_world_pos(dest);
                    if profile.max_module_slots > 0 {
                        let owner = self.units.get(uid).map_or(PlayerId(0), |u| u.owner);
                        if let Some((slot_idx, completed)) = match bound_slot {
                            Some(slot) => self
                                .can_queue_modular_blink_on_slot(uid, slot, Some(dest))
                                .then(|| {
                                    let i = usize::from(slot);
                                    (
                                        i,
                                        self.units
                                            .get(uid)
                                            .is_some_and(|u| u.modular_slot_work[i].completed),
                                    )
                                }),
                            None => self.find_modular_blink_slot(uid, Some(dest), ab_proto.range),
                        } {
                            if completed {
                                self.dispatch_modular_blink_cast(
                                    uid,
                                    owner,
                                    slot_idx,
                                    clamped,
                                    ab_proto.id,
                                );
                            } else if let Some(u) = self.units.get_mut(uid) {
                                // B02: Persist Blink destination on the installing child until
                                // self-build finishes; cooldown starts when the action executes.
                                u.modular_slot_children[slot_idx].queued_blink =
                                    Some(crate::unit::QueuedModularBlink {
                                        target: clamped,
                                        ability_id: ab_proto.id,
                                    });
                            }
                        }
                    } else {
                        let owner = self.units.get(uid).map_or(PlayerId(0), |u| u.owner);
                        let base_ticks = cast_ticks(ab_proto.blink_cast_ticks).max(1);
                        let rate = 1.0_f32 / f32::from(base_ticks);
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "cooldown tick counts fit cleanly in binary32"
                        )]
                        let cd_secs = ab_proto.cooldown_ticks as f32 / 60.0_f32;
                        let cd_ms = crate::actions::cooldown_duration_ms(cd_secs);
                        // T19/T20/SA054: Retain active/queued route; Support Hovertank Blink is cancelable.
                        self.enqueue_work_item(
                            uid,
                            crate::actions::ActionWorkItem::new(
                                0,
                                crate::actions::ActionWorkKind::CastBlink {
                                    target: clamped,
                                    ability_id: ab_proto.id,
                                    cooldown_ms: cd_ms,
                                    is_modular: false,
                                },
                                ab_proto.energy_cost,
                                owner,
                                rate,
                                true,
                                true,
                                true,
                            ),
                        );
                    }
                }
            }
            E::SpawnPods => {
                let Some(payload) = ab_proto
                    .spawn_unit
                    .as_deref()
                    .and_then(|code| self.registry.unit_by_code_name(code))
                else {
                    return;
                };
                let owner = self.units.get(uid).map_or(PlayerId(0), |u| u.owner);
                let Some(dest) = target_point else {
                    return;
                };
                let count = ab_proto.spawn_count.unwrap_or(1);
                // T03/T04/T19/T20: Shared producer queue, preserved across Dive/Surface,
                // 3.5s at ×2 = 105 updates, route retained, phase-locked `cannot_move`.
                let cx = self.producer_factory_speed(unit_type);
                let raw_ticks = f32::from(cast_ticks(ab_proto.cast_ticks).max(1)) * cx;
                let rate = 1.0_f32 / raw_ticks;
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "cooldown tick counts fit cleanly in binary32"
                )]
                let cd_secs = ab_proto.cooldown_ticks as f32 / 60.0_f32;
                let cd_ms = crate::actions::cooldown_duration_ms(cd_secs);
                self.enqueue_work_item(
                    uid,
                    crate::actions::ActionWorkItem::new(
                        0,
                        crate::actions::ActionWorkKind::LaunchScoutPod {
                            target: dest,
                            payload: payload.id,
                            count,
                            ability_id: ab_proto.id,
                            cooldown_ms: cd_ms,
                        },
                        ab_proto.energy_cost,
                        owner,
                        rate,
                        false,
                        true,
                        true,
                    ),
                );
            }
            _ => {}
        }
    }

    /// Triggers a deterministic nuclear detonation with a `75`-tick (`1.25 s`) expanding shockwave
    /// and a `15 t` / `360`-tick (`6.0 s`) temporary impact fog revealer for `team`.
    #[expect(
        clippy::too_many_arguments,
        reason = "nuke detonation tracks team, source unit, owning player for allied safety, position, radius, and damage"
    )]
    pub(crate) fn trigger_nuke_detonation(
        &mut self,
        team: TeamId,
        source: Option<UnitId>,
        source_owner: Option<PlayerId>,
        pos: Vec2Fx,
        blast_radius: Fixed,
        core_damage: i32,
        reveal_fog: bool,
        events: &mut TickEvents,
    ) {
        self.spawn_explosion_emitters(pos);
        if !self.is_over_liquid_at(pos) {
            self.try_add_ground_mark(
                crate::pixel::pixels(pos.x),
                crate::pixel::pixels(pos.y),
                GroundMarkCategory::Nuclear,
            );
        }
        events.nuke_detonations.push(NukeDetonationEvent {
            team,
            pos,
            blast_radius,
            core_damage,
        });
        self.emit_visual_effect(
            VisualEffectKind::Explosion {
                pos,
                radius: blast_radius,
                tier: ExplosionTier::Nuke,
            },
            75,
            Some(team),
            false,
            events,
        );
        if reveal_fog {
            // One-shot fog revealer (`15 t` radius, `360 t` = `6.0 s`) if not already triggered on descent (`V10`).
            self.fog
                .add_temp_area_reveal_for_viewer(team, source_owner, pos, 15, 360, self.tick);
            self.fog_dirty = true;
        }
        self.active_nuke_waves.push(NukeShockwave {
            team,
            source,
            source_owner,
            pos,
            blast_radius,
            core_damage,
            born_tick: self.tick,
            defer_first_tick: self.in_instant_shot_pass,
            age_ticks: 0,
            duration_ticks: 75,
            impact_height_px: 0.0,
            area_domain: rw_types::AreaDamageDomain::Both,
            friendly_fire: true,
            hits_underwater_always: false,
            already_hit: Vec::new(),
            already_hit_trees: Vec::new(),
        });
    }

    /// Resolves the unit's authored modular install/upgrade ability credit cost, if any (`P12`).
    #[must_use]
    pub fn modular_ability_cost(
        &self,
        unit_type: UnitTypeId,
        kind: ModularSlotKind,
        is_upgrade: bool,
    ) -> Option<i32> {
        use rw_types::AbilityEffect as E;
        let expected = match (is_upgrade, kind) {
            (false, ModularSlotKind::SmallGun) => E::ModularInstallSmallGun,
            (false, ModularSlotKind::GunTurret) => E::ModularInstallTurret,
            (false, ModularSlotKind::Artillery) => E::ModularInstallArtillery,
            (false, ModularSlotKind::Lightning) => E::ModularInstallLightning,
            (false, ModularSlotKind::AaTurret) => E::ModularInstallAaTurret,
            (false, ModularSlotKind::Fabricator) => E::ModularInstallFabricator,
            (false, ModularSlotKind::ShieldGen) => E::ModularInstallShieldGen,
            (false, ModularSlotKind::LaserDefense) => E::ModularInstallLaserDefense,
            (false, ModularSlotKind::AntiNuke) => E::ModularInstallAntiNuke,
            (false, ModularSlotKind::Speed) => E::ModularInstallSpeed,
            (false, ModularSlotKind::Blink) => E::ModularInstallBlink,
            (true, ModularSlotKind::SmallGunT2) => E::ModularUpgradeSmallGunT2,
            (true, ModularSlotKind::GunTurretT2) => E::ModularUpgradeTurretT2,
            (true, ModularSlotKind::AaTurretT2) => E::ModularUpgradeAaTurretT2,
            (true, ModularSlotKind::AaFlak) => E::ModularUpgradeAaFlak,
            (true, ModularSlotKind::FabricatorT2) => E::ModularUpgradeFabricatorT2,
            _ => return None,
        };
        self.unit_abilities(unit_type)
            .find(|a| a.effect_kind() == expected)
            .map(|a| a.energy_cost.max(0))
    }

    /// Returns the effective credit cost charged by simulation for a modular slot install or
    /// upgrade, preferring the unit's authored ability cost over `kind.cost()` (`RC1362`).
    #[must_use]
    pub fn modular_slot_cost(
        &self,
        unit_type: UnitTypeId,
        kind: ModularSlotKind,
        is_upgrade: bool,
    ) -> i32 {
        self.modular_ability_cost(unit_type, kind, is_upgrade)
            .unwrap_or_else(|| kind.cost())
    }

    /// Executes an explicit slot-targeted Modular Spider install (starts 1,000-tick self-build),
    /// timed T2/branch upgrade (480t Fabricator T2 / 960t weapons), or reclaim (immediate full
    /// cancel refund if unfinished; 180-tick timed reclaim with 50% declared-price refund if completed).
    /// Total stored + queued Anti-Nuke interceptors on one Modular Spider slot (`S04`).
    #[must_use]
    pub(crate) fn modular_slot_interceptor_total(u: &UnitState, s_idx: usize) -> u16 {
        let child = &u.modular_slot_children[s_idx];
        let queued = u16::try_from(
            child
                .work_queue
                .iter()
                .filter(|item| item.kind == crate::unit::ModularSlotQueueKind::BuildInterceptor)
                .count(),
        )
        .unwrap_or(0);
        child.stored_interceptors.saturating_add(queued)
    }

    /// Returns the first empty modular socket index eligible for a new installation
    /// (unoccupied and free of the 2-second cancellation cooldown).
    fn first_eligible_empty_modular_slot(&self, u: &UnitState, max_slots: usize) -> Option<usize> {
        let cap = max_slots.min(6);
        (0..cap).find(|&idx| {
            !u.modular_slots[idx].is_occupied()
                && u.modular_slot_children[idx].cooldown_until_ms <= self.sim_clock_ms
        })
    }

    /// Computes a Modular Spider child attachment slot's live world position in tiles
    /// using the unified binary32 pixel transform (`S06`, `SC-045`).
    #[must_use]
    pub(crate) fn modular_slot_world_pos(u: &UnitState, s_idx: usize) -> Vec2Fx {
        u.modular_slot_world_pos(s_idx)
    }

    /// Resolves the modular Blink ability prototype and slot index on `unit_type`, if authored.
    fn modular_blink_ability_info(
        &self,
        unit_type: UnitTypeId,
    ) -> Option<(usize, rw_types::AbilityProto)> {
        self.unit_abilities(unit_type)
            .enumerate()
            .find(|(_, a)| a.effect_kind() == rw_types::AbilityEffect::Blink)
            .map(|(idx, a)| (idx, a.clone()))
    }

    /// Evaluates whether one specific Blink slot on `spider_id` can accept a Blink request now
    /// (either executing immediately if completed, or queuing behind self-build if installing).
    fn modular_blink_slot_ready(
        &self,
        u: &UnitState,
        s_idx: usize,
        target: Option<Vec2Fx>,
        range: Fixed,
    ) -> bool {
        if u.modular_slots[s_idx].kind != ModularSlotKind::Blink {
            return false;
        }
        let child = &u.modular_slot_children[s_idx];
        if child.cooldown_until_ms > self.sim_clock_ms
            || child.blink_cooldown_until_ms > self.sim_clock_ms
        {
            return false;
        }
        if child.queued_blink.is_some() {
            return false;
        }
        if let Some(dest) = target {
            let clamped = self.map.clamp_world_pos(dest);
            if range > Fixed::ZERO
                && Self::modular_slot_world_pos(u, s_idx).distance(clamped) > range
            {
                return false;
            }
            if !self.is_modular_blink_target_clear(u.id, clamped) {
                return false;
            }
        }
        true
    }

    /// Finds the best eligible Blink module slot on `spider_id` for `target` within `range`,
    /// preferring a ready completed slot over an installing slot (`B02`).
    #[must_use]
    pub(crate) fn find_modular_blink_slot(
        &self,
        spider_id: UnitId,
        target: Option<Vec2Fx>,
        range: Fixed,
    ) -> Option<(usize, bool)> {
        let u = self.units.get(spider_id)?;
        let max_slots = usize::from(self.profile_for(u.unit_type).max_module_slots).min(6);
        if u.under_construction || u.is_embarked() || max_slots == 0 {
            return None;
        }
        let mut installing_fallback: Option<usize> = None;
        for s_idx in 0..max_slots {
            if !self.modular_blink_slot_ready(u, s_idx, target, range) {
                continue;
            }
            if u.modular_slot_work[s_idx].completed {
                return Some((s_idx, true));
            }
            if installing_fallback.is_none() {
                installing_fallback = Some(s_idx);
            }
        }
        installing_fallback.map(|idx| (idx, false))
    }

    /// Synchronizes the parent Modular Spider's Blink ability cooldown mirror from its per-slot
    /// child Blink cooldowns so HUD indicators reflect the soonest available Blink socket.
    pub(crate) fn sync_modular_blink_ability_cooldown(&mut self, spider_id: UnitId) {
        let Some(u_type) = self.units.get(spider_id).map(|u| u.unit_type) else {
            return;
        };
        let max_slots = usize::from(self.profile_for(u_type).max_module_slots).min(6);
        if max_slots == 0 {
            return;
        }
        let Some((ab_idx, _)) = self.modular_blink_ability_info(u_type) else {
            return;
        };
        let Some(u) = self.units.get_mut(spider_id) else {
            return;
        };
        if ab_idx >= u.ability_cooldown_until_ms.len() {
            u.ability_cooldown_until_ms.resize(ab_idx + 1, 0);
        }
        let mut any_blink_slot = false;
        let mut any_ready = false;
        let mut soonest_expiry = i32::MAX;
        for s_idx in 0..max_slots {
            if u.modular_slots[s_idx].kind != ModularSlotKind::Blink {
                continue;
            }
            any_blink_slot = true;
            let child = &u.modular_slot_children[s_idx];
            let expiry = child.blink_cooldown_until_ms.max(child.cooldown_until_ms);
            if expiry <= self.sim_clock_ms {
                any_ready = true;
                break;
            }
            soonest_expiry = soonest_expiry.min(expiry);
        }
        if !any_blink_slot || any_ready || soonest_expiry == i32::MAX {
            u.ability_cooldown_until_ms[ab_idx] = 0;
        } else {
            u.ability_cooldown_until_ms[ab_idx] = soonest_expiry;
        }
    }

    /// Executes a Blink action from child slot `s_idx` on `spider_id`: starts that child's
    /// 30-second cooldown and enqueues the parent's non-cancelable high-priority Blink cast
    /// if the parent is not already casting Blink (`B02`).
    pub(crate) fn dispatch_modular_blink_cast(
        &mut self,
        spider_id: UnitId,
        owner: PlayerId,
        s_idx: usize,
        target: Vec2Fx,
        ability_id: rw_types::AbilityId,
    ) {
        let Some((u_type, can_cast_parent)) = self.units.get(spider_id).map(|u| {
            let parent_busy = u.blink_cast_ticks > 0
                || u.work_queue
                    .iter()
                    .any(|i| matches!(i.kind, crate::actions::ActionWorkKind::CastBlink { .. }));
            (
                u.unit_type,
                !u.under_construction && !u.is_embarked() && !parent_busy,
            )
        }) else {
            return;
        };
        let ab_proto = self
            .unit_abilities(u_type)
            .find(|a| a.id == ability_id)
            .or_else(|| {
                self.unit_abilities(u_type)
                    .find(|a| a.effect_kind() == rw_types::AbilityEffect::Blink)
            })
            .cloned();
        let resolved_ab_id = ab_proto.as_ref().map_or(ability_id, |a| a.id);
        let base_ticks = u16::try_from(
            ab_proto
                .as_ref()
                .and_then(|a| a.blink_cast_ticks)
                .unwrap_or(210),
        )
        .unwrap_or(u16::MAX)
        .saturating_add(1)
        .max(1);
        let rate = 1.0_f32 / f32::from(base_ticks);
        let cd_ticks = ab_proto.as_ref().map_or(1_800, |a| a.cooldown_ticks);
        #[expect(
            clippy::cast_precision_loss,
            reason = "cooldown tick counts fit cleanly in binary32"
        )]
        let cd_secs = cd_ticks as f32 / 60.0_f32;
        let cd_ms = crate::actions::cooldown_duration_ms(cd_secs);
        if let Some(u) = self.units.get_mut(spider_id)
            && s_idx < u.modular_slot_children.len()
        {
            u.modular_slot_children[s_idx].blink_cooldown_until_ms =
                self.sim_clock_ms.saturating_add(cd_ms);
        }
        self.sync_modular_blink_ability_cooldown(spider_id);
        if !can_cast_parent {
            return;
        }
        let clamped = self.map.clamp_world_pos(target);
        self.enqueue_work_item(
            spider_id,
            crate::actions::ActionWorkItem::new(
                0,
                crate::actions::ActionWorkKind::CastBlink {
                    target: clamped,
                    ability_id: resolved_ab_id,
                    cooldown_ms: cd_ms,
                    is_modular: true,
                },
                0,
                owner,
                rate,
                true,
                false,
                true,
            ),
        );
    }

    /// Returns the authoritative quote for one specific `(slot_index, action)` on `spider_id`
    /// (`B02` / client HUD hook).
    #[must_use]
    pub fn modular_slot_action_quote(
        &self,
        spider_id: UnitId,
        slot_index: u8,
        action: ModularSlotAction,
    ) -> Option<crate::unit::ModularSlotActionQuote> {
        self.quote_modular_slot(spider_id, slot_index)
            .into_iter()
            .find(|q| q.action == action)
    }

    /// Returns `true` when `action` on `spider_id`'s `slot_index` is currently quoted and
    /// available to issue (`B02` / client HUD hook).
    #[must_use]
    pub fn can_execute_modular_slot_action(
        &self,
        spider_id: UnitId,
        slot_index: u8,
        action: ModularSlotAction,
    ) -> bool {
        self.modular_slot_action_quote(spider_id, slot_index, action)
            .is_some_and(|q| q.available)
    }

    /// Returns `true` when `slot_index` on `spider_id` hosts a Blink module that can execute or
    /// queue Blink now (optionally validating `target` against that socket's range and Hover
    /// passability; `B02` / client HUD hook).
    #[must_use]
    pub fn can_queue_modular_blink_on_slot(
        &self,
        spider_id: UnitId,
        slot_index: u8,
        target: Option<Vec2Fx>,
    ) -> bool {
        let s_idx = usize::from(slot_index);
        let Some(u) = self.units.get(spider_id) else {
            return false;
        };
        let max_slots = usize::from(self.profile_for(u.unit_type).max_module_slots).min(6);
        if u.under_construction || u.is_embarked() || max_slots == 0 || s_idx >= max_slots {
            return false;
        }
        let range = self
            .modular_blink_ability_info(u.unit_type)
            .map_or(Fixed::from_int(35), |(_, a)| a.range);
        self.modular_blink_slot_ready(u, s_idx, target, range)
    }

    /// Returns `true` when any Blink module socket on `spider_id` (completed or installing) can
    /// execute or queue Blink now (`B02` / client HUD hook).
    #[must_use]
    pub fn can_queue_modular_blink(&self, spider_id: UnitId, target: Option<Vec2Fx>) -> bool {
        let Some(u) = self.units.get(spider_id) else {
            return false;
        };
        let max_slots = usize::from(self.profile_for(u.unit_type).max_module_slots).min(6);
        if u.under_construction || u.is_embarked() || max_slots == 0 {
            return false;
        }
        let range = self
            .modular_blink_ability_info(u.unit_type)
            .map_or(Fixed::from_int(35), |(_, a)| a.range);
        self.find_modular_blink_slot(spider_id, target, range)
            .is_some()
    }

    /// Returns `true` when `slot_index` on `spider_id` currently holds a Blink action waiting in
    /// its child queue (`B02` / client HUD hook).
    #[must_use]
    pub fn modular_slot_has_queued_blink(&self, spider_id: UnitId, slot_index: u8) -> bool {
        let s_idx = usize::from(slot_index);
        self.units.get(spider_id).is_some_and(|u| {
            s_idx < u.modular_slot_children.len()
                && u.modular_slot_children[s_idx].queued_blink.is_some()
        })
    }

    /// Returns the remaining per-socket Blink cooldown in milliseconds (`0` when ready;
    /// `B02` / client HUD hook).
    #[must_use]
    pub fn modular_slot_blink_cooldown_ms(&self, spider_id: UnitId, slot_index: u8) -> i32 {
        let s_idx = usize::from(slot_index);
        self.units.get(spider_id).map_or(0, |u| {
            if s_idx >= u.modular_slot_children.len() {
                return 0;
            }
            let child = &u.modular_slot_children[s_idx];
            let expiry = child.blink_cooldown_until_ms.max(child.cooldown_until_ms);
            expiry.saturating_sub(self.sim_clock_ms).max(0)
        })
    }

    /// Generates authoritative per-slot action quotes for HUD, AI, MCP, and validation (`S01`/`B02`).
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "authoritative single-source quote generator covering all modular slot lifecycle states"
    )]
    pub fn quote_modular_slot(
        &self,
        spider_id: UnitId,
        slot_index: u8,
    ) -> Vec<crate::unit::ModularSlotActionQuote> {
        use crate::unit::{ModularSlotActionQuote, ModularSlotQueueKind};

        let s_idx = usize::from(slot_index);
        let Some(u) = self.units.get(spider_id) else {
            return Vec::new();
        };
        let max_slots = usize::from(self.profile_for(u.unit_type).max_module_slots).min(6);
        if u.under_construction || u.is_embarked() || max_slots == 0 || s_idx >= max_slots {
            return Vec::new();
        }
        let slot = u.modular_slots[s_idx];
        let work = u.modular_slot_work[s_idx];
        let child = &u.modular_slot_children[s_idx];
        let on_cooldown = child.cooldown_until_ms > self.sim_clock_ms;
        let credits = self.player_credits(u.owner);
        let nukes_ok = self.nukes_allowed() && self.config.nukes_enabled;
        let mut out = Vec::new();

        if !slot.is_occupied() {
            const BASE_KINDS: [ModularSlotKind; 11] = [
                ModularSlotKind::SmallGun,
                ModularSlotKind::GunTurret,
                ModularSlotKind::Lightning,
                ModularSlotKind::Artillery,
                ModularSlotKind::AaTurret,
                ModularSlotKind::Fabricator,
                ModularSlotKind::LaserDefense,
                ModularSlotKind::ShieldGen,
                ModularSlotKind::Speed,
                ModularSlotKind::AntiNuke,
                ModularSlotKind::Blink,
            ];
            for kind in BASE_KINDS {
                if !self
                    .registry
                    .unit(u.unit_type)
                    .is_some_and(|p| p.supports_module(kind))
                {
                    continue;
                }
                if kind == ModularSlotKind::AntiNuke && !nukes_ok {
                    continue;
                }
                let debit = self
                    .modular_ability_cost(u.unit_type, kind, false)
                    .unwrap_or_else(|| kind.cost());
                out.push(ModularSlotActionQuote {
                    action: ModularSlotAction::Install(kind),
                    debit,
                    refund: 0,
                    duration_ticks: ModularSlotKind::SELF_BUILD_TICKS,
                    available: !on_cooldown && child.work_queue.is_empty() && credits >= debit,
                });
            }
            return out;
        }

        let upgrades: &[ModularSlotKind] = match slot.kind {
            ModularSlotKind::SmallGun => &[ModularSlotKind::SmallGunT2],
            ModularSlotKind::GunTurret => &[ModularSlotKind::GunTurretT2],
            ModularSlotKind::AaTurret => &[ModularSlotKind::AaTurretT2, ModularSlotKind::AaFlak],
            ModularSlotKind::Fabricator => &[ModularSlotKind::FabricatorT2],
            _ => &[],
        };

        if !work.completed {
            // Unfinished slot: immediate cancel returns declared base price plus any already-paid
            // queued child actions (`B02`). Reclaim is hidden until completion (`isVisible: self.completed`).
            let queued_paid = child
                .work_queue
                .iter()
                .fold(0_i32, |acc, item| acc.saturating_add(item.paid_credits));
            out.push(ModularSlotActionQuote {
                action: ModularSlotAction::Cancel,
                debit: 0,
                refund: slot
                    .kind
                    .cancel_refund_for_paid(slot.paid_cost)
                    .saturating_add(queued_paid),
                duration_ticks: 0,
                available: !on_cooldown,
            });
            for &target in upgrades {
                if !self
                    .registry
                    .unit(u.unit_type)
                    .is_some_and(|p| p.supports_module(target))
                {
                    continue;
                }
                let debit = self
                    .modular_ability_cost(u.unit_type, target, true)
                    .unwrap_or_else(|| target.cost());
                out.push(ModularSlotActionQuote {
                    action: ModularSlotAction::Upgrade(target),
                    debit,
                    refund: 0,
                    duration_ticks: ModularSlotQueueKind::Upgrade(target).nominal_ticks(),
                    available: !on_cooldown && child.work_queue.is_empty() && credits >= debit,
                });
            }
            if slot.kind == ModularSlotKind::AntiNuke {
                let cost = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.interceptor_cost;
                let cap = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored;
                let total = Self::modular_slot_interceptor_total(u, s_idx);
                out.push(ModularSlotActionQuote {
                    action: ModularSlotAction::BuildInterceptor,
                    debit: cost,
                    refund: 0,
                    duration_ticks: ModularSlotQueueKind::BuildInterceptor.nominal_ticks(),
                    available: !on_cooldown && nukes_ok && total < cap && credits >= cost,
                });
                let toggle_queued = child
                    .work_queue
                    .iter()
                    .any(|i| i.kind == ModularSlotQueueKind::ToggleAntiNuke);
                out.push(ModularSlotActionQuote {
                    action: ModularSlotAction::ToggleAntiNuke,
                    debit: 0,
                    refund: 0,
                    duration_ticks: 1,
                    available: !on_cooldown && !toggle_queued,
                });
            }
            return out;
        }

        // Completed slot: upgrades require an empty queue (`S01`).
        for &target in upgrades {
            if !self
                .registry
                .unit(u.unit_type)
                .is_some_and(|p| p.supports_module(target))
            {
                continue;
            }
            let debit = self
                .modular_ability_cost(u.unit_type, target, true)
                .unwrap_or_else(|| target.cost());
            out.push(ModularSlotActionQuote {
                action: ModularSlotAction::Upgrade(target),
                debit,
                refund: 0,
                duration_ticks: target.upgrade_ticks(),
                available: !on_cooldown && child.work_queue.is_empty() && credits >= debit,
            });
        }
        if slot.kind == ModularSlotKind::AntiNuke {
            let cost = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.interceptor_cost;
            let cap = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored;
            let total = Self::modular_slot_interceptor_total(u, s_idx);
            out.push(ModularSlotActionQuote {
                action: ModularSlotAction::BuildInterceptor,
                debit: cost,
                refund: 0,
                duration_ticks: ModularSlotQueueKind::BuildInterceptor.nominal_ticks(),
                available: !on_cooldown && nukes_ok && total < cap && credits >= cost,
            });
            let toggle_queued = child
                .work_queue
                .iter()
                .any(|i| i.kind == ModularSlotQueueKind::ToggleAntiNuke);
            out.push(ModularSlotActionQuote {
                action: ModularSlotAction::ToggleAntiNuke,
                debit: 0,
                refund: 0,
                duration_ticks: 1,
                available: !on_cooldown && !toggle_queued,
            });
        }
        let has_reclaim = child
            .work_queue
            .iter()
            .any(|i| i.kind == ModularSlotQueueKind::Reclaim);
        out.push(ModularSlotActionQuote {
            action: ModularSlotAction::Reclaim,
            debit: 0,
            refund: slot.kind.reclaim_refund(slot.paid_cost),
            duration_ticks: ModularSlotKind::RECLAIM_TICKS,
            available: !on_cooldown && !has_reclaim,
        });
        if let Some(last_cancelable) = child
            .work_queue
            .iter()
            .rev()
            .find(|i| i.kind.is_cancelable())
        {
            out.push(ModularSlotActionQuote {
                action: ModularSlotAction::Cancel,
                debit: 0,
                refund: last_cancelable.paid_credits,
                duration_ticks: 0,
                available: true,
            });
        }
        out
    }

    #[expect(
        clippy::too_many_lines,
        reason = "slot install/upgrade/cancel/reclaim/interceptor/toggle state machine shares one atomic validation pass"
    )]
    pub(crate) fn handle_modular_slot_action(
        &mut self,
        team: TeamId,
        spider_id: UnitId,
        slot_index: u8,
        action: ModularSlotAction,
    ) -> bool {
        use crate::unit::{ModularSlotQueueItem, ModularSlotQueueKind};

        let s_idx = usize::from(slot_index);
        if s_idx >= 6 {
            return false;
        }
        let Some((u_team, u_owner, u_type, under_c, embarked, slot, work, on_cooldown)) =
            self.units.get(spider_id).map(|u| {
                (
                    u.team,
                    u.owner,
                    u.unit_type,
                    u.under_construction,
                    u.is_embarked(),
                    u.modular_slots[s_idx],
                    u.modular_slot_work[s_idx],
                    u.modular_slot_children[s_idx].cooldown_until_ms > self.sim_clock_ms,
                )
            })
        else {
            return false;
        };
        let max_slots = usize::from(self.profile_for(u_type).max_module_slots).min(6);
        if u_team != team || under_c || embarked || max_slots == 0 || s_idx >= max_slots {
            return false;
        }
        if let ModularSlotAction::Install(kind) | ModularSlotAction::Upgrade(kind) = action
            && !self
                .registry
                .unit(u_type)
                .is_some_and(|p| p.supports_module(kind))
        {
            return false;
        }
        // S03: Child-local 2s wildcard cooldown (`120 * 16.666666f = 1999 ms`) blocks new slot
        // actions while `cooldown_until_ms > sim_clock_ms` (never blocks cancelling a queued item).
        if on_cooldown
            && !(matches!(action, ModularSlotAction::CancelKind(_))
                || (matches!(action, ModularSlotAction::Cancel) && work.completed))
        {
            return false;
        }
        match action {
            ModularSlotAction::Install(kind) => {
                // S02: All 6 slots may independently install LaserDefense, Blink, or AntiNuke.
                if slot.is_occupied()
                    || kind == ModularSlotKind::Empty
                    || kind.required_base_slot().is_some()
                {
                    return false;
                }
                if kind == ModularSlotKind::AntiNuke
                    && !(self.nukes_allowed() && self.config.nukes_enabled)
                {
                    return false;
                }
                let cost = self
                    .modular_ability_cost(u_type, kind, false)
                    .unwrap_or_else(|| kind.cost());
                if !self.try_spend_player_credits(u_owner, cost) {
                    return false;
                }
                self.begin_installation(spider_id, s_idx);
                if let Some(u) = self.units.get_mut(spider_id) {
                    u.modular_slots[s_idx] = ModularSlotState::installed(kind, cost);
                    u.modular_slot_work[s_idx] = ModularSlotWork::starting();
                    // S05/AT008: Income slots start at timer 1; ShieldGen starts at 0.
                    u.modular_slot_income_timers[s_idx] =
                        u16::from(kind != ModularSlotKind::ShieldGen);
                    let child = &mut u.modular_slot_children[s_idx];
                    child.reset_module_runtime_state();
                    child.income_timer_bits = 1.0_f32.to_bits();
                    // A01: ShieldGen evaluates its auto-trigger once on the install update while
                    // preserving persistent `auto_trigger_cooldown` across cancel/reinstall cycles.
                    child.install_auto_trigger_pending = kind == ModularSlotKind::ShieldGen;
                }
                self.sync_modular_spider_state(spider_id);
                true
            }
            ModularSlotAction::Upgrade(target_kind) => {
                let Some(req) = target_kind.required_base_slot() else {
                    return false;
                };
                let queue_empty = self
                    .units
                    .get(spider_id)
                    .is_some_and(|u| u.modular_slot_children[s_idx].work_queue.is_empty());
                if slot.kind != req || !queue_empty {
                    return false;
                }
                let cost = self
                    .modular_ability_cost(u_type, target_kind, true)
                    .unwrap_or_else(|| target_kind.cost());
                if !self.try_spend_player_credits(u_owner, cost) {
                    return false;
                }
                if let Some(u) = self.units.get_mut(spider_id) {
                    u.modular_slot_children[s_idx]
                        .work_queue
                        .push(ModularSlotQueueItem {
                            kind: ModularSlotQueueKind::Upgrade(target_kind),
                            paid_credits: cost,
                            progress_bits: 0,
                        });
                    let w = &mut u.modular_slot_work[s_idx];
                    w.pending_action = Some(ModularSlotPendingAction::Upgrade(target_kind));
                    w.action_progress_ticks = 0;
                    w.action_total_ticks =
                        ModularSlotQueueKind::Upgrade(target_kind).nominal_ticks();
                    w.action_paid_credits = cost;
                    if w.completed {
                        w.just_started = false;
                    }
                }
                true
            }
            ModularSlotAction::Reclaim => {
                if !slot.is_occupied() {
                    return false;
                }
                if !work.completed {
                    // S03/B02: Cancelling an unfinished slot installation converts to empty
                    // immediately, refunds declared base price plus any already-paid queued work
                    // once, clears queued Blink/actions, and applies the 2s wildcard cooldown.
                    let queued_refund = self.units.get(spider_id).map_or(0, |u| {
                        u.modular_slot_children[s_idx]
                            .work_queue
                            .iter()
                            .fold(0_i32, |acc, item| acc.saturating_add(item.paid_credits))
                    });
                    let refund = slot
                        .kind
                        .cancel_refund_for_paid(slot.paid_cost)
                        .saturating_add(queued_refund);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "120 * 16.666666f = 1999 ms fits in i32"
                    )]
                    let cd_ms = (120.0_f32 * 16.666_666_f32) as i32;
                    let expiry = self.sim_clock_ms.saturating_add(cd_ms);
                    if let Some(u) = self.units.get_mut(spider_id) {
                        u.modular_slots[s_idx] = ModularSlotState::empty();
                        u.module_hp_bits[s_idx] = 0;
                        u.modular_slot_work[s_idx] = ModularSlotWork::idle();
                        u.modular_slot_income_timers[s_idx] = 0;
                        let child = &mut u.modular_slot_children[s_idx];
                        child.reset_module_runtime_state();
                        child.cooldown_until_ms = expiry;
                    }
                    self.sync_modular_spider_state(spider_id);
                    if refund > 0 {
                        self.add_player_credits(u_owner, refund);
                    }
                    return true;
                }
                // S01/S04: Completed reclaim has no empty-queue condition (queues behind active
                // interceptor/upgrade work); only reject duplicate reclaim already in queue.
                let already_reclaiming = self.units.get(spider_id).is_some_and(|u| {
                    u.modular_slot_children[s_idx]
                        .work_queue
                        .iter()
                        .any(|i| i.kind == ModularSlotQueueKind::Reclaim)
                });
                if already_reclaiming {
                    return false;
                }
                if let Some(u) = self.units.get_mut(spider_id) {
                    let was_empty = u.modular_slot_children[s_idx].work_queue.is_empty();
                    u.modular_slot_children[s_idx]
                        .work_queue
                        .push(ModularSlotQueueItem {
                            kind: ModularSlotQueueKind::Reclaim,
                            paid_credits: 0,
                            progress_bits: 0,
                        });
                    if was_empty {
                        let w = &mut u.modular_slot_work[s_idx];
                        w.pending_action = Some(ModularSlotPendingAction::Reclaim);
                        w.action_progress_ticks = 0;
                        w.action_total_ticks = ModularSlotKind::RECLAIM_TICKS;
                        w.action_paid_credits = 0;
                        w.just_started = false;
                    }
                }
                true
            }
            ModularSlotAction::Cancel => {
                if !slot.is_occupied() {
                    return false;
                }
                if !work.completed {
                    return self.handle_modular_slot_action(
                        team,
                        spider_id,
                        slot_index,
                        ModularSlotAction::Reclaim,
                    );
                }
                // S03: Pop the LAST cancelable queued item without replacing base or paying salvage,
                // refunding its stored upfront credits once (0 for Reclaim), no wildcard cooldown.
                let refunded = self.units.get_mut(spider_id).and_then(|u| {
                    let q = &mut u.modular_slot_children[s_idx].work_queue;
                    let pos = q.iter().rposition(|item| item.kind.is_cancelable())?;
                    let removed = q.remove(pos);
                    if let Some(head) = q.first() {
                        let w = &mut u.modular_slot_work[s_idx];
                        w.pending_action = match head.kind {
                            ModularSlotQueueKind::Upgrade(k) => {
                                Some(ModularSlotPendingAction::Upgrade(k))
                            }
                            ModularSlotQueueKind::Reclaim => {
                                Some(ModularSlotPendingAction::Reclaim)
                            }
                            ModularSlotQueueKind::BuildInterceptor
                            | ModularSlotQueueKind::ToggleAntiNuke => None,
                        };
                        w.action_paid_credits = head.paid_credits;
                    } else {
                        u.modular_slot_work[s_idx] = ModularSlotWork::completed();
                    }
                    u.sync_modular_slot_summary();
                    Some(removed.paid_credits)
                });
                let Some(refund) = refunded else {
                    return false;
                };
                self.sync_modular_blink_ability_cooldown(spider_id);
                if refund > 0 {
                    self.add_player_credits(u_owner, refund);
                }
                true
            }
            ModularSlotAction::BuildInterceptor => {
                if slot.kind != ModularSlotKind::AntiNuke
                    || !(self.nukes_allowed() && self.config.nukes_enabled)
                {
                    return false;
                }
                let spec = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC;
                let total = self.units.get(spider_id).map_or(spec.max_stored, |u| {
                    Self::modular_slot_interceptor_total(u, s_idx)
                });
                if total >= spec.max_stored {
                    return false;
                }
                if !self.try_spend_player_credits(u_owner, spec.interceptor_cost) {
                    return false;
                }
                if let Some(u) = self.units.get_mut(spider_id) {
                    u.modular_slot_children[s_idx]
                        .work_queue
                        .push(ModularSlotQueueItem {
                            kind: ModularSlotQueueKind::BuildInterceptor,
                            paid_credits: spec.interceptor_cost,
                            progress_bits: 0,
                        });
                    u.sync_modular_slot_summary();
                }
                true
            }
            ModularSlotAction::ToggleAntiNuke => {
                if slot.kind != ModularSlotKind::AntiNuke {
                    return false;
                }
                let already_queued = self.units.get(spider_id).is_some_and(|u| {
                    u.modular_slot_children[s_idx]
                        .work_queue
                        .iter()
                        .any(|i| i.kind == ModularSlotQueueKind::ToggleAntiNuke)
                });
                if already_queued {
                    return false;
                }
                // S02/S04: Priority insert after any existing priority prefix, preempting ordinary
                // head work while saving its progress for resumption on the next update.
                if let Some(u) = self.units.get_mut(spider_id) {
                    let q = &mut u.modular_slot_children[s_idx].work_queue;
                    let insert_pos = q
                        .iter()
                        .position(|i| !i.kind.is_priority())
                        .unwrap_or(q.len());
                    q.insert(
                        insert_pos,
                        ModularSlotQueueItem {
                            kind: ModularSlotQueueKind::ToggleAntiNuke,
                            paid_credits: 0,
                            progress_bits: 0,
                        },
                    );
                }
                true
            }
            ModularSlotAction::CancelKind(cancel_kind) => {
                if !slot.is_occupied() {
                    return false;
                }
                let target_queue_kind = match cancel_kind {
                    rw_types::ModularSlotCancelKind::Upgrade(k) => ModularSlotQueueKind::Upgrade(k),
                    rw_types::ModularSlotCancelKind::Reclaim => ModularSlotQueueKind::Reclaim,
                    rw_types::ModularSlotCancelKind::BuildInterceptor => {
                        ModularSlotQueueKind::BuildInterceptor
                    }
                };
                let refunded = self.units.get_mut(spider_id).and_then(|u| {
                    let q = &mut u.modular_slot_children[s_idx].work_queue;
                    let pos = q.iter().rposition(|item| {
                        item.kind.is_cancelable() && item.kind == target_queue_kind
                    })?;
                    let removed = q.remove(pos);
                    if let Some(head) = q.first() {
                        let w = &mut u.modular_slot_work[s_idx];
                        w.pending_action = match head.kind {
                            ModularSlotQueueKind::Upgrade(k) => {
                                Some(ModularSlotPendingAction::Upgrade(k))
                            }
                            ModularSlotQueueKind::Reclaim => {
                                Some(ModularSlotPendingAction::Reclaim)
                            }
                            ModularSlotQueueKind::BuildInterceptor
                            | ModularSlotQueueKind::ToggleAntiNuke => None,
                        };
                        w.action_paid_credits = head.paid_credits;
                    } else if u.modular_slot_work[s_idx].completed {
                        u.modular_slot_work[s_idx] = ModularSlotWork::completed();
                    } else {
                        let w = &mut u.modular_slot_work[s_idx];
                        w.pending_action = None;
                        w.action_progress_ticks = 0;
                        w.action_total_ticks = 0;
                        w.action_paid_credits = 0;
                    }
                    u.sync_modular_slot_summary();
                    Some(removed.paid_credits)
                });
                let Some(refund) = refunded else {
                    return false;
                };
                if refund > 0 {
                    self.add_player_credits(u_owner, refund);
                }
                true
            }
        }
    }

    /// Clears modular slot state, work, child queues, income timers, and attachment records from `start_slot..6`.
    fn clear_unit_modular_slots_from(unit: &mut UnitState, start_slot: usize) {
        if start_slot == 0 {
            unit.modular_slots.clear_if_allocated();
            unit.modular_slot_work.clear_if_allocated();
            unit.modular_slot_children.clear_if_allocated();
            unit.modular_slot_income_timers.clear_if_allocated();
            unit.module_hp_bits.clear_if_allocated();
        } else if start_slot < 6 {
            for slot_idx in start_slot..6 {
                if unit.modular_slots.is_allocated() {
                    unit.modular_slots[slot_idx] = ModularSlotState::default();
                }
                if unit.modular_slot_work.is_allocated() {
                    unit.modular_slot_work[slot_idx] = ModularSlotWork::default();
                }
                if unit.modular_slot_children.is_allocated() {
                    unit.modular_slot_children[slot_idx] = crate::unit::ModularSlotChild::default();
                }
                if unit.modular_slot_income_timers.is_allocated() {
                    unit.modular_slot_income_timers[slot_idx] = 0;
                }
                if unit.module_hp_bits.is_allocated() {
                    unit.module_hp_bits[slot_idx] = 0;
                }
            }
        }
        unit.attachments.truncate(start_slot);
        if start_slot == 0 {
            unit.sync_modular_slot_summary();
        }
    }

    /// Synchronizes a Modular Spider's derived turrets, speed (`0.6` unarmed / `0.4` armed / flat `0.7`
    /// with any completed Speed module), passive income, Laser Defense capacitor, and Anti-Nuke flags
    /// from [`UnitState::modular_slots`] and [`UnitState::modular_slot_work`].
    #[expect(
        clippy::too_many_lines,
        reason = "synchronizes modular spider speed, sockets, turrets, and blink cooldown atomically"
    )]
    pub(crate) fn sync_modular_spider_state(&mut self, spider_id: UnitId) {
        let Some((unit_type, heading, pos)) = self
            .units
            .get(spider_id)
            .map(|u| (u.unit_type, u.heading, u.pos))
        else {
            return;
        };
        let profile = self.profile_for(unit_type).clone();
        if profile.max_module_slots == 0 {
            return;
        }
        let max_slots = usize::from(profile.max_module_slots).min(6);
        if let Some(unit) = self.units.get_mut(spider_id) {
            Self::clear_unit_modular_slots_from(unit, max_slots);
        }
        // A registry update can add sockets to an existing chassis.
        let existing = self.units.get(spider_id).map_or(0, |u| u.attachments.len());
        for _ in existing..max_slots {
            let creation_seq = self.allocate_object();
            if let Some(unit) = self.units.get_mut(spider_id) {
                unit.attachments.push(crate::unit::AttachmentState {
                    generation: 0,
                    creation_seq,
                    rng_counter: 0,
                });
            }
        }
        let Some((slots, works)) = self
            .units
            .get(spider_id)
            .map(|u| (*u.modular_slots, *u.modular_slot_work))
        else {
            return;
        };
        let mut desired_weapons = Vec::with_capacity(max_slots);
        for (index, (slot, work)) in (0_u8..).zip(slots.iter().zip(works.iter())).take(max_slots) {
            if work.completed
                && let Some(&wid) = self
                    .registry
                    .unit(unit_type)
                    .and_then(|p| p.traits.module_weapon_ids.get(&slot.kind))
            {
                let predecessor = slot.kind.required_base_slot().and_then(|base| {
                    self.registry
                        .unit(unit_type)?
                        .traits
                        .module_weapon_ids
                        .get(&base)
                        .copied()
                });
                desired_weapons.push((index, wid, predecessor));
            }
        }
        if let Some(u) = self.units.get_mut(spider_id) {
            u.sync_modular_slot_summary();
            // S13: Weapon tag slows Spider immediately at `built = 0`, while Speed bonus applies
            // only once a Speed module completes (`speedCount > 0 ? .7 : weaponTag ? .4 : .6`).
            u.base_move_speed = compute_modular_spider_base_speed(
                &profile,
                u.modular_has_weapon_tag(),
                u.modular_speed_modules > 0,
            );
            if !u.is_deployed && u.deploy_transition_ticks == 0 && u.afterburner_ticks == 0 {
                u.move_speed = u.base_move_speed;
            }
            // Rebuild mounted weapon turrets: preserve hull-owned turrets (`attachment == None`,
            // `RC1716`) alongside completed child module turrets (`attachment == Some(slot)`),
            // keeping per-mount orientation, reload, warmup, and target state intact (S06/S07).
            let mut old_turrets = core::mem::take(&mut u.turrets);
            let mut next_turrets =
                Vec::with_capacity(profile.turrets.len() + desired_weapons.len());
            for spec in &profile.turrets {
                if let Some(pos_idx) = old_turrets
                    .iter()
                    .position(|t| t.attachment.is_none() && t.weapon_id == spec.weapon_id)
                {
                    next_turrets.push(old_turrets.remove(pos_idx));
                } else {
                    let mount =
                        TurretState::new(spec.weapon_id, spec.base_angle_offset, heading, pos);
                    next_turrets.push(mount);
                }
            }
            for (index, wid, predecessor) in desired_weapons {
                if let Some(pos_idx) = old_turrets
                    .iter()
                    .position(|t| t.weapon_id == wid && t.attachment == Some(index))
                {
                    next_turrets.push(old_turrets.remove(pos_idx));
                } else if let Some(pos_idx) = old_turrets
                    .iter()
                    .position(|t| t.attachment == Some(index) && Some(t.weapon_id) == predecessor)
                {
                    // I10: Converting a mounted weapon slot to its upgraded variant preserves
                    // live turret bearing while switching the weapon mount specification.
                    let mut mount = old_turrets.remove(pos_idx);
                    let socket = usize::from(index);
                    let spec =
                        crate::specs::modular_slot_turret_spec(socket, slots[socket].kind, wid);
                    crate::combat::convert_modular_mount(&mut mount, &spec);
                    next_turrets.push(mount);
                } else {
                    let idle_dir =
                        crate::specs::modular_spider_attachment_idle_dir(usize::from(index));
                    let mut mount = TurretState::new(wid, idle_dir, heading, pos);
                    mount.attachment = Some(index);
                    next_turrets.push(mount);
                }
            }
            u.turrets = next_turrets;
            u.update_turret_world_transforms(&profile);
        }
        self.sync_modular_blink_ability_cooldown(spider_id);
    }

    pub(crate) fn is_modular_blink_target_clear(&self, uid: UnitId, target: Vec2Fx) -> bool {
        if self.units.get(uid).is_none() {
            return false;
        }
        let target_tile = self.map.clamp_tile(self.map.world_to_tile(target));
        // SA051/MD007/AB005: `onlyOverPassableTileOf: HOVER` validates static Hover terrain
        // without post-cast omniscient building-footprint vetoes.
        self.pathing
            .is_terrain_passable_ext(target_tile, MoveDomain::Hover, false)
    }
}

/// Computes modular chassis live base speed (`SC-045`):
/// Preserves stock Modular Spider `0.6 -> 0.4` (armed) / `0.7` (Speed module), while scaling
/// modded modular chassis proportionally (`2/3x` armed, `7/6x` speed) instead of clamping to stock.
fn compute_modular_spider_base_speed(
    profile: &UnitSimProfile,
    has_weapon: bool,
    has_speed_module: bool,
) -> Fixed {
    let stock_base =
        crate::specs::scale_speed_pct(Fixed::from_ratio(3, 5), profile.speed_scale_pct);
    if has_speed_module {
        if profile.effective_move_speed == stock_base {
            crate::specs::scale_speed_pct(Fixed::from_ratio(7, 10), profile.speed_scale_pct)
        } else {
            Fixed::from_raw(
                i32::try_from(
                    i64::from(profile.effective_move_speed.to_raw()).saturating_mul(7) / 6,
                )
                .unwrap_or(profile.effective_move_speed.to_raw()),
            )
        }
    } else if has_weapon {
        if profile.effective_move_speed == stock_base {
            let armed_cap =
                crate::specs::scale_speed_pct(Fixed::from_ratio(2, 5), profile.speed_scale_pct);
            profile.effective_move_speed.min(armed_cap)
        } else {
            Fixed::from_raw(
                i32::try_from(
                    i64::from(profile.effective_move_speed.to_raw()).saturating_mul(2) / 3,
                )
                .unwrap_or(profile.effective_move_speed.to_raw()),
            )
        }
    } else {
        profile.effective_move_speed
    }
}

pub(crate) fn is_water_or_under_bridge_tile(
    map: &MapData,
    pathing: &PathingEngine,
    pos: Vec2Fx,
) -> bool {
    let raw_tile = map.world_to_tile(pos);
    let Some(terrain) = map.tile_at(raw_tile) else {
        return true;
    };
    matches!(terrain, TerrainKind::ShallowWater | TerrainKind::DeepWater)
        || pathing.is_water_bridge_tile(raw_tile)
}

/// Returns `true` for the 17 Modular Spider per-socket install, upgrade, and reclaim effects
/// whose sockets operate independently without parent-wide cooldown lockouts (`P4SC-003`).
const fn is_modular_slot_ability_effect(effect: rw_types::AbilityEffect) -> bool {
    matches!(
        effect,
        rw_types::AbilityEffect::ModularInstallSmallGun
            | rw_types::AbilityEffect::ModularUpgradeSmallGunT2
            | rw_types::AbilityEffect::ModularInstallTurret
            | rw_types::AbilityEffect::ModularUpgradeTurretT2
            | rw_types::AbilityEffect::ModularInstallArtillery
            | rw_types::AbilityEffect::ModularInstallLightning
            | rw_types::AbilityEffect::ModularInstallAaTurret
            | rw_types::AbilityEffect::ModularUpgradeAaTurretT2
            | rw_types::AbilityEffect::ModularUpgradeAaFlak
            | rw_types::AbilityEffect::ModularInstallFabricator
            | rw_types::AbilityEffect::ModularUpgradeFabricatorT2
            | rw_types::AbilityEffect::ModularInstallShieldGen
            | rw_types::AbilityEffect::ModularInstallLaserDefense
            | rw_types::AbilityEffect::ModularInstallAntiNuke
            | rw_types::AbilityEffect::ModularInstallSpeed
            | rw_types::AbilityEffect::ModularInstallBlink
            | rw_types::AbilityEffect::ModularReclaimSlot
    )
}

// These records consist solely of scalar values and length-delimited sequences.
// Use their wire tags and field order so added payload fields cannot be left out.
fn hash_state(hash: &mut blake3::Hasher, value: &impl serde::Serialize) {
    if postcard::to_io(value, &mut *hash).is_err() {
        hash.update(b"rw-hash-state-serialize-err");
    }
}

fn hash_order_points(hasher: &mut blake3::Hasher, waypoints: &[Vec2Fx]) {
    hasher.update(&u32::try_from(waypoints.len()).unwrap_or(0).to_le_bytes());
    for wp in waypoints {
        hasher.update(&wp.x.to_raw().to_le_bytes());
        hasher.update(&wp.y.to_raw().to_le_bytes());
    }
}

fn hash_reclaim_target(hasher: &mut blake3::Hasher, target: Option<ReclaimTarget>) {
    let (kind, index, generation) = match target {
        None => (0, 0, 0),
        Some(ReclaimTarget::Wreck(id)) => (1, id.index, id.generation),
        Some(ReclaimTarget::Deposit(id)) => (2, id.index, id.generation),
        Some(ReclaimTarget::Structure(id)) => (3, id.index, id.generation),
    };
    hasher.update(&[kind]);
    hasher.update(&index.to_le_bytes());
    hasher.update(&generation.to_le_bytes());
}

#[expect(
    clippy::too_many_lines,
    reason = "deterministic domain-tagged hashing of every UnitOrder variant"
)]
fn hash_unit_order(hasher: &mut blake3::Hasher, order: &UnitOrder) {
    match order {
        UnitOrder::Idle => {
            hasher.update(&[0]);
        }
        UnitOrder::Move {
            order_id,
            waypoints,
            waypoint_idx,
            formation_offset,
            policy,
            leader,
        }
        | UnitOrder::AttackMove {
            order_id,
            waypoints,
            waypoint_idx,
            formation_offset,
            policy,
            leader,
        } => {
            let tag = if matches!(order, UnitOrder::Move { .. }) {
                1
            } else {
                2
            };
            hasher.update(&[tag, *policy as u8]);
            hasher.update(&[u8::from(leader.is_some())]);
            if let Some(leader) = leader {
                hasher.update(&leader.index.to_le_bytes());
                hasher.update(&leader.generation.to_le_bytes());
            }
            hasher.update(&order_id.map_or(0_u64, |o| o.0).to_le_bytes());
            hasher.update(&u32::try_from(*waypoint_idx).unwrap_or(0).to_le_bytes());
            hasher.update(&formation_offset.x.to_raw().to_le_bytes());
            hasher.update(&formation_offset.y.to_raw().to_le_bytes());
            hash_order_points(hasher, waypoints);
        }
        UnitOrder::Patrol {
            waypoints,
            waypoint_idx,
        } => {
            hasher.update(&[3]);
            hasher.update(&u32::try_from(*waypoint_idx).unwrap_or(0).to_le_bytes());
            hash_order_points(hasher, waypoints);
        }
        UnitOrder::AttackAttachment {
            target,
            slot,
            generation,
        } => {
            hasher.update(&[16, *slot]);
            hasher.update(&target.index.to_le_bytes());
            hasher.update(&target.generation.to_le_bytes());
            hasher.update(&generation.to_le_bytes());
        }
        UnitOrder::AttackTarget { target } => {
            hasher.update(&[4]);
            hasher.update(&target.index.to_le_bytes());
            hasher.update(&target.generation.to_le_bytes());
        }
        UnitOrder::Guard { target } => {
            hasher.update(&[5]);
            hasher.update(&target.index.to_le_bytes());
            hasher.update(&target.generation.to_le_bytes());
        }
        UnitOrder::Build { target } => {
            hasher.update(&[6]);
            hasher.update(&target.index.to_le_bytes());
            hasher.update(&target.generation.to_le_bytes());
        }
        UnitOrder::BuildBlueprint {
            structure_type,
            tile,
            wait_ticks,
        } => {
            hasher.update(&[7]);
            hasher.update(&structure_type.0.to_le_bytes());
            hasher.update(&tile.x.to_le_bytes());
            hasher.update(&tile.y.to_le_bytes());
            hasher.update(&wait_ticks.to_le_bytes());
        }
        UnitOrder::Repair { target } => {
            hasher.update(&[8]);
            hasher.update(&target.index.to_le_bytes());
            hasher.update(&target.generation.to_le_bytes());
        }
        UnitOrder::Reclaim { point, target } => {
            hasher.update(&[9]);
            hasher.update(&point.x.to_raw().to_le_bytes());
            hasher.update(&point.y.to_raw().to_le_bytes());
            hash_reclaim_target(hasher, *target);
        }
        UnitOrder::BoardTransport { transport } => {
            hasher.update(&[10]);
            hasher.update(&transport.index.to_le_bytes());
            hasher.update(&transport.generation.to_le_bytes());
        }
        UnitOrder::PickupPassenger { passenger } => {
            hasher.update(&[12]);
            hasher.update(&passenger.index.to_le_bytes());
            hasher.update(&passenger.generation.to_le_bytes());
        }
        UnitOrder::UnloadAt { destination } => {
            hasher.update(&[11]);
            hasher.update(&destination.x.to_raw().to_le_bytes());
            hasher.update(&destination.y.to_raw().to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reclaim_checksums_include_target_kind_slot_and_generation() {
        let wreck =
            |index, generation| Some(ReclaimTarget::Wreck(crate::WreckId { index, generation }));
        let id = UnitId::new(2, 4);
        let targets = [
            None,
            wreck(2, 4),
            wreck(2, 5),
            wreck(3, 4),
            Some(ReclaimTarget::Deposit(id)),
            Some(ReclaimTarget::Structure(id)),
        ];
        let hashes: std::collections::BTreeSet<_> = targets
            .into_iter()
            .map(|target| {
                let order = UnitOrder::Reclaim {
                    point: Vec2Fx::ZERO,
                    target,
                };
                let mut hasher = blake3::Hasher::new();
                hash_unit_order(&mut hasher, &order);
                *hasher.finalize().as_bytes()
            })
            .collect();
        assert_eq!(hashes.len(), targets.len());
    }

    #[test]
    fn victory_interval_excludes_exactly_one_second() {
        let mut world = SimWorld::new(MatchConfig::default_skirmish(13, "clock")).unwrap();
        world.last_victory_check_ms = 16;
        world.sim_clock_ms = 1000;
        world.step_tick();
        assert_eq!(
            (world.sim_clock_ms, world.last_victory_check_ms),
            (1016, 16)
        );
        world.step_tick();
        assert_eq!(
            (world.sim_clock_ms, world.last_victory_check_ms),
            (1032, 1032)
        );
    }

    #[test]
    fn immediate_sale_distinguishes_opening_damage_from_no_damage() {
        let team = TeamId(0);
        for tick in [0, 1, 2, 100] {
            for hp in [149, 150, 151] {
                for elapsed in [99, 100] {
                    let mut world =
                        SimWorld::new(MatchConfig::default_skirmish(17, "sale")).unwrap();
                    let id = world
                        .spawn_unit(team, crate::unit_ids::LAND_FACTORY, Vec2Fx::from_ints(8, 8))
                        .unwrap();
                    world.step_ticks(tick);
                    let u = world.units.get_mut(id).unwrap();
                    u.max_hp = 300;
                    u.set_hp(300);
                    assert_eq!(u.last_damaged_tick, None);
                    let (base, denied) = world.sale_quote(world.unit(id).unwrap());
                    assert!(base > 0 && !denied);
                    world.apply_damage(id, None, 300 - hp, 100, &mut TickEvents::new(world.tick()));
                    let u = world.unit(id).unwrap();
                    assert_eq!((u.hp, u.last_damaged_tick), (hp, Some(tick)));
                    let saved = postcard::to_stdvec(u).unwrap();
                    if tick == 0 {
                        let current = world.checksums();
                        world.units.get_mut(id).unwrap().last_damaged_tick = None;
                        assert_ne!(current.units, world.checksums().units);
                        assert_eq!(world.sale_quote(world.unit(id).unwrap()), (base, false));
                    }
                    *world.units.get_mut(id).unwrap() = postcard::from_bytes(&saved).unwrap();
                    world.step_ticks(elapsed);
                    let u = world.unit(id).unwrap();
                    assert_eq!(u.last_damaged_tick, Some(tick));
                    let deny = hp < 150 && elapsed < 100;
                    let expected = if deny { 0 } else { base };
                    assert_eq!(world.sale_quote(u), (expected, deny));
                    let before = world.team_credits(team);
                    world.handle_sell_structure(team, id);
                    assert!(world.unit(id).is_none());
                    assert_eq!(world.team_credits(team) - before, expected);
                }
            }
        }
    }

    fn headquarters_match(mode: &str, allow: bool) -> SimWorld {
        let mut config = MatchConfig::default_skirmish(913, "opening");
        config.game_mode = mode.into();
        config.win_condition = WinCondition::CommandCenterOnly;
        config.mode_rules = Some(rw_types::ModeRules {
            allow_no_hq_start: allow,
            ..rw_types::ModeRules::default()
        });
        let mut world = SimWorld::new(config).unwrap();
        for (team, x) in [(TeamId(0), 6), (TeamId(1), 52)] {
            world
                .spawn_unit(team, crate::unit_ids::BUILDER, Vec2Fx::from_ints(x, 10))
                .unwrap();
        }
        world
    }

    #[test]
    fn strict_and_mixed_headquarters_openings() {
        for name in [
            "hq_assassination",
            "custom:hq_assassination",
            "hold_the_base",
        ] {
            let mut strict = headquarters_match(name, false);
            strict.step_tick();
            assert!(strict.is_draw());
            for team in [TeamId(0), TeamId(1)] {
                let mut mixed = headquarters_match(name, true);
                mixed
                    .spawn_unit(
                        team,
                        crate::unit_ids::COMMAND_CENTER,
                        Vec2Fx::from_ints(28, 26),
                    )
                    .unwrap();
                mixed.step_tick();
                assert_eq!(mixed.winner_team(), Some(team));
            }
        }
    }

    #[test]
    fn only_a_completed_headquarters_ends_the_opening() {
        for team in [TeamId(0), TeamId(1)] {
            let mut w = headquarters_match("mod:hold_the_base", true);
            let foundation = |world: &mut SimWorld| {
                world
                    .spawn_unit_internal(
                        team,
                        crate::unit_ids::COMMAND_CENTER,
                        Vec2Fx::from_ints(28, 26),
                        true,
                        &mut TickEvents::new(world.tick()),
                    )
                    .unwrap()
            };
            let cancelled = foundation(&mut w);
            w.step_tick();
            assert!(!w.is_match_over());
            assert!(w.remove_unit_without_wreck(cancelled));
            w.step_tick();
            assert!(!w.is_match_over());
            let completed = foundation(&mut w);
            let site = w.units.get_mut(completed).unwrap();
            assert!(crate::economy::advance_site_construction(
                site,
                site.build_time_ticks
            ));
            w.step_ticks(62);
            assert_eq!(w.winner_team(), Some(team));
        }
    }

    #[test]
    fn losing_the_last_objective_does_not_reopen_survival() {
        for both in [false, true] {
            let mut world = headquarters_match("hold_the_base", true);
            let mut losses = Vec::new();
            for (team, x) in [(TeamId(0), 10), (TeamId(1), 50)] {
                let unit = world
                    .spawn_unit(
                        team,
                        crate::unit_ids::COMMAND_CENTER,
                        Vec2Fx::from_ints(x, 26),
                    )
                    .unwrap();
                if team == TeamId(1) || both {
                    losses.push(SimCommand::SandboxDestroyUnit { unit });
                }
            }
            world.step_tick();
            assert!(!world.is_match_over());
            world.step(&losses);
            assert!(!world.is_match_over());
            world.step_ticks(61);
            assert!(!world.is_match_over());
            world.step_tick();
            assert_eq!(world.is_draw(), both);
            assert_eq!(world.winner_team(), (!both).then_some(TeamId(0)));
        }
    }

    #[test]
    fn work_cursor_is_verified_even_without_an_outstanding_item() {
        let mut world = SimWorld::new(MatchConfig::default_skirmish(40, "work")).unwrap();
        let original = world.checksums();
        world.allocate_work_item_id();
        assert_ne!(original.units, world.checksums().units);
    }

    #[test]
    fn mark_spacing_is_strict_per_axis_and_per_category() {
        use super::GroundMarkCategory::{Normal, Nuclear};
        for (category, other, radius) in [(Normal, Nuclear, 25.), (Nuclear, Normal, 45.)] {
            let mut w = SimWorld::new(MatchConfig::default_skirmish(41, "marks")).unwrap();
            assert!(w.try_add_ground_mark(100., 100., category));
            assert!(w.try_add_ground_mark(100., 100., other));
            let cursor = w.object_seq;
            assert!(!w.try_add_ground_mark(104.99, 100., category));
            assert!(!w.try_add_ground_mark(104.99, 104.99, category));
            assert_eq!(w.object_seq, cursor);
            assert!(w.try_add_ground_mark(105., 100., category));
            assert!(w.try_add_ground_mark(105., 105., category));
            let cursor = w.object_seq;
            assert!(!w.try_add_ground_mark(100. + radius - 0.01, 100., category));
            assert_eq!(w.object_seq, cursor);
            assert!(w.try_add_ground_mark(100. + radius, 100., category));
        }
    }

    #[test]
    fn large_wallet_rounds_once_per_operation_and_preserves_bits() {
        let mut balance = CreditBalance::new(536_870_912);
        let mut expected = 536_870_912.0_f64;
        for _ in 0..32 {
            for payout in [0.2_f32, 1.8, 4.5, 16.65] {
                balance.deposit_income(payout.to_bits(), false);
                expected += f64::from(payout);
                assert_eq!(balance.0, expected.to_bits());
            }
            balance.adjust(-23);
            expected -= 23.0;
            assert_eq!(balance.0, expected.to_bits());
        }
        let encoded = postcard::to_stdvec(&balance).unwrap();
        let decoded: CreditBalance = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded.0, expected.to_bits());
        balance.adjust(i32::MIN);
        assert_eq!(balance.0, 0);
    }

    #[test]
    fn precise_unit_state_round_trips_and_updates_checksums() {
        let mut world = SimWorld::new(MatchConfig::default_skirmish(768, "precision")).unwrap();
        let id = world
            .spawn_unit(TeamId(0), crate::unit_ids::TANK, Vec2Fx::from_ints(9, 9))
            .unwrap();
        let original = world.checksums();
        let unit = world.units.get_mut(id).unwrap();
        assert!(!unit.turrets[0].has_precise_angle);
        assert_eq!(unit.pending_nuke_launch, None);
        unit.turrets[0].has_precise_angle = true;
        unit.turrets[0].world_angle_f32_bits = (-4.75_f32).to_bits();
        let with_angle = world.checksums();
        assert_ne!(original.units, with_angle.units);
        world.units.get_mut(id).unwrap().mining_credit_bits = 0.25_f32.to_bits();
        let with_mining = world.checksums();
        assert_ne!(with_angle.units, with_mining.units);
        let launch = crate::unit::PendingNukeLaunch {
            target: Vec2Fx::from_ints(22, 15),
            ticks_remaining: 209,
            weapon_id: WeaponId(17),
        };
        world.units.get_mut(id).unwrap().pending_nuke_launch = Some(launch);
        assert_ne!(with_mining.units, world.checksums().units);
        let unit = world.units.get_mut(id).unwrap();
        unit.set_hp_f32_bits(209.5_f32.to_bits());
        unit.add_hp_f32_bits((-0.25_f32).to_bits());
        let bytes = postcard::to_stdvec(unit).unwrap();
        let decoded: UnitState = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.hp_f32_bits(), 209.25_f32.to_bits());
        assert_eq!(decoded.hp, 209);
        assert_eq!(decoded.mining_credit_bits, 0.25_f32.to_bits());
        assert_eq!(decoded.turrets, unit.turrets);
        assert_eq!(decoded.pending_nuke_launch, Some(launch));
    }

    #[test]
    fn scatter_and_buffered_separation_round_trip_and_update_checksums() {
        let mut world = SimWorld::new(MatchConfig::default_skirmish(434, "unit_state")).unwrap();
        let id = world
            .spawn_unit(TeamId(0), crate::unit_ids::TANK, Vec2Fx::from_ints(8, 8))
            .unwrap();
        let u = world.unit(id).unwrap();
        assert_eq!((u.rng_counter, u.pending_sep_disp), (0, Vec2Fx::ZERO));
        let before = world.checksums();
        world.units.get_mut(id).unwrap().rng_counter = -3;
        let changed = world.checksums();
        assert_ne!(before.units, changed.units);
        world.units.get_mut(id).unwrap().pending_sep_disp = Vec2Fx::from_ints(1, -2);
        assert_ne!(changed.units, world.checksums().units);
        let encoded = postcard::to_stdvec(world.unit(id).unwrap()).unwrap();
        let decoded: UnitState = postcard::from_bytes(&encoded).unwrap();
        assert_eq!(decoded.rng_counter, -3);
        assert_eq!(decoded.pending_sep_disp, Vec2Fx::from_ints(1, -2));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies full 4x5x2x3 combat-layer matrix across live classifier and both spatial rebuilds"
    )]
    fn m1_layer_matrix_agrees_across_live_layer_and_both_spatial_rebuilds() {
        use crate::specs::{CombatLayer, CombatLayerModel};

        let mut world = SimWorld::new(MatchConfig::default_skirmish(435, "m1_layer")).unwrap();
        assert!(
            !world.has_non_air_jet_model,
            "stock registry should retain the zero-lookup surface fast path"
        );
        let a = world
            .spawn_unit(TeamId(0), crate::unit_ids::TANK, Vec2Fx::from_ints(12, 12))
            .unwrap();
        let ty = world.unit(a).unwrap().unit_type;

        for model in [
            CombatLayerModel::Custom,
            CombatLayerModel::NativeSubmarine,
            CombatLayerModel::NativeAmphibiousJet,
            CombatLayerModel::AlwaysAirborne,
        ] {
            let mut profile = world.unit_profile(ty).clone();
            profile.combat_layer_model = model;
            world.set_unit_profile(ty, profile);
            assert_eq!(
                world.has_non_air_jet_model,
                model == CombatLayerModel::NativeAmphibiousJet
            );

            for domain in [
                MoveDomain::Air,
                MoveDomain::Land,
                MoveDomain::Naval,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
            ] {
                for dive in [true, false] {
                    let probe_spatial =
                        |w: &mut SimWorld, combat_only: bool| -> (MoveDomain, bool) {
                            if combat_only {
                                w.rebuild_spatial_grid_combat();
                            } else {
                                w.rebuild_spatial_grid();
                            }
                            let mut found = None;
                            w.spatial.for_each_enemy_in_radius_dsq(
                                Vec2Fx::from_ints(12, 12),
                                Fixed::from_int(3),
                                TeamId(1),
                                u8::MAX,
                                |node, _| {
                                    if node.unit_id == a {
                                        found = Some((node.domain, node.is_submerged));
                                    }
                                },
                            );
                            found.expect("unit must be indexed in spatial grid")
                        };
                    let expected_spatial = |layer: CombatLayer| match layer {
                        CombatLayer::Air => (MoveDomain::Air, false),
                        CombatLayer::Underwater => (MoveDomain::Naval, true),
                        CombatLayer::Surface => (
                            if domain == MoveDomain::Air {
                                MoveDomain::Land
                            } else {
                                domain
                            },
                            false,
                        ),
                    };

                    let mut results = Vec::new();
                    for height_repr in [None, Some(0.0_f32), Some(-0.0_f32)] {
                        let u = world.unit_mut(a).unwrap();
                        u.move_domain = domain;
                        u.is_submerged = false;
                        u.submerge_target = dive;
                        u.altitude = Fixed::ZERO;
                        u.submerge_depth = Fixed::ZERO;
                        u.vertical_flight = None;
                        if let Some(h) = height_repr {
                            u.set_live_height_px(h);
                        } else {
                            u.set_live_height_px(0.0);
                            u.exact_height_px_bits = None;
                        }
                        let live = world.live_combat_layer(world.unit(a).unwrap());
                        let full_spatial = probe_spatial(&mut world, false);
                        let combat_spatial = probe_spatial(&mut world, true);
                        assert_eq!(
                            full_spatial,
                            expected_spatial(live),
                            "full spatial rebuild diverged for {model:?} {domain:?} dive={dive} h={height_repr:?}"
                        );
                        assert_eq!(
                            combat_spatial,
                            expected_spatial(live),
                            "combat spatial rebuild diverged for {model:?} {domain:?} dive={dive} h={height_repr:?}"
                        );
                        results.push((live, full_spatial, combat_spatial));
                    }
                    assert_eq!(
                        results[0], results[1],
                        "unset zero diverged from +0.0 for {model:?} {domain:?} dive={dive}"
                    );
                    assert_eq!(
                        results[1], results[2],
                        "+0.0 diverged from -0.0 for {model:?} {domain:?} dive={dive}"
                    );
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies UnitHotCache filtering and live DangerMap DPS for non-shooting and submerged-only turrets"
    )]
    fn p3cm_001_003_unit_hot_cache_skips_non_shooting_and_submerged_only_weapons() {
        let mut reg = crate::default_cyberpunk_registry();
        let all_domain_w = reg.weapons[0].id;
        // Build a Land-only weapon (range 8t) and a submerged-only Naval/Submerged torpedo (range 18t).
        let land_w_id = WeaponId(u16::try_from(reg.weapons.len()).unwrap_or(100));
        let mut land_w = reg.weapons[0].clone();
        land_w.id = land_w_id;
        land_w.code_name = String::from("test:land_only");
        land_w.range = Fixed::from_int(8);
        land_w.damage = 60;
        land_w.reload_ticks = 60;
        land_w.can_target_domains = vec![MoveDomain::Land];
        land_w.traits.hits_submerged = Some(false);
        land_w.traits.requires_shooter_submerged = Some(false);
        reg.weapons.push(land_w);

        let sub_w_id = WeaponId(u16::try_from(reg.weapons.len()).unwrap_or(101));
        let mut sub_w = reg.weapons[0].clone();
        sub_w.id = sub_w_id;
        sub_w.code_name = String::from("test:submerged_only_torp");
        sub_w.range = Fixed::from_int(18);
        sub_w.damage = 120;
        sub_w.reload_ticks = 60;
        sub_w.can_target_domains = vec![MoveDomain::Naval];
        sub_w.traits.hits_submerged = Some(true);
        sub_w.traits.requires_shooter_submerged = Some(true);
        reg.weapons.push(sub_w);

        // Unit A: 1 non-shooting pivot turret (`all_domain_w`) + 1 shooting Land turret (`land_w_id`).
        let pivot_shooter_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap_or(100));
        let mut pivot_shooter = reg.units[0].clone();
        pivot_shooter.id = pivot_shooter_id;
        pivot_shooter.code_name = String::from("test:pivot_plus_shooter");
        pivot_shooter.weapons = vec![all_domain_w, land_w_id];
        pivot_shooter.traits.turrets = vec![
            rw_types::TurretProto {
                name: String::from("pivot"),
                weapon_index: 0,
                can_shoot: Some(false),
                ..rw_types::TurretProto::default()
            },
            rw_types::TurretProto {
                name: String::from("barrel"),
                weapon_index: 1,
                can_shoot: Some(true),
                ..rw_types::TurretProto::default()
            },
        ];
        reg.units.push(pivot_shooter);

        // Unit B: unarmed unit with only a non-shooting nano turret.
        let unarmed_nano_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap_or(101));
        let mut unarmed_nano = reg.units[0].clone();
        unarmed_nano.id = unarmed_nano_id;
        unarmed_nano.code_name = String::from("test:unarmed_nano_pivot");
        unarmed_nano.weapons = Vec::new();
        unarmed_nano.traits.turrets = vec![rw_types::TurretProto {
            name: String::from("nano_pivot"),
            weapon_index: 0,
            can_shoot: Some(false),
            ..rw_types::TurretProto::default()
        }];
        reg.units.push(unarmed_nano);

        // Unit C: surfaced Land cannon + submerged-only Naval/Submerged torpedo.
        let dual_sub_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap_or(102));
        let mut dual_sub = reg.units[0].clone();
        dual_sub.id = dual_sub_id;
        dual_sub.code_name = String::from("test:dual_surface_sub");
        dual_sub.weapons = vec![land_w_id, sub_w_id];
        dual_sub.traits.turrets = vec![
            rw_types::TurretProto {
                name: String::from("deck_gun"),
                weapon_index: 0,
                can_shoot: Some(true),
                ..rw_types::TurretProto::default()
            },
            rw_types::TurretProto {
                name: String::from("sub_torp"),
                weapon_index: 1,
                can_shoot: Some(true),
                ..rw_types::TurretProto::default()
            },
        ];
        reg.units.push(dual_sub);

        let mut cfg = MatchConfig::default_skirmish(9001, "hot_cache_test");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(reg),
            9001,
            2,
            cfg,
        );

        let hot_pivot = w
            .unit_hot_cache
            .get(pivot_shooter_id.0)
            .expect("UnitHotCache entry for pivot_shooter");
        assert_eq!(hot_pivot.base_max_weapon_range, Fixed::from_int(8));
        assert_eq!(
            hot_pivot.base_aggro_domain_mask,
            1_u8 << (MoveDomain::Land as u8)
        );
        assert_eq!(hot_pivot.base_ground_dps, 60);
        assert_eq!(hot_pivot.base_air_dps, 0);
        assert_eq!(hot_pivot.base_naval_dps, 0);

        let hot_unarmed = w
            .unit_hot_cache
            .get(unarmed_nano_id.0)
            .expect("UnitHotCache entry for unarmed_nano");
        assert_eq!(hot_unarmed.base_max_weapon_range, Fixed::ZERO);
        assert_eq!(hot_unarmed.base_aggro_domain_mask, 0);
        assert_eq!(hot_unarmed.base_ground_dps, 0);
        assert_eq!(hot_unarmed.base_air_dps, 0);
        assert_eq!(hot_unarmed.base_naval_dps, 0);
        assert!(!hot_unarmed.primary_fast_engage_ok);

        let hot_dual = w
            .unit_hot_cache
            .get(dual_sub_id.0)
            .expect("UnitHotCache entry for dual_sub");
        assert_eq!(hot_dual.base_max_weapon_range, Fixed::from_int(8));
        assert_eq!(
            hot_dual.base_aggro_domain_mask,
            1_u8 << (MoveDomain::Land as u8),
            "P3CM-003: surfaced UnitHotCache must exclude requires_shooter_submerged weapon domains"
        );

        // Verify DangerMap live threat stamping uses only shooting turrets (60 DPS, not 120; 0 for unarmed).
        let _shooter = w
            .spawn_unit(TeamId(1), pivot_shooter_id, Vec2Fx::from_ints(8, 8))
            .expect("spawn pivot_shooter");
        let _unarmed = w
            .spawn_unit(TeamId(1), unarmed_nano_id, Vec2Fx::from_ints(26, 26))
            .expect("spawn unarmed_nano");
        w.step_ticks(20);
        assert_eq!(
            w.pathing.danger.threat_at_idx(
                TeamId(0),
                8 * 32 + 8,
                MoveDomain::Land,
                TerrainKind::IndustrialFloor,
            ),
            60,
            "P3CM-001: DangerMap must stamp only shooting turret DPS (60), excluding can_shoot=false pivot"
        );
        assert_eq!(
            w.pathing.danger.threat_at_idx(
                TeamId(0),
                8 * 32 + 8,
                MoveDomain::Air,
                TerrainKind::IndustrialFloor,
            ),
            0,
            "P3CM-001: non-shooting all-domain pivot must not stamp air threat"
        );
        assert_eq!(
            w.pathing.danger.threat_at_idx(
                TeamId(0),
                26 * 32 + 26,
                MoveDomain::Land,
                TerrainKind::IndustrialFloor,
            ),
            0,
            "P3CM-001: unarmed unit with can_shoot=false turret must stamp zero DangerMap threat"
        );
    }

    #[test]
    fn p3sc_013_custom_generation_delay_ticks_income_and_reporting() {
        let reg = Arc::new(crate::default_cyberpunk_registry());
        let mut cfg = MatchConfig::default_skirmish(30_015, "p3sc_013");
        cfg.starting_credits = 0;
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(MapData::flat_industrial(32, 32), reg, 30_015, 2, cfg);

        let ext_ty = crate::unit_ids::EXTRACTOR_T1;
        let cc_ty = crate::unit_ids::COMMAND_CENTER;
        // Custom non-CC generator: income_per_sec = 10, generation_delay_ticks = 20 -> 20/cycle, 30/sec.
        let ext_prof = w.unit_profiles.get_mut(ext_ty.0).expect("ext profile");
        ext_prof.income_per_sec = 10;
        ext_prof.generation_delay_ticks = 20;
        // Custom CommandCenter: income_per_sec = 20, generation_delay_ticks = 40 -> 20/cycle (NOT /4!), 30/sec.
        let cc_prof = w.unit_profiles.get_mut(cc_ty.0).expect("cc profile");
        cc_prof.income_per_sec = 20;
        cc_prof.generation_delay_ticks = 40;

        let _ext = w
            .spawn_unit_for_player(PlayerId(0), ext_ty, Vec2Fx::from_ints(10, 10))
            .expect("spawn ext");
        let _cc = w
            .spawn_unit_for_player(PlayerId(0), cc_ty, Vec2Fx::from_ints(16, 16))
            .expect("spawn cc");

        assert_eq!(w.player_income_per_cycle(PlayerId(0)), 40);
        assert_eq!(w.player_income_per_sec(PlayerId(0)), 60);

        w.step_ticks(120);
        assert_eq!(
            w.player_credits(PlayerId(0)),
            120,
            "P3SC-013: custom generation_delay_ticks must pay exact 120 over 120 ticks without CC /4 split"
        );
        assert_eq!(
            w.player_credits(PlayerId(0)),
            w.player_income_per_sec(PlayerId(0)) * 2
        );
        assert_eq!(
            w.player_credits(PlayerId(0)),
            w.player_income_per_cycle(PlayerId(0)) * 3
        );
    }

    #[test]
    fn p3sc_015_upgrade_pruning_restores_launch_nuke_warhead() {
        let reg = Arc::new(crate::default_cyberpunk_registry());
        let mut cfg = MatchConfig::default_skirmish(30_022, "p3sc_015_nuke_prune");
        cfg.starting_credits = 50_000;
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(MapData::flat_industrial(24, 24), reg, 30_022, 2, cfg);
        let ext_t1 = crate::unit_ids::EXTRACTOR_T1;
        let ext_t2 = crate::unit_ids::EXTRACTOR_T2;
        let id = w
            .spawn_unit_for_player(PlayerId(0), ext_t1, Vec2Fx::from_ints(10, 10))
            .expect("spawn ext");
        // Seed an in-queue LaunchNuke item (representing an already-deducted warhead) before
        // upgrading into `extractor_t2` (which has no nuke capability and prunes the LaunchNuke).
        {
            let u = w.unit_mut(id).expect("unit");
            u.stored_nukes = 0;
            u.work_queue.push(crate::actions::ActionWorkItem::new(
                1,
                crate::actions::ActionWorkKind::LaunchNuke {
                    target: Vec2Fx::from_ints(18, 18),
                    weapon_id: WeaponId(0),
                },
                0,
                PlayerId(0),
                0.01,
                false,
                true,
                false,
            ));
        }
        let mut ev = TickEvents::default();
        w.complete_structure_upgrade_or_revert(id, ext_t2, &mut ev);
        assert_eq!(
            w.unit(id).expect("upgraded unit").stored_nukes,
            1,
            "P3SC-015: pruning an invalid LaunchNuke work item during upgrade must restore stored_nukes"
        );
    }

    #[test]
    fn snapshot_empty_alliances_clears_dirty_player_teams() {
        let reg = Arc::new(crate::default_cyberpunk_registry());
        let mut dirty_cfg = MatchConfig::default_skirmish(99_001, "dirty_alliances");
        dirty_cfg.set_fog_mode(FogMode::Los);
        dirty_cfg.players = vec![
            rw_types::PlayerSlot {
                id: PlayerId(0),
                name: String::from("P0"),
                team: TeamId(1),
                control: rw_types::PlayerControl::Human,
                color_index: 0,
            },
            rw_types::PlayerSlot {
                id: PlayerId(1),
                name: String::from("P1"),
                team: TeamId(0),
                control: rw_types::PlayerControl::Human,
                color_index: 1,
            },
        ];
        let mut dirty = SimWorld::with_world(
            MapData::flat_industrial(24, 24),
            Arc::clone(&reg),
            99_001,
            2,
            dirty_cfg,
        );
        dirty.set_mod_state_hash([0xDE; 32]);
        dirty.set_shared_control(true);
        dirty.set_team_income_multiplier(TeamId(0), 200);
        dirty.set_player_income_multiplier(PlayerId(0), 150);
        dirty.surrendered_players.insert(PlayerId(0));
        dirty.ai_directives.push(AiDirective {
            posture: rw_types::AiPosture::AllIn,
            target_priority: rw_types::TargetPriority::Structure,
            attack_sector: Some(TilePos::new(12, 12)),
            defend_sector: Some(TilePos::new(18, 18)),
            preferred_domain: Some(MoveDomain::Land),
            updated_tick: Tick(1),
        });
        assert!(!dirty.player_teams.is_empty());

        let clean = SimWorld::with_world(
            MapData::flat_industrial(24, 24),
            reg,
            99_001,
            2,
            MatchConfig::default_skirmish(99_001, "clean_alliances"),
        );
        let mut snap = clean.export_combat_state();
        snap.player_alliances.clear();
        let bytes = postcard::to_stdvec(&snap).expect("encode snapshot");
        let decoded: CombatStateSnapshot = postcard::from_bytes(&bytes).expect("decode snapshot");
        assert!(decoded.player_alliances.is_empty());

        dirty.import_combat_state(decoded);
        assert!(dirty.player_teams.is_empty());
        assert!(dirty.surrendered_players.is_empty());
        assert_eq!(dirty.mod_state_hash, clean.mod_state_hash);
        assert_ne!(dirty.mod_state_hash, [0xDE; 32]);
        assert!(!dirty.config.shared_control);
        assert_eq!(dirty.ai_directives.len(), clean.ai_directives.len());
        assert_eq!(dirty.tree_edits(), []);
        assert_eq!(dirty.queued_command_log(), []);
        assert!(dirty.config.team_income_multiplier_pct.is_empty());
        assert!(dirty.config.player_income_multiplier_pct.is_empty());

        // Truncated snapshots must fail strict runtime deserialization.
        assert!(postcard::from_bytes::<CombatStateSnapshot>(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn authored_only_battery_behavior_upgrade_rate_defaults() {
        let reg = crate::default_cyberpunk_registry();
        let mut unit = reg.units[0].clone();
        unit.traits = rw_types::UnitTraitsProto::default();
        for familiar in [
            "core:bug_fly",
            "core:bug_nest",
            "core:bug_generator",
            "core:crystal_mid",
            "core:bug_generator_t2",
            "crystal_mid",
        ] {
            unit.code_name = String::from(familiar);
            assert_eq!(
                SimWorld::behavior(&unit),
                rw_types::UnitBehavior::Standard,
                "omitted behavior on {familiar} must never be inferred by name"
            );
            assert_eq!(
                crate::economy::upgrade_rate(&unit),
                None,
                "omitted upgrade_rate on {familiar} must never be inferred by name"
            );
        }
        unit.traits.behavior = Some(rw_types::UnitBehavior::Deposit {
            milli_hp_per_tick: 500,
        });
        unit.traits.upgrade_rate = Some(0.25);
        assert_eq!(
            SimWorld::behavior(&unit),
            rw_types::UnitBehavior::Deposit {
                milli_hp_per_tick: 500,
            }
        );
        assert_eq!(crate::economy::upgrade_rate(&unit), Some(0.25));
        // Invalid upgrade rates (NaN, <=0, >1) remain filtered out.
        for invalid in [0.0_f32, -0.5, 1.5, f32::NAN, f32::INFINITY] {
            unit.traits.upgrade_rate = Some(invalid);
            assert_eq!(crate::economy::upgrade_rate(&unit), None);
        }

        let mut weapon = reg.weapons[0].clone();
        weapon.traits = rw_types::WeaponTraitsProto::default();
        for familiar in [
            "core:nautilus_torpedo_salvo",
            "core:laser_tank_beam",
            "core:flame_turret_flame",
            "core:bug_bee_sting",
        ] {
            weapon.code_name = String::from(familiar);
            assert_eq!(
                SimWorld::battery(&weapon),
                rw_types::WeaponBattery::Standard,
                "omitted battery on {familiar} must never be inferred by name"
            );
        }
        weapon.traits.battery = Some(rw_types::WeaponBattery::Broadside {
            barrel_px: 12,
            mirrored_mounts: 2,
        });
        assert_eq!(
            SimWorld::battery(&weapon),
            rw_types::WeaponBattery::Broadside {
                barrel_px: 12,
                mirrored_mounts: 2,
            }
        );
    }
}
