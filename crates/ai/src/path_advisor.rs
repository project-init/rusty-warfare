//! Tactical Smart-Pathing & Fog-of-War Ambush Advisor (`0 ms` input delay).
//!
//! Architecture:
//! 1. **0 ms Optimistic Dispatch**: [`SmartPathAdvisor::submit_move_order`] immediately returns a
//!    deterministic [`SimCommand::MoveSquad`] (defaulting to [`RoutePolicy::SafeFlank`] when
//!    danger exists, or [`RoutePolicy::Direct`] when clear / `force_direct`) with zero blocking.
//! 2. **Fast-Path Skip**: If `!pathing.has_threat_on_direct_path(...)`, smart refinement is skipped
//!    completely (zero wasted compute moving inside a safe base).
//! 3. **Hard Override**: `force_direct = true` (`Alt+RightClick` or double-right-click) locks the
//!    order to [`RoutePolicy::Direct`].
//! 4. **Deterministic Refinement**: When corridor danger exists and smart-pathing is enabled,
//!    [`SmartPathAdvisor`] traces passable flank waypoints and exposes a [`PathRefinement`]
//!    containing [`SimCommand::RefineRoute`] plus HUD ghost-flank and threat-ring metadata.
//! 5. **Dynamic Fog-of-War Ambush Re-Check**: [`SmartPathAdvisor::check_transit_ambush`] triggers
//!    a rate-limited (`2 s` / `120` ticks per squad) reroute when newly revealed enemy AA/turrets
//!    push `threat_delta` above threshold.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rw_sim::{
    PathingEngine, RouteCandidate, SimCommand, TeamFogSnapshot, UnitSimProfile, UnitSnapshot,
};
use rw_types::{
    BakedRegistry, Fixed, Formation, MoveDomain, OrderId, PlayerId, RoutePolicy, SquadId, TeamId,
    Tick, TilePos, UnitId, Vec2Fx,
};

/// Default minimum ticks between Fog-of-War transit ambush re-checks per squad (`2 s` at `60 Hz`).
pub const AMBUSH_RECHECK_COOLDOWN_TICKS: u64 = 120;

/// Default minimum threat delta required to trigger a dynamic Fog-of-War ambush re-check.
pub const DEFAULT_AMBUSH_THREAT_DELTA: u32 = 20;

/// Tick TTL for retaining idle order-tracking metadata before automatic eviction (`5 min` at `60 Hz`).
const ORDER_STATE_TTL_TICKS: u64 = 18_000;

/// Hard upper bound on tracked squad entries in [`SharedAdvisorState`] to prevent unbounded growth.
const MAX_TRACKED_SQUADS: usize = 2_048;

/// Hard upper bound on tracked unit entries in [`SharedAdvisorState`] to prevent unbounded growth.
const MAX_TRACKED_UNITS: usize = 8_192;

/// Hard upper bound on unpolled ready refinements queued in [`SharedAdvisorState`].
const MAX_READY_REFINEMENTS: usize = 256;

/// Returns `true` iff `units` is non-empty and every unit in the squad supports cliff-climbing
/// (`over_cliff == true`, e.g., `robot_crab`, `experimental_spider`, `modular_spider`).
#[must_use]
pub fn squad_supports_over_cliff(units: &[&UnitSnapshot], registry: &BakedRegistry) -> bool {
    !units.is_empty()
        && units.iter().all(|u| {
            registry.unit(u.unit_type).is_some_and(|proto| {
                UnitSimProfile::derive_from_proto_in_registry(proto, registry).over_cliff
            })
        })
}

/// Returns the bottleneck (slowest) movement speed of `units` in world tiles per second, or `0.0`
/// if `units` is empty or none resolve in `registry`.
#[must_use]
pub fn squad_speed_tiles_per_sec(units: &[&UnitSnapshot], registry: &BakedRegistry) -> f32 {
    let mut slowest: Option<f32> = None;
    for unit in units {
        let Some(proto) = registry.unit(unit.unit_type) else {
            continue;
        };
        let speed = UnitSimProfile::derive_from_proto_in_registry(proto, registry)
            .effective_move_speed
            .to_f32();
        if speed.is_finite() && speed > 0.0 {
            slowest = Some(slowest.map_or(speed, |cur| cur.min(speed)));
        }
    }
    slowest.unwrap_or(0.0)
}

/// Compact squad composition descriptor passed to [`SmartPathAdvisor`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SquadComposition {
    /// Dominant locomotion domain of the moving squad.
    pub domain: MoveDomain,
    /// Number of units in the squad.
    pub unit_count: u16,
    /// Average remaining health percentage (`0..=100`).
    pub avg_health_pct: u8,
    /// Total credit replacement cost of the squad.
    pub total_cost_value: i32,
    /// `true` for fragile high-value groups (builders, artillery, bombers, damaged air).
    pub is_fragile: bool,
    /// `true` if squad carries anti-air weaponry.
    pub has_anti_air: bool,
}

impl Default for SquadComposition {
    fn default() -> Self {
        Self {
            domain: MoveDomain::Land,
            unit_count: 1,
            avg_health_pct: 100,
            total_cost_value: 500,
            is_fragile: false,
            has_anti_air: false,
        }
    }
}

/// Additional strictly fog-fair tactical context passed to [`SmartPathAdvisor`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SquadTacticalContext {
    /// Percentage of squad units currently damaged below 75% HP (`0..=100`).
    pub damaged_ratio_pct: u8,
    /// `true` if any unit in the squad can engage ground/hover/amphibious targets.
    pub has_anti_ground: bool,
    /// `true` if the squad is currently taking fire or recently lost HP.
    pub under_fire: bool,
    /// Number of nearby friendly combat escorts that could cover a push or stage-up.
    pub nearby_friendly_escorts: u16,
    /// Recent friendly casualty heat along the corridor (`0` if none known).
    pub recent_death_heat: u32,
}

/// Input parameters for a human right-click move order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MoveOrderRequest {
    /// Current simulation tick.
    pub tick: Tick,
    /// Issuing team.
    pub team: TeamId,
    /// Issuing player slot.
    pub player: PlayerId,
    /// Logical squad identifier used for order tracking.
    pub squad_id: SquadId,
    /// Monotonic order identifier bound to this move command.
    pub order_id: OrderId,
    /// Selected unit handles.
    pub units: Vec<UnitId>,
    /// Current squad centroid in world space.
    pub origin: Vec2Fx,
    /// Clicked destination in world space.
    pub destination: Vec2Fx,
    /// Map tile size (`Fixed::ONE` by default).
    pub tile_size: Fixed,
    /// Squad tactical composition summary.
    pub composition: SquadComposition,
    /// `true` if issued via rapid double-right-click (elevates urgency).
    pub double_click: bool,
    /// `true` for `Alt+RightClick` hard override locking direct routing.
    pub force_direct: bool,
    /// `true` if `Shift`-queued onto existing waypoints.
    pub queued: bool,
}

/// Immediate `0 ms` result returned synchronously on right-click.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimisticMoveDispatch {
    /// Deterministic [`SimCommand::MoveSquad`] to inject immediately at `0 ms`.
    pub move_cmd: SimCommand,
    /// `true` if a tactical flank refinement was queued for HUD overlay / waypoint refinement.
    pub refinement_dispatched: bool,
    /// Reason refinement was skipped (`Some("force_direct")` or `Some("safe_corridor_fast_path")`).
    pub skipped_reason: Option<&'static str>,
    /// Direct route exposure measured when the advisory request was assembled.
    /// Zero when the order bypasses the advisor.
    pub initial_threat: u32,
}

/// Dynamic Fog-of-War transit ambush check input for an in-flight squad.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransitAmbushCheck {
    /// Current simulation tick.
    pub tick: Tick,
    /// Owning team.
    pub team: TeamId,
    /// Owning player.
    pub player: PlayerId,
    /// In-flight squad identifier.
    pub squad_id: SquadId,
    /// Active order identifier currently executing.
    pub order_id: OrderId,
    /// Live unit handles still on `order_id`.
    pub units: Vec<UnitId>,
    /// Current squad world centroid.
    pub current_pos: Vec2Fx,
    /// Original destination world coordinate.
    pub destination: Vec2Fx,
    /// Map tile size.
    pub tile_size: Fixed,
    /// Squad composition summary.
    pub composition: SquadComposition,
    /// Newly revealed enemy AA/turret threat increase along the path.
    pub threat_delta: u32,
}

/// Deterministic route refinement returned for the next lockstep tick and HUD preview.
#[derive(Clone, Debug, PartialEq)]
pub struct PathRefinement {
    /// Refined squad identifier.
    pub squad_id: SquadId,
    /// Bound active order identifier.
    pub order_id: OrderId,
    /// Deterministic [`SimCommand::RefineRoute`] command to submit on the next tick.
    pub cmd: SimCommand,
    /// Optional companion [`rw_types::PlayerCommand::SetFormation`] command when formation changes.
    pub formation_cmd: Option<SimCommand>,
    /// Selected routing policy.
    pub route_policy: RoutePolicy,
    /// Selected tactical formation.
    pub formation: Formation,
    /// Whether killzone avoidance is active.
    pub avoid_killzones: bool,
    /// Evaluated player urgency (`1..=5`).
    pub player_urgency: u8,
    /// Confidence score (`1.0` for deterministic route selection).
    pub confidence: f32,
    /// Computation latency in milliseconds (`0 ms`).
    pub latency_ms: u32,
    /// Short HUD tooltip explanation (e.g., `"FLANK: avoiding AA killzone"`).
    pub ghost_reason: String,
    /// World-space ghost route polyline for the neon tactical HUD overlay.
    pub ghost_waypoints: Vec<Vec2Fx>,
    /// World-space center of the detected `DangerMap` killzone along the direct corridor, if any.
    pub threat_peak_pos: Option<Vec2Fx>,
    /// Estimated radius (in tiles) of the detected `DangerMap` killzone (`0.0` if none).
    pub threat_peak_radius_tiles: f32,
    /// `true` if triggered by a dynamic Fog-of-War transit ambush re-check.
    pub is_ambush_reroute: bool,
}

/// Diagnostic counters exposed by [`SmartPathAdvisor`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct PathAdvisorStats {
    /// Total move orders submitted to the advisor.
    pub orders_submitted: u64,
    /// Orders that skipped refinement via the `0 ms` safe-corridor fast-path.
    pub fast_path_skips: u64,
    /// Orders that bypassed refinement via `force_direct = true`.
    pub force_direct_bypasses: u64,
    /// Superseded refinements dropped before polling.
    pub coalesced_drops: u64,
    /// Refinements dropped because `order_id` was already superseded.
    pub stale_order_drops: u64,
    /// Accepted deterministic refinements queued.
    pub refinements_accepted: u64,
    /// Dynamic Fog-of-War ambush checks dispatched.
    pub ambush_checks_dispatched: u64,
}

#[derive(Copy, Clone, Debug)]
struct ActiveOrderMeta {
    order_id: OrderId,
    force_direct: bool,
    recorded_tick: Tick,
    seq: u64,
}

#[derive(Debug)]
struct SharedAdvisorState {
    latest_order_by_squad: BTreeMap<SquadId, ActiveOrderMeta>,
    latest_order_by_unit: BTreeMap<UnitId, ActiveOrderMeta>,
    ready_refinements: VecDeque<PathRefinement>,
    last_ambush_check_tick: BTreeMap<SquadId, Tick>,
    latest_tick: Tick,
    next_meta_seq: u64,
    stats: PathAdvisorStats,
}

impl SharedAdvisorState {
    fn new() -> Self {
        Self {
            latest_order_by_squad: BTreeMap::new(),
            latest_order_by_unit: BTreeMap::new(),
            ready_refinements: VecDeque::new(),
            last_ambush_check_tick: BTreeMap::new(),
            latest_tick: Tick(0),
            next_meta_seq: 1,
            stats: PathAdvisorStats::default(),
        }
    }
}

/// Deterministic Smart-Pathing & Fog-of-War Ambush Advisor with `0 ms` input delay.
#[derive(Debug)]
pub struct SmartPathAdvisor {
    enabled: AtomicBool,
    shared: Arc<Mutex<SharedAdvisorState>>,
    ambush_cooldown_ticks: u64,
    ambush_threat_threshold: u32,
}

impl SmartPathAdvisor {
    /// Creates a deterministic [`SmartPathAdvisor`] with explicit `enabled` state.
    #[must_use]
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled: AtomicBool::new(enabled),
            shared: Arc::new(Mutex::new(SharedAdvisorState::new())),
            ambush_cooldown_ticks: AMBUSH_RECHECK_COOLDOWN_TICKS,
            ambush_threat_threshold: DEFAULT_AMBUSH_THREAT_DELTA,
        }
    }

    /// Returns whether smart-pathing flank refinement is currently enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Toggles smart-pathing flank refinement at runtime.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
        // SA032/AIZ030: Immediately flush already-ready refinements on toggle-off so no stale
        // diversion executes after disabling Smart Pathing.
        if !enabled {
            let mut state = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.ready_refinements.clear();
        }
    }

    /// Resets per-match advisor history, monotonic tick clock, and pending refinements (`AIZ033`).
    pub fn reset(&self) {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.latest_tick = Tick(0);
        state.next_meta_seq = 1;
        state.latest_order_by_squad.clear();
        state.latest_order_by_unit.clear();
        state.last_ambush_check_tick.clear();
        state.ready_refinements.clear();
    }

    /// Returns a snapshot of advisor counters.
    #[must_use]
    pub fn stats(&self) -> PathAdvisorStats {
        self.shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats
    }

    /// Returns the set of active `force_direct` [`OrderId`]s (`Alt+RightClick` / double-right-click).
    #[must_use]
    pub fn active_force_direct_orders(&self) -> BTreeSet<OrderId> {
        let state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state
            .latest_order_by_unit
            .values()
            .filter(|meta| meta.force_direct)
            .map(|meta| meta.order_id)
            .collect()
    }

    /// Returns `(tracked_squads, tracked_units, tracked_ambush_cooldowns)`.
    #[must_use]
    pub fn tracked_state_counts(&self) -> (usize, usize, usize) {
        let state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            state.latest_order_by_squad.len(),
            state.latest_order_by_unit.len(),
            state.last_ambush_check_tick.len(),
        )
    }

    /// Prunes dead units and expired squad/ambush entries against the current live unit set.
    pub fn prune_stale_state(&self, now: Tick, live_units: &BTreeSet<UnitId>) {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if now > state.latest_tick {
            state.latest_tick = now;
        }
        state
            .latest_order_by_unit
            .retain(|uid, _| live_units.contains(uid));
        let latest = state.latest_tick;
        prune_expired_locked(&mut state, latest, self.ambush_cooldown_ticks);
    }

    /// Records a hard `force_direct` override (`Alt+RightClick` or double-right-click).
    pub fn record_direct_override(&self, squad_id: SquadId, order_id: OrderId, units: &[UnitId]) {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.stats.orders_submitted = state.stats.orders_submitted.saturating_add(1);
        state.stats.force_direct_bypasses = state.stats.force_direct_bypasses.saturating_add(1);
        let tick = state.latest_tick;
        apply_order_invalidation(&mut state, Some(squad_id), order_id, units, true, tick);
        prune_expired_locked(&mut state, tick, self.ambush_cooldown_ticks);
    }

    /// Invalidates any queued refinements for `squad_id` and/or `units` on a superseding order.
    pub fn cancel_orders_for_units(
        &self,
        squad_id: Option<SquadId>,
        order_id: OrderId,
        units: &[UnitId],
        force_direct: bool,
    ) {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tick = state.latest_tick;
        apply_order_invalidation(&mut state, squad_id, order_id, units, force_direct, tick);
        prune_expired_locked(&mut state, tick, self.ambush_cooldown_ticks);
    }

    /// Handles a human right-click move order with **true `0 ms` optimistic dispatch**.
    pub fn submit_move_order(
        &self,
        req: MoveOrderRequest,
        pathing: &mut PathingEngine,
    ) -> OptimisticMoveDispatch {
        self.submit_move_order_ext(
            req,
            pathing,
            None,
            0,
            0,
            SquadTacticalContext::default(),
            false,
        )
    }

    /// Handles a human right-click move order with optional fog & tactical context.
    pub fn submit_move_order_with_context(
        &self,
        req: MoveOrderRequest,
        pathing: &mut PathingEngine,
        team_fog: Option<&TeamFogSnapshot>,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
    ) -> OptimisticMoveDispatch {
        self.submit_move_order_ext(
            req, pathing, team_fog, map_width, map_height, context, false,
        )
    }

    /// Extended [`Self::submit_move_order_with_context`] plumbing `over_cliff`.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards to submit_move_order_ext_with_speed while preserving call-site ergonomics"
    )]
    pub fn submit_move_order_ext(
        &self,
        req: MoveOrderRequest,
        pathing: &mut PathingEngine,
        team_fog: Option<&TeamFogSnapshot>,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
        over_cliff: bool,
    ) -> OptimisticMoveDispatch {
        self.submit_move_order_ext_with_speed(
            req, pathing, team_fog, map_width, map_height, context, over_cliff, None,
        )
    }

    /// Extended [`Self::submit_move_order_ext`] with optional bottleneck squad speed.
    #[expect(
        clippy::too_many_arguments,
        reason = "preserves public signature for desktop callers while forwarding to internal move evaluator"
    )]
    pub fn submit_move_order_ext_with_speed(
        &self,
        req: MoveOrderRequest,
        pathing: &mut PathingEngine,
        _team_fog: Option<&TeamFogSnapshot>,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
        over_cliff: bool,
        _squad_speed_tiles_per_sec: Option<f32>,
    ) -> OptimisticMoveDispatch {
        self.submit_move_order_inner(req, pathing, map_width, map_height, context, over_cliff)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles force_direct bypass, safe-corridor fast-path skip, over_cliff pathing, DangerMap threat peak discovery, and deterministic SafeFlank refinement"
    )]
    fn submit_move_order_inner(
        &self,
        req: MoveOrderRequest,
        pathing: &mut PathingEngine,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
        over_cliff: bool,
    ) -> OptimisticMoveDispatch {
        let effective_force_direct = req.force_direct || req.double_click;
        {
            let mut state = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if req.tick > state.latest_tick {
                state.latest_tick = req.tick;
            }
            state.stats.orders_submitted = state.stats.orders_submitted.saturating_add(1);
            // P2AH-040: Shift-queued orders (`req.queued == true`) append future legs and must
            // NOT invalidate active refinements or ambush tracking on the currently executing leg.
            if !req.queued {
                apply_order_invalidation(
                    &mut state,
                    Some(req.squad_id),
                    req.order_id,
                    &req.units,
                    effective_force_direct,
                    req.tick,
                );
            }
            let latest = state.latest_tick;
            prune_expired_locked(&mut state, latest, self.ambush_cooldown_ticks);
        }

        if effective_force_direct {
            let mut state = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.stats.force_direct_bypasses = state.stats.force_direct_bypasses.saturating_add(1);
            return OptimisticMoveDispatch {
                move_cmd: SimCommand::MoveSquad {
                    team: req.team,
                    order_id: req.order_id,
                    squad_id: Some(req.squad_id),
                    units: req.units,
                    destination: req.destination,
                    policy: RoutePolicy::ForcedDirect,
                    formation: Formation::Default,
                    queued: req.queued,
                },
                refinement_dispatched: false,
                initial_threat: 0,
                skipped_reason: Some("force_direct"),
            };
        }

        let start_tile = TilePos::from_world(req.origin, req.tile_size);
        let goal_tile = TilePos::from_world(req.destination, req.tile_size);

        if !self.is_enabled()
            || !pathing.has_threat_on_direct_path_ext(
                req.composition.domain,
                req.team,
                start_tile,
                goal_tile,
                over_cliff,
            )
        {
            let mut state = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.stats.fast_path_skips = state.stats.fast_path_skips.saturating_add(1);
            return OptimisticMoveDispatch {
                move_cmd: SimCommand::MoveSquad {
                    team: req.team,
                    order_id: req.order_id,
                    squad_id: Some(req.squad_id),
                    units: req.units,
                    destination: req.destination,
                    policy: RoutePolicy::Direct,
                    formation: Formation::Default,
                    queued: req.queued,
                },
                refinement_dispatched: false,
                initial_threat: 0,
                skipped_reason: Some("safe_corridor_fast_path"),
            };
        }

        if req.queued {
            return OptimisticMoveDispatch {
                move_cmd: SimCommand::MoveSquad {
                    team: req.team,
                    order_id: req.order_id,
                    squad_id: Some(req.squad_id),
                    units: req.units,
                    destination: req.destination,
                    policy: RoutePolicy::SafeFlank,
                    formation: Formation::Default,
                    queued: true,
                },
                refinement_dispatched: false,
                initial_threat: 0,
                skipped_reason: Some("queued_waypoint"),
            };
        }

        let max_trace_steps = compute_max_trace_steps(map_width, map_height, start_tile, goal_tile);
        let candidates = pathing.score_candidate_routes_ext(
            req.composition.domain,
            req.team,
            start_tile,
            goal_tile,
            over_cliff,
        );
        let safe_flank_waypoints = trace_policy_waypoints(
            pathing,
            req.composition.domain,
            req.team,
            req.origin,
            req.destination,
            req.tile_size,
            map_width,
            map_height,
            RoutePolicy::SafeFlank,
            over_cliff,
            max_trace_steps,
        );
        let (threat_peak_pos, threat_peak_radius_tiles) = find_corridor_threat_peak(
            pathing,
            req.composition.domain,
            req.team,
            start_tile,
            goal_tile,
            req.tile_size,
            map_width,
            map_height,
            over_cliff,
            &candidates[0],
        );

        let direct_threat = candidates[0].max_threat.max(candidates[0].sum_threat);
        let direct_aa = candidates[0].aa_exposure;
        let reason_str = if req.composition.domain == MoveDomain::Air && direct_aa > 0 {
            "avoiding AA killzone"
        } else if direct_threat > 0 {
            "flanking hostile turret arc"
        } else {
            "tactical flank"
        };
        let ghost_waypoints = if safe_flank_waypoints.is_empty() {
            vec![req.destination]
        } else {
            safe_flank_waypoints
        };
        let player_urgency = if context.under_fire || context.damaged_ratio_pct >= 50 {
            4_u8
        } else if req.composition.is_fragile || context.recent_death_heat > 0 {
            3_u8
        } else {
            2_u8
        };

        let refinement = PathRefinement {
            squad_id: req.squad_id,
            order_id: req.order_id,
            cmd: SimCommand::RefineRoute {
                team: req.team,
                order_id: req.order_id,
                units: req.units.clone(),
                waypoints: ghost_waypoints.clone(),
                policy: RoutePolicy::SafeFlank,
            },
            formation_cmd: None,
            route_policy: RoutePolicy::SafeFlank,
            formation: Formation::Default,
            avoid_killzones: true,
            player_urgency,
            confidence: 1.0,
            latency_ms: 0,
            ghost_reason: format!("FLANK: {reason_str}"),
            ghost_waypoints,
            threat_peak_pos,
            threat_peak_radius_tiles,
            is_ambush_reroute: false,
        };

        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        push_ready_refinement(&mut state, refinement);

        OptimisticMoveDispatch {
            move_cmd: SimCommand::MoveSquad {
                team: req.team,
                order_id: req.order_id,
                squad_id: Some(req.squad_id),
                units: req.units,
                destination: req.destination,
                policy: RoutePolicy::SafeFlank,
                formation: Formation::Default,
                queued: req.queued,
            },
            refinement_dispatched: true,
            initial_threat: if req.composition.domain == MoveDomain::Air {
                candidates[0].aa_exposure
            } else {
                candidates[0].max_threat
            },
            skipped_reason: None,
        }
    }

    /// Dynamic Fog-of-War ambush re-check for an in-flight squad.
    pub fn check_transit_ambush(
        &self,
        check: TransitAmbushCheck,
        pathing: &mut PathingEngine,
    ) -> bool {
        self.check_transit_ambush_ext(
            check,
            pathing,
            None,
            0,
            0,
            SquadTacticalContext::default(),
            false,
        )
    }

    /// Dynamic Fog-of-War ambush re-check with fog & tactical context.
    pub fn check_transit_ambush_with_context(
        &self,
        check: TransitAmbushCheck,
        pathing: &mut PathingEngine,
        team_fog: Option<&TeamFogSnapshot>,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
    ) -> bool {
        self.check_transit_ambush_ext(
            check, pathing, team_fog, map_width, map_height, context, false,
        )
    }

    /// Extended [`Self::check_transit_ambush_with_context`] plumbing `over_cliff`.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards to check_transit_ambush_ext_with_speed while preserving signature"
    )]
    pub fn check_transit_ambush_ext(
        &self,
        check: TransitAmbushCheck,
        pathing: &mut PathingEngine,
        team_fog: Option<&TeamFogSnapshot>,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
        over_cliff: bool,
    ) -> bool {
        self.check_transit_ambush_ext_with_speed(
            check, pathing, team_fog, map_width, map_height, context, over_cliff, None,
        )
    }

    /// Extended [`Self::check_transit_ambush_ext`] with optional bottleneck squad speed.
    #[expect(
        clippy::too_many_arguments,
        reason = "preserves public signature for desktop callers while forwarding to internal ambush evaluator"
    )]
    pub fn check_transit_ambush_ext_with_speed(
        &self,
        check: TransitAmbushCheck,
        pathing: &mut PathingEngine,
        _team_fog: Option<&TeamFogSnapshot>,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
        over_cliff: bool,
        _squad_speed_tiles_per_sec: Option<f32>,
    ) -> bool {
        self.check_transit_ambush_inner(check, pathing, map_width, map_height, context, over_cliff)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "rate-limits ambush checks, traces passable threat-aware over_cliff routes, and emits deterministic ambush reroute"
    )]
    fn check_transit_ambush_inner(
        &self,
        check: TransitAmbushCheck,
        pathing: &mut PathingEngine,
        map_width: u16,
        map_height: u16,
        context: SquadTacticalContext,
        over_cliff: bool,
    ) -> bool {
        if !self.is_enabled() || check.threat_delta < self.ambush_threat_threshold {
            return false;
        }

        {
            let mut state = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if check.tick > state.latest_tick {
                state.latest_tick = check.tick;
            }
            if let Some(meta) = state.latest_order_by_squad.get(&check.squad_id)
                && (meta.force_direct || meta.order_id != check.order_id)
            {
                return false;
            }
            if check.units.iter().any(|uid| {
                state
                    .latest_order_by_unit
                    .get(uid)
                    .is_some_and(|meta| meta.force_direct || meta.order_id != check.order_id)
            }) {
                return false;
            }
            if let Some(&last_tick) = state.last_ambush_check_tick.get(&check.squad_id)
                && check.tick.0.saturating_sub(last_tick.0) < self.ambush_cooldown_ticks
            {
                return false;
            }
            let seq = state.next_meta_seq;
            state.next_meta_seq = state.next_meta_seq.saturating_add(1);
            let meta = ActiveOrderMeta {
                order_id: check.order_id,
                force_direct: false,
                recorded_tick: check.tick,
                seq,
            };
            state.latest_order_by_squad.insert(check.squad_id, meta);
            for &uid in &check.units {
                state.latest_order_by_unit.insert(uid, meta);
            }
            state
                .last_ambush_check_tick
                .insert(check.squad_id, check.tick);
            state.stats.ambush_checks_dispatched =
                state.stats.ambush_checks_dispatched.saturating_add(1);
            let latest = state.latest_tick;
            prune_expired_locked(&mut state, latest, self.ambush_cooldown_ticks);
        }

        let start_tile = TilePos::from_world(check.current_pos, check.tile_size);
        let goal_tile = TilePos::from_world(check.destination, check.tile_size);
        let max_trace_steps = compute_max_trace_steps(map_width, map_height, start_tile, goal_tile);
        let candidates = pathing.score_candidate_routes_ext(
            check.composition.domain,
            check.team,
            start_tile,
            goal_tile,
            over_cliff,
        );
        let safe_flank_waypoints = trace_policy_waypoints(
            pathing,
            check.composition.domain,
            check.team,
            check.current_pos,
            check.destination,
            check.tile_size,
            map_width,
            map_height,
            RoutePolicy::SafeFlank,
            over_cliff,
            max_trace_steps,
        );
        let (threat_peak_pos, threat_peak_radius_tiles) = find_corridor_threat_peak(
            pathing,
            check.composition.domain,
            check.team,
            start_tile,
            goal_tile,
            check.tile_size,
            map_width,
            map_height,
            over_cliff,
            &candidates[0],
        );

        let ghost_waypoints = if safe_flank_waypoints.is_empty() {
            vec![check.destination]
        } else {
            safe_flank_waypoints
        };
        let reason_str =
            if check.composition.domain == MoveDomain::Air && candidates[0].aa_exposure > 0 {
                "avoiding AA killzone"
            } else {
                "flanking newly revealed threat"
            };

        let player_urgency = if context.under_fire || context.damaged_ratio_pct >= 50 {
            5_u8
        } else {
            4_u8
        };

        let refinement = PathRefinement {
            squad_id: check.squad_id,
            order_id: check.order_id,
            cmd: SimCommand::RefineRoute {
                team: check.team,
                order_id: check.order_id,
                units: check.units,
                waypoints: ghost_waypoints.clone(),
                policy: RoutePolicy::SafeFlank,
            },
            formation_cmd: None,
            route_policy: RoutePolicy::SafeFlank,
            formation: Formation::Default,
            avoid_killzones: true,
            player_urgency,
            confidence: 1.0,
            latency_ms: 0,
            ghost_reason: format!("AMBUSH EVADE: {reason_str}"),
            ghost_waypoints,
            threat_peak_pos,
            threat_peak_radius_tiles,
            is_ambush_reroute: true,
        };

        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        push_ready_refinement(&mut state, refinement);
        true
    }

    /// Non-blocking drain of all ready, still-active [`PathRefinement`] handbacks.
    #[must_use]
    pub fn poll_refinements(&self) -> Vec<PathRefinement> {
        let mut state = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.enabled.load(Ordering::Relaxed) {
            state.ready_refinements.clear();
            return Vec::new();
        }
        let mut out = Vec::with_capacity(state.ready_refinements.len());
        while let Some(item) = state.ready_refinements.pop_front() {
            if is_refinement_active(&state, &item) {
                out.push(item);
            } else {
                state.stats.stale_order_drops = state.stats.stale_order_drops.saturating_add(1);
            }
        }
        out
    }

    /// Synchronous advisor is always immediately idle.
    #[must_use]
    pub const fn wait_idle(&self, _timeout: Duration) -> bool {
        true
    }
}

fn push_ready_refinement(state: &mut SharedAdvisorState, refinement: PathRefinement) {
    if !is_refinement_active(state, &refinement) {
        state.stats.stale_order_drops = state.stats.stale_order_drops.saturating_add(1);
        return;
    }
    state.stats.refinements_accepted = state.stats.refinements_accepted.saturating_add(1);
    while state.ready_refinements.len() >= MAX_READY_REFINEMENTS {
        let _ = state.ready_refinements.pop_front();
        state.stats.coalesced_drops = state.stats.coalesced_drops.saturating_add(1);
    }
    state.ready_refinements.push_back(refinement);
}

fn refinement_units(refinement: &PathRefinement) -> &[UnitId] {
    match &refinement.cmd {
        SimCommand::RefineRoute { units, .. } | SimCommand::MoveSquad { units, .. } => units,
        _ => &[],
    }
}

fn is_refinement_active(state: &SharedAdvisorState, refinement: &PathRefinement) -> bool {
    let squad_active = state
        .latest_order_by_squad
        .get(&refinement.squad_id)
        .is_some_and(|meta| !meta.force_direct && meta.order_id == refinement.order_id);
    if !squad_active {
        return false;
    }
    let units = refinement_units(refinement);
    !units.iter().any(|uid| {
        state
            .latest_order_by_unit
            .get(uid)
            .is_some_and(|meta| meta.force_direct || meta.order_id != refinement.order_id)
    })
}

fn apply_order_invalidation(
    state: &mut SharedAdvisorState,
    squad_id: Option<SquadId>,
    order_id: OrderId,
    units: &[UnitId],
    force_direct: bool,
    recorded_tick: Tick,
) {
    let seq = state.next_meta_seq;
    state.next_meta_seq = state.next_meta_seq.saturating_add(1);
    let meta = ActiveOrderMeta {
        order_id,
        force_direct,
        recorded_tick,
        seq,
    };
    if let Some(sid) = squad_id {
        state.latest_order_by_squad.insert(sid, meta);
    }
    for &uid in units {
        state.latest_order_by_unit.insert(uid, meta);
    }
    let mut kept = VecDeque::with_capacity(state.ready_refinements.len());
    while let Some(item) = state.ready_refinements.pop_front() {
        if is_refinement_active(state, &item) {
            kept.push_back(item);
        } else {
            state.stats.stale_order_drops = state.stats.stale_order_drops.saturating_add(1);
        }
    }
    state.ready_refinements = kept;
}

fn prune_expired_locked(state: &mut SharedAdvisorState, now: Tick, ambush_cooldown_ticks: u64) {
    let ambush_ttl = ambush_cooldown_ticks.max(1);
    state
        .last_ambush_check_tick
        .retain(|_, &mut t| now.0.saturating_sub(t.0) < ambush_ttl);
    if state.last_ambush_check_tick.len() > MAX_TRACKED_SQUADS {
        let mut by_age: Vec<(Tick, SquadId)> = state
            .last_ambush_check_tick
            .iter()
            .map(|(&sid, &t)| (t, sid))
            .collect();
        by_age.sort_unstable();
        let to_drop = state
            .last_ambush_check_tick
            .len()
            .saturating_sub(MAX_TRACKED_SQUADS);
        for (_, sid) in by_age.into_iter().take(to_drop) {
            state.last_ambush_check_tick.remove(&sid);
        }
    }

    let ready_squads: BTreeSet<SquadId> =
        state.ready_refinements.iter().map(|r| r.squad_id).collect();
    state.latest_order_by_squad.retain(|sid, meta| {
        ready_squads.contains(sid)
            || now.0.saturating_sub(meta.recorded_tick.0) <= ORDER_STATE_TTL_TICKS
    });
    if state.latest_order_by_squad.len() > MAX_TRACKED_SQUADS {
        let mut evictable: Vec<(u64, SquadId)> = state
            .latest_order_by_squad
            .iter()
            .filter(|(sid, _)| !ready_squads.contains(sid))
            .map(|(&sid, meta)| (meta.seq, sid))
            .collect();
        evictable.sort_unstable();
        let to_drop = state
            .latest_order_by_squad
            .len()
            .saturating_sub(MAX_TRACKED_SQUADS);
        for (_, sid) in evictable.into_iter().take(to_drop) {
            state.latest_order_by_squad.remove(&sid);
        }
    }

    let protected_units: BTreeSet<UnitId> = state
        .ready_refinements
        .iter()
        .flat_map(|r| refinement_units(r).iter().copied())
        .collect();
    state.latest_order_by_unit.retain(|uid, meta| {
        protected_units.contains(uid)
            || now.0.saturating_sub(meta.recorded_tick.0) <= ORDER_STATE_TTL_TICKS
    });
    if state.latest_order_by_unit.len() > MAX_TRACKED_UNITS {
        let mut evictable: Vec<(u64, UnitId)> = state
            .latest_order_by_unit
            .iter()
            .filter(|(uid, _)| !protected_units.contains(uid))
            .map(|(&uid, meta)| (meta.seq, uid))
            .collect();
        evictable.sort_unstable();
        let to_drop = state
            .latest_order_by_unit
            .len()
            .saturating_sub(MAX_TRACKED_UNITS);
        for (_, uid) in evictable.into_iter().take(to_drop) {
            state.latest_order_by_unit.remove(&uid);
        }
    }
}

/// Probes [`PathingEngine`]'s strictly team-fog-filtered `DangerMap` along the direct corridor
/// (`start_tile -> goal_tile`) and refines along cardinal axes to locate the real killzone center
/// (`threat_peak_pos`) and footprint radius (`threat_peak_radius_tiles`) in `< 0.1 ms`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "samples corridor DangerMap tiles and refines plateau center and cardinal threat radius cleanly"
)]
fn find_corridor_threat_peak(
    pathing: &mut PathingEngine,
    domain: MoveDomain,
    team: TeamId,
    start_tile: TilePos,
    goal_tile: TilePos,
    tile_size: Fixed,
    map_width: u16,
    map_height: u16,
    over_cliff: bool,
    direct_candidate: &RouteCandidate,
) -> (Option<Vec2Fx>, f32) {
    if direct_candidate.max_threat == 0
        && direct_candidate.sum_threat == 0
        && direct_candidate.aa_exposure == 0
    {
        return (None, 0.0);
    }

    let step_unit = if tile_size > Fixed::ZERO {
        tile_size
    } else {
        Fixed::ONE
    };
    let max_x = if map_width > 0 {
        i32::from(map_width).saturating_sub(1)
    } else {
        i32::MAX / 2
    };
    let max_y = if map_height > 0 {
        i32::from(map_height).saturating_sub(1)
    } else {
        i32::MAX / 2
    };

    // P2AH-038: Probe DangerMap strictly via `has_threat_on_direct_path_ext(..., tile, tile)`
    // instead of invoking `score_candidate_routes_ext` (which ran `evaluate_hold_safe` BFS and
    // clobbered `PathingEngine::last_score` ~50–80x per move order).
    let mut probe_cache: BTreeMap<TilePos, bool> = BTreeMap::new();
    let mut probe_hot = |pathing: &mut PathingEngine, tile: TilePos| -> bool {
        if tile.x < 0 || tile.y < 0 || tile.x > max_x || tile.y > max_y {
            return false;
        }
        if let Some(&cached) = probe_cache.get(&tile) {
            return cached;
        }
        let (probe_domain, probe_over_cliff) = if domain == MoveDomain::Air
            || pathing.is_tile_passable_ext(tile, domain, over_cliff)
        {
            (domain, over_cliff)
        } else if pathing.is_tile_passable_ext(tile, MoveDomain::Amphibious, true)
            || pathing.is_building_blocked(tile)
        {
            (MoveDomain::Amphibious, true)
        } else {
            probe_cache.insert(tile, false);
            return false;
        };
        let hot =
            pathing.has_threat_on_direct_path_ext(probe_domain, team, tile, tile, probe_over_cliff);
        probe_cache.insert(tile, hot);
        hot
    };

    let dx = goal_tile.x - start_tile.x;
    let dy = goal_tile.y - start_tile.y;
    let chebyshev = start_tile
        .x
        .abs_diff(goal_tile.x)
        .max(start_tile.y.abs_diff(goal_tile.y));
    let steps = chebyshev.clamp(1, 16);

    let mut hot_chord_tiles: Vec<TilePos> = Vec::new();
    for i in 0..=steps {
        let num = i64::from(i);
        let den = i64::from(steps);
        let tx = start_tile.x + i32::try_from(i64::from(dx) * num / den).unwrap_or(0);
        let ty = start_tile.y + i32::try_from(i64::from(dy) * num / den).unwrap_or(0);
        let tile = TilePos::new(tx.clamp(0, max_x), ty.clamp(0, max_y));
        if probe_hot(pathing, tile) {
            hot_chord_tiles.push(tile);
        }
    }

    // If the straight chord missed a curved bridge/canyon killzone, trace along the actual Direct
    // flowfield and sample points along that path.
    if hot_chord_tiles.is_empty() {
        let direct_origin = start_tile.to_world_center(step_unit);
        let direct_dest = goal_tile.to_world_center(step_unit);
        let max_trace = compute_max_trace_steps(map_width, map_height, start_tile, goal_tile);
        let direct_wps = trace_policy_waypoints(
            pathing,
            domain,
            team,
            direct_origin,
            direct_dest,
            step_unit,
            map_width,
            map_height,
            RoutePolicy::Direct,
            over_cliff,
            max_trace,
        );
        for wp in direct_wps {
            let tile = TilePos::from_world(wp, step_unit);
            if probe_hot(pathing, tile) {
                hot_chord_tiles.push(tile);
            }
        }
    }

    if hot_chord_tiles.is_empty() {
        return (None, 0.0);
    }
    let peak = hot_chord_tiles[hot_chord_tiles.len() / 2];

    // Measure cardinal threat plateau bounds around `peak` via exponential + binary search using
    // O(1) tile threat checks (zero BFS calls).
    let mut scan_ray =
        |pathing: &mut PathingEngine, origin: TilePos, dir_x: i32, dir_y: i32| -> i32 {
            let is_hot = |pathing: &mut PathingEngine,
                          step: i32,
                          probe: &mut dyn FnMut(&mut PathingEngine, TilePos) -> bool|
             -> bool {
                let t = TilePos::new(origin.x + dir_x * step, origin.y + dir_y * step);
                if probe(pathing, t) {
                    return true;
                }
                // Bridge a 1-tile unprobeable obstacle (e.g. elev-5 rock) inside a threat circle.
                let next_step = step + 1;
                if next_step <= 12 {
                    let t_next =
                        TilePos::new(origin.x + dir_x * next_step, origin.y + dir_y * next_step);
                    if probe(pathing, t_next) {
                        return true;
                    }
                }
                false
            };
            let mut lo = 0_i32;
            let mut hi = 13_i32;
            for step in [1_i32, 2, 4, 8, 12] {
                if is_hot(pathing, step, &mut probe_hot) {
                    lo = step;
                } else {
                    hi = step;
                    break;
                }
            }
            while lo + 1 < hi {
                let mid = i32::midpoint(lo, hi);
                if is_hot(pathing, mid, &mut probe_hot) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };

    let x_neg0 = scan_ray(pathing, peak, -1, 0);
    let x_pos0 = scan_ray(pathing, peak, 1, 0);
    let cx = peak.x + (x_pos0 - x_neg0) / 2;
    let y_neg = scan_ray(pathing, TilePos::new(cx, peak.y), 0, -1);
    let y_pos = scan_ray(pathing, TilePos::new(cx, peak.y), 0, 1);
    let cy = peak.y + (y_pos - y_neg) / 2;
    let x_neg = scan_ray(pathing, TilePos::new(cx, cy), -1, 0);
    let x_pos = scan_ray(pathing, TilePos::new(cx, cy), 1, 0);
    let final_cx = cx + (x_pos - x_neg) / 2;

    let half_width_tiles = f32::from(u16::try_from(x_neg.saturating_add(x_pos)).unwrap_or(0)) * 0.5;
    let half_height_tiles =
        f32::from(u16::try_from(y_neg.saturating_add(y_pos)).unwrap_or(0)) * 0.5;
    let radius_tiles = half_width_tiles.max(half_height_tiles).clamp(2.5, 12.0);
    let center_tile = TilePos::new(final_cx.clamp(0, max_x), cy.clamp(0, max_y));
    (Some(center_tile.to_world_center(step_unit)), radius_tiles)
}

/// Computes the dynamic step budget for flowfield polyline tracing so `350×350` / `384×384`
/// cross-map flanks never truncate mid-map.
fn compute_max_trace_steps(
    map_width: u16,
    map_height: u16,
    start_tile: TilePos,
    goal_tile: TilePos,
) -> usize {
    let w = usize::from(map_width)
        .max(usize::try_from(start_tile.x.max(goal_tile.x).saturating_add(1)).unwrap_or(0));
    let h = usize::from(map_height)
        .max(usize::try_from(start_tile.y.max(goal_tile.y).saturating_add(1)).unwrap_or(0));
    w.saturating_add(h).saturating_mul(2).clamp(192, 1024)
}

/// Traces real terrain-passable, threat-avoiding waypoints directly through [`PathingEngine`]'s
/// deterministic flowfield so refined routes never curve over impassable cliffs/water, into the
/// wrong threat side, or outside map bounds.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "traces flowfield waypoints with domain, over_cliff, policy, map bounds, and map-scaled step limit"
)]
fn trace_policy_waypoints(
    pathing: &mut PathingEngine,
    domain: MoveDomain,
    team: TeamId,
    origin: Vec2Fx,
    destination: Vec2Fx,
    tile_size: Fixed,
    map_width: u16,
    map_height: u16,
    policy: RoutePolicy,
    over_cliff: bool,
    max_steps: usize,
) -> Vec<Vec2Fx> {
    let step_unit = if tile_size > Fixed::ZERO {
        tile_size
    } else {
        Fixed::ONE
    };
    let max_x = if map_width > 0 {
        i32::from(map_width).saturating_sub(1)
    } else {
        i32::MAX / 2
    };
    let max_y = if map_height > 0 {
        i32::from(map_height).saturating_sub(1)
    } else {
        i32::MAX / 2
    };
    let goal_tile = TilePos::from_world(destination, step_unit);
    let arrive_dist = step_unit.saturating_mul(Fixed::from_ratio(3, 2));

    let start_tile = TilePos::from_world(origin, step_unit);
    let mut cur_tile = start_tile;
    let mut cur = cur_tile.to_world_center(step_unit);
    let mut visited: BTreeSet<(i32, i32)> = BTreeSet::new();
    visited.insert((start_tile.x, start_tile.y));

    let in_bounds_and_passable = |pathing: &PathingEngine, t: TilePos| -> bool {
        t.x >= 0
            && t.y >= 0
            && t.x <= max_x
            && t.y <= max_y
            && pathing.is_tile_passable_ext(t, domain, over_cliff)
    };

    let mut reached_goal = false;
    let mut traced: Vec<Vec2Fx> = Vec::with_capacity(max_steps.min(256));
    for _ in 0..max_steps {
        if cur_tile == goal_tile || cur.distance(destination) <= arrive_dist {
            reached_goal = true;
            break;
        }
        let vel = pathing.sample_velocity_ext(domain, team, cur, goal_tile, policy, over_cliff);
        // Normalize before quantizing so high-cost terrain speed scaling never truncates the trace.
        let dir = vel.normalized_or_zero();
        if dir == Vec2Fx::ZERO {
            break;
        }
        let dx = if dir.x.to_raw() > 8_192 {
            1
        } else if dir.x.to_raw() < -8_192 {
            -1
        } else {
            0
        };
        let dy = if dir.y.to_raw() > 8_192 {
            1
        } else if dir.y.to_raw() < -8_192 {
            -1
        } else {
            0
        };
        if dx == 0 && dy == 0 {
            break;
        }

        // Verify target tile bounds, passability, and diagonal corner passability for non-Air units;
        // fall back cleanly to the stronger passable cardinal component when a diagonal clips a wall.
        let mut candidates = [(0_i32, 0_i32); 3];
        let mut cand_len = 0_usize;
        if dx != 0 && dy != 0 {
            candidates[cand_len] = (dx, dy);
            cand_len += 1;
            if dir.x.to_raw().abs() >= dir.y.to_raw().abs() {
                candidates[cand_len] = (dx, 0);
                cand_len += 1;
                candidates[cand_len] = (0, dy);
                cand_len += 1;
            } else {
                candidates[cand_len] = (0, dy);
                cand_len += 1;
                candidates[cand_len] = (dx, 0);
                cand_len += 1;
            }
        } else {
            candidates[cand_len] = (dx, dy);
            cand_len += 1;
        }

        let mut picked: Option<TilePos> = None;
        for &(sdx, sdy) in &candidates[..cand_len] {
            let cand = TilePos::new(cur_tile.x + sdx, cur_tile.y + sdy);
            if visited.contains(&(cand.x, cand.y)) || !in_bounds_and_passable(pathing, cand) {
                continue;
            }
            if sdx != 0
                && sdy != 0
                && domain != MoveDomain::Air
                && (!in_bounds_and_passable(pathing, TilePos::new(cur_tile.x + sdx, cur_tile.y))
                    || !in_bounds_and_passable(pathing, TilePos::new(cur_tile.x, cur_tile.y + sdy)))
            {
                continue;
            }
            picked = Some(cand);
            break;
        }

        let Some(next_tile) = picked else {
            break;
        };
        visited.insert((next_tile.x, next_tile.y));
        cur_tile = next_tile;
        cur = cur_tile.to_world_center(step_unit);
        traced.push(cur);
    }
    if cur_tile == goal_tile || cur.distance(destination) <= arrive_dist {
        reached_goal = true;
    }

    if traced.is_empty() {
        return vec![destination];
    }

    simplify_traced_waypoints(
        origin,
        destination,
        &traced,
        reached_goal,
        pathing,
        domain,
        team,
        policy,
        over_cliff,
        step_unit,
    )
}

/// Supercover line-grid passability check verifying every tile touched by `a -> b` and both
/// orthogonal corner tiles on diagonal steps for non-Air units (`P2AH-039`).
fn segment_tiles_passable(
    pathing: &PathingEngine,
    domain: MoveDomain,
    over_cliff: bool,
    step_unit: Fixed,
    a: Vec2Fx,
    b: Vec2Fx,
) -> bool {
    if domain == MoveDomain::Air {
        return true;
    }
    let ta = TilePos::from_world(a, step_unit);
    let tb = TilePos::from_world(b, step_unit);
    if ta == tb {
        return true;
    }
    let dx = tb.x - ta.x;
    let dy = tb.y - ta.y;
    let sx = dx.signum();
    let sy = dy.signum();
    let adx = dx.abs();
    let ady = dy.abs();
    let mut cx = ta.x;
    let mut cy = ta.y;
    let mut err = adx - ady;
    while cx != tb.x || cy != tb.y {
        let e2 = err * 2;
        let step_x = e2 > -ady;
        let step_y = e2 < adx;
        let prev_x = cx;
        let prev_y = cy;
        if step_x {
            err -= ady;
            cx += sx;
        }
        if step_y {
            err += adx;
            cy += sy;
        }
        // On a diagonal transition, non-Air units must clear BOTH orthogonal corner tiles so
        // chords never clip 1-tile diagonal walls or cliffs.
        if step_x
            && step_y
            && (!pathing.is_tile_passable_ext(TilePos::new(cx, prev_y), domain, over_cliff)
                || !pathing.is_tile_passable_ext(TilePos::new(prev_x, cy), domain, over_cliff))
        {
            return false;
        }
        let next = TilePos::new(cx, cy);
        if next != tb && !pathing.is_tile_passable_ext(next, domain, over_cliff) {
            return false;
        }
    }
    true
}

/// Checks whether a simplified chord `a -> b` is safe to collapse: always requires supercover
/// terrain passability, and for `SafeFlank` routes also rejects collapsing across a `DangerMap`
/// killzone (`P2AH-039`).
#[expect(
    clippy::too_many_arguments,
    reason = "checks both supercover passability and SafeFlank threat avoidance on a candidate chord"
)]
fn segment_chord_allowed(
    pathing: &mut PathingEngine,
    domain: MoveDomain,
    team: TeamId,
    policy: RoutePolicy,
    over_cliff: bool,
    step_unit: Fixed,
    a: Vec2Fx,
    b: Vec2Fx,
) -> bool {
    if !segment_tiles_passable(pathing, domain, over_cliff, step_unit, a, b) {
        return false;
    }
    if policy == RoutePolicy::SafeFlank {
        let ta = TilePos::from_world(a, step_unit);
        let tb = TilePos::from_world(b, step_unit);
        if ta != tb && pathing.has_threat_on_direct_path_ext(domain, team, ta, tb, over_cliff) {
            return false;
        }
    }
    true
}

/// Compresses a tile-by-tile traced flowfield polyline into concise, terrain- and threat-verified
/// waypoints preserving the flank apex and major turns, always terminating at `destination` when
/// reachable (`P2AH-039`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies every simplified polyline chord including origin->traced[0] and SafeFlank threat ceilings"
)]
fn simplify_traced_waypoints(
    origin: Vec2Fx,
    destination: Vec2Fx,
    traced: &[Vec2Fx],
    reached_goal: bool,
    pathing: &mut PathingEngine,
    domain: MoveDomain,
    team: TeamId,
    policy: RoutePolicy,
    over_cliff: bool,
    step_unit: Fixed,
) -> Vec<Vec2Fx> {
    if traced.len() <= 2 {
        let mut out = traced.to_vec();
        let last_pt = out.last().copied().unwrap_or(origin);
        if last_pt != destination
            && (reached_goal
                || segment_tiles_passable(
                    pathing,
                    domain,
                    over_cliff,
                    step_unit,
                    last_pt,
                    destination,
                ))
        {
            out.push(destination);
        }
        return out;
    }

    // Build anchored polyline `[origin, traced...]` so `prev_idx = 0` represents `origin` and
    // `traced[0]` (index 1) can NEVER be skipped during initial-leg subdivision (`P2AH-039`).
    let mut anchored = Vec::with_capacity(traced.len() + 1);
    anchored.push(origin);
    anchored.extend_from_slice(traced);

    // Find the peak lateral deviation from the direct chord `origin -> destination` (the true flank apex).
    let (apex_rel, max_dev) = furthest_point_from_segment(origin, destination, traced);
    let apex_idx = apex_rel + 1;
    let mut key_indices = Vec::with_capacity(8);
    if max_dev > 0 {
        if apex_rel >= 3 {
            let (pre_rel, pre_dev) =
                furthest_point_from_segment(origin, traced[apex_rel], &traced[..apex_rel]);
            if pre_dev > 65_536 {
                key_indices.push(pre_rel + 1);
            }
        }
        key_indices.push(apex_idx);
        if apex_rel + 3 < traced.len() {
            let tail = &traced[apex_rel + 1..];
            let (post_rel, post_dev) =
                furthest_point_from_segment(traced[apex_rel], destination, tail);
            if post_dev > 65_536 {
                key_indices.push(apex_idx + 1 + post_rel);
            }
        }
    } else {
        key_indices.push(1 + traced.len() / 2);
    }

    let last_idx = anchored.len() - 1;
    let subdivide_leg = |pathing: &mut PathingEngine,
                         lo_idx: usize,
                         hi_idx: usize,
                         out_indices: &mut Vec<usize>,
                         stack: &mut Vec<(usize, usize)>| {
        if hi_idx <= lo_idx + 1
            || segment_chord_allowed(
                pathing,
                domain,
                team,
                policy,
                over_cliff,
                step_unit,
                anchored[lo_idx],
                anchored[hi_idx],
            )
        {
            return;
        }
        stack.clear();
        stack.push((lo_idx, hi_idx));
        while let Some((lo, hi)) = stack.pop() {
            if hi <= lo + 1 {
                continue;
            }
            if segment_chord_allowed(
                pathing,
                domain,
                team,
                policy,
                over_cliff,
                step_unit,
                anchored[lo],
                anchored[hi],
            ) {
                continue;
            }
            let mid = usize::midpoint(lo, hi);
            // Push right half first so left half is processed first (preserving waypoint order).
            stack.push((mid, hi));
            stack.push((lo, mid));
            out_indices.push(mid);
        }
        out_indices.sort_unstable();
        out_indices.dedup();
    };

    let mut refined_indices = Vec::with_capacity(key_indices.len() + 8);
    let mut prev_idx: usize = 0;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for idx in key_indices {
        subdivide_leg(pathing, prev_idx, idx, &mut refined_indices, &mut stack);
        refined_indices.push(idx);
        prev_idx = idx;
    }

    // Verify passability and threat ceiling of the final leg to `destination` (or `anchored[last_idx]`).
    let final_target = if reached_goal {
        destination
    } else {
        anchored[last_idx]
    };
    if !segment_chord_allowed(
        pathing,
        domain,
        team,
        policy,
        over_cliff,
        step_unit,
        anchored[prev_idx],
        final_target,
    ) {
        subdivide_leg(
            pathing,
            prev_idx,
            last_idx,
            &mut refined_indices,
            &mut stack,
        );
        if last_idx > prev_idx {
            refined_indices.push(last_idx);
        }
    } else if !reached_goal && last_idx > prev_idx {
        refined_indices.push(last_idx);
    }

    let mut out = Vec::with_capacity(refined_indices.len() + 1);
    for idx in refined_indices {
        if idx > 0
            && let Some(&pt) = anchored.get(idx)
            && out.last().copied() != Some(pt)
            && pt != destination
        {
            out.push(pt);
        }
    }
    let tail_pt = out.last().copied().unwrap_or(origin);
    if tail_pt != destination
        && (reached_goal
            || segment_tiles_passable(pathing, domain, over_cliff, step_unit, tail_pt, destination))
    {
        out.push(destination);
    }
    out
}

/// Returns `(index, perpendicular_distance_raw)` for the point in `pts` farthest from segment `a -> b`.
fn furthest_point_from_segment(a: Vec2Fx, b: Vec2Fx, pts: &[Vec2Fx]) -> (usize, u64) {
    let abx = i128::from(b.x.to_raw()) - i128::from(a.x.to_raw());
    let aby = i128::from(b.y.to_raw()) - i128::from(a.y.to_raw());
    let ab_len = u64::try_from((abx * abx + aby * aby).unsigned_abs().isqrt()).unwrap_or(1);

    let mut best_idx = 0_usize;
    let mut best_dist = 0_u64;
    for (idx, &p) in pts.iter().enumerate() {
        let apx = i128::from(p.x.to_raw()) - i128::from(a.x.to_raw());
        let apy = i128::from(p.y.to_raw()) - i128::from(a.y.to_raw());
        let cross = (abx * apy - aby * apx).unsigned_abs();
        let dist = if ab_len > 0 {
            u64::try_from(cross / u128::from(ab_len)).unwrap_or(u64::MAX)
        } else {
            u64::try_from((apx * apx + apy * apy).unsigned_abs().isqrt()).unwrap_or(0)
        };
        if dist > best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    (best_idx, best_dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_sim::{MapData, ThreatSource};
    use rw_types::PlayerId;

    #[test]
    fn p3ah006_queued_move_reports_no_refinement_dispatched() {
        let map = MapData::flat_industrial(48, 48);
        let mut pathing = PathingEngine::new(&map);
        pathing.update_danger_map(
            TeamId(0),
            &[ThreatSource {
                pos: TilePos::new(24, 24),
                radius_tiles: 7,
                ground_dps: 80,
                air_dps: 80,
                naval_dps: 80,
            }],
            &[],
        );

        let advisor = SmartPathAdvisor::new(true);
        let dispatch = advisor.submit_move_order_ext_with_speed(
            MoveOrderRequest {
                tick: Tick(10),
                team: TeamId(0),
                player: PlayerId(0),
                squad_id: SquadId(1),
                order_id: OrderId(7),
                units: vec![UnitId::new(1, 0)],
                origin: Vec2Fx::from_ints(8, 24),
                destination: Vec2Fx::from_ints(40, 24),
                tile_size: Fixed::ONE,
                composition: SquadComposition::default(),
                double_click: false,
                force_direct: false,
                queued: true,
            },
            &mut pathing,
            None,
            48,
            48,
            SquadTacticalContext::default(),
            false,
            None,
        );

        assert!(
            !dispatch.refinement_dispatched,
            "P3AH-006: queued move must report refinement_dispatched == false"
        );
        assert!(
            advisor.poll_refinements().is_empty(),
            "P3AH-006: queued move must not enqueue a PathRefinement"
        );
        match dispatch.move_cmd {
            SimCommand::MoveSquad { policy, queued, .. } => {
                assert!(queued);
                assert_eq!(policy, RoutePolicy::SafeFlank);
            }
            other => panic!("expected MoveSquad, got {other:?}"),
        }
    }
}
