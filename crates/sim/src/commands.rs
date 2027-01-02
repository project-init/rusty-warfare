//! Extended deterministic simulation commands (player orders, upgrades, AI directives, sandbox).

use rw_types::{
    Fixed, Formation, OrderId, PingKind, PlayerCommand, PlayerId, RoutePolicy, SquadId,
    StampedCommand, TeamId, UnitId, UnitTypeId, Vec2Fx,
};

pub use rw_types::{AiDirective, ModularSlotAction, RallyMode};

/// Deterministic command accepted directly by [`crate::SimWorld::step`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SimCommand {
    /// Standard lockstep player command from `rw_types`.
    Player {
        /// Issuing player slot.
        player: PlayerId,
        /// Command payload.
        command: PlayerCommand,
    },
    /// Coordinated squad movement with explicit formation offsets and routing policy.
    MoveSquad {
        /// Issuing team.
        team: TeamId,
        /// Order identifier (bindable by [`Self::RefineRoute`]).
        order_id: OrderId,
        /// Optional squad identifier.
        squad_id: Option<SquadId>,
        /// Target unit handles.
        units: Vec<UnitId>,
        /// World-space destination.
        destination: Vec2Fx,
        /// Tactical routing policy.
        policy: RoutePolicy,
        /// Squad formation geometry.
        formation: Formation,
        /// Append to existing waypoint queue when `true`.
        queued: bool,
    },
    /// Smooth velocity-preserving mid-flight route refinement bound to `order_id`.
    RefineRoute {
        /// Issuing team.
        team: TeamId,
        /// Active order identifier being refined.
        order_id: OrderId,
        /// Specific units to refine (empty = all live team units executing `order_id`).
        units: Vec<UnitId>,
        /// Refined waypoints (intermediate + terminal).
        waypoints: Vec<Vec2Fx>,
        /// Refined routing policy (e.g. `RoutePolicy::SafeFlank`).
        policy: RoutePolicy,
    },
    /// Begin upgrading a completed structure into `target_type` (e.g., Extractor T1 -> T2 -> T3).
    UpgradeStructure {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
        /// Target upgraded prototype ID.
        target_type: UnitTypeId,
    },
    /// Revert a branched structure (e.g., Reinforced/Overclocked Extractor -> T3) with refund.
    RevertStructure {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Sell a friendly structure immediately for its configured refund percentage.
    SellStructure {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Cancel an in-progress structure upgrade and refund 100% of its upfront cost.
    CancelUpgrade {
        /// Owning team.
        team: TeamId,
        /// Structure handle.
        structure: UnitId,
    },
    /// Cancel an incomplete structure under construction and refund its upfront cost.
    CancelConstruction {
        /// Owning team.
        team: TeamId,
        /// Incomplete structure handle.
        structure: UnitId,
    },
    /// Order builders to repair a friendly unit, optionally Shift-queued behind active orders.
    RepairQueued {
        /// Owning team.
        team: TeamId,
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// Target friendly unit handle.
        target: UnitId,
        /// Append to existing waypoint/order queue when `true`.
        queued: bool,
    },
    /// Order builders to reclaim wrecks/structures at `point`, optionally Shift-queued.
    ReclaimQueued {
        /// Owning team.
        team: TeamId,
        /// Builder unit handles.
        builders: Vec<UnitId>,
        /// World-space target coordinate.
        point: Vec2Fx,
        /// Append to existing waypoint/order queue when `true`.
        queued: bool,
    },
    /// Configure a factory rally point with an explicit [`RallyMode`].
    SetRallyMode {
        /// Owning team.
        team: TeamId,
        /// Factory handle.
        factory: UnitId,
        /// World-space rally point.
        destination: Vec2Fx,
        /// Rally behavior mode (`Move`, `AttackMove`, `Patrol`).
        mode: RallyMode,
    },
    /// Configure an entity-targeted factory rally (newly produced units Guard or Board `target`).
    SetRallyTarget {
        /// Owning team.
        team: TeamId,
        /// Factory handle.
        factory: UnitId,
        /// Friendly target entity handle.
        target: UnitId,
    },
    /// Broadcast a synchronized tactical team ping at `point`.
    TeamPing {
        /// Issuing team.
        team: TeamId,
        /// Issuing player slot.
        player: PlayerId,
        /// World-space ping location.
        point: Vec2Fx,
        /// Ping category.
        kind: PingKind,
    },
    /// Order units to guard a friendly target, optionally Shift-queued behind active orders.
    GuardQueued {
        /// Owning team.
        team: TeamId,
        /// Escorting unit handles.
        units: Vec<UnitId>,
        /// Guarded friendly handle.
        target: UnitId,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Order passengers to board a transport, optionally Shift-queued behind active orders.
    LoadTransportQueued {
        /// Owning team.
        team: TeamId,
        /// Transport unit handle.
        transport: UnitId,
        /// Passenger unit handles.
        passengers: Vec<UnitId>,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Order a transport to unload at `destination`, optionally Shift-queued behind active orders.
    UnloadTransportQueued {
        /// Owning team.
        team: TeamId,
        /// Transport unit handle.
        transport: UnitId,
        /// Drop-zone world coordinate.
        destination: Vec2Fx,
        /// Append behind existing orders when `true`.
        queued: bool,
    },
    /// Enqueue nuclear warhead construction in a Nuke Silo.
    QueueNukeMissile {
        /// Owning team.
        team: TeamId,
        /// Nuke silo handle.
        silo: UnitId,
        /// Number of warheads to enqueue.
        count: u16,
    },
    /// Enqueue anti-nuke interceptor construction in an Anti-Nuke launcher.
    QueueAntiNuke {
        /// Owning team.
        team: TeamId,
        /// Anti-nuke launcher handle.
        launcher: UnitId,
        /// Number of interceptors to enqueue.
        count: u16,
    },
    /// Toggle submarine submerged / surfaced state.
    SetSubmerged {
        /// Owning team.
        team: TeamId,
        /// Target submarine handles.
        units: Vec<UnitId>,
        /// `true` to submerge, `false` to surface.
        submerged: bool,
    },
    /// Update stored strategic AI directive for `team`.
    AiDirectiveUpdate {
        /// Target team.
        team: TeamId,
        /// Updated directive state.
        directive: AiDirective,
    },
    /// Sandbox: instantaneously spawn `count` units of `unit_type` for `team`.
    SandboxSpawnUnit {
        /// Owning team.
        team: TeamId,
        /// Optional owning player slot (`None` falls back to team's default owner).
        owner: Option<PlayerId>,
        /// Prototype ID to spawn.
        unit_type: UnitTypeId,
        /// World-space spawn position.
        pos: Vec2Fx,
        /// Number of copies to spawn (`>= 1`).
        count: u16,
    },
    /// Sandbox: destroy a unit immediately.
    SandboxDestroyUnit {
        /// Target unit handle.
        unit: UnitId,
    },
    /// Sandbox: add or subtract credits for `team`.
    SandboxGrantCredits {
        /// Target team.
        team: TeamId,
        /// Signed credit delta.
        delta: i32,
    },
    /// Sandbox: transfer ownership of a unit to `new_team`.
    SandboxSetTeam {
        /// Target unit handle.
        unit: UnitId,
        /// Destination team.
        new_team: TeamId,
    },
    /// Sandbox: toggle full map fog reveal for `team`.
    SandboxRevealFog {
        /// Target team.
        team: TeamId,
        /// `true` to disable shroud/fog for `team`.
        enabled: bool,
    },
    /// Sandbox: directly override HP and optional shield on a unit.
    SandboxSetHealth {
        /// Target unit handle.
        unit: UnitId,
        /// New hit points (clamped to `[1, max_hp]`).
        hp: i32,
        /// Optional new shield value (clamped to `[0, max_shield]`).
        shield: Option<i32>,
    },
    /// Sandbox: instantly finish construction or upgrade on a structure.
    SandboxCompleteConstruction {
        /// Structure handle.
        unit: UnitId,
    },
    /// Sandbox: immediately stock stored nuclear warheads or anti-nuke interceptors.
    SandboxStockpileOrdnance {
        /// Silo or anti-nuke handle.
        unit: UnitId,
        /// Number of warheads/interceptors to add (clamped to max capacity).
        count: u16,
    },
    /// Install, upgrade, or reclaim a specific Modular Spider mounting slot (`0..6`).
    ModularSlotAction {
        /// Owning team.
        team: TeamId,
        /// Modular Spider handle.
        spider: UnitId,
        /// Target mounting slot index (`0..6`).
        slot_index: u8,
        /// Slot installation, upgrade, or reclaim operation.
        action: ModularSlotAction,
    },
    /// Sandbox: kill all units within `radius` of `pos` (triggering normal death effects/nukes).
    SandboxKillAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
    },
    /// Sandbox: silently delete all units within `radius` of `pos` without death explosions or wrecks.
    SandboxDeleteAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
    },
    /// Sandbox: clone the unit nearest `pos` `count` times for the same team.
    SandboxCloneAt {
        /// Search coordinate.
        pos: Vec2Fx,
        /// Number of copies to create (`>= 1`).
        count: u16,
    },
    /// Sandbox: instantly complete construction, upgrades, and production queues near `pos`.
    SandboxFinishQueueAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
    },
    /// Sandbox: immediately drop a nuclear detonation at `pos` attributed to `team`.
    SandboxDropNuke {
        /// World-space detonation coordinate.
        pos: Vec2Fx,
        /// Attributing team (receives impact fog reveal).
        team: TeamId,
    },
    /// Sandbox: toggle god-mode invincibility for `team` (`None` = all teams).
    SandboxSetInvincible {
        /// Target team, or `None` to apply to every team.
        team: Option<TeamId>,
        /// `true` to make units immune to damage.
        enabled: bool,
    },
    /// Sandbox: freeze AI actions for `team` (`None` = all teams) for `ticks` (`0` = unfreeze, `u32::MAX` = indefinite).
    SandboxSetFreezeAi {
        /// Target team, or `None` to apply to every team.
        team: Option<TeamId>,
        /// Duration in `60 Hz` ticks (`0` = unfreeze, `u32::MAX` = indefinite freeze).
        ticks: u32,
    },
    /// Sandbox: transfer all units within `radius` of `pos` to `new_team`.
    SandboxSetUnitTeamAt {
        /// Center world coordinate.
        pos: Vec2Fx,
        /// Effect radius in tiles.
        radius: Fixed,
        /// Destination team.
        new_team: TeamId,
    },
    /// Apply the stock editor brush to a world point.
    SandboxBrush {
        /// Brush center.
        pos: Vec2Fx,
        /// Selected operation.
        tool: rw_types::SandboxBrush,
    },
    /// Cycle one player's alliance without changing ownership.
    SandboxCycleAlliance {
        /// Selected player.
        player: PlayerId,
    },
}

impl From<StampedCommand> for SimCommand {
    fn from(stamped: StampedCommand) -> Self {
        Self::Player {
            player: stamped.player,
            command: stamped.command,
        }
    }
}
