//! Deterministic per-tick simulation events emitted by [`crate::SimWorld::step`].

use rw_types::{
    AbilityId, Fixed, PingKind, PlayerId, ProjectileId, ProjectileKind, TeamId, Tick, UnitId,
    UnitTypeId, Vec2Fx, WeaponId,
};

use crate::snapshot::VisualEffectSnapshot;

/// Event emitted when a unit or structure enters the simulation world.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnitSpawnedEvent {
    /// Newly spawned unit handle.
    pub unit: UnitId,
    /// Prototype ID.
    pub unit_type: UnitTypeId,
    /// Owning team.
    pub team: TeamId,
    /// Spawn position.
    pub pos: Vec2Fx,
    /// `true` if spawned as an incomplete construction site.
    pub under_construction: bool,
}

/// Event emitted when a unit or structure is destroyed.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnitDeathEvent {
    /// Destroyed unit handle.
    pub unit: UnitId,
    /// Prototype ID.
    pub unit_type: UnitTypeId,
    /// Owning team.
    pub team: TeamId,
    /// Position at time of death.
    pub pos: Vec2Fx,
    /// Optional attacking unit handle.
    pub killer: Option<UnitId>,
    /// Optional attacking team resolved at death time (survives mutual kills and destroyed launchers).
    pub killer_team: Option<TeamId>,
    /// `true` if the destroyed unit was stealth-cloaked (`is_stealth`) at time of death.
    pub actor_stealth: bool,
}

/// Event emitted when damage is applied to a unit.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DamageEvent {
    /// Damaged unit handle.
    pub target: UnitId,
    /// Optional attacking unit handle.
    pub attacker: Option<UnitId>,
    /// Optional weapon prototype ID that dealt this damage.
    pub weapon: Option<WeaponId>,
    /// Damage absorbed by energy shields.
    pub shield_damage: i32,
    /// Damage applied to hull HP.
    pub hull_damage: i32,
}

/// Event emitted when a weapon turret discharges.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeaponFiredEvent {
    /// Firing unit handle.
    pub shooter: UnitId,
    /// Owning team of the firing unit.
    pub actor_team: TeamId,
    /// `true` if the firing unit was stealth-cloaked (`is_stealth`) when firing.
    pub actor_stealth: bool,
    /// Fired weapon prototype.
    pub weapon: WeaponId,
    /// Projectile kind.
    pub kind: ProjectileKind,
    /// Muzzle world position.
    pub origin: Vec2Fx,
    /// Body world position of the firing unit (`V05` cloaked audio detection anchor).
    pub shooter_pos: Vec2Fx,
    /// Optional targeted unit handle.
    pub target_unit: Option<UnitId>,
    /// Target world position.
    pub target_pos: Vec2Fx,
    /// Spawned projectile handle (if not hitscan/beam).
    pub projectile: Option<ProjectileId>,
}

/// Event emitted when a Laser Defense tower or Anti-Nuke intercepts an incoming projectile.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InterceptEvent {
    /// Intercepting unit handle.
    pub interceptor: UnitId,
    /// Intercepted projectile handle.
    pub projectile: ProjectileId,
    /// Kind of projectile neutralized (`Ballistic`, `Homing`, or `Nuke`).
    pub projectile_kind: ProjectileKind,
    /// World-space interception coordinate.
    pub pos: Vec2Fx,
}

/// Event emitted when a strategic nuclear warhead detonates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NukeDetonationEvent {
    /// Launching team.
    pub team: TeamId,
    /// Ground-zero world position.
    pub pos: Vec2Fx,
    /// Blast radius.
    pub blast_radius: Fixed,
    /// Core blast damage.
    pub core_damage: i32,
}

/// Event emitted when a unit activates an ability.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbilityUsedEvent {
    /// Casting unit handle.
    pub caster: UnitId,
    /// Owning team of the casting unit (resolved at cast time; survives same-tick death).
    pub caster_team: TeamId,
    /// Activated ability ID.
    pub ability: AbilityId,
    /// Effect and effective parameters frozen at cast time.
    pub parameters: rw_types::AbilityParameters,
    /// Optional world target.
    pub target_point: Option<Vec2Fx>,
    /// Optional target unit.
    pub target_unit: Option<UnitId>,
}

/// Event emitted when a factory finishes producing a unit or a structure finishes building/upgrading.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProductionCompletedEvent {
    /// Producer or completed structure handle.
    pub producer: UnitId,
    /// Actual factory or completing worker handle for script hooks (`RC1592`).
    pub builder: Option<UnitId>,
    /// World position of the completed unit/structure at completion time (`RC1593`).
    pub pos: Vec2Fx,
    /// Resulting unit handle.
    pub unit: UnitId,
    /// Prototype ID produced or completed.
    pub unit_type: UnitTypeId,
    /// Owning team.
    pub team: TeamId,
    /// `true` only for in-place structure/unit upgrades; `false` for newly built structures and produced units.
    pub is_upgrade: bool,
}

/// Informational notification generated by simulation rules or mod hooks.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimNotification {
    /// Optional recipient team (`None` = broadcast to all).
    pub team: Option<TeamId>,
    /// Short notification banner title (e.g. `"STRATEGIC WARNING"`).
    pub title: String,
    /// Human-readable notification text.
    pub message: String,
    /// Notification severity (`0=info`, `1=warning`, `2=alert`, `3=critical`).
    pub severity: u8,
}

/// Synchronized tactical team ping event emitted by `PlayerCommand::TeamPing`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TeamPingEvent {
    /// Team that receives this ping.
    pub team: TeamId,
    /// Issuing player slot.
    pub player: PlayerId,
    /// World-space ping coordinate.
    pub point: Vec2Fx,
    /// Tactical ping category.
    pub kind: PingKind,
}

/// Event emitted when a unit or structure changes owning team (capture or sandbox transfer).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnitCapturedEvent {
    /// Captured / transferred unit handle.
    pub unit: UnitId,
    /// Previous owning team.
    pub previous_team: TeamId,
    /// New owning team.
    pub new_team: TeamId,
    /// World position of the unit at the time of transfer.
    pub pos: Vec2Fx,
}

/// Categorized gross credit earning source emitted at the point of deposit.
///
/// Refunds from cancelled queues, cancelled blueprints/upgrades, sales, and reverts are
/// intentionally excluded so player/team `total_credits_earned` is invariant to spending order.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CreditEarningKind {
    /// Periodic passive income from command centers, extractors, fabricators, and modules.
    PassiveIncome,
    /// Salvaged credits extracted from a battlefield wreck.
    WreckReclaim,
    /// Credits mined from a neutral resource deposit.
    MiningDeposit,
    /// Credits recovered from reclaiming a structure or unit.
    StructureReclaim,
    /// Credits granted by a scenario/game-mode script mutation.
    ScriptGrant,
    /// Credits granted via a sandbox command.
    SandboxGrant,
}

/// Deterministic gross credit earning event emitted at the authoritative transaction source.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CreditEarnedEvent {
    /// Player wallet credited with this earning.
    pub player: PlayerId,
    /// Owning team of `player` at the time of deposit.
    pub team: TeamId,
    /// Whole positive credits added to the player's visible balance.
    pub amount: i32,
    /// Categorized source of this earning.
    pub kind: CreditEarningKind,
}

/// Complete ordered log of deterministic events generated during a single `60 Hz` tick.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TickEvents {
    /// Tick on which these events occurred.
    pub tick: Tick,
    /// Units spawned during this tick.
    pub spawned: Vec<UnitSpawnedEvent>,
    /// Units destroyed during this tick.
    pub deaths: Vec<UnitDeathEvent>,
    /// Units or structures whose owning team changed during this tick.
    pub captures: Vec<UnitCapturedEvent>,
    /// Damage instances applied during this tick.
    pub damages: Vec<DamageEvent>,
    /// Weapons fired during this tick.
    pub shots: Vec<WeaponFiredEvent>,
    /// Projectiles intercepted by Laser Defense or Anti-Nuke during this tick.
    pub intercepts: Vec<InterceptEvent>,
    /// Strategic nuclear detonations during this tick.
    pub nuke_detonations: Vec<NukeDetonationEvent>,
    /// Activated abilities during this tick.
    pub abilities: Vec<AbilityUsedEvent>,
    /// Completed factory productions or construction upgrades during this tick.
    pub production_completed: Vec<ProductionCompletedEvent>,
    /// Categorized gross credit earnings deposited during this tick (excludes refunds).
    pub credit_earnings: Vec<CreditEarnedEvent>,
    /// Notifications emitted during this tick.
    pub notifications: Vec<SimNotification>,
    /// Tactical team pings emitted during this tick.
    pub pings: Vec<TeamPingEvent>,
    /// Short-lived deterministic visual effects newly emitted during this tick.
    pub visual_effects: Vec<VisualEffectSnapshot>,
    /// Foot contacts available for local dust and splash effects.
    pub landings: Vec<crate::limbs::Landing>,
}

impl TickEvents {
    /// Creates an empty event log tagged with `tick`.
    #[must_use]
    pub const fn new(tick: Tick) -> Self {
        Self {
            tick,
            spawned: Vec::new(),
            deaths: Vec::new(),
            captures: Vec::new(),
            damages: Vec::new(),
            shots: Vec::new(),
            intercepts: Vec::new(),
            nuke_detonations: Vec::new(),
            abilities: Vec::new(),
            production_completed: Vec::new(),
            credit_earnings: Vec::new(),
            notifications: Vec::new(),
            pings: Vec::new(),
            visual_effects: Vec::new(),
            landings: Vec::new(),
        }
    }
}
