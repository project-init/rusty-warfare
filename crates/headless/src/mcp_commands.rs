//! Ergonomic RTS command shorthand parsing, rich JSON Schema generation, pre-execution
//! validation diagnostics, and `SimCommand -> ReplayCommand` conversion for `rw-headless`.

use std::collections::{BTreeMap, BTreeSet};

mod admission;
mod schema;
pub(crate) use admission::{Admission, active_player_team, can_control};

use rw_net::replay::ReplayCommand;
use rw_sim::fog::{FogState, UnitVisibility};
use rw_sim::{
    MAX_PRODUCTION_QUEUE, MapData, ModularSlotAction, ModularSlotKind, RallyMode, SimCommand,
    SimWorld, UnitOrder, UnitRole, UnitState, can_place_structure_terrain,
};
use rw_types::{
    AbilityId, AbilityProto, BakedRegistry, Fixed, Formation, MoveDomain, OrderId, PingKind,
    PlayerCommand, PlayerId, RoutePolicy, StampedCommand, Stance, TeamId, TerrainKind, Tick,
    TilePos, UnitId, UnitTypeId, Vec2Fx,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Maximum units permitted in a single `sandbox_spawn_unit` MCP command (prevents unit-flood denial of service).
pub const MAX_SANDBOX_SPAWN_COUNT: u16 = 256;

/// Maximum number of waypoints accepted by a single `refine_route` shorthand command.
const MAX_REFINE_ROUTE_WAYPOINTS: usize = 64;

/// All supported shorthand `"type"` strings accepted by `issue_commands` (`62` total, covering
/// every [`PlayerCommand`], `modular_slot_action`, and every sandbox [`SimCommand`]).
pub const SHORTHAND_COMMAND_TYPES: [&str; 62] = [
    "move",
    "attack_move",
    "move_squad",
    "refine_route",
    "attack_target",
    "attack_attachment",
    "blink_from_slot",
    "patrol",
    "guard",
    "guard_queued",
    "stop",
    "build_structure",
    "queue_unit",
    "cancel_queue",
    "cancel_work_action",
    "set_rally",
    "set_rally_mode",
    "set_rally_target",
    "upgrade_structure",
    "revert_structure",
    "sell_structure",
    "cancel_upgrade",
    "cancel_construction",
    "repair",
    "reclaim",
    "reclaim_target",
    "load_transport",
    "load_transport_queued",
    "pickup_passenger",
    "unload_transport",
    "unload_transport_queued",
    "unload_transport_now",
    "cancel_unload_transport",
    "use_ability",
    "queue_nuke",
    "launch_nuke",
    "queue_anti_nuke",
    "set_formation",
    "set_stance",
    "set_submerged",
    "set_share_opt_out",
    "team_ping",
    "surrender",
    "modular_slot_action",
    "sandbox_spawn_unit",
    "sandbox_grant_credits",
    "sandbox_destroy_unit",
    "sandbox_complete_construction",
    "sandbox_set_team",
    "sandbox_reveal_fog",
    "sandbox_set_health",
    "sandbox_stockpile_ordnance",
    "sandbox_kill_at",
    "sandbox_delete_at",
    "sandbox_clone_at",
    "sandbox_finish_queue_at",
    "sandbox_drop_nuke",
    "sandbox_set_invincible",
    "sandbox_set_freeze_ai",
    "sandbox_set_unit_team_at",
    "sandbox_brush",
    "sandbox_cycle_alliance",
];

/// Command queued for deterministic execution inside [`crate::McpServer`].
///
/// Wraps either a `.rwr`-recordable [`ReplayCommand`] or a direct [`SimCommand`] for
/// Modular Spider slot actions and extended Wave 15 Sandbox tools.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HeadlessCommand {
    /// Standard `.rwr`-recordable player, AI, or sandbox command.
    Replay(ReplayCommand),
    /// Direct simulation command (`ModularSlotAction` or extended Wave 15 `Sandbox*` tool).
    Direct(SimCommand),
}

impl HeadlessCommand {
    /// Selections are ordered sets. Normalize new orders before both execution
    /// and recording, leaving historical frames untouched during playback.
    /// Returns false for a command with an empty selection.
    pub(crate) fn normalize_selection(&mut self) -> bool {
        let selection = match self {
            Self::Replay(
                ReplayCommand::Stamped(StampedCommand { command, .. })
                | ReplayCommand::EnqueuePending(StampedCommand { command, .. }),
            )
            | Self::Direct(SimCommand::Player { command, .. }) => match command {
                PlayerCommand::Move { units, .. }
                | PlayerCommand::AttackMove { units, .. }
                | PlayerCommand::Patrol { units, .. }
                | PlayerCommand::Stop { units }
                | PlayerCommand::AttackAttachment { units, .. }
                | PlayerCommand::AttackTarget { units, .. }
                | PlayerCommand::Guard { units, .. }
                | PlayerCommand::GuardQueued { units, .. }
                | PlayerCommand::SetFormation { units, .. }
                | PlayerCommand::SetStance { units, .. }
                | PlayerCommand::UseAbility { units, .. }
                | PlayerCommand::RefineRoute { units, .. }
                | PlayerCommand::MoveSquad { units, .. }
                | PlayerCommand::DesktopMove { units, .. }
                | PlayerCommand::SetSubmerged { units, .. }
                | PlayerCommand::BuildStructure {
                    builders: units, ..
                }
                | PlayerCommand::Repair {
                    builders: units, ..
                }
                | PlayerCommand::RepairQueued {
                    builders: units, ..
                }
                | PlayerCommand::Reclaim {
                    builders: units, ..
                }
                | PlayerCommand::ReclaimQueued {
                    builders: units, ..
                }
                | PlayerCommand::ReclaimTarget {
                    builders: units, ..
                }
                | PlayerCommand::LoadTransport {
                    passengers: units, ..
                }
                | PlayerCommand::LoadTransportQueued {
                    passengers: units, ..
                }
                | PlayerCommand::PickupPassenger {
                    transports: units, ..
                }
                | PlayerCommand::UnloadTransportNow { transports: units }
                | PlayerCommand::CancelUnloadTransport { transports: units } => units,
                _ => return true,
            },
            Self::Replay(
                ReplayCommand::MoveSquad { units, .. }
                | ReplayCommand::RefineRoute { units, .. }
                | ReplayCommand::SetSubmerged { units, .. },
            )
            | Self::Direct(
                SimCommand::MoveSquad { units, .. }
                | SimCommand::RefineRoute { units, .. }
                | SimCommand::SetSubmerged { units, .. },
            ) => units,
            _ => return true,
        };
        let mut seen = BTreeSet::new();
        selection.retain(|id| seen.insert(*id));
        !selection.is_empty()
    }

    /// Converts this headless command into an executable [`SimCommand`].
    #[must_use]
    pub fn to_sim_command(&self) -> SimCommand {
        match self {
            Self::Replay(rc) => rc.to_sim_command(),
            Self::Direct(sc) => sc.clone(),
        }
    }

    /// Returns the underlying `.rwr`-recordable [`ReplayCommand`] when representable.
    #[must_use]
    pub const fn as_replay_command(&self) -> Option<&ReplayCommand> {
        match self {
            Self::Replay(rc) => Some(rc),
            Self::Direct(_) => None,
        }
    }

    /// Returns `true` if this command can spawn new live units when executed.
    #[must_use]
    pub const fn may_spawn_units(&self) -> bool {
        matches!(
            self,
            Self::Replay(
                ReplayCommand::SandboxSpawnUnit { .. }
                    | ReplayCommand::SandboxSpawnUnitOwned { .. }
                    | ReplayCommand::SandboxBrush {
                        tool: rw_types::SandboxBrush::Clone | rw_types::SandboxBrush::FinishQueue,
                        ..
                    }
                    | ReplayCommand::SandboxCloneAt { .. }
                    | ReplayCommand::SandboxFinishQueueAt { .. }
            ) | Self::Direct(
                SimCommand::SandboxSpawnUnit { .. }
                    | SimCommand::SandboxBrush {
                        tool: rw_types::SandboxBrush::Clone | rw_types::SandboxBrush::FinishQueue,
                        ..
                    }
                    | SimCommand::SandboxCloneAt { .. }
                    | SimCommand::SandboxFinishQueueAt { .. }
            )
        )
    }

    /// Returns `true` if this command is a privileged Sandbox cheat/editor command.
    #[must_use]
    pub const fn is_sandbox_command(&self) -> bool {
        match self {
            Self::Replay(rc) => rc.is_sandbox_command(),
            Self::Direct(sc) => matches!(
                sc,
                SimCommand::SandboxSpawnUnit { .. }
                    | SimCommand::SandboxGrantCredits { .. }
                    | SimCommand::SandboxCompleteConstruction { .. }
                    | SimCommand::SandboxDestroyUnit { .. }
                    | SimCommand::SandboxSetTeam { .. }
                    | SimCommand::SandboxRevealFog { .. }
                    | SimCommand::SandboxSetHealth { .. }
                    | SimCommand::SandboxStockpileOrdnance { .. }
                    | SimCommand::SandboxKillAt { .. }
                    | SimCommand::SandboxDeleteAt { .. }
                    | SimCommand::SandboxCloneAt { .. }
                    | SimCommand::SandboxFinishQueueAt { .. }
                    | SimCommand::SandboxDropNuke { .. }
                    | SimCommand::SandboxSetInvincible { .. }
                    | SimCommand::SandboxSetFreezeAi { .. }
                    | SimCommand::SandboxBrush { .. }
                    | SimCommand::SandboxCycleAlliance { .. }
                    | SimCommand::SandboxSetUnitTeamAt { .. }
            ),
        }
    }
}

/// Returns the canonical lowercase `snake_case` slug for a [`ModularSlotKind`].
#[must_use]
pub const fn modular_slot_kind_slug(kind: ModularSlotKind) -> &'static str {
    match kind {
        ModularSlotKind::Empty => "empty",
        ModularSlotKind::SmallGun => "small_gun",
        ModularSlotKind::SmallGunT2 => "small_gun_t2",
        ModularSlotKind::GunTurret => "gun_turret",
        ModularSlotKind::GunTurretT2 => "gun_turret_t2",
        ModularSlotKind::Artillery => "artillery",
        ModularSlotKind::Lightning => "lightning",
        ModularSlotKind::AaTurret => "aa_turret",
        ModularSlotKind::AaTurretT2 => "aa_turret_t2",
        ModularSlotKind::AaFlak => "aa_flak",
        ModularSlotKind::Fabricator => "fabricator",
        ModularSlotKind::FabricatorT2 => "fabricator_t2",
        ModularSlotKind::ShieldGen => "shield_gen",
        ModularSlotKind::LaserDefense => "laser_defense",
        ModularSlotKind::AntiNuke => "anti_nuke",
        ModularSlotKind::Speed => "speed",
        ModularSlotKind::Blink => "blink",
    }
}

/// Returns the human-readable shorthand type label for a parsed [`HeadlessCommand`].
#[must_use]
pub const fn headless_command_label(cmd: &HeadlessCommand) -> &'static str {
    match cmd {
        HeadlessCommand::Replay(rc) => replay_command_label(rc),
        HeadlessCommand::Direct(sc) => sim_command_label(sc),
    }
}

const fn sim_command_label(cmd: &SimCommand) -> &'static str {
    match cmd {
        SimCommand::Player { command, .. } => player_command_label(command),
        SimCommand::MoveSquad { .. } => "move_squad",
        SimCommand::RefineRoute { .. } => "refine_route",
        SimCommand::UpgradeStructure { .. } => "upgrade_structure",
        SimCommand::RevertStructure { .. } => "revert_structure",
        SimCommand::SellStructure { .. } => "sell_structure",
        SimCommand::CancelUpgrade { .. } => "cancel_upgrade",
        SimCommand::CancelConstruction { .. } => "cancel_construction",
        SimCommand::RepairQueued { .. } => "repair",
        SimCommand::ReclaimQueued { .. } => "reclaim",
        SimCommand::SetRallyMode { .. } => "set_rally_mode",
        SimCommand::SetRallyTarget { .. } => "set_rally_target",
        SimCommand::TeamPing { .. } => "team_ping",
        SimCommand::GuardQueued { .. } => "guard_queued",
        SimCommand::LoadTransportQueued { .. } => "load_transport_queued",
        SimCommand::UnloadTransportQueued { .. } => "unload_transport_queued",
        SimCommand::QueueNukeMissile { .. } => "queue_nuke",
        SimCommand::QueueAntiNuke { .. } => "queue_anti_nuke",
        SimCommand::SetSubmerged { .. } => "set_submerged",
        SimCommand::AiDirectiveUpdate { .. } => "ai_directive_update",
        SimCommand::SandboxSpawnUnit { .. } => "sandbox_spawn_unit",
        SimCommand::SandboxDestroyUnit { .. } => "sandbox_destroy_unit",
        SimCommand::SandboxGrantCredits { .. } => "sandbox_grant_credits",
        SimCommand::SandboxSetTeam { .. } => "sandbox_set_team",
        SimCommand::SandboxRevealFog { .. } => "sandbox_reveal_fog",
        SimCommand::SandboxSetHealth { .. } => "sandbox_set_health",
        SimCommand::SandboxCompleteConstruction { .. } => "sandbox_complete_construction",
        SimCommand::SandboxStockpileOrdnance { .. } => "sandbox_stockpile_ordnance",
        SimCommand::ModularSlotAction { .. } => "modular_slot_action",
        SimCommand::SandboxKillAt { .. } => "sandbox_kill_at",
        SimCommand::SandboxDeleteAt { .. } => "sandbox_delete_at",
        SimCommand::SandboxCloneAt { .. } => "sandbox_clone_at",
        SimCommand::SandboxFinishQueueAt { .. } => "sandbox_finish_queue_at",
        SimCommand::SandboxDropNuke { .. } => "sandbox_drop_nuke",
        SimCommand::SandboxSetInvincible { .. } => "sandbox_set_invincible",
        SimCommand::SandboxSetFreezeAi { .. } => "sandbox_set_freeze_ai",
        SimCommand::SandboxBrush { .. } => "sandbox_brush",
        SimCommand::SandboxCycleAlliance { .. } => "sandbox_cycle_alliance",
        SimCommand::SandboxSetUnitTeamAt { .. } => "sandbox_set_unit_team_at",
    }
}

/// Structured rejection diagnostic emitted by `issue_commands` when a command cannot execute
/// against the live simulation state (e.g. insufficient credits, invalid terrain, unit cap,
/// `submerged_only`, or unknown unit handle).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CommandRejection {
    /// Stable machine-readable rejection code (e.g. `"insufficient_credits"`, `"invalid_terrain"`).
    pub code: &'static str,
    /// Human/LLM-readable explanation of why the command failed.
    pub reason: String,
}

impl CommandRejection {
    pub(crate) fn new(code: &'static str, reason: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
        }
    }
}

/// Returns the human-readable shorthand type label for a parsed [`ReplayCommand`].
#[must_use]
pub const fn replay_command_label(cmd: &ReplayCommand) -> &'static str {
    match cmd {
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
            player_command_label(&sc.command)
        }
        ReplayCommand::MoveSquad { .. } => "move_squad",
        ReplayCommand::RefineRoute { .. } => "refine_route",
        ReplayCommand::UpgradeStructure { .. } => "upgrade_structure",
        ReplayCommand::RevertStructure { .. } => "revert_structure",
        ReplayCommand::SellStructure { .. } => "sell_structure",
        ReplayCommand::CancelUpgrade { .. } => "cancel_upgrade",
        ReplayCommand::CancelConstruction { .. } => "cancel_construction",
        ReplayCommand::RepairQueued { .. } => "repair",
        ReplayCommand::ReclaimQueued { .. } => "reclaim",
        ReplayCommand::GuardQueued { .. } => "guard_queued",
        ReplayCommand::LoadTransportQueued { .. } => "load_transport_queued",
        ReplayCommand::UnloadTransportQueued { .. } => "unload_transport_queued",
        ReplayCommand::SetRallyMode { .. } => "set_rally_mode",
        ReplayCommand::SetRallyTarget { .. } => "set_rally_target",
        ReplayCommand::QueueNukeMissile { .. } => "queue_nuke",
        ReplayCommand::QueueAntiNuke { .. } => "queue_anti_nuke",
        ReplayCommand::SetSubmerged { .. } => "set_submerged",
        ReplayCommand::AiDirectiveUpdate { .. } => "ai_directive_update",
        ReplayCommand::SandboxSpawnUnit { .. } | ReplayCommand::SandboxSpawnUnitOwned { .. } => {
            "sandbox_spawn_unit"
        }
        ReplayCommand::SandboxGrantCredits { .. } => "sandbox_grant_credits",
        ReplayCommand::SandboxCompleteConstruction { .. } => "sandbox_complete_construction",
        ReplayCommand::SandboxDestroyUnit { .. } => "sandbox_destroy_unit",
        ReplayCommand::SandboxSetTeam { .. } => "sandbox_set_team",
        ReplayCommand::SandboxRevealFog { .. } => "sandbox_reveal_fog",
        ReplayCommand::SandboxSetHealth { .. } => "sandbox_set_health",
        ReplayCommand::SandboxStockpileOrdnance { .. } => "sandbox_stockpile_ordnance",
        ReplayCommand::ModularSlotAction { .. } => "modular_slot_action",
        ReplayCommand::SandboxKillAt { .. } => "sandbox_kill_at",
        ReplayCommand::SandboxDeleteAt { .. } => "sandbox_delete_at",
        ReplayCommand::SandboxCloneAt { .. } => "sandbox_clone_at",
        ReplayCommand::SandboxFinishQueueAt { .. } => "sandbox_finish_queue_at",
        ReplayCommand::SandboxDropNuke { .. } => "sandbox_drop_nuke",
        ReplayCommand::SandboxSetInvincible { .. } => "sandbox_set_invincible",
        ReplayCommand::SandboxSetFreezeAi { .. } => "sandbox_set_freeze_ai",
        ReplayCommand::SandboxBrush { .. } => "sandbox_brush",
        ReplayCommand::SandboxCycleAlliance { .. } => "sandbox_cycle_alliance",
        ReplayCommand::SandboxSetUnitTeamAt { .. } => "sandbox_set_unit_team_at",
    }
}

const fn player_command_label(cmd: &PlayerCommand) -> &'static str {
    match cmd {
        PlayerCommand::Move { .. } => "move",
        PlayerCommand::AttackMove { .. } => "attack_move",
        PlayerCommand::Patrol { .. } => "patrol",
        PlayerCommand::Stop { .. } => "stop",
        PlayerCommand::AttackTarget { .. } => "attack_target",
        PlayerCommand::AttackAttachment { .. } => "attack_attachment",
        PlayerCommand::BlinkFromSlot { .. } => "blink_from_slot",
        PlayerCommand::Guard { .. } => "guard",
        PlayerCommand::GuardQueued { .. } => "guard_queued",
        PlayerCommand::BuildStructure { .. } => "build_structure",
        PlayerCommand::QueueProduction { .. } => "queue_unit",
        PlayerCommand::CancelProduction { .. } => "cancel_queue",
        PlayerCommand::SetRally { .. } => "set_rally",
        PlayerCommand::SetRallyMode { .. } => "set_rally_mode",
        PlayerCommand::SetRallyTarget { .. } => "set_rally_target",
        PlayerCommand::SetFormation { .. } => "set_formation",
        PlayerCommand::SetStance { .. } => "set_stance",
        PlayerCommand::UseAbility { .. } => "use_ability",
        PlayerCommand::Repair { .. } | PlayerCommand::RepairQueued { .. } => "repair",
        PlayerCommand::Reclaim { .. } | PlayerCommand::ReclaimQueued { .. } => "reclaim",
        PlayerCommand::LoadTransport { .. } => "load_transport",
        PlayerCommand::LoadTransportQueued { .. } => "load_transport_queued",
        PlayerCommand::UnloadTransportNow { .. } => "unload_transport_now",
        PlayerCommand::CancelUnloadTransport { .. } => "cancel_unload_transport",
        PlayerCommand::UnloadTransport { .. } => "unload_transport",
        PlayerCommand::UnloadTransportQueued { .. } => "unload_transport_queued",
        PlayerCommand::LaunchNuke { .. } => "launch_nuke",
        PlayerCommand::RefineRoute { .. } => "refine_route",
        PlayerCommand::MoveSquad { .. } => "move_squad",
        PlayerCommand::UpgradeStructure { .. } => "upgrade_structure",
        PlayerCommand::RevertStructure { .. } => "revert_structure",
        PlayerCommand::SellStructure { .. } => "sell_structure",
        PlayerCommand::CancelUpgrade { .. } => "cancel_upgrade",
        PlayerCommand::CancelConstruction { .. } => "cancel_construction",
        PlayerCommand::QueueNukeMissile { .. } => "queue_nuke",
        PlayerCommand::QueueAntiNuke { .. } => "queue_anti_nuke",
        PlayerCommand::SetSubmerged { .. } => "set_submerged",
        PlayerCommand::TeamPing { .. } => "team_ping",
        PlayerCommand::Surrender => "surrender",
        PlayerCommand::ModularSlotAction { .. } => "modular_slot_action",
        PlayerCommand::AiDirectiveUpdate { .. } => "ai_directive_update",
        PlayerCommand::SetShareOptOut { .. } => "set_share_opt_out",
        PlayerCommand::DesktopMove { .. } => "desktop_move",
        PlayerCommand::PickupPassenger { .. } => "pickup_passenger",
        PlayerCommand::ReclaimTarget { .. } => "reclaim_target",
        PlayerCommand::CancelWorkAction { .. } => "cancel_work_action",
    }
}

fn schedule_tick(value: Option<&Value>) -> Result<Option<Tick>, (i32, String)> {
    value
        .map(|v| {
            v.as_u64().map(Tick).ok_or_else(|| {
                (
                    -32602,
                    String::from("'tick' must be a non-negative integer"),
                )
            })
        })
        .transpose()
}

fn decode_canonical(
    item: &Value,
    current_tick: Tick,
    registry: &BakedRegistry,
) -> Result<(Tick, HeadlessCommand), (i32, String)> {
    let invalid = |reason: &str| (-32602, format!("invalid canonical command: {reason}"));
    let outer = schedule_tick(item.get("tick"))?;
    let (inner, command) = if item.get("command").is_some() {
        let sc = serde_json::from_value::<StampedCommand>(item.clone())
            .map_err(|e| invalid(&e.to_string()))?;
        (Some(sc.tick), ReplayCommand::Stamped(sc))
    } else {
        // An externally tagged enum must have just one key at deserialization.
        let mut envelope = item.clone();
        let obj = envelope
            .as_object_mut()
            .ok_or_else(|| invalid("expected an object"))?;
        obj.remove("tick");
        let (tag, payload) = obj
            .iter_mut()
            .next()
            .ok_or_else(|| invalid("missing command tag"))?;
        let inner = schedule_tick(payload.get("tick"))?;
        if !matches!(tag.as_str(), "Stamped" | "EnqueuePending")
            && let Some(fields) = payload.as_object_mut()
        {
            fields.remove("tick");
        }
        let rc = serde_json::from_value::<ReplayCommand>(envelope)
            .map_err(|e| invalid(&e.to_string()))?;
        (inner, rc)
    };
    if outer.is_some() && inner.is_some() && outer != inner {
        return Err(invalid("conflicting target ticks"));
    }
    if let ReplayCommand::Stamped(_) | ReplayCommand::EnqueuePending(_) = &command {
        let stamp = item
            .get("Stamped")
            .or_else(|| item.get("EnqueuePending"))
            .unwrap_or(item);
        if stamp["command"]
            .as_object()
            .is_some_and(|o| o.values().any(|v| v.get("tick").is_some()))
        {
            return Err(invalid("schedule a player command on its stamp"));
        }
    }
    validate_raw_replay_command(&command, registry)?;
    Ok((
        inner.or(outer).unwrap_or(current_tick),
        HeadlessCommand::Replay(command),
    ))
}

pub(crate) fn parse_command_value_with_actor(
    item: &Value,
    current_tick: Tick,
    world: &SimWorld,
    next_sequence: &mut u32,
    respect_fog: bool,
) -> Result<(Tick, HeadlessCommand, Option<PlayerId>), (i32, String)> {
    let (tick, mut command, implicit_sandbox_player) = if item.get("type").is_some() {
        if item.get("command").is_some() || item.get("Stamped").is_some() {
            return Err((-32602, "ambiguous command format".into()));
        }
        parse_shorthand(item, current_tick, world, next_sequence, respect_fog)?
    } else {
        let (tick, cmd) = decode_canonical(item, current_tick, world.registry())?;
        (tick, cmd, None)
    };
    if !command.normalize_selection() {
        return Err((
            -32602,
            "a selection requires at least one unit handle".into(),
        ));
    }
    Ok((tick, command, implicit_sandbox_player))
}

fn parse_shorthand(
    item: &Value,
    current_tick: Tick,
    world: &SimWorld,
    next_sequence: &mut u32,
    respect_fog: bool,
) -> Result<(Tick, HeadlessCommand, Option<PlayerId>), (i32, String)> {
    let registry = world.registry();
    let map = world.map();

    let kind = item.get("type").and_then(Value::as_str).ok_or_else(|| {
        (
            -32602,
            String::from(
                "command entry must be a StampedCommand, ReplayCommand, or include a 'type' field",
            ),
        )
    })?;
    let tick = match item.get("tick") {
        None | Some(Value::Null) => current_tick,
        Some(v) => Tick(v.as_u64().ok_or_else(|| {
            (
                -32602,
                String::from("'tick' must be a non-negative integer"),
            )
        })?),
    };
    let player_raw = optional_u64(item, "player", 0)?;
    let player = PlayerId(
        u8::try_from(player_raw)
            .map_err(|_| (-32602, format!("player id out of range: {player_raw}")))?,
    );
    let implicit_sandbox_player = (non_null(item, "team").is_none()
        && matches!(
            kind,
            "sandbox_spawn_unit" | "sandbox_grant_credits" | "sandbox_drop_nuke"
        ))
    .then_some(player);
    let default_team = resolve_player_team(world, player);
    let team_raw = optional_u64(item, "team", u64::from(default_team.0))?;
    let team = TeamId(
        u8::try_from(team_raw)
            .map_err(|_| (-32602, format!("team id out of range: {team_raw}")))?,
    );
    let (parsed_tick, parsed_cmd) = parse_shorthand_inner(
        kind,
        item,
        tick,
        player,
        team,
        world,
        registry,
        map,
        next_sequence,
        respect_fog,
    )?;
    Ok((parsed_tick, parsed_cmd, implicit_sandbox_player))
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "dispatcher for the documented RTS shorthand commands"
)]
fn parse_shorthand_inner(
    kind: &str,
    item: &Value,
    tick: Tick,
    player: PlayerId,
    team: TeamId,
    world: &SimWorld,
    registry: &BakedRegistry,
    map: &MapData,
    next_sequence: &mut u32,
    respect_fog: bool,
) -> Result<(Tick, HeadlessCommand), (i32, String)> {
    match kind {
        "move" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let destination = parse_vec2(item)?;
            let policy = parse_route_policy(item.get("policy"))?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::Move {
                    order_id: OrderId(u64::from(seq)),
                    units,
                    destination,
                    policy,
                    queued,
                },
            ))
        }
        "attack_move" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let destination = parse_vec2(item)?;
            let policy = parse_route_policy(item.get("policy"))?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::AttackMove {
                    order_id: OrderId(u64::from(seq)),
                    units,
                    destination,
                    policy,
                    queued,
                },
            ))
        }
        "move_squad" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let destination = parse_vec2(item)?;
            let policy = parse_route_policy(item.get("policy"))?;
            let formation = parse_formation(item.get("formation"))?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::MoveSquad {
                    order_id: OrderId(u64::from(seq)),
                    units,
                    destination,
                    policy,
                    formation,
                    queued,
                },
            ))
        }
        "refine_route" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let waypoints = parse_waypoints_list(item.get("waypoints"))?;
            let policy = parse_route_policy(item.get("policy"))?;
            let viewer_team = resolve_player_team(world, player);
            let order_id = match item.get("order_id") {
                None | Some(Value::Null) => units
                    .iter()
                    .find_map(|&uid| {
                        lookup_visible_unit_for_player(
                            world,
                            viewer_team,
                            Some(player),
                            uid,
                            respect_fog,
                        )
                        .filter(|u| {
                            can_control(world, player, u, world.is_player_share_opt_out(u.owner))
                        })
                        .and_then(|u| u.active_order_id)
                    })
                    .unwrap_or(OrderId(0)),
                Some(v) => {
                    let raw = v.as_u64().ok_or_else(|| {
                        (
                            -32602,
                            String::from("argument 'order_id' must be a non-negative integer"),
                        )
                    })?;
                    OrderId(raw)
                }
            };
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::RefineRoute {
                    order_id,
                    units,
                    waypoints,
                    policy,
                },
            ))
        }
        "attack_target" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let target = parse_single_unit_id(item.get("target"), "target")?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::AttackTarget {
                    units,
                    target,
                    queued,
                },
            ))
        }
        "patrol" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let destination = parse_vec2(item)?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::Patrol {
                    units,
                    destination,
                    queued,
                },
            ))
        }
        "guard" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let target = parse_single_unit_id(item.get("target"), "target")?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            let cmd = if queued {
                PlayerCommand::GuardQueued {
                    units,
                    target,
                    queued: true,
                }
            } else {
                PlayerCommand::Guard { units, target }
            };
            Ok(stamped(tick, player, seq, cmd))
        }
        "guard_queued" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let target = parse_single_unit_id(item.get("target"), "target")?;
            let queued = optional_bool(item, "queued", true)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::GuardQueued {
                    units,
                    target,
                    queued,
                },
            ))
        }
        "stop" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(tick, player, seq, PlayerCommand::Stop { units }))
        }
        "build_structure" => {
            let builders = if let Some(list_val) =
                non_null(item, "builders").or_else(|| non_null(item, "units"))
            {
                parse_unit_id_list(Some(list_val), "builders/units")?
            } else if let Some(single_val) = non_null(item, "builder") {
                vec![parse_single_unit_id(Some(single_val), "builder")?]
            } else {
                return Err((
                    -32602,
                    String::from(
                        "missing required 'builders/units' array or single 'builder' { index, generation? } object",
                    ),
                ));
            };
            let structure_val = non_null(item, "structure").or_else(|| non_null(item, "unit_type"));
            let structure_type = resolve_required_unit_type(structure_val, registry, "structure")?;
            let tile = parse_tile_pos(item)?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::BuildStructure {
                    builders,
                    structure_type,
                    tile,
                    queued,
                },
            ))
        }
        "queue_unit" => {
            let factory = parse_single_unit_id(non_null(item, "factory"), "factory")?;
            let unit_type =
                resolve_required_unit_type(non_null(item, "unit_type"), registry, "unit_type")?;
            let count = parse_bounded_count_u16(item, "count", 1, "queue_unit")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::QueueProduction {
                    factory,
                    unit_type,
                    count,
                },
            ))
        }
        "cancel_queue" => {
            let factory_val = non_null(item, "factory").or_else(|| non_null(item, "unit"));
            let factory = parse_single_unit_id(factory_val, "factory")?;
            let slot_raw = optional_u64(item, "slot_index", 0)?;
            let slot_index = u16::try_from(slot_raw)
                .map_err(|_| (-32602, format!("slot_index out of range: {slot_raw}")))?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::CancelProduction {
                    factory,
                    slot_index,
                },
            ))
        }
        "cancel_work_action" => {
            let factory_val = non_null(item, "factory").or_else(|| non_null(item, "unit"));
            let factory = parse_single_unit_id(factory_val, "factory/unit")?;
            let action = parse_cancel_work_target(non_null(item, "action"), registry)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::CancelWorkAction { factory, action },
            ))
        }
        "set_rally" => {
            let factory = parse_single_unit_id(non_null(item, "factory"), "factory")?;
            let destination = parse_vec2(item)?;
            let seq = take_seq(next_sequence);
            if let Some(mode_val) = non_null(item, "mode") {
                let mode = parse_rally_mode(Some(mode_val))?;
                return Ok(stamped(
                    tick,
                    player,
                    seq,
                    PlayerCommand::SetRallyMode {
                        factory,
                        destination,
                        mode,
                    },
                ));
            }
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetRally {
                    factory,
                    destination,
                },
            ))
        }
        "set_rally_mode" => {
            let factory = parse_single_unit_id(non_null(item, "factory"), "factory")?;
            let destination = parse_vec2(item)?;
            let mode_val = non_null(item, "mode").ok_or_else(|| {
                (
                    -32602,
                    String::from("missing required string 'mode' (Move, AttackMove, or Patrol)"),
                )
            })?;
            let mode = parse_rally_mode(Some(mode_val))?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetRallyMode {
                    factory,
                    destination,
                    mode,
                },
            ))
        }
        "set_rally_target" => {
            let factory = parse_single_unit_id(non_null(item, "factory"), "factory")?;
            let target = parse_single_unit_id(non_null(item, "target"), "target")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetRallyTarget { factory, target },
            ))
        }
        "upgrade_structure" => {
            let structure = parse_single_unit_id(non_null(item, "structure"), "structure")?;
            let target_val = non_null(item, "target_type").or_else(|| non_null(item, "unit_type"));
            let target_type = resolve_required_unit_type(target_val, registry, "target_type")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::UpgradeStructure {
                    structure,
                    target_type,
                },
            ))
        }
        "revert_structure" => {
            let structure = parse_single_unit_id(non_null(item, "structure"), "structure")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::RevertStructure { structure },
            ))
        }
        "sell_structure" => {
            let structure = parse_single_unit_id(non_null(item, "structure"), "structure")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SellStructure { structure },
            ))
        }
        "cancel_upgrade" => {
            let structure = parse_single_unit_id(non_null(item, "structure"), "structure")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::CancelUpgrade { structure },
            ))
        }
        "cancel_construction" => {
            let structure = parse_single_unit_id(non_null(item, "structure"), "structure")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::CancelConstruction { structure },
            ))
        }
        "repair" => {
            let builders_val = non_null(item, "builders").or_else(|| non_null(item, "units"));
            let builders = parse_unit_id_list(builders_val, "builders/units")?;
            let target = parse_single_unit_id(non_null(item, "target"), "target")?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::RepairQueued {
                    builders,
                    target,
                    queued,
                },
            ))
        }
        "reclaim" => {
            let builders_val = non_null(item, "builders").or_else(|| non_null(item, "units"));
            let builders = parse_unit_id_list(builders_val, "builders/units")?;
            let queued = optional_bool(item, "queued", false)?;
            if let Some(target_val) = non_null(item, "target") {
                let target_unit = parse_single_unit_id(Some(target_val), "target")?;
                let seq = take_seq(next_sequence);
                return Ok(stamped(
                    tick,
                    player,
                    seq,
                    PlayerCommand::ReclaimTarget {
                        builders,
                        target_wreck: None,
                        target_unit: Some(target_unit),
                        queued,
                    },
                ));
            }
            let point = parse_reclaim_point(item, map)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::ReclaimQueued {
                    builders,
                    point,
                    queued,
                },
            ))
        }
        "reclaim_target" => {
            let builders = if let Some(list_val) =
                non_null(item, "builders").or_else(|| non_null(item, "units"))
            {
                parse_unit_id_list(Some(list_val), "builders/units")?
            } else if let Some(single_val) = non_null(item, "builder") {
                vec![parse_single_unit_id(Some(single_val), "builder")?]
            } else {
                return Err((
                    -32602,
                    String::from(
                        "missing required 'builders/units' array or single 'builder' { index, generation? } object",
                    ),
                ));
            };
            let target_wreck =
                match non_null(item, "target_wreck").or_else(|| non_null(item, "wreck")) {
                    None => None,
                    Some(v) => Some(parse_single_wreck_id(Some(v), "target_wreck")?),
                };
            let target_unit =
                match non_null(item, "target_unit").or_else(|| non_null(item, "target")) {
                    None => None,
                    Some(v) => Some(parse_single_unit_id(Some(v), "target_unit")?),
                };
            if target_wreck.is_none() && target_unit.is_none() {
                return Err((
                    -32602,
                    String::from("reclaim_target requires either 'target_wreck' or 'target_unit'"),
                ));
            }
            if target_wreck.is_some() && target_unit.is_some() {
                return Err((
                    -32602,
                    String::from(
                        "reclaim_target accepts either 'target_wreck' or 'target_unit', not both",
                    ),
                ));
            }
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::ReclaimTarget {
                    builders,
                    target_wreck,
                    target_unit,
                    queued,
                },
            ))
        }
        "load_transport" => {
            let transport = parse_single_unit_id(non_null(item, "transport"), "transport")?;
            let passengers_val = non_null(item, "units").or_else(|| non_null(item, "passengers"));
            let passengers = parse_unit_id_list(passengers_val, "units")?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            let cmd = if queued {
                PlayerCommand::LoadTransportQueued {
                    transport,
                    passengers,
                    queued: true,
                }
            } else {
                PlayerCommand::LoadTransport {
                    transport,
                    passengers,
                }
            };
            Ok(stamped(tick, player, seq, cmd))
        }
        "load_transport_queued" => {
            let transport = parse_single_unit_id(non_null(item, "transport"), "transport")?;
            let passengers_val = non_null(item, "units").or_else(|| non_null(item, "passengers"));
            let passengers = parse_unit_id_list(passengers_val, "units")?;
            let queued = optional_bool(item, "queued", true)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::LoadTransportQueued {
                    transport,
                    passengers,
                    queued,
                },
            ))
        }
        "pickup_passenger" => {
            let transports_val = non_null(item, "transports").or_else(|| non_null(item, "units"));
            let transports = parse_unit_id_list(transports_val, "transports")?;
            let passenger = parse_single_unit_id(non_null(item, "passenger"), "passenger")?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::PickupPassenger {
                    transports,
                    passenger,
                    queued,
                },
            ))
        }
        "unload_transport" => {
            let transport = parse_single_unit_id(non_null(item, "transport"), "transport")?;
            let destination = parse_vec2(item)?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            let cmd = if queued {
                PlayerCommand::UnloadTransportQueued {
                    transport,
                    destination,
                    queued: true,
                }
            } else {
                PlayerCommand::UnloadTransport {
                    transport,
                    destination,
                }
            };
            Ok(stamped(tick, player, seq, cmd))
        }
        "unload_transport_queued" => {
            let transport = parse_single_unit_id(non_null(item, "transport"), "transport")?;
            let destination = parse_vec2(item)?;
            let queued = optional_bool(item, "queued", true)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::UnloadTransportQueued {
                    transport,
                    destination,
                    queued,
                },
            ))
        }
        "unload_transport_now" => {
            let transports = if let Some(list_val) =
                non_null(item, "transports").or_else(|| non_null(item, "units"))
            {
                parse_unit_id_list(Some(list_val), "transports")?
            } else if let Some(single_val) = non_null(item, "transport") {
                vec![parse_single_unit_id(Some(single_val), "transport")?]
            } else {
                return Err((
                    -32602,
                    String::from(
                        "missing required 'transports'/'units' array or single 'transport' handle",
                    ),
                ));
            };
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::UnloadTransportNow { transports },
            ))
        }
        "cancel_unload_transport" => {
            let transports = if let Some(list_val) =
                non_null(item, "transports").or_else(|| non_null(item, "units"))
            {
                parse_unit_id_list(Some(list_val), "transports")?
            } else if let Some(single_val) = non_null(item, "transport") {
                vec![parse_single_unit_id(Some(single_val), "transport")?]
            } else {
                return Err((
                    -32602,
                    String::from(
                        "missing required 'transports'/'units' array or single 'transport' handle",
                    ),
                ));
            };
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::CancelUnloadTransport { transports },
            ))
        }
        "use_ability" => {
            let units = if let Some(arr_val) = non_null(item, "units") {
                parse_unit_id_list(Some(arr_val), "units")?
            } else {
                vec![parse_single_unit_id(non_null(item, "unit"), "unit")?]
            };
            let ability = resolve_ability_id(non_null(item, "ability"), world, registry)?;
            let target_point = if non_null(item, "x").is_some() || non_null(item, "y").is_some() {
                Some(parse_vec2(item)?)
            } else {
                None
            };
            let target_unit = match non_null(item, "target") {
                None => None,
                Some(v) => Some(parse_single_unit_id(Some(v), "target")?),
            };
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::UseAbility {
                    units,
                    ability,
                    target_point,
                    target_unit,
                },
            ))
        }
        "queue_nuke" => {
            let silo_val = non_null(item, "silo").or_else(|| non_null(item, "unit"));
            let silo = parse_single_unit_id(silo_val, "silo")?;
            let count = parse_bounded_count_u16(item, "count", 1, "queue_nuke")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::QueueNukeMissile { silo, count },
            ))
        }
        "launch_nuke" => {
            let silo_val = non_null(item, "silo").or_else(|| non_null(item, "unit"));
            let silo = parse_single_unit_id(silo_val, "silo")?;
            let target = parse_vec2(item)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::LaunchNuke { silo, target },
            ))
        }
        "queue_anti_nuke" => {
            let launcher_val = non_null(item, "launcher").or_else(|| non_null(item, "unit"));
            let launcher = parse_single_unit_id(launcher_val, "launcher")?;
            let count = parse_bounded_count_u16(item, "count", 1, "queue_anti_nuke")?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::QueueAntiNuke { launcher, count },
            ))
        }
        "set_formation" => {
            let units = parse_unit_id_list(non_null(item, "units"), "units")?;
            let form_val = non_null(item, "formation").ok_or_else(|| {
                (
                    -32602,
                    String::from(
                        "missing required string 'formation' (Default, TanksFront, SpreadAntiSplash, or TightColumn)",
                    ),
                )
            })?;
            let formation = parse_formation(Some(form_val))?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetFormation { units, formation },
            ))
        }
        "set_stance" => {
            let units = parse_unit_id_list(non_null(item, "units"), "units")?;
            let stance = parse_stance(non_null(item, "stance"))?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetStance { units, stance },
            ))
        }
        "set_submerged" => {
            let units = parse_unit_id_list(non_null(item, "units"), "units")?;
            let submerged = item
                .get("submerged")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required boolean argument 'submerged'"),
                    )
                })?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetSubmerged { units, submerged },
            ))
        }
        "set_share_opt_out" => {
            let opt_out = item
                .get("opt_out")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required boolean argument 'opt_out'"),
                    )
                })?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::SetShareOptOut { opt_out },
            ))
        }
        "team_ping" => {
            let point = parse_vec2(item)?;
            let kind = parse_ping_kind(item.get("kind"))?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::TeamPing { point, kind },
            ))
        }
        "surrender" => {
            let seq = take_seq(next_sequence);
            Ok(stamped(tick, player, seq, PlayerCommand::Surrender))
        }
        "modular_slot_action" => {
            let spider_val = non_null(item, "spider").or_else(|| non_null(item, "unit"));
            let spider = parse_single_unit_id(spider_val, "spider")?;
            let slot_raw = item
                .get("slot_index")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required non-negative integer 'slot_index' (0..6)"),
                    )
                })?;
            if slot_raw >= 6 {
                return Err((
                    -32602,
                    format!("'slot_index' must be in 0..6 (got {slot_raw})"),
                ));
            }
            let slot_index = u8::try_from(slot_raw).unwrap_or(0);
            let action = parse_modular_slot_action(non_null(item, "action"))?;
            let player_team = resolve_player_team(world, player);
            if non_null(item, "team").is_some() && team != player_team {
                return Err((
                    -32602,
                    format!(
                        "modular_slot_action 'team' ({}) must match player {}'s team ({}); specify the owning 'player' instead",
                        team.0, player.0, player_team.0
                    ),
                ));
            }
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index,
                    action,
                },
            ))
        }
        "attack_attachment" => {
            let units = parse_unit_id_list(item.get("units"), "units")?;
            let target = parse_single_unit_id(non_null(item, "target"), "target")?;
            let slot_raw = non_null(item, "slot")
                .or_else(|| non_null(item, "slot_index"))
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required non-negative integer 'slot' (0..6)"),
                    )
                })?;
            if slot_raw >= 6 {
                return Err((-32602, format!("'slot' must be in 0..6 (got {slot_raw})")));
            }
            let slot = u8::try_from(slot_raw).unwrap_or(0);
            let gen_raw = non_null(item, "generation")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required non-negative integer 'generation'"),
                    )
                })?;
            let generation = u32::try_from(gen_raw)
                .map_err(|_| (-32602, format!("'generation' out of u32 range: {gen_raw}")))?;
            let queued = optional_bool(item, "queued", false)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::AttackAttachment {
                    units,
                    target,
                    slot,
                    generation,
                    queued,
                },
            ))
        }
        "blink_from_slot" => {
            let spider_val = non_null(item, "spider").or_else(|| non_null(item, "unit"));
            let spider = parse_single_unit_id(spider_val, "spider")?;
            let slot_raw = non_null(item, "slot")
                .or_else(|| non_null(item, "slot_index"))
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required non-negative integer 'slot' (0..6)"),
                    )
                })?;
            if slot_raw >= 6 {
                return Err((-32602, format!("'slot' must be in 0..6 (got {slot_raw})")));
            }
            let slot = u8::try_from(slot_raw).unwrap_or(0);
            let destination = parse_vec2(item)?;
            let seq = take_seq(next_sequence);
            Ok(stamped(
                tick,
                player,
                seq,
                PlayerCommand::BlinkFromSlot {
                    spider,
                    slot,
                    destination,
                },
            ))
        }
        "sandbox_spawn_unit" => {
            let unit_type = resolve_optional_unit_type(non_null(item, "unit_type"), registry)?;
            if registry.unit(unit_type).is_none() {
                return Err((-32602, format!("unknown unit_type id {}", unit_type.0)));
            }
            let count = parse_bounded_count_u16(item, "count", 1, "sandbox_spawn_unit")?;
            let pos = parse_vec2(item)?;
            let owner = match non_null(item, "owner") {
                None => None,
                Some(v) => {
                    let raw = v
                        .as_u64()
                        .and_then(|n| u8::try_from(n).ok())
                        .ok_or_else(|| {
                            (
                                -32602,
                                String::from(
                                    "argument 'owner' must be a non-negative player integer",
                                ),
                            )
                        })?;
                    Some(PlayerId(raw))
                }
            };
            let cmd = match owner {
                Some(owner) => ReplayCommand::SandboxSpawnUnitOwned {
                    team,
                    owner,
                    unit_type,
                    pos,
                    count,
                },
                None => ReplayCommand::SandboxSpawnUnit {
                    team,
                    unit_type,
                    pos,
                    count,
                },
            };
            Ok((tick, HeadlessCommand::Replay(cmd)))
        }
        "sandbox_grant_credits" => {
            let delta = non_null(item, "delta")
                .and_then(Value::as_i64)
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required 32-bit integer 'delta'"),
                    )
                })?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxGrantCredits { team, delta }),
            ))
        }
        "sandbox_destroy_unit" => {
            let unit = parse_single_unit_id(non_null(item, "unit"), "unit")?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxDestroyUnit { unit }),
            ))
        }
        "sandbox_complete_construction" => {
            let unit = parse_single_unit_id(non_null(item, "unit"), "unit")?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxCompleteConstruction { unit }),
            ))
        }
        "sandbox_set_team" => {
            let unit = parse_single_unit_id(non_null(item, "unit"), "unit")?;
            let new_team_raw = non_null(item, "new_team")
                .or_else(|| non_null(item, "team"))
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required non-negative integer 'new_team'"),
                    )
                })?;
            let new_team = TeamId(
                u8::try_from(new_team_raw)
                    .map_err(|_| (-32602, format!("new_team out of range: {new_team_raw}")))?,
            );
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxSetTeam { unit, new_team }),
            ))
        }
        "sandbox_reveal_fog" => {
            let reveal_team_raw =
                non_null(item, "team")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        (
                            -32602,
                            String::from("missing required non-negative integer 'team'"),
                        )
                    })?;
            let reveal_team = TeamId(
                u8::try_from(reveal_team_raw)
                    .map_err(|_| (-32602, format!("team id out of range: {reveal_team_raw}")))?,
            );
            let enabled = item
                .get("enabled")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required boolean argument 'enabled'"),
                    )
                })?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxRevealFog {
                    team: reveal_team,
                    enabled,
                }),
            ))
        }
        "sandbox_set_health" => {
            let unit = parse_single_unit_id(non_null(item, "unit"), "unit")?;
            let hp = item
                .get("hp")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| (-32602, String::from("missing required integer 'hp'")))?;
            if hp < 1 {
                return Err((
                    -32602,
                    format!("sandbox_set_health 'hp' must be >= 1 (got {hp})"),
                ));
            }
            let shield = match non_null(item, "shield") {
                None => None,
                Some(v) => {
                    let s = v
                        .as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| {
                            (-32602, String::from("'shield' must be a 32-bit integer"))
                        })?;
                    if s < 0 {
                        return Err((
                            -32602,
                            format!("sandbox_set_health 'shield' must be >= 0 (got {s})"),
                        ));
                    }
                    Some(s)
                }
            };
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxSetHealth { unit, hp, shield }),
            ))
        }
        "sandbox_stockpile_ordnance" => {
            let unit = parse_single_unit_id(non_null(item, "unit"), "unit")?;
            let count = parse_bounded_count_u16(item, "count", 1, "sandbox_stockpile_ordnance")?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxStockpileOrdnance { unit, count }),
            ))
        }
        "sandbox_kill_at" => {
            let pos = parse_vec2(item)?;
            let radius = parse_optional_non_negative_fixed(item, "radius", Fixed::from_int(2))?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxKillAt { pos, radius }),
            ))
        }
        "sandbox_delete_at" => {
            let pos = parse_vec2(item)?;
            let radius = parse_optional_non_negative_fixed(item, "radius", Fixed::from_int(2))?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxDeleteAt { pos, radius }),
            ))
        }
        "sandbox_clone_at" => {
            let pos = parse_vec2(item)?;
            let count = parse_bounded_count_u16(item, "count", 1, "sandbox_clone_at")?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxCloneAt { pos, count }),
            ))
        }
        "sandbox_finish_queue_at" => {
            let pos = parse_vec2(item)?;
            let radius = parse_optional_non_negative_fixed(item, "radius", Fixed::from_int(4))?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxFinishQueueAt { pos, radius }),
            ))
        }
        "sandbox_drop_nuke" => {
            let pos = parse_vec2(item)?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxDropNuke { pos, team }),
            ))
        }
        "sandbox_set_invincible" => {
            let target_team = parse_optional_team_id(item.get("team"))?;
            let enabled = item
                .get("enabled")
                .and_then(Value::as_bool)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required boolean argument 'enabled'"),
                    )
                })?;
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxSetInvincible {
                    team: target_team,
                    enabled,
                }),
            ))
        }
        "sandbox_set_freeze_ai" => {
            let target_team = parse_optional_team_id(item.get("team"))?;
            let ticks = if let Some(t_val) = non_null(item, "ticks") {
                let raw = t_val.as_u64().ok_or_else(|| {
                    (
                        -32602,
                        String::from("'ticks' must be a non-negative integer"),
                    )
                })?;
                u32::try_from(raw)
                    .map_err(|_| (-32602, format!("'ticks' out of u32 range: {raw}")))?
            } else if let Some(f_val) =
                non_null(item, "frozen").or_else(|| non_null(item, "enabled"))
            {
                let frozen = f_val.as_bool().ok_or_else(|| {
                    (-32602, String::from("'frozen'/'enabled' must be a boolean"))
                })?;
                if frozen { u32::MAX } else { 0 }
            } else {
                return Err((
                    -32602,
                    String::from(
                        "sandbox_set_freeze_ai requires integer 'ticks' (0=unfreeze, 4294967295=indefinite) or boolean 'frozen'",
                    ),
                ));
            };
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxSetFreezeAi {
                    team: target_team,
                    ticks,
                }),
            ))
        }
        "sandbox_set_unit_team_at" => {
            let pos = parse_vec2(item)?;
            let radius = parse_optional_non_negative_fixed(item, "radius", Fixed::from_int(2))?;
            let new_team_raw = non_null(item, "new_team")
                .or_else(|| non_null(item, "team"))
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from("missing required non-negative integer 'new_team'"),
                    )
                })?;
            let new_team = TeamId(
                u8::try_from(new_team_raw)
                    .map_err(|_| (-32602, format!("new_team out of range: {new_team_raw}")))?,
            );
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxSetUnitTeamAt {
                    pos,
                    radius,
                    new_team,
                }),
            ))
        }
        "sandbox_brush" => {
            let pos = parse_vec2(item)?;
            let raw_tool = non_null(item, "tool")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    (
                        -32602,
                        String::from(
                            "missing required string 'tool' ('Clone', 'Kill', 'Delete', or 'FinishQueue')",
                        ),
                    )
                })?;
            let tool = match raw_tool.trim().to_ascii_lowercase().as_str() {
                "clone" => rw_types::SandboxBrush::Clone,
                "kill" => rw_types::SandboxBrush::Kill,
                "delete" => rw_types::SandboxBrush::Delete,
                "finishqueue" | "finish_queue" => rw_types::SandboxBrush::FinishQueue,
                _ => {
                    return Err((
                        -32602,
                        format!(
                            "invalid sandbox_brush 'tool' '{raw_tool}' (expected Clone, Kill, Delete, or FinishQueue)"
                        ),
                    ));
                }
            };
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxBrush { pos, tool }),
            ))
        }
        "sandbox_cycle_alliance" => {
            let target_player = if let Some(v) = non_null(item, "target_player") {
                let raw = v.as_u64().ok_or_else(|| {
                    (
                        -32602,
                        String::from("'target_player' must be a non-negative integer"),
                    )
                })?;
                PlayerId(
                    u8::try_from(raw)
                        .map_err(|_| (-32602, format!("'target_player' out of range: {raw}")))?,
                )
            } else {
                player
            };
            Ok((
                tick,
                HeadlessCommand::Replay(ReplayCommand::SandboxCycleAlliance {
                    player: target_player,
                }),
            ))
        }
        other => Err((
            -32602,
            format!("unsupported shorthand command type '{other}'"),
        )),
    }
}

/// Looks up a unit visible to `viewer` (or isolated `viewer_player` when
/// `!world.shares_fog_with_allies()`), enforcing fog visibility when `respect_fog` is `true`
/// (`P4AH-001`).
pub(crate) fn lookup_visible_unit_for_player(
    world: &SimWorld,
    viewer: TeamId,
    viewer_player: Option<PlayerId>,
    uid: UnitId,
    respect_fog: bool,
) -> Option<&UnitState> {
    let u = world.unit(uid)?;
    if !respect_fog {
        return Some(u);
    }
    if !world.shares_fog_with_allies()
        && let Some(vp) = viewer_player
    {
        if u.owner != vp && world.unit_visibility_for_player(vp, uid) != UnitVisibility::Visible {
            return None;
        }
        return Some(u);
    }
    if u.team != viewer && world.unit_visibility(viewer, uid) != UnitVisibility::Visible {
        return None;
    }
    Some(u)
}

/// Diagnoses whether `team` can place `structure_type` at `tile` (optionally with `builder`),
/// enforcing fog-of-war parity when `respect_fog` is `true` so hidden enemy structures cannot be
/// probed through placement diagnostics.
///
/// # Errors
/// Returns `(code, human_readable_reason)` explaining the exact placement rule violated.
pub fn diagnose_build_placement(
    world: &SimWorld,
    team: TeamId,
    structure_type: UnitTypeId,
    tile: TilePos,
    builder: Option<UnitId>,
    respect_fog: bool,
) -> Result<(), (&'static str, String)> {
    diagnose_build_placement_with_ignored(
        world,
        None,
        team,
        None,
        structure_type,
        tile,
        builder,
        respect_fog,
        false,
        &[],
    )
}

/// Diagnoses structure placement with optional isolated per-player fog (`P4AH-001`).
pub(crate) fn diagnose_build_placement_for_player(
    world: &SimWorld,
    team: TeamId,
    viewer_player: Option<PlayerId>,
    structure_type: UnitTypeId,
    tile: TilePos,
    builder: Option<UnitId>,
    respect_fog: bool,
) -> Result<(), (&'static str, String)> {
    diagnose_build_placement_with_ignored(
        world,
        None,
        team,
        viewer_player,
        structure_type,
        tile,
        builder,
        respect_fog,
        false,
        &[],
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-source placement diagnostics covering terrain, fog, reach, queue limits, and same-tick admission state"
)]
#[expect(
    clippy::too_many_lines,
    reason = "single-source placement diagnostics covering terrain, fog, reach, and blueprint exclusions"
)]
fn diagnose_build_placement_with_ignored(
    world: &SimWorld,
    state: Option<&Admission<'_>>,
    team: TeamId,
    viewer_player: Option<PlayerId>,
    structure_type: UnitTypeId,
    tile: TilePos,
    builder: Option<UnitId>,
    respect_fog: bool,
    queued: bool,
    ignore_builders: &[UnitId],
) -> Result<(), (&'static str, String)> {
    let reg = world.registry();
    let Some(proto) = reg.unit(structure_type) else {
        return Err((
            "unknown_structure",
            format!("unknown structure unit_type {}", structure_type.0),
        ));
    };
    let profile = world.unit_profile(structure_type);
    let is_deposit = matches!(
        proto.traits.behavior,
        Some(rw_types::UnitBehavior::Deposit { .. })
    );
    let isolated_player = (!world.shares_fog_with_allies())
        .then_some(viewer_player)
        .flatten();
    let is_tile_explored = |t: TilePos| -> bool {
        if let Some(s) = state {
            s.is_tile_explored_for(viewer_player, team, t)
        } else if let Some(vp) = isolated_player {
            world.fog().is_reveal_all(team)
                || world.player_fog_tile_state(vp, t) != FogState::Unexplored
        } else {
            world.fog().is_reveal_all(team)
                || world.fog().tile_state(team, t) != FogState::Unexplored
        }
    };
    let is_placement_explored = |st: UnitTypeId, t: TilePos| -> bool {
        if let Some(s) = state {
            s.is_placement_explored_for(viewer_player, team, st, t)
        } else if let Some(vp) = isolated_player {
            world.fog().is_reveal_all(team)
                || world
                    .construction_footprint(st, t)
                    .tiles()
                    .all(|cell| world.player_fog_tile_state(vp, cell) != FogState::Unexplored)
        } else {
            world.placement_fog(team, st, t) != FogState::Unexplored
        }
    };
    let is_unit_visible = |u: &UnitState| -> bool {
        if !respect_fog {
            return true;
        }
        if let Some(s) = state {
            s.is_unit_visible_for(viewer_player, team, u.id, true)
        } else if let Some(vp) = isolated_player {
            u.owner == vp || world.unit_visibility_for_player(vp, u.id) == UnitVisibility::Visible
        } else {
            u.team == team || world.unit_visibility(team, u.id) == UnitVisibility::Visible
        }
    };
    let builder_unit = builder.and_then(|bid| {
        state.map_or_else(
            || lookup_visible_unit_for_player(world, team, viewer_player, bid, respect_fog),
            |s| s.visible_for(viewer_player, team, bid, respect_fog),
        )
    });
    let builder_owner = builder_unit.map(|u| u.owner);
    let force_nano_mobile = !profile.is_structure
        && !is_deposit
        && builder_unit.is_some_and(|b| {
            world.build_action(b.unit_type, structure_type)
                == Some(rw_sim::work::BuildAction::Place)
        });
    if (!profile.is_structure || is_deposit) && !force_nano_mobile {
        return Err((
            "not_a_structure",
            format!("'{}' is not a buildable structure", proto.code_name),
        ));
    }
    if profile.tech_level > world.max_tech_level() {
        return Err((
            "tech_level_capped",
            format!(
                "'{}' requires tech level {} but this game mode caps tech level at {}",
                proto.code_name,
                profile.tech_level,
                world.max_tech_level()
            ),
        ));
    }
    if profile.sandbox_only && !world.is_sandbox() {
        return Err((
            "sandbox_only",
            format!(
                "'{}' is a sandbox-only structure and cannot be built outside sandbox mode",
                proto.code_name
            ),
        ));
    }
    if (profile.nuke_spec.is_some() || profile.anti_nuke_spec.is_some())
        && !(world.nukes_allowed() && world.config().nukes_enabled)
    {
        return Err((
            "nukes_disabled",
            format!(
                "'{}' is disabled when nukes_enabled is false in this match configuration",
                proto.code_name
            ),
        ));
    }
    if profile.role == UnitRole::CommandCenter && !world.is_sandbox() {
        let has_cc = world.units().dense_slice().iter().any(|u| {
            if state.is_some_and(|s| s.is_removed(u.id)) {
                return false;
            }
            let (u_team, u_owner) = state
                .and_then(|s| s.fog_state.unit_ownership(world, u.id))
                .unwrap_or((u.team, u.owner));
            let matches_owner = builder_owner.map_or(u_team == team, |owner| u_owner == owner);
            matches_owner
                && !u.is_embarked()
                && world.unit_profile(u.unit_type).role == UnitRole::CommandCenter
        });
        if has_cc {
            return Err((
                "command_center_limit",
                if let Some(owner) = builder_owner {
                    format!(
                        "player {} already owns an active Command Center (rebuilding is only allowed after losing HQ or in sandbox mode)",
                        owner.0
                    )
                } else {
                    format!(
                        "team {} already owns an active Command Center (rebuilding is only allowed after losing HQ or in sandbox mode)",
                        team.0
                    )
                },
            ));
        }
    }

    if let Some(bid) = builder {
        let Some(b_unit) = builder_unit else {
            return Err((
                "unknown_unit_id",
                format!("builder handle {bid:?} does not exist"),
            ));
        };
        if b_unit.team != team {
            return Err((
                "wrong_team",
                format!(
                    "builder {:?} belongs to team {}, not team {}",
                    bid, b_unit.team.0, team.0
                ),
            ));
        }
        if b_unit.under_construction {
            return Err((
                "under_construction",
                format!("builder {bid:?} is still under construction"),
            ));
        }
        if b_unit.is_embarked() {
            return Err((
                "unit_embarked",
                format!("builder {bid:?} is embarked inside a transport"),
            ));
        }
        if queued
            && !matches!(b_unit.order, UnitOrder::Idle)
            && b_unit.order_queue.len() >= rw_sim::unit::MAX_ORDER_QUEUE
        {
            return Err((
                "queue_full",
                format!(
                    "builder {bid:?} order queue is full (max {})",
                    rw_sim::unit::MAX_ORDER_QUEUE
                ),
            ));
        }
        let bp = world.unit_profile(b_unit.unit_type);
        if b_unit.is_structure
            || bp.is_structure
            || bp.role == UnitRole::RepairBay
            || bp.build_power == 0
            || (!force_nano_mobile && !bp.can_build_structures)
        {
            return Err((
                "builder_cannot_build",
                format!("unit {bid:?} cannot construct structures"),
            ));
        }
        if profile.nuke_spec.is_some() && !bp.can_build_nuke {
            return Err((
                "builder_cannot_build",
                format!(
                    "builder {:?} lacks T2/nuke build clearance for '{}'",
                    bid, proto.code_name
                ),
            ));
        }
        if world.build_action(b_unit.unit_type, structure_type)
            != Some(rw_sim::work::BuildAction::Place)
        {
            return Err((
                "builder_cannot_build",
                format!(
                    "builder {:?} tech tree does not include '{}'",
                    bid, proto.code_name
                ),
            ));
        }
        if !world.immobile_builder_in_range(b_unit, structure_type, tile) {
            return Err((
                "out_of_range",
                format!(
                    "immobile builder {bid:?} cannot reach ({}, {})",
                    tile.x, tile.y
                ),
            ));
        }
    }

    if force_nano_mobile && let Some(bid) = builder {
        let map = world.map();
        if !map.in_bounds(tile) {
            return Err((
                "out_of_bounds",
                format!(
                    "tile ({}, {}) is outside map bounds ({}x{})",
                    tile.x, tile.y, map.width, map.height
                ),
            ));
        }
        if respect_fog && !is_tile_explored(tile) {
            return Err((
                "unexplored_territory",
                format!(
                    "tile ({}, {}) is unexplored territory under fog-of-war",
                    tile.x, tile.y
                ),
            ));
        }
        if profile.starter_unit_only && !world.can_produce_starter_units() {
            return Err((
                "starter_unit_only",
                format!(
                    "'{}' can only be built in sandbox or experimental_wars mode",
                    proto.code_name
                ),
            ));
        }
        if let Some(b_unit) = builder_unit {
            let unit_cap = world.config().effective_unit_cap();
            let count = state.map_or_else(
                || world.player_unit_and_queue_count(b_unit.owner),
                |s| s.count(b_unit.owner),
            );
            if count >= unit_cap {
                return Err((
                    "unit_cap_reached",
                    format!(
                        "player {} has reached unit cap ({count}/{unit_cap})",
                        b_unit.owner.0
                    ),
                ));
            }
        }
        if !world
            .pathing()
            .is_terrain_passable_ext(tile, proto.move_domain, profile.over_cliff)
        {
            return Err((
                "invalid_terrain",
                format!(
                    "'{}' ({:?}) cannot be placed on terrain at ({}, {})",
                    proto.code_name, proto.move_domain, tile.x, tile.y
                ),
            ));
        }
        let area = world.construction_footprint(structure_type, tile);
        let projected_blueprint_overlap = state.is_some_and(|s| {
            s.units.values().any(|u| {
                if s.is_removed(u.id)
                    || u.team != team
                    || u.is_embarked()
                    || u.id == bid
                    || ignore_builders.contains(&u.id)
                {
                    return false;
                }
                std::iter::once(&u.order)
                    .chain(u.order_queue.iter())
                    .any(|ord| {
                        if let UnitOrder::BuildBlueprint {
                            structure_type: bp_type,
                            tile: bp_tile,
                            ..
                        } = *ord
                        {
                            let bp_area = if world.unit_profile(bp_type).is_structure {
                                world
                                    .structure_layout(bp_type)
                                    .blocking(bp_tile, proto.move_domain)
                            } else {
                                world.construction_footprint(bp_type, bp_tile)
                            };
                            bp_area.overlaps(area)
                        } else {
                            false
                        }
                    })
            })
        });
        let blocked = if projected_blueprint_overlap {
            true
        } else if let Some(s) = state
            && s.has_removed_units()
        {
            let site_pos = tile.to_world_center(map.tile_size);
            let radius = proto.radius;
            let blocked_by_unit = world.units().dense_slice().iter().any(|u| {
                if s.is_removed(u.id) || u.is_embarked() {
                    return false;
                }
                if (u.id == bid || ignore_builders.contains(&u.id))
                    && (matches!(
                        world
                            .registry()
                            .unit(u.unit_type)
                            .and_then(|p| p.traits.behavior),
                        Some(rw_types::UnitBehavior::ConsumedBuilder)
                    ) || !u.is_structure)
                {
                    return false;
                }
                if !is_unit_visible(u) {
                    return false;
                }
                if world.occupies_grid(u) {
                    proto.move_domain != MoveDomain::Air && area.overlaps(world.occupied_cells(u))
                } else {
                    (proto.move_domain == MoveDomain::Air) == (u.move_domain == MoveDomain::Air)
                        && u.pos.distance(site_pos) < radius.saturating_add(u.radius)
                }
            });
            blocked_by_unit
                || world.units().dense_slice().iter().any(|raw_u| {
                    if s.is_removed(raw_u.id)
                        || s.fog_state.unit_team(world, raw_u.id) != Some(team)
                        || raw_u.is_embarked()
                        || raw_u.id == bid
                        || ignore_builders.contains(&raw_u.id)
                    {
                        return false;
                    }
                    let u = s.units.get(&raw_u.id).unwrap_or(raw_u);
                    std::iter::once(&u.order)
                        .chain(u.order_queue.iter())
                        .any(|ord| {
                            if let UnitOrder::BuildBlueprint {
                                structure_type: bp_type,
                                tile: bp_tile,
                                ..
                            } = *ord
                            {
                                let bp_area = if world.unit_profile(bp_type).is_structure {
                                    world
                                        .structure_layout(bp_type)
                                        .blocking(bp_tile, proto.move_domain)
                                } else {
                                    world.construction_footprint(bp_type, bp_tile)
                                };
                                bp_area.overlaps(area)
                            } else {
                                false
                            }
                        })
                })
        } else {
            !world.can_place_build_target_ignoring_builders(
                bid,
                structure_type,
                tile,
                ignore_builders,
            )
        };
        if blocked {
            return Err((
                "footprint_blocked",
                format!(
                    "'{}' placement at ({}, {}) is blocked by a unit or queued blueprint",
                    proto.code_name, tile.x, tile.y
                ),
            ));
        }
        return Ok(());
    }

    let map = world.map();
    let area = world.construction_footprint(structure_type, tile);
    if !map.in_bounds(area.min) || !map.in_bounds(area.max) {
        return Err((
            "out_of_bounds",
            format!(
                "footprint at ({}, {}) is outside map bounds ({}x{})",
                tile.x, tile.y, map.width, map.height
            ),
        ));
    }
    if respect_fog && !is_placement_explored(structure_type, tile) {
        return Err((
            "unexplored_territory",
            format!(
                "tile ({}, {}) is unexplored territory under fog-of-war",
                tile.x, tile.y
            ),
        ));
    }
    if profile.requires_resource_node {
        let Some(terrain) = map.tile_at(tile) else {
            return Err((
                "out_of_bounds",
                format!("tile ({}, {}) has no terrain entry", tile.x, tile.y),
            ));
        };
        if !can_place_structure_terrain(terrain, proto.move_domain, true) {
            return Err((
                "requires_resource_node",
                format!(
                    "'{}' must be placed on a ResourceNode tile (tile ({}, {}) is {:?})",
                    proto.code_name, tile.x, tile.y, terrain
                ),
            ));
        }
    } else {
        for cell in area.tiles() {
            let Some(terrain) = map.tile_at(cell) else {
                return Err((
                    "out_of_bounds",
                    format!("tile ({}, {}) has no terrain entry", cell.x, cell.y),
                ));
            };
            if !can_place_structure_terrain(terrain, proto.move_domain, false) {
                return Err((
                    "invalid_terrain",
                    format!(
                        "'{}' ({:?}) cannot be placed on {:?} terrain at ({}, {})",
                        proto.code_name, proto.move_domain, terrain, cell.x, cell.y
                    ),
                ));
            }
            let block_buildings = map
                .tile_index(cell)
                .and_then(|idx| map.block_buildings.get(idx).copied())
                .unwrap_or(false);
            if proto.move_domain != MoveDomain::Air
                && (map.extra_move_cost_at(cell) < 0 || block_buildings)
            {
                return Err((
                    "invalid_terrain",
                    format!(
                        "'{}' ({:?}) cannot be placed on blocked tile ({}, {})",
                        proto.code_name, proto.move_domain, cell.x, cell.y
                    ),
                ));
            }
        }
    }
    if profile.requires_resource_node
        && world.units().dense_slice().iter().any(|u| {
            !state.is_some_and(|s| s.is_removed(u.id))
                && !u.is_embarked()
                && u.resource_tile == Some(tile)
                && is_unit_visible(u)
        })
    {
        return Err((
            "resource_node_occupied",
            format!(
                "resource node at ({}, {}) is already occupied by an extractor",
                tile.x, tile.y
            ),
        ));
    }
    let queued_blueprint_overlap = world.units().dense_slice().iter().any(|raw_u| {
        if state.is_some_and(|s| s.is_removed(raw_u.id)) {
            return false;
        }
        let u = state.and_then(|s| s.units.get(&raw_u.id)).unwrap_or(raw_u);
        if u.team != team || u.is_embarked() || u.is_structure || ignore_builders.contains(&u.id) {
            return false;
        }
        let orders = std::iter::once(&u.order).chain(u.order_queue.iter());
        orders.into_iter().any(|ord| {
            if let UnitOrder::BuildBlueprint {
                structure_type: bp_type,
                tile: bp_tile,
                ..
            } = *ord
            {
                let bp_area = if world.unit_profile(bp_type).is_structure {
                    let bp_layout = world.structure_layout(bp_type);
                    if profile.requires_resource_node {
                        bp_layout.occupied(bp_tile)
                    } else {
                        bp_layout.blocking(bp_tile, proto.move_domain)
                    }
                } else {
                    world.construction_footprint(bp_type, bp_tile)
                };
                bp_area.overlaps(area)
            } else {
                false
            }
        })
    });
    if queued_blueprint_overlap {
        return Err((
            "footprint_blocked",
            format!(
                "tile ({}, {}) overlaps a friendly queued build blueprint footprint",
                tile.x, tile.y
            ),
        ));
    }
    let blocked_by_unit = world.units().dense_slice().iter().any(|u| {
        if state.is_some_and(|s| s.is_removed(u.id)) {
            return false;
        }
        if !world.occupies_grid(u) {
            return false;
        }
        if !is_unit_visible(u) {
            return false;
        }
        let layout = world.structure_layout(u.unit_type);
        let anchor = u
            .resource_tile
            .unwrap_or_else(|| layout.anchor_at(u.pos, map.tile_size));
        let existing_area = if profile.requires_resource_node {
            layout.occupied(anchor)
        } else {
            layout.blocking(anchor, proto.move_domain)
        };
        area.overlaps(existing_area)
    });
    if blocked_by_unit {
        return Err((
            "footprint_blocked",
            format!(
                "tile ({}, {}) overlaps an existing structure footprint",
                tile.x, tile.y
            ),
        ));
    }
    Ok(())
}

/// Validates a parsed [`HeadlessCommand`] against live [`SimWorld`] state before execution so
/// LLMs immediately receive clear diagnostics (`insufficient_credits`, `invalid_terrain`,
/// `unit_cap_reached`, `submerged_only`, `unknown_unit_id`, etc.).
///
/// When `respect_fog` is `true`, enemy unit/structure existence and build-placement occupancy
/// checks are strictly gated by the issuing team's visibility so fogged enemy `UnitId`s and
/// structures cannot be probed.
///
/// `simulated_credits` is keyed by the paying player ID. Future orders are
/// provisional until the target tick. A pending spawn may introduce new
/// handles, so unknown handles can be deferred outside fog-limited views.
///
/// # Errors
/// Returns [`CommandRejection`] describing why the command would fail in `SimWorld`.
pub fn validate_command_pre_execution(
    world: &SimWorld,
    target_tick: Tick,
    cmd: &HeadlessCommand,
    has_pending_spawn: bool,
    simulated_credits: &mut BTreeMap<u8, i32>,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let has_mod_sink = !world.registry().mods.is_empty();
    validate_command_pre_execution_with_mod_sink(
        world,
        target_tick,
        cmd,
        has_pending_spawn,
        simulated_credits,
        respect_fog,
        has_mod_sink,
    )
}

/// Same as [`validate_command_pre_execution`] with explicit `has_mod_sink` awareness for
/// custom scripted abilities.
///
/// # Errors
/// Returns [`CommandRejection`] describing why the command would fail in `SimWorld`.
pub fn validate_command_pre_execution_with_mod_sink(
    world: &SimWorld,
    target_tick: Tick,
    cmd: &HeadlessCommand,
    has_pending_spawn: bool,
    simulated_credits: &mut BTreeMap<u8, i32>,
    respect_fog: bool,
    has_mod_sink: bool,
) -> Result<(), CommandRejection> {
    let mut state = Admission::new(world, has_mod_sink);
    state.credits = std::mem::take(simulated_credits);
    state.has_pending_spawn = has_pending_spawn;
    let mut normalized = cmd.clone();
    let result = if normalized.normalize_selection() {
        state.admit(target_tick, &normalized, respect_fog)
    } else {
        Err(CommandRejection::new(
            "empty_unit_list",
            "command requires at least one unit handle",
        ))
    };
    *simulated_credits = state.credits;
    result
}

#[expect(
    clippy::too_many_lines,
    reason = "per-variant replay command validation across all ReplayCommand variants"
)]
fn validate_replay(
    state: &mut Admission<'_>,
    rc: &ReplayCommand,
    respect_fog: bool,
    has_mod_sink: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    match rc {
        ReplayCommand::SandboxSpawnUnit { .. }
        | ReplayCommand::SandboxSpawnUnitOwned { .. }
        | ReplayCommand::SandboxRevealFog { .. }
        | ReplayCommand::AiDirectiveUpdate { .. }
        | ReplayCommand::SandboxGrantCredits { .. }
        | ReplayCommand::SandboxKillAt { .. }
        | ReplayCommand::SandboxDeleteAt { .. }
        | ReplayCommand::SandboxCloneAt { .. }
        | ReplayCommand::SandboxFinishQueueAt { .. }
        | ReplayCommand::SandboxDropNuke { .. }
        | ReplayCommand::SandboxSetInvincible { .. }
        | ReplayCommand::SandboxSetFreezeAi { .. }
        | ReplayCommand::SandboxBrush { .. }
        | ReplayCommand::SandboxCycleAlliance { .. }
        | ReplayCommand::SandboxSetUnitTeamAt { .. } => Ok(()),
        ReplayCommand::ModularSlotAction {
            team,
            spider,
            slot_index,
            action,
        } => validate_modular_slot_action(
            state,
            *team,
            None,
            *spider,
            *slot_index,
            *action,
            respect_fog,
        ),
        ReplayCommand::SandboxDestroyUnit { unit }
        | ReplayCommand::SandboxCompleteConstruction { unit }
        | ReplayCommand::SandboxSetTeam { unit, .. }
        | ReplayCommand::SandboxSetHealth { unit, .. }
        | ReplayCommand::SandboxStockpileOrdnance { unit, .. } => {
            if state.unit(*unit).is_none() {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("unit handle {unit:?} does not exist"),
                ));
            }
            Ok(())
        }
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
            let team = state
                .fog_state
                .resolve_player_team(world, sc.player)
                .unwrap_or_else(|| resolve_player_team(world, sc.player));
            validate_player_command(
                state,
                team,
                sc.player,
                &sc.command,
                respect_fog,
                has_mod_sink,
            )
        }
        ReplayCommand::MoveSquad { team, units, .. }
        | ReplayCommand::RefineRoute { team, units, .. } => {
            validate_owned_units(state, *team, None, units, false, respect_fog)
        }
        ReplayCommand::UpgradeStructure {
            team,
            structure,
            target_type,
        } => validate_upgrade(state, *team, None, *structure, *target_type, respect_fog),
        ReplayCommand::RevertStructure { team, structure } => {
            validate_revert(state, *team, None, *structure, respect_fog)
        }
        ReplayCommand::SellStructure { team, structure } => {
            validate_sell(state, *team, None, *structure, respect_fog)
        }
        ReplayCommand::SetRallyMode { team, factory, .. } => {
            validate_factory_handle(state, *team, None, *factory, respect_fog)
        }
        ReplayCommand::SetRallyTarget {
            team,
            factory,
            target,
        } => {
            validate_factory_handle(state, *team, None, *factory, respect_fog)?;
            validate_rally_target(state, *team, None, *target, respect_fog)
        }
        ReplayCommand::QueueNukeMissile { team, silo, count } => {
            validate_queue_nuke(state, *team, None, *silo, *count, respect_fog)
        }
        ReplayCommand::QueueAntiNuke {
            team,
            launcher,
            count,
        } => validate_queue_anti_nuke(state, *team, None, *launcher, *count, respect_fog),
        ReplayCommand::SetSubmerged {
            team,
            units,
            submerged,
        } => validate_set_submerged(state, *team, None, units, *submerged, respect_fog),
        ReplayCommand::CancelUpgrade { team, structure }
        | ReplayCommand::CancelConstruction { team, structure } => {
            validate_controllable_unit_handle(
                state,
                *team,
                None,
                *structure,
                "structure",
                respect_fog,
            )
        }
        ReplayCommand::RepairQueued {
            team,
            builders,
            target,
            ..
        } => {
            validate_owned_units(state, *team, None, builders, false, respect_fog)?;
            let Some(t) = state.visible(*team, *target, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("repair target {target:?} does not exist"),
                ));
            };
            if t.team != *team {
                return Err(CommandRejection::new(
                    "wrong_team",
                    format!(
                        "repair target {:?} belongs to team {}, not team {}",
                        target, t.team.0, team.0
                    ),
                ));
            }
            Ok(())
        }
        ReplayCommand::ReclaimQueued { team, builders, .. } => {
            validate_owned_units(state, *team, None, builders, false, respect_fog)
        }
        ReplayCommand::GuardQueued {
            team,
            units,
            target,
            ..
        } => {
            validate_owned_units(state, *team, None, units, false, respect_fog)?;
            if state.visible(*team, *target, respect_fog).is_none() {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("guard target {target:?} does not exist"),
                ));
            }
            Ok(())
        }
        ReplayCommand::LoadTransportQueued {
            team,
            transport,
            passengers,
            ..
        } => {
            validate_controllable_unit_handle(
                state,
                *team,
                None,
                *transport,
                "transport",
                respect_fog,
            )?;
            validate_owned_units(state, *team, None, passengers, false, respect_fog)
        }
        ReplayCommand::UnloadTransportQueued {
            team, transport, ..
        } => validate_controllable_unit_handle(
            state,
            *team,
            None,
            *transport,
            "transport",
            respect_fog,
        ),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "per-variant validation covering credits, terrain, unit caps, submergence, nukes, abilities, and handles"
)]
fn validate_player_command(
    state: &mut Admission<'_>,
    team: TeamId,
    player: PlayerId,
    command: &PlayerCommand,
    respect_fog: bool,
    has_mod_sink: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    match command {
        PlayerCommand::Move { units, .. }
        | PlayerCommand::AttackMove { units, .. }
        | PlayerCommand::Patrol { units, .. }
        | PlayerCommand::Stop { units }
        | PlayerCommand::SetFormation { units, .. }
        | PlayerCommand::SetStance { units, .. }
        | PlayerCommand::MoveSquad { units, .. }
        | PlayerCommand::DesktopMove { units, .. }
        | PlayerCommand::RefineRoute { units, .. } => {
            validate_owned_units(state, team, Some(player), units, false, respect_fog)
        }
        PlayerCommand::AttackAttachment {
            units,
            target,
            slot,
            generation,
            ..
        } => {
            validate_owned_units(state, team, Some(player), units, false, respect_fog)?;
            if !state.is_attachment_target_visible_for(
                Some(player),
                team,
                *target,
                *slot,
                *generation,
            ) {
                return Err(CommandRejection::new(
                    "invalid_target",
                    "No visible hostile installation",
                ));
            }
            Ok(())
        }
        PlayerCommand::BlinkFromSlot {
            spider,
            slot,
            destination,
        } => {
            validate_owned_units(state, team, Some(player), &[*spider], false, respect_fog)?;
            let Some(mut u) = state.unit(*spider).cloned() else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("spider {spider:?} does not exist"),
                ));
            };
            let max_slots = usize::from(world.unit_profile(u.unit_type).max_module_slots).min(6);
            let s_idx = usize::from(*slot);
            if u.under_construction || u.is_embarked() || max_slots == 0 || s_idx >= max_slots {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    "Blink module unavailable",
                ));
            }
            let Some(ab_proto) = world
                .unit_abilities(u.unit_type)
                .find(|a| a.effect_kind() == rw_types::AbilityEffect::Blink)
            else {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    "Blink ability unavailable on unit",
                ));
            };
            if u.modular_slots[s_idx].kind != ModularSlotKind::Blink {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    "Blink module unavailable",
                ));
            }
            let child = &u.modular_slot_children[s_idx];
            let upcoming_clock = upcoming_sim_clock_ms(world);
            if child.cooldown_until_ms > upcoming_clock
                || child.blink_cooldown_until_ms > upcoming_clock
                || child.queued_blink.is_some()
            {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    "Blink module on cooldown or already queued",
                ));
            }
            if respect_fog
                && !state.is_tile_explored_for(
                    Some(player),
                    team,
                    world
                        .map()
                        .clamp_tile(world.map().world_to_tile(*destination)),
                )
            {
                return Err(CommandRejection::new(
                    "unexplored_territory",
                    "Blink destination is unexplored under fog-of-war",
                ));
            }
            let clamped = world.map().clamp_world_pos(*destination);
            let range = ab_proto.range;
            if range > Fixed::ZERO && u.modular_slot_world_pos(s_idx).distance(clamped) > range {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    "Blink destination is out of range",
                ));
            }
            let target_tile = world.map().clamp_tile(world.map().world_to_tile(clamped));
            if !world
                .pathing()
                .is_terrain_passable_ext(target_tile, MoveDomain::Hover, false)
            {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    "Blink destination terrain is impassable",
                ));
            }
            let cost = ab_proto.energy_cost.max(0);
            state.check_cost(u.owner, cost)?;
            state.adjust(u.owner, -cost);
            u.modular_slot_children[s_idx].queued_blink = Some(rw_sim::unit::QueuedModularBlink {
                target: clamped,
                ability_id: ab_proto.id,
            });
            state.units.insert(*spider, u);
            Ok(())
        }
        PlayerCommand::AttackTarget { units, target, .. } => {
            validate_owned_units(state, team, Some(player), units, false, respect_fog)?;
            let Some(t) = state.visible_for(Some(player), team, *target, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("attack target {target:?} does not exist"),
                ));
            };
            if !SimWorld::are_teams_hostile(team, t.team) {
                return Err(CommandRejection::new(
                    if t.team == team {
                        "friendly_target"
                    } else {
                        "non_hostile_target"
                    },
                    format!(
                        "attack target {target:?} belongs to non-hostile team {}",
                        t.team.0
                    ),
                ));
            }
            Ok(())
        }
        PlayerCommand::Guard { units, target }
        | PlayerCommand::GuardQueued { units, target, .. } => {
            validate_owned_units(state, team, Some(player), units, false, respect_fog)?;
            let mut any_mobile_guard = false;
            let mut first_actor_err: Option<CommandRejection> = None;
            for &uid in units {
                let Some(u) = state.unit(uid) else {
                    continue;
                };
                if u.is_embarked() {
                    first_actor_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "unit_embarked",
                            format!("unit {uid:?} is embarked and cannot guard"),
                        )
                    });
                    continue;
                }
                if u.is_structure || u.is_deployed || u.deploy_transition_ticks != 0 {
                    first_actor_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "cannot_guard",
                            format!(
                                "unit {uid:?} is a structure or deployed/transitioning and cannot guard"
                            ),
                        )
                    });
                    continue;
                }
                any_mobile_guard = true;
            }
            if !any_mobile_guard {
                return Err(first_actor_err.unwrap_or_else(|| {
                    CommandRejection::new(
                        "cannot_guard",
                        String::from("none of the specified units can execute a guard order"),
                    )
                }));
            }
            let Some(t) = state.visible_for(Some(player), team, *target, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("guard target {target:?} does not exist"),
                ));
            };
            if t.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("guard target {target:?} is embarked inside a transport"),
                ));
            }
            Ok(())
        }
        PlayerCommand::BuildStructure {
            builders,
            structure_type,
            tile,
            queued,
        } => {
            validate_owned_units(state, team, Some(player), builders, false, respect_fog)?;
            let ignore_builders: &[UnitId] = if *queued { &[] } else { builders };
            let mut valid_builders: Vec<UnitId> = Vec::with_capacity(builders.len());
            let mut first_err: Option<(&'static str, String)> = None;
            for &bid in builders {
                match diagnose_build_placement_with_ignored(
                    world,
                    Some(state),
                    team,
                    Some(player),
                    *structure_type,
                    *tile,
                    Some(bid),
                    respect_fog,
                    *queued,
                    ignore_builders,
                ) {
                    Ok(()) => valid_builders.push(bid),
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            if valid_builders.is_empty() {
                if let Some((code, reason)) = first_err {
                    return Err(CommandRejection::new(code, reason));
                }
                return Err(CommandRejection::new(
                    "builder_cannot_build",
                    String::from("no valid builder available to construct structure"),
                ));
            }
            let bp = UnitOrder::BuildBlueprint {
                structure_type: *structure_type,
                tile: *tile,
                wait_ticks: 0,
            };
            for bid in valid_builders {
                if let Some(mut u) = state.unit(bid).cloned() {
                    if *queued && !matches!(u.order, UnitOrder::Idle) {
                        u.order_queue.push(bp.clone());
                    } else {
                        u.order = bp.clone();
                        u.order_queue.clear();
                    }
                    state.units.insert(bid, u);
                }
            }
            Ok(())
        }
        PlayerCommand::QueueProduction {
            factory,
            unit_type,
            count,
        } => {
            validate_factory_handle(state, team, Some(player), *factory, respect_fog)?;
            let Some(fac) = state.unit(*factory) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("factory {factory:?} does not exist"),
                ));
            };
            let fac_profile = world.unit_profile(fac.unit_type);
            let Some(prod_proto) = world.registry().unit(*unit_type) else {
                return Err(CommandRejection::new(
                    "unknown_unit_type",
                    format!("unknown unit_type {}", unit_type.0),
                ));
            };
            let prod_profile = world.unit_profile(*unit_type);
            if prod_profile.is_structure {
                return Err(CommandRejection::new(
                    "factory_cannot_produce",
                    format!(
                        "'{}' is a structure and cannot be produced by a factory",
                        prod_proto.code_name
                    ),
                ));
            }
            if prod_profile.tech_level > world.max_tech_level() {
                return Err(CommandRejection::new(
                    "tech_level_capped",
                    format!(
                        "'{}' requires tech level {} but this game mode caps tech level at {}",
                        prod_proto.code_name,
                        prod_profile.tech_level,
                        world.max_tech_level()
                    ),
                ));
            }
            if prod_profile.sandbox_only && !world.is_sandbox() {
                return Err(CommandRejection::new(
                    "sandbox_only",
                    format!(
                        "'{}' is a sandbox-only unit and cannot be produced outside sandbox mode",
                        prod_proto.code_name
                    ),
                ));
            }
            if prod_profile.starter_unit_only && !world.can_produce_starter_units() {
                return Err(CommandRejection::new(
                    "starter_unit_only",
                    format!(
                        "'{}' can only be produced in sandbox or experimental_wars mode",
                        prod_proto.code_name
                    ),
                ));
            }
            if world.build_action(fac.unit_type, *unit_type)
                != Some(rw_sim::work::BuildAction::Produce)
            {
                let reason = if fac_profile.can_force_nano_build.contains(unit_type) {
                    format!(
                        "'{}' must be placed via build_structure rather than queued on {:?}",
                        prod_proto.code_name, factory
                    )
                } else {
                    format!(
                        "factory {:?} cannot produce '{}'",
                        factory, prod_proto.code_name
                    )
                };
                return Err(CommandRejection::new("factory_cannot_produce", reason));
            }
            if fac.production_queue.len() >= MAX_PRODUCTION_QUEUE {
                return Err(CommandRejection::new(
                    "production_queue_full",
                    format!(
                        "factory {:?} production queue is full ({}/{})",
                        factory,
                        fac.production_queue.len(),
                        MAX_PRODUCTION_QUEUE
                    ),
                ));
            }
            let cap = world.config().effective_unit_cap();
            let current_with_queues = state.count(fac.owner);
            if current_with_queues >= cap {
                return Err(CommandRejection::new(
                    "unit_cap_reached",
                    format!(
                        "player {} has reached unit cap ({current_with_queues}/{cap})",
                        fac.owner.0
                    ),
                ));
            }
            let queue_room = MAX_PRODUCTION_QUEUE.saturating_sub(fac.production_queue.len());
            let cap_room = usize::try_from(cap - current_with_queues).unwrap_or(usize::MAX);
            let capped_count = usize::from(*count).min(queue_room).min(cap_room);
            let capped_count_i32 = i32::try_from(capped_count).unwrap_or(i32::MAX);
            let unit_cost = prod_proto.cost_credits.max(0);
            state.check_cost(fac.owner, unit_cost)?;
            let affordable = if unit_cost > 0 {
                (state.balance(fac.owner) / unit_cost).min(capped_count_i32)
            } else {
                capped_count_i32
            };
            state.queue(
                fac.clone(),
                *unit_type,
                unit_cost,
                u16::try_from(affordable).unwrap_or(*count),
                false,
            );
            Ok(())
        }
        PlayerCommand::CancelProduction {
            factory,
            slot_index,
        } => {
            validate_controllable_unit_handle(
                state,
                team,
                Some(player),
                *factory,
                "unit",
                respect_fog,
            )?;
            if let Some(unit) = state.unit(*factory).cloned() {
                state.cancel_work_slot(unit, usize::from(*slot_index))?;
            }
            Ok(())
        }
        PlayerCommand::SetRally { factory, .. } | PlayerCommand::SetRallyMode { factory, .. } => {
            validate_factory_handle(state, team, Some(player), *factory, respect_fog)
        }
        PlayerCommand::SetRallyTarget { factory, target } => {
            validate_factory_handle(state, team, Some(player), *factory, respect_fog)?;
            validate_rally_target(state, team, Some(player), *target, respect_fog)
        }
        PlayerCommand::UpgradeStructure {
            structure,
            target_type,
        } => validate_upgrade(
            state,
            team,
            Some(player),
            *structure,
            *target_type,
            respect_fog,
        ),
        PlayerCommand::RevertStructure { structure } => {
            validate_revert(state, team, Some(player), *structure, respect_fog)
        }
        PlayerCommand::SellStructure { structure } => {
            validate_sell(state, team, Some(player), *structure, respect_fog)
        }
        PlayerCommand::CancelUpgrade { structure } => {
            let Some(u) = state.visible_for(Some(player), team, *structure, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("structure {structure:?} does not exist"),
                ));
            };
            check_unit_ownership(state, Some(player), team, *structure, u, "structure")?;
            if u.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("unit {structure:?} is embarked inside a transport"),
                ));
            }
            if let Some(index) = u.production_queue.iter().position(|item| item.is_upgrade) {
                state.cancel(u.clone(), index);
            } else if let Some(upgrade) = u.upgrade {
                let mut unit = u.clone();
                unit.upgrade = None;
                state.adjust(unit.owner, upgrade.paid_credits);
                state.units.insert(unit.id, unit);
            } else {
                return Err(CommandRejection::new(
                    "not_upgrading",
                    format!("unit {structure:?} has no active upgrade to cancel"),
                ));
            }
            Ok(())
        }
        PlayerCommand::CancelConstruction { structure } => {
            let Some(u) = state.visible_for(Some(player), team, *structure, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("structure {structure:?} does not exist"),
                ));
            };
            check_unit_ownership(state, Some(player), team, *structure, u, "structure")?;
            if u.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("unit {structure:?} is embarked inside a transport"),
                ));
            }
            let is_reverting = u.is_structure
                && u.upgrade.is_some_and(|up| {
                    world
                        .unit_profile(u.unit_type)
                        .revert_to
                        .is_some_and(|(b, _)| b == up.target_type)
                });
            if !u.under_construction && !u.is_structure {
                return Err(CommandRejection::new(
                    "not_a_structure",
                    format!("unit {structure:?} is not a structure"),
                ));
            }
            if !u.under_construction && !is_reverting {
                return Err(CommandRejection::new(
                    "not_under_construction",
                    format!("structure {structure:?} is already completed"),
                ));
            }
            if u.under_construction {
                let base = if u.paid_cost > 0 {
                    u.paid_cost
                } else {
                    world.unit_profile(u.unit_type).cumulative_cost
                };
                let owner = u.owner;
                let base_refund = base.max(0);
                let queued_refunds: Vec<(PlayerId, i32)> = if u.work_queue.is_empty() {
                    u.production_queue
                        .iter()
                        .map(|item| (owner, item.paid_credits.max(0)))
                        .collect()
                } else {
                    u.work_queue
                        .iter()
                        .map(|item| (item.payer, item.paid_credits.max(0)))
                        .collect()
                };
                let queued_units = u
                    .production_queue
                    .iter()
                    .filter(|item| !item.is_upgrade)
                    .count();
                state.adjust(owner, base_refund);
                for (payer, refund) in queued_refunds {
                    if refund > 0 {
                        state.adjust(payer, refund);
                    }
                }
                if queued_units > 0 {
                    state.population.insert(
                        owner,
                        state
                            .count(owner)
                            .saturating_sub(u32::try_from(queued_units).unwrap_or(u32::MAX)),
                    );
                }
                state.mark_removed(*structure);
            } else if is_reverting {
                let mut unit = u.clone();
                unit.upgrade = None;
                unit.production_queue.retain(|item| !item.is_upgrade);
                unit.work_queue.retain(|item| {
                    !matches!(
                        item.kind,
                        rw_sim::actions::ActionWorkKind::ProduceUnit {
                            is_upgrade: true,
                            ..
                        }
                    )
                });
                state.units.insert(unit.id, unit);
            }
            Ok(())
        }
        PlayerCommand::Repair { builders, target }
        | PlayerCommand::RepairQueued {
            builders, target, ..
        } => {
            validate_owned_units(state, team, Some(player), builders, false, respect_fog)?;
            let Some(t) = state.visible_for(Some(player), team, *target, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("repair target {target:?} does not exist"),
                ));
            };
            if t.team != team {
                return Err(CommandRejection::new(
                    "wrong_team",
                    format!(
                        "repair target {:?} belongs to team {}, not team {}",
                        target, t.team.0, team.0
                    ),
                ));
            }
            let any_capable = builders.iter().any(|&bid| {
                bid != *target
                    && state
                        .unit(bid)
                        .is_some_and(|b| world.can_repair_target(b, t))
            });
            if !any_capable {
                return Err(CommandRejection::new(
                    "builder_cannot_repair",
                    String::from("none of the specified units can repair the target"),
                ));
            }
            Ok(())
        }
        PlayerCommand::Reclaim { builders, point }
        | PlayerCommand::ReclaimQueued {
            builders, point, ..
        } => {
            validate_owned_units(state, team, Some(player), builders, false, respect_fog)?;
            let any_capable = builders
                .iter()
                .any(|&bid| state.unit(bid).is_some_and(|b| world.can_reclaim_actor(b)));
            if !any_capable {
                return Err(CommandRejection::new(
                    "builder_cannot_reclaim",
                    String::from("none of the specified units can reclaim structures or wrecks"),
                ));
            }
            {
                let wreck_r = Fixed::from_int(3);
                let wreck_raw = u128::from(wreck_r.to_raw().unsigned_abs());
                let wreck_sq = wreck_raw.saturating_mul(wreck_raw);
                let has_wreck_near = world.wrecks().dense_slice().iter().any(|w| {
                    point.distance_sq_raw(w.pos) <= wreck_sq
                        && (!respect_fog || state.is_wreck_visible_for(Some(player), team, w.pos))
                });
                if !has_wreck_near {
                    let mut has_valid_target = false;
                    let mut ally_struct: Option<(UnitId, PlayerId)> = None;
                    for u in world
                        .units()
                        .dense_slice()
                        .iter()
                        .filter_map(|unit| state.unit(unit.id))
                    {
                        if u.is_embarked() {
                            continue;
                        }
                        let on_target = if u.is_structure {
                            world
                                .occupied_cells(u)
                                .contains(world.map().world_to_tile(*point))
                        } else {
                            u.pos.distance(*point) <= u.radius.max(Fixed::from_ratio(1, 2))
                        };
                        if !on_target {
                            continue;
                        }
                        let any_builder_can =
                            builders
                                .iter()
                                .filter_map(|&id| state.unit(id))
                                .any(|builder| {
                                    world.can_reclaim_unit(builder, u)
                                        && (u.team != team || state.controls(player, u))
                                });
                        if any_builder_can {
                            has_valid_target = true;
                            break;
                        }
                        if u.team == team && u.is_structure && ally_struct.is_none() {
                            ally_struct = Some((u.id, u.owner));
                        }
                    }
                    if !has_valid_target && let Some((sid, owner)) = ally_struct {
                        return Err(CommandRejection::new(
                            "not_owned",
                            format!(
                                "structure {sid:?} is owned by player {}, not player {} (shared control unavailable)",
                                owner.0, player.0
                            ),
                        ));
                    }
                }
            }
            Ok(())
        }
        PlayerCommand::PickupPassenger {
            transports,
            passenger,
            ..
        } => {
            validate_owned_units(state, team, Some(player), transports, false, respect_fog)?;
            let Some(p) = state
                .visible_for(Some(player), team, *passenger, respect_fog)
                .cloned()
            else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("passenger {passenger:?} does not exist"),
                ));
            };
            if p.team != team {
                return Err(CommandRejection::new(
                    "wrong_team",
                    format!(
                        "passenger {:?} belongs to team {}, not team {}",
                        passenger, p.team.0, team.0
                    ),
                ));
            }
            if p.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("passenger {passenger:?} is already embarked"),
                ));
            }
            if p.under_construction {
                return Err(CommandRejection::new(
                    "under_construction",
                    format!("passenger {passenger:?} is still under construction"),
                ));
            }
            let mut any_valid = false;
            let mut first_err: Option<CommandRejection> = None;
            for &tid in transports {
                let Some(tr) = state.unit(tid) else {
                    continue;
                };
                let reserved = state.reserved_cargo.get(&tid).copied().unwrap_or(0);
                match validate_boarding_pair(world, state, tid, tr, *passenger, &p, reserved) {
                    Ok(_) => {
                        any_valid = true;
                        break;
                    }
                    Err(err) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
            if !any_valid {
                return Err(first_err.unwrap_or_else(|| {
                    CommandRejection::new(
                        "not_a_transport",
                        format!("none of the specified transports can pick up {passenger:?}"),
                    )
                }));
            }
            Ok(())
        }
        PlayerCommand::ReclaimTarget {
            builders,
            target_wreck,
            target_unit,
            ..
        } => {
            validate_owned_units(state, team, Some(player), builders, false, respect_fog)?;
            let any_capable = builders
                .iter()
                .any(|&bid| state.unit(bid).is_some_and(|b| world.can_reclaim_actor(b)));
            if !any_capable {
                return Err(CommandRejection::new(
                    "builder_cannot_reclaim",
                    String::from("none of the specified units can reclaim structures or wrecks"),
                ));
            }
            if target_wreck.is_none() && target_unit.is_none() {
                return Err(CommandRejection::new(
                    "missing_reclaim_target",
                    String::from("reclaim_target requires target_wreck or target_unit"),
                ));
            }
            if target_wreck.is_some() && target_unit.is_some() {
                return Err(CommandRejection::new(
                    "conflicting_reclaim_target",
                    String::from(
                        "reclaim_target accepts either target_wreck or target_unit, not both",
                    ),
                ));
            }
            if let Some(wid) = target_wreck {
                let Some(wreck) = world.wrecks().get(*wid) else {
                    return Err(CommandRejection::new(
                        "unknown_wreck_id",
                        format!("wreck {wid:?} does not exist"),
                    ));
                };
                if wreck.remaining_credits <= 0 || wreck.decay_ticks == 0 {
                    return Err(CommandRejection::new(
                        "unknown_wreck_id",
                        format!("wreck {wid:?} has already expired"),
                    ));
                }
                if respect_fog && !state.is_wreck_visible_for(Some(player), team, wreck.pos) {
                    return Err(CommandRejection::new(
                        "unknown_wreck_id",
                        format!("wreck {wid:?} is not visible"),
                    ));
                }
            }
            if let Some(uid) = target_unit {
                let Some(target) = state.visible_for(Some(player), team, *uid, respect_fog) else {
                    return Err(CommandRejection::new(
                        "unknown_unit_id",
                        format!("reclaim target {uid:?} does not exist"),
                    ));
                };
                if target.is_embarked() {
                    return Err(CommandRejection::new(
                        "unit_embarked",
                        format!("reclaim target {uid:?} is embarked"),
                    ));
                }
                if target.team == team && !state.controls(player, target) {
                    return Err(CommandRejection::new(
                        "not_owned",
                        format!(
                            "reclaim target {uid:?} is owned by player {}, not player {} (shared control unavailable)",
                            target.owner.0, player.0
                        ),
                    ));
                }
                let can_reclaim_target = builders
                    .iter()
                    .filter_map(|&bid| state.unit(bid))
                    .any(|b| world.can_reclaim_unit(b, target));
                if !can_reclaim_target {
                    return Err(CommandRejection::new(
                        "cannot_reclaim_target",
                        format!("specified builders cannot reclaim target {uid:?}"),
                    ));
                }
            }
            Ok(())
        }
        PlayerCommand::CancelWorkAction { factory, action } => {
            validate_controllable_unit_handle(
                state,
                team,
                Some(player),
                *factory,
                "unit",
                respect_fog,
            )?;
            if let Some(u) = state.unit(*factory) {
                let resolved_action = match *action {
                    rw_types::CancelWorkTarget::Revert => world
                        .unit_profile(u.unit_type)
                        .revert_to
                        .map_or(*action, |(base, _)| {
                            rw_types::CancelWorkTarget::Upgrade(base)
                        }),
                    other => other,
                };
                if !state.cancel_work_action(u.clone(), resolved_action) {
                    return Err(CommandRejection::new(
                        "nothing_to_cancel",
                        format!("unit {factory:?} has no queued {action:?} item to cancel"),
                    ));
                }
            }
            Ok(())
        }
        PlayerCommand::LoadTransport {
            transport,
            passengers,
        }
        | PlayerCommand::LoadTransportQueued {
            transport,
            passengers,
            ..
        } => {
            let Some(tr) = state
                .visible_for(Some(player), team, *transport, respect_fog)
                .cloned()
            else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("transport {transport:?} does not exist"),
                ));
            };
            if tr.team != team {
                return Err(CommandRejection::new(
                    "wrong_team",
                    format!(
                        "transport {:?} belongs to team {}, not team {}",
                        transport, tr.team.0, team.0
                    ),
                ));
            }
            if tr.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("transport {transport:?} is embarked inside another transport"),
                ));
            }
            if tr.under_construction {
                return Err(CommandRejection::new(
                    "under_construction",
                    format!("transport {transport:?} is still under construction"),
                ));
            }
            if !carrier_has_any_capacity(world, &tr) {
                return Err(CommandRejection::new(
                    "not_a_transport",
                    format!("unit {transport:?} has zero transport capacity"),
                ));
            }
            validate_owned_units(state, team, Some(player), passengers, false, respect_fog)?;
            let mut reserved = state.reserved_cargo.get(transport).copied().unwrap_or(0);
            let mut added = Vec::new();
            for &pid in passengers {
                let Some(p) = state.unit(pid) else {
                    continue;
                };
                let cost = validate_boarding_pair(world, state, *transport, &tr, pid, p, reserved)?;
                reserved = reserved.saturating_add(cost);
                added.push(pid);
            }
            let mut carrier = tr;
            state.boarding.extend(&added);
            state.reserved_cargo.insert(*transport, reserved);
            carrier.passengers.extend(added);
            state.units.insert(carrier.id, carrier);
            Ok(())
        }
        PlayerCommand::UnloadTransportNow { transports } => {
            validate_owned_units(state, team, Some(player), transports, false, respect_fog)?;
            let mut eligible = Vec::new();
            let mut first_err: Option<CommandRejection> = None;
            for &tid in transports {
                let Some(tr) = state.unit(tid) else {
                    continue;
                };
                if tr.is_embarked() {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "unit_embarked",
                            format!("transport {tid:?} is embarked inside another transport"),
                        )
                    });
                    continue;
                }
                if tr.under_construction {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "under_construction",
                            format!("transport {tid:?} is still under construction"),
                        )
                    });
                    continue;
                }
                if !carrier_has_any_capacity(world, tr) {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "not_a_transport",
                            format!("unit {tid:?} is not a transport"),
                        )
                    });
                    continue;
                }
                if tr.passengers.is_empty() {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "no_passengers",
                            format!("transport {tid:?} has no embarked passengers to unload"),
                        )
                    });
                    continue;
                }
                if tr.unloading_active {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "already_unloading",
                            format!("transport {tid:?} is already unloading"),
                        )
                    });
                    continue;
                }
                if tr.deploy_transition_ticks != 0 || !unload_terrain_permits(world, tr) {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "boarding_unavailable",
                            format!(
                                "transport {tid:?} cannot begin unloading on current terrain or state"
                            ),
                        )
                    });
                    continue;
                }
                eligible.push(tid);
            }
            if eligible.is_empty() {
                return Err(first_err.unwrap_or_else(|| {
                    CommandRejection::new(
                        "not_a_transport",
                        String::from("no eligible transport to begin unloading"),
                    )
                }));
            }
            for tid in eligible {
                if let Some(mut tr) = state.unit(tid).cloned() {
                    tr.unloading_active = true;
                    state.units.insert(tid, tr);
                }
            }
            Ok(())
        }
        PlayerCommand::CancelUnloadTransport { transports } => {
            validate_owned_units(state, team, Some(player), transports, false, respect_fog)?;
            let mut eligible = Vec::new();
            let mut first_err: Option<CommandRejection> = None;
            for &tid in transports {
                let Some(tr) = state.unit(tid) else {
                    continue;
                };
                if tr.is_embarked() {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "unit_embarked",
                            format!("transport {tid:?} is embarked inside another transport"),
                        )
                    });
                    continue;
                }
                if tr.under_construction {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "under_construction",
                            format!("transport {tid:?} is still under construction"),
                        )
                    });
                    continue;
                }
                if !carrier_has_any_capacity(world, tr) {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "not_a_transport",
                            format!("unit {tid:?} is not a transport"),
                        )
                    });
                    continue;
                }
                if !tr.unloading_active && !matches!(tr.order, UnitOrder::UnloadAt { .. }) {
                    first_err.get_or_insert_with(|| {
                        CommandRejection::new(
                            "not_unloading",
                            format!("transport {tid:?} is not currently unloading"),
                        )
                    });
                    continue;
                }
                eligible.push(tid);
            }
            if eligible.is_empty() {
                return Err(first_err.unwrap_or_else(|| {
                    CommandRejection::new(
                        "not_unloading",
                        String::from("no transport is currently unloading"),
                    )
                }));
            }
            for tid in eligible {
                if let Some(mut tr) = state.unit(tid).cloned() {
                    tr.unloading_active = false;
                    if matches!(tr.order, UnitOrder::UnloadAt { .. }) {
                        tr.order = UnitOrder::Idle;
                    }
                    state.units.insert(tid, tr);
                }
            }
            Ok(())
        }
        PlayerCommand::UnloadTransport { transport, .. }
        | PlayerCommand::UnloadTransportQueued { transport, .. } => {
            let Some(tr) = state.visible_for(Some(player), team, *transport, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("transport {transport:?} does not exist"),
                ));
            };
            check_unit_ownership(state, Some(player), team, *transport, tr, "transport")?;
            if tr.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("transport {transport:?} is embarked inside another transport"),
                ));
            }
            if tr.under_construction {
                return Err(CommandRejection::new(
                    "under_construction",
                    format!("transport {transport:?} is still under construction"),
                ));
            }
            if !carrier_has_any_capacity(world, tr) {
                return Err(CommandRejection::new(
                    "not_a_transport",
                    format!("unit {transport:?} is not a transport"),
                ));
            }
            Ok(())
        }
        PlayerCommand::UseAbility {
            units,
            ability,
            target_point,
            ..
        } => {
            validate_owned_units(state, team, Some(player), units, false, respect_fog)?;
            let Some(ab_proto) = world.ability(*ability) else {
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    format!("unknown ability id {}", ability.0),
                ));
            };
            let is_launch_nuke = ab_proto.effect_kind() == rw_types::AbilityEffect::LaunchNuke;
            let mut casters = Vec::new();
            let mut seen_units = BTreeSet::<UnitId>::new();
            let mut reserved_nukes = BTreeMap::<UnitId, u16>::new();
            let mut costs = BTreeMap::<PlayerId, i32>::new();
            let mut any_precondition_failed = false;
            let mut on_cooldown = false;
            for &uid in units {
                if !seen_units.insert(uid) {
                    continue;
                }
                if let Some(u) = state.unit(uid)
                    && !u.under_construction
                    && !u.is_embarked()
                    && let Some(slot) = world
                        .unit_abilities(u.unit_type)
                        .position(|ab| ab.id == *ability)
                {
                    if ability_off_cooldown(world, u, slot, ab_proto)
                        && (is_launch_nuke || !state.casts.contains(&(uid, *ability)))
                    {
                        let nuke_stock_ok = !is_launch_nuke
                            || u.stored_nukes > reserved_nukes.get(&uid).copied().unwrap_or(0);
                        if nuke_stock_ok
                            && can_activate_ability_for_unit(
                                world,
                                Some(state),
                                team,
                                Some(player),
                                u,
                                ab_proto,
                                *target_point,
                                has_mod_sink,
                                respect_fog,
                            )
                        {
                            casters.push(uid);
                            if is_launch_nuke {
                                let count = reserved_nukes.entry(uid).or_default();
                                *count = count.saturating_add(1);
                            }
                            let cost = costs.entry(u.owner).or_default();
                            *cost =
                                cost.checked_add(ab_proto.energy_cost.max(0))
                                    .ok_or_else(|| {
                                        CommandRejection::new(
                                            "insufficient_credits",
                                            "group cost exceeds wallet limit",
                                        )
                                    })?;
                        } else {
                            any_precondition_failed = true;
                        }
                    } else {
                        on_cooldown = true;
                    }
                }
            }
            if casters.is_empty() {
                if any_precondition_failed {
                    return Err(CommandRejection::new(
                        "ability_precondition_failed",
                        format!(
                            "ability '{}' preconditions are not met for the specified unit(s)",
                            ab_proto.code_name
                        ),
                    ));
                }
                if on_cooldown {
                    return Err(CommandRejection::new(
                        "ability_on_cooldown",
                        format!("ability '{}' is currently on cooldown", ab_proto.code_name),
                    ));
                }
                return Err(CommandRejection::new(
                    "ability_unavailable",
                    format!(
                        "none of the specified units have ability '{}'",
                        ab_proto.code_name
                    ),
                ));
            }
            for (&owner, &cost) in &costs {
                state.check_cost(owner, cost)?;
            }
            for (owner, cost) in costs {
                state.adjust(owner, -cost);
            }
            if is_launch_nuke {
                let target_pt = target_point.unwrap_or(Vec2Fx::ZERO);
                for (cid, used) in reserved_nukes {
                    if let Some(mut u) = state.unit(cid).cloned() {
                        u.stored_nukes = u.stored_nukes.saturating_sub(used);
                        for _ in 0..used {
                            u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                0,
                                rw_sim::actions::ActionWorkKind::LaunchNuke {
                                    target: target_pt,
                                    weapon_id: rw_types::WeaponId(0),
                                },
                                0,
                                u.owner,
                                1.0_f32 / 210.0_f32,
                                true,
                                true,
                                false,
                            ));
                        }
                        state.units.insert(cid, u);
                    }
                }
            } else {
                use rw_types::AbilityEffect as E;
                let ab_cost = ab_proto.energy_cost.max(0);
                let upcoming_clock = upcoming_sim_clock_ms(world);
                for &cid in &casters {
                    if let Some(mut u) = state.unit(cid).cloned() {
                        let profile = world.unit_profile(u.unit_type);
                        let mut modified = false;
                        match ab_proto.effect_kind() {
                            E::InstallBlink => {
                                u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                    0,
                                    rw_sim::actions::ActionWorkKind::InstallBlink,
                                    ab_cost,
                                    u.owner,
                                    0.001_f32,
                                    false,
                                    true,
                                    false,
                                ));
                                modified = true;
                            }
                            E::BugBeeExplode => {
                                u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                    0,
                                    rw_sim::actions::ActionWorkKind::BugBeeExplode {
                                        ability_id: *ability,
                                    },
                                    ab_cost,
                                    u.owner,
                                    0.016_666_668_f32,
                                    false,
                                    true,
                                    false,
                                ));
                                modified = true;
                            }
                            E::SpawnPods => {
                                if let Some(pt) = *target_point {
                                    let payload = ab_proto
                                        .spawn_unit
                                        .as_deref()
                                        .and_then(|code| world.registry().unit_by_code_name(code))
                                        .map_or(UnitTypeId(0), |p| p.id);
                                    let count = ab_proto.spawn_count.unwrap_or(1);
                                    u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                        0,
                                        rw_sim::actions::ActionWorkKind::LaunchScoutPod {
                                            target: pt,
                                            payload,
                                            count,
                                            ability_id: *ability,
                                            cooldown_ms: 0,
                                        },
                                        ab_cost,
                                        u.owner,
                                        0.01_f32,
                                        false,
                                        true,
                                        true,
                                    ));
                                    modified = true;
                                }
                            }
                            E::Blink => {
                                if let Some(dest) = *target_point {
                                    let clamped = world.map().clamp_world_pos(dest);
                                    if profile.max_module_slots > 0 {
                                        let max_slots =
                                            usize::from(profile.max_module_slots).min(6);
                                        let slot_opt = (0..max_slots)
                                            .find(|&idx| {
                                                u.modular_slots[idx].kind == ModularSlotKind::Blink
                                                    && u.modular_slot_work[idx].completed
                                                    && u.modular_slot_children[idx]
                                                        .queued_blink
                                                        .is_none()
                                                    && u.modular_slot_children[idx]
                                                        .cooldown_until_ms
                                                        <= upcoming_clock
                                                    && u.modular_slot_children[idx]
                                                        .blink_cooldown_until_ms
                                                        <= upcoming_clock
                                            })
                                            .or_else(|| {
                                                (0..max_slots).find(|&idx| {
                                                    u.modular_slots[idx].kind
                                                        == ModularSlotKind::Blink
                                                        && !u.modular_slot_work[idx].completed
                                                        && u.modular_slot_children[idx]
                                                            .queued_blink
                                                            .is_none()
                                                        && u.modular_slot_children[idx]
                                                            .cooldown_until_ms
                                                            <= upcoming_clock
                                                        && u.modular_slot_children[idx]
                                                            .blink_cooldown_until_ms
                                                            <= upcoming_clock
                                                })
                                            });
                                        if let Some(s_idx) = slot_opt {
                                            u.modular_slot_children[s_idx].queued_blink =
                                                Some(rw_sim::unit::QueuedModularBlink {
                                                    target: clamped,
                                                    ability_id: *ability,
                                                });
                                            modified = true;
                                        }
                                    } else {
                                        u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                            0,
                                            rw_sim::actions::ActionWorkKind::CastBlink {
                                                target: clamped,
                                                ability_id: *ability,
                                                cooldown_ms: 0,
                                                is_modular: false,
                                            },
                                            ab_cost,
                                            u.owner,
                                            0.01_f32,
                                            true,
                                            true,
                                            true,
                                        ));
                                        modified = true;
                                    }
                                }
                            }
                            E::DeployToggle if profile.can_deploy => {
                                let next_deployed = !u.is_deployed;
                                let duration = if next_deployed {
                                    profile.effective_deploy_ticks()
                                } else {
                                    profile.effective_undeploy_ticks()
                                };
                                if duration > 0 {
                                    let deploy_cancelable = world
                                        .registry()
                                        .unit(u.unit_type)
                                        .is_none_or(|pr| pr.traits.footprint_tiles.is_none());
                                    u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                        0,
                                        rw_sim::actions::ActionWorkKind::DeployConvert {
                                            target_deployed: next_deployed,
                                        },
                                        ab_cost,
                                        u.owner,
                                        1.0_f32 / f32::from(duration.max(1)),
                                        profile.deploy_uses_factory_speed,
                                        deploy_cancelable,
                                        next_deployed,
                                    ));
                                    modified = true;
                                }
                            }
                            E::Transform => {
                                let to_air = u.move_domain != MoveDomain::Air;
                                u.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                                    0,
                                    rw_sim::actions::ActionWorkKind::TransformConvert {
                                        target_air: to_air,
                                    },
                                    ab_cost,
                                    u.owner,
                                    0.01_f32,
                                    false,
                                    true,
                                    true,
                                ));
                                modified = true;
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
                                let kind = match ab_proto.effect_kind() {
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
                                if let Some(empty_idx) = (0..max_slots).find(|&idx| {
                                    !u.modular_slots[idx].is_occupied()
                                        && u.modular_slot_children[idx].cooldown_until_ms
                                            <= upcoming_clock
                                }) {
                                    u.modular_slots[empty_idx] =
                                        rw_sim::ModularSlotState::installed(kind, ab_cost);
                                    u.modular_slot_work[empty_idx] =
                                        rw_sim::ModularSlotWork::starting();
                                    u.modular_slot_children[empty_idx].reset_module_runtime_state();
                                    u.sync_modular_slot_summary();
                                    modified = true;
                                }
                            }
                            E::ModularUpgradeSmallGunT2
                            | E::ModularUpgradeTurretT2
                            | E::ModularUpgradeAaTurretT2
                            | E::ModularUpgradeAaFlak
                            | E::ModularUpgradeFabricatorT2
                                if profile.max_module_slots > 0 =>
                            {
                                let target_kind = match ab_proto.effect_kind() {
                                    E::ModularUpgradeSmallGunT2 => ModularSlotKind::SmallGunT2,
                                    E::ModularUpgradeTurretT2 => ModularSlotKind::GunTurretT2,
                                    E::ModularUpgradeAaTurretT2 => ModularSlotKind::AaTurretT2,
                                    E::ModularUpgradeAaFlak => ModularSlotKind::AaFlak,
                                    _ => ModularSlotKind::FabricatorT2,
                                };
                                let max_slots = usize::from(profile.max_module_slots).min(6);
                                if let Some(req) = target_kind.required_base_slot()
                                    && let Some(slot_idx) = (0..max_slots)
                                        .find(|&idx| {
                                            u.modular_slots[idx].kind == req
                                                && u.modular_slot_work[idx].completed
                                                && u.modular_slot_children[idx]
                                                    .work_queue
                                                    .is_empty()
                                                && u.modular_slot_children[idx].cooldown_until_ms
                                                    <= upcoming_clock
                                        })
                                        .or_else(|| {
                                            (0..max_slots).find(|&idx| {
                                                u.modular_slots[idx].kind == req
                                                    && !u.modular_slot_work[idx].completed
                                                    && u.modular_slot_children[idx]
                                                        .work_queue
                                                        .is_empty()
                                                    && u.modular_slot_children[idx]
                                                        .cooldown_until_ms
                                                        <= upcoming_clock
                                            })
                                        })
                                {
                                    u.modular_slot_children[slot_idx].work_queue.push(
                                        rw_sim::ModularSlotQueueItem {
                                            kind: rw_sim::ModularSlotQueueKind::Upgrade(
                                                target_kind,
                                            ),
                                            paid_credits: ab_cost,
                                            progress_bits: 0,
                                        },
                                    );
                                    u.modular_slot_work[slot_idx].pending_action = Some(
                                        rw_sim::ModularSlotPendingAction::Upgrade(target_kind),
                                    );
                                    u.sync_modular_slot_summary();
                                    modified = true;
                                }
                            }
                            _ => {}
                        }
                        if modified {
                            state.units.insert(cid, u);
                        }
                    }
                }
                if ab_proto.cooldown_ticks > 0
                    || matches!(
                        ab_proto.effect_kind(),
                        E::InstallBlink
                            | E::Blink
                            | E::BugBeeExplode
                            | E::SpawnPods
                            | E::DeployToggle
                            | E::Transform
                    )
                {
                    state
                        .casts
                        .extend(casters.into_iter().map(|id| (id, *ability)));
                }
            }
            Ok(())
        }
        PlayerCommand::QueueNukeMissile { silo, count } => {
            validate_queue_nuke(state, team, Some(player), *silo, *count, respect_fog)
        }
        PlayerCommand::LaunchNuke { silo, target } => {
            if !(world.nukes_allowed() && world.config().nukes_enabled) {
                return Err(CommandRejection::new(
                    "nukes_disabled",
                    String::from("nuclear launches are disabled in this match"),
                ));
            }
            let Some(u) = state.visible_for(Some(player), team, *silo, respect_fog) else {
                return Err(CommandRejection::new(
                    "unknown_unit_id",
                    format!("silo {silo:?} does not exist"),
                ));
            };
            check_unit_ownership(state, Some(player), team, *silo, u, "silo")?;
            if u.is_embarked() {
                return Err(CommandRejection::new(
                    "unit_embarked",
                    format!("silo {silo:?} is embarked inside a transport"),
                ));
            }
            if u.under_construction {
                return Err(CommandRejection::new(
                    "under_construction",
                    format!("silo {silo:?} is still under construction"),
                ));
            }
            if world.unit_profile(u.unit_type).nuke_spec.is_none() {
                return Err(CommandRejection::new(
                    "not_a_nuke_silo",
                    format!("unit {silo:?} is not a nuclear missile silo"),
                ));
            }
            if u.stored_nukes == 0 {
                return Err(CommandRejection::new(
                    "no_stored_nukes",
                    format!("silo {silo:?} has 0 stored nuclear warheads"),
                ));
            }
            validate_nuke_launch_target_range(world, u, *target, None)?;
            let mut unit = u.clone();
            unit.stored_nukes = unit.stored_nukes.saturating_sub(1);
            unit.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                0,
                rw_sim::actions::ActionWorkKind::LaunchNuke {
                    target: *target,
                    weapon_id: rw_types::WeaponId(0),
                },
                0,
                unit.owner,
                1.0_f32 / 210.0_f32,
                true,
                true,
                false,
            ));
            state.units.insert(unit.id, unit);
            Ok(())
        }
        PlayerCommand::QueueAntiNuke { launcher, count } => {
            validate_queue_anti_nuke(state, team, Some(player), *launcher, *count, respect_fog)
        }
        PlayerCommand::SetSubmerged { units, submerged } => {
            validate_set_submerged(state, team, Some(player), units, *submerged, respect_fog)
        }
        PlayerCommand::TeamPing { .. } | PlayerCommand::AiDirectiveUpdate { .. } => Ok(()),
        PlayerCommand::SetShareOptOut { opt_out } => {
            state.opt_out.insert(player, *opt_out);
            Ok(())
        }
        PlayerCommand::Surrender => {
            if !state.fog_state.player_can_surrender(world, player) {
                return Err(CommandRejection::new(
                    "ineligible_surrender",
                    "player has no units to surrender",
                ));
            }
            state.surrendered.insert(player);
            Ok(())
        }
        PlayerCommand::ModularSlotAction {
            unit,
            slot_index,
            action,
        } => validate_modular_slot_action(
            state,
            team,
            Some(player),
            *unit,
            *slot_index,
            *action,
            respect_fog,
        ),
    }
}

fn check_unit_ownership(
    state: &Admission<'_>,
    player: Option<PlayerId>,
    team: TeamId,
    uid: UnitId,
    u: &UnitState,
    label: &str,
) -> Result<(), CommandRejection> {
    if u.team != team {
        return Err(CommandRejection::new(
            "wrong_team",
            format!(
                "{label} {uid:?} belongs to team {}, not team {}",
                u.team.0, team.0
            ),
        ));
    }
    if let Some(p) = player
        && !state.controls(p, u)
    {
        return Err(CommandRejection::new(
            "not_owned",
            format!(
                "{label} {uid:?} is owned by player {}, not player {} (shared control unavailable)",
                u.owner.0, p.0
            ),
        ));
    }
    Ok(())
}

fn validate_owned_units(
    state: &Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    units: &[UnitId],
    allow_empty: bool,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    if !allow_empty && units.is_empty() {
        return Err(CommandRejection::new(
            "empty_unit_list",
            String::from("command requires at least one unit handle"),
        ));
    }
    for &uid in units {
        let Some(u) = state.visible_for(player, team, uid, respect_fog) else {
            return Err(CommandRejection::new(
                "unknown_unit_id",
                format!("unit handle {uid:?} does not exist"),
            ));
        };
        check_unit_ownership(state, player, team, uid, u, "unit")?;
    }
    Ok(())
}

fn validate_rally_target(
    state: &Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    target: UnitId,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let Some(t) = state.visible_for(player, team, target, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("rally target {target:?} does not exist"),
        ));
    };
    if t.team != team {
        return Err(CommandRejection::new(
            "wrong_team",
            format!(
                "rally target {:?} belongs to team {}, not team {}",
                target, t.team.0, team.0
            ),
        ));
    }
    if t.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("rally target {target:?} is embarked inside a transport"),
        ));
    }
    Ok(())
}

fn validate_controllable_unit_handle(
    state: &Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    unit: UnitId,
    label: &str,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let Some(u) = state.visible_for(player, team, unit, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("{label} handle {unit:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, unit, u, label)?;
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("{label} {unit:?} is embarked inside a transport"),
        ));
    }
    if !state.world.can_admit_queued_work(u) {
        return Err(CommandRejection::new(
            "under_construction",
            format!("{label} {unit:?} is still under construction"),
        ));
    }
    Ok(())
}

fn validate_factory_handle(
    state: &Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    factory: UnitId,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    let Some(u) = state.visible_for(player, team, factory, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("factory handle {factory:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, factory, u, "factory")?;
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "factory_cannot_produce",
            format!("factory {factory:?} is embarked inside a transport"),
        ));
    }
    if !world.can_admit_queued_work(u) {
        return Err(CommandRejection::new(
            "under_construction",
            format!("factory {factory:?} is still under construction"),
        ));
    }
    let fac_profile = world.unit_profile(u.unit_type);
    if fac_profile.can_produce.is_empty()
        && !matches!(
            fac_profile.role,
            UnitRole::Factory | UnitRole::CommandCenter
        )
    {
        let name = world
            .registry()
            .unit(u.unit_type)
            .map_or("unit", |p| p.code_name.as_str());
        return Err(CommandRejection::new(
            "factory_cannot_produce",
            format!("'{name}' ({factory:?}) is not a factory or unit producer"),
        ));
    }
    Ok(())
}

fn validate_upgrade(
    state: &mut Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    structure: UnitId,
    target_type: UnitTypeId,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    let Some(u) = state.visible_for(player, team, structure, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("structure {structure:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, structure, u, "structure")?;
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("structure {structure:?} is embarked inside a transport"),
        ));
    }
    if !world.can_admit_queued_work(u) {
        return Err(CommandRejection::new(
            "under_construction",
            format!("structure {structure:?} is still under construction"),
        ));
    }
    if u.upgrade.is_some() || u.production_queue.iter().any(|item| item.is_upgrade) {
        return Err(CommandRejection::new(
            "already_upgrading",
            format!("structure {structure:?} is already upgrading"),
        ));
    }
    let profile = world.unit_profile(u.unit_type);
    if !profile.upgrade_to.contains(&target_type) {
        let target_name = world
            .registry()
            .unit(target_type)
            .map_or("unknown", |p| p.code_name.as_str());
        return Err(CommandRejection::new(
            "invalid_upgrade_target",
            format!("structure {structure:?} cannot upgrade to '{target_name}'"),
        ));
    }
    let target_tech = world.unit_profile(target_type).tech_level;
    if target_tech > world.max_tech_level() {
        return Err(CommandRejection::new(
            "tech_level_capped",
            format!(
                "upgrade target tech level {target_tech} exceeds mode cap {}",
                world.max_tech_level()
            ),
        ));
    }
    let cost = world
        .registry()
        .unit(target_type)
        .map_or(0, |p| p.cost_credits.max(0));
    if u.production_queue.len() >= MAX_PRODUCTION_QUEUE {
        return Err(CommandRejection::new(
            "production_queue_full",
            "upgrade queue is full",
        ));
    }
    state.check_cost(u.owner, cost)?;
    state.queue(u.clone(), target_type, cost, 1, true);
    Ok(())
}

fn validate_revert(
    state: &mut Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    structure: UnitId,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    let Some(u) = state
        .visible_for(player, team, structure, respect_fog)
        .cloned()
    else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("structure {structure:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, structure, &u, "structure")?;
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("structure {structure:?} is embarked inside a transport"),
        ));
    }
    if u.under_construction {
        return Err(CommandRejection::new(
            "under_construction",
            format!("structure {structure:?} is still under construction"),
        ));
    }
    if u.upgrade.is_some() || u.production_queue.iter().any(|item| item.is_upgrade) {
        return Err(CommandRejection::new(
            "already_upgrading",
            format!("structure {structure:?} is already upgrading or reverting"),
        ));
    }
    if u.production_queue.len() >= MAX_PRODUCTION_QUEUE {
        return Err(CommandRejection::new(
            "production_queue_full",
            "revert queue is full",
        ));
    }
    let profile = world.unit_profile(u.unit_type);
    let Some((base_type, _)) = profile.revert_to else {
        return Err(CommandRejection::new(
            "cannot_revert",
            format!("structure {structure:?} has no revert target tier"),
        ));
    };
    let rules = world.work_rules(u.unit_type);
    let rate = (profile.revert_ticks == 0)
        .then(|| {
            rules
                .revert_rate
                .or_else(|| rules.revert_seconds.map(|s| 1.0 / (s * 60.0)))
                .filter(|&r| (0.000_001..=1.0).contains(&r))
        })
        .flatten();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "revert duration fits positive u32 tick range"
    )]
    let revert_ticks = rate.map_or(profile.revert_ticks, |r| {
        (1.0_f32 / r).ceil().max(1.0) as u32
    });
    if revert_ticks == 0 {
        let mut unit = u;
        unit.unit_type = base_type;
        state.units.insert(unit.id, unit);
    } else {
        let mut unit = u;
        unit.production_queue.push(rw_sim::ProductionItem {
            unit_type: base_type,
            paid_credits: 0,
            progress_ticks: 0,
            total_ticks: revert_ticks,
            is_upgrade: true,
            progress_bits: rate.map(|_| 0),
        });
        unit.upgrade = Some(rw_sim::UpgradeState {
            target_type: base_type,
            paid_credits: 0,
            progress_ticks: 0,
            total_ticks: revert_ticks,
        });
        #[expect(
            clippy::cast_precision_loss,
            reason = "revert duration fits binary32 mantissa"
        )]
        let r = rate.unwrap_or_else(|| 1.0_f32 / (revert_ticks.max(1) as f32));
        unit.work_queue.push(rw_sim::actions::ActionWorkItem::new(
            0,
            rw_sim::actions::ActionWorkKind::ProduceUnit {
                unit_type: base_type,
                is_upgrade: true,
            },
            0,
            unit.owner,
            r,
            false,
            true,
            false,
        ));
        state.units.insert(unit.id, unit);
    }
    Ok(())
}

fn validate_sell(
    state: &mut Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    structure: UnitId,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    let Some(u) = state.visible_for(player, team, structure, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("structure {structure:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, structure, u, "structure")?;
    if !u.is_structure {
        return Err(CommandRejection::new(
            "not_a_structure",
            format!("unit {structure:?} is not a sellable structure"),
        ));
    }
    let (total_refund, _) = world.sale_quote(u);
    let queued = u
        .production_queue
        .iter()
        .filter(|item| !item.is_upgrade)
        .count();
    let owner = u.owner;
    if u.work_queue.is_empty() {
        state.adjust(owner, total_refund);
    } else {
        let mut per_payer: Vec<(PlayerId, i32)> = u
            .work_queue
            .iter()
            .filter(|item| item.paid_credits > 0)
            .map(|item| (item.payer, item.paid_credits))
            .collect();
        for child in &u.modular_slot_children {
            for item in &child.work_queue {
                if item.paid_credits > 0 {
                    per_payer.push((owner, item.paid_credits));
                }
            }
        }
        let queued_total: i32 = per_payer
            .iter()
            .fold(0_i32, |acc, (_, amt)| acc.saturating_add(*amt));
        let base_refund = total_refund.saturating_sub(queued_total).max(0);
        if base_refund > 0 {
            state.adjust(owner, base_refund);
        }
        for (payer, amt) in per_payer {
            state.adjust(payer, amt);
        }
    }
    state.population.insert(
        owner,
        state
            .count(owner)
            .saturating_sub(u32::try_from(queued).unwrap_or(u32::MAX)),
    );
    state.mark_removed(structure);
    Ok(())
}

fn validate_queue_nuke(
    state: &mut Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    silo: UnitId,
    count: u16,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    if !(world.nukes_allowed() && world.config().nukes_enabled) {
        return Err(CommandRejection::new(
            "nukes_disabled",
            String::from("nuclear warhead production is disabled in this match"),
        ));
    }
    let Some(u) = state.visible_for(player, team, silo, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("silo {silo:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, silo, u, "silo")?;
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("silo {silo:?} is embarked inside a transport"),
        ));
    }
    if !world.can_admit_queued_work(u) {
        return Err(CommandRejection::new(
            "under_construction",
            format!("silo {silo:?} is still under construction"),
        ));
    }
    let Some(spec) = world.unit_profile(u.unit_type).nuke_spec else {
        return Err(CommandRejection::new(
            "not_a_nuke_silo",
            format!("unit {silo:?} is not a nuclear missile silo"),
        ));
    };
    let occupied = u.stored_nukes.saturating_add(u.nuke_build_queue);
    if occupied >= spec.max_stored {
        return Err(CommandRejection::new(
            "ordnance_storage_full",
            format!(
                "silo {:?} is at max warhead capacity ({}/{})",
                silo, occupied, spec.max_stored
            ),
        ));
    }
    let cost = spec.missile_cost.max(0);
    state.check_cost(u.owner, cost)?;
    let room = spec.max_stored.saturating_sub(occupied).min(count);
    let affordable = if cost > 0 {
        (state.balance(u.owner) / cost).min(i32::from(room))
    } else {
        i32::from(room)
    };
    let added = u16::try_from(affordable).unwrap_or(room);
    let mut unit = u.clone();
    unit.nuke_build_queue = unit.nuke_build_queue.saturating_add(added);
    #[expect(
        clippy::cast_precision_loss,
        reason = "ordnance build duration fits exact binary32 range"
    )]
    let rate = 1.0_f32 / (spec.build_ticks.max(1) as f32);
    for _ in 0..added {
        unit.work_queue.push(rw_sim::actions::ActionWorkItem::new(
            0,
            rw_sim::actions::ActionWorkKind::BuildNuke,
            cost,
            unit.owner,
            rate,
            false,
            true,
            false,
        ));
    }
    state.adjust(unit.owner, -cost.saturating_mul(affordable));
    state.units.insert(unit.id, unit);
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "handles standalone anti-nuke launchers and per-slot modular spider projection atomically"
)]
fn validate_queue_anti_nuke(
    state: &mut Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    launcher: UnitId,
    count: u16,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    if !(world.nukes_allowed() && world.config().nukes_enabled) {
        return Err(CommandRejection::new(
            "nukes_disabled",
            String::from("anti-nuke interceptor production is disabled in this match"),
        ));
    }
    let Some(u) = state.visible_for(player, team, launcher, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("anti-nuke launcher {launcher:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, launcher, u, "anti-nuke launcher")?;
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("anti-nuke launcher {launcher:?} is embarked inside a transport"),
        ));
    }
    if !world.can_admit_queued_work(u) {
        return Err(CommandRejection::new(
            "under_construction",
            format!("anti-nuke launcher {launcher:?} is still under construction"),
        ));
    }
    let spec_opt = world
        .unit_profile(u.unit_type)
        .anti_nuke_spec
        .or(if u.modular_has_anti_nuke {
            Some(rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC)
        } else {
            None
        });
    let Some(spec) = spec_opt else {
        return Err(CommandRejection::new(
            "not_an_anti_nuke",
            format!("unit {launcher:?} has no anti-nuke interceptor launcher"),
        ));
    };
    let profile = world.unit_profile(u.unit_type);
    let cost = spec.interceptor_cost.max(0);
    if profile.max_module_slots > 0 {
        let max_slots = usize::from(profile.max_module_slots).min(6);
        let clock_ms = upcoming_sim_clock_ms(world);
        let mut unit = u.clone();
        let mut queued_any = 0_u16;
        for _ in 0..count {
            let chosen_slot = (0..max_slots).find(|&s_idx| {
                unit.modular_slots[s_idx].kind == ModularSlotKind::AntiNuke
                    && unit.modular_slot_work[s_idx].completed
                    && unit.modular_slot_children[s_idx].cooldown_until_ms <= clock_ms
                    && {
                        let q = u16::try_from(
                            unit.modular_slot_children[s_idx]
                                .work_queue
                                .iter()
                                .filter(|i| {
                                    i.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor
                                })
                                .count(),
                        )
                        .unwrap_or(0);
                        unit.modular_slot_children[s_idx]
                            .stored_interceptors
                            .saturating_add(q)
                            < spec.max_stored
                    }
            });
            let Some(s_idx) = chosen_slot else {
                if queued_any == 0 {
                    return Err(CommandRejection::new(
                        "ordnance_storage_full",
                        format!(
                            "anti-nuke launcher {launcher:?} has no slot below interceptor capacity"
                        ),
                    ));
                }
                break;
            };
            if queued_any == 0 {
                state.check_cost(unit.owner, cost)?;
            } else if state.balance(unit.owner) < cost {
                break;
            }
            state.adjust(unit.owner, -cost);
            unit.modular_slot_children[s_idx]
                .work_queue
                .push(rw_sim::ModularSlotQueueItem {
                    kind: rw_sim::ModularSlotQueueKind::BuildInterceptor,
                    paid_credits: cost,
                    progress_bits: 0,
                });
            queued_any = queued_any.saturating_add(1);
        }
        unit.sync_modular_slot_summary();
        state.units.insert(unit.id, unit);
        return Ok(());
    }
    let occupied = u.stored_anti_nukes.saturating_add(u.anti_nuke_build_queue);
    if occupied >= spec.max_stored {
        return Err(CommandRejection::new(
            "ordnance_storage_full",
            format!(
                "anti-nuke launcher {:?} is at max interceptor capacity ({}/{})",
                launcher, occupied, spec.max_stored
            ),
        ));
    }
    state.check_cost(u.owner, cost)?;
    let room = spec.max_stored.saturating_sub(occupied).min(count);
    let affordable = if cost > 0 {
        (state.balance(u.owner) / cost).min(i32::from(room))
    } else {
        i32::from(room)
    };
    let added = u16::try_from(affordable).unwrap_or(room);
    let mut unit = u.clone();
    unit.anti_nuke_build_queue = unit.anti_nuke_build_queue.saturating_add(added);
    #[expect(
        clippy::cast_precision_loss,
        reason = "ordnance build duration fits exact binary32 range"
    )]
    let rate = 1.0_f32 / (spec.build_ticks.max(1) as f32);
    for _ in 0..added {
        unit.work_queue.push(rw_sim::actions::ActionWorkItem::new(
            0,
            rw_sim::actions::ActionWorkKind::BuildAntiNuke,
            cost,
            unit.owner,
            rate,
            false,
            true,
            false,
        ));
    }
    state.adjust(unit.owner, -cost.saturating_mul(affordable));
    state.units.insert(unit.id, unit);
    Ok(())
}

#[inline]
fn is_water_or_under_bridge_at(world: &SimWorld, pos: Vec2Fx) -> bool {
    let raw_tile = world.map().world_to_tile(pos);
    let Some(terrain) = world.map().tile_at(raw_tile) else {
        return true;
    };
    matches!(terrain, TerrainKind::ShallowWater | TerrainKind::DeepWater)
        || world.pathing().is_water_bridge_tile(raw_tile)
}

#[inline]
fn is_over_liquid_at(world: &SimWorld, pos: Vec2Fx) -> bool {
    let raw_tile = world.map().world_to_tile(pos);
    let Some(terrain) = world.map().tile_at(raw_tile) else {
        return true;
    };
    matches!(
        terrain,
        TerrainKind::ShallowWater | TerrainKind::DeepWater | TerrainKind::MoltenSlag
    ) || world.pathing().is_water_bridge_tile(raw_tile)
}

#[inline]
fn nautilus_is_sub_form(u: &UnitState) -> bool {
    if (u.laser_recharge & (1_u32 << 31)) != 0 {
        (u.laser_recharge & (1_u32 << 30)) != 0
    } else {
        u.is_submerged
    }
}

fn effective_cargo_exit(world: &SimWorld, unit_type: UnitTypeId) -> rw_sim::work::CargoExit {
    if let Some(exit) = world.work_rules(unit_type).cargo_exit {
        return exit;
    }
    let prof = world.unit_profile(unit_type);
    let domain = world
        .registry()
        .unit(unit_type)
        .map_or(MoveDomain::Land, |u| u.move_domain);
    rw_sim::work::CargoExit {
        require_water: prof.transport_requires_water,
        forbid_water: prof.transport_forbids_water_unload
            || (!prof.transport_requires_water && domain != MoveDomain::Naval),
        require_low_altitude: domain == MoveDomain::Air && prof.starts_landed_over_land,
        ..rw_sim::work::CargoExit::default()
    }
}

fn unload_terrain_permits(world: &SimWorld, tr: &UnitState) -> bool {
    let exit = effective_cargo_exit(world, tr.unit_type);
    let prof = world.unit_profile(tr.unit_type);
    if prof.dive_model == rw_sim::specs::DiveModel::Nautilus {
        return exit.enabled != Some(false)
            && !nautilus_is_sub_form(tr)
            && is_water_or_under_bridge_at(world, tr.pos);
    }
    !prof.submerged_form(tr)
        && exit.enabled != Some(false)
        && (!exit.forbid_water || !is_over_liquid_at(world, tr.pos))
        && (!exit.require_water || is_over_liquid_at(world, tr.pos))
}

fn carrier_has_any_capacity(world: &SimWorld, tr: &UnitState) -> bool {
    if world.unit_profile(tr.unit_type).transport_capacity > 0 {
        return true;
    }
    world.registry().unit(tr.unit_type).is_some_and(|proto| {
        proto
            .traits
            .cargo_policy
            .as_ref()
            .and_then(|c| c.capacity)
            .unwrap_or(0)
            > 0
            || proto
                .traits
                .submerged_cargo_policy
                .as_ref()
                .and_then(|c| c.capacity)
                .unwrap_or(0)
                > 0
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "delegates boarding admission to SimWorld::boarding_cost and maps exact rejection codes"
)]
fn validate_boarding_pair(
    world: &SimWorld,
    state: &Admission<'_>,
    transport_id: UnitId,
    tr: &UnitState,
    passenger_id: UnitId,
    p: &UnitState,
    reserved: u16,
) -> Result<u16, CommandRejection> {
    if tr.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("transport {transport_id:?} is embarked inside another transport"),
        ));
    }
    if tr.under_construction {
        return Err(CommandRejection::new(
            "under_construction",
            format!("transport {transport_id:?} is still under construction"),
        ));
    }
    if !carrier_has_any_capacity(world, tr) {
        return Err(CommandRejection::new(
            "not_a_transport",
            format!("unit {transport_id:?} has zero transport capacity"),
        ));
    }
    if tr.unloading_active || tr.deploy_transition_ticks != 0 {
        return Err(CommandRejection::new(
            "boarding_unavailable",
            format!("transport {transport_id:?} is unloading or mid-deploy transition"),
        ));
    }
    if passenger_id == transport_id {
        return Err(CommandRejection::new(
            "invalid_passenger",
            format!("transport {transport_id:?} cannot load itself"),
        ));
    }
    if p.is_structure
        || p.is_embarked()
        || p.under_construction
        || p.is_deployed
        || p.deploy_transition_ticks != 0
        || state.boarding.contains(&passenger_id)
    {
        return Err(CommandRejection::new(
            "invalid_passenger",
            format!(
                "unit {passenger_id:?} cannot board transport {transport_id:?} (structure, embarked, deployed, or already boarding)"
            ),
        ));
    }
    if let Some(cost) = world.boarding_cost(transport_id, passenger_id, true, reserved) {
        return Ok(cost);
    }

    // `SimWorld::boarding_cost` rejected the pair; map the exact reason to a stable code.
    let tp = world.unit_profile(tr.unit_type);
    if tp.transport_requires_water && !is_water_or_under_bridge_at(world, tr.pos) {
        return Err(CommandRejection::new(
            "boarding_unavailable",
            format!("transport {transport_id:?} requires water to board passengers"),
        ));
    }
    let tr_proto = world.registry().unit(tr.unit_type);
    let active_policy = tr_proto.and_then(|proto| {
        if tr.is_submerged {
            proto.traits.submerged_cargo_policy.as_ref()
        } else {
            proto.traits.cargo_policy.as_ref()
        }
    });
    if tr.is_submerged && active_policy.is_none() {
        return Err(CommandRejection::new(
            "boarding_unavailable",
            format!("submerged transport {transport_id:?} cannot board passengers"),
        ));
    }
    if active_policy.and_then(|c| c.capacity) == Some(0) {
        return Err(CommandRejection::new(
            "boarding_unavailable",
            format!("transport {transport_id:?} has zero cargo capacity in its current form"),
        ));
    }
    if world
        .boarding_cost(transport_id, passenger_id, true, 0)
        .is_some()
    {
        return Err(CommandRejection::new(
            "transport_full",
            format!("transport {transport_id:?} lacks free cargo capacity"),
        ));
    }
    let nested_carrier = carrier_has_any_capacity(world, p);
    if let Some(policy) = active_policy {
        if policy.block_carriers.unwrap_or(false) && nested_carrier {
            return Err(CommandRejection::new(
                "invalid_passenger",
                format!("transport {transport_id:?} cannot carry another transport"),
            ));
        }
        let p_proto = world.registry().unit(p.unit_type);
        let eff_domain =
            if (p.is_submerged || p.submerge_target) && p.move_domain == MoveDomain::Air {
                MoveDomain::Naval
            } else {
                p.move_domain
            };
        let has_required_tag = policy.required_tags.is_empty()
            || p_proto.is_some_and(|pp| {
                pp.traits
                    .cargo_tags
                    .iter()
                    .any(|tag| policy.required_tags.contains(tag))
            });
        let domain_allowed = if policy.movements.is_empty() {
            true
        } else {
            let over_cliff = world.unit_profile(p.unit_type).over_cliff;
            let cargo_mv = match (eff_domain, over_cliff) {
                (MoveDomain::Land, true) => rw_types::CargoMovement::OverCliff,
                (MoveDomain::Land, false) => rw_types::CargoMovement::Land,
                (MoveDomain::Naval, _) => rw_types::CargoMovement::Water,
                (MoveDomain::Hover, _) => rw_types::CargoMovement::Hover,
                (MoveDomain::Amphibious, true) => rw_types::CargoMovement::OverCliffWater,
                (MoveDomain::Amphibious, false) => rw_types::CargoMovement::Amphibious,
                (MoveDomain::Air, _) => rw_types::CargoMovement::Air,
            };
            policy.movements.contains(&cargo_mv)
        };
        let air_water_blocked = policy.block_air_water.unwrap_or(false)
            && matches!(eff_domain, MoveDomain::Air | MoveDomain::Naval);
        if !has_required_tag || !domain_allowed || air_water_blocked {
            return Err(CommandRejection::new(
                "incompatible_passenger_domain",
                format!(
                    "passenger {passenger_id:?} ({eff_domain:?}) is incompatible with transport {transport_id:?} cargo policy"
                ),
            ));
        }
    } else {
        if nested_carrier {
            return Err(CommandRejection::new(
                "invalid_passenger",
                format!("transport {transport_id:?} cannot carry another transport"),
            ));
        }
        let eff_domain =
            if (p.is_submerged || p.submerge_target) && p.move_domain == MoveDomain::Air {
                MoveDomain::Naval
            } else {
                p.move_domain
            };
        if !tp.transport_allowed_domains.contains(&eff_domain) {
            return Err(CommandRejection::new(
                "incompatible_passenger_domain",
                format!(
                    "passenger {passenger_id:?} ({eff_domain:?}) cannot board transport {transport_id:?}"
                ),
            ));
        }
    }
    Err(CommandRejection::new(
        "transport_full",
        format!("transport {transport_id:?} lacks free cargo capacity"),
    ))
}

#[expect(
    clippy::too_many_lines,
    reason = "mirrors SimWorld::can_request_submerge across every DiveModel variant"
)]
fn validate_set_submerged(
    state: &Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    units: &[UnitId],
    submerged: bool,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    validate_owned_units(state, team, player, units, false, respect_fog)?;
    let mut any_valid = false;
    let mut first_err: Option<CommandRejection> = None;
    for &uid in units {
        let Some(u) = state.unit(uid) else {
            continue;
        };
        if u.is_embarked() {
            if first_err.is_none() {
                first_err = Some(CommandRejection::new(
                    "unit_embarked",
                    format!("unit {uid:?} is embarked inside a transport"),
                ));
            }
            continue;
        }
        if u.under_construction {
            if first_err.is_none() {
                first_err = Some(CommandRejection::new(
                    "under_construction",
                    format!("unit {uid:?} is still under construction"),
                ));
            }
            continue;
        }
        let profile = world.unit_profile(u.unit_type);
        let name = world
            .registry()
            .unit(u.unit_type)
            .map_or("unit", |p| p.code_name.as_str());
        if !submerged && profile.submerged_only {
            if first_err.is_none() {
                first_err = Some(CommandRejection::new(
                    "submerged_only",
                    format!("'{name}' ({uid:?}) is permanently submerged_only and cannot surface"),
                ));
            }
            continue;
        }
        if !profile.can_submerge {
            if first_err.is_none() {
                first_err = Some(CommandRejection::new(
                    "cannot_submerge",
                    format!("'{name}' ({uid:?}) is not capable of submerging"),
                ));
            }
            continue;
        }
        match profile.dive_model {
            rw_sim::specs::DiveModel::Submarine => {
                if u.submerge_target == submerged {
                    if first_err.is_none() {
                        first_err = Some(CommandRejection::new(
                            "cannot_submerge",
                            format!("'{name}' ({uid:?}) is already in requested submerge state"),
                        ));
                    }
                    continue;
                }
            }
            rw_sim::specs::DiveModel::AmphibiousJet => {
                if submerged {
                    if u.submerge_target {
                        if first_err.is_none() {
                            first_err = Some(CommandRejection::new(
                                "cannot_submerge",
                                format!("'{name}' ({uid:?}) is already submerged or diving"),
                            ));
                        }
                        continue;
                    }
                    if !is_water_or_under_bridge_at(world, u.pos) {
                        let tile = world.map().clamp_tile(world.map().world_to_tile(u.pos));
                        let terrain = world.map().tile_at(tile);
                        if first_err.is_none() {
                            first_err = Some(CommandRejection::new(
                                "requires_deep_water",
                                format!("'{name}' ({uid:?}) cannot submerge on {terrain:?}"),
                            ));
                        }
                        continue;
                    }
                } else if !u.submerge_target {
                    if first_err.is_none() {
                        first_err = Some(CommandRejection::new(
                            "cannot_submerge",
                            format!("'{name}' ({uid:?}) is already surfaced"),
                        ));
                    }
                    continue;
                }
            }
            rw_sim::specs::DiveModel::Nautilus => {
                let sub_form = nautilus_is_sub_form(u);
                let already_queued = u.work_queue.iter().any(|item| {
                    matches!(
                        item.kind,
                        rw_sim::actions::ActionWorkKind::NautilusSubmerge { .. }
                    )
                });
                if already_queued {
                    if first_err.is_none() {
                        first_err = Some(CommandRejection::new(
                            "cannot_submerge",
                            format!("'{name}' ({uid:?}) already has a submerge transition queued"),
                        ));
                    }
                    continue;
                }
                if submerged {
                    if sub_form {
                        if first_err.is_none() {
                            first_err = Some(CommandRejection::new(
                                "cannot_submerge",
                                format!("'{name}' ({uid:?}) is already in submerged form"),
                            ));
                        }
                        continue;
                    }
                    if !is_water_or_under_bridge_at(world, u.pos) {
                        let tile = world.map().clamp_tile(world.map().world_to_tile(u.pos));
                        let terrain = world.map().tile_at(tile);
                        if first_err.is_none() {
                            first_err = Some(CommandRejection::new(
                                "requires_deep_water",
                                format!("'{name}' ({uid:?}) cannot submerge on {terrain:?}"),
                            ));
                        }
                        continue;
                    }
                } else if !sub_form {
                    if first_err.is_none() {
                        first_err = Some(CommandRejection::new(
                            "cannot_submerge",
                            format!("'{name}' ({uid:?}) is already in surface form"),
                        ));
                    }
                    continue;
                }
            }
            rw_sim::specs::DiveModel::SubmergedOnly => {
                if first_err.is_none() {
                    first_err = Some(CommandRejection::new(
                        "submerged_only",
                        format!("'{name}' ({uid:?}) is permanently submerged_only"),
                    ));
                }
                continue;
            }
            rw_sim::specs::DiveModel::None => {
                if u.submerge_target == submerged {
                    if first_err.is_none() {
                        first_err = Some(CommandRejection::new(
                            "cannot_submerge",
                            format!("'{name}' ({uid:?}) is already in requested submerge state"),
                        ));
                    }
                    continue;
                }
                if submerged && !is_water_or_under_bridge_at(world, u.pos) {
                    let tile = world.map().clamp_tile(world.map().world_to_tile(u.pos));
                    let terrain = world.map().tile_at(tile);
                    if first_err.is_none() {
                        first_err = Some(CommandRejection::new(
                            "requires_deep_water",
                            format!("'{name}' ({uid:?}) cannot submerge on {terrain:?}"),
                        ));
                    }
                    continue;
                }
            }
        }
        any_valid = true;
    }
    if any_valid {
        Ok(())
    } else if let Some(err) = first_err {
        Err(err)
    } else {
        Err(CommandRejection::new(
            "cannot_submerge",
            String::from("none of the specified units can change submerge state"),
        ))
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "mirrors all Modular Spider slot install, upgrade, uniqueness, credit, and reclaim rules"
)]
fn validate_modular_slot_action(
    state: &mut Admission<'_>,
    team: TeamId,
    player: Option<PlayerId>,
    spider: UnitId,
    slot_index: u8,
    action: ModularSlotAction,
    respect_fog: bool,
) -> Result<(), CommandRejection> {
    let world = state.world;
    let s_idx = usize::from(slot_index);
    if s_idx >= 6 {
        return Err(CommandRejection::new(
            "invalid_slot_index",
            format!("slot_index {slot_index} out of range (expected 0..6)"),
        ));
    }
    let Some(u) = state.visible_for(player, team, spider, respect_fog) else {
        return Err(CommandRejection::new(
            "unknown_unit_id",
            format!("modular spider {spider:?} does not exist"),
        ));
    };
    check_unit_ownership(state, player, team, spider, u, "modular spider")?;
    if u.under_construction {
        return Err(CommandRejection::new(
            "under_construction",
            format!("modular spider {spider:?} is still under construction"),
        ));
    }
    if u.is_embarked() {
        return Err(CommandRejection::new(
            "unit_embarked",
            format!("modular spider {spider:?} is embarked inside a transport"),
        ));
    }
    let max_slots = usize::from(world.unit_profile(u.unit_type).max_module_slots);
    if max_slots == 0 {
        return Err(CommandRejection::new(
            "not_a_modular_unit",
            format!("unit {spider:?} has no modular mounting slots"),
        ));
    }
    if s_idx >= max_slots || s_idx >= u.modular_slots.len() {
        return Err(CommandRejection::new(
            "invalid_slot_index",
            format!(
                "slot_index {slot_index} out of range for unit {spider:?} (expected 0..{max_slots})"
            ),
        ));
    }
    if let ModularSlotAction::Install(kind) | ModularSlotAction::Upgrade(kind) = action
        && !world
            .registry()
            .unit(u.unit_type)
            .is_some_and(|p| p.supports_module(kind))
    {
        return Err(CommandRejection::new(
            "missing_module_weapon",
            format!("no weapon configured for {kind:?}"),
        ));
    }
    let mut unit = u.clone();
    let slot = u.modular_slots[s_idx];
    let work = u.modular_slot_work[s_idx];
    let upcoming_clock = upcoming_sim_clock_ms(world);
    let on_cooldown = u.modular_slot_children[s_idx].cooldown_until_ms > upcoming_clock;
    if on_cooldown
        && !(matches!(action, ModularSlotAction::CancelKind(_))
            || (matches!(action, ModularSlotAction::Cancel) && work.completed))
    {
        return Err(CommandRejection::new(
            "slot_on_cooldown",
            format!("slot {slot_index} on {spider:?} is on cooldown"),
        ));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "120 * 16.666666f = 1999 ms fits in i32"
    )]
    let cancel_cd_ms = (120.0_f32 * 16.666_666_f32) as i32;
    let sync_pending = |u: &mut UnitState, idx: usize| {
        if let Some(head) = u.modular_slot_children[idx].work_queue.first() {
            u.modular_slot_work[idx].pending_action = match head.kind {
                rw_sim::ModularSlotQueueKind::Upgrade(k) => {
                    Some(rw_sim::ModularSlotPendingAction::Upgrade(k))
                }
                rw_sim::ModularSlotQueueKind::Reclaim => {
                    Some(rw_sim::ModularSlotPendingAction::Reclaim)
                }
                rw_sim::ModularSlotQueueKind::BuildInterceptor
                | rw_sim::ModularSlotQueueKind::ToggleAntiNuke => None,
            };
        } else if u.modular_slots[idx].is_occupied() {
            u.modular_slot_work[idx].pending_action = None;
        }
        u.sync_modular_slot_summary();
    };
    match action {
        ModularSlotAction::Install(kind) => {
            if slot.is_occupied() {
                return Err(CommandRejection::new(
                    "slot_occupied",
                    format!(
                        "slot {slot_index} on {spider:?} is already occupied by {:?}",
                        slot.kind
                    ),
                ));
            }
            if kind == ModularSlotKind::Empty || kind.required_base_slot().is_some() {
                return Err(CommandRejection::new(
                    "invalid_module_kind",
                    format!("'{kind:?}' cannot be installed directly into an empty slot"),
                ));
            }
            if kind == ModularSlotKind::AntiNuke
                && !(world.nukes_allowed() && world.config().nukes_enabled)
            {
                return Err(CommandRejection::new(
                    "nukes_disabled",
                    String::from("anti-nuke modules are disabled when nukes_enabled is false"),
                ));
            }
            let cost = world
                .modular_ability_cost(unit.unit_type, kind, false)
                .unwrap_or_else(|| kind.cost().max(0));
            state.check_cost(unit.owner, cost)?;
            state.adjust(unit.owner, -cost);
            unit.modular_slots[s_idx] = rw_sim::ModularSlotState::installed(kind, cost);
            unit.modular_slot_work[s_idx] = rw_sim::ModularSlotWork::starting();
            unit.modular_slot_children[s_idx].reset_module_runtime_state();
            unit.sync_modular_slot_summary();
            state.units.insert(spider, unit);
            Ok(())
        }
        ModularSlotAction::Upgrade(target_kind) => {
            let Some(req) = target_kind.required_base_slot() else {
                return Err(CommandRejection::new(
                    "invalid_module_upgrade",
                    format!("'{target_kind:?}' is not an upgrade module"),
                ));
            };
            if slot.kind != req || !u.modular_slot_children[s_idx].work_queue.is_empty() {
                return Err(CommandRejection::new(
                    "invalid_module_upgrade",
                    format!(
                        "upgrading to {target_kind:?} requires idle slot {req:?}, found {:?}",
                        slot.kind
                    ),
                ));
            }
            let cost = world
                .modular_ability_cost(unit.unit_type, target_kind, true)
                .unwrap_or_else(|| target_kind.cost().max(0));
            state.check_cost(unit.owner, cost)?;
            state.adjust(unit.owner, -cost);
            unit.modular_slot_children[s_idx]
                .work_queue
                .push(rw_sim::ModularSlotQueueItem {
                    kind: rw_sim::ModularSlotQueueKind::Upgrade(target_kind),
                    paid_credits: cost,
                    progress_bits: 0,
                });
            sync_pending(&mut unit, s_idx);
            state.units.insert(spider, unit);
            Ok(())
        }
        ModularSlotAction::Reclaim => {
            if !slot.is_occupied() {
                return Err(CommandRejection::new(
                    "slot_empty",
                    format!("slot {slot_index} on {spider:?} is already empty"),
                ));
            }
            if work.completed {
                if unit.modular_slot_children[s_idx]
                    .work_queue
                    .iter()
                    .any(|i| i.kind == rw_sim::ModularSlotQueueKind::Reclaim)
                {
                    return Err(CommandRejection::new(
                        "slot_busy",
                        "slot reclaim is already queued",
                    ));
                }
                unit.modular_slot_children[s_idx]
                    .work_queue
                    .push(rw_sim::ModularSlotQueueItem {
                        kind: rw_sim::ModularSlotQueueKind::Reclaim,
                        paid_credits: 0,
                        progress_bits: 0,
                    });
                sync_pending(&mut unit, s_idx);
            } else {
                let queued_paid = unit.modular_slot_children[s_idx]
                    .work_queue
                    .iter()
                    .fold(0_i32, |acc, item| acc.saturating_add(item.paid_credits));
                state.adjust(
                    unit.owner,
                    slot.kind
                        .cancel_refund_for_paid(slot.paid_cost)
                        .saturating_add(queued_paid),
                );
                unit.modular_slots[s_idx] = rw_sim::ModularSlotState::empty();
                unit.modular_slot_work[s_idx] = rw_sim::ModularSlotWork::idle();
                unit.modular_slot_children[s_idx].reset_module_runtime_state();
                unit.modular_slot_children[s_idx].cooldown_until_ms =
                    upcoming_clock.saturating_add(cancel_cd_ms);
                unit.sync_modular_slot_summary();
            }
            state.units.insert(spider, unit);
            Ok(())
        }
        ModularSlotAction::Cancel => {
            if !slot.is_occupied() {
                return Err(CommandRejection::new(
                    "slot_empty",
                    format!("slot {slot_index} on {spider:?} is already empty"),
                ));
            }
            if !work.completed {
                let queued_paid = unit.modular_slot_children[s_idx]
                    .work_queue
                    .iter()
                    .fold(0_i32, |acc, item| acc.saturating_add(item.paid_credits));
                state.adjust(
                    unit.owner,
                    slot.kind
                        .cancel_refund_for_paid(slot.paid_cost)
                        .saturating_add(queued_paid),
                );
                unit.modular_slots[s_idx] = rw_sim::ModularSlotState::empty();
                unit.modular_slot_work[s_idx] = rw_sim::ModularSlotWork::idle();
                unit.modular_slot_children[s_idx].reset_module_runtime_state();
                unit.modular_slot_children[s_idx].cooldown_until_ms =
                    upcoming_clock.saturating_add(cancel_cd_ms);
                unit.sync_modular_slot_summary();
            } else if let Some(pos) = unit.modular_slot_children[s_idx]
                .work_queue
                .iter()
                .rposition(|i| i.kind.is_cancelable())
            {
                let removed = unit.modular_slot_children[s_idx].work_queue.remove(pos);
                state.adjust(unit.owner, removed.paid_credits);
                sync_pending(&mut unit, s_idx);
            } else {
                return Err(CommandRejection::new(
                    "nothing_to_cancel",
                    format!("slot {slot_index} on {spider:?} has no cancelable queued action"),
                ));
            }
            state.units.insert(spider, unit);
            Ok(())
        }
        ModularSlotAction::CancelKind(cancel_kind) => {
            if !slot.is_occupied() {
                return Err(CommandRejection::new(
                    "nothing_to_cancel",
                    format!("slot {slot_index} on {spider:?} is empty"),
                ));
            }
            let target_kind = match cancel_kind {
                rw_types::ModularSlotCancelKind::Upgrade(k) => {
                    rw_sim::ModularSlotQueueKind::Upgrade(k)
                }
                rw_types::ModularSlotCancelKind::Reclaim => rw_sim::ModularSlotQueueKind::Reclaim,
                rw_types::ModularSlotCancelKind::BuildInterceptor => {
                    rw_sim::ModularSlotQueueKind::BuildInterceptor
                }
            };
            if let Some(pos) = unit.modular_slot_children[s_idx]
                .work_queue
                .iter()
                .rposition(|i| i.kind.is_cancelable() && i.kind == target_kind)
            {
                let removed = unit.modular_slot_children[s_idx].work_queue.remove(pos);
                state.adjust(unit.owner, removed.paid_credits);
                sync_pending(&mut unit, s_idx);
                state.units.insert(spider, unit);
                Ok(())
            } else {
                Err(CommandRejection::new(
                    "nothing_to_cancel",
                    format!("slot {slot_index} on {spider:?} has no matching {cancel_kind:?}"),
                ))
            }
        }
        ModularSlotAction::BuildInterceptor => {
            if slot.kind != ModularSlotKind::AntiNuke {
                return Err(CommandRejection::new(
                    "invalid_module_action",
                    format!("slot {slot_index} on {spider:?} is not an anti-nuke module"),
                ));
            }
            if !(world.nukes_allowed() && world.config().nukes_enabled) {
                return Err(CommandRejection::new(
                    "nukes_disabled",
                    String::from("anti-nuke interceptors are disabled when nukes_enabled is false"),
                ));
            }
            let spec = rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC;
            let queued = u16::try_from(
                unit.modular_slot_children[s_idx]
                    .work_queue
                    .iter()
                    .filter(|i| i.kind == rw_sim::ModularSlotQueueKind::BuildInterceptor)
                    .count(),
            )
            .unwrap_or(0);
            if unit.modular_slot_children[s_idx]
                .stored_interceptors
                .saturating_add(queued)
                >= spec.max_stored
            {
                return Err(CommandRejection::new(
                    "interceptor_cap_reached",
                    format!("slot {slot_index} on {spider:?} reached interceptor capacity"),
                ));
            }
            state.check_cost(unit.owner, spec.interceptor_cost)?;
            state.adjust(unit.owner, -spec.interceptor_cost);
            unit.modular_slot_children[s_idx]
                .work_queue
                .push(rw_sim::ModularSlotQueueItem {
                    kind: rw_sim::ModularSlotQueueKind::BuildInterceptor,
                    paid_credits: spec.interceptor_cost,
                    progress_bits: 0,
                });
            sync_pending(&mut unit, s_idx);
            state.units.insert(spider, unit);
            Ok(())
        }
        ModularSlotAction::ToggleAntiNuke => {
            if slot.kind != ModularSlotKind::AntiNuke {
                return Err(CommandRejection::new(
                    "invalid_module_action",
                    format!("slot {slot_index} on {spider:?} is not an anti-nuke module"),
                ));
            }
            if unit.modular_slot_children[s_idx]
                .work_queue
                .iter()
                .any(|i| i.kind == rw_sim::ModularSlotQueueKind::ToggleAntiNuke)
            {
                return Err(CommandRejection::new(
                    "slot_busy",
                    "anti-nuke toggle is already queued on this slot",
                ));
            }
            let q = &mut unit.modular_slot_children[s_idx].work_queue;
            let insert_pos = q
                .iter()
                .position(|i| !i.kind.is_priority())
                .unwrap_or(q.len());
            q.insert(
                insert_pos,
                rw_sim::ModularSlotQueueItem {
                    kind: rw_sim::ModularSlotQueueKind::ToggleAntiNuke,
                    paid_credits: 0,
                    progress_bits: 0,
                },
            );
            sync_pending(&mut unit, s_idx);
            state.units.insert(spider, unit);
            Ok(())
        }
    }
}

pub(crate) fn upcoming_sim_clock_ms(world: &SimWorld) -> i32 {
    let cur = world.sim_clock_ms();
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "mirrors SimWorld binary32 millisecond clock step before command execution"
    )]
    let next = ((cur as f32) + 16.666_666_f32) as i32;
    next
}

pub(crate) fn ability_off_cooldown(
    world: &SimWorld,
    u: &UnitState,
    slot: usize,
    ability: &AbilityProto,
) -> bool {
    if let Some(&expiry) = u.ability_cooldown_until_ms.get(slot)
        && expiry > 0
    {
        return expiry <= upcoming_sim_clock_ms(world);
    }
    u.ability_cooldowns
        .get(slot)
        .map_or(ability.cooldown_ticks == 0, |&cd| cd == 0)
}

fn resolve_player_team(world: &SimWorld, player: PlayerId) -> TeamId {
    world
        .config()
        .players
        .iter()
        .find(|p| p.id == player)
        .map_or(TeamId(player.0), |p| p.team)
}

/// Builds the complete documented JSON Schema (`oneOf`) for `issue_commands.commands.items`,
/// covering every single one of the `62` RTS, Modular Spider, and Sandbox shorthands plus
/// canonical command envelopes.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "explicit per-shorthand JSON Schema documentation for all 62 commands"
)]
pub fn issue_commands_item_schema() -> Value {
    let unit_handle = json!({
        "type": "object",
        "required": ["index"],
        "properties": {
            "index": { "type": "integer", "minimum": 0 },
            "generation": { "type": "integer", "minimum": 0, "default": 1 }
        },
        "description": "Generational unit handle from inspect_state (generation defaults to 1)."
    });
    let unit_list = json!({
        "type": "array",
        "minItems": 1,
        "items": unit_handle
    });
    let unit_type_ref = json!({
        "oneOf": [
            { "type": "string", "description": "Unit/structure code_name (e.g. 'extractor_t1', 'land_factory', 'core:tank')." },
            { "type": "integer", "minimum": 0 }
        ]
    });
    let ability_ref = json!({
        "oneOf": [
            { "type": "string", "description": "Ability code_name (e.g. 'emp_pulse', 'afterburner_boost', 'deploy_fortify')." },
            { "type": "integer", "minimum": 0 }
        ]
    });
    let policy_enum = json!({
        "type": "string",
        "enum": ["Direct", "ForcedDirect", "SafeFlank", "HoldSafe", "StageEscort", "Retreat"]
    });
    let formation_enum = json!({
        "type": "string",
        "enum": ["Default", "TanksFront", "SpreadAntiSplash", "TightColumn"]
    });
    let stance_enum = json!({
        "type": "string",
        "enum": [
            "Aggressive",
            "Defensive",
            "HoldPosition",
            "ReturnFire",
            "HoldFire",
            "Scout",
            "aggressive",
            "defensive",
            "guard_area",
            "hold_position",
            "only_in_range",
            "return_fire",
            "hold_fire",
            "scout"
        ]
    });
    let rally_mode_enum = json!({
        "type": "string",
        "enum": ["Move", "AttackMove", "Patrol"]
    });
    let ping_kind_enum = json!({
        "type": "string",
        "enum": [
            "Alert",
            "Attack",
            "Defend",
            "Build",
            "Upgrade",
            "Ok",
            "No",
            "Happy",
            "Sad",
            "Retreat",
            "Nuke"
        ]
    });

    let cmd_variant = |kind: &str,
                       desc: &str,
                       required: &[&str],
                       mut props: serde_json::Map<String, Value>| {
        props.insert(String::from("type"), json!({ "const": kind }));
        props.insert(
            String::from("tick"),
            json!({ "type": "integer", "minimum": 0, "description": "Optional target tick (defaults to current_tick)." }),
        );
        props.insert(
            String::from("player"),
            json!({ "type": "integer", "minimum": 0, "maximum": 9, "default": 0, "description": "Issuing player slot ID." }),
        );
        let mut req = vec![Value::String(String::from("type"))];
        for r in required {
            req.push(Value::String((*r).to_owned()));
        }
        json!({
            "type": "object",
            "description": desc,
            "not": {"anyOf":[{"required":["command"]},{"required":["Stamped"]}]},
            "required": req,
            "properties": Value::Object(props)
        })
    };

    let obj = |pairs: Vec<(&str, Value)>| -> serde_json::Map<String, Value> {
        pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
    };

    let mut variants = vec![
        cmd_variant(
            "move",
            "Move selected units to world coordinates (x, y) under an optional route policy.",
            &["units", "x", "y"],
            obj(vec![
                ("units", unit_list.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("policy", policy_enum.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "attack_move",
            "Attack-move units toward (x, y), engaging hostiles along the route.",
            &["units", "x", "y"],
            obj(vec![
                ("units", unit_list.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("policy", policy_enum.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "move_squad",
            "Move units in formation to (x, y) with optional route policy.",
            &["units", "x", "y"],
            obj(vec![
                ("units", unit_list.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("policy", policy_enum.clone()),
                ("formation", formation_enum.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "refine_route",
            "Refine waypoints and route policy for units executing an active move/attack_move order.",
            &["units", "waypoints"],
            obj(vec![
                ("units", unit_list.clone()),
                (
                    "order_id",
                    json!({ "type": "integer", "minimum": 0, "description": "Original OrderId being refined (defaults to first unit's active_order_id when omitted)." }),
                ),
                (
                    "waypoints",
                    json!({
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_REFINE_ROUTE_WAYPOINTS,
                        "items": {
                            "type": "object",
                            "required": ["x", "y"],
                            "properties": {
                                "x": { "type": "number" },
                                "y": { "type": "number" }
                            }
                        }
                    }),
                ),
                ("policy", policy_enum),
            ]),
        ),
        cmd_variant(
            "attack_target",
            "Focus-fire a specific enemy unit handle.",
            &["units", "target"],
            obj(vec![
                ("units", unit_list.clone()),
                ("target", unit_handle.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "patrol",
            "Patrol loop between current position and (x, y).",
            &["units", "x", "y"],
            obj(vec![
                ("units", unit_list.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "guard",
            "Escort/defend (or assist) a friendly target unit.",
            &["units", "target"],
            obj(vec![
                ("units", unit_list.clone()),
                ("target", unit_handle.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "guard_queued",
            "Escort/defend a friendly target unit with explicit order-queue append control.",
            &["units", "target"],
            obj(vec![
                ("units", unit_list.clone()),
                ("target", unit_handle.clone()),
                ("queued", json!({ "type": "boolean", "default": true })),
            ]),
        ),
        cmd_variant(
            "stop",
            "Immediately halt selected units and clear active orders.",
            &["units"],
            obj(vec![("units", unit_list.clone())]),
        ),
        cmd_variant(
            "build_structure",
            "Order builder(s) to construct a structure at grid tile (tile_x, tile_y). Use suggest_build_tile first if unsure of valid tiles.",
            &["tile_x", "tile_y"],
            obj(vec![
                ("builders", unit_list.clone()),
                ("units", unit_list.clone()),
                ("builder", unit_handle.clone()),
                ("structure", unit_type_ref.clone()),
                ("unit_type", unit_type_ref.clone()),
                ("tile_x", json!({ "type": "integer", "minimum": 0 })),
                ("tile_y", json!({ "type": "integer", "minimum": 0 })),
                (
                    "queued",
                    json!({ "type": "boolean", "default": false, "description": "If true on busy builders, queues a BuildBlueprint with deferred payment." }),
                ),
            ]),
        ),
        cmd_variant(
            "queue_unit",
            "Queue unit production at a completed factory or mobile producer.",
            &["factory", "unit_type"],
            obj(vec![
                ("factory", unit_handle.clone()),
                ("unit_type", unit_type_ref.clone()),
                (
                    "count",
                    json!({ "type": "integer", "minimum": 1, "maximum": MAX_SANDBOX_SPAWN_COUNT, "default": 1 }),
                ),
            ]),
        ),
        with_any_of(
            cmd_variant(
                "cancel_queue",
                "Cancel queued work/production slot (0-indexed into work_queue) with 100% credit refund.",
                &[],
                obj(vec![
                    ("factory", unit_handle.clone()),
                    ("unit", unit_handle.clone()),
                    (
                        "slot_index",
                        json!({ "type": "integer", "minimum": 0, "default": 0 }),
                    ),
                ]),
            ),
            json!([{ "required": ["factory"] }, { "required": ["unit"] }]),
        ),
        with_any_of(
            cmd_variant(
                "cancel_work_action",
                "Cancel the newest cancelable work item matching action (build_nuke, build_anti_nuke, revert, sell, blink_upgrade, bee_explode, launch_nuke, launch_scout_pod, cast_blink, deploy_convert, transform_convert, nautilus_submerge, produce:<unit_type>, upgrade:<unit_type>) on any controllable unit.",
                &["action"],
                obj(vec![
                    ("factory", unit_handle.clone()),
                    ("unit", unit_handle.clone()),
                    (
                        "action",
                        json!({
                            "oneOf": [
                                {
                                    "type": "string",
                                    "description": "Action target slug: 'build_nuke', 'build_anti_nuke', 'revert', 'sell', 'blink_upgrade', 'bee_explode', 'launch_nuke', 'launch_scout_pod', 'cast_blink', 'deploy_convert', 'transform_convert', 'nautilus_submerge', 'produce:<unit_type>', or 'upgrade:<unit_type>'."
                                },
                                { "type": "object", "description": "Canonical CancelWorkTarget JSON object (e.g. {\"ProduceUnit\": 1})." }
                            ]
                        }),
                    ),
                ]),
            ),
            json!([{ "required": ["factory"] }, { "required": ["unit"] }]),
        ),
        cmd_variant(
            "set_rally",
            "Set factory rally destination (x, y) with optional mode.",
            &["factory", "x", "y"],
            obj(vec![
                ("factory", unit_handle.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("mode", rally_mode_enum.clone()),
            ]),
        ),
        cmd_variant(
            "set_rally_mode",
            "Set factory rally destination (x, y) with explicit RallyMode (Move | AttackMove | Patrol).",
            &["factory", "x", "y", "mode"],
            obj(vec![
                ("factory", unit_handle.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("mode", rally_mode_enum),
            ]),
        ),
        cmd_variant(
            "set_rally_target",
            "Set an entity-targeted factory rally (produced units Guard ally or auto-board Transport).",
            &["factory", "target"],
            obj(vec![
                ("factory", unit_handle.clone()),
                ("target", unit_handle.clone()),
            ]),
        ),
        cmd_variant(
            "upgrade_structure",
            "Upgrade a completed structure into one of its upgrade_to target prototypes.",
            &["structure"],
            obj(vec![
                ("structure", unit_handle.clone()),
                ("target_type", unit_type_ref.clone()),
                ("unit_type", unit_type_ref.clone()),
            ]),
        ),
        cmd_variant(
            "revert_structure",
            "Revert a specialized structure (e.g. T3 Extractor branch) to its base tier with refund.",
            &["structure"],
            obj(vec![("structure", unit_handle.clone())]),
        ),
        cmd_variant(
            "sell_structure",
            "Sell a friendly structure for its credit refund.",
            &["structure"],
            obj(vec![("structure", unit_handle.clone())]),
        ),
        cmd_variant(
            "cancel_upgrade",
            "Cancel an in-progress structure upgrade with 100% upfront credit refund.",
            &["structure"],
            obj(vec![("structure", unit_handle.clone())]),
        ),
        cmd_variant(
            "cancel_construction",
            "Cancel an under-construction structure with 100% upfront credit refund.",
            &["structure"],
            obj(vec![("structure", unit_handle.clone())]),
        ),
        cmd_variant(
            "repair",
            "Order builder(s) to repair a damaged ally or assist structure construction/upgrade.",
            &["target"],
            obj(vec![
                ("builders", unit_list.clone()),
                ("units", unit_list.clone()),
                ("target", unit_handle.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "reclaim",
            "Order builder(s) to reclaim wreckage or a friendly structure at target/(tile_x,tile_y)/(x,y).",
            &[],
            obj(vec![
                ("builders", unit_list.clone()),
                ("units", unit_list.clone()),
                ("target", unit_handle.clone()),
                ("tile_x", json!({ "type": "integer", "minimum": 0 })),
                ("tile_y", json!({ "type": "integer", "minimum": 0 })),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "reclaim_target",
            "Order builder(s) to reclaim a specific generational wreck handle (from inspect_state.wrecks) or unit/structure handle.",
            &[],
            obj(vec![
                ("builders", unit_list.clone()),
                ("units", unit_list.clone()),
                ("builder", unit_handle.clone()),
                ("target_wreck", unit_handle.clone()),
                ("wreck", unit_handle.clone()),
                ("target_unit", unit_handle.clone()),
                ("target", unit_handle.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "load_transport",
            "Load passenger units into a friendly transport craft.",
            &["transport"],
            obj(vec![
                ("transport", unit_handle.clone()),
                ("units", unit_list.clone()),
                ("passengers", unit_list.clone()),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "load_transport_queued",
            "Queue loading passenger units into a friendly transport craft.",
            &["transport"],
            obj(vec![
                ("transport", unit_handle.clone()),
                ("units", unit_list.clone()),
                ("passengers", unit_list.clone()),
                ("queued", json!({ "type": "boolean", "default": true })),
            ]),
        ),
        with_any_of(
            cmd_variant(
                "pickup_passenger",
                "Order transport(s) to fly/move to a friendly passenger and embark them.",
                &["passenger"],
                obj(vec![
                    ("transports", unit_list.clone()),
                    ("units", unit_list.clone()),
                    ("passenger", unit_handle.clone()),
                    ("queued", json!({ "type": "boolean", "default": false })),
                ]),
            ),
            json!([{ "required": ["transports"] }, { "required": ["units"] }]),
        ),
        cmd_variant(
            "unload_transport",
            "Unload transport passengers at drop-zone world coordinate (x, y).",
            &["transport", "x", "y"],
            obj(vec![
                ("transport", unit_handle.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "unload_transport_queued",
            "Queue unloading transport passengers at drop-zone world coordinate (x, y).",
            &["transport", "x", "y"],
            obj(vec![
                ("transport", unit_handle.clone()),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("queued", json!({ "type": "boolean", "default": true })),
            ]),
        ),
        with_any_of(
            cmd_variant(
                "unload_transport_now",
                "Begin disembarking passengers in place (or while moving on capable transports) without replacing navigation orders.",
                &[],
                obj(vec![
                    ("transports", unit_list.clone()),
                    ("units", unit_list.clone()),
                    ("transport", unit_handle.clone()),
                ]),
            ),
            json!([
                { "required": ["transports"] },
                { "required": ["units"] },
                { "required": ["transport"] }
            ]),
        ),
        with_any_of(
            cmd_variant(
                "cancel_unload_transport",
                "Cancel an active independent or targeted unload action on selected transport(s).",
                &[],
                obj(vec![
                    ("transports", unit_list.clone()),
                    ("units", unit_list.clone()),
                    ("transport", unit_handle.clone()),
                ]),
            ),
            json!([
                { "required": ["transports"] },
                { "required": ["units"] },
                { "required": ["transport"] }
            ]),
        ),
        cmd_variant(
            "use_ability",
            "Activate a unit special ability (self-cast, point-targeted (x,y), or unit-targeted).",
            &["ability"],
            obj(vec![
                ("unit", unit_handle.clone()),
                ("units", unit_list.clone()),
                ("ability", ability_ref),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("target", unit_handle.clone()),
            ]),
        ),
        with_any_of(
            cmd_variant(
                "queue_nuke",
                "Queue thermonuclear warheads inside a Nuke Silo.",
                &[],
                obj(vec![
                    ("silo", unit_handle.clone()),
                    ("unit", unit_handle.clone()),
                    (
                        "count",
                        json!({ "type": "integer", "minimum": 1, "maximum": MAX_SANDBOX_SPAWN_COUNT, "default": 1 }),
                    ),
                ]),
            ),
            json!([{ "required": ["silo"] }, { "required": ["unit"] }]),
        ),
        with_any_of(
            cmd_variant(
                "launch_nuke",
                "Launch a stored nuclear warhead from a Nuke Silo at world coordinates (x, y).",
                &["x", "y"],
                obj(vec![
                    ("silo", unit_handle.clone()),
                    ("unit", unit_handle.clone()),
                    ("x", json!({ "type": "number" })),
                    ("y", json!({ "type": "number" })),
                ]),
            ),
            json!([{ "required": ["silo"] }, { "required": ["unit"] }]),
        ),
        with_any_of(
            cmd_variant(
                "queue_anti_nuke",
                "Queue strategic anti-nuke interceptors inside an Anti-Nuke launcher or Modular Spider.",
                &[],
                obj(vec![
                    ("launcher", unit_handle.clone()),
                    ("unit", unit_handle.clone()),
                    (
                        "count",
                        json!({ "type": "integer", "minimum": 1, "maximum": MAX_SANDBOX_SPAWN_COUNT, "default": 1 }),
                    ),
                ]),
            ),
            json!([{ "required": ["launcher"] }, { "required": ["unit"] }]),
        ),
        cmd_variant(
            "set_formation",
            "Assign a movement formation to selected units.",
            &["units", "formation"],
            obj(vec![
                ("units", unit_list.clone()),
                ("formation", formation_enum),
            ]),
        ),
        cmd_variant(
            "set_stance",
            "Assign combat engagement stance to selected units.",
            &["units", "stance"],
            obj(vec![("units", unit_list.clone()), ("stance", stance_enum)]),
        ),
        cmd_variant(
            "set_submerged",
            "Submerge or surface capable units in water (DeepWater or ShallowWater for submarines; DeepWater for amphibious/nautilus; rejected on submerged_only units).",
            &["units", "submerged"],
            obj(vec![
                ("units", unit_list.clone()),
                ("submerged", json!({ "type": "boolean" })),
            ]),
        ),
        cmd_variant(
            "set_share_opt_out",
            "Opt the issuing player out of (or back into) shared allied unit control.",
            &["opt_out"],
            obj(vec![("opt_out", json!({ "type": "boolean" }))]),
        ),
        cmd_variant(
            "team_ping",
            "Broadcast a synchronized tactical ping to allied teammates at (x, y).",
            &["x", "y"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                ("kind", ping_kind_enum),
            ]),
        ),
        cmd_variant(
            "surrender",
            "Surrender the issuing player's own remaining units.",
            &[],
            obj(vec![]),
        ),
        with_any_of(
            cmd_variant(
                "modular_slot_action",
                "Install, upgrade, reclaim, cancel, build interceptor, or toggle anti-nuke on one of a Modular Spider's 6 destructible mounting slots (0..6).",
                &["slot_index", "action"],
                obj(vec![
                    ("spider", unit_handle.clone()),
                    ("unit", unit_handle.clone()),
                    (
                        "team",
                        json!({ "type": "integer", "minimum": 0, "maximum": 9 }),
                    ),
                    (
                        "slot_index",
                        json!({ "type": "integer", "minimum": 0, "maximum": 5 }),
                    ),
                    (
                        "action",
                        json!({
                            "type": "string",
                            "description": "Slot operation: 'install:<kind>', 'upgrade:<kind>', 'reclaim', 'cancel', 'build_interceptor', 'toggle_anti_nuke', or 'cancel:<reclaim|build_interceptor|kind>'. Valid kinds: small_gun, small_gun_t2, gun_turret, gun_turret_t2, artillery, lightning, aa_turret, aa_turret_t2, aa_flak, fabricator, fabricator_t2, shield_gen, laser_defense, anti_nuke, speed, blink."
                        }),
                    ),
                ]),
            ),
            json!([{ "required": ["spider"] }, { "required": ["unit"] }]),
        ),
        cmd_variant(
            "sandbox_spawn_unit",
            "Sandbox: spawn count units of unit_type for team at world coordinates (x, y).",
            &["x", "y"],
            obj(vec![
                (
                    "team",
                    json!({ "type": "integer", "minimum": 0, "maximum": 9, "description": "Defaults to the issuing player’s roster team." }),
                ),
                (
                    "owner",
                    json!({ "type": ["integer", "null"], "minimum": 0, "maximum": 9, "description": "Optional explicit owning player slot ID (used for allied shared_control=false isolation)." }),
                ),
                ("unit_type", unit_type_ref),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "count",
                    json!({ "type": "integer", "minimum": 1, "maximum": MAX_SANDBOX_SPAWN_COUNT, "default": 1 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_grant_credits",
            "Sandbox: add or subtract credits (delta) for team.",
            &["delta"],
            obj(vec![
                (
                    "team",
                    json!({ "type": "integer", "minimum": 0, "maximum": 9, "description": "Defaults to the issuing player’s roster team." }),
                ),
                ("delta", json!({ "type": "integer" })),
            ]),
        ),
        cmd_variant(
            "sandbox_destroy_unit",
            "Sandbox: immediately destroy a live unit handle.",
            &["unit"],
            obj(vec![("unit", unit_handle.clone())]),
        ),
        cmd_variant(
            "sandbox_complete_construction",
            "Sandbox: immediately finish construction/upgrade on a live unit handle.",
            &["unit"],
            obj(vec![("unit", unit_handle.clone())]),
        ),
        cmd_variant(
            "sandbox_set_team",
            "Sandbox: transfer ownership of a live unit handle to new_team.",
            &["unit", "new_team"],
            obj(vec![
                ("unit", unit_handle.clone()),
                (
                    "new_team",
                    json!({ "type": "integer", "minimum": 0, "maximum": 9 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_reveal_fog",
            "Sandbox: toggle full-map fog reveal for team.",
            &["team", "enabled"],
            obj(vec![
                (
                    "team",
                    json!({ "type": "integer", "minimum": 0, "maximum": 9 }),
                ),
                ("enabled", json!({ "type": "boolean" })),
            ]),
        ),
        cmd_variant(
            "sandbox_set_health",
            "Sandbox: set exact HP and optional shield on a live unit handle.",
            &["unit", "hp"],
            obj(vec![
                ("unit", unit_handle.clone()),
                ("hp", json!({ "type": "integer", "minimum": 1 })),
                ("shield", json!({ "type": "integer", "minimum": 0 })),
            ]),
        ),
        cmd_variant(
            "sandbox_stockpile_ordnance",
            "Sandbox: immediately stockpile nuclear missiles or anti-nuke interceptors on a silo/launcher.",
            &["unit"],
            obj(vec![
                ("unit", unit_handle.clone()),
                (
                    "count",
                    json!({ "type": "integer", "minimum": 1, "maximum": MAX_SANDBOX_SPAWN_COUNT, "default": 1 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_kill_at",
            "Sandbox: kill all units within radius of (x, y), triggering normal death effects/nukes.",
            &["x", "y"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "radius",
                    json!({ "type": "number", "minimum": 0, "default": 2.0 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_delete_at",
            "Sandbox: silently delete all units within radius of (x, y) without death explosions or wrecks.",
            &["x", "y"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "radius",
                    json!({ "type": "number", "minimum": 0, "default": 2.0 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_clone_at",
            "Sandbox: clone the unit nearest (x, y) count times for the same team.",
            &["x", "y"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "count",
                    json!({ "type": "integer", "minimum": 1, "maximum": MAX_SANDBOX_SPAWN_COUNT, "default": 1 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_finish_queue_at",
            "Sandbox: instantly finish construction, upgrades, and production/ordnance queues within radius of (x, y).",
            &["x", "y"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "radius",
                    json!({ "type": "number", "minimum": 0, "default": 4.0 }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_drop_nuke",
            "Sandbox: immediately drop a nuclear detonation at (x, y) attributed to team.",
            &["x", "y"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "team",
                    json!({ "type": "integer", "minimum": 0, "maximum": 9, "description": "Defaults to the issuing player’s roster team." }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_set_invincible",
            "Sandbox: toggle god-mode invincibility for team (omit team or pass null for all teams).",
            &["enabled"],
            obj(vec![
                (
                    "team",
                    json!({ "type": ["integer", "null"], "minimum": 0, "maximum": 9 }),
                ),
                ("enabled", json!({ "type": "boolean" })),
            ]),
        ),
        cmd_variant(
            "sandbox_set_freeze_ai",
            "Sandbox: freeze AI actions for team (omit team or pass null for all teams) for ticks (0 = unfreeze, 4294967295 = indefinite) or boolean frozen/enabled.",
            &[],
            obj(vec![
                (
                    "team",
                    json!({ "type": ["integer", "null"], "minimum": 0, "maximum": 9 }),
                ),
                (
                    "ticks",
                    json!({ "type": "integer", "minimum": 0, "maximum": u32::MAX }),
                ),
                (
                    "frozen",
                    json!({ "type": "boolean", "description": "Convenience alias: true => indefinite freeze (u32::MAX ticks), false => unfreeze (0 ticks)." }),
                ),
                (
                    "enabled",
                    json!({ "type": "boolean", "description": "Alias for frozen: true => indefinite freeze (u32::MAX ticks), false => unfreeze (0 ticks)." }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_set_unit_team_at",
            "Sandbox: transfer all units within radius of (x, y) to new_team.",
            &["x", "y", "new_team"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "radius",
                    json!({ "type": "number", "minimum": 0, "default": 2.0 }),
                ),
                (
                    "new_team",
                    json!({ "type": "integer", "minimum": 0, "maximum": 9 }),
                ),
            ]),
        ),
        cmd_variant(
            "attack_attachment",
            "Order selected units to focus-fire a specific visible hostile modular attachment slot.",
            &["units", "target", "slot", "generation"],
            obj(vec![
                ("units", unit_list.clone()),
                ("target", unit_handle.clone()),
                (
                    "slot",
                    json!({ "type": "integer", "minimum": 0, "maximum": 5 }),
                ),
                (
                    "generation",
                    json!({ "type": "integer", "minimum": 0, "maximum": u32::MAX }),
                ),
                ("queued", json!({ "type": "boolean", "default": false })),
            ]),
        ),
        cmd_variant(
            "blink_from_slot",
            "Trigger or queue Blink teleport from a specific Modular Spider Blink socket (0..5).",
            &["spider", "slot", "x", "y"],
            obj(vec![
                ("spider", unit_handle.clone()),
                ("unit", unit_handle.clone()),
                (
                    "slot",
                    json!({ "type": "integer", "minimum": 0, "maximum": 5 }),
                ),
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
            ]),
        ),
        cmd_variant(
            "sandbox_brush",
            "Sandbox: apply an editor brush (Clone, Kill, Delete, or FinishQueue) at world coordinates (x, y).",
            &["x", "y", "tool"],
            obj(vec![
                ("x", json!({ "type": "number" })),
                ("y", json!({ "type": "number" })),
                (
                    "tool",
                    json!({ "type": "string", "enum": ["Clone", "Kill", "Delete", "FinishQueue"] }),
                ),
            ]),
        ),
        cmd_variant(
            "sandbox_cycle_alliance",
            "Sandbox: cycle a player's team alliance across teams 0..=4.",
            &[],
            obj(vec![(
                "target_player",
                json!({ "type": "integer", "minimum": 0, "maximum": 9, "description": "Optional target player slot to cycle (defaults to 'player')." }),
            )]),
        ),
        schema::canonical(),
    ];

    for variant in &mut variants {
        let Some(kind) = variant["properties"]["type"]["const"].as_str() else {
            continue;
        };
        let requirements = match kind {
            "build_structure" => json!([
                {"anyOf":[{"required":["builder"]},{"required":["builders"]},{"required":["units"]}]},
                {"anyOf":[{"required":["structure"]},{"required":["unit_type"]}]}
            ]),
            "upgrade_structure" => {
                json!([{"anyOf":[{"required":["target_type"]},{"required":["unit_type"]}]}])
            }
            "repair" => json!([{"anyOf":[{"required":["builders"]},{"required":["units"]}]}]),
            "reclaim" => json!([
                {"anyOf":[{"required":["builders"]},{"required":["units"]}]},
                {"anyOf":[{"required":["target"]},{"required":["tile_x","tile_y"]},{"required":["x","y"]}]}
            ]),
            "reclaim_target" => json!([
                {"anyOf":[{"required":["builder"]},{"required":["builders"]},{"required":["units"]}]},
                {"oneOf":[
                    {"anyOf":[{"required":["target_wreck"]},{"required":["wreck"]}]},
                    {"anyOf":[{"required":["target_unit"]},{"required":["target"]}]}
                ]}
            ]),
            "load_transport" | "load_transport_queued" => {
                json!([{"anyOf":[{"required":["passengers"]},{"required":["units"]}]}])
            }
            "use_ability" => json!([
                {"anyOf":[{"required":["unit"]},{"required":["units"]}]},
                {"anyOf":[{"required":["x","y"]},{"not":{"anyOf":[{"required":["x"]},{"required":["y"]}]}}]}
            ]),
            "sandbox_set_freeze_ai" => {
                json!([{"anyOf":[{"required":["frozen"]},{"required":["enabled"]},{"required":["ticks"]}]}])
            }
            _ => continue,
        };
        variant["allOf"] = requirements;
    }
    json!({
        "oneOf": variants,
        "x-shorthandTypes": SHORTHAND_COMMAND_TYPES.as_slice()
    })
}

/// Converts a live [`SimCommand`] into a [`HeadlessCommand`] so `.rwr`-recordable commands
/// stay 100% bit-identical while direct Wave 15 Modular/Sandbox commands remain executable.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "1:1 deterministic mapping across all SimCommand variants into HeadlessCommand"
)]
pub fn sim_command_to_headless_command(
    cmd: SimCommand,
    tick: Tick,
    _fallback_player: PlayerId,
    next_sequence: &mut u32,
) -> HeadlessCommand {
    match cmd {
        SimCommand::Player { player, command } => {
            let seq = take_seq(next_sequence);
            HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
                tick,
                player,
                sequence: seq,
                command,
            }))
        }
        SimCommand::MoveSquad {
            team,
            order_id,
            squad_id,
            units,
            destination,
            policy,
            formation,
            queued,
        } => HeadlessCommand::Replay(ReplayCommand::MoveSquad {
            team,
            order_id,
            squad_id,
            units,
            destination,
            policy,
            formation,
            queued,
        }),
        SimCommand::RefineRoute {
            team,
            order_id,
            units,
            waypoints,
            policy,
        } => HeadlessCommand::Replay(ReplayCommand::RefineRoute {
            team,
            order_id,
            units,
            waypoints,
            policy,
        }),
        SimCommand::UpgradeStructure {
            team,
            structure,
            target_type,
        } => HeadlessCommand::Replay(ReplayCommand::UpgradeStructure {
            team,
            structure,
            target_type,
        }),
        SimCommand::RevertStructure { team, structure } => {
            HeadlessCommand::Replay(ReplayCommand::RevertStructure { team, structure })
        }
        SimCommand::SellStructure { team, structure } => {
            HeadlessCommand::Replay(ReplayCommand::SellStructure { team, structure })
        }
        SimCommand::CancelUpgrade { team, structure } => {
            HeadlessCommand::Replay(ReplayCommand::CancelUpgrade { team, structure })
        }
        SimCommand::CancelConstruction { team, structure } => {
            HeadlessCommand::Replay(ReplayCommand::CancelConstruction { team, structure })
        }
        SimCommand::RepairQueued {
            team,
            builders,
            target,
            queued,
        } => HeadlessCommand::Replay(ReplayCommand::RepairQueued {
            team,
            builders,
            target,
            queued,
        }),
        SimCommand::ReclaimQueued {
            team,
            builders,
            point,
            queued,
        } => HeadlessCommand::Replay(ReplayCommand::ReclaimQueued {
            team,
            builders,
            point,
            queued,
        }),
        SimCommand::SetRallyMode {
            team,
            factory,
            destination,
            mode,
        } => HeadlessCommand::Replay(ReplayCommand::SetRallyMode {
            team,
            factory,
            destination,
            mode: match mode {
                RallyMode::Move => 0,
                RallyMode::AttackMove => 1,
                RallyMode::Patrol => 2,
            },
        }),
        SimCommand::SetRallyTarget {
            team,
            factory,
            target,
        } => HeadlessCommand::Replay(ReplayCommand::SetRallyTarget {
            team,
            factory,
            target,
        }),
        SimCommand::TeamPing {
            player,
            point,
            kind,
            ..
        } => {
            let seq = take_seq(next_sequence);
            HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
                tick,
                player,
                sequence: seq,
                command: PlayerCommand::TeamPing { point, kind },
            }))
        }
        SimCommand::GuardQueued {
            team,
            units,
            target,
            queued,
        } => HeadlessCommand::Replay(ReplayCommand::GuardQueued {
            team,
            units,
            target,
            queued,
        }),
        SimCommand::LoadTransportQueued {
            team,
            transport,
            passengers,
            queued,
        } => HeadlessCommand::Replay(ReplayCommand::LoadTransportQueued {
            team,
            transport,
            passengers,
            queued,
        }),
        SimCommand::UnloadTransportQueued {
            team,
            transport,
            destination,
            queued,
        } => HeadlessCommand::Replay(ReplayCommand::UnloadTransportQueued {
            team,
            transport,
            destination,
            queued,
        }),
        SimCommand::QueueNukeMissile { team, silo, count } => {
            HeadlessCommand::Replay(ReplayCommand::QueueNukeMissile { team, silo, count })
        }
        SimCommand::QueueAntiNuke {
            team,
            launcher,
            count,
        } => HeadlessCommand::Replay(ReplayCommand::QueueAntiNuke {
            team,
            launcher,
            count,
        }),
        SimCommand::SetSubmerged {
            team,
            units,
            submerged,
        } => HeadlessCommand::Replay(ReplayCommand::SetSubmerged {
            team,
            units,
            submerged,
        }),
        SimCommand::AiDirectiveUpdate { team, directive } => {
            HeadlessCommand::Replay(ReplayCommand::AiDirectiveUpdate {
                team,
                posture: directive.posture,
                target_priority: directive.target_priority,
                attack_sector: directive.attack_sector,
                defend_sector: directive.defend_sector,
                preferred_domain: directive.preferred_domain,
                updated_tick: directive.updated_tick,
            })
        }
        SimCommand::SandboxSpawnUnit {
            team,
            owner,
            unit_type,
            pos,
            count,
        } => match owner {
            Some(owner) => HeadlessCommand::Replay(ReplayCommand::SandboxSpawnUnitOwned {
                team,
                owner,
                unit_type,
                pos,
                count,
            }),
            None => HeadlessCommand::Replay(ReplayCommand::SandboxSpawnUnit {
                team,
                unit_type,
                pos,
                count,
            }),
        },
        SimCommand::SandboxGrantCredits { team, delta } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxGrantCredits { team, delta })
        }
        SimCommand::SandboxCompleteConstruction { unit } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxCompleteConstruction { unit })
        }
        SimCommand::SandboxDestroyUnit { unit } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxDestroyUnit { unit })
        }
        SimCommand::SandboxSetTeam { unit, new_team } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxSetTeam { unit, new_team })
        }
        SimCommand::SandboxRevealFog { team, enabled } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxRevealFog { team, enabled })
        }
        SimCommand::SandboxSetHealth { unit, hp, shield } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxSetHealth { unit, hp, shield })
        }
        SimCommand::SandboxStockpileOrdnance { unit, count } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxStockpileOrdnance { unit, count })
        }
        SimCommand::ModularSlotAction {
            team,
            spider,
            slot_index,
            action,
        } => HeadlessCommand::Replay(ReplayCommand::ModularSlotAction {
            team,
            spider,
            slot_index,
            action,
        }),
        SimCommand::SandboxKillAt { pos, radius } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxKillAt { pos, radius })
        }
        SimCommand::SandboxDeleteAt { pos, radius } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxDeleteAt { pos, radius })
        }
        SimCommand::SandboxCloneAt { pos, count } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxCloneAt { pos, count })
        }
        SimCommand::SandboxFinishQueueAt { pos, radius } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxFinishQueueAt { pos, radius })
        }
        SimCommand::SandboxDropNuke { pos, team } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxDropNuke { pos, team })
        }
        SimCommand::SandboxSetInvincible { team, enabled } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxSetInvincible { team, enabled })
        }
        SimCommand::SandboxSetFreezeAi { team, ticks } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxSetFreezeAi { team, ticks })
        }
        SimCommand::SandboxBrush { pos, tool } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxBrush { pos, tool })
        }
        SimCommand::SandboxCycleAlliance { player } => {
            HeadlessCommand::Replay(ReplayCommand::SandboxCycleAlliance { player })
        }
        SimCommand::SandboxSetUnitTeamAt {
            pos,
            radius,
            new_team,
        } => HeadlessCommand::Replay(ReplayCommand::SandboxSetUnitTeamAt {
            pos,
            radius,
            new_team,
        }),
    }
}

/// Converts a live [`SimCommand`] into a `.rwr`-recordable [`ReplayCommand`] when representable.
#[must_use]
pub fn sim_command_to_replay_command(
    cmd: SimCommand,
    tick: Tick,
    fallback_player: PlayerId,
    next_sequence: &mut u32,
) -> Option<ReplayCommand> {
    match sim_command_to_headless_command(cmd, tick, fallback_player, next_sequence) {
        HeadlessCommand::Replay(rc) => Some(rc),
        HeadlessCommand::Direct(_) => None,
    }
}

fn take_seq(next_sequence: &mut u32) -> u32 {
    let seq = *next_sequence;
    *next_sequence = next_sequence.saturating_add(1);
    seq
}

fn stamped(
    tick: Tick,
    player: PlayerId,
    sequence: u32,
    command: PlayerCommand,
) -> (Tick, HeadlessCommand) {
    (
        tick,
        HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick,
            player,
            sequence,
            command,
        })),
    )
}

/// Resolves a unit/structure `code_name` or integer ID against `registry`.
///
/// # Errors
/// Returns `(-32602, msg)` if missing, malformed, or unknown.
pub fn resolve_required_unit_type(
    val: Option<&Value>,
    registry: &BakedRegistry,
    field: &str,
) -> Result<UnitTypeId, (i32, String)> {
    match val {
        None | Some(Value::Null) => Err((
            -32602,
            format!("missing required '{field}' (integer unit ID or code_name)"),
        )),
        Some(v) if v.is_u64() => {
            let raw = v.as_u64().unwrap_or(0);
            let id =
                u16::try_from(raw).map_err(|_| (-32602, format!("{field} out of range: {raw}")))?;
            Ok(UnitTypeId(id))
        }
        Some(v) if v.is_string() => {
            resolve_unit_type_from_str(v.as_str().unwrap_or_default(), registry)
        }
        Some(_) => Err((
            -32602,
            format!("'{field}' must be an integer ID or unit code_name string"),
        )),
    }
}

fn resolve_unit_type_from_str(
    name: &str,
    registry: &BakedRegistry,
) -> Result<UnitTypeId, (i32, String)> {
    if let Some(u) = registry.unit_by_code_name(name) {
        return Ok(u.id);
    }
    let t1_alias = format!("{name}_t1");
    if let Some(u) = registry.unit_by_code_name(&t1_alias) {
        return Ok(u.id);
    }
    Err((-32602, format!("unknown unit_type '{name}'")))
}

fn resolve_optional_unit_type(
    val: Option<&Value>,
    registry: &BakedRegistry,
) -> Result<UnitTypeId, (i32, String)> {
    match val {
        None | Some(Value::Null) => resolve_unit_type_from_str("tank", registry),
        other => resolve_required_unit_type(other, registry, "unit_type"),
    }
}

fn resolve_ability_id(
    val: Option<&Value>,
    world: &SimWorld,
    registry: &BakedRegistry,
) -> Result<AbilityId, (i32, String)> {
    match val {
        None | Some(Value::Null) => Err((
            -32602,
            String::from("missing required 'ability' (integer ID or code_name)"),
        )),
        Some(v) if v.is_u64() => {
            let raw = v.as_u64().unwrap_or(0);
            let id = u16::try_from(raw)
                .map_err(|_| (-32602, format!("ability id out of range: {raw}")))?;
            Ok(AbilityId(id))
        }
        Some(v) if v.is_string() => {
            let name = v.as_str().unwrap_or_default();
            registry
                .ability_by_code_name(name)
                .map(|a| a.id)
                .or_else(|| {
                    // P4AH-013: Resolve native Detonator ability data-driven via `SimWorld`
                    // rather than hardcoding ability code names in `rw-headless`.
                    let detonate_id = world.detonate_ability_id();
                    let proto = world.ability(detonate_id)?;
                    let short = proto
                        .code_name
                        .split_once(':')
                        .map_or(proto.code_name.as_str(), |(_, s)| s);
                    (proto.code_name == name || short == name).then_some(detonate_id)
                })
                .ok_or_else(|| (-32602, format!("unknown ability '{name}'")))
        }
        Some(_) => Err((
            -32602,
            String::from("'ability' must be an integer ID or code_name string"),
        )),
    }
}

/// Parses a single unit handle JSON object `{ index, generation? }` (default `generation = 1`).
///
/// # Errors
/// Returns `(-32602, msg)` if missing or malformed.
pub fn parse_single_unit_id(val: Option<&Value>, field: &str) -> Result<UnitId, (i32, String)> {
    let Some(v) = val else {
        return Err((
            -32602,
            format!("missing required unit handle object '{field}'"),
        ));
    };
    let index = v
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| {
            (
                -32602,
                format!("unit handle '{field}' must include a non-negative integer 'index'"),
            )
        })?;
    let generation = match v.get("generation") {
        None | Some(Value::Null) => 1,
        Some(g) => g
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| {
                (
                    -32602,
                    format!("unit handle '{field}.generation' must be a non-negative integer"),
                )
            })?,
    };
    Ok(UnitId::new(index, generation))
}

fn parse_single_wreck_id(
    val: Option<&Value>,
    field: &str,
) -> Result<rw_sim::WreckId, (i32, String)> {
    let Some(v) = val else {
        return Err((
            -32602,
            format!("missing required wreck handle object '{field}'"),
        ));
    };
    let index = v
        .get("index")
        .and_then(Value::as_u64)
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| {
            (
                -32602,
                format!("wreck handle '{field}' must include a non-negative integer 'index'"),
            )
        })?;
    let generation = match v.get("generation") {
        None | Some(Value::Null) => 1,
        Some(g) => g
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .ok_or_else(|| {
                (
                    -32602,
                    format!("wreck handle '{field}.generation' must be a non-negative integer"),
                )
            })?,
    };
    Ok(rw_sim::WreckId { index, generation })
}

fn parse_cancel_work_target(
    val: Option<&Value>,
    registry: &BakedRegistry,
) -> Result<rw_types::CancelWorkTarget, (i32, String)> {
    use rw_types::CancelWorkTarget as T;
    let Some(v) = val else {
        return Err((-32602, String::from("missing required 'action' field")));
    };
    if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        let lower = trimmed.to_ascii_lowercase();
        match lower.as_str() {
            "build_nuke" | "buildnuke" | "nuke" => return Ok(T::BuildNuke),
            "build_anti_nuke" | "buildantinuke" | "anti_nuke" => return Ok(T::BuildAntiNuke),
            "revert" => return Ok(T::Revert),
            "sell" => return Ok(T::Sell),
            "blink_upgrade" | "blinkupgrade" | "install_blink" => return Ok(T::BlinkUpgrade),
            "bee_explode" | "beeexplode" => return Ok(T::BeeExplode),
            "launch_nuke" | "launchnuke" => return Ok(T::LaunchNuke),
            "launch_scout_pod" | "launchscoutpod" => return Ok(T::LaunchScoutPod),
            "cast_blink" | "castblink" => return Ok(T::CastBlink),
            "deploy_convert" | "deployconvert" => return Ok(T::DeployConvert),
            "transform_convert" | "transformconvert" => return Ok(T::TransformConvert),
            "nautilus_submerge" | "nautilussubmerge" => return Ok(T::NautilusSubmerge),
            _ => {}
        }
        if let Some((verb, target_raw)) = trimmed.split_once(':') {
            let verb_lc = verb.trim().to_ascii_lowercase();
            let target_val = Value::String(target_raw.trim().to_owned());
            return match verb_lc.as_str() {
                "produce" | "produce_unit" => {
                    let ut = resolve_required_unit_type(Some(&target_val), registry, "action")?;
                    Ok(T::ProduceUnit(ut))
                }
                "upgrade" => {
                    let ut = resolve_required_unit_type(Some(&target_val), registry, "action")?;
                    Ok(T::Upgrade(ut))
                }
                _ => Err((
                    -32602,
                    format!(
                        "invalid cancel_work_action '{trimmed}' (expected build_nuke, build_anti_nuke, revert, sell, blink_upgrade, bee_explode, launch_nuke, launch_scout_pod, cast_blink, deploy_convert, transform_convert, nautilus_submerge, produce:<unit>, or upgrade:<unit>)"
                    ),
                )),
            };
        }
        return Err((
            -32602,
            format!(
                "invalid cancel_work_action '{trimmed}' (expected build_nuke, build_anti_nuke, revert, sell, blink_upgrade, bee_explode, launch_nuke, launch_scout_pod, cast_blink, deploy_convert, transform_convert, nautilus_submerge, produce:<unit>, or upgrade:<unit>)"
            ),
        ));
    }
    serde_json::from_value::<T>(v.clone())
        .map_err(|e| (-32602, format!("invalid cancel_work_action 'action': {e}")))
}

fn parse_unit_id_list(val: Option<&Value>, field: &str) -> Result<Vec<UnitId>, (i32, String)> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Err((
            -32602,
            format!("missing required '{field}' array of {{ index, generation? }} objects"),
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        out.push(parse_single_unit_id(Some(entry), field)?);
    }
    Ok(out)
}

fn parse_fixed_coord(val: &Value, field: &str) -> Result<Fixed, (i32, String)> {
    if let Some(i) = val.as_i64() {
        let scaled = i.saturating_mul(i64::from(Fixed::SCALE));
        return Ok(Fixed::from_raw_clamped_i64(scaled));
    }
    if let Some(f) = val.as_f64() {
        if !f.is_finite() {
            return Err((
                -32602,
                format!("coordinate '{field}' must be a finite number"),
            ));
        }
        let scaled = (f * f64::from(Fixed::SCALE))
            .round()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "scaled f64 is rounded and clamped strictly within i32::MIN..=i32::MAX"
        )]
        let raw = scaled as i32;
        return Ok(Fixed::from_raw(raw));
    }
    Err((-32602, format!("coordinate '{field}' must be a number")))
}

fn parse_vec2(item: &Value) -> Result<Vec2Fx, (i32, String)> {
    let x_val = item.get("x").ok_or_else(|| {
        (
            -32602,
            String::from("missing required numeric 'x' coordinate"),
        )
    })?;
    let y_val = item.get("y").ok_or_else(|| {
        (
            -32602,
            String::from("missing required numeric 'y' coordinate"),
        )
    })?;
    Ok(Vec2Fx::new(
        parse_fixed_coord(x_val, "x")?,
        parse_fixed_coord(y_val, "y")?,
    ))
}

fn parse_tile_pos(item: &Value) -> Result<TilePos, (i32, String)> {
    let tx = item
        .get("tile_x")
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| (-32602, String::from("missing required integer 'tile_x'")))?;
    let ty = item
        .get("tile_y")
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| (-32602, String::from("missing required integer 'tile_y'")))?;
    Ok(TilePos::new(tx, ty))
}

fn parse_waypoints_list(val: Option<&Value>) -> Result<Vec<Vec2Fx>, (i32, String)> {
    let arr = val
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| {
            (
                -32602,
                String::from("missing required non-empty array argument 'waypoints'"),
            )
        })?;
    if arr.len() > MAX_REFINE_ROUTE_WAYPOINTS {
        return Err((
            -32602,
            format!(
                "waypoints length {} exceeds maximum allowed ({MAX_REFINE_ROUTE_WAYPOINTS})",
                arr.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        if let Some(pair) = entry.as_array() {
            if pair.len() != 2 {
                return Err((
                    -32602,
                    String::from("array waypoint entries must contain exactly [x, y]"),
                ));
            }
            let x = parse_fixed_coord(&pair[0], "waypoints[].x")?;
            let y = parse_fixed_coord(&pair[1], "waypoints[].y")?;
            out.push(Vec2Fx::new(x, y));
        } else {
            out.push(parse_vec2(entry)?);
        }
    }
    Ok(out)
}

fn parse_reclaim_point(item: &Value, map: &MapData) -> Result<Vec2Fx, (i32, String)> {
    if non_null(item, "tile_x").is_some() || non_null(item, "tile_y").is_some() {
        let tile = parse_tile_pos(item)?;
        return Ok(map.tile_to_world_center(tile));
    }
    if non_null(item, "x").is_some() || non_null(item, "y").is_some() {
        return parse_vec2(item);
    }
    Err((
        -32602,
        String::from("reclaim requires 'target', ('tile_x', 'tile_y'), or ('x', 'y')"),
    ))
}

fn parse_route_policy(val: Option<&Value>) -> Result<RoutePolicy, (i32, String)> {
    match val {
        None | Some(Value::Null) => Ok(RoutePolicy::Direct),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| (-32602, String::from("'policy' must be a string")))?;
            match s {
                "Direct" | "direct" => Ok(RoutePolicy::Direct),
                "ForcedDirect" | "forced_direct" => Ok(RoutePolicy::ForcedDirect),
                "SafeFlank" | "safe_flank" => Ok(RoutePolicy::SafeFlank),
                "HoldStay" | "hold_stay" | "HoldSafe" | "hold_safe" => Ok(RoutePolicy::HoldSafe),
                "StageEscort" | "stage_escort" => Ok(RoutePolicy::StageEscort),
                "Retreat" | "retreat" => Ok(RoutePolicy::Retreat),
                other => Err((
                    -32602,
                    format!(
                        "invalid route policy '{other}' (expected Direct, ForcedDirect, SafeFlank, HoldStay/HoldSafe, StageEscort, or Retreat)"
                    ),
                )),
            }
        }
    }
}

fn parse_formation(val: Option<&Value>) -> Result<Formation, (i32, String)> {
    match val {
        None | Some(Value::Null) => Ok(Formation::Default),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| (-32602, String::from("'formation' must be a string")))?;
            match s {
                "Default" | "default" => Ok(Formation::Default),
                "TanksFront" | "tanks_front" => Ok(Formation::TanksFront),
                "SpreadAntiSplash" | "spread_anti_splash" => Ok(Formation::SpreadAntiSplash),
                "TightColumn" | "tight_column" => Ok(Formation::TightColumn),
                other => Err((
                    -32602,
                    format!(
                        "invalid formation '{other}' (expected Default, TanksFront, SpreadAntiSplash, or TightColumn)"
                    ),
                )),
            }
        }
    }
}

fn parse_stance(val: Option<&Value>) -> Result<Stance, (i32, String)> {
    let Some(v) = val else {
        return Err((-32602, String::from("missing required string 'stance'")));
    };
    let s = v
        .as_str()
        .ok_or_else(|| (-32602, String::from("'stance' must be a string")))?;
    match s.trim().to_ascii_lowercase().as_str() {
        "aggressive" => Ok(Stance::Aggressive),
        "defensive" | "guard_area" | "guardarea" => Ok(Stance::Defensive),
        "holdposition" | "hold_position" | "only_in_range" | "onlyinrange" => {
            Ok(Stance::HoldPosition)
        }
        "returnfire" | "return_fire" => Ok(Stance::ReturnFire),
        "holdfire" | "hold_fire" => Ok(Stance::HoldFire),
        "scout" => Ok(Stance::Scout),
        other => Err((
            -32602,
            format!(
                "invalid stance '{other}' (expected Aggressive, Defensive/guard_area, HoldPosition, ReturnFire, HoldFire, or Scout)"
            ),
        )),
    }
}

fn parse_modular_slot_kind(raw: &str) -> Option<ModularSlotKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "small_gun" | "smallgun" => Some(ModularSlotKind::SmallGun),
        "small_gun_t2" | "smallgunt2" => Some(ModularSlotKind::SmallGunT2),
        "gun_turret" | "gunturret" | "turret" => Some(ModularSlotKind::GunTurret),
        "gun_turret_t2" | "gunturrett2" | "turret_t2" => Some(ModularSlotKind::GunTurretT2),
        "artillery" => Some(ModularSlotKind::Artillery),
        "lightning" => Some(ModularSlotKind::Lightning),
        "aa_turret" | "aaturret" => Some(ModularSlotKind::AaTurret),
        "aa_turret_t2" | "aaturrett2" => Some(ModularSlotKind::AaTurretT2),
        "aa_flak" | "aaflak" | "flak" => Some(ModularSlotKind::AaFlak),
        "fabricator" => Some(ModularSlotKind::Fabricator),
        "fabricator_t2" | "fabricatort2" => Some(ModularSlotKind::FabricatorT2),
        "shield_gen" | "shieldgen" | "shield" => Some(ModularSlotKind::ShieldGen),
        "laser_defense" | "laserdefense" => Some(ModularSlotKind::LaserDefense),
        "anti_nuke" | "antinuke" => Some(ModularSlotKind::AntiNuke),
        "speed" => Some(ModularSlotKind::Speed),
        "blink" => Some(ModularSlotKind::Blink),
        _ => None,
    }
}

fn parse_modular_slot_action(val: Option<&Value>) -> Result<ModularSlotAction, (i32, String)> {
    let Some(v) = val else {
        return Err((-32602, String::from("missing required string 'action'")));
    };
    let s = v
        .as_str()
        .ok_or_else(|| (-32602, String::from("'action' must be a string")))?
        .trim();
    if s.eq_ignore_ascii_case("reclaim") {
        return Ok(ModularSlotAction::Reclaim);
    }
    if s.eq_ignore_ascii_case("cancel") {
        return Ok(ModularSlotAction::Cancel);
    }
    if s.eq_ignore_ascii_case("build_interceptor") {
        return Ok(ModularSlotAction::BuildInterceptor);
    }
    if s.eq_ignore_ascii_case("toggle_anti_nuke") {
        return Ok(ModularSlotAction::ToggleAntiNuke);
    }
    if let Some((verb, kind_str)) = s.split_once(':') {
        let verb_lc = verb.trim().to_ascii_lowercase();
        if verb_lc == "cancel" {
            let trimmed = kind_str.trim();
            if trimmed.eq_ignore_ascii_case("reclaim") {
                return Ok(ModularSlotAction::CancelKind(
                    rw_types::ModularSlotCancelKind::Reclaim,
                ));
            }
            if trimmed.eq_ignore_ascii_case("build_interceptor")
                || trimmed.eq_ignore_ascii_case("interceptor")
            {
                return Ok(ModularSlotAction::CancelKind(
                    rw_types::ModularSlotCancelKind::BuildInterceptor,
                ));
            }
            let kind = parse_modular_slot_kind(trimmed).ok_or_else(|| {
                (
                    -32602,
                    format!("unknown modular cancel kind '{kind_str}' in action '{s}'"),
                )
            })?;
            return Ok(ModularSlotAction::CancelKind(
                rw_types::ModularSlotCancelKind::Upgrade(kind),
            ));
        }
        let kind = parse_modular_slot_kind(kind_str).ok_or_else(|| {
            (
                -32602,
                format!("unknown modular slot kind '{kind_str}' in action '{s}'"),
            )
        })?;
        match verb_lc.as_str() {
            "install" => return Ok(ModularSlotAction::Install(kind)),
            "upgrade" => return Ok(ModularSlotAction::Upgrade(kind)),
            _ => {}
        }
    }
    Err((
        -32602,
        format!(
            "invalid modular_slot_action '{s}' (expected 'install:<kind>', 'upgrade:<kind>', 'reclaim', 'cancel', 'build_interceptor', 'toggle_anti_nuke', or 'cancel:<reclaim|build_interceptor|kind>')"
        ),
    ))
}

fn parse_optional_team_id(val: Option<&Value>) -> Result<Option<TeamId>, (i32, String)> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let raw = v.as_u64().ok_or_else(|| {
                (
                    -32602,
                    String::from("'team' must be a non-negative integer or null"),
                )
            })?;
            let id =
                u8::try_from(raw).map_err(|_| (-32602, format!("team id out of range: {raw}")))?;
            Ok(Some(TeamId(id)))
        }
    }
}

fn parse_optional_non_negative_fixed(
    item: &Value,
    key: &str,
    default: Fixed,
) -> Result<Fixed, (i32, String)> {
    match item.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let fx = parse_fixed_coord(v, key)?;
            if fx < Fixed::ZERO {
                return Err((-32602, format!("argument '{key}' must be >= 0")));
            }
            Ok(fx)
        }
    }
}

fn parse_rally_mode(val: Option<&Value>) -> Result<RallyMode, (i32, String)> {
    match val {
        None | Some(Value::Null) => Ok(RallyMode::Move),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| (-32602, String::from("'mode' must be a string")))?;
            match s.trim().to_ascii_lowercase().as_str() {
                "move" => Ok(RallyMode::Move),
                "attackmove" | "attack_move" | "attack-move" => Ok(RallyMode::AttackMove),
                "patrol" => Ok(RallyMode::Patrol),
                other => Err((
                    -32602,
                    format!("invalid rally mode '{other}' (expected Move, AttackMove, or Patrol)"),
                )),
            }
        }
    }
}

fn parse_ping_kind(val: Option<&Value>) -> Result<PingKind, (i32, String)> {
    match val {
        None | Some(Value::Null) => Ok(PingKind::Alert),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| (-32602, String::from("'kind' must be a string")))?;
            match s.trim().to_ascii_lowercase().as_str() {
                "alert" => Ok(PingKind::Alert),
                "attack" => Ok(PingKind::Attack),
                "defend" => Ok(PingKind::Defend),
                "build" => Ok(PingKind::Build),
                "upgrade" => Ok(PingKind::Upgrade),
                "ok" => Ok(PingKind::Ok),
                "no" => Ok(PingKind::No),
                "happy" => Ok(PingKind::Happy),
                "sad" => Ok(PingKind::Sad),
                "retreat" => Ok(PingKind::Retreat),
                "nuke" => Ok(PingKind::Nuke),
                other => Err((
                    -32602,
                    format!(
                        "invalid ping kind '{other}' (expected Alert, Attack, Defend, Build, Upgrade, Ok, No, Happy, Sad, Retreat, or Nuke)"
                    ),
                )),
            }
        }
    }
}

fn non_null<'a>(obj: &'a Value, key: &str) -> Option<&'a Value> {
    obj.get(key).filter(|v| !v.is_null())
}

fn with_any_of(mut schema: Value, any_of: Value) -> Value {
    if let Some(obj) = schema.as_object_mut() {
        obj.insert(String::from("anyOf"), any_of);
    }
    schema
}

fn validate_raw_player_command(cmd: &PlayerCommand) -> Result<(), (i32, String)> {
    match cmd {
        PlayerCommand::RefineRoute { waypoints, .. } => {
            if waypoints.is_empty() {
                return Err((
                    -32602,
                    String::from("refine_route 'waypoints' must not be empty"),
                ));
            }
            if waypoints.len() > MAX_REFINE_ROUTE_WAYPOINTS {
                return Err((
                    -32602,
                    format!(
                        "waypoints length {} exceeds maximum allowed ({MAX_REFINE_ROUTE_WAYPOINTS})",
                        waypoints.len()
                    ),
                ));
            }
        }
        PlayerCommand::QueueProduction { count, .. } => {
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) {
                return Err((
                    -32602,
                    format!(
                        "queue_unit 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                    ),
                ));
            }
        }
        PlayerCommand::QueueNukeMissile { count, .. } => {
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) {
                return Err((
                    -32602,
                    format!(
                        "queue_nuke 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                    ),
                ));
            }
        }
        PlayerCommand::QueueAntiNuke { count, .. } => {
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) {
                return Err((
                    -32602,
                    format!(
                        "queue_anti_nuke 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                    ),
                ));
            }
        }
        PlayerCommand::ModularSlotAction { slot_index, .. } if *slot_index >= 6 => {
            return Err((
                -32602,
                format!("'slot_index' must be in 0..6 (got {slot_index})"),
            ));
        }
        PlayerCommand::AttackAttachment { slot, .. }
        | PlayerCommand::BlinkFromSlot { slot, .. }
            if *slot >= 6 =>
        {
            return Err((-32602, format!("'slot' must be in 0..6 (got {slot})")));
        }
        _ => {}
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "validates schema bounds across every raw ReplayCommand variant"
)]
fn validate_raw_replay_command(
    rc: &ReplayCommand,
    registry: &BakedRegistry,
) -> Result<(), (i32, String)> {
    match rc {
        ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
            validate_raw_player_command(&sc.command)?;
        }
        ReplayCommand::RefineRoute { waypoints, .. } => {
            if waypoints.is_empty() {
                return Err((
                    -32602,
                    String::from("refine_route 'waypoints' must not be empty"),
                ));
            }
            if waypoints.len() > MAX_REFINE_ROUTE_WAYPOINTS {
                return Err((
                    -32602,
                    format!(
                        "waypoints length {} exceeds maximum allowed ({MAX_REFINE_ROUTE_WAYPOINTS})",
                        waypoints.len()
                    ),
                ));
            }
        }
        ReplayCommand::SetRallyMode { mode, .. } if *mode > 2 => {
            return Err((
                -32602,
                format!("set_rally_mode 'mode' must be in 0..=2 (got {mode})"),
            ));
        }
        ReplayCommand::QueueNukeMissile { count, .. }
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) =>
        {
            return Err((
                -32602,
                format!(
                    "queue_nuke 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                ),
            ));
        }
        ReplayCommand::QueueAntiNuke { count, .. }
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) =>
        {
            return Err((
                -32602,
                format!(
                    "queue_anti_nuke 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                ),
            ));
        }
        ReplayCommand::SandboxSpawnUnit {
            unit_type, count, ..
        }
        | ReplayCommand::SandboxSpawnUnitOwned {
            unit_type, count, ..
        } => {
            if registry.unit(*unit_type).is_none() {
                return Err((-32602, format!("unknown unit_type id {}", unit_type.0)));
            }
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) {
                return Err((
                    -32602,
                    format!(
                        "sandbox_spawn_unit 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                    ),
                ));
            }
        }
        ReplayCommand::SandboxCloneAt { count, .. }
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) =>
        {
            return Err((
                -32602,
                format!(
                    "sandbox_clone_at 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                ),
            ));
        }
        ReplayCommand::SandboxStockpileOrdnance { count, .. }
            if !(1..=MAX_SANDBOX_SPAWN_COUNT).contains(count) =>
        {
            return Err((
                -32602,
                format!(
                    "sandbox_stockpile_ordnance 'count' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {count})"
                ),
            ));
        }
        ReplayCommand::SandboxSetHealth { hp, shield, .. } => {
            if *hp < 1 {
                return Err((
                    -32602,
                    format!("sandbox_set_health 'hp' must be >= 1 (got {hp})"),
                ));
            }
            if let Some(s) = shield
                && *s < 0
            {
                return Err((
                    -32602,
                    format!("sandbox_set_health 'shield' must be >= 0 (got {s})"),
                ));
            }
        }
        ReplayCommand::ModularSlotAction { slot_index, .. } if *slot_index >= 6 => {
            return Err((
                -32602,
                format!("'slot_index' must be in 0..6 (got {slot_index})"),
            ));
        }
        ReplayCommand::SandboxKillAt { radius, .. }
        | ReplayCommand::SandboxDeleteAt { radius, .. }
        | ReplayCommand::SandboxFinishQueueAt { radius, .. }
        | ReplayCommand::SandboxSetUnitTeamAt { radius, .. }
            if *radius < Fixed::ZERO =>
        {
            return Err((-32602, String::from("argument 'radius' must be >= 0")));
        }
        _ => {}
    }
    Ok(())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "matches SimWorld binary32 pixel coordinate projection"
)]
fn fixed_to_px_f32(v: Fixed) -> f32 {
    (v.to_raw() as f32 / Fixed::SCALE as f32) * 20.0_f32
}

fn validate_nuke_launch_target_range(
    world: &SimWorld,
    u: &UnitState,
    target: Vec2Fx,
    ability_range: Option<Fixed>,
) -> Result<(), CommandRejection> {
    let Some((min_px, default_max_px)) = world.nuke_launch_range_bounds_px(u.unit_type) else {
        return Err(CommandRejection::new(
            "not_a_nuke_silo",
            format!("unit {:?} is not a nuclear missile silo", u.id),
        ));
    };
    let max_px_opt = ability_range
        .filter(|&r| r > Fixed::ZERO)
        .map(fixed_to_px_f32)
        .or(default_max_px);
    let dx = fixed_to_px_f32(u.pos.x) - fixed_to_px_f32(target.x);
    let dy = fixed_to_px_f32(u.pos.y) - fixed_to_px_f32(target.y);
    let dist_sq = dx * dx + dy * dy;
    if min_px > 0.0_f32 && dist_sq < min_px * min_px {
        return Err(CommandRejection::new(
            "target_too_close",
            format!(
                "nuke target is within minimum launch range ({:.1} tiles)",
                f64::from(min_px) / 20.0
            ),
        ));
    }
    if let Some(max_px) = max_px_opt
        && dist_sq > max_px * max_px
    {
        return Err(CommandRejection::new(
            "target_out_of_range",
            format!(
                "nuke target exceeds maximum launch range ({:.2} tiles)",
                f64::from(max_px) / 20.0
            ),
        ));
    }
    if ability_range.is_none()
        && world
            .unit(u.id)
            .is_some_and(|w| w.stored_nukes > 0 && w.pos == u.pos)
        && !world.can_launch_nuke_at(u.id, target)
    {
        return Err(CommandRejection::new(
            "target_out_of_range",
            String::from("nuke target is outside valid launch range"),
        ));
    }
    Ok(())
}

#[inline]
#[expect(
    clippy::cast_precision_loss,
    reason = "matches SimWorld binary32 pixel conversion"
)]
fn fixed_to_pixels(v: Fixed) -> f32 {
    (v.to_raw() as f32 / Fixed::SCALE as f32) * 20.0
}

fn transform_ability_has_duration(ab_proto: &AbilityProto) -> bool {
    if let Some(rate) = ab_proto.build_speed_rate {
        if !rate.is_finite() || rate <= 0.0 {
            return false;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped non-negative build_speed_rate in millionths fits in u32"
        )]
        let step = (rate.min(1.0) * 1_000_000.0).round() as u32;
        return step > 0;
    }
    ab_proto.cast_ticks.is_some_and(|t| t > 0)
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "fog-fair and upcoming-tick modular/ability admission matching SimWorld::can_activate_ability"
)]
fn can_activate_ability_for_unit(
    world: &SimWorld,
    admission: Option<&Admission<'_>>,
    team: TeamId,
    player: Option<PlayerId>,
    u: &UnitState,
    ab_proto: &AbilityProto,
    target_point: Option<Vec2Fx>,
    has_mod_sink: bool,
    respect_fog: bool,
) -> bool {
    use rw_types::AbilityEffect as E;

    let isolated_player = (!world.shares_fog_with_allies())
        .then_some(player)
        .flatten();
    let is_tile_explored = |tile: TilePos| -> bool {
        if let Some(st) = admission {
            st.is_tile_explored_for(player, team, tile)
        } else if let Some(vp) = isolated_player {
            world.fog().is_reveal_all(team)
                || world.player_fog_tile_state(vp, tile) != FogState::Unexplored
        } else {
            world.fog().is_reveal_all(team)
                || world.fog().tile_state(team, tile) != FogState::Unexplored
        }
    };
    let is_unit_visible = |other: &UnitState| -> bool {
        if let Some(st) = admission {
            st.is_unit_visible_for(player, team, other.id, true)
        } else if let Some(vp) = isolated_player {
            other.owner == vp
                || world.unit_visibility_for_player(vp, other.id) == UnitVisibility::Visible
        } else {
            other.team == team || world.unit_visibility(team, other.id) == UnitVisibility::Visible
        }
    };

    let base_ability = ab_proto.effect_kind();
    if base_ability == E::LaunchNuke {
        return world.nukes_allowed()
            && world.config().nukes_enabled
            && !u.under_construction
            && !u.is_embarked()
            && u.stored_nukes > 0
            && target_point.is_some_and(|pt| {
                validate_nuke_launch_target_range(world, u, pt, Some(ab_proto.range)).is_ok()
            });
    }
    if u.under_construction || u.is_embarked() {
        return false;
    }
    if ab_proto.requires_target() && target_point.is_none() {
        return false;
    }
    if let Some(kind) = base_ability.module_weapon_slot()
        && !world
            .registry()
            .unit(u.unit_type)
            .is_some_and(|p| p.supports_module(kind))
    {
        return false;
    }
    if respect_fog
        && base_ability == E::Blink
        && let Some(dest) = target_point
    {
        let clamped = world.map().clamp_tile(world.map().world_to_tile(dest));
        if !is_tile_explored(clamped) {
            return false;
        }
    }
    if respect_fog && base_ability == E::SpawnPods {
        let target_ok = target_point.is_some_and(|pt| {
            let tile = world.map().world_to_tile(pt);
            if world.map().tile_at(tile).is_none() {
                return false;
            }
            if !is_tile_explored(tile) {
                return false;
            }
            let limit_px = fixed_to_pixels(ab_proto.range);
            if limit_px > 0.0_f32 {
                let dx = fixed_to_pixels(pt.x) - fixed_to_pixels(u.pos.x);
                let dy = fixed_to_pixels(pt.y) - fixed_to_pixels(u.pos.y);
                if dx * dx + dy * dy > limit_px * limit_px {
                    return false;
                }
            }
            if !world
                .pathing()
                .is_terrain_passable_ext(tile, MoveDomain::Hover, false)
            {
                return false;
            }
            !world.units().dense_slice().iter().any(|other| {
                !admission.is_some_and(|st| st.is_removed(other.id))
                    && world.occupies_grid(other)
                    && is_unit_visible(other)
                    && world
                        .structure_layout(other.unit_type)
                        .blocking(world.structure_anchor(other), MoveDomain::Hover)
                        .contains(tile)
            })
        });
        return !world.unit_profile(u.unit_type).submerged_form(u)
            && u.scout_bot_cast_ticks == 0
            && target_ok
            && ab_proto.cast_ticks.is_some_and(|t| t > 0)
            && ab_proto.spawn_count.unwrap_or(1) > 0
            && ab_proto
                .spawn_unit
                .as_deref()
                .and_then(|code| world.registry().unit_by_code_name(code))
                .is_some();
    }
    if respect_fog && base_ability == E::Transform {
        if !transform_ability_has_duration(ab_proto)
            || u.transform_ticks > 0
            || u.is_deployed
            || u.deploy_transition_ticks > 0
        {
            return false;
        }
        if u.move_domain == MoveDomain::Air {
            let tile = world.map().world_to_tile(u.pos);
            if world.map().tile_at(tile).is_none()
                || !world
                    .pathing()
                    .is_terrain_passable_ext(tile, MoveDomain::Land, false)
            {
                return false;
            }
            return !world.units().dense_slice().iter().any(|other| {
                !admission.is_some_and(|st| st.is_removed(other.id))
                    && world.occupies_grid(other)
                    && is_unit_visible(other)
                    && world
                        .structure_layout(other.unit_type)
                        .blocking(world.structure_anchor(other), MoveDomain::Land)
                        .contains(tile)
            });
        }
        return true;
    }

    // Check projected modular slot occupancy, upgrades, reclaim, and Blink readiness against
    // `upcoming_sim_clock_ms(world)` directly so boundary-tick cooldown expiries and same-tick
    // bookings match `SimWorld::step` (which advances `sim_clock_ms` before draining commands).
    let profile = world.unit_profile(u.unit_type);
    if profile.max_module_slots > 0 {
        let max_slots = usize::from(profile.max_module_slots).min(6);
        let upcoming_clock = upcoming_sim_clock_ms(world);
        match base_ability {
            E::ModularInstallSmallGun
            | E::ModularInstallTurret
            | E::ModularInstallArtillery
            | E::ModularInstallLightning
            | E::ModularInstallAaTurret
            | E::ModularInstallFabricator
            | E::ModularInstallShieldGen
            | E::ModularInstallLaserDefense
            | E::ModularInstallSpeed
            | E::ModularInstallBlink => {
                return (0..max_slots).any(|idx| {
                    !u.modular_slots[idx].is_occupied()
                        && u.modular_slot_children[idx].cooldown_until_ms <= upcoming_clock
                });
            }
            E::ModularInstallAntiNuke => {
                return world.nukes_allowed()
                    && world.config().nukes_enabled
                    && (0..max_slots).any(|idx| {
                        !u.modular_slots[idx].is_occupied()
                            && u.modular_slot_children[idx].cooldown_until_ms <= upcoming_clock
                    });
            }
            E::ModularUpgradeSmallGunT2
            | E::ModularUpgradeTurretT2
            | E::ModularUpgradeAaTurretT2
            | E::ModularUpgradeAaFlak
            | E::ModularUpgradeFabricatorT2 => {
                let target_kind = match base_ability {
                    E::ModularUpgradeSmallGunT2 => ModularSlotKind::SmallGunT2,
                    E::ModularUpgradeTurretT2 => ModularSlotKind::GunTurretT2,
                    E::ModularUpgradeAaTurretT2 => ModularSlotKind::AaTurretT2,
                    E::ModularUpgradeAaFlak => ModularSlotKind::AaFlak,
                    _ => ModularSlotKind::FabricatorT2,
                };
                return target_kind.required_base_slot().is_some_and(|req| {
                    (0..max_slots).any(|idx| {
                        u.modular_slots[idx].kind == req
                            && u.modular_slot_children[idx].work_queue.is_empty()
                            && u.modular_slot_children[idx].cooldown_until_ms <= upcoming_clock
                    })
                });
            }
            E::ModularReclaimSlot => {
                return (0..max_slots).any(|idx| {
                    let s = u.modular_slots[idx];
                    let w = u.modular_slot_work[idx];
                    let c = &u.modular_slot_children[idx];
                    s.is_occupied()
                        && c.cooldown_until_ms <= upcoming_clock
                        && (!w.completed
                            || !c
                                .work_queue
                                .iter()
                                .any(|i| i.kind == rw_sim::unit::ModularSlotQueueKind::Reclaim))
                });
            }
            E::Blink => {
                let Some(dest) = target_point else {
                    return false;
                };
                if ab_proto.blink_cast_ticks.is_none_or(|t| t == 0) {
                    return false;
                }
                let clamped = world.map().clamp_world_pos(dest);
                let target_tile = world.map().clamp_tile(world.map().world_to_tile(clamped));
                if !world
                    .pathing()
                    .is_terrain_passable_ext(target_tile, MoveDomain::Hover, false)
                {
                    return false;
                }
                return (0..max_slots).any(|s_idx| {
                    if u.modular_slots[s_idx].kind != ModularSlotKind::Blink {
                        return false;
                    }
                    let child = &u.modular_slot_children[s_idx];
                    if child.cooldown_until_ms > upcoming_clock
                        || child.blink_cooldown_until_ms > upcoming_clock
                        || child.queued_blink.is_some()
                    {
                        return false;
                    }
                    ab_proto.range <= Fixed::ZERO
                        || u.modular_slot_world_pos(s_idx).distance(clamped) <= ab_proto.range
                });
            }
            _ => {}
        }
    }
    world.can_activate_ability(u.id, ab_proto, target_point, has_mod_sink)
}

fn parse_bounded_count_u16(
    item: &Value,
    key: &str,
    default: u16,
    cmd_label: &str,
) -> Result<u16, (i32, String)> {
    let raw = optional_u64(item, key, u64::from(default))?;
    if !(1..=u64::from(MAX_SANDBOX_SPAWN_COUNT)).contains(&raw) {
        return Err((
            -32602,
            format!(
                "{cmd_label} '{key}' must be between 1 and {MAX_SANDBOX_SPAWN_COUNT} (got {raw})"
            ),
        ));
    }
    u16::try_from(raw).map_err(|_| (-32602, format!("'{key}' out of range")))
}

fn optional_u64(args: &Value, key: &str, default: u64) -> Result<u64, (i32, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| {
            (
                -32602,
                format!("argument '{key}' must be a non-negative integer"),
            )
        }),
    }
}

fn optional_bool(args: &Value, key: &str, default: bool) -> Result<bool, (i32, String)> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| (-32602, format!("argument '{key}' must be a boolean"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rw_sim::unit_ids;

    #[test]
    fn sim_command_to_replay_command_preserves_all_five_sandbox_variants() {
        let cases = vec![
            (
                SimCommand::SandboxDestroyUnit {
                    unit: UnitId::new(7, 2),
                },
                ReplayCommand::SandboxDestroyUnit {
                    unit: UnitId::new(7, 2),
                },
            ),
            (
                SimCommand::SandboxSetTeam {
                    unit: UnitId::new(11, 1),
                    new_team: TeamId(3),
                },
                ReplayCommand::SandboxSetTeam {
                    unit: UnitId::new(11, 1),
                    new_team: TeamId(3),
                },
            ),
            (
                SimCommand::SandboxRevealFog {
                    team: TeamId(1),
                    enabled: true,
                },
                ReplayCommand::SandboxRevealFog {
                    team: TeamId(1),
                    enabled: true,
                },
            ),
            (
                SimCommand::SandboxSetHealth {
                    unit: UnitId::new(4, 1),
                    hp: 125,
                    shield: Some(50),
                },
                ReplayCommand::SandboxSetHealth {
                    unit: UnitId::new(4, 1),
                    hp: 125,
                    shield: Some(50),
                },
            ),
            (
                SimCommand::SandboxStockpileOrdnance {
                    unit: UnitId::new(9, 1),
                    count: 3,
                },
                ReplayCommand::SandboxStockpileOrdnance {
                    unit: UnitId::new(9, 1),
                    count: 3,
                },
            ),
        ];

        let mut seq = 1_u32;
        for (sim_cmd, expected_replay) in cases {
            let converted =
                sim_command_to_replay_command(sim_cmd.clone(), Tick(42), PlayerId(0), &mut seq)
                    .expect("replay-representable sandbox command");
            assert_eq!(converted, expected_replay);
            assert_eq!(converted.to_sim_command(), sim_cmd);
        }
    }

    #[test]
    fn stance_parsing_accepts_return_fire_and_rw_aliases() {
        assert_eq!(
            parse_stance(Some(&json!("return_fire"))).expect("return_fire"),
            Stance::ReturnFire
        );
        assert_eq!(
            parse_stance(Some(&json!("ReturnFire"))).expect("ReturnFire"),
            Stance::ReturnFire
        );
        assert_eq!(
            parse_stance(Some(&json!("guard_area"))).expect("guard_area"),
            Stance::Defensive
        );
        assert_eq!(
            parse_stance(Some(&json!("hold_position"))).expect("hold_position"),
            Stance::HoldPosition
        );
        assert_eq!(
            parse_stance(Some(&json!("only_in_range"))).expect("only_in_range"),
            Stance::HoldPosition
        );
        assert_eq!(
            parse_stance(Some(&json!("aggressive"))).expect("aggressive"),
            Stance::Aggressive
        );
        assert_eq!(
            parse_stance(Some(&json!("hold_fire"))).expect("hold_fire"),
            Stance::HoldFire
        );
    }

    #[test]
    fn sim_command_to_headless_command_preserves_all_nine_wave15_direct_variants() {
        let direct_cmds = vec![
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: UnitId::new(1, 1),
                slot_index: 2,
                action: ModularSlotAction::Install(ModularSlotKind::Fabricator),
            },
            SimCommand::SandboxKillAt {
                pos: Vec2Fx::from_ints(10, 10),
                radius: Fixed::from_int(3),
            },
            SimCommand::SandboxDeleteAt {
                pos: Vec2Fx::from_ints(12, 12),
                radius: Fixed::from_int(2),
            },
            SimCommand::SandboxCloneAt {
                pos: Vec2Fx::from_ints(14, 14),
                count: 2,
            },
            SimCommand::SandboxFinishQueueAt {
                pos: Vec2Fx::from_ints(16, 16),
                radius: Fixed::from_int(4),
            },
            SimCommand::SandboxDropNuke {
                pos: Vec2Fx::from_ints(20, 20),
                team: TeamId(0),
            },
            SimCommand::SandboxSetInvincible {
                team: Some(TeamId(0)),
                enabled: true,
            },
            SimCommand::SandboxSetFreezeAi {
                team: None,
                ticks: 600,
            },
            SimCommand::SandboxSetUnitTeamAt {
                pos: Vec2Fx::from_ints(24, 24),
                radius: Fixed::from_int(3),
                new_team: TeamId(1),
            },
        ];

        let mut seq = 1_u32;
        for sc in direct_cmds {
            let hc = sim_command_to_headless_command(sc.clone(), Tick(5), PlayerId(0), &mut seq);
            let rc = hc
                .as_replay_command()
                .expect("all 9 Wave 15 commands must record into ReplayCommand");
            assert_eq!(rc.to_sim_command(), sc);
            assert_eq!(hc.to_sim_command(), sc);
            let converted =
                sim_command_to_replay_command(sc.clone(), Tick(5), PlayerId(0), &mut seq)
                    .expect("sim_command_to_replay_command must preserve all 9 Wave 15 commands");
            assert_eq!(converted.to_sim_command(), sc);
        }
    }

    #[test]
    fn issue_commands_schema_documents_every_shorthand_type() {
        let schema = issue_commands_item_schema();
        let variants = schema["oneOf"].as_array().expect("oneOf variants");
        assert_eq!(variants.len(), SHORTHAND_COMMAND_TYPES.len() + 1);
        for kind in SHORTHAND_COMMAND_TYPES {
            assert!(
                variants
                    .iter()
                    .any(|v| v["properties"]["type"]["const"] == kind),
                "missing oneOf schema variant for shorthand '{kind}'"
            );
        }
        let canonical = variants.last().expect("canonical alternatives")["oneOf"]
            .as_array()
            .expect("canonical variants");
        for branch in canonical {
            assert_eq!(branch["additionalProperties"], false);
            let required = branch["required"]
                .as_array()
                .expect("required envelope fields");
            assert_eq!(
                required.len(),
                if branch["properties"]["command"].is_object() {
                    4
                } else {
                    1
                }
            );
            assert!(!required.contains(&json!("type")));
        }
        let direct = &canonical[0];
        assert_eq!(
            direct["required"],
            json!(["tick", "sequence", "player", "command"])
        );
        let commands = direct["properties"]["command"]["oneOf"]
            .as_array()
            .expect("stamped command variants");
        assert!(commands.contains(&json!({"const":"Surrender"})));
        assert_eq!(canonical[1]["properties"]["Stamped"], *direct);
    }

    fn make_test_world() -> SimWorld {
        let mut cfg = rw_types::MatchConfig::default_skirmish(42, String::from("validator_test"));
        cfg.starting_credits = 10_000;
        cfg.nukes_enabled = true;
        SimWorld::new(cfg).expect("test SimWorld")
    }

    fn stamp(cmd: PlayerCommand) -> HeadlessCommand {
        HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: Tick::ZERO,
            player: PlayerId(0),
            sequence: 1,
            command: cmd,
        }))
    }

    #[test]
    fn queue_unit_rejects_non_factory_builder_and_tank_without_deducting_credits() {
        let mut world = make_test_world();
        let cc = world
            .spawn_unit(
                TeamId(0),
                unit_ids::COMMAND_CENTER,
                Vec2Fx::from_ints(10, 10),
            )
            .expect("spawn cc");
        let builder = world
            .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(12, 10))
            .expect("spawn builder");
        let tank = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 10))
            .expect("spawn tank");

        let mut credits = BTreeMap::from([(0_u8, 10_000_i32)]);

        // Non-factory builder MUST be rejected with `factory_cannot_produce` and 0 credit deduction.
        let err_builder = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::QueueProduction {
                factory: builder,
                unit_type: unit_ids::TANK,
                count: 1,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("builder must not accept queue_unit");
        assert_eq!(err_builder.code, "factory_cannot_produce");
        assert_eq!(credits.get(&0), Some(&10_000));

        // Non-factory combat tank MUST be rejected with `factory_cannot_produce` and 0 credit deduction.
        let err_tank = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::QueueProduction {
                factory: tank,
                unit_type: unit_ids::TANK,
                count: 2,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not accept queue_unit");
        assert_eq!(err_tank.code, "factory_cannot_produce");
        assert_eq!(credits.get(&0), Some(&10_000));

        // Command Center cannot produce `tank` (not in its `can_produce` list) -> 0 credit deduction.
        let err_cc = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::QueueProduction {
                factory: cc,
                unit_type: unit_ids::TANK,
                count: 1,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("cc must not produce tank");
        assert_eq!(err_cc.code, "factory_cannot_produce");
        assert_eq!(credits.get(&0), Some(&10_000));

        // Command Center CAN produce `builder` -> accepted and credits deducted by builder cost.
        validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::QueueProduction {
                factory: cc,
                unit_type: unit_ids::BUILDER,
                count: 1,
            }),
            false,
            &mut credits,
            false,
        )
        .expect("cc must accept builder production");
        let builder_cost = world
            .registry()
            .unit(unit_ids::BUILDER)
            .map_or(0, |p| p.cost_credits);
        assert_eq!(credits.get(&0), Some(&(10_000 - builder_cost)));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "comprehensive negative validation matrix covering build, upgrade, nuke, anti-nuke, transport, repair, and reclaim"
    )]
    fn negative_validators_reject_non_capable_units_for_build_upgrade_nuke_transport_repair_reclaim()
     {
        let mut world = make_test_world();
        let cc = world
            .spawn_unit(
                TeamId(0),
                unit_ids::COMMAND_CENTER,
                Vec2Fx::from_ints(10, 10),
            )
            .expect("spawn cc");
        let tank = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 10))
            .expect("spawn tank");
        let dropship = world
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(16, 10))
            .expect("spawn dropship");
        let gunship = world
            .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(18, 10))
            .expect("spawn gunship");

        let mut credits = BTreeMap::from([(0_u8, 10_000_i32)]);

        // 1. Non-builder `tank` cannot build structures -> `builder_cannot_build`, 0 credit deduction.
        let build_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::BuildStructure {
                builders: vec![tank],
                structure_type: unit_ids::LAND_FACTORY,
                tile: TilePos::new(20, 20),
                queued: false,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not build structures");
        assert_eq!(build_err.code, "builder_cannot_build");
        assert_eq!(credits.get(&0), Some(&10_000));

        // 2. Non-upgradeable unit (`tank`, empty `upgrade_to`) -> `invalid_upgrade_target`, 0 credit deduction.
        let upg_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::UpgradeStructure {
                structure: tank,
                target_type: unit_ids::LAND_FACTORY,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not upgrade");
        assert_eq!(upg_err.code, "invalid_upgrade_target");
        assert_eq!(credits.get(&0), Some(&10_000));

        // 3. Non-silo (`tank`) cannot queue or launch nukes -> `not_a_nuke_silo`, 0 credit deduction.
        let qnuke_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::QueueNukeMissile {
                silo: tank,
                count: 1,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not queue nukes");
        assert_eq!(qnuke_err.code, "not_a_nuke_silo");
        assert_eq!(credits.get(&0), Some(&10_000));

        let lnuke_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::LaunchNuke {
                silo: tank,
                target: Vec2Fx::from_ints(30, 30),
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not launch nukes");
        assert_eq!(lnuke_err.code, "not_a_nuke_silo");

        // 4. Non-anti-nuke (`tank`) cannot queue anti-nukes -> `not_an_anti_nuke`, 0 credit deduction.
        let anuke_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::QueueAntiNuke {
                launcher: tank,
                count: 1,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not queue anti-nukes");
        assert_eq!(anuke_err.code, "not_an_anti_nuke");
        assert_eq!(credits.get(&0), Some(&10_000));

        // 5. Non-transport (`tank`) cannot load or unload -> `not_a_transport`.
        let load_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::LoadTransport {
                transport: tank,
                passengers: vec![cc],
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not load passengers");
        assert_eq!(load_err.code, "not_a_transport");

        let unload_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::UnloadTransport {
                transport: tank,
                destination: Vec2Fx::from_ints(20, 20),
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not unload passengers");
        assert_eq!(unload_err.code, "not_a_transport");

        // 6. Real transport rejects structure passenger & incompatible air passenger.
        let struct_pass_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::LoadTransport {
                transport: dropship,
                passengers: vec![cc],
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("dropship must not load structure");
        assert_eq!(struct_pass_err.code, "invalid_passenger");

        let air_pass_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::LoadTransport {
                transport: dropship,
                passengers: vec![gunship],
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("dropship must not load air unit");
        assert_eq!(air_pass_err.code, "incompatible_passenger_domain");

        // 7. Non-builder (`tank`) cannot repair or reclaim.
        let repair_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::Repair {
                builders: vec![tank],
                target: cc,
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not repair");
        assert_eq!(repair_err.code, "builder_cannot_repair");

        let reclaim_err = validate_command_pre_execution(
            &world,
            Tick::ZERO,
            &stamp(PlayerCommand::Reclaim {
                builders: vec![tank],
                point: Vec2Fx::from_ints(12, 12),
            }),
            false,
            &mut credits,
            false,
        )
        .expect_err("tank must not reclaim");
        assert_eq!(reclaim_err.code, "builder_cannot_reclaim");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies both mid-dive cancellation and mid-surfacing re-dive rejection over ShallowWater for submerge_toggle pre-validation"
    )]
    fn w18_submerge_toggle_prevalidation_checks_submerge_target_mid_dive_and_surfacing() {
        use std::path::Path;
        use std::sync::Arc;

        use rw_modding::ModLoader;
        use rw_sim::{MapData, SimCommand, SimWorld};
        use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, TerrainKind};

        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let pack = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load mods/core");
        let reg = Arc::new(pack.registry);

        let mut map = MapData::flat_industrial(48, 48);
        for y in 0..48 {
            for x in 0..24 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
            for x in 24..48 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::ShallowWater));
            }
        }
        let mut cfg = MatchConfig::default_skirmish(18_104, "w18_submerge_toggle_preval");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 18_104, 2, cfg);

        let sub_type = reg
            .unit_by_code_name("attack_submarine")
            .expect("attack_submarine")
            .id;
        let toggle_ab = reg
            .ability_by_code_name("submerge_toggle")
            .expect("submerge_toggle")
            .id;

        // Case 1: Mid-dive (`submerge_target == true, is_submerged == false`) drifting onto ShallowWater ->
        // toggling back to surface MUST be accepted by MCP pre-validation!
        let sub_dive = world
            .spawn_unit(
                TeamId(0),
                sub_type,
                Vec2Fx::new(Fixed::from_ratio(238, 10), Fixed::from_int(24)),
            )
            .expect("spawn diving sub");
        let _ = world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetSubmerged {
                    units: vec![sub_dive],
                    submerged: true,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(1),
                    units: vec![sub_dive],
                    destination: Vec2Fx::from_ints(26, 24),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
        ]);
        let mut crossed_mid_dive = false;
        for _ in 0..35 {
            let _ = world.step(&[]);
            let u = world.unit(sub_dive).expect("sub_dive");
            let tile = world.map().world_to_tile(u.pos);
            if world.map().tile_at(tile) == Some(TerrainKind::ShallowWater)
                && u.submerge_target
                && !u.is_submerged
            {
                crossed_mid_dive = true;
                break;
            }
        }
        assert!(
            crossed_mid_dive,
            "diving sub must cross onto ShallowWater while still mid-dive (submerge_target=true, is_submerged=false)"
        );
        let mut credits = BTreeMap::new();
        let cancel_dive_cmd = HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: world.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::UseAbility {
                units: vec![sub_dive],
                ability: toggle_ab,
                target_point: None,
                target_unit: None,
            },
        }));
        assert!(
            validate_command_pre_execution(
                &world,
                world.tick(),
                &cancel_dive_cmd,
                false,
                &mut credits,
                false,
            )
            .is_ok(),
            "submerge_toggle must be ACCEPTED mid-dive over ShallowWater to cancel dive"
        );

        // Case 2: Mid-surfacing (`is_submerged == true, submerge_target == false`) over ShallowWater ->
        // toggling back to dive MUST be rejected with `ability_precondition_failed`!
        let sub_surf = world
            .spawn_unit(TeamId(0), sub_type, Vec2Fx::from_ints(20, 30))
            .expect("spawn surfacing sub");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub_surf],
                submerged: true,
            },
        }]);
        for _ in 0..120 {
            let _ = world.step(&[]);
        }
        assert!(world.unit(sub_surf).expect("sub_surf").is_submerged);
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![sub_surf],
                destination: Vec2Fx::from_ints(30, 30),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        let mut entered_shallow = false;
        for _ in 0..300 {
            let _ = world.step(&[]);
            let u = world.unit(sub_surf).expect("sub_surf");
            let tile = world.map().world_to_tile(u.pos);
            if world.map().tile_at(tile) == Some(TerrainKind::ShallowWater) && u.is_submerged {
                entered_shallow = true;
                break;
            }
        }
        assert!(entered_shallow, "submerged sub must enter ShallowWater");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub_surf],
                submerged: false,
            },
        }]);
        let u_surf = world.unit(sub_surf).expect("sub_surf");
        assert!(u_surf.is_submerged && !u_surf.submerge_target);

        // T08: Attack Submarine allows diving/surfacing over ShallowWater as well as DeepWater.
        let redive_cmd = HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: world.tick(),
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::UseAbility {
                units: vec![sub_surf],
                ability: toggle_ab,
                target_point: None,
                target_unit: None,
            },
        }));
        validate_command_pre_execution(
            &world,
            world.tick(),
            &redive_cmd,
            false,
            &mut credits,
            false,
        )
        .expect("T08: submerge_toggle must allow Attack Submarine to re-dive over ShallowWater");
    }

    fn admit_player_batch(world: &SimWorld, cmds: &[PlayerCommand]) -> Vec<bool> {
        let mut state = Admission::new(world, true);
        cmds.iter()
            .enumerate()
            .map(|(i, cmd)| {
                let sc = StampedCommand {
                    tick: world.tick(),
                    player: PlayerId(0),
                    sequence: u32::try_from(i).unwrap_or(0) + 1,
                    command: cmd.clone(),
                };
                let rc = HeadlessCommand::Replay(ReplayCommand::Stamped(sc));
                state.admit(world.tick(), &rc, false).is_ok()
            })
            .collect()
    }

    fn make_nuke_admission_world(stored_nukes: u16) -> (SimWorld, UnitId, AbilityId) {
        let pack = rw_modding::ModLoader::new()
            .load_directory(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core mods");
        let reg = std::sync::Arc::new(pack.registry);
        let silo_ty = reg
            .unit_by_code_name("nuke_launcher")
            .expect("nuke_launcher")
            .id;
        let launch_ab = reg
            .unit(silo_ty)
            .expect("silo proto")
            .abilities
            .iter()
            .filter_map(|&aid| reg.ability(aid))
            .find(|a| a.effect_kind() == rw_types::AbilityEffect::LaunchNuke)
            .expect("launch_nuke ability")
            .id;
        let mut cfg = rw_types::MatchConfig::default_skirmish(42, "nuke_admission");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.nukes_enabled = true;
        let mut world = SimWorld::with_world(MapData::flat_industrial(96, 64), reg, 42, 2, cfg);
        let silo = world
            .spawn_unit(TeamId(0), silo_ty, Vec2Fx::from_ints(14, 15))
            .expect("spawn silo");
        world.unit_mut(silo).expect("silo").stored_nukes = stored_nukes;
        (world, silo, launch_ab)
    }

    #[test]
    fn admission_shares_projected_nuke_stock_across_use_ability_and_launch_nuke() {
        let target = Vec2Fx::from_ints(60, 18);

        // 1-warhead silo: BOTH orderings (UseAbility -> LaunchNuke AND LaunchNuke -> UseAbility)
        // must admit only the first launch and reject the second, matching actual SimWorld queue count.
        for reverse_order in [false, true] {
            let (mut world, silo, launch_ab) = make_nuke_admission_world(1);
            let ability_cmd = PlayerCommand::UseAbility {
                units: vec![silo],
                ability: launch_ab,
                target_point: Some(target),
                target_unit: None,
            };
            let direct_cmd = PlayerCommand::LaunchNuke { silo, target };
            let cmds = if reverse_order {
                [direct_cmd, ability_cmd]
            } else {
                [ability_cmd, direct_cmd]
            };
            assert_eq!(
                admit_player_batch(&world, &cmds),
                vec![true, false],
                "1-warhead silo must reject second launch (reverse_order={reverse_order})"
            );
            let _ = world.step(
                &cmds
                    .into_iter()
                    .map(|command| SimCommand::Player {
                        player: PlayerId(0),
                        command,
                    })
                    .collect::<Vec<_>>(),
            );
            assert_eq!(world.unit(silo).expect("silo").work_queue.len(), 1);
            assert_eq!(world.unit(silo).expect("silo").stored_nukes, 0);
        }

        // 2-warhead silo positive control: BOTH orderings admit two launches and reject a third,
        // matching SimWorld queue state.
        for reverse_order in [false, true] {
            let (mut world, silo, launch_ab) = make_nuke_admission_world(2);
            let ability_cmd = PlayerCommand::UseAbility {
                units: vec![silo],
                ability: launch_ab,
                target_point: Some(target),
                target_unit: None,
            };
            let direct_cmd = PlayerCommand::LaunchNuke { silo, target };
            let cmds = if reverse_order {
                [direct_cmd.clone(), ability_cmd, direct_cmd]
            } else {
                [ability_cmd.clone(), direct_cmd, ability_cmd]
            };
            assert_eq!(
                admit_player_batch(&world, &cmds),
                vec![true, true, false],
                "2-warhead silo must admit two launches and reject third (reverse_order={reverse_order})"
            );
            let _ = world.step(
                &cmds
                    .into_iter()
                    .take(2)
                    .map(|command| SimCommand::Player {
                        player: PlayerId(0),
                        command,
                    })
                    .collect::<Vec<_>>(),
            );
            assert_eq!(world.unit(silo).expect("silo").work_queue.len(), 2);
            assert_eq!(world.unit(silo).expect("silo").stored_nukes, 0);
        }
    }

    #[test]
    fn admission_use_ability_nuke_honors_repeat_and_same_tick_stockpile_projection() {
        let target = Vec2Fx::from_ints(60, 18);
        let (world, silo, launch_ab) = make_nuke_admission_world(2);
        let ability_cmd = PlayerCommand::UseAbility {
            units: vec![silo],
            ability: launch_ab,
            target_point: Some(target),
            target_unit: None,
        };
        assert_eq!(
            admit_player_batch(
                &world,
                &[ability_cmd.clone(), ability_cmd.clone(), ability_cmd]
            ),
            vec![true, true, false]
        );

        // D3: Duplicate UnitId inside UseAbility.units must deduplicate just like SimWorld::selection,
        // reserving only 1 warhead so a subsequent same-tick LaunchNuke still succeeds on a 2-warhead silo.
        let (mut dup_world, dup_silo, dup_ab) = make_nuke_admission_world(2);
        let dup_ability = PlayerCommand::UseAbility {
            units: vec![dup_silo, dup_silo],
            ability: dup_ab,
            target_point: Some(target),
            target_unit: None,
        };
        let follow_direct = PlayerCommand::LaunchNuke {
            silo: dup_silo,
            target,
        };
        assert_eq!(
            admit_player_batch(&dup_world, &[dup_ability.clone(), follow_direct.clone()]),
            vec![true, true],
            "duplicate silo ID in UseAbility must only reserve 1 warhead"
        );
        let _ = dup_world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: dup_ability,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: follow_direct,
            },
        ]);
        assert_eq!(dup_world.unit(dup_silo).expect("silo").work_queue.len(), 2);
        assert_eq!(dup_world.unit(dup_silo).expect("silo").stored_nukes, 0);

        let (world0, silo0, launch_ab0) = make_nuke_admission_world(0);
        let mut state = Admission::new(&world0, true);
        let stockpile = HeadlessCommand::Replay(ReplayCommand::SandboxStockpileOrdnance {
            unit: silo0,
            count: 1,
        });
        let launch_via_ability = HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: world0.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::UseAbility {
                units: vec![silo0],
                ability: launch_ab0,
                target_point: Some(target),
                target_unit: None,
            },
        }));
        let launch_direct = HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: world0.tick(),
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::LaunchNuke {
                silo: silo0,
                target,
            },
        }));
        assert!(state.admit(world0.tick(), &stockpile, false).is_ok());
        assert!(
            state
                .admit(world0.tick(), &launch_via_ability, false)
                .is_ok()
        );
        assert!(state.admit(world0.tick(), &launch_direct, false).is_err());
    }
}
