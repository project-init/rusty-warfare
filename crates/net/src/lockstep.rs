//! `60 Hz` deterministic lockstep turn engine, adaptive RTT delay, and subsystem desync diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use rw_sim::{ModEventSink, SimCommand, SimWorld, TickEvents};
use rw_types::{
    DEFAULT_INPUT_DELAY_TICKS, LockstepTurn, PlayerCommand, PlayerId, SimChecksums, StampedCommand,
    Tick,
};
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::NetError;

/// Default periodic checksum verification cadence (`60` ticks = once per second at `60 Hz`).
pub const CHECKSUM_INTERVAL_TICKS: u64 = 60;

/// Maximum adaptive lockstep input delay (`24` ticks = `400 ms` at `60 Hz`).
pub const MAX_ADAPTIVE_INPUT_DELAY_TICKS: u32 = 24;

/// Maximum number of commands permitted inside a single [`LockstepTurn`] frame.
pub const MAX_TURN_COMMANDS: usize = 256;

/// Maximum unit/builder/passenger/transport handles permitted inside any single [`PlayerCommand`].
pub const MAX_COMMAND_UNITS: usize = 2_048;

/// Maximum waypoints permitted inside a single [`PlayerCommand::RefineRoute`] command.
pub const MAX_COMMAND_WAYPOINTS: usize = 256;

/// Validates command count, per-command ownership/tick invariants, and per-command payload
/// vector bounds on a [`LockstepTurn`].
///
/// # Errors
/// Returns [`NetError::InvalidFrame`] if `turn.commands` exceeds [`MAX_TURN_COMMANDS`], any
/// command has `cmd.player != turn.player` or `cmd.tick != turn.tick`, or any command vector
/// exceeds [`MAX_COMMAND_UNITS`] / [`MAX_COMMAND_WAYPOINTS`].
pub fn validate_lockstep_turn_commands(turn: &LockstepTurn) -> Result<(), NetError> {
    if turn.commands.len() > MAX_TURN_COMMANDS {
        return Err(NetError::InvalidFrame(format!(
            "LockstepTurn command count {} exceeds MAX_TURN_COMMANDS ({MAX_TURN_COMMANDS})",
            turn.commands.len()
        )));
    }
    for cmd in &turn.commands {
        if cmd.player != turn.player {
            return Err(NetError::InvalidFrame(format!(
                "spoofed command player P{} inside turn from P{}",
                cmd.player.0, turn.player.0
            )));
        }
        if cmd.tick != turn.tick {
            return Err(NetError::InvalidFrame(format!(
                "mismatched command tick {} inside turn for tick {}",
                cmd.tick.0, turn.tick.0
            )));
        }
        validate_player_command_bounds(&cmd.command)?;
    }
    Ok(())
}

pub(crate) fn validate_player_command_bounds(command: &PlayerCommand) -> Result<(), NetError> {
    match command {
        PlayerCommand::Move { units, .. }
        | PlayerCommand::AttackMove { units, .. }
        | PlayerCommand::Patrol { units, .. }
        | PlayerCommand::Stop { units }
        | PlayerCommand::AttackAttachment { units, .. }
        | PlayerCommand::AttackTarget { units, .. }
        | PlayerCommand::Guard { units, .. }
        | PlayerCommand::SetFormation { units, .. }
        | PlayerCommand::SetStance { units, .. }
        | PlayerCommand::UseAbility { units, .. }
        | PlayerCommand::MoveSquad { units, .. }
        | PlayerCommand::SetSubmerged { units, .. }
        | PlayerCommand::GuardQueued { units, .. }
        | PlayerCommand::DesktopMove { units, .. }
        | PlayerCommand::BuildStructure {
            builders: units, ..
        }
        | PlayerCommand::Repair {
            builders: units, ..
        }
        | PlayerCommand::Reclaim {
            builders: units, ..
        }
        | PlayerCommand::RepairQueued {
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
        | PlayerCommand::CancelUnloadTransport { transports: units } => {
            if units.len() > MAX_COMMAND_UNITS {
                return Err(NetError::InvalidFrame(format!(
                    "LockstepTurn command handle count {} exceeds MAX_COMMAND_UNITS ({MAX_COMMAND_UNITS})",
                    units.len()
                )));
            }
        }
        PlayerCommand::RefineRoute {
            units, waypoints, ..
        } => {
            if units.len() > MAX_COMMAND_UNITS {
                return Err(NetError::InvalidFrame(format!(
                    "LockstepTurn RefineRoute units count {} exceeds MAX_COMMAND_UNITS ({MAX_COMMAND_UNITS})",
                    units.len()
                )));
            }
            if waypoints.len() > MAX_COMMAND_WAYPOINTS {
                return Err(NetError::InvalidFrame(format!(
                    "LockstepTurn RefineRoute waypoints count {} exceeds MAX_COMMAND_WAYPOINTS ({MAX_COMMAND_WAYPOINTS})",
                    waypoints.len()
                )));
            }
        }
        PlayerCommand::BlinkFromSlot { .. }
        | PlayerCommand::QueueProduction { .. }
        | PlayerCommand::CancelProduction { .. }
        | PlayerCommand::SetRally { .. }
        | PlayerCommand::UnloadTransport { .. }
        | PlayerCommand::LaunchNuke { .. }
        | PlayerCommand::UpgradeStructure { .. }
        | PlayerCommand::RevertStructure { .. }
        | PlayerCommand::SellStructure { .. }
        | PlayerCommand::CancelUpgrade { .. }
        | PlayerCommand::CancelConstruction { .. }
        | PlayerCommand::QueueNukeMissile { .. }
        | PlayerCommand::QueueAntiNuke { .. }
        | PlayerCommand::Surrender
        | PlayerCommand::SetRallyMode { .. }
        | PlayerCommand::SetRallyTarget { .. }
        | PlayerCommand::TeamPing { .. }
        | PlayerCommand::UnloadTransportQueued { .. }
        | PlayerCommand::ModularSlotAction { .. }
        | PlayerCommand::AiDirectiveUpdate { .. }
        | PlayerCommand::SetShareOptOut { .. }
        | PlayerCommand::CancelWorkAction { .. } => {}
    }
    Ok(())
}

/// Subsystem divergence report pinpointing the exact tick, peers, and diverged subsystems.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct DesyncReport {
    /// Exact simulation tick where state digests diverged.
    pub tick: Tick,
    /// Reference peer / player slot.
    pub peer_a: PlayerId,
    /// Diverged peer / player slot.
    pub peer_b: PlayerId,
    /// Every subsystem whose BLAKE3 digest differed (`"units"`, `"economy"`, `"projectiles"`,
    /// `"rng"`, `"mod_state"`, or `"overall"`).
    pub diverged_subsystems: Vec<&'static str>,
    /// Reference peer's [`SimChecksums`].
    pub checksum_a: SimChecksums,
    /// Diverged peer's [`SimChecksums`].
    pub checksum_b: SimChecksums,
}

impl<'de> Deserialize<'de> for DesyncReport {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct WireDesyncReport {
            tick: Tick,
            peer_a: PlayerId,
            peer_b: PlayerId,
            diverged_subsystems: Vec<String>,
            checksum_a: SimChecksums,
            checksum_b: SimChecksums,
        }

        let wire = WireDesyncReport::deserialize(deserializer)?;
        let diverged_subsystems = wire
            .diverged_subsystems
            .into_iter()
            .map(|s| intern_subsystem_label(&s))
            .collect();
        Ok(Self {
            tick: wire.tick,
            peer_a: wire.peer_a,
            peer_b: wire.peer_b,
            diverged_subsystems,
            checksum_a: wire.checksum_a,
            checksum_b: wire.checksum_b,
        })
    }
}

fn intern_subsystem_label(label: &str) -> &'static str {
    match label {
        "units" => "units",
        "economy" => "economy",
        "projectiles" => "projectiles",
        "rng" => "rng",
        "mod_state" => "mod_state",
        "overall" => "overall",
        _ => "unknown",
    }
}

/// Compares two [`SimChecksums`] snapshots and returns a detailed [`DesyncReport`] if they diverge.
#[must_use]
pub fn compare_checksums(
    tick: Tick,
    peer_a: PlayerId,
    checksum_a: SimChecksums,
    peer_b: PlayerId,
    checksum_b: SimChecksums,
) -> Option<DesyncReport> {
    if checksum_a.tick == checksum_b.tick
        && checksum_a.overall == checksum_b.overall
        && checksum_a.units == checksum_b.units
        && checksum_a.economy == checksum_b.economy
        && checksum_a.projectiles == checksum_b.projectiles
        && checksum_a.rng == checksum_b.rng
        && checksum_a.mod_state == checksum_b.mod_state
    {
        return None;
    }

    let mut diverged = Vec::new();
    if checksum_a.units != checksum_b.units {
        diverged.push("units");
    }
    if checksum_a.economy != checksum_b.economy {
        diverged.push("economy");
    }
    if checksum_a.projectiles != checksum_b.projectiles {
        diverged.push("projectiles");
    }
    if checksum_a.rng != checksum_b.rng {
        diverged.push("rng");
    }
    if checksum_a.mod_state != checksum_b.mod_state {
        diverged.push("mod_state");
    }
    if diverged.is_empty()
        && (checksum_a.overall != checksum_b.overall || checksum_a.tick != checksum_b.tick)
    {
        diverged.push("overall");
    }

    Some(DesyncReport {
        tick,
        peer_a,
        peer_b,
        diverged_subsystems: diverged,
        checksum_a,
        checksum_b,
    })
}

/// Result of advancing a [`SimWorld`] by one deterministic lockstep tick.
#[derive(Debug)]
pub struct LockstepStepOutcome {
    /// Simulation tick that was executed.
    pub executed_tick: Tick,
    /// Deterministically ordered commands executed on `executed_tick`.
    pub commands: Vec<StampedCommand>,
    /// Simulation events emitted by `SimWorld::step`.
    pub events: TickEvents,
    /// Post-step [`SimChecksums`] if captured on a checksum checkpoint tick.
    pub checkpoint_checksum: Option<SimChecksums>,
}

/// Deterministic `60 Hz` lockstep turn buffer aligned to `DEFAULT_INPUT_DELAY_TICKS = 6`.
#[derive(Debug)]
pub struct LockstepBuffer {
    input_delay_ticks: u32,
    /// Lowest unexecuted simulation tick (`0` initially, advanced on every popped turn and reset
    /// on mid-match `StateResyncEpoch`), used to bound accepted future/past turn and checksum horizons.
    current_tick: Tick,
    expected_players: BTreeSet<PlayerId>,
    /// Per-removed-player cutoff tick: `player` remains expected and accepted for all
    /// `tick < cutoff` and is excluded/purged strictly for `tick >= cutoff`.
    removed_at_tick: BTreeMap<PlayerId, Tick>,
    turns: BTreeMap<Tick, BTreeMap<PlayerId, LockstepTurn>>,
    /// Peer checksums indexed strictly by `checksum.tick`, preventing false desyncs when peers
    /// run with asymmetric adaptive input delays and attach checkpoints to different turn ticks.
    peer_checksums: BTreeMap<Tick, BTreeMap<PlayerId, SimChecksums>>,
}

impl LockstepBuffer {
    /// Creates a new lockstep buffer for the given active players and `60 Hz` input delay.
    #[must_use]
    pub fn new(players: impl IntoIterator<Item = PlayerId>, input_delay_ticks: u32) -> Self {
        Self::new_at_tick(players, input_delay_ticks, Tick::ZERO)
    }

    /// Creates a new lockstep buffer initialized at `start_tick` (e.g. after a mid-match resync).
    #[must_use]
    pub fn new_at_tick(
        players: impl IntoIterator<Item = PlayerId>,
        input_delay_ticks: u32,
        start_tick: Tick,
    ) -> Self {
        Self {
            input_delay_ticks,
            current_tick: start_tick,
            expected_players: players.into_iter().collect(),
            removed_at_tick: BTreeMap::new(),
            turns: BTreeMap::new(),
            peer_checksums: BTreeMap::new(),
        }
    }

    /// Returns the maximum number of ticks ahead of [`Self::current_tick`] accepted into the buffer
    /// (`input_delay_ticks * 8 + 128`), absorbing legitimate LAN/WAN jitter while blocking
    /// arbitrary future-tick memory exhaustion (`OOM`) attacks.
    #[must_use]
    pub const fn max_ahead_ticks(&self) -> u64 {
        (self.input_delay_ticks as u64)
            .saturating_mul(8)
            .saturating_add(128)
    }

    /// Returns the current simulation tick horizon tracked by this buffer.
    #[must_use]
    pub const fn current_tick(&self) -> Tick {
        self.current_tick
    }

    /// Updates the buffer's current tick anchor (used when jumping directly to a resync tick).
    pub const fn set_current_tick(&mut self, tick: Tick) {
        self.current_tick = tick;
    }

    /// Returns `true` if `tick` lies within the bounded future turn acceptance window
    /// `[current_tick, current_tick + max_ahead_ticks]`.
    #[must_use]
    pub const fn is_turn_tick_in_window(&self, tick: Tick) -> bool {
        let min_tick = self.current_tick.0;
        let max_tick = self.current_tick.0.saturating_add(self.max_ahead_ticks());
        tick.0 >= min_tick && tick.0 <= max_tick
    }

    /// Returns `true` if a checksum's `tick` lies within
    /// `[current_tick.saturating_sub(past_window), current_tick.saturating_add(max_ahead_ticks)]`.
    #[must_use]
    pub const fn is_checksum_tick_in_window(&self, tick: Tick, past_window: u64) -> bool {
        let min_tick = self.current_tick.0.saturating_sub(past_window);
        let max_tick = self.current_tick.0.saturating_add(self.max_ahead_ticks());
        tick.0 >= min_tick && tick.0 <= max_tick
    }

    /// Returns `true` if a turn for `(tick, player)` is already buffered.
    #[must_use]
    pub fn has_turn(&self, tick: Tick, player: PlayerId) -> bool {
        self.turns
            .get(&tick)
            .is_some_and(|by_player| by_player.contains_key(&player))
    }

    /// Returns the total number of distinct future ticks currently buffered.
    #[must_use]
    pub fn buffered_tick_count(&self) -> usize {
        self.turns.len()
    }

    /// Configured input delay in `60 Hz` ticks.
    #[must_use]
    pub const fn input_delay_ticks(&self) -> u32 {
        self.input_delay_ticks
    }

    /// Updates the dynamic input delay in `60 Hz` ticks.
    pub const fn set_input_delay_ticks(&mut self, delay: u32) {
        self.input_delay_ticks = delay;
    }

    /// Target execution tick for a local command issued on `current_tick`.
    #[must_use]
    pub const fn schedule_tick(&self, current_tick: Tick) -> Tick {
        current_tick.advancing(self.input_delay_ticks as u64)
    }

    /// Returns the set of expected active players in this lockstep buffer.
    #[must_use]
    pub const fn players(&self) -> &BTreeSet<PlayerId> {
        &self.expected_players
    }

    /// Removes `player` from the expected player set (preventing deadlock on disconnect)
    /// and purges ALL unexecuted buffered turns and stored checksum entries from `player`
    /// so peers that buffered ahead never diverge from peers that didn't.
    pub fn remove_player(&mut self, player: PlayerId) -> bool {
        self.remove_player_from_tick(player, Tick::ZERO)
    }

    /// Returns `true` if `player` is expected and accepted at `tick`.
    ///
    /// Active players are expected for every tick; players removed via
    /// [`Self::remove_player_from_tick`] remain expected and accepted for all `tick < from_tick`
    /// and are excluded strictly for `tick >= from_tick`.
    #[must_use]
    pub fn is_player_expected_at(&self, player: PlayerId, tick: Tick) -> bool {
        self.expected_players.contains(&player)
            || self
                .removed_at_tick
                .get(&player)
                .is_some_and(|&from_tick| tick < from_tick)
    }

    fn expected_players_at(&self, tick: Tick) -> BTreeSet<PlayerId> {
        let mut expected = self.expected_players.clone();
        for (&player, &from_tick) in &self.removed_at_tick {
            if tick < from_tick {
                expected.insert(player);
            }
        }
        expected
    }

    /// Removes `player` from the active expected player set starting at `from_tick` and purges
    /// any buffered turns and checksums from `player` at or after `from_tick`.
    ///
    /// `player` remains expected and accepted for all ticks strictly before `from_tick` so late
    /// in-flight turns arriving after a control-stream disconnect notice never trigger premature
    /// tick pops or lockstep desyncs.
    pub fn remove_player_from_tick(&mut self, player: PlayerId, from_tick: Tick) -> bool {
        let removed_active = self.expected_players.remove(&player);
        let updated = if removed_active {
            self.removed_at_tick
                .entry(player)
                .and_modify(|prev| *prev = (*prev).min(from_tick))
                .or_insert(from_tick);
            true
        } else if let Some(prev) = self.removed_at_tick.get_mut(&player)
            && from_tick < *prev
        {
            *prev = from_tick;
            true
        } else {
            false
        };
        if updated {
            for (&tick, by_player) in &mut self.turns {
                if tick >= from_tick {
                    by_player.remove(&player);
                }
            }
            for (&tick, by_player) in &mut self.peer_checksums {
                if tick >= from_tick {
                    by_player.remove(&player);
                }
            }
        }
        removed_active
    }

    /// Returns all expected players whose turn for `tick` has not yet arrived (sorted).
    #[must_use]
    pub fn missing_players_for_tick(&self, tick: Tick) -> Vec<PlayerId> {
        let expected = self.expected_players_at(tick);
        match self.turns.get(&tick) {
            Some(by_player) => expected
                .into_iter()
                .filter(|player| !by_player.contains_key(player))
                .collect(),
            None => expected.into_iter().collect(),
        }
    }

    /// Records a peer's [`LockstepTurn`] into the buffer (first-write-wins so duplicate frames
    /// or shrinking adaptive input delays never clobber an already-scheduled turn's commands).
    ///
    /// Ignores turns from players not expected at `turn.tick`, turns outside the bounded tick
    /// horizon `[current_tick, current_tick + max_ahead_ticks]`, and spoofed turns containing
    /// any command whose `cmd.player != turn.player`.
    pub fn insert_turn(&mut self, turn: LockstepTurn) {
        let _ = self.try_insert_turn(turn);
    }

    /// Attempts to record a peer's [`LockstepTurn`] into the buffer, returning `true` iff it
    /// passed player, horizon, anti-spoof, and duplicate checks and was newly inserted.
    pub fn try_insert_turn(&mut self, turn: LockstepTurn) -> bool {
        if !self.is_player_expected_at(turn.player, turn.tick) {
            return false;
        }
        if !self.is_turn_tick_in_window(turn.tick) {
            tracing::warn!(
                turn_player = turn.player.0,
                tick = turn.tick.0,
                current_tick = self.current_tick.0,
                max_ahead = self.max_ahead_ticks(),
                "dropping out-of-window LockstepTurn"
            );
            return false;
        }
        if let Err(err) = validate_lockstep_turn_commands(&turn) {
            tracing::warn!(
                turn_player = turn.player.0,
                tick = turn.tick.0,
                error = %err,
                "dropping invalid LockstepTurn"
            );
            return false;
        }
        let by_player = self.turns.entry(turn.tick).or_default();
        if by_player.contains_key(&turn.player) {
            return false;
        }
        by_player.insert(turn.player, turn);
        true
    }

    /// Returns `true` when every expected player for `tick` (including players removed at
    /// `from_tick > tick`) has delivered their turn for `tick`.
    #[must_use]
    pub fn is_tick_ready(&self, tick: Tick) -> bool {
        let has_expected = !self.expected_players.is_empty()
            || self
                .removed_at_tick
                .values()
                .any(|&from_tick| tick < from_tick);
        has_expected
            && self.turns.get(&tick).is_some_and(|by_player| {
                self.expected_players
                    .iter()
                    .all(|player| by_player.contains_key(player))
                    && self.removed_at_tick.iter().all(|(player, &from_tick)| {
                        tick >= from_tick || by_player.contains_key(player)
                    })
            })
    }

    /// Pops and merges all player commands for `tick` in canonical `(player, sequence)` order,
    /// verifying that any included [`SimChecksums`] agree across all peers.
    ///
    /// # Errors
    /// Returns [`NetError::DesyncDetected`] if two peers submitted different checksums for `tick`.
    pub fn pop_ready_turn(&mut self, tick: Tick) -> Result<Option<Vec<StampedCommand>>, NetError> {
        match self.pop_ready_turn_checked(tick) {
            Ok(opt) => Ok(opt),
            Err(report) => Err(NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            }),
        }
    }

    /// Pops ready commands for `tick` and returns a full [`DesyncReport`] on checksum mismatch.
    ///
    /// The canonical order is ascending (player, sequence), independent of packet arrival,
    /// avoiding any need to distribute an additional global sequence.
    /// Here the last authorized replacement wins, the first legal site claim wins,
    /// and a sharing change takes effect at its position in this same ordered list.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if two peers submitted different checksums for `tick`.
    pub fn pop_ready_turn_checked(
        &mut self,
        tick: Tick,
    ) -> Result<Option<Vec<StampedCommand>>, Box<DesyncReport>> {
        if !self.is_tick_ready(tick) {
            return Ok(None);
        }
        let Some(by_player) = self.turns.remove(&tick) else {
            return Ok(None);
        };
        let next_tick = tick.advancing(1);
        if next_tick > self.current_tick {
            self.current_tick = next_tick;
            // Prune any stale turns strictly below `current_tick`.
            self.turns = self.turns.split_off(&self.current_tick);
        }

        let past_window = self.max_ahead_ticks();
        let mut merged = Vec::new();
        for (player, turn) in by_player {
            // Skip any turn from a player not expected at `tick` (including players removed at
            // `from_tick <= tick`).
            if !self.is_player_expected_at(player, tick) {
                continue;
            }
            if let Some(cs) = turn.checksum
                && cs.tick <= tick
                && self.is_checksum_tick_in_window(cs.tick, past_window)
                && self.is_player_expected_at(turn.player, cs.tick)
            {
                // Compare strictly against peers that reported the SAME checkpoint `cs.tick`,
                // so asymmetric peer input delays never compare mismatched checkpoint ticks.
                let by_cp = self.peer_checksums.entry(cs.tick).or_default();
                for (&ref_player, &ref_cs) in by_cp.iter() {
                    if ref_player != turn.player
                        && let Some(report) =
                            compare_checksums(cs.tick, ref_player, ref_cs, turn.player, cs)
                    {
                        return Err(Box::new(report));
                    }
                }
                by_cp.insert(turn.player, cs);
                while self.peer_checksums.len() > 32 {
                    if let Some(oldest) = self.peer_checksums.keys().next().copied() {
                        self.peer_checksums.remove(&oldest);
                    } else {
                        break;
                    }
                }
            }
            merged.extend(
                turn.commands
                    .into_iter()
                    .filter(|cmd| cmd.player == turn.player),
            );
        }
        merged.sort_by_key(|c| (c.player, c.sequence));
        Ok(Some(merged))
    }
}

/// Full `60 Hz` lockstep session coordinating local input delay, adaptive RTT, remote peer
/// turn collection, deterministic [`SimWorld::step`] execution, and 60-tick checksum verification.
#[derive(Debug)]
pub struct LockstepSession {
    local_player: PlayerId,
    authority: crate::replay::CommandAuthority,
    players: BTreeSet<PlayerId>,
    /// Per-removed-player cutoff tick mirrored from `buffer`: `player` remains accepted for
    /// all `tick < cutoff` and is excluded strictly for `tick >= cutoff`.
    removed_at_tick: BTreeMap<PlayerId, Tick>,
    buffer: LockstepBuffer,
    min_delay_ticks: u32,
    max_delay_ticks: u32,
    checksum_interval: u64,
    next_sequence: u32,
    rtt_ewma_ms: u32,
    pending_local_commands: Vec<PlayerCommand>,
    /// Optional checksum deferred when adaptive delay shrinks and skips emitting a turn on a tick.
    pending_local_checksum: Option<SimChecksums>,
    /// Next contiguous tick for which the local peer must emit a [`LockstepTurn`].
    /// Strictly monotonic (`None` before first bootstrap/turn) so increasing delay fills
    /// intermediate bridge ticks with zero gaps and decreasing delay never overwrites prior turns.
    next_local_turn_tick: Option<Tick>,
    /// Monotonic resync epoch (`0` initially, advanced on every `StateResyncEpoch`). Any incoming turn
    /// stamped with `epoch != resync_epoch` is strictly discarded so pre-resync in-flight turns on
    /// surviving QUIC connections can never poison post-resync lockstep buffers.
    resync_epoch: u32,
    /// Recorded peer checksums indexed by `checksum.tick`, then `PlayerId`.
    peer_checksums: BTreeMap<Tick, BTreeMap<PlayerId, SimChecksums>>,
    /// First lockstep desync detected during local turn production, remote turn receipt, or step.
    detected_desync: Option<DesyncReport>,
}

impl LockstepSession {
    /// Creates a new lockstep session with `DEFAULT_INPUT_DELAY_TICKS = 6` and 60-tick checksums.
    #[must_use]
    pub fn new(local_player: PlayerId, players: impl IntoIterator<Item = PlayerId>) -> Self {
        Self::with_config(
            local_player,
            players,
            DEFAULT_INPUT_DELAY_TICKS,
            CHECKSUM_INTERVAL_TICKS,
        )
    }

    /// Creates a lockstep session with explicit initial input delay and checksum cadence.
    #[must_use]
    pub fn with_config(
        local_player: PlayerId,
        players: impl IntoIterator<Item = PlayerId>,
        input_delay_ticks: u32,
        checksum_interval: u64,
    ) -> Self {
        let mut player_set: BTreeSet<PlayerId> = players.into_iter().collect();
        player_set.insert(local_player);
        let delay = input_delay_ticks.clamp(1, MAX_ADAPTIVE_INPUT_DELAY_TICKS);
        let buffer = LockstepBuffer::new(player_set.iter().copied(), delay);
        Self {
            local_player,
            authority: crate::replay::CommandAuthority::default(),
            players: player_set,
            removed_at_tick: BTreeMap::new(),
            buffer,
            min_delay_ticks: delay,
            max_delay_ticks: MAX_ADAPTIVE_INPUT_DELAY_TICKS,
            checksum_interval: checksum_interval.max(1),
            next_sequence: 1,
            rtt_ewma_ms: 0,
            pending_local_commands: Vec::new(),
            pending_local_checksum: None,
            next_local_turn_tick: None,
            resync_epoch: 0,
            peer_checksums: BTreeMap::new(),
            detected_desync: None,
        }
    }

    /// Returns a reference to the first detected [`DesyncReport`] since creation or last resync,
    /// if any checksum divergence has occurred.
    #[must_use]
    pub const fn detected_desync(&self) -> Option<&DesyncReport> {
        self.detected_desync.as_ref()
    }

    /// Consumes and returns the pending [`DesyncReport`] detected during local turn production,
    /// remote turn receipt, or lockstep stepping so callers can immediately alert peers and pause.
    #[must_use]
    pub fn take_detected_desync(&mut self) -> Option<DesyncReport> {
        self.detected_desync.take()
    }

    /// Returns the monotonic resync epoch (`0` initially, incremented on each resync).
    #[must_use]
    pub const fn resync_epoch(&self) -> u32 {
        self.resync_epoch
    }

    /// Returns the next contiguous tick that will be emitted locally (if initialized).
    #[must_use]
    pub const fn next_local_turn_tick(&self) -> Option<Tick> {
        self.next_local_turn_tick
    }

    /// Returns the local player slot identifier.
    #[must_use]
    pub const fn local_player(&self) -> PlayerId {
        self.local_player
    }

    /// Returns all active players participating in this lockstep session in canonical order.
    #[must_use]
    pub fn players(&self) -> Vec<PlayerId> {
        self.players.iter().copied().collect()
    }

    /// Returns the number of active players participating in this lockstep session.
    #[must_use]
    pub fn player_count(&self) -> usize {
        self.players.len()
    }

    /// Returns the active players whose turn for `tick` has not yet arrived.
    #[must_use]
    pub fn missing_players_for_tick(&self, tick: Tick) -> Vec<PlayerId> {
        self.buffer.missing_players_for_tick(tick)
    }

    /// Removes a disconnected remote player from the lockstep session so remaining peers
    /// continue cleanly without deadlocking. Never removes [`Self::local_player`].
    pub fn remove_player(&mut self, player: PlayerId) -> bool {
        self.remove_player_from_tick(player, Tick::ZERO)
    }

    /// Removes a disconnected remote player starting at `from_tick`, purging any unexecuted
    /// buffered turns and checksums from `player` at ticks `>= from_tick` while continuing to
    /// expect and accept late in-flight turns from `player` for ticks `< from_tick`.
    /// Never removes [`Self::local_player`].
    pub fn remove_player_from_tick(&mut self, player: PlayerId, from_tick: Tick) -> bool {
        if player == self.local_player {
            return false;
        }
        let removed = self.players.remove(&player);
        let updated = if removed {
            self.removed_at_tick
                .entry(player)
                .and_modify(|prev| *prev = (*prev).min(from_tick))
                .or_insert(from_tick);
            true
        } else if let Some(prev) = self.removed_at_tick.get_mut(&player)
            && from_tick < *prev
        {
            *prev = from_tick;
            true
        } else {
            false
        };
        if updated {
            let _ = self.buffer.remove_player_from_tick(player, from_tick);
            for (&tick, by_player) in &mut self.peer_checksums {
                if tick >= from_tick {
                    by_player.remove(&player);
                }
            }
        }
        removed
    }

    fn is_player_expected_at(&self, player: PlayerId, tick: Tick) -> bool {
        self.players.contains(&player)
            || self
                .removed_at_tick
                .get(&player)
                .is_some_and(|&from_tick| tick < from_tick)
    }

    /// Re-initializes this lockstep session to resume cleanly from an authoritative mid-match
    /// [`crate::transport::NetMessage::StateResyncEpoch`] snapshot at `target_tick`, advancing
    /// [`Self::resync_epoch`] by `1` to fence any pre-resync in-flight turns.
    ///
    /// Clears stale pre-disconnect turns, pending commands, and checksums, updates the active
    /// player roster and input delay window, and pre-populates deterministic empty bridge turns
    /// for `target_tick..target_tick + input_delay_ticks` so `60 Hz` lockstep resumes cleanly
    /// without stalls or overwrites.
    pub fn reset_to_resync(
        &mut self,
        target_tick: Tick,
        players: impl IntoIterator<Item = PlayerId>,
        input_delay_ticks: u32,
    ) {
        let next_epoch = self.resync_epoch.saturating_add(1);
        self.reset_to_resync_with_epoch(target_tick, players, input_delay_ticks, next_epoch);
    }

    /// Returns the execution-time [`crate::replay::CommandAuthority`] (conceded player set)
    /// currently enforced by this lockstep session.
    #[must_use]
    pub const fn authority(&self) -> &crate::replay::CommandAuthority {
        &self.authority
    }

    /// Replaces this session's execution-time [`crate::replay::CommandAuthority`] (e.g. from
    /// [`crate::replay::CommandAuthority::from_recording`] after restoring a resync snapshot).
    pub fn set_authority(&mut self, authority: crate::replay::CommandAuthority) {
        self.authority = authority;
    }

    /// Re-initializes this lockstep session to resume cleanly from an authoritative mid-match
    /// [`crate::transport::NetMessage::StateResyncEpoch`] snapshot at `target_tick` establishing
    /// the exact monotonic `epoch`.
    ///
    /// Clears stale pre-disconnect turns, pending commands, checksums, and conceded authority
    /// state, updates the active player roster and input delay window, sets [`Self::resync_epoch`]
    /// to `epoch`, and pre-populates deterministic empty bridge turns for
    /// `target_tick..target_tick + input_delay_ticks`.
    ///
    /// Callers restoring a match with prior surrenders should pass or follow up with
    /// [`Self::set_authority`] (from [`crate::replay::CommandAuthority::from_recording`]).
    pub fn reset_to_resync_with_epoch(
        &mut self,
        target_tick: Tick,
        players: impl IntoIterator<Item = PlayerId>,
        input_delay_ticks: u32,
        epoch: u32,
    ) {
        let mut player_set: BTreeSet<PlayerId> = players.into_iter().collect();
        if player_set.is_empty() {
            player_set.insert(self.local_player);
        }
        let local_active = player_set.contains(&self.local_player);
        let delay = input_delay_ticks.clamp(1, MAX_ADAPTIVE_INPUT_DELAY_TICKS);
        let mut buffer =
            LockstepBuffer::new_at_tick(player_set.iter().copied(), delay, target_tick);
        for offset in 0..u64::from(delay) {
            let tick = target_tick.advancing(offset);
            for &player in &player_set {
                buffer.insert_turn(LockstepTurn {
                    tick,
                    input_delay_ticks: delay,
                    player,
                    commands: Vec::new(),
                    checksum: None,
                });
            }
        }
        self.authority = crate::replay::CommandAuthority::default();
        self.players = player_set;
        self.removed_at_tick.clear();
        self.buffer = buffer;
        self.min_delay_ticks = self.min_delay_ticks.min(delay);
        self.next_sequence = 1;
        self.pending_local_commands.clear();
        self.pending_local_checksum = None;
        self.peer_checksums.clear();
        self.detected_desync = None;
        self.resync_epoch = epoch;
        self.next_local_turn_tick = local_active.then_some(target_tick.advancing(u64::from(delay)));
    }

    /// Re-initializes this lockstep session from an authoritative resync snapshot while
    /// restoring the exact committed [`crate::replay::CommandAuthority`] (conceded player set)
    /// derived from the restored recording.
    pub fn reset_to_resync_with_authority(
        &mut self,
        target_tick: Tick,
        players: impl IntoIterator<Item = PlayerId>,
        input_delay_ticks: u32,
        epoch: u32,
        authority: crate::replay::CommandAuthority,
    ) {
        self.reset_to_resync_with_epoch(target_tick, players, input_delay_ticks, epoch);
        self.authority = authority;
    }

    /// Ends network play and returns only input which has never entered a turn.
    #[must_use]
    pub fn into_unsent_commands(self) -> Vec<PlayerCommand> {
        self.pending_local_commands
    }

    /// Continues the same match across a roster change. Only commands that have
    /// never been stamped into a turn can cross the boundary. Retire all submitted
    /// turns, which might already have been executed in the restored prefix.
    pub fn resume_after_roster_change(
        &mut self,
        target: Tick,
        players: &[PlayerId],
        delay: u32,
        epoch: u32,
    ) {
        let unsent = std::mem::take(&mut self.pending_local_commands);
        self.reset_to_resync_with_epoch(target, players.iter().copied(), delay, epoch);
        if players.contains(&self.local_player) {
            self.pending_local_commands = unsent;
        }
    }

    /// Continues the same match across a roster change while installing the restored
    /// [`crate::replay::CommandAuthority`] from the authoritative recording.
    pub fn resume_after_roster_change_with_authority(
        &mut self,
        target: Tick,
        players: &[PlayerId],
        delay: u32,
        epoch: u32,
        authority: crate::replay::CommandAuthority,
    ) {
        self.resume_after_roster_change(target, players, delay, epoch);
        self.authority = authority;
    }

    /// Returns the currently active input delay in `60 Hz` ticks.
    #[must_use]
    pub const fn input_delay_ticks(&self) -> u32 {
        self.buffer.input_delay_ticks()
    }

    /// Returns the exponentially smoothed RTT estimate in milliseconds.
    #[must_use]
    pub const fn rtt_ewma_ms(&self) -> u32 {
        self.rtt_ewma_ms
    }

    /// Returns the target tick for commands queued at `current_tick`.
    #[must_use]
    pub const fn schedule_tick(&self, current_tick: Tick) -> Tick {
        self.buffer.schedule_tick(current_tick)
    }

    /// Returns the periodic checksum interval in ticks (`60` by default).
    #[must_use]
    pub const fn checksum_interval(&self) -> u64 {
        self.checksum_interval
    }

    /// Returns the current simulation tick horizon tracked by the underlying [`LockstepBuffer`].
    #[must_use]
    pub const fn current_tick(&self) -> Tick {
        self.buffer.current_tick()
    }

    /// Returns the maximum number of future ticks ahead of [`Self::current_tick`] accepted by
    /// this lockstep session (`input_delay_ticks * 8 + 128`).
    #[must_use]
    pub const fn max_ahead_ticks(&self) -> u64 {
        self.buffer.max_ahead_ticks()
    }

    const fn checksum_past_window(&self) -> u64 {
        let four_intervals = self.checksum_interval.saturating_mul(4);
        let ahead = self.buffer.max_ahead_ticks();
        if four_intervals > ahead {
            four_intervals
        } else {
            ahead
        }
    }

    const fn is_checksum_tick_in_window(&self, tick: Tick) -> bool {
        self.buffer
            .is_checksum_tick_in_window(tick, self.checksum_past_window())
    }

    /// Returns the number of distinct ticks currently stored in the underlying turn buffer.
    #[must_use]
    pub fn buffered_tick_count(&self) -> usize {
        self.buffer.buffered_tick_count()
    }

    /// Returns the number of distinct checkpoint ticks currently retained for desync verification.
    #[must_use]
    pub fn retained_checksum_ticks(&self) -> usize {
        self.peer_checksums.len()
    }

    /// Pre-populates empty turns for bootstrap ticks `0..input_delay_ticks` across all peers
    /// so lockstep simulation begins immediately on tick `0`.
    pub fn bootstrap_initial_turns(&mut self) {
        let delay = self.buffer.input_delay_ticks();
        for tick_raw in 0..u64::from(delay) {
            let tick = Tick(tick_raw);
            for &player in &self.players {
                self.buffer.insert_turn(LockstepTurn {
                    tick,
                    input_delay_ticks: delay,
                    player,
                    commands: Vec::new(),
                    checksum: None,
                });
            }
        }
        let next_tick = Tick(u64::from(delay));
        self.next_local_turn_tick = Some(
            self.next_local_turn_tick
                .map_or(next_tick, |prev| prev.max(next_tick)),
        );
    }

    /// Updates smoothed RTT and dynamically adapts `input_delay_ticks` when RTT climbs.
    ///
    /// At `60 Hz`, one tick is `16.67 ms`. One-way latency (`rtt / 2`) plus a `2`-tick
    /// jitter margin determines the target delay, clamped to `[min_delay_ticks, max_delay_ticks]`.
    pub fn record_rtt_ms(&mut self, sample_rtt_ms: u32) -> u32 {
        self.rtt_ewma_ms = if self.rtt_ewma_ms == 0 {
            sample_rtt_ms
        } else {
            (self
                .rtt_ewma_ms
                .saturating_mul(3)
                .saturating_add(sample_rtt_ms))
                / 4
        };
        let one_way_ms = self.rtt_ewma_ms.div_ceil(2);
        // ceil(one_way_ms * 60 / 1000) + 2 jitter ticks
        let recommended = one_way_ms
            .saturating_mul(60)
            .div_ceil(1_000)
            .saturating_add(2)
            .clamp(self.min_delay_ticks, self.max_delay_ticks);
        self.buffer.set_input_delay_ticks(recommended);
        recommended
    }

    /// Enqueues a local [`PlayerCommand`] to be stamped into the next outgoing [`LockstepTurn`].
    ///
    /// Commands violating [`MAX_COMMAND_UNITS`] or [`MAX_COMMAND_WAYPOINTS`] are rejected with a
    /// warning before enqueueing so an oversized local command can never poison an outgoing turn.
    pub fn queue_local_command(&mut self, command: PlayerCommand) {
        if let Err(err) = validate_player_command_bounds(&command) {
            tracing::warn!(%err, "dropping local command exceeding lockstep bounds");
            return;
        }
        self.pending_local_commands.push(command);
    }

    /// Builds, locally buffers, and returns all contiguous outgoing [`LockstepTurn`]s required
    /// to reach `current_tick + input_delay_ticks` with **zero tick gaps and zero overwrites**:
    ///
    /// - Steady state: returns `1` turn for `next_local_turn_tick`.
    /// - Delay increased (e.g. RTT spike `6 -> 8`): emits empty bridge turns for every
    ///   intermediate tick followed by the command-carrying turn at `current_tick + delay`,
    ///   ensuring both local and remote peers never deadlock on unproduced ticks.
    /// - Delay decreased (or duplicate call on the same tick): returns an empty `Vec` and
    ///   preserves any pending commands/checksum for the next unproduced tick without ever
    ///   overwriting an already-emitted turn.
    /// - Commands exceeding [`MAX_TURN_COMMANDS`] are chunked across subsequent ticks so no turn
    ///   is ever rejected or dropped by [`validate_lockstep_turn_commands`], and the emitted range
    ///   never advances past [`Self::max_ahead_ticks`].
    pub fn produce_local_turns(
        &mut self,
        current_tick: Tick,
        local_checksum: Option<SimChecksums>,
    ) -> Vec<LockstepTurn> {
        if !self.players.contains(&self.local_player) {
            return Vec::new();
        }
        if self.buffer.buffered_tick_count() == 0 && current_tick > self.buffer.current_tick() {
            self.buffer.set_current_tick(current_tick);
        }

        if let Some(cs) = local_checksum {
            if self
                .record_and_verify_checksum(self.local_player, cs)
                .is_err()
            {
                // Keep local checksum recorded alongside remote entries so local checkpoints are
                // protected from eviction, while still attaching `cs` to the outgoing turn so
                // remote peers also detect the desync immediately.
                self.peer_checksums
                    .entry(cs.tick)
                    .or_default()
                    .insert(self.local_player, cs);
                self.evict_excess_checksums();
            }
            self.pending_local_checksum = Some(cs);
        }

        let max_allowed = Tick(
            self.buffer
                .current_tick()
                .0
                .saturating_add(self.buffer.max_ahead_ticks()),
        );
        let desired = self.buffer.schedule_tick(current_tick).min(max_allowed);
        let start = self.next_local_turn_tick.unwrap_or(desired);
        if desired < start {
            // Adaptive delay shrunk (or already emitted for this horizon / at max_ahead ceiling):
            // let the lead drain down cleanly without overwriting emitted turns or dropping commands.
            return Vec::new();
        }

        let count = usize::try_from(desired.0.saturating_sub(start.0).saturating_add(1))
            .unwrap_or(1)
            .min(usize::try_from(self.buffer.max_ahead_ticks()).unwrap_or(256) + 1);
        let mut out = Vec::with_capacity(count);
        let delay = self.buffer.input_delay_ticks();

        for raw in start.0..=desired.0 {
            let target_tick = Tick(raw);
            let is_final = raw == desired.0;
            let commands = if is_final {
                self.drain_local_commands_for_tick(target_tick)
            } else {
                Vec::new()
            };
            let checksum = if is_final {
                self.pending_local_checksum.take()
            } else {
                None
            };
            let turn = LockstepTurn {
                tick: target_tick,
                input_delay_ticks: delay,
                player: self.local_player,
                commands,
                checksum,
            };
            self.buffer.insert_turn(turn.clone());
            out.push(turn);
        }
        self.next_local_turn_tick = Some(desired.advancing(1));
        out
    }

    /// Builds, locally buffers, and returns the next contiguous outgoing [`LockstepTurn`].
    ///
    /// Guarantees **zero unproduced tick gaps** (even if [`Self::record_rtt_ms`] raised delay
    /// after [`Self::bootstrap_initial_turns`]) and **zero overwrites** of already-emitted ticks.
    /// When the local player is no longer active in `self.players` or the next tick would exceed
    /// `current_tick + max_ahead_ticks`, returns a no-op empty [`LockstepTurn`] without draining
    /// pending commands/checksum or advancing `next_local_turn_tick`.
    /// Callers that wish to burst-emit intermediate bridge turns immediately when adaptive RTT
    /// delay increases should call [`Self::produce_local_turns`].
    pub fn produce_local_turn(
        &mut self,
        current_tick: Tick,
        local_checksum: Option<SimChecksums>,
    ) -> LockstepTurn {
        let target_tick = self
            .next_local_turn_tick
            .unwrap_or_else(|| self.buffer.schedule_tick(current_tick));
        if !self.players.contains(&self.local_player) {
            return LockstepTurn {
                tick: target_tick,
                input_delay_ticks: self.buffer.input_delay_ticks(),
                player: self.local_player,
                commands: Vec::new(),
                checksum: None,
            };
        }
        if self.buffer.buffered_tick_count() == 0 && current_tick > self.buffer.current_tick() {
            self.buffer.set_current_tick(current_tick);
        }

        if let Some(cs) = local_checksum {
            if self
                .record_and_verify_checksum(self.local_player, cs)
                .is_err()
            {
                self.peer_checksums
                    .entry(cs.tick)
                    .or_default()
                    .insert(self.local_player, cs);
                self.evict_excess_checksums();
            }
            self.pending_local_checksum = Some(cs);
        }

        let max_allowed = Tick(
            self.buffer
                .current_tick()
                .0
                .saturating_add(self.buffer.max_ahead_ticks()),
        );
        let target_tick = self
            .next_local_turn_tick
            .unwrap_or_else(|| self.buffer.schedule_tick(current_tick));
        if target_tick > max_allowed {
            return LockstepTurn {
                tick: target_tick,
                input_delay_ticks: self.buffer.input_delay_ticks(),
                player: self.local_player,
                commands: Vec::new(),
                checksum: None,
            };
        }

        let commands = self.drain_local_commands_for_tick(target_tick);
        let checksum = self.pending_local_checksum.take();

        let turn = LockstepTurn {
            tick: target_tick,
            input_delay_ticks: self.buffer.input_delay_ticks(),
            player: self.local_player,
            commands,
            checksum,
        };
        self.buffer.insert_turn(turn.clone());
        self.next_local_turn_tick = Some(target_tick.advancing(1));
        turn
    }

    fn drain_local_commands_for_tick(&mut self, target_tick: Tick) -> Vec<StampedCommand> {
        let take = self.pending_local_commands.len().min(MAX_TURN_COMMANDS);
        self.pending_local_commands
            .drain(..take)
            .map(|command| {
                let seq = self.next_sequence;
                self.next_sequence = self.next_sequence.saturating_add(1);
                StampedCommand {
                    tick: target_tick,
                    player: self.local_player,
                    sequence: seq,
                    command,
                }
            })
            .collect()
    }

    /// Records a remote peer's [`LockstepTurn`] in the current resync epoch and immediately
    /// validates any attached [`SimChecksums`] against already-recorded checksums for that
    /// checkpoint tick.
    ///
    /// Rejects/ignores turns impersonating [`Self::local_player`], unknown/removed players, or
    /// turns containing any command whose `cmd.player != turn.player`.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] pinpointing the exact tick and diverged subsystems if
    /// the remote checksum disagrees with any recorded peer checksum for the same tick.
    pub fn receive_remote_turn(&mut self, turn: LockstepTurn) -> Result<(), Box<DesyncReport>> {
        let _ = self.receive_remote_turn_for_epoch(self.resync_epoch, turn)?;
        Ok(())
    }

    /// Epoch-fenced variant of [`Self::receive_remote_turn`]: strictly drops any turn whose
    /// `epoch != self.resync_epoch()` (returning `Ok(false)`) so pre-resync in-flight turns on
    /// surviving QUIC turn streams can never poison the post-resync [`LockstepBuffer`] or trigger
    /// false checksum mismatches.
    ///
    /// Returns `Ok(true)` iff the turn matched `self.resync_epoch()`, passed player/anti-spoof
    /// checks, and was accepted into the buffer.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if an accepted same-epoch checksum disagrees with a peer checksum.
    pub fn receive_remote_turn_for_epoch(
        &mut self,
        epoch: u32,
        mut turn: LockstepTurn,
    ) -> Result<bool, Box<DesyncReport>> {
        if epoch != self.resync_epoch {
            tracing::debug!(
                turn_epoch = epoch,
                current_epoch = self.resync_epoch,
                turn_player = turn.player.0,
                tick = turn.tick.0,
                "dropping stale/mismatched-epoch remote LockstepTurn"
            );
            return Ok(false);
        }
        if turn.player == self.local_player || !self.is_player_expected_at(turn.player, turn.tick) {
            return Ok(false);
        }
        if !self.buffer.is_turn_tick_in_window(turn.tick) {
            tracing::warn!(
                turn_player = turn.player.0,
                tick = turn.tick.0,
                current_tick = self.buffer.current_tick().0,
                max_ahead = self.buffer.max_ahead_ticks(),
                "dropping out-of-window remote LockstepTurn"
            );
            return Ok(false);
        }
        if let Err(err) = validate_lockstep_turn_commands(&turn) {
            tracing::warn!(
                turn_player = turn.player.0,
                tick = turn.tick.0,
                error = %err,
                "rejecting invalid remote LockstepTurn"
            );
            return Ok(false);
        }
        // Deduplicate `(turn.tick, turn.player)` BEFORE touching `peer_checksums` so duplicate
        // retransmissions or forged re-sends can never poison or evict legitimate checkpoints.
        if self.buffer.has_turn(turn.tick, turn.player) {
            return Ok(false);
        }
        let mut desync_err: Option<Box<DesyncReport>> = None;
        if let Some(cs) = turn.checksum {
            if !cs.tick.0.is_multiple_of(self.checksum_interval) {
                tracing::warn!(
                    turn_player = turn.player.0,
                    turn_tick = turn.tick.0,
                    checksum_tick = cs.tick.0,
                    checksum_interval = self.checksum_interval,
                    "ignoring unaligned remote turn checksum"
                );
                turn.checksum = None;
            } else if cs.tick <= turn.tick
                && self.is_checksum_tick_in_window(cs.tick)
                && self.is_player_expected_at(turn.player, cs.tick)
            {
                if let Err(report) = self.record_and_verify_checksum(turn.player, cs) {
                    // Retain the turn in `LockstepBuffer` (clearing the already-reported divergent
                    // checksum) so reporting `Err(report)` never drops the turn or silently
                    // deadlocks peers waiting to drain/resync.
                    turn.checksum = None;
                    desync_err = Some(report);
                }
            } else {
                tracing::warn!(
                    turn_player = turn.player.0,
                    turn_tick = turn.tick.0,
                    checksum_tick = cs.tick.0,
                    current_tick = self.buffer.current_tick().0,
                    "ignoring out-of-window remote turn checksum"
                );
                turn.checksum = None;
            }
        }
        let inserted = self.buffer.try_insert_turn(turn);
        if let Some(report) = desync_err {
            return Err(report);
        }
        Ok(inserted)
    }

    /// Strict variant of [`Self::receive_remote_turn`] that surfaces spoofing violations as
    /// [`NetError::InvalidFrame`] in addition to checksum desyncs.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] if `turn.player == local_player`, if `turn.player` is
    /// not an active participant, or if any command inside `turn.commands` carries a mismatched
    /// `cmd.player`, or [`NetError::DesyncDetected`] on checksum mismatch.
    pub fn receive_remote_turn_strict(&mut self, turn: LockstepTurn) -> Result<(), NetError> {
        let _ = self.receive_remote_turn_for_epoch_strict(self.resync_epoch, turn)?;
        Ok(())
    }

    /// Strict epoch-fenced turn intake: silently drops stale `epoch < self.resync_epoch()` turns
    /// (returning `Ok(false)`), rejects future `epoch > self.resync_epoch()` or spoofing violations
    /// with [`NetError::InvalidFrame`], and returns `Ok(true)` when accepted.
    ///
    /// # Errors
    /// Returns [`NetError::InvalidFrame`] on future epoch or spoofing, or
    /// [`NetError::DesyncDetected`] on checksum mismatch.
    pub fn receive_remote_turn_for_epoch_strict(
        &mut self,
        epoch: u32,
        turn: LockstepTurn,
    ) -> Result<bool, NetError> {
        if epoch < self.resync_epoch {
            return Ok(false);
        }
        if epoch > self.resync_epoch {
            return Err(NetError::InvalidFrame(format!(
                "remote turn epoch {epoch} exceeds local resync_epoch {}",
                self.resync_epoch
            )));
        }
        if turn.player == self.local_player {
            return Err(NetError::InvalidFrame(format!(
                "remote turn attempted to spoof local player P{}",
                self.local_player.0
            )));
        }
        if !self.is_player_expected_at(turn.player, turn.tick) {
            return Err(NetError::InvalidFrame(format!(
                "remote turn from inactive/unknown player P{} at tick {}",
                turn.player.0, turn.tick.0
            )));
        }
        if !self.buffer.is_turn_tick_in_window(turn.tick) {
            return Err(NetError::InvalidFrame(format!(
                "remote turn tick {} from P{} outside bounded lockstep window [{}..={}]",
                turn.tick.0,
                turn.player.0,
                self.buffer.current_tick().0,
                self.buffer
                    .current_tick()
                    .0
                    .saturating_add(self.buffer.max_ahead_ticks())
            )));
        }
        validate_lockstep_turn_commands(&turn)?;
        if let Some(cs) = turn.checksum
            && (cs.tick > turn.tick || !self.is_checksum_tick_in_window(cs.tick))
        {
            return Err(NetError::InvalidFrame(format!(
                "remote turn checksum tick {} from P{} outside bounded window (turn tick {}, current tick {})",
                cs.tick.0,
                turn.player.0,
                turn.tick.0,
                self.buffer.current_tick().0
            )));
        }
        self.receive_remote_turn_for_epoch(epoch, turn)
            .map_err(|report| NetError::DesyncDetected {
                tick: report.tick,
                summary: report.diverged_subsystems.join(", "),
            })
    }

    /// Records a [`SimChecksums`] produced by `player` and checks it against all other
    /// peers that have reported a checksum for `checksum.tick`.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if any subsystem digest diverges.
    pub fn record_and_verify_checksum(
        &mut self,
        player: PlayerId,
        checksum: SimChecksums,
    ) -> Result<(), Box<DesyncReport>> {
        if !self.is_checksum_tick_in_window(checksum.tick) {
            tracing::warn!(
                player = player.0,
                checksum_tick = checksum.tick.0,
                current_tick = self.buffer.current_tick().0,
                max_ahead = self.buffer.max_ahead_ticks(),
                "ignoring out-of-window checksum to prevent checkpoint eviction"
            );
            return Ok(());
        }
        if player != self.local_player
            && !checksum.tick.0.is_multiple_of(self.checksum_interval)
            && !self.peer_checksums.contains_key(&checksum.tick)
        {
            tracing::warn!(
                player = player.0,
                checksum_tick = checksum.tick.0,
                checksum_interval = self.checksum_interval,
                "ignoring unaligned remote checksum to prevent checkpoint eviction"
            );
            return Ok(());
        }
        let by_player = self.peer_checksums.entry(checksum.tick).or_default();
        for (&other_player, &other_cs) in by_player.iter() {
            if other_player != player
                && let Some(report) =
                    compare_checksums(checksum.tick, other_player, other_cs, player, checksum)
            {
                if self.detected_desync.is_none() {
                    self.detected_desync = Some(report.clone());
                }
                return Err(Box::new(report));
            }
        }
        by_player.insert(player, checksum);
        self.evict_excess_checksums();
        Ok(())
    }

    fn evict_excess_checksums(&mut self) {
        // Keep bounded checksum history (last 16 checkpoint intervals), preferring stale ticks
        // and remote-only speculative ticks over checkpoints that `local_player` has recorded.
        let min_window = self
            .buffer
            .current_tick()
            .0
            .saturating_sub(self.checksum_past_window());
        let max_window = self
            .buffer
            .current_tick()
            .0
            .saturating_add(self.buffer.max_ahead_ticks());
        while self.peer_checksums.len() > 16 {
            let victim = self
                .peer_checksums
                .keys()
                .copied()
                .find(|t| t.0 < min_window || t.0 > max_window)
                .or_else(|| {
                    self.peer_checksums
                        .iter()
                        .rev()
                        .find(|(t, by_p)| {
                            !t.0.is_multiple_of(self.checksum_interval)
                                && !by_p.contains_key(&self.local_player)
                        })
                        .map(|(&t, _)| t)
                })
                .or_else(|| {
                    self.peer_checksums
                        .iter()
                        .rev()
                        .find(|(_, by_p)| !by_p.contains_key(&self.local_player))
                        .map(|(&t, _)| t)
                })
                .or_else(|| self.peer_checksums.keys().next().copied());
            if let Some(tick) = victim {
                self.peer_checksums.remove(&tick);
            } else {
                break;
            }
        }
    }

    /// Returns `true` if all expected peers have submitted turns for `tick`.
    #[must_use]
    pub fn is_tick_ready(&self, tick: Tick) -> bool {
        self.buffer.is_tick_ready(tick)
    }

    /// Pops and merges all player commands for `tick` once every peer has delivered its turn.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if peer checksums attached to this tick disagree.
    pub fn pop_ready_commands(
        &mut self,
        tick: Tick,
    ) -> Result<Option<Vec<StampedCommand>>, Box<DesyncReport>> {
        self.buffer.pop_ready_turn_checked(tick)
    }

    /// Advances `world` by one deterministic `60 Hz` tick if all peer turns for `world.tick()`
    /// have arrived, feeding sorted commands into [`SimWorld::step`] and validating periodic
    /// checksums every `checksum_interval` ticks.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if any peer checksum disagrees on this tick.
    pub fn try_step_world(
        &mut self,
        world: &mut SimWorld,
    ) -> Result<Option<LockstepStepOutcome>, Box<DesyncReport>> {
        self.try_step_world_with_hooks(world, None)
    }

    /// Advances `world` by one deterministic `60 Hz` tick while driving an optional
    /// [`ModEventSink`] (for Luau-modded matches), validating periodic checksums every
    /// `checksum_interval` ticks.
    ///
    /// # Errors
    /// Returns [`DesyncReport`] if any peer checksum disagrees on this tick.
    pub fn try_step_world_with_hooks(
        &mut self,
        world: &mut SimWorld,
        sink: Option<&mut dyn ModEventSink>,
    ) -> Result<Option<LockstepStepOutcome>, Box<DesyncReport>> {
        let tick = world.tick();
        let mut commands = match self.buffer.pop_ready_turn_checked(tick) {
            Ok(Some(cmds)) => cmds,
            Ok(None) => return Ok(None),
            Err(report) => {
                if self.detected_desync.is_none() {
                    self.detected_desync = Some((*report).clone());
                }
                return Err(report);
            }
        };

        let mut sim_commands = Vec::with_capacity(commands.len());
        commands.retain(|stamped| {
            let mut cmd = SimCommand::from(stamped.clone());
            if !self.authority.admit(world, &mut cmd) {
                return false;
            }
            sim_commands.push(cmd);
            true
        });
        let events = match sink {
            Some(s) => world.step_with_hooks(&sim_commands, Some(s)),
            None => world.step(&sim_commands),
        };

        let post_tick = world.tick();
        let checkpoint_checksum = if post_tick.0.is_multiple_of(self.checksum_interval) {
            let cs = world.checksums();
            if let Err(report) = self.record_and_verify_checksum(self.local_player, cs) {
                self.peer_checksums
                    .entry(cs.tick)
                    .or_default()
                    .insert(self.local_player, cs);
                self.evict_excess_checksums();
                return Err(report);
            }
            Some(cs)
        } else {
            None
        };

        Ok(Some(LockstepStepOutcome {
            executed_tick: tick,
            commands,
            events,
            checkpoint_checksum,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roster_reset_preserves_only_unstamped_input() {
        let players = [PlayerId(0), PlayerId(1)];
        let mut session = LockstepSession::new(players[1], players);
        session.bootstrap_initial_turns();
        session.queue_local_command(PlayerCommand::SetShareOptOut { opt_out: false });
        let sent = session.produce_local_turns(Tick::ZERO, None);
        assert_eq!(sent[0].commands.len(), 1);
        session.queue_local_command(PlayerCommand::SetShareOptOut { opt_out: true });
        session.resume_after_roster_change(Tick(4), &players, 6, 1);
        let after = session.produce_local_turns(Tick(4), None);
        assert_eq!(after[0].commands.len(), 1);
        assert_eq!(
            after[0].commands[0].command,
            PlayerCommand::SetShareOptOut { opt_out: true }
        );
        assert_eq!(
            session.produce_local_turns(Tick(5), None)[0].commands,
            Vec::<StampedCommand>::new()
        );
    }

    #[test]
    fn ten_player_lockstep_advances_and_handles_disconnect_and_resync() {
        let all_players: Vec<PlayerId> = (0..10_u8).map(PlayerId).collect();
        let mut sessions: Vec<LockstepSession> = all_players
            .iter()
            .map(|&p| {
                let mut s = LockstepSession::new(p, all_players.iter().copied());
                s.bootstrap_initial_turns();
                s
            })
            .collect();

        // Advance 30 ticks across all 10 players with zero stalls.
        for t in 0_u64..30 {
            let cur = Tick(t);
            let mut batch = Vec::with_capacity(10);
            for s in &mut sessions {
                batch.extend(s.produce_local_turns(cur, None));
            }
            for s in &mut sessions {
                for turn in &batch {
                    if turn.player != s.local_player() {
                        s.receive_remote_turn(turn.clone()).unwrap();
                    }
                }
                assert!(s.is_tick_ready(cur));
                assert_eq!(s.missing_players_for_tick(cur), Vec::<PlayerId>::new());
                assert!(s.pop_ready_commands(cur).unwrap().is_some());
            }
        }

        // Simulate PlayerId(9) disconnecting at tick 30 -> remaining 9 peers inspect missing
        // player, drop PlayerId(9) cleanly without deadlock, and keep advancing!
        let drop_tick = Tick(30);
        assert_eq!(sessions[0].player_count(), 10);
        assert!(!sessions[0].remove_player(PlayerId(0))); // local player cannot be removed
        let mut survivors = sessions;
        survivors.pop();
        for s in &mut survivors {
            assert!(s.remove_player_from_tick(PlayerId(9), drop_tick));
            assert_eq!(s.player_count(), 9);
        }

        for t in 30_u64..45 {
            let cur = Tick(t);
            let mut batch = Vec::with_capacity(9);
            for s in &mut survivors {
                batch.extend(s.produce_local_turns(cur, None));
            }
            for s in &mut survivors {
                for turn in &batch {
                    if turn.player != s.local_player() {
                        s.receive_remote_turn(turn.clone()).unwrap();
                    }
                }
                assert!(s.is_tick_ready(cur));
                assert!(s.pop_ready_commands(cur).unwrap().is_some());
            }
        }

        // PlayerId(9) reconnects via StateResync at tick 45 -> all 10 align via reset_to_resync!
        let rejoined = LockstepSession::new(PlayerId(9), all_players.iter().copied());
        survivors.push(rejoined);
        for s in &mut survivors {
            s.reset_to_resync(Tick(45), all_players.iter().copied(), 6);
            assert_eq!(s.player_count(), 10);
            assert_eq!(s.next_local_turn_tick(), Some(Tick(51)));
            assert!(s.is_tick_ready(Tick(45)));
        }

        // Verify resumed 10-player lockstep runs cleanly past bootstrap bridge into tick 60.
        for t in 45_u64..60 {
            let cur = Tick(t);
            let mut batch = Vec::with_capacity(10);
            for s in &mut survivors {
                batch.extend(s.produce_local_turns(cur, None));
            }
            for s in &mut survivors {
                for turn in &batch {
                    if turn.player != s.local_player() {
                        s.receive_remote_turn(turn.clone()).unwrap();
                    }
                }
                assert!(s.is_tick_ready(cur));
                assert!(s.pop_ready_commands(cur).unwrap().is_some());
            }
        }
    }
}
