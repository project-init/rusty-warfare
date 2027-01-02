//! Deterministic Survival Wave Mode engine.
//!
//! Implements the full wave progression scheduler, deterministic spawn-offset
//! generator, classic and modern wave rosters, custom `survivalWaves` script
//! parser, dedicated hostile wave side setup, minimap arrival markers, and
//! periodic wave assault driver.

use std::fmt::Write as _;

use rw_types::{
    AngleFx, BakedRegistry, PingKind, PlayerControl, PlayerId, PlayerSlot, RoutePolicy, TeamId,
    Tick, UnitId, UnitTypeId, Vec2Fx,
};

use crate::events::{SimNotification, TeamPingEvent, TickEvents};
use crate::map::{MapData, MapScenario};
use crate::specs::UnitRole;
use crate::unit::UnitOrder;
use crate::world::{NEUTRAL_OWNER, NEUTRAL_TEAM, SimWorld};

/// Default hostile alliance identifier assigned to an auto-created wave side.
pub const SURVIVAL_WAVE_ALLY_GROUP: u8 = 100;

/// Initial countdown ticks (`50 s` at `60 Hz`) for classic waves or negative difficulty.
pub const INITIAL_TIMER_CLASSIC_OR_EASY_TICKS: f32 = 3_000.0;

/// Initial countdown ticks (`20 s` at `60 Hz`) for modern waves at difficulty `>= 0`.
pub const INITIAL_TIMER_MODERN_TICKS: f32 = 1_200.0;

/// Base inter-wave countdown ticks (`30 s` at `60 Hz`).
pub const BASE_INTER_WAVE_TICKS: f32 = 1_800.0;

/// Wave arrival banner display duration (`3 s` at `60 Hz`).
pub const WAVE_BANNER_TICKS: f32 = 180.0;

/// Spawn offset half-extent in pixels (`[-85, 85)`).
pub const WAVE_SPAWN_SPREAD_PX: i32 = 85;

/// Default modern normal wave roster `(code_name, count_weight)`.
pub const DEFAULT_NORMAL_ROSTER: [(&str, f32); 11] = [
    ("core:scout", 0.7),
    ("core:tank", 2.1),
    ("core:basic_mech", 1.0),
    ("core:light_gunship", 2.8),
    ("core:hovertank", 1.9),
    ("core:helicopter", 0.8),
    ("core:heavy_tank", 1.0),
    ("core:heavy_hovertank", 0.8),
    ("core:gunship", 0.7),
    ("core:plasma_tank", 0.6),
    ("core:missile_airship", 0.4),
];

/// Default modern boss wave roster `(code_name, count_weight)`.
pub const DEFAULT_BOSS_ROSTER: [(&str, f32); 2] = [
    ("core:experimental_tank", 1.0),
    ("core:shielded_hovertank", 0.5),
];

/// Deterministic stateless integer generator matching the signed 32-bit wrapping
/// modular scatter formula (`[min, max)` when `min < max`, else `min`).
#[must_use]
pub const fn not_rand_int(seed: i32, tick: i32, min: i32, max: i32, salt: i32) -> i32 {
    if min >= max {
        return min;
    }
    let range = max.wrapping_sub(min);
    if range <= 0 {
        return min;
    }
    let mut acc = seed;
    acc = acc.wrapping_add(salt.wrapping_mul(133_333_333).wrapping_mul(range));
    acc = acc.wrapping_add(salt.wrapping_mul(13_131_313));
    acc = acc.wrapping_add(salt.wrapping_mul(tick.wrapping_mul(13_131_313)));
    acc = acc.wrapping_add(
        tick.wrapping_mul(1_313_131_313)
            .wrapping_add(tick.wrapping_rem(10)),
    );
    let mut rem = acc.wrapping_rem(range);
    if rem < 0 {
        rem = rem.wrapping_neg();
    }
    rem.wrapping_add(min)
}

/// Moves `value` toward `0.0` by `step` without overshooting.
#[must_use]
pub fn approach_zero(value: f32, step: f32) -> f32 {
    if value > step {
        value - step
    } else if value < -step {
        value + step
    } else {
        0.0_f32
    }
}

/// Single resolved roster entry pairing a prototype ID with its count scaling weight.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurvivalRosterEntry {
    /// Resolved unit prototype ID.
    pub unit_type: UnitTypeId,
    /// Relative spawn quantity multiplier.
    pub weight: f32,
}

/// One unit group `(unit_type, count)` within a scheduled survival wave.
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WaveGroup {
    /// Prototype to spawn.
    pub unit_type: UnitTypeId,
    /// Number of units to spawn in this group.
    pub count: i32,
}

/// Composed wave payload ready to spawn at an attack point.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ComposedWave {
    /// `true` when this wave includes a boss entry.
    pub is_boss: bool,
    /// Ordered unit groups spawned by this wave.
    pub groups: Vec<WaveGroup>,
}

impl ComposedWave {
    /// Adds `count` of `unit_type`, merging into an existing matching group if present.
    pub fn add_group(&mut self, unit_type: UnitTypeId, count: i32) {
        if count <= 0 {
            return;
        }
        for existing in &mut self.groups {
            if existing.unit_type == unit_type {
                existing.count = existing.count.saturating_add(count);
                return;
            }
        }
        self.groups.push(WaveGroup { unit_type, count });
    }

    /// Formats a human-readable wave composition summary (e.g. `"3x Tank, 1x Heavy Tank"`).
    #[must_use]
    pub fn format_summary(&self, registry: &BakedRegistry) -> String {
        if self.groups.is_empty() {
            return String::from("No units");
        }
        let mut out = String::new();
        for (idx, group) in self.groups.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let name = registry
                .unit(group.unit_type)
                .map_or("Unit", |proto| proto.display_name.as_str());
            let _ = write!(out, "{}x {name}", group.count);
        }
        out
    }
}

/// Single parsed line in a custom `survivalWaves` scenario script.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CustomSurvivalWave {
    /// Individual unit group entries to spawn (preserving script order).
    pub groups: Vec<WaveGroup>,
    /// Delay relative to the preceding wave in seconds.
    pub delay_sec: f32,
    /// Cumulative activation time from match start in whole seconds.
    pub activate_sec: i32,
    /// Optional banner/HUD display label parsed from the wave line.
    pub display_text: Option<String>,
    /// Lock the active spawn point after this wave activates (`lockSpawn`).
    pub lock_spawn: bool,
    /// Unlock the active spawn point after this wave activates (`unlockSpawn`).
    pub unlock_spawn: bool,
    /// Suppress countdown timer display (`noTimer`).
    pub no_timer: bool,
}

/// Recorded details of an individual unit spawned by a survival wave.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurvivalSpawnRecord {
    /// Spawned unit handle.
    pub unit: UnitId,
    /// Spawned unit prototype ID.
    pub unit_type: UnitTypeId,
    /// Clamped pixel X coordinate (`[0.0, map_width_px]`).
    pub x_px: f32,
    /// Clamped pixel Y coordinate (`[0.0, map_height_px]`).
    pub y_px: f32,
    /// Spawn heading in degrees (`[-180.0, 180.0)`).
    pub heading_deg: f32,
    /// `true` for the first unit (`index == 0`) of each spawned group.
    pub has_minimap_marker: bool,
}

/// Active minimap marker pointing to a spawned survival wave vanguard unit.
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SurvivalMinimapMarker {
    /// Tracked vanguard unit handle.
    pub unit: UnitId,
    /// World-space position at spawn time.
    pub pos: Vec2Fx,
    /// Pixel X coordinate at spawn time.
    pub x_px: f32,
    /// Pixel Y coordinate at spawn time.
    pub y_px: f32,
    /// 1-based wave number that emitted this marker.
    pub wave_number: i32,
    /// Simulation tick when this marker was emitted.
    pub spawned_tick: Tick,
}

/// Resolved dedicated wave AI seat assignment.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct WaveSeat {
    pub player: PlayerId,
    pub team: TeamId,
    pub ally_group: u8,
    pub created_missing_side: bool,
}

/// Complete deterministic runtime state of the Survival Wave Mode scheduler.
#[expect(
    clippy::struct_excessive_bools,
    reason = "survival scheduler tracks independent classic/custom/bug/defeat/lock flags"
)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SurvivalState {
    /// Dedicated hostile team owning spawned wave units.
    pub wave_team: TeamId,
    /// Dedicated hostile player slot owning spawned wave units.
    pub wave_player: PlayerId,
    /// Alliance group ID assigned to the wave side (`100` by default).
    pub wave_ally_group: u8,
    /// `true` if a missing wave side was created automatically rather than reusing an existing AI seat.
    pub created_wave_side: bool,
    /// `true` when classic 6-stage wave progression is active instead of modern weighted rosters.
    pub classic_waves: bool,
    /// `true` when a custom `survivalWaves` script drives wave activation.
    pub custom_mode: bool,
    /// Bug-wave override flag (replaces classic spawns with `core:ladybug`).
    pub bug_waves: bool,
    /// `true` once all defending players have been defeated (halts further waves).
    pub defeated: bool,
    /// Difficulty offset (`-2` = Very Easy .. `3` = Impossible, `0` = Medium).
    pub difficulty: i32,
    /// Count of waves spawned so far (`0` before Wave 1).
    pub wave_number: i32,
    /// Progression stage cursor (`u`).
    pub wave_stage: i32,
    /// Base unit quantity cursor (`v`, starts at `2`).
    pub wave_base_count: i32,
    /// Classic escalation tier cursor (`w`, starts at `1`).
    pub wave_tier: i32,
    /// Countdown ticks remaining until the next standard/classic wave spawns (`z`).
    pub timer_ticks: f32,
    /// Countdown ticks remaining for the active wave arrival banner (`A`).
    pub banner_ticks: f32,
    /// Summary string of the most recently spawned wave (`s`).
    pub last_wave_summary: Option<String>,
    /// Candidate wave arrival points in TMX pixel coordinates.
    pub spawn_points: Vec<[f32; 2]>,
    /// Currently latched spawn point for custom wave scripts (`P`).
    pub active_spawn_point: [f32; 2],
    /// Whether `active_spawn_point` has been initialized (`R`).
    pub has_active_spawn_point: bool,
    /// Whether `active_spawn_point` is locked across consecutive custom waves (`Q`).
    pub spawn_locked: bool,
    /// Normal wave unit roster (resolved from registry).
    pub normal_roster: Vec<SurvivalRosterEntry>,
    /// Boss wave unit roster (resolved from registry).
    pub boss_roster: Vec<SurvivalRosterEntry>,
    /// Parsed custom `survivalWaves` schedule when `custom_mode == true`.
    pub custom_waves: Vec<CustomSurvivalWave>,
    /// Units spawned during the most recent wave call (for telemetry & testing).
    pub last_wave_spawns: Vec<SurvivalSpawnRecord>,
    /// Live vanguard minimap markers emitted for each wave group's first unit.
    pub active_markers: Vec<SurvivalMinimapMarker>,
    /// Autonomous wave attack phase (`0 -> 1 -> 2 -> 0`).
    pub ai_attack_phase: i32,
    /// Autonomous wave attack countdown ticks (capped at `30.0`).
    pub ai_attack_timer: f32,
    /// Deterministic target selection cycle counter for wave attack orders.
    pub ai_attack_cycle: i32,
}

impl SurvivalState {
    /// Initializes a deterministic [`SurvivalState`] from map scenario metadata,
    /// mode flags, difficulty, and baked unit registry.
    #[must_use]
    pub(crate) fn new(
        map: &MapData,
        registry: &BakedRegistry,
        players: &[PlayerSlot],
        seat: WaveSeat,
        classic_waves: bool,
        difficulty: i32,
    ) -> Self {
        let scenario = map.scenario.as_ref();
        let classic = classic_waves || scenario.is_some_and(|s| s.survival_waves_classic);
        let initial_timer = if classic || difficulty < 0 {
            INITIAL_TIMER_CLASSIC_OR_EASY_TICKS
        } else {
            INITIAL_TIMER_MODERN_TICKS
        };

        let normal_roster = build_default_roster(registry, &DEFAULT_NORMAL_ROSTER);
        let boss_roster = build_default_roster(registry, &DEFAULT_BOSS_ROSTER);
        let spawn_points = resolve_spawn_points(map, players, seat.team);

        let (custom_mode, custom_waves) = match scenario.and_then(|s| s.survival_waves.as_deref()) {
            Some(script) => (true, parse_custom_survival_waves(script, registry)),
            None => (false, Vec::new()),
        };

        let initial_spawn = spawn_points.first().copied().unwrap_or([0.0, 0.0]);

        Self {
            wave_team: seat.team,
            wave_player: seat.player,
            wave_ally_group: seat.ally_group,
            created_wave_side: seat.created_missing_side,
            classic_waves: classic,
            custom_mode,
            bug_waves: false,
            defeated: false,
            difficulty,
            wave_number: 0,
            wave_stage: 0,
            wave_base_count: 2,
            wave_tier: 1,
            timer_ticks: initial_timer,
            banner_ticks: 0.0,
            last_wave_summary: None,
            spawn_points,
            active_spawn_point: initial_spawn,
            has_active_spawn_point: false,
            spawn_locked: false,
            normal_roster,
            boss_roster,
            custom_waves,
            last_wave_spawns: Vec::new(),
            active_markers: Vec::new(),
            ai_attack_phase: 0,
            ai_attack_timer: 0.0,
            ai_attack_cycle: 0,
        }
    }

    /// Replaces the normal and/or boss rosters from declarative `extra_rules` strings
    /// (format `"unit_a:1.0,unit_b:0.5"`). Empty or invalid strings leave existing rosters intact.
    pub fn apply_roster_overrides(
        &mut self,
        normal_spec: Option<&str>,
        boss_spec: Option<&str>,
        registry: &BakedRegistry,
    ) {
        if let Some(spec) = normal_spec {
            let parsed = parse_roster_spec(spec, registry);
            if !parsed.is_empty() {
                self.normal_roster = parsed;
            }
        }
        if let Some(spec) = boss_spec {
            let parsed = parse_roster_spec(spec, registry);
            if !parsed.is_empty() {
                self.boss_roster = parsed;
            }
        }
    }

    /// Returns the next scheduled custom wave, if running in custom script mode and waves remain.
    #[must_use]
    pub fn next_custom_wave(&self) -> Option<&CustomSurvivalWave> {
        let idx = usize::try_from(self.wave_number).ok()?;
        self.custom_waves.get(idx)
    }

    /// Computes a modern-progression wave group list, optionally advancing progression cursors.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "exact binary32/i32 count truncation matching survival wave scaling formula"
    )]
    pub fn compose_modern_wave(&mut self, advance: bool) -> ComposedWave {
        let mut wave = ComposedWave::default();
        let mut is_boss = false;

        if self.wave_stage > 50 && (self.wave_stage + 1) % 100 == 0 {
            let boss_len = self.boss_roster.len();
            let boss_tier = self.wave_stage / 100;
            if boss_len > 0 {
                let idx =
                    usize::try_from(boss_tier.rem_euclid(i32::try_from(boss_len).unwrap_or(1)))
                        .unwrap_or(0);
                if let Some(entry) = self.boss_roster.get(idx) {
                    let count = ((boss_tier as f32) * entry.weight) as i32;
                    wave.add_group(entry.unit_type, count.max(1));
                }
            }
            is_boss = true;
            wave.is_boss = true;
        }

        let diff_bonus = self.difficulty.max(0);
        add_modern_roster_group(
            &self.normal_roster,
            &mut wave,
            self.wave_stage + diff_bonus,
            1.0_f32,
        );
        if self.wave_stage > 15 && !is_boss {
            let secondary_idx = (((self.wave_stage + diff_bonus) as f32) * 1.1_f32) as i32 - 11;
            add_modern_roster_group(&self.normal_roster, &mut wave, secondary_idx, 0.5_f32);
        }

        if advance {
            self.wave_stage += 1;
            self.wave_base_count += 1;
        }
        wave
    }

    /// Computes a classic-progression wave group list, optionally advancing `u`/`v`/`w` cursors.
    pub fn compose_classic_wave(
        &mut self,
        registry: &BakedRegistry,
        advance: bool,
    ) -> ComposedWave {
        let mut wave = ComposedWave::default();
        let mut count = self.wave_base_count;
        let unit_name = if self.bug_waves {
            "core:ladybug"
        } else {
            let selected = match self.wave_stage {
                0 => {
                    count += 1;
                    "core:tank"
                }
                1 => "core:hovertank",
                2 => "core:helicopter",
                3 => {
                    count = self.wave_tier;
                    "core:heavy_tank"
                }
                4 => {
                    count = self.wave_tier;
                    if self.wave_tier % 2 == 0 {
                        "core:gunship"
                    } else {
                        "core:heavy_hovertank"
                    }
                }
                5 => {
                    wave.is_boss = true;
                    count = 1;
                    "core:experimental_tank"
                }
                _ => "core:tank",
            };

            if advance {
                self.wave_stage += 1;
                let reset = if self.wave_tier == 1 {
                    self.wave_stage > 2
                } else if self.wave_tier < 5 {
                    self.wave_stage > 4
                } else {
                    self.wave_stage > 5 || (self.wave_stage > 4 && self.wave_tier % 2 == 0)
                };
                if reset {
                    self.wave_stage = 0;
                    self.wave_base_count += 2;
                    self.wave_tier += 1;
                }
            }
            selected
        };

        if let Some(uid) = resolve_survival_unit_id(registry, unit_name) {
            wave.add_group(uid, count.max(1));
        }
        wave
    }

    /// Computes the non-mutating preview string for the upcoming wave.
    #[must_use]
    pub fn preview_next_wave(&self, registry: &BakedRegistry) -> Option<String> {
        if self.custom_mode {
            let next = self.next_custom_wave()?;
            if let Some(label) = &next.display_text
                && !label.is_empty()
            {
                return Some(label.clone());
            }
            let mut composed = ComposedWave::default();
            for group in &next.groups {
                composed.add_group(group.unit_type, group.count);
            }
            return Some(composed.format_summary(registry));
        }
        let mut scratch = self.clone();
        let wave = if self.classic_waves {
            scratch.compose_classic_wave(registry, false)
        } else {
            scratch.compose_modern_wave(false)
        };
        Some(wave.format_summary(registry))
    }

    /// Updates a BLAKE3 hasher with all deterministic survival scheduler state.
    pub(crate) fn hash_into(&self, hasher: &mut blake3::Hasher) {
        hasher.update(b"rw-survival-v1");
        hasher.update(&[
            self.wave_team.0,
            self.wave_player.0,
            self.wave_ally_group,
            u8::from(self.created_wave_side),
            u8::from(self.classic_waves),
            u8::from(self.custom_mode),
            u8::from(self.bug_waves),
            u8::from(self.defeated),
            u8::from(self.has_active_spawn_point),
            u8::from(self.spawn_locked),
        ]);
        hasher.update(&self.difficulty.to_le_bytes());
        hasher.update(&self.wave_number.to_le_bytes());
        hasher.update(&self.wave_stage.to_le_bytes());
        hasher.update(&self.wave_base_count.to_le_bytes());
        hasher.update(&self.wave_tier.to_le_bytes());
        hasher.update(&self.timer_ticks.to_bits().to_le_bytes());
        hasher.update(&self.banner_ticks.to_bits().to_le_bytes());
        hasher.update(&self.active_spawn_point[0].to_bits().to_le_bytes());
        hasher.update(&self.active_spawn_point[1].to_bits().to_le_bytes());
        hasher.update(&self.ai_attack_phase.to_le_bytes());
        hasher.update(&self.ai_attack_timer.to_bits().to_le_bytes());
        hasher.update(&self.ai_attack_cycle.to_le_bytes());
        hasher.update(
            &u32::try_from(self.spawn_points.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for pt in &self.spawn_points {
            hasher.update(&pt[0].to_bits().to_le_bytes());
            hasher.update(&pt[1].to_bits().to_le_bytes());
        }
        hasher.update(
            &u32::try_from(self.active_markers.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for marker in &self.active_markers {
            hasher.update(&marker.unit.index.to_le_bytes());
            hasher.update(&marker.unit.generation.to_le_bytes());
            hasher.update(&marker.x_px.to_bits().to_le_bytes());
            hasher.update(&marker.y_px.to_bits().to_le_bytes());
            hasher.update(&marker.wave_number.to_le_bytes());
        }
        hasher.update(b"rw-survival-rosters-v1");
        for roster in [&self.normal_roster, &self.boss_roster] {
            hasher.update(
                &u32::try_from(roster.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for entry in roster {
                hasher.update(&entry.unit_type.0.to_le_bytes());
                hasher.update(&entry.weight.to_bits().to_le_bytes());
            }
        }
        hasher.update(
            &u32::try_from(self.custom_waves.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for cw in &self.custom_waves {
            hasher.update(&cw.delay_sec.to_bits().to_le_bytes());
            hasher.update(&cw.activate_sec.to_le_bytes());
            hasher.update(&[
                u8::from(cw.lock_spawn),
                u8::from(cw.unlock_spawn),
                u8::from(cw.no_timer),
            ]);
            match &cw.display_text {
                Some(text) => {
                    hasher.update(&[1]);
                    hasher.update(&u32::try_from(text.len()).unwrap_or(u32::MAX).to_le_bytes());
                    hasher.update(text.as_bytes());
                }
                None => {
                    hasher.update(&[0]);
                }
            }
            hasher.update(
                &u32::try_from(cw.groups.len())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes(),
            );
            for group in &cw.groups {
                hasher.update(&group.unit_type.0.to_le_bytes());
                hasher.update(&group.count.to_le_bytes());
            }
        }
    }

    /// Selects the spawn point for a wave.
    ///
    /// Note (`P2SC-062`): Intentionally passes `len - 1` into half-open `not_rand_int` `[0, max)`
    /// for deterministic wave-arrival timing.
    fn pick_spawn_point_for_wave(&self, seed: i32, tick: i32, wave_salt: i32) -> [f32; 2] {
        if self.spawn_points.is_empty() {
            return [0.0, 0.0];
        }
        let max_idx = i32::try_from(self.spawn_points.len().saturating_sub(1)).unwrap_or(0);
        let idx = not_rand_int(seed, tick, 0, max_idx, wave_salt);
        let usize_idx = usize::try_from(idx)
            .unwrap_or(0)
            .min(self.spawn_points.len().saturating_sub(1));
        self.spawn_points[usize_idx]
    }

    /// Returns `true` when the next pending custom survival wave sets `noTimer` (`P2SC-053`, `P3SC-012`).
    #[must_use]
    pub fn timer_suppressed(&self) -> bool {
        self.custom_mode && self.next_custom_wave().is_some_and(|w| w.no_timer)
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "exact binary32 pow(n, 0.8f) and i32 truncation matching survival roster formula"
)]
fn add_modern_roster_group(
    roster: &[SurvivalRosterEntry],
    wave: &mut ComposedWave,
    mut index: i32,
    scale: f32,
) {
    if index < 0 {
        index = 0;
    }
    let len = roster.len();
    if len == 0 {
        return;
    }
    let len_i32 = i32::try_from(len).unwrap_or(1);
    let slot = usize::try_from(index % len_i32).unwrap_or(0);
    let Some(entry) = roster.get(slot) else {
        return;
    };
    let raw_count =
        (f64::from(index + 3) * 0.5_f64 * f64::from(entry.weight) * f64::from(scale)) as i32;
    let powered = libm::pow(f64::from(raw_count as f32), f64::from(0.8_f32)) as f32;
    let final_count = (powered as i32).max(1);
    wave.add_group(entry.unit_type, final_count);
}

/// Resolves the dedicated survival wave AI seat without clobbering any human or allied seat.
#[must_use]
pub(crate) fn resolve_wave_seat(
    players: &[PlayerSlot],
    scenario: Option<&MapScenario>,
) -> WaveSeat {
    let mut human_teams = [false; 256];
    let mut has_any_human = false;
    for slot in players {
        if slot.control == PlayerControl::Human {
            human_teams[usize::from(slot.team.0)] = true;
            has_any_human = true;
        }
    }
    let mut used_players = [false; 256];
    let mut used_teams = [false; 256];
    for slot in players {
        used_players[usize::from(slot.id.0)] = true;
        used_teams[usize::from(slot.team.0)] = true;
    }

    // 1. Respect explicit `team_info` with `ai = "survival"` when it does not collide with a human.
    if let Some(sc) = scenario {
        for ti in &sc.team_info {
            if ti
                .ai_mode
                .as_deref()
                .is_some_and(|m| m.trim().eq_ignore_ascii_case("survival"))
            {
                let tid = TeamId(ti.team);
                if human_teams[usize::from(tid.0)] {
                    continue;
                }
                let ally_group = ti.ally_group.unwrap_or(SURVIVAL_WAVE_ALLY_GROUP);
                if let Some(existing) = players
                    .iter()
                    .find(|s| s.team == tid && s.control != PlayerControl::Observer)
                {
                    if existing.control != PlayerControl::Human {
                        return WaveSeat {
                            player: existing.id,
                            team: existing.team,
                            ally_group,
                            created_missing_side: false,
                        };
                    }
                } else {
                    let pid = if used_players[usize::from(ti.team)] {
                        first_unused_player(&used_players)
                    } else {
                        PlayerId(ti.team)
                    };
                    return WaveSeat {
                        player: pid,
                        team: tid,
                        ally_group,
                        created_missing_side: true,
                    };
                }
            }
        }
    }

    // 2. Check slot 1: initialize missing player 1 in alliance 100 without overwriting an existing side.
    if let Some(slot1) = players.iter().find(|s| s.id == PlayerId(1)) {
        let collides_with_defender = slot1.control == PlayerControl::Human
            || slot1.control == PlayerControl::Observer
            || (has_any_human && human_teams[usize::from(slot1.team.0)])
            || (!has_any_human
                && players
                    .iter()
                    .any(|s| s.id == PlayerId(0) && s.team == slot1.team));
        if !collides_with_defender {
            return WaveSeat {
                player: slot1.id,
                team: slot1.team,
                ally_group: SURVIVAL_WAVE_ALLY_GROUP,
                created_missing_side: false,
            };
        }
        // Slot 1 is occupied by a human/ally/observer: allocate a distinct hostile wave seat.
        let pid = first_unused_player(&used_players);
        let tid = first_unused_team(&used_teams);
        return WaveSeat {
            player: pid,
            team: tid,
            ally_group: SURVIVAL_WAVE_ALLY_GROUP,
            created_missing_side: true,
        };
    }

    // Player 1 is absent: create dedicated wave side on PlayerId(1), TeamId(1) (or first unused team).
    let tid = if used_teams[1] {
        first_unused_team(&used_teams)
    } else {
        TeamId(1)
    };
    WaveSeat {
        player: PlayerId(1),
        team: tid,
        ally_group: SURVIVAL_WAVE_ALLY_GROUP,
        created_missing_side: true,
    }
}

fn first_unused_player(used: &[bool; 256]) -> PlayerId {
    for idx in 1_u8..254 {
        if !used[usize::from(idx)] {
            return PlayerId(idx);
        }
    }
    PlayerId(253)
}

fn first_unused_team(used: &[bool; 256]) -> TeamId {
    for idx in 1_u8..254 {
        if !used[usize::from(idx)] {
            return TeamId(idx);
        }
    }
    TeamId(253)
}

/// Derives deterministic survival arrival points in pixel coordinates (`20 px / tile`).
///
/// Uses explicit TMX `attack_point`s when present; otherwise derives hostile/perimeter
/// arrival points so Survival works on every shipped skirmish map.
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "tile coordinates are bounded well within exact f32 integer range"
)]
pub fn resolve_spawn_points(
    map: &MapData,
    players: &[PlayerSlot],
    wave_team: TeamId,
) -> Vec<[f32; 2]> {
    if let Some(sc) = &map.scenario
        && !sc.attack_points.is_empty()
    {
        return sc.attack_points.clone();
    }

    let defender_count = players
        .iter()
        .filter(|s| s.team != wave_team && s.control != PlayerControl::Observer)
        .count()
        .max(1);

    // Use non-defender map spawns when the map has spare spawn slots.
    if map.spawns.len() > defender_count {
        let mut pts = Vec::with_capacity(map.spawns.len() - defender_count);
        for tile in map.spawns.iter().skip(defender_count) {
            pts.push([
                (tile.x as f32 + 0.5_f32) * 20.0_f32,
                (tile.y as f32 + 0.5_f32) * 20.0_f32,
            ]);
        }
        return pts;
    }

    // Fallback: deterministic map perimeter points away from map edges.
    let w_px = f32::from(map.width) * 20.0_f32;
    let h_px = f32::from(map.height) * 20.0_f32;
    let margin_x = (40.0_f32).min(w_px * 0.25_f32);
    let margin_y = (40.0_f32).min(h_px * 0.25_f32);
    vec![
        [w_px - margin_x, margin_y],
        [w_px - margin_x, h_px - margin_y],
        [margin_x, h_px - margin_y],
        [margin_x, margin_y],
    ]
}

/// Resolves a survival unit name or legacy alias strictly against `registry` (returning `None`
/// for unknown names instead of silently substituting a fallback unit; `SC-046`).
#[must_use]
pub fn resolve_survival_unit_id_strict(
    registry: &BakedRegistry,
    raw_name: &str,
) -> Option<UnitTypeId> {
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(proto) = lookup_unit_exact_or_ci(registry, trimmed) {
        return Some(proto);
    }

    // P2SC-025 / P3SC-003: Single authoritative classic-slug canonicalizer shared with TMX & scenarios.
    let tmx_canonical = crate::tmx::canonicalize_unit_marker_slug(trimmed);
    if let Some(proto) = lookup_unit_exact_or_ci(registry, &tmx_canonical) {
        return Some(proto);
    }

    let snake = camel_to_snake(trimmed);
    lookup_unit_exact_or_ci(registry, &snake)
}

/// Resolves a survival unit name or legacy alias against `registry`, falling back to `core:tank`.
#[must_use]
pub fn resolve_survival_unit_id(registry: &BakedRegistry, raw_name: &str) -> Option<UnitTypeId> {
    resolve_survival_unit_id_strict(registry, raw_name).or_else(|| fallback_tank_id(registry))
}

fn lookup_unit_exact_or_ci(registry: &BakedRegistry, name: &str) -> Option<UnitTypeId> {
    if let Some(proto) = registry.unit_by_code_name(name) {
        return Some(proto.id);
    }
    let bare = name.strip_prefix("core:").unwrap_or(name);
    for proto in &registry.units {
        if proto.code_name.eq_ignore_ascii_case(name) {
            return Some(proto.id);
        }
        let proto_bare = proto
            .code_name
            .strip_prefix("core:")
            .unwrap_or(&proto.code_name);
        if proto_bare.eq_ignore_ascii_case(bare) {
            return Some(proto.id);
        }
    }
    None
}

fn fallback_tank_id(registry: &BakedRegistry) -> Option<UnitTypeId> {
    lookup_unit_exact_or_ci(registry, "core:tank").or_else(|| registry.units.first().map(|u| u.id))
}

fn camel_to_snake(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 4);
    for (idx, ch) in input.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if idx > 0 && !out.ends_with('_') {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch.to_ascii_lowercase());
        }
    }
    out
}

fn build_default_roster(
    registry: &BakedRegistry,
    entries: &[(&str, f32)],
) -> Vec<SurvivalRosterEntry> {
    let mut out = Vec::with_capacity(entries.len());
    for &(name, weight) in entries {
        if let Some(unit_type) = resolve_survival_unit_id(registry, name) {
            out.push(SurvivalRosterEntry { unit_type, weight });
        }
    }
    out
}

/// Parses a comma-separated declarative roster string (`"core:scout:0.7,core:tank:2.1"`).
#[must_use]
pub fn parse_roster_spec(raw: &str, registry: &BakedRegistry) -> Vec<SurvivalRosterEntry> {
    let mut out = Vec::new();
    for item in raw.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((name_part, weight_part)) = trimmed.rsplit_once(':') else {
            continue;
        };
        let Ok(weight) = weight_part.trim().parse::<f32>() else {
            continue;
        };
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        if let Some(unit_type) = resolve_survival_unit_id_strict(registry, name_part.trim()) {
            out.push(SurvivalRosterEntry { unit_type, weight });
        }
    }
    out
}

/// Parses a multi-line custom `survivalWaves` scenario script into cumulative [`CustomSurvivalWave`]s.
///
/// Supported syntax:
/// - `+<MM:SS|SS> [display text] [[lockSpawn,unlockSpawn,noTimer,paused,win]] [- N unitName, ...]`
/// - `!<options>` (zero-delay directive line)
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "wave activation times accumulate whole seconds matching script format"
)]
pub fn parse_custom_survival_waves(
    script: &str,
    registry: &BakedRegistry,
) -> Vec<CustomSurvivalWave> {
    let mut waves = Vec::new();
    let mut cumulative_sec: i32 = 0;

    for raw_line in script.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(mut wave) = parse_custom_wave_line(line, registry) {
            cumulative_sec = cumulative_sec.saturating_add(wave.delay_sec as i32);
            wave.activate_sec = cumulative_sec;
            waves.push(wave);
        }
    }
    waves
}

fn parse_custom_wave_line(line: &str, registry: &BakedRegistry) -> Option<CustomSurvivalWave> {
    let (time_str, display_str, options_str, units_str) = if let Some(rest) = line.strip_prefix('+')
    {
        // Split time token from remainder at first ASCII space.
        let (time_tok, after_time) = match rest.find(' ') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        // Split optional `- units` section from left-hand display/options.
        // Note: `-` starts the unit list when outside `[...]`.
        let (before_units, units_opt) = split_custom_units_section(after_time);
        // Split optional `[options]` section from display text.
        let (display_part, options_opt) = if let Some(open) = before_units.find('[') {
            if let Some(close_rel) = before_units[open + 1..].find(']') {
                let close = open + 1 + close_rel;
                (&before_units[..open], Some(&before_units[open + 1..close]))
            } else {
                (before_units, None)
            }
        } else {
            (before_units, None)
        };
        (Some(time_tok), Some(display_part), options_opt, units_opt)
    } else {
        let opts = line.strip_prefix('!')?;
        (None, None, Some(opts), None)
    };

    let delay_sec = match time_str {
        Some(raw) => parse_wave_time_seconds(raw)?,
        None => 0.0_f32,
    };

    let display_text = display_str
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let mut lock_spawn = false;
    let mut unlock_spawn = false;
    let mut no_timer = false;
    if let Some(opts) = options_str {
        for raw_opt in opts.split(',') {
            let key = raw_opt.split(':').next().map_or("", str::trim);
            if key.eq_ignore_ascii_case("lockSpawn") {
                lock_spawn = true;
            } else if key.eq_ignore_ascii_case("unlockSpawn") {
                unlock_spawn = true;
            } else if key.eq_ignore_ascii_case("noTimer") {
                no_timer = true;
            }
        }
    }

    let mut groups = Vec::new();
    if let Some(raw_units) = units_str {
        let cleaned = raw_units.trim().strip_prefix('-').unwrap_or(raw_units);
        for raw_entry in cleaned.split(',') {
            let entry = raw_entry.trim();
            if entry.is_empty() {
                continue;
            }
            let Some((count_str, unit_name)) = entry.split_once(' ') else {
                continue;
            };
            let Ok(count) = count_str.trim().parse::<i32>() else {
                continue;
            };
            let unit_name = unit_name.trim();
            if count <= 0 || unit_name.is_empty() {
                continue;
            }
            if let Some(unit_type) = resolve_survival_unit_id_strict(registry, unit_name) {
                groups.push(WaveGroup { unit_type, count });
            }
        }
    }

    Some(CustomSurvivalWave {
        groups,
        delay_sec,
        activate_sec: 0,
        display_text,
        lock_spawn,
        unlock_spawn,
        no_timer,
    })
}

fn split_custom_units_section(input: &str) -> (&str, Option<&str>) {
    let mut in_brackets = false;
    for (idx, ch) in input.char_indices() {
        match ch {
            '[' => in_brackets = true,
            ']' => in_brackets = false,
            '-' if !in_brackets => {
                return (&input[..idx], Some(&input[idx..]));
            }
            _ => {}
        }
    }
    (input, None)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "wave timer durations in seconds fit cleanly in f32"
)]
fn parse_wave_time_seconds(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(0.0_f32);
    }
    let parts: Vec<&str> = trimmed.split(':').collect();
    match parts.as_slice() {
        [secs_str] => {
            let secs = secs_str.trim().parse::<i32>().ok()?;
            Some(secs as f32)
        }
        [mins_str, secs_str] => {
            let mins = mins_str.trim().parse::<i32>().ok()?;
            let secs = secs_str.trim().parse::<i32>().ok()?;
            Some(mins.saturating_mul(60).saturating_add(secs) as f32)
        }
        _ => None,
    }
}

impl SimWorld {
    /// Returns read-only access to the active Survival Wave Mode state, or `None` for non-survival matches.
    #[must_use]
    pub fn survival_state(&self) -> Option<&SurvivalState> {
        self.survival_state.as_deref()
    }

    /// Returns a formatted preview of the upcoming survival wave (e.g. `"2x Scout"`),
    /// or `None` when Survival mode is inactive or no custom waves remain.
    #[must_use]
    pub fn survival_next_wave_preview(&self) -> Option<String> {
        self.survival_state
            .as_deref()?
            .preview_next_wave(&self.registry)
    }

    /// Configures declarative normal and/or boss survival wave rosters from `extra_rules` strings.
    pub fn configure_survival_rosters(
        &mut self,
        normal_spec: Option<&str>,
        boss_spec: Option<&str>,
    ) {
        if let Some(survival) = self.survival_state.as_mut() {
            survival.apply_roster_overrides(normal_spec, boss_spec, &self.registry);
        }
    }

    /// Toggles the classic bug-wave override (`core:ladybug`) when Survival mode is active.
    pub fn set_survival_bug_waves(&mut self, enabled: bool) {
        if let Some(survival) = self.survival_state.as_mut() {
            survival.bug_waves = enabled;
        }
    }

    /// Directly spawns one wave group list at pixel coordinate `spawn_px` using the exact
    /// deterministic scatter, heading, clamping, and group-leader minimap marker rules.
    ///
    /// Returns the ordered spawn records for all spawned units, or empty if Survival is inactive.
    pub fn survival_spawn_wave_at(
        &mut self,
        groups: &[WaveGroup],
        spawn_px: [f32; 2],
        events: &mut TickEvents,
    ) -> Vec<SurvivalSpawnRecord> {
        let Some((wave_team, wave_player, wave_number)) = self
            .survival_state
            .as_ref()
            .map(|s| (s.wave_team, s.wave_player, s.wave_number))
        else {
            return Vec::new();
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "deterministic scatter stream uses low 32 bits of tick"
        )]
        let tick_i32 = self.tick.0 as i32;
        let records = self.spawn_survival_wave_groups_inner(
            wave_team,
            wave_player,
            wave_number,
            groups,
            spawn_px,
            tick_i32,
            events,
        );
        if let Some(survival) = self.survival_state.as_mut() {
            survival.last_wave_spawns.clone_from(&records);
        }
        records
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        reason = "seed/tick low 32 bits and pixel bounds match deterministic wave scatter"
    )]
    fn spawn_survival_wave_groups_inner(
        &mut self,
        wave_team: TeamId,
        wave_player: PlayerId,
        wave_number: i32,
        groups: &[WaveGroup],
        spawn_px: [f32; 2],
        tick_i32: i32,
        events: &mut TickEvents,
    ) -> Vec<SurvivalSpawnRecord> {
        let map_width_px = f32::from(self.map.width) * 20.0_f32;
        let map_height_px = f32::from(self.map.height) * 20.0_f32;
        let seed_i32 = self.seed as i32;
        let defender_teams = self.survival_defender_teams(wave_team);

        let mut salt = 0_i32;
        let mut records = Vec::new();

        for group in groups {
            if group.count <= 0 {
                continue;
            }
            for unit_idx in 0..group.count {
                let dx = not_rand_int(
                    seed_i32,
                    tick_i32,
                    -WAVE_SPAWN_SPREAD_PX,
                    WAVE_SPAWN_SPREAD_PX,
                    salt,
                );
                let dy = not_rand_int(
                    seed_i32,
                    tick_i32,
                    -WAVE_SPAWN_SPREAD_PX,
                    WAVE_SPAWN_SPREAD_PX,
                    salt.wrapping_add(1),
                );
                let heading_deg =
                    not_rand_int(seed_i32, tick_i32, -180, 180, salt.wrapping_add(2)) as f32;
                salt = salt.wrapping_add(3);

                let mut x_px = spawn_px[0] + dx as f32;
                let mut y_px = spawn_px[1] + dy as f32;
                if x_px < 0.0_f32 {
                    x_px = 0.0_f32;
                }
                if y_px < 0.0_f32 {
                    y_px = 0.0_f32;
                }
                if x_px > map_width_px {
                    x_px = map_width_px;
                }
                if y_px > map_height_px {
                    y_px = map_height_px;
                }

                let world_pos = Vec2Fx::new(crate::pixel::tiles(x_px), crate::pixel::tiles(y_px));
                if let Some(uid) = self.spawn_unit_internal_owned(
                    wave_team,
                    wave_player,
                    group.unit_type,
                    world_pos,
                    false,
                    events,
                ) {
                    if let Some(unit) = self.units.get_mut(uid) {
                        let heading = crate::pixel::heading_bin(heading_deg);
                        unit.heading = heading;
                        unit.motion.signed_heading_bits = Some(heading_deg.to_bits());
                        unit.motion.drive_pos = [x_px.to_bits(), y_px.to_bits()];
                        for turret in &mut unit.turrets {
                            turret.world_angle = AngleFx::from_raw(
                                heading.to_raw().wrapping_add(turret.local_angle.to_raw()),
                            );
                        }
                    }

                    let has_marker = unit_idx == 0;
                    if has_marker {
                        if let Some(survival) = self.survival_state.as_mut()
                            && !survival.active_markers.iter().any(|m| m.unit == uid)
                        {
                            survival.active_markers.push(SurvivalMinimapMarker {
                                unit: uid,
                                pos: world_pos,
                                x_px,
                                y_px,
                                wave_number,
                                spawned_tick: self.tick,
                            });
                        }
                        for &def_team in &defender_teams {
                            events.pings.push(TeamPingEvent {
                                team: def_team,
                                player: wave_player,
                                point: world_pos,
                                kind: PingKind::Alert,
                            });
                        }
                    }

                    records.push(SurvivalSpawnRecord {
                        unit: uid,
                        unit_type: group.unit_type,
                        x_px,
                        y_px,
                        heading_deg,
                        has_minimap_marker: has_marker,
                    });
                }
            }
        }

        records
    }

    /// Advances the Survival Wave Mode scheduler and autonomous wave attack pressure by one tick.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "deterministic survival tick pipeline coordinating wave spawns, custom scripts, markers, and wave AI"
    )]
    pub(crate) fn tick_survival(&mut self, events: &mut TickEvents) {
        if self.survival_state.is_none() {
            return;
        }

        // Prune minimap markers whose tracked unit has been destroyed.
        if let Some(survival) = self.survival_state.as_mut() {
            survival
                .active_markers
                .retain(|marker| self.units.get(marker.unit).is_some());
            survival.banner_ticks = approach_zero(survival.banner_ticks, 1.0_f32);
        }

        let seed_i32 = self.seed as i32;
        let tick_i32 = (self.tick.0 as i32).wrapping_add(1);
        let sim_clock_ms = self.sim_clock_ms;

        let (custom_mode, defeated, wave_team, wave_player) = match self.survival_state.as_ref() {
            Some(s) => (s.custom_mode, s.defeated, s.wave_team, s.wave_player),
            None => return,
        };

        if !defeated {
            if custom_mode {
                // Custom `survivalWaves` script progression.
                let next_ready = self
                    .survival_state
                    .as_ref()
                    .map(|s| match s.next_custom_wave() {
                        Some(cw) => {
                            if cw.activate_sec.saturating_mul(1_000) < sim_clock_ms {
                                (true, false, Some(cw.clone()))
                            } else {
                                (false, false, None)
                            }
                        }
                        None => (false, true, None),
                    });

                if let Some((activate_now, all_complete, maybe_wave)) = next_ready {
                    if activate_now && let Some(cw) = maybe_wave {
                        let (wave_num, spawn_px) = if let Some(survival) =
                            self.survival_state.as_mut()
                        {
                            if !survival.has_active_spawn_point {
                                survival.active_spawn_point = survival.pick_spawn_point_for_wave(
                                    seed_i32,
                                    tick_i32,
                                    survival.wave_number,
                                );
                                survival.has_active_spawn_point = true;
                            }
                            let pt = survival.active_spawn_point;
                            (survival.wave_number + 1, pt)
                        } else {
                            return;
                        };

                        let mut all_records = Vec::new();
                        let mut summary_composed = ComposedWave::default();
                        for group in &cw.groups {
                            summary_composed.add_group(group.unit_type, group.count);
                            let mut recs = self.spawn_survival_wave_groups_inner(
                                wave_team,
                                wave_player,
                                wave_num,
                                &[*group],
                                spawn_px,
                                tick_i32,
                                events,
                            );
                            all_records.append(&mut recs);
                        }

                        let summary = cw
                            .display_text
                            .clone()
                            .unwrap_or_else(|| summary_composed.format_summary(&self.registry));

                        if let Some(survival) = self.survival_state.as_mut() {
                            if !survival.spawn_locked {
                                survival.active_spawn_point = survival.pick_spawn_point_for_wave(
                                    seed_i32,
                                    tick_i32,
                                    survival.wave_number,
                                );
                                survival.has_active_spawn_point = true;
                            }
                            if cw.lock_spawn {
                                survival.spawn_locked = true;
                            }
                            if cw.unlock_spawn {
                                survival.spawn_locked = false;
                            }
                            survival.wave_number += 1;
                            survival.banner_ticks = WAVE_BANNER_TICKS;
                            survival.last_wave_summary = Some(summary.clone());
                            survival.last_wave_spawns = all_records;
                        }

                        if !cw.groups.is_empty() || cw.display_text.is_some() {
                            events.notifications.push(SimNotification {
                                team: None,
                                title: format!("WAVE {wave_num}"),
                                message: summary,
                                severity: 2,
                            });
                        }
                    } else if all_complete
                        && !self.is_match_over()
                        && let Some(defender_team) =
                            self.survival_defender_teams(wave_team).first().copied()
                    {
                        self.winner_team = Some(defender_team);
                        self.match_over_tick = Some(self.tick);
                        events.notifications.push(SimNotification {
                            team: None,
                            title: String::from("SURVIVAL VICTORY"),
                            message: String::from("All hostile waves defeated!"),
                            severity: 1,
                        });
                    }
                }
            } else {
                let mut spawn_payload: Option<(i32, [f32; 2], ComposedWave, String)> = None;
                if let Some(survival) = self.survival_state.as_mut() {
                    survival.timer_ticks = approach_zero(survival.timer_ticks, 1.0_f32);
                    if survival.timer_ticks == 0.0_f32 {
                        survival.wave_number += 1;
                        survival.banner_ticks = WAVE_BANNER_TICKS;
                        let sp = survival.pick_spawn_point_for_wave(
                            seed_i32,
                            tick_i32,
                            survival.wave_number,
                        );
                        let composed = if survival.classic_waves {
                            survival.compose_classic_wave(&self.registry, true)
                        } else {
                            survival.compose_modern_wave(true)
                        };
                        let summary = composed.format_summary(&self.registry);
                        survival.last_wave_summary = Some(summary.clone());

                        let mut next_timer = BASE_INTER_WAVE_TICKS;
                        if !survival.classic_waves {
                            if survival.difficulty > 0 {
                                next_timer -= (survival.difficulty * 3 * 60) as f32;
                            } else {
                                next_timer -= (survival.difficulty * 9 * 60) as f32;
                            }
                        }
                        survival.timer_ticks = next_timer.max(1.0_f32);
                        spawn_payload = Some((survival.wave_number, sp, composed, summary));
                    }
                }

                if let Some((wave_num, spawn_px, composed, summary)) = spawn_payload {
                    let records = self.spawn_survival_wave_groups_inner(
                        wave_team,
                        wave_player,
                        wave_num,
                        &composed.groups,
                        spawn_px,
                        tick_i32,
                        events,
                    );
                    if let Some(survival) = self.survival_state.as_mut() {
                        survival.last_wave_spawns = records;
                    }
                    events.notifications.push(SimNotification {
                        team: None,
                        title: format!("WAVE {wave_num}"),
                        message: summary,
                        severity: if composed.is_boss { 3 } else { 2 },
                    });
                }
            }
        }

        // Autonomous survival wave attack pressure (periodic AttackMove cadence toward defenders).
        self.tick_survival_wave_ai(wave_team, seed_i32, tick_i32);
    }

    fn tick_survival_wave_ai(&mut self, wave_team: TeamId, seed_i32: i32, tick_i32: i32) {
        let should_issue_order = {
            let Some(survival) = self.survival_state.as_mut() else {
                return;
            };
            survival.ai_attack_timer = approach_zero(survival.ai_attack_timer, 1.0_f32);
            if survival.ai_attack_timer > 30.0_f32 {
                survival.ai_attack_timer = 30.0_f32;
            }
            if survival.ai_attack_timer == 0.0_f32 {
                survival.ai_attack_phase += 1;
                if survival.ai_attack_phase == 1 {
                    survival.ai_attack_timer = 30.0_f32;
                    false
                } else if survival.ai_attack_phase == 2 {
                    survival.ai_attack_timer = 30.0_f32;
                    survival.ai_attack_cycle = survival.ai_attack_cycle.wrapping_add(1);
                    true
                } else {
                    survival.ai_attack_phase = 0;
                    false
                }
            } else {
                false
            }
        };

        if !should_issue_order {
            return;
        }

        // Collect live hostile targets (defending Command Centers first, falling back to any live defender unit).
        let mut hq_targets: Vec<Vec2Fx> = Vec::new();
        let mut any_targets: Vec<Vec2Fx> = Vec::new();
        for unit in self.units.dense_slice() {
            if unit.team == wave_team
                || unit.team == NEUTRAL_TEAM
                || unit.owner == NEUTRAL_OWNER
                || unit.transported_by.is_some()
            {
                continue;
            }
            let profile = self.profile_for(unit.unit_type);
            if !unit.under_construction && profile.role == UnitRole::CommandCenter {
                hq_targets.push(unit.pos);
            }
            any_targets.push(unit.pos);
        }

        let target_pool = if hq_targets.is_empty() {
            &any_targets
        } else {
            &hq_targets
        };
        if target_pool.is_empty() {
            return;
        }

        let (wave_num, cycle) = self
            .survival_state
            .as_ref()
            .map_or((0, 0), |s| (s.wave_number, s.ai_attack_cycle));
        // P2SC-021: Pass exclusive upper bound `target_pool.len()` (not `len - 1`) to
        // `not_rand_int` so all defender HQs including the last index are reachable.
        let max_idx = i32::try_from(target_pool.len()).unwrap_or(1).max(1);
        let chosen_idx = usize::try_from(not_rand_int(
            seed_i32,
            tick_i32,
            0,
            max_idx,
            wave_num.wrapping_add(cycle),
        ))
        .unwrap_or(0)
        .min(target_pool.len().saturating_sub(1));
        let target_pos = target_pool[chosen_idx];

        let wave_unit_ids: Vec<UnitId> = self
            .units
            .dense_slice()
            .iter()
            .filter_map(|u| {
                if u.team != wave_team || u.transported_by.is_some() || u.under_construction {
                    return None;
                }
                let profile = self.profile_for(u.unit_type);
                if profile.is_structure {
                    return None;
                }
                // P2SC-021: Only issue orders to idle wave units so marching `AttackMove` units
                // never lose path progress every 61 ticks.
                matches!(u.order, UnitOrder::Idle).then_some(u.id)
            })
            .collect();

        for uid in wave_unit_ids {
            if let Some(u) = self.units.get_mut(uid) {
                u.reset_order_progress();
                u.order = UnitOrder::AttackMove {
                    order_id: None,
                    waypoints: crate::unit::WaypointQueue::single(target_pos),
                    waypoint_idx: 0,
                    formation_offset: Vec2Fx::ZERO,
                    leader: None,
                    policy: RoutePolicy::Direct,
                };
            }
        }
    }

    /// Evaluates survival defeat conditions on the scheduled victory cadence (`1000 ms`).
    #[expect(
        clippy::too_many_lines,
        reason = "tracks defending human/allied HQ survival loss semantics and emits defeat notifications"
    )]
    pub(crate) fn evaluate_survival_victory(
        &mut self,
        check_victory: bool,
        events: &mut TickEvents,
    ) {
        if !check_victory || self.is_match_over() {
            return;
        }
        let Some((wave_team, already_defeated)) = self
            .survival_state
            .as_ref()
            .map(|s| (s.wave_team, s.defeated))
        else {
            return;
        };
        if already_defeated {
            return;
        }

        // P2SC-053 / P3SC-002: Run neutral unit rescue on survival maps too, emitting capture events.
        self.rescue_nearby_neutral_units(events);

        // Track defending HQ / unit presence.
        // Honor local/coop survival loss semantics (`MAP-004`, `P2SC-022`): when human defender
        // seat(s) are present, track `ever_had_command_center` per-player in `OwnerHistory` so an
        // allied AI's HQ never triggers a false instant defeat for a human defender without an HQ.
        let human_defenders: Vec<PlayerId> = self
            .config
            .players
            .iter()
            .filter(|s| s.team != wave_team && s.control == PlayerControl::Human)
            .map(|s| s.id)
            .collect();
        let check_human_only = !human_defenders.is_empty();

        let mut any_defender_ever_had_units = false;
        let mut any_defender_ever_had_hq = false;
        if check_human_only {
            for &pid in &human_defenders {
                if let Some(hist) = self.owner_history.get(&pid) {
                    any_defender_ever_had_units = true;
                    if hist.ever_had_command_center {
                        any_defender_ever_had_hq = true;
                    }
                }
            }
        } else {
            for (team_idx, &had) in self.ever_had_units.iter().enumerate() {
                if team_idx == usize::from(wave_team.0) {
                    continue;
                }
                if had {
                    any_defender_ever_had_units = true;
                }
                if self
                    .ever_had_command_center
                    .get(team_idx)
                    .copied()
                    .unwrap_or(false)
                {
                    any_defender_ever_had_hq = true;
                }
            }
        }

        let mut defender_has_hq = false;
        let mut defender_has_any_unit = false;
        let mut hq_owners: Vec<(PlayerId, TeamId)> = Vec::new();
        for unit in self.units.dense_slice() {
            if unit.team == wave_team || unit.team == NEUTRAL_TEAM || unit.owner == NEUTRAL_OWNER {
                continue;
            }
            if check_human_only && !human_defenders.contains(&unit.owner) {
                continue;
            }
            if !unit.under_construction {
                any_defender_ever_had_units = true;
                defender_has_any_unit = true;
                let profile = self.profile_for(unit.unit_type);
                if profile.role == UnitRole::CommandCenter {
                    defender_has_hq = true;
                    any_defender_ever_had_hq = true;
                    hq_owners.push((unit.owner, unit.team));
                }
            }
        }
        for (owner, team) in hq_owners {
            if let Some(ever_hq) = self.ever_had_command_center.get_mut(usize::from(team.0)) {
                *ever_hq = true;
            }
            self.owner_history
                .entry(owner)
                .or_default()
                .ever_had_command_center = true;
        }

        if !any_defender_ever_had_units {
            return;
        }

        let lost = if any_defender_ever_had_hq {
            !defender_has_hq
        } else {
            !defender_has_any_unit
        };

        if lost {
            let wave_num = if let Some(survival) = self.survival_state.as_mut() {
                survival.defeated = true;
                survival.wave_number
            } else {
                0
            };
            self.winner_team = Some(wave_team);
            self.match_over_tick = Some(self.tick);
            events.notifications.push(SimNotification {
                team: None,
                title: String::from("DEFEAT"),
                message: format!("Defeat - Wave {wave_num}"),
                severity: 3,
            });
        }
    }

    fn survival_defender_teams(&self, wave_team: TeamId) -> Vec<TeamId> {
        let mut teams = Vec::new();
        for slot in &self.config.players {
            if slot.team != wave_team
                && slot.control != PlayerControl::Observer
                && !teams.contains(&slot.team)
            {
                teams.push(slot.team);
            }
        }
        if teams.is_empty() && wave_team != TeamId(0) {
            teams.push(TeamId(0));
        }
        teams
    }
}
