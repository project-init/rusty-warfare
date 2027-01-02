//! Deterministic Campaign, Challenge, and Survival scenario trigger runtime (`MAP-002`, `MAP-003`, `MAP-004`).
//!
//! Executes typed [`crate::map::ScenarioTriggerDef`] graphs on the deterministic `250 ms`
//! trigger cadence and `1000 ms` victory cadence, handles tick-0 setup actions (`rotate`,
//! `fall`, `set_team`, `ai_allow_full_use`, `disable_unit_ai`), performs initial `70 px`
//! carrier cargo boarding, manages neutral unit rescue capture, and hashes all runtime
//! scenario state into [`crate::SimWorld::checksums`].

use std::collections::{BTreeMap, BTreeSet};

use rw_types::{Fixed, PlayerId, RoutePolicy, TeamId, TilePos, UnitId, Vec2Fx};
use serde::{Deserialize, Serialize};

use crate::events::{SimNotification, TickEvents};
use crate::map::{
    MapScenario, ScenarioSetupAction, ScenarioTriggerDef, ScenarioTriggerKind, TriggerSpawnSpec,
    UnitDetectFilter, fixed_from_f32,
};
use crate::specs::UnitRole;
use crate::unit::UnitOrder;
use crate::world::{NEUTRAL_OWNER, NEUTRAL_TEAM, SimWorld};

/// Initial carrier auto-boarding search radius squared (`70 px` at `20 px/tile` = `3.5` tiles, `3.5^2 = 12.25`).
const INITIAL_CARGO_RADIUS_SQ_RAW: u128 =
    ((7_u128 * (Fixed::SCALE as u128)) / 2) * ((7_u128 * (Fixed::SCALE as u128)) / 2);

/// Neutral unit rescue capture radius squared (`170 px` at `20 px/tile` = `8.5` tiles, `8.5^2 = 72.25`).
const NEUTRAL_RESCUE_RADIUS_SQ_RAW: u128 =
    ((17_u128 * (Fixed::SCALE as u128)) / 2) * ((17_u128 * (Fixed::SCALE as u128)) / 2);

/// Canonical 6-tier AI difficulty level for scenario `lockAiDifficulty`
/// (`-2..=3`) and passive income multipliers (`40%..=370%`), usable from `rw-sim` and front ends
/// without creating a cyclic dependency on `rw-ai`.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum ScenarioAiDifficulty {
    /// Level `-2`: `40%` passive income (`AI_INCOME_PCT_VERY_EASY`).
    VeryEasy,
    /// Level `-1`: `70%` passive income (`AI_INCOME_PCT_EASY`).
    Easy,
    /// Level `0`: `100%` passive income (`AI_INCOME_PCT_MEDIUM`).
    #[default]
    Medium,
    /// Level `1`: `140%` passive income (`AI_INCOME_PCT_HARD`).
    Hard,
    /// Level `2`: `180%` passive income (`AI_INCOME_PCT_VERY_HARD`).
    VeryHard,
    /// Level `3`: `370%` passive income (`AI_INCOME_PCT_IMPOSSIBLE`).
    Impossible,
}

impl ScenarioAiDifficulty {
    /// Maps a TMX `lockAiDifficulty` integer (`..=-2` -> `VeryEasy`, `-1` -> `Easy`,
    /// `0` -> `Medium`, `1` -> `Hard`, `2` -> `VeryHard`, `3..` -> `Impossible`) to its tier.
    #[must_use]
    pub const fn from_lock_level(raw: i32) -> Self {
        match raw {
            ..=-2 => Self::VeryEasy,
            -1 => Self::Easy,
            0 => Self::Medium,
            1 => Self::Hard,
            2 => Self::VeryHard,
            3.. => Self::Impossible,
        }
    }

    /// Returns the canonical TMX `lockAiDifficulty` integer level (`-2..=3`).
    #[must_use]
    pub const fn to_lock_level(self) -> i32 {
        match self {
            Self::VeryEasy => -2,
            Self::Easy => -1,
            Self::Medium => 0,
            Self::Hard => 1,
            Self::VeryHard => 2,
            Self::Impossible => 3,
        }
    }

    /// Returns the passive income multiplier percentage (`40..=370`) for this tier.
    #[must_use]
    pub const fn income_multiplier_pct(self) -> u16 {
        match self {
            Self::VeryEasy => rw_types::AI_INCOME_PCT_VERY_EASY,
            Self::Easy => rw_types::AI_INCOME_PCT_EASY,
            Self::Medium => rw_types::AI_INCOME_PCT_MEDIUM,
            Self::Hard => rw_types::AI_INCOME_PCT_HARD,
            Self::VeryHard => rw_types::AI_INCOME_PCT_VERY_HARD,
            Self::Impossible => rw_types::AI_INCOME_PCT_IMPOSSIBLE,
        }
    }
}

/// Resolved non-human AI actor derived from playable seats, map-authored unit owners,
/// `team_info` metadata, `setup_actions` (`set_team`), triggers, and survival wave seats.
#[expect(
    clippy::struct_excessive_bools,
    reason = "distinct scenario actor metadata flags (authored, disabledAI, basicAI, survival wave controller)"
)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResolvedScenarioActor {
    /// Authoritative player wallet/owner ID (preserves sparse map IDs such as 0, 1, 2, 4).
    pub player: PlayerId,
    /// Resolved alliance team ID (honoring `team_info.allyGroup` and single-player seat 3 default).
    pub team: TeamId,
    /// `true` when this actor originates from map-authored forces, `team_info`, or setup actions.
    pub is_authored: bool,
    /// `true` when `team_info.disabledAI` disables strategic AI for this actor.
    pub ai_disabled: bool,
    /// `true` when `team_info.basicAI` restricts this actor to basic AI behavior.
    pub basic_ai: bool,
    /// Locked AI difficulty tier from `team_info.lockAiDifficulty`, if any.
    pub locked_ai_difficulty: Option<ScenarioAiDifficulty>,
    /// Raw `team_info.lockAiDifficulty` integer from map metadata, if any.
    pub locked_ai_difficulty_raw: Option<i32>,
    /// `true` when this seat is the dedicated Survival wave controller (driven by `SurvivalState`,
    /// not a generic skirmish AI commander).
    pub is_wave_controller: bool,
}

/// Active floating map text label driven by a `mapText` trigger.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ActiveMapText {
    /// Unique trigger ID owning this label.
    pub trigger_id: String,
    /// Displayed text string.
    pub text: String,
    /// World X coordinate (raw `Fixed` bits).
    pub pos_x_raw: i32,
    /// World Y coordinate (raw `Fixed` bits).
    pub pos_y_raw: i32,
    /// Optional style tag (e.g. `"arrow"`).
    pub style: Option<String>,
    /// Horizontal pixel offset from trigger center (`textOffsetX`, raw `f32` bits; `P3SC-009`).
    pub offset_x_bits: u32,
    /// Vertical pixel offset from trigger center (`textOffsetY`, raw `f32` bits; `P3SC-009`).
    pub offset_y_bits: u32,
    /// Optional authored text color string (`textColor`, e.g. `"#DDdbdbdb"`; `P3SC-009`).
    pub text_color: Option<String>,
}

/// Recorded scenario minimap ping emitted by `showOnMap=true` triggers or flare spawns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScenarioMapPing {
    /// World-space position of the alert ping.
    pub pos: Vec2Fx,
    /// Simulation time in milliseconds when emitted.
    pub sim_time_ms: i32,
    /// Owning trigger ID.
    pub trigger_id: String,
}

/// Mutable per-trigger runtime execution state.
#[expect(
    clippy::struct_excessive_bools,
    reason = "trigger state machine tracks distinct active, activated_once, deactivated, delay_fired, and pending_exec latches"
)]
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct TriggerInstanceState {
    /// Whether the trigger is currently active.
    pub active: bool,
    /// Whether the trigger has activated at least once.
    pub activated_once: bool,
    /// Whether the trigger has been permanently or temporarily deactivated.
    pub deactivated: bool,
    /// Whether the initial `delay` timer has elapsed.
    pub delay_fired: bool,
    /// Pending execution latch consumed on the current evaluation step.
    pub pending_exec: bool,
    /// Timestamp (`sim_clock_ms`) of the most recent activation.
    pub last_activated_ms: i32,
    /// Timestamp (`sim_clock_ms`) when warmup started (`-1` if not warming up).
    pub warmup_start_ms: i32,
    /// Total number of times this trigger has executed.
    pub exec_count: u32,
}

/// Complete deterministic runtime state for scripted Campaign, Challenge, and Survival scenarios.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ScenarioRuntime {
    /// Runtime state aligned 1:1 with `map.scenario.triggers`.
    pub trigger_states: Vec<TriggerInstanceState>,
    /// Resolved `activatedBy` + inverse `activateIds` dependency indices per trigger.
    pub activate_deps: Vec<Vec<usize>>,
    /// Resolved `deactivatedBy` dependency indices per trigger.
    pub deactivate_deps: Vec<Vec<usize>>,
    /// Last `sim_clock_ms` when the `250 ms` trigger evaluation ran.
    pub last_eval_ms: i32,
    /// Whether tick-0 setup actions and initial cargo loading have already run.
    pub initialized_tick0: bool,
    /// Per-seat source index -> `(PlayerId, TeamId)` mapping honoring `team_info.allyGroup`.
    pub seat_to_player: BTreeMap<u8, (PlayerId, TeamId)>,
    /// Players with AI disabled via `team_info.disabledAI`.
    pub disabled_ai_players: BTreeSet<PlayerId>,
    /// Players restricted to basic AI via `team_info.basicAI` (`P2SC-003`).
    pub basic_ai_players: BTreeSet<PlayerId>,
    /// Players with AI difficulty locked via `team_info.lockAiDifficulty`.
    pub locked_ai_difficulties: BTreeMap<PlayerId, i32>,
    /// Unit IDs granted full AI control via `ai_allow_full_use`.
    pub ai_full_use_units: BTreeSet<UnitId>,
    /// Unit IDs with AI disabled via `disable_unit_ai`.
    pub ai_disabled_units: BTreeSet<UnitId>,
    /// Per-team custom scenario tags mutated by `teamTags` and queried by `teamTagDetect`.
    pub team_tags: BTreeMap<u8, BTreeSet<String>>,
    /// Active floating map text labels from `mapText` triggers.
    pub active_map_texts: Vec<ActiveMapText>,
    /// Ordered log of triggered `globalMessage` texts for HUD & regression verification.
    pub triggered_messages: Vec<String>,
    /// Emitted minimap ping locations from `showOnMap` triggers / flares.
    pub map_pings: Vec<ScenarioMapPing>,
    /// Pending camera pan target requested by `camera_start` or `moveCamera` (world units).
    pub camera_target: Option<Vec2Fx>,
    /// Monotonic counter incremented each time `camera_target` changes (`P2SC-003`).
    pub camera_target_seq: u64,
    /// Primary defending player seat (`0` by default) for single-player / campaign victory checks.
    pub primary_player: PlayerId,
    /// Primary defending team ID.
    pub primary_team: TeamId,
    /// Optional explicit scenario win/loss verdict (`Some(true)` = primary team won, `Some(false)` = lost).
    pub scripted_outcome: Option<bool>,
}

impl ScenarioRuntime {
    /// Builds a fresh deterministic [`ScenarioRuntime`] from a parsed [`MapScenario`].
    #[must_use]
    pub fn from_scenario(
        scenario: &MapScenario,
        seat_to_player: BTreeMap<u8, (PlayerId, TeamId)>,
        primary_player: PlayerId,
        primary_team: TeamId,
    ) -> Self {
        let count = scenario.triggers.len();
        let mut trigger_states = Vec::with_capacity(count);
        for _ in 0..count {
            trigger_states.push(TriggerInstanceState {
                warmup_start_ms: -1,
                ..TriggerInstanceState::default()
            });
        }

        let mut activate_deps: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut deactivate_deps: Vec<Vec<usize>> = vec![Vec::new(); count];

        let find_idx = |target: &str| -> Option<usize> {
            let trimmed = target.trim();
            scenario
                .triggers
                .iter()
                .position(|t| t.id.eq_ignore_ascii_case(trimmed))
                .or_else(|| {
                    scenario
                        .triggers
                        .iter()
                        .position(|t| t.unique_id.eq_ignore_ascii_case(trimmed))
                })
        };

        for (idx, trig) in scenario.triggers.iter().enumerate() {
            for target in &trig.also_activate {
                if let Some(target_idx) = find_idx(target)
                    && !activate_deps[target_idx].contains(&idx)
                {
                    activate_deps[target_idx].push(idx);
                }
            }
            for src in &trig.activated_by {
                if let Some(src_idx) = find_idx(src)
                    && !activate_deps[idx].contains(&src_idx)
                {
                    activate_deps[idx].push(src_idx);
                }
            }
            for src in &trig.deactivated_by {
                if let Some(src_idx) = find_idx(src)
                    && !deactivate_deps[idx].contains(&src_idx)
                {
                    deactivate_deps[idx].push(src_idx);
                }
            }
        }

        let mut disabled_ai_players = BTreeSet::new();
        let mut basic_ai_players = BTreeSet::new();
        let mut locked_ai_difficulties = BTreeMap::new();
        for ti in &scenario.team_info {
            let pid = seat_to_player
                .get(&ti.team)
                .map_or(PlayerId(ti.team), |&(p, _)| p);
            if ti.disabled_ai {
                disabled_ai_players.insert(pid);
            }
            if ti.basic_ai {
                basic_ai_players.insert(pid);
            }
            if let Some(diff) = ti.lock_ai_difficulty {
                locked_ai_difficulties.insert(pid, diff);
            }
        }

        let camera_target = scenario.camera_start.map(|[x_px, y_px]| {
            Vec2Fx::new(fixed_from_f32(x_px / 20.0), fixed_from_f32(y_px / 20.0))
        });
        let camera_target_seq = u64::from(camera_target.is_some());

        Self {
            trigger_states,
            activate_deps,
            deactivate_deps,
            last_eval_ms: -1000,
            initialized_tick0: false,
            seat_to_player,
            disabled_ai_players,
            basic_ai_players,
            locked_ai_difficulties,
            ai_full_use_units: BTreeSet::new(),
            ai_disabled_units: BTreeSet::new(),
            team_tags: BTreeMap::new(),
            active_map_texts: Vec::new(),
            triggered_messages: Vec::new(),
            map_pings: Vec::new(),
            camera_target,
            camera_target_seq,
            primary_player,
            primary_team,
            scripted_outcome: None,
        }
    }

    /// Returns `(completed_objectives, total_objectives)` for the scenario.
    #[must_use]
    pub fn objective_progress(&self, scenario: &MapScenario) -> (usize, usize) {
        let mut total = 0_usize;
        let mut completed = 0_usize;
        for (idx, trig) in scenario.triggers.iter().enumerate() {
            if matches!(trig.kind, ScenarioTriggerKind::Objective { .. }) {
                total = total.saturating_add(1);
                if self.trigger_states.get(idx).is_some_and(|st| st.active) {
                    completed = completed.saturating_add(1);
                }
            }
        }
        (completed, total)
    }

    /// Deterministically hashes all runtime trigger and scenario state directly into `hasher`
    /// without heap allocation or fallible serialization (`P2SC-045`).
    #[expect(
        clippy::too_many_lines,
        reason = "canonically hashes every ScenarioRuntime field into BLAKE3 without intermediate serialization"
    )]
    pub fn hash_into(&self, hasher: &mut blake3::Hasher) {
        let hash_str = |h: &mut blake3::Hasher, s: &str| {
            h.update(&u32::try_from(s.len()).unwrap_or(u32::MAX).to_le_bytes());
            h.update(s.as_bytes());
        };
        hasher.update(b"rw-scenario-runtime-v2");
        hasher.update(&self.last_eval_ms.to_le_bytes());
        hasher.update(&[
            u8::from(self.initialized_tick0),
            self.primary_player.0,
            self.primary_team.0,
            self.scripted_outcome.map_or(2, u8::from),
        ]);
        hasher.update(&self.camera_target_seq.to_le_bytes());
        match self.camera_target {
            Some(c) => {
                hasher.update(&[1]);
                hasher.update(&c.x.to_raw().to_le_bytes());
                hasher.update(&c.y.to_raw().to_le_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        hasher.update(
            &u32::try_from(self.trigger_states.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for st in &self.trigger_states {
            hasher.update(&[
                u8::from(st.active),
                u8::from(st.activated_once),
                u8::from(st.deactivated),
                u8::from(st.delay_fired),
                u8::from(st.pending_exec),
            ]);
            hasher.update(&st.last_activated_ms.to_le_bytes());
            hasher.update(&st.warmup_start_ms.to_le_bytes());
            hasher.update(&st.exec_count.to_le_bytes());
        }
        hasher.update(
            &u32::try_from(self.disabled_ai_players.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for &p in &self.disabled_ai_players {
            hasher.update(&[p.0]);
        }
        hasher.update(
            &u32::try_from(self.basic_ai_players.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for &p in &self.basic_ai_players {
            hasher.update(&[p.0]);
        }
        hasher.update(
            &u32::try_from(self.locked_ai_difficulties.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for (&p, &diff) in &self.locked_ai_difficulties {
            hasher.update(&[p.0]);
            hasher.update(&diff.to_le_bytes());
        }
        hasher.update(
            &u32::try_from(self.ai_full_use_units.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for &u in &self.ai_full_use_units {
            hasher.update(&u.index.to_le_bytes());
            hasher.update(&u.generation.to_le_bytes());
        }
        hasher.update(
            &u32::try_from(self.ai_disabled_units.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for &u in &self.ai_disabled_units {
            hasher.update(&u.index.to_le_bytes());
            hasher.update(&u.generation.to_le_bytes());
        }
        hasher.update(
            &u32::try_from(self.team_tags.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for (&seat, tags) in &self.team_tags {
            hasher.update(&[seat]);
            hasher.update(&u32::try_from(tags.len()).unwrap_or(u32::MAX).to_le_bytes());
            for tag in tags {
                hash_str(hasher, tag);
            }
        }
        hasher.update(
            &u32::try_from(self.active_map_texts.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for mt in &self.active_map_texts {
            hash_str(hasher, &mt.trigger_id);
            hash_str(hasher, &mt.text);
            hasher.update(&mt.pos_x_raw.to_le_bytes());
            hasher.update(&mt.pos_y_raw.to_le_bytes());
            match &mt.style {
                Some(s) => {
                    hasher.update(&[1]);
                    hash_str(hasher, s);
                }
                None => {
                    hasher.update(&[0]);
                }
            }
            hasher.update(&mt.offset_x_bits.to_le_bytes());
            hasher.update(&mt.offset_y_bits.to_le_bytes());
            match &mt.text_color {
                Some(c) => {
                    hasher.update(&[1]);
                    hash_str(hasher, c);
                }
                None => {
                    hasher.update(&[0]);
                }
            }
        }
        hasher.update(
            &u32::try_from(self.triggered_messages.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for msg in &self.triggered_messages {
            hash_str(hasher, msg);
        }
        hasher.update(
            &u32::try_from(self.map_pings.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        for ping in &self.map_pings {
            hasher.update(&ping.pos.x.to_raw().to_le_bytes());
            hasher.update(&ping.pos.y.to_raw().to_le_bytes());
            hasher.update(&ping.sim_time_ms.to_le_bytes());
            hash_str(hasher, &ping.trigger_id);
        }
    }
}

/// Splits a string on top-level commas while respecting nested parentheses (`P2SC-018`).
fn split_top_level_commas(raw: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0_u32;
    let mut start = 0_usize;
    for (idx, ch) in raw.char_indices() {
        match ch {
            '(' => depth = depth.saturating_add(1),
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(&raw[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= raw.len() {
        parts.push(&raw[start..]);
    }
    parts
}

fn is_scenario_flare_marker(slug: &str) -> bool {
    matches!(
        slug.trim().to_ascii_lowercase().as_str(),
        "flare"
            | "flare_5s"
            | "flare_10s"
            | "flare_20s"
            | "flare_30s"
            | "flare_60s"
            | "flare_red"
            | "flare_blue"
            | "flare_green"
            | "flare_yellow"
    )
}

/// Parses a `spawnUnits` property string such as `"amphibiousJet*2(falling=true, offsetX=40), flare_10s"`
/// into strongly-typed [`TriggerSpawnSpec`] entries using paren-depth-aware splitting (`P2SC-018`).
#[must_use]
pub fn parse_spawn_units_spec(raw: &str) -> Vec<TriggerSpawnSpec> {
    let mut out = Vec::new();
    for part in split_top_level_commas(raw) {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let (head, params) = match token.split_once('(') {
            Some((before, after)) => (before.trim(), after.trim_end_matches(')').trim()),
            None => (token, ""),
        };
        let mut spec = TriggerSpawnSpec {
            unit_type: String::new(),
            count: 1,
            ..TriggerSpawnSpec::default()
        };
        for kv in params.split([',', ';']) {
            let entry = kv.trim();
            if entry.is_empty() {
                continue;
            }
            let Some((k, v)) = entry.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            let parse_bool = |s: &str| s.eq_ignore_ascii_case("true") || s == "1";
            match key.as_str() {
                "falling" => spec.falling = parse_bool(val),
                "neutralteam" => spec.neutral_team = parse_bool(val),
                "offsetx" => {
                    if let Ok(f) = val.parse::<f32>()
                        && f.is_finite()
                    {
                        spec.offset_x_px_bits = f.to_bits();
                    }
                }
                "offsety" => {
                    if let Ok(f) = val.parse::<f32>()
                        && f.is_finite()
                    {
                        spec.offset_y_px_bits = f.to_bits();
                    }
                }
                "offsetheight" => {
                    if let Ok(f) = val.parse::<f32>()
                        && f.is_finite()
                    {
                        spec.offset_height_px_bits = f.to_bits();
                    }
                }
                "offsetrandomxy" => {
                    if let Ok(f) = val.parse::<f32>()
                        && f.is_finite()
                    {
                        spec.offset_random_xy_px_bits = f.to_bits();
                    }
                }
                "offsetdir" => {
                    if let Ok(f) = val.parse::<f32>()
                        && f.is_finite()
                    {
                        spec.offset_dir_deg_bits = Some(f.to_bits());
                    }
                }
                "spawnchance" => {
                    if let Ok(f) = val.parse::<f32>()
                        && f.is_finite()
                    {
                        spec.spawn_chance_bits = Some(f.to_bits());
                    }
                }
                "techlevel" => {
                    if let Ok(tl) = val.parse::<u8>() {
                        spec.tech_level = Some(tl);
                    }
                }
                "gridalign" => spec.grid_align = parse_bool(val),
                "alwaystartdiratzero" | "alwaysstartdiratzero" => {
                    spec.always_start_dir_at_zero = parse_bool(val);
                }
                _ => {}
            }
        }
        let (name_raw, count) = match head.split_once('*') {
            Some((n, c)) => (n.trim(), c.trim().parse::<u16>().unwrap_or(1).max(1)),
            None => (head, 1),
        };
        if !name_raw.is_empty() {
            spec.unit_type = crate::tmx::canonicalize_unit_marker_slug(name_raw);
            spec.count = count;
            out.push(spec);
        }
    }
    out
}

/// Parses TMX trigger time strings (`"13000"`, `"5s"`, `"500ms"`, `"1.5s"`) into milliseconds.
#[must_use]
pub fn parse_trigger_time_ms(raw: &str) -> Option<i32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (num_str, mult) = if let Some(s) = trimmed.strip_suffix("ms") {
        (s.trim(), 1.0_f64)
    } else if let Some(s) = trimmed.strip_suffix('s') {
        (s.trim(), 1000.0_f64)
    } else {
        (trimmed, 1.0_f64)
    };
    let val = num_str.parse::<f64>().ok()?;
    if !val.is_finite() {
        return None;
    }
    let ms = (val * mult).clamp(f64::from(i32::MIN), f64::from(i32::MAX));
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped strictly into [i32::MIN, i32::MAX]"
    )]
    Some(ms as i32)
}

impl SimWorld {
    /// Returns the active [`ScenarioRuntime`] state, if this match runs on a scenario map.
    #[must_use]
    pub fn scenario_runtime(&self) -> Option<&ScenarioRuntime> {
        self.scenario_runtime.as_deref()
    }

    /// Returns `true` if the active scenario disables AI control for `player` (`P2SC-003`).
    #[must_use]
    pub fn scenario_ai_disabled_for(&self, player: PlayerId) -> bool {
        self.scenario_runtime
            .as_ref()
            .is_some_and(|rt| rt.disabled_ai_players.contains(&player))
    }

    /// Returns `true` if the active scenario restricts `player` to basic AI (`P2SC-003`).
    #[must_use]
    pub fn scenario_basic_ai_for(&self, player: PlayerId) -> bool {
        self.scenario_runtime
            .as_ref()
            .is_some_and(|rt| rt.basic_ai_players.contains(&player))
    }

    /// Returns any scenario-locked AI difficulty level for `player` (`P2SC-003`).
    #[must_use]
    pub fn scenario_locked_ai_difficulty(&self, player: PlayerId) -> Option<i32> {
        self.scenario_runtime
            .as_ref()
            .and_then(|rt| rt.locked_ai_difficulties.get(&player).copied())
    }

    /// Returns `true` if unit-level AI is disabled for `unit` by a scenario setup zone (`P2SC-003`).
    #[must_use]
    pub fn scenario_unit_ai_disabled(&self, unit: UnitId) -> bool {
        self.scenario_runtime
            .as_ref()
            .is_some_and(|rt| rt.ai_disabled_units.contains(&unit))
    }

    /// Returns `true` if `unit` was granted full AI tactical use via `ai_allow_full_use` (`P2SC-003`).
    #[must_use]
    pub fn scenario_unit_ai_full_use(&self, unit: UnitId) -> bool {
        self.scenario_runtime
            .as_ref()
            .is_some_and(|rt| rt.ai_full_use_units.contains(&unit))
    }

    /// Returns active floating map-text annotations for scenario HUD/renderer consumption (`P2SC-003`).
    #[must_use]
    pub fn scenario_active_map_texts(&self) -> &[ActiveMapText] {
        self.scenario_runtime
            .as_ref()
            .map_or(&[], |rt| rt.active_map_texts.as_slice())
    }

    /// Returns `(camera_target, monotonic_seq)` requested by `camera_start` or `moveCamera` (`P2SC-003`).
    #[must_use]
    pub fn scenario_camera_target(&self) -> Option<(Vec2Fx, u64)> {
        self.scenario_runtime
            .as_ref()
            .and_then(|rt| rt.camera_target.map(|pt| (pt, rt.camera_target_seq)))
    }

    /// Returns ordered `globalMessage` texts triggered by the scenario so far (`P2SC-003`).
    #[must_use]
    pub fn scenario_triggered_messages(&self) -> &[String] {
        self.scenario_runtime
            .as_ref()
            .map_or(&[], |rt| rt.triggered_messages.as_slice())
    }

    /// Resolves all non-human AI actors across configured lobby AI slots, map-authored unit
    /// owners, `team_info`, `setup_actions` (`set_team`), `unitAdd` triggers, live units, and
    /// survival wave seats.
    ///
    /// Preserves sparse player IDs (e.g., `1, 2, 4` on `1v3 Island`) and resolved alliances
    /// (e.g., allied AI seat `3` on `TeamId(0)` in Mission 10), while flagging `disabledAI`,
    /// `basicAI`, `lockAiDifficulty`, and dedicated Survival wave controllers so desktop and
    /// headless front ends attach identical AI commanders.
    #[must_use]
    pub fn resolved_ai_actors(&self) -> Vec<ResolvedScenarioActor> {
        let mut human_or_observer = BTreeSet::new();
        let mut configured_ai = BTreeSet::new();
        for slot in &self.config.players {
            match slot.control {
                rw_types::PlayerControl::Human | rw_types::PlayerControl::Observer => {
                    human_or_observer.insert(slot.id);
                }
                rw_types::PlayerControl::Ai | rw_types::PlayerControl::DeterministicAi => {
                    configured_ai.insert(slot.id);
                }
            }
        }

        let mut authored_owners = BTreeSet::new();
        if let Some(sc) = self.map.scenario.as_ref()
            && sc.is_non_skirmish_scenario()
        {
            let has_meta =
                self.map.authored_unit_meta.len() == self.map.authored_starting_units.len();
            for (idx, au) in self.map.authored_starting_units.iter().enumerate() {
                if has_meta && self.map.authored_unit_meta[idx].neutral {
                    continue;
                }
                let (pid, tid) = self.resolve_scenario_seat(i16::from(au.slot));
                if pid != NEUTRAL_OWNER && tid != NEUTRAL_TEAM && !human_or_observer.contains(&pid)
                {
                    authored_owners.insert(pid);
                }
            }
            for ti in &sc.team_info {
                let (pid, tid) = self.resolve_scenario_seat(i16::from(ti.team));
                if pid != NEUTRAL_OWNER && tid != NEUTRAL_TEAM && !human_or_observer.contains(&pid)
                {
                    authored_owners.insert(pid);
                }
            }
            for action in &sc.setup_actions {
                if let ScenarioSetupAction::SetTeam { team, .. } = action
                    && *team >= 0
                {
                    let (pid, tid) = self.resolve_scenario_seat(*team);
                    if pid != NEUTRAL_OWNER
                        && tid != NEUTRAL_TEAM
                        && !human_or_observer.contains(&pid)
                    {
                        authored_owners.insert(pid);
                    }
                }
            }
            for trig in &sc.triggers {
                if matches!(trig.kind, ScenarioTriggerKind::UnitAdd { .. })
                    && let Some(t) = trig.team
                    && t >= 0
                {
                    let (pid, tid) = self.resolve_scenario_seat(t);
                    if pid != NEUTRAL_OWNER
                        && tid != NEUTRAL_TEAM
                        && !human_or_observer.contains(&pid)
                    {
                        authored_owners.insert(pid);
                    }
                }
            }
            for u in self.units.dense_slice() {
                if u.owner != NEUTRAL_OWNER
                    && u.team != NEUTRAL_TEAM
                    && !human_or_observer.contains(&u.owner)
                {
                    authored_owners.insert(u.owner);
                }
            }
        }

        let wave_player = self.survival_state.as_ref().map(|s| s.wave_player);
        let mut all_candidates = BTreeSet::new();
        all_candidates.extend(configured_ai.iter().copied());
        all_candidates.extend(authored_owners.iter().copied());
        if let Some(wp) = wave_player
            && wp != NEUTRAL_OWNER
            && !human_or_observer.contains(&wp)
        {
            all_candidates.insert(wp);
        }

        let mut out = Vec::with_capacity(all_candidates.len());
        for pid in all_candidates {
            let team = self.team_for_player(pid);
            let locked_raw = self.scenario_locked_ai_difficulty(pid);
            out.push(ResolvedScenarioActor {
                player: pid,
                team,
                is_authored: authored_owners.contains(&pid),
                ai_disabled: self.scenario_ai_disabled_for(pid),
                basic_ai: self.scenario_basic_ai_for(pid),
                locked_ai_difficulty: locked_raw.map(ScenarioAiDifficulty::from_lock_level),
                locked_ai_difficulty_raw: locked_raw,
                is_wave_controller: wave_player == Some(pid),
            });
        }
        out
    }

    /// Returns only the [`ResolvedScenarioActor`]s that should receive a live strategic AI
    /// commander (excluding `disabledAI` actors and dedicated Survival wave controllers).
    #[must_use]
    pub fn active_ai_actors(&self) -> Vec<ResolvedScenarioActor> {
        self.resolved_ai_actors()
            .into_iter()
            .filter(|a| !a.ai_disabled && !a.is_wave_controller)
            .collect()
    }

    /// Resolves requested `(PlayerId, ScenarioAiDifficulty)` tiers against map-authored
    /// `team_info.lockAiDifficulty` overrides, applies authoritative passive income multipliers
    /// (`40%..=370%`) to all resolved non-human, non-observer players (and any locked scenario
    /// actors omitted from `requested`), and returns the authoritative pairs.
    pub fn resolve_and_apply_locked_ai_difficulties(
        &mut self,
        requested: &[(PlayerId, ScenarioAiDifficulty)],
    ) -> Vec<(PlayerId, ScenarioAiDifficulty)> {
        let mut resolved = Vec::with_capacity(requested.len());
        for &(player, req_diff) in requested {
            let effective = if self.is_player_human_or_observer(player) {
                req_diff
            } else if let Some(raw_lock) = self.scenario_locked_ai_difficulty(player) {
                ScenarioAiDifficulty::from_lock_level(raw_lock)
            } else {
                req_diff
            };
            if !self.is_player_human_or_observer(player) {
                self.config
                    .player_income_multiplier_pct
                    .insert(player.0, effective.income_multiplier_pct());
            }
            resolved.push((player, effective));
        }
        if let Some(rt) = &self.scenario_runtime {
            let locked: Vec<(PlayerId, i32)> = rt
                .locked_ai_difficulties
                .iter()
                .map(|(&p, &d)| (p, d))
                .collect();
            for (pid, raw_lock) in locked {
                if !self.is_player_human_or_observer(pid) {
                    let mult =
                        ScenarioAiDifficulty::from_lock_level(raw_lock).income_multiplier_pct();
                    self.config.player_income_multiplier_pct.insert(pid.0, mult);
                }
            }
        }
        resolved
    }

    /// Applies map-authored per-unit metadata (`rotation_deg`, `random_rotate`,
    /// `initial_submerged`, `initial_deployed`, `initial_landed`) to live units bound to their
    /// authored map placements.
    ///
    /// Shared identically by both direct [`Self::spawn_match_starting_units`] and recorded/planned
    /// `SandboxSpawnUnit` tick-0 command batches, always running before area setup actions and
    /// initial carrier cargo boarding.
    #[expect(
        clippy::too_many_lines,
        reason = "binds each authored placement and applies heading, submerge, deploy, and landed overrides atomically"
    )]
    pub(crate) fn apply_authored_unit_metadata(&mut self) {
        if self.map.authored_unit_meta.len() != self.map.authored_starting_units.len()
            || self.map.authored_unit_meta.is_empty()
            || !self
                .map
                .scenario
                .as_ref()
                .is_some_and(MapScenario::is_non_skirmish_scenario)
        {
            return;
        }
        let mut ordered: Vec<usize> = (0..self.map.authored_starting_units.len()).collect();
        ordered.sort_by_key(|&i| {
            (
                self.map.authored_unit_meta[i].source_order,
                self.map.authored_starting_units[i].tile.y,
                self.map.authored_starting_units[i].tile.x,
                i,
            )
        });

        let mut bound_units: BTreeSet<UnitId> = BTreeSet::new();
        for orig_idx in ordered {
            let meta = self.map.authored_unit_meta[orig_idx];
            let au = &self.map.authored_starting_units[orig_idx];
            let Ok(utype) = self.starting_type(&au.unit_type) else {
                continue;
            };
            let is_struct = self.profile_for(utype).is_structure;
            let raw_pos = if let Some(exact) = meta.exact_pos {
                exact
            } else if is_struct {
                self.structure_position(utype, au.tile)
            } else {
                self.map.tile_to_world_center(au.tile)
            };
            let expected_pos = self.map.clamp_world_pos(raw_pos);
            let is_deposit = matches!(
                self.unit_behavior(utype),
                rw_types::UnitBehavior::Deposit { .. }
            );
            let (expected_owner, expected_team) = if meta.neutral || is_deposit {
                (NEUTRAL_OWNER, NEUTRAL_TEAM)
            } else {
                self.resolve_scenario_seat(i16::from(au.slot))
            };

            let matched_uid = self
                .units
                .dense_slice()
                .iter()
                .filter(|u| {
                    u.unit_type == utype
                        && u.owner == expected_owner
                        && u.team == expected_team
                        && u.pos == expected_pos
                        && !bound_units.contains(&u.id)
                })
                .min_by_key(|u| u.creation_seq)
                .map(|u| u.id);

            let Some(uid) = matched_uid else {
                continue;
            };
            bound_units.insert(uid);

            if let Some(deg) = meta.rotation_deg {
                if let Some(u) = self.units.get_mut(uid) {
                    u.set_signed_heading_deg(f32::from(deg));
                    let prof = self
                        .unit_profiles
                        .get(utype.0)
                        .unwrap_or(&self.default_unit_profile);
                    u.update_turret_world_transforms(prof);
                }
            } else if meta.random_rotate {
                let deg = crate::survival::not_rand_int(
                    i32::try_from(self.seed & 0x7fff_ffff).unwrap_or(1),
                    0,
                    -180,
                    180,
                    i32::try_from(orig_idx).unwrap_or(0),
                );
                if let Some(u) = self.units.get_mut(uid) {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "heading angle in [-180, 180) is exact in f32"
                    )]
                    u.set_signed_heading_deg(deg as f32);
                    let prof = self
                        .unit_profiles
                        .get(utype.0)
                        .unwrap_or(&self.default_unit_profile);
                    u.update_turret_world_transforms(prof);
                }
            }
            if let Some(submerged) = meta.initial_submerged {
                let profile = self.profile_for(utype).clone();
                if profile.can_submerge
                    && let Some(u) = self.units.get_mut(uid)
                {
                    if submerged {
                        u.is_submerged = true;
                        u.submerge_target = true;
                        u.submerge_depth = Fixed::from_int(-8);
                        u.altitude = Fixed::ZERO;
                        u.exact_height_px_bits = None;
                    } else if !profile.submerged_only {
                        u.is_submerged = false;
                        u.submerge_target = false;
                        u.submerge_depth = Fixed::ONE;
                        u.exact_height_px_bits = None;
                    }
                }
            }
            if meta.initial_deployed == Some(true) {
                self.apply_initial_deployed_state(uid);
            }
            if meta.initial_landed == Some(true)
                && let Some(u) = self.units.get_mut(uid)
            {
                u.altitude = Fixed::ZERO;
                if let Some(vf) = &mut u.vertical_flight {
                    vf.height_px = Fixed::ZERO;
                    vf.height_bits = 0.0_f32.to_bits();
                    vf.fall_speed = Fixed::ZERO;
                    vf.fall_speed_bits = 0.0_f32.to_bits();
                }
            }
        }
    }

    /// Resolves a scenario source seat index (`-1` = neutral, `0..N` = seat) to `(PlayerId, TeamId)`.
    #[must_use]
    pub(crate) fn resolve_scenario_seat(&self, raw_team: i16) -> (PlayerId, TeamId) {
        if raw_team < 0 {
            return (NEUTRAL_OWNER, NEUTRAL_TEAM);
        }
        let seat = u8::try_from(raw_team).unwrap_or(0);
        if let Some(rt) = &self.scenario_runtime
            && let Some(&pair) = rt.seat_to_player.get(&seat)
        {
            return pair;
        }
        let pid = PlayerId(seat);
        let tid = self.player_teams.get(&pid).copied().unwrap_or(TeamId(seat));
        (pid, tid)
    }

    /// Executes tick-0 scenario setup actions (`rotate`, `fall`, `set_team`, `ai_allow_full_use`,
    /// `disable_unit_ai`) and initial `70 px` carrier cargo boarding (`MAP-002`, `MAP-003`).
    #[expect(
        clippy::too_many_lines,
        reason = "applies tick-0 scenario setup actions, cargo boarding, and initial fog reveals in deterministic order"
    )]
    pub fn apply_scenario_tick0_setup(&mut self) {
        let already_init = self
            .scenario_runtime
            .as_ref()
            .is_none_or(|rt| rt.initialized_tick0);
        if already_init {
            return;
        }
        let Some(scenario) = self.cached_scenario.clone() else {
            return;
        };
        if let Some(rt) = self.scenario_runtime.as_mut() {
            rt.initialized_tick0 = true;
        }

        // Apply authored per-unit forms and rotations from `UnitObjects` before area setup
        // actions and initial cargo boarding (shared by direct & recorded spawns).
        self.apply_authored_unit_metadata();

        let tile_px = 20.0_f32;
        for action in &scenario.setup_actions {
            match action {
                ScenarioSetupAction::Rotate { rect, dir_deg_bits } => {
                    let unit_ids: Vec<UnitId> = self
                        .units
                        .dense_slice()
                        .iter()
                        .filter(|u| !u.is_structure && rect.contains_world(u.pos, tile_px))
                        .map(|u| u.id)
                        .collect();
                    for uid in unit_ids {
                        let utype = self.units.get(uid).map(|u| u.unit_type);
                        if let Some(u) = self.units.get_mut(uid) {
                            u.set_signed_heading_deg(f32::from_bits(*dir_deg_bits));
                            if let Some(ut) = utype {
                                let prof = self
                                    .unit_profiles
                                    .get(ut.0)
                                    .unwrap_or(&self.default_unit_profile);
                                u.update_turret_world_transforms(prof);
                            }
                        }
                    }
                }
                ScenarioSetupAction::Fall { rect } => {
                    let unit_ids: Vec<UnitId> = self
                        .units
                        .dense_slice()
                        .iter()
                        .filter(|u| !u.is_structure && rect.contains_world(u.pos, tile_px))
                        .map(|u| u.id)
                        .collect();
                    for uid in unit_ids {
                        if let Some(u) = self.units.get_mut(uid) {
                            u.altitude = Fixed::from_ratio(17, 2);
                            u.vertical_flight = Some(Box::new(crate::unit::VerticalFlight {
                                height_px: Fixed::from_int(170),
                                height_bits: 170.0_f32.to_bits(),
                                fall_speed: Fixed::from_ratio(3, 2),
                                fall_speed_bits: 1.5_f32.to_bits(),
                                phase: 0,
                                idle_ticks: 0,
                                bob_phase_deg_bits: 0,
                                approach: crate::unit::Approach::default(),
                            }));
                        }
                    }
                }
                ScenarioSetupAction::SetTeam { rect, team } => {
                    let (new_owner, new_team) = self.resolve_scenario_seat(*team);
                    let unit_ids: Vec<UnitId> = self
                        .units
                        .dense_slice()
                        .iter()
                        .filter(|u| !u.is_embarked() && rect.contains_world(u.pos, tile_px))
                        .map(|u| u.id)
                        .collect();
                    for uid in unit_ids {
                        self.reassign_unit_owner_and_team(uid, new_owner, new_team, None);
                    }
                }
                ScenarioSetupAction::AiAllowFullUse { rect, team } => {
                    let target_team = team.map(|t| self.resolve_scenario_seat(t).1);
                    let unit_ids: Vec<UnitId> = self
                        .units
                        .dense_slice()
                        .iter()
                        .filter(|u| {
                            rect.contains_world(u.pos, tile_px)
                                && target_team.is_none_or(|tt| u.team == tt)
                        })
                        .map(|u| u.id)
                        .collect();
                    if let Some(rt) = self.scenario_runtime.as_mut() {
                        rt.ai_full_use_units.extend(unit_ids);
                    }
                }
                ScenarioSetupAction::DisableUnitAi { rect } => {
                    let unit_ids: Vec<UnitId> = self
                        .units
                        .dense_slice()
                        .iter()
                        .filter(|u| rect.contains_world(u.pos, tile_px))
                        .map(|u| u.id)
                        .collect();
                    if let Some(rt) = self.scenario_runtime.as_mut() {
                        rt.ai_disabled_units.extend(unit_ids);
                    }
                }
            }
        }

        // Initial cargo loading within 70 px (3.5 tiles) on scenario maps (`MAP-003`).
        self.embark_initial_scenario_cargo();

        // Reveal `showFog` initial tiles once at tick-0 for the primary defending team (`P2SC-014`).
        if !scenario.reveal_tiles.is_empty() {
            self.apply_scenario_reveal_tiles(&scenario.reveal_tiles, &scenario.reveal_tile_radii);
        }
        self.fog_dirty = true;
    }

    pub(crate) fn apply_scenario_reveal_tiles(&mut self, reveal_tiles: &[TilePos], radii: &[u8]) {
        // Stamp `showFog` once using the authored radius (default 10 tiles)
        // for BOTH the primary defending team AND the primary player's isolated fog grid when
        // ally fog sharing is disabled, preserving Explored and Regular retention across refreshes.
        let (primary_team, primary_player) = self
            .scenario_runtime
            .as_ref()
            .map_or((TeamId(0), PlayerId(0)), |rt| {
                (rt.primary_team, rt.primary_player)
            });
        if primary_team == NEUTRAL_TEAM {
            return;
        }
        let isolate_players = !self.shares_fog_with_allies();
        for (idx, &tile) in reveal_tiles.iter().enumerate() {
            let radius_tiles = i16::from(radii.get(idx).copied().unwrap_or(10).max(1));
            let center = self.map.tile_to_world_center(tile);
            self.fog.stamp_observer(
                primary_team,
                center,
                Fixed::from_int(radius_tiles),
                Fixed::ZERO,
                Fixed::ZERO,
            );
            if isolate_players {
                self.fog.stamp_isolated_player_observer_full(
                    primary_player,
                    center,
                    Fixed::from_int(radius_tiles),
                    Fixed::ZERO,
                    Fixed::ZERO,
                    u8::MAX,
                    true,
                );
            }
        }
        self.fog.finish_regular_retain();
        if isolate_players {
            self.fog.finish_isolated_player_refresh();
        }
    }

    fn reassign_unit_owner_and_team(
        &mut self,
        uid: UnitId,
        new_owner: PlayerId,
        new_team: TeamId,
        events: Option<&mut TickEvents>,
    ) {
        // P3SC-002: Share canonical ownership-transfer semantics with `transfer_unit_team` so
        // embarked passengers transfer recursively, stale orders/queued work clear cleanly,
        // spatial/fog caches invalidate, and runtime rescues emit `UnitCapturedEvent`.
        let _ = self.transfer_unit_ownership_inner(uid, new_owner, new_team, true, events);
    }

    /// Embarks non-building mobile units into the nearest compatible carrier within `70 px`
    /// (`3.5` tiles), matching scenario startup transport boarding (`Beachhead Landing`,
    /// `Carrier Group`, `Mission 1`).
    pub(crate) fn embark_initial_scenario_cargo(&mut self) {
        let candidate_ids: Vec<UnitId> = self
            .units
            .dense_slice()
            .iter()
            .filter(|u| !u.is_structure && !u.is_embarked() && u.passengers.is_empty())
            .map(|u| u.id)
            .collect();

        for pass_id in candidate_ids {
            let Some((pass_pos, pass_team, pass_type, pass_size, pass_domain)) =
                self.units.get(pass_id).map(|u| {
                    let prof = self.profile_for(u.unit_type);
                    let domain = self
                        .registry
                        .unit(u.unit_type)
                        .map_or(rw_types::MoveDomain::Land, |p| p.move_domain);
                    (
                        u.pos,
                        u.team,
                        u.unit_type,
                        prof.transport_slot_cost.max(1),
                        domain,
                    )
                })
            else {
                continue;
            };
            if self.profile_for(pass_type).transport_capacity > 0 {
                // Carriers do not auto-board other carriers at match start.
                continue;
            }

            let mut best_carrier: Option<(u128, UnitId)> = None;
            for carrier in self.units.dense_slice() {
                if carrier.id == pass_id || carrier.is_embarked() || carrier.under_construction {
                    continue;
                }
                if pass_team != NEUTRAL_TEAM && carrier.team != pass_team {
                    continue;
                }
                let cprof = self.profile_for(carrier.unit_type);
                if cprof.transport_capacity == 0 {
                    continue;
                }
                let domain_ok = cprof.transport_allowed_domains.is_empty()
                    || cprof.transport_allowed_domains.contains(&pass_domain);
                if !domain_ok {
                    continue;
                }
                let used: u16 = carrier
                    .passengers
                    .iter()
                    .filter_map(|&pid| self.units.get(pid))
                    .map(|p| self.profile_for(p.unit_type).transport_slot_cost.max(1))
                    .sum();
                if used.saturating_add(pass_size) > cprof.transport_capacity {
                    continue;
                }
                let dist_sq = carrier.pos.distance_sq_raw(pass_pos);
                if dist_sq < INITIAL_CARGO_RADIUS_SQ_RAW {
                    let replace = match best_carrier {
                        None => true,
                        Some((best_dist, best_unit)) => {
                            dist_sq < best_dist || (dist_sq == best_dist && carrier.id < best_unit)
                        }
                    };
                    if replace {
                        best_carrier = Some((dist_sq, carrier.id));
                    }
                }
            }

            if let Some((_, carrier_id)) = best_carrier {
                let carrier_pos = self.units.get(carrier_id).map_or(pass_pos, |c| c.pos);
                if let Some(carrier) = self.units.get_mut(carrier_id)
                    && !carrier.passengers.contains(&pass_id)
                {
                    carrier.passengers.push(pass_id);
                }
                if let Some(pass) = self.units.get_mut(pass_id) {
                    pass.transported_by = Some(carrier_id);
                    pass.pos = carrier_pos;
                    pass.vel = Vec2Fx::ZERO;
                    pass.order = UnitOrder::Idle;
                }
            }
        }
    }

    /// Evaluates scripted scenario triggers on the `250 ms` cadence (`MAP-002`).
    #[expect(
        clippy::too_many_lines,
        reason = "evaluates the 250ms scenario trigger state machine (auto-reset, activation, deactivation, repeat, execution)"
    )]
    pub(crate) fn step_scenario_triggers(&mut self, events: &mut TickEvents) {
        let Some(rt_init) = self
            .scenario_runtime
            .as_ref()
            .map(|rt| rt.initialized_tick0)
        else {
            return;
        };
        if !rt_init {
            self.apply_scenario_tick0_setup();
        }
        let now_ms = self.sim_clock_ms;
        // P2SC-061: Strict `>` on the 250 ms scenario trigger evaluation cadence.
        let should_eval = self
            .scenario_runtime
            .as_ref()
            .is_some_and(|rt| now_ms > rt.last_eval_ms.saturating_add(250));
        if !should_eval {
            return;
        }
        if let Some(rt) = self.scenario_runtime.as_mut() {
            rt.last_eval_ms = now_ms;
        }

        let Some(scenario) = self.cached_scenario.clone() else {
            return;
        };

        let trigger_count = scenario.triggers.len();
        for idx in 0..trigger_count {
            let trig = &scenario.triggers[idx];
            if matches!(trig.kind, ScenarioTriggerKind::Info) {
                continue;
            }

            // 1. Auto-reset check (`resetActivationAfter`).
            if let Some(reset_ms) = trig.reset_activation_after_ms
                && reset_ms >= 0
                && let Some(st) = self
                    .scenario_runtime
                    .as_mut()
                    .and_then(|rt| rt.trigger_states.get_mut(idx))
                && st.active
                && now_ms >= st.last_activated_ms.saturating_add(reset_ms)
            {
                st.active = false;
                st.pending_exec = false;
            }

            // 2. Check activation conditions when inactive.
            let is_inactive_and_unpending = self
                .scenario_runtime
                .as_ref()
                .and_then(|rt| rt.trigger_states.get(idx))
                .is_some_and(|st| !st.active && !st.pending_exec);

            if is_inactive_and_unpending {
                let cond_met = self.evaluate_trigger_condition(idx, trig, now_ms);
                if cond_met
                    && let Some(st) = self
                        .scenario_runtime
                        .as_mut()
                        .and_then(|rt| rt.trigger_states.get_mut(idx))
                {
                    st.pending_exec = true;
                }
            }

            // 3. Deactivation dependencies (`deactivatedBy`).
            let deact_hit = self.check_deps_active(idx, false, false);
            if deact_hit && let Some(rt) = self.scenario_runtime.as_mut() {
                if let Some(st) = rt.trigger_states.get_mut(idx)
                    && (st.active || st.pending_exec)
                {
                    st.active = false;
                    st.pending_exec = false;
                    st.deactivated = true;
                }
                rt.active_map_texts
                    .retain(|label| label.trigger_id != trig.unique_id);
            }

            // 4. Repeat interval check (`repeatDelay` / `repeatCount`).
            if let Some(rep_ms) = trig.repeat_delay_ms
                && rep_ms > 0
                && let Some(st) = self
                    .scenario_runtime
                    .as_mut()
                    .and_then(|rt| rt.trigger_states.get_mut(idx))
                && st.active
                && now_ms >= st.last_activated_ms.saturating_add(rep_ms)
            {
                let within_count = trig.repeat_count.is_none_or(|max_c| {
                    max_c < 0 || st.exec_count <= u32::try_from(max_c).unwrap_or(u32::MAX)
                });
                if within_count {
                    st.pending_exec = true;
                }
            }

            // 5. Execute trigger if latched.
            let should_exec = self
                .scenario_runtime
                .as_mut()
                .and_then(|rt| rt.trigger_states.get_mut(idx))
                .is_some_and(|st| {
                    if st.pending_exec {
                        st.pending_exec = false;
                        st.active = true;
                        st.activated_once = true;
                        st.last_activated_ms = now_ms;
                        st.exec_count = st.exec_count.saturating_add(1);
                        true
                    } else {
                        false
                    }
                });

            if should_exec {
                self.execute_scenario_trigger(trig, &scenario, now_ms, events);
            }
        }
    }

    fn check_deps_active(&self, idx: usize, is_activate: bool, all_required: bool) -> bool {
        let Some(rt) = self.scenario_runtime.as_ref() else {
            return false;
        };
        let deps = if is_activate {
            rt.activate_deps.get(idx)
        } else {
            rt.deactivate_deps.get(idx)
        };
        let Some(deps) = deps else {
            return false;
        };
        if deps.is_empty() {
            return false;
        }
        let mut any_active = false;
        let mut all_active = true;
        for &dep_idx in deps {
            if rt.trigger_states.get(dep_idx).is_some_and(|st| st.active) {
                any_active = true;
            } else {
                all_active = false;
            }
        }
        if all_required {
            any_active && all_active
        } else {
            any_active
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "combines delay, dependency graph, unit/tag/defeat predicates, and warmup latch in one evaluation pass"
    )]
    fn evaluate_trigger_condition(
        &mut self,
        idx: usize,
        trig: &ScenarioTriggerDef,
        now_ms: i32,
    ) -> bool {
        let mut all_ok = true;
        let mut any_ok = false;

        let already_deact = self
            .scenario_runtime
            .as_ref()
            .and_then(|rt| rt.trigger_states.get(idx))
            .is_some_and(|st| st.deactivated);

        // Initial `delay` condition (one-shot when not deactivated).
        if !already_deact
            && let Some(delay_ms) = trig.delay_ms
            && delay_ms >= 0
        {
            if delay_ms <= now_ms {
                any_ok = true;
                if let Some(st) = self
                    .scenario_runtime
                    .as_mut()
                    .and_then(|rt| rt.trigger_states.get_mut(idx))
                {
                    st.delay_fired = true;
                    st.deactivated = true;
                }
            } else {
                all_ok = false;
            }
        }

        // Upstream `activatedBy` dependencies.
        let has_act_deps = self
            .scenario_runtime
            .as_ref()
            .and_then(|rt| rt.activate_deps.get(idx))
            .is_some_and(|d| !d.is_empty());
        if has_act_deps {
            if self.check_deps_active(idx, true, trig.all_to_activate) {
                any_ok = true;
            } else {
                all_ok = false;
            }
        }

        // Predicate trigger conditions (`unitDetect`, `teamTagDetect`, `teamDefeatTech`).
        match &trig.kind {
            ScenarioTriggerKind::UnitDetect(filter) => {
                if self.eval_unit_detect(trig, filter) {
                    any_ok = true;
                } else {
                    all_ok = false;
                }
            }
            ScenarioTriggerKind::TeamTagDetect { team_tag } => {
                let matched = trig.team.is_some_and(|t| {
                    let seat = u8::try_from(t.max(0)).unwrap_or(0);
                    self.scenario_runtime
                        .as_ref()
                        .and_then(|rt| rt.team_tags.get(&seat))
                        .is_some_and(|tags| tags.iter().any(|x| x.eq_ignore_ascii_case(team_tag)))
                });
                if matched {
                    any_ok = true;
                } else {
                    all_ok = false;
                }
            }
            ScenarioTriggerKind::TeamDefeatTech => {
                let defeated = trig.team.is_some_and(|t| {
                    let (exp_owner, exp_team) = self.resolve_scenario_seat(t);
                    !self.units.dense_slice().iter().any(|u| {
                        let matches_seat = if exp_team == NEUTRAL_TEAM {
                            u.team == NEUTRAL_TEAM
                        } else {
                            u.owner == exp_owner
                        };
                        if !matches_seat || u.under_construction {
                            return false;
                        }
                        let prof = self.profile_for(u.unit_type);
                        u.is_structure || prof.role == UnitRole::Builder || prof.build_power > 0
                    })
                });
                if defeated {
                    any_ok = true;
                } else {
                    all_ok = false;
                }
            }
            _ => {}
        }

        let ready = if trig.all_to_activate {
            any_ok && all_ok
        } else {
            any_ok || all_ok
        };

        let Some(st) = self
            .scenario_runtime
            .as_mut()
            .and_then(|rt| rt.trigger_states.get_mut(idx))
        else {
            return false;
        };

        if ready {
            if st.warmup_start_ms < 0 {
                st.warmup_start_ms = now_ms;
            }
            match trig.warmup_ms {
                Some(w) if w > 0 => now_ms >= st.warmup_start_ms.saturating_add(w),
                _ => true,
            }
        } else {
            st.warmup_start_ms = -1;
            false
        }
    }

    fn eval_unit_detect(&self, trig: &ScenarioTriggerDef, filter: &UnitDetectFilter) -> bool {
        let tile_px = 20.0_f32;
        let expected_owner_team = trig.team.map(|t| self.resolve_scenario_seat(t));
        // P2SC-017: Distinguish absent `unit_type` filter from unresolved `unit_type` slug:
        // an unknown slug matches 0 units instead of silently matching every unit!
        let filter_type_id = if let Some(slug) = filter.unit_type.as_deref() {
            let Some(resolved) =
                crate::survival::resolve_survival_unit_id_strict(&self.registry, slug)
            else {
                return 0 >= filter.min_units && filter.max_units.is_none_or(|max_u| 0 <= max_u);
            };
            Some(resolved)
        } else {
            None
        };

        let mut count: i32 = 0;
        for u in self.units.dense_slice() {
            if u.is_embarked() {
                continue;
            }
            if let Some((exp_owner, exp_team)) = expected_owner_team {
                if exp_team == NEUTRAL_TEAM {
                    if u.team != NEUTRAL_TEAM {
                        continue;
                    }
                } else if u.owner != exp_owner {
                    continue;
                }
            }
            if !trig.rect.contains_world(u.pos, tile_px) {
                continue;
            }
            if let Some(req_type) = filter_type_id
                && u.unit_type != req_type
            {
                continue;
            }
            if !filter.include_incomplete && u.under_construction {
                continue;
            }
            let prof = self.profile_for(u.unit_type);
            let proto = self.registry.unit(u.unit_type);
            if let Some(req_tag) = filter.only_with_tag.as_deref().map(str::trim)
                && !req_tag.is_empty()
            {
                let has_tag = proto.is_some_and(|p| {
                    p.traits
                        .cargo_tags
                        .iter()
                        .any(|t| t.eq_ignore_ascii_case(req_tag))
                        || p.code_name.eq_ignore_ascii_case(req_tag)
                });
                if !has_tag {
                    continue;
                }
            }
            if filter.only_buildings && !u.is_structure {
                continue;
            }
            if filter.only_main_buildings && !Self::is_scenario_main_building(u, prof) {
                continue;
            }
            if filter.only_on_resource_pool
                && !matches!(prof.role, UnitRole::Extractor { .. })
                && !prof.requires_resource_node
            {
                continue;
            }
            if filter.only_builders && prof.role != UnitRole::Builder && prof.build_power == 0 {
                continue;
            }
            if filter.only_idle && !matches!(u.order, UnitOrder::Idle) {
                continue;
            }
            if filter.only_empty_queue
                && (!u.production_queue.is_empty()
                    || !u.work_queue.is_empty()
                    || u.upgrade.is_some())
            {
                continue;
            }
            if filter.only_tech_level >= 0 {
                let tl = proto
                    .and_then(|p| p.traits.tech_level)
                    .map_or(1_i32, i32::from);
                if tl != filter.only_tech_level {
                    continue;
                }
            }
            let (can_attack, can_attack_air) = self.unit_live_attack_capabilities(u, prof);
            if filter.only_attack && !can_attack {
                continue;
            }
            if filter.only_attack_air && (!can_attack || !can_attack_air) {
                continue;
            }
            if filter.only_if_empty && !u.passengers.is_empty() {
                continue;
            }
            count = count.saturating_add(1);
        }

        count >= filter.min_units && filter.max_units.is_none_or(|max_u| count <= max_u)
    }

    /// Evaluates `(can_attack, can_attack_air)` from live `u.turrets` filtered by `can_shoot`
    /// (excluding non-shooting dummy mounts like `anti_nuke_defense` and recognizing dynamic
    /// `modular_spider` weapon slots; `P3SC-008`).
    fn unit_live_attack_capabilities(
        &self,
        u: &crate::unit::UnitState,
        prof: &crate::specs::UnitSimProfile,
    ) -> (bool, bool) {
        let mut can_attack = false;
        let mut can_attack_air = false;
        for (slot, t) in u.turrets.iter().enumerate() {
            let spec_can_shoot = if t.attachment.is_some() {
                true
            } else {
                prof.turret_spec_for(t.socket(slot), t.weapon_id)
                    .is_none_or(|s| s.can_shoot)
            };
            if !spec_can_shoot {
                continue;
            }
            let Some(w) = self.registry.weapon(t.weapon_id) else {
                continue;
            };
            if matches!(
                w.kind,
                rw_types::ProjectileKind::Nuke | rw_types::ProjectileKind::AntiNuke
            ) {
                continue;
            }
            can_attack = true;
            if w.can_target_domains.contains(&rw_types::MoveDomain::Air) {
                can_attack_air = true;
            }
        }
        (can_attack, can_attack_air)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "executes all typed scenario trigger actions deterministically"
    )]
    fn execute_scenario_trigger(
        &mut self,
        trig: &ScenarioTriggerDef,
        scenario: &MapScenario,
        now_ms: i32,
        events: &mut TickEvents,
    ) {
        let tile_px = 20.0_f32;
        let center = trig.rect.center_world(tile_px);

        if let Some(msg) = &trig.global_message {
            if let Some(rt) = self.scenario_runtime.as_mut() {
                rt.triggered_messages.push(msg.clone());
            }
            events.notifications.push(SimNotification {
                team: None,
                title: String::from("MISSION"),
                message: msg.clone(),
                severity: 1,
            });
        }

        if trig.show_on_map
            && let Some(rt) = self.scenario_runtime.as_mut()
        {
            rt.map_pings.push(ScenarioMapPing {
                pos: center,
                sim_time_ms: now_ms,
                trigger_id: trig.unique_id.clone(),
            });
            // P2SC-003: Emit a live `TeamPingEvent` into `events.pings` for minimap visibility.
            events.pings.push(crate::events::TeamPingEvent {
                team: rt.primary_team,
                player: rt.primary_player,
                point: center,
                kind: rw_types::PingKind::Alert,
            });
        }

        match &trig.kind {
            ScenarioTriggerKind::Objective { text } => {
                events.notifications.push(SimNotification {
                    team: None,
                    title: String::from("OBJECTIVE COMPLETE"),
                    message: text.clone(),
                    severity: 1,
                });
            }
            ScenarioTriggerKind::Move {
                target,
                unload,
                only_if_empty,
                attack_move,
            } => {
                let Some(pt) = scenario
                    .points
                    .iter()
                    .find(|p| p.name.eq_ignore_ascii_case(target.trim()))
                else {
                    return;
                };
                let dest = self.map.clamp_world_pos(Vec2Fx::new(
                    fixed_from_f32(pt.x_px / tile_px),
                    fixed_from_f32(pt.y_px / tile_px),
                ));
                // P2SC-024: Require explicit `team` scope on scenario `Move` triggers.
                // on `Move` triggers so omitted `team` never hijacks all teams' or neutral units.
                let Some(raw_team) = trig.team else {
                    return;
                };
                let (exp_owner, exp_team) = self.resolve_scenario_seat(raw_team);
                if exp_team == NEUTRAL_TEAM {
                    return;
                }
                let matched: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        if u.is_embarked() || u.is_structure || u.team == NEUTRAL_TEAM {
                            return false;
                        }
                        if u.owner != exp_owner {
                            return false;
                        }
                        if !trig.rect.contains_world(u.pos, tile_px) {
                            return false;
                        }
                        if *only_if_empty && !u.passengers.is_empty() {
                            return false;
                        }
                        true
                    })
                    .map(|u| u.id)
                    .collect();

                for uid in matched {
                    let has_cargo = self
                        .units
                        .get(uid)
                        .is_some_and(|u| !u.passengers.is_empty());
                    let order = if *unload && has_cargo {
                        UnitOrder::UnloadAt { destination: dest }
                    } else if *attack_move {
                        UnitOrder::AttackMove {
                            order_id: None,
                            waypoints: crate::unit::WaypointQueue::single(dest),
                            waypoint_idx: 0,
                            formation_offset: Vec2Fx::ZERO,
                            leader: None,
                            policy: RoutePolicy::Direct,
                        }
                    } else {
                        UnitOrder::Move {
                            order_id: None,
                            waypoints: crate::unit::WaypointQueue::single(dest),
                            waypoint_idx: 0,
                            formation_offset: Vec2Fx::ZERO,
                            leader: None,
                            policy: RoutePolicy::Direct,
                        }
                    };
                    // P3SC-009: Route through `assign_unit_order` so stale `order_queue`,
                    // `active_order_id`, and bomber/attack-path state clear atomically.
                    self.assign_unit_order(uid, order, None, false);
                }
            }
            ScenarioTriggerKind::UnitAdd { spawn_units } => {
                // P2SC-018: Refuse to spawn units when `team` is omitted unless `neutralTeam=true`.
                // when `team` is omitted unless the entry explicitly specifies `neutralTeam=true`.
                let base_seat = trig.team.map(|t| self.resolve_scenario_seat(t));
                let seed_i32 = i32::try_from(self.seed & 0x7fff_ffff).unwrap_or(1);
                let tick_i32 = i32::try_from(self.tick.0 & 0x7fff_ffff).unwrap_or(0);
                for (spec_idx, spec) in spawn_units.iter().enumerate() {
                    if is_scenario_flare_marker(&spec.unit_type) {
                        if let Some(rt) = self.scenario_runtime.as_mut() {
                            rt.map_pings.push(ScenarioMapPing {
                                pos: center,
                                sim_time_ms: now_ms,
                                trigger_id: trig.unique_id.clone(),
                            });
                            events.pings.push(crate::events::TeamPingEvent {
                                team: rt.primary_team,
                                player: rt.primary_player,
                                point: center,
                                kind: rw_types::PingKind::Alert,
                            });
                        }
                        continue;
                    }
                    let Some((owner, team)) = (if spec.neutral_team {
                        Some((NEUTRAL_OWNER, NEUTRAL_TEAM))
                    } else {
                        base_seat
                    }) else {
                        continue;
                    };
                    let Some(base_utype) = crate::survival::resolve_survival_unit_id_strict(
                        &self.registry,
                        &spec.unit_type,
                    ) else {
                        continue;
                    };
                    // P3SC-007: Honor parsed `(techLevel=N)` by walking the unit's upgrade chain.
                    let mut utype = base_utype;
                    if let Some(target_tl) = spec.tech_level
                        && target_tl > 1
                    {
                        for _ in 0..8 {
                            let cur_tl = self
                                .registry
                                .unit(utype)
                                .and_then(|p| p.traits.tech_level)
                                .unwrap_or(1);
                            if cur_tl >= target_tl {
                                break;
                            }
                            let next_opt = self
                                .profile_for(utype)
                                .upgrade_to
                                .iter()
                                .copied()
                                .find(|&cand| {
                                    self.registry
                                        .unit(cand)
                                        .and_then(|p| p.traits.tech_level)
                                        .is_some_and(|tl| tl > cur_tl)
                                })
                                .or_else(|| self.profile_for(utype).upgrade_to.first().copied());
                            let Some(next) = next_opt else {
                                break;
                            };
                            if next == utype {
                                break;
                            }
                            utype = next;
                        }
                    }
                    let off_x = f32::from_bits(spec.offset_x_px_bits) / tile_px;
                    let off_y = f32::from_bits(spec.offset_y_px_bits) / tile_px;
                    let rand_xy = f32::from_bits(spec.offset_random_xy_px_bits);
                    let off_h = f32::from_bits(spec.offset_height_px_bits);
                    for i in 0..spec.count {
                        let salt = i32::try_from(spec_idx * 100 + usize::from(i)).unwrap_or(0);
                        if let Some(chance_bits) = spec.spawn_chance_bits {
                            let chance = f32::from_bits(chance_bits).clamp(0.0, 1.0);
                            if chance < 1.0 {
                                let roll = crate::survival::not_rand_int(
                                    seed_i32, tick_i32, 0, 10_000, salt,
                                );
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "percentage roll in [0, 10000) fits exactly in f32"
                                )]
                                if (roll as f32) / 10_000.0_f32 >= chance {
                                    continue;
                                }
                            }
                        }
                        let (rx, ry) = if rand_xy > 0.0 {
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "scatter radius in pixels fits in i32"
                            )]
                            let r_int = rand_xy.round() as i32;
                            if r_int > 0 {
                                let dx = crate::survival::not_rand_int(
                                    seed_i32,
                                    tick_i32,
                                    -r_int,
                                    r_int + 1,
                                    salt.wrapping_mul(3).wrapping_add(1),
                                );
                                let dy = crate::survival::not_rand_int(
                                    seed_i32,
                                    tick_i32,
                                    -r_int,
                                    r_int + 1,
                                    salt.wrapping_mul(3).wrapping_add(2),
                                );
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "bounded pixel scatter fits cleanly in f32"
                                )]
                                (dx as f32 / tile_px, dy as f32 / tile_px)
                            } else {
                                (0.0, 0.0)
                            }
                        } else {
                            (0.0, 0.0)
                        };
                        let mut wx = center.x.saturating_add(fixed_from_f32(off_x + rx));
                        let mut wy = center.y.saturating_add(fixed_from_f32(off_y + ry));
                        if spec.grid_align {
                            wx = Fixed::from_i32_saturating(wx.to_int_floor())
                                .saturating_add(Fixed::HALF);
                            wy = Fixed::from_i32_saturating(wy.to_int_floor())
                                .saturating_add(Fixed::HALF);
                        }
                        let pos = self.map.clamp_world_pos(Vec2Fx::new(wx, wy));
                        let spawned =
                            self.spawn_unit_internal_owned(team, owner, utype, pos, false, events);
                        if let Some(uid) = spawned
                            && let Some(u) = self.units.get_mut(uid)
                        {
                            let rotated = if spec.always_start_dir_at_zero {
                                u.set_signed_heading_deg(0.0);
                                true
                            } else if let Some(dir_bits) = spec.offset_dir_deg_bits {
                                u.set_signed_heading_deg(f32::from_bits(dir_bits));
                                true
                            } else {
                                false
                            };
                            if rotated {
                                let prof = self
                                    .unit_profiles
                                    .get(utype.0)
                                    .unwrap_or(&self.default_unit_profile);
                                u.update_turret_world_transforms(prof);
                            }
                            if spec.falling || off_h > 0.0 {
                                let h_px = if spec.falling {
                                    170.0_f32 + off_h
                                } else {
                                    off_h
                                };
                                u.altitude = fixed_from_f32(h_px / tile_px);
                                u.vertical_flight = Some(Box::new(crate::unit::VerticalFlight {
                                    height_px: fixed_from_f32(h_px),
                                    height_bits: h_px.to_bits(),
                                    fall_speed: Fixed::from_ratio(3, 2),
                                    fall_speed_bits: 1.5_f32.to_bits(),
                                    phase: 0,
                                    idle_ticks: 0,
                                    bob_phase_deg_bits: 0,
                                    approach: crate::unit::Approach::default(),
                                }));
                            }
                        }
                    }
                }
                self.fog_dirty = true;
            }
            ScenarioTriggerKind::UnitRemove { only_if_empty } => {
                let target_owner_team = trig.team.map(|t| self.resolve_scenario_seat(t));
                let to_remove: Vec<UnitId> = self
                    .units
                    .dense_slice()
                    .iter()
                    .filter(|u| {
                        if u.is_embarked() {
                            return false;
                        }
                        if let Some((exp_owner, exp_team)) = target_owner_team {
                            if exp_team == NEUTRAL_TEAM {
                                if u.team != NEUTRAL_TEAM {
                                    return false;
                                }
                            } else if u.owner != exp_owner {
                                return false;
                            }
                        }
                        if !trig.rect.contains_world(u.pos, tile_px) {
                            return false;
                        }
                        if *only_if_empty && !u.passengers.is_empty() {
                            return false;
                        }
                        true
                    })
                    .map(|u| u.id)
                    .collect();

                for uid in to_remove {
                    let _ = self.remove_unit_without_wreck(uid);
                }
            }
            ScenarioTriggerKind::ChangeCredits { add, set } => {
                let Some(raw_team) = trig.team else {
                    return;
                };
                let (owner, _) = self.resolve_scenario_seat(raw_team);
                if let Some(val) = *set {
                    self.set_player_credits(owner, val);
                }
                if let Some(delta) = *add {
                    self.add_player_credits(owner, delta);
                }
            }
            ScenarioTriggerKind::TeamTags { add, remove } => {
                let Some(raw_team) = trig.team else {
                    return;
                };
                let seat = u8::try_from(raw_team.max(0)).unwrap_or(0);
                if let Some(rt) = self.scenario_runtime.as_mut() {
                    let entry = rt.team_tags.entry(seat).or_default();
                    for t in add {
                        entry.insert(t.clone());
                    }
                    for t in remove {
                        entry.retain(|existing| !existing.eq_ignore_ascii_case(t));
                    }
                }
            }
            ScenarioTriggerKind::MapText {
                text,
                style,
                text_color,
                offset_x_bits,
                offset_y_bits,
            } => {
                if let Some(rt) = self.scenario_runtime.as_mut() {
                    rt.active_map_texts
                        .retain(|l| l.trigger_id != trig.unique_id);
                    rt.active_map_texts.push(ActiveMapText {
                        trigger_id: trig.unique_id.clone(),
                        text: text.clone(),
                        pos_x_raw: center.x.to_raw(),
                        pos_y_raw: center.y.to_raw(),
                        style: style.clone(),
                        offset_x_bits: *offset_x_bits,
                        offset_y_bits: *offset_y_bits,
                        text_color: text_color.clone(),
                    });
                }
            }
            ScenarioTriggerKind::MoveCamera => {
                if let Some(rt) = self.scenario_runtime.as_mut() {
                    rt.camera_target = Some(center);
                    rt.camera_target_seq = rt.camera_target_seq.saturating_add(1);
                }
            }
            ScenarioTriggerKind::Win => {
                if !self.is_match_over()
                    && let Some(rt) = self.scenario_runtime.as_mut()
                {
                    rt.scripted_outcome = Some(true);
                    self.winner_team = Some(rt.primary_team);
                    self.match_over_tick = Some(self.tick);
                }
            }
            ScenarioTriggerKind::Lose => {
                if !self.is_match_over()
                    && let Some(rt) = self.scenario_runtime.as_mut()
                {
                    rt.scripted_outcome = Some(false);
                    let winner = self
                        .player_teams
                        .values()
                        .copied()
                        .find(|&t| t != rt.primary_team && t != NEUTRAL_TEAM);
                    self.winner_team = winner;
                    self.match_defeated = true;
                    self.match_over_tick = Some(self.tick);
                }
            }
            ScenarioTriggerKind::UnitDetect(_)
            | ScenarioTriggerKind::TeamTagDetect { .. }
            | ScenarioTriggerKind::TeamDefeatTech
            | ScenarioTriggerKind::Basic
            | ScenarioTriggerKind::Info => {}
        }
    }

    /// Evaluates campaign / challenge scenario victory & neutral unit rescue on the `1000 ms` cadence.
    /// Returns `true` if scenario victory logic owns the match outcome (bypassing generic skirmish check).
    pub(crate) fn evaluate_scenario_victory(
        &mut self,
        check_victory: bool,
        surrender_occurred: bool,
        events: &mut TickEvents,
    ) -> bool {
        let Some(scenario) = self.cached_scenario.clone() else {
            return false;
        };
        if !scenario.is_campaign_or_challenge() {
            return false;
        }
        if (!check_victory && !surrender_occurred) || self.is_match_over() {
            return true;
        }

        // Neutral unit rescue capture: when a primary-team unit approaches
        // a neutral unit within 170 px (8.5 tiles), transfer it to the rescuer's owner/team.
        if check_victory {
            self.rescue_nearby_neutral_units(events);
        }

        let Some((primary_team, win_cond)) = self.scenario_runtime.as_ref().map(|rt| {
            (
                rt.primary_team,
                scenario
                    .win_condition
                    .clone()
                    .unwrap_or_else(|| String::from("mainBuilings")),
            )
        }) else {
            return true;
        };

        let win_cond_lower = win_cond.trim().to_ascii_lowercase();
        let won = match win_cond_lower.as_str() {
            "none" => false,
            "requiredobjectives" => {
                if let Some(rt) = self.scenario_runtime.as_ref() {
                    let (done, total) = rt.objective_progress(&scenario);
                    total > 0 && done == total
                } else {
                    false
                }
            }
            _ => !self.units.dense_slice().iter().any(|u| {
                u.team != primary_team
                    && u.team != NEUTRAL_TEAM
                    && !u.under_construction
                    && !u.is_embarked()
                    && self.unit_counts_for_scenario_win(&win_cond_lower, u)
            }),
        };

        let lose_cond_lower = scenario
            .lose_condition
            .as_deref()
            .unwrap_or("allUnitsAndBuildings")
            .trim()
            .to_ascii_lowercase();
        let lost = !won
            && lose_cond_lower != "none"
            && !self.units.dense_slice().iter().any(|u| {
                u.team == primary_team
                    && !u.under_construction
                    && !u.is_embarked()
                    && self.unit_counts_for_scenario_loss(&lose_cond_lower, u)
            });

        if won {
            self.winner_team = Some(primary_team);
            self.match_over_tick = Some(self.tick);
            if let Some(rt) = self.scenario_runtime.as_mut() {
                rt.scripted_outcome = Some(true);
            }
            events.notifications.push(SimNotification {
                team: None,
                title: String::from("VICTORY"),
                message: String::from("Mission accomplished!"),
                severity: 1,
            });
        } else if lost {
            let enemy_team = self
                .player_teams
                .values()
                .copied()
                .find(|&t| t != primary_team && t != NEUTRAL_TEAM);
            self.winner_team = enemy_team;
            self.match_defeated = true;
            self.match_over_tick = Some(self.tick);
            if let Some(rt) = self.scenario_runtime.as_mut() {
                rt.scripted_outcome = Some(false);
            }
            events.notifications.push(SimNotification {
                team: None,
                title: String::from("DEFEAT"),
                message: String::from("Mission failed."),
                severity: 3,
            });
        }
        true
    }

    fn unit_counts_for_scenario_win(&self, cond: &str, u: &crate::unit::UnitState) -> bool {
        let prof = self.profile_for(u.unit_type);
        match cond {
            "allunitsandbuildings" => true,
            "allbuildings" => u.is_structure,
            "commandcenter" => prof.role == UnitRole::CommandCenter,
            "mainbuilings" | "mainbuildings" => Self::is_scenario_main_building(u, prof),
            _ => u.is_structure || prof.role == UnitRole::Builder || prof.build_power > 0,
        }
    }

    fn unit_counts_for_scenario_loss(&self, cond: &str, u: &crate::unit::UnitState) -> bool {
        let prof = self.profile_for(u.unit_type);
        if matches!(
            self.unit_behavior(u.unit_type),
            rw_types::UnitBehavior::Deposit { .. }
        ) {
            return false;
        }
        // P2SC-020: Support all scenario `loseCondition` rules; default `allUnitsAndBuildings`
        // keeps the player alive as long as ANY non-deposit unit or building survives (including
        // unarmed transports and scouts).
        match cond {
            "commandcenter" => prof.role == UnitRole::CommandCenter,
            "mainbuilings" | "mainbuildings" => Self::is_scenario_main_building(u, prof),
            "allbuildings" => u.is_structure,
            // `"none"` and `"allunitsandbuildings"` (default): any non-deposit unit keeps player alive.
            _ => true,
        }
    }

    const fn is_scenario_main_building(
        u: &crate::unit::UnitState,
        prof: &crate::specs::UnitSimProfile,
    ) -> bool {
        // P2SC-016 / P2SC-050: Driven strictly by prototype `is_main_building` (command centers
        // and unit-producing factories), never a negative blacklist or `"wall"` substring check.
        u.is_structure && prof.is_main_building
    }

    /// Up to 3 chained passes so adjacent neutral clusters rescue together on a single 1000 ms tick (`P2SC-019`, `P2SC-053`).
    pub(crate) fn rescue_nearby_neutral_units(&mut self, events: &mut TickEvents) {
        for _ in 0..3 {
            if !self.rescue_nearby_neutral_units_once(events) {
                break;
            }
        }
    }

    fn rescue_nearby_neutral_units_once(&mut self, events: &mut TickEvents) -> bool {
        let wave_team = self.survival_state.as_ref().map(|s| s.wave_team);
        let human_players: Vec<PlayerId> = self
            .config
            .players
            .iter()
            .filter(|p| p.control == rw_types::PlayerControl::Human)
            .map(|p| p.id)
            .collect();
        let is_multiplayer_coop = human_players.len() > 1;
        let primary_player = self.scenario_runtime.as_ref().map(|rt| rt.primary_player);
        let mut captures: Vec<(UnitId, PlayerId, TeamId)> = Vec::new();
        for neutral in self.units.dense_slice() {
            if neutral.team != NEUTRAL_TEAM
                || neutral.under_construction
                || neutral.is_embarked()
                || matches!(
                    self.unit_behavior(neutral.unit_type),
                    rw_types::UnitBehavior::Deposit { .. }
                )
            {
                continue;
            }
            for rescuer in self.units.dense_slice() {
                if rescuer.team == NEUTRAL_TEAM
                    || Some(rescuer.team) == wave_team
                    || rescuer.under_construction
                    || rescuer.is_embarked()
                {
                    continue;
                }
                // P2SC-019: Airborne aircraft cannot rescue ground neutral units by flying overhead.
                if rescuer.move_domain == rw_types::MoveDomain::Air
                    && rescuer.altitude > Fixed::from_ratio(1, 5)
                {
                    continue;
                }
                // In single-player mode, neutral rescues require `primary_player`
                // ownership (allied AI cannot claim neutral rescues). In multiplayer/co-op mode,
                // any human seat can claim rescues for their own wallet/team.
                let allowed_rescuer = if is_multiplayer_coop {
                    human_players.contains(&rescuer.owner)
                } else if let Some(pp) = primary_player {
                    rescuer.owner == pp
                } else if !human_players.is_empty() {
                    human_players.contains(&rescuer.owner)
                } else {
                    true
                };
                if !allowed_rescuer {
                    continue;
                }
                if rescuer.pos.distance_sq_raw(neutral.pos) < NEUTRAL_RESCUE_RADIUS_SQ_RAW {
                    captures.push((neutral.id, rescuer.owner, rescuer.team));
                    break;
                }
            }
        }
        let any = !captures.is_empty();
        for (uid, owner, team) in captures {
            self.reassign_unit_owner_and_team(uid, owner, team, Some(events));
        }
        any
    }
}
