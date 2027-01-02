//! Zero-cheating Fog-of-War perception filter, fair scouted [`IntelMemory`], and 6 authentic
//! [`AiDifficulty`] levels for native Rusty Warfare AI.
//!
//! Every AI planner reads game state strictly through [`TeamPerception`]
//! so AI commanders NEVER peek at enemies, stealth units, submerged submarines, projectiles,
//! wrecks, or enemy extractors hidden in unrevealed fog-of-war.

use std::collections::{BTreeMap, BTreeSet};

use rw_sim::{
    ProjectileSnapshot, TeamFogSnapshot, UnitSimProfile, UnitSnapshot, WorldRenderSnapshot,
    WreckSnapshot,
};
use rw_types::{
    AI_INCOME_PCT_EASY, AI_INCOME_PCT_HARD, AI_INCOME_PCT_IMPOSSIBLE, AI_INCOME_PCT_MEDIUM,
    AI_INCOME_PCT_VERY_EASY, AI_INCOME_PCT_VERY_HARD, AiPosture, BakedRegistry, Fixed, FogMode,
    MoveDomain, ProjectileKind, TeamId, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx,
};
use serde::{Deserialize, Serialize};

/// Staleness horizon for remembered mobile enemy squads (`1,800` ticks = `30 s` at `60 Hz`).
pub const MOBILE_INTEL_DECAY_TICKS: u64 = 1_800;

/// Staleness horizon for remembered enemy structures (`5,400` ticks = `90 s` at `60 Hz`).
pub const STRUCTURE_INTEL_DECAY_TICKS: u64 = 5_400;

/// Maximum remembered enemy contacts retained in [`IntelMemory`].
const MAX_INTEL_CONTACTS: usize = 256;

/// Six native difficulty levels with per-tier income multipliers.
///
/// All tiers share the same visibility rules. The native commander also varies
/// decision cadence, technology goals and tactics across the six tiers.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum AiDifficulty {
    /// `6s / 3s / 12s` cadence, T1 focus, basic economy & immediate visible base threats only.
    VeryEasy,
    /// `4s / 2s / 8s` cadence, T1–T2 tech, visible enemy summary + expansion, simple attack-move.
    Easy,
    /// `2.5s / 1.2s / 5s` cadence, T1–T3 tech, full visible fog-fair context, flanking & abilities.
    #[default]
    Medium,
    /// `1.5s / 0.75s / 3.5s` cadence, full tech, fair `IntelMemory`, active scouting, counter-mix & nukes.
    Hard,
    /// `1.0s / 0.5s / 2.5s` cadence, rich fog-fair ratios, splash/anti-nuke awareness, rapid expansion.
    VeryHard,
    /// `0.75s / 0.4s / 2.0s` cadence, peak responsiveness, relentless fair scouting & optimal micro (0% cheating).
    Impossible,
}

impl AiDifficulty {
    /// All six difficulty levels in ascending order.
    pub const ALL: [Self; 6] = [
        Self::VeryEasy,
        Self::Easy,
        Self::Medium,
        Self::Hard,
        Self::VeryHard,
        Self::Impossible,
    ];

    /// Human-readable UI label for Skirmish Setup and HUD badges.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::VeryEasy => "Very Easy",
            Self::Easy => "Easy",
            Self::Medium => "Medium",
            Self::Hard => "Hard",
            Self::VeryHard => "Very Hard",
            Self::Impossible => "Impossible",
        }
    }

    /// Per-team AI income multiplier percentage (`100` = `1.0x` baseline).
    ///
    /// Unit stats never change and fog/pathing never cheats; income scales cleanly from `0.40x`
    /// (`VeryEasy`) to `1.00x` (`Medium`) up to `3.70x` (`Impossible`).
    #[must_use]
    pub const fn income_multiplier_pct(self) -> u16 {
        match self {
            Self::VeryEasy => AI_INCOME_PCT_VERY_EASY,
            Self::Easy => AI_INCOME_PCT_EASY,
            Self::Medium => AI_INCOME_PCT_MEDIUM,
            Self::Hard => AI_INCOME_PCT_HARD,
            Self::VeryHard => AI_INCOME_PCT_VERY_HARD,
            Self::Impossible => AI_INCOME_PCT_IMPOSSIBLE,
        }
    }

    /// Decision profile for stock tactics. The configured tier still determines income.
    pub(crate) const fn stock_decision_profile(self) -> Self {
        match self {
            Self::VeryEasy | Self::Easy | Self::Medium | Self::Hard => Self::Medium,
            Self::VeryHard | Self::Impossible => self,
        }
    }

    /// Only Impossible increases the size of late assault groups.
    #[must_use]
    pub const fn stock_assault_wave_size(self, wave: u32, naval: bool) -> usize {
        if naval {
            self.naval_attack_wave_size()
        } else if matches!(self, Self::Impossible) {
            Self::Impossible.assault_wave_size_for_wave(wave)
        } else {
            Self::Medium.assault_wave_size_for_wave(wave)
        }
    }

    /// Soft cap on extractors this difficulty expands toward.
    #[must_use]
    pub const fn max_extractors(self) -> usize {
        match self {
            Self::VeryEasy => 2,
            Self::Easy => 4,
            Self::Medium => 6,
            Self::Hard => 10,
            Self::VeryHard => 14,
            Self::Impossible => usize::MAX,
        }
    }

    /// Soft cap on production factories this difficulty constructs.
    #[must_use]
    pub const fn max_factories(self) -> usize {
        match self {
            Self::VeryEasy => 1,
            Self::Easy => 2,
            Self::Medium => 4,
            Self::Hard => 6,
            Self::VeryHard => 8,
            Self::Impossible => usize::MAX,
        }
    }

    /// Maximum parallel structure build orders dispatched per Loop 1 economy tick.
    #[must_use]
    pub const fn max_parallel_builds_per_tick(self) -> usize {
        match self {
            Self::VeryEasy | Self::Easy => 1,
            Self::Medium => 2,
            Self::Hard => 3,
            Self::VeryHard => 4,
            Self::Impossible => 6,
        }
    }

    /// Maximum parallel factory production queues dispatched per Loop 1 economy tick.
    #[must_use]
    pub const fn max_parallel_queues_per_tick(self) -> usize {
        match self {
            Self::VeryEasy => 1,
            Self::Easy => 2,
            Self::Medium => 3,
            Self::Hard => 5,
            Self::VeryHard => 8,
            Self::Impossible => usize::MAX,
        }
    }

    /// Early match grace period in `60 Hz` ticks before launching offensive attacks away from home.
    ///
    /// Home defense against visible threats within `home_radius` ALWAYS responds immediately
    /// regardless of this grace period.
    #[must_use]
    pub const fn first_attack_grace_ticks(self) -> u64 {
        match self {
            Self::VeryEasy => 7_200, // 2 min
            Self::Easy => 3_600,     // 1 min
            Self::Medium => 1_200,   // 20 s
            Self::Hard | Self::VeryHard | Self::Impossible => 0,
        }
    }

    /// Soft target on active friendly combat units (non-structure, non-builder mobile forces).
    ///
    /// The Medium target covers 50 land or air units and 12 naval units.
    /// The target rises with difficulty and is uncapped on Impossible.
    #[must_use]
    pub const fn max_combat_units(self) -> usize {
        match self {
            Self::VeryEasy => 10,
            Self::Easy => 24,
            Self::Medium => 62,
            Self::Hard => 140,
            Self::VeryHard => 260,
            Self::Impossible => usize::MAX,
        }
    }

    /// Target mobile builder count this difficulty maintains to utilize parallel construction.
    #[must_use]
    pub const fn target_builder_count(self) -> usize {
        match self {
            Self::VeryEasy => 1,
            Self::Easy => 2,
            Self::Medium => 3,
            Self::Hard => 4,
            Self::VeryHard => 5,
            Self::Impossible => 6,
        }
    }

    /// Soft cap on passive credit Fabricator structures this difficulty constructs.
    #[must_use]
    pub const fn max_fabricators(self) -> usize {
        match self {
            Self::VeryEasy => 0,
            Self::Easy => 1,
            Self::Medium => 3,
            Self::Hard => 5,
            Self::VeryHard => 8,
            Self::Impossible => 12,
        }
    }

    /// Minimum base combat wave size staged before launching offensive pushes into enemy territory.
    ///
    /// Home defense against visible threats near friendly structures always responds immediately.
    #[must_use]
    pub const fn min_attack_wave_size(self) -> usize {
        match self {
            Self::VeryEasy => 1,
            Self::Easy => 2,
            Self::Medium => 3,
            Self::Hard => 5,
            Self::VeryHard => 6,
            Self::Impossible => 8,
        }
    }

    /// Assault wave size for ground, air and hover squads increases with the wave count.
    ///
    /// - `VeryEasy`: `2 -> 3`
    /// - `Easy`: `3 -> 4`
    /// - `Medium`: `3 -> 5 -> 7` (increases at waves 2 and 5)
    /// - `Hard`: `4 -> 6 -> 8`
    /// - `VeryHard`: `5 -> 7 -> 10`
    /// - `Impossible`: `3 -> 5 -> 14 -> 18` (increases at waves 2, 5 and 25)
    #[must_use]
    pub const fn assault_wave_size_for_wave(self, attack_wave_count: u32) -> usize {
        match self {
            Self::VeryEasy => {
                if attack_wave_count < 2 {
                    2
                } else {
                    3
                }
            }
            Self::Easy => {
                if attack_wave_count < 2 {
                    3
                } else {
                    4
                }
            }
            Self::Medium => {
                if attack_wave_count < 2 {
                    3
                } else if attack_wave_count < 5 {
                    5
                } else {
                    7
                }
            }
            Self::Hard => {
                if attack_wave_count < 2 {
                    4
                } else if attack_wave_count < 5 {
                    6
                } else {
                    8
                }
            }
            Self::VeryHard => {
                if attack_wave_count < 2 {
                    5
                } else if attack_wave_count < 5 {
                    7
                } else {
                    10
                }
            }
            Self::Impossible => {
                if attack_wave_count < 2 {
                    3
                } else if attack_wave_count < 5 {
                    5
                } else if attack_wave_count < 25 {
                    14
                } else {
                    18
                }
            }
        }
    }

    /// Naval assault wave size (`5` normal vs `10` Impossible).
    #[must_use]
    pub const fn naval_attack_wave_size(self) -> usize {
        match self {
            Self::Impossible => 10,
            Self::VeryEasy | Self::Easy | Self::Medium | Self::Hard | Self::VeryHard => 5,
        }
    }

    /// Dedicated home-defense reserve squad size (`8` normal vs `10` Impossible).
    #[must_use]
    pub const fn defense_squad_size(self) -> usize {
        match self {
            Self::Impossible => 10,
            Self::VeryEasy | Self::Easy | Self::Medium | Self::Hard | Self::VeryHard => 8,
        }
    }

    /// Modulates RW wave sizing dynamically by Loop 3 [`AiPosture`]:
    /// - [`AiPosture::Turtle`][] -> `None` (defend-only, no offensive waves away from base)
    /// - [`AiPosture::Harass`][] -> `0.6x` (min `2`)
    /// - [`AiPosture::TimingPush`][] / [`AiPosture::AllIn`][] -> `1.2x`
    /// - All other postures -> `1.0x`
    #[must_use]
    pub const fn effective_assault_wave_size(
        self,
        attack_wave_count: u32,
        posture: AiPosture,
        is_naval: bool,
    ) -> Option<usize> {
        if matches!(posture, AiPosture::Turtle) {
            return None;
        }
        let base = if is_naval {
            self.naval_attack_wave_size()
        } else {
            self.assault_wave_size_for_wave(attack_wave_count)
        };
        let modulated = match posture {
            AiPosture::Harass => {
                let scaled = base.saturating_mul(3) / 5;
                if scaled < 2 { 2 } else { scaled }
            }
            AiPosture::TimingPush | AiPosture::AllIn => base.saturating_mul(6).div_ceil(5),
            _ => base,
        };
        Some(modulated)
    }

    /// Stock base reset interval and native secondary construction cooldown in `60 Hz` ticks (`270` normal vs `190` Impossible).
    #[must_use]
    pub const fn zone_build_cooldown_ticks(self) -> u64 {
        match self {
            Self::Impossible => 190,
            Self::VeryEasy | Self::Easy | Self::Medium | Self::Hard | Self::VeryHard => 270,
        }
    }

    /// Native per-zone anti-air turret cap (`3` normal vs `4` Impossible).
    #[must_use]
    pub const fn max_aa_turrets_per_zone(self) -> usize {
        match self {
            Self::Impossible => 4,
            Self::VeryEasy | Self::Easy | Self::Medium | Self::Hard | Self::VeryHard => 3,
        }
    }

    /// Native remote expansion zone cooldown in `60 Hz` ticks (`2,000` normal vs
    /// `400` Impossible = `5x` faster expansion on Impossible).
    #[must_use]
    pub const fn expansion_cooldown_ticks(self) -> u64 {
        match self {
            Self::Impossible => 400,
            Self::VeryEasy | Self::Easy | Self::Medium | Self::Hard | Self::VeryHard => 2_000,
        }
    }

    /// Whether this difficulty natively builds experimental factories & Tier-3 superunits
    /// (`VeryHard` and `Impossible` only).
    #[must_use]
    pub const fn allows_experimentals(self) -> bool {
        matches!(self, Self::VeryHard | Self::Impossible)
    }

    /// Experimental Factory eligibility depends on credits, difficulty and posture.
    /// - `VeryHard` / `Impossible`: `credits > 15,000` for 1st, `credits > 55,000` for 2nd.
    /// - `Hard`: late-game surplus `credits > 15,000` ONLY when Grand Strategy selects [`AiPosture::TechRush`].
    /// - `VeryEasy` / `Easy` / `Medium`: never.
    #[must_use]
    pub const fn allows_experimental_factory_in_context(
        self,
        posture: AiPosture,
        credits: i32,
        exp_factory_count: usize,
    ) -> bool {
        match self {
            Self::VeryHard | Self::Impossible => {
                if exp_factory_count == 0 {
                    credits > 15_000
                } else if exp_factory_count == 1 {
                    credits > 55_000
                } else {
                    false
                }
            }
            Self::Hard => {
                matches!(posture, AiPosture::TechRush) && exp_factory_count == 0 && credits > 15_000
            }
            Self::VeryEasy | Self::Easy | Self::Medium => false,
        }
    }

    /// Whether this difficulty can produce experimental superunits given Loop 3 posture, credits,
    /// and whether an Experimental Factory is already constructed.
    #[must_use]
    pub const fn allows_experimental_units_in_context(
        self,
        posture: AiPosture,
        credits: i32,
        has_exp_factory: bool,
    ) -> bool {
        match self {
            Self::VeryHard | Self::Impossible => true,
            Self::Hard => {
                has_exp_factory || (matches!(posture, AiPosture::TechRush) && credits > 15_000)
            }
            Self::VeryEasy | Self::Easy | Self::Medium => false,
        }
    }

    /// Whether this difficulty prioritizes layered turret and anti-nuke fortification awareness.
    #[must_use]
    pub const fn prioritizes_anti_nuke_and_defense(self) -> bool {
        matches!(self, Self::VeryHard | Self::Impossible)
    }

    /// Advances to the next higher difficulty level (wrapping `Impossible -> VeryEasy`).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::VeryEasy => Self::Easy,
            Self::Easy => Self::Medium,
            Self::Medium => Self::Hard,
            Self::Hard => Self::VeryHard,
            Self::VeryHard => Self::Impossible,
            Self::Impossible => Self::VeryEasy,
        }
    }

    /// Steps to the previous lower difficulty level (wrapping `VeryEasy -> Impossible`).
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::VeryEasy => Self::Impossible,
            Self::Easy => Self::VeryEasy,
            Self::Medium => Self::Easy,
            Self::Hard => Self::Medium,
            Self::VeryHard => Self::Hard,
            Self::Impossible => Self::VeryHard,
        }
    }

    /// Loop 1 (Economy & Builds) cadence in `60 Hz` ticks.
    #[must_use]
    pub const fn economy_cadence_ticks(self) -> u64 {
        match self {
            Self::VeryEasy => 360,  // 6.0 s
            Self::Easy => 240,      // 4.0 s
            Self::Medium => 150,    // 2.5 s
            Self::Hard => 90,       // 1.5 s
            Self::VeryHard => 60,   // 1.0 s
            Self::Impossible => 45, // 0.75 s
        }
    }

    /// Loop 2 (Squad Tactics & Micro) cadence in `60 Hz` ticks.
    #[must_use]
    pub const fn tactics_cadence_ticks(self) -> u64 {
        match self {
            Self::VeryEasy => 180,  // 3.0 s
            Self::Easy => 120,      // 2.0 s
            Self::Medium => 72,     // 1.2 s
            Self::Hard => 45,       // 0.75 s
            Self::VeryHard => 30,   // 0.5 s
            Self::Impossible => 24, // 0.4 s
        }
    }

    /// Loop 3 (Grand Strategy) cadence in `60 Hz` ticks.
    #[must_use]
    pub const fn strategy_cadence_ticks(self) -> u64 {
        match self {
            Self::VeryEasy => 720,   // 12.0 s
            Self::Easy => 480,       // 8.0 s
            Self::Medium => 300,     // 5.0 s
            Self::Hard => 210,       // 3.5 s
            Self::VeryHard => 150,   // 2.5 s
            Self::Impossible => 120, // 2.0 s
        }
    }

    /// Maximum technology tier this difficulty builds/produces (`1..=3`).
    #[must_use]
    pub const fn max_tech_tier(self) -> u8 {
        match self {
            Self::VeryEasy => 1,
            Self::Easy => 2,
            Self::Medium | Self::Hard | Self::VeryHard | Self::Impossible => 3,
        }
    }

    /// Whether this difficulty maintains fair scouted [`IntelMemory`] across fog re-cloaking.
    #[must_use]
    pub const fn uses_intel_memory(self) -> bool {
        matches!(self, Self::Hard | Self::VeryHard | Self::Impossible)
    }

    /// Whether this difficulty dispatches squads to scout genuinely unexplored fog sectors.
    #[must_use]
    pub const fn uses_active_scouting(self) -> bool {
        matches!(self, Self::Hard | Self::VeryHard | Self::Impossible)
    }

    /// Whether this difficulty utilizes `SafeFlank` routing and anti-splash scattering.
    #[must_use]
    pub const fn uses_flanking(self) -> bool {
        matches!(
            self,
            Self::Medium | Self::Hard | Self::VeryHard | Self::Impossible
        )
    }

    /// Whether this difficulty triggers unit combat abilities.
    #[must_use]
    pub const fn uses_abilities(self) -> bool {
        matches!(
            self,
            Self::Medium | Self::Hard | Self::VeryHard | Self::Impossible
        )
    }

    /// Whether this difficulty launches strategic nuclear silos (strictly at visible or scouted targets).
    #[must_use]
    pub const fn uses_nukes(self) -> bool {
        matches!(self, Self::Hard | Self::VeryHard | Self::Impossible)
    }

    /// Whether this difficulty executes structure upgrades and battlefield wreck reclaim.
    #[must_use]
    pub const fn uses_upgrades_and_reclaim(self) -> bool {
        !matches!(self, Self::VeryEasy)
    }
}

/// A single enemy contact observed fairly while visible, retained with staleness metadata.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RememberedContact {
    /// Observed enemy unit handle.
    pub unit_id: UnitId,
    /// Observed enemy prototype ID.
    pub unit_type: UnitTypeId,
    /// Enemy team identifier.
    pub team: TeamId,
    /// Last observed world position.
    pub pos: Vec2Fx,
    /// Last observed tile coordinate.
    pub tile: TilePos,
    /// Whether this contact is an immobile structure.
    pub is_structure: bool,
    /// Observed locomotion domain.
    pub move_domain: MoveDomain,
    /// Credit value of the observed unit/structure (for fair power estimation).
    pub cost_credits: u32,
    /// Simulation tick when this contact was most recently seen directly.
    pub last_seen_tick: Tick,
}

/// Unidentified enemy radar contact detected outside direct sight via `fog.radar`.
///
/// Intentionally exposes ONLY coarse position and locomotion domain — NEVER exact `unit_type`,
/// `UnitId`, HP, turret angle, or orders — matching authentic Watch Tower radar semantics.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RadarBlipContact {
    /// Fixed-point world position of the radar ping.
    pub pos: Vec2Fx,
    /// Coarse locomotion domain of the unidentified radar signature.
    pub domain: MoveDomain,
}

/// Strictly fair scouted enemy memory for one AI team (ZERO map-hacking).
///
/// Records ONLY enemy units and structures that the team's own units directly observed while
/// visible in fog-of-war. Stale contacts decay over time and are cleared immediately if a
/// friendly unit revisits their last-seen tile and confirms they are gone.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntelMemory {
    contacts: BTreeMap<UnitId, RememberedContact>,
}

impl IntelMemory {
    /// Creates an empty [`IntelMemory`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            contacts: BTreeMap::new(),
        }
    }

    /// Clears all remembered contacts.
    pub fn clear(&mut self) {
        self.contacts.clear();
    }

    /// Reconstructs an [`IntelMemory`] from a deterministic contact slice (bounded by `MAX_INTEL_CONTACTS`).
    #[must_use]
    pub fn from_contacts(contacts: impl IntoIterator<Item = RememberedContact>) -> Self {
        let mut map = BTreeMap::new();
        for contact in contacts.into_iter().take(MAX_INTEL_CONTACTS) {
            map.insert(contact.unit_id, contact);
        }
        Self { contacts: map }
    }

    /// Returns the number of currently remembered contacts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.contacts.len()
    }

    /// Returns `true` if no enemy contacts are currently remembered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.contacts.is_empty()
    }

    /// Iterates over all remembered contacts in deterministic [`UnitId`] order.
    pub fn contacts(&self) -> impl Iterator<Item = &RememberedContact> {
        self.contacts.values()
    }

    /// Purges any currently observed friendly unit IDs from remembered enemy contacts (`AIS009`),
    /// preventing captured or transferred units from lingering as ghost enemy intel.
    pub fn purge_friendly(&mut self, friendly_units: &[&UnitSnapshot]) {
        for &u in friendly_units {
            self.contacts.remove(&u.id);
        }
    }

    /// Purges friendly unit IDs plus non-structure contacts sitting on top of loaded friendly
    /// transports (transferred/captured carriers with embarked passengers, `RC3300`).
    pub fn purge_friendly_in_snapshot(
        &mut self,
        friendly_units: &[&UnitSnapshot],
        tile_size: Fixed,
    ) {
        self.purge_friendly(friendly_units);
        let radius = tile_size.saturating_mul(Fixed::from_ratio(5, 2)); // 2.5 tiles
        let r_raw = i128::from(radius.to_raw()).unsigned_abs();
        let radius_sq = r_raw * r_raw;
        let loaded_transports: Vec<Vec2Fx> = friendly_units
            .iter()
            .filter(|u| u.passenger_count > 0)
            .map(|u| u.pos)
            .collect();
        if !loaded_transports.is_empty() {
            self.contacts.retain(|_, contact| {
                contact.is_structure
                    || !loaded_transports
                        .iter()
                        .any(|&tpos| dist_sq_i128(contact.pos, tpos) <= radius_sq)
            });
        }
    }

    /// Updates memory strictly from currently visible enemies and the team's active `visible` bitset.
    #[expect(
        clippy::too_many_arguments,
        reason = "updates remembered contacts from snapshot geometry, team fog bitset, and visible enemies"
    )]
    pub fn update(
        &mut self,
        now: Tick,
        map_width: u16,
        map_height: u16,
        tile_size: Fixed,
        my_fog: Option<&TeamFogSnapshot>,
        visible_enemies: &[&UnitSnapshot],
        registry: &BakedRegistry,
    ) {
        let mut seen_now = BTreeSet::new();
        for &enemy in visible_enemies {
            if enemy.team == rw_sim::world::NEUTRAL_TEAM
                || my_fog.is_some_and(|f| !hostile(f.team, enemy.team))
            {
                continue;
            }
            seen_now.insert(enemy.id);
            let cost_credits = registry.unit(enemy.unit_type).map_or(100_u32, |p| {
                u32::try_from(p.cost_credits.max(100)).unwrap_or(100)
            });
            let tile = TilePos::from_world(enemy.pos, tile_size);
            self.contacts.insert(
                enemy.id,
                RememberedContact {
                    unit_id: enemy.id,
                    unit_type: enemy.unit_type,
                    team: enemy.team,
                    pos: enemy.pos,
                    tile,
                    is_structure: enemy.is_structure,
                    move_domain: enemy.move_domain,
                    cost_credits,
                    last_seen_tick: now,
                },
            );
        }

        // Remove remembered contacts whose tile is currently under live vision (revisited & empty)
        // or whose observation age exceeded the staleness decay window.
        self.contacts.retain(|id, contact| {
            if contact.team == rw_sim::world::NEUTRAL_TEAM
                || my_fog.is_some_and(|f| !hostile(f.team, contact.team))
            {
                return false;
            }
            if seen_now.contains(id) {
                return true;
            }
            let age = now.0.saturating_sub(contact.last_seen_tick.0);
            let max_age = if contact.is_structure {
                STRUCTURE_INTEL_DECAY_TICKS
            } else {
                MOBILE_INTEL_DECAY_TICKS
            };
            if age > max_age {
                return false;
            }
            // If we currently have direct vision of the remembered tile and the unit isn't
            // in `visible_enemies`, we confirmed it moved or was destroyed! Fail closed when
            // `my_fog` is absent so remembered contacts are preserved instead of wiped.
            let tile_currently_visible = my_fog.is_some_and(|fog| {
                fog.reveal_all || fog_tile_bit(&fog.visible, map_width, map_height, contact.tile)
            });
            !tile_currently_visible
        });

        // Bound total memory size by evicting the oldest non-structure contacts first.
        while self.contacts.len() > MAX_INTEL_CONTACTS {
            let oldest = self
                .contacts
                .iter()
                .min_by_key(|(_, c)| (c.is_structure, c.last_seen_tick.0, c.unit_id))
                .map(|(&id, _)| id);
            if let Some(evict_id) = oldest {
                self.contacts.remove(&evict_id);
            } else {
                break;
            }
        }
    }
}

/// Strictly fog-fair per-team view of a [`WorldRenderSnapshot`].
///
/// Guarantees ZERO fog or stealth map-hacking for all AI planners while honoring
/// `TeamFogSnapshot::reveal_all` (`FogMode::None` / `SandboxRevealFog`), direct-sight
/// submerged submarine parity, and unidentified Watch Tower [`RadarBlipContact`] pings.
#[derive(Clone, Debug)]
pub struct TeamPerception<'a> {
    /// Viewing team identifier.
    pub team: TeamId,
    /// `true` when `snapshot.fog` enforces fog-of-war for `team` (`!reveal_all`).
    pub fog_active: bool,
    /// All living friendly units and structures belonging to `team`.
    pub friendly_units: Vec<&'a UnitSnapshot>,
    /// Strictly visible enemy units and structures (passes `fog.visible`/`reveal_all` AND stealth detection).
    pub visible_enemies: Vec<&'a UnitSnapshot>,
    /// Unidentified enemy radar contacts outside direct sight (from `fog.radar`, excluding
    /// cloaked stealth units and submerged submarines).
    pub radar_blips: Vec<RadarBlipContact>,
    /// Subset of [`Self::radar_blips`] excluding units already tracked in [`Self::remembered_enemies`]
    /// so threat/air counts never double-count remembered contacts (`RC1335`).
    pub unremembered_radar_blips: Vec<RadarBlipContact>,
    /// Strictly visible enemy projectiles (`fog.visible` or `reveal_all` at projectile position).
    pub visible_enemy_projectiles: Vec<&'a ProjectileSnapshot>,
    /// Strictly visible battlefield wrecks (`fog.visible` or `reveal_all` at wreck position).
    pub visible_wrecks: Vec<&'a WreckSnapshot>,
    /// Fairly remembered enemy contacts that are currently out of live vision (populated only when
    /// `intel_memory` is provided).
    pub remembered_enemies: Vec<RememberedContact>,
    // Cache each known site's layout once per snapshot. No hidden enemy
    // positions participate in either build planning or resource claims.
    pub(crate) known_sites: Vec<(rw_sim::StructureLayout, TilePos)>,
    /// Unexplored coarse map sector anchor tiles (strictly from `fog.explored`) for active scouting.
    pub unexplored_sectors: Vec<TilePos>,
    /// Percentage of map tiles explored by `team` (`0..=100`).
    pub explored_pct: u8,
}

impl<'a> TeamPerception<'a> {
    /// Builds a strictly fog-fair [`TeamPerception`] for `team` from `snapshot`, optionally
    /// updating and consulting fair scouted [`IntelMemory`].
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "builds fog-fair friendly, enemy, radar blip, projectile, wreck, intel memory, and exploration perception in one pass"
    )]
    pub fn from_snapshot(
        snapshot: &'a WorldRenderSnapshot,
        team: TeamId,
        registry: &BakedRegistry,
        intel_memory: Option<&mut IntelMemory>,
    ) -> Self {
        let my_fog = snapshot.fog.iter().find(|f| f.team == team);
        let fog_active = my_fog.is_none_or(|f| !f.reveal_all);

        let friendly_units: Vec<_> = snapshot.units.iter().filter(|u| u.team == team).collect();

        let friendly_anchor = compute_friendly_centroid(
            &friendly_units,
            snapshot.map_width,
            snapshot.map_height,
            snapshot.tile_size,
        );

        let mut visible_enemies: Vec<&'a UnitSnapshot> = Vec::new();
        let mut radar_blips_ranked: Vec<(u128, RadarBlipContact)> = Vec::new();
        for unit in &snapshot.units {
            if !hostile(team, unit.team) {
                continue;
            }
            if is_enemy_unit_visible(
                unit,
                snapshot.map_width,
                snapshot.map_height,
                snapshot.tile_size,
                my_fog,
            ) {
                visible_enemies.push(unit);
            } else if let Some(fog) = my_fog
                && !fog.reveal_all
                && !unit.is_stealth
                && !unit.is_submerged
            {
                let tile = TilePos::from_world(unit.pos, snapshot.tile_size);
                if fog_tile_bit(&fog.radar, snapshot.map_width, snapshot.map_height, tile) {
                    radar_blips_ranked.push((
                        dist_sq_i128(unit.pos, friendly_anchor),
                        RadarBlipContact {
                            pos: unit.pos,
                            domain: unit.move_domain,
                        },
                    ));
                }
            }
        }
        // Eliminate Team 0 / arena insertion-order targeting bias across 2-10p FFA & team games:
        // order visible enemies and radar blips deterministically by proximity to our base centroid
        // without using hidden `UnitId` identities as radar tie-breakers.
        visible_enemies.sort_by_key(|u| (dist_sq_i128(u.pos, friendly_anchor), u.id));
        radar_blips_ranked
            .sort_by_key(|(d2, blip)| (*d2, blip.pos.x.to_raw(), blip.pos.y.to_raw(), blip.domain));

        let visible_enemy_projectiles: Vec<&'a ProjectileSnapshot> = if let Some(tf) = my_fog {
            let hostile_projs: Vec<&'a ProjectileSnapshot> = snapshot
                .projectiles
                .iter()
                .filter(|p| hostile(team, p.team))
                .collect();
            if hostile_projs.is_empty() {
                Vec::new()
            } else {
                let mut needed_shooters: BTreeSet<UnitId> = BTreeSet::new();
                for p in &hostile_projs {
                    needed_shooters.insert(p.source);
                }
                let mut shooters: BTreeMap<UnitId, &'a UnitSnapshot> = BTreeMap::new();
                for u in &snapshot.units {
                    if needed_shooters.contains(&u.id) {
                        shooters.insert(u.id, u);
                    }
                }
                hostile_projs
                    .into_iter()
                    .filter(|p| is_hostile_projectile_visible(snapshot, tf, p, &shooters))
                    .collect()
            }
        } else {
            Vec::new()
        };

        let visible_wrecks: Vec<&'a WreckSnapshot> = snapshot
            .wrecks
            .iter()
            .filter(|w| {
                if w.remaining_credits <= 0 {
                    return false;
                }
                let tile = TilePos::from_world(w.pos, snapshot.tile_size);
                my_fog.is_some_and(|fog| {
                    fog.reveal_all
                        || fog_tile_bit(&fog.visible, snapshot.map_width, snapshot.map_height, tile)
                })
            })
            .collect();

        let mut remembered_enemies = if let Some(mem) = intel_memory {
            mem.purge_friendly_in_snapshot(&friendly_units, snapshot.tile_size);
            mem.update(
                snapshot.tick,
                snapshot.map_width,
                snapshot.map_height,
                snapshot.tile_size,
                my_fog,
                &visible_enemies,
                registry,
            );
            let visible_enemy_ids: BTreeSet<UnitId> =
                visible_enemies.iter().map(|ve| ve.id).collect();
            mem.contacts()
                .filter(|c| !visible_enemy_ids.contains(&c.unit_id))
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        remembered_enemies.sort_by_key(|c| {
            (
                !c.is_structure,
                dist_sq_i128(c.pos, friendly_anchor),
                c.unit_id,
            )
        });
        let radar_blips: Vec<RadarBlipContact> = radar_blips_ranked
            .into_iter()
            .map(|(_, blip)| blip)
            .collect();
        // RC1335: Keep full `radar_blips` for radar display/scouting while tracking
        // `unremembered_radar_blips` separately via strictly fog-fair spatial + domain matching
        // (<= 3 tiles, 1-to-1) so unidentified radar pings never leak hidden `UnitId` identity.
        let match_radius_raw = i128::from(
            snapshot
                .tile_size
                .max(Fixed::ONE)
                .saturating_mul(Fixed::from_int(3))
                .to_raw(),
        )
        .unsigned_abs();
        let match_radius_sq = match_radius_raw.saturating_mul(match_radius_raw);
        let mut matched_remembered = vec![false; remembered_enemies.len()];
        let mut unremembered_radar_blips: Vec<RadarBlipContact> =
            Vec::with_capacity(radar_blips.len());
        for &blip in &radar_blips {
            let best_match = remembered_enemies
                .iter()
                .enumerate()
                .filter(|(idx, c)| {
                    !matched_remembered[*idx]
                        && c.move_domain == blip.domain
                        && dist_sq_i128(c.pos, blip.pos) <= match_radius_sq
                })
                .min_by_key(|(idx, c)| (dist_sq_i128(c.pos, blip.pos), *idx))
                .map(|(idx, _)| idx);
            if let Some(idx) = best_match {
                matched_remembered[idx] = true;
            } else {
                unremembered_radar_blips.push(blip);
            }
        }

        let mut layout_cache: BTreeMap<UnitTypeId, rw_sim::StructureLayout> = BTreeMap::new();
        let mut site = |ty, pos| {
            let layout = *layout_cache.entry(ty).or_insert_with(|| {
                registry.unit(ty).map_or_else(
                    || rw_sim::StructureLayout::centered([1, 1]),
                    |p| {
                        let requires_node = p.traits.requires_resource_node.unwrap_or_else(|| {
                            UnitSimProfile::derive_from_proto_in_registry(p, registry)
                                .requires_resource_node
                        });
                        rw_sim::StructureLayout::for_unit(p, requires_node)
                    },
                )
            });
            (layout, layout.anchor_at(pos, snapshot.tile_size))
        };
        let mut known_sites = Vec::new();
        for &u in friendly_units.iter().chain(&visible_enemies) {
            if u.is_structure
                || (u.is_deployed
                    && registry
                        .unit(u.unit_type)
                        .is_some_and(|p| p.traits.footprint_tiles.is_some()))
            {
                known_sites.push(site(u.unit_type, u.pos));
            }
        }
        if let Some(fog) = my_fog {
            for u in &snapshot.units {
                if u.team == rw_sim::world::NEUTRAL_TEAM
                    && (u.is_structure
                        || registry
                            .unit(u.unit_type)
                            .is_some_and(|p| p.traits.footprint_tiles.is_some()))
                    && (fog.reveal_all
                        || fog_tile_bit(
                            &fog.visible,
                            snapshot.map_width,
                            snapshot.map_height,
                            TilePos::from_world(u.pos, snapshot.tile_size),
                        ))
                {
                    known_sites.push(site(u.unit_type, u.pos));
                }
            }
        }
        for c in &remembered_enemies {
            if c.is_structure {
                known_sites.push(site(c.unit_type, c.pos));
            }
        }

        let (unexplored_sectors, explored_pct) =
            compute_exploration_sectors(snapshot.map_width, snapshot.map_height, my_fog);

        Self {
            team,
            fog_active,
            friendly_units,
            visible_enemies,
            radar_blips,
            unremembered_radar_blips,
            visible_enemy_projectiles,
            visible_wrecks,
            remembered_enemies,
            known_sites,
            unexplored_sectors,
            explored_pct,
        }
    }

    /// Lightweight strictly fog-fair [`TeamPerception`] for [`crate::MicroAssist`]: skips
    /// unused exploration-sector bitset scanning, projectiles, wrecks, and radar blips (`P2AH-014`).
    #[must_use]
    pub(crate) fn from_snapshot_for_micro(
        snapshot: &'a WorldRenderSnapshot,
        team: TeamId,
        registry: &BakedRegistry,
    ) -> Self {
        let my_fog = snapshot.fog.iter().find(|f| f.team == team);
        let fog_active = my_fog.is_none_or(|f| !f.reveal_all);

        let friendly_units: Vec<_> = snapshot.units.iter().filter(|u| u.team == team).collect();
        let mut visible_enemies: Vec<&'a UnitSnapshot> = Vec::new();
        for unit in &snapshot.units {
            if hostile(team, unit.team)
                && is_enemy_unit_visible(
                    unit,
                    snapshot.map_width,
                    snapshot.map_height,
                    snapshot.tile_size,
                    my_fog,
                )
            {
                visible_enemies.push(unit);
            }
        }

        let mut layout_cache: BTreeMap<UnitTypeId, rw_sim::StructureLayout> = BTreeMap::new();
        let mut site = |ty, pos| {
            let layout = *layout_cache.entry(ty).or_insert_with(|| {
                registry.unit(ty).map_or_else(
                    || rw_sim::StructureLayout::centered([1, 1]),
                    |p| {
                        let requires_node = p.traits.requires_resource_node.unwrap_or_else(|| {
                            UnitSimProfile::derive_from_proto_in_registry(p, registry)
                                .requires_resource_node
                        });
                        rw_sim::StructureLayout::for_unit(p, requires_node)
                    },
                )
            });
            (layout, layout.anchor_at(pos, snapshot.tile_size))
        };
        let mut known_sites = Vec::new();
        for &u in friendly_units.iter().chain(&visible_enemies) {
            if u.is_structure
                || (u.is_deployed
                    && registry
                        .unit(u.unit_type)
                        .is_some_and(|p| p.traits.footprint_tiles.is_some()))
            {
                known_sites.push(site(u.unit_type, u.pos));
            }
        }
        if let Some(fog) = my_fog {
            for u in &snapshot.units {
                if u.team == rw_sim::world::NEUTRAL_TEAM
                    && (u.is_structure
                        || registry
                            .unit(u.unit_type)
                            .is_some_and(|p| p.traits.footprint_tiles.is_some()))
                    && (fog.reveal_all
                        || fog_tile_bit(
                            &fog.visible,
                            snapshot.map_width,
                            snapshot.map_height,
                            TilePos::from_world(u.pos, snapshot.tile_size),
                        ))
                {
                    known_sites.push(site(u.unit_type, u.pos));
                }
            }
        }

        Self {
            team,
            fog_active,
            friendly_units,
            visible_enemies,
            radar_blips: Vec::new(),
            unremembered_radar_blips: Vec::new(),
            visible_enemy_projectiles: Vec::new(),
            visible_wrecks: Vec::new(),
            remembered_enemies: Vec::new(),
            known_sites,
            unexplored_sectors: Vec::new(),
            explored_pct: 0,
        }
    }

    /// Whether a known structure's solid footprint covers this resource cell.
    ///
    /// Matches resource-pool placement rules: wrecks auto-clear and
    /// neighboring buildings' exit padding do not claim an unoccupied resource deposit.
    #[must_use]
    pub fn is_resource_node_known_claimed(&self, node: TilePos, _tile_size: Fixed) -> bool {
        self.known_sites
            .iter()
            .any(|(layout, anchor)| layout.occupied(*anchor).contains(node))
    }

    /// Physical occupancy, without construction-only exit clearance.
    #[must_use]
    pub fn is_tile_known_blocked(&self, tile: TilePos, tile_size: Fixed) -> bool {
        self.known_sites
            .iter()
            .any(|(layout, anchor)| layout.occupied(*anchor).contains(tile))
            || self
                .visible_wrecks
                .iter()
                .any(|w| TilePos::from_world(w.pos, tile_size) == tile)
    }
}

/// Reads a single tile bit from a packed `u64` [`TeamFogSnapshot`] bitset (`explored`/`visible`/`radar`).
#[must_use]
pub fn fog_tile_bit(bitset: &[u64], map_width: u16, map_height: u16, tile: TilePos) -> bool {
    if tile.x < 0 || tile.y < 0 {
        return false;
    }
    let Ok(x) = usize::try_from(tile.x) else {
        return false;
    };
    let Ok(y) = usize::try_from(tile.y) else {
        return false;
    };
    let w = usize::from(map_width);
    let h = usize::from(map_height);
    if x >= w || y >= h {
        return false;
    }
    let idx = y.saturating_mul(w).saturating_add(x);
    let word = idx / 64;
    let bit = idx % 64;
    bitset
        .get(word)
        .is_some_and(|w_val| (w_val & (1_u64 << bit)) != 0)
}

fn is_hostile_projectile_visible(
    snapshot: &WorldRenderSnapshot,
    tf: &TeamFogSnapshot,
    proj: &ProjectileSnapshot,
    shooters: &BTreeMap<UnitId, &UnitSnapshot>,
) -> bool {
    if matches!(proj.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke)
        || tf.explicit_reveal_all
    {
        return true;
    }

    let tile_vis = |bitset: &[u64], pos: Vec2Fx| -> bool {
        let tile = TilePos::from_world(pos, snapshot.tile_size);
        fog_tile_bit(bitset, snapshot.map_width, snapshot.map_height, tile)
    };

    if let Some(&shooter) = shooters.get(&proj.source) {
        if shooter.is_stealth {
            if !tile_vis(&tf.stealth_detect, shooter.pos) {
                return false;
            }
        } else if shooter.is_submerged
            && tf.fog_mode != FogMode::None
            && !tile_vis(&tf.visible, shooter.pos)
        {
            return false;
        }
    } else if proj.source_stealth {
        if !tile_vis(&tf.stealth_detect, proj.source_pos) {
            return false;
        }
    } else if proj.source_submerged
        && tf.fog_mode != FogMode::None
        && !tile_vis(&tf.visible, proj.source_pos)
    {
        return false;
    }

    if tf.fog_mode == FogMode::None {
        return true;
    }
    let is_beam = matches!(proj.kind, ProjectileKind::Beam | ProjectileKind::InstantHit);
    let pos_vis = tile_vis(&tf.visible, proj.pos) || tile_vis(&tf.visible, proj.prev_pos);
    let target_vis = is_beam && tile_vis(&tf.visible, proj.target_pos);
    pos_vis || target_vis
}

fn hostile(viewer: TeamId, other: TeamId) -> bool {
    viewer != other && viewer != rw_sim::world::NEUTRAL_TEAM && other != rw_sim::world::NEUTRAL_TEAM
}

fn is_enemy_unit_visible(
    enemy: &UnitSnapshot,
    map_width: u16,
    map_height: u16,
    tile_size: Fixed,
    my_fog: Option<&TeamFogSnapshot>,
) -> bool {
    let tile = TilePos::from_world(enemy.pos, tile_size);

    let Some(fog) = my_fog else { return false };
    // Detection is stamped on tiles. Reconstructing circles from detector positions can
    // disclose a cloaked unit just beyond the stamped edge.
    if enemy.is_stealth {
        return fog.explicit_reveal_all
            || fog_tile_bit(&fog.stealth_detect, map_width, map_height, tile);
    }
    fog.reveal_all || fog_tile_bit(&fog.visible, map_width, map_height, tile)
}

fn compute_exploration_sectors(
    map_width: u16,
    map_height: u16,
    my_fog: Option<&TeamFogSnapshot>,
) -> (Vec<TilePos>, u8) {
    let Some(fog) = my_fog else {
        return (Vec::new(), 0);
    };
    if fog.reveal_all || fog.explored.is_empty() || map_width < 4 || map_height < 4 {
        return (Vec::new(), 100);
    }

    let total_tiles = usize::from(map_width).saturating_mul(usize::from(map_height));
    let mut explored_bits: u64 = 0;
    for &word in &fog.explored {
        explored_bits = explored_bits.saturating_add(u64::from(word.count_ones()));
    }
    let total_u64 = u64::try_from(total_tiles).unwrap_or(1).max(1);
    let explored_pct =
        u8::try_from((explored_bits.saturating_mul(100) / total_u64).min(100)).unwrap_or(100);

    // Scale scouting sector grid with map dimensions (`4x4` on <=128 maps up to `10x10` on
    // `330x330`/`350x350` maps) so large maps receive thorough sector coverage.
    let w = i32::from(map_width);
    let h = i32::from(map_height);
    let grid_x: i32 = (w / 32).clamp(4, 10);
    let grid_y: i32 = (h / 32).clamp(4, 10);
    let mut unexplored = Vec::new();
    let sym_coord = |idx: i32, grid: i32, dim: i32| -> i32 {
        let max_c = (dim - 3).max(2);
        let mirror_idx = grid - 1 - idx;
        match idx.cmp(&mirror_idx) {
            std::cmp::Ordering::Less => {
                (((idx * 2 + 1) * (dim - 1) + grid) / (grid * 2)).clamp(2, max_c)
            }
            std::cmp::Ordering::Greater => {
                let m = (((mirror_idx * 2 + 1) * (dim - 1) + grid) / (grid * 2)).clamp(2, max_c);
                (dim - 1 - m).clamp(2, max_c)
            }
            std::cmp::Ordering::Equal => ((dim - 1) / 2).clamp(2, max_c),
        }
    };
    for sy in 0..grid_y {
        let cy = sym_coord(sy, grid_y, h);
        for sx in 0..grid_x {
            let cx = sym_coord(sx, grid_x, w);
            let tile = TilePos::new(cx, cy);
            if !fog_tile_bit(&fog.explored, map_width, map_height, tile) {
                unexplored.push(tile);
            }
        }
    }

    (unexplored, explored_pct)
}

fn dist_sq_i128(a: Vec2Fx, b: Vec2Fx) -> u128 {
    let dx = (i128::from(a.x.to_raw()) - i128::from(b.x.to_raw())).unsigned_abs();
    let dy = (i128::from(a.y.to_raw()) - i128::from(b.y.to_raw())).unsigned_abs();
    dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
}

fn compute_friendly_centroid(
    friendly_units: &[&UnitSnapshot],
    map_width: u16,
    map_height: u16,
    tile_size: Fixed,
) -> Vec2Fx {
    let mut sum_x: i128 = 0;
    let mut sum_y: i128 = 0;
    let mut count: i128 = 0;

    // Prefer friendly structure centroid (base core) so distant scouts don't skew base proximity.
    for u in friendly_units {
        if u.is_structure {
            sum_x += i128::from(u.pos.x.to_raw());
            sum_y += i128::from(u.pos.y.to_raw());
            count += 1;
        }
    }
    if count == 0 {
        for u in friendly_units {
            sum_x += i128::from(u.pos.x.to_raw());
            sum_y += i128::from(u.pos.y.to_raw());
            count += 1;
        }
    }
    if count > 0 {
        let avg_x =
            i32::try_from((sum_x / count).clamp(i128::from(i32::MIN), i128::from(i32::MAX)))
                .unwrap_or(0);
        let avg_y =
            i32::try_from((sum_y / count).clamp(i128::from(i32::MIN), i128::from(i32::MAX)))
                .unwrap_or(0);
        return Vec2Fx::new(Fixed::from_raw(avg_x), Fixed::from_raw(avg_y));
    }

    TilePos::new(i32::from(map_width / 2), i32::from(map_height / 2)).to_world_center(tile_size)
}
