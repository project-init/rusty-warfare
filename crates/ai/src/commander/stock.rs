//! Stock scheduling and recruitment are opt-in. Both modes deliberately use the
//! deterministic, fog-limited role picker and shared savings policy. There is no
//! random replacement of lower-ranked candidates or unrestricted resource scan.

use super::{
    AiDifficulty, CatalogEntry, Deserialize, EconomyStatus, FactoryKind, Fixed, LandIslandMask,
    MoveDomain, PlayerId, RegistryCatalog, Routes, Serialize, Tick, TilePos, UnitId, UnitSnapshot,
    UnitTypeId, classify_factory, tile_dist_sq,
};
use std::collections::BTreeMap;

const fn default_upgrade_rng_state() -> u64 {
    0x9E37_79B9_7F4A_7C15
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StockPlanner {
    pub bases: Vec<Base>,
    next_id: u32,
    last_service: u64,
    last_expansion_service: u64,
    expansion_remaining: u64,
    pub defenders: Vec<UnitId>,
    pub assaults: Vec<Assault>,
    #[serde(deserialize_with = "super::deserialize_required_option")]
    last_recruitment: Option<Tick>,
    frozen_offset: u64,
    #[serde(deserialize_with = "super::deserialize_required_option")]
    last_frozen_tick: Option<Tick>,
    upgrade_rng_state: u64,
    /// Classic `900t` post-upgrade cooldown expiry in effective ticks (`P2AH-027`).
    upgrade_cooldown_until: u64,
    /// Last effective tick when a stock upgrade was issued (for the `$4,100`/`2400t` drought
    /// gate; `P2AH-027`).
    last_upgrade_tick: u64,
}

impl Default for StockPlanner {
    fn default() -> Self {
        Self {
            bases: Vec::new(),
            next_id: 0,
            last_service: 0,
            last_expansion_service: 0,
            expansion_remaining: 0,
            defenders: Vec::new(),
            assaults: Vec::new(),
            last_recruitment: None,
            frozen_offset: 0,
            last_frozen_tick: None,
            upgrade_rng_state: default_upgrade_rng_state(),
            upgrade_cooldown_until: 0,
            last_upgrade_tick: 0,
        }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Base {
    pub anchor: TilePos,
    id: u32,
    /// Primary home base flag (radius `21`) so replacing an overrun base 1 keeps primary radius
    /// (`P2AH-065`).
    is_primary: bool,
    work: u64,
    remaining: u64,
    pub priority: u16,
    pending: bool,
    establishing: u64,
    absent: u64,
    pub buildings: usize,
    pub due: bool,
}

#[derive(Clone, Copy, Default)]
struct Activity {
    builders: usize,
    enemies: usize,
}

impl Base {
    fn contains(&self, tile: TilePos) -> bool {
        let radius = if self.is_primary || self.id == 1 {
            21
        } else {
            18
        };
        tile_dist_sq(tile, self.anchor) < radius * radius
    }

    fn service(&mut self, tier: AiDifficulty, activity: Activity) {
        let elapsed = std::mem::take(&mut self.work);
        if activity.builders == 0 && self.buildings == 0 {
            let rate = match activity.enemies {
                0..=2 => 1,
                3..=5 => 3,
                _ => 7,
            };
            self.absent = self.absent.saturating_add(elapsed.saturating_mul(rate));
        } else {
            self.absent = self.absent.saturating_sub(elapsed);
        }
        if self.pending
            && ((activity.builders > 0 && self.buildings > 0)
                || (self.buildings > 5 && activity.enemies == 0))
        {
            self.establishing += elapsed;
            self.pending = self.establishing <= 2000;
        }
        self.remaining = self.remaining.saturating_sub(elapsed);
        if self.remaining == 0 {
            self.due = true;
            // The previous selection controls this reset, even without an idle builder.
            self.remaining = tier.zone_build_cooldown_ticks()
                + u64::from(self.id % 15)
                + 180 * u64::from(self.priority < 20)
                + 180 * u64::from(self.priority < 8);
        }
    }

    pub fn failed(&mut self) {
        self.remaining = self.remaining.saturating_sub(120);
    }
}

// Selection remains deterministic. The selected family's local and global counts
// determine the priority band used by the next stock clock reset.
#[derive(Default)]
pub(super) struct BuildingCounts(BTreeMap<UnitTypeId, (usize, usize)>);

impl BuildingCounts {
    pub fn add(&mut self, id: UnitTypeId, local: bool) {
        let counts = self.0.entry(id).or_default();
        counts.0 += 1;
        counts.1 += usize::from(local);
    }

    pub fn local(&self, id: UnitTypeId) -> usize {
        self.0.get(&id).map_or(0, |&(_, local)| local)
    }

    pub fn priority(
        &self,
        entry: &CatalogEntry,
        status: EconomyStatus,
        catalog: &RegistryCatalog,
    ) -> u16 {
        let (global, local) = self
            .0
            .get(&catalog.family(entry.id))
            .copied()
            .unwrap_or_default();
        let empty = u16::from(local == 0);
        if entry.is_experimental_factory() {
            status.experimental_factory_priority()
        } else if entry.is_extractor {
            match local {
                0 => 98,
                1 => 55,
                _ => 40,
            }
        } else if entry.is_factory {
            let (first, base, weight) = match classify_factory(entry, catalog) {
                FactoryKind::Land => (80, 46, 2),
                FactoryKind::Naval => (30, 10, 2),
                FactoryKind::Air => (48, 29, 1),
                _ => return 5 + 4 * empty,
            };
            if global == 0 {
                first
            } else {
                u16::try_from(base / (global + weight * local)).unwrap_or_default()
            }
        } else if entry.is_turret {
            22 + 17 * empty
        } else if entry.is_fabricator {
            3 + 4 * empty + 10 * u16::from(global == 0)
        } else {
            5 + 4 * empty
        }
    }
}

impl StockPlanner {
    /// Clears alliance-scoped bases, defenders, and assault groups when rebinding to a new team
    /// after `SandboxCycleAlliance`, while preserving freeze clocks, upgrade RNG, and cooldowns
    /// (`P4AH-008`).
    pub fn reset_for_team_change(&mut self) {
        self.bases.clear();
        self.defenders.clear();
        self.assaults.clear();
        self.last_recruitment = None;
    }

    /// Accumulates skipped freeze ticks so thawed stock clocks and assault timers never replay
    /// skipped freeze time (`RC1346`, `P2AH-061`).
    pub const fn record_frozen_tick(&mut self, tick: Option<Tick>) {
        if let Some(now) = tick {
            if let Some(previous) = self.last_frozen_tick {
                if now.0 <= previous.0 {
                    return;
                }
                self.frozen_offset = self
                    .frozen_offset
                    .saturating_add(now.0.saturating_sub(previous.0));
            } else {
                self.frozen_offset = self.frozen_offset.saturating_add(1);
            }
            self.last_frozen_tick = Some(now);
        } else {
            self.last_frozen_tick = None;
            self.frozen_offset = self.frozen_offset.saturating_add(1);
        }
    }

    /// Accumulates an exact remaining freeze gap on thaw (`P2AH-061`, `P3AH-008`).
    pub const fn add_frozen_gap(&mut self, delta_ticks: u64) {
        self.frozen_offset = self.frozen_offset.saturating_add(delta_ticks);
        self.last_frozen_tick = None;
    }

    /// Undoes the entry `+1` when unfrozen on the exact same tick the freeze was recorded (`P3AH-008`).
    pub const fn undo_frozen_tick(&mut self) {
        self.frozen_offset = self.frozen_offset.saturating_sub(1);
        self.last_frozen_tick = None;
    }

    /// Clears the active freeze-tick cursor when thawing.
    pub const fn clear_frozen_cursor(&mut self) {
        self.last_frozen_tick = None;
    }

    pub(crate) const fn effective_tick(&self, now: Tick) -> Tick {
        Tick(now.0.saturating_sub(self.frozen_offset))
    }

    /// Classic stock upgrade cooldown (`900t`) and `$4,100`/`2400t` drought gate
    /// (`P2AH-027`).
    pub(crate) const fn upgrade_ready(&self, now: Tick, credits: i32) -> bool {
        let eff = self.effective_tick(now).0;
        if eff < self.upgrade_cooldown_until && credits < 30_000 {
            return false;
        }
        credits >= 4_100 || eff.saturating_sub(self.last_upgrade_tick) >= 2_400
    }

    /// Records a stock upgrade spend, arming the `900t` post-upgrade cooldown (`P2AH-027`).
    pub(crate) const fn record_upgrade(&mut self, now: Tick) {
        let eff = self.effective_tick(now).0;
        self.last_upgrade_tick = eff;
        self.upgrade_cooldown_until = eff.saturating_add(900);
    }

    /// Returns the deterministic integer roll in `0..100` for stock upgrade probability checks.
    pub(crate) fn next_upgrade_roll_100(&mut self) -> u32 {
        let mut x = self.upgrade_rng_state;
        if x == 0 {
            x = default_upgrade_rng_state();
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.upgrade_rng_state = x;
        let mixed = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        u32::try_from((mixed >> 32) % 100).unwrap_or(0)
    }

    /// Current serialized RNG state for stock upgrade probability checks.
    pub(crate) const fn upgrade_rng_state(&self) -> u64 {
        self.upgrade_rng_state
    }

    /// Restores or seeds the serialized RNG state for stock upgrade probability checks.
    pub(crate) const fn set_upgrade_rng_state(&mut self, state: u64) {
        self.upgrade_rng_state = state;
    }

    fn add_base(&mut self, anchor: TilePos, pending: bool, is_primary: bool) {
        self.next_id = self.next_id.saturating_add(1);
        self.bases.push(Base {
            anchor,
            id: self.next_id,
            is_primary,
            pending,
            ..Base::default()
        });
    }

    pub fn nearest(&self, tile: TilePos) -> Option<usize> {
        self.bases
            .iter()
            .enumerate()
            .min_by_key(|(_, b)| tile_dist_sq(b.anchor, tile))
            .map(|(i, _)| i)
    }

    fn outside(&self, tile: TilePos) -> bool {
        self.bases.iter().all(|b| !b.contains(tile))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "advance the base clocks from one fog-filtered observation"
    )]
    pub fn advance(
        &mut self,
        now: Tick,
        player: PlayerId,
        tier: AiDifficulty,
        anchor: TilePos,
        owned: &[&UnitSnapshot],
        catalog: &RegistryCatalog,
        tile_size: Fixed,
        nodes: &[TilePos],
        visible_enemies: &[&UnitSnapshot],
    ) {
        let slot = u64::from(player.0);
        if self.bases.is_empty() {
            self.expansion_remaining = 3500 + slot * 5;
            self.add_base(anchor, false, true);
            for u in owned {
                let tile = TilePos::from_world(u.pos, tile_size);
                if catalog.get(u.unit_type).is_some_and(|e| e.is_extractor) && self.outside(tile) {
                    self.add_base(tile, true, false);
                }
            }
        }
        for base in &mut self.bases {
            base.due = false;
            base.buildings = 0;
        }
        let mut activity = vec![Activity::default(); self.bases.len()];
        for (base, a) in self.bases.iter().zip(&mut activity) {
            a.enemies = visible_enemies
                .iter()
                .filter(|u| base.contains(TilePos::from_world(u.pos, tile_size)))
                .count();
        }
        for u in owned.iter().filter(|u| u.build_progress_pct == 100) {
            let Some(i) = self.nearest(TilePos::from_world(u.pos, tile_size)) else {
                continue;
            };
            self.bases[i].buildings += usize::from(u.is_structure);
            activity[i].builders +=
                usize::from(catalog.get(u.unit_type).is_some_and(|e| e.is_builder));
        }
        // Replay service pulses between observations, coalescing construction
        // opportunities into one decision per due base at the command cadence.
        let eff_now = self.effective_tick(now);
        self.service_until(eff_now, tier, &activity);
        self.bases.retain(|b| b.absent <= 11_000);
        if self.bases.is_empty() {
            self.add_base(anchor, false, true);
        }
        self.expand_until(eff_now, slot, tier, nodes);
    }

    fn service_until(&mut self, now: Tick, tier: AiDifficulty, activity: &[Activity]) {
        // The primed 25-tick clock fires on updates 1, 2, 27, 52, ...
        while self.last_service < now.0 {
            let elapsed = if self.last_service < 2 { 1 } else { 25 };
            if now.0 - self.last_service < elapsed {
                break;
            }
            self.last_service += elapsed;
            for base in &mut self.bases {
                base.work += elapsed;
            }
            for _ in 0..2 {
                let Some((b, &observed)) = self
                    .bases
                    .iter_mut()
                    .zip(activity)
                    .filter(|(b, _)| b.work >= 50 && b.absent <= 11_000)
                    .max_by_key(|(b, _)| (b.work, std::cmp::Reverse(b.id)))
                else {
                    break;
                };
                b.service(tier, observed);
            }
        }
    }

    fn expand_until(&mut self, now: Tick, slot: u64, tier: AiDifficulty, nodes: &[TilePos]) {
        let phase = 202 + slot * 19;
        while self.last_expansion_service < now.0 {
            let elapsed = match self.last_expansion_service {
                0 => 251_u64.saturating_sub(phase).max(1),
                1 if phase >= 250 => 500_u64.saturating_sub(phase).clamp(1, 250),
                _ => 250,
            };
            if now.0 - self.last_expansion_service < elapsed {
                break;
            }
            self.last_expansion_service += elapsed;
            let factor = if tier == AiDifficulty::Impossible {
                5
            } else {
                1
            };
            self.expansion_remaining = self.expansion_remaining.saturating_sub(elapsed * factor);
            if self.expansion_remaining == 0 {
                if self.bases.iter().filter(|b| b.pending).count() > 2 {
                    self.expansion_remaining = 300;
                } else if let Some(&site) = nodes.iter().find(|&&t| self.outside(t)) {
                    self.add_base(site, true, false);
                    self.expansion_remaining = 2000;
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Assault {
    pub naval: bool,
    pub members: Vec<UnitId>,
    target: usize,
    remaining: u64,
    stage_wait: u64,
    /// Recruitment stagnation timer (`P2AH-044`) so partially filled assault groups launch
    /// instead of stalling permanently at unit cap or in small naval basins.
    recruit_stall: u64,
    pub launched: bool,
    attacking: u64,
}

impl Assault {
    fn new(naval: bool, members: Vec<UnitId>, target: usize) -> Self {
        Self {
            naval,
            members,
            target,
            remaining: 1000,
            stage_wait: 0,
            recruit_stall: 0,
            launched: false,
            attacking: 0,
        }
    }
}

impl StockPlanner {
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "membership depends on owned combat units, base connectivity, and the current land wave"
    )]
    pub fn recruit(
        &mut self,
        owned: &[&UnitSnapshot],
        catalog: &RegistryCatalog,
        tier: AiDifficulty,
        now: Tick,
        tile_size: Fixed,
        land: Option<&LandIslandMask>,
        hover: Option<&LandIslandMask>,
        water: Option<&Routes>,
        wave: &mut u32,
    ) {
        let eff_now = self.effective_tick(now);
        let elapsed = self
            .last_recruitment
            .replace(eff_now)
            .map_or(0, |t| eff_now.0.saturating_sub(t.0));
        let mut eligible: Vec<_> = owned
            .iter()
            .copied()
            .filter(|u| {
                !u.is_structure
                    && u.build_progress_pct == 100
                    && catalog
                        .get(u.unit_type)
                        .is_some_and(|e| !e.is_builder && e.is_combat_capable())
            })
            .collect();
        eligible.sort_by_key(|u| (u.creation_seq, u.id));
        let reachable = |u: &UnitSnapshot| {
            let tile = TilePos::from_world(u.pos, tile_size);
            match u.move_domain {
                MoveDomain::Land => land.is_none_or(|m| m.contains(tile)),
                MoveDomain::Amphibious | MoveDomain::Hover => {
                    hover.is_none_or(|m| m.contains(tile))
                }
                MoveDomain::Air => true,
                MoveDomain::Naval => false,
            }
        };
        let groups = match self.bases.iter().filter(|b| b.buildings >= 2).count() {
            0..=6 => 1,
            7..=11 => 2,
            _ => 3,
        };
        let capacity = groups * tier.defense_squad_size();
        self.defenders
            .retain(|&id| eligible.iter().any(|u| u.id == id && reachable(u)));
        self.defenders.truncate(capacity);
        let region = |u: &UnitSnapshot| water?.region(TilePos::from_world(u.pos, tile_size));
        self.update_assaults(&eligible, region, tile_size, elapsed);
        eligible.retain(|u| {
            !self.defenders.contains(&u.id)
                && !self.assaults.iter().any(|g| g.members.contains(&u.id))
        });
        eligible.retain(|u| {
            if self.defenders.len() < capacity && reachable(u) {
                self.defenders.push(u.id);
                false
            } else {
                true
            }
        });
        let mut pools = BTreeMap::<Option<usize>, Vec<UnitId>>::new();
        let defenders_ready = self.defenders.len() == capacity || self.defenders.len() > 6;
        for u in eligible {
            if u.move_domain == MoveDomain::Naval {
                if let Some(basin) = region(u) {
                    pools.entry(Some(basin)).or_default().push(u.id);
                }
            } else if defenders_ready || !reachable(u) {
                // P2AH-044: Off-island non-naval units (`!reachable(u)`) can never join home
                // defenders, so enroll them in the assault pool rather than dropping them.
                pools.entry(None).or_default().push(u.id);
            }
        }
        for (basin, recruits) in pools {
            if recruits.is_empty() {
                continue;
            }
            let naval = basin.is_some();
            let in_pool = |g: &&mut Assault| {
                g.naval == naval
                    && (!naval
                        || g.members
                            .first()
                            .and_then(|&id| owned.iter().find(|u| u.id == id))
                            .and_then(|u| region(u))
                            == basin)
            };
            if let Some(group) = self
                .assaults
                .iter_mut()
                .filter(in_pool)
                .find(|g| !g.launched && g.members.len() < g.target)
            {
                let before = group.members.len();
                group.members.extend(
                    recruits
                        .into_iter()
                        .take(group.target - group.members.len()),
                );
                if group.members.len() > before {
                    group.recruit_stall = 0;
                }
            } else {
                // P2AH-065: Only allocate a new assault group and increment `*wave` when at least
                // one real recruit exists.
                let target = tier.stock_assault_wave_size(*wave, naval);
                self.assaults.push(Assault::new(
                    naval,
                    recruits.into_iter().take(target).collect(),
                    target,
                ));
                if !naval {
                    *wave = wave.saturating_add(1);
                }
            }
        }
    }

    fn update_assaults(
        &mut self,
        eligible: &[&UnitSnapshot],
        region: impl Fn(&UnitSnapshot) -> Option<usize>,
        tile_size: Fixed,
        elapsed: u64,
    ) {
        // AIG012/AIG014: Stage members until they converge within ~170 px (8.5 tiles) of the
        // group centroid (or until the staging timeout elapses), then count attack age post-launch.
        let stage_radius = Fixed::from_ratio(17, 2).saturating_mul(tile_size);
        for group in &mut self.assaults {
            let mut basin = None;
            group.members.retain(|&id| {
                let Some(u) = eligible.iter().find(|u| u.id == id) else {
                    return false;
                };
                if !group.naval {
                    return u.move_domain != MoveDomain::Naval;
                }
                let Some(id) = region(u) else {
                    return false;
                };
                u.move_domain == MoveDomain::Naval && *basin.get_or_insert(id) == id
            });
            if group.launched {
                group.attacking = group.attacking.saturating_add(elapsed);
            } else if group.members.len() >= group.target {
                group.recruit_stall = 0;
                let mut sx = 0_i64;
                let mut sy = 0_i64;
                let mut count = 0_i64;
                for &id in &group.members {
                    if let Some(u) = eligible.iter().find(|u| u.id == id) {
                        sx = sx.saturating_add(i64::from(u.pos.x.to_raw()));
                        sy = sy.saturating_add(i64::from(u.pos.y.to_raw()));
                        count += 1;
                    }
                }
                let converged = if count > 0 {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "mean coordinate fits in i32 Q16.16"
                    )]
                    let center = rw_types::Vec2Fx::new(
                        Fixed::from_raw((sx / count) as i32),
                        Fixed::from_raw((sy / count) as i32),
                    );
                    group.members.iter().all(|&id| {
                        eligible
                            .iter()
                            .find(|u| u.id == id)
                            .is_some_and(|u| u.pos.distance(center) <= stage_radius)
                    })
                } else {
                    false
                };
                group.remaining = group.remaining.saturating_sub(elapsed);
                if group.remaining == 0 {
                    if converged {
                        group.launched = true;
                    } else {
                        group.stage_wait = group.stage_wait.saturating_add(elapsed);
                        if group.stage_wait >= 900 {
                            group.launched = true;
                        }
                    }
                }
            } else if !group.members.is_empty() {
                // P2AH-044: Prevent partially filled assault groups (`>= 2` members) from stalling
                // permanently when the team hits unit cap or a small naval basin stops reinforcing,
                // without launching a lone isolated unit prematurely.
                group.recruit_stall = group.recruit_stall.saturating_add(elapsed);
                if group.recruit_stall >= 3_600 && group.members.len() >= 2 {
                    group.launched = true;
                }
            }
        }
        self.assaults.retain(|g| {
            (!g.naval || !g.members.is_empty())
                && (!g.launched
                    || (!g.members.is_empty()
                        && g.attacking <= 11_000
                        && (g.attacking <= 1000 || g.members.len() >= 3)))
        });
    }

    pub fn membership(&self, id: UnitId) -> (usize, bool) {
        if self.defenders.contains(&id) {
            return (0, false);
        }
        self.assaults
            .iter()
            .enumerate()
            .find(|(_, g)| g.members.contains(&id))
            .map_or((usize::MAX, false), |(i, g)| (i + 1, g.launched))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_oldest_bases_consume_work_and_reset_from_previous_priority() {
        let active = [Activity {
            builders: 1,
            enemies: 0,
        }; 3];
        for tier in [AiDifficulty::Medium, AiDifficulty::Impossible] {
            let mut planner = StockPlanner::default();
            for i in 0..3 {
                planner.add_base(TilePos::new(30 * i, 0), false, i == 0);
            }
            let reset = tier.zone_build_cooldown_ticks();
            for (b, score) in planner.bases.iter_mut().zip([20, 19, 7]) {
                b.priority = score;
            }
            planner.service_until(Tick(51), tier, &active);
            assert!(planner.bases.iter().all(|b| !b.due));
            planner.service_until(Tick(52), tier, &active);
            assert_eq!(planner.bases[0].remaining, reset + 1);
            assert_eq!(planner.bases[1].remaining, reset + 2 + 180);
            assert!(!planner.bases[2].due);
            planner.bases[1].failed();
            planner.service_until(Tick(77), tier, &active);
            assert_eq!(planner.bases[2].remaining, reset + 3 + 360);
            planner.service_until(Tick(102), tier, &active);
            assert_eq!(planner.bases[1].remaining, reset + 2 + 180 - 120 - 50);
            let mut batched = StockPlanner::default();
            for b in &planner.bases {
                batched.add_base(b.anchor, false, b.is_primary);
                batched.bases.last_mut().unwrap().priority = b.priority;
            }
            batched.service_until(Tick(102), tier, &active);
            batched.bases[1].failed();
            assert_eq!(planner, batched);
        }
    }

    #[test]
    fn pending_base_requires_establishment_and_can_be_overrun() {
        let mut b = Base {
            pending: true,
            buildings: 1,
            work: 2000,
            ..Base::default()
        };
        let working = Activity {
            builders: 1,
            enemies: 1,
        };
        b.service(AiDifficulty::Medium, working);
        assert!(b.pending);
        b.work = 50;
        b.service(AiDifficulty::Medium, working);
        assert!(!b.pending);
        b.buildings = 0;
        for (enemies, rate) in [(2, 1), (3, 3), (6, 7)] {
            b.work = 50;
            let prev = b.absent;
            b.service(
                AiDifficulty::Medium,
                Activity {
                    builders: 0,
                    enemies,
                },
            );
            assert_eq!(b.absent - prev, 50 * rate);
        }
    }

    #[test]
    fn expansion_has_its_own_phase_speed_and_pending_limit() {
        let mut planner = StockPlanner {
            expansion_remaining: 3505,
            ..StockPlanner::default()
        };
        planner.add_base(TilePos::new(0, 0), false, true);
        let nodes = [
            TilePos::new(40, 0),
            TilePos::new(80, 0),
            TilePos::new(120, 0),
            TilePos::new(160, 0),
        ];
        planner.expand_until(Tick(29), 1, AiDifficulty::Impossible, &nodes);
        assert_eq!(planner.expansion_remaining, 3505);
        planner.expand_until(Tick(30), 1, AiDifficulty::Impossible, &nodes);
        assert_eq!(planner.expansion_remaining, 3505 - 150);
        planner.expand_until(Tick(779), 1, AiDifficulty::Impossible, &nodes);
        assert_eq!(planner.bases.len(), 1);
        planner.expand_until(Tick(780), 1, AiDifficulty::Impossible, &nodes);
        assert_eq!(planner.bases.len(), 2);
        assert_eq!(planner.expansion_remaining, 2000);
        planner.expand_until(Tick(2280), 1, AiDifficulty::Impossible, &nodes);
        assert_eq!(planner.bases.len(), 4);
        assert_eq!(planner.expansion_remaining, 300);
        planner.bases[1].pending = false;
        planner.expand_until(Tick(2530), 1, AiDifficulty::Impossible, &nodes);
        assert_eq!(planner.bases.len(), 5);
    }
}
