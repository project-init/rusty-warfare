//! Simulation-driven native Rusty Warfare AI decisions for economy, strategy, and squad orders.

mod abilities;
mod navigation;
pub(crate) use navigation::{RouteCache, Routes, ShipNavalWeapons, Voyages};
mod stock;
use abilities::{CastPlan, blink_origins, dive_allowed};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use stock::StockPlanner;

use rw_sim::{
    AiDirective, MapData, ModularSlotKind, SimCommand, SimWorld, UnitRole, UnitSimProfile,
    UnitSnapshot, WorldRenderSnapshot, WreckSnapshot, can_place_structure_terrain, work_beam_kind,
};
use rw_types::{
    AbilityId, AiPosture, BakedRegistry, BiomeKind, Fixed, Formation, MoveDomain, OrderId,
    PlayerCommand, PlayerId, ProjectileKind, RoutePolicy, SquadId, TargetPriority, TeamId, Tick,
    TilePos, UnitId, UnitProto, UnitTypeId, Vec2Fx,
};

use serde::{Deserialize, Serialize};

use crate::commander_parity::{
    BuildZone, EconomyStatus, FactoryKind, LandIslandMask, MapWaterProfile, StockUpgradeContext,
    TechMilestone, analyze_map_water_profile, classify_factory, compute_tech_saving_reserve,
    emit_modular_spider_outfitting, emit_ordnance_queues, find_prioritized_upgrades,
    mask_contains_near, pick_next_structure_for_role, pick_unit_for_producer,
    run_transport_controller, stock_upgrade_gate_accepts,
};
use crate::intel::{AiDifficulty, IntelMemory, RememberedContact, TeamPerception, fog_tile_bit};

// Wallet balances are nonnegative finite binary64. Integer reservations leave the
// fractional part unchanged, so a single bit suffices for strict whole-credit gates.
fn has_fraction(bits: u64) -> bool {
    let exponent = (bits >> 52) & 0x7ff;
    match exponent {
        0..=1022 => bits != 0,
        1023..=1074 => bits & ((1_u64 << (1075 - exponent)) - 1) != 0,
        _ => false,
    }
}

/// Default Loop 1 (Economy & Builds) cadence (`90` ticks = `1.5 s` at `60 Hz`).
pub const ECONOMY_LOOP_CADENCE_TICKS: u64 = 90;

/// Default Loop 2 (Squad Tactics & Combat Micro) cadence (`45` ticks = `0.75 s` at `60 Hz`).
pub const TACTICS_LOOP_CADENCE_TICKS: u64 = 45;

/// Default Loop 3 (Grand Strategy) cadence (`240` ticks = `4.0 s` at `60 Hz`).
pub const STRATEGY_LOOP_CADENCE_TICKS: u64 = 240;

/// Dynamically introspected prototype metadata derived strictly from [`BakedRegistry`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "prototype capability summary exposes orthogonal RTS role flags for AI state JSON"
)]
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogEntry {
    /// Prototype ID.
    pub id: UnitTypeId,
    /// Stable programmatic code name.
    pub code_name: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Locomotion domain.
    pub move_domain: MoveDomain,
    /// Credit construction/upgrade cost from prototype.
    pub cost_credits: i32,
    /// Full cumulative direct-placement cost (`AIK013`, e.g. T2 factories placed by engineers).
    pub direct_build_cost: i32,
    /// Footprint collision radius in tiles (matches `UnitProto::radius`, min `0.5`).
    pub radius: Fixed,
    /// Grid geometry including the anchor and reserved space at exits.
    pub layout: rw_sim::StructureLayout,
    /// Tech tier (`1..=3`).
    pub tech_tier: u8,
    /// Authored menu/match tech level (`1..=4`, checked against `WorldRenderSnapshot::max_tech_level`).
    pub tech_level: u8,
    /// Maximum hull hit points.
    pub max_hp: i32,
    /// Maximum energy shield points.
    pub max_shield: i32,
    /// Computed combined weapon DPS scaled by `100` (centi-DPS, pure integer).
    pub dps_x100: u32,
    /// Maximum weapon range in world units (Q16.16 fixed-point).
    pub max_range: Fixed,
    /// True for immobile buildings/structures.
    pub is_structure: bool,
    /// True for headquarters, including custom prototypes with the command center role.
    pub is_command_center: bool,
    /// True for mobile builder/engineer units.
    pub is_builder: bool,
    /// True for unit production factories.
    pub is_factory: bool,
    /// True for resource node extractors.
    pub is_extractor: bool,
    /// True for passive credit fabricators.
    pub is_fabricator: bool,
    /// True for static defensive turrets.
    pub is_turret: bool,
    /// True for point-defense laser defense towers.
    pub is_laser_defense: bool,
    /// True for autonomous repair bay structures.
    pub is_repair_bay: bool,
    /// True if any weapon can target airborne units.
    pub can_target_air: bool,
    /// True if any weapon can target ground/hover/amphibious units.
    pub can_target_ground: bool,
    /// True if any weapon can target naval units.
    pub can_target_naval: bool,
    /// True if any weapon can hit submerged submarines (`P2AH-022`).
    pub can_target_submerged: bool,
    /// True if any weapon deals area splash damage.
    pub has_splash: bool,
    /// True if unit is a strategic nuclear silo.
    pub is_nuke: bool,
    /// True if unit is a strategic anti-nuke defense.
    pub is_anti_nuke: bool,
    /// True if mobile unit can transport passengers (`transport_capacity > 0`).
    pub is_transport: bool,
    /// Passenger slot capacity (`0` if not a transport).
    pub transport_capacity: u16,
    /// Passenger slot cost when boarding a transport.
    pub transport_slot_cost: u16,
    /// Movement domains accepted as passengers by this transport.
    pub transport_allowed_domains: Vec<MoveDomain>,
    /// True for Tier-3 / experimental superunits and experimental factories.
    pub is_experimental: bool,
    /// Maximum customizable module hardpoint slots (`6` for `Modular Spider`, `0` otherwise).
    pub max_module_slots: u8,
    /// True if this unit can climb `MegastructureCliff` tiles (`robot_crab`, spiders).
    pub over_cliff: bool,
    /// True if this unit can submerge/surface underwater (`attack_submarine`, `nautilus`, `amphibious_jet`).
    pub can_submerge: bool,
    /// True if this unit stays permanently submerged (`heavy_sub`, `underwater_probe`).
    pub submerged_only: bool,
    /// True if this unit has a land<->air transform ability (`flying_mech`).
    pub can_transform_air: bool,
    /// Credit cost per nuclear warhead if this prototype launches nukes.
    pub nuke_missile_cost: Option<i32>,
    /// Build duration in `60 Hz` ticks per nuclear warhead.
    pub nuke_build_ticks: u32,
    /// Maximum stored nuclear warheads.
    pub nuke_max_stored: u16,
    /// Minimum launch range in tiles for strategic nuclear silos (`Fixed::ZERO` if none).
    pub nuke_min_range: Fixed,
    /// Maximum strategic launch range in pixels (`f32::to_bits`), matching `SimWorld::nuke_launch_range_bounds_px`.
    pub nuke_max_range_px_bits: Option<u32>,
    /// Credit cost per anti-nuke interceptor if this prototype launches interceptors.
    pub anti_nuke_cost: Option<i32>,
    /// Build duration in `60 Hz` ticks per anti-nuke interceptor.
    pub anti_nuke_build_ticks: u32,
    /// Maximum stored anti-nuke interceptors.
    pub anti_nuke_max_stored: u16,
    /// Nominal passive credit income per RW `40`-tick cycle (pays `1.5x` per real `60`-tick second).
    pub income_per_sec: i32,
    /// Construction assist power per tick (`> 0` for builders/engineers/repair bays).
    pub build_power: u32,
    /// Construction/nano-lathe range in tiles (`RC3295`).
    pub build_range: Fixed,
    /// True if this builder can repair only structures (`AIH009`).
    pub structures_only_repair: bool,
    /// True if this transport must be over water to unload (`AIX015`, e.g. Nautilus).
    pub transport_requires_water: bool,
    /// True if this unit is permitted to construct structures (`false` for repair-only units like `robot_crab`).
    pub can_build_structures: bool,
    /// True if this unit is permitted to reclaim wrecks and friendly structures (`P2AH-048`).
    pub can_reclaim: bool,
    /// Production speed multiplier percentage (`100` = `1.0x`, `200` = `2.0x` Carrier/Nautilus, `300` = `3.0x` Flying Fortress).
    pub production_speed_mult_pct: u16,
    /// True if structure placement requires a `TerrainKind::ResourceNode` tile.
    pub requires_resource_node: bool,
    /// True if this builder is permitted to construct strategic nuclear silos.
    pub can_build_nuke: bool,
    /// True for editor/sandbox-only prototypes that skirmish AI must NEVER build or produce.
    pub sandbox_only: bool,
    /// True for starter/spawned-only prototypes gated out of standard factory production.
    pub starter_unit_only: bool,
    /// Explicit structures this builder can construct (empty = any structure respecting `can_build_nuke`).
    pub can_build: Vec<UnitTypeId>,
    /// Explicit mobile units this factory/producer can produce (empty on a factory = any mobile unit).
    pub can_produce: Vec<UnitTypeId>,
    /// Valid direct upgrade targets.
    pub upgrade_to: Vec<UnitTypeId>,
    /// Optional authored AI upgrade probability percentage (`0.0..=100.0`, `f32::to_bits`).
    pub ai_upgrade_priority_bits: Option<u32>,
    /// Semantic role tags fed directly to Local AI (works automatically for any mod!).
    pub role_tags: Vec<String>,
}

impl CatalogEntry {
    /// Optional authored AI upgrade probability percentage (`0.0..=100.0`).
    #[must_use]
    pub const fn ai_upgrade_priority(&self) -> Option<f32> {
        match self.ai_upgrade_priority_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }
    /// Optional maximum strategic nuclear launch range in pixels, matching `SimWorld::nuke_launch_range_bounds_px`.
    #[must_use]
    pub const fn nuke_max_range_px(&self) -> Option<f32> {
        match self.nuke_max_range_px_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }
    /// Returns `true` iff this builder prototype is permitted by simulation rules to construct `target`.
    #[must_use]
    pub fn can_build_structure(&self, target: &Self) -> bool {
        if self.is_structure
            || self.build_power == 0
            || !self.can_build_structures
            || !target.is_structure
            || target.sandbox_only
            || target.starter_unit_only
        {
            return false;
        }
        if target.is_nuke && !self.can_build_nuke {
            return false;
        }
        self.can_build.contains(&target.id)
    }

    /// Returns `true` iff this factory prototype is permitted by simulation rules to produce `target`.
    #[must_use]
    pub fn can_produce_unit(&self, target: &Self) -> bool {
        self.can_produce_unit_ext(target, false)
    }

    /// Extended [`Self::can_produce_unit`] allowing `starter_unit_only` units (such as
    /// `modular_spider` and `support_hovertank`) in `experimental_wars` / `sandbox` matches.
    #[must_use]
    pub fn can_produce_unit_ext(&self, target: &Self, allow_starter_units: bool) -> bool {
        if target.is_structure
            || target.sandbox_only
            || (target.starter_unit_only && !allow_starter_units)
        {
            return false;
        }
        self.can_produce.contains(&target.id)
    }

    /// Returns `true` iff this unit can engage in combat (either innate weapon DPS > 0
    /// OR customizable weapon hardpoint slots such as `Modular Spider`).
    #[must_use]
    pub const fn is_combat_capable(&self) -> bool {
        self.dps_x100 > 0 || self.max_module_slots > 0
    }

    /// Returns `true` iff this prototype is a Tier-2+ mobile combat/mech engineer (`combat_engineer`
    /// / `mech_engineer`). Note: T1 `builder` can also build `experimental_factory`,
    /// `nuke_launcher`, `anti_nuke_defense`, and `mech_factory_t1`, so `can_build_nuke` does NOT
    /// classify a T1 builder as a T2 engineer!
    #[must_use]
    pub const fn is_t2_engineer(&self) -> bool {
        self.is_builder && !self.is_structure && self.tech_tier >= 2 && !self.is_experimental
    }

    /// Returns `true` iff this prototype is a Tier-3 Experimental Factory.
    #[must_use]
    pub const fn is_experimental_factory(&self) -> bool {
        self.is_factory && self.tech_tier >= 3
    }

    /// Returns `true` iff this prototype is a dedicated unarmed transport craft.
    #[must_use]
    pub const fn is_pure_transport(&self) -> bool {
        self.is_transport && self.dps_x100 == 0
    }
}

/// Complete dynamically derived prototype catalog built from any [`BakedRegistry`].
#[derive(Clone, Debug)]
pub struct RegistryCatalog {
    entries: BTreeMap<UnitTypeId, CatalogEntry>,
    by_code: BTreeMap<String, UnitTypeId>,
    structure_family: BTreeMap<UnitTypeId, UnitTypeId>,
}

impl RegistryCatalog {
    /// Introspects every unit, weapon, and ability in `registry` with zero hardcoded unit IDs.
    #[must_use]
    pub fn from_registry(registry: &BakedRegistry) -> Self {
        let mut entries = BTreeMap::new();
        let mut by_code = BTreeMap::new();

        let structures_only_flags = rw_sim::work::structures_only_table(registry);
        for proto in &registry.units {
            let structures_only = structures_only_flags
                .get(usize::from(proto.id.0))
                .copied()
                .unwrap_or(false);
            let entry = introspect_unit_proto(proto, registry, structures_only);
            by_code.insert(entry.code_name.clone(), entry.id);
            entries.insert(entry.id, entry);
        }

        // Build a shared family key for each structure and every upgrade, including
        // branching upgrades. Modded menus may expose more than one AA family.
        let mut structure_family = BTreeMap::new();
        let upgrades: std::collections::BTreeSet<_> = entries
            .values()
            .filter(|e| e.is_structure)
            .flat_map(|e| e.upgrade_to.iter().copied())
            .collect();
        for root in entries
            .values()
            .filter(|e| e.is_structure && !upgrades.contains(&e.id))
        {
            let mut pending = vec![root.id];
            while let Some(id) = pending.pop() {
                if let std::collections::btree_map::Entry::Vacant(key) = structure_family.entry(id)
                    && let Some(entry) = entries.get(&id)
                {
                    key.insert(root.id);
                    pending.extend(entry.upgrade_to.iter().copied());
                }
            }
        }
        Self {
            entries,
            by_code,
            structure_family,
        }
    }

    fn family(&self, id: UnitTypeId) -> UnitTypeId {
        self.structure_family.get(&id).copied().unwrap_or(id)
    }

    fn stock_aa_limit(&self, id: UnitTypeId, difficulty: AiDifficulty) -> Option<usize> {
        // P2AH-027: Classic stock AI allows 4 AA turrets on `Impossible`, 3 otherwise.
        let root = self.get(self.family(id))?;
        let cap = if difficulty == AiDifficulty::Impossible {
            4
        } else {
            3
        };
        (root.is_turret
            && !root.is_command_center
            && root.can_target_air
            && !root.can_target_ground
            && !root.can_target_naval)
            .then_some(cap)
    }

    /// Looks up a catalog entry by [`UnitTypeId`].
    #[must_use]
    pub fn get(&self, id: UnitTypeId) -> Option<&CatalogEntry> {
        self.entries.get(&id)
    }

    /// Looks up a catalog entry by its `code_name`.
    #[must_use]
    pub fn by_code_name(&self, code: &str) -> Option<&CatalogEntry> {
        let id = self.by_code.get(code)?;
        self.entries.get(id)
    }

    /// Returns all buildable non-sandbox structures in deterministic [`UnitTypeId`] order.
    #[must_use]
    pub fn buildable_structures(&self) -> Vec<&CatalogEntry> {
        self.buildable_structures_with_hq(false)
    }

    /// Returns all buildable non-sandbox structures, optionally including `command_center`
    /// when a team has lost its HQ and has a builder capable of rebuilding one.
    #[must_use]
    pub fn buildable_structures_with_hq(&self, allow_hq_rebuild: bool) -> Vec<&CatalogEntry> {
        self.entries
            .values()
            .filter(|e| {
                e.is_structure
                    && !e.sandbox_only
                    && !e.starter_unit_only
                    && (allow_hq_rebuild || !e.is_command_center)
            })
            .collect()
    }

    /// Returns all producible non-sandbox mobile units in deterministic [`UnitTypeId`] order.
    #[must_use]
    pub fn producible_units(&self) -> Vec<&CatalogEntry> {
        self.producible_units_ext(false)
    }

    /// Extended [`Self::producible_units`] optionally including `starter_unit_only` units (for
    /// `experimental_wars` / `sandbox` matches).
    #[must_use]
    pub fn producible_units_ext(&self, allow_starter_units: bool) -> Vec<&CatalogEntry> {
        self.entries
            .values()
            .filter(|e| {
                !e.is_structure && !e.sandbox_only && (allow_starter_units || !e.starter_unit_only)
            })
            .collect()
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "single-pass prototype capability introspection across weapons, roles, and tags"
)]
fn introspect_unit_proto(
    proto: &UnitProto,
    registry: &BakedRegistry,
    structures_only_repair: bool,
) -> CatalogEntry {
    let sim_profile = UnitSimProfile::derive_from_proto_in_registry(proto, registry);
    let mut dps_x100: u32 = 0;
    let mut max_range = Fixed::ZERO;
    let mut can_target_air = false;
    let mut can_target_ground = false;
    let mut can_target_naval = false;
    let mut can_target_submerged = false;
    let mut has_splash = false;
    let mut has_nuke_weapon = false;
    let mut has_anti_nuke_weapon = false;

    // RC3387/RC3388: Summarize weapon DPS/domains over actual firing turrets when declared so
    // duplicate `weapons` entries or non-shooting mount sockets never double-count DPS.
    let active_weapon_ids: Vec<rw_types::WeaponId> = if sim_profile.turrets.is_empty() {
        proto.weapons.clone()
    } else {
        sim_profile
            .turrets
            .iter()
            .filter(|ts| ts.can_shoot)
            .map(|ts| ts.weapon_id)
            .collect()
    };
    for weapon_id in active_weapon_ids {
        if let Some(w) = registry.weapon(weapon_id) {
            if w.kind == ProjectileKind::Nuke {
                has_nuke_weapon = true;
                // RC3362/RC3363: Strategic warheads are not conventional combat DPS.
                continue;
            }
            if w.kind == ProjectileKind::AntiNuke {
                has_anti_nuke_weapon = true;
                // RC3362/RC3363: Anti-nuke interceptors never engage aircraft or conventional units.
                continue;
            }
            // Pure integer centi-DPS: `damage * 60_Hz * 100 / reload_ticks.max(3)`.
            let reload = u64::from(w.reload_ticks.max(3));
            let dmg = u64::try_from(w.damage.max(0)).unwrap_or(0);
            let w_dps_x100 = u32::try_from(dmg.saturating_mul(6_000) / reload).unwrap_or(u32::MAX);
            dps_x100 = dps_x100.saturating_add(w_dps_x100);
            if w.range_tiles() > max_range {
                max_range = w.range_tiles();
            }
            if w.splash_radius > Fixed::ZERO {
                has_splash = true;
            }
            if rw_sim::WeaponSimProfile::derive_from_proto(w).hits_submerged {
                can_target_submerged = true;
            }
            for &dom in &w.can_target_domains {
                match dom {
                    MoveDomain::Air => can_target_air = true,
                    MoveDomain::Naval => can_target_naval = true,
                    MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious => {
                        can_target_ground = true;
                    }
                }
            }
        }
    }

    let is_structure = sim_profile.is_structure;
    let is_command_center = sim_profile.role == UnitRole::CommandCenter;
    let is_factory = matches!(sim_profile.role, UnitRole::Factory);
    let is_extractor = matches!(sim_profile.role, UnitRole::Extractor { .. });
    let is_fabricator = matches!(sim_profile.role, UnitRole::Fabricator { .. });
    let is_laser_defense = matches!(sim_profile.role, UnitRole::LaserDefense)
        || (is_structure && sim_profile.laser_defense.is_some());
    let is_repair_bay = matches!(sim_profile.role, UnitRole::RepairBay);
    let is_nuke = matches!(sim_profile.role, UnitRole::NukeSilo) || has_nuke_weapon;
    let is_anti_nuke = matches!(sim_profile.role, UnitRole::AntiNuke) || has_anti_nuke_weapon;
    let is_turret = matches!(sim_profile.role, UnitRole::Turret)
        || (is_structure
            && dps_x100 > 0
            && !is_command_center
            && !is_factory
            && !is_extractor
            && !is_fabricator
            && !is_nuke
            && !is_anti_nuke
            && !is_laser_defense);
    let is_transport = !is_structure && sim_profile.transport_capacity > 0;

    // Progression is resolved by the simulation, independently of price and menu tech level.
    let derived_tier = sim_profile.tech_tier;
    let is_experimental = proto.traits.role.as_deref() == Some("experimental")
        || (derived_tier >= 3 && !is_extractor && !is_fabricator && !is_nuke && !is_anti_nuke);
    let is_builder = matches!(sim_profile.role, UnitRole::Builder)
        || (!is_structure
            && sim_profile.build_power > 0
            && sim_profile.can_build_structures
            && !is_experimental);

    let mut role_tags = Vec::new();
    if is_structure {
        role_tags.push(String::from("structure"));
    } else {
        role_tags.push(String::from("mobile"));
    }
    if is_extractor {
        role_tags.push(String::from("extractor"));
    }
    if is_fabricator {
        role_tags.push(String::from("fabricator"));
    }
    if is_factory {
        role_tags.push(String::from("factory"));
    }
    if is_builder {
        role_tags.push(String::from("builder"));
        if !is_structure && derived_tier >= 2 && !is_experimental {
            role_tags.push(String::from("t2_engineer"));
        }
    }
    if is_turret {
        role_tags.push(String::from("turret"));
    }
    if is_laser_defense {
        role_tags.push(String::from("laser_defense"));
    }
    if is_repair_bay {
        role_tags.push(String::from("repair_bay"));
    }
    if is_transport {
        role_tags.push(String::from("transport"));
    }
    if is_experimental {
        role_tags.push(String::from("experimental"));
    }
    if can_target_air {
        role_tags.push(String::from("anti_air"));
    }
    if can_target_ground {
        role_tags.push(String::from("anti_ground"));
    }
    if can_target_naval {
        role_tags.push(String::from("anti_naval"));
    }
    if has_splash {
        role_tags.push(String::from("splash"));
    }
    if proto.max_shield > 0 {
        role_tags.push(String::from("shielded"));
    }
    if is_nuke {
        role_tags.push(String::from("nuke"));
    }
    if is_anti_nuke {
        role_tags.push(String::from("anti_nuke"));
    }
    if !proto.abilities.is_empty() {
        role_tags.push(String::from("ability"));
    }
    if sim_profile.max_module_slots > 0 {
        role_tags.push(String::from("modular"));
    }

    let can_transform_air = proto
        .abilities
        .iter()
        .any(|&aid| registry.ability(aid).is_some_and(is_air_transform));
    if sim_profile.can_submerge {
        role_tags.push(String::from("submersible"));
    }
    if can_transform_air {
        role_tags.push(String::from("amphib_transform"));
    }

    let nuke_max_range_px_bits = if sim_profile.nuke_spec.is_some() {
        proto
            .abilities
            .iter()
            .filter_map(|&aid| registry.ability(aid))
            .find(|ab| {
                ab.effect_kind() == rw_types::AbilityEffect::LaunchNuke && ab.range > Fixed::ZERO
            })
            .or_else(|| {
                registry.abilities.iter().find(|ab| {
                    ab.effect_kind() == rw_types::AbilityEffect::LaunchNuke
                        && ab.range > Fixed::ZERO
                })
            })
            .map(|ab| fixed_to_px_f32(ab.range).to_bits())
            .or_else(|| {
                sim_profile
                    .max_attack_range_px_bits
                    .filter(|&bits| f32::from_bits(bits) > 0.0_f32)
            })
    } else {
        None
    };

    CatalogEntry {
        id: proto.id,
        code_name: proto.code_name.clone(),
        display_name: proto.display_name.clone(),
        move_domain: proto.move_domain,
        cost_credits: proto.cost_credits,
        direct_build_cost: sim_profile.cumulative_cost.max(proto.cost_credits),
        radius: proto.radius.max(Fixed::from_ratio(1, 2)),
        layout: rw_sim::StructureLayout::for_unit(proto, sim_profile.requires_resource_node),
        tech_tier: derived_tier,
        tech_level: sim_profile.tech_level,
        max_hp: proto.max_hp,
        max_shield: proto.max_shield,
        dps_x100,
        max_range,
        is_structure,
        is_command_center,
        is_builder,
        is_factory,
        is_extractor,
        is_fabricator,
        is_turret,
        is_laser_defense,
        is_repair_bay,
        can_target_air,
        can_target_ground,
        can_target_naval,
        can_target_submerged,
        has_splash,
        is_nuke,
        is_anti_nuke,
        is_transport,
        transport_capacity: sim_profile.transport_capacity,
        transport_slot_cost: sim_profile.transport_slot_cost,
        transport_allowed_domains: sim_profile.transport_allowed_domains,
        is_experimental,
        max_module_slots: sim_profile.max_module_slots,
        over_cliff: sim_profile.over_cliff,
        can_submerge: sim_profile.can_submerge,
        submerged_only: sim_profile.submerged_only,
        can_transform_air,
        nuke_missile_cost: sim_profile.nuke_spec.map(|s| s.missile_cost),
        nuke_build_ticks: sim_profile.nuke_spec.map_or(0, |s| s.build_ticks),
        nuke_max_stored: sim_profile.nuke_spec.map_or(0, |s| s.max_stored),
        nuke_min_range: sim_profile.nuke_spec.map_or(Fixed::ZERO, |s| s.min_range),
        nuke_max_range_px_bits,
        anti_nuke_cost: sim_profile.anti_nuke_spec.map(|s| s.interceptor_cost),
        anti_nuke_build_ticks: sim_profile.anti_nuke_spec.map_or(0, |s| s.build_ticks),
        anti_nuke_max_stored: sim_profile.anti_nuke_spec.map_or(0, |s| s.max_stored),
        income_per_sec: sim_profile.income_per_sec,
        build_power: sim_profile.build_power,
        build_range: sim_profile.build_range,
        structures_only_repair,
        transport_requires_water: sim_profile.transport_requires_water,
        can_build_structures: sim_profile.can_build_structures,
        can_reclaim: sim_profile.can_reclaim,
        production_speed_mult_pct: sim_profile.production_speed_mult_pct,
        requires_resource_node: sim_profile.requires_resource_node,
        can_build_nuke: sim_profile.can_build_nuke,
        sandbox_only: sim_profile.sandbox_only,
        starter_unit_only: sim_profile.starter_unit_only,
        can_build: sim_profile.can_build,
        can_produce: sim_profile.can_produce,
        upgrade_to: sim_profile.upgrade_to,
        ai_upgrade_priority_bits: sim_profile.ai_upgrade_priority_bits,
        role_tags,
    }
}

/// Extracts every mobile/worker unit ID directly commanded by `cmd` so Loop 2's exit-clearance
/// nudge never overwrites an economy or micro order issued on the same commander tick (`RC1320`).
fn collect_ordered_units(cmd: &SimCommand, out: &mut BTreeSet<UnitId>) {
    match cmd {
        SimCommand::Player { command, .. } => match command {
            PlayerCommand::Move { units, .. }
            | PlayerCommand::DesktopMove { units, .. }
            | PlayerCommand::AttackMove { units, .. }
            | PlayerCommand::AttackTarget { units, .. }
            | PlayerCommand::Patrol { units, .. }
            | PlayerCommand::Guard { units, .. }
            | PlayerCommand::Stop { units }
            | PlayerCommand::SetStance { units, .. }
            | PlayerCommand::UseAbility { units, .. }
            | PlayerCommand::LoadTransport {
                passengers: units, ..
            } => {
                out.extend(units.iter().copied());
            }
            PlayerCommand::BuildStructure { builders, .. }
            | PlayerCommand::Repair { builders, .. }
            | PlayerCommand::Reclaim { builders, .. }
            | PlayerCommand::ReclaimTarget { builders, .. } => {
                out.extend(builders.iter().copied());
            }
            PlayerCommand::UnloadTransport { transport, .. } => {
                out.insert(*transport);
            }
            _ => {}
        },
        SimCommand::MoveSquad { units, .. } | SimCommand::RefineRoute { units, .. } => {
            out.extend(units.iter().copied());
        }
        _ => {}
    }
}

/// Minimum ticks to hold a non-emergency Loop 3 strategic posture before allowing a flip (`10 s`).
const POSTURE_MIN_HOLD_TICKS: u64 = 600;

/// Summary of spatial tactical squad clusters built from a [`WorldRenderSnapshot`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks orthogonal squad role, weapon-domain, and ability capability flags"
)]
#[derive(Clone, Debug)]
struct TacticalSquad {
    squad_id: SquadId,
    domain: MoveDomain,
    is_home_defense: bool,
    stock_launched: Option<bool>,
    units: Vec<UnitId>,
    centroid: Vec2Fx,
    avg_health_pct: u8,
    can_target_air: bool,
    can_target_ground: bool,
    can_target_naval: bool,
    can_target_submerged: bool,
    /// Ready tactical ability casters in this squad.
    ability_units: Vec<(UnitId, AbilityId, TacticalAbility)>,
}

pub(super) fn deserialize_required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictAiDirective {
    posture: AiPosture,
    target_priority: TargetPriority,
    #[serde(deserialize_with = "deserialize_required_option")]
    attack_sector: Option<TilePos>,
    #[serde(deserialize_with = "deserialize_required_option")]
    defend_sector: Option<TilePos>,
    #[serde(deserialize_with = "deserialize_required_option")]
    preferred_domain: Option<MoveDomain>,
    updated_tick: Tick,
}

fn deserialize_strict_ai_directive<'de, D>(deserializer: D) -> Result<AiDirective, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let strict = StrictAiDirective::deserialize(deserializer)?;
    Ok(AiDirective {
        posture: strict.posture,
        target_priority: strict.target_priority,
        attack_sector: strict.attack_sector,
        defend_sector: strict.defend_sector,
        preferred_domain: strict.preferred_domain,
        updated_tick: strict.updated_tick,
    })
}

/// Complete deterministic serializable runtime state of a [`AiCommander`].
///
/// Persisted inside `.rws` match-save payloads so save/load preserves exact decision timers,
/// scouted [`IntelMemory`], build/production queues, wave hysteresis, and macro [`AiDirective`]
/// continuity across uninterrupted vs restored play.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors AiCommander orthogonal rule flags and wave hysteresis state"
)]
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AiCommanderState {
    /// Controlled team identifier.
    pub team: TeamId,
    /// Controlled player slot identifier.
    pub player: PlayerId,
    /// Active AI difficulty profile.
    pub difficulty: AiDifficulty,
    /// Share the base decision rules across the first four income tiers.
    pub stock_tactics: bool,
    voyages: Voyages,
    stock: StockPlanner,
    /// Whether strategic nuclear silos and launches are enabled.
    pub nukes_enabled: bool,
    /// Whether starter-only experimental superunits may be produced.
    pub allow_starter_units: bool,
    /// Whether sandbox AI freeze is currently active.
    pub frozen: bool,
    /// Ready ticks projected from the last observed simulation cooldowns.
    pub ability_cooldowns: Vec<((UnitId, AbilityId), Tick)>,
    /// Duplicate requests on a single observation, independent of accepted cooldowns.
    pub cast_requests: Vec<(UnitId, Tick)>,
    /// Fair scouted enemy intel contacts.
    pub intel_contacts: Vec<RememberedContact>,
    /// Current unexplored sector targeted by scouts.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub active_scout_sector: Option<TilePos>,
    /// Wave commit hysteresis flag.
    pub attack_wave_active: bool,
    /// Committed wave threshold captured at launch so next-wave escalations never cancel an
    /// in-flight assault wave (`P2AH-015`).
    pub active_wave_size: usize,
    /// Assault wave counter.
    pub attack_wave_count: u32,
    /// Active Loop 3 strategic directive.
    #[serde(deserialize_with = "deserialize_strict_ai_directive")]
    pub directive: AiDirective,
    /// Tick when `directive.posture` was last adopted.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub posture_set_tick: Option<Tick>,
    /// Last emitted formation per tactical squad.
    pub squad_last_formation: Vec<(SquadId, Formation)>,
    /// Per-unit cooldown for submarine/amphibious submerge toggles.
    pub submerge_toggle_cooldowns: Vec<(UnitId, Tick)>,
    /// Per-zone build cooldown ticks.
    pub last_zone_build_tick: Vec<((i32, i32), Tick)>,
    /// Last expansion outpost build tick.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub last_expansion_tick: Option<Tick>,
    /// Last Loop 1 (Economy) execution tick.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub last_economy_tick: Option<Tick>,
    /// Last Loop 2 (Tactics) execution tick.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub last_tactics_tick: Option<Tick>,
    /// Last Loop 3 (Grand Strategy) execution tick.
    #[serde(deserialize_with = "deserialize_required_option")]
    pub last_strategy_tick: Option<Tick>,
    /// Builder -> active assigned construction tile.
    pub assigned_build_targets: Vec<(UnitId, TilePos)>,
    /// Contested tile hazard cooldown ticks.
    pub contested_tile_cooldown: Vec<(TilePos, Tick)>,
    /// Estimated queue-drain tick per producer structure.
    pub producer_queue_free_tick: Vec<(UnitId, Tick)>,
    /// In-progress upgrading structures and estimated completion ticks.
    pub upgrading_structures: Vec<(UnitId, Tick)>,
    /// Estimated completion ticks of recently queued builders.
    pub pending_builder_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued T2 engineers.
    pub pending_t2_engineer_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued combat units.
    pub pending_combat_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued transports.
    pub pending_transport_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued experimentals.
    pub pending_experimental_completions: Vec<Tick>,
    /// Exact `(producer_id, completion_tick)` entries for queued mobile units.
    pub pending_unit_completions: Vec<(UnitId, Tick)>,
    /// Estimated completion ticks of queued nuclear warheads per silo.
    pub pending_nuke_completions: Vec<(UnitId, Vec<Tick>)>,
    /// Estimated completion ticks of queued anti-nuke interceptors per launcher.
    pub pending_anti_nuke_completions: Vec<(UnitId, Vec<Tick>)>,
    /// Transports currently loading passengers.
    pub loading_transports: Vec<(UnitId, (Vec<UnitId>, Tick))>,
    /// Transports currently en route to an unload destination.
    pub unloading_transports: Vec<(UnitId, (Vec2Fx, Tick))>,
    /// Monotonic local order identifier.
    pub next_order_id: u64,
    /// Per-builder stall detector `(last_tile, consecutive_stalled_economy_ticks)` for trapped-builder recovery.
    pub builder_stall_tracker: Vec<(UnitId, (TilePos, u8))>,
    /// Builder -> active assigned structure prototype ID (for cross-tick queued blueprint footprint reservation).
    pub assigned_build_types: Vec<(UnitId, UnitTypeId)>,
    /// Cumulative freeze ticks compensated across native & stock timers (`P2AH-061`).
    pub frozen_offset: u64,
    /// Tick when the current freeze interval began (`P2AH-061`).
    #[serde(deserialize_with = "deserialize_required_option")]
    pub frozen_since: Option<Tick>,
    /// Snapshot-only pending modular slot install/upgrade completions (`P2AH-026`, `P2AH-051`).
    pub pending_modular_slot_work: Vec<((UnitId, u8), Tick)>,
}

type WaterProfileCacheEntry = (u16, u16, Option<[u8; 32]>, TilePos, bool, MapWaterProfile);

/// Full Local AI Skirmish AI Commander orchestrating Loops 1, 2, and 3 with strict zero-cheat
/// Fog-of-War perception and 6 authentic [`AiDifficulty`] profiles.
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent match rule flags (nukes_enabled, allow_starter_units, frozen) and combat wave hysteresis"
)]
#[derive(Debug)]
pub struct AiCommander {
    team: TeamId,
    player: PlayerId,
    difficulty: AiDifficulty,
    stock_tactics: bool,
    voyages: Voyages,
    stock: StockPlanner,
    /// Match-level rule controlling whether strategic nuclear silos, missiles, and launches are
    /// permitted (mirrors `MatchConfig::nukes_enabled`; defaults to `true`).
    nukes_enabled: bool,
    /// When `true` (e.g., `experimental_wars` / `sandbox`), allows factories to queue
    /// `starter_unit_only` superunits such as `modular_spider` and `support_hovertank`.
    allow_starter_units: bool,
    /// Sandbox freeze state (`SandboxSetFreezeAi`): when `true`, this commander emits zero commands
    /// until unfrozen.
    frozen: bool,
    /// Cached [`RegistryCatalog`] keyed by deterministic registry fingerprint.
    cached_catalog: Option<([u8; 32], Arc<RegistryCatalog>)>,
    cast_requests: Vec<(UnitId, Tick)>,
    /// Only confirmed cooldowns observed on owned units.
    ability_cooldowns: BTreeMap<(UnitId, AbilityId), Tick>,
    intel_memory: IntelMemory,
    /// Current fog-fair unexplored sector target held steady until actually explored (prevents
    /// squads from jittering between sectors every 0.4s–1.2s tactics tick!).
    active_scout_sector: Option<TilePos>,
    /// Wave commit hysteresis: true once staged forces reach assault size; resets only when the
    /// strike force is spent (`<= active_wave_size / 3`) so waves commit cleanly without oscillating.
    attack_wave_active: bool,
    /// Committed threshold captured at wave launch (`P2AH-015`).
    active_wave_size: usize,
    /// Assault wave counter incremented each time an offensive assault wave commits (`false -> true`).
    attack_wave_count: u32,
    directive: AiDirective,
    /// Tick when `directive.posture` was last adopted (for Loop 3 posture hold hysteresis).
    posture_set_tick: Option<Tick>,
    /// Last emitted formation per squad so Loop 2 emits `SetFormation` whenever `scatter` flips.
    squad_last_formation: BTreeMap<SquadId, Formation>,
    /// Per-unit cooldown for automatic diving and surfacing.
    submerge_toggle_cooldowns: BTreeMap<UnitId, Tick>,
    /// Per-zone (18-tile grid bucket) last non-core build tick for zone cooldowns.
    last_zone_build_tick: BTreeMap<(i32, i32), Tick>,
    /// Last remote expansion outpost build tick for expansion cadence (`5x` Impossible).
    last_expansion_tick: Option<Tick>,
    last_economy_tick: Option<Tick>,
    last_tactics_tick: Option<Tick>,
    last_strategy_tick: Option<Tick>,
    /// Active construction tile currently assigned to each builder so Loop 1 never overwrites
    /// or cancels builders walking to or nano-lathing an in-progress site every economy tick.
    assigned_build_targets: BTreeMap<UnitId, TilePos>,
    /// Active structure prototype assigned to each builder in `assigned_build_targets`, used to
    /// reserve exact `StructureLayout` footprints across ticks while blueprints are en route.
    assigned_build_types: BTreeMap<UnitId, UnitTypeId>,
    /// Per-builder stall detector `(last_tile, consecutive_stalled_economy_ticks)` so trapped
    /// builders are released and replaced instead of deadlocking base construction.
    builder_stall_tracker: BTreeMap<UnitId, (TilePos, u8)>,
    /// Fog-fair hazard cooldown on resource/build tiles where a previously assigned site was
    /// destroyed before completion, preventing builders from feeding endless `$700` sites into
    /// enemy defensive fire!
    contested_tile_cooldown: BTreeMap<TilePos, Tick>,
    /// Estimated simulation tick when each producer's queue will drain (prevents over-queuing
    /// 6+ items on the same factory/CC and draining the entire treasury before structures build).
    producer_queue_free_tick: BTreeMap<UnitId, Tick>,
    /// Structures currently undergoing an in-progress upgrade and their estimated completion tick.
    upgrading_structures: BTreeMap<UnitId, Tick>,
    /// Estimated completion ticks of recently queued builders so we don't spam redundant builders.
    pending_builder_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued T2 engineers (`combat_engineer` / `mech_engineer`).
    pending_t2_engineer_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued combat units (for soft combat unit caps).
    pending_combat_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued transports.
    pending_transport_completions: Vec<Tick>,
    /// Estimated completion ticks of recently queued Experimental superunits.
    pending_experimental_completions: Vec<Tick>,
    /// Exact `(producer_id, completion_tick)` entries for all recently queued mobile units (1 per
    /// `QueueProduction`) so `unit_cap_per_team` gating never over-queues into cap-stalled factories.
    pending_unit_completions: Vec<(UnitId, Tick)>,
    /// Estimated completion ticks of queued nuclear warheads per silo.
    pending_nuke_completions: BTreeMap<UnitId, Vec<Tick>>,
    /// Estimated completion ticks of queued anti-nuke interceptors per launcher.
    pending_anti_nuke_completions: BTreeMap<UnitId, Vec<Tick>>,
    /// Transports currently loading passengers (`transport_id -> (passenger_ids, start_tick)`).
    loading_transports: BTreeMap<UnitId, (Vec<UnitId>, Tick)>,
    /// Transports currently en route to an unload drop zone (`transport_id -> (destination, issued_tick)`).
    unloading_transports: BTreeMap<UnitId, (Vec2Fx, Tick)>,
    /// Snapshot-only pending modular slot install/upgrade completions (`P2AH-026`, `P2AH-051`).
    pending_modular_slot_work: BTreeMap<(UnitId, u8), Tick>,
    /// Cumulative freeze ticks compensated across native `Voyages` and transport timers (`P2AH-061`).
    frozen_offset: u64,
    /// Tick when the current freeze interval began (`P2AH-061`).
    frozen_since: Option<Tick>,
    /// Reachability depends on the current base tile, map content hash (`P2AH-062`), and whether
    /// authoritative `MapData` was provided. Reuses cached result when `base_anchor` remains on
    /// `cached_home_island` (`P2AH-050`).
    cached_water_profile: Option<WaterProfileCacheEntry>,
    /// Cached static map `MoveDomain::Land` home landmass bitset for island-aware placement & drops.
    cached_home_island: Option<LandIslandMask>,
    /// Cached static map `MoveDomain::Hover` connected region (stops at `MoltenSlag` lava & cliffs).
    cached_hover_island: Option<LandIslandMask>,
    /// Cached per-domain connected-component navigation graphs invalidated when known sites change.
    route_cache: RouteCache,
    next_order_id: u64,
}

impl AiCommander {
    /// Creates a new [`AiCommander`] controlling `(team, player)` using `client` at default
    /// [`AiDifficulty::Medium`].
    #[must_use]
    pub fn new(team: TeamId, player: PlayerId) -> Self {
        Self {
            team,
            player,
            difficulty: AiDifficulty::Medium,
            stock_tactics: false,
            voyages: Voyages::default(),
            stock: StockPlanner::default(),
            nukes_enabled: true,
            allow_starter_units: false,
            frozen: false,
            cached_catalog: None,
            cast_requests: Vec::new(),
            ability_cooldowns: BTreeMap::new(),
            intel_memory: IntelMemory::new(),
            active_scout_sector: None,
            attack_wave_active: false,
            active_wave_size: 0,
            attack_wave_count: 0,
            directive: AiDirective::default(),
            posture_set_tick: None,
            squad_last_formation: BTreeMap::new(),
            submerge_toggle_cooldowns: BTreeMap::new(),
            last_zone_build_tick: BTreeMap::new(),
            last_expansion_tick: None,
            last_economy_tick: None,
            last_tactics_tick: None,
            last_strategy_tick: None,
            assigned_build_targets: BTreeMap::new(),
            assigned_build_types: BTreeMap::new(),
            builder_stall_tracker: BTreeMap::new(),
            contested_tile_cooldown: BTreeMap::new(),
            producer_queue_free_tick: BTreeMap::new(),
            upgrading_structures: BTreeMap::new(),
            pending_builder_completions: Vec::new(),
            pending_t2_engineer_completions: Vec::new(),
            pending_combat_completions: Vec::new(),
            pending_transport_completions: Vec::new(),
            pending_experimental_completions: Vec::new(),
            pending_unit_completions: Vec::new(),
            pending_nuke_completions: BTreeMap::new(),
            pending_anti_nuke_completions: BTreeMap::new(),
            loading_transports: BTreeMap::new(),
            unloading_transports: BTreeMap::new(),
            pending_modular_slot_work: BTreeMap::new(),
            frozen_offset: 0,
            frozen_since: None,
            cached_water_profile: None,
            cached_home_island: None,
            cached_hover_island: None,
            route_cache: RouteCache::default(),
            next_order_id: 100_000,
        }
    }

    fn catalog_for(&mut self, registry: &BakedRegistry) -> Arc<RegistryCatalog> {
        let fp = registry.content_hash;
        if let Some((cached_fp, ref cat)) = self.cached_catalog
            && cached_fp == fp
        {
            return Arc::clone(cat);
        }
        let cat = Arc::new(RegistryCatalog::from_registry(registry));
        self.cached_catalog = Some((fp, Arc::clone(&cat)));
        cat
    }

    /// Returns `true` iff any of Loops 1 (Economy), 2 (Tactics), or 3 (Grand Strategy) is due to
    /// run at `tick` according to this commander's [`AiDifficulty`] cadences.
    ///
    /// Always returns `false` when frozen (`Self::is_frozen`) or at `Tick(0)` (before tick-0
    /// starting forces settle), and `true` on the first non-zero unfrozen tick before a loop has
    /// executed.
    #[must_use]
    pub const fn is_due_at(&self, tick: Tick) -> bool {
        let difficulty = self.decision_profile();
        if self.frozen || tick.0 == 0 {
            return false;
        }
        let due_eco = match self.last_economy_tick {
            None => true,
            Some(prev) => tick.0.saturating_sub(prev.0) >= difficulty.economy_cadence_ticks(),
        };
        let due_tac = match self.last_tactics_tick {
            None => true,
            Some(prev) => tick.0.saturating_sub(prev.0) >= difficulty.tactics_cadence_ticks(),
        };
        let due_strat = match self.last_strategy_tick {
            None => true,
            Some(prev) => tick.0.saturating_sub(prev.0) >= difficulty.strategy_cadence_ticks(),
        };
        due_eco || due_tac || due_strat
    }

    /// Configures this commander's zero-cheat [`AiDifficulty`] profile (`VeryEasy..Impossible`).
    #[must_use]
    pub const fn with_difficulty(mut self, difficulty: AiDifficulty) -> Self {
        self.difficulty = difficulty;
        self
    }

    /// Updates the income tier and clears intelligence if the new profile does not retain it.
    pub fn set_difficulty(&mut self, difficulty: AiDifficulty) {
        self.difficulty = difficulty;
        if !self.decision_profile().uses_intel_memory() {
            self.intel_memory.clear();
        }
    }

    /// Enables stock difficulty grouping, base clocks and group recruitment. Both modes
    /// retain the deterministic role picker, including its preference for known extractors.
    pub fn set_stock_tactics(&mut self, enabled: bool) {
        if self.stock_tactics != enabled {
            self.stock = StockPlanner::default();
            self.attack_wave_active = false;
            self.active_wave_size = 0;
        }
        self.stock_tactics = enabled;
        if !self.decision_profile().uses_intel_memory() {
            self.intel_memory.clear();
        }
    }

    /// Whether this commander uses the stock difficulty grouping.
    #[must_use]
    pub const fn stock_tactics(&self) -> bool {
        self.stock_tactics
    }

    /// Returns the serialized stock upgrade RNG state for deterministic testing and replay checks.
    #[must_use]
    pub const fn stock_upgrade_rng_state(&self) -> u64 {
        self.stock.upgrade_rng_state()
    }

    /// Sets the serialized stock upgrade RNG state for deterministic testing and replay checks.
    pub const fn set_stock_upgrade_rng_state(&mut self, state: u64) {
        self.stock.set_upgrade_rng_state(state);
    }

    /// Profile used for scheduling, perception, build choices, and squad orders.
    /// [`Self::difficulty`] always returns the selected income tier.
    #[must_use]
    pub const fn decision_profile(&self) -> AiDifficulty {
        if self.stock_tactics {
            self.difficulty.stock_decision_profile()
        } else {
            self.difficulty
        }
    }

    fn assault_wave_size(&self, difficulty: AiDifficulty, naval: bool) -> Option<usize> {
        let posture = self.directive.posture;
        if self.stock_tactics {
            return (posture != AiPosture::Turtle)
                .then(|| difficulty.stock_assault_wave_size(self.attack_wave_count, naval));
        }
        difficulty.effective_assault_wave_size(self.attack_wave_count, posture, naval)
    }

    /// Rebinds this commander to a new alliance `team` (e.g. after `SandboxCycleAlliance`) while
    /// preserving `stock_tactics`, active [`AiDirective`], freeze state/clocks, `difficulty`,
    /// `nukes_enabled`, and `allow_starter_units` (`P4AH-008`).
    ///
    /// Clears stale enemy intel memory, naval voyages, active wave/squad state, and cached routes
    /// derived under the previous team.
    pub fn reassign_team(&mut self, new_team: TeamId) {
        if self.team == new_team {
            return;
        }
        self.team = new_team;
        self.intel_memory = IntelMemory::new();
        self.voyages = Voyages::default();
        self.active_scout_sector = None;
        self.attack_wave_active = false;
        self.active_wave_size = 0;
        self.squad_last_formation.clear();
        self.contested_tile_cooldown.clear();
        self.stock.reset_for_team_change();
        self.route_cache = RouteCache::default();
    }

    /// Configures whether strategic nuclear weapons (`nuke_silo`, `QueueNukeMissile`,
    /// `LaunchNuke`, and `$45,000` Nuke Silo milestone saving) are permitted by match rules
    /// (defaults to `true`).
    #[must_use]
    pub const fn with_nukes_enabled(mut self, enabled: bool) -> Self {
        self.nukes_enabled = enabled;
        self
    }

    /// Updates whether strategic nuclear weapons are enabled at runtime.
    pub const fn set_nukes_enabled(&mut self, enabled: bool) {
        self.nukes_enabled = enabled;
    }

    /// Exports this commander's complete deterministic runtime state for `.rws` save persistence.
    #[must_use]
    pub fn export_state(&self) -> AiCommanderState {
        // JSON map keys cannot represent compound IDs. Preserve the sorted map order.
        fn pairs<K: Copy, V: Clone>(entries: &BTreeMap<K, V>) -> Vec<(K, V)> {
            entries.iter().map(|(&k, v)| (k, v.clone())).collect()
        }
        AiCommanderState {
            team: self.team,
            player: self.player,
            difficulty: self.difficulty,
            stock_tactics: self.stock_tactics,
            voyages: self.voyages.clone(),
            stock: self.stock.clone(),
            nukes_enabled: self.nukes_enabled,
            allow_starter_units: self.allow_starter_units,
            frozen: self.frozen,
            cast_requests: self.cast_requests.clone(),
            ability_cooldowns: pairs(&self.ability_cooldowns),
            intel_contacts: self.intel_memory.contacts().cloned().collect(),
            active_scout_sector: self.active_scout_sector,
            attack_wave_active: self.attack_wave_active,
            active_wave_size: self.active_wave_size,
            attack_wave_count: self.attack_wave_count,
            directive: self.directive.clone(),
            posture_set_tick: self.posture_set_tick,
            squad_last_formation: pairs(&self.squad_last_formation),
            submerge_toggle_cooldowns: pairs(&self.submerge_toggle_cooldowns),
            last_zone_build_tick: pairs(&self.last_zone_build_tick),
            last_expansion_tick: self.last_expansion_tick,
            last_economy_tick: self.last_economy_tick,
            last_tactics_tick: self.last_tactics_tick,
            last_strategy_tick: self.last_strategy_tick,
            assigned_build_targets: pairs(&self.assigned_build_targets),
            contested_tile_cooldown: pairs(&self.contested_tile_cooldown),
            producer_queue_free_tick: pairs(&self.producer_queue_free_tick),
            upgrading_structures: pairs(&self.upgrading_structures),
            pending_builder_completions: self.pending_builder_completions.clone(),
            pending_t2_engineer_completions: self.pending_t2_engineer_completions.clone(),
            pending_combat_completions: self.pending_combat_completions.clone(),
            pending_transport_completions: self.pending_transport_completions.clone(),
            pending_experimental_completions: self.pending_experimental_completions.clone(),
            pending_unit_completions: self.pending_unit_completions.clone(),
            pending_nuke_completions: pairs(&self.pending_nuke_completions),
            pending_anti_nuke_completions: pairs(&self.pending_anti_nuke_completions),
            loading_transports: pairs(&self.loading_transports),
            unloading_transports: pairs(&self.unloading_transports),
            next_order_id: self.next_order_id,
            builder_stall_tracker: pairs(&self.builder_stall_tracker),
            assigned_build_types: pairs(&self.assigned_build_types),
            frozen_offset: self.frozen_offset,
            frozen_since: self.frozen_since,
            pending_modular_slot_work: pairs(&self.pending_modular_slot_work),
        }
    }

    /// Restores a previously exported [`AiCommanderState`] onto this commander so decision
    /// timers, scouted [`IntelMemory`], wave hysteresis, and production queues match uninterrupted
    /// play bit-for-bit.
    pub fn restore_state(&mut self, state: AiCommanderState) {
        self.cached_water_profile = None;
        self.cached_home_island = None;
        self.cached_hover_island = None;
        self.route_cache.clear();
        self.difficulty = state.difficulty;
        self.stock_tactics = state.stock_tactics;
        self.voyages = state.voyages;
        self.stock = if state.stock_tactics {
            state.stock
        } else {
            StockPlanner::default()
        };
        self.nukes_enabled = state.nukes_enabled;
        self.allow_starter_units = state.allow_starter_units;
        self.frozen = state.frozen;
        self.cast_requests = state.cast_requests;
        self.ability_cooldowns = state.ability_cooldowns.into_iter().collect();
        self.intel_memory = IntelMemory::from_contacts(state.intel_contacts);
        self.active_scout_sector = state.active_scout_sector;
        self.attack_wave_active = state.attack_wave_active;
        self.active_wave_size = state.active_wave_size;
        self.attack_wave_count = state.attack_wave_count;
        self.directive = state.directive;
        self.posture_set_tick = state.posture_set_tick;
        self.squad_last_formation = state.squad_last_formation.into_iter().collect();
        self.submerge_toggle_cooldowns = state.submerge_toggle_cooldowns.into_iter().collect();
        self.last_zone_build_tick = state.last_zone_build_tick.into_iter().collect();
        self.last_expansion_tick = state.last_expansion_tick;
        self.last_economy_tick = state.last_economy_tick;
        self.last_tactics_tick = state.last_tactics_tick;
        self.last_strategy_tick = state.last_strategy_tick;
        self.assigned_build_targets = state.assigned_build_targets.into_iter().collect();
        self.contested_tile_cooldown = state.contested_tile_cooldown.into_iter().collect();
        self.producer_queue_free_tick = state.producer_queue_free_tick.into_iter().collect();
        self.upgrading_structures = state.upgrading_structures.into_iter().collect();
        self.pending_builder_completions = state.pending_builder_completions;
        self.pending_t2_engineer_completions = state.pending_t2_engineer_completions;
        self.pending_combat_completions = state.pending_combat_completions;
        self.pending_transport_completions = state.pending_transport_completions;
        self.pending_experimental_completions = state.pending_experimental_completions;
        self.pending_unit_completions = state.pending_unit_completions;
        self.pending_nuke_completions = state.pending_nuke_completions.into_iter().collect();
        self.pending_anti_nuke_completions =
            state.pending_anti_nuke_completions.into_iter().collect();
        self.loading_transports = state.loading_transports.into_iter().collect();
        self.unloading_transports = state.unloading_transports.into_iter().collect();
        self.next_order_id = state.next_order_id;
        self.builder_stall_tracker = state.builder_stall_tracker.into_iter().collect();
        self.assigned_build_types = state.assigned_build_types.into_iter().collect();
        self.frozen_offset = state.frozen_offset;
        self.frozen_since = state.frozen_since;
        self.pending_modular_slot_work = state.pending_modular_slot_work.into_iter().collect();
    }

    /// Strictly validates that `state` belongs to this commander's `(team, player)` slot before
    /// restoring it.
    ///
    /// # Errors
    /// Returns a human-readable error string if `state.team` or `state.player` does not match.
    pub fn try_restore_state(&mut self, state: AiCommanderState) -> Result<(), String> {
        if state.team != self.team || state.player != self.player {
            return Err(format!(
                "AI commander state identity mismatch: expected (team={}, player={}), got (team={}, player={})",
                self.team.0, self.player.0, state.team.0, state.player.0
            ));
        }
        self.restore_state(state);
        Ok(())
    }

    /// Serializes [`Self::export_state`] into deterministic JSON bytes for `.rws` embedding.
    ///
    /// # Errors
    /// Returns a human-readable error string if serialization fails.
    pub fn to_state_bytes(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(&self.export_state()).map_err(|err| err.to_string())
    }

    /// Restores commander state from bytes produced by [`Self::to_state_bytes`].
    ///
    /// Rejects blobs exported for a different `(team, player)` slot so one team/player's unit
    /// assignments and intel memory cannot silently overwrite another slot (`P2AH-018`).
    ///
    /// # Errors
    /// Returns a human-readable error string if decoding fails or `(team, player)` does not match.
    pub fn restore_from_state_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let state: AiCommanderState =
            serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
        self.try_restore_state(state)
    }

    /// Returns `true` if strategic nuclear weapons are enabled for this commander.
    #[must_use]
    pub const fn nukes_enabled(&self) -> bool {
        self.nukes_enabled
    }

    /// Configures whether factories may produce `starter_unit_only` units (such as
    /// `modular_spider` and `support_hovertank` in `experimental_wars` / `sandbox` matches).
    #[must_use]
    pub const fn with_allow_starter_units(mut self, allow: bool) -> Self {
        self.allow_starter_units = allow;
        self
    }

    /// Updates whether factories may produce `starter_unit_only` units at runtime.
    pub const fn set_allow_starter_units(&mut self, allow: bool) {
        self.allow_starter_units = allow;
    }

    /// Freezes or unfreezes AI decision-making for Sandbox `FreezeAi` / `FreezeAllAi`.
    ///
    /// While `frozen == true`, [`Self::is_due_at`] returns `false` and all loop/tick entry points
    /// emit zero commands. Supply one sample per simulation update, even between decisions.
    /// Hosts that synchronize more than once per update should use [`Self::set_frozen_at`].
    pub const fn set_frozen(&mut self, frozen: bool) {
        self.observe_freeze(None, frozen);
    }

    /// Synchronizes the freeze flag, counting repeated observations of one tick only once.
    pub const fn set_frozen_at(&mut self, tick: Tick, frozen: bool) {
        self.observe_freeze(Some(tick), frozen);
    }

    const fn observe_freeze(&mut self, tick: Option<Tick>, frozen: bool) {
        if frozen {
            if let Some(now) = tick {
                if let Some(prev) = self.frozen_since {
                    if now.0 > prev.0 {
                        self.frozen_offset = self
                            .frozen_offset
                            .saturating_add(now.0.saturating_sub(prev.0));
                        self.frozen_since = Some(now);
                    }
                } else {
                    self.frozen_offset = self.frozen_offset.saturating_add(1);
                    self.frozen_since = Some(now);
                }
            } else {
                self.frozen_since = None;
                self.frozen_offset = self.frozen_offset.saturating_add(1);
            }
            if self.stock_tactics {
                self.stock.record_frozen_tick(tick);
            }
        } else {
            if self.frozen
                && let (Some(now), Some(since)) = (tick, self.frozen_since)
            {
                if now.0 > since.0 {
                    // `since` itself was already counted on entry/advance; add only the remaining gap.
                    let gap = now.0.saturating_sub(since.0).saturating_sub(1);
                    self.frozen_offset = self.frozen_offset.saturating_add(gap);
                    if self.stock_tactics {
                        self.stock.add_frozen_gap(gap);
                    }
                } else if now.0 == since.0 {
                    // Thawed on the exact tick `since` was entered: undo that tick's +1.
                    self.frozen_offset = self.frozen_offset.saturating_sub(1);
                    if self.stock_tactics {
                        self.stock.undo_frozen_tick();
                    }
                } else if self.stock_tactics {
                    self.stock.clear_frozen_cursor();
                }
            } else if self.stock_tactics {
                self.stock.clear_frozen_cursor();
            }
            self.frozen_since = None;
        }
        self.frozen = frozen;
    }

    const fn effective_tick(&self, now: Tick) -> Tick {
        Tick(now.0.saturating_sub(self.frozen_offset))
    }

    /// Returns `true` when this commander is frozen by Sandbox `FreezeAi`.
    #[must_use]
    pub const fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Returns this commander's active [`AiDifficulty`].
    #[must_use]
    pub const fn difficulty(&self) -> AiDifficulty {
        self.difficulty
    }

    /// Returns a read-only view of this commander's fair scouted [`IntelMemory`].
    #[must_use]
    pub const fn intel_memory(&self) -> &IntelMemory {
        &self.intel_memory
    }

    /// Returns the currently active [`AiDirective`] produced by Loop 3.
    #[must_use]
    pub const fn directive(&self) -> &AiDirective {
        &self.directive
    }

    /// Updates the active [`AiDirective`] (and resets posture hysteresis timestamp to `directive.updated_tick`).
    pub fn set_directive(&mut self, directive: AiDirective) {
        self.posture_set_tick = Some(directive.updated_tick);
        self.directive = directive;
    }

    /// Returns the escalating assault wave counter (`attack_wave_count`).
    #[must_use]
    pub const fn attack_wave_count(&self) -> u32 {
        self.attack_wave_count
    }

    // The simulation emits a team row even when fog is disabled. A missing
    // row must never grant a native commander spectator vision.
    fn can_act(&self, snapshot: &WorldRenderSnapshot) -> bool {
        !self.frozen && snapshot.fog.iter().any(|f| f.team == self.team)
    }

    /// Drives Loops 1, 2, and 3 on their difficulty-scaled deterministic tick cadences (plus
    /// immediate Loop 2 execution when `urgent_event` signals an ambush or nuclear alert).
    pub fn tick(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        resource_nodes: &[TilePos],
        urgent_event: bool,
    ) -> Vec<SimCommand> {
        self.tick_with_map(snapshot, registry, resource_nodes, None, urgent_event)
    }

    /// Drives Loops 1, 2, and 3 with optional direct [`MapData`] access for exact terrain
    /// passability verification during structure placement.
    pub fn tick_with_map(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        resource_nodes: &[TilePos],
        map: Option<&MapData>,
        urgent_event: bool,
    ) -> Vec<SimCommand> {
        self.plan_tick(snapshot, registry, resource_nodes, map, urgent_event, None)
    }

    /// Evaluates a shared snapshot against its current world. This adds the owner's exact
    /// balance, cooldowns, completed mounts and conversion state to the fog-filtered view.
    pub fn tick_with_world(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        world: &SimWorld,
        resource_nodes: &[TilePos],
        urgent_event: bool,
    ) -> Vec<SimCommand> {
        self.plan_tick(
            snapshot,
            world.registry(),
            resource_nodes,
            Some(world.map()),
            urgent_event,
            Some(world),
        )
    }

    fn owner_credits(&self, snapshot: &WorldRenderSnapshot, world: Option<&SimWorld>) -> i32 {
        snapshot
            .players
            .iter()
            .find(|p| p.player == self.player && p.team == self.team)
            .map(|p| p.credits)
            .or_else(|| world.map(|w| w.player_credits(self.player)))
            .unwrap_or(0)
    }

    fn owner_income_per_sec(
        &self,
        snapshot: &WorldRenderSnapshot,
        world: Option<&SimWorld>,
    ) -> i32 {
        snapshot
            .players
            .iter()
            .find(|p| p.player == self.player && p.team == self.team)
            .map(|p| p.income_per_sec)
            .or_else(|| world.map(|w| w.player_income_per_sec(self.player)))
            .unwrap_or(0)
    }

    fn owner_unit_counts(
        &self,
        snapshot: &WorldRenderSnapshot,
        world: Option<&SimWorld>,
    ) -> Option<(u32, u32)> {
        snapshot
            .players
            .iter()
            .find(|p| p.player == self.player && p.team == self.team)
            .map(|p| (p.unit_count, p.unit_and_queue_count))
            .or_else(|| {
                world.map(|w| {
                    (
                        w.player_unit_count(self.player),
                        w.player_unit_and_queue_count(self.player),
                    )
                })
            })
    }

    fn plan_tick(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        resource_nodes: &[TilePos],
        map: Option<&MapData>,
        urgent_event: bool,
        world: Option<&SimWorld>,
    ) -> Vec<SimCommand> {
        // P2AH-062: Align `plan_tick(Tick(0))` with `is_due_at(Tick(0)) == false`.
        if snapshot.tick.0 == 0 || !self.can_act(snapshot) {
            return Vec::new();
        }
        // P2SC-003: Honor scenario player-level AI directives (`disabledAI`, `lockAiDifficulty`,
        // `basicAI`) directly from `SimWorld`.
        if let Some(w) = world {
            if w.scenario_ai_disabled_for(self.player) {
                return Vec::new();
            }
            if let Some(locked_raw) = w.scenario_locked_ai_difficulty(self.player) {
                let locked_tier = scenario_locked_difficulty(locked_raw);
                if self.difficulty != locked_tier {
                    self.set_difficulty(locked_tier);
                }
            }
        }
        let mut available = self.owner_credits(snapshot, world);
        let mut difficulty = self.decision_profile();
        if world.is_some_and(|w| w.scenario_basic_ai_for(self.player))
            && difficulty > AiDifficulty::Easy
        {
            difficulty = AiDifficulty::Easy;
        }
        let mut commands = Vec::new();
        let now = snapshot.tick;

        let strat_cadence = difficulty.strategy_cadence_ticks();
        let due_strategy = self
            .last_strategy_tick
            .is_none_or(|prev| now.0.saturating_sub(prev.0) >= strat_cadence);
        if due_strategy {
            self.last_strategy_tick = Some(now);
            commands.extend(self.run_grand_strategy_internal(snapshot, registry, map, world));
        }

        let eco_cadence = difficulty.economy_cadence_ticks();
        let due_economy = self
            .last_economy_tick
            .is_none_or(|prev| now.0.saturating_sub(prev.0) >= eco_cadence);
        let mut eco_ordered_units: BTreeSet<UnitId> = BTreeSet::new();
        if due_economy {
            self.last_economy_tick = Some(now);
            let eco_cmds = self.plan_economy(
                snapshot,
                registry,
                resource_nodes,
                map,
                world,
                &mut available,
            );
            for cmd in &eco_cmds {
                collect_ordered_units(cmd, &mut eco_ordered_units);
            }
            commands.extend(eco_cmds);
        }

        let tactics_cadence = difficulty.tactics_cadence_ticks();
        let due_tactics = urgent_event
            || self
                .last_tactics_tick
                .is_none_or(|prev| now.0.saturating_sub(prev.0) >= tactics_cadence);
        if due_tactics {
            self.last_tactics_tick = Some(now);
            commands.extend(self.plan_tactics(
                snapshot,
                registry,
                map,
                world,
                available,
                &eco_ordered_units,
            ));
        }

        commands
    }

    fn ensure_water_profile(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        map: Option<&MapData>,
        base_anchor: TilePos,
    ) -> MapWaterProfile {
        let has_map = map.is_some();
        let map_hash = map.map(MapData::content_hash);
        // P2AH-050 / P2AH-062: Key cache on `(width, height, map_hash, has_map)` and reuse when
        // `base_anchor` matches OR remains inside `cached_home_island` (preventing HQ-loss
        // moving-unit `O(W*H*49)` BFS thrash while staying exact across map swaps).
        if let Some((w, h, cached_hash, anchor, cached_has_map, profile)) =
            self.cached_water_profile
            && (w, h) == (snapshot.map_width, snapshot.map_height)
            && cached_hash == map_hash
            && cached_has_map == has_map
            && (anchor == base_anchor
                || self
                    .cached_home_island
                    .as_ref()
                    .is_some_and(|mask| mask.contains(base_anchor)))
        {
            return profile;
        }
        let (profile, land, hover) = analyze_map_water_profile(snapshot, map, base_anchor);
        self.cached_water_profile = Some((
            snapshot.map_width,
            snapshot.map_height,
            map_hash,
            base_anchor,
            has_map,
            profile,
        ));
        self.cached_home_island = land;
        self.cached_hover_island = hover;
        profile
    }

    /// **Loop 1 (Economy & Builds)**: Dynamically reads legal prototypes from `registry`,
    /// evaluates economy priorities, and emits deterministic
    /// `BuildStructure`, `QueueProduction`, `UpgradeStructure`, and `Reclaim` commands.
    pub fn run_economy_loop(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        resource_nodes: &[TilePos],
    ) -> Vec<SimCommand> {
        self.run_economy_loop_with_map(snapshot, registry, resource_nodes, None)
    }

    /// **Loop 1 (Economy & Builds)** with optional [`MapData`] terrain verification.
    pub fn run_economy_loop_with_map(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        resource_nodes: &[TilePos],
        map: Option<&MapData>,
    ) -> Vec<SimCommand> {
        self.plan_economy(
            snapshot,
            registry,
            resource_nodes,
            map,
            None,
            &mut self.owner_credits(snapshot, None),
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Loop 1 filters legal prototypes, slots AI options, queues ordnance, and scales parallel builds/queues"
    )]
    fn plan_economy(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        resource_nodes: &[TilePos],
        map: Option<&MapData>,
        world: Option<&SimWorld>,
        available: &mut i32,
    ) -> Vec<SimCommand> {
        let mut difficulty = self.decision_profile();
        if !self.can_act(snapshot) || world.is_some_and(|w| w.scenario_ai_disabled_for(self.player))
        {
            return Vec::new();
        }
        if world.is_some_and(|w| w.scenario_basic_ai_for(self.player))
            && difficulty > AiDifficulty::Easy
        {
            difficulty = AiDifficulty::Easy;
        }
        let catalog = self.catalog_for(registry);
        let team_snap = snapshot.teams.iter().find(|t| t.team == self.team);
        let owner_counts = self.owner_unit_counts(snapshot, world);
        let credits = *available;
        let income_per_sec = self.owner_income_per_sec(snapshot, world);

        let intel_slot = difficulty
            .uses_intel_memory()
            .then_some(&mut self.intel_memory);
        let perception = TeamPerception::from_snapshot(snapshot, self.team, registry, intel_slot);

        let team_friendly = &perception.friendly_units;
        // Scope controllable units strictly to `self.player` AND honor `P2SC-003` unit-level
        // `disable_unit_ai` / `ai_allow_full_use` scenario zones!
        let owned_friendly: Vec<&UnitSnapshot> = team_friendly
            .iter()
            .copied()
            .filter(|u| {
                u.owner == self.player
                    && world.is_none_or(|w| {
                        !w.scenario_unit_ai_disabled(u.id) || w.scenario_unit_ai_full_use(u.id)
                    })
            })
            .collect();
        let base_anchor = friendly_base_anchor_for_owner(
            &owned_friendly,
            team_friendly,
            &catalog,
            snapshot.tile_size,
        );
        let base_world = base_anchor.to_world_center(snapshot.tile_size);
        let home_radius = Fixed::from_int(24).saturating_mul(snapshot.tile_size);
        let water_profile = self.ensure_water_profile(snapshot, map, base_anchor);

        // Strictly fog-fair enemy view; `VeryEasy` reacts only to immediate visible base threats.
        let enemies: Vec<&UnitSnapshot> = if difficulty == AiDifficulty::VeryEasy {
            perception
                .visible_enemies
                .iter()
                .copied()
                .filter(|e| e.pos.distance(base_world) <= home_radius)
                .collect()
        } else {
            perception.visible_enemies.clone()
        };
        let home_under_threat = enemies
            .iter()
            .any(|e| e.pos.distance(base_world) <= home_radius);

        // Prune tracked build assignments, contested-tile cooldowns, upgrades, producer queues,
        // and pending completions. If an assigned build site disappeared WITHOUT a completed
        // friendly structure standing on that tile, mark that tile contested for 60s (100% fog-fair!)
        // so builders never feed endless `$700` extractors into an active enemy fire zone!
        self.contested_tile_cooldown
            .retain(|_, &mut until| until > snapshot.tick);
        // Trapped-builder detection: if an assigned builder is neither emitting a work beam nor
        // moving across 2 consecutive economy ticks, release its assignment without falsely marking
        // the target tile as enemy-contested, and record it as trapped so another builder takes over
        let structure_anchor = |s: &UnitSnapshot| -> TilePos {
            catalog.get(s.unit_type).map_or_else(
                || TilePos::from_world(s.pos, snapshot.tile_size),
                |e| e.layout.anchor_at(s.pos, snapshot.tile_size),
            )
        };
        // (or a replacement builder/engineer is queued).
        self.builder_stall_tracker
            .retain(|&bid, _| owned_friendly.iter().any(|u| u.id == bid));
        let mut trapped_builders: Vec<UnitId> = Vec::new();
        for (&bid, &target_tile) in &self.assigned_build_targets {
            if let Some(b) = owned_friendly.iter().copied().find(|u| u.id == bid) {
                let cur_tile = TilePos::from_world(b.pos, snapshot.tile_size);
                // RC3295/RC3296: Never classify a builder as trapped if it is already within its
                // construction reach of `target_tile` or a friendly site is already under
                // construction at `target_tile`.
                let build_reach_world = catalog
                    .get(b.unit_type)
                    .map_or(Fixed::from_int(2), |e| {
                        e.build_range.max(Fixed::from_int(2))
                    })
                    .saturating_mul(snapshot.tile_size);
                let in_build_reach = b
                    .pos
                    .distance(target_tile.to_world_center(snapshot.tile_size))
                    <= build_reach_world;
                let site_in_progress = team_friendly.iter().any(|s| {
                    s.is_structure
                        && s.build_progress_pct < 100
                        && structure_anchor(s) == target_tile
                });
                if b.work_beam_kind == work_beam_kind::NONE
                    && !in_build_reach
                    && !site_in_progress
                    && tile_chebyshev_dist(cur_tile, target_tile) > 2
                {
                    let entry = self
                        .builder_stall_tracker
                        .entry(bid)
                        .or_insert((cur_tile, 0));
                    if entry.0 == cur_tile && !b.is_moving {
                        entry.1 = entry.1.saturating_add(1);
                    } else {
                        *entry = (cur_tile, 0);
                    }
                    if entry.1 >= 3 {
                        trapped_builders.push(bid);
                    }
                } else {
                    self.builder_stall_tracker.remove(&bid);
                }
            }
        }
        for bid in &trapped_builders {
            self.assigned_build_targets.remove(bid);
            self.assigned_build_types.remove(bid);
            self.builder_stall_tracker.remove(bid);
        }

        let mut destroyed_build_tiles: Vec<(TilePos, bool)> = Vec::new();
        let hostile_near_r = Fixed::from_int(16).saturating_mul(snapshot.tile_size);
        self.assigned_build_targets.retain(|&bid, &mut tile| {
            let site_in_progress = team_friendly.iter().any(|s| {
                s.is_structure && s.build_progress_pct < 100 && structure_anchor(s) == tile
            });
            let builder_snap = owned_friendly.iter().copied().find(|u| u.id == bid);
            let builder_alive = builder_snap.is_some();
            let assigned_layout = self
                .assigned_build_types
                .get(&bid)
                .and_then(|&ty| catalog.get(ty))
                .map(|e| e.layout);
            // P2AH-043: Inspect live `UnitOrder::BuildBlueprint` when `world.is_some()` in
            // addition to snapshot waypoints so en-route builders aren't prematurely dropped.
            let live_blueprint_en_route = world.and_then(|w| w.unit(bid)).is_some_and(|live| {
                matches!(
                    live.order,
                    rw_sim::UnitOrder::BuildBlueprint { tile: t, .. }
                        if t == tile || tile_chebyshev_dist(t, tile) <= 1
                ) || live.order_queue.iter().any(|ord| {
                    matches!(
                        ord,
                        rw_sim::UnitOrder::BuildBlueprint { tile: t, .. }
                            if *t == tile || tile_chebyshev_dist(*t, tile) <= 1
                    )
                })
            });
            let builder_en_route = live_blueprint_en_route
                || builder_snap.is_some_and(|u| {
                    u.queued_waypoints.iter().any(|&wp| {
                        assigned_layout.map_or_else(
                            || {
                                tile_chebyshev_dist(
                                    TilePos::from_world(wp, snapshot.tile_size),
                                    tile,
                                ) <= 2
                            },
                            |layout| {
                                layout.anchor_at(wp, snapshot.tile_size) == tile
                                    || tile_chebyshev_dist(
                                        TilePos::from_world(wp, snapshot.tile_size),
                                        tile,
                                    ) <= 1
                            },
                        )
                    })
                });
            if builder_alive && (site_in_progress || builder_en_route) {
                return true;
            }
            let site_completed = team_friendly.iter().any(|s| {
                s.is_structure && s.build_progress_pct >= 100 && structure_anchor(s) == tile
            });
            if !site_completed {
                // P2AH-043: Only apply the 60s hostile-contested blacklist when the builder died,
                // took damage, or enemies are near `tile`; otherwise apply a brief 120t retry backoff.
                let tile_world = tile.to_world_center(snapshot.tile_size);
                let builder_damaged = builder_snap.is_none_or(|b| b.hp < b.max_hp);
                let hostile_nearby = enemies
                    .iter()
                    .any(|e| e.pos.distance(tile_world) <= hostile_near_r);
                destroyed_build_tiles.push((tile, builder_damaged || hostile_nearby));
            }
            false
        });
        self.assigned_build_types
            .retain(|bid, _| self.assigned_build_targets.contains_key(bid));
        for (tile, hostile_contested) in destroyed_build_tiles {
            let cooldown_ticks = if hostile_contested { 3_600 } else { 120 };
            self.contested_tile_cooldown
                .insert(tile, snapshot.tick.advancing(cooldown_ticks));
        }
        // RC3400/RC3401/RC3407: When live owner-scoped simulation state is available, reconcile
        // queued units, upgrades, and producer busy horizons directly from owned factories' real
        // queues so fast builds, cancellations, and rounding differences never cause phantom caps
        // or premature expiry.
        if let Some(w) = world {
            self.producer_queue_free_tick.clear();
            self.upgrading_structures.clear();
            self.pending_builder_completions.clear();
            self.pending_t2_engineer_completions.clear();
            self.pending_combat_completions.clear();
            self.pending_transport_completions.clear();
            self.pending_experimental_completions.clear();
            self.pending_unit_completions.clear();
            for &u in &owned_friendly {
                let Some(live) = w.unit(u.id) else {
                    continue;
                };
                if live.owner != self.player {
                    continue;
                }
                let mut cursor = snapshot.tick;
                for item in &live.production_queue {
                    let rem =
                        u64::from(item.total_ticks.saturating_sub(item.progress_ticks).max(1));
                    cursor = cursor.advancing(rem);
                    if item.is_upgrade {
                        self.upgrading_structures.insert(u.id, cursor);
                    } else {
                        self.pending_unit_completions.push((u.id, cursor));
                        if let Some(entry) = catalog.get(item.unit_type) {
                            if entry.is_builder {
                                self.pending_builder_completions.push(cursor);
                                if entry.is_t2_engineer() {
                                    self.pending_t2_engineer_completions.push(cursor);
                                }
                            } else if entry.is_transport {
                                self.pending_transport_completions.push(cursor);
                                if !entry.is_pure_transport() {
                                    self.pending_combat_completions.push(cursor);
                                }
                            } else {
                                self.pending_combat_completions.push(cursor);
                                if entry.is_experimental {
                                    self.pending_experimental_completions.push(cursor);
                                }
                            }
                        }
                    }
                }
                if !live.production_queue.is_empty() {
                    self.producer_queue_free_tick.insert(u.id, cursor);
                }
                if live.upgrade.is_some() && !self.upgrading_structures.contains_key(&u.id) {
                    self.upgrading_structures
                        .insert(u.id, snapshot.tick.advancing(1));
                }
            }
        } else {
            self.producer_queue_free_tick
                .retain(|&pid, &mut free_tick| {
                    free_tick > snapshot.tick && owned_friendly.iter().any(|u| u.id == pid)
                });
            self.upgrading_structures.retain(|&sid, &mut done_tick| {
                done_tick > snapshot.tick && owned_friendly.iter().any(|u| u.id == sid)
            });
            self.pending_builder_completions
                .retain(|&done_tick| done_tick > snapshot.tick);
            self.pending_t2_engineer_completions
                .retain(|&done_tick| done_tick > snapshot.tick);
            self.pending_combat_completions
                .retain(|&done_tick| done_tick > snapshot.tick);
            self.pending_transport_completions
                .retain(|&done_tick| done_tick > snapshot.tick);
            self.pending_experimental_completions
                .retain(|&done_tick| done_tick > snapshot.tick);
            self.pending_unit_completions.retain(|&(pid, done_tick)| {
                done_tick > snapshot.tick && owned_friendly.iter().any(|u| u.id == pid)
            });
        }

        let dedicated_builders: Vec<&UnitSnapshot> = owned_friendly
            .iter()
            .copied()
            .filter(|u| {
                catalog
                    .get(u.unit_type)
                    .is_some_and(|e| e.is_builder && !e.is_structure)
            })
            .collect();
        // RC3396: When no dedicated builders exist (e.g., single-hull Experimental/Modular Spider
        // starts), allow mobile construction-capable units with explicit `can_build` lists to act
        // as builders so they establish an economy and factories immediately.
        let all_builders: Vec<&UnitSnapshot> = if dedicated_builders.is_empty() {
            owned_friendly
                .iter()
                .copied()
                .filter(|u| {
                    catalog.get(u.unit_type).is_some_and(|e| {
                        !e.is_structure
                            && e.can_build_structures
                            && e.build_power > 0
                            && !e.can_build.is_empty()
                    })
                })
                .collect()
        } else {
            dedicated_builders
        };
        let active_builders: Vec<&UnitSnapshot> = all_builders
            .iter()
            .copied()
            .filter(|b| !trapped_builders.contains(&b.id))
            .collect();
        let usable_builders: &[&UnitSnapshot] = if active_builders.is_empty() {
            &all_builders
        } else {
            &active_builders
        };
        let effective_builder_count = active_builders
            .len()
            .saturating_add(self.pending_builder_completions.len());
        let t2_engineer_count = all_builders
            .iter()
            .filter(|u| {
                catalog
                    .get(u.unit_type)
                    .is_some_and(CatalogEntry::is_t2_engineer)
            })
            .count()
            .saturating_add(self.pending_t2_engineer_completions.len());
        let idle_builders: Vec<&UnitSnapshot> = usable_builders
            .iter()
            .copied()
            .filter(|b| {
                b.work_beam_kind == work_beam_kind::NONE
                    && !self.assigned_build_targets.contains_key(&b.id)
            })
            .collect();

        // ALL completed production-capable structures and active mobile command/builder hulls
        // owned by `self.player` (including busy ones) for accurate milestone saving and
        // single-hull starts (`RC3396`).
        let all_completed_producers: Vec<&UnitSnapshot> = owned_friendly
            .iter()
            .copied()
            .filter(|u| {
                u.build_progress_pct >= 100
                    && catalog.get(u.unit_type).is_some_and(|e| {
                        e.is_factory
                            || (e.is_structure && !e.can_produce.is_empty())
                            || (!e.is_structure
                                && !e.can_produce.is_empty()
                                && (e.can_build_structures
                                    || e.income_per_sec > 0
                                    || e.starter_unit_only))
                    })
            })
            .collect();
        // Completed production-capable structures that aren't already deeply backlogged
        // (allow queuing when remaining estimated queue duration <= 120 ticks = 2s).
        let mut producers: Vec<&UnitSnapshot> = all_completed_producers
            .iter()
            .copied()
            .filter(|u| {
                self.producer_queue_free_tick
                    .get(&u.id)
                    .is_none_or(|&free_t| free_t.0.saturating_sub(snapshot.tick.0) <= 120)
            })
            .collect();
        // Order producers highest-tier first (Experimental -> T2 -> Air on air-only / Naval+Air on water -> T1 -> CC -> mobile producer).
        producers.sort_by_key(|u| {
            let prio: u8 = catalog.get(u.unit_type).map_or(6, |e| {
                if !e.is_structure {
                    5
                } else if e.is_experimental_factory() {
                    0
                } else if e.is_factory && e.tech_tier >= 2 {
                    let k = classify_factory(e, &catalog);
                    if water_profile.air_only_isolated && k != FactoryKind::Air {
                        3
                    } else {
                        1
                    }
                } else if e.is_factory {
                    let k = classify_factory(e, &catalog);
                    if water_profile.air_only_isolated && k == FactoryKind::Air {
                        1
                    } else if water_profile.is_water_heavy
                        && matches!(k, FactoryKind::Naval | FactoryKind::Air)
                    {
                        2
                    } else {
                        3
                    }
                } else {
                    4
                }
            });
            (prio, u.id.index)
        });

        let expansion_anchor = find_expansion_outpost_anchor(
            &owned_friendly,
            &catalog,
            base_anchor,
            snapshot.tile_size,
        );
        // A production estimate can expire while a factory is still occupied.
        // Reserve unaccounted queue slots against the army limit until release.
        let untracked_queue = owner_counts.map_or(0, |(unit_count, unit_and_queue_count)| {
            usize::try_from(unit_and_queue_count.saturating_sub(unit_count))
                .unwrap_or(usize::MAX)
                .saturating_sub(self.pending_unit_completions.len())
        });
        let max_tech_level = snapshot.max_tech_level.clamp(1, 4);
        let mut eco_status = compute_economy_status(
            difficulty,
            self.stock_tactics,
            self.directive.posture,
            self.directive.preferred_domain,
            max_tech_level,
            self.nukes_enabled,
            self.allow_starter_units,
            credits,
            income_per_sec,
            &owned_friendly,
            &self.upgrading_structures,
            &enemies,
            &perception,
            &catalog,
            base_anchor,
            snapshot.tile_size,
            effective_builder_count,
            t2_engineer_count,
            self.pending_combat_completions
                .len()
                .saturating_add(untracked_queue),
            self.pending_transport_completions.len(),
            self.pending_experimental_completions.len(),
            home_under_threat,
            expansion_anchor.is_some(),
            water_profile,
        );
        eco_status.fractional_credit =
            world.is_some_and(|w| has_fraction(w.player_credit_bits(self.player)));
        // Count en-route fog-dispatched extractor blueprints (in `assigned_build_targets` on a
        // resource node without a spawned site occupying that exact deposit yet) so difficulty
        // extractor caps are never exceeded (even when a turret/factory sits adjacent at dist 1).
        let en_route_extractors = self
            .assigned_build_targets
            .values()
            .filter(|&&tile| {
                resource_nodes.contains(&tile)
                    && !team_friendly.iter().any(|s| {
                        if !s.is_structure {
                            return false;
                        }
                        catalog.get(s.unit_type).map_or_else(
                            || TilePos::from_world(s.pos, snapshot.tile_size) == tile,
                            |entry| {
                                entry
                                    .layout
                                    .occupied(entry.layout.anchor_at(s.pos, snapshot.tile_size))
                                    .contains(tile)
                            },
                        )
                    })
            })
            .count();
        eco_status.extractor_count = eco_status
            .extractor_count
            .saturating_add(en_route_extractors);

        // Gate resource-node search strictly by our builders' true terrain reach:
        // Air builders -> unrestricted; Hover/Amphibious (`combat_engineer`) -> `cached_hover_island`
        // (crosses water, stops at `MoltenSlag` lava & cliffs); Land-only -> `cached_home_island`!
        let any_air_builder = idle_builders
            .iter()
            .any(|b| b.move_domain == MoveDomain::Air);
        let any_hover_builder = idle_builders
            .iter()
            .any(|b| matches!(b.move_domain, MoveDomain::Hover | MoveDomain::Amphibious));
        let node_reach_mask = if any_air_builder {
            None
        } else if any_hover_builder {
            self.cached_hover_island.as_ref()
        } else {
            self.cached_home_island.as_ref()
        };
        let my_fog = snapshot.fog.iter().find(|f| f.team == self.team);
        let unclaimed_nodes = find_unclaimed_resource_nodes(
            &perception,
            &enemies,
            resource_nodes,
            snapshot.tile_size,
            snapshot.map_width,
            snapshot.map_height,
            my_fog,
            base_anchor,
            node_reach_mask,
            &self.assigned_build_targets,
            &self.contested_tile_cooldown,
        );
        eco_status.unclaimed_node_count = unclaimed_nodes.len();

        if self.stock_tactics {
            self.stock.advance(
                snapshot.tick,
                self.player,
                difficulty,
                base_anchor,
                &owned_friendly,
                &catalog,
                snapshot.tile_size,
                &unclaimed_nodes,
                &enemies,
            );
        }
        let prioritized_upgrades = find_prioritized_upgrades(
            &owned_friendly,
            &catalog,
            registry,
            &self.upgrading_structures,
            eco_status,
            max_tech_level,
        );
        let nearest_wreck = if difficulty.uses_upgrades_and_reclaim() {
            find_best_wreck(
                &perception.visible_wrecks,
                Some(base_anchor.to_world_center(snapshot.tile_size)),
                snapshot.tile_size,
                &enemies,
                &perception,
                node_reach_mask,
            )
        } else {
            None
        };

        // Strictly filter buildable structures by affordability (BEFORE 53x53 placement scans!),
        // difficulty tech/expansion limits, experimental tier gating, idle builders' actual
        // `can_build` lists, and fog-fair placement feasibility.
        let max_tier = difficulty.max_tech_tier();
        let allow_exp_fac = eco_status.allows_experimental_factory_now();
        let allow_exp_units = eco_status.allows_experimental_units();
        let allow_nuke = eco_status.allows_nukes();
        let allow_anti_nuke = eco_status.allows_anti_nuke();
        let max_ext = difficulty.max_extractors();
        let max_fac = difficulty.max_factories();

        let has_command_center = team_friendly.iter().any(|u| {
            catalog
                .get(u.unit_type)
                .is_some_and(|e| e.is_command_center)
        });
        let initial_reserved_sites: Vec<ReservedSite> = self
            .assigned_build_targets
            .iter()
            .map(|(bid, &tile)| {
                let layout = self
                    .assigned_build_types
                    .get(bid)
                    .and_then(|&ty| catalog.get(ty))
                    .map_or_else(|| rw_sim::StructureLayout::centered([3, 3]), |e| e.layout);
                (layout, tile)
            })
            .collect();
        let unplaced_blueprint_cost: i32 = self
            .assigned_build_targets
            .iter()
            .filter_map(|(bid, &tile)| {
                let &ty = self.assigned_build_types.get(bid)?;
                let entry = catalog.get(ty)?;
                let site_exists = team_friendly.iter().any(|s| {
                    s.is_structure
                        && (structure_anchor(s) == tile
                            || (entry.requires_resource_node
                                && catalog.get(s.unit_type).is_some_and(|e| {
                                    e.layout.occupied(structure_anchor(s)).contains(tile)
                                })))
                });
                (!site_exists).then_some(entry.direct_build_cost.max(0))
            })
            .fold(0_i32, i32::saturating_add);
        let spendable_credits = credits.saturating_sub(unplaced_blueprint_cost);
        let all_buildable: Vec<&CatalogEntry> = catalog
            .buildable_structures_with_hq(!has_command_center)
            .into_iter()
            .filter(|entry| {
                // Filter strictly by cumulative `direct_build_cost` (matching builder debit) and
                // tech/cap/builder eligibility; actual tile placement runs lazily in
                // `dispatch_parallel_builders` using an indexed bitset to avoid O(S*R^2) scans.
                if entry.direct_build_cost <= 0
                    || entry.direct_build_cost > spendable_credits
                    || entry.tech_tier > max_tier
                    || entry.tech_level > max_tech_level
                {
                    return false;
                }
                if entry.is_experimental_factory() && !allow_exp_fac {
                    return false;
                }
                if !entry.is_experimental_factory() && entry.is_experimental && !allow_exp_units {
                    return false;
                }
                if !allow_nuke && entry.is_nuke {
                    return false;
                }
                if !allow_anti_nuke && entry.is_anti_nuke {
                    return false;
                }
                if entry.is_factory
                    && classify_factory(entry, &catalog) == FactoryKind::Naval
                    && !water_profile.has_navigable_water
                {
                    return false;
                }
                if entry.is_extractor && eco_status.extractor_count >= max_ext {
                    return false;
                }
                if entry.is_factory
                    && !entry.is_experimental_factory()
                    && eco_status.total_factory_count >= max_fac
                {
                    return false;
                }
                if (entry.requires_resource_node || entry.is_extractor)
                    && unclaimed_nodes.is_empty()
                {
                    return false;
                }
                idle_builders.iter().any(|b| {
                    catalog
                        .get(b.unit_type)
                        .is_some_and(|be| be.can_build_structure(entry))
                })
            })
            .collect();

        // The snapshot carries the raw setting. Enforce the minimum per owner, counting
        // live mobile units, embarked transport passengers, and queued factory items so allied
        // AI slots strictly respect their own per-player cap without colliding with teammates.
        let unit_cap = usize::try_from(snapshot.unit_cap_per_team.max(1)).unwrap_or(usize::MAX);
        let mut remaining_unit_cap_slots: usize =
            if let Some((unit_count, unit_and_queue_count)) = owner_counts {
                let owned_live = usize::try_from(unit_count).unwrap_or(usize::MAX);
                let owned_used = usize::try_from(unit_and_queue_count)
                    .unwrap_or(usize::MAX)
                    .max(owned_live.saturating_add(self.pending_unit_completions.len()));
                unit_cap.saturating_sub(owned_used)
            } else {
                let team_unit_count = team_snap.map_or_else(
                    || team_friendly.iter().filter(|u| !u.is_structure).count(),
                    |t| usize::try_from(t.unit_count).unwrap_or(usize::MAX),
                );
                let embarked_passengers: usize = team_friendly
                    .iter()
                    .map(|u| usize::from(u.passenger_count))
                    .sum();
                unit_cap.saturating_sub(
                    team_unit_count
                        .saturating_add(embarked_passengers)
                        .saturating_add(self.pending_unit_completions.len()),
                )
            };

        // Strictly filter producible mobile units by unit cap, difficulty tier/experimental rules,
        // and completed producers' actual `can_produce` lists!
        let allow_starter = self.allow_starter_units;
        // Once an entire sea wave has exhausted its reachable objectives, leave
        // production capacity for other domains until a useful order appears.
        let surplus_ships = self.voyages.idle_fleet
            && owned_friendly
                .iter()
                .filter(|u| {
                    !u.is_structure
                        && u.move_domain == MoveDomain::Naval
                        && catalog
                            .get(u.unit_type)
                            .is_some_and(CatalogEntry::is_combat_capable)
                })
                .count()
                >= difficulty.naval_attack_wave_size();
        let all_producible: Vec<&CatalogEntry> = if remaining_unit_cap_slots == 0 {
            Vec::new()
        } else {
            catalog
                .producible_units_ext(allow_starter)
                .into_iter()
                .filter(|entry| {
                    entry.cost_credits > 0
                        && entry.tech_tier <= max_tier
                        && entry.tech_level <= max_tech_level
                        && (entry.move_domain != MoveDomain::Naval
                            || water_profile.has_navigable_water)
                        && !(surplus_ships
                            && entry.move_domain == MoveDomain::Naval
                            && entry.is_combat_capable())
                        && (allow_exp_units || !entry.is_experimental)
                        && producers.iter().any(|p| {
                            catalog
                                .get(p.unit_type)
                                .is_some_and(|pe| pe.can_produce_unit_ext(entry, allow_starter))
                        })
                })
                .collect()
        };

        // Priority 0: Queue Nuke Missiles & Anti-Nuke Interceptors inside completed owned silos /
        // launchers BEFORE computing `empty_ordnance_cost` so credits just spent on ordnance are
        // NEVER double-reserved!
        let mut cmds = Vec::new();
        if !trapped_builders.is_empty() {
            cmds.push(SimCommand::Player {
                player: self.player,
                command: PlayerCommand::Stop {
                    units: trapped_builders.clone(),
                },
            });
        }
        let mut remaining_credits = spendable_credits;
        let milestone_producers: &[&UnitSnapshot] = if remaining_unit_cap_slots == 0 {
            &[]
        } else {
            &all_completed_producers
        };
        let (_, pre_ordnance_milestone) = compute_tech_saving_reserve(
            eco_status,
            &catalog,
            &all_builders,
            milestone_producers,
            &all_buildable,
            &prioritized_upgrades,
            None,
        );
        let stock_upgrade_ctx =
            StockUpgradeContext::from_units(remaining_credits, &owned_friendly, &catalog);
        let mut ordnance_draw = || self.stock.next_upgrade_roll_100();
        emit_ordnance_queues(
            self.player,
            difficulty,
            self.stock_tactics,
            self.nukes_enabled,
            pre_ordnance_milestone,
            eco_status.exp_factory_count > 0 && eco_status.experimental_unit_count == 0,
            snapshot.tick,
            &owned_friendly,
            &catalog,
            world,
            &mut remaining_credits,
            &mut self.pending_nuke_completions,
            &mut self.pending_anti_nuke_completions,
            &self.pending_modular_slot_work,
            self.stock_tactics.then_some((
                &mut ordnance_draw as &mut dyn FnMut() -> u32,
                stock_upgrade_ctx,
            )),
            &mut cmds,
        );

        // Check if any owned Anti-Nuke Launcher or Nuke Silo (including sites currently under
        // construction or completed launchers we couldn't afford yet) STILL has 0 stored AND 0
        // queued ordnance AFTER `emit_ordnance_queues` so credits for its first ammo are reserved
        // without double-reserving ordnance already queued on this tick!
        let empty_anti_nuke_cost: Option<i32> = if allow_anti_nuke {
            owned_friendly
                .iter()
                .filter(|u| u.stored_anti_nukes == 0)
                .filter(|u| {
                    self.pending_anti_nuke_completions
                        .get(&u.id)
                        .is_none_or(|v| v.iter().all(|&t| t <= snapshot.tick))
                })
                .filter_map(|u| {
                    let e = catalog.get(u.unit_type)?;
                    e.is_structure.then_some(e.anti_nuke_cost).flatten()
                })
                .min()
        } else {
            None
        };
        let empty_nuke_cost: Option<i32> = if allow_nuke {
            owned_friendly
                .iter()
                .filter(|u| u.stored_nukes == 0)
                .filter(|u| {
                    self.pending_nuke_completions
                        .get(&u.id)
                        .is_none_or(|v| v.iter().all(|&t| t <= snapshot.tick))
                })
                .filter_map(|u| catalog.get(u.unit_type)?.nuke_missile_cost)
                .min()
        } else {
            None
        };
        let empty_ordnance_cost = empty_anti_nuke_cost.or(empty_nuke_cost);

        let (tech_reserve, milestone) = compute_tech_saving_reserve(
            eco_status,
            &catalog,
            &all_builders,
            milestone_producers,
            &all_buildable,
            &prioritized_upgrades,
            empty_ordnance_cost,
        );

        // Dedicated Loop 1 `ModularSpider` slot-outfitting pass: equips owned completed Modular
        // Spiders with balanced weapons/AA/LaserDefense/ShieldGen/Speed/Blink/AntiNuke and T1->T2
        // upgrades via `SimCommand::Player(PlayerCommand::ModularSlotAction)` (`P2AH-026`)!
        let modular_upgrade_ctx =
            StockUpgradeContext::from_units(remaining_credits, &owned_friendly, &catalog);
        let mut modular_draw = || self.stock.next_upgrade_roll_100();
        emit_modular_spider_outfitting(
            self.player,
            difficulty,
            self.nukes_enabled,
            snapshot.tick,
            &owned_friendly,
            &catalog,
            registry,
            world,
            eco_status,
            &mut remaining_credits,
            tech_reserve,
            &mut self.pending_modular_slot_work,
            self.stock_tactics.then_some((
                &mut modular_draw as &mut dyn FnMut() -> u32,
                modular_upgrade_ctx,
            )),
            &mut cmds,
        );

        // P2AH-019: Loop 1 `InstallBlink` upgrade purchase on `Hard+` (e.g. `experimental_gunship`).
        if difficulty >= AiDifficulty::Hard {
            for &unit in &owned_friendly {
                if unit.is_structure || unit.build_progress_pct < 100 {
                    continue;
                }
                let Some(proto) = registry.unit(unit.unit_type) else {
                    continue;
                };
                for &ab_id in &proto.abilities {
                    let Some(ab) = registry.ability(ab_id) else {
                        continue;
                    };
                    if ab.effect_kind() != rw_types::AbilityEffect::InstallBlink {
                        continue;
                    }
                    let cost = ab.energy_cost.max(0);
                    if remaining_credits.saturating_sub(tech_reserve) < cost {
                        continue;
                    }
                    let ready = world.map_or_else(
                        || {
                            self.ability_cooldowns
                                .get(&(unit.id, ab_id))
                                .is_none_or(|&t| t <= snapshot.tick)
                        },
                        |w| w.can_activate_ability(unit.id, ab, None, false),
                    );
                    if ready {
                        remaining_credits = remaining_credits.saturating_sub(cost);
                        if world.is_none() {
                            // `InstallBlink` is a permanent one-time upgrade; in snapshot-only
                            // mode (`UnitSnapshot` lacks `has_blink_upgrade`), mark it permanently
                            // installed so it is never re-cast every 600 ticks.
                            self.ability_cooldowns
                                .insert((unit.id, ab_id), Tick(u64::MAX));
                        }
                        cmds.push(SimCommand::Player {
                            player: self.player,
                            command: PlayerCommand::UseAbility {
                                units: vec![unit.id],
                                ability: ab_id,
                                target_point: None,
                                target_unit: None,
                            },
                        });
                    }
                }
            }
        }

        // Sync post-ordnance & post-outfitting credits into `eco_status` so candidate slotting
        // strictly reflects real remaining spendable credits!
        eco_status.credits = remaining_credits;

        let (orders, balance) = native_economy(
            self.player,
            eco_status,
            &owned_friendly,
            base_anchor,
            expansion_anchor,
            &idle_builders,
            &all_builders,
            &producers,
            &all_buildable,
            &all_producible,
            &prioritized_upgrades,
            nearest_wreck,
            &catalog,
            registry,
            &perception,
            &enemies,
            &unclaimed_nodes,
            resource_nodes,
            remaining_credits,
            &mut remaining_unit_cap_slots,
            tech_reserve,
            milestone,
            snapshot,
            map,
            self.cached_home_island.as_ref(),
            self.cached_hover_island.as_ref(),
            &mut self.route_cache,
            &mut self.assigned_build_targets,
            &mut self.assigned_build_types,
            &initial_reserved_sites,
            self.stock_tactics.then_some(&mut self.stock),
            &mut self.last_zone_build_tick,
            &mut self.last_expansion_tick,
            &mut self.upgrading_structures,
            &mut self.producer_queue_free_tick,
            &mut self.pending_builder_completions,
            &mut self.pending_t2_engineer_completions,
            &mut self.pending_combat_completions,
            &mut self.pending_transport_completions,
            &mut self.pending_experimental_completions,
            &mut self.pending_unit_completions,
            &mut self.next_order_id,
        );
        *available = balance;
        cmds.extend(orders);
        cmds
    }

    /// **Loop 2 (Squad Tactics & Combat Micro)**: Evaluates ALL active squads in one
    /// pass and emits concrete `MoveSquad`, `AttackMove`, `AttackTarget`,
    /// `UseAbility`, `LoadTransport`, `UnloadTransport`, and `LaunchNuke` commands.
    pub fn run_tactics_loop(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
    ) -> Vec<SimCommand> {
        self.run_tactics_loop_with_map(snapshot, registry, None)
    }

    /// **Loop 2 (Squad Tactics & Combat Micro)** with optional [`MapData`] access for passable
    /// island transport landing zones and water/island adaptation.
    pub fn run_tactics_loop_with_map(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        map: Option<&MapData>,
    ) -> Vec<SimCommand> {
        let empty = BTreeSet::new();
        self.plan_tactics(
            snapshot,
            registry,
            map,
            None,
            self.owner_credits(snapshot, None),
            &empty,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Loop 2 coordinates transports, grace period, scouting, and squad micro"
    )]
    fn plan_tactics(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        map: Option<&MapData>,
        world: Option<&SimWorld>,
        available: i32,
        eco_ordered_units: &BTreeSet<UnitId>,
    ) -> Vec<SimCommand> {
        let mut difficulty = self.decision_profile();
        if !self.can_act(snapshot) || world.is_some_and(|w| w.scenario_ai_disabled_for(self.player))
        {
            return Vec::new();
        }
        if world.is_some_and(|w| w.scenario_basic_ai_for(self.player))
            && difficulty > AiDifficulty::Easy
        {
            difficulty = AiDifficulty::Easy;
        }
        let catalog = self.catalog_for(registry);
        let intel_slot = difficulty
            .uses_intel_memory()
            .then_some(&mut self.intel_memory);
        let perception = TeamPerception::from_snapshot(snapshot, self.team, registry, intel_slot);

        let team_friendly = &perception.friendly_units;
        // Scope all combat squads, transports, and nuke silos strictly to `self.player` AND honor
        // `P2SC-003` unit-level `disable_unit_ai` / `ai_allow_full_use` scenario zones!
        let owned_friendly: Vec<&UnitSnapshot> = team_friendly
            .iter()
            .copied()
            .filter(|u| {
                u.owner == self.player
                    && world.is_none_or(|w| {
                        !w.scenario_unit_ai_disabled(u.id) || w.scenario_unit_ai_full_use(u.id)
                    })
            })
            .collect();
        let base_anchor = friendly_base_anchor_for_owner(
            &owned_friendly,
            team_friendly,
            &catalog,
            snapshot.tile_size,
        );
        let base_world = base_anchor.to_world_center(snapshot.tile_size);
        let home_radius = Fixed::from_int(24).saturating_mul(snapshot.tile_size);
        let water_profile = self.ensure_water_profile(snapshot, map, base_anchor);

        let enemies: Vec<&UnitSnapshot> = if difficulty == AiDifficulty::VeryEasy {
            perception
                .visible_enemies
                .iter()
                .copied()
                .filter(|e| e.pos.distance(base_world) <= home_radius)
                .collect()
        } else {
            perception.visible_enemies.clone()
        };

        // Keep `active_scout_sector` locked until that sector tile is actually explored in fog-of-war
        // AND remains reachable by our active combat forces (so land-only armies on maps like
        // `central_lake` never lock permanently onto an unreachable central lake island!).
        let has_air_combat = owned_friendly.iter().any(|u| {
            !u.is_structure
                && u.move_domain == MoveDomain::Air
                && catalog
                    .get(u.unit_type)
                    .is_some_and(|e| !e.is_builder && !e.is_pure_transport())
        });
        let has_hover_combat = owned_friendly.iter().any(|u| {
            !u.is_structure
                && matches!(u.move_domain, MoveDomain::Hover | MoveDomain::Amphibious)
                && catalog
                    .get(u.unit_type)
                    .is_some_and(|e| !e.is_builder && !e.is_pure_transport())
        });
        let army_scout_mask = if has_air_combat {
            None
        } else if has_hover_combat || water_profile.land_isolated {
            if water_profile.air_only_isolated {
                None
            } else {
                self.cached_hover_island.as_ref()
            }
        } else {
            self.cached_home_island.as_ref()
        };
        let my_fog = snapshot.fog.iter().find(|f| f.team == self.team);
        let next_scout_tile = if perception.unexplored_sectors.is_empty() {
            self.active_scout_sector = None;
            None
        } else {
            let still_unexplored = self.active_scout_sector.is_some_and(|t| {
                army_scout_mask.is_none_or(|mask| mask_contains_near(mask, t, 2))
                    && my_fog.is_none_or(|fog| {
                        !fog.reveal_all
                            && !fog_tile_bit(
                                &fog.explored,
                                snapshot.map_width,
                                snapshot.map_height,
                                t,
                            )
                    })
            });
            if !still_unexplored {
                let home_ring_probe = if perception.explored_pct < 35
                    && let Some(fog) = my_fog
                {
                    let probe_land_only =
                        !water_profile.is_water_heavy && !water_profile.air_only_isolated;
                    let probe_mask = if probe_land_only {
                        self.cached_home_island.as_ref()
                    } else if water_profile.air_only_isolated {
                        None
                    } else {
                        self.cached_hover_island.as_ref()
                    };
                    find_nearest_unexplored_expansion_probe(
                        snapshot,
                        map,
                        fog,
                        base_anchor,
                        &enemies,
                        &perception,
                        probe_mask,
                        probe_land_only,
                    )
                } else {
                    None
                };
                self.active_scout_sector = home_ring_probe.or_else(|| {
                    pick_reachable_opposite_sector(
                        &perception.unexplored_sectors,
                        base_anchor,
                        snapshot.map_width,
                        snapshot.map_height,
                        army_scout_mask,
                    )
                });
            }
            self.active_scout_sector
        };

        // Exact geometric world center `(map_width * tile_size / 2, map_height * tile_size / 2)`
        // so even-sized maps (e.g. `64x64`) have zero `(+0.5, +0.5)` bias between mirrored spawns.
        let map_center = Vec2Fx::new(
            Fixed::from_raw(
                i32::try_from(
                    (i64::from(snapshot.map_width) * i64::from(snapshot.tile_size.to_raw())) / 2,
                )
                .unwrap_or(i32::MAX),
            ),
            Fixed::from_raw(
                i32::try_from(
                    (i64::from(snapshot.map_height) * i64::from(snapshot.tile_size.to_raw())) / 2,
                )
                .unwrap_or(i32::MAX),
            ),
        );

        // Strictly fog-fair attack destination: nearest visible home threat -> nearest visible
        // enemy -> nearest IntelMemory structure/contact -> nearest Watch Tower radar blip ->
        // directive sector -> unexplored sector -> map center (ZERO Team 0 arena-order bias!).
        // Ally cooperation: also respond immediately when an allied teammate's structure on the
        // same team is under direct attack within `home_radius`!
        let allied_structure_positions: Vec<Vec2Fx> = team_friendly
            .iter()
            .filter(|u| u.owner != self.player && u.is_structure)
            .map(|u| u.pos)
            .collect();
        let home_threat_enemy = enemies
            .iter()
            .copied()
            .filter(|e| {
                e.pos.distance(base_world) <= home_radius
                    || allied_structure_positions
                        .iter()
                        .any(|&ally_pos| e.pos.distance(ally_pos) <= home_radius)
            })
            .min_by_key(|e| (dist_sq_i128(e.pos, base_world), !e.is_structure, e.id));
        let home_radar_blip = if difficulty == AiDifficulty::VeryEasy {
            None
        } else {
            perception
                .radar_blips
                .iter()
                .copied()
                .find(|b| b.pos.distance(base_world) <= home_radius)
        };
        let fair_non_visible_attack_point = if difficulty.uses_intel_memory() {
            perception
                .remembered_enemies
                .iter()
                .filter(|c| c.is_structure)
                .min_by_key(|c| (dist_sq_i128(c.pos, base_world), c.unit_id))
                .or_else(|| {
                    perception
                        .remembered_enemies
                        .iter()
                        .min_by_key(|c| (dist_sq_i128(c.pos, base_world), c.unit_id))
                })
                .map(|c| c.pos)
        } else {
            None
        }
        .or_else(|| {
            home_radar_blip
                .or_else(|| perception.radar_blips.first().copied())
                .map(|b| b.pos)
        })
        .or_else(|| {
            self.directive
                .attack_sector
                .map(|t| t.to_world_center(snapshot.tile_size))
        })
        .or_else(|| next_scout_tile.map(|t| t.to_world_center(snapshot.tile_size)))
        .unwrap_or(map_center);
        let fair_attack_point = home_threat_enemy
            .or_else(|| nearest_visible_enemy(&enemies, base_world))
            .map_or(fair_non_visible_attack_point, |e| e.pos);

        let eff_now = self.effective_tick(snapshot.tick);
        let in_attack_grace = eff_now.0 < difficulty.first_attack_grace_ticks();
        let home_under_threat = home_threat_enemy.is_some() || home_radar_blip.is_some();

        self.voyages.observe(&owned_friendly, snapshot, eff_now);
        let water = owned_friendly
            .iter()
            .any(|u| !u.is_structure && u.move_domain == MoveDomain::Naval)
            .then(|| {
                self.route_cache
                    .get(snapshot, map, &perception, MoveDomain::Naval)
            });
        // Real `LoadTransport` & `UnloadTransport` drops on `Medium+` (100% fog-fair, owned units only!).
        if self.stock_tactics {
            self.stock.recruit(
                &owned_friendly,
                &catalog,
                difficulty,
                snapshot.tick,
                snapshot.tile_size,
                self.cached_home_island.as_ref(),
                self.cached_hover_island.as_ref(),
                water.as_deref(),
                &mut self.attack_wave_count,
            );
        }
        let (transport_cmds, reserved_for_transport) = run_transport_controller(
            self.player,
            difficulty,
            eff_now,
            snapshot,
            map,
            world,
            &perception,
            &owned_friendly,
            base_world,
            &enemies,
            &catalog,
            self.cached_home_island.as_ref(),
            water_profile,
            Some(fair_attack_point),
            in_attack_grace,
            home_under_threat,
            &self.stock.defenders,
            &mut self.route_cache,
            &mut self.voyages,
            &mut self.loading_transports,
            &mut self.unloading_transports,
            &mut self.next_order_id,
        );

        let land_threshold = self.assault_wave_size(difficulty, false);
        let naval_threshold = self.assault_wave_size(difficulty, true);
        self.cast_requests
            .retain(|&(_, tick)| tick == snapshot.tick);
        // P2AH-020: Dynamic credit reserve floor (never hardcode `$16,000`!) so `$150–$250`
        // tactical abilities (`SpawnPods`, `Emp`, `AreaHeal`, `ShieldBoost`) work normally.
        let mut casts = CastPlan {
            world,
            available,
            reserve_floor: 0,
            now: snapshot.tick,
            requests: &mut self.cast_requests,
        };
        self.ability_cooldowns
            .retain(|_, tick| *tick > snapshot.tick);
        if let Some(world) = world {
            self.ability_cooldowns.clear();
            for unit in &owned_friendly {
                if let Some(live) = world.unit(unit.id) {
                    for (ab, &remaining) in world
                        .unit_abilities(live.unit_type)
                        .zip(&live.ability_cooldowns)
                    {
                        if remaining > 0 {
                            self.ability_cooldowns.insert(
                                (unit.id, ab.id),
                                snapshot.tick.advancing(u64::from(remaining)),
                            );
                        }
                    }
                    for item in &live.work_queue {
                        let queued_ability = match item.kind {
                            rw_sim::ActionWorkKind::CastBlink { ability_id, .. }
                            | rw_sim::ActionWorkKind::LaunchScoutPod { ability_id, .. }
                            | rw_sim::ActionWorkKind::BugBeeExplode { ability_id } => {
                                Some(ability_id)
                            }
                            _ => None,
                        };
                        if let Some(ab_id) = queued_ability {
                            self.ability_cooldowns
                                .entry((unit.id, ab_id))
                                .or_insert_with(|| snapshot.tick.advancing(1));
                        }
                    }
                }
            }
        }
        self.submerge_toggle_cooldowns
            .retain(|&uid, &mut ready_tick| {
                ready_tick > snapshot.tick && owned_friendly.iter().any(|u| u.id == uid)
            });

        // Decide when to dive, surface or transform using visible enemies and terrain.
        // P2AH-045: Pass cached `water_bridges` into `dive_allowed` instead of recomputing O(W*H) per unit.
        let cached_bridges = map.map(|m| self.route_cache.water_bridges_for(m));
        let mut micro_cmds = Vec::new();
        if difficulty.uses_abilities() {
            emit_sub_and_amphib_micro(
                self.player,
                &owned_friendly,
                &enemies,
                &catalog,
                registry,
                water_profile,
                snapshot,
                map,
                cached_bridges.as_deref().map(Vec::as_slice),
                &mut self.submerge_toggle_cooldowns,
                &self.ability_cooldowns,
                &mut casts,
                &mut micro_cmds,
            );
        }

        let mut squads = build_tactical_squads(
            &owned_friendly,
            &catalog,
            registry,
            world,
            &reserved_for_transport,
            &self.ability_cooldowns,
            snapshot.tick,
            snapshot.tile_size,
            base_anchor,
            base_world,
            snapshot.map_width,
            snapshot.map_height,
            home_under_threat,
            difficulty.defense_squad_size(),
            self.stock_tactics.then_some(&self.stock),
        );
        if let Some(routes) = &water {
            // A single spatial cluster can straddle a bank or contain ships with different guns.
            let mut next = u32::try_from(squads.len()).unwrap_or_default();
            let mut split = Vec::new();
            for mut squad in squads {
                if squad.domain != MoveDomain::Naval {
                    split.push(squad);
                    continue;
                }
                let mut groups: BTreeMap<(Option<usize>, UnitTypeId, bool), Vec<&UnitSnapshot>> =
                    BTreeMap::new();
                for &u in &owned_friendly {
                    if squad.units.contains(&u.id) {
                        // P4AH-007: Snap shoreline/factory-footprint ships to their nearest
                        // adjacent water region and preserve landlocked ships in a `None` bucket
                        // instead of silently dropping them from naval cohorts.
                        let region =
                            routes.nearest_region(TilePos::from_world(u.pos, snapshot.tile_size));
                        groups
                            .entry((region, u.unit_type, u.is_submerged))
                            .or_default()
                            .push(u);
                    }
                }
                for (i, members) in groups.values().enumerate() {
                    if i > 0 {
                        next = next.saturating_add(1);
                        squad.squad_id = SquadId(next);
                    }
                    let mut fleet = summarize_squad_cluster(
                        squad.squad_id,
                        squad.domain,
                        squad.is_home_defense,
                        members,
                        &catalog,
                        registry,
                        world,
                        &self.ability_cooldowns,
                        snapshot.tick,
                    );
                    fleet.stock_launched = squad.stock_launched;
                    split.push(fleet);
                }
            }
            squads = split;
        }
        self.squad_last_formation
            .retain(|sid, _| squads.iter().any(|sq| sq.squad_id == *sid));
        let ready_nuke_silos: Vec<&UnitSnapshot> =
            if self.nukes_enabled && (self.stock_tactics || difficulty.uses_nukes()) {
                owned_friendly
                    .iter()
                    .copied()
                    .filter(|u| {
                        // AIN017: Skip silos that already have an active 210-tick launch countdown.
                        u.stored_nukes > 0
                            && world.is_none_or(|w| {
                                w.unit(u.id)
                                    .is_some_and(|live| live.pending_nuke_launch.is_none())
                            })
                    })
                    .collect()
            } else {
                Vec::new()
            };

        // Strategic nukes ONLY target currently visible enemy clusters OR fairly remembered
        // scouted enemy structures in `IntelMemory` that pass strict friendly-fire exclusion
        // (`>= 18` tiles from ANY friendly/allied structure and never trading more friendly army
        // value than enemy value) — iterating ALL ready silos against each silo's dynamic
        // `nuke_spec.min_range` (`13.0t`) to pick any valid `(silo, target, value, cluster)`!
        let fair_nuke_strike: Option<(UnitId, Vec2Fx, u64, usize)> = if ready_nuke_silos.is_empty()
        {
            None
        } else {
            let mut chosen: Option<(UnitId, Vec2Fx, u64, usize)> = None;
            let has_nuke_worthy_visible = enemies.len() >= 3
                || enemies.iter().any(|e| {
                    e.is_structure
                        || catalog
                            .get(e.unit_type)
                            .is_some_and(|c| c.is_experimental || c.cost_credits >= 3_000)
                });
            let silo_launch_bounds_px = |unit_type: UnitTypeId| -> (f32, Option<f32>) {
                world
                    .and_then(|w| w.nuke_launch_range_bounds_px(unit_type))
                    .unwrap_or_else(|| {
                        catalog.get(unit_type).map_or((0.0_f32, None), |e| {
                            (fixed_to_px_f32(e.nuke_min_range), e.nuke_max_range_px())
                        })
                    })
            };
            if has_nuke_worthy_visible {
                // P4AH-003: Precompute spatial-grid nuke cluster scores once across all ready
                // silos instead of repeating `O(S × E × (F + E))` scans per silo.
                let nuke_index = NukeClusterIndex::build(
                    &enemies,
                    team_friendly,
                    &catalog,
                    base_world,
                    snapshot.tile_size,
                );
                for &silo in &ready_nuke_silos {
                    let (nuke_min_range_px, nuke_max_range_px) =
                        silo_launch_bounds_px(silo.unit_type);
                    if let Some((target_pos, target_val, cluster_sz)) =
                        nuke_index.select_for_silo(silo.pos, nuke_min_range_px, nuke_max_range_px)
                    {
                        chosen = Some((silo.id, target_pos, target_val, cluster_sz));
                        break;
                    }
                }
            }
            chosen.or_else(|| {
                if !difficulty.uses_intel_memory() {
                    return None;
                }
                for &silo in &ready_nuke_silos {
                    let (nuke_min_range_px, nuke_max_range_px) =
                        silo_launch_bounds_px(silo.unit_type);
                    if let Some((target_pos, target_val, cluster_sz)) =
                        select_best_remembered_nuke_target(
                            &perception.remembered_enemies,
                            &enemies,
                            team_friendly,
                            &catalog,
                            base_world,
                            silo.pos,
                            nuke_min_range_px,
                            nuke_max_range_px,
                            snapshot.tile_size,
                        )
                    {
                        return Some((silo.id, target_pos, target_val, cluster_sz));
                    }
                }
                None
            })
        };
        let offense_units: usize = squads
            .iter()
            .filter(|s| !s.is_home_defense && s.domain != MoveDomain::Naval)
            .map(|s| s.units.len())
            .sum();
        let total_combat_units: usize = squads.iter().map(|s| s.units.len()).sum();
        let has_experimental_unit = owned_friendly.iter().any(|u| {
            !u.is_structure
                && catalog
                    .get(u.unit_type)
                    .is_some_and(|e| e.is_experimental && e.is_combat_capable())
        });
        let posture_wave_opt = land_threshold;
        let turtle_defend_only = posture_wave_opt.is_none();
        let assault_wave_size = if let Some(base_wave) = posture_wave_opt {
            if has_experimental_unit && !self.stock_tactics {
                difficulty.min_attack_wave_size().min(base_wave)
            } else {
                base_wave
            }
        } else {
            usize::MAX
        };
        let was_active = self.attack_wave_active;
        // P2AH-015: Persist `active_wave_size` captured at launch so next-wave size escalations
        // NEVER cancel a committed assault wave 0.4–0.75s after launch while marching through fog!
        if self.stock_tactics {
            self.attack_wave_active = !in_attack_grace
                && !turtle_defend_only
                && self.stock.assaults.iter().any(|g| !g.naval && g.launched);
            if !self.attack_wave_active {
                self.active_wave_size = 0;
            }
        } else if turtle_defend_only || in_attack_grace || offense_units == 0 {
            self.attack_wave_active = false;
            self.active_wave_size = 0;
        } else if offense_units >= assault_wave_size {
            self.attack_wave_active = true;
            if !was_active {
                self.active_wave_size = assault_wave_size;
                self.attack_wave_count = self.attack_wave_count.saturating_add(1);
            }
        } else if was_active {
            let committed_size = self.active_wave_size.max(2);
            let disband_threshold = (committed_size / 3).max(2);
            if offense_units <= disband_threshold {
                self.attack_wave_active = false;
                self.active_wave_size = 0;
            }
        }
        // Early grace period protects lower-difficulty opponents from early rushes, while home
        // defense within `home_radius` ALWAYS responds immediately regardless of grace or Turtle!
        let wave_ready = home_under_threat
            || (!in_attack_grace && !turtle_defend_only && self.attack_wave_active);
        // Troops already fighting away from home cannot fill a new wave.
        // Assemble reinforcements together before sending them to the front.
        let staged_units: usize = squads
            .iter()
            .filter(|s| {
                !s.is_home_defense
                    && s.domain != MoveDomain::Naval
                    && s.centroid.distance(base_world) <= home_radius
            })
            .map(|s| s.units.len())
            .sum();
        let need_home_expansion_scout = difficulty.uses_active_scouting()
            && perception.fog_active
            && perception.explored_pct < 35
            && total_combat_units >= 2
            && !home_under_threat;
        let need_active_scout = (enemies.is_empty()
            && (!difficulty.uses_intel_memory() || perception.remembered_enemies.is_empty()))
            || need_home_expansion_scout;
        let enemy_on_home_island = self.cached_home_island.as_ref().is_none_or(|mask| {
            enemies
                .iter()
                .any(|e| mask.contains(TilePos::from_world(e.pos, snapshot.tile_size)))
                || perception
                    .remembered_enemies
                    .iter()
                    .any(|e| mask.contains(TilePos::from_world(e.pos, snapshot.tile_size)))
        });
        // P4AH-004 / SA048: Even when another static map spawn sits across water (`land_isolated`),
        // allow land squads to explore any other static spawn sharing our home continent until
        // scouted so land armies are never frozen without reading hidden `active_spawns`.
        let unexplored_home_spawn = map.is_some_and(|m| {
            self.cached_home_island.as_ref().is_some_and(|mask| {
                let fog = snapshot.fog.iter().find(|f| f.team == self.team);
                m.spawns.iter().any(|&sp| {
                    sp.x.abs_diff(base_anchor.x)
                        .max(sp.y.abs_diff(base_anchor.y))
                        > 10
                        && mask_contains_near(mask, sp, 3)
                        && fog.is_none_or(|f| {
                            !f.reveal_all
                                && !fog_tile_bit(
                                    &f.explored,
                                    snapshot.map_width,
                                    snapshot.map_height,
                                    sp,
                                )
                        })
                })
            })
        });
        let enemy_on_hover_island = self.cached_hover_island.as_ref().is_none_or(|mask| {
            enemies
                .iter()
                .any(|e| mask.contains(TilePos::from_world(e.pos, snapshot.tile_size)))
        });

        let hostile_scan_radius = Fixed::from_int(24).saturating_mul(snapshot.tile_size);
        let splash_scan_radius = Fixed::from_int(8).saturating_mul(snapshot.tile_size);

        // Pre-compute per-squad stranding, nearby hostile counts, and power ratio so stranded or
        // staging squads don't get spurious attack orders when no active threat exists.
        let mut eligibility = Vec::with_capacity(squads.len());
        for sq in &squads {
            let sq_tile = TilePos::from_world(sq.centroid, snapshot.tile_size);
            let sq_on_home_island = self
                .cached_home_island
                .as_ref()
                .is_none_or(|mask| mask.contains(sq_tile));
            let sq_on_hover_island = self
                .cached_hover_island
                .as_ref()
                .is_none_or(|mask| mask.contains(sq_tile));
            let domain_stranded = match sq.domain {
                MoveDomain::Air => false,
                MoveDomain::Land => {
                    water_profile.land_isolated
                        && sq_on_home_island
                        && !enemy_on_home_island
                        && !unexplored_home_spawn
                        && !home_under_threat
                }
                MoveDomain::Hover | MoveDomain::Amphibious => {
                    water_profile.air_only_isolated
                        && sq_on_hover_island
                        && !enemy_on_hover_island
                        && !home_under_threat
                }
                MoveDomain::Naval => {
                    water_profile.air_only_isolated
                        && !water_profile.has_navigable_water
                        && sq_on_hover_island
                        && !enemy_on_hover_island
                        && !home_under_threat
                }
            };

            let mut nearby_hostiles = 0_usize;
            for &e in &enemies {
                if e.pos.distance(sq.centroid) <= hostile_scan_radius {
                    nearby_hostiles = nearby_hostiles.saturating_add(1);
                }
            }
            let under_splash = perception.visible_enemy_projectiles.iter().any(|p| {
                p.splash_radius > Fixed::ZERO
                    && p.target_pos.distance(sq.centroid) <= splash_scan_radius
            });

            // Naval squads use RW's naval wave threshold (`5` normal vs `10` Impossible) unless home threatened!
            let squad_wave_ready = if sq.is_home_defense || home_under_threat {
                true
            } else if let Some(launched) = sq.stock_launched {
                launched && !in_attack_grace && !turtle_defend_only
            } else if sq.domain == MoveDomain::Naval {
                let naval_req = naval_threshold.unwrap_or(usize::MAX);
                !in_attack_grace && sq.units.len() >= naval_req
            } else if sq.centroid.distance(base_world) <= home_radius
                && staged_units < offense_units
            {
                wave_ready && staged_units >= assault_wave_size
            } else {
                wave_ready
            };
            let can_engage = !domain_stranded
                && (sq.is_home_defense
                    || squad_wave_ready
                    || (nearby_hostiles > 0 && sq.domain != MoveDomain::Naval));
            eligibility.push(SquadReadiness {
                stranded: domain_stranded,
                engage: can_engage,
                splash: under_splash,
                local_center: if sq.is_home_defense
                    || (home_under_threat && !self.attack_wave_active)
                {
                    Some(home_threat_enemy.map_or(base_world, |e| e.pos))
                } else if !squad_wave_ready {
                    Some(sq.centroid)
                } else {
                    None
                },
            });
        }

        // Blocked factory exit recovery: if idle non-working owned mobile units sit directly on a
        // completed factory's exit clearance (`<= 2.5` tiles), nudge them ~4.5 tiles outward along
        // a domain-passable direction so newly produced units never stall on blocked factory exits
        // (even after `producer_queue_free_tick` expires while a finished unit waits to spawn).
        let mut exit_clear_cmds: Vec<SimCommand> = Vec::new();
        let exit_block_r = Fixed::from_ratio(5, 2).saturating_mul(snapshot.tile_size);
        let nudge_dist = Fixed::from_ratio(9, 2).saturating_mul(snapshot.tile_size);
        let max_x = Fixed::from_int(
            i16::try_from(snapshot.map_width.saturating_sub(2).max(1)).unwrap_or(i16::MAX),
        )
        .saturating_mul(snapshot.tile_size);
        let max_y = Fixed::from_int(
            i16::try_from(snapshot.map_height.saturating_sub(2).max(1)).unwrap_or(i16::MAX),
        )
        .saturating_mul(snapshot.tile_size);
        let mut nudged_units: Vec<UnitId> = Vec::new();
        let mut micro_ordered_units: BTreeSet<UnitId> = BTreeSet::new();
        for cmd in &micro_cmds {
            collect_ordered_units(cmd, &mut micro_ordered_units);
        }
        for &fac in &owned_friendly {
            if !fac.is_structure
                || fac.build_progress_pct < 100
                || !catalog.get(fac.unit_type).is_some_and(|e| e.is_factory)
            {
                continue;
            }
            let mut blockers_by_domain: BTreeMap<MoveDomain, Vec<UnitId>> = BTreeMap::new();
            for &u in &owned_friendly {
                if !u.is_structure
                    && !u.is_moving
                    && !u.has_active_order
                    && u.work_beam_kind == work_beam_kind::NONE
                    && !self.assigned_build_targets.contains_key(&u.id)
                    && !reserved_for_transport.contains(&u.id)
                    && !eco_ordered_units.contains(&u.id)
                    && !micro_ordered_units.contains(&u.id)
                    && !nudged_units.contains(&u.id)
                    && u.pos.distance(fac.pos) <= exit_block_r
                {
                    blockers_by_domain
                        .entry(u.move_domain)
                        .or_default()
                        .push(u.id);
                }
            }
            let fac_tile = TilePos::from_world(fac.pos, snapshot.tile_size);
            let (fwd_x, fwd_y) = symmetric_forward_dir_to_map_center(
                fac_tile,
                snapshot.map_width,
                snapshot.map_height,
            );
            for (domain, blockers) in blockers_by_domain {
                if blockers.is_empty() {
                    continue;
                }
                nudged_units.extend_from_slice(&blockers);
                let dir = (map_center - fac.pos).normalized_or_zero();
                let step = if dir == Vec2Fx::ZERO {
                    Vec2Fx::new(Fixed::ZERO, nudge_dist)
                } else {
                    dir * nudge_dist
                };
                let default_dest = Vec2Fx::new(
                    (fac.pos.x + step.x).clamp(snapshot.tile_size, max_x),
                    (fac.pos.y + step.y).clamp(snapshot.tile_size, max_y),
                );
                let default_tile = TilePos::from_world(default_dest, snapshot.tile_size);
                let nudge_tile_ok = |tile: TilePos| -> bool {
                    if tile.x < 1
                        || tile.y < 1
                        || tile.x >= i32::from(snapshot.map_width).saturating_sub(1)
                        || tile.y >= i32::from(snapshot.map_height).saturating_sub(1)
                    {
                        return false;
                    }
                    // P2AH-041: Use real `terrain_passable_at` (allowing Bridge/ResourceNode)
                    // AND exclude `perception.known_sites` so nudged units aren't sent into buildings.
                    let terrain_ok = map.map_or_else(
                        || is_tile_build_passable(snapshot, None, &[], tile, domain, false),
                        |m| rw_sim::pathing::terrain_passable_at(m, tile, domain, false),
                    );
                    terrain_ok && !perception.is_tile_known_blocked(tile, snapshot.tile_size)
                };
                let dest = if nudge_tile_ok(default_tile) {
                    default_dest
                } else {
                    let mut best: Option<(i64, (i64, i64), TilePos)> = None;
                    for dy in -5_i32..=5 {
                        for dx in -5_i32..=5 {
                            let d2 = i64::from(dx * dx + dy * dy);
                            if !(12..=30).contains(&d2) {
                                continue;
                            }
                            let cand = TilePos::new(fac_tile.x + dx, fac_tile.y + dy);
                            if !nudge_tile_ok(cand) {
                                continue;
                            }
                            let score = dist_sq_to_map_center_4x(
                                cand,
                                snapshot.map_width,
                                snapshot.map_height,
                            );
                            let tie = symmetric_local_tie_key(cand, fac_tile, fwd_x, fwd_y);
                            if best
                                .is_none_or(|(bs, bt, _)| score < bs || (score == bs && tie < bt))
                            {
                                best = Some((score, tie, cand));
                            }
                        }
                    }
                    best.map_or(default_dest, |(_, _, t)| {
                        t.to_world_center(snapshot.tile_size)
                    })
                };
                let order_id = OrderId(self.next_order_id);
                self.next_order_id = self.next_order_id.saturating_add(1);
                exit_clear_cmds.push(SimCommand::Player {
                    player: self.player,
                    command: PlayerCommand::Move {
                        order_id,
                        units: blockers,
                        destination: dest,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                });
            }
        }

        let mut out = transport_cmds;
        out.extend(micro_cmds);
        out.extend(exit_clear_cmds);
        out.extend(native_tactics(
            self.player,
            difficulty,
            eff_now,
            &squads,
            &owned_friendly,
            &enemies,
            &nudged_units,
            fair_nuke_strike.map(|(s, p, _, _)| (s, p)),
            fair_attack_point,
            fair_non_visible_attack_point,
            need_active_scout
                .then_some(next_scout_tile)
                .flatten()
                .map(|t| t.to_world_center(snapshot.tile_size)),
            base_anchor,
            base_world,
            &eligibility,
            &mut self.voyages,
            water.as_deref(),
            self.cached_home_island.as_ref(),
            self.cached_hover_island.as_ref(),
            self.directive.target_priority,
            snapshot,
            map,
            &perception,
            &catalog,
            registry,
            &mut casts,
            &self.submerge_toggle_cooldowns,
            &mut self.squad_last_formation,
            &mut self.next_order_id,
        ));
        // P2AH-017: When `world.is_none()` (snapshot-only entry points), record optimistic
        // ability cooldowns from `ab.cooldown_ticks` for accepted casts so `UseAbility` is NOT
        // spammed on every subsequent tactics tick!
        if world.is_none() {
            for cmd in &out {
                if let SimCommand::Player {
                    command: PlayerCommand::UseAbility { units, ability, .. },
                    ..
                } = cmd
                    && let Some(ab) = registry.ability(*ability)
                {
                    let cd_ticks = u64::from(ab.cooldown_ticks).max(60);
                    for &uid in units {
                        self.ability_cooldowns
                            .insert((uid, *ability), snapshot.tick.advancing(cd_ticks));
                    }
                }
            }
        }
        out
    }

    /// **Loop 3 (Grand Strategy)**: Evaluates semantic map sectors, economy ratios, and scouted
    /// enemy army mix, emitting [`SimCommand::AiDirectiveUpdate`].
    pub fn run_grand_strategy_loop(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
    ) -> Vec<SimCommand> {
        self.run_grand_strategy_loop_with_map(snapshot, registry, None)
    }

    /// **Loop 3 (Grand Strategy)** with optional [`MapData`] access so exact island BFS water
    /// profiles are computed on the very first tick instead of falling back to elevation heuristics.
    pub fn run_grand_strategy_loop_with_map(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        map: Option<&MapData>,
    ) -> Vec<SimCommand> {
        self.run_grand_strategy_internal(snapshot, registry, map, None)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Loop 3 computes fog-fair power/tech/water theater summaries and applies strategic posture"
    )]
    fn run_grand_strategy_internal(
        &mut self,
        snapshot: &WorldRenderSnapshot,
        registry: &BakedRegistry,
        map: Option<&MapData>,
        world: Option<&SimWorld>,
    ) -> Vec<SimCommand> {
        let mut difficulty = self.decision_profile();
        if !self.can_act(snapshot) || world.is_some_and(|w| w.scenario_ai_disabled_for(self.player))
        {
            return Vec::new();
        }
        if world.is_some_and(|w| w.scenario_basic_ai_for(self.player))
            && difficulty > AiDifficulty::Easy
        {
            difficulty = AiDifficulty::Easy;
        }
        let catalog = self.catalog_for(registry);

        let intel_slot = difficulty
            .uses_intel_memory()
            .then_some(&mut self.intel_memory);
        let perception = TeamPerception::from_snapshot(snapshot, self.team, registry, intel_slot);

        let owned_friendly: Vec<&UnitSnapshot> = perception
            .friendly_units
            .iter()
            .copied()
            .filter(|u| {
                u.owner == self.player
                    && world.is_none_or(|w| {
                        !w.scenario_unit_ai_disabled(u.id) || w.scenario_unit_ai_full_use(u.id)
                    })
            })
            .collect();
        let friendly_anchor = friendly_base_anchor_for_owner(
            &owned_friendly,
            &perception.friendly_units,
            &catalog,
            snapshot.tile_size,
        );
        let base_world = friendly_anchor.to_world_center(snapshot.tile_size);
        let home_radius = Fixed::from_int(24).saturating_mul(snapshot.tile_size);

        // Separate combat power (mobile combat forces + static defenses) from economic structures
        // so CC value never triggers bogus `TimingPush` with 0 combat units!
        let mut friendly_combat_power = 0_u32;
        let mut own_combat_units = 0_u32;
        for &unit in &perception.friendly_units {
            let entry = catalog.get(unit.unit_type);
            let cost = entry.map_or(100_u32, |e| {
                u32::try_from(e.cost_credits.max(100)).unwrap_or(100)
            });
            let is_combat = entry.is_some_and(|e| {
                (!e.is_structure
                    && !e.is_builder
                    && !e.is_pure_transport()
                    && e.is_combat_capable())
                    || (!e.is_command_center
                        && !e.is_factory
                        && !e.is_extractor
                        && (e.is_turret || e.is_laser_defense))
            });
            if is_combat {
                friendly_combat_power = friendly_combat_power.saturating_add(cost);
            }
            if let Some(e) = entry
                && !e.is_structure
                && !e.is_builder
                && !e.is_pure_transport()
                && e.is_combat_capable()
            {
                own_combat_units = own_combat_units.saturating_add(1);
            }
        }

        let mut enemy_power = 0_u32;
        let mut enemy_air_count = 0_u32;
        let mut enemy_naval_count = 0_u32;
        let mut home_under_threat = false;
        // Track the nearest confirmed enemy base / production / threat cluster cleanly across
        // 2-10 player FFA & team games (never overwriting with the last arena-order enemy!).
        let mut best_enemy_anchor: Option<(i64, i64, UnitId, TilePos)> = None;
        let base_struct_bonus_raw = i64::from(
            Fixed::from_int(6)
                .saturating_mul(snapshot.tile_size)
                .to_raw(),
        );
        let visible_freshness_bonus_raw = i64::from(
            Fixed::from_int(4)
                .saturating_mul(snapshot.tile_size)
                .to_raw(),
        );
        let home_threat_bonus_raw = i64::from(
            Fixed::from_int(12)
                .saturating_mul(snapshot.tile_size)
                .to_raw(),
        );

        for &unit in &perception.visible_enemies {
            let dist = unit.pos.distance(base_world);
            if difficulty == AiDifficulty::VeryEasy && dist > home_radius {
                continue;
            }
            if dist <= home_radius {
                home_under_threat = true;
            }
            let entry = catalog.get(unit.unit_type);
            let cost = entry.map_or(100_u32, |e| {
                u32::try_from(e.cost_credits.max(100)).unwrap_or(100)
            });
            enemy_power = enemy_power.saturating_add(cost);
            if unit.move_domain == MoveDomain::Air {
                enemy_air_count = enemy_air_count.saturating_add(1);
            } else if unit.move_domain == MoveDomain::Naval {
                enemy_naval_count = enemy_naval_count.saturating_add(1);
            }

            let is_key_base = unit.is_structure
                && entry.is_some_and(|e| e.is_factory || e.is_extractor || e.is_command_center);
            let raw_dist = i64::from(dist.to_raw());
            let mut eff_dist = raw_dist.saturating_sub(visible_freshness_bonus_raw);
            if is_key_base {
                eff_dist = eff_dist.saturating_sub(base_struct_bonus_raw);
            }
            if dist <= home_radius {
                eff_dist = eff_dist.saturating_sub(home_threat_bonus_raw);
            }
            let cand = (
                eff_dist,
                raw_dist,
                unit.id,
                TilePos::from_world(unit.pos, snapshot.tile_size),
            );
            if best_enemy_anchor.is_none_or(|cur| (cand.0, cand.1, cand.2) < (cur.0, cur.1, cur.2))
            {
                best_enemy_anchor = Some(cand);
            }
        }

        if difficulty.uses_intel_memory() {
            for contact in &perception.remembered_enemies {
                enemy_power = enemy_power.saturating_add(contact.cost_credits);
                let entry = catalog.get(contact.unit_type);
                if contact.move_domain == MoveDomain::Air {
                    enemy_air_count = enemy_air_count.saturating_add(1);
                } else if contact.move_domain == MoveDomain::Naval {
                    enemy_naval_count = enemy_naval_count.saturating_add(1);
                }
                let is_key_base = contact.is_structure
                    && entry.is_some_and(|e| e.is_factory || e.is_extractor || e.is_command_center);
                let raw_dist = i64::from(contact.pos.distance(base_world).to_raw());
                let eff_dist = if is_key_base {
                    raw_dist.saturating_sub(base_struct_bonus_raw)
                } else {
                    raw_dist
                };
                let cand = (eff_dist, raw_dist, contact.unit_id, contact.tile);
                if best_enemy_anchor
                    .is_none_or(|cur| (cand.0, cand.1, cand.2) < (cur.0, cur.1, cur.2))
                {
                    best_enemy_anchor = Some(cand);
                }
            }
        }

        for blip in &perception.unremembered_radar_blips {
            let blip_pos = blip.pos;
            let dist = blip_pos.distance(base_world);
            if difficulty == AiDifficulty::VeryEasy && dist > home_radius {
                continue;
            }
            if dist <= home_radius {
                home_under_threat = true;
            }
            // Conservative unidentified radar signature estimate (never leaks exact unit type/cost!).
            enemy_power = enemy_power.saturating_add(150);
            if blip.domain == MoveDomain::Air {
                enemy_air_count = enemy_air_count.saturating_add(1);
            } else if blip.domain == MoveDomain::Naval {
                enemy_naval_count = enemy_naval_count.saturating_add(1);
            }
        }

        let enemy_anchor: Option<TilePos> =
            best_enemy_anchor.map(|(_, _, _, tile)| tile).or_else(|| {
                perception
                    .radar_blips
                    .first()
                    .map(|blip| TilePos::from_world(blip.pos, snapshot.tile_size))
            });

        let water_profile = self.ensure_water_profile(snapshot, map, friendly_anchor);
        let strat_scout_mask = if !water_profile.land_isolated {
            self.cached_home_island.as_ref()
        } else if !water_profile.air_only_isolated {
            self.cached_hover_island.as_ref()
        } else {
            None
        };

        // When no enemy has been scouted yet, NEVER reveal the enemy HQ — target an unexplored
        // scouting sector on `Hard+` (or `None` below `Hard`), preferring reachable mainland sectors.
        let fair_attack_sector = enemy_anchor.or_else(|| {
            if difficulty.uses_active_scouting() {
                pick_reachable_opposite_sector(
                    &perception.unexplored_sectors,
                    friendly_anchor,
                    snapshot.map_width,
                    snapshot.map_height,
                    strat_scout_mask,
                )
            } else {
                None
            }
        });

        let own_credits = self.owner_credits(snapshot, world);
        let own_income = self.owner_income_per_sec(snapshot, world);

        let mut directive = native_strategy(
            snapshot.tick,
            friendly_combat_power,
            enemy_power,
            enemy_air_count,
            enemy_naval_count,
            own_combat_units,
            own_credits,
            own_income,
            home_under_threat,
            friendly_anchor,
            fair_attack_sector,
            water_profile.is_water_heavy && water_profile.has_navigable_water,
            water_profile.air_only_isolated,
        );
        let candidate_posture = directive.posture;

        // Posture hold hysteresis: prevent rapid Loop 3 posture oscillation every 2-5s while
        // bypassing immediately for emergencies (`CounterAir`, `CounterNaval`, or `Turtle` under
        // active base attack).
        let is_emergency = (candidate_posture == AiPosture::CounterAir && enemy_air_count >= 3)
            || (candidate_posture == AiPosture::CounterNaval
                && enemy_naval_count >= 3
                && water_profile.has_navigable_water)
            || (candidate_posture == AiPosture::Turtle && home_under_threat);
        let allow_flip = match self.posture_set_tick {
            None => true,
            Some(_) if candidate_posture == self.directive.posture || is_emergency => true,
            Some(prev_tick) => {
                snapshot.tick.0.saturating_sub(prev_tick.0) >= POSTURE_MIN_HOLD_TICKS
            }
        };
        if allow_flip {
            if self.posture_set_tick.is_none() || candidate_posture != self.directive.posture {
                self.posture_set_tick = Some(snapshot.tick);
            }
            directive.posture = candidate_posture;
        } else {
            directive.posture = self.directive.posture;
        }

        self.directive = directive.clone();
        // Coordinate sibling AIs on the same team in 2v2 so only the lowest-PlayerId
        // living AI on `self.team` updates the shared team `AiDirectiveUpdate` slot
        // (ignoring Human allies when `world` is available).
        let lowest_team_owner = if let Some(w) = world {
            let active_ai = w.active_ai_actors();
            perception
                .friendly_units
                .iter()
                .map(|u| u.owner)
                .filter(|&owner| {
                    active_ai
                        .iter()
                        .any(|a| a.player == owner && a.team == self.team)
                })
                .min()
                .unwrap_or(self.player)
        } else {
            perception
                .friendly_units
                .iter()
                .map(|u| u.owner)
                .min()
                .unwrap_or(self.player)
        };
        if self.player == lowest_team_owner {
            vec![SimCommand::AiDirectiveUpdate {
                team: self.team,
                directive,
            }]
        } else {
            Vec::new()
        }
    }
}

/// Maps scenario `lockAiDifficulty` raw integer (`-2..=3`) to [`AiDifficulty`] (`P2SC-003`).
const fn scenario_locked_difficulty(raw: i32) -> AiDifficulty {
    match raw {
        ..=-2 => AiDifficulty::VeryEasy,
        -1 => AiDifficulty::Easy,
        0 => AiDifficulty::Medium,
        1 => AiDifficulty::Hard,
        2 => AiDifficulty::VeryHard,
        3.. => AiDifficulty::Impossible,
    }
}

// ================================================================================================
// Difficulty-scaled parallel execution helpers & native economy planner (100% data-driven via BakedRegistry)
// ================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "records producer queue horizon and tracks pending builders, engineers, combat units, and transports"
)]
fn record_producer_queue(
    producer_id: UnitId,
    producer_entry: Option<&CatalogEntry>,
    unit: &CatalogEntry,
    registry: &BakedRegistry,
    now: Tick,
    producer_queue_free_tick: &mut BTreeMap<UnitId, Tick>,
    pending_builder_completions: &mut Vec<Tick>,
    pending_t2_engineer_completions: &mut Vec<Tick>,
    pending_combat_completions: &mut Vec<Tick>,
    pending_transport_completions: &mut Vec<Tick>,
    pending_experimental_completions: &mut Vec<Tick>,
    pending_unit_completions: &mut Vec<(UnitId, Tick)>,
) {
    let raw_build_ticks = u64::from(
        registry
            .unit(unit.id)
            .map_or(300, |p| p.build_time_ticks.max(60)),
    );
    let step_ticks = u64::from(
        producer_entry
            .map_or(100_u16, |p| p.production_speed_mult_pct)
            .saturating_div(100)
            .max(1),
    );
    let build_ticks = raw_build_ticks.div_ceil(step_ticks).max(1);
    let base = producer_queue_free_tick
        .get(&producer_id)
        .copied()
        .unwrap_or(now)
        .max(now);
    let done = base.advancing(build_ticks);
    producer_queue_free_tick.insert(producer_id, done);
    pending_unit_completions.push((producer_id, done));
    if unit.is_builder {
        pending_builder_completions.push(done);
        if unit.is_t2_engineer() {
            pending_t2_engineer_completions.push(done);
        }
    } else if unit.is_transport {
        pending_transport_completions.push(done);
        if !unit.is_pure_transport() {
            pending_combat_completions.push(done);
        }
    } else {
        pending_combat_completions.push(done);
        if unit.is_experimental {
            pending_experimental_completions.push(done);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "aggregates friendly structure/unit counts and visible enemy composition strictly from TeamPerception"
)]
fn compute_economy_status(
    difficulty: AiDifficulty,
    stock_tactics: bool,
    posture: AiPosture,
    preferred_domain: Option<MoveDomain>,
    max_tech_level: u8,
    nukes_enabled: bool,
    allow_starter_units: bool,
    credits: i32,
    income_per_sec: i32,
    friendly: &[&UnitSnapshot],
    upgrading_structures: &BTreeMap<UnitId, Tick>,
    enemies: &[&UnitSnapshot],
    perception: &TeamPerception<'_>,
    catalog: &RegistryCatalog,
    base_anchor: TilePos,
    tile_size: Fixed,
    effective_builder_count: usize,
    t2_engineer_count: usize,
    pending_combat: usize,
    pending_transports: usize,
    pending_experimentals: usize,
    home_under_threat: bool,
    has_expansion_outpost: bool,
    water_profile: MapWaterProfile,
) -> EconomyStatus {
    let mut extractor_count = 0_usize;
    let mut t2_extractor_or_higher_count = 0_usize;
    let mut t3_extractor_or_higher_count = 0_usize;
    let mut fabricator_count = 0_usize;
    let mut total_factory_count = 0_usize;
    let mut land_factory_count = 0_usize;
    let mut air_factory_count = 0_usize;
    let mut naval_factory_count = 0_usize;
    let mut mech_factory_count = 0_usize;
    let mut exp_factory_count = 0_usize;
    let mut t2_factory_count = 0_usize;
    let mut air_t2_factory_count = 0_usize;
    let mut defense_count = 0_usize;
    let mut aa_turrets_near_base = 0_usize;
    let mut laser_defense_count = 0_usize;
    let mut repair_bay_count = 0_usize;
    let mut nuke_silo_count = 0_usize;
    let mut anti_nuke_count = 0_usize;
    let mut transport_count = pending_transports;
    let mut combat_unit_count = pending_combat;
    let mut friendly_aa_count = 0_usize;
    let mut land_combat_count = 0_usize;
    let mut experimental_unit_count = pending_experimentals;

    for &u in friendly {
        let Some(e) = catalog.get(u.unit_type) else {
            continue;
        };
        if e.is_extractor {
            extractor_count = extractor_count.saturating_add(1);
            let effective_ext_tier = if upgrading_structures.contains_key(&u.id) {
                e.tech_tier.saturating_add(1)
            } else {
                e.tech_tier
            };
            if effective_ext_tier >= 2 {
                t2_extractor_or_higher_count = t2_extractor_or_higher_count.saturating_add(1);
            }
            if effective_ext_tier >= 3 {
                t3_extractor_or_higher_count = t3_extractor_or_higher_count.saturating_add(1);
            }
        }
        if e.is_fabricator {
            fabricator_count = fabricator_count.saturating_add(1);
        }
        if e.is_factory {
            total_factory_count = total_factory_count.saturating_add(1);
            let kind = classify_factory(e, catalog);
            // P2AH-048: Exclude `ExperimentalFactory` from `t2_factory_count` so an ExpFac never
            // falsely satisfies `FirstT2Factory` milestones or T2 engineer prerequisites.
            if e.tech_tier >= 2 && !e.is_experimental_factory() {
                t2_factory_count = t2_factory_count.saturating_add(1);
                if kind == FactoryKind::Air {
                    air_t2_factory_count = air_t2_factory_count.saturating_add(1);
                }
            }
            match kind {
                FactoryKind::Land => land_factory_count = land_factory_count.saturating_add(1),
                FactoryKind::Air => air_factory_count = air_factory_count.saturating_add(1),
                FactoryKind::Naval => naval_factory_count = naval_factory_count.saturating_add(1),
                FactoryKind::Mech => mech_factory_count = mech_factory_count.saturating_add(1),
                FactoryKind::Experimental => {
                    exp_factory_count = exp_factory_count.saturating_add(1);
                }
            }
        }
        if e.is_turret || e.is_laser_defense {
            defense_count = defense_count.saturating_add(1);
            if e.is_turret
                && e.can_target_air
                && tile_dist_sq(TilePos::from_world(u.pos, tile_size), base_anchor) <= 18 * 18
            {
                aa_turrets_near_base = aa_turrets_near_base.saturating_add(1);
            }
            if e.is_laser_defense {
                laser_defense_count = laser_defense_count.saturating_add(1);
            }
        }
        if e.is_repair_bay {
            repair_bay_count = repair_bay_count.saturating_add(1);
        }
        if e.is_nuke {
            nuke_silo_count = nuke_silo_count.saturating_add(1);
        }
        if e.is_anti_nuke {
            anti_nuke_count = anti_nuke_count.saturating_add(1);
        }
        if !e.is_structure {
            // P2AH-047: Count only dedicated non-experimental non-water-locked transports
            // (`dropship`, `hovercraft` transport) so `nautilus`/`flying_fortress` never suppress
            // real transport production.
            if e.is_transport && !e.transport_requires_water && !e.is_experimental {
                transport_count = transport_count.saturating_add(1);
            }
            if !e.is_builder && !e.is_pure_transport() {
                combat_unit_count = combat_unit_count.saturating_add(1);
                if e.can_target_air && e.dps_x100 > 0 {
                    friendly_aa_count = friendly_aa_count.saturating_add(1);
                }
                if u.move_domain == MoveDomain::Land {
                    land_combat_count = land_combat_count.saturating_add(1);
                }
                if e.is_experimental {
                    experimental_unit_count = experimental_unit_count.saturating_add(1);
                }
            }
        }
    }

    let enemy_air_count = enemies
        .iter()
        .filter(|u| u.move_domain == MoveDomain::Air)
        .count()
        .saturating_add(
            perception
                .remembered_enemies
                .iter()
                .filter(|c| c.move_domain == MoveDomain::Air)
                .count(),
        );
    let enemy_nuke_count = enemies
        .iter()
        .filter(|u| catalog.get(u.unit_type).is_some_and(|e| e.is_nuke))
        .count()
        .saturating_add(
            perception
                .remembered_enemies
                .iter()
                .filter(|c| catalog.get(c.unit_type).is_some_and(|e| e.is_nuke))
                .count(),
        );

    EconomyStatus {
        difficulty,
        stock_tactics,
        posture,
        preferred_domain,
        max_tech_level,
        nukes_enabled,
        allow_starter_units,
        credits,
        fractional_credit: false,
        income_per_sec,
        extractor_count,
        t2_extractor_or_higher_count,
        t3_extractor_or_higher_count,
        fabricator_count,
        total_factory_count,
        land_factory_count,
        air_factory_count,
        naval_factory_count,
        mech_factory_count,
        exp_factory_count,
        t2_factory_count,
        air_t2_factory_count,
        defense_count,
        aa_turrets_near_base,
        laser_defense_count,
        repair_bay_count,
        nuke_silo_count,
        anti_nuke_count,
        effective_builder_count,
        t2_engineer_count,
        transport_count,
        combat_unit_count,
        friendly_aa_count,
        land_combat_count,
        experimental_unit_count,
        unclaimed_node_count: 0,
        enemy_air_count,
        enemy_nuke_count,
        home_under_threat,
        has_expansion_outpost,
        water_profile,
    }
}

fn apply_structure_count_delta(
    st: &mut EconomyStatus,
    entry: &CatalogEntry,
    catalog: &RegistryCatalog,
    tile: TilePos,
    base_anchor: TilePos,
) {
    if entry.is_extractor {
        st.extractor_count = st.extractor_count.saturating_add(1);
    }
    if entry.is_fabricator {
        st.fabricator_count = st.fabricator_count.saturating_add(1);
    }
    if entry.is_factory {
        st.total_factory_count = st.total_factory_count.saturating_add(1);
        let kind = classify_factory(entry, catalog);
        if entry.tech_tier >= 2 && !entry.is_experimental_factory() {
            st.t2_factory_count = st.t2_factory_count.saturating_add(1);
            if kind == FactoryKind::Air {
                st.air_t2_factory_count = st.air_t2_factory_count.saturating_add(1);
            }
        }
        match kind {
            FactoryKind::Land => st.land_factory_count = st.land_factory_count.saturating_add(1),
            FactoryKind::Air => st.air_factory_count = st.air_factory_count.saturating_add(1),
            FactoryKind::Naval => {
                st.naval_factory_count = st.naval_factory_count.saturating_add(1);
            }
            FactoryKind::Mech => st.mech_factory_count = st.mech_factory_count.saturating_add(1),
            FactoryKind::Experimental => {
                st.exp_factory_count = st.exp_factory_count.saturating_add(1);
            }
        }
    }
    if entry.is_turret || entry.is_laser_defense {
        st.defense_count = st.defense_count.saturating_add(1);
        if entry.is_turret && entry.can_target_air && tile_dist_sq(tile, base_anchor) <= 18 * 18 {
            st.aa_turrets_near_base = st.aa_turrets_near_base.saturating_add(1);
        }
        if entry.is_laser_defense {
            st.laser_defense_count = st.laser_defense_count.saturating_add(1);
        }
    }
    if entry.is_repair_bay {
        st.repair_bay_count = st.repair_bay_count.saturating_add(1);
    }
    if entry.is_nuke {
        st.nuke_silo_count = st.nuke_silo_count.saturating_add(1);
    }
    if entry.is_anti_nuke {
        st.anti_nuke_count = st.anti_nuke_count.saturating_add(1);
    }
}

fn apply_unit_count_delta(st: &mut EconomyStatus, entry: &CatalogEntry) {
    if entry.is_builder {
        st.effective_builder_count = st.effective_builder_count.saturating_add(1);
        if entry.is_t2_engineer() {
            st.t2_engineer_count = st.t2_engineer_count.saturating_add(1);
        }
    } else if entry.is_transport && !entry.transport_requires_water && !entry.is_experimental {
        st.transport_count = st.transport_count.saturating_add(1);
        if !entry.is_pure_transport() {
            st.combat_unit_count = st.combat_unit_count.saturating_add(1);
            if entry.can_target_air && entry.dps_x100 > 0 {
                st.friendly_aa_count = st.friendly_aa_count.saturating_add(1);
            }
        }
    } else {
        st.combat_unit_count = st.combat_unit_count.saturating_add(1);
        if entry.can_target_air && entry.dps_x100 > 0 {
            st.friendly_aa_count = st.friendly_aa_count.saturating_add(1);
        }
        if entry.move_domain == MoveDomain::Land {
            st.land_combat_count = st.land_combat_count.saturating_add(1);
        }
        if entry.is_experimental {
            st.experimental_unit_count = st.experimental_unit_count.saturating_add(1);
        }
    }
}

const fn upgrade_allowed_by_milestone(
    bucket: u8,
    milestone: TechMilestone,
    st: EconomyStatus,
    cost: i32,
    remaining_credits: i32,
    tech_reserve: i32,
) -> bool {
    if cost > remaining_credits {
        return false;
    }
    let bypasses_reserve = match milestone {
        TechMilestone::None => true,
        TechMilestone::FirstT2Factory => bucket == 0,
        TechMilestone::ExtractorUpgrade | TechMilestone::NukeSilo => bucket <= 2,
        TechMilestone::ExperimentalFactory => bucket <= 1,
        TechMilestone::AntiNukeLauncher => {
            // Allow T1->T2 extractors freely, and T2->T3 extractors up to 4 T3s so
            // Anti-Nuke Launcher completes rapidly instead of resetting `$15k` savings 9x!
            bucket <= 1 || (bucket == 2 && st.t3_extractor_or_higher_count < 4)
        }
        TechMilestone::CoreExpansion
        | TechMilestone::FirstT2Engineer
        | TechMilestone::FirstExperimentalUnit
        | TechMilestone::OrdnanceAmmo => false,
    };
    bypasses_reserve || cost <= remaining_credits.saturating_sub(tech_reserve)
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits prioritized structure upgrades respecting credits, tech milestone reserve, stock cooldowns, and per-tick cap"
)]
fn execute_additional_upgrades(
    player: PlayerId,
    now: Tick,
    owned_friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    prioritized_upgrades: &[(UnitId, UnitTypeId, i32, u32, u8)],
    max_to_issue: usize,
    tech_reserve: i32,
    milestone: TechMilestone,
    eco_status: &mut EconomyStatus,
    remaining_credits: &mut i32,
    upgrading_structures: &mut BTreeMap<UnitId, Tick>,
    mut stock: Option<&mut StockPlanner>,
    cmds: &mut Vec<SimCommand>,
) {
    // P2AH-027: Honor classic stock upgrade cooldown (`900t`) & `$4,100`/`2400t`
    // drought gate before issuing stock structure upgrades.
    if let Some(planner) = stock.as_deref()
        && !planner.upgrade_ready(now, *remaining_credits)
    {
        return;
    }
    let mut stock_ctx = stock
        .as_ref()
        .map(|_| StockUpgradeContext::from_units(*remaining_credits, owned_friendly, catalog));
    let mut issued = 0_usize;
    for &(struct_id, target_type, cost, build_ticks, bucket) in prioritized_upgrades {
        if issued >= max_to_issue {
            break;
        }
        if upgrading_structures.contains_key(&struct_id) {
            continue;
        }
        if !upgrade_allowed_by_milestone(
            bucket,
            milestone,
            *eco_status,
            cost,
            *remaining_credits,
            tech_reserve,
        ) {
            continue;
        }
        if let (Some(planner), Some(ctx)) = (stock.as_deref_mut(), stock_ctx.as_mut()) {
            ctx.wealthy = *remaining_credits >= 30_000;
            let source_entry = owned_friendly
                .iter()
                .find(|u| u.id == struct_id)
                .and_then(|u| catalog.get(u.unit_type));
            let priority = source_entry.and_then(CatalogEntry::ai_upgrade_priority);
            let is_extractor = source_entry.is_some_and(|e| e.is_extractor);
            let is_air_factory = source_entry
                .is_some_and(|e| e.is_factory && classify_factory(e, catalog) == FactoryKind::Air);
            if !stock_upgrade_gate_accepts(priority, is_extractor, is_air_factory, *ctx, || {
                planner.next_upgrade_roll_100()
            }) {
                continue;
            }
        }
        *remaining_credits = remaining_credits.saturating_sub(cost);
        eco_status.credits = *remaining_credits;
        upgrading_structures.insert(struct_id, now.advancing(u64::from(build_ticks)));
        issued = issued.saturating_add(1);
        cmds.push(SimCommand::Player {
            player,
            command: PlayerCommand::UpgradeStructure {
                structure: struct_id,
                target_type,
            },
        });
        if let (Some(planner), Some(ctx)) = (stock.as_deref_mut(), stock_ctx.as_mut()) {
            planner.record_upgrade(now);
            ctx.wealthy = *remaining_credits >= 30_000;
            // P2AH-027: Classic stock AI issues at most 1 upgrade per cycle when `< $30k`.
            if !ctx.wealthy {
                break;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "dispatches remaining idle builders across legal structure roles and construction assist without collisions"
)]
fn dispatch_parallel_builders(
    player: PlayerId,
    owned_friendly: &[&UnitSnapshot],
    base_anchor: TilePos,
    expansion_anchor: Option<TilePos>,
    idle_builders: &[&UnitSnapshot],
    has_t1_builder: bool,
    all_buildable: &[&CatalogEntry],
    catalog: &RegistryCatalog,
    perception: &TeamPerception<'_>,
    enemies: &[&UnitSnapshot],
    remaining_nodes: &mut Vec<TilePos>,
    resource_nodes: &[TilePos],
    eco_status: &mut EconomyStatus,
    remaining_credits: &mut i32,
    tech_reserve: i32,
    milestone: TechMilestone,
    initial_builds_issued: usize,
    skip_new_builds: bool,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    home_island: Option<&LandIslandMask>,
    hover_island: Option<&LandIslandMask>,
    route_cache: &mut RouteCache,
    reserved_tiles: &mut Vec<ReservedSite>,
    used_builders: &mut Vec<UnitId>,
    assigned_build_targets: &mut BTreeMap<UnitId, TilePos>,
    assigned_build_types: &mut BTreeMap<UnitId, UnitTypeId>,
    mut stock: Option<&mut StockPlanner>,
    last_zone_build_tick: &mut BTreeMap<(i32, i32), Tick>,
    last_expansion_tick: &mut Option<Tick>,
    next_order_id: &mut u64,
    cmds: &mut Vec<SimCommand>,
) {
    let max_builds = eco_status.difficulty.max_parallel_builds_per_tick();
    let mut builds_issued = initial_builds_issued;
    let zone_cd = eco_status.difficulty.zone_build_cooldown_ticks();
    let exp_cd = eco_status.difficulty.expansion_cooldown_ticks();
    let placement_index = PlacementIndex::build(
        snapshot.map_width,
        snapshot.map_height,
        resource_nodes,
        perception,
    );
    let mut unplaceable: BTreeSet<(TilePos, UnitTypeId)> = BTreeSet::new();

    // A builder can travel for several economy ticks before the factory appears.
    // Reserve its slot for construction decisions without advancing tech milestones.
    let mut planned = *eco_status;
    for (&builder, &tile) in assigned_build_targets.iter() {
        let Some(entry) = assigned_build_types
            .get(&builder)
            .and_then(|&ty| catalog.get(ty))
        else {
            continue;
        };
        if (entry.is_factory || entry.is_fabricator || entry.is_anti_nuke || entry.is_nuke)
            && !perception.friendly_units.iter().any(|s| {
                s.is_structure
                    && catalog
                        .get(s.unit_type)
                        .is_some_and(|e| e.layout.anchor_at(s.pos, snapshot.tile_size) == tile)
            })
        {
            apply_structure_count_delta(&mut planned, entry, catalog, tile, base_anchor);
        }
    }

    while !skip_new_builds && builds_issued < max_builds {
        let mut limited = Vec::new();
        let mut status = planned;
        let mut clock = None;
        let mut build_anchor = base_anchor;
        let mut counts = stock::BuildingCounts::default();
        let candidates = if let Some(planner) = stock.as_deref_mut() {
            let Some(idx) = planner.bases.iter().position(|b| b.due) else {
                break;
            };
            build_anchor = planner.bases[idx].anchor;
            let here = |tile| planner.nearest(tile) == Some(idx);
            for u in owned_friendly.iter().filter(|u| u.is_structure) {
                counts.add(
                    catalog.family(u.unit_type),
                    here(TilePos::from_world(u.pos, snapshot.tile_size)),
                );
            }
            for (builder, &tile) in assigned_build_targets.iter() {
                if let Some(&id) = assigned_build_types.get(builder)
                    && !owned_friendly.iter().any(|u| {
                        u.is_structure
                            && catalog.get(u.unit_type).is_some_and(|e| {
                                e.layout.anchor_at(u.pos, snapshot.tile_size) == tile
                            })
                    })
                {
                    counts.add(catalog.family(id), here(tile));
                }
            }
            // Stock eligibility is enforced by family here. The native picker
            // must not apply a second aggregate cap to unrelated families.
            status.aa_turrets_near_base = 0;
            status.has_expansion_outpost = false;
            limited.extend(all_buildable.iter().copied().filter(|e| {
                // RC1384: Stock AI never auto-constructs nuclear silos (`maxEachBase: 0`).
                !e.is_nuke
                    && !unplaceable.contains(&(build_anchor, e.id))
                    && catalog
                        .stock_aa_limit(e.id, eco_status.difficulty)
                        .is_none_or(|cap| counts.local(catalog.family(e.id)) < cap)
            }));
            let base = &mut planner.bases[idx];
            base.due = false;
            clock = Some(base);
            limited.as_slice()
        } else if unplaceable.is_empty() {
            all_buildable
        } else {
            limited.extend(
                all_buildable
                    .iter()
                    .copied()
                    .filter(|e| !unplaceable.contains(&(build_anchor, e.id))),
            );
            limited.as_slice()
        };
        let available_builders: Vec<&UnitSnapshot> = idle_builders
            .iter()
            .copied()
            .filter(|b| !used_builders.contains(&b.id))
            .collect();
        if available_builders.is_empty() {
            break;
        }

        let Some((entry, mut zone)) = pick_next_structure_for_role(
            candidates,
            &available_builders,
            catalog,
            status,
            *remaining_credits,
            tech_reserve,
        ) else {
            if let Some(base) = clock {
                if unplaceable.iter().any(|&(a, _)| a == build_anchor) {
                    base.failed();
                } else {
                    base.priority = 0;
                }
                continue;
            }
            break;
        };
        if let Some(base) = clock.as_mut() {
            base.priority = counts.priority(entry, status, catalog);
            if zone == BuildZone::Expansion {
                zone = BuildZone::Core;
            }
        }

        // Respect expansion cooldown (`2000t` normal vs `400t` Impossible = 5x faster!)
        // for remote non-extractor outpost buildings; fall back to `Core`/`Frontline` while cooling down.
        if clock.is_none()
            && zone == BuildZone::Expansion
            && !entry.is_extractor
            && last_expansion_tick
                .is_some_and(|prev| snapshot.tick.0.saturating_sub(prev.0) < exp_cd)
        {
            zone = if entry.is_turret || entry.is_laser_defense {
                BuildZone::Frontline
            } else {
                BuildZone::Core
            };
        }

        // Respect per-zone build cooldown (`270t` normal vs `190t` Impossible) for
        // secondary non-core defense/fabricator builds after initial base setup.
        let is_secondary_zone_build = clock.is_none()
            && builds_issued > 0
            && !entry.is_extractor
            && !entry.is_factory
            && !entry.is_anti_nuke
            && !entry.is_nuke
            && !eco_status.home_under_threat;
        let target_bucket = zone_bucket(if zone == BuildZone::Expansion {
            expansion_anchor.unwrap_or(base_anchor)
        } else {
            base_anchor
        });
        if is_secondary_zone_build
            && zone_cooling(last_zone_build_tick, target_bucket, snapshot.tick, zone_cd)
        {
            // P2AH-021: Record skipped structure and `continue;` instead of aborting the whole loop!
            if unplaceable.insert((build_anchor, entry.id)) {
                continue;
            }
            break;
        }

        // Never send a precious T2 engineer ($3,500–$5,000!) off to build a basic T1 extractor or
        // T1 structure while any T1 builder exists (or while saving for Exp Factory / Nuke Silo!).
        let builder_pool: Vec<&UnitSnapshot> = if !entry.is_experimental_factory()
            && !entry.is_nuke
            && !entry.is_anti_nuke
            && entry.tech_tier < 2
        {
            let non_t2: Vec<&UnitSnapshot> = available_builders
                .iter()
                .copied()
                .filter(|b| {
                    catalog
                        .get(b.unit_type)
                        .is_some_and(|be| !be.is_t2_engineer() && be.can_build_structure(entry))
                })
                .collect();
            if !non_t2.is_empty() {
                non_t2
            } else if has_t1_builder
                || matches!(
                    milestone,
                    TechMilestone::ExperimentalFactory | TechMilestone::NukeSilo
                )
            {
                // P2AH-021: Skip this T1 structure and keep iterating so an idle T2 engineer can
                // still build T2/T3 structures (`experimental_factory`, `anti_nuke`, `nuke_silo`),
                // preserving `base.due` on skipped stock bases!
                if unplaceable.insert((build_anchor, entry.id)) {
                    if let Some(base) = clock {
                        base.due = true;
                    }
                    continue;
                }
                break;
            } else {
                available_builders.clone()
            }
        } else {
            available_builders.clone()
        };

        let mut builder_pool = builder_pool;
        let eligible: Vec<&UnitSnapshot> = builder_pool
            .iter()
            .copied()
            .filter(|b| {
                catalog
                    .get(b.unit_type)
                    .is_some_and(|be| be.can_build_structure(entry))
            })
            .collect();
        let land_only = eligible.iter().all(|b| b.move_domain == MoveDomain::Land);
        let has_air_b = eligible.iter().any(|b| b.move_domain == MoveDomain::Air);
        let reach_mask = if has_air_b {
            None
        } else if land_only {
            home_island
        } else {
            hover_island
        };

        let mut picked_tile = choose_placement_tile(
            snapshot,
            perception,
            &placement_index,
            build_anchor,
            expansion_anchor,
            enemies,
            remaining_nodes,
            resource_nodes,
            entry,
            zone,
            map,
            reserved_tiles,
            reach_mask,
            land_only,
        );
        // RC3123: If T1 land builders cannot reach any unclaimed resource node (e.g., across
        // water), fall back to the full `available_builders` pool (such as hover Combat Engineers)
        // so reachable off-island nodes are still claimed.
        if picked_tile.is_none()
            && builder_pool.len() < available_builders.len()
            && (entry.is_extractor || entry.requires_resource_node)
        {
            let full_eligible: Vec<&UnitSnapshot> = available_builders
                .iter()
                .copied()
                .filter(|b| {
                    catalog
                        .get(b.unit_type)
                        .is_some_and(|be| be.can_build_structure(entry))
                })
                .collect();
            let full_land_only = full_eligible
                .iter()
                .all(|b| b.move_domain == MoveDomain::Land);
            let full_has_air = full_eligible
                .iter()
                .any(|b| b.move_domain == MoveDomain::Air);
            let full_reach_mask = if full_has_air {
                None
            } else if full_land_only {
                home_island
            } else {
                hover_island
            };
            if let Some(alt_tile) = choose_placement_tile(
                snapshot,
                perception,
                &placement_index,
                build_anchor,
                expansion_anchor,
                enemies,
                remaining_nodes,
                resource_nodes,
                entry,
                zone,
                map,
                reserved_tiles,
                full_reach_mask,
                full_land_only,
            ) {
                builder_pool.clone_from(&available_builders);
                picked_tile = Some(alt_tile);
            }
        }
        let Some(tile) = picked_tile else {
            if unplaceable.insert((build_anchor, entry.id)) {
                if let Some(base) = clock {
                    // Retry the next placeable structure role on this due base before failing it.
                    base.due = true;
                }
                continue;
            }
            if let Some(base) = clock {
                base.failed();
                continue;
            }
            break;
        };
        let Some(builder) = pick_nearest_eligible_builder(
            &builder_pool,
            catalog,
            entry,
            tile,
            snapshot,
            map,
            perception,
            home_island,
            hover_island,
            route_cache,
        ) else {
            if let Some(base) = clock {
                base.failed();
                continue;
            }
            break;
        };

        assigned_build_targets.insert(builder.id, tile);
        assigned_build_types.insert(builder.id, entry.id);
        used_builders.push(builder.id);
        reserved_tiles.push((entry.layout, tile));
        if clock.is_none() {
            last_zone_build_tick.insert(target_bucket, snapshot.tick);
        }
        if zone == BuildZone::Expansion && !entry.is_extractor {
            *last_expansion_tick = Some(snapshot.tick);
        }
        if entry.is_extractor || entry.requires_resource_node {
            remaining_nodes.retain(|&n| n != tile);
        }
        *remaining_credits = remaining_credits.saturating_sub(entry.direct_build_cost);
        // P2AH-046: Sync updated credits into BOTH `eco_status` and `planned` after every spend
        // so parallel builds in the same tick never pass `$15k/$28k/$48k` gates on stale credits!
        for status in [&mut *eco_status, &mut planned] {
            status.credits = *remaining_credits;
            status.unclaimed_node_count = remaining_nodes.len();
            apply_structure_count_delta(status, entry, catalog, tile, base_anchor);
        }
        builds_issued = builds_issued.saturating_add(1);

        cmds.push(SimCommand::Player {
            player,
            command: PlayerCommand::BuildStructure {
                builders: vec![builder.id],
                structure_type: entry.id,
                tile,
                queued: false,
            },
        });
    }

    // Any remaining idle builders assist under-construction friendly structures (`Guard` nano-lathe!)
    // so high-cost buildings (Experimental Factory, Anti-Nuke, Nuke Silo, Factories) complete rapidly!
    let mut incomplete_sites: Vec<&UnitSnapshot> = perception
        .friendly_units
        .iter()
        .copied()
        .filter(|u| u.is_structure && u.build_progress_pct < 100)
        .collect();

    // Zero-cheat expansion scouting: when Fog of War is active, we still need more extractors, and
    // NO explored unclaimed resource nodes are known yet, send at most ONE idle non-T2 builder to
    // explore the nearest unexplored passable tile outward from base (strictly from `fog.explored`
    // + static passability — NEVER peeking at `resource_nodes`!).
    if perception.fog_active
        && remaining_nodes.is_empty()
        && eco_status.extractor_count < eco_status.difficulty.max_extractors()
        && !eco_status.home_under_threat
        && let Some(my_fog) = snapshot.fog.iter().find(|f| f.team == perception.team)
    {
        let any_builder_exploring = owned_friendly.iter().any(|u| {
            u.is_moving
                && u.work_beam_kind == work_beam_kind::NONE
                && !assigned_build_targets.contains_key(&u.id)
                && catalog
                    .get(u.unit_type)
                    .is_some_and(|e| e.is_builder && !e.is_structure && !e.is_t2_engineer())
        });
        let unused_t1_builders: Vec<&UnitSnapshot> = idle_builders
            .iter()
            .copied()
            .filter(|b| {
                !used_builders.contains(&b.id)
                    && !b.is_moving
                    && catalog
                        .get(b.unit_type)
                        .is_some_and(|be| !be.is_t2_engineer())
            })
            .collect();
        let can_spare_explorer = !any_builder_exploring
            && (incomplete_sites.is_empty() || unused_t1_builders.len() >= 2);
        if can_spare_explorer
            && let Some(&explorer) = unused_t1_builders.first()
            && let Some(probe_tile) = find_nearest_unexplored_expansion_probe(
                snapshot,
                map,
                my_fog,
                base_anchor,
                enemies,
                perception,
                if explorer.move_domain == MoveDomain::Air {
                    None
                } else if explorer.move_domain == MoveDomain::Land {
                    home_island
                } else {
                    hover_island
                },
                explorer.move_domain == MoveDomain::Land,
            )
        {
            used_builders.push(explorer.id);
            let order_id = OrderId(*next_order_id);
            *next_order_id = next_order_id.saturating_add(1);
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::Move {
                    order_id,
                    units: vec![explorer.id],
                    destination: probe_tile.to_world_center(snapshot.tile_size),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            });
        }
    }

    // Apply the repair safety rule before sending idle helpers to a construction
    // site. The original builder can keep working while nearby enemies are visible.
    let enemy_danger_radius = Fixed::from_int(10).saturating_mul(snapshot.tile_size);
    incomplete_sites.retain(|site| {
        !enemies
            .iter()
            .any(|e| e.pos.distance(site.pos) <= enemy_danger_radius)
    });
    if !incomplete_sites.is_empty() {
        incomplete_sites.sort_by_key(|s| {
            let prio: u8 = catalog.get(s.unit_type).map_or(5, |e| {
                if e.is_experimental_factory() || e.is_nuke || e.is_anti_nuke {
                    0
                } else if e.is_factory {
                    1
                } else if e.is_extractor {
                    2
                } else {
                    3
                }
            });
            (prio, s.id.index)
        });
        for &b in idle_builders {
            if used_builders.contains(&b.id) {
                continue;
            }
            let is_t2_eng = catalog
                .get(b.unit_type)
                .is_some_and(CatalogEntry::is_t2_engineer);
            // Keep T2 engineers near base focused ONLY on high-tier construction (never chasing
            // distant T1 extractors across the map!).
            if is_t2_eng
                && matches!(
                    milestone,
                    TechMilestone::ExperimentalFactory | TechMilestone::NukeSilo
                )
            {
                continue;
            }
            let target_site = incomplete_sites.iter().copied().find(|s| {
                if is_t2_eng
                    && has_t1_builder
                    && catalog.get(s.unit_type).is_some_and(|se| {
                        !se.is_experimental_factory()
                            && !se.is_nuke
                            && !se.is_anti_nuke
                            && se.tech_tier < 2
                    })
                {
                    return false;
                }
                if b.move_domain == MoveDomain::Air {
                    return true;
                }
                let s_tile = TilePos::from_world(s.pos, snapshot.tile_size);
                let builder_mask = if b.move_domain == MoveDomain::Land {
                    home_island
                } else {
                    hover_island
                };
                builder_mask.is_none_or(|mask| {
                    mask.contains(s_tile)
                        || (-3..=3_i32).any(|dy| {
                            (-3..=3_i32).any(|dx| {
                                dx * dx + dy * dy <= 9
                                    && mask.contains(TilePos::new(s_tile.x + dx, s_tile.y + dy))
                            })
                        })
                })
            });
            if let Some(site) = target_site {
                used_builders.push(b.id);
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::Guard {
                        units: vec![b.id],
                        target: site.id,
                    },
                });
            }
        }
    }

    // Active builder repair (`Easy+`): dispatch remaining unused idle builders to repair damaged
    // completed friendly/allied structures near base (within 28 tiles of `base_anchor` or 14 tiles
    // of the builder) and damaged high-value units retreating near base (within 16 tiles), never
    // marching builders across the map into active enemy fire!
    if eco_status.difficulty >= AiDifficulty::Easy {
        let base_world = base_anchor.to_world_center(snapshot.tile_size);
        let struct_repair_radius = Fixed::from_int(28).saturating_mul(snapshot.tile_size);
        let unit_repair_radius = Fixed::from_int(16).saturating_mul(snapshot.tile_size);
        let local_builder_radius = Fixed::from_int(14).saturating_mul(snapshot.tile_size);
        let mut damaged_targets: Vec<&UnitSnapshot> = perception
            .friendly_units
            .iter()
            .copied()
            .filter(|u| {
                if u.hp >= u.max_hp
                    || u.max_hp <= 0
                    || (u.is_structure && u.build_progress_pct < 100)
                {
                    return false;
                }
                let dist_home = u.pos.distance(base_world);
                let in_safe_range = if u.is_structure {
                    dist_home <= struct_repair_radius
                } else {
                    dist_home <= unit_repair_radius
                        && catalog.get(u.unit_type).is_some_and(|e| {
                            e.is_experimental
                                || e.tech_tier >= 2
                                || u.hp.saturating_mul(100) < u.max_hp.saturating_mul(75)
                        })
                };
                if !in_safe_range {
                    return false;
                }
                let is_cc = catalog
                    .get(u.unit_type)
                    .is_some_and(|e| e.is_command_center);
                is_cc
                    || !enemies
                        .iter()
                        .any(|e| e.pos.distance(u.pos) <= enemy_danger_radius)
            })
            .collect();
        if !damaged_targets.is_empty() {
            damaged_targets.sort_by_key(|u| {
                let prio: u8 = catalog.get(u.unit_type).map_or(6, |e| {
                    if e.is_command_center {
                        0
                    } else if e.is_experimental_factory() || e.is_nuke || e.is_anti_nuke {
                        1
                    } else if e.is_factory {
                        2
                    } else if e.is_turret || e.is_laser_defense || e.is_repair_bay {
                        3
                    } else if e.is_structure {
                        4
                    } else if e.is_experimental {
                        2
                    } else {
                        5
                    }
                });
                let hp_pct = u.hp.saturating_mul(100) / u.max_hp.max(1);
                (prio, hp_pct, u.id.index)
            });
            for &b in idle_builders {
                if used_builders.contains(&b.id) {
                    continue;
                }
                let b_structures_only = catalog
                    .get(b.unit_type)
                    .is_some_and(|e| e.structures_only_repair);
                let target_unit = damaged_targets.iter().copied().find(|t| {
                    if t.id == b.id {
                        return false;
                    }
                    // AIH009: Stock structures-only builders cannot repair mobile units.
                    if b_structures_only && !t.is_structure {
                        return false;
                    }
                    if !t.is_structure && b.pos.distance(t.pos) > local_builder_radius {
                        return false;
                    }
                    if b.move_domain == MoveDomain::Air {
                        return true;
                    }
                    let t_tile = TilePos::from_world(t.pos, snapshot.tile_size);
                    let mask = if b.move_domain == MoveDomain::Land {
                        home_island
                    } else {
                        hover_island
                    };
                    mask.is_none_or(|m| mask_contains_near(m, t_tile, 3))
                });
                if let Some(damaged) = target_unit {
                    used_builders.push(b.id);
                    cmds.push(SimCommand::Player {
                        player,
                        command: PlayerCommand::Repair {
                            builders: vec![b.id],
                            target: damaged.id,
                        },
                    });
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "queues parallel production across remaining eligible factories respecting caps, credits, allow_starter_units, and AI hints"
)]
fn dispatch_parallel_queues(
    player: PlayerId,
    allow_starter_units: bool,
    producers: &[&UnitSnapshot],
    already_used_producers: &[UnitId],
    all_producible: &[&CatalogEntry],
    catalog: &RegistryCatalog,
    registry: &BakedRegistry,
    now: Tick,
    eco_status: &mut EconomyStatus,
    remaining_credits: &mut i32,
    remaining_unit_cap_slots: &mut usize,
    tech_reserve: i32,
    initial_queues_issued: usize,
    producer_queue_free_tick: &mut BTreeMap<UnitId, Tick>,
    pending_builder_completions: &mut Vec<Tick>,
    pending_t2_engineer_completions: &mut Vec<Tick>,
    pending_combat_completions: &mut Vec<Tick>,
    pending_transport_completions: &mut Vec<Tick>,
    pending_experimental_completions: &mut Vec<Tick>,
    pending_unit_completions: &mut Vec<(UnitId, Tick)>,
    cmds: &mut Vec<SimCommand>,
) {
    eco_status.allow_starter_units = allow_starter_units;
    let max_queues = eco_status.difficulty.max_parallel_queues_per_tick();
    let mut queues_issued = initial_queues_issued;

    for &prod in producers {
        if queues_issued >= max_queues || *remaining_unit_cap_slots == 0 {
            break;
        }
        if already_used_producers.contains(&prod.id) {
            continue;
        }
        let Some(prod_entry) = catalog.get(prod.unit_type) else {
            continue;
        };
        let Some(unit) = pick_unit_for_producer(
            prod_entry,
            all_producible,
            *eco_status,
            *remaining_credits,
            tech_reserve,
            queues_issued == 0,
        ) else {
            continue;
        };
        *remaining_credits = remaining_credits.saturating_sub(unit.cost_credits);
        eco_status.credits = *remaining_credits;
        *remaining_unit_cap_slots = remaining_unit_cap_slots.saturating_sub(1);
        record_producer_queue(
            prod.id,
            Some(prod_entry),
            unit,
            registry,
            now,
            producer_queue_free_tick,
            pending_builder_completions,
            pending_t2_engineer_completions,
            pending_combat_completions,
            pending_transport_completions,
            pending_experimental_completions,
            pending_unit_completions,
        );
        apply_unit_count_delta(eco_status, unit);
        queues_issued = queues_issued.saturating_add(1);
        cmds.push(SimCommand::Player {
            player,
            command: PlayerCommand::QueueProduction {
                factory: prod.id,
                unit_type: unit.id,
                count: 1,
            },
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "native economy loop mirrors difficulty-scaled upgrades, parallel builders, repair, reclaim, and parallel factory queues"
)]
fn native_economy(
    player: PlayerId,
    mut eco_status: EconomyStatus,
    owned_friendly: &[&UnitSnapshot],
    base_anchor: TilePos,
    expansion_anchor: Option<TilePos>,
    idle_builders: &[&UnitSnapshot],
    all_builders: &[&UnitSnapshot],
    producers: &[&UnitSnapshot],
    all_buildable: &[&CatalogEntry],
    all_producible: &[&CatalogEntry],
    prioritized_upgrades: &[(UnitId, UnitTypeId, i32, u32, u8)],
    nearest_wreck: Option<(rw_types::WreckId, Vec2Fx, i32)>,
    catalog: &RegistryCatalog,
    registry: &BakedRegistry,
    perception: &TeamPerception<'_>,
    enemies: &[&UnitSnapshot],
    unclaimed_nodes: &[TilePos],
    resource_nodes: &[TilePos],
    mut remaining_credits: i32,
    remaining_unit_cap_slots: &mut usize,
    tech_reserve: i32,
    milestone: TechMilestone,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    home_island: Option<&LandIslandMask>,
    hover_island: Option<&LandIslandMask>,
    route_cache: &mut RouteCache,
    assigned_build_targets: &mut BTreeMap<UnitId, TilePos>,
    assigned_build_types: &mut BTreeMap<UnitId, UnitTypeId>,
    initial_reserved_sites: &[ReservedSite],
    mut stock: Option<&mut StockPlanner>,
    last_zone_build_tick: &mut BTreeMap<(i32, i32), Tick>,
    last_expansion_tick: &mut Option<Tick>,
    upgrading_structures: &mut BTreeMap<UnitId, Tick>,
    producer_queue_free_tick: &mut BTreeMap<UnitId, Tick>,
    pending_builder_completions: &mut Vec<Tick>,
    pending_t2_engineer_completions: &mut Vec<Tick>,
    pending_combat_completions: &mut Vec<Tick>,
    pending_transport_completions: &mut Vec<Tick>,
    pending_experimental_completions: &mut Vec<Tick>,
    pending_unit_completions: &mut Vec<(UnitId, Tick)>,
    next_order_id: &mut u64,
) -> (Vec<SimCommand>, i32) {
    let mut cmds = Vec::new();
    let mut remaining_nodes = unclaimed_nodes.to_vec();
    let mut reserved_tiles = initial_reserved_sites.to_vec();
    let mut used_builders = Vec::new();
    let has_t1_builder = all_builders.iter().any(|b| {
        catalog
            .get(b.unit_type)
            .is_some_and(|be| !be.is_t2_engineer())
    });

    // When `milestone` is `None` or a unit milestone (`FirstT2Engineer`, `FirstExperimentalUnit`),
    // run parallel factory production FIRST so secondary upgrades & extra factories never starve
    // combat waves, T2 engineers, or Experimentals!
    let queues_first = matches!(
        milestone,
        TechMilestone::None | TechMilestone::FirstT2Engineer | TechMilestone::FirstExperimentalUnit
    );
    if queues_first {
        dispatch_parallel_queues(
            player,
            eco_status.allow_starter_units,
            producers,
            &[],
            all_producible,
            catalog,
            registry,
            snapshot.tick,
            &mut eco_status,
            &mut remaining_credits,
            remaining_unit_cap_slots,
            tech_reserve,
            0,
            producer_queue_free_tick,
            pending_builder_completions,
            pending_t2_engineer_completions,
            pending_combat_completions,
            pending_transport_completions,
            pending_experimental_completions,
            pending_unit_completions,
            &mut cmds,
        );
    }

    // 1. Structure upgrades scaled by difficulty (`Easy+`: extractors, factories, fabricators!).
    let max_upgrades: usize = match eco_status.difficulty {
        AiDifficulty::VeryEasy => 0,
        AiDifficulty::Easy | AiDifficulty::Medium => 1,
        AiDifficulty::Hard => 2,
        AiDifficulty::VeryHard => 3,
        AiDifficulty::Impossible => 4,
    };
    if max_upgrades > 0 {
        execute_additional_upgrades(
            player,
            snapshot.tick,
            owned_friendly,
            catalog,
            prioritized_upgrades,
            max_upgrades,
            tech_reserve,
            milestone,
            &mut eco_status,
            &mut remaining_credits,
            upgrading_structures,
            stock.as_deref_mut(),
            &mut cmds,
        );
    }

    // 2. Parallel multi-builder dispatch honoring full `max_extractors()` & `max_factories()` caps!
    //    When saving specifically for an upgrade/unit milestone, skip paid new-structure builds
    //    while keeping zero-cost construction assist, damaged-structure repair, and exploration active.
    let skip_builds_for_unit_milestone = matches!(
        milestone,
        TechMilestone::ExtractorUpgrade
            | TechMilestone::FirstT2Factory
            | TechMilestone::FirstT2Engineer
            | TechMilestone::FirstExperimentalUnit
    ) && remaining_credits < tech_reserve.saturating_add(700);
    dispatch_parallel_builders(
        player,
        owned_friendly,
        base_anchor,
        expansion_anchor,
        idle_builders,
        has_t1_builder,
        all_buildable,
        catalog,
        perception,
        enemies,
        &mut remaining_nodes,
        resource_nodes,
        &mut eco_status,
        &mut remaining_credits,
        tech_reserve,
        milestone,
        0,
        skip_builds_for_unit_milestone,
        snapshot,
        map,
        home_island,
        hover_island,
        route_cache,
        &mut reserved_tiles,
        &mut used_builders,
        assigned_build_targets,
        assigned_build_types,
        stock,
        last_zone_build_tick,
        last_expansion_tick,
        next_order_id,
        &mut cmds,
    );

    // 3. Reclaim nearby safe, domain-reachable visible wrecks with leftover idle builders (`Easy+`).
    // P2AH-048: Introspect `can_reclaim` AND avoid diverting T2 engineers during high-tier
    // superstructure milestones; P2AH-052: use `RouteCache::connected` for off-home island pairs.
    if eco_status.difficulty.uses_upgrades_and_reclaim()
        && let Some((wreck_id, wreck_pos, val)) = nearest_wreck
        && val >= 100
    {
        let wreck_tile = TilePos::from_world(wreck_pos, snapshot.tile_size);
        let save_t2_eng = matches!(
            milestone,
            TechMilestone::ExperimentalFactory
                | TechMilestone::AntiNukeLauncher
                | TechMilestone::NukeSilo
        );
        let mut reclaimers: Vec<UnitId> = Vec::new();
        for &b in idle_builders {
            if used_builders.contains(&b.id) || assigned_build_targets.contains_key(&b.id) {
                continue;
            }
            let Some(be) = catalog.get(b.unit_type) else {
                continue;
            };
            if !be.can_reclaim || (save_t2_eng && be.is_t2_engineer()) {
                continue;
            }
            let b_tile = TilePos::from_world(b.pos, snapshot.tile_size);
            let reachable = match b.move_domain {
                MoveDomain::Air => true,
                MoveDomain::Land => {
                    if let Some(m) = home_island {
                        let w_home = mask_contains_near(m, wreck_tile, 2);
                        let b_home = mask_contains_near(m, b_tile, 2);
                        if w_home && b_home {
                            true
                        } else if !w_home && !b_home {
                            route_cache
                                .get(snapshot, map, perception, MoveDomain::Land)
                                .connected(b_tile, wreck_tile)
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                }
                MoveDomain::Hover | MoveDomain::Amphibious | MoveDomain::Naval => {
                    if let Some(m) = hover_island {
                        let w_home = mask_contains_near(m, wreck_tile, 2);
                        let b_home = mask_contains_near(m, b_tile, 2);
                        if w_home && b_home {
                            true
                        } else if !w_home && !b_home {
                            route_cache
                                .get(snapshot, map, perception, b.move_domain)
                                .connected(b_tile, wreck_tile)
                        } else {
                            false
                        }
                    } else {
                        true
                    }
                }
            };
            if reachable {
                reclaimers.push(b.id);
            }
        }
        if !reclaimers.is_empty() {
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::ReclaimTarget {
                    builders: reclaimers,
                    target_wreck: Some(wreck_id),
                    target_unit: None,
                    queued: false,
                },
            });
        }
    }

    // 4. Parallel multi-factory production scaling honoring `max_parallel_queues_per_tick()` & `max_combat_units()`!
    if !queues_first {
        dispatch_parallel_queues(
            player,
            eco_status.allow_starter_units,
            producers,
            &[],
            all_producible,
            catalog,
            registry,
            snapshot.tick,
            &mut eco_status,
            &mut remaining_credits,
            remaining_unit_cap_slots,
            tech_reserve,
            0,
            producer_queue_free_tick,
            pending_builder_completions,
            pending_t2_engineer_completions,
            pending_combat_completions,
            pending_transport_completions,
            pending_experimental_completions,
            pending_unit_completions,
            &mut cmds,
        );
    }

    (cmds, remaining_credits)
}

/// Domain reachability and local danger are evaluated once for each squad.
struct SquadReadiness {
    stranded: bool,
    engage: bool,
    splash: bool,
    // Only a released offensive squad can select a target anywhere on the map.
    local_center: Option<Vec2Fx>,
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "native squad orders use team perception, terrain, combat abilities and the order allocator"
)]
fn native_tactics(
    player: PlayerId,
    difficulty: AiDifficulty,
    eff_now: Tick,
    squads: &[TacticalSquad],
    owned_friendly: &[&UnitSnapshot],
    enemies: &[&UnitSnapshot],
    nudged_units: &[UnitId],
    fair_nuke_strike: Option<(UnitId, Vec2Fx)>,
    fair_attack_point: Vec2Fx,
    fair_non_visible_attack_point: Vec2Fx,
    scout_point: Option<Vec2Fx>,
    base_anchor: TilePos,
    rally_home: Vec2Fx,
    eligibility: &[SquadReadiness],
    voyages: &mut Voyages,
    water: Option<&Routes>,
    land: Option<&LandIslandMask>,
    hover: Option<&LandIslandMask>,
    priority: TargetPriority,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    perception: &TeamPerception<'_>,
    catalog: &RegistryCatalog,
    registry: &BakedRegistry,
    casts: &mut CastPlan<'_>,
    submerge_cooldowns: &BTreeMap<UnitId, Tick>,
    squad_last_formation: &mut BTreeMap<SquadId, Formation>,
    next_order_id: &mut u64,
) -> Vec<SimCommand> {
    let mut cmds = Vec::with_capacity(squads.len().saturating_add(1));
    let tile_size = snapshot.tile_size;
    let route_policy = if difficulty.uses_flanking() {
        RoutePolicy::SafeFlank
    } else {
        RoutePolicy::Direct
    };
    let mut scout_dispatched = false;
    let mut naval_active = false;
    for (sq, ready) in squads.iter().zip(eligibility) {
        let domain_stranded = ready.stranded;
        let mut active_units = sq.units.clone();
        let region = match sq.domain {
            MoveDomain::Land => land,
            MoveDomain::Hover | MoveDomain::Amphibious => hover,
            MoveDomain::Air | MoveDomain::Naval => None,
        }
        .filter(|mask| mask.contains(TilePos::from_world(sq.centroid, tile_size)));
        let fleet = if sq.domain == MoveDomain::Naval {
            water
                .zip(
                    owned_friendly
                        .iter()
                        .copied()
                        .find(|u| Some(&u.id) == sq.units.first()),
                )
                .filter(|&(routes, ship)| {
                    routes
                        .nearest_region(TilePos::from_world(ship.pos, tile_size))
                        .is_some()
                })
        } else {
            None
        };
        if !scout_dispatched
            && fleet.is_none()
            && !domain_stranded
            && !sq.is_home_defense
            && sq.stock_launched != Some(false)
            && enemies.is_empty()
            && difficulty.uses_active_scouting()
            && let Some(pt) = scout_point
            && region
                .is_none_or(|mask| mask_contains_near(mask, TilePos::from_world(pt, tile_size), 2))
            && let Some(&scout_unit) = active_units.first()
        {
            scout_dispatched = true;
            active_units.remove(0);
            let order_id = OrderId(*next_order_id);
            *next_order_id = next_order_id.saturating_add(1);
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::MoveSquad {
                    order_id,
                    units: vec![scout_unit],
                    destination: pt,
                    policy: RoutePolicy::SafeFlank,
                    formation: Formation::Default,
                    queued: false,
                },
            });
            if active_units.is_empty() {
                continue;
            }
        }
        let order_id = OrderId(*next_order_id);
        *next_order_id = next_order_id.saturating_add(1);
        if ready.engage {
            // Local contact authorizes a local response even during the
            // opening grace period. Apply strategic priority within that area.
            let radius = Fixed::from_int(24).saturating_mul(tile_size);
            let candidates: Vec<_> = enemies
                .iter()
                .copied()
                .filter(|e| {
                    ready
                        .local_center
                        .is_none_or(|c| e.pos.distance(c) <= radius)
                })
                .collect();
            // Prefer enemies on the squad's landmass when both are visible.
            // Keep cross-shore fire possible if no compatible local target exists.
            let avoided = fleet.and_then(|(_, ship)| voyages.avoid(ship));
            let (target, naval_firing_point) = if let Some((routes, ship)) = fleet {
                // P4AH-003: Pre-extract ship weapons once per cohort and rank engageable targets
                // in exact `select_priority_target_for_squad` order, stopping on the first enemy
                // with a valid coastal firing point instead of scanning every visible enemy.
                let mut picked = (None, None);
                if let Some(weapons) = ShipNavalWeapons::prepare(ship, tile_size, registry) {
                    let ranked = rank_priority_targets_for_squad(&candidates, sq, priority);
                    for enemy in ranked {
                        if let Some(pt) = routes.firing_point_prepared(
                            ship, &weapons, enemy, avoided, tile_size, registry,
                        ) {
                            picked = (Some(enemy), Some(pt));
                            break;
                        }
                    }
                }
                picked
            } else {
                let target = region
                    .and_then(|mask| {
                        let connected: Vec<_> = candidates
                            .iter()
                            .copied()
                            .filter(|e| mask.contains(TilePos::from_world(e.pos, tile_size)))
                            .collect();
                        select_priority_target_for_squad(&connected, sq, priority)
                    })
                    .or_else(|| select_priority_target_for_squad(&candidates, sq, priority));
                (target, None)
            };
            let squad_dest = if let Some(enemy) = target {
                naval_firing_point.unwrap_or(enemy.pos)
            } else if ready.local_center.is_none() {
                let raw_dest = if enemies.is_empty() {
                    fair_attack_point
                } else {
                    fair_non_visible_attack_point
                };
                if let Some((routes, ship)) = fleet {
                    // Inland expansion probes can remain unseen forever from the sea.
                    // Project an independent far-side survey onto unexplored navigable water.
                    let survey = pick_fog_fair_opposite_sector(
                        &perception.unexplored_sectors,
                        base_anchor,
                        snapshot.map_width,
                        snapshot.map_height,
                    )
                    .map_or(raw_dest, |tile| tile.to_world_center(tile_size));
                    let Some(dest) =
                        routes.waypoint(ship, survey, snapshot, registry, true, avoided)
                    else {
                        voyages.idle_fleet = true;
                        continue;
                    };
                    dest
                } else if let Some(mask) = region {
                    resolve_reachable_fallback_dest(
                        raw_dest,
                        mask,
                        base_anchor,
                        rally_home,
                        difficulty,
                        snapshot,
                        map,
                        perception,
                    )
                } else {
                    raw_dest
                }
            } else {
                continue;
            };
            if let Some((_, ship)) = fleet {
                naval_active = true;
                voyages.order(ship, squad_dest, snapshot, eff_now);
            }
            let desired_formation = if ready.splash && difficulty.uses_flanking() {
                Formation::SpreadAntiSplash
            } else {
                Formation::Default
            };
            let prev_formation = squad_last_formation
                .get(&sq.squad_id)
                .copied()
                .unwrap_or(Formation::Default);
            if prev_formation != desired_formation {
                squad_last_formation.insert(sq.squad_id, desired_formation);
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::SetFormation {
                        units: active_units.clone(),
                        formation: desired_formation,
                    },
                });
            }
            cmds.push(SimCommand::Player {
                player,
                command: PlayerCommand::AttackMove {
                    order_id,
                    units: active_units,
                    destination: squad_dest,
                    policy: route_policy,
                    queued: false,
                },
            });
            // P2AH-019: Evaluate AreaHeal independently of enemy proximity so damaged friendly
            // units get healed around their centroid (never cast on `enemy.pos`!).
            if difficulty.uses_abilities() {
                for &(caster, ability_id, action) in &sq.ability_units {
                    if action != TacticalAbility::Heal {
                        continue;
                    }
                    let Some(c) = owned_friendly.iter().copied().find(|u| u.id == caster) else {
                        continue;
                    };
                    let Some(ab) = registry.ability(ability_id) else {
                        continue;
                    };
                    let heal_range = if ab.range > Fixed::ZERO {
                        ab.range
                    } else {
                        ab.effect_radius
                            .unwrap_or_else(|| Fixed::from_int(6))
                            .saturating_mul(tile_size)
                    };
                    let damaged_allies: Vec<&UnitSnapshot> = owned_friendly
                        .iter()
                        .copied()
                        .filter(|u| {
                            !u.is_structure
                                && u.hp.saturating_mul(100) < u.max_hp.max(1).saturating_mul(85)
                                && u.pos.distance(c.pos) <= heal_range
                        })
                        .collect();
                    if damaged_allies.is_empty() {
                        continue;
                    }
                    let (mut sx, mut sy) = (0_i64, 0_i64);
                    for a in &damaged_allies {
                        sx = sx.saturating_add(i64::from(a.pos.x.to_raw()));
                        sy = sy.saturating_add(i64::from(a.pos.y.to_raw()));
                    }
                    let cnt = i64::try_from(damaged_allies.len()).unwrap_or(1).max(1);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "mean coordinate fits in i32 Q16.16"
                    )]
                    let centroid = Vec2Fx::new(
                        Fixed::from_raw((sx / cnt) as i32),
                        Fixed::from_raw((sy / cnt) as i32),
                    );
                    let point = if ab.range > Fixed::ZERO {
                        Some(c.pos + (centroid - c.pos).clamp_length(ab.range))
                    } else {
                        None
                    };
                    if casts.reserve(c, ab, point) {
                        cmds.push(SimCommand::Player {
                            player,
                            command: PlayerCommand::UseAbility {
                                units: vec![caster],
                                ability: ability_id,
                                target_point: point,
                                target_unit: None,
                            },
                        });
                    }
                }
            }
            if difficulty.uses_abilities()
                && let Some(enemy) = target
            {
                for &(caster, ability_id, action) in sq
                    .ability_units
                    .iter()
                    .filter(|(_, _, a)| *a != TacticalAbility::Heal)
                    .take(4)
                {
                    let Some(c) = owned_friendly.iter().copied().find(|u| u.id == caster) else {
                        continue;
                    };
                    let Some(ab) = registry.ability(ability_id) else {
                        continue;
                    };
                    if action == TacticalAbility::Blink {
                        let desired = if sq.avg_health_pct < 35 {
                            rally_home
                        } else {
                            let to_caster = (c.pos - enemy.pos).normalized_or_zero();
                            enemy.pos + to_caster * Fixed::from_int(8).saturating_mul(tile_size)
                        };
                        if let Some(blink_pt) = choose_tactical_blink_target(
                            c,
                            desired,
                            snapshot,
                            map,
                            perception,
                            catalog,
                            ab,
                            casts.world,
                        ) && casts.reserve(c, ab, Some(blink_pt))
                        {
                            cmds.push(SimCommand::Player {
                                player,
                                command: PlayerCommand::UseAbility {
                                    units: vec![caster],
                                    ability: ability_id,
                                    target_point: Some(blink_pt),
                                    target_unit: None,
                                },
                            });
                        }
                    } else if action == TacticalAbility::Afterburner {
                        // P2AH-019: Activate Afterburner when closing on distant targets or
                        // evading while damaged and not already boosting.
                        let dist = c.pos.distance(enemy.pos);
                        let should_boost = !c.afterburner_active
                            && (dist >= Fixed::from_int(14).saturating_mul(tile_size)
                                || sq.avg_health_pct < 45);
                        if should_boost && casts.reserve(c, ab, None) {
                            cmds.push(SimCommand::Player {
                                player,
                                command: PlayerCommand::UseAbility {
                                    units: vec![caster],
                                    ability: ability_id,
                                    target_point: None,
                                    target_unit: None,
                                },
                            });
                        }
                    } else {
                        let effect = ab.effect_kind();
                        if effect == rw_types::AbilityEffect::SpawnPods
                            && submerge_cooldowns.contains_key(&caster)
                        {
                            continue;
                        }
                        let dist = c.pos.distance(enemy.pos);
                        // P2AH-019: Gate `BugBeeExplode` by blast/melee proximity (`effect_radius`)
                        // instead of defaulting `range == 0` to 14 tiles (suiciding for 0 damage)!
                        let max_cast_dist = if effect == rw_types::AbilityEffect::BugBeeExplode {
                            ab.effect_radius
                                .unwrap_or_else(|| Fixed::from_int(3))
                                .saturating_mul(tile_size)
                        } else if ab.range > Fixed::ZERO {
                            ab.range
                        } else {
                            Fixed::from_int(14).saturating_mul(tile_size)
                        };
                        // P2AH-019: Gate `ShieldBoost` on `c.shield < c.max_shield / 2` so units
                        // never waste ShieldBoost at full shields!
                        if effect == rw_types::AbilityEffect::ShieldBoost
                            && (c.max_shield <= 0 || c.shield >= c.max_shield / 2)
                        {
                            continue;
                        }
                        // AIA011: Deploy when within firing range; undeploy when already deployed
                        // and the nearest visible enemy has moved well outside combat range so
                        // Mobile Turrets / Support Hovertanks don't stay immobilized forever.
                        if action == TacticalAbility::Deploy {
                            let undeploy_dist = max_cast_dist
                                .saturating_add(Fixed::from_int(6).saturating_mul(tile_size));
                            if c.is_deployed {
                                if dist <= undeploy_dist {
                                    continue;
                                }
                            } else if dist > max_cast_dist {
                                continue;
                            }
                        } else if dist > max_cast_dist {
                            continue;
                        }
                        let mut point = (ab.range > Fixed::ZERO).then_some(enemy.pos);
                        if effect == rw_types::AbilityEffect::SpawnPods
                            && let Some(pt) = point
                        {
                            // T09 + fog-fairness: Validate pod landing strictly through static
                            // Hover terrain passability, observed `perception.known_sites`, and
                            // cast range so hidden enemy buildings never leak into pod aim and
                            // `tick_with_world` matches `tick_with_map`.
                            let pod_point_valid = |cand: Vec2Fx| -> bool {
                                let tile = TilePos::from_world(cand, tile_size);
                                if tile.x < 0
                                    || tile.y < 0
                                    || tile.x >= i32::from(snapshot.map_width)
                                    || tile.y >= i32::from(snapshot.map_height)
                                {
                                    return false;
                                }
                                if ab.range > Fixed::ZERO && c.pos.distance(cand) > ab.range {
                                    return false;
                                }
                                let terrain_ok = map.map_or_else(
                                    || {
                                        is_tile_build_passable(
                                            snapshot,
                                            None,
                                            &[],
                                            tile,
                                            MoveDomain::Hover,
                                            false,
                                        )
                                    },
                                    |m| {
                                        rw_sim::pathing::terrain_passable_at(
                                            m,
                                            tile,
                                            MoveDomain::Hover,
                                            false,
                                        )
                                    },
                                );
                                terrain_ok && !perception.is_tile_known_blocked(tile, tile_size)
                            };
                            if !pod_point_valid(pt) {
                                let mut alt_point = None;
                                'ring: for r in 1..=3_i16 {
                                    for (dx, dy) in [
                                        (-r, 0),
                                        (r, 0),
                                        (0, -r),
                                        (0, r),
                                        (-r, -r),
                                        (-r, r),
                                        (r, -r),
                                        (r, r),
                                    ] {
                                        let cand = Vec2Fx::new(
                                            enemy.pos.x
                                                + Fixed::from_int(dx).saturating_mul(tile_size),
                                            enemy.pos.y
                                                + Fixed::from_int(dy).saturating_mul(tile_size),
                                        );
                                        if pod_point_valid(cand) {
                                            alt_point = Some(cand);
                                            break 'ring;
                                        }
                                    }
                                }
                                let Some(valid_pt) = alt_point else {
                                    continue;
                                };
                                point = Some(valid_pt);
                            }
                        }
                        if !casts.reserve(c, ab, point) {
                            continue;
                        }
                        // P2AH-063: Ground-targeted AoE/pod abilities (`SpawnPods`, `Emp`, `AreaHeal`)
                        // always pass `target_unit: None` so shifted landing points stay consistent.
                        let target_unit = if matches!(
                            effect,
                            rw_types::AbilityEffect::SpawnPods
                                | rw_types::AbilityEffect::Emp
                                | rw_types::AbilityEffect::EmpOvercharge
                                | rw_types::AbilityEffect::AreaHeal
                        ) {
                            None
                        } else {
                            point.map(|_| enemy.id)
                        };
                        cmds.push(SimCommand::Player {
                            player,
                            command: PlayerCommand::UseAbility {
                                units: vec![caster],
                                ability: ability_id,
                                target_point: point,
                                target_unit,
                            },
                        });
                    }
                }
            } else if difficulty.uses_abilities() {
                // Pack up deployed units (`mobile_turret`, `support_hovertank`) when no visible
                // enemy remains and the squad is advancing toward a distant destination.
                for &(caster, ability_id, action) in &sq.ability_units {
                    if action != TacticalAbility::Deploy {
                        continue;
                    }
                    let Some(c) = owned_friendly
                        .iter()
                        .copied()
                        .find(|u| u.id == caster && u.is_deployed)
                    else {
                        continue;
                    };
                    let Some(ab) = registry.ability(ability_id) else {
                        continue;
                    };
                    let max_cast_dist = if ab.range > Fixed::ZERO {
                        ab.range
                    } else {
                        Fixed::from_int(14).saturating_mul(tile_size)
                    };
                    let undeploy_dist =
                        max_cast_dist.saturating_add(Fixed::from_int(6).saturating_mul(tile_size));
                    if c.pos.distance(squad_dest) > undeploy_dist && casts.reserve(c, ab, None) {
                        cmds.push(SimCommand::Player {
                            player,
                            command: PlayerCommand::UseAbility {
                                units: vec![caster],
                                ability: ability_id,
                                target_point: None,
                                target_unit: None,
                            },
                        });
                    }
                }
            }
        } else {
            let destination = if let Some((routes, ship)) = fleet {
                let Some(dest) = routes.waypoint(ship, rally_home, snapshot, registry, false, None)
                else {
                    continue;
                };
                dest
            } else {
                rally_home
            };
            // P2AH-041: Exclude `nudged_units` (freshly cleared from blocked factory exits) from
            // non-engaging `HoldSafe` orders so factory exit clearance isn't overwritten on the same tick!
            let hold_policy = if !domain_stranded
                && sq.centroid.distance(rally_home) > Fixed::from_int(24).saturating_mul(tile_size)
            {
                RoutePolicy::SafeFlank
            } else {
                RoutePolicy::HoldSafe
            };
            if hold_policy == RoutePolicy::HoldSafe && !nudged_units.is_empty() {
                active_units.retain(|uid| !nudged_units.contains(uid));
            }
            if !active_units.is_empty() {
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::MoveSquad {
                        order_id,
                        units: active_units,
                        destination,
                        policy: hold_policy,
                        formation: Formation::TanksFront,
                        queued: false,
                    },
                });
            }
            if difficulty.uses_abilities() {
                // Undeploy deployed units when rallying back home so they can actually move.
                for &(caster, ability_id, action) in &sq.ability_units {
                    if action != TacticalAbility::Deploy {
                        continue;
                    }
                    let Some(c) = owned_friendly
                        .iter()
                        .copied()
                        .find(|u| u.id == caster && u.is_deployed)
                    else {
                        continue;
                    };
                    let Some(ab) = registry.ability(ability_id) else {
                        continue;
                    };
                    let max_cast_dist = if ab.range > Fixed::ZERO {
                        ab.range
                    } else {
                        Fixed::from_int(14).saturating_mul(tile_size)
                    };
                    let undeploy_dist =
                        max_cast_dist.saturating_add(Fixed::from_int(6).saturating_mul(tile_size));
                    if c.pos.distance(destination) > undeploy_dist && casts.reserve(c, ab, None) {
                        cmds.push(SimCommand::Player {
                            player,
                            command: PlayerCommand::UseAbility {
                                units: vec![caster],
                                ability: ability_id,
                                target_point: None,
                                target_unit: None,
                            },
                        });
                    }
                }
            }
        }
    }
    voyages.idle_fleet &= !naval_active;
    if let Some((silo_id, target_pos)) = fair_nuke_strike {
        cmds.push(SimCommand::Player {
            player,
            command: PlayerCommand::LaunchNuke {
                silo: silo_id,
                target: target_pos,
            },
        });
    }
    cmds
}

#[expect(
    clippy::too_many_arguments,
    reason = "minimal offline strategy failsafe maps combat power ratios, threats, and water/air-only topology cleanly"
)]
fn native_strategy(
    tick: Tick,
    friendly_combat_power: u32,
    enemy_power: u32,
    enemy_air_count: u32,
    enemy_naval_count: u32,
    own_combat_units: u32,
    own_credits: i32,
    own_income: i32,
    home_under_threat: bool,
    friendly_anchor: TilePos,
    fair_attack_sector: Option<TilePos>,
    is_water_map: bool,
    air_only_map: bool,
) -> AiDirective {
    // P2AH-042: Require observed `enemy_power > 0` for `TimingPush` (never lock unscouted fogged
    // matches into `TimingPush` at 2 units), and add a high-income/surplus transition to `TechRush`
    // so `Hard`'s Experimental Factory unlock is genuinely reachable!
    let posture = if enemy_air_count >= 3 {
        AiPosture::CounterAir
    } else if enemy_naval_count >= 3 && is_water_map {
        AiPosture::CounterNaval
    } else if home_under_threat && enemy_power > friendly_combat_power.saturating_mul(3) / 2 {
        AiPosture::Turtle
    } else if !home_under_threat
        && own_combat_units >= 30
        && own_credits >= 16_000
        && own_income >= 180
        && (enemy_power == 0 || friendly_combat_power >= enemy_power)
    {
        AiPosture::TechRush
    } else if enemy_power > 0 && own_combat_units >= 2 && friendly_combat_power > enemy_power {
        AiPosture::TimingPush
    } else {
        AiPosture::Boom
    };
    let preferred_domain = if air_only_map || enemy_air_count >= 3 {
        Some(MoveDomain::Air)
    } else if is_water_map {
        Some(MoveDomain::Naval)
    } else {
        Some(MoveDomain::Land)
    };
    AiDirective {
        posture,
        target_priority: if enemy_air_count >= 3 {
            TargetPriority::AntiAir
        } else {
            TargetPriority::HighestThreat
        },
        attack_sector: fair_attack_sector,
        defend_sector: Some(friendly_anchor),
        preferred_domain,
        updated_tick: tick,
    }
}

// ================================================================================================
// Deterministic geometry & state helpers
// ================================================================================================

const fn zone_bucket(tile: TilePos) -> (i32, i32) {
    (tile.x.div_euclid(18), tile.y.div_euclid(18))
}

fn zone_cooling(
    last: &BTreeMap<(i32, i32), Tick>,
    key: (i32, i32),
    now: Tick,
    interval: u64,
) -> bool {
    last.get(&key)
        .is_some_and(|prev| now.0.saturating_sub(prev.0) < interval)
}

/// Strictly fog-fair Expansion Outpost anchor: picks an ALREADY owned, completed friendly
/// extractor at least `16` tiles from `base_anchor` with the fewest nearby defenses/factories
/// (matching `ResourceOutpost` / `ForwardOutpost` behavior without ever peeking at fog).
fn find_expansion_outpost_anchor(
    owned_friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    base_anchor: TilePos,
    tile_size: Fixed,
) -> Option<TilePos> {
    const MIN_OUTPOST_DIST_SQ: i64 = 16 * 16;
    const OUTPOST_SUPPORT_RADIUS_SQ: i64 = 14 * 14;
    owned_friendly
        .iter()
        .copied()
        .filter(|u| {
            u.is_structure
                && u.build_progress_pct >= 100
                && catalog.get(u.unit_type).is_some_and(|e| e.is_extractor)
        })
        .filter_map(|ext| {
            let tile = TilePos::from_world(ext.pos, tile_size);
            let dist_sq = tile_dist_sq(tile, base_anchor);
            if dist_sq < MIN_OUTPOST_DIST_SQ {
                return None;
            }
            let nearby_support = owned_friendly
                .iter()
                .filter(|s| {
                    s.is_structure
                        && catalog
                            .get(s.unit_type)
                            .is_some_and(|e| e.is_turret || e.is_factory || e.is_laser_defense)
                        && tile_dist_sq(TilePos::from_world(s.pos, tile_size), tile)
                            <= OUTPOST_SUPPORT_RADIUS_SQ
                })
                .count();
            Some((nearby_support, std::cmp::Reverse(dist_sq), ext.id, tile))
        })
        .min_by_key(|&(support, rev_dist, uid, _)| (support, rev_dist, uid))
        .map(|(_, _, _, tile)| tile)
}

/// Computes a deterministic forward sign vector `(dir_x, dir_y)` from `origin` toward `target`,
/// defaulting to `(1, 0)` ONLY when both axes are zero so N/S and E/W symmetry are preserved.
const fn symmetric_forward_dir(origin: TilePos, target: TilePos) -> (i32, i32) {
    let sx = (target.x - origin.x).signum();
    let sy = (target.y - origin.y).signum();
    if sx == 0 && sy == 0 { (1, 0) } else { (sx, sy) }
}

/// Exact 180-degree symmetric forward sign from `origin` toward the true geometric center
/// `((map_width - 1)/2, (map_height - 1)/2)` so even-sized maps (e.g. `64x64`) are mirrored
/// with zero `(+0.5, +0.5)` bias, while bases sitting on an even-map midline (`|dx| <= 1`)
/// stay strictly cardinal instead of drifting diagonally.
const fn symmetric_forward_dir_to_map_center(
    origin: TilePos,
    map_width: u16,
    map_height: u16,
) -> (i32, i32) {
    let dx = (map_width as i32 - 1) - origin.x.saturating_mul(2);
    let dy = (map_height as i32 - 1) - origin.y.saturating_mul(2);
    let sx = if dx.abs() <= 1 && dy.abs() > 1 {
        0
    } else {
        dx.signum()
    };
    let sy = if dy.abs() <= 1 && dx.abs() > 1 {
        0
    } else {
        dy.signum()
    };
    if sx == 0 && sy == 0 { (1, 0) } else { (sx, sy) }
}

/// Exact squared distance to the true geometric map center in `2x` tile coordinates (`4 * d^2`)
/// so `tile` and its 180-degree mirror `(w - 1 - tile.x, h - 1 - tile.y)` always yield identical
/// scores on both even and odd map dimensions.
const fn dist_sq_to_map_center_4x(tile: TilePos, map_width: u16, map_height: u16) -> i64 {
    let dx = (tile.x as i64 * 2) - (map_width as i64 - 1);
    let dy = (tile.y as i64 * 2) - (map_height as i64 - 1);
    dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
}

/// Computes a deterministic, position-symmetric local-frame tie-breaker `(forward_proj, lateral_proj)`
/// for `cand` relative to `origin` along the forward direction `(dir_x, dir_y)` so swapping Team 0
/// and Team 1 on a 180-degree symmetric map yields exact mirrored selections.
const fn symmetric_local_tie_key(
    cand: TilePos,
    origin: TilePos,
    dir_x: i32,
    dir_y: i32,
) -> (i64, i64) {
    let rx = (cand.x as i64).saturating_sub(origin.x as i64);
    let ry = (cand.y as i64).saturating_sub(origin.y as i64);
    let dx = dir_x as i64;
    let dy = dir_y as i64;
    let forward = rx.saturating_mul(dx).saturating_add(ry.saturating_mul(dy));
    let lateral = dx.saturating_mul(ry).saturating_sub(dy.saturating_mul(rx));
    (forward, lateral)
}

/// Picks an unexplored fog sector purely from static map geometry (preferring sectors across the
/// map opposite `base_anchor` over dead corners behind our own base — 100% zero enemy peeking!).
fn pick_fog_fair_opposite_sector(
    unexplored_sectors: &[TilePos],
    base_anchor: TilePos,
    map_width: u16,
    map_height: u16,
) -> Option<TilePos> {
    let mirror = TilePos::new(
        i32::from(map_width)
            .saturating_sub(1)
            .saturating_sub(base_anchor.x),
        i32::from(map_height)
            .saturating_sub(1)
            .saturating_sub(base_anchor.y),
    );
    let (dir_x, dir_y) = symmetric_forward_dir(base_anchor, mirror);
    unexplored_sectors.iter().copied().min_by_key(|&t| {
        (
            tile_dist_sq(t, mirror),
            symmetric_local_tie_key(t, base_anchor, dir_x, dir_y),
        )
    })
}

/// Prefers unexplored sectors reachable within `reach_mask` (so land/hover armies never lock
/// onto unreachable mid-lake islands like `(60, 65)` in `central_lake`), falling back to all
/// `unexplored_sectors` only when no reachable unexplored sectors remain.
fn pick_reachable_opposite_sector(
    unexplored_sectors: &[TilePos],
    base_anchor: TilePos,
    map_width: u16,
    map_height: u16,
    reach_mask: Option<&LandIslandMask>,
) -> Option<TilePos> {
    if let Some(mask) = reach_mask {
        let reachable: Vec<TilePos> = unexplored_sectors
            .iter()
            .copied()
            .filter(|&t| mask_contains_near(mask, t, 2))
            .collect();
        if let Some(tile) =
            pick_fog_fair_opposite_sector(&reachable, base_anchor, map_width, map_height)
        {
            return Some(tile);
        }
    }
    pick_fog_fair_opposite_sector(unexplored_sectors, base_anchor, map_width, map_height)
}

/// Ensures non-Air offensive squads never receive an unreachable off-island fallback destination
/// (such as a water-ringed center island on `central_lake` when `fair_non_visible_attack_point`
/// falls back to `map_center` or an island scout sector). Strictly 100% fog-fair!
#[expect(
    clippy::too_many_arguments,
    reason = "resolves domain-reachable fog-fair fallback destination across intel, radar, sectors, static spawns, and mask snapping"
)]
fn resolve_reachable_fallback_dest(
    default_dest: Vec2Fx,
    mask: &LandIslandMask,
    base_anchor: TilePos,
    base_world: Vec2Fx,
    difficulty: AiDifficulty,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    perception: &TeamPerception<'_>,
) -> Vec2Fx {
    let tile_size = snapshot.tile_size;
    let default_tile = TilePos::from_world(default_dest, tile_size);
    if mask_contains_near(mask, default_tile, 2) {
        return default_dest;
    }

    // 1. Fairly remembered enemy inside this squad's reachable landmass (Hard+ only).
    if difficulty.uses_intel_memory()
        && let Some(contact) = perception
            .remembered_enemies
            .iter()
            .filter(|c| c.is_structure && mask_contains_near(mask, c.tile, 2))
            .min_by_key(|c| (dist_sq_i128(c.pos, base_world), c.unit_id))
            .or_else(|| {
                perception
                    .remembered_enemies
                    .iter()
                    .filter(|c| mask_contains_near(mask, c.tile, 2))
                    .min_by_key(|c| (dist_sq_i128(c.pos, base_world), c.unit_id))
            })
    {
        return contact.pos;
    }

    // 2. Unidentified Watch Tower radar blip inside this squad's reachable landmass.
    if difficulty != AiDifficulty::VeryEasy
        && let Some(blip_pos) = perception
            .radar_blips
            .iter()
            .map(|b| b.pos)
            .find(|&pos| mask_contains_near(mask, TilePos::from_world(pos, tile_size), 2))
    {
        return blip_pos;
    }

    // 3. Reachable unexplored fog sector inside this squad's landmass (opposite base first).
    let reachable_unexplored: Vec<TilePos> = perception
        .unexplored_sectors
        .iter()
        .copied()
        .filter(|&t| mask_contains_near(mask, t, 2))
        .collect();
    if let Some(sector) = pick_fog_fair_opposite_sector(
        &reachable_unexplored,
        base_anchor,
        snapshot.map_width,
        snapshot.map_height,
    ) {
        return sector.to_world_center(tile_size);
    }

    // 4. Static map spawn reachable within `mask` away from our own base (purely static map
    //    geometry — zero enemy peeking — preferring spawns not currently under empty vision).
    let my_fog = snapshot.fog.iter().find(|f| f.team == perception.team);
    let mirror = TilePos::new(
        i32::from(snapshot.map_width)
            .saturating_sub(1)
            .saturating_sub(base_anchor.x),
        i32::from(snapshot.map_height)
            .saturating_sub(1)
            .saturating_sub(base_anchor.y),
    );
    let (dir_x, dir_y) =
        symmetric_forward_dir_to_map_center(base_anchor, snapshot.map_width, snapshot.map_height);
    if let Some(m) = map {
        let best_spawn = m
            .spawns
            .iter()
            .copied()
            .filter(|&sp| {
                tile_dist_sq(sp, base_anchor) > 16 * 16 && mask_contains_near(mask, sp, 3)
            })
            .min_by_key(|&sp| {
                let currently_visible = my_fog.is_some_and(|fog| {
                    !fog.reveal_all
                        && fog_tile_bit(&fog.visible, snapshot.map_width, snapshot.map_height, sp)
                });
                (
                    currently_visible,
                    tile_dist_sq(sp, mirror),
                    symmetric_local_tie_key(sp, base_anchor, dir_x, dir_y),
                )
            });
        if let Some(sp) = best_spawn {
            let snapped = mask
                .nearest_tile_to(sp, base_anchor, dir_x, dir_y)
                .unwrap_or(sp);
            return snapped.to_world_center(tile_size);
        }
    }

    // 5. Snap mirrored opposite anchor (or `default_tile`) to the nearest tile inside `mask`.
    let map_center_tile = TilePos::new(
        i32::from(snapshot.map_width / 2),
        i32::from(snapshot.map_height / 2),
    );
    let snap_goal = if tile_dist_sq(default_tile, base_anchor) > 12 * 12
        && tile_chebyshev_dist(default_tile, map_center_tile) > 4
    {
        default_tile
    } else {
        mirror
    };
    mask.nearest_tile_to(snap_goal, base_anchor, dir_x, dir_y)
        .map_or(default_dest, |t| t.to_world_center(tile_size))
}

fn friendly_base_anchor(
    friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    tile_size: Fixed,
) -> Option<TilePos> {
    // Prefer friendly Command Center -> completed factory -> core non-turret/non-extractor
    // structure -> any structure -> any unit (never anchoring on a forward turret or extractor!).
    if let Some(cc) = friendly.iter().find(|u| {
        catalog
            .get(u.unit_type)
            .is_some_and(|e| e.is_command_center)
    }) {
        return Some(TilePos::from_world(cc.pos, tile_size));
    }
    if let Some(fac) = friendly.iter().find(|u| {
        u.is_structure
            && u.build_progress_pct >= 100
            && catalog.get(u.unit_type).is_some_and(|e| e.is_factory)
    }) {
        return Some(TilePos::from_world(fac.pos, tile_size));
    }
    if let Some(core) = friendly.iter().find(|u| {
        u.is_structure
            && catalog
                .get(u.unit_type)
                .is_some_and(|e| !e.is_turret && !e.is_extractor)
    }) {
        return Some(TilePos::from_world(core.pos, tile_size));
    }
    if let Some(s) = friendly.iter().find(|u| u.is_structure) {
        return Some(TilePos::from_world(s.pos, tile_size));
    }
    friendly
        .first()
        .map(|u| TilePos::from_world(u.pos, tile_size))
}

fn friendly_base_anchor_for_owner(
    owned_friendly: &[&UnitSnapshot],
    team_friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    tile_size: Fixed,
) -> TilePos {
    friendly_base_anchor(owned_friendly, catalog, tile_size)
        .or_else(|| friendly_base_anchor(team_friendly, catalog, tile_size))
        .unwrap_or(TilePos::new(6, 6))
}

const fn tile_dist_sq(a: TilePos, b: TilePos) -> i64 {
    let dx = (a.x as i64) - (b.x as i64);
    let dy = (a.y as i64) - (b.y as i64);
    dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
}

const fn tile_chebyshev_dist(a: TilePos, b: TilePos) -> i32 {
    let dx = a.x.abs_diff(b.x);
    let dy = a.y.abs_diff(b.y);
    let max = if dx > dy { dx } else { dy };
    if max > i32::MAX as u32 {
        i32::MAX
    } else {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "explicitly clamped to <= i32::MAX"
        )]
        let out = max as i32;
        out
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "filters unclaimed resource nodes strictly by fog exploration, island reachability, and active assignments"
)]
fn find_unclaimed_resource_nodes(
    perception: &TeamPerception<'_>,
    enemies: &[&UnitSnapshot],
    resource_nodes: &[TilePos],
    tile_size: Fixed,
    map_width: u16,
    map_height: u16,
    my_fog: Option<&rw_sim::TeamFogSnapshot>,
    anchor: TilePos,
    land_island_only: Option<&LandIslandMask>,
    assigned_targets: &BTreeMap<UnitId, TilePos>,
    contested_cooldown: &BTreeMap<TilePos, Tick>,
) -> Vec<TilePos> {
    // Keep unarmed builders away from currently visible enemies (~14t) and fairly remembered
    // enemy static structures (~16t), without letting stale remembered mobile scouts blacklist
    // our own natural expansions for 30s!
    const VISIBLE_DANGER_RADIUS_SQ: i64 = 14 * 14;
    const STRUCTURE_DANGER_RADIUS_SQ: i64 = 16 * 16;

    let mut unclaimed: Vec<(i64, TilePos)> = resource_nodes
        .iter()
        .copied()
        .filter(|&node| {
            // 100% zero-cheat fog gate: NEVER read or expand to pitch-black Unexplored resource
            // nodes when Fog of War is active (`!reveal_all`)!
            if let Some(fog) = my_fog
                && !fog.reveal_all
                && !fog_tile_bit(&fog.explored, map_width, map_height, node)
            {
                return false;
            }
            if perception.is_resource_node_known_claimed(node, tile_size) {
                return false;
            }
            if assigned_targets.values().any(|&t| t == node) {
                return false;
            }
            if contested_cooldown.contains_key(&node) {
                return false;
            }
            // Strictly fog-fair safety check: never walk an unarmed builder into currently visible
            // hostile fire or a fairly remembered enemy base/turret structure!
            let near_visible_enemy = enemies.iter().any(|e| {
                let et = TilePos::from_world(e.pos, tile_size);
                tile_dist_sq(node, et) <= VISIBLE_DANGER_RADIUS_SQ
            });
            if near_visible_enemy {
                return false;
            }
            let near_remembered_structure = perception.remembered_enemies.iter().any(|c| {
                c.is_structure && tile_dist_sq(node, c.tile) <= STRUCTURE_DANGER_RADIUS_SQ
            });
            if near_remembered_structure {
                return false;
            }
            // Builders stand beside deposits. The deposit itself blocks land traffic.
            if let Some(mask) = land_island_only
                && !mask_contains_near(mask, node, 1)
            {
                return false;
            }
            true
        })
        .map(|node| (tile_dist_sq(node, anchor), node))
        .collect();
    // Always pick nearest explored unclaimed node to the team's own base anchor first, breaking
    // equidistant ties symmetrically in the team's local forward/lateral frame!
    let (dir_x, dir_y) = symmetric_forward_dir_to_map_center(anchor, map_width, map_height);
    unclaimed.sort_by_key(|&(d2, n)| (d2, symmetric_local_tie_key(n, anchor, dir_x, dir_y)));
    unclaimed.into_iter().map(|(_, n)| n).collect()
}

/// Picks the nearest unexplored passable tile within our natural expansion ring (`14..=48` tiles
/// from `base_anchor`), weighted toward the map interior rather than dead edge corners behind base.
/// Uses strictly `fog.explored` and static map passability — ZERO peeking at `resource_nodes`!
#[expect(
    clippy::too_many_arguments,
    reason = "samples fog-fair unexplored frontier around base respecting passability, home island, and visible threats"
)]
fn find_nearest_unexplored_expansion_probe(
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    my_fog: &rw_sim::TeamFogSnapshot,
    base_anchor: TilePos,
    enemies: &[&UnitSnapshot],
    perception: &TeamPerception<'_>,
    home_island: Option<&LandIslandMask>,
    land_only: bool,
) -> Option<TilePos> {
    const MIN_PROBE_DIST_SQ: i64 = 14 * 14;
    const MAX_PROBE_DIST_SQ: i64 = 48 * 48;
    const VISIBLE_DANGER_RADIUS_SQ: i64 = 14 * 14;
    const STRUCTURE_DANGER_RADIUS_SQ: i64 = 16 * 16;
    if my_fog.reveal_all || my_fog.explored.is_empty() {
        return None;
    }
    let w = i32::from(snapshot.map_width);
    let h = i32::from(snapshot.map_height);
    if w < 8 || h < 8 {
        return None;
    }
    let (dir_x, dir_y) =
        symmetric_forward_dir_to_map_center(base_anchor, snapshot.map_width, snapshot.map_height);
    let domain = if land_only {
        MoveDomain::Land
    } else {
        MoveDomain::Hover
    };
    let mut best: Option<(i64, (i64, i64), TilePos)> = None;
    let step: i32 = 6;
    // Sample symmetrically relative to `base_anchor` so Team 0 and Team 1 mirrored spawns probe
    // exact mirrored offsets instead of an asymmetric global grid!
    let mut dy = -48_i32;
    while dy <= 48 {
        let mut dx = -48_i32;
        while dx <= 48 {
            let cand = TilePos::new(
                base_anchor.x.saturating_add(dx),
                base_anchor.y.saturating_add(dy),
            );
            if cand.x >= 4 && cand.x < w - 4 && cand.y >= 4 && cand.y < h - 4 {
                let d2 = tile_dist_sq(cand, base_anchor);
                if (MIN_PROBE_DIST_SQ..=MAX_PROBE_DIST_SQ).contains(&d2)
                    && !fog_tile_bit(
                        &my_fog.explored,
                        snapshot.map_width,
                        snapshot.map_height,
                        cand,
                    )
                    && is_tile_build_passable(snapshot, map, &[], cand, domain, false)
                    && home_island.is_none_or(|mask| mask.contains(cand))
                    && !enemies.iter().any(|e| {
                        let et = TilePos::from_world(e.pos, snapshot.tile_size);
                        tile_dist_sq(cand, et) <= VISIBLE_DANGER_RADIUS_SQ
                    })
                    && !perception.remembered_enemies.iter().any(|c| {
                        c.is_structure && tile_dist_sq(cand, c.tile) <= STRUCTURE_DANGER_RADIUS_SQ
                    })
                {
                    // Prefer forward/interior expansion ring tiles over dead edge corners behind base.
                    // Score in 4x exact center coordinates so even dimensions (e.g. `64x64`) are
                    // 100% 180-degree symmetric between mirrored spawns.
                    let score = d2
                        .saturating_mul(8)
                        .saturating_add(dist_sq_to_map_center_4x(
                            cand,
                            snapshot.map_width,
                            snapshot.map_height,
                        ));
                    let tie = symmetric_local_tie_key(cand, base_anchor, dir_x, dir_y);
                    if best.is_none_or(|(best_score, best_tie, _)| {
                        score < best_score || (score == best_score && tie < best_tie)
                    }) {
                        best = Some((score, tie, cand));
                    }
                }
            }
            dx = dx.saturating_add(step);
        }
        dy = dy.saturating_add(step);
    }
    best.map(|(_, _, tile)| tile)
}

fn find_best_wreck(
    visible_wrecks: &[&WreckSnapshot],
    anchor: Option<Vec2Fx>,
    tile_size: Fixed,
    enemies: &[&UnitSnapshot],
    perception: &TeamPerception<'_>,
    reach_mask: Option<&LandIslandMask>,
) -> Option<(rw_types::WreckId, Vec2Fx, i32)> {
    let origin = anchor.unwrap_or(Vec2Fx::ZERO);
    let max_home_dist = Fixed::from_int(28).saturating_mul(tile_size);
    let enemy_danger_r = Fixed::from_int(12).saturating_mul(tile_size);
    let struct_danger_r = Fixed::from_int(14).saturating_mul(tile_size);
    visible_wrecks
        .iter()
        .copied()
        .filter(|w| {
            if w.remaining_credits < 100 || w.pos.distance(origin) > max_home_dist {
                return false;
            }
            if enemies
                .iter()
                .any(|e| e.pos.distance(w.pos) <= enemy_danger_r)
            {
                return false;
            }
            if perception
                .remembered_enemies
                .iter()
                .any(|c| c.is_structure && c.pos.distance(w.pos) <= struct_danger_r)
            {
                return false;
            }
            let w_tile = TilePos::from_world(w.pos, tile_size);
            reach_mask.is_none_or(|m| mask_contains_near(m, w_tile, 2))
        })
        .min_by_key(|w| w.pos.distance(origin).to_raw())
        .map(|w| (w.id, w.pos, w.remaining_credits))
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks builder eligibility and multi-island route connectivity without false positives"
)]
fn pick_nearest_eligible_builder<'a>(
    idle_builders: &[&'a UnitSnapshot],
    catalog: &RegistryCatalog,
    target_struct: &CatalogEntry,
    tile: TilePos,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    perception: &TeamPerception<'_>,
    home_island: Option<&LandIslandMask>,
    hover_island: Option<&LandIslandMask>,
    route_cache: &mut RouteCache,
) -> Option<&'a UnitSnapshot> {
    let tile_size = snapshot.tile_size;
    let target_pos = tile.to_world_center(tile_size);
    let prefers_t1 = !target_struct.is_experimental_factory()
        && !target_struct.is_nuke
        && target_struct.tech_tier < 2;
    let mut best: Option<(bool, bool, i32, u32, &'a UnitSnapshot)> = None;
    for &b in idle_builders {
        if !catalog
            .get(b.unit_type)
            .is_some_and(|be| be.can_build_structure(target_struct))
        {
            continue;
        }
        let is_t2 = prefers_t1
            && catalog
                .get(b.unit_type)
                .is_some_and(CatalogEntry::is_t2_engineer);
        // P2AH-052: When both `tile` and `b_tile` are off the home island (`false == false`),
        // verify true connected-component reachability via `RouteCache` instead of assuming same island!
        let b_tile = TilePos::from_world(b.pos, tile_size);
        let unreachable = match b.move_domain {
            MoveDomain::Air => false,
            MoveDomain::Land => {
                if let Some(m) = home_island {
                    let t_home = mask_contains_near(m, tile, 2);
                    let b_home = mask_contains_near(m, b_tile, 2);
                    if t_home && b_home {
                        false
                    } else if !t_home && !b_home {
                        !route_cache
                            .get(snapshot, map, perception, MoveDomain::Land)
                            .connected(b_tile, tile)
                    } else {
                        true
                    }
                } else {
                    false
                }
            }
            MoveDomain::Hover | MoveDomain::Amphibious | MoveDomain::Naval => {
                if let Some(m) = hover_island {
                    let t_home = mask_contains_near(m, tile, 2);
                    let b_home = mask_contains_near(m, b_tile, 2);
                    if t_home && b_home {
                        false
                    } else if !t_home && !b_home {
                        !route_cache
                            .get(snapshot, map, perception, b.move_domain)
                            .connected(b_tile, tile)
                    } else {
                        true
                    }
                } else {
                    false
                }
            }
        };
        let key = (
            unreachable,
            is_t2,
            b.pos.distance(target_pos).to_raw(),
            b.id.index,
        );
        if best.is_none_or(|(bu, bt, bd, bi, _)| key < (bu, bt, bd, bi)) {
            best = Some((key.0, key.1, key.2, key.3, b));
        }
    }
    best.map(|(_, _, _, _, b)| b)
}

fn is_tile_build_passable(
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    resource_nodes: &[TilePos],
    tile: TilePos,
    domain: MoveDomain,
    requires_resource_node: bool,
) -> bool {
    let w = i32::from(snapshot.map_width);
    let h = i32::from(snapshot.map_height);
    if tile.x < 0 || tile.y < 0 || tile.x >= w || tile.y >= h {
        return false;
    }
    if let Some(m) = map {
        return m.tile_at(tile).is_some_and(|t| {
            can_place_structure_terrain(t, domain, requires_resource_node)
                && (requires_resource_node
                    || domain == MoveDomain::Air
                    || m.extra_move_cost_at(tile) >= 0)
        });
    }
    if requires_resource_node {
        return resource_nodes.contains(&tile);
    }
    if resource_nodes.contains(&tile) {
        return false;
    }
    if snapshot.elevation.is_empty() {
        return true;
    }
    let Ok(ux) = usize::try_from(tile.x) else {
        return false;
    };
    let Ok(uy) = usize::try_from(tile.y) else {
        return false;
    };
    let map_w = usize::from(snapshot.map_width);
    let map_h = usize::from(snapshot.map_height);
    let idx = uy.saturating_mul(map_w).saturating_add(ux);
    let Some(&elev) = snapshot.elevation.get(idx) else {
        return false;
    };
    // When full `MapData` is absent, detect bridge spans (`elev == 3` with `road_mask == 2`
    // orthogonally adjacent to water/lava `elev <= 1`) so structures never build on bridges.
    if elev == 3 && snapshot.road_mask.get(idx).copied().unwrap_or(0) == 2 {
        let near_hazard = [
            (ux > 0).then(|| idx - 1),
            (ux + 1 < map_w).then(|| idx + 1),
            (uy > 0).then(|| idx - map_w),
            (uy + 1 < map_h).then(|| idx + map_w),
        ]
        .into_iter()
        .flatten()
        .any(|n_idx| snapshot.elevation.get(n_idx).copied().unwrap_or(3) <= 1);
        if near_hazard {
            return false;
        }
    }
    match domain {
        // Elevation 0 = DeepWater/MoltenSlag, 1 = ShallowWater/AcidSwamp, 2 = AshSand, 3 = IndustrialFloor, 4/5 = Cliff.
        MoveDomain::Land => elev == 2 || elev == 3,
        MoveDomain::Naval => {
            if snapshot.biome == BiomeKind::SlagCaldera {
                elev == 1
            } else {
                elev <= 1
            }
        }
        MoveDomain::Hover | MoveDomain::Amphibious => {
            if snapshot.biome == BiomeKind::SlagCaldera {
                (1..=3).contains(&elev)
            } else {
                elev <= 3
            }
        }
        MoveDomain::Air => true,
    }
}

type ReservedSite = (rw_sim::StructureLayout, TilePos);

struct PlacementIndex {
    width: usize,
    height: usize,
    resource_nodes: Vec<u64>,
    blocked_land: Vec<u64>,
    blocked_naval: Vec<u64>,
    blocked_other: Vec<u64>,
}

impl PlacementIndex {
    fn build(
        map_width: u16,
        map_height: u16,
        resource_nodes: &[TilePos],
        perception: &TeamPerception<'_>,
    ) -> Self {
        let w = usize::from(map_width);
        let h = usize::from(map_height);
        let words = w.saturating_mul(h).div_ceil(64);
        let mut idx = Self {
            width: w,
            height: h,
            resource_nodes: vec![0_u64; words],
            blocked_land: vec![0_u64; words],
            blocked_naval: vec![0_u64; words],
            blocked_other: vec![0_u64; words],
        };
        let set_bit = |bits: &mut [u64], tile: TilePos| {
            if let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y))
                && ux < w
                && uy < h
            {
                let flat = uy.saturating_mul(w).saturating_add(ux);
                if let Some(word) = bits.get_mut(flat / 64) {
                    *word |= 1_u64 << (flat % 64);
                }
            }
        };
        for &node in resource_nodes {
            set_bit(&mut idx.resource_nodes, node);
        }
        for &(layout, anchor) in &perception.known_sites {
            for t in layout.blocking(anchor, MoveDomain::Land).tiles() {
                set_bit(&mut idx.blocked_land, t);
            }
            for t in layout.blocking(anchor, MoveDomain::Naval).tiles() {
                set_bit(&mut idx.blocked_naval, t);
            }
            for t in layout.blocking(anchor, MoveDomain::Hover).tiles() {
                set_bit(&mut idx.blocked_other, t);
            }
        }
        idx
    }

    fn test_bit(&self, bits: &[u64], tile: TilePos) -> bool {
        let (Ok(ux), Ok(uy)) = (usize::try_from(tile.x), usize::try_from(tile.y)) else {
            return false;
        };
        if ux >= self.width || uy >= self.height {
            return false;
        }
        let flat = uy.saturating_mul(self.width).saturating_add(ux);
        bits.get(flat / 64)
            .is_some_and(|&word| (word & (1_u64 << (flat % 64))) != 0)
    }

    fn is_resource_node(&self, tile: TilePos) -> bool {
        self.test_bit(&self.resource_nodes, tile)
    }

    fn area_blocked(&self, area: rw_sim::StructureFootprint, domain: MoveDomain) -> bool {
        let bits = match domain {
            MoveDomain::Land => &self.blocked_land,
            MoveDomain::Naval => &self.blocked_naval,
            MoveDomain::Hover | MoveDomain::Amphibious | MoveDomain::Air => &self.blocked_other,
        };
        area.tiles().any(|t| self.test_bit(bits, t))
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies map bounds, passability, fog-fair footprint clearance, 4-way zone anchoring, coastal reach, and reserved tiles"
)]
fn choose_placement_tile(
    snapshot: &WorldRenderSnapshot,
    perception: &TeamPerception<'_>,
    placement_index: &PlacementIndex,
    base_anchor: TilePos,
    expansion_anchor: Option<TilePos>,
    enemies: &[&UnitSnapshot],
    unclaimed_nodes: &[TilePos],
    resource_nodes: &[TilePos],
    entry: &CatalogEntry,
    zone: BuildZone,
    map: Option<&MapData>,
    reserved_tiles: &[ReservedSite],
    home_island: Option<&LandIslandMask>,
    land_builder_only: bool,
) -> Option<TilePos> {
    let active_fog = if perception.fog_active {
        snapshot.fog.iter().find(|f| f.team == perception.team)
    } else {
        None
    };
    if entry.requires_resource_node || entry.is_extractor {
        return unclaimed_nodes.iter().copied().find(|&n| {
            let area = entry.layout.construction(n);
            let occupied = entry.layout.occupied(n);
            // P2AH-028: Match `SimWorld` (`economy.rs:3175-3180`): require `ResourceNode` ONLY
            // on the anchor tile `n`, while verifying fog exploration, passable non-node terrain,
            // and non-overlapping footprints across the rest of `area` for multi-tile extractors!
            area.tiles().all(|cell| {
                let require_node_here = entry.requires_resource_node && cell == n;
                active_fog.is_none_or(|fog| {
                    fog_tile_bit(&fog.explored, snapshot.map_width, snapshot.map_height, cell)
                }) && is_tile_build_passable(
                    snapshot,
                    map,
                    resource_nodes,
                    cell,
                    entry.move_domain,
                    require_node_here,
                )
            }) && !perception
                .known_sites
                .iter()
                .any(|(layout, tile)| layout.occupied(*tile).overlaps(occupied))
                && !reserved_tiles
                    .iter()
                    .any(|(layout, tile)| layout.occupied(*tile).overlaps(occupied))
        });
    }

    // Compute a strictly fog-fair forward vector: toward nearest known enemy, falling back to
    // static map center so `Frontline`, `Core`, `Rear`, and `Expansion` ALWAYS diverge spatially!
    let base_world = base_anchor.to_world_center(snapshot.tile_size);
    let forward_ref = nearest_visible_enemy(enemies, base_world)
        .map(|e| TilePos::from_world(e.pos, snapshot.tile_size))
        .or_else(|| {
            perception
                .remembered_enemies
                .iter()
                .min_by_key(|c| (dist_sq_i128(c.pos, base_world), c.unit_id))
                .map(|c| c.tile)
        });
    let (dir_x, dir_y) = match forward_ref {
        Some(target) => symmetric_forward_dir(base_anchor, target),
        None => symmetric_forward_dir_to_map_center(
            base_anchor,
            snapshot.map_width,
            snapshot.map_height,
        ),
    };

    let (anchor, desired) = match zone {
        BuildZone::Core => (base_anchor, base_anchor),
        BuildZone::Frontline => (
            base_anchor,
            TilePos::new(
                base_anchor.x.saturating_add(dir_x * 8),
                base_anchor.y.saturating_add(dir_y * 8),
            ),
        ),
        BuildZone::Rear => (
            base_anchor,
            TilePos::new(
                base_anchor.x.saturating_sub(dir_x * 7),
                base_anchor.y.saturating_sub(dir_y * 7),
            ),
        ),
        BuildZone::Expansion => {
            if let Some(outpost) = expansion_anchor {
                (
                    outpost,
                    TilePos::new(
                        outpost.x.saturating_add(dir_x * 4),
                        outpost.y.saturating_add(dir_y * 4),
                    ),
                )
            } else {
                (
                    base_anchor,
                    TilePos::new(
                        base_anchor.x.saturating_add(dir_x * 14),
                        base_anchor.y.saturating_add(dir_y * 14),
                    ),
                )
            }
        }
    };

    let mut best: Option<(i64, (i64, i64), TilePos)> = None;
    let search_radius: i32 = if entry.move_domain == MoveDomain::Naval {
        40
    } else {
        26
    };
    for dy in -search_radius..=search_radius {
        for dx in -search_radius..=search_radius {
            if dx.abs().max(dy.abs()) < 3 {
                continue;
            }
            let cand = TilePos::new(anchor.x + dx, anchor.y + dy);
            let area = entry.layout.construction(cand);
            let occupied = entry.layout.occupied(cand);
            if !area.tiles().all(|cell| {
                active_fog.is_none_or(|fog| {
                    fog_tile_bit(&fog.explored, snapshot.map_width, snapshot.map_height, cell)
                }) && is_tile_build_passable(
                    snapshot,
                    map,
                    resource_nodes,
                    cell,
                    entry.move_domain,
                    entry.requires_resource_node,
                )
            }) {
                continue;
            }
            if area.tiles().any(|t| placement_index.is_resource_node(t))
                || placement_index.area_blocked(area, entry.move_domain)
            {
                continue;
            }
            if reserved_tiles
                .iter()
                .any(|(layout, tile)| layout.blocking(*tile, entry.move_domain).overlaps(area))
            {
                continue;
            }
            // Ensure builders never place structures across impassable barriers:
            // - Land builders stay on `home_island` (with 3t coastal reach from Naval footprint edges).
            // - Hover/Amphibious builders stay on `hover_island` (stopping at lava & cliffs!).
            if let Some(mask) = home_island {
                if land_builder_only && entry.move_domain == MoveDomain::Naval {
                    let near_coast = ((occupied.min.y - 3)..=(occupied.max.y + 3)).any(|ty| {
                        let ey = if ty < occupied.min.y {
                            occupied.min.y - ty
                        } else if ty > occupied.max.y {
                            ty - occupied.max.y
                        } else {
                            0
                        };
                        ((occupied.min.x - 3)..=(occupied.max.x + 3)).any(|tx| {
                            let ex = if tx < occupied.min.x {
                                occupied.min.x - tx
                            } else if tx > occupied.max.x {
                                tx - occupied.max.x
                            } else {
                                0
                            };
                            ex * ex + ey * ey <= 9 && mask.contains(TilePos::new(tx, ty))
                        })
                    });
                    if !near_coast {
                        continue;
                    }
                } else if entry.move_domain == MoveDomain::Land {
                    if !occupied.tiles().all(|cell| mask.contains(cell)) {
                        continue;
                    }
                } else if !occupied.tiles().any(|cell| mask.contains(cell)) {
                    continue;
                }
            }
            let score = tile_dist_sq(cand, desired);
            let tie = symmetric_local_tie_key(cand, base_anchor, dir_x, dir_y);
            if best.is_none_or(|(best_score, best_tie, _)| {
                score < best_score || (score == best_score && tie < best_tie)
            }) {
                best = Some((score, tie, cand));
            }
        }
    }
    best.map(|(_, _, tile)| tile)
}

/// Check terrain, observed structures and the actual firing origin after snapping each candidate.
#[expect(
    clippy::too_many_arguments,
    reason = "validates the mounted range and fog-safe landing site"
)]
fn choose_tactical_blink_target(
    caster: &UnitSnapshot,
    desired: Vec2Fx,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    perception: &TeamPerception<'_>,
    catalog: &RegistryCatalog,
    ability: &rw_types::AbilityProto,
    world: Option<&SimWorld>,
) -> Option<Vec2Fx> {
    let tile_size = if snapshot.tile_size > Fixed::ZERO {
        snapshot.tile_size
    } else {
        Fixed::ONE
    };
    let delta = desired - caster.pos;
    let dist_tiles = delta.length() / tile_size.max(Fixed::EPSILON);
    // Don't waste a 30s Blink cooldown to teleport < 6 tiles!
    if dist_tiles < Fixed::from_int(6) {
        return None;
    }
    let origins = blink_origins(
        caster,
        catalog.get(caster.unit_type)?.max_module_slots,
        world,
    );
    let origin = *origins.iter().min_by_key(|&&p| dist_sq_i128(p, desired))?;
    let clamped = if ability.range > Fixed::ZERO {
        origin + (desired - origin).clamp_length(ability.range)
    } else {
        desired
    };
    let center_tile = TilePos::from_world(clamped, tile_size);
    let caster_tile = TilePos::from_world(caster.pos, tile_size);
    let (dir_x, dir_y) = symmetric_forward_dir(caster_tile, center_tile);
    let caster_radius = catalog
        .get(caster.unit_type)
        .map_or(Fixed::from_int(2), |e| e.radius);
    let my_fog = snapshot.fog.iter().find(|f| f.team == caster.team);

    let is_clear_blink_tile = |tile: TilePos| -> bool {
        let w = i32::from(snapshot.map_width);
        let h = i32::from(snapshot.map_height);
        if tile.x < 0 || tile.y < 0 || tile.x >= w || tile.y >= h {
            return false;
        }
        if let Some(fog) = my_fog
            && !fog.reveal_all
            && !fog.explored.is_empty()
            && !fog_tile_bit(&fog.explored, snapshot.map_width, snapshot.map_height, tile)
        {
            return false;
        }
        // Blink abilities enforce Hover-passable landing tiles (land + water, no cliffs/lava).
        let passable = if let Some(m) = map {
            rw_sim::pathing::terrain_passable_at(m, tile, MoveDomain::Hover, false)
        } else {
            is_tile_build_passable(snapshot, None, &[], tile, MoveDomain::Hover, false)
        };
        if !passable {
            return false;
        }
        let world_pt = tile.to_world_center(tile_size);
        if ability.range > Fixed::ZERO
            && !origins
                .iter()
                .any(|p| p.distance(world_pt) <= ability.range)
        {
            return false;
        }
        !perception.known_sites.iter().any(|&(layout, anchor)| {
            let area = layout.occupied(anchor);
            area.contains(tile) || area.distance_to(world_pt, tile_size) < caster_radius
        })
    };

    for r in 0..=4_i32 {
        let mut best: Option<(i32, (i64, i64), TilePos)> = None;
        for dy in -r..=r {
            for dx in -r..=r {
                if r > 0 && dx.abs() != r && dy.abs() != r {
                    continue;
                }
                let cand = TilePos::new(center_tile.x + dx, center_tile.y + dy);
                if is_clear_blink_tile(cand) {
                    let d2 = dx * dx + dy * dy;
                    let tie = symmetric_local_tie_key(cand, caster_tile, dir_x, dir_y);
                    if best.is_none_or(|(bd2, bt, _)| d2 < bd2 || (d2 == bd2 && tie < bt)) {
                        best = Some((d2, tie, cand));
                    }
                }
            }
        }
        if let Some((_, _, tile)) = best {
            return Some(tile.to_world_center(tile_size));
        }
    }
    None
}

/// Uses only visible enemies and static terrain to change the depth of
/// submarines and amphibious aircraft or transform a flying mech.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "evaluates fog-fair submarine dive/surface and amphibious/flying-mech mode switching"
)]
fn emit_sub_and_amphib_micro(
    player: PlayerId,
    owned_friendly: &[&UnitSnapshot],
    enemies: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    registry: &BakedRegistry,
    water_profile: MapWaterProfile,
    snapshot: &WorldRenderSnapshot,
    map: Option<&MapData>,
    water_bridges: Option<&[bool]>,
    submerge_cooldowns: &mut BTreeMap<UnitId, Tick>,
    ability_cooldowns: &BTreeMap<(UnitId, AbilityId), Tick>,
    casts: &mut CastPlan<'_>,
    cmds: &mut Vec<SimCommand>,
) {
    let scan_r = Fixed::from_int(18).saturating_mul(snapshot.tile_size);
    let close_r = Fixed::from_int(12).saturating_mul(snapshot.tile_size);

    for &u in owned_friendly {
        if u.is_structure || u.build_progress_pct < 100 {
            continue;
        }
        let Some(entry) = catalog.get(u.unit_type) else {
            continue;
        };

        // 1. Submarine & Amphibious Jet `SetSubmerged` micro (strictly visible targets only!).
        if entry.can_submerge
            && !entry.submerged_only
            && submerge_cooldowns
                .get(&u.id)
                .is_none_or(|&ready| ready <= snapshot.tick)
        {
            let hp_pct = if u.max_hp > 0 {
                u64::try_from(u.hp.max(0)).unwrap_or(0).saturating_mul(100)
                    / u64::try_from(u.max_hp).unwrap_or(1)
            } else {
                100
            };
            let nearby_sub_enemy = enemies
                .iter()
                .any(|e| e.is_submerged && e.pos.distance(u.pos) <= scan_r);
            let nearby_air_enemy = enemies
                .iter()
                .any(|e| e.move_domain == MoveDomain::Air && e.pos.distance(u.pos) <= scan_r);
            let nearby_surface_enemy = enemies.iter().any(|e| {
                !e.is_submerged
                    && e.move_domain != MoveDomain::Air
                    && e.pos.distance(u.pos) <= scan_r
            });
            let nearby_enemy_aa = enemies.iter().any(|e| {
                e.pos.distance(u.pos) <= scan_r
                    && catalog.get(e.unit_type).is_some_and(|ce| ce.can_target_air)
            });

            let desired_submerged: Option<bool> = if u.move_domain == MoveDomain::Air {
                // Amphibious Jet: can dive ONLY over water; surface to fly over land or chase air!
                let over_water = dive_allowed(u, map, casts.world, water_bridges, snapshot);
                if u.is_submerged {
                    if !over_water || (!nearby_sub_enemy && (hp_pct >= 75 || !nearby_enemy_aa)) {
                        Some(false)
                    } else {
                        None
                    }
                } else if over_water && (nearby_sub_enemy || (hp_pct < 55 && nearby_enemy_aa)) {
                    Some(true)
                } else {
                    None
                }
            } else {
                // Naval submarines (`attack_submarine`, `nautilus`): dive against subs, surface
                // vessels (when not fighting aircraft), or when damaged; surface to engage air
                // threats when healthy or when clear for higher transit speed.
                if nearby_sub_enemy
                    || hp_pct < 60
                    || (nearby_surface_enemy && (!nearby_air_enemy || !entry.can_target_air))
                {
                    Some(true)
                } else if (nearby_air_enemy && entry.can_target_air && hp_pct >= 70)
                    || (!nearby_surface_enemy
                        && !nearby_air_enemy
                        && !nearby_sub_enemy
                        && u.is_submerged
                        && hp_pct >= 85)
                {
                    Some(false)
                } else {
                    None
                }
            };

            if let Some(sub) = desired_submerged
                && sub != u.is_submerged
                && (!sub || dive_allowed(u, map, casts.world, water_bridges, snapshot))
                && casts.world.is_none_or(|w| {
                    w.unit(u.id).is_some_and(|live| {
                        live.submerge_target != sub && live.scout_bot_cast_ticks == 0
                    })
                })
            {
                submerge_cooldowns.insert(u.id, snapshot.tick.advancing(120));
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::SetSubmerged {
                        units: vec![u.id],
                        submerged: sub,
                    },
                });
            }
        }

        // 2. Amphibious / `flying_mech` Land<->Air mode switch (strictly visible targets + topology!).
        if entry.can_transform_air
            && casts
                .world
                .is_none_or(|w| w.unit(u.id).is_some_and(|live| live.transform_ticks == 0))
            && let Some(proto) = registry.unit(u.unit_type)
            && let Some(&ab_id) = proto
                .abilities
                .iter()
                .find(|&&aid| registry.ability(aid).is_some_and(is_air_transform))
            && ability_cooldowns
                .get(&(u.id, ab_id))
                .is_none_or(|&ready| ready <= snapshot.tick)
        {
            let hp_pct = if u.max_hp > 0 {
                u64::try_from(u.hp.max(0)).unwrap_or(0).saturating_mul(100)
                    / u64::try_from(u.max_hp).unwrap_or(1)
            } else {
                100
            };
            let nearby_ground_enemy = enemies
                .iter()
                .any(|e| e.move_domain != MoveDomain::Air && e.pos.distance(u.pos) <= close_r);
            let nearby_enemy_aa = enemies.iter().any(|e| {
                e.pos.distance(u.pos) <= scan_r
                    && catalog.get(e.unit_type).is_some_and(|ce| ce.can_target_air)
            });
            let should_transform = if u.move_domain == MoveDomain::Land {
                water_profile.land_isolated
                    || water_profile.air_only_isolated
                    || (!nearby_ground_enemy && !enemies.is_empty() && !nearby_enemy_aa)
            } else {
                let tile = TilePos::from_world(u.pos, snapshot.tile_size);
                // P2AH-053: Match `SimWorld` landing rules (`terrain_passable_at` allows Bridge
                // and ResourceNode tiles where `flying_mech` can legally land).
                let over_land = map.map_or_else(
                    || is_tile_build_passable(snapshot, None, &[], tile, MoveDomain::Land, false),
                    |m| rw_sim::pathing::terrain_passable_at(m, tile, MoveDomain::Land, false),
                );
                over_land && hp_pct < 60 && nearby_enemy_aa
            };
            if should_transform
                && registry
                    .ability(ab_id)
                    .is_some_and(|ab| casts.reserve(u, ab, None))
            {
                cmds.push(SimCommand::Player {
                    player,
                    command: PlayerCommand::UseAbility {
                        units: vec![u.id],
                        ability: ab_id,
                        target_point: None,
                        target_unit: None,
                    },
                });
            }
        }
    }
}

fn is_air_transform(ability: &rw_types::AbilityProto) -> bool {
    ability.effect_kind() == rw_types::AbilityEffect::Transform
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TacticalAbility {
    Blink,
    Deploy,
    Heal,
    Afterburner,
    Other,
}

fn select_tactical_ability_for_unit(
    unit: &UnitSnapshot,
    entry: Option<&CatalogEntry>,
    registry: &BakedRegistry,
    ability_cooldowns: &BTreeMap<(UnitId, AbilityId), Tick>,
    now: Tick,
) -> Option<(UnitId, AbilityId, TacticalAbility)> {
    let proto = registry.unit(unit.unit_type)?;
    let max_slots =
        usize::from(entry.map_or(0, |e| e.max_module_slots)).min(unit.modular_slots.len());
    // Modular units reserve slot management for the economy loop. Only installed blink
    // modules can be activated tactically.
    if max_slots > 0
        && !unit.modular_slots[..max_slots]
            .iter()
            .any(|s| s.kind == ModularSlotKind::Blink)
    {
        return None;
    }
    proto.abilities.iter().find_map(|&id| {
        if ability_cooldowns
            .get(&(unit.id, id))
            .is_some_and(|&ready| ready > now)
        {
            return None;
        }
        let action = match registry.ability(id)?.effect_kind() {
            rw_types::AbilityEffect::Blink => TacticalAbility::Blink,
            _ if max_slots > 0 => return None,
            rw_types::AbilityEffect::DeployToggle => TacticalAbility::Deploy,
            rw_types::AbilityEffect::AreaHeal => TacticalAbility::Heal,
            rw_types::AbilityEffect::Afterburner => TacticalAbility::Afterburner,
            rw_types::AbilityEffect::Emp
            | rw_types::AbilityEffect::EmpOvercharge
            | rw_types::AbilityEffect::ShieldBoost
            | rw_types::AbilityEffect::BugBeeExplode
            | rw_types::AbilityEffect::SpawnPods => TacticalAbility::Other,
            _ => return None,
        };
        Some((unit.id, id, action))
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "summarizes a spatially clustered combat squad with domain, defense flag, power, weapon capabilities, and ready abilities"
)]
fn summarize_squad_cluster(
    squad_id: SquadId,
    domain: MoveDomain,
    is_home_defense: bool,
    members: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    registry: &BakedRegistry,
    world: Option<&SimWorld>,
    ability_cooldowns: &BTreeMap<(UnitId, AbilityId), Tick>,
    now: Tick,
) -> TacticalSquad {
    let mut sum_x = 0_i64;
    let mut sum_y = 0_i64;
    let mut sum_hp_pct = 0_u64;
    let mut can_target_air = false;
    let mut can_target_ground = false;
    let mut can_target_naval = false;
    let mut can_target_submerged = false;
    let mut ability_units = Vec::new();

    for &m in members {
        sum_x = sum_x.saturating_add(i64::from(m.pos.x.to_raw()));
        sum_y = sum_y.saturating_add(i64::from(m.pos.y.to_raw()));
        let entry = catalog.get(m.unit_type);
        if let Some(entry) = entry {
            can_target_air |= entry.can_target_air;
            can_target_ground |= entry.can_target_ground;
            can_target_naval |= entry.can_target_naval;
            can_target_submerged |= entry.can_target_submerged;
            if entry.max_module_slots > 0 {
                // AIQ006/SA050: Derive modular turret target domains from completed mounted slots
                // and registry `module_weapon_ids` rather than hardcoded slot-kind tables.
                let max_slots = usize::from(entry.max_module_slots).min(6);
                let live = world.and_then(|w| w.unit(m.id));
                let module_weapons = registry
                    .unit(m.unit_type)
                    .map(|p| &p.traits.module_weapon_ids);
                for (slot_idx, slot) in m.modular_slots[..max_slots].iter().enumerate() {
                    if live.is_some_and(|u| !u.modular_slot_work[slot_idx].completed) {
                        continue;
                    }
                    if let Some(wp) = module_weapons
                        .and_then(|map| map.get(&slot.kind))
                        .and_then(|&wid| registry.weapon(wid))
                    {
                        if rw_sim::WeaponSimProfile::derive_from_proto(wp).hits_submerged {
                            can_target_submerged = true;
                        }
                        for d in &wp.can_target_domains {
                            match d {
                                MoveDomain::Air => can_target_air = true,
                                MoveDomain::Naval => can_target_naval = true,
                                MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious => {
                                    can_target_ground = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let pct = if m.max_hp > 0 {
            u64::try_from(m.hp.max(0)).unwrap_or(0).saturating_mul(100)
                / u64::try_from(m.max_hp).unwrap_or(1)
        } else {
            100
        };
        sum_hp_pct = sum_hp_pct.saturating_add(pct.min(100));
        if let Some(ab) =
            select_tactical_ability_for_unit(m, entry, registry, ability_cooldowns, now)
        {
            ability_units.push(ab);
        }
    }

    let member_len_signed = i64::try_from(members.len()).unwrap_or(1).max(1);
    let member_len_unsigned = u64::try_from(members.len()).unwrap_or(1).max(1);
    let centroid = Vec2Fx::new(
        Fixed::from_raw(i32::try_from(sum_x / member_len_signed).unwrap_or(0)),
        Fixed::from_raw(i32::try_from(sum_y / member_len_signed).unwrap_or(0)),
    );
    let avg_health_pct = u8::try_from((sum_hp_pct / member_len_unsigned).min(100)).unwrap_or(100);

    TacticalSquad {
        squad_id,
        domain,
        is_home_defense,
        stock_launched: None,
        units: members.iter().map(|m| m.id).collect(),
        centroid,
        avg_health_pct,
        can_target_air,
        can_target_ground,
        can_target_naval,
        can_target_submerged,
        ability_units,
    }
}

/// Clusters friendly combat units spatially per domain (preventing broken map-wide centroids!) and
/// separates a dedicated **Home Defense Reserve** squad (up to RW `defense_squad_size`: `8` normal
/// vs `10` Impossible) whenever the base is under active threat.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "splits dedicated home defense reserve from spatial per-domain assault clusters with multi-ability collection"
)]
fn build_tactical_squads(
    friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    registry: &BakedRegistry,
    world: Option<&SimWorld>,
    excluded_units: &[UnitId],
    ability_cooldowns: &BTreeMap<(UnitId, AbilityId), Tick>,
    now: Tick,
    tile_size: Fixed,
    base_anchor: TilePos,
    base_world: Vec2Fx,
    map_width: u16,
    map_height: u16,
    home_under_threat: bool,
    defense_squad_cap: usize,
    stock: Option<&StockPlanner>,
) -> Vec<TacticalSquad> {
    const MAX_CLUSTERS_PER_DOMAIN: usize = 3;
    const MAX_TOTAL_SQUADS: usize = 8;

    let mut eligible: Vec<&UnitSnapshot> = Vec::new();
    for &unit in friendly {
        if unit.is_structure || excluded_units.contains(&unit.id) {
            continue;
        }
        // P2AH-053: Filter by `e.is_combat_capable()` so unarmed utility units aren't counted
        // into combat squads and wave totals.
        if catalog
            .get(unit.unit_type)
            .is_some_and(|e| e.is_builder || e.is_pure_transport() || !e.is_combat_capable())
        {
            continue;
        }
        eligible.push(unit);
    }

    if let Some(planner) = stock {
        let mut cohorts = BTreeMap::new();
        for u in eligible {
            let (group, launched) = planner.membership(u.id);
            let reserve = planner
                .defenders
                .iter()
                .position(|&id| id == u.id)
                .map_or(0, |index| index / defense_squad_cap.max(1));
            cohorts
                .entry((group, reserve, launched, u.move_domain))
                .or_insert_with(Vec::new)
                .push(u);
        }
        return cohorts
            .into_iter()
            .enumerate()
            .map(|(i, ((group, _, launched, domain), members))| {
                let mut squad = summarize_squad_cluster(
                    SquadId(u32::try_from(i + 1).unwrap_or(u32::MAX)),
                    domain,
                    group == 0,
                    &members,
                    catalog,
                    registry,
                    world,
                    ability_cooldowns,
                    now,
                );
                squad.stock_launched = Some(launched);
                squad
            })
            .collect();
    }

    let mut squads = Vec::new();
    let mut next_sq = 1_u32;
    let mut assigned_ids: Vec<UnitId> = Vec::new();

    // 1. Dedicated Home Defense Reserve squad(s) when base is threatened:
    //    pull up to `defense_squad_cap` (8 normal / 10 Impossible) units within 30 tiles of base
    //    so distant offensive waves aren't yanked away or averaged into a broken midpoint centroid!
    if home_under_threat && defense_squad_cap > 0 {
        let def_pull_radius = Fixed::from_int(30).saturating_mul(tile_size);
        let mut near_home: Vec<&UnitSnapshot> = eligible
            .iter()
            .copied()
            .filter(|u| u.pos.distance(base_world) <= def_pull_radius)
            .collect();
        near_home.sort_by_key(|u| (dist_sq_i128(u.pos, base_world), u.id.index));
        near_home.truncate(defense_squad_cap);
        let mut def_by_domain: BTreeMap<MoveDomain, Vec<&UnitSnapshot>> = BTreeMap::new();
        for u in near_home {
            assigned_ids.push(u.id);
            def_by_domain.entry(u.move_domain).or_default().push(u);
        }
        for (domain, members) in def_by_domain {
            if members.is_empty() || squads.len() >= MAX_TOTAL_SQUADS {
                continue;
            }
            squads.push(summarize_squad_cluster(
                SquadId(next_sq),
                domain,
                true,
                &members,
                catalog,
                registry,
                world,
                ability_cooldowns,
                now,
            ));
            next_sq = next_sq.saturating_add(1);
        }
    }

    // 2. Spatial clustering for remaining assault / field combat units (radius `22` tiles).
    // P2AH-016: Reserve at least 1 squad slot for EVERY active non-empty `MoveDomain` BEFORE
    // allocating secondary clusters so Hover/Amphibious/Air domains are NEVER silently dropped
    // when `MAX_TOTAL_SQUADS = 8` fills!
    let cluster_radius = Fixed::from_int(22).saturating_mul(tile_size);
    let mut by_domain: BTreeMap<MoveDomain, Vec<&UnitSnapshot>> = BTreeMap::new();
    for &u in &eligible {
        if !assigned_ids.contains(&u.id) {
            by_domain.entry(u.move_domain).or_default().push(u);
        }
    }

    let (fwd_x, fwd_y) = symmetric_forward_dir_to_map_center(base_anchor, map_width, map_height);
    let active_domains = by_domain.values().filter(|m| !m.is_empty()).count();
    let mut remaining_domains = active_domains;
    for (domain, mut members) in by_domain {
        if members.is_empty() {
            continue;
        }
        remaining_domains = remaining_domains.saturating_sub(1);
        // Reserve 1 squad slot for each remaining active domain; allow extra clusters only from
        // surplus slots above `remaining_domains`, and always allow at least 1 squad for this domain.
        let free_slots = MAX_TOTAL_SQUADS.saturating_sub(squads.len());
        let domain_budget = if free_slots == 0 {
            1
        } else {
            free_slots
                .saturating_sub(remaining_domains)
                .clamp(1, MAX_CLUSTERS_PER_DOMAIN)
        };
        // Sort in the team's local base-relative forward/lateral frame so 180-degree mirrored
        // armies seed identical clusters and select identical scouts on both land and water maps.
        members.sort_by_key(|u| {
            let rx = i64::from(u.pos.x.to_raw()) - i64::from(base_world.x.to_raw());
            let ry = i64::from(u.pos.y.to_raw()) - i64::from(base_world.y.to_raw());
            let dx = i64::from(fwd_x);
            let dy = i64::from(fwd_y);
            let forward = rx.saturating_mul(dx).saturating_add(ry.saturating_mul(dy));
            let lateral = dx.saturating_mul(ry).saturating_sub(dy.saturating_mul(rx));
            (
                dist_sq_i128(u.pos, base_world),
                forward,
                lateral,
                u.id.index,
            )
        });
        let mut clusters: Vec<(Vec2Fx, Vec<&UnitSnapshot>)> = Vec::new();
        for u in members {
            let mut matched_idx = None;
            let mut best_d2 = u128::MAX;
            for (ci, (seed_pos, _)) in clusters.iter().enumerate() {
                if u.pos.distance(*seed_pos) <= cluster_radius {
                    let d2 = dist_sq_i128(u.pos, *seed_pos);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        matched_idx = Some(ci);
                    }
                }
            }
            if let Some(ci) = matched_idx {
                clusters[ci].1.push(u);
            } else if clusters.len() < domain_budget {
                clusters.push((u.pos, vec![u]));
            } else if let Some((_, nearest)) = clusters
                .iter_mut()
                .min_by_key(|(seed_pos, _)| dist_sq_i128(u.pos, *seed_pos))
            {
                nearest.push(u);
            }
        }
        for (_, cluster_members) in clusters {
            if cluster_members.is_empty() {
                continue;
            }
            squads.push(summarize_squad_cluster(
                SquadId(next_sq),
                domain,
                false,
                &cluster_members,
                catalog,
                registry,
                world,
                ability_cooldowns,
                now,
            ));
            next_sq = next_sq.saturating_add(1);
        }
    }

    squads
}

fn dist_sq_i128(a: Vec2Fx, b: Vec2Fx) -> u128 {
    let dx = (i128::from(a.x.to_raw()) - i128::from(b.x.to_raw())).unsigned_abs();
    let dy = (i128::from(a.y.to_raw()) - i128::from(b.y.to_raw())).unsigned_abs();
    dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
}

fn nearest_visible_enemy<'a>(
    enemies: &[&'a UnitSnapshot],
    origin: Vec2Fx,
) -> Option<&'a UnitSnapshot> {
    enemies
        .iter()
        .copied()
        .min_by_key(|e| (dist_sq_i128(e.pos, origin), !e.is_structure, e.id))
}

/// Minimum clearance (`18.0` tiles, strictly outside the `16`-tile nuclear blast radius) from
/// ANY friendly or allied structure before a strategic nuke detonation point is permitted.
const NUKE_FRIENDLY_SAFETY_RADIUS_TILES: i16 = 18;

fn is_nuke_target_safe_from_friendly_fire(
    target: Vec2Fx,
    all_friendly: &[&UnitSnapshot],
    enemies: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    tile_size: Fixed,
    extra_enemy_value: u64,
) -> bool {
    let safe_radius = Fixed::from_int(NUKE_FRIENDLY_SAFETY_RADIUS_TILES).saturating_mul(tile_size);

    // 1. NEVER detonate within 18.0 tiles of ANY friendly or allied Command Center / structure!
    if all_friendly
        .iter()
        .any(|u| u.is_structure && u.pos.distance(target) < safe_radius)
    {
        return false;
    }

    // 2. NEVER sacrifice a higher-value friendly mobile army cluster inside the blast radius!
    let mut friendly_army_value: u64 = 0;
    for u in all_friendly {
        if !u.is_structure && u.pos.distance(target) < safe_radius {
            let cost = catalog.get(u.unit_type).map_or(100_u64, |e| {
                u64::try_from(e.cost_credits.max(100)).unwrap_or(100)
            });
            friendly_army_value = friendly_army_value.saturating_add(cost);
        }
    }
    if friendly_army_value == 0 {
        return true;
    }
    let mut enemy_blast_value: u64 = extra_enemy_value;
    for e in enemies {
        if e.pos.distance(target) < safe_radius {
            let cost = catalog.get(e.unit_type).map_or(100_u64, |ce| {
                u64::try_from(ce.cost_credits.max(100)).unwrap_or(100)
            });
            enemy_blast_value = enemy_blast_value.saturating_add(cost);
        }
    }
    friendly_army_value < enemy_blast_value
}

#[expect(
    clippy::cast_precision_loss,
    reason = "matches SimWorld binary32 pixel coordinate projection"
)]
fn fixed_to_px_f32(v: Fixed) -> f32 {
    (v.to_raw() as f32 / Fixed::SCALE as f32) * 20.0_f32
}

/// Checks inclusive squared binary32 pixel launch bounds `[min_range_px, max_range_px]`,
/// matching `SimWorld::can_launch_nuke_at` bit-for-bit on unclamped world coordinates.
fn nuke_target_in_launch_bounds(
    silo_pos: Vec2Fx,
    target_pos: Vec2Fx,
    min_range_px: f32,
    max_range_px: Option<f32>,
) -> bool {
    let dx = fixed_to_px_f32(silo_pos.x) - fixed_to_px_f32(target_pos.x);
    let dy = fixed_to_px_f32(silo_pos.y) - fixed_to_px_f32(target_pos.y);
    let dist_sq = dx * dx + dy * dy;
    if dist_sq < min_range_px * min_range_px {
        return false;
    }
    if let Some(max_px) = max_range_px
        && dist_sq > max_px * max_px
    {
        return false;
    }
    true
}

/// Deterministic spatial-grid nuke target index (`P4AH-003`) built once per tactics tick across
/// all ready silos to eliminate `O(S × E × (F + E))` scans while preserving exact friendly-fire
/// safety and exact `(total_val, count)` on the selected strike point.
struct NukeClusterIndex {
    blast_r: Fixed,
    safe_radius: Fixed,
    cell_raw: i64,
    friendly_struct_grid: BTreeMap<(i32, i32), Vec<Vec2Fx>>,
    struct_danger_cells: BTreeSet<(i32, i32)>,
    friendly_mobile_grid: BTreeMap<(i32, i32), Vec<(Vec2Fx, u64)>>,
    mobile_danger_cells: BTreeSet<(i32, i32)>,
    enemy_grid: BTreeMap<(i32, i32), Vec<(Vec2Fx, u64)>>,
    /// Candidates pre-sorted descending by `(cluster_score, dist_sq(base), Reverse(id))`.
    /// `needs_exact_ff_verify` is `true` only on the large-scale bucketed path near friendly units.
    scored_candidates: Vec<(Vec2Fx, bool)>,
}

impl NukeClusterIndex {
    fn cell_of(pos: Vec2Fx, cell_raw: i64) -> (i32, i32) {
        let cx = i32::try_from(i64::from(pos.x.to_raw()).div_euclid(cell_raw)).unwrap_or(0);
        let cy = i32::try_from(i64::from(pos.y.to_raw()).div_euclid(cell_raw)).unwrap_or(0);
        (cx, cy)
    }

    fn unit_cost(catalog: &RegistryCatalog, unit_type: UnitTypeId, default_cost: u64) -> u64 {
        catalog.get(unit_type).map_or(default_cost, |e| {
            u64::try_from(e.cost_credits.max(100)).unwrap_or(100)
        })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "builds deterministic 10-tile spatial grids and scores/sorts nuke candidates once across all ready silos"
    )]
    fn build(
        enemies: &[&UnitSnapshot],
        all_friendly: &[&UnitSnapshot],
        catalog: &RegistryCatalog,
        base_world: Vec2Fx,
        tile_size: Fixed,
    ) -> Self {
        let blast_r = Fixed::from_int(10).saturating_mul(tile_size);
        let safe_radius =
            Fixed::from_int(NUKE_FRIENDLY_SAFETY_RADIUS_TILES).saturating_mul(tile_size);
        let cell_raw = i64::from(blast_r.to_raw()).max(1);

        let mut friendly_struct_grid: BTreeMap<(i32, i32), Vec<Vec2Fx>> = BTreeMap::new();
        let mut struct_danger_cells: BTreeSet<(i32, i32)> = BTreeSet::new();
        let mut friendly_mobile_grid: BTreeMap<(i32, i32), Vec<(Vec2Fx, u64)>> = BTreeMap::new();
        let mut mobile_danger_cells: BTreeSet<(i32, i32)> = BTreeSet::new();

        for &u in all_friendly {
            let cell = Self::cell_of(u.pos, cell_raw);
            if u.is_structure {
                friendly_struct_grid.entry(cell).or_default().push(u.pos);
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        struct_danger_cells.insert((cell.0 + dx, cell.1 + dy));
                    }
                }
            } else {
                let cost = Self::unit_cost(catalog, u.unit_type, 100);
                friendly_mobile_grid
                    .entry(cell)
                    .or_default()
                    .push((u.pos, cost));
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        mobile_danger_cells.insert((cell.0 + dx, cell.1 + dy));
                    }
                }
            }
        }

        let mut enemy_grid: BTreeMap<(i32, i32), Vec<(Vec2Fx, u64)>> = BTreeMap::new();
        let mut enemy_score_grid: BTreeMap<(i32, i32), Vec<(Vec2Fx, u32)>> = BTreeMap::new();
        for &e in enemies {
            let cell = Self::cell_of(e.pos, cell_raw);
            let cost = Self::unit_cost(catalog, e.unit_type, 150);
            enemy_grid.entry(cell).or_default().push((e.pos, cost));
            enemy_score_grid
                .entry(cell)
                .or_default()
                .push((e.pos, if e.is_structure { 3 } else { 1 }));
        }

        let mut index = Self {
            blast_r,
            safe_radius,
            cell_raw,
            friendly_struct_grid,
            struct_danger_cells,
            friendly_mobile_grid,
            mobile_danger_cells,
            enemy_grid,
            scored_candidates: Vec::new(),
        };

        if enemies.is_empty() {
            return index;
        }

        // Exact per-enemy path for normal-sized battles (`<= 64` units per side): guarantees
        // bit-for-bit identical target selection while still using the 10-tile spatial grid.
        let use_bucketed = enemies.len() > 64 || all_friendly.len() > 64;
        if !use_bucketed {
            let mut ranked: Vec<(u32, u128, std::cmp::Reverse<UnitId>, Vec2Fx)> = Vec::new();
            for &cand in enemies {
                if !index.is_safe_exact(cand.pos) {
                    continue;
                }
                let cell = Self::cell_of(cand.pos, cell_raw);
                let mut cluster_score: u32 = 0;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(list) = enemy_score_grid.get(&(cell.0 + dx, cell.1 + dy)) {
                            for &(pos, weight) in list {
                                if pos.distance(cand.pos) <= blast_r {
                                    cluster_score = cluster_score.saturating_add(weight);
                                }
                            }
                        }
                    }
                }
                ranked.push((
                    cluster_score,
                    dist_sq_i128(cand.pos, base_world),
                    std::cmp::Reverse(cand.id),
                    cand.pos,
                ));
            }
            ranked.sort_unstable_by_key(|a| std::cmp::Reverse((a.0, a.1, a.2)));
            index.scored_candidates = ranked
                .into_iter()
                .map(|(_, _, _, pos)| (pos, false))
                .collect();
            return index;
        }

        // High-scale `O(F + E)` bucketed path for large 5k-unit engagements: aggregate enemy
        // scores & values into 2x2-tile buckets and deduplicate structure-safe candidates to at
        // most 1 representative per 4x4-tile bucket before ranking.
        let bucket2_raw = i64::from(Fixed::from_int(2).saturating_mul(tile_size).to_raw()).max(1);
        let bucket4_raw = i64::from(Fixed::from_int(4).saturating_mul(tile_size).to_raw()).max(1);
        let mut enemy_rows: BTreeMap<i32, BTreeMap<i32, (Vec2Fx, u32, u64)>> = BTreeMap::new();
        for &e in enemies {
            let (bx, by) = Self::cell_of(e.pos, bucket2_raw);
            let w: u32 = if e.is_structure { 3 } else { 1 };
            let cost = Self::unit_cost(catalog, e.unit_type, 100);
            enemy_rows
                .entry(by)
                .or_default()
                .entry(bx)
                .and_modify(|(_, sw, cv)| {
                    *sw = sw.saturating_add(w);
                    *cv = cv.saturating_add(cost);
                })
                .or_insert((e.pos, w, cost));
        }
        let enemy_row_vecs: BTreeMap<i32, Vec<(i32, Vec2Fx, u32, u64)>> = enemy_rows
            .into_iter()
            .map(|(by, cols)| {
                let row = cols
                    .into_iter()
                    .map(|(bx, (pos, sw, cv))| (bx, pos, sw, cv))
                    .collect();
                (by, row)
            })
            .collect();

        let mut friendly_rows: BTreeMap<i32, BTreeMap<i32, (Vec2Fx, u64)>> = BTreeMap::new();
        for &u in all_friendly {
            if u.is_structure {
                continue;
            }
            let (bx, by) = Self::cell_of(u.pos, bucket2_raw);
            let cost = Self::unit_cost(catalog, u.unit_type, 100);
            friendly_rows
                .entry(by)
                .or_default()
                .entry(bx)
                .and_modify(|(_, cv)| *cv = cv.saturating_add(cost))
                .or_insert((u.pos, cost));
        }
        let friendly_row_vecs: BTreeMap<i32, Vec<(i32, Vec2Fx, u64)>> = friendly_rows
            .into_iter()
            .map(|(by, cols)| {
                let row = cols
                    .into_iter()
                    .map(|(bx, (pos, cv))| (bx, pos, cv))
                    .collect();
                (by, row)
            })
            .collect();

        let mut dedup_candidates: BTreeMap<(i32, i32), &UnitSnapshot> = BTreeMap::new();
        for &cand in enemies {
            if !index.is_safe_from_friendly_structures(cand.pos) {
                continue;
            }
            let key = Self::cell_of(cand.pos, bucket4_raw);
            let cand_rank = (
                cand.is_structure,
                dist_sq_i128(cand.pos, base_world),
                std::cmp::Reverse(cand.id),
            );
            dedup_candidates
                .entry(key)
                .and_modify(|prev| {
                    let prev_rank = (
                        prev.is_structure,
                        dist_sq_i128(prev.pos, base_world),
                        std::cmp::Reverse(prev.id),
                    );
                    if cand_rank > prev_rank {
                        *prev = cand;
                    }
                })
                .or_insert(cand);
        }

        let mut ranked: Vec<(u32, u128, std::cmp::Reverse<UnitId>, Vec2Fx, bool)> =
            Vec::with_capacity(dedup_candidates.len());
        for cand in dedup_candidates.into_values() {
            let (bx, by) = Self::cell_of(cand.pos, bucket2_raw);
            let near_friendly = index
                .mobile_danger_cells
                .contains(&Self::cell_of(cand.pos, cell_raw));
            if near_friendly {
                let mut f_val = 0_u64;
                for (_, row) in friendly_row_vecs.range((by - 10)..=(by + 10)) {
                    let start = row.partition_point(|&(x, _, _)| x < bx - 10);
                    for &(x, pos, cv) in &row[start..] {
                        if x > bx + 10 {
                            break;
                        }
                        if pos.distance(cand.pos) < safe_radius {
                            f_val = f_val.saturating_add(cv);
                        }
                    }
                }
                if f_val > 0 {
                    let mut e_val = 0_u64;
                    for (_, row) in enemy_row_vecs.range((by - 10)..=(by + 10)) {
                        let start = row.partition_point(|&(x, _, _, _)| x < bx - 10);
                        for &(x, pos, _, cv) in &row[start..] {
                            if x > bx + 10 {
                                break;
                            }
                            if pos.distance(cand.pos) < safe_radius {
                                e_val = e_val.saturating_add(cv);
                            }
                        }
                    }
                    if f_val >= e_val {
                        continue;
                    }
                }
            }

            let mut cluster_score: u32 = 0;
            for (_, row) in enemy_row_vecs.range((by - 6)..=(by + 6)) {
                let start = row.partition_point(|&(x, _, _, _)| x < bx - 6);
                for &(x, pos, sw, _) in &row[start..] {
                    if x > bx + 6 {
                        break;
                    }
                    if pos.distance(cand.pos) <= blast_r {
                        cluster_score = cluster_score.saturating_add(sw);
                    }
                }
            }
            ranked.push((
                cluster_score,
                dist_sq_i128(cand.pos, base_world),
                std::cmp::Reverse(cand.id),
                cand.pos,
                near_friendly,
            ));
        }

        ranked.sort_unstable_by_key(|a| std::cmp::Reverse((a.0, a.1, a.2)));
        index.scored_candidates = ranked
            .into_iter()
            .map(|(_, _, _, pos, needs_verify)| (pos, needs_verify))
            .collect();
        index
    }

    fn is_safe_from_friendly_structures(&self, target: Vec2Fx) -> bool {
        let cell = Self::cell_of(target, self.cell_raw);
        if !self.struct_danger_cells.contains(&cell) {
            return true;
        }
        for dy in -2..=2 {
            for dx in -2..=2 {
                if let Some(list) = self.friendly_struct_grid.get(&(cell.0 + dx, cell.1 + dy))
                    && list
                        .iter()
                        .any(|&pos| pos.distance(target) < self.safe_radius)
                {
                    return false;
                }
            }
        }
        true
    }

    fn is_safe_exact(&self, target: Vec2Fx) -> bool {
        if !self.is_safe_from_friendly_structures(target) {
            return false;
        }
        let cell = Self::cell_of(target, self.cell_raw);
        if !self.mobile_danger_cells.contains(&cell) {
            return true;
        }
        let mut friendly_army_value = 0_u64;
        for dy in -2..=2 {
            for dx in -2..=2 {
                if let Some(list) = self.friendly_mobile_grid.get(&(cell.0 + dx, cell.1 + dy)) {
                    for &(pos, cost) in list {
                        if pos.distance(target) < self.safe_radius {
                            friendly_army_value = friendly_army_value.saturating_add(cost);
                        }
                    }
                }
            }
        }
        if friendly_army_value == 0 {
            return true;
        }
        let mut enemy_blast_value = 0_u64;
        for dy in -2..=2 {
            for dx in -2..=2 {
                if let Some(list) = self.enemy_grid.get(&(cell.0 + dx, cell.1 + dy)) {
                    for &(pos, cost) in list {
                        if pos.distance(target) < self.safe_radius {
                            enemy_blast_value = enemy_blast_value.saturating_add(cost);
                        }
                    }
                }
            }
        }
        friendly_army_value < enemy_blast_value
    }

    fn select_for_silo(
        &self,
        silo_pos: Vec2Fx,
        min_range_px: f32,
        max_range_px: Option<f32>,
    ) -> Option<(Vec2Fx, u64, usize)> {
        for &(pos, needs_verify) in &self.scored_candidates {
            if !nuke_target_in_launch_bounds(silo_pos, pos, min_range_px, max_range_px) {
                continue;
            }
            if needs_verify && !self.is_safe_exact(pos) {
                continue;
            }
            let cell = Self::cell_of(pos, self.cell_raw);
            let mut total_val = 0_u64;
            let mut count = 0_usize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(list) = self.enemy_grid.get(&(cell.0 + dx, cell.1 + dy)) {
                        for &(epos, cost) in list {
                            if epos.distance(pos) <= self.blast_r {
                                total_val = total_val.saturating_add(cost);
                                count = count.saturating_add(1);
                            }
                        }
                    }
                }
            }
            return Some((pos, total_val, count));
        }
        None
    }
}

#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "single-silo wrapper retained for unit/regression tests"
    )
)]
#[expect(
    clippy::too_many_arguments,
    reason = "passes launch bounds, snapshot slices, and tile scale cleanly"
)]
fn select_best_nuke_cluster(
    enemies: &[&UnitSnapshot],
    all_friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    base_world: Vec2Fx,
    silo_pos: Vec2Fx,
    min_range_px: f32,
    max_range_px: Option<f32>,
    tile_size: Fixed,
) -> Option<(Vec2Fx, u64, usize)> {
    NukeClusterIndex::build(enemies, all_friendly, catalog, base_world, tile_size).select_for_silo(
        silo_pos,
        min_range_px,
        max_range_px,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors select_best_nuke_cluster across remembered structure contacts without allocating"
)]
fn select_best_remembered_nuke_target(
    remembered: &[RememberedContact],
    visible_enemies: &[&UnitSnapshot],
    all_friendly: &[&UnitSnapshot],
    catalog: &RegistryCatalog,
    base_world: Vec2Fx,
    silo_pos: Vec2Fx,
    min_range_px: f32,
    max_range_px: Option<f32>,
    tile_size: Fixed,
) -> Option<(Vec2Fx, u64, usize)> {
    let blast_r = Fixed::from_int(10).saturating_mul(tile_size);
    remembered
        .iter()
        .filter(|c| {
            c.is_structure
                && nuke_target_in_launch_bounds(silo_pos, c.pos, min_range_px, max_range_px)
                && is_nuke_target_safe_from_friendly_fire(
                    c.pos,
                    all_friendly,
                    visible_enemies,
                    catalog,
                    tile_size,
                    u64::from(c.cost_credits),
                )
        })
        .map(|c| {
            let mut val = 0_u64;
            let mut cnt = 0_usize;
            for other in remembered {
                if other.pos.distance(c.pos) <= blast_r {
                    val = val.saturating_add(u64::from(other.cost_credits));
                    cnt = cnt.saturating_add(1);
                }
            }
            (c, val.max(u64::from(c.cost_credits)), cnt.max(1))
        })
        .max_by_key(|&(c, val, cnt)| {
            (
                val,
                cnt,
                dist_sq_i128(c.pos, base_world),
                std::cmp::Reverse(c.unit_id),
            )
        })
        .map(|(c, val, cnt)| (c.pos, val, cnt))
}

fn filter_engageable_enemies<'a>(
    enemies: &[&'a UnitSnapshot],
    squad: &TacticalSquad,
) -> Vec<&'a UnitSnapshot> {
    let has_domain_info = squad.can_target_air || squad.can_target_ground || squad.can_target_naval;
    if !has_domain_info {
        return enemies.to_vec();
    }
    // P2AH-022: Exclude submerged enemies (`e.is_submerged`) unless the squad has anti-sub weapons!
    enemies
        .iter()
        .copied()
        .filter(|e| {
            if e.is_submerged && !squad.can_target_submerged {
                return false;
            }
            match e.move_domain {
                MoveDomain::Air => squad.can_target_air,
                MoveDomain::Naval => squad.can_target_naval,
                MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious => {
                    squad.can_target_ground
                }
            }
        })
        .collect()
}

/// Returns engageable enemies sorted in the exact descending priority order of
/// [`select_priority_target_for_squad`] so naval cohorts can stop on the first enemy with a
/// reachable coastal firing point (`P4AH-003`).
fn rank_priority_targets_for_squad<'a>(
    enemies: &[&'a UnitSnapshot],
    squad: &TacticalSquad,
    priority: TargetPriority,
) -> Vec<&'a UnitSnapshot> {
    let mut engageable = filter_engageable_enemies(enemies, squad);
    let centroid = squad.centroid;
    match priority {
        TargetPriority::LowestHealth => {
            engageable.sort_by_key(|e| (e.hp, dist_sq_i128(e.pos, centroid), e.id));
        }
        TargetPriority::AntiAir => {
            engageable.sort_by_key(|e| {
                (
                    u8::from(e.move_domain != MoveDomain::Air),
                    dist_sq_i128(e.pos, centroid),
                    e.id,
                )
            });
        }
        TargetPriority::Structure => {
            engageable.sort_by_key(|e| {
                (
                    u8::from(!e.is_structure),
                    dist_sq_i128(e.pos, centroid),
                    e.id,
                )
            });
        }
        TargetPriority::Experimental
        | TargetPriority::AntiArmor
        | TargetPriority::HighestThreat => {
            engageable.sort_by_key(|e| {
                (
                    std::cmp::Reverse(e.max_hp),
                    dist_sq_i128(e.pos, centroid),
                    e.id,
                )
            });
        }
        TargetPriority::Nearest => {
            engageable.sort_by_key(|e| (dist_sq_i128(e.pos, centroid), e.id));
        }
    }
    engageable
}

fn select_priority_target_for_squad<'a>(
    enemies: &[&'a UnitSnapshot],
    squad: &TacticalSquad,
    priority: TargetPriority,
) -> Option<&'a UnitSnapshot> {
    let engageable = filter_engageable_enemies(enemies, squad);
    if engageable.is_empty() {
        return None;
    }
    select_priority_target(&engageable, squad.centroid, priority)
}

fn select_priority_target<'a>(
    enemies: &[&'a UnitSnapshot],
    centroid: Vec2Fx,
    priority: TargetPriority,
) -> Option<&'a UnitSnapshot> {
    match priority {
        TargetPriority::LowestHealth => enemies
            .iter()
            .copied()
            .min_by_key(|e| (e.hp, dist_sq_i128(e.pos, centroid), e.id)),
        TargetPriority::AntiAir => enemies
            .iter()
            .copied()
            .filter(|e| e.move_domain == MoveDomain::Air)
            .min_by_key(|e| (dist_sq_i128(e.pos, centroid), e.id))
            .or_else(|| nearest_visible_enemy(enemies, centroid)),
        TargetPriority::Structure => enemies
            .iter()
            .copied()
            .filter(|e| e.is_structure)
            .min_by_key(|e| (dist_sq_i128(e.pos, centroid), e.id))
            .or_else(|| nearest_visible_enemy(enemies, centroid)),
        TargetPriority::Experimental
        | TargetPriority::AntiArmor
        | TargetPriority::HighestThreat => enemies.iter().copied().max_by_key(|e| {
            (
                e.max_hp,
                std::cmp::Reverse(dist_sq_i128(e.pos, centroid)),
                std::cmp::Reverse(e.id),
            )
        }),
        TargetPriority::Nearest => nearest_visible_enemy(enemies, centroid),
    }
}

#[cfg(test)]
mod regressions;
