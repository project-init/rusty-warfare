//! Owner-only planning data. Spend a reservation once per batch and read accepted
//! cooldowns from the simulation on the next observation.

use super::{
    MapData, ModularSlotKind, MoveDomain, SimWorld, Tick, TilePos, UnitId, UnitSnapshot, Vec2Fx,
    WorldRenderSnapshot,
};
use rw_types::{AbilityEffect, AbilityProto, TerrainKind};

pub(super) struct CastPlan<'a> {
    pub world: Option<&'a SimWorld>,
    pub available: i32,
    /// Dynamic credit reserve floor (e.g. `tech_reserve`) rather than a hardcoded `$16,000`
    /// constant (`P2AH-020`), so `$150–$250` tactical abilities work at normal treasuries.
    pub reserve_floor: i32,
    pub now: Tick,
    pub requests: &'a mut Vec<(UnitId, Tick)>,
}

impl CastPlan<'_> {
    pub fn reserve(
        &mut self,
        unit: &UnitSnapshot,
        ab: &AbilityProto,
        point: Option<Vec2Fx>,
    ) -> bool {
        let cost = ab.energy_cost.max(0);
        if unit.build_progress_pct < 100
            || self.requests.iter().any(|&(id, _)| id == unit.id)
            || (cost > 0 && self.available.saturating_sub(cost) < self.reserve_floor)
            || (ab.requires_target() && point.is_none())
            || (ab.effect_kind() == AbilityEffect::SpawnPods && unit.is_submerged)
        {
            return false;
        }
        if let Some(world) = self.world {
            let Some(u) = world.unit(unit.id) else {
                return false;
            };
            if u.owner != unit.owner
                || (ab.effect_kind() == AbilityEffect::SpawnPods && u.submerge_target)
                // P2AH-020: Guard `DeployToggle`/`Transform` against mid-transition units without
                // consulting the hidden-building obstacle grid.
                || (matches!(
                    ab.effect_kind(),
                    AbilityEffect::DeployToggle | AbilityEffect::Transform
                ) && (u.deploy_transition_ticks != 0 || u.blink_cast_ticks != 0))
                // Live deploy, transform, and pod-aim checks inspect the full obstacle grid.
                // Leave their final validation to execution to avoid revealing hidden buildings.
                || (!matches!(
                    ab.effect_kind(),
                    AbilityEffect::DeployToggle
                        | AbilityEffect::Transform
                        | AbilityEffect::SpawnPods
                ) && !world.can_activate_ability(unit.id, ab, point, false))
            {
                return false;
            }
        }
        self.available = self.available.saturating_sub(cost);
        self.requests.push((unit.id, self.now));
        true
    }
}

pub(super) fn dive_allowed(
    unit: &UnitSnapshot,
    map: Option<&MapData>,
    world: Option<&SimWorld>,
    water_bridges: Option<&[bool]>,
    snapshot: &WorldRenderSnapshot,
) -> bool {
    let tile = TilePos::from_world(unit.pos, snapshot.tile_size);
    let deep_only = unit.move_domain == MoveDomain::Naval;
    let Some(map) = map else {
        // Elevation alone cannot establish water depth or bridge connectivity.
        return false;
    };
    match map.tile_at(tile) {
        Some(TerrainKind::DeepWater) => true,
        Some(TerrainKind::ShallowWater) => !deep_only,
        Some(TerrainKind::Bridge) if !deep_only => world.map_or_else(
            || {
                if let Some(bridges) = water_bridges {
                    map.tile_index(tile)
                        .and_then(|i| bridges.get(i))
                        .copied()
                        .unwrap_or(false)
                } else {
                    let bridges =
                        rw_sim::compute_water_bridge_mask(map.width, map.height, &map.tiles);
                    map.tile_index(tile).is_some_and(|i| bridges[i])
                }
            },
            |w| w.pathing().is_water_bridge_tile(tile),
        ),
        _ => false,
    }
}

pub(super) fn blink_origins(
    unit: &UnitSnapshot,
    max_slots: u8,
    world: Option<&SimWorld>,
) -> Vec<Vec2Fx> {
    if let Some(world) = world {
        let Some(u) = world.unit(unit.id) else {
            return Vec::new();
        };
        if max_slots == 0 {
            return u.ability_origins(AbilityEffect::Blink, max_slots).collect();
        }
        // P2AH-020: Filter to completed, ready (off-cooldown, non-queued) Blink sockets so an
        // on-cooldown socket never clamps coordinates out of reach of a ready socket.
        let clock_ms = world.sim_clock_ms();
        let ready: Vec<Vec2Fx> = u
            .modular_slots
            .iter()
            .take(usize::from(max_slots))
            .enumerate()
            .filter(|&(idx, slot)| {
                slot.kind == ModularSlotKind::Blink
                    && u.modular_slot_work
                        .get(idx)
                        .is_some_and(|work| work.completed)
                    && u.modular_slot_children.get(idx).is_some_and(|child| {
                        child.queued_blink.is_none()
                            && child.cooldown_until_ms <= clock_ms
                            && child.blink_cooldown_until_ms <= clock_ms
                    })
            })
            .map(|(idx, _)| u.modular_slot_world_pos(idx))
            .collect();
        return ready;
    }
    if max_slots == 0 {
        return vec![unit.pos];
    }
    // Older render snapshots have attachment kinds and transforms but no work queue.
    let (sin, cos) = (unit.heading.sin(), unit.heading.cos());
    unit.modular_slots
        .iter()
        .take(usize::from(max_slots))
        .enumerate()
        .filter(|(_, s)| s.kind == ModularSlotKind::Blink)
        .map(|(idx, _)| {
            let offset = rw_sim::specs::modular_spider_attachment_offset(idx);
            unit.pos
                + Vec2Fx::new(
                    offset.x * cos - offset.y * sin,
                    offset.x * sin + offset.y * cos,
                )
        })
        .collect()
}
