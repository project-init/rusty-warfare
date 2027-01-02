//! Cargo admission is evaluated against the current form, including the cost of
//! passengers provisionally accepted earlier in a multi-unit order.

use std::collections::BTreeMap;

use rw_types::{BakedRegistry, CargoMovement, CargoPolicyProto, MoveDomain, UnitId};

use crate::{SimWorld, UnitState, world::IdTable};

#[derive(Debug, Default)]
pub(crate) struct Forms {
    tags: Vec<usize>,
    normal: Option<Policy>,
    submerged: Option<Policy>,
}

#[derive(Debug)]
struct Policy {
    required: Vec<usize>,
    movements: u8,
    block_air_water: bool,
    block_carriers: bool,
    capacity: Option<u16>,
    slot_cost: Option<u16>,
}

fn movement(domain: MoveDomain, climb: bool) -> CargoMovement {
    match (domain, climb) {
        (MoveDomain::Land, true) => CargoMovement::OverCliff,
        (MoveDomain::Amphibious | MoveDomain::Hover, true) => CargoMovement::OverCliffWater,
        (MoveDomain::Land, false) => CargoMovement::Land,
        (MoveDomain::Hover, false) => CargoMovement::Hover,
        (MoveDomain::Amphibious, false) => CargoMovement::Amphibious,
        (MoveDomain::Naval, _) => CargoMovement::Water,
        (MoveDomain::Air, _) => CargoMovement::Air,
    }
}

pub(crate) fn bind(registry: &BakedRegistry) -> IdTable<Forms> {
    let mut table = IdTable::new();
    let mut names = BTreeMap::new();
    let mut intern = |tags: &[String]| {
        tags.iter()
            .map(|tag| {
                let next = names.len();
                *names.entry(tag.clone()).or_insert(next)
            })
            .collect::<Vec<_>>()
    };
    for proto in &registry.units {
        let traits = &proto.traits;
        let (surface, submerged) = crate::work::cargo_policies(registry, proto);
        let tags = intern(&traits.cargo_tags);
        let mut bake = |policy: &CargoPolicyProto| Policy {
            required: intern(&policy.required_tags),
            movements: policy
                .movements
                .iter()
                .fold(0, |mask, m| mask | (1 << *m as u8)),
            block_air_water: policy
                .block_air_water
                .unwrap_or(policy.movements.is_empty()),
            block_carriers: policy.block_carriers.unwrap_or(true),
            capacity: policy.capacity,
            slot_cost: policy.slot_cost,
        };
        table.insert(
            proto.id.0,
            Forms {
                tags,
                normal: traits.cargo_policy.as_ref().or(surface).map(&mut bake),
                submerged: traits
                    .submerged_cargo_policy
                    .as_ref()
                    .or(submerged)
                    .map(bake),
            },
        );
    }
    table
}

impl SimWorld {
    fn cargo_policy(&self, u: &UnitState) -> Option<&Policy> {
        let forms = self.cargo_forms.get(u.unit_type.0)?;
        if self.submerged_form(u) {
            forms.submerged.as_ref()
        } else {
            forms.normal.as_ref()
        }
    }

    pub(crate) fn cargo_capacity(&self, u: &UnitState) -> u16 {
        self.cargo_policy(u)
            .and_then(|p| p.capacity)
            .unwrap_or_else(|| self.profile_for(u.unit_type).transport_capacity)
    }

    pub(crate) fn cargo_slot_cost(&self, u: &UnitState) -> u16 {
        self.cargo_policy(u)
            .and_then(|p| p.slot_cost)
            .unwrap_or_else(|| self.profile_for(u.unit_type).transport_slot_cost)
    }

    pub(crate) fn cargo_slot_cost_for_type(&self, unit_type: rw_types::UnitTypeId) -> u16 {
        if let Some(cost) = self
            .cargo_forms
            .get(unit_type.0)
            .and_then(|f| f.normal.as_ref())
            .and_then(|p| p.slot_cost)
        {
            return cost;
        }
        self.profile_for(unit_type).transport_slot_cost
    }

    /// Validate boarding without modifying either unit or spending a reservation.
    #[must_use]
    pub fn can_transport_unit(
        &self,
        carrier: UnitId,
        passenger: UnitId,
        ignore_team: bool,
    ) -> bool {
        self.boarding_cost(carrier, passenger, ignore_team, 0)
            .is_some()
    }

    /// Both endpoints must be roots of disjoint manifests. A descendant already
    /// has a parent and cannot be selected as the new carrier or passenger.
    #[must_use]
    pub fn boarding_cost(
        &self,
        carrier: UnitId,
        passenger: UnitId,
        ignore_team: bool,
        reserved: u16,
    ) -> Option<u16> {
        let tr = self.units.get(carrier)?;
        let p = self.units.get(passenger)?;
        // P2SC-013 / H1-04: Require identical owning player by default, allowing
        // cross-player allied boarding only when mutual shared control is enabled without opt-out.
        let owner_forbidden = if ignore_team {
            false
        } else {
            tr.team != p.team
                || (tr.owner != p.owner
                    && !(self.config.shared_control
                        && !self.is_player_share_opt_out(tr.owner)
                        && !self.is_player_share_opt_out(p.owner)))
        };
        if carrier == passenger
            || owner_forbidden
            || tr.unloading_active
            || p.is_structure
            || p.is_deployed
            || [tr, p].iter().any(|u| {
                !u.is_alive_hp()
                    || u.is_embarked()
                    || u.under_construction
                    || u.deploy_transition_ticks != 0
            })
        {
            return None;
        }
        let profile = self.profile_for(tr.unit_type);
        let capacity = self.cargo_capacity(tr);
        if capacity == 0
            || (profile.transport_requires_water
                && self.transport_form(tr) == crate::world::TransportForm::Land)
        {
            return None;
        }
        let nested = self.cargo_capacity(p) > 0;
        // SC-029: Submerged amphibious aircraft dynamically transition to Naval movement class.
        let eff_domain =
            if (p.is_submerged || p.submerge_target) && p.move_domain == MoveDomain::Air {
                MoveDomain::Naval
            } else {
                p.move_domain
            };
        if let Some(policy) = self.cargo_policy(tr) {
            let kind = movement(eff_domain, self.profile_for(p.unit_type).over_cliff);
            if (policy.block_carriers && nested)
                || (policy.block_air_water
                    && matches!(kind, CargoMovement::Air | CargoMovement::Water))
                || (policy.movements != 0 && policy.movements & (1 << kind as u8) == 0)
                || (!policy.required.is_empty()
                    && !self
                        .cargo_forms
                        .get(p.unit_type.0)
                        .is_some_and(|f| f.tags.iter().any(|tag| policy.required.contains(tag))))
            {
                return None;
            }
        } else if self.submerged_form(tr)
            || nested
            || !profile.transport_allowed_domains.contains(&eff_domain)
        {
            return None;
        }
        let cost = self.cargo_slot_cost(p);
        let used = tr
            .passengers
            .iter()
            .filter_map(|id| self.units.get(*id))
            .try_fold(reserved, |sum, u| sum.checked_add(self.cargo_slot_cost(u)))?;
        (used.checked_add(cost)? <= capacity).then_some(cost)
    }
}
