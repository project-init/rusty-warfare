//! Desktop registration metadata lost when prototypes are baked in identifier order.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use rw_sim::{SimWorld, UnitRole, UnitState};
use rw_types::UnitProto;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registration {
    unit: String,
    original_price: Option<i32>,
    #[serde(default)]
    bug: bool,
    #[serde(default)]
    biological: bool,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Catalog {
    pub experimental: BTreeSet<String>,
    builders: BTreeSet<String>,
    manual_builders: BTreeSet<String>,
    pub land_factories: BTreeSet<String>,
    pub air_factories: BTreeSet<String>,
    registrations: Vec<Registration>,
}

pub(crate) static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    toml::from_str(include_str!("stock.toml")).unwrap_or_else(|error| {
        tracing::error!("Invalid embedded unit catalog: {error}");
        Catalog::default()
    })
});

impl Catalog {
    pub fn builder(&self, world: &SimWorld, u: &UnitState, automatic: bool) -> bool {
        let Some(proto) = world.registry().unit(u.unit_type) else {
            return false;
        };
        let profile = world.unit_profile(u.unit_type);
        !u.is_structure
            && (!automatic || !self.manual_builders.contains(&proto.code_name))
            && (self.builders.contains(&proto.code_name)
                || profile.role == UnitRole::Builder
                || (profile.can_build_structures && profile.build_power > 0))
    }
}

pub(crate) fn editor_order<'a>(world: &SimWorld, units: &[&'a UnitProto]) -> Vec<&'a UnitProto> {
    let available: BTreeMap<_, _> = units
        .iter()
        .map(|&unit| (unit.code_name.as_str(), unit))
        .collect();
    let mut cards = Vec::with_capacity(units.len());
    let mut registered = BTreeSet::new();
    for entry in &CATALOG.registrations {
        let Some(&unit) = available.get(entry.unit.as_str()) else {
            continue;
        };
        let profile = world.unit_profile(unit.id);
        registered.insert(unit.id);
        let price = entry
            .original_price
            .unwrap_or_else(|| profile.declared_price());
        cards.push((
            (entry.bug, profile.is_structure, entry.biological, price),
            unit,
        ));
    }
    // Additional packs follow stock in the same identifier order used by the pack loader.
    for &unit in available.values() {
        if !registered.contains(&unit.id) {
            let profile = world.unit_profile(unit.id);
            cards.push((
                (false, profile.is_structure, false, profile.declared_price()),
                unit,
            ));
        }
    }
    cards.sort_by_key(|&(key, _)| key);
    let mut emitted = BTreeSet::new();
    cards
        .into_iter()
        .filter_map(|(_, unit)| emitted.insert(unit.id).then_some(unit))
        .collect()
}
