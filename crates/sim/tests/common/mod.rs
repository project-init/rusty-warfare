//! Production definitions for hand-built simulation scenarios.
use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

/// Shared process-wide `mods/core` [`rw_types::BakedRegistry`] (`P2SC-064`).
#[cfg(test)]
#[allow(dead_code)]
pub fn core_registry() -> &'static Arc<rw_types::BakedRegistry> {
    static CORE: OnceLock<Arc<rw_types::BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("mods/core must load cleanly")
                .registry,
        )
    })
}

#[cfg(test)]
pub fn core_ability(name: &str) -> rw_types::AbilityProto {
    core_registry().ability_by_code_name(name).unwrap().clone()
}

/// Populates authored `mods/core` traits onto synthetic `"core:<slug>"` units appended
/// to `default_cyberpunk_registry()` in unit tests, remapping `UnitTypeId` references
/// to matching slugs present in `reg` and preserving test-authored `module_weapon_ids`.
#[cfg(test)]
#[allow(dead_code)]
pub fn hydrate_core_test_units(reg: &mut rw_types::BakedRegistry) {
    fn slug_of(code: &str) -> &str {
        code.rsplit_once(':').map_or(code, |(_, tail)| tail)
    }
    let core = core_registry();
    let mut reg_by_slug: std::collections::BTreeMap<String, rw_types::UnitTypeId> =
        std::collections::BTreeMap::new();
    for u in &reg.units {
        reg_by_slug.insert(slug_of(&u.code_name).to_owned(), u.id);
    }
    let remap_ids = |ids: &[rw_types::UnitTypeId]| -> Vec<rw_types::UnitTypeId> {
        let mut out = Vec::new();
        for &cid in ids {
            let Some(cu) = core.unit(cid) else {
                continue;
            };
            let slug = slug_of(&cu.code_name);
            let resolved = reg_by_slug.get(slug).copied().or_else(|| match slug {
                "land_factory_t1" => reg_by_slug.get("land_factory").copied(),
                "air_factory_t1" => reg_by_slug.get("air_factory").copied(),
                "sea_factory_t1" => reg_by_slug.get("naval_factory").copied(),
                "aa_turret_t1" => reg_by_slug.get("aa_turret").copied(),
                "laser_defense_t1" => reg_by_slug.get("laser_defense").copied(),
                "watch_tower_t1" => reg_by_slug.get("radar_tower").copied(),
                "nuke_launcher" => reg_by_slug.get("nuke_silo").copied(),
                "anti_nuke_defense" => reg_by_slug.get("anti_nuke").copied(),
                "tank" => reg_by_slug.get("vanguard_tank").copied(),
                "hovertank" | "scout" => reg_by_slug.get("hover_tank").copied(),
                "underwater_probe" => reg_by_slug.get("submarine").copied(),
                "gunboat" | "missile_ship" => reg_by_slug.get("naval_destroyer").copied(),
                "amphibious_jet" | "light_gunship" | "gunship" | "helicopter" | "interceptor"
                | "heavy_interceptor" | "bomber" | "missile_airship" => {
                    reg_by_slug.get("wraith_gunship").copied()
                }
                "basic_mech" => reg_by_slug.get("amphibious_mech").copied(),
                "anti_air_mech" => reg_by_slug.get("lightning_mech").copied(),
                "builder_ship" => reg_by_slug.get("builder").copied(),
                "mobile_turret" | "plasma_tank" | "mammoth_tank" | "aa_missile_tank"
                | "laser_tank" => reg_by_slug.get("heavy_tank").copied(),
                _ => None,
            });
            if let Some(rid) = resolved
                && !out.contains(&rid)
            {
                out.push(rid);
            }
        }
        out
    };

    for u in &mut reg.units {
        if !u.code_name.starts_with("core:") {
            continue;
        }
        let Some(cu) = core.unit_by_code_name(&u.code_name) else {
            continue;
        };
        if cu.weapons.is_empty() {
            u.weapons.clear();
        }
        let saved_mod_weapons = std::mem::take(&mut u.traits.module_weapon_ids);
        let mut tr = cu.traits.clone();
        tr.turn_rate_deg_per_tick = None;
        tr.can_build = remap_ids(&tr.can_build);
        tr.can_produce = remap_ids(&tr.can_produce);
        tr.upgrade_to = remap_ids(&tr.upgrade_to);
        tr.revert_to = tr
            .revert_to
            .and_then(|cid| remap_ids(&[cid]).into_iter().next());
        tr.force_nano_build_units = tr.force_nano_build_units.as_deref().map(remap_ids);
        tr.produces_deployed_units = tr.produces_deployed_units.as_deref().map(remap_ids);
        if saved_mod_weapons.is_empty() {
            tr.module_weapon_ids.clear();
        } else {
            tr.module_weapon_ids = saved_mod_weapons;
        }
        tr.turrets.retain(|t| t.can_shoot != Some(false));
        if !tr.turrets.iter().all(|t| t.weapon_index < u.weapons.len()) {
            tr.turrets.clear();
        }
        u.traits = tr;
    }
}
