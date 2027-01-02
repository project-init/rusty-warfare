//! Bind the bundled work definitions to the same stable unit IDs used by the
//! loader. Keep the qualified names for registries that remap IDs on reload.

use std::{env, error::Error, fs, path::Path};

use rw_modding::{ModLoadOptions, ModLoader};

#[expect(
    clippy::too_many_lines,
    reason = "snapshots every stock unit trait family for mod-override invalidation in one pass"
)]
fn populate_stock_fields(
    rules: &mut toml::Table,
    pack: &rw_modding::LoadedModPack,
) -> Result<(), Box<dyn Error>> {
    for (key, value) in rules {
        let unit = pack
            .registry
            .unit_by_code_name(key)
            .ok_or_else(|| format!("unknown work definition {key}"))?;
        let fields = value.as_table_mut().ok_or("expected work table")?;
        fields.insert("id".into(), i64::from(unit.id.0).into());
        fields.insert(
            "stock_speed_raw".into(),
            i64::from(unit.move_speed.to_raw()).into(),
        );
        if let Some(scale) = unit.traits.speed_scale_pct {
            fields.insert("stock_scale".into(), i64::from(scale).into());
        }
        fields.insert(
            "stock_turn_raw".into(),
            i64::from(unit.turn_rate_per_tick).into(),
        );
        if let Some(turn_deg) = unit.traits.turn_rate_deg_per_tick {
            fields.insert("stock_turn_deg".into(), f64::from(turn_deg).into());
        }
        if let Some(accel) = unit.traits.move_acceleration {
            fields.insert("stock_move_accel".into(), f64::from(accel).into());
        }
        if let Some(decel) = unit.traits.move_deceleration {
            fields.insert("stock_move_decel".into(), f64::from(decel).into());
        }
        if let Some(sliding) = unit.traits.move_sliding_mode {
            fields.insert("stock_sliding".into(), sliding.into());
        }
        if let Some(model) = unit.traits.steering_model {
            fields.insert("stock_steering_model".into(), toml::Value::try_from(model)?);
        }
        if let Some(water_speed) = unit.traits.water_move_speed {
            fields.insert(
                "stock_water_speed_raw".into(),
                i64::from(water_speed.to_raw()).into(),
            );
        }
        if let Some(water_turn) = unit.traits.water_turn_rate_per_tick {
            fields.insert("stock_water_turn_raw".into(), i64::from(water_turn).into());
        }
        if let Some(sub_speed) = unit.traits.submerged_move_speed {
            fields.insert(
                "stock_submerged_speed_raw".into(),
                i64::from(sub_speed.to_raw()).into(),
            );
        }
        if let Some(sub_turn) = unit.traits.submerged_turn_rate_per_tick {
            fields.insert(
                "stock_submerged_turn_raw".into(),
                i64::from(sub_turn).into(),
            );
        }
        if let Some(is_structure) = unit.traits.is_structure {
            fields.insert("stock_is_structure".into(), is_structure.into());
        }
        fields.insert(
            "stock_should_reset_turret".into(),
            (!unit.traits.is_structure.unwrap_or(false)).into(),
        );
        if let Some(factory_speed) = unit.traits.production_speed_mult_pct {
            fields.insert(
                "stock_factory_speed".into(),
                i64::from(factory_speed).into(),
            );
        }
        if let Some(deploy_ticks) = unit.traits.deploy_ticks {
            fields.insert("stock_deploy_ticks".into(), i64::from(deploy_ticks).into());
        }
        if let Some(undeploy_ticks) = unit.traits.undeploy_ticks {
            fields.insert(
                "stock_undeploy_ticks".into(),
                i64::from(undeploy_ticks).into(),
            );
        }
        if let Some(revert_ticks) = unit.traits.revert_ticks {
            fields.insert("stock_revert_ticks".into(), i64::from(revert_ticks).into());
        }
        fields.insert(
            "stock_ticks".into(),
            i64::from(unit.build_time_ticks).into(),
        );
        if let Some(spec) = &unit.traits.nuke_spec {
            fields.insert(
                "stock_nuke_ticks".into(),
                i64::from(spec.build_ticks).into(),
            );
        }
        if let Some(spec) = &unit.traits.anti_nuke_spec {
            fields.insert(
                "stock_anti_ticks".into(),
                i64::from(spec.build_ticks).into(),
            );
        }
        // P2SC-008: Snapshot the 6 additional trait families so community mod patches
        // cleanly invalidate bundled `work.toml` overrides while leaving stock `mods/core` untouched.
        fields.insert(
            "stock_move_domain".into(),
            toml::Value::try_from(unit.move_domain)?,
        );
        if let Some(vf) = unit.traits.vertical_flight {
            fields.insert("stock_vertical_flight".into(), vf.into());
        }
        if let Some(sub_only) = unit.traits.submerged_only {
            fields.insert("stock_submerged_only".into(), sub_only.into());
        }
        if let Some(can_reclaim) = unit.traits.can_reclaim {
            fields.insert("stock_can_reclaim".into(), can_reclaim.into());
        }
        if let Some(tech_level) = unit.traits.tech_level {
            fields.insert("stock_tech_level".into(), i64::from(tech_level).into());
        }
        if let Some(contact_mass) = unit.traits.contact_mass {
            fields.insert("stock_contact_mass".into(), f64::from(contact_mass).into());
        }
        if !unit.traits.transport_allowed_domains.is_empty() {
            fields.insert(
                "stock_transport_allowed_domains".into(),
                toml::Value::try_from(&unit.traits.transport_allowed_domains)?,
            );
        }
        if let Some(cap) = unit.traits.transport_capacity {
            fields.insert("stock_transport_capacity".into(), i64::from(cap).into());
        }
        if let Some(slot_cost) = unit.traits.transport_slot_cost {
            fields.insert(
                "stock_transport_slot_cost".into(),
                i64::from(slot_cost).into(),
            );
        }
        if let Some(req_water) = unit.traits.transport_requires_water {
            fields.insert("stock_transport_requires_water".into(), req_water.into());
        }
        if let Some(forbid_water) = unit.traits.transport_forbids_water_unload {
            fields.insert(
                "stock_transport_forbids_water_unload".into(),
                forbid_water.into(),
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=../../mods/core");
    let mods = Path::new("../../mods");
    let pack = ModLoader::new().load_directory_with_options(
        mods,
        &ModLoadOptions {
            enabled_mods: Some(std::collections::BTreeSet::new()),
            ..ModLoadOptions::default()
        },
    )?;
    let mut rules: toml::Table =
        toml::from_str(&fs::read_to_string(mods.join("core/data/work.toml"))?)?;
    populate_stock_fields(&mut rules, &pack)?;
    let out = env::var("OUT_DIR")?;
    let core = pack
        .registry
        .mods
        .iter()
        .find(|m| m.mod_id == "core")
        .ok_or("missing bundled core manifest")?;
    fs::write(Path::new(&out).join("core.hash"), core.content_hash)?;
    fs::write(Path::new(&out).join("work.toml"), toml::to_string(&rules)?)?;
    Ok(())
}
