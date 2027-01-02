//! Automated parity, baking, Luau runtime, and typedef verification tests for `mods/core`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rw_modding::{
    AbilityEvent, DeathEvent, FireEvent, LuauRuntime, LuauRuntimeConfig, ModLoader, ModMutation,
    NotificationSeverity, SimModBridge, SpawnEvent, UnitFilter, generate_luau_typedefs,
    seconds_to_ticks,
};
use rw_types::{Fixed, MoveDomain, TeamId, Tick, UnitId, UnitTypeId, Vec2Fx};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Minimal deterministic `SimModBridge` harness for executing `mods/core` Luau scripts.
struct CoreTestBridge {
    tick: Tick,
    submerged: Option<bool>,
    units: BTreeMap<UnitId, (TeamId, UnitTypeId, Vec2Fx, i32, i32)>,
    credits: BTreeMap<TeamId, i32>,
}

impl CoreTestBridge {
    fn new() -> Self {
        let mut units = BTreeMap::new();
        units.insert(
            UnitId::new(1, 0),
            (
                TeamId(0),
                UnitTypeId(1),
                Vec2Fx::from_ints(10, 10),
                600,
                400,
            ),
        );
        units.insert(
            UnitId::new(2, 0),
            (
                TeamId(0),
                UnitTypeId(2),
                Vec2Fx::from_ints(15, 10),
                500,
                100,
            ),
        );
        units.insert(
            UnitId::new(3, 0),
            (
                TeamId(1),
                UnitTypeId(1),
                Vec2Fx::from_ints(22, 10),
                800,
                300,
            ),
        );
        let mut credits = BTreeMap::new();
        credits.insert(TeamId(0), 4_000);
        credits.insert(TeamId(1), 4_000);
        Self {
            tick: Tick(0),
            submerged: None,
            units,
            credits,
        }
    }
}

impl SimModBridge for CoreTestBridge {
    fn current_tick(&self) -> Tick {
        self.tick
    }

    fn units_in_radius(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        filter: Option<UnitFilter>,
    ) -> Vec<UnitId> {
        let r_f64 = radius.to_f64();
        let r_sq = r_f64 * r_f64;
        self.units
            .iter()
            .filter_map(|(&id, &(team, utype, pos, hp, _shield))| {
                let dx = pos.x.to_f64() - center.x.to_f64();
                let dy = pos.y.to_f64() - center.y.to_f64();
                if dx * dx + dy * dy > r_sq {
                    return None;
                }
                if let Some(ref f) = filter {
                    if f.team.is_some_and(|t| t != team) {
                        return None;
                    }
                    if f.exclude_team.is_some_and(|t| t == team) {
                        return None;
                    }
                    if f.unit_type.is_some_and(|ut| ut != utype) {
                        return None;
                    }
                    if f.min_hp.is_some_and(|min| hp < min) {
                        return None;
                    }
                    if f.max_hp.is_some_and(|max| hp > max) {
                        return None;
                    }
                }
                Some(id)
            })
            .collect()
    }

    fn unit_is_submerged(&self, _: UnitId) -> Option<bool> {
        self.submerged
    }

    fn unit_hp(&self, unit: UnitId) -> Option<i32> {
        self.units.get(&unit).map(|u| u.3)
    }

    fn unit_shield(&self, unit: UnitId) -> Option<i32> {
        self.units.get(&unit).map(|u| u.4)
    }

    fn unit_team(&self, unit: UnitId) -> Option<TeamId> {
        self.units.get(&unit).map(|u| u.0)
    }

    fn unit_position(&self, unit: UnitId) -> Option<Vec2Fx> {
        self.units.get(&unit).map(|u| u.2)
    }

    fn unit_type(&self, unit: UnitId) -> Option<UnitTypeId> {
        self.units.get(&unit).map(|u| u.1)
    }

    fn team_credits(&self, team: TeamId) -> i32 {
        self.credits.get(&team).copied().unwrap_or(0)
    }
}

fn parse_expected_domain(raw: &str) -> Option<MoveDomain> {
    match raw {
        "Land" => Some(MoveDomain::Land),
        "Naval" => Some(MoveDomain::Naval),
        "Hover" => Some(MoveDomain::Hover),
        "Amphibious" => Some(MoveDomain::Amphibious),
        "Air" => Some(MoveDomain::Air),
        _ => None,
    }
}

#[test]
fn core_mod_loads_bakes_and_matches_generated_luau_typedefs() {
    let root = repo_root();
    let loader = ModLoader::new();
    let pack = loader
        .load_directory(&root.join("mods"))
        .expect("mods/core must load cleanly via ModLoader");

    assert!(
        pack.registry.verify_hash(),
        "registry BLAKE3 hash must verify"
    );
    assert_eq!(pack.manifests.len(), 1);
    assert_eq!(pack.manifests[0].id, "core");
    assert_eq!(pack.manifests[0].version, "1.0.0");
    assert_eq!(
        pack.manifests[0].unit_defaults.unwrap().speed_scale,
        Some(3.0)
    );
    let fortress = pack
        .registry
        .unit_by_code_name("core:flying_fortress")
        .unwrap();
    assert_eq!(fortress.traits.speed_scale_pct, Some(300));
    assert_eq!(fortress.traits.turrets[0].warmup_ticks, None);
    assert_eq!(fortress.traits.turrets[1].warmup_ticks, Some(7));

    assert_eq!(
        pack.registry.units.len(),
        121,
        "mods/core must include the classic bugs, both upgrades and deposits"
    );
    assert_eq!(
        pack.registry.weapons.len(),
        104,
        "expected exact 104 core weapons (including Modular Spider modules, staged torpedo & sandbox units), found {}",
        pack.registry.weapons.len()
    );
    assert_eq!(
        pack.registry.abilities.len(),
        32,
        "expected exact 32 core abilities (including Modular Spider 16 modules + blink/reclaim, Support Hovertank blink, flying_mech_transform, and bug_bee_explode), found {}",
        pack.registry.abilities.len()
    );
    assert_eq!(
        pack.game_modes.len(),
        8,
        "expected exact 8 core game modes, found {}",
        pack.game_modes.len()
    );
    let experimental = pack
        .game_modes
        .iter()
        .find(|m| m.code_name == "core:experimental_wars")
        .unwrap();
    assert_eq!(experimental.experimental_wars, Some(true));
    assert_eq!(experimental.is_sandbox, Some(false));
    assert_eq!(experimental.starting_credits, 20_000);
    assert_eq!(
        pack.game_modes
            .iter()
            .filter(|m| m.experimental_wars == Some(true))
            .count(),
        1
    );
    assert!(
        pack.unit_ids_by_name.contains_key("core:supply_depot_t2"),
        "mods/core must bake core:supply_depot_t2"
    );
    assert!(
        pack.ability_ids_by_name
            .contains_key("core:flying_mech_transform"),
        "mods/core must bake core:flying_mech_transform"
    );

    // Determinism check: loading a second time produces bit-identical bundle and registry hashes.
    let pack_b = loader
        .load_directory(&root.join("mods"))
        .expect("second load must succeed");
    assert_eq!(pack.registry.content_hash, pack_b.registry.content_hash);
    assert_eq!(pack.bundle_hash, pack_b.bundle_hash);

    // Generated `mods/core/rusty_warfare.d.luau` must match `generate_luau_typedefs()` byte-for-byte.
    let d_luau_bytes = fs::read(root.join("mods/core/rusty_warfare.d.luau"))
        .expect("mods/core/rusty_warfare.d.luau must exist");
    let expected_typedefs = generate_luau_typedefs();
    assert_eq!(
        d_luau_bytes,
        expected_typedefs.as_bytes(),
        "mods/core/rusty_warfare.d.luau must match rw_modding::generate_luau_typedefs() byte-for-byte"
    );
}

#[test]
fn classic_bug_and_deposit_stats_and_production_links() {
    use MoveDomain::{Air, Land};
    use rw_modding::{f64_to_fixed, schema::deg_per_sec_to_turn_rate};

    let pack = ModLoader::new()
        .load_directory(&repo_root().join("mods"))
        .unwrap();
    let unit = |name: &str| pack.registry.unit_by_code_name(name).unwrap();
    // Name, HP, direct price, direct build ticks, speed, degrees/tick, radius in pixels, domain.
    let cases = [
        ("ladybug", 130, 400, 250, 1.7, 5.5, 5, Land),
        ("bug_spore", 160, 100, 200, 1.4, 6.5, 8, Land),
        ("bug_melee_small", 80, 200, 200, 1.4, 8.5, 8, Land),
        ("bug_melee", 150, 300, 200, 1.5, 8.5, 8, Land),
        ("bug_melee_large", 800, 1200, 200, 1.7, 8.5, 14, Land),
        ("bug_melee_t31", 6000, 21000, 200, 1.4, 3.1, 23, Land),
        ("bug_fly", 160, 400, 200, 1.4, 6.5, 8, Air),
        ("bug_pickup", 450, 600, 500, 1.8, 5.5, 9, Air),
        ("bug_bee", 200, 700, 200, 1.3, 6.5, 8, Air),
        ("bug_wasp", 250, 800, 500, 1.9, 5.5, 9, Air),
        ("bug_ranged", 380, 650, 500, 1.1, 5.5, 9, Land),
        ("bug_ranged_t2", 2000, 7000, 500, 1.1, 2.5, 17, Land),
        ("bug_generator_n", 600, 4000, 200, 0.5, 2.0, 12, Land),
        ("bug_generator_n_t2", 1200, 16000, 200, 0.3, 2.0, 20, Land),
        ("bug_nest", 800, 600, 500, 0., 0., 18, Land),
        ("bug_generator", 800, 1000, 500, 0., 0., 16, Land),
        ("bug_generator_t2", 1600, 2000, 1000, 0., 0., 16, Land),
        ("bug_turret", 800, 1000, 500, 0., 0., 16, Land),
        ("bug_extractor", 800, 1200, 500, 0., 0., 16, Land),
        ("bug_extractor_t2", 1600, 2000, 1000, 0., 0., 16, Land),
        ("credits_crates", 1800, 800, 1000, 0., 0., 12, Land),
        ("crystal_mid", 1800, 5000, 1000, 0., 0., 35, Land),
    ];
    for (name, hp, cost, ticks, speed, turn, radius, domain) in cases {
        let p = unit(name);
        let tr = &p.traits;
        let visible = !matches!(name, "bug_extractor_t2" | "bug_generator_t2");
        assert_eq!(tr.show_in_editor, Some(visible), "{name}");
        assert_eq!((p.max_hp, p.max_shield, tr.armour), (hp, 0, 0), "{name}");
        assert_eq!(tr.cumulative_cost.unwrap_or(p.cost_credits), cost, "{name}");
        let direct = tr
            .direct_build_time_seconds
            .map_or(p.build_time_ticks, |s| {
                seconds_to_ticks(f64::from(s), name).unwrap()
            });
        assert_eq!(direct, ticks, "{name}");
        assert_eq!(p.move_domain, domain, "{name}");
        assert_eq!(p.move_speed, f64_to_fixed(speed, name).unwrap(), "{name}");
        assert_eq!(
            p.turn_rate_per_tick,
            deg_per_sec_to_turn_rate(turn * 60., name).unwrap(),
            "{name}"
        );
        assert_eq!(
            p.radius,
            f64_to_fixed(f64::from(radius) / 20., name).unwrap(),
            "{name}"
        );
        assert_eq!(p.sight_range, Fixed::from_int(15), "{name}");
    }
    let id = |name: &str| unit(name).id;
    let structures = ["bug_extractor", "bug_nest", "bug_generator", "bug_turret"].map(id);
    for builder in ["bug_fly", "bug_spore"] {
        assert_eq!(unit(builder).traits.can_build, structures);
    }
    assert_eq!(
        unit("bug_nest").traits.can_produce,
        [
            "bug_spore",
            "bug_fly",
            "bug_melee",
            "bug_ranged",
            "bug_pickup",
            "bug_wasp",
            "bug_bee",
            "bug_ranged_t2",
        ]
        .map(id)
    );
    for (base, target, price, ticks) in [
        ("bug_generator", "bug_generator_t2", 1400, 5000),
        ("bug_extractor", "bug_extractor_t2", 1000, 1111),
        ("bug_generator_n", "bug_generator_n_t2", 16000, 1429),
    ] {
        assert_eq!(unit(base).traits.upgrade_to, [id(target)]);
        assert_eq!(
            (unit(target).cost_credits, unit(target).build_time_ticks),
            (price, ticks)
        );
    }
}

#[test]
fn ordinary_tank_fire_never_requests_scripted_self_destruction() {
    let pack = ModLoader::new()
        .load_directory(&repo_root().join("mods"))
        .unwrap();
    let mut runtime = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    runtime.load_mod_pack(&pack).unwrap();
    let mut bridge = CoreTestBridge::new();
    let unit = UnitId::new(1, 0);
    bridge.units.get_mut(&unit).unwrap().1 = pack.unit_ids_by_name["core:tank"];
    for weapon in ["bug_sting", "bug_wasp_spit", "tank_cannon"] {
        let event = FireEvent {
            kind: pack.registry.weapon_by_code_name(weapon).unwrap().kind,
            unit,
            weapon: pack.registry.weapon_by_code_name(weapon).unwrap().id,
            target_unit: None,
            target_point: Vec2Fx::from_ints(10, 10),
        };
        let report = runtime.dispatch_fire(&bridge, event);
        assert!(report.errors.is_empty());
        assert_eq!(report.mutations, []);
    }
}

fn opt_strict_i64(
    table: &toml::map::Map<String, toml::Value>,
    keys: &[&str],
    ctx: &str,
) -> Result<Option<i64>, String> {
    for &key in keys {
        if let Some(val) = table.get(key) {
            return val
                .as_integer()
                .map(Some)
                .ok_or_else(|| format!("{ctx}: field '{key}' must be an integer, got {val}"));
        }
    }
    Ok(None)
}

fn opt_strict_f64(
    table: &toml::map::Map<String, toml::Value>,
    keys: &[&str],
    ctx: &str,
) -> Result<Option<f64>, String> {
    for &key in keys {
        if let Some(val) = table.get(key) {
            return val
                .as_float()
                .or_else(|| {
                    val.as_integer()
                        .and_then(|v| i32::try_from(v).ok())
                        .map(f64::from)
                })
                .map(Some)
                .ok_or_else(|| format!("{ctx}: field '{key}' must be numeric, got {val}"));
        }
    }
    Ok(None)
}

fn opt_strict_str<'a>(
    table: &'a toml::map::Map<String, toml::Value>,
    key: &str,
    ctx: &str,
) -> Result<Option<&'a str>, String> {
    match table.get(key) {
        None => Ok(None),
        Some(val) => val
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("{ctx}: field '{key}' must be a string, got {val}")),
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "exhaustive per-field parity assertion loop over all 99 verified units_roster.toml entries"
)]
fn validate_units_roster_against_pack(
    pack: &rw_modding::LoadedModPack,
    roster: &toml::Value,
) -> Result<usize, String> {
    let meta = roster
        .get("meta")
        .and_then(toml::Value::as_table)
        .ok_or_else(|| "[meta] table missing in units_roster.toml".to_owned())?;
    if opt_strict_i64(meta, &["core_mobile_unit_count"], "meta")? != Some(54) {
        return Err("expected 54 core mobile units".to_owned());
    }
    if opt_strict_i64(meta, &["core_building_entry_count"], "meta")? != Some(37) {
        return Err("expected 37 core building entries".to_owned());
    }
    if opt_strict_i64(meta, &["sandbox_and_spawned_unit_count"], "meta")? != Some(8) {
        return Err("expected 8 spawned/sandbox units".to_owned());
    }
    if opt_strict_i64(meta, &["verified_entities"], "meta")? != Some(99) {
        return Err("expected 99 verified entities".to_owned());
    }
    if opt_strict_i64(meta, &["unverified_entities"], "meta")? != Some(0) {
        return Err("expected 0 unverified entities".to_owned());
    }

    let entities = roster
        .get("entities")
        .and_then(toml::Value::as_table)
        .ok_or_else(|| "[entities] table missing in units_roster.toml".to_owned())?;
    if entities.len() != 99 {
        return Err(format!("expected 99 entities, got {}", entities.len()));
    }

    let mut verified_stat_checks = 0_usize;

    for (slug, spec_val) in entities {
        let spec = spec_val
            .as_table()
            .ok_or_else(|| format!("{slug}: entity entry must be a table"))?;
        let provenance = opt_strict_str(spec, "provenance", slug)?.unwrap_or("");
        if !matches!(provenance, "verified_wiki" | "spec") {
            return Err(format!(
                "entity '{slug}' must have valid provenance (found '{provenance}')"
            ));
        }
        if let Some(url) = opt_strict_str(spec, "source_url", slug)?
            && !(url.starts_with("https://rustedwarfare.fandom.com/")
                || url.starts_with("https://rustedwarfare.miraheze.org/"))
        {
            return Err(format!(
                "entity '{slug}' source_url must be a public wiki URL (found '{url}')"
            ));
        }
        let code_name = format!("core:{slug}");
        let &unit_id = pack
            .unit_ids_by_name
            .get(&code_name)
            .ok_or_else(|| format!("missing baked unit '{code_name}' in mods/core"))?;
        let unit = pack
            .registry
            .unit(unit_id)
            .ok_or_else(|| format!("missing UnitProto for '{code_name}'"))?;
        if !(unit.visual.emissive_intensity > Fixed::ZERO && unit.visual.scale > Fixed::ZERO) {
            return Err(format!(
                "{code_name}: must have valid cyberpunk UnitVisualProto"
            ));
        }

        if let Some(dom_str) = opt_strict_str(spec, "move_domain", &code_name)? {
            if Some(unit.move_domain) != parse_expected_domain(dom_str) {
                return Err(format!(
                    "{code_name}: move_domain mismatch: baked={:?}, spec={dom_str}",
                    unit.move_domain
                ));
            }
            verified_stat_checks += 1;
        }
        if let Some(hp) = opt_strict_i64(spec, &["hp"], &code_name)? {
            if i64::from(unit.max_hp) != hp {
                return Err(format!(
                    "{code_name}: max_hp mismatch: baked={}, spec={hp}",
                    unit.max_hp
                ));
            }
            verified_stat_checks += 1;
        }
        if let Some(shield) = opt_strict_i64(spec, &["shield"], &code_name)? {
            if i64::from(unit.max_shield) != shield {
                return Err(format!(
                    "{code_name}: max_shield mismatch: baked={}, spec={shield}",
                    unit.max_shield
                ));
            }
            verified_stat_checks += 1;
        }
        if let Some(cost) = opt_strict_i64(spec, &["cost", "upgrade_cost"], &code_name)? {
            if i64::from(unit.cost_credits) != cost {
                return Err(format!(
                    "{code_name}: cost_credits mismatch: baked={}, spec={cost}",
                    unit.cost_credits
                ));
            }
            verified_stat_checks += 1;
        }
        if let Some(build_s) =
            opt_strict_f64(spec, &["build_time_sec", "upgrade_time_sec"], &code_name)?
        {
            let expected_ticks = seconds_to_ticks(build_s, slug)
                .map_err(|e| format!("{code_name}: invalid build_time_sec {build_s}: {e}"))?;
            if unit.build_time_ticks != expected_ticks {
                return Err(format!(
                    "{code_name}: build_time_ticks mismatch for {build_s}s: baked={}, expected={expected_ticks}",
                    unit.build_time_ticks
                ));
            }
            verified_stat_checks += 1;
        }
        if opt_strict_str(spec, "kind", &code_name)? == Some("building") {
            if unit.move_speed != Fixed::ZERO {
                return Err(format!("{code_name}: building speed != 0"));
            }
            verified_stat_checks += 1;
        } else if let Some(speed) = opt_strict_f64(
            spec,
            &[
                "move_speed",
                "move_speed_land",
                "move_speed_air",
                "move_speed_surfaced",
                "move_speed_base",
            ],
            &code_name,
        )? {
            let diff = (unit.move_speed.to_f64() - speed).abs();
            if diff >= 0.001 {
                return Err(format!(
                    "{code_name}: move_speed mismatch: baked={}, spec={speed}",
                    unit.move_speed.to_f64()
                ));
            }
            verified_stat_checks += 1;
        }

        let spec_dmg = opt_strict_i64(spec, &["attack_damage"], &code_name)?;
        let spec_splash = opt_strict_i64(spec, &["attack_splash_damage"], &code_name)?;
        let spec_range = opt_strict_i64(
            spec,
            &["attack_range", "attack_range_air", "attack_range_surfaced"],
            &code_name,
        )?;
        let spec_delay = opt_strict_f64(
            spec,
            &["attack_delay_sec", "attack_initial_delay_sec"],
            &code_name,
        )?;

        if spec_dmg.is_some()
            || spec_splash.is_some()
            || spec_range.is_some()
            || spec_delay.is_some()
        {
            let primary_wid = *unit
                .weapons
                .first()
                .ok_or_else(|| format!("{code_name}: missing primary weapon"))?;
            let weapon = pack
                .registry
                .weapon(primary_wid)
                .ok_or_else(|| format!("{code_name}: dangling primary weapon"))?;

            if let Some(dmg) = spec_dmg {
                if i64::from(weapon.damage) != dmg {
                    return Err(format!(
                        "{code_name}: damage mismatch: baked={}, spec={dmg}",
                        weapon.damage
                    ));
                }
                verified_stat_checks += 1;
            }
            if let Some(splash) = spec_splash {
                if weapon.traits.splash_damage.map(i64::from) != Some(splash) {
                    return Err(format!(
                        "{code_name}: splash_damage mismatch: baked={:?}, spec={splash}",
                        weapon.traits.splash_damage
                    ));
                }
                verified_stat_checks += 1;
            }
            if let Some(range) = spec_range {
                let expected = Fixed::from_ratio(range, 20);
                let actual_range = if spec_dmg.is_some() {
                    weapon.range
                } else {
                    unit.weapons
                        .iter()
                        .filter_map(|&wid| pack.registry.weapon(wid).map(|w| w.range))
                        .max()
                        .unwrap_or(weapon.range)
                };
                if actual_range != expected {
                    return Err(format!(
                        "{code_name}: range mismatch: baked={}, spec={range}px",
                        actual_range.to_f64() * 20.0
                    ));
                }
                verified_stat_checks += 1;
            }
            if let Some(delay) = spec_delay {
                let expected_reload = seconds_to_ticks(delay, slug)
                    .map_err(|e| format!("{code_name}: invalid attack_delay_sec {delay}: {e}"))?;
                if weapon.reload_ticks != expected_reload {
                    return Err(format!(
                        "{code_name}: reload_ticks mismatch for {delay}s: baked={}, expected={expected_reload}",
                        weapon.reload_ticks
                    ));
                }
                verified_stat_checks += 1;
            }
        }
        if slug == "nuke_launcher" {
            let wid = *unit
                .weapons
                .first()
                .ok_or_else(|| "nuke_launcher missing weapon".to_owned())?;
            let weapon = pack
                .registry
                .weapon(wid)
                .ok_or_else(|| "nuke_launcher dangling weapon".to_owned())?;
            if weapon.damage != 5_400 {
                return Err(format!("nuke_warhead damage mismatch: {}", weapon.damage));
            }
            if weapon.min_range_tiles() != Fixed::from_int(13) {
                return Err(format!(
                    "nuke_warhead min_range mismatch: {}",
                    weapon.min_range_tiles().to_f64()
                ));
            }
            verified_stat_checks += 1;
        }
        if let Some(fog_sight) = opt_strict_i64(spec, &["fog_sight_range"], &code_name)? {
            if (unit.sight_range.to_f64() - (fog_sight as f64)).abs() >= 0.05 {
                return Err(format!(
                    "{code_name}: sight_range mismatch: baked={}, spec={fog_sight}",
                    unit.sight_range.to_f64()
                ));
            }
            verified_stat_checks += 1;
        }
    }

    if verified_stat_checks < 450 {
        return Err(format!(
            "expected >= 450 verified parity assertions across all 99 entities, ran {verified_stat_checks}"
        ));
    }
    Ok(verified_stat_checks)
}

#[test]
fn core_mod_matches_every_verified_stat_in_units_roster_spec() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load");

    let roster_src = fs::read_to_string(root.join("tests/parity/specs/units_roster.toml"))
        .expect("read units_roster.toml");
    let roster: toml::Value = toml::from_str(&roster_src).expect("parse units_roster.toml");
    validate_units_roster_against_pack(&pack, &roster).expect("units_roster.toml must match core");

    // Negative controls (W04): wrong-type fields, standalone range changes, and splash edits must fail.
    let mut bad_type = roster.clone();
    bad_type["entities"]["tank"]["hp"] = toml::Value::String("bad".to_owned());
    assert!(
        validate_units_roster_against_pack(&pack, &bad_type).is_err(),
        "wrong-type hp string must fail roster validation"
    );

    let mut bad_range = roster.clone();
    bad_range["entities"]["bomber"]["attack_range"] = toml::Value::Integer(999);
    assert!(
        validate_units_roster_against_pack(&pack, &bad_range).is_err(),
        "mutating standalone attack_range without attack_damage must fail validation"
    );

    let mut bad_splash = roster;
    bad_splash["entities"]["heavy_artillery"]["attack_splash_damage"] = toml::Value::Integer(211);
    assert!(
        validate_units_roster_against_pack(&pack, &bad_splash).is_err(),
        "mutating attack_splash_damage must fail validation"
    );
}

fn validate_economy_spec_against_pack(
    pack: &rw_modding::LoadedModPack,
    econ: &toml::Value,
) -> Result<(), String> {
    let ai_mults = econ
        .get("ai_difficulty_income_multipliers")
        .and_then(toml::Value::as_table)
        .ok_or_else(|| "[ai_difficulty_income_multipliers] missing in economy.toml".to_owned())?;
    for (key, pct) in [
        ("very_easy", rw_types::AI_INCOME_PCT_VERY_EASY),
        ("easy", rw_types::AI_INCOME_PCT_EASY),
        ("medium", rw_types::AI_INCOME_PCT_MEDIUM),
        ("hard", rw_types::AI_INCOME_PCT_HARD),
        ("very_hard", rw_types::AI_INCOME_PCT_VERY_HARD),
        ("impossible", rw_types::AI_INCOME_PCT_IMPOSSIBLE),
    ] {
        let actual = opt_strict_f64(ai_mults, &[key], "ai_difficulty_income_multipliers")?
            .ok_or_else(|| format!("missing ai_difficulty_income_multipliers.{key}"))?;
        let expected = f64::from(pct) / 100.0;
        if (actual - expected).abs() > 1e-6 {
            return Err(format!(
                "ai_difficulty_income_multipliers.{key} mismatch: spec={actual}, expected={expected}"
            ));
        }
    }

    let structures = econ
        .get("structures")
        .and_then(toml::Value::as_table)
        .ok_or_else(|| "[structures] missing in economy.toml".to_owned())?;

    let std_mode = pack
        .game_modes
        .iter()
        .find(|m| m.code_name == "core:standard_skirmish")
        .ok_or_else(|| "core:standard_skirmish game mode must exist".to_owned())?;

    for (slug, s_val) in structures {
        let s = s_val
            .as_table()
            .ok_or_else(|| format!("economy structure '{slug}' must be a table"))?;
        let code_name = format!("core:{slug}");
        let &uid = pack
            .unit_ids_by_name
            .get(&code_name)
            .ok_or_else(|| format!("missing economy structure '{code_name}'"))?;
        let unit = pack
            .registry
            .unit(uid)
            .ok_or_else(|| format!("missing unit proto '{code_name}'"))?;

        if let Some(hp) = opt_strict_i64(s, &["hp"], &code_name)?
            && i64::from(unit.max_hp) != hp
        {
            return Err(format!(
                "economy.toml {slug} hp mismatch: baked={}, spec={hp}",
                unit.max_hp
            ));
        }
        if let Some(shield) = opt_strict_i64(s, &["shield"], &code_name)?
            && i64::from(unit.max_shield) != shield
        {
            return Err(format!(
                "economy.toml {slug} shield mismatch: baked={}, spec={shield}",
                unit.max_shield
            ));
        }
        if let Some(cost) = opt_strict_i64(s, &["cost"], &code_name)?
            && i64::from(unit.cost_credits) != cost
        {
            return Err(format!(
                "economy.toml {slug} cost mismatch: baked={}, spec={cost}",
                unit.cost_credits
            ));
        }
        if let Some(income) = opt_strict_i64(s, &["income_per_sec"], &code_name)? {
            let actual = unit
                .traits
                .income_per_sec
                .map(i64::from)
                .ok_or_else(|| format!("missing income_per_sec on baked unit '{code_name}'"))?;
            if actual != income {
                return Err(format!(
                    "economy.toml {slug} income_per_sec mismatch: baked={actual}, spec={income}"
                ));
            }
        }
    }

    validate_non_structure_income_and_skirmish_rules(pack, std_mode)
}

fn validate_non_structure_income_and_skirmish_rules(
    pack: &rw_modding::LoadedModPack,
    std_mode: &rw_modding::GameModeProto,
) -> Result<(), String> {
    // Verify authoritative baked `income_per_sec` on non-structure producers directly
    // (instead of dead `standard_skirmish.extra_rules` constants).
    for (unit_code, expected) in [
        ("core:combat_engineer", 1),
        ("core:mech_engineer", 1),
        ("core:experimental_spider", 18),
        ("core:flying_fortress", 4),
        ("core:carrier", 8),
        ("core:modular_spider", 30),
        ("core:support_hovertank", 30),
    ] {
        let actual = pack
            .registry
            .unit_by_code_name(unit_code)
            .and_then(|u| u.traits.income_per_sec);
        if actual != Some(expected) {
            return Err(format!(
                "baked unit '{unit_code}' income_per_sec={actual:?} != Some({expected})"
            ));
        }
    }
    if !std_mode.extra_rules.is_empty() {
        return Err(format!(
            "standard_skirmish should not carry dead extra_rules keys, found: {:?}",
            std_mode.extra_rules
        ));
    }
    Ok(())
}

#[test]
fn core_mod_matches_every_verified_stat_in_economy_spec() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load");

    let econ_src = fs::read_to_string(root.join("tests/parity/specs/economy.toml"))
        .expect("read economy.toml");
    let econ: toml::Value = toml::from_str(&econ_src).expect("parse economy.toml");
    validate_economy_spec_against_pack(&pack, &econ).expect("economy.toml must match core");

    // Negative control (W05): altered AI difficulty factor must fail.
    let mut bad_econ = econ;
    bad_econ["ai_difficulty_income_multipliers"]["very_easy"] = toml::Value::Float(0.3570);
    assert!(
        validate_economy_spec_against_pack(&pack, &bad_econ).is_err(),
        "wrong AI difficulty income multiplier must fail economy spec validation"
    );

    // W06: Published docs must agree with REGISTRY_SCHEMA_VERSION.
    let expected_tag = format!(
        "REGISTRY_SCHEMA_VERSION = {}",
        rw_types::REGISTRY_SCHEMA_VERSION
    );
    for doc_rel in [
        "docs/MODDING.md",
        "docs/PARITY.md",
        "docs/ARCHITECTURE.md",
        "docs/HEADLESS_MCP.md",
    ] {
        let doc = fs::read_to_string(root.join(doc_rel)).expect("read doc");
        assert!(
            doc.contains(&expected_tag),
            "{doc_rel} must reference '{expected_tag}'"
        );
    }
}

#[test]
fn core_luau_abilities_and_nuke_warnings_are_deterministic() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load");

    let cfg = LuauRuntimeConfig {
        seed: 0x00C0_FFEE,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).expect("init LuauRuntime A");
    let mut rt_b = LuauRuntime::new(cfg).expect("init LuauRuntime B");
    rt_a.load_mod_pack(&pack)
        .expect("load core_abilities.luau A");
    rt_b.load_mod_pack(&pack)
        .expect("load core_abilities.luau B");

    let bridge = CoreTestBridge::new();

    // 1. Overcharge shield self-cast ability
    let overcharge_id = pack.ability_ids_by_name["core:overcharge_shield"];
    let overcharge_ev = AbilityEvent {
        caster: UnitId::new(1, 0),
        team: TeamId(0),
        ability: overcharge_id,
        parameters: pack.registry.ability(overcharge_id).unwrap().parameters(),
        target_point: None,
        target_unit: None,
    };
    let rep_a = rt_a.dispatch_ability(&bridge, overcharge_ev);
    let rep_b = rt_b.dispatch_ability(&bridge, overcharge_ev);
    assert!(
        rep_a.errors.is_empty(),
        "overcharge errors: {:?}",
        rep_a.errors
    );
    assert_eq!(rep_a.mutations, rep_b.mutations);
    assert!(
        matches!(&rep_a.mutations[..], [ModMutation::EmitNotification { title, .. }] if title == "OVERCHARGE")
    );

    // 2. EMP Pulse targeted ability hitting enemy unit 3
    let emp_id = pack.ability_ids_by_name["core:emp_pulse"];
    let emp_ev = AbilityEvent {
        caster: UnitId::new(1, 0),
        team: TeamId(0),
        ability: emp_id,
        parameters: pack.registry.ability(emp_id).unwrap().parameters(),
        target_point: Some(Vec2Fx::from_ints(20, 10)),
        target_unit: None,
    };
    let emp_a = rt_a.dispatch_ability(&bridge, emp_ev);
    let emp_b = rt_b.dispatch_ability(&bridge, emp_ev);
    assert!(emp_a.errors.is_empty(), "emp errors: {:?}", emp_a.errors);
    assert_eq!(emp_a.mutations, emp_b.mutations);
    assert!(
        matches!(&emp_a.mutations[..], [ModMutation::EmitNotification { title, .. }] if title == "EMP PULSE")
    );

    let cannon = pack.registry.weapon_by_code_name("tank_cannon").unwrap();
    let far = FireEvent {
        unit: UnitId::new(1, 0),
        weapon: cannon.id,
        kind: cannon.kind,
        target_unit: None,
        target_point: Vec2Fx::from_ints(511, 10),
    };
    for rt in [&mut rt_a, &mut rt_b] {
        let report = rt.dispatch_fire(&bridge, far);
        assert!(report.errors.is_empty());
        assert_eq!(
            report.mutations.len(),
            0,
            "unexpected script mutations: {:?}",
            report.mutations
        );
    }
    let nuke = pack.registry.weapon_by_code_name("nuke_warhead").unwrap();
    let nuke_fire = FireEvent {
        kind: nuke.kind,
        weapon: nuke.id,
        target_point: Vec2Fx::from_ints(30, 10),
        ..far
    };
    let nuke_a = rt_a.dispatch_fire(&bridge, nuke_fire);
    let nuke_b = rt_b.dispatch_fire(&bridge, nuke_fire);
    assert!(nuke_a.errors.is_empty());
    assert_eq!(nuke_a.mutations, nuke_b.mutations);
    assert!(
        matches!(&nuke_a.mutations[..], [ModMutation::EmitNotification { title, severity: NotificationSeverity::Critical, .. }] if title == "NUKE ALERT")
    );

    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
}

#[test]
fn emp_hook_leaves_all_depth_checks_to_the_simulation() {
    let pack = ModLoader::new()
        .load_directory(&repo_root().join("mods"))
        .unwrap();
    let mut runtime = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    runtime.load_mod_pack(&pack).unwrap();
    let mut bridge = CoreTestBridge::new();
    bridge.units.get_mut(&UnitId::new(3, 0)).unwrap().1 = pack.unit_ids_by_name["core:heavy_sub"];
    for submerged in [Some(true), Some(false), None] {
        bridge.submerged = submerged;
        let report = runtime.dispatch_ability(
            &bridge,
            AbilityEvent {
                caster: UnitId::new(1, 0),
                team: TeamId(0),
                ability: pack.ability_ids_by_name["core:emp_pulse"],
                parameters: pack
                    .registry
                    .ability(pack.ability_ids_by_name["core:emp_pulse"])
                    .unwrap()
                    .parameters(),
                target_point: Some(Vec2Fx::from_ints(20, 10)),
                target_unit: None,
            },
        );
        assert!(report.errors.is_empty());
        assert!(
            matches!(&report.mutations[..], [ModMutation::EmitNotification { title, .. }] if title == "EMP PULSE")
        );
    }
}

#[test]
fn core_luau_game_modes_hq_kill_and_income_wars_are_deterministic() {
    let root = repo_root();
    let modes_src = fs::read_to_string(root.join("mods/core/scripts/game_modes.luau"))
        .expect("read mods/core/scripts/game_modes.luau");

    let cfg = LuauRuntimeConfig {
        seed: 0x00C0_FFEE,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).expect("init LuauRuntime A");
    let mut rt_b = LuauRuntime::new(cfg).expect("init LuauRuntime B");

    let mut bridge = CoreTestBridge::new();
    let pack = ModLoader::new().load_directory(&root.join("mods")).unwrap();

    for rt in [&mut rt_a, &mut rt_b] {
        rt.bind_mod_pack_names(&pack);
        rt.load_mod_script("core_modes", &modes_src)
            .expect("load game_modes.luau");
        rt.load_mod_script(
            "core_modes_cfg",
            "rw.state.mode_active = 'hq_assassination'; rw.state.hq_unit_type_id = 1;",
        )
        .expect("configure hq_assassination");
        // Cancelling the very first site must not end a no-HQ opening.
        let cancelled = rt.dispatch_death(
            &bridge,
            DeathEvent {
                unit: UnitId::new(9, 0),
                unit_type: UnitTypeId(1),
                team: TeamId(1),
                killer: None,
                position: Vec2Fx::from_ints(22, 10),
            },
        );
        assert!(cancelled.errors.is_empty());
        assert_eq!(cancelled.mutations, [] as [rw_modding::ModMutation; 0]);
        rt.dispatch_spawn(
            &bridge,
            SpawnEvent {
                unit: UnitId::new(1, 0),
                unit_type: UnitTypeId(1),
                team: TeamId(0),
                position: Vec2Fx::from_ints(10, 10),
            },
        );
        rt.dispatch_spawn(
            &bridge,
            SpawnEvent {
                unit: UnitId::new(3, 0),
                unit_type: UnitTypeId(1),
                team: TeamId(1),
                position: Vec2Fx::from_ints(22, 10),
            },
        );
    }

    let death_ev = DeathEvent {
        unit: UnitId::new(3, 0),
        unit_type: UnitTypeId(1),
        team: TeamId(1),
        killer: Some(UnitId::new(1, 0)),
        position: Vec2Fx::from_ints(22, 10),
    };
    let hq_rep_a = rt_a.dispatch_death(&bridge, death_ev);
    let hq_rep_b = rt_b.dispatch_death(&bridge, death_ev);
    assert!(hq_rep_a.errors.is_empty());
    assert_eq!(hq_rep_a.mutations, hq_rep_b.mutations);
    assert_eq!(
        hq_rep_a.mutations.len(),
        0,
        "unexpected script mutations: {:?}",
        hq_rep_a.mutations
    );

    for rt in [&mut rt_a, &mut rt_b] {
        rt.load_mod_script("core_modes_iw", "rw.state.mode_active = 'income_wars';")
            .expect("configure income_wars");
    }
    bridge.tick = Tick(1800);
    let tick_a = rt_a.dispatch_tick(&bridge, Tick(1800));
    let tick_b = rt_b.dispatch_tick(&bridge, Tick(1800));
    assert!(tick_a.errors.is_empty());
    assert_eq!(tick_a.mutations, tick_b.mutations);
    assert!(
        tick_a
            .mutations
            .iter()
            .any(|m| matches!(m, ModMutation::GiveCredits { amount: 1500, .. }))
    );

    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive per-unit weapon, turret, and ability verification across all core entities"
)]
fn all_core_units_have_complete_weapons_turrets_and_abilities() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load cleanly");
    assert_eq!(pack.registry.units.len(), 121);

    let unarmed_expected: &[&str] = &[
        "bug_spore",
        "bug_fly",
        "bug_pickup",
        "bug_generator_n",
        "bug_generator_n_t2",
        "bug_nest",
        "bug_extractor",
        "bug_extractor_t2",
        "bug_generator",
        "bug_generator_t2",
        "credits_crates",
        "crystal_mid",
        "extractor_t1",
        "extractor_t2",
        "extractor_t3",
        "extractor_reinforced",
        "extractor_overclocked",
        "fabricator_t1",
        "fabricator_t2",
        "fabricator_t3",
        "land_factory_t1",
        "land_factory_t2",
        "air_factory_t1",
        "air_factory_t2",
        "sea_factory_t1",
        "sea_factory_t2",
        "mech_factory_t1",
        "mech_factory_t2",
        "experimental_factory",
        "laser_defense_t1",
        "laser_defense_t2",
        "repair_bay",
        "watch_tower_t1",
        "watch_tower_t2",
        "builder",
        "builder_ship",
        "landing_craft",
        "dropship",
        "spy_drone",
        "modular_spider",
        "laboratory",
        "supply_depot",
        "supply_depot_t2",
        "wall_v",
    ];
    let coaxial_multi_weapon_allowed: &[&str] = &["heavy_tank", "mega_tank"];

    let mut armed_count = 0_usize;
    let mut multi_turret_units = 0_usize;

    for unit in &pack.registry.units {
        let slug = unit
            .code_name
            .rsplit_once(':')
            .map_or(unit.code_name.as_str(), |(_, tail)| tail);
        assert!(unit.max_hp > 0, "{slug}: max_hp must be > 0");
        assert!(unit.build_time_ticks > 0, "{slug}: build_time_ticks > 0");
        assert!(unit.radius > Fixed::ZERO, "{slug}: radius > 0");
        assert!(unit.sight_range > Fixed::ZERO, "{slug}: sight_range > 0");

        for &ab_id in &unit.abilities {
            assert!(
                pack.registry.ability(ab_id).is_some(),
                "{slug}: dangling ability ID {ab_id:?}"
            );
        }

        if unit.weapons.is_empty() {
            assert!(
                unarmed_expected.contains(&slug),
                "unexpected unarmed unit '{slug}' — verify missing weapon link!"
            );
            continue;
        }

        armed_count += 1;
        for &wid in &unit.weapons {
            let w = pack
                .registry
                .weapon(wid)
                .unwrap_or_else(|| panic!("{slug}: dangling weapon ID {wid:?}"));
            assert!(w.damage > 0, "{slug} weapon {}: damage <= 0", w.code_name);
            assert!(
                w.range > Fixed::ZERO,
                "{slug} weapon {}: range <= 0",
                w.code_name
            );
            assert!(
                w.reload_ticks > 0,
                "{slug} weapon {}: reload_ticks == 0",
                w.code_name
            );
            assert!(
                !w.can_target_domains.is_empty(),
                "{slug} weapon {}: empty can_target_domains",
                w.code_name
            );
        }

        if unit.weapons.len() >= 2 {
            if let Some(turrets) = pack.unit_turrets.get(&unit.id) {
                multi_turret_units += 1;
                assert!(
                    turrets.len() >= unit.weapons.len(),
                    "multi-weapon unit '{slug}' turret count ({}) < weapon count ({})",
                    turrets.len(),
                    unit.weapons.len()
                );
                for &wid in &unit.weapons {
                    let mounted_surface = turrets.iter().any(|t| t.weapon == wid);
                    let mounted_submerged = unit.traits.turrets.iter().any(|t| {
                        t.submerged_weapon_index
                            .and_then(|idx| unit.weapons.get(idx).copied())
                            == Some(wid)
                    });
                    assert!(
                        mounted_surface || mounted_submerged,
                        "{slug}: weapon {wid:?} not mounted on any turret"
                    );
                }
                for t in turrets {
                    assert!(
                        unit.weapons.contains(&t.weapon),
                        "{slug}: turret '{}' mounts unknown weapon {:?}",
                        t.name,
                        t.weapon
                    );
                    if !t.slave.unwrap_or(false) {
                        assert!(t.turn_rate_per_tick > 0, "{slug}: turret turn_rate == 0");
                    }
                    assert!(
                        t.recoil_distance >= Fixed::ZERO,
                        "{slug}: turret recoil_distance < 0"
                    );
                }
            } else {
                assert!(
                    coaxial_multi_weapon_allowed.contains(&slug),
                    "multi-weapon unit '{slug}' missing [[units.turrets]]"
                );
            }
        }
    }

    assert_eq!(armed_count + unarmed_expected.len(), 121);
    assert!(
        multi_turret_units >= 12,
        "expected >= 12 multi-turret units with full [[units.turrets]] definitions, found {multi_turret_units}"
    );

    // Verify Modular Spider: 0 innate guns, 6 destructible module slots, all 16 module actions + reclaim + blink.
    let spider = pack
        .registry
        .unit_by_code_name("modular_spider")
        .expect("core:modular_spider must exist");
    assert_eq!(spider.cost_credits, 90_000);
    assert_eq!(spider.max_hp, 10_000);
    assert_eq!(spider.max_shield, 5_000);
    assert!(
        spider.weapons.is_empty(),
        "modular_spider starts with 0 innate guns"
    );
    assert_eq!(spider.traits.max_module_slots, Some(6));
    assert_eq!(spider.traits.over_cliff, Some(true));
    assert_eq!(spider.traits.nuke_on_death, Some(true));
    let expected_modular_module_abilities = [
        "core:modular_install_small_gun",
        "core:modular_upgrade_small_gun_t2",
        "core:modular_install_turret",
        "core:modular_upgrade_turret_t2",
        "core:modular_install_artillery",
        "core:modular_install_lightning",
        "core:modular_install_aa_turret",
        "core:modular_upgrade_aa_turret_t2",
        "core:modular_upgrade_aa_flak",
        "core:modular_install_fabricator",
        "core:modular_upgrade_fabricator_t2",
        "core:modular_install_shield_gen",
        "core:modular_install_laser_defense",
        "core:modular_install_anti_nuke",
        "core:modular_install_speed",
        "core:modular_install_blink",
    ];
    assert_eq!(expected_modular_module_abilities.len(), 16);
    for ab_name in expected_modular_module_abilities {
        let ab_id = pack.ability_ids_by_name[ab_name];
        assert!(
            spider.abilities.contains(&ab_id),
            "modular_spider missing module ability '{ab_name}'"
        );
    }
    assert!(
        spider
            .abilities
            .contains(&pack.ability_ids_by_name["core:modular_reclaim_slot"])
    );
    assert!(
        spider
            .abilities
            .contains(&pack.ability_ids_by_name["core:modular_blink"])
    );
    assert_eq!(spider.abilities.len(), 18);

    // Verify playable spawned `robot_crab` + exact 6 sandbox-only units.
    let crab = pack
        .registry
        .unit_by_code_name("robot_crab")
        .expect("core:robot_crab must exist");
    assert_eq!(crab.move_domain, MoveDomain::Amphibious);
    assert_eq!(crab.traits.over_cliff, Some(true));
    assert_eq!(crab.traits.starter_unit_only, Some(true));
    assert_eq!(crab.traits.sandbox_only, None);
    assert_eq!(crab.traits.max_energy, Some(Fixed::ONE));
    assert!(
        crab.traits
            .energy_regen_per_sec
            .is_some_and(|r| r < Fixed::ZERO),
        "robot_crab must bake negative energy_regen for timed lifetime decay"
    );
    assert_eq!(crab.weapons.len(), 1);

    let expected_sandbox: &[&str] = &[
        "flying_mech",
        "laboratory",
        "mega_tank",
        "supply_depot",
        "supply_depot_t2",
        "tank_destroyer",
        "wall_v",
    ];
    let mut actual_sandbox: Vec<&str> = pack
        .registry
        .units
        .iter()
        .filter(|u| u.traits.sandbox_only == Some(true))
        .map(|u| {
            u.code_name
                .rsplit_once(':')
                .map_or(u.code_name.as_str(), |(_, tail)| tail)
        })
        .collect();
    actual_sandbox.sort_unstable();
    assert_eq!(actual_sandbox, expected_sandbox);
    let supply_depot = pack
        .registry
        .unit_by_code_name("supply_depot")
        .expect("core:supply_depot must exist");
    let supply_depot_t2 = pack
        .registry
        .unit_by_code_name("supply_depot_t2")
        .expect("core:supply_depot_t2 must exist");
    assert!(supply_depot.traits.upgrade_to.contains(&supply_depot_t2.id));
    assert_eq!(supply_depot_t2.traits.is_structure, Some(true));
    assert_eq!(supply_depot_t2.traits.sandbox_only, Some(true));

    let flying_mech = pack
        .registry
        .unit_by_code_name("flying_mech")
        .expect("core:flying_mech must exist");
    assert!(
        flying_mech
            .abilities
            .contains(&pack.ability_ids_by_name["core:flying_mech_transform"]),
        "flying_mech must include core:flying_mech_transform ability"
    );

    // Verify Stage 16A proto fields baked cleanly from mods/core TOML.
    let cc = pack
        .registry
        .unit_by_code_name("command_center")
        .expect("core:command_center must exist");
    assert_eq!(cc.traits.max_damage_per_hit, Some(2_500));

    let ff = pack
        .registry
        .unit_by_code_name("flying_fortress")
        .expect("core:flying_fortress must exist");
    assert_eq!(ff.traits.land_on_ground, Some(true));
    assert_eq!(ff.traits.turrets.len(), 2);

    let carrier = pack
        .registry
        .unit_by_code_name("carrier")
        .expect("core:carrier must exist");
    let starboard = carrier
        .traits
        .turrets
        .iter()
        .find(|t| t.name == "starboard_plasma")
        .expect("carrier starboard_plasma turret");
    let port = carrier
        .traits
        .turrets
        .iter()
        .find(|t| t.name == "port_plasma")
        .expect("carrier port_plasma turret");
    assert_eq!(starboard.idle_angle_deg, 90);
    assert_eq!(starboard.arc_degrees, Some(240));
    assert_eq!(port.idle_angle_deg, -90);
    assert_eq!(port.arc_degrees, Some(240));
    let carrier_mod_turrets = &pack.unit_turrets[&carrier.id];
    assert_eq!(
        carrier_mod_turrets
            .iter()
            .find(|t| t.name == "starboard_plasma")
            .expect("unit_turrets starboard_plasma")
            .idle_angle_deg,
        90
    );
    assert_eq!(
        carrier_mod_turrets
            .iter()
            .find(|t| t.name == "port_plasma")
            .expect("unit_turrets port_plasma")
            .idle_angle_deg,
        -90
    );

    for torp_name in [
        "combat_engineer_torpedo",
        "bomber_torpedo",
        "missile_ship_torpedo",
        "heavy_battleship_torpedo",
        "carrier_torpedo",
    ] {
        let w = pack
            .registry
            .weapon_by_code_name(torp_name)
            .unwrap_or_else(|| panic!("missing torpedo weapon '{torp_name}'"));
        assert_eq!(
            w.traits.submerged_target_only,
            Some(true),
            "{torp_name} must bake submerged_target_only = Some(true)"
        );
    }
    let lab = pack
        .registry
        .unit_by_code_name("laboratory")
        .expect("core:laboratory must exist");
    assert_eq!(lab.traits.is_structure, Some(true));
    assert_eq!(lab.traits.nuke_on_death, Some(true));

    // Verify baked weapon trait fields in mods/core.
    for lightning_name in [
        "lightning_turret_t1_lightning",
        "lightning_turret_t2_lightning",
        "modular_lightning",
    ] {
        let w = pack
            .registry
            .weapon_by_code_name(lightning_name)
            .unwrap_or_else(|| panic!("missing weapon '{lightning_name}'"));
        assert_eq!(
            w.traits.shield_defection_mult_pct,
            Some(10),
            "{lightning_name} must bake 0.1x (10%) shield_defection_mult_pct"
        );
    }
    let hovertank_main = pack
        .registry
        .weapon_by_code_name("support_hovertank_main")
        .expect("support_hovertank_main must exist");
    assert_eq!(hovertank_main.traits.splash_damage, Some(160));
    assert_eq!(hovertank_main.traits.deflection_cost, None);
    let bomber_payload = pack
        .registry
        .weapon_by_code_name("bomber_payload")
        .expect("bomber_payload must exist");
    assert_eq!(bomber_payload.traits.deflection_cost, Some(3));
    let bomber_torpedo = pack
        .registry
        .weapon_by_code_name("bomber_torpedo")
        .expect("bomber_torpedo must exist");
    assert_eq!(bomber_torpedo.traits.deflection_cost, Some(3));
    assert_eq!(bomber_torpedo.traits.submerged_target_only, Some(true));
    let heavy_missile_ship_cannon = pack
        .registry
        .weapon_by_code_name("heavy_missile_ship_cannon")
        .expect("heavy_missile_ship_cannon must exist");
    assert_eq!(heavy_missile_ship_cannon.traits.splash_damage, Some(180));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies both simultaneous HQ death orderings plus sequential control"
)]
fn hq_hooks_leave_both_death_orderings_and_sequential_results_to_engine() {
    let root = repo_root();
    let modes_src = fs::read_to_string(root.join("mods/core/scripts/game_modes.luau"))
        .expect("read mods/core/scripts/game_modes.luau");

    // Test BOTH death orderings on the exact same tick (Team 0 then Team 1, and Team 1 then Team 0).
    for reverse_order in [false, true] {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed: 1211,
            ..LuauRuntimeConfig::default()
        })
        .expect("init LuauRuntime");
        rt.load_mod_script("core_modes", &modes_src)
            .expect("load game_modes.luau");
        rt.load_mod_script(
            "cfg",
            "rw.state.mode_active = 'hq_assassination'; rw.state.hq_unit_type_id = 22;",
        )
        .expect("configure mode");

        let mut bridge = CoreTestBridge::new();
        bridge.tick = Tick(1);
        rt.dispatch_spawn(
            &bridge,
            SpawnEvent {
                unit: UnitId::new(1, 0),
                unit_type: UnitTypeId(22),
                team: TeamId(0),
                position: Vec2Fx::from_ints(10, 10),
            },
        );
        rt.dispatch_spawn(
            &bridge,
            SpawnEvent {
                unit: UnitId::new(3, 0),
                unit_type: UnitTypeId(22),
                team: TeamId(1),
                position: Vec2Fx::from_ints(22, 10),
            },
        );

        // Both HQs killed on the exact same tick (e.g. shared nuclear blast at Tick(120)).
        bridge.tick = Tick(120);
        let d0 = DeathEvent {
            unit: UnitId::new(1, 0),
            unit_type: UnitTypeId(22),
            team: TeamId(0),
            killer: None,
            position: Vec2Fx::from_ints(10, 10),
        };
        let d1 = DeathEvent {
            unit: UnitId::new(3, 0),
            unit_type: UnitTypeId(22),
            team: TeamId(1),
            killer: None,
            position: Vec2Fx::from_ints(22, 10),
        };
        let (first, second) = if reverse_order { (d1, d0) } else { (d0, d1) };
        let r1 = rt.dispatch_death(&bridge, first);
        let r2 = rt.dispatch_death(&bridge, second);
        assert!(r1.errors.is_empty());
        assert!(r2.errors.is_empty());
        assert_eq!(
            r1.mutations.len(),
            0,
            "unexpected script mutations: {:?}",
            r1.mutations
        );
        assert_eq!(
            r2.mutations.len(),
            0,
            "unexpected script mutations: {:?}",
            r2.mutations
        );
    }

    // Separate death events must also leave the outcome entirely to the engine.
    let mut rt_seq = LuauRuntime::new(LuauRuntimeConfig {
        seed: 1212,
        ..LuauRuntimeConfig::default()
    })
    .expect("init LuauRuntime");
    rt_seq
        .load_mod_script("core_modes", &modes_src)
        .expect("load game_modes.luau");
    rt_seq
        .load_mod_script(
            "cfg",
            "rw.state.mode_active = 'hq_assassination'; rw.state.hq_unit_type_id = 22;",
        )
        .expect("configure mode");
    let mut bridge = CoreTestBridge::new();
    bridge.tick = Tick(1);
    rt_seq.dispatch_spawn(
        &bridge,
        SpawnEvent {
            unit: UnitId::new(1, 0),
            unit_type: UnitTypeId(22),
            team: TeamId(0),
            position: Vec2Fx::from_ints(10, 10),
        },
    );
    rt_seq.dispatch_spawn(
        &bridge,
        SpawnEvent {
            unit: UnitId::new(3, 0),
            unit_type: UnitTypeId(22),
            team: TeamId(1),
            position: Vec2Fx::from_ints(22, 10),
        },
    );
    bridge.tick = Tick(120);
    let report = rt_seq.dispatch_death(
        &bridge,
        DeathEvent {
            unit: UnitId::new(3, 0),
            unit_type: UnitTypeId(22),
            team: TeamId(1),
            killer: None,
            position: Vec2Fx::from_ints(22, 10),
        },
    );
    assert!(report.errors.is_empty());
    assert_eq!(
        report.mutations.len(),
        0,
        "unexpected script mutations: {:?}",
        report.mutations
    );
    bridge.tick = Tick(240);
    let report = rt_seq.dispatch_death(
        &bridge,
        DeathEvent {
            unit: UnitId::new(1, 0),
            unit_type: UnitTypeId(22),
            team: TeamId(0),
            killer: None,
            position: Vec2Fx::from_ints(10, 10),
        },
    );
    assert!(report.errors.is_empty());
    assert_eq!(
        report.mutations.len(),
        0,
        "unexpected script mutations: {:?}",
        report.mutations
    );
}

#[test]
fn wave12_bug12_core_abilities_dense_radius_over_510_units_caps_cleanly() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load");

    let cfg = LuauRuntimeConfig {
        seed: 1212,
        ..LuauRuntimeConfig::default()
    };
    let mut rt_a = LuauRuntime::new(cfg).expect("init A");
    let mut rt_b = LuauRuntime::new(cfg).expect("init B");
    rt_a.load_mod_pack(&pack).expect("load pack A");
    rt_b.load_mod_pack(&pack).expect("load pack B");

    let mut bridge = CoreTestBridge::new();
    bridge.units.clear();
    // Caster at (10, 10) plus 600 friendly allies and 600 enemy targets all inside radius!
    bridge.units.insert(
        UnitId::new(1, 0),
        (
            TeamId(0),
            UnitTypeId(1),
            Vec2Fx::from_ints(10, 10),
            1000,
            500,
        ),
    );
    for i in 2_u32..=601 {
        bridge.units.insert(
            UnitId::new(i, 0),
            (
                TeamId(0),
                UnitTypeId(2),
                Vec2Fx::from_ints(12, 10),
                500,
                100,
            ),
        );
    }
    for i in 1000_u32..1600 {
        bridge.units.insert(
            UnitId::new(i, 0),
            (
                TeamId(1),
                UnitTypeId(2),
                Vec2Fx::from_ints(14, 10),
                500,
                100,
            ),
        );
    }

    // 1. Overcharge Shield with 601 allies in radius must NOT exceed MAX_MUTATIONS_PER_HOOK (512).
    let overcharge_id = pack.ability_ids_by_name["core:overcharge_shield"];
    let oc_ev = AbilityEvent {
        caster: UnitId::new(1, 0),
        team: TeamId(0),
        ability: overcharge_id,
        parameters: pack.registry.ability(overcharge_id).unwrap().parameters(),
        target_point: None,
        target_unit: None,
    };
    let oc_a = rt_a.dispatch_ability(&bridge, oc_ev);
    let oc_b = rt_b.dispatch_ability(&bridge, oc_ev);
    assert!(
        oc_a.errors.is_empty(),
        "overcharge_shield aborted on >510 units: {:?}",
        oc_a.errors
    );
    assert_eq!(oc_a.mutations, oc_b.mutations);
    assert!(
        matches!(&oc_a.mutations[..], [ModMutation::EmitNotification { title, .. }] if title == "OVERCHARGE")
    );

    // 2. EMP Pulse with 600 enemies in radius must NOT exceed MAX_MUTATIONS_PER_HOOK (512).
    let emp_id = pack.ability_ids_by_name["core:emp_pulse"];
    let emp_ev = AbilityEvent {
        caster: UnitId::new(1, 0),
        team: TeamId(0),
        ability: emp_id,
        parameters: pack.registry.ability(emp_id).unwrap().parameters(),
        target_point: Some(Vec2Fx::from_ints(14, 10)),
        target_unit: None,
    };
    let emp_a = rt_a.dispatch_ability(&bridge, emp_ev);
    let emp_b = rt_b.dispatch_ability(&bridge, emp_ev);
    assert!(
        emp_a.errors.is_empty(),
        "emp_pulse aborted on >510 units: {:?}",
        emp_a.errors
    );
    assert_eq!(emp_a.mutations, emp_b.mutations);
    assert!(
        matches!(&emp_a.mutations[..], [ModMutation::EmitNotification { title, .. }] if title == "EMP PULSE")
    );
    assert_eq!(rt_a.mod_state_hash(), rt_b.mod_state_hash());
}

#[test]
fn w13_fow_self_spotting_sight_radii_and_declarative_toml_radar_stealth_traits() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("core mod must load cleanly");

    // 1. Key calibrated fog-of-war sight radii match expected values.
    let expected_sights: &[(&str, f64)] = &[
        ("command_center", 20.0),
        ("artillery_turret_t1", 20.0),
        ("artillery_turret_t2", 26.0),
        ("aa_missile_tank", 20.0),
        ("plasma_mech", 20.0),
        ("spy_drone", 20.0),
        ("modular_spider", 19.0),
        ("robot_crab", 22.0),
        ("nautilus", 24.0),
        ("watch_tower_t1", 34.0),
        ("watch_tower_t2", 44.0),
    ];
    for &(slug, expected_sight) in expected_sights {
        let u = pack
            .registry
            .unit_by_code_name(slug)
            .unwrap_or_else(|| panic!("missing core unit '{slug}'"));
        assert!(
            (u.sight_range.to_f64() - expected_sight).abs() < 0.05,
            "{slug}: expected sight_range={expected_sight}, got {}",
            u.sight_range.to_f64()
        );
    }

    // 2. All recon/radar/detector units must declare radar_range & detects_stealth_range directly in TOML traits.
    let expected_detectors: &[(&str, Option<f64>, f64)] = &[
        ("command_center", None, 12.0),
        ("combat_engineer", None, 14.0),
        ("watch_tower_t1", Some(42.0), 22.0),
        ("watch_tower_t2", Some(54.0), 30.0),
        ("nautilus", None, 14.0),
        ("attack_submarine", None, 12.0),
        ("heavy_sub", None, 12.0),
        ("underwater_probe", None, 12.0),
        ("carrier", None, 16.0),
    ];
    for &(slug, exp_radar, exp_detect) in expected_detectors {
        let u = pack
            .registry
            .unit_by_code_name(slug)
            .unwrap_or_else(|| panic!("missing detector unit '{slug}'"));
        assert_eq!(
            u.traits.detects_stealth_range.map(Fixed::to_f64),
            Some(exp_detect),
            "{slug}: expected TOML detects_stealth_range={exp_detect}"
        );
        assert_eq!(
            u.traits.radar_range.map(Fixed::to_f64),
            exp_radar,
            "{slug}: expected TOML radar_range={exp_radar:?}"
        );
    }

    // 3. GameModeDraft supports explicit 3-way `fog_mode` ("none", "regular", "los").
    let mut reg_draft = rw_modding::GameModeDraft {
        code_name: String::from("test:classic_fog"),
        source_mod: String::from("test"),
        display_name: Some(String::from("Classic Fog")),
        description: String::new(),
        starting_credits: 4_000,
        income_multiplier_pct: 100,
        fog_of_war: true,
        fog_mode: Some(String::from("regular")),
        nukes_enabled: true,
        max_players: 4,
        tech_level_cap: 3,
        win_condition: String::from("all_factories_and_builders"),
        extra_rules: std::collections::BTreeMap::new(),
        is_sandbox: None,
        allow_nukes: None,
        experimental_wars: None,
        allow_no_hq_start: false,
    };
    let reg_baked = rw_modding::schema::bake_game_mode(&reg_draft).expect("bake regular fog mode");
    assert_eq!(reg_baked.fog_mode, Some(rw_types::FogMode::Regular));
    assert_eq!(reg_baked.effective_fog_mode(), rw_types::FogMode::Regular);
    assert!(reg_baked.fog_of_war);

    reg_draft.fog_mode = Some(String::from("none"));
    let none_baked = rw_modding::schema::bake_game_mode(&reg_draft).expect("bake none fog mode");
    assert_eq!(none_baked.effective_fog_mode(), rw_types::FogMode::None);
    assert!(!none_baked.fog_of_war);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all Stage 17A core content updates across mods/core and units_roster.toml"
)]
fn w17_stage17a_core_content_parity_sync() {
    let root = repo_root();
    let pack = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("mods/core must load cleanly");

    // 1. Reinforced Extractor cost ($3000 upgrade / $9100 cumulative).
    let ext_reinf = pack
        .registry
        .unit_by_code_name("extractor_reinforced")
        .expect("core:extractor_reinforced");
    assert_eq!(ext_reinf.cost_credits, 3_000);
    assert_eq!(ext_reinf.traits.cumulative_cost, Some(9_100));

    // 2. Nautilus stats + roster Anti-Nuke spec ($6000, max 4, 2000t, 55t/25t).
    let nautilus = pack
        .registry
        .unit_by_code_name("nautilus")
        .expect("core:nautilus");
    assert_eq!(nautilus.traits.can_submerge, Some(true));
    assert_eq!(nautilus.traits.transport_capacity, Some(3));
    assert!((nautilus.radius.to_f64() - 1.80).abs() < 0.01);
    let roster_src = fs::read_to_string(root.join("tests/parity/specs/units_roster.toml"))
        .expect("read units_roster.toml");
    let roster: toml::Value = toml::from_str(&roster_src).expect("parse units_roster.toml");
    let naut_spec = roster["entities"]["nautilus"]
        .as_table()
        .expect("nautilus spec table");
    assert_eq!(
        naut_spec
            .get("can_build_anti_nukes")
            .and_then(toml::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        naut_spec
            .get("anti_nuke_cost")
            .and_then(toml::Value::as_integer),
        Some(6_000)
    );
    assert_eq!(
        naut_spec
            .get("anti_nuke_max_stored")
            .and_then(toml::Value::as_integer),
        Some(4)
    );

    // 3. Flying Mech spawns landed (MoveDomain::Land, 0.60 speed, 1.25 radius).
    let flying_mech = pack
        .registry
        .unit_by_code_name("flying_mech")
        .expect("core:flying_mech");
    assert_eq!(flying_mech.move_domain, MoveDomain::Land);
    assert!((flying_mech.move_speed.to_f64() - 0.60).abs() < 0.01);
    assert!((flying_mech.radius.to_f64() - 1.25).abs() < 0.01);

    // 4. Combat Engineer & Mech Engineer parity (12 HP/s repair, water torpedo gate, auto_repair_aura).
    let combat_eng = pack
        .registry
        .unit_by_code_name("combat_engineer")
        .expect("core:combat_engineer");
    assert_eq!(
        combat_eng.traits.repair_per_sec.map(Fixed::to_f64),
        Some(12.0)
    );
    let ce_torp = pack
        .registry
        .weapon_by_code_name("combat_engineer_torpedo")
        .expect("core:combat_engineer_torpedo");
    assert_eq!(ce_torp.traits.requires_shooter_in_water, Some(true));

    let mech_eng = pack
        .registry
        .unit_by_code_name("mech_engineer")
        .expect("core:mech_engineer");
    assert_eq!(mech_eng.traits.auto_repair_aura, Some(true));
    assert_eq!(
        mech_eng.traits.repair_per_sec.map(Fixed::to_f64),
        Some(18.0)
    );

    // 5. Flame Mech unconstrained 360-degree nonshooting torso pivot + twin ±45-degree (`limitingAngle: 45` = 90-degree total arc) slave flamers.
    let flame_mech = pack
        .registry
        .unit_by_code_name("flame_mech")
        .expect("core:flame_mech");
    assert_eq!(flame_mech.traits.turrets.len(), 3);
    assert_eq!(
        flame_mech.traits.turrets[0].arc_degrees, None,
        "flame_mech torso_pivot must rotate 360 degrees without hull-arc restriction"
    );
    for turret in &flame_mech.traits.turrets[1..] {
        assert_eq!(
            turret.arc_degrees,
            Some(90),
            "flame_mech slave turret '{}' must have 90-deg total (±45-deg limitingAngle) forward arc",
            turret.name
        );
    }

    // 6. Exact RW shootDelay reloads (paired with warmup_ticks in specs.rs), fire_bee_missile ballistic parity, and build times.
    assert_eq!(
        pack.registry
            .weapon_by_code_name("lightning_turret_t1_lightning")
            .expect("lightning_turret_t1_lightning")
            .reload_ticks,
        120
    );
    assert_eq!(
        pack.registry
            .weapon_by_code_name("lightning_turret_t2_lightning")
            .expect("lightning_turret_t2_lightning")
            .reload_ticks,
        84
    );
    assert_eq!(
        pack.registry
            .weapon_by_code_name("support_hovertank_main")
            .expect("support_hovertank_main")
            .reload_ticks,
        110
    );
    assert_eq!(
        pack.registry
            .weapon_by_code_name("modular_lightning")
            .expect("modular_lightning")
            .reload_ticks,
        120
    );
    let mod_arty = pack
        .registry
        .weapon_by_code_name("modular_artillery")
        .expect("modular_artillery");
    assert_eq!(mod_arty.damage, 190);
    assert_eq!(mod_arty.traits.splash_damage, None);
    assert_eq!(mod_arty.splash_radius, Fixed::ZERO);
    assert_eq!(mod_arty.reload_ticks, 110);

    let fire_bee = pack
        .registry
        .weapon_by_code_name("fire_bee_missile")
        .expect("fire_bee_missile");
    assert_eq!(fire_bee.kind, rw_types::ProjectileKind::Ballistic);
    assert_eq!(fire_bee.damage, 45);
    assert!((fire_bee.splash_radius.to_f64() - 2.0).abs() < 0.01);
    assert!((fire_bee.projectile_speed.to_f64() - 7.8).abs() < 0.01);
    assert_eq!(fire_bee.traits.is_flame, Some(true));
    assert_eq!(fire_bee.traits.deflectable, Some(true));

    // Stage 18A weapon & unit radius checks.
    let heavy_arty_w = pack
        .registry
        .weapon_by_code_name("heavy_artillery_artillery")
        .expect("heavy_artillery_artillery");
    assert_eq!(heavy_arty_w.damage, 1);
    assert_eq!(heavy_arty_w.traits.splash_damage, Some(110));
    assert!((heavy_arty_w.splash_radius.to_f64() - 2.75).abs() < 0.01);

    let flying_mech_rifle = pack
        .registry
        .weapon_by_code_name("flying_mech_rifle")
        .expect("flying_mech_rifle");
    assert_eq!(flying_mech_rifle.traits.energy_per_shot, None);

    let probe_torp = pack
        .registry
        .weapon_by_code_name("underwater_probe_torpedo")
        .expect("underwater_probe_torpedo");
    assert_eq!(probe_torp.kind, rw_types::ProjectileKind::Homing);
    assert!((probe_torp.projectile_speed.to_f64() - 4.8).abs() < 0.01);

    for (slug, expected_radius) in [
        ("turret_t1", 0.80),
        ("extractor_t1", 0.90),
        ("mech_factory_t1", 1.75),
        ("command_center", 1.50),
        ("laser_defense_t1", 0.95),
        ("dropship", 1.00),
        ("amphibious_jet", 0.60),
        ("builder", 0.50),
        ("shielded_hovertank", 1.50),
        ("supply_depot", 1.00),
        ("wall_v", 0.75),
    ] {
        let u = pack
            .registry
            .unit_by_code_name(slug)
            .unwrap_or_else(|| panic!("missing unit '{slug}'"));
        assert!(
            (u.radius.to_f64() - expected_radius).abs() < 0.01,
            "{slug}: expected Stage 18A radius {expected_radius}, got {}",
            u.radius.to_f64()
        );
    }

    assert_eq!(
        pack.registry
            .weapon_by_code_name("mega_tank_aa")
            .expect("mega_tank_aa")
            .reload_ticks,
        70
    );
    assert_eq!(
        pack.registry
            .weapon_by_code_name("missile_ship_torpedo")
            .expect("missile_ship_torpedo")
            .reload_ticks,
        170
    );
    assert_eq!(
        pack.registry
            .unit_by_code_name("aa_turret_t1")
            .expect("aa_turret_t1")
            .build_time_ticks,
        seconds_to_ticks(20.83, "aa_turret_t1").expect("aa_turret_t1 build time")
    );
    assert_eq!(
        pack.registry
            .unit_by_code_name("robot_crab")
            .expect("robot_crab")
            .build_time_ticks,
        seconds_to_ticks(8.33, "robot_crab").expect("robot_crab build time")
    );

    // 7. Generated typedefs include `friendly_fire: boolean?` and match `mods/core/rusty_warfare.d.luau`.
    let typedefs = generate_luau_typedefs();
    assert!(typedefs.contains("friendly_fire: boolean?,"));
    let on_disk = fs::read_to_string(root.join("mods/core/rusty_warfare.d.luau"))
        .expect("read mods/core/rusty_warfare.d.luau");
    assert_eq!(on_disk, typedefs);
}

#[test]
fn rc3339_bind_mod_pack_names_preserves_seeded_mode_schedule() {
    let root = repo_root();
    let pack = ModLoader::new().load_directory(&root.join("mods")).unwrap();
    let bridge = CoreTestBridge::new();
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 3339,
        ..LuauRuntimeConfig::default()
    })
    .expect("init schedule LuauRuntime");
    rt.load_mod_pack(&pack).expect("load core mod pack");
    rt.seed_game_mode_state("standard_skirmish")
        .expect("seed standard_skirmish");
    rt.load_mod_script(
        "custom_mode_mutator",
        "rw.state.mode_active = 'income_wars'",
    )
    .expect("mutate mode_active");
    rt.bind_mod_pack_names(&pack);
    let tick_rep = rt.dispatch_tick(&bridge, Tick(701));
    assert!(
        tick_rep
            .mutations
            .iter()
            .all(|m| !matches!(m, ModMutation::GiveCredits { .. })),
        "name rebind must preserve seeded standard_skirmish schedule instead of firing income_wars dividends: {:?}",
        tick_rep.mutations
    );
}

#[test]
fn p3dm007_core_nautilus_authors_six_articulated_walker_legs_in_work_toml() {
    let root = repo_root();
    let raw = fs::read_to_string(root.join("mods/core/data/work.toml"))
        .expect("read mods/core/data/work.toml");
    let doc: toml::Table = toml::from_str(&raw).expect("parse work.toml");
    let nautilus = doc
        .get("core:nautilus")
        .and_then(toml::Value::as_table)
        .expect("core:nautilus table in work.toml");
    let limbs = nautilus
        .get("rig")
        .and_then(toml::Value::as_table)
        .and_then(|rig| rig.get("limbs"))
        .and_then(toml::Value::as_table)
        .expect("core:nautilus rig.limbs table");

    assert_eq!(limbs.len(), 6, "core:nautilus must define exactly 6 legs");
    let expected = [
        ("leg1", -20.0, 0.0, None),
        ("leg2", 20.0, 0.0, Some(1)),
        ("leg3", -20.0, 34.0, Some(1)),
        ("leg4", 20.0, 34.0, Some(1)),
        ("leg5", -14.0, -25.0, Some(1)),
        ("leg6", 14.0, -25.0, Some(1)),
    ];
    for (name, exp_x, exp_y, exp_copy) in expected {
        let leg = limbs
            .get(name)
            .and_then(toml::Value::as_table)
            .unwrap_or_else(|| panic!("missing core:nautilus rig.limbs.{name}"));
        assert_eq!(leg.get("x").and_then(toml::Value::as_float), Some(exp_x));
        assert_eq!(leg.get("y").and_then(toml::Value::as_float), Some(exp_y));
        assert_eq!(
            leg.get("copy_from").and_then(toml::Value::as_integer),
            exp_copy
        );
    }
    let leg1 = limbs.get("leg1").and_then(toml::Value::as_table).unwrap();
    assert_eq!(leg1.get("speed").and_then(toml::Value::as_float), Some(1.5));
    assert_eq!(
        leg1.get("reset_angle").and_then(toml::Value::as_float),
        Some(20.0)
    );
    assert_eq!(leg1.get("hold").and_then(toml::Value::as_float), Some(10.0));
    assert_eq!(
        leg1.get("neighbor_hold").and_then(toml::Value::as_float),
        Some(20.0)
    );
}
