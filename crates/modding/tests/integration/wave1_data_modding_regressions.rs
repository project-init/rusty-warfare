//! Wave 1 regression tests for data, types, and modding audit fixes (`DA-001`..`DA-023`).

#![expect(
    clippy::expect_used,
    reason = "regression tests assert exact parsed values and error variants"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_modding::schema::{bake_game_mode, bake_unit_with_units};
use rw_modding::{
    AntiNukeSpecDraft, GameModeDraft, LuauRuntimeConfig, ModError, ModLoader, NukeSpecDraft,
    PrototypeDrafts, apply_luau_patch, parse_manifest_toml,
};
use rw_types::{CargoMovement, CargoPolicyProto, UnitTypeId, WeaponId};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(prefix: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), seq));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn write_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, bytes).expect("write test file");
}

fn minimal_valid_wav() -> Vec<u8> {
    // 16-bit PCM mono 22050 Hz WAV with 4 sample bytes (2 samples of silence).
    let mut out = Vec::with_capacity(48);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&40_u32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&22_050_u32.to_le_bytes());
    out.extend_from_slice(&44_100_u32.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&4_u32.to_le_bytes());
    out.extend_from_slice(&[0_u8; 4]);
    out
}

fn minimal_valid_png() -> Vec<u8> {
    // Standard 1x1 RGBA PNG header+IDAT+IEND.
    vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0B, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x60,
        0x00, 0x02, 0x00, 0x00, 0x05, 0x00, 0x01, 0x7A, 0x5E, 0xAB, 0x3F, 0x00, 0x00, 0x00, 0x00,
        0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ]
}

#[test]
fn da001_da007_da013_da015_core_unit_data_parity_regressions() {
    let pack = ModLoader::new()
        .load_directory(&repo_root().join("mods"))
        .expect("load core mod");

    // DA-001: support_hovertank and carrier must NOT reclaim.
    for code in ["core:support_hovertank", "core:carrier"] {
        let u = pack.registry.unit_by_code_name(code).expect(code);
        assert_eq!(
            u.traits.can_reclaim,
            Some(false),
            "{code} must forbid reclaiming"
        );
    }

    // DA-007 & P4DM-006: All 13 fixed-firing classic bug units (8 armed + 5 support/mobile)
    // must set is_fixed_firing = true.
    for code in [
        "core:bug_melee_small",
        "core:bug_melee",
        "core:bug_ranged",
        "core:bug_bee",
        "core:bug_wasp",
        "core:bug_melee_large",
        "core:bug_ranged_t2",
        "core:bug_melee_t31",
        "core:bug_spore",
        "core:bug_fly",
        "core:bug_pickup",
        "core:bug_generator_n",
        "core:bug_generator_n_t2",
    ] {
        let u = pack.registry.unit_by_code_name(code).expect(code);
        assert_eq!(
            u.traits.is_fixed_firing,
            Some(true),
            "{code} must set is_fixed_firing = true"
        );
    }

    // P4DM-005: modular_spider explicitly authors max_attack_range_px and turret_multi_targeting.
    let spider = pack
        .registry
        .unit_by_code_name("core:modular_spider")
        .expect("modular_spider");
    assert_eq!(spider.traits.max_attack_range_px, Some(290.0));
    assert_eq!(spider.traits.turret_multi_targeting, Some(true));

    // P4DM-006: nuke_launcher main turret sets can_shoot = false (launches via ability only).
    let nuke_silo = pack
        .registry
        .unit_by_code_name("core:nuke_launcher")
        .expect("nuke_launcher");
    assert_eq!(nuke_silo.traits.turrets.len(), 1);
    assert_eq!(nuke_silo.traits.turrets[0].can_shoot, Some(false));

    // DA-013: T2-exclusive gunship and heavy_hovertank must have tech_tier = 2.
    for code in ["core:gunship", "core:heavy_hovertank"] {
        let u = pack.registry.unit_by_code_name(code).expect(code);
        assert_eq!(
            u.traits.tech_tier,
            Some(2),
            "{code} must have tech_tier = 2"
        );
        assert_eq!(
            u.traits.tech_level,
            Some(2),
            "{code} must have tech_level = 2"
        );
    }

    // DA-015: No core unit uses synthetic transport_slot_cost = 99; carrier uses 5.
    for u in &pack.registry.units {
        assert_ne!(
            u.traits.transport_slot_cost,
            Some(99),
            "{} must not use synthetic transport_slot_cost = 99 sentinel",
            u.code_name
        );
    }
    let carrier = pack
        .registry
        .unit_by_code_name("core:carrier")
        .expect("carrier");
    assert_eq!(carrier.traits.transport_slot_cost, Some(5));
}

#[test]
fn da002_da014_work_toml_flying_mech_air_form_and_nautilus_land_motion() {
    let raw = fs::read_to_string(repo_root().join("mods/core/data/work.toml"))
        .expect("read mods/core/data/work.toml");
    let tbl: toml::Value = toml::from_str(&raw).expect("parse work.toml");

    let fm_air = tbl["core:flying_mech"]["air_form"]
        .as_table()
        .expect("core:flying_mech.air_form table");
    assert_eq!(fm_air["reverse_pct"].as_float(), Some(0.0));
    assert_eq!(fm_air["gliding"].as_bool(), Some(false));
    assert_eq!(fm_air["independent_bearing"].as_bool(), Some(false));

    let naut_motion = tbl["core:nautilus"]["motion"]
        .as_table()
        .expect("core:nautilus.motion table");
    assert_eq!(naut_motion["speed_px"].as_float(), Some(0.35));
    assert_eq!(naut_motion["turn_rate_deg"].as_float(), Some(0.5));
    assert_eq!(naut_motion["turn_accel_deg"].as_float(), Some(0.2));
    assert_eq!(naut_motion["accel"].as_float(), Some(0.05));
    assert_eq!(naut_motion["decel"].as_float(), Some(0.05));
}

#[test]
fn da003_da005_game_mode_rules_tech_level_cap_and_survival_roster_helpers() {
    let pack = ModLoader::new()
        .load_directory(&repo_root().join("mods"))
        .expect("load core mod");

    // DA-003: stock modes with tech_level_cap = 3 must propagate 3 (not default 4) in rules().
    let skirmish = pack
        .game_modes
        .iter()
        .find(|m| m.code_name == "core:standard_skirmish")
        .expect("standard_skirmish");
    assert_eq!(skirmish.rules().tech_level_cap, 3);

    // Custom T1-only mode preserves tech_level_cap = 1 directly from GameModeProto::rules().
    let mut draft: GameModeDraft =
        toml::from_str("code_name = 'core:t1_only'\ntech_level_cap = 1\n").expect("draft");
    let mode = bake_game_mode(&draft).expect("bake t1_only");
    assert_eq!(mode.rules().tech_level_cap, 1);

    // DA-005: stock survival exposes typed survival roster helpers and validates malformed rosters.
    let survival = pack
        .game_modes
        .iter()
        .find(|m| m.code_name == "core:survival")
        .expect("survival");
    assert!(
        survival
            .survival_normal_roster()
            .is_some_and(|r| r.contains("core:tank:2.1"))
    );
    assert!(
        survival
            .survival_boss_roster()
            .is_some_and(|r| r.contains("core:experimental_tank:1.0"))
    );

    draft.extra_rules.insert(
        String::from("survival_normal_roster"),
        String::from("core:tank:not_a_number"),
    );
    assert!(
        matches!(bake_game_mode(&draft), Err(ModError::InvalidValue { .. })),
        "malformed survival roster must be rejected during bake_game_mode"
    );
}

#[test]
fn da006_toml_loader_rejects_duplicate_code_names_and_foreign_namespace_hijacking() {
    // 1. Foreign namespace hijacking via TOML must be rejected.
    let root_hijack = temp_dir("rw_da006_hijack");
    write_file(
        &root_hijack.join("core/mod.toml"),
        b"id = 'core'\nname = 'Core'\nversion = '1.0.0'\n",
    );
    write_file(
        &root_hijack.join("core/data/units/units.toml"),
        b"[[units]]\ncode_name = 'tank'\nmax_hp = 200\n",
    );
    write_file(
        &root_hijack.join("evil/mod.toml"),
        b"id = 'evil'\nname = 'Evil'\nversion = '1.0.0'\n[dependencies]\ncore = '>=1.0.0'\n",
    );
    write_file(
        &root_hijack.join("evil/data/units/override.toml"),
        b"[[units]]\ncode_name = 'core:tank'\nmax_hp = 99999\n",
    );

    let err = ModLoader::new()
        .load_directory(&root_hijack)
        .expect_err("foreign namespace TOML override must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("foreign namespace") && msg.contains("data/patches.luau"),
        "expected actionable foreign-namespace error, got: {msg}"
    );
    let _ = fs::remove_dir_all(&root_hijack);

    // 2. Duplicate code_name within the same mod must fail with ModError::DuplicateCodeName.
    let root_dup = temp_dir("rw_da006_dup");
    write_file(
        &root_dup.join("dupm/mod.toml"),
        b"id = 'dupm'\nname = 'Dup'\nversion = '1.0.0'\n",
    );
    write_file(
        &root_dup.join("dupm/data/units/units.toml"),
        b"[[units]]\ncode_name = 'foo'\nmax_hp = 100\n[[units]]\ncode_name = 'foo'\nmax_hp = 200\n",
    );

    let err = ModLoader::new()
        .load_directory(&root_dup)
        .expect_err("duplicate TOML code_name must fail");
    assert!(
        matches!(
            err,
            ModError::DuplicateCodeName {
                kind: "unit",
                ref code_name,
                ..
            } if code_name == "dupm:foo"
        ),
        "expected DuplicateCodeName for dupm:foo, got: {err:?}"
    );
    let _ = fs::remove_dir_all(&root_dup);
}

#[test]
fn da009_patched_sprite_turret_sprite_and_sfx_resolve_against_patching_mod() {
    let root = temp_dir("rw_da009_assets");
    write_file(
        &root.join("core/mod.toml"),
        b"id = 'core'\nname = 'Core'\nversion = '1.0.0'\n",
    );
    write_file(
        &root.join("core/data/weapons/weapons.toml"),
        b"[[weapons]]\ncode_name = 'cannon'\ndamage = 25\nrange = 10.0\nreload_seconds = 1.0\n",
    );
    write_file(
        &root.join("core/data/units/units.toml"),
        br#"
[[units]]
code_name = "tank"
max_hp = 200
weapons = ["cannon"]
[[units.turrets]]
name = "main"
weapon = "cannon"
"#,
    );

    write_file(
        &root.join("hd_pack/mod.toml"),
        b"id = 'hd_pack'\nname = 'HD Pack'\nversion = '1.0.0'\n[dependencies]\ncore = '>=1.0.0'\n",
    );
    write_file(
        &root.join("hd_pack/assets/new_tank.png"),
        &minimal_valid_png(),
    );
    write_file(
        &root.join("hd_pack/assets/new_turret.png"),
        &minimal_valid_png(),
    );
    write_file(
        &root.join("hd_pack/assets/new_cannon.wav"),
        &minimal_valid_wav(),
    );
    write_file(
        &root.join("hd_pack/data/patches.luau"),
        br#"
data.units["core:tank"].visual.sprite = "assets/new_tank.png"
data.units["core:tank"].turrets[1].turret_sprite = "assets/new_turret.png"
data.weapons["core:cannon"].visual.sfx = "assets/new_cannon.wav"
"#,
    );

    let pack = ModLoader::new()
        .load_directory(&root)
        .expect("patched assets must resolve in hd_pack directory");
    let tank_id = pack.unit_ids_by_name["core:tank"];
    let cannon_id = pack.weapon_ids_by_name["core:cannon"];
    assert!(
        pack.unit_sprites
            .get(&tank_id)
            .is_some_and(|p| p.ends_with("hd_pack/assets/new_tank.png")),
        "unit sprite should resolve in hd_pack: {:?}",
        pack.unit_sprites
    );
    assert!(
        pack.turret_sprites
            .get(&(tank_id, String::from("main")))
            .is_some_and(|p| p.ends_with("hd_pack/assets/new_turret.png")),
        "turret sprite should resolve in hd_pack: {:?}",
        pack.turret_sprites
    );
    assert!(
        pack.weapon_sfx
            .get(&cannon_id)
            .is_some_and(|p| p.ends_with("hd_pack/assets/new_cannon.wav")),
        "weapon sfx should resolve in hd_pack: {:?}",
        pack.weapon_sfx
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn da010_patcher_aliases_and_nested_subtable_error_contexts() {
    let mut drafts = PrototypeDrafts::default();
    let mut unit: rw_modding::UnitDraft = toml::from_str(
        r#"
code_name = "core:tank"
source_mod = "core"
max_hp = 200
ui_target_radius_px = 18.0
weapons = ["core:cannon"]
[[turrets]]
name = "main"
weapon = "core:cannon"
"#,
    )
    .expect("unit draft");
    unit.source_mod = String::from("core");
    drafts.units.insert(String::from("core:tank"), unit);

    let mut weapon: rw_modding::WeaponDraft = toml::from_str(
        r#"
code_name = "core:cannon"
source_mod = "core"
damage = 25
range = 12.0
"#,
    )
    .expect("weapon draft");
    weapon.source_mod = String::from("core");
    drafts.weapons.insert(String::from("core:cannon"), weapon);

    // 1. max_range alias on weapon AND ui_target_radius alias overriding existing ui_target_radius_px!
    let mut alias_drafts = drafts.clone();
    apply_luau_patch(
        "mymod",
        r#"
data.weapons["core:cannon"].max_range = 10.5
data.units["core:tank"].ui_target_radius = 25.0
"#,
        &mut alias_drafts,
        LuauRuntimeConfig::default(),
    )
    .expect("max_range and ui_target_radius aliases must succeed");
    assert_eq!(alias_drafts.weapons["core:cannon"].range, 10.5);
    assert_eq!(
        alias_drafts.units["core:tank"].ui_target_radius_px,
        Some(25.0)
    );

    // 2. Nested sub-table error contexts report exact nested path.
    for (script, expected_ctx) in [
        (
            r#"data.units["core:tank"].visual.bogus = 1"#,
            "data.units['core:tank'].visual.bogus",
        ),
        (
            r#"data.units["core:tank"].turrets[1].bogus = 1"#,
            "data.units['core:tank'].turrets[0].bogus",
        ),
        (
            r#"data.weapons["core:cannon"].visual.bogus = 1"#,
            "data.weapons['core:cannon'].visual.bogus",
        ),
        (
            r#"data.units["core:tank"].laser_defense = { radius = 5.0, bogus = 1 }"#,
            "data.units['core:tank'].laser_defense.bogus",
        ),
    ] {
        let mut d = drafts.clone();
        let err = apply_luau_patch("mymod", script, &mut d, LuauRuntimeConfig::default())
            .expect_err("unknown nested field must fail");
        assert!(
            matches!(err, ModError::InvalidValue { ref context, .. } if context == expected_ctx),
            "expected context `{expected_ctx}`, got: {err:?}"
        );
    }
}

#[test]
fn da018_da020_cargo_policy_and_turret_reload_toml_and_luau_roundtrip() {
    let root = temp_dir("rw_da018_cargo");
    write_file(
        &root.join("core/mod.toml"),
        b"id = 'core'\nname = 'Core'\nversion = '1.0.0'\n",
    );
    write_file(
        &root.join("core/data/weapons/weapons.toml"),
        b"[[weapons]]\ncode_name = 'gun'\ndamage = 10\nrange = 8.0\nreload_seconds = 1.0\n",
    );
    write_file(
        &root.join("core/data/units/units.toml"),
        br#"
[[units]]
code_name = "carrier_sub"
max_hp = 500
weapons = ["gun"]
cargo_tags = ["amphib_tag"]
[units.cargo_policy]
required_tags = ["bio"]
movements = ["land", "water"]
block_air_water = false
block_carriers = true
capacity = 6
slot_cost = 2
[units.submerged_cargo_policy]
movements = ["water"]
block_carriers = true
[[units.turrets]]
name = "main"
weapon = "gun"
reload_seconds = 0.5
"#,
    );
    write_file(
        &root.join("ext/mod.toml"),
        b"id = 'ext'\nname = 'Ext'\nversion = '1.0.0'\n[dependencies]\ncore = '>=1.0.0'\n",
    );
    write_file(
        &root.join("ext/data/patches.luau"),
        br#"
table.insert(data.units["core:carrier_sub"].cargo_tags, "heavy")
data.units["core:carrier_sub"].cargo_policy.capacity = 8
data.units["core:carrier_sub"].turrets[1].reload_ticks = 45
"#,
    );

    let pack = ModLoader::new()
        .load_directory(&root)
        .expect("cargo policy & turret reload must load and patch cleanly");
    let u = pack
        .registry
        .unit_by_code_name("core:carrier_sub")
        .expect("carrier_sub");
    assert_eq!(u.traits.cargo_tags, vec!["amphib_tag", "heavy"]);
    assert_eq!(
        u.traits.cargo_policy,
        Some(CargoPolicyProto {
            required_tags: vec![String::from("bio")],
            movements: vec![CargoMovement::Land, CargoMovement::Water],
            block_air_water: Some(false),
            block_carriers: Some(true),
            capacity: Some(8),
            slot_cost: Some(2),
        })
    );
    assert_eq!(
        u.traits.submerged_cargo_policy,
        Some(CargoPolicyProto {
            required_tags: Vec::new(),
            movements: vec![CargoMovement::Water],
            block_air_water: None,
            block_carriers: Some(true),
            capacity: None,
            slot_cost: None,
        })
    );
    assert_eq!(u.traits.turrets[0].reload_delay_ticks_f32, Some(45.0));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn da019_da021_role_allowlist_strategic_fallbacks_and_manifest_semver() {
    // DA-019: role = "experimental" is rejected cleanly (not in validated role set).
    let bad_role: rw_modding::UnitDraft =
        toml::from_str("code_name = 'core:bad'\nmax_hp = 100\nrole = 'experimental'\n")
            .expect("parse draft");
    let res = bake_unit_with_units(
        UnitTypeId(0),
        &bad_role,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    );
    assert!(matches!(res, Err(ModError::InvalidValue { .. })));

    // DA-021: omitted nuke_spec/anti_nuke_spec build_ticks inherit stock_defaults() (3333 / 1429).
    let mut silo: rw_modding::UnitDraft =
        toml::from_str("code_name = 'core:silo'\nmax_hp = 1000\n").expect("silo");
    silo.nuke_spec = Some(NukeSpecDraft {
        build_ticks: None,
        build_seconds: None,
        ..NukeSpecDraft::stock_defaults()
    });
    silo.anti_nuke_spec = Some(AntiNukeSpecDraft {
        build_ticks: None,
        build_seconds: None,
        ..AntiNukeSpecDraft::stock_defaults()
    });
    let (proto, _) = bake_unit_with_units(
        UnitTypeId(0),
        &silo,
        &BTreeMap::new(),
        &BTreeMap::from([(String::from("core:w"), WeaponId(0))]),
        &BTreeMap::new(),
    )
    .expect("bake silo with default strategic build_ticks");
    assert_eq!(proto.traits.nuke_spec.expect("nuke").build_ticks, 3_333);
    assert_eq!(
        proto.traits.anti_nuke_spec.expect("anti_nuke").build_ticks,
        1_429
    );

    // DA-021: parse_manifest_toml validates SemVer cleanly.
    let err = parse_manifest_toml("id = 'badmod'\nname = 'Bad'\nversion = 'not-semver'\n")
        .expect_err("invalid semver must fail parse_manifest_toml");
    assert!(
        matches!(err, ModError::InvalidVersion { ref mod_id, ref version } if mod_id == "badmod" && version == "not-semver"),
        "expected InvalidVersion, got: {err:?}"
    );
}

#[test]
fn p2dm_wave2_schema_data_diagnostics_and_bundle_hash_regressions() {
    // 1. P2DM-001: warmup_calldown_pct accepts 400 (4.0/t) and rejects > 10_000.
    let draft_400: rw_modding::UnitDraft = toml::from_str(
        r#"
code_name = "core:beam_test"
max_hp = 200
weapons = ["w"]
[[turrets]]
name = "main"
weapon = "w"
warmup_ticks = 30
warmup_calldown_pct = 400
"#,
    )
    .expect("parse warmup_calldown_pct = 400");
    let (baked_400, _) = bake_unit_with_units(
        UnitTypeId(0),
        &draft_400,
        &BTreeMap::new(),
        &BTreeMap::from([(String::from("core:w"), WeaponId(0))]),
        &BTreeMap::new(),
    )
    .expect("warmup_calldown_pct = 400 must bake cleanly");
    assert_eq!(baked_400.traits.turrets[0].warmup_calldown_pct, Some(400));

    let draft_over: rw_modding::UnitDraft = toml::from_str(
        r#"
code_name = "core:beam_bad"
max_hp = 200
weapons = ["w"]
[[turrets]]
name = "main"
weapon = "w"
warmup_calldown_pct = 10001
"#,
    )
    .expect("parse draft");
    assert!(matches!(
        bake_unit_with_units(
            UnitTypeId(0),
            &draft_over,
            &BTreeMap::new(),
            &BTreeMap::from([(String::from("core:w"), WeaponId(0))]),
            &BTreeMap::new(),
        ),
        Err(ModError::InvalidValue { .. })
    ));

    // 2. P2DM-003: build_power_pct validation (0 and 10_001 rejected) + robot_crab = 40.
    for bad_pct in [0_u16, 10_001_u16] {
        let draft: rw_modding::UnitDraft = toml::from_str(&format!(
            "code_name = 'core:bad_bp'\nmax_hp = 100\nbuild_power = 1\nbuild_power_pct = {bad_pct}\n"
        ))
        .expect("parse bad build_power_pct");
        assert!(matches!(
            bake_unit_with_units(
                UnitTypeId(0),
                &draft,
                &BTreeMap::new(),
                &BTreeMap::new(),
                &BTreeMap::new(),
            ),
            Err(ModError::InvalidValue { .. })
        ));
    }

    let core_pack = ModLoader::new()
        .load_directory(&repo_root().join("mods"))
        .expect("load shipped core mod");
    let crab = core_pack
        .registry
        .unit_by_code_name("core:robot_crab")
        .expect("robot_crab");
    assert_eq!(crab.traits.build_power_pct, Some(40));

    // 3. P2DM-010: all 9 modular_* weapons define explicit flight blocks.
    for (weapon_name, expected_life) in [
        ("core:modular_small_gun", 70),
        ("core:modular_small_gun_t2", 70),
        ("core:modular_gun_turret", 60),
        ("core:modular_gun_turret_t2", 60),
        ("core:modular_artillery", 80),
        ("core:modular_lightning", 25),
        ("core:modular_aa_turret", 240),
        ("core:modular_aa_turret_t2", 240),
        ("core:modular_aa_flak", 240),
    ] {
        let w = core_pack
            .registry
            .weapon_by_code_name(weapon_name)
            .expect(weapon_name);
        let flight = w.traits.flight.expect("explicit flight block");
        assert_eq!(flight.life_ticks, Some(expected_life), "{weapon_name}");
    }

    // 4. P2DM-016: unarmed bug_generator_n_t2 does not claim is_melee = true.
    let bug_gen = core_pack
        .registry
        .unit_by_code_name("core:bug_generator_n_t2")
        .expect("bug_generator_n_t2");
    assert_ne!(bug_gen.traits.is_melee, Some(true));
}

#[test]
fn p2dm_wave2_bundle_hash_and_warning_diagnostics_regressions() {
    // 5. P2DM-006: bundle_hash length-prefixes extra_rules and runtime script pairs.
    let dir_a = temp_dir("p2dm006_bundle_a");
    let dir_b = temp_dir("p2dm006_bundle_b");
    for (dir, k, v) in [(&dir_a, "ab", "c"), (&dir_b, "a", "bc")] {
        write_file(
            &dir.join("core/mod.toml"),
            b"id = 'core'\nname = 'Core'\nversion = '1.0.0'\n",
        );
        write_file(
            &dir.join("core/data/units/u.toml"),
            b"[[units]]\ncode_name = 'u'\nmax_hp = 100\n",
        );
        write_file(
            &dir.join("core/data/game_modes/m.toml"),
            format!("[[game_modes]]\ncode_name = 'duel'\n[game_modes.extra_rules]\n{k} = '{v}'\n")
                .as_bytes(),
        );
    }
    let pack_a = ModLoader::new().load_directory(&dir_a).expect("pack_a");
    let pack_b = ModLoader::new().load_directory(&dir_b).expect("pack_b");
    assert_ne!(
        pack_a.bundle_hash, pack_b.bundle_hash,
        "length-prefixed bundle_hash must separate extra_rules ('ab','c') from ('a','bc')"
    );
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);

    // 6. P2DM-008 & P2DM-009: non-1.0 community visual.scale and >5s WAV emit non-fatal warnings.
    let dir_warn = temp_dir("p2dm008_009_warnings");
    write_file(
        &dir_warn.join("core/mod.toml"),
        b"id = 'core'\nname = 'Core'\nversion = '1.0.0'\n",
    );
    write_file(
        &dir_warn.join("core/data/units/u.toml"),
        b"[[units]]\ncode_name = 'base'\nmax_hp = 100\n",
    );
    write_file(
        &dir_warn.join("addon/mod.toml"),
        b"id = 'addon'\nname = 'Addon'\nversion = '1.0.0'\n[dependencies]\ncore = '^1.0.0'\n",
    );
    // 6-second 4000 Hz 8-bit mono WAV (24_000 bytes).
    let mut long_wav = Vec::new();
    let sample_len: u32 = 24_000;
    long_wav.extend_from_slice(b"RIFF");
    long_wav.extend_from_slice(&(36 + sample_len).to_le_bytes());
    long_wav.extend_from_slice(b"WAVEfmt ");
    long_wav.extend_from_slice(&16_u32.to_le_bytes());
    long_wav.extend_from_slice(&1_u16.to_le_bytes());
    long_wav.extend_from_slice(&1_u16.to_le_bytes());
    long_wav.extend_from_slice(&4_000_u32.to_le_bytes());
    long_wav.extend_from_slice(&4_000_u32.to_le_bytes());
    long_wav.extend_from_slice(&1_u16.to_le_bytes());
    long_wav.extend_from_slice(&8_u16.to_le_bytes());
    long_wav.extend_from_slice(b"data");
    long_wav.extend_from_slice(&sample_len.to_le_bytes());
    long_wav.resize(long_wav.len() + sample_len as usize, 128);
    write_file(&dir_warn.join("addon/assets/long.wav"), &long_wav);
    write_file(
        &dir_warn.join("addon/data/weapons/w.toml"),
        b"[[weapons]]\ncode_name = 'long_gun'\ndamage = 10\nsfx = 'assets/long.wav'\n",
    );
    write_file(
        &dir_warn.join("addon/data/units/u.toml"),
        b"[[units]]\ncode_name = 'scaled'\nmax_hp = 100\nweapons = ['long_gun']\n[units.visual]\nscale = 1.5\n",
    );
    let warn_pack = ModLoader::new()
        .load_directory(&dir_warn)
        .expect("non-fatal diagnostics must not fail load");
    assert!(
        warn_pack
            .mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "addon" && !d.skipped && d.message.contains("visual.scale")),
        "expected visual.scale warning: {:?}",
        warn_pack.mod_diagnostics
    );
    assert!(
        warn_pack
            .mod_diagnostics
            .iter()
            .any(|d| d.mod_id == "addon" && !d.skipped && d.message.contains("5s mixer limit")),
        "expected >5s WAV warning: {:?}",
        warn_pack.mod_diagnostics
    );
    let _ = fs::remove_dir_all(&dir_warn);
}

fn png_crc32(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_png_chunk(buf: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("chunk length fits u32");
    buf.extend_from_slice(&len.to_be_bytes());
    buf.extend_from_slice(&chunk_type);
    buf.extend_from_slice(data);
    buf.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn grayscale_1x1_png_with_chunk(extra_type: [u8; 4], extra_data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    // 1x1 8-bit grayscale (color type 0): scanline = [filter=0, gray=0] (2 bytes).
    let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0];
    push_png_chunk(&mut out, *b"IHDR", &ihdr);
    push_png_chunk(&mut out, extra_type, extra_data);
    // Valid RFC 1950 zlib stream encoding [0x00, 0x00] via a DEFLATE stored block:
    // Adler-32([0, 0]): s1 = 1, s2 = 2 -> 0x0002_0001.
    let idat = [
        0x78, 0x01, 0x01, 0x02, 0x00, 0xFD, 0xFF, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01,
    ];
    push_png_chunk(&mut out, *b"IDAT", &idat);
    push_png_chunk(&mut out, *b"IEND", &[]);
    out
}

fn copy_dir_tree(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("create dir");
    for entry in fs::read_dir(src).expect("read dir") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        let target = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir_tree(&path, &target);
        } else {
            fs::copy(&path, &target).expect("copy file");
        }
    }
}

#[test]
fn mod_loader_rejects_hull_sprite_with_unrecognized_critical_chunk() {
    let dir = temp_dir("critical_png_chunk");
    write_file(
        &dir.join("core/mod.toml"),
        b"id = 'core'\nname = 'Core'\nversion = '1.0.0'\n",
    );
    write_file(
        &dir.join("core/data/units/u.toml"),
        b"[[units]]\ncode_name = 'base'\nmax_hp = 100\n",
    );
    write_file(
        &dir.join("bad_png_mod/mod.toml"),
        b"id = 'bad_png_mod'\nname = 'Bad PNG Mod'\nversion = '1.0.0'\n[dependencies]\ncore = '^1.0.0'\n",
    );
    write_file(
        &dir.join("bad_png_mod/data/units/u.toml"),
        b"[[units]]\ncode_name = 'crit_hull'\nmax_hp = 100\n[units.visual]\nsprite = 'assets/hull.png'\n",
    );
    write_file(
        &dir.join("bad_png_mod/assets/hull.png"),
        &grayscale_1x1_png_with_chunk(*b"ABCD", b"payload"),
    );

    let err = ModLoader::new()
        .load_directory(&dir)
        .expect_err("hull sprite with unrecognized critical ABCD chunk must be rejected");
    assert!(
        matches!(
            &err,
            ModError::InvalidValue { message, .. }
                if message.contains("unrecognized critical PNG chunk")
        ),
        "expected unrecognized critical PNG chunk error, got: {err:?}"
    );

    // Replacing the critical ABCD chunk with a valid ancillary tEXt chunk must pass.
    write_file(
        &dir.join("bad_png_mod/assets/hull.png"),
        &grayscale_1x1_png_with_chunk(*b"tEXt", b"Author\0Test"),
    );
    ModLoader::new()
        .load_directory(&dir)
        .expect("hull sprite with ancillary tEXt chunk must be accepted");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mod_warn_001_visual_scale_attribution_and_neon_vanguard_zero_warnings() {
    let root = repo_root();

    // (a) Patching `core:land_factory_t2.can_produce` MUST NOT trigger a spurious
    //     `visual.scale` warning even though `core:land_factory_t2` has `visual.scale = 1.4`.
    let dir_can_produce = temp_dir("mod_warn_001_can_produce");
    copy_dir_tree(&root.join("mods/core"), &dir_can_produce.join("core"));
    write_file(
        &dir_can_produce.join("roster_patch/mod.toml"),
        b"id = 'roster_patch'\nname = 'Roster Patch'\nversion = '1.0.0'\n[dependencies]\ncore = '^1.0.0'\n",
    );
    write_file(
        &dir_can_produce.join("roster_patch/data/units/u.toml"),
        b"[[units]]\ncode_name = 'extra_tank'\nmax_hp = 200\n",
    );
    write_file(
        &dir_can_produce.join("roster_patch/data/patches.luau"),
        br#"
local f = data.units["core:land_factory_t2"]
if f ~= nil then
    local roster = f.can_produce or {}
    table.insert(roster, "roster_patch:extra_tank")
    f.can_produce = roster
end
"#,
    );
    let pack_a = ModLoader::new()
        .load_directory(&dir_can_produce)
        .expect("core + roster_patch must load cleanly");
    assert!(
        pack_a.mod_diagnostics.is_empty(),
        "patching core:land_factory_t2.can_produce must not emit visual.scale warning: {:?}",
        pack_a.mod_diagnostics
    );
    let _ = fs::remove_dir_all(&dir_can_produce);

    // (b) Explicitly patching `core:land_factory_t2.visual.scale = 1.5` DOES emit
    //     a `visual.scale` warning attributed to the patching mod.
    let dir_scale_patch = temp_dir("mod_warn_001_scale_patch");
    copy_dir_tree(&root.join("mods/core"), &dir_scale_patch.join("core"));
    write_file(
        &dir_scale_patch.join("scale_patch/mod.toml"),
        b"id = 'scale_patch'\nname = 'Scale Patch'\nversion = '1.0.0'\n[dependencies]\ncore = '^1.0.0'\n",
    );
    write_file(
        &dir_scale_patch.join("scale_patch/data/patches.luau"),
        br#"
local f = data.units["core:land_factory_t2"]
if f ~= nil then
    f.visual.scale = 1.5
end
"#,
    );
    let pack_b = ModLoader::new()
        .load_directory(&dir_scale_patch)
        .expect("core + scale_patch must load cleanly");
    assert!(
        pack_b.mod_diagnostics.iter().any(|d| {
            d.mod_id == "scale_patch"
                && !d.skipped
                && d.message.contains("core:land_factory_t2")
                && d.message.contains("visual.scale")
        }),
        "explicit visual.scale patch must warn attributed to scale_patch: {:?}",
        pack_b.mod_diagnostics
    );
    let _ = fs::remove_dir_all(&dir_scale_patch);

    // (c) Official example mod `examples/mods/neon_vanguard` loads with ZERO warnings!
    let dir_neon = temp_dir("mod_warn_001_neon_vanguard");
    copy_dir_tree(&root.join("mods/core"), &dir_neon.join("core"));
    copy_dir_tree(
        &root.join("examples/mods/neon_vanguard"),
        &dir_neon.join("neon_vanguard"),
    );
    let pack_c = ModLoader::new()
        .load_directory(&dir_neon)
        .expect("core + examples/mods/neon_vanguard must load cleanly");
    assert!(
        pack_c.mod_diagnostics.is_empty(),
        "examples/mods/neon_vanguard must load with 0 warnings, got: {:?}",
        pack_c.mod_diagnostics
    );
    let _ = fs::remove_dir_all(&dir_neon);
}
