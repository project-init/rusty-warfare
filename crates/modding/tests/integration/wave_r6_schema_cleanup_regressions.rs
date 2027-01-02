//! Wave R6 regression tests for declarative ID manifests (`ids.toml`), `transform_target`
//! validation (`DF006`), and unified Luau/TOML strategic spec defaults (`ST013`).
#![expect(
    clippy::expect_used,
    reason = "integration tests assert setup invariants directly"
)]

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use rw_modding::ModLoader;

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("rw_wave_r6_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn s4_04_ids_toml_manifest_preserves_ids_across_deletion_and_appends_above_max() {
    let root = unique_temp_dir("ids_manifest");
    let core_dir = root.join("core");
    fs::create_dir_all(core_dir.join("data/units")).expect("mkdir units");
    fs::create_dir_all(core_dir.join("data/weapons")).expect("mkdir weapons");
    fs::create_dir_all(core_dir.join("data/abilities")).expect("mkdir abilities");

    fs::write(
        core_dir.join("mod.toml"),
        r#"
id = "core"
name = "Core"
version = "1.0.0"
"#,
    )
    .expect("write mod.toml");

    fs::write(
        core_dir.join("data/ids.toml"),
        "
[units]
alpha = 0
beta = 1
gamma = 2
",
    )
    .expect("write ids.toml");

    // Declare beta before removing it in the patch stage. Its ID remains reserved.
    fs::write(
        core_dir.join("data/patches.luau"),
        "data.units['core:beta']=nil",
    )
    .expect("delete beta");
    // `delta` is newly added. `alpha` must stay 0, `gamma` must stay 2,
    // and `delta` must allocate strictly above max reserved (ID 3), never recycling tombstoned ID 1!
    fs::write(
        core_dir.join("data/units/units.toml"),
        r#"
[[units]]
code_name = "alpha"
display_name = "Alpha"
move_domain = "land"
max_hp = 100
cost_credits = 100
build_time_seconds = 1.0
move_speed = 1.0
turn_rate_deg_per_sec = 180.0
radius = 0.5
sight_range = 10.0

[[units]]
code_name = "beta"
hp = 10

[[units]]
code_name = "gamma"
display_name = "Gamma"
move_domain = "land"
max_hp = 100
cost_credits = 100
build_time_seconds = 1.0
move_speed = 1.0
turn_rate_deg_per_sec = 180.0
radius = 0.5
sight_range = 10.0

[[units]]
code_name = "delta"
display_name = "Delta"
move_domain = "land"
max_hp = 100
cost_credits = 100
build_time_seconds = 1.0
move_speed = 1.0
turn_rate_deg_per_sec = 180.0
radius = 0.5
sight_range = 10.0
"#,
    )
    .expect("write units.toml");

    let pack = ModLoader::new()
        .load_directory(&root)
        .expect("load with ids.toml");
    assert!(!pack.unit_ids_by_name.contains_key("core:beta"));
    for (name, id) in [("alpha", 0), ("gamma", 2), ("delta", 3)] {
        assert_eq!(
            pack.registry.unit_by_code_name(name).expect("unit").id.0,
            id
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn s4_02_df006_unknown_ability_transform_target_is_rejected() {
    let root = unique_temp_dir("transform_target");
    let core_dir = root.join("core");
    fs::create_dir_all(core_dir.join("data/units")).expect("mkdir units");
    fs::create_dir_all(core_dir.join("data/abilities")).expect("mkdir abilities");

    fs::write(
        core_dir.join("mod.toml"),
        r#"
id = "core"
name = "Core"
version = "1.0.0"
"#,
    )
    .expect("write mod.toml");
    fs::write(
        core_dir.join("data/abilities/bad.toml"),
        r#"
[[abilities]]
code_name = "bad_morph"
effect = "transform"
transform_target = "nonexistent_air_form"
cooldown_seconds = 1.0
"#,
    )
    .expect("write bad ability");

    let err = ModLoader::new()
        .load_directory(&root)
        .expect_err("unknown transform_target must fail validation");
    let msg = err.to_string();
    assert!(
        msg.contains("transform_target") && msg.contains("nonexistent_air_form"),
        "expected transform_target diagnostic, got: {msg}"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn s4_03_st013_partial_luau_strategic_tables_inherit_stock_defaults() {
    let core_mods = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let root = unique_temp_dir("st013_luau_defaults");

    // Copy real `mods/core` manifest+data minimally? Even cleaner: create a tiny self-contained
    // core mod with a Luau patch adding partial `nuke_spec` and `anti_nuke_spec` tables.
    let core_dir = root.join("core");
    fs::create_dir_all(core_dir.join("data/units")).expect("mkdir units");
    fs::write(
        core_dir.join("mod.toml"),
        r#"
id = "core"
name = "Core"
version = "1.0.0"
"#,
    )
    .expect("write mod.toml");
    fs::write(
        core_dir.join("data/units/base.toml"),
        r#"
[[units]]
code_name = "silo"
display_name = "Silo"
move_domain = "land"
max_hp = 1000
cost_credits = 10000
build_time_seconds = 10.0
move_speed = 0.0
turn_rate_deg_per_sec = 0.0
radius = 1.5
sight_range = 10.0
is_structure = true
"#,
    )
    .expect("write base.toml");
    fs::write(
        core_dir.join("data/patches.luau"),
        r#"
local u = data.units["core:silo"]
u.nuke_spec = { core_damage = 6000 }
u.anti_nuke_spec = { max_stored = 8 }
"#,
    )
    .expect("write patches.luau");

    let real_pack = ModLoader::new()
        .load_directory(&core_mods)
        .expect("load real mods/core");
    let stock_silo = real_pack
        .registry
        .unit_by_code_name("nuke_launcher")
        .expect("stock nuke_launcher");
    let stock_ns = stock_silo
        .traits
        .nuke_spec
        .as_ref()
        .expect("stock nuke_spec");

    let pack = ModLoader::new()
        .load_directory(&root)
        .expect("load partial luau strategic patch");
    let silo = pack.registry.unit_by_code_name("silo").expect("silo");
    let ns = silo.traits.nuke_spec.as_ref().expect("nuke_spec");
    assert_eq!(ns.core_damage, 6000);
    assert_eq!(ns.splash_damage, stock_ns.splash_damage);
    assert_eq!(ns.build_cost, stock_ns.build_cost);
    assert_eq!(ns.build_ticks, stock_ns.build_ticks);
    assert_eq!(ns.launch_speed, stock_ns.launch_speed);
    assert_eq!(ns.acceleration, stock_ns.acceleration);
    assert_eq!(ns.max_speed, stock_ns.max_speed);
    assert_eq!(ns.move_height, stock_ns.move_height);
    assert_eq!(ns.apex, stock_ns.apex);
    assert_eq!(ns.min_range, stock_ns.min_range);

    let an = silo.traits.anti_nuke_spec.as_ref().expect("anti_nuke_spec");
    assert_eq!(an.max_stored, 8);
    assert_eq!(an.build_cost, 4_000);
    assert_eq!(an.intercept_radius, rw_types::Fixed::from_int(110));
    assert_eq!(an.interceptor_speed, rw_types::Fixed::from_ratio(39, 2));

    // Also verify real `mods/core/data/ids.toml` loads with all 121 units intact.
    assert_eq!(real_pack.registry.units.len(), 121);
    assert_eq!(
        real_pack
            .registry
            .unit_by_code_name("ladybug")
            .expect("ladybug")
            .id
            .0,
        120
    );

    let _ = fs::remove_dir_all(&root);
}
