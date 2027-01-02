//! Wave A2 schema, mount-graph, and Luau typedef regression tests (P1-15, P1-20, P1-25, P1-26, L-8, L-9).

#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "schema and typedef regression tests assert exact validation outcomes"
)]

use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use rw_modding::{ModLoader, generate_luau_typedefs};
use rw_types::BakedRegistry;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn load_inline_mod(unit_extra: &str, weapon_extra: &str) -> Result<BakedRegistry, String> {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!(
        "rw_wave_a2_mod_test_{}_{}",
        std::process::id(),
        seq
    ));
    let mod_dir = root.join("testmod");
    let units_dir = mod_dir.join("data/units");
    let weapons_dir = mod_dir.join("data/weapons");
    fs::create_dir_all(&units_dir).expect("create temp units dir");
    fs::create_dir_all(&weapons_dir).expect("create temp weapons dir");

    fs::write(
        mod_dir.join("mod.toml"),
        r#"
id = "testmod"
name = "Test Mod"
version = "1.0.0"
"#,
    )
    .expect("write mod.toml");

    let weapons_toml = format!(
        r#"
[[weapons]]
code_name = "w1"
kind = "ballistic"
damage = 10
range = 5.0
reload_seconds = 1.0
projectile_speed = 10.0
can_target_domains = ["land"]
{weapon_extra}
"#
    );
    fs::write(weapons_dir.join("weapons.toml"), weapons_toml).expect("write weapons.toml");

    let units_toml = format!(
        r#"
[[units]]
code_name = "u1"
display_name = "Test Unit"
move_domain = "land"
max_hp = 100
max_shield = 0
cost_credits = 100
build_time_seconds = 1.0
move_speed = 1.0
turn_rate_deg_per_sec = 180.0
radius = 0.5
sight_range = 10.0
weapons = ["w1"]
{unit_extra}
"#
    );
    fs::write(units_dir.join("units.toml"), units_toml).expect("write units.toml");

    let res = ModLoader::new()
        .load_directory(&root)
        .map(|loaded| loaded.registry)
        .map_err(|e| e.to_string());
    let _ = fs::remove_dir_all(&root);
    res
}

#[test]
fn p1_25_p1_26_p1_20_p1_15_l8_schema_validation_and_stock_metadata() {
    // 1. Stock core values for ai_upgrade_priority (`nuke_launcher` = 20, `anti_nuke_defense` = 40,
    //    `modular_spider` = 20).
    let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
    let loaded = ModLoader::new()
        .load_directory(&mods_dir)
        .expect("core mods load");
    let reg = &loaded.registry;
    assert_eq!(
        reg.unit_by_code_name("nuke_launcher")
            .unwrap()
            .traits
            .ai_upgrade_priority,
        Some(20.0_f32)
    );
    assert_eq!(
        reg.unit_by_code_name("anti_nuke_defense")
            .unwrap()
            .traits
            .ai_upgrade_priority,
        Some(40.0_f32)
    );
    assert_eq!(
        reg.unit_by_code_name("modular_spider")
            .unwrap()
            .traits
            .ai_upgrade_priority,
        Some(20.0_f32)
    );

    // 2. ai_upgrade_priority parsing and range validation (omitted, -1, 0, 0.2, 0.4, 1, invalid).
    for (snippet, expected) in [
        ("", Ok(None)),
        ("ai_upgrade_priority = -1.0", Ok(None)),
        ("ai_upgrade_priority = 0.0", Ok(Some(0.0_f32))),
        ("ai_upgrade_priority = 0.2", Ok(Some(20.0_f32))),
        ("ai_upgrade_priority = 0.4", Ok(Some(40.0_f32))),
        ("ai_upgrade_priority = 1.0", Ok(Some(100.0_f32))),
        ("ai_upgrade_priority = -0.01", Err(())),
        ("ai_upgrade_priority = 1.01", Err(())),
        ("ai_upgrade_priority = nan", Err(())),
        ("ai_upgrade_priority = inf", Err(())),
    ] {
        let res = load_inline_mod(snippet, "");
        match expected {
            Ok(val) => {
                let r = res.unwrap_or_else(|e| panic!("snippet `{snippet}` failed: {e}"));
                let proto = r.unit_by_code_name("testmod:u1").unwrap();
                assert_eq!(proto.traits.ai_upgrade_priority, val, "snippet={snippet}");
            }
            Err(()) => {
                assert!(res.is_err(), "invalid snippet `{snippet}` must be rejected");
            }
        }
    }

    // 3. ui_target_radius / ui_target_radius_px validation (positive finite only).
    for (snippet, expected) in [
        ("", Ok(None)),
        ("ui_target_radius = 3.0", Ok(Some(3.0_f32))),
        ("ui_target_radius_px = 9.5", Ok(Some(9.5_f32))),
        ("ui_target_radius_px = 0.0", Err(())),
        ("ui_target_radius_px = -2.0", Err(())),
        ("ui_target_radius_px = nan", Err(())),
        ("ui_target_radius_px = inf", Err(())),
    ] {
        let res = load_inline_mod(snippet, "");
        match expected {
            Ok(val) => {
                let r = res.unwrap_or_else(|e| panic!("snippet `{snippet}` failed: {e}"));
                let proto = r.unit_by_code_name("testmod:u1").unwrap();
                assert_eq!(proto.traits.ui_target_radius_px, val, "snippet={snippet}");
            }
            Err(()) => {
                assert!(res.is_err(), "invalid snippet `{snippet}` must be rejected");
            }
        }
    }

    // 4. melee_engage_range_px: allowed on is_melee = true, rejected on non-melee or negative.
    assert!(
        load_inline_mod("is_melee = false\nmelee_engage_range_px = 80.0", "").is_err(),
        "melee_engage_range_px on non-melee must be rejected"
    );
    assert!(
        load_inline_mod("melee_engage_range_px = 80.0", "").is_err(),
        "melee_engage_range_px without is_melee = true must be rejected"
    );
    assert!(
        load_inline_mod("is_melee = true\nmelee_engage_range_px = -1.0", "").is_err(),
        "negative melee_engage_range_px must be rejected"
    );
    let melee_reg = load_inline_mod("is_melee = true\nmelee_engage_range_px = 80.0", "")
        .expect("melee_engage_range_px on melee unit succeeds");
    assert_eq!(
        melee_reg
            .unit_by_code_name("testmod:u1")
            .unwrap()
            .traits
            .melee_engage_range_px,
        Some(80.0_f32)
    );

    // 5. WeaponDraft: instant_reuse_last_change_aim requires instant_reuse_last == true.
    assert!(
        load_inline_mod("", "instant_reuse_last_change_aim = true").is_err(),
        "aim feedback without instant_reuse_last must be rejected"
    );
    let beam_reg = load_inline_mod(
        "",
        "instant_reuse_last = true\ninstant_reuse_last_change_aim = true\nmove_with_parent = true\nsweep_offset_from_target_radius = 0.4\nsweep_speed = 10.0",
    )
    .expect("valid reusable beam weapon");
    let wp = beam_reg.weapon_by_code_name("testmod:w1").unwrap();
    assert_eq!(wp.traits.instant_reuse_last, Some(true));
    assert_eq!(wp.traits.instant_reuse_last_change_aim, Some(true));
    assert_eq!(wp.traits.move_with_parent, Some(true));

    // 6. L-8: Mount graph allows acyclic forward parent (matching stock experimental_tank)
    //    and rejects cycles, self-parents, and unknown parents.
    assert!(
        load_inline_mod(
            r#"
[[units.turrets]]
name = "child"
parent = "parent"
weapon = "w1"
[[units.turrets]]
name = "parent"
weapon = "w1"
"#,
            "",
        )
        .is_ok(),
        "acyclic forward parent must be accepted"
    );
    assert!(
        load_inline_mod(
            r#"
[[units.turrets]]
name = "child"
parent = "parent"
weapon = "w1"
[[units.turrets]]
name = "parent"
parent = "child"
weapon = "w1"
"#,
            "",
        )
        .is_err(),
        "cyclic parent graph must be rejected"
    );
    assert!(
        load_inline_mod(
            r#"
[[units.turrets]]
name = "self_t"
parent = "self_t"
weapon = "w1"
"#,
            "",
        )
        .is_err(),
        "self-parent must be rejected"
    );
    assert!(
        load_inline_mod(
            r#"
[[units.turrets]]
name = "orphan"
parent = "missing_parent"
weapon = "w1"
"#,
            "",
        )
        .is_err(),
        "unknown parent must be rejected"
    );
}

#[test]
fn l9_luau_typedefs_include_world_methods_and_stage1_fields() {
    let dts = generate_luau_typedefs();
    for needle in [
        "is_alive:",
        "active_players:",
        "ui_target_radius_px:",
        "ai_upgrade_priority:",
        "melee_engage_range_px:",
        "is_main_nano_turret:",
        "instant_reuse_last:",
        "instant_reuse_last_change_aim:",
        "move_with_parent:",
        "sweep_offset_px:",
        "sweep_offset_from_target_radius:",
        "sweep_speed:",
    ] {
        assert!(
            dts.contains(needle),
            "generated Luau typedefs missing expected entry `{needle}`"
        );
    }
}

fn extract_luau_type_block<'a>(dts: &'a str, type_name: &str) -> &'a str {
    let header = format!("export type {type_name} = {{");
    let start = dts.find(&header).expect("missing typedef block");
    let rest = &dts[start..];
    let end = rest.find("\n}\n").expect("unterminated typedef block");
    &rest[..=end]
}

#[derive(Debug)]
struct FieldCollectErr(String);

impl std::fmt::Display for FieldCollectErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FieldCollectErr {}

impl serde::ser::Error for FieldCollectErr {
    fn custom<T: std::fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct FieldCollector {
    fields: Vec<&'static str>,
}

impl serde::ser::SerializeStruct for &mut FieldCollector {
    type Ok = ();
    type Error = FieldCollectErr;

    fn serialize_field<T: ?Sized + serde::Serialize>(
        &mut self,
        key: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        self.fields.push(key);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
}

impl serde::Serializer for &mut FieldCollector {
    type Ok = ();
    type Error = FieldCollectErr;
    type SerializeSeq = serde::ser::Impossible<(), FieldCollectErr>;
    type SerializeTuple = serde::ser::Impossible<(), FieldCollectErr>;
    type SerializeTupleStruct = serde::ser::Impossible<(), FieldCollectErr>;
    type SerializeTupleVariant = serde::ser::Impossible<(), FieldCollectErr>;
    type SerializeMap = serde::ser::Impossible<(), FieldCollectErr>;
    type SerializeStruct = Self;
    type SerializeStructVariant = serde::ser::Impossible<(), FieldCollectErr>;

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(self)
    }

    fn serialize_bool(self, _: bool) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_i8(self, _: i8) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_i16(self, _: i16) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_i32(self, _: i32) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_i64(self, _: i64) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_u8(self, _: u8) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_u16(self, _: u16) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_u32(self, _: u32) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_u64(self, _: u64) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_f32(self, _: f32) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_f64(self, _: f64) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_char(self, _: char) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_str(self, _: &str) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_some<T: ?Sized + serde::Serialize>(self, _: &T) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_newtype_struct<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_newtype_variant<T: ?Sized + serde::Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<(), Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(FieldCollectErr(String::from("expected struct")))
    }
}

fn assert_serde_fields_in_typedef(dts: &str, type_name: &str, sample: &impl serde::Serialize) {
    let block = extract_luau_type_block(dts, type_name);
    let mut collector = FieldCollector { fields: Vec::new() };
    sample
        .serialize(&mut collector)
        .expect("serialize draft struct field names");
    assert!(
        !collector.fields.is_empty(),
        "expected non-empty struct fields for {type_name}"
    );
    for key in collector.fields {
        let needle = format!("\t{key}:");
        assert!(
            block.contains(&needle),
            "Luau typedef `export type {type_name}` is missing serialized field `{key}`"
        );
    }
}

#[test]
fn da020_generated_luau_typedefs_cover_all_draft_fields_and_match_core_dts() {
    use rw_modding::{
        AbilityDraft, AntiNukeSpecDraft, GameModeDraft, LaserDefenseDraft, NukeSpecDraft,
        TurretDraft, UnitDraft, UnitVisualDraft, WeaponDraft, WeaponVisualDraft,
    };
    use rw_types::CargoPolicyProto;

    let dts = generate_luau_typedefs();
    let core_dts_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods/core/rusty_warfare.d.luau");
    let core_dts = fs::read_to_string(&core_dts_path).expect("read mods/core/rusty_warfare.d.luau");
    assert_eq!(
        core_dts, dts,
        "mods/core/rusty_warfare.d.luau must match generate_luau_typedefs() verbatim"
    );

    let unit_sample: UnitDraft =
        toml::from_str("code_name = 'u'\nmax_hp = 100\n").expect("unit sample");
    let turret_sample: TurretDraft =
        toml::from_str("name = 'main'\nweapon = 'w'\n").expect("turret sample");
    let weapon_sample: WeaponDraft =
        toml::from_str("code_name = 'w'\ndamage = 10\n").expect("weapon sample");
    let ability_sample: AbilityDraft = toml::from_str("code_name = 'a'\n").expect("ability sample");
    let mode_sample: GameModeDraft = toml::from_str("code_name = 'm'\n").expect("game_mode sample");

    assert_serde_fields_in_typedef(&dts, "UnitDraft", &unit_sample);
    assert_serde_fields_in_typedef(&dts, "TurretDraft", &turret_sample);
    assert_serde_fields_in_typedef(&dts, "WeaponDraft", &weapon_sample);
    assert_serde_fields_in_typedef(&dts, "AbilityDraft", &ability_sample);
    assert_serde_fields_in_typedef(&dts, "GameModeDraft", &mode_sample);
    assert_serde_fields_in_typedef(&dts, "NukeSpecDraft", &NukeSpecDraft::default());
    assert_serde_fields_in_typedef(&dts, "AntiNukeSpecDraft", &AntiNukeSpecDraft::default());
    assert_serde_fields_in_typedef(&dts, "LaserDefenseDraft", &LaserDefenseDraft::default());
    assert_serde_fields_in_typedef(&dts, "UnitVisualDraft", &UnitVisualDraft::default());
    assert_serde_fields_in_typedef(&dts, "WeaponVisualDraft", &WeaponVisualDraft::default());
    assert_serde_fields_in_typedef(&dts, "CargoPolicyDraft", &CargoPolicyProto::default());
}
