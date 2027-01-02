//! Wave 18 Stage 18B modding sandbox, transactional rollback, and state-hashing regression tests.
//!
//! Covers:
//! - [Mod P0-2]: `LuaTableGraphSnapshot::restore_into` transactional rollback on frozen `rw.state`,
//!   hostile locked metatables, and `MemoryLimitExceeded` OOM (both `rw.state` and `mod_locals`).
//! - [Mod P1-9]: `prepare_sandboxed_source` valid typed/idiomatic Luau (keyword property access,
//!   tight number concatenation `1..if`, generic type annotations & nested generics) without
//!   weakening generalized-iteration blocking.
//! - [Mod P1-10]: `mod_state_hash` includes `is_readonly()`, table metatables (cycle-safe), and
//!   deterministic canonical dot-path C-function identity in `mod_locals` and `rw.state`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rw_modding::{
    LoadedRuntimeScript, LuauRuntime, LuauRuntimeConfig, ModLoader, ModMutation, PrototypeDrafts,
    SimModBridge, UnitFilter, apply_luau_patch,
};
use rw_types::{Fixed, TeamId, Tick, UnitId, Vec2Fx};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    root: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "rw_w18_modding_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create temp test dir");
        Self { root }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn write(&self, rel: &str, contents: impl AsRef<[u8]>) {
        let full = self.root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&full, contents).expect("write temp file");
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct TestBridge {
    tick: Tick,
}

impl SimModBridge for TestBridge {
    fn current_tick(&self) -> Tick {
        self.tick
    }

    fn units_in_radius(
        &self,
        _center: Vec2Fx,
        _radius: Fixed,
        _filter: Option<UnitFilter>,
    ) -> Vec<UnitId> {
        Vec::new()
    }

    fn unit_hp(&self, _unit: UnitId) -> Option<i32> {
        Some(100)
    }

    fn team_credits(&self, _team: TeamId) -> i32 {
        4_000
    }
}

fn load_minimal_base_pack(label: &str) -> rw_modding::LoadedModPack {
    let dir = TempDirGuard::new(label);
    dir.write(
        "core/mod.toml",
        r#"
id = "core"
name = "Core Test Pack"
version = "1.0.0"
"#,
    );
    dir.write(
        "core/data/weapons/base.toml",
        r#"
[[weapons]]
code_name = "base_gun"
kind = "ballistic"
damage = 25
range = 10.0
reload_ticks = 30
projectile_speed = 20.0
"#,
    );
    dir.write(
        "core/data/units/base.toml",
        r#"
[[units]]
code_name = "base_tank"
display_name = "Base Tank"
move_domain = "land"
max_hp = 200
cost_credits = 300
build_time_ticks = 120
move_speed = 2.0
weapons = ["base_gun"]
"#,
    );
    dir.write(
        "core/data/game_modes/base.toml",
        r#"
[[game_modes]]
code_name = "standard_skirmish"
display_name = "Standard"
starting_credits = 4000
"#,
    );
    ModLoader::new().load_directory(dir.path()).unwrap()
}

#[test]
fn w18_p0_2_frozen_rw_state_and_hostile_metatable_rollback() {
    let base_pack = load_minimal_base_pack("frozen_rollback");

    let core_script = LoadedRuntimeScript {
        mod_id: String::from("core"),
        relative_path: String::from("scripts/core.luau"),
        source: String::from(
            r#"
rw.state.core_ok = true
rw.state.nested = { keep = 42, label = "intact" }
rw.state.pre_frozen = table.freeze({ immutable = 9 })
rw.state.seed_draw = rw.rng_next_u32()
"#,
        ),
        content_hash: [1; 32],
    };
    let bad_freeze = LoadedRuntimeScript {
        mod_id: String::from("bad_freeze"),
        relative_path: String::from("scripts/init.luau"),
        source: String::from(
            r#"
rw.state.poison = 1
rw.state.core_ok = false
table.freeze(rw.state)
error("boom")
"#,
        ),
        content_hash: [2; 32],
    };
    let bad_locked_meta_freeze = LoadedRuntimeScript {
        mod_id: String::from("bad_meta_freeze"),
        relative_path: String::from("scripts/init.luau"),
        source: String::from(
            r#"
rw.state.poison2 = 2
table.freeze(rw.state.nested)
setmetatable(rw.state, {
    __metatable = "locked",
    __newindex = function() error("hostile newindex") end,
})
table.freeze(rw.state)
error("boom2")
"#,
        ),
        content_hash: [3; 32],
    };
    let good_after = LoadedRuntimeScript {
        mod_id: String::from("good_mod"),
        relative_path: String::from("scripts/good.luau"),
        source: String::from(
            r"
rw.state.good_ok = true
rw.state.nested.after = 7
rw.on_tick(1, function(ctx) ctx:give_credits(0, 25) end)
",
        ),
        content_hash: [4; 32],
    };

    let mut pack_bad = base_pack.clone();
    pack_bad.runtime_scripts = vec![
        core_script.clone(),
        bad_freeze,
        bad_locked_meta_freeze,
        good_after.clone(),
    ];
    let mut pack_ctrl = base_pack.clone();
    pack_ctrl.runtime_scripts = vec![core_script, good_after];

    let cfg = LuauRuntimeConfig {
        seed: 0x18_0002,
        ..LuauRuntimeConfig::default()
    };
    let mut rt = LuauRuntime::new(cfg).unwrap();
    let diags = rt.load_mod_pack_isolated(&pack_bad).unwrap();
    assert_eq!(diags.len(), 2);
    assert_eq!(diags[0].mod_id, "bad_freeze");
    assert_eq!(diags[1].mod_id, "bad_meta_freeze");

    let mut rt_ctrl = LuauRuntime::new(cfg).unwrap();
    let ctrl_diags = rt_ctrl.load_mod_pack_isolated(&pack_ctrl).unwrap();
    assert_eq!(ctrl_diags.len(), 0);

    assert!(
        rt.eval_bool(
            "chk",
            r#"
return not table.isfrozen(rw.state)
    and getmetatable(rw.state) == nil
    and rw.state.poison == nil
    and rw.state.poison2 == nil
    and rw.state.core_ok == true
    and not table.isfrozen(rw.state.nested)
    and rw.state.nested.keep == 42
    and rw.state.nested.label == "intact"
    and rw.state.nested.after == 7
    and table.isfrozen(rw.state.pre_frozen)
    and rw.state.pre_frozen.immutable == 9
    and rw.state.good_ok == true
"#,
        )
        .unwrap()
    );
    assert_eq!(
        rt.mod_state_hash(),
        rt_ctrl.mod_state_hash(),
        "frozen + hostile-metatable rollback must match clean control hash bit-for-bit"
    );

    // `seed_game_mode_state` must still write to `rw.state` cleanly after rollback!
    assert_eq!(
        rt.seed_game_mode_state("core:hq_assassination").unwrap(),
        "hq_assassination"
    );
    assert_eq!(rt.game_mode_active().as_deref(), Some("hq_assassination"));

    let bridge = TestBridge { tick: Tick(1) };
    let rep = rt.dispatch_tick(&bridge, Tick(1));
    assert!(rep.errors.is_empty());
    assert_eq!(
        rep.mutations,
        vec![ModMutation::GiveCredits {
            team: TeamId(0),
            amount: 25
        }]
    );

    // Original readonly state of `rw.state` is also preserved if `core` intentionally froze it.
    let mut pack_pre_frozen = base_pack;
    pack_pre_frozen.runtime_scripts = vec![
        LoadedRuntimeScript {
            mod_id: String::from("core"),
            relative_path: String::from("scripts/core.luau"),
            source: String::from("rw.state.sealed = 99; table.freeze(rw.state)"),
            content_hash: [5; 32],
        },
        LoadedRuntimeScript {
            mod_id: String::from("bad_after_seal"),
            relative_path: String::from("scripts/bad.luau"),
            source: String::from("rw.state.sealed = 0"),
            content_hash: [6; 32],
        },
    ];
    let mut rt_sealed = LuauRuntime::new(cfg).unwrap();
    let sealed_diags = rt_sealed.load_mod_pack_isolated(&pack_pre_frozen).unwrap();
    assert_eq!(sealed_diags.len(), 1);
    assert!(
        rt_sealed
            .eval_bool(
                "chk",
                "return table.isfrozen(rw.state) and rw.state.sealed == 99"
            )
            .unwrap()
    );
}

#[test]
fn w18_p0_2_memory_limit_exceeded_rollback_restores_rw_state_and_locals() {
    let base_pack = load_minimal_base_pack("oom_rollback");

    let core_script = LoadedRuntimeScript {
        mod_id: String::from("core"),
        relative_path: String::from("scripts/core.luau"),
        source: String::from(
            r#"
rw.state.core_ok = true
rw.state.payload = string.rep("A", 4096)
rw.state.nested = { keep = 123, items = { "alpha", "beta" } }
rw.state.vec = vector.create(3, 4, 5)
local b = buffer.create(16)
buffer.writeu32(b, 0, 0xCAFEBABE)
rw.state.buf = b
rw.state.frozen = table.freeze({ lock = 77 })
local cyc = { tag = "ring" }
cyc.self = cyc
rw.state.cyc = cyc
"#,
        ),
        content_hash: [11; 32],
    };
    let bad_oom_big_string = LoadedRuntimeScript {
        mod_id: String::from("bad_oom_str"),
        relative_path: String::from("scripts/oom1.luau"),
        source: String::from(
            r#"
rw.state.core_ok = false
rw.state.nested.keep = -999
rw.state.big = string.rep("x", 360 * 1024)
rw.state.big2 = string.rep("y", 360 * 1024)
"#,
        ),
        content_hash: [12; 32],
    };
    let bad_oom_chunks = LoadedRuntimeScript {
        mod_id: String::from("bad_oom_chunks"),
        relative_path: String::from("scripts/oom2.luau"),
        source: String::from(
            r"
rw.state.chunks = {}
for i = 1, 2000 do
    rw.state.chunks[i] = buffer.create(1024)
end
",
        ),
        content_hash: [13; 32],
    };
    let bad_oom_and_freeze = LoadedRuntimeScript {
        mod_id: String::from("bad_oom_freeze"),
        relative_path: String::from("scripts/oom3.luau"),
        source: String::from(
            r#"
rw.state.big = string.rep("w", 360 * 1024)
table.freeze(rw.state)
local overflow = string.rep("q", 360 * 1024)
return overflow
"#,
        ),
        content_hash: [14; 32],
    };
    let good_after = LoadedRuntimeScript {
        mod_id: String::from("good_mod"),
        relative_path: String::from("scripts/good.luau"),
        source: String::from(r#"rw.state.after_oom = "recovered""#),
        content_hash: [15; 32],
    };

    let mut pack_bad = base_pack.clone();
    pack_bad.runtime_scripts = vec![
        core_script.clone(),
        bad_oom_big_string,
        bad_oom_chunks,
        bad_oom_and_freeze,
        good_after.clone(),
    ];
    let mut pack_ctrl = base_pack.clone();
    pack_ctrl.runtime_scripts = vec![core_script, good_after];

    let tight_cfg = LuauRuntimeConfig {
        max_memory_bytes: 1024 * 1024,
        instruction_limit: 500_000,
        seed: 0x18_0020,
    };
    let mut rt = LuauRuntime::new(tight_cfg).unwrap();
    let diags = rt.load_mod_pack_isolated(&pack_bad).unwrap();
    assert_eq!(
        diags.len(),
        3,
        "expected 3 isolated OOM diagnostics: {diags:?}"
    );
    for diag in &diags {
        assert!(diag.skipped);
        assert!(
            diag.message.contains("memory limit"),
            "expected MemoryLimitExceeded diagnostic, got: {}",
            diag.message
        );
    }

    let mut rt_ctrl = LuauRuntime::new(tight_cfg).unwrap();
    let ctrl_diags = rt_ctrl.load_mod_pack_isolated(&pack_ctrl).unwrap();
    assert_eq!(ctrl_diags.len(), 0);

    assert!(
        rt.eval_bool(
            "chk",
            r#"
return not table.isfrozen(rw.state)
    and rw.state.big == nil
    and rw.state.chunks == nil
    and rw.state.core_ok == true
    and #rw.state.payload == 4096
    and rw.state.nested.keep == 123
    and rw.state.nested.items[1] == "alpha"
    and rw.state.nested.items[2] == "beta"
    and buffer.readu32(rw.state.buf, 0) == 0xCAFEBABE
    and table.isfrozen(rw.state.frozen)
    and rw.state.frozen.lock == 77
    and rw.state.cyc.self == rw.state.cyc
    and rw.state.after_oom == "recovered"
"#,
        )
        .unwrap()
    );
    assert_eq!(
        rt.mod_state_hash(),
        rt_ctrl.mod_state_hash(),
        "OOM rollback must restore rw.state bit-for-bit identically to clean control"
    );
    assert_eq!(
        rt.seed_game_mode_state("income_wars").unwrap(),
        "income_wars"
    );

    // Pre-existing mod (`had_env == true`) failing with OOM while mutating both `rw.state` and
    // its own `mod_locals` must restore both AND keep `rw.state` bound to the real host table!
    let mut rt_existing = LuauRuntime::new(tight_cfg).unwrap();
    rt_existing
        .load_mod_script("existing_mod", "saved_local = 55; rw.state.shared = 1")
        .unwrap();
    let hash_before = rt_existing.mod_state_hash();

    let mut pack_existing_fail = base_pack;
    pack_existing_fail.runtime_scripts = vec![LoadedRuntimeScript {
        mod_id: String::from("existing_mod"),
        relative_path: String::from("scripts/fail.luau"),
        source: String::from(
            r#"
saved_local = 999
local_big = string.rep("L", 220 * 1024)
rw.state.shared = 999
rw.state.big = string.rep("S", 220 * 1024)
rw.state.big2 = string.rep("X", 250 * 1024)
"#,
        ),
        content_hash: [16; 32],
    }];
    let ex_diags = rt_existing
        .load_mod_pack_isolated(&pack_existing_fail)
        .unwrap();
    assert_eq!(ex_diags.len(), 1);
    assert_eq!(rt_existing.mod_state_hash(), hash_before);
    assert!(
        rt_existing
            .eval_bool(
                "existing_mod",
                "return saved_local == 55 and local_big == nil and rw.state.shared == 1 and rw.state.big == nil"
            )
            .unwrap()
    );
    // Confirm `existing_mod`'s `rw.state` is still the live host `rw.state` (not a detached clone).
    rt_existing.seed_game_mode_state("sudden_death").unwrap();
    assert!(
        rt_existing
            .eval_bool(
                "existing_mod",
                "return rw.state.mode_active == 'sudden_death'"
            )
            .unwrap()
    );
}

#[test]
fn w18_p1_9_prepare_sandboxed_source_valid_luau_and_bypass_hardening() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 0x18_0009,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();

    // 1. Property access followed by `if` statement:
    //    - Contextual keywords (`t.type`, `t.continue`, `t.export`) compile & run in Luau.
    //    - Reserved keyword property accesses (`t.if`, `t.in`, `t.return`, `t.and`, `t.or`,
    //      `t.not`, `t.while`, `t.until`, `t.elseif`) pass `prepare_sandboxed_source` without
    //      false `unexpected 'end' without matching block` errors (any syntax error comes from
    //      Luau's own parser, never from `prepare_sandboxed_source`).
    rt.load_mod_script(
        "contextual_prop_access",
        r"
local t = { type = 10, continue = 20, export = 30 }
local sum = 0
local a = t.type
if true then sum += a end
local b = t.continue
if true then sum += b end
local c = t.export
if true then sum += c end
rw.state.ctx_prop_sum = sum
",
    )
    .expect("contextual keyword property access followed by if-statement must compile & run");
    assert!(
        rt.eval_bool("chk", "return rw.state.ctx_prop_sum == 60")
            .unwrap()
    );
    for kw in [
        "if", "in", "return", "and", "or", "not", "while", "until", "elseif",
    ] {
        let src = format!("local t = {{}}\nlocal x = t.{kw}\nif true then end");
        if let Err(err) = rt.load_mod_script(&format!("kw_prop_{kw}"), &src) {
            let msg = err.to_string();
            assert!(
                !msg.contains("unexpected 'end'") && !msg.contains("unterminated"),
                "prepare_sandboxed_source misclassified 't.{kw}\\nif': {msg}"
            );
        }
    }

    // 2. Tight number concatenation before `if`-expression (`0x10..if`, `0b101..if`, `1e2..if`, `1e-2..if`).
    //    (Note: `1..if` is also verified directly in `sandbox::tests`; Luau's own lexer requires
    //    exponent/hex/binary or a space before `..` on decimal integers, while all of these were
    //    previously swallowed into `TokKind::Other` by `sandbox.rs:1708`!)
    rt.load_mod_script(
        "tight_num_concat",
        r#"
local s1 = 0x10..if true then "a" else "b"
local s2 = 0b101..if false then "x" else "y"
local s3 = 1e2..if true then "h" else "z"
local s4 = 1e-1..if false then "p" elseif true then "q" else "r"
if s1 == "16a" then
    rw.state.concat_ok = s1 .. "|" .. s2 .. "|" .. s3 .. "|" .. s4
end
"#,
    )
    .expect("tight number concatenation before if-expr must compile & run");
    assert_eq!(
        rt.eval_string("chk", "return rw.state.concat_ok").unwrap(),
        "16a|5y|100h|0.1q"
    );

    // 3. Generic type annotations, nested generics, generic params, type casts, type aliases,
    //    unions/intersections, and function types followed by `if` statements — PLUS comparison `>`.
    rt.load_mod_script(
        "generic_types_and_gt_cmp",
        r"
type Array<T> = { T }
type Map<K, V> = { [K]: V }
type Box<T> = { val: T }
type AliasArr = Array<number>
if true then rw.state.after_type_alias = true end
export type AliasMap<K = string, V = Array<number>> = Map<K, V>
if true then rw.state.after_export_alias = true end

local function single_generic(): Array<number>
    if true then return { 10, 20 } end
    return {}
end

local function nested_generic(): Map<string, Array<number>>
    if true then
        local out: Map<string, Array<number>> = {}
        for k, v in rw.sorted_pairs({ a = { 1, 2 } }) do
            out[k] = v
        end
        return out
    end
    return {}
end

local function generic_fn<T>(x: Array<T>, cb: <U>(U) -> Array<U>): Map<string, Array<T>>
    if true then
        local _ = cb(x[1])
        return { first = x }
    end
    return {}
end

local function union_generic(): nil | Array<number>
    if true then return { 3 } end
    return nil
end

local function fn_returning_generic(): (number) -> Array<number>
    if true then
        return function(n: number): Array<number>
            if n > if true then 0 else 10 then
                return { n }
            end
            return {}
        end
    end
    return function(_: number) return {} end
end

local uninit: Array<number>
if true then uninit = { 5 } end

local cast_val = ({ 7 } :: any) :: Array<number>
if true then rw.state.cast_len = #cast_val end

-- Comparison `>` and `<` before `if`-expr, AND method call `obj:get() > if ...`!
local obj = {
    v = 10,
    get = function(self) return self.v end,
}
local cmp1 = (10 :: number) > if true then 5 else 20
local cmp2 = obj:get() > if false then 99 else 3
local cmp3 = 2 < if true then 8 else 1
local cmp4 = 0
if (({ val = 9 } :: Box<number>).val) > if true then 4 else 100 then
    cmp4 = 1
end

local sg = single_generic()
local ng = nested_generic()
local gf = generic_fn({ 4 }, function(u) return { u } end)
local ug = union_generic()
local fr = fn_returning_generic()(6)

rw.state.gen_total = sg[1] + sg[2] + ng.a[2] + gf.first[1] + (ug :: Array<number>)[1] + fr[1] + uninit[1] + cmp4
rw.state.cmps_ok = cmp1 and cmp2 and cmp3
",
    )
    .expect("typed generic Luau followed by if-statements must compile & run");
    // 10 + 20 + 2 + 4 + 3 + 6 + 5 + 1 = 51
    assert!(
        rt.eval_bool(
            "chk",
            "return rw.state.after_type_alias and rw.state.after_export_alias and rw.state.cast_len == 1 and rw.state.gen_total == 51 and rw.state.cmps_ok"
        )
        .unwrap()
    );

    // 4. Generalized table iteration bypasses MUST ALL remain strictly blocked!
    for (name, bypass) in [
        (
            "bypass_gt_if_expr",
            "for k, v in (function() if 5 > if true then 1 else 2 then end return { a = 1 } end)() do end",
        ),
        (
            "bypass_generic_ret_if",
            "for k, v in (function(): Array<number> if true then return { a = 1 } :: any end return {} end)() do end",
        ),
        (
            "bypass_typeof_gt_inside_generic",
            "for k: Array<typeof(5 > if true then 1 else 2)>, v in { a = 1, b = 2 } do end",
        ),
        (
            "bypass_table_type_typeof_semi",
            "for k: { a: typeof({ 1; if true then 2 else 3 }) }, v in { a = 1, b = 2 } do end",
        ),
        (
            "bypass_tight_concat_if_expr",
            "for k, v in (function() local s = 0x10..if true then 'a' else 'b' return { a = 1 } end)() do end",
        ),
        (
            "bypass_method_call_gt_if_expr",
            "local o = { g = function() return 9 end }; for k, v in (function() if o:g() > if true then 1 else 2 then end return { a = 1 } end)() do end",
        ),
        ("bypass_unclosed_generic", "local x: Array<number = {}"),
    ] {
        let err = rt
            .load_mod_script(name, bypass)
            .expect_err(&format!("bypass '{name}' MUST be rejected"));
        let msg = err.to_string();
        if name != "bypass_unclosed_generic" {
            assert!(
                msg.contains("generalized table iteration") || msg.contains("forbidden"),
                "bypass '{name}' must fail via generalized-iteration guard, got: {msg}"
            );
        }
    }

    // 5. Stage 1 `apply_luau_patch` also accepts generic Luau and blocks generalized iteration.
    let mut drafts = PrototypeDrafts::default();
    apply_luau_patch(
        "typed_patch",
        r#"
local function pick(): Array<number>
    if true then return { 1 } end
    return {}
end
local _ = 0x10..if true then "a" else "b"
local _p = pick()
"#,
        &mut drafts,
        LuauRuntimeConfig::default(),
    )
    .expect("Stage 1 patcher must accept valid generic Luau and tight concat");
}

#[test]
fn w18_p1_10_mod_state_hash_readonly_metatables_and_cfuncs() {
    let cfg = LuauRuntimeConfig {
        seed: 0x18_0010,
        ..LuauRuntimeConfig::default()
    };

    // 1. Frozen vs unfrozen table in `rw.state` (and `rw.state` itself) produces distinct hashes,
    //    while matching deterministically across two independent VMs.
    let mut rt_unfrozen = LuauRuntime::new(cfg).unwrap();
    let mut rt_frozen_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_frozen_b = LuauRuntime::new(cfg).unwrap();
    rt_unfrozen
        .load_mod_script("m", "rw.state.p = { v = 1 }")
        .unwrap();
    rt_frozen_a
        .load_mod_script("m", "rw.state.p = table.freeze({ v = 1 })")
        .unwrap();
    rt_frozen_b
        .load_mod_script("m", "rw.state.p = table.freeze({ v = 1 })")
        .unwrap();
    assert_ne!(
        rt_unfrozen.mod_state_hash(),
        rt_frozen_a.mod_state_hash(),
        "frozen vs unfrozen table in rw.state MUST produce distinct mod_state_hash()"
    );
    assert_eq!(
        rt_frozen_a.mod_state_hash(),
        rt_frozen_b.mod_state_hash(),
        "identical frozen tables must hash identically across independent VMs"
    );

    let mut rt_root_unfrozen = LuauRuntime::new(cfg).unwrap();
    let mut rt_root_frozen = LuauRuntime::new(cfg).unwrap();
    rt_root_unfrozen
        .load_mod_script("core", "rw.state.k = 1")
        .unwrap();
    rt_root_frozen
        .load_mod_script("core", "rw.state.k = 1; table.freeze(rw.state)")
        .unwrap();
    assert_ne!(
        rt_root_unfrozen.mod_state_hash(),
        rt_root_frozen.mod_state_hash(),
        "frozen vs unfrozen rw.state root MUST produce distinct mod_state_hash()"
    );

    // 2. Distinct metatables (`{ __index = { v = 1 } }` vs `{ __index = { v = 2 } }` vs none vs empty)
    //    produce pairwise distinct hashes, and self-referential/cyclic/deep metatables never loop!
    let mut rt_mt1_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_mt1_b = LuauRuntime::new(cfg).unwrap();
    let mut rt_mt2 = LuauRuntime::new(cfg).unwrap();
    let mut rt_mt_empty = LuauRuntime::new(cfg).unwrap();
    let mut rt_mt_none = LuauRuntime::new(cfg).unwrap();

    let mt1_src = "rw.state.p = setmetatable({}, { __index = { v = 1 } })";
    rt_mt1_a.load_mod_script("m", mt1_src).unwrap();
    rt_mt1_b.load_mod_script("m", mt1_src).unwrap();
    rt_mt2
        .load_mod_script(
            "m",
            "rw.state.p = setmetatable({}, { __index = { v = 2 } })",
        )
        .unwrap();
    rt_mt_empty
        .load_mod_script("m", "rw.state.p = setmetatable({}, {})")
        .unwrap();
    rt_mt_none.load_mod_script("m", "rw.state.p = {}").unwrap();

    let h_mt1_a = rt_mt1_a.mod_state_hash();
    let h_mt1_b = rt_mt1_b.mod_state_hash();
    let h_mt2 = rt_mt2.mod_state_hash();
    let h_mt_empty = rt_mt_empty.mod_state_hash();
    let h_mt_none = rt_mt_none.mod_state_hash();

    assert_eq!(h_mt1_a, h_mt1_b);
    assert_ne!(h_mt1_a, h_mt2);
    assert_ne!(h_mt1_a, h_mt_empty);
    assert_ne!(h_mt1_a, h_mt_none);
    assert_ne!(h_mt_empty, h_mt_none);

    // Self-referential metatable, mutual metatable cycle, and 1000-deep metatable chain.
    let cycle_mt_src = r"
local s = { a = 1 }
setmetatable(s, s)
rw.state.self_mt = s

local m1 = { x = 1 }
local m2 = { y = 2 }
setmetatable(m1, m2)
setmetatable(m2, m1)
rw.state.mutual_mt = m1

local chain = { base = true }
for i = 1, 1000 do
    local next_t = {}
    setmetatable(next_t, chain)
    chain = next_t
end
rw.state.mt_chain = chain
";
    let mut rt_cyc_a = LuauRuntime::new(cfg).unwrap();
    let mut rt_cyc_b = LuauRuntime::new(cfg).unwrap();
    rt_cyc_a.load_mod_script("m", cycle_mt_src).unwrap();
    rt_cyc_b.load_mod_script("m", cycle_mt_src).unwrap();
    let start = Instant::now();
    let h_cyc_a = rt_cyc_a.mod_state_hash();
    let h_cyc_b = rt_cyc_b.mod_state_hash();
    assert!(
        start.elapsed() < Duration::from_millis(100),
        "cyclic/deep metatable state hash took {:?}",
        start.elapsed()
    );
    assert_eq!(h_cyc_a, h_cyc_b);

    // 3. C-function globals in `mod_locals` (and `rw.state`): `math.sin` vs `math.cos` vs `nil`
    //    vs host Rust C functions (`rw.rng_next_u32` vs `rw.rng_range` vs `tostring` vs `string.format`)
    //    ALL produce pairwise distinct, 100% deterministic hashes across independent VMs!
    let cases: &[(&str, &str)] = &[
        ("nil", "local _ = 1"),
        ("math.sin", "fn_ref = math.sin"),
        ("math.cos", "fn_ref = math.cos"),
        ("rw.rng_next_u32", "fn_ref = rw.rng_next_u32"),
        ("rw.rng_range", "fn_ref = rw.rng_range"),
        ("tostring", "fn_ref = tostring"),
        ("string.format", "fn_ref = string.format"),
    ];
    let mut hashes: Vec<(&str, [u8; 32])> = Vec::new();
    for &(label, src) in cases {
        let mut vm_a = LuauRuntime::new(cfg).unwrap();
        let mut vm_b = LuauRuntime::new(cfg).unwrap();
        vm_a.load_mod_script("cfunc_mod", src).unwrap();
        vm_b.load_mod_script("cfunc_mod", src).unwrap();
        let ha = vm_a.mod_state_hash();
        let hb = vm_b.mod_state_hash();
        assert_eq!(
            ha, hb,
            "C-function global '{label}' MUST hash identically across independent VMs (zero raw pointers)"
        );
        hashes.push((label, ha));
    }
    for i in 0..hashes.len() {
        for j in (i + 1)..hashes.len() {
            assert_ne!(
                hashes[i].1, hashes[j].1,
                "C-function globals '{}' and '{}' MUST produce distinct mod_state_hash()",
                hashes[i].0, hashes[j].0
            );
        }
    }

    // Dynamic unindexed C closure (e.g. `rw.sorted_pairs` iterator) also hashes deterministically
    // across two independent VMs without leaking raw pointers!
    let mut vm_dyn_a = LuauRuntime::new(cfg).unwrap();
    let mut vm_dyn_b = LuauRuntime::new(cfg).unwrap();
    let dyn_src = "dyn_iter = rw.sorted_pairs({ a = 1 }); rw.state.f = math.sin";
    vm_dyn_a.load_mod_script("dyn_mod", dyn_src).unwrap();
    vm_dyn_b.load_mod_script("dyn_mod", dyn_src).unwrap();
    assert_eq!(vm_dyn_a.mod_state_hash(), vm_dyn_b.mod_state_hash());

    let mut vm_dyn_diff = LuauRuntime::new(cfg).unwrap();
    vm_dyn_diff
        .load_mod_script(
            "dyn_mod",
            "dyn_iter = rw.sorted_pairs({ a = 1 }); rw.state.f = math.cos",
        )
        .unwrap();
    assert_ne!(vm_dyn_a.mod_state_hash(), vm_dyn_diff.mod_state_hash());
}

#[test]
fn w19_luau748_explicit_type_instantiation_indexers_and_cast_runtime_parity() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 0x19_0003,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();

    // 1. Valid Luau 748 explicit type instantiation (`f<<...>>`), `{ read/write [K]: V }`
    //    table-type indexers, primitive-named generics (`type number<T>`), and valid `::` casts
    //    before `<`/`>` MUST compile & execute cleanly inside the sandboxed LuauRuntime.
    rt.load_mod_script(
        "w19_valid_luau748_types",
        r#"
type Array<T> = { T }
type Map<K, V> = { [K]: V }
type Box<T> = number
type MyType = number
type number<T> = { T }
type ReadTable = { read [{ a: number; b: string }]: Array<number> }
type WriteTable = { write [Map<string, number>]: Array<string> }
type TypeofIdx = { read [typeof(5 > if true then 1 else 2)]: number }

local function id<T>(x: T): T
    return x
end

local g1 = id<<number>>
if g1(10) == 10 then
    rw.state.eti_basic = g1(10)
end

local g2 = id<<Array<number>>>
if g2({ 3, 4 })[2] == 4 then
    rw.state.eti_nested = g2({ 3, 4 })[2]
end

local g3 = id<<Map<string, Array<number>>>>
if g3({ k = { 7 } }).k[1] == 7 then
    rw.state.eti_deep = g3({ k = { 7 } }).k[1]
end

local g4 = id<<typeof(5 > if true then 1 else 2)>>
if g4(true) then
    rw.state.eti_typeof = true
end

local g5 = id<<>>
if g5(5) == 5 then
    rw.state.eti_empty = 5
end

local g6 = id<<<U>(U) -> U>>
if g6(id)(6) == 6 then
    rw.state.eti_fn_type = 6
end

local g7 = (id)<<{ read [Array<number>]: Array<string> }>>
if g7(true) then
    rw.state.eti_paren_indexer = true
end

local holder = {
    fn = id,
    typeof = function<T>(_self, x: T): T
        return x
    end,
}
local g8 = holder["fn"]<<number>>
if g8(8) == 8 then
    rw.state.eti_index = 8
end
local m_res = holder:typeof<<number>>(9)
if m_res == 9 then
    rw.state.eti_method_typeof = 9
end

local prim_arr: number<string> = { "ok" }
if prim_arr[1] == "ok" then
    rw.state.prim_generic = true
end
local _uninit_prim: number<string>
if true then
    rw.state.prim_uninit = true
end

local a: any, b, c = 1, 2, 3
local ok1 = (a :: number) < b
local ok2 = a :: (number) < b and c > if true then 1 else 2
local ok3 = a :: number? < b and c > if true then 1 else 2
local ok4 = a :: Box<number> < b and c > if true then 1 else 2
local ok5 = a :: typeof(1) < b and c > if true then 1 else 2
local ok6 = (c :: MyType) > if true then 1 else 2
local ok7 = c :: MyType > if true then 1 else 2
local ok8 = a :: number <= if true then 1 else 0
local ok9 = c :: number >= if true then 3 else 10
local ok10 = (1 :: number) < b
local x_arr: Array<number> = { 11 }
local y_map: Map<string, Array<number>> = { m = { 12 } }

rw.state.casts_ok = ok1 and ok2 and ok3 and ok4 and ok5 and ok6 and ok7 and ok8 and ok9 and ok10
rw.state.totals = rw.state.eti_basic + rw.state.eti_nested + rw.state.eti_deep + rw.state.eti_empty
    + rw.state.eti_fn_type + rw.state.eti_index + rw.state.eti_method_typeof + x_arr[1] + y_map.m[1]
"#,
    )
    .expect("valid Luau 748 explicit type instantiation, indexers, and casts must execute cleanly");

    // 10 + 4 + 7 + 5 + 6 + 8 + 9 + 11 + 12 = 72
    assert!(
        rt.eval_bool(
            "chk",
            "return rw.state.eti_typeof and rw.state.eti_paren_indexer and rw.state.prim_generic and rw.state.prim_uninit and rw.state.casts_ok and rw.state.totals == 72"
        )
        .unwrap()
    );

    // 2. Generalized-iteration bypasses involving `f<<...>>` and `::` casts MUST remain 100% blocked!
    for (name, bypass) in [
        (
            "w19_bypass_eti_standalone_if",
            "local function id<T>(x: T) return x end; for k, v in (function() local g = id<<number>> if true then return { a = 1 } end return {} end)() do end",
        ),
        (
            "w19_bypass_eti_nested_if",
            "type Array<T> = { T }; local function id<T>(x: T) return x end; for k, v in (function() local g = id<<Array<number>>> if true then return { a = 1 } end return {} end)() do end",
        ),
        (
            "w19_bypass_eti_direct_call",
            "local function id<T>(x: T) return x end; for k, v in id<<typeof({ a = 1 })>>({ a = 1 }) do end",
        ),
        (
            "w19_bypass_cast_mytype_gt_if",
            "type MyType = number; for k, v in (function() local a: any = 5; if a :: MyType > if true then 1 else 2 then return { a = 1 } end return {} end)() do end",
        ),
        (
            "w19_bypass_cast_opt_lt_if",
            "for k, v in (function() local a: any = 1; if a :: number? < if true then 2 else 0 then return { a = 1 } end return {} end)() do end",
        ),
        (
            "w19_bypass_if_expr_in_for",
            "local t = { a = 1, b = 2 }; for k, v in (if true then t else t) do end",
        ),
    ] {
        let err = rt
            .load_mod_script(name, bypass)
            .expect_err(&format!("bypass '{name}' MUST be blocked"));
        let msg = err.to_string();
        assert!(
            msg.contains("generalized table iteration") || msg.contains("forbidden"),
            "bypass '{name}' must fail via generalized-iteration guard, got: {msg}"
        );
    }

    // 3. Stage 1 `apply_luau_patch` also accepts `f<<...>>` and `{ read [K]: V }`.
    let mut drafts = PrototypeDrafts::default();
    apply_luau_patch(
        "w19_typed_patch",
        r"
type Array<T> = { T }
type Idx = { read [Array<number>]: Array<string> }
local function id<T>(x: T): T return x end
local g = id<<Array<number>>>
if g({ 1 })[1] == 1 then
    local _ = g({ 2 })
end
",
        &mut drafts,
        LuauRuntimeConfig::default(),
    )
    .expect("Stage 1 patcher must accept valid Luau 748 explicit type instantiation");
}
