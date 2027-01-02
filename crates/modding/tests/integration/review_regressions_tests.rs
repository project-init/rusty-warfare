//! Release review regression tests for `rw-modding`:
//!
//! 1. **Defect #5a**: Isolated rollback restores nested table entries in-place so preexisting
//!    closures/upvalues holding references to nested tables NEVER observe rolled-back mutations
//!    (including frozen nested tables).
//! 2. **Defect #5b**: When capturing a required rollback snapshot fails (e.g. a 130,000-element
//!    table exceeds `MAX_STATE_HASH_NODES`), the failing non-core mod script is skipped rather
//!    than executed without rollback protection.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::PathBuf;

use rw_modding::{LoadedRuntimeScript, LuauRuntime, LuauRuntimeConfig, ModLoader};

fn core_mods_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .join("mods")
}

fn script(id: &str, src: &str) -> LoadedRuntimeScript {
    LoadedRuntimeScript {
        mod_id: id.into(),
        relative_path: "scripts/main.luau".into(),
        source: src.into(),
        content_hash: [0; 32],
    }
}

#[test]
fn review_p1_luau_rollback_preserves_nested_table_identity_for_upvalue_readers() {
    let mut pack = ModLoader::new()
        .load_directory(&core_mods_dir())
        .expect("load core mods");
    pack.runtime_scripts = vec![
        script(
            "core",
            "rw.state.score = { count = 7, nested = { tag = 'ok' } }; \
             local score = rw.state.score; \
             local inner = rw.state.score.nested; \
             function read_score() return tostring(score.count) .. ':' .. tostring(inner.tag) end",
        ),
        script(
            "extra",
            r#"rw.state.score.count = 99; rw.state.score.nested.tag = 'mutated'; table.freeze(rw.state.score); error("oops")"#,
        ),
    ];

    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).expect("create runtime");
    let diags = rt
        .load_mod_pack_isolated(&pack)
        .expect("isolated load succeeds");
    assert_eq!(diags.len(), 1, "expected 1 diagnostic from failing mod");
    assert!(diags[0].skipped);

    let observed = rt
        .eval_string(
            "core",
            "return tostring(rw.state.score.count) .. ':' .. tostring(rw.state.score.nested.tag) .. '|' .. read_score()",
        )
        .expect("eval reader");
    assert_eq!(
        observed, "7:ok|7:ok",
        "nested table identity and contents must both roll back in-place"
    );

    // Ensure the table was also unfrozen back to its original mutable state.
    let post_write = rt
        .eval_string("core", "rw.state.score.count = 8; return read_score()")
        .expect("post-rollback mutation succeeds");
    assert_eq!(post_write, "8:ok");
}

#[test]
fn review_p1_luau_skips_community_mod_when_rollback_snapshot_cannot_be_captured() {
    let mut pack = ModLoader::new()
        .load_directory(&core_mods_dir())
        .expect("load core mods");
    pack.runtime_scripts = vec![
        script(
            "core",
            "rw.state.items = table.create(130000, 1); rw.state.total = 7",
        ),
        script("extra", r#"rw.state.total = 99; error("oops")"#),
    ];

    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).expect("create runtime");
    let diags = rt
        .load_mod_pack_isolated(&pack)
        .expect("isolated load succeeds");
    assert_eq!(
        diags.len(),
        1,
        "expected 1 skip diagnostic when snapshot exceeds node budget"
    );
    assert!(diags[0].skipped);
    assert_eq!(diags[0].mod_id, "extra");

    let total = rt
        .eval_string("core", "return tostring(rw.state.total)")
        .expect("eval core total");
    assert_eq!(
        total, "7",
        "skipped community mod must NOT execute or mutate rw.state when snapshot capture fails"
    );
}

struct MinimalBridge(rw_types::Tick);

impl rw_modding::SimModBridge for MinimalBridge {
    fn current_tick(&self) -> rw_types::Tick {
        self.0
    }
    fn units_in_radius(
        &self,
        _: rw_types::Vec2Fx,
        _: rw_types::Fixed,
        _: Option<rw_modding::UnitFilter>,
    ) -> Vec<rw_types::UnitId> {
        Vec::new()
    }
    fn unit_hp(&self, _: rw_types::UnitId) -> Option<i32> {
        None
    }
    fn team_credits(&self, _: rw_types::TeamId) -> i32 {
        0
    }
}

#[test]
fn p3dm002_local_type_does_not_bypass_iteration_hashing_or_rollback_and_preserves_valid_luau() {
    use rw_modding::ModMutation;
    use rw_types::{TeamId, Tick};

    // 1. Both dotted (`function M.hook`) and bare (`function hook`) definitions after `local type`
    //    MUST still guard raw `for .. in` iteration, track upvalue mutations in `mod_state_hash`,
    //    and roll back upvalue mutations when a hook throws an error.
    for (label, decl, register) in [
        (
            "dotted",
            "local M = {}\nlocal type\nfunction M.hook(ctx, ev)",
            "rw.on_tick(1, M.hook)",
        ),
        (
            "bare",
            "local type\nfunction hook(ctx, ev)",
            "rw.on_tick(1, hook)",
        ),
    ] {
        // 1a. Determinism guard: raw `for .. in { ... } do` MUST fail via `__rw_guard_iter`.
        let iter_src = format!(
            r"
            local secret = 0
            {decl}
                for k, v in {{ a = 1, b = 2 }} do
                    secret += v
                end
            end
            {register}
            "
        );
        let mut rt_iter = LuauRuntime::new(LuauRuntimeConfig::default()).expect("create runtime");
        rt_iter
            .load_mod_script("bypass_iter", &iter_src)
            .expect("script loads");
        let rep = rt_iter.dispatch_tick(&MinimalBridge(Tick(1)), Tick(1));
        assert_eq!(
            rep.errors.len(),
            1,
            "{label}: raw `for .. in tbl` after `local type` MUST be rejected by __rw_guard_iter"
        );

        // 1b. State-hash visibility + transactional rollback on upvalues mutated inside the hook.
        let state_src = format!(
            r#"
            local secret = 0
            {decl}
                for _, v in rw.sorted_pairs({{ a = 1, b = 2 }}) do
                    secret += v
                end
                if ev.tick == 2 then error("fail after mutating secret") end
                if ev.tick == 3 then ctx:give_credits(0, secret) end
            end
            {register}
            "#
        );
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).expect("create runtime");
        rt.load_mod_script("bypass_state", &state_src)
            .expect("state script loads");
        let h0 = rt.mod_state_hash();

        let rep1 = rt.dispatch_tick(&MinimalBridge(Tick(1)), Tick(1));
        assert!(
            rep1.errors.is_empty(),
            "{label} tick 1 errors: {:?}",
            rep1.errors
        );
        let h1 = rt.mod_state_hash();
        assert_ne!(
            h0, h1,
            "{label}: mod_state_hash MUST observe upvalue mutation `secret 0 -> 3`"
        );

        let rep2 = rt.dispatch_tick(&MinimalBridge(Tick(2)), Tick(2));
        assert_eq!(rep2.errors.len(), 1, "{label} tick 2 must fail");
        let h2 = rt.mod_state_hash();
        assert_eq!(
            h1, h2,
            "{label}: mod_state_hash MUST roll back to h1 after tick 2 error"
        );

        let rep3 = rt.dispatch_tick(&MinimalBridge(Tick(3)), Tick(3));
        assert!(
            rep3.errors.is_empty(),
            "{label} tick 3 errors: {:?}",
            rep3.errors
        );
        let h3 = rt.mod_state_hash();
        assert_ne!(
            h2, h3,
            "{label}: mod_state_hash MUST observe upvalue mutation `secret 3 -> 6`"
        );
        assert_eq!(
            rep3.mutations,
            vec![ModMutation::GiveCredits {
                team: TeamId(0),
                amount: 6,
            }],
            "{label}: rolled-back tick 2 mutation must NOT leak into tick 3"
        );
    }
}

#[test]
fn p3dm002_local_type_stage1_patch_guard_valid_comparison_and_type_functions() {
    use rw_modding::apply_luau_patch;

    // 1. Stage 1 `data/patches.luau` MUST also guard `for .. in tbl` after `local type`.
    let mut drafts = rw_modding::PrototypeDrafts::default();
    let patch_src = r"
        local type
        function apply()
            local sum = 0
            for k, v in { a = 10, b = 20 } do
                sum += v
            end
            return sum
        end
        apply()
    ";
    let patch_err = apply_luau_patch(
        "patch_bypass",
        patch_src,
        &mut drafts,
        LuauRuntimeConfig::default(),
    )
    .expect_err("Stage 1 patch must reject raw `for .. in tbl` after `local type`");
    assert!(
        patch_err.to_string().contains("non-deterministic")
            || patch_err.to_string().contains("sorted_pairs")
            || patch_err.to_string().contains("table"),
        "unexpected Stage 1 patch error: {patch_err}"
    );

    // 2. Valid Luau `local type` followed by `a = b < c` MUST compile and evaluate cleanly.
    let mut rt_valid = LuauRuntime::new(LuauRuntimeConfig::default()).expect("create runtime");
    rt_valid
        .load_mod_script(
            "valid_local_type",
            "local a, b, c = 0, 1, 2\nlocal type\na = b < c\nrw.state.cmp_ok = a",
        )
        .expect("valid `local type\\na = b < c` must compile and execute");
    assert!(
        rt_valid
            .eval_bool("valid_local_type", "return rw.state.cmp_ok == true")
            .expect("eval cmp_ok")
    );

    // 3. Genuine `type function` and `export type function` declarations continue to compile cleanly.
    let mut rt_type_fn = LuauRuntime::new(LuauRuntimeConfig::default()).expect("create runtime");
    rt_type_fn
        .load_mod_script(
            "valid_type_fn",
            r"
            type function Foo(t)
                for k, v in { a = 1 } do
                end
                return t
            end
            export type function Bar<T>(t)
                return t
            end
            local x: Foo<number> = 42
            rw.state.type_fn_ok = (x == 42)
            ",
        )
        .expect("genuine type function and export type function must compile cleanly");
    assert!(
        rt_type_fn
            .eval_bool("valid_type_fn", "return rw.state.type_fn_ok == true")
            .expect("eval type_fn_ok")
    );
}
