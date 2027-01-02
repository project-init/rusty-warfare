use super::*;
use rw_modding::{PrototypeDrafts, apply_luau_patch};

fn pack_dir(unit: &str) -> TempModDir {
    let dir = TempModDir::new("contracts");
    dir.write(
        "orchid/mod.toml",
        "id='orchid'\nname='Orchid'\nversion='1.0.0'",
    );
    dir.write(
        "orchid/data/units/test.toml",
        &format!("code_name='yard'\nhp=50\n{unit}"),
    );
    dir.write(
        "orchid/data/weapons/test.toml",
        "code_name='squall'\ndamage=5\nreload_ticks=75",
    );
    dir
}

#[test]
fn invalid_structured_settings_must_identify_the_bad_field() {
    let mut missed = vec![];
    for (field, setting) in [
        ("armorr", "77"),
        ("steering_modle", "'tracked'"),
        ("dive_model", "'submraine'"),
        ("win_condition", "'annihlilation'"),
    ] {
        let dir = pack_dir("");
        let (file, kind, key) = if field == "win_condition" {
            ("game_modes", "game_modes", "mode")
        } else {
            ("units", "units", "yard")
        };
        let path = format!("orchid/data/{file}/test.toml");
        let base = if file == "units" {
            "code_name='yard'\nhp=50"
        } else {
            "code_name='mode'"
        };
        dir.write(&path, &format!("{base}\n{field}={setting}"));
        let check = |phase| match ModLoader::new().load_directory(dir.path()) {
            Ok(_) => Some(format!("{phase}.{field}")),
            Err(e) => {
                assert!(e.to_string().contains(field), "{e}");
                None
            }
        };
        missed.extend(check("file"));
        dir.write(&path, base);
        dir.write(
            "orchid/data/patches.luau",
            &format!("data.{kind}['orchid:{key}'].{field}={setting}"),
        );
        missed.extend(check("patch"));
    }
    assert!(missed.is_empty(), "{missed:?}");
}

#[test]
fn empty_rosters_remain_explicit_and_never_enable_building() {
    let dir = pack_dir("role='builder'\ncan_build=[]\ncan_produce=[]");
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    assert_eq!(
        pack.registry.units[0].traits.can_build_structures,
        Some(false)
    );
    dir.write(
        "orchid/data/patches.luau",
        "local u=data.units['orchid:yard']; assert(#u.can_produce==0 and #u.can_build==0)",
    );
    ModLoader::new().load_directory(dir.path()).unwrap();
}

const BASE: &str = "[[turrets]]\nname='base'\nweapon='squall'\noffset_x=1.0\n";
const CHILD: &str = "[[turrets]]\nname='child'\nweapon='squall'\nparent='base'\noffset_x=0.5\n";

#[test]
fn child_first_mounts_cannot_silently_fall_back_to_the_hull() {
    let dir = pack_dir(&format!("{CHILD}{BASE}"));
    // Child-before-parent turret declarations (e.g. Experimental Tank cannons before bases, G33)
    // must bake and preserve their parent reference instead of dropping back to the hull.
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let turrets = &pack.registry.units[0].traits.turrets;
    assert_eq!(turrets.len(), 2);
    assert_eq!(turrets[0].name, "child");
    assert_eq!(turrets[0].parent.as_deref(), Some("base"));
    assert_eq!(turrets[1].name, "base");
    assert_eq!(turrets[1].parent, None);
}

#[test]
fn invalid_mount_graphs_are_rejected() {
    let mut accepted = vec![];
    for mounts in [
        format!("{BASE}{BASE}"),
        CHILD.to_owned(),
        format!("{BASE}parent='base'"),
        format!("{BASE}parent='child'\n{CHILD}"),
        format!("{BASE}link_reload_with=1"),
        format!("{BASE}link_delay_master=4"),
        format!("{BASE}link_delay_master=1\n{CHILD}link_delay_master=0"),
    ] {
        let dir = pack_dir(&mounts);
        if ModLoader::new().load_directory(dir.path()).is_ok() {
            accepted.push(mounts);
        }
    }
    assert!(accepted.is_empty(), "{accepted:?}");
    let dir = pack_dir(&format!(
        "{BASE}link_reload_with=1\n{CHILD}link_reload_with=0\n[[turrets]]\nname='tip'\nparent='child'\nweapon='squall'"
    ));
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    assert_eq!(
        pack.registry.units[0].traits.turrets[2].parent.as_deref(),
        Some("child")
    );
}

#[test]
fn mount_arc_and_zero_overrides_are_validated_before_activation() {
    let dir = pack_dir(&format!("{BASE}firing_arc_deg=-1.0"));
    assert!(ModLoader::new().load_directory(dir.path()).is_err());
    let dir = pack_dir(&format!(
        "{BASE}turn_rate_deg_per_sec=0.0\narc_degrees=0.0\nrecoil_distance=0.0\nwarmup_ticks=0"
    ));
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let t = &pack.registry.units[0].traits.turrets[0];
    assert_eq!(
        (
            t.turn_rate_per_tick,
            t.arc_degrees,
            t.warmup_ticks,
            t.barrel_length
        ),
        (0, Some(0), Some(0), Fixed::ZERO)
    );
}

#[test]
fn qualified_loadout_references_never_use_another_namespace() {
    let dir = pack_dir("can_build=['missing:yard']");
    assert!(ModLoader::new().load_directory(dir.path()).is_err());
    let dir = pack_dir("");
    dir.write(
        "orchid/data/abilities/test.toml",
        "code_name='zeal'\nspawn_unit='missing:yard'",
    );
    assert!(ModLoader::new().load_directory(dir.path()).is_err());
}

#[test]
fn corrupt_requested_wav_rejects_the_candidate() {
    let dir = pack_dir("");
    dir.write(
        "orchid/data/weapons/test.toml",
        "code_name='squall'\ndamage=5\nsfx='sound.wav'",
    );
    dir.write("orchid/sound.wav", "not a waveform");
    assert!(
        ModLoader::new()
            .load_directory(dir.path())
            .is_err_and(|e| e.to_string().contains("sound.wav"))
    );
}

#[test]
fn failed_hook_restores_captures_aliases_globals_and_shared_random_stream() {
    let run = |seed, action: &str, fails| {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })
        .unwrap();
        rt.load_mod_script(
            "orchid",
            &format!(
                r"
            local counter=0
            rw.state.account={{ready=0}}
            local alias=rw.state.account
            private=0
            rw.on_tick(1,function(ctx,ev)
                -- Keep the same captured bindings in every control and failure case.
                assert(alias.ready == 0 and counter == 0 or ev.tick ~= 2)
                if ev.tick==2 then
                    {action}
                end
            end)
            rw.on_tick(1,function(ctx,ev)
                if ev.tick==3 then ctx:give_credits(0,100*alias.ready+10*counter+private) end
                if ev.tick==4 then ctx:give_credits(0,rw.rng_range(10,99)) end
            end)
        "
            ),
        )
        .unwrap();
        let mut bridge = MockSimBridge::sample();
        let mut payouts = vec![];
        for t in 2..=4 {
            bridge.tick = Tick(t);
            let rep = rt.dispatch_tick(&bridge, bridge.tick);
            assert_eq!(rep.errors.len(), usize::from(t == 2 && fails));
            payouts.extend(rep.mutations);
        }
        (payouts, rt.mod_state_hash())
    };
    let give = |amount| ModMutation::GiveCredits {
        team: TeamId(0),
        amount,
    };
    let edit = "alias.ready=1; counter+=1; rw.rng_range(10,99); ctx:give_credits(0,1000);";
    for (seed, first, second) in [(31408, 14, 47), (201_523, 21, 70), (93177, 52, 68)] {
        let control = run(seed, "", false);
        assert_eq!(control.0, [give(0), give(first)]);
        assert_eq!(run(seed, "error('early')", true), control);
        assert_eq!(
            run(seed, edit, false).0,
            [give(1000), give(110), give(second)]
        );
        for error in ["error('late')", "ev.tick=99"] {
            assert_eq!(
                run(seed, &format!("{edit} private=1; {error}"), true),
                control
            );
        }
    }
}

#[test]
fn explicit_ticks_win_in_both_write_orders_even_when_unchanged() {
    for script in [
        "w.reload_ticks=75; w.reload_seconds=0.5",
        "w.reload_seconds=0.5; w.reload_ticks=75",
        "setmetatable(w,{}); w.reload_seconds=0.5; w.reload_ticks=75",
    ] {
        let dir = pack_dir("");
        dir.write(
            "orchid/data/patches.luau",
            &format!("local w=data.weapons['orchid:squall']; {script}"),
        );
        assert_eq!(
            ModLoader::new()
                .load_directory(dir.path())
                .unwrap()
                .registry
                .weapons[0]
                .reload_ticks,
            75
        );
    }
}

#[test]
fn sparse_and_mixed_patch_lists_fail_atomically() {
    for (field, bad) in [
        ("can_produce", "{[2]='missing'}"),
        ("can_build", "{[0]='yard'}"),
        ("weapons", "{[1]='a',[3]='b'}"),
        ("abilities", "{key='a'}"),
        ("turrets", "{[2]={}}"),
        ("transport_allowed_domains", "{[1.5]='air'}"),
    ] {
        let mut drafts = PrototypeDrafts::default();
        let src = format!("data.units['orchid:yard']={{hp=10,{field}={bad}}}");
        let err = apply_luau_patch("orchid", &src, &mut drafts, LuauRuntimeConfig::default());
        assert!(err.is_err_and(|e| e.to_string().contains(field)), "{field}");
        assert!(drafts.units.is_empty());
    }
}

#[test]
fn ambiguous_short_names_do_not_pick_the_first_pack() {
    let dir = pack_dir("");
    dir.write(
        "birch/mod.toml",
        "id='birch'\nname='Birch'\nversion='1.0.0'",
    );
    dir.write("birch/data/units/test.toml", "code_name='yard'\nhp=100");
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_pack(&pack).unwrap();
    for id in ["observer", "orchid"] {
        rt.load_mod_script(
            id,
            "rw.on_tick(1,function(ctx) ctx:spawn_unit('yard',0,1,1) end)",
        )
        .unwrap();
    }
    let report = rt.dispatch_tick(&MockSimBridge::sample(), Tick(1));
    assert_eq!(report.errors.len(), 1, "{:?}", report.mutations);
    assert!(report.errors[0].error.to_string().contains("birch:yard"));
    assert!(
        matches!(report.mutations.as_slice(),[ModMutation::SpawnUnit{unit_type,..}] if *unit_type==pack.unit_ids_by_name["orchid:yard"])
    );
}

#[test]
fn payouts_recompute_current_recipients_after_departures() {
    let dir = core_copy("payouts_active");
    let mut mgr = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    let rt = mgr.runtime_mut();
    rt.seed_game_mode_state("income_wars").unwrap();
    check_payout(rt, 1800, Some(1500));
    let mut bridge = MockSimBridge::sample();
    bridge.units.clear();
    bridge.tick = Tick(3600);
    let report = rt.dispatch_tick(&bridge, bridge.tick);
    assert!(report.errors.is_empty());
    assert!(
        !report
            .mutations
            .iter()
            .any(|m| matches!(m, ModMutation::GiveCredits { .. }))
    );
}

struct Participants {
    tick: Tick,
    active: Vec<rw_types::PlayerId>,
    live: Option<UnitId>,
}

impl SimModBridge for Participants {
    fn current_tick(&self) -> Tick {
        self.tick
    }
    fn active_players(&self) -> Option<Vec<rw_types::PlayerId>> {
        Some(self.active.clone())
    }
    fn units_in_radius(&self, _: Vec2Fx, _: Fixed, _: Option<UnitFilter>) -> Vec<UnitId> {
        // Simulate an index that still includes the previous occupant of the slot.
        vec![UnitId::new(4, 1), UnitId::new(4, 2), UnitId::new(7, 1)]
    }
    fn unit_hp(&self, u: UnitId) -> Option<i32> {
        (Some(u) == self.live || u.index == 7).then_some(90)
    }
    fn unit_team(&self, _: UnitId) -> Option<TeamId> {
        Some(TeamId(0))
    }
    fn unit_position(&self, u: UnitId) -> Option<Vec2Fx> {
        Some(Vec2Fx::from_ints(if u.index == 7 { 40 } else { 1 }, 1))
    }
    fn team_credits(&self, _: TeamId) -> i32 {
        0
    }
}

#[test]
fn current_wallets_receive_each_grant_once_across_reload() {
    use rw_types::PlayerId;
    let dir = core_copy("wallets");
    let mut manager = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    manager
        .runtime_mut()
        .seed_game_mode_state("income_wars")
        .unwrap();
    let mut totals = [0; 4];
    for (tick, active, expected) in [
        (1_800, vec![2, 3, 0, 1, 255, 2], [1500; 4]),
        (3_600, vec![3, 1, 2], [1500, 3000, 3000, 3000]),
        (5_400, vec![], [1500, 3000, 3000, 3000]),
        (72_000, vec![3, 0, 0], [4000, 3000, 3000, 5500]),
    ] {
        if tick == 3_600 {
            assert!(matches!(
                manager.force_reload(),
                HotReloadOutcome::Reloaded { .. }
            ));
        }
        if tick == 72_000 {
            manager
                .runtime_mut()
                .seed_game_mode_state("sudden_death")
                .unwrap();
        }
        let host = Participants {
            tick: Tick(tick),
            active: active.into_iter().map(PlayerId).collect(),
            live: None,
        };
        let report = manager.runtime_mut().dispatch_tick(&host, host.tick);
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert!(
            !report
                .mutations
                .iter()
                .any(|m| matches!(m, ModMutation::GiveCredits { .. }))
        );
        for (player, amount) in report.player_credits {
            totals[usize::from(player.0)] += amount;
        }
        assert_eq!(totals, expected);
    }
}

#[test]
fn every_delivered_spawn_reaches_both_subscribers_once() {
    for length in [1, 3, 4, 7, 20] {
        let host = MockSimBridge::sample();
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
        rt.load_mod_script(
            "chain",
            &format!(
                r"
            rw.on_tick(1,function(ctx) ctx:spawn_unit(0,0,1,1) end)
            rw.on_spawn(function(ctx,e)
                if e.position.x < {length} then ctx:spawn_unit(0,0,e.position.x+1,1) end
            end)
        "
            ),
        )
        .unwrap();
        rt.load_mod_script(
            "observer",
            "rw.on_spawn(function(ctx,e) ctx:give_credits(1,e.position.x) end)",
        )
        .unwrap();
        let mut report = rt.dispatch_tick(&host, host.tick);
        let mut seen = Vec::new();
        for generation in 1..=length {
            assert!(report.errors.is_empty(), "{:?}", report.errors);
            let [
                ModMutation::SpawnUnit {
                    team,
                    unit_type,
                    position,
                },
            ] = report.mutations.as_slice()
            else {
                panic!("{:?}", report.mutations)
            };
            report = rt.dispatch_spawn(
                &host,
                SpawnEvent {
                    unit: UnitId::new(generation, 1),
                    team: *team,
                    unit_type: *unit_type,
                    position: *position,
                },
            );
            assert!(report.errors.is_empty(), "{:?}", report.errors);
            let Some(ModMutation::GiveCredits {
                team: TeamId(1),
                amount,
            }) = report.mutations.pop()
            else {
                panic!("{:?}", report.mutations)
            };
            seen.push(u32::try_from(amount).unwrap());
        }
        assert_eq!(seen, (1..=length).collect::<Vec<_>>());
        assert_eq!(report.mutations, []);
    }
}

#[test]
fn radius_and_direct_reads_exclude_dead_reused_and_moved_handles() {
    let mut host = Participants {
        tick: Tick(1),
        active: vec![],
        live: None,
    };
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "oracle",
        r"
        local function verify(ctx, e, alive)
            assert(ctx:is_alive(e.unit)==alive)
            assert((ctx:unit_hp(e.unit)~=nil)==alive)
            assert((ctx:unit_position(e.unit)~=nil)==alive)
            assert((ctx:unit_team(e.unit)~=nil)==alive)
            local a = ctx:units_in_radius(1,1,0.5)
            local b = ctx:units_in_radius(1,1,0.5,{team=0})
            assert(#a == #b and #a == (if alive then 1 else 0))
            if alive then assert(a[1].generation == e.unit.generation) end
        end
        rw.on_spawn(function(ctx,e) verify(ctx,e,true) end)
        rw.on_death(function(ctx,e) verify(ctx,e,false) end)
    ",
    )
    .unwrap();
    for generation in [1, 2] {
        let unit = UnitId::new(4, generation);
        let team = TeamId(0);
        let unit_type = UnitTypeId(0);
        let position = Vec2Fx::from_ints(1, 1);
        host.live = Some(unit);
        let report = rt.dispatch_spawn(
            &host,
            SpawnEvent {
                unit,
                team,
                unit_type,
                position,
            },
        );
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        host.live = None;
        let report = rt.dispatch_death(
            &host,
            DeathEvent {
                unit,
                team,
                unit_type,
                position,
                killer: None,
            },
        );
        assert!(report.errors.is_empty(), "{:?}", report.errors);
    }
}

#[test]
fn corrupt_or_truncated_reloads_keep_the_last_good_sound() {
    let valid = include_bytes!("../../../../examples/mods/neon_vanguard/assets/rail_fire.wav");
    for isolate_errors in [false, true] {
        let dir = pack_dir("");
        dir.write(
            "orchid/data/weapons/test.toml",
            "code_name='squall'\ndamage=5\nsfx='sound.wav'",
        );
        let path = dir.path().join("orchid/sound.wav");
        fs::write(&path, valid).unwrap();
        let mut manager = HotReloadManager::new_with_options(
            dir.path(),
            LuauRuntimeConfig::default(),
            rw_modding::ModLoadOptions {
                isolate_errors,
                ..Default::default()
            },
        )
        .unwrap();
        let mut wrong_codec = valid.to_vec();
        wrong_codec[20] = 5;
        for invalid in [&valid[..35], &wrong_codec, b"not a waveform"] {
            fs::write(&path, invalid).unwrap();
            assert!(
                matches!(manager.poll_changes(),HotReloadOutcome::RolledBack{error_message,..} if error_message.contains("sound.wav"))
            );
            assert_eq!(manager.mod_pack().weapon_sfx.len(), 1);
            fs::write(&path, valid).unwrap();
            assert!(matches!(
                manager.poll_changes(),
                HotReloadOutcome::Reloaded { .. }
            ));
        }
    }
}

#[test]
fn failed_calls_restore_nested_captures_buffers_and_prior_commits() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "orchid",
        r"
        local function new_account(initial: number)
            local total, saved = initial, buffer.create(1)
            local function credit(n: number): number
                total += n
                buffer.writeu8(saved,0,total)
                return total
            end
            return credit, function() return total+buffer.readu8(saved,0) end
        end
        local add, balance = new_account(2)
        local object = {score=0}
        object.alias = object
        rw.on_tick(1,function(ctx)
            object.score=add(1)
        end)
        rw.on_tick(1,function(ctx,e)
            add(7)
            object.score=88
            table.freeze(object)
            object={score=99}
            if e.tick==1 then error('late') else while true do end end
        end)
        rw.on_tick(1,function(ctx)
            assert(rawequal(object.alias,object) and not table.isfrozen(object))
            ctx:give_credits(0, object.score*100+balance())
        end)
    ",
    )
    .unwrap();
    let mut bridge = MockSimBridge::sample();
    for (tick, expected) in [(1, 306), (2, 408), (3, 510)] {
        bridge.tick = Tick(tick);
        let report = rt.dispatch_tick(&bridge, bridge.tick);
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert_eq!(
            report.mutations,
            vec![ModMutation::GiveCredits {
                team: TeamId(0),
                amount: expected
            }]
        );
    }
}

#[test]
fn iterator_progress_is_transactional_and_cannot_escape_in_a_thread() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "orchid",
        r"
        local next_item = rw.sorted_pairs({a=1,b=2,c=3})
        local digits = ('456'):gmatch('%d')
        local prior = coroutine.create(function() return 9 end)
        rw.on_tick(1,function()
            next_item()
            digits()
            coroutine.resume(prior)
        end)
        rw.on_tick(1,function(ctx)
            assert(coroutine.status(prior)=='suspended')
            local k,n=next_item()
            local read=coroutine.wrap(function() return tonumber(digits()) end)
            ctx:give_credits(0,n*10+read())
        end)
    ",
    )
    .unwrap();
    let mut host = MockSimBridge::sample();
    for (tick, amount) in [(1, 14), (2, 25), (3, 36)] {
        host.tick = Tick(tick);
        let report = rt.dispatch_tick(&host, host.tick);
        assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
        assert!(
            report.errors[0]
                .error
                .to_string()
                .contains("hook boundaries")
        );
        assert_eq!(
            report.mutations,
            vec![ModMutation::GiveCredits {
                team: TeamId(0),
                amount
            }]
        );
    }
}

#[test]
fn strict_nested_settings_and_valid_extension_maps_survive_reload() {
    let dir = pack_dir("dive_model='submarine'");
    dir.write(
        "orchid/data/game_modes/mode.toml",
        "code_name='strange'\nwin_condition='custom_script'\n[extra_rules]\nmy_custom_flag='yes'",
    );
    let mut mgr = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    assert_eq!(
        mgr.mod_pack().game_modes[0].extra_rules["my_custom_flag"],
        "yes"
    );
    for bad in [
        "flight={initial_speeed=1.0}",
        "emitters=[{forward_px=1,lateral_px=2,xtra=0}]",
    ] {
        dir.write(
            "orchid/data/weapons/test.toml",
            &format!("code_name='squall'\ndamage=5\n{bad}"),
        );
        assert!(
            matches!(mgr.poll_changes(), HotReloadOutcome::RolledBack { .. }),
            "{bad}"
        );
    }
    dir.write(
        "orchid/data/weapons/test.toml",
        "code_name='squall'\ndamage=5",
    );
    dir.write(
        "orchid/data/patches.luau",
        "data.units['orchid:yard'].dive_model='submraine'",
    );
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::RolledBack { .. }
    ));
    assert_eq!(
        mgr.registry().units[0].traits.dive_model.as_deref(),
        Some("submarine")
    );
    dir.write(
        "orchid/data/patches.luau",
        "data.units['orchid:yard'].dive_model='amphibious_jet'",
    );
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    assert_eq!(
        mgr.registry().units[0].traits.dive_model.as_deref(),
        Some("amphibious_jet")
    );
}

#[test]
fn patched_empty_rosters_are_distinct_from_omitted_and_populated_choices() {
    let dir = pack_dir("role='builder'\ncan_build=['yard']\ncan_produce=['yard']");
    let mut manager = HotReloadManager::new(dir.path(), LuauRuntimeConfig::default()).unwrap();
    let u = &manager.registry().units[0];
    assert_eq!(u.traits.can_build, vec![u.id]);
    assert_eq!(u.traits.can_produce, vec![u.id]);
    dir.write(
        "orchid/data/patches.luau",
        "local t=data.units['orchid:yard']; t.can_build={}; t.can_produce={}",
    );
    assert!(matches!(
        manager.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    let u = &manager.registry().units[0];
    assert_eq!(u.traits.can_build_structures, Some(false));
    assert!(u.traits.can_build.is_empty() && u.traits.can_produce.is_empty());
    let dir = pack_dir("role='builder'");
    dir.write(
        "orchid/data/patches.luau",
        "local t=data.units['orchid:yard']; assert(t.can_build==nil and t.can_produce==nil)",
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    assert_eq!(pack.registry.units[0].traits.can_build, Vec::new());
    assert_ne!(
        pack.registry.units[0].traits.can_build_structures,
        Some(true)
    );
    let dir = pack_dir("can_build_structures=true\ncan_build=[]");
    assert!(ModLoader::new().load_directory(dir.path()).is_err());
}

#[test]
fn mount_omission_zero_and_small_values_survive_patch_conversion() {
    let dir = pack_dir(&format!("move_speed=0.0\n{BASE}"));
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let mount = &pack.registry.units[0].traits.turrets[0];
    assert!(mount.turn_rate_per_tick > 0);
    assert!(mount.barrel_length > Fixed::ZERO);
    assert!(mount.arc_degrees.is_none() && mount.warmup_ticks.is_none());
    assert_eq!(pack.registry.units[0].move_speed, Fixed::ZERO);
    for value in [0_u16, 1] {
        dir.write("orchid/data/patches.luau",&format!("local t=data.units['orchid:yard'].turrets[1]; t.turn_rate_deg_per_sec={value}; t.warmup_seconds={value}/60; t.arc_degrees={value}; t.recoil_distance={value}; t.firing_arc_deg=0.6"));
        let pack = ModLoader::new().load_directory(dir.path()).unwrap();
        let mount = &pack.registry.units[0].traits.turrets[0];
        assert_eq!(
            (
                mount.turn_rate_per_tick,
                mount.arc_degrees,
                mount.warmup_ticks
            ),
            (value * 3, Some(value), Some(value))
        );
        assert_eq!(mount.barrel_length, Fixed::from_ratio(i64::from(value), 1));
    }
    dir.write(
        "orchid/data/patches.luau",
        "data.units['orchid:yard'].turrets[1].arc_degrees=0.45",
    );
    assert!(
        ModLoader::new()
            .load_directory(dir.path())
            .is_err_and(|e| e.to_string().contains("arc_degrees"))
    );
}

#[test]
fn tracking_follows_clones_and_turrets_and_all_timing_pairs() {
    let mut drafts = PrototypeDrafts::default();
    let src = r"
      data.units['orchid:yard']={
          hp=50,build_time_ticks=75,turn_rate_per_tick=75,deploy_ticks=75,undeploy_ticks=75,shield_regen_delay_ticks=75,
          nuke_spec={build_ticks=75},anti_nuke_spec={build_ticks=75},
          turrets={{name='a',weapon='x',warmup_ticks=75},{name='b',weapon='x',warmup_ticks=10}}
      }
      data.weapons['orchid:x']={damage=1,reload_ticks=75,ramped_reload_ticks=75}
      data.abilities['orchid:z']={cooldown_ticks=75}
    ";
    let config = LuauRuntimeConfig::default();
    apply_luau_patch("orchid", src, &mut drafts, config).unwrap();
    let update = r"
        local u=data.units['orchid:yard']
        local w=table.clone(data.weapons['orchid:x'])
        data.weapons['orchid:x']=w
        local function set(t,x,y)
            assert(rawget(t,x)==75)
            t[y]=0.5
            t[x]=75
        end
        set(u,'build_time_ticks','build_time_seconds')
        set(u,'turn_rate_per_tick','turn_rate_deg_per_sec')
        set(u,'deploy_ticks','deploy_seconds')
        set(u,'undeploy_ticks','undeploy_seconds')
        set(u,'shield_regen_delay_ticks','shield_regen_delay_seconds')
        set(u.nuke_spec,'build_ticks','build_seconds')
        set(u.anti_nuke_spec,'build_ticks','build_seconds')
        u.turrets[2],u.turrets[1]=u.turrets[1],u.turrets[2]
        set(u.turrets[2],'warmup_ticks','warmup_seconds')
        u.turrets[1].warmup_seconds=0.5
        set(w,'reload_ticks','reload_seconds')
        set(w,'ramped_reload_ticks','ramped_reload_seconds')
        set(data.abilities['orchid:z'],'cooldown_ticks','cooldown_seconds')
    ";
    apply_luau_patch("orchid", update, &mut drafts, config).unwrap();
    let u = &drafts.units["orchid:yard"];
    let w = &drafts.weapons["orchid:x"];
    for value in [
        u.build_time_ticks,
        u.turn_rate_per_tick.map(u32::from),
        u.deploy_ticks,
        u.undeploy_ticks,
        u.shield_regen_delay_ticks,
        u.nuke_spec.as_ref().unwrap().build_ticks,
        u.anti_nuke_spec.as_ref().unwrap().build_ticks,
        u.turrets[1].warmup_ticks.map(u32::from),
        w.reload_ticks,
        w.ramped_reload_ticks,
        drafts.abilities["orchid:z"].cooldown_ticks,
    ] {
        assert_eq!(value, Some(75));
    }
    assert_eq!(u.turrets[0].warmup_ticks, None);
    assert_eq!(u.turrets[0].warmup_seconds, Some(0.5));
    apply_luau_patch("orchid","local w=data.weapons['orchid:x']; rawset(w,'reload_seconds',0.5); w.ramped_reload_ticks=nil",&mut drafts,config).unwrap();
    let w = &drafts.weapons["orchid:x"];
    assert_eq!((w.reload_ticks, w.reload_seconds), (None, Some(0.5)));
    assert_eq!(
        (w.ramped_reload_ticks, w.ramped_reload_seconds),
        (None, Some(0.5))
    );
}

#[test]
fn renaming_peer_cannot_redirect_any_script_lookup() {
    for peer in ["birch", "willow"] {
        let dir = pack_dir("");
        for id in [peer, "orchid"] {
            dir.write(
                &format!("{id}/mod.toml"),
                &format!("id='{id}'\nname='{id}'\nversion='1.0.0'"),
            );
            dir.write(
                &format!("{id}/data/units/test.toml"),
                "code_name='yard'\nhp=5",
            );
            dir.write(
                &format!("{id}/data/weapons/test.toml"),
                "code_name='squall'\ndamage=5",
            );
            dir.write(
                &format!("{id}/data/abilities/test.toml"),
                "code_name='zeal'",
            );
        }
        let pack = ModLoader::new().load_directory(dir.path()).unwrap();
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
        rt.load_mod_pack(&pack).unwrap();
        rt.load_mod_script(
            "orchid",
            r"
            rw.on_tick(1,function(ctx)
                assert(ctx:resolve_unit_type('yard')==ctx:resolve_unit_type('orchid:yard'))
                assert(ctx:resolve_weapon('squall')==ctx:resolve_weapon('orchid:squall'))
                assert(ctx:resolve_ability('zeal')==ctx:resolve_ability('orchid:zeal'))
                assert(ctx:resolve_unit_type('missing:yard')==nil)
                assert(ctx:resolve_unit_type('heavy_tank')==0)
                ctx:spawn_unit('yard',0,1,1)
            end)
        ",
        )
        .unwrap();
        for expr in [
            "ctx:resolve_unit_type('yard')",
            "ctx:resolve_weapon('squall')",
            "ctx:resolve_ability('zeal')",
            "ctx:units_in_radius(1,1,1,{unit_type='yard'})",
        ] {
            rt.load_mod_script(
                "observer",
                &format!("rw.on_tick(1,function(ctx) {expr} end)"),
            )
            .unwrap();
        }
        rt.load_mod_script(
            "observer",
            &format!("rw.on_tick(1,function(ctx) ctx:spawn_unit('{peer}:yard',0,1,1) end)"),
        )
        .unwrap();
        let report = rt.dispatch_tick(&MockSimBridge::sample(), Tick(1));
        assert_eq!(report.errors.len(), 4, "{:?}", report.errors);
        for e in report.errors {
            let msg = e.error.to_string();
            assert!(
                msg.contains("orchid:") && msg.contains(&format!("{peer}:")),
                "{msg}"
            );
        }
        let ids = report
            .mutations
            .iter()
            .map(|m| match m {
                ModMutation::SpawnUnit { unit_type, .. } => *unit_type,
                _ => panic!("{m:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            [
                pack.unit_ids_by_name["orchid:yard"],
                pack.unit_ids_by_name[&format!("{peer}:yard")]
            ]
        );
    }
}

#[test]
fn holes_in_fixed_lists_colors_and_emitters_are_errors() {
    for (path, bad) in [
        ("u.footprint_tiles", "{1,2,[4]=3}"),
        ("u.visual.neon_accent", "{1,2,3,[5]=4}"),
        ("w.emitters", "{[2]={forward_px=1,lateral_px=2}}"),
        ("w.salvo_stagger_ticks", "{[1]=0,[3]=3}"),
        ("w.can_target_domains", "{[2]='air'}"),
    ] {
        let mut drafts = PrototypeDrafts::default();
        let src = format!(
            "local u={{hp=1,visual={{}}}}; local w={{damage=1}}; data.units['orchid:yard']=u; data.weapons['orchid:squall']=w; {path}={bad}"
        );
        let e = apply_luau_patch("orchid", &src, &mut drafts, LuauRuntimeConfig::default())
            .unwrap_err();
        assert!(
            e.to_string().contains(path.rsplit('.').next().unwrap()),
            "{e}"
        );
        assert!(drafts.units.is_empty() && drafts.weapons.is_empty());
    }
}

#[test]
fn local_payloads_keep_their_identity_when_core_uses_the_same_name() {
    let dir = pack_dir("");
    dir.write("core/mod.toml", "id='core'\nname='Core'\nversion='1.0.0'");
    dir.write("core/data/units/yard.toml", "code_name='yard'\nhp=100");
    dir.write(
        "orchid/data/abilities/test.toml",
        "code_name='zeal'\nspawn_unit='yard'",
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let payload = pack.registry.abilities[0].spawn_unit.as_deref().unwrap();
    assert_eq!(
        pack.registry.unit_by_code_name(payload).unwrap().code_name,
        "orchid:yard"
    );
    dir.write(
        "orchid/data/abilities/test.toml",
        "code_name='zeal'\nspawn_unit='core:yard'",
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    assert_eq!(
        pack.registry.abilities[0].spawn_unit.as_deref(),
        Some("core:yard")
    );
}

#[test]
fn failed_load_cannot_advance_an_earlier_mods_closure() {
    let dir = pack_dir("");
    dir.write(
        "orchid/mod.toml",
        "id='orchid'\nname='Orchid'\nversion='1.0.0'\nentry_luau='scripts/init.luau'",
    );
    dir.write(
        "orchid/scripts/init.luau",
        "rw.state.advance(); error('late')",
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "core",
        r"
        local n=10
        rw.state.advance=function() n+=1 end
        rw.on_tick(1,function(ctx) ctx:give_credits(0,n) end)
    ",
    )
    .unwrap();
    assert_eq!(rt.load_mod_pack_isolated(&pack).unwrap().len(), 1);
    let report = rt.dispatch_tick(&MockSimBridge::sample(), Tick(1));
    assert_eq!(
        report.mutations,
        [ModMutation::GiveCredits {
            team: TeamId(0),
            amount: 10
        }]
    );
}

#[test]
fn reload_edits_supersede_inherited_weapon_and_mount_delays() {
    let dir = pack_dir(
        "[[turrets]]\nname='gun'\nweapon='squall'\nreload_delay_ticks_f32=70.0\ndeployed_delay_ticks_f32=50.0",
    );
    dir.write(
        "orchid/data/weapons/test.toml",
        "code_name='squall'\ndamage=5\nreload_ticks=75\nreload_delay_ticks_f32=70.0",
    );
    for (edit, expected, precise) in [
        ("w.reload_seconds=5", 300, None),
        ("w.reload_ticks=75", 75, None),
        ("w.reload_delay_ticks_f32=31.5", 32, Some(31.5)),
    ] {
        dir.write(
            "orchid/data/patches.luau",
            &format!("local w=data.weapons['orchid:squall']; {edit}"),
        );
        let pack = ModLoader::new().load_directory(dir.path()).unwrap();
        let weapon = &pack.registry.weapons[0];
        assert_eq!(weapon.reload_ticks, expected);
        assert_eq!(weapon.traits.reload_delay_ticks_f32, precise);
        let mount = &pack.registry.units[0].traits.turrets[0];
        assert_eq!(mount.reload_delay_ticks_f32, None);
        assert_eq!(mount.deployed_delay_ticks_f32, None);
    }
    dir.write("orchid/data/patches.luau","local t=data.units['orchid:yard'].turrets[1]; t.reload_seconds=2; t.deployed_delay_ticks_f32=8.5");
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let t = &pack.registry.units[0].traits.turrets[0];
    assert_eq!(t.reload_delay_ticks_f32, Some(120.0));
    assert_eq!(t.deployed_delay_ticks_f32, Some(8.5));
}

#[test]
fn captured_counter_diverges_before_first_visible_mutation() {
    let new_runtime = || {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
        rt.load_mod_script(
            "sample",
            r"
            local count = 0
            rw.on_tick(1, function(ctx, event)
                if event.tick == 2 then ctx:give_credits(0, count) end
                count += 1
            end)",
        )
        .unwrap();
        rt
    };
    let (mut a, mut b) = (new_runtime(), new_runtime());
    assert_eq!(
        a.try_mod_state_hash().unwrap(),
        b.try_mod_state_hash().unwrap()
    );
    let mut bridge = MockSimBridge::sample();
    bridge.tick = Tick(1);
    let report = a.dispatch_tick(&bridge, bridge.tick);
    assert!(report.errors.is_empty() && report.mutations.is_empty());
    assert_ne!(a.mod_state_hash(), b.mod_state_hash());
    bridge.tick = Tick(2);
    for (rt, amount) in [(&mut a, 1), (&mut b, 0)] {
        assert_eq!(
            rt.dispatch_tick(&bridge, bridge.tick).mutations,
            [ModMutation::GiveCredits {
                team: TeamId(0),
                amount
            }]
        );
    }
}

#[test]
fn captured_graph_includes_nested_functions_and_hook_order() {
    let hash = |order: &str| {
        let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
        rt.load_mod_script(
            "sample",
            &format!(
                r"
            local function make(n)
                local store = {{n}}
                local function get() return store[1] end
                return function() return get() end
            end
            local a,b = {order}
            rw.on_tick(1,a)
            rw.on_tick(1,b)
        "
            ),
        )
        .unwrap();
        rt.try_mod_state_hash().unwrap()
    };
    assert_eq!(hash("make(1),make(2)"), hash("make(1),make(2)"));
    assert_ne!(hash("make(1),make(2)"), hash("make(2),make(1)"));
}

#[test]
fn typed_callbacks_restore_parenthesized_first_statements() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.load_mod_script(
        "typed",
        r"--!strict
        local x = 0
        local function f(t: { a: number }): ()
            (t).a = 1
            x = 1
        end
        local tbl = {v=0}
        local buf = buffer.create(4)
        rw.on_tick(1, function(): ()
            (tbl).v = 999
            error('fail')
        end)
        rw.on_tick(1, function(): ()
            (buffer.writeu32)(buf, 0, 1)
            error('fail')
        end)
        rw.on_tick(1, function()
            assert(tbl.v==0 and buffer.readu32(buf,0)==0)
            local t = {a=0}
            f(t)
            assert(x==1 and t.a==1)
        end)
    ",
    )
    .unwrap();
    let report = rt.dispatch_tick(&MockSimBridge::sample(), Tick(1));
    assert_eq!(report.errors.len(), 2, "{:?}", report.errors);
}

#[test]
fn exhausted_hook_restores_bindings_and_keeps_other_subscribers_running() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        max_memory_bytes: 1024 * 1024,
        instruction_limit: 500_000,
        ..LuauRuntimeConfig::default()
    })
    .unwrap();
    rt.load_mod_script(
        "addon",
        r"
        local pinned = { n = 7 }
        rw.on_tick(1,function()
            assert(pinned.n == 7)
            pinned = {}
            for i = 1,2000 do pinned[i] = buffer.create(4096) end
        end)
        rw.on_tick(1,function() rw.state.bad = true end)
    ",
    )
    .unwrap();
    rt.load_mod_script(
        "core",
        "rw.on_tick(1,function(ctx) ctx:give_credits(0,5) end)",
    )
    .unwrap();
    let before = rt.try_mod_state_hash().unwrap();
    let mut bridge = MockSimBridge::sample();
    for i in 1..=3 {
        bridge.tick = Tick(i);
        let report = rt.dispatch_tick(&bridge, bridge.tick);
        assert_eq!(report.errors.len(), 2, "{:?}", report.errors);
        assert!(
            report
                .errors
                .iter()
                .all(|e| matches!(e.error, ModError::MemoryLimitExceeded { .. }))
        );
        assert_eq!(report.mutations.len(), 1);
        assert_eq!(rt.try_mod_state_hash().unwrap(), before);
    }
}

#[test]
fn oversized_and_sealed_state_is_rejected_before_commit() {
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    for (i, edit) in [
        "rw.state.a=table.create(125001,1)",
        "private=table.create(125001,1)",
        "table.freeze(rw.state)",
        "setmetatable(rw.state, {__newindex=function() error('sealed') end})",
        "table.clear(rw.state)",
    ]
    .iter()
    .enumerate()
    {
        let id = format!("addon_{i}");
        assert!(rt.load_mod_script(&id, edit).is_err(), "{edit}");
        rt.load_mod_script(&id, &format!("rw.on_tick(1,function() {edit} end)"))
            .unwrap();
    }
    rt.load_mod_script(
        "core",
        "rw.on_tick(1,function() rw.state.good=(rw.state.good or 0)+1 end)",
    )
    .unwrap();
    for tick in 1..=2 {
        let report = rt.dispatch_tick(&MockSimBridge::sample(), Tick(tick));
        assert_eq!(report.errors.len(), 5, "{:?}", report.errors);
        rt.seed_game_mode_state("standard_skirmish").unwrap();
    }
    assert!(
        rt.eval_bool("core", "return rw.state.good==2 and rw.state.a==nil")
            .unwrap()
    );
    assert!(rt.try_mod_state_hash().is_ok());
    rt.load_mod_script("core", "rw.state.items=table.create(125001,1)")
        .unwrap();
    assert!(rt.try_mod_state_hash().is_err());
}

#[test]
fn mode_schedule_follows_early_seed_and_pack_rebinding() {
    let dir = pack_dir("");
    let load = |interval| {
        dir.write("orchid/data/game_modes/test.toml", &format!("code_name='payout'\n[extra_rules]\ndividend_interval_ticks='{interval}'\ndividend_credits='7'"));
        ModLoader::new().load_directory(dir.path()).unwrap()
    };
    let mut rt = LuauRuntime::new(LuauRuntimeConfig::default()).unwrap();
    rt.seed_game_mode_state("payout").unwrap();
    rt.load_mod_script(
        "orchid",
        "rw.on_mode_payout(function(ctx,ev) ctx:give_credits(0,ev.dividend_credits) end)",
    )
    .unwrap();
    let bridge = MockSimBridge::sample();
    rt.bind_mod_pack_names(&load(2));
    assert_eq!(rt.dispatch_tick(&bridge, Tick(2)).mutations.len(), 1);
    rt.seed_game_mode_state("payout").unwrap();
    rt.bind_mod_pack_names(&load(3));
    assert_eq!(
        rt.dispatch_tick(&bridge, Tick(4)).mutations,
        [] as [ModMutation; 0]
    );
    assert_eq!(rt.dispatch_tick(&bridge, Tick(6)).mutations.len(), 1);
}

#[test]
fn numeric_draft_fields_reject_nonfinite_and_invalid_domains() {
    let dir = pack_dir("");
    let cases = [
        (
            "units",
            "code_name='yard'\nhp=50",
            "max_attack_range_px move_acceleration move_deceleration direct_build_time_seconds",
        ),
        (
            "units",
            "code_name='yard'\nhp=50\n[laser_defense]",
            "offset_x_px offset_y_px barrel_px",
        ),
        (
            "units",
            "code_name='yard'\nhp=50\n[[turrets]]\nname='gun'\nweapon='squall'",
            "limiting_range_px limiting_min_range_px turn_accel_deg turn_decel_deg recoil_offset_px recoil_out_ticks recoil_return_ticks barrel_x_px barrel_y_px barrel_odd_dx_px barrel_height_px y_axis_scaling warmup_shoot_delay_transfer warmup_calldown_rate reload_delay_ticks_f32 deployed_delay_ticks_f32 aim_offset_spread",
        ),
        (
            "weapons",
            "code_name='squall'\ndamage=5\n[flight]",
            "fixed_arc_rate_px true_gravity_px turn_when_near_deg wobble_amplitude_px wobble_period_ticks",
        ),
        (
            "abilities",
            "code_name='boost'",
            "build_speed_rate boost_speed_mult boost_turn_rate_deg_per_tick boost_energy_drain_per_tick",
        ),
    ];
    for (kind, base, fields) in cases {
        let path = format!("orchid/data/{kind}/test.toml");
        for field in fields.split_whitespace() {
            for value in ["inf", "nan", "-1.0", "0.0"] {
                let valid = match value {
                    "-1.0" => matches!(
                        field,
                        "turn_when_near_deg"
                            | "offset_x_px"
                            | "offset_y_px"
                            | "recoil_offset_px"
                            | "barrel_x_px"
                            | "barrel_y_px"
                            | "barrel_odd_dx_px"
                            | "barrel_height_px"
                    ),
                    "0.0" => !matches!(
                        field,
                        "wobble_period_ticks"
                            | "y_axis_scaling"
                            | "build_speed_rate"
                            | "boost_speed_mult"
                            | "direct_build_time_seconds"
                    ),
                    _ => false,
                };
                dir.write(&path, &format!("{base}\n{field}={value}"));
                let result = ModLoader::new().load_directory(dir.path());
                if valid {
                    result.unwrap();
                } else {
                    let err = result.unwrap_err();
                    assert!(err.to_string().contains(field), "{field}={value} {err}");
                }
            }
        }
        dir.write(&path, base);
    }
}

#[test]
fn expiry_payload_is_resolved_before_baking() {
    let dir = pack_dir("");
    let path = "orchid/data/weapons/payload.toml";
    dir.write(
        path,
        "code_name='burst'\ndamage=1\nspawn_on_expiry_weapon='squall'",
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    assert_eq!(
        pack.registry.weapons[0]
            .traits
            .spawn_on_expiry_weapon
            .as_deref(),
        Some("orchid:squall")
    );
    dir.write(
        path,
        "code_name='burst'\ndamage=1\nspawn_on_expiry_weapon='missing'",
    );
    let err = ModLoader::new().load_directory(dir.path()).unwrap_err();
    assert!(err.to_string().contains("spawn_on_expiry_weapon"));
}

#[test]
fn stable_ids_wrap_around_and_invalid_reservations_are_isolated() {
    let dir = pack_dir("");
    dir.write("core/mod.toml", "id='core'\nname='Core'\nversion='1.0.0'");
    dir.write("core/data/units/base.toml", "code_name='base'\nhp=100");
    let options = rw_modding::ModLoadOptions {
        isolate_errors: true,
        ..Default::default()
    };
    let load = || {
        ModLoader::new()
            .load_directory_with_options(dir.path(), &options)
            .unwrap()
    };
    let path = "orchid/data/ids.toml";
    dir.write(path, "[units]\nyard=65535");
    let pack = load();
    assert_eq!(pack.unit_ids_by_name["orchid:yard"], UnitTypeId(u16::MAX));
    assert_eq!(pack.unit_ids_by_name["core:base"], UnitTypeId(0));
    for invalid in ["core:base", "orchid:unknown", "missing", "other:yard"] {
        dir.write(path, &format!("[units]\n'{invalid}'=9"));
        let pack = load();
        assert_eq!(pack.mod_diagnostics.len(), 1);
        assert_eq!(pack.mod_diagnostics[0].mod_id, "orchid");
        assert_eq!(pack.unit_ids_by_name["core:base"], UnitTypeId(0));
    }
    dir.write(path, "[units]");
    let mut reserved: BTreeMap<_, _> = (1..=u16::MAX)
        .map(|id| (format!("removed:{id}"), UnitTypeId(id)))
        .collect();
    reserved.insert("core:base".into(), UnitTypeId(0));
    let pack = ModLoader::new()
        .load_directory_with_options_preserving_ids(
            dir.path(),
            &options,
            &reserved,
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
    assert_eq!(pack.mod_diagnostics[0].mod_id, "orchid");
    assert_eq!(pack.unit_ids_by_name.len(), 1);
}

#[test]
fn reload_preserves_renamed_folder_on_invalid_manifest_and_bounds_reads() {
    let dir = pack_dir("");
    fs::rename(dir.path().join("orchid"), dir.path().join("orchid_v2")).unwrap();
    let options = rw_modding::ModLoadOptions {
        isolate_errors: true,
        ..Default::default()
    };
    let mut mgr =
        HotReloadManager::new_with_options(dir.path(), LuauRuntimeConfig::default(), options)
            .unwrap();
    let old = mgr.mod_pack().bundle_hash;
    let manifest = "orchid_v2/mod.toml";
    dir.write(manifest, "id='other'\nname='Other'\nversion='1.0.0'");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::RolledBack { .. }
    ));
    assert_eq!(mgr.mod_pack().bundle_hash, old);
    dir.write(manifest, "id = ");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::RolledBack { .. }
    ));
    assert_eq!(mgr.mod_pack().bundle_hash, old);
    dir.write(manifest, "id='orchid'\nname='Orchid'\nversion='1.0.0'");
    let file = fs::File::create(dir.path().join("orchid_v2/large.png")).unwrap();
    file.set_len(32 * 1024 * 1024).unwrap();
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::RolledBack { .. }
    ));
    assert_eq!(mgr.mod_pack().bundle_hash, old);
}

#[cfg(unix)]
#[test]
fn isolated_reload_does_not_follow_disabled_links() {
    let dir = pack_dir("");
    dir.write(
        "disabled/mod.toml",
        "id='disabled'\nname='Disabled'\nversion='1.0.0'",
    );
    std::os::unix::fs::symlink(dir.path(), dir.path().join("disabled/recurse")).unwrap();
    let options = rw_modding::ModLoadOptions {
        enabled_mods: Some(["orchid".to_owned()].into()),
        isolate_errors: true,
        ..Default::default()
    };
    let mut mgr =
        HotReloadManager::new_with_options(dir.path(), LuauRuntimeConfig::default(), options)
            .unwrap();
    dir.write("orchid/data/units/test.toml", "code_name='yard'\nhp=73");
    assert!(matches!(
        mgr.poll_changes(),
        HotReloadOutcome::Reloaded { .. }
    ));
    assert_eq!(mgr.registry().units[0].max_hp, 73);
    std::os::unix::fs::symlink(dir.path(), dir.path().join("orchid/recurse")).unwrap();
    assert!(matches!(
        mgr.force_reload(),
        HotReloadOutcome::RolledBack { .. }
    ));
}

#[test]
fn prerelease_precedence_and_metadata_validation() {
    use rw_modding::{SemVer, VersionReq};
    let order = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    ];
    for pair in order.windows(2) {
        let low = SemVer::parse(pair[0]).unwrap();
        let high = SemVer::parse(pair[1]).unwrap();
        assert!(low < high);
        assert!(
            !VersionReq::parse(&format!(">={high}"))
                .unwrap()
                .matches(low)
        );
    }
    assert_eq!(SemVer::parse("1.0.0-a+01"), SemVer::parse("1.0.0-a+02"));
    for invalid in [
        "01.0.0",
        "1.0.0-",
        "1.0.0-01",
        "1.0.0-a..b",
        "1.0.0+",
        "1.0.0+!",
        "1.0.0+a+b",
    ] {
        assert!(SemVer::parse(invalid).is_none(), "{invalid}");
    }
}

#[test]
fn community_reload_patch_overrides_stock_cannon_precision() {
    let dir = core_copy("cannon_reload");
    dir.write(
        "rebalance/mod.toml",
        "id='rebalance'\nname='Rebalance'\nversion='1.0.0'\n[dependencies]\ncore='*'",
    );
    dir.write(
        "rebalance/data/patches.luau",
        "data.weapons['core:heavy_tank_cannon'].reload_seconds = 5.0",
    );
    let pack = ModLoader::new().load_directory(dir.path()).unwrap();
    let cannon = pack
        .registry
        .weapon_by_code_name("core:heavy_tank_cannon")
        .unwrap();
    assert_eq!(cannon.reload_ticks, 300);
    assert_eq!(cannon.traits.reload_delay_ticks_f32, None);
}
