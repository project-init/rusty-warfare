//! Exercise the installed entry point with a disposable profile and explicit content roots.
#![allow(clippy::expect_used)]
use super::common;
use common::TempDataDir;
use std::{
    path::Path,
    process::{Command, Output},
};

fn client(profile: &Path) -> Command {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut command = Command::new(env!("CARGO_BIN_EXE_rw-client"));
    command
        .current_dir(profile)
        .env("RW_DATA_DIR", profile.join("隔離 profile"))
        .env("RW_MODS_DIR", root.join("mods"))
        .env("RW_MAPS_DIR", root.join("maps"))
        .env("RUST_LOG", "info")
        .env("RW_DISABLE_STUN", "1")
        .env("RW_HEADLESS_AUDIO_SILENT", "1")
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY");
    command
}
fn transcript(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn cli_checks_the_requested_mode_and_one_tick() {
    let dir = TempDataDir::new("launch");
    for (mode, screen, rules) in [
        ("menu", "MainMenu", "standard_skirmish"),
        ("skirmish", "InGame", "standard_skirmish"),
        ("sandbox", "InGame", "sandbox"),
    ] {
        let o = client(dir.path())
            .args(["--mode", mode, "--headless-check"])
            .output()
            .expect("launch");
        let t = transcript(&o);
        assert!(o.status.success(), "{t}");
        for item in [
            screen,
            rules,
            "maps_loaded=70",
            "units_baked=121",
            if mode == "menu" { "tick=9 " } else { "tick=1 " },
            "map_id=",
        ] {
            assert!(t.contains(item), "{mode} missing {item}: {t}");
        }
    }
}

#[test]
fn cli_rejects_ambiguous_and_unknown_options() {
    let dir = TempDataDir::new("cli");
    for args in [
        &["--mode"][..],
        &["--mode", "not-a-mode"],
        &["--unknown"],
        &["--mode", "sandbox", "--mode", "skirmish"],
        &["--gpu-smoke-test", "--mode"],
    ] {
        let o = client(dir.path())
            .arg("--headless-check")
            .args(args)
            .output()
            .expect("launch");
        assert!(
            !o.status.success() && transcript(&o).contains("Usage"),
            "{args:?}: {}",
            transcript(&o)
        );
    }
}

#[test]
fn cli_diagnostics_reject_missing_or_corrupt_content_without_replacing_output() {
    let dir = TempDataDir::new("missing");
    let bad = dir.path().join("bad");
    std::fs::create_dir_all(&bad).expect("test dir");
    for key in ["RW_MODS_DIR", "RW_MAPS_DIR"] {
        for path in [&bad, &dir.path().join("does not exist")] {
            let o = client(dir.path())
                .env(key, path)
                .args(["--headless-check", "--mode", "skirmish"])
                .output()
                .expect("launch");
            assert!(
                !o.status.success() && transcript(&o).contains(key),
                "{key}: {}",
                transcript(&o)
            );
        }
    }
    std::fs::write(bad.join("corrupt.tmx"), "<map>").expect("corrupt fixture");
    let out = dir.path().join("existing.png");
    std::fs::write(&out, b"original").expect("original");
    for gpu in [false, true] {
        let mut cmd = client(dir.path());
        cmd.env("RW_MAPS_DIR", &bad);
        if gpu {
            cmd.arg("--gpu-smoke-test").arg(&out);
        } else {
            cmd.arg("--headless-check");
        }
        let o = cmd.output().expect("launch");
        assert!(
            !o.status.success() && transcript(&o).contains("RW_MAPS_DIR"),
            "{}",
            transcript(&o)
        );
        assert_eq!(std::fs::read(&out).expect("intact"), b"original");
    }
    assert!(
        client(dir.path())
            .arg("--headless-check")
            .output()
            .expect("recovery")
            .status
            .success()
    );
}

#[test]
fn menu_uses_the_active_pack_air_defense() {
    let (app, _profile) = common::isolated_client_app("menu_defense");
    let world = &app.runner.world;
    // The menu starts after eight simulation ticks to show live action.
    assert_eq!(world.tick().0, 8);
    let names: Vec<_> = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.team == rw_types::TeamId(1))
        .filter_map(|u| world.registry().unit(u.unit_type))
        .map(|p| p.code_name.as_str())
        .collect();
    assert!(names.contains(&"core:aa_turret_t1"), "{names:?}");
}

#[test]
fn cli_help_and_version_do_not_need_a_display_or_writable_profile() {
    let dir = TempDataDir::new("help");
    for (arg, label) in [
        ("--help", "Usage"),
        ("-h", "Usage"),
        ("-V", env!("CARGO_PKG_VERSION")),
        ("--version", env!("CARGO_PKG_VERSION")),
    ] {
        let o = client(dir.path()).arg(arg).output().expect("launch");
        assert!(
            o.status.success() && transcript(&o).contains(label),
            "{}",
            transcript(&o)
        );
    }
    assert!(!dir.path().join("隔離 profile").exists());
}
