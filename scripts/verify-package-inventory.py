#!/usr/bin/env python3
"""Verify that a packaged Rusty Warfare bundle contains the complete expected stock inventory.

Runs the bundle's own `rw-headless mcp` server from an unrelated working directory with
`RW_MODS_DIR` and `RW_MAPS_DIR` unset so standalone asset auto-discovery is exercised end to end.
Fails loudly on any missing map, unit, weapon, ability, game mode, substitution, duplicate, or invalid asset.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

EXPECTED_MAP_COUNT = 70
EXPECTED_UNIT_COUNT = 121
EXPECTED_WEAPON_COUNT = 104
EXPECTED_ABILITY_COUNT = 32
EXPECTED_MODE_COUNT = 8


def _collect_toml_codes(
    paths: list[Path], array_key: str, prefix: str = "core:"
) -> list[str]:
    codes: list[str] = []
    for path in sorted(paths):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for entry in data.get(array_key, []):
            raw = entry["code_name"]
            codes.append(raw if ":" in raw else f"{prefix}{raw}")
    return sorted(codes)


def _collect_reference_inventory(repo_root: Path):
    maps_dir = repo_root / "maps"
    core_data = repo_root / "mods" / "core" / "data"

    expected_maps = sorted(
        [p.stem for p in maps_dir.glob("*.tmx")]
        + [
            p.stem
            for sub in ("survival", "challenge", "campaign")
            for p in (maps_dir / sub).glob("*.tmx")
        ]
    )
    expected_units = _collect_toml_codes(
        list((core_data / "units").glob("*.toml")), "units"
    )
    expected_weapons = _collect_toml_codes(
        list((core_data / "weapons").glob("*.toml")), "weapons"
    )
    expected_abilities = _collect_toml_codes(
        list((core_data / "abilities").glob("*.toml")), "abilities"
    )
    expected_modes = _collect_toml_codes(
        list((core_data / "game_modes").glob("*.toml")), "game_modes"
    )

    checks = [
        ("maps", expected_maps, EXPECTED_MAP_COUNT),
        ("units", expected_units, EXPECTED_UNIT_COUNT),
        ("weapons", expected_weapons, EXPECTED_WEAPON_COUNT),
        ("abilities", expected_abilities, EXPECTED_ABILITY_COUNT),
        ("game_modes", expected_modes, EXPECTED_MODE_COUNT),
    ]
    for label, items, expected_len in checks:
        if len(items) != expected_len or len(set(items)) != expected_len:
            raise RuntimeError(
                f"reference {label} inventory unexpected: {len(items)} ({len(set(items))} unique), "
                f"expected {expected_len}"
            )
    return {
        "maps": expected_maps,
        "units": expected_units,
        "weapons": expected_weapons,
        "abilities": expected_abilities,
        "game_modes": expected_modes,
    }


def _call_mcp(headless_bin: Path, work_dir: Path, data_dir: Path):
    env = {
        k: v for k, v in os.environ.items() if k not in ("RW_MODS_DIR", "RW_MAPS_DIR")
    }
    env["RW_DATA_DIR"] = str(data_dir)
    env["RW_HEADLESS_AUDIO_SILENT"] = "1"
    env["RW_DISABLE_STUN"] = "1"

    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr_file,
        subprocess.Popen(
            [str(headless_bin), "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            encoding="utf-8",
            cwd=str(work_dir),
            env=env,
        ) as proc,
    ):
        seq = 0

        def call(name: str, **args):
            nonlocal seq
            seq += 1
            req = {
                "jsonrpc": "2.0",
                "id": seq,
                "method": "tools/call",
                "params": {"name": name, "arguments": args},
            }
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                stderr_file.flush()
                stderr_file.seek(0)
                stderr = stderr_file.read()
                raise RuntimeError(f"rw-headless exited early on {name}: {stderr}")
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(f"{name} RPC error: {reply['error']}")
            result = reply["result"]
            payload = json.loads(result["content"][0]["text"])
            if result.get("isError"):
                raise RuntimeError(f"{name} error: {payload}")
            return payload

        try:
            validation = call("validate_assets")
            catalog = call("inspect_catalog")
        finally:
            if proc.stdin:
                proc.stdin.close()
    return validation, catalog


def _assert_exact_set(label: str, actual: list[str], expected: list[str]):
    actual_sorted = sorted(actual)
    if actual_sorted != expected or len(actual) != len(set(actual)):
        missing = sorted(set(expected) - set(actual_sorted))
        extra = sorted(set(actual_sorted) - set(expected))
        raise RuntimeError(
            f"{label} inventory mismatch: got {len(actual)} ({len(set(actual))} unique), "
            f"expected {len(expected)}; missing={missing[:8]} extra={extra[:8]}"
        )


def verify_bundle(bundle_dir: Path, reference_root: Path):
    headless = bundle_dir / ("rw-headless.exe" if os.name == "nt" else "rw-headless")
    if not headless.is_file():
        raise RuntimeError(f"missing packaged headless binary: {headless}")

    expected = _collect_reference_inventory(reference_root)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        validation, catalog = _call_mcp(headless, tmp_path, tmp_path / "data")

    if not validation.get("valid"):
        raise RuntimeError(f"validate_assets failed: {validation}")

    _assert_exact_set(
        "maps", [m["id"] for m in (catalog.get("maps") or [])], expected["maps"]
    )
    _assert_exact_set(
        "units",
        [u["code_name"] for u in (catalog.get("units") or [])],
        expected["units"],
    )
    _assert_exact_set(
        "weapons",
        [w["code_name"] for w in (catalog.get("weapons") or [])],
        expected["weapons"],
    )
    _assert_exact_set(
        "abilities",
        [a["code_name"] for a in (catalog.get("abilities") or [])],
        expected["abilities"],
    )
    _assert_exact_set(
        "game_modes",
        [g["code_name"] for g in (catalog.get("game_modes") or [])],
        expected["game_modes"],
    )

    return {k: len(v) for k, v in expected.items()}


def _remove_toml_table_entry(path: Path, header: str, code_name: str):
    text = path.read_text(encoding="utf-8")
    idx = text.index(f'code_name = "{code_name}"')
    start = text.rindex(header, 0, idx)
    next_idx = text.find(header, idx)
    trimmed = text[:start] + ("" if next_idx == -1 else text[next_idx:])
    path.write_text(trimmed, encoding="utf-8")


def run_negative_self_test(bundle_dir: Path, reference_root: Path):
    def expect_fail(label: str, mutate):
        with tempfile.TemporaryDirectory() as tmp:
            copy_dir = Path(tmp) / label
            shutil.copytree(bundle_dir, copy_dir)
            mutate(copy_dir)
            try:
                verify_bundle(copy_dir, reference_root)
            except RuntimeError:
                return
            raise RuntimeError(f"negative control FAILED: {label} was accepted")

    expect_fail(
        "missing-map",
        lambda d: (d / "maps" / "central_atoll.tmx").unlink(),
    )
    expect_fail(
        "missing-unit",
        lambda d: _remove_toml_table_entry(
            d / "mods" / "core" / "data" / "units" / "classic_bugs.toml",
            "[[units]]",
            "bug_bee",
        ),
    )
    expect_fail(
        "missing-weapon",
        lambda d: _remove_toml_table_entry(
            d / "mods" / "core" / "data" / "weapons" / "weapons.toml",
            "[[weapons]]",
            "bug_sting",
        ),
    )
    expect_fail(
        "missing-ability",
        lambda d: _remove_toml_table_entry(
            d / "mods" / "core" / "data" / "abilities" / "abilities.toml",
            "[[abilities]]",
            "flying_mech_transform",
        ),
    )
    expect_fail(
        "missing-mode",
        lambda d: _remove_toml_table_entry(
            d / "mods" / "core" / "data" / "game_modes" / "game_modes.toml",
            "[[game_modes]]",
            "experimental_wars",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--reference-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    summary = verify_bundle(args.bundle.resolve(), args.reference_root.resolve())
    print(f"Package inventory verified: {json.dumps(summary)}")
    if args.self_test:
        run_negative_self_test(args.bundle.resolve(), args.reference_root.resolve())
        print(
            "Negative controls passed: missing map, unit, weapon, ability, and mode all rejected."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
