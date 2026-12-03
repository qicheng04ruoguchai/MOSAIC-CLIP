#!/usr/bin/env python3
"""Static, data-free validation for the MOSAIC-CLIP release source bundle."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as error:
    raise SystemExit("PyYAML is required; install requirements.txt before validation") from error


ROOT = Path(__file__).resolve().parents[1]
FORMAL = [0, 1, 2, 42, 3407]
CORE = [0, 1, 2]
FORBIDDEN_FORMAL = {3, 4}
EXCLUDED_PARTS = {"tests", "test", "qualitative", "legacy", "old_versions", "__pycache__"}
STALE_MARKERS = (
    "/root/autodl",
    "complementary_experiments",
    "scripts/legacy_final",
    "configs/official/legacy_final",
    "legacy_three_line_formal",
)
TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".md", ".txt", ".toml", ".tsv", ".gitignore"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def source_files() -> list[Path]:
    files = []
    for path in ROOT.iterdir():
        if path.name == ".git":
            continue
        if path.is_dir():
            files.extend(child for child in path.rglob("*") if child.is_file())
        elif path.is_file():
            files.append(path)
    return sorted(files)


def inventory(files: list[Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in files:
        if path.name == "RELEASE_MANIFEST.json":
            continue
        relative = path.relative_to(ROOT).as_posix()
        result[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="write RELEASE_MANIFEST.json after all validation checks pass",
    )
    args = parser.parse_args()
    failures: list[str] = []
    warnings: list[str] = []

    files = source_files()
    for path in files:
        relative = path.relative_to(ROOT)
        lower_parts = {part.lower() for part in relative.parts}
        if relative.parts[0].lower() in {"results", "runs"} or lower_parts & EXCLUDED_PARTS:
            failures.append(f"excluded path class present: {relative}")
        if path.name.startswith("test_") and path.suffix == ".py":
            failures.append(f"test module present: {relative}")
        if path.suffix in {".orig", ".bak", ".pyc", ".pyo"}:
            failures.append(f"generated/backup file present: {relative}")
        if path.is_symlink():
            failures.append(f"symlink present in source bundle: {relative}")
        if path.suffix == ".pt" and relative.parts[:2] != ("artifacts", "splits"):
            failures.append(f"tensor artifact outside fixed splits: {relative}")
        if path.stat().st_size > 5 * 1024 * 1024:
            failures.append(f"unexpected file larger than 5 MiB: {relative}")
        if path.suffix in TEXT_SUFFIXES or path.name == ".gitignore":
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if relative.as_posix() != "scripts/validate_release.py":
                for marker in STALE_MARKERS:
                    if marker in text:
                        failures.append(f"stale source-tree marker {marker!r}: {relative}")

    python_files = [path for path in files if path.suffix == ".py"]
    for path in python_files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as error:
            failures.append(f"Python syntax error in {path.relative_to(ROOT)}: {error}")
            continue
        for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
            options = []
            for call in (node for node in ast.walk(function) if isinstance(node, ast.Call)):
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "add_argument"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str)
                ):
                    options.append(call.args[0].value)
            duplicates = sorted(option for option, count in Counter(options).items() if count > 1)
            if duplicates:
                failures.append(
                    f"duplicate CLI options in {path.relative_to(ROOT)}:{function.name}: {duplicates}"
                )

    registry_path = ROOT / "configs/protocol/formal_seeds.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if registry.get("status") != "IMMUTABLE":
        failures.append("formal seed registry is not immutable")
    if registry.get("formal_evaluation_seeds") != FORMAL:
        failures.append("formal seed registry differs from [0,1,2,42,3407]")
    if registry.get("development_seeds") != CORE or registry.get("supplemental_core_seeds") != CORE:
        failures.append("development/supplemental seed roles differ from [0,1,2]")
    if set(registry.get("forbidden_formal_substitutions", [])) != FORBIDDEN_FORMAL:
        failures.append("formal forbidden substitutions must be exactly 3 and 4")
    if registry.get("configuration_must_be_frozen_before_official_test") is not True:
        failures.append("formal registry does not require freeze before Official TEST")
    if registry.get("official_test_used_for_selection") is not False:
        failures.append("formal registry permits Official TEST selection")

    experiments = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8"))
    if experiments["mainline"]["formal_seeds"] != FORMAL:
        failures.append("experiment registry mainline seeds differ")
    if experiments["ablation"]["seeds"] != CORE or experiments["sensitivity"]["seeds"] != CORE:
        failures.append("experiment registry supplemental seeds differ")
    if experiments["protocol"].get("official_test_used_for_selection") is not False:
        failures.append("experiment registry permits Official TEST selection")
    router_variants = {row["variant"] for row in experiments["ablation"]["router"].values()}
    if router_variants != {"F0", "F1", "F4", "R1", "R2", "T1", "T2"}:
        failures.append(f"paper Router ablation registry differs: {sorted(router_variants)}")
    expert_variants = {
        row["expert_variant"]
        for row in experiments["ablation"]["upstream"].values()
        if "expert_variant" in row
    }
    if expert_variants != {"E1", "E2", "E4", "E5"}:
        failures.append(f"paper expert ablation registry differs: {sorted(expert_variants)}")
    partition_implementations = {
        row["implementation"] for row in experiments["ablation"]["partition"].values()
    }
    if partition_implementations != {
        "P0_external_balanced", "P2_crossmodal_route_only", "P5_joint_lambda050"
    }:
        failures.append(f"paper partition implementation registry differs: {sorted(partition_implementations)}")
    if int(experiments["protocol"].get("population_std_ddof", -1)) != 0:
        failures.append("experiment registry must use population std ddof=0")

    for dataset, protocol_name in (
        ("cifar100", "cifar100_runtime_protocol.json"),
        ("imagenet-r", "imagenetr_runtime_protocol.json"),
    ):
        config_path = ROOT / f"configs/mainline/{dataset}.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config.get("formal_seeds") != FORMAL:
            failures.append(f"{dataset} config formal seeds differ")
        if config.get("seeds") != CORE or config.get("hpo_seeds") != CORE:
            failures.append(f"{dataset} development seeds differ")
        protocol_path = ROOT / "artifacts/protocols" / protocol_name
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        seeds = {int(row["seed"]) for row in protocol.get("seed_protocols", [])}
        if not set(FORMAL).issubset(seeds):
            failures.append(f"{dataset} runtime protocol lacks formal seeds: {sorted(seeds)}")
        if seeds & FORBIDDEN_FORMAL:
            failures.append(f"{dataset} runtime protocol contains forbidden formal substitutes: {sorted(seeds & FORBIDDEN_FORMAL)}")
        if seeds - set(FORMAL) != {10}:
            failures.append(f"{dataset} runtime protocol may contain only development seed 10 beyond formal seeds")
        if protocol.get("official_test_accessed", False) is not False:
            failures.append(f"{dataset} runtime protocol reports Official TEST access")
        if dataset == "cifar100":
            base_path = ROOT / str(protocol.get("base_protocol", ""))
            if (
                not base_path.is_file()
                or protocol.get("base_protocol_sha256") != sha256_file(base_path)
            ):
                failures.append("CIFAR base protocol identity differs")

        router_path = ROOT / f"configs/mainline/{dataset}.router.json"
        router = json.loads(router_path.read_text(encoding="utf-8"))
        expected_resolved = sha256_json({
            key: router[key] for key in sorted(router) if key != "resolved_config_hash"
        })
        if router.get("resolved_config_hash") != expected_resolved:
            failures.append(f"{dataset} Router resolved_config_hash differs")
        if "LEGACY" in str(router.get("candidate_id", "")).upper():
            failures.append(f"{dataset} Router exposes a retired candidate ID")

        freeze_path = ROOT / f"configs/mainline/{dataset}.freeze.json"
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if (
            freeze.get("status") != "CONFIG_FROZEN_BEFORE_TEST"
            or freeze.get("configuration_frozen_before_test") is not True
            or freeze.get("official_test_accessed") is not False
            or freeze.get("test_used_for_selection") is not False
            or freeze.get("formal_seeds") != FORMAL
        ):
            failures.append(f"{dataset} freeze gate violates formal policy")
        if freeze.get("router_config_sha256") != sha256_file(router_path):
            failures.append(f"{dataset} freeze Router hash differs")
        if freeze.get("upstream_config_sha256") != sha256_file(config_path):
            failures.append(f"{dataset} freeze upstream hash differs")
        expected_freeze_identity = sha256_json({
            key: value for key, value in freeze.items() if key != "identity"
        })
        if freeze.get("identity") != expected_freeze_identity:
            failures.append(f"{dataset} freeze identity differs")

    for split_path in sorted((ROOT / "artifacts/splits").glob("*.pt")):
        if split_path.stat().st_size == 0:
            failures.append(f"empty split artifact: {split_path.relative_to(ROOT)}")

    environment_path = ROOT / "environment/formal_environment.json"
    if not environment_path.is_file():
        failures.append("formal environment identity is missing")
    else:
        environment = json.loads(environment_path.read_text(encoding="utf-8"))
        clip_identity = environment.get("openai_clip", {})
        if clip_identity.get("commit") != "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6":
            failures.append("formal OpenAI CLIP commit differs")
        if environment.get("clip_vit_b16_weight_sha256") != "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f":
            failures.append("formal CLIP ViT-B/16 weight hash differs")
    formal_requirements = ROOT / "requirements-formal.txt"
    if (
        not formal_requirements.is_file()
        or "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
        not in formal_requirements.read_text(encoding="utf-8")
    ):
        failures.append("formal requirements do not pin the audited CLIP commit")

    required_docs = (
        "README.md", "docs/reproduction.md", "docs/experiments.md", "docs/artifacts.md",
        "LICENSE_SELECTION_REQUIRED.md",
    )
    for name in required_docs:
        if not (ROOT / name).is_file():
            failures.append(f"missing release document: {name}")
    if not (ROOT / "LICENSE").is_file():
        warnings.append("project-level LICENSE is not selected; public distribution remains blocked")

    manifest_path = ROOT / "RELEASE_MANIFEST.json"
    current_inventory = inventory(files)
    if args.write_manifest and not failures:
        manifest = {
            "format": "mosaic_clip_release_source_manifest_v1",
            "status": "SOURCE_BUNDLE_VALIDATED_LICENSE_PENDING" if warnings else "SOURCE_BUNDLE_VALIDATED",
            "formal_seeds": FORMAL,
            "development_seeds": CORE,
            "formal_seed_registry_sha256": sha256_file(registry_path),
            "files": current_inventory,
            "file_count": len(current_inventory),
            "total_bytes": sum(row["bytes"] for row in current_inventory.values()),
            "license_selected": (ROOT / "LICENSE").is_file(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("files") != current_inventory:
            failures.append("RELEASE_MANIFEST.json inventory is stale; rerun with --write-manifest")
        if manifest.get("formal_seeds") != FORMAL:
            failures.append("release manifest formal seeds differ")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "python_files": len(python_files),
        "source_files": len(current_inventory),
        "formal_seeds": FORMAL,
        "development_seeds": CORE,
        "failures": failures,
        "warnings": warnings,
        "manifest_written": bool(args.write_manifest and not failures),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
