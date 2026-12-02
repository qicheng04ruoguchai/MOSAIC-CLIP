#!/usr/bin/env python3
"""Train one expert architecture variant with a frozen canonical owner map."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from experiments.ablation.expert_variants import install_e2_optimizer_adapter, model_factory
from mosaic_clip.training.expert_training import trainer
from mosaic_clip.utils.artifacts import atomic_json_dump, sha256_file, sha256_json
from experiments.mainline.expert_training import materialize, resume_checkpoint, valid_expert

ROOT = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def copy_owner(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    required = ("owner_map.json", "commit_records.csv", "partition_checkpoint.pt", "runtime_manifest.json")
    for name in required:
        src, dst = source / name, target / name
        if not src.is_file():
            raise FileNotFoundError(src)
        if dst.exists():
            if sha256_file(src) != sha256_file(dst):
                raise RuntimeError(f"materialized owner artifact differs: {dst}")
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("E1", "E2", "E4", "E5"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--owner-source", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    root = Path(args.output).resolve(); root.mkdir(parents=True, exist_ok=True)
    owner = root / "owner_assignment"; expert = root / "expert_bank"
    copy_owner(Path(args.owner_source).resolve(), owner)
    cfg = OmegaConf.load(args.config)
    cfg.seed = args.seed; cfg.seeds = [args.seed]
    # E4 is the registered Vision-only ablation. Resolve its effective Text LR
    # before model construction so producer metadata records optimizer ownership.
    if args.variant == "E4":
        cfg.text_lr_scale = 0.0
    cfg.owner_map_source = str((owner / "owner_map.json").resolve())
    cfg.commit_records_source = str((owner / "commit_records.csv").resolve())
    cfg.artifacts.unified_protocol = str(Path(args.protocol).resolve())
    trainer.EarlyFrozenBasisModel = model_factory(args.variant)
    if args.variant == "E2":
        install_e2_optimizer_adapter(trainer)
    resume = resume_checkpoint(expert) if expert.exists() else None
    if not valid_expert(expert, args.seed, 10):
        trainer.run_efb_train_record(
            cfg, seed=args.seed, device=args.device, output=expert,
            observer_enabled=False, resume_from=resume,
            run_identity={
                "experiment": "MOSAIC Stage-2 anchored expert ablation",
                "variant": args.variant, "seed": args.seed,
                "owner_map_sha256": sha256_file(owner / "owner_map.json"),
                "commit_records_sha256": sha256_file(owner / "commit_records.csv"),
                "ablation_model_source": str(Path(inspect.getsourcefile(model_factory) or "").resolve()),
                "ablation_model_source_sha256": sha256_file(inspect.getsourcefile(model_factory)),
                "official_test_accessed": False,
            },
        )
    if not valid_expert(expert, args.seed, 10):
        raise RuntimeError("expert ablation bank did not validate")
    identities = materialize(root, owner, expert, Path(args.protocol).resolve(), args.seed, sessions=10)
    manifest = {
        "status": "GCL_H2_DEVELOPMENT_CARRIER_COMPLETE",
        "format": "mosaic_ablation_expert_carrier_v1",
        "dataset": str(cfg.dataset).lower().replace("_", "-"),
        "variant": args.variant, "seed": args.seed,
        "config": str(Path(args.config).resolve()),
        "config_sha256": sha256_file(args.config),
        "owner_source": str(Path(args.owner_source).resolve()),
        "owner_map_sha256": sha256_file(owner / "owner_map.json"),
        "expert_manifest_sha256": sha256_file(expert / "manifest.json"),
        "identities": identities,
        "official_test_accessed": False,
        "completed_at": now(),
    }
    manifest["identity"] = sha256_json({k:manifest[k] for k in ("dataset","variant","seed","config_sha256","owner_map_sha256","expert_manifest_sha256")})
    atomic_json_dump(root / "CARRIER_MANIFEST.json", manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__": main()
