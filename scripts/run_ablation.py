#!/usr/bin/env python3
"""Run only the registered paper ablations."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from experiments.dispatch import dispatch

COMMANDS = {
    "partition": (
        "experiments.ablation.partition",
        "materialize a registered SIM/RD/SESS-Full/Full partition control",
    ),
    "freeze": (
        "experiments.ablation.freeze",
        "freeze one preregistered Router ablation before Official TEST",
    ),
    "router": (
        "experiments.ablation.router_worker",
        "run an evidence, Router, supervision, or decision ablation",
    ),
    "canonical-router": (
        "experiments.ablation.canonical_router_worker",
        "attach registered ablation metadata to a canonical VAL run",
    ),
    "decision": (
        "experiments.ablation.decision_worker",
        "replay a registered deployment-decision control",
    ),
    "expert-train": (
        "experiments.ablation.expert_training",
        "train a registered EFB or modality expert control",
    ),
    "expert-cache": (
        "experiments.ablation.expert_cache",
        "build development or gated Official TEST cache for an expert control",
    ),
    "aggregate": (
        "experiments.aggregate",
        "aggregate result.json files with seed-policy validation",
    ),
}

if __name__ == "__main__":
    dispatch(COMMANDS, program="run_ablation")
