#!/usr/bin/env python3
"""Materialize and run the registered hyperparameter-sensitivity grid."""
from __future__ import annotations

import _bootstrap  # noqa: F401
from experiments.dispatch import dispatch

COMMANDS = {
    "materialize": (
        "experiments.sensitivity.materialize",
        "create one preregistered config and pre-TEST freeze",
    ),
    "upstream": (
        "experiments._runtime.mainline_training",
        "run an upstream sensitivity point on development data",
    ),
    "router": (
        "experiments.ablation.router_worker",
        "run class-loss sensitivity with the shared upstream",
    ),
    "aggregate": (
        "experiments.aggregate",
        "aggregate result.json files with seed-policy validation",
    ),
}

if __name__ == "__main__":
    dispatch(COMMANDS, program="run_sensitivity")
