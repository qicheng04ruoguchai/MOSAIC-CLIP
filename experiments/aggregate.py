from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

FORMAL_SEEDS = (0, 1, 2, 42, 3407)
CORE_SEEDS = (0, 1, 2)


def metric(result: dict[str, Any], name: str) -> float:
    routed = result["metrics"]["Routed"]
    aliases = {"Acc_avg": "Acc_avg", "Acc_fin": "Acc_fin", "Acc_AUC": "Acc_AUC"}
    return float(routed[aliases[name]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--role", choices=("mainline", "supplemental"), required=True)
    args = parser.parse_args()
    expected = FORMAL_SEEDS if args.role == "mainline" else CORE_SEEDS
    rows = []
    root = Path(args.input)
    paths = set(root.rglob("result.json")) | set(root.rglob("seed_*.json"))
    for path in sorted(paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "PASSED":
            continue
        rows.append({
            "dataset": payload["dataset"],
            "candidate_id": payload.get("candidate_id", payload.get("variant", "unknown")),
            "seed": int(payload["seed"]),
            "Acc_avg": metric(payload, "Acc_avg"),
            "Acc_fin": metric(payload, "Acc_fin"),
            "Acc_AUC": metric(payload, "Acc_AUC"),
            "result_identity": payload.get("result_identity"),
            "path": str(path),
        })
    if not rows:
        raise RuntimeError(f"no PASSED result JSON files found under {root}")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["candidate_id"])].append(row)
    summary = []
    for key, values in sorted(grouped.items()):
        seeds = tuple(sorted(row["seed"] for row in values))
        if seeds != expected:
            raise RuntimeError(f"{key} seeds {seeds} do not match required {expected}")
        summary.append({
            "dataset": key[0],
            "candidate_id": key[1],
            "seeds": list(seeds),
            "n": len(values),
            "Acc_avg_mean": statistics.fmean(row["Acc_avg"] for row in values),
            "Acc_avg_std_ddof0": statistics.pstdev(row["Acc_avg"] for row in values),
            "Acc_avg_std_ddof1": statistics.stdev(row["Acc_avg"] for row in values),
            "Acc_fin_mean": statistics.fmean(row["Acc_fin"] for row in values),
            "Acc_fin_std_ddof1": statistics.stdev(row["Acc_fin"] for row in values),
            "Acc_AUC_mean": statistics.fmean(row["Acc_AUC"] for row in values),
            "Acc_AUC_std_ddof1": statistics.stdev(row["Acc_AUC"] for row in values),
        })
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"role": args.role, "required_seeds": list(expected), "per_seed": rows, "summary": summary}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "groups": len(summary), "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
