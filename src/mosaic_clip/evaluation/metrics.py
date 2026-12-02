"""Canonical session-end evaluator and five frozen GCL metrics.

Source:
- ``main_gcl.py`` lines 684-719;
- ``released reference implementation`` lines 705-722.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def _transfer_metrics(
    class_accuracies: np.ndarray,
    session_plan: Sequence[Sequence[int]],
    class_intro_session: Mapping[int, int],
    session_id: int,
) -> tuple[float, float, float]:
    old_ids: set[int] = set()
    for index in range(session_id):
        old_ids.update(int(value) for value in session_plan[index])
    new_ids = (
        set(int(value) for value in session_plan[session_id])
        if session_id < len(session_plan)
        else set()
    )
    forgetting_values = []
    bwt_values = []
    for class_id in sorted(old_ids):
        previous = class_accuracies[:session_id, class_id]
        if previous.size == 0:
            continue
        current = float(class_accuracies[session_id, class_id])
        forgetting_values.append(float(np.max(previous)) - current)
        intro = max(0, min(int(class_intro_session.get(class_id, 0)), session_id))
        bwt_values.append(current - float(class_accuracies[intro, class_id]))
    if session_id > 0 and new_ids:
        fwt = float(np.mean([class_accuracies[session_id - 1, value] for value in sorted(new_ids)]))
    else:
        fwt = 0.0
    forgetting = float(np.mean(forgetting_values)) if forgetting_values else 0.0
    bwt = float(np.mean(bwt_values)) if bwt_values else 0.0
    return forgetting, bwt, fwt


def five_metrics(
    accuracies: Sequence[float],
    class_history: np.ndarray,
    plan: Sequence[Sequence[int]],
    progress: Sequence[int],
) -> dict[str, Any]:
    sessions = len(plan)
    classes = max((int(value) for row in plan for value in row), default=-1) + 1
    if sessions < 2 or len(accuracies) != sessions \
            or class_history.shape != (sessions, classes) or len(progress) != sessions:
        raise ValueError("five-metric input shape differs")
    x = np.asarray(progress, dtype=np.float64)
    if not bool(np.all(np.diff(x) > 0)):
        raise ValueError("canonical stream progress is not strictly increasing")
    y = np.asarray(accuracies, dtype=np.float64)
    auc = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) * 0.5) / (x[-1] - x[0]))
    intro = {int(value): sid for sid, values in enumerate(plan) for value in values}
    forgetting, bwt, _fwt = _transfer_metrics(class_history, plan, intro, sessions - 1)
    return {
        "Acc_avg": float(y.mean()),
        "Acc_AUC": auc,
        "Acc_fin": float(y[-1]),
        "Forgetting": float(forgetting),
        "forgetting": float(forgetting),
        "BWT": float(bwt),
        "per_session": y.tolist(),
        "stream_progress": x.astype(np.int64).tolist(),
    }


def cohort_matrix(
    class_history: np.ndarray, plan: Sequence[Sequence[int]]
) -> list[list[float | None]]:
    result: list[list[float | None]] = []
    sessions = len(plan)
    for session_id in range(sessions):
        row: list[float | None] = []
        for cohort_id in range(sessions):
            if cohort_id > session_id:
                row.append(None)
            else:
                ids = np.asarray(list(map(int, plan[cohort_id])), dtype=np.int64)
                row.append(float(class_history[session_id, ids].mean()))
        result.append(row)
    return result


class SessionEvaluator:
    """Aggregate canonical metrics from durable session-matched predictions."""

    def __init__(
        self,
        session_plan: Sequence[Sequence[int]],
        stream_progress: Sequence[int] | None = None,
    ) -> None:
        self.plan = [list(map(int, values)) for values in session_plan]
        if len(self.plan) != 10:
            raise ValueError("the frozen protocol has exactly ten sessions")
        classes = max((value for row in self.plan for value in row), default=-1) + 1
        if stream_progress is None:
            if classes != 100:
                raise ValueError("non-CIFAR evaluation requires frozen stream progress")
            stream_progress = [5000 * n for n in range(1, 11)]
        self.stream_progress = list(map(int, stream_progress))
        if len(self.stream_progress) != len(self.plan):
            raise ValueError("stream progress/session count mismatch")

    def aggregate(
        self,
        predictions: Sequence[Any],
        *,
        class_to_owner: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        if len(predictions) != len(self.plan):
            raise ValueError("ten prediction payloads are required")
        accuracies = []
        class_history = []
        owner_top1 = []
        owner_top2 = []
        for payload in predictions:
            label = payload["label"].long()
            prediction = payload["router_prediction"].long()
            accuracies.append(100.0 * float(prediction.eq(label).float().mean()))
            class_history.append(payload["router_class_accuracy"].double().numpy())
            if class_to_owner is not None:
                import torch

                mapping = torch.tensor(list(map(int, class_to_owner)), dtype=torch.long)
                target = mapping.index_select(0, label)
                owner = payload["selected_owner"].long()
                owner_top1.append(100.0 * float(owner.eq(target).float().mean()))
                top2 = payload["owner_logits"].float().topk(2, dim=1).indices
                owner_top2.append(100.0 * float(top2.eq(target[:, None]).any(1).float().mean()))
        history = np.stack(class_history)
        result = five_metrics(accuracies, history, self.plan, self.stream_progress)
        result["cohort_matrix"] = cohort_matrix(history, self.plan)
        if owner_top1:
            result["owner_top1"] = owner_top1
            result["owner_top2"] = owner_top2
        return result


def mean_population_std(values: Sequence[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "population_std": float(array.std(ddof=0)),
        "ddof": 0,
        "values": array.tolist(),
    }
