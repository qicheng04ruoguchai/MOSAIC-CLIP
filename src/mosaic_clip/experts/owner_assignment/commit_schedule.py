"""Immutable XM-CD50 class-owner commit replay used by canonical EFB."""

from __future__ import annotations

import csv
import json
from pathlib import Path


class FixedCommitSchedule:
    def __init__(self, owner_map: dict[int, int], records: list[dict]):
        self.final_owner = {int(key): int(value) for key, value in owner_map.items()}
        self.num_classes = len(self.final_owner)
        if set(self.final_owner) != set(range(self.num_classes)):
            raise ValueError("fixed partition must cover contiguous class indices")
        self.num_experts = max(self.final_owner.values(), default=-1) + 1
        if sorted(set(self.final_owner.values())) != list(range(self.num_experts)):
            raise ValueError("fixed partition must use contiguous expert indices")
        self.records: list[dict] = []
        self.by_step: dict[int, list[dict]] = {}
        self.owner: dict[int, int] = {}
        self.classes = {expert: [] for expert in range(self.num_experts)}
        self.sample_load = [0] * self.num_experts
        for raw in records:
            row = dict(raw)
            for key in ("class_id", "owner_expert", "stream_step", "class_count", "session"):
                row[key] = int(row[key])
            row["forced_commit"] = str(row["forced_commit"]).lower() == "true"
            self.records.append(row)
            # Mature-class commits happen immediately after the corresponding
            # sample. Forced commits are emitted by the partition only after
            # the complete session, so they must be replayed at that boundary.
            if not row["forced_commit"]:
                self.by_step.setdefault(row["stream_step"], []).append(row)

    @classmethod
    def load(cls, owner_path: str | Path, commit_path: str | Path) -> "FixedCommitSchedule":
        payload = json.loads(Path(owner_path).read_text(encoding="utf-8"))
        mapping = payload.get("class_to_owner", payload.get("owner_map", payload))
        records = list(csv.DictReader(Path(commit_path).open(encoding="utf-8")))
        return cls({int(key): int(value) for key, value in mapping.items()}, records)

    def after_sample(self, class_id: int, stream_step: int, class_count: int) -> int:
        for row in self.by_step.get(int(stream_step), []):
            expected = row["class_id"]
            if expected != int(class_id):
                raise AssertionError(
                    f"commit stream mismatch: expected class {expected}, observed {class_id}"
                )
            if int(class_count) != row["class_count"]:
                raise AssertionError("commit class-count mismatch")
            if expected in self.owner:
                raise AssertionError("owner migration detected")
            owner = row["owner_expert"]
            if owner != self.final_owner[expected]:
                raise AssertionError("commit owner differs from fixed owner map")
            self.owner[expected] = owner
            self.classes[owner].append(expected)
        return self.owner.get(int(class_id), -1)

    def add_sample_load(self, owner: int, count: int) -> None:
        if int(owner) >= 0:
            self.sample_load[int(owner)] += int(count)

    def commit_forced_at_session_boundary(
        self, session: int, stream_step: int, class_counts
    ) -> list[int]:
        """Replay partition commits that were made after a complete session."""

        committed: list[int] = []
        expected_session = int(session) + 1
        for row in self.records:
            if not row["forced_commit"] or row["session"] != expected_session:
                continue
            if row["stream_step"] != int(stream_step):
                raise AssertionError("forced commit stream-boundary mismatch")
            class_id = row["class_id"]
            if int(class_counts[class_id]) != row["class_count"]:
                raise AssertionError("forced commit class-count mismatch")
            if class_id in self.owner:
                raise AssertionError("owner migration detected")
            owner = row["owner_expert"]
            if owner != self.final_owner[class_id]:
                raise AssertionError("commit owner differs from fixed owner map")
            self.owner[class_id] = owner
            self.classes[owner].append(class_id)
            committed.append(class_id)
        return committed

    def validate_session(self, session: int, stream_step: int) -> None:
        expected = {
            row["class_id"] for row in self.records
            if row["session"] <= int(session) + 1
            and (not row["forced_commit"] or row["stream_step"] <= int(stream_step))
        }
        if not expected.issubset(self.owner):
            raise AssertionError("missing fixed commit before session boundary")

    def validate_final(self) -> None:
        if self.owner != self.final_owner:
            raise AssertionError("final owner map differs from XM-CD50 source")
        expected = [sum(owner == index for owner in self.final_owner.values()) for index in range(self.num_experts)]
        if [len(self.classes[index]) for index in range(self.num_experts)] != expected:
            raise AssertionError("owner capacity mismatch")
