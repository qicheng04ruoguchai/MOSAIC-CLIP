from .commit_schedule import FixedCommitSchedule
from .signals import FrozenPartitionState

OwnerAssignment = FixedCommitSchedule

__all__ = ["FixedCommitSchedule", "FrozenPartitionState", "OwnerAssignment"]
