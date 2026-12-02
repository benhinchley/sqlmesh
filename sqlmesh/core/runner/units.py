# SPDX-License-Identifier: Apache-2.0
"""Serializable units of work and the graph that orders them.

Units reference snapshots by ID and carry only small values, so a runner can store
them, send them to another process, or keep them in durable workflow history.
"""

from __future__ import annotations

import typing as t

from pydantic import Field, PrivateAttr

from sqlmesh.core.environment import EnvironmentNamingInfo
from sqlmesh.core.snapshot import DeployabilityIndex, SnapshotId, SnapshotIntervals
from sqlmesh.core.snapshot.definition import Interval, SnapshotNameVersion
from sqlmesh.utils.pydantic import PydanticModel
from sqlmesh.utils.walker import GraphWalker


class Origin(PydanticModel, frozen=True):
    """What a unit belongs to, and the environment state it was compiled against."""

    kind: t.Literal["run"] = "run"
    id: str
    environment: str
    expected_plan_id: str


class Batch(PydanticModel, frozen=True):
    interval: Interval
    index: int


class CreateTable(PydanticModel, frozen=True):
    kind: t.Literal["create_table"] = "create_table"
    id: str
    snapshot: SnapshotId


class EvaluateSnapshot(PydanticModel, frozen=True):
    kind: t.Literal["evaluate_snapshot"] = "evaluate_snapshot"
    id: str
    snapshot: SnapshotId
    batches: t.List[Batch]
    table_exists: t.Optional[bool] = None
    """True when the table is known to exist; None when the evaluator must check."""
    auto_restatement_triggers: t.List[SnapshotId] = []


class RecordAutoRestatements(PydanticModel, frozen=True):
    kind: t.Literal["record_auto_restatements"] = "record_auto_restatements"
    id: str
    intervals: t.List[SnapshotIntervals]
    next_auto_restatement_ts: t.List[t.Tuple[SnapshotNameVersion, t.Optional[int]]]


class EnvironmentStatements(PydanticModel, frozen=True):
    kind: t.Literal["environment_statements"] = "environment_statements"
    id: str
    stage: t.Literal["before_all", "after_all"]


WorkUnit = t.Annotated[
    t.Union[CreateTable, EvaluateSnapshot, RecordAutoRestatements, EnvironmentStatements],
    Field(discriminator="kind"),
]


class WorkGraph(PydanticModel):
    """Everything needed to execute one run, as data.

    `units` and `upstream` form the graph a runner walks. `finalizers` run once the walk
    ends, whether or not units failed, in the order given.
    """

    origin: Origin
    naming_info: EnvironmentNamingInfo
    deployability_index: DeployabilityIndex
    snapshot_ids: t.List[SnapshotId]
    """Every snapshot in the environment, which units need to render queries."""
    start: t.Optional[int] = None
    end: t.Optional[int] = None
    execution_time: int
    selected_models: t.Set[str] = set()
    units: t.Dict[str, WorkUnit] = {}
    upstream: t.Dict[str, t.List[str]] = {}
    finalizers: t.List[WorkUnit] = []

    @property
    def has_work(self) -> bool:
        return any(isinstance(u, (EvaluateSnapshot, CreateTable)) for u in self.units.values())

    def walker(self) -> GraphWalker[str]:
        return GraphWalker(self.upstream)

    def batch_counts(self) -> t.Dict[SnapshotId, int]:
        counts: t.Dict[SnapshotId, int] = {}
        for unit in self.units.values():
            if isinstance(unit, EvaluateSnapshot):
                counts[unit.snapshot] = counts.get(unit.snapshot, 0) + len(unit.batches)
        return counts


class UnitResult(PydanticModel):
    status: t.Literal["done", "already_done", "preempted", "failed"]
    error: t.Optional[str] = None
    retryable: bool = False
    _exception: t.Optional[Exception] = PrivateAttr(default=None)
    """The original exception, for callers in the same process. Not serialized."""

    @property
    def exception(self) -> t.Optional[Exception]:
        return self._exception

    @property
    def ok(self) -> bool:
        return self.status in ("done", "already_done")
