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
from sqlmesh.core.snapshot.definition import Interval, SnapshotNameVersion, SnapshotTableInfo
from sqlmesh.utils.pydantic import PydanticModel
from sqlmesh.utils.walker import GraphWalker


class Origin(PydanticModel, frozen=True):
    """What a unit belongs to, and the environment state it was compiled against."""

    kind: t.Literal["run", "plan"] = "run"
    id: str
    """The run ID, or the plan ID for plans."""
    environment: str
    expected_plan_id: str = ""
    """Runs only: the environment's plan when the run was compiled, used as a fence."""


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


class RecordIntervals(PydanticModel, frozen=True):
    """Records intervals without evaluating anything, then logs `message` if set."""

    kind: t.Literal["record_intervals"] = "record_intervals"
    id: str
    intervals: t.List[SnapshotIntervals] = []
    message: t.Optional[str] = None


# Plan units. Each reads the plan it belongs to through `Runtime.get_plan(origin.id)`.


class PushSnapshots(PydanticModel, frozen=True):
    kind: t.Literal["push_snapshots"] = "push_snapshots"
    id: str
    intervals: t.List[SnapshotIntervals] = []
    """Dev intervals that new forward-only snapshots inherit."""


class CreateSchemas(PydanticModel, frozen=True):
    kind: t.Literal["create_schemas"] = "create_schemas"
    id: str
    snapshots: t.List[SnapshotId]


class UpdatePhysicalLayer(PydanticModel, frozen=True):
    """Creates the tables of a plan that needs no backfill."""

    kind: t.Literal["update_physical_layer"] = "update_physical_layer"
    id: str
    snapshots: t.List[SnapshotId]


class AuditSnapshots(PydanticModel, frozen=True):
    kind: t.Literal["audit_snapshots"] = "audit_snapshots"
    id: str
    snapshots: t.List[SnapshotId]


class MarkRestatementsDirty(PydanticModel, frozen=True):
    """Marks a prod plan's restated intervals dirty in state before its backfill.

    The intervals stay recorded, so runs that ignore markers still see them filled, and
    whichever run or plan reaches them first re-fills them with a priority lease. If the
    plan fails, the markers stay and the next run re-fills the intervals.
    """

    kind: t.Literal["mark_restatements_dirty"] = "mark_restatements_dirty"
    id: str
    intervals: t.List[SnapshotIntervals]


class ClearRestatedIntervals(PydanticModel, frozen=True):
    """Clears restated intervals in other environments, using state as it is when it runs."""

    kind: t.Literal["clear_restated_intervals"] = "clear_restated_intervals"
    id: str


class UpdateEnvironmentRecord(PydanticModel, frozen=True):
    kind: t.Literal["update_environment_record"] = "update_environment_record"
    id: str
    no_gaps_snapshot_names: t.Set[str] = set()


class MigrateSchemas(PydanticModel, frozen=True):
    kind: t.Literal["migrate_schemas"] = "migrate_schemas"
    id: str
    snapshots: t.List[SnapshotId]


class Unpause(PydanticModel, frozen=True):
    kind: t.Literal["unpause"] = "unpause"
    id: str
    snapshots: t.List[SnapshotTableInfo]


class UpdateViews(PydanticModel, frozen=True):
    kind: t.Literal["update_views"] = "update_views"
    id: str
    promoted: t.List[SnapshotTableInfo] = []
    demoted: t.List[SnapshotTableInfo] = []
    demoted_naming_info: t.Optional[EnvironmentNamingInfo] = None


class FinalizeEnvironment(PydanticModel, frozen=True):
    kind: t.Literal["finalize_environment"] = "finalize_environment"
    id: str


WorkUnit = t.Annotated[
    t.Union[
        CreateTable,
        EvaluateSnapshot,
        RecordAutoRestatements,
        EnvironmentStatements,
        RecordIntervals,
        PushSnapshots,
        CreateSchemas,
        UpdatePhysicalLayer,
        AuditSnapshots,
        MarkRestatementsDirty,
        ClearRestatedIntervals,
        UpdateEnvironmentRecord,
        MigrateSchemas,
        Unpause,
        UpdateViews,
        FinalizeEnvironment,
    ],
    Field(discriminator="kind"),
]


class Phase(PydanticModel, frozen=True):
    """A named group of units. Every unit of a phase waits for all units of the one before."""

    name: str
    units: t.List[str]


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
    selected_models: t.Optional[t.Set[str]] = set()
    allow_destructive_models: t.Set[str] = set()
    allow_additive_models: t.Set[str] = set()
    rebuilt_snapshots: t.List[SnapshotId] = []
    """Snapshots evaluated as if they had no intervals, because they need a full rebuild."""
    restated_intervals: t.List[t.Tuple[SnapshotId, Interval]] = []
    """Intervals evaluated again even though they are recorded. Prod plans mark their
    restatements dirty in state instead, so this is empty for them."""
    units: t.Dict[str, WorkUnit] = {}
    upstream: t.Dict[str, t.List[str]] = {}
    phases: t.List[Phase] = []
    """Plans only: the plan's stages in order. Edges already enforce it; runners may use
    it to report progress per stage."""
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
    status: t.Literal["done", "already_done", "held_elsewhere", "preempted", "failed"]
    """`held_elsewhere`: another holder leases an interval this unit needs. Batches before
    it are recorded; executing the unit again continues from there."""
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

    def raise_for_status(self) -> None:
        if not self.ok:
            from sqlmesh.utils.errors import SQLMeshError

            raise self._exception or SQLMeshError(self.error or self.status)
