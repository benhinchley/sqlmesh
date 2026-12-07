# SPDX-License-Identifier: Apache-2.0
"""Typed progress events: the one stream that consoles, servers and runners report through.

Events are plain data. They reference snapshots by ID or by `SnapshotTableInfo` and never
hold live objects, so a server can stream them to clients (for example over SSE) and a
client can parse them back with `parse_event`. `sqlmesh.core.console.ConsoleObserver`
renders them on a `Console`.

Provisional: these types may change between releases.
"""

from __future__ import annotations

import typing as t

from pydantic import Field, PrivateAttr, TypeAdapter

from sqlmesh.core.environment import EnvironmentNamingInfo
from sqlmesh.core.snapshot.definition import Interval, SnapshotId, SnapshotTableInfo
from sqlmesh.utils.date import now_timestamp
from sqlmesh.utils.pydantic import PydanticModel


class Event(PydanticModel, frozen=True):
    ts: int = Field(default_factory=now_timestamp)
    """Milliseconds since the epoch when the event was emitted."""
    unit_id: t.Optional[str] = None
    """The work unit that emitted the event, if any."""


Observer = t.Callable[[Event], None]


class EvaluationStarted(Event, frozen=True):
    """A group of snapshot evaluations begins; `batches` lists each snapshot's batches."""

    kind: t.Literal["evaluation_started"] = "evaluation_started"
    batches: t.List[t.Tuple[SnapshotId, t.List[Interval]]]
    environment_naming_info: EnvironmentNamingInfo
    default_catalog: t.Optional[str] = None
    audit_only: bool = False


class BatchStarted(Event, frozen=True):
    kind: t.Literal["batch_started"] = "batch_started"
    snapshot: SnapshotId
    audit_only: bool = False


class ExecutionStats(PydanticModel, frozen=True):
    rows_processed: t.Optional[int] = None
    bytes_processed: t.Optional[int] = None
    query_ids: t.List[str] = []
    """IDs the warehouse gave the batch's queries, such as BigQuery job IDs."""


class BatchFinished(Event, frozen=True):
    """One batch was evaluated. `duration_ms` is None when the batch failed."""

    kind: t.Literal["batch_finished"] = "batch_finished"
    snapshot: SnapshotId
    interval: Interval
    batch_index: int
    duration_ms: t.Optional[int] = None
    audits_passed: int = 0
    audits_failed: int = 0
    audit_only: bool = False
    stats: t.Optional[ExecutionStats] = None
    auto_restatement_triggers: t.Optional[t.List[SnapshotId]] = None


class EvaluationFinished(Event, frozen=True):
    kind: t.Literal["evaluation_finished"] = "evaluation_finished"
    success: bool = True


class CreationStarted(Event, frozen=True):
    kind: t.Literal["creation_started"] = "creation_started"
    snapshots: t.List[SnapshotTableInfo]
    environment_naming_info: EnvironmentNamingInfo
    default_catalog: t.Optional[str] = None


class TableCreated(Event, frozen=True):
    kind: t.Literal["table_created"] = "table_created"
    snapshot: SnapshotTableInfo


class CreationFinished(Event, frozen=True):
    kind: t.Literal["creation_finished"] = "creation_finished"
    success: bool = True


class PromotionStarted(Event, frozen=True):
    kind: t.Literal["promotion_started"] = "promotion_started"
    snapshots: t.List[SnapshotTableInfo]
    environment_naming_info: EnvironmentNamingInfo
    default_catalog: t.Optional[str] = None


class ViewUpdated(Event, frozen=True):
    """A snapshot's view was created or updated (`promoted`) or dropped."""

    kind: t.Literal["view_updated"] = "view_updated"
    snapshot: SnapshotTableInfo
    promoted: bool


class PromotionFinished(Event, frozen=True):
    kind: t.Literal["promotion_finished"] = "promotion_finished"
    success: bool = True


class ModelsSkipped(Event, frozen=True):
    """Models skipped because something upstream failed. Emitted even when `names` is empty."""

    kind: t.Literal["models_skipped"] = "models_skipped"
    names: t.List[str]


class NodeFailure(PydanticModel, frozen=True):
    node: t.Union[SnapshotId, str]
    """The failed snapshot, or the unit ID when the failure is not tied to one."""
    error_type: str
    message: str

    _exception: t.Optional[BaseException] = PrivateAttr(default=None)
    """The underlying error, available to consumers in the same process only."""

    @property
    def exception(self) -> t.Optional[BaseException]:
        return self._exception


class ModelsFailed(Event, frozen=True):
    """Models that failed to evaluate or create. Emitted even when `failures` is empty."""

    kind: t.Literal["models_failed"] = "models_failed"
    failures: t.List[NodeFailure]


class ModelsUpdatedDuringRestatement(Event, frozen=True):
    """Each pair is (the version that was restated, the version deployed meanwhile)."""

    kind: t.Literal["models_updated_during_restatement"] = "models_updated_during_restatement"
    snapshots: t.List[t.Tuple[SnapshotTableInfo, SnapshotTableInfo]]
    environment_naming_info: EnvironmentNamingInfo
    default_catalog: t.Optional[str] = None


class UnitStarted(Event, frozen=True):
    kind: t.Literal["unit_started"] = "unit_started"
    unit_kind: str
    snapshot: t.Optional[SnapshotId] = None


class UnitFinished(Event, frozen=True):
    """A unit finished. `status` is a `UnitResult` status."""

    kind: t.Literal["unit_finished"] = "unit_finished"
    unit_kind: str
    snapshot: t.Optional[SnapshotId] = None
    status: str
    error: t.Optional[str] = None
    duration_ms: int


class JobSubmitted(Event, frozen=True):
    """A job was accepted. The first event of every job's stream."""

    kind: t.Literal["job_submitted"] = "job_submitted"
    job_id: str
    job_kind: str
    identity: str
    environment: t.Optional[str] = None
    plan_id: t.Optional[str] = None


class JobStarted(Event, frozen=True):
    kind: t.Literal["job_started"] = "job_started"


class JobCancelRequested(Event, frozen=True):
    kind: t.Literal["job_cancel_requested"] = "job_cancel_requested"


class JobFinished(Event, frozen=True):
    """The last event of every job's stream. `status` is succeeded, failed or cancelled."""

    kind: t.Literal["job_finished"] = "job_finished"
    status: str
    error: t.Optional[str] = None
    error_type: t.Optional[str] = None
    result: t.Optional[t.Dict[str, t.Any]] = None


JOB_LIFECYCLE = (JobSubmitted, JobStarted, JobCancelRequested, JobFinished)
"""Events that change a job's `JobInfo`, which is a fold over them."""


class Log(Event, frozen=True):
    kind: t.Literal["log"] = "log"
    level: t.Literal["success", "warning", "error"]
    message: str


AnyEvent = t.Annotated[
    t.Union[
        EvaluationStarted,
        BatchStarted,
        BatchFinished,
        EvaluationFinished,
        CreationStarted,
        TableCreated,
        CreationFinished,
        PromotionStarted,
        ViewUpdated,
        PromotionFinished,
        ModelsSkipped,
        ModelsFailed,
        ModelsUpdatedDuringRestatement,
        UnitStarted,
        UnitFinished,
        JobSubmitted,
        JobStarted,
        JobCancelRequested,
        JobFinished,
        Log,
    ],
    Field(discriminator="kind"),
]


_EVENT_ADAPTER: TypeAdapter[Event] = TypeAdapter(AnyEvent)


def parse_event(data: t.Union[str, bytes, t.Dict[str, t.Any]]) -> Event:
    """Parses an event serialized with `Event.json()` or `Event.dict()`."""
    if isinstance(data, (str, bytes)):
        return _EVENT_ADAPTER.validate_json(data)
    return _EVENT_ADAPTER.validate_python(data)


def node_failure(node: t.Union[SnapshotId, str], error: BaseException) -> NodeFailure:
    """Describes a failed node by the error it raised, unwrapping one level of cause."""
    cause = error.__cause__ or error
    failure = NodeFailure(node=node, error_type=type(cause).__name__, message=str(cause))
    failure._exception = cause
    return failure
