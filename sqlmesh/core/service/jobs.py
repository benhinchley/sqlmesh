# SPDX-License-Identifier: Apache-2.0
"""Jobs: one per mutating request, holding its status, its events and each unit's result.

Layer 3. A job records every event its runner emits, so a client can follow it as it runs,
detach and read it again from an event index, and see what each unit did. The job's own
lifecycle is in the same stream, so its status is a projection of its events. With a
`JobStore`, a job writes each event as it records it, so it outlives the process.
"""

from __future__ import annotations

import logging
import threading
import typing as t
import uuid

from sqlmesh.core import events
from sqlmesh.core.snapshot.definition import Interval, SnapshotId
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.pydantic import PydanticModel

logger = logging.getLogger(__name__)

JobKind = t.Literal["plan", "run", "janitor", "tests"]
JobStatus = t.Literal["queued", "running", "succeeded", "failed", "cancelled"]


class BatchResult(PydanticModel):
    interval: Interval
    batch_index: int
    duration_ms: t.Optional[int] = None
    rows_processed: t.Optional[int] = None
    bytes_processed: t.Optional[int] = None
    query_ids: t.List[str] = []


class UnitRecord(PydanticModel):
    """What one unit of a job did: its status, timing, and per batch the warehouse's stats."""

    unit_id: str
    unit_kind: str
    snapshot: t.Optional[SnapshotId] = None
    status: str = "running"
    error: t.Optional[str] = None
    started_ts: int
    duration_ms: t.Optional[int] = None
    batches: t.List[BatchResult] = []


class JobInfo(PydanticModel):
    id: str
    kind: JobKind
    environment: t.Optional[str] = None
    plan_id: t.Optional[str] = None
    identity: str
    status: JobStatus = "queued"
    error: t.Optional[str] = None
    error_type: t.Optional[str] = None
    result: t.Optional[t.Dict[str, t.Any]] = None
    created_ts: int
    finished_ts: t.Optional[int] = None
    cancel_requested: bool = False

    @property
    def done(self) -> bool:
        return self.status in ("succeeded", "failed", "cancelled")

    @classmethod
    def submitted(cls, event: events.JobSubmitted) -> JobInfo:
        return cls(
            id=event.job_id,
            kind=t.cast(JobKind, event.job_kind),
            environment=event.environment,
            plan_id=event.plan_id,
            identity=event.identity,
            created_ts=event.ts,
        )

    def apply(self, event: events.Event) -> JobInfo:
        """This job's info after `event`; unchanged for events outside its lifecycle."""
        if isinstance(event, events.JobStarted):
            return self.copy(update={"status": "running"})
        if isinstance(event, events.JobCancelRequested):
            return self.copy(update={"cancel_requested": True})
        if isinstance(event, events.JobFinished):
            return self.copy(
                update={
                    "status": event.status,
                    "error": event.error,
                    "error_type": event.error_type,
                    "result": event.result,
                    "finished_ts": event.ts,
                }
            )
        return self


class ServerRestarted(SQLMeshError):
    """The server stopped while the job was queued or running."""


class JobStore(t.Protocol):
    """Where jobs are kept across restarts; `sqlmesh.core.state_sync.db.jobs.JobState`.

    The events are the record. `info`, passed with each lifecycle event, is the job's info
    after it; the store keeps it as a projection, written in the same transaction."""

    def append(
        self, job_id: str, index: int, event: events.Event, info: t.Optional[JobInfo]
    ) -> None: ...

    def load(self, job_id: str) -> t.Optional[t.List[events.Event]]: ...

    def unfinished(self) -> t.List[JobInfo]: ...


class Job:
    """A job: the events it recorded, and what they add up to so far.

    Its lifecycle is events too (`JobSubmitted`, `JobStarted`, `JobCancelRequested`,
    `JobFinished`), so `info` and `units` are folds over `events`, and a job read back from
    a store is the same as the one that wrote it. The service owns its lifetime.
    """

    info: JobInfo

    def __init__(
        self,
        kind: JobKind,
        identity: str,
        environment: t.Optional[str] = None,
        plan_id: t.Optional[str] = None,
        store: t.Optional[JobStore] = None,
    ):
        self._init(store)
        self.record(
            events.JobSubmitted(
                job_id=uuid.uuid4().hex,
                job_kind=kind,
                identity=identity,
                environment=environment,
                plan_id=plan_id,
            )
        )

    @classmethod
    def restore(cls, recorded: t.List[events.Event], store: t.Optional[JobStore] = None) -> Job:
        """The job whose stream is `recorded`. With `store`, later events are stored."""
        job = cls.__new__(cls)
        job._init(store)
        for event in recorded:
            job._apply(event)
        if job.info.cancel_requested:
            job._cancel.set()
        return job

    def _init(self, store: t.Optional[JobStore]) -> None:
        self.events: t.List[events.Event] = []
        self.units: t.Dict[str, UnitRecord] = {}
        self.exception: t.Optional[BaseException] = None
        """The error that failed the job, for callers in the same process."""
        self._cancel = threading.Event()
        self._changed = threading.Condition()
        self._store = store

    @property
    def id(self) -> str:
        return self.info.id

    def should_stop(self) -> bool:
        return self._cancel.is_set()

    def cancel(self) -> None:
        with self._changed:
            if self._cancel.is_set() or self.info.done:
                return
            self._cancel.set()
        self.record(events.JobCancelRequested())

    def record(self, event: events.Event) -> None:
        with self._changed:
            index = len(self.events)
            self._apply(event)
            if self._store:
                # Under the lock, so stored events and projections land in stream order. A
                # store that fails costs the job its record after a restart, not its run.
                lifecycle = isinstance(event, events.JOB_LIFECYCLE)
                try:
                    self._store.append(self.id, index, event, self.info if lifecycle else None)
                except Exception:
                    logger.warning(
                        "Could not store event %s of job %s", index, self.id, exc_info=True
                    )
            self._changed.notify_all()

    def start(self) -> None:
        self.record(events.JobStarted())

    def finish(
        self,
        error: t.Optional[BaseException] = None,
        result: t.Optional[t.Dict[str, t.Any]] = None,
    ) -> None:
        if error is None:
            status = "succeeded"
        elif self._cancel.is_set():
            status = "cancelled"
        else:
            status = "failed"
        self.exception = error
        self.record(
            events.JobFinished(
                status=status,
                error=str(error) if error is not None else None,
                error_type=type(error).__name__ if error is not None else None,
                result=result,
            )
        )

    def _apply(self, event: events.Event) -> None:
        self.events.append(event)
        if isinstance(event, events.JobSubmitted):
            self.info = JobInfo.submitted(event)
        elif isinstance(event, events.JOB_LIFECYCLE):
            self.info = self.info.apply(event)
        else:
            self._track_unit(event)

    def wait(self, after: int, timeout: t.Optional[float] = None) -> t.List[events.Event]:
        """Events from index `after` on, waiting up to `timeout` seconds for one if there are
        none yet and the job is not done."""
        with self._changed:
            if len(self.events) <= after and not self.info.done:
                self._changed.wait(timeout)
            return self.events[after:]

    def _track_unit(self, event: events.Event) -> None:
        if isinstance(event, events.UnitStarted) and event.unit_id:
            self.units[event.unit_id] = UnitRecord(
                unit_id=event.unit_id,
                unit_kind=event.unit_kind,
                snapshot=event.snapshot,
                started_ts=event.ts,
            )
        elif isinstance(event, events.UnitFinished) and event.unit_id in self.units:
            unit = self.units[event.unit_id]
            unit.status = event.status
            unit.error = event.error
            unit.duration_ms = event.duration_ms
        elif isinstance(event, events.BatchFinished) and event.unit_id in self.units:
            stats = event.stats or events.ExecutionStats()
            self.units[event.unit_id].batches.append(
                BatchResult(
                    interval=event.interval,
                    batch_index=event.batch_index,
                    duration_ms=event.duration_ms,
                    rows_processed=stats.rows_processed,
                    bytes_processed=stats.bytes_processed,
                    query_ids=stats.query_ids,
                )
            )
