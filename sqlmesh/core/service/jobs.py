# SPDX-License-Identifier: Apache-2.0
"""Jobs: one per mutating request, holding its status, its events and each unit's result.

Layer 3. A job records every event its runner emits, so a client can follow it as it runs,
detach and read it again from an event index, and see what each unit did.
"""

from __future__ import annotations

import threading
import typing as t
import uuid

from sqlmesh.core import events
from sqlmesh.core.snapshot.definition import Interval, SnapshotId
from sqlmesh.utils.date import now_timestamp
from sqlmesh.utils.pydantic import PydanticModel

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

    @property
    def done(self) -> bool:
        return self.status in ("succeeded", "failed", "cancelled")


class Job:
    """A job in memory. The service owns its lifetime; transports read it."""

    def __init__(
        self,
        kind: JobKind,
        identity: str,
        environment: t.Optional[str] = None,
        plan_id: t.Optional[str] = None,
    ):
        self.info = JobInfo(
            id=uuid.uuid4().hex,
            kind=kind,
            environment=environment,
            plan_id=plan_id,
            identity=identity,
            created_ts=now_timestamp(),
        )
        self.events: t.List[events.Event] = []
        self.units: t.Dict[str, UnitRecord] = {}
        self.exception: t.Optional[BaseException] = None
        """The error that failed the job, for callers in the same process."""
        self._cancel = threading.Event()
        self._changed = threading.Condition()

    @property
    def id(self) -> str:
        return self.info.id

    def should_stop(self) -> bool:
        return self._cancel.is_set()

    def cancel(self) -> None:
        self._cancel.set()

    def record(self, event: events.Event) -> None:
        with self._changed:
            self.events.append(event)
            self._track_unit(event)
            self._changed.notify_all()

    def start(self) -> None:
        with self._changed:
            self.info.status = "running"
            self._changed.notify_all()

    def finish(
        self,
        error: t.Optional[BaseException] = None,
        result: t.Optional[t.Dict[str, t.Any]] = None,
    ) -> None:
        with self._changed:
            if error is None:
                self.info.status = "succeeded"
            elif self._cancel.is_set():
                self.info.status = "cancelled"
            else:
                self.info.status = "failed"
            if error is not None:
                self.exception = error
                self.info.error = str(error)
                self.info.error_type = type(error).__name__
            self.info.result = result
            self.info.finished_ts = now_timestamp()
            self._changed.notify_all()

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
