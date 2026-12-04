# SPDX-License-Identifier: Apache-2.0
"""Interval leases: how concurrent runs and plans split overlapping work.

A unit leases a batch's interval of a snapshot version (see `lease_key`) before evaluating
it. When the batch is done, `record_and_release` records the interval and ends the lease
in one write. Two graphs that compiled the same missing interval then evaluate it once: the
second finds it held, waits, and then finds it recorded.

Re-filling an interval that is already recorded (a restatement, a rebuild or late data)
takes a priority lease. A priority request that cannot be granted yet is kept as a claim:
leases already running finish, but no new normal lease overlapping it is granted, and
earlier claims go first. Nothing is preempted.

A dirty marker written while a lease ran survives the lease: recording the interval would
clear the marker, so `record_and_release` writes it again after the fill.
"""

from __future__ import annotations

import abc
import itertools
import threading
import time
import typing as t

from sqlmesh.core.snapshot.definition import Interval, SnapshotIntervals
from sqlmesh.core.state_sync.db.lease import (
    CLAIM,
    GRANTED,
    LEASE,
    PRIORITY,
    LeaseRow,
    LeaseState,
)
from sqlmesh.utils import random_id
from sqlmesh.utils.date import now_timestamp

if t.TYPE_CHECKING:
    from sqlmesh.core.snapshot import Snapshot
    from sqlmesh.core.state_sync import StateSync
    from sqlmesh.core.state_sync.db.facade import EngineAdapterStateSync


def lease_key(snapshot: Snapshot, is_deployable: bool = True) -> str:
    """Identifies the intervals a snapshot records: by version, or by dev version in dev."""
    if is_deployable:
        return f"{snapshot.name}@{snapshot.version}"
    return f"{snapshot.name}@dev:{snapshot.dev_version}"


class LeaseStore(abc.ABC):
    """Leases on intervals of snapshot versions, shared by every runner that may overlap."""

    @abc.abstractmethod
    def acquire(
        self, key: str, interval: Interval, holder: str, *, priority: bool, ttl_s: float
    ) -> bool:
        """Leases `interval` of `key` to `holder`, or returns False if another holder has it.

        A denied priority request is kept as a claim that blocks new normal leases until
        `holder` asks again and gets it, or the claim expires after `ttl_s`. Asking again
        for a lease the holder already has renews it.
        """

    @abc.abstractmethod
    def record_and_release(
        self,
        key: str,
        interval: Interval,
        holder: str,
        intervals: SnapshotIntervals,
        state_sync: StateSync,
    ) -> t.List[Interval]:
        """Records `intervals`, writes again any dirty marker added while the lease ran, and
        ends the lease, all in one write. Returns the re-written markers."""

    @abc.abstractmethod
    def release(self, key: str, interval: Interval, holder: str) -> None:
        """Ends the holder's lease or claim without recording anything."""


_sequence = itertools.count()


def _row_id(now_ms: int) -> str:
    """Sorts in creation order: by time, then by a counter, then by a random suffix that
    keeps IDs unique across processes."""
    return f"{now_ms:015d}-{next(_sequence) % 10**9:09d}-{random_id(short=True)}"


def _decide(
    rows: t.List[LeaseRow], holder: str, priority: bool, now_ms: int
) -> t.Tuple[t.Optional[LeaseRow], bool]:
    """The holder's own row, and whether a lease may be granted, given overlapping rows."""
    own = next((r for r in rows if r.holder == holder and r.kind != "invalidation"), None)
    others = [r for r in rows if r.holder != holder and r.kind != "invalidation"]
    if own and own.kind in GRANTED:
        return own, True
    if priority:
        # Wait for running leases and for priority claims made before this one. Row IDs
        # sort in creation order, and a new request sorts after every existing row.
        blocked = any(
            r.kind in GRANTED or (r.kind == CLAIM and (own is None or r.id < own.id))
            for r in others
        )
    else:
        blocked = bool(others)
    return own, not blocked


class InMemoryLeaseStore(LeaseStore):
    """Coordinates runners in one process. Leases are lost when the process exits."""

    def __init__(self, clock: t.Callable[[], float] = time.time):
        self._clock = clock
        self._lock = threading.Lock()
        self._rows: t.Dict[str, LeaseRow] = {}

    def acquire(
        self, key: str, interval: Interval, holder: str, *, priority: bool, ttl_s: float
    ) -> bool:
        with self._lock:
            now_ms = int(self._clock() * 1000)
            expires = now_ms + int(ttl_s * 1000)
            self._rows = {i: r for i, r in self._rows.items() if r.expires_ts > now_ms}
            own, grant = _decide(self._overlapping(key, interval), holder, priority, now_ms)
            if own and own.interval != interval:
                own = None
            if grant:
                kind = PRIORITY if priority else LEASE
                granted_ts = own.granted_ts if own and own.granted_ts else now_ms
                row = LeaseRow(
                    own.id if own else _row_id(now_ms), key, *interval, holder, kind,
                    own.created_ts if own else now_ms, granted_ts, expires,
                )  # fmt: skip
                self._rows[row.id] = row
            elif priority:
                row = LeaseRow(
                    own.id if own else _row_id(now_ms), key, *interval, holder, CLAIM,
                    own.created_ts if own else now_ms, None, expires,
                )  # fmt: skip
                self._rows[row.id] = row
            return grant

    def record_and_release(
        self,
        key: str,
        interval: Interval,
        holder: str,
        intervals: SnapshotIntervals,
        state_sync: StateSync,
    ) -> t.List[Interval]:
        with self._lock:
            own = self._own(key, interval, holder)
            return _record(own, interval, intervals, state_sync)

    def release(self, key: str, interval: Interval, holder: str) -> None:
        with self._lock:
            self._own(key, interval, holder)

    def _own(self, key: str, interval: Interval, holder: str) -> t.Optional[LeaseRow]:
        for row_id, row in list(self._rows.items()):
            if row.lease_key == key and row.interval == interval and row.holder == holder:
                return self._rows.pop(row_id)
        return None

    def _overlapping(self, key: str, interval: Interval) -> t.List[LeaseRow]:
        start, end = interval
        return [
            r
            for r in self._rows.values()
            if r.lease_key == key and r.start_ts < end and start < r.end_ts
        ]


class StateLeaseStore(LeaseStore):
    """Keeps leases in the state database, so runners in different processes share them.

    Each operation is one transaction that first locks the lease key's row with
    `SELECT ... FOR UPDATE`, so decisions on one key are serial across processes. That needs
    a state engine with transactions and locking reads, such as Postgres or MySQL. On other
    engines, such as DuckDB, only runners in one process are coordinated, through a local lock.
    """

    def __init__(self, state_sync: EngineAdapterStateSync):
        self.state_sync = state_sync
        self.lease_state: LeaseState = state_sync.lease_state
        self._local = threading.Lock()

    def acquire(
        self, key: str, interval: Interval, holder: str, *, priority: bool, ttl_s: float
    ) -> bool:
        self.lease_state.ensure_key(key)
        with self._local, self.state_sync.engine_adapter.transaction():
            self.lease_state.lock_key(key)
            now_ms = now_timestamp()
            expires = now_ms + int(ttl_s * 1000)
            self.lease_state.delete_expired(now_ms)
            rows = self.lease_state.overlapping(key, interval, now_ms)
            own, grant = _decide(rows, holder, priority, now_ms)
            if own and own.interval != interval:
                own = None
            if grant:
                kind = PRIORITY if priority else LEASE
                if own:
                    self.lease_state.update(
                        own.id, kind=kind, expires_ts=expires, granted_ts=own.granted_ts or now_ms
                    )
                else:
                    self.lease_state.insert(
                        LeaseRow(
                            _row_id(now_ms), key, *interval, holder, kind, now_ms, now_ms, expires
                        )
                    )
            elif priority:
                if own:
                    self.lease_state.update(own.id, expires_ts=expires)
                else:
                    self.lease_state.insert(
                        LeaseRow(
                            _row_id(now_ms), key, *interval, holder, CLAIM, now_ms, None, expires
                        )
                    )
        return grant

    def record_and_release(
        self,
        key: str,
        interval: Interval,
        holder: str,
        intervals: SnapshotIntervals,
        state_sync: StateSync,
    ) -> t.List[Interval]:
        with self._local, self.state_sync.engine_adapter.transaction():
            self.lease_state.lock_key(key)
            own = self._own(key, interval, holder)
            rewritten = _record(own, interval, intervals, state_sync)
            if own:
                self.lease_state.delete([own.id])
            return rewritten

    def release(self, key: str, interval: Interval, holder: str) -> None:
        with self._local, self.state_sync.engine_adapter.transaction():
            self.lease_state.lock_key(key)
            own = self._own(key, interval, holder)
            if own:
                self.lease_state.delete([own.id])

    def _own(self, key: str, interval: Interval, holder: str) -> t.Optional[LeaseRow]:
        rows = self.lease_state.overlapping(key, interval, now_timestamp())
        return next((r for r in rows if r.holder == holder and r.interval == interval), None)


def _record(
    own: t.Optional[LeaseRow],
    interval: Interval,
    intervals: SnapshotIntervals,
    state_sync: StateSync,
) -> t.List[Interval]:
    """Records the fill and re-writes markers added since the lease was granted."""
    granted_ts = own.granted_ts if own and own.granted_ts else now_timestamp()
    dirty = (
        state_sync.pending_restatements_since(
            intervals.name, intervals.version, interval, granted_ts
        )
        if intervals.intervals
        else []
    )
    state_sync.add_snapshots_intervals([intervals])
    if dirty:
        # Written after the fill, so reading state applies the marker over it.
        state_sync.add_snapshots_intervals(
            [
                SnapshotIntervals(
                    name=intervals.name,
                    identifier=None,
                    version=intervals.version,
                    dev_version=None,
                    pending_restatement_intervals=dirty,
                )
            ]
        )
    return dirty
