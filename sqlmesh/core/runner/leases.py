# SPDX-License-Identifier: Apache-2.0
"""Interval leases: how concurrent runs and plans split overlapping work.

A unit leases a batch's interval of a snapshot version (see `lease_key`) before evaluating it and releases
the lease once the interval is recorded. Two graphs that compiled the same missing
interval then evaluate it once: the second finds it held, waits, and then finds it done.

Re-filling an interval that is already recorded (a restatement, a rebuild or late data)
takes a priority lease. A priority request that cannot be granted yet is kept as a claim:
leases already running finish, but no new normal lease overlapping it is granted.

Marking an interval dirty while a lease on it is running invalidates the lease. Its
holder then marks the interval dirty again after recording it, because the data it wrote
may predate the change.
"""

from __future__ import annotations

import abc
import threading
import time
import typing as t
from dataclasses import dataclass, field

from sqlmesh.core.snapshot.definition import Interval

if t.TYPE_CHECKING:
    from sqlmesh.core.snapshot import Snapshot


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
        """Leases `interval` of the snapshot version `key` to `holder`, or returns False if another holder has it.

        A denied priority request is kept as a claim that blocks new normal leases until
        `holder` asks again and gets it, or the claim expires after `ttl_s`. Asking again
        for a lease the holder already has renews it.
        """

    @abc.abstractmethod
    def release(self, key: str, interval: Interval, holder: str) -> t.List[Interval]:
        """Ends the holder's lease or claim. Returns the intervals marked dirty while it ran."""

    @abc.abstractmethod
    def invalidate(self, key: str, interval: Interval) -> None:
        """Records that `interval` of the snapshot version `key` was marked dirty, on every running lease it overlaps.

        Call it before writing the dirty marker, so a holder that releases in between
        always either sees the invalidation or recorded its interval before the marker.
        """


@dataclass
class _Lease:
    key: str
    interval: Interval
    holder: str
    priority: bool
    granted: bool
    expires: float
    claimed_at: float
    invalidated_by: t.List[Interval] = field(default_factory=list)

    def overlaps(self, key: str, interval: Interval) -> bool:
        return self.key == key and self.interval[0] < interval[1] and interval[0] < self.interval[1]


class InMemoryLeaseStore(LeaseStore):
    """Coordinates runners in one process. Leases are lost when the process exits."""

    def __init__(self, clock: t.Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: t.List[_Lease] = []

    def acquire(
        self, key: str, interval: Interval, holder: str, *, priority: bool, ttl_s: float
    ) -> bool:
        with self._lock:
            now = self._clock()
            self._leases = [lease for lease in self._leases if lease.expires > now]
            own = self._find(key, interval, holder)
            others = [
                lease
                for lease in self._leases
                if lease.holder != holder and lease.overlaps(key, interval)
            ]
            if own and own.granted:
                own.expires = now + ttl_s
                return True

            claimed_at = own.claimed_at if own else now
            if priority:
                # Wait for running leases and for priority claims made before this one.
                blocked = any(
                    lease.granted or (lease.priority and lease.claimed_at < claimed_at)
                    for lease in others
                )
            else:
                blocked = bool(others)
            if blocked:
                if priority:
                    if own:
                        own.expires = now + ttl_s
                    else:
                        self._leases.append(
                            _Lease(key, interval, holder, True, False, now + ttl_s, now)
                        )
                return False

            if own:
                own.granted, own.expires = True, now + ttl_s
            else:
                self._leases.append(_Lease(key, interval, holder, priority, True, now + ttl_s, now))
            return True

    def release(self, key: str, interval: Interval, holder: str) -> t.List[Interval]:
        with self._lock:
            own = self._find(key, interval, holder)
            if not own:
                return []
            self._leases.remove(own)
            return own.invalidated_by

    def invalidate(self, key: str, interval: Interval) -> None:
        with self._lock:
            for lease in self._leases:
                if lease.granted and lease.overlaps(key, interval):
                    lease.invalidated_by.append(interval)

    def _find(self, key: str, interval: Interval, holder: str) -> t.Optional[_Lease]:
        return next(
            (
                lease
                for lease in self._leases
                if lease.key == key and lease.interval == interval and lease.holder == holder
            ),
            None,
        )
