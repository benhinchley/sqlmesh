# SPDX-License-Identifier: Apache-2.0
import typing as t

import pytest

from sqlmesh.core import constants as c
from sqlmesh.core.engine_adapter import create_engine_adapter
from sqlmesh.core.runner import InMemoryLeaseStore, LeaseStore
from sqlmesh.core.runner.leases import StateLeaseStore
from sqlmesh.core.snapshot import SnapshotIntervals
from sqlmesh.core.state_sync import EngineAdapterStateSync

DAY = (0, 86_400_000)
KEY = "a@1"


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def state_sync(duck_conn, tmp_path) -> EngineAdapterStateSync:
    state_sync = EngineAdapterStateSync(
        create_engine_adapter(lambda: duck_conn, "duckdb"),
        schema=c.SQLMESH,
        cache_dir=tmp_path / c.CACHE,
    )
    state_sync.migrate()
    return state_sync


@pytest.fixture(params=["memory", "state"])
def store(request, state_sync) -> LeaseStore:
    return InMemoryLeaseStore() if request.param == "memory" else StateLeaseStore(state_sync)


def _filled(interval=DAY, version="1") -> SnapshotIntervals:
    return SnapshotIntervals(
        name="a", identifier="i", version=version, dev_version="d", intervals=[interval]
    )


def _marker(interval=DAY, version="1") -> SnapshotIntervals:
    return SnapshotIntervals(
        name="a",
        identifier=None,
        version=version,
        dev_version=None,
        pending_restatement_intervals=[interval],
    )


def _view(state_sync: EngineAdapterStateSync) -> t.Tuple[t.List, t.List]:
    """Filled and pending intervals of a@1 as readers see them."""
    _, rows = state_sync.interval_state._get_snapshot_intervals()
    filled = [i for r in rows if r.identifier for i in r.intervals]
    pending = [i for r in rows if r.identifier is None for i in r.pending_restatement_intervals]
    return filled, pending


def test_overlapping_leases_are_exclusive(store: LeaseStore):
    assert store.acquire(KEY, (0, 10), "run-1", priority=False, ttl_s=60)
    assert not store.acquire(KEY, (5, 15), "run-2", priority=False, ttl_s=60)
    # Adjacent intervals and other versions do not overlap.
    assert store.acquire(KEY, (10, 20), "run-2", priority=False, ttl_s=60)
    assert store.acquire("a@2", (0, 10), "run-2", priority=False, ttl_s=60)
    store.release(KEY, (0, 10), "run-1")
    assert store.acquire(KEY, (5, 10), "run-3", priority=False, ttl_s=60)


def test_priority_claim_blocks_new_leases_without_preempting_running_ones(store: LeaseStore):
    assert store.acquire(KEY, DAY, "run-1", priority=False, ttl_s=60)
    # The restatement waits for the running lease, but its claim is recorded.
    assert not store.acquire(KEY, DAY, "restate", priority=True, ttl_s=60)
    assert store.acquire(KEY, DAY, "run-1", priority=False, ttl_s=60), "still held"
    store.release(KEY, DAY, "run-1")
    # A run that arrives after the claim does not get in ahead of it.
    assert not store.acquire(KEY, DAY, "run-2", priority=False, ttl_s=60)
    assert store.acquire(KEY, DAY, "restate", priority=True, ttl_s=60)


def test_earlier_priority_claim_goes_first(store: LeaseStore):
    assert store.acquire(KEY, DAY, "run-1", priority=False, ttl_s=60)
    assert not store.acquire(KEY, DAY, "first", priority=True, ttl_s=60)
    assert not store.acquire(KEY, DAY, "second", priority=True, ttl_s=60)
    store.release(KEY, DAY, "run-1")
    assert not store.acquire(KEY, DAY, "second", priority=True, ttl_s=60)
    assert store.acquire(KEY, DAY, "first", priority=True, ttl_s=60)


def test_leases_and_claims_expire():
    clock = Clock()
    store = InMemoryLeaseStore(clock=clock)
    assert store.acquire(KEY, DAY, "crashed", priority=False, ttl_s=60)
    assert not store.acquire(KEY, DAY, "restate", priority=True, ttl_s=30)
    clock.now += 61
    # The crashed holder's lease expired, and so did the claim nobody renewed.
    assert store.acquire(KEY, DAY, "run-2", priority=False, ttl_s=60)


def test_state_leases_expire(state_sync, mocker):
    store = StateLeaseStore(state_sync)
    now = mocker.patch("sqlmesh.core.runner.leases.now_timestamp", return_value=1_000_000)
    assert store.acquire(KEY, DAY, "crashed", priority=False, ttl_s=60)
    now.return_value += 61_000
    assert store.acquire(KEY, DAY, "run-2", priority=False, ttl_s=60)


def test_state_leases_are_shared_across_processes(state_sync, duck_conn, tmp_path):
    # A second state sync on the same database stands in for another process.
    other = EngineAdapterStateSync(
        create_engine_adapter(lambda: duck_conn, "duckdb"),
        schema=c.SQLMESH,
        cache_dir=tmp_path / "other",
    )
    assert StateLeaseStore(state_sync).acquire(KEY, DAY, "run-1", priority=False, ttl_s=60)
    assert not StateLeaseStore(other).acquire(KEY, DAY, "run-2", priority=False, ttl_s=60)


def test_record_and_release_records_and_frees_the_interval(store: LeaseStore, state_sync):
    assert store.acquire(KEY, DAY, "run-1", priority=False, ttl_s=60)
    assert store.record_and_release(KEY, DAY, "run-1", _filled(), state_sync) == []
    assert _view(state_sync) == ([DAY], [])
    assert store.acquire(KEY, DAY, "run-2", priority=False, ttl_s=60)


def test_marker_written_while_the_lease_ran_survives_the_fill(
    store: LeaseStore, state_sync, mocker
):
    clock = Clock()
    clock.now = 1.0
    mocker.patch("sqlmesh.core.runner.leases.now_timestamp", lambda: int(clock.now * 1000))
    mocker.patch("sqlmesh.core.state_sync.db.interval.now_timestamp", lambda: int(clock.now * 1000))
    if isinstance(store, InMemoryLeaseStore):
        store._clock = clock
    # A marker from before the lease is cleared by the fill, as today.
    state_sync.add_snapshots_intervals([_marker((0, 100))])
    clock.now = 2.0
    assert store.acquire(KEY, DAY, "run-1", priority=False, ttl_s=60)
    # Late data lands while the batch runs.
    clock.now = 3.0
    state_sync.add_snapshots_intervals([_marker((10, 20))])

    clock.now = 4.0
    assert store.record_and_release(KEY, DAY, "run-1", _filled(), state_sync) == [(10, 20)]
    assert _view(state_sync) == ([DAY], [(10, 20)])


def test_marker_on_another_version_does_not_survive(store: LeaseStore, state_sync):
    assert store.acquire(KEY, DAY, "run-1", priority=False, ttl_s=60)
    state_sync.add_snapshots_intervals([_marker(DAY, version="2")])
    assert store.record_and_release(KEY, DAY, "run-1", _filled(), state_sync) == []
