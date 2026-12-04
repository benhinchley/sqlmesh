# SPDX-License-Identifier: Apache-2.0
from sqlmesh.core.runner import InMemoryLeaseStore

DAY = (0, 10)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_overlapping_leases_are_exclusive():
    store = InMemoryLeaseStore()
    assert store.acquire("a@1", (0, 10), "run-1", priority=False, ttl_s=60)
    assert not store.acquire("a@1", (5, 15), "run-2", priority=False, ttl_s=60)
    # Adjacent intervals and other versions do not overlap.
    assert store.acquire("a@1", (10, 20), "run-2", priority=False, ttl_s=60)
    assert store.acquire("a@2", (0, 10), "run-2", priority=False, ttl_s=60)
    store.release("a@1", (0, 10), "run-1")
    assert store.acquire("a@1", (5, 10), "run-2", priority=False, ttl_s=60)


def test_priority_claim_blocks_new_leases_without_preempting_running_ones():
    store = InMemoryLeaseStore()
    assert store.acquire("a@1", DAY, "run-1", priority=False, ttl_s=60)
    # The restatement waits for the running lease, but its claim is recorded.
    assert not store.acquire("a@1", DAY, "restate", priority=True, ttl_s=60)
    assert store.acquire("a@1", DAY, "run-1", priority=False, ttl_s=60), "still held"
    store.release("a@1", DAY, "run-1")
    # A run that arrives after the claim does not get in ahead of it.
    assert not store.acquire("a@1", DAY, "run-2", priority=False, ttl_s=60)
    assert store.acquire("a@1", DAY, "restate", priority=True, ttl_s=60)


def test_earlier_priority_claim_goes_first():
    store = InMemoryLeaseStore()
    assert store.acquire("a@1", DAY, "run-1", priority=False, ttl_s=60)
    assert not store.acquire("a@1", DAY, "first", priority=True, ttl_s=60)
    assert not store.acquire("a@1", DAY, "second", priority=True, ttl_s=60)
    store.release("a@1", DAY, "run-1")
    assert not store.acquire("a@1", DAY, "second", priority=True, ttl_s=60)
    assert store.acquire("a@1", DAY, "first", priority=True, ttl_s=60)


def test_leases_and_claims_expire():
    clock = Clock()
    store = InMemoryLeaseStore(clock=clock)
    assert store.acquire("a@1", DAY, "crashed", priority=False, ttl_s=60)
    assert not store.acquire("a@1", DAY, "restate", priority=True, ttl_s=30)
    clock.now = 61
    # The crashed holder's lease expired, and so did the claim nobody renewed.
    assert store.acquire("a@1", DAY, "run-2", priority=False, ttl_s=60)


def test_release_reports_markers_written_while_the_lease_ran():
    store = InMemoryLeaseStore()
    store.invalidate("a@1", DAY)  # Before the lease: not reported.
    assert store.acquire("a@1", DAY, "run-1", priority=False, ttl_s=60)
    store.invalidate("a@1", (5, 20))
    store.invalidate("b@1", DAY)
    assert store.release("a@1", DAY, "run-1") == [(5, 20)]
