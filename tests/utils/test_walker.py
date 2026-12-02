# SPDX-License-Identifier: Apache-2.0
import pytest

from sqlmesh.utils.walker import GraphWalker


def _run_all(walker: GraphWalker, fail: set) -> list:
    """Runs nodes one ready-batch at a time and returns the order they started."""
    started = []
    while not walker.done:
        batch = walker.ready()
        assert batch, "walker is not done but nothing is ready"
        for node in batch:
            walker.start(node)
            started.append(node)
        for node in batch:
            walker.finish(node, failed=node in fail)
    return started


def test_failure_skips_only_descendants():
    # a -> b -> d, a -> c, e is independent; d also depends on e.
    walker = GraphWalker({"a": [], "e": [], "b": ["a"], "c": ["a"], "d": ["b", "e"]})

    started = _run_all(walker, fail={"b"})

    assert started == ["a", "e", "b", "c"]
    assert walker.failed == ["b"]
    assert walker.skipped == ["d"]
    assert walker.succeeded == ["a", "e", "c"]


def test_skips_are_transitive_and_reported_once():
    walker = GraphWalker({"a": [], "b": ["a"], "c": ["b"], "d": ["b", "c"]})

    walker.start("a")
    assert walker.finish("a", failed=True) == ["b", "c", "d"]
    assert walker.skipped == ["b", "c", "d"]
    assert walker.done


def test_concurrency_limits_hold_nodes_until_a_slot_frees():
    walker = GraphWalker(
        {"a1": [], "a2": [], "a3": [], "b1": []},
        concurrency_keys={"a1": ["gw:a"], "a2": ["gw:a"], "a3": ["gw:a"], "b1": ["gw:b"]},
        limits={"gw:a": 2},
    )

    assert walker.ready() == ["a1", "a2", "b1"]
    for node in walker.ready():
        walker.start(node)
    assert walker.ready() == []

    walker.finish("a2")
    assert walker.ready() == ["a3"]


def test_rejects_out_of_order_calls():
    walker = GraphWalker({"a": [], "b": ["a"]})

    with pytest.raises(ValueError):
        walker.start("b")
    with pytest.raises(ValueError):
        walker.finish("a")
    with pytest.raises(ValueError):
        GraphWalker({"a": ["missing"]})
