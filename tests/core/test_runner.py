# SPDX-License-Identifier: Apache-2.0
import typing as t

import pytest

from sqlmesh.core.context import Context
from sqlmesh.core.runner import LocalRunner, RunRequest, Runtime, WorkGraph, compile_run
from sqlmesh.core.runner.units import EvaluateSnapshot
from sqlmesh.utils import CompletionStatus
from tests.conftest import push_plan

pytestmark = pytest.mark.slow

RUN = dict(start="2022-01-01", end="2022-01-05", execution_time="2022-01-06")


def _fixed_date_context(init_and_plan_context: t.Callable) -> Context:
    context, _ = init_and_plan_context("examples/sushi")
    for model in context.models.values():
        if model.start:
            context.upsert_model(model.name, start="2022-01-01")
    push_plan(context, context.plan("prod"))
    return context


def _outcome(context: Context) -> t.Dict[str, t.Tuple[t.Any, ...]]:
    """Recorded intervals and row counts per model, read back from state and the warehouse."""
    env = context.state_sync.get_environment("prod")
    assert env
    snapshots = context.state_sync.get_snapshots(env.snapshots)
    context.state_sync.refresh_snapshot_intervals(snapshots.values())
    outcome = {}
    for snapshot in snapshots.values():
        if not snapshot.is_model or snapshot.is_symbolic:
            continue
        row = context.engine_adapter.fetchone(f"SELECT COUNT(*) FROM {snapshot.table_name()}")
        outcome[snapshot.name] = (tuple(snapshot.intervals), row[0] if row else None)
    return outcome


def test_local_runner_matches_built_in_run(init_and_plan_context: t.Callable):
    built_in = _fixed_date_context(init_and_plan_context)
    assert built_in.run("prod", skip_janitor=True, **RUN) == CompletionStatus.SUCCESS
    expected = _outcome(built_in)

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime(context.state_sync, context.snapshot_evaluator, context.default_catalog)
    graph = compile_run(RunRequest(environment="prod", **RUN), runtime)

    # The graph survives a round trip through JSON, as it would to another process.
    graph = WorkGraph.parse_raw(graph.json())
    assert any(isinstance(u, EvaluateSnapshot) for u in graph.units.values())

    status = LocalRunner(runtime, max_workers=context.concurrent_tasks).execute_graph(graph)

    assert status == CompletionStatus.SUCCESS
    assert _outcome(context) == expected
    assert any(intervals for intervals, _ in expected.values())

    # Executing the same graph again finds every batch recorded and does no work.
    assert LocalRunner(runtime).execute_graph(graph) == CompletionStatus.SUCCESS
    assert _outcome(context) == expected


def test_units_are_preempted_when_a_plan_lands(init_and_plan_context: t.Callable):
    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime(context.state_sync, context.snapshot_evaluator, context.default_catalog)
    graph = compile_run(RunRequest(environment="prod", **RUN), runtime)
    stale = graph.copy(
        update={"origin": graph.origin.copy(update={"expected_plan_id": "another-plan"})}
    )

    with pytest.raises(Exception, match="Circuit"):
        LocalRunner(runtime).execute_graph(stale)
    env = context.state_sync.get_environment("prod")
    assert env
    snapshots = context.state_sync.get_snapshots(env.snapshots).values()
    context.state_sync.refresh_snapshot_intervals(snapshots)
    assert not any(s.intervals for s in snapshots)
