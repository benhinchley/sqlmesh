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


def test_local_runner_matches_built_in_run(init_and_plan_context: t.Callable, monkeypatch):
    # sushi.raw_marketing draws from Python's global `random`, which other sushi models reseed,
    # so its rows depend on which model ran just before it. Execution order is not part of the
    # contract, so pin those draws.
    import random

    monkeypatch.setattr(random, "randint", lambda a, b: a)
    monkeypatch.setattr(random, "sample", lambda population, k: list(population)[:k])
    built_in = _fixed_date_context(init_and_plan_context)
    # The baseline is the built-in scheduler, which Context.run no longer uses.
    status = built_in.scheduler("prod").run(
        "prod", auto_restatement_enabled=True, run_environment_statements=True, **RUN
    )
    assert status == CompletionStatus.SUCCESS
    expected = _outcome(built_in)

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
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
    runtime = Runtime.from_context(context)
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


def test_runtime_from_config_runs_without_project_files(
    init_and_plan_context: t.Callable, tmp_path, monkeypatch
):
    from sqlmesh.core.config import DuckDBConnectionConfig, GatewayConfig

    # A database file, so a second runtime sees the state the project wrote.
    project_context, _ = init_and_plan_context("examples/sushi")
    config = project_context.config.copy(
        update={
            "gateways": {
                "local": GatewayConfig(
                    connection=DuckDBConnectionConfig(database=str(tmp_path / "db.duckdb"))
                )
            },
            "default_gateway": "local",
        }
    )
    context = Context(paths=project_context.path, config=config)
    for model in context.models.values():
        if model.start:
            context.upsert_model(model.name, start="2022-01-01")
    push_plan(context, context.plan("prod", no_prompts=True))
    context.close()

    # The worker has config only: no project directory, no Context.
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    monkeypatch.chdir(worker_dir)
    runtime = Runtime.from_config(config, cache_dir=worker_dir / ".cache")
    try:
        status = LocalRunner(runtime).run(RunRequest(environment="prod", **RUN))
        assert status == CompletionStatus.SUCCESS
        env = runtime.state_sync.get_environment("prod")
        assert env
        snapshots = runtime.state_sync.get_snapshots(env.snapshots)
        runtime.state_sync.refresh_snapshot_intervals(snapshots.values())
        orders = next(s for s in snapshots.values() if s.name.endswith('"orders"'))
        assert orders.intervals
        row = runtime.snapshot_evaluator.adapter.fetchone(
            f"SELECT COUNT(*) FROM {orders.table_name()}"
        )
        assert row and row[0] > 0
    finally:
        runtime.close()


def test_plan_graph_applies_after_a_round_trip(init_and_plan_context: t.Callable, monkeypatch):
    import random

    from sqlmesh.core.runner import compile_plan, execute

    # See test_local_runner_matches_built_in_run: sushi.raw_marketing depends on unit order.
    monkeypatch.setattr(random, "randint", lambda a, b: a)
    monkeypatch.setattr(random, "sample", lambda population, k: list(population)[:k])

    applied, plan = init_and_plan_context("examples/sushi")
    applied.apply(plan)
    expected = _outcome(applied)
    assert any(intervals for intervals, _ in expected.values())

    context, plan = init_and_plan_context("examples/sushi")
    runtime = Runtime.from_context(context)
    evaluatable = plan.to_evaluatable()
    runtime.put_plan(evaluatable)
    graph = WorkGraph.parse_raw(compile_plan(evaluatable, runtime).json())
    assert [p.name for p in graph.phases][-2:] == [
        "VirtualLayerUpdateStage",
        "FinalizeEnvironmentStage",
    ]

    # A runner walks the graph in any order its edges allow; this one walks it in reverse
    # insertion order among ready units.
    walker = graph.walker()
    while not walker.done:
        unit_id = sorted(walker.ready())[-1]
        walker.start(unit_id)
        execute(graph.units[unit_id], graph, runtime).raise_for_status()
        walker.finish(unit_id)

    assert _outcome(context) == expected
    env = context.state_sync.get_environment("prod")
    assert env and env.finalized_ts
