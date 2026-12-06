# SPDX-License-Identifier: Apache-2.0
import typing as t
from importlib import metadata
from unittest import mock

import pytest
from pydantic import Field

from sqlmesh.core.config import RunnerConfig
from sqlmesh.core.console import Console, ConsoleObserver
from sqlmesh.core.context import Context
from sqlmesh.core.events import (
    BatchFinished,
    BatchStarted,
    EvaluationFinished,
    EvaluationStarted,
    Event,
    parse_event,
)
from sqlmesh.core.runner import LocalRunner, Runner, RunRequest, Runtime, WorkGraph, compile_run
from sqlmesh.core.snapshot import Snapshot
from sqlmesh.core.runner.units import EvaluateSnapshot
from sqlmesh.utils import CompletionStatus
from sqlmesh.utils.date import to_timestamp
from sqlmesh.utils.errors import ConfigError, PlanError
from tests.conftest import push_plan

pytestmark = pytest.mark.slow

RUN: t.Dict[str, t.Any] = dict(start="2022-01-01", end="2022-01-05", execution_time="2022-01-06")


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
    graph = _compile_run(runtime)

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


def test_first_dev_plan_before_upstream_starts_creates_every_table(copy_to_temp_path, mocker):
    # sushi.orders starts "1 week ago", so a first plan for 2023 has nothing to fill for it, but
    # sushi.customers is created from it and the dev view for sushi.items points at its table.
    context = Context(paths=copy_to_temp_path("examples/sushi"), config="test_config")
    context.plan("dev", start="2023-01-01", end="2023-01-03", auto_apply=True, no_prompts=True)

    env = context.state_sync.get_environment("dev")
    assert env
    for snapshot in context.state_sync.get_snapshots(env.snapshots).values():
        if snapshot.is_model and not snapshot.is_symbolic:
            assert context.engine_adapter.table_exists(
                snapshot.table_name(is_deployable=False)
            ) or context.engine_adapter.table_exists(snapshot.table_name()), snapshot.name
    assert context.fetchdf("SELECT COUNT(*) AS n FROM sushi__dev.customers")["n"][0] == 0


def test_plan_error_names_the_failed_unit_and_its_cause(init_and_plan_context: t.Callable, mocker):
    context, plan = init_and_plan_context("examples/sushi")
    mocker.patch(
        "sqlmesh.core.snapshot.evaluator.SnapshotEvaluator.evaluate",
        side_effect=RuntimeError("warehouse said no"),
    )
    with pytest.raises(PlanError, match="warehouse said no") as error:
        context.apply(plan)
    assert "evaluate_snapshot" in str(error.value)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_events_render_the_same_after_a_round_trip(init_and_plan_context: t.Callable):
    context = _fixed_date_context(init_and_plan_context)
    emitted: t.List[Event] = []
    runtime = Runtime.from_context(context)
    runtime.observer = emitted.append

    status = LocalRunner(runtime).run(RunRequest(environment="prod", **RUN))
    assert status == CompletionStatus.SUCCESS

    # A client renders a stream it received as JSON, as from a server, the way the runner's
    # own process renders the original events.
    received = [parse_event(e.json()) for e in emitted]
    assert received == emitted
    assert {type(e) for e in emitted} >= {
        EvaluationStarted,
        BatchStarted,
        BatchFinished,
        EvaluationFinished,
    }

    local, remote = mock.create_autospec(Console), mock.create_autospec(Console)
    for console, stream in ((local, emitted), (remote, received)):
        observer = ConsoleObserver(console, runtime.snapshot)
        for event in stream:
            observer(event)
    assert remote.mock_calls == local.mock_calls
    batches = local.start_evaluation_progress.call_args.args[0]
    assert all(isinstance(s, Snapshot) for s in batches)
    assert local.update_snapshot_evaluation_progress.call_count == sum(
        len(i) for i in batches.values()
    )


def test_units_are_preempted_when_a_plan_lands(init_and_plan_context: t.Callable):
    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    graph = _compile_run(runtime)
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
    evaluatable = plan.to_evaluatable()
    Runtime.from_context(context).put_plan(evaluatable)
    graph = WorkGraph.parse_raw(
        compile_plan(
            evaluatable,
            context.state_sync,
            default_catalog=context.default_catalog,
            signals=Runtime.from_context(context).signal_checks(),
        ).json()
    )
    # Units read the plan from state, not from the runtime that stored it.
    runtime = Runtime.from_context(context)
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


def _compile_run(runtime: Runtime) -> WorkGraph:
    return compile_run(
        RunRequest(environment="prod", **RUN),
        runtime.state_sync,
        signals=runtime.signal_checks(),
    )


def _orders_unit(graph: WorkGraph) -> EvaluateSnapshot:
    return next(
        u
        for u in graph.units.values()
        if isinstance(u, EvaluateSnapshot) and u.snapshot.name.endswith('"orders"')
    )


def _walk(graph: WorkGraph, runtime: Runtime, stop_at: t.Optional[str] = None) -> None:
    from sqlmesh.core.runner import execute

    walker = graph.walker()
    while not walker.done:
        unit_id = sorted(walker.ready())[0]
        if unit_id == stop_at:
            return
        walker.start(unit_id)
        execute(graph.units[unit_id], graph, runtime).raise_for_status()
        walker.finish(unit_id)


def test_interval_held_by_another_run_is_not_evaluated(init_and_plan_context: t.Callable, mocker):
    from sqlmesh.core.runner import execute
    from sqlmesh.core.runner.leases import lease_key
    from sqlmesh.core.scheduler import Scheduler

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    graph = _compile_run(runtime)
    unit = _orders_unit(graph)
    orders = runtime.snapshots(graph.snapshot_ids)[unit.snapshot]
    interval = unit.batches[0].interval

    _walk(graph, runtime, stop_at=unit.id)
    assert runtime.leases.acquire(
        lease_key(orders), interval, "other-run", priority=False, ttl_s=60
    )
    evaluate = mocker.spy(Scheduler, "evaluate")
    assert execute(unit, graph, runtime).status == "held_elsewhere"
    assert evaluate.call_count == 0

    runtime.leases.release(lease_key(orders), interval, "other-run")
    assert execute(unit, graph, runtime).status == "done"
    assert evaluate.call_count == len(unit.batches)


def test_marker_written_during_evaluation_survives(init_and_plan_context: t.Callable, mocker):
    from sqlmesh.core.runner import execute, mark_dirty
    from sqlmesh.core.snapshot import SnapshotEvaluator

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    graph = _compile_run(runtime)
    unit = _orders_unit(graph)
    snapshots = runtime.snapshots(graph.snapshot_ids)
    interval = unit.batches[0].interval
    _walk(graph, runtime, stop_at=unit.id)

    # Late data for orders lands after the warehouse write, before the interval is recorded.
    original = SnapshotEvaluator.evaluate

    def evaluate_with_late_data(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        mark_dirty(runtime, snapshots, {unit.snapshot: interval})
        return result

    mocker.patch.object(SnapshotEvaluator, "evaluate", evaluate_with_late_data)
    assert execute(unit, graph, runtime).ok

    # Recording the batch did not clear the marker: the interval is still to be re-filled.
    orders = runtime.with_current_intervals(snapshots[unit.snapshot])
    orders.apply_pending_restatement_intervals()
    assert not any(s <= interval[0] and interval[1] <= e for s, e in orders.intervals)


def test_mark_dirty_refills_downstream_on_the_next_run(init_and_plan_context: t.Callable):
    from sqlmesh.core.runner import mark_dirty

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    runner = LocalRunner(runtime)
    assert runner.run(RunRequest(environment="prod", **RUN)) == CompletionStatus.SUCCESS
    graph = _compile_run(runtime)
    assert not graph.has_work

    snapshots = runtime.snapshots(graph.snapshot_ids)
    orders_id = next(s for s in snapshots if s.name.endswith('"orders"'))
    day = (to_timestamp("2022-01-02"), to_timestamp("2022-01-03"))
    marked = mark_dirty(runtime, snapshots, {orders_id: day})
    assert orders_id in marked and len(marked) > 1

    graph = _compile_run(runtime)
    evaluated = {u.snapshot for u in graph.units.values() if isinstance(u, EvaluateSnapshot)}
    assert orders_id in evaluated
    assert evaluated <= set(marked)
    assert runner.execute_graph(graph) == CompletionStatus.SUCCESS
    assert not _compile_run(runtime).has_work


def test_claim_is_dropped_when_another_holder_fills_the_interval(
    init_and_plan_context: t.Callable,
):
    from sqlmesh.core.runner import execute, mark_dirty
    from sqlmesh.core.runner.leases import lease_key

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    assert (
        LocalRunner(runtime).run(RunRequest(environment="prod", **RUN)) == CompletionStatus.SUCCESS
    )
    snapshots = runtime.snapshots(_compile_run(runtime).snapshot_ids)
    orders_id = next(s for s in snapshots if s.name.endswith('"orders"'))
    day = (to_timestamp("2022-01-02"), to_timestamp("2022-01-03"))
    mark_dirty(runtime, {orders_id: snapshots[orders_id]}, {orders_id: day})

    graph = _compile_run(runtime)
    unit = _orders_unit(graph)
    interval = unit.batches[0].interval
    key = lease_key(snapshots[orders_id])

    # Another holder is re-filling the dirty interval, so this unit leaves a priority claim.
    assert runtime.leases.acquire(key, interval, "other", priority=True, ttl_s=60)
    assert execute(unit, graph, runtime).status == "held_elsewhere"
    assert not runtime.leases.acquire(key, interval, "third", priority=False, ttl_s=60)

    # The other holder records the interval and releases.
    context.state_sync.add_interval(snapshots[orders_id], *interval)
    runtime.leases.release(key, interval, "other")
    assert execute(unit, graph, runtime).status == "already_done"

    # The claim went with it: new runs are not blocked until it expires.
    assert runtime.leases.acquire(key, interval, "third", priority=False, ttl_s=60)


def test_failed_restatement_plan_is_finished_by_the_next_run(
    init_and_plan_context: t.Callable, mocker
):
    from sqlmesh.core.snapshot import SnapshotEvaluator

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    runner = LocalRunner(runtime)
    assert runner.run(RunRequest(environment="prod", **RUN)) == CompletionStatus.SUCCESS
    snapshots = runtime.snapshots(_compile_run(runtime).snapshot_ids)
    orders = next(s for s in snapshots.values() if s.name.endswith('"orders"'))

    # The restatement plan's backfill fails on its first evaluation.
    mocker.patch.object(SnapshotEvaluator, "evaluate", side_effect=RuntimeError("warehouse down"))
    with pytest.raises(Exception):
        context.plan(
            "prod",
            restate_models=["sushi.orders"],
            start="2022-01-02",
            end="2022-01-02",
            execution_time=RUN["execution_time"],
            auto_apply=True,
            no_prompts=True,
            skip_tests=True,
        )
    mocker.stopall()

    # The restated intervals are still recorded, but marked dirty, so a plain run re-fills
    # them instead of the restatement being lost.
    graph = _compile_run(runtime)
    evaluated = {u.snapshot for u in graph.units.values() if isinstance(u, EvaluateSnapshot)}
    assert orders.snapshot_id in evaluated
    assert runner.execute_graph(graph) == CompletionStatus.SUCCESS
    assert not _compile_run(runtime).has_work


def test_units_do_not_recycle_other_workers_connections(init_and_plan_context: t.Callable, mocker):
    # Units run on worker threads inside the runner's concurrent_context. Evaluator calls
    # they make open their own concurrent_context, whose exit must not close the
    # connections other units are using at that moment; only the runner's exit may.
    from sqlmesh.core.runner import execute
    from sqlmesh.core.runner.units import CreateTable

    context = _fixed_date_context(init_and_plan_context)
    runtime = Runtime.from_context(context)
    graph = _compile_run(runtime)
    unit = next(u for u in graph.units.values() if isinstance(u, CreateTable))
    evaluator = runtime.snapshot_evaluator
    recycle = mocker.spy(evaluator, "recycle")

    with evaluator.concurrent_context():
        assert execute(unit, graph, runtime).ok
        recycle.assert_not_called()
    recycle.assert_called_once()


class _RecordingRunnerConfig(RunnerConfig):
    """A runner from outside SQLMesh: records each request and hands it to LocalRunner."""

    type_: t.Literal["recording"] = Field(alias="type", default="recording")
    calls: t.ClassVar[t.List[str]] = []

    def create_runner(self, runtime: Runtime) -> Runner:
        calls = self.calls

        class _Recording(LocalRunner):
            def apply(self, plan, circuit_breaker=None):
                calls.append("apply")
                return super().apply(plan, circuit_breaker)

            def run(self, request, circuit_breaker=None):
                calls.append(f"run:{request.environment}")
                return super().run(request, circuit_breaker)

        return _Recording(runtime, max_workers=runtime.concurrent_tasks)


def _register_runner(mocker, name: str, value: str) -> t.List[str]:
    """Adds one `sqlmesh.runners` entry point; returns the groups looked up for runners since."""
    from sqlmesh.core.config import scheduler

    real = metadata.entry_points
    looked_up: t.List[str] = []

    def entry_points(*, group: str) -> t.Any:
        if group != "sqlmesh.runners":
            return real(group=group)
        looked_up.append(group)
        return [metadata.EntryPoint(name=name, value=value, group=group)]

    mocker.patch.object(scheduler.metadata, "entry_points", side_effect=entry_points)
    mocker.patch.object(scheduler, "_runner_config_types", None)
    return looked_up


def test_runner_registered_by_entry_point_applies_and_runs(
    init_and_plan_context: t.Callable, mocker
):
    from sqlmesh.core.config import Config

    entry_points = _register_runner(mocker, "recording", f"{__name__}:_RecordingRunnerConfig")
    _RecordingRunnerConfig.calls.clear()

    project_context, _ = init_and_plan_context("examples/sushi")
    # As `default_scheduler: {type: recording}` in config.yaml.
    scheduler = Config.parse_obj({"default_scheduler": {"type": "recording"}}).default_scheduler
    assert entry_points == ["sqlmesh.runners"]
    assert isinstance(scheduler, _RecordingRunnerConfig)
    config = project_context.config.copy(update={"default_scheduler": scheduler})

    context = Context(paths=project_context.path, config=config)
    for model in context.models.values():
        if model.start:
            context.upsert_model(model.name, start="2022-01-01")
    context.plan("prod", auto_apply=True, no_prompts=True, skip_backfill=True)
    assert context.run("prod", **RUN)
    assert _RecordingRunnerConfig.calls == ["apply", "run:prod"]


def test_runner_entry_point_must_be_a_runner_config(mocker):
    from sqlmesh.core.config import Config

    _register_runner(mocker, "bad", "sqlmesh.core.runner:LocalRunner")

    with pytest.raises(ConfigError, match="'bad' must be a subclass of RunnerConfig"):
        Config.parse_obj({"default_scheduler": {"type": "bad"}})
