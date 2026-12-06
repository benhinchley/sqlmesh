import json

import pytest

from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.service.checks import PlanConflictError, PlanIntegrityError, check_plan


def _round_trip(plan: EvaluatablePlan) -> dict:
    return json.loads(plan.json())


def _find(payload: dict, suffix: str) -> dict:
    return next(s for s in payload["new_snapshots"] if s["name"].endswith(f'"{suffix}"'))


def test_check_plan_accepts_round_tripped_plans(init_and_plan_context):
    context, plan = init_and_plan_context("examples/sushi")
    check_plan(EvaluatablePlan.parse_obj(_round_trip(plan.to_evaluatable())), context.state_sync)
    context.apply(plan)

    context.upsert_model("sushi.customers", owner="someone_else")
    dev = context.plan("dev", no_prompts=True, skip_tests=True).to_evaluatable()
    assert dev.new_snapshots
    check_plan(EvaluatablePlan.parse_obj(_round_trip(dev)), context.state_sync)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda p: _find(p, "customers")["node"]["query"].update(
            sql=_find(p, "customers")["node"]["query"]["sql"].replace(
                "SELECT", "SELECT 1 AS tampered,", 1
            )
        ),
        lambda p: _find(p, "items")["node"]["python_env"]["execute"].update(
            payload=_find(p, "items")["node"]["python_env"]["execute"]["payload"].replace(
                "    return", "    x = 1\n    return", 1
            )
        ),
        lambda p: _find(p, "latest_order")["node"].update(owner="mallory"),
    ],
    ids=["sql_query", "python_env", "metadata"],
)
def test_check_plan_rejects_tampered_definitions(init_and_plan_context, tamper):
    context, plan = init_and_plan_context("examples/sushi")
    payload = _round_trip(plan.to_evaluatable())
    tamper(payload)
    with pytest.raises(PlanIntegrityError):
        check_plan(EvaluatablePlan.parse_obj(payload), context.state_sync)


def test_check_plan_rejects_stale_base(init_and_plan_context):
    context, plan = init_and_plan_context("examples/sushi")
    context.apply(plan)
    context.upsert_model("sushi.customers", owner="a")
    first = context.plan("dev", no_prompts=True, skip_tests=True)
    context.upsert_model("sushi.customers", owner="b")
    second = context.plan("dev", no_prompts=True, skip_tests=True)
    context.apply(second)

    with pytest.raises(PlanConflictError):
        check_plan(first.to_evaluatable(), context.state_sync)


def _service(context, **kwargs):
    from sqlmesh.core.runner import LocalRunner, Runtime
    from sqlmesh.core.service.service import Service

    return Service(Runtime.from_context(context), lambda runtime: LocalRunner(runtime), **kwargs)


def test_plan_job_records_each_unit_with_execution_stats(init_and_plan_context, mocker):
    from sqlmesh.core.snapshot.execution_tracker import QueryExecutionStats

    context, plan = init_and_plan_context("examples/sushi")
    # DuckDB does not report rows or query IDs, so stand in for a warehouse that does.
    mocker.patch(
        "sqlmesh.core.snapshot.execution_tracker.QueryExecutionTracker.get_execution_stats",
        side_effect=lambda batch: QueryExecutionStats(
            snapshot_id_batch=batch,
            total_rows_processed=7,
            total_bytes_processed=70,
            query_ids=[f"q-{batch.snapshot_id.name}-{batch.batch_id}"],
        ),
    )
    job = _service(context).submit_plan(plan.to_evaluatable())

    assert job.info.status == "succeeded"
    evaluated = [u for u in job.units.values() if u.unit_kind == "evaluate_snapshot"]
    assert evaluated and all(u.status == "done" and u.batches for u in evaluated)
    orders = next(u for u in evaluated if u.snapshot and u.snapshot.name.endswith('"orders"'))
    batch = orders.batches[0]
    assert (batch.rows_processed, batch.bytes_processed) == (7, 70)
    assert batch.query_ids == [f"q-{orders.snapshot.name}-0"]
    assert batch.duration_ms is not None and orders.duration_ms is not None
    assert {u.unit_kind for u in job.units.values()} >= {"push_snapshots", "finalize_environment"}
    env = context.state_sync.get_environment("prod")
    assert env and env.plan_id == plan.plan_id and env.finalized_ts


def test_tracker_collects_query_ids_reported_by_the_adapter():
    from sqlmesh.core.snapshot import SnapshotId, SnapshotIdBatch
    from sqlmesh.core.snapshot.execution_tracker import QueryExecutionTracker

    tracker = QueryExecutionTracker()
    batch = SnapshotIdBatch(snapshot_id=SnapshotId(name="a", identifier="1"), batch_id=0)
    with tracker.track_execution(batch):
        tracker.record_execution("insert 1", 3, None, query_id="01a")
        tracker.record_execution("insert 2", 4, None, query_id="01b")
    stats = tracker.get_execution_stats(batch)
    assert stats and stats.total_rows_processed == 7 and stats.query_ids == ["01a", "01b"]


def test_unauthorized_plan_creates_no_job(init_and_plan_context):
    from sqlmesh.core.service.auth import AuthError, PolicyAuthorizer, PolicyRule

    context, plan = init_and_plan_context("examples/sushi")
    authorizer = PolicyAuthorizer(
        {"ci": "ci-token", "dev": "dev-token"},
        [
            PolicyRule(environments=["prod"], allow=["ci"]),
            PolicyRule(environments=["pr_*"], allow=["ci", "dev"]),
        ],
    )
    service = _service(context, authorizer=authorizer)

    dev = authorizer.authenticate("dev-token")
    with pytest.raises(AuthError):
        service.submit_plan(plan.to_evaluatable(), identity=dev)
    with pytest.raises(AuthError) as unauthenticated:
        authorizer.authenticate("wrong")
    assert unauthenticated.value.unauthenticated
    assert not service.jobs
    assert context.state_sync.get_environment("prod") is None

    ci = authorizer.authenticate("ci-token")
    assert service.submit_plan(plan.to_evaluatable(), identity=ci).info.status == "succeeded"


def test_failed_job_keeps_the_error_in_background(init_and_plan_context, mocker):
    context, plan = init_and_plan_context("examples/sushi")
    mocker.patch(
        "sqlmesh.core.snapshot.evaluator.SnapshotEvaluator.evaluate",
        side_effect=RuntimeError("warehouse said no"),
    )
    service = _service(context, background=True)
    job = service.submit_plan(plan.to_evaluatable())
    service.close()

    assert job.info.status == "failed"
    assert job.info.error_type == "PlanError"
    assert "warehouse said no" in (job.info.error or "")
    failed = [u for u in job.units.values() if u.status == "failed"]
    assert failed and "warehouse said no" in (failed[0].error or "")
