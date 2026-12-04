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
