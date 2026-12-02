# SPDX-License-Identifier: Apache-2.0
"""Turns a run request into a work graph without executing anything.

Compiling writes nothing to state. Auto-restatement is computed in memory and recorded
by a `RecordAutoRestatements` unit at the root of the graph.

Prototype limitation: signal checks still run here (through `Scheduler.batch_intervals`).
"""

from __future__ import annotations

import typing as t

from sqlmesh.core import constants as c
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.runner.units import (
    Batch,
    CreateTable,
    EnvironmentStatements,
    EvaluateSnapshot,
    Origin,
    RecordAutoRestatements,
    WorkGraph,
)
from sqlmesh.core.scheduler import CreateNode, DummyNode, EvaluateNode, SchedulingUnit
from sqlmesh.core.snapshot import (
    DeployabilityIndex,
    SnapshotId,
    apply_auto_restatements,
    snapshots_to_dag,
)
from sqlmesh.utils import random_id
from sqlmesh.utils.dag import DAG
from sqlmesh.utils.date import TimeLike, now_timestamp, to_timestamp, validate_date_range
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.pydantic import PydanticModel


class RunRequest(PydanticModel):
    environment: str
    start: t.Optional[TimeLike] = None
    end: t.Optional[TimeLike] = None
    execution_time: t.Optional[TimeLike] = None
    ignore_cron: bool = False
    selected_snapshots: t.Optional[t.Set[str]] = None
    """Resolved snapshot names, not selection expressions."""
    run_environment_statements: bool = True


def compile_run(request: RunRequest, runtime: Runtime, run_id: t.Optional[str] = None) -> WorkGraph:
    validate_date_range(request.start, request.end)
    env = runtime.state_sync.get_environment(request.environment)
    if not env:
        raise SQLMeshError(f"Environment '{request.environment}' was not found.")

    execution_time = to_timestamp(request.execution_time or now_timestamp())
    is_prod = env.naming_info.name == c.PROD
    scheduler = runtime.scheduler(runtime.state_sync.get_snapshots(env.snapshots).values())
    snapshots = scheduler.snapshots

    deployability_index = (
        DeployabilityIndex.all_deployable()
        if is_prod
        else DeployabilityIndex.create(snapshots.values(), start=request.start)
    )
    runtime.state_sync.refresh_snapshot_intervals(snapshots.values())

    graph = WorkGraph(
        origin=Origin(id=run_id or random_id(), environment=env.name, expected_plan_id=env.plan_id),
        naming_info=env.naming_info,
        deployability_index=deployability_index,
        snapshot_ids=list(snapshots),
        start=to_timestamp(request.start) if request.start else None,
        end=to_timestamp(request.end) if request.end else None,
        execution_time=execution_time,
    )

    root_ids: t.List[str] = []
    triggers: t.Dict[SnapshotId, t.List[SnapshotId]] = {}
    if is_prod:
        # Same in-memory computation as Scheduler._run_or_audit; the state write moves into a unit.
        auto_restated, triggers = apply_auto_restatements(snapshots, execution_time)
        unit = RecordAutoRestatements(
            id="record_auto_restatements",
            intervals=auto_restated,
            next_auto_restatement_ts=[
                (s.name_version, s.next_auto_restatement_ts) for s in snapshots.values()
            ],
        )
        graph.units[unit.id] = unit
        graph.upstream[unit.id] = []
        root_ids.append(unit.id)

    merged_intervals = scheduler.merged_missing_intervals(
        request.start,
        request.end,
        execution_time,
        deployability_index=deployability_index,
        ignore_cron=request.ignore_cron,
        selected_snapshots=request.selected_snapshots,
    )
    if not merged_intervals:
        return graph

    graph.selected_models = {s.node.dbt_unique_id for s in merged_intervals if s.node.dbt_unique_id}

    snapshot_dag = snapshots_to_dag(snapshots.values()).subdag(
        *{s.snapshot_id for s in merged_intervals}
    )
    batched_intervals = scheduler.batch_intervals(
        merged_intervals, deployability_index, env.naming_info, dag=snapshot_dag
    )
    # Whether a table exists is checked when units run, after before_all statements, so
    # compiling reads no warehouse metadata. Every candidate may need a table.
    to_create = {
        s.snapshot_id
        for s in merged_intervals
        if (not deployability_index.is_representative(s) or s in batched_intervals)
        and s.is_model
        and not s.is_symbolic
    }
    node_dag = scheduler._dag(
        batched_intervals, snapshot_dag=snapshot_dag, snapshots_to_create=to_create
    )

    by_name = {s.name: s.snapshot_id for s in snapshots.values()}
    _add_scheduling_nodes(graph, node_dag, by_name, to_create, root_ids, triggers)

    if request.run_environment_statements:
        before = EnvironmentStatements(id="before_all", stage="before_all")
        for unit_id, parents in graph.upstream.items():
            if unit_id not in root_ids and not parents:
                parents.append(before.id)
        graph.units[before.id] = before
        graph.upstream = {before.id: [], **graph.upstream}
        graph.finalizers.append(EnvironmentStatements(id="after_all", stage="after_all"))

    return graph


def _unit_id(node: SchedulingUnit, snapshot_id: SnapshotId) -> str:
    if isinstance(node, EvaluateNode):
        return f"evaluate:{snapshot_id.name}:{snapshot_id.identifier}:{node.batch_index}"
    return f"create:{snapshot_id.name}:{snapshot_id.identifier}"


def _add_scheduling_nodes(
    graph: WorkGraph,
    node_dag: DAG[SchedulingUnit],
    by_name: t.Dict[str, SnapshotId],
    to_create: t.Set[SnapshotId],
    root_ids: t.List[str],
    triggers: t.Dict[SnapshotId, t.List[SnapshotId]],
) -> None:
    """Converts the scheduler's node DAG into units, folding away its dummy nodes."""
    upstream = node_dag.graph
    resolved: t.Dict[SchedulingUnit, t.Set[str]] = {}

    def unit_ids(node: SchedulingUnit) -> t.Set[str]:
        # A DummyNode only stands for "all batches of this snapshot", so it is replaced by
        # the units it depends on.
        if not isinstance(node, DummyNode):
            return {_unit_id(node, by_name[node.snapshot_name])}
        if node not in resolved:
            resolved[node] = set().union(*(unit_ids(p) for p in upstream[node]))
        return resolved[node]

    for node in node_dag.sorted:
        if isinstance(node, DummyNode):
            continue
        snapshot_id = by_name[node.snapshot_name]
        unit_id = _unit_id(node, snapshot_id)
        if isinstance(node, EvaluateNode):
            graph.units[unit_id] = EvaluateSnapshot(
                id=unit_id,
                snapshot=snapshot_id,
                batches=[Batch(interval=node.interval, index=node.batch_index)],
                # True when a CreateTable unit runs first; None lets the evaluator check.
                table_exists=None if snapshot_id in to_create else True,
                auto_restatement_triggers=triggers.get(snapshot_id, []),
            )
        elif isinstance(node, CreateNode):
            graph.units[unit_id] = CreateTable(id=unit_id, snapshot=snapshot_id)
        parents = set().union(*(unit_ids(p) for p in upstream[node])) if upstream[node] else set()
        # Interval removals from auto-restatement must be recorded before anything runs.
        graph.upstream[unit_id] = sorted(parents | set(root_ids))
