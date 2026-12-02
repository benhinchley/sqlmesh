# SPDX-License-Identifier: Apache-2.0
"""Executes one unit of a work graph."""

from __future__ import annotations

import logging
import typing as t

from sqlmesh.core.environment import execute_environment_statements
from sqlmesh.core.macros import RuntimeStage
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.runner.units import (
    CreateTable,
    EnvironmentStatements,
    EvaluateSnapshot,
    RecordAutoRestatements,
    UnitResult,
    WorkGraph,
    WorkUnit,
)
from sqlmesh.core.snapshot import Snapshot
from sqlmesh.core.snapshot.definition import Interval

logger = logging.getLogger(__name__)


def execute(unit: WorkUnit, graph: WorkGraph, runtime: Runtime) -> UnitResult:
    """Executes one unit. Never raises for a failure of the unit itself.

    Before doing any work, it checks that the environment still has the plan the graph
    was compiled against, and skips batches whose intervals are already recorded.
    """
    env = runtime.environment(graph.origin.environment)
    if not env or env.plan_id != graph.origin.expected_plan_id or not env.finalized_ts:
        return UnitResult(status="preempted")

    try:
        return _execute(unit, graph, runtime)
    except Exception as ex:
        logger.info("Unit %s failed", unit.id, exc_info=ex)
        return UnitResult(status="failed", error=str(ex))


def _execute(unit: WorkUnit, graph: WorkGraph, runtime: Runtime) -> UnitResult:
    if isinstance(unit, RecordAutoRestatements):
        if unit.intervals:
            runtime.state_sync.add_snapshots_intervals(unit.intervals)
        runtime.state_sync.update_auto_restatements(dict(unit.next_auto_restatement_ts))
        return UnitResult(status="done")

    snapshots = runtime.snapshots(graph.snapshot_ids)
    by_name = {s.name: s for s in snapshots.values()}

    if isinstance(unit, EnvironmentStatements):
        execute_environment_statements(
            adapter=runtime.snapshot_evaluator.adapter,
            environment_statements=runtime.state_sync.get_environment_statements(
                graph.naming_info.name
            ),
            runtime_stage=RuntimeStage.BEFORE_ALL
            if unit.stage == "before_all"
            else RuntimeStage.AFTER_ALL,
            environment_naming_info=graph.naming_info,
            default_catalog=runtime.default_catalog,
            snapshots=by_name,
            start=graph.start,
            end=graph.end,
            execution_time=graph.execution_time,
            selected_models=graph.selected_models,
        )
        return UnitResult(status="done")

    snapshot = snapshots[unit.snapshot]

    if isinstance(unit, CreateTable):
        runtime.snapshot_evaluator.create_snapshot(
            snapshot=snapshot,
            snapshots=by_name,
            deployability_index=graph.deployability_index,
            allow_destructive_snapshots=set(),
            allow_additive_snapshots=set(),
        )
        return UnitResult(status="done")

    assert isinstance(unit, EvaluateSnapshot)
    scheduler = runtime.scheduler(snapshots.values())
    current = runtime.with_current_intervals(snapshot)
    ran = False
    for batch in unit.batches:
        if _is_recorded(current, batch.interval, graph):
            continue
        start, end = batch.interval
        scheduler.evaluate(
            snapshot=snapshot,
            environment_naming_info=graph.naming_info,
            start=start,
            end=end,
            execution_time=graph.execution_time,
            deployability_index=graph.deployability_index,
            batch_index=batch.index,
            # Later batches run after the first one created the table.
            target_table_exists=unit.table_exists or batch.index > 0,
            selected_models=graph.selected_models,
        )
        ran = True
    return UnitResult(status="done" if ran else "already_done")


def _is_recorded(snapshot: Snapshot, interval: Interval, graph: WorkGraph) -> bool:
    # Pending restatements are stored next to filled intervals and still count as missing.
    snapshot.apply_pending_restatement_intervals()
    recorded: t.List[Interval] = (
        snapshot.intervals
        if graph.deployability_index.is_deployable(snapshot)
        else snapshot.dev_intervals
    )
    start, end = interval
    return any(s <= start and end <= e for s, e in recorded)
