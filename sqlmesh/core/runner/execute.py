# SPDX-License-Identifier: Apache-2.0
"""Executes one unit of a work graph."""

from __future__ import annotations

import logging
import typing as t

from sqlmesh.core import analytics
from sqlmesh.core import events
from sqlmesh.core.environment import execute_environment_statements
from sqlmesh.core.execution_observation import action
from sqlmesh.core.macros import RuntimeStage
from sqlmesh.core.model.definition import AuditResult
from sqlmesh.core.plan.common import identify_restatement_intervals_across_snapshot_versions
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.leases import lease_key
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.runner.units import (
    AuditSnapshots,
    Batch,
    ClearRestatedIntervals,
    CreateSchemas,
    CreateTable,
    EnvironmentStatements,
    EvaluateSnapshot,
    FinalizeEnvironment,
    MarkRestatementsDirty,
    MigrateSchemas,
    PushSnapshots,
    RecordAutoRestatements,
    RecordIntervals,
    UnitResult,
    Unpause,
    UpdateEnvironmentRecord,
    UpdatePhysicalLayer,
    UpdateViews,
    WorkGraph,
    WorkUnit,
)
from sqlmesh.core.scheduler import Scheduler
from sqlmesh.core.snapshot import (
    Snapshot,
    SnapshotCreationFailedError,
    SnapshotId,
    SnapshotIdBatch,
    SnapshotIntervals,
)
from sqlmesh.core.snapshot.definition import Interval, SnapshotTableInfo, to_view_mapping
from sqlmesh.utils.concurrency import NodeExecutionFailedError
from sqlmesh.utils.date import TimeLike, now, now_timestamp, to_timestamp
from sqlmesh.utils.errors import ConflictingPlanError, PlanError

logger = logging.getLogger(__name__)


def execute(unit: WorkUnit, graph: WorkGraph, runtime: Runtime) -> UnitResult:
    """Executes one unit. Never raises for a failure of the unit itself.

    Before a run's unit does any work, it checks that the environment still has the plan
    the run was compiled against. Evaluations skip batches whose intervals are recorded.
    """
    if graph.origin.kind == "run":
        env = runtime.environment(graph.origin.environment)
        if not env or env.plan_id != graph.origin.expected_plan_id or not env.finalized_ts:
            return UnitResult(status="preempted")

    snapshot = getattr(unit, "snapshot", None)
    runtime.emit(events.UnitStarted(unit_id=unit.id, unit_kind=unit.kind, snapshot=snapshot))
    started_ts = now_timestamp()
    try:
        result = _execute(unit, graph, runtime)
    except Exception as ex:
        logger.info("Unit %s failed", unit.id, exc_info=ex)
        result = UnitResult(status="failed", error=str(ex))
        result._exception = ex
    runtime.emit(
        events.UnitFinished(
            unit_id=unit.id,
            unit_kind=unit.kind,
            snapshot=snapshot,
            status=result.status,
            error=result.error,
            duration_ms=now_timestamp() - started_ts,
        )
    )
    return result


def graph_snapshots(graph: WorkGraph, runtime: Runtime) -> t.Dict[SnapshotId, Snapshot]:
    """Every snapshot of the graph's environment.

    A plan's new snapshots come from the plan, because they may not be in state yet and
    state does not keep seed content.
    """
    if graph.origin.kind != "plan":
        return runtime.snapshots(graph.snapshot_ids)
    new = {s.snapshot_id: s for s in runtime.get_plan(graph.origin.id).new_snapshots}
    stored = runtime.snapshots([s for s in graph.snapshot_ids if s not in new])
    return {**stored, **new}


def _execute(unit: WorkUnit, graph: WorkGraph, runtime: Runtime) -> UnitResult:
    state = runtime.state_sync
    if isinstance(unit, RecordAutoRestatements):
        if unit.intervals:
            state.add_snapshots_intervals(unit.intervals)
        state.update_auto_restatements(dict(unit.next_auto_restatement_ts))
        return UnitResult(status="done")

    if isinstance(unit, RecordIntervals):
        if unit.intervals:
            state.add_snapshots_intervals(unit.intervals)
        if unit.message:
            runtime.emit(events.Log(unit_id=unit.id, level="success", message=unit.message))
        return UnitResult(status="done")

    plan = runtime.get_plan(graph.origin.id) if graph.origin.kind == "plan" else None
    snapshots = graph_snapshots(graph, runtime)
    by_name = {s.name: s for s in snapshots.values()}

    if isinstance(unit, EnvironmentStatements):
        stage = RuntimeStage.BEFORE_ALL if unit.stage == "before_all" else RuntimeStage.AFTER_ALL
        start: t.Optional[TimeLike]
        end: t.Optional[TimeLike]
        execution_time: t.Optional[TimeLike]
        if plan:
            statements = plan.environment_statements or []
            start, end, execution_time = plan.start, plan.end, plan.execution_time
        else:
            statements = state.get_environment_statements(graph.naming_info.name)
            start, end, execution_time = graph.start, graph.end, graph.execution_time
        execute_environment_statements(
            adapter=runtime.snapshot_evaluator.adapter,
            environment_statements=statements,
            runtime_stage=stage,
            environment_naming_info=graph.naming_info,
            default_catalog=runtime.default_catalog,
            snapshots=by_name,
            start=start,
            end=end,
            execution_time=execution_time,
            selected_models=graph.selected_models,
        )
        return UnitResult(status="done")

    if isinstance(unit, CreateTable):
        snapshot = snapshots[unit.snapshot]
        if not runtime.snapshot_evaluator.get_snapshots_to_create(
            _current([snapshot], graph, runtime), graph.deployability_index
        ):
            return UnitResult(status="already_done")
        runtime.snapshot_evaluator.create_snapshot(
            snapshot=snapshot,
            snapshots=by_name,
            deployability_index=graph.deployability_index,
            allow_destructive_snapshots=graph.allow_destructive_models,
            allow_additive_snapshots=graph.allow_additive_models,
        )
        return UnitResult(status="done")

    if isinstance(unit, EvaluateSnapshot):
        return _evaluate(unit, snapshots, graph, runtime)

    assert plan is not None, f"{unit.kind} units belong to plans"
    _execute_plan_unit(unit, plan, snapshots, graph, runtime)
    return UnitResult(status="done")


def _execute_plan_unit(
    unit: WorkUnit,
    plan: EvaluatablePlan,
    snapshots: t.Dict[SnapshotId, Snapshot],
    graph: WorkGraph,
    runtime: Runtime,
) -> None:
    state = runtime.state_sync
    evaluator = runtime.snapshot_evaluator

    if isinstance(unit, PushSnapshots):
        state.push_snapshots(plan.new_snapshots)
        analytics.collector.on_snapshots_created(
            new_snapshots=plan.new_snapshots, plan_id=plan.plan_id
        )
        if unit.intervals:
            state.add_snapshots_intervals(unit.intervals)

    elif isinstance(unit, CreateSchemas):
        try:
            evaluator.create_physical_schemas(
                [snapshots[s] for s in unit.snapshots], graph.deployability_index
            )
        except Exception as ex:
            raise PlanError("Plan application failed.") from ex

    elif isinstance(unit, UpdatePhysicalLayer):
        _update_physical_layer(unit, plan, snapshots, graph, runtime)

    elif isinstance(unit, AuditSnapshots):
        if not unit.snapshots:
            return
        completion_status = runtime.scheduler([snapshots[s] for s in unit.snapshots]).audit(
            plan.environment,
            plan.start,
            plan.end,
            execution_time=plan.execution_time,
            end_bounded=plan.end_bounded,
            start_override_per_model=plan.start_override_per_model,
            end_override_per_model=plan.end_override_per_model,
        )
        if completion_status.is_failure:
            raise PlanError("Plan application failed.")

    elif isinstance(unit, MarkRestatementsDirty):
        state.add_snapshots_intervals(unit.intervals)

    elif isinstance(unit, ClearRestatedIntervals):
        _clear_restated_intervals(unit, plan, snapshots, runtime)

    elif isinstance(unit, UpdateEnvironmentRecord):
        state.promote(
            plan.environment,
            no_gaps_snapshot_names=unit.no_gaps_snapshot_names,
            environment_statements=plan.environment_statements,
        )

    elif isinstance(unit, MigrateSchemas):
        try:
            evaluator.migrate(
                _current([snapshots[s] for s in unit.snapshots], graph, runtime),
                snapshots,
                allow_destructive_snapshots=graph.allow_destructive_models,
                allow_additive_snapshots=graph.allow_additive_models,
                deployability_index=graph.deployability_index,
            )
        except NodeExecutionFailedError as ex:
            raise PlanError(str(ex.__cause__) if ex.__cause__ else str(ex))

    elif isinstance(unit, Unpause):
        state.unpause_snapshots(set(unit.snapshots), plan.end)

    elif isinstance(unit, UpdateViews):
        _update_views(unit, plan, snapshots, graph, runtime)

    elif isinstance(unit, FinalizeEnvironment):
        state.finalize(plan.environment)

    else:
        raise PlanError(f"Unexpected unit kind: {unit.kind}")


def _update_physical_layer(
    unit: UpdatePhysicalLayer,
    plan: EvaluatablePlan,
    snapshots: t.Dict[SnapshotId, Snapshot],
    graph: WorkGraph,
    runtime: Runtime,
) -> None:
    skip_message = "" if plan.restatements else "\nSKIP: No physical layer updates to perform"
    skipped = events.Log(unit_id=unit.id, level="success", message=skip_message)
    if not unit.snapshots:
        runtime.emit(skipped)
        return

    completion_status = None
    progress_stopped = False
    try:
        completion_status = runtime.snapshot_evaluator.create(
            _current([snapshots[s] for s in unit.snapshots], graph, runtime),
            snapshots,
            allow_destructive_snapshots=graph.allow_destructive_models,
            allow_additive_snapshots=graph.allow_additive_models,
            deployability_index=graph.deployability_index,
            on_start=lambda x: runtime.emit(
                events.CreationStarted(
                    unit_id=unit.id,
                    snapshots=[s.table_info for s in x],
                    environment_naming_info=plan.environment.naming_info,
                    default_catalog=runtime.default_catalog,
                )
            ),
            on_complete=lambda s: runtime.emit(
                events.TableCreated(unit_id=unit.id, snapshot=s.table_info)
            ),
        )
        if completion_status.is_nothing_to_do:
            runtime.emit(skipped)
            return
    except SnapshotCreationFailedError as ex:
        runtime.emit(events.CreationFinished(unit_id=unit.id, success=False))
        progress_stopped = True
        for error in ex.errors:
            logger.info(str(error), exc_info=error)
        runtime.emit(
            events.ModelsSkipped(unit_id=unit.id, names=sorted({s.name for s in ex.skipped}))
        )
        runtime.emit(
            events.ModelsFailed(
                unit_id=unit.id, failures=[events.node_failure(e.node, e) for e in ex.errors]
            )
        )
        raise PlanError("Plan application failed.")
    finally:
        if not progress_stopped:
            runtime.emit(
                events.CreationFinished(
                    unit_id=unit.id,
                    success=completion_status is not None and completion_status.is_success,
                )
            )


def _clear_restated_intervals(
    unit: ClearRestatedIntervals,
    plan: EvaluatablePlan,
    snapshots: t.Dict[SnapshotId, Snapshot],
    runtime: Runtime,
) -> None:
    """Clears intervals restated in prod from every other environment's snapshots.

    Reads state as it is now rather than when the plan was compiled, so environments
    created while the restatement ran also have their intervals cleared. Models that got a
    new version in this environment while they were being restated keep their intervals,
    and the plan fails so the user can decide whether to restate again.
    """
    state = runtime.state_sync
    intervals_to_clear = identify_restatement_intervals_across_snapshot_versions(
        state_reader=state,
        prod_restatements=plan.restatements,
        disable_restatement_models=plan.disabled_restatement_models,
        loaded_snapshots=snapshots,
        current_ts=to_timestamp(plan.execution_time or now()),
    )
    if not intervals_to_clear:
        return

    by_name = {s.name: s for s in snapshots.values()}
    deployed_during_restatement: t.Dict[str, t.Tuple[SnapshotTableInfo, SnapshotTableInfo]] = {}
    if deployed_env := state.get_environment(plan.environment.name):
        promoted_by_name = {s.name: s for s in deployed_env.snapshots}
        for name in plan.restatements:
            restated = by_name[name].table_info
            current = promoted_by_name.get(name)
            if current and current.version != restated.version:
                deployed_during_restatement[name] = (restated, current.table_info)

    filtered = [
        (s.snapshot, s.interval)
        for s in intervals_to_clear.values()
        if s.snapshot.name not in deployed_during_restatement
    ]
    if filtered:
        state.remove_intervals(snapshot_intervals=filtered, remove_shared_versions=plan.is_prod)

    if deployed_env and deployed_during_restatement:
        runtime.emit(
            events.ModelsUpdatedDuringRestatement(
                unit_id=unit.id,
                snapshots=list(deployed_during_restatement.values()),
                environment_naming_info=plan.environment.naming_info,
                default_catalog=runtime.default_catalog,
            )
        )
        raise ConflictingPlanError(
            f"Another plan ({deployed_env.summary.plan_id}) deployed new versions of {len(deployed_during_restatement)} models in the target environment '{plan.environment.name}' while they were being restated by this plan.\n"
            "Please re-apply your plan if these new versions should be restated."
        )


def _update_views(
    unit: UpdateViews,
    plan: EvaluatablePlan,
    snapshots: t.Dict[SnapshotId, Snapshot],
    graph: WorkGraph,
    runtime: Runtime,
) -> None:
    evaluator = runtime.snapshot_evaluator
    # Demoted snapshots may belong to the previous environment record only.
    all_snapshots = {
        **runtime.snapshots(
            [s.snapshot_id for s in unit.demoted if s.snapshot_id not in snapshots]
        ),
        **snapshots,
    }

    def table_mapping(naming_info: t.Any) -> t.Dict[str, str]:
        return to_view_mapping(
            all_snapshots.values(),
            naming_info,
            default_catalog=runtime.default_catalog,
            dialect=evaluator.adapter.dialect,
        )

    naming_info = plan.environment.naming_info
    runtime.emit(
        events.PromotionStarted(
            unit_id=unit.id,
            snapshots=unit.promoted + unit.demoted,
            environment_naming_info=naming_info,
            default_catalog=runtime.default_catalog,
        )
    )
    completed = False
    try:
        evaluator.promote(
            [all_snapshots[s.snapshot_id] for s in unit.promoted],
            start=plan.start,
            end=plan.end,
            execution_time=plan.execution_time or now(),
            snapshots=all_snapshots,
            table_mapping=table_mapping(naming_info),
            environment_naming_info=naming_info,
            deployability_index=graph.deployability_index,
            on_complete=lambda s: runtime.emit(
                events.ViewUpdated(unit_id=unit.id, snapshot=s.table_info, promoted=True)
            ),
        )
        if unit.demoted_naming_info:
            evaluator.demote(
                [all_snapshots[s.snapshot_id] for s in unit.demoted],
                unit.demoted_naming_info,
                table_mapping=table_mapping(unit.demoted_naming_info),
                deployability_index=graph.deployability_index,
                on_complete=lambda s: runtime.emit(
                    events.ViewUpdated(unit_id=unit.id, snapshot=s.table_info, promoted=False)
                ),
            )
        completed = True
    finally:
        runtime.emit(events.PromotionFinished(unit_id=unit.id, success=completed))


def _evaluate(
    unit: EvaluateSnapshot,
    snapshots: t.Dict[SnapshotId, Snapshot],
    graph: WorkGraph,
    runtime: Runtime,
) -> UnitResult:
    snapshot = snapshots[unit.snapshot]
    scheduler = runtime.scheduler(snapshots.values())
    is_deployable = graph.deployability_index.is_deployable(snapshot)
    key = lease_key(snapshot, is_deployable)
    current = _evaluation_view(snapshot, graph, runtime)
    ran = False
    holder = graph.origin.id
    for batch in unit.batches:
        if _is_recorded(current, batch.interval, graph):
            # Drop a claim left by an earlier attempt, now that another holder filled it.
            runtime.leases.release(key, batch.interval, holder)
            continue
        if not runtime.leases.acquire(
            key,
            batch.interval,
            holder,
            priority=_is_refill(current, batch.interval, graph),
            ttl_s=runtime.lease_ttl_s,
        ):
            return UnitResult(status="held_elsewhere")
        recorded = False
        try:
            # Another holder may have recorded the interval before this lease was granted.
            current = _evaluation_view(snapshot, graph, runtime)
            if _is_recorded(current, batch.interval, graph):
                continue
            _run_batch(scheduler, snapshot, current, unit, batch, graph, runtime)
            # Recording the interval and ending the lease are one write, so no other holder
            # sees the interval free before it is recorded. A dirty marker added while the
            # batch ran is written again, because the batch may have read older data.
            runtime.leases.record_and_release(
                key,
                batch.interval,
                holder,
                _filled(snapshot, batch.interval, is_deployable),
                runtime.state_sync,
            )
            recorded = True
            ran = True
        finally:
            if not recorded:
                runtime.leases.release(key, batch.interval, holder)
    return UnitResult(status="done" if ran else "already_done")


def _filled(snapshot: Snapshot, interval: Interval, is_deployable: bool) -> SnapshotIntervals:
    """What recording `interval` as filled writes, as `StateSync.add_interval` would."""
    start, end = snapshot.inclusive_exclusive(*interval, strict=False, expand=False)
    filled = [(start, end)]
    return SnapshotIntervals(
        name=snapshot.name,
        identifier=snapshot.identifier,
        version=snapshot.version,
        dev_version=snapshot.dev_version,
        intervals=filled if is_deployable else [],
        dev_intervals=[] if is_deployable else filled,
        last_altered_ts=now_timestamp() if is_deployable else None,
        dev_last_altered_ts=None if is_deployable else now_timestamp(),
    )


def _run_batch(
    scheduler: Scheduler,
    snapshot: Snapshot,
    current: Snapshot,
    unit: EvaluateSnapshot,
    batch: Batch,
    graph: WorkGraph,
    runtime: Runtime,
) -> None:
    runtime.emit(events.BatchStarted(unit_id=unit.id, snapshot=snapshot.snapshot_id))
    started_ts = now_timestamp()
    audit_results: t.List[AuditResult] = []
    duration_ms: t.Optional[int] = None
    try:
        with action(
            "model",
            "evaluate",
            snapshot=snapshot,
            interval=batch.interval,
            batch_index=batch.index,
            execution_time=graph.execution_time,
            audit_only=False,
        ):
            audit_results = _evaluate_batch(scheduler, current, unit, batch, graph)
        duration_ms = now_timestamp() - started_ts
    finally:
        failed_audits = sum(1 for r in audit_results if r.count)
        stats = runtime.snapshot_evaluator.execution_tracker.get_execution_stats(
            SnapshotIdBatch(snapshot_id=snapshot.snapshot_id, batch_id=batch.index)
        )
        runtime.emit(
            events.BatchFinished(
                unit_id=unit.id,
                snapshot=snapshot.snapshot_id,
                interval=batch.interval,
                batch_index=batch.index,
                duration_ms=duration_ms,
                audits_passed=len(audit_results) - failed_audits,
                audits_failed=failed_audits,
                stats=events.ExecutionStats(
                    rows_processed=stats.total_rows_processed,
                    bytes_processed=stats.total_bytes_processed,
                    query_ids=stats.query_ids,
                )
                if stats
                else None,
                auto_restatement_triggers=unit.auto_restatement_triggers or None,
            )
        )


def _evaluate_batch(
    scheduler: Scheduler,
    snapshot: Snapshot,
    unit: EvaluateSnapshot,
    batch: Batch,
    graph: WorkGraph,
) -> t.List[AuditResult]:
    start, end = batch.interval
    return scheduler.evaluate(
        snapshot=snapshot,
        environment_naming_info=graph.naming_info,
        start=start,
        end=end,
        execution_time=graph.execution_time,
        deployability_index=graph.deployability_index,
        batch_index=batch.index,
        allow_destructive_snapshots=graph.allow_destructive_models,
        allow_additive_snapshots=graph.allow_additive_models,
        # Later batches run after the first one created the table.
        target_table_exists=True if batch.index > 0 else unit.table_exists,
        selected_models=graph.selected_models,
        record_interval=False,
    )


def _current(snapshots: t.List[Snapshot], graph: WorkGraph, runtime: Runtime) -> t.List[Snapshot]:
    """Copies with the intervals recorded in state, minus those the graph evaluates again.

    A plan treats restated intervals, and every interval of a snapshot it rebuilds, as
    missing even though state records them.
    """
    current = runtime.current_intervals(snapshots)
    rebuilt = set(graph.rebuilt_snapshots)
    for snapshot in current:
        if snapshot.snapshot_id in rebuilt:
            snapshot.intervals = []
        for snapshot_id, interval in graph.restated_intervals:
            if snapshot_id == snapshot.snapshot_id:
                snapshot.remove_interval(interval)
    return current


def _evaluation_view(snapshot: Snapshot, graph: WorkGraph, runtime: Runtime) -> Snapshot:
    current = _current([snapshot], graph, runtime)[0]
    # Dirty intervals stay recorded next to their markers and count as missing.
    current.apply_pending_restatement_intervals()
    return current


def _is_refill(snapshot: Snapshot, interval: Interval, graph: WorkGraph) -> bool:
    """Whether evaluating the interval replaces data that was recorded before.

    True for dirty intervals, restatements and rebuilds. These take priority leases.
    """
    if snapshot.snapshot_id in graph.rebuilt_snapshots:
        return True
    dirty = list(snapshot.pending_restatement_intervals) + [
        i for s_id, i in graph.restated_intervals if s_id == snapshot.snapshot_id
    ]
    start, end = interval
    return any(s < end and start < e for s, e in dirty)


def _is_recorded(snapshot: Snapshot, interval: Interval, graph: WorkGraph) -> bool:
    recorded: t.List[Interval] = (
        snapshot.intervals
        if graph.deployability_index.is_deployable(snapshot)
        else snapshot.dev_intervals
    )
    start, end = interval
    return any(s <= start and end <= e for s, e in recorded)
