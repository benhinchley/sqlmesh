# SPDX-License-Identifier: Apache-2.0
"""Turns a run request or a plan into a work graph without executing anything.

Compiling only reads state, through a `StateReader`, and writes nothing to it.
Auto-restatement is computed in memory and recorded by a `RecordAutoRestatements` unit at
the root of the graph.

Prototype limitation: signal checks still run here (through `Scheduler.batch_intervals`),
so compiling also takes the `SignalChecks` they need until they become units.
"""

from __future__ import annotations

import typing as t
from dataclasses import dataclass

from sqlmesh.core import constants as c
from sqlmesh.core.console import Console
from sqlmesh.core.plan import stages
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.plan.stages import PlanStagesBuilder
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
    Origin,
    Phase,
    PushSnapshots,
    RecordAutoRestatements,
    RecordIntervals,
    Unpause,
    UpdateEnvironmentRecord,
    UpdatePhysicalLayer,
    UpdateViews,
    WorkGraph,
    WorkUnit,
)
from sqlmesh.core.scheduler import (
    CreateNode,
    DummyNode,
    EvaluateNode,
    Scheduler,
    SchedulingUnit,
    SnapshotToIntervals,
)
from sqlmesh.core.snapshot.definition import Interval, SnapshotTableInfo
from sqlmesh.core.snapshot import (
    DeployabilityIndex,
    Snapshot,
    SnapshotId,
    SnapshotEvaluator,
    SnapshotIntervals,
    apply_auto_restatements,
    snapshots_to_dag,
)
from sqlmesh.core.state_sync import StateReader, StateSync
from sqlmesh.utils import random_id, to_snake_case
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


@dataclass(frozen=True)
class SignalChecks:
    """What compiling needs to check signals, which run queries in the warehouse.

    Prototype: goes away once signal checks are units of their own.
    """

    snapshot_evaluator: SnapshotEvaluator
    default_catalog: t.Optional[str]
    console: Console

    def scheduler(self, snapshots: t.Iterable[Snapshot], state: StateReader) -> Scheduler:
        # Compiling only calls the scheduler's methods that compute intervals and batches,
        # which read nothing from state, so a reader stands in for the state sync.
        return Scheduler(
            snapshots,
            self.snapshot_evaluator,
            t.cast(StateSync, state),
            default_catalog=self.default_catalog,
            console=self.console,
        )


def compile_run(
    request: RunRequest,
    state: StateReader,
    *,
    signals: SignalChecks,
    run_id: t.Optional[str] = None,
) -> WorkGraph:
    validate_date_range(request.start, request.end)
    env = state.get_environment(request.environment)
    if not env:
        raise SQLMeshError(f"Environment '{request.environment}' was not found.")

    execution_time = to_timestamp(request.execution_time or now_timestamp())
    is_prod = env.naming_info.name == c.PROD
    scheduler = signals.scheduler(state.get_snapshots(env.snapshots).values(), state)
    snapshots = scheduler.snapshots

    deployability_index = (
        DeployabilityIndex.all_deployable()
        if is_prod
        else DeployabilityIndex.create(snapshots.values(), start=request.start)
    )
    state.refresh_snapshot_intervals(snapshots.values())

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
    _add_backfill(
        graph,
        scheduler,
        merged_intervals,
        candidates=list(merged_intervals),
        root_ids=root_ids,
        triggers=triggers,
    )

    if request.run_environment_statements:
        before = EnvironmentStatements(id="before_all", stage="before_all")
        for unit_id, parents in graph.upstream.items():
            if unit_id not in root_ids and not parents:
                parents.append(before.id)
        graph.units[before.id] = before
        graph.upstream = {before.id: [], **graph.upstream}
        graph.finalizers.append(EnvironmentStatements(id="after_all", stage="after_all"))

    return graph


def _add_backfill(
    graph: WorkGraph,
    scheduler: Scheduler,
    merged_intervals: SnapshotToIntervals,
    candidates: t.List[Snapshot],
    root_ids: t.List[str],
    triggers: t.Optional[t.Dict[SnapshotId, t.List[SnapshotId]]] = None,
    is_restatement: bool = False,
    create_new: t.Optional[t.Set[SnapshotId]] = None,
) -> None:
    """Adds CreateTable and EvaluateSnapshot units for the given missing intervals.

    Shared by runs and plans. `candidates` are the snapshots whose DAG is evaluated; every
    unit added waits for the units in `root_ids`. Every model in that DAG listed in
    `create_new` gets a CreateTable, even one with nothing to fill: a plan's views and its
    children's creates read those tables, and a new model whose start is after the plan's end
    has no intervals. A CreateTable whose table exists does nothing.
    """
    snapshot_dag = snapshots_to_dag(scheduler.snapshots.values()).subdag(
        *{s.snapshot_id for s in candidates}
    )
    batched_intervals = scheduler.batch_intervals(
        merged_intervals,
        graph.deployability_index,
        graph.naming_info,
        dag=snapshot_dag,
        is_restatement=is_restatement,
    )
    # Whether a table exists is checked when units run, after before_all statements, so
    # compiling reads no warehouse metadata. Every candidate may need a table.
    to_create = {
        s.snapshot_id
        for s in (scheduler.snapshots[s_id] for s_id in snapshot_dag)
        if (
            # An earlier backfill stage of the same plan may already create it.
            (
                s.snapshot_id in (create_new or ())
                and f"create:{s.name}:{s.identifier}" not in graph.units
            )
            or (
                s in candidates
                and (not graph.deployability_index.is_representative(s) or s in batched_intervals)
            )
        )
        and s.is_model
        and not s.is_symbolic
    }
    node_dag = scheduler._dag(
        batched_intervals, snapshot_dag=snapshot_dag, snapshots_to_create=to_create
    )
    by_name = {s.name: s.snapshot_id for s in scheduler.snapshots.values()}
    _add_scheduling_nodes(graph, node_dag, by_name, to_create, root_ids, triggers or {})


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


def compile_plan(
    plan: EvaluatablePlan,
    state: StateReader,
    *,
    default_catalog: t.Optional[str],
    signals: SignalChecks,
) -> WorkGraph:
    """Turns a plan into a work graph with one phase per plan stage.

    Backfill stages become the same CreateTable / EvaluateSnapshot units a run uses. Every
    other stage becomes one unit that reads the plan from state through `get_plan`, so the
    plan must be stored with `put_plan` before its units execute.
    """
    builder = PlanStagesBuilder(state, default_catalog)
    plan_stages = builder.build(plan)
    snapshot_ids = [s.snapshot_id for s in plan.environment.snapshots]
    by_name = {s.name: s for s in plan.environment.snapshots}

    graph = WorkGraph(
        origin=Origin(kind="plan", id=plan.plan_id, environment=plan.environment.name),
        naming_info=plan.environment.naming_info,
        deployability_index=builder.deployability_index,
        snapshot_ids=snapshot_ids,
        # Informational: plan units read start and end from the plan, where they may be empty.
        start=to_timestamp(plan.start) if plan.start else None,
        end=to_timestamp(plan.end) if plan.end else None,
        execution_time=to_timestamp(plan.execution_time or now_timestamp()),
        selected_models=plan.selected_models,
        allow_destructive_models=plan.allow_destructive_models,
        allow_additive_models=plan.allow_additive_models,
        rebuilt_snapshots=list(builder.rebuilt_snapshot_ids),
    )
    restated = {by_name[name]: interval for name, interval in plan.restatements.items()}
    # Prod restatements go through dirty markers in state, like auto-restatement and late
    # data. Dev restatements only touch dev tables nothing else fills, so they stay in memory.
    marks_dirty = plan.is_prod and bool(restated)
    if not marks_dirty:
        graph.restated_intervals = [(s.snapshot_id, i) for s, i in restated.items()]

    phases: t.List[t.Union[stages.PlanStage, _MarkDirty]] = list(plan_stages)
    if marks_dirty:
        # Marked right before the first backfill: after snapshots are pushed and tables
        # exist, so a run that picks up a marker can evaluate it.
        first_backfill = next(
            i for i, st in enumerate(phases) if isinstance(st, stages.BackfillStage)
        )
        phases.insert(first_backfill, _MarkDirty(restated))

    previous: t.List[str] = []
    for index, stage in enumerate(phases):
        name = "MarkRestatementsDirty" if isinstance(stage, _MarkDirty) else type(stage).__name__
        before = set(graph.units)
        if isinstance(stage, _MarkDirty):
            unit: WorkUnit = MarkRestatementsDirty(
                id=f"{index}:mark_restatements_dirty", intervals=stage.markers()
            )
            graph.units[unit.id] = unit
            graph.upstream[unit.id] = list(previous)
        elif isinstance(stage, stages.BackfillStage) and stage.snapshot_to_intervals:
            scheduler = signals.scheduler(stage.all_snapshots.values(), state)
            candidates = [scheduler.snapshots[s] for s in stage.selected_snapshot_ids] or list(
                stage.snapshot_to_intervals
            )
            _add_backfill(
                graph,
                scheduler,
                stage.snapshot_to_intervals,
                candidates=candidates,
                root_ids=previous,
                is_restatement=bool(plan.restatements),
                create_new={s.snapshot_id for s in plan.new_snapshots},
            )
        else:
            unit = _stage_unit(stage, f"{index}:{to_snake_case(name)}", plan)
            graph.units[unit.id] = unit
            graph.upstream[unit.id] = list(previous)

        unit_ids = [u for u in graph.units if u not in before]
        graph.phases.append(Phase(name=name, units=unit_ids))
        if unit_ids:
            # The next phase waits for this phase's last units.
            waited_on = {p for u in unit_ids for p in graph.upstream[u]}
            previous = [u for u in unit_ids if u not in waited_on]

    return graph


class _MarkDirty:
    """Compile-time placeholder for the phase that writes a prod plan's dirty markers."""

    def __init__(self, restated: t.Dict[SnapshotTableInfo, Interval]):
        self.restated = restated

    def markers(self) -> t.List[SnapshotIntervals]:
        return [
            SnapshotIntervals(
                name=s.name,
                identifier=None,
                version=s.version,
                dev_version=None,
                pending_restatement_intervals=[interval],
            )
            for s, interval in self.restated.items()
        ]


def _stage_unit(stage: stages.PlanStage, unit_id: str, plan: EvaluatablePlan) -> WorkUnit:
    if isinstance(stage, stages.BeforeAllStage):
        return EnvironmentStatements(id=unit_id, stage="before_all")
    if isinstance(stage, stages.AfterAllStage):
        return EnvironmentStatements(id=unit_id, stage="after_all")
    if isinstance(stage, stages.CreateSnapshotRecordsStage):
        return PushSnapshots(
            id=unit_id,
            intervals=[
                SnapshotIntervals(
                    name=s.name,
                    identifier=s.identifier,
                    version=s.version,
                    dev_version=s.dev_version,
                    dev_intervals=s.dev_intervals,
                )
                for s in stage.snapshots
                if s.is_forward_only
            ],
        )
    if isinstance(stage, stages.PhysicalLayerSchemaCreationStage):
        return CreateSchemas(id=unit_id, snapshots=[s.snapshot_id for s in stage.snapshots])
    if isinstance(stage, stages.PhysicalLayerUpdateStage):
        return UpdatePhysicalLayer(id=unit_id, snapshots=[s.snapshot_id for s in stage.snapshots])
    if isinstance(stage, stages.AuditOnlyRunStage):
        return AuditSnapshots(id=unit_id, snapshots=[s.snapshot_id for s in stage.snapshots])
    if isinstance(stage, stages.BackfillStage):
        # Only reached when there are no intervals to evaluate.
        skip = "SKIP: No model batches to execute"
        if not plan.empty_backfill:
            return RecordIntervals(id=unit_id, message=skip)
        return RecordIntervals(
            id=unit_id, intervals=_empty_backfill_intervals(stage, plan), message=skip
        )
    if isinstance(stage, stages.RestatementStage):
        return ClearRestatedIntervals(id=unit_id)
    if isinstance(stage, stages.EnvironmentRecordUpdateStage):
        return UpdateEnvironmentRecord(
            id=unit_id,
            no_gaps_snapshot_names=stage.no_gaps_snapshot_names if plan.no_gaps else set(),
        )
    if isinstance(stage, stages.MigrateSchemasStage):
        return MigrateSchemas(id=unit_id, snapshots=[s.snapshot_id for s in stage.snapshots])
    if isinstance(stage, stages.UnpauseStage):
        return Unpause(id=unit_id, snapshots=list(stage.promoted_snapshots))
    if isinstance(stage, stages.VirtualLayerUpdateStage):
        return UpdateViews(
            id=unit_id,
            promoted=list(stage.promoted_snapshots),
            demoted=list(stage.demoted_snapshots),
            demoted_naming_info=stage.demoted_environment_naming_info,
        )
    if isinstance(stage, stages.FinalizeEnvironmentStage):
        return FinalizeEnvironment(id=unit_id)
    raise SQLMeshError(f"Unexpected plan stage: {type(stage).__name__}")


def _empty_backfill_intervals(
    stage: stages.BackfillStage, plan: EvaluatablePlan
) -> t.List[SnapshotIntervals]:
    """The intervals an empty backfill marks as done without evaluating anything."""
    result = []
    for snapshot in stage.all_snapshots.values():
        if not snapshot.evaluatable or not plan.is_selected_for_backfill(snapshot.name):
            continue
        intervals = [snapshot.inclusive_exclusive(plan.start, plan.end, strict=False, expand=False)]
        is_deployable = stage.deployability_index.is_deployable(snapshot)
        result.append(
            SnapshotIntervals(
                name=snapshot.name,
                identifier=snapshot.identifier,
                version=snapshot.version,
                dev_version=snapshot.dev_version,
                intervals=intervals if is_deployable else [],
                dev_intervals=intervals if not is_deployable else [],
            )
        )
    return result
