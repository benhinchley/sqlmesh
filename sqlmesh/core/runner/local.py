# SPDX-License-Identifier: Apache-2.0
"""The in-process runner: compiles a run or plan and executes its units on a thread pool."""

from __future__ import annotations

import logging
import time
import typing as t

from sqlmesh.core.execution_observation import action, execution_context_factory
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.base import Runner
from sqlmesh.core.runner.compile import RunRequest, compile_plan, compile_run
from sqlmesh.core.runner.execute import execute, graph_snapshots
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.runner.units import (
    CreateTable,
    EvaluateSnapshot,
    UnitResult,
    WorkGraph,
)
from sqlmesh.core.snapshot import Snapshot
from sqlmesh.core.snapshot.definition import Interval
from sqlmesh.utils import CompletionStatus
from sqlmesh.utils.concurrency import NodeExecutionFailedError, concurrent_apply_to_dag
from sqlmesh.utils.dag import DAG
from sqlmesh.utils.errors import CircuitBreakerError, PlanError, SQLMeshError

logger = logging.getLogger(__name__)


class UnitFailedError(SQLMeshError):
    def __init__(self, result: UnitResult):
        self.result = result
        super().__init__(result.error or result.status)


class LocalRunner(Runner):
    def __init__(self, runtime: Runtime, max_workers: int = 1, lease_poll_s: float = 1.0):
        self.runtime = runtime
        self.max_workers = max_workers
        self.lease_poll_s = lease_poll_s

    def run(
        self,
        request: RunRequest,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> CompletionStatus:
        graph = compile_run(request, self.runtime.state_sync, signals=self.runtime.signal_checks())
        return self.execute_graph(graph, circuit_breaker=circuit_breaker)

    def apply(
        self,
        plan: EvaluatablePlan,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> None:
        """Compiles the plan and executes it one phase at a time.

        Raises:
            PlanError: when a backfill fails.
            CircuitBreakerError: when `circuit_breaker` trips during a backfill.
            The error of any other unit that fails, such as `ConflictingPlanError`.
        """
        self.runtime.put_plan(plan)
        graph = compile_plan(
            plan,
            self.runtime.state_sync,
            default_catalog=self.runtime.default_catalog,
            signals=self.runtime.signal_checks(),
        )
        for phase in graph.phases:
            logger.info("Evaluating plan stage %s", phase.name)
            with action("stage", phase.name, native_plan_id=plan.plan_id):
                if any(
                    isinstance(graph.units[u], (EvaluateSnapshot, CreateTable)) for u in phase.units
                ):
                    errors, _ = self._walk(graph, phase.units, circuit_breaker)
                    if errors:
                        raise _plan_error(errors, graph)
                    continue
                for unit_id in phase.units:
                    result = execute(graph.units[unit_id], graph, self.runtime)
                    if not result.ok:
                        raise result.exception or UnitFailedError(result)

    def execute_graph(
        self,
        graph: WorkGraph,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> CompletionStatus:
        """Executes every unit in dependency order, then the graph's finalizers.

        Raises:
            CircuitBreakerError: when a newer plan lands in the environment, either reported by
                a unit as preempted or by `circuit_breaker`.
        """
        results: t.Dict[str, UnitResult] = {}
        errors: t.List[NodeExecutionFailedError[str]] = []
        try:
            errors, _ = self._walk(graph, list(graph.units), circuit_breaker, results)
        finally:
            for unit in graph.finalizers:
                results[unit.id] = execute(unit, graph, self.runtime)
            self.runtime.state_sync.recycle()

        if not graph.has_work:
            return CompletionStatus.NOTHING_TO_DO
        if errors or not all(r.ok for r in results.values()):
            return CompletionStatus.FAILURE
        return CompletionStatus.SUCCESS

    def _walk(
        self,
        graph: WorkGraph,
        unit_ids: t.List[str],
        circuit_breaker: t.Optional[t.Callable[[], bool]],
        results: t.Optional[t.Dict[str, UnitResult]] = None,
    ) -> t.Tuple[t.List[NodeExecutionFailedError[str]], t.List[str]]:
        """Executes the given units concurrently in dependency order, with evaluation progress.

        Edges to units outside `unit_ids` are ignored: the caller ran those already.
        """
        console = self.runtime.console
        results = {} if results is None else results

        def run_unit(unit_id: str) -> None:
            if circuit_breaker and circuit_breaker():
                raise CircuitBreakerError()
            result = execute(graph.units[unit_id], graph, self.runtime)
            while result.status == "held_elsewhere":
                # Another run or plan is filling an interval this unit needs. Once it records
                # it, executing again skips it, so the work is not repeated.
                time.sleep(self.lease_poll_s)
                if circuit_breaker and circuit_breaker():
                    raise CircuitBreakerError()
                result = execute(graph.units[unit_id], graph, self.runtime)
            results[unit_id] = result
            if result.status == "preempted":
                raise CircuitBreakerError()
            if not result.ok:
                raise result.exception or UnitFailedError(result)

        selected = set(unit_ids)
        has_work = any(
            isinstance(graph.units[u], (EvaluateSnapshot, CreateTable)) for u in selected
        )
        if has_work:
            console.start_evaluation_progress(
                _batches_per_snapshot(graph, selected, graph_snapshots(graph, self.runtime)),
                graph.naming_info,
                self.runtime.default_catalog,
            )

        dag: DAG[str] = DAG({u: set(graph.upstream.get(u, [])) & selected for u in unit_ids})
        with self.runtime.snapshot_evaluator.concurrent_context():
            errors, skipped = concurrent_apply_to_dag(
                dag,
                run_unit,
                self.max_workers,
                raise_on_error=False,
                context_factory=execution_context_factory(),
            )
        if has_work:
            console.stop_evaluation_progress(success=not errors)
        for error in errors:
            if isinstance(error.__cause__, CircuitBreakerError):
                raise error.__cause__

        skipped_names = {
            graph.units[u].snapshot.name  # type: ignore[union-attr]
            for u in skipped
            if isinstance(graph.units[u], EvaluateSnapshot)
        }
        console.log_skipped_models(skipped_names)
        for error in errors:
            logger.info(str(error), exc_info=error)
        console.log_failed_models([_for_console(e, graph) for e in errors])
        return errors, skipped


def _plan_error(errors: t.List[NodeExecutionFailedError[str]], graph: WorkGraph) -> PlanError:
    """A plan error that names each failed unit's snapshot and the error underneath."""
    lines = []
    for error in errors:
        unit = graph.units[error.node]
        name = getattr(getattr(unit, "snapshot", None), "name", None) or error.node
        cause = error.__cause__
        lines.append(f"  {unit.kind} {name}: {type(cause).__name__}: {cause}".rstrip())
    plan_error = PlanError("Plan application failed:\n" + "\n".join(lines))
    plan_error.__cause__ = errors[0].__cause__
    return plan_error


def _batches_per_snapshot(
    graph: WorkGraph, unit_ids: t.Set[str], snapshots: t.Dict[t.Any, Snapshot]
) -> t.Dict[Snapshot, t.List[Interval]]:
    batches: t.Dict[Snapshot, t.List[Interval]] = {}
    for unit_id in unit_ids:
        unit = graph.units[unit_id]
        if isinstance(unit, EvaluateSnapshot):
            batches.setdefault(snapshots[unit.snapshot], []).extend(
                b.interval for b in unit.batches
            )
    return {s: sorted(i) for s, i in batches.items()}


def _for_console(
    error: NodeExecutionFailedError[str], graph: WorkGraph
) -> NodeExecutionFailedError:
    """Reports failures by snapshot, the way the built-in scheduler does."""
    unit = graph.units[error.node]
    node = getattr(unit, "snapshot", None) or error.node
    converted: NodeExecutionFailedError = NodeExecutionFailedError(node)
    converted.__cause__ = error.__cause__
    return converted
