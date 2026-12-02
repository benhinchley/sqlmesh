# SPDX-License-Identifier: Apache-2.0
"""The in-process runner: compiles a run and executes its units on a thread pool."""

from __future__ import annotations

import logging
import typing as t

from sqlmesh.core.runner.compile import RunRequest, compile_run
from sqlmesh.core.runner.execute import execute
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.runner.units import EvaluateSnapshot, UnitResult, WorkGraph
from sqlmesh.core.snapshot import Snapshot
from sqlmesh.core.snapshot.definition import Interval
from sqlmesh.utils import CompletionStatus
from sqlmesh.utils.concurrency import NodeExecutionFailedError, concurrent_apply_to_dag
from sqlmesh.utils.dag import DAG
from sqlmesh.utils.errors import CircuitBreakerError, SQLMeshError

logger = logging.getLogger(__name__)


class UnitFailedError(SQLMeshError):
    def __init__(self, result: UnitResult):
        self.result = result
        super().__init__(result.error or result.status)


class LocalRunner:
    def __init__(self, runtime: Runtime, max_workers: int = 1):
        self.runtime = runtime
        self.max_workers = max_workers

    def run(
        self,
        request: RunRequest,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> CompletionStatus:
        graph = compile_run(request, self.runtime)
        return self.execute_graph(graph, circuit_breaker=circuit_breaker)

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
        console = self.runtime.console
        results: t.Dict[str, UnitResult] = {}
        snapshots = self.runtime.snapshots(graph.snapshot_ids)

        def run_unit(unit_id: str) -> None:
            if circuit_breaker and circuit_breaker():
                raise CircuitBreakerError()
            result = execute(graph.units[unit_id], graph, self.runtime)
            results[unit_id] = result
            if result.status == "preempted":
                raise CircuitBreakerError()
            if not result.ok:
                raise result.exception or UnitFailedError(result)

        if graph.has_work:
            console.start_evaluation_progress(
                _batches_per_snapshot(graph, snapshots),
                graph.naming_info,
                self.runtime.default_catalog,
            )

        dag: DAG[str] = DAG({unit_id: set(deps) for unit_id, deps in graph.upstream.items()})
        errors: t.List[NodeExecutionFailedError[str]] = []
        try:
            with self.runtime.snapshot_evaluator.concurrent_context():
                errors, skipped = concurrent_apply_to_dag(
                    dag, run_unit, self.max_workers, raise_on_error=False
                )
            if graph.has_work:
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
        finally:
            for unit in graph.finalizers:
                results[unit.id] = execute(unit, graph, self.runtime)
            self.runtime.state_sync.recycle()

        if not graph.has_work:
            return CompletionStatus.NOTHING_TO_DO
        if errors or not all(r.ok for r in results.values()):
            return CompletionStatus.FAILURE
        return CompletionStatus.SUCCESS


def _batches_per_snapshot(
    graph: WorkGraph, snapshots: t.Dict[t.Any, Snapshot]
) -> t.Dict[Snapshot, t.List[Interval]]:
    batches: t.Dict[Snapshot, t.List[Interval]] = {}
    for unit in graph.units.values():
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
