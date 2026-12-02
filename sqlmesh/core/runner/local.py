# SPDX-License-Identifier: Apache-2.0
"""The in-process runner: compiles a run and executes its units on a thread pool."""

from __future__ import annotations

import typing as t

from sqlmesh.core.runner.compile import RunRequest, compile_run
from sqlmesh.core.runner.execute import execute
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.runner.units import UnitResult, WorkGraph
from sqlmesh.utils import CompletionStatus
from sqlmesh.utils.concurrency import concurrent_apply_to_dag
from sqlmesh.utils.dag import DAG
from sqlmesh.utils.errors import CircuitBreakerError, SQLMeshError


class UnitFailedError(SQLMeshError):
    def __init__(self, result: UnitResult):
        self.result = result
        super().__init__(result.error or result.status)


class LocalRunner:
    def __init__(self, runtime: Runtime, max_workers: int = 1):
        self.runtime = runtime
        self.max_workers = max_workers

    def run(self, request: RunRequest) -> CompletionStatus:
        graph = compile_run(request, self.runtime)
        return self.execute_graph(graph)

    def execute_graph(self, graph: WorkGraph) -> CompletionStatus:
        results: t.Dict[str, UnitResult] = {}

        def run_unit(unit_id: str) -> None:
            result = execute(graph.units[unit_id], graph, self.runtime)
            results[unit_id] = result
            if result.status == "preempted":
                raise CircuitBreakerError()
            if not result.ok:
                raise UnitFailedError(result)

        dag: DAG[str] = DAG({unit_id: set(deps) for unit_id, deps in graph.upstream.items()})
        try:
            with self.runtime.snapshot_evaluator.concurrent_context():
                errors, _ = concurrent_apply_to_dag(
                    dag, run_unit, self.max_workers, raise_on_error=False
                )
            for error in errors:
                if isinstance(error.__cause__, CircuitBreakerError):
                    raise error.__cause__
        finally:
            for unit in graph.finalizers:
                results[unit.id] = execute(unit, graph, self.runtime)

        if not graph.has_work:
            return CompletionStatus.NOTHING_TO_DO
        if errors or not all(r.ok for r in results.values()):
            return CompletionStatus.FAILURE
        return CompletionStatus.SUCCESS
