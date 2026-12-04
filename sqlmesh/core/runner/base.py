# SPDX-License-Identifier: Apache-2.0
"""The interface every runner implements: apply a plan, or run an environment's missing intervals.

A runner decides when and where each unit of a compiled work graph executes. `LocalRunner` is
the built-in one. Other runners are registered as `RunnerConfig` types under the
`sqlmesh.runners` entry point group and selected with `scheduler: {type: ...}` in config.

Provisional: this interface may change between releases.
"""

from __future__ import annotations

import abc
import typing as t

from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.utils import CompletionStatus

if t.TYPE_CHECKING:
    from sqlmesh.core.runner.compile import RunRequest


class Runner(abc.ABC):
    @abc.abstractmethod
    def apply(
        self,
        plan: EvaluatablePlan,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> None:
        """Applies the plan: pushes its snapshots, backfills and promotes them.

        Raises:
            PlanError: when a backfill fails.
            CircuitBreakerError: when `circuit_breaker` trips.
        """

    @abc.abstractmethod
    def run(
        self,
        request: RunRequest,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> CompletionStatus:
        """Evaluates the environment's missing intervals that are due.

        Raises:
            CircuitBreakerError: when a newer plan lands in the environment or
                `circuit_breaker` trips.
        """
