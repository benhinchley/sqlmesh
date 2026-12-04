"""
# PlanEvaluator

A plan evaluator is responsible for evaluating a plan when it is being applied.

# Evaluation steps

At a high level, when a plan is evaluated, SQLMesh will:
- Push new snapshots to the state sync.
- Create snapshot tables.
- Backfill data.
- Promote the snapshots.

`BuiltInPlanEvaluator` hands the plan to a `sqlmesh.core.runner.Runner`, by default `LocalRunner`,
which compiles it into a work graph (`sqlmesh.core.runner.compile_plan`) and executes it, the same
engine `sqlmesh run` uses.

Refer to `sqlmesh.core.plan`.
"""

import abc
import logging
import typing as t

from sqlmesh.core import analytics
from sqlmesh.core import constants as c
from sqlmesh.core.console import Console, get_console
from sqlmesh.core.execution_observation import console_observer_scope
from sqlmesh.core.notification_target import NotificationTargetManager
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.scheduler import Scheduler
from sqlmesh.core.snapshot import Snapshot, SnapshotEvaluator
from sqlmesh.core.state_sync import StateSync
from sqlmesh.utils import CorrelationId

if t.TYPE_CHECKING:
    from sqlmesh.core.runner import Runner, Runtime

logger = logging.getLogger(__name__)


class PlanEvaluator(abc.ABC):
    @abc.abstractmethod
    def evaluate(
        self,
        plan: EvaluatablePlan,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> None:
        """Evaluates a plan by pushing snapshots and backfilling data.

        Given a plan, it pushes snapshots into the state and then kicks off
        the backfill process for all affected snapshots. Once backfill is done,
        snapshots that are part of the plan are promoted in the environment targeted
        by this plan.

        Args:
            plan: The plan to evaluate.
            circuit_breaker: The circuit breaker to use.
        """


class BuiltInPlanEvaluator(PlanEvaluator):
    def __init__(
        self,
        state_sync: StateSync,
        snapshot_evaluator: SnapshotEvaluator,
        create_scheduler: t.Callable[[t.Iterable[Snapshot], SnapshotEvaluator], Scheduler],
        default_catalog: t.Optional[str],
        console: t.Optional[Console] = None,
        concurrent_tasks: int = 1,
        notification_target_manager: t.Optional[NotificationTargetManager] = None,
        create_runner: t.Optional[t.Callable[["Runtime"], "Runner"]] = None,
    ):
        self.state_sync = state_sync
        self.snapshot_evaluator = snapshot_evaluator
        self.create_scheduler = create_scheduler
        self.default_catalog = default_catalog
        self.console = console or get_console()
        self.concurrent_tasks = concurrent_tasks
        self.notification_target_manager = notification_target_manager
        self.create_runner = create_runner

    def evaluate(
        self,
        plan: EvaluatablePlan,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> None:
        self.snapshot_evaluator = self.snapshot_evaluator.set_correlation_id(
            CorrelationId.from_plan_id(plan.plan_id)
        )

        self.console.start_plan_evaluation(plan)
        analytics.collector.on_plan_apply_start(
            plan=plan,
            engine_type=self.snapshot_evaluator.adapter.dialect,
            state_sync_type=self.state_sync.state_type(),
            scheduler_type=c.BUILTIN,
        )

        # Imported here because the runner imports this package.
        from sqlmesh.core.runner import LocalRunner, Runtime

        runtime = Runtime(
            state_sync=self.state_sync,
            snapshot_evaluator=self.snapshot_evaluator,
            default_catalog=self.default_catalog,
            console=self.console,
            notification_target_manager=self.notification_target_manager,
            concurrent_tasks=self.concurrent_tasks,
        )
        try:
            runner = (
                self.create_runner(runtime)
                if self.create_runner
                else LocalRunner(runtime, max_workers=self.concurrent_tasks)
            )
            with console_observer_scope(self.console):
                runner.apply(plan, circuit_breaker=circuit_breaker)
        except Exception as e:
            analytics.collector.on_plan_apply_end(plan_id=plan.plan_id, error=e)
            raise
        else:
            analytics.collector.on_plan_apply_end(plan_id=plan.plan_id)
        finally:
            self.snapshot_evaluator.recycle()
            self.console.stop_plan_evaluation()
