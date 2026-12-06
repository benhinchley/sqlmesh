# SPDX-License-Identifier: Apache-2.0
"""The resources units execute with.

`Runtime.from_config` builds everything from config alone, with no project files, so a
worker that only has config can execute units. `Runtime.from_context` reuses the parts of
an existing Context.
"""

from __future__ import annotations

import logging
import threading
import typing as t
from dataclasses import dataclass, field
from pathlib import Path

from sqlmesh.core import constants as c
from sqlmesh.core.console import Console, ConsoleObserver, get_console
from sqlmesh.core.environment import Environment
from sqlmesh.core.events import Event, Observer
from sqlmesh.core.notification_target import NotificationTargetManager
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.compile import SignalChecks
from sqlmesh.core.runner.leases import InMemoryLeaseStore, LeaseStore, StateLeaseStore
from sqlmesh.core.scheduler import Scheduler
from sqlmesh.core.snapshot import Snapshot, SnapshotEvaluator, SnapshotId
from sqlmesh.core.state_sync import StateSync
from sqlmesh.utils.errors import SQLMeshError

if t.TYPE_CHECKING:
    from sqlmesh.core.config import Config
    from sqlmesh.core.config.connection import ConnectionConfig
    from sqlmesh.core.context import GenericContext
    from sqlmesh.core.engine_adapter import EngineAdapter


@dataclass
class _ConfigView:
    """The parts of a Context that scheduler configs read to build state and catalogs."""

    config: Config
    gateway: t.Optional[str]
    connection_config: ConnectionConfig
    cache_dir: Path
    console: Console
    engine_adapters: t.Dict[str, EngineAdapter]


@dataclass
class Runtime:
    state_sync: StateSync
    snapshot_evaluator: SnapshotEvaluator
    default_catalog: t.Optional[str]
    console: Console = field(default_factory=get_console)
    notification_target_manager: t.Optional[NotificationTargetManager] = None
    concurrent_tasks: int = 1
    lease_store: t.Optional[LeaseStore] = None
    """Defaults to leases kept in the state database when the state sync supports it, so
    every runtime on the same state shares them; otherwise to leases in this process."""
    lease_ttl_s: float = 3600.0
    """Workers for the parts of SQLMesh that still run their own pool, such as audits."""
    observer: t.Optional[Observer] = None
    """Receives every progress event. Defaults to rendering them on `console`."""
    default_catalogs: t.Dict[str, str] = field(default_factory=dict)
    """Each gateway's default catalog, which clients need to normalize model names."""

    @classmethod
    def from_config(
        cls,
        config: Config,
        gateway: t.Optional[str] = None,
        *,
        state_sync: t.Optional[StateSync] = None,
        cache_dir: t.Optional[Path] = None,
        concurrent_tasks: t.Optional[int] = None,
        console: t.Optional[Console] = None,
        observer: t.Optional[Observer] = None,
    ) -> Runtime:
        """Builds engine adapters, state and the snapshot evaluator from config alone."""
        console = console or get_console()
        selected = (gateway or config.default_gateway_name).lower()
        connection = config.get_connection(selected)
        concurrent_tasks = concurrent_tasks or connection.concurrent_tasks
        adapters = {selected: connection.create_engine_adapter()}
        for name in config.gateways:
            if name not in adapters:
                adapters[name] = config.get_connection(name).create_engine_adapter(
                    concurrent_tasks=concurrent_tasks
                )

        scheduler_config = config.get_scheduler(gateway)
        view = _ConfigView(
            config=config,
            gateway=gateway,
            connection_config=connection,
            cache_dir=cache_dir or Path(config.cache_dir or c.CACHE),
            console=console,
            engine_adapters=adapters,
        )
        context = t.cast("GenericContext", view)
        # Also injects virtual catalogs into adapters that need them, so it runs before
        # the adapters are copied into the evaluator.
        default_catalogs = scheduler_config.get_default_catalog_per_gateway(context)
        state_sync = state_sync or scheduler_config.create_state_sync(context)

        evaluator = SnapshotEvaluator(
            {
                name: adapter.with_settings(execute_log_level=logging.INFO)
                for name, adapter in adapters.items()
            },
            ddl_concurrent_tasks=concurrent_tasks,
            selected_gateway=selected,
        )
        return cls(
            state_sync=state_sync,
            snapshot_evaluator=evaluator,
            default_catalog=default_catalogs.get(selected),
            console=console,
            concurrent_tasks=concurrent_tasks,
            observer=observer,
            default_catalogs=default_catalogs,
        )

    @classmethod
    def from_context(cls, context: GenericContext) -> Runtime:
        return cls(
            state_sync=context.state_sync,
            snapshot_evaluator=context.snapshot_evaluator,
            default_catalog=context.default_catalog,
            console=context.console,
            notification_target_manager=context.notification_target_manager,
            concurrent_tasks=context.concurrent_tasks,
            default_catalogs=context.default_catalog_per_gateway,
        )

    def emit(self, event: Event) -> None:
        assert self.observer is not None
        self.observer(event)

    def snapshot(self, snapshot_id: SnapshotId) -> Snapshot:
        """One snapshot, from the plans and snapshots this runtime already loaded if possible."""
        for plan in self._plans.values():
            for snapshot in plan.new_snapshots:
                if snapshot.snapshot_id == snapshot_id:
                    return snapshot
        with self._state_lock:
            for loaded in self._snapshots.values():
                if snapshot_id in loaded:
                    return loaded[snapshot_id]
            return self.state_sync.get_snapshots([snapshot_id])[snapshot_id]

    def close(self) -> None:
        self.snapshot_evaluator.close()
        self.state_sync.close()

    def scheduler(self, snapshots: t.Iterable[Snapshot]) -> Scheduler:
        return Scheduler(
            snapshots,
            self.snapshot_evaluator,
            self.state_sync,
            default_catalog=self.default_catalog,
            max_workers=self.concurrent_tasks,
            console=self.console,
            notification_target_manager=self.notification_target_manager,
        )

    def signal_checks(self) -> SignalChecks:
        return SignalChecks(self.snapshot_evaluator, self.default_catalog, self.console)

    def snapshots(self, snapshot_ids: t.Collection[SnapshotId]) -> t.Dict[SnapshotId, Snapshot]:
        """Loads snapshot definitions from state once per set of IDs.

        Intervals on the returned snapshots may be stale; use `with_current_intervals`
        before deciding whether work is done.
        """
        key = frozenset(snapshot_ids)
        with self._state_lock:
            if key not in self._snapshots:
                self._snapshots[key] = self.state_sync.get_snapshots(list(key))
            return self._snapshots[key]

    def environment(self, name: str) -> t.Optional[Environment]:
        with self._state_lock:
            return self.state_sync.get_environment(name)

    def with_current_intervals(self, snapshot: Snapshot) -> Snapshot:
        """A copy of the snapshot with its intervals as currently recorded in state."""
        return self.current_intervals([snapshot])[0]

    def current_intervals(self, snapshots: t.Iterable[Snapshot]) -> t.List[Snapshot]:
        """Copies of the snapshots with their intervals as currently recorded in state."""
        copies = [s.copy() for s in snapshots]
        with self._state_lock:
            self.state_sync.refresh_snapshot_intervals(copies)
        return copies

    def put_plan(self, plan: EvaluatablePlan) -> None:
        """Stores the plan in state, so any runtime on the same state can execute its units."""
        with self._state_lock:
            self.state_sync.put_plan(plan)
            self._plans[plan.plan_id] = plan

    def get_plan(self, plan_id: str) -> EvaluatablePlan:
        """Reads a plan from state, once per plan ID for this runtime, since every unit of
        a plan reads it."""
        with self._state_lock:
            if plan_id not in self._plans:
                plan = self.state_sync.get_plan(plan_id)
                if plan is None:
                    raise SQLMeshError(f"Plan '{plan_id}' was not found.")
                self._plans[plan_id] = plan
            return self._plans[plan_id]

    def __post_init__(self) -> None:
        # Not every state connection allows reads from several threads at once.
        self._state_lock = threading.RLock()
        self._snapshots: t.Dict[t.FrozenSet[SnapshotId], t.Dict[SnapshotId, Snapshot]] = {}
        self._plans: t.Dict[str, EvaluatablePlan] = {}
        if self.observer is None:
            self.observer = ConsoleObserver(self.console, self.snapshot)
        if self.lease_store is None:
            from sqlmesh.core.state_sync.db.facade import EngineAdapterStateSync

            self.lease_store = (
                StateLeaseStore(self.state_sync)
                if isinstance(self.state_sync, EngineAdapterStateSync)
                else InMemoryLeaseStore()
            )

    @property
    def leases(self) -> LeaseStore:
        assert self.lease_store is not None
        return self.lease_store
