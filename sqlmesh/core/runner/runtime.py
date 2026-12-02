# SPDX-License-Identifier: Apache-2.0
"""The resources units execute with.

Prototype: built from an existing Context's parts. `Runtime.from_config`, which builds them
without a project, is a later step.
"""

from __future__ import annotations

import threading
import typing as t
from dataclasses import dataclass, field

from sqlmesh.core.console import Console, get_console
from sqlmesh.core.environment import Environment
from sqlmesh.core.notification_target import NotificationTargetManager
from sqlmesh.core.scheduler import Scheduler
from sqlmesh.core.snapshot import Snapshot, SnapshotEvaluator, SnapshotId
from sqlmesh.core.state_sync import StateSync


@dataclass
class Runtime:
    state_sync: StateSync
    snapshot_evaluator: SnapshotEvaluator
    default_catalog: t.Optional[str]
    console: Console = field(default_factory=get_console)
    notification_target_manager: t.Optional[NotificationTargetManager] = None

    def scheduler(self, snapshots: t.Iterable[Snapshot]) -> Scheduler:
        return Scheduler(
            snapshots,
            self.snapshot_evaluator,
            self.state_sync,
            default_catalog=self.default_catalog,
            console=self.console,
            notification_target_manager=self.notification_target_manager,
        )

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
        snapshot = snapshot.copy()
        with self._state_lock:
            self.state_sync.refresh_snapshot_intervals([snapshot])
        return snapshot

    def __post_init__(self) -> None:
        # Not every state connection allows reads from several threads at once.
        self._state_lock = threading.RLock()
        self._snapshots: t.Dict[t.FrozenSet[SnapshotId], t.Dict[SnapshotId, Snapshot]] = {}
