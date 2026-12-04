# SPDX-License-Identifier: Apache-2.0
"""Marking recorded intervals dirty, so the next run or plan that reaches them fills them again.

A dirty interval is stored as a pending restatement marker: the filled interval stays
recorded, and readers that apply the marker see a gap. Recording the interval again
clears the marker. Auto-restatement writes markers this way too.
"""

from __future__ import annotations

import typing as t

from sqlmesh.core.runner.leases import lease_key
from sqlmesh.core.runner.runtime import Runtime
from sqlmesh.core.snapshot import Snapshot, SnapshotId, SnapshotIntervals, dirty_intervals
from sqlmesh.core.snapshot.definition import Interval
from sqlmesh.utils.date import TimeLike, now_timestamp


def mark_dirty(
    runtime: Runtime,
    snapshots: t.Dict[SnapshotId, Snapshot],
    intervals: t.Dict[SnapshotId, Interval],
    execution_time: t.Optional[TimeLike] = None,
) -> t.Dict[SnapshotId, Interval]:
    """Marks the given intervals, and the matching intervals downstream, as needing a re-fill.

    Use it when data behind recorded intervals changed, for example late-arriving source
    data. `snapshots` must include every downstream snapshot to mark. Returns what was marked.
    """
    marked = dirty_intervals(snapshots, intervals, execution_time or now_timestamp())
    write_dirty_markers(
        runtime,
        [
            SnapshotIntervals(
                name=snapshots[s_id].name,
                identifier=None,
                version=snapshots[s_id].version,
                dev_version=None,
                pending_restatement_intervals=[interval],
            )
            for s_id, interval in marked.items()
        ],
        snapshots.values(),
    )
    return marked


def write_dirty_markers(
    runtime: Runtime,
    markers: t.List[SnapshotIntervals],
    snapshots: t.Iterable[Snapshot],
) -> None:
    """Writes pending restatement markers, invalidating running leases on them first."""
    by_name_version = {s.name_version: s for s in snapshots}
    for marker in markers:
        snapshot = by_name_version[marker.name_version]
        for interval in marker.pending_restatement_intervals:
            runtime.leases.invalidate(lease_key(snapshot), interval)
    if markers:
        runtime.state_sync.add_snapshots_intervals(markers)
