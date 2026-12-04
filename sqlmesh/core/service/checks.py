# SPDX-License-Identifier: Apache-2.0
"""Checks a server runs on a submitted plan before it creates a job for it."""

from __future__ import annotations

import typing as t

from sqlmesh.core.snapshot.definition import SnapshotFingerprint
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.hashing import hash_data

if t.TYPE_CHECKING:
    from sqlmesh.core.plan.definition import EvaluatablePlan
    from sqlmesh.core.state_sync.base import StateReader


class PlanIntegrityError(SQLMeshError):
    """The plan's snapshots do not match their definitions, or its base is stale."""

    def __init__(self, problems: t.List[str]):
        self.problems = problems
        super().__init__(
            "Plan failed integrity checks:\n" + "\n".join(f"  - {p}" for p in problems)
        )


class PlanConflictError(SQLMeshError):
    """Another plan was applied to the target environment after this plan was built."""


def check_plan(plan: EvaluatablePlan, state: StateReader) -> None:
    """Rejects a plan whose snapshots were not built from the definitions it carries.

    Every new snapshot's fingerprint is recomputed from its node and its parents' fingerprints.
    Parents are looked up by name among the plan's new snapshots first, then the target
    environment's snapshots, mirroring how the client fingerprinted the whole project. Every
    environment snapshot the plan does not carry must already exist in state, so a claimed parent
    fingerprint is either checked here or was checked when it was first pushed.

    Raises:
        PlanConflictError: if the environment moved on since the plan was built.
        PlanIntegrityError: if any snapshot does not match its definition.
    """
    problems: t.List[str] = []
    new_by_name = {s.name: s for s in plan.new_snapshots}
    fingerprints: t.Dict[str, SnapshotFingerprint] = {
        s.name: s.fingerprint for s in plan.environment.snapshots
    }
    fingerprints.update({name: s.fingerprint for name, s in new_by_name.items()})

    for snapshot in plan.new_snapshots:
        expected = _fingerprint(snapshot.node, fingerprints)
        if expected != snapshot.fingerprint:
            problems.append(
                f"{snapshot.name}: fingerprint {snapshot.fingerprint.to_identifier()} does not match "
                f"its definition ({expected.to_identifier()})"
            )

    new_ids = {s.snapshot_id for s in plan.new_snapshots}
    for table_info in plan.environment.snapshots:
        if table_info.snapshot_id in new_ids:
            continue
        if table_info.name in new_by_name:
            problems.append(
                f"{table_info.name}: environment references {table_info.snapshot_id.identifier} "
                f"but the plan carries {new_by_name[table_info.name].identifier}"
            )
    referenced = [
        info.snapshot_id for info in plan.environment.snapshots if info.snapshot_id not in new_ids
    ]
    missing = set(referenced) - state.snapshots_exist(referenced)
    problems.extend(
        f"{s.name}: snapshot {s.identifier} is neither in the plan nor in state"
        for s in sorted(missing, key=lambda s: s.name)
    )

    if problems:
        raise PlanIntegrityError(problems)

    existing = state.get_environment(plan.environment.name)
    if existing and not existing.expired and existing.plan_id != plan.environment.previous_plan_id:
        raise PlanConflictError(
            f"Environment '{plan.environment.name}' is at plan {existing.plan_id}, but this plan was "
            f"built on {plan.environment.previous_plan_id}. Rebuild the plan."
        )


def _fingerprint(
    node: t.Any, fingerprints: t.Dict[str, SnapshotFingerprint]
) -> SnapshotFingerprint:
    # Same as `fingerprint_from_node`, with parents' fingerprints given instead of their nodes.
    parents = [fingerprints[name] for name in node.depends_on if name in fingerprints]
    return SnapshotFingerprint(
        data_hash=node.data_hash,
        metadata_hash=node.metadata_hash,
        parent_data_hash=hash_data(sorted(p.to_version() for p in parents)),
        parent_metadata_hash=hash_data(
            sorted(h for p in parents for h in (p.metadata_hash, p.parent_metadata_hash))
        ),
    )
