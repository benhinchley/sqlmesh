# SPDX-License-Identifier: Apache-2.0
"""What SQLMesh has deployed, read from state alone: tables, freshness, models and lineage.

Layer 1: pure functions over a `StateReader`. Every snapshot in state holds its full model
definition, so none of this needs the project's files. It covers only what SQLMesh executes
and manages; reads by other tools are not tracked.
"""

from __future__ import annotations

import typing as t

from sqlglot import exp

from sqlmesh.core.dialect import normalize_model_name
from sqlmesh.core.environment import Environment
from sqlmesh.core.snapshot import DeployabilityIndex, Snapshot, SnapshotId, missing_intervals
from sqlmesh.utils.date import now_timestamp
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.pydantic import PydanticModel

if t.TYPE_CHECKING:
    from sqlmesh.core.state_sync.base import StateReader


class TableInfo(PydanticModel):
    """One model of an environment: the view users query, the table behind it, and how fresh
    its data is."""

    name: str
    view: str
    table: str
    kind: t.Optional[str] = None
    snapshot: SnapshotId
    interval_end: t.Optional[int] = None
    """End of the latest interval recorded for this table, in ms; None when nothing is."""
    last_altered_ts: t.Optional[int] = None
    """When SQLMesh last wrote this table, in ms."""
    missing_intervals: int = 0
    """Intervals due by now that are not recorded."""


class ColumnInfo(PydanticModel):
    name: str
    type: t.Optional[str] = None
    description: t.Optional[str] = None


class ModelInfo(PydanticModel):
    name: str
    kind: t.Optional[str] = None
    owner: t.Optional[str] = None
    description: t.Optional[str] = None
    dialect: t.Optional[str] = None
    tags: t.List[str] = []
    cron: t.Optional[str] = None
    columns: t.List[ColumnInfo] = []
    parents: t.List[str] = []
    environments: t.Dict[str, SnapshotId] = {}
    """Each environment this model is deployed to, with the version deployed there."""
    sql: t.Optional[str] = None


class Lineage(PydanticModel):
    model: str
    upstream: t.Dict[str, t.List[str]]
    """Each model upstream of `model`, mapped to its direct parents (by name)."""
    downstream: t.Dict[str, t.List[str]]
    """Each model downstream of `model`, mapped to its direct children (by name)."""
    columns: t.Optional[t.Dict[str, t.Dict[str, t.List[str]]]] = None
    """When a column was asked for: each source model and the columns of it that feed it."""


def environment_tables(state: StateReader, environment: str) -> t.List[TableInfo]:
    """Each model's physical table and freshness in `environment`."""
    env, snapshots = _environment_snapshots(state, environment)
    deployability = DeployabilityIndex.create(snapshots)
    state.refresh_snapshot_intervals(list(snapshots.values()))
    # Due intervals from each model's own start, as a plan or run would compute them.
    missing = {
        s.snapshot_id: len(intervals)
        for s, intervals in missing_intervals(
            snapshots, execution_time=now_timestamp(), deployability_index=deployability
        ).items()
    }
    result = []
    for snapshot in sorted(snapshots.values(), key=lambda s: s.name):
        if not snapshot.is_model or snapshot.is_symbolic:
            continue
        deployable = deployability.is_deployable(snapshot)
        intervals = snapshot.intervals if deployable else snapshot.dev_intervals
        result.append(
            TableInfo(
                name=snapshot.name,
                view=snapshot.qualified_view_name.for_environment(env.naming_info),
                table=snapshot.table_name(is_deployable=deployable),
                kind=snapshot.model_kind_name.name if snapshot.model_kind_name else None,
                snapshot=snapshot.snapshot_id,
                interval_end=max((end for _, end in intervals), default=None),
                last_altered_ts=snapshot.last_altered_ts
                if deployable
                else snapshot.dev_last_altered_ts,
                missing_intervals=missing.get(snapshot.snapshot_id, 0),
            )
        )
    return result


def deployed_models(state: StateReader, environment: str = "prod") -> t.List[ModelInfo]:
    """Every model deployed to `environment`, with the other environments it is deployed to."""
    _, snapshots = _environment_snapshots(state, environment)
    deployed_to = _deployments(state)
    return [
        _model_info(s, deployed_to.get(s.name, {}), include_sql=False)
        for s in sorted(snapshots.values(), key=lambda s: s.name)
        if s.is_model
    ]


def deployed_model(state: StateReader, name: str, environment: str = "prod") -> ModelInfo:
    snapshot = _find(state, name, environment)
    return _model_info(snapshot, _deployments(state).get(snapshot.name, {}), include_sql=True)


def model_lineage(
    state: StateReader, name: str, environment: str = "prod", column: t.Optional[str] = None
) -> Lineage:
    """Model lineage over the deployed DAG, and with `column`, the columns that feed it."""
    _, snapshots = _environment_snapshots(state, environment)
    by_name = {s.name: s for s in snapshots.values()}
    target = _find(state, name, environment, snapshots)

    parents = {
        s.name: sorted(p.name for p in s.parents if p.name in by_name) for s in by_name.values()
    }
    children: t.Dict[str, t.List[str]] = {n: [] for n in by_name}
    for child, ps in parents.items():
        for p in ps:
            children[p].append(child)

    def walk(start: str, edges: t.Dict[str, t.List[str]]) -> t.Dict[str, t.List[str]]:
        seen: t.Dict[str, t.List[str]] = {}
        stack = list(edges.get(start, []))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen[node] = sorted(edges.get(node, []))
            stack.extend(seen[node])
        return seen

    columns = None
    if column is not None:
        columns = _column_lineage(target, column, by_name)
    return Lineage(
        model=target.name,
        upstream=walk(target.name, parents),
        downstream=walk(target.name, {k: sorted(v) for k, v in children.items()}),
        columns=columns,
    )


def _column_lineage(
    snapshot: Snapshot, column: str, by_name: t.Dict[str, Snapshot]
) -> t.Dict[str, t.Dict[str, t.List[str]]]:
    """Walks column lineage across deployed models: each source model, and per column of it
    that `column` reads, nothing further (a leaf) or the model it in turn reads from."""
    from sqlmesh.core.lineage import lineage

    result: t.Dict[str, t.Dict[str, t.List[str]]] = {}
    queue = [(snapshot, column)]
    seen = set()
    while queue:
        current, current_column = queue.pop()
        if (current.name, current_column) in seen or not current.is_model:
            continue
        seen.add((current.name, current_column))
        model = current.model
        if model.kind.is_external or model.is_python or model.is_seed:
            continue
        for node in lineage(
            exp.column(current_column, quoted=True), model, trim_selects=False
        ).walk():
            if node.downstream:
                continue
            table = node.expression.find(exp.Table)
            if not table:
                continue
            source = normalize_model_name(
                table, default_catalog=model.default_catalog, dialect=model.dialect
            )
            source_column = exp.to_column(node.name).name
            result.setdefault(source, {}).setdefault(source_column, [])
            if source in by_name:
                queue.append((by_name[source], source_column))
    return {model: dict(sorted(cols.items())) for model, cols in sorted(result.items())}


def _environment_snapshots(
    state: StateReader, environment: str
) -> t.Tuple[Environment, t.Dict[SnapshotId, Snapshot]]:
    env = state.get_environment(environment)
    if not env:
        raise SQLMeshError(f"Environment '{environment}' was not found.")
    return env, state.get_snapshots(env.snapshots)


def _find(
    state: StateReader,
    name: str,
    environment: str,
    snapshots: t.Optional[t.Dict[SnapshotId, Snapshot]] = None,
) -> Snapshot:
    if snapshots is None:
        _, snapshots = _environment_snapshots(state, environment)
    for snapshot in snapshots.values():
        if snapshot.name == name or _matches(snapshot.name, name):
            return snapshot
    raise SQLMeshError(f"Model '{name}' is not deployed to environment '{environment}'.")


def _matches(fqn: str, name: str) -> bool:
    """Whether `name`, such as `sushi.orders`, names the model `fqn`, such as
    `"memory"."sushi"."orders"`: its trailing parts match."""
    parts = [p.strip('"') for p in fqn.split(".")]
    wanted = [p.strip('"') for p in name.split(".")]
    return parts[-len(wanted) :] == wanted


def _deployments(state: StateReader) -> t.Dict[str, t.Dict[str, SnapshotId]]:
    result: t.Dict[str, t.Dict[str, SnapshotId]] = {}
    for env in state.get_environments():
        for info in env.snapshots:
            result.setdefault(info.name, {})[env.name] = info.snapshot_id
    return result


def _model_info(
    snapshot: Snapshot, environments: t.Dict[str, SnapshotId], include_sql: bool
) -> ModelInfo:
    model = snapshot.model
    columns = model.columns_to_types or {}
    descriptions = model.column_descriptions
    sql = None
    if include_sql and not model.kind.is_external:
        try:
            sql = model.render_definition(include_python=False)[-1].sql(
                pretty=True, dialect=model.dialect
            )
        except Exception:
            sql = None
    return ModelInfo(
        name=snapshot.name,
        kind=model.kind.name.name if hasattr(model.kind.name, "name") else str(model.kind.name),
        owner=model.owner,
        description=model.description,
        dialect=model.dialect,
        tags=list(model.tags),
        cron=model.cron if not model.kind.is_external else None,
        columns=[
            ColumnInfo(
                name=name,
                type=data_type.sql(dialect=model.dialect) if data_type else None,
                description=descriptions.get(name),
            )
            for name, data_type in columns.items()
        ],
        parents=sorted(p.name for p in snapshot.parents),
        environments=environments,
        sql=sql,
    )
