# SPDX-License-Identifier: Apache-2.0
"""Warehouse reads and unit tests a server runs for clients that have no credentials.

Layer 3. Each function takes a `Runtime` and plain data, so the server can call it for a
request and the result can cross the wire.
"""

from __future__ import annotations

import io
import typing as t

from sqlglot import exp

from sqlmesh.core import constants as c
from sqlmesh.core.snapshot import Snapshot
from sqlmesh.utils.date import TimeLike
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.pydantic import PydanticModel

if t.TYPE_CHECKING:
    import pandas as pd

    from sqlmesh.core.config import Config
    from sqlmesh.core.runner.runtime import Runtime

MAX_ROWS = 10_000
"""The most rows a read returns, whatever the request asks for."""


class Frame(PydanticModel):
    """A small dataframe as JSON: column names, their types as pandas reports them, and rows."""

    columns: t.List[str]
    dtypes: t.List[str]
    rows: t.List[t.List[t.Any]]

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> Frame:
        import json

        return cls(
            columns=[str(c) for c in df.columns],
            dtypes=[str(d) for d in df.dtypes],
            rows=json.loads(df.to_json(orient="values", date_format="iso")),
        )

    def to_df(self) -> pd.DataFrame:
        import pandas as pd

        return pd.DataFrame(self.rows, columns=self.columns)


class FetchRequest(PydanticModel):
    sql: str
    gateway: t.Optional[str] = None
    limit: int = 1000


class EvaluateRequest(PydanticModel):
    snapshot: Snapshot
    """The snapshot to evaluate, which may not be in state yet, such as an unapplied change."""
    snapshots: t.List[Snapshot] = []
    """Its upstream snapshots, for mapping parents to their physical tables."""
    start: TimeLike
    end: TimeLike
    execution_time: TimeLike
    limit: int = c.DEFAULT_MAX_LIMIT
    expand: t.List[str] = []


class TableDiffRequest(PydanticModel):
    source: str
    target: str
    on: t.List[str]
    skip_columns: t.Optional[t.List[str]] = None
    where: t.Optional[str] = None
    limit: int = 20
    decimals: int = 3
    source_alias: t.Optional[str] = None
    target_alias: t.Optional[str] = None
    gateway: t.Optional[str] = None


class TableDiffResult(PydanticModel):
    source: str
    target: str
    added_columns: t.Dict[str, str]
    removed_columns: t.Dict[str, str]
    modified_columns: t.Dict[str, t.Tuple[str, str]]
    stats: t.Dict[str, float]
    sample: Frame


class TestsRequest(PydanticModel):
    tests: t.List[t.Dict[str, t.Any]]
    """Each test's `path`, `test_name` and YAML `body`, as the client discovered them."""
    snapshots: t.List[Snapshot]
    """Snapshots of the models the tests reference and their parents, with full definitions."""
    gateway: t.Optional[str] = None
    default_catalog: t.Optional[str] = None
    dialect: t.Optional[str] = None


class TestsResult(PydanticModel):
    tests_run: int
    failures: t.List[t.Tuple[str, str]]
    errors: t.List[t.Tuple[str, str]]
    skipped: t.List[t.Tuple[str, str]]
    output: str

    @property
    def successful(self) -> bool:
        return not self.failures and not self.errors


def fetch(runtime: Runtime, request: FetchRequest) -> Frame:
    adapter = runtime.snapshot_evaluator.get_adapter(request.gateway)
    limit = min(request.limit, MAX_ROWS)
    query = (
        exp.select("*")
        .from_(exp.paren(_parse_query(request.sql, adapter.dialect)).as_("q"))
        .limit(limit)
    )
    return Frame.from_df(adapter.fetchdf(query))


def evaluate(runtime: Runtime, request: EvaluateRequest) -> Frame:
    snapshots = {s.name: s for s in [*request.snapshots, request.snapshot]}
    df = runtime.snapshot_evaluator.evaluate_and_fetch(
        request.snapshot,
        start=request.start,
        end=request.end,
        execution_time=request.execution_time,
        snapshots=snapshots,
        limit=min(request.limit, MAX_ROWS),
        expand=request.expand,
    )
    if df is None:
        raise SQLMeshError(f"Error evaluating {request.snapshot.name}")
    if not hasattr(df, "to_json"):
        df = df.toPandas()  # type: ignore[operator]  # PySpark, from a Spark-based engine
    return Frame.from_df(t.cast("pd.DataFrame", df))


def table_diff(runtime: Runtime, request: TableDiffRequest) -> TableDiffResult:
    from sqlmesh.core.table_diff import TableDiff

    adapter = runtime.snapshot_evaluator.get_adapter(request.gateway)
    diff = TableDiff(
        adapter=adapter,
        source=request.source,
        target=request.target,
        on=request.on,
        skip_columns=request.skip_columns,
        where=request.where,
        source_alias=request.source_alias,
        target_alias=request.target_alias,
        limit=min(request.limit, MAX_ROWS),
        decimals=request.decimals,
    )
    schema = diff.schema_diff()
    rows = diff.row_diff()

    def sql(data_type: exp.DataType) -> str:
        return data_type.sql(dialect=adapter.dialect)

    return TableDiffResult(
        source=request.source,
        target=request.target,
        added_columns={k: sql(v) for k, v in schema.added},
        removed_columns={k: sql(v) for k, v in schema.removed},
        modified_columns={k: (sql(a), sql(b)) for k, (a, b) in schema.modified.items()},
        stats=rows.stats,
        sample=Frame.from_df(rows.sample),
    )


def run_tests(config: Config, request: TestsRequest) -> TestsResult:
    """Runs unit tests on this server's test connection, with models the client sent."""
    import pathlib

    from sqlmesh.core.test import ModelTestMetadata
    from sqlmesh.core.test.runner import run_tests as run
    from sqlmesh.utils import UniqueKeyDict

    models: UniqueKeyDict = UniqueKeyDict("models")
    for snapshot in request.snapshots:
        if snapshot.is_model:
            models[snapshot.name] = snapshot.model
    metadata = [
        ModelTestMetadata(path=pathlib.Path(t["path"]), test_name=t["test_name"], body=t["body"])
        for t in request.tests
    ]
    stream = io.StringIO()
    gateway = (request.gateway or config.default_gateway_name).lower()
    result = run(
        model_test_metadata=metadata,
        models=models,
        config=config,
        selected_gateway=gateway,
        dialect=request.dialect,
        stream=stream,
        default_catalog=request.default_catalog,
        default_catalog_dialect=config.dialect or "",
    )

    def described(items: t.Iterable[t.Tuple[t.Any, str]]) -> t.List[t.Tuple[str, str]]:
        return [(str(test), detail) for test, detail in items]

    return TestsResult(
        tests_run=result.testsRun,
        failures=described(result.failures),
        errors=described(result.errors),
        skipped=described(result.skipped),
        output=stream.getvalue(),
    )


def is_remote_test_connection(config: Config, gateway: t.Optional[str] = None) -> bool:
    """Whether unit tests on this config run against a remote database, which only the server
    can reach. A local DuckDB test connection runs on the client."""
    from sqlmesh.core.config.connection import BaseDuckDBConnectionConfig

    connection = config.get_test_connection(gateway)
    return not isinstance(connection, BaseDuckDBConnectionConfig)


def _parse_query(sql: str, dialect: str) -> exp.Query:
    from sqlglot import parse_one

    query = parse_one(sql, dialect=dialect)
    if not isinstance(query, exp.Query):
        raise SQLMeshError("Only queries can be fetched; other statements are not allowed.")
    return query
