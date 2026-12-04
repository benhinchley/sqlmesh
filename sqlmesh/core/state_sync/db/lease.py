# SPDX-License-Identifier: Apache-2.0
"""Rows of the interval leases table. The rules for granting leases live in
`sqlmesh.core.runner.leases.StateLeaseStore`."""

from __future__ import annotations

import typing as t

from sqlglot import exp

from sqlmesh.core.engine_adapter import EngineAdapter
from sqlmesh.core.snapshot.definition import Interval
from sqlmesh.core.state_sync.db.utils import fetchall
from sqlmesh.utils.migration import index_text_type

LEASE = "lease"
PRIORITY = "priority"
CLAIM = "claim"
INVALIDATION = "invalidation"
GRANTED = (LEASE, PRIORITY)


class LeaseRow(t.NamedTuple):
    id: str
    lease_key: str
    start_ts: int
    end_ts: int
    holder: str
    kind: str
    """`lease` or `priority` when granted, `claim` for a waiting priority request, or
    `invalidation` for a dirty marker written while leases may be running."""
    created_ts: int
    granted_ts: t.Optional[int]
    expires_ts: int

    @property
    def interval(self) -> Interval:
        return (self.start_ts, self.end_ts)


class LeaseState:
    def __init__(self, engine_adapter: EngineAdapter, schema: t.Optional[str] = None):
        self.engine_adapter = engine_adapter
        self.leases_table = exp.table_("_interval_leases", db=schema)
        self.keys_table = exp.table_("_interval_lease_keys", db=schema)
        index_type = index_text_type(engine_adapter.dialect)
        self._columns_to_types = {
            "id": exp.DataType.build(index_type),
            "lease_key": exp.DataType.build(index_type),
            "start_ts": exp.DataType.build("bigint"),
            "end_ts": exp.DataType.build("bigint"),
            "holder": exp.DataType.build(index_type),
            "kind": exp.DataType.build(index_type),
            "created_ts": exp.DataType.build("bigint"),
            "granted_ts": exp.DataType.build("bigint"),
            "expires_ts": exp.DataType.build("bigint"),
        }

    def ensure_key(self, key: str) -> None:
        """Creates the row `lock_key` locks. Call it outside a transaction: a concurrent
        insert of the same key fails on the primary key, which is ignored."""
        import pandas as pd

        query = exp.select("lease_key").from_(self.keys_table).where(self._key_filter(key))
        if fetchall(self.engine_adapter, query):
            return
        try:
            self.engine_adapter.insert_append(
                self.keys_table,
                pd.DataFrame([{"lease_key": key}]),
                target_columns_to_types={"lease_key": self._columns_to_types["lease_key"]},
                track_rows_processed=False,
            )
        except Exception:
            if not fetchall(self.engine_adapter, query):
                raise

    def lock_key(self, key: str) -> None:
        """Locks `key` until the current transaction ends, so lease decisions on it are serial.

        Uses `SELECT ... FOR UPDATE`. Engines without it do not lock, and callers serialize
        within their own process instead.
        """
        query = exp.select("lease_key").from_(self.keys_table).where(self._key_filter(key))
        fetchall(self.engine_adapter, query.lock())

    @staticmethod
    def _key_filter(key: str) -> exp.Expr:
        return exp.column("lease_key").eq(exp.Literal.string(key))

    def overlapping(self, key: str, interval: Interval, now_ms: int) -> t.List[LeaseRow]:
        """Rows on `key` that overlap `interval` and have not expired at `now_ms`."""
        start, end = interval
        query = (
            exp.select(*self._columns_to_types)
            .from_(self.leases_table)
            .where(
                exp.and_(
                    exp.column("lease_key").eq(exp.Literal.string(key)),
                    exp.LT(this=exp.column("start_ts"), expression=exp.Literal.number(end)),
                    exp.GT(this=exp.column("end_ts"), expression=exp.Literal.number(start)),
                    exp.GT(this=exp.column("expires_ts"), expression=exp.Literal.number(now_ms)),
                )
            )
        )
        return [LeaseRow(*row) for row in fetchall(self.engine_adapter, query)]

    def insert(self, row: LeaseRow) -> None:
        import pandas as pd

        self.engine_adapter.insert_append(
            self.leases_table,
            pd.DataFrame([row._asdict()]),
            target_columns_to_types=self._columns_to_types,
            track_rows_processed=False,
        )

    def update(self, row_id: str, **values: t.Any) -> None:
        self.engine_adapter.update_table(
            self.leases_table, values, where=exp.column("id").eq(exp.Literal.string(row_id))
        )

    def delete(self, row_ids: t.Collection[str]) -> None:
        if row_ids:
            self.engine_adapter.delete_from(
                self.leases_table,
                exp.column("id").isin(*(exp.Literal.string(i) for i in row_ids)),
            )

    def delete_expired(self, now_ms: int) -> None:
        self.engine_adapter.delete_from(
            self.leases_table,
            exp.LTE(this=exp.column("expires_ts"), expression=exp.Literal.number(now_ms)),
        )
