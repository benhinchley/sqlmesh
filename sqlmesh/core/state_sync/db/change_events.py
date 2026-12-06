# SPDX-License-Identifier: Apache-2.0
"""Rows of the change feed: one per change to state, written in the same transaction.

`seq` orders the feed. Writers take the next `seq` while holding a lock on the single row of
`_change_event_seq`, so concurrent writers on engines with locking reads (Postgres, MySQL)
queue and a reader never sees a later `seq` commit before an earlier one.
"""

from __future__ import annotations

import json
import typing as t

from sqlglot import exp

from sqlmesh.core.engine_adapter import EngineAdapter
from sqlmesh.core.state_sync.db.utils import fetchall, fetchone
from sqlmesh.utils.date import now_timestamp
from sqlmesh.utils.migration import blob_text_type, index_text_type
from sqlmesh.utils.pydantic import PydanticModel

ChangeKind = t.Literal[
    "snapshots_pushed",
    "intervals_recorded",
    "intervals_marked_dirty",
    "intervals_removed",
    "environment_promoted",
    "environment_finalized",
    "environment_invalidated",
    "environments_expired",
    "snapshots_unpaused",
    "snapshots_expired",
]


class ChangeEvent(PydanticModel):
    """One change to state. `data` depends on `kind`; see `EngineAdapterStateSync`."""

    seq: int
    kind: ChangeKind
    environment: t.Optional[str] = None
    plan_id: t.Optional[str] = None
    ts: int
    data: t.Dict[str, t.Any] = {}


class ChangeEventState:
    def __init__(self, engine_adapter: EngineAdapter, schema: t.Optional[str] = None):
        self.engine_adapter = engine_adapter
        self.events_table = exp.table_("_change_events", db=schema)
        self.seq_table = exp.table_("_change_event_seq", db=schema)
        self._columns_to_types = columns_to_types(engine_adapter.dialect)

    def append(
        self,
        kind: ChangeKind,
        data: t.Dict[str, t.Any],
        environment: t.Optional[str] = None,
        plan_id: t.Optional[str] = None,
    ) -> None:
        """Appends an event. Call it inside the transaction of the write it describes."""
        import pandas as pd

        locked = fetchone(self.engine_adapter, exp.select("seq").from_(self.seq_table).lock())
        if locked is None:
            # The first event of a new state. Concurrent first writers both see no row; the
            # primary key on `seq` in the events table makes one of them fail and retry.
            self.engine_adapter.insert_append(
                self.seq_table,
                pd.DataFrame([{"seq": 0}]),
                target_columns_to_types={"seq": exp.DataType.build("bigint")},
                track_rows_processed=False,
            )
        seq = (int(locked[0]) if locked else 0) + 1
        self.engine_adapter.insert_append(
            self.events_table,
            pd.DataFrame(
                [
                    {
                        "seq": seq,
                        "kind": kind,
                        "environment": environment,
                        "plan_id": plan_id,
                        "ts": now_timestamp(),
                        "data": json.dumps(data),
                    }
                ]
            ),
            target_columns_to_types=self._columns_to_types,
            track_rows_processed=False,
        )
        self.engine_adapter.update_table(self.seq_table, {"seq": seq}, where=exp.true())

    def read(self, after: int, limit: int = 1000) -> t.List[ChangeEvent]:
        query = (
            exp.select(*self._columns_to_types)
            .from_(self.events_table)
            .where(exp.column("seq") > exp.Literal.number(after))
            .order_by("seq")
            .limit(limit)
        )
        return [
            ChangeEvent(
                seq=seq,
                kind=kind,
                environment=environment,
                plan_id=plan_id,
                ts=ts,
                data=json.loads(data) if data else {},
            )
            for seq, kind, environment, plan_id, ts, data in fetchall(self.engine_adapter, query)
        ]


def columns_to_types(dialect: str) -> t.Dict[str, exp.DataType]:
    return {
        "seq": exp.DataType.build("bigint"),
        "kind": exp.DataType.build(index_text_type(dialect)),
        "environment": exp.DataType.build("text"),
        "plan_id": exp.DataType.build("text"),
        "ts": exp.DataType.build("bigint"),
        "data": exp.DataType.build(blob_text_type(dialect)),
    }
