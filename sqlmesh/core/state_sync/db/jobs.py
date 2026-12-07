# SPDX-License-Identifier: Apache-2.0
"""A server's jobs as event streams: `_job_events` is the record, `_jobs` a projection.

Each job's events, lifecycle included, are appended by index. `_jobs` holds each job's
current info, the fold of its lifecycle events, rewritten in the same transaction as the
event that changed it, so it can answer which jobs are unfinished without a replay. A
restarted server rebuilds a job, its status and its units, from its events alone.
"""

from __future__ import annotations

import typing as t

from sqlglot import exp

from sqlmesh.core import events
from sqlmesh.core.engine_adapter import EngineAdapter
from sqlmesh.core.state_sync.db.utils import fetchall
from sqlmesh.utils.migration import blob_text_type, index_text_type

if t.TYPE_CHECKING:
    from sqlmesh.core.service.jobs import JobInfo


class JobState:
    def __init__(self, engine_adapter: EngineAdapter, schema: t.Optional[str] = None):
        self.engine_adapter = engine_adapter
        self.jobs_table = exp.table_("_jobs", db=schema)
        self.events_table = exp.table_("_job_events", db=schema)
        self._job_columns = jobs_columns_to_types(engine_adapter.dialect)
        self._event_columns = job_events_columns_to_types(engine_adapter.dialect)

    def append(
        self, job_id: str, index: int, event: events.Event, info: t.Optional[JobInfo]
    ) -> None:
        """Appends the job's event at `index`, and with `info` replaces its `_jobs` row, in
        one transaction."""
        import pandas as pd

        with self.engine_adapter.transaction():
            self.engine_adapter.insert_append(
                self.events_table,
                pd.DataFrame([{"job_id": job_id, "idx": index, "event": event.json()}]),
                target_columns_to_types=self._event_columns,
                track_rows_processed=False,
            )
            if info is None:
                return
            self.engine_adapter.delete_from(self.jobs_table, where=_id_is(job_id))
            self.engine_adapter.insert_append(
                self.jobs_table,
                pd.DataFrame(
                    [
                        {
                            "id": job_id,
                            "status": info.status,
                            "created_ts": info.created_ts,
                            "info": info.json(),
                        }
                    ]
                ),
                target_columns_to_types=self._job_columns,
                track_rows_processed=False,
            )

    def load(self, job_id: str) -> t.Optional[t.List[events.Event]]:
        """The job's events in order, or None if there is no such job."""
        rows = fetchall(
            self.engine_adapter,
            exp.select("event")
            .from_(self.events_table)
            .where(exp.column("job_id").eq(exp.Literal.string(job_id)))
            .order_by("idx"),
        )
        return [events.parse_event(r[0]) for r in rows] or None

    def unfinished(self) -> t.List[JobInfo]:
        """The projected info of jobs that are queued or running."""
        from sqlmesh.core.service.jobs import JobInfo

        rows = fetchall(
            self.engine_adapter,
            exp.select("info")
            .from_(self.jobs_table)
            .where(exp.column("status").isin("queued", "running")),
        )
        return [JobInfo.parse_raw(r[0]) for r in rows]

    def delete_finished(self, before_ts: int, batch_size: int = 1000) -> None:
        """Deletes the events and projection of finished jobs created before `before_ts`."""
        rows = fetchall(
            self.engine_adapter,
            exp.select("id")
            .from_(self.jobs_table)
            .where(
                exp.column("status")
                .isin("succeeded", "failed", "cancelled")
                .and_(exp.column("created_ts") < exp.Literal.number(before_ts))
            ),
        )
        ids = [r[0] for r in rows]
        for i in range(0, len(ids), batch_size):
            batch = ids[i : i + batch_size]
            self.engine_adapter.delete_from(
                self.events_table, where=exp.column("job_id").isin(*batch)
            )
            self.engine_adapter.delete_from(self.jobs_table, where=exp.column("id").isin(*batch))


def _id_is(job_id: str) -> exp.Condition:
    return exp.column("id").eq(exp.Literal.string(job_id))


def jobs_columns_to_types(dialect: str) -> t.Dict[str, exp.DataType]:
    return {
        "id": exp.DataType.build(index_text_type(dialect)),
        "status": exp.DataType.build(index_text_type(dialect)),
        "created_ts": exp.DataType.build("bigint"),
        "info": exp.DataType.build(blob_text_type(dialect)),
    }


def job_events_columns_to_types(dialect: str) -> t.Dict[str, exp.DataType]:
    return {
        "job_id": exp.DataType.build(index_text_type(dialect)),
        "idx": exp.DataType.build("bigint"),
        "event": exp.DataType.build(blob_text_type(dialect)),
    }
