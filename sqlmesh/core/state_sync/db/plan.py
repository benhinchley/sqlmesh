# SPDX-License-Identifier: Apache-2.0
"""Rows of the plans table: one serialized `EvaluatablePlan` per plan ID."""

from __future__ import annotations

import typing as t

from sqlglot import exp

from sqlmesh.core.engine_adapter import EngineAdapter
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.state_sync.db.utils import fetchone
from sqlmesh.utils.date import now_timestamp
from sqlmesh.utils.migration import blob_text_type, index_text_type


class PlanState:
    def __init__(self, engine_adapter: EngineAdapter, schema: t.Optional[str] = None):
        self.engine_adapter = engine_adapter
        self.plans_table = exp.table_("_plans", db=schema)
        self._columns_to_types = {
            "plan_id": exp.DataType.build(index_text_type(engine_adapter.dialect)),
            "environment_name": exp.DataType.build("text"),
            "created_ts": exp.DataType.build("bigint"),
            "payload": exp.DataType.build(blob_text_type(engine_adapter.dialect)),
        }

    def put_plan(self, plan: EvaluatablePlan) -> None:
        import pandas as pd

        self.engine_adapter.delete_from(self.plans_table, where=self._filter(plan.plan_id))
        self.engine_adapter.insert_append(
            self.plans_table,
            pd.DataFrame(
                [
                    {
                        "plan_id": plan.plan_id,
                        "environment_name": plan.environment.name,
                        "created_ts": now_timestamp(),
                        "payload": plan.json(),
                    }
                ]
            ),
            target_columns_to_types=self._columns_to_types,
            track_rows_processed=False,
        )

    def get_plan(self, plan_id: str) -> t.Optional[EvaluatablePlan]:
        row = fetchone(
            self.engine_adapter,
            exp.select("payload").from_(self.plans_table).where(self._filter(plan_id)),
        )
        return EvaluatablePlan.parse_raw(row[0]) if row else None

    def delete_plans(self, before_ts: int, keep: t.Collection[str]) -> None:
        """Deletes plans stored before `before_ts`, except those in `keep`."""
        where: exp.Condition = exp.column("created_ts") < exp.Literal.number(before_ts)
        if keep:
            where = where.and_(exp.column("plan_id").isin(*keep).not_())
        self.engine_adapter.delete_from(self.plans_table, where=where)

    def _filter(self, plan_id: str) -> exp.Expression:
        return exp.column("plan_id").eq(exp.Literal.string(plan_id))
