"""Add the plans table, so units can read the plan they belong to from state."""

from sqlglot import exp

from sqlmesh.utils.migration import blob_text_type, index_text_type


def migrate_schemas(engine_adapter, schema, **kwargs):  # type: ignore
    plans_table = "_plans"
    if schema:
        plans_table = f"{schema}.{plans_table}"

    engine_adapter.create_state_table(
        plans_table,
        {
            "plan_id": exp.DataType.build(index_text_type(engine_adapter.dialect)),
            "environment_name": exp.DataType.build("text"),
            "created_ts": exp.DataType.build("bigint"),
            "payload": exp.DataType.build(blob_text_type(engine_adapter.dialect)),
        },
        primary_key=("plan_id",),
    )


def migrate_rows(engine_adapter, schema, **kwargs):  # type: ignore
    pass
