"""Add the interval lease tables, which concurrent runs and plans use to split work."""

from sqlglot import exp

from sqlmesh.utils.migration import index_text_type


def migrate_schemas(engine_adapter, schema, **kwargs):  # type: ignore
    leases_table = "_interval_leases"
    keys_table = "_interval_lease_keys"
    if schema:
        leases_table = f"{schema}.{leases_table}"
        keys_table = f"{schema}.{keys_table}"

    index_type = index_text_type(engine_adapter.dialect)
    engine_adapter.create_state_table(
        leases_table,
        {
            "id": exp.DataType.build(index_type),
            "lease_key": exp.DataType.build(index_type),
            "start_ts": exp.DataType.build("bigint"),
            "end_ts": exp.DataType.build("bigint"),
            "holder": exp.DataType.build(index_type),
            "kind": exp.DataType.build(index_type),
            "created_ts": exp.DataType.build("bigint"),
            "granted_ts": exp.DataType.build("bigint"),
            "expires_ts": exp.DataType.build("bigint"),
        },
        primary_key=("id",),
    )
    # One row per lease key, locked while a lease on that key is decided.
    engine_adapter.create_state_table(
        keys_table,
        {"lease_key": exp.DataType.build(index_type)},
        primary_key=("lease_key",),
    )


def migrate_rows(engine_adapter, schema, **kwargs):  # type: ignore
    pass
