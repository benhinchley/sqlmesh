"""Add the jobs tables, so a server's jobs outlive the process that ran them."""


def migrate_schemas(engine_adapter, schema, **kwargs):  # type: ignore
    from sqlmesh.core.state_sync.db.jobs import (
        job_events_columns_to_types,
        jobs_columns_to_types,
    )

    jobs_table = "_jobs"
    events_table = "_job_events"
    if schema:
        jobs_table = f"{schema}.{jobs_table}"
        events_table = f"{schema}.{events_table}"

    engine_adapter.create_state_table(
        jobs_table, jobs_columns_to_types(engine_adapter.dialect), primary_key=("id",)
    )
    engine_adapter.create_state_table(
        events_table,
        job_events_columns_to_types(engine_adapter.dialect),
        primary_key=("job_id", "idx"),
    )


def migrate_rows(engine_adapter, schema, **kwargs):  # type: ignore
    pass
