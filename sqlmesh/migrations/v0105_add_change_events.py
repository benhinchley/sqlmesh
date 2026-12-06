"""Add the change feed: one row per change to state, ordered by `seq`."""

from sqlglot import exp


def migrate_schemas(engine_adapter, schema, **kwargs):  # type: ignore
    from sqlmesh.core.state_sync.db.change_events import columns_to_types

    events_table = "_change_events"
    seq_table = "_change_event_seq"
    if schema:
        events_table = f"{schema}.{events_table}"
        seq_table = f"{schema}.{seq_table}"

    engine_adapter.create_state_table(
        events_table, columns_to_types(engine_adapter.dialect), primary_key=("seq",)
    )
    # A single row that writers lock to take the next `seq`.
    engine_adapter.create_state_table(seq_table, {"seq": exp.DataType.build("bigint")})


def migrate_rows(engine_adapter, schema, **kwargs):  # type: ignore
    pass
