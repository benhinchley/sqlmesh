import threading
import time
import typing as t
from pathlib import Path

import httpx
import pytest

from sqlmesh.core.config import Config, DuckDBConnectionConfig, GatewayConfig, ModelDefaultsConfig
from sqlmesh.core.config.server import ServerConfig
from sqlmesh.core.context import Context
from sqlmesh.core.service.auth import AuthConfig, PolicyRule, TokenSource
from sqlmesh.server.client import RemoteServerClient
from sqlmesh.utils.errors import SQLMeshError

pytestmark = pytest.mark.slow

uvicorn = pytest.importorskip("uvicorn")

CI_TOKEN = "ci-secret"
DEV_TOKEN = "dev-secret"


class _Server:
    def __init__(self, app: t.Any):
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        )
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        while not self.server.started:
            time.sleep(0.05)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    def __exit__(self, *args: t.Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


def _server_config(db: Path) -> Config:
    # The server's config: a warehouse and state, the runner, and auth. No model paths.
    return Config(
        gateways={"main": GatewayConfig(connection=DuckDBConnectionConfig(database=str(db)))},
        default_gateway="main",
        model_defaults=ModelDefaultsConfig(dialect="duckdb"),
        server=ServerConfig(
            auth=AuthConfig(
                tokens={
                    "ci": TokenSource(env="TEST_CI_TOKEN"),
                    "dev": TokenSource(env="TEST_DEV_TOKEN"),
                },
                policy=[
                    PolicyRule(environments=["prod"], allow=["ci"]),
                    PolicyRule(environments=["pr_*", "dev_*"], allow=["ci", "dev"]),
                ],
                admins=["ci"],
            )
        ),
    )


def _client_context(project: Path, url: str, token: str) -> Context:
    from examples.sushi.config import before_all  # type: ignore

    # The client's config has no gateway credentials: only where the server is and a token.
    config = Config(
        model_defaults=ModelDefaultsConfig(dialect="duckdb"),
        before_all=before_all,
        server=ServerConfig(url=url, token=token),
    )
    return Context(paths=project, config=config)


@pytest.fixture
def server_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> t.Iterator[str]:
    from sqlmesh.server.main import create_app

    monkeypatch.setenv("TEST_CI_TOKEN", CI_TOKEN)
    monkeypatch.setenv("TEST_DEV_TOKEN", DEV_TOKEN)
    app = create_app(_server_config(tmp_path / "warehouse.duckdb"))
    with _Server(app) as url:
        yield url


def test_ci_token_plans_and_applies_a_pr_environment(
    server_url: str, copy_to_temp_path: t.Callable, tmp_path: Path
) -> None:
    project = copy_to_temp_path("examples/sushi")[0]

    # CI deploys prod first; a PR then gets its own environment from the same server.
    ci = _client_context(project, server_url, CI_TOKEN)
    ci.plan("prod", auto_apply=True, no_prompts=True, skip_tests=True)

    (project / "models" / "customers.sql").write_text(
        (project / "models" / "customers.sql")
        .read_text()
        .replace("WHERE o.customer_id > 0", "WHERE o.customer_id > 1", 1)
    )
    pr = _client_context(project, server_url, CI_TOKEN)
    plan = pr.plan("pr_42", auto_apply=True, no_prompts=True, skip_tests=True)
    assert plan.directly_modified

    remote = RemoteServerClient(server_url, CI_TOKEN)
    env = remote.state_reader.get_environment("pr_42")
    assert env and env.finalized_ts and env.plan_id == plan.plan_id

    # The PR's views exist in the server's warehouse, which the client never connected to.
    import duckdb

    with duckdb.connect(str(tmp_path / "warehouse.duckdb")) as conn:
        rows = conn.execute("SELECT COUNT(*) FROM sushi__pr_42.customers").fetchone()
    assert rows and rows[0] > 0
    assert pr._remote is not None and pr._state_sync is None


def test_server_refuses_without_a_valid_token_or_policy(
    server_url: str, copy_to_temp_path: t.Callable
) -> None:
    project = copy_to_temp_path("examples/sushi")[0]

    response = httpx.get(f"{server_url}/v1/state/environments")
    assert response.status_code == 401
    response = httpx.get(
        f"{server_url}/v1/state/environments", headers={"authorization": "Bearer nope"}
    )
    assert response.status_code == 401
    assert httpx.get(f"{server_url}/v1/meta").status_code == 200

    dev = _client_context(project, server_url, DEV_TOKEN)
    with pytest.raises(SQLMeshError, match="may not apply environment 'prod'"):
        dev.plan("prod", auto_apply=True, no_prompts=True, skip_tests=True)
    assert RemoteServerClient(server_url, CI_TOKEN).state_reader.get_environment("prod") is None


def test_tampered_plan_is_rejected_over_http(
    server_url: str, copy_to_temp_path: t.Callable
) -> None:
    import json

    project = copy_to_temp_path("examples/sushi")[0]
    ci = _client_context(project, server_url, CI_TOKEN)
    payload = json.loads(ci.plan("pr_1", no_prompts=True, skip_tests=True).to_evaluatable().json())
    customers = next(s for s in payload["new_snapshots"] if s["name"].endswith('"customers"'))
    customers["node"]["query"]["sql"] = "SELECT 1 AS customer_id"

    response = httpx.post(
        f"{server_url}/v1/plans",
        content=json.dumps(payload),
        headers={"authorization": f"Bearer {CI_TOKEN}", "content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["error_type"] == "PlanIntegrityError"


def test_job_events_resume_and_units_report_results(
    server_url: str, copy_to_temp_path: t.Callable
) -> None:
    from sqlmesh.core import events

    project = copy_to_temp_path("examples/sushi")[0]
    ci = _client_context(project, server_url, CI_TOKEN)
    evaluatable = ci.plan("pr_7", no_prompts=True, skip_tests=True).to_evaluatable()

    remote = RemoteServerClient(server_url, CI_TOKEN)
    first: t.List[events.Event] = []
    info = remote.apply(evaluatable, first.append)
    assert info.status == "succeeded"

    # A client that reattaches from event 5 sees exactly the rest of the stream.
    rest: t.List[events.Event] = []
    remote.follow(info.id, rest.append, after=5)
    assert rest == first[5:]

    units = remote.units(info.id)
    evaluated = [u for u in units if u.unit_kind == "evaluate_snapshot"]
    assert evaluated and all(u.status == "done" and u.batches for u in evaluated)
    assert all(b.duration_ms is not None for u in evaluated for b in u.batches)


def test_jobs_outlive_a_server_restart(
    tmp_path: Path, copy_to_temp_path: t.Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlmesh.core import events
    from sqlmesh.server.main import create_app

    monkeypatch.setenv("TEST_CI_TOKEN", CI_TOKEN)
    monkeypatch.setenv("TEST_DEV_TOKEN", DEV_TOKEN)
    config = _server_config(tmp_path / "warehouse.duckdb")
    project = copy_to_temp_path("examples/sushi")[0]

    with _Server(create_app(config)) as url:
        ci = _client_context(project, url, CI_TOKEN)
        evaluatable = ci.plan("pr_8", no_prompts=True, skip_tests=True).to_evaluatable()
        remote = RemoteServerClient(url, CI_TOKEN)
        before: t.List[events.Event] = []
        info = remote.apply(evaluatable, before.append)
        units = remote.units(info.id)
    assert info.status == "succeeded" and units and before

    # A new server process on the same state answers for the job the old one ran.
    with _Server(create_app(config)) as url:
        remote = RemoteServerClient(url, CI_TOKEN)
        assert remote.job(info.id) == info
        assert remote.units(info.id) == units
        rest: t.List[events.Event] = []
        remote.follow(info.id, rest.append, after=3)
        assert rest == before[3:]


def test_a_job_cut_off_by_a_restart_is_failed(tmp_path: Path) -> None:
    from sqlmesh.core import events
    from sqlmesh.core.runner import Runtime
    from sqlmesh.core.service.jobs import Job, JobInfo
    from sqlmesh.core.service.auth import Identity
    from sqlmesh.core.service.service import JanitorRequest
    from sqlmesh.server.main import create_service

    config = _server_config(tmp_path / "warehouse.duckdb")
    runtime = Runtime.from_config(config)
    runtime.state_sync.migrate()
    store = runtime.state_sync.job_state  # type: ignore

    # What a server leaves behind when it stops mid-job: a running job and its first event.
    job = Job("plan", "ci", environment="pr_9", store=store)
    job.start()
    job.record(events.Log(level="success", message="started"))

    assert [j.id for j in store.unfinished()] == [job.id]

    service = create_service(config, runtime=runtime)
    restored = service.get_job(job.id)
    assert restored and restored.info.status == "failed"
    assert restored.info.error_type == "ServerRestarted" and restored.info.finished_ts

    # The restart is one more event on the job's stream, and the projection follows it.
    assert restored.events[:-1] == job.events
    assert isinstance(restored.events[-1], events.JobFinished)
    assert store.unfinished() == []
    (projected,) = runtime.state_sync.engine_adapter.fetchone(  # type: ignore
        "SELECT info FROM sqlmesh._jobs WHERE id = '" + job.id + "'"
    )
    assert JobInfo.parse_raw(projected) == restored.info

    # The server's janitor prunes it once it is past the history TTL; ignoring the TTL here.
    janitor = service.submit_janitor(JanitorRequest(ignore_ttl=True), Identity(name="ci"))
    while not janitor.info.done:
        time.sleep(0.05)
    assert janitor.info.status == "succeeded"
    assert service.get_job(job.id) is None


def test_client_refuses_a_server_on_another_version(server_url: str, monkeypatch) -> None:
    import sqlmesh._version

    monkeypatch.setattr(sqlmesh._version, "__version__", "999.0.0")
    with pytest.raises(SQLMeshError, match="same SQLMesh version"):
        RemoteServerClient(server_url, CI_TOKEN).check_version()


def test_server_does_not_use_context() -> None:
    # `import sqlmesh` loads the Context module for its public API, so check what the server
    # and service code import rather than what is loaded.
    import ast

    import sqlmesh

    root = Path(sqlmesh.__file__).parent
    files = [*(root / "server").glob("*.py"), *(root / "core" / "service").glob("*.py")]
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = {a.name for a in node.names}
                assert node.module != "sqlmesh.core.context", path
                assert not (node.module == "sqlmesh" and "Context" in names), path


def test_change_feed_over_http_resumes_from_a_cursor(
    server_url: str, copy_to_temp_path: t.Callable
) -> None:
    project = copy_to_temp_path("examples/sushi")[0]
    remote = RemoteServerClient(server_url, CI_TOKEN)
    assert list(remote.changes()) == []

    ci = _client_context(project, server_url, CI_TOKEN)
    plan = ci.plan("pr_9", auto_apply=True, no_prompts=True, skip_tests=True)

    changes = list(remote.changes())
    assert changes[-1].kind == "environment_finalized"
    assert changes[-1].environment == "pr_9" and changes[-1].plan_id == plan.plan_id
    middle = changes[len(changes) // 2].seq
    assert list(remote.changes(after=middle)) == [c for c in changes if c.seq > middle]


def test_change_feed_refuses_a_cursor_into_pruned_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlmesh.core.runner import Runtime
    from sqlmesh.core.state_sync.db.change_events import ChangeFeedCursorExpired
    from sqlmesh.server.main import create_app
    from sqlmesh.utils.date import now_timestamp

    monkeypatch.setenv("TEST_CI_TOKEN", CI_TOKEN)
    monkeypatch.setenv("TEST_DEV_TOKEN", DEV_TOKEN)
    config = _server_config(tmp_path / "warehouse.duckdb")
    runtime = Runtime.from_config(config)
    runtime.state_sync.migrate()
    state = runtime.state_sync
    for name in ("dev_a", "dev_b"):
        state.invalidate_environment(name)

    with _Server(create_app(config, runtime=runtime)) as url:
        remote = RemoteServerClient(url, CI_TOKEN)
        first, last = [c.seq for c in remote.changes()]
        state.prune_history(now_timestamp() + 1)

        # A consumer at the latest cursor carries on; one behind the pruning is told to resync.
        assert list(remote.changes(after=last)) == []
        with pytest.raises(ChangeFeedCursorExpired, match="pruned"):
            list(remote.changes(after=first))


def test_read_apis_serve_tables_freshness_catalog_and_lineage(
    server_url: str, copy_to_temp_path: t.Callable
) -> None:
    project = copy_to_temp_path("examples/sushi")[0]
    _client_context(project, server_url, CI_TOKEN).plan(
        "prod", auto_apply=True, no_prompts=True, skip_tests=True
    )
    remote = RemoteServerClient(server_url, CI_TOKEN)

    # Names carry the server's default catalog: its DuckDB file is warehouse.duckdb.
    catalog = remote.meta().default_catalogs["main"]
    assert catalog == "warehouse"

    def fqn(name: str) -> str:
        return ".".join(f'"{p}"' for p in [catalog, *name.split(".")])

    tables = {t.name: t for t in remote.environment_tables("prod")}
    orders = tables[fqn("sushi.orders")]
    assert orders.view == f"{catalog}.sushi.orders"
    assert orders.table.startswith(f"{catalog}.sqlmesh__sushi.sushi__orders__")
    assert orders.interval_end and orders.last_altered_ts and orders.missing_intervals == 0

    customers = remote.model(fqn("sushi.customers"))
    assert customers.owner == "jen" and customers.kind == "FULL"
    assert [c.name for c in customers.columns] == ["customer_id", "status", "zip"]
    assert customers.environments.keys() == {"prod"} and customers.sql
    assert remote.model("sushi.customers").name == customers.name
    # Models without a table of their own (external, embedded) are in the catalog too.
    models = {m.name: m for m in remote.models()}
    assert set(tables) < set(models)
    assert {models[n].kind for n in set(models) - set(tables)} == {"EXTERNAL", "EMBEDDED"}

    lineage = remote.lineage("sushi.customers", column="zip")
    assert fqn("sushi.orders") in lineage.upstream
    assert fqn("sushi.active_customers") in lineage.downstream
    assert lineage.columns == {fqn("raw.demographics"): {"zip": []}}


def test_warehouse_reads_go_through_the_server(
    server_url: str, copy_to_temp_path: t.Callable
) -> None:
    project = copy_to_temp_path("examples/sushi")[0]
    ci = _client_context(project, server_url, CI_TOKEN)
    ci.plan("prod", auto_apply=True, no_prompts=True, skip_tests=True)
    remote = RemoteServerClient(server_url, CI_TOKEN)

    df = ci.fetchdf("SELECT COUNT(*) AS n FROM sushi.customers")
    assert df["n"][0] > 0

    evaluated = ci.evaluate("sushi.customers", "2023-01-01", "2023-01-02", "2023-01-02", limit=3)
    assert list(evaluated.columns) == ["customer_id", "status", "zip"] and len(evaluated) <= 3

    with pytest.raises(SQLMeshError, match="Only queries"):
        remote.fetchdf("DROP TABLE sushi.customers")

    from sqlmesh.core.service.warehouse import TableDiffRequest

    diff = remote.table_diff(
        TableDiffRequest(source="sushi.customers", target="sushi.customers", on=["customer_id"])
    )
    assert not diff.added_columns and not diff.removed_columns
    assert diff.stats["join_count"] == df["n"][0]


def test_remote_test_connection_runs_unit_tests_on_the_server(
    tmp_path: Path, copy_to_temp_path: t.Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlmesh.server.main import create_app

    monkeypatch.setenv("TEST_CI_TOKEN", CI_TOKEN)
    monkeypatch.setenv("TEST_DEV_TOKEN", DEV_TOKEN)
    config = _server_config(tmp_path / "warehouse.duckdb")
    assert config.server
    config.server.run_tests = True  # as if its test connection were Snowflake
    project = copy_to_temp_path("examples/sushi")[0]
    calls: t.List[str] = []

    import sqlmesh.core.service.warehouse as warehouse

    real = warehouse.run_tests
    monkeypatch.setattr(
        warehouse, "run_tests", lambda *a, **k: calls.append("server") or real(*a, **k)
    )
    with _Server(create_app(config)) as url:
        result = _client_context(project, url, CI_TOKEN).test()
    assert calls == ["server"]
    assert result.testsRun > 0 and result.wasSuccessful()


def test_local_test_connection_runs_unit_tests_on_the_client(
    server_url: str, copy_to_temp_path: t.Callable, mocker
) -> None:
    project = copy_to_temp_path("examples/sushi")[0]
    on_server = mocker.patch("sqlmesh.server.client.RemoteServerClient.run_tests")
    result = _client_context(project, server_url, CI_TOKEN).test()
    assert result.testsRun > 0 and result.wasSuccessful()
    on_server.assert_not_called()
