# SPDX-License-Identifier: Apache-2.0
"""The HTTP API of `sqlmesh server`, on FastAPI.

`create_app(service, meta)` serves one project. Every route but `/v1/meta` needs a bearer
token the service's `Authorizer` accepts. Mutating routes return a job at once; clients
follow it with `GET /v1/jobs/{id}/events`, an SSE stream that resumes from an event index.
"""

from __future__ import annotations

import asyncio
import json
import typing as t

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from sqlmesh.core import catalog, events
from sqlmesh.core.config import Config
from sqlmesh.core.service import warehouse
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.compile import RunRequest
from sqlmesh.core.service.auth import LOCAL, Action, AuthError, Identity
from sqlmesh.core.service.checks import PlanConflictError, PlanIntegrityError
from sqlmesh.core.service.jobs import Job
from sqlmesh.core.service.service import JanitorRequest, Service
from sqlmesh.core.snapshot.definition import SnapshotNameVersion
from sqlmesh.server.models import (
    ErrorBody,
    JanitorBody,
    MaxIntervalEndRequest,
    Meta,
    NodesExistRequest,
    SnapshotIdsRequest,
    SnapshotsByNamesRequest,
)
from sqlmesh.core.state_sync.db.change_events import ChangeFeedCursorExpired
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.pydantic import PydanticModel

EVENT_POLL_S = 1.0
"""How long one wait for a job's next event lasts before the stream checks the client."""
CHANGE_POLL_S = 1.0
"""How often a followed change feed reads state for new changes."""


def create_app(service: Service, meta: Meta, tests_config: t.Optional[Config] = None) -> FastAPI:
    app = FastAPI(title="SQLMesh server", version=meta.api_version)
    state = service.runtime.state_sync

    def identity(request: Request) -> Identity:
        header = request.headers.get("authorization", "")
        token = header[len("Bearer ") :] if header.startswith("Bearer ") else None
        return service.authorizer.authenticate(token)

    def allowed(action: Action, environment: t.Optional[str], who: Identity) -> None:
        service.authorizer.authorize(who, action, environment)

    def job_or_404(job_id: str) -> Job:
        job = service.get_job(job_id)
        if job is None:
            raise _NotFound(f"Job '{job_id}' was not found.")
        return job

    @app.exception_handler(AuthError)
    async def _auth_error(_: Request, e: AuthError) -> JSONResponse:
        return _error(401 if e.unauthenticated else 403, e)

    @app.exception_handler(PlanIntegrityError)
    async def _integrity_error(_: Request, e: PlanIntegrityError) -> JSONResponse:
        return _error(422, e)

    @app.exception_handler(PlanConflictError)
    async def _conflict_error(_: Request, e: PlanConflictError) -> JSONResponse:
        return _error(409, e)

    @app.exception_handler(ChangeFeedCursorExpired)
    async def _cursor_expired(_: Request, e: ChangeFeedCursorExpired) -> JSONResponse:
        return _error(410, e)

    @app.exception_handler(_NotFound)
    async def _not_found(_: Request, e: _NotFound) -> JSONResponse:
        return _error(404, e)

    @app.exception_handler(SQLMeshError)
    async def _sqlmesh_error(_: Request, e: SQLMeshError) -> JSONResponse:
        return _error(400, e)

    # Meta needs no token, so a client can check versions before it authenticates.
    @app.get("/v1/meta")
    def get_meta() -> Response:
        return _json(meta)

    # Planning reads.

    @app.get("/v1/state/environments")
    def get_environments(who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(state.get_environments())

    @app.get("/v1/state/environments-summary")
    def get_environments_summary(who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(state.get_environments_summary())

    @app.get("/v1/state/environments/{name}")
    def get_environment(name: str, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        env = state.get_environment(name)
        return _json(env)

    @app.get("/v1/state/environments/{name}/statements")
    def get_environment_statements(name: str, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(state.get_environment_statements(name))

    @app.post("/v1/state/snapshots:batchGet")
    def get_snapshots(body: SnapshotIdsRequest, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(list(state.get_snapshots(body.snapshot_ids).values()))

    @app.post("/v1/state/snapshots:exist")
    def snapshots_exist(body: SnapshotIdsRequest, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(list(state.snapshots_exist(body.snapshot_ids)))

    @app.post("/v1/state/snapshots:byNames")
    def get_snapshots_by_names(
        body: SnapshotsByNamesRequest, who: Identity = Depends(identity)
    ) -> Response:
        allowed("read", None, who)
        found = state.get_snapshots_by_names(
            body.names, current_ts=body.current_ts, exclude_expired=body.exclude_expired
        )
        return _json(list(found))

    @app.post("/v1/state/intervals:batchGet")
    def get_intervals(
        body: t.List[SnapshotNameVersion], who: Identity = Depends(identity)
    ) -> Response:
        """Intervals by name and version, for clients refreshing snapshots they hold."""
        allowed("read", None, who)
        return _json(state.get_snapshot_intervals(body))

    @app.post("/v1/state/nodes:exist")
    def nodes_exist(body: NodesExistRequest, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(sorted(state.nodes_exist(body.names, body.exclude_external)))

    @app.post("/v1/state/max-interval-end")
    def max_interval_end_per_model(
        body: MaxIntervalEndRequest, who: Identity = Depends(identity)
    ) -> Response:
        allowed("read", None, who)
        return _json(
            state.max_interval_end_per_model(
                body.environment,
                set(body.models) if body.models is not None else None,
                body.ensure_finalized_snapshots,
            )
        )

    @app.get("/v1/state/versions")
    def get_versions(who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(state.get_versions(validate=False))

    # Jobs.

    @app.post("/v1/plans")
    async def submit_plan(request: Request, who: Identity = Depends(identity)) -> Response:
        plan = EvaluatablePlan.parse_raw(await request.body())
        job = await asyncio.to_thread(service.submit_plan, plan, who)
        return _json(job.info, status_code=202)

    @app.post("/v1/runs")
    def submit_run(body: RunRequest, who: Identity = Depends(identity)) -> Response:
        return _json(service.submit_run(body, who).info, status_code=202)

    @app.post("/v1/janitor")
    def submit_janitor(body: JanitorBody, who: Identity = Depends(identity)) -> Response:
        request = JanitorRequest(body.ignore_ttl, body.force_delete, body.environment)
        return _json(service.submit_janitor(request, who).info, status_code=202)

    @app.post("/v1/environments/{name}:invalidate")
    def invalidate_environment(
        name: str, sync: bool = False, who: Identity = Depends(identity)
    ) -> Response:
        """Expires the environment now. With `sync`, also runs a janitor pass for it as a job
        and returns that job; otherwise the next janitor pass drops its views."""
        allowed("apply", name, who)
        state.invalidate_environment(name)
        if not sync:
            return _json(None)
        request = JanitorRequest(environment=name)
        job = service.submit_janitor(request, LOCAL)
        return _json(job.info, status_code=202)

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(job_or_404(job_id).info)

    @app.get("/v1/jobs/{job_id}/units")
    def get_job_units(job_id: str, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(list(job_or_404(job_id).units.values()))

    @app.post("/v1/jobs/{job_id}:cancel")
    def cancel_job(job_id: str, who: Identity = Depends(identity)) -> Response:
        job = job_or_404(job_id)
        allowed("apply" if job.info.environment else "admin", job.info.environment, who)
        job.cancel()
        return _json(job.info)

    @app.get("/v1/jobs/{job_id}/events")
    async def job_events(
        job_id: str, request: Request, after: int = 0, who: Identity = Depends(identity)
    ) -> StreamingResponse:
        """Each event as an SSE message whose `id` is its index, ending after the job's
        `JobFinished`. Reconnect with `after` (or `Last-Event-ID`) to resume."""
        allowed("read", None, who)
        job = job_or_404(job_id)
        last_event_id = request.headers.get("last-event-id")
        start = int(last_event_id) + 1 if last_event_id else after

        async def stream() -> t.AsyncIterator[str]:
            index = start
            while True:
                batch = await asyncio.to_thread(job.wait, index, EVENT_POLL_S)
                for event in batch:
                    yield f"id: {index}\nevent: event\ndata: {event.json()}\n\n"
                    index += 1
                    if isinstance(event, events.JobFinished):
                        return
                if await request.is_disconnected():
                    return

        return StreamingResponse(stream(), media_type="text/event-stream")

    # Warehouse reads and unit tests, for clients without warehouse credentials.

    @app.post("/v1/query/fetchdf")
    async def fetchdf(body: warehouse.FetchRequest, who: Identity = Depends(identity)) -> Response:
        allowed("query", None, who)
        return _json(await asyncio.to_thread(warehouse.fetch, service.runtime, body))

    @app.post("/v1/query/evaluate")
    async def evaluate(request: Request, who: Identity = Depends(identity)) -> Response:
        allowed("query", None, who)
        body = warehouse.EvaluateRequest.parse_raw(await request.body())
        return _json(await asyncio.to_thread(warehouse.evaluate, service.runtime, body))

    @app.post("/v1/table-diff")
    async def table_diff(
        body: warehouse.TableDiffRequest, who: Identity = Depends(identity)
    ) -> Response:
        allowed("query", None, who)
        return _json(await asyncio.to_thread(warehouse.table_diff, service.runtime, body))

    @app.post("/v1/tests")
    async def run_tests(request: Request, who: Identity = Depends(identity)) -> Response:
        """Runs unit tests on this server's test connection as a job; its result is a
        `TestsResult`."""
        allowed("test", None, who)
        if tests_config is None:
            raise SQLMeshError("This server does not run unit tests.")
        config = tests_config
        body = warehouse.TestsRequest.parse_raw(await request.body())
        job = service.submit(
            "tests", lambda _: warehouse.run_tests(config, body).dict(), identity=who
        )
        return _json(job.info, status_code=202)

    # Read APIs over what SQLMesh deployed, for other tools.

    @app.get("/v1/environments/{name}/tables")
    def environment_tables(name: str, who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(catalog.environment_tables(state, name))

    @app.get("/v1/catalog/models")
    def catalog_models(environment: str = "prod", who: Identity = Depends(identity)) -> Response:
        allowed("read", None, who)
        return _json(catalog.deployed_models(state, environment))

    @app.get("/v1/catalog/models/{name:path}")
    def catalog_model(
        name: str, environment: str = "prod", who: Identity = Depends(identity)
    ) -> Response:
        allowed("read", None, who)
        return _json(catalog.deployed_model(state, name, environment))

    @app.get("/v1/catalog/lineage/{name:path}")
    def catalog_lineage(
        name: str,
        environment: str = "prod",
        column: t.Optional[str] = None,
        who: Identity = Depends(identity),
    ) -> Response:
        allowed("read", None, who)
        return _json(catalog.model_lineage(state, name, environment, column))

    @app.get("/v1/events")
    async def change_events(
        request: Request,
        after: int = 0,
        follow: bool = True,
        who: Identity = Depends(identity),
    ) -> StreamingResponse:
        """The project's change feed as SSE, each message's `id` its `seq`. Resume with
        `after` (or `Last-Event-ID`). With `follow=false` the stream ends once caught up."""
        allowed("read", None, who)
        last_event_id = request.headers.get("last-event-id")
        cursor = int(last_event_id) if last_event_id else after

        # Read before streaming, so an expired cursor is a 410 rather than a cut-off stream.
        first = await asyncio.to_thread(state.get_change_events, cursor)

        async def stream() -> t.AsyncIterator[str]:
            position = cursor
            batch = first
            while True:
                for change in batch:
                    yield f"id: {change.seq}\nevent: change\ndata: {change.json()}\n\n"
                    position = change.seq
                if not batch:
                    if not follow:
                        return
                    if await request.is_disconnected():
                        return
                    await asyncio.sleep(CHANGE_POLL_S)
                batch = await asyncio.to_thread(state.get_change_events, position)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


class _NotFound(SQLMeshError):
    pass


def _json(content: t.Any, status_code: int = 200) -> Response:
    """Encodes SQLMesh models with their own JSON encoders, which `json.dumps` lacks."""
    return Response(
        content=_encode(content), status_code=status_code, media_type="application/json"
    )


def _encode(value: t.Any) -> str:
    if isinstance(value, PydanticModel):
        return value.json()
    if isinstance(value, (list, tuple, set)):
        return "[" + ",".join(_encode(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{json.dumps(str(k))}:{_encode(v)}" for k, v in value.items()) + "}"
    return json.dumps(value)


def _error(status_code: int, e: Exception) -> JSONResponse:
    body = ErrorBody(error_type=type(e).__name__, message=str(e))
    return JSONResponse(status_code=status_code, content=body.dict())
