# SPDX-License-Identifier: Apache-2.0
"""The client of `sqlmesh server`: an HTTP `StateReader` to plan with, and a `ServerClient`
that submits plans and runs and follows their jobs.

`Context` uses it when its config has `server: { url: ... }`. The client then needs only a
server token: no state connection and no warehouse credentials.
"""

from __future__ import annotations

import logging
import time
import typing as t
from urllib.parse import quote

import httpx

from sqlmesh.core import events
from sqlmesh.core.catalog import Lineage, ModelInfo, TableInfo
from sqlmesh.core.environment import Environment, EnvironmentStatements, EnvironmentSummary
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.compile import RunRequest
from sqlmesh.core.service import warehouse
from sqlmesh.core.service.jobs import JobInfo, UnitRecord
from sqlmesh.core.service.service import JanitorRequest
from sqlmesh.core.service.transport import ServerClient
from sqlmesh.core.snapshot import Snapshot, SnapshotId, SnapshotIdAndVersion, SnapshotIdLike
from sqlmesh.core.snapshot.definition import SnapshotIntervals, SnapshotNameVersion
from sqlmesh.core.state_sync.base import StateReader, Versions
from sqlmesh.core.state_sync.db.change_events import ChangeEvent, ChangeFeedCursorExpired
from sqlmesh.server import API_VERSION
from sqlmesh.server.models import Meta
from sqlmesh.utils import CorrelationId, major_minor
from sqlmesh.utils.errors import (
    CircuitBreakerError,
    ConflictingPlanError,
    PlanError,
    SQLMeshError,
)

if t.TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

RECONNECT_DELAY_S = 1.0


class ServerError(SQLMeshError):
    """The server refused a request or a job failed. `error_type` is the server-side type."""

    def __init__(self, message: str, error_type: str = "", status_code: t.Optional[int] = None):
        self.error_type = error_type
        self.status_code = status_code
        super().__init__(message)


class _Http:
    def __init__(self, url: str, token: t.Optional[str], timeout_s: float):
        headers = {"authorization": f"Bearer {token}"} if token else {}
        self.client = httpx.Client(base_url=url.rstrip("/"), headers=headers, timeout=timeout_s)

    def get(self, path: str, **params: t.Any) -> t.Any:
        return self._check(self.client.get(path, params=params or None)).json()

    def post(self, path: str, body: t.Any = None, content: t.Optional[str] = None) -> t.Any:
        if content is not None:
            response = self.client.post(
                path, content=content, headers={"content-type": "application/json"}
            )
        else:
            response = self.client.post(path, json=body)
        return self._check(response).json()

    def stream(self, path: str, **params: t.Any) -> t.ContextManager[httpx.Response]:
        return self.client.stream("GET", path, params=params, timeout=None)

    @staticmethod
    def _check(response: httpx.Response) -> httpx.Response:
        if response.is_success:
            return response
        try:
            body = response.json()
            raise _error(
                body.get("error_type", ""), body.get("message", response.text), response.status_code
            )
        except ValueError:
            raise ServerError(response.text, status_code=response.status_code)


def _error(error_type: str, message: str, status_code: t.Optional[int] = None) -> SQLMeshError:
    """The client-side error for a server error type, so callers can catch the same types."""
    known: t.Dict[str, t.Type[SQLMeshError]] = {
        "PlanError": PlanError,
        "ConflictingPlanError": ConflictingPlanError,
        "PlanConflictError": ConflictingPlanError,
        "CircuitBreakerError": CircuitBreakerError,
        "ChangeFeedCursorExpired": ChangeFeedCursorExpired,
    }
    if error_type in known:
        return known[error_type](message)
    return ServerError(message, error_type=error_type, status_code=status_code)


class HttpStateReader(StateReader):
    """The state reads a client plans with, served by `sqlmesh server`."""

    def __init__(self, http: _Http):
        self._http = http

    def get_environment(self, environment: str) -> t.Optional[Environment]:
        data = self._http.get(f"/v1/state/environments/{environment}")
        return Environment.parse_obj(data) if data else None

    def get_environments(self) -> t.List[Environment]:
        return [Environment.parse_obj(e) for e in self._http.get("/v1/state/environments")]

    def get_environments_summary(self) -> t.List[EnvironmentSummary]:
        return [
            EnvironmentSummary.parse_obj(e)
            for e in self._http.get("/v1/state/environments-summary")
        ]

    def get_environment_statements(self, environment: str) -> t.List[EnvironmentStatements]:
        return [
            EnvironmentStatements.parse_obj(s)
            for s in self._http.get(f"/v1/state/environments/{environment}/statements")
        ]

    def get_snapshots(
        self, snapshot_ids: t.Iterable[SnapshotIdLike]
    ) -> t.Dict[SnapshotId, Snapshot]:
        ids = _ids(snapshot_ids)
        if not ids:
            return {}
        data = self._http.post("/v1/state/snapshots:batchGet", {"snapshot_ids": ids})
        snapshots = [Snapshot.parse_obj(s) for s in data]
        return {s.snapshot_id: s for s in snapshots}

    def snapshots_exist(self, snapshot_ids: t.Iterable[SnapshotIdLike]) -> t.Set[SnapshotId]:
        ids = _ids(snapshot_ids)
        if not ids:
            return set()
        data = self._http.post("/v1/state/snapshots:exist", {"snapshot_ids": ids})
        return {SnapshotId.parse_obj(s) for s in data}

    def get_snapshots_by_names(
        self,
        snapshot_names: t.Iterable[str],
        current_ts: t.Optional[int] = None,
        exclude_expired: bool = True,
    ) -> t.Set[SnapshotIdAndVersion]:
        data = self._http.post(
            "/v1/state/snapshots:byNames",
            {
                "names": list(snapshot_names),
                "current_ts": current_ts,
                "exclude_expired": exclude_expired,
            },
        )
        return {SnapshotIdAndVersion.parse_obj(s) for s in data}

    def get_snapshot_intervals(
        self, snapshots: t.Collection[SnapshotNameVersion]
    ) -> t.List[SnapshotIntervals]:
        if not snapshots:
            return []
        body = [{"name": s.name, "version": s.version} for s in snapshots]
        return [
            SnapshotIntervals.parse_obj(i)
            for i in self._http.post("/v1/state/intervals:batchGet", body)
        ]

    def refresh_snapshot_intervals(self, snapshots: t.Collection[Snapshot]) -> t.List[Snapshot]:
        if not snapshots:
            return []
        intervals = self.get_snapshot_intervals(
            [SnapshotNameVersion(name=s.name, version=s.version) for s in snapshots if s.version]
        )
        for s in snapshots:
            s.intervals = []
            s.dev_intervals = []
        return Snapshot.hydrate_with_intervals_by_version(snapshots, intervals)

    def nodes_exist(self, names: t.Iterable[str], exclude_external: bool = False) -> t.Set[str]:
        data = self._http.post(
            "/v1/state/nodes:exist", {"names": list(names), "exclude_external": exclude_external}
        )
        return set(data)

    def max_interval_end_per_model(
        self,
        environment: str,
        models: t.Optional[t.Set[str]] = None,
        ensure_finalized_snapshots: bool = False,
    ) -> t.Dict[str, int]:
        return self._http.post(
            "/v1/state/max-interval-end",
            {
                "environment": environment,
                "models": sorted(models) if models is not None else None,
                "ensure_finalized_snapshots": ensure_finalized_snapshots,
            },
        )

    def get_plan(self, plan_id: str) -> t.Optional[EvaluatablePlan]:
        raise NotImplementedError("Clients do not read stored plans.")

    def get_expired_snapshots(self, *args: t.Any, **kwargs: t.Any) -> t.Any:
        raise NotImplementedError("The janitor runs on the server.")

    def get_expired_environments(self, *args: t.Any, **kwargs: t.Any) -> t.Any:
        raise NotImplementedError("The janitor runs on the server.")

    def _get_versions(self) -> Versions:
        return Versions.parse_obj(self._http.get("/v1/state/versions"))

    def recycle(self) -> None:
        pass

    def close(self) -> None:
        self._http.client.close()

    def state_type(self) -> str:
        return "server"


class RemoteServerClient(ServerClient):
    """Talks to `sqlmesh server`. Mutating calls submit a job and follow its events until it
    finishes, reconnecting from the last event seen if the stream drops."""

    def __init__(self, url: str, token: t.Optional[str] = None, timeout_s: float = 60.0):
        self.url = url
        self._http = _Http(url, token, timeout_s)
        self._state = HttpStateReader(self._http)

    @property
    def state_reader(self) -> StateReader:
        return self._state

    def meta(self) -> Meta:
        return Meta.parse_obj(self._http.get("/v1/meta"))

    def check_version(self) -> Meta:
        """Refuses a server on another API version or SQLMesh minor version."""
        from sqlmesh._version import __version__

        meta = self.meta()
        if meta.api_version != API_VERSION:
            raise SQLMeshError(
                f"Server at {self.url} speaks API version {meta.api_version}; this client "
                f"speaks {API_VERSION}."
            )
        if major_minor(meta.sqlmesh_version) != major_minor(__version__):
            raise SQLMeshError(
                f"Server at {self.url} runs SQLMesh {meta.sqlmesh_version}; this client runs "
                f"{__version__}. Client and server must run the same SQLMesh version."
            )
        return meta

    def apply(
        self,
        plan: EvaluatablePlan,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> JobInfo:
        info = JobInfo.parse_obj(self._http.post("/v1/plans", content=plan.json()))
        return self.follow(info.id, observer, circuit_breaker)

    def run(
        self,
        request: RunRequest,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
        correlation_id: t.Optional[CorrelationId] = None,
    ) -> JobInfo:
        info = JobInfo.parse_obj(self._http.post("/v1/runs", content=request.json()))
        return self.follow(info.id, observer, circuit_breaker)

    def janitor(self, request: JanitorRequest, observer: events.Observer) -> JobInfo:
        info = JobInfo.parse_obj(self._http.post("/v1/janitor", request._asdict()))
        return self.follow(info.id, observer)

    def changes(self, after: int = 0, follow: bool = False) -> t.Iterator[ChangeEvent]:
        """The project's change feed after cursor `after`. With `follow`, waits for new changes
        and reconnects from the last one seen if the stream drops."""
        cursor = after
        while True:
            try:
                with self._http.stream("/v1/events", after=cursor, follow=follow) as response:
                    if not response.is_success:
                        response.read()
                        _Http._check(response)
                    for _, data, _ in _sse(response.iter_lines()):
                        change = ChangeEvent.parse_raw(data)
                        cursor = change.seq
                        yield change
                if not follow:
                    return
            except httpx.TransportError as ex:
                if not follow:
                    raise
                logger.info("Lost the change feed, reconnecting", exc_info=ex)
                time.sleep(RECONNECT_DELAY_S)

    def fetchdf(self, sql: str, gateway: t.Optional[str] = None, limit: int = 1000) -> pd.DataFrame:
        body = warehouse.FetchRequest(sql=sql, gateway=gateway, limit=limit)
        return warehouse.Frame.parse_obj(
            self._http.post("/v1/query/fetchdf", content=body.json())
        ).to_df()

    def evaluate(self, request: warehouse.EvaluateRequest) -> pd.DataFrame:
        return warehouse.Frame.parse_obj(
            self._http.post("/v1/query/evaluate", content=request.json())
        ).to_df()

    def table_diff(self, request: warehouse.TableDiffRequest) -> warehouse.TableDiffResult:
        return warehouse.TableDiffResult.parse_obj(
            self._http.post("/v1/table-diff", content=request.json())
        )

    def run_tests(
        self, request: warehouse.TestsRequest, observer: t.Optional[events.Observer] = None
    ) -> warehouse.TestsResult:
        """Runs unit tests on the server's test connection and waits for their result."""
        info = JobInfo.parse_obj(self._http.post("/v1/tests", content=request.json()))
        info = self.follow(info.id, observer or (lambda _: None))
        assert info.result is not None
        return warehouse.TestsResult.parse_obj(info.result)

    def environment_tables(self, environment: str) -> t.List[TableInfo]:
        return [
            TableInfo.parse_obj(t) for t in self._http.get(f"/v1/environments/{environment}/tables")
        ]

    def models(self, environment: str = "prod") -> t.List[ModelInfo]:
        return [
            ModelInfo.parse_obj(m)
            for m in self._http.get("/v1/catalog/models", environment=environment)
        ]

    def model(self, name: str, environment: str = "prod") -> ModelInfo:
        return ModelInfo.parse_obj(
            self._http.get(f"/v1/catalog/models/{quote(name, safe='')}", environment=environment)
        )

    def lineage(
        self, name: str, environment: str = "prod", column: t.Optional[str] = None
    ) -> Lineage:
        params: t.Dict[str, t.Any] = {"environment": environment}
        if column is not None:
            params["column"] = column
        return Lineage.parse_obj(
            self._http.get(f"/v1/catalog/lineage/{quote(name, safe='')}", **params)
        )

    def invalidate_environment(
        self, name: str, sync: bool = False, observer: t.Optional[events.Observer] = None
    ) -> None:
        data = self._http.post(f"/v1/environments/{name}:invalidate?sync={str(sync).lower()}")
        if data:
            self.follow(JobInfo.parse_obj(data).id, observer or (lambda _: None))

    def job(self, job_id: str) -> JobInfo:
        return JobInfo.parse_obj(self._http.get(f"/v1/jobs/{job_id}"))

    def units(self, job_id: str) -> t.List[UnitRecord]:
        return [UnitRecord.parse_obj(u) for u in self._http.get(f"/v1/jobs/{job_id}/units")]

    def cancel(self, job_id: str) -> JobInfo:
        return JobInfo.parse_obj(self._http.post(f"/v1/jobs/{job_id}:cancel"))

    def follow(
        self,
        job_id: str,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
        after: int = 0,
    ) -> JobInfo:
        """Renders the job's events from index `after` until it ends, then raises its error if
        it failed. A tripped circuit breaker cancels the job."""
        index = after
        cancelled = False
        # The job's info is the fold of its lifecycle events; resuming past `JobSubmitted`
        # leaves nothing to fold onto, so the server's projection is read at the end instead.
        info: t.Optional[JobInfo] = None
        while True:
            try:
                with self._http.stream(f"/v1/jobs/{job_id}/events", after=index) as response:
                    if not response.is_success:
                        response.read()
                        _Http._check(response)
                    for kind, data, event_id in _sse(response.iter_lines()):
                        if circuit_breaker and not cancelled and circuit_breaker():
                            self.cancel(job_id)
                            cancelled = True
                        event = events.parse_event(data)
                        if isinstance(event, events.JobSubmitted):
                            info = JobInfo.submitted(event)
                        elif info is not None:
                            info = info.apply(event)
                        observer(event)
                        if event_id is not None:
                            index = event_id + 1
                        if isinstance(event, events.JobFinished):
                            return self._finished(info or self.job(job_id))
            except httpx.TransportError as ex:
                logger.info("Lost the event stream of job %s, reconnecting", job_id, exc_info=ex)
                time.sleep(RECONNECT_DELAY_S)

    @staticmethod
    def _finished(info: JobInfo) -> JobInfo:
        if info.status == "succeeded":
            return info
        if info.status == "cancelled":
            raise CircuitBreakerError()
        raise _error(info.error_type or "", info.error or f"Job {info.id} {info.status}.")


def _sse(lines: t.Iterator[str]) -> t.Iterator[t.Tuple[str, str, t.Optional[int]]]:
    """(event, data, id) for each message of a server-sent event stream."""
    kind, event_id = "message", None
    data: t.List[str] = []
    for line in lines:
        if not line:
            if data:
                yield kind, "\n".join(data), event_id
            kind, data, event_id = "message", [], None
        elif line.startswith("event:"):
            kind = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:") :].lstrip())
        elif line.startswith("id:"):
            event_id = int(line[len("id:") :].strip())


def _ids(snapshot_ids: t.Iterable[SnapshotIdLike]) -> t.List[t.Dict[str, str]]:
    return [
        {"name": s.snapshot_id.name, "identifier": s.snapshot_id.identifier} for s in snapshot_ids
    ]
