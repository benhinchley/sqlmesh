# SPDX-License-Identifier: Apache-2.0
"""How a client reaches the service: in process, or over HTTP (`sqlmesh.server.client`).

Both transports implement `ServerClient`, so `Context` makes the same calls whether or not
a server is configured. A client renders a job's events itself, with a `ConsoleObserver`
over the snapshots it already has.
"""

from __future__ import annotations

import abc
import typing as t

from sqlmesh.core import events
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.compile import RunRequest
from sqlmesh.core.service.jobs import Job, JobInfo
from sqlmesh.core.service.service import JanitorRequest, Service
from sqlmesh.utils import CorrelationId

if t.TYPE_CHECKING:
    from sqlmesh.core.state_sync.base import StateReader


class ServerClient(abc.ABC):
    """The client side of the server API. Each call blocks until its job finishes, rendering
    events with `observer` as they arrive, and raises the job's error if it failed."""

    @property
    @abc.abstractmethod
    def state_reader(self) -> StateReader:
        """The state reads a client plans with."""

    @abc.abstractmethod
    def apply(
        self,
        plan: EvaluatablePlan,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> JobInfo: ...

    @abc.abstractmethod
    def run(
        self,
        request: RunRequest,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
        correlation_id: t.Optional[CorrelationId] = None,
    ) -> JobInfo: ...

    @abc.abstractmethod
    def janitor(self, request: JanitorRequest, observer: events.Observer) -> JobInfo: ...


class InProcessTransport(ServerClient):
    """Calls the service directly, in the caller's thread. This is local mode."""

    def __init__(self, service: Service):
        self.service = service

    @property
    def state_reader(self) -> StateReader:
        return self.service.state

    def apply(
        self,
        plan: EvaluatablePlan,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> JobInfo:
        return _result(
            self.service.submit_plan(plan, observer=observer, circuit_breaker=circuit_breaker)
        )

    def run(
        self,
        request: RunRequest,
        observer: events.Observer,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
        correlation_id: t.Optional[CorrelationId] = None,
    ) -> JobInfo:
        return _result(
            self.service.submit_run(
                request,
                observer=observer,
                circuit_breaker=circuit_breaker,
                correlation_id=correlation_id,
            )
        )

    def janitor(self, request: JanitorRequest, observer: events.Observer) -> JobInfo:
        return _result(self.service.submit_janitor(request, observer=observer))


def _result(job: Job) -> JobInfo:
    # In-process jobs run in the caller's thread, which already raised a failure.
    assert job.info.done
    if job.exception is not None:
        raise job.exception
    return job.info
