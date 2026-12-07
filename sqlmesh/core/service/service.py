# SPDX-License-Identifier: Apache-2.0
"""The service layer: what `sqlmesh server` does for a request, with no transport in it.

Layer 3. `Service` checks and authorizes each request, creates a job for it and runs it
with the configured runner. Transports call it: `InProcessTransport` from the CLI process
in local mode, and the HTTP server for `sqlmesh server`. It never imports `Context`.
"""

from __future__ import annotations

import logging
import threading
import typing as t
from concurrent.futures import ThreadPoolExecutor

from sqlmesh.core import events
from sqlmesh.core.plan.definition import EvaluatablePlan
from sqlmesh.core.runner.compile import RunRequest
from sqlmesh.core.service.auth import LOCAL, AllowAll, Authorizer, Identity
from sqlmesh.core.service.checks import check_plan
from sqlmesh.core.service.jobs import Job, JobKind, JobStore, ServerRestarted
from sqlmesh.utils import CorrelationId

if t.TYPE_CHECKING:
    from sqlmesh.core.runner.base import Runner
    from sqlmesh.core.runner.runtime import Runtime
    from sqlmesh.core.state_sync.base import StateReader

logger = logging.getLogger(__name__)

RunnerFactory = t.Callable[["Runtime"], "Runner"]
JanitorFn = t.Callable[["Runtime"], None]


class JanitorRequest(t.NamedTuple):
    ignore_ttl: bool = False
    force_delete: bool = False
    environment: t.Optional[str] = None


class Service:
    """Accepts plans, runs and janitor passes, and runs each as a job.

    Args:
        runtime: The state, engine adapters and evaluator jobs run with.
        create_runner: Builds the runner for a job from a runtime that reports to that job.
        authorizer: Decides who may do what. Defaults to allowing everything, for local mode.
        janitor: Runs a janitor pass with a runtime; the service only wraps it in a job.
        background: Run jobs on a worker thread and return at once. Local mode runs them in
            the caller's thread, as `sqlmesh plan` always has.
        job_store: Keeps jobs across restarts. The service then holds only unfinished jobs in
            memory and reads finished ones back from the store. A job the store has as
            unfinished when the service starts was cut off by a restart: it gets a failed
            `JobFinished`, which assumes this is the only service for the project.
    """

    def __init__(
        self,
        runtime: Runtime,
        create_runner: RunnerFactory,
        *,
        authorizer: t.Optional[Authorizer] = None,
        janitor: t.Optional[t.Callable[[Runtime, JanitorRequest], None]] = None,
        background: bool = False,
        max_concurrent_jobs: int = 4,
        job_store: t.Optional[JobStore] = None,
    ):
        self.runtime = runtime
        self.create_runner = create_runner
        self.authorizer = authorizer or AllowAll()
        self.janitor_fn = janitor
        self.background = background
        self.jobs: t.Dict[str, Job] = {}
        self._jobs_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_concurrent_jobs) if background else None
        self.job_store = job_store
        if job_store:
            for job_id in job_store.unfinished():
                recorded = job_store.load(job_id)
                if recorded:
                    Job.restore(recorded, job_store).finish(
                        error=ServerRestarted("The server stopped before this job finished.")
                    )

    @property
    def state(self) -> StateReader:
        return self.runtime.state_sync

    def submit_plan(
        self,
        plan: EvaluatablePlan,
        identity: Identity = LOCAL,
        observer: t.Optional[events.Observer] = None,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> Job:
        """Checks the plan, then applies it as a job.

        Raises:
            AuthError: when `identity` may not apply to the plan's environment.
            PlanIntegrityError, PlanConflictError: when the plan fails its checks.
        """
        self.authorizer.authorize(identity, "apply", plan.environment.name)
        check_plan(plan, self.state)
        job = self._new_job("plan", identity, plan.environment.name, plan.plan_id)

        def apply(runtime: Runtime, runner: Runner, stop: t.Callable[[], bool]) -> None:
            runtime.snapshot_evaluator = runtime.snapshot_evaluator.set_correlation_id(
                CorrelationId.from_plan_id(plan.plan_id)
            )
            runner.apply(plan, circuit_breaker=stop)

        return self._start(job, apply, observer, circuit_breaker)

    def submit_run(
        self,
        request: RunRequest,
        identity: Identity = LOCAL,
        observer: t.Optional[events.Observer] = None,
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
        correlation_id: t.Optional[CorrelationId] = None,
    ) -> Job:
        """Runs the environment's missing intervals as a job. Its result is the completion
        status, under `"completion_status"`."""
        self.authorizer.authorize(identity, "run", request.environment)
        job = self._new_job("run", identity, request.environment)

        def run(runtime: Runtime, runner: Runner, stop: t.Callable[[], bool]) -> t.Dict[str, t.Any]:
            if correlation_id:
                runtime.snapshot_evaluator = runtime.snapshot_evaluator.set_correlation_id(
                    correlation_id
                )
            status = runner.run(request, circuit_breaker=stop)
            return {"completion_status": status.name}

        return self._start(job, run, observer, circuit_breaker)

    def submit_janitor(
        self,
        request: JanitorRequest = JanitorRequest(),
        identity: Identity = LOCAL,
        observer: t.Optional[events.Observer] = None,
    ) -> Job:
        self.authorizer.authorize(identity, "janitor", request.environment)
        if self.janitor_fn is None:
            raise NotImplementedError("This service has no janitor.")
        janitor_fn = self.janitor_fn
        job = self._new_job("janitor", identity, request.environment)
        return self._start(job, lambda runtime, _, __: janitor_fn(runtime, request), observer)

    def submit(
        self,
        kind: JobKind,
        fn: t.Callable[[Runtime], t.Optional[t.Dict[str, t.Any]]],
        identity: Identity = LOCAL,
        environment: t.Optional[str] = None,
        observer: t.Optional[events.Observer] = None,
    ) -> Job:
        """Runs `fn` as a job of `kind`, for requests the transport authorized itself."""
        job = self._new_job(kind, identity, environment)
        return self._start(job, lambda runtime, _, __: fn(runtime), observer)

    def get_job(self, job_id: str) -> t.Optional[Job]:
        job = self.jobs.get(job_id)
        if job is None and self.job_store:
            recorded = self.job_store.load(job_id)
            job = Job.restore(recorded) if recorded else None
        return job

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None:
            return False
        job.cancel()
        return True

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=True)

    def _new_job(
        self,
        kind: JobKind,
        identity: Identity,
        environment: t.Optional[str],
        plan_id: t.Optional[str] = None,
    ) -> Job:
        job = Job(
            kind, identity.name, environment=environment, plan_id=plan_id, store=self.job_store
        )
        with self._jobs_lock:
            self.jobs[job.id] = job
        return job

    def _start(
        self,
        job: Job,
        fn: t.Callable[[Runtime, Runner, t.Callable[[], bool]], t.Optional[t.Dict[str, t.Any]]],
        observer: t.Optional[events.Observer],
        circuit_breaker: t.Optional[t.Callable[[], bool]] = None,
    ) -> Job:
        def stop() -> bool:
            return job.should_stop() or bool(circuit_breaker and circuit_breaker())

        def body() -> None:
            runtime = self._job_runtime(job, observer)
            job.start()
            try:
                result = fn(runtime, self.create_runner(runtime), stop)
            except BaseException as ex:
                logger.info("Job %s failed", job.id, exc_info=ex)
                job.finish(error=ex)
                if not self.background:
                    raise
            else:
                job.finish(result=result or None)
            finally:
                if self.job_store:
                    # Stored now; `get_job` reads it back from the store.
                    with self._jobs_lock:
                        self.jobs.pop(job.id, None)

        if self._pool:
            self._pool.submit(body)
        else:
            body()
        return job

    def _job_runtime(self, job: Job, observer: t.Optional[events.Observer]) -> Runtime:
        """A runtime whose events go to the job, and to `observer` when there is one."""
        import dataclasses

        # Without an observer the copy renders on the console, resolving snapshots through
        # its own plan cache.
        runtime = dataclasses.replace(
            self.runtime, observer=observer, lease_store=self.runtime.leases
        )
        downstream = runtime.observer
        assert downstream is not None

        def observe(event: events.Event) -> None:
            job.record(event)
            downstream(event)

        runtime.observer = observe
        return runtime
