# SPDX-License-Identifier: Apache-2.0
"""Builds a server from config alone: `sqlmesh server` runs this, with no project files."""

from __future__ import annotations

import logging
import typing as t

from sqlmesh.core.config import Config
from sqlmesh.core.janitor import cleanup_expired_views, delete_expired_snapshots, prune_history
from sqlmesh.core.runner import Runtime
from sqlmesh.core.service.auth import AllowAll, Authorizer
from sqlmesh.core.service.warehouse import is_remote_test_connection
from sqlmesh.core.service.service import JanitorRequest, Service
from sqlmesh.server import API_VERSION
from sqlmesh.server.models import Meta
from sqlmesh.utils.date import now_timestamp
from sqlmesh.utils.errors import SQLMeshError

if t.TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger(__name__)


def create_service(
    config: Config,
    gateway: t.Optional[str] = None,
    *,
    authorizer: t.Optional[Authorizer] = None,
    runtime: t.Optional[Runtime] = None,
) -> Service:
    """The service for one project, built from its config. Jobs run in the background."""
    from sqlmesh.core.config.scheduler import RunnerConfig

    if runtime is None:
        runtime = Runtime.from_config(config, gateway)
        # A new project's state is created on first start, as `Context` does; a server never
        # migrates existing state on its own (`sqlmesh migrate` does).
        if runtime.state_sync.get_versions(validate=False).schema_version == 0:
            runtime.state_sync.migrate()
        runtime.state_sync.get_versions()
    scheduler = config.get_scheduler(gateway)
    if not isinstance(scheduler, RunnerConfig):
        raise SQLMeshError(f"Scheduler '{type(scheduler).__name__}' cannot run on a server.")
    if authorizer is None:
        server = config.server
        authorizer = server.auth.create_authorizer() if server and server.auth else AllowAll()

    def janitor(runtime: Runtime, request: JanitorRequest) -> None:
        _janitor(runtime, config, request)

    from sqlmesh.core.state_sync.db.facade import EngineAdapterStateSync

    state_sync = runtime.state_sync
    return Service(
        runtime,
        scheduler.create_runner,
        authorizer=authorizer,
        janitor=janitor,
        background=True,
        job_store=state_sync.job_state if isinstance(state_sync, EngineAdapterStateSync) else None,
    )


def create_app(
    config: Config,
    gateway: t.Optional[str] = None,
    *,
    authorizer: t.Optional[Authorizer] = None,
    runtime: t.Optional[Runtime] = None,
) -> FastAPI:
    from sqlmesh._version import __version__
    from sqlmesh.server.app import create_app as create_http_app

    service = create_service(config, gateway, authorizer=authorizer, runtime=runtime)
    meta = Meta(
        sqlmesh_version=__version__,
        api_version=API_VERSION,
        project=config.project,
        gateways=sorted(config.gateways),
        default_gateway=gateway or config.default_gateway_name,
        default_catalogs=service.runtime.default_catalogs,
        remote_tests=(
            config.server.run_tests
            if config.server and config.server.run_tests is not None
            else is_remote_test_connection(config, gateway)
        ),
    )
    return create_http_app(service, meta, tests_config=config)


def _janitor(runtime: Runtime, config: Config, request: JanitorRequest) -> None:
    """Drops expired environments' views and expired snapshots' tables, as `Context` does."""
    state = runtime.state_sync
    evaluator = runtime.snapshot_evaluator
    current_ts = now_timestamp()
    failures: t.List[str] = []

    expired = state.get_expired_environments(current_ts=current_ts, name=request.environment)
    environments = [e for e in (state.get_environment(s.name) for s in expired) if e]
    failures.extend(
        cleanup_expired_views(
            default_adapter=evaluator.adapter,
            engine_adapters=evaluator.adapters,
            environments=environments,
            console=runtime.console,
        )
    )
    if not failures or request.force_delete:
        state.delete_expired_environments(current_ts=current_ts, name=request.environment)

    if request.environment is None:
        failures.extend(
            delete_expired_snapshots(
                state,
                evaluator,
                current_ts=current_ts,
                ignore_ttl=request.ignore_ttl,
                force_delete=request.force_delete,
                console=runtime.console,
                batch_size=config.janitor.expired_snapshots_batch_size,
            )
        )
        state.compact_intervals()
        prune_history(
            state, config.janitor.history_ttl, current_ts=current_ts, ignore_ttl=request.ignore_ttl
        )

    if failures:
        summary = "Janitor completed with failures:\n  " + "\n  - ".join(failures)
        if not config.janitor.warn_on_delete_failure:
            raise SQLMeshError(summary)
        logger.warning(summary)
