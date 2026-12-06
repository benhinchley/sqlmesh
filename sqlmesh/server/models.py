# SPDX-License-Identifier: Apache-2.0
"""Request and response bodies of the server API that are not SQLMesh's own models."""

from __future__ import annotations

import typing as t

from sqlmesh.core.snapshot.definition import SnapshotId
from sqlmesh.utils.pydantic import PydanticModel


class Meta(PydanticModel):
    sqlmesh_version: str
    api_version: str
    project: str
    gateways: t.List[str]
    default_gateway: str
    default_catalogs: t.Dict[str, str] = {}
    """Each gateway's default catalog; clients normalize model names with it."""
    remote_tests: bool = False
    """Whether unit tests must run here, because the test connection is a remote database.
    Otherwise clients run them in process on DuckDB."""


class SnapshotIdsRequest(PydanticModel):
    snapshot_ids: t.List[SnapshotId]


class SnapshotsByNamesRequest(PydanticModel):
    names: t.List[str]
    current_ts: t.Optional[int] = None
    exclude_expired: bool = True


class NodesExistRequest(PydanticModel):
    names: t.List[str]
    exclude_external: bool = False


class MaxIntervalEndRequest(PydanticModel):
    environment: str
    models: t.Optional[t.List[str]] = None
    ensure_finalized_snapshots: bool = False


class JanitorBody(PydanticModel):
    ignore_ttl: bool = False
    force_delete: bool = False
    environment: t.Optional[str] = None


class ErrorBody(PydanticModel):
    error_type: str
    message: str
