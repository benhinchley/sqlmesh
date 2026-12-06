# SPDX-License-Identifier: Apache-2.0
"""The `server:` block: where a client sends plans and runs, and how a server authorizes them.

A client config sets `url` (and usually `token`): `sqlmesh plan` then reads state and applies
through that server, and needs no state or warehouse credentials. A server's config sets
`auth`, which `sqlmesh server` enforces. With no `server:` block, the CLI runs the same
service in process (local mode).
"""

from __future__ import annotations

import os
import typing as t

from sqlmesh.core.config.base import BaseConfig
from sqlmesh.core.service.auth import AuthConfig, TokenSource


class ServerConfig(BaseConfig):
    url: t.Optional[str] = None
    """The server a client talks to, such as https://sqlmesh.internal.example.com."""
    token: t.Optional[t.Union[str, TokenSource]] = None
    """The client's bearer token, inline or as `{ env: NAME }`."""
    auth: t.Optional[AuthConfig] = None
    """Server only: the tokens and policy `sqlmesh server` enforces. Without it the server
    accepts every request, which only suits a server bound to localhost."""
    timeout_s: float = 60.0
    """How long a client waits for one HTTP response; jobs themselves may run longer."""
    run_tests: t.Optional[bool] = None
    """Server only: whether clients send unit tests here. Defaults to yes when the test
    connection is a remote database, and no for DuckDB, which clients run in process."""

    def resolve_token(self) -> t.Optional[str]:
        if isinstance(self.token, TokenSource):
            return os.environ.get(self.token.env)
        return self.token or os.environ.get("SQLMESH_SERVER_TOKEN")
