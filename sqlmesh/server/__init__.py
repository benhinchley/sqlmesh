# SPDX-License-Identifier: Apache-2.0
"""`sqlmesh server`: one SQLMesh project's state and warehouse behind an HTTP API.

Layer 4. `app.create_app` serves a `sqlmesh.core.service.Service` over HTTP; `client` is the
matching client that `Context` uses when its config has `server: { url: ... }`. Neither
imports `Context`: the server never needs the project's files.
"""

API_VERSION = "1"
