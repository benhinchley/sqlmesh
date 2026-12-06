# SPDX-License-Identifier: Apache-2.0
"""Who may do what on a server: identities from tokens, and a policy over environments.

Layer 4. The service layer asks an `Authorizer` before it creates a job; the default one
reads static tokens per role and a list of environment patterns each role may change.
"""

from __future__ import annotations

import abc
import fnmatch
import hmac
import os
import typing as t

from pydantic import Field

from sqlmesh.core.config.base import BaseConfig
from sqlmesh.utils.errors import SQLMeshError
from sqlmesh.utils.pydantic import PydanticModel


class Identity(PydanticModel, frozen=True):
    """Who made a request: a role from the policy, such as "ci" or "dev"."""

    name: str


LOCAL = Identity(name="local")
"""The identity of calls made in process, as `sqlmesh plan` without a server does."""


Action = t.Literal["read", "apply", "run", "janitor", "query", "test", "admin"]


class AuthError(SQLMeshError):
    """The request has no valid identity, or the identity may not do this."""

    def __init__(self, message: str, *, unauthenticated: bool = False):
        self.unauthenticated = unauthenticated
        super().__init__(message)


class Authorizer(abc.ABC):
    @abc.abstractmethod
    def authenticate(self, token: t.Optional[str]) -> Identity:
        """The identity a bearer token belongs to.

        Raises:
            AuthError: when the token is missing or unknown.
        """

    @abc.abstractmethod
    def authorize(self, identity: Identity, action: Action, environment: t.Optional[str]) -> None:
        """Raises `AuthError` unless `identity` may do `action`, on `environment` if it has one."""


class AllowAll(Authorizer):
    """Every request is the local identity and may do anything. For in-process use only."""

    def authenticate(self, token: t.Optional[str]) -> Identity:
        return LOCAL

    def authorize(self, identity: Identity, action: Action, environment: t.Optional[str]) -> None:
        return None


class TokenSource(BaseConfig):
    env: str
    """Name of the environment variable holding the token."""


class PolicyRule(BaseConfig):
    environments: t.List[str]
    """Environment name patterns, such as "prod" or "pr_*"."""
    allow: t.List[str]
    """Roles that may apply plans, run and invalidate these environments."""


class AuthConfig(BaseConfig):
    """The `auth:` block of a server's config.

    ```yaml
    auth:
      tokens:
        ci: { env: SQLMESH_CI_TOKEN }
        dev: { env: SQLMESH_DEV_TOKEN }
      policy:
        - environments: ["prod"]
          allow: ["ci"]
        - environments: ["pr_*", "dev_*"]
          allow: ["ci", "dev"]
    ```

    Every authenticated role may read state, plan and query. Changing an environment needs
    a policy rule that matches it; the first matching rule decides. Admin actions, such as
    the janitor, need a role listed in `admins`.
    """

    tokens: t.Dict[str, TokenSource] = {}
    policy: t.List[PolicyRule] = []
    admins: t.List[str] = Field(default_factory=list)

    def create_authorizer(self) -> Authorizer:
        tokens = {}
        for role, source in self.tokens.items():
            value = os.environ.get(source.env)
            if value:
                tokens[role] = value
        return PolicyAuthorizer(tokens, self.policy, self.admins)


class PolicyAuthorizer(Authorizer):
    def __init__(
        self,
        tokens: t.Dict[str, str],
        policy: t.List[PolicyRule],
        admins: t.Optional[t.List[str]] = None,
    ):
        self._tokens = tokens
        self._policy = policy
        self._admins = set(admins or [])

    def authenticate(self, token: t.Optional[str]) -> Identity:
        if token:
            for role, expected in self._tokens.items():
                if hmac.compare_digest(token.encode(), expected.encode()):
                    return Identity(name=role)
        raise AuthError("A valid server token is required.", unauthenticated=True)

    def authorize(self, identity: Identity, action: Action, environment: t.Optional[str]) -> None:
        if action in ("read", "query", "test"):
            return
        if action in ("janitor", "admin"):
            if identity.name in self._admins:
                return
            raise AuthError(f"'{identity.name}' may not run admin actions.")
        assert environment is not None, f"{action} needs an environment"
        for rule in self._policy:
            if any(fnmatch.fnmatchcase(environment, p) for p in rule.environments):
                if identity.name in rule.allow:
                    return
                break
        raise AuthError(f"'{identity.name}' may not {action} environment '{environment}'.")
