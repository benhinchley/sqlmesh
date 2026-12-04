from __future__ import annotations

import abc
import typing as t

from importlib import metadata

from pydantic import Field, ValidationError

from sqlglot.helper import subclasses
from sqlmesh.core.config.base import BaseConfig
from sqlmesh.core.console import get_console
from sqlmesh.core.plan import (
    BuiltInPlanEvaluator,
    PlanEvaluator,
)
from sqlmesh.core.config import DuckDBConnectionConfig
from sqlmesh.core.state_sync import EngineAdapterStateSync, StateSync
from sqlmesh.utils.errors import ConfigError
from sqlmesh.utils.hashing import md5
from sqlmesh.utils.pydantic import field_validator, validation_error_message

if t.TYPE_CHECKING:
    from sqlmesh.core.context import GenericContext
    from sqlmesh.core.runner import Runner, Runtime

from sqlmesh.utils.config import sensitive_fields, excluded_fields


class SchedulerConfig(abc.ABC):
    """Abstract base class for Scheduler configurations."""

    @abc.abstractmethod
    def create_plan_evaluator(self, context: GenericContext) -> PlanEvaluator:
        """Creates a Plan Evaluator instance.

        Args:
            context: The SQLMesh Context.
        """

    @abc.abstractmethod
    def create_state_sync(self, context: GenericContext) -> StateSync:
        """Creates a State Sync instance.

        Args:
            context: The SQLMesh Context.

        Returns:
            The StateSync instance.
        """

    @abc.abstractmethod
    def get_default_catalog_per_gateway(self, context: GenericContext) -> t.Dict[str, str]:
        """Returns the default catalog for each gateway.

        Args:
            context: The SQLMesh Context.
        """

    @abc.abstractmethod
    def state_sync_fingerprint(self, context: GenericContext) -> str:
        """Returns the fingerprint of the State Sync configuration.

        Args:
            context: The SQLMesh Context.
        """


class _EngineAdapterStateSyncSchedulerConfig(SchedulerConfig):
    def create_state_sync(self, context: GenericContext) -> StateSync:
        state_connection = (
            context.config.get_state_connection(context.gateway) or context.connection_config
        )

        warehouse_connection = context.config.get_connection(context.gateway)

        if (
            isinstance(state_connection, DuckDBConnectionConfig)
            and state_connection.concurrent_tasks <= 1
        ):
            # If we are using DuckDB, ensure that multithreaded mode gets enabled if necessary
            if warehouse_connection.concurrent_tasks > 1:
                get_console().log_warning(
                    "The duckdb state connection is configured for single threaded mode but the warehouse connection is configured for "
                    + f"multi threaded mode with {warehouse_connection.concurrent_tasks} concurrent tasks."
                    + " This can cause SQLMesh to hang. Overriding the duckdb state connection config to use multi threaded mode."
                )
                # this triggers multithreaded mode and has to happen before the engine adapter is created below
                state_connection.concurrent_tasks = warehouse_connection.concurrent_tasks

        engine_adapter = state_connection.create_engine_adapter()
        if state_connection.is_forbidden_for_state_sync:
            raise ConfigError(
                f"The {engine_adapter.DIALECT.upper()} engine cannot be used to store SQLMesh state - please specify a different `state_connection` engine."
                + " See https://sqlmesh.readthedocs.io/en/stable/reference/configuration/#gateways for more information."
            )

        # If the user is using DuckDB for both the state and the warehouse connection, they are most likely running an example project
        # or POC. To reduce friction, we wont log a warning about DuckDB being used for state until they change to a proper warehouse
        if not isinstance(state_connection, DuckDBConnectionConfig) or not isinstance(
            warehouse_connection, DuckDBConnectionConfig
        ):
            if not state_connection.is_recommended_for_state_sync:
                get_console().log_warning(
                    f"The {state_connection.type_} engine is not recommended for storing SQLMesh state in production deployments. Please see"
                    + " https://sqlmesh.readthedocs.io/en/stable/guides/configuration/#state-connection for a list of recommended engines and more information."
                )

        schema = context.config.get_state_schema(context.gateway)
        return EngineAdapterStateSync(
            engine_adapter, schema=schema, cache_dir=context.cache_dir, console=context.console
        )

    def state_sync_fingerprint(self, context: GenericContext) -> str:
        state_connection = (
            context.config.get_state_connection(context.gateway) or context.connection_config
        )
        return md5(
            [
                state_connection.json(
                    sort_keys=True,
                    exclude=sensitive_fields.union(excluded_fields),
                )
            ]
        )


class RunnerConfig(_EngineAdapterStateSyncSchedulerConfig, BaseConfig):
    """Configures a `sqlmesh.core.runner.Runner`, which applies plans and runs environments.

    Runners outside SQLMesh register their config class under the `sqlmesh.runners` entry point
    group. It is selected by its `type` under `scheduler:` in config, like the built-in one.
    """

    type_: str = Field(alias="type")

    @abc.abstractmethod
    def create_runner(self, runtime: Runtime) -> Runner:
        """Creates the runner that applies plans and runs environments with this runtime."""

    def create_plan_evaluator(self, context: GenericContext) -> PlanEvaluator:
        return BuiltInPlanEvaluator(
            state_sync=context.state_sync,
            snapshot_evaluator=context.snapshot_evaluator,
            create_scheduler=context.create_scheduler,
            default_catalog=context.default_catalog,
            console=context.console,
            concurrent_tasks=context.concurrent_tasks,
            notification_target_manager=context.notification_target_manager,
            create_runner=self.create_runner,
        )

    def get_default_catalog_per_gateway(self, context: GenericContext) -> t.Dict[str, str]:
        default_catalogs_per_gateway: t.Dict[str, str] = {}
        unsupported_gateways = []

        for gateway, adapter in context.engine_adapters.items():
            if adapter.catalog_support.is_unsupported:
                unsupported_gateways.append((gateway, adapter))
            elif catalog := adapter.default_catalog:
                default_catalogs_per_gateway[gateway] = catalog

        # When catalog-aware gateways exist, assign the gateway name as a virtual catalog for
        # catalog-unsupported gateways that opt in (e.g. ClickHouse) so that all models in the
        # project have a uniform 3-level FQN and the MappingSchema nesting level check passes.
        # Only adapters that explicitly return True from supports_virtual_catalog() are mutated;
        # other UNSUPPORTED adapters are left unchanged to avoid silent breakage.
        if default_catalogs_per_gateway and unsupported_gateways:
            for gateway, adapter in unsupported_gateways:
                if adapter.supports_virtual_catalog():
                    adapter.inject_virtual_catalog(gateway)
                    # Read the actual virtual catalog name back from the adapter — it may differ
                    # from the gateway name if the user configured a custom virtual_catalog value.
                    # inject_virtual_catalog() always sets _default_catalog so default_catalog
                    # cannot return None at this point.
                    default_catalogs_per_gateway[gateway] = adapter.default_catalog  # type: ignore[assignment]

        return default_catalogs_per_gateway


class BuiltInSchedulerConfig(RunnerConfig):
    """The Built-In Scheduler configuration: runs everything in this process with `LocalRunner`."""

    type_: t.Literal["builtin"] = Field(alias="type", default="builtin")

    def create_runner(self, runtime: Runtime) -> Runner:
        # Imported here because the runner imports this package.
        from sqlmesh.core.runner import LocalRunner

        return LocalRunner(runtime, max_workers=runtime.concurrent_tasks)


SCHEDULER_CONFIG_TO_TYPE: t.Dict[str, t.Type[SchedulerConfig]] = {
    tpe.all_field_infos()["type_"].default: tpe
    for tpe in subclasses(__name__, BaseConfig, exclude={BaseConfig, RunnerConfig})
    if issubclass(tpe, SchedulerConfig)
}

_runner_config_types: t.Optional[t.Dict[str, t.Type[RunnerConfig]]] = None


def get_scheduler_config_type(scheduler_type: str) -> t.Optional[t.Type[SchedulerConfig]]:
    """Finds a scheduler config type among the built-in ones and the `sqlmesh.runners` entry points."""
    global _runner_config_types

    if scheduler_type in SCHEDULER_CONFIG_TO_TYPE:
        return SCHEDULER_CONFIG_TO_TYPE[scheduler_type]

    if _runner_config_types is None:
        types: t.Dict[str, t.Type[RunnerConfig]] = {}
        for entry_point in metadata.entry_points(group="sqlmesh.runners"):
            config_type = entry_point.load()
            if not (isinstance(config_type, type) and issubclass(config_type, RunnerConfig)):
                raise ConfigError(
                    f"Runner entry point '{entry_point.name}' must be a subclass of RunnerConfig."
                )
            types[config_type.all_field_infos()["type_"].default] = config_type
        _runner_config_types = types

    return _runner_config_types.get(scheduler_type)


def _scheduler_config_validator(
    cls: t.Type, v: SchedulerConfig | t.Dict[str, t.Any] | None
) -> SchedulerConfig | None:
    if v is None or isinstance(v, SchedulerConfig):
        return v

    if "type" not in v:
        raise ConfigError("Missing scheduler type.")

    scheduler_type = v["type"]
    config_type = get_scheduler_config_type(scheduler_type)
    if config_type is None:
        raise ConfigError(f"Unknown scheduler type '{scheduler_type}'.")

    try:
        return config_type(**v)
    except ValidationError as e:
        raise ConfigError(
            validation_error_message(e, f"Invalid '{scheduler_type}' scheduler config:")
            + "\n\nVerify your config.yaml and environment variables."
        )


scheduler_config_validator = field_validator(
    "scheduler",
    "default_scheduler",
    mode="before",
    check_fields=False,
)(_scheduler_config_validator)
