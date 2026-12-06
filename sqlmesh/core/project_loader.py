"""Loads a project's files and answers questions about what was loaded.

`ProjectLoader` owns everything `Context` reads from the project directory: models, audits,
macros, metrics, unit test metadata, linters and the model DAG. It reads state only to merge
nodes owned by other projects into a multi-repo load and to resolve model selections.
"""

from __future__ import annotations

import collections
import time
import typing as t
from functools import cached_property
from itertools import chain
from pathlib import Path
from types import MappingProxyType

from sqlglot import exp
from sqlglot.helper import first

from sqlmesh.core import analytics
from sqlmesh.core import constants as c
from sqlmesh.core.audit import Audit, ModelAudit, StandaloneAudit
from sqlmesh.core.config import Config
from sqlmesh.core.console import get_console
from sqlmesh.core.dialect import (
    format_model_expressions,
    is_meta_expression,
    normalize_model_name,
    pandas_to_sql,
    parse,
)
from sqlmesh.core.environment import EnvironmentStatements
from sqlmesh.core.linter.definition import AnnotatedRuleViolation, Linter
from sqlmesh.core.linter.rules import BUILTIN_RULES
from sqlmesh.core.loader import Loader
from sqlmesh.core.macros import ExecutableOrMacro
from sqlmesh.core.metric import Metric
from sqlmesh.core.model import Model, update_model_schemas
from sqlmesh.core.selector import NativeSelector, Selector
from sqlmesh.core.snapshot import DeployabilityIndex, Snapshot
from sqlmesh.core.state_sync import StateReader
from sqlmesh.core.test import ModelTestMetadata, generate_test
from sqlmesh.utils import UniqueKeyDict
from sqlmesh.utils.dag import DAG
from sqlmesh.utils.date import TimeLike, now
from sqlmesh.utils.errors import ConfigError, LinterError, SQLMeshError
from sqlmesh.utils.jinja import JinjaMacroRegistry

if t.TYPE_CHECKING:
    from typing_extensions import Literal

    from sqlmesh.core.console import Console
    from sqlmesh.core.engine_adapter import EngineAdapter

    ModelOrSnapshot = t.Union[str, Model, Snapshot]


class ProjectLoader:
    """Loads the files of one or more projects and holds the result.

    Args:
        configs: The config of each project, keyed by its path. The first one is the main project.
        gateway: The gateway the user asked for, if any.
        selected_gateway: The gateway in use (the requested one or the config's default).
        default_catalog_per_gateway: Returns the default catalog of each gateway. Called at most
            once, when a default catalog is first needed.
        default_catalog: Returns the default catalog of the selected gateway. Defaults to looking
            the selected gateway up in `default_catalog_per_gateway`.
        state_reader: Returns the state reader used to merge other projects' nodes and to resolve
            model selections. Called only when state is needed.
        load_state: Whether to merge nodes owned by other projects from the prod environment.
        loader: The loader class to use instead of each config's own.
        selector: The model selector class.
        console: Where status updates and linter output go.
        state_sync_fingerprint: Returns the fingerprint of the state connection, for analytics.
        context: The object handed to loaders and linter rules as their context. Defaults to
            this project loader; `Context` passes itself so custom loaders and rules keep working.
    """

    def __init__(
        self,
        configs: t.Dict[Path, Config],
        *,
        gateway: t.Optional[str],
        selected_gateway: str,
        default_catalog_per_gateway: t.Callable[[], t.Dict[str, str]],
        state_reader: t.Callable[[], StateReader],
        default_catalog: t.Optional[t.Callable[[], t.Optional[str]]] = None,
        load_state: bool = True,
        loader: t.Optional[t.Type[Loader]] = None,
        selector: t.Type[Selector] = NativeSelector,
        console: t.Optional[Console] = None,
        state_sync_fingerprint: t.Callable[[], str] = lambda: "",
        context: t.Optional[t.Any] = None,
    ):
        self.configs = configs
        self.path, self.config = next(iter(configs.items()))
        self.gateway = gateway
        self.selected_gateway = selected_gateway
        self.console = console or get_console()
        self._get_default_catalog_per_gateway = default_catalog_per_gateway
        self._get_default_catalog = default_catalog or (
            lambda: self.default_catalog_per_gateway.get(self.selected_gateway)
        )
        self._get_state_reader = state_reader
        self._load_state = load_state
        self._selector_cls = selector
        self._state_sync_fingerprint = state_sync_fingerprint
        self._context: t.Any = self if context is None else context

        self._projects = {config.project for config in configs.values()}
        self.dag: DAG[str] = DAG()
        self._models: UniqueKeyDict[str, Model] = UniqueKeyDict("models")
        self._audits: UniqueKeyDict[str, ModelAudit] = UniqueKeyDict("audits")
        self._standalone_audits: UniqueKeyDict[str, StandaloneAudit] = UniqueKeyDict(
            "standaloneaudits"
        )
        self._model_test_metadata: t.List[ModelTestMetadata] = []
        self._model_test_metadata_path_index: t.Dict[Path, t.List[ModelTestMetadata]] = {}
        self._model_test_metadata_fully_qualified_name_index: t.Dict[str, ModelTestMetadata] = {}
        self._models_with_tests: t.Set[str] = set()

        self._macros: UniqueKeyDict[str, ExecutableOrMacro] = UniqueKeyDict("macros")
        self._metrics: UniqueKeyDict[str, Metric] = UniqueKeyDict("metrics")
        self._jinja_macros = JinjaMacroRegistry()
        self._requirements: t.Dict[str, str] = {}
        self._environment_statements: t.List[EnvironmentStatements] = []
        self._excluded_requirements: t.Set[str] = set()
        self._linters: t.Dict[str, Linter] = {}
        self._loaded: bool = False
        self._materializations_loaded: bool = False
        self._uncached_model_names: t.Set[str] = set()
        self._all_dialects: t.Set[str] = {self.config.dialect or ""}

        self._loaders = [
            (loader or config.loader)(self._context, path, **config.loader_kwargs)
            for path, config in configs.items()
        ]

    @property
    def default_dialect(self) -> t.Optional[str]:
        return self.config.dialect

    @cached_property
    def default_catalog_per_gateway(self) -> t.Dict[str, str]:
        return self._get_default_catalog_per_gateway()

    @property
    def default_catalog(self) -> t.Optional[str]:
        return self._get_default_catalog()

    @cached_property
    def cache_dir(self) -> Path:
        if self.config.cache_dir:
            cache_path = Path(self.config.cache_dir)
            if cache_path.is_absolute():
                return cache_path
            return self.path / cache_path

        # Default to .cache directory in the project path
        return self.path / c.CACHE

    @property
    def state_reader(self) -> StateReader:
        return self._get_state_reader()

    @cached_property
    def project_type(self) -> str:
        project_types = {
            c.DBT if loader.__class__.__name__.lower().startswith(c.DBT) else c.NATIVE
            for loader in self._loaders
        }
        return c.HYBRID if len(project_types) > 1 else first(project_types)

    @property
    def models(self) -> MappingProxyType[str, Model]:
        """Returns all registered models in this project."""
        return MappingProxyType(self._models)

    @property
    def metrics(self) -> MappingProxyType[str, Metric]:
        """Returns all registered metrics in this project."""
        return MappingProxyType(self._metrics)

    @property
    def standalone_audits(self) -> MappingProxyType[str, StandaloneAudit]:
        """Returns all registered standalone audits in this project."""
        return MappingProxyType(self._standalone_audits)

    @property
    def models_with_tests(self) -> t.Set[str]:
        """Returns all models with tests in this project."""
        return self._models_with_tests

    @property
    def requirements(self) -> t.Dict[str, str]:
        """Returns the Python dependencies of the project."""
        return self._requirements.copy()

    def config_for_path(self, path: Path) -> t.Tuple[Config, Path]:
        """Returns the config and path of the said project for a given file path."""
        for config_path, config in self.configs.items():
            try:
                path.relative_to(config_path)
                return config, config_path
            except ValueError:
                pass
        return self.config, self.path

    def config_for_node(self, node: Model | Audit) -> Config:
        path = node._path
        if path is None:
            return self.config
        return self.config_for_path(path)[0]

    def load(
        self,
        update_schemas: bool = True,
        model_fqns: t.Optional[t.Set[str]] = None,
        use_project_index: bool = False,
        model_paths: t.Optional[t.Set[Path]] = None,
    ) -> None:
        """Loads the project files. See `Context.load` for the arguments."""
        load_start_ts = time.perf_counter()

        loaded_projects = [
            loader.load(
                model_fqns=model_fqns,
                use_project_index=use_project_index,
                model_paths=model_paths,
            )
            for loader in self._loaders
        ]

        self.dag = DAG()
        self._standalone_audits.clear()
        self._audits.clear()
        self._macros.clear()
        self._models.clear()
        self._metrics.clear()
        self._requirements.clear()
        self._excluded_requirements.clear()
        self._linters.clear()
        self._environment_statements = []
        self._model_test_metadata.clear()
        self._model_test_metadata_path_index.clear()
        self._model_test_metadata_fully_qualified_name_index.clear()
        self._models_with_tests.clear()

        for loader, project in zip(self._loaders, loaded_projects):
            self._jinja_macros = self._jinja_macros.merge(project.jinja_macros)
            self._macros.update(project.macros)
            self._models.update(project.models)
            self._metrics.update(project.metrics)
            self._audits.update(project.audits)
            self._standalone_audits.update(project.standalone_audits)
            self._requirements.update(project.requirements)
            self._excluded_requirements.update(project.excluded_requirements)
            self._environment_statements.extend(project.environment_statements)

            self._model_test_metadata.extend(project.model_test_metadata)
            for metadata in project.model_test_metadata:
                if metadata.path not in self._model_test_metadata_path_index:
                    self._model_test_metadata_path_index[metadata.path] = []
                self._model_test_metadata_path_index[metadata.path].append(metadata)
                self._model_test_metadata_fully_qualified_name_index[
                    metadata.fully_qualified_test_name
                ] = metadata
                self._models_with_tests.add(metadata.model_name)

            config = loader.config
            self._linters[config.project] = Linter.from_rules(
                BUILTIN_RULES.union(project.user_rules), config.linter
            )

        indexed_model_fqns = {
            fqn for project in loaded_projects for fqn in (project.indexed_model_fqns or set())
        }
        if (model_fqns or model_paths) and (
            not (model_fqns or set()) <= self._models.keys()
            or (model_paths is not None and not model_paths <= self._loaded_model_paths())
            or any(
                dependency in indexed_model_fqns and dependency not in self._models
                for model in self._models.values()
                for dependency in model.depends_on
            )
        ):
            # A missing or stale index, a new model, or a dependency crossing project
            # boundaries requires a full load to preserve existing behavior.
            self.load(
                update_schemas=False,
                use_project_index=use_project_index,
            )
            if update_schemas:
                self._update_model_schemas_and_validate(
                    self._selected_model_fqns(model_fqns, model_paths)
                )
            return

        # Load environment statements from state for projects not in current load
        if self._load_state and any(self._projects):
            prod = self.state_reader.get_environment(c.PROD)
            if prod:
                existing_statements = self.state_reader.get_environment_statements(c.PROD)
                for stmt in existing_statements:
                    if stmt.project and stmt.project not in self._projects:
                        self._environment_statements.append(stmt)

        uncached = set()

        if self._load_state and any(self._projects):
            prod = self.state_reader.get_environment(c.PROD)

            if prod:
                # Environment snapshot infos already contain the names we need to distinguish
                # local nodes from nodes owned by another project. Hydrating local snapshots
                # here is wasteful: their payloads are not used, and a large remote state can
                # spend most of Context.load() decoding those model object graphs.
                #
                # Only hydrate names which are absent locally. These can be deleted nodes from
                # this project or nodes from another project which must be merged into the
                # context. The project field on the hydrated node disambiguates the two cases.
                remote_snapshot_infos = []
                for snapshot_info in prod.snapshots:
                    local_store = (
                        self._standalone_audits if snapshot_info.is_audit else self._models
                    )
                    if snapshot_info.name in local_store:
                        uncached.add(snapshot_info.name)
                    else:
                        remote_snapshot_infos.append(snapshot_info)

                for snapshot in self.state_reader.get_snapshots(remote_snapshot_infos).values():
                    if snapshot.node.project in self._projects:
                        uncached.add(snapshot.name)
                    else:
                        local_store = self._standalone_audits if snapshot.is_audit else self._models
                        if snapshot.name in local_store:
                            uncached.add(snapshot.name)
                        else:
                            local_store[snapshot.name] = snapshot.node  # type: ignore

        self._uncached_model_names = uncached

        for model in self._models.values():
            self.dag.add(model.fqn, model.depends_on)

        if update_schemas:
            self._update_model_schemas_and_validate(
                self._selected_model_fqns(model_fqns, model_paths) or None
            )

        duplicates = set(self._models) & set(self._standalone_audits)
        if duplicates:
            raise ConfigError(
                f"Models and Standalone audits cannot have the same name: {duplicates}"
            )

        self._all_dialects = {m.dialect for m in self._models.values() if m.dialect} | {
            self.default_dialect or ""
        }

        analytics.collector.on_project_loaded(
            project_type=self.project_type,
            models_count=len(self._models),
            audits_count=len(self._audits),
            standalone_audits_count=len(self._standalone_audits),
            macros_count=len(self._macros),
            jinja_macros_count=len(self._jinja_macros.root_macros),
            load_time_sec=time.perf_counter() - load_start_ts,
            state_sync_fingerprint=self._state_sync_fingerprint(),
            project_name=self.config.project,
        )

        self._loaded = True
        self._materializations_loaded = True

    def load_materializations(self) -> None:
        if not self._materializations_loaded:
            for loader in self._loaders:
                loader.load_materializations()
            self._materializations_loaded = True

    def _loaded_model_paths(self) -> t.Set[Path]:
        """The resolved file paths of every loaded model that was defined in a file."""
        return {model._path.resolve() for model in self._models.values() if model._path is not None}

    def _selected_model_fqns(
        self,
        model_fqns: t.Optional[t.Set[str]] = None,
        model_paths: t.Optional[t.Set[Path]] = None,
    ) -> t.Set[str]:
        """The FQNs of the loaded models selected by name and/or by file path."""
        selected = set(model_fqns or set())
        if model_paths:
            selected.update(
                model.fqn
                for model in self._models.values()
                if model._path is not None and model._path.resolve() in model_paths
            )
        return selected

    def _update_model_schemas_and_validate(self, model_fqns: t.Optional[t.Set[str]] = None) -> None:
        """Updates the mapping schemas of the given models (all models by default) and validates their definitions.

        Args:
            model_fqns: If provided, only these models and their transitive upstream
                dependencies are processed.
        """
        if model_fqns is not None:
            model_fqns = {
                fqn for target in model_fqns for fqn in (target, *self.dag.upstream(target))
            }

        uncached = set(self._uncached_model_names)

        for fqn in self.dag:
            if model_fqns is not None and fqn not in model_fqns:
                continue

            model = self._models.get(fqn)

            if not model or fqn in uncached:
                continue

            # make a copy of remote models that depend on local models or in the downstream chain
            # without this, a SELECT * FROM local will not propogate properly because the downstream
            # model will get mutated (schema changes) but the object is the same as the remote cache
            if any(dep in uncached for dep in model.depends_on):
                uncached.add(fqn)
                self._models.update({fqn: model.copy(update={"mapping_schema": {}})})
                continue

        models = self._models
        if model_fqns is not None:
            models = UniqueKeyDict(
                "models", {fqn: model for fqn, model in self._models.items() if fqn in model_fqns}
            )

        update_model_schemas(
            self.dag,
            models=models,
            cache_dir=self.cache_dir,
        )

        for model in models.values():
            # The model definition can be validated correctly only after the schema is set.
            model.validate_definition()

    @t.overload
    def get_model(
        self, model_or_snapshot: ModelOrSnapshot, raise_if_missing: Literal[True] = True
    ) -> Model: ...

    @t.overload
    def get_model(
        self,
        model_or_snapshot: ModelOrSnapshot,
        raise_if_missing: Literal[False] = False,
    ) -> t.Optional[Model]: ...

    def get_model(
        self, model_or_snapshot: ModelOrSnapshot, raise_if_missing: bool = False
    ) -> t.Optional[Model]:
        """Returns a model with the given name or None if a model with such name doesn't exist.

        Args:
            model_or_snapshot: A model name, model, or snapshot.
            raise_if_missing: Raises an error if a model is not found.

        Returns:
            The expected model.
        """
        if isinstance(model_or_snapshot, Snapshot):
            return model_or_snapshot.model
        if not isinstance(model_or_snapshot, str):
            return model_or_snapshot

        try:
            # We should try all dialects referenced in the project for cases when models use mixed dialects.
            for dialect in self._all_dialects:
                normalized_name = normalize_model_name(
                    model_or_snapshot,
                    dialect=dialect,
                    default_catalog=self.default_catalog,
                )
                if normalized_name in self._models:
                    return self._models[normalized_name]
        except:
            pass

        if raise_if_missing:
            if model_or_snapshot.endswith((".sql", ".py")):
                msg = "Resolving models by path is not supported, please pass in the model name instead."
            else:
                msg = f"Cannot find model with name '{model_or_snapshot}'"

            raise SQLMeshError(msg)

        return None

    def new_selector(
        self,
        models: t.Optional[UniqueKeyDict[str, Model]] = None,
        dag: t.Optional[DAG[str]] = None,
        state_reader: t.Optional[StateReader] = None,
    ) -> Selector:
        """Returns a model selector over the given models (the project's by default)."""
        return self._selector_cls(
            state_reader or self.state_reader,
            models=models or self._models,
            context_path=self.path,
            dag=dag,
            default_catalog=self.default_catalog,
            dialect=self.default_dialect,
            cache_dir=self.cache_dir,
        )

    def render(
        self,
        model: Model,
        *,
        snapshots: t.Dict[str, Snapshot],
        engine_adapter: EngineAdapter,
        start: t.Optional[TimeLike] = None,
        end: t.Optional[TimeLike] = None,
        execution_time: t.Optional[TimeLike] = None,
        expand: t.Union[bool, t.Iterable[str]] = False,
        **kwargs: t.Any,
    ) -> exp.Expr:
        """Renders a model's query. See `Context.render` for the arguments.

        Args:
            snapshots: The snapshots that referenced models resolve to.
            engine_adapter: The engine adapter of the model's gateway, used by macros that
                inspect the warehouse and to read seeds.
        """
        from sqlmesh.core.context import ExecutionContext

        execution_time = execution_time or now()

        if expand and not isinstance(expand, bool):
            expand = {
                normalize_model_name(
                    x, default_catalog=self.default_catalog, dialect=self.default_dialect
                )
                for x in expand
            }

        expand = self.dag.upstream(model.fqn) if expand is True else expand or []

        if model.is_seed:
            import pandas as pd

            df = next(
                model.render(
                    context=ExecutionContext(
                        engine_adapter=engine_adapter,
                        snapshots=snapshots,
                        default_dialect=self.default_dialect,
                        default_catalog=self.default_catalog,
                    ),
                    start=start,
                    end=end,
                    execution_time=execution_time,
                    **kwargs,
                )
            )
            return next(pandas_to_sql(t.cast(pd.DataFrame, df), model.columns_to_types))

        deployability_index = DeployabilityIndex.create(snapshots.values(), start=start)

        return model.render_query_or_raise(
            start=start,
            end=end,
            execution_time=execution_time,
            snapshots=snapshots,
            expand=expand,
            deployability_index=deployability_index,
            engine_adapter=engine_adapter,
            **kwargs,
        )

    def format(
        self,
        transpile: t.Optional[str] = None,
        rewrite_casts: t.Optional[bool] = None,
        append_newline: t.Optional[bool] = None,
        *,
        check: t.Optional[bool] = None,
        paths: t.Optional[t.Tuple[t.Union[str, Path], ...]] = None,
        **kwargs: t.Any,
    ) -> bool:
        """Format all SQL models and audits. See `Context.format` for the arguments."""
        filtered_targets = [
            target
            for target in chain(self._models.values(), self._audits.values())
            if target._path is not None
            and target._path.suffix == ".sql"
            and (not paths or any(target._path.samefile(p) for p in paths))
        ]
        unformatted_file_paths = []

        for target in filtered_targets:
            if (
                target._path is None or target.formatting is False
            ):  # introduced to satisfy type checker as still want to pull filter out as many targets as possible before loop
                continue

            mode = "r" if check else "r+"
            with open(target._path, mode, encoding="utf-8") as file:
                before = file.read()

                after = self.format_file(
                    target,
                    before,
                    transpile=transpile,
                    rewrite_casts=rewrite_casts,
                    append_newline=append_newline,
                    **kwargs,
                )

                if not check:
                    file.seek(0)
                    file.write(after)
                    file.truncate()
                elif before != after:
                    unformatted_file_paths.append(target._path)

        if unformatted_file_paths:
            for path in unformatted_file_paths:
                self.console.log_status_update(f"{path} needs reformatting.")
            self.console.log_status_update(
                f"\n{len(unformatted_file_paths)} file(s) need reformatting."
            )
            return False

        return True

    def format_file(
        self,
        target: Model | Audit,
        before: str,
        *,
        transpile: t.Optional[str] = None,
        rewrite_casts: t.Optional[bool] = None,
        append_newline: t.Optional[bool] = None,
        **kwargs: t.Any,
    ) -> str:
        """Returns the formatted contents of a model or audit file."""
        expressions = parse(before, default_dialect=self.config_for_node(target).dialect)
        if transpile and is_meta_expression(expressions[0]):
            for prop in expressions[0].expressions:
                if prop.name.lower() == "dialect":
                    prop.replace(
                        exp.Property(
                            this="dialect",
                            value=exp.Literal.string(transpile or target.dialect),
                        )
                    )

        format_config = self.config_for_node(target).format
        after = format_model_expressions(
            expressions,
            transpile or target.dialect,
            rewrite_casts=(
                rewrite_casts if rewrite_casts is not None else not format_config.no_rewrite_casts
            ),
            **{**format_config.generator_options, **kwargs},
        )

        if append_newline is None:
            append_newline = format_config.append_newline
        if append_newline:
            after += "\n"

        return after

    def get_dag(self, select_models: t.Optional[t.Collection[str]] = None) -> DAG[str]:
        """Returns the model DAG, pruned to the selected models if any."""
        if select_models:
            return self.dag.prune(*self.new_selector().expand_model_selections(select_models))
        return self.dag

    def create_test(
        self,
        model: Model,
        input_queries: t.Dict[str, str],
        *,
        engine_adapter: EngineAdapter,
        test_engine_adapter: EngineAdapter,
        overwrite: bool = False,
        variables: t.Optional[t.Dict[str, str]] = None,
        path: t.Optional[str] = None,
        name: t.Optional[str] = None,
        include_ctes: bool = False,
    ) -> None:
        """Generates a unit test fixture for a model. See `Context.create_test` for the arguments.

        Args:
            input_queries: Queries keyed by the fully qualified name of the model they populate.
            engine_adapter: Runs the input queries.
            test_engine_adapter: Evaluates the model against the fixture's inputs.
        """
        generate_test(
            model=model,
            input_queries=input_queries,
            models=self._models,
            engine_adapter=engine_adapter,
            test_engine_adapter=test_engine_adapter,
            project_path=self.path,
            overwrite=overwrite,
            variables=variables,
            path=path,
            name=name,
            include_ctes=include_ctes,
        )

    def _models_for_paths(self, paths: t.List[Path]) -> t.List[Model]:
        """Resolves model file paths to the loaded models defined in them.

        Raises:
            SQLMeshError: If any of the paths doesn't define a model.
        """
        models_by_path: t.Dict[Path, t.List[Model]] = collections.defaultdict(list)
        for model in self._models.values():
            if model._path is not None:
                models_by_path[model._path.resolve()].append(model)

        models = []
        unknown_paths = []
        for path in paths:
            path_models = models_by_path.get(path.resolve())
            if path_models:
                models.extend(path_models)
            else:
                unknown_paths.append(str(path))

        if unknown_paths:
            raise SQLMeshError(
                f"No models were found at the following path(s): {', '.join(unknown_paths)}"
            )

        return models

    def lint_models(
        self,
        models: t.Optional[t.Iterable[t.Union[str, Model]]] = None,
        raise_on_error: bool = True,
        use_project_index: t.Optional[bool] = None,
        paths: t.Optional[t.Iterable[t.Union[str, Path]]] = None,
    ) -> t.List[AnnotatedRuleViolation]:
        """Lint the selected models. See `Context.lint_models` for the arguments."""
        models = list(models) if models is not None else []
        target_paths = [Path(path) for path in paths] if paths is not None else []

        # Fail fast on a mistyped path instead of loading and linting the whole project.
        directory_paths = [str(path) for path in target_paths if path.is_dir()]
        if directory_paths:
            raise SQLMeshError(
                f"Expected model files but got director{'ies' if len(directory_paths) > 1 else 'y'}: "
                f"{', '.join(directory_paths)}. Pass the model files themselves."
            )

        missing_paths = [str(path) for path in target_paths if not path.is_file()]
        if missing_paths:
            raise SQLMeshError(
                f"No models were found at the following path(s): {', '.join(missing_paths)}"
            )

        use_project_index = (
            self.config.linter.use_project_index if use_project_index is None else use_project_index
        )
        scoped = use_project_index and bool(models or target_paths)

        target_fqns = (
            {
                normalize_model_name(
                    model,
                    default_catalog=self.default_catalog,
                    dialect=self.default_dialect,
                )
                if isinstance(model, str)
                else model.fqn
                for model in models
            }
            if scoped
            else None
        )
        target_model_paths = (
            {path.resolve() for path in target_paths} if scoped and target_paths else None
        )

        # An already-loaded project does not otherwise enter the loading path. Reload when
        # indexed linting is requested for specific models so the scope is actually applied.
        if not self._loaded or scoped:
            self.load(
                model_fqns=target_fqns,
                use_project_index=use_project_index,
                model_paths=target_model_paths,
            )

        found_error = False

        model_list: t.Iterable[Model]
        if models or target_paths:
            # A model selected both by name and by path must only be linted once.
            selected_models: t.Dict[str, Model] = {}
            for model in models:
                selected_model = self.get_model(model, raise_if_missing=True)
                selected_models[selected_model.fqn] = selected_model
            for selected_model in self._models_for_paths(target_paths):
                selected_models[selected_model.fqn] = selected_model
            model_list = selected_models.values()
        else:
            model_list = self.models.values()

        all_violations = []
        for model in model_list:
            # Linter may be `None` if the project is not loaded yet
            if linter := self._linters.get(model.project):
                lint_violation, violations = (
                    linter.lint_model(model, self._context, console=self.console) or found_error
                )
                if lint_violation:
                    found_error = True
                all_violations.extend(violations)

        if raise_on_error and found_error:
            raise LinterError(
                "Linter detected errors in the code. Please fix them before proceeding."
            )

        return all_violations
