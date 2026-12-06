"""Builds plans by comparing a loaded project with the state of an environment.

`Planner` is given a `ProjectLoader` and a `StateReader` and never writes state. It calls these
reads on the state reader: `get_environment`, `get_environment_statements` and `get_snapshots`
(directly, and through `ContextDiff` and the model selector), plus `max_interval_end_per_model`
and `refresh_snapshot_intervals`. The last two are only needed when the plan is not a `--run` plan.
"""

from __future__ import annotations

import logging
import sys
import typing as t
from datetime import datetime

from sqlmesh.core import constants as c
from sqlmesh.core.config import CategorizerConfig
from sqlmesh.core.config.root import RegexKeyDict
from sqlmesh.core.console import get_console
from sqlmesh.core.context_diff import ContextDiff
from sqlmesh.core.environment import Environment, EnvironmentNamingInfo
from sqlmesh.core.model import Model
from sqlmesh.core.plan import Plan, PlanBuilder
from sqlmesh.core.plan.definition import UserProvidedFlags
from sqlmesh.core.snapshot import Snapshot, SnapshotFingerprint
from sqlmesh.core.state_sync import StateReader
from sqlmesh.utils import UniqueKeyDict
from sqlmesh.utils.dag import DAG
from sqlmesh.utils.date import (
    TimeLike,
    make_exclusive,
    now,
    to_datetime,
    to_timestamp,
)
from sqlmesh.utils.errors import PlanError, SQLMeshError

if t.TYPE_CHECKING:
    from sqlmesh.core.console import Console
    from sqlmesh.core.project_loader import ProjectLoader
    from sqlmesh.core.snapshot import Node

logger = logging.getLogger(__name__)


class Planner:
    """Diffs a loaded project against an environment and builds plans.

    Args:
        project: The loaded project.
        state_reader: Where environments, snapshots and their intervals are read from.
        console: Where warnings and the environment diff are shown.
        environment_ttl: How long development environments live, unless pinned.
        pinned_environments: Environments that never expire.
        auto_categorize_changes: The default categorizer config.
        environment_catalog_mapping: Returns the mapping of environment names to the catalogs their
            views live in. Called only when needed, since it may connect to the warehouse.
        plan_preview_enabled: Returns whether forward-only previews are enabled by default.
        run_tests: Runs the project's unit tests for a plan. Called with `skip_tests`,
            `test_changed_only` and `model_names`; raises `PlanError` if a test fails.
        apply: Applies a plan. Handed to the plan builder for `PlanBuilder.apply`.
        plan_builder_type: The plan builder class.
    """

    def __init__(
        self,
        project: ProjectLoader,
        state_reader: StateReader,
        *,
        console: t.Optional[Console] = None,
        environment_ttl: t.Optional[str] = None,
        pinned_environments: t.Collection[str] = (),
        auto_categorize_changes: t.Optional[CategorizerConfig] = None,
        environment_catalog_mapping: t.Optional[t.Callable[[], RegexKeyDict]] = None,
        plan_preview_enabled: t.Callable[[], bool] = lambda: False,
        run_tests: t.Optional[t.Callable[..., t.Any]] = None,
        apply: t.Optional[t.Callable[[Plan], None]] = None,
        plan_builder_type: t.Type[PlanBuilder] = PlanBuilder,
    ):
        self.project = project
        self.state_reader = state_reader
        self.config = project.config
        self.console = console or get_console()
        self.environment_ttl = environment_ttl
        self.pinned_environments = pinned_environments
        self.auto_categorize_changes = (
            auto_categorize_changes
            if auto_categorize_changes is not None
            else self.config.plan.auto_categorize_changes
        )
        self._get_environment_catalog_mapping = environment_catalog_mapping or (
            lambda: self.config.environment_catalog_mapping
        )
        self._plan_preview_enabled = plan_preview_enabled
        self._run_tests = run_tests
        self._apply = apply
        self.plan_builder_type = plan_builder_type

    def plan_builder(
        self,
        environment: t.Optional[str] = None,
        *,
        start: t.Optional[TimeLike] = None,
        end: t.Optional[TimeLike] = None,
        execution_time: t.Optional[TimeLike] = None,
        create_from: t.Optional[str] = None,
        skip_tests: t.Optional[bool] = None,
        test_changed_only: t.Optional[bool] = None,
        restate_models: t.Optional[t.Iterable[str]] = None,
        no_gaps: t.Optional[bool] = None,
        skip_backfill: t.Optional[bool] = None,
        empty_backfill: t.Optional[bool] = None,
        forward_only: t.Optional[bool] = None,
        allow_destructive_models: t.Optional[t.Collection[str]] = None,
        allow_additive_models: t.Optional[t.Collection[str]] = None,
        no_auto_categorization: t.Optional[bool] = None,
        effective_from: t.Optional[TimeLike] = None,
        include_unmodified: t.Optional[bool] = None,
        select_models: t.Optional[t.Collection[str]] = None,
        backfill_models: t.Optional[t.Collection[str]] = None,
        categorizer_config: t.Optional[CategorizerConfig] = None,
        enable_preview: t.Optional[bool] = None,
        preview_start: t.Optional[TimeLike] = None,
        preview_min_intervals: t.Optional[int] = None,
        run: t.Optional[bool] = None,
        diff_rendered: t.Optional[bool] = None,
        skip_linter: t.Optional[bool] = None,
        explain: t.Optional[bool] = None,
        ignore_cron: t.Optional[bool] = None,
        min_intervals: t.Optional[int] = None,
        always_include_local_changes: t.Optional[bool] = None,
    ) -> PlanBuilder:
        """Creates a plan builder. See `Context.plan_builder` for the arguments."""
        kwargs: t.Dict[str, t.Optional[UserProvidedFlags]] = {
            "start": start,
            "end": end,
            "execution_time": execution_time,
            "create_from": create_from,
            "skip_tests": skip_tests,
            "test_changed_only": test_changed_only,
            "restate_models": list(restate_models) if restate_models is not None else None,
            "no_gaps": no_gaps,
            "skip_backfill": skip_backfill,
            "empty_backfill": empty_backfill,
            "forward_only": forward_only,
            "allow_destructive_models": list(allow_destructive_models)
            if allow_destructive_models is not None
            else None,
            "allow_additive_models": list(allow_additive_models)
            if allow_additive_models is not None
            else None,
            "no_auto_categorization": no_auto_categorization,
            "effective_from": effective_from,
            "include_unmodified": include_unmodified,
            "select_models": list(select_models) if select_models is not None else None,
            "backfill_models": list(backfill_models) if backfill_models is not None else None,
            "enable_preview": enable_preview,
            "preview_start": preview_start,
            "preview_min_intervals": preview_min_intervals,
            "run": run,
            "diff_rendered": diff_rendered,
            "skip_linter": skip_linter,
            "min_intervals": min_intervals,
        }
        user_provided_flags: t.Dict[str, UserProvidedFlags] = {
            k: v for k, v in kwargs.items() if v is not None
        }

        skip_tests = explain or skip_tests or False
        test_changed_only = test_changed_only or False

        if skip_tests and test_changed_only:
            raise PlanError("Cannot combine --skip-tests with --test-changed-only.")

        no_gaps = no_gaps or False
        skip_backfill = skip_backfill or False
        empty_backfill = empty_backfill or False
        run = run or False
        diff_rendered = diff_rendered or False
        skip_linter = skip_linter or False
        min_intervals = min_intervals or 0

        environment = environment or self.config.default_target_environment
        environment = Environment.sanitize_name(environment)
        is_dev = environment != c.PROD

        if include_unmodified is None:
            include_unmodified = self.config.plan.include_unmodified

        if skip_backfill and not no_gaps and not is_dev:
            # note: we deliberately don't mention the --no-gaps flag in case the plan came from the sqlmesh_dbt command
            # todo: perhaps we could have better error messages if we check sys.argv[0] for which cli is running?
            self.console.log_warning(
                "Skipping the backfill stage for production can lead to unexpected results, such as tables being empty or incremental data with non-contiguous time ranges being made available.\n"
                "If you are doing this deliberately to create an empty version of a table to test a change, please consider using Virtual Data Environments instead."
            )

        if not skip_linter:
            self.project.lint_models()

        environment_ttl = (
            self.environment_ttl if environment not in self.pinned_environments else None
        )

        model_selector = self.project.new_selector(state_reader=self.state_reader)

        if allow_destructive_models:
            expanded_destructive_models = model_selector.expand_model_selections(
                allow_destructive_models
            )
        else:
            expanded_destructive_models = None

        if allow_additive_models:
            expanded_additive_models = model_selector.expand_model_selections(allow_additive_models)
        else:
            expanded_additive_models = None

        if backfill_models:
            backfill_models = model_selector.expand_model_selections(backfill_models)
        else:
            backfill_models = None

        models_override: t.Optional[UniqueKeyDict[str, Model]] = None
        selected_fqns: t.Set[str] = set()
        selected_deletion_fqns: t.Set[str] = set()
        if select_models:
            try:
                models_override, selected_fqns = model_selector.select_models(
                    select_models,
                    environment,
                    fallback_env_name=create_from or c.PROD,
                    ensure_finalized_snapshots=self.config.plan.use_finalized_state,
                )
            except SQLMeshError as e:
                logger.exception(e)  # ensure the full stack trace is logged
                raise PlanError(
                    f"{e}\nCheck the SQLMesh log file for the full stack trace.\nIf the model has been fixed locally, please ensure that the --select-model expression includes it."
                )
            if not backfill_models:
                # Only backfill selected models unless explicitly specified.
                backfill_models = model_selector.expand_model_selections(select_models)

            if not backfill_models:
                # The selection matched nothing locally. Check whether it matched models
                # in the deployed environment that were deleted locally.
                selected_deletion_fqns = selected_fqns - set(self.project._models)

        expanded_restate_models = None
        if restate_models is not None:
            # Restatements operate entirely against state. Build a dedicated
            # selector over the union of local and environment models so that
            # both name lookup and upstream expansion (e.g. ``-r '+model'``)
            # reach dependencies that only exist in the target environment.
            env_models_for_restate = model_selector._load_env_models(
                environment,
                fallback_env_name=create_from or c.PROD,
                ensure_finalized_snapshots=self.config.plan.use_finalized_state,
            )
            restate_models_combined: UniqueKeyDict[str, Model] = UniqueKeyDict("models")
            for fqn, model in {**env_models_for_restate, **self.project._models}.items():
                restate_models_combined[fqn] = model
            restate_dag: DAG[str] = DAG()
            for fqn, model in restate_models_combined.items():
                restate_dag.add(fqn, model.depends_on)
            restate_selector = self.project.new_selector(
                models=restate_models_combined, dag=restate_dag, state_reader=self.state_reader
            )
            expanded_restate_models = restate_selector.expand_model_selections(restate_models)

        if (restate_models is not None and not expanded_restate_models) or (
            backfill_models is not None and not backfill_models and not selected_deletion_fqns
        ):
            raise PlanError(
                "Selector did not return any models. Please check your model selection and try again."
            )

        if always_include_local_changes is None:
            # default behaviour - if restatements are detected; we operate entirely out of state and ignore local changes
            force_no_diff = restate_models is not None or (
                backfill_models is not None and not backfill_models and not selected_deletion_fqns
            )
        else:
            force_no_diff = not always_include_local_changes

        snapshots = self.snapshots(models_override)
        context_diff = self.context_diff(
            environment or c.PROD,
            snapshots=snapshots,
            create_from=create_from,
            force_no_diff=force_no_diff,
            ensure_finalized_snapshots=self.config.plan.use_finalized_state,
            diff_rendered=diff_rendered,
            always_recreate_environment=self.config.plan.always_recreate_environment,
        )
        modified_model_names = {
            *context_diff.modified_snapshots,
            *[s.name for s in context_diff.added],
        }

        plan_test_model_names: t.Set[str] = {
            *modified_model_names,
            *(expanded_restate_models or set()),
        }
        if select_models and test_changed_only:
            plan_test_model_names &= selected_fqns

        if self._run_tests is not None:
            self._run_tests(
                skip_tests=skip_tests,
                test_changed_only=test_changed_only,
                model_names=plan_test_model_names,
            )

        if (
            is_dev
            and not include_unmodified
            and backfill_models is None
            and expanded_restate_models is None
        ):
            # Only backfill modified and added models.
            # This ensures that no models outside the impacted sub-DAG(s) will be backfilled unexpectedly.
            backfill_models = modified_model_names or None

        max_interval_end_per_model = None
        default_start, default_end = None, None
        if not run:
            ignore_cron = False
            max_interval_end_per_model = self._get_max_interval_end_per_model(
                snapshots, backfill_models
            )
            # If no end date is specified, use the max interval end from prod
            # to prevent unintended evaluation of the entire DAG.
            default_start, default_end = self._get_plan_default_start_end(
                snapshots,
                max_interval_end_per_model,
                backfill_models,
                modified_model_names,
                execution_time or now(),
            )

            execution_time_ts = to_timestamp(execution_time) if execution_time is not None else None
            if (
                execution_time_ts is not None
                and end is None
                and default_end is not None
                and execution_time_ts > default_end
            ):
                # An explicit execution time is the plan's effective "now", so the default end may
                # extend past the recorded prod frontier (as an explicit `end` already does via
                # PlanBuilder.override_end). Raising every per-model cap to it keeps a plain
                # `plan --execution-time X` in step with `plan --run --execution-time X`, which
                # already runs with no caps.
                default_end = execution_time_ts
                execution_time_dt = to_datetime(execution_time_ts)
                max_interval_end_per_model = {
                    model_fqn: max(interval_end, execution_time_dt)
                    for model_fqn, interval_end in max_interval_end_per_model.items()
                }

            # Refresh snapshot intervals to ensure that they are up to date with values reflected in the max_interval_end_per_model.
            self.state_reader.refresh_snapshot_intervals(context_diff.snapshots.values())

        start_override_per_model = self._calculate_start_override_per_model(
            min_intervals,
            start or default_start,
            end or default_end,
            execution_time or now(),
            backfill_models,
            snapshots,
            max_interval_end_per_model,
        )

        if not self.config.virtual_environment_mode.is_full:
            forward_only = True
        elif forward_only is None:
            forward_only = self.config.plan.forward_only

        # When handling prod restatements, only clear intervals from other model versions if we are using full virtual environments
        # If we are not, then there is no point, because none of the data in dev environments can be promoted by definition
        restate_all_snapshots = (
            expanded_restate_models is not None
            and not is_dev
            and self.config.virtual_environment_mode.is_full
        )

        return self.plan_builder_type(
            context_diff=context_diff,
            start=start,
            end=end,
            execution_time=execution_time,
            apply=self._apply,
            restate_models=expanded_restate_models,
            restate_all_snapshots=restate_all_snapshots,
            backfill_models=backfill_models,
            no_gaps=no_gaps,
            skip_backfill=skip_backfill,
            empty_backfill=empty_backfill,
            is_dev=is_dev,
            forward_only=forward_only,
            allow_destructive_models=expanded_destructive_models,
            allow_additive_models=expanded_additive_models,
            environment_ttl=environment_ttl,
            environment_suffix_target=self.config.environment_suffix_target,
            environment_catalog_mapping=self._get_environment_catalog_mapping(),
            categorizer_config=categorizer_config or self.auto_categorize_changes,
            auto_categorization_enabled=not no_auto_categorization,
            effective_from=effective_from,
            include_unmodified=include_unmodified,
            default_start=default_start,
            default_end=default_end,
            enable_preview=(
                enable_preview if enable_preview is not None else self._plan_preview_enabled()
            ),
            preview_start=preview_start,
            preview_min_intervals=preview_min_intervals or 0,
            end_bounded=not run,
            ensure_finalized_snapshots=self.config.plan.use_finalized_state,
            start_override_per_model=start_override_per_model,
            end_override_per_model=max_interval_end_per_model,
            console=self.console,
            user_provided_flags=user_provided_flags,
            selected_models={
                dbt_unique_id
                for model in model_selector.expand_model_selections(select_models or "*")
                if (dbt_unique_id := snapshots[model].node.dbt_unique_id)
            },
            explain=explain or False,
            ignore_cron=ignore_cron or False,
        )

    def diff(self, environment: t.Optional[str] = None, detailed: bool = False) -> bool:
        """Shows a diff of the project with a given environment. See `Context.diff`."""
        environment = environment or self.config.default_target_environment
        environment = Environment.sanitize_name(environment)
        context_diff = self.context_diff(environment)
        self.console.show_environment_difference_summary(
            context_diff,
            no_diff=not detailed,
        )
        if context_diff.has_changes:
            self.console.show_model_difference_summary(
                context_diff,
                EnvironmentNamingInfo.from_environment_catalog_mapping(
                    self._get_environment_catalog_mapping(),
                    name=environment,
                    suffix_target=self.config.environment_suffix_target,
                    normalize_name=context_diff.normalize_environment_name,
                ),
                self.project.default_catalog,
                no_diff=not detailed,
            )
        return context_diff.has_changes

    def snapshots(
        self, models_override: t.Optional[UniqueKeyDict[str, Model]] = None
    ) -> t.Dict[str, Snapshot]:
        """Snapshots of the project's nodes, using the stored instance when state has one."""
        nodes = {**(models_override or self.project._models), **self.project._standalone_audits}
        snapshots = self._nodes_to_snapshots(nodes)
        stored_snapshots = self.state_reader.get_snapshots(snapshots.values())

        unrestorable_snapshots = {
            snapshot
            for snapshot in stored_snapshots.values()
            if snapshot.name in nodes and snapshot.unrestorable
        }
        if unrestorable_snapshots:
            for snapshot in unrestorable_snapshots:
                logger.info(
                    "Found a unrestorable snapshot %s. Restamping the model...", snapshot.name
                )
                node = nodes[snapshot.name]
                nodes[snapshot.name] = node.copy(
                    update={"stamp": f"revert to {snapshot.identifier}"}
                )
            snapshots = self._nodes_to_snapshots(nodes)
            stored_snapshots = self.state_reader.get_snapshots(snapshots.values())

        for snapshot in stored_snapshots.values():
            # Keep the original model instance to preserve the query cache.
            snapshot.node = snapshots[snapshot.name].node

        return {name: stored_snapshots.get(s.snapshot_id, s) for name, s in snapshots.items()}

    def context_diff(
        self,
        environment: str,
        snapshots: t.Optional[t.Dict[str, Snapshot]] = None,
        create_from: t.Optional[str] = None,
        force_no_diff: bool = False,
        ensure_finalized_snapshots: bool = False,
        diff_rendered: bool = False,
        always_recreate_environment: bool = False,
    ) -> ContextDiff:
        """Compares the project's snapshots with the given environment."""
        environment = Environment.sanitize_name(environment)
        if force_no_diff:
            return ContextDiff.create_no_diff(environment, self.state_reader)

        return ContextDiff.create(
            environment,
            snapshots=snapshots or self.snapshots(),
            create_from=create_from or c.PROD,
            state_reader=self.state_reader,
            provided_requirements=self.project._requirements,
            excluded_requirements=self.project._excluded_requirements,
            ensure_finalized_snapshots=ensure_finalized_snapshots,
            diff_rendered=diff_rendered,
            environment_statements=self.project._environment_statements,
            gateway_managed_virtual_layer=self.config.gateway_managed_virtual_layer,
            infer_python_dependencies=self.config.infer_python_dependencies,
            always_recreate_environment=always_recreate_environment,
        )

    def _nodes_to_snapshots(self, nodes: t.Dict[str, Node]) -> t.Dict[str, Snapshot]:
        snapshots: t.Dict[str, Snapshot] = {}
        fingerprint_cache: t.Dict[str, SnapshotFingerprint] = {}

        for node in nodes.values():
            kwargs: t.Dict[str, t.Any] = {}
            if node.project in self.project._projects:
                config = self.project.config_for_node(node)
                kwargs["ttl"] = config.snapshot_ttl
                kwargs["table_naming_convention"] = config.physical_table_naming_convention

            snapshot = Snapshot.from_node(
                node,
                nodes=nodes,
                cache=fingerprint_cache,
                **kwargs,
            )
            snapshots[snapshot.name] = snapshot
        return snapshots

    def _get_plan_default_start_end(
        self,
        snapshots: t.Dict[str, Snapshot],
        max_interval_end_per_model: t.Dict[str, datetime],
        backfill_models: t.Optional[t.Set[str]],
        modified_model_names: t.Set[str],
        execution_time: t.Optional[TimeLike] = None,
    ) -> t.Tuple[t.Optional[int], t.Optional[int]]:
        # exclude seeds so their stale interval ends does not become the default plan end date
        # when they're the only ones that contain intervals in this plan
        non_seed_interval_ends = {
            model_fqn: end
            for model_fqn, end in max_interval_end_per_model.items()
            if model_fqn not in snapshots or not snapshots[model_fqn].is_seed
        }
        if not non_seed_interval_ends:
            return None, None

        default_end = to_timestamp(max(non_seed_interval_ends.values()))
        default_start: t.Optional[int] = None
        # Infer the default start by finding the smallest interval start that corresponds to the default end.
        for model_name in backfill_models or modified_model_names or max_interval_end_per_model:
            if model_name not in snapshots:
                continue
            node = snapshots[model_name].node
            interval_unit = node.interval_unit
            default_start = min(
                default_start or sys.maxsize,
                to_timestamp(
                    interval_unit.cron_prev(
                        interval_unit.cron_floor(
                            max_interval_end_per_model.get(
                                model_name, node.cron_floor(default_end)
                            ),
                        ),
                        estimate=True,
                    )
                ),
            )

        if execution_time and to_timestamp(default_end) > to_timestamp(execution_time):
            # the end date can't be in the future, which can happen if a specific `execution_time` is set and prod intervals
            # are newer than it
            default_end = to_timestamp(execution_time)

        return default_start, default_end

    def _calculate_start_override_per_model(
        self,
        min_intervals: t.Optional[int],
        plan_start: t.Optional[TimeLike],
        plan_end: t.Optional[TimeLike],
        plan_execution_time: TimeLike,
        backfill_model_fqns: t.Optional[t.Set[str]],
        snapshots_by_model_fqn: t.Dict[str, Snapshot],
        end_override_per_model: t.Optional[t.Dict[str, datetime]],
    ) -> t.Dict[str, datetime]:
        if not min_intervals or not backfill_model_fqns or not plan_start:
            # If there are no models to backfill, there are no intervals to consider for backfill, so we dont need to consider a minimum number
            # If the plan doesnt have a start date, all intervals are considered already so we dont need to consider a minimum number
            # If we dont have a minimum number of intervals to consider, then we dont need to adjust the start date on a per-model basis
            return {}

        start_overrides: t.Dict[str, datetime] = {}
        end_override_per_model = end_override_per_model or {}

        plan_execution_time_dt = to_datetime(plan_execution_time)
        plan_start_dt = to_datetime(plan_start, relative_base=plan_execution_time_dt)
        plan_end_dt = to_datetime(
            plan_end or plan_execution_time_dt, relative_base=plan_execution_time_dt
        )

        # we need to take the DAG into account so that parent models can be expanded to cover at least as much as their children
        # for example, A(hourly) <- B(daily)
        # if min_intervals=1, A would have 1 hour and B would have 1 day
        # but B depends on A so in order for B to have 1 valid day, A needs to be expanded to 24 hours
        backfill_dag: DAG[str] = DAG()
        for fqn in backfill_model_fqns:
            backfill_dag.add(
                fqn,
                [
                    p.name
                    for p in snapshots_by_model_fqn[fqn].parents
                    if p.name in backfill_model_fqns
                ],
            )

        # start from the leaf nodes and work back towards the root because the min_start at the root node is determined by the calculated starts in the leaf nodes
        reversed_dag = backfill_dag.reversed
        graph = reversed_dag.graph

        for model_fqn in reversed_dag:
            # Get the earliest start from all immediate children of this snapshot
            # this works because topological ordering guarantees that they've already been visited
            # and we always set a start override
            min_child_start = min(
                [start_overrides[immediate_child_fqn] for immediate_child_fqn in graph[model_fqn]],
                default=plan_start_dt,
            )

            snapshot = snapshots_by_model_fqn.get(model_fqn)

            if not snapshot:
                continue

            starting_point = end_override_per_model.get(model_fqn, plan_end_dt)
            if node_end := snapshot.node.end:
                # if we dont do this, if the node end is a *date* (as opposed to a timestamp)
                # we end up incorrectly winding back an extra day
                node_end_dt = make_exclusive(node_end)

                if node_end_dt < plan_end_dt:
                    # if the model has an end date that has already elapsed, use that as a starting point for calculating min_intervals
                    # instead of the plan end. If we use the plan end, we will return intervals in the future which are invalid
                    starting_point = node_end_dt

            snapshot_start = snapshot.node.cron_floor(starting_point)

            for _ in range(min_intervals):
                # wind back the starting point by :min_intervals intervals to arrive at the minimum snapshot start date
                snapshot_start = snapshot.node.cron_prev(snapshot_start)

            start_overrides[model_fqn] = min(min_child_start, snapshot_start)

        return start_overrides

    def _get_max_interval_end_per_model(
        self, snapshots: t.Dict[str, Snapshot], backfill_models: t.Optional[t.Set[str]]
    ) -> t.Dict[str, datetime]:
        models_for_interval_end = (
            self._get_models_for_interval_end(snapshots, backfill_models)
            if backfill_models is not None
            else None
        )
        return {
            model_fqn: to_datetime(ts)
            for model_fqn, ts in self.state_reader.max_interval_end_per_model(
                c.PROD,
                models=models_for_interval_end,
                ensure_finalized_snapshots=self.config.plan.use_finalized_state,
            ).items()
        }

    @staticmethod
    def _get_models_for_interval_end(
        snapshots: t.Dict[str, Snapshot], backfill_models: t.Set[str]
    ) -> t.Set[str]:
        models_for_interval_end = set()
        models_stack = list(backfill_models)
        while models_stack:
            next_model = models_stack.pop()
            if next_model not in snapshots:
                continue
            models_for_interval_end.add(next_model)
            models_stack.extend(
                s.name
                for s in snapshots[next_model].parents
                if s.name not in models_for_interval_end
            )
        return models_for_interval_end
