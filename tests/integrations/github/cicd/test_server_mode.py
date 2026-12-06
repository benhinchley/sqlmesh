import typing as t
from pathlib import Path

import pytest
from pytest_mock.plugin import MockerFixture

from sqlmesh.core.config import CategorizerConfig, Config, ModelDefaultsConfig
from sqlmesh.core.config.server import ServerConfig
from sqlmesh.integrations.github.cicd import command
from sqlmesh.integrations.github.cicd.config import GithubCICDBotConfig
from sqlmesh.integrations.github.cicd.controller import GithubCheckConclusion
from sqlmesh.utils.date import now_timestamp
from sqlmesh.server.client import RemoteServerClient
from tests.integrations.github.cicd.conftest import MockIssueComment

pytestmark = [pytest.mark.slow, pytest.mark.github]

pytest.importorskip("uvicorn")

from tests.server.test_server import (  # noqa: E402
    CI_TOKEN,
    DEV_TOKEN,
    _Server,
    _server_config,
)


@pytest.fixture
def server_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> t.Iterator[str]:
    from sqlmesh.server.main import create_app

    monkeypatch.setenv("TEST_CI_TOKEN", CI_TOKEN)
    monkeypatch.setenv("TEST_DEV_TOKEN", DEV_TOKEN)
    with _Server(create_app(_server_config(tmp_path / "warehouse.duckdb"))) as url:
        yield url


def _token_only_config(url: str) -> Config:
    from examples.sushi.config import before_all  # type: ignore

    # All the CI job holds: the project, where the server is, and a token. No warehouse.
    return Config(
        model_defaults=ModelDefaultsConfig(dialect="duckdb"),
        before_all=before_all,
        server=ServerConfig(url=url, token=CI_TOKEN),
    )


def test_bot_plans_applies_and_invalidates_a_pr_environment_through_the_server(
    server_url: str,
    github_client,
    make_controller,
    make_mock_check_run,
    make_mock_issue_comment,
    mocker: MockerFixture,
) -> None:
    mock_repo = github_client.get_repo()
    mock_repo.create_check_run = mocker.MagicMock(
        side_effect=lambda **kwargs: make_mock_check_run(**kwargs)
    )
    created_comments: t.List[MockIssueComment] = []
    mock_issue = mock_repo.get_issue()
    mock_issue.create_comment = mocker.MagicMock(
        side_effect=lambda comment: make_mock_issue_comment(
            comment=comment, created_comments=created_comments
        )
    )
    mock_issue.get_comments = mocker.MagicMock(side_effect=lambda: created_comments)

    controller = make_controller(
        "tests/fixtures/github/pull_request_synchronized.json",
        github_client,
        bot_config=GithubCICDBotConfig(
            auto_categorize_changes=CategorizerConfig.all_full(),
            skip_pr_backfill=False,
            invalidate_environment_after_deploy=True,
            # The server's policy lets CI apply pr_* environments.
            pr_environment_name="pr",
        ),
        mock_out_context=False,
        config=_token_only_config(server_url),
    )
    context = controller._context
    assert context._remote is not None and context._state_sync is None

    # Prod exists first, deployed by CI through the same server.
    context.plan("prod", auto_apply=True, no_prompts=True, skip_tests=True)
    model = context.get_model("sushi.customers")
    project = Path(context.path)
    (project / "models" / "customers.sql").write_text(
        (project / "models" / "customers.sql")
        .read_text()
        .replace("WHERE o.customer_id > 0", "WHERE o.customer_id > 1", 1)
    )
    context.load()
    assert context.get_model("sushi.customers").data_hash != model.data_hash

    assert command._update_pr_environment(controller)

    env_name = controller.pr_environment_name
    assert env_name == "pr_2"
    remote = RemoteServerClient(server_url, CI_TOKEN)
    env = remote.state_reader.get_environment(env_name)
    assert env and env.finalized_ts

    runs = controller._check_run_mapping["SQLMesh - PR Environment Synced"].all_kwargs
    assert GithubCheckConclusion(runs[-1]["conclusion"]).is_success
    summary = runs[-1]["output"]["summary"]
    assert "sushi.customers" in summary
    assert f"**Applied by SQLMesh server** `{server_url}`" in summary
    assert context.last_job and context.last_job.id in summary

    # The bot can also tear the PR environment down with only its token.
    controller.try_invalidate_pr_environment()
    env = remote.state_reader.get_environment(env_name)
    assert env and env.expiration_ts and env.expiration_ts <= now_timestamp()
