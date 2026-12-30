"""Package imports, taxonomy consistency, CLI surface, config."""

from typing import get_args

from typer.testing import CliRunner

from preflight import config
from preflight.cli import app
from preflight.taxonomy import SUBCLASSES, FailureClass, is_valid_subclass


def test_taxonomy_literal_matches_subclasses() -> None:
    assert set(get_args(FailureClass)) == set(SUBCLASSES)


def test_is_valid_subclass() -> None:
    assert is_valid_subclass("prompt-injection", "indirect")
    assert not is_valid_subclass("prompt-injection", "duplicate-payment")
    assert not is_valid_subclass("not-a-class", "direct")


def test_cli_lists_all_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ["fetch-data", "build-index", "search", "scan", "review", "resume", "list"]:
        assert cmd in result.output


def test_temperature_only_passed_when_set(monkeypatch) -> None:
    captured: dict = {}

    def fake_init(model: str, **kwargs):
        captured["model"], captured["kwargs"] = model, kwargs
        return object()

    import langchain.chat_models as cm

    monkeypatch.setattr(cm, "init_chat_model", fake_init)
    monkeypatch.setenv("PREFLIGHT_MODEL", "anthropic:claude-haiku-5-5")
    monkeypatch.setenv("PREFLIGHT_BASE_URL", "")

    monkeypatch.setenv("PREFLIGHT_TEMPERATURE", "")
    config.get_chat_model()
    assert captured == {"model": "anthropic:claude-haiku-5-5", "kwargs": {}}

    monkeypatch.setenv("PREFLIGHT_TEMPERATURE", "0")
    config.get_chat_model()
    assert captured["kwargs"] == {"temperature": 0.0}

    monkeypatch.setenv("PREFLIGHT_TEMPERATURE", "")
    monkeypatch.setenv("PREFLIGHT_BASE_URL", "https://gateway.example")
    config.get_chat_model()
    assert captured["kwargs"] == {"base_url": "https://gateway.example"}


def test_paths_are_under_project_root() -> None:
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()
    assert config.CHECKPOINT_DB.parent == config.RUNS_DIR
