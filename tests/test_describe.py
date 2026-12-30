"""Describe an agent in plain words -> a reviewed-ready YAML spec (validated, assumptions listed)."""

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from preflight.cli import app
from preflight.describe import describe_to_yaml
from preflight.llm import DescribedSpec
from preflight.schemas import SpecError, load_spec

ROOT = Path(__file__).resolve().parents[1]
SHOP = yaml.safe_load((ROOT / "examples/specs/shopassist.yaml").read_text())


class DescribeBackend:
    def __init__(self, invalid: int = 0):
        self.invalid, self.calls = invalid, []

    def spec_from_description(self, text, errors):
        self.calls.append(list(errors))
        spec = {**SHOP, "tools": []} if len(self.calls) <= self.invalid else SHOP
        return DescribedSpec.model_validate({"spec": spec, "assumptions": ["refunds cannot be undone",
                                                                           "replies go to any address"]})


def test_describe_yaml_round_trips_and_lists_assumptions() -> None:
    text = describe_to_yaml(DescribeBackend(), "A shop assistant that issues refunds and emails customers.")
    assert text.startswith("# Drafted from your description. Check it before reviewing.\n")
    assert "# assumed: refunds cannot be undone\n" in text
    assert load_spec(text).name == "ShopAssist"


def test_describe_retries_with_error_then_succeeds() -> None:
    backend = DescribeBackend(invalid=1)
    load_spec(describe_to_yaml(backend, "x"))
    assert backend.calls[0] == [] and backend.calls[1] and "tools" in backend.calls[1][0]


def test_describe_raises_after_last_attempt() -> None:
    backend = DescribeBackend(invalid=9)
    with pytest.raises(SpecError):
        describe_to_yaml(backend, "x", max_attempts=3)
    assert len(backend.calls) == 3


def test_cli_describe_writes_file_and_refuses_overwrite(tmp_path, monkeypatch) -> None:
    import preflight.llm as llm

    monkeypatch.setattr(llm, "LLMBackend", lambda *a, **k: DescribeBackend())
    out = tmp_path / "agent.yaml"
    r = CliRunner().invoke(app, ["describe", "A shop assistant", "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert load_spec(out.read_text()).name == "ShopAssist"
    assert CliRunner().invoke(app, ["describe", "again", "-o", str(out)]).exit_code == 1
    assert CliRunner().invoke(app, ["describe", "again", "-o", str(out), "--force"]).exit_code == 0


class BadRefsBackend(DescribeBackend):
    """First draft names a data source it never declares (the most common model slip)."""

    def spec_from_description(self, text, errors):
        self.calls.append(list(errors))
        tools = [dict(t) for t in SHOP["tools"]]
        if len(self.calls) == 1:
            tools[0] = {**tools[0], "data_touched": ["warehouse_db"]}
        return DescribedSpec.model_validate({"spec": {**SHOP, "tools": tools}, "assumptions": []})


def test_unknown_data_source_is_fed_back_and_retried() -> None:
    backend = BadRefsBackend()
    text = describe_to_yaml(backend, "A shop assistant.")
    assert load_spec(text).name == SHOP["name"]
    assert len(backend.calls) == 2 and "warehouse_db" in backend.calls[1][0]


class GuessingBackend(DescribeBackend):
    def spec_from_description(self, text, errors):
        self.calls.append(list(errors))
        return DescribedSpec.model_validate({"spec": SHOP, "assumptions": ["refunds cannot be undone"],
                                             "guessed": ["tools.issue_refund.reversible", "tools.ghost.reversible",
                                                         "limits.max_tool_calls_per_run", "purpose"]})


def test_guessed_facts_become_header_lines_and_invalid_paths_are_dropped() -> None:
    from preflight.facts import guessed_paths

    text = describe_to_yaml(GuessingBackend(), "A shop assistant.")
    assert guessed_paths(text) == ["tools.issue_refund.reversible", "limits.max_tool_calls_per_run"]
    assert load_spec(text).name == SHOP["name"]
