"""Design companion: accept/reject decisions, fix fields on risks, MIT risk domains."""

from typing import get_args

import pytest
from pydantic import ValidationError

from preflight.schemas import ReviewResponse, Risk, RiskDecision
from preflight.taxonomy import MIT_DOMAIN, FailureClass, mit_domain


def test_decision_is_accept_or_reject_only() -> None:
    RiskDecision(risk_id="R1", decision="accept")
    RiskDecision(risk_id="R1", decision="reject")
    with pytest.raises(ValidationError):
        RiskDecision(risk_id="R1", decision="mitigate")
    assert set(RiskDecision.model_fields) == {"risk_id", "decision"}
    assert set(ReviewResponse.model_fields) == {"decisions"}


def test_risk_has_fix_fields() -> None:
    r = Risk(risk_id="R1", title="t", failure_class="hallucination", affected_tools=[], likelihood="low",
             impact="low", rationale="r", mitigations=[{"type": "other", "detail": "d"}],
             prompt_rule="Never promise refunds.", fix_evidence_ids=["pattern:x"])
    assert r.prompt_rule == "Never promise refunds." and r.fix_evidence_ids == ["pattern:x"]
    assert Risk(**{**r.model_dump(), "prompt_rule": None, "fix_evidence_ids": []}).prompt_rule is None
    with pytest.raises(ValidationError):
        Risk(**{**r.model_dump(), "fix_evidence_ids": ["a", "b", "c"]})


def test_every_failure_class_has_an_mit_domain() -> None:
    assert set(MIT_DOMAIN) == set(get_args(FailureClass))
    assert all(v[0].isdigit() for v in MIT_DOMAIN.values())
    assert mit_domain("hallucination").startswith("3.1") and mit_domain("nonsense").startswith("7")
