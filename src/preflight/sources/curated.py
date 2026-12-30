"""Hand-written safer-design patterns (corpus/curated/patterns.yaml) -> `defenses` collection."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from preflight.config import PROJECT_ROOT
from preflight.corpus import EvidenceRecord, content_hash
from preflight.taxonomy import SUBCLASSES

CURATED_DIR = PROJECT_ROOT / "corpus" / "curated"
PATTERNS_PATH = CURATED_DIR / "patterns.yaml"
SOURCE_NAME = "Pre-Flight patterns"
PATTERNS_DATE = "2026-01-01"     # curated set is undated; treated as known before every golden case


class PatternSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    url: HttpUrl


class Pattern(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str
    addresses: list[str] = Field(min_length=1)
    summary: str
    trade_off: str
    patch_hint: list[dict] | None
    sources: list[PatternSource] = Field(min_length=1)

    @field_validator("addresses")
    @classmethod
    def _known_classes(cls, v: list[str]) -> list[str]:
        bad = [c for c in v if c not in SUBCLASSES]
        if bad:
            raise ValueError(f"unknown failure class(es): {bad}")
        return v

    @field_validator("patch_hint")
    @classmethod
    def _ops_named(cls, v: list[dict] | None) -> list[dict] | None:
        for op in v or []:
            if "op" not in op:
                raise ValueError(f"patch_hint item without 'op': {op}")
        return v


def load_patterns(path: Path = PATTERNS_PATH) -> list[Pattern]:
    """Parse and validate patterns.yaml; ids must be unique."""
    patterns = [Pattern.model_validate(p) for p in yaml.safe_load(path.read_text())]
    ids = [p.id for p in patterns]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate pattern ids: {dupes}")
    return patterns


def pattern_text(p: Pattern) -> str:
    return "\n".join([f"TITLE: {p.title}", f"SUMMARY: {p.summary}", f"TRADE-OFF: {p.trade_off}",
                      f"ADDRESSES: {', '.join(p.addresses)}"])


def to_record(p: Pattern, fetched_at: str = "") -> EvidenceRecord:
    text = pattern_text(p)
    url = str(p.sources[0].url)
    return EvidenceRecord(
        evidence_id=f"pattern:{p.id}", source="curated", kind="pattern", collection="defenses",
        title=p.title, text=text, date=PATTERNS_DATE, url=url, failure_classes=list(p.addresses),
        license="own", verified=True, content_hash=content_hash(p.title, text), fetched_at=fetched_at,
        extra={"source_name": SOURCE_NAME, "permalink": url, "incident_type": "pattern",
               "trade_off": p.trade_off, "patch_hint": p.patch_hint or [],
               "sources": [{"title": s.title, "url": str(s.url)} for s in p.sources]},
    )


def pattern_records(path: Path = PATTERNS_PATH) -> list[EvidenceRecord]:
    return [to_record(p) for p in load_patterns(path)]
