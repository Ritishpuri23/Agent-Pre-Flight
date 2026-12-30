"""Configuration: .env loading, model factories and filesystem paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models import BaseChatModel

# ---------- Paths ----------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
CACHE_DIR: Path = DATA_DIR / "cache"
INDEX_DIR: Path = DATA_DIR / "index"
RUNS_DIR: Path = PROJECT_ROOT / "runs"          # default; use runs_dir() at runtime
CHECKPOINT_DB: Path = RUNS_DIR / "checkpoints.db"
PROMPTS_DIR: Path = Path(__file__).resolve().parent / "prompts"
EXAMPLES_DIR: Path = PROJECT_ROOT / "examples"

# ---------- Dataset ----------
CORPUS_VERSION: str = "2026.11.2"
CORPUS_URL_TEMPLATE: str = (
    "https://raw.githubusercontent.com/swarmproof/agent-postmortems/{version}/export/incidents.json"
)



def runs_dir() -> Path:
    """Where reviews are written; PREFLIGHT_RUNS_DIR overrides (used by UI tests)."""
    return Path(os.getenv("PREFLIGHT_RUNS_DIR") or RUNS_DIR)


def checkpoint_db() -> Path:
    """The SQLite checkpoint database inside runs_dir()."""
    return runs_dir() / "checkpoints.db"


DEFAULT_MODEL: str = "google_genai:gemini-3.8-flash"

load_dotenv(PROJECT_ROOT / ".env")


def _model_kwargs() -> dict:
    """Return extra kwargs for init_chat_model.

    temperature is passed only if set (some reasoning models reject it);
    base_url only if set (OpenAI-compatible gateways).
    """
    kwargs: dict = {}
    raw = os.getenv("PREFLIGHT_TEMPERATURE", "").strip()
    if raw:
        kwargs["temperature"] = float(raw)
    base_url = os.getenv("PREFLIGHT_BASE_URL", "").strip()
    if base_url:
        kwargs["base_url"] = base_url
    return kwargs


def get_chat_model() -> "BaseChatModel":
    """Build the main chat model from PREFLIGHT_MODEL ("provider:model")."""
    from langchain.chat_models import init_chat_model

    model = os.getenv("PREFLIGHT_MODEL", "").strip() or DEFAULT_MODEL
    return init_chat_model(model, **_model_kwargs())


EMBEDDING_NAMES: dict[str, str] = {
    "fastembed": "fastembed:BAAI/bge-small-en-v1.5",
    "openai": "openai:text-embedding-3-small",
    "google": "google:gemini-embedding-001",
}


def _embeddings_kind() -> str:
    """The PREFLIGHT_EMBEDDINGS choice, defaulting to fastembed."""
    kind = os.getenv("PREFLIGHT_EMBEDDINGS", "fastembed").strip() or "fastembed"
    if kind not in EMBEDDING_NAMES:
        raise ValueError(f"PREFLIGHT_EMBEDDINGS must be one of {sorted(EMBEDDING_NAMES)}, got {kind!r}")
    return kind


def embeddings_name() -> str:
    """The "provider:model" name of the configured embeddings, without loading them."""
    return EMBEDDING_NAMES[_embeddings_kind()]


def get_small_model() -> "BaseChatModel":
    """Cheap model used only to label new evidence items (PREFLIGHT_SMALL_MODEL)."""
    from langchain.chat_models import init_chat_model

    model = os.getenv("PREFLIGHT_SMALL_MODEL", "").strip()
    if not model:
        raise RuntimeError("Set PREFLIGHT_SMALL_MODEL in .env (a cheap provider:model for labelling)")
    kwargs = {k: v for k, v in _model_kwargs().items() if k == "base_url"}
    return init_chat_model(model, **kwargs)


def get_embeddings() -> tuple["Embeddings", str]:
    """Return (embeddings, "provider:model") chosen by PREFLIGHT_EMBEDDINGS (Appendix A3)."""
    kind = _embeddings_kind()
    if kind == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small"), EMBEDDING_NAMES[kind]
    if kind == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"), EMBEDDING_NAMES[kind]
    from preflight.embeddings import FastEmbedEmbeddings

    return FastEmbedEmbeddings(), EMBEDDING_NAMES[kind]
