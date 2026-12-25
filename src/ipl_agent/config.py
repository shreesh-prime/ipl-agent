"""Settings, read from environment variables (and a local .env file if present)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5-6"


def load_dotenv(path: str | Path = ".env") -> None:
    """Load KEY=VALUE lines from a .env file without overriding real env vars."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    backend: str = field(default_factory=lambda: _env("IPL_BACKEND", "snowflake"))
    model: str = field(default_factory=lambda: _env("IPL_AGENT_MODEL", DEFAULT_MODEL))
    max_attempts: int = field(default_factory=lambda: int(_env("IPL_MAX_ATTEMPTS", "3")))
    row_limit: int = field(default_factory=lambda: int(_env("IPL_ROW_LIMIT", "200")))
    # A cheaper model sorts chat messages into data / concept / off-topic before the main model runs.
    router_model: str = field(default_factory=lambda: _env("IPL_ROUTER_MODEL", "claude-haiku-5-5"))
    # Model for the prose steps (explaining results, definition answers). Empty = same as `model`.
    answer_model: str = field(default_factory=lambda: _env("IPL_ANSWER_MODEL", ""))
    # How examples and glossary passages are retrieved: "bm25" (keywords) or "embeddings" (OpenAI).
    retrieval: str = field(default_factory=lambda: _env("IPL_RETRIEVAL", "bm25"))

    # Snowflake (key-pair auth, read-only role)
    sf_account: str = field(default_factory=lambda: _env("SNOWFLAKE_ACCOUNT"))
    sf_user: str = field(default_factory=lambda: _env("SNOWFLAKE_USER", "IPL_AGENT"))
    sf_private_key_path: str = field(
        default_factory=lambda: _env("SNOWFLAKE_PRIVATE_KEY_PATH", "keys/rsa_key.p8")
    )
    sf_private_key_passphrase: str = field(
        default_factory=lambda: _env("SNOWFLAKE_PRIVATE_KEY_PASSPHRASE")
    )
    sf_role: str = field(default_factory=lambda: _env("SNOWFLAKE_ROLE", "IPL_READER"))
    sf_warehouse: str = field(default_factory=lambda: _env("SNOWFLAKE_WAREHOUSE", "IPL_WH"))
    sf_database: str = field(default_factory=lambda: _env("SNOWFLAKE_DATABASE", "IPL"))

    # Local DuckDB backend (for development and tests, built from data/marts/*.csv)
    duckdb_marts_dir: str = field(default_factory=lambda: _env("DUCKDB_MARTS_DIR", "data/marts"))
