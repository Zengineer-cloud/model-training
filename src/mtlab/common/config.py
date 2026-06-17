"""Configuration loading for mtlab.

The single source of truth for defaults is ``config/default.yaml`` at the repo
root. :func:`load_config` reads that file, then overlays a small set of
environment variables (loaded from a ``.env`` file if present) so that secrets
and machine-specific paths never have to live in the YAML.

Design notes
------------
* Library code returns typed :class:`Config` objects rather than raising for
  control flow. The one genuine misconfiguration we *do* raise on is a missing
  Obsidian vault path -- but only at the moment a caller actually asks for it
  via :meth:`Config.require_vault_path`, not at load time, so that Track 1
  (which never touches the vault) can run without a vault configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # PyYAML is a base dependency, but guard so import errors are obvious.
    import yaml
except ImportError as exc:  # pragma: no cover - exercised only without pyyaml
    raise ImportError(
        "PyYAML is required to load config/default.yaml. Install it with "
        "`pip install pyyaml` (it is a base dependency of mtlab)."
    ) from exc


# --------------------------------------------------------------------------- #
# Nested config sections
# --------------------------------------------------------------------------- #
@dataclass
class ObsidianConfig:
    """Where the Obsidian vault lives and what to skip when walking it."""

    vault_path: str = ""
    exclude_globs: list[str] = field(default_factory=list)


@dataclass
class QAConfig:
    """The LOCAL OpenAI-compatible teacher endpoint used to synthesize Q&A.

    ``base_url`` points at e.g. an LM Studio server on a secondary box. Local
    servers ignore ``api_key`` but the OpenAI client still requires a value.
    """

    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"
    model: str = "local-model"
    max_pairs_per_chunk: int = 3


@dataclass
class Track2Config:
    """Base model + sequence length for the Unsloth QLoRA track."""

    base_model: str = "unsloth/Llama-3.2-3B-Instruct"
    max_seq_length: int = 2048


@dataclass
class Config:
    """Top-level mtlab configuration shared by both training tracks."""

    data_dir: str = "data"
    checkpoints_dir: str = "checkpoints"
    runs_dir: str = "runs"
    obsidian: ObsidianConfig = field(default_factory=ObsidianConfig)
    qa: QAConfig = field(default_factory=QAConfig)
    track2: Track2Config = field(default_factory=Track2Config)

    def require_vault_path(self) -> str:
        """Return the vault path, raising a clear error if it is unset.

        This is the one place we raise for a genuine misconfiguration: there is
        no sensible default for "the user's private notes vault", so any code
        that actually needs it should call this rather than reading the field
        directly.
        """
        if not self.obsidian.vault_path:
            raise ValueError(
                "Obsidian vault path is not set. Set OBSIDIAN_VAULT_PATH in your "
                ".env (copy .env.example to .env) or set obsidian.vault_path in "
                "config/default.yaml."
            )
        return self.obsidian.vault_path


# --------------------------------------------------------------------------- #
# Repo / file discovery
# --------------------------------------------------------------------------- #
def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from ``start`` (or this file) until a ``pyproject.toml`` is found.

    Falls back to two levels above this module if nothing is found, which is the
    repo root for the ``src/mtlab/common`` layout.
    """
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").is_file():
            return parent
    # Fallback: src/mtlab/common/config.py -> repo root is three parents up.
    return Path(__file__).resolve().parents[3]


def _default_config_path() -> Path:
    return find_repo_root() / "config" / "default.yaml"


def _load_dotenv() -> None:
    """Load a ``.env`` file from the repo root into ``os.environ`` if present.

    Uses python-dotenv when available; silently no-ops otherwise so the package
    still works in environments that only installed the base deps.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - optional at runtime
        return
    env_path = find_repo_root() / ".env"
    if env_path.is_file():
        load_dotenv(env_path)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_config(path: str | None = None) -> Config:
    """Load configuration from YAML and overlay environment variables.

    Args:
        path: Optional explicit path to a YAML config file. Defaults to
            ``config/default.yaml`` discovered relative to the repo root.

    Returns:
        A fully populated :class:`Config`.
    """
    _load_dotenv()

    yaml_path = Path(path) if path is not None else _default_config_path()
    raw: dict[str, Any] = {}
    if yaml_path.is_file():
        with yaml_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw = loaded

    obsidian_raw: dict[str, Any] = raw.get("obsidian") or {}
    qa_raw: dict[str, Any] = raw.get("qa") or {}
    track2_raw: dict[str, Any] = raw.get("track2") or {}

    obsidian = ObsidianConfig(
        vault_path=str(obsidian_raw.get("vault_path", "") or ""),
        exclude_globs=list(obsidian_raw.get("exclude_globs", []) or []),
    )
    qa = QAConfig(
        base_url=str(qa_raw.get("base_url", QAConfig.base_url)),
        api_key=str(qa_raw.get("api_key", QAConfig.api_key)),
        model=str(qa_raw.get("model", QAConfig.model)),
        max_pairs_per_chunk=int(qa_raw.get("max_pairs_per_chunk", QAConfig.max_pairs_per_chunk)),
    )
    track2 = Track2Config(
        base_model=str(track2_raw.get("base_model", Track2Config.base_model)),
        max_seq_length=int(track2_raw.get("max_seq_length", Track2Config.max_seq_length)),
    )

    config = Config(
        data_dir=str(raw.get("data_dir", Config.data_dir)),
        checkpoints_dir=str(raw.get("checkpoints_dir", Config.checkpoints_dir)),
        runs_dir=str(raw.get("runs_dir", Config.runs_dir)),
        obsidian=obsidian,
        qa=qa,
        track2=track2,
    )

    _apply_env_overrides(config)
    return config


def _apply_env_overrides(config: Config) -> None:
    """Overlay environment variables onto an existing :class:`Config` in place.

    Environment variables always win over YAML so that machine-specific paths
    and secrets can be supplied via ``.env`` without editing committed files.
    """
    vault = os.environ.get("OBSIDIAN_VAULT_PATH")
    if vault is not None:
        config.obsidian.vault_path = vault

    base_url = os.environ.get("QA_TEACHER_BASE_URL")
    if base_url is not None:
        config.qa.base_url = base_url

    api_key = os.environ.get("QA_TEACHER_API_KEY")
    if api_key is not None:
        config.qa.api_key = api_key

    model = os.environ.get("QA_TEACHER_MODEL")
    if model is not None:
        config.qa.model = model

    # HF_TOKEN is optional and consumed directly by the HuggingFace stack in
    # Track 2; we don't store it on Config, but loading .env above makes it
    # available in os.environ for transformers/unsloth to pick up.
