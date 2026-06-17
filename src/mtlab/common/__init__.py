"""Shared utilities for both training tracks: config loading and Obsidian parsing."""

from mtlab.common.config import Config, load_config
from mtlab.common.obsidian import (
    Note,
    clean_markdown,
    iter_notes,
    read_vault_text,
)

__all__ = [
    "Config",
    "load_config",
    "Note",
    "clean_markdown",
    "iter_notes",
    "read_vault_text",
]
