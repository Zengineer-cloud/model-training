"""Tests for Track 1 settings precedence: defaults -> config module -> CLI flags."""

from __future__ import annotations

import pytest

from mtlab.track1_nanogpt.config import obsidian_char
from mtlab.track1_nanogpt.settings import TrainConfig, load_config


def test_no_flags_gives_the_defaults() -> None:
    assert load_config([]) == TrainConfig()


def test_config_module_overrides_the_defaults() -> None:
    cfg = load_config(["--config", "obsidian_char"])
    assert cfg.dataset == obsidian_char.dataset != TrainConfig().dataset


def test_cli_flag_overrides_the_config_module() -> None:
    cfg = load_config(["--config", "obsidian_char", "--out_dir", "elsewhere"])
    assert cfg.out_dir == "elsewhere"
    assert cfg.dataset == obsidian_char.dataset


def test_zero_counts_as_an_explicit_flag() -> None:
    assert load_config(["--grad_clip", "0"]).grad_clip == 0.0


@pytest.mark.parametrize(("text", "expected"), [("true", True), ("false", False)])
def test_compile_flag_is_parsed_as_a_bool(text: str, expected: bool) -> None:
    assert load_config(["--compile", text]).compile is expected
