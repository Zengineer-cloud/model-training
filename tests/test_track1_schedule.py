"""Tests for the Track 1 learning-rate schedule. No torch needed."""

from __future__ import annotations

import pytest

from mtlab.track1_nanogpt.schedule import get_lr
from mtlab.track1_nanogpt.settings import TrainConfig


@pytest.fixture
def cfg() -> TrainConfig:
    return TrainConfig(learning_rate=1e-3, min_lr=1e-4, warmup_iters=100, lr_decay_iters=5000)


def test_warmup_rises_in_equal_steps(cfg: TrainConfig) -> None:
    step = cfg.learning_rate / (cfg.warmup_iters + 1)
    assert get_lr(0, cfg) == pytest.approx(step)
    assert get_lr(49, cfg) == pytest.approx(50 * step)


def test_peak_is_reached_when_warmup_ends(cfg: TrainConfig) -> None:
    assert get_lr(cfg.warmup_iters, cfg) == pytest.approx(cfg.learning_rate)


def test_decay_midpoint_is_halfway_between_peak_and_floor(cfg: TrainConfig) -> None:
    midpoint = (cfg.warmup_iters + cfg.lr_decay_iters) // 2
    assert get_lr(midpoint, cfg) == pytest.approx((cfg.learning_rate + cfg.min_lr) / 2)


@pytest.mark.parametrize("it", [5000, 5001, 100_000])
def test_floor_holds_after_decay(cfg: TrainConfig, it: int) -> None:
    assert get_lr(it, cfg) == pytest.approx(cfg.min_lr)


@pytest.mark.parametrize("it", [0, 100, 9999])
def test_rate_is_constant_when_decay_is_off(cfg: TrainConfig, it: int) -> None:
    cfg.decay_lr = False
    assert get_lr(it, cfg) == cfg.learning_rate
