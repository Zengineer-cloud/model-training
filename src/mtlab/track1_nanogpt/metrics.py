"""Training metrics logging (JSONL, summary JSON, and optional TensorBoard).

Keeps ``train.py`` readable while recording everything needed to inspect a run
afterwards: train/val loss curves, learning rate, step latency, token
throughput, and GPU memory. TensorBoard is used automatically when installed
(e.g. on Google Colab) and skipped silently otherwise.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

import torch

from mtlab.track1_nanogpt.model import GPT, GPTConfig
from mtlab.track1_nanogpt.settings import TrainConfig


@dataclass
class EvalMetrics:
    """One snapshot logged at each ``eval_interval`` step."""

    step: int
    train_loss: float
    val_loss: float
    lr: float
    elapsed_s: float
    ms_per_step: float | None = None
    tokens_per_sec: float | None = None
    gpu_mem_allocated_mb: float | None = None
    gpu_mem_peak_mb: float | None = None


def gpu_memory_mb(device: str) -> tuple[float | None, float | None]:
    """Return ``(allocated_mb, peak_allocated_mb)`` when training on CUDA."""
    if "cuda" not in device or not torch.cuda.is_available():
        return None, None
    allocated = torch.cuda.memory_allocated() / (1024**2)
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    return round(allocated, 1), round(peak, 1)


class MetricsLogger:
    """Append per-eval metrics to ``metrics.jsonl``, TensorBoard, and a final summary."""

    def __init__(self, out_dir: str, enable_tensorboard: bool = True) -> None:
        self.out_dir = out_dir
        self.jsonl_path = os.path.join(out_dir, "metrics.jsonl")
        self.summary_path = os.path.join(out_dir, "run_summary.json")
        self.tb_dir = os.path.join(out_dir, "tb")
        # Truncate any stale log from an earlier run into the same out_dir.
        with open(self.jsonl_path, "w", encoding="utf-8"):
            pass

        self._writer: Any = None  # optional torch.utils.tensorboard.SummaryWriter
        if enable_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=self.tb_dir)
            except ImportError:
                self._writer = None

    def log_eval(self, record: EvalMetrics) -> None:
        """Persist one eval snapshot to JSONL and (if available) TensorBoard."""
        payload = asdict(record)
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")

        if self._writer is not None:
            s = record.step
            self._writer.add_scalar("loss/train", record.train_loss, s)
            self._writer.add_scalar("loss/val", record.val_loss, s)
            self._writer.add_scalar("train/lr", record.lr, s)
            if record.tokens_per_sec is not None:
                self._writer.add_scalar("perf/tokens_per_sec", record.tokens_per_sec, s)
            if record.ms_per_step is not None:
                self._writer.add_scalar("perf/ms_per_step", record.ms_per_step, s)
            if record.gpu_mem_peak_mb is not None:
                self._writer.add_scalar("memory/gpu_peak_mb", record.gpu_mem_peak_mb, s)
            self._writer.flush()

    def write_summary(
        self,
        *,
        cfg: TrainConfig,
        gptconf: GPTConfig,
        model: GPT,
        wall_time_s: float,
        train_time_s: float,
        best_val_loss: float,
        best_val_step: int,
    ) -> str:
        """Write ``run_summary.json`` with hardware, throughput, and best loss stats."""
        unwrapped = getattr(model, "_orig_mod", model)
        total_tokens = cfg.max_iters * cfg.batch_size * cfg.block_size
        avg_tok_s = round(total_tokens / train_time_s, 1) if train_time_s > 0 else None
        avg_ms_step = round((train_time_s / cfg.max_iters) * 1000, 2) if cfg.max_iters > 0 else None
        _, peak_mb = gpu_memory_mb(cfg.device)
        gpu_name = (
            torch.cuda.get_device_name(0)
            if "cuda" in cfg.device and torch.cuda.is_available()
            else "cpu"
        )

        summary: dict[str, Any] = {
            "dataset": cfg.dataset,
            "device": cfg.device,
            "gpu_name": gpu_name,
            "dtype": cfg.dtype,
            "compile": cfg.compile,
            "num_params": unwrapped.get_num_params(),
            "model_args": vars(gptconf),
            "max_iters": cfg.max_iters,
            "batch_size": cfg.batch_size,
            "block_size": cfg.block_size,
            "total_tokens": total_tokens,
            "wall_time_s": round(wall_time_s, 2),
            "train_step_time_s": round(train_time_s, 2),
            "avg_tokens_per_sec": avg_tok_s,
            "avg_ms_per_step": avg_ms_step,
            "peak_vram_mb": peak_mb,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_step": best_val_step,
        }
        with open(self.summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return self.summary_path

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
