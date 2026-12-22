"""Persist Track 2 (Unsloth QLoRA / CPT) training metrics and hardware stats.

All torch imports are deferred inside functions so the module stays importable
in CPU-only environments (e.g. unit tests and CI).
"""

from __future__ import annotations

import json
import os
from typing import Any


def save_track2_metrics(
    *,
    mode: str,
    base_model: str,
    output_dir: str,
    model: Any,
    trainer: Any,
    train_result: Any,
    wall_time_s: float,
    num_train_examples: int,
    num_eval_examples: int = 0,
) -> tuple[str, str]:
    """Write ``metrics.jsonl`` and ``run_summary.json`` into ``output_dir``.

    Returns ``(metrics_jsonl_path, summary_json_path)``.
    """
    import torch

    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.jsonl")
    summary_path = os.path.join(output_dir, "run_summary.json")

    log_history: list[dict[str, Any]] = list(getattr(trainer.state, "log_history", []))
    with open(metrics_path, "w", encoding="utf-8") as fh:
        for entry in log_history:
            fh.write(json.dumps(entry) + "\n")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = round(100.0 * trainable_params / total_params, 3) if total_params else 0.0

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        if torch.cuda.is_available()
        else None
    )
    peak_reserved_mb = (
        round(torch.cuda.max_memory_reserved() / (1024**2), 1)
        if torch.cuda.is_available()
        else None
    )

    train_losses = [e["loss"] for e in log_history if "loss" in e]
    eval_losses = [e["eval_loss"] for e in log_history if "eval_loss" in e]
    result_metrics: dict[str, Any] = dict(getattr(train_result, "metrics", {}) or {})

    summary: dict[str, Any] = {
        "mode": mode,
        "base_model": base_model,
        "gpu_name": gpu_name,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "num_train_examples": num_train_examples,
        "num_eval_examples": num_eval_examples,
        "global_step": int(getattr(trainer.state, "global_step", 0)),
        "wall_time_s": round(wall_time_s, 2),
        "train_runtime_s": result_metrics.get("train_runtime"),
        "train_samples_per_second": result_metrics.get("train_samples_per_second"),
        "train_steps_per_second": result_metrics.get("train_steps_per_second"),
        "initial_train_loss": round(train_losses[0], 4) if train_losses else None,
        "final_train_loss": round(train_losses[-1], 4) if train_losses else None,
        "best_eval_loss": round(min(eval_losses), 4) if eval_losses else None,
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
    }
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== Track 2 Training Summary ===")
    print(f"  mode={mode} | base_model={base_model} | gpu={gpu_name}")
    print(
        f"  trainable={trainable_params:,} / {total_params:,} ({trainable_pct:.2f}%)"
        f" | steps={summary['global_step']} | wall={summary['wall_time_s']}s"
    )
    if summary["final_train_loss"] is not None:
        print(
            f"  train_loss: {summary['initial_train_loss']} -> {summary['final_train_loss']}"
            + (
                f" | best_eval_loss: {summary['best_eval_loss']}"
                if summary["best_eval_loss"] is not None
                else ""
            )
        )
    if summary["train_samples_per_second"] is not None:
        print(
            f"  throughput: {summary['train_samples_per_second']:.2f} samples/s"
            f" | {summary['train_steps_per_second']:.2f} steps/s"
        )
    if peak_alloc_mb is not None:
        print(
            f"  peak VRAM: {peak_alloc_mb:,.0f} MB allocated / "
            f"{peak_reserved_mb:,.0f} MB reserved"
        )
    print(f"  metrics -> {metrics_path} | summary -> {summary_path}\n")

    return metrics_path, summary_path
