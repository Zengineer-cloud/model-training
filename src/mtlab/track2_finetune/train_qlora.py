"""Supervised fine-tuning (SFT) of a small instruct model via Unsloth QLoRA.

This trains the model to behave like an assistant that knows your material, using
the synthetic instruction/answer pairs produced by
:mod:`mtlab.track2_finetune.data.generate_qa` (``data/track2/qa.jsonl``).

Pipeline:
1. Load a 4-bit base instruct model with Unsloth's :class:`FastLanguageModel`.
2. Attach LoRA adapters (rank 16) to the attention + MLP projections.
3. Load the JSONL chat dataset and render it with the tokenizer's chat template.
4. Train with TRL's :class:`SFTTrainer`.
5. Save the LoRA adapters (export to GGUF later with ``export_gguf.py``).

VRAM budget (16 GB RTX 5070 Ti): a 3B model in 4-bit + rank-16 LoRA +
``per_device_train_batch_size=2`` + gradient checkpointing fits comfortably at
``max_seq_length=2048``. If you OOM, lower ``max_seq_length`` first, then batch
size. ``bf16`` is used (Blackwell supports it natively).

All heavy imports (``unsloth``, ``trl``, ``datasets``, ``torch``) are deferred
into the function body so this module imports cleanly without them installed.

Usage::

    python -m mtlab.track2_finetune.train_qlora
    python -m mtlab.track2_finetune.train_qlora --max-steps 60 --dataset data/track2/qa.jsonl
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

from mtlab.common.config import Config, load_config
from mtlab.track2_finetune.metrics import save_track2_metrics

DEFAULT_DATASET = "data/track2/qa.jsonl"
# Attention + MLP projection modules -- the standard QLoRA target set.
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_UNSLOTH_MISSING_MSG = (
    "Unsloth (and its training stack) is not installed. Track 2 training needs a "
    "GPU environment. Install it with:\n"
    "    bash scripts/setup_wsl.sh\n"
    "or manually:\n"
    "    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128\n"
    "    pip install unsloth\n"
    "See docs/ENVIRONMENT.md for the verified Blackwell (sm_120) setup."
)


@dataclass
class SFTHyperParams:
    """Knobs for the SFT run. Defaults match the verified 16 GB recipe."""

    base_model: str = "unsloth/Llama-3.2-3B-Instruct"
    max_seq_length: int = 2048
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 5
    # Use max_steps for quick experiments; set to -1 and bump epochs for full runs.
    max_steps: int = 60
    num_train_epochs: float = 1.0
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    seed: int = 3407
    output_dir: str = "checkpoints/track2/qlora-sft"
    dataset_path: str = DEFAULT_DATASET
    logging_steps: int = 1
    save_steps: int = 60
    eval_split: float = 0.0
    eval_steps: int = 20
    report_to: str = "none"


def _to_chat_text(tokenizer, examples: dict) -> dict:
    """Render ``messages`` lists into a single ``text`` field via the chat template.

    ``tokenize=False`` returns the formatted prompt string; SFTTrainer tokenizes.
    """
    texts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        for msgs in examples["messages"]
    ]
    return {"text": texts}


def train(params: SFTHyperParams) -> str:
    """Run SFT and save LoRA adapters. Returns the output directory.

    Raises:
        RuntimeError: If Unsloth / the training stack is not installed.
        FileNotFoundError: If the dataset JSONL is missing.
    """
    if not os.path.exists(params.dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {params.dataset_path}. Generate it first with "
            "`python -m mtlab.track2_finetune.data.generate_qa`."
        )

    # --- Heavy imports, deferred so the module imports without a GPU stack. ---
    try:
        from unsloth import (  # noqa: F401  (import side effects matter)
            FastLanguageModel,
            is_bfloat16_supported,
        )
    except ImportError as exc:
        raise RuntimeError(_UNSLOTH_MISSING_MSG) from exc

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Load the base model in 4-bit (QLoRA). dtype=None lets Unsloth pick bf16 on
    # L4/A100/Blackwell or fp16 on T4. load_in_4bit keeps frozen base weights tiny.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=params.base_model,
        max_seq_length=params.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    # Attach LoRA adapters. For SFT we do NOT tune embeddings/lm_head (that's the
    # CPT recipe) -- only the attention + MLP projections.
    model = FastLanguageModel.get_peft_model(
        model,
        r=params.lora_r,
        lora_alpha=params.lora_alpha,
        lora_dropout=params.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_MODULES,
        use_gradient_checkpointing="unsloth",  # offloads activations -> less VRAM
        random_state=params.seed,
    )

    # Load the chat dataset and render each row to a flat `text` string.
    dataset = load_dataset("json", data_files=params.dataset_path, split="train")
    dataset = dataset.map(
        lambda ex: _to_chat_text(tokenizer, ex),
        batched=True,
        remove_columns=dataset.column_names,
    )

    eval_dataset = None
    if 0.0 < params.eval_split < 1.0 and len(dataset) >= 10:
        split = dataset.train_test_split(test_size=params.eval_split, seed=params.seed)
        train_dataset, eval_dataset = split["train"], split["test"]
    else:
        train_dataset = dataset

    use_bf16 = bool(is_bfloat16_supported())
    eval_kwargs: dict[str, object] = {}
    if eval_dataset is not None:
        eval_kwargs = {"eval_strategy": "steps", "eval_steps": params.eval_steps}

    sft_config = SFTConfig(
        dataset_text_field="text",
        max_seq_length=params.max_seq_length,
        per_device_train_batch_size=params.per_device_train_batch_size,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        warmup_steps=params.warmup_steps,
        max_steps=params.max_steps,
        num_train_epochs=params.num_train_epochs,
        learning_rate=params.learning_rate,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",  # 8-bit optimizer states -> big VRAM savings.
        weight_decay=params.weight_decay,
        lr_scheduler_type="cosine",
        seed=params.seed,
        logging_steps=params.logging_steps,
        logging_dir=os.path.join(params.output_dir, "tb"),
        save_steps=params.save_steps,
        output_dir=params.output_dir,
        report_to=params.report_to,
        **eval_kwargs,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
    )

    t0 = time.time()
    train_result = trainer.train()
    wall_time_s = time.time() - t0

    # Save LoRA adapters (small). Merge / GGUF export happens in export_gguf.py.
    os.makedirs(params.output_dir, exist_ok=True)
    model.save_pretrained(params.output_dir)
    tokenizer.save_pretrained(params.output_dir)
    save_track2_metrics(
        mode="sft",
        base_model=params.base_model,
        output_dir=params.output_dir,
        model=model,
        trainer=trainer,
        train_result=train_result,
        wall_time_s=wall_time_s,
        num_train_examples=len(train_dataset),
        num_eval_examples=len(eval_dataset) if eval_dataset is not None else 0,
    )
    print(f"Saved LoRA adapters -> {params.output_dir}")
    return params.output_dir


def params_from_config(config: Config) -> SFTHyperParams:
    """Seed hyperparameters from the global config (base model + seq len)."""
    return SFTHyperParams(
        base_model=config.track2.base_model,
        max_seq_length=config.track2.max_seq_length,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA SFT a small instruct model on your Q&A data."
    )
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--dataset", default=None, help=f"SFT JSONL (default: {DEFAULT_DATASET}).")
    parser.add_argument("--base-model", default=None, help="Override base model id.")
    parser.add_argument(
        "--max-seq-length", type=int, default=None, help="Override max sequence length."
    )
    parser.add_argument("--r", type=int, default=None, help="LoRA rank (default 16).")
    parser.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default 16).")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default 2e-4).")
    parser.add_argument("--batch-size", type=int, default=None, help="Per-device train batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="Max training steps (-1 to disable)."
    )
    parser.add_argument("--epochs", type=float, default=None, help="Number of training epochs.")
    parser.add_argument("--output-dir", default=None, help="Where to save adapters.")
    parser.add_argument(
        "--eval-split",
        type=float,
        default=None,
        help="Fraction of examples held out for eval loss (e.g. 0.1).",
    )
    parser.add_argument(
        "--eval-steps", type=int, default=None, help="Run eval every N steps (default 20)."
    )
    parser.add_argument(
        "--report-to",
        default=None,
        choices=("none", "tensorboard", "wandb"),
        help="Metrics backend (default: none; pass tensorboard on Colab).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _parse_args(argv)
    config = load_config(args.config)
    params = params_from_config(config)

    # Apply CLI overrides (only when provided).
    if args.dataset is not None:
        params.dataset_path = args.dataset
    if args.base_model is not None:
        params.base_model = args.base_model
    if args.max_seq_length is not None:
        params.max_seq_length = args.max_seq_length
    if args.r is not None:
        params.lora_r = args.r
    if args.alpha is not None:
        params.lora_alpha = args.alpha
    if args.lr is not None:
        params.learning_rate = args.lr
    if args.batch_size is not None:
        params.per_device_train_batch_size = args.batch_size
    if args.grad_accum is not None:
        params.gradient_accumulation_steps = args.grad_accum
    if args.max_steps is not None:
        params.max_steps = args.max_steps
    if args.epochs is not None:
        params.num_train_epochs = args.epochs
    if args.output_dir is not None:
        params.output_dir = args.output_dir
    if args.eval_split is not None:
        params.eval_split = args.eval_split
    if args.eval_steps is not None:
        params.eval_steps = args.eval_steps
    if args.report_to is not None:
        params.report_to = args.report_to

    try:
        train(params)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
