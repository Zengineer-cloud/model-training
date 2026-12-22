"""Continued pretraining (CPT) of a small model on your RAW Obsidian notes.

CPT teaches the model your vocabulary, facts, and writing *style* by training it
to continue your raw text -- there is no question/answer structure. Use this when
you want the model to absorb new knowledge or sound like your notes. (Use SFT,
:mod:`mtlab.track2_finetune.train_qlora`, when you want an assistant that answers
questions about your material.)

What makes CPT different from SFT here (verified Unsloth recipe):
* LoRA targets ALSO include ``embed_tokens`` and ``lm_head`` so the model can
  learn new tokens/associations -- not just the attention/MLP projections.
* A *separate, smaller* learning rate is used for those embedding matrices
  (``embedding_learning_rate=5e-6`` vs ``learning_rate=5e-5``) so the embeddings
  drift gently while the LoRA adapters move faster.
* Each training example has the tokenizer's EOS token appended so the model
  learns where documents end.
* Uses Unsloth's :class:`UnslothTrainer` / :class:`UnslothTrainingArguments`,
  which expose the dual learning-rate knob.

Input: ``data/track2/cpt.jsonl`` (``{"text": ...}`` rows) from
:mod:`mtlab.track2_finetune.data.build_cpt_dataset`.

Heavy imports are deferred so this module imports without a GPU stack installed.

Usage::

    python -m mtlab.track2_finetune.train_cpt
    python -m mtlab.track2_finetune.train_cpt --max-steps 120 --dataset data/track2/cpt.jsonl
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

from mtlab.common.config import Config, load_config
from mtlab.track2_finetune.metrics import save_track2_metrics

DEFAULT_DATASET = "data/track2/cpt.jsonl"
# CPT targets the attention/MLP projections PLUS the embedding + output head so
# the model can assimilate new tokens and knowledge.
CPT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "embed_tokens",  # input embeddings -- learn new token associations
    "lm_head",  # output head -- learn to emit them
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
class CPTHyperParams:
    """Knobs for the continued-pretraining run. Defaults match the verified recipe."""

    base_model: str = "unsloth/Llama-3.2-3B-Instruct"
    max_seq_length: int = 2048
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_steps: int = 10
    max_steps: int = 120
    num_train_epochs: float = 1.0
    # Verified CPT learning rates: LoRA fast, embeddings gentle.
    learning_rate: float = 5e-5
    embedding_learning_rate: float = 5e-6
    weight_decay: float = 0.01
    seed: int = 3407
    output_dir: str = "checkpoints/track2/cpt"
    dataset_path: str = DEFAULT_DATASET
    logging_steps: int = 1
    save_steps: int = 120
    eval_split: float = 0.0
    eval_steps: int = 20
    report_to: str = "none"


def train(params: CPTHyperParams) -> str:
    """Run continued pretraining and save LoRA adapters. Returns the output dir.

    Raises:
        RuntimeError: If Unsloth / the training stack is not installed.
        FileNotFoundError: If the dataset JSONL is missing.
    """
    if not os.path.exists(params.dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {params.dataset_path}. Build it first with "
            "`python -m mtlab.track2_finetune.data.build_cpt_dataset`."
        )

    # --- Heavy imports, deferred so the module imports without a GPU stack. ---
    try:
        from unsloth import (  # noqa: F401  (import side effects matter)
            FastLanguageModel,
            UnslothTrainer,
            UnslothTrainingArguments,
            is_bfloat16_supported,
        )
    except ImportError as exc:
        raise RuntimeError(_UNSLOTH_MISSING_MSG) from exc

    import torch
    from datasets import load_dataset

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=params.base_model,
        max_seq_length=params.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=params.lora_r,
        lora_alpha=params.lora_alpha,
        lora_dropout=params.lora_dropout,
        bias="none",
        target_modules=CPT_TARGET_MODULES,  # includes embed_tokens + lm_head
        use_gradient_checkpointing="unsloth",
        random_state=params.seed,
    )

    # Append EOS to each document so the model learns document boundaries.
    eos_token = tokenizer.eos_token

    def _append_eos(examples: dict) -> dict:
        return {"text": [t + eos_token for t in examples["text"]]}

    dataset = load_dataset("json", data_files=params.dataset_path, split="train")
    dataset = dataset.map(_append_eos, batched=True)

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

    # UnslothTrainingArguments exposes embedding_learning_rate -- the key CPT knob.
    training_args = UnslothTrainingArguments(
        per_device_train_batch_size=params.per_device_train_batch_size,
        gradient_accumulation_steps=params.gradient_accumulation_steps,
        warmup_steps=params.warmup_steps,
        max_steps=params.max_steps,
        num_train_epochs=params.num_train_epochs,
        learning_rate=params.learning_rate,
        embedding_learning_rate=params.embedding_learning_rate,
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="adamw_8bit",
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

    trainer = UnslothTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=params.max_seq_length,
        args=training_args,
    )

    t0 = time.time()
    train_result = trainer.train()
    wall_time_s = time.time() - t0

    os.makedirs(params.output_dir, exist_ok=True)
    model.save_pretrained(params.output_dir)
    tokenizer.save_pretrained(params.output_dir)
    save_track2_metrics(
        mode="cpt",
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


def params_from_config(config: Config) -> CPTHyperParams:
    """Seed hyperparameters from the global config (base model + seq len)."""
    return CPTHyperParams(
        base_model=config.track2.base_model,
        max_seq_length=config.track2.max_seq_length,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continued pretraining on your raw Obsidian notes."
    )
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument("--dataset", default=None, help=f"CPT JSONL (default: {DEFAULT_DATASET}).")
    parser.add_argument("--base-model", default=None, help="Override base model id.")
    parser.add_argument(
        "--max-seq-length", type=int, default=None, help="Override max sequence length."
    )
    parser.add_argument("--r", type=int, default=None, help="LoRA rank (default 16).")
    parser.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default 16).")
    parser.add_argument("--lr", type=float, default=None, help="LoRA learning rate (default 5e-5).")
    parser.add_argument(
        "--embedding-lr",
        type=float,
        default=None,
        help="Embedding learning rate (default 5e-6).",
    )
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
    if args.embedding_lr is not None:
        params.embedding_learning_rate = args.embedding_lr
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
