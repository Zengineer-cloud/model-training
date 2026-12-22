# Track 1 — nanoGPT from scratch

A tiny, char-level GPT you train from nothing to *understand how a transformer
actually works*. The code under `src/mtlab/track1_nanogpt/` is deliberately kept
close to Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) so his
video maps onto it almost line-for-line:

> **"Let's build GPT: from scratch, in code, spelled out"** —
> https://www.youtube.com/watch?v=kCc8FmEb1nY

Watch the video with `model.py` open in a split. Every non-obvious step in the
code is commented to match the explanation.

## What you'll learn

- **Token + position embeddings** — how raw character ids become vectors, and
  why the model also needs to be told *where* each token sits.
- **Causal self-attention** — the `softmax(QKᵀ / √hs) · V` computation, why we
  mask the future (`is_causal=True`), and how multiple heads run in parallel.
  We use `F.scaled_dot_product_attention` (the fused / Flash-Attention kernel).
- **The residual stream** — each `Block` reads the running sum, computes a delta
  (attention, then MLP), and writes it back. Pre-norm keeps deep stacks stable.
- **The feed-forward MLP** — the 4× expansion that *processes* each token after
  attention lets them *communicate*.
- **Weight tying** — why the input embedding `wte` and the output `lm_head` share
  one matrix.
- **Training mechanics** — AdamW with decay/no-decay parameter groups, gradient
  clipping, bf16 autocast, and a cosine learning-rate schedule with warmup.
- **Overfitting, on purpose** — see below.

## The model (defaults)

`GPTConfig` defaults to the small model from the video, sized to overfit tiny
data fast on a 16 GB GPU:

| knob | value | meaning |
|------|-------|---------|
| `n_layer` | 6 | transformer blocks stacked |
| `n_head` | 6 | attention heads per block |
| `n_embd` | 384 | residual-stream width (C) |
| `block_size` | 256 | context length (T) |
| `dropout` | 0.2 | regularization for the tiny dataset |
| `bias` | False | GPT-2 style, slightly faster |

~10.7M parameters. On the RTX 5070 Ti (Blackwell, bf16) the canonical run is a
few minutes.

## The progression

### 1. Shakespeare sanity run (do this first)

Confirms the whole pipeline — data prep, training loop, checkpointing,
sampling — works end-to-end on a known-good dataset.

```bash
# from the repo root, inside the WSL Python 3.12 venv

# (one-time) download + char-encode tiny Shakespeare -> train.bin/val.bin/meta.pkl
python -m mtlab.track1_nanogpt.data.shakespeare_char.prepare

# train the canonical ~3-minute model (writes out/shakespeare_char/ckpt.pt)
python -m mtlab.track1_nanogpt.train --config shakespeare_char

# generate some (gloriously nonsensical) Shakespeare
python -m mtlab.track1_nanogpt.sample --out_dir out/shakespeare_char \
    --prompt "ROMEO:" --num_samples 3 --max_new_tokens 500 --temperature 0.8
```

You should see val loss fall to roughly **~1.47** and samples that *look* like
Shakespeare's layout (character names, line breaks) even if the words are
gibberish. That's success for a char-level toy.

### 2. Swap in your own notes

Same model, same pipeline — pointed at your Obsidian vault. It learns *your
voice* at the character level: punctuation habits, heading style, recurring
phrases.

```bash
# set OBSIDIAN_VAULT_PATH first (see .env.example), then:
python -m mtlab.track1_nanogpt.data.obsidian_char.prepare
python -m mtlab.track1_nanogpt.train  --config obsidian_char
python -m mtlab.track1_nanogpt.sample --out_dir out/obsidian_char --prompt "## "
```

> **Privacy:** the vault, the cleaned `input.txt`, and all `*.bin` / `meta.pkl`
> artifacts are git-ignored. Only code ships. See `docs/DATA.md`.

### 3. Running on Google Colab

A ready-to-run notebook lives at
[`notebooks/track1_nanogpt_colab.ipynb`](../notebooks/track1_nanogpt_colab.ipynb):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zengineer-cloud/model-training/blob/refactor/track1-split-train/notebooks/track1_nanogpt_colab.ipynb)

- **GPU selection:** choose **L4** (best speed per compute unit, native `bf16`)
  or **A100** under **Runtime → Change runtime type**. Free **T4** works too
  (`train.py` and `sample.py` automatically fall back to `float32` if `bf16` is
  unsupported).
- **Private repo access:** store a fine-grained read-only GitHub PAT in Colab
  **Secrets** as `GITHUB_TOKEN` (and toggle notebook access on).
- **Checkpoints:** leave `SAVE_TO_DRIVE = True` so `ckpt.pt` persists to Google
  Drive across runtime disconnects.

## CLI overrides

`--config` sets the baseline; any explicit flag overrides it. Precedence is
**dataclass defaults → config module → CLI flags**. Common knobs:

```bash
python -m mtlab.track1_nanogpt.train --config shakespeare_char \
    --max_iters 2000 --batch_size 32 --learning_rate 3e-4 --device cuda

# no GPU handy? prove it runs on CPU (slow, just a smoke test):
python -m mtlab.track1_nanogpt.train --config shakespeare_char \
    --device cpu --dtype float32 --max_iters 50 --eval_interval 25 --eval_iters 20
```

Useful flags: `--dataset --out_dir --batch_size --block_size --max_iters
--eval_interval --eval_iters --learning_rate --min_lr --warmup_iters
--lr_decay_iters --weight_decay --grad_clip --n_layer --n_head --n_embd
--dropout --device --dtype --compile --seed`.

Set `--compile true` for a throughput boost once you trust the pipeline (the
first step pays a one-time compilation cost).

## What to watch (this is the lesson)

Every `eval_interval` the trainer prints **both** losses:

```
step  1000 | train loss 1.2034 | val loss 1.5021 | lr 8.21e-04 | 41.2s elapsed
```

- Early on, **train and val fall together** — the model is learning real
  structure that generalizes.
- Later, **train loss keeps dropping while val loss flattens and then rises.**
  That gap is **overfitting**: the model is memorizing the training split
  instead of learning generalizable patterns.

On a dataset this small, **overfitting is the expected outcome, and seeing it is
the point.** It makes the train/val split tangible and motivates everything that
fights it: more/better data, dropout, weight decay, early stopping. The trainer
only ever checkpoints the **best val loss**, so `ckpt.pt` is the model from
*before* it overfit hard.

Your personal vault is usually *smaller* than tiny Shakespeare, so it will
overfit even faster — raise `--dropout` or lower `--max_iters` if val loss turns
up early.

## Files

| file | role |
|------|------|
| `model.py` | `GPTConfig`, `GPT`, attention/MLP/block modules, `generate` |
| `train.py` | the training loop; start reading here |
| `settings.py` | `TrainConfig`, config modules, CLI flags |
| `batching.py` | load the dataset, sample random batches |
| `schedule.py` | learning rate per step: warmup, then cosine decay |
| `evaluation.py` | estimate train and val loss |
| `checkpoint.py` | save the best model to `ckpt.pt` |
| `sample.py` | load a checkpoint and generate text |
| `config/shakespeare_char.py` | the canonical ~3-minute run |
| `config/obsidian_char.py` | train on your own notes |
| `data/shakespeare_char/prepare.py` | download + char-encode tiny Shakespeare |
| `data/obsidian_char/prepare.py` | clean + char-encode your vault |
