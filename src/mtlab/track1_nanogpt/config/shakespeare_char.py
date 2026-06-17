"""Config for the canonical ~3-minute tiny-Shakespeare sanity run.

This is the "does my whole pipeline work?" config from Karpathy's video. It
trains the small 6-layer / 6-head / 384-wide model on ~1 MB of Shakespeare. On
an RTX 5070 Ti it finishes in a few minutes and the val loss bottoms out around
~1.47 -- good enough to produce recognizable (if nonsensical) Shakespearean text.

Usage:
    python -m mtlab.track1_nanogpt.data.shakespeare_char.prepare
    python -m mtlab.track1_nanogpt.train --config shakespeare_char
    python -m mtlab.track1_nanogpt.sample --out_dir out/shakespeare_char

Variables defined here override the TrainConfig dataclass defaults.
"""

# --- data / io -----------------------------------------------------------
dataset = "shakespeare_char"
out_dir = "out/shakespeare_char"

# --- model size (small, matches the video) -------------------------------
n_layer = 6
n_head = 6
n_embd = 384
block_size = 256  # context length: 256 chars is plenty for this dataset
dropout = 0.2  # the dataset is tiny, so regularize a bit
bias = False

# --- optimization --------------------------------------------------------
batch_size = 64
max_iters = 5000  # ~3 minutes on a modern GPU
eval_interval = 250  # check train/val loss (and maybe checkpoint) 20 times total
eval_iters = 200

# A small char model tolerates a relatively high LR. Cosine-decay it down to
# learning_rate / 10 across the full run, with a short warmup.
learning_rate = 1e-3
min_lr = 1e-4
warmup_iters = 100
lr_decay_iters = 5000  # match max_iters so LR reaches min_lr at the very end
weight_decay = 1e-1
grad_clip = 1.0

# --- system --------------------------------------------------------------
device = "cuda"
dtype = "bfloat16"  # Blackwell (sm_120) has great bf16 throughput
compile = False  # set True for a speedup once you trust the pipeline
