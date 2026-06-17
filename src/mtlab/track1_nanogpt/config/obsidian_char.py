"""Config for training the char-level GPT on YOUR Obsidian notes.

Same tiny architecture as the Shakespeare run, just pointed at the
``obsidian_char`` dataset. After preparing the data (which cleans your vault and
encodes it to bytes), this learns *your writing at the character level*: the
model picks up your punctuation habits, recurring phrases, headings style, and
general "voice". It is a toy -- char-level on a small personal corpus -- but it
makes the "the model imitates its training data" idea visceral when the samples
suddenly start sounding like your own notes.

Usage:
    # set OBSIDIAN_VAULT_PATH (in .env or the environment) first, then:
    python -m mtlab.track1_nanogpt.data.obsidian_char.prepare
    python -m mtlab.track1_nanogpt.train --config obsidian_char
    python -m mtlab.track1_nanogpt.sample --out_dir out/obsidian_char --prompt "## "

Notes:
  * A personal vault is usually *smaller* than tiny Shakespeare, so this model
    will overfit fast. Watch val loss carefully (see docs/TRACK1.md) and consider
    raising dropout or lowering max_iters if val loss turns up early.
  * Char-level means vocab_size is just the set of distinct characters in your
    notes (it is read from meta.pkl at train time, so nothing to set here).
"""

# --- data / io -----------------------------------------------------------
dataset = "obsidian_char"
out_dir = "out/obsidian_char"

# --- model size (same small model as Shakespeare) ------------------------
n_layer = 6
n_head = 6
n_embd = 384
block_size = 256
dropout = 0.2  # personal corpora are small; bump this up if it overfits hard
bias = False

# --- optimization --------------------------------------------------------
batch_size = 64
max_iters = 5000
eval_interval = 250
eval_iters = 200

learning_rate = 1e-3
min_lr = 1e-4
warmup_iters = 100
lr_decay_iters = 5000
weight_decay = 1e-1
grad_clip = 1.0

# --- system --------------------------------------------------------------
device = "cuda"
dtype = "bfloat16"
compile = False
