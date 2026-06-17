"""mtlab: a personal model-training lab.

Two learning tracks share this package:

* ``track1_nanogpt`` -- a tiny, heavily commented char-level GPT trained from
  scratch to understand transformer mechanics (closely follows Karpathy's
  nanoGPT so the video maps onto the code).
* ``track2_finetune`` -- Unsloth QLoRA fine-tuning of a small instruct model on
  the user's own Obsidian vault, via both continued pretraining (raw notes) and
  synthetic Q&A supervised fine-tuning, with GGUF export for LM Studio.

The :mod:`mtlab.common` subpackage holds shared config loading and Obsidian
vault parsing used by both tracks.
"""

__version__ = "0.1.0"
