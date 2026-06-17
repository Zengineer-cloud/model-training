"""Track 2: Fine-tuning a real small instruct model on your own Obsidian vault.

This track uses `Unsloth <https://github.com/unslothai/unsloth>`_ to QLoRA
fine-tune a small instruct model two complementary ways:

* **Continued pretraining (CPT)** on the *raw* cleaned note text -- teaches the
  model your vocabulary, facts, and writing style. See :mod:`mtlab.track2_finetune.train_cpt`.
* **Supervised fine-tuning (SFT)** on *synthetic instruction/answer pairs*
  generated from your notes by a local teacher model -- teaches the model to
  behave like an assistant that knows your material. See
  :mod:`mtlab.track2_finetune.train_qlora`.

The trained adapter is then exported to GGUF (:mod:`mtlab.track2_finetune.export_gguf`)
so it can be loaded into LM Studio / Ollama / llama.cpp.

Privacy: your notes are only ever sent to the *local* OpenAI-compatible endpoint
you configure (default ``http://localhost:1234/v1``). Nothing leaves your network.

All heavy ML imports (``unsloth``, ``torch``, ``trl``, ``datasets``) live inside
functions or behind guarded imports so this package imports cleanly even when
those dependencies are not installed (e.g. on CI). See ``scripts/setup_wsl.sh``
to install them.
"""

from __future__ import annotations

__all__ = ["data"]
