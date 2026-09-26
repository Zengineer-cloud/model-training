"""Track 2 data pipeline: turn an Obsidian vault into training datasets.

Two builders are provided:

* :mod:`mtlab.track2_finetune.data.build_cpt_dataset` -- writes raw cleaned note
  chunks as ``{"text": ...}`` JSONL for continued pretraining.
* :mod:`mtlab.track2_finetune.data.generate_qa` -- calls a local teacher model
  to synthesize instruction/answer pairs grounded in each chunk, written as
  ``{"messages": [...]}`` JSONL for supervised fine-tuning.

Both rely on :func:`mtlab.track2_finetune.data.chunk.chunk_text` to split notes
into overlapping, paragraph-aware chunks.
"""

from __future__ import annotations

from mtlab.track2_finetune.data.chunk import chunk_text

__all__ = ["chunk_text"]
