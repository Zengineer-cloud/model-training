"""Track 1: a tiny, char-level GPT trained from scratch.

This package is intentionally close to Andrej Karpathy's nanoGPT so that his
"Let's build GPT: from scratch, in code, spelled out" video maps almost
line-for-line onto the code here. The goal is *understanding the mechanics*
of a decoder-only transformer, not raw performance:

    model.py    -- the GPT itself (attention, MLP, blocks, generate)
    train.py    -- the training loop; start here, it names the modules it uses
    sample.py   -- load a checkpoint and generate text
    config/     -- per-dataset hyperparameter overrides
    data/       -- dataset preparation scripts (download/clean -> *.bin)

Start with the Shakespeare sanity run, then swap in your own Obsidian notes.
See ``docs/TRACK1.md`` for the full walkthrough.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# ``GPT``/``GPTConfig`` live in model.py, which imports torch at module scope.
# We expose them lazily (PEP 562) so that importing a torch-free submodule --
# notably ``mtlab.track1_nanogpt.data.obsidian_char.prepare``, which only needs
# stdlib + numpy + mtlab.common -- does not drag torch in via this package's
# __init__ and crash on machines without the GPU stack installed.
if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from mtlab.track1_nanogpt.model import GPT, GPTConfig

__all__ = ["GPT", "GPTConfig"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from mtlab.track1_nanogpt import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
