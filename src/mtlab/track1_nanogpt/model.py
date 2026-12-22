"""A minimal, heavily-commented GPT (decoder-only transformer).

This file is deliberately close to Karpathy's nanoGPT ``model.py`` so that the
"Let's build GPT" video maps onto it. Every non-obvious step is commented so a
reader new to transformers can follow the *shapes* and the *intuition*.

Naming follows the GPT-2 conventions because we want our state dict to look
familiar:
    wte  = token   embedding table  (word/token embeddings)
    wpe  = position embedding table
    ln_* = LayerNorm layers
    lm_head = the final linear that maps the residual stream back to vocab logits

Tensor-shape legend used throughout:
    B = batch size
    T = time / sequence length (number of tokens in the context)
    C = embedding dimension (``n_embd``), aka the width of the "residual stream"
    nh = number of attention heads
    hs = head size = C // nh
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """Hyperparameters that fully describe the model's architecture.

    Defaults match the small char-level model from the nanoGPT video, which is
    big enough to clearly overfit tiny Shakespeare yet trains in minutes on a
    consumer GPU.
    """

    block_size: int = 256  # maximum context length (T) the model can attend over
    vocab_size: int = 65  # number of distinct tokens; overridden from meta.pkl
    n_layer: int = 6  # number of transformer Blocks stacked in sequence
    n_head: int = 6  # number of attention heads per block (C must divide by this)
    n_embd: int = 384  # embedding dimension C (width of the residual stream)
    dropout: float = 0.2  # dropout prob; >0 helps regularize the tiny dataset
    bias: bool = False  # use bias in Linear/LayerNorm? False is slightly better+faster


class LayerNorm(nn.Module):
    """LayerNorm with an *optional* bias.

    PyTorch's ``nn.LayerNorm`` always has a bias; GPT-2 style models often drop
    it. We reimplement the thin wrapper so ``bias=False`` is possible while
    keeping the fast fused ``F.layer_norm`` kernel underneath.
    """

    def __init__(self, ndim: int, bias: bool) -> None:
        super().__init__()
        # gamma (scale): learned per-feature multiplier, initialized to 1.
        self.weight = nn.Parameter(torch.ones(ndim))
        # beta (shift): learned per-feature offset, initialized to 0 -- or None.
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize over the last dim (the feature/embedding dim) per token.
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention -- the heart of the transformer.

    "Self-attention" means each token builds a query and looks at the keys of
    every (allowed) token to decide how much of their values to pull into its
    own representation. "Causal" means a token may only attend to itself and
    earlier tokens -- never the future -- which is what makes this a *language
    model* that can be sampled left-to-right.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # C must split evenly into nh heads of size hs.
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"

        # One Linear produces Q, K, and V for *all* heads at once, then we split.
        # Output width is 3*C: [C for query | C for key | C for value].
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection: mixes the concatenated head outputs back to width C.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # Regularization. attn_dropout is applied inside SDPA on the attention
        # weights; resid_dropout on the block's output (the residual branch).
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()  # batch, sequence length, embedding dim (C == n_embd)

        # --- compute query, key, value for all heads in one matmul -----------
        # c_attn(x) -> (B, T, 3C); split the last dim into three (B, T, C) chunks.
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # --- reshape each into (B, nh, T, hs) so heads run "in parallel" -----
        # We view C as (nh, hs), then transpose so the head axis sits before T.
        # Attention then operates independently within each head.
        hs = C // self.n_head
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)

        # --- scaled dot-product attention ------------------------------------
        # Mathematically: softmax( (Q @ K^T) / sqrt(hs) + causal_mask ) @ V
        #   Q @ K^T  -> (B, nh, T, T): similarity of each query to each key.
        #   / sqrt(hs) keeps the logits' variance stable as head size grows.
        #   causal_mask sets the upper triangle to -inf so position t cannot see
        #              positions > t (no peeking at the future).
        #   softmax over the last dim turns scores into attention weights.
        #   @ V      -> (B, nh, T, hs): weighted blend of value vectors.
        # We use PyTorch's fused kernel (Flash-Attention when available) and let
        # ``is_causal=True`` build the triangular mask for us -- faster and more
        # memory-efficient than materializing the (T, T) mask ourselves.
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # --- re-assemble heads -----------------------------------------------
        # (B, nh, T, hs) -> (B, T, nh, hs) -> (B, T, C): concatenate head outputs.
        # ``contiguous`` because transpose only changed strides, not memory layout.
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Final linear projection + residual-branch dropout.
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Position-wise feed-forward network (the "MLP" inside each block).

    After tokens have *communicated* via attention, each token is *processed*
    independently by this 2-layer MLP. The classic transformer uses a 4x hidden
    expansion: C -> 4C -> C, with a GELU nonlinearity in between.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()  # smooth nonlinearity, the GPT-2 choice
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)  # (B, T, C) -> (B, T, 4C): expand
        x = self.gelu(x)  # nonlinearity
        x = self.c_proj(x)  # (B, T, 4C) -> (B, T, C): project back
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """One transformer block: pre-norm attention + pre-norm MLP, both residual.

    "Pre-norm" means we LayerNorm the input *before* each sub-layer and add the
    result back to the input (a residual/skip connection). The running sum that
    flows down the stack is the "residual stream": every block reads from it,
    computes a delta, and writes the delta back. This keeps gradients healthy in
    deep stacks and lets the model choose how much each block contributes.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x = x + sublayer(norm(x)) for each of attention and MLP.
        x = x + self.attn(self.ln_1(x))  # tokens "communicate"
        x = x + self.mlp(self.ln_2(x))  # tokens are "processed"
        return x


class Trunk(nn.Module):
    """The layers between the token ids and ``lm_head``.

    nanoGPT groups these in an ``nn.ModuleDict``. A small class gives the same
    state-dict names (``transformer.wte.weight``, ...) and lets a type checker
    know what each layer is.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)  # token embeddings
        self.wpe = nn.Embedding(config.block_size, config.n_embd)  # position embeddings
        self.drop = nn.Dropout(config.dropout)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd, bias=config.bias)  # final layer norm


class GPT(nn.Module):
    """The full GPT language model.

    Pipeline (shapes in parens):
        idx (B, T) ints
          -> token embeddings wte[idx]        (B, T, C)
          +  position embeddings wpe[0..T]     (T, C) broadcast over batch
          -> dropout
          -> n_layer transformer Blocks        (B, T, C)
          -> final LayerNorm                   (B, T, C)
          -> lm_head                           (B, T, vocab_size) = logits
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # The trunk of the model, grouped in one module for readable state dicts.
        self.transformer = Trunk(config)
        # Maps the residual stream back to a score per vocabulary token.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # --- weight tying ----------------------------------------------------
        # The input token-embedding matrix wte (vocab_size x C) and the output
        # projection lm_head (C x vocab_size) are forced to be the *same* matrix
        # (transposed). Intuition: the geometry that decides "this token means X"
        # on the way in should match the geometry that scores "the next token is
        # X" on the way out. This saves ~vocab_size*C parameters and tends to
        # improve generalization. (Press & Wolf 2017; used by GPT-2.)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize all weights, then apply the special scaled init to the
        # residual projections (see _init_weights for the reasoning).
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                # GPT-2 scales residual-path projections by 1/sqrt(2 * n_layer)
                # so the variance of the residual stream doesn't blow up as more
                # blocks accumulate into it.
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # Report parameter count once at construction time.
        print(f"number of parameters: {self.get_num_params() / 1e6:.2f}M")

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return the number of trainable parameters.

        By default the position-embedding params are *excluded* (``non_embedding``)
        to match how nanoGPT reports model size. The token embeddings are tied to
        lm_head, so they are counted as part of the "real" weights.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2 style initialization: small normal for Linear/Embedding."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the model.

        Args:
            idx: (B, T) tensor of token indices (the context).
            targets: optional (B, T) tensor of next-token indices for training.
                When provided we also return the cross-entropy loss.

        Returns:
            (logits, loss). During training ``logits`` is (B, T, vocab_size) and
            ``loss`` is a scalar. At inference (targets=None) we compute logits
            only for the *last* position to save work, so ``logits`` is
            (B, 1, vocab_size) and ``loss`` is None.
        """
        device = idx.device
        b, t = idx.size()
        assert (
            t <= self.config.block_size
        ), f"sequence length {t} exceeds block_size {self.config.block_size}"

        # Positions 0..t-1, used to look up positional embeddings.
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # (T,)

        tok_emb = self.transformer.wte(idx)  # (B, T, C): what each token *is*
        pos_emb = self.transformer.wpe(pos)  # (T, C): where each token *is*
        x = self.transformer.drop(tok_emb + pos_emb)  # broadcast-add -> (B, T, C)

        # Push the residual stream through every block, then final-normalize it.
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # Training: produce logits for every position and compute loss.
            logits = self.lm_head(x)  # (B, T, vocab_size)
            # cross_entropy wants (N, vocab) logits vs (N,) targets, so flatten
            # the batch and time axes together. ignore_index=-1 lets callers mask
            # padding/unwanted positions if they ever want to.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            # Inference: we only need the prediction for the final token, so run
            # lm_head on just x[:, -1, :] (the [-1] keeps the time dim as size 1).
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, vocab_size)
            loss = None

        return logits, loss

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
    ) -> torch.optim.Optimizer:
        """Build an AdamW optimizer with sensible parameter grouping.

        We split parameters into two groups:
          * decay group: every weight matrix (2D+ tensors) -- matmuls and
            embeddings get weight decay (L2 regularization).
          * no-decay group: biases and LayerNorm scales (1D tensors) -- these
            should *not* be decayed, as shrinking them toward zero hurts.
        This is the standard GPT-2 recipe.
        """
        # Only parameters that require gradients are candidates.
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay = sum(p.numel() for p in decay_params)
        num_nodecay = sum(p.numel() for p in nodecay_params)
        print(
            f"decayed params: {len(decay_params)} tensors, {num_decay:,} | "
            f"non-decayed: {len(nodecay_params)} tensors, {num_nodecay:,}"
        )
        # ``fused=True`` is a faster CUDA AdamW kernel; only enable on CUDA tensors.
        use_fused = any(p.is_cuda for p in decay_params)
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)
        return optimizer

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample ``max_new_tokens`` new tokens.

        Args:
            idx: (B, T) seed context of token indices.
            max_new_tokens: how many tokens to append.
            temperature: scales logits before softmax. <1 = greedier/sharper,
                >1 = more random. (Logits / temperature.)
            top_k: if set, restrict sampling to the k most-likely tokens.

        Returns:
            (B, T + max_new_tokens) tensor including the seed.
        """
        for _ in range(max_new_tokens):
            # If the running sequence is longer than block_size, crop to the last
            # block_size tokens -- the model only has positions for that many.
            idx_cond = (
                idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            )
            # Forward; logits is (B, 1, vocab_size) since targets is None.
            logits, _ = self(idx_cond)
            # Take the last step and apply temperature scaling.
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)
            if top_k is not None:
                # Keep only the top_k logits; set the rest to -inf so softmax
                # assigns them zero probability.
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            # Convert to probabilities and sample one token per batch row.
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # Append and loop.
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
