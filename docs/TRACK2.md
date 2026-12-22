# Track 2 -- Fine-tuning a real model on your Obsidian vault (Unsloth QLoRA)

Track 2 takes a small real instruct model and adapts it to *your* material two
complementary ways, then exports it to GGUF for LM Studio. Everything runs locally
on the RTX 5070 Ti (16 GB, Blackwell). Your notes never leave your network.

- **SFT (supervised fine-tuning)** -> an assistant that *answers questions* about
  your notes. Trained on synthetic Q&A pairs. Use this if you want a chatbot /
  agent backend that knows your stuff.
- **CPT (continued pretraining)** -> a model that *writes in your style* and has
  absorbed your facts/vocabulary. Trained on raw note text. Use this for
  autocomplete-style knowledge and tone, or as a base you then SFT on top of.

You can do either or both (CPT first, then SFT on the CPT checkpoint is a common
"knowledge then behavior" recipe).

> Prereq: a working GPU environment (see [ENVIRONMENT.md](./ENVIRONMENT.md)).
> Install with `bash scripts/setup_wsl.sh`. The library code imports without the
> ML stack, but training/export needs it.
>
> **Google Colab:** A ready-to-run notebook with live TensorBoard, performance
> metrics dashboards, and optional GGUF export lives at
> [`notebooks/track2_qlora_colab.ipynb`](../notebooks/track2_qlora_colab.ipynb):
>
> [![Open Track 2 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zengineer-cloud/model-training/blob/refactor/track1-split-train/notebooks/track2_qlora_colab.ipynb)

---

## (a) Point at your vault and your local teacher

Copy `.env.example` to `.env` and fill in:

```bash
OBSIDIAN_VAULT_PATH=/mnt/c/Users/you/Obsidian/MyVault   # absolute path to the vault
QA_TEACHER_BASE_URL=http://localhost:1234/v1            # local OpenAI-compatible endpoint
QA_TEACHER_API_KEY=lm-studio                            # local servers ignore this
QA_TEACHER_MODEL=local-model                            # whatever your server reports
# HF_TOKEN=hf_...                                       # only for gated base models
```

The teacher endpoint is your **larger** local instruct model -- e.g. LM Studio's
Local Server running on the RTX 3080 box. If it's a different machine, replace
`localhost` with that box's LAN IP, e.g. `http://192.168.1.50:1234/v1`.

If `OBSIDIAN_VAULT_PATH` is unset, the data builders raise a clear error.

---

## (b) Build the data

Both builders read the vault, clean each note (see [DATA.md](./DATA.md)), and
chunk it. Output goes under `data/track2/` (gitignored).

### CPT corpus (raw text)

```bash
python -m mtlab.track2_finetune.data.build_cpt_dataset
# -> data/track2/cpt.jsonl  with rows {"text": "<chunk>"}
```

### Synthetic Q&A (for SFT)

This calls your local teacher once per chunk. **Always smoke-test first:**

```bash
# See the exact prompt without calling the network:
python -m mtlab.track2_finetune.data.generate_qa --dry-run

# Generate from only the first 5 chunks to sanity-check output quality:
python -m mtlab.track2_finetune.data.generate_qa --limit 5

# Full run -- resumable: safe to Ctrl-C and re-run, it skips done chunks:
python -m mtlab.track2_finetune.data.generate_qa
# -> data/track2/qa.jsonl  with rows {"messages": [{user}, {assistant}]}
```

Inspect `data/track2/qa.jsonl` and delete bad rows before training. Garbage in,
garbage out -- a few hundred *good* pairs beat thousands of mediocre ones.

---

## (c) Train

### SFT (assistant behavior)

```bash
python -m mtlab.track2_finetune.train_qlora                 # uses defaults
python -m mtlab.track2_finetune.train_qlora --max-steps 60  # quick run
python -m mtlab.track2_finetune.train_qlora --epochs 2 --max-steps -1   # full pass
```

Saves LoRA adapters to `checkpoints/track2/qlora-sft/`.

### CPT (style / knowledge)

```bash
python -m mtlab.track2_finetune.train_cpt
python -m mtlab.track2_finetune.train_cpt --max-steps 120
```

Saves LoRA adapters to `checkpoints/track2/cpt/`.

**SFT vs CPT -- when to use which**

| | SFT (`train_qlora.py`) | CPT (`train_cpt.py`) |
|---|---|---|
| Data | Q&A pairs (`qa.jsonl`) | raw note chunks (`cpt.jsonl`) |
| Teaches | how to *answer* | what to *know* / how to *write* |
| LoRA targets | attn + MLP projections | + `embed_tokens` + `lm_head` |
| Learning rate | 2e-4 | 5e-5 (LoRA) + 5e-6 (embeddings) |
| Use when | building a Q&A assistant/agent | absorbing new knowledge/style |

### Hyperparameter guidance

- **rank `r`**: capacity of the adapter. 16 is a solid default. Bump to 32/64 for
  larger/more varied corpora.
- **`alpha`**: scaling. Rule of thumb `alpha = r`, or `2*r` to push the adapter
  harder. To *assimilate genuinely new information*, a common trick is **lower
  rank + higher alpha** (e.g. `r=8, alpha=32`) so a compact adapter exerts strong
  influence.
- **`dropout`**: keep at `0` -- it's fastest and Unsloth-optimized.
- **learning rate**: SFT 2e-4 is standard. CPT uses 5e-5 with a *separate* gentle
  embedding LR (5e-6) so embeddings drift slowly while LoRA moves faster.
- **steps/epochs**: start with `--max-steps 60` to confirm the loss drops, then do
  1-3 epochs over the full dataset.

### 16 GB VRAM tips (RTX 5070 Ti, Blackwell sm_120)

- A 3B model in 4-bit + rank-16 LoRA + batch 2 + grad-accum 4 fits comfortably at
  `max_seq_length=2048`.
- If you OOM: lower `--max-seq-length` first (e.g. 1024), then `--batch-size` to 1
  (raise `--grad-accum` to keep the effective batch size).
- `use_gradient_checkpointing="unsloth"` and `optim=adamw_8bit` are already on --
  they're the big VRAM savers.
- bf16 is used everywhere (Blackwell supports it natively; no fp16 needed).
- For even more headroom, use the Qwen3-1.7B alt in
  `src/mtlab/track2_finetune/config/llama32_3b_qlora.yaml`.

---

## (d) Export to GGUF and load in LM Studio

```bash
python -m mtlab.track2_finetune.export_gguf --adapter checkpoints/track2/qlora-sft
# default quant q4_k_m -> out/gguf/<model>.gguf
python -m mtlab.track2_finetune.export_gguf --adapter checkpoints/track2/cpt --quant q8_0
```

Quant choices: `q4_k_m` (default, best size/quality), `q8_0` (near-lossless,
larger), `f16` (full half precision).

Then on the 3080 box: copy the `.gguf` into LM Studio's models folder
(`~/.lmstudio/models/<author>/<model>/`) or use **My Models -> Import**, select it,
and Load.

---

## (e) Wire it behind an OpenAI-compatible endpoint for an agent

LM Studio (and Ollama, and `llama.cpp`'s `llama-server`) all expose an
OpenAI-compatible API. In LM Studio: load your GGUF, open **Local Server**, Start.
It serves at `http://localhost:1234/v1` by default.

Your agents/MCP servers can then point any OpenAI client at it:

```python
from openai import OpenAI

client = OpenAI(base_url="http://192.168.1.50:1234/v1", api_key="lm-studio")
resp = client.chat.completions.create(
    model="your-finetuned-model",
    messages=[{"role": "user", "content": "What did my notes say about X?"}],
)
print(resp.choices[0].message.content)
```

Note the symmetry: the *same* kind of local endpoint you used as the **teacher**
in step (b) is what you now serve your **student** behind. You can even chain
boxes: 3080 serving the teacher for data gen, 5070 Ti training, then deploy the
student wherever you want.
