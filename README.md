# mtlab — a personal model-training lab

Two learning tracks in one repo, for going from "I use models" to "I can train
and fine-tune them."

- **Track 1 — nanoGPT from scratch.** A tiny, heavily commented char-level GPT
  trained from zero, kept close to Karpathy's nanoGPT so the video maps onto the
  code. The point is to *understand* attention, blocks, and the training loop —
  not to ship a model.
- **Track 2 — Unsloth QLoRA fine-tune.** Fine-tune a real small instruct model
  on **your own Obsidian vault**, two ways:
  1. **Continued pretraining (CPT)** on the raw notes, and
  2. **Synthetic Q&A SFT**, where a *local* OpenAI-compatible teacher (e.g. LM
     Studio on a secondary box) generates instruction/answer pairs from your
     notes.

  Then export to **GGUF** for LM Studio.

> **Privacy:** your Obsidian vault and every derived artifact (datasets,
> checkpoints, GGUFs) are **never committed**. Only code ships. See
> [`.gitignore`](.gitignore) and [docs/DATA.md](docs/DATA.md).

---

## Hardware target

| | |
|---|---|
| **GPU** | NVIDIA RTX 5070 Ti, 16 GB, Blackwell (compute capability sm_120) |
| **Precision** | bf16 supported |
| **Primary env** | WSL2 Ubuntu 24.04, Python 3.12 venv |
| **PyTorch** | stable ≥ 2.7 via the **cu128** wheel index (Blackwell sm_120) |
| **Portability** | a Dockerfile is provided for a secondary RTX 3080 box, plus Colab notebooks for Track 1 & Track 2 |

[![Open Track 1 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zengineer-cloud/model-training/blob/refactor/track1-split-train/notebooks/track1_nanogpt_colab.ipynb)
[![Open Track 2 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zengineer-cloud/model-training/blob/refactor/track1-split-train/notebooks/track2_qlora_colab.ipynb)

> Native Windows Python is 3.14 and is **not** a target — run everything inside
> WSL2.

---

## Quickstart

All commands run **inside WSL2**.

```bash
# 1. Clone
git clone <your-private-remote> model-training && cd model-training

# 2. One-time setup: creates a 3.12 venv and installs torch (cu128) + deps.
bash scripts/setup_wsl.sh

# 3. Sanity-check the environment (GPU, CUDA, bf16, imports).
python scripts/check_env.py

# 4. Track 1 — prepare the char-level dataset, then train the tiny GPT.
python -m mtlab.track1_nanogpt.data.shakespeare_char.prepare
python -m mtlab.track1_nanogpt.train

# 5. Track 2 — fine-tune on your vault (set OBSIDIAN_VAULT_PATH first; see below).
#    SFT path:
python -m mtlab.track2_finetune.train_qlora
#    or continued-pretraining path:
python -m mtlab.track2_finetune.train_cpt
```

Before Track 2, copy `.env.example` to `.env` and set `OBSIDIAN_VAULT_PATH` (and,
if you use a remote teacher box, `QA_TEACHER_BASE_URL`). The `Makefile` wraps all
of these as `make t1-train`, `make t2-train-sft`, etc. — run `make` with no args
for the full list.

---

## Repo layout

```
model-training/
├── pyproject.toml              # package "mtlab", src layout, optional dep groups
├── Makefile                    # setup / lint / test + per-track convenience targets
├── config/default.yaml         # defaults (env vars override)
├── .env.example                # copy to .env; vault path + teacher endpoint
├── scripts/
│   ├── setup_wsl.sh            # venv + torch (cu128) + unsloth install
│   └── check_env.py            # GPU / CUDA / import sanity check
├── docker/                     # Dockerfile + compose (portability to 3080 box)
├── docs/                       # ENVIRONMENT, TRACK1, TRACK2, DATA
├── src/mtlab/
│   ├── common/                 # config.py, obsidian.py (shared by both tracks)
│   ├── track1_nanogpt/         # model.py, train.py + its helpers, sample.py, config/, data/
│   └── track2_finetune/        # train_qlora.py, train_cpt.py, export_gguf.py, data/
└── tests/                      # pytest (CPU-only, no torch)
```

---

## Docs

- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) — WSL2 setup, CUDA/cu128, Docker.
- [docs/TRACK1.md](docs/TRACK1.md) — nanoGPT walkthrough.
- [docs/TRACK2.md](docs/TRACK2.md) — Unsloth QLoRA, CPT vs SFT, GGUF export.
- [docs/DATA.md](docs/DATA.md) — Obsidian vault handling and the privacy stance.

---

## License

[MIT](LICENSE) © 2026 cleverfakealias
