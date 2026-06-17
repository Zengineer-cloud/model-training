# mtlab Makefile. Run targets INSIDE WSL2 (Ubuntu 24.04, Python 3.12 venv).
# `make` with no args prints this help.

PYTHON ?= python

.DEFAULT_GOAL := help

.PHONY: help setup check lint fmt typecheck test \
	t1-data t1-train t1-sample \
	t2-cpt-data t2-qa t2-train-sft t2-train-cpt t2-gguf

help:  ## Show this help
	@echo "mtlab targets (run inside WSL2):"
	@echo ""
	@echo "  Environment"
	@echo "    setup          One-time: venv + torch (cu128) + deps"
	@echo "    check          Sanity-check GPU/CUDA/imports"
	@echo ""
	@echo "  Quality gates"
	@echo "    lint           ruff check + black --check"
	@echo "    fmt            black + ruff --fix"
	@echo "    typecheck      mypy src"
	@echo "    test           pytest"
	@echo ""
	@echo "  Track 1 (nanoGPT)"
	@echo "    t1-data        Prepare char-level dataset"
	@echo "    t1-train       Train the tiny GPT"
	@echo "    t1-sample      Sample from a checkpoint"
	@echo ""
	@echo "  Track 2 (Unsloth QLoRA)"
	@echo "    t2-cpt-data    Build continued-pretraining dataset from the vault"
	@echo "    t2-qa          Synthesize Q&A pairs via the local teacher"
	@echo "    t2-train-sft   Fine-tune (synthetic Q&A SFT)"
	@echo "    t2-train-cpt   Continued pretraining on raw notes"
	@echo "    t2-gguf        Export the fine-tuned model to GGUF"

# --- Environment -----------------------------------------------------------
setup:  ## One-time environment setup
	bash scripts/setup_wsl.sh

check:  ## Sanity-check the environment
	$(PYTHON) scripts/check_env.py

# --- Quality gates ---------------------------------------------------------
lint:  ## ruff check + black --check
	ruff check src/ tests/
	black --check src/ tests/

fmt:  ## Auto-format: black + ruff --fix
	black src/ tests/
	ruff check --fix src/ tests/

typecheck:  ## Type-check the package
	mypy src

test:  ## Run the test suite
	pytest

# --- Track 1: nanoGPT ------------------------------------------------------
t1-data:  ## Prepare the char-level dataset (tiny-Shakespeare default)
	$(PYTHON) -m mtlab.track1_nanogpt.data.shakespeare_char.prepare

t1-train:  ## Train the tiny char-level GPT
	$(PYTHON) -m mtlab.track1_nanogpt.train

t1-sample:  ## Sample text from a trained checkpoint
	$(PYTHON) -m mtlab.track1_nanogpt.sample

# --- Track 2: Unsloth QLoRA ------------------------------------------------
t2-cpt-data:  ## Build the continued-pretraining dataset from the vault
	$(PYTHON) -m mtlab.track2_finetune.data.build_cpt_dataset

t2-qa:  ## Synthesize Q&A pairs via the local teacher endpoint
	$(PYTHON) -m mtlab.track2_finetune.data.generate_qa

t2-train-sft:  ## Fine-tune via synthetic Q&A SFT
	$(PYTHON) -m mtlab.track2_finetune.train_qlora

t2-train-cpt:  ## Continued pretraining on raw notes
	$(PYTHON) -m mtlab.track2_finetune.train_cpt

t2-gguf:  ## Export the fine-tuned model to GGUF for LM Studio
	$(PYTHON) -m mtlab.track2_finetune.export_gguf
