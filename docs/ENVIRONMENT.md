# Environment Setup

This is the authoritative environment guide for **mtlab**. It covers the
primary path (WSL2 Ubuntu-24.04) and the portable alternative (Docker), plus
the verified install facts for the RTX 5070 Ti (Blackwell, sm_120) and a
troubleshooting section.

---

## Why WSL2 (and not native Windows)

The ML stack we depend on -- PyTorch cu128, Unsloth, bitsandbytes, triton --
ships Linux wheels and is validated on Linux. The native Windows Python on this
machine is **3.14**, which the stack does **not** support yet, and several of
these packages have no Windows wheels at all. WSL2 gives us a real Linux
userland with full CUDA passthrough to the GPU, so we target **WSL2
Ubuntu-24.04 with Python 3.12**.

For a fully reproducible, host-agnostic build (e.g. moving to the secondary
RTX 3080 box), use the [Docker alternative](#docker-alternative) instead.

---

## Verified install facts (Blackwell / RTX 5070 Ti)

The RTX 5070 Ti is Blackwell, compute capability **sm_120 == (12, 0)**, 16 GB,
bf16-capable. The installed driver exposes **CUDA 13.3** (UMD), which is
backward compatible with the CUDA 12.8 (cu128) runtime the wheels target.

- **PyTorch:** stable `torch >= 2.7` ships Blackwell sm_120 cu128 wheels
  (current stable is ~2.11). **No nightly needed.** Install from the cu128
  index:
  ```bash
  # pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  # uv
  uv pip install torch torchvision --torch-backend=cu128
  ```
- **Unsloth:** Blackwell is supported.
  ```bash
  pip install unsloth
  # or, explicitly:
  uv pip install unsloth unsloth_zoo bitsandbytes
  uv pip install -U "triton>=3.3.1"
  ```
- **bitsandbytes:** ships cu128 wheels and works out of the box (needed for
  4-bit QLoRA).
- **triton:** must be `>=3.3.1` for sm_120.

---

## WSL2 setup (primary path)

### 1. Install / ensure Ubuntu-24.04

From an elevated **Windows PowerShell**:

```powershell
wsl --install -d Ubuntu-24.04
# If WSL is already installed but you don't have this distro:
wsl --list --online        # confirm Ubuntu-24.04 is available
wsl --install -d Ubuntu-24.04
```

Open the distro: `wsl -d Ubuntu-24.04`.

### 2. Clone the repo into the Linux filesystem

Clone into the **Linux** home (e.g. `~/github_projects`), **not** a
`/mnt/c/...` Windows path. Disk I/O across the Windows<->Linux boundary is
dramatically slower and will bottleneck data prep and checkpointing.

```bash
mkdir -p ~/github_projects && cd ~/github_projects
git clone <your-private-repo-url> model-training
cd model-training
```

### 3. Run the setup script

```bash
bash scripts/setup_wsl.sh
```

This will (idempotently): verify it is running on Linux, check for `python3.12`
(with an apt hint if missing), install `uv` if absent, create `.venv` with
Python 3.12, install PyTorch + torchvision (cu128), install `mtlab` with the
`track1,track2,dev` extras, and install the Unsloth Blackwell path.

### 4. Activate the venv and verify

```bash
source .venv/bin/activate
python scripts/check_env.py
```

`check_env.py` prints PASS/WARN/FAIL lines. A healthy Blackwell box shows
`Compute capability 12.0 (sm_120, Blackwell)` and `bf16 supported`. It exits
non-zero only on hard failures (old Python, missing torch, CUDA unavailable);
missing optional packages are WARN.

### 5. Configure secrets

```bash
cp .env.example .env
# edit .env and set OBSIDIAN_VAULT_PATH (and QA_TEACHER_* if not using defaults)
```

---

## Docker alternative

Portable, host-agnostic build. Good for the secondary RTX 3080 box or any
machine where you don't want to manage a WSL2 venv.

**Prerequisite:** NVIDIA driver + **nvidia-container-toolkit** on the host so
Docker can see the GPU.

### Build + run directly

```bash
docker build -f docker/Dockerfile -t mtlab .
docker run --gpus all -it -v "$PWD":/workspace mtlab
# inside the container:
python scripts/check_env.py
```

### Or via docker compose

```bash
docker compose -f docker/docker-compose.yml build
docker compose -f docker/docker-compose.yml run --rm trainer
# inside the container:
python scripts/check_env.py
```

The compose service reserves the GPU declaratively and reads secrets from
`.env`. On the RTX 3080 box `check_env.py` will **WARN** (not fail) about the
non-sm_120 compute capability -- that is expected.

---

## Troubleshooting

### `sm_120 is not compatible` / kernel errors on launch

You almost certainly installed a torch wheel without Blackwell support (e.g.
the default PyPI CPU/cu121 build, or a nightly mismatch). Reinstall from the
cu128 index:

```bash
uv pip uninstall torch torchvision
uv pip install torch torchvision --torch-backend=cu128
python scripts/check_env.py   # should show sm_120 + CUDA available
```

### bitsandbytes CUDA mismatch

Symptoms: import errors mentioning a missing `libbitsandbytes_cudaXXX.so`, or a
CUDA version warning. Ensure you let bitsandbytes pull its **cu128** wheel
(works out of the box) and that triton is `>=3.3.1`:

```bash
uv pip install -U bitsandbytes "triton>=3.3.1"
```

If a stale build is cached, uninstall first, then reinstall.

### Out of memory (OOM) at 16 GB

The 5070 Ti has 16 GB. For Track 2 fine-tuning, reduce memory pressure by:

- Lowering `track2.max_seq_length` (default 2048 -> try 1024).
- Reducing the per-device batch size and raising gradient accumulation to keep
  the effective batch the same.
- Confirming 4-bit loading is active (QLoRA via `load_in_4bit=True`).
- Switching the base model to the lighter alternative noted in config
  (`unsloth/Qwen3-1.7B`) instead of the 3B default.

### `python3.12` not found in WSL2

```bash
sudo apt-get update
sudo apt-get install -y python3.12 python3.12-venv python3.12-dev
```

### uv not on PATH after install

The official installer drops `uv` into `~/.local/bin`. Add it to PATH and
re-open the shell:

```bash
export PATH="$HOME/.local/bin:$PATH"
```
