#!/usr/bin/env python3
"""Diagnostic environment check for mtlab.

Prints a PASS/WARN/FAIL report covering the Python version, PyTorch + CUDA
availability, the GPU compute capability (expecting sm_120 == (12, 0) for the
RTX 5070 Ti Blackwell), bf16 support, VRAM, and the optional bitsandbytes /
unsloth imports.

Exit code is non-zero when a *hard* requirement fails (Python too old, torch
missing, CUDA unavailable). Soft issues (wrong GPU, missing optional packages)
are reported as WARN and do not fail the script, so this remains useful on a
partially installed machine or a non-Blackwell box (e.g. the RTX 3080).

Only depends on the standard library plus torch (imported defensively).
"""

from __future__ import annotations

import sys

# ANSI colors -- harmless if the terminal does not support them.
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_RESET = "\033[0m"

# Tracks whether any hard requirement failed; drives the exit code.
_hard_failed = False


def _passed(msg: str) -> None:
    print(f"{_GREEN}[PASS]{_RESET} {msg}")


def _warn(msg: str) -> None:
    print(f"{_YELLOW}[WARN]{_RESET} {msg}")


def _failed(msg: str) -> None:
    global _hard_failed
    _hard_failed = True
    print(f"{_RED}[FAIL]{_RESET} {msg}")


def check_python() -> None:
    """Require Python 3.12+ (the project targets 3.12)."""
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) >= (3, 12):
        _passed(f"Python {version}")
    else:
        _failed(f"Python {version} -- mtlab requires >=3.12 (use the WSL2 3.12 venv)")


def check_torch() -> "object | None":
    """Import torch and report its version. Returns the module or None."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 -- report any import failure verbatim.
        _failed(f"import torch failed: {exc!r}")
        return None
    _passed(f"torch {torch.__version__}")
    return torch


def check_cuda(torch: "object") -> None:
    """Check CUDA availability, device name, compute capability, bf16, VRAM."""
    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        _failed(f"torch.cuda.is_available() raised: {exc!r}")
        return

    if not available:
        _failed("CUDA not available -- torch cannot see the GPU "
                "(wrong wheel? check you installed the cu128 build)")
        return
    _passed("CUDA available")

    # Device name.
    try:
        name = torch.cuda.get_device_name(0)
        _passed(f"GPU: {name}")
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not read device name: {exc!r}")

    # Compute capability -- expect (12, 0) == sm_120 for the RTX 5070 Ti.
    try:
        cap = torch.cuda.get_device_capability(0)
        if tuple(cap) == (12, 0):
            _passed(f"Compute capability {cap[0]}.{cap[1]} (sm_120, Blackwell)")
        else:
            _warn(f"Compute capability {cap[0]}.{cap[1]} -- expected (12, 0) for "
                  "the RTX 5070 Ti. Fine on other GPUs (e.g. RTX 3080), but if "
                  "you are on Blackwell this likely means the wrong torch wheel.")
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not read compute capability: {exc!r}")

    # bf16 support.
    try:
        if torch.cuda.is_bf16_supported():
            _passed("bf16 supported")
        else:
            _warn("bf16 NOT supported on this device -- fall back to fp16")
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not query bf16 support: {exc!r}")

    # VRAM (free / total) in GiB.
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        gib = 1024 ** 3
        _passed(f"VRAM: {free_bytes / gib:.1f} GiB free / {total_bytes / gib:.1f} GiB total")
    except Exception as exc:  # noqa: BLE001
        _warn(f"could not read VRAM via mem_get_info: {exc!r}")


def check_bitsandbytes() -> None:
    """bitsandbytes is required for 4-bit QLoRA; WARN (not FAIL) if missing."""
    try:
        import bitsandbytes  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _warn(f"import bitsandbytes failed (needed for 4-bit QLoRA): {exc!r}")
        return
    version = getattr(bitsandbytes, "__version__", "unknown")
    _passed(f"bitsandbytes {version}")


def check_unsloth() -> None:
    """Unsloth is required for Track 2; WARN (not FAIL) if missing."""
    try:
        import unsloth  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        _warn(f"import unsloth failed (needed for Track 2 fine-tuning): {exc!r}")
        return
    version = getattr(unsloth, "__version__", "unknown")
    _passed(f"unsloth {version}")


def main() -> int:
    """Run all checks and return the process exit code."""
    print("=" * 60)
    print(" mtlab environment check")
    print("=" * 60)

    check_python()
    torch = check_torch()
    if torch is not None:
        check_cuda(torch)
    else:
        _warn("skipping CUDA checks (torch unavailable)")
    check_bitsandbytes()
    check_unsloth()

    print("=" * 60)
    if _hard_failed:
        print(f"{_RED}Result: FAIL{_RESET} -- one or more hard requirements failed (see above).")
        return 1
    print(f"{_GREEN}Result: OK{_RESET} -- hard requirements met (review any WARN lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
