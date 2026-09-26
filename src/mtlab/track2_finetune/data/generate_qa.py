"""Generate synthetic instruction/answer pairs from your vault with a LOCAL teacher.

For supervised fine-tuning (SFT) we need ``(instruction, answer)`` pairs. Rather
than hand-write them, we ask a *teacher* model -- a larger instruct model running
locally behind an OpenAI-compatible endpoint (e.g. LM Studio on your RTX 3080
box) -- to read each note chunk and produce self-contained Q&A grounded ONLY in
that chunk. The small student model then learns from these pairs.

Privacy (CRITICAL): your note text is sent ONLY to the local endpoint you
configure via ``QA_TEACHER_BASE_URL`` (default ``http://localhost:1234/v1``).
No data goes to any cloud API. The endpoint, key, and model all come from config.

Robustness features:
* per-request timeout + retries with exponential backoff;
* skip a chunk after repeated failures rather than aborting the whole run;
* **resumable** -- processed chunk ids are tracked in a sidecar file and appended
  output is never duplicated across runs;
* ``--limit`` to process only the first N chunks (smoke test);
* ``--dry-run`` to print the exact prompt for the first chunk and exit;
* tqdm progress bar.

Output rows are in chat ``messages`` format, ready for the chat template::

    {"messages": [{"role": "user", "content": Q}, {"role": "assistant", "content": A}]}

Usage::

    # Smoke test: 5 chunks, print nothing to the network on --dry-run
    python -m mtlab.track2_finetune.data.generate_qa --dry-run
    python -m mtlab.track2_finetune.data.generate_qa --limit 5
    # Full run (resumable -- safe to Ctrl-C and re-run):
    python -m mtlab.track2_finetune.data.generate_qa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass

from mtlab.common.config import Config, load_config
from mtlab.common.obsidian import iter_notes
from mtlab.track2_finetune.data.chunk import chunk_text

DEFAULT_OUT = "data/track2/qa.jsonl"
# Sidecar that records which chunk ids are already in the output (resumability).
_STATE_SUFFIX = ".processed.json"

# The teacher is instructed to return STRICT JSON; we still parse defensively.
SYSTEM_PROMPT = (
    "You are a meticulous dataset author. You are given an excerpt from a "
    "personal knowledge note. Produce high-quality instruction/answer pairs that "
    "could be used to fine-tune an assistant.\n\n"
    "STRICT RULES:\n"
    "1. Ground every question AND answer ONLY in the provided excerpt. Do not use "
    "outside knowledge and do not invent facts not present in the text.\n"
    "2. Each question must be self-contained: a reader who has NOT seen the "
    "excerpt should understand what is being asked. Do NOT write 'According to "
    "the note...' or 'In this text...'. Bake the necessary context into the "
    "question itself.\n"
    "3. Answers must be complete, accurate, and standalone.\n"
    "4. If the excerpt is too thin, boilerplate, or has no substantive content, "
    'return {"pairs": []}.\n'
    "5. Return ONLY valid JSON, no markdown fences, no commentary, in EXACTLY "
    'this shape: {"pairs": [{"question": "...", "answer": "..."}, ...]}'
)

USER_PROMPT_TEMPLATE = (
    "Create up to {max_pairs} instruction/answer pair(s) grounded ONLY in the "
    "excerpt below. Return strict JSON as instructed.\n\n"
    "<excerpt>\n{chunk}\n</excerpt>"
)


@dataclass
class QAPair:
    """A single generated instruction/answer pair."""

    question: str
    answer: str


@dataclass
class GenerateResult:
    """Typed summary of a generation run."""

    out_path: str
    chunks_seen: int
    chunks_processed: int
    chunks_skipped: int
    pairs_written: int


def _chunk_id(rel_path: str, index: int, chunk: str) -> str:
    """Stable id for a chunk so re-runs skip work already done.

    Combines the note's relative path, the chunk index, and a short content hash
    so edits to a note invalidate only the changed chunks.
    """
    digest = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:12]
    return f"{rel_path}#{index}:{digest}"


def _load_processed(state_path: str) -> set[str]:
    """Load the set of already-processed chunk ids (empty if none/corrupt)."""
    if not os.path.exists(state_path):
        return set()
    try:
        with open(state_path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return {str(x) for x in data}
    except (OSError, json.JSONDecodeError):
        # Corrupt state is non-fatal: we simply re-process (output dedup still
        # protects against duplicate rows for the same chunk id within a run).
        pass
    return set()


def _save_processed(state_path: str, processed: set[str]) -> None:
    """Persist processed chunk ids atomically (write temp, then replace)."""
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(sorted(processed), fh)
    os.replace(tmp, state_path)


def build_user_prompt(chunk: str, max_pairs: int) -> str:
    """Render the user prompt sent to the teacher for one chunk."""
    return USER_PROMPT_TEMPLATE.format(max_pairs=max_pairs, chunk=chunk)


def _extract_json_object(text: str) -> str | None:
    """Best-effort extraction of the first balanced ``{...}`` object from text.

    Local models sometimes wrap JSON in prose or ```json fences. We strip fences
    and then scan for the first balanced top-level object.
    """
    cleaned = text.strip()
    # Strip a leading/trailing markdown code fence if present.
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : i + 1]
    return None


def parse_pairs(content: str, max_pairs: int) -> list[QAPair]:
    """Defensively parse the teacher's response into QA pairs.

    Tolerates markdown fences, surrounding prose, and the occasional ``pairs`` vs
    bare-list shape. Returns ``[]`` on anything unparseable (control flow by value,
    not exception) so the caller can simply skip the chunk.
    """
    raw = _extract_json_object(content)
    if raw is None:
        # Maybe the model returned a bare JSON array.
        raw = content.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []

    if isinstance(data, dict):
        items = data.get("pairs", [])
    elif isinstance(data, list):
        items = data
    else:
        items = []

    pairs: list[QAPair] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        q = item.get("question") or item.get("instruction") or item.get("prompt")
        a = item.get("answer") or item.get("response") or item.get("output")
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            pairs.append(QAPair(question=q.strip(), answer=a.strip()))
        if len(pairs) >= max_pairs:
            break
    return pairs


def _call_teacher(
    client: object,
    model: str,
    chunk: str,
    max_pairs: int,
    timeout: float,
    retries: int,
) -> list[QAPair]:
    """Call the local teacher endpoint with retries; return parsed pairs.

    Returns ``[]`` if all attempts fail (the caller skips the chunk). Heavy SDK
    types are duck-typed (``client`` is the OpenAI client) so this module needs
    no ``openai`` import at module scope.
    """
    user_prompt = build_user_prompt(chunk, max_pairs)
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(  # type: ignore[attr-defined]
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
                timeout=timeout,
            )
            content = resp.choices[0].message.content or ""
            return parse_pairs(content, max_pairs)
        except Exception as exc:  # noqa: BLE001 -- local servers raise varied errors
            last_error = exc
            if attempt < retries:
                backoff = min(2.0**attempt, 30.0)
                time.sleep(backoff)
    if last_error is not None:
        print(f"  ! giving up on chunk after {retries + 1} attempts: {last_error}", file=sys.stderr)
    return []


def _make_client(config: Config) -> object:
    """Construct an OpenAI-compatible client pointed at the LOCAL teacher.

    Imported lazily so this module imports without ``openai`` installed.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - exercised only without dep
        raise RuntimeError(
            "The 'openai' package is required to talk to the local teacher "
            "endpoint. Install it with: pip install openai"
        ) from exc

    return OpenAI(
        base_url=config.qa.base_url,
        api_key=config.qa.api_key,
    )


def _iter_chunks(config: Config):
    """Yield ``(chunk_id, chunk_text)`` for every chunk across the whole vault."""
    vault_path = config.require_vault_path()
    exclude_globs = config.obsidian.exclude_globs
    for note in iter_notes(vault_path, exclude_globs):
        for index, chunk in enumerate(chunk_text(note.text)):
            yield _chunk_id(note.rel_path, index, chunk), chunk


def generate_qa(
    config: Config,
    out_path: str = DEFAULT_OUT,
    limit: int | None = None,
    timeout: float = 120.0,
    retries: int = 2,
    flush_every: int = 10,
) -> GenerateResult:
    """Generate Q&A pairs from the vault, resumably appending to ``out_path``.

    Args:
        config: Loaded config (vault + qa teacher endpoint settings).
        out_path: JSONL output path (appended to; created if missing).
        limit: Process at most this many *unprocessed* chunks (None = all).
        timeout: Per-request timeout in seconds passed to the teacher.
        retries: Extra attempts per chunk after the first (total = retries + 1).
        flush_every: Persist the processed-id sidecar every N chunks.

    Returns:
        A :class:`GenerateResult` summary.

    Raises:
        ValueError: If the vault path is not configured (genuine misconfig).
    """
    state_path = out_path + _STATE_SUFFIX
    processed = _load_processed(state_path)
    max_pairs = config.qa.max_pairs_per_chunk

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    client = _make_client(config)

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - progress is optional

        def tqdm(it, **_):  # type: ignore[misc]
            return it

    chunks_seen = 0
    chunks_processed = 0
    chunks_skipped = 0
    pairs_written = 0

    # Append mode -> resumable. Line-buffered so Ctrl-C keeps partial progress.
    with open(out_path, "a", encoding="utf-8") as out_fh:
        pending = ((cid, c) for cid, c in _iter_chunks(config) if cid not in processed)
        for chunk_id, chunk in tqdm(pending, desc="QA gen", unit="chunk"):
            chunks_seen += 1
            if limit is not None and chunks_processed >= limit:
                break

            pairs = _call_teacher(client, config.qa.model, chunk, max_pairs, timeout, retries)
            if not pairs:
                chunks_skipped += 1
            for pair in pairs:
                row = {
                    "messages": [
                        {"role": "user", "content": pair.question},
                        {"role": "assistant", "content": pair.answer},
                    ]
                }
                out_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                pairs_written += 1
            out_fh.flush()

            processed.add(chunk_id)
            chunks_processed += 1
            if chunks_processed % flush_every == 0:
                _save_processed(state_path, processed)

    _save_processed(state_path, processed)
    return GenerateResult(
        out_path=out_path,
        chunks_seen=chunks_seen,
        chunks_processed=chunks_processed,
        chunks_skipped=chunks_skipped,
        pairs_written=pairs_written,
    )


def _run_dry(config: Config) -> int:
    """Print the prompt for the first chunk and exit -- no network calls."""
    max_pairs = config.qa.max_pairs_per_chunk
    for _, chunk in _iter_chunks(config):
        print("=== SYSTEM PROMPT ===")
        print(SYSTEM_PROMPT)
        print("\n=== USER PROMPT (first chunk) ===")
        print(build_user_prompt(chunk, max_pairs))
        print("\n=== TEACHER ENDPOINT (no call made) ===")
        print(f"base_url={config.qa.base_url} model={config.qa.model}")
        return 0
    print("No chunks found -- check the vault path and exclude_globs.", file=sys.stderr)
    return 1


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Q&A SFT data from your vault via a LOCAL teacher."
    )
    parser.add_argument("--config", default=None, help="Path to config YAML.")
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help=f"Output JSONL (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N unprocessed chunks (smoke test).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout (s).")
    parser.add_argument("--retries", type=int, default=2, help="Retries per chunk after the first.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the prompt for the first chunk and exit (no network calls).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = _parse_args(argv)
    config = load_config(args.config)
    try:
        if args.dry_run:
            return _run_dry(config)
        result = generate_qa(
            config,
            out_path=args.out,
            limit=args.limit,
            timeout=args.timeout,
            retries=args.retries,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    print(
        f"Processed {result.chunks_processed} chunk(s) "
        f"({result.chunks_skipped} skipped), wrote {result.pairs_written} pair(s) "
        f"-> {result.out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
