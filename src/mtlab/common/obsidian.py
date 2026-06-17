"""Obsidian vault parsing and Markdown cleaning.

Both Track 2 pipelines (continued pretraining on raw notes, and synthetic Q&A
SFT) consume the *cleaned* text of an Obsidian vault. This module turns a folder
of ``.md`` files into plain prose by stripping the syntactic noise that would
otherwise pollute training data: YAML frontmatter, wikilinks, Markdown links and
images, code-fence markers, heading hashes, and HTML comments.

No heavy dependencies: stdlib only, with an optional PyYAML import used purely as
a fallback when parsing frontmatter (we strip frontmatter with a regex regardless,
so the package works without PyYAML installed).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# --------------------------------------------------------------------------- #
# Compiled patterns (module-level so they compile once)
# --------------------------------------------------------------------------- #
# YAML frontmatter: a leading "---" line, content, then a closing "---" line.
_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.DOTALL)

# HTML comments: <!-- ... -->
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Images: ![alt](url)  -> dropped entirely (alt text is rarely useful prose).
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")

# Obsidian embeds: ![[file]] -> dropped entirely.
_EMBED_RE = re.compile(r"!\[\[[^\]]*\]\]")

# Wikilinks: [[target|alias]] or [[target]] -> keep alias (or target).
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")

# Markdown links: [text](url) -> keep text.
_MDLINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")

# Fenced code-block delimiters: ``` or ~~~ optionally followed by a language.
_CODE_FENCE_RE = re.compile(r"^[ \t]*(?:```|~~~)[^\n]*$", re.MULTILINE)

# ATX heading hashes at line start: "## Title" -> "Title".
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)

# 3+ consecutive blank lines -> exactly 2 (one blank line between paragraphs).
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def clean_markdown(md: str) -> str:
    """Convert raw Obsidian Markdown into plain prose suitable for training.

    The transformation, in order:

    1. Strip a leading YAML frontmatter block (``--- ... ---``).
    2. Remove HTML comments (``<!-- ... -->``).
    3. Drop images ``![alt](url)`` and Obsidian embeds ``![[file]]``.
    4. Unwrap wikilinks: ``[[target|alias]]`` -> ``alias``, ``[[target]]`` ->
       ``target``.
    5. Unwrap Markdown links: ``[text](url)`` -> ``text``.
    6. Remove fenced code-block *delimiter* lines (the code itself is kept,
       since notes often contain meaningful snippets, but the ``` markers go).
    7. Strip ATX heading hashes, keeping the heading text.
    8. Strip inline backticks.
    9. Collapse 3+ blank lines down to a single blank line, and trim edges.

    Note: Obsidian ``#tags`` are intentionally *kept* as-is. They read as
    ordinary words in prose and removing them risks mangling real ``#`` usage.

    Args:
        md: Raw Markdown text of a single note.

    Returns:
        Cleaned plain-text prose.
    """
    text = md

    # 1. Frontmatter (must run first, anchored to the very start of the doc).
    text = _FRONTMATTER_RE.sub("", text)

    # 2. HTML comments.
    text = _HTML_COMMENT_RE.sub("", text)

    # 3. Images and embeds (before links/wikilinks so the leading "!" is gone).
    text = _EMBED_RE.sub("", text)
    text = _IMAGE_RE.sub("", text)

    # 4. Wikilinks -> alias if present, else target.
    text = _WIKILINK_RE.sub(lambda m: (m.group(2) or m.group(1)).strip(), text)

    # 5. Markdown links -> link text.
    text = _MDLINK_RE.sub(lambda m: m.group(1), text)

    # 6. Code-fence delimiter lines.
    text = _CODE_FENCE_RE.sub("", text)

    # 7. Heading hashes.
    text = _HEADING_RE.sub("", text)

    # 8. Inline/backtick code markers (just the backticks).
    text = text.replace("`", "")

    # 9. Collapse runs of blank lines, then trim.
    text = _BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


@dataclass
class Note:
    """A single parsed Obsidian note.

    Attributes:
        path: Absolute path to the ``.md`` file.
        rel_path: Path relative to the vault root (POSIX-style separators).
        title: Note title (the file name without extension).
        raw: Original, unmodified Markdown.
        text: Cleaned plain-text prose (see :func:`clean_markdown`).
    """

    path: str
    rel_path: str
    title: str
    raw: str
    text: str


def _is_excluded(rel_path: str, exclude_globs: list[str]) -> bool:
    """Return True if ``rel_path`` matches any of the exclude glob patterns.

    Matching is done against the POSIX-style relative path and against every
    path component, so a pattern like ``.obsidian`` or ``templates/*`` excludes
    notes nested anywhere beneath that folder.
    """
    candidate = PurePosixPath(rel_path)
    for pattern in exclude_globs:
        if candidate.match(pattern):
            return True
        # Also match if any parent dir matches a bare-folder pattern.
        for parent in candidate.parents:
            if parent.match(pattern) or PurePosixPath(parent.name).match(pattern):
                return True
    return False


def iter_notes(
    vault_path: str,
    exclude_globs: list[str] | None = None,
) -> Iterator[Note]:
    """Recursively yield :class:`Note` objects for every ``*.md`` file in a vault.

    Args:
        vault_path: Root directory of the Obsidian vault.
        exclude_globs: Optional list of glob patterns (relative-path or
            bare-folder names) to skip, e.g. ``[".obsidian", "templates/*"]``.

    Yields:
        One :class:`Note` per non-excluded Markdown file, in sorted path order
        for determinism.

    Raises:
        ValueError: If ``vault_path`` does not exist or is not a directory.
    """
    root = Path(vault_path)
    if not root.is_dir():
        raise ValueError(
            f"Obsidian vault path does not exist or is not a directory: {vault_path!r}"
        )

    excludes = exclude_globs or []
    for md_file in sorted(root.rglob("*.md")):
        rel = md_file.relative_to(root).as_posix()
        if _is_excluded(rel, excludes):
            continue
        try:
            raw = md_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # Skip unreadable / non-UTF-8 files rather than aborting the walk.
            continue
        yield Note(
            path=str(md_file.resolve()),
            rel_path=rel,
            title=md_file.stem,
            raw=raw,
            text=clean_markdown(raw),
        )


def read_vault_text(
    vault_path: str,
    exclude_globs: list[str] | None = None,
    sep: str = "\n\n",
) -> str:
    """Concatenate the cleaned text of every note in a vault into one string.

    Args:
        vault_path: Root directory of the Obsidian vault.
        exclude_globs: Optional glob patterns to skip (see :func:`iter_notes`).
        sep: Separator inserted between notes. Defaults to a blank line.

    Returns:
        All cleaned note text joined with ``sep``. Empty notes are skipped so
        the separator does not produce runs of blank lines.
    """
    chunks = [note.text for note in iter_notes(vault_path, exclude_globs) if note.text]
    return sep.join(chunks)
