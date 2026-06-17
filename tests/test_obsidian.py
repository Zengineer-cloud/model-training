"""Tests for mtlab.common.obsidian.

Pure stdlib + pytest. No torch, no network, no real vault -- ``tmp_path`` is used
to build a fake vault on disk.
"""

from __future__ import annotations

from pathlib import Path

from mtlab.common.obsidian import (
    Note,
    clean_markdown,
    iter_notes,
    read_vault_text,
)


# --------------------------------------------------------------------------- #
# clean_markdown
# --------------------------------------------------------------------------- #
def test_clean_markdown_strips_frontmatter() -> None:
    md = "---\ntitle: My Note\ntags: [a, b]\n---\nHello world.\n"
    out = clean_markdown(md)
    assert "title:" not in out
    assert "---" not in out
    assert out == "Hello world."


def test_clean_markdown_unwraps_wikilinks() -> None:
    md = "See [[Some Page|the alias]] and also [[Other Page]]."
    out = clean_markdown(md)
    assert out == "See the alias and also Other Page."


def test_clean_markdown_unwraps_markdown_links() -> None:
    md = "Read [the docs](https://example.com/docs) please."
    out = clean_markdown(md)
    assert out == "Read the docs please."


def test_clean_markdown_drops_images() -> None:
    md = "Before ![alt text](image.png) after."
    out = clean_markdown(md)
    assert "image.png" not in out
    assert "alt text" not in out
    assert "Before" in out and "after." in out


def test_clean_markdown_strips_heading_hashes() -> None:
    md = "# Title\n\n## Subtitle\n\nBody text."
    out = clean_markdown(md)
    assert "#" not in out
    assert "Title" in out
    assert "Subtitle" in out


def test_clean_markdown_removes_code_fences_keeps_code() -> None:
    md = "Intro.\n\n```python\nx = 1\n```\n\nOutro."
    out = clean_markdown(md)
    assert "```" not in out
    assert "x = 1" in out


def test_clean_markdown_strips_html_comments() -> None:
    md = "Visible <!-- hidden note --> text."
    out = clean_markdown(md)
    assert "hidden" not in out
    assert "Visible" in out and "text." in out


def test_clean_markdown_collapses_blank_lines() -> None:
    md = "Para one.\n\n\n\n\nPara two."
    out = clean_markdown(md)
    # 3+ blank lines collapse to exactly one blank line (two newlines).
    assert "\n\n\n" not in out
    assert out == "Para one.\n\nPara two."


def test_clean_markdown_strips_inline_backticks() -> None:
    md = "Use the `foo()` function."
    out = clean_markdown(md)
    assert "`" not in out
    assert "foo()" in out


# --------------------------------------------------------------------------- #
# iter_notes / read_vault_text
# --------------------------------------------------------------------------- #
def _write(p: Path, content: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def test_iter_notes_walks_recursively(tmp_path: Path) -> None:
    _write(tmp_path / "a.md", "# A\n\nAlpha.")
    _write(tmp_path / "sub" / "b.md", "# B\n\nBravo.")
    _write(tmp_path / "notes.txt", "not markdown")  # ignored: not .md

    notes = list(iter_notes(str(tmp_path)))
    titles = sorted(n.title for n in notes)
    assert titles == ["a", "b"]
    assert all(isinstance(n, Note) for n in notes)


def test_iter_notes_sets_fields(tmp_path: Path) -> None:
    _write(tmp_path / "sub" / "deep.md", "---\nx: 1\n---\n# Heading\n\nText body.")
    (note,) = list(iter_notes(str(tmp_path)))
    assert note.title == "deep"
    assert note.rel_path == "sub/deep.md"
    assert note.raw.startswith("---")
    assert "---" not in note.text  # cleaned
    assert "Text body." in note.text


def test_iter_notes_respects_excludes(tmp_path: Path) -> None:
    _write(tmp_path / "keep.md", "keep me")
    _write(tmp_path / "templates" / "tpl.md", "skip me")
    _write(tmp_path / ".obsidian" / "cfg.md", "skip me too")

    notes = list(iter_notes(str(tmp_path), exclude_globs=["templates/*", ".obsidian/*"]))
    titles = [n.title for n in notes]
    assert titles == ["keep"]


def test_read_vault_text_concatenates(tmp_path: Path) -> None:
    # No headings here, so each note's cleaned text is exactly its body. This
    # keeps the equality assertion below precise about the separator.
    _write(tmp_path / "one.md", "First.")
    _write(tmp_path / "two.md", "Second.")
    text = read_vault_text(str(tmp_path), sep="\n\n")
    assert "First." in text
    assert "Second." in text
    # Notes are joined with the separator, in sorted path order (one, two).
    assert text == "First.\n\nSecond."


def test_read_vault_text_keeps_heading_text(tmp_path: Path) -> None:
    # Heading hashes are stripped but the heading *text* is retained as prose.
    _write(tmp_path / "n.md", "# One\n\nFirst.")
    text = read_vault_text(str(tmp_path))
    assert text == "One\n\nFirst."
