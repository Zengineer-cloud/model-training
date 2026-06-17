# Data -- turning your Obsidian vault into training sets

This is the data story for Track 2: how your personal notes become training data,
what gets stripped, the two pipelines, and how to keep it all private.

## Privacy first

This is personal-knowledge fine-tuning, so privacy is the top constraint:

- **The vault is never committed.** `.gitignore` excludes the vault directory,
  `data/` (raw + processed), `datasets/`, every `*.jsonl` under `data/`,
  `checkpoints/`, `runs/`, `out/`, and all model artifacts (`*.bin`, `*.pt`,
  `*.gguf`, `*.safetensors`). **Only code ships.**
- **Notes are sent ONLY to the local endpoint you configure.** The synthetic Q&A
  generator talks to `QA_TEACHER_BASE_URL` (default `http://localhost:1234/v1`)
  -- an OpenAI-compatible server you run on your own hardware (e.g. LM Studio on
  the RTX 3080 box). No cloud API ever sees your notes. The API key
  (`QA_TEACHER_API_KEY`, default `lm-studio`) is ignored by local servers.
- **Set the vault path via env, not in code.** `OBSIDIAN_VAULT_PATH` lives in your
  uncommitted `.env`. If it's unset, the builders raise a clear error rather than
  guessing.

## Setting the vault path

Copy `.env.example` to `.env` and set the absolute path. On WSL2 the Windows vault
is under `/mnt/c/...`:

```bash
OBSIDIAN_VAULT_PATH=/mnt/c/Users/you/Obsidian/MyVault
```

You can exclude folders (templates, attachments, daily-note noise) via
`obsidian.exclude_globs` in `config/default.yaml`, e.g. `["**/Templates/**",
"**/.obsidian/**", "**/Attachments/**"]`.

## Cleaning: what `clean_markdown` strips

Every note is run through `mtlab.common.obsidian.clean_markdown` before chunking,
to remove Obsidian/Markdown syntax that would just be noise for the model:

- **YAML frontmatter** (the `---` block at the top) -- metadata, not prose.
- **`[[wikilinks]]`** -> kept as the link text only (drops the brackets and any
  `|alias` / `#heading` plumbing).
- **`[markdown](links)`** -> kept as the link text; the URL is dropped.
- **Images** (`![...](...)`, `![[embed.png]]`) -> removed entirely.
- **Code-fence markers** (the ```` ``` ```` lines) -> removed (code content stays).
- **Heading hashes** (`#`, `##`, ...) -> stripped, heading text kept.
- **HTML comments** (`<!-- ... -->`) -> removed.
- **Collapsed blank lines** -> runs of blank lines squeezed so paragraph
  detection during chunking is reliable.

The result is the `Note.text` field; `Note.raw` keeps the original if you need it.

## The two pipelines

Both start the same way -- walk the vault, clean each note, chunk it (paragraph
aware, ~2000 chars with ~200-char overlap so a fact split across a boundary still
appears whole somewhere) -- then diverge:

### 1. CPT corpus -- raw text (`build_cpt_dataset.py`)

Writes one JSONL row per chunk: `{"text": "<chunk>"}` to `data/track2/cpt.jsonl`.
No transformation beyond cleaning + chunking. The CPT trainer appends the EOS
token to each row at load time (we keep the JSONL clean and reusable). This is the
"learn my style and facts" dataset.

### 2. Synthetic Q&A -- SFT (`generate_qa.py`)

For each chunk, the local teacher model is asked to produce up to
`qa.max_pairs_per_chunk` self-contained instruction/answer pairs **grounded only
in that chunk**. Rows are written in chat format:

```json
{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]}
```

to `data/track2/qa.jsonl`. The generator is **resumable** (it tracks processed
chunk ids in `data/track2/qa.jsonl.processed.json` and appends without
duplicating), retries with backoff, skips chunks that keep failing, and supports
`--limit` (smoke test) and `--dry-run` (print the prompt, make no calls).

## How much data is enough?

- **SFT:** a few hundred to ~1000 good pairs is plenty to teach behavior over your
  material. Quality >> quantity -- review `qa.jsonl` and delete weak rows. If your
  vault is small, lower `max_pairs_per_chunk` to avoid the teacher padding with
  filler.
- **CPT:** more is fine; it's just raw text. Even a modest vault (a few hundred
  notes) gives a usable style signal. Don't over-train (1-2 epochs).

## Swapping in other corpora later

The pipeline only assumes "a folder of `.md` files" and "cleaned text per
document," so other personal corpora drop in with minimal work:

- **YouTube transcripts / scripts**: save each as a `.md` file in a folder and
  point `OBSIDIAN_VAULT_PATH` at it (or add a sibling builder that yields the same
  `{"text": ...}` rows). The chunker and Q&A generator work unchanged.
- **Path of Exile 2 build notes / guides**: same -- drop the text in as `.md`. The
  Q&A teacher will happily produce build-question pairs grounded in each guide.
- For non-Markdown sources, write a small adapter that produces the same
  `Note`-like cleaned text and feed it into `chunk_text`; the rest of the pipeline
  (CPT JSONL, Q&A generation, training) is corpus-agnostic.
