# tiny_squad_rag

A minimal local RAG evaluation fixture built from the HuggingFace
[SQuAD](https://huggingface.co/datasets/rajpurkar/squad) validation split.
The dataset is streamed — no full download required.

## Contents

```
tiny_squad_rag/
  docs/               50 unique SQuAD context passages (.txt, UTF-8)
  eval_questions.json 10 QA pairs whose gold context is in docs/
  README.md           this file
```

## File formats

### docs/

Each file is named `{index}_{title_slug}_{sha1_prefix}.txt` and contains a
single raw SQuAD context paragraph.

### eval_questions.json

Array of objects:

| Field              | Type       | Description                                      |
|--------------------|------------|--------------------------------------------------|
| `id`               | `string`   | Stable identifier (`sq_000` … `sq_009`)          |
| `question`         | `string`   | SQuAD question                                   |
| `expected_answers` | `string[]` | One or more acceptable answer strings            |
| `gold_doc_id`      | `string`   | Stem of the matching file in `docs/`             |

## Regenerating

```bash
python3 -m venv .venv && .venv/bin/pip install datasets
.venv/bin/python scripts/build_tiny_squad_rag.py
```

The script is idempotent: existing files are not overwritten, and output is
deterministic (fixed streaming split order, SHA-1 dedup, first-seen wins).

## Dependencies

- `datasets` (HuggingFace) — streaming only, no full download
- Python 3.9+
