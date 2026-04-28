#!/usr/bin/env python3
"""
Build a tiny local RAG eval dataset from HuggingFace SQuAD using streaming.

Outputs:
  tiny_squad_rag/docs/  -- 50 unique SQuAD context .txt files
  tiny_squad_rag/eval_questions.csv -- 10 validation QA pairs referencing those docs
"""

import csv
import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parent.parent
DOCS_DIR = ROOT / "tiny_squad_rag" / "docs"
EVAL_PATH = ROOT / "tiny_squad_rag" / "eval_questions.csv"

NUM_DOCS = 50
NUM_QUESTIONS = 10
# Deterministic seed: iterate only over the validation split to avoid
# downloading train shards unnecessarily.
SPLIT = "validation"
DATASET_NAME = "rajpurkar/squad"


def slugify(text: str, max_len: int = 60) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text[:max_len]


def context_id(context: str) -> str:
    return hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]


def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("Install the 'datasets' package: pip install datasets")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {DATASET_NAME} / {SPLIT} ...")
    ds = load_dataset(DATASET_NAME, split=SPLIT, streaming=True, trust_remote_code=False)

    seen_contexts: dict[str, str] = {}   # context_id -> filename stem
    # question rows keyed by context_id so we pick one good question per doc
    question_pool: dict[str, dict] = {}

    docs_written = 0
    rows_scanned = 0

    for row in ds:
        rows_scanned += 1
        ctx: str = row["context"]
        cid = context_id(ctx)

        if cid not in seen_contexts:
            if docs_written >= NUM_DOCS:
                # We have enough docs; keep scanning only for question coverage.
                # Once we also have enough questions, stop.
                if len(question_pool) >= NUM_QUESTIONS:
                    break
                continue

            # Write new doc
            title_slug = slugify(row.get("title", "doc"))
            stem = f"{docs_written:03d}_{title_slug}_{cid}"
            doc_path = DOCS_DIR / f"{stem}.txt"
            if not doc_path.exists():
                doc_path.write_text(ctx, encoding="utf-8")
            seen_contexts[cid] = stem
            docs_written += 1

        # Collect one question per context (first valid answer wins)
        cid = context_id(ctx)
        if cid in seen_contexts and cid not in question_pool:
            answers = row.get("answers", {})
            answer_texts = answers.get("text", [])
            if answer_texts:
                question_pool[cid] = {
                    "question": row["question"],
                    "expected_answers": list(dict.fromkeys(answer_texts)),  # dedupe, order-stable
                    "doc_stem": seen_contexts[cid],
                }

        if docs_written >= NUM_DOCS and len(question_pool) >= NUM_QUESTIONS:
            break

    print(f"Scanned {rows_scanned} rows, wrote {docs_written} docs, "
          f"collected {len(question_pool)} questions.")

    if docs_written < NUM_DOCS:
        print(f"Warning: only {docs_written} unique contexts found (wanted {NUM_DOCS}).")

    # Build eval list -- take first NUM_QUESTIONS from question_pool (insertion-ordered)
    eval_rows = []
    for idx, (cid, qdata) in enumerate(question_pool.items()):
        if idx >= NUM_QUESTIONS:
            break
        eval_rows.append({
            "id": f"sq_{idx:03d}",
            "question": qdata["question"],
            # pipe-separated so the cell stays readable without nested quoting
            "expected_answers": "|".join(qdata["expected_answers"]),
            "gold_doc_id": qdata["doc_stem"],
        })

    with EVAL_PATH.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "question", "expected_answers", "gold_doc_id"])
        writer.writeheader()
        writer.writerows(eval_rows)
    print(f"Wrote {len(eval_rows)} eval questions → {EVAL_PATH.relative_to(ROOT)}")

    # Summary
    print("\n--- Summary ---")
    print(f"  docs:      {docs_written} files in {DOCS_DIR.relative_to(ROOT)}/")
    print(f"  questions: {len(eval_rows)} rows in {EVAL_PATH.relative_to(ROOT)}")
    print(f"  rows scanned from stream: {rows_scanned}")


if __name__ == "__main__":
    main()
