"""Run the gold question set and report retrieval and refusal metrics."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import yaml

from niop_rag.config import Settings
from niop_rag.llm import LLM
from niop_rag.models import Retrieved
from niop_rag.pipeline import answer_question
from niop_rag.store import VectorStore

EVAL_DIR = Path("eval")


def retrieval_rank(hits: list[Retrieved], expected: list[dict]) -> int | None:
    """1-based rank of the first hit on an expected doc+page, or None."""
    wanted = {(e["doc"], page) for e in expected for page in e["pages"]}
    for rank, hit in enumerate(hits, start=1):
        if (hit.chunk.doc, hit.chunk.page) in wanted:
            return rank
    return None


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 3) if denominator else 0.0


def summarize(rows: list[dict], k: int) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    hits = [r for r in answerable if r["rank"] is not None and r["rank"] <= k]
    reciprocal = sum(1 / r["rank"] for r in answerable if r["rank"])
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "hit_rate_at_k": _rate(len(hits), len(answerable)),
        "mrr": round(reciprocal / len(answerable), 3) if answerable else 0.0,
        "correct_refusal_rate": _rate(sum(r["refused"] for r in unanswerable), len(unanswerable)),
        "false_refusal_rate": _rate(sum(r["refused"] for r in answerable), len(answerable)),
    }


def load_questions(path: Path) -> list[dict]:
    items = yaml.safe_load(path.read_text())
    for item in items:
        missing = {"id", "question", "answerable", "expected"} - set(item)
        if missing:
            raise ValueError(f"Question {item.get('id', '?')} is missing {sorted(missing)}")
        if item["answerable"] and not item["expected"]:
            raise ValueError(f"Answerable question {item['id']} needs expected doc/pages")
    return items


def _evaluate_one(item: dict, settings: Settings, llm: LLM, store: VectorStore) -> dict:
    answer = answer_question(item["question"], settings, llm, store)
    return {
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "rank": retrieval_rank(list(answer.retrieved), item["expected"]),
        "refused": answer.refused,
        "answer": answer.answer,
        "citations": "; ".join(f"[{c.n}] {c.doc} p.{c.page}" for c in answer.citations),
    }


def _write_answers(rows: list[dict], out_dir: Path) -> None:
    fields = ["id", "question", "answer", "citations", "refused", "label"]
    with (out_dir / "answers.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**r, "label": ""} for r in rows)


def _write_results(run: dict, out_dir: Path) -> None:
    log = out_dir / "runs.jsonl"
    with log.open("a") as fh:
        fh.write(json.dumps(run) + "\n")
    runs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    header = (
        "| date | chunk | overlap | top_k | min_score | hit@k | MRR | correct refusals | false refusals |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = [
        f"| {r['date']} | {r['chunk_size']} | {r['chunk_overlap']} | {r['top_k']} | {r['min_score']} "
        f"| {r['hit_rate_at_k']} | {r['mrr']} | {r['correct_refusal_rate']} | {r['false_refusal_rate']} |"
        for r in runs
    ]
    note = f"\nModels: chat `{runs[-1]['chat_model']}`, embeddings `{runs[-1]['embed_model']}`. "
    note += f"{runs[-1]['n_answerable']} answerable + {runs[-1]['n_unanswerable']} unanswerable questions.\n"
    (out_dir / "results.md").write_text("# Evaluation results\n\n" + header + "\n".join(lines) + "\n" + note)


def run(settings: Settings, llm: LLM, store: VectorStore, questions_path: Path, out_dir: Path) -> dict:
    rows = [_evaluate_one(item, settings, llm, store) for item in load_questions(questions_path)]
    metrics = summarize(rows, settings.top_k)
    record = {
        "date": date.today().isoformat(),
        "chat_model": settings.chat_model,
        "embed_model": settings.embed_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        **metrics,
    }
    _write_answers(rows, out_dir)
    _write_results(record, out_dir)
    return record


def main(settings: Settings, llm: LLM, store: VectorStore) -> None:
    record = run(settings, llm, store, EVAL_DIR / "questions.yaml", EVAL_DIR)
    print(json.dumps(record, indent=2))
    print(f"Wrote {EVAL_DIR}/results.md and {EVAL_DIR}/answers.csv (label answers by hand)")
