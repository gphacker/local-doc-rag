import json

from docrag.evaluate import _write_results, retrieval_rank, summarize
from docrag.models import Chunk, Retrieved


def _hit(doc: str, page: int) -> Retrieved:
    return Retrieved(Chunk(f"{doc}:p{page}:0", doc, page, None, "t"), 0.7)


def test_retrieval_rank():
    hits = [_hit("ICD", 1), _hit("ICD", 2), _hit("ICD", 9), _hit("BR", 9)]
    assert retrieval_rank(hits, [{"doc": "ICD", "pages": [9, 10]}]) == 3
    assert retrieval_rank(hits, [{"doc": "BR", "pages": [1]}]) is None


def test_summarize_metrics():
    rows = [
        {"answerable": True, "rank": 1, "refused": False},
        {"answerable": True, "rank": 2, "refused": False},
        {"answerable": True, "rank": None, "refused": True},
        {"answerable": True, "rank": 4, "refused": False},
        {"answerable": False, "rank": None, "refused": True},
        {"answerable": False, "rank": None, "refused": False},
    ]
    m = summarize(rows, k=3)
    assert m["n_answerable"] == 4 and m["n_unanswerable"] == 2
    assert m["hit_rate_at_k"] == 0.5
    assert m["mrr"] == round((1 + 0.5 + 0 + 0.25) / 4, 3)
    assert m["correct_refusal_rate"] == 0.5
    assert m["false_refusal_rate"] == 0.25


def _run(engine=None, hit=0.84):
    run = {"date": "2026-12-16", "chunk_size": 800, "chunk_overlap": 150, "top_k": 5, "min_score": 0.45,
           "hit_rate_at_k": hit, "mrr": 0.5, "correct_refusal_rate": 1.0, "false_refusal_rate": 0.04,
           "chat_model": "llama3.2:3b", "embed_model": "nomic-embed-text", "n_answerable": 25, "n_unanswerable": 5}
    return run if engine is None else {**run, "engine": engine}


def test_results_table_shows_engine_and_treats_old_runs_as_classic(tmp_path):
    (tmp_path / "runs.jsonl").write_text(json.dumps(_run()) + "\n")

    _write_results(_run("langchain", hit=0.8), tmp_path)

    table = (tmp_path / "results.md").read_text()
    assert "| engine |" in table
    assert "| classic | 800 |" in table
    assert "| langchain | 800 |" in table


class _StubEngine:
    name = "langchain"

    def ask(self, question):
        from docrag.models import Answer
        return Answer("Not found in the provided documents.", True, "below_threshold", (), (), 1)


def test_each_engine_writes_its_own_answers_file(tmp_path):
    from docrag.config import load_settings
    from docrag.evaluate import run

    questions = tmp_path / "questions.yaml"
    questions.write_text("- {id: q1, question: 'Unrelated?', answerable: false, expected: []}\n")

    record = run(load_settings({}), _StubEngine(), questions, tmp_path)

    assert record["engine"] == "langchain"
    assert (tmp_path / "answers_langchain.csv").exists()
    assert not (tmp_path / "answers.csv").exists()
