from niop_rag.evaluate import retrieval_rank, summarize
from niop_rag.models import Chunk, Retrieved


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
