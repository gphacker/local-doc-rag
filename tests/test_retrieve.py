from niop_rag.config import load_settings
from niop_rag.models import Chunk, Retrieved
from niop_rag.retrieve import above_threshold, retrieve


def _hit(score: float, n: int = 0) -> Retrieved:
    return Retrieved(Chunk(f"ICD:p{n}:0", "ICD", n, None, f"text {n}"), score)


def test_above_threshold_filters():
    hits = [_hit(0.9, 1), _hit(0.5, 2), _hit(0.2, 3)]
    assert [h.score for h in above_threshold(hits, 0.45)] == [0.9, 0.5]


def test_retrieve_returns_top_k(store, fake_llm):
    chunks = [Chunk(f"ICD:p{i}:0", "ICD", i, None, f"toll record number {i} stran") for i in range(10)]
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    hits = retrieve("stran toll record", load_settings({"NIOP_TOP_K": "3"}), fake_llm, store)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
