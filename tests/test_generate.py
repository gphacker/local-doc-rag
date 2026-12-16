from docrag.generate import NOT_FOUND, build_prompt, clean_answer, is_not_found, parse_citations, unique_sources
from docrag.models import Chunk, Retrieved


def _hits(n: int = 5) -> list[Retrieved]:
    return [
        Retrieved(Chunk(f"ICD:p{i}:0", "NIOP_ICD_v2.0", 10 + i, f"4.{i} Section", f"chunk text {i}"), 0.8)
        for i in range(1, n + 1)
    ]


def test_prompt_numbers_chunks_with_doc_and_page():
    system, user = build_prompt("What is a STRAN?", _hits(2), domain="the provided documents")
    assert NOT_FOUND in system
    assert "[1] (NIOP_ICD_v2.0, p.11, 4.1 Section)\nchunk text 1" in user
    assert "[2] (NIOP_ICD_v2.0, p.12, 4.2 Section)" in user
    assert user.rstrip().endswith("Question: What is a STRAN?")


def test_parse_citations_dedupes_and_orders():
    cites = parse_citations("a [2] b [1] c [2]", _hits())
    assert [c.n for c in cites] == [2, 1]
    assert cites[0].page == 12 and cites[0].doc == "NIOP_ICD_v2.0"


def test_parse_citations_drops_out_of_range():
    assert parse_citations("see [7] and [0]", _hits(5)) == ()


def test_is_not_found_variants():
    assert is_not_found("Not found in the provided documents.")
    assert is_not_found("  not found in the provided documents")
    assert not is_not_found("The STRAN is not found in the TVL.")


def test_prompt_uses_configured_domain():
    system, _ = build_prompt("q", _hits(1), domain="the NIOP toll specification")
    assert "You answer questions about the NIOP toll specification." in system


def test_not_found_text_is_generic():
    assert NOT_FOUND == "Not found in the provided documents."
    assert is_not_found("Not found in the provided documents.")


def test_prompt_forbids_copying_headers():
    system, _ = build_prompt("q", _hits(1), domain="the provided documents")
    assert "Do not copy the passage headers" in system


def test_clean_answer_strips_echoed_header_lines():
    raw = "[2] (NIOP_ICD_v2.0, p.33, 6.7 Data Records/Fields) [5]\n\nP means accepted [2]."
    assert clean_answer(raw) == "P means accepted [2]."
    assert clean_answer("P means accepted [2].") == "P means accepted [2]."


def test_unique_sources_keeps_first_citation_per_page():
    cites = parse_citations("a [1] b [2]", [_hits(5)[0], _hits(5)[0]])
    assert len(cites) == 2
    assert [c.n for c in unique_sources(cites)] == [1]
