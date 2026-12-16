from niop_rag.chunking import chunk_pages, detect_section
from niop_rag.models import Page


def test_detect_section():
    assert detect_section("4.2 Transaction Data (STRAN)") == "4.2 Transaction Data (STRAN)"
    assert detect_section("the STRAN file") is None


def test_chunks_respect_size_and_overlap():
    text = "".join(chr(ord("a") + i % 26) for i in range(2000))
    chunks = chunk_pages([Page("ICD", 1, text)], size=800, overlap=150)
    assert all(len(c.text) <= 800 for c in chunks)
    for first, second in zip(chunks, chunks[1:]):
        assert first.text[-150:] == second.text[:150]


def test_chunks_never_cross_pages():
    pages = [Page("ICD", 1, "alpha " * 200), Page("ICD", 2, "beta " * 200)]
    for c in chunk_pages(pages, size=300, overlap=50):
        own = next(p for p in pages if p.page == c.page)
        assert c.text in own.text


def test_section_carried_forward():
    pages = [
        Page("ICD", 1, "5.1 Reconciliation (SRECON)\nThe hub returns posting results."),
        Page("ICD", 2, "Each record carries a disposition code."),
    ]
    page_two = [c for c in chunk_pages(pages, size=800, overlap=150) if c.page == 2]
    assert page_two and all(c.section == "5.1 Reconciliation (SRECON)" for c in page_two)


def test_blank_pages_produce_no_chunks():
    assert chunk_pages([Page("ICD", 1, "   \n")], size=800, overlap=150) == []


def test_chunk_ids_unique():
    pages = [Page("ICD", 1, "x" * 1500), Page("ICD", 2, "y" * 1500)]
    ids = [c.chunk_id for c in chunk_pages(pages, size=500, overlap=100)]
    assert len(ids) == len(set(ids))


def test_numbered_list_items_and_years_are_not_sections():
    assert detect_section("1. Omitting a tag from a Bulk TVL automatically makes the") is None
    assert detect_section("10. Rejected Amount $") is None
    assert detect_section("2018 Added XML Definitions and samples from ETCC.") is None
    assert detect_section("2.2 SFTP File Transfer Guidelines") == "2.2 SFTP File Transfer Guidelines"
    assert detect_section("1 Introduction") == "1 Introduction"
