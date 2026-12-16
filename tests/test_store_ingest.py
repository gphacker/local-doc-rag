import pytest

from docrag.config import load_settings
from docrag.ingest import ingest
from docrag.models import Chunk


def _chunks():
    return [
        Chunk("ICD:p1:0", "ICD", 1, "4.2 STRAN", "STRAN toll transaction record sent by the away agency"),
        Chunk("ICD:p2:0", "ICD", 2, "5.1 SRECON", "SRECON reconciliation results returned to the away agency"),
    ]


def test_replace_then_count(store, fake_llm):
    chunks = _chunks()
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    assert store.count() == 2


def test_query_ranks_matching_chunk_first(store, fake_llm):
    chunks = _chunks()
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    hits = store.query(fake_llm.embed(["reconciliation"])[0], k=2)
    assert hits[0].chunk.chunk_id == "ICD:p2:0"
    assert hits[0].chunk.section == "5.1 SRECON"
    assert 0 < hits[0].score <= 1
    assert hits[0].score >= hits[1].score


def test_replace_is_idempotent(store, fake_llm):
    chunks = _chunks()
    store.replace(chunks, fake_llm.embed([c.text for c in chunks]))
    store.replace(chunks[:1], fake_llm.embed([chunks[0].text]))
    assert store.count() == 1


def test_ingest_requires_pdfs(store, fake_llm):
    with pytest.raises(FileNotFoundError):
        ingest([], load_settings({}), fake_llm, store)


def _write_pdf(path, text):
    """Minimal one-page PDF with a text object (enough for pdfplumber)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(out)


def test_ingest_skips_unreadable_pdf(store, fake_llm, tmp_path):
    good, bad = tmp_path / "good.pdf", tmp_path / "bad.pdf"
    _write_pdf(good, "STRAN toll transaction record")
    bad.write_bytes(b"not a pdf")
    result = ingest([good, bad], load_settings({}), fake_llm, store)
    assert result.chunks >= 1
    assert [name for name, _ in result.skipped] == ["bad.pdf"]
    assert store.count() == result.chunks


def test_ingest_fails_when_no_text_extracted(store, fake_llm, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="No text could be extracted"):
        ingest([bad], load_settings({}), fake_llm, store)
