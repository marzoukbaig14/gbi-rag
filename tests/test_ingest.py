import pytest
from pypdf import PdfWriter

from gbi_rag.ingest import chunk_pages, chunk_text, load_pdf


def test_chunk_sizes():
    text = "x" * 2000
    chunks = chunk_text(text, size=800, overlap=150)
    assert all(len(c) <= 800 for c in chunks)
    assert all(len(c) == 800 for c in chunks[:-1])
    assert len(chunks) == 3  # starts at 0, 650, 1300


def test_short_text_is_one_chunk():
    assert chunk_text("hello", size=800, overlap=150) == ["hello"]


def test_overlap_is_shared_between_consecutive_chunks():
    text = "".join(chr(ord("a") + i % 26) for i in range(3000))
    chunks = chunk_text(text, size=100, overlap=20)
    for a, b in zip(chunks, chunks[1:]):
        assert a[-20:] == b[:20]


def test_chunks_cover_all_text():
    text = "".join(str(i % 10) for i in range(1234))
    size, overlap = 100, 30
    chunks = chunk_text(text, size, overlap)
    rebuilt = chunks[0] + "".join(c[overlap:] for c in chunks[1:])
    assert rebuilt == text


@pytest.mark.parametrize("size,overlap", [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_invalid_size_or_overlap_raises(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", size=size, overlap=overlap)


def test_empty_input():
    assert chunk_text("", size=800, overlap=150) == []
    assert chunk_pages([]) == []


def test_chunk_pages_ids_unique_and_metadata_kept():
    pages = [
        {"source": "a.pdf", "page": 1, "text": "x" * 2000},
        {"source": "a.pdf", "page": 2, "text": "y" * 900},
        {"source": "b.pdf", "page": 1, "text": "z" * 50},
    ]
    chunks = chunk_pages(pages, size=800, overlap=150)
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "a.pdf-p1-c0"
    assert {"b.pdf-p1-c0", "a.pdf-p2-c1"} <= set(ids)
    for c in chunks:
        assert set(c) == {"id", "text", "source", "page"}
    assert all(c["source"] == "b.pdf" and c["page"] == 1 for c in chunks if c["id"].startswith("b.pdf"))


def test_load_pdf_skips_empty_pages(tmp_path):
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(path, "wb") as f:
        writer.write(f)
    assert load_pdf(path) == []
