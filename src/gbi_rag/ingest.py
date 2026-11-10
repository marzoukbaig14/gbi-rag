"""Load source PDFs and split them into chunks with page metadata."""

from pathlib import Path

from pypdf import PdfReader

from gbi_rag import config


def load_pdf(path: str | Path) -> list[dict]:
    """Extract text from a PDF, one dict per non-empty page.

    Args:
        path: Path to the PDF file.

    Returns:
        A list of dicts, one per page that has text, each with keys:
            source (str): the PDF file name.
            page (int): 1-based page number.
            text (str): extracted page text, stripped.
    """
    path = Path(path)
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"source": path.name, "page": i, "text": text})
    return pages


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into fixed-size character chunks that overlap.

    Each chunk starts ``size - overlap`` characters after the previous one, so
    consecutive chunks share ``overlap`` characters. The last chunk may be shorter.

    Args:
        text: The text to split.
        size: Maximum characters per chunk. Must be positive.
        overlap: Characters shared between consecutive chunks. Must be >= 0 and < size.

    Returns:
        A list of chunk strings (empty if text is empty).

    Raises:
        ValueError: if size <= 0, overlap < 0, or overlap >= size.
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if overlap < 0 or overlap >= size:
        raise ValueError(f"overlap must be >= 0 and < size ({size}), got {overlap}")
    if not text:
        return []
    step = size - overlap
    chunks = []
    start = 0
    while True:
        chunks.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def chunk_pages(
    pages: list[dict],
    size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Chunk each page's text while keeping its source and page metadata.

    Chunks never span pages, so every chunk maps to exactly one page citation.

    Args:
        pages: Output of load_pdf (dicts with source, page, text).
        size: Characters per chunk.
        overlap: Characters shared between consecutive chunks.

    Returns:
        A flat list of dicts, one per chunk, each with keys:
            id (str): f"{source}-p{page}-c{n}", n counting from 0 within the page.
            text (str): chunk text.
            source (str): the PDF file name.
            page (int): 1-based page number.
    """
    chunks = []
    for p in pages:
        for n, text in enumerate(chunk_text(p["text"], size, overlap)):
            chunks.append(
                {
                    "id": f"{p['source']}-p{p['page']}-c{n}",
                    "text": text,
                    "source": p["source"],
                    "page": p["page"],
                }
            )
    return chunks


def load_all(raw_dir: str | Path = config.RAW_DIR) -> list[dict]:
    """Load every PDF in raw_dir (sorted by name) into one flat list of pages."""
    pages = []
    for pdf in sorted(Path(raw_dir).glob("*.pdf")):
        pages.extend(load_pdf(pdf))
    return pages


if __name__ == "__main__":
    pdfs = sorted(config.RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.RAW_DIR}. Add the GBI PDFs there first.")
    pages = load_all()
    chunks = chunk_pages(pages)
    print(f"PDFs:   {len(pdfs)}")
    print(f"Pages:  {len(pages)} (non-empty)")
    print(f"Chunks: {len(chunks)} (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    if chunks:
        sample = chunks[len(chunks) // 2]
        print(f"\nSample chunk {sample['id']}:\n{sample['text']}")
