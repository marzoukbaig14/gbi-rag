"""Load source PDFs and split them into chunks with page metadata."""

from pathlib import Path


def load_pdf(path: str | Path) -> list[dict]:
    """Extract text from a PDF, one dict per page.

    Args:
        path: Path to the PDF file.

    Returns:
        A list of dicts, one per page, each with keys:
            source (str): the PDF file name.
            page (int): 1-based page number.
            text (str): extracted page text.
    """
    raise NotImplementedError


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks.

    Args:
        text: The text to split.
        size: Maximum characters per chunk.
        overlap: Characters shared between consecutive chunks.

    Returns:
        A list of chunk strings.
    """
    raise NotImplementedError


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Chunk each page's text while keeping its source and page metadata.

    Args:
        pages: Output of load_pdf (dicts with source, page, text).

    Returns:
        A list of dicts, one per chunk, each with keys:
            id (str): unique, stable chunk id.
            text (str): chunk text.
            source (str): the PDF file name.
            page (int): 1-based page number.
    """
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: load every PDF in data/raw/, chunk the pages, and hand the chunks to index.py.
    pass
