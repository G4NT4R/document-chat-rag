"""PDF loading with OCR fallback for scanned/image-only pages.

Text PDFs are extracted with ``pypdf``. Pages with too little extractable text are
rendered with ``pypdfium2`` and run through a local OCR engine
(``rapidocr-onnxruntime``) when those optional packages are installed.
"""

from __future__ import annotations

import logging
from pathlib import Path

from llama_index.core import Document

MIN_TEXT_CHARS = 40
OCR_DPI = 150

logger = logging.getLogger(__name__)


def ocr_available() -> bool:
    """True when the optional OCR dependencies are importable."""
    try:
        import pypdfium2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def needs_ocr(text: str, min_text_chars: int = MIN_TEXT_CHARS) -> bool:
    """True when a page has too little text to be useful without OCR."""
    return len("".join((text or "").split())) < min_text_chars


def _run_ocr(pdf_path: Path, page_indices: list[int], *, dpi: int, ocr_engine=None) -> dict[int, str]:
    import numpy as np
    import pypdfium2 as pdfium

    if ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr_engine = RapidOCR()

    texts: dict[int, str] = {}
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for index in page_indices:
            page = pdf[index]
            try:
                image = page.render(scale=dpi / 72).to_pil()
            finally:
                page.close()
            result, _ = ocr_engine(np.array(image.convert("RGB")))
            lines = [str(item[1]) for item in (result or []) if len(item) >= 2 and item[1]]
            texts[index] = "\n".join(lines)
    finally:
        pdf.close()
    return texts


def load_pdf_documents(
    pdf_path,
    file_name: str | None = None,
    *,
    min_text_chars: int = MIN_TEXT_CHARS,
    dpi: int = OCR_DPI,
    ocr_engine=None,
) -> list[Document]:
    """Load a PDF as one Document per page, OCR-ing pages with little extractable text.

    Args:
        pdf_path: Path to the PDF file.
        file_name: Display name stored in node metadata (defaults to the file name).
        min_text_chars: Pages with fewer non-whitespace characters are OCR candidates.
        dpi: Render resolution for OCR.
        ocr_engine: Optional callable returning ``(results, elapse)`` like RapidOCR (for tests).
    """
    from pypdf import PdfReader

    path = Path(pdf_path)
    name = file_name or path.name
    reader = PdfReader(str(path))

    pages_text: list[str] = []
    for page in reader.pages:
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        pages_text.append(text)

    sparse_pages = [i for i, text in enumerate(pages_text) if needs_ocr(text, min_text_chars)]
    if sparse_pages and (ocr_engine is not None or ocr_available()):
        try:
            ocr_texts = _run_ocr(path, sparse_pages, dpi=dpi, ocr_engine=ocr_engine)
        except Exception as exc:  # pragma: no cover - depends on optional OCR stack
            logger.warning("OCR failed for %s: %s", name, exc)
            ocr_texts = {}
        for index, ocr_text in ocr_texts.items():
            if len("".join(ocr_text.split())) > len("".join(pages_text[index].split())):
                pages_text[index] = ocr_text

    documents: list[Document] = []
    for index, text in enumerate(pages_text):
        if not text.strip():
            continue
        documents.append(
            Document(
                text=text,
                metadata={"file_name": name, "page_label": str(index + 1), "source": name},
            )
        )
    return documents
