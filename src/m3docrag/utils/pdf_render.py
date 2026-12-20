"""Render PDF pages to PIL images without system dependencies (pypdfium2).

Falls back to pdf2image (needs poppler) if pypdfium2 is not installed.
"""

from __future__ import annotations

import io
from typing import List, Union

from PIL import Image


def render_pdf_pages(pdf: Union[bytes, str], dpi: int = 144, max_pages: int | None = None) -> List[Image.Image]:
    data = pdf if isinstance(pdf, bytes) else open(pdf, "rb").read()
    try:
        import pypdfium2 as pdfium
    except ImportError:
        from pdf2image import convert_from_bytes

        pages = convert_from_bytes(data, dpi=dpi, last_page=max_pages)
        return [p.convert("RGB") for p in pages]

    doc = pdfium.PdfDocument(io.BytesIO(data))
    try:
        n = len(doc) if max_pages is None else min(len(doc), max_pages)
        return [doc[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(n)]
    finally:
        doc.close()


def render_image_file(data: bytes) -> List[Image.Image]:
    return [Image.open(io.BytesIO(data)).convert("RGB")]
