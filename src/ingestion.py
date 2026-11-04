"""
PDF Ingestion Pipeline
Handles extraction of text, tables, and images from PDFs.
Uses unstructured for semantic parsing and PyMuPDF for image rendering.
"""

import os
import io
import base64
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import pymupdf as fitz  # PyMuPDF (modern import)
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models (plain dataclasses to avoid heavy deps at import)
# ---------------------------------------------------------------------------

class DocumentChunk:
    """Represents a single extractable unit from a PDF."""

    def __init__(
        self,
        chunk_id: str,
        content_type: str,          # "text" | "table" | "image"
        text: str,                  # text content (description for images)
        page_number: int,
        source_file: str,
        metadata: Optional[Dict[str, Any]] = None,
        image_b64: Optional[str] = None,  # base64-encoded image bytes
    ):
        self.chunk_id = chunk_id
        self.content_type = content_type
        self.text = text
        self.page_number = page_number
        self.source_file = source_file
        self.metadata = metadata or {}
        self.image_b64 = image_b64

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "content_type": self.content_type,
            "text": self.text,
            "page_number": self.page_number,
            "source_file": self.source_file,
            "metadata": self.metadata,
            "image_b64": self.image_b64,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_id(source_file: str, page: int, index: int, suffix: str = "") -> str:
    raw = f"{source_file}::{page}::{index}::{suffix}"
    return hashlib.md5(raw.encode()).hexdigest()


def _image_to_b64(pil_img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Core extractor
# ---------------------------------------------------------------------------

class PDFIngester:
    """
    Extracts text chunks, tables (as markdown), and images from a PDF file.

    Strategy:
    1. Use PyMuPDF (fitz) to iterate over pages.
    2. Extract text blocks per page — split into ~400-token chunks.
    3. Detect tables via fitz.Page.find_tables() and convert to markdown.
    4. Extract embedded images and render large pages as screenshots when
       the page contains mostly graphical content.
    """

    # Minimum chars for a text block to be worth embedding
    MIN_TEXT_CHARS = 40
    # Max chars per text chunk (rough ~400 tokens)
    CHUNK_SIZE = 1600
    CHUNK_OVERLAP = 200
    # Minimum pixels for an embedded image to be meaningful
    MIN_IMAGE_SIZE = 50

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.filename = Path(pdf_path).name

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self) -> List[DocumentChunk]:
        """Return all chunks (text + tables + images) from the PDF."""
        chunks: List[DocumentChunk] = []
        try:
            doc = fitz.open(self.pdf_path)
        except Exception as exc:
            logger.error("Failed to open PDF %s: %s", self.pdf_path, exc)
            return chunks

        for page_num, page in enumerate(doc, start=1):
            chunks.extend(self._extract_text(page, page_num))
            chunks.extend(self._extract_tables(page, page_num))
            chunks.extend(self._extract_images(doc, page, page_num))

        doc.close()
        logger.info(
            "Ingested '%s': %d chunks (%d text, %d tables, %d images)",
            self.filename,
            len(chunks),
            sum(1 for c in chunks if c.content_type == "text"),
            sum(1 for c in chunks if c.content_type == "table"),
            sum(1 for c in chunks if c.content_type == "image"),
        )
        return chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_text(self, page: fitz.Page, page_num: int) -> List[DocumentChunk]:
        chunks = []
        raw_text: str = page.get_text("text")  # plain text
        if not raw_text.strip():
            return chunks

        # Simple sliding-window chunking
        for idx, chunk_text in enumerate(self._sliding_window(raw_text)):
            if len(chunk_text.strip()) < self.MIN_TEXT_CHARS:
                continue
            chunks.append(DocumentChunk(
                chunk_id=_make_id(self.filename, page_num, idx, "text"),
                content_type="text",
                text=chunk_text.strip(),
                page_number=page_num,
                source_file=self.filename,
                metadata={"page": page_num},
            ))
        return chunks

    def _extract_tables(self, page: fitz.Page, page_num: int) -> List[DocumentChunk]:
        chunks = []
        try:
            tables = page.find_tables()
        except Exception:
            return chunks

        for idx, table in enumerate(tables):
            try:
                df_data = table.extract()
                if not df_data:
                    continue
                md = self._table_to_markdown(df_data)
                if not md:
                    continue
                chunks.append(DocumentChunk(
                    chunk_id=_make_id(self.filename, page_num, idx, "table"),
                    content_type="table",
                    text=md,
                    page_number=page_num,
                    source_file=self.filename,
                    metadata={"page": page_num, "table_index": idx},
                ))
            except Exception as exc:
                logger.warning("Table extraction error on page %d: %s", page_num, exc)
        return chunks

    def _extract_images(
        self, doc: fitz.Document, page: fitz.Page, page_num: int
    ) -> List[DocumentChunk]:
        chunks = []
        images_info = page.get_images(full=True)

        for idx, img_info in enumerate(images_info):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                img_bytes = base_image["image"]
                pil_img = Image.open(io.BytesIO(img_bytes))

                w, h = pil_img.size
                if w < self.MIN_IMAGE_SIZE or h < self.MIN_IMAGE_SIZE:
                    continue

                # Convert to RGB so we can always save as PNG/JPEG
                if pil_img.mode not in ("RGB", "RGBA", "L"):
                    pil_img = pil_img.convert("RGB")

                b64 = _image_to_b64(pil_img)
                desc = f"[Image on page {page_num} of {self.filename} — {w}×{h}px]"

                chunks.append(DocumentChunk(
                    chunk_id=_make_id(self.filename, page_num, idx, "image"),
                    content_type="image",
                    text=desc,
                    page_number=page_num,
                    source_file=self.filename,
                    metadata={"page": page_num, "image_index": idx, "width": w, "height": h},
                    image_b64=b64,
                ))
            except Exception as exc:
                logger.warning("Image extraction error on page %d xref %d: %s", page_num, xref, exc)

        return chunks

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _sliding_window(self, text: str) -> List[str]:
        """Split text into overlapping chunks by character count."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.CHUNK_SIZE
            chunks.append(text[start:end])
            start += self.CHUNK_SIZE - self.CHUNK_OVERLAP
        return chunks

    @staticmethod
    def _table_to_markdown(table_data: List[List[Any]]) -> str:
        """Convert raw table rows to a GitHub-style markdown table."""
        if not table_data or not table_data[0]:
            return ""
        header = table_data[0]
        rows = table_data[1:]

        def cell(v):
            return str(v or "").replace("|", "\\|").replace("\n", " ").strip()

        md = "| " + " | ".join(cell(h) for h in header) + " |\n"
        md += "| " + " | ".join("---" for _ in header) + " |\n"
        for row in rows:
            # pad short rows
            padded = row + [""] * (len(header) - len(row))
            md += "| " + " | ".join(cell(c) for c in padded) + " |\n"
        return md
