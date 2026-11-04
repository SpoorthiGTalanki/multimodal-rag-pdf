"""
Image cache helper — saves/loads base64 image blobs to disk
so the RAG engine can pass them to Gemini without re-extracting PDFs.
"""

import os
from pathlib import Path

CACHE_DIR = os.path.join("chroma_db", "image_cache")


def save_image_cache(chunk_id: str, b64: str, cache_dir: str = CACHE_DIR):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{chunk_id}.b64")
    with open(path, "w") as f:
        f.write(b64)


def load_image_cache(chunk_id: str, cache_dir: str = CACHE_DIR) -> str | None:
    path = os.path.join(cache_dir, f"{chunk_id}.b64")
    if os.path.exists(path):
        with open(path, "r") as f:
            return f.read().strip()
    return None


def clear_image_cache(cache_dir: str = CACHE_DIR):
    for f in Path(cache_dir).glob("*.b64"):
        f.unlink()
