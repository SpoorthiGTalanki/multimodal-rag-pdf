"""
Vector Store — ChromaDB + Gemini Embeddings

Stores document chunks and provides semantic search.
Uses Gemini's `gemini-embedding-001` model for embeddings.
"""

import logging
import os
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings
from google import genai
from google.genai import types as genai_types

from src.ingestion import DocumentChunk

logger = logging.getLogger(__name__)

# Gemini embedding model
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMENSIONS = 768  # default dimensionality for gemini-embedding-001
COLLECTION_NAME = "pdf_rag_store"


class VectorStore:
    """
    ChromaDB-backed vector store with Gemini embeddings.

    Workflow:
      1. add_chunks()   — embed each chunk's text and upsert into Chroma
      2. search()       — embed a query and retrieve top-k similar chunks
    """

    def __init__(self, persist_dir: str = "./chroma_db"):
        self._persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        # Persistent ChromaDB client
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        # Gemini client (key read from env inside the calling process)
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY not set in environment.")
        self._genai = genai.Client(api_key=api_key)

        logger.info("VectorStore ready — collection '%s', persist=%s", COLLECTION_NAME, persist_dir)

    # ------------------------------------------------------------------
    # Embedding helpers
    # ------------------------------------------------------------------

    def _embed_texts(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
        """
        Embed a batch of texts using Gemini embedding model.
        task_type: "RETRIEVAL_DOCUMENT" for indexing, "RETRIEVAL_QUERY" for queries.
        """
        response = self._genai.models.embed_content(
            model=EMBED_MODEL,
            contents=texts,
            config=genai_types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBED_DIMENSIONS,
            ),
        )
        # response.embeddings is a list of ContentEmbedding objects
        return [emb.values for emb in response.embeddings]

    def _embed_query(self, query: str) -> List[float]:
        response = self._genai.models.embed_content(
            model=EMBED_MODEL,
            contents=[query],
            config=genai_types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=EMBED_DIMENSIONS,
            ),
        )
        return response.embeddings[0].values

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[DocumentChunk], batch_size: int = 50) -> int:
        """
        Embed and upsert chunks into ChromaDB.
        Returns number of new chunks added (skips already-existing IDs).
        """
        # Filter out already-indexed chunks
        existing_ids = set(self._collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            logger.info("All chunks already indexed, nothing to add.")
            return 0

        added = 0
        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            ids = [c.chunk_id for c in batch]
            metadatas = [
                {
                    **c.metadata,
                    "content_type": c.content_type,
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    # Store image flag but NOT the full base64 (too large for Chroma metadata)
                    "has_image": c.image_b64 is not None,
                }
                for c in batch
            ]
            # Store the actual text as "document" in Chroma for reference
            embeddings = self._embed_texts(texts)
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            added += len(batch)
            logger.info("Indexed batch %d–%d / %d", i + 1, i + len(batch), len(new_chunks))

        return added

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search over all indexed chunks.
        Returns a list of dicts with keys: text, metadata, distance, id.
        """
        query_embedding = self._embed_query(query)

        where_clause = {}
        if source_filter:
            where_clause = {"source_file": {"$eq": source_filter}}

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
            where=where_clause if where_clause else None,
        )

        hits = []
        for doc, meta, dist, cid in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            results["ids"][0],
        ):
            hits.append({
                "id": cid,
                "text": doc,
                "metadata": meta,
                "distance": dist,
                "relevance_score": round(1 - dist, 4),  # cosine → similarity
            })

        return hits

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def count(self) -> int:
        return self._collection.count()

    def list_sources(self) -> List[str]:
        """Return unique source filenames currently indexed."""
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("source_file", "unknown") for m in all_meta})

    def delete_source(self, filename: str) -> int:
        """Remove all chunks belonging to a specific PDF."""
        ids_to_delete = self._collection.get(
            where={"source_file": {"$eq": filename}},
            include=[],
        )["ids"]
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def reset(self):
        """Wipe the entire collection (useful for testing)."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("VectorStore collection wiped and recreated.")
