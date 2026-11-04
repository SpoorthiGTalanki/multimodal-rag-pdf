"""
RAG Query Engine

Orchestrates:
1. Semantic retrieval from ChromaDB
2. Multimodal context assembly (text + table + image)
3. Response generation via Gemini 2.0 Flash
"""

import logging
import os
from typing import List, Dict, Any, Optional, Tuple

from google import genai
from google.genai import types as genai_types

from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

# LLM used for answer generation
# LLM models in preference order — using models confirmed available on this API key
# (from: python list_models.py)
GENERATION_MODELS = [
    "gemini-3.5-flash",       # stable, fast
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",       # newest but sometimes overloaded
    "gemini-flash-lite-latest",  # lightweight fallback
    "gemini-flash-latest",    # alias fallback
]
GENERATION_MODEL = GENERATION_MODELS[0]  # primary

SYSTEM_PROMPT = """You are an Intelligent PDF Assistant. You answer user questions
based strictly on the retrieved context from PDF documents.

Guidelines:
- Cite the source file and page number for every key fact.
- If a table is relevant, refer to it clearly.
- If an image was retrieved, describe what it shows as it relates to the question.
- If the context doesn't contain enough information, say so honestly.
- Keep answers clear, structured, and concise.
"""


class RAGEngine:
    """
    Retrieval-Augmented Generation engine backed by ChromaDB + Gemini.
    """

    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        self._store = vector_store
        self._top_k = top_k

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY not set in environment.")
        self._genai = genai.Client(api_key=api_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        source_filter: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Run a full RAG pass: retrieve → build context → generate answer.

        Returns:
            {
                "answer": str,
                "sources": [ { text, metadata, relevance_score }, ... ],
                "has_images": bool,
            }
        """
        # 1. Retrieve relevant chunks
        hits = self._store.search(question, top_k=self._top_k, source_filter=source_filter)
        if not hits:
            return {
                "answer": "I couldn't find any relevant information in the indexed documents.",
                "sources": [],
                "has_images": False,
            }

        # 2. Build multimodal contents for Gemini
        contents, has_images = self._build_contents(question, hits, chat_history or [])

        # 3. Generate answer — try models in order if one is overloaded
        answer = None
        for model in GENERATION_MODELS:
            try:
                response = self._genai.models.generate_content(
                    model=model,
                    contents=contents,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.2,
                        max_output_tokens=2048,
                    ),
                )
                answer = response.text or "No response generated."
                break
            except Exception as exc:
                logger.warning("Model %s failed (%s), trying next…", model, exc)

        if answer is None:
            answer = "⚠️ All generation models are currently unavailable. Please try again shortly."

        return {
            "answer": answer,
            "sources": hits,
            "has_images": has_images,
        }

    # ------------------------------------------------------------------
    # Context builder
    # ------------------------------------------------------------------

    def _build_contents(
        self,
        question: str,
        hits: List[Dict[str, Any]],
        chat_history: List[Dict[str, str]],
    ) -> Tuple[List[Any], bool]:
        """
        Build the `contents` list for Gemini generate_content.
        Interleaves text context with inline images for multimodal prompting.
        """
        parts = []
        has_images = False

        # --- Conversation history (last 6 turns) ---
        for turn in chat_history[-6:]:
            role = turn.get("role", "user")
            parts.append(
                genai_types.Content(
                    role=role,
                    parts=[genai_types.Part(text=turn["content"])],
                )
            )

        # --- Retrieved context ---
        context_header = "## Retrieved Context\n\n"
        context_parts = [genai_types.Part(text=context_header)]

        for i, hit in enumerate(hits, start=1):
            meta = hit["metadata"]
            src = meta.get("source_file", "unknown")
            page = meta.get("page_number", "?")
            ctype = meta.get("content_type", "text")
            score = hit.get("relevance_score", 0)

            label = f"### Source {i}: [{src} — page {page}] (relevance: {score:.2f}, type: {ctype})\n\n"
            context_parts.append(genai_types.Part(text=label + hit["text"] + "\n\n"))

            # Attach image if the chunk has one stored in the vector store metadata
            # (images are stored separately in the ingestion cache)
            if ctype == "image" and meta.get("has_image"):
                img_b64 = self._retrieve_image_b64(hit["id"])
                if img_b64:
                    context_parts.append(
                        genai_types.Part(
                            inline_data=genai_types.Blob(
                                mime_type="image/png",
                                data=img_b64,
                            )
                        )
                    )
                    has_images = True

        # Build the user turn: context + question
        user_parts = context_parts + [
            genai_types.Part(text=f"---\n\n## Question\n\n{question}")
        ]
        parts.append(genai_types.Content(role="user", parts=user_parts))

        return parts, has_images

    def _retrieve_image_b64(self, chunk_id: str) -> Optional[str]:
        """
        Retrieve base64 image bytes from the image cache on disk.
        Images are saved during ingestion to avoid re-extracting them.
        """
        cache_path = os.path.join("chroma_db", "image_cache", f"{chunk_id}.b64")
        if os.path.exists(cache_path):
            with open(cache_path, "r") as f:
                return f.read().strip()
        return None
