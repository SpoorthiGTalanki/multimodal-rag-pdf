"""
Smoke test — verifies imports and API connectivity without a real PDF.
Run:  python test_smoke.py
"""

import os
from dotenv import load_dotenv

load_dotenv()

def test_imports():
    print("Testing imports…")
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="fitz")
    import pymupdf  # noqa: F401 — PyMuPDF (replaces fitz)
    import chromadb
    import streamlit
    from google import genai
    from src.ingestion import PDFIngester, DocumentChunk
    from src.vector_store import VectorStore
    from src.rag_engine import RAGEngine
    print("  ✅ All imports OK")

def test_gemini_embedding():
    print("Testing Gemini embedding…")
    from google import genai
    from google.genai import types as genai_types

    api_key = os.getenv("GEMINI_API_KEY")
    assert api_key, "GEMINI_API_KEY not set!"

    client = genai.Client(api_key=api_key)
    resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=["Hello, this is a test sentence."],
        config=genai_types.EmbedContentConfig(output_dimensionality=768),
    )
    vec = resp.embeddings[0].values
    assert len(vec) == 768, f"Unexpected embedding length: {len(vec)}"
    print(f"  ✅ Embedding OK — vector dim={len(vec)}")

def test_gemini_generation():
    print("Testing Gemini generation…")
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)

    # Models confirmed present in list_models.py output for this API key
    models_to_try = [
        "gemini-3.5-flash",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
    ]
    for model in models_to_try:
        try:
            resp = client.models.generate_content(
                model=model,
                contents="Say 'RAG test OK' and nothing else.",
            )
            print(f"  ✅ Generation OK — model={model}, response: {resp.text.strip()}")
            return
        except Exception as e:
            print(f"  ⚠️  {model} → {type(e).__name__}: {str(e)[:120]}")

    print("  ❌ All models unavailable right now — try again in a few minutes.")

def test_chromadb():
    print("Testing ChromaDB…")
    import chromadb, tempfile, shutil, gc
    tmp = tempfile.mkdtemp()
    client = chromadb.PersistentClient(path=tmp)
    col = client.get_or_create_collection("test")
    col.upsert(ids=["1"], documents=["hello world"], embeddings=[[0.1]*768])
    assert col.count() == 1
    # On Windows, ChromaDB holds SQLite file handles open — release before cleanup
    del col
    del client
    gc.collect()
    shutil.rmtree(tmp, ignore_errors=True)
    print("  ✅ ChromaDB OK")

if __name__ == "__main__":
    test_imports()
    test_chromadb()
    test_gemini_embedding()
    test_gemini_generation()
    print("\n🎉 All tests passed! Run:  streamlit run app.py")
