"""
Intelligent PDF Assistant — Streamlit UI
=======================================
Run:  streamlit run app.py
"""

import os
import logging
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Load .env early so all modules can read GEMINI_API_KEY
load_dotenv()

from src.ingestion import PDFIngester
from src.image_cache import save_image_cache
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Intelligent PDF Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* Chat bubbles */
.user-bubble {
    background: #1e3a5f;
    border-radius: 16px 16px 4px 16px;
    padding: 12px 18px;
    margin: 6px 0;
    color: #e8f0fe;
    max-width: 80%;
    margin-left: auto;
    font-size: 15px;
}
.assistant-bubble {
    background: #1e2d1e;
    border-radius: 16px 16px 16px 4px;
    padding: 12px 18px;
    margin: 6px 0;
    color: #c8e6c9;
    max-width: 90%;
    font-size: 15px;
}
.source-card {
    background: #1a1a2e;
    border-left: 3px solid #4285f4;
    border-radius: 6px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 13px;
    color: #aac;
}
.badge-text   { background: #1565c0; color: white; border-radius: 4px; padding: 1px 7px; font-size: 11px; }
.badge-table  { background: #2e7d32; color: white; border-radius: 4px; padding: 1px 7px; font-size: 11px; }
.badge-image  { background: #6a1b9a; color: white; border-radius: 4px; padding: 1px 7px; font-size: 11px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "chat_history": [],       # list of {"role": ..., "content": ...}
        "vector_store": None,
        "rag_engine": None,
        "indexed_files": [],
        "active_filter": None,    # restrict search to one PDF
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to ChromaDB…")
def get_vector_store() -> VectorStore:
    return VectorStore(persist_dir="./chroma_db")

@st.cache_resource(show_spinner="Loading RAG engine…")
def get_rag_engine(_vs: VectorStore) -> RAGEngine:
    return RAGEngine(vector_store=_vs, top_k=5)

# ---------------------------------------------------------------------------
# PDF indexing helper
# ---------------------------------------------------------------------------
def index_pdf(uploaded_file) -> tuple[int, int]:
    """
    Save uploaded PDF to a temp file, extract chunks, embed, and store.
    Returns (total_chunks, new_chunks_added).
    """
    vs = get_vector_store()
    suffix = Path(uploaded_file.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    ingester = PDFIngester(tmp_path)
    # Patch filename to match the uploaded name (not the temp path)
    ingester.filename = uploaded_file.name

    chunks = ingester.extract()

    # Cache images to disk before passing to vector store
    for chunk in chunks:
        if chunk.image_b64:
            save_image_cache(chunk.chunk_id, chunk.image_b64)

    added = vs.add_chunks(chunks)
    os.unlink(tmp_path)
    return len(chunks), added

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    st.sidebar.image("https://www.gstatic.com/images/icons/material/product/2x/gemini_48dp.png", width=48)
    st.sidebar.title("📄 PDF Assistant")
    st.sidebar.caption("Powered by Gemini + ChromaDB")
    st.sidebar.divider()

    # --- Upload section ---
    st.sidebar.subheader("Upload PDFs")
    uploaded = st.sidebar.file_uploader(
        "Choose PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Text, tables, and images are all extracted automatically.",
    )

    if uploaded:
        for uf in uploaded:
            if uf.name not in st.session_state.indexed_files:
                with st.sidebar.status(f"Indexing {uf.name}…", expanded=True) as status:
                    try:
                        total, added = index_pdf(uf)
                        st.session_state.indexed_files.append(uf.name)
                        status.update(
                            label=f"✅ {uf.name} — {total} chunks ({added} new)",
                            state="complete",
                        )
                    except Exception as exc:
                        status.update(label=f"❌ {uf.name}: {exc}", state="error")

    # --- Indexed sources ---
    st.sidebar.divider()
    st.sidebar.subheader("Indexed Documents")
    vs = get_vector_store()
    sources = vs.list_sources()

    if not sources:
        st.sidebar.info("No documents indexed yet.")
    else:
        st.sidebar.write(f"**{vs.count()} total chunks** across **{len(sources)} file(s)**")
        filter_opts = ["All documents"] + sources
        chosen = st.sidebar.selectbox("🔍 Filter search to:", filter_opts)
        st.session_state.active_filter = None if chosen == "All documents" else chosen

        # Delete button
        if st.sidebar.button("🗑️ Remove selected document", disabled=(chosen == "All documents")):
            removed = vs.delete_source(chosen)
            st.sidebar.success(f"Removed {removed} chunks from '{chosen}'.")
            if chosen in st.session_state.indexed_files:
                st.session_state.indexed_files.remove(chosen)
            st.rerun()

    # --- Settings ---
    st.sidebar.divider()
    st.sidebar.subheader("Settings")
    top_k = st.sidebar.slider("Top-K retrieved chunks", 3, 10, 5)
    if hasattr(get_rag_engine(vs), '_top_k'):
        get_rag_engine(vs)._top_k = top_k

    if st.sidebar.button("🧹 Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()

    if st.sidebar.button("⚠️ Reset entire vector store", type="secondary"):
        vs.reset()
        st.session_state.indexed_files = []
        st.sidebar.warning("Vector store reset.")
        st.rerun()

# ---------------------------------------------------------------------------
# Source card renderer
# ---------------------------------------------------------------------------
def render_sources(sources: list):
    with st.expander(f"📎 {len(sources)} source chunk(s) retrieved", expanded=False):
        for i, hit in enumerate(sources, 1):
            meta = hit["metadata"]
            ctype = meta.get("content_type", "text")
            badge_class = f"badge-{ctype}"
            badge_label = ctype.upper()
            src = meta.get("source_file", "?")
            page = meta.get("page_number", "?")
            score = hit.get("relevance_score", 0)

            st.markdown(
                f'<div class="source-card">'
                f'<span class="{badge_class}">{badge_label}</span> &nbsp;'
                f'<strong>{src}</strong> — page {page} &nbsp;|&nbsp; '
                f'relevance: <strong>{score:.2f}</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )
            with st.container():
                st.code(hit["text"][:400] + ("…" if len(hit["text"]) > 400 else ""), language="")

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
def render_chat():
    st.title("🤖 Intelligent PDF Assistant")
    st.caption(
        "Ask anything about your uploaded PDFs. "
        "Supports text, tables, and images via Gemini multimodal reasoning."
    )

    vs = get_vector_store()

    if vs.count() == 0:
        st.info("👈 Upload one or more PDF files in the sidebar to get started.")
        return

    # Display conversation history
    for turn in st.session_state.chat_history:
        role = turn["role"]
        content = turn["content"]
        if role == "user":
            st.markdown(f'<div class="user-bubble">🧑 {content}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="assistant-bubble">🤖 {content}</div>', unsafe_allow_html=True)
            # Sources are stored separately
            if "sources" in turn:
                render_sources(turn["sources"])

    # Input
    user_input = st.chat_input("Ask a question about your documents…")
    if user_input:
        # Append user turn
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.markdown(f'<div class="user-bubble">🧑 {user_input}</div>', unsafe_allow_html=True)

        engine = get_rag_engine(vs)

        with st.spinner("Thinking…"):
            result = engine.query(
                question=user_input,
                source_filter=st.session_state.active_filter,
                chat_history=st.session_state.chat_history[:-1],  # exclude current user turn
            )

        answer = result["answer"]
        sources = result["sources"]

        # Store assistant turn (with sources)
        st.session_state.chat_history.append({
            "role": "model",
            "content": answer,
            "sources": sources,
        })

        st.markdown(f'<div class="assistant-bubble">🤖 {answer}</div>', unsafe_allow_html=True)
        render_sources(sources)
        st.rerun()

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    # Validate API key
    if not os.getenv("GEMINI_API_KEY"):
        st.error(
            "⚠️ **GEMINI_API_KEY not found.** "
            "Please add it to your `.env` file and restart the app."
        )
        st.stop()

    render_sidebar()
    render_chat()

if __name__ == "__main__":
    main()
