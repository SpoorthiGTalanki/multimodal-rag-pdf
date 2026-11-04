<div align="center">

# 📄 Multimodal RAG PDF Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Gemini-2.0%20%2F%203.x-8E75C2.svg)](https://ai.google.dev/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange.svg)](https://www.trychroma.com/)
[![PyMuPDF](https://img.shields.io/badge/PDF_Engine-PyMuPDF-green.svg)](https://pymupdf.readthedocs.io/)

An intelligent **Retrieval-Augmented Generation (RAG)** chatbot that ingests and reasons over complex PDFs containing **text, structured tables, and embedded images**. Built with **PyMuPDF**, **ChromaDB**, and **Google Gemini** multimodal models, featuring page-level source citations and conversational memory.

[Features](#-key-features) • [Architecture](#-system-architecture) • [Getting Started](#-getting-started) • [Tech Stack](#-technical-stack) • [Project Structure](#-project-structure)

---

</div>

## 🌟 Key Features

- **📑 True Multimodal Ingestion**:
  - **Text**: Sliding-window chunking (~1600 chars, 200 overlap) to preserve context continuity.
  - **Tables**: Extracted via bounding-box structural detection and converted into clean GitHub-flavored Markdown.
  - **Images**: Raster and vector graphic extraction (via PDF XREFs) cached to disk with base64 serialization.
- **🔍 Asymmetric Semantic Search**:
  - Leverages Google's `gemini-embedding-001` (768-dimensional space) with dedicated task types (`RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for inference).
  - Stored in a persistent **ChromaDB** collection with HNSW cosine similarity indexing.
- **🤖 Multimodal Context Assembly & Reasoning**:
  - Dynamically synthesizes retrieved text snippets, Markdown tables, and decoded image blobs into Gemini's multi-part prompt.
  - Generates grounded answers with strict page-level source attribution (`Source File — Page X`).
- **🛡️ Resilience & Failover**:
  - Automatic model cascade fallback across Gemini family endpoints (`gemini-3.5-flash` → `gemini-3.6-flash` → `gemini-3.8-flash` → `gemini-flash-latest`) to withstand API rate spikes.
- **🎨 Interactive UI**:
  - Clean Streamlit dashboard with document management (upload, per-document filtering, deletion) and source attribution drawer.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion Pipeline"]
        A["📄 PDF Document Upload"] --> B["PyMuPDF Ingester"]
        B --> C1["📝 Text Extraction\n(Sliding Window)"]
        B --> C2["📊 Table Detection\n(Markdown Conversion)"]
        B --> C3["🖼️ Embedded Images\n(Base64 Cache)"]
        
        C1 --> D["Gemini Embedder\n(task: RETRIEVAL_DOCUMENT)"]
        C2 --> D
        C3 -.->|"Metadata flag"| D
        D --> E[("ChromaDB Vector Store\n(HNSW Cosine Index)")]
    end

    subgraph Query ["2. Semantic Query & Generation Pipeline"]
        F["🧑 User Question"] --> G["Gemini Embedder\n(task: RETRIEVAL_QUERY)"]
        G --> H["kNN Vector Search\n(Cosine Distance)"]
        E --> H
        H --> I["Top-K Retrieved Context\n(Text + Tables + Images)"]
        
        I --> J["Multimodal Prompt Assembler\n(Context + Chat History + Query)"]
        J --> K["Gemini Flash Multimodal LLM\n(System Prompt & Grounding)"]
        K --> L["💬 Response with Page Citations"]
    end
```

---

## 🛠️ Technical Stack

| Layer | Component | Details |
|---|---|---|
| **UI / Frontend** | Streamlit | Responsive reactive web interface with session state |
| **PDF Extraction** | PyMuPDF (`fitz`) | High-performance C-based text, table, and XREF raster parser |
| **Vector Database** | ChromaDB | Local persistent vector store with HNSW cosine space |
| **Embedding Model** | `gemini-embedding-001` | 768-dim embeddings with specialized asymmetric task types |
| **Generative LLM** | Gemini Multimodal Family | `gemini-3.5-flash` / `gemini-2.0-flash` with vision input |
| **Environment** | python-dotenv | Secure decoupled environment variable management |

---

## 📁 Project Structure

```
multimodal-rag-pdf/
├── .env.example              # Template for required environment variables
├── .gitignore                # Clean exclusions (ignores keys, DB, temp files)
├── README.md                 # Complete project documentation
├── requirements.txt          # Python dependencies
├── app.py                    # Streamlit web application & UI orchestrator
├── test_smoke.py             # Pipeline validation & API diagnostic script
├── list_models.py            # Utility script for inspecting available Gemini endpoints
└── src/
    ├── __init__.py           # Package entry point
    ├── ingestion.py          # PDF parsing (text, tables, raster images)
    ├── vector_store.py       # ChromaDB client & Gemini embedding integration
    ├── rag_engine.py         # Prompt assembly, multimodal context & LLM generation
    └── image_cache.py        # Local disk caching for base64 image blobs
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10 or higher
- A Google Gemini API key (Free tier available at [Google AI Studio](https://aistudio.google.com/app/apikey))

### 2. Clone the Repository
```bash
git clone https://github.com/SpoorthiGTalanki/multimodal-rag-pdf.git
cd multimodal-rag-pdf
```

### 3. Set Up Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure API Key
Create a `.env` file in the project root:
```bash
cp .env.example .env
```
Add your Gemini API key inside `.env`:
```env
GEMINI_API_KEY=AIzaSy...your_actual_key_here
```

### 6. Verify Installation
Run the diagnostic smoke test:
```bash
python test_smoke.py
```
*Expected output: All components (Imports, ChromaDB, Gemini Embedding, Gemini Generation) should report `✅ OK`.*

### 7. Launch the Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 💡 How It Works Under The Hood

1. **Document Ingestion**:
   - The user uploads one or more PDF files via the sidebar.
   - `PDFIngester` parses each page, identifying plain text blocks, detecting tables via `page.find_tables()`, and pulling embedded raster images via internal XREF numbers.
   - Text and Markdown tables are chunked using an MD5-hashed deduplication ID.
2. **Embedding & Storage**:
   - Chunks are batched and embedded using `gemini-embedding-001` with `task_type="RETRIEVAL_DOCUMENT"`.
   - Embeddings and metadata (source file, page number, content type) are stored in `./chroma_db`. Large image base64 strings are cached directly to disk in `./chroma_db/image_cache` to keep the database lightweight.
3. **Semantic Query & Grounding**:
   - When a question is submitted, it is embedded using `task_type="RETRIEVAL_QUERY"`.
   - ChromaDB returns the Top-K nearest neighbors based on cosine similarity.
   - `RAGEngine` constructs a multimodal request with the retrieved text, table Markdown, decoded image parts, and conversation history.
   - The LLM synthesizes a response strictly citing the sources and page numbers.

---

## 📄 License
This project is open-source under the MIT License.
