# DocuMate

An AI-powered, local-first document assistant built for a university hackathon. Upload a PDF to preview its content, generate summaries, and ask grounded questions with exact page citations — using **zero paid APIs**.

> **Local-only note:** This MVP runs locally because a publicly hosted app cannot automatically reach your local Ollama server at `http://localhost:11434`.

---

## Architecture

DocuMate is a single local Streamlit app calling plain, unit-testable Python modules under `core/`:

```text
Streamlit UI (app.py)
   ├── core/pdf_loader.py    → PyMuPDF (validation & per-page text extraction)
   ├── core/chunker.py       → Page-aware overlapping chunks (800 chars, 150 overlap)
   ├── core/vector_store.py  → Sentence Transformers (all-MiniLM-L6-v2) + ChromaDB (PersistentClient, cosine)
   ├── core/summarizer.py    → Map-reduce summary (batches ~3,000 chars, capped at 12)
   ├── core/rag.py           → Top-K retrieval, relevance cutoff (0.75), grounded prompt + page citations
   └── core/llm.py           → Local Ollama client (http://localhost:11434) + Gemma
```

### Module Responsibilities

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, sidebar upload & AI status, landing state, Overview / Summary / Ask Questions / Search & Chunks tabs, session state. |
| `config.py` | Centralized constants overridable via environment variables. |
| `core/pdf_loader.py` | Validates extension, `%PDF-` header, size (20 MB), page count (300), encryption, corruption, and blank/scanned PDFs. Extracts text per page and deletes temp files immediately. |
| `core/chunker.py` | Splits each page independently into overlapping chunks with natural boundary snapping. Preserves 1-based page numbers and unique IDs (`p{page}_c{index}`). |
| `core/vector_store.py` | Embeds chunks in batches with `all-MiniLM-L6-v2` and persists them in isolated ChromaDB collections named by SHA-256 file hash. Reuses existing collections on re-upload. |
| `core/llm.py` | Thin Ollama wrapper with `check_ollama()` (fast 2s timeout) and `generate()` with friendly error handling for stopped server, missing model, timeout, memory errors, and empty replies. |
| `core/summarizer.py` | Map-reduce summarizer with a single-call fast path for short documents. |
| `core/rag.py` | Retrieves top-`k` chunks, skips the LLM if best cosine distance exceeds `0.75`, builds `[Page N]`-labeled prompts, and returns answers with deduplicated page citations. |

---

## Implemented Features & Verification Status

### Tested & Verified
- **PDF upload, validation & per-page extraction** (9 unit tests + real `DocuMate_PRD.pdf`: 6 pages, 10,887 chars).
- **Page-aware chunking** (5 unit tests + real `DocuMate_PRD.pdf`: 19 chunks across pages 1–6).
- **Vector storage, document isolation & collection reuse** (5 unit tests with offline mock embedder + real `all-MiniLM-L6-v2` / ChromaDB indexing & retrieval on `DocuMate_PRD.pdf`).
- **Ollama connection & error handling** (7 mocked unit tests + live `check_ollama()` connecting to local `gemma3:4b`).
- **Map-reduce summarization** (4 mocked unit tests + live single-batch summary generated on `tests/sample.pdf` via local `gemma3:4b`).
- **RAG retrieval, grounding & page citations** (7 mocked unit tests + live ChromaDB retrieval check on `DocuMate_PRD.pdf` across 5 document questions `0.402–0.671` and 1 unrelated question `0.875` which cleanly skipped the LLM).
- **Streamlit UI startup & landing state** (verified via `AppTest` with zero exceptions; syntax checked via `py_compile`; dependencies checked via `pip check`).

### Known Limitations
- **CPU latency with `gemma3:4b`:** On CPU-only hardware, cold-loading `gemma3:4b` took ~75s for a short summary (`tests/sample.pdf`) and hit the 120s read timeout on a 4-chunk RAG prompt for `DocuMate_PRD.pdf`. Live multi-chunk RAG generation was therefore **not** completed with `gemma3:4b` in this session; using `gemma3:1b` (or raising `DOCUMATE_OLLAMA_TIMEOUT` / lowering `DOCUMATE_TOP_K`) is recommended for responsive demos.
- **Text-based PDFs only:** Scanned or image-only PDFs (OCR) are not supported.
- **One document at a time:** Multi-document chat and document comparison are out of scope for the MVP.
- **Local-only:** Public hosting cannot reach your local Ollama server without a separate inference host.
- **No user accounts / auth:** Session chat history resets on page reload or when uploading a new PDF.

---

## Installation & Run Instructions (Windows PowerShell)

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```
   *(macOS/Linux: `source venv/bin/activate`)*

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
   *(First install is large because `sentence-transformers` includes PyTorch. The `all-MiniLM-L6-v2` embedding model downloads once on first run, then works offline.)*

3. **Pull a local Gemma model in Ollama**
   Install Ollama from https://ollama.com if needed, then pull a model suited to your machine:
   ```powershell
   ollama pull gemma3:4b      # ~3.4 GB; comfortable with ~8 GB+ RAM / GPU
   # ollama pull gemma3:1b    # Recommended faster fallback on CPU-only / lower-RAM machines
   ```

4. **Verify Ollama responds**
   ```powershell
   ollama run gemma3:4b "Say hello"
   ```

5. **Run the automated tests** *(no Ollama needed)*
   ```powershell
   pytest -v
   ```

6. **Start DocuMate**
   ```powershell
   streamlit run app.py
   ```

### Optional Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DOCUMATE_OLLAMA_MODEL` | `gemma3:4b` | Local Ollama model tag (e.g., `gemma3:1b`) |
| `DOCUMATE_OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `DOCUMATE_OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |
| `DOCUMATE_TOP_K` | `4` | Number of chunks retrieved per question |
| `DOCUMATE_RAG_MAX_DISTANCE` | `0.75` | Cosine distance cutoff for grounded answers |
| `DOCUMATE_CHUNK_SIZE` | `800` | Characters per chunk |
| `DOCUMATE_CHUNK_OVERLAP` | `150` | Overlapping characters between chunks |
| `DOCUMATE_MAX_FILE_MB` | `20` | Max uploaded PDF size in MB |
| `DOCUMATE_MAX_PAGES` | `300` | Max PDF page count |

---

## Short Hackathon Demo Script (2–3 Minutes)

1. **Intro & Landing (20s):** Open DocuMate. Point out the 4-step workflow, green **Local AI Status**, and note that everything runs 100% locally with zero paid APIs.
2. **Upload & Preview (30s):** Upload `DocuMate_PRD.pdf`. Highlight the metrics (**6 pages, 19 chunks indexed**), page-by-page text preview, and mention that bad/scanned/encrypted PDFs are safely rejected.
3. **Summary (40s):** Open the **Summary** tab and click **Generate Summary** to show map-reduce summarization running on local Gemma.
4. **Grounded RAG Q&A (45s):** Open **Ask Questions** and ask:
   - *"Which vector database does DocuMate use?"*
   - Expand **View retrieved source context** and point out the exact **Sources: Pages ...** citation.
5. **Anti-Hallucination Refusal (25s):** Ask *"Who won the 2022 FIFA World Cup?"* Show that DocuMate refuses cleanly instead of inventing an answer (and skips calling the LLM completely).
6. **Optional Wrap-Up (20s):** Briefly show the **Search & Chunks** tab to demonstrate isolated per-document ChromaDB collections.

---

## Project Structure

```text
DocuMate/
├── app.py                  # Streamlit UI & user journey
├── config.py               # Environment-overridable settings
├── pytest.ini              # pytest configuration
├── requirements.txt        # Pinned direct dependencies
├── .gitignore              # Ignores venv/, data/, caches, .env
├── core/                   # Plain Python backend modules (no Streamlit)
│   ├── __init__.py
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── vector_store.py
│   ├── llm.py
│   ├── summarizer.py
│   └── rag.py
├── data/                   # Gitignored: local ChromaDB persistence
└── tests/                  # 37 pytest unit tests + sample.pdf
```
