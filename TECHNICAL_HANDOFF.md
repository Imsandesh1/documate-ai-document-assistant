# DocuMate MVP: Technical Handoff for Antigravity

Source of truth: `DocuMate_PRD_Final_v1_1.pdf`. Build a local-first MVP. No paid APIs. Do not assume public deployment can reach a local Ollama instance.

---

## 1. Architecture

A single local Streamlit app that calls plain Python modules. No separate backend, no API server, no database besides ChromaDB.

```
Streamlit UI (app.py)
   │
   ├─ pdf_loader ──► PyMuPDF (text per page)
   ├─ chunker ─────► page-aware chunks
   ├─ vector_store ► SentenceTransformers + ChromaDB
   ├─ rag ─────────► retrieve top-k ► build prompt
   └─ llm ─────────► Ollama (localhost:11434) ► Gemma
```

Design rules:
- UI code lives only in `app.py`. All logic lives in `core/` so it can be tested without Streamlit.
- One document at a time (multi-document is a future enhancement in the PRD).
- Load models once using `st.cache_resource`.

---

## 2. Folder Structure

```
documate/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore            # venv/, data/, __pycache__/, .env
├── core/
│   ├── __init__.py
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── vector_store.py
│   ├── llm.py
│   ├── rag.py
│   └── summarizer.py
├── data/                 # gitignored: chroma/ and temp uploads
└── tests/
    ├── test_chunker.py
    ├── test_pdf_loader.py
    ├── test_rag.py
    └── sample.pdf        # small text PDF for tests
```

---

## 3. File Responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Constants: `OLLAMA_MODEL`, `EMBED_MODEL`, `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`, `TOP_K=4`, `MAX_FILE_MB=20`, `MAX_PAGES=300`, `CHROMA_DIR`. Overridable by env vars. |
| `pdf_loader.py` | Validate file type and size. Return `[{page, text}]` via PyMuPDF. Raise clear custom errors for corrupted, empty, encrypted, or scanned (no text) PDFs. |
| `chunker.py` | Split each page's text into overlapping chunks. Return `[{id, text, page}]`. Never merge across pages, so page references stay accurate. |
| `vector_store.py` | Load the embedding model. Create a collection named by file hash. Add chunks with page metadata. `query(text, k)` returns chunks plus distances. Skip re-embedding if the collection already exists. |
| `llm.py` | Thin Ollama wrapper: `generate(messages)` and `check_ollama()` (is the server running, is the model pulled). Catches connection errors. |
| `rag.py` | `answer(question)`: retrieve, apply a relevance cutoff, build the prompt, call the LLM, return `{answer, sources: [pages]}`. If nothing is relevant, return the "not found in document" message without calling the LLM. |
| `summarizer.py` | `summarize()` and `key_points()` using map-reduce (see section 4). |
| `app.py` | Sidebar upload, status and error messages, Summary / Key Points / Chat tabs, spinners, session state. |

---

## 4. Document Processing and RAG Workflow

### Ingestion (on upload)
1. Validate the file (type, size, page count).
2. PyMuPDF extracts text per page. If total text is nearly empty, show "scanned PDFs not supported" (OCR is out of scope).
3. Chunk each page (800 characters, 150 overlap) with metadata `{page}`.
4. Embed chunks with `all-MiniLM-L6-v2` in batches.
5. Store in ChromaDB (`PersistentClient`, cosine distance).
6. Keep doc name, hash, and chunk count in `st.session_state`.

### Question answering
1. Embed the question and query ChromaDB for the top 4 chunks.
2. If the best distance is worse than a tuned threshold, reply "I couldn't find this in the document."
3. Otherwise build the prompt:
   - **System:** "Answer ONLY from the context below. If the answer isn't there, say so. Be concise."
   - **Context:** chunks, each labeled `[Page N]`.
   - **Question.**
4. Call Gemma via Ollama. Display the answer with a "Sources: pages 3, 7" line.

### Summary and key points (map-reduce)
A single query would miss whole-document context, so:
1. Group chunks into batches of about 3,000 characters.
2. Summarize each batch (map).
3. Summarize the batch summaries (reduce).
4. Cap at about 12 batches by sampling evenly across the document, so small hardware stays responsive.
5. Key points use the same flow with a "list the important points as bullets" prompt.

---

## 5. How the Technologies Connect

- **Streamlit** calls `core` functions and keeps results in `st.session_state`.
- **PyMuPDF** returns text per page, which goes to the chunker.
- **Sentence Transformers** turns chunk text into vectors. The same model embeds questions.
- **ChromaDB** stores vectors, text, and page numbers, and returns the nearest chunks.
- **Ollama** receives the final prompt over local HTTP and returns generated text.

---

## 6. Packages and Installation

```bash
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
pip install streamlit pymupdf sentence-transformers chromadb ollama pytest
pip freeze > requirements.txt
```

Note: `sentence-transformers` pulls in PyTorch, so the first install is large. The embedding model downloads once on first run, then works offline.

---

## 7. Ollama and Gemma

1. Install Ollama from https://ollama.com. It runs a local server at `http://localhost:11434`.
2. Pull a Gemma model sized for your RAM (check https://ollama.com/library/gemma3 for current tags):
   ```bash
   ollama pull gemma3:4b      # ~8 GB RAM is comfortable
   # ollama pull gemma3:1b    # fallback for weak hardware
   ```
3. Test it:
   ```bash
   ollama run gemma3:4b "Say hello"
   ```
4. In code, use the `ollama` Python package with the model name from `config.py`. Keep it configurable so changing model size needs no code change.
5. At startup, `check_ollama()` should show a friendly sidebar warning if the server is down or the model is missing, including the exact command to fix it.

**Deployment note:** this MVP is local-only. Public hosting cannot reach your Ollama instance, so treat deployment as a stretch goal, not part of the MVP.

---

## 8. Error Handling and Testing

### Must handle (friendly UI message, no crash)
- Non-PDF, oversized, corrupted, encrypted, or empty files
- Scanned PDFs with no extractable text
- Ollama not running, or model not pulled
- LLM timeout or empty response
- A question asked before any document is uploaded
- Re-upload of the same file (reuse the collection); upload of a different file (reset state)

### Other requirements
- Log the real exception to the console; show a short message in the UI.
- Add spinners for processing, summarizing, and answering.
- Privacy: save uploads to a temp file, delete it after extraction, keep `data/` gitignored.

### Tests (pytest, no Ollama needed)
- `chunker`: overlap works, page numbers preserved, empty text handled.
- `pdf_loader`: valid PDF, invalid file, empty PDF.
- `rag`: with the LLM mocked, the prompt contains the context, sources are returned, and the "not found" path skips the LLM.
- Manual demo test: 5 questions with known answers, plus 2 whose answers are not in the PDF.

---

## 9. Development Milestones

| # | Milestone | Done when |
|---|---|---|
| 1 | **Setup:** repo, venv, folders, Streamlit "hello", first commit | `streamlit run app.py` works |
| 2 | **Upload and extract:** validation, PyMuPDF, page count and text preview | Bad files give clear errors |
| 3 | **Chunk and embed:** chunker, embeddings, ChromaDB storage | A test query returns sensible chunks with page numbers |
| 4 | **Ollama connection:** `llm.py`, `check_ollama()`, sidebar status | Gemma replies from the app |
| 5 | **RAG Q&A:** retrieval, prompt, answer, sources, not-found handling | Answers are grounded with page references |
| 6 | **Chat UI:** chat history, spinners, error messages | Smooth multi-question flow |
| 7 | **Summary:** map-reduce summarizer in the Summary tab | Works on a 50+ page PDF |
| 8 | **Key points** (PRD "if time permits"): Key Points tab | Bulleted output |
| 9 | **Polish:** README, tests passing, mobile-width check, demo script | Demo runs end to end |

Commit after each milestone. Cut milestone 8 first if time runs short. Give Antigravity one milestone at a time.

---

## Implementation Checklist

- [ ] Create the repo with the folder structure above, `.gitignore`, and README
- [ ] Set up the venv, install packages, and freeze `requirements.txt`
- [ ] Write `config.py` with env-overridable constants
- [ ] `pdf_loader.py`: validation, per-page extraction, custom errors (scanned, encrypted, corrupted)
- [ ] `chunker.py`: page-aware chunks with overlap, plus unit tests
- [ ] `vector_store.py`: cached embedding model, collection per file hash, add and query with page metadata
- [ ] `llm.py`: Ollama wrapper, `check_ollama()`, timeout and error handling
- [ ] `rag.py`: retrieve, relevance cutoff, grounded prompt, answer plus sources, mocked-LLM tests
- [ ] `summarizer.py`: map-reduce summary with capped batches, plus key points
- [ ] `app.py`: sidebar upload and status, three tabs, session-state reset on new file, spinners
- [ ] Manually verify every failure case in section 8
- [ ] Run `pytest`, then the demo test on one real PDF
- [ ] Update the README with run steps (Ollama install, `ollama pull`, `streamlit run app.py`) and the local-only note
- [ ] Commit and push to GitHub
