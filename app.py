"""DocuMate — AI-Powered Local Document Assistant (Streamlit UI)."""

import hashlib
import logging

import streamlit as st

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    MAX_FILE_MB,
    OLLAMA_MODEL,
    TOP_K,
)
from core.chunker import chunk_pages
from core.llm import LLMError, check_ollama
from core.pdf_loader import PDFError, extract_pages_from_upload
from core.rag import answer_question
from core.summarizer import summarize_chunks
from core.vector_store import VectorStore, load_embedding_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PREVIEW_CHAR_LIMIT = 1500


def _inject_styles() -> None:
    """Apply subtle spacing and card polish compatible with light/dark themes."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1120px;
        }
        .dm-hero {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            margin-bottom: 1rem;
        }
        .dm-hero h1 {
            margin: 0 0 0.25rem 0;
            font-size: 2rem;
        }
        .dm-hero p {
            margin: 0;
            opacity: 0.85;
            font-size: 1rem;
        }
        .dm-step {
            padding: 1rem;
            border-radius: 10px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            height: 100%;
        }
        .dm-step h4 {
            margin: 0 0 0.35rem 0;
        }
        .dm-step p {
            margin: 0;
            font-size: 0.9rem;
            opacity: 0.85;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading local embedding model...")
def get_vector_store() -> VectorStore:
    """Load the embedding model and persistent ChromaDB client once."""
    model = load_embedding_model(EMBED_MODEL)
    return VectorStore(persist_dir=CHROMA_DIR, model=model, model_name=EMBED_MODEL)


@st.cache_data(ttl=15, show_spinner=False)
def get_ollama_status() -> dict:
    """Cache the local Ollama health check briefly so UI interactions stay snappy."""
    return check_ollama()


def _reset_document_state() -> None:
    for key in (
        "doc_hash",
        "doc_name",
        "doc_size_kb",
        "doc_pages",
        "doc_chunks",
        "index_info",
        "doc_summary",
        "doc_summary_batches",
        "chat_history",
        "doc_error",
    ):
        st.session_state.pop(key, None)


def _format_sources(pages: list[int]) -> str:
    if not pages:
        return ""
    label = "Page" if len(pages) == 1 else "Pages"
    return f"**Sources:** {label} " + ", ".join(str(p) for p in pages)


def _format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _render_landing() -> None:
    """Clean empty state explaining the user journey before a PDF is uploaded."""
    st.markdown("### How DocuMate works")
    c1, c2, c3, c4 = st.columns(4)
    steps = [
        (c1, "1. Upload PDF", "Choose any text-based PDF in the sidebar (up to 20 MB)."),
        (c2, "2. Preview & Index", "DocuMate extracts text page by page and indexes it locally."),
        (c3, "3. Summarize", "Generate a concise map-reduce summary using local Gemma."),
        (c4, "4. Ask Questions", "Get grounded answers with exact page references via RAG."),
    ]
    for col, title, desc in steps:
        with col:
            st.markdown(
                f'<div class="dm-step"><h4>{title}</h4><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )

    st.info(
        "Upload a PDF from the **left sidebar** to get started. "
        "Everything runs locally on your computer with zero paid APIs."
    )


def _render_sidebar(ollama_status: dict) -> "st.runtime.uploaded_file_manager.UploadedFile | None":
    with st.sidebar:
        st.markdown("## 📄 DocuMate")
        st.caption("Local-first AI document assistant")
        st.divider()

        st.subheader("1. Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help=(
                f"Maximum size: {MAX_FILE_MB} MB. "
                "Scanned (image-only) and encrypted PDFs are not supported yet."
            ),
        )

        st.divider()
        st.subheader("2. Local AI Status")
        if ollama_status["ok"]:
            st.success(ollama_status["message"])
        else:
            st.warning(ollama_status["message"])

        if st.button("Refresh AI Status", use_container_width=True):
            get_ollama_status.clear()
            st.rerun()

        with st.expander("Configuration details"):
            st.caption(f"**LLM:** `{OLLAMA_MODEL}`")
            st.caption(f"**Embeddings:** `{EMBED_MODEL}`")
            st.caption(f"**Chunking:** {CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap")
            st.caption(f"**Top-K retrieval:** {TOP_K} chunks")

        st.divider()
        st.caption("Privacy: uploaded PDFs stay local and temp files are deleted after extraction.")

    return uploaded_file


def _process_upload(uploaded_file, file_bytes: bytes, file_hash: str) -> None:
    """Validate, extract, chunk, and index a newly uploaded PDF."""
    _reset_document_state()
    st.session_state["doc_hash"] = file_hash
    st.session_state["doc_name"] = uploaded_file.name
    st.session_state["doc_size_kb"] = _format_file_size(len(file_bytes))
    st.session_state["chat_history"] = []

    with st.spinner("Reading PDF, extracting pages, and building local search index..."):
        try:
            uploaded_file.seek(0)
            pages = extract_pages_from_upload(uploaded_file, uploaded_file.name)
            chunks = chunk_pages(
                pages,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )
            vector_store = get_vector_store()
            index_info = vector_store.index_chunks(
                file_hash=file_hash,
                doc_name=uploaded_file.name,
                chunks=chunks,
            )
            st.session_state["doc_pages"] = pages
            st.session_state["doc_chunks"] = chunks
            st.session_state["index_info"] = index_info
        except PDFError as exc:
            st.session_state["doc_error"] = str(exc)
        except Exception:
            logger.exception("Unexpected error while processing %s", uploaded_file.name)
            st.session_state["doc_error"] = (
                "An unexpected error occurred while processing and indexing this PDF."
            )


def _render_overview_tab(pages: list[dict], index_info: dict, doc_size: str) -> None:
    st.subheader("Document Overview & Preview")
    total_pages = len(pages)
    pages_with_text = sum(1 for p in pages if p["text"])
    status_label = "Reused existing index" if index_info.get("reused") else "Newly indexed"

    st.caption(
        f"File size: **{doc_size}** · "
        f"Readable pages: **{pages_with_text}/{total_pages}** · "
        f"Index status: **{status_label}**"
    )

    if pages_with_text < total_pages:
        st.warning(
            f"{total_pages - pages_with_text} page(s) had no extractable text "
            "(for example, blank pages or image-only pages)."
        )

    selected_page = st.selectbox(
        "Preview page",
        options=[p["page"] for p in pages],
        format_func=lambda num: f"Page {num}",
    )
    page_text = pages[selected_page - 1]["text"]

    if not page_text:
        st.info(f"Page {selected_page} contains no extractable text.")
        return

    show_full = st.checkbox("Show full page text", value=False)
    if show_full or len(page_text) <= PREVIEW_CHAR_LIMIT:
        st.text_area(
            f"Page {selected_page} text",
            value=page_text,
            height=360,
            disabled=True,
            label_visibility="collapsed",
        )
    else:
        st.text_area(
            f"Page {selected_page} preview (first {PREVIEW_CHAR_LIMIT:,} of {len(page_text):,} chars)",
            value=page_text[:PREVIEW_CHAR_LIMIT]
            + "\n\n... [truncated — check 'Show full page text' to view all]",
            height=360,
            disabled=True,
        )


def _render_summary_tab(chunks: list[dict], doc_name: str, ollama_status: dict) -> None:
    header_col, action_col = st.columns([3, 1])
    header_col.subheader("Document Summary")
    header_col.caption("Uses map-reduce summarization locally via Ollama/Gemma.")

    has_summary = bool(st.session_state.get("doc_summary"))
    button_label = "Regenerate Summary" if has_summary else "Generate Summary"
    generate_clicked = action_col.button(
        button_label,
        type="primary",
        use_container_width=True,
        disabled=not ollama_status["ok"],
    )

    if not ollama_status["ok"]:
        st.warning(ollama_status["message"])

    if generate_clicked:
        with st.spinner(
            f"Generating summary with `{OLLAMA_MODEL}`... "
            "This may take a moment depending on document length and hardware."
        ):
            try:
                result = summarize_chunks(chunks)
                st.session_state["doc_summary"] = result["summary"]
                st.session_state["doc_summary_batches"] = result["batches_processed"]
                st.success("Summary generated successfully.")
            except LLMError as exc:
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected error during summarization of %s", doc_name)
                st.error("An unexpected error occurred while generating the summary.")

    if st.session_state.get("doc_summary"):
        batches_used = st.session_state.get("doc_summary_batches", 1)
        st.caption(f"Model: `{OLLAMA_MODEL}` · Map-reduce batches: {batches_used}")
        with st.container(border=True):
            st.markdown(st.session_state["doc_summary"])
    else:
        st.info("Click **Generate Summary** to create a concise overview of this PDF.")


def _render_chat_tab(file_hash: str, doc_name: str, ollama_status: dict) -> None:
    header_col, clear_col = st.columns([4, 1])
    header_col.subheader("Ask Questions About This PDF")
    header_col.caption("Answers are grounded strictly in retrieved document context (RAG).")

    chat_history = st.session_state.setdefault("chat_history", [])
    if clear_col.button("Clear Chat", use_container_width=True, disabled=not chat_history):
        st.session_state["chat_history"] = []
        st.rerun()

    if not ollama_status["ok"]:
        st.warning(ollama_status["message"])

    if not chat_history:
        st.info(
            "Ask a question below to search the document. "
            "If the answer isn't in the PDF, DocuMate will tell you clearly instead of guessing."
        )

    for entry in chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry["role"] == "assistant":
                sources_line = _format_sources(entry.get("sources", []))
                if sources_line:
                    st.caption(sources_line)
                retrieved_chunks = entry.get("chunks", [])
                if entry.get("found") and retrieved_chunks:
                    with st.expander("View retrieved source context"):
                        for chunk in retrieved_chunks:
                            st.caption(
                                f"Page {chunk['page']} · Chunk `{chunk['id']}` · "
                                f"Cosine distance: {chunk['distance']:.4f}"
                            )
                            st.write(chunk["text"])

    with st.form("rag_question_form", clear_on_submit=True):
        input_col, btn_col = st.columns([5, 1])
        question = input_col.text_input(
            "Ask a question about this PDF",
            placeholder="e.g., What is the main goal of this document?",
            label_visibility="collapsed",
        )
        ask_clicked = btn_col.form_submit_button(
            "Ask",
            type="primary",
            use_container_width=True,
            disabled=not ollama_status["ok"],
        )

    if ask_clicked:
        cleaned = question.strip()
        if not cleaned:
            st.warning("Please enter a question before submitting.")
            return

        chat_history.append({"role": "user", "content": cleaned})
        with st.spinner(f"Searching document and generating answer with `{OLLAMA_MODEL}`..."):
            try:
                vector_store = get_vector_store()
                result = answer_question(
                    question=cleaned,
                    file_hash=file_hash,
                    vector_store=vector_store,
                    top_k=TOP_K,
                )
                chat_history.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                        "chunks": result["chunks"],
                        "found": result["found"],
                    }
                )
            except ValueError as exc:
                chat_history.pop()
                st.warning(str(exc))
                return
            except LLMError as exc:
                chat_history.pop()
                st.error(str(exc))
                return
            except Exception:
                chat_history.pop()
                logger.exception("Unexpected error during RAG Q&A for %s", doc_name)
                st.error("An unexpected error occurred while answering your question.")
                return
        st.rerun()


def _render_inspector_tab(file_hash: str, chunks: list[dict], index_info: dict, doc_name: str) -> None:
    st.subheader("Retrieval & Chunks Inspector")
    st.caption(
        f"ChromaDB collection: `{index_info.get('collection_name', 'N/A')}` — "
        "isolated per document hash so uploads never mix."
    )

    query_text = st.text_input(
        "Test semantic search (no LLM call)",
        placeholder="Enter keywords or a question to inspect matched chunks...",
    )

    if query_text.strip():
        with st.spinner("Querying ChromaDB..."):
            try:
                vector_store = get_vector_store()
                matches = vector_store.query(
                    file_hash=file_hash,
                    query_text=query_text,
                    top_k=TOP_K,
                )
            except Exception:
                logger.exception("Vector query failed for %s", doc_name)
                st.error("Could not query ChromaDB. Check the console logs.")
                matches = []

        if matches:
            for rank, match in enumerate(matches, start=1):
                with st.expander(
                    f"#{rank} · Page {match['page']} · `{match['id']}` · "
                    f"Distance: {match['distance']:.4f}",
                    expanded=(rank == 1),
                ):
                    st.write(match["text"])
        else:
            st.info("No matching chunks found.")

    st.divider()
    max_show = min(len(chunks), 20)
    preview_count = st.slider(
        "Preview stored chunks",
        min_value=1,
        max_value=max(1, max_show),
        value=min(5, max_show),
    )
    for chunk in chunks[:preview_count]:
        with st.expander(
            f"Chunk `{chunk['id']}` · Page {chunk['page']} · {len(chunk['text'])} chars"
        ):
            st.write(chunk["text"])


def main() -> None:
    st.set_page_config(
        page_title="DocuMate — AI Document Assistant",
        page_icon="📄",
        layout="wide",
    )
    _inject_styles()

    st.markdown(
        """
        <div class="dm-hero">
            <h1>📄 DocuMate</h1>
            <p>Upload a PDF to preview its content, generate summaries, and ask grounded questions with page citations — 100% local.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ollama_status = get_ollama_status()
    uploaded_file = _render_sidebar(ollama_status)

    if uploaded_file is None:
        _reset_document_state()
        _render_landing()
        return

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if st.session_state.get("doc_hash") != file_hash:
        _process_upload(uploaded_file, file_bytes, file_hash)

    if st.session_state.get("doc_error"):
        st.error(st.session_state["doc_error"])
        st.caption("Please check the file and upload a valid text-based PDF.")
        return

    pages = st.session_state.get("doc_pages", [])
    chunks = st.session_state.get("doc_chunks", [])
    index_info = st.session_state.get("index_info", {})
    doc_name = st.session_state.get("doc_name", uploaded_file.name)
    doc_size = st.session_state.get("doc_size_kb", _format_file_size(len(file_bytes)))

    total_pages = len(pages)
    total_chars = sum(len(p["text"]) for p in pages)
    status_badge = "Reused Index" if index_info.get("reused") else "Ready"

    st.success(f"Loaded **{doc_name}** ({total_pages} pages, {index_info.get('chunk_count', len(chunks))} chunks indexed).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Document", doc_name)
    m2.metric("Pages", total_pages)
    m3.metric("Chunks Indexed", index_info.get("chunk_count", len(chunks)))
    m4.metric("Characters", f"{total_chars:,}", delta=status_badge, delta_color="off")

    tab_overview, tab_summary, tab_chat, tab_inspector = st.tabs(
        ["Overview & Preview", "Summary", "Ask Questions", "Search & Chunks"]
    )

    with tab_overview:
        _render_overview_tab(pages, index_info, doc_size)

    with tab_summary:
        _render_summary_tab(chunks, doc_name, ollama_status)

    with tab_chat:
        _render_chat_tab(file_hash, doc_name, ollama_status)

    with tab_inspector:
        _render_inspector_tab(file_hash, chunks, index_info, doc_name)


if __name__ == "__main__":
    main()
