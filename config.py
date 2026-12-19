"""Central configuration for DocuMate.

All values can be overridden with environment variables.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Local AI & embedding models
OLLAMA_MODEL = os.getenv("DOCUMATE_OLLAMA_MODEL", "gemma3:4b")
OLLAMA_HOST = os.getenv("DOCUMATE_OLLAMA_HOST", "http://localhost:11434")
OLLAMA_TIMEOUT = float(os.getenv("DOCUMATE_OLLAMA_TIMEOUT", "120"))
EMBED_MODEL = os.getenv("DOCUMATE_EMBED_MODEL", "all-MiniLM-L6-v2")

# Chunking & retrieval settings (used in later milestones)
CHUNK_SIZE = int(os.getenv("DOCUMATE_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("DOCUMATE_CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("DOCUMATE_TOP_K", "4"))
RAG_MAX_DISTANCE = float(os.getenv("DOCUMATE_RAG_MAX_DISTANCE", "0.75"))

# Upload & PDF validation limits
MAX_FILE_MB = int(os.getenv("DOCUMATE_MAX_FILE_MB", "20"))
MAX_PAGES = int(os.getenv("DOCUMATE_MAX_PAGES", "300"))
MIN_TOTAL_TEXT_CHARS = int(os.getenv("DOCUMATE_MIN_TEXT_CHARS", "20"))

# Local data storage (gitignored)
DATA_DIR = Path(os.getenv("DOCUMATE_DATA_DIR", str(BASE_DIR / "data")))
CHROMA_DIR = Path(os.getenv("DOCUMATE_CHROMA_DIR", str(DATA_DIR / "chroma")))
