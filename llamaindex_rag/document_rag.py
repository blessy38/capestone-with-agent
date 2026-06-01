"""
Policy document RAG over data/documents/*.txt
Uses VectorStoreIndex + as_query_engine (not LlamaIndex agents).
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# override=True so a correct project .env wins over stale Windows/user env vars
load_dotenv(PROJECT_ROOT / ".env", override=True)

DOCUMENTS_PATH = PROJECT_ROOT / "data" / "documents"
VECTOR_INDEX_PATH = PROJECT_ROOT / "data" / "vector_index"
OPENAI_API_KEY = (
    os.getenv("OPENAI_API_KEY", "").strip()
    or os.getenv("ΟΡΕΝΑΙ_API_KEY", "").strip()  # legacy typo key name in some .env files
)
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"

_index: VectorStoreIndex | None = None
_query_engine = None
_settings_done = False


def _configure_settings() -> None:
    global _settings_done
    if _settings_done:
        return
    if not OPENAI_API_KEY:
        raise ValueError("OpenAI API key not found in .env")
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    Settings.llm = OpenAI(model=OPENAI_MODEL, api_key=OPENAI_API_KEY)
    _settings_done = True


def _get_index() -> VectorStoreIndex:
    global _index
    if _index is not None:
        return _index

    _configure_settings()

    if VECTOR_INDEX_PATH.exists() and any(VECTOR_INDEX_PATH.iterdir()):
        storage_context = StorageContext.from_defaults(
            persist_dir=str(VECTOR_INDEX_PATH)
        )
        _index = load_index_from_storage(storage_context)
        return _index

    if not DOCUMENTS_PATH.is_dir():
        raise FileNotFoundError(f"Policy documents not found: {DOCUMENTS_PATH}")

    documents = SimpleDirectoryReader(str(DOCUMENTS_PATH)).load_data()
    _index = VectorStoreIndex.from_documents(documents)
    VECTOR_INDEX_PATH.mkdir(parents=True, exist_ok=True)
    _index.storage_context.persist(persist_dir=str(VECTOR_INDEX_PATH))
    return _index


def warmup_policy_rag() -> None:
    """Load embeddings + vector index once (call from Streamlit startup)."""
    _get_index()


def answer_policy_question(question: str) -> str:
    """Natural-language policy/FAQ question → grounded answer string."""
    global _query_engine
    index = _get_index()
    if _query_engine is None:
        _query_engine = index.as_query_engine(similarity_top_k=3)
    response = _query_engine.query(question)
    return str(response).strip()

if __name__ == "__main__":
    warmup_policy_rag()

    question = "List all employee policy names and give 2 bullet points about each policy"

    answer = answer_policy_question(question)

    print("\nAnswer:")
    print(answer)