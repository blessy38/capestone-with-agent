"""
Semantic SQL over data/telecom_ops.db via ObjectIndex + SQLTableRetrieverQueryEngine.
Read-only analytics; does not use LlamaIndex agents.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import Settings, SQLDatabase, VectorStoreIndex
from llama_index.core.indices.struct_store.sql_query import (
    SQLTableRetrieverQueryEngine,
)
from llama_index.core.objects import ObjectIndex, SQLTableNodeMapping, SQLTableSchema
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

DB_PATH = PROJECT_ROOT / "data" / "telecom_ops.db"
OPENAI_API_KEY = (
    os.getenv("OPENAI_API_KEY", "").strip()
    or os.getenv("ΟΡΕΝΑΙ_API_KEY", "").strip()
)
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"

_query_engine: SQLTableRetrieverQueryEngine | None = None
_settings_done = False

TABLE_CONTEXTS: list[tuple[str, str]] = [
    (
        "network_outages",
        "Historical network outage records: region, tower_id, start/end time, "
        "severity (CRITICAL, HIGH, MEDIUM, LOW), affected_customers, root_cause, "
        "and linked incident_id. Use for outage trends, duration, and severity analytics.",
    ),
    (
        "network_towers",
        "Cell tower inventory: tower_id, region, city, technology (LTE/5G), "
        "operational status (OPERATIONAL, DEGRADED, OUTAGE, MAINTENANCE), "
        "capacity and last maintenance date.",
    ),
    (
        "tower_performance",
        "Per-tower performance metrics: avg_latency_ms, packet_loss_pct, "
        "throughput_mbps, signal_strength_dbm, and recorded_at timestamps. "
        "Use for latency, packet loss, and signal quality questions.",
    ),
    (
        "customer_subscriptions",
        "Customer plans: customer_id, account_type (Consumer, Business, Enterprise), "
        "plan_name, data_limit_gb, monthly_fee, contract_end, and region.",
    ),
    (
        "open_incidents",
        "Active NOC incidents: incident_id, tower_id, severity, status, "
        "description, eta_hours, opened_at. Use for open ticket counts and status.",
    ),
    (
        "billing_accounts",
        "Customer billing account balances and billing_cycle_day by customer_id.",
    ),
    (
        "billing_charges",
        "Line-item charges: description, amount, charge_date, billing_period, "
        "is_duplicate_flag for dispute investigations.",
    ),
    (
        "billing_credits",
        "Applied or pending credits (APPLIED, PENDING_APPROVAL) with amount and reason.",
    ),
    (
        "billing_disputes",
        "Billing dispute cases: dispute_reason, status (OPEN, RESOLVED, REJECTED), dates.",
    ),
]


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


def _get_query_engine() -> SQLTableRetrieverQueryEngine:
    global _query_engine
    if _query_engine is not None:
        return _query_engine

    _configure_settings()

    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}. Run: python scripts/init_db.py"
        )

    sql_database = SQLDatabase.from_uri(
        f"sqlite:///{DB_PATH.resolve().as_posix()}"
    )
    table_node_mapping = SQLTableNodeMapping(sql_database=sql_database)

    table_schemas = [
        SQLTableSchema(table_name=name, context_str=context)
        for name, context in TABLE_CONTEXTS
    ]

    obj_index = ObjectIndex.from_objects(
        table_schemas,
        object_mapping=table_node_mapping,
        index_cls=VectorStoreIndex,
    )

    _query_engine = SQLTableRetrieverQueryEngine(
        sql_database,
        obj_index.as_retriever(similarity_top_k=2),
    )
    return _query_engine


def answer_analytics_question(question: str) -> str:
    """Natural-language analytics question → answer from generated SQL."""
    engine = _get_query_engine()
    response = engine.query(question)
    return str(response).strip()

if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (type 'exit' to quit): ")

        if question.lower() == "exit":
            break

        try:
            answer = answer_analytics_question(question)

            print("\nAnswer:")
            print(answer)

        except Exception as e:
            print(f"\nError: {e}")