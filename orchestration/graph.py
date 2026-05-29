"""
LangGraph supervisor + workers for Prodapt AI Operations Center.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from llamaindex_rag.document_rag import answer_policy_question
from llamaindex_rag.sql_semantic_search import answer_analytics_question
from orchestration.adk_remote_client import (
    invoke_billing_resolution_async,
    invoke_network_diagnostics_async,
)
from orchestration.crew_nodes import run_customer_comms
from orchestration.state import AgentState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

OPENAI_API_KEY = (
    os.getenv("OPENAI_API_KEY", "").strip()
    or os.getenv("ΟΡΕΝΑΙ_API_KEY", "").strip()
)
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"

SPECIALIST_WORKERS = {
    "PolicyRAG",
    "NetworkAnalytics",
    "NetworkDiagnosticsADK",
    "BillingResolutionADK",
}

NODE_BY_WORKER = {
    "PolicyRAG": "policy_rag",
    "NetworkAnalytics": "network_analytics",
    "NetworkDiagnosticsADK": "network_diagnostics_adk",
    "BillingResolutionADK": "billing_resolution_adk",
    "CustomerCommsCrew": "customer_comms_crew",
}

MULTI_DOMAIN_PAIRS = (
    ("outage", "sla"),
    ("outage", "credit"),
    ("outage", "policy"),
    ("charged", "policy"),
    ("billing", "policy"),
)

_router = None
_graph = None


class RouteDecision(BaseModel):
    next: Literal[
        "PolicyRAG",
        "NetworkAnalytics",
        "NetworkDiagnosticsADK",
        "BillingResolutionADK",
        "CustomerCommsCrew",
        "FINISH",
    ] = Field(description="Next worker or FINISH")


def _get_router():
    global _router
    if _router is None:
        llm = ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=0,
            request_timeout=90,
        )
        _router = llm.with_structured_output(RouteDecision)
    return _router


def _workers_done(state: AgentState) -> set[str]:
    return {step.get("worker", "") for step in state.get("execution_trace", [])}


def _is_multi_domain_query(query: str) -> bool:
    q = query.lower()
    return any(a in q and b in q for a, b in MULTI_DOMAIN_PAIRS)


def _trace_entry(worker: str, output: str) -> dict:
    return {
        "execution_trace": [{"worker": worker, "output": output or ""}]
    }


def _append_context(state: AgentState, label: str, text: str) -> str:
    prior = state.get("agent_context", "")
    block = f"\n\n--- {label} ---\n{text}"
    return (prior + block).strip()


def supervisor_node(state: AgentState) -> dict:
    """Route next worker. Uses fast rules after specialists; LLM when needed."""
    done = _workers_done(state)

    if "CustomerCommsCrew" in done:
        return {"next": "FINISH"}

    if done & SPECIALIST_WORKERS and "CustomerCommsCrew" not in done:
        if _is_multi_domain_query(state["user_query"]) and len(done & SPECIALIST_WORKERS) < 2:
            pass  # fall through to LLM for second specialist
        else:
            return {"next": "CustomerCommsCrew"}

    router = _get_router()
    system = SystemMessage(
        content=(
            "You are the Prodapt AI Operations Center supervisor. "
            "Pick exactly ONE next worker.\n"
            "- PolicyRAG: policy, roaming, SLA rules, 5G FAQ, device upgrade\n"
            "- NetworkAnalytics: SQL analytics, outage trends, packet loss, counts\n"
            "- NetworkDiagnosticsADK: tower diagnostics, signal drops, tower IDs\n"
            "- BillingResolutionADK: billing disputes, duplicate charges, CUST- IDs\n"
            "- CustomerCommsCrew: only after a specialist has run\n"
            "- FINISH: only after CustomerCommsCrew\n\n"
            f"Workers already run: {sorted(done) or 'none'}\n"
            f"agent_context snippet: {state.get('agent_context', '')[:800]}"
        )
    )
    decision = router.invoke([system, HumanMessage(content=state["user_query"])])
    return {"next": decision.next}


def policy_rag_node(state: AgentState) -> dict:
    output = answer_policy_question(state["user_query"])
    return {
        "agent_context": _append_context(state, "PolicyRAG", output),
        **_trace_entry("PolicyRAG", output),
        "next": "supervisor",
    }


def network_analytics_node(state: AgentState) -> dict:
    output = answer_analytics_question(state["user_query"])
    return {
        "agent_context": _append_context(state, "NetworkAnalytics", output),
        **_trace_entry("NetworkAnalytics", output),
        "next": "supervisor",
    }


async def network_diagnostics_adk_node(state: AgentState) -> dict:
    output = await invoke_network_diagnostics_async(state["user_query"])
    return {
        "agent_context": _append_context(state, "NetworkDiagnosticsADK", output),
        **_trace_entry("NetworkDiagnosticsADK", output),
        "next": "supervisor",
    }


async def billing_resolution_adk_node(state: AgentState) -> dict:
    output = await invoke_billing_resolution_async(state["user_query"])
    return {
        "agent_context": _append_context(state, "BillingResolutionADK", output),
        **_trace_entry("BillingResolutionADK", output),
        "next": "supervisor",
    }


def customer_comms_crew_node(state: AgentState) -> dict:
    comms = run_customer_comms(state["user_query"], state.get("agent_context", ""))
    short_letter = comms["short_letter"]
    full_email = comms["full_email"]
    return {
        "agent_context": _append_context(state, "CustomerCommsCrew", short_letter),
        "final_response": full_email,
        **_trace_entry("CustomerCommsCrew", short_letter),
        "next": "supervisor",
    }


def route_from_supervisor(state: AgentState) -> str:
    nxt = state.get("next", "FINISH")
    if nxt == "FINISH":
        return END
    return NODE_BY_WORKER.get(nxt, "policy_rag")


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("policy_rag", policy_rag_node)
    graph.add_node("network_analytics", network_analytics_node)
    graph.add_node("network_diagnostics_adk", network_diagnostics_adk_node)
    graph.add_node("billing_resolution_adk", billing_resolution_adk_node)
    graph.add_node("customer_comms_crew", customer_comms_crew_node)

    graph.set_entry_point("supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "policy_rag": "policy_rag",
            "network_analytics": "network_analytics",
            "network_diagnostics_adk": "network_diagnostics_adk",
            "billing_resolution_adk": "billing_resolution_adk",
            "customer_comms_crew": "customer_comms_crew",
            END: END,
        },
    )
    for node in (
        "policy_rag",
        "network_analytics",
        "network_diagnostics_adk",
        "billing_resolution_adk",
        "customer_comms_crew",
    ):
        graph.add_edge(node, "supervisor")
    return graph.compile()


def warmup_orchestration() -> None:
    """Pre-load graph + embeddings once at Streamlit startup."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    from llamaindex_rag.document_rag import warmup_policy_rag

    warmup_policy_rag()


async def run_telecom_assistant_async(user_query: str) -> dict:
    global _graph
    if _graph is None:
        _graph = build_graph()

    result = await _graph.ainvoke(
        {
            "messages": [HumanMessage(content=user_query)],
            "user_query": user_query,
            "agent_context": "",
            "execution_trace": [],
            "final_response": "",
        }
    )
    return {
        "final_response": result.get("final_response", ""),
        "execution_trace": result.get("execution_trace", []),
        "agent_context": result.get("agent_context", ""),
    }


def run_telecom_assistant(user_query: str) -> dict:
    return asyncio.run(run_telecom_assistant_async(user_query))
