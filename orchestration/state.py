"""LangGraph AgentState for Prodapt AI Operations Center."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


def add_traces(existing: list[dict], new: list[dict]) -> list[dict]:
    if existing is None:
        existing = []
    if new and new[0].get("worker") == "CLEAR":
        return []
    if not new:
        return existing
    return existing + new


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    next: str
    user_query: str
    agent_context: str
    execution_trace: Annotated[list[dict], add_traces]
    final_response: str
    pending_approval: bool
    credit_ref: str
    credit_amount: float
    credit_customer: str
    approval_action: str
