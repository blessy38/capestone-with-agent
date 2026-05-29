"""LangGraph AgentState for Prodapt AI Operations Center."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    next: str
    user_query: str
    agent_context: str
    execution_trace: Annotated[list[dict], operator.add]
    final_response: str
