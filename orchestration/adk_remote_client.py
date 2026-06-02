"""
Remote ADK clients — RemoteA2aAgent + Runner for LangGraph nodes.
"""

from __future__ import annotations

import asyncio
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.auth.credential_service.in_memory_credential_service import (
    InMemoryCredentialService,
)
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.utils.context_utils import Aclosing
from google.genai import types

# ADK A2A experimental warnings are expected for this capstone — not app errors
warnings.filterwarnings("ignore", message=".*EXPERIMENTAL.*")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

NETWORK_CARD_URL = os.getenv(
    "NETWORK_DIAGNOSTICS_A2A_URL", "http://localhost:8001"
).rstrip("/") + "/.well-known/agent-card.json"
BILLING_CARD_URL = os.getenv(
    "BILLING_RESOLUTION_A2A_URL", "http://localhost:8002"
).rstrip("/") + "/.well-known/agent-card.json"

ADK_MODEL = os.getenv("ADK_MODEL", "gemini-2.5-flash")
REMOTE_TIMEOUT_SEC = float(os.getenv("ADK_REMOTE_TIMEOUT_SEC", "120"))


def _content_to_text(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    parts: list[str] = []
    for part in content.parts:
        if part.text:
            parts.append(part.text)
    return "\n".join(parts).strip()


async def _run_proxy_agent(agent_card_url: str, app_name: str, query: str) -> str:
    remote = RemoteA2aAgent(
        name=f"{app_name}_remote",
        agent_card=agent_card_url,
        timeout=REMOTE_TIMEOUT_SEC,
    )
    proxy = Agent(
        name=f"{app_name}_proxy",
        model=ADK_MODEL,
        instruction="You are a strict pass-through proxy. Your ONLY job is to pass the user's query to the remote sub-agent EXACTLY ONCE. When the sub-agent replies, you MUST output its exact reply to the user and IMMEDIATELY STOP. Under NO circumstances should you loop, summarize, or invoke the sub-agent a second time.",
        sub_agents=[remote],
    )

    runner = Runner(
        app_name=app_name,
        agent=proxy,
        artifact_service=InMemoryArtifactService(),
        session_service=InMemorySessionService(),
        memory_service=InMemoryMemoryService(),
        credential_service=InMemoryCredentialService(),
    )

    if "8001" in agent_card_url:
        start_cmd = "python adk-services/network_diagnostics/agent.py"
    else:
        start_cmd = "python adk-services/billing_resolution/agent.py"

    try:
        session = await runner.session_service.create_session(
            app_name=app_name,
            user_id="capstone_user",
        )
        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=query)],
        )
        last_text = ""
        async with Aclosing(
            runner.run_async(
                user_id=session.user_id,
                session_id=session.id,
                new_message=message,
            )
        ) as events:
            async for event in events:
                if event.content:
                    text = _content_to_text(event.content)
                    if text:
                        last_text = text
        return last_text or "Remote agent returned no text response."
    except asyncio.CancelledError:
        return (
            f"ADK call to {app_name} was cancelled (timed out or interrupted). "
            f"Ensure the service is running: {start_cmd}"
        )
    except Exception as exc:
        return (
            f"ADK service unavailable at {agent_card_url} ({exc}). "
            f"Start the service: {start_cmd}"
        )
    finally:
        await runner.close()


async def invoke_network_diagnostics_async(query: str) -> str:
    return await _run_proxy_agent(NETWORK_CARD_URL, "network_diagnostics", query)


async def invoke_billing_resolution_async(query: str) -> str:
    return await _run_proxy_agent(BILLING_CARD_URL, "billing_resolution", query)
