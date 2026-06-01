"""CrewAI customer communications — draft, short letter, full email."""

from __future__ import annotations

import os
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

OPENAI_API_KEY = (
    os.getenv("OPENAI_API_KEY", "").strip()
    or os.getenv("ΟΡΕΝΑΙ_API_KEY", "").strip()
)
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or os.getenv("MODEL") or "gpt-4o-mini"

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
os.environ["OPENAI_MODEL_NAME"] = OPENAI_MODEL
os.environ["CREWAI_TRACING_ENABLED"] = "false"

_llm = ChatOpenAI(
    model=OPENAI_MODEL,
    api_key=OPENAI_API_KEY,
    temperature=0.3,
    request_timeout=90,
)

_specialist = Agent(
    role="Customer Communications Specialist",
    goal="Draft clear, empathetic customer responses using specialist findings.",
    backstory="You write for Prodapt telecom support. Use only facts from agent_context.",
    llm=_llm,
    verbose=False,
)
_reviewer = Agent(
    role="Quality Reviewer",
    goal="Produce a short, polished customer letter.",
    backstory=(
        "You tighten responses for accuracy and tone. "
        "Keep the letter brief — 3 to 5 sentences only."
    ),
    llm=_llm,
    verbose=False,
)
_email_writer = Agent(
    role="Customer Email Writer",
    goal="Expand approved messaging into a complete professional email.",
    backstory=(
        "You format Prodapt customer emails with greeting, detailed body, "
        "bullet points when helpful, and a warm sign-off."
    ),
    llm=_llm,
    verbose=False,
)


def _task_text(task: Task) -> str:
    if task.output is None:
        return ""
    raw = getattr(task.output, "raw", None)
    return str(raw if raw is not None else task.output).strip()


def run_customer_comms(user_query: str, agent_context: str) -> dict[str, str]:
    """
    Sequential crew:
      1. Draft from specialist findings
      2. Short polished letter (trace)
      3. Full customer email (final_response)
    """
    draft_task = Task(
        description=(
            f"Customer inquiry:\n{user_query}\n\n"
            f"Specialist findings:\n{agent_context}\n\n"
            "Draft a customer response using only the facts above."
        ),
        expected_output="Draft customer response.",
        agent=_specialist,
    )
    review_task = Task(
        description=(
            "Review the draft for accuracy, empathy, and policy compliance. "
            "Return a SHORT polished letter only — 3 to 5 sentences maximum. "
            "No greeting line and no signature block."
        ),
        expected_output="Short polished letter, 3-5 sentences max.",
        agent=_reviewer,
        context=[draft_task],
    )
    email_task = Task(
        description=(
            f"Customer inquiry:\n{user_query}\n\n"
            "Using the short polished letter and specialist findings, write a "
            "COMPLETE customer email for Prodapt Support:\n"
            "- Start with Dear Valued Customer,\n"
            "- Explain the answer clearly with detail\n"
            "- Use bullet points where helpful\n"
            "- End with a warm closing and Prodapt Customer Support sign-off"
        ),
        expected_output="Complete professional customer email with greeting and sign-off.",
        agent=_email_writer,
        context=[draft_task, review_task],
    )

    crew = Crew(
        agents=[_specialist, _reviewer, _email_writer],
        tasks=[draft_task, review_task, email_task],
        process=Process.sequential,
        verbose=False,
    )
    crew.kickoff()

    short_letter = _task_text(review_task)
    full_email = _task_text(email_task) or short_letter

    return {
        "short_letter": short_letter,
        "full_email": full_email,
    }
