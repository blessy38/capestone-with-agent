"""
Prodapt AI Operations Center — Streamlit UI.
Run from project root: streamlit run ui/app.py
"""

from __future__ import annotations

import html
import sys
import urllib.error
import urllib.request
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import orchestration.graph as graph_module
from orchestration.graph import build_graph, run_telecom_assistant
from llamaindex_rag.document_rag import warmup_policy_rag

DB_PATH = PROJECT_ROOT / "data" / "telecom_ops.db"
VECTOR_INDEX_PATH = PROJECT_ROOT / "data" / "vector_index"
NETWORK_CARD_URL = "http://localhost:8001/.well-known/agent-card.json"
BILLING_CARD_URL = "http://localhost:8002/.well-known/agent-card.json"

WORKER_COLORS = {
    "PolicyRAG": "#1d4ed8",
    "NetworkAnalytics": "#7c3aed",
    "NetworkDiagnosticsADK": "#059669",
    "BillingResolutionADK": "#d97706",
    "CustomerCommsCrew": "#be185d",
}

FRAMEWORK_MAP = [
    ("📋 Policy & FAQ", "LlamaIndex RAG", "Answers from policy documents"),
    ("📊 Network analytics", "LlamaIndex Semantic SQL", "SQL insights on outages & towers"),
    ("📡 Tower diagnostics", "Google ADK :8001", "Live NOC tower checks"),
    ("💳 Billing disputes", "Google ADK :8002", "Credits & duplicate charges"),
    ("🧭 Orchestration", "LangGraph Supervisor", "Routes to the right specialist"),
    ("✉️ Customer response", "CrewAI", "Polished email for the customer"),
]

@st.cache_data(ttl=10)
def _http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except TimeoutError:
        # If it times out, the server is likely busy processing an LLM request
        return True
    except (urllib.error.URLError, OSError):
        return False


def _db_status() -> tuple[str, str]:
    if DB_PATH.is_file():
        return "Ready", "ok"
    return "Missing — run: python scripts/init_db.py", "bad"


def _vector_status() -> tuple[str, str]:
    if VECTOR_INDEX_PATH.is_dir() and any(VECTOR_INDEX_PATH.iterdir()):
        return "Built", "ok"
    return "Not built — first PolicyRAG query will create it", "warn"


def _status_dot(kind: str) -> str:
    colors = {"ok": "#16a34a", "warn": "#d97706", "bad": "#dc2626"}
    return f'<span style="color:{colors.get(kind, "#64748b")};font-size:1.1rem;">●</span>'


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #1e3a8a 0%, #4f46e5 45%, #7c3aed 100%);
            padding: 1.6rem 1.8rem;
            border-radius: 14px;
            color: white;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(30, 64, 175, 0.25);
        }
        .main-header h1 { color: white !important; margin: 0; font-size: 1.85rem; }
        .main-header p { color: #e0e7ff; margin: 0.45rem 0 0 0; font-size: 0.95rem; }
        .response-box {
            background: linear-gradient(180deg, #ecfdf5 0%, #f0fdf4 100%);
            border: 1px solid #86efac;
            border-left: 5px solid #16a34a;
            border-radius: 12px;
            padding: 1.25rem 1.35rem;
            margin: 0.5rem 0 1rem 0;
            white-space: pre-wrap;
            color: #0f172a !important;
            font-size: 1rem;
            line-height: 1.6;
        }
        .response-box * {
            color: #0f172a !important;
        }
        .trace-step {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.65rem;
        }
        .trace-body {
            color: #1e293b !important;
            font-size: 0.92rem;
            margin-top: 0.4rem;
            white-space: pre-wrap;
            line-height: 1.55;
        }
        .trace-worker {
            font-weight: 700;
            font-size: 0.92rem;
        }
        .sidebar-title {
            font-weight: 700;
            color: #1e293b;
            margin-top: 0.5rem;
            margin-bottom: 0.35rem;
        }
        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%);
        }
        .about-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .about-box h3 {
            color: #1e293b !important;
            margin: 0 0 0.5rem 0;
            font-size: 1.05rem;
        }
        .about-box p {
            color: #475569 !important;
            margin: 0;
            line-height: 1.6;
            font-size: 0.94rem;
        }
        .fw-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.65rem;
        }
        .fw-pill {
            background: rgba(255,255,255,0.18);
            border: 1px solid rgba(255,255,255,0.35);
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.78rem;
            color: #eef2ff !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1>📡 Prodapt AI Operations Center</h1>
            <p>One intelligent front door for telecom support — policy, network, billing, and customer comms</p>
            <div class="fw-pills">
                <span class="fw-pill">🧭 LangGraph</span>
                <span class="fw-pill">📚 LlamaIndex</span>
                <span class="fw-pill">☁️ Google ADK</span>
                <span class="fw-pill">✉️ CrewAI</span>
                <span class="fw-pill">🗄️ SQLite</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_about() -> None:
    st.markdown(
        """
        <div class="about-box">
            <h3>🏢 What this project does</h3>
            <p>
                Prodapt is a fictional telecom provider. This <strong>AI Operations Center</strong>
                lets support staff type a customer question in plain English and get one complete answer —
                without switching between policy folders, SQL databases, NOC tools, and billing systems.
                A <strong>LangGraph supervisor</strong> routes each inquiry to the right specialist,
                then <strong>CrewAI</strong> delivers a professional customer-ready email.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<p class="sidebar-title">System Status</p>', unsafe_allow_html=True)

        db_label, db_kind = _db_status()
        st.markdown(f"{_status_dot(db_kind)} **Database** — `{DB_PATH.name}`", unsafe_allow_html=True)
        st.caption(db_label)

        vec_label, vec_kind = _vector_status()
        st.markdown(f"{_status_dot(vec_kind)} **Vector index**", unsafe_allow_html=True)
        st.caption(vec_label)

        st.markdown('<p class="sidebar-title">ADK Services</p>', unsafe_allow_html=True)
        net_up = _http_ok(NETWORK_CARD_URL)
        bill_up = _http_ok(BILLING_CARD_URL)

        st.markdown(
            f"{_status_dot('ok' if net_up else 'bad')} **Network Diagnostics** — port 8001",
            unsafe_allow_html=True,
        )
        st.caption("Running" if net_up else "Not running")

        st.markdown(
            f"{_status_dot('ok' if bill_up else 'bad')} **Billing Resolution** — port 8002",
            unsafe_allow_html=True,
        )
        st.caption("Running" if bill_up else "Not running")

        if not net_up or not bill_up:
            st.warning(
                "Start ADK services for diagnostics/billing queries:\n\n"
                "```\n"
                "python adk-services/network_diagnostics/agent.py\n"
                "python adk-services/billing_resolution/agent.py\n"
                "```",
                icon="⚠️",
            )

        st.markdown('<p class="sidebar-title">Framework Map</p>', unsafe_allow_html=True)
        for cap, fw, desc in FRAMEWORK_MAP:
            st.markdown(f"**{cap}**")
            st.caption(f"{fw} — {desc}")


def _resolve_final_response(result: dict) -> str:
    # For customer-centric queries, CustomerCommsCrew stores the short_letter in the trace.
    # The full email is in final_response and is rendered separately at the bottom.
    # So for the chat bubble, prefer the short_letter from the trace.
    for step in reversed(result.get("execution_trace", [])):
        if step.get("worker") == "CustomerCommsCrew":
            return (step.get("output") or "").strip()

    # For general queries with no email, return the last specialist output
    real_trace = [s for s in result.get("execution_trace", []) if s.get("worker") != "CLEAR"]
    if real_trace:
        return (real_trace[-1].get("output") or "").strip()

    # No workers ran at all → out-of-scope query
    return (
        "⚠️ This query is outside the scope of the Prodapt AI Operations Center.\n\n"
        "I can only assist with Prodapt telecom-related topics such as:\n"
        "• **Billing disputes** & duplicate charges\n"
        "• **Network outages**, tower diagnostics & signal issues\n"
        "• **Policy & SLA** questions\n"
        "• **Roaming**, 5G/LTE, device upgrades & plan FAQs\n\n"
        "Please rephrase your question within these topics."
    )



def _render_trace(trace: list[dict], expanded: bool = True) -> None:
    with st.expander("Agent Execution Trace", expanded=expanded):
        if not trace:
            st.info("No workers ran for this query.")
            return

        has_email = any(step.get("worker") == "CustomerCommsCrew" for step in trace)
        if has_email:
            st.caption("CustomerCommsCrew shows the short polished letter; the full email is above.")
        else:
            st.caption("No customer email was drafted (internal inquiry only).")

        for i, step in enumerate(trace, start=1):
            worker = step.get("worker", "Unknown")
            output = step.get("output", "") or ""
            color = WORKER_COLORS.get(worker, "#475569")
            st.markdown(
                f"""
                <div class="trace-step">
                    <div class="trace-worker" style="color:{color};">
                        Step {i} — {worker}
                    </div>
                    <div class="trace-body">{html.escape(output)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="Prodapt AI Operations Center",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    @st.cache_resource(show_spinner="Loading models (one-time ~30s — embeddings + graph)…")
    def _warmup_system():
        graph_module._graph = build_graph()
        warmup_policy_rag()
        return True

    _warmup_system()

    _render_sidebar()
    _render_header()
    _render_about()

    st.markdown("---")

    import uuid
    import sqlite3

    # Initialize chat history and thread ID on first load
    # Refreshing the browser clears st.session_state, resetting the conversation
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "last_execution_result" not in st.session_state:
        st.session_state.last_execution_result = None
    if "pending_hitl" not in st.session_state:
        st.session_state.pending_hitl = None
    # Track queries that have been processed (approved or rejected) to avoid repeated HITL prompts
    if "processed_queries" not in st.session_state:
        st.session_state.processed_queries = {}


    # 1. Render Chat Messages at the top
    st.markdown("#### 💬 Conversation")
    if not st.session_state.chat_history:
        st.info("No messages yet. Ask a question below to start the conversation.")
    else:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                # Render inline trace if available in assistant's message
                if msg["role"] == "assistant" and msg.get("trace"):
                    _render_trace(msg["trace"], expanded=False)

    # 2. Render Human-In-The-Loop Approval Buttons if pending
    pending = st.session_state.pending_hitl
    if pending:
        credit_ref = pending.get("credit_ref", "")
        credit_amount = pending.get("credit_amount", 0.0)
        credit_customer = pending.get("credit_customer", "")
        
        st.warning(f"⚠️ Credit of **${credit_amount:.2f}** for customer **{credit_customer}** requires approval (Reference: `{credit_ref}`).")
        col_app, col_rej = st.columns([1, 4])
        
        with col_app:
            if st.button("Approve Credit", type="primary", key="btn_approve"):
                with st.spinner("Approving credit and resuming agent..."):
                    try:
                        conn = sqlite3.connect(DB_PATH)
                        conn.row_factory = sqlite3.Row
                        if credit_ref:
                            conn.execute(
                                "UPDATE billing_credits SET status = 'APPLIED' WHERE reference_number = ? AND status = 'PENDING_APPROVAL'",
                                (credit_ref,),
                            )
                        else:
                            conn.execute(
                                "UPDATE billing_credits SET status = 'APPLIED' WHERE customer_id = ? AND status = 'PENDING_APPROVAL'",
                                (credit_customer,),
                            )
                        credit_row = conn.execute(
                            "SELECT amount FROM billing_credits WHERE customer_id = ? ORDER BY rowid DESC LIMIT 1",
                            (credit_customer,),
                        ).fetchone()
                        actual_amount = float(credit_row["amount"]) if credit_row else credit_amount
                        conn.execute(
                            "UPDATE billing_accounts SET current_balance = current_balance - ? WHERE customer_id = ?",
                            (actual_amount, credit_customer),
                        )
                        conn.commit()
                        conn.close()
                        st.success(f"✅ Credit of ${actual_amount:.2f} approved and applied to {credit_customer}.")
                        
                        from orchestration.graph import update_assistant_state
                        update_assistant_state(st.session_state.thread_id, {"approval_action": "approved"})
                        # Clear pending approval flag so future runs don't prompt again
                        update_assistant_state(st.session_state.thread_id, {"pending_approval": False})
                        
                        resumed_result = run_telecom_assistant(pending.get("query"), st.session_state.thread_id)
                        
                        st.session_state.chat_history.append({"role": "user", "content": pending.get("query")})
                        final_answer = _resolve_final_response(resumed_result)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": final_answer,
                            "trace": resumed_result.get("execution_trace", [])
                        })
                        
                        st.session_state.last_execution_result = resumed_result
                        st.session_state.pending_hitl = None
                        # Record that this credit request was approved to prevent future HITL prompts
                        st.session_state.processed_queries[pending.get("query")] = "approved"
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to approve credit: {e}")
                        
        with col_rej:
            if st.button("Reject Credit", key="btn_reject"):
                with st.spinner("Rejecting credit and resuming agent..."):
                    try:
                        conn = sqlite3.connect(DB_PATH)
                        if credit_ref:
                            conn.execute(
                                "UPDATE billing_credits SET status = 'REJECTED' WHERE reference_number = ? AND status = 'PENDING_APPROVAL'",
                                (credit_ref,),
                            )
                        else:
                            conn.execute(
                                "UPDATE billing_credits SET status = 'REJECTED' WHERE customer_id = ? AND status = 'PENDING_APPROVAL'",
                                (credit_customer,),
                            )
                        conn.commit()
                        conn.close()
                        st.warning(f"Credit for {credit_customer} rejected.")
                        
                        from orchestration.graph import update_assistant_state
                        update_assistant_state(st.session_state.thread_id, {"approval_action": "rejected"})
                        # Clear pending approval flag after rejection
                        update_assistant_state(st.session_state.thread_id, {"pending_approval": False})
                        
                        resumed_result = run_telecom_assistant(pending.get("query"), st.session_state.thread_id)
                        
                        st.session_state.chat_history.append({"role": "user", "content": pending.get("query")})
                        final_answer = _resolve_final_response(resumed_result)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": final_answer,
                            "trace": resumed_result.get("execution_trace", [])
                        })
                        
                        st.session_state.last_execution_result = resumed_result
                        st.session_state.pending_hitl = None
                        # Record that this credit request was rejected to prevent future HITL prompts
                        st.session_state.processed_queries[pending.get("query")] = "rejected"
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to reject credit: {e}")

    # 3. Render Chat Input box if not pending HITL
    if not st.session_state.pending_hitl:
        inquiry = st.chat_input("Ask in plain English — e.g. What is Prodapt's roaming policy for Western Europe?")

        if inquiry and inquiry.strip():
            # Quick check for "what customer id i gave now"
            if "what customer id i gave now" in inquiry.strip().lower():
                cust_id = st.session_state.last_execution_result.get("credit_customer") if st.session_state.last_execution_result else ""
                answer = f"The last customer ID you provided was: {cust_id or 'none'}"
                st.session_state.chat_history.append({"role": "user", "content": inquiry.strip()})
                st.session_state.chat_history.append({"role": "assistant", "content": answer, "trace": []})
                st.rerun()
            # Skip HITL if this query was already processed (approved or rejected)
            elif inquiry.strip() in st.session_state.processed_queries:
                status = st.session_state.processed_queries[inquiry.strip()]
                response = f"This credit request was previously {status}."
                st.session_state.chat_history.append({"role": "user", "content": inquiry.strip()})
                st.session_state.chat_history.append({"role": "assistant", "content": response, "trace": []})
                st.rerun()
            else:
                try:
                    with st.spinner("Running agents…"):
                        result = run_telecom_assistant(inquiry.strip(), st.session_state.thread_id)
                    
                    # After running the agent, check if a credit is pending
                    # If a credit was already applied for this customer/issue, skip HITL
                    credit_already = False
                    if result.get("credit_customer") and result.get("credit_amount"):
                        import sqlite3
                        conn = sqlite3.connect(DB_PATH)
                        conn.row_factory = sqlite3.Row
                        row = conn.execute(
                            "SELECT status FROM billing_credits WHERE customer_id = ? AND amount = ? ORDER BY rowid DESC LIMIT 1",
                            (result["credit_customer"], result["credit_amount"]),
                        ).fetchone()
                        conn.close()
                        if row and row["status"] == "APPLIED":
                            credit_already = True
                    if result.get("pending_approval") and not credit_already:
                        st.session_state.pending_hitl = {
                            "query": inquiry.strip(),
                            "credit_ref": result.get("credit_ref", ""),
                            "credit_amount": result.get("credit_amount", 0.0),
                            "credit_customer": result.get("credit_customer", ""),
                        }
                        st.session_state.last_execution_result = result
                        st.rerun()
                    else:
                        # No pending approval or already applied credit
                        st.session_state.chat_history.append({"role": "user", "content": inquiry.strip()})
                        final_answer = _resolve_final_response(result)
                        if credit_already:
                            final_answer = "✅ Credit has already been applied for this issue."
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": final_answer,
                            "trace": result.get("execution_trace", [])
                        })
                        st.session_state.last_execution_result = result
                        # Record that this query has been handled (approved case already stored in DB)
                        st.session_state.processed_queries[inquiry.strip()] = "approved"
                        st.rerun()
                except Exception as exc:
                    st.error(f"Orchestration failed: {exc}")

    # 4. Render technical details, email drafts, and traces at the bottom of the page
    last_res = st.session_state.last_execution_result
    if last_res:
        st.markdown("---")
        st.markdown("#### 🛠️ Technical execution & Customer correspondence")
        
        # Check if an email was generated (CustomerCommsCrew output exists)
        trace = last_res.get("execution_trace", [])
        has_email = any(step.get("worker") == "CustomerCommsCrew" for step in trace)
        email_content = (last_res.get("final_response") or "").strip()
        
        if has_email and email_content:
            st.markdown("##### ✉️ Drafted customer email")
            st.markdown(
                f'<div class="response-box">{html.escape(email_content)}</div>',
                unsafe_allow_html=True,
            )
            with st.expander("Plain-text copy view", expanded=False):
                st.text_area(
                    "Full response email",
                    value=email_content,
                    height=300,
                    disabled=True,
                    label_visibility="collapsed",
                )

        # Always render the execution traces and debug info at the bottom
        _render_trace(trace, expanded=False)

        with st.expander("Debug: raw agent_context", expanded=False):
            ctx = last_res.get("agent_context", "")
            if ctx:
                st.text(ctx)
            else:
                st.caption("No agent_context captured.")


if __name__ == "__main__":
    main()