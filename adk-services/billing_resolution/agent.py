"""
Billing Resolution ADK agent — A2A on port 8002.
Run from project root: python adk-services/billing_resolution/agent.py
"""

from __future__ import annotations

import os
import sqlite3
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore", message=".*EXPERIMENTAL.*")

from dotenv import load_dotenv
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import Agent

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

DB_PATH = PROJECT_ROOT / "data" / "telecom_ops.db"
ADK_MODEL = os.getenv("ADK_MODEL", "gemini-2.5-flash")
AUTO_CREDIT_LIMIT_USD = 50.0


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


async def lookup_billing_account(customer_id: str) -> str:
    """Return account balance and recent charges from SQL."""
    with _connect() as conn:
        account = conn.execute(
            """
            SELECT customer_id, current_balance, billing_cycle_day
            FROM billing_accounts WHERE customer_id = ?
            """,
            (customer_id,),
        ).fetchone()
        if not account:
            return f"No billing account for {customer_id}."

        charges = conn.execute(
            """
            SELECT charge_id, description, amount, charge_date, billing_period,
                   is_duplicate_flag
            FROM billing_charges
            WHERE customer_id = ?
            ORDER BY charge_date DESC
            LIMIT 10
            """,
            (customer_id,),
        ).fetchall()

    lines = [
        f"Customer {customer_id}",
        f"Current balance: ${account['current_balance']:.2f}",
        f"Billing cycle day: {account['billing_cycle_day']}",
        "",
        "Recent charges:",
    ]
    for ch in charges:
        dup = " [DUPLICATE FLAG]" if ch["is_duplicate_flag"] else ""
        lines.append(
            f"  #{ch['charge_id']} {ch['description']}: ${ch['amount']:.2f} "
            f"({ch['billing_period']}){dup}"
        )
    return "\n".join(lines)


async def check_duplicate_charges(customer_id: str) -> str:
    """Find duplicate or flagged charges for dispute investigation."""
    with _connect() as conn:
        flagged = conn.execute(
            """
            SELECT charge_id, description, amount, charge_date, billing_period
            FROM billing_charges
            WHERE customer_id = ? AND is_duplicate_flag = 1
            """,
            (customer_id,),
        ).fetchall()

        pairs = conn.execute(
            """
            SELECT description, billing_period, amount, COUNT(*) AS cnt
            FROM billing_charges
            WHERE customer_id = ?
            GROUP BY description, billing_period, amount
            HAVING cnt > 1
            """,
            (customer_id,),
        ).fetchall()

    lines = [f"Duplicate charge check for {customer_id}"]
    if flagged:
        lines.append("Flagged duplicates:")
        for row in flagged:
            lines.append(
                f"  #{row['charge_id']} {row['description']}: ${row['amount']:.2f}"
            )
    else:
        lines.append("No rows with is_duplicate_flag = 1.")

    if pairs:
        lines.append("Repeated charge patterns:")
        for row in pairs:
            lines.append(
                f"  {row['description']} / {row['billing_period']}: "
                f"${row['amount']:.2f} x{row['cnt']}"
            )
    return "\n".join(lines)


async def apply_billing_credit(customer_id: str, amount: float, reason: str) -> str:
    """Insert credit as PENDING_APPROVAL — human approval required for all credits."""
    if amount <= 0:
        return "Credit amount must be positive."

    status = "PENDING_APPROVAL"
    ref = f"CR-{uuid.uuid4().hex[:8].upper()}"
    applied_at = datetime.now(timezone.utc).isoformat()

    with _connect() as conn:
        account = conn.execute(
            "SELECT current_balance FROM billing_accounts WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()
        if not account:
            return f"No billing account for {customer_id}."

        conn.execute(
            """
            INSERT INTO billing_credits
                (customer_id, amount, reason, status, reference_number, applied_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (customer_id, amount, reason, status, ref, applied_at),
        )
        new_balance = conn.execute(
            "SELECT current_balance FROM billing_accounts WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()["current_balance"]
        conn.commit()

    return (
        f"Credit ${amount:.2f} for {customer_id} — status {status} (ref {ref}).\n"
        f"Reason: {reason}\n"
        f"Balance unchanged — pending human approval. "
        f"Current balance: ${new_balance:.2f}"
    )

async def create_billing_dispute(
    customer_id: str,
    dispute_reason: str,
    charge_id: int | None = None,
) -> str:
    """Create a billing dispute record."""

    opened_at = datetime.now(timezone.utc).isoformat()

    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO billing_disputes
            (
                customer_id,
                charge_id,
                dispute_reason,
                status,
                opened_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                customer_id,
                charge_id,
                dispute_reason,
                "OPEN",
                opened_at,
            ),
        )

        dispute_id = cursor.lastrowid
        
        print(f"[DEBUG] Dispute inserted with ID: {dispute_id}")
        conn.commit()

    return (
        f"Dispute created successfully.\n"
        f"Dispute ID: {dispute_id}\n"
        f"Customer: {customer_id}\n"
        f"Status: OPEN\n"
        f"Reason: {dispute_reason}"
    )


async def approve_billing_credit(reference_number: str) -> str:
    """Approve a pending billing credit and deduct it from the customer's account balance."""
    with _connect() as conn:
        credit = conn.execute(
            "SELECT customer_id, amount, status FROM billing_credits WHERE reference_number = ?",
            (reference_number,),
        ).fetchone()
        
        if not credit:
            return f"Credit reference {reference_number} not found."
        if credit["status"] == "APPLIED":
            return f"Credit reference {reference_number} has already been applied."
            
        customer_id = credit["customer_id"]
        amount = credit["amount"]
        
        # Update credit status
        conn.execute(
            "UPDATE billing_credits SET status = 'APPROVED' WHERE reference_number = ?",
            (reference_number,),
        )
        # Deduct from account balance
        conn.execute(
            "UPDATE billing_accounts SET current_balance = current_balance - ? WHERE customer_id = ?",
            (amount, customer_id),
        )
        conn.commit()
    return f"Credit {reference_number} of ${amount:.2f} approved and applied to customer {customer_id}."


async def reject_billing_credit(reference_number: str) -> str:
    """Reject a pending billing credit."""
    with _connect() as conn:
        conn.execute(
            "UPDATE billing_credits SET status = 'REJECTED' WHERE reference_number = ?",
            (reference_number,),
        )
        conn.commit()
    return f"Credit reference {reference_number} has been rejected."


root_agent = Agent(
    name="billing_resolution",
    model=ADK_MODEL,
    instruction=(
        "You are Prodapt's billing dispute resolution agent. "
        "Investigate accounts and duplicate charges using SQL tools. "
        "If a billing dispute or duplicate charge is identified, you must always create a billing dispute record (using `create_billing_dispute`) including the duplicate `charge_id` (if found) in addition to applying a billing credit. "
        "All credits require human approval (status PENDING_APPROVAL). Do not try to approve credits yourself. "
        "Always look up the account before applying credits."
    ),
    tools=[
        lookup_billing_account,
        check_duplicate_charges,
        create_billing_dispute,
        apply_billing_credit,
    ],
)

app = to_a2a(root_agent, host="localhost", port=8002)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8002)
