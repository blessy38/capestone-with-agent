"""
Network Diagnostics ADK agent — A2A on port 8001.
Run from project root: python adk-services/network_diagnostics/agent.py
"""

from __future__ import annotations

import os
import sqlite3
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


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


async def check_tower_status(tower_id: str) -> str:
    """Return tower status, technology, latest performance metrics, and open incidents."""
    with _connect() as conn:
        tower = conn.execute(
            """
            SELECT tower_id, region, city, technology, status, capacity_subscribers
            FROM network_towers WHERE tower_id = ?
            """,
            (tower_id,),
        ).fetchone()
        if not tower:
            return f"No tower found with id {tower_id}."

        perf = conn.execute(
            """
            SELECT avg_latency_ms, packet_loss_pct, throughput_mbps,
                   signal_strength_dbm, recorded_at
            FROM tower_performance
            WHERE tower_id = ?
            ORDER BY recorded_at DESC LIMIT 1
            """,
            (tower_id,),
        ).fetchone()

        incidents = conn.execute(
            """
            SELECT incident_id, severity, status, description, eta_hours, opened_at
            FROM open_incidents
            WHERE tower_id = ? AND status != 'RESOLVED'
            """,
            (tower_id,),
        ).fetchall()

    lines = [
        f"Tower {tower['tower_id']} ({tower['city']}, {tower['region']})",
        f"Technology: {tower['technology']} | Status: {tower['status']}",
        f"Capacity subscribers: {tower['capacity_subscribers']}",
    ]
    if perf:
        lines.append(
            f"Performance: latency {perf['avg_latency_ms']} ms, "
            f"packet loss {perf['packet_loss_pct']}%, "
            f"throughput {perf['throughput_mbps']} Mbps, "
            f"signal {perf['signal_strength_dbm']} dBm "
            f"(recorded {perf['recorded_at']})"
        )
    if incidents:
        lines.append("Open incidents:")
        for inc in incidents:
            lines.append(
                f"  - {inc['incident_id']} [{inc['severity']}/{inc['status']}]: "
                f"{inc['description']} (ETA {inc['eta_hours']}h)"
            )
    else:
        lines.append("No open incidents on this tower.")
    return "\n".join(lines)


async def run_connectivity_diagnostics(tower_id: str, symptom: str) -> str:
    """Analyze tower SQL data and return connectivity recommendations for the symptom."""
    status_report = await check_tower_status(tower_id)
    with _connect() as conn:
        perf = conn.execute(
            """
            SELECT avg_latency_ms, packet_loss_pct, throughput_mbps, signal_strength_dbm
            FROM tower_performance
            WHERE tower_id = ?
            ORDER BY recorded_at DESC LIMIT 1
            """,
            (tower_id,),
        ).fetchone()
        tower = conn.execute(
            "SELECT status FROM network_towers WHERE tower_id = ?",
            (tower_id,),
        ).fetchone()

    recommendations: list[str] = [f"Symptom reported: {symptom}", "", status_report, "", "Recommendations:"]

    if not tower:
        recommendations.append("- Verify tower ID and retry diagnostics.")
        return "\n".join(recommendations)

    if tower["status"] == "OUTAGE":
        recommendations.append("- Tower is in OUTAGE; escalate to NOC and reference open incident.")
    elif tower["status"] == "DEGRADED":
        recommendations.append("- Degraded cell; monitor packet loss and schedule field check.")

    if perf:
        if perf["packet_loss_pct"] and perf["packet_loss_pct"] > 1.0:
            recommendations.append("- High packet loss: check backhaul and RRU hardware.")
        if perf["signal_strength_dbm"] and perf["signal_strength_dbm"] < -85:
            recommendations.append("- Weak signal: advise customer on location or indoor coverage fix.")
        if perf["avg_latency_ms"] and perf["avg_latency_ms"] > 50:
            recommendations.append("- Elevated latency: review congestion and neighboring tower load.")

    if len(recommendations) == 4:
        recommendations.append("- Metrics within normal range; suggest device restart and SIM refresh.")

    return "\n".join(recommendations)


async def get_regional_network_summary(region: str) -> str:
    """Aggregate tower health counts by status for a region from SQL."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT status, COUNT(*) AS tower_count
            FROM network_towers
            WHERE region = ?
            GROUP BY status
            ORDER BY tower_count DESC
            """,
            (region,),
        ).fetchall()
        total = conn.execute(
            "SELECT COUNT(*) AS c FROM network_towers WHERE region = ?",
            (region,),
        ).fetchone()["c"]

    if total == 0:
        return f"No towers found in region '{region}'."

    lines = [f"Regional network summary — {region}", f"Total towers: {total}"]
    for row in rows:
        lines.append(f"  {row['status']}: {row['tower_count']}")
    return "\n".join(lines)


root_agent = Agent(
    name="network_diagnostics",
    model=ADK_MODEL,
    instruction=(
        "You are Prodapt's Network Operations diagnostics agent. "
        "Use SQL-backed tools to check tower status, run connectivity diagnostics, "
        "and summarize regional network health. Be precise and cite tower IDs and metrics. "
        "Once you have gathered the data and answered the user, stop and do NOT loop."
    ),
    tools=[check_tower_status, run_connectivity_diagnostics, get_regional_network_summary],
)

app = to_a2a(root_agent, host="localhost", port=8001)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="localhost", port=8001)
