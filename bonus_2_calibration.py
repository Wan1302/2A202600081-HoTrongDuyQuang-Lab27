"""Bonus 2 — Confidence calibration.

After running several sessions, query audit_events to see whether the LLM
is over- or under-confident relative to human decisions.

Run:
    uv run python bonus_2_calibration.py
"""

from __future__ import annotations

import asyncio

import aiosqlite
from rich.console import Console
from rich.table import Table

from common.db import db_path

console = Console()


async def calibrate() -> None:
    queries = [
        ("All routed PRs",   "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='route'"),
        ("Human: approved",  "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='human_approval' AND decision='approve'"),
        ("Human: rejected",  "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='human_approval' AND decision='reject'"),
        ("Human: edited",    "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='human_approval' AND decision='edit'"),
        ("Auto-approved",    "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='auto_approve' AND decision='auto'"),
        ("Escalated",        "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='escalate' AND decision='pending'"),
        ("After synthesis",  "SELECT AVG(confidence), COUNT(*) FROM audit_events WHERE action='synthesize'"),
    ]

    table = Table(title="Confidence Calibration Report", show_lines=True)
    table.add_column("Bucket", style="cyan")
    table.add_column("Avg Confidence", justify="right")
    table.add_column("Count", justify="right")

    try:
        async with aiosqlite.connect(db_path()) as db:
            db.row_factory = aiosqlite.Row
            for label, sql in queries:
                async with db.execute(sql) as cur:
                    row = await cur.fetchone()
                    avg = f"{row[0]:.1%}" if row[0] is not None else "N/A"
                    count = str(row[1])
                table.add_row(label, avg, count)
    except Exception as e:
        console.print(f"[red]Error reading audit DB:[/red] {e}")
        console.print("[dim]Run exercise 4 first to generate audit data.[/dim]")
        return

    console.print(table)
    console.print()
    console.print("[dim]Interpretation:[/dim]")
    console.print("  • If avg confidence for [bold]approved[/bold] PRs is much lower than [bold]auto-approved[/bold],")
    console.print("    the model may be under-confident on safe PRs (raise AUTO_APPROVE_THRESHOLD).")
    console.print("  • If avg confidence for [bold]escalated[/bold] PRs is close to the threshold (0.58),")
    console.print("    the model is well-calibrated. If much higher, it may over-escalate.")


if __name__ == "__main__":
    asyncio.run(calibrate())
