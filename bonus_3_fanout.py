"""Bonus 3 — Multi-reviewer fan-out using LangGraph Send API.

When confidence < ESCALATE_THRESHOLD, instead of asking one reviewer the agent
fans out to N reviewers in parallel (via Send), waits for all answers, merges
them, then synthesizes a single refined review.

Architecture:
    route → fan_out ──┬── ask_reviewer(reviewer_1) ──┐
                      └── ask_reviewer(reviewer_2) ──┴── merge → synthesize → commit

In practice (Python single-threaded): the two interrupts fire sequentially —
reviewer_1 is prompted first, then reviewer_2. True concurrency would require
running the graph in two separate async tasks or processes.

Configure reviewers via env var (comma-separated GitHub usernames):
    REVIEWERS=alice,bob   (default: reviewer_1,reviewer_2)

Run:
    python bonus_3_fanout.py --pr https://github.com/VinUni-AI20k/PR-Demo/pull/2
"""

from __future__ import annotations

import argparse
import asyncio
import operator
import os
import uuid
from typing import Annotated, Any

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from common.db import db_path
from common.github import fetch_pr, post_review_comment
from common.llm import get_llm
from common.schemas import (
    AUTO_APPROVE_THRESHOLD,
    ESCALATE_THRESHOLD,
    PRAnalysis,
    risk_level_for,
)
from typing import TypedDict


console = Console()


# ─── State ─────────────────────────────────────────────────────────────────
# Extends the base review state with two fan-out fields:
#   reviewer_answers  — uses operator.add reducer so each parallel branch
#                       *appends* its result rather than overwriting.
#   assigned_reviewer — set per-branch by Send; identifies which reviewer
#                       is being asked in a given branch.

class FanOutReviewState(TypedDict, total=False):
    pr_url: str
    thread_id: str
    pr_title: str
    pr_diff: str
    pr_files: list[str]
    pr_head_sha: str
    analysis: Any                                          # PRAnalysis
    decision: str
    human_choice: str
    human_feedback: str
    escalation_answers: dict[str, str]
    final_action: str
    # Fan-out specific
    reviewer_answers: Annotated[list[dict], operator.add]  # reducer: append, not overwrite
    assigned_reviewer: str


# ─── Nodes ─────────────────────────────────────────────────────────────────

async def node_fetch_pr(state: FanOutReviewState) -> dict:
    console.print("[cyan]→ fetch_pr[/cyan]")
    pr = fetch_pr(state["pr_url"])
    console.print(f"  [green]✓[/green] {len(pr.files_changed)} files, head {pr.head_sha[:7]}")
    return {
        "pr_title": pr.title, "pr_diff": pr.diff,
        "pr_files": pr.files_changed, "pr_head_sha": pr.head_sha,
    }


async def node_analyze(state: FanOutReviewState) -> dict:
    console.print("[cyan]→ analyze[/cyan]")
    llm = get_llm().with_structured_output(PRAnalysis)
    with console.status("[dim]LLM reviewing the diff...[/dim]"):
        a: PRAnalysis = await llm.ainvoke([
            {"role": "system", "content": (
                "You are a senior code reviewer. "
                "The `confidence` field is your confidence that this PR is safe to merge AS-IS, from 0.0 to 1.0. "
                "Anchors: >0.85 trivial change (typo, doc, one-liner, fully tested); "
                "0.60–0.85 needs a human eye (schema changes, missing edge cases, unclear migration); "
                "<0.60 serious concerns (SQL injection, weak crypto like MD5, plaintext secrets, "
                "missing auth, hardcoded credentials, no tests for new behaviour). "
                "Score relative to the risk you observe — do not anchor to a fixed number. "
                "If confidence < 0.60, populate escalation_questions with 2–4 specific, "
                "context-rich questions referencing the exact file and section in the diff."
            )},
            {"role": "user", "content": f"Title: {state['pr_title']}\nDiff:\n{state['pr_diff']}"},
        ])
    console.print(f"  [green]✓[/green] confidence={a.confidence:.0%}, {len(a.comments)} comment(s), "
                  f"{len(a.escalation_questions)} question(s)")
    return {"analysis": a}


async def node_route(state: FanOutReviewState) -> dict:
    console.print("[cyan]→ route[/cyan]")
    c = state["analysis"].confidence
    if c >= AUTO_APPROVE_THRESHOLD:   decision = "auto_approve"
    elif c < ESCALATE_THRESHOLD:      decision = "escalate"
    else:                             decision = "human_approval"
    console.print(f"  [green]✓[/green] decision=[bold]{decision}[/bold] (confidence={c:.0%})")
    return {"decision": decision}


def edge_route(state: FanOutReviewState):
    """Conditional edge function: returns a node name OR a list of Send for fan-out."""
    decision = state["decision"]
    if decision == "auto_approve":
        return "auto_approve"
    if decision == "human_approval":
        return "human_approval"
    # escalate → fan out to all reviewers via Send
    reviewers = [r.strip() for r in os.environ.get("REVIEWERS", "reviewer_1,reviewer_2").split(",")]
    console.print(f"[cyan]→ fan_out[/cyan]  [dim]dispatching to {len(reviewers)} reviewer(s): {reviewers}[/dim]")
    return [
        Send("ask_reviewer", {**dict(state), "assigned_reviewer": r, "reviewer_answers": []})
        for r in reviewers
    ]


async def node_ask_reviewer(state: FanOutReviewState) -> dict:
    """Interrupt once per reviewer. Returns one entry appended to reviewer_answers."""
    a = state["analysis"]
    reviewer = state.get("assigned_reviewer", "unknown")
    questions = a.escalation_questions or ["What is the intent of this PR?", "Any concerns?"]

    console.print(f"[cyan]→ ask_reviewer[/cyan]  [dim]waiting for {reviewer}[/dim]")

    answers = interrupt({
        "kind": "escalation",
        "assigned_reviewer": reviewer,
        "pr_url": state["pr_url"],
        "confidence": a.confidence,
        "confidence_reasoning": a.confidence_reasoning,
        "summary": a.summary,
        "risk_factors": a.risk_factors,
        "questions": questions,
    })
    # operator.add reducer will append this list to any existing reviewer_answers
    return {"reviewer_answers": [{"reviewer": reviewer, "answers": answers}]}


async def node_merge(state: FanOutReviewState) -> dict:
    """Merge answers from all reviewers into a single escalation_answers dict."""
    console.print("[cyan]→ merge[/cyan]")
    combined: dict[str, str] = {}
    for entry in state.get("reviewer_answers", []):
        reviewer = entry["reviewer"]
        for q, a in entry["answers"].items():
            if q in combined:
                combined[q] += f"\n[{reviewer}]: {a}"
            else:
                combined[q] = f"[{reviewer}]: {a}"

    table = Table(title="Merged reviewer answers", show_lines=True)
    table.add_column("Question", style="cyan", max_width=50)
    table.add_column("Answers")
    for q, a in combined.items():
        table.add_row(q, a)
    console.print(table)

    return {"escalation_answers": combined}


async def node_synthesize(state: FanOutReviewState) -> dict:
    console.print("[cyan]→ synthesize[/cyan]")
    qa = "\n".join(f"Q: {q}\nA: {a}" for q, a in (state.get("escalation_answers") or {}).items())
    llm = get_llm().with_structured_output(PRAnalysis)
    with console.status("[dim]LLM refining review with all reviewer answers...[/dim]"):
        refined: PRAnalysis = await llm.ainvoke([
            {"role": "system", "content": "Refine review with reviewer answers. Structured output."},
            {"role": "user", "content": f"Diff:\n{state['pr_diff']}\n\nInitial:\n{state['analysis'].summary}\n\nQ&A:\n{qa}"},
        ])
    console.print(f"  [green]✓[/green] refined confidence={refined.confidence:.0%}")
    return {"analysis": refined}


async def node_human_approval(state: FanOutReviewState) -> dict:
    a = state["analysis"]
    resp = interrupt({
        "kind": "approval_request",
        "pr_url": state["pr_url"],
        "confidence": a.confidence,
        "confidence_reasoning": a.confidence_reasoning,
        "summary": a.summary,
        "comments": [c.model_dump() for c in a.comments],
        "diff_preview": state["pr_diff"][:2000],
    })
    return {"human_choice": resp.get("choice"), "human_feedback": resp.get("feedback")}


def _render_body(state: FanOutReviewState) -> str:
    a = state["analysis"]
    lines = [f"### Automated review (confidence {a.confidence:.0%})", "", a.summary, ""]
    for c in a.comments:
        lines.append(f"- **[{c.severity}]** `{c.file}:{c.line or '?'}` — {c.body}")
    if state.get("escalation_answers"):
        lines.append("\n_Multi-reviewer Q&A:_")
        for q, ans in state["escalation_answers"].items():
            lines.append(f"> **{q}**\n> {ans}")
    if state.get("human_feedback"):
        lines.append(f"\n_Reviewer note: {state['human_feedback']}_")
    return "\n".join(lines)


async def node_commit(state: FanOutReviewState) -> dict:
    console.print("[cyan]→ commit[/cyan]")
    if state.get("escalation_answers") or state.get("human_choice") == "approve":
        try:
            post_review_comment(state["pr_url"], _render_body(state))
            console.print(f"  [green]✓[/green] posted comment to {state['pr_url']}")
            action = "committed"
        except Exception as e:
            console.print(f"  [red]✗[/red] post failed: {e}")
            action = "commit_failed"
    else:
        console.print(f"  [yellow]·[/yellow] skipping (choice={state.get('human_choice')})")
        action = "rejected"
    return {"final_action": action}


async def node_auto_approve(state: FanOutReviewState) -> dict:
    console.print("[cyan]→ auto_approve[/cyan]  [dim]high confidence — posting directly[/dim]")
    try:
        post_review_comment(state["pr_url"], _render_body(state))
        console.print(f"  [green]✓[/green] posted comment to {state['pr_url']}")
        return {"final_action": "auto_committed"}
    except Exception as e:
        console.print(f"  [red]✗[/red] post failed: {e}")
        return {"final_action": "auto_commit_failed"}


# ─── Graph ─────────────────────────────────────────────────────────────────

def build_graph(checkpointer):
    g = StateGraph(FanOutReviewState)

    for name, fn in [
        ("fetch_pr",       node_fetch_pr),
        ("analyze",        node_analyze),
        ("route",          node_route),
        ("ask_reviewer",   node_ask_reviewer),
        ("merge",          node_merge),
        ("synthesize",     node_synthesize),
        ("human_approval", node_human_approval),
        ("commit",         node_commit),
        ("auto_approve",   node_auto_approve),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "fetch_pr")
    g.add_edge("fetch_pr", "analyze")
    g.add_edge("analyze", "route")

    # edge_route returns a node name OR list of Send objects for fan-out
    g.add_conditional_edges("route", edge_route, ["auto_approve", "human_approval", "ask_reviewer"])

    g.add_edge("ask_reviewer", "merge")
    g.add_edge("merge", "synthesize")
    g.add_edge("synthesize", "commit")
    g.add_edge("human_approval", "commit")
    g.add_edge("commit", END)
    g.add_edge("auto_approve", END)

    return g.compile(checkpointer=checkpointer)


# ─── Interrupt handler ─────────────────────────────────────────────────────

def handle_interrupt(payload: dict) -> dict:
    kind = payload["kind"]
    if kind == "approval_request":
        console.print(Panel.fit(
            payload["summary"],
            title=f"Approve? conf={payload['confidence']:.0%}",
            border_style="green",
        ))
        choice = console.input("approve/reject/edit? ").strip().lower()
        return {"choice": choice, "feedback": console.input("Feedback: ").strip()}

    # escalation — show which reviewer is being asked
    reviewer = payload.get("assigned_reviewer", "reviewer")
    console.print(Panel.fit(
        payload["summary"],
        title=f"[bold]{reviewer}[/bold] — escalation conf={payload['confidence']:.0%}",
        border_style="yellow",
    ))
    if payload.get("risk_factors"):
        console.print("  Risks: " + ", ".join(payload["risk_factors"]))
    return {q: console.input(f"Q: {q}\nA: ").strip() for q in payload["questions"]}


# ─── Entry point ───────────────────────────────────────────────────────────

async def run(pr_url: str, thread_id: str | None) -> None:
    thread_id = thread_id or str(uuid.uuid4())
    reviewers = os.environ.get("REVIEWERS", "reviewer_1,reviewer_2")

    console.rule("[bold]Bonus 3 — Multi-reviewer fan-out[/bold]")
    console.print(f"[dim]PR:        {pr_url}[/dim]")
    console.print(f"[dim]Reviewers: {reviewers}[/dim]")
    console.print(f"[dim]thread_id: {thread_id}[/dim]\n")

    async with AsyncSqliteSaver.from_conn_string(db_path()) as cp:
        await cp.setup()
        app = build_graph(cp)
        cfg = {"configurable": {"thread_id": thread_id}}

        result = await app.ainvoke({"pr_url": pr_url, "thread_id": thread_id}, cfg)
        while "__interrupt__" in result:
            interrupts = result["__interrupt__"]
            if len(interrupts) == 1:
                # Single interrupt — resume normally
                answer = handle_interrupt(interrupts[0].value)
                result = await app.ainvoke(Command(resume=answer), cfg)
            else:
                # Multiple parallel interrupts (fan-out) — collect all answers
                # then resume with {interrupt_id: answer} dict in one call
                console.print(f"\n[dim]── {len(interrupts)} parallel reviewers to ask ──[/dim]")
                answers = {
                    intr.id: handle_interrupt(intr.value)
                    for intr in interrupts
                }
                result = await app.ainvoke(Command(resume=answers), cfg)

    console.rule("Final")
    console.print(f"final_action = {result.get('final_action')}")
    console.print(f"\n[dim]Replay: python -m audit.replay --thread {thread_id}[/dim]")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--pr", required=True, help="GitHub PR URL")
    p.add_argument("--thread", help="Resume an existing thread")
    args = p.parse_args()
    asyncio.run(run(args.pr, args.thread))


if __name__ == "__main__":
    main()
