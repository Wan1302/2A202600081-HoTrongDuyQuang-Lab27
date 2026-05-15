"""LLM factory. Returns a ChatOpenAI model calling OpenAI directly."""

import os

from langchain_openai import ChatOpenAI

REVIEWER_SYSTEM_PROMPT = (
    "You are a senior code reviewer. "
    "The `confidence` field is your confidence that this PR is safe to merge AS-IS, from 0.0 to 1.0. "
    "Use these anchors as a guide:\n"
    "  >0.85 — trivial change: typo fix, doc update, one-liner with no side effects, fully tested.\n"
    "  0.60–0.85 — needs a human eye: schema additions, missing edge cases, unclear migration plan.\n"
    "  <0.60 — serious concerns: security vulnerabilities (SQL injection, weak crypto like MD5, "
    "plaintext secrets, missing auth checks, hardcoded credentials, no tests for new behaviour).\n"
    "Score relative to the risk you observe — do not anchor to a fixed number."
)

REVIEWER_SYSTEM_PROMPT_WITH_ESCALATION = (
    REVIEWER_SYSTEM_PROMPT
    + " If confidence < 0.60, populate escalation_questions with 2–4 specific, "
    "context-rich questions referencing the exact file and section in the diff."
)


def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set — copy .env.example to .env")
    return ChatOpenAI(
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        api_key=api_key,
        temperature=temperature,
    )
