"""Shared stop-action prompt and parser for training and inference."""

from __future__ import annotations

import re

try:
    from .auto_stop import parse_control_token
except ImportError:  # Direct execution of eval/inference_vllm.py.
    from auto_stop import parse_control_token


BAD_PREFIX = re.compile(r"^\s*\[Bad\]\s*", re.IGNORECASE)
GENERIC_CRITIQUE = re.compile(r"^(?:it should be improved\.?|please improve it\.?)$", re.I)


def build_stop_messages(
    question: str,
    contexts: str,
    rationale: str,
    *,
    iteration: int,
    max_iterations: int,
    history: str = "",
) -> list[dict[str, str]]:
    if iteration < 1 or max_iterations < iteration:
        raise ValueError("invalid iteration budget")
    return [
        {
            "role": "system",
            "content": f"Read the following documents relevant to the given question: {question}\n{contexts}",
        },
        {
            "role": "user",
            "content": (
                f"Current rationale: {rationale}\n"
                f"Decision {iteration} of at most {max_iterations}. "
                f"Previous changes: {history or 'none'}.\n"
                "Decide if one more critique and revision is likely to change the final answer "
                "for the better. If the current answer should be accepted, start with [Good] "
                "and give one brief reason. If a concrete answer-changing problem remains, "
                "start with [Bad] and give a specific, evidence-grounded critique that the "
                "revision model can act on. Put the label first. Do not write a revised answer. "
                "Do not claim to know the gold answer."
            ),
        },
    ]


def parse_stop_action(text: str) -> tuple[str, str]:
    label = parse_control_token(text)
    if label == "good":
        return "stop", ""
    if label == "bad":
        critique = BAD_PREFIX.sub("", str(text or ""), count=1).strip()
        if critique and not GENERIC_CRITIQUE.fullmatch(critique):
            return "continue", critique
    return "invalid", ""


def build_revision_messages(question: str, contexts: str, rationale: str, critique: str) -> list[dict[str, str]]:
    """Use the same frozen-generator prompt in training and inference."""
    return [
        {"role": "system", "content": f"Read the following documents relevant to the given question: {question}\n{contexts}"},
        {
            "role": "user",
            "content": (
                f"Here is the given weak rationale: {rationale}\n\n"
                f"Here is the given critique: [Bad] {critique}\n"
                "Please correct the weak rationale based on the critique, and write a better "
                "rationale to explain how the contents lead to the answer. "
                "End with exactly one line 'Final answer: <short answer>'."
            ),
        },
    ]
