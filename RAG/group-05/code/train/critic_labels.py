"""Formatting helpers for the evidence-alignment critic labels."""


def format_critic_rationale(critique: str, is_correct: bool) -> str:
    """Format an auto-stop target following the authors' released example."""

    if bool(is_correct):
        return "[Good] This is a good rationale which can answer the question."

    critique = (critique or "").strip()
    if critique:
        return f"[Bad] It should be improved.\n{critique}"
    return "[Bad] It should be improved."
