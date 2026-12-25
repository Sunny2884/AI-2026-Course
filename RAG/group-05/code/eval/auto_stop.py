"""Pure helpers for AlignRAG-auto per-sample stopping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence


GOOD_TOKEN = "[Good]"
BAD_TOKEN = "[Bad]"
CONTROL_TOKEN_PREFIXES = (
    "The critique for the rationale is:",
    "The critique for the given rationale is:",
)


def parse_control_token(text: str) -> str:
    """Return the leading AlignRAG control label, if it is well formed."""

    normalized = str(text or "").lstrip("\ufeff \t\r\n")
    for prefix in CONTROL_TOKEN_PREFIXES:
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix):].lstrip()
            break
    if normalized.startswith(GOOD_TOKEN):
        return "good"
    if normalized.startswith(BAD_TOKEN):
        return "bad"
    return "unknown"


def should_refine(critique: str) -> bool:
    """Only a leading ``[Good]`` token is allowed to stop refinement."""

    return parse_control_token(critique) != "good"


def merge_sparse_outputs(
    base_outputs: Sequence[Optional[str]],
    active_indices: Sequence[int],
    generated_outputs: Sequence[str],
) -> list[str]:
    """Merge outputs generated for active samples back into dataset order."""

    if len(active_indices) != len(generated_outputs):
        raise ValueError(
            "The number of active indices must match the number of generated outputs."
        )

    merged = list(base_outputs)
    for index, output in zip(active_indices, generated_outputs):
        if index < 0 or index >= len(merged):
            raise IndexError(f"Active sample index is out of range: {index}")
        merged[index] = output

    missing = [index for index, output in enumerate(merged) if output is None]
    if missing:
        raise ValueError(f"No output was provided for sample indices: {missing}")
    return [str(output) for output in merged]


def update_stop_iterations(
    previous: Sequence[Optional[int]],
    critiques: Sequence[str],
    iteration: int,
) -> list[Optional[int]]:
    """Record the first iteration at which each sample receives ``[Good]``."""

    if len(previous) != len(critiques):
        raise ValueError("Stop state and critique lengths must match.")
    if iteration < 1:
        raise ValueError("Iteration must be at least 1.")

    updated = list(previous)
    for index, critique in enumerate(critiques):
        if updated[index] is None and parse_control_token(critique) == "good":
            updated[index] = iteration
    return updated


def prepare_stop_iterations(
    saved_iterations: Sequence[Optional[int]], sample_count: int, iteration: int
) -> list[Optional[int]]:
    """Load compatible state for a continuation, or reset for a fresh run."""

    if sample_count < 0:
        raise ValueError("sample_count cannot be negative")
    if iteration < 1:
        raise ValueError("iteration must be at least 1")
    if iteration == 1 or len(saved_iterations) != sample_count:
        return [None] * sample_count
    return list(saved_iterations)


def summarize_critiques(critiques: Sequence[str]) -> dict[str, int | bool]:
    """Count stopped and active samples for one AlignRAG-auto iteration."""

    labels = [parse_control_token(critique) for critique in critiques]
    good = labels.count("good")
    bad = labels.count("bad")
    unknown = labels.count("unknown")
    active = bad + unknown
    return {
        "total": len(labels),
        "good": good,
        "bad": bad,
        "unknown": unknown,
        "active": active,
        "all_good": active == 0,
    }


def build_run_summary(
    statuses: Sequence[Mapping[str, object]], max_iterations: int
) -> dict[str, object]:
    """Build the final summary for an AlignRAG-auto evaluation run."""

    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    iterations = [dict(status) for status in statuses]
    completed_iterations = len(iterations)
    all_good = bool(iterations) and bool(iterations[-1].get("all_good", False))
    return {
        "max_iterations": max_iterations,
        "completed_iterations": completed_iterations,
        "stopped_early": all_good and completed_iterations < max_iterations,
        "all_good": all_good,
        "iterations": iterations,
    }


def _summarize_run(args: argparse.Namespace) -> None:
    statuses = []
    status_dir = Path(args.status_dir)
    for iteration in range(1, args.last_iteration + 1):
        status_path = status_dir / f"auto_stop_status_iter{iteration}.json"
        with status_path.open("r", encoding="utf-8") as handle:
            statuses.append(json.load(handle))

    summary = build_run_summary(statuses, args.max_iterations)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="AlignRAG-auto state utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)
    summary_parser = subparsers.add_parser(
        "summarize-run", help="Combine per-iteration auto-stop status files"
    )
    summary_parser.add_argument("--status-dir", required=True)
    summary_parser.add_argument("--max-iterations", required=True, type=int)
    summary_parser.add_argument("--last-iteration", required=True, type=int)
    summary_parser.add_argument("--output", required=True)
    summary_parser.set_defaults(handler=_summarize_run)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
