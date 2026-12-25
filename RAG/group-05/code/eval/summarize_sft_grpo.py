"""Summarize a full SFT -> GRPO stop-policy experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.summarize_stop_sft import read_json, score_result


def add_stopping_metrics(result: dict, eval_dir: Path) -> None:
    status = read_json(eval_dir / "alignrag_auto_summary.json")
    state = read_json(eval_dir / "2WikiMultiHopQA" / "auto_stop_state.json")
    stops = state["stop_iterations"]
    max_iters = status["max_iterations"]
    result.update({
        "completed_iterations": status["completed_iterations"],
        "stopped_samples": sum(value is not None for value in stops),
        "stop_fraction": sum(value is not None for value in stops) / len(stops),
        "mean_refinements": sum(
            max_iters if value is None else value - 1 for value in stops
        ) / len(stops),
        "unknown_final": status["iterations"][-1]["unknown"],
    })


def baseline(path: Path) -> dict:
    result = score_result(path)
    eval_dir = path.parent.parent
    if (eval_dir / "alignrag_auto_summary.json").exists() and (
        path.parent / "auto_stop_state.json"
    ).exists():
        add_stopping_metrics(result, eval_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--sft-baseline", type=Path, required=True)
    parser.add_argument("--grpo-baseline", type=Path, required=True)
    parser.add_argument("--eval-seconds", type=float, required=True)
    args = parser.parse_args()

    result_path = args.run_dir / "eval" / "2WikiMultiHopQA" / "result_refine_auto_cot.json"
    combined = score_result(result_path)
    add_stopping_metrics(combined, args.run_dir / "eval")
    combined["evaluation_wall_seconds"] = args.eval_seconds
    combined["batch_seconds_per_example"] = args.eval_seconds / combined["examples"]

    sft = baseline(args.sft_baseline)
    grpo = baseline(args.grpo_baseline)
    summary = {
        "sft_grpo": combined,
        "sft_baseline": sft,
        "grpo_baseline": grpo,
        "deltas_vs_sft": {
            "answer_presence_accuracy_pp": combined["answer_presence_accuracy"] - sft["answer_presence_accuracy"],
            "final_answer_em_pp": combined["final_answer_em"] - sft["final_answer_em"],
            "mean_refinements": combined["mean_refinements"] - sft["mean_refinements"],
        },
        "deltas_vs_grpo": {
            "answer_presence_accuracy_pp": combined["answer_presence_accuracy"] - grpo["answer_presence_accuracy"],
            "final_answer_em_pp": combined["final_answer_em"] - grpo["final_answer_em"],
            "mean_refinements": combined["mean_refinements"] - grpo["mean_refinements"],
        },
        "sft_train": read_json(args.run_dir / "sft" / "train_summary.json"),
        "sft_data": read_json(args.run_dir / "sft" / "data" / "summary.json"),
        "grpo_train": read_json(args.run_dir / "grpo" / "summary.json"),
    }
    output = args.run_dir / "result_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Result summary: {output}")


if __name__ == "__main__":
    main()
