"""Summarize a completed stop-SFT run using the existing benchmark metric."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.metrics import exact_presence
from train.stop_reward import answer_quality, extract_final_answer, normalize_answer


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_result(path: Path) -> dict:
    rows = read_json(path)
    presence = sum(exact_presence(row["answers"], row["rationale"]) for row in rows)
    extracted = [extract_final_answer(row["rationale"]) for row in rows]
    final_correct = sum(answer_quality(answer, row["answers"]) for row, answer in zip(rows, extracted)
                        if answer and normalize_answer(answer))
    return {"examples": len(rows), "answer_presence_accuracy": 100 * presence / len(rows),
            "final_answer_coverage": 100 * sum(bool(x) for x in extracted) / len(rows),
            "final_answer_em": 100 * final_correct / len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-result", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir
    eval_dir = run_dir / "eval"
    dataset_dir = eval_dir / "2WikiMultiHopQA"
    result_path = dataset_dir / "result_refine_auto_cot.json"
    result = score_result(result_path)
    status = read_json(eval_dir / "alignrag_auto_summary.json")
    stop_state = read_json(dataset_dir / "auto_stop_state.json")
    stops = stop_state["stop_iterations"]
    max_iters = status["max_iterations"]
    result.update({"completed_iterations": status["completed_iterations"],
                   "stopped_samples": sum(value is not None for value in stops),
                   "stop_fraction": sum(value is not None for value in stops) / len(stops),
                   "mean_refinements": sum(max_iters if value is None else value - 1 for value in stops) / len(stops),
                   "unknown_final": status["iterations"][-1]["unknown"]})
    summary = {"sft": result, "train": read_json(run_dir / "train_summary.json"),
               "data": read_json(run_dir / "data" / "summary.json")}
    if args.baseline_result and args.baseline_result.exists():
        baseline = score_result(args.baseline_result)
        if baseline["examples"] == result["examples"]:
            summary["baseline_result_path"] = str(args.baseline_result)
            baseline_state = args.baseline_result.parent / "auto_stop_state.json"
            baseline_status = args.baseline_result.parent.parent / "alignrag_auto_summary.json"
            if baseline_state.exists() and baseline_status.exists():
                base_stops = read_json(baseline_state)["stop_iterations"]
                base_max_iters = read_json(baseline_status)["max_iterations"]
                baseline["stopped_samples"] = sum(value is not None for value in base_stops)
                baseline["stop_fraction"] = baseline["stopped_samples"] / len(base_stops)
                baseline["mean_refinements"] = sum(
                    base_max_iters if value is None else value - 1 for value in base_stops
                ) / len(base_stops)
                summary["mean_refinements_delta"] = result["mean_refinements"] - baseline["mean_refinements"]
            summary["baseline"] = baseline
            summary["answer_presence_delta_pp"] = result["answer_presence_accuracy"] - baseline["answer_presence_accuracy"]
            summary["final_answer_em_delta_pp"] = result["final_answer_em"] - baseline["final_answer_em"]
    output = run_dir / "result_summary.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Result summary: {output}")


if __name__ == "__main__":
    main()
