from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from literature_agent.decision_policy import enforce_supplement_policy
from literature_agent.util import atomic_json, load_yaml, read_jsonl


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay deterministic supplement policy on saved Agent decisions")
    parser.add_argument("--decisions", type=Path, default=ROOT / "results/e7_adaptive_decisions.jsonl")
    parser.add_argument("--config", type=Path, default=ROOT / "config/optimized.yaml")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/comparisons/adaptive_policy_replay.json")
    args = parser.parse_args()
    config = load_yaml(args.config)
    rows = read_jsonl(args.decisions)
    before = 0
    after = 0
    reasons = Counter()
    examples = []
    for row in rows:
        original = row["decision"]
        before += original.get("action") == "supplementary_search"
        decision, diagnostics = enforce_supplement_policy(original, row.get("query", ""), config)
        after += decision.get("action") == "supplementary_search"
        if original.get("action") == "supplementary_search" and decision.get("action") == "finish":
            for reason in diagnostics.get("blocked_reasons", []):
                reasons[reason] += 1
            if len(examples) < 10:
                examples.append({"query_id": row.get("query_id"), "query": row.get("query"),
                                 "supplemental_query": original.get("search_query"),
                                 "blocked_reasons": diagnostics.get("blocked_reasons", [])})
    summary = {
        "decision_count": len(rows),
        "supplement_before": before,
        "supplement_after_policy": after,
        "blocked_supplements": before - after,
        "trigger_rate_before": before / len(rows) if rows else 0,
        "trigger_rate_after_policy": after / len(rows) if rows else 0,
        "blocked_reason_counts": dict(reasons),
        "examples": examples,
        "candidate_limits": {
            "per_source": config.get("supplement_per_source_limit"),
            "max_new": config.get("max_new_candidates"),
            "max_final": config.get("max_final_candidates"),
        },
        "interpretation": "Decision-only replay. Retrieval/ranking metrics require the missing corpus, indexes and E4 score artifacts.",
    }
    atomic_json(args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
