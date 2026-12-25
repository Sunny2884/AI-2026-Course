"""Prepare training-only stop-action SFT examples from aligned critic data."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from eval.stop_policy import build_stop_messages
from train.grpo_stop import format_contexts


ERROR_SECTION = re.compile(r"errors? and hallucinations? of the weak rationale", re.I)
SECTION = re.compile(r"^\s*\*\*[^*]+\*\*\s*$")
BULLET = re.compile(r"^\s*(?:\d+[.)]|[-*])\s*")
FORBIDDEN = re.compile(r"\b(?:gold rationale|ground truth|gold answer|correct answer)\b", re.I)
FALLBACK = "[Bad] The current rationale does not establish its answer from the cited documents. Check the relevant entities and evidence before revising the answer."
GOOD = "[Good] The current rationale answers the question; accept it without another revision."


def extract_error_critique(value: str) -> str | None:
    lines = str(value or "").splitlines()
    start = next((i + 1 for i, line in enumerate(lines) if ERROR_SECTION.search(line)), None)
    if start is None:
        return None
    for line in lines[start:]:
        if SECTION.match(line):
            break
        line = BULLET.sub("", line).strip(" *\t")
        if len(line) < 45 or FORBIDDEN.search(line):
            continue
        line = re.split(r"(?<=[.!?])\s+", line, maxsplit=2)[0]
        if len(line) >= 40:
            return line[:400].rstrip(". ") + "."
    return None


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare(source_dir: Path, output_dir: Path, seed: int = 42) -> dict:
    states = read_jsonl(source_dir / "train_grpo.jsonl")
    critiques = read_jsonl(source_dir / "train_critic_rationale_2k_3b_contrast05b_nolabel_gold.json")
    originals = read_jsonl(source_dir / "train_rationale_2k_05b.json")
    labels = np.load(source_dir / "train_rationale_2k_05b_correct.npy")
    if not len(states) == len(critiques) == len(originals) == len(labels):
        raise ValueError("Training states, critiques, rationales and labels are not aligned")
    rows = []
    fallback_count = 0
    for index, (state, critique_row, original, correct) in enumerate(zip(states, critiques, originals, labels)):
        if int(critique_row["qid"]) != index or int(original["qid"]) != index:
            raise ValueError(f"qid mismatch at row {index}")
        rationale = str(state.get("current_answer") or "").strip()
        if rationale != str(original["rationale"]).strip():
            raise ValueError(f"current_answer does not match labeled rationale at row {index}")
        critique = extract_error_critique(critique_row["critiques"])
        if not int(correct) and critique is None:
            fallback_count += 1
        target = GOOD if int(correct) else ("[Bad] " + critique if critique else FALLBACK)
        rows.append({"qid": index, "label": "good" if int(correct) else "bad",
                     "messages": build_stop_messages(str(state["question"]), format_contexts(state, 5),
                                                     rationale, iteration=1 + index % 3, max_iterations=3),
                     "target": target})
    rng = random.Random(seed)
    groups = [[row for row in rows if row["label"] == label] for label in ("good", "bad")]
    train, validation = [], []
    for group in groups:
        rng.shuffle(group)
        n_val = max(1, round(len(group) * 0.1))
        validation.extend(group[:n_val])
        train.extend(group[n_val:])
    rng.shuffle(train)
    rng.shuffle(validation)
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, group in (("train", train), ("validation", validation)):
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in group:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"source": str(source_dir), "train": len(train), "validation": len(validation),
               "train_labels": dict(Counter(row["label"] for row in train)),
               "validation_labels": dict(Counter(row["label"] for row in validation)),
               "bad_fallbacks": fallback_count,
               "label_source": "training-only 0.5B rationale correctness labels"}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("evaluation/CriticRAG/dataset/2WikiMultiHopQA"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
