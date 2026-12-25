"""Prepare the downloaded CriticRAG training files for this repository.

The downloaded dataset stores retrieved contexts and an initial rationale in
``<dataset>/train.json``.  The legacy generation scripts expect a JSON-lines
file named ``train_2k_noisy.json`` or ``train_2k_class.json`` and a coarse
context class in the range 0..5.  This module performs that deterministic
conversion without loading a language model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


DEFAULT_DATASETS = (
    "PopQA",
    "TriviaQA",
    "NaturalQuestions",
    "2WikiMultiHopQA",
    "ASQA",
)


def load_source_records(data_root: str | Path, dataset_name: str, max_samples: int = 2000) -> list[dict]:
    source_path = Path(data_root) / dataset_name / "train.json"
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing source dataset: {source_path}")

    records = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {source_path}")
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")
    return records[:max_samples]


def context_class(record: dict, top_k: int = 5) -> int:
    """Return the number of answer-bearing documents among the top-k contexts."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    contexts = record.get("ctxs", [])[:top_k]
    return sum(bool(context.get("has_answer", False)) for context in contexts)


def build_training_record(record: dict, top_k: int = 5) -> dict:
    required = ("question", "answers", "rationale", "ctxs")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"Training record is missing fields: {missing}")

    result = dict(record)
    result["ctxs"] = list(record["ctxs"])
    result["class"] = context_class(record, top_k=top_k)
    return result


def write_prepared_dataset(
    data_root: str | Path,
    output_root: str | Path,
    dataset_name: str,
    max_samples: int = 2000,
    top_k: int = 5,
) -> Path:
    records = load_source_records(data_root, dataset_name, max_samples=max_samples)
    prepared = [build_training_record(record, top_k=top_k) for record in records]

    dataset_dir = Path(output_root) / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    filename = "train_2k_class.json" if dataset_name == "ASQA" else "train_2k_noisy.json"
    output_path = dataset_dir / filename
    with output_path.open("w", encoding="utf-8") as stream:
        for record in prepared:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def prepare_all(
    data_root: str | Path,
    output_root: str | Path,
    datasets: Iterable[str] = DEFAULT_DATASETS,
    max_samples: int = 2000,
    top_k: int = 5,
) -> list[Path]:
    return [
        write_prepared_dataset(data_root, output_root, dataset_name, max_samples, top_k)
        for dataset_name in datasets
    ]


def rationale_supports_answers(answers, rationale):
    import re
    import string
    normalize = lambda value: re.sub(r'\s+', ' ', value.lower().translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))).strip()
    normalized = normalize(rationale)
    return any(normalize(answer) in normalized for answer in answers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", required=True, help="Directory containing dataset/*/train.json")
    parser.add_argument("--output_root", required=True, help="Directory for train_2k_*.json files")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    for path in prepare_all(args.data_root, args.output_root, datasets, args.max_samples, args.top_k):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
