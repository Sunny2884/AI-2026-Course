"""Build a Kaggle answer-presence submission from complete experiment rationales.

The template is used only for its column names and row IDs. Its answer column is
never read, and gold-answer fields in the experiment result are never used.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result_rows = json.loads(args.result.read_text(encoding="utf-8"))

    # Deliberately retain only template IDs. The template answer values are ignored.
    with args.template.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "answer"]:
            raise ValueError(f"unexpected template columns: {reader.fieldnames}")
        template_ids = [row["id"] for row in reader]

    if len(result_rows) != len(template_ids):
        raise ValueError(
            f"result/template length mismatch: {len(result_rows)} != {len(template_ids)}"
        )
    if len(set(template_ids)) != len(template_ids):
        raise ValueError("template contains duplicate IDs")

    rationales = [str(row.get("rationale", "")).strip() for row in result_rows]
    empty = [index for index, rationale in enumerate(rationales) if not rationale]
    if empty:
        raise ValueError(f"result contains {len(empty)} empty rationales: {empty[:20]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["id", "answer"],
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        writer.writerows(
            {"id": row_id, "answer": rationale}
            for row_id, rationale in zip(template_ids, rationales)
        )

    print(json.dumps({
        "output": str(args.output),
        "rows": len(rationales),
        "empty_answers": 0,
        "answer_source": "experiment rationale only",
        "template_answers_read": False,
    }, indent=2))


if __name__ == "__main__":
    main()
