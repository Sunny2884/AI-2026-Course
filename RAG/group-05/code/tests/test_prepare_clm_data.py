import json

from data.prepare_clm_data import build_training_record, context_class, load_source_records


def test_context_class_counts_answerable_documents_from_top_k():
    record = {
        "ctxs": [
            {"has_answer": True},
            {"has_answer": False},
            {"has_answer": True},
        ]
    }

    assert context_class(record, top_k=3) == 2


def test_build_training_record_adds_expected_class_without_changing_rationale():
    source = {
        "question": "What is the answer?",
        "answers": ["yes"],
        "rationale": "The evidence supports yes.",
        "ctxs": [{"title": "Doc", "text": "yes", "score": 1.0, "has_answer": True}],
    }

    result = build_training_record(source, top_k=1)

    assert result["question"] == source["question"]
    assert result["answers"] == source["answers"]
    assert result["rationale"] == source["rationale"]
    assert result["class"] == 1
    assert result["ctxs"] == source["ctxs"]


def test_load_source_records_limits_each_dataset_to_requested_samples(tmp_path):
    dataset_dir = tmp_path / "PopQA"
    dataset_dir.mkdir()
    source = [
        {"question": f"q{i}", "answers": ["a"], "rationale": "r", "ctxs": []}
        for i in range(3)
    ]
    (dataset_dir / "train.json").write_text(json.dumps(source), encoding="utf-8")

    records = load_source_records(tmp_path, "PopQA", max_samples=2)

    assert len(records) == 2
    assert records[0]["question"] == "q0"
