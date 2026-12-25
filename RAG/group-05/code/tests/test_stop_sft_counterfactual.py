"""SFT examples use verified training references and grouped splits."""

import json

from train.prepare_stop_sft_counterfactual import finalize, read_jsonl, write_jsonl, evidence_supported


def test_finalization_keeps_question_groups(tmp_path):
    assert evidence_supported({"answers": ["Paris"], "rationale": "The answer is Paris."},
                              "Document 1: Paris is the city.", 5)
    assert not evidence_supported({"answers": ["Paris"], "rationale": "The answer is Paris."},
                                  "Document 1: London is the city.", 5)
    source = []
    states = []
    critiques = []
    for qid in range(40):
        source.append({"answers": ["Paris"], "rationale": "Document 1: Paris. Therefore, the answer is Paris."})
        states.append({"qid": qid, "source_index": qid, "question": f"Question {qid}?",
                       "answers": ["Paris"], "contexts": "Document 1: Paris",
                       "rationale": "The answer is London.", "current_quality": 0})
        critiques.append({"qid": qid, "critiques": ["Check the place name against Document 1 before answering."]})
    write_jsonl(tmp_path / "source.jsonl", source)
    work = tmp_path / "work"
    work.mkdir()
    write_jsonl(work / "initial.jsonl", states)
    write_jsonl(work / "references.jsonl", [{"qid": qid, "reference_quality": int(qid < 30)} for qid in range(40)])
    write_jsonl(work / "critiques.jsonl", critiques)
    config = {"source_data": str(tmp_path / "source.jsonl"), "seed": 42,
              "sample_size": 40, "critique_candidates": 1, "min_improvements": 5}
    finalize(config, work)
    train = read_jsonl(work / "train.jsonl")
    validation = read_jsonl(work / "validation.jsonl")
    assert {row["qid"] for row in train}.isdisjoint(row["qid"] for row in validation)
    assert {row["label"] for row in train} == {"good", "bad"}
    summary = json.loads((work / "summary.json").read_text())
    assert summary["usable_continue_questions"] == 30
    assert {row["qid"] for row in train + validation} == set(range(30))
