"""Prepare training-only SFT examples for the stop-action critic.

Run the initial, reference, critique, and finalize stages in separate processes so the
Qwen generator and CLM critic never occupy the same four GPUs. Training gold
answers select examples, but never enter the critique prompt.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from eval.stop_policy import build_stop_messages, parse_stop_action
from train.grpo_stop import extraction_messages, format_contexts
from train.stop_reward import answer_quality, extract_final_answer, normalize_answer

SPECULATIVE = re.compile(r"\b(?:domain knowledge|general knowledge|not exhaustive|outside (?:the )?documents|alternative possibilities|speculat\w*|guess\w*)\b", re.I)
UNSUPPORTED = re.compile(r"\b(?:general knowledge|outside (?:the )?(?:given |provided )?documents|no (?:relevant )?documents|cannot (?:be )?determine|not enough information)\b", re.I)


def evidence_supported(source_row: dict, contexts: str, n_docs: int) -> bool:
    """Conservative lexical gate for evidence available to the inference prompt."""
    rationale = str(source_row.get("rationale") or "")
    if UNSUPPORTED.search(rationale):
        return False
    aliases = [normalize_answer(x) for x in gold_aliases(source_row)]
    if any(x in {"yes", "no"} for x in aliases):
        cited = {int(x) for x in re.findall(r"\bdocument\s+(\d+)\b", rationale, re.I)}
        return len([x for x in cited if 1 <= x <= n_docs]) >= 2
    normalized_context = normalize_answer(contexts)
    return any(answer and f" {answer} " in f" {normalized_context} " for answer in aliases)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def gold_aliases(row: dict) -> list[str]:
    value = row["answers"]
    return [value] if isinstance(value, str) else [str(item) for item in value]


def score(answer: str | None, row: dict) -> int | None:
    if not answer or not normalize_answer(answer):
        return None
    if normalize_answer(answer) in {"unknown", "no answer", "cannot determine", "insufficient information"}:
        return None
    return answer_quality(answer, gold_aliases(row))


def engine(model_path: str):
    from vllm import LLM
    return LLM(model=model_path, tensor_parallel_size=4, max_model_len=8192,
               dtype="bfloat16", seed=42)


def generate(model, prompts: list[list[dict]], *, max_tokens: int,
             temperature: float = 0.0, top_p: float = 1.0, n: int = 1) -> list[list[str]]:
    from vllm import SamplingParams
    if not prompts:
        return []
    params = SamplingParams(temperature=temperature, top_p=top_p,
                            max_tokens=max_tokens, n=n)
    return [[choice.text.strip() for choice in result.outputs]
            for result in model.chat(prompts, params)]


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if "test" in Path(config["source_data"]).stem.casefold():
        raise ValueError("Refusing to prepare SFT data from a test split")
    if config["sample_size"] < 1 or config["critique_candidates"] < 1:
        raise ValueError("sample_size and critique_candidates must be positive")
    return config


def source_index(state: dict, config: dict, source_size: int) -> int:
    if "source_index" in state:
        return state["source_index"]
    # Compatibility with initial states saved by the first smoke run.
    selected = random.Random(config["seed"]).sample(range(source_size), min(config["sample_size"], source_size))
    return selected[state["qid"]]


def initial(config: dict, work_dir: Path) -> None:
    from eval.data_prompt import RationalePromptTemplate

    work_dir.mkdir(parents=True, exist_ok=False)
    source = read_jsonl(Path(config["source_data"]))
    rng = random.Random(config["seed"])
    selected = rng.sample(list(enumerate(source)), min(config["sample_size"], len(source)))
    source_ids = [index for index, _ in selected]
    selected = [row for _, row in selected]
    template = RationalePromptTemplate({
        "framework": "vllm", "generator_max_input_len": 8192,
        "generator_model_path": config["generator_model"],
    })
    contexts = [format_contexts(row, config["n_docs"]) for row in selected]
    prompts = [template.get_string(query=str(row["question"]), text=context)
               for row, context in zip(selected, contexts)]
    model = engine(config["generator_model"])
    rationales = generate(model, prompts, max_tokens=config["max_initial_tokens"],
                          temperature=0.7, top_p=0.8)
    answers = [extract_final_answer(values[0]) for values in rationales]
    missing = [index for index, answer in enumerate(answers) if answer is None]
    extraction_prompts = [extraction_messages(str(selected[index]["question"]),
                                              rationales[index][0]) for index in missing]
    extracted = generate(model, extraction_prompts, max_tokens=48)
    for index, values in zip(missing, extracted):
        answers[index] = extract_final_answer(values[0])
    rows = []
    for index, (source_row, context, values, answer) in enumerate(zip(selected, contexts, rationales, answers)):
        rationale = values[0]
        if not rationale:
            continue
        row = {"qid": index, "source_index": source_ids[index], "question": source_row["question"],
               "answers": gold_aliases(source_row), "contexts": context,
               "rationale": rationale, "current_answer": answer}
        row["current_quality"] = score(answer, row)
        rows.append(row)
    write_jsonl(work_dir / "initial.jsonl", rows)
    print(json.dumps({"stage": "initial", "selected": len(selected), "usable": len(rows),
                      "scorable": sum(row["current_quality"] is not None for row in rows)}, indent=2))


def reference(config: dict, work_dir: Path) -> None:
    """Extract the reference's concluded answer without showing the gold label."""
    states = read_jsonl(work_dir / "initial.jsonl")
    source = read_jsonl(Path(config["source_data"]))
    eligible = [(state, source[source_index(state, config, len(source))]) for state in states]
    eligible = [(state, row) for state, row in eligible
                if evidence_supported(row, state["contexts"], config["n_docs"])]
    prompts = [extraction_messages(state["question"], str(row["rationale"]))
               for state, row in eligible]
    model = engine(config["generator_model"])
    generated = generate(model, prompts, max_tokens=48)
    results = []
    for (state, row), values in zip(eligible, generated):
        answer = extract_final_answer(values[0])
        results.append({"qid": state["qid"], "reference_answer": answer,
                        "reference_quality": score(answer, row)})
    write_jsonl(work_dir / "references.jsonl", results)
    print(json.dumps({"stage": "reference", "evidence_candidates": len(eligible),
                      "correct_conclusions": sum(row["reference_quality"] == 1 for row in results)}, indent=2))


def critique(config: dict, work_dir: Path) -> None:
    rows = read_jsonl(work_dir / "initial.jsonl")
    references = {row["qid"]: row for row in read_jsonl(work_dir / "references.jsonl")}
    candidates = [row for row in rows if row["current_quality"] != 1
                  and references.get(row["qid"], {}).get("reference_quality") == 1]
    prompts = []
    for row in candidates:
        system = build_stop_messages(row["question"], row["contexts"], row["rationale"],
                                     iteration=1, max_iterations=3)[0]
        prompts.append([system, {"role": "user", "content": (
            f"Current rationale: {row['rationale']}\n"
            "Identify one concrete, evidence-grounded flaw that could change the final answer "
            "if revised. Start with [Bad], then give a specific critique that the revision model "
            "can act on. Do not write a revised answer or claim to know the gold answer."
        )}])
    model = engine(config["critic_model"])
    generations = generate(model, prompts, max_tokens=config["max_action_tokens"],
                           temperature=0.8, top_p=0.95, n=config["critique_candidates"])
    output = []
    for row, values in zip(candidates, generations):
        critiques = []
        for value in values:
            action, text = parse_stop_action(value)
            if action == "continue" and 25 <= len(text) <= 800 and not SPECULATIVE.search(text):
                critiques.append(text)
        output.append({"qid": row["qid"], "critiques": list(dict.fromkeys(critiques))})
    write_jsonl(work_dir / "critiques.jsonl", output)
    print(json.dumps({"stage": "critique", "wrong_states": len(candidates),
                      "with_valid_critiques": sum(bool(row["critiques"]) for row in output),
                      "total_candidates": sum(len(row["critiques"]) for row in output)}, indent=2))


def finalize(config: dict, work_dir: Path) -> None:
    states = read_jsonl(work_dir / "initial.jsonl")
    source = read_jsonl(Path(config["source_data"]))
    references = {row["qid"]: row for row in read_jsonl(work_dir / "references.jsonl")}
    critiques = {row["qid"]: row["critiques"] for row in read_jsonl(work_dir / "critiques.jsonl")}
    examples_by_qid = {}
    skipped = 0
    for state in states:
        qid = state["qid"]
        reference = source[source_index(state, config, len(source))]
        verified_reference = references.get(qid, {}).get("reference_quality") == 1
        if not verified_reference and state["current_quality"] != 1:
            skipped += 1
            continue
        # The reference is training-only. It supplies a positive stop state;
        # the model must still infer the action from the rationale and contexts.
        examples_by_qid[qid] = []
        if verified_reference:
            examples_by_qid[qid].append({
                "qid": qid, "label": "good",
                "messages": build_stop_messages(state["question"], state["contexts"], str(reference["rationale"]),
                                                iteration=1, max_iterations=3),
                "target": "[Good] The current answer should be accepted without another revision.",
            })
        if state["current_quality"] == 1:
            examples_by_qid[qid].append({
                "qid": qid, "label": "good",
                "messages": build_stop_messages(state["question"], state["contexts"], state["rationale"],
                                                iteration=1, max_iterations=3),
                "target": "[Good] The current answer should be accepted without another revision.",
            })
        elif verified_reference and critiques.get(qid):
            examples_by_qid[qid].append({
                "qid": qid, "label": "bad",
                "messages": build_stop_messages(state["question"], state["contexts"],
                                                state["rationale"], iteration=1, max_iterations=3),
                "target": "[Bad] " + critiques[qid][0],
            })
    positive_qids = [qid for qid, rows in examples_by_qid.items() if any(r["label"] == "bad" for r in rows)]
    good_qids = [qid for qid in examples_by_qid if qid not in positive_qids]
    if len(positive_qids) < config["min_improvements"]:
        raise ValueError(f"Only {len(positive_qids)} usable continue examples; increase sample_size")
    rng = random.Random(config["seed"])
    validation_qids = set()
    for group in (positive_qids, good_qids):
        rng.shuffle(group)
        validation_qids.update(group[:max(1, round(len(group) * 0.1))])
    train = [row for qid, rows in examples_by_qid.items() if qid not in validation_qids for row in rows]
    validation = [row for qid, rows in examples_by_qid.items() if qid in validation_qids for row in rows]
    original_train = len(train)
    bad_rows = [row for row in train if row["label"] == "bad"]
    good_count = len(train) - len(bad_rows)
    desired_bad = math.ceil(0.3 * good_count / 0.7)
    extra = min(max(0, desired_bad - len(bad_rows)), 2 * len(bad_rows))
    train.extend(bad_rows[index % len(bad_rows)].copy() for index in range(extra))
    rng.shuffle(train)
    rng.shuffle(validation)
    write_jsonl(work_dir / "train.jsonl", train)
    write_jsonl(work_dir / "validation.jsonl", validation)
    summary = {"source": config["source_data"], "sampled_initial_states": len(states),
               "usable_continue_questions": len(positive_qids), "skipped_unverified_references": skipped,
               "train_unique_rows": original_train, "train": len(train), "validation": len(validation),
               "train_labels": dict(Counter(row["label"] for row in train)),
               "validation_labels": dict(Counter(row["label"] for row in validation)),
               "label_source": "extracted reference conclusion equals training gold; generated 7B answer/abstention; no observed revision gain claim",
               "gold_used_for_offline_selection": True,
               "gold_answer_field_inserted_into_generation_prompts": False,
               "candidate_critiques_per_wrong_state": config["critique_candidates"]}
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("initial", "reference", "critique", "finalize"), required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    globals()[args.stage](config, args.work_dir)


if __name__ == "__main__":
    main()
