from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .util import atomic_json


def first(row: dict, names: tuple[str, ...], default=None):
    for name in names:
        if name in row and row[name] is not None: return row[name]
    return default


def normalize_query(row: dict, row_index: int | None = None) -> dict[str, Any]:
    raw_qid = first(row, ("query_id", "id", "qid"))
    # LitSearch query/full has no explicit query ID. Its immutable dataset order plus
    # query_set forms a stable, auditable identifier and is recorded in the manifest.
    qid = str(raw_qid) if raw_qid is not None else f"{row.get('query_set','query')}:{row_index:04d}"
    text = str(first(row, ("query", "text", "question"), ""))
    raw = first(row, ("corpusids", "corpus_id", "gold_ids", "relevant_ids", "paper_ids"), [])
    if isinstance(raw, str): raw = [raw]
    gains = first(row, ("relevance", "scores", "gains"), None)
    if isinstance(gains, list) and len(gains) == len(raw): gain_map = {str(i): float(g) for i, g in zip(raw, gains)}
    elif isinstance(gains, dict): gain_map = {str(k): float(v) for k, v in gains.items()}
    else: gain_map = {str(i): 1.0 for i in raw}
    return {"query_id": qid, "query": text, "gold_ids": [str(i) for i in raw], "gains": gain_map}


def normalize_corpus(row: dict) -> dict[str, str]:
    return {"paper_id": str(first(row, ("corpusid", "corpus_id", "paper_id", "id", "doc_id"))),
            "title": str(first(row, ("title",), "") or ""),
            "abstract": str(first(row, ("abstract", "text", "contents"), "") or "")}


def load_litsearch(config: dict):
    from datasets import load_dataset
    q = load_dataset(config["dataset_name"], config["query_config"], split=config.get("split", "full"))
    c = load_dataset(config["dataset_name"], config["corpus_config"], split=config.get("split", "full"))
    return [normalize_query(x, i) for i, x in enumerate(q)], [normalize_corpus(x) for x in c], {
        "query_fingerprint": getattr(q, "_fingerprint", None), "corpus_fingerprint": getattr(c, "_fingerprint", None),
        "query_features": str(q.features), "corpus_features": str(c.features),
        "query_id_rule": "existing ID, otherwise query_set:zero-padded-original-row-index"}


def create_splits(queries: list[dict], corpus_ids: set[str], out_dir: str | Path, seed=42, test_size=200, dataset_meta=None):
    valid=[]; empty=[]; missing={}
    for q in queries:
        mapped=[x for x in q["gold_ids"] if x in corpus_ids]
        missing[q["query_id"]]=len(q["gold_ids"])-len(mapped)
        x={**q,"gold_ids":mapped,"gains":{k:v for k,v in q.get("gains",{}).items() if k in mapped}}
        (valid if mapped else empty).append(x)
    if len(valid) < test_size: raise ValueError(f"only {len(valid)} valid queries, cannot sample {test_size}")
    shuffled=valid[:]; random.Random(seed).shuffle(shuffled); test=shuffled[:test_size]; dev=shuffled[test_size:]
    out=Path(out_dir); atomic_json(out/"test_200.json",test); atomic_json(out/"dev.json",dev)
    manifest={"seed":seed,"method":"filter mapped non-empty gold, then random.Random(seed).shuffle and first N",
        "requested_test_size":test_size,"test_size":len(test),"dev_size":len(dev),"empty_gold_or_unmapped":len(empty),
        "missing_gold_total":sum(missing.values()),"missing_gold_by_query":missing,"dataset":dataset_meta or {}}
    atomic_json(out/"split_manifest.json",manifest); return test,dev,manifest


def load_json(path):
    with open(path,encoding="utf-8") as f: return json.load(f)
