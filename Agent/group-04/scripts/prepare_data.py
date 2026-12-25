from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ASSETS={"test_split":"data/splits/test_200.json","corpus":"data/litsearch/corpus.json",
        "bm25_top50":"data/indexes/top50.jsonl","hybrid_top50":"data/indexes/hybrid_top50.jsonl",
        "dense_vectors":"data/indexes/dense/bge_base_en_v1_5.fp16.npy",
        "dense_ids":"data/indexes/dense/bge_base_en_v1_5.ids.json"}

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(); p.add_argument("--write-manifest",action="store_true"); a=p.parse_args()
    rows={}
    for name,rel in ASSETS.items():
        path=ROOT/rel; rows[name]={"path":rel,"exists":path.exists(),"bytes":path.stat().st_size if path.exists() else None,
            "sha256":sha256(path) if path.exists() else None}
    if a.write_manifest:
        out=ROOT/"data/manifests/resources.json"; out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(rows,ensure_ascii=False,indent=2)); return 0 if all(x["exists"] for x in rows.values()) else 2
if __name__=="__main__": raise SystemExit(main())
