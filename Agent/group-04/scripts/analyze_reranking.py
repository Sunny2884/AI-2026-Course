"""Create auditable E2/E3 case analysis from saved predictions and scores."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def jsonl(path): return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def main():
    queries={x["query_id"]:x for x in json.loads((ROOT/"data/splits/test_200.json").read_text())}
    corpus={x["paper_id"]:x for x in json.loads((ROOT/"data/litsearch/corpus.json").read_text())}
    changes=list(csv.DictReader(open(ROOT/"results/comparisons/per_query_rank_changes.csv",encoding="utf-8")))
    e2={x["query_id"]:x for x in jsonl(ROOT/"results/e2_bge/bge_scores.jsonl")}
    e3={x["query_id"]:x for x in jsonl(ROOT/"results/e3_bge_llama/joint_scores.jsonl")}
    pred3={x["query_id"]:x for x in jsonl(ROOT/"results/e3_bge_llama/predictions.jsonl")}
    improved=sorted((x for x in changes if float(x["E3_minus_E2_ndcg"])>0),key=lambda x:-float(x["E3_minus_E2_ndcg"]))
    harmed=sorted((x for x in changes if float(x["E3_minus_E2_ndcg"])<0),key=lambda x:float(x["E3_minus_E2_ndcg"]))
    lines=["# E2/E3 典型案例分析","",
        f"- E3 相对 E2 改善：{len(improved)} 条；下降：{len(harmed)} 条；不变：{len(changes)-len(improved)-len(harmed)} 条。",
        f"- E3 回退查询：{sum(bool(x['fallback']) for x in pred3.values())}/200。",
        "- 下列案例按 nDCG@5 差值自动排序；Gold 只用于事后分析。","",
        "## 改善最大的案例",""]
    for row in improved[:5]: lines += case(row,queries,corpus,e2,e3,pred3)
    lines += ["## 下降最大的案例",""]
    for row in harmed[:5]: lines += case(row,queries,corpus,e2,e3,pred3)
    (ROOT/"results/comparisons/reranking_case_analysis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def case(row,queries,corpus,e2,e3,pred3):
    qid=row["query_id"]; gold=set(queries[qid]["gold_ids"])
    bge=e2[qid]["papers"]; llama=e3[qid]["llama_ranked_top15"]
    bge_rank={x["paper_id"]:x["bge_rank"] for x in bge}
    llama_rank={x["paper_id"]:x["final_rank"] for x in llama}
    notes=[]
    for pid in sorted(gold,key=lambda x:bge_rank.get(x,999)):
        if pid not in bge_rank: continue
        item=next((x for x in llama if x["paper_id"]==pid),None)
        title=corpus.get(pid,{}).get("title","未知标题")
        notes.append(f"  - Gold `{pid}`：BGE rank={bge_rank[pid]}，Llama rank={llama_rank.get(pid,'Top-15 外')}；{title}；Llama={item.get('agent_score') if item else '未评分'}，理由={item.get('agent_reason') if item else 'Top-15 外'}")
    return [f"### {qid}","",row["query"],"",
        f"- nDCG@5：E2={float(row['E2_ndcg@5']):.6f}，E3={float(row['E3_ndcg@5']):.6f}，变化={float(row['E3_minus_E2_ndcg']):+.6f}",
        f"- E3 是否回退：{pred3[qid]['fallback']}",*notes,""]

if __name__=="__main__": main()
