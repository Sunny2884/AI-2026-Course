"""Generate an auditable E4/E6 decision-agent case report from saved artifacts."""
import csv,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def jl(path): return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def main():
    queries={x["query_id"]:x for x in json.loads((ROOT/"data/splits/test_200.json").read_text())}
    corpus={x["paper_id"]:x for x in json.loads((ROOT/"data/litsearch/corpus.json").read_text())}
    decisions={x["query_id"]:x for x in jl(ROOT/"results/hybrid_decisions.jsonl")}
    e4={x["query_id"]:x for x in jl(ROOT/"results/e4_hybrid_bge/scores.jsonl")}
    e5={x["query_id"]:x for x in jl(ROOT/"results/e5_hybrid_task_bge/scores.jsonl")}
    e6={x["query_id"]:x for x in jl(ROOT/"results/e6_hybrid_decision/strategy_results.jsonl")}
    changes=list(csv.DictReader(open(ROOT/"results/comparisons/e4_e6_per_query_changes.csv",encoding="utf-8")))
    improved=sorted((x for x in changes if float(x["E6_minus_E4_ndcg"])>0),key=lambda x:-float(x["E6_minus_E4_ndcg"]))
    harmed=sorted((x for x in changes if float(x["E6_minus_E4_ndcg"])<0),key=lambda x:float(x["E6_minus_E4_ndcg"]))
    lines=["# E4 与 E6 决策 Agent 案例分析","",
        f"- 改善 {len(improved)} 条，下降 {len(harmed)} 条，不变 {len(changes)-len(improved)-len(harmed)} 条。",
        "- 案例按 nDCG@5 差值自动选择；Gold 仅用于运行后解释。","","## 改善案例",""]
    for row in improved[:5]: lines+=case(row,queries,corpus,decisions,e4,e5,e6)
    lines += ["## 下降案例",""]
    for row in harmed[:5]: lines+=case(row,queries,corpus,decisions,e4,e5,e6)
    (ROOT/"results/comparisons/e4_e6_case_analysis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def case(row,queries,corpus,decisions,e4,e5,e6):
    qid=row["query_id"]; d=decisions[qid]["decision"]; gold=set(queries[qid]["gold_ids"])
    r4={x["paper_id"]:x["bge_rank"] for x in e4[qid]["papers"]}; r5={x["paper_id"]:x["bge_rank"] for x in e5[qid]["papers"]}
    notes=[]
    for pid in sorted(gold,key=lambda x:r4.get(x,999)):
        if pid in r4:
            notes.append(f"  - Gold `{pid}`：E4 rank={r4[pid]}，增强 BGE rank={r5[pid]}；{corpus.get(pid,{}).get('title','未知标题')}")
    return [f"### {qid}","",queries[qid]["query"],"",
        f"- 策略：{e6[qid]['strategy']}；nDCG@5 {float(row['E4_ndcg@5']):.6f} → {float(row['E6_ndcg@5']):.6f}（{float(row['E6_minus_E4_ndcg']):+.6f}）",
        f"- core_topic：{d['core_topic']}",f"- research_focus：{d['research_focus']}",
        f"- refined_query：{d['refined_query']}",f"- 实际增强 BGE 输入：{e5[qid]['scoring_query']}",*notes,""]

if __name__=="__main__": main()
