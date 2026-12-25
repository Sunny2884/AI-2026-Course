import math
import pytest
from literature_agent.evaluation import query_metrics, summarize

def test_metrics_binary():
    m=query_metrics(["x","a","b","c","d","z"],{"a","d"})
    assert m["recall@5"]==1
    assert m["hit@5"]==1
    assert m["mrr@5"]==.5
    expected=(1/math.log2(3)+1/math.log2(6))/(1+1/math.log2(3))
    assert m["ndcg@5"]==pytest.approx(expected)
    assert m["recall@50"]==1

def test_no_hit_and_empty_gold():
    m=query_metrics(["x"],{"a"}); assert all(m[k]==0 for k in ("recall@5","hit@5","mrr@5","ndcg@5","recall@50"))
    with pytest.raises(ValueError): query_metrics(["x"],set())

def test_summary_discloses_excluded():
    rows=[{"recall@5":1,"hit@5":1,"mrr@5":1,"ndcg@5":1,"recall@50":1,"elapsed_seconds":2,"retrieval_seconds":3,"fallback":False,"excluded":False},{"excluded":True}]
    s=summarize(rows); assert s["valid_query_count"]==1 and s["excluded_empty_gold"]==1
    assert s["average_seconds"]==5 and s["average_retrieval_seconds"]==3
