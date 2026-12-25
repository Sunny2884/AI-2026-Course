import json
from literature_agent.litsearch import create_splits, normalize_corpus, normalize_query

def test_split_reproducible_and_mapping(tmp_path):
    q=[{"query_id":str(i),"query":"q","gold_ids":[str(i)],"gains":{str(i):1}} for i in range(5)]
    test,dev,m=create_splits(q,{"0","1","2","3"},tmp_path,42,2,{"v":"x"})
    assert [x["query_id"] for x in test]==["2","1"]
    assert len(dev)==2 and m["empty_gold_or_unmapped"]==1
    assert json.loads((tmp_path/"test_200.json").read_text())==test

def test_real_litsearch_field_aliases():
    q=normalize_query({"query_set":"inline_acl","query":"hello","corpusids":[123]},7)
    c=normalize_corpus({"corpusid":123,"title":"T","abstract":"A"})
    assert q["query_id"]=="inline_acl:0007" and q["gold_ids"]==["123"]
    assert c["paper_id"]=="123"
