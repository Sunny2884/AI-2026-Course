from literature_agent.bm25 import BM25Index, tokenize

def test_bm25_order_and_tie_break():
    idx=BM25Index.build([("b","cat dog"),("a","cat"),("c","fish")])
    out=idx.search("cat",3)
    assert out[0][0]=="a"
    assert out[-1][0]=="c"
    assert tokenize("LLM-based, 2024!")==["llm","based","2024"]
