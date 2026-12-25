from literature_agent.models import Paper, ParsedTask
import httpx

from literature_agent.sources import Sources, merge_deduplicate

def test_stable_id_priority():
    assert Paper.stable_id(doi="10.X/A",arxiv_id="1")=="doi:10.x/a"
    assert Paper.stable_id(arxiv_id="ArXiv:1234.5")=="arxiv:1234.5"

def test_dedup_only_strong_ids_or_normalized_exact_title():
    a=Paper("a","A Study!",doi="10/x",source_names=["arxiv"],source_ids={"arxiv":"1"})
    b=Paper("b","Different",doi="10/x",source_names=["openalex"],source_ids={"openalex":"2"})
    c=Paper("c","A Study Extended")
    out=merge_deduplicate({"x":[a,b,c]})
    assert len(out)==2 and set(out[0].source_names)=={"arxiv","openalex"}

def test_malformed_invented_filters_are_discarded():
    x=ParsedTask.from_dict({"keywords":[],"expanded_queries":[],"focus_topics":[],"filters":["year:2024"]},"q")
    assert x.filters=={}

def test_429_honors_retry_after_then_succeeds(monkeypatch):
    calls=[]; sleeps=[]
    def fake_get(url, **kwargs):
        calls.append(url)
        request=httpx.Request("GET",url)
        if len(calls)==1:
            response=httpx.Response(429,headers={"Retry-After":"7"},request=request)
        else:
            response=httpx.Response(200,text="ok",request=request)
        return response
    monkeypatch.setattr(httpx,"get",fake_get)
    monkeypatch.setattr("literature_agent.sources.time.sleep",sleeps.append)
    monkeypatch.setattr("literature_agent.sources.random.uniform",lambda _a,_b: 0)
    response=Sources({"request_retries":2,"retry_base_seconds":5})._get("https://example.test")
    assert response.text=="ok" and len(calls)==2 and sleeps==[7.0]


def test_409_rate_conflict_is_retried(monkeypatch):
    calls=[]
    def fake_get(url,**kwargs):
        calls.append(url)
        request=httpx.Request("GET",url)
        response=httpx.Response(409 if len(calls)==1 else 200,text="ok",request=request)
        return response
    monkeypatch.setattr(httpx,"get",fake_get)
    monkeypatch.setattr("literature_agent.sources.time.sleep",lambda _delay:None)
    monkeypatch.setattr("literature_agent.sources.random.uniform",lambda _a,_b:0)
    response=Sources({"request_retries":1,"retry_base_seconds":0})._get("https://example.test")
    assert response.text=="ok" and len(calls)==2


def test_source_with_long_retry_after_does_not_delay_other_sources(monkeypatch):
    calls = []
    sleeps = []

    def rate_limited(url, **kwargs):
        calls.append(url)
        return httpx.Response(429, headers={"Retry-After": "30187"}, request=httpx.Request("GET", url))

    sources = Sources({"sources": ["openalex", "crossref"], "request_retries": 4, "retry_max_seconds": 120})
    paper = Paper("paper-1", "A Paper")
    monkeypatch.setattr(httpx, "get", rate_limited)
    monkeypatch.setattr("literature_agent.sources.time.sleep", sleeps.append)
    monkeypatch.setattr(sources, "crossref", lambda query, limit: [paper])

    groups, errors = sources.search_all("paper", 5)

    assert calls == ["https://api.openalex.org/works"]
    assert sleeps == []
    assert groups == {"openalex": [], "crossref": [paper]}
    assert set(errors) == {"openalex"} and "429" in errors["openalex"]


def test_crossref_mapping_does_not_invent_missing_fulltext(monkeypatch):
    payload={"message":{"items":[{"DOI":"10.1/ABC","title":["A Paper"],
        "author":[{"given":"Ada","family":"Lovelace"}],
        "published":{"date-parts":[[2024,1,2]]},"URL":"https://doi.org/10.1/ABC"}]}}
    request=httpx.Request("GET","https://api.crossref.org/works")
    monkeypatch.setattr(httpx,"get",lambda *a,**k:httpx.Response(200,json=payload,request=request))
    paper=Sources({"request_retries":0}).crossref("paper",5)[0]
    assert paper.paper_id=="doi:10.1/abc"
    assert paper.authors==["Ada Lovelace"] and paper.year==2024
    assert paper.abstract=="" and paper.pdf_url is None


def test_search_records_source_error_before_next_source(tmp_path, monkeypatch):
    from literature_agent.util import read_jsonl

    log_path = tmp_path / "tool_calls.jsonl"
    sources = Sources({"sources": ["openalex", "crossref"]})

    def rate_limited(query, limit):
        raise RuntimeError("429 Too Many Requests")

    def other_source(query, limit):
        events = read_jsonl(log_path)
        assert [event for event in events if event["event"] == "source_error"] == [
            {"event": "source_error", "source": "openalex", "phase": "supplement", "error": "429 Too Many Requests"}]
        assert [event["completed"] for event in events if event["event"] == "progress"] == [0, 1]
        return [Paper("paper-1", "A Paper")]

    monkeypatch.setattr(sources, "openalex", rate_limited)
    monkeypatch.setattr(sources, "crossref", other_source)
    results, errors = sources.search_all("paper", 5, error_log=log_path, phase="supplement")
    assert len(results["crossref"]) == 1 and set(errors) == {"openalex"}
    assert [event["completed"] for event in read_jsonl(log_path) if event["event"] == "progress"] == [0, 1, 2]


def test_source_result_cache_avoids_duplicate_request(tmp_path, monkeypatch):
    calls=[]
    sources=Sources({"sources":["openalex"],"cache_dir":str(tmp_path),
                     "source_cache_ttl_seconds":60})

    def search(query, limit):
        calls.append((query,limit))
        return [Paper("paper-1","Cached paper")]

    monkeypatch.setattr(sources,"openalex",search)
    first,_=sources.search_all("cache query",5)
    second,_=sources.search_all("cache query",5)
    assert calls==[("cache query",5)]
    assert first["openalex"][0].paper_id==second["openalex"][0].paper_id=="paper-1"
