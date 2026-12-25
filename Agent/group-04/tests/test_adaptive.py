import json

from literature_agent.adaptive_experiments import _valid_decision, generate_adaptive_decisions
from literature_agent.decision_policy import (enforce_supplement_policy, exact_title_finish,
                                               select_supplemental_candidates)
from literature_agent.models import Paper


def test_adaptive_decision_schema():
    value={"coverage_sufficient":False,"missing_aspect":"evaluation",
           "action":"supplementary_search","search_query":"label order bias evaluation",
           "reason":"The initial set lacks evaluation studies."}
    assert _valid_decision(value)==(True,None)


def test_adaptive_rejects_uncontrolled_query():
    value={"coverage_sufficient":False,"missing_aspect":"x","action":"supplementary_search",
           "search_query":" ".join(["word"]*21),"reason":"x"}
    assert not _valid_decision(value)[0]


def test_adaptive_rejects_inconsistent_action():
    value={"coverage_sufficient":True,"missing_aspect":"evaluation",
           "action":"supplementary_search","search_query":"evaluation benchmark",
           "reason":"Missing evaluation."}
    assert not _valid_decision(value)[0]


def test_redundant_supplement_is_stopped():
    value={"coverage_sufficient":False,"missing_aspect":"evaluation",
           "action":"supplementary_search","search_query":"graph retrieval evaluation",
           "reason":"Missing evaluation."}
    result, diagnostics=enforce_supplement_policy(value,"graph retrieval evaluation",{})
    assert result["action"]=="finish"
    assert diagnostics["policy_action"]=="finish"


def test_targeted_supplement_is_kept():
    value={"coverage_sufficient":False,"missing_aspect":"robustness",
           "action":"supplementary_search","search_query":"adversarial robustness benchmark",
           "reason":"Missing robustness evaluation."}
    result, diagnostics=enforce_supplement_policy(value,"graph retrieval evaluation",{})
    assert result==value
    assert diagnostics["policy_action"]=="supplementary_search"


def test_exact_title_gate_is_conservative():
    paper=Paper("p1","Graph Retrieval Evaluation",abstract="We evaluate retrieval.")
    decision=exact_title_finish("graph retrieval evaluation",[(paper,9.0)],{})
    assert decision and decision["action"]=="finish"
    assert exact_title_finish("graph retrieval evaluation",[(Paper("p2","Graph Retrieval"),8.0)],{}) is None


def test_supplement_candidates_are_deduplicated_and_capped():
    papers=[Paper("old","old graph paper"),Paper("new-1","robustness benchmark"),
            Paper("new-2","unrelated paper"),Paper("new-3","graph robustness")]
    selected=select_supplemental_candidates("graph retrieval","robustness benchmark",{"old"},papers,2)
    assert len(selected)==2
    assert "old" not in {paper.paper_id for paper in selected}
    assert selected[0].paper_id=="new-1"


def test_offline_exact_title_gate_skips_llm(tmp_path):
    scores=tmp_path/"scores.jsonl"
    scores.write_text(json.dumps({"query_id":"q1","papers":[{"paper_id":"p1","bge_score":9.0}]})+"\n",
                      encoding="utf-8")

    class FakeLLM:
        config={"parallel_prompts":10}
        def json_chat_batch(self,*args):
            raise AssertionError("exact-title gate should skip the LLM")

    output=tmp_path/"decisions.jsonl"
    generate_adaptive_decisions([{"query_id":"q1","query":"graph retrieval evaluation"}],scores,
        [{"paper_id":"p1","title":"Graph Retrieval Evaluation","abstract":"Evaluation evidence."}],
        output,FakeLLM(),{})
    row=json.loads(output.read_text(encoding="utf-8"))
    assert row["decision_source"]=="deterministic_exact_title"
    assert row["decision"]["action"]=="finish"
