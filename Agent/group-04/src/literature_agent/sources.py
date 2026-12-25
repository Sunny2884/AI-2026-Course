from __future__ import annotations

import logging
import hashlib
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from urllib.parse import quote

import httpx

from .models import Paper, normalize_title
from .bm25 import BM25Index
from .util import append_jsonl, atomic_json, record_progress

LOG = logging.getLogger(__name__)

class Sources:
    def __init__(self, config):
        self.c = config; self.headers = {"User-Agent": config.get("user_agent", "LiteratureAgent/1.0")}

    def _get(self, url, params=None):
        last = None
        retries = int(self.c.get("request_retries", 4))
        for attempt in range(retries + 1):
            try:
                r = httpx.get(url, params=params, headers=self.headers, timeout=self.c.get("request_timeout_seconds", 30), follow_redirects=True)
                r.raise_for_status(); return r
            except httpx.HTTPStatusError as exc:
                last = exc
                status = exc.response.status_code
                # Retry throttling and transient server failures only. Other 4xx
                # responses normally indicate a request bug and should fail fast.
                retry_statuses = {int(value) for value in self.c.get("retry_statuses", [409, 429])}
                if attempt >= retries or (status not in retry_statuses and status < 500):
                    break
                retry_after = exc.response.headers.get("Retry-After")
                try:
                    server_delay = float(retry_after) if retry_after is not None else 0.0
                except ValueError:
                    server_delay = 0.0
                base = float(self.c.get("retry_base_seconds", 5))
                cap = float(self.c.get("retry_max_seconds", 120))
                if server_delay > cap:
                    LOG.warning("http_retry_skipped status=%s retry_after=%.1fs cap=%.1fs url=%s",
                                status, server_delay, cap, url)
                    break
                delay = max(server_delay, min(base * (3 ** attempt), cap))
                jitter = random.uniform(0, min(delay * 0.1, 3.0))
                delay = min(delay + jitter, cap)
                LOG.warning("http_retry status=%s attempt=%s/%s delay=%.1fs url=%s",
                            status, attempt + 1, retries, delay, url)
                time.sleep(delay)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = exc
                if attempt >= retries:
                    break
                base = float(self.c.get("retry_base_seconds", 5))
                cap = float(self.c.get("retry_max_seconds", 120))
                delay = min(base * (2 ** attempt), cap)
                time.sleep(delay + random.uniform(0, min(delay * 0.1, 3.0)))
        raise RuntimeError(str(last))

    def _cache_path(self, source: str, query: str, limit: int) -> Path | None:
        root = self.c.get("cache_dir")
        ttl = int(self.c.get("source_cache_ttl_seconds", 0))
        if not root or ttl <= 0:
            return None
        # A short content key keeps Windows cache paths below the legacy MAX_PATH limit.
        key = hashlib.sha256(json.dumps([source, query, limit], ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
        return Path(root) / "metadata" / source / f"{key}.json"

    def _read_cache(self, source: str, query: str, limit: int) -> list[Paper] | None:
        path = self._cache_path(source, query, limit)
        if path is None or not path.is_file():
            return None
        ttl = int(self.c.get("source_cache_ttl_seconds", 0))
        if time.time() - path.stat().st_mtime > ttl:
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return [Paper.from_dict(item) for item in value["papers"]]
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def _write_cache(self, source: str, query: str, limit: int, papers: list[Paper]) -> None:
        path = self._cache_path(source, query, limit)
        if path is not None:
            atomic_json(path, {"source": source, "query": query, "limit": limit,
                               "papers": [paper.to_dict() for paper in papers]})

    def arxiv(self, query, limit):
        root = ET.fromstring(self._get("https://export.arxiv.org/api/query", {"search_query": "all:" + query, "start": 0, "max_results": limit}).text)
        ns = {"a":"http://www.w3.org/2005/Atom", "x":"http://arxiv.org/schemas/atom"}; out=[]
        for e in root.findall("a:entry", ns):
            aid=e.findtext("a:id", "", ns).rsplit("/",1)[-1]; title=" ".join(e.findtext("a:title","",ns).split())
            authors=[x.findtext("a:name","",ns) for x in e.findall("a:author",ns)]; pdf=next((x.get("href") for x in e.findall("a:link",ns) if x.get("title")=="pdf"),None)
            out.append(Paper(Paper.stable_id(arxiv_id=aid),title," ".join(e.findtext("a:summary","",ns).split()),authors,int(e.findtext("a:published","0000",ns)[:4]),arxiv_id=aid,source_ids={"arxiv":aid},source_names=["arxiv"],url=e.findtext("a:id","",ns),pdf_url=pdf))
        return out

    def semantic_scholar(self, query, limit):
        fields="paperId,title,abstract,authors,year,externalIds,url,openAccessPdf"
        data=self._get("https://api.semanticscholar.org/graph/v1/paper/search",{"query":query,"limit":min(limit,100),"fields":fields}).json().get("data",[]); out=[]
        for x in data:
            ext=x.get("externalIds") or {}; doi=ext.get("DOI"); aid=ext.get("ArXiv"); sid=x["paperId"]
            out.append(Paper(Paper.stable_id(doi=doi,arxiv_id=aid,source="s2",source_id=sid),x.get("title") or "",x.get("abstract") or "",[a.get("name","") for a in x.get("authors",[])],x.get("year"),doi,aid,{"semantic_scholar":sid},["semantic_scholar"],x.get("url"),(x.get("openAccessPdf") or {}).get("url")))
        return out

    def openalex(self, query, limit):
        data=self._get("https://api.openalex.org/works",{"search":query,"per-page":min(limit,200)}).json().get("results",[]); out=[]
        for x in data:
            inv=x.get("abstract_inverted_index") or {}; words=sorted(((pos,w) for w,poses in inv.items() for pos in poses)); abstract=" ".join(w for _,w in words)
            ids=x.get("ids") or {}; doi=(x.get("doi") or "").removeprefix("https://doi.org/") or None; aid=(ids.get("arxiv") or "").rsplit("/",1)[-1] or None; sid=x["id"].rsplit("/",1)[-1]; loc=x.get("best_oa_location") or {}
            out.append(Paper(Paper.stable_id(doi=doi,arxiv_id=aid,source="openalex",source_id=sid),x.get("title") or "",abstract,[a.get("author",{}).get("display_name","") for a in x.get("authorships",[])],x.get("publication_year"),doi,aid,{"openalex":sid},["openalex"],x.get("doi") or x.get("id"),loc.get("pdf_url")))
        return out

    def crossref(self, query, limit):
        """Search Crossref's public scholarly-metadata API.

        Crossref often has no abstract or public PDF, so these fields are kept
        empty rather than inferred. DOI landing pages remain useful for
        deduplication and later open-access resolution.
        """
        params={
            "query.bibliographic": query,
            "rows": min(limit, 1000),
            "select": "DOI,title,abstract,author,published,URL,link,type",
        }
        mailto=self.c.get("crossref_mailto")
        if mailto:
            params["mailto"]=mailto
        items=self._get("https://api.crossref.org/works",params).json().get("message",{}).get("items",[])
        out=[]
        for x in items:
            doi=x.get("DOI")
            title=" ".join((x.get("title") or [""])[0].split())
            if not title:
                continue
            abstract=re.sub(r"<[^>]+>"," ",x.get("abstract") or "")
            abstract=" ".join(abstract.split())
            authors=[]
            for a in x.get("author") or []:
                name=" ".join(p for p in (a.get("given"),a.get("family")) if p)
                if name:
                    authors.append(name)
            parts=(x.get("published") or {}).get("date-parts") or []
            year=parts[0][0] if parts and parts[0] else None
            pdf=next((link.get("URL") for link in x.get("link") or []
                      if "pdf" in (link.get("content-type") or "").lower()),None)
            sid=doi or x.get("URL") or title
            out.append(Paper(Paper.stable_id(doi=doi,source="crossref",source_id=sid),
                title,abstract,authors,year,doi=doi,source_ids={"crossref":sid},
                source_names=["crossref"],url=x.get("URL"),pdf_url=pdf))
        return out

    def search_all(self, query, limit, *, error_log: Path | None = None, phase: str = "initial"):
        names = self.c.get("sources", ["arxiv", "semantic_scholar", "openalex", "crossref"])
        log_lock = Lock()
        completed = 0
        record_progress(error_log, "search_sources", phase=phase, completed=0, total=len(names))

        def fetch(name):
            nonlocal completed
            error = None
            papers = self._read_cache(name, query, limit)
            cache_hit = papers is not None
            if papers is None:
                try:
                    papers = getattr(self, name)(query, limit)
                    self._write_cache(name, query, limit, papers)
                except Exception as exc:
                    error = str(exc)
                    papers = []
                    if error_log is None:
                        LOG.exception("source_failed source=%s", name)
            if error_log is not None:
                with log_lock:
                    if cache_hit:
                        append_jsonl(error_log, [{"event": "source_cache_hit", "source": name,
                                                 "phase": phase, "count": len(papers)}])
                    if error is not None:
                        append_jsonl(error_log, [{"event": "source_error", "source": name,
                                                 "phase": phase, "error": error}])
                    completed += 1
                    record_progress(error_log, "search_sources", phase=phase, completed=completed, total=len(names))
            return name, papers, error

        if self.c.get("parallel_sources") and len(names) > 1:
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                rows = list(pool.map(fetch, names))
        else:
            rows = [fetch(name) for name in names]
        results = {name: papers for name, papers, _ in rows}
        errors = {name: error for name, _, error in rows if error is not None}
        return results, errors


def merge_deduplicate(groups: dict[str,list[Paper]]) -> list[Paper]:
    merged: list[Paper]=[]; by_key={}
    for papers in groups.values():
        for p in papers:
            keys=[x for x in (("doi",(p.doi or "").lower()),("arxiv",(p.arxiv_id or "").lower()),("title",normalize_title(p.title))) if x[1]]
            match=next((by_key[k] for k in keys if k in by_key),None)
            if match is None:
                merged.append(p); match=p
            else:
                match.source_ids.update(p.source_ids); match.source_names=sorted(set(match.source_names+p.source_names))
                for attr in ("abstract","url","pdf_url","doi","arxiv_id"):
                    if not getattr(match,attr): setattr(match,attr,getattr(p,attr))
            for k in keys: by_key[k]=match
    return merged


def search_papers(query: str, config: dict, per_source_limit: int, candidate_limit: int,
                  *, keep_source_order: bool = False, error_log: Path | None = None) -> dict:
    groups, errors = Sources(config).search_all(query, min(max(per_source_limit, 1), 100), error_log=error_log)
    record_progress(error_log, "search_merge")
    papers = merge_deduplicate(groups)
    unique_count = len(papers)
    if papers and not keep_source_order:
        index = BM25Index.build((paper.paper_id, f"{paper.title} {paper.abstract}") for paper in papers)
        by_id = {paper.paper_id: paper for paper in papers}
        papers = []
        for paper_id, score in index.search(query, min(candidate_limit, len(by_id))):
            paper = by_id[paper_id]
            paper.initial_score = score
            papers.append(paper)
    papers = papers[:candidate_limit]
    return {
        "source_counts": {name: len(rows) for name, rows in groups.items()},
        "source_errors": errors,
        "raw_total": sum(map(len, groups.values())),
        "unique_count": unique_count,
        "deduplicated_candidates": len(papers),
        "papers": [paper.to_dict() for paper in papers],
    }
