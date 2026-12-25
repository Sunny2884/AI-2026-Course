"""Local browser interface for literature search and report generation."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "web"
RUNS = ROOT / "reports" / "runs"
sys.path.insert(0, str(ROOT / "src"))

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/experiments": ("experiments.html", "text/html; charset=utf-8"),
    "/experiments.js": ("experiments.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
REPORTS = {
    "report.md": ("综合研究报告.md", "text/markdown; charset=utf-8"),
    "report.docx": ("综合研究报告.docx",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
}
RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
FULLTEXT_ROUTE = re.compile(r"/api/runs/([^/]+)/papers/([^/]+)/fulltext(\.md|/progress)?")
MODES = {"quick", "baseline", "optimized"}
EXPERIMENTS = (
    ("E0", "baseline_bm25", "BM25"),
    ("E1", "baseline_agent", "BM25 + Llama 重排"),
    ("E2", "e2_bge", "BM25 + BGE 重排"),
    ("E3", "e3_bge_llama", "BM25 + BGE 前 15 篇 + Llama"),
    ("E4", "e4_hybrid_bge", "混合检索 + BGE 重排"),
    ("E5", "e5_hybrid_task_bge", "混合检索 + 增强查询 BGE 重排"),
    ("E6", "e6_hybrid_decision", "混合检索 + Agent 选择重排策略"),
    ("E7", "e7_adaptive", "混合检索 + BGE 重排 + 按需补搜"),
    ("E8", "e8_controlled", "受控补搜 Agent（本轮）"),
)
EXPERIMENT_METRICS = (
    "recall@5", "hit@5", "mrr@5", "ndcg@5", "recall@50",
    "average_seconds", "failure_rate", "query_count", "valid_query_count",
)


class RequestError(Exception):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""


def experiment_metrics() -> list[dict]:
    results = []
    for experiment_id, directory, method in EXPERIMENTS:
        stored = read_json(ROOT / "results" / directory / "metrics.json")
        metrics = {key: value for key in EXPERIMENT_METRICS
                   if type(value := stored.get(key)) in (int, float) and math.isfinite(value)}
        if any(key in metrics for key in EXPERIMENT_METRICS[:-2]):
            results.append({"id": experiment_id, "method": method, "metrics": metrics})
    return results


def find_run(run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise RequestError("找不到该任务。", HTTPStatus.NOT_FOUND)
    target = (RUNS / run_id).resolve()
    if target.parent != RUNS.resolve():
        raise RequestError("找不到该任务。", HTTPStatus.NOT_FOUND)
    return target


def report_artifact(run_dir: Path, file_key: str) -> Path | None:
    artifact = (run_dir / REPORTS[file_key][0]).resolve()
    return artifact if artifact.parent == run_dir.resolve() and artifact.is_file() else None


def log_events(run_dir: Path) -> list[dict]:
    events = []
    for line in read_text(run_dir / "tool_calls.jsonl").splitlines():
        try:
            row = json.loads(line)
        except ValueError:  # A worker may still be writing the last line.
            continue
        if row.get("event") == "progress":
            events.append(row)
        elif row.get("event") in {"tool_call", "tool_result", "source_error", "plan_fallback"}:
            events.append({key: row[key] for key in ("event", "tool", "elapsed_seconds", "started_at", "summary",
                                                     "source", "phase", "error")
                           if key in row})
    return events


def latest_progress(events: list[dict], paper_id: str | None = None) -> dict | None:
    snapshot = None
    phase_key = None
    for event in events:
        if event["event"] != "progress" or event.get("conversion_paper") != paper_id:
            continue
        timestamp = event["timestamp"]
        initial = snapshot is None or event["stage"] == "pdf_prepare"
        key = (event["stage"], event.get("phase"), event.get("paper_index"))
        snapshot = {**event, "started_at": timestamp if initial else snapshot["started_at"],
                    "phase_started_at": timestamp if key != phase_key else snapshot["phase_started_at"]}
        phase_key = key
    return snapshot


def paper_note(run_dir: Path, paper_id: str) -> str:
    names = [paper_id.replace(":", "_").replace("/", "_"), re.sub(r"[^A-Za-z0-9_.-]", "_", paper_id)]
    for name in names:
        path = (run_dir / "papers" / name / "summary.md").resolve()
        if path.is_relative_to(run_dir) and path.is_file():
            return read_text(path)
    return ""


def fulltext_directory(run_dir: Path, paper_id: str) -> Path:
    return run_dir / "papers" / ("web-" + sha256(paper_id.encode("utf-8")).hexdigest())


def paper_fulltext(run_dir: Path, paper_id: str) -> Path | None:
    legacy_name = re.sub(r"[^A-Za-z0-9_.-]", "_", paper_id)
    for directory in (fulltext_directory(run_dir, paper_id), run_dir / "papers" / legacy_name):
        if directory.parent != run_dir / "papers" or directory.name in {"", ".", ".."}:
            continue
        path = directory / "fulltext.md"
        if path.is_file() and path.resolve() == path:
            return path
    return None


def search_locally(run_dir: Path, query: str, limit: int):
    from literature_agent.bm25 import tokenize
    from literature_agent.sources import search_papers
    from literature_agent.util import append_jsonl, atomic_json, load_yaml

    config = load_yaml(ROOT / "config" / "online.yaml")
    config.update(request_retries=0, request_timeout_seconds=10, parallel_sources=True)
    atomic_json(run_dir / "task.json", {"original_request": query, "expanded_queries": [query]})
    log = run_dir / "tool_calls.jsonl"
    append_jsonl(log, [{"event": "tool_call", "tool": "direct_source_search"}])
    word_matching = bool(tokenize(query))
    payload = search_papers(query, config, int(config["per_source_limit"]), limit,
                            keep_source_order=not word_matching, error_log=log)
    atomic_json(run_dir / "search_results.json", {
        **payload, "mode": "quick", "word_matching": word_matching,
    })
    append_jsonl(log, [{"event": "tool_result", "tool": "direct_source_search",
                       "summary": {"source_counts": payload["source_counts"]}}])
    if not payload["papers"] and payload["source_errors"]:
        raise RuntimeError("检索没有返回论文。请检查来源状态，或稍后重试。")


def run_cli(args: list[str], selection: dict | None = None):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-B", "-m", "literature_agent.cli", *args],
                            cwd=ROOT, env=env, encoding="utf-8", errors="replace",
                            input=json.dumps(selection, ensure_ascii=False) if selection else None,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        error = lines[-1][:400] if lines else f"后台程序退出，状态码 {result.returncode}。"
        if error.startswith("ModuleNotFoundError:"):
            error = "当前 Python 环境缺少项目依赖。请用已安装项目依赖的环境启动网页。 " + error
        elif "Llama model not found" in error:
            error = "未找到本地 Llama 模型。配置 LLAMA_MODEL_PATH 后，请在同一窗口启动网页。"
        raise RuntimeError(error)


class Workspace:
    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.fulltext_lock = threading.Lock()

    def job_info(self, run_dir: Path) -> dict:
        with self.lock:
            active = self.jobs.get(run_dir.name)
            if active is not None:
                return active.copy()
        job = read_json(run_dir / "web_job.json")
        if job.get("status") == "running":
            job.update(status="failed", error="上次运行因本地服务停止而中断。")
        return job

    def run_info(self, run_dir: Path, job: dict | None = None) -> dict:
        if job is None:
            job = self.job_info(run_dir)
        task = read_json(run_dir / "task.json")
        search = read_json(run_dir / "search_results.json")
        adaptive = read_json(run_dir / "agent_decisions.json")
        ranked = read_json(run_dir / "ranked_top_k.json")
        manifest = read_json(run_dir / "run_manifest.json")
        query = task.get("original_request") or job.get("query") or manifest.get("request") or run_dir.name
        mode = job.get("mode") or manifest.get("mode") or search.get("mode") or ("optimized" if adaptive else "baseline")
        report = any(report_artifact(run_dir, key) for key in REPORTS)
        status = job.get("status")
        if status is None:
            status = "complete" if report or search or ranked else "partial"
        return {"id": run_dir.name, "query": query, "mode": mode, "status": status,
                "kind": job.get("kind") or ("report" if report else "search"), "has_report": report}

    def runs(self) -> list[dict]:
        if not RUNS.is_dir():
            return []
        folders = [p for p in RUNS.iterdir() if p.is_dir() and p.resolve().parent == RUNS.resolve()
                   and RUN_ID.fullmatch(p.name)]
        folders.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return [self.run_info(path) for path in folders]

    def get(self, run_id: str) -> dict:
        run_dir = find_run(run_id)
        if not run_dir.is_dir():
            raise RequestError("找不到该任务。", HTTPStatus.NOT_FOUND)
        job = self.job_info(run_dir)
        info = self.run_info(run_dir, job)
        task = read_json(run_dir / "task.json")
        search = read_json(run_dir / "search_results.json")
        adaptive = read_json(run_dir / "agent_decisions.json")
        manifest = read_json(run_dir / "run_manifest.json")
        ranked = read_json(run_dir / "ranked_top_k.json")
        downloads = read_json(run_dir / "download_manifest.json").get("papers", [])
        download_status = {item["paper"]["paper_id"]: item["status"] for item in downloads}
        notes = read_json(run_dir / "paper_notes_manifest.json")
        # Earlier versions recorded the note manifest as a list.
        if not notes:
            notes = []
            try:
                raw = json.loads(read_text(run_dir / "paper_notes_manifest.json"))
                if isinstance(raw, list):
                    notes = raw
            except ValueError:
                pass
        basis = {item["paper"]["paper_id"]: item.get("basis") for item in notes}
        papers = {}
        ordered = [ranked.get("ranked_candidates"), ranked.get("top_k"), search.get("papers")]
        for group in ordered:
            for paper in group or []:
                papers.setdefault(paper["paper_id"], paper)
        featured = {paper["paper_id"] for paper in ranked.get("top_k", [])}
        visible = list(papers.items())[:job.get("limit")]
        items = [{**paper, "featured": paper_id in featured, "download_status": download_status.get(paper_id),
                  "basis": basis.get(paper_id), "note": paper_note(run_dir, paper_id),
                  "has_fulltext": paper_fulltext(run_dir, paper_id) is not None}
                 for paper_id, paper in visible]
        source = adaptive or search or manifest
        events = log_events(run_dir)
        errors = dict(source.get("source_errors", {}))
        supplement_errors = dict(adaptive.get("supplemental_source_errors", {}))
        for event in events:
            if event["event"] == "source_error":
                target = supplement_errors if event["phase"] == "supplement" else errors
                target[event["source"]] = event["error"]
        artifacts = {key: report_artifact(run_dir, key) for key in REPORTS}
        markdown = artifacts["report.md"]
        progress = latest_progress(events)
        started = job.get("started_at") or next((e["started_at"] for e in events if "started_at" in e), None)
        trace = [event for event in events if event["event"] != "progress"]
        return {**info, "error": job.get("error"), "papers": items, "events": trace,
                "progress": progress, "started_at": started, "finished_at": job.get("finished_at"),
                "paper_count": job.get("limit") if info["kind"] == "report" else None,
                "expanded_queries": task.get("expanded_queries", []),
                "source_counts": source.get("source_counts", {}), "source_errors": errors,
                "raw_total": source.get("raw_total"), "unique_count": source.get("unique_count", source.get("deduplicated_candidates")),
                "supplemental_source_counts": adaptive.get("supplemental_source_counts", {}),
                "supplemental_source_errors": supplement_errors,
                "decision": adaptive.get("decision"), "decision_valid": adaptive.get("decision_valid"),
                "decision_source": adaptive.get("decision_source"),
                "decision_policy": adaptive.get("decision_policy", {}),
                "supplemental_discovered": adaptive.get("supplemental_discovered"),
                "supplemental_selected": adaptive.get("supplemental_selected"),
                "new_count": len(adaptive.get("new_candidate_ids", [])), "final_count": adaptive.get("final_candidate_count"),
                "word_matching": search.get("word_matching", True),
                "report": {key: path is not None for key, path in artifacts.items()},
                "report_text": read_text(markdown) if markdown else ""}

    def run_paper(self, run_id: str, paper_id: str) -> tuple[dict, dict]:
        run = self.get(run_id)
        paper = next((paper for paper in run["papers"] if paper["paper_id"] == paper_id), None)
        if paper is None:
            raise RequestError("这篇论文不在本次结果里。", HTTPStatus.NOT_FOUND)
        return run, paper

    def fulltext_progress(self, run_id: str, paper_id: str) -> dict | None:
        self.run_paper(run_id, paper_id)
        return latest_progress(log_events(find_run(run_id)), paper_id)

    def fulltext(self, run_id: str, paper_id: str, *, convert: bool = False) -> Path:
        run, paper = self.run_paper(run_id, paper_id)
        run_dir = find_run(run_id)
        artifact = paper_fulltext(run_dir, paper_id)
        if artifact:
            return artifact
        if not convert:
            raise RequestError("这篇论文尚未转换为 Markdown。", HTTPStatus.NOT_FOUND)
        if run["status"] == "running":
            raise RequestError("请等待当前任务完成。", HTTPStatus.CONFLICT)
        url = urlsplit(paper.get("pdf_url") or "")
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise RequestError("来源未提供可下载的 PDF。")

        from literature_agent.models import Paper
        from literature_agent.online import download_pdf_markdown
        from literature_agent.util import load_yaml, record_progress

        def progress(stage):
            record_progress(run_dir / "tool_calls.jsonl", stage, conversion_paper=paper_id)

        with self.fulltext_lock:
            artifact = paper_fulltext(run_dir, paper_id)
            if artifact:
                return artifact
            directory = fulltext_directory(run_dir, paper_id)
            if directory.resolve() != directory or (directory / "paper.pdf").is_symlink():
                raise RequestError("无法写入该论文的缓存目录。", HTTPStatus.CONFLICT)
            config = load_yaml(ROOT / "config" / "online.yaml")
            progress("pdf_prepare")
            result = download_pdf_markdown(Paper.from_dict(paper), directory, config, progress=progress)
            if result["status"] != "converted":
                progress("pdf_failed")
                detail = result["error"] or "来源未提供 PDF。"
                if "No module named" in detail:
                    detail = "启动网页的 Python 环境缺少 PDF 转换依赖。请安装 pymupdf4llm==0.0.17。"
                raise RequestError("全文转换失败。" + detail, HTTPStatus.BAD_GATEWAY)
            progress("pdf_ready")
            return directory / "fulltext.md"

    def submit(self, payload: dict) -> str:
        query = payload.get("query")
        mode = payload.get("mode", "quick")
        limit = payload.get("limit", 20)
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise RequestError("请输入 1 至 2000 个字符的研究问题。")
        if not isinstance(mode, str) or mode not in MODES:
            raise RequestError("检索模式无效。")
        if type(limit) is not int or not 1 <= limit <= 50:
            raise RequestError("结果数量须为 1 至 50。")
        query = query.strip()

        def work(run_dir):
            if mode == "quick":
                search_locally(run_dir, query, limit)
            else:
                run_cli(["research", "--search-only", "--mode", mode, "--top-k", str(limit),
                         "--run-id", run_dir.name, "--", query])

        return self.start("search", query, mode, work, limit=limit)

    def report(self, run_id: str, payload: dict) -> str:
        ids = payload.get("paper_ids")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 20 or any(not isinstance(x, str) for x in ids):
            raise RequestError("请选择 1 至 20 篇论文。")
        existing = self.get(run_id)
        if existing["status"] == "running":
            raise RequestError("等检索完成后再生成报告。", HTTPStatus.CONFLICT)
        by_id = {paper["paper_id"]: paper for paper in existing["papers"]}
        if any(paper_id not in by_id for paper_id in ids):
            raise RequestError("所选论文不在这次检索结果里。")
        papers = [by_id[paper_id].copy() for paper_id in dict.fromkeys(ids)]
        for paper in papers:
            for key in ("note", "basis", "featured", "download_status", "has_fulltext"):
                paper.pop(key, None)
        selection = {"request": existing["query"], "mode": existing["mode"], "papers": papers,
                     "search": {key: existing[key] for key in ("source_counts", "source_errors", "raw_total")
                                if existing[key] is not None}}

        def work(run_dir):
            run_cli(["report-selection", "--run-id", run_dir.name], selection)

        return self.start("report", existing["query"], existing["mode"], work, limit=len(papers))

    def start(self, kind, query, mode, work, *, limit=None) -> str:
        from literature_agent.util import atomic_json

        run_id = f"web_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
        run_dir = find_run(run_id)
        with self.lock:
            if any(job["status"] == "running" for job in self.jobs.values()):
                raise RequestError("已有一个任务在运行，请在运行记录中查看进度。", HTTPStatus.CONFLICT)
            run_dir.mkdir(parents=True, exist_ok=False)
            job = {"status": "running", "kind": kind, "query": query, "mode": mode, "limit": limit,
                   "started_at": time.time()}
            atomic_json(run_dir / "web_job.json", job)
            self.jobs[run_id] = job

        def execute():
            try:
                work(run_dir)
            except Exception as error:
                finished = {**job, "status": "failed", "error": str(error)[:500]}
            else:
                finished = {**job, "status": "complete"}
            finished["finished_at"] = time.time()
            with self.lock:
                try:
                    atomic_json(run_dir / "web_job.json", finished)
                finally:
                    self.jobs[run_id] = finished

        threading.Thread(target=execute, daemon=True).start()
        return run_id


def create_server(port: int = 8765) -> ThreadingHTTPServer:
    workspace = Workspace()

    class Handler(BaseHTTPRequestHandler):
        def log_request(self, code="-", size="-"):
            if isinstance(code, int) and code >= 400:
                super().log_request(code, size)

        def send_data(self, data, content_type, status=HTTPStatus.OK, filename=None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(filename)}")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, value, status=HTTPStatus.OK):
            self.send_data(json.dumps(value, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", status)

        def validate_host(self):
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            host = self.headers.get("Host")
            origin = self.headers.get("Origin")
            if host not in allowed or origin not in (None, f"http://{host}"):
                raise RequestError("此界面仅接受本机浏览器访问。", HTTPStatus.FORBIDDEN)

        def do_GET(self):
            try:
                self.validate_host()
                path = urlsplit(self.path).path
                if path in STATIC:
                    name, mime = STATIC[path]
                    self.send_data((ASSETS / name).read_bytes(), mime)
                    return
                if path == "/api/runs":
                    self.send_json(workspace.runs())
                    return
                if path == "/api/experiments":
                    self.send_json(experiment_metrics())
                    return
                fulltext = FULLTEXT_ROUTE.fullmatch(path)
                if fulltext:
                    if fulltext[3] == "/progress":
                        self.send_json(workspace.fulltext_progress(fulltext[1], unquote(fulltext[2])))
                        return
                    artifact = workspace.fulltext(fulltext[1], unquote(fulltext[2]))
                    if fulltext[3]:
                        self.send_data(artifact.read_bytes(), "text/markdown; charset=utf-8", filename="fulltext.md")
                    else:
                        self.send_json({"markdown": read_text(artifact)})
                    return
                match = re.fullmatch(r"/api/runs/([^/]+)(?:/(report\.md|report\.docx))?", path)
                if not match:
                    raise RequestError("找不到该页面。", HTTPStatus.NOT_FOUND)
                run_id, file_key = match.groups()
                if not file_key:
                    self.send_json(workspace.get(run_id))
                    return
                run_dir = find_run(run_id)
                filename, mime = REPORTS[file_key]
                artifact = report_artifact(run_dir, file_key)
                if artifact is None:
                    raise RequestError("该报告文件还没有生成。", HTTPStatus.NOT_FOUND)
                self.send_data(artifact.read_bytes(), mime, filename=filename)
            except RequestError as error:
                self.send_json({"error": str(error)}, error.status)

        def do_POST(self):
            try:
                self.validate_host()
                if self.headers.get_content_type() != "application/json":
                    raise RequestError("请求须使用 JSON。")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise RequestError("请求内容为空或过长。")
                try:
                    payload = json.loads(self.rfile.read(size))
                except (UnicodeError, ValueError) as error:
                    raise RequestError("请求内容无法读取。") from error
                if not isinstance(payload, dict):
                    raise RequestError("请求内容须为 JSON 对象。")
                path = urlsplit(self.path).path
                fulltext = FULLTEXT_ROUTE.fullmatch(path)
                if fulltext and not fulltext[3]:
                    artifact = workspace.fulltext(fulltext[1], unquote(fulltext[2]), convert=True)
                    self.send_json({"markdown": read_text(artifact)})
                    return
                match = re.fullmatch(r"/api/runs/([^/]+)/report", path)
                if path == "/api/runs":
                    run_id = workspace.submit(payload)
                elif match:
                    run_id = workspace.report(match[1], payload)
                else:
                    raise RequestError("找不到该操作。", HTTPStatus.NOT_FOUND)
                self.send_json({"id": run_id}, HTTPStatus.ACCEPTED)
            except RequestError as error:
                self.send_json({"error": str(error)}, error.status)
            except ValueError:
                self.send_json({"error": "请求长度无效。"}, HTTPStatus.BAD_REQUEST)
            except (OSError, ImportError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Local literature search workspace")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with create_server(args.port) as server:
        print(f"Literature workspace: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
