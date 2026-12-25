"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  runs: [], runId: null, run: null, paperId: null,
  selected: new Set(), view: "paper", submitting: false, reportOpened: false, readerKey: "",
};

const modes = {quick: "快速检索", baseline: "Baseline", optimized: "Optimized"};
const modeHelp = {
  quick: "检索参考耗时 5–20 秒。支持中英文，英文检索词通常更便于匹配英文论文。",
  baseline: "检索参考耗时 1–7 分钟。需要本地 Llama，来源重试时可能更久。",
  optimized: "检索参考耗时 3–7 分钟。需要本地 Llama 和 BGE，补搜或来源重试时可能更久。",
};
const searchSeconds = {quick: [5, 20], baseline: [60, 420], optimized: [180, 420]};
const stageNames = {
  search_parse: "正在解析检索问题", search_sources: "正在查询学术来源",
  search_merge: "正在合并和去重", search_llama: "正在用 Llama 重排",
  search_bge: "正在进行混合检索和 BGE 重排", search_coverage: "正在判断是否需要补搜",
  report_pdfs: "正在获取论文全文", report_evidence: "正在逐段提取证据",
  report_note: "正在撰写单篇笔记", report_synthesis: "正在撰写并核对综合报告",
  report_export: "正在导出 Markdown 和 Word", report_processing: "正在提取证据并生成报告",
  pdf_prepare: "正在准备转换", pdf_download: "正在下载 PDF", pdf_convert: "正在转换 MD",
};
const sourceNames = {arxiv: "arXiv", semantic_scholar: "Semantic Scholar", openalex: "OpenAlex", crossref: "Crossref"};
const statusNames = {running: "进行中", complete: "已完成", failed: "失败", partial: "历史记录"};
const tools = {
  direct_source_search: "多源检索",
  search_multi_source: "MCP 多源检索",
  task_agent_rerank: "MCP Llama 重排",
  optimized_adaptive_search: "MCP 混合检索、重排及覆盖检查",
  download_and_convert_papers: "MCP 下载并转换 PDF",
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败，请检查本地服务。");
  return data;
}

function errorMessage(message = "") {
  $("action-error").textContent = message;
  $("action-error").hidden = !message;
}

function renderHistory() {
  const list = $("run-list");
  const nodes = state.runs.map((run) => {
    const button = element("button", "history-entry");
    button.type = "button";
    button.title = run.query;
    button.setAttribute("aria-current", String(run.id === state.runId));
    const kind = run.kind === "report" ? "报告" : modes[run.mode];
    button.append(element("strong", "", run.query), element("small", "", kind + " · " + statusNames[run.status]));
    button.addEventListener("click", () => chooseRun(run.id));
    return button;
  });
  list.replaceChildren(...nodes);
  const busy = state.runs.some((run) => run.status === "running");
  $("app-status").textContent = busy ? "任务运行中" : "本地服务已连接";
  $("search-submit").disabled = busy || state.submitting;
  renderSelection();
}

async function loadHistory() {
  const runs = await api("/api/runs");
  if (JSON.stringify(runs) !== JSON.stringify(state.runs) ||
      !["本地服务已连接", "任务运行中"].includes($("app-status").textContent)) {
    state.runs = runs;
    renderHistory();
  }
}

function resetWorkspace() {
  state.run = null;
  state.paperId = null;
  state.selected.clear();
  state.view = "paper";
  state.reportOpened = false;
  state.readerKey = "";
  $("filter-text").value = "";
  $("source-filter").value = "";
  $("trace").open = false;
  $("workspace").hidden = true;
  $("welcome").hidden = false;
}

async function chooseRun(id) {
  state.runId = id;
  resetWorkspace();
  errorMessage();
  renderHistory();
  try {
    await updateRun(id, true);
  } catch (error) {
    if (state.runId === id) errorMessage(error.message);
  }
}

async function updateRun(id, first = false) {
  const run = await api("/api/runs/" + encodeURIComponent(id));
  if (state.runId !== id) return;
  if (!first && JSON.stringify(run) === JSON.stringify(state.run)) return;
  state.run = run;
  if (!run.papers.some((paper) => paper.paper_id === state.paperId)) {
    state.paperId = run.papers[0]?.paper_id ?? null;
  }
  if ((first || run.kind === "report" && state.view === "paper" && !state.reportOpened) && run.report["report.md"]) {
    state.view = run.kind === "report" ? "report" : "paper";
    state.reportOpened = state.view === "report";
  }
  renderWorkspace();
}

function renderWorkspace() {
  const run = state.run;
  $("workspace").hidden = false;
  $("welcome").hidden = true;
  $("result-title").textContent = run.kind === "report" ? "阅读记录" : "检索结果";
  $("run-label").textContent = modes[run.mode] + " · " + run.query;
  const notice = $("run-state");
  notice.className = "";
  notice.textContent = "";
  if (run.status === "running") {
    const last = run.events.filter((event) => event.tool).at(-1);
    const initial = run.kind === "report" || run.mode !== "quick" ? "正在连接或启动本地模型…" : "正在连接学术来源…";
    const phase = last?.event === "tool_call" ? "正在执行" + (tools[last.tool] || last.tool) + "…" :
      last?.tool === "download_and_convert_papers" ? "正在提取论文证据并生成报告…" :
      last?.tool === "search_multi_source" ? "检索完成，正在准备重排…" :
      last ? "正在整理结果…" :
      run.events.some((event) => event.event === "plan_fallback") ? "模型解析失败，正在用原问题检索…" : initial;
    notice.className = "notice";
    const progress = runProgress(run);
    notice.textContent = progress ? progressLabel(progress) : phase;
  } else if (run.status === "failed") {
    notice.className = "notice error";
    notice.textContent = run.error || "任务执行失败，详情见运行日志。";
  } else if (run.status === "partial") {
    notice.className = "notice warning";
    notice.textContent = "这条历史记录只有部分运行文件。";
  }
  renderRunProgress();
  renderSourceWarning(run);

  const sourceSelect = $("source-filter");
  const selectedSource = sourceSelect.value;
  const names = [...new Set(run.papers.flatMap((paper) => paper.source_names || []))];
  sourceSelect.replaceChildren(new Option("全部来源", ""), ...names.map((name) => new Option(sourceNames[name] || name, name)));
  if (names.includes(selectedSource)) sourceSelect.value = selectedSource;
  renderTrace(run);
  renderPapers();
  renderReader();
}

function duration(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(whole / 60);
  const rest = whole % 60;
  return minutes ? `${minutes} 分 ${rest} 秒` : `${rest} 秒`;
}

function roughDuration(seconds) {
  if (seconds >= 60) return `${Math.ceil(seconds / 60)} 分钟`;
  return `${Math.max(5, Math.ceil(seconds / 5) * 5)} 秒`;
}

function progressLabel(progress) {
  if (progress.phase === "supplement" && progress.stage === "search_sources") return "正在补搜学术来源";
  if (progress.phase === "supplement" && progress.stage === "search_bge") return "正在重排补搜结果";
  if (progress.stage === "report_pdfs") {
    if (progress.step === "pdf_download") return "正在下载论文 PDF";
    if (progress.step === "pdf_convert") return "正在转换论文全文";
  }
  return stageNames[progress.stage] || "正在处理";
}

function progressCount(progress) {
  const {stage, completed, total, paper_index, papers_total, attempt} = progress;
  const parts = [];
  if (paper_index && papers_total) parts.push(`第 ${paper_index} / ${papers_total} 篇`);
  if (total > 0 && Number.isFinite(completed)) {
    const unit = stage === "search_sources" ? "个来源已处理" : stage === "report_evidence" ? "段证据已提取" : "篇已处理";
    parts.push(`${completed} / ${total} ${unit}`);
  } else if (papers_total > 0 && (stage === "search_llama" || stage === "search_bge")) {
    parts.push(`${papers_total} 篇待排序`);
  }
  if (attempt > 1) parts.push(`第 ${attempt} 次生成`);
  return parts.join(" · ");
}

function runProgress(run) {
  if (run.progress) return run.progress;
  if (run.kind !== "report" || !run.papers.length || !run.events.some((event) =>
    event.event === "tool_result" && event.tool === "download_and_convert_papers")) return null;
  const completed = run.papers.filter((paper) => paper.note).length;
  return completed === run.papers.length ? {stage: "report_synthesis"} :
    {stage: "report_processing", completed, total: run.papers.length};
}

function renderTiming(panel, {progress, startedAt, finishedAt, range, showStage = false, failed = false}) {
  panel.hidden = !Number.isFinite(startedAt);
  if (panel.hidden) return;
  const now = Date.now() / 1000;
  const elapsed = Math.max(0, (finishedAt ?? now) - startedAt);
  const lines = [];
  if (showStage) lines.push(element("strong", "", progressLabel(progress)));
  if (finishedAt !== null && finishedAt !== undefined) {
    lines.push(element("p", "", `${failed ? "结束" : "完成"} · 总耗时 ${duration(elapsed)}`));
  } else {
    const count = progressCount(progress);
    if (count) lines.push(element("p", "", count));
    const bar = element("progress");
    bar.setAttribute("aria-label", progressLabel(progress));
    if (progress.total > 0 && Number.isFinite(progress.completed)) {
      bar.max = progress.total;
      bar.value = progress.completed;
    }
    lines.push(bar);
    let left = range[1] - elapsed;
    let low = range[0] - elapsed;
    let segmentLeft = 0;
    if (progress.stage === "report_evidence" && progress.completed > 0 && progress.completed < progress.total) {
      const rate = (progress.timestamp - progress.phase_started_at) / progress.completed;
      segmentLeft = rate * (progress.total - progress.completed) - (now - progress.timestamp);
      if (segmentLeft > 0) {
        low = Math.max(low, segmentLeft);
        left = Math.max(left, segmentLeft + 60);
      }
    }
    const interval = low > 0 && roughDuration(low) !== roughDuration(left)
      ? `${roughDuration(low)}至 ${roughDuration(left)}` : roughDuration(left);
    const estimate = left > 0 ? `整项预计剩余约 ${interval}` : "已超过参考时间，仍在处理";
    lines.push(element("p", "", `已用 ${duration(elapsed)} · ${estimate}`));
    if (segmentLeft > 0) lines.push(element("p", "", `本篇证据提取预计还需约 ${roughDuration(segmentLeft)}`));
  }
  panel.replaceChildren(...lines);
}

function renderRunProgress() {
  const run = state.run;
  const panel = $("run-progress");
  if (!run || (run.status !== "running" && !run.finished_at)) {
    panel.hidden = true;
    return;
  }
  // Older running jobs may only have the start time encoded in their ID.
  const match = run.id.match(/^web_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_/);
  const fromId = match ? new Date(+match[1], +match[2] - 1, +match[3], +match[4], +match[5], +match[6]).getTime() / 1000 : null;
  const paperCount = Math.max(1, run.paper_count || run.papers.length);
  const range = run.kind === "report" ? [120 * paperCount + 60, 660 * paperCount + 180] : (searchSeconds[run.mode] || searchSeconds.quick);
  const progress = runProgress(run) || (run.kind === "report" ? {stage: "report_processing"} : {stage: "search_sources"});
  renderTiming(panel, {progress, range, startedAt: run.started_at ?? fromId,
    finishedAt: run.finished_at, failed: run.status === "failed"});
}

function traceLine(container, label, value) {
  const row = element("p", "trace-line");
  row.append(element("strong", "", label + " "), document.createTextNode(value));
  container.append(row);
}

function sourceIssue(error) {
  const status = String(error).match(/\b[45]\d{2}\b/)?.[0];
  if (status === "429") return "限流（429）";
  if (status) return "HTTP " + status;
  if (/timed out|timeout/i.test(error)) return "请求超时";
  return "请求失败";
}

function renderSourceWarning(run) {
  const notice = $("source-warning");
  const errors = (items, label) => Object.entries(items).map(([name, error]) => {
    const item = element("span", "", label + (sourceNames[name] || name) + " · " + sourceIssue(error));
    item.title = error;
    return item;
  });
  const failed = [
    ...errors(run.source_errors, ""),
    ...errors(run.supplemental_source_errors, "补搜 "),
  ];
  notice.hidden = !failed.length;
  notice.replaceChildren(...failed.flatMap((item, index) => index ? [document.createTextNode("；"), item] : [item]));
}

function renderSources(parent, counts, errors) {
  if (!Object.keys(counts).length && !Object.keys(errors).length) return;
  const row = element("div", "sources");
  for (const name of new Set([...Object.keys(counts), ...Object.keys(errors)])) {
    const failed = Boolean(errors[name]);
    const error = errors[name] || "";
    const chip = element("span", "source-chip" + (failed ? " failed" : ""),
                         (sourceNames[name] || name) + " · " + (failed ? sourceIssue(error) : counts[name] + " 条"));
    if (failed) chip.title = error;
    row.append(chip);
  }
  parent.append(row);
}

function renderTrace(run) {
  const body = $("trace-body");
  body.replaceChildren();
  if (run.expanded_queries.length) traceLine(body, "查询词", run.expanded_queries[0]);
  if (run.events.some((event) => event.event === "plan_fallback")) {
    traceLine(body, "任务解析", "模型返回格式无效，使用原问题检索");
  }
  renderSources(body, run.source_counts, run.source_errors);
  if (Number.isFinite(run.raw_total) && Number.isFinite(run.unique_count)) {
    const c = run.mode === "quick" && run.word_matching === false ? " · 按来源顺序排列" : "";
    traceLine(body, "候选", "收到 " + run.raw_total + " 条记录，去重或初筛后 " + run.unique_count + " 篇" + c);
  }
  if (run.decision) {
    const decision = run.decision;
    const extra = decision.action === "supplementary_search";
    traceLine(body, "覆盖检查", run.decision_valid === false ? "决策格式无效，沿用第一轮排序" : extra ? "需要补搜" : "结束检索");
    if (run.decision_source) traceLine(body, "决策来源", run.decision_source);
    if (decision.missing_aspect) traceLine(body, "覆盖缺口", decision.missing_aspect);
    if (decision.search_query) traceLine(body, "补充查询", decision.search_query);
    if (decision.reason) traceLine(body, "判断依据", decision.reason);
    if (run.decision_policy && run.decision_policy.blocked_reasons) {
      traceLine(body, "策略停止", run.decision_policy.blocked_reasons.join("；"));
    }
    if (extra) {
      renderSources(body, run.supplemental_source_counts, run.supplemental_source_errors);
      const discovered = run.supplemental_discovered == null ? run.new_count : run.supplemental_discovered;
      const selected = run.supplemental_selected == null ? run.new_count : run.supplemental_selected;
      traceLine(body, "补搜结果", "发现新候选 " + discovered + " 篇，策略选入 " + selected + " 篇，合并后 " + run.final_count + " 篇");
    }
  }
  const toolEvents = run.events.filter((event) => event.tool);
  if (toolEvents.length) {
    const list = element("ul", "tool-list");
    for (const event of toolEvents) {
      const action = event.event === "tool_call" ? "开始" : "完成";
      const elapsed = Number.isFinite(event.elapsed_seconds) ? " · " + event.elapsed_seconds.toFixed(1) + " 秒" : "";
      list.append(element("li", "", action + " · " + (tools[event.tool] || event.tool) + elapsed));
    }
    body.append(list);
  }
  if (!body.childElementCount) body.append(element("p", "empty", "这条记录暂时没有检索过程。"));
}

function scoreLabel(paper) {
  if (Number.isFinite(paper.bge_score)) return "BGE " + paper.bge_score.toFixed(2);
  if (Number.isFinite(paper.agent_score) && !paper.agent_reason?.includes("fallback")) return "Llama " + paper.agent_score;
  if (Number.isFinite(paper.initial_score) && (state.run.mode === "quick" && state.run.word_matching || state.run.mode === "baseline")) {
    return "BM25 " + paper.initial_score.toFixed(2);
  }
  return "";
}

function authorText(paper, limit = 3) {
  const authors = paper.authors || [];
  const author = authors.slice(0, limit).join(", ") + (authors.length > limit ? " 等" : "");
  return [author, paper.year].filter(Boolean).join(" · ");
}

function renderSelection() {
  const count = state.selected.size;
  $("selection-count").textContent = count ? "已选 " + count + " 篇" : "";
  $("make-report").hidden = state.run?.kind !== "search";
  $("make-report").disabled = !count || state.submitting || state.runs.some((run) => run.status === "running");
  $("make-report").textContent = count ? "生成综合报告 · " + count + " 篇" : "勾选论文后生成综合报告";
}

function renderPapers() {
  const run = state.run;
  if (!run) return;
  const filter = $("filter-text").value.trim().toLowerCase();
  const source = $("source-filter").value;
  const matches = run.papers.map((paper, index) => ({paper, rank: paper.final_rank || index + 1})).filter(({paper}) => {
    if (source && !paper.source_names?.includes(source)) return false;
    return [paper.title, paper.abstract, paper.doi, ...(paper.authors || [])].join(" ").toLowerCase().includes(filter);
  });
  $("results-count").textContent = matches.length === run.papers.length ? matches.length + " 篇论文" : matches.length + " / " + run.papers.length + " 篇";
  renderSelection();
  if (!matches.length) {
    const message = run.status === "running" ? "结果返回后会出现在这里。" :
      filter || source ? "没有符合当前筛选条件的论文。" : "这次运行没有可浏览的论文。";
    $("paper-list").replaceChildren(element("p", "empty", message));
    return;
  }
  const hasFeatured = run.papers.some((paper) => paper.featured);
  const rows = matches.map(({paper, rank}) => {
    const row = element("article", "paper-row");
    row.dataset.id = paper.paper_id;
    row.classList.toggle("active", paper.paper_id === state.paperId);
    const pick = element("input", "pick");
    pick.type = "checkbox";
    pick.setAttribute("aria-label", "选入报告 " + paper.title);
    pick.checked = state.selected.has(paper.paper_id);
    pick.hidden = run.kind === "report";
    pick.addEventListener("change", () => {
      if (pick.checked && state.selected.size === 20) {
        pick.checked = false;
        errorMessage("每份报告最多选 20 篇论文。");
        return;
      }
      errorMessage();
      if (pick.checked) state.selected.add(paper.paper_id);
      else state.selected.delete(paper.paper_id);
      renderSelection();
    });
    const button = element("button", "paper-button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(paper.paper_id === state.paperId && state.view === "paper"));
    const label = element("span", "paper-title", paper.title);
    const meta = element("span", "paper-meta", authorText(paper));
    const chips = element("span", "meta-row");
    const hasRank = Boolean(paper.final_rank) || run.mode === "quick" || run.mode === "optimized" || !hasFeatured;
    if (hasRank) chips.append(element("span", "rank", "第 " + rank + " 位"));
    for (const name of paper.source_names || []) chips.append(element("span", "chip", sourceNames[name] || name));
    const score = scoreLabel(paper);
    if (score) chips.append(element("span", "chip", score));
    button.append(label, meta, chips);
    button.addEventListener("click", () => {
      state.paperId = paper.paper_id;
      state.view = "paper";
      for (const item of $("paper-list").children) {
        const active = item.dataset.id === state.paperId;
        item.classList.toggle("active", active);
        item.querySelector("button").setAttribute("aria-pressed", String(active));
      }
      renderReader();
      if (window.matchMedia("(max-width: 820px)").matches) {
        $("reader").parentElement.scrollIntoView({block: "start"});
      }
    });
    row.append(pick, button);
    return row;
  });
  $("paper-list").replaceChildren(...rows);
}

function outsideLink(raw, title) {
  if (!raw) return null;
  try {
    const url = new URL(raw);
    if (!["http:", "https:"].includes(url.protocol)) return null;
    const link = element("a", "link-button", title);
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  } catch {
    return null;
  }
}

function markdown(text) {
  const article = element("article", "markdown");
  const normalized = text.replace(/^([^\r\n]+)\r?\n([=]{3,}|[-]{3,})[ \t]*$/gm, "## $1");
  let list = null;
  let paragraph = [];
  const clean = (value) => value.replace(/\*\*([^*]+)\*\*/g, "$1");
  const flush = () => {
    if (paragraph.length) article.append(element("p", "", clean(paragraph.join(" "))));
    paragraph = [];
  };
  for (const line of normalized.split(/\r?\n/)) {
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    const bullet = line.match(/^\s*([-*]|\d+[.)])\s+(.+)$/);
    if (bullet) {
      flush();
      const tag = /^\d/.test(bullet[1]) ? "ol" : "ul";
      if (list?.localName !== tag) {
        list = element(tag);
        article.append(list);
      }
      list.append(element("li", "", clean(bullet[2])));
      continue;
    }
    list = null;
    if (!line.trim()) flush();
    else if (heading) {
      flush();
      article.append(element("h" + Math.min(heading[1].length + 1, 4), "", clean(heading[2])));
    } else if (line.startsWith("> ")) {
      flush();
      article.append(element("blockquote", "", clean(line.slice(2))));
    } else paragraph.push(line.trim());
  }
  flush();
  return article;
}

function fulltextControls(actions, run, paper) {
  const endpoint = "/api/runs/" + encodeURIComponent(run.id) + "/papers/" + encodeURIComponent(paper.paper_id) + "/fulltext";
  const preview = element("div");
  const convert = element("button", "secondary", paper.has_fulltext ? "查看 MD" : "转换 MD");
  const download = element("button", "secondary", "下载 MD");
  convert.type = download.type = "button";
  convert.disabled = !paper.has_fulltext && (!paper.pdf_url || run.status === "running");
  download.disabled = !paper.has_fulltext;
  actions.append(convert, download);
  if (!paper.has_fulltext && !paper.pdf_url) {
    preview.append(element("p", "details-meta", "来源未提供可转换的 PDF。"));
  }

  convert.addEventListener("click", async () => {
    const converting = !paper.has_fulltext;
    convert.disabled = true;
    convert.textContent = converting ? "正在转换 MD…" : "正在读取 MD…";
    preview.replaceChildren();
    const panel = element("div", "task-progress");
    const startedAt = Date.now() / 1000;
    let active = converting;
    let timer;
    let phase = {stage: "pdf_prepare"};
    const update = async () => {
      try {
        const next = await api(endpoint + "/progress");
        if (next?.timestamp >= startedAt - 1 && !["pdf_ready", "pdf_failed"].includes(next.stage)) phase = next;
      } catch {
        // The conversion request reports its own errors.
      }
      if (active) {
        renderTiming(panel, {progress: phase, startedAt, range: [5, 90], showStage: true});
        timer = window.setTimeout(update, 1000);
      }
    };
    if (active) {
      preview.append(panel);
      renderTiming(panel, {progress: phase, startedAt, range: [5, 90], showStage: true});
      timer = window.setTimeout(update, 1000);
    }
    try {
      const {markdown: text} = await api(endpoint, converting ? {} : undefined);
      paper.has_fulltext = true;
      download.disabled = false;
      if (converting) renderTiming(panel, {progress: phase, startedAt, finishedAt: Date.now() / 1000});
      preview.append(element("h4", "reader-section", "论文全文"), markdown(text));
    } catch (error) {
      if (converting) renderTiming(panel, {progress: phase, startedAt, finishedAt: Date.now() / 1000, failed: true});
      preview.append(element("p", "notice error", error.message));
    } finally {
      active = false;
      window.clearTimeout(timer);
      convert.textContent = paper.has_fulltext ? "查看 MD" : "转换 MD";
      convert.disabled = false;
    }
  });
  download.addEventListener("click", () => {
    const link = element("a");
    link.href = endpoint + ".md";
    link.download = "fulltext.md";
    link.click();
  });
  return preview;
}

function renderReader() {
  const run = state.run;
  const reader = $("reader");
  for (const button of $("reader-tabs").querySelectorAll("button")) {
    button.hidden = button.dataset.view === "report" && !run.has_report;
    button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
  }
  const paper = run.papers.find((item) => item.paper_id === state.paperId);
  const newKey = JSON.stringify([state.view, state.view === "report" ? [run.report, run.report_text] : paper]);
  if (state.readerKey === newKey) return;
  state.readerKey = newKey;
  reader.replaceChildren();
  reader.scrollTop = 0;
  if (state.view === "report") {
    const actions = element("div", "actions");
    for (const [filename, label] of [["report.md", "下载 Markdown"], ["report.docx", "下载 Word"]]) {
      if (!run.report[filename]) continue;
      const link = element("a", "link-button", label);
      link.href = "/api/runs/" + encodeURIComponent(run.id) + "/" + filename;
      actions.append(link);
    }
    reader.append(actions);
    if (run.report_text) reader.append(markdown(run.report_text));
    return;
  }

  if (!paper) {
    reader.append(element("p", "empty", "选择一篇论文，在这里阅读摘要和来源信息。"));
    return;
  }
  reader.append(element("h3", "reader-title", paper.title), element("p", "details-meta", authorText(paper, 16)));
  if (paper.doi) reader.append(element("p", "details-meta", "DOI " + paper.doi));
  const actions = element("div", "actions");
  const sourceLink = outsideLink(paper.url || (paper.doi ? "https://doi.org/" + paper.doi : ""), "打开论文");
  const pdf = outsideLink(paper.pdf_url, "打开 PDF");
  if (sourceLink) actions.append(sourceLink);
  if (pdf) actions.append(pdf);
  const fulltext = fulltextControls(actions, run, paper);
  reader.append(actions, fulltext);
  reader.append(element("h4", "reader-section", "摘要"), element("p", "abstract", paper.abstract || "来源没有提供摘要。"));
  if (paper.agent_reason) {
    reader.append(element("h4", "reader-section", "相关性评分说明"), element("p", "details-meta", paper.agent_reason));
  }
  if (paper.note) {
    const notes = element("details", "notes");
    const source = paper.basis === "abstract_only" ? " · 仅基于摘要" : paper.basis === "full_text" ? " · 基于全文" : "";
    notes.append(element("summary", "", "阅读单篇笔记" + source), markdown(paper.note));
    reader.append(notes);
  }
}

async function submit(path, payload) {
  errorMessage();
  state.submitting = true;
  renderHistory();
  try {
    const {id} = await api(path, payload);
    await chooseRun(id);
    await loadHistory();
  } catch (error) {
    errorMessage(error.message);
  } finally {
    state.submitting = false;
    renderHistory();
  }
}

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if ($("search-submit").disabled) return;
  const query = $("query").value.trim();
  if (!query) {
    errorMessage("请输入论文关键词或研究问题。");
    $("query").focus();
    return;
  }
  submit("/api/runs", {query, mode: $("mode").value, limit: Number($("limit").value)});
});
$("make-report").addEventListener("click", () => {
  submit("/api/runs/" + encodeURIComponent(state.runId) + "/report", {paper_ids: [...state.selected]});
});
$("mode").addEventListener("change", () => { $("mode-help").textContent = modeHelp[$("mode").value]; });
$("example").addEventListener("click", () => {
  $("query").value = "label order bias in multi-label text classification";
  $("query").focus();
});
$("new-search").addEventListener("click", () => {
  state.runId = null;
  resetWorkspace();
  renderHistory();
  $("query").value = "";
  errorMessage();
  $("query").focus();
});
$("filter-text").addEventListener("input", renderPapers);
$("source-filter").addEventListener("change", renderPapers);
$("reader-tabs").addEventListener("click", (event) => {
  if (event.target.dataset.view) {
    state.view = event.target.dataset.view;
    renderReader();
  }
});

async function poll() {
  try {
    const active = state.runId;
    await loadHistory();
    if (active === state.runId && active && (state.run?.status === "running" || state.runs.find((run) => run.id === active)?.status === "running")) {
      await updateRun(active);
    }
  } catch {
    $("app-status").textContent = "本地服务连接中断";
  } finally {
    window.setTimeout(poll, 2200);
  }
}

loadHistory().then(() => {
  const recent = state.runs.find((run) => run.status === "running");
  if (recent && state.runId === null) return chooseRun(recent.id);
}).catch((error) => {
  $("app-status").textContent = "本地服务未连接";
  errorMessage(error.message);
}).finally(() => window.setTimeout(poll, 2200));
window.setInterval(() => {
  if (state.run?.status === "running") renderRunProgress();
}, 1000);
