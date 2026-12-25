"use strict";

const $ = (id) => document.getElementById(id);
const comparison = ["E1", "E4", "E7", "E8"];
const featured = ["recall@5", "recall@50", "ndcg@5", "average_seconds"];
const metrics = [
  {key: "recall@5", label: "Recall@5", unit: "percent", description: "前 5 篇找回了多少已标注的相关论文。"},
  {key: "hit@5", label: "Hit@5", unit: "percent", description: "前 5 篇至少命中一篇相关论文的查询比例。"},
  {key: "mrr@5", label: "MRR@5", unit: "score", description: "首篇相关论文越靠前，得分越高。"},
  {key: "ndcg@5", label: "nDCG@5", unit: "score", description: "衡量前 5 篇的排名质量，相关论文越靠前，得分越高。"},
  {key: "recall@50", label: "Recall@50", unit: "percent", description: "前 50 篇找回了多少已标注的相关论文。"},
  {key: "average_seconds", label: "平均耗时", unit: "seconds", description: "历史离线实验中处理一条查询的平均秒数，越低越好。"},
  {key: "failure_rate", label: "失败率", unit: "percent", description: "实验记录中触发失败或回退的查询比例，越低越好。"},
];
const names = {E1: "Baseline", E4: "混合检索 + BGE", E7: "继承 Optimized", E8: "本轮 Optimized"};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function format(metric, value) {
  if (!Number.isFinite(value)) return "—";
  if (metric.unit === "percent") return (value * 100).toFixed(2) + "%";
  if (metric.unit === "seconds") return value.toFixed(2) + " 秒";
  return value.toFixed(4);
}

function renderComparison(rows) {
  const baseline = rows.find((row) => row.id === "E1");
  const optimized = rows.find((row) => row.id === "E8") || rows.find((row) => row.id === "E7");
  if (!baseline || !optimized) return;
  const cards = [];
  for (const metric of metrics.filter((item) => featured.includes(item.key))) {
    const before = baseline.metrics[metric.key];
    const after = optimized.metrics[metric.key];
    if (!Number.isFinite(before) || !Number.isFinite(after)) continue;
    const card = element("div", "panel metric-card");
    const delta = after - before;
    const favorable = metric.unit === "seconds" ? delta < 0 : delta > 0;
    let difference = delta > 0 ? "增加 " : "减少 ";
    if (metric.unit === "percent") difference += (Math.abs(delta) * 100).toFixed(2) + " 个百分点";
    else difference += format(metric, Math.abs(delta));
    if (!delta) difference = "持平";
    card.append(
      element("h3", "metric-label", metric.label),
      element("p", "metric-value", format(metric, after)),
      element("p", "metric-prior", "E1 → " + optimized.id + " · 基线 " + format(metric, before)),
      element("p", favorable ? "metric-delta positive" : "metric-delta", difference),
    );
    cards.push(card);
  }
  $("comparison-cards").replaceChildren(...cards);
  $("experiment-overview").hidden = cards.length === 0;
}

function renderChart(rows) {
  const metric = metrics.find((item) => item.key === $("chart-metric").value);
  const group = $("chart-group").value === "all" ? rows : rows.filter((row) => comparison.includes(row.id));
  const plotted = group.filter((row) => Number.isFinite(row.metrics[metric.key]));
  $("chart-caption").textContent = metric.description;
  if (!plotted.length) {
    $("chart-bars").replaceChildren(element("p", "empty", "所选范围暂无该指标的记录。"));
    return;
  }
  const scale = metric.unit === "seconds" ?
    Math.max(1, Math.ceil(Math.max(...plotted.map((row) => row.metrics[metric.key])))) : 1;
  const bars = plotted.map((row) => {
    const value = row.metrics[metric.key];
    const line = element("div", "chart-row");
    line.dataset.experiment = row.id;
    const label = element("div", "chart-label");
    label.append(element("strong", "", row.id), element("span", "", names[row.id] || row.method));
    const track = element("div", "chart-track");
    track.setAttribute("aria-hidden", "true");
    const fill = element("span", "chart-fill");
    fill.style.width = Math.max(0, Math.min(100, value / scale * 100)) + "%";
    track.append(fill);
    line.append(label, track, element("strong", "chart-value", format(metric, value)));
    return line;
  });
  $("chart-bars").replaceChildren(...bars);
}

function renderTable(rows) {
  const headers = element("tr");
  for (const name of ["实验", "方法", ...metrics.map((metric) => metric.label)]) {
    const heading = element("th", "", name);
    heading.scope = "col";
    headers.append(heading);
  }
  $("experiment-columns").replaceChildren(headers);
  $("experiment-rows").replaceChildren(...rows.map((row) => {
    const tr = element("tr");
    tr.dataset.experiment = row.id;
    const id = element("th", "experiment-id", row.id);
    id.scope = "row";
    tr.append(id, element("td", "experiment-method", row.method));
    for (const metric of metrics) tr.append(element("td", "experiment-number", format(metric, row.metrics[metric.key])));
    return tr;
  }));
}

async function loadExperiments() {
  const status = $("experiment-status");
  try {
    const response = await fetch("/api/experiments");
    if (!response.ok) throw new Error();
    const rows = await response.json();
    if (!rows.length) {
      status.textContent = "找不到已保存的实验结果。";
      return;
    }
    const counts = [...new Set(rows.map((row) => row.metrics.query_count).filter(Number.isFinite))];
    $("experiment-context").textContent = counts.length === 1 ?
      "LitSearch 离线评测 · " + counts[0] + " 条测试查询" : "LitSearch 离线评测 · 已保存的实验结果";
    const selector = $("chart-metric");
    selector.replaceChildren(...metrics.filter((metric) => rows.some((row) => Number.isFinite(row.metrics[metric.key])))
      .map((metric) => new Option(metric.label, metric.key)));
    if (selector.querySelector('option[value="recall@5"]')) selector.value = "recall@5";
    if (!rows.some((row) => comparison.includes(row.id))) $("chart-group").value = "all";
    selector.addEventListener("change", () => renderChart(rows));
    $("chart-group").addEventListener("change", () => renderChart(rows));
    renderComparison(rows);
    renderChart(rows);
    renderTable(rows);
    status.hidden = true;
    $("experiment-chart").hidden = false;
    $("experiment-table").hidden = false;
  } catch {
    status.className = "notice error";
    status.textContent = "读取实验结果失败，请确认本地网页服务正在运行。";
  }
}

loadExperiments();
