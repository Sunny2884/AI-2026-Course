# 架构

主 Agent 解析研究需求并通过官方 MCP Client 编排工具。MCP Server 封装 arXiv、Semantic Scholar、OpenAlex 检索、去重、排序、内部任务 Agent、公开 PDF 下载与 Markdown 转换。Baseline 的任务 Agent逐篇筛选；Optimized 的任务 Agent只诊断候选覆盖并控制最多一次补充检索。报告模块按块提取证据、生成单篇笔记，再跨论文综合。
