# AI RAG & Agent Workbench

一个面向企业知识库问答与业务工具协同的 **全栈 AI RAG + Agent 流式工作台**，覆盖 **文档解析切片 → ChromaDB 混合检索与阈值过滤 → DeepSeek 多步 Function Calling → 手写 `fetch + ReadableStream` SSE 流式防抖动渲染** 全链路。

---

## 实机效果

### 1. Agent 多工具协同调用 + Markdown 表格流式输出
提问「我去郑州出差 3 天住 2 晚，查一下公司报销标准并帮我算总预算」，Agent 自主触发 `search_knowledge_base` 与 `calculate_travel_budget` 两个工具，实时展示调用轨迹与耗时，并流式输出带 `[1]` 引用角标的明细表格：

![Agent 工具调用与流式回答](docs/demo-agent-tools.jpg)

### 2. 知识库引用溯源（带相关度分数与原文展开）
过滤低分噪音片段（`min_score >= 0.15`），回答下方可展开核对命中的原文段落、文档名与章节，杜绝幻觉编造：

![知识库引用溯源](docs/demo-citations.jpg)

---

## 系统架构

```mermaid
flowchart LR
    UI["React + TS 前端工作台<br/>fetch + ReadableStream SSE<br/>Markdown 防抖动 / AbortController"] --> API["FastAPI 后端<br/>POST /api/chat/stream<br/>POST /api/documents/upload"]
    API --> Agent["Agent 多步循环 (runner.py)<br/>Function Calling / max_steps 防死循环"]
    Agent <--> LLM["DeepSeek API<br/>OpenAI 兼容协议 + 流式输出"]
    Agent --> Tool1["search_knowledge_base<br/>混合检索 + min_score 过滤"]
    Agent --> Tool2["calculate_travel_budget<br/>确定性业务核算工具"]
    Tool1 --> Chroma["ChromaDB 持久化向量库<br/>段落/标题切片 + 滑动窗口重叠"]
```

---

## 核心工程亮点

1. **文档解析与混合检索 RAG（`backend/app/rag/`）**
   - 支持 `.md` / `.txt` / `.pdf` 上传，采用 **标题/段落优先 + 滑动窗口重叠（Overlap）** 切片策略并保留文档与章节元数据；
   - 基于 **ChromaDB** 持久化向量库，结合 **余弦相似度 + 关键词命中加权（Hybrid Rerank）+ `min_score` 相关性阈值过滤**，剔除低分噪音片段。
2. **可控 Agent Function Calling 多步循环（`backend/app/agent/`）**
   - 实现带 `max_steps` 上限保护的多步工具调用循环，支持单轮并发调用多工具、未命中时自动换词补查及严格防幻觉拒答；
   - 工具定义（`TOOL_SCHEMAS`）与执行逻辑解耦，通过结构化 SSE 事件（`step` / `tool_call` / `sources` / `delta` / `done`）实时推送每一步耗时与入参结果。
3. **生产级 AI 前端流式交互（`frontend/src/`）**
   - 手写 **`fetch + ReadableStream + TextDecoder`** 解析 SSE（突破原生 `EventSource` 仅支持 GET 的限制），配合 **`AbortController`** 支持随时中断停止生成；
   - 通过 `requestAnimationFrame` 节流合并增量 token 渲染，并对流式未闭合代码块自动补齐临时闭合符，消除打字机输出时的排版抖动与频繁重绘。

---

## 快速启动

### 1. 启动后端（Python 3.11+ / FastAPI）

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 在 backend/.env 中填入你的 DEEPSEEK_API_KEY

uvicorn app.main:app --reload --port 8000
```

### 2. 启动前端（Node 20+ / React + Vite）

```bash
cd frontend
npm install
npm run dev
```

浏览器访问 `http://localhost:5173`，上传 `backend/sample_docs/company_policy.md` 后点击左侧一键场景即可体验完整流程。

---

## 目录结构

```text
ai-rag-agent-workbench/
├── backend/
│   ├── app/
│   │   ├── agent/          # Function Calling 工具定义与多步执行循环
│   │   ├── llm/            # DeepSeek OpenAI 兼容异步流式客户端
│   │   ├── rag/            # 文档切片器与 ChromaDB 混合检索存储
│   │   ├── config.py       # 环境变量配置
│   │   └── main.py         # FastAPI 路由与 SSE 事件流
│   └── sample_docs/        # 示例企业制度知识库文档
├── frontend/
│   └── src/
│       ├── components/     # 流式防抖动 Markdown 渲染组件
│       ├── lib/            # 手写 fetch + ReadableStream SSE 客户端
│       └── App.tsx         # 双栏知识库与 Agent 交互工作台
└── docs/                   # 实机演示截图
```
