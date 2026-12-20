import { useEffect, useRef, useState } from "react";
import { StreamingMarkdown } from "./components/StreamingMarkdown";
import { SourceHit, streamChat, ToolCallTrace } from "./lib/sse";

interface DocItem {
  doc_name: string;
  chunk_count: number;
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  stepText?: string;
  toolCalls: ToolCallTrace[];
  sources: SourceHit[];
  isStreaming?: boolean;
  error?: string;
}

const DEMO_PROMPTS = [
  "我去郑州出差 3 天住 2 晚，查一下公司报销标准并帮我算总预算",
  "公司 AI 模型上线和积分扣费有哪些规范要求？",
  "加班费和未休年假离职怎么折现？用表格对比一下",
];

export default function App() {
  const [docs, setDocs] = useState<DocItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");
  const [mode, setMode] = useState<"agent" | "rag">("agent");
  const [sessionId, setSessionId] = useState<string>(() => `sess-${Date.now()}`);
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const loadDocs = async () => {
    try {
      const res = await fetch("/api/documents");
      const data = await res.json();
      setDocs(data.documents ?? []);
    } catch {
      // Backend might not be started yet
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setUploadMsg("");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/documents/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "上传失败");
      setUploadMsg(`已入库：${data.doc_name}（${data.chunk_count} 个切片）`);
      await loadDocs();
    } catch (err) {
      setUploadMsg(err instanceof Error ? err.message : "上传失败");
    } finally {
      setUploading(false);
    }
  };

  const handleSend = async (customQuestion?: string) => {
    const question = (customQuestion ?? input).trim();
    if (!question || isStreaming) return;

    const userMsg: Message = {
      id: `u-${Date.now()}`,
      role: "user",
      content: question,
      toolCalls: [],
      sources: [],
    };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantMsg: Message = {
      id: assistantId,
      role: "assistant",
      content: "",
      stepText: mode === "agent" ? "Agent 正在思考..." : "正在检索知识库...",
      toolCalls: [],
      sources: [],
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    if (!customQuestion) setInput("");
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const patchAssistant = (updater: (m: Message) => Message) => {
      setMessages((prev) => prev.map((m) => (m.id === assistantId ? updater(m) : m)));
    };

    // Throttle token flushes via requestAnimationFrame to prevent excessive re-renders
    let pendingText = "";
    let rafId: number | null = null;
    const flushText = () => {
      if (!pendingText) return;
      const chunk = pendingText;
      pendingText = "";
      rafId = null;
      patchAssistant((m) => ({ ...m, content: m.content + chunk, stepText: undefined }));
    };

    try {
      await streamChat(
        { question, session_id: sessionId, mode },
        {
          onStep: (s) => patchAssistant((m) => ({ ...m, stepText: s.message })),
          onToolCall: (tc) =>
            patchAssistant((m) => ({ ...m, toolCalls: [...m.toolCalls, tc] })),
          onSources: (sources) => patchAssistant((m) => ({ ...m, sources })),
          onDelta: (delta) => {
            pendingText += delta;
            if (rafId === null) {
              rafId = requestAnimationFrame(flushText);
            }
          },
          onDone: () => {
            if (rafId !== null) cancelAnimationFrame(rafId);
            flushText();
            patchAssistant((m) => ({ ...m, isStreaming: false, stepText: undefined }));
          },
          onError: (msg) => {
            patchAssistant((m) => ({
              ...m,
              isStreaming: false,
              stepText: undefined,
              error: msg,
            }));
          },
        },
        controller.signal
      );
    } catch (err) {
      if (controller.signal.aborted) {
        patchAssistant((m) => ({
          ...m,
          isStreaming: false,
          stepText: undefined,
          content: m.content + "\n\n*（已手动停止生成）*",
        }));
      } else {
        patchAssistant((m) => ({
          ...m,
          isStreaming: false,
          stepText: undefined,
          error: err instanceof Error ? err.message : "请求异常",
        }));
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>RAG &amp; Agent 工作台</h1>
          <p>FastAPI · ChromaDB · DeepSeek · SSE</p>
        </div>

        <div className="panel">
          <div className="panel-title">知识库文档</div>
          <label className="upload-btn">
            {uploading ? "解析切片入库中..." : "+ 上传 .md / .txt / .pdf"}
            <input
              type="file"
              accept=".md,.txt,.pdf"
              disabled={uploading}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleUpload(file);
                e.target.value = "";
              }}
            />
          </label>
          {uploadMsg && <div className="upload-msg">{uploadMsg}</div>}
          <div className="doc-list">
            {docs.length === 0 ? (
              <div className="empty-hint">暂无已入库文档，请先上传示例文档。</div>
            ) : (
              docs.map((d) => (
                <div key={d.doc_name} className="doc-item">
                  <span className="doc-name">{d.doc_name}</span>
                  <span className="doc-chunks">{d.chunk_count} 切片</span>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="panel">
          <div className="panel-title">一键体验场景</div>
          <div className="demo-list">
            {DEMO_PROMPTS.map((q) => (
              <button
                key={q}
                className="demo-btn"
                disabled={isStreaming}
                onClick={() => handleSend(q)}
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="mode-switch">
            <button
              className={mode === "agent" ? "active" : ""}
              onClick={() => setMode("agent")}
            >
              Agent 模式（自动调工具）
            </button>
            <button
              className={mode === "rag" ? "active" : ""}
              onClick={() => setMode("rag")}
            >
              纯 RAG 模式（直连检索）
            </button>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span className="status-tag">SQLite 多轮记忆 · min_score ≥ 0.15</span>
            <button
              className="demo-btn"
              style={{ padding: "4px 10px" }}
              disabled={isStreaming}
              onClick={() => {
                setSessionId(`sess-${Date.now()}`);
                setMessages([]);
              }}
            >
              + 新建会话
            </button>
          </div>
        </header>

        <div className="chat-scroll">
          {messages.length === 0 && (
            <div className="welcome">
              <h2>企业知识库 RAG + Agent 智能助手</h2>
              <p>
                支持私有文档混合检索（ChromaDB + 关键词加权 + 阈值过滤）、DeepSeek Function
                Calling 工具调用，以及防抖动 SSE 流式输出。点左侧「一键体验场景」即可开始。
              </p>
            </div>
          )}

          {messages.map((m) => (
            <div key={m.id} className={`msg-row ${m.role}`}>
              <div className="msg-card">
                {m.role === "user" ? (
                  <div className="user-text">{m.content}</div>
                ) : (
                  <>
                    {m.toolCalls.length > 0 && (
                      <div className="tool-trace-list">
                        {m.toolCalls.map((tc) => {
                          const key = `${m.id}-${tc.id}`;
                          const open = !!expandedTools[key];
                          return (
                            <div key={key} className="tool-card">
                              <button
                                className="tool-head"
                                onClick={() =>
                                  setExpandedTools((p) => ({ ...p, [key]: !p[key] }))
                                }
                              >
                                <span className="tool-badge">TOOL</span>
                                <span className="tool-name">{tc.name}</span>
                                <span className="tool-summary">{tc.summary}</span>
                                <span className="tool-time">{tc.elapsed_ms} ms</span>
                              </button>
                              {open && (
                                <pre className="tool-detail">
                                  {JSON.stringify(
                                    { arguments: tc.arguments, result: tc.result },
                                    null,
                                    2
                                  )}
                                </pre>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {m.stepText && <div className="step-banner">{m.stepText}</div>}

                    {m.content && (
                      <StreamingMarkdown content={m.content} isStreaming={!!m.isStreaming} />
                    )}

                    {m.error && <div className="error-box">错误：{m.error}</div>}

                    {m.sources.length > 0 && (
                      <div className="sources-box">
                        <button
                          className="sources-toggle"
                          onClick={() =>
                            setExpandedSources((p) => ({ ...p, [m.id]: !p[m.id] }))
                          }
                        >
                          引用知识库片段（{m.sources.length} 条）
                          {expandedSources[m.id] ? " ▲" : " ▼"}
                        </button>
                        {expandedSources[m.id] && (
                          <div className="sources-list">
                            {m.sources.map((src, idx) => (
                              <div key={src.chunk_id} className="source-item">
                                <div className="source-meta">
                                  <strong>[{idx + 1}] {src.doc_name}</strong> · {src.section}
                                  <span className="score-pill">相关度 {src.score}</span>
                                </div>
                                <div className="source-content">{src.content}</div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <footer className="composer">
          <textarea
            rows={2}
            value={input}
            placeholder="输入问题，按 Enter 发送（Shift + Enter 换行）..."
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
          />
          {isStreaming ? (
            <button className="stop-btn" onClick={handleStop}>
              停止生成
            </button>
          ) : (
            <button className="send-btn" onClick={() => handleSend()} disabled={!input.trim()}>
              发送
            </button>
          )}
        </footer>
      </main>
    </div>
  );
}
