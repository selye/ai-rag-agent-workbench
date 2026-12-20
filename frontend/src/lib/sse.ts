export interface SourceHit {
  chunk_id: string;
  doc_name: string;
  section: string;
  chunk_index: number;
  score: number;
  content: string;
}

export interface ToolCallTrace {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  elapsed_ms: number;
  summary: string;
  result: Record<string, unknown>;
}

export interface StreamHandlers {
  onStep?: (step: { step: number; message: string }) => void;
  onToolCall?: (trace: ToolCallTrace) => void;
  onSources?: (sources: SourceHit[]) => void;
  onDelta?: (content: string) => void;
  onDone?: () => void;
  onError?: (message: string) => void;
}

/**
 * Hand-written SSE client using fetch + ReadableStream + TextDecoder.
 * Supports POST JSON body, custom headers, and AbortController cancellation.
 */
export async function streamChat(
  params: { question: string; session_id: string; mode: "agent" | "rag" },
  handlers: StreamHandlers,
  signal: AbortSignal
): Promise<void> {
  const response = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`请求失败 (${response.status})`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchBlock = (rawBlock: string) => {
    const lines = rawBlock.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    try {
      const payload = JSON.parse(rawData);
      if (eventName === "step") handlers.onStep?.(payload);
      else if (eventName === "tool_call") handlers.onToolCall?.(payload);
      else if (eventName === "sources") handlers.onSources?.(payload);
      else if (eventName === "delta") handlers.onDelta?.(payload.content ?? "");
      else if (eventName === "done") handlers.onDone?.();
      else if (eventName === "error") handlers.onError?.(payload.message ?? "未知错误");
    } catch {
      // Ignore malformed chunk
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      if (block.trim()) dispatchBlock(block);
    }
  }

  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}
