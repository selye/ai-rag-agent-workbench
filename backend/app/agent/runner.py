from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator
from typing import Any

from app.agent.tools import TOOL_SCHEMAS, execute_tool
from app.config import settings
from app.llm.client import get_llm_client

AGENT_SYSTEM_PROMPT = (
    "你是企业知识库与研发协作 AI Agent。你可以自主调用工具来查证制度文档或执行精确计算。\n"
    "工作原则：\n"
    "1. 遇到公司制度、规范、政策类问题，必须先调用 `search_knowledge_base` 查证，严禁凭空编造；\n"
    "2. 遇到差旅费用/预算核算问题，在查清制度的同时调用 `calculate_travel_budget` 精确计算；\n"
    "3. 最终回答可使用 Markdown 列表或表格，引用知识库内容时在句末标注 [1]、[2] 出处编号；\n"
    "4. 如果知识库未命中任何相关片段，请坦诚说明“当前知识库未找到相关记录”。"
)


async def run_agent_stream(
    question: str,
    history: list[dict[str, Any]] | None = None,
    max_steps: int = 4,
) -> AsyncGenerator[tuple[str, Any], None]:
    """
    Multi-step Function Calling loop:
    1. Ask LLM whether it needs tools (non-streaming for deterministic tool_calls parsing).
    2. Execute requested tools, emit `tool_call` and `sources` SSE events in real time.
    3. Once no more tools are needed, stream the final grounded answer token-by-token.
    """
    client = get_llm_client()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        *(history or []),
        {"role": "user", "content": question},
    ]

    collected_sources: list[dict[str, Any]] = []
    seen_chunk_ids: set[str] = set()

    for step in range(1, max_steps + 1):
        yield ("step", {"step": step, "message": "Agent 正在规划下一步操作..."})

        response = await client.chat.completions.create(
            model=settings.deepseek_model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.2,
        )

        msg = response.choices[0].message
        tool_calls = msg.tool_calls or []

        if not tool_calls:
            # No tools needed on this turn; if we already got final content, stream it in chunks
            # or fall through to a streaming completion when tools were used previously.
            if step == 1 and msg.content:
                yield ("sources", collected_sources)
                for i in range(0, len(msg.content), 12):
                    yield ("delta", {"content": msg.content[i : i + 12]})
                yield ("done", {})
                return
            break

        # Append assistant tool_calls turn to conversation history
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            tool_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            t0 = time.perf_counter()
            result_payload, new_sources = execute_tool(tool_name, args)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            for src in new_sources:
                cid = str(src.get("chunk_id", ""))
                if cid and cid not in seen_chunk_ids:
                    seen_chunk_ids.add(cid)
                    collected_sources.append(src)

            yield (
                "tool_call",
                {
                    "id": tc.id,
                    "name": tool_name,
                    "arguments": args,
                    "elapsed_ms": elapsed_ms,
                    "summary": (
                        f"命中 {result_payload.get('hit_count', 0)} 条高相关片段"
                        if tool_name == "search_knowledge_base"
                        else f"计算完成：合计 ¥{result_payload.get('grand_total', 0)}"
                        if tool_name == "calculate_travel_budget"
                        else "执行完成"
                    ),
                    "result": result_payload,
                },
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result_payload, ensure_ascii=False),
                }
            )

    # Emit consolidated sources before streaming final grounded answer
    yield ("sources", collected_sources)
    yield ("step", {"step": max_steps, "message": "正在整合工具结果并流式生成回答..."})

    stream = await client.chat.completions.create(
        model=settings.deepseek_model,
        messages=messages,
        temperature=0.2,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield ("delta", {"content": delta})

    yield ("done", {})
