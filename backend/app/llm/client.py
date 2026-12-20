from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Any

from openai import AsyncOpenAI

from app.config import settings


def get_llm_client() -> AsyncOpenAI:
    if not settings.deepseek_api_key or settings.deepseek_api_key == "your_deepseek_api_key_here":
        raise RuntimeError("DEEPSEEK_API_KEY 未配置，请在 backend/.env 中填入你的 DeepSeek API Key。")
    return AsyncOpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=60.0,
        max_retries=2,
    )


async def stream_rag_answer(
    question: str,
    sources: list[dict[str, Any]],
    history: list[dict[str, Any]] | None = None,
) -> AsyncGenerator[str, None]:
    client = get_llm_client()

    if sources:
        context_blocks = []
        for idx, src in enumerate(sources, start=1):
            context_blocks.append(
                f"[{idx}] 来源：{src['doc_name']} / {src['section']} (相关度 {src['score']})\n{src['content']}"
            )
        context_text = "\n\n".join(context_blocks)
    else:
        context_text = "（当前知识库为空或未检索到相关片段）"

    system_prompt = (
        "你是企业知识库智能助手。请严格基于下方提供的【检索资料】回答用户问题。\n"
        "要求：\n"
        "1. 回答准确、结构清晰，可使用 Markdown 列表或表格；\n"
        "2. 引用资料中的事实时，在句末用 [1]、[2] 标明出处编号；\n"
        "3. 如果检索资料里没有相关信息，必须明确告知“当前知识库未找到相关记录”，严禁编造。"
    )

    user_prompt = f"【检索资料】\n{context_text}\n\n【用户问题】\n{question}"

    stream = await client.chat.completions.create(
        model=settings.deepseek_model,
        messages=[
            {"role": "system", "content": system_prompt},
            *(history or []),
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        stream=True,
    )

    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta
