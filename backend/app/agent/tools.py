from __future__ import annotations

from typing import Any

from app.rag.store import knowledge_store

TIER1_CITIES = {"北京", "上海", "广州", "深圳", "杭州"}
NEW_TIER1_CITIES = {"郑州", "武汉", "成都", "南京", "苏州", "西安", "重庆", "长沙", "合肥", "天津"}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "检索企业私有知识库文档（如考勤请假、差旅报销、AI 研发规范等），返回最相关的原文片段和出处。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用于检索知识库的关键词或自然语言查询",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "最多返回的片段数量，默认 4",
                        "default": 4,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_travel_budget",
            "description": "根据公司差旅制度精确计算指定城市、住宿晚数和出差天数的住宿与餐补预算总额。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "出差城市名称，例如：郑州、北京、上海",
                    },
                    "nights": {
                        "type": "integer",
                        "description": "住宿晚数（非负整数）",
                    },
                    "days": {
                        "type": "integer",
                        "description": "出差总天数（用于计算每日餐补）",
                    },
                },
                "required": ["city", "nights", "days"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_leave_payout",
            "description": "计算未休年假折现金额，公式：月薪 / 21.75 * 2 * 未休天数",
            "parameters": {
                "type": "object",
                "properties": {
                    "monthly_salary": {
                        "type": "number",
                        "description": "税前月薪收入",
                    },
                    "unused_days": {
                        "type": "number",
                        "description": "年假未休天数",
                    },
                },
                "required": ["monthly_salary", "unused_days"],
            },
        },
    }
]


def execute_tool(name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Execute a registered tool and return (tool_result_payload, retrieved_sources_if_any).
    """
    if name == "search_knowledge_base":
        query = str(arguments.get("query", "")).strip()
        top_k = int(arguments.get("top_k", 4))
        hits = knowledge_store.search(query=query, top_k=max(1, min(top_k, 8)))
        return (
            {
                "query": query,
                "hit_count": len(hits),
                "hits": hits,
            },
            hits,
        )

    if name == "calculate_travel_budget":
        city = str(arguments.get("city", "")).strip()
        nights = max(0, int(arguments.get("nights", 0)))
        days = max(0, int(arguments.get("days", 0)))

        if city in TIER1_CITIES:
            tier = "一线城市"
            hotel_rate = 500
        elif city in NEW_TIER1_CITIES:
            tier = "新一线/省会城市"
            hotel_rate = 350
        else:
            tier = "其他城市"
            hotel_rate = 280

        meal_rate = 80
        hotel_total = hotel_rate * nights
        meal_total = meal_rate * days
        return (
            {
                "city": city,
                "city_tier": tier,
                "hotel_rate_per_night": hotel_rate,
                "nights": nights,
                "hotel_total": hotel_total,
                "meal_rate_per_day": meal_rate,
                "days": days,
                "meal_total": meal_total,
                "grand_total": hotel_total + meal_total,
            },
            [],
        )
    if name == "calculate_leave_payout":
        monthly_salary = max(0.0, float(arguments.get("monthly_salary", 0)))
        unused_days = max(0.0, float(arguments.get("unused_days", 0)))
        daily_salary = round(monthly_salary / 21.75, 2)
        payout = round(monthly_salary / 21.75 * 2 * unused_days, 2)
        return(
             {
                "monthly_salary": monthly_salary,
                "unused_days": unused_days,
                "daily_salary": daily_salary,
                "payout_total": payout,
            },
            [],
        )

    return ({"error": f"Unknown tool: {name}"}, [])
