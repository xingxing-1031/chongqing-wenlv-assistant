"""
Agent 工具集 (Tool Calling)
============================
给 Multi-Agent 系统添加外部工具调用能力

第一个工具：天气查询（使用 wttr.in 免费 API）
"""

import requests
from typing import Dict


# ============================================================
# 工具注册表
# ============================================================
TOOLS = {}


def register(name: str, description: str):
    """注册工具的装饰器"""
    def decorator(func):
        TOOLS[name] = {"func": func, "description": description}
        return func
    return decorator


# ============================================================
# 天气查询工具
# ============================================================
@register("weather", "查询城市天气（温度、湿度、风速、天气描述）")
def get_weather(city: str = "Chongqing") -> Dict:
    """
    使用 wttr.in 查询天气

    Args:
        city: 城市名（支持中文和英文）

    Returns:
        {success: bool, data: str, error: str}
    """
    try:
        # wttr.in API: 格式化为简短 JSON
        url = f"https://wttr.in/{city}?format=j1"
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()

        data = resp.json()
        current = data.get("current_condition", [{}])[0]

        return {
            "success": True,
            "city": city,
            "temperature": current.get("temp_C", "未知") + "C",
            "feels_like": current.get("FeelsLikeC", "未知") + "C",
            "humidity": current.get("humidity", "未知") + "%",
            "wind_speed": current.get("windspeedKmph", "未知") + "km/h",
            "weather_desc": current.get("weatherDesc", [{"value": "未知"}])[0]["value"],
        }
    except Exception as e:
        return {
            "success": False,
            "city": city,
            "error": str(e),
        }


# ============================================================
# 工具接口
# ============================================================
def call_tool(tool_name: str, **kwargs) -> Dict:
    """调用指定工具"""
    if tool_name not in TOOLS:
        return {"success": False, "error": f"未知工具: {tool_name}"}
    return TOOLS[tool_name]["func"](**kwargs)


def get_tools_description() -> str:
    """获取所有工具的描述（给 LLM 看）"""
    lines = []
    for name, info in TOOLS.items():
        lines.append(f"- {name}: {info['description']}")
    return "\n".join(lines)


def has_weather_keyword(question: str) -> bool:
    """检测问题是否包含天气关键词"""
    keywords = ["天气", "温度", "气温", "下雨", "晴天", "阴天", "刮风", "湿度",
                "热不热", "冷不冷", "穿什么", "带伞", "防晒"]
    return any(kw in question for kw in keywords)
