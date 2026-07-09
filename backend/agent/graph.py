"""
LangGraph 编排图 (Agent Orchestration Graph) - v2.1
=====================================================
v2.1 新增：
  - ReAct Tool Calling：LLM 自己决定是否调用工具
  - 条件分支：other/天气意图走 React 决策节点
  - 天气工具结果经 LLM 润色后注入检索管道
  - ChatMemory 多轮对话会话管理
"""

from typing import Dict, List, Optional, TypedDict
from langgraph.graph import StateGraph, END, START

from .intent_router import IntentRouter, INTENT_CATEGORIES
from .rag_retriever import RAGRetriever
from .response_generator import ResponseGenerator


# ============================================================
# 状态定义（State）
# ============================================================
class AgentState(TypedDict):
    """多Agent协作的共享状态"""
    question: str
    chat_history: Optional[List[Dict]]

    intent: str
    intent_label: str
    intent_confidence: float

    # ReAct Tool Calling
    need_tool: bool
    tool_name: str
    tool_args: str

    # 检索/工具结果
    retrieval_results: Optional[Dict]
    has_context: bool

    # 生成
    answer: str
    sources: List[Dict]
    used_rag: bool


# ============================================================
# Node: IntentRouter — 意图路由
# ============================================================
def _make_intent_router_node(router: IntentRouter):
    def node(state: AgentState) -> dict:
        question = state["question"]
        chat_history = state.get("chat_history")

        # 查询扩展：提取最近话题 + 指代词替换/缺主语补全
        if chat_history and len(chat_history) >= 2:
            # 从历史提取最近的话题（地名）
            last_topic = None
            subjects = ["洪崖洞", "解放碑", "磁器口", "长江索道", "南山一棵树", "两江夜游"]
            for msg in reversed(chat_history):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    for subject in subjects:
                        if subject in content:
                            last_topic = subject
                            break
                    if last_topic:
                        break

            # 1. 指代词替换："那附近"→"洪崖洞附近"
            pronouns = ["那附近", "那边", "那", "这里", "这边", "它", "这个地方"]
            if last_topic:
                for pronoun in pronouns:
                    if pronoun in question:
                        expanded = question.replace(pronoun, last_topic)
                        print(f"  [QueryExpansion] 指代消解: '{question}' → '{expanded}'")
                        question = expanded
                        break
                # 2. 缺主语补全："几点关灯"→"洪崖洞几点关灯"（如果还没被替换）
                if question == state["question"]:
                    for subject in subjects:
                        if subject in last_topic and subject not in question:
                            expanded = subject + question
                            print(f"  [QueryExpansion] 补全主语: '{state['question']}' → '{expanded}'")
                            question = expanded
                            break

        result = router.classify(question)

        # 意图跟随修正：如果 LLM 分类为 other，但问题包含明确领域词，重新分类
        if result["intent"] == "other":
            q_lower = question.lower()
            transport_kw = ["怎么去", "路线", "地铁", "轻轨", "公交", "打车", "交通", "坐车", "到"]
            food_kw = ["吃", "好吃的", "美食", "推荐", "餐厅", "小吃", "火锅", "小面"]
            attraction_kw = ["几点", "门票", "关门", "亮灯", "开放时间", "地址", "在哪"]

            if any(kw in q_lower for kw in transport_kw):
                result["intent"] = "transport"
                result["intent_label"] = "交通出行"
                print(f"  [IntentRouter] 意图跟随修正: other → transport")
            elif any(kw in q_lower for kw in food_kw):
                result["intent"] = "food"
                result["intent_label"] = "美食推荐"
                print(f"  [IntentRouter] 意图跟随修正: other → food")
            elif any(kw in q_lower for kw in attraction_kw):
                result["intent"] = "attraction"
                result["intent_label"] = "景点咨询"
                print(f"  [IntentRouter] 意图跟随修正: other → attraction")
        print(f"  [IntentRouter] {question[:30]}... → {result['intent']} ({result['intent_label']}) conf={result.get('confidence',0):.2f}")
        return {
            "question": question,
            "intent": result["intent"],
            "intent_label": result["intent_label"],
            "intent_confidence": result.get("confidence", 0.5),
        }
    return node


# ============================================================
# Node: ReactDecide — LLM 自主决定是否调用工具
# ============================================================
REACT_PROMPT = """你是小渝，重庆文旅助手。你可以调用工具来回答问题。

可用工具：
- weather(city): 查询城市天气（温度、湿度、天气状况、风速等）

判断规则：
1. 如果用户问题中包含任何天气、温度、穿衣、下雨、下雪、热、冷等关键词，必须调用 weather 工具
2. 即使问题同时问了其他事情（如"怎么穿"），只要涉及天气信息，先调用 weather 获取数据
3. 只有完全不涉及天气的问题，才输出 NO_TOOL

输出格式：
- 需要调用工具时，严格输出: TOOL: weather 城市名
- 不需要调用工具时，严格输出: NO_TOOL

用户问题：{question}

请判断并输出：
"""


def _make_react_decide_node(llm_client, model_name):
    def node(state: AgentState) -> dict:
        question = state["question"]

        # 第一层：关键词硬匹配（小模型指令跟随不稳定，先用关键词兜底）
        weather_keywords = [
            "天气", "温度", "气温", "多少度", "几度", "下雨", "下雪",
            "穿什么", "穿衣", "穿衣服", "带伞", "冷热", "冷不冷", "热不热"
        ]
        is_weather = any(kw in question for kw in weather_keywords)

        if is_weather:
            # 提取城市名（默认重庆）
            city = "Chongqing"
            cities = ["北京", "上海", "广州", "深圳", "成都", "武汉", "西安", "杭州", "南京", "长沙", "重庆"]
            for c in cities:
                if c in question:
                    city = c
                    break
            print(f"  [React] 关键词命中，直接调用 weather({city})")
            return {"need_tool": True, "tool_name": "weather", "tool_args": city}

        # 第二层：LLM 判断（兜底，处理更复杂的情况）
        prompt = REACT_PROMPT.format(question=question)
        try:
            response = llm_client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=30,
            )
            output = response.choices[0].message.content.strip()
            if output.upper().startswith("TOOL:"):
                parts = output[5:].strip().split()
                tool_name = parts[0] if parts else "weather"
                tool_args = " ".join(parts[1:]) if len(parts) > 1 else "Chongqing"
                print(f"  [React] LLM 决定调用工具: {tool_name}({tool_args})")
                return {"need_tool": True, "tool_name": tool_name, "tool_args": tool_args}
        except Exception as e:
            print(f"  [React] LLM 决策失败: {e}")

        print(f"  [React] 不需要调工具 → 走 RAG")
        return {"need_tool": False}
    return node


# ============================================================
# Node: ToolExecute — 执行工具，结果注入检索管道
# ============================================================
def _make_tool_execute_node():
    def node(state: AgentState) -> dict:
        from agent.tools import call_tool

        tool_name = state.get("tool_name", "weather")
        tool_args = state.get("tool_args", "Chongqing")

        print(f"  [ToolExecute] 执行: {tool_name}({tool_args})")
        result = call_tool(tool_name, city=tool_args)

        if result.get("success"):
            context = (
                f"{result['city']}当前温度{result['temperature']}，"
                f"体感温度{result['feels_like']}，"
                f"湿度{result['humidity']}，"
                f"风速{result['wind_speed']}，"
                f"天气状况：{result['weather_desc']}。"
            )
            retrieval = {
                "question": state["question"],
                "intent": "weather",
                "strategy": {"name": "ReAct 工具调用（天气查询）"},
                "results": [{"content": context, "source": "tool:weather", "score": 1.0}],
                "has_context": True,
                "context_text": context,
                "max_score": 1.0,
            }
        else:
            retrieval = {"has_context": False, "context_text": "", "results": []}

        return {
            "retrieval_results": retrieval,
            "has_context": retrieval.get("has_context", False),
            "intent": "weather",  # 覆盖 intent，让 ResponseGenerator 使用 weather prompt
        }
    return node


# ============================================================
# Node: RAGRetriever — 知识库检索
# ============================================================
def _make_rag_retrieve_node(retriever: RAGRetriever):
    def node(state: AgentState) -> dict:
        question = state["question"]
        intent = state.get("intent", "other")
        chat_history = state.get("chat_history")
        result = retriever.retrieve(question, intent=intent, chat_history=chat_history)
        strategy = result.get("strategy", {})
        print(f"  [RAGRetriever] {strategy.get('name')} | 命中={len(result['results'])}条, score={result['max_score']:.2f}, ctx={result['has_context']}")
        return {
            "retrieval_results": result,
            "has_context": result["has_context"],
        }
    return node


# ============================================================
# Node: ResponseGenerator — 生成回答
# ============================================================
def _make_response_generator_node(generator: ResponseGenerator):
    def node(state: AgentState) -> dict:
        result = generator.generate(
            question=state["question"],
            intent=state.get("intent", "other"),
            retrieval_result=state.get("retrieval_results"),
            chat_history=state.get("chat_history"),
        )
        print(f"  [ResponseGen] {len(result['answer'])}字, rag={result.get('used_rag')}, sources={len(result.get('sources',[]))}")
        return {
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "used_rag": result.get("used_rag", False),
        }
    return node


# ============================================================
# 条件函数
# ============================================================
def _route_after_intent(state: AgentState) -> str:
    """意图路由后：other 意图或天气关键词走 ReAct 决策"""
    question = state.get("question", "")
    if state.get("intent") == "other":
        return "react_decide"
    # 兜底：即使分类不是 other，只要涉及天气/实时数据，也走 ReAct
    weather_keywords = ["天气", "温度", "气温", "下雨", "下雪", "穿什么", "穿衣", "几度", "多少度", "冷不冷", "热不热", "带伞", "带雨伞", "带雨衣"]
    if any(kw in question for kw in weather_keywords):
        return "react_decide"
    return "rag_retrieve"


def _route_after_react(state: AgentState) -> str:
    """ReAct 决策后：需要工具就走工具节点"""
    if state.get("need_tool", False):
        return "tool_execute"
    return "rag_retrieve"


# ============================================================
# 图构建
# ============================================================
def build_agent_graph(
    router: IntentRouter,
    retriever: RAGRetriever,
    generator: ResponseGenerator,
    llm_client=None,
    model_name=None,
):
    """
    构建 LangGraph Multi-Agent 协作图 (v2.1)

    ┌─────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
    │ START   │────▶│ IntentRouter │────▶│ ReactDecide  │────▶│ ToolExecute  │
    └─────────┘     └──────┬───────┘     └──────┬───────┘     └──────┬───────┘
                           │  非other           │  NO_TOOL             │
                           ▼                    ▼                     ▼
                    ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
                    │ RAGRetriever │────▶│ ResponseGen  │────▶│     END      │
                    └──────────────┘     └──────────────┘     └──────────────┘
    """
    intent_node = _make_intent_router_node(router)
    react_node = _make_react_decide_node(llm_client, model_name)
    tool_node = _make_tool_execute_node()
    retrieve_node = _make_rag_retrieve_node(retriever)
    response_node = _make_response_generator_node(generator)

    graph = StateGraph(AgentState)

    graph.add_node("intent_router", intent_node)
    graph.add_node("react_decide", react_node)
    graph.add_node("tool_execute", tool_node)
    graph.add_node("rag_retrieve", retrieve_node)
    graph.add_node("response_generate", response_node)

    # 边
    graph.add_edge(START, "intent_router")

    # 条件分支：other → ReAct，非other → RAG
    graph.add_conditional_edges("intent_router", _route_after_intent, {
        "react_decide": "react_decide",
        "rag_retrieve": "rag_retrieve",
    })

    # ReAct 决策：需要工具 → 执行，不需要 → RAG
    graph.add_conditional_edges("react_decide", _route_after_react, {
        "tool_execute": "tool_execute",
        "rag_retrieve": "rag_retrieve",
    })

    # 汇合
    graph.add_edge("tool_execute", "response_generate")
    graph.add_edge("rag_retrieve", "response_generate")
    graph.add_edge("response_generate", END)

    compiled = graph.compile()

    def pipeline(question: str, chat_history=None) -> AgentState:
        initial_state: AgentState = {
            "question": question,
            "chat_history": chat_history or [],
            "intent": "", "intent_label": "", "intent_confidence": 0.0,
            "need_tool": False, "tool_name": "", "tool_args": "",
            "retrieval_results": None, "has_context": False,
            "answer": "", "sources": [], "used_rag": False,
        }
        print("=" * 50)
        print(f"[Agent Pipeline] {question[:50]}...")
        print("=" * 50)
        result = compiled.invoke(initial_state)
        print("=" * 50)
        print(f"[Done] intent={result.get('intent')} | rag={result.get('used_rag')} | {len(result.get('answer',''))}字")
        print("=" * 50)
        return result

    return pipeline
