"""
多Agent协作架构 - 重庆文旅智能助手 v2.1
===========================================
架构说明：
  用户问题 → 意图路由 → ReAct决策 → 工具执行/RAG检索 → 回答生成 → 最终回答

Agent 职责：
  1. IntentRouter (意图路由)   - 判断用户想问什么：景点/美食/交通/其他
  2. RAGRetriever (知识检索)    - 从向量库检索相关内容（含查询扩展）
  3. ResponseGenerator (回答生成) - 基于检索结果 + LLM 生成最终回答
  4. ChatMemory (对话记忆)       - 管理多轮对话的session级历史
  5. ReAct Tool Calling          - LLM自主决策是否调用外部工具（天气查询等）

编排方式：LangGraph StateGraph（有向状态图）+ 条件分支（add_conditional_edges）
"""

from .intent_router import IntentRouter, route_question, INTENT_CATEGORIES
from .rag_retriever import RAGRetriever
from .response_generator import ResponseGenerator
from .graph import build_agent_graph
from .chat_memory import ChatMemory, get_chat_memory
from .reranker import Reranker, get_reranker

__all__ = [
    "IntentRouter",
    "route_question",
    "INTENT_CATEGORIES",
    "RAGRetriever",
    "ResponseGenerator",
    "build_agent_graph",
    "ChatMemory",
    "get_chat_memory",
    "Reranker",
    "get_reranker",
]
