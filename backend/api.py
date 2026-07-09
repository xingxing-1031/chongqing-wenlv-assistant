"""
FastAPI HTTP 接口 - v2.1 多Agent + ChatMemory版本
==================================================
v1 → v2 升级说明：
  v1: 线性RAG流程（问题 → 检索 → 生成）
  v2: 多Agent协作流程（问题 → 意图路由 → 智能检索 → 回答生成）

v2.1 新增：
  - 对话记忆管理（ChatMemory）：后端自动管理多轮对话历史
  - 新增 /api/chat/session 接口：前端只需传 session_id
  - 新增 /api/chat/clear 接口：清除会话历史
"""
import os
from typing import List, Optional, Dict
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

# 原有RAG服务（保留兼容）
from rag_service import build_vector_db, search, build_bm25_index

# 新：多Agent架构
from agent import (
    IntentRouter,
    RAGRetriever,
    ResponseGenerator,
    build_agent_graph,
    ChatMemory,
    get_chat_memory,
)

app = FastAPI(
    title="重庆文旅智能助手 API",
    version="2.1.0 (Multi-Agent + ChatMemory)",
    description="基于 RAG + 多Agent 的重庆旅游智能问答系统（支持对话记忆管理）",
)

# 允许跨域（小程序/H5 调用需要）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ollama 配置（兼容 OpenAI 接口）
OLLAMA_BASE_URL = "http://localhost:11434/v1/"
OLLAMA_API_KEY = "ollama"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b")

# 全局变量
db = None
client = None

# 多Agent管道（启动时初始化）
agent_pipeline = None

# 对话记忆管理器
chat_memory = None


@app.on_event("startup")
def startup_event():
    """启动时初始化向量库、Ollama客户端和多Agent管道"""
    global db, client, agent_pipeline, chat_memory
    print("=" * 50)
    print("🚀 启动重庆文旅智能助手后端服务 (Multi-Agent v2)")
    print("=" * 50)

    # 1. 初始化向量库
    print("\n📚 初始化 RAG 向量库...")
    db = build_vector_db()
    print("✅ 向量库就绪！")

    # 1.5 确保 localhost 不走代理（防止 VPN/代理干扰本地 Ollama）
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")
    print("🔒 已禁用 localhost 代理，确保直连 Ollama")

    # 1.5 构建 BM25 索引（混合检索）
    print("\n🔍 构建 BM25 关键词索引...")
    build_bm25_index()
    print("✅ BM25 索引就绪！")

    # 2. 初始化 Ollama 客户端
    print(f"\n🤖 初始化 Ollama 客户端（模型: {OLLAMA_MODEL}）...")
    client = OpenAI(
        api_key=OLLAMA_API_KEY,
        base_url=OLLAMA_BASE_URL
    )
    print("✅ Ollama 客户端就绪！")

    # 3. 初始化多Agent管道
    print("\n🔗 初始化多Agent协作管道...")
    router = IntentRouter(llm_client=client)
    router.model_name = OLLAMA_MODEL
    retriever = RAGRetriever(db=db, llm_client=client, model_name=OLLAMA_MODEL)
    generator = ResponseGenerator(llm_client=client, model_name=OLLAMA_MODEL)
    agent_pipeline = build_agent_graph(router, retriever, generator, llm_client=client, model_name=OLLAMA_MODEL)
    print("✅ Multi-Agent 管道就绪！")

    # 4. 初始化对话记忆管理器
    print("\n💬 初始化对话记忆管理器...")
    chat_memory = get_chat_memory(max_rounds=5, session_ttl=3600)
    print(f"✅ 对话记忆管理器就绪！(最多保留 5 轮, 会话超时 1 小时)")

    print("\n" + "=" * 50)
    print(f"🌐 服务已启动: http://0.0.0.0:8000")
    print(f"📖 API 文档: http://0.0.0.0:8000/docs")
    print("=" * 50 + "\n")


# ========== 数据模型 ==========

class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3


class SourceItem(BaseModel):
    content: str
    source: str
    score: Optional[float] = 0.0


class AskResponse(BaseModel):
    question: str
    answer: str
    intent: Optional[str] = None          # 新增：意图分类
    intent_label: Optional[str] = None     # 新增：意图中文标签
    sources: List[SourceItem]
    used_rag: Optional[bool] = True       # 新增：是否使用了RAG知识库


class ChatRequest(AskRequest):
    """支持多轮对话的请求"""
    history: Optional[List[Dict]] = None   # 对话历史 [{"role":"user","content":...}, ...]

    model_config = {
    "json_schema_extra": {
        "examples": [
            {
                "question": "你的问题",
                "history": [
                    {"role": "user", "content": "第一轮的问题"},
                    {"role": "assistant", "content": "第一轮的回答"}
                ]
            }
        ]
    }
}



class SessionChatRequest(BaseModel):
    """带session管理的对话请求"""
    session_id: Optional[str] = ""    # 会话ID，为空则自动创建
    question: str                     # 用户问题


class SessionChatResponse(AskResponse):
    """带session管理的对话响应"""
    session_id: str = ""              # 会话ID
    history_rounds: int = 0           # 当前已累积的对话轮数

@app.get("/")
def root():
    return {
        "name": "重庆文旅智能助手 API",
        "version": "2.0.0 (Multi-Agent)",
        "architecture": "LangGraph StateGraph - Multi-Agent Orchestration",
        "status": "running",
        "model": OLLAMA_MODEL,
        "agents": [
            {"name": "IntentRouter", "desc": "意图路由 - 识别用户问题类型"},
            {"name": "RAGRetriever", "desc": "智能检索 - 基于意图调整策略"},
            {"name": "ResponseGenerator", "desc": "回答生成 - 领域化Prompt工程"},
        ],
        "endpoints": {
            "ask": "POST /api/ask (多Agent问答)",
            "ask_chat": "POST /api/chat (带历史对话的多Agent问答)",
            "chat_session": "POST /api/chat/session (✨ 推荐 - 自动管理对话记忆)",
            "chat_clear": "POST /api/chat/clear (清除会话历史)",
            "search": "POST /api/search (纯检索)",
            "health": "GET /api/health",
        }
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": OLLAMA_MODEL,
        "ollama_url": OLLAMA_BASE_URL,
        "architecture": "multi-agent-v2",
        "agent_pipeline": "ready" if agent_pipeline is not None else "not_initialized"
    }


@app.post("/api/search")
def search_endpoint(req: AskRequest):
    """纯检索接口（不调用大模型）- 保持不变"""
    if db is None:
        raise HTTPException(status_code=503, detail="服务未就绪")

    try:
        results = search(db, req.question, k=req.top_k)
        sources = [
            SourceItem(
                content=r.page_content,
                source=r.metadata.get("source", "unknown")
            )
            for r in results
        ]
        return {"question": req.question, "sources": sources}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    多Agent问答接口（主接口）

    处理流程：
      用户问题 → IntentRouter(意图路由) → RAGRetriever(智能检索) → ResponseGenerator(回答生成) → 返回结果
    """
    global agent_pipeline

    # 兼容模式：如果Agent管道未初始化，降级为v1逻辑
    if agent_pipeline is None or db is None or client is None:
        raise HTTPException(status_code=503, detail="服务未就绪")

    try:
        # 运行多Agent管道
        result = agent_pipeline(question=req.question)

        # 格式化为响应
        sources = []
        for s in result.get("sources", []):
            sources.append(SourceItem(
                content=s.get("content", "")[:200],
                source=s.get("source", "unknown"),
                score=s.get("score", 0),
            ))

        return AskResponse(
            question=result["question"],
            answer=result["answer"],
            intent=result.get("intent"),
            intent_label=result.get("intent_label"),
            sources=sources,
            used_rag=result.get("used_rag", False),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent处理失败: {str(e)}")


@app.post("/api/chat", response_model=AskResponse)
def chat(req: ChatRequest):
    """
    多Agent对话接口（支持多轮对话）

    与 /api/ask 的区别：
      - 支持 chat_history 参数传入对话历史
      - Agent会参考前几轮对话来理解当前问题的上下文
    """
    global agent_pipeline

    if agent_pipeline is None or db is None or client is None:
        raise HTTPException(status_code=503, detail="服务未就绪")

    try:
        result = agent_pipeline(
            question=req.question,
            chat_history=req.history,
        )

        sources = []
        for s in result.get("sources", []):
            sources.append(SourceItem(
                content=s.get("content", "")[:200],
                source=s.get("source", "unknown"),
                score=s.get("score", 0),
            ))

        return AskResponse(
            question=result["question"],
            answer=result["answer"],
            intent=result.get("intent"),
            intent_label=result.get("intent_label"),
            sources=sources,
            used_rag=result.get("used_rag", False),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent处理失败: {str(e)}")


@app.post("/api/chat/session", response_model=SessionChatResponse)
def chat_session(req: SessionChatRequest):
    """
    带会话记忆的多Agent对话接口（⭐ 推荐使用）

    无需手动管理历史，后端自动记录。

    使用方式：
      第一轮: {"session_id": "", "question": "洪崖洞在哪里"}
              → 返回答案 + session_id "abc12345"
      第二轮: {"session_id": "abc12345", "question": "那几点关门"}
              → 自动带上第一轮的历史，返回回答 + 更新后的session_id

    返回字段：
      - session_id: 会话ID（第一轮为空时会自动生成）
      - history_rounds: 当前已累积的对话轮数
      - 其他字段同 /api/ask
    """
    global agent_pipeline, chat_memory

    if agent_pipeline is None or db is None or client is None or chat_memory is None:
        raise HTTPException(status_code=503, detail="服务未就绪")

    try:
        # 1. 获取或创建会话
        session_id = chat_memory.get_or_create_session(req.session_id)

        # 2. 获取历史对话
        history = chat_memory.get_history(session_id)
        print(f"\n[SessionChat] 会话: {session_id} | 历史: {len(history)//2} 轮")

        # 3. 运行Agent管道（带上历史）
        result = agent_pipeline(
            question=req.question,
            chat_history=history,
        )

        # 4. 保存本轮问答到历史
        chat_memory.add_turn(
            session_id=session_id,
            user_message=req.question,
            assistant_message=result.get("answer", ""),
        )

        # 5. 格式化返回
        sources = []
        for s in result.get("sources", []):
            sources.append(SourceItem(
                content=s.get("content", "")[:200],
                source=s.get("source", "unknown"),
                score=s.get("score", 0),
            ))

        # 获取当前轮数
        current_history = chat_memory.get_history(session_id)
        rounds = len(current_history) // 2

        return SessionChatResponse(
            session_id=session_id,
            history_rounds=rounds,
            question=result["question"],
            answer=result["answer"],
            intent=result.get("intent"),
            intent_label=result.get("intent_label"),
            sources=sources,
            used_rag=result.get("used_rag", False),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent处理失败: {str(e)}")


@app.post("/api/chat/clear")
def clear_session(req: SessionChatRequest):
    """清除指定会话的历史记录"""
    global chat_memory
    if chat_memory is None:
        raise HTTPException(status_code=503, detail="服务未就绪")

    if req.session_id:
        chat_memory.clear_session(req.session_id)
        return {"status": "cleared", "session_id": req.session_id}
    return {"status": "no_session_id_provided"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
