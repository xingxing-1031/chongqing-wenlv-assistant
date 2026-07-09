# 🏯 重庆文旅智能助手

基于 **RAG + Multi-Agent 协同架构** 的垂直领域智能问答系统。面向重庆旅游场景，支持景点咨询、美食推荐、交通出行、天气查询。后端基于 LangGraph 实现多 Agent 协作编排，前端 UniApp 跨端开发。

---

## 🎯 技术亮点

| 特性 | 说明 |
|------|------|
| **Multi-Agent 协作** | LangGraph StateGraph 编排（意图路由→ReAct决策→检索/工具→回答生成） |
| **混合检索 + Reranker** | 向量检索 + BM25 双通道并行 → BGE-Reranker-v2-m3 Cross-Encoder 精排 |
| **ReAct Tool Calling** | 关键词硬匹配 + LLM 语义判断双层决策，集成天气查询工具 |
| **多轮对话** | ChatMemory session 级记忆 + Query Expansion 查询扩展 |
| **量化评估** | 13 题标准化测试集，RAG 命中率 100%、意图准确率 84.6% |
| **跨端前端** | UniApp 一套代码，H5 / 微信小程序多端通用 |

---

## 🏗️ 项目结构

```
chongqing-wenlv-assistant/
├── backend/                     # Python Multi-Agent 后端
│   ├── api.py                   # FastAPI 接口（v2.1，6个端点）
│   ├── rag_service.py           # RAG 底层基础设施（文档加载/分块/Embedding/向量检索/BM25）
│   ├── run.py                   # 一键启动
│   ├── requirements.txt         # Python 依赖
│   ├── eval_dataset.py          # 评估测试数据集（13题）
│   ├── eval_ragas.py            # 评估脚本（基础指标 + Ragas）
│   └── agent/                   # Multi-Agent 模块
│       ├── graph.py             # LangGraph StateGraph 编排图
│       ├── intent_router.py     # 意图路由 Agent
│       ├── rag_retriever.py     # 智能检索 Agent（查询扩展 + 意图策略）
│       ├── response_generator.py # 回答生成 Agent（领域化 Prompt）
│       ├── reranker.py          # Cross-Encoder 重排序
│       ├── tools.py             # ReAct 工具集（天气查询）
│       └── chat_memory.py       # 多轮对话记忆管理
├── docs/                        # 知识库（10篇真实数据文档）
│   ├── 01-洪崖洞.md
│   ├── 02-解放碑.md
│   ├── 03-磁器口古镇.md
│   ├── 04-长江三峡.md
│   ├── 05-重庆火锅.md
│   ├── 06-重庆小面.md
│   ├── 07-重庆交通.md
│   ├── 08-长江索道.md
│   ├── 09-南山一棵树.md
│   └── 10-重庆两江夜游.md
├── uniapp/                      # UniApp 前端（Vue 2）
│   ├── api/rag.js               # 后端接口封装
│   ├── pages/
│   │   ├── index/index.vue      # 聊天主页面
│   │   └── about/about.vue      # 关于页面
│   ├── App.vue
│   ├── main.js
│   ├── pages.json
│   └── manifest.json
└── README.md
```

---

## 🏛️ Agent 架构

```
用户问题
    │
    ▼
IntentRouter（意图路由）
    │ 分类：attraction / food / transport / other
    │
    ├─── other/天气关键词 ──▶  ReactDecide（ReAct 决策）
    │                              │
    │                          TOOL │ NO_TOOL
    │                              ▼       ▼
    │                      ToolExecute    RAGRetriever
    │                      (天气查询)     (混合检索)
    │                              │       │
    │                              ▼       ▼
    ├─── attraction/food/transport ──▶  RAGRetriever（智能检索）
    │                                    │ Query Expansion + 混合检索
    │                                    ▼
    └──────────────▶  ResponseGenerator（回答生成）
                          │
                          ▼
                      最终回答
```

### Agent 职责

| Agent | 职责 |
|-------|------|
| **IntentRouter** | LLM 零样本分类 + 关键词降级回退，结合 Query Expansion 处理多轮指代 |
| **RAGRetriever** | 向量（ChromaDB）+ BM25（jieba + rank-bm25）双通道 → Reranker 精排 |
| **ResponseGenerator** | 按意图领域选择 System Prompt，支持多轮上下文注入 |
| **ReActDecide** | 关键词硬匹配 + LLM 语义判断双层决策，决定是否调用外部工具 |
| **ToolExecute** | 执行工具调用（天气 API），结果经 LLM 润色后返回 |
| **ChatMemory** | Session 级记忆管理（5轮/1h TTL），前后端自动同步 |

---

## 🛠️ 技术栈

| 层 | 技术 |
|----|------|
| **Agent 编排** | LangGraph StateGraph + 条件分支 |
| **大模型** | Ollama + Qwen3:4b |
| **Embedding** | BAAI/bge-small-zh-v1.5 |
| **向量库** | ChromaDB |
| **关键词检索** | BM25（jieba + rank-bm25） |
| **重排序** | BGE-Reranker-v2-m3（568M, Cross-Encoder） |
| **后端** | Python 3.13 / FastAPI |
| **前端** | UniApp（Vue 2, 跨端） |
| **工具** | wttr.in 天气 API |

---

## 🚀 快速开始

### 1. 环境准备

- Python 3.12+
- [Ollama](https://ollama.com/download)

```bash
# 拉取模型
ollama pull qwen3:4b
```

### 2. 启动后端

```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
python run.py
```

启动后访问 `http://localhost:8000/docs` 查看 API 文档。

### 3. 启动前端

用 HBuilderX 打开 `uniapp/` 目录 → 运行 → 运行到浏览器 → Chrome。自动打开 `http://localhost:5173`。

### 4. 测试接口

**单轮问答（兼容旧版）：**
```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "洪崖洞几点关灯"}'
```

**多轮对话（推荐）：**
```bash
# 第1轮
curl -X POST http://localhost:8000/api/chat/session \
  -H "Content-Type: application/json" \
  -d '{"session_id": "", "question": "洪崖洞在哪里"}'

# 第2轮（使用返回的 session_id）
curl -X POST http://localhost:8000/api/chat/session \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "question": "那几点关灯"}'
```

---

## 📊 API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 服务信息 |
| `/api/health` | GET | 健康检查 |
| `/api/ask` | POST | 单轮问答 |
| `/api/chat` | POST | 多轮对话（手动传 history） |
| `/api/chat/session` | POST | ⭐ 多轮对话（自动管理 session） |
| `/api/chat/clear` | POST | 清除对话会话 |
| `/api/search` | POST | 纯检索（不调大模型） |

---

## 📈 评估结果

运行评估脚本：

```bash
cd backend
python eval_ragas.py
```

13 题标准化测试集结果：

| 指标 | 数值 |
|------|------|
| RAG 命中率 | 100% |
| 意图准确率 | 84.6% |
| Reranker 平均分 | 5.06 |

分领域：

| 领域 | 题目数 | RAG 命中率 | 平均分 |
|------|--------|-----------|--------|
| 景点咨询 | 6 | 100% | 5.00 |
| 美食推荐 | 4 | 100% | 5.70 |
| 交通出行 | 3 | 100% | 4.33 |

---

## 🔧 常见问题

### 后端启动报 "No module named fastapi"
```bash
pip install -r requirements.txt
```

### 后端启动报 "Connection refused: 11434"
Ollama 未运行，启动 Ollama 应用。

### 回答很慢
Qwen3:4b 模型推理需要 2-3 秒，属正常现象。Reranker 首次加载需 ~10 秒。

### 想更新知识库
将新文档放入 `docs/` 目录，删除 `backend/chroma_db/` 后重启即可重建索引。

---

## 📜 许可证

MIT
