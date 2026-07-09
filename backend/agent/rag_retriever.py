"""
RAG 检索 Agent (RAG Retriever)
===============================
职责：根据意图分类，从向量库中检索最相关的知识片段

与原始 rag_service.py 的区别：
  - 原始版本：所有问题走同一套检索逻辑
  - Agent版本：
    * 根据意图类别调整检索策略（不同领域用不同的 top_k / score_threshold）
    * 支持领域过滤（如美食问题优先检索美食相关文档）
    * 返回结构化检索结果，包含来源元数据
"""

from typing import List, Dict, Tuple, Optional
import sys
import os

# ============================================================
# 镜像设置（必须在 import huggingface 之前）
# ============================================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_URL"] = "https://hf-mirror.com"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path

# 导入原有 RAG 服务模块（复用已有逻辑）
sys.path.insert(0, str(Path(__file__).parent))
from rag_service import build_vector_db, search, rerank_search, hybrid_search


class RAGRetriever:
    """知识检索 Agent - 基于意图的智能检索"""

    # 不同意图类别的检索策略配置
    RETRIEVAL_STRATEGIES = {
        "attraction": {
            "top_k": 3,                # 精排后返回 3 条
            "rerank_pool": 10,         # 先捞 10 条给 Reranker 打分
            "score_threshold": 0.05,   # 第一阶段 Chroma 阈值（大幅放宽，交给 Reranker 精排）
            "description": "景点咨询检索（Rerank 精排）",
        },
        "food": {
            "top_k": 3,
            "rerank_pool": 8,
            "score_threshold": 0.05,
            "description": "美食推荐检索（Rerank 精排）",
        },
        "transport": {
            "top_k": 3,
            "rerank_pool": 8,
            "score_threshold": 0.05,
            "description": "交通信息检索（Rerank 精排）",
        },
        "other": {
            "top_k": 2,
            "rerank_pool": 10,          # 调大 pool，防止漏搜
            "score_threshold": 0.05,
            "description": "通用检索（Rerank 精排）",
        },
    }

    # 查询扩展的 Prompt 模板
    QUERY_EXPANSION_PROMPT = """你是一个查询改写助手。你的任务是根据对话历史，把用户的问题补充完整。

规则：
1. 如果问题已经完整（包含明确主语），直接原样输出
2. 如果问题缺少主语（如"它"、"这个"、"那里"等代词），根据历史补全
3. 只补全主语，不要添加新信息或编造内容
4. 只输出改写后的问题，不要输出其他内容

示例：
历史：用户问"洪崖洞在哪里"
当前问题："几点关门"
改写后："洪崖洞几点关门"

历史：用户问"推荐重庆火锅"
当前问题："哪家最正宗"
改写后："重庆火锅哪家最正宗"

历史：用户问"解放碑怎么去"
当前问题："门票多少钱"
改写后："解放碑门票多少钱"
"""

    def __init__(self, db=None, llm_client=None, model_name=None):
        """
        Args:
            db: 已初始化的 ChromaDB 向量库实例
            llm_client: OpenAI 兼容的 LLM 客户端（用于查询扩展）
            model_name: 模型名称
        """
        self.db = db
        self.llm = llm_client
        self.model_name = model_name
        self._initialized = db is not None

    def initialize(self) -> None:
        """初始化向量库（延迟加载）"""
        if not self._initialized:
            self.db = build_vector_db()
            self._initialized = True

    def _expand_query(self, question: str, chat_history: Optional[List[Dict]] = None) -> str:
        """
        查询扩展：根据对话历史补充完整问题

        "几点关灯" + 历史"洪崖洞在哪里" → "洪崖洞几点关灯"

        Args:
            question: 用户当前问题
            chat_history: 之前的对话历史

        Returns:
            扩展后的完整问题
        """
        # 没有历史或没有 LLM 时，直接用原始问题
        if not chat_history or self.llm is None or self.model_name is None:
            return question

        # 如果问题已经包含明确的地理/景点名词，不需要扩展
        explicit_subjects = [
            "洪崖洞", "解放碑", "磁器口", "三峡", "大足石刻", "武隆",
            "长江", "嘉陵江", "朝天门", "千厮门", "江北", "南岸",
            "重庆", "重庆北", "重庆西", "江北机场", "小什字",
            "八一路", "沧白路", "临江门", "较场口",
        ]
        for subject in explicit_subjects:
            if subject in question:
                return question

        # 同样检查是否已包含指代词替换后的结果（主语已补全）
        if len(question) > 10 and any(kw in question for kw in ["附近", "怎么去", "路线", "吃", "美食"]):
            return question

        try:
            # 把历史对话压缩成文本
            history_text = ""
            for msg in chat_history[ -4: ]:  # 最近 2 轮
                role = "用户" if msg.get("role") == "user" else "助手"
                history_text += f"{role}：{msg.get('content', '')}\n"

            messages = [
                {"role": "system", "content": self.QUERY_EXPANSION_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"对话历史：\n{history_text}\n"
                        f"当前问题：{question}\n"
                        f"改写后："
                    ),
                },
            ]

            response = self.llm.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=50,
            )
            expanded = response.choices[0].message.content.strip()
            # 去掉可能带上的引号
            expanded = expanded.strip('"').strip("'").strip('"')

            if expanded:
                print(f"  [QueryExpansion] '{question[:30]}...' → '{expanded[:50]}...'")
                return expanded

        except Exception as e:
            print(f"  [QueryExpansion] 扩展失败，使用原始问题: {e}")

        return question

    def retrieve(
        self,
        question: str,
        intent: str = "other",
        chat_history: Optional[List[Dict]] = None,
        strategy_override: Optional[Dict] = None,
    ) -> Dict:
        """
        根据问题 + 意图进行智能检索

        Args:
            question: 用户问题
            intent: 意图分类（attraction/food/transport/other）
            strategy_override: 可选的检索策略覆盖

        Returns:
            dict: {
                "question": 原始问题,
                "intent": 意图类别,
                "strategy": 使用的检索策略,
                "results": [
                    {
                        "content": 文本内容,
                        "source": 来源文件名,
                        "score": 相似度分数,
                    }
                ],
                "has_context": bool,       # 是否有有效上下文
                "context_text": str,        # 合并后的上下文文本,
                "max_score": float,         # 最高相似度分数
            }
        """
        if not self._initialized:
            self.initialize()

        # 查询扩展：根据对话历史补全问题
        original_question = question  # 保留原问题用于返回
        question = self._expand_query(question, chat_history)

        # 获取该意图对应的检索策略
        strategy = (
            strategy_override or self.RETRIEVAL_STRATEGIES.get(intent, self.RETRIEVAL_STRATEGIES["other"])
        )
        top_k = strategy.get("top_k", 3)
        rerank_pool = strategy.get("rerank_pool", 10)
        threshold = strategy.get("score_threshold", 0.3)

        # 执行检索（带 Reranker 精排）
        docs, max_score = hybrid_search(
            self.db,
            question,
            k=top_k,
            pool=rerank_pool,
        )

        # 结构化返回结果
        results = []
        for doc in docs:
            # 从 metadata 里取 Reranker 的 relevance_score，没有则回退到 original_score
            relevance_score = doc.metadata.get("relevance_score", 0)
            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "score": relevance_score,  # 用 Reranker 的真实分数，不是 max_score！
            })

        context_text = "\n\n".join([r["content"] for r in results])
        # Reranker 分数 > 0 通常表示相关，负数表示不相关
        has_context = len(context_text.strip()) > 50 and max_score > 0

        return {
            "question": original_question,
            "expanded_question": question if question != original_question else None,
            "intent": intent,
            "strategy": {
                "name": strategy.get("description", "默认策略"),
                "top_k": top_k,
                "threshold": threshold,
            },
            "results": results,
            "has_context": has_context,
            "context_text": context_text,
            "max_score": max_score,
        }

    def retrieve_raw(self, query: str, k: int = 3) -> Tuple[list, float]:
        """兼容旧接口的原始检索方法（带 Reranker）"""
        if not self._initialized:
            self.initialize()
        return hybrid_search(self.db, query, k=k)
