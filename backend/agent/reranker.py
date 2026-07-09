"""
Reranker 重排序模块
====================
功能：使用 Cross-Encoder 模型对检索结果进行精排，
      解决向量检索"分数都一样、排不出谁更相关"的问题。

流程：
  Chroma 粗筛 N 条 → Reranker 逐条打分 → 返回精排 Top K

原理：
  向量检索（双编码器）：query 和 doc 分别编码，余弦相似度
  Reranker（交叉编码器）：query 和 doc 拼接后一起过 Transformer，
      能更精准地捕捉 query 和 doc 之间的语义匹配关系
"""

import os
import torch
from typing import List, Dict, Optional
from transformers import XLMRobertaForSequenceClassification, XLMRobertaTokenizer

# ============================================================
# 模型路径配置
# ============================================================
# 本地缓存路径（已下载好，离线可用）
RERANKER_CACHE_PATH = (
    "C:/Users/21078/.cache/huggingface/hub/"
    "models--BAAI--bge-reranker-v2-m3/"
    "snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
)
# 模型名称（备用，如果本地缓存不可用时联网下载）
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"


class Reranker:
    """
    Cross-Encoder 重排序器

    使用方式：
        reranker = Reranker()
        results = reranker.rerank("洪崖洞在哪里", [
            {"content": "洪崖洞位于重庆渝中区...", "score": 0.63},
            {"content": "重庆火锅以麻辣鲜香著称...", "score": 0.63},
        ])
        # 返回结果按新分数从高到低排序，每条带上新的 relevance_score
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Args:
            model_path: 模型路径，默认用本地缓存路径
        """
        self._model = None
        self._tokenizer = None
        self.model_path = model_path or RERANKER_CACHE_PATH
        self._device = self._detect_device()

    def _detect_device(self) -> str:
        """检测可用设备（CPU / CUDA）"""
        if torch.cuda.is_available():
            return "cuda"
        # 也可检查 MPS (Apple Silicon)
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def initialize(self) -> None:
        """延迟加载模型（首次调用 rerank 时自动初始化）"""
        if self._model is not None:
            return

        print(f"[Reranker] 加载模型到 {self._device} ...")
        print(f"[Reranker] 模型路径: {self.model_path}")

        self._tokenizer = XLMRobertaTokenizer.from_pretrained(self.model_path)
        self._model = XLMRobertaForSequenceClassification.from_pretrained(
            self.model_path
        )
        self._model.to(self._device)
        self._model.eval()  # 切换到评估模式（关闭 dropout 等）

        print(f"[Reranker] 模型加载完成！({self._model.num_parameters()/1e6:.0f}M 参数)")

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 3,
        batch_size: int = 8,
    ) -> List[Dict]:
        """
        对检索结果进行重排序

        Args:
            query: 用户原始问题
            documents: Chroma 检索结果列表，每项包含 content/score/source 等字段
            top_k: 返回前几条最相关结果
            batch_size: 批处理大小（控制显存/内存占用）

        Returns:
            按新分数从高到低排序的结果列表，每条新增 relevance_score 字段
        """
        self.initialize()

        if not documents:
            return []

        # 提取所有文本内容
        passages = [doc["content"] for doc in documents]

        # 构造 (query, passage) 对
        pairs = [[query, p] for p in passages]

        # 分批推理，避免一次性把所有文本都塞进模型
        all_scores = []
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i : i + batch_size]
            inputs = self._tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            # 把输入也移到相同设备
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits
            # Cross-Encoder 输出形状: (batch_size, num_labels)
            # bge-reranker-v2-m3 是二分类，取 logits[:, 0]
            batch_scores = logits[:, 0].cpu().tolist()
            all_scores.extend(batch_scores)

        # 将新分数合并到原结果中，并排序
        reranked = []
        for doc, score in zip(documents, all_scores):
            reranked.append({
                **doc,
                "relevance_score": round(score, 4),  # 新分数
                "original_score": doc.get("score", 0),  # 保留原 Chroma 分数供对比
            })

        # 按 relevance_score 从高到低排序
        reranked.sort(key=lambda x: x["relevance_score"], reverse=True)

        return reranked[:top_k]


# ============================================================
# 全局单例（类似 chat_memory.py 的模式）
# ============================================================
_default_reranker: Optional[Reranker] = None


def get_reranker() -> Reranker:
    """获取全局唯一的 Reranker 实例（单例模式）"""
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = Reranker()
    return _default_reranker
