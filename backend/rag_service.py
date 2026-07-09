"""
RAG 底层检索服务（Multi-Agent 架构基础设施）
功能：文档加载 → 文本分块 → Embedding 向量化 → ChromaDB 存储 → 向量检索 / BM25 关键词检索

在 v2.1 架构中的角色：
  由 agent/rag_retriever.py 调用，提供混合检索（向量+BM25）能力，
  结果被 Reranker 精排后交给 ResponseGenerator 生成回答。
"""
# ============================================================
# 镜像设置（必须在 import huggingface 之前！）
# ============================================================
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_URL"] = "https://hf-mirror.com"
# 强制离线：本地已有完整模型，绝不联网
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
from typing import List
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
import jieba

# 知识库路径
DOC_DIR = Path(__file__).parent.parent / "docs"
# 向量数据库持久化路径
CHROMA_DIR = Path(__file__).parent / "chroma_db"

# Embedding 模型 - 直接用本地快照路径（绝对不联网）
# 你之前下过的位置：E:\hqyj\models\embeddings\models--BAAI--bge-small-zh-v1.5\snapshots\<hash>
EMBEDDING_LOCAL_PATH = "E:/hqyj/models/embeddings/models--BAAI--bge-small-zh-v1.5/snapshots/7999e1d3359715c523056ef9478215996d62a620"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # 备用：如果本地路径失败就用这个走缓存


def load_documents():
    """加载 docs 目录下所有 .md 和 .txt 文档"""
    all_docs = []
    if not DOC_DIR.exists():
        print(f"⚠️  知识库目录不存在: {DOC_DIR}")
        return all_docs

    # 加载 .md 文件
    for file in DOC_DIR.glob("*.md"):
        try:
            loader = TextLoader(str(file), encoding="utf-8")
            all_docs.extend(loader.load())
        except Exception as e:
            print(f"❌ 加载 {file.name} 失败: {e}")

    # 加载 .txt 文件
    for file in DOC_DIR.glob("*.txt"):
        try:
            loader = TextLoader(str(file), encoding="utf-8")
            all_docs.extend(loader.load())
        except Exception as e:
            print(f"❌ 加载 {file.name} 失败: {e}")

    return all_docs


def split_documents(docs, chunk_size=400, chunk_overlap=80):
    """文本分块"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    return chunks


def get_embedding_model():
    """获取 Embedding 模型（首次使用会自动下载）"""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_LOCAL_PATH,  # 直接用本地绝对路径，最稳
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    return embeddings


def build_vector_db():
    """构建或加载 ChromaDB 向量数据库"""
    embeddings = get_embedding_model()

    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        # 已有向量库，直接加载
        print(f"📦 加载已有向量库: {CHROMA_DIR}")
        db = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings
        )
    else:
        # 重新构建
        print(f"📂 加载知识库文档 from: {DOC_DIR}")
        docs = load_documents()
        print(f"   共加载 {len(docs)} 个文档")

        if len(docs) == 0:
            raise ValueError(f"知识库为空！请在 {DOC_DIR} 目录下放一些 .md 或 .txt 文件")

        print(f"✂️  文本分块中...")
        chunks = split_documents(docs)
        print(f"   分块完成: {len(chunks)} 个文本块")

        print(f"🧮 构建向量数据库中...")
        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(CHROMA_DIR)
        )
        print(f"   向量库已保存到: {CHROMA_DIR}")

    return db


def search(db, query, k=3, score_threshold=0.3):
    """检索最相关的 k 个文本块（带相似度过滤）

    Args:
        db: Chroma 向量库实例
        query: 用户问题
        k: 返回 top-k 个结果
        score_threshold: 相似度阈值，低于此分数的结果会被过滤掉
                         ChromaDB 默认用 L2 距离，分数越低越相似
    Returns:
        (docs, max_score) - 命中的文档列表 和 最高相似度分数
    """
    # 带分数的检索（distance 越低越相关）
    results = db.similarity_search_with_relevance_scores(query, k=k)
    if not results:
        return [], 0.0

    # Chroma 默认 score=1-distance，范围 0~1，越接近 1 越相关
    # 过滤掉低分结果
    filtered = [(doc, score) for doc, score in results if score >= score_threshold]
    docs = [doc for doc, score in filtered]
    max_score = max((score for _, score in filtered), default=0.0)
    return docs, max_score


def rerank_search(db, query, k=3, rerank_pool=10, score_threshold=0.3):
    """带 Reranker 重排序的检索（两阶段检索）

    流程：
      阶段1（粗筛）：Chroma 向量检索 → 捞 rerank_pool 条
      阶段2（精排）：Cross-Encoder Reranker → 重新打分 → 返回 Top K

    Args:
        db: Chroma 向量库实例
        query: 用户问题
        k: 最终返回 top-k 个结果（精排后）
        rerank_pool: 粗筛时捞多少条给 Reranker 打分
        score_threshold: Chroma 相似度阈值

    Returns:
        (docs, max_score) - 兼容原 search 的返回值
    """
    # ---- 阶段1：向量粗筛（多捞一些，给 Reranker 更多候选） ----
    results = db.similarity_search_with_relevance_scores(query, k=rerank_pool)
    if not results:
        return [], 0.0

    filtered = [(doc, score) for doc, score in results if score >= score_threshold]
    if not filtered:
        return [], 0.0

    # 兼容 Reranker 的输入格式
    candidates = []
    for doc, score in filtered:
        candidates.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "score": score,
        })

    # ---- 阶段2：Reranker 精排 ----
    from agent.reranker import get_reranker
    reranker = get_reranker()
    reranked = reranker.rerank(query, candidates, top_k=k)

    # ---- 转回 LangChain Document 格式（兼容下游代码） ----
    from langchain_core.documents import Document
    final_docs = []
    for item in reranked:
        doc = Document(
            page_content=item["content"],
            metadata={
                "source": item["source"],
                "relevance_score": item["relevance_score"],
                "original_score": item["original_score"],
            }
        )
        final_docs.append(doc)

    max_score = max((item["relevance_score"] for item in reranked), default=0.0)
    return final_docs, max_score


# ============================================================
# BM25 关键词检索（混合检索第二阶段）
# ============================================================
_bm25_retriever = None
_bm25_documents = None


def _tokenize(text: str) -> List[str]:
    """用 jieba 分词（BM25 需要分词后的词列表）"""
    return list(jieba.cut(text))


def build_bm25_index():
    """构建 BM25 索引（启动时调用一次）"""
    global _bm25_retriever, _bm25_documents

    docs = load_documents()
    chunks = split_documents(docs)

    _bm25_documents = [chunk.page_content for chunk in chunks]
    tokenized_docs = [_tokenize(doc) for doc in _bm25_documents]
    _bm25_retriever = BM25Okapi(tokenized_docs)

    print(f"[BM25] 索引构建完成: {len(chunks)} 个文本块")
    return _bm25_retriever, _bm25_documents


def bm25_search(query: str, k: int = 10) -> List[dict]:
    """
    BM25 关键词检索

    Args:
        query: 用户问题
        k: 返回 top-k 个结果

    Returns:
        candidates: [{"content": ..., "source": "bm25", "score": ...}]
    """
    global _bm25_retriever, _bm25_documents

    if _bm25_retriever is None:
        build_bm25_index()

    tokenized_query = _tokenize(query)
    scores = _bm25_retriever.get_scores(tokenized_query)

    # 取 top-k
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    candidates = []
    for idx in top_indices:
        if scores[idx] > 0:  # 只取有匹配的
            candidates.append({
                "content": _bm25_documents[idx],
                "source": "bm25",
                "score": float(scores[idx]),
            })

    return candidates


# ============================================================
# 混合检索：向量 + BM25 → Reranker 精排
# ============================================================
def hybrid_search(db, query, k=3, pool=10):
    """
    三阶段混合检索：

      Chroma 向量检索（池=10条）──┐
        合并去重 → Reranker 精排 → Top K
      BM25 关键词检索（池=10条）──┘

    Args:
        db: Chroma 向量库实例
        query: 用户问题
        k: 精排后返回 top-k
        pool: 每路检索捞多少条

    Returns:
        (docs, max_score)
    """
    # ---- 阶段1a：Chroma 向量检索 ----
    chroma_results = db.similarity_search_with_relevance_scores(query, k=pool)
    chroma_candidates = []
    for doc, score in chroma_results:
        chroma_candidates.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "vector"),
            "score": score,
        })

    # ---- 阶段1b：BM25 关键词检索 ----
    bm25_candidates = bm25_search(query, k=pool)

    # ---- 合并去重（按内容前100字去重）----
    seen = set()
    combined = []
    for cand in chroma_candidates + bm25_candidates:
        key = cand["content"][:100]
        if key not in seen:
            seen.add(key)
            combined.append(cand)

    if not combined:
        return [], 0.0

    print(f"[Hybrid] 向量={len(chroma_candidates)}条 + BM25={len(bm25_candidates)}条 → 合并={len(combined)}条")

    # ---- 阶段2：Reranker 精排 ----
    from agent.reranker import get_reranker
    from langchain_core.documents import Document

    reranker = get_reranker()
    reranked = reranker.rerank(query, combined, top_k=k)

    final_docs = []
    for item in reranked:
        doc = Document(
            page_content=item["content"],
            metadata={
                "source": item["source"],
                "relevance_score": item["relevance_score"],
            }
        )
        final_docs.append(doc)

    max_score = max((item["relevance_score"] for item in reranked), default=0.0)
    return final_docs, max_score


if __name__ == "__main__":
    db = build_vector_db()
    print(f"\n✅ 向量库就绪！")

    # 测试检索
    test_query = "重庆有什么好吃的"
    print(f"\n🔍 测试检索: {test_query}")
    results = search(db, test_query, k=3)
    for i, r in enumerate(results, 1):
        print(f"\n--- 结果 {i} ---")
        print(f"内容: {r.page_content[:150]}...")
        print(f"来源: {r.metadata.get('source', 'unknown')}")
