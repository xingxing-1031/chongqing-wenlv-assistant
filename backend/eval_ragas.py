"""
Ragas + 基础评估脚本
=====================
运行方式: venv\Scripts\activate && python eval_ragas.py

评估内容:
  1. 基础指标（不需要 LLM）：RAG命中率、意图准确率、平均分数
  2. Ragas 指标（需要 LLM）：上下文精确度、答案忠实度、答案相关性
"""
import sys
import os
from pathlib import Path

# 确保 backend 目录在 path 中
sys.path.insert(0, str(Path(__file__).parent))

import json
from datetime import datetime
from collections import defaultdict

from rag_service import build_vector_db, build_bm25_index
from agent import (
    IntentRouter, RAGRetriever, ResponseGenerator,
    build_agent_graph,
)
from eval_dataset import TEST_CASES

from openai import OpenAI

# ============================================================
# 配置
# ============================================================
OLLAMA_BASE = "http://localhost:11434/v1/"
OLLAMA_MODEL = "qwen3:4b"


def init_pipeline():
    """初始化 agent pipeline（复用 api.py 的逻辑）"""
    print("🚀 初始化评估环境...")

    # 禁用代理
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")

    # 向量库
    print("  📚 构建向量库...")
    db = build_vector_db()

    # BM25
    print("  🔍 构建 BM25 索引...")
    build_bm25_index()

    # LLM 客户端
    print(f"  🤖 连接 Ollama ({OLLAMA_MODEL})...")
    client = OpenAI(api_key="ollama", base_url=OLLAMA_BASE)

    # Agent 组件
    router = IntentRouter(llm_client=client)
    router.model_name = OLLAMA_MODEL
    retriever = RAGRetriever(db=db, llm_client=client, model_name=OLLAMA_MODEL)
    generator = ResponseGenerator(llm_client=client, model_name=OLLAMA_MODEL)
    pipeline = build_agent_graph(router, retriever, generator, llm_client=client, model_name=OLLAMA_MODEL)

    print("  ✅ 初始化完成！\n")
    return pipeline


def run_evaluation(pipeline):
    """运行所有测试用例，收集结果"""
    results = []
    total = len(TEST_CASES)

    for i, case in enumerate(TEST_CASES, 1):
        question = case["question"]
        expected_intent = case.get("expected_intent", "")

        print(f"[{i}/{total}] {question}")
        try:
            result = pipeline(question=question)
        except Exception as e:
            print(f"  ❌ 处理失败: {e}")
            results.append({
                "question": question,
                "ground_truth": case["ground_truth"],
                "expected_intent": expected_intent,
                "error": str(e),
            })
            continue

        # 提取上下文
        retrieval = result.get("retrieval_results") or {}
        contexts = [r["content"] for r in retrieval.get("results", [])]

        results.append({
            "question": question,
            "ground_truth": case["ground_truth"],
            "expected_intent": expected_intent,
            "answer": result.get("answer", ""),
            "contexts": contexts,
            "intent": result.get("intent", ""),
            "used_rag": result.get("used_rag", False),
            "max_score": retrieval.get("max_score", 0),
            "has_context": retrieval.get("has_context", False),
        })

        # 简要输出
        rag_mark = "✅RAG" if result.get("used_rag") else "❌无RAG"
        intent_match = "✓" if result.get("intent") == expected_intent else f"✗({result.get('intent')})"
        print(f"  {rag_mark} | intent={intent_match} | score={retrieval.get('max_score', 0):.2f} | {len(result.get('answer', ''))}字")

    return results


def compute_basic_metrics(results):
    """计算基础指标（不需要 LLM）"""
    total = len(results)
    errors = [r for r in results if "error" in r]
    valid = [r for r in results if "error" not in r]

    # RAG 命中率
    rag_hits = sum(1 for r in valid if r.get("used_rag"))
    rag_rate = rag_hits / len(valid) * 100 if valid else 0

    # 意图准确率
    intent_correct = sum(1 for r in valid if r.get("intent") == r.get("expected_intent"))
    intent_rate = intent_correct / len(valid) * 100 if valid else 0

    # 平均最高分数
    scores = [r["max_score"] for r in valid]
    avg_score = sum(scores) / len(scores) if scores else 0

    # 按意图分组
    by_intent = defaultdict(list)
    for r in valid:
        by_intent[r.get("expected_intent", "unknown")].append(r)

    intent_breakdown = {}
    for intent, items in by_intent.items():
        intent_breakdown[intent] = {
            "count": len(items),
            "rag_rate": sum(1 for r in items if r.get("used_rag")) / len(items) * 100,
            "avg_score": sum(r["max_score"] for r in items) / len(items),
        }

    return {
        "total": total,
        "errors": len(errors),
        "rag_hit_rate": round(rag_rate, 1),
        "intent_accuracy": round(intent_rate, 1),
        "avg_relevance_score": round(avg_score, 2),
        "by_intent": intent_breakdown,
    }


def compute_ragas_metrics(results):
    """使用 Ragas 计算高级指标"""
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms import LangchainLLMWrapper
        from langchain_community.chat_models import ChatOllama
    except ImportError as e:
        print(f"\n⚠️ Ragas 未安装，跳过高级评估: {e}")
        print("  安装命令: pip install ragas langchain-community")
        return None

    print("\n📊 运行 Ragas 高级评估...")

    # 用 Ollama 做评估 LLM
    eval_llm = LangchainLLMWrapper(ChatOllama(model=OLLAMA_MODEL, temperature=0))

    # 构建样本
    samples = []
    for r in results:
        if "error" in r:
            continue
        sample = SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r["ground_truth"],
        )
        samples.append(sample)

    score = evaluate(
        dataset=samples,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=eval_llm,
    )

    return {
        "faithfulness": round(float(score["faithfulness"]), 3),
        "answer_relevancy": round(float(score["answer_relevancy"]), 3),
        "context_precision": round(float(score["context_precision"]), 3),
        "context_recall": round(float(score["context_recall"]), 3),
    }


def generate_report(results, basic_metrics, ragas_metrics):
    """生成评估报告"""
    print("\n" + "=" * 60)
    print("  📋 RAG 系统评估报告")
    print("=" * 60)
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  模型: {OLLAMA_MODEL}")
    print(f"  测试用例: {basic_metrics['total']} 题")
    print(f"  错误数: {basic_metrics['errors']}")

    print("\n  ── 基础指标 ──")
    print(f"  RAG 命中率:        {basic_metrics['rag_hit_rate']}%")
    print(f"  意图准确率:        {basic_metrics['intent_accuracy']}%")
    print(f"  平均相关性分数:    {basic_metrics['avg_relevance_score']}")

    print("\n  ── 分领域统计 ──")
    print(f"  {'领域':<12} {'题目数':<8} {'RAG命中率':<12} {'平均分':<8}")
    print(f"  {'-'*40}")
    for intent, stats in basic_metrics["by_intent"].items():
        label = {"attraction": "景点咨询", "food": "美食推荐", "transport": "交通出行"}.get(intent, intent)
        print(f"  {label:<12} {stats['count']:<8} {stats['rag_rate']:.0f}%{'':<8} {stats['avg_score']:.2f}")

    if ragas_metrics:
        print("\n  ── Ragas 高级指标 ──")
        print(f"  上下文精确度 (Context Precision):  {ragas_metrics['context_precision']}")
        print(f"  上下文召回率 (Context Recall):     {ragas_metrics['context_recall']}")
        print(f"  答案忠实度 (Faithfulness):         {ragas_metrics['faithfulness']}")
        print(f"  答案相关性 (Answer Relevancy):     {ragas_metrics['answer_relevancy']}")

    print("\n  ── 逐题详情 ──")
    for i, r in enumerate(results, 1):
        q = r["question"]
        if "error" in r:
            print(f"  [{i}] ❌ {q} → 错误: {r['error']}")
        else:
            rag = "✅" if r["used_rag"] else "❌"
            intent_ok = "✓" if r["intent"] == r.get("expected_intent", "") else f"✗({r['intent']})"
            print(f"  [{i}] {rag} {intent_ok} {q} → {len(r['answer'])}字 | score={r['max_score']:.2f}")
            # 显示答案摘要
            preview = r["answer"].replace("\n", " ")[:80]
            print(f"       {preview}...")

    print("\n" + "=" * 60)

    # 保存 JSON 报告
    report_path = Path(__file__).parent / "eval_report.json"
    report_data = {
        "timestamp": datetime.now().isoformat(),
        "model": OLLAMA_MODEL,
        "basic_metrics": basic_metrics,
        "ragas_metrics": ragas_metrics,
        "details": [],
    }
    for r in results:
        detail = {
            "question": r["question"],
            "ground_truth": r.get("ground_truth", ""),
            "expected_intent": r.get("expected_intent", ""),
            "answer": r.get("answer", "")[:300],
        }
        if "error" in r:
            detail["error"] = r["error"]
        else:
            detail.update({
                "intent": r["intent"],
                "used_rag": r["used_rag"],
                "max_score": r["max_score"],
            })
        report_data["details"].append(detail)

    report_path.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  📄 完整报告已保存: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    # 1. 初始化
    pipeline = init_pipeline()

    # 2. 运行评估
    results = run_evaluation(pipeline)

    # 3. 基础指标
    basic_metrics = compute_basic_metrics(results)

    # 4. Ragas 高级指标（可选）
    ragas_metrics = compute_ragas_metrics(results)

    # 5. 生成报告
    generate_report(results, basic_metrics, ragas_metrics)
