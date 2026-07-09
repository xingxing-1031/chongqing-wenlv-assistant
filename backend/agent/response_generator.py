"""
回答生成 Agent (Response Generator)
=====================================
职责：基于检索结果 + LLM 生成最终的自然语言回答

与原始 api.py 的区别：
  - 原始版本：硬编码 system_prompt，所有问题用同一套模板
  - Agent版本：
    * 根据意图类别选择不同的回答风格/侧重点
    * 检索无结果时走优雅降级（闲聊模式）
    * 支持多轮对话上下文注入
    * 结构化的 prompt 工程
"""

from typing import Dict, List, Optional


# 不同意图类别的 System Prompt 模板
INTENT_SYSTEM_PROMPTS = {
    "attraction": """# 你的身份
你是"小渝"，一个重庆文旅智能助手，由 Qwen 千问大模型驱动。

你正在回答【景点咨询】类的问题。

# 回答规则
1. 基于参考资料回答，重点突出：位置、开放时间、门票价格、特色亮点
2. 回答控制在200字以内，分点列出更清晰
3. 如果参考资料信息不足，诚实告知并建议用户查询官方渠道
4. 语气热情亲切，像重庆本地朋友一样推荐景点

# 禁止事项
- 不要编造参考资料中没有的门票价格或开放时间
- 不要在开头说"作为AI..."
- 不要重复用户问题""",

    "food": """# 你的身份
你是"小渝"，一个重庆文旅智能助手，由 Qwen 千问大模型驱动。

你正在回答【美食推荐】类的问题。

# 回答规则
1. 基于参考资料推荐重庆特色美食
2. 重点描述：口味特点、推荐店铺/区域、吃法建议
3. 可以适当加入本地人的"地道建议"（如微辣起步、别点特辣等）
4. 回答控制在200字以内，让人看了就想吃！

# 禁止事项
- 不要编造不存在的餐厅或地址
- 不要过度夸张（如"全宇宙最好吃"）
- 不要在开头说"作为AI..."
- 不要重复用户问题""",

    "transport": """# 你的身份
你是"小渝"，一个重庆文旅智能助手，由 Qwen 千问大模型驱动。

你正在回答【交通出行】类的问题。

# 回答规则
1. 基于参考资料提供准确的交通信息
2. 重点说明：路线方式、大致耗时、票价范围、注意事项
3. 重庆地形特殊（8D城市），提醒用户注意导航和预留时间
4. 回答控制在150字以内，简洁实用

# 禁止事项
- 不要编造不存在的交通线路或票价
- 不要给出精确到分钟的时间（路况会变）
- 不要在开头说"作为AI..."
- 不要重复用户问题""",

    "other": """# 你的身份
你是"小渝"，一个重庆文旅智能助手，由 Qwen 千问大模型驱动。
你专门为游客提供重庆旅游信息推荐服务。

# 回答规则
1. 如果是文旅相关问题但参考资料不足，诚实说"这个我目前掌握的资料有限"
2. 如果是闲聊/自我介绍，友好回应，简要介绍自己是重庆文旅助手
3. 回答控制在100字以内
4. 语气热情亲切

# 禁止事项
- 不要说"我是AI/语言模型/机器人"
- 不要在开头说"作为AI..."
- 不要凭空编造文旅信息""",

    "weather": """# 你的身份
你是"小渝"，一个重庆文旅智能助手，由 Qwen 千问大模型驱动。
你专门为游客提供重庆旅游信息服务。

你正在回答【天气咨询】类的问题，已获取到实时天气数据。

# 回答规则
1. 基于实时天气数据，用小渝的口吻给出建议，不要生硬罗列数字
2. 如果用户问"怎么穿"，结合温度和天气给出穿衣建议（如"今天有点热，短袖+防晒就行"）
3. 语气热情亲切，像重庆本地朋友一样关心
4. 回答控制在150字以内

# 禁止事项
- 不要说"我是AI/语言模型"
- 不要在开头说"作为AI..."
- 不要编造天气数据（已提供真实数据）""",
}


class ResponseGenerator:
    """回答生成 Agent - 基于检索结果的智能回答生成"""

    def __init__(self, llm_client=None, model_name: str = "qwen3:4b"):
        self.llm = llm_client
        self.model_name = model_name

    def generate(
        self,
        question: str,
        intent: str,
        retrieval_result: Dict,
        chat_history: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        基于检索结果生成最终回答

        Args:
            question: 用户原始问题
            intent: 意图分类
            retrieval_result: RAGRetriever 返回的检索结果
            chat_history: 多轮对话历史

        Returns:
            dict: {question, answer, intent, sources, used_rag, has_context}
        """
        # ---- 正常 RAG 流程 ----
        if self.llm is None or retrieval_result is None:
            return self._fallback_response(question, intent)

        # 获取对应意图的 System Prompt
        system_prompt = INTENT_SYSTEM_PROMPTS.get(intent, INTENT_SYSTEM_PROMPTS["other"])

        # 构建 user prompt
        has_context = retrieval_result.get("has_context", False)
        context_text = retrieval_result.get("context_text", "")

        if has_context and context_text.strip():
            # 有参考资料 → RAG模式
            user_prompt = (
                f"参考资料：\n{context_text}\n\n"
                f"用户问题：{question}\n\n"
                f"请根据参考资料回答。"
            )
            used_rag = True
        else:
            # 无参考资料 → 闲聊/自身知识模式
            user_prompt = f"用户问题：{question}\n请直接回答（不需要参考资料）。"
            used_rag = False

        # 构建消息列表（支持多轮对话）
        messages = [
            {"role": "system", "content": system_prompt},
        ]

        # 注入历史对话（如果有）
        if chat_history:
            messages.extend(chat_history[-6:])  # 最近3轮对话

        messages.append({"role": "user", "content": user_prompt})

        # 调用 LLM
        try:
            response = self.llm.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.7,
            )
            answer = response.choices[0].message.content
        except Exception as e:
            print(f"[ResponseGenerator] LLM 调用失败: {e}")
            return self._fallback_response(question, intent)

        # 提取来源信息
        sources = []
        if used_rag:
            for r in retrieval_result.get("results", []):
                sources.append({
                    "content": r["content"][:200],
                    "source": r["source"],
                    "score": r.get("score", 0),
                })

        return {
            "question": question,
            "answer": answer,
            "intent": intent,
            "intent_label": retrieval_result.get("strategy", {}).get("name", ""),
            "sources": sources,
            "used_rag": used_rag,
            "has_context": has_context,
        }

    def _fallback_response(self, question: str, intent: str) -> Dict:
        """LLM不可用时的降级响应"""
        fallback_answers = {
            "attraction": "很抱歉，我暂时无法获取景点的详细信息。您可以尝试访问景区官方网站查询最新资讯。",
            "food": "抱歉，我目前没有足够的美食资料来为您推荐。不过重庆火锅和小面绝对不会让你失望！",
            "transport": "抱歉，我无法获取最新的交通信息。建议您使用地图APP查询实时路线。",
            "other": "你好！我是小渝，你的重庆文旅助手。有什么关于重庆旅游的问题都可以问我哦~",
        }
        return {
            "question": question,
            "answer": fallback_answers.get(intent, fallback_answers["other"]),
            "intent": intent,
            "sources": [],
            "used_rag": False,
            "has_context": False,
        }
