"""
意图路由 Agent (Intent Router)
==============================
职责：接收用户问题，判断用户想问什么类型的文旅问题
输出：意图分类（景点/美食/交通/其他）+ 原始问题

为什么需要这个 Agent？
  - 不同领域的问题应该用不同的检索策略和回答风格
  - 景点问题：侧重位置、门票、开放时间
  - 美食问题：侧重推荐、口味、店铺地址
  - 交通问题：侧重路线、票价、运营时间
  - 其他：走通用RAG或闲聊

实现方式：
  - 使用 LLM 进行零样本分类（few-shot prompt）
  - 也可以后续替换为轻量级规则/小模型分类器
"""

from typing import Dict, Literal, Optional

# 意图类别定义
INTENT_CATEGORIES = {
    "attraction": "景点咨询",
    "food": "美食推荐",
    "transport": "交通出行",
    "other": "其他问题",
}

# 意图路由的 Prompt 模板
INTENT_ROUTER_PROMPT = """你是一个意图分类器，负责判断用户问题的类型。
请根据用户的输入，从以下4个类别中选择最匹配的一个：

1. attraction (景点咨询) - 问景点、景区、旅游地点相关的问题
   例如：洪崖洞在哪？解放碑有什么好玩的？三峡怎么玩？

2. food (美食推荐) - 问吃的、喝的、餐厅、小吃相关问题
   例如：重庆火锅哪家好？小面怎么吃？有什么特色美食？

3. transport (交通出行) - 问交通方式、路线、票价、出行工具
   例如：怎么去洪崖洞？轻轨几号线？机场大巴在哪？

4. other (其他问题) - 不属于以上三类的任何问题
   例如：你好、你是谁、天气怎么样、闲聊等

只输出类别名称（attraction / food / transport / other），不要输出其他内容。"""

# 少量示例用于提高分类准确率
FEW_SHOT_EXAMPLES = [
    ("洪崖洞晚上几点关门？", "attraction"),
    ("重庆火锅哪家正宗？", "food"),
    ("从江北机场到解放碑怎么坐车？", "transport"),
    ("你好，介绍一下你自己", "other"),
    ("磁器口古镇有什么特产？", "food"),
    ("长江索道排队要多久？", "attraction"),
    ("重庆小面和成都担担面区别？", "food"),
    ("重庆北站到朝天门怎么走？", "transport"),
]


class IntentRouter:
    """意图路由 Agent"""

    def __init__(self, llm_client=None):
        """
        Args:
            llm_client: OpenAI 兼容的客户端实例（Ollama）
        """
        self.llm = llm_client
        self.model_name = None  # 由外部注入

    def classify(self, question: str) -> Dict:
        """
        对用户问题进行意图分类

        Args:
            question: 用户输入的原始问题

        Returns:
            dict: {
                "intent": 意图类别 (attraction/food/transport/other),
                "intent_label": 中文标签,
                "confidence": 置信度 (0-1),
                "original_question": 原始问题
            }
        """
        if self.llm is not None and self.model_name is not None:
            return self._llm_classify(question)
        else:
            # 无LLM时降级为关键词匹配
            return self._rule_classify(question)

    def _llm_classify(self, question: str) -> Dict:
        """使用 LLM 进行意图分类"""
        # 构建 few-shot 示例
        few_shot_text = "\n".join(
            f"  输入: \"{q}\" → 类别: {a}" for q, a in FEW_SHOT_EXAMPLES[:3]
        )

        messages = [
            {"role": "system", "content": INTENT_ROUTER_PROMPT},
            {
                "role": "user",
                "content": (
                    f"参考示例:\n{few_shot_text}\n\n"
                    f"现在请分类以下问题:\n"
                    f'输入: "{question}" → 类别:'
                ),
            },
        ]

        try:
            response = self.llm.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.1,  # 低温度保证分类稳定
            )
            raw_intent = response.choices[0].message.content.strip().lower()
            intent = self._normalize_intent(raw_intent)
            return {
                "intent": intent,
                "intent_label": INTENT_CATEGORIES.get(intent, INTENT_CATEGORIES["other"]),
                "confidence": 0.9 if intent != "other" else 0.7,
                "original_question": question,
            }
        except Exception as e:
            print(f"[IntentRouter] LLM 分类失败，降级为规则匹配: {e}")
            return self._rule_classify(question)

    def _rule_classify(self, question: str) -> Dict:
        """基于关键词规则的简单分类（无LLM时使用）"""
        q_lower = question.lower()

        # 关键词映射
        attraction_keywords = [
            "景点", "景区", "游玩", "旅游地", "打卡", "观光", "游览",
            "洪崖洞", "解放碑", "磁器口", "三峡", "大足石刻", "武隆",
            "门票", "开放时间", "景点介绍", "风景区", "古镇", "夜景",
            "关门", "开门", "几点", "营业时间", "票价", "参观", "拍照",
            "关灯", "亮灯", "灯光秀", "灯光",
        ]
        food_keywords = [
            "美食", "好吃", "吃", "火锅", "小面", "串串", "酸辣粉",
            "餐厅", "小吃", "特色菜", "推荐", "味道", "辣", "口味",
            "毛血旺", "江湖菜", "烧烤", "夜宵", "早餐",
        ]
        transport_keywords = [
            "交通", "怎么去", "坐车", "地铁", "轻轨", "公交", "打车",
            "路线", "票价", "机场", "火车站", "码头", "索道", "过江",
            "出租车", "网约车", "导航", "距离",
        ]

        scores = {
            "attraction": sum(1 for kw in attraction_keywords if kw in q_lower),
            "food": sum(1 for kw in food_keywords if kw in q_lower),
            "transport": sum(1 for kw in transport_keywords if kw in q_lower),
        }

        max_intent = max(scores, key=scores.get)
        if scores[max_intent] == 0:
            max_intent = "other"

        return {
            "intent": max_intent,
            "intent_label": INTENT_CATEGORIES.get(max_intent, INTENT_CATEGORIES["other"]),
            "confidence": min(0.6 + scores[max_intent] * 0.05, 0.9),  # 规则方法置信度较低
            "original_question": question,
        }

    @staticmethod
    def _normalize_intent(raw: str) -> str:
        """将 LLM 输出标准化为合法意图"""
        valid_intents = list(INTENT_CATEGORIES.keys())
        raw_lower = raw.lower().strip()

        # 直接匹配
        if raw_lower in valid_intents:
            return raw_lower

        # 模糊匹配
        mapping = {
            "景": "attraction", "旅": "attraction", "游": "attraction",
            "吃": "food", "食": "food", "美": "food", "餐": "food",
            "行": "transport", "交": "transport", "路": "transport",
            "其": "other", "聊": "other", "天": "other", "你": "other",
        }
        for prefix, intent in mapping.items():
            if raw_lower.startswith(prefix):
                return intent

        return "other"


def route_question(question: str, llm_client=None, model_name: str = "qwen3:4b") -> Dict:
    """便捷函数：对单个问题进行意图路由"""
    router = IntentRouter(llm_client=llm_client)
    router.model_name = model_name
    return router.classify(question)
