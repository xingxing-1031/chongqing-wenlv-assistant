"""
Ragas 评估测试数据集
每个测试用例包含：问题 + 参考答案 + 期望意图
"""
TEST_CASES = [
    # ===== 景点咨询 (6题) =====
    {
        "question": "洪崖洞在哪里",
        "ground_truth": "洪崖洞位于重庆市渝中区沧白路，嘉陵江与长江交汇处，毗邻解放碑CBD。",
        "expected_intent": "attraction",
    },
    {
        "question": "洪崖洞几点关灯",
        "ground_truth": "洪崖洞外墙灯饰（夜景亮灯）时间为19:30-23:00，也就是23:00关灯。",
        "expected_intent": "attraction",
    },
    {
        "question": "洪崖洞需要门票吗",
        "ground_truth": "洪崖洞免费参观，需要预约。开放时间为9:00-23:00。",
        "expected_intent": "attraction",
    },
    {
        "question": "南山一棵树观景台开放时间",
        "ground_truth": "南山一棵树观景台开放时间为09:00-22:30，门票30元。",
        "expected_intent": "attraction",
    },
    {
        "question": "解放碑是什么地方",
        "ground_truth": "解放碑是重庆市渝中区的标志性建筑和商业中心，是抗战胜利纪功碑。位于渝中区民族路、民权路、邹容路交汇处。",
        "expected_intent": "attraction",
    },
    {
        "question": "两江夜游怎么买票",
        "ground_truth": "两江夜游在洪崖洞码头登船，优惠价约138元，可在码头售票处或在线平台购买。",
        "expected_intent": "attraction",
    },

    # ===== 美食推荐 (4题) =====
    {
        "question": "解放碑附近有什么好吃的",
        "ground_truth": "解放碑附近有八一路好吃街，推荐好又来酸辣粉、山城小汤圆、胖子妈盐水鸭等重庆特色小吃。",
        "expected_intent": "food",
    },
    {
        "question": "磁器口古镇有什么特产",
        "ground_truth": "磁器口古镇特产有陈麻花、合川桃片、火锅底料、江津米花糖等。",
        "expected_intent": "food",
    },
    {
        "question": "重庆火锅推荐哪家",
        "ground_truth": "推荐洞子老火锅、岗上渣渣老火锅、沧龙火锅等重庆地道老火锅。",
        "expected_intent": "food",
    },
    {
        "question": "重庆小面有什么特点",
        "ground_truth": "重庆小面以麻辣味为主，面条筋道有嚼劲，佐料丰富。常见的有牛肉面、肥肠面、豌杂面等。",
        "expected_intent": "food",
    },

    # ===== 交通出行 (3题) =====
    {
        "question": "长江索道票价多少钱",
        "ground_truth": "长江索道单程票价30元，往返50元。夏季运营时间08:00-22:00，冬季08:00-21:00。",
        "expected_intent": "transport",
    },
    {
        "question": "从江北机场到解放碑怎么坐车",
        "ground_truth": "从江北机场到解放碑可乘坐地铁10号线转2号线到临江门站，或乘坐机场大巴，约需1小时。",
        "expected_intent": "transport",
    },
    {
        "question": "去洪崖洞坐几号线",
        "ground_truth": "去洪崖洞可乘坐地铁1号线或6号线到小什字站，步行约10分钟可达。",
        "expected_intent": "transport",
    },
]
