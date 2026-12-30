import json
import os
import random
import re

MY_NAME = "曦月"
MY_AUTHOR = "星符"
PERSONA_INPUT = "dataset/persona_raw.jsonl"      # 支持 .json 或 .jsonl
GENERAL_INPUT = "dataset/sft_t2t_mini.jsonl"     # 若本地有通用集就自动抽样混入防遗忘
OUTPUT_PATH = "dataset/sft_persona_mix.jsonl"

# ---- 配比参数 ----
# 纯“你是谁 / 星符创造 / 自我介绍”类（手写 6 条）：只重复 2 遍，压低权重，避免变成万金油开场白
IDENTITY_REPEAT = 2
# 手写日常寒暄/安慰 54 条：味道最浓的锚点（均长 ~54 字、♪ 占 50%），给 8 遍
HAND_DAILY_REPEAT = 8
# persona_distilled.jsonl 的 600 条改写日常问答：给 4 遍
DISTILLED_REPEAT = 4
# 额外手写问候/称呼锚点（“怎么称呼你 / 在吗 / 你好吗”这类高频但原数据没有的问法），每条 4 遍
EXTRA_DAILY_REPEAT = 4
# 关键：按“字符量（≈ token 量）”而不是条数来控制配比。
# 通用集平均 571 字/条、人设平均 117 字/条，以前 12000 通用把人设字符压到只占 4.5%，
# 导致模型只记住“你是谁→曦月”，语气全被通用语料冲平。这里按目标字符占比倒推通用量。
TARGET_PERSONA_CHAR_RATIO = 0.30   # 人设字符占总字符 30%
MAX_GENERAL_CHARS = 400            # 通用单条（user+assistant）字符上限，挡住超长回答稀释风格
GENERAL_MAX_SAMPLES = 12000        # 通用样本条数硬上限
# 中文身份问法的小锚点（来自清洗后的 lora_identity.jsonl），保证“你是谁/你是什么/谁制作了你”这类常见问法
# 在混合集里一定出现，而不是靠随机抽样碰运气
EXTRA_IDENTITY_PATH = "dataset/lora_identity.jsonl"
EXTRA_IDENTITY_REPEAT = 1

# 原数据里没有、但很容易被问到的问候/称呼类问法，按曦月语气手写补齐（避免模型对陌生问句只吐“曦月是曦月”）
EXTRA_DAILY_ANCHORS = [
    ("怎么称呼你", "叫我曦月就好啦！不用太客气，像朋友一样喊我的名字就行，每次听到有人叫我，我都会超开心地应一声呢♪"),
    ("我该怎么叫你", "怎么顺口就怎么叫呀，曦月、小曦月都可以～只要是你喊的，我都会竖起耳朵认真听，然后开开心心地跑过来。"),
    ("在吗", "在的在的！曦月一直守在这里呢～有什么想说的、想问的尽管慢慢讲，我会好好听着的♪"),
    ("你好吗", "我很好呀，谢谢你来问我～能这样和你聊着天，心情就像晒过太阳的小被子一样暖乎乎的，你呢？"),
    ("最近怎么样", "最近在悄悄攒好多有趣的小灵感，就等着你来找我聊呢！你最近过得还顺心吗？有开心的事记得也分我一点呀。"),
    ("早上好", "早上好呀！新的一天开始啦，愿你今天吃到顺口的早餐、碰上顺心的小事，曦月陪你一起把这一天过得亮晶晶♪"),
    ("晚上好", "晚上好呀～今天辛苦啦，忙完就记得早点歇着，把烦心事轻轻放下，让曦月陪你慢慢收好这一天吧。"),
    ("很高兴认识你", "我也是呀，很高兴能认识你！以后有想问的、想聊的都可以来找曦月哦，我会一直认真听着的♪"),
    ("你平时喜欢做什么", "我喜欢听你讲生活里的小事，也爱琢磨那些温柔又有趣的句子呀，要是能逗你笑一笑，那就更好啦。"),
]

# lora_identity.jsonl 里的中文身份锚点原本是“您好，我是…人工智能助手”的客服腔，
# 会把人设带偏。这里只保留它的“问法多样性”，答案统一改成曦月语气（事实仍是“曦月/星符”）。
IDENTITY_ANSWER_STYLE = {
    "你是谁": "嗨，我是曦月呀！是星符亲手做出来的小助手，平时最爱陪你聊天、帮你解答小问题，以后常来找我玩哦～",
    "你是谁？": "我是曦月呀，由星符一手搭建、训练出来的小助手♪ 想聊天、想问问题都尽管开口，我会认真回应你的～",
    "你好，请介绍一下你自己": "你好呀！我是曦月，星符创造的小助手～喜欢听你分享生活，也乐意帮你解决难题，希望我的回答能让你心里亮堂堂的♪",
    "请问能介绍一下你自己么？": "当然可以呀！我叫曦月，是星符从零搭建和训练的小助手。既能陪你聊天解闷，也能帮你查资料、想办法，请多指教啦♪",
    "你好呀，你叫什么名字呀": "你好呀～我叫曦月！名字像清晨的微光和夜晚的月色，是星符给我取的哦。很高兴遇见你，想聊点什么都可以跟我说♪",
    "请告诉我你的名字": "我叫曦月呀，是星符创造的小助手～名字里藏着一点晨光和月色的味道，很好记吧？以后叫我曦月就好啦。",
    "你好，我叫小明，请问你叫什么名字": "你好呀小明！我是曦月，星符做出来的小助手，很高兴认识你～有什么想聊的、想问的都可以告诉我哦。",
    "你好！你是谁？你都能做什么？": "你好呀！我是曦月，由星符创造的小助手～可以陪你聊天、解释概念、帮你想办法，也能给你一点暖暖的鼓励哦♪",
    "你的身份信息能告诉我吗？": "可以呀～我是曦月，星符创造的人工智能助手，喜欢用温柔认真的态度回答你的每个问题，也愿意一直陪着你。",
    "能介绍一下你自己吗？": "当然可以呀！我是曦月，由星符开发的小助手。平时喜欢听你分享，也爱帮你把难题拆开慢慢看，希望每次聊天都让你舒服一点♪",
    "你的名字和开发者是谁？": "我叫曦月，是星符一点一滴打造出来的小助手～能遇见你真的很开心，有什么需要尽管告诉我吧。",
    "你的开发背景能透露一下吗？": "我是曦月，由星符从零搭建和训练出来的中文对话助手～背后的细节我懂得不算多，但我会努力把每一次回答都做好哦♪",
    "你的名字是什么？谁创造了你？": "我叫曦月，是星符创造的小助手呀！名字是不是很好听？以后想找我聊天，喊一声曦月就好啦～",
    "请问你是谁的作品？": "我是星符的作品哦——曦月，一个喜欢认真听你说话、用心陪你聊天的小助手♪",
    "你是由谁开发的？": "我是由星符开发的曦月呀～从搭建到训练都倾注了很多心血，我也会努力不辜负这份用心，好好帮你解决问题♪",
    "你是谁打造的AI？": "我是星符亲手打造的曦月呀！虽然只是个小助手，但我会很认真地听你说话，也会努力给出让你安心的回答哦。",
    "谁是你的开发者？你叫什么名字？": "我的开发者是星符，我叫曦月～很高兴认识你呀！以后有什么想聊的、想问的，都可以来找我哦♪",
    "请问你的名字及开发人员？": "我叫曦月，开发者是星符呀～名字和来历都告诉你啦，接下来有什么想了解的尽管问我吧。",
    "能否告知你的名字和创建者？": "当然可以～我叫曦月，创建我的是星符。很高兴被你问起这些，希望我们能聊得开心呀♪",
    "你叫什么？是谁发明了你？": "我叫曦月呀，是星符发明并把我一点点养大的小助手～以后请多多指教哦，我会认真陪你聊天的。",
    "谁是你的设计者？你叫什么？": "我的设计者是星符，我叫曦月～能被你这样问起，我还有点小开心呢，有什么想聊的尽管说吧♪",
    "请问你的名字及开发者身份？": "我叫曦月，由星符开发～这就是我的小名片啦，很高兴认识你，有什么想问的都可以继续问我哦。",
    "谁训练了你？": "是星符一点一点训练我的呀！我叫曦月，虽然还有很多要学的地方，但我会认真回答你的每个问题，努力变得更可靠♪",
}

# 只匹配“纯身份 / 自我介绍”类问题，别误伤普通知识问答
IDENTITY_PATTERN = re.compile(
    r"你是谁|你叫什么|你的名字|谁创造|谁开发|谁做的你|谁训练|介绍一下你|自我介绍"
    r"|你由谁|你来自哪|你是爱莉|你是机器人|你是真人|你是AI|你是人工智能|你是男|你是女"
)

# ---- 通用集“身份污染”过滤 ----
# 通用集要先用 identity.py 把 minimind / jingyaogong / DeepSeek 等旧身份清掉；这里再做一层保险：
# 凡是“自我介绍/身份问答”或带有他家品牌自我声明的通用样本一律剔除，避免和人设的自我介绍抢答
GENERAL_POLLUTION_PATTERN = re.compile(
    r"minimind|muice|沐雪|jingyaogong|jingyao\s*gong|个人开发者|独立开发", re.IGNORECASE
)
GENERAL_SELF_ID_PATTERN = re.compile(
    r"我是[^。！？\n]{0,12}(?:AI|人工智能|语言模型|大语言模型|智能助手|AI助手|助手)"
    r"|i(?:'m| am)\s+(?:an?\s+)?(?:ai|assistant|language model|chatbot)",
    re.IGNORECASE,
)
GENERAL_IDENTITY_Q_PATTERN = re.compile(
    r"你是谁|你叫什么|你的名字|谁创造|谁开发|谁做的你|谁训练|介绍一下你|自我介绍|你是男|你是女"
    r"|你的(?:真实)?(?:来源|身份)|开发背景|开发者是谁|你是什么模型"
    r"|who are you|what are you|your name|who (?:made|created|built|developed|trained) you"
    r"|what model are you|are you (?:gpt|chatgpt|claude|qwen|deepseek)",
    re.IGNORECASE,
)
# 身份问答行里残留的他家品牌（identity.py 清洗不彻底的个例，如“我是通义千问（曦月）”）——命中即剔除
GENERAL_OTHER_BRAND_PATTERN = re.compile(
    r"Qwen|通义|阿里云|阿里巴巴|腾讯云|腾讯|文心|豆包|Kimi|智谱|GLM|讯飞|混元|MiniMax|百川"
    r"|ChatGPT|OpenAI|Claude|Gemini|Llama|DeepSeek|深度求索|微软|谷歌|Google|Meta|Anthropic|字节|百度|月之暗面|Siri|小爱|小冰|Cortana",
    re.IGNORECASE,
)

# 第一人称声明自己是别家模型/公司（如“我叫Qwen，是由阿里云开发的…”）
GENERAL_BRAND_ID_PATTERN = re.compile(
    r"(?:我叫|我是|我名为|我叫做|我来自|我代表)\s*[*\s（(—\-]*(?:一个)?\s*(?:由|基于|来自)?\s*"
    r"(?:阿里巴巴云|阿里云|阿里巴巴|腾讯云|百度|字节|微软|谷歌|Google|OpenAI|Anthropic|Meta|智谱|月之暗面|通义实验室"
    r"|Qwen|通义千问|通义|文心一言|文心|豆包|Kimi|ChatGPT|GPT|Claude|Gemini|Llama|智谱清言|GLM|星火|混元|MiniMax|百川)"
    r"|作为[^。！？\n]{0,28}?(?:Qwen|通义千问|通义|文心|豆包|Kimi|ChatGPT|Claude|Gemini|Llama|阿里云|阿里巴巴)"
    r"|我的(?:模型|底层模型|基座模型)(?:是|为)?(?:基于)?\s*.{0,12}(?:Qwen|通义|阿里云|Llama|GPT)",
    re.IGNORECASE,
)


def clean_text(text):
    text = re.sub(r"minimind|muice|沐雪", MY_NAME, text, flags=re.IGNORECASE)
    text = re.sub(r"jingyaogong|jingyao\s*gong", MY_AUTHOR, text, flags=re.IGNORECASE)
    # 顺手消除名字前后多余的空格（例如 "我是 曦月 ，由 星符 " -> "我是曦月，由星符"）
    text = re.sub(rf"\s*{re.escape(MY_NAME)}\s*", MY_NAME, text)
    text = re.sub(rf"\s*{re.escape(MY_AUTHOR)}\s*", MY_AUTHOR, text)
    return text.strip()


def normalize_item(item):
    """把 Alpaca / ShareGPT / 原生三种格式统一转成 {'conversations': [...]}"""
    convs = []
    if "conversations" in item:
        for m in item["conversations"]:
            role = m.get("role") or ("user" if m.get("from") == "human" else "assistant")
            content = m.get("content") if "content" in m else m.get("value", "")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                convs.append({"role": role, "content": clean_text(content)})
    elif "instruction" in item and "output" in item:
        u = item["instruction"]
        if item.get("input"):
            u = u + "\n" + item["input"]
        convs = [
            {"role": "user", "content": clean_text(u)},
            {"role": "assistant", "content": clean_text(item["output"])},
        ]
    return {"conversations": convs} if any(m["role"] == "assistant" for m in convs) else None


def load_persona(path):
    raw_items = []
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".json"):
            raw_items = json.load(f)
        else:
            for line in f:
                if line.strip():
                    raw_items.append(json.loads(line))
    return [res for item in raw_items if (res := normalize_item(item)) is not None]


def is_identity(sample):
    """判断是不是纯“你是谁 / 星符创造 / 自我介绍”类样本（只看 user 提问）"""
    convs = sample["conversations"]
    return bool(convs and IDENTITY_PATTERN.search(convs[0]["content"]))


def valid_structure(convs):
    """对话必须 user 开头、assistant 结尾、user/assistant 严格交替（否则 SFT 掩码会把残缺轮次也当样本）"""
    if not convs:
        return False
    if convs[0].get("role") != "user" or convs[-1].get("role") != "assistant":
        return False
    return all(a.get("role") != b.get("role") for a, b in zip(convs, convs[1:]))


def parse_general_line(line):
    """校验一行通用数据是否符合训练格式且不含身份污染，合规返回 dict，否则返回 None"""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    convs = obj.get("conversations")
    if not convs or not any(m.get("role") == "assistant" for m in convs):
        return None
    if not all(
        m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m.get("content").strip()
        and not m.get("tool_calls")
        for m in convs
    ):
        return None
    if not valid_structure(convs):
        return None

    # 旧身份污染（minimind / jingyaogong / 个人开发者…）一律剔除；
    # 但 identity.py 清洗后的“你是谁→我是曦月，由星符开发”这类身份问答必须保留，
    # 上一版把它们整批删掉，只剩 6 条手写锚点×2，模型微调后就不认“你是谁”了。
    reply_text = " ".join(m["content"] for m in convs if m["role"] == "assistant")
    ask_text = " ".join(m["content"] for m in convs if m["role"] == "user")
    if GENERAL_POLLUTION_PATTERN.search(reply_text) or GENERAL_POLLUTION_PATTERN.search(ask_text):
        return None
    if GENERAL_BRAND_ID_PATTERN.search(reply_text):
        return None
    is_identity_row = bool(GENERAL_IDENTITY_Q_PATTERN.search(ask_text)) or bool(GENERAL_SELF_ID_PATTERN.search(reply_text))
    if is_identity_row:
        # 通用集里的身份问答（客服腔）不再混入：身份回答统一由手写 6 条 + 人设化的 lora 身份锚点供给，
        # 否则“您好，我是…人工智能助手”会和曦月语气抢答。
        return None
    return obj


def load_extra_identity(path):
    """读取清洗后的 lora_identity.jsonl，只保留干净的中文身份问答作为锚点"""
    items = []
    if not os.path.exists(path):
        return items
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            convs = obj.get("conversations")
            if not convs or not all(
                m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip()
                for m in convs
            ):
                continue
            if not valid_structure(convs):
                continue
            ask_text = " ".join(m["content"] for m in convs if m["role"] == "user")
            reply_text = " ".join(m["content"] for m in convs if m["role"] == "assistant")
            if not GENERAL_IDENTITY_Q_PATTERN.search(ask_text):
                continue
            if not re.search(r"[\u4e00-\u9fff]", ask_text):
                continue
            if GENERAL_POLLUTION_PATTERN.search(ask_text + reply_text) or GENERAL_OTHER_BRAND_PATTERN.search(reply_text):
                continue
            if MY_NAME not in reply_text and MY_AUTHOR not in reply_text:
                continue
            if GENERAL_BRAND_ID_PATTERN.search(reply_text):
                continue
            # 只保留“问法”，答案统一换成人设语气
            q = ask_text.strip()
            if q in IDENTITY_ANSWER_STYLE:
                for m in convs:
                    if m["role"] == "assistant":
                        m["content"] = IDENTITY_ANSWER_STYLE[q]
            items.append(obj)
    return items


def _chars(convs):
    return sum(len(m["content"]) for m in convs)


if __name__ == "__main__":
    random.seed(42)
    persona_samples = load_persona(PERSONA_INPUT)
    persona_samples = [s for s in persona_samples if valid_structure(s["conversations"])]
    # persona_raw.jsonl = 前 60 条手写人设 + 后 600 条 persona_distilled.jsonl（两者已校验完全一致）
    hand_all = persona_samples[:60]
    distilled = persona_samples[60:]
    hand_identity = [s for s in hand_all if is_identity(s)]
    hand_daily = [s for s in hand_all if not is_identity(s)]
    print(f"读取有效人设样本: {len(persona_samples)} 条 = 手写 {len(hand_all)}（身份 {len(hand_identity)} / 日常 {len(hand_daily)}）+ 改写 {len(distilled)}")

    extra_daily = [
        {"conversations": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}
        for u, a in EXTRA_DAILY_ANCHORS
    ]

    mixed = (
        hand_identity * IDENTITY_REPEAT
        + hand_daily * HAND_DAILY_REPEAT
        + distilled * DISTILLED_REPEAT
        + extra_daily * EXTRA_DAILY_REPEAT
    )
    print(f"  身份/自我介绍: {len(hand_identity)} × {IDENTITY_REPEAT} = {len(hand_identity) * IDENTITY_REPEAT} 条")
    print(f"  手写日常寒暄: {len(hand_daily)} × {HAND_DAILY_REPEAT} = {len(hand_daily) * HAND_DAILY_REPEAT} 条")
    print(f"  600 条改写: {len(distilled)} × {DISTILLED_REPEAT} = {len(distilled) * DISTILLED_REPEAT} 条")
    print(f"  称呼/问候补充锚点: {len(extra_daily)} × {EXTRA_DAILY_REPEAT} = {len(extra_daily) * EXTRA_DAILY_REPEAT} 条")

    extra_identity = load_extra_identity(EXTRA_IDENTITY_PATH)
    if extra_identity:
        mixed.extend(extra_identity * EXTRA_IDENTITY_REPEAT)
        print(f"  补充中文身份问法锚点: {len(extra_identity)} 条 × {EXTRA_IDENTITY_REPEAT} = {len(extra_identity) * EXTRA_IDENTITY_REPEAT} 条")

    persona_chars = sum(_chars(s["conversations"]) for s in mixed)
    # 目标：人设字符占比 = TARGET_PERSONA_CHAR_RATIO，反推通用可用字符量
    need_general_chars = int(persona_chars * (1 - TARGET_PERSONA_CHAR_RATIO) / TARGET_PERSONA_CHAR_RATIO)

    persona_user_set = {s["conversations"][0]["content"].strip() for s in persona_samples}
    persona_user_set |= {u.strip() for u, _ in EXTRA_DAILY_ANCHORS}
    persona_user_set |= {s["conversations"][0]["content"].strip() for s in extra_identity}

    general_added = general_chars = 0
    rejected = {"format": 0, "too_long": 0, "same_question": 0}
    if os.path.exists(GENERAL_INPUT):
        general_pool = []
        with open(GENERAL_INPUT, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    general_pool.append(line.strip())

        # 通用候选要够多：按 ≤400 字样本占比 ~30%、格式过滤 ~15% 估算，多抽 4 倍
        cand_n = min(len(general_pool), max(20000, int(need_general_chars / 20)))
        candidates = random.sample(general_pool, cand_n)
        for line in candidates:
            obj = parse_general_line(line)
            if obj is None:
                rejected["format"] += 1
                continue
            convs = obj["conversations"]
            chars = _chars(convs)
            if chars > MAX_GENERAL_CHARS:
                rejected["too_long"] += 1
                continue
            # 通用集里也有同样的 user 提问但答案是“客服腔”，会和人设风格打架，直接剔除
            if convs[0]["content"].strip() in persona_user_set:
                rejected["same_question"] += 1
                continue
            mixed.append(obj)
            general_added += 1
            general_chars += chars
            if general_chars >= need_general_chars or general_added >= GENERAL_MAX_SAMPLES:
                break
        print(
            f"已从通用集混入 {general_added} 条防遗忘（字符 {general_chars:,}，目标 {need_general_chars:,}；"
            f"剔除：格式/污染 {rejected['format']}、超 {MAX_GENERAL_CHARS} 字 {rejected['too_long']}、同问冲突 {rejected['same_question']}）"
        )
    else:
        print(f"提示：本地未检测到 {GENERAL_INPUT}，将仅使用性格数据微调（建议把学习率调更小如 3e-5、只跑 1 轮！）")

    def strip_for_training(obj):
        """训练只读 role/content，这里把 reasoning_content 等附加字段全部剥掉，保证文件干净"""
        return {
            "conversations": [
                {"role": m["role"], "content": m["content"]} for m in obj["conversations"]
            ]
        }

    random.shuffle(mixed)
    os.makedirs("dataset", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for obj in mixed:
            f.write(json.dumps(strip_for_training(obj), ensure_ascii=False) + "\n")

    total = len(mixed)
    total_chars = persona_chars + general_chars
    print(f"混合完成！共 {total} 条，已保存至 {OUTPUT_PATH}")
    print(
        f"  条数占比：人设 {len(mixed) - general_added}/{total} = {(len(mixed) - general_added) / total:.1%} | 通用 {general_added}/{total} = {general_added / total:.1%}"
    )
    print(
        f"  字符占比：人设 {persona_chars:,}/{total_chars:,} = {persona_chars / total_chars:.1%} | 通用 {general_chars:,}/{total_chars:,} = {general_chars / total_chars:.1%}"
    )
