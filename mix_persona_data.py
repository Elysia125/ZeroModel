import json
import os
import random
import re

MY_NAME = "曦月"
MY_AUTHOR = "星符"
PERSONA_INPUT = "dataset/persona_raw.jsonl"      # 支持 .json 或 .jsonl
GENERAL_INPUT = "dataset/sft_t2t_mini.jsonl"     # 若本地有通用集就自动抽样混入防遗忘
OUTPUT_PATH = "dataset/sft_persona_mix.jsonl"

REPEAT_TIMES = 4       # 性格数据重复几遍以强化记忆
GENERAL_SAMPLE = 6000  # 从通用集里随机抽多少条做“智商稳定剂”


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


if __name__ == "__main__":
    random.seed(42)
    persona_samples = load_persona(PERSONA_INPUT)
    print(f"读取有效性格/身份样本: {len(persona_samples)} 条")

    mixed = persona_samples * REPEAT_TIMES

    if os.path.exists(GENERAL_INPUT):
        general_pool = []
        with open(GENERAL_INPUT, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    general_pool.append(line.strip())
        picked = random.sample(general_pool, min(GENERAL_SAMPLE, len(general_pool)))
        for line in picked:
            obj = json.loads(line)
            if obj.get("conversations") and all(
                m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and not m.get("tool_calls")
                for m in obj["conversations"]
            ):
                mixed.append(obj)
        print(f"已从通用集混入 {len(picked)} 条对话防止遗忘")
    else:
        print(f"提示：本地未检测到 {GENERAL_INPUT}，将仅使用性格数据微调（建议把学习率调更小如 3e-5、只跑 1 轮！）")

    random.shuffle(mixed)
    os.makedirs("dataset", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for obj in mixed:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"混合完成！共 {len(mixed)} 条，已保存至 {OUTPUT_PATH}")