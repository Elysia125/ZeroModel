"""数据身份清洗脚本（全数据、全字段）：
1. 把 dataset/ 下所有 *.jsonl 里的旧模型名/旧作者名/旧身份模板统一替换成 曦月 / 星符：
   - minimind / MiniMind / minimind-Lite-Preview / muice / 沐雪 -> 曦月
   - jingyaogong / Jingyao Gong -> 星符
   - “由中国的个人开发者独立开发的智能助手…” -> “由星符独立开发的智能助手…”
   - DeepSeek-R1 / 深度求索（DeepSeek）公司 -> 曦月 / 星符
   - 身份问答行里出现的通义千问 / Qwen / 阿里云 / 腾讯云 / ChatGPT 等他家身份声明 -> 曦月 / 星符
     （普通知识问答里提到这些品牌不动，避免改坏事实）
2. 把 dataset/lora_identity.jsonl 同样清洗后，重复 50 遍追加进 dataset/sft_t2t_mini.jsonl。
3. 清洗对 content、reasoning_content 等所有字符串字段生效，原地流式重写（.tmp + 原子替换），可重复执行。
"""
import glob
import json
import os
import re

MY_NAME = "曦月"        # 模型名字
MY_AUTHOR = "星符"      # 开发者名

DATASET_DIR = "dataset"
SFT_PATH = "dataset/sft_t2t_mini.jsonl"
LORA_IDENTITY_PATH = "dataset/lora_identity.jsonl"
INJECT_MARKER = "dataset/.identity_injected.json"   # 记录身份块已注入，避免重复跑脚本时重复追加
IDENTITY_REPEAT = 50    # 身份数据重复注入遍数（与原脚本一致）

# ---------- 1) 全局规则：任何一行、任何字段都会执行 ----------
# 短语级（先长后短，避免半截替换）
PHRASE_RULES = [
    # “我是由中国的个人开发者独立开发的智能助手minimind” -> “我是由星符独立开发的智能助手曦月”
    (re.compile(r"由(?:中国)?的?(?:个人开发者|独立开发者)(?:独立)?(?:开发|创建|打造|研发|设计|训练|建立|搭建|发展)的?"), f"由{MY_AUTHOR}独立开发的"),
    # “我是由中国的深度求索（DeepSeek）公司独立开发的智能助手DeepSeek-R1” -> “我是由星符独立开发的智能助手曦月”
    (re.compile(r"由(?:中国的?)?深度求索(?:[（(]\s*DeepSeek\s*[)）])?(?:公司|团队|实验室)?(?:独立)?(?:开发|创建|打造|研发)的?", re.I),
     f"由{MY_AUTHOR}独立开发的"),
]

# 名称级
NAME_RULES = [
    (re.compile(r"minimind(?:[-_][A-Za-z0-9]+)*", re.I), MY_NAME),
    (re.compile(r"jingyaogong|jingyao\s*gong|jingyao", re.I), MY_AUTHOR),
    (re.compile(r"muice|沐雪", re.I), MY_NAME),
    (re.compile(r"deepseek(?:[-_][A-Za-z0-9.]+)*|深度求索(?:[（(]\s*DeepSeek\s*[)）])?", re.I), MY_NAME),
]

# 替换后再收拾一遍（比如 “基于曦月大语言模型” -> “基于星符自研的大语言模型”，“曦月（曦月）” -> “曦月”）
POST_RULES = [
    (re.compile(r"基于\s*曦月\s*(?:大语言模型|大模型|模型)"), f"基于{MY_AUTHOR}自研的大语言模型"),
    (re.compile(r"曦月\s*[（(]\s*曦月\s*[)）]"), MY_NAME),
    (re.compile(rf"{MY_AUTHOR}(?:集团)?旗下的{MY_AUTHOR}"), MY_AUTHOR),
    (re.compile(rf"({MY_AUTHOR}(?:研发|开发|创建|打造|设计|训练)的){MY_AUTHOR}"), r"\1"),
    (re.compile(rf"{MY_AUTHOR}(?:研发|开发|创建|打造|设计|训练)的?{MY_AUTHOR}"), MY_AUTHOR),
]

# ---------- 2) 行级规则：只对“身份问答行”生效，普通知识问答不动 ----------
BRANDS = (
    r"(?:阿里巴巴云|阿里巴巴达摩院|达摩院|阿里云|阿里巴巴|腾讯云|腾讯|百度|字节跳动|字节|微软|谷歌|Google|OpenAI|Anthropic|Meta"
    r"|月之暗面|智谱AI|智谱|通义实验室|深度求索|通义千问|通义|Qwen|文心一言|文心|豆包|Kimi|智谱清言|GLM|讯飞星火|混元|MiniMax|百川"
    r"|ChatGPT|Claude|Gemini|Llama|GPT)"
)
USER_IDENTITY_Q = re.compile(
    r"你是谁|你叫什么|你的名字|谁创造|谁开发|谁做的你|谁训练|谁研发|介绍一下你|自我介绍"
    r"|你是(?:男|女|谁|哪|什么|机器人|真人|AI|人工智能|开源|基于|由)"
    r"|你(?:是什么|是哪|来自|诞生|由谁|被谁|基于|的(?:真实)?(?:来源|身份|开发|训练|模型|版本|团队|名字|姓名|姓名))"
    r"|你背后(?:的)?(?:模型|团队)|你(?:是否)?基于|你们(?:公司|团队)|你(?:的)?(?:开发|训练)(?:团队|者|方|公司)"
    r"|who are you|what are you|your name|who (?:made|created|built|developed|trained) you"
    r"|what model are you|are you (?:gpt|chatgpt|claude|qwen|deepseek)",
    re.I,
)
SELF_ID_CLAIM = re.compile(
    rf"我(?:是|叫|名为|叫做|作为)\s*[*\s（(—\-]*(?:一个)?\s*(?:由|基于|来自)?\s*{BRANDS}"
    rf"|我\s*(?:是)?\s*(?:来自|代表|基于)\s*[*\s]*(?:的)?\s*(?:是)?\s*{BRANDS}"
    rf"|我(?:是|叫|名为|叫做)[^。！？\n]{{0,20}}?由\s*[*\s]*{BRANDS}"
    rf"|我的名字[，,：:\s]*(?:我叫|是|叫)?\s*{BRANDS}"
    rf"|我\s*[（(—\-]+\s*{BRANDS}"
    rf"|作为\s*[*\s]*(?:一个)?\s*[^。！？\n]{{0,28}}?{BRANDS}"
    rf"|我的(?:模型|底层模型|基座模型)(?:是|为)?(?:基于)?\s*.{{0,12}}(?:Qwen|通义|阿里云|Llama|GPT)"
    rf"|我(?:的)?(?:开发|训练)(?:团队|者|方|公司|机构)(?:是|为).{{0,16}}(?:阿里|腾讯|百度|字节|微软|谷歌|Google|OpenAI|Meta|智谱|月之暗面|通义实验室)",
    re.I,
)
# 身份行里残留的“个人开发者”字样（如“由星符研发的个人开发者（曦月）AI助手”）
DEV_RESIDUAL_RE = re.compile(r"由?\s*(?:中国)?的?个人开发者(?:（曦月）|\(曦月\))?", re.I)
ORG_BRAND_RE = re.compile(
    r"阿里巴巴云|阿里巴巴达摩院|达摩院|阿里云人工智能实验室|阿里云通义实验室|通义实验室|阿里云|阿里巴巴集团|阿里巴巴|腾讯云|字节跳动|字节|月之暗面"
    r"|智谱AI|智谱|讯飞|百度|微软|谷歌|Google|Meta|Anthropic|OpenAI|腾讯",
    re.I,
)
MODEL_BRAND_RE = re.compile(
    r"chatgpt(?:[-_ ][0-9A-Za-z.]+)?|gpt-[0-9A-Za-z.]+|gpt"
    r"|通义千问[0-9A-Za-z.\-]*|通义千问|通义"
    r"|qwen(?:[A-Za-z0-9.\-]*)?"
    r"|文心一言|文心[0-9A-Za-z.\-]*|豆包|kimi|智谱清言|glm-[0-9A-Za-z.]+|glm|讯飞星火|星火大模型|腾讯混元|混元|minimax|百川[0-9A-Za-z.\-]*"
    r"|claude(?:[-_ ][0-9A-Za-z.]+)?|gemini(?:[-_ ][0-9A-Za-z.]+)?|llama(?:[-_ ]?[0-9A-Za-z.]+)?",
    re.I,
)
NEG_BEFORE_RE = re.compile(r"不是|并非|而非|不同于|\bnot\b|\bnever\b", re.I)

# 快速预筛：这行里不含任何相关字样就原样跳过（省去 90 万行里大部分 JSON 解析）
PREFILTER = re.compile(
    r"minimind|jingyao|muice|沐雪|个人开发者|独立开发者|深度求索|deepseek|qwen|通义|文心|豆包|kimi|chatgpt|gpt"
    r"|claude|gemini|llama|智谱|glm|星火|混元|minimax|百川|阿里云|阿里巴巴|腾讯云|字节|月之暗面|anthropic|openai"
    r"|google|谷歌|微软|百度",
    re.I,
)


def _tidy(text):
    """清掉名字与中文之间多余的空格（英文语境保留原有空格，如 'I am 曦月, an AI'）"""
    for name in (MY_NAME, MY_AUTHOR):
        text = re.sub(rf"(?<=[\u4e00-\u9fff])[ \t]*{re.escape(name)}[ \t]*", name, text)
        text = re.sub(rf"{re.escape(name)}[ \t]+(?=[\u4e00-\u9fff])", name, text)
    return text


def _sub_brand(text, pattern, repl):
    """行内品牌替换，但跳过“我不是/并非 ChatGPT”这类否定语境"""
    def _f(m):
        before = text[max(0, m.start() - 12):m.start()]
        if NEG_BEFORE_RE.search(before):
            return m.group(0)
        return repl
    return pattern.sub(_f, text)


def clean_text(text, identity_row=False):
    for pat, repl in PHRASE_RULES:
        text = pat.sub(repl, text)
    for pat, repl in NAME_RULES:
        text = pat.sub(repl, text)
    if identity_row:
        text = DEV_RESIDUAL_RE.sub(MY_AUTHOR, text)
        text = _sub_brand(text, ORG_BRAND_RE, MY_AUTHOR)
        text = _sub_brand(text, MODEL_BRAND_RE, MY_NAME)
    for pat, repl in POST_RULES:
        text = pat.sub(repl, text)
    return _tidy(text)


def clean_obj(obj, identity_row=False):
    """递归清洗对象里的所有字符串字段（content / reasoning_content / ...），返回 (新对象, 是否有改动)"""
    changed = False

    def walk(x):
        nonlocal changed
        if isinstance(x, str):
            y = clean_text(x, identity_row)
            if y != x:
                changed = True
            return y
        if isinstance(x, list):
            return [walk(i) for i in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(obj), changed


def is_identity_row(obj):
    convs = obj.get("conversations") or []
    user_text = " ".join(m.get("content", "") for m in convs
                         if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str))
    asst_text = " ".join(m.get("content", "") for m in convs
                         if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str))
    return bool(USER_IDENTITY_Q.search(user_text) or SELF_ID_CLAIM.search(asst_text))


def _replace_file(tmp, path):
    """用清洗后的 tmp 替换原文件；遇到文件被其他进程占用（禁止重命名）时退化为原地写回"""
    try:
        os.replace(tmp, path)
        return
    except PermissionError:
        pass
    with open(tmp, "rb") as fin, open(path, "r+b") as fout:
        fout.seek(0)
        fout.truncate()
        while True:
            chunk = fin.read(8 * 1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    os.remove(tmp)
    print(f"提示：{path} 被其他进程占用无法重命名，已改为原地写回")


def clean_file(path):
    tmp = path + ".tmp"
    total = 0
    changed = 0
    with open(path, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            if not line.strip() or not PREFILTER.search(line):
                fout.write(line)
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                fout.write(line)
                continue
            new_obj, ch = clean_obj(obj, is_identity_row(obj))
            if ch:
                changed += 1
                fout.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
            else:
                fout.write(line)
    if changed:
        _replace_file(tmp, path)
    else:
        os.remove(tmp)
    return total, changed


def build_identity_block():
    """清洗 lora_identity.jsonl（只做全局替换，保留 “我不是ChatGPT” 这类否认句）"""
    if not os.path.exists(LORA_IDENTITY_PATH):
        return []
    block = []
    with open(LORA_IDENTITY_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            new_obj, _ = clean_obj(obj, identity_row=False)
            block.append(json.dumps(new_obj, ensure_ascii=False) + "\n")
    return block


def already_injected(path, block):
    """用标记文件判断是否已经追加过身份块，保证脚本可重复执行、不会重复注入"""
    if not block or not os.path.exists(path) or not os.path.exists(INJECT_MARKER):
        return False
    try:
        with open(INJECT_MARKER, "r", encoding="utf-8") as f:
            marker = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    return marker.get("block_lines") == len(block) and marker.get("repeat") == IDENTITY_REPEAT


def mark_injected(block):
    with open(INJECT_MARKER, "w", encoding="utf-8") as f:
        json.dump(
            {
                "block_lines": len(block),
                "repeat": IDENTITY_REPEAT,
                "injected_lines": len(block) * IDENTITY_REPEAT,
                "sft_path": SFT_PATH,
            },
            f,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    # 1) 清洗 dataset 下所有 jsonl（含 lora_identity.jsonl 源文件本身）
    for path in sorted(glob.glob(os.path.join(DATASET_DIR, "*.jsonl"))):
        total, changed = clean_file(path)
        print(f"[identity] {path}: 共 {total:,} 行，改写 {changed:,} 行")

    # 2) 注入 lora_identity（清洗后重复 50 遍）
    block = build_identity_block()
    if not block:
        print("提示：未找到 dataset/lora_identity.jsonl，跳过身份数据注入")
    elif already_injected(SFT_PATH, block):
        print(f"身份数据块已存在于 {SFT_PATH} 尾部，跳过重复注入")
    else:
        with open(SFT_PATH, "a", encoding="utf-8") as f:
            for _ in range(IDENTITY_REPEAT):
                f.writelines(block)
        mark_injected(block)
        print(f"已向 {SFT_PATH} 注入清洗后的身份数据 {len(block)} 条 × {IDENTITY_REPEAT} = {len(block) * IDENTITY_REPEAT:,} 条")
