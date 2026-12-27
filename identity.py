import json
import os
import re

MY_NAME = "曦月"        # 模型名字
MY_AUTHOR = "星符"   # 改成自己的名

def replace_in_convs(line, my_name, my_author):
    data = json.loads(line)
    for msg in data.get("conversations", []):
        c = msg.get("content")
        if isinstance(c, str):
            c = re.sub(r"minimind", my_name, c, flags=re.IGNORECASE)
            c = re.sub(r"jingyaogong|jingyao\s*gong", my_author, c, flags=re.IGNORECASE)
            c = re.sub(rf"\s*{re.escape(MY_NAME)}\s*", MY_NAME, c)
            c = re.sub(rf"\s*{re.escape(MY_AUTHOR)}\s*", MY_AUTHOR, c)
            msg["content"] = c
    return json.dumps(data, ensure_ascii=False) + "\n"

# 1. 极速流式清洗 sft_t2t_mini.jsonl 里原本出现的旧名字（几秒钟跑完）
tmp_path = "dataset/sft_t2t_mini.tmp"
count_orig = 0
count_replaced = 0

with open("dataset/sft_t2t_mini.jsonl", "r", encoding="utf-8") as fin, \
     open(tmp_path, "w", encoding="utf-8") as fout:
    for line in fin:
        count_orig += 1
        low = line.lower()
        if "minimind" in low or "jingyao" in low:
            line = replace_in_convs(line, MY_NAME, MY_AUTHOR)
            count_replaced += 1
        fout.write(line)

    # 2. 读取并替换 lora_identity.jsonl（你也可以在下面 extra_custom 里自己加几条性格口癖对话！）
    identity_lines = []
    with open("dataset/lora_identity.jsonl", "r", encoding="utf-8") as f_id:
        for line in f_id:
            if line.strip():
                identity_lines.append(replace_in_convs(line, MY_NAME, MY_AUTHOR))

    # （可选）想加独特性格或口头禅，按这个格式往列表里加就行：
    # extra_custom = [
    #     {"conversations": [
    #         {"role": "user", "content": "介绍一下你自己"},
    #         {"role": "assistant", "content": f"你好呀！我是{MY_NAME}，是由{MY_AUTHOR}从零亲手搭建并训练出来的中文对话模型。"}
    #     ]},
    # ]
    for item in extra_custom:
        identity_lines.append(json.dumps(item, ensure_ascii=False) + "\n")

    # 把定制身份数据重复写入 50 遍（约 4600 条），让模型在几十万条数据里牢牢记住自己是谁！
    for _ in range(50):
        fout.writelines(identity_lines)

os.replace(tmp_path, "dataset/sft_t2t_mini.jsonl")
print(f"处理完成！原数据 {count_orig:,} 条（替换旧名字 {count_replaced} 条）+ 注入自定义身份数据 {len(identity_lines)*50:,} 条")