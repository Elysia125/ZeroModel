import re  # 【新增】Python 自带正则工具，用来把特殊符号完整拎出来


class SimpleBPE:
    def __init__(self):
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}
        self.special_tokens = {}  # 【新增】专门存放特殊控制符，如 {"<|user|>": 290}

    def _get_stats(self, ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids, pair, new_id):
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new_ids.append(new_id)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def train(self, text, vocab_size):
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for i in range(num_merges):
            stats = self._get_stats(ids)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = self._merge(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

    # 【新增】在训练完普通词表后，注册特殊控制符
    def register_special_tokens(self, special_tokens_list):
        start_id = len(self.vocab)
        for i, token in enumerate(special_tokens_list):
            idx = start_id + i
            self.special_tokens[token] = idx
            # 也放进 vocab，这样 decode 解码时无需改代码就能自动还原！
            self.vocab[idx] = token.encode("utf-8")

    # 【改名】把原来的 encode 改成只处理普通文本的内部方法
    def _encode_ordinary(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = self._get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    # 【新增】对外暴露的新 encode：先切出特殊符号，再分别编码
    def encode(self, text):
        if not self.special_tokens:
            return self._encode_ordinary(text)

        # 用正则按特殊符号切分，外层加括号 (...) 表示“切分后保留特殊符号本身”
        sorted_tokens = sorted(self.special_tokens.keys(), key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(k) for k in sorted_tokens) + ")"
        parts = re.split(pattern, text)

        ids = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])  # 特殊符号直接给专属 ID
            else:
                ids.extend(self._encode_ordinary(part))  # 普通文本走 BPE
        return ids

    def decode(self, ids):
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")


# ================= 测试对话格式 =================
if __name__ == "__main__":
    corpus = (
        "你好！我是一个AI对话助手，请问有什么可以帮你的吗？\n"
        "当然可以！AI对话助手非常开心能和你聊天。\n"
    ) * 3

    tokenizer = SimpleBPE()
    tokenizer.train(corpus, vocab_size=280)
    # 注册 3 个对话控制符（它们会拿到 280, 281, 282 这三个专属编号）
    tokenizer.register_special_tokens(["<|user|>", "<|assistant|>", "<|endoftext|>"])

    # 真实大模型训练时，对话数据就是长这样的：
    chat_text = "<|user|>你好，陪我聊天吧。<|endoftext|><|assistant|>当然可以！"
    encoded = tokenizer.encode(chat_text)

    print("特殊符号字典:", tokenizer.special_tokens)
    print("编码结果:", encoded)
    print("解码还原:", tokenizer.decode(encoded))