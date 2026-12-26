import json
import re
from collections import Counter


class FastBPE:
    def __init__(self):
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}
        self.special_tokens = {}
        self._encode_cache = {}
        # 正则预切分：把英文、数字、连续汉字、空白换行、标点符号各自切开，防止标点乱粘到词上
        self.chunk_pattern = re.compile(
            r"[a-zA-Z]+|[0-9]+|[\u4e00-\u9fff]+|\s+|[^\sa-zA-Z0-9\u4e00-\u9fff]"
        )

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

    def train(self, text, vocab_size, verbose=True):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # 1. 先按正则切块并去重计数（极大提速！）
        chunks = self.chunk_pattern.findall(text)
        chunk_counts = Counter(chunks)

        words = []
        freqs = []
        for chunk, count in chunk_counts.items():
            words.append(list(chunk.encode("utf-8")))
            freqs.append(count)

        # 2. 初始化全局相邻对计数 stats，以及倒排索引 pair_to_words（记录每个组合出现在哪些词里）
        stats = {}
        pair_to_words = {}
        for w_idx, (word, freq) in enumerate(zip(words, freqs)):
            for p in zip(word, word[1:]):
                stats[p] = stats.get(p, 0) + freq
            for p in set(zip(word, word[1:])):
                pair_to_words.setdefault(p, set()).add(w_idx)

        if verbose:
            print(f"切出独立词块 {len(words):,} 种，开始训练 {num_merges} 次 BPE 合并...")

        # 3. 增量合并：每次只更新包含 best_pair 的词块
        for i in range(num_merges):
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            new_id = 256 + i

            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            affected = list(pair_to_words.get(best_pair, ()))
            for w_idx in affected:
                word = words[w_idx]
                freq = freqs[w_idx]

                # 先扣掉旧词贡献的计数
                for p in zip(word, word[1:]):
                    stats[p] -= freq
                    if stats[p] <= 0:
                        stats.pop(p, None)
                for p in set(zip(word, word[1:])):
                    if p in pair_to_words:
                        pair_to_words[p].discard(w_idx)

                # 执行合并，更新成新词
                new_word = self._merge(word, best_pair, new_id)
                words[w_idx] = new_word

                # 加上新词贡献的计数
                for p in zip(new_word, new_word[1:]):
                    stats[p] = stats.get(p, 0) + freq
                for p in set(zip(new_word, new_word[1:])):
                    pair_to_words.setdefault(p, set()).add(w_idx)

            pair_to_words.pop(best_pair, None)

            if verbose and ((i + 1) % 500 == 0 or i + 1 == num_merges):
                preview = self.vocab[new_id].decode("utf-8", errors="replace")
                print(f"进度 {i+1}/{num_merges} | 最新合并出: {repr(preview)}")

        self._encode_cache = {}

    def register_special_tokens(self, special_tokens_list):
        start_id = len(self.vocab)
        for tok in special_tokens_list:
            if tok not in self.special_tokens:
                self.special_tokens[tok] = start_id
                self.vocab[start_id] = tok.encode("utf-8")
                start_id += 1

    def _encode_chunk(self, chunk):
        if chunk in self._encode_cache:
            return self._encode_cache[chunk]

        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])

        self._encode_cache[chunk] = ids
        return ids

    def _encode_ordinary(self, text):
        ids = []
        for chunk in self.chunk_pattern.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def encode(self, text):
        if not self.special_tokens:
            return self._encode_ordinary(text)
        sorted_tokens = sorted(self.special_tokens.keys(), key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(k) for k in sorted_tokens) + ")"
        parts = re.split(pattern, text)
        ids = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids):
        raw_bytes = b"".join(self.vocab[idx] for idx in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def save(self, filepath):
        data = {
            "merges": [[p[0], p[1], new_id] for p, new_id in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"分词器已保存到: {filepath} (总词表大小: {len(self.vocab)})")

    def load(self, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}
        for p0, p1, new_id in data["merges"]:
            self.merges[(p0, p1)] = new_id
            self.vocab[new_id] = self.vocab[p0] + self.vocab[p1]
        self.special_tokens = data["special_tokens"]
        for tok, idx in self.special_tokens.items():
            self.vocab[idx] = tok.encode("utf-8")
        self._encode_cache = {}


# ================= 测试运行 & 存盘 =================
if __name__ == "__main__":
    sample_text = (
        "人工智能正在改变世界。大语言模型通过学习海量文本来掌握语言规律。\n"
        "用户：你好，请问你是谁？\n助手：你好！我是一个从零构建的中文对话助手。\n"
    ) * 50

    tok = FastBPE()
    tok.train(sample_text, vocab_size=350)
    tok.register_special_tokens(["<|pad|>", "<|user|>", "<|assistant|>", "<|endoftext|>"])
    tok.save("test_tokenizer.json")

    # 测试重新加载并编码
    tok2 = FastBPE()
    tok2.load("test_tokenizer.json")
    s = "<|user|>你好，大语言模型！<|endoftext|>"
    enc = tok2.encode(s)
    print("编码:", enc)
    print("解码:", tok2.decode(enc))