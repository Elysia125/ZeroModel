import argparse
import json
import math
import os
import time
import torch
from torch.utils.data import Dataset, DataLoader

from fast_bpe import FastBPE
from model import MiniDeepSeek, load_config

REAL_DATA_PATH = "dataset/pretrain_t2t_mini.jsonl"
DEMO_DATA_PATH = "dataset/demo_pretrain.jsonl"
TOKENIZER_PATH = "out/tokenizer.json"
SAVE_MODEL_PATH = "out/pretrain_model.pth"


def ensure_dataset():
    os.makedirs("dataset", exist_ok=True)
    os.makedirs("out", exist_ok=True)
    if os.path.exists(REAL_DATA_PATH):
        print(f"检测到真实预训练数据集: {REAL_DATA_PATH}")
        return REAL_DATA_PATH, False

    print(f"未检测到 {REAL_DATA_PATH}，使用迷你演示语料 {DEMO_DATA_PATH}")
    demo_texts = [
        "清晨的阳光透过窗户洒进房间，微风轻轻吹过书桌，令人感到十分惬意。",
        "人工智能是通过计算机程序模拟人类智能的技术，大语言模型是其中的重要分支。",
        "Transformer 架构利用自注意力机制捕捉上下文联系，让模型能够理解长句子。",
        "学习编程最重要的事情就是多动手写代码，遇到报错不要慌，一步步排查就能解决。",
    ]
    with open(DEMO_DATA_PATH, "w", encoding="utf-8") as f:
        for _ in range(120):
            for t in demo_texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    return DEMO_DATA_PATH, True


def load_or_train_tokenizer(data_path, target_total_vocab, is_demo):
    tok = FastBPE()
    if os.path.exists(TOKENIZER_PATH):
        tok.load(TOKENIZER_PATH)
        print(f"已加载分词器: {TOKENIZER_PATH} (词表大小: {len(tok.vocab)})")
        return tok

    print("正在训练 BPE 分词器（抽前 25,000 条文本建词表）...")
    texts = []
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 25000:
                break
            t = json.loads(line).get("text") or ""
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())

    # 预留 4 个特殊控制符名额
    bpe_vocab = 500 if is_demo else (target_total_vocab - 4)
    tok.train("\n".join(texts), vocab_size=bpe_vocab)
    tok.register_special_tokens(["<|pad|>", "<|user|>", "<|assistant|>", "<|endoftext|>"])
    tok.save(TOKENIZER_PATH)
    return tok


class PackedPretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len, max_lines=None):
        packed_bin = "out/pretrain_packed.bin"
        if os.path.exists(packed_bin):
            with open(packed_bin, "rb") as f:
                raw = bytearray(f.read())
            self.data = torch.frombuffer(raw, dtype=torch.int16).reshape(-1, max_len + 1)
            print(f"已从 C++ 打包文件秒级加载 {len(self.data):,} 个满载训练块！")
            return
        eos_id = tokenizer.special_tokens["<|endoftext|>"]
        pad_id = tokenizer.special_tokens["<|pad|>"]

        chunks = []
        buf = []
        line_count = 0
        t0 = time.time()

        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_lines is not None and i >= max_lines:
                    break
                text = json.loads(line).get("text") or ""
                if not isinstance(text, str):
                    continue
                text = text.strip()
                if not text:
                    continue
                line_count += 1
                buf.extend(tokenizer.encode(text))
                buf.append(eos_id)

                while len(buf) >= max_len + 1:
                    chunks.append(buf[: max_len + 1])
                    buf = buf[max_len:]

                if (i + 1) % 200000 == 0:
                    print(f"已编码 {i + 1:,} 条文本 -> 切出 {len(chunks):,} 块 (用时 {time.time() - t0:.1f}s)")

        if not chunks and buf:
            buf = buf + [pad_id] * (max_len + 1 - len(buf))
            chunks.append(buf[: max_len + 1])

        self.data = torch.tensor(chunks, dtype=torch.int16)
        print(f"打包完成！{line_count:,} 条文本 -> {len(self.data):,} 个满载块 (每块 {max_len} Token)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        chunk = self.data[idx].long()
        return chunk[:-1], chunk[1:]


def get_lr(step, total_steps, warmup_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs.json", help="配置文件路径")
    parser.add_argument("--preset", type=str, default="64M", help="选择档位: 13M_local / 29M / 64M / 104M")
    args = parser.parse_args()

    cfg, full_cfg = load_config(args.config, args.preset)
    pt = full_cfg["pretrain"]
    print(f"=== 启动预训练 | 配置档: [{args.preset}] | {pt} ===")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    data_path, is_demo = ensure_dataset()
    tokenizer = load_or_train_tokenizer(data_path, cfg.vocab_size, is_demo)

    # 动态对齐真实词表大小与 pad_id
    cfg.vocab_size = len(tokenizer.vocab)
    cfg.pad_id = tokenizer.special_tokens["<|pad|>"]

    dataset = PackedPretrainDataset(data_path, tokenizer, max_len=cfg.max_len, max_lines=pt["max_lines"])
    loader = DataLoader(dataset, batch_size=pt["batch_size"], shuffle=True, num_workers=0)

    epochs = 25 if is_demo else pt["epochs"]
    grad_accum = 1 if is_demo else pt["grad_accum_steps"]

    model = MiniDeepSeek(cfg).to(device)
    print(f"设备: {device} | 模型总参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=pt["max_lr"], weight_decay=0.05)
    use_cuda = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    total_opt_steps = math.ceil(len(loader) / grad_accum) * epochs
    warmup_steps = int(total_opt_steps * 0.05)
    opt_step = 0
    log_every = 20 if is_demo else 100

    start_time = time.time()
    model.train()
    optimizer.zero_grad()

    for epoch in range(epochs):
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_cuda):
                _, loss = model(x, y)
                loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                lr = get_lr(opt_step, total_opt_steps, warmup_steps, pt["max_lr"], pt["min_lr"])
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % log_every == 0 or opt_step == 1:
                    elapsed = time.time() - start_time
                    print(
                        f"[Pretrain] Epoch {epoch + 1}/{epochs} | 步 {opt_step:5d}/{total_opt_steps} | "
                        f"Loss: {loss.item():.4f} | LR: {lr:.6f} | 已用: {elapsed / 60:.1f} min"
                    )

                if opt_step % 2000 == 0:
                    torch.save({"config": cfg, "model_state": model.state_dict()}, SAVE_MODEL_PATH)

        torch.save({"config": cfg, "model_state": model.state_dict()}, SAVE_MODEL_PATH)

    print(f"预训练全部完成！已保存至 {SAVE_MODEL_PATH}")
