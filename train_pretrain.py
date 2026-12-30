import argparse
import json
import math
import os
import time
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from fast_bpe import FastBPE
from model import MiniDeepSeek, load_config


REAL_DATA_PATH = "dataset/pretrain_t2t_mini.jsonl"
DEMO_DATA_PATH = "dataset/demo_pretrain.jsonl"
TOKENIZER_PATH = "out/tokenizer.json"
PACKED_BIN_PATH = "out/pretrain_packed.bin"


def ensure_dataset():
    os.makedirs("dataset", exist_ok=True)
    os.makedirs("out", exist_ok=True)
    if os.path.exists(REAL_DATA_PATH):
        return REAL_DATA_PATH, False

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

    print("正在训练 BPE 分词器...")
    texts = []
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 25000:
                break
            t = json.loads(line).get("text") or ""
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())

    bpe_vocab = 500 if is_demo else (target_total_vocab - 4)
    tok.train("\n".join(texts), vocab_size=bpe_vocab)
    tok.register_special_tokens(["<|pad|>", "<|user|>", "<|assistant|>", "<|endoftext|>"])
    tok.save(TOKENIZER_PATH)
    return tok


class PackedPretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len, max_lines=None):
        if os.path.exists(PACKED_BIN_PATH) and max_lines is None:
            with open(PACKED_BIN_PATH, "rb") as f:
                raw = bytearray(f.read())
            self.data = torch.frombuffer(raw, dtype=torch.int16).reshape(-1, max_len + 1)
            print(f"已从 C++ 打包文件秒级加载 {len(self.data):,} 个满载训练块！")
            return

        eos_id = tokenizer.special_tokens["<|endoftext|>"]
        pad_id = tokenizer.special_tokens["<|pad|>"]
        chunks, buf = [], []
        line_count = 0

        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_lines is not None and i >= max_lines:
                    break
                text = json.loads(line).get("text") or ""
                if not isinstance(text, str) or not text.strip():
                    continue
                line_count += 1
                buf.extend(tokenizer.encode(text.strip()))
                buf.append(eos_id)
                while len(buf) >= max_len + 1:
                    chunks.append(buf[: max_len + 1])
                    buf = buf[max_len:]

        if not chunks and buf:
            buf = buf + [pad_id] * (max_len + 1 - len(buf))
            chunks.append(buf[: max_len + 1])

        self.data = torch.tensor(chunks, dtype=torch.int16)
        print(f"打包完成！{line_count:,} 条文本 -> {len(self.data):,} 块")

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


def atomic_save(obj, path):
    """原子保存：先写 .tmp 再替换，防止写入中途断电写坏文件"""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_progress(ckpt_path, model_path, cfg, model, optimizer, scaler, epoch, sample_idx, opt_step, completed):
    atomic_save({"config": cfg, "model_state": model.state_dict()}, model_path)
    atomic_save({
        "config": cfg,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "sample_idx": sample_idx,
        "opt_step": opt_step,
        "completed": completed,
    }, ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs.json")
    parser.add_argument("--preset", type=str, default="64M")
    parser.add_argument("--ckpt_path", type=str, default="out/pretrain_ckpt.pt")
    parser.add_argument("--save_path", type=str, default="out/pretrain_model.pth")
    parser.add_argument("--save_every", type=int, default=500, help="每隔多少优化步保存一次断点")
    parser.add_argument("--resume", action="store_true", help="加上此参数即启用断点续训")
    args = parser.parse_args()

    cfg, full_cfg = load_config(args.config, args.preset)
    pt = full_cfg["pretrain"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 若启用断点续训且检测到已完成，直接安全退出（方便 && 自动跳到 SFT）
    resume_ckpt = None
    if args.resume and os.path.exists(args.ckpt_path):
        resume_ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
        if resume_ckpt.get("completed", False):
            print(f"检测到预训练断点 [{args.ckpt_path}] 已全部完成！自动跳过进入下一阶段。")
            raise SystemExit(0)
        cfg = resume_ckpt["config"]

    data_path, is_demo = ensure_dataset()
    tokenizer = load_or_train_tokenizer(data_path, cfg.vocab_size, is_demo)
    if resume_ckpt is None:
        cfg.vocab_size = len(tokenizer.vocab)
        cfg.pad_id = tokenizer.special_tokens["<|pad|>"]

    dataset = PackedPretrainDataset(data_path, tokenizer, max_len=cfg.max_len, max_lines=pt["max_lines"])

    epochs = 25 if is_demo else pt["epochs"]
    grad_accum = 1 if is_demo else pt["grad_accum_steps"]
    batch_size = pt["batch_size"]

    model = MiniDeepSeek(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=pt["max_lr"], weight_decay=0.05)
    use_cuda = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))

    start_epoch, start_sample_idx, opt_step = 0, 0, 0
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        if resume_ckpt.get("scaler_state"):
            scaler.load_state_dict(resume_ckpt["scaler_state"])
        start_epoch = resume_ckpt["epoch"]
        start_sample_idx = resume_ckpt["sample_idx"]
        opt_step = resume_ckpt["opt_step"]
        print(f"=== 成功恢复预训练断点！从 Epoch {start_epoch+1}, 样本位置 {start_sample_idx:,}, 步 {opt_step} 继续 ===")
    else:
        print(f"=== 从头启动预训练 | 档位: [{args.preset}] | 参数量: {sum(p.numel() for p in model.parameters()):,} ===")

    batches_per_epoch = math.ceil(len(dataset) / batch_size)
    total_opt_steps = math.ceil(batches_per_epoch / grad_accum) * epochs
    warmup_steps = int(total_opt_steps * 0.05)
    log_every = 20 if is_demo else 100

    start_time = time.time()
    model.train()
    optimizer.zero_grad()

    for epoch in range(start_epoch, epochs):
        # 用确定性随机种子生成本轮打乱顺序，断点重启时直接从 start_sample_idx 切片继续，零浪费！
        g = torch.Generator()
        g.manual_seed(42 + epoch)
        perm = torch.randperm(len(dataset), generator=g).tolist()

        cur_start = start_sample_idx if epoch == start_epoch else 0
        if cur_start >= len(perm):
            continue

        sub_dataset = Subset(dataset, perm[cur_start:])
        loader = DataLoader(sub_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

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
                        f"[Pretrain] Epoch {epoch+1}/{epochs} | 步 {opt_step:5d}/{total_opt_steps} | "
                        f"Loss: {loss.item():.4f} | LR: {lr:.6f} | 本次耗时: {elapsed/60:.1f} min"
                    )

                # 中途定期保存断点（若刚好到本轮末尾，留给循环外面的轮末保存处理）
                if opt_step % args.save_every == 0 and (step + 1) < len(loader):
                    consumed = cur_start + (step + 1) * batch_size
                    save_progress(args.ckpt_path, args.save_path, cfg, model, optimizer, scaler,
                                  epoch, consumed, opt_step, completed=False)
                    print(f"  -> [断点已保存] 步 {opt_step}, 样本进度 {consumed:,}/{len(dataset):,}")

        is_done = (epoch + 1 == epochs)
        save_progress(args.ckpt_path, args.save_path, cfg, model, optimizer, scaler,
                      epoch + 1, 0, opt_step, completed=is_done)
        print(f"Epoch {epoch+1} 结束并已存盘！")

    print(f"预训练全部完成！纯净权重: {args.save_path}")

    # nohup bash -c "python -u train_pretrain.py --preset 200M --resume && python -u train_sft.py --preset 200M --num_workers 4 --resume" > train_all.log 2>&1 &