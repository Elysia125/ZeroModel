import argparse
import json
import math
import os
import time
import torch
from torch.utils.data import Dataset, DataLoader

from fast_bpe import FastBPE
from model import MiniDeepSeek, load_config

DEMO_SFT_PATH = "dataset/demo_sft.jsonl"
TOKENIZER_PATH = "out/tokenizer.json"


def ensure_sft_dataset(data_path):
    if os.path.exists(data_path):
        print(f"检测到真实对话数据集: {data_path}")
        return data_path, False

    print(f"未检测到 {data_path}，生成迷你对话练习集 {DEMO_SFT_PATH}")
    demo_convs = [
        [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！请问有什么可以帮你的吗？"}],
        [{"role": "user", "content": "你是谁？"},
         {"role": "assistant", "content": "我是一个从零手写搭建的中文AI对话助手。"}],
    ]
    with open(DEMO_SFT_PATH, "w", encoding="utf-8") as f:
        for _ in range(150):
            for c in demo_convs:
                f.write(json.dumps({"conversations": c}, ensure_ascii=False) + "\n")
    return DEMO_SFT_PATH, True


class SFTDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_len, max_lines=None):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = tokenizer.special_tokens["<|pad|>"]
        self.user_id = tokenizer.special_tokens["<|user|>"]
        self.asst_id = tokenizer.special_tokens["<|assistant|>"]
        self.eos_id = tokenizer.special_tokens["<|endoftext|>"]
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_lines is not None and i >= max_lines:
                    break
                convs = json.loads(line).get("conversations", [])
                if convs and all(
                        isinstance(m.get("content"), str)
                        and m.get("role") in ("user", "assistant")
                        and not m.get("tool_calls")
                        for m in convs
                ):
                    if any(m.get("role") == "assistant" for m in convs):
                        self.samples.append(convs)
                if (i + 1) % 300000 == 0:
                    print(f"已加载 SFT 数据 {i + 1:,} 行...")
        print(f"SFT 数据加载完成，有效纯对话条数: {len(self.samples):,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        convs = self.samples[idx]
        ids = []
        mask = []

        for msg in convs:
            content_ids = self.tokenizer.encode(msg["content"])
            if msg["role"] == "user":
                ids.extend([self.user_id] + content_ids + [self.eos_id])
                mask.extend([0] + [0] * len(content_ids) + [0])
            else:
                ids.extend([self.asst_id] + content_ids + [self.eos_id])
                mask.extend([0] + [1] * len(content_ids) + [1])

        ids = ids[: self.max_len + 1]
        mask = mask[: self.max_len + 1]

        ids_t = torch.tensor(ids, dtype=torch.long)
        mask_t = torch.tensor(mask, dtype=torch.long)

        x = ids_t[:-1]
        y = ids_t[1:].clone()
        y_mask = mask_t[1:]
        y[y_mask == 0] = self.pad_id
        return x, y


def make_collate_fn(pad_id):
    def collate_fn(batch):
        max_b = max(x.size(0) for x, _ in batch)
        xs, ys = [], []
        for x, y in batch:
            pad_len = max_b - x.size(0)
            if pad_len > 0:
                x = torch.cat([x, torch.full((pad_len,), pad_id, dtype=torch.long)])
                y = torch.cat([y, torch.full((pad_len,), pad_id, dtype=torch.long)])
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)

    return collate_fn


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
    parser.add_argument("--init_from", type=str, default="out/pretrain_model.pth")
    parser.add_argument("--data_path", type=str, default="dataset/sft_t2t_mini.jsonl")
    parser.add_argument("--save_path", type=str, default="out/sft_model.pth")
    args = parser.parse_args()

    _, full_cfg = load_config(args.config, args.preset)
    sft = full_cfg["sft"]
    print(f"=== 启动 SFT 微调 | 配置档: [{args.preset}] | {sft} ===")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    tokenizer = FastBPE()
    tokenizer.load(TOKENIZER_PATH)
    pad_id = tokenizer.special_tokens["<|pad|>"]

    # 模型结构严格继承自预训练保存下来的 cfg
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = MiniDeepSeek(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"已加载预训练基座权重: {args.init_from}")

    sft_path, is_demo = ensure_sft_dataset(args.data_path)
    dataset = SFTDataset(sft_path, tokenizer, max_len=cfg.max_len, max_lines=sft["max_lines"])
    loader = DataLoader(
        dataset,
        batch_size=sft["batch_size"],
        shuffle=True,
        num_workers=0,
        collate_fn=make_collate_fn(pad_id),
    )

    epochs = 6 if is_demo else sft["epochs"]
    grad_accum = 1 if is_demo else sft["grad_accum_steps"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=sft["max_lr"], weight_decay=0.05)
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
            if (y == pad_id).all():
                continue
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_cuda):
                _, loss = model(x, y)
                loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                lr = get_lr(opt_step, total_opt_steps, warmup_steps, sft["max_lr"], sft["min_lr"])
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
                        f"[SFT] Epoch {epoch + 1}/{epochs} | 步 {opt_step:5d}/{total_opt_steps} | "
                        f"Loss: {loss.item():.4f} | LR: {lr:.6f} | 已用: {elapsed / 60:.1f} min"
                    )

                if opt_step % 2000 == 0:
                    torch.save({"config": cfg, "model_state": model.state_dict()}, args.save_path)

        torch.save({"config": cfg, "model_state": model.state_dict()}, args.save_path)

    print(f"SFT 对话微调完成！已保存至 {args.save_path}")
