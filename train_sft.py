import argparse
import json
import math
import os
import time
import torch
from torch.utils.data import Dataset, DataLoader, Subset

from fast_bpe import FastBPE
from model import MiniDeepSeek, load_config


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
                    print(f"已加载 SFT 数据 {i+1:,} 行...")
        print(f"SFT 数据加载完成，有效纯对话条数: {len(self.samples):,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        convs = self.samples[idx]
        ids, mask = [], []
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
        y[mask_t[1:] == 0] = self.pad_id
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


def atomic_save(obj, path):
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
    parser.add_argument("--init_from", type=str, default="out/pretrain_model.pth")
    parser.add_argument("--data_path", type=str, default="dataset/sft_t2t_mini.jsonl")
    parser.add_argument("--ckpt_path", type=str, default="out/sft_ckpt.pt")
    parser.add_argument("--save_path", type=str, default="out/sft_model.pth")
    parser.add_argument("--num_workers", type=int, default=0, help="Linux云端推荐设 4，Windows本地设 0")
    parser.add_argument("--save_every", type=int, default=500, help="每隔多少优化步保存一次断点")
    parser.add_argument("--resume", action="store_true", help="加上此参数即启用断点续训")
    args = parser.parse_args()

    _, full_cfg = load_config(args.config, args.preset)
    sft = full_cfg["sft"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    resume_ckpt = None
    if args.resume and os.path.exists(args.ckpt_path):
        resume_ckpt = torch.load(args.ckpt_path, map_location=device, weights_only=False)
        if resume_ckpt.get("completed", False):
            print(f"检测到 SFT 断点 [{args.ckpt_path}] 已全部完成！自动跳过。")
            raise SystemExit(0)
        cfg = resume_ckpt["config"]
    else:
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        cfg = init_ckpt["config"]

    tokenizer = FastBPE()
    tokenizer.load("out/tokenizer.json")
    pad_id = tokenizer.special_tokens["<|pad|>"]

    dataset = SFTDataset(args.data_path, tokenizer, max_len=cfg.max_len, max_lines=sft["max_lines"])

    epochs = sft["epochs"]
    grad_accum = sft["grad_accum_steps"]
    batch_size = sft["batch_size"]

    model = MiniDeepSeek(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=sft["max_lr"], weight_decay=0.05)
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
        print(f"=== 成功恢复 SFT 断点！从 Epoch {start_epoch+1}, 样本位置 {start_sample_idx:,}, 步 {opt_step} 继续 ===")
    else:
        model.load_state_dict(init_ckpt["model_state"])
        print(f"=== 从权重 [{args.init_from}] 启动 SFT | 档位: [{args.preset}] ===")

    batches_per_epoch = math.ceil(len(dataset) / batch_size)
    total_opt_steps = math.ceil(batches_per_epoch / grad_accum) * epochs
    warmup_steps = int(total_opt_steps * 0.05)

    start_time = time.time()
    model.train()
    optimizer.zero_grad()

    for epoch in range(start_epoch, epochs):
        g = torch.Generator()
        g.manual_seed(42 + epoch)
        perm = torch.randperm(len(dataset), generator=g).tolist()

        cur_start = start_sample_idx if epoch == start_epoch else 0
        if cur_start >= len(perm):
            continue

        sub_dataset = Subset(dataset, perm[cur_start:])
        loader = DataLoader(
            sub_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=make_collate_fn(pad_id),
        )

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

                if opt_step % 100 == 0 or opt_step == 1:
                    elapsed = time.time() - start_time
                    print(
                        f"[SFT] Epoch {epoch+1}/{epochs} | 步 {opt_step:5d}/{total_opt_steps} | "
                        f"Loss: {loss.item():.4f} | LR: {lr:.6f} | 本次耗时: {elapsed/60:.1f} min"
                    )

                if opt_step % args.save_every == 0 and (step + 1) < len(loader):
                    consumed = cur_start + (step + 1) * batch_size
                    save_progress(args.ckpt_path, args.save_path, cfg, model, optimizer, scaler,
                                  epoch, consumed, opt_step, completed=False)
                    print(f"  -> [断点已保存] 步 {opt_step}, 样本进度 {consumed:,}/{len(dataset):,}")

        is_done = (epoch + 1 == epochs)
        save_progress(args.ckpt_path, args.save_path, cfg, model, optimizer, scaler,
                      epoch + 1, 0, opt_step, completed=is_done)
        print(f"SFT Epoch {epoch+1} 结束并已存盘！")

    print(f"SFT 全部完成！纯净权重: {args.save_path}")