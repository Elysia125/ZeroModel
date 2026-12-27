import argparse
import warnings

import torch

from fast_bpe import FastBPE
from model import MiniDeepSeek

warnings.filterwarnings("ignore", message=".*flash attention.*")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="out/sft_model.pth")
    parser.add_argument("--tokenizer_path", type=str, default="out/tokenizer.json")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = FastBPE()
    tokenizer.load(args.tokenizer_path)
    user_id = tokenizer.special_tokens["<|user|>"]
    asst_id = tokenizer.special_tokens["<|assistant|>"]
    eos_id = tokenizer.special_tokens["<|endoftext|>"]

    ckpt = torch.load(args.model_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = MiniDeepSeek(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print("=" * 50)
    print("你的从零手写对话模型已上线！(输入 'clear' 清空记忆，输入 'exit' 退出)")
    print("=" * 50)

    history_ids = []  # 保存多轮对话的上下文历史 Token！

    while True:
        user_text = input("\n你: ").strip()
        if not user_text:
            continue
        if user_text.lower() == "exit":
            break
        if user_text.lower() == "clear":
            history_ids = []
            print("[系统] 已清空对话记忆！")
            continue

        # 按训练时一模一样的格式拼接输入：<|user|>问题<|endoftext|><|assistant|>
        turn_ids = [user_id] + tokenizer.encode(user_text) + [eos_id, asst_id]
        history_ids.extend(turn_ids)

        # 若历史太长，截断保留最近的部分，留出足够空间给 AI 回复
        if len(history_ids) > cfg.max_len - 64:
            history_ids = history_ids[-(cfg.max_len - 64):]

        in_tensor = torch.tensor([history_ids], dtype=torch.long, device=device)
        out_tensor = model.generate(
            in_tensor,
            max_new_tokens=150,
            temperature=0.6,
            top_k=30,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_id=eos_id,
        )

        # 只截取模型刚刚新吐出来的回答部分
        new_ids = out_tensor[0, len(history_ids):].tolist()
        history_ids.extend(new_ids)
        if not new_ids or new_ids[-1] != eos_id:
            history_ids.append(eos_id)

        # 解码打印（去掉末尾的 <|endoftext|> 控制符）
        reply_ids = [i for i in new_ids if i != eos_id]
        print(f"AI: {tokenizer.decode(reply_ids)}")
