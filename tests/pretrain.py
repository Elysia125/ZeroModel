import torch
from fast_bpe import FastBPE
from model import MiniDeepSeek

device = "cuda"
tok = FastBPE()
tok.load("../out/tokenizer.json")
ckpt = torch.load("../out/pretrain_model.pth", map_location=device, weights_only=False)
m = MiniDeepSeek(ckpt["config"]).to(device)
m.load_state_dict(ckpt["model_state"])
for p in ["人工智能", "今天天气", "中国的首都是"]:
    x = torch.tensor([tok.encode(p)], device=device)
    y = m.generate(x, 100, temperature=0.7, top_k=40, eos_id=tok.special_tokens["<|endoftext|>"])
    print(f"[{p}] -> {tok.decode(y[0].tolist())}")
