import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)


# 1. 手写 RMSNorm 稳压器
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps  # 防止万一数字全为 0 时除以 0 报错
        self.weight = nn.Parameter(torch.ones(dim))  # 可学习的音量微调系数

    def forward(self, x):
        # 沿着最后一维算均方根: sqrt(mean(x^2))
        rms = torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight



# 2. 手写 RoPE 旋转位置编码（固定不学习的时钟刻度尺）
def precompute_rope(head_dim, max_len):
    half = head_dim // 2
    # 不同小表盘的转速：第0对转得飞快，最后一对转得极慢
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half).float() / half))
    positions = torch.arange(max_len).float()
    # 算出每个位置 m 在每个表盘上要转的角度: m * theta，形状 (max_len, half)
    angles = torch.outer(positions, freqs) # 外积，每个数两辆相乘
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    # x 形状: (B, num_heads, T, head_dim)
    T = x.shape[2]
    half = x.shape[-1] // 2
    # 截取前 T 个位置的旋转角度，自动广播到所有样本和所有头
    cos = cos[:T]  # (T, half)
    sin = sin[:T]  # (T, half)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1) # 在指定维度进行拼接


# 3. 手写 多头因果自注意力 (带 RoPE)
class CausalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        # nn.Linear(..., bias=False) 就是纯矩阵乘法 x @ W
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        # 生成 Q, K, V 并拆成多头: (B, T, D) -> (B, T, H, head_dim) -> (B, H, T, head_dim)
        Q = self.wq(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.wk(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.wv(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 用 RoPE 旋转 Q 和 K（V 不转！）
        Q = apply_rope(Q, cos, sin)
        K = apply_rope(K, cos, sin)

        # 配对打分 + 因果掩码遮住未来
        scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.tril(torch.ones((T, T), device=x.device))
        scores = scores.masked_fill(mask == 0, -1e9)

        # 手写 Softmax
        scores_safe = scores - scores.max(dim=-1, keepdim=True).values
        attn = torch.exp(scores_safe) / torch.exp(scores_safe).sum(dim=-1, keepdim=True)

        # 吸收干货并拼回 (B, T, D)
        out = (attn @ V).transpose(1, 2).reshape(B, T, D)
        return self.wo(out)


# 4. 手写 SwiGLU 门控思考层
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        gate = self.w_gate(x)
        silu_gate = gate * (1.0 / (1.0 + torch.exp(-gate)))  # 手写 SiLU
        return self.w_down(silu_gate * self.w_up(x))


# 5. 把上面零件拼成 1 个标准 Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, hidden_dim):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, hidden_dim)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


# 6. 组装完整的迷你 DeepSeek 架构模型！（叠加 num_layers 层）
class MiniDeepSeek(nn.Module):
    def __init__(self, vocab_size, dim=64, num_heads=4, num_layers=2, hidden_dim=128, max_len=128):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, hidden_dim) for _ in range(num_layers)
        ])
        self.norm_final = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # 把固定的 RoPE 表盘注册为常量 buffer，调用 .to(device) 时自动跟着进显卡
        cos, sin = precompute_rope(dim // num_heads, max_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, idx):
        x = self.tok_emb(idx)  # (B, T, dim)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm_final(x)
        return self.lm_head(x)  # (B, T, vocab_size)


# ================= 用我们的新架构跑通测试 =================
if __name__ == "__main__":
    corpus = (
        "用户：你好！请问你叫什么名字？\n"
        "助手：你好呀！我是一个AI对话助手。\n"
        "用户：今天天气怎么样？\n"
        "助手：今天天气真好，适合学习AI！\n"
    )
    chars = sorted(list(set(corpus)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    data = torch.tensor([stoi[ch] for ch in corpus], device=device)
    X = data[:-1].unsqueeze(0)  # 加上 Batch 维度，形状变成 (1, 73)
    Y = data[1:].unsqueeze(0)   # 形状 (1, 73)

    model = MiniDeepSeek(vocab_size=vocab_size, dim=64, num_heads=4, num_layers=2, hidden_dim=128).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型搭建完成！总参数量: {total_params:,} 个参数")

    lr = 0.5
    for step in range(400):
        logits = model(X)  # (1, 73, vocab_size)

        # 展平成二维算交叉熵
        logits_flat = logits.reshape(-1, vocab_size)
        targets_flat = Y.reshape(-1)
        logits_safe = logits_flat - logits_flat.max(dim=-1, keepdim=True).values
        exp_logits = torch.exp(logits_safe)
        probs = exp_logits / exp_logits.sum(dim=-1, keepdim=True)
        correct_probs = probs[torch.arange(len(targets_flat), device=device), targets_flat]
        loss = -torch.log(correct_probs + 1e-9).mean()

        # 一键对所有层的所有参数清零梯度！
        for p in model.parameters():
            if p.grad is not None:
                p.grad.zero_()
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= lr * p.grad

        if (step + 1) % 80 == 0 or step == 0:
            print(f"第 {step+1:3d} 轮 | Loss: {loss.item():.4f}")

    print("\n=== 生成测试（注意看 '今天天气真好' 还吞字吗！） ===")
    cur_ids = torch.tensor([[stoi["用"]]], device=device)
    with torch.no_grad():
        for _ in range(70):
            logits = model(cur_ids[:, -model.max_len:])
            last_logits = logits[:, -1, :]
            last_safe = last_logits - last_logits.max(dim=-1, keepdim=True).values
            probs = torch.exp(last_safe) / torch.exp(last_safe).sum(dim=-1, keepdim=True)
            next_id = torch.multinomial(probs, num_samples=1)
            cur_ids = torch.cat([cur_ids, next_id], dim=1)

    print("".join(itos[i] for i in cur_ids[0].tolist()))