import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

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
X = data[:-1]
Y = data[1:]

# 模型参数规模配置
max_len = 128     # 模型的最大上下文容量（一次最多能回看多少个字）
embed_dim = 32    # 每个字的总特征维度
num_heads = 4     # 注意力头数（必须能整除 embed_dim）
head_dim = embed_dim // num_heads  # 每个头分到 8 维
hidden_dim = 64

# 1. 字义档案表 E + 【新增 1】座位档案表 Pos_E
E = (torch.randn((vocab_size, embed_dim), device=device) * 0.2).requires_grad_(True)
Pos_E = (torch.randn((max_len, embed_dim), device=device) * 0.2).requires_grad_(True)

# 2. 【新增 2】多头注意力参数（4 个头打包在一个 32x32 矩阵里一起算，最后用 W_o 汇总）
W_q = (torch.randn((embed_dim, embed_dim), device=device) * 0.2).requires_grad_(True)
W_k = (torch.randn((embed_dim, embed_dim), device=device) * 0.2).requires_grad_(True)
W_v = (torch.randn((embed_dim, embed_dim), device=device) * 0.2).requires_grad_(True)
W_o = (torch.randn((embed_dim, embed_dim), device=device) * 0.2).requires_grad_(True)

# 3. 思考层 MLP 参数
W1 = (torch.randn((embed_dim, hidden_dim), device=device) * 0.2).requires_grad_(True)
b1 = torch.zeros((hidden_dim,), device=device, requires_grad=True)
W2 = (torch.randn((hidden_dim, vocab_size), device=device) * 0.2).requires_grad_(True)
b2 = torch.zeros((vocab_size,), device=device, requires_grad=True)

params = [E, Pos_E, W_q, W_k, W_v, W_o, W1, b1, W2, b2]


def forward(idx_seq):
    # 如果输入太长超过窗口容量，就只保留最近的 max_len 个字
    idx_seq = idx_seq[-max_len:]
    T = len(idx_seq)

    # 1. 字义 + 位置编码：生成座位号 [0, 1, ..., T-1] 去查 Pos_E
    positions = torch.arange(T, device=device)
    x_emb = E[idx_seq] + Pos_E[positions]  # (T, 32)

    # === 2. 多头自注意力机制 (Multi-Head Self-Attention) ===
    # 把 (T, 32) 拆成 (T, 4头, 8维)，再交换第0和第1维变成 (4头, T, 8维)
    Q = (x_emb @ W_q).reshape(T, num_heads, head_dim).transpose(0, 1)
    K = (x_emb @ W_k).reshape(T, num_heads, head_dim).transpose(0, 1)
    V = (x_emb @ W_v).reshape(T, num_heads, head_dim).transpose(0, 1)

    # 4 个头同时互不干扰地做矩阵乘法: (4, T, 8) @ (4, 8, T) -> (4, T, T)
    # K.transpose(-2, -1) 表示只把 K 的最后两维交换位置
    scores = (Q @ K.transpose(-2, -1)) / (head_dim ** 0.5)

    # 因果掩码：自动广播到 4 个头的打分表上，全部遮住未来
    mask = torch.tril(torch.ones((T, T), device=device))
    scores = scores.masked_fill(mask == 0, -1e9)

    # Softmax 算出 4 份独立的关注百分比 (4, T, T)
    scores_safe = scores - scores.max(dim=-1, keepdim=True).values
    attn_weights = torch.exp(scores_safe) / torch.exp(scores_safe).sum(dim=-1, keepdim=True)

    # 4 个头各自吸收干货: (4, T, T) @ (4, T, 8) -> (4, T, 8)
    context = attn_weights @ V
    # 把 4 个头重新合并回 (T, 32)，再过 W_o 让 4 位侦探汇总交流
    context = context.transpose(0, 1).reshape(T, embed_dim) @ W_o

    # 残差连接：原本的自己 + 汇总后的上下文
    x = x_emb + context

    # === 3. 思考层 MLP ===
    h = x @ W1 + b1
    h = h * (1.0 / (1.0 + torch.exp(-h)))
    logits = h @ W2 + b2
    return logits


# 4. 训练 600 轮
lr = 0.8
for step in range(600):
    logits = forward(X)

    logits_safe = logits - logits.max(dim=-1, keepdim=True).values
    exp_logits = torch.exp(logits_safe)
    probs = exp_logits / exp_logits.sum(dim=-1, keepdim=True)
    correct_probs = probs[torch.arange(len(Y), device=device), Y]
    loss = -torch.log(correct_probs + 1e-9).mean()

    for p in params:
        if p.grad is not None:
            p.grad.zero_()
    loss.backward()
    with torch.no_grad():
        for p in params:
            p -= lr * p.grad

    if (step + 1) % 100 == 0 or step == 0:
        print(f"第 {step+1:3d} 轮 | Loss: {loss.item():.4f}")

# 5. 生成测试
print("\n=== 训练完成！看看加上位置编码 + 4头注意力后的效果 ===")
cur_ids = [stoi["用"]]
with torch.no_grad():
    for _ in range(70):
        logits = forward(torch.tensor(cur_ids, device=device))
        last_logits = logits[-1:]
        last_safe = last_logits - last_logits.max(dim=-1, keepdim=True).values
        probs = torch.exp(last_safe) / torch.exp(last_safe).sum(dim=-1, keepdim=True)

        next_id = torch.multinomial(probs, num_samples=1).item()
        cur_ids.append(next_id)

print("".join(itos[idx] for idx in cur_ids))