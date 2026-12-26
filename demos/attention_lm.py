import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# 1. 还是同一段语料和词表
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

# 2. 定义参数
embed_dim = 16
head_dim = 16
hidden_dim = 32

E = (torch.randn((vocab_size, embed_dim), device=device) * 0.2).requires_grad_(True)

# 【新增】Self-Attention 的三张卡片生成矩阵：Q, K, V
W_q = (torch.randn((embed_dim, head_dim), device=device) * 0.2).requires_grad_(True)
W_k = (torch.randn((embed_dim, head_dim), device=device) * 0.2).requires_grad_(True)
W_v = (torch.randn((embed_dim, head_dim), device=device) * 0.2).requires_grad_(True)

# 原来的思考层 MLP 参数
W1 = (torch.randn((embed_dim, hidden_dim), device=device) * 0.2).requires_grad_(True)
b1 = torch.zeros((hidden_dim,), device=device, requires_grad=True)
W2 = (torch.randn((hidden_dim, vocab_size), device=device) * 0.2).requires_grad_(True)
b2 = torch.zeros((vocab_size,), device=device, requires_grad=True)

params = [E, W_q, W_k, W_v, W1, b1, W2, b2]


def forward(idx_seq):
    T = len(idx_seq)
    x_emb = E[idx_seq]  # (T, 16)

    # === 【核心新增】自注意力机制 (Self-Attention) ===
    # 1. 生成每个字的提问(Q)、标签(K)、干货(V)
    Q = x_emb @ W_q  # (T, 16)
    K = x_emb @ W_k  # (T, 16)
    V = x_emb @ W_v  # (T, 16)

    # 2. 计算两两关注度打分，并除以根号 head_dim 防止数值过大
    scores = (Q @ K.T) / (head_dim ** 0.5)  # (T, T)

    # 3. 因果掩码：只保留下三角(自己和过去)，右上角(未来)填成 -1e9 屏蔽掉
    mask = torch.tril(torch.ones((T, T), device=device))
    scores = scores.masked_fill(mask == 0, -1e9)

    # 4. 手写 Softmax，把打分变成每行的“关注度百分比”
    scores_safe = scores - scores.max(dim=-1, keepdim=True).values
    attn_weights = torch.exp(scores_safe) / torch.exp(scores_safe).sum(dim=-1, keepdim=True)

    # 5. 按百分比吸收上下文干货，并加回原本的自己身上（残差连接）
    context = attn_weights @ V  # (T, 16)
    x = x_emb + context         # (T, 16)

    # === 后面的思考层 MLP 和之前完全一样 ===
    h = x @ W1 + b1
    h = h * (1.0 / (1.0 + torch.exp(-h)))
    logits = h @ W2 + b2
    return logits


# 3. 训练 800 轮
lr = 1.0
for step in range(800):
    logits = forward(X)

    # 手写 Softmax + 交叉熵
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

# 4. 用你刚才写的标准接龙方式生成！这次喂入 cur_ids 真的起作用了！
print("\n=== 训练完成！看看治好金鱼脑之后的说话效果 ===")
cur_ids = [stoi["用"]]
with torch.no_grad():
    for _ in range(70):
        logits = forward(torch.tensor(cur_ids, device=device))
        last_logits = logits[-1:]  # 只取最后一个字对下一个字的预测打分 (1, 38)
        last_safe = last_logits - last_logits.max(dim=-1, keepdim=True).values
        probs = torch.exp(last_safe) / torch.exp(last_safe).sum(dim=-1, keepdim=True)

        next_id = torch.multinomial(probs, num_samples=1).item()
        cur_ids.append(next_id)

print("".join(itos[idx] for idx in cur_ids))