import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# 1. 准备一小段迷你对话语料
corpus = (
    "用户：你好！请问你叫什么名字？\n"
    "助手：你好呀！我是一个AI对话助手。\n"
    "用户：今天天气怎么样？\n"
    "助手：今天天气真好，适合学习AI！\n"
)

# 2. 极简按字分词器（和 SimpleBPE 作用一样：文字 <-> 整数ID）
chars = sorted(list(set(corpus)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
print(f"词表大小: {vocab_size} 个字, 语料总长: {len(corpus)} 个字")

# 把整段语料变成一串数字，并错位一格切出题目 X 和答案 Y
data = torch.tensor([stoi[ch] for ch in corpus], device=device)
X = data[:-1]  # 除了最后一个字
Y = data[1:]   # 除了第一个字（往后错开一格，就是标准答案！）

# 3. 搭建模型参数（全是你认识的张量！）
embed_dim = 16   # 每个字的“档案卡”用 16 个小数来描述
hidden_dim = 32  # 隐藏层放 32 个神经元

E  = (torch.randn((vocab_size, embed_dim), device=device) * 0.2).requires_grad_(True)   # 【新】词向量表
W1 = (torch.randn((embed_dim, hidden_dim), device=device) * 0.2).requires_grad_(True)
b1 = torch.zeros((hidden_dim,), device=device, requires_grad=True)
W2 = (torch.randn((hidden_dim, vocab_size), device=device) * 0.2).requires_grad_(True)
b2 = torch.zeros((vocab_size,), device=device, requires_grad=True)

params = [E, W1, b1, W2, b2]
lr = 1.0

# 4. 开始训练！
for step in range(500):
    # --- 前向计算 ---
    # 查词向量表：把一串字编号 (73,) 变成 73 张档案卡组成的矩阵 (73, 16)
    x_emb = E[X]

    # 过两层神经网络 + 手写 SiLU
    h = x_emb @ W1 + b1
    h = h * (1.0 / (1.0 + torch.exp(-h)))
    logits = h @ W2 + b2  # 输出每个字预测下一位时，对词表里 38 个字的打分 (73, 38)

    # 手写 Softmax + 交叉熵
    logits_safe = logits - logits.max(dim=-1, keepdim=True).values
    exp_logits = torch.exp(logits_safe)
    probs = exp_logits / exp_logits.sum(dim=-1, keepdim=True)
    correct_probs = probs[torch.arange(len(Y), device=device), Y]
    loss = -torch.log(correct_probs + 1e-9).mean()

    # --- 反向传播 & 更新 ---
    for p in params:
        if p.grad is not None:
            p.grad.zero_()
    loss.backward()
    with torch.no_grad():
        for p in params:
            p -= lr * p.grad

    if (step + 1) % 100 == 0 or step == 0:
        print(f"第 {step+1:3d} 轮 | Loss: {loss.item():.4f}")

# 5. 让模型开口接龙说话！（自回归生成）
print("\n=== 训练完成，让模型从 '用' 字开始自己往下编！ ===")
cur_ids = [stoi["用"]]

with torch.no_grad():  # 说话阶段不需要算导数，关掉求导省显存
    for _ in range(60):
        x_emb = E[torch.tensor(cur_ids, device=device)]  # 取出当前这 1 个字的档案卡 (1, 16)
        h = x_emb @ W1 + b1
        h = h * (1.0 / (1.0 + torch.exp(-h)))
        logits = h @ W2 + b2
        logits_safe = logits - logits.max(dim=-1, keepdim=True).values
        probs = torch.exp(logits_safe) / torch.exp(logits_safe).sum(dim=-1, keepdim=True)
        # 按概率转大转盘抽签选出下一个字！
        next_id = torch.multinomial(probs[-1], num_samples=1).item()
        cur_ids.append(next_id)  # 把新猜出的字作为下一轮的输入，继续接龙！

print("".join(itos[idx] for idx in cur_ids))