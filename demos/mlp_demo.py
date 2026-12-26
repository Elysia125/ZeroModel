import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)

# 1. 造一个“纯直线绝对学不会”的题（同号选0，异号选1）
X = torch.tensor([
    [ 1.0,  1.0],
    [ 1.0, -1.0],
    [-1.0,  1.0],
    [-1.0, -1.0],
], device=device)
targets = torch.tensor([0, 1, 1, 0], device=device)  # 4道选择题的标准答案

# 2. 搭建一个两层神经网络：输入(2) -> 隐藏层(8个神经元) -> 输出(2个选项的打分)
W1 = (torch.randn((2, 8), device=device) * 0.5).requires_grad_(True)
b1 = torch.zeros((8,), device=device, requires_grad=True)

W2 = (torch.randn((8, 2), device=device) * 0.5).requires_grad_(True)
b2 = torch.zeros((2,), device=device, requires_grad=True)

params = [W1, b1, W2, b2]
lr = 0.5  # 交叉熵的梯度很温和，步子可以迈大一点

for step in range(200):
    # --- 前向计算 ---
    h = X @ W1 + b1

    # 【核心积木 1】手写 SiLU 激活函数（DeepSeek 同款！试着把这行注释掉对比看看！）
    h = h * (1.0 / (1.0 + torch.exp(-h)))

    # 第二层输出每道题对 [选项0, 选项1] 的原始打分 (logits)
    logits = h @ W2 + b2

    # --- 【核心积木 2】手写 Softmax + 交叉熵损失 ---
    # 1) 每行减去自己的最大值，防止 exp 算爆炸（dim=-1 表示沿着每一行操作）
    logits_safe = logits - logits.max(dim=-1, keepdim=True).values
    exp_logits = torch.exp(logits_safe)

    # 2) Softmax：算出每道题选 0 和选 1 的概率百分比
    probs = exp_logits / exp_logits.sum(dim=-1, keepdim=True)

    # 3) 交叉熵：从 4 行里分别挑出正确答案对应的概率，算 -log(p) 求平均
    correct_probs = probs[torch.arange(4, device=device), targets]
    loss = -torch.log(correct_probs).mean()

    # --- 反向传播 & 参数更新 ---
    for p in params:
        if p.grad is not None:
            p.grad.zero_()

    loss.backward()

    with torch.no_grad():
        for p in params:
            p -= lr * p.grad

    if (step + 1) % 40 == 0 or step == 0:
        print(f"第 {step+1:3d} 轮 | 交叉熵 Loss: {loss.item():.4f}")

print("\n训练完成后，模型给 4 道题分配的概率 [选0的概率, 选1的概率]:")
print(torch.round(probs.detach(), decimals=3))