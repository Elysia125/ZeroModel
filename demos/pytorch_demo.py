import torch

# 1. 自动选择显卡 ("cuda")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"当前使用的计算设备: {device}")

torch.manual_seed(42)  # 固定随机种子

# 2. 准备输入 X (2, 3) 和目标 Y_target (2, 2)，直接扔进显卡！
# 数据本身不需要更新，所以不用开梯度追踪
X = torch.tensor([
    [1.0, 2.0, -1.0],
    [0.5, -1.0, 2.0]
], device=device)

Y_target = torch.tensor([
    [4.0, -2.0],
    [1.0, 5.0]
], device=device)

# 3. 定义要学习的参数 W (3, 2) 和 b (2,)
# 先生成 -0.5 ~ 0.5 的随机数，再开启梯度追踪 (requires_grad=True)
W = torch.rand((3, 2), device=device) - 0.5
W.requires_grad_(True)

b = torch.zeros((2,), device=device, requires_grad=True)

lr = 0.02

for step in range(40):
    # 1. 前向计算：Y = X @ W + b（+ b 会自动广播加到每一行上）
    out = X @ W + b

    # 2. 计算误差 Loss：每个位置相减、平方、再全部求和
    loss = ((out - Y_target) ** 2).sum()

    # 3. 梯度清零（第1轮还没反向传播过，grad 是 None，所以先判断一下）
    if W.grad is not None:
        W.grad.zero_()
    if b.grad is not None:
        b.grad.zero_()

    # 4. 反向传播：方法名跟我们手写的一模一样！
    loss.backward()

    # 5. 参数更新：包在 no_grad() 隔离带里进行梯度下降
    with torch.no_grad():
        W -= lr * W.grad
        b -= lr * b.grad

    if (step + 1) % 5 == 0 or step == 0:
        # loss.item() 是把显卡里的单个数字取回给 Python 打印
        print(f"第 {step+1:2d} 轮 | 总误差 Loss: {loss.item():.6f}")

print("\n训练完成后的预测结果:")
print(out)