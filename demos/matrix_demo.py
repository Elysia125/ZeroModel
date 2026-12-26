import random

from autograd_demo import Value

random.seed(42)  # 固定随机种子，保证每次运行结果一样



def matmul(A, B):
    """
    纯 Python 手写矩阵乘法: C = A @ B
    核心规则：C 第 i 行第 j 列的数 = A 的第 i 行 与 B 的第 j 列 对应相乘再全相加
    """
    rows_A, cols_A = len(A), len(A[0])
    rows_B, cols_B = len(B), len(B[0])
    assert cols_A == rows_B, f"矩阵形状对不上: ({rows_A},{cols_A}) x ({rows_B},{cols_B})"

    C = []
    for i in range(rows_A):          # 遍历 A 的每一行
        row = []
        for j in range(cols_B):      # 遍历 B 的每一列
            acc = Value(0.0)
            for k in range(cols_A):  # 对应位置相乘并累加
                acc = acc + A[i][k] * B[k][j]
            row.append(acc)
        C.append(row)
    return C


# ================= 用手搓矩阵搭建并训练一个“线性层” =================
if __name__ == "__main__":
    # 输入 X: 2 条数据，每条有 3 个特征 -> 形状 (2, 3)
    X = [
        [Value(1.0), Value(2.0), Value(-1.0)],
        [Value(0.5), Value(-1.0), Value(2.0)],
    ]

    # 我们希望模型学会输出的目标结果 -> 形状 (2, 2)
    Y_target = [
        [Value(4.0), Value(-2.0)],
        [Value(1.0), Value(5.0)],
    ]

    # 这一层的可学习参数：权重矩阵 W (3, 2) 随机初始化，偏置 b (2,) 初始为 0
    W = [[Value(random.uniform(-0.5, 0.5)) for _ in range(2)] for _ in range(3)]
    b = [Value(0.0) for _ in range(2)]

    lr = 0.02  # 学习率

    for step in range(40):
        # 1. 前向计算：Y = X @ W + b
        out = matmul(X, W)
        for i in range(len(out)):
            for j in range(len(out[0])):
                # 两条数据共用同一组偏置 b[0], b[1]（这在 PyTorch 里叫“广播机制”）
                out[i][j] = out[i][j] + b[j]

        # 2. 计算总误差 Loss：把 2x2 个预测差值全部平方相加
        loss = Value(0.0)
        for i in range(len(out)):
            for j in range(len(out[0])):
                diff = out[i][j] - Y_target[i][j]
                loss = loss + diff * diff

        # 3. 梯度清零（把 W 和 b 里所有参数清零）
        for row in W:
            for param in row:
                param.grad = 0.0
        for param in b:
            param.grad = 0.0

        # 4. 反向传播 & 全员更新
        loss.backward()
        for row in W:
            for param in row:
                param.data -= lr * param.grad
        for param in b:
            param.data -= lr * param.grad

        if (step + 1) % 5 == 0 or step == 0:
            print(f"第 {step+1:2d} 轮 | 总误差 Loss: {loss.data:.6f}")

    print("\n训练完成后的预测结果（对照目标 [[4.0, -2.0], [1.0, 5.0]]）:")
    for row in out:
        print([round(v.data, 3) for v in row])