class Value:
    """一个会记住自己“身世”和“责任（梯度）”的数字"""

    def __init__(self, data, _children=(), _op=""):
        self.data = data          # 存放实际的数值
        self.grad = 0.0           # 存放“梯度/责任”：我变化一点，最终结果会变多少？
        self._backward = lambda: None  # 负责把责任传给上游的小函数
        self._prev = set(_children)    # 记住自己是由谁算出来的（上游节点）
        self._op = _op            # 记录操作符（方便理解）

    def __neg__(self):
        return self * Value(-1.0)

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # 加法求导：直接把下游的责任原封不动(x 1.0)传给左右两边
            # 注意这里用 += 而不是 =，因为同一个变量可能在公式里被用了多次，责任必须累加！
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # 乘法求导：传给左边的责任要乘以右边的值，传给右边的要乘以左边的值
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def backward(self):
        """从当前节点出发，全自动反向传播计算所有上游的梯度"""
        # 1. 拓扑排序：先理清先后顺序，保证下游所有路径都算完了，再往上游传
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # 2. 终点对自己本身的敏感度永远是 1.0（我涨1，我就涨1）
        self.grad = 1.0

        # 3. 倒着顺序，挨个调用 _backward() 往回传话！
        for node in reversed(topo):
            node._backward()


# # ================= 验算一下 =================
# if __name__ == "__main__":
#     # 构造一个小公式：L = (w * x + b) * f
#     w = Value(2.0)
#     x = Value(-3.0)
#     b = Value(10.0)
#     f = Value(-2.0)
#
#     d = w * x + b   # 2 * (-3) + 10 = 4.0
#     L = d * f       # 4.0 * (-2.0) = -8.0
#
#     # 一键自动求导！
#     L.backward()
#
#     print(f"最终结果 L = {L.data}")
#     print(f"w 的梯度 (w.grad) = {w.grad}")
#     print(f"b 的梯度 (b.grad) = {b.grad}")
#     print(f"f 的梯度 (f.grad) = {f.grad}")


# ================= 第一次让 AI 自己学习！ =================
if __name__ == "__main__":
    # 题目：输入 x = 2.0，我们希望模型能学会输出 target = 10.0
    x = Value(2.0)
    target = Value(10.0)

    # 一开始参数 w 和 b 全是瞎蒙的：2 * 1 + 0 = 2.0（离 10.0 差远了）
    w = Value(1.0)
    b = Value(0.0)

    learning_rate = 0.02  # 下山步长（学习率）

    for step in range(15):
        # 1. 前向计算：算出当前预测值和错误(Loss)
        pred = w * x + b
        diff = pred - target
        loss = diff * diff  # 误差的平方

        # 2. 【极其关键】每轮反向传播前，把要学习的参数梯度清零！
        # 如果不清零，上一轮的坡度会靠 += 累加到这一轮上，导致数值彻底乱套
        w.grad = 0.0
        b.grad = 0.0

        # 3. 反向传播：自动算出每个参数脚下的坡度 (偏导数)
        loss.backward()

        # 4. 梯度下降：顺着坡度往谷底挪一小步
        w.data -= learning_rate * w.grad
        b.data -= learning_rate * b.grad

        print(f"第 {step+1:2d} 轮 | 预测值: {pred.data:6.3f} | 误差 Loss: {loss.data:8.4f} | w={w.data:.3f}, b={b.data:.3f}")