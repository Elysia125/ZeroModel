# 04. PyTorch 常用函数与工程实战手册

## 1. 张量自动广播机制（Broadcasting）两条铁律

只要牢记以下两条铁律，3 秒即可心算任意两个张量能不能做 `+ - * /` 或比较运算：
* **铁律 1（右对齐，左补 1）**：把两个张量的形状从**最右边**对齐，左边维度不够的自动补 **`1`**。
* **铁律 2（相等或有 1 才能拉）**：对齐后逐位检查，每一对数字必须**相等**或**其中一个是 `1`**（是 `1` 的维度会自动复制拉伸到对方长度）；否则直接报错。

**项目中的 4 个真实案例：**
1. `logits (4, 2) - max (4, 1)` $\rightarrow$ 右对齐后第 1 维是 `2` vs `1`，把 `max` 复制成 2 列。*(若忘写 `keepdim=True`，`max` 变成 `(4,)`，左补 1 变成 `(1, 4)`，最右维 `2` vs `4` 既不等也不是 `1`，直接报错！)*
2. `scores (4, T, T)` 与 `mask (T, T)` $\rightarrow$ `mask` 左补 1 变成 `(1, T, T)`，自动复制到 4 个注意力头。
3. `x1 (B, H, T, 4)` 与 `cos[:T] (T, 4)` $\rightarrow$ `cos` 左补两个 1 变成 `(1, 1, T, 4)`，自动广播到全部样本和全部头。

---

## 2. 项目高频 PyTorch 函数速查字典

### 2.1 张量创建与初始化
| 函数 | 作用与用法示例 | 备注 |
| :--- | :--- | :--- |
| `torch.tensor(data, device=..., dtype=...)` | 把 Python 列表变成张量 | 常用 `dtype=torch.long` 存整数索引，`torch.int16` 省内存存训练集 |
| `torch.arange(start, end)` | 生成连续整数序列 | `torch.arange(4)` $\rightarrow$ `[0, 1, 2, 3]` |
| `torch.zeros(shape)` / `torch.ones(shape)` | 生成全 0 / 全 1 张量 | 初始化偏置或掩码底座 |
| `torch.full((n,), val)` | 生成全填满同一个值的张量 | `torch.full((2,), 99)` $\rightarrow$ `[99, 99]`（动态填充常用） |
| `torch.randn(shape)` / `torch.rand(shape)` | 生成标准正态分布 / `0~1` 均匀分布随机数 | 权重初始化记得缩小（如 `* 0.02`），防开局算爆炸 |
| `torch.tril(mat)` | 保留矩阵左下三角，右上角清零 | `torch.tril(torch.ones((T, T), dtype=torch.bool))` 生成因果掩码 |
| `torch.outer(a, b)` | 一维向量外积（乘法九九表） | `(M,)` 与 `(N,)` 交叉相乘生成 `(M, N)`，用于 RoPE 角度表 |

### 2.2 形状变换与拼接
| 函数 | 作用与核心区别 |
| :--- | :--- |
| `x.size(0)` / `x.shape` | 查看张量维度大小，`x.size(0)` 等价于 `x.shape[0]` |
| `x.reshape(...)` | 改变张量视图形状（不改变底层元素顺序，比 `view` 更安全，经过 `transpose` 后也能直接用） |
| `x.transpose(d1, d2)` | 交换两个维度的位置（例如 `K.transpose(-2, -1)` 把最后两维转置） |
| `x.unsqueeze(0)` | 在指定位置强行插出一个长度为 `1` 的新维度（如 `(73,)` 变 `(1, 73)` 加上 Batch 维） |
| `torch.cat([a, b], dim=...)` | **接火车车厢**：沿已有维度拼接，**不增加新维度**（如 `(3,)` 接 `(2,)` 变 `(5,)`；`(..., 4)` 沿 `dim=-1` 接 `(..., 4)` 变 `(..., 8)`） |
| `torch.stack([a, b], dim=0)` | **叠盘子**：专门**创造出一个新维度**把多个同形状张量叠起来（如 2 个 `(5,)` 叠成 `(2, 5)`） |

### 2.3 索引、筛选与采样
| 用法 | 作用与原理解析 |
| :--- | :--- |
| `probs[torch.arange(N), targets]` | **按坐标成对取值**：左边行号 `[0, 1, ..., N-1]`，右边列号 `targets`，一一配对抓出每个样本正确答案的概率 |
| `scores.masked_fill(mask == 0, float("-inf"))` | **条件替换**：把条件为 `True` 的格子替换成指定值。半精度（`float16`）下必须用 `float("-inf")` 而不能用 `-1e9`，防止溢出报错 |
| `v, idx = torch.topk(logits, K)` | 找出每行最大的 `K` 个值和它们原来的下标 |
| `logits[logits < v[:, [-1]]] = float("-inf")` | **Top-k 淘汰过滤**：`v[:, [-1]]` 加中括号保住 `(B, 1)` 二维形状作为录取分数线，利用布尔索引把低于门槛的词全部设成 `-inf` |
| `torch.multinomial(probs, num_samples=1)` | 按概率面积大小“转大转盘”随机抽签选出下一个 Token ID |

### 2.4 数学、神经网络层与融合算子
| 用法 | 说明 |
| :--- | :--- |
| `torch.exp(x)` / `torch.log(x)` / `torch.sqrt(x)` / `torch.cos(x)` | **逐元素计算**，输出形状与输入完全一致 |
| `torch.sigmoid(x)` | `1 / (1 + e^(-x))`，内部做了防溢出保护 |
| `F.softmax(logits, dim=-1)` | 沿最后一维做防溢出的 Softmax，把打分变成概率 |
| `F.cross_entropy(logits, targets, ignore_index=pad_id)` | 底层融合版 Softmax + 交叉熵，比手动建中间矩阵省 4 倍显存，并自动跳过 `pad_id` 不算误差 |
| `nn.Module` / `nn.Parameter` | 参数大管家基类，自动把层内权重收集进 `model.parameters()` |
| `nn.Linear(in_f, out_f, bias=False)` | 线性矩阵乘法，底层权重按 `(out_f, in_f)` 存储 |
| `nn.Embedding(vocab_size, dim)` | 词向量查找表，输入整数 ID 必须为 `int64` (`long`) 或 `int32` |
| `self.register_buffer("cos", cos)` | 注册不需要求导更新的固定常量，调用 `.to(device)` 时自动随模型搬进显卡 |

### 2.5 内存、上下文与训练保存控制
* **`torch.no_grad()`**：拉起求导隔离带（在**推理生成**以及早期的**手动参数更新**时使用，不建计算图，大幅省显存）。
* **`model.eval()` / `model.train()`**：切换评估/训练模式（确保推理与训练状态一致）。
* **`torch.amp.autocast` & `GradScaler`**：自动混合精度上下文与 `float16` 梯度缩放保镖（调用 `clip_grad_norm_` 前记得先 `scaler.unscale_(optimizer)`）。
* **`torch.save` / `torch.load(..., weights_only=False)`**：保存字典权重与配置对象；PyTorch 2.4+ 加载包含自定义 `ModelConfig` dataclass 的存档时需传 `weights_only=False`。

---

## 3. 训练工程管线核心技巧总结

### 3.1 仓库存储优化：`int16` vs `int64`
PyTorch 默认整数类型为 `int64`（`long`，占 8 字节/个）。我们的词表只有 `6,400`，完全落在 `int16`（2 字节/个，上限 `32,767`）范围内。
仓库 `self.data` 用 `torch.int16` 存储几亿个 Token 可**省下 4 倍内存**，每次 `__getitem__` 取出 1 条时再用 `.long()` 转回 `int64` 喂给 `nn.Embedding`。

### 3.2 Pretrain 首尾拼接切块（Sequence Packing）
把所有预训练文章编码并接上 `<|endoftext|>` 串成长龙，按 `max_len + 1` 切块，每次从 `max_len` 处接续向后切（确保块间过渡处也被预测），**100% 满载真文字，零 `<|pad|>` 算力浪费**。

### 3.3 SFT 动态填充（Dynamic Padding）与 `Loss Mask`
* **动态填充**：不在 `__getitem__` 里死板补齐到 `max_len`，而是通过 `make_collate_fn(pad_id)` 闭包传给 `DataLoader(collate_fn=...)`，只按当前 Batch（例如 8 条）里最长那条的长度对齐，使用 `torch.full` + `torch.cat` 补齐后，再用 `torch.stack` 叠成二维张量。
* **Loss Mask 错位细节**：构建时只把 `assistant` 回复内容**以及结尾的 `<|endoftext|>`** 标记为 `mask = 1`（教模型答完立刻闭嘴）；`user` 提问以及 `<|assistant|>` 前缀自身标记为 `0`。切片 `y = ids[1:]`、`y_mask = mask[1:]` 后将 `y[y_mask == 0] = pad_id`，并配合 `if (y == pad_id).all(): continue` 防止全掩码样本导致交叉熵出现 `NaN`。

### 3.4 规模规划与个性化微调策略
* **甜点天花板**：指同时满足**显存不爆、单次免费时长内训完、现有语料能喂饱**的最佳有效参数上限（如 16G T4 上配合 `minimind_dataset` 约为 `104M`，性价比首选 `29M`/`64M`）。
* **个性化三步走**：① 通用预训练（学会说人话） $\rightarrow$ ② 通用 SFT（学会正常问答与常识） $\rightarrow$ ③ 低学习率混合微调（将几百上千条定制性格/名字样本重复 3~5 遍，掺入 5,000~10,000 条通用对话防灾难性遗忘）。