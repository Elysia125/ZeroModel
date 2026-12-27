# From-Scratch Dialogue LLM (从零手写现代对话大语言模型)

一个**完全从零实现**的中文对话大语言模型学习与实战仓库。

项目坚持**最小化依赖原则**：不使用 `transformers` 等高层模型封装库，仅使用 Python 标准库与 PyTorch 基础张量/自动求导能力，从最底层的**标量自动求导引擎**、**纯 Python BPE 分词器**、**手写矩阵乘法**出发，一步步演进并搭建出与 **DeepSeek / Llama / GPT** 一脉相承的现代 Decoder-only Transformer 架构，并完成 **预训练（Pretrain）$\rightarrow$ 对话微调（SFT）$\rightarrow$ 多轮终端对话** 的全流程闭环。

---

## ✨ 项目特色

* **循序渐进的学习轨迹（`demos/`）：** 保留了从 `Value` 自动求导、三层循环矩阵乘法到多头自注意力、RoPE 旋转位置编码的完整演进脚本，每一步都可独立运行验证。
* **纯 Python 高速分词器（`fast_bpe.py`）：** 零第三方分词库依赖，基于 UTF-8 字节级 BPE 算法，支持正则预切分、增量更新、词表缓存、特殊控制符（`<|pad|>`、`<|user|>`、`<|assistant|>`、`<|endoftext|>`）以及 JSON 保存/加载。
* **现代主流大模型架构（`model.py`）：**
  * **Pre-Norm + RMSNorm：** 更稳、更快的均方根归一化
  * **RoPE（旋转位置编码）：** 无需额外位置嵌入参数，天然具备相对位置感知
  * **Causal Multi-Head Self-Attention：** 带因果掩码的多头自注意力
  * **SwiGLU：** 门控前馈网络，提升表达能力
  * **Weight Tying & 残差初始化缩放：** 输入/输出层共享权重，残差支路出口缩水初始化防止深层爆炸
* **工业级训练管线：**
  * **Pretrain 阶段：** 采用 **Sequence Packing（首尾拼接切块）** + `int16` 紧凑存储，零 `<|pad|>` 算力浪费
  * **SFT 阶段：** 采用 **Dynamic Padding（动态填充）** + **Loss Mask（损失掩码）**，仅在 AI 回答及结束符上计算交叉熵损失
  * **训练优化：** `AdamW` 优化器、Warmup 线性预热 + Cosine 余弦退火、梯度裁剪（`clip_grad_norm_`）、混合精度（自动适配 `bfloat16` / `float16 + GradScaler`）及梯度累积

---

## 📁 目录结构

```text
.
├── README.md
├── configs.json                  # 多档位模型与训练超参数配置 (13M_local / 29M / 64M / 104M)
├── fast_bpe.py                   # 纯 Python 字节级 BPE 分词器（支持正则切分与增量合并）
├── model.py                      # MiniDeepSeek 核心模型结构与配置加载器
├── train_pretrain.py             # 第一阶段：预训练脚本（Sequence Packing）
├── train_sft.py                  # 第二阶段：监督对话微调脚本（Dynamic Padding + Loss Mask）
├── chat.py                       # 终端多轮交互式对话脚本
├── identity.py                   # 更换sft训练集中的模型名字和开发者名
├── bpe_tool.cc                   # 使用c++编写的bpe编码，避免python编码过慢
│
├── demos/                        # 【底层原理学习路径，建议按序号顺序阅读运行】
│   ├── bpe_demo.py               # 1. 初代纯 Python BPE 分词器（含特殊控制符）
│   ├── autograd_demo.py          # 2. 纯 Python 手写自动求导引擎 Value 与梯度下降
│   ├── matrix_demo.py            # 3. 纯 Python 手写矩阵乘法 matmul 与线性层训练
│   ├── pytorch_demo.py           # 4. PyTorch CUDA 显卡加速对照实验
│   ├── mlp_demo.py               # 5. 手写 SiLU 激活函数 + 手写 Softmax 与交叉熵损失
│   ├── first_lm.py               # 6. 初代语言模型（Embedding 查表 + 自回归抽签接龙）
│   ├── attention_lm.py           # 7. 手写单头因果自注意力（Q / K / V + 因果掩码）
│   ├── mha_pos_lm.py             # 8. 多头自注意力（Multi-Head）+ 可学习位置编码
│   └── modern_transformer_demo.py# 9. 现代架构雏形（RMSNorm + RoPE + SwiGLU）
│
├── dataset/                      # 数据集存放目录（运行后自动创建）
└── out/                          # 词表与模型权重输出目录（运行后自动创建）
```

---

## 🛠️ 环境要求

* Python 3.8+
* PyTorch 2.0+（推荐安装支持 CUDA 的 GPU 版本以启用混合精度加速）

安装 PyTorch 示例（请根据自身 CUDA 版本选择，自行查阅官网下载）：
```bash
pip install torch
```

---

## ⚙️ 模型档位配置 (`configs.json`)

通过 `--preset` 参数即可在本地调试与云端全量训练之间无缝切换：

| 档位名称 | 实际参数量 | `dim` / `heads` / `layers` | 上下文 `max_len` | 适用硬件与场景 |
| :--- | :---: | :---: | :---: | :--- |
| `13M_local` | ~13M | 384 / 6 / 6 | 256 | 本地 6G 显存调试、快速跑通全流程 |
| `29M` | ~29M | 512 / 8 / 8 | 512 | 云端 T4 (16G) 黄金性价比版（约 2~3h） |
| `64M` | ~64M | 640 / 8 / 12 | 512 | 云端 16G/24G 进阶流畅版（默认档位） |
| `104M` | ~104M | 768 / 12 / 14 | 512 | 云端 16G T4 甜点天花板 / 24G 卡 |

---

## 🚀 快速开始

### 方式 A：本地极速体验（无需提前下载大数据集）

若 `dataset/` 下没有真实语料，训练脚本会自动生成一份迷你演示语料以跑通全流程（6G 显卡几十秒即可跑完）：

```bash
# 1. 第一阶段：预训练（自动训练词表并保存至 out/tokenizer.json 和 out/pretrain_model.pth）
python train_pretrain.py --preset 13M_local

# 2. 第二阶段：SFT 对话微调（保存至 out/sft_model.pth）
python train_sft.py --preset 13M_local

# 3. 启动多轮终端聊天（输入 clear 清空记忆，exit 退出）
python chat.py
```

---

### 方式 B：使用真实中文语料训练完整对话模型

推荐使用开源中文语料库 `minimind_dataset`（`pretrain_t2t_mini.jsonl` 与 `sft_t2t_mini.jsonl`）：

#### 1. 下载数据集到 `dataset/` 目录

**HuggingFace（海外/Kaggle 等环境）：**
```bash
mkdir -p dataset
wget -O dataset/pretrain_t2t_mini.jsonl https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl
wget -O dataset/sft_t2t_mini.jsonl https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/sft_t2t_mini.jsonl
# （可选）下载身份认知数据集，替换名称后混入 SFT 实现自定义模型名称
wget -O dataset/lora_identity.jsonl https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/lora_identity.jsonl
```

**国内镜像（HF-Mirror）：**
```bash
mkdir -p dataset
wget -O dataset/pretrain_t2t_mini.jsonl https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl
wget -O dataset/sft_t2t_mini.jsonl https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main/sft_t2t_mini.jsonl
```

> ⚠️ **注意：** 如果之前用演示集运行过，切换真实大数据集前请先删除旧的 `out/tokenizer.json`，以便基于真实语料重新构建完整的 `6,400` 词表。

#### 2. 启动两阶段训练与对话

```bash
# 第一阶段：预训练（以 64M 为例，也可替换为 29M 或 104M）
python train_pretrain.py --preset 64M

# 第二阶段：SFT 对话微调
python train_sft.py --preset 64M

# 开始对话（若在云端训练，只需将 out/tokenizer.json 与 out/sft_model.pth 下载回本地运行即可）
python chat.py
```
**可选前置操作（python的预训练集tokenizer编码太慢，使用C++加速）**
```bash
# 1. 编译（几秒钟）
g++ -O3 -std=c++17 -pthread bpe_tool.cc -o bpe_tool

# 2. 训练 6400 词表并直接输出 Python 认识的 out/tokenizer.json（~1秒！）
./bpe_tool --train dataset/pretrain_t2t_mini.jsonl out/tokenizer.json 6400 25000

# 3. 多线程极速把 1.24GB 编码打包成 out/pretrain_packed.bin（~10秒！）
./bpe_tool --encode dataset/pretrain_t2t_mini.jsonl out/tokenizer.json out/pretrain_packed.bin 512
```

---

## 🧠 训练流程说明

1. **Tokenizer 训练：** 从预训练语料中抽样构建 `6,400` 大小的字节级 BPE 词表，并预留 `<|pad|>`、`<|user|>`、`<|assistant|>`、`<|endoftext|>` 四个控制符。
2. **Pretrain（基座模型）：** 将文本拼接并用 `<|endoftext|>` 分隔，按 `max_len` 满载切块训练 Next-Token Prediction，使模型掌握汉语语法、句式与基础知识。
3. **SFT（对话模型）：** 将对话组织为 `<|user|>问题<|endoftext|><|assistant|>回答<|endoftext|>` 格式，通过掩码屏蔽人类提问部分，仅对模型回答与结束符计算交叉熵损失，教会模型一问一答与适时停止。

---

## 🙏 致谢与学习参考

* 训练数据格式参考与采用开源社区的 [minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)
* 底层原理学习灵感来源于 Andrej Karpathy 的 *micrograd*、*minbpe* 与 *nanoGPT* 系列教程