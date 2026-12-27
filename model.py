import json
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import platform
if platform.system() == "Windows" and torch.cuda.is_available():
    torch.backends.cuda.enable_flash_sdp(False)

@dataclass
class ModelConfig:
    vocab_size: int = 6400
    dim: int = 384          # 本地 6G 调试推荐 384 (~13M参数)；云端 24G 正式训可改 512 或 768
    num_heads: int = 6      # 必须整除 dim (384 / 6 = 64 维/头)
    num_layers: int = 6     # 本地调试 6 层；云端 24G 可改 8~12 层
    hidden_dim: int = 1024  # SwiGLU 内部宽度，约为 (8/3)*dim 且为 64 的倍数
    max_len: int = 256      # 上下文窗口长度；云端可改 512 或 1024
    pad_id: int = 0

def load_config(config_path="configs.json", preset="64M"):
    """从 configs.json 中按档位名称加载模型与训练配置"""
    with open(config_path, "r", encoding="utf-8") as f:
        all_configs = json.load(f)
    if preset not in all_configs:
        raise ValueError(f"未找到配置档 '{preset}'，可选档位: {list(all_configs.keys())}")
    raw = all_configs[preset]
    return ModelConfig(**raw["model"]), raw

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # 放到 float32 里算平方求均值，防止半精度训练时溢出，算完再转回原精度
        x_fp32 = x.float()
        rms = torch.sqrt((x_fp32 ** 2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_fp32 / rms) * self.weight.float()).type_as(x)


def precompute_rope(head_dim, max_len):
    half = head_dim // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half).float() / half))
    positions = torch.arange(max_len).float()
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    T = x.shape[2]
    half = x.shape[-1] // 2
    cos = cos[:T].to(x.dtype)
    sin = sin[:T].to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        Q = self.wq(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.wk(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.wv(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        Q = apply_rope(Q, cos, sin)
        K = apply_rope(K, cos, sin)

        # scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # mask = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
        # # 用 float("-inf") 在 float16/bfloat16 下最安全，不会像 -1e9 那样溢出
        # scores = scores.masked_fill(~mask, float("-inf"))
        #
        # attn = F.softmax(scores.float(), dim=-1).type_as(scores)
        # out = (attn @ V).transpose(1, 2).reshape(B, T, D)
        # return self.wo(out)
        # 使用pytorch库来加速
        out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        gate = self.w_gate(x)
        silu_gate = gate * torch.sigmoid(gate)  # 即 x * (1 / (1 + e^-x))
        return self.w_down(silu_gate * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim)
        self.attn = CausalSelfAttention(cfg.dim, cfg.num_heads)
        self.norm2 = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg.dim, cfg.hidden_dim)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniDeepSeek(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm_final = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # 权重共享 (Weight Tying)：输入词表与输出预测层共用同一份参数，省参数且学得更快
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.dim // cfg.num_heads, cfg.max_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

        # 权重初始化 + 残差出口缩水保护
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.num_layers))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        x = self.norm_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # 底层融合版交叉熵，省4倍显存，并自动跳过 pad_id 不算误差
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=self.cfg.pad_id,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.7, top_k=40, top_p=0.9, repetition_penalty=1.15, eos_id=None):
        self.eval()
        prompt_len = idx.size(1)  # 记录输入长度，只惩罚本轮新生成的词
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            # 1. 重复惩罚（只针对本轮已生成过的非特殊 Token）
            if repetition_penalty != 1.0 and idx.size(1) > prompt_len:
                seen_ids = set(idx[0, prompt_len:].tolist())
                if eos_id is not None:
                    seen_ids.discard(eos_id)
                for tid in seen_ids:
                    if logits[0, tid] > 0:
                        logits[0, tid] /= repetition_penalty
                    else:
                        logits[0, tid] *= repetition_penalty

            if temperature == 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                # 2. Top-k 过滤
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                # 3. Top-p 核采样过滤（按累计概率动态划线）
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_remove = cum_probs > top_p
                    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                    sorted_remove[..., 0] = False
                    remove_mask = sorted_remove.scatter(1, sorted_indices, sorted_remove)
                    logits[remove_mask] = float("-inf")

                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and (next_id == eos_id).all():
                break
        self.train()
        return idx