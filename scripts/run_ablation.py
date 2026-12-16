"""消融实验：四种 Transformer 变体在 40M token 低配下训练，对比 baseline。"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs336_basics.experiments import train
from cs336_basics.models import MultiHeadSelfAttention, RMSNorm, SwiGLU, TransformerLM
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


class NoNormBlock(nn.Module):
    """去掉块内两个 RMSNorm 的 pre-norm 块。"""

    def __init__(self, d_model, num_heads, d_ff, rope_theta, max_seq_len):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope_theta=rope_theta, max_seq_len=max_seq_len)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        x = x + self.attn(x, positions)
        x = x + self.ffn(x)
        return x


class PostNormBlock(nn.Module):
    """post-norm 块：先残差后归一化。"""

    def __init__(self, d_model, num_heads, d_ff, rope_theta, max_seq_len):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope_theta=rope_theta, max_seq_len=max_seq_len)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        x = self.ln1(x + self.attn(x, positions))
        x = self.ln2(x + self.ffn(x))
        return x


class ReLUFFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)))


class ReLUBlock(nn.Module):
    """FFN 换成 ReLU 的 pre-norm 块，d_ff 用 4*d_model 与 SwiGLU 参数量对齐。"""

    def __init__(self, d_model, num_heads, d_ff, rope_theta, max_seq_len):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope_theta=rope_theta, max_seq_len=max_seq_len)
        self.ln2 = RMSNorm(d_model)
        self.ffn = ReLUFFN(d_model, d_ff)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        x = x + self.attn(self.ln1(x), positions)
        x = x + self.ffn(self.ln2(x))
        return x


class VariantLM(nn.Module):
    def __init__(self, vocab_size, d_model, block_cls, num_layers, num_heads, d_ff, rope_theta, context_length, final_norm):
        super().__init__()
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [block_cls(d_model, num_heads, d_ff, rope_theta, context_length) for _ in range(num_layers)]
        )
        self.ln_final = RMSNorm(d_model) if final_norm else nn.Identity()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, indices):
        x = self.token_embeddings(indices)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x))


def build_model(variant, vocab_size, context_length, d_model, num_layers, num_heads, d_ff):
    if variant == "baseline":
        return TransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta=10000.0)
    if variant == "no_rope":
        # rope_theta=None 时 MHA 不建 RoPE，其余结构不变
        return TransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta=None)
    configs = {
        "no_norm": (NoNormBlock, d_ff, False),
        "post_norm": (PostNormBlock, d_ff, True),
        "relu": (ReLUBlock, 4 * d_model, True),
    }
    block_cls, d_ff_actual, final_norm = configs[variant]
    return VariantLM(vocab_size, d_model, block_cls, num_layers, num_heads, d_ff_actual, 10000.0, context_length, final_norm)


def main():
    parser = argparse.ArgumentParser(description="消融实验")
    parser.add_argument("--variant", required=True, choices=["baseline", "no_norm", "post_norm", "no_rope", "relu"])
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--train-iters", type=int, default=4883)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    vocab_size, context_length, d_model, num_layers, num_heads, d_ff = 10000, 256, 512, 4, 16, 1344
    model = build_model(args.variant, vocab_size, context_length, d_model, num_layers, num_heads, d_ff).to(args.device)
    print(f"变体 {args.variant}，参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    train_data = np.load("data/tinystories_train.npy", mmap_mode="r")
    val_data = np.load("data/tinystories_valid.npy", mmap_mode="r")
    optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    def lr_schedule(it):
        return get_lr_cosine_schedule(it, args.lr, args.min_lr, args.warmup_iters, args.train_iters)

    save_path = args.save_path or f"data/ablation_{args.variant}.pt"
    save_every = args.save_every if args.save_every is not None else args.train_iters
    logs = train(
        model=model, optimizer=optimizer, batched_data=train_data,
        train_iters=args.train_iters, batch_size=args.batch_size,
        context_length=context_length, device=args.device, lr_scheduler=lr_schedule,
        max_grad_norm=1.0, log_every=args.log_every, val_data=val_data,
        val_every=args.val_every, val_batch_size=16, eval_iters=20,
        save_path=save_path, save_every=save_every,
    )
    print(f"训练完成，最终 train loss {logs[-1]['train_loss']:.4f}")


if __name__ == "__main__":
    main()