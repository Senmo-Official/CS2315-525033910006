"""FlashAttention 对比实验：正确性、速度、短训练三部分。

用 torch.nn.functional.scaled_dot_product_attention(is_causal=True) 替换手写的
ScaledDotProductAttention，PyTorch 2.6 会在 4090 上自动选择 FlashAttention 内核。
FlashMHSA 与 MultiHeadSelfAttention 结构完全一致（含 RoPE），仅注意力核心不同。
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs336_basics.experiments import train
from cs336_basics.models import MultiHeadSelfAttention, RMSNorm, RoPE, SwiGLU, TransformerLM
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


class FlashMHSA(nn.Module):
    """与 MultiHeadSelfAttention 结构一致（含 RoPE），注意力核心换成 SDPA。"""

    def __init__(self, d_model, num_heads, rope_theta=None, max_seq_len=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.output_proj = nn.Linear(d_model, d_model, bias=False)
        if rope_theta is not None:
            self.rope = RoPE(self.d_k, theta=rope_theta, max_seq_len=max_seq_len)
        else:
            self.rope = None

    def forward(self, x, token_positions=None):
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
        if self.rope is not None:
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
        return self.output_proj(out)


class FlashBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, rope_theta, max_seq_len):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = FlashMHSA(d_model, num_heads, rope_theta=rope_theta, max_seq_len=max_seq_len)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        x = x + self.attn(self.ln1(x), positions)
        x = x + self.ffn(self.ln2(x))
        return x


class FlashLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff):
        super().__init__()
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [FlashBlock(d_model, num_heads, d_ff, 10000.0, context_length) for _ in range(num_layers)]
        )
        self.ln_final = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, indices):
        x = self.token_embeddings(indices)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x))


def bench_speed(module, x, positions, label, iters=10, warmup=3):
    for _ in range(warmup):
        y = module(x, positions)
        y.sum().backward()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        y = module(x, positions)
        y.sum().backward()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    print(f"  {label}: fwd+bwd {ms:.2f} ms")
    return ms


def main():
    parser = argparse.ArgumentParser(description="FlashAttention 对比实验")
    parser.add_argument("--mode", required=True, choices=["correctness", "speed", "train"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--train-iters", type=int, default=4883)
    parser.add_argument("--save-path", type=str, default=None)
    args = parser.parse_args()

    d_model, num_heads, batch = 512, 16, 32

    if args.mode == "correctness":
        print("== 正确性：手写 SDPA vs FlashAttention(SDPA) ==")
        torch.manual_seed(0)
        seq = 256
        positions = torch.arange(seq, device=args.device)
        manual = MultiHeadSelfAttention(d_model, num_heads, rope_theta=10000.0, max_seq_len=seq).to(args.device)
        flash = FlashMHSA(d_model, num_heads, rope_theta=10000.0, max_seq_len=seq).to(args.device)
        flash.load_state_dict(manual.state_dict())
        x = torch.randn(batch, seq, d_model, device=args.device)
        with torch.no_grad():
            y1 = manual(x, positions)
            y2 = flash(x, positions)
        diff = (y1 - y2).abs().max().item()
        rel = diff / y1.abs().max().item()
        print(f"  最大绝对误差 {diff:.3e}，相对误差 {rel:.3e}")

    if args.mode == "speed":
        print("== 速度：手写 SDPA vs FlashAttention，batch=32, d_model=512, heads=16 ==")
        for seq in [128, 256, 512, 1024]:
            print(f"seq={seq}:")
            torch.manual_seed(0)
            positions = torch.arange(seq, device=args.device)
            manual = MultiHeadSelfAttention(d_model, num_heads, rope_theta=10000.0, max_seq_len=seq).to(args.device)
            flash = FlashMHSA(d_model, num_heads, rope_theta=10000.0, max_seq_len=seq).to(args.device)
            x = torch.randn(batch, seq, d_model, device=args.device)
            bench_speed(manual, x, positions, "手写")
            bench_speed(flash, x, positions, "Flash")
            torch.cuda.empty_cache()

    if args.mode == "train":
        print("== 短训练对比：baseline vs FlashAttention，40M token 配置 ==")
        vocab_size, context_length, d_ff = 10000, 256, 1344
        train_data = np.load("data/tinystories_train.npy", mmap_mode="r")
        val_data = np.load("data/tinystories_valid.npy", mmap_mode="r")
        models = [
            ("baseline", TransformerLM(vocab_size, context_length, d_model, 4, num_heads, d_ff, rope_theta=10000.0)),
            ("flash", FlashLM(vocab_size, context_length, d_model, 4, num_heads, d_ff)),
        ]
        for name, model in models:
            model = model.to(args.device)
            n_params = sum(p.numel() for p in model.parameters()) / 1e6
            optimizer = AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

            def lr_schedule(it):
                return get_lr_cosine_schedule(it, 5e-4, 5e-5, 100, args.train_iters)

            save_path = args.save_path or f"data/flash_{name}.pt"
            t0 = time.time()
            logs = train(
                model=model, optimizer=optimizer, batched_data=train_data,
                train_iters=args.train_iters, batch_size=32,
                context_length=context_length, device=args.device, lr_scheduler=lr_schedule,
                max_grad_norm=1.0, log_every=500, val_data=val_data,
                val_every=1000, val_batch_size=16, eval_iters=20,
                save_path=save_path, save_every=args.train_iters,
            )
            dt = time.time() - t0
            last_val = next((l["val_loss"] for l in reversed(logs) if l.get("val_loss") is not None), float("nan"))
            print(
                f"{name}: 参数 {n_params:.2f}M, 最终 train {logs[-1]['train_loss']:.4f} "
                f"val {last_val:.4f}, 耗时 {dt:.0f}s, "
                f"吞吐 {args.train_iters * 32 * context_length / dt:.0f} tok/s"
            )


if __name__ == "__main__":
    main()
