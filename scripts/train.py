"""训练脚本：memmap 加载分词数据，配置模型，跑训练循环并定期记录损失。"""

from __future__ import annotations

import argparse

import numpy as np

from cs336_basics.experiments import train
from cs336_basics.models import TransformerLM
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Transformer 语言模型")
    # 数据
    parser.add_argument("--train-data", type=str, required=True, help="训练集 .npy 路径")
    parser.add_argument("--val-data", type=str, default=None, help="验证集 .npy 路径，不传则跳过验证")
    parser.add_argument("--vocab-size", type=int, required=True, help="BPE 词表大小")
    # 模型结构，默认值就是课程 TinyStories 的推荐配置
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    # 优化器与调度
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-iters", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3, help="最大学习率")
    parser.add_argument("--min-lr", type=float, default=1e-4, help="cosine 退火后的最小学习率")
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--cosine-iters", type=int, default=None, help="cosine 周期长度，默认等于 train-iters")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    # 日志与保存
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--save-path", type=str, default="checkpoint.pt", help="checkpoint 保存路径")
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    # memmap 方式加载，只映射进虚拟内存，不整块读进内存
    train_data = np.load(args.train_data, mmap_mode="r")
    val_data = np.load(args.val_data, mmap_mode="r") if args.val_data else None
    data_desc = f"训练数据 {len(train_data)} 个 token"
    if val_data is not None:
        data_desc += f"，验证数据 {len(val_data)} 个 token"
    print(data_desc)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量：{num_params / 1e6:.2f}M")

    optimizer = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)
    cosine_iters = args.cosine_iters if args.cosine_iters is not None else args.train_iters

    def lr_schedule(it: int) -> float:
        return get_lr_cosine_schedule(it, args.lr, args.min_lr, args.warmup_iters, cosine_iters)

    logs = train(
        model=model,
        optimizer=optimizer,
        batched_data=train_data,
        train_iters=args.train_iters,
        batch_size=args.batch_size,
        context_length=args.context_length,
        device=args.device,
        lr_scheduler=lr_schedule,
        max_grad_norm=args.max_grad_norm,
        log_every=args.log_every,
        val_data=val_data,
        val_every=args.val_every,
        val_batch_size=args.val_batch_size,
        eval_iters=args.eval_iters,
        save_path=args.save_path,
        save_every=args.save_every,
    )
    print(f"训练完成，共 {len(logs)} 步，最终 train loss {logs[-1]['train_loss']:.4f}")


if __name__ == "__main__":
    main()