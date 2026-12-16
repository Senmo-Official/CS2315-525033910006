"""从 checkpoint 加载模型，按提示词生成文本。"""

from __future__ import annotations

import argparse

from cs336_basics.experiments import sample
from cs336_basics.models import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.serialization import load_checkpoint
from cs336_basics.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="用训练好的模型生成文本")
    parser.add_argument("--checkpoint", type=str, required=True, help="checkpoint 路径")
    parser.add_argument("--vocab", type=str, required=True, help="vocab.json 路径")
    parser.add_argument("--merges", type=str, required=True, help="merges.txt 路径")
    parser.add_argument("--special-tokens", type=str, default="<|endoftext|>", help="逗号分隔的 special token 列表")
    # 模型结构，必须和训练时一致，默认值是 TinyStories 推荐配置
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    # 生成参数
    parser.add_argument("--prompt", type=str, default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0, help="越低越保守，0 表示贪心解码")
    parser.add_argument("--top-p", type=float, default=0.95, help="1 表示关闭 top-p 过滤")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    special_tokens = [t for t in args.special_tokens.split(",") if t]
    tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens)

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)
    # optimizer 只用来承接 checkpoint 里的状态，学习率随便填
    optimizer = AdamW(model.parameters(), lr=1e-3)
    load_checkpoint(args.checkpoint, model, optimizer)

    generated = sample(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
        context_length=args.context_length,
    )
    print(args.prompt, end="")
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()