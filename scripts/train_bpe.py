"""训练 BPE 并把 vocab 和 merges 保存成文件。"""

from __future__ import annotations

import argparse
import json

from cs336_basics.bpe import train_bpe


def main() -> None:
    parser = argparse.ArgumentParser(description="在指定语料上训练 BPE 并保存词表")
    parser.add_argument("input_path", type=str, help="用于训练 BPE 的语料文件")
    parser.add_argument("vocab_size", type=int, help="词表大小，包含 special token")
    parser.add_argument("--special-tokens", type=str, default="<|endoftext|>", help="逗号分隔的 special token 列表")
    parser.add_argument("--vocab-out", type=str, default="vocab.json", help="vocab 输出路径")
    parser.add_argument("--merges-out", type=str, default="merges.txt", help="merges 输出路径")
    args = parser.parse_args()

    special_tokens = [t for t in args.special_tokens.split(",") if t]
    print(f"训练 BPE：{args.input_path}，vocab_size={args.vocab_size}，special_tokens={special_tokens}")
    vocab, merges = train_bpe(args.input_path, args.vocab_size, special_tokens)

    vocab_json = {str(token_id): list(token_bytes) for token_id, token_bytes in vocab.items()}
    with open(args.vocab_out, "w", encoding="utf-8") as f:
        json.dump(vocab_json, f, ensure_ascii=False)
    with open(args.merges_out, "w", encoding="utf-8") as f:
        for pair in merges:
            left = " ".join(str(b) for b in pair[0])
            right = " ".join(str(b) for b in pair[1])
            f.write(f"{left}|{right}\n")
    print(f"完成：vocab 大小 {len(vocab)}，merges 数 {len(merges)}")
    print(f"已写入 {args.vocab_out} 和 {args.merges_out}")


if __name__ == "__main__":
    main()