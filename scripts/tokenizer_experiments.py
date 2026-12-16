"""tokenizer_experiments 实验脚本。

三个实验：
1. 压缩率：10 篇完整文档的 UTF-8 字节数 / token 数
2. 跨语料编码：用 TinyStories 词表编 OWT 文档，观察差异
3. 吞吐量：编码速度 bytes/sec，外推编码 Pile 825GB 的耗时
"""
from __future__ import annotations

import argparse
import statistics
import time

from cs336_basics.tokenizer import Tokenizer


def load_docs(path: str, num_docs: int = 10) -> list[str]:
    # 按 <|endoftext|> 切开取完整文档，过滤空文档
    with open(path, encoding="utf-8") as f:
        text = f.read()
    docs = [d.strip() for d in text.split("<|endoftext|>") if d.strip()]
    return docs[:num_docs]


def compression_ratios(tokenizer: Tokenizer, docs: list[str]) -> list[float]:
    ratios = []
    for doc in docs:
        n_bytes = len(doc.encode("utf-8"))
        n_tokens = len(tokenizer.encode(doc))
        ratios.append(n_bytes / n_tokens)
    return ratios


def report(name: str, ratios: list[float]) -> None:
    mean = statistics.mean(ratios)
    stdev = statistics.stdev(ratios) if len(ratios) > 1 else 0.0
    print(f"  {name}: 平均 {mean:.2f} ± {stdev:.2f} bytes/token")
    for i, r in enumerate(ratios):
        print(f"    文档 {i + 1}: {r:.2f}")


def throughput(tokenizer: Tokenizer, text: str, repeats: int = 3) -> float:
    tokenizer.encode(text[:100000])
    best = float("inf")
    n_bytes = len(text.encode("utf-8"))
    for _ in range(repeats):
        start = time.time()
        tokenizer.encode(text)
        best = min(best, time.time() - start)
    return n_bytes / best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--merges", default="data/merges.txt")
    parser.add_argument("--ts-valid", default="data/TinyStoriesV2-GPT4-valid.txt")
    parser.add_argument("--owt-valid", default=None, help="OWT 样本 valid 文件，给了就跑实验 1b")
    parser.add_argument("--owt-vocab", default=None, help="OWT 32K 词表，给了就跑 OWT 词表的压缩率")
    parser.add_argument("--owt-merges", default=None)
    parser.add_argument("--num-docs", type=int, default=10)
    parser.add_argument("--throughput-mb", type=float, default=5.0, help="吞吐量测试用多少 MB 文本")
    args = parser.parse_args()

    specials = ["<|endoftext|>"]
    ts_tokenizer = Tokenizer.from_files(args.vocab, args.merges, special_tokens=specials)

    print("== 1a. TinyStories 词表编码 TinyStories 文档 ==")
    ts_docs = load_docs(args.ts_valid, args.num_docs)
    report("TinyStories 词表 × TinyStories 文档", compression_ratios(ts_tokenizer, ts_docs))

    if args.owt_valid:
        print("== 1b. TinyStories 词表编码 OWT 文档 ==")
        owt_docs = load_docs(args.owt_valid, args.num_docs)
        report("TinyStories 词表 × OWT 文档", compression_ratios(ts_tokenizer, owt_docs))

    if args.owt_vocab and args.owt_merges:
        print("== OWT 32K 词表的压缩率 ==")
        owt_tokenizer = Tokenizer.from_files(args.owt_vocab, args.owt_merges, special_tokens=specials)
        report("OWT 词表 × TinyStories 文档", compression_ratios(owt_tokenizer, ts_docs))
        report("OWT 词表 × OWT 文档", compression_ratios(owt_tokenizer, owt_docs))

    print("== 1c. 编码吞吐量 ==")
    with open(args.ts_valid, "rb") as f:
        text = f.read(int(args.throughput_mb * 1024 * 1024)).decode("utf-8", errors="replace")
    speed = throughput(ts_tokenizer, text)
    print(f"  吞吐量: {speed / 1e6:.2f} MB/s")
    hours = 825e9 / speed / 3600
    print(f"  Pile(825GB) 单进程编码耗时估算: {hours:.1f} 小时，8 进程约 {hours / 8:.1f} 小时")


if __name__ == "__main__":
    main()