"""用训练好的 BPE 把语料文件分词，多进程并行，保存成 numpy 数组。"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cs336_basics.tokenizer import Tokenizer


def chunk_offsets(path: str, num_chunks: int) -> list[tuple[int, int]]:
    # 把文件按字节数大致等分，每块边界对齐到下一行开头，避免从半行切
    size = os.path.getsize(path)
    chunk_size = size // num_chunks
    offsets = [0]
    with open(path, "rb") as f:
        for _ in range(num_chunks - 1):
            f.seek(min(offsets[-1] + chunk_size, size))
            f.readline()
            offsets.append(f.tell())
    offsets.append(size)
    return list(zip(offsets[:-1], offsets[1:]))


def encode_chunk(task: tuple) -> np.ndarray:
    path, start, end, vocab_path, merges_path, special_tokens = task
    tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start).decode("utf-8", errors="replace")
    return np.array(tokenizer.encode(data), dtype=np.uint16)


def main() -> None:
    parser = argparse.ArgumentParser(description="把语料文件分词成 token id 数组")
    parser.add_argument("input_path", type=str, help="待分词的语料文件")
    parser.add_argument("vocab_path", type=str, help="vocab.json 路径")
    parser.add_argument("merges_path", type=str, help="merges.txt 路径")
    parser.add_argument("output_path", type=str, help="输出 .npy 路径")
    parser.add_argument("--special-tokens", type=str, default="<|endoftext|>", help="逗号分隔的 special token 列表")
    parser.add_argument("--num-workers", type=int, default=8, help="进程数，设为 CPU 核数")
    args = parser.parse_args()

    special_tokens = [t for t in args.special_tokens.split(",") if t]
    chunks = chunk_offsets(args.input_path, args.num_workers * 4)
    print(f"分词中：{args.input_path}，{len(chunks)} 块，{args.num_workers} 个进程")
    tasks = [
        (args.input_path, start, end, args.vocab_path, args.merges_path, special_tokens)
        for start, end in chunks
    ]
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        results = list(pool.map(encode_chunk, tasks))
    ids = np.concatenate(results)
    np.save(args.output_path, ids)
    print(f"完成：{len(ids)} 个 token，已写入 {args.output_path}")


if __name__ == "__main__":
    main()