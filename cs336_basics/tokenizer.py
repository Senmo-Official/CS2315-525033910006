"""Byte-level BPE 分词器，第六版：加 from_files 类方法。"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator

import regex as re

from cs336_basics.bpe import PAT


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        # 编号到字节串的对照表
        self.vocab = vocab
        # 合并规则，按创建顺序排列
        self.merges = merges
        # 用户指定的 special token，编码时会原样保留
        self.special_tokens = special_tokens if special_tokens is not None else []
        # 反向表，字节串到编号，编码时查编号用
        self.byte_to_id = {token_bytes: token_id for token_id, token_bytes in vocab.items()}
        # 每条合并规则的编号，创建越早编号越小
        self.merge_rank = {pair: rank for rank, pair in enumerate(merges)}

    @classmethod
    def from_files(
        cls,
        vocab_path: str | os.PathLike,
        merges_path: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        # vocab.json 的格式是 {"0": [104, 101], ...}，值是字节的整数列表
        with open(vocab_path, encoding="utf-8") as f:
            vocab_json = json.load(f)
        vocab = {int(token_id): bytes(token_bytes) for token_id, token_bytes in vocab_json.items()}
        # merges.txt 每行是一对 token，用 "|" 分隔；每个 token 是空格分隔的字节整数。
        # 例如 "32 116|104 101" 表示合并 (b" t", b"he")。
        # 必须用显式分隔符：只按空格拆会把多字节 token 的合并行拆散成单字节。
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_path, encoding="utf-8") as f:
            for line in f:
                left, right = line.rstrip().split("|")
                merges.append((
                    bytes(int(b) for b in left.split()),
                    bytes(int(b) for b in right.split()),
                ))
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        # 没有 special token 时直接走普通编码，省一次正则切分
        if not self.special_tokens:
            return self._encode_plain(text)
        # 按长度从长到短排，防止重叠的 special token 被短的先抢
        delimiter = "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True))
        # 加括号变成捕获组，这样 re.split 会把分隔符本身也留在结果里
        pattern = "(" + delimiter + ")"
        ids: list[int] = []
        for piece in re.split(pattern, text):
            if piece in self.special_tokens:
                # 这段是 special token，直接查编号
                ids.append(self.byte_to_id[piece.encode("utf-8")])
            elif piece:
                # 这段是普通文本，照旧编码
                ids.extend(self._encode_plain(piece))
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in re.finditer(PAT, text):
            # 切块，编码成字节，拆成单字节列表
            tokens = [bytes([b]) for b in match.group().encode("utf-8")]
            # 反复挑编号最小的 pair 合并，直到没有可合并的 pair
            while len(tokens) >= 2:
                infinity = len(self.merges)
                best_rank = infinity
                best_index = -1
                for i in range(len(tokens) - 1):
                    rank = self.merge_rank.get((tokens[i], tokens[i + 1]), infinity)
                    if rank < best_rank:
                        best_rank = rank
                        best_index = i
                if best_index == -1:
                    break
                merged = tokens[best_index] + tokens[best_index + 1]
                tokens[best_index : best_index + 2] = [merged]
            # 每个 token 查反向表拿编号
            ids.extend(self.byte_to_id[token] for token in tokens)
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        # 一块一块编码，编完就丢，不把整个文件攒进内存
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        # 每个编号查词表得到字节串，拼在一起，再按 UTF-8 还原成文字
        pieces = [self.vocab[token_id] for token_id in ids]
        return b"".join(pieces).decode("utf-8", errors="replace")