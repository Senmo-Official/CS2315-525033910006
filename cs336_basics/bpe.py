from __future__ import annotations

import os
from collections.abc import Sequence

import regex as re

# 课程 PDF 2.4 的 GPT-2 风格正则表达式。
# 必须用第三方 regex 包：标准库 re 不支持 Unicode 字符类，例如“任意语言的字母”。
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def build_initial_vocab() -> dict[int, bytes]:
    # 初始词表共 256 项：键是 0~255 的整数，值是只含一个字节的 bytes 对象。
    # 注意要写 bytes([i])，如果写 bytes(i) 得到的是 i 个零字节。
    return {i: bytes([i]) for i in range(256)}


def pretokenize(text: str) -> list[str]:
    # 用 finditer 逐段取出匹配，不先拼接成一个大字符串。
    return [match.group() for match in re.finditer(PAT, text)]


def pretokenize_to_byte_tuples(text: str) -> list[tuple[bytes, ...]]:
    # 每个 pre-token 先编码为 UTF-8 bytes，再拆成单字节组成的 tuple。
    # tuple 可哈希，之后可以当作字典的键来统计频次。
    return [tuple(bytes([b]) for b in token.encode("utf-8")) for token in pretokenize(text)]


def split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    # special token 是硬边界：先按它们把文本切开，各段独立预分词，不能跨边界合并。
    if not special_tokens:
        return [text]
    delimiter = "|".join(re.escape(token) for token in special_tokens)
    return [segment for segment in re.split(delimiter, text) if segment != ""]


def count_adjacent_pairs(pretokens: Sequence[Sequence[bytes]]) -> dict[tuple[bytes, bytes], int]:
    # 统计所有 pre-token 里相邻二元组的频次。pair 用 tuple 才能当字典键。
    counts: dict[tuple[bytes, bytes], int] = {}
    for token in pretokens:
        for i in range(len(token) - 1):
            pair = (token[i], token[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
    return counts


def build_pair_locations(pretokens: Sequence[Sequence[bytes]]) -> dict[tuple[bytes, bytes], set[int]]:
    # 倒排索引：每个 pair 记录它出现在哪些词的下标里。
    # 之后每次合并只需要碰这些词，不用再扫整个语料。
    locations: dict[tuple[bytes, bytes], set[int]] = {}
    for idx, token in enumerate(pretokens):
        for i in range(len(token) - 1):
            pair = (token[i], token[i + 1])
            locations.setdefault(pair, set()).add(idx)
    return locations


def find_best_pair(counts: dict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    # key 是 (频次, pair)：先比频次，同频时 bytes 按字典序比较，取更大的 pair。
    return max(counts, key=lambda pair: (counts[pair], pair))


def merge_pair(pretokens: list[tuple[bytes, ...]], pair: tuple[bytes, bytes]) -> list[tuple[bytes, ...]]:
    # 朴素版：把每个 pre-token 里相邻的 (pair[0], pair[1]) 全部替换成一个新 token。
    # 训练流程已经用不上它了，但玩具演示时还会用。
    merged = pair[0] + pair[1]
    result: list[tuple[bytes, ...]] = []
    for token in pretokens:
        new_token: list[bytes] = []
        i = 0
        while i < len(token):
            if i + 1 < len(token) and token[i] == pair[0] and token[i + 1] == pair[1]:
                new_token.append(merged)
                i += 2
            else:
                new_token.append(token[i])
                i += 1
        result.append(tuple(new_token))
    return result


def merge_pair_with_counts(
    pretokens: list[list[bytes]],
    counts: dict[tuple[bytes, bytes], int],
    locations: dict[tuple[bytes, bytes], set[int]],
    pair: tuple[bytes, bytes],
) -> None:
    # 增量版：只有包含 pair 的词需要重写，其余的词一动不动。
    # 每个受影响的词先把自己的 pair 计数全部扣掉，合并完再全部加回去，
    # 这样 counts 和 locations 始终保持一致。
    a, b = pair
    merged = a + b
    for idx in list(locations.get(pair, ())):
        token = pretokens[idx]
        # 扣掉旧词贡献的所有 pair 计数
        for i in range(len(token) - 1):
            old_pair = (token[i], token[i + 1])
            counts[old_pair] -= 1
            if counts[old_pair] == 0:
                del counts[old_pair]
            locations[old_pair].discard(idx)
        # 从左到右贪心合并所有非重叠的 (a, b)
        new_token: list[bytes] = []
        i = 0
        while i < len(token):
            if i + 1 < len(token) and token[i] == a and token[i + 1] == b:
                new_token.append(merged)
                i += 2
            else:
                new_token.append(token[i])
                i += 1
        pretokens[idx] = new_token
        # 把新词贡献的 pair 计数加回去
        for i in range(len(new_token) - 1):
            new_pair = (new_token[i], new_token[i + 1])
            counts[new_pair] = counts.get(new_pair, 0) + 1
            locations.setdefault(new_pair, set()).add(idx)
    # (a, b) 在所有包含它的词里都被合并掉了，倒排索引里不再需要它
    if pair in locations:
        del locations[pair]


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    with open(input_path, encoding="utf-8") as f:
        text = f.read()

    vocab = build_initial_vocab()

    # special token 进词表，ID 接在 256 之后，不参与 merge 统计
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")

    # 先按 special token 切开，每段独立预分词。这里存成 list，方便就地 merge。
    pretokens: list[list[bytes]] = []
    for segment in split_on_special_tokens(text, special_tokens):
        for match in re.finditer(PAT, segment):
            pretokens.append([bytes([b]) for b in match.group().encode("utf-8")])

    # counts 是长期账本，locations 是倒排索引，两者都只建一次，之后全靠增量更新
    counts = count_adjacent_pairs(pretokens)
    locations = build_pair_locations(pretokens)
    merges: list[tuple[bytes, bytes]] = []
    while len(vocab) < vocab_size:
        if not counts:
            # 所有 pre-token 都只剩一个 token，没有 pair 可合并，提前停止
            break
        pair = find_best_pair(counts)
        merges.append(pair)
        vocab[len(vocab)] = pair[0] + pair[1]
        merge_pair_with_counts(pretokens, counts, locations, pair)

    return vocab, merges