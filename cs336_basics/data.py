"""语言建模数据的批处理。"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 随机采样起点，起点不能超过 len(dataset) - context_length
    num_starts = len(dataset) - context_length
    starts = torch.randint(0, num_starts, (batch_size,), dtype=torch.int64)
    xs = []
    ys = []
    for start in starts.tolist():
        xs.append(torch.tensor(dataset[start : start + context_length], dtype=torch.int64))
        ys.append(torch.tensor(dataset[start + 1 : start + 1 + context_length], dtype=torch.int64))
    return torch.stack(xs).to(device), torch.stack(ys).to(device)