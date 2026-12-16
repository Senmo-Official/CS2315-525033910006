"""数值工具：softmax、交叉熵、梯度裁剪。"""

from __future__ import annotations

from collections.abc import Iterable

import torch


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # 先减最大值防溢出，softmax 对整体平移不变
    x_max = x.max(dim=dim, keepdim=True).values
    e = torch.exp(x - x_max)
    return e / e.sum(dim=dim, keepdim=True)


def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # log-sum-exp 形式，先减最大值保证数值稳定
    x_max = inputs.max(dim=-1, keepdim=True).values
    log_sum_exp = torch.log(torch.exp(inputs - x_max).sum(dim=-1, keepdim=True)) + x_max
    log_probs = inputs - log_sum_exp
    return -log_probs.gather(1, targets.unsqueeze(1)).mean()


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    # 与 torch 的 clip_grad_norm_ 一致：没有梯度的参数直接跳过
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = 0.0
    for g in grads:
        total_norm += g.detach().data.norm(2).item() ** 2
    total_norm = total_norm ** 0.5
    clip_coef = max_l2_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for g in grads:
            g.detach().mul_(clip_coef)