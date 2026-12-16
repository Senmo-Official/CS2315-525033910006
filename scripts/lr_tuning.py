"""learning_rate_tuning 实验：SGD 在玩具 loss 上不同学习率的行为。"""
import torch


def run(lr: float, iters: int = 10) -> list[float]:
    weights = torch.randn(1000, requires_grad=True)
    losses = []
    for _ in range(iters):
        loss = (weights ** 2).mean()
        losses.append(loss.item())
        loss.backward()
        with torch.no_grad():
            weights -= lr * weights.grad
        weights.grad = None
    return losses


for lr in [1e0, 1e1, 1e2, 1e3]:
    losses = run(lr)
    print(f"lr={lr:>4.0e}: ", " ".join(f"{l:.1e}" for l in losses))