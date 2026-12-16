"""实验工具：训练循环和文本采样。"""

from __future__ import annotations

import time

import torch

from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy, gradient_clipping, softmax
from cs336_basics.serialization import save_checkpoint


def evaluate(
    model: torch.nn.Module,
    val_data,
    batch_size: int,
    context_length: int,
    device: str,
    eval_iters: int,
) -> float:
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for _ in range(eval_iters):
            x, y = get_batch(val_data, batch_size, context_length, device)
            logits = model(x)
            loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            total += loss.item()
    model.train()
    return total / eval_iters


def train(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batched_data,
    train_iters: int,
    batch_size: int,
    context_length: int,
    device: str,
    lr_scheduler=None,
    max_grad_norm: float | None = None,
    log_every: int = 1,
    val_data=None,
    val_every: int | None = None,
    val_batch_size: int | None = None,
    eval_iters: int = 20,
    save_path: str | None = None,
    save_every: int | None = None,
) -> list[dict]:
    logs = []
    start_time = time.time()
    model.train()
    for it in range(train_iters):
        if lr_scheduler is not None:
            lr = lr_scheduler(it)
            for group in optimizer.param_groups:
                group["lr"] = lr
        x, y = get_batch(batched_data, batch_size, context_length, device)
        optimizer.zero_grad()
        logits = model(x)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        if max_grad_norm is not None:
            gradient_clipping(model.parameters(), max_grad_norm)
        optimizer.step()

        log = {"iteration": it + 1, "train_loss": loss.item(), "time_sec": time.time() - start_time}
        if val_data is not None and val_every is not None and (it + 1) % val_every == 0:
            log["val_loss"] = evaluate(
                model, val_data, val_batch_size or batch_size, context_length, device, eval_iters
            )
        if (it + 1) % log_every == 0:
            parts = [f"iter {it + 1}/{train_iters}", f"train loss {loss.item():.4f}"]
            if "val_loss" in log:
                parts.append(f"val loss {log['val_loss']:.4f}")
            parts.append(f"time {log['time_sec']:.1f}s")
            print(" | ".join(parts))
        logs.append(log)
        if save_path is not None and save_every is not None and (it + 1) % save_every == 0:
            save_checkpoint(model, optimizer, it + 1, save_path)
            print(f"已保存 checkpoint 到 {save_path}")
    return logs


def sample(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    device: str,
    context_length: int,
) -> list[int]:
    # 返回新生成的 token id 列表，不包含 prompt 本身
    ids = tokenizer.encode(prompt)
    endoftext_id = None
    if "<|endoftext|>" in tokenizer.special_tokens:
        endoftext_id = tokenizer.byte_to_id[b"<|endoftext|>"]
    generated: list[int] = []
    model.eval()
    with torch.inference_mode():
        for _ in range(max_tokens):
            # 只喂最近 context_length 个 token，训练和生成窗口一致
            x = torch.tensor([ids[-context_length:]], dtype=torch.int64, device=device)
            logits = model(x)[0, -1]
            if temperature <= 0:
                # temperature 为 0 就是贪心解码，直接取概率最大的
                next_id = int(logits.argmax().item())
            else:
                probs = softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    # top-p：按概率从大到小累积，只保留累积和首次超过 p 的那一批
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    cutoff = cumulative > top_p
                    cutoff[0] = False
                    sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum()
                    next_id = int(sorted_indices[torch.multinomial(sorted_probs, 1)].item())
                else:
                    next_id = int(torch.multinomial(probs, 1).item())
            if endoftext_id is not None and next_id == endoftext_id:
                break
            ids.append(next_id)
            generated.append(next_id)
    return generated