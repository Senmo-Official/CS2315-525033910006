# CS336 Assignment 1: Basics

Stanford CS336（Spring 2026）Assignment 1: Basics 的完成版本，包含
byte-level BPE tokenizer、Transformer 语言模型、交叉熵损失与 AdamW 优化器、
训练与序列化流程的实现，以及 TinyStories 上的训练和消融实验。

## 环境

- 项目用 uv 管理依赖，`uv run pytest` 跑测试。
- 本地开发环境为 Windows + WSL2，Python 3.12，PyTorch 2.11.0+cu130，
  NVIDIA RTX 5070 Ti Laptop GPU。
- 全部最终实验在云端 RTX 4090（24GB 显存，PyTorch 2.6.0+cu124）上完成。
- 也支持 Windows 原生 conda 环境，脚本统一从仓库根目录用
  `python -m scripts.<名称>` 启动。

## 新增与修改的文件

### 修改（在 starter 代码中补全实现）

| 文件 | 内容 |
| --- | --- |
| cs336_basics/bpe.py | BPE 训练，pair 到 word 的倒排索引加速 |
| cs336_basics/tokenizer.py | encode/decode，支持 special tokens |
| cs336_basics/models.py | Linear、Embedding、SiLU、SwiGLU、RMSNorm、ScaledDotProductAttention、RoPE、MultiHeadSelfAttention、TransformerBlock、TransformerLM |
| cs336_basics/nn_utils.py | softmax、cross_entropy、梯度裁剪 |
| cs336_basics/optimizer.py | AdamW、cosine 学习率调度 |
| cs336_basics/data.py | 数据加载与 get_batch |
| cs336_basics/serialization.py | 模型与 optimizer 状态的保存和加载 |
| tests/adapters.py | 把测试套件接入上述实现 |

### 新增

| 文件 | 内容 |
| --- | --- |
| scripts/train_bpe.py | 训练 BPE 并保存 vocab.json / merges.txt |
| scripts/tokenize_data.py | 用训练好的 tokenizer 给语料编码成 npy |
| scripts/train.py | TinyStories Transformer LM 训练主脚本 |
| scripts/generate.py | 用 checkpoint 采样生成文本 |
| scripts/tokenizer_experiments.py | tokenizer 实验（bytes/token、吞吐） |
| scripts/lr_tuning.py | 学习率稳定性的 toy 实验 |
| scripts/run_ablation.py | 消融实验（无 RMSNorm、post-norm、无 RoPE、ReLU） |
| scripts/bench_flash_attention.py | FlashAttention 对比实验（正确性 / 速度 / 训练） |
| data/vocab.json | TinyStories 10K BPE 词表，含 `<\|endoftext\|>`（在 5M 子样本上训练） |
| data/merges.txt | 对应的 BPE merge 规则 |
| data/owt_vocab.json | OpenWebText 32K BPE 词表（在 200MB 样本上训练，无 special tokens） |
| data/owt_merges.txt | 对应的 BPE merge 规则 |

## 运行示例

```sh
# BPE 训练
python -m scripts.train_bpe <语料路径> 10000 --vocab-out data/vocab.json --merges-out data/merges.txt

# 数据编码
python -m scripts.tokenize_data data/TinyStoriesV2-GPT4-train.txt data/vocab.json data/merges.txt data/tinystories_train.npy

# 训练
python -m scripts.train --train-data data/tinystories_train.npy --val-data data/tinystories_valid.npy --save-path data/tinystories_local.pt

# 生成
python -m scripts.generate --checkpoint data/tinystories_local.pt --vocab data/vocab.json --merges data/merges.txt
```

## 测试

`uv run pytest` 全部通过（47 passed，1 xpassed 是标记为 xfail 但实际通过的内存用例）。

## 主要结果

- **标准 TinyStories 训练**：batch 32、40000 iters（约 0.6 epoch），最终 train loss 1.4105、
  val loss 1.3486（目标不高于 1.45），RTX 4090 上耗时约 41 分钟，模型参数量 22.70M。
- **学习率扫描**：低资源 4883 iters 在 5e-4 取得最优（train 1.7843 / val 1.7900），
  5e-6 到 5e-2 呈现完整 U 形，梯度裁剪 1.0 下全程无发散。
- **batch size 实验**：16 / 32 / 64 / 128（学习率按 batch 线性缩放）的最终 train loss 为
  2.0083 / 1.7843 / 1.4793 / 1.3626，随 batch 单调改善。
- **消融实验**：val loss（baseline 1.7900）无 RMSNorm 1.7178、post-norm 1.7563、
  无 RoPE 1.8169、ReLU 替代 SwiGLU 1.7831。
- **FlashAttention 对比**：数值一致（最大绝对误差 2.98e-7），seq 128--1024 下注意力
  fwd+bwd 加速 1.62x--3.44x，端到端训练快 22%（231s 对 295s，损失基本持平）。
- **tokenizer**：TinyStories 10K 词表与 OWT 32K 词表同域编码分别为 4.09 / 4.47
  bytes/token（跨域 3.33 / 3.98），单进程编码吞吐约 1 MB/s（本机 Windows
  1.1--1.6 MB/s，云端 vCPU 0.90 MB/s）。
