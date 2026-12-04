# 推理基础与性能指标

一次推理分两段：先把整段 Prompt 一次读进模型（Prefill），再一个 Token 一个 Token 地往外生成（Decode）。两段的耗时差得很远。

> **例子**（H100 SXM、8B BF16）：一个 2000 Token 的 Prompt，Prefill 一次前向算完，约 2000 × 16 GFLOP ÷ 989 TFLOP/s ≈ 32 ms。之后每生成 1 个 Token 都要再跑一次前向，每次至少 4.8 ms，生成 500 个 Token 约 500 × 4.8 ms = 2.4 s。用户等第一个字的时间主要花在前者，等完整回答的时间主要花在后者。

16 GFLOP 是每个 Token 的计算量（8B 参数 × 每个参数 2 FLOP）；4.8 ms 是把 16 GB 权重从显存读一遍的时间（16 GB ÷ 3.35 TB/s），Decode 每一步都要读这一遍，推导见[第 4 章](04-continuous-batching.md#为什么多一个请求几乎不变慢decode-的步长下限)。本章先说清这两段各做什么、各用什么指标衡量，再看 Decode 的瓶颈在哪。

## Prefill、Decode 与 KV Cache

Prefill 并行处理输入 Prompt，是 TTFT（Time to First Token，首 Token 延迟）的主要组成部分；Decode 逐 Token 生成输出，通常用 TPOT（Time per Output Token，平均每个后续输出 Token 的耗时）衡量。

KV Cache 的生命周期：

- **分配**：请求进入后，引擎按需为 KV Cache 分配显存；具体粒度取决于缓存管理方式。
- **填充**：Prefill 阶段一次性把整段 Prompt 的 K、V 算出来写进缓存；Decode 每步再追加 1 个 Token 的 K、V。
- **使用**：每一步 Decode 都要读取全部历史 KV 来算 Attention。
- **释放**：请求生成结束（生成了 EOS，即 End of Sequence 结束符，或达到长度上限），显存归还

如果不保存 KV，每生成一个 Token，都要重新计算已有上下文的 K、V；KV Cache 用显存换掉了这部分重复计算。

在标准全注意力、各层 KV 形状相同且不计块元数据等开销时，缓存容量约为：

$$
\boxed{ M_{\text{KV}}=2\times B\times L\times S\times H_{kv}\times D\times P }
$$

其中：

| 参数       | 含义                             | 示例           |
| ---------- | -------------------------------- | -------------- |
| \(2\)      | K 和 V 两份缓存                  | 2              |
| \(B\)      | Batch Size（同时缓存的序列数）   | 1              |
| \(L\)      | Transformer 层数                 | 32             |
| \(S\)      | Sequence Length（缓存 Token 数） | 4096           |
| \(H_{kv}\) | KV Heads 数量                    | 8              |
| \(D\)      | Head Dimension                   | 128            |
| \(P\)      | 每个元素的字节数                 | BF16 = 2 Bytes |

注意：这里使用的是 KV Heads，而不是 Query Heads。

**算一笔账**：以上表的配置（接近 Llama-3-8B：32 层、8 个 KV 头、head_dim 128、BF16）为例，每个 Token 的 KV 占用为

$$
2\times32\times8\times128\times2\ \text{Bytes}=128\ \text{KiB}
$$

一条 4096 Token 的序列就要 512 MiB。如果要同时服务 64 条这样的序列，KV Cache 需要 32 GiB，比 16 GB 的 BF16 权重还大。**KV Cache 能放多少，基本决定了能同时服务多少请求**，后面几章的显存管理都围绕它展开。

## Prefill 里 Token 之间的依赖

**每个 Token 依赖它前面的所有 Token，不依赖后面的。** 所以可以按从前到后的顺序分开算，但不能脱离前面的 KV 单独算。

同一层里，不同 Token 的 Q 互相独立，可以并行算。但只有 Q 不够：前面 Token 的 K、V 要靠它们自己逐层算完 Attention 才能得到。

- **只有 Attention 会把 Token 连起来。** QKV 投影、MLP、LayerNorm 都是每个 Token 各算各的。
- **Attention 只往前看。** $\text{out}_i = \text{softmax}(q_i K_{\le i}^\top)\, V_{\le i}$，$q_i$ 只和位置 $\le i$ 的 K、V 做运算，跟别的 Q 无关。
- **层与层之间有依赖。** Token $i$ 在第 $l+1$ 层的输入已经混进了 Token $1 \dots i$ 在第 $l$ 层的信息，它在第 $l+1$ 层的 K、V 由此算出。所以算第 $l+1$ 层之前，前面所有 Token 的第 $l$ 层必须先算完。

$$
h_i^{(l+1)} = \mathrm{MLP}\Big(\sum_{j \le i} a_{ij}\, V_j^{(l)}\Big), \qquad V_j^{(l)} = W_V\, h_j^{(l)}
$$

**为什么必须看前面**：Attention 是 Transformer 里唯一能让信息在 Token 之间流动的地方。下一个 Token 是在最后一个位置上预测的，这个位置必须看到整段 Prompt。

> **例子**：「我吃了一个苹果」和「我买了一台苹果」，不看前文就分不出「苹果」是水果还是手机。

**可以分开算，只要顺序对**：算 Token $i$ 时，只要前面 Token 每一层的 KV 已经在 Cache 里就行。Decode 一个一个算，[Chunked Prefill](06-chunked-prefill.md) 一块一块算，结果都和一次性算完一样。

**一起算是为了快**：一次前向里权重只读一遍，Token 越多，读权重的开销被摊得越薄。Decode 没法这么做，因为下一个 Token 要等上一个采样出来才知道是什么。

> **例子**（H100 SXM、8B BF16，推导见[第 4 章](04-continuous-batching.md#为什么多一个请求几乎不变慢decode-的步长下限)）：2000 个 Token 一个一个算，约 2000 × 4.8 ms ≈ 9.6 s；一次算完，权重只读一次，约 32 ms，相差约 300 倍。

## Causal Mask

**一次算的 Q 多于一个，就要加 Causal Mask；只有一个 Q，就不用加。** 推理时的 Mask 必须和训练时完全一致。

| 场景 | 一次算几个 Q | 要不要 Causal Mask |
| --- | --- | --- |
| 训练 | 整段 | 要：防止位置 $i$ 看到它要预测的 $i+1$ |
| 推理 Prefill | 整段 Prompt | 要 |
| Chunked Prefill | 一块 | 要：块内 causal，块前面的 Cache 全部可见 |
| Decode | 1 个 | 不用，只需按长度截断 |
| [投机解码](08-speculative-decoding.md)验证 | $k$ 个 | 要：链式 Draft 用 causal，树形 Draft 用 Tree Mask |

**推理时 Prefill 为什么还要 Mask**：

- **分布要一致**：训练时每个位置在每一层都只见过前文。拿掉 Mask，前面 Token 的表示就变成模型从没见过的东西，偏差逐层叠加；最后一个 Token 从第 2 层开始读到的 V 也会被带歪。
- **Cache 要一致**：Prefill 写进 Cache 的 KV，必须和逐个生成时算出的完全一样，后面的 Decode 才能接着用。

**Decode 为什么不用**：唯一的 Q 就是最后一个位置，Cache 里没有任何「未来」Token，Mask 全为 true，加了等于没加。Decode 需要的是**长度限制**。一个 Batch 里各请求的上下文长度不同，Attention 的 Kernel（在 GPU 上执行的一个函数）给每个请求传一个 `seq_len`，读到这个长度就停，不会读到补齐用的 Padding 或别的请求的 KV。PagedAttention（第 3 章）和支持变长输入的 varlen FlashAttention 都是这样做的。

**实现上**：Mask 一般不会真的构造成矩阵，而是 Kernel 里一个 `j <= i` 的判断。FlashAttention 把 $QK^\top$ 切成小块（Tile）逐块计算，完全落在对角线上方的块直接跳过；对角线上方正好是一半，所以省下约一半计算。

**KV Cache 之所以成立，靠的就是 Causal Mask。** 前面的 Token 不依赖后面的，所以它的 KV 一算出来就固定了，可以缓存，也可以分块算。

> **例子**：BERT 这类双向模型每多一个 Token，前面所有 Token 的 KV 都会变，只能整段重算。Mask 的形状由模型的训练方式决定：BERT、T5 的 Encoder，以及部分 Prefix-LM 的 Prompt 部分，都是双向的。

## GQA 与 KV 头数

上面公式里用的是 KV 头数 $H_{kv}$，而不是 Query 头数，因为很多模型让几个 Query 头共用一组 K、V：

| 结构 | 全称 | 头数关系 |
| --- | --- | --- |
| MHA | Multi-Head Attention | 每个 Query 头有自己的 K、V：$H_q = H_{kv}$ |
| GQA | Grouped-Query Attention | 每 $G$ 个 Query 头共用一组 K、V：$H_q = G \times H_{kv}$ |
| MQA | Multi-Query Attention | 所有 Query 头共用一组 K、V：$H_{kv} = 1$ |

KV Cache 大小与 KV 头数成正比。Llama-3-8B 有 32 个 Query 头、8 个 KV 头（$G = 4$），每 Token 的 KV 是 128 KiB；如果是 32 个 KV 头的 MHA，就是 512 KiB。KV 头数是训练时定下的模型结构，推理侧改不了。

## 性能指标

### 延迟

| 指标 | 含义 |
| --- | --- |
| TTFT | 从提交请求到收到首个输出 Token 的时间，包含排队、预处理与 Prefill 等开销。 |
| TPOT | 首 Token 之后，平均每个输出 Token 的耗时。 |
| E2E latency | 从提交请求到收到完整响应的时间。 |

输出长度为 `N ≥ 1` 时，若 TPOT 取后续 Token 间隔的平均值，则 `E2E latency = TTFT + (N - 1) × TPOT`。短输出通常更受 TTFT 影响，长输出则更受 TPOT 影响。

所以输入、输出长度的分布决定了该先优化 TTFT 还是 TPOT。

### 吞吐

| 指标              | 含义                        | 适用视角               |
| :---------------- | :-------------------------- | :--------------------- |
| Token/s（系统）   | 全系统每秒生成的总 Token 数 | 衡量集群整体产能与成本 |
| Token/s（单用户） | 单个用户感受到的出字速度    | 约等于 1/TPOT          |
| RPS（Requests/s） | 每秒成功完成的请求数        | 衡量并发承载能力       |

系统吞吐会随并发上升而增长，直到 GPU 资源饱和后趋于平稳甚至回落。

**吞吐和延迟通常是一对矛盾**：把更多请求塞进一个 Batch 能提高系统吞吐，但每个请求的排队和计算时间变长，单用户延迟变差。

### 尾延迟与 Goodput

平均延迟会掩盖少数很慢的请求：100 个请求里 99 个 1 s、1 个 30 s，平均是 1.29 s，但那个用户等了 30 s。所以生产环境更看**尾延迟**：

- **P95 / P99**：95% / 99% 的请求比它快。用户投诉往往来自这部分慢请求。

**Goodput（有效吞吐）** 只统计满足 SLO（Service Level Objective，服务对延迟的承诺，例如 TTFT < 1 s 且 TPOT < 50 ms）的那部分请求的吞吐。一个系统 RPS 很高但大部分请求都超时，Goodput 就很低。

## Decode 的性能瓶颈

小 Batch 的 Decode 受显存带宽限制。以 BF16 线性层为例，单 Token 对每个权重做一次乘加（2 FLOP），读取一个 2 字节权重，忽略激活和 KV 的读写时，算术强度（每读 1 Byte 做多少 FLOP）约为 **1 FLOP/Byte**。H100 要做到约 295 FLOP/Byte 才能把算力用满（989 ÷ 3.35，见 [Roofline](../performance/roofline.md#屋顶与屋脊点)），所以单 Token 的 Decode 只用上了不到 1% 的算力。

将 $B$ 个请求组成 Batch 后，线性层计算是 `[B, D] × [D, D]`，读一次权重做 $B$ 份计算，算术强度约为 $B$ FLOP/Byte。每个请求还要读自己的 KV，这部分不能共享，所以长上下文时 $B$ 带来的收益会打折扣（第 4 章有具体算例）。

1. **Batching**：同一次前向让多个 Decode Token 分摊权重读取，通常提高系统吞吐；Batch 过大也会拉长单步耗时及排队时间。
2. **Weight-only [量化](../quantization/basics.md)**：仅比较原始权重，INT4 的位宽是 FP16 的 **1/4**。实际节省和加速还受量化元数据、反量化、KV 访问与 Kernel 实现影响。

| 环节        | 做什么                                                  | 计算特性           | 潜在瓶颈                    |
| :---------- | :------------------------------------------------------ | :----------------- | :-------------------------- |
| Tokenize    | 把输入文本切成 Token ID 序列                            | CPU 任务           | 长文本或高并发时 CPU 成瓶颈 |
| Prefill     | 并行处理全部 Prompt Token，产出首 Token 与初始 KV Cache | GPU，Compute Bound | Prompt 很长时拉高 TTFT      |
| Decode Loop | 逐 Token 生成，每步读全量 KV、追加新 KV                 | GPU，Memory Bound  | 显存带宽，决定 TPOT         |
| Sampling    | 从输出分布按 Temperature/Top-p 等采样下一个 Token       | GPU，轻量          | 复杂采样或约束解码略增开销  |
| Detokenize  | 把 Token ID 拼回可读文本，流式返回                      | CPU 任务           | 与主循环争抢 CPU            |

Tokenize / Detokenize 跑在 CPU 上。GPU 一步只要几毫秒时，CPU 上的这些环节可能跟不上，vLLM V1、SGLang 因此用多进程让它们和 GPU 循环并行，详见[第 10 章](10-cpu-overhead.md)。

## KV Cache 的碎片化

早期系统给每个请求按最大长度预留一段连续显存，会造成两类浪费：

- **内部碎片**：请求实际只生成了 100 个 Token，却按 2048 预留，95% 的预留空间空着。按每 Token 128 KiB 算，2048 个 Token 是 256 MiB，其中约 243 MiB 没用上。
- **外部碎片**：不同请求的预留区之间留下的空隙大小不一，凑不成一整块可用空间。

本章第一节算过，KV Cache 能放多少决定了能同时服务多少请求，被碎片浪费掉的显存就是少服务的请求。vLLM 的 [PagedAttention](03-paged-attention.md) 用操作系统式的分页管理代替连续大块来解决这个问题，第 3 章先算一张卡的显存账本，再讲分页。第 2 章先把 vLLM 跑起来。
