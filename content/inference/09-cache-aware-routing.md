# KV Cache 管理与 Cache-aware Routing

[Prefix Cache 与 RadixAttention](05-prefix-cache.md) 解决的是**单个 Worker 内**的前缀复用。上了多卡、多 Worker 的集群之后，又多出两个问题：

1. 单卡显存放不下那么多可复用的 KV，怎么办？（容量问题）
2. 请求被分到了没有它前缀 KV 的 Worker 上，缓存再多也命中不了。（路由问题）

本章把这两件事串起来：先看 KV 显存成本和命中率怎么衡量，再看 KV Pool 和分层缓存，最后讲集群层面的 Cache-aware Routing。

!!! abstract "本章的四件事"
    | 技术 | 解决什么 |
    | --- | --- |
    | KV 量化（FP8 / FP4） | 每个 Token 的 KV 太贵 |
    | RadixAttention / APC | 单 Worker 内的前缀复用 |
    | HiCache 等分层缓存 | GPU KV Pool 容量不够 |
    | Cache-aware Routing | 多 Worker 之间的缓存局部性 |

## KV 的显存成本

单个 Token 的 KV 占用（推导见 [推理基础](01-basics.md#prefilldecode-与-kv-cache)）：

$$
M_{\text{Token}} = 2 \times L \times H_{kv} \times D_{\text{head}} \times P
$$

其中 $L$ 为层数，$H_{kv}$ 为 KV 头数，$D_{\text{head}}$ 为头维度，$P$ 为每个元素的字节数，2 对应 K 和 V。

KV 精度和权重精度**相互独立**：权重是 BF16 的模型，KV 也可以存成 FP8。

| KV 精度 | 字节数 $P$ | 相对 BF16 的显存 | 备注 |
| --- | --- | --- | --- |
| BF16 / FP16 | 2 | 100% | 默认 |
| FP8 | 1 | 50% | 需要 scale，精度损失通常较小 |
| FP4 | 0.5 | 25% | 量化 / 反量化开销更明显，需要按模型评估精度 |

> **例子**（H100、8B）：KV 存成 FP8，每 Token 从 128 KiB 降到 64 KiB，同样 55 GB 的 KV Pool（[第 3 章](03-paged-attention.md#显存账本)）能放的 Token 从约 42 万变成约 84 万：能同时跑更多请求，也能留住更多可复用的前缀。

## 命中率怎么算

先区分两个口径：

- **Request Hit Rate**：至少命中了一部分缓存的请求占比。
- **Token Hit Rate**：输入 Token 中可以直接复用 KV 的比例，更能反映实际省下的 Prefill 计算。

$$
\text{HitRate}_{\text{tokens}} = \frac{\text{Cached Input Tokens}}{\text{Total Input Tokens}}
$$

!!! warning "命中是 Token 级的连续前缀匹配"
    不是语义相似度匹配。两段 Prompt 意思一样、只差一个空格，从差异处往后就全部失配。

影响命中率的因素：

| 因素 | 对命中率的影响 |
| --- | --- |
| System Prompt / Tools 是否共享 | 共享越长，每个请求白拿的前缀越长 |
| 是否多轮交互（Agent、Chat） | 每轮都复用上一轮的完整历史 |
| Prompt 前缀是否稳定 | 时间戳、随机 ID 放在开头会让后面全部失配 |
| Context Compaction（上下文压缩） | 改写了历史，从改写处往后无法命中 |
| 缓存是否被淘汰 | 显存压力大时，前缀还没被复用就被驱逐 |
| 请求是否被路由到正确的 Worker | 多 Worker 场景的关键，见下文 |

参考数据：SGLang 论文披露的 Chatbot Arena 线上部署中，LLaVA-NeXT-34B 的缓存命中率为 52.4%，Vicuna-33B 为 74.1%。不同负载的命中率差异很大，这只是单个案例，不能当作行业的普遍水平。

## KV Pool：共享池而不是按请求预留

GPU 上的 KV Cache 是一个**所有请求共享的 Token 池**，不是给每个请求固定划一块显存：

```text
GPU KV Pool
├── Active Request KV    正在运行的请求（引用计数 > 0，不能释放）
├── Cached Prefix KV     请求已结束但保留下来、等待复用的前缀
└── Free KV Blocks       空闲块
```

请求结束后，它的 KV 不会马上被清掉，而是转成 Cached Prefix 留着复用。显存不够时：

- 按 LRU / LFU 等策略驱逐 Cached Prefix；
- 活跃请求引用的 KV 不能驱逐；
- 分层缓存（如 SGLang 的 **HiCache**）把被驱逐的 KV 下放到 CPU 内存甚至 SSD，再次命中时拷回 GPU。

> **例子**：一段 8000 Token 的前缀，KV 是 8000 × 128 KiB ≈ 1.05 GB。从 CPU 内存经 PCIe 5.0 x16（单向约 64 GB/s）拷回约 16 ms；重新 Prefill 约 8000 × 16 GFLOP ÷ 989 TFLOP/s ≈ 129 ms。

所以一张卡能「记住」多少历史请求，取决于：上下文长度、KV 精度、前缀共享程度和 KV Pool 容量。

## Cache-aware Routing

单机的 RadixAttention 只能复用**本卡**上的 KV。多 Worker 集群里，如果 Router 只做轮询或者按负载分配，同一个会话的连续请求很可能落到不同的 Worker 上，每次都要从头 Prefill。

> **例子**（H100、8B）：一个用户第二轮对话带着 4000 Token 的历史。发到缓存了这段历史的 Worker，只需 Prefill 新问题，一步约 4.8 ms；发到别的 Worker，要重算 4000 Token，约 65 ms。

Cache-aware Routing 的目标：**把前缀相同的请求，尽量送到已经缓存了这段前缀的 Worker。**

```mermaid
flowchart TD
    A[新请求] --> B[Tokenize]
    B --> C[按 Block 计算链式哈希]
    C --> D[查询全局 KV Index]
    D --> E[计算每个 Worker 的最长连续前缀命中]
    E --> F[结合负载打分]
    F --> G[选择 Worker 并分发]
```

### Block Hash：用链式哈希表示前缀

把 Token 序列切成固定大小的 Block。以 Block Size = 4 为例：

```text
Request A: [A B C D] [E F G H] [I J K L]
Request B: [A B C D] [E F G H] [X Y Z W]
                ✓          ✓         ✗
```

A 和 B 可以共享前两个 Block。每个 Block 的哈希都包含前一个 Block 的哈希：

$$
H_i = \text{Hash}(H_{i-1},\ \text{Tokens}_i)
$$

这样 $H_i$ 相同就意味着**从开头到第 $i$ 块的整段前缀都相同**，和 vLLM APC 的做法一致（见 [Prefix Cache](05-prefix-cache.md#vllm-的自动前缀缓存)）。

!!! note "Router 和引擎要对齐"
    Router 自己算哈希时，Tokenizer、Block Size 和哈希里的附加信息（如 LoRA ID）都要和推理引擎一致，否则算出来的哈希对不上。

### 全局 KV Index

Router 维护一张「Block 哈希 → 持有它的 Worker」的表：

```python
block_index = {
    "H1": ["GPU0", "GPU1", "GPU2"],
    "H2": ["GPU0", "GPU2"],
    "H3": ["GPU0"],
}
```

新请求的哈希序列是 `[H1, H2, H3]` 时，各 Worker 的命中长度为：GPU0 = 3 块，GPU2 = 2 块，GPU1 = 1 块。

!!! warning "只算连续命中"
    从 $H_1$ 开始往后数，遇到第一个不命中的 Block 就停。如果某 Worker 有 $H_1$、$H_3$ 但没有 $H_2$，它只命中 1 块，$H_3$ 不能复用，不能把不连续的命中加起来。

### Worker 选择：局部性和负载之间取舍

命中最长的 Worker 不一定是最好的选择：它可能已经排了很长的队，或者显存已经快满了。实际打分要综合：

- 命中的 Token 数（省下多少 Prefill）
- 队列长度 / 预计排队时间
- KV 显存占用
- Worker 处理能力
- 未命中部分的 Prefill 开销

一个简化的打分模型：

$$
\text{Score}(w) = \alpha \cdot \text{CachedTokens}(w) - \beta \cdot \text{QueueDelay}(w) - \gamma \cdot \text{MemoryPressure}(w)
$$

选分数最高的 Worker。如果所有请求都挤到同一个缓存最全的 Worker，就会出现热点。缓存局部性和负载均衡需要一起权衡。

## 工程实现：Router 怎么知道各 Worker 缓存了什么

两种主流思路：

| | 近似索引 | 精确索引 |
| --- | --- | --- |
| 信息来源 | Router 根据**自己分发过的请求**推测各 Worker 缓存了什么 | Worker 主动上报 **KV Cache Events**（块的存入 / 驱逐） |
| 优点 | 不需要改引擎，实现简单 | 能反映真实的驱逐，命中预测准 |
| 缺点 | 不知道 Worker 什么时候驱逐了缓存，可能高估命中 | 需要事件通道，有一致性和延迟问题 |

精确索引的大致架构：

```text
GPU Worker 0 ── KV Events ──┐
GPU Worker 1 ── KV Events ──┼──> Router / 全局 KV Index ──> 前缀匹配 ──> Worker 选择
GPU Worker 2 ── KV Events ──┘
```

SGLang 的 Router（`cache_aware` 策略）早期属于近似索引：在 Router 侧为每个 Worker 维护一棵近似的前缀树，负载不均时退回按最短队列分配。不同版本的实现和组件名变化较快，具体以仓库代码为准。

值得读的源码：

- [SGLang](https://github.com/sgl-project/sglang)：RadixAttention、HiCache 和 Router 的实现
- [SGLang 论文](https://arxiv.org/abs/2312.07104)：RadixAttention 与 Cache-aware Scheduling

## 小结

1. **RadixAttention / APC**：单 Worker 内的前缀 KV 共享。
2. **KV 量化**：降低每个 Token 的 KV 显存成本。
3. **HiCache 等分层缓存**：GPU KV Pool 不够时往 CPU / 存储扩容。
4. **Cache-aware Routing**：多 Worker 之间的缓存局部性。
5. 生产级 Router 不只找最长前缀，还要兼顾负载、显存，以及 Router 记录的缓存信息和 Worker 实际状态是否一致。

第 1 章到这里都在讲 GPU 上的时间。Router 要先 Tokenize、算哈希，引擎里的调度、Detokenize 也都在 CPU 上的 Python 里跑。GPU 一步只要几毫秒时，这些 CPU 工作会让 GPU 空等，见[第 10 章](10-cpu-overhead.md)。

!!! question "值得深入的方向"
    **Session-aware + Prefix-aware + Load-aware 的联合调度**：怎样让 Agent 的连续请求尽量命中已有的 KV Cache，同时不让请求过度集中到少数几张 GPU 上？
