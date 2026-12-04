# Prefix Cache 与 RadixAttention

前缀能复用的前提，是显存管理支持「多个请求指向同一份 KV」，而 [PagedAttention](03-paged-attention.md) 正好提供了这一点：

- KV Cache 以**固定大小的块**存储，请求通过块表间接引用物理块。
- 只要两个请求的某些前缀块内容相同，就让它们的块表**指向同一个物理块**，配合**引用计数**记录有几个请求在用。
- 新生成的内容写在各请求自己的新块里，共享块只读。vLLM V1 只共享已写满的块，因此跨请求复用不会出现「往共享块里写」的情况，也就不需要 Copy-on-Write。

Prefix Cache 把「共享前缀块」从**同时运行的请求之间**扩展到**先后到达的请求之间**：前一个请求算完的前缀块，先不急着扔，留在缓存里；后来的请求如果前缀匹配，直接复用这些块，跳过对应的 Prefill 计算。

**核心概念**：**Prefix Cache = 跨请求、跨时间地复用前缀 KV 块。** PagedAttention 的块共享是空间维度（并存请求共享），Prefix Cache 把它延伸到时间维度（先后请求复用）。

## vLLM 的自动前缀缓存

vLLM 的方案叫 **Automatic Prefix Caching（APC，自动前缀缓存）**。「Automatic」指的是不需要手动声明哪段是共享前缀，引擎对每个 KV 块做哈希，自动查到能复用的块。
```
block_hash=Hash(parent_hash, block_tokens, extra)
```

- `extra`：会影响 KV 的其他输入，如 LoRA ID（LoRA 是挂在基础模型上的小适配器，不同 LoRA 算出的 KV 不同）、多模态输入的哈希、`cache_salt`（见本章最后）。

把「父块哈希」纳入计算，保证了**只有从序列开头到当前块的整条前缀都完全一致，哈希才会相同**。同一块 16 个 Token 出现在两个不同前缀后面，算出的 KV 不同，哈希也不同。

vLLM 自 v0.11 起默认使用 `sha256` 作为哈希算法，也可通过 `--prefix-caching-hash-algo` 切换为 `sha256_cbor`（跨语言可复现）、`xxhash`、`xxhash_cbor` 等。非加密算法（如 xxhash）更快，但碰撞风险略高。

新请求进来时，vLLM 逐块计算前缀哈希，拿去缓存表（hash → block ID 的映射）里查：

- **命中**：对应的物理块还在缓存里，直接把请求的块表指向它、增加引用计数，**跳过这部分 Prefill**。
- **未命中**：正常 Prefill 计算，算完后把新块的哈希登记进缓存，供后续请求复用。

命中的部分不用再做 Prefill，TTFT 变短，省下的算力还能服务别的请求。TTFT 能短多少有下限，见下一节。

### TTFT 降不到零：读权重的地板

命中前缀后，剩下要 Prefill 的 Token 一旦少于拐点（H100 上约 295，见[第 4 章](04-continuous-batching.md#为什么多一个请求几乎不变慢decode-的步长下限)），这一步就由读权重决定，不再随 Token 数下降。

> **例子**（H100、8B BF16）：一个 992 Token 的 Prompt 命中了 812 个缓存 Token。
>
> - **全部重算**：992 × 16 GFLOP ÷ 989 TFLOP/s ≈ 16 ms，Compute-bound。
> - **只算剩下的 180 个**：计算约 2.9 ms，比读权重的 4.8 ms 还短，所以这一步是 4.8 ms，而不是 2.9 ms。
>
> 省了 82% 的计算，TTFT 却只降到原来的 30%。

- Prefill 一旦被砍到几百个 Token 以下，再多命中也不会让 TTFT 更短。不过省下的 KV 显存和算力可以留给别的请求。
- 上面没算 Attention 的计算和读取已缓存 KV 的流量（812 个 Token 约 100 MB），这两项都很小；排队、Tokenize 和网络时间也不在里面。

### V1 的低开销设计

vLLM V1 重写了前缀缓存管理：预建块元数据，并在块对象中嵌入双向链表指针，减少运行时分配和队列操作的开销。V1 默认开启前缀缓存，V0 默认关闭。

**为什么 V0 的 Prefix Caching 开销比较大**

如果没有任何后续请求复用这些 KV Cache，那么哈希计算、元数据维护和缓存管理就纯属额外开销。而 vLLM 的调度器运行在 CPU 上，在高吞吐、短请求的场景下，这些 Python 操作可能成为瓶颈。这也是 V0 默认不开启前缀缓存的原因。

**V1：把所有 `KVCacheBlock` 元数据提前创建好**

首先需要区分：

- **GPU KV Cache 内存**：真正存储 Key、Value Tensor。
- **CPU KVCacheBlock 对象**：存储 Block ID、Hash、Ref Count 和链表指针等元数据。

V1 初始化时就建立固定数量的 `KVCacheBlock` 对象：

```python
self.blocks = [
    KVCacheBlock(block_id=i)
    for i in range(num_gpu_blocks)
]
```

后续 Request 到来时，主要是在已有的 Block 对象上更新状态，而不是不断新建 Python Block 对象。

这就减少了对象分配、垃圾回收和内存管理的开销。

**V1 的 `KVCacheBlock` 包含两个指针：**

```python
class KVCacheBlock:
    block_id: int
    block_hash: int | None
    ref_cnt: int

    prev_free_block: "KVCacheBlock | None"
    next_free_block: "KVCacheBlock | None"
```

这样每个 Block 对象本身就能成为链表节点，不需要再创建额外的包装节点。

## 空闲块与淘汰

1. 最近最少使用的 Block 优先淘汰。
2. 如果 Block 的最近使用时间相同（例如属于同一个 Request），则前缀更长的 Block 优先淘汰。

- **正在被使用的块不能淘汰**：引用计数 > 0 的块（还有请求在用）受保护。
- **空闲块按 LRU 淘汰**：请求结束后，它的块引用计数归零、进入空闲队列，但**内容和哈希先保留着**——万一马上有匹配的新请求来，还能命中复用。当显存吃紧需要腾地方时，才真正回收最久没被用到的空闲块。

vLLM 释放块时，是把请求的块**按逆序**放进空闲队列尾部。因为一个请求的**最后一个块**哈希了最多的 Token（前缀最长），最不容易被别的请求命中复用，所以让它**优先被淘汰**；而靠前的块（短前缀，如共享 System Prompt 的开头）更可能被复用，就让它们更晚淘汰。

逆序入队的依据：越靠近开头的块，被越多的请求共享（比如共用的 System Prompt），越靠后的块越只属于这一个请求。

## SGLang 的 RadixAttention

vLLM 的 Hash 方案高效，但它有个隐含限制：**匹配是「块对齐」且「线性前缀」的**——按块边界比对一条从头开始的前缀。而多轮对话、树状采样等场景里，请求的共享关系是**树状**的：一个共同前缀分叉出多个不同的后续。

SGLang 提出的 **RadixAttention** 用一棵 **Radix Tree（基数树/压缩前缀树）** 来管理 KV Cache 的复用：

- 树的每条边代表一段 Token 序列，从根到某节点的路径就是一段前缀，对应缓存的 KV。
- 新请求到来时，沿树做**最长前缀匹配**，匹配到的路径部分直接复用 KV，只对分叉之后的新内容做计算。
- 树的分叉就是「共同前缀 + 不同后续」，对应多轮对话（同一段历史派生多轮）和并行采样（同一 Prompt 采样多个回答）。
- 每个节点带一个**引用计数**，记录有几个运行中的请求正在用它；只有引用计数为 0 的节点才可淘汰。淘汰按 LRU 进行，并且**先淘汰叶子**，这样祖先节点上的公共前缀能留得更久。
- 调度时优先处理与缓存共享前缀最长的请求（论文称为 cache-aware scheduling），在同样的缓存容量下提高命中率。

Radix Tree 通过路径压缩表示公共前缀，并可对分叉进行显式管理。Cache-Aware Scheduling 则按前缀相似性安排请求：若 A、B 共享前缀而 C 不共享，A→B→C 可能比 A→C→B 更早复用 A 留下的 KV，降低缓存被中途淘汰的概率。这是调度策略的收益，不应全部归因于树结构。

两者能复用的都是从头开始的前缀，区别在粒度（整块 vs 单个 Token）和组织方式（哈希表 vs 树）。SGLang 论文在多轮对话、Agent、并行采样这类树状复用多的负载上报告了最高 6.4 倍的吞吐提升，这个数字是 RadixAttention 与其他优化合起来的结果，不全来自树结构。

- **CPU**：保存 Radix Tree 的树结构、Token Key、引用计数和访问时间。
- **CPU**：执行最长前缀匹配（Longest Prefix Matching）。
- **GPU**：存储实际的 KV Cache Tensor，并执行 Attention。
- **CPU/GPU 之间**：通过 KV Index 将匹配到的前缀映射到对应的 KV 存储位置。

Radix Tree 的节点、Page Size 和请求页表三者的关系，以及 Page Size = 1 的代价，见 [PagedAttention 一章](03-paged-attention.md#page-size--1映射前缀树与代价)。

## 调度策略：FCFS 与 LPM

**LPM（Longest Prefix Match）让缓存命中最多的请求先做 Prefill**，平均 TTFT 更短，命中率也更稳。代价是调度本身的开销和公平性问题，所以 SGLang 现在默认用 FCFS（`--schedule-policy lpm` 开启 LPM；早期如 v0.4.1 默认是 LPM）；开了 LPM 时，排队超过 128 个请求也会退回 FCFS。

> **例子**：三个请求同时到达，FCFS 按 X、Y、Z 的顺序，LPM 按命中多少排成 X、Z、Y。
>
> | 请求 | 已缓存 | 要算的 | Prefill 时间 | FCFS 完成于 | LPM 完成于 |
> | --- | --- | --- | --- | --- | --- |
> | X | 812 | 180 / 992 | 4.8 ms | 4.8 ms | 4.8 ms |
> | Y | 0 | 700 / 700 | 11 ms | 15.8 ms | 22.1 ms |
> | Z | 512 | 388 / 900 | 6.3 ms | 22.1 ms | 11.1 ms |
>
> 两种顺序的总耗时都是 22.1 ms，但平均 TTFT 不同：FCFS 是 14.2 ms，LPM 是 12.7 ms。

**好处**：

- **短任务先做**：命中越多，要算的越少，平均等待时间就短了。
- **保住缓存命中**：Radix Tree 的显存有限，满了按 LRU 淘汰。[SGLang 论文](https://arxiv.org/pdf/2312.07104)（定理 3.1）证明：只要缓存不小于最长的请求，按深度优先（DFS）顺序遍历 Radix Tree 就能达到最优命中率，而「最长共享前缀优先」等价于 DFS 顺序。

    > **例子**：上表里如果先跑 Y，它新写入的 KV 可能把 Z 的前缀挤出去，等轮到 Z 就得算满 900 个 Token（约 14.6 ms）。

**代价**：

- **调度本身的开销**：每一轮都要拿每个排队请求做前缀匹配再排序，复杂度 $O(W \cdot T + W \log W)$（$W$ 是队列长度，$T$ 是前缀长度，见[这篇分析](https://arxiv.org/pdf/2605.06046)）。这部分跑在 Scheduler 的 CPU 循环上，会让 GPU 空等，所以排队超过 128 个请求时退回 FCFS。
- **公平性**：完全没命中的请求可能被反复往后推，长尾 TTFT 变差。[k-LPM](https://arxiv.org/html/2502.04677v3) 这类工作在缓存复用和公平性之间做折中。
- **收益取决于负载**：请求之间共享前缀少，排序就没意义。前缀匹配和复用在两种策略下都会做，LPM 改变的只是处理顺序。

**适合开 LPM 的场景**：

> **例子**：Agent 的每次调用都带着同一份长 System Prompt 和工具定义，多轮对话之间也共享历史。
>
> **例子**：强化学习训练里的生成阶段（Rollout），比如 GRPO（每个 Prompt 采样一组回答、组内比较打分的算法）对同一个 Prompt 采样 $n$ 条回答，把这些请求排在一起跑，Prompt 基本只需要 Prefill 一次。

## 回到 vLLM：缓存块如何复用

`BlockPool` 初始化时会预建几套结构（[第 3 章](03-paged-attention.md#vllm-v1-实现kvcachemanager-与-blockpool)讲过空闲链表）：

| 结构                             | 作用                                                         |
| :------------------------------- | :----------------------------------------------------------- |
| Block Pool（块列表）             | 所有物理块的池子，进程启动时一次性预分配，避免运行时创建 Python 对象的开销 |
| Free Block Queue（空闲双向链表） | 管理空闲块；持有节点引用时，支持 O(1) 从中间摘除。 |
| Cache（哈希 → 块 ID 映射）       | 前缀查表的核心：拿块哈希来查有没有可复用的物理块             |
| Request（请求 → 块 ID 映射）     | 记录每个请求当前持有哪些块                                   |

复用发生在调度器为新请求调用 `get_computed_blocks()` 时：把 Prompt 逐块哈希，去 Cache 表里查命中；命中的块被 `touch()`（引用计数 +1，并从空闲链表摘出以防被淘汰），随后 `allocate_slots()` 只为未命中的部分申请新块。

两个请求同时 Prefill 同一段前缀、都没命中时，会各算出一份哈希相同的满块，两份同时存在，直到被释放、淘汰。所以读代码时要分清请求自己的块表和全局的哈希索引。

> **vLLM 的 Prefix Cache 只能复用当前 Request 已经确定的 Token 前缀，不能提前复用其他 Request 生成的未来 Token。**
>
> 即使两个请求后来生成了相同 Token，也不能简单把正在使用的物理块改指向另一块；块的哈希登记、复用和释放要遵守缓存管理器的生命周期规则。

淘汰则是本节介绍的 LRU：需要腾地方时，从空闲链表**头部**弹出最久未用的块，把它的哈希从 Cache 表里删掉。而释放请求时块**逆序入队尾**，让哈希了最多 Token 的尾块（最难命中）优先被淘汰。

**前缀缓存收益大的场景**：

- 长 System Prompt / 长 Few-shot 且被大量请求共享
- 多轮对话（历史不断累积复用）
- 同一 Prompt 并行采样多个输出（`n > 1`）
- RAG（先检索文档、再把文档拼进 Prompt）中固定的指令模板 + 变化的检索内容（固定部分放前面才能命中）

**收益有限甚至无收益的场景**：

- 每个请求前缀都不同（如无模板的自由问答）
- 共享部分放在了 Prompt**中间或末尾**——前缀缓存只能复用**从头开始连续相同**的部分，共享内容一旦不在开头就无法命中

所以写 Prompt 时把公共内容放前面：固定不变的指令、示例、上下文在最前，变化的用户输入在最后。

前缀缓存复用的 KV 和重新算出来的在数学上相同，不改变模型输出。多租户环境下要注意隔离：命中与否会体现在 TTFT 上，别人可以借此探测某段 Prompt 是否被算过。vLLM 的 `cache_salt` 把一个租户专属的值加进哈希，不同租户的请求就不会互相命中。

命中缓存之后，剩下没命中的部分仍可能是几千 Token 的长 Prompt，同一步里的 Decode 要等它跑完（[第 4 章](04-continuous-batching.md#混排的代价长-prefill-拖慢所有人)的 32 ms 例子）。把长 Prefill 切块，是[第 6 章](06-chunked-prefill.md)的内容。

!!! tip "多 Worker 场景"
    本章讨论的都是单个 Worker 内的复用。集群里如何把请求路由到已有对应前缀 KV 的 Worker，见 [KV Cache 管理与 Cache-aware Routing](09-cache-aware-routing.md)。
