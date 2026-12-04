# LLM 推理

这一部分按「基础指标 → vLLM 使用 → 显存管理 → 调度 → 前缀复用 → 图优化 → 投机解码 → 集群路由 → CPU 开销 → nano-vllm 实现」的顺序展开。

| 章节 | 解决的问题 | 关键词 |
| --- | --- | --- |
| [1. 推理基础与性能指标](01-basics.md) | 推理慢在哪、怎么衡量 | Prefill / Decode、KV Cache、Causal Mask、TTFT / TPOT、Goodput |
| [2. vLLM：使用与核心能力](02-vllm.md) | 怎么用 vLLM 跑起来 | 离线推理、OpenAI 兼容服务、采样参数 |
| [3. PagedAttention](03-paged-attention.md) | KV Cache 显存碎片 | 显存账本、Page Size、Block Table、抢占、BlockPool |
| [4. Continuous Batching](04-continuous-batching.md) | GPU 空转、排队 | 步长下限与拐点、迭代级调度、waiting / running |
| [5. Prefix Cache 与 RadixAttention](05-prefix-cache.md) | 重复前缀的重复计算 | 块哈希、LRU 淘汰、Radix Tree、FCFS / LPM |
| [6. Chunked Prefill 与 Token Budget](06-chunked-prefill.md) | 长 Prefill 拖慢 Decode | Token 预算、预算与步长、`num_computed_tokens` |
| [7. Attention 后端与图优化](07-graph-optimization.md) | CPU Kernel 启动开销 | 三个计时器、CUDA Graph、Piecewise Graph、接缝、`torch.compile` |
| [8. 投机解码](08-speculative-decoding.md) | Decode 每步只出一个 Token | 草稿模型、拒绝采样、接受率、DFlash / DSpark |
| [9. KV Cache 管理与 Cache-aware Routing](09-cache-aware-routing.md) | 多 Worker 间的缓存局部性 | KV 精度、命中率、HiCache、链式哈希、负载感知路由 |
| [10. CPU 开销：多进程与 Overlap 调度](10-cpu-overhead.md) | GPU 等 Python | GIL、三进程 + ZMQ、TTFT 拆解、Overlap 调度 |
| [nano-vllm 源码走读](nano-vllm/01-engine.md) | 把以上概念落到代码 | LLMEngine、Qwen3、ModelRunner |

几条贯穿全篇的主线：

- **Decode 是访存瓶颈**：每步都要把全部权重和历史 KV 从显存读一遍，所以 Batching、量化、KV 压缩都在想办法「一次搬运，多次使用」。
- **显存决定并发**：KV Cache 能放多少，就能同时服务多少请求。PagedAttention、Prefix Cache、抢占都是围绕 KV 块的分配和回收展开的。
- **调度决定延迟分布**：同一批硬件，调度策略不同，TTFT、TPOT 和尾延迟的表现可以差很多。

## 参考资料

- [vLLM Quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/)：离线与在线调用。
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/)：块哈希、共享和淘汰。
- [vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)：抢占、Chunked Prefill 与性能调参。
- [vLLM CUDA Graphs](https://docs.vllm.ai/en/stable/design/cuda_graphs/)：完整图与分段图及后端兼容性。
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180)：分页 KV Cache 管理。
- [SGLang 论文](https://arxiv.org/abs/2312.07104)：RadixAttention 与 Cache-Aware Scheduling。
- [nano-vllm 源码](https://github.com/GeeeekExplorer/nano-vllm)：精简实现。
- [FlashAttention 分页 KV 接口](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py)：`page_block_size` 约束。
- [PyTorch 多进程实践](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)：CUDA 与 Poison Fork。
- [投机解码原论文](https://arxiv.org/abs/2211.17192)：草稿生成、目标模型验证与输出分布保持。
- [LLM Query Scheduling with Prefix Reuse](https://arxiv.org/html/2502.04677v3)：FCFS 与 LPM 的延迟分析，以及 k-LPM。
- [Requests of a Feather Must Flock Together](https://arxiv.org/pdf/2605.06046)：LPM 调度开销的复杂度分析。
- [FlashInfer 论文](https://arxiv.org/pdf/2501.01005)：Page Size 1 的 gather 开销（附录 B）。
- [Hardware-Efficient Attention for Fast Decoding](https://arxiv.org/pdf/2505.21487)：Paged KV 与 TMA、`cp.async`（4.2 节）。
- [SGLang Attention Backend 文档](https://docs.sglang.io/advanced_features/attention_backend.html)：各后端对 Page Size 的支持。
- [SGLang 调参文档](https://docs.sglang.io/advanced_features/hyperparameter_tuning.html)：`--mem-fraction-static` 的含义。
- [vLLM FlashAttention 后端源码](https://docs.vllm.ai/en/v0.9.1/api/vllm/v1/attention/backends/flash_attn.html)：Block Size 必须是 16 的倍数。
