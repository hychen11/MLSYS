# Continuous Batching：迭代级调度

## 静态 Batching 的问题

传统的静态 Batching 把一批请求凑齐后一起跑，**整批中最长的那个请求结束，整批才算结束**。先结束的请求占着 Batch 里的位置空转，新到的请求只能在外面排队，GPU 利用率和延迟都很差。

Continuous Batching（也叫迭代级调度，iteration-level scheduling，最早由 Orca 提出）把调度粒度从「一批请求」降到「一次前向」：**每一步结束后都重新决定下一步跑哪些请求**，结束的请求立即离开，新请求立即补位。

## 调度循环

1. **收新请求**：把新到达的请求放进 Waiting（等待）队列。
2. **调度决策**：调度器决定这一步谁上车。它要同时兼顾两拨请求——正在生成的 Running 队列请求（做 Decode），和等待队列里能塞进来的新请求（做 Prefill）。是否有空间，取决于显存里还有多少空闲 KV Block（这正是 PagedAttention 提供的信息）。
3. **前向计算一步**：对选中的这批请求跑一次模型前向，每个 Decode 请求产出 1 个新 Token，Prefill 请求产出首 Token。
4. **处理产出**：把新 Token 追加到各请求的 KV Cache；检查哪些请求触发了 EOS 或长度上限，将其标记完成、**释放其占用的 KV Block** 归还给空闲池。
5. **循环**：回到第 1 步。

**提示**：当显存不够、Running 队列里请求太多时，调度器还会做**抢占（Preemption）**：暂停部分请求、释放它们的 KV Block，腾出显存保证其他请求推进。vLLM V1 被抢占的请求一律丢弃 KV、恢复时重算，见[第 3 章](03-paged-attention.md#显存不足时的抢占)。

| 技术                | 解决的问题         | 提供的能力                   |
| :------------------ | :----------------- | :--------------------------- |
| PagedAttention      | 显存碎片、利用率低 | 细粒度、可即时回收的显存分配 |
| Continuous Batching | GPU 空转、排队延迟 | 迭代级调度、动态批次构成     |

**PagedAttention 管「显存怎么放」，Continuous Batching 管「请求怎么调度」，二者结合才有 vLLM 的高吞吐。**

V1 相比 V0 最大的设计变化是：**调度器眼里不再有「Prefill 阶段」和「Decode 阶段」之分**。源码注释里明确写了 "no 'decoding phase' nor 'Prefill phase'"：每个请求只是不停地把 `num_computed_tokens`（已计算 Token 数）推向 `num_tokens_with_spec`（含投机 Token 的总目标数）。这种统一视角，正是 [Chunked Prefill](06-chunked-prefill.md) 能把 Prefill 和 Decode 混在一步里跑的前提。

## 为什么多一个请求几乎不变慢：Decode 的步长下限

> The Decode step floor is 4.8 ms: a gap of 4.8 ms means nobody noticed the newcomer at all.

这句话的意思是：Decode 每一步至少要 4.8 ms，这是**下限**。新请求加入 Batch 后，如果每步之间的间隔还是 4.8 ms，说明多出来的这个请求**完全没有拖慢**其他人。要理解它，把一步 Decode 拆成「搬权重」和「算」两部分。

以 **8B 稠密模型、BF16、H100 SXM**（峰值 989 TFLOPS，带宽 3.35 TB/s）为例，Batch 里有 $n$ 个 Decode 请求，每个请求这一步出 1 个 Token。

### 访存：每步都要把权重完整读一遍

$$
\text{Bytes}_{\text{weight}} = 8\text{B} \times 2\ \text{Bytes} = 16\ \text{GB}
\qquad
T_{\text{mem}} = \frac{16\ \text{GB}}{3.35\ \text{TB/s}} \approx 4.8\ \text{ms}
$$

关键在于：**这 16 GB 是整个 Batch 共用的**。权重从 HBM 读进来一次，$n$ 个 Token 都拿它来算，所以 $T_{\text{mem}}$ 和 $n$ 无关。不管 Batch 里有 1 个还是 100 个请求，搬权重都要 4.8 ms，这就是「floor」。

### 计算：随 Token 数线性增长

前向时每个参数对每个 Token 做一次乘加（2 FLOP），所以每个 Token 约 $2 \times 8\text{B} = 16$ GFLOP：

$$
T_{\text{compute}} = \frac{n \times 16\ \text{GFLOP}}{989\ \text{TFLOPS}} \approx n \times 0.016\ \text{ms}
$$

### 一边读一边算：取两者的最大值

GPU 读权重和做计算是流水线重叠的：前一块权重在算，下一块权重已经在读。所以一步的时间不是两者相加，而是取较慢的那个：

$$
T_{\text{step}} \approx \max(T_{\text{mem}},\ T_{\text{compute}})
$$

| Batch 中的 Decode 请求数 $n$ | $T_{\text{compute}}$ | $T_{\text{mem}}$ | $T_{\text{step}}$ | 瓶颈 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.016 ms | 4.8 ms | 4.8 ms | 访存 |
| 64 | 1.0 ms | 4.8 ms | 4.8 ms | 访存 |
| 256 | 4.1 ms | 4.8 ms | 4.8 ms | 访存 |
| **≈ 295** | **4.8 ms** | **4.8 ms** | **4.8 ms** | **平衡点** |
| 512 | 8.3 ms | 4.8 ms | 8.3 ms | 计算 |

!!! abstract "速查：一个 step 的时间"
    $$
    T_{\text{step}} \approx 4.8\ \text{ms} \times \max\left(1, \frac{N}{295}\right)
    $$

    $N$ 是这一步里所有请求加起来的 Token 数（纯 Decode 时就是并发请求数）。$N < 295$ 是 Memory-bound，$N > 295$ 是 Compute-bound。4.8 ms 是任何一步的最低时间；295 是 GPU 在 4.8 ms 里能算完的 Token 数；$N/295$ 是这一步的计算量折合成几次「读权重」的时间。

    | 量 | 数值 | 怎么来的 |
    | --- | --- | --- |
    | 显存带宽 | 3.35 TB/s | H100 SXM 的 HBM3 规格 |
    | BF16 算力 | 989 TFLOP/s | Dense，不含 2:4 稀疏（稀疏是 1979） |
    | 读一遍权重 | ≈ 4.8 ms | 16 GB ÷ 3.35 TB/s |
    | 每 Token 计算量 | ≈ 16 GFLOP | 2 × 参数量 |
    | 拐点 | ≈ 295 Token/step | 989 ÷ 3.35，与模型大小无关 |
    | 吞吐上限 | ≈ 61,800 Token/s | 989 TFLOP/s ÷ 16 GFLOP |
    | 每 Token 的 KV | ≈ 128 KiB | 2 × 32 层 × 8 KV 头 × 128 维 × 2 Bytes |

**几个容易误解的地方**：

- **「搬权重」不是加载模型**：模型早就在 HBM（显存）里了，这里指每一步都要把权重从 HBM 搬到 SM（Streaming Multiprocessor，GPU 上做计算的单元，H100 有 132 个）。计算单元只能直接算片上存储里的数据，而片上存储很小（H100 SXM，按 NVIDIA Hopper 架构白皮书的规格）：

    | 存储层级 | 容量 | 位置 |
    | --- | --- | --- |
    | 寄存器 | 132 个 SM × 256 KB ≈ 33 MB | 片上 |
    | L1 / Shared Memory | 132 × 256 KB ≈ 33 MB（其中 Shared 每 SM 最多 228 KB） | 片上 |
    | L2 Cache | 50 MB | 片上 |
    | HBM | 80 GB，3.35 TB/s | 片外 |

    片上加起来约 33 + 33 + 50 ≈ 116 MB，不到 16 GB 权重的 1%。所以一步里第 1 层的权重流进芯片、算完，很快就被后面层的权重挤掉；到第 32 层算完，第 1 层早已不在片上，下一步只能从 HBM 再搬一遍。
- **取 max，不是相加**：$N = 295$ 时，一步是 4.8 ms，不是 9.6 ms。
- **$2P$ 会约掉**：每个参数每个 Token 做一次乘加（2 FLOP），BF16 每个参数占 2 Bytes，所以拐点就等于算力 ÷ 带宽。

两边相等时就是平衡点：

$$
\frac{n \times 16\ \text{GFLOP}}{989\ \text{TFLOPS}} = \frac{16\ \text{GB}}{3.35\ \text{TB/s}}
\quad\Rightarrow\quad
n = \frac{989}{3.35} \approx 295
$$

这个 295 正好就是 H100 的**屋脊点**（见 [Roofline](../performance/roofline.md#屋顶与屋脊点)）。原因是 Batch 为 $n$ 时，Decode 的算术强度为

$$
AI = \frac{n \times 2P\ \text{FLOP}}{2P\ \text{Bytes}} = n\ \text{FLOP/Byte}
$$

（$P$ 为参数量）。所以「凑多少个请求能把 Decode 喂饱」，答案就是 $n \approx AI_{\text{critical}}$。（Roofline 章里单个 Linear 算出的 $M > 345$ 是同一个量级，差别在于那里把激活的读写也算进了 Bytes。）

!!! tip "这就是 Continuous Batching 的收益来源"
    在 $n$ 小于平衡点之前，GPU 的算力大部分闲着，每步时间被搬权重卡死在 4.8 ms。这时新请求补进来，**每步时间不变**，老请求的 TPOT 不受影响，系统吞吐却随 $n$ 线性增长：$n=1$ 时约 208 Token/s，$n=64$ 时约 13,000 Token/s。新请求几乎是「免费搭车」。超过平衡点后进入 Compute-bound 区，再加请求就会让每步变长，所有人的 TPOT 一起上升。

### 换配置会怎样

- **换模型只改 4.8 ms**：拐点 295 只取决于硬件和精度。
- **换 GPU 或精度会改 295**：拐点 ≈ 算力 × 每参数字节数 ÷ (2 × 带宽)，BF16 时 2 约掉，就是 989 ÷ 3.35。

> **例子**：70B 的 BF16 模型约 140 GB，读一遍约 42 ms，这就是它的步长下限；拐点仍是 295。
>
> **例子**：只把权重量化成 FP8、计算仍用 BF16，每步搬的字节减半，拐点降到约 148。

### 过了拐点：吞吐封顶，延迟变长

在拐点以内，多加用户几乎不花时间；过了拐点，吞吐封顶在约 61,800 Token/s，再多加的用户只会让每个人等得更久。

- **平均每个 Token 的成本** $= 4.8\ \text{ms} \times \max(1/N,\ 1/295)$。拐点前，$N$ 越大越便宜；拐点后固定在约 16 µs。
- **过了拐点，吞吐不涨，TPOT 变长**。所以 **295 左右是最划算的点**：吞吐已经到顶，延迟还没开始涨。

> **例子**：512 个用户拼一步。权重只读一次，4.8 ms，所有人共用；计算量 512 × 16 GFLOP ≈ 8.2 TFLOP，约 8.3 ms。这一步是 Compute-bound，吞吐 = 512 ÷ 8.3 ms ≈ 61,800 Token/s。每个用户的 TPOT 是 8.3 ms；涨到 1024 个用户，吞吐不变，TPOT 变成 16.6 ms。

### 实际中下限会更高

上面是理想估算，真实的 Decode 步长通常比 4.8 ms 长，平衡点也更难达到，真实拐点要靠 Profile 测出来：

- **KV Cache 也要读，而且不能共享**：每个请求读自己的历史 KV，这部分随 $n \times$ 上下文长度增长，会把 Decode 拉回 Memory-bound。所以 Batch 能开多大，往往先受限于 KV 占的显存和读它的带宽；PagedAttention（第 3 章）、GQA（第 1 章）、DeepSeek 的 MLA（把 KV 压缩成低维向量存）、KV 量化都是为了解决这个问题。

    > **例子**：每 Token 的 KV 约 128 KiB（见[第 1 章](01-basics.md#prefilldecode-与-kv-cache)）。512 个用户、每人 500 Token 上下文，KV 共约 33 GB，读一遍约 10 ms；加上权重，读取总共约 15 ms，比计算的 8.3 ms 还长。64 个请求、每个 2048 Token 上下文，也要额外读约 17 GB，和权重差不多大，步长接近翻倍。所以长上下文下「新人免费」并不成立。
- **小 Batch 的矩阵乘效率偏低**：矩阵乘的行数 $M$（这里就是一步里的 Token 数）很小时，Tensor Core（GPU 上专做矩阵乘的单元）按固定大小的块计算，多出来的行只能补零。
- **带宽达不到峰值**：实测带宽一般只有峰值的 80%–90%，再加上 Kernel 启动等开销（见[第 7 章](07-graph-optimization.md#decode-的第二重等待cpu-启动开销)）。
- **新请求的 Prefill 会被注意到**：上面只算了 Decode。新请求进来时要先 Prefill，一个 2000 Token 的 Prompt 约 $2000 \times 16 = 32$ TFLOP，单独就要约 32 ms。如果它和 Decode 挤在同一步里跑，这一步会明显变长，其他用户能感觉到卡顿，见下一节。

## 混排的代价：长 Prefill 拖慢所有人

Continuous Batching 让 Slot 几乎不空着，代价是 Prefill 和 Decode 在同一步里跑，一个长 Prefill 会拖慢同一步里的所有人。

> **例子**：Batch 里有 6 个位置（Slot），跑 20 步，一共 120 个 Slot-step。Continuous Batching 下只有 2 个空着，而且是因为队列里已经没有新请求了；静态 Batching 要等整批最长的请求结束，空着的会多得多。
>
> 但带一个 2000 Token Prefill 的一步约 32 ms，纯 Decode 的一步只要 4.8 ms。同一步里的其他用户也只拿到 1 个 Token，却要等整步跑完。若 20 步里有 10 步带 Prefill，用户平均每 (10 × 32 + 10 × 4.8) ÷ 20 ≈ 18 ms 才出一个 Token，是 4.8 ms 的近 4 倍。

- **这不浪费吞吐**：Decode Token 搭这趟车几乎免费，代价是延迟忽高忽低。SGLang 默认让 Prefill 单独占一步，其他人在这一步里一个 Token 都不出。
- **用拐点来看**：纯 Decode 的一步只有 6 个 Token，在拐点左边很远，98% 的算力闲着；Prefill 的一步有 2000 多个 Token，在拐点右边很远，时间被拉长。**两种步都不在最佳点上。**

| 解法 | 做法 | 代价 |
| --- | --- | --- |
| [Chunked Prefill](06-chunked-prefill.md)（Sarathi-Serve 等） | 把长 Prompt 切成块，每步塞 Decode Token 加一块 Prefill，凑到约 295 个 Token（拐点） | 长 Prompt 自己的 TTFT 会变长一些 |
| PD 分离（DistServe、Mooncake 等） | Prefill 和 Decode 跑在不同的 GPU 上 | 要在机器之间传 KV Cache |

## Scheduler 的两条队列
```
                Scheduler.schedule()
                       |
          +------------+------------+
          |                         |
       RUNNING                    WAITING
          |                         |
     分配计算资源               尝试加入 Batch
          |                         |
     KV 不足 → Preempt       资源足够 → RUNNING
          |                         |
          +------→ WAITING          |
                                    |
                          参与 Prefill / Decode
```

- **`self.running`**：一个列表，装当前正在计算的请求。
- **`self.waiting`**：一个**优先级队列**，装排队等待的请求。调度策略有两种——`FCFS`（先来先服务）和 `PRIORITY`（按优先级）。v0.32.0 里还有几个辅助队列：`kv_holding_waiting`、`deferred_waiting`，以及每步临时使用的 `step_skipped_waiting` 等，用来暂存本步因依赖未就绪（如异步 KV 传输尚未完成）而不能调度的请求。读主干逻辑时可以先忽略它们。

「调度 → 前向 → 处理产出」循环：

- **`schedule()`**：一步调度的核心。它给一个 **Token 预算（`token_budget`）**，先遍历 `running` 队列给正在生成的请求分配 Token 和 KV 块，预算还有富余、且没发生抢占时，再从 `waiting` 队列拉新请求进来。最后打包成 `SchedulerOutput` 交给模型执行。
- **`update_from_output()`**：拿到模型这一步的输出后，把采样出的 Token 追加回各请求、检查停止条件（EOS/长度上限）、释放已完成请求的资源，并组装成返回给客户端的结果。

```python
# 伪代码：还原 V1 Scheduler.schedule() 的主干逻辑（非逐字源码）
def schedule(self):
    token_budget = self.max_num_batched_tokens
    scheduled = []
    preempted = []

    # 第一优先级：喂饱正在运行的请求（Decode 为主）
    req_index = 0
    while req_index < len(self.running) and token_budget > 0:
        req = self.running[req_index]
        num_new = compute_new_tokens(req, token_budget)   # 受预算/max_model_len 限制
        while True:                                       # 申请不到就抢占，再重试
            blocks = self.kv_cache_manager.allocate_slots(req, num_new)
            if blocks is not None:
                break
            victim = self.running.pop()                   # FCFS 踢最后一个（最晚加入的）
            self._preempt_request(victim)                 # 释放块，打回 waiting 队头
            preempted.append(victim)
            if victim is req:                             # 踢到自己，本请求这步不跑了
                break
        if blocks is None:
            break
        scheduled.append(req)
        token_budget -= num_new
        req_index += 1

    # 第二优先级：预算有富余且本步没发生抢占，才拉新请求做 Prefill
    if not preempted and token_budget > 0:
        while self.waiting and token_budget > 0:
            req = self.waiting.peek_front()
            if not self._can_admit(req):                  # 检查 running 上限、KV 块是否够等
                break
            self.waiting.pop_front()
            self.running.append(req)
            scheduled.append(req)

    return SchedulerOutput(scheduled)
```

1. **在途请求优先于新请求**：先保证已经在跑的请求继续推进，剩余预算才用于接纳新请求。这避免了「新请求不断插队、老请求迟迟跑不完」的饥饿。
2. **抢占发生在显存耗尽时**：当 `allocate_slots` 返回 `None`（申请不到 KV 块），调度器就挑一个「受害者」抢占，释放它的块后**重试分配**，直到成功或者**踢到当前请求自己**为止。FCFS 策略下踢掉 `running` 里的最后一个（最晚加入的），PRIORITY 策略下踢 `(priority, arrival_time)` 最大的那个，即优先级最低、同优先级里来得最晚的请求。

被抢占的请求在 `_preempt_request()` 里经历一套清理：释放它的 KV 块和编码器缓存 → 状态置为 `PREEMPTED` → **`num_computed_tokens` 归零** → 重新塞回 `waiting` 队列的**队头**，等有资源了优先恢复。

**关键点**：注意 `num_computed_tokens` 归零这一步——它意味着 V1 的抢占恢复策略是**重计算（Recompute）**：被抢占的请求下次调度时，从头把 Prompt 和已生成的 Token 重新 Prefill 一遍，而不是从 CPU 换回 KV（见[第 3 章](03-paged-attention.md#显存不足时的抢占)的两种恢复方式）。官方调优文档说明 V1 默认用重计算而非换出，因为在 V1 架构下重计算开销更低；开着 Prefix Cache 时，被释放的满块若还没被淘汰，恢复时可以直接命中。

**提示**：读调度器源码时抓住这条主线——**`waiting`/`running` 两队列 + `token_budget` 预算 + `allocate_slots` 返回值驱动抢占**。前文的调度循环，落到代码就是这三者的相互作用。Chunked Prefill 如何切分见[第 6 章](06-chunked-prefill.md)；[nano-vllm 走读](nano-vllm/03-runner.md)会用它的精简 Scheduler 再走一遍同样的流程。

调度器要同时照顾几个互相冲突的目标：

- **吞吐 vs 延迟**：拐点（约 295 Token）以内，多塞请求只涨吞吐、不涨 TPOT；过了拐点，吞吐不再涨，每步变长，所有人的 TPOT 一起变差。
- **Prefill vs Decode 的争抢**：新请求的 Prefill 是 Compute Bound 的重活，如果某一步塞进一个超长 Prompt 的 Prefill，会明显拖慢同批 Decode 请求的出字速度（TPOT 抖动）。[第 6 章](06-chunked-prefill.md)的 Chunked Prefill 把长 Prefill 切块，每步只放一块。
- **公平性 vs 效率**：先来的请求是否优先？长请求会不会被短请求反复插队饿死？调度策略需要在整体效率和请求间公平之间做取舍。

**注意**：Continuous Batching 让延迟指标变得**对负载敏感**。低负载时批次小、延迟低；高负载时批次变大、排队变长，P95/P99 尾延迟会明显上升。做容量规划时，一定要在**目标并发下**压测延迟，而不是看空载数据。

## 队列的数据结构

| 队列 | 结构 | 操作 |
| --- | --- | --- |
| `waiting` | FCFS 下是双端队列，左边老、右边新；PRIORITY 下是按 `(priority, arrival_time)` 排序的堆 | 新请求 `append` 到右边；调度时 `peek` / `popleft` 左边；被抢占的请求 `appendleft` 放回队头，优先恢复 |
| `running` | 普通 list | 新加入的请求 `append` 到尾部；抢占时从尾部 `pop` |

`running` 没有用链表做 O(1) 删除，因为调度时要按下标遍历、抢占时只从尾部弹出，而且 running 里的请求数本来就不多，list 写起来简单，缓存局部性也好。

## 两种调度器的对比

一个基本事实：**Prefill 影响首字延迟（TTFT），Decode 影响出字间隔（TPOT）**。调度器每一步都要在两者之间分配资源。

### nano-vllm：一步处理一种阶段

每一步都要做选择：这一步给新请求做 Prefill，还是给老请求做 Decode？

若始终优先 Decode，`running` 中有请求时新请求就难以进入，TTFT 可能很长，Batch 也会逐渐变小。

nano-vllm 先处理新请求的 Prefill，再让它加入 `running` 一起 Decode；代价是 Prefill 那一步里已有请求一个 Token 都不出。

### vLLM V1：Prefill 与 Decode 可以混排

既然一步里两种都能放，问题就变成了：Token 预算有限时，先满足谁？

Decode 很便宜：每条序列只要 1 个 Token。`running` 里有 50 条序列，也只用掉 50 个预算。Prefill 很贵：一个 Prompt 可能就要几千个 Token。

所以 V1 先给 running 里每条序列扣掉 1 个 Token 的预算，保证老请求每步都能出一个字；剩下的大部分预算再给新请求做 Prefill，放不下就分块。

结果是两边都照顾到了：老请求每步都前进，新请求也在同一步里开始 Prefill。这里「先 Decode」的意思不是让新请求等着，而是先扣掉 Decode 那一小部分预算。

## 小结

每一步里，新请求的 Prefill 都要把整段 Prompt 从头算一遍：一个 2000 Token 的 Prompt 约 32 ms。如果前一个请求刚算过同样的 System Prompt，这部分 KV 其实已经在显存里了。怎么找到并复用它，是[第 5 章](05-prefix-cache.md)的内容。
