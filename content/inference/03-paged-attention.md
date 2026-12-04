# PagedAttention：块管理与抢占

## 核心思路

[第 1 章](01-basics.md#kv-cache-的碎片化)提到，按最大长度预留连续显存会产生内部碎片和外部碎片，而且多个请求的相同前缀很难在连续布局里共享。PagedAttention 借用操作系统虚拟内存的分页思想：

1. **分块存储**：KV Cache 不再要求连续，而是切成固定大小的 Block（例如每块 16 个 Token）。
2. **按需分配**：当前 Block 写满后才分配下一个，浪费最多只有最后一块没填满的部分。
3. **块表映射**：每个请求维护一张 Block Table，记录逻辑块到物理块的映射，就像页表。
4. **内存共享**：相同前缀（如 System Prompt）的请求，块表可以指向同一组物理块。

| 操作系统 | PagedAttention |
| --- | --- |
| 虚拟页 | 逻辑 KV 块 |
| 物理页帧 | 物理 KV 块 |
| 页表 | Block Table |
| 共享页 + 写时复制 | 共享前缀块 + Copy-on-Write |
| 换出到磁盘 | 换出到 CPU 内存 / 丢弃后重算 |

## 显存账本

分页之前先算清楚：一张卡能放多少 KV。

> **例子**（H100 80 GB、8B BF16）：
>
> - 权重 16 GB，固定不变。每个请求每 Decode 一步，KV 多 1 个 Token，约 128 KiB。
> - SGLang 的 `--mem-fraction-static` 是（权重 + KV 池）占显存的比例，这里取 0.83，剩下约 17% 留给激活和 CUDA Graph。卡的 80 GiB 约合 86 GB，× 0.83 ≈ 71 GB，减去 16 GB 权重，KV 池约 55 GB。
> - 55 GB ÷ 128 KiB ≈ 42 万个 Token，这是整张卡同时能存下的 Token 总数，所有请求共用。

不分页会遇到两个问题：

> **例子：按最大长度预留**。8192 Token × 128 KiB = 1 GiB ≈ 1.07 GB/请求，55 GB 只够约 51 个并发请求，哪怕大多数请求实际只用了几百个 Token。
>
> **例子：外部碎片**。请求结束的时间不一样，空出来的洞是 0.4、0.6、0.3、0.2 GB。一共空了 1.5 GB，但新请求要一块连续的 1 GB，哪个洞都放不下。

分页后，池子切成固定大小的页，请求长到哪就申请到哪，页和页之间不需要连续；浪费只剩最后一页没填满的那部分。

## Kernel 如何读取分散的 KV

Attention 计算时，CUDA Kernel 通过 Block Table 拿到每个逻辑位置对应的 `physical_block_number`（物理块号）和 `physical_block_offset`（块内偏移），就能从分散的物理块里正确读到所有历史 KV。

传统 Attention 假设一个序列的 K、V 在显存里是**连续排列**的，Kernel 直接用一个基地址加偏移就能顺序扫过去。PagedAttention 打破了连续性，于是 Kernel 必须先查块表，把「逻辑位置」翻译成「物理地址」。核心是两个量：

- **`physical_block_number`（物理块号）**：决定去哪一个物理块里取数，乘以块的跨度（block stride）得到块的基址。
- **`physical_block_offset`（块内偏移）**：定位这个 Token 在块内的第几格。

vLLM 官方 Kernel 文档里，Key 指针的地址计算大致是这样一个形式（简化示意，非逐字照搬）：
```
// 根据物理块号 + 头偏移 + 块内偏移，算出这个 token 的 Key 起始地址
const scalar_t* k_ptr = k_cache
                      + physical_block_number * kv_block_stride   // 定位到物理块
                      + kv_head_idx           * kv_head_stride    // 定位到对应 KV 头
                      + physical_block_offset * x;                // 定位块内 token
```

代价是每次访问都多一次查表和地址计算，以及块粒度带来的访存不完全连续。这部分开销有多大，下面 Page Size = 1 一节有实测：页小到 1 个 Token，Decode 和连续 KV 相比也只差 1% 以内。

!!! note
    vLLM 官方这篇 Kernel 走读文档明确标注为「基于原始论文的历史文档，不再反映 vLLM 当前代码」。上面的指针公式请当作**理解原理的示意**；想读当前实现，要去看 V1 引擎的 Attention 后端。

## Page Size 的取舍

|  | vLLM | SGLang |
| --- | --- | --- |
| 默认 Page Size | 16 Token（≈ 2 MB） | 1 Token（≈ 128 KiB） |
| 每个请求最多浪费 | 15 Token（≈ 1.9 MB） | 0 |
| 前缀缓存的粒度 | 按整页做哈希匹配 | 按 Token，Radix Tree 在任何位置都能分叉 |
| 代价 | 不满一页的前缀尾巴不能复用 | 页表更大；Kernel 要逐 Token gather，访存不如整页连续 |

- **页太小**：Kernel 读 KV 时不够连续，难用满显存带宽。
- **页太大**：最后一页浪费多，前缀共享也变粗。
- vLLM 论文在 ShareGPT 负载上测得 16 到 128 表现最好。SGLang 选 1，是为了让 [RadixAttention](05-prefix-cache.md#sglang-的-radixattention) 能按 Token 匹配前缀；它的文档也说明更大的 Page Size 一般 Kernel 更快，可以用 `--page-size` 调大。

**「256 的倍数」是哪来的**：上游 FlashAttention-2（FA2）的 `flash_attn_with_kvcache` 用 Paged KV 时，`page_block_size` 必须是 256 的倍数。vLLM 用的是自己维护的 vllm-flash-attn，要求放宽到 16 的倍数，所以默认的 16 可以直接走 FlashAttention。

> **例子**：如果真用 256，一页就是 256 × 128 KiB = 32 MB，平均每个请求浪费约 16 MB，前缀缓存也只能按 256 个 Token 对齐。

**为什么 vLLM 的分支用 16 就行**：

- FlashAttention 按 Tile（比如 128 个 Token）加载 K/V。上游 FA2 每个 Tile 只查一次页表，然后从一个起始地址连续读，所以一个 Tile 不能跨页，页大小必须是 Tile 的整数倍。
- vLLM 的分支改成每一行（每个 Token）各自查页表、各自算地址，一个 Tile 就可以跨好几个 16-Token 的页。
- 在 Hopper（H100 所在的架构）上，TMA（Tensor Memory Accelerator）是一个按「起始地址 + 形状」整块搬运数据的硬件单元，数据分散在多个页里时很难用上，只能改用 `cp.async`（每个线程各自发出的异步拷贝指令）。FlashAttention-3（FA3）里专门有一条 `PagedKVNonTMA` 路径处理这种情况。
- 代价不大：一个 Token 在一层里的 K 是 8 个 KV 头 × 128 × 2 B = 2 KB 的连续数据，相邻线程读相邻地址，硬件仍能把它们合并成少数几次访存。多出来的只是读索引、算地址，以及用不上 TMA。

**SGLang 也适配了 FlashAttention**：在 Hopper 上，Llama、Qwen 这类非 MLA 模型（MLA 是 DeepSeek 压缩 KV 的结构，用专门的后端）默认用 FA3 后端，另有 FlashInfer、Triton 等后端可选，Page Size = 1 在这些后端上都能跑。Page Size > 1 也能在任何后端上用，因为一页 16 个 Token 的页表总能展开成一页 1 个 Token 的页表；FA3 和 FlashInfer 则能原生按大页来算。

## Page Size = 1：映射、前缀树与代价

Page Size = 1 的映射很便宜，它的代价在 Kernel 效率、每一步的索引准备和 KV 搬运上，而 Decode 几乎没有损失。

**页大小、树节点和页表是三样东西**：

- **Page Size**：显存分配的粒度。Page Size = 1 表示每个 Token 的 KV 可以放在池子里任何一个空位上。
- **Radix Tree 节点**：一段不分叉的 Token 序列。节点数取决于分叉点有多少，跟 Token 总数无关。每个节点存两个等长数组：key 是 Token ID，value 是每个 Token 的 KV 槽位号，槽位不需要连续。
- **请求页表**（SGLang 里叫 `req_to_token`）：运行时把路径上各节点的 value 拼起来，再接上新生成 Token 的槽位，Attention Kernel 按它去读 KV。

```
Token 序列（key） → 槽位号（value） → KV 池里的那一行
```

> **例子**：三个请求共用一段 2000 Token 的 System Prompt。
>
> ```
> root
>  └─ system（2000 Token）
>      ├─ 问题1（300 Token）
>      │   └─ 追问（200 Token）
>      └─ 问题2（500 Token）
> ```
>
> | 方案 | 条目或节点数 |
> | --- | --- |
> | Radix Tree，Page Size 1 | 4 个节点 |
> | 按块 Hash，块大小 16（vLLM） | 约 190 个 Hash |
> | 按块 Hash，块大小 1 | 3000 个 Hash |

**映射有多大**：

|  | 一个映射项 | 指向多少 KV |
| --- | --- | --- |
| SGLang，Page Size 1 | 4 B（页表是 int32；树节点里的编号是 int64，8 B） | 1 个 Token，128 KiB：32 层 × K、V 各 2 KB，即 64 个 Buffer 的同一行 |
| vLLM，Block Size 16 | 4 B（int32） | 16 个 Token，2 MB |

> **例子**：4 B 对 128 KiB，比例约 1 : 32768。按 55 GB 的 KV 池算，约 42 万个 Token × 4 B ≈ 1.7 MB 的映射。实现里页表通常按「最大请求数 × 最大上下文长度」提前整块分配，比如 2048 个请求 × 128k × 4 B ≈ 1 GB，比理论值大得多，但也只占 KV 池的 2% 左右。

**Page Size = 1 的弊端**：

1. **Kernel 用不上 TMA**：FlashInfer 实测，Page Size 1 的 Decode 和连续 KV 相比差距在 1% 以内，Prefill 慢约 10%。
2. **索引多了 16 倍**：每一步都要为整个 Batch 按 Token 准备一份索引。
3. **分配和树操作都按 Token 做**：每一步每个请求都要分配一个槽位；前缀匹配的耗时跟 Prompt 长度成正比，即 [LPM](05-prefix-cache.md#调度策略fcfs-与-lpm) 那节说的 $O(T)$。
4. **搬 KV 时很零碎**：PD 分离（Prefill 和 Decode 放在不同的 GPU 或机器上，KV 要从前者传给后者）、把 KV 下放到 CPU 或 SSD 时，要传很多 2 KB 的小块，效率低。
5. **有些 Attention 后端只支持固定页大小**：比如 TRTLLM MHA 只支持 16/32/64，FlashMLA 是 64，Cutlass MLA 是 128。

**怎么选**：负载以 Decode 为主、又靠前缀复用的，用 1（SGLang 默认）。Prefill 重、上下文长、要做 PD 分离或 KV 下放，或者用的是固定页大小的后端，就把 `--page-size` 调大。

## 内存共享与 Copy-on-Write

两种共享场景：

- **跨请求共享前缀**：一批请求用了相同的 System Prompt，前缀 KV 完全相同，让它们的块表指向同一批物理块即可。这种共享是**只读**的。
- **同一请求内的分叉**：从同一个 Prompt 并行采样多个回答（`n > 1`）或做 Beam Search 时，多个候选序列共享 Prompt 的 KV，但会在某个块**内部**开始分叉。这才需要 Copy-on-Write。

共享时用**引用计数（`ref_cnt`）**记录有几个序列在用这个块。当某个序列要往一个 `ref_cnt > 1` 的块里写新内容时，先把这个块复制一份作为私有块，在副本上写，再把自己的块表指向副本，其他序列不受影响。

CoW 通常不是为了修改已有 Token 的 KV（历史 KV 不会变），而是为了**向尚未填满的共享块追加新 Token**。

## 显存不足时的抢占

某一步 Decode 需要为若干请求追加新块，但空闲物理块不够。调度器会挑选部分请求「踢出」，释放它们占用的物理块。被踢出请求已经算好的 KV Cache 有两种处理方式：

| 恢复方式                    | 做法                                                         | 优点                    | 代价                                    |
| :-------------------------- | :----------------------------------------------------------- | :---------------------- | :-------------------------------------- |
| **换出（Swapping）**        | 把 KV Cache 从 GPU 显存拷贝到 CPU 内存暂存，恢复时再拷回来   | 不用重算，省算力        | 占用 CPU 内存，来回拷贝有 PCIe 传输开销 |
| **重计算（Recomputation）** | 直接丢弃 KV，恢复时把该请求已生成的 Token 当成新 Prompt 重新 Prefill 一遍 | 不占 CPU 内存，实现简单 | 要重跑一次 Prefill，浪费算力            |

上表是 PagedAttention 论文和早期实现讨论的两种恢复思路。vLLM V1 的常规抢占路径采用重计算：释放块并重置已计算 Token 数，恢复时重新推进 Prefill。若前缀缓存中的满块仍可复用，实际重算量会减少。

被抢占的请求要重跑 Prefill，它自己的延迟变长，这些计算也挤占了其他请求的 GPU 时间。抢占频繁说明 KV 池装不下当前的并发：调低 `--max-num-seqs` 减少同时运行的请求，或调高 `--gpu-memory-utilization` 给 KV 更多显存。

## vLLM V1 实现：KVCacheManager 与 BlockPool

调用关系是 `Scheduler → KVCacheManager → BlockPool`：

- **`KVCacheManager`**（`kv_cache_manager.py`）：**请求视角**的管理者。调度器每一步都通过它给请求申请、释放块。核心方法和前面讲的概念一一对应：
  - `get_computed_blocks`：前缀缓存查询，返回该请求能命中的、已经算好的块，以及命中了多少 Token。这是[第 5 章](05-prefix-cache.md)前缀复用的入口。
  - `allocate_slots`：为请求新增的 Token 申请槽位/块，顺带释放不再需要的块，并检查空闲块是否够用；不够就返回 `None`（交给调度器触发抢占）。它对应本节的按需分块。
  - `free`：请求结束时**逆序**释放它的块——让尾部的块先被回收，因为头部的块更可能被前缀缓存复用，留得越久越好。
- **`BlockPool`**（`block_pool.py`）：**全局视角**的物理块仓库，不关心是哪个请求，只管「哪些块空着、哪些块缓存着有效内容」。

### 空闲块为什么用双向链表

`BlockPool` 里所有块存在一个普通列表 `self.blocks: list[KVCacheBlock]`（按 block id 索引），**空闲块**则单独用 `FreeKVCacheBlockQueue` 管理。它内部是一条**双向链表**，而不是栈或 `deque`，因为空闲块要同时支持两种操作：

- **分配时**从头部快速取走 N 个（`popleft_n`）；
- **前缀缓存命中时**，一个原本「空闲但仍缓存着有效内容」的块要被重新激活——需要从链表**中间任意位置**把它摘出来（`remove`）

持有节点引用时，双向链表能在 O(1) 时间从中间摘除节点。

注意这里的「空闲」只表示没有运行中的请求在用它。一个 Block 可以同时满足：

- `ref_cnt = 0`：没有活跃请求引用它，可以被重新分配。
- `block_hash != None`：它仍然记录着之前计算过的 KV Cache 内容，可以被其他请求复用。

所以 **空闲块也可能是一个有效的缓存块**。
```
class KVCacheBlock:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_cnt = 0
        self.block_hash = None

        # 双向链表指针
        self.prev_free_block = None
        self.next_free_block = None
```

块对象本身带 `prev` / `next` 指针，自己就是链表节点，不需要额外的包装对象。

### 释放与复用

1. **释放不等于清空**：`ref_cnt` 归零的块只是回到空闲链表，**内容还在**。如果后续请求的前缀哈希命中它，`touch()` 直接把它复活复用，这就是 Automatic Prefix Caching 省掉重复 Prefill 的底层机制。
2. **带哈希的块留得更久**：释放时，vLLM 把「没缓存价值的块」放链表头（优先被再分配覆盖，源码注释说这样还能让刚释放的块被立即复用，GPU 局部性更好），「带哈希、有复用潜力的块」放链表尾（晚点才被淘汰）。分配总从链表头取，于是带哈希的块按释放先后被淘汰，效果就是 LRU。

### V1 为什么不需要 CoW

**V1 的 BlockPool 里没有 CoW。** 下面伪代码里的几个函数只做 `ref_cnt` 的增减和空闲链表的摘挂，没有任何「复制块」的逻辑。V1 能绕开 CoW，靠的是两点设计：

- **只共享写满的块**：前缀缓存只对已写满的块计算哈希并共享，未写满的尾块不参与共享；新生成的 Token 一律追加到请求自己的新块里。因此跨请求的前缀共享始终是只读的，没有「往共享块里写」的时刻。
- **`n > 1` 拆成独立子请求**：V1 把并行采样拆成 `n` 个 `n = 1` 的子请求（见 `vllm/v1/engine/parallel_sampling.py` 中的 `ParentRequest`），子请求之间通过前缀缓存共享 Prompt 的满块，不再需要块内分叉。

```python
# 伪代码：还原 BlockPool 的关键逻辑（非逐字源码）
def get_new_blocks(self, num_blocks):
    if num_blocks > self.get_num_free_blocks():
        raise ValueError("空闲块不足")          # 触发上层抢占
    blocks = self.free_block_queue.popleft_n(num_blocks)
    for blk in blocks:
        assert blk.ref_cnt == 0                 # 新分配的块必须无人引用
        blk.ref_cnt += 1
    return blocks

def free_blocks(self, ordered_blocks):
    for blk in ordered_blocks:
        blk.ref_cnt -= 1
    to_free = [b for b in ordered_blocks if b.ref_cnt == 0]   # 没人用了才真正回收
    no_hash = [b for b in to_free if b.block_hash is None]
    has_hash = [b for b in to_free if b.block_hash is not None]
    self.free_block_queue.prepend_n(no_hash)    # 没有缓存价值：放链表头，最先被复用
    self.free_block_queue.append_n(has_hash)    # 带哈希：放链表尾，最晚被淘汰

def touch(self, blocks):                        # 前缀缓存命中时调用
    for blk in blocks:
        if blk.ref_cnt == 0:                    # 从空闲链表里"抢救"回来
            self.free_block_queue.remove(blk)
        blk.ref_cnt += 1
```

## 小结

有了按块分配、随时能回收的 KV 池，调度器每一步都可以决定放谁进来、踢谁出去。多放一个请求会不会让这一步变慢、放到多少个为止，是[第 4 章](04-continuous-batching.md)的内容。
