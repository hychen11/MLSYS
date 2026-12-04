# Attention 后端与图优化

同样一批请求的一次前向，本章讲两件让它更快的事：

- **CUDA Graph + `torch.compile`**：去掉 CPU 逐个发出 Kernel 的开销。8B 模型 eager 执行时，CPU 发完一步约 1000 个 Kernel 要约 9 ms，比 GPU 读权重的 4.8 ms 还长，Decode 和短 Prefill 都被它卡住。
- **Attention 后端**：Attention 是唯一要读每个请求自己 KV 的算子，不同的 Kernel 实现快慢不同。

## Decode 的第二重等待：CPU 启动开销

GPU 不会自己找活干。每做一个操作（一次矩阵乘、一次 RMSNorm、一次激活），都要由 CPU 发一次「启动（launch）」命令，告诉它跑哪个 Kernel、参数是什么。每次启动有固定的 CPU 开销：PyTorch 的 Python 调度、构造参数、驱动提交。

### 一步前向有多少个 Kernel

8B 模型（接近 Llama-3-8B）的一步前向是：Token ID → Embedding → 32 层 Transformer → LM Head 出 Logits → 采样出一个 Token。32 层形状完全相同，只是权重不同；每层读自己那 1/32 的权重（16 GB ÷ 32 = 500 MB，约 0.15 ms，见[第 4 章](04-continuous-batching.md#访存每步都要把权重完整读一遍)）和自己那一层的 KV。

> **例子**（8B、32 层、Batch Size 1，eager 模式，估算）：每层约 11 个主要 Kernel（RMSNorm、QKV 投影、RoPE、写 KV、Attention、O 投影、残差、RMSNorm、Gate/Up 投影、SiLU×Mul、Down 投影），32 × 11 = 352；再加上首尾的 Embedding、LM Head、采样和层间零碎的 PyTorch 小算子，一步约 **1000 个 Kernel**。GPU 上一步共约 4.8 ms，平均每个 Kernel 只跑约 5 µs。一次启动的 CPU 开销按 9 µs 算，CPU 发完 1000 个要约 9 ms。Kernel 数和单次开销随模型、框架和 CPU 变化，这里只取量级。

GPU 跑一个 Kernel 5 µs，CPU 发下一个要 9 µs，GPU 每 9 µs 里只有 5 µs 在干活。

### 三个计时器

一步里同时有三个计时器在走，最慢的那个决定这一步多久：

| 计时器 | 在哪 | $N$ 个 Token 时的耗时 | 随 $N$ 变化 |
| --- | --- | --- | --- |
| 读权重 | GPU | 16 GB ÷ 3.35 TB/s ≈ 4.8 ms | 不变 |
| 计算 | GPU | $N$ × 16 GFLOP ÷ 989 TFLOP/s ≈ $N$ × 0.016 ms | 线性增长 |
| 发射 Kernel | CPU | 1000 × 9 µs ≈ 9 ms | 不变 |

前两个是[第 4 章](04-continuous-batching.md#一边读一边算取两者的最大值)的内容，GPU 上二者重叠，取较大值，拐点在 295。第三个是新的：Token 多了，每个 Kernel 的活变大，但 Kernel 的**数量**不变，所以发射时间一直是 9 ms。

$$
T_{\text{step}} \approx \max\big(\underbrace{\max(4.8\ \text{ms},\ N \times 0.016\ \text{ms})}_{\text{GPU}},\ \underbrace{9\ \text{ms}}_{\text{CPU}}\big)
$$

GPU 时间要超过 9 ms，需要 $N > 9 \div 0.016 \approx 560$。所以在 eager 模式下：

- **$N < 560$ 时被 CPU 卡住**：一步 9 ms，GPU 有一半时间在等下一条命令。纯 Decode（每个请求 1 个 Token）的 Batch 通常在这个区间，短 Prompt 的 Prefill、Chunk 较小的 Prefill 也在。
- **$N > 560$ 时 CPU 被盖住**：每个 Kernel 跑得比 CPU 发得慢，CPU 发下一个的时候 GPU 还在算上一个。

把 GPU 当成厨师、CPU 当成递菜单的服务员：菜少的时候，厨师做完一道就得等下一张单；只有菜多到每道都要做很久，才轮到服务员等厨师。

所以 Decode 有两种等待：**等数据**（读权重和 KV，靠 Batching、量化缓解，第 4 章）和**等指令**（等 CPU 启动，靠本章的 CUDA Graph 缓解）。

## Attention 后端

| 后端 | 是什么 |
| --- | --- |
| FlashAttention | 把 $QK^\top$ 切成小块（Tile）在片上算完，不把整个注意力矩阵写回显存，省下这部分读写。FA2 通用，FA3 针对 Hopper（H100）。 |
| FlashInfer | 面向推理的 Attention Kernel 库，原生支持分页 KV（第 3 章）和各种 Page Size。 |
| FlashMLA 等 | 给 MLA 模型（DeepSeek 的 KV 压缩结构，第 4 章）的专用实现。 |
| Triton 实现 | 用 Triton（一种用 Python 写 GPU Kernel 的语言）写的 Kernel，容易移植到不同硬件。 |

vLLM 按模型架构、GPU、数据类型和 KV 布局自动选择后端。哪个更快取决于 Prefill 和 Decode 的比例，要在自己的负载上测。

## 后端如何处理 Prefill/Decode 混合批次

这里和[上一章](06-chunked-prefill.md)直接相关。vLLM V1 的统一调度器会把 **Prefill 的 Chunk 和 Decode 请求塞进同一步**——那么这一步的 Attention 该怎么算？毕竟 Prefill 部分要算「一整段新 Token 之间 + 对历史的注意力」，Decode 部分只算「1 个新 Token 对全部历史的注意力」，两者的计算形态不一样。

两种常见做法：

- **一次变长调用**：FlashAttention 的 varlen 接口给每个请求传 Query 长度和 KV 长度，Decode 请求的 Query 长度是 1，Prefill 块是 N，一次 Kernel 调用全部算完。vLLM 的 FlashAttention 后端这样做。
- **分成两段**：先把批次重排成「Decode 在前、Prefill 在后」，再分别调用 Decode Kernel 和 Prefill Kernel。vLLM 的 FlashInfer 和 MLA 后端这样做，因为两种形态各有专门优化的 Kernel。

## CUDA Graph

CUDA Graph 的思路是「录一次，放多次」：先把一整串 Kernel 启动连同参数**录制（capture）**成一张图，之后每一步只需一次 `graph.replay()`，由驱动在 GPU 侧连续执行整张图里的所有 Kernel。上面例子里的约 1000 次启动变成一次，CPU 的 9 ms 降到约 0.02 ms。

```python
g = torch.cuda.CUDAGraph()
static_input = torch.zeros(batch, hidden, device="cuda")
with torch.cuda.graph(g):                 # 录制：期间的 Kernel 只记录、不真正执行
    static_output = model(static_input)

static_input.copy_(real_input)            # 每步把新数据拷进固定地址的输入缓冲区
g.replay()                                # 一次调用重放全部 Kernel
result = static_output.clone()
```

注意图里记录的是**固定的显存地址**，所以输入输出都要用预先分配好的静态缓冲区，每步把数据拷进去。

CUDA Graph 有个硬性前提：**录制的操作序列和张量形状必须固定**。Decode 满足这个前提：每步都是「每个请求 1 个 Token」，形状只由 Batch Size 决定，可以针对不同的 Batch Size 分别录制好图，运行时按当前 Batch Size 选对应的图重放。

录好的尺寸是一组离散的「档位」。实际 Batch Size 落在两档之间时，**向上补齐**：比如实际 13 个请求、最近的档位是 16，就把输入补 3 个空位（填 0）到 16，重放 16 的图，再丢掉补出来那 3 行的输出。补出来的行也要算，这是补齐的代价。

vLLM 可为若干捕获尺寸预先录图，运行时将实际 Token 数补齐到合适的尺寸重放。是否能使用完整 CUDA Graph，还取决于 Attention 后端和图模式；较新的版本同时支持 full、piecewise 等模式，不能简单认为只有 Decode 才可能进入 CUDA Graph。具体捕获尺寸以所用版本配置为准。

## `torch.compile`

CUDA Graph 解决了「启动开销」，但 Kernel 数量本身没变。`torch.compile` 把模型的前向计算**编译**成优化后的图，通过算子融合（fusion，把几个相邻的逐元素操作合成一个 Kernel，中间结果不写回显存）减少 Kernel 数量和中间结果的读写。两者互补，vLLM V1 默认同时使用。

以 MLP 里的 SiLU×Mul 为例：$\text{out} = \text{SiLU}(g) \cdot u$，$g$、$u$ 是 Gate、Up 两个投影的输出。eager 下至少是两个 Kernel：第一个读 $g$、写出 $\text{SiLU}(g)$；第二个读 $\text{SiLU}(g)$ 和 $u$、写 out。共 3 次读、2 次写，中间结果 $\text{SiLU}(g)$ 写回显存又读回来。融合成一个 Kernel 后是 2 次读、1 次写：

```python
@triton.jit
def fused_silu_mul(gate, up, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(gate + i, mask=mask).to(tl.float32)   # 读一次
    u = tl.load(up + i, mask=mask).to(tl.float32)     # 读一次
    tl.store(out + i, (g * tl.sigmoid(g) * u).to(out.dtype.element_ty), mask=mask)  # 写一次
```

`g * tl.sigmoid(g)` 算完一直留在寄存器里，没有离开芯片。Inductor（`torch.compile` 默认的编译后端）会自动生成这类融合 Kernel。

注意「图优化」里有两件不同的事：只做追踪、切图、录 CUDA Graph，减少的是 **CPU 发射次数**；再用 Inductor 编译，减少的才是 **Kernel 数量和显存读写**。有的框架的分段图默认只做前一件（编译器选 eager：追踪、切开，到此为止），后一件要另外打开。

## Piecewise CUDA Graph

CUDA Graph 要求整段操作形状固定，而 Attention 的输入形状每步都在变：每个请求的 KV 长度不同，混合批次里 Query 长度也不同。只要有一个算子不能录，整张图就录不了。

vLLM V1 的做法是 **Piecewise CUDA Graph（分段 CUDA Graph）**：

- 把整个前向图**在 Attention 算子处切开**（Attention 被包装成一个「不透明」的自定义算子，编译器不去动它）。
- **Attention 之外的部分**（LayerNorm、矩阵乘、激活、残差，都是每个 Token 各算各的，第 1 章）用 CUDA Graph 捕获、重放。它们的形状只取决于这一步的总 Token 数，按 Token 数补齐到最近的捕获尺寸即可。
- **Attention 本身保持 eager 执行**（即普通 PyTorch 的逐个算子立即执行），保留它处理变长 KV 的灵活性。

32 层的模型切出 33 段图，段与段之间是 32 次 eager 的 Attention。纯 Decode 批次如果后端支持，也可以把 Attention 一起录进一整张图（full 模式）。

### Piecewise 之后 CPU 还剩多少

CPU 每一步要做两类事：

- **33 次 replay**：每段调用一次 `replay()`，每次约 10 µs，共 33 × 10 = 330 µs。
- **32 次 eager Attention**：每层的 Attention 都要 CPU 现场处理一遍，平均每次约 27 µs，共 32 × 27 ≈ 864 µs。这一次调用里，CPU 要走一遍 Attention 后端的 Python 代码、准备这一层的元数据（每个请求的 Query 长度、KV 长度、Block Table），然后发射 Kernel，通常不止一个，比如先把新的 K、V 写进 KV Cache，再跑 Attention 本身。27 µs 约等于 3 次普通的 Kernel 发射，具体怎么分要看后端。

Attention 的计算仍然在 GPU 上，只是它的 Kernel 由 CPU 每步现场发射，不在图里。和 GPU 时间放在一起比（8B、Batch Size 1 的 Decode，估算）：

| 方式 | CPU 发射时间 | GPU 时间 | 一步耗时 |
| --- | --- | --- | --- |
| eager | 1000 × 9 µs ≈ 9.0 ms | 4.8 ms | 9.0 ms，被 CPU 卡住 |
| Piecewise | 330 + 864 µs ≈ 1.2 ms | 4.8 ms | 4.8 ms，CPU 被盖住 |
| 整张图（full） | 约 0.02 ms | 4.8 ms | 4.8 ms |

Piecewise 没有把 CPU 时间降到零，但 1.2 ms 已经小于 4.8 ms，一步的时间回到了读权重的下限。

### Prefill 也能用图

整张图要求 Attention 的形状也固定，只有纯 Decode 批次能满足；Prefill（以及 Prefill 与 Decode 混合的批次）每个请求的 Query 长度都不同，过去只能走 eager。按上面的三个计时器，Token 数不到约 560 的 Prefill 在 eager 下也被 CPU 卡住。

Piecewise 把 Attention 留在图外，图里剩下的算子只看总 Token 数，所以 Prefill 也可以按 Token 数录一组档位，实际 Token 数向上补齐到最近一档再重放。原资料给出的 SGLang 默认档位共 50 档，档距随 Token 数变大：

| Token 数范围 | 档距 | 档数 | 最坏补齐（占这一档的比例） |
| --- | --- | --- | --- |
| 4–32 | 4 | 8 | 3 个 |
| 48–256 | 16 | 14 | 33 → 48，补 15 个（31%） |
| 288–512 | 32 | 8 | 257 → 288，补 31 个（11%） |
| 576–1024 | 64 | 8 | 513 → 576，补 63 个（11%） |
| 1280–4096 | 256 | 12 | 1025 → 1280，补 255 个（20%） |

档距跟着 Token 数一起涨，补齐浪费的是工作量的一个大致固定的比例，而不是固定的 Token 数。这里的档位表来自原资料，没有对过 SGLang 源码。

!!! note "SGLang 的开关随版本变化"
    原资料里的开关是 `--enable-piecewise-cuda-graph`（Prefill 走 Piecewise 图）和 `--enable-torch-compile`。2026 年 12 月查看 SGLang `main` 分支时，`tc_piecewise` 后端已被移除，Prefill 改用 `--cuda-graph-backend-prefill`（可选 `full`、`breakable`、`disabled`，CUDA 上默认 `breakable`），`--enable-torch-compile` 仍在，默认关闭。用之前以所装版本的 `--help` 为准。

## 为什么将 Attention 作为编译边界？

在哪里切开，判断标准只有一条：**这个算子要做多少工作、怎么分配工作，是只取决于 Token 的数量，还是取决于数据的内容？**

- **只取决于 Token 数**：给定 $N$（补齐到某一档），发哪些 Kernel、Grid（一次 Kernel 启动的线程块划分）多大就确定了。这类算子可以补齐、录制，放进图的某一段里。
- **取决于数据**：光知道 $N$ 不够，要看内容才知道怎么算。这类算子放在图外，作为段与段之间的接缝（seam），eager 执行。

同样是 512 个 Token，比较两类算子：

**线性层**（QKV、O 投影、MLP）：QKV 投影永远是 $[512, 4096] \times [4096, 6144]$（6144 = 32 个 Q 头 × 128 + 2 × 8 个 KV 头 × 128），不管这 512 个 Token 来自 1 个请求还是 512 个请求，形状和计算量都一样。

**Attention**：这 512 个 Token 怎么分属于不同的序列、各自有多长的历史，计算量差别很大：

| 这 512 个 Token 是什么 | 要算的 $q \cdot k$ 对数 |
| --- | --- |
| 1 个 512 Token 的 Prompt（因果） | 512 × 513 / 2 ≈ 13 万 |
| 4 个 128 Token 的 Prompt | 4 × 128 × 129 / 2 ≈ 3.3 万 |
| 512 个 Decode 请求，每个有 2000 Token 历史 | 512 × 2000 ≈ 102 万 |

Token 数相同，计算量差了约 30 倍（102 万 ÷ 3.3 万），Grid 的划分方式也完全不同。Attention 要知道序列边界，而边界每个 Batch 都在变，所以它是接缝。

同样的道理，下面这些也录不进一张固定的图：

| 动态的东西 | 为什么 |
| --- | --- |
| MoE 路由 | 每个专家处理哪些 Token、处理多少，取决于 Token 的内容 |
| 投机解码的验证（第 8 章） | 有多少个候选被接受是数据决定的 |
| 部分 Attention 后端的 Plan | 有些后端每个 Batch 要在 CPU 上算一次分块方案 |
| 任何 `.item()` | 要把 GPU 上的值同步回 CPU，录好的图里不能包含这种同步 |

于是 vLLM 用自定义算子把 Attention 作为一个边界：
```
torch.ops.vllm.unified_attention_with_output(...)
```

这里的黑盒并不是说 Attention 不能被优化，而是：

**Dynamo（`torch.compile` 里把 Python 代码追踪成计算图的部分）不深入追踪它的内部实现，而是把整个 Attention 当作一个原子操作。**

这样它仍然可以被放在整体图里表示，同时 vLLM 可以选择在它的位置切开计算图。

```python
from vllm import LLM
from vllm.config import CompilationConfig

llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    compilation_config=CompilationConfig(
        # 示例：为这些捕获尺寸录图；实际行为取决于图模式与后端。
        cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32],
        # 可选：为特定静态形状做 Inductor 自动调优（首次较慢，默认关闭）
        compile_sizes=[1, 2, 4, 8],
    ),
)
```

- `cudagraph_capture_sizes`：控制为哪些 Batch Size 捕获图。具体默认列表随版本变化；列表越长，覆盖越细、Padding 浪费越少，但捕获耗时和显存占用越多。
- `compile_sizes`：让 Inductor（`torch.compile` 的后端，把计算图生成 Triton Kernel）为指定静态形状做自动调优，试多种分块配置取最快的。代价是首次编译更慢，所以默认关闭。

编译产物会写入**编译缓存**，默认位于 `~/.cache/vllm/torch_compile_cache`（缓存键包含所有相关配置与被追踪的源文件）。缓存目录可在部署间**直接拷贝**以省掉重复编译时间；调试时若想强制重编，可用 `VLLM_DISABLE_COMPILE_CACHE=1` 关闭缓存。

编译的输入是计算图，输出是 Kernel（GPU 上执行的代码）。

- **收益**：Decode 阶段 CPU 的启动开销（上面估算约 9 ms 一步）降到 1.2 ms（Piecewise）或约 0.02 ms（整张图），被 4.8 ms 的 GPU 时间盖住；`torch.compile` 的算子融合进一步减少 Kernel 数量。
- **代价**：
  - **启动变慢**：服务启动时要做编译和 CUDA Graph 捕获，首次拉起耗时增加（vLLM 用编译缓存缓解，缓存目录可复制以加速后续启动）。
  - **显存占用**：捕获多个 Batch Size 的 CUDA Graph 需要额外显存。
  - **调试复杂度**：编译后的图不如 eager 模式好调试，排查数值问题时可能需要临时关掉。

调试时可用 `--enforce-eager` 对比 eager 执行；它会跳过编译和 CUDA Graph 捕获。

## 小结

这一章让一步跑得更快，但一步仍然只给每个请求出 1 个 Token。单个请求的速度上限是每 4.8 ms 一个 Token，算力几乎全闲着（第 4 章：1 个 Token 只用 0.016 ms 的计算）。用这部分闲置算力一次验证多个 Token，是[第 8 章](08-speculative-decoding.md)的投机解码。
