# Attention 后端与图优化

同样一批请求的一次前向，本章讲两件让它更快的事：

- **CUDA Graph + `torch.compile`**：去掉 CPU 逐个发出 Kernel 的开销，Decode 的短步里这部分占比最大。
- **Attention 后端**：Attention 是唯一要读每个请求自己 KV 的算子，不同的 Kernel 实现快慢不同。

## Decode 的第二重等待：CPU 启动开销

GPU 每做一个操作（一次矩阵乘、一次 LayerNorm、一次激活），都要由 CPU 发一次「启动（launch）」命令告诉它跑哪个 Kernel、参数是什么。每次启动有固定的 CPU 开销：PyTorch 的 Python 调度、构造参数、驱动提交，合起来是几微秒。

> **例子**（8B、32 层，估算）：按每层约 15 个 Kernel 算，一次前向约 32 × 15 = 480 次启动；每次按 5 µs 算，CPU 要花约 2.4 ms，是读权重 4.8 ms 的一半。Kernel 数和单次开销随模型和框架变化，这里只取量级。

- **Prefill 不怕**：一步处理上千个 Token，每个 Kernel 要跑几百微秒，CPU 发下一个的时候 GPU 还在算上一个，启动开销被藏住了。
- **Decode 怕**：一步只处理几个 Token，一层的权重只有约 16 GB ÷ 32 = 500 MB，读完只要约 0.15 ms，再拆给十几个 Kernel，每个只跑几微秒，和 CPU 发射它的时间相当。GPU 跑完一个 Kernel 就要等 CPU 发下一个。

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

CUDA Graph 的思路是「录一次，放多次」：先把一整串 Kernel 启动连同参数**录制（capture）**成一张图，之后每一步只需一次 `graph.replay()`，由驱动在 GPU 侧连续执行整张图里的所有 Kernel。上面例子里的 480 次启动变成一次，CPU 的 2.4 ms 降到几十微秒。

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

vLLM 可为若干捕获尺寸预先录图，运行时将实际 Token 数补齐到合适的尺寸重放。是否能使用完整 CUDA Graph，还取决于 Attention 后端和图模式；较新的版本同时支持 full、piecewise 等模式，不能简单认为只有 Decode 才可能进入 CUDA Graph。具体捕获尺寸以所用版本配置为准。

## `torch.compile`

CUDA Graph 解决了「启动开销」，但 Kernel 数量本身没变。`torch.compile` 把模型的前向计算**编译**成优化后的图，通过算子融合（fusion，把几个相邻的逐元素操作合成一个 Kernel，中间结果不写回显存）减少 Kernel 数量和中间结果的读写。两者互补，vLLM V1 默认同时使用。

## Piecewise CUDA Graph

CUDA Graph 要求整段操作形状固定，而 Attention 的输入形状每步都在变：每个请求的 KV 长度不同，混合批次里 Query 长度也不同。只要有一个算子不能录，整张图就录不了。

vLLM V1 的做法是 **Piecewise CUDA Graph（分段 CUDA Graph）**：

- 把整个前向图**在 Attention 算子处切开**（Attention 被包装成一个「不透明」的自定义算子，编译器不去动它）。
- **Attention 之外的部分**（LayerNorm、矩阵乘、激活、残差，都是每个 Token 各算各的，第 1 章）用 CUDA Graph 捕获、重放。它们的形状只取决于这一步的总 Token 数，按 Token 数补齐到最近的捕获尺寸即可。
- **Attention 本身保持 eager 执行**（即普通 PyTorch 的逐个算子立即执行），保留它处理变长 KV 的灵活性。

32 层的模型切出 33 段图，段与段之间是 32 次 eager 的 Attention。纯 Decode 批次如果后端支持，也可以把 Attention 一起录进一整张图（full 模式）。

## 为什么将 Attention 作为编译边界？

Attention 的麻烦在于：它需要处理不同长度的 Query、KV Cache、Attention Metadata 等动态信息。

但 RMSNorm、MLP、Linear 等操作通常更规整，更适合 CUDA Graph。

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

- **收益**：Decode 阶段 CPU 的启动开销（上面估算约 2.4 ms 一步）基本消失；`torch.compile` 的算子融合进一步减少 Kernel 数量。
- **代价**：
  - **启动变慢**：服务启动时要做编译和 CUDA Graph 捕获，首次拉起耗时增加（vLLM 用编译缓存缓解，缓存目录可复制以加速后续启动）。
  - **显存占用**：捕获多个 Batch Size 的 CUDA Graph 需要额外显存。
  - **调试复杂度**：编译后的图不如 eager 模式好调试，排查数值问题时可能需要临时关掉。

调试时可用 `--enforce-eager` 对比 eager 执行；它会跳过编译和 CUDA Graph 捕获。

## 小结

这一章让一步跑得更快，但一步仍然只给每个请求出 1 个 Token。单个请求的速度上限是每 4.8 ms 一个 Token，算力几乎全闲着（第 4 章：1 个 Token 只用 0.016 ms 的计算）。用这部分闲置算力一次验证多个 Token，是[第 8 章](08-speculative-decoding.md)的投机解码。
