# CPU 开销：多进程与 Overlap 调度

[第 7 章](07-graph-optimization.md#decode-的第二重等待cpu-启动开销)讲的是 Kernel 启动这一层的 CPU 开销。这一章看更外面一层：调度、Tokenize、Detokenize、回写响应这些 Python 工作，怎么不让 GPU 等。

## 问题：单进程里 GPU 在等 Python

单进程时，调度、Tokenize、Detokenize、回写响应都挤在同一个 Python 解释器里。Python 有 GIL（全局解释器锁，同一时刻只有一个线程能执行 Python 代码），所以**CPU 多忙一毫秒，GPU 就多等一毫秒**。

> **例子**：一步 Decode 只有 4.8 ms（H100、8B BF16，见[第 4 章](04-continuous-batching.md#为什么多一个请求几乎不变慢decode-的步长下限)），两步之间空出 1 ms 就是 20% 的损失。如果 GPU 有 25% 的时间闲着，吞吐也就跟着掉四分之一。

- **空隙的长短没法预测**：来一个超长 Prompt 要 Tokenize，或者一下子要回复一大批客户端，空隙就会突然变长。
- **两个 Step 之间的空隙里在做什么**：Parse JSON 和 Tokenize 是**新请求进门**（文本变成 Token ID）；Detokenize 和回写是**老请求出货**（上一步生成的 Token 变回文本，流式返回）。这两件事属于不同的请求，只是被同一个线程排在了一起。
- **线程在 Step 里也不闲**：它要发 Kernel，还要等采样结果回来，才知道哪些请求遇到了 EOS、下一步该怎么排。
- **开多线程没用**：有 GIL 在，同一时刻只有一个线程能跑 Python 代码。

解法有两个：

| 解法 | 做法 |
| --- | --- |
| 拆成多个进程 | SGLang 拆成 TokenizerManager、Scheduler、DetokenizerManager 三个进程，用 ZMQ（ZeroMQ，一个进程间消息队列库）通信；vLLM V1 也把前端和 EngineCore 分开。驱动 GPU 的进程只管排 Batch、发 Kernel |
| CPU 和 GPU 重叠 | GPU 跑第 N 步的同时，CPU 就开始准备第 N+1 步的 Batch。SGLang 里叫 Overlap Scheduler |

## SGLang 的三个进程

```mermaid
flowchart LR
    C[Client] -- HTTP --> T["Server + Tokenizer<br/>接请求、Tokenize"]
    T -- ZMQ: token ids --> S["Scheduler<br/>排 Batch、发 Kernel"]
    S -- ZMQ: 新 token ids --> D["Detokenizer<br/>token id → 文本"]
    D -- ZMQ: 文本 --> T
    T -- 流式返回 --> C
    S <--> G[(GPU)]
```

- **Server + Tokenizer**：接 HTTP 请求、Tokenize，把 Token ID 放进队列后马上去处理下一件事。
- **Scheduler**：只负责驱动 GPU，循环是「取 → Step → 放」。每个 Step 开头，它把队列里攒下的新请求一次取完，放进 Waiting List。
- **Detokenizer**：把上一个 Step 生成的 Token ID 转回文本，再交给 Server 写回客户端。

Tokenize 和 Detokenize 放在别的进程里，它们再慢也不会让 GPU 停下来。

> **例子**：假设每两步之间，单进程要花约 1.6 ms 处理新请求的 Tokenize 和老请求的 Detokenize、回写。跑 5 个 Step，单进程要 5 × (4.8 + 1.6) = 32 ms；拆开后这些工作在别的进程里做，GPU 的 Step 首尾相接，5 × 4.8 = 24 ms。

**ZMQ 就是进程之间的队列**：发送方放进去就走，不等对方；消息在接收方的队列里排着，等它来取。底层走 Unix Socket，一次传递只要几十微秒。

## 一个请求的 TTFT 由什么组成

> **例子**：一个新请求的时间线（按 4.8 ms 的 Step 估算）。
>
> 1. 0–3 ms：收到 HTTP 请求、Parse JSON、Tokenize，然后放进队列。
> 2. 3–4.8 ms：在队列里等。第 1 个 Step 已经在跑了，它只能等到下一个 Step 开头才会被取走。
> 3. 4.8–9.5 ms：在第 2 个 Step 里做 Prefill，产出第一个 Token。
> 4. 约 9.8 ms：Detokenizer 把这个 Token 转成文本。
> 5. 约 10.5 ms：Server 把文本写回客户端。
>
> TTFT 约 10.5 ms = 收请求和 Tokenize 约 3 ms + 等 Step 边界约 1.8 ms + 一个 Step 约 4.7 ms + 回程约 1 ms。两次 ZMQ 传递加起来只占几十微秒。

这个时间线做了理想化，实际要注意：

- **回程和下一个 Step 是并行的**：那约 1 ms 只会让每个 Token 晚约 1 ms 到达客户端，不影响吞吐，出字间隔仍然是每个 Step 一个 Token。
- **Scheduler 自己在两个 Step 之间也有 CPU 工作**：排 Batch、发 Kernel、处理采样结果。GPU 那条线要真正连成一片，还得靠 Overlap Scheduler 把这部分也藏到 GPU 计算后面。
- **带 Prefill 的 Step 会被拉长**：只有 Prompt 低于约 295 Token 的拐点时，它才和普通 Step 一样长。
- **序列化有开销**：队列里传的是序列化后的 Python 对象，Prompt 很长时，序列化本身也有一点开销。
- **张量并行（TP，第 2 章）下**：每张 GPU 各有一个 Scheduler 进程，Server 和 Detokenizer 还是各只有一个。

## Overlap Scheduler：Scheduler 自己的 CPU 工作

拆成三个进程后，Scheduler 进程在两个 Step 之间仍有自己的 CPU 工作：处理上一步的采样结果（谁遇到了 EOS、谁要释放 KV）、排下一步的 Batch、准备输入张量、发 Kernel。

> **例子**：假设这部分每步约 1 ms。不重叠时一步是 4.8 + 1 = 5.8 ms，GPU 有 1 ÷ 5.8 ≈ 17% 的时间闲着。

Overlap Scheduler 让 CPU 在 GPU 跑第 N 步的同时准备第 N+1 步：

- **难点**：第 N+1 步的输入是第 N 步采样出来的 Token，CPU 准备时它还没算出来。SGLang 先用占位的编号代替这些 Token，GPU 上第 N 步采样完，直接把结果填进第 N+1 步的输入，不用回到 CPU。
- **代价**：CPU 晚一步才知道某个请求生成了 EOS，这个请求在第 N+1 步多算了 1 个 Token，结果直接丢掉。
- **效果**：CPU 的 1 ms 藏到 GPU 的 4.8 ms 后面，一步回到 4.8 ms。前提是 CPU 工作比 GPU 一步短；CPU 更慢时，GPU 仍要等它。

## 小结

第 1–10 章讲的机制，[nano-vllm](nano-vllm/01-engine.md) 用约 1200 行 Python 实现了其中一部分：分页 KV、Prefix Cache、Continuous Batching、CUDA Graph、张量并行。接下来三篇按代码走一遍，看这些机制落到代码里是什么样。
