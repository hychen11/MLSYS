# 服务化：Stage、进程与调度

[第 3 章](03-speech-output.md#三个模型的分工)的语音输出要依次经过 Thinker、Talker + MTP、Code2Wav。如果一个请求按顺序跑完一个模型再跑下一个，Thinker 要把整段回答写完，Talker 才开始生成第一帧：回答有 N 个 Token，第一段声音就要等 N 步 Thinker Decode 之后才出来。另一方面，Talker 一步加 MTP 15 步必须在 80 ms 内跑完（[第 3 章](03-speech-output.md#每秒要跑多少步)），否则播放会断。这一章讲 SGLang-Omni 怎么把 Qwen3-Omni 拆成多个 Stage 同时运行，Stage 和进程是什么关系，以及每个 Stage 为什么用不同的调度器。

!!! note "来源与版本"
    本章的 Stage 名（`thinker`、`talker_ar`、`code2wav` 等）、调度器类名（`SimpleScheduler`、`OmniScheduler`、`QwenTalkerScheduler`、`StreamingDetokenizeScheduler`、`Code2WavScheduler`）和默认值（Batch 上限 32、默认不等待）来自作者阅读 SGLang-Omni 时的笔记，没有逐行对照源码，也没有记录具体版本。图中「Ch. 16 Step 4」「Ch. 18 Step 2」之类的编号指作者参考的原始材料，不是本书的章节。

## One Pass 与 Loop

一个模型在服务里有两种调用方式，后面 Stage 的切法和调度器的选择都由它决定。

| 调用方式 | 是什么 | Qwen3-Omni 里的例子 |
| --- | --- | --- |
| One Pass（一次 Forward） | 输入一次性完整到达，调用 1 次就得到全部结果 | 图像编码器、音频编码器、Code2Wav |
| Loop（循环） | 同一个模型反复调用，每次的输出拼回下一次的输入，直到 EOS | Thinker、Talker（含 MTP） |

![上：图片经 vision encoder 一次得到一组向量；下：Thinker 被调用 3 次，依次输出「巴」「黎」「EOS」](../assets/omni-one-pass-vs-loop.png)

图：上半部分是 One Pass，一张图片进 vision encoder，调用一次得到一组向量。下半部分是 Loop，Thinker 被调用 3 次，每次只多输出一个字（「巴」「黎」），橙色框里的新字沿虚线拼回下一次的输入，第 3 次输出 EOS 后停止。蓝色框是模型调用。

Loop 就是[推理部分第 1 章](../inference/01-basics.md#prefilldecode-与-kv-cache)的 Prefill + Decode：第一次调用是 Prefill，之后每次是一步 Decode，KV Cache 每步增长。One Pass 没有 Decode，也不留 KV Cache。

## Stage：流水线上的工位

**Stage 是一个长期运行的工作单元：一个模型（或几个紧密绑定的模型），在自己的循环里按自己的节奏运行；上游通过队列把活送进来，做完再通过队列交给下游。** 它同时服务很多请求，把它们凑成 Batch 一起跑。

![两个 Stage 并排，每个由 runtime、inbox、outbox 和 scheduler 线程组成，箭头从左边 Stage 的 runtime 指向右边 Stage 的 runtime](../assets/omni-stage-inbox-outbox.png)

图：每个 Stage 有两部分。上面的 runtime 负责和其他 Stage 收发消息；下面的蓝框是调度器，在自己的线程里循环「从 inbox 取活 → 跑模型 → 放进 outbox」。两者之间只隔着 inbox 和 outbox 两个队列。右边 Stage 的 runtime 里的 `req'` 是同一个请求经过上一个 Stage 之后的样子（Token、Embedding、Codec 编号等）。图下第一条要点：调度器只看得见自己的 inbox 和 outbox，它从不调用下一个 Stage，也从不等下一个 Stage。图底的注释：SGLang-Omni 的 `Stage` 类就是 runtime，它是一个处理 I/O 的事件循环，并在名为 `scheduler-<stage>` 的线程里启动调度器。

这和[推理部分第 10 章](../inference/10-cpu-overhead.md#sglang-的三个进程)的 SGLang Scheduler 进程是同一种做法：每个 Step 开头把队列里已经到达的请求取走，然后跑一步。

### Qwen3-Omni 切成 7 个 Stage

![七个虚线框的进程：preprocessing、image_encoder、audio_encoder、thinker、decode、talker_ar、code2wav，各自标出所在设备](../assets/omni-seven-stages.png)

图：SGLang-Omni 运行 Qwen3-Omni 语音模式时的 7 个 Stage，每个虚线框是一个进程。白框是 One Pass，蓝框是 Loop，灰框不跑模型。`preprocessing`（CPU）把请求拆成文本 Token、图片 Patch 和音频帧，分别交给两个编码器和 `thinker`；`thinker` 每出一个 Token，就把 Token ID 交给 `decode`（即 Detokenizer，输出文字），把这个 Token 的向量交给 `talker_ar`；`talker_ar` 把 Codec 编号交给 `code2wav`，后者输出声音。看图下三条要点：7 个 Stage = 6 个模型 − 1（Talker 和 MTP 共用一个 Stage）+ 2 个不跑模型的 Stage；7 个进程里 2 个在 CPU 上，4 个共用 GPU 0，`talker_ar` 单独用 GPU 1（原因见[本章最后一节](#gpu-放置talker_ar-要不要独占一张卡)）。图底注释还说明：Talker 也要读 Prompt；SGLang-Omni 的设计文档里还有第 8 个 Stage `mm_aggregate`，它做的汇合现在由 `thinker` 和 `talker_ar` 自己完成。

| Stage | 调用方式 | 输入 | 做什么 | 输出 |
| --- | --- | --- | --- | --- |
| `preprocessing` | One Pass，无模型 | 原始请求 | Tokenize、切 Patch、算 Mel 帧 | Token ID、Patch、音频帧 |
| `image_encoder` | One Pass | 图片 Patch | ViT + Merger（[第 1 章](01-image-input.md#各模块分工谁负责理解语义)） | 图片 Embedding |
| `audio_encoder` | One Pass | Mel 帧 | AuT（[第 2 章](02-audio-input.md#从采样点到-token)） | 音频 Embedding |
| `thinker` | Loop | Token ID + 两类 Embedding | Thinker 自回归生成文字 | Token ID、每个 Token 的向量 |
| `decode` | 流式，无模型 | Token ID | Detokenize | 文字 |
| `talker_ar` | Loop | Thinker 每个 Token 的向量 | Talker 生成每帧第 1 个编号，MTP 补齐其余 15 个（[第 3 章](03-speech-output.md#一帧--16-个编号)） | 每帧 16 个 Codec 编号 |
| `code2wav` | 流式 | Codec 编号 | 攒够若干帧，合成一段波形 | 24 kHz 音频 |

这样切的理由：

- **一个 Loop 占一个 Stage。** Thinker 按 Token 走，Talker 按音频帧走（12.5 帧/秒，[第 3 章](03-speech-output.md#一帧--16-个编号)），两者各有自己的 KV Cache 和运行中的 Batch，放不进同一个调度循环。
- **MTP 和 Talker 在同一个 Stage。** Talker 每出一帧的第 1 个编号，MTP 就要接着跑 15 步，结果又是 Talker 下一步的输入。两者之间的数据依赖每帧都有；放在同一个 Stage 里，这些数据在进程内直接传递，不用经过 Stage 之间的队列（`talker_ar` 的 `ar` 指自回归）。
- **Code2Wav 单独一个 Stage。** 它是 One Pass，但要攒够若干帧才跑一次，节奏和 Talker 不同。拆出来后它可以自己凑 Batch，也不会占用 `talker_ar` 的 80 ms 预算。

### 并行：同一个请求同时在多个 Stage 里

Stage 同时运行，所以同一个请求的不同部分可以同时处在不同 Stage。下图是一个请求在时间上的大致顺序（示意，不按比例）：

```mermaid
sequenceDiagram
    participant T as thinker
    participant K as talker_ar
    participant C as code2wav
    participant U as 用户
    T->>K: 第 1 个 Token 的向量
    Note over T: 继续写第 2、3……个 Token
    K->>C: 前几帧 Codec 编号
    Note over K: 继续生成后面的帧
    C->>U: 第一段音频
    Note over T,C: Thinker 写第 50 个 Token 时，<br/>Talker 在为前 20 个 Token 生成语音，<br/>Code2Wav 在合成更早的帧
```

首包延迟（第一段声音到达用户的时间）因此不再等 Thinker 写完整段回答：只要 Thinker 写出前几个 Token、Talker 生成出够 Code2Wav 合成一段的帧数，声音就开始播放。

### Stage 之间传什么

![Stage 图上的 8 条边编号，下方表格列出每条边传的数据、大小和频率](../assets/omni-stage-edges.png)

图：给 7 个 Stage 之间的边编号，列出每条边传什么、多大、多久传一次。看最右一列：1–5 号边每个请求只传一次，6、7 号边每个 Token 传一次，8 号边每 10 帧传一次。图里的例子是一张 896×896 的图片和一段 10 秒的提问音频。9–11 号边没有画出来：`talker_ar` 用和 `thinker` 相同的输入（3–5 号边的内容）构造自己的 Prompt。

| # | 边 | 传什么 | 大小 | 频率 |
| --- | --- | --- | --- | --- |
| 1 | `preprocessing` → `image_encoder` | 图片 Patch | 896 × 896 × 3 = 2,408,448 个数 | 每请求一次 |
| 2 | `preprocessing` → `audio_encoder` | 音频特征帧 | 10 s × 100 = 1000 帧 | 每请求一次 |
| 3 | `preprocessing` → `thinker` | Prompt 的 Token ID | 每个文本位置一个数 | 每请求一次 |
| 4 | `image_encoder` → `thinker` | 784 个 Embedding（[第 1 章](01-image-input.md#784--2048哪个固定哪个会变)） | 784 × 4 KiB = 3136 KiB | 每请求一次 |
| 5 | `audio_encoder` → `thinker` | 130 个 Embedding（1000 帧 = 10 块 × 13，[第 2 章](02-audio-input.md#从采样点到-token)） | 130 × 4 KiB = 520 KiB | 每请求一次 |
| 6 | `thinker` → `decode` | Token ID | 一个数 | 每个 Token |
| 7 | `thinker` → `talker_ar` | 这个 Token 的向量 | 2048 × 2 Bytes = 4 KiB | 每个 Token |
| 8 | `talker_ar` → `code2wav` | Codec 编号 | 10 帧 × 16 = 160 个数 | 每 10 帧（800 ms 语音） |
| 9–11 | 3–5 号边的同样输入 → `talker_ar` | Talker 的 Prompt | 同 3–5 | 每请求一次 |

4 KiB 是一个 2048 维（Thinker 的 hidden size）BF16 向量的大小；原图写作「4 KB」。800 ms = 10 帧 × 每帧 80 ms（[第 3 章](03-speech-output.md#一帧--16-个编号)）。「每 10 帧」是原图给出的 Code2Wav 攒批粒度，本文没有核对源码。

### Stage 不是请求的状态

「状态」描述一个请求此刻处于什么情况，例如排队中、生成中、已结束，同一时刻只能是其中一个。Stage 不满足这一点：上面的时序图里，同一个请求同时在 `thinker`、`talker_ar`、`code2wav` 三个 Stage 里。「这个请求的这部分数据走到了 `talker_ar`」说的是数据在流水线上的位置；Stage 本身是固定的工序，一直在线。

## Stage 与进程

**Stage 是逻辑上的一份工作（跑哪个模型、按哪种方式跑）；进程是物理上执行它的地方（一个独立的程序，有自己的 Python 解释器）。** 两者不一一对应，常见的有三种布局：

| 布局 | 例子 | Stage 之间怎么传数据 | 好处 | 代价 |
| --- | --- | --- | --- | --- |
| 一个 Stage 一个进程 | Qwen3-Omni 语音模式（默认） | 跨进程消息（队列） | 一个 Stage 的 CPU 工作拖不慢另一个 | 消息要序列化或经过共享内存 |
| 多个 Stage 一个进程 | Qwen3-Omni 纯文本模式 | 函数调用，传 Python 对象引用 | 没有序列化和 IPC | 共用一个解释器，CPU 工作抢 GIL；一个 Stage 崩溃，整个进程一起退出 |
| 一个 Stage 多个进程 | `thinker` 做张量并行（TP） | 对外仍是一个 Stage | 模型放得下、跑得快 | 每层都要 All-Reduce，各进程步调一致 |

![三栏：左栏三个虚线进程框各包一个 Stage，之间是跨进程消息；中栏一个进程框包三个 Stage，之间是函数调用；右栏一个 thinker Stage 框里有 GPU 0、GPU 1 两个进程，之间每层 All-Reduce](../assets/omni-stage-process-layouts-light.svg#only-light)
![三栏：左栏三个虚线进程框各包一个 Stage，之间是跨进程消息；中栏一个进程框包三个 Stage，之间是函数调用；右栏一个 thinker Stage 框里有 GPU 0、GPU 1 两个进程，之间每层 All-Reduce](../assets/omni-stage-process-layouts-dark.svg#only-dark)

图：三种布局。实线框是 Stage，虚线框是进程；蓝色是 Loop 类 Stage，灰色是不跑模型的 CPU 工作，无底色的 `code2wav` 跑模型但不是 Loop（它属于流式，见[下一节](#三类调度器)）。左栏每个 Stage 独占一个进程，Stage 之间的箭头是跨进程消息。中栏三个 Stage 在同一个进程里，箭头是函数调用。右栏反过来，一个 `thinker` Stage 里有两个进程，GPU 0 和 GPU 1 各持一半权重，每层做一次 All-Reduce；对外它只有一条入边和一条出边：上游发来一条消息，下游收到一份结果。每栏底部的好处和代价是上表最后两列的缩写。

**一个 Stage 一个进程。** 好处来自 GIL（全局解释器锁，同一时刻只有一个线程能执行 Python 代码，见[推理部分第 10 章](../inference/10-cpu-overhead.md#问题单进程里-gpu-在等-python)）。调度循环每一步都有 CPU 工作：挑选这一轮的请求、准备 Batch 的元数据、采样后的记账。如果 `thinker` 和 `talker_ar` 在同一个进程里，`thinker` 的这些工作会推迟 `talker_ar` 的下一步，而 `talker_ar` 每帧只有 80 ms。分成两个进程后各有自己的解释器和 GIL，CPU 工作真正并行。代价是消息：7 号边每个 Token 要传一个 4 KiB 的向量，4 号边一次要传 3136 KiB。

**多个 Stage 一个进程。** 纯文本模式只有 `thinker` 一个 Loop，`preprocessing` 和 `decode` 都是很轻的 CPU 工作，所以抢 GIL 和一起崩溃的代价可以接受，换来的是没有序列化。

**一个 Stage 多个进程。** `thinker` 一张卡放不下或跑得太慢时，把权重切开，GPU 0 和 GPU 1 各起一个进程各持一部分（张量并行的切法见 [nano-vllm 第 2 章](../inference/nano-vllm/02-model.md)）。从流水线的角度看它仍然是一个 Stage。

## 三类调度器

7 个 Stage 不共用一个调度器，**因为它们在两次调用之间要记住的东西不同**：有的什么都不记，有的记一份每步增长的 KV Cache，有的记一个还没到齐的请求的若干片段。按这一点分成三类：

| 类型 | 两次调用之间保存什么 | 调度器（SGLang-Omni 类名） | 用在哪些 Stage |
| --- | --- | --- | --- |
| One Pass | 什么都不保存：请求一次性完整到达，跑一次就结束 | `SimpleScheduler` | `preprocessing`、`image_encoder`、`audio_encoder` |
| Loop | 每个请求的 KV Cache（每步增长）和正在运行的 Batch | `thinker`：`OmniScheduler`，复用 SGLang 原有的循环；`talker_ar`：`QwenTalkerScheduler`，SGLang 的循环加一行 Ready Check | `thinker`、`talker_ar` |
| 流式（Streaming） | 每个请求已经收到的片段，攒够了才能处理 | 每个 Stage 各写一个：`StreamingDetokenizeScheduler`、`Code2WavScheduler` | `decode`、`code2wav` |

![三栏：one pass、a loop、streaming，各写出两次调用之间保存什么、用在哪些 Stage](../assets/omni-scheduler-kinds.png)

图：三类调度器并排。左栏 One Pass（`SimpleScheduler`）：输入 → 运行 → 结果，什么都不保存。中栏 Loop（SGLang 自己的调度器）：step 1 到 step 4 下面的蓝色方块一步比一步多，表示 KV Cache 每步增长。右栏流式（每个 Stage 自己写）：编号 1、2、3 的片段陆续到达，先放进虚线框攒着，够了才输出。图中间那句话是分类的理由：围绕 KV Cache 设计的调度器，对编码器来说无事可做，也没有办法等待片段。

### One Pass：SimpleScheduler

SGLang 的调度循环（[推理部分第 4 章](../inference/04-continuous-batching.md#调度循环)）每一轮有 6 步。`SimpleScheduler` 逐行对照如下：

| SGLang 的循环 | 作用 | `SimpleScheduler` |
| --- | --- | --- |
| `recv_requests` | 从 inbox 取出新请求，变成 `Req` 对象 | 保留：取出 inbox 里已有的请求，最多 32 个 |
| `get_next_batch_to_run` | 决定这一轮做 Prefill 还是 Decode，KV 池还有没有空间 | 不需要：每个请求都是新来的，跑完这一次就结束 |
| `ScheduleBatch` → Tensor | 准备 Token ID、位置、KV 页表 | 简化：把输入拼成一个 Batch，没有位置和页表 |
| `ModelRunner.forward` | Embedding → 32 层 → Logits | 保留：把编码器跑一次 |
| `Sampler` | 从 Logits 采样出 Token | 不需要：编码器输出 Embedding，没有东西要采样 |
| `process_batch_result` | 追加 Token、判断是否结束、发送 | 简化：每个结果放进 outbox，全部完成 |

![左列 SGLang 循环的 6 行，右列 SimpleScheduler 的对应做法，其中两行是虚线框的 not needed](../assets/omni-simple-scheduler-vs-sglang.png)

图：左列是 SGLang 的循环，标题下写着它要保存等待和运行列表、KV 页、Radix Tree；右列是 `SimpleScheduler`，什么都不保存。实线箭头是保留或简化的步骤，右列两个虚线框是不需要的步骤（`get_next_batch_to_run` 和 `Sampler`）。图下两行注释：编码器把已经在等的请求凑成一批，最多 32 个，默认不再等更多；编码器还按输入的哈希缓存最近的结果，但这写在编码器自己的代码里，不属于调度器。

左边复杂的原因是请求会停在一半：一个请求要跑很多步，所以需要 Waiting 和 Running 两个队列、分页的 KV Cache（[推理部分第 3 章](../inference/03-paged-attention.md)）、前缀复用用的 Radix Tree（[推理部分第 5 章](../inference/05-prefix-cache.md#sglang-的-radixattention)），每一步还要判断显存够不够、谁该结束。编码器的请求一次跑完，这些都不需要，循环可以写成：

```python
while True:
    reqs = inbox.take_waiting(max_n=32)   # 已经在等的全部取走，最多 32 个，不额外等
    batch = stack(reqs)                    # 把输入拼成一个 Batch
    outs = encoder(batch)                  # 跑一次
    for r, o in zip(reqs, outs):
        outbox.put(r.id, o)                # 每个结果都直接完成，发给下游
```

这是示意代码，不是 SGLang-Omni 源码。两个设计选择：

1. **最多 32 个，默认不等。** 多等一会儿能凑出更大的 Batch，GPU 利用率更高，但每个请求都多等这段时间。编码器在首 Token 延迟的关键路径上（`thinker` 的 Prefill 要等 4、5 号边的 Embedding 到齐），所以默认有多少跑多少。
2. **按输入哈希缓存结果。** 同一张图或同一段音频再次出现时（例如多轮对话里反复引用），直接复用算好的 Embedding。缓存在编码器代码里，调度器层面仍然什么都不保存。

### Loop：get_next_batch_to_run

`thinker` 的 `OmniScheduler` 直接复用 SGLang 的循环。One Pass 不需要的 `get_next_batch_to_run`，在这里每一轮要回答两个问题：

1. **这一轮跑 Prefill 还是 Decode？** Prefill 是新请求的第一次 Forward，算完整段 Prompt、建好 KV Cache、生成第 1 个 Token；Decode 是运行中的请求再写 1 个 Token，读取之前的 KV Cache（[推理部分第 1 章](../inference/01-basics.md#prefilldecode-与-kv-cache)）。新请求随时会到，旧请求都写到一半，每轮都要决定先照顾谁。
2. **KV 池还有没有空间？** 新请求 Prefill 前要确认 KV 池放得下整段 Prompt；运行中的请求每 Decode 一步 KV Cache 都会变大，池子快满时要把一部分请求退回等待队列（SGLang 里叫 Retract，即[推理部分第 3 章](../inference/03-paged-attention.md#显存不足时的抢占)的抢占），腾出显存。

```python
def get_next_batch_to_run():
    if waiting and kv_pool.fits(waiting):      # 有新请求在排队，且 KV 池放得下它们的 Prompt
        return prefill_batch(waiting)
    if running:
        if kv_pool.nearly_full():
            retract(some_of(running))          # 把一部分请求退回等待队列
        return decode_batch(running)
```

这是对 SGLang 默认策略的概括（新请求能放下就先做 Prefill，否则让运行中的请求 Decode；Prefill 单独占一步，见[推理部分第 4 章](../inference/04-continuous-batching.md#混排的代价长-prefill-拖慢所有人)），不是逐字源码。编码器没有这两个问题：它只有「跑一次」一种操作，也不保存 KV Cache，所以图里这一行标为不需要。

### Ready Check：talker_ar 的调度循环

`talker_ar` 的 `QwenTalkerScheduler` 也照搬 SGLang 的循环，只多了一步 Ready Check。原因是 Thinker 和 Talker 下一步输入的来源不同：

| | 下一步的输入 | 是否一定已经就绪 |
| --- | --- | --- |
| Thinker | 自己上一步的输出 | 是：上一步算完就有 |
| Talker | 自己上一步生成的 Codec 帧 | 是 |
| | `thinker` 送来的下一个 Token 的向量（7 号边） | 不一定：来自另一个 Stage，经 inbox 送达，可能还没到 |

Talker 边读 Thinker 的输出边生成语音。所以每次 Decode 前先检查：**Batch 里每个请求的下一个 Token 都到了吗？都到了就跑；有一个没到，整个 Batch 就等着。**

### 流式：decode 与 code2wav

流式 Stage 要攒片段，原因各不相同，所以每个 Stage 各写一个调度器：

- **`decode`（`StreamingDetokenizeScheduler`）**：一个汉字可能被切成好几个 Token，只收到一部分时拼不出完整的字，要等后面的 Token 到齐再输出。
- **`code2wav`（`Code2WavScheduler`）**：要攒够若干帧才能合成一段波形（8 号边：每 10 帧一次），下一小节展开。

`decode` 调度器的内部实现这里不展开。

### code2wav：每 10 帧一块，带 25 帧左上下文

Code2Wav 是 One Pass 模型（[第 3 章](03-speech-output.md#三个模型的分工)），如果等 `talker_ar` 生成完整段回答的全部帧再调用一次，用户要等整段语音生成完才听到第一个声音：一段 10 秒的回答是 10 ÷ 0.08 = 125 帧，Talker 按实时速度（每帧不超过 80 ms）生成也要约 10 s。所以 `code2wav` 是流式的：每攒够 N 帧新帧就调用一次，输出这 N 帧对应的波形。衡量这条音频流的指标有两个：

1. **首个声音多快出来（Time to First Audio）**：`code2wav` 第一次调用要等 Talker 先生成 N 帧。
2. **中途有没有断（Gap）**：每块 N 帧的语音能播 N × 80 ms，下一块必须在这段时间内送到，否则播放出现空白。

**每块的大小 N 是这两者和 GPU 开销之间的取舍。** N 小，首个声音来得早，但 `code2wav` 调用得更频繁，每次调用的固定开销（发消息、Kernel 启动、播放端调度）更多，而且下面会看到，每帧被重复解码的次数也更多。N 大则相反。SGLang-Omni 取 N = 10，即 10 × 80 ms = 800 ms 语音一块（8 号边）。

**左上下文。** 每块不是只把 N 帧新帧送进 Code2Wav，还要带上它之前的若干帧。Code2Wav 里有卷积层，一帧的输出波形依赖它之前的帧；新块的开头如果看不到前面的帧，和上一块的波形接不上。带进来的旧帧只作为输入，它们对应的输出丢弃，只保留新帧的波形。旧帧最多带 25 帧（配置里的 `left_context_size = 25`，25 × 80 ms = 2 s）：卷积只能看到有限远的过去，更早的帧对当前波形几乎没有影响，多带只是多算。

| 窗口 | 左上下文（旧帧） | 新帧 | 这次解码的帧数 |
| --- | --- | --- | --- |
| 1 | 0（前面没有帧） | 10 | 10 |
| 2 | 10 | 10 | 20 |
| 3 | 20 | 10 | 30 |
| 4 | 25（上限） | 10 | 35 |
| 5 及以后 | 25 | 10 | 35 |

![6 个窗口沿帧轴排开，每行左边斜线段是左上下文，右边蓝段是新的 10 帧](../assets/omni-code2wav-windows-light.svg#only-light)
![6 个窗口沿帧轴排开，每行左边斜线段是左上下文，右边蓝段是新的 10 帧](../assets/omni-code2wav-windows-dark.svg#only-dark)

图：横轴是帧号（下方第二行换算成时间，一帧 80 ms），每一行是一次 `code2wav` 调用。蓝段是这次新发出的 10 帧，斜线段是一起送进去的左上下文。窗口 1–3 的上下文是前面全部的帧（0、10、20 帧）；从窗口 4 起上下文封顶在 25 帧，左端开始右移，每次解码 25 + 10 = 35 帧。由本节的规则画出，脚本见 `content/assets/src/omni_figures.py`。

稳定之后，每次调用解码 25 + N 帧、产出 N 帧，**平均每帧被解码 (25 + N) ÷ N 次**。N = 10 时是 (25 + 10) ÷ 10 = 3.5 次：每帧作为新帧解码 1 次，之后作为左上下文出现在后面 25 ÷ 10 = 2.5 个窗口里。不流式（整段一次解码）时每帧只解码 1 次。

| 每块新帧数 N | 攒够一块的语音时长 | 每帧解码次数 (25 + N) ÷ N |
| --- | --- | --- |
| 1 | 80 ms | 26 |
| 5 | 400 ms | 6 |
| 10 | 800 ms | 3.5 |
| 20 | 1600 ms | 2.25 |
| 不流式 | 整段 | 1 |

![柱状图：N = 1、2、5、10、20、40 和不流式时，每帧平均被解码的次数](../assets/omni-code2wav-decode-count-light.svg#only-light)
![柱状图：N = 1、2、5、10、20、40 和不流式时，每帧平均被解码的次数](../assets/omni-code2wav-decode-count-dark.svg#only-dark)

图：纵轴是每帧平均被解码的次数 (25 + N) ÷ N，越低 GPU 的活越少；横轴下第二行是攒够一块要等的语音时长 N × 80 ms。N 从 10 降到 1，首块的等待从 800 ms 降到 80 ms，Code2Wav 的计算量变成 26 ÷ 3.5 ≈ 7.4 倍。蓝柱是 SGLang-Omni 的取值。

本节的 N = 10、`left_context_size = 25` 和「两个指标」来自作者的 SGLang-Omni 笔记，没有核对源码；Code2Wav 单次调用的实测耗时材料里没有，所以这里不判断 N = 10 时会不会出现 Gap。

## GPU 放置：talker_ar 要不要独占一张卡

语音模式默认的放置（见上面 7 个 Stage 的图）：

| 设备 | Stage |
| --- | --- |
| CPU | `preprocessing`、`decode` |
| GPU 0 | `image_encoder`、`audio_encoder`、`thinker`、`code2wav` |
| GPU 1 | `talker_ar` |

`talker_ar` 对延迟最敏感：它每帧的预算是 80 ms（Talker 1 步 + MTP 15 步，[第 3 章](03-speech-output.md#每秒要跑多少步)），超了播放就会断。让它独占一张卡有两个好处：GPU 0 的显存留给 `thinker`，`talker_ar` 的每一步也不被 `thinker` 打扰。下面先算显存，再看不独占时的代价。

### 显存账

各 Stage 的模型都按 BF16 存，每个参数 2 Bytes。`thinker` 不生成 Codec 编号，它输出文字和每个 Token 的向量；每帧的 16 个编号全部由 `talker_ar` 生成（Talker 出第 1 个，MTP 出其余 15 个，见[第 3 章](03-speech-output.md#一帧--16-个编号)），`code2wav` 把编号变成波形。

| 模型 | 参数量 | BF16 权重 | 默认放在 |
| --- | --- | --- | --- |
| Thinker | 30.5B | 30.5B × 2 B = 61.0 GB | GPU 0 |
| 两个编码器（图像、音频） | 0.65B + 0.54B = 1.19B | 1.19B × 2 B ≈ 2.4 GB | GPU 0 |
| Code2Wav | 0.22B | 0.22B × 2 B = 0.44 GB | GPU 0 |
| Talker + MTP（Code Predictor） | 3.3B | 3.3B × 2 B = 6.6 GB | GPU 1 |

- GPU 0：61.0 + 2.38 + 0.44 ≈ 63.8 GB。
- GPU 1：6.6 GB。

参数量出自作者材料，材料没有注明 0.65B 和 0.54B 分别是哪个编码器。这里只算权重，不含 KV Cache 和激活。

### speech-colocated：只用一张卡

speech-colocated 是语音模式的单卡布局：所有用 GPU 的 Stage 都放在 GPU 0 上。和默认布局相比只有一处变化，**`talker_ar` 从 GPU 1 挪到 GPU 0**，其余 Stage 的位置不变。GPU 0 的权重变成 63.8 + 6.6 = 70.4 GB。

![堆叠条形图：默认布局 GPU 0 为 63.8 GB、GPU 1 为 6.6 GB；colocated 布局 GPU 0 为 70.4 GB、GPU 1 空闲](../assets/omni-gpu-memory-light.svg#only-light)
![堆叠条形图：默认布局 GPU 0 为 63.8 GB、GPU 1 为 6.6 GB；colocated 布局 GPU 0 为 70.4 GB、GPU 1 空闲](../assets/omni-gpu-memory-dark.svg#only-dark)

图：每根条是一张卡上的 BF16 权重，按模型分段：橙色 Thinker，青色两个编码器，黄色 Code2Wav（0.44 GB，很窄），蓝色 Talker + MTP。上面两根是默认布局，下面两根是 speech-colocated。虚线是 80 GiB ≈ 86 GB 的卡容量，按全书默认的 H100 80 GB 画，作者材料没有写卡型。照这个容量，GPU 0 留给 KV Cache 和激活的空间从约 86 − 63.8 ≈ 22 GB 降到约 86 − 70.4 ≈ 16 GB。

### 同一张卡不等于同一个进程

colocated 只是让 `talker_ar` 和 `thinker` 共用一张 GPU，**每个 Stage 仍然是独立的进程**（[一个 Stage 一个进程](#stage-与进程)的布局不变）。所以 7 号边（`thinker` → `talker_ar`）和 8 号边（`talker_ar` → `code2wav`）仍然走 CUDA IPC，只是不再跨卡。CUDA IPC 是 CUDA 提供的跨进程共享显存的机制：一个进程把一块显存的句柄交给另一个进程，后者直接读这块显存，数据不经过 CPU。两个 Stage 在同一个进程里时才能直接传 Python 对象引用；colocated 不改变这一点。边的传输方式出自作者材料，没有核对源码。

### 显存够，为什么还不能同时跑

speech-colocated 放弃了独占卡的两个好处，换来少用一张卡。显存上 70.4 GB 放得下，代价在算力上：**显存够只保证两个模型都能放在卡上，不保证它们能同时计算。**

GPU 有两种资源。显存放权重和 KV Cache，两个模型的权重可以同时摆在 GPU 0 上。计算由 SM（Streaming Multiprocessor，GPU 上执行 Kernel 的计算单元，H100 SXM 有 132 个）完成，一个 Kernel 启动后被分到这些 SM 上执行。`thinker` 和 `talker_ar` 抢的是 SM：

1. **不同进程默认分时使用 GPU。** 在没有开启 MPS（Multi-Process Service，NVIDIA 让多个进程的 Kernel 同时在一张卡上运行的服务）的默认情况下，GPU 在进程之间轮流切换，同一时刻只执行其中一个进程的 Kernel。
2. **即使允许并发，也挤不进去。** `thinker` 的一个大 Kernel 能占满几乎所有 SM，`talker_ar` 的 Kernel 要排在后面，等 SM 空出来。

两边的工作量差得很多。Talker 每一步只激活约 0.3B 参数（Talker 是 MoE，数字出自作者材料），再加一个很小的 MTP；Thinker 是 30B 的 MoE（Qwen3-Omni-30B-A3B，每个 Token 激活约 3B），Batch 更大，有时还要对很长的多模态输入做 Prefill（例如[第 2 章](02-audio-input.md#图片的-prefill-成本由-max_pixels-控制)里一张 1792×1792 的图就是 3136 个 Token）。而且两者都不空闲：作者材料给出 `talker_ar` 独占一张卡时 GPU 有 86% 的时间在忙，`thinker` 也一直有活，两者对同一张卡的需求加起来远超 100%。**一个很小的活排在一个很大的活后面，等待的时间远长于计算的时间。**

![两组时间线：上面 talker 和 thinker 同卡，talker 每一步前都要等 GPU 0 上的 Stage，2.7 s 跑完；下面 talker 独占 GPU 1，一步接一步，1.4 s 跑完](../assets/omni-talker-colocation-light.svg#only-light)
![两组时间线：上面 talker 和 thinker 同卡，talker 每一步前都要等 GPU 0 上的 Stage，2.7 s 跑完；下面 talker 独占 GPU 1，一步接一步，1.4 s 跑完](../assets/omni-talker-colocation-dark.svg#only-dark)

图：时间从左到右。上组是 speech-colocated：GPU 0 上橙色（`thinker` 等 Stage 在跑）和蓝色（`talker_ar` 在跑）交替，`talker_ar` 那一行的斜线段是它排队等 GPU 的时间，同一段 Talker 工作 2.7 s 才完成。下组是默认布局：GPU 0 被 `thinker` 等 Stage 占满，`talker_ar` 在 GPU 1 上一步接一步地跑，1.4 s 完成。两个总时长来自作者材料；块的个数和长度是示意，忙闲比例按 86% 画。

| 布局 | 这段 Talker 工作的完成时间 | 差别 |
| --- | --- | --- |
| speech-colocated（和 `thinker` 同卡） | 2.7 s | 多出的时间主要是等 `thinker` 的 Kernel |
| 默认（独占 GPU 1） | 1.4 s | (2.7 − 1.4) ÷ 2.7 ≈ 48%，早约一半 |

作者材料原图标的是「早 46%」，按取整后的 2.7 s 和 1.4 s 算是 48%，差别应来自未取整的原始时间。材料没有写这段 Talker 工作是多长的语音、在什么硬件和负载下测得，所以不能直接和每帧 80 ms 的预算比较。

## 小结

- 一个模型的调用方式（One Pass、Loop、流式）决定它在两次调用之间要保存什么，进而决定用哪类调度器。
- SGLang-Omni 把 Qwen3-Omni 语音模式切成 7 个 Stage，每个 Loop 一个 Stage，MTP 和 Talker 同在 `talker_ar`；Stage 之间只通过 inbox / outbox 传递数据，所以同一个请求可以同时在多个 Stage 里，首包不用等 Thinker 写完。
- Stage 和进程是两回事：默认一个 Stage 一个进程，避开 GIL；纯文本模式合进一个进程；张量并行时一个 Stage 跨多个进程。
- `code2wav` 每 10 帧（800 ms）调用一次，带最多 25 帧左上下文，每帧平均解码 3.5 次。
- 默认布局 GPU 0 放 63.8 GB 权重、GPU 1 只放 6.6 GB 的 `talker_ar`。挪到同一张卡显存放得下（70.4 GB），但 `talker_ar` 要排队等 `thinker` 的 Kernel，同一段工作从 1.4 s 变成 2.7 s。

这一章的流水线都从一个完整的请求开始：用户说完话，`preprocessing` 才拿到整段音频（2 号边每请求只传一次）。「说完」由谁判断、判断错了会怎样，以及模型能不能边说边听，见[第 5 章](05-full-duplex.md)。

## 参考资料

- 作者阅读 SGLang-Omni 时的笔记与配图：Stage / runtime / scheduler 线程结构、7 个 Stage 与 GPU 放置、调度器类名、`SimpleScheduler` 的 Batch 上限 32。版本未记录，未逐行核对源码。
- 作者的 SGLang-Omni 笔记（第二版）：各模型参数量、speech-colocated 布局、7 号和 8 号边走 CUDA IPC、Talker 同卡 2.7 s / 独占 1.4 s 与 86% 忙碌比例、`code2wav` 的 10 帧一块与 `left_context_size = 25`。未核对源码，测量条件未记录。
- Hugging Face Transformers，`qwen3_omni_moe` 实现：Thinker / Talker / MTP / Code2Wav 的分工与每帧 16 个编号，见[第 3 章参考资料](03-speech-output.md#参考资料)。
- NVIDIA，[Multi-Process Service 文档](https://docs.nvidia.com/deploy/mps/index.html)：多个进程默认分时使用 GPU，MPS 让它们的 Kernel 并发执行。
