---
hide:
  - navigation
  - toc
---

<!-- 章节卡片和 web/mkdocs.yml 的 nav、各分区 index.md、README 的目录是同一份清单，增删章节时一起改 -->

<div class="mls-hero" markdown>

<p class="mls-kicker">学习笔记</p>

# MLSys 笔记

LLM 推理系统、多模态模型、GPU 性能分析、CUDA 算子和模型量化。每个优化都从它要解决的那个数字讲起。

[从第 1 章开始](inference/01-basics.md){ .md-button .md-button--primary }
[先看 Roofline](performance/roofline.md){ .md-button }

</div>

## LLM 推理

<p class="mls-blurb">从一次推理慢在哪出发，每章解决上一章留下的问题。</p>

<div class="mls-cards">
<a class="mls-card" href="inference/01-basics/"><span class="mls-card__n">01</span><span class="mls-card__title">推理基础与性能指标</span><span class="mls-card__hook">推理慢在哪、怎么衡量</span></a>
<a class="mls-card" href="inference/02-vllm/"><span class="mls-card__n">02</span><span class="mls-card__title">vLLM 使用与核心能力</span><span class="mls-card__hook">先把 vLLM 跑起来</span></a>
<a class="mls-card" href="inference/03-paged-attention/"><span class="mls-card__n">03</span><span class="mls-card__title">PagedAttention</span><span class="mls-card__hook">KV Cache 的显存碎片</span></a>
<a class="mls-card" href="inference/04-continuous-batching/"><span class="mls-card__n">04</span><span class="mls-card__title">Continuous Batching</span><span class="mls-card__hook">多一个请求为什么几乎不变慢</span></a>
<a class="mls-card" href="inference/05-prefix-cache/"><span class="mls-card__n">05</span><span class="mls-card__title">Prefix Cache 与 RadixAttention</span><span class="mls-card__hook">同样的前缀只算一次</span></a>
<a class="mls-card" href="inference/06-chunked-prefill/"><span class="mls-card__n">06</span><span class="mls-card__title">Chunked Prefill 与 Token Budget</span><span class="mls-card__hook">长 Prefill 拖慢 Decode</span></a>
<a class="mls-card" href="inference/07-graph-optimization/"><span class="mls-card__n">07</span><span class="mls-card__title">Attention 后端与图优化</span><span class="mls-card__hook">GPU 在等 CPU 发 Kernel</span></a>
<a class="mls-card" href="inference/08-speculative-decoding/"><span class="mls-card__n">08</span><span class="mls-card__title">投机解码</span><span class="mls-card__hook">一步只出一个 Token</span></a>
<a class="mls-card" href="inference/09-cache-aware-routing/"><span class="mls-card__n">09</span><span class="mls-card__title">KV Cache 管理与 Cache-aware Routing</span><span class="mls-card__hook">多个实例之间的缓存命中</span></a>
<a class="mls-card" href="inference/10-cpu-overhead/"><span class="mls-card__n">10</span><span class="mls-card__title">CPU 开销：多进程与 Overlap 调度</span><span class="mls-card__hook">GPU 在等 Python</span></a>
</div>

## nano-vllm 源码走读

<p class="mls-blurb">用约 1200 行 Python 把上面的机制落到代码。</p>

<div class="mls-cards">
<a class="mls-card" href="inference/nano-vllm/01-engine/"><span class="mls-card__n">01</span><span class="mls-card__title">接口与引擎主循环</span><span class="mls-card__hook">LLMEngine 和 step() 循环</span></a>
<a class="mls-card" href="inference/nano-vllm/02-model/"><span class="mls-card__n">02</span><span class="mls-card__title">模型与核心算子</span><span class="mls-card__hook">Qwen3、张量并行、Attention、采样</span></a>
<a class="mls-card" href="inference/nano-vllm/03-runner/"><span class="mls-card__n">03</span><span class="mls-card__title">调度与 ModelRunner</span><span class="mls-card__hook">张量准备、KV 分配、CUDA Graph</span></a>
</div>

## 多模态：Qwen3-Omni

<p class="mls-blurb">图片、音频怎么变成 Token，语音怎么从 Token 生成出来，多个模型怎么拆成 Stage 一起服务。</p>

<div class="mls-cards">
<a class="mls-card" href="omni/01-image-input/"><span class="mls-card__n">01</span><span class="mls-card__title">图像输入</span><span class="mls-card__hook">3136 个 Patch 怎么变成 784 个 Token</span></a>
<a class="mls-card" href="omni/02-audio-input/"><span class="mls-card__n">02</span><span class="mls-card__title">音频输入与占位 Token</span><span class="mls-card__hook">每 100 帧 13 个 Token</span></a>
<a class="mls-card" href="omni/03-speech-output/"><span class="mls-card__n">03</span><span class="mls-card__title">语音输出：Talker 与 MTP</span><span class="mls-card__hook">一帧 16 个编号由谁生成</span></a>
<a class="mls-card" href="omni/04-serving-stages/"><span class="mls-card__n">04</span><span class="mls-card__title">服务化：Stage 与调度</span><span class="mls-card__hook">7 个 Stage、三类调度器、Talker 独占一张卡</span></a>
<a class="mls-card" href="omni/05-full-duplex/"><span class="mls-card__n">05</span><span class="mls-card__title">全双工：边说边听</span><span class="mls-card__hook">不靠 800 ms 静音判断轮次</span></a>
</div>

## 性能分析、CUDA 与量化

<p class="mls-blurb">可以独立阅读。</p>

<div class="mls-cards">
<a class="mls-card" href="performance/roofline/"><span class="mls-card__n">01</span><span class="mls-card__title">Roofline 与 Nsight</span><span class="mls-card__hook">Compute-bound 还是 Memory-bound</span></a>
<a class="mls-card" href="cuda/reduce/"><span class="mls-card__n">02</span><span class="mls-card__title">Reduce 优化 V0→V7</span><span class="mls-card__hook">从 15% 到 85% 的带宽利用率</span></a>
<a class="mls-card" href="cuda/shared-memory-bank/"><span class="mls-card__n">03</span><span class="mls-card__title">Shared Memory Bank Conflict</span><span class="mls-card__hook">32 个 Bank 怎么并行</span></a>
<a class="mls-card" href="quantization/basics/"><span class="mls-card__n">04</span><span class="mls-card__title">数值格式与量化基础</span><span class="mls-card__hook">W4A16、W8A8、AWQ、SmoothQuant</span></a>
</div>

!!! note "关于版本"
    vLLM、SGLang 等框架迭代很快。文中涉及的默认值、内部类名和代码路径以写作时阅读的版本为准，伪代码只还原主干逻辑，并非逐字源码。部署和调参请以所用版本的官方文档为准。
