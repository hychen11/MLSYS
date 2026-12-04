# 音频输入与占位 Token

一段 30 秒的语音以 16 kHz 采样，是 480,000 个采样点；交给 Thinker 时只剩 390 个 Token。这一章讲这 390 是怎么算出来的，以及为什么图片和音频的 Token 数都能在编码器运行之前算好。

本章代码行为以 Hugging Face Transformers 的 `qwen3_omni_moe` 实现为准（见文末参考资料）。

## 从采样点到 Token

一个采样点（Sample）是对声波高度的一次读数。按 SGLang-Omni 服务 Qwen3-Omni 时的配置，输入音频每秒 16,000 个采样点，输出语音每秒 24,000 个（输出端见[第 3 章](03-speech-output.md)）。

| 阶段 | 每秒多少个 | 怎么来的 |
| --- | --- | --- |
| 采样点 | 16,000 | 输入采样率 16 kHz |
| Mel 帧 | 100 | 每 10 ms 一帧，16,000 × 0.01 = 160 个采样点一帧；每帧 128 维 |
| 编码器输出（Token） | 13 | 三层 stride-2 卷积，8 倍下采样，向上取整 |

1. 音频先转成 Mel 频谱，10 ms 一帧，也就是每秒 100 帧。
2. 音频编码器 AuT 用三层 stride-2 卷积做 8 倍下采样，100 ÷ 8 = 12.5，即约 12.5 Hz，每 80 ms 一个位置。
3. 实现上按 100 帧（1 秒）切块。每块经过 100 → 50 → 25 → **13**，每层都向上取整，所以是「每 100 帧 13 个」，不是严格的 12.5 个。
4. 不足一块的余数单独走一遍这三层卷积。

```python
def audio_tokens(n_frames):          # n_frames = 秒数 × 100
    full, rem = divmod(n_frames, 100)
    r = rem
    for _ in range(3):               # 三层 stride-2 卷积，向上取整
        r = (r - 1) // 2 + 1
    return full * 13 + r
```

这和 Transformers 里的 `_get_feat_extract_output_lengths` 是同一个算式。

> **例子**：30 秒音频 = 3000 帧，正好 30 块，30 × 13 = 390 个 Token。2.5 秒音频 = 250 帧，2 个整块加 50 帧余数；余数走 50 → 25 → 13 → 7，共 2 × 13 + 7 = 33 个 Token。

## 占位 Token 数在编码器之前就确定

图片的 Token 数只依赖宽高（[第 1 章](01-image-input.md#784--2048哪个固定哪个会变)：(高 ÷ 32) × (宽 ÷ 32)），音频的 Token 数只依赖帧数（上一节的 `audio_tokens`）。这些都是元数据，不用跑编码器就能算出 N。

- Processor 先在 Prompt 里放 N 个占位 Token（`<|image_pad|>` / `<|audio_pad|>`），所以 Prompt 的总长度在一开始就确定了。
- 编码器跑完后，再把 N 个 Embedding 填到这些占位位置上（图示见[第 1 章](01-image-input.md#图片向量怎么进入-llm)）。
- 这样调度器在编码器还没跑时，就能按 Prompt 总长度做 KV Cache 预算（见 [PagedAttention](../inference/03-paged-attention.md)）和 Chunked Prefill 的切分（见 [Chunked Prefill](../inference/06-chunked-prefill.md)）。

## 图片的 Prefill 成本由 `max_pixels` 控制

对 LLM 来说，一个图片 Token 和一个文字 Token 的 Prefill 计算量一样。图片的 Token 数和面积成正比，也就是随边长的平方增长，一张高分辨率大图的 Prefill 成本可能比一大段文字还高。

| 输入 | 交给 LLM 的 Token | 编码器处理的单元 |
| --- | --- | --- |
| 896×896 图片 | 784 | 3136 个 Patch |
| 1792×1792 图片 | (1792 ÷ 32)² = 3136 | 12,544 个 Patch |
| 30 秒音频 | 390 | 3000 个 Mel 帧 |

边长翻倍，LLM 侧的 Token 数从 784 变成 3136，是 4 倍；ViT 侧的序列从 3136 变成 12,544，ViT 对每张图做全图 Attention，这部分计算量随序列长度平方增长，是 16 倍。`max_pixels` 限制了预处理后图片的最大面积，实际上就是控制多模态 Prefill 成本的一个参数。

输入端到此为止：图片和音频都变成了 2048 维的向量，和文字一起由 Thinker 处理。下一章讲输出端：Thinker 决定说什么之后，语音怎么一帧一帧生成出来。

## 参考资料

- Hugging Face Transformers，[`modeling_qwen3_omni_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py)：`_get_feat_extract_output_lengths`、`Qwen3OmniMoeAudioEncoder`
- Hugging Face Transformers，[`configuration_qwen3_omni_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/configuration_qwen3_omni_moe.py)：`num_mel_bins = 128`
- Hugging Face Transformers，[`processing_qwen3_omni_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/processing_qwen3_omni_moe.py)：`sampling_rate = 16000`
