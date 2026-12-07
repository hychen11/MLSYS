# 多模态：Qwen3-Omni

Qwen3-Omni 能读图片、音频和文字，也能直接输出语音。文字部分和前面「LLM 推理」讲的一样；这一部分讲非文字的输入怎么变成 LLM 能读的 Token、语音怎么从 Token 生成出来，SGLang-Omni 怎么把这些模型拆成 Stage 同时运行，以及模型怎么边说边听。

| 章节 | 解决的问题 | 关键词 |
| --- | --- | --- |
| [1. 图像输入](01-image-input.md) | 一张图变成多少个 Token、每个模块做什么 | Patch Embedding、ViT、2×2 合并、Merger、784 × 2048 |
| [2. 音频输入与占位 Token](02-audio-input.md) | 一段音频变成多少个 Token、调度器怎么提前知道长度 | Mel 帧、AuT、每 100 帧 13 个、占位 Token、`max_pixels` |
| [3. 语音输出](03-speech-output.md) | 怎么不逐个采样点生成语音 | Thinker / Talker / MTP、16 层编号、12.5 帧/秒、Code2Wav |
| [4. 服务化：Stage、进程与调度](04-serving-stages.md) | 首包不等 Thinker 写完、Talker 每帧 80 ms 不被打断，各 Stage 用什么调度器，Talker 为什么独占一张卡 | One Pass / Loop、7 个 Stage、inbox / outbox、GIL、`SimpleScheduler`、Ready Check、Code2Wav 左上下文、显存账、speech-colocated、SM 分时 |
| [5. 全双工：边说边听](05-full-duplex.md) | VAD 按 800 ms 静音判断轮次，会抢答、会把附和当成打断 | Turn-based、VAD、Full Duplex、listen / speak、MiniCPM-o |

整体数据流：

```mermaid
flowchart LR
    I[图片] --> V[ViT + 2×2 合并] --> T
    A[音频] --> E[AuT 音频编码器] --> T
    X[文字] --> W[Embedding 查表] --> T
    T[Thinker] -->|文字| O1[文字输出]
    T --> K[Talker：每帧第 1 层编号]
    K --> M[MTP：补齐其余 15 层] --> C[Code2Wav] --> O2[24 kHz 语音]
```

本部分数字对应 Qwen3-Omni-30B-A3B（Thinker hidden size 2048），和「LLM 推理」部分默认的 8B 稠密模型不是同一个配置。
