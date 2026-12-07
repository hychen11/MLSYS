# 语音输出：Talker 与 MTP

输出语音每秒 24,000 个采样点。如果模型一个一个地生成采样点，1 秒语音要跑 24,000 步，做不到实时。Qwen3-Omni 先把语音压成编号（Codec Code），模型只生成编号，最后由一个解码器把编号还原成波形。这一章讲编号是什么形状、由谁生成。

本章代码行为以 Hugging Face Transformers 的 `qwen3_omni_moe` 实现为准（见文末参考资料）。

## 三个模型的分工

| 模型 | 大小 | 做什么 | 代码里的类 |
| --- | --- | --- | --- |
| Thinker | 最大 | 决定说什么，输出文字 | `Qwen3OmniMoeThinkerForConditionalGeneration` |
| Talker | 中等 | 每一帧生成第 1 个编号 | `Qwen3OmniMoeTalkerForConditionalGeneration` |
| MTP（Code Predictor） | 很小 | 每一帧补齐剩下的 15 个编号 | `Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration` |
| Code2Wav | — | 把编号还原成 24 kHz 波形 | `Qwen3OmniMoeCode2Wav` |

前三个是自回归模型，Code2Wav 是一个卷积 + Transformer 的解码器，不做采样。

## 一帧 = 16 个编号

描述一帧声音一共要用 16 个编号，也就是下图里的 16 层。其中第 1 个由 Talker 生成，剩下 15 个由 Code Predictor（也就是 MTP）生成。16 是 Qwen3-Omni 这个 Codec 自己的设计（Code2Wav 配置里 `num_quantizers = 16`），换别的 Codec 层数会不一样。

![Talker 沿时间生成每帧第 1 层编号，MTP 补齐同一帧的其余 15 层](../assets/omni-talker-codebooks.png)

- **横向（时间）**：Talker 沿时间一帧一帧地生成第 1 层。
- **纵向（同一帧）**：Talker 每出一帧的第 1 个编号，Code Predictor 就以 Talker 最后一层的 Hidden State 和这个编号为输入，自回归地生成同一帧剩下的 15 个（`max_new_tokens = num_code_groups - 1`）。

帧率从 Code2Wav 的上采样倍数算出来：它的上采样系数是 8 × 5 × 4 × 3 × 2 × 2 = 1920，即一帧编号还原成 1920 个采样点。24,000 ÷ 1920 = 12.5，所以 1 秒语音约 12.5 帧，一帧 80 ms。

## 每秒要跑多少步

| 方案 | 每秒语音的生成步数 |
| --- | --- |
| 逐个生成采样点 | 24,000 |
| Talker 生成第 1 层 | 12.5（大模型） |
| Code Predictor 补齐其余层 | 12.5 × 15 = 187.5（小模型） |

16 个编号如果全由 Talker 生成，每秒要跑 12.5 × 16 = 200 步大模型；拆成两级后，大模型每秒只跑 12.5 步，其余 187.5 步落在很小的 Code Predictor 上。实时输出的要求是：Talker 一步加 Code Predictor 15 步，总时间不超过 80 ms。

这里只讲生成编号的结构；Talker 如何读取 Thinker 的输出这里不展开，Code2Wav 怎么分块流式解码见[第 4 章](04-serving-stages.md#code2wav每-10-帧一块带-25-帧左上下文)。

## 参考资料

- Hugging Face Transformers，[`modeling_qwen3_omni_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py)：Talker 的 `prepare_inputs_for_generation` 中调用 `code_predictor.generate`，`Qwen3OmniMoeCode2Wav`
- Hugging Face Transformers，[`configuration_qwen3_omni_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/configuration_qwen3_omni_moe.py)：`Qwen3OmniMoeCode2WavConfig` 的 `num_quantizers`、`upsample_rates`、`upsampling_ratios`
