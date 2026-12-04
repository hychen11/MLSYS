# 图像输入：Patch 合并与 784×2048

一张 896×896 的图片交给 Qwen3-Omni 的 LLM（Thinker）时，形状是 784 × 2048。ViT 却是按 3136 个 Patch 算的：LLM 看到的序列长度只有 ViT 的 1/4。这一章回答三个问题：784 和 2048 各从哪来、图像编码路上每个模块负责什么、3136 个 Patch 怎么合并成 784 个 Token。

本章数字对应 Qwen3-Omni-30B-A3B（Thinker hidden size 2048），代码以 Hugging Face Transformers 的 `qwen3_omni_moe` 实现为准（见文末参考资料）。

## 先看全程

```text
原图                3 × 896 × 896     RGB 三个通道
  │ 切成 16×16 的 Patch
  ▼
Patch               3136 × 1536
  │ 线性层 1536 → 1152（Patch Embedding）
  ▼
ViT 输入            3136 × 1152
  │ 27 层 Transformer
  ▼
ViT 输出            3136 × 1152
  │ 每 4 行拼成 1 行（2×2 合并）
  ▼
                     784 × 4608
  │ MLP 4608 → 4608 → 2048（Merger）
  ▼
交给 LLM             784 × 2048
```

每一步的数字从哪来：

- **3136**：896 ÷ 16 = 56，每边 56 格，56 × 56 = 3136 个 Patch，每个 Patch 占一行。
- **1536**：一个 Patch 里原始数字的个数。16 × 16 像素 × 3 个颜色通道 × 2 帧 = 1536。`Conv3d` 在时间维上也切块（`temporal_patch_size = 2`），静态图片会被复制成 2 帧。
- **1152**：ViT 的 hidden size，由模型设计者决定，这个 ViT 沿用了 SigLIP-So400m 的尺寸。
- **4608**：4 个 Patch 拼在一起，1152 × 4 = 4608。
- **2048**：LLM（Thinker）的 hidden size，下一节解释。

ViT 和合并分开做，是因为两件事的要求相反。**ViT 要看得细，所以用 16×16 的小格子；交给 LLM 的 Token 要尽量少，所以在 ViT 之后再压缩 4 倍。** 经过 ViT 之后，相邻 4 格已经通过 Attention 交换过信息，内容有很多重复，这时合并损失很小。

## 784 × 2048：哪个固定，哪个会变

图片最终交给 LLM 的形状是「Token 数 × 维度」：784 随图片大小变，2048 固定不变。

- **2048 = LLM（Thinker）的 hidden size**。文字 Token 查表得到的向量也是 2048 维。图片向量要替换 Prompt 里的占位符、和文字排在同一个序列里，所以维度必须一致。换成 hidden size 为 4096 的 LLM，Merger 最后一层就输出 4096 维。
- **784 = (高 ÷ 32) × (宽 ÷ 32)**，其中 32 = Patch 边长 16 × 合并边长 2。896 ÷ 32 = 28，28 × 28 = 784。预处理有 `min_pixels` / `max_pixels` 上下限，Token 数不会无限大或无限小。

| 图片 | Patch 网格 | ViT 输入 / 输出 | 交给 LLM |
| --- | --- | --- | --- |
| 896×896 | 56×56 | 3136 × 1152 | 784 × 2048 |
| 448×448 | 28×28 | 784 × 1152 | 196 × 2048 |
| 1024×768 | 64×48 | 3072 × 1152 | 768 × 2048 |

行数（Token 数）由图片切成多少格决定；列数 1152（ViT 的 hidden size）和 2048（LLM 的 hidden size）由模型结构决定，换什么图都一样。

### 图片向量怎么进入 LLM

Processor 先在 Prompt 里放 784 个占位 Token（`<|image_pad|>`），前后各有一个图片起止标记。文字 Token 照常查 Embedding 表得到 2048 维向量；784 个占位位置则换成 Merger 的输出。整串向量送进 LLM 后，它分不出哪些来自查表、哪些来自 ViT。

![图片向量替换 Prompt 中的 784 个占位 Token，与文字向量拼成同一个序列](../assets/omni-image-placeholder.png)

占位 Token 的个数在 ViT 运行之前就能算出来，这对调度的影响见[第 2 章](02-audio-input.md#占位-token-数在编码器之前就确定)。

## 各模块分工：谁负责理解语义

语义主要由 ViT 的 27 层提取；切块后的第一步只是一个线性层，不是 MLP；Merger 的 MLP 负责压缩和映射，不负责提取语义。

| 模块 | 是什么 | 作用 | 形状（896×896） |
| --- | --- | --- | --- |
| Patch Embedding | 1 个线性层（代码里写成 `Conv3d`） | 用 1152 个模板给每个 16×16 Patch 打分，只能识别局部图案（边缘、颜色） | 3136 × 1536 → 3136 × 1152 |
| ViT | 27 层 Transformer | Patch 之间做 Attention，理解语义（如「这块是猫耳朵」） | 3136 × 1152 → 3136 × 1152 |
| Merger | LayerNorm + 2 层 MLP（即 Projector / Adapter） | 压缩：4 个相邻 Patch 合成 1 个；映射：从 ViT 的 1152 维空间映射到 LLM 的词向量空间 | 784 × 4608 → 784 × 2048 |

Patch Embedding 是一次矩阵乘法：

$$
(3136 \times 1536) \times (1536 \times 1152) = 3136 \times 1152
$$

`Conv3d` 的 Kernel 大小等于步长（2 × 16 × 16），每个 Patch 只被卷积一次，所以它等价于对每个 Patch 做同一个线性变换。1152 个输出通道就是 1152 个模板，每个 Patch 得到 1152 个分数。

Merger 的映射作用是让 LLM 拿到的图片向量和它平时读到的词向量在同一个空间里，这样它就能把这些向量当成「词」来处理。LLaVA 里的 Projector 也是同样的作用。

!!! note "这里不展开 DeepStack"
    Qwen3-Omni 的 ViT 还在第 8、16、24 层各接了一个额外的 Merger（`deepstack_visual_indexes`），把中间层特征送进 LLM 的浅层。这一章只讲主路径上的最后一个 Merger。

## 2×2 方块合并怎么做

合并的是图片里的 2×2 方块，不是一行里水平相邻的 4 个。「每 4 行合并」说的是 3136 × 1152 矩阵里的 4 行（每行是一个 Patch），不是图片里的 4 行像素。

1. 预处理时重排 Patch 顺序，让同一个 2×2 方块的 4 个 Patch 在序列里排在一起。
2. ViT 之后，序列里每 4 个连续向量就是一个方块，直接 reshape：(3136, 1152) → (784, 4608)。行数 ÷ 4，列数 × 4，数字总数不变（3136 × 1152 = 784 × 4608 = 3,612,672）。
3. 再过 Merger MLP：4608 → 4608 → 2048。

以 4×4 格的小图为例，格子里的数字是该 Patch 在序列中的编号：

```text
Qwen 实际顺序（采用）       普通逐行顺序（不采用）
 0  1 │ 4  5                0  1  2  3
 2  3 │ 6  7                4  5  6  7
──────┼──────               8  9 10 11
 8  9 │12 13               12 13 14 15
10 11 │14 15
```

左边的排法里，连续 4 个（0–3、4–7……）正好是一个方块；按右边的顺序，连续 4 个会是一条横线。

为什么用方块：

- 方块里的 4 个 Patch 上下左右都相邻，内容最相关，合并损失最小。
- 合并后仍是 28×28 的方形网格；按横条合并会变成 56 行 × 14 列，空间结构变形。
- 重排不影响 ViT：位置编码按每个 Patch 真实的 (行, 列) 计算并同样重排，Attention 只看位置编码，不看序列顺序。

### 编号规则：0–3、4–7……

第 k 个 2×2 方块占序列里的第 4k 到 4k+3 号，合并成第 k 个 Token。

- 方块内部：按左上、右上、左下、右下排列，第一个方块就是 0、1、2、3。
- 方块之间：从左到右、从上到下。编号 4 已经属于第二个方块。

```text
patch 0-3        → token 0
patch 4-7        → token 1
patch 8-11       → token 2
...
patch 3132-3135  → token 783
```

以 896×896 的图为例：一共 784 个方块，每行 28 个。Token k 位于第 `k // 28` 行、第 `k % 28` 列（行列都从 0 开始数）。例如 Token 29 就是第 1 行第 1 列的方块。

!!! abstract "速记"
    - 16×16 切块：为了看清细节，896×896 的图得到 3136 个 Patch。
    - ViT：把像素变成含义，形状不变（3136 × 1152）。
    - 2×2 方块合并 + MLP：Token 数压缩 4 倍，并映射到 LLM 的 2048 维（784 × 2048）。
    - 784 随图片大小变，2048 由 LLM 决定。

图片的 Token 数由宽高决定。音频的 Token 数由时长决定，规则不同：下一章讲音频怎么从每秒 100 帧 Mel 频谱变成每秒约 13 个 Token。

## 参考资料

- Hugging Face Transformers，[`modeling_qwen3_omni_moe.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py)：`Qwen3OmniMoeVisionPatchEmbed`、`Qwen3OmniMoeVisionPatchMerger`、`deepstack_visual_indexes`
- Hugging Face Transformers，[`image_processing_qwen2_vl.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py)：`min_pixels` / `max_pixels`、Patch 重排
