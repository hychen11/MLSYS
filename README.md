# MLSys 笔记

LLM 推理系统、GPU 性能分析、CUDA 算子与模型量化的学习笔记。

在线阅读：<https://hychen11.github.io/MLSYS/>

## 仓库结构

```text
MLSYS/
├── content/            # 笔记正文（只放 Markdown 和图片）
│   ├── index.md        # 首页
│   ├── inference/      # LLM 推理
│   ├── omni/           # 多模态（Qwen3-Omni）
│   ├── performance/    # 性能分析
│   ├── cuda/           # CUDA 算子
│   ├── quantization/   # 量化
│   └── assets/         # 图片
├── web/                # 网站渲染（与内容无关）
│   ├── mkdocs.yml      # 站点配置、导航 nav
│   ├── requirements.txt
│   ├── theme/          # 自定义样式（stylesheets/）和脚本（javascripts/）
│   └── site/           # 构建产物（make build 生成，不提交）
└── Makefile
```

写笔记只需要动 `content/`；改外观只需要动 `web/`。

## 目录

- **LLM 推理**（`content/inference/`）：KV Cache 与性能指标、vLLM、PagedAttention、Continuous Batching、Prefix Cache、Chunked Prefill、图优化、投机解码、KV Cache 管理与 Cache-aware Routing、CPU 开销与 Overlap 调度，以及 nano-vllm 源码走读
- **多模态**（`content/omni/`）：Qwen3-Omni 的图像输入（Patch 合并、784×2048）、音频输入与占位 Token、语音输出（Talker 与 MTP）、SGLang-Omni 的服务化（Stage、进程与调度器、GPU 放置）、全双工对话
- **性能分析**（`content/performance/`）：Roofline 模型与 Nsight Compute
- **CUDA 算子**（`content/cuda/`）：Reduce 从 V0 到 V7 的优化、Shared Memory Bank Conflict
- **量化**（`content/quantization/`）：数值格式、量化基础、AWQ 与 SmoothQuant

## 本地预览

```bash
make install   # 创建 .venv 并安装依赖
make serve     # 打开 http://127.0.0.1:8000/MLSYS/
make build     # 严格模式构建到 web/site/
```

推送到 `main` 后，GitHub Actions（`.github/workflows/deploy.yml`）会自动构建并发布到 GitHub Pages。首次使用需要在仓库 **Settings → Pages → Build and deployment → Source** 中选择 **GitHub Actions**。

## 写作约定

写作规则、全书共用的数字、格式和检查流程见 [`AGENTS.md`](AGENTS.md)。
