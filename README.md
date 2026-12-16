# Search Engine · 重排评测与相关性标注

| 任务 | 入口 |
|---|---|
| 大模型标注数据准备与任务规划 | [数据协议与运行示例](docs/labeling.md) · [src/labeling](src/labeling) |
| 搜索重排与公开基准 | [评测模块](src/benchmark) · [模型适配器](src/rerankers) · [历史指标](benchmarks/results) |

业务数据放在本机的 `data/labeling/<版本>/`，任务计划和运行产物放在 `outputs/labeling/<版本>/`。两者均不进入 Git。当前标注入口只生成任务清单。

评测代码、固定模型配置和已验证的指标快照。历史实验使用 NVIDIA Tesla P100-SXM2-16GB。

## TREC DL19/20

[八模型两年完整指标](benchmarks/results/trec-dl19-20-eight-model-results.md) · [机器可读指标](benchmarks/results/metrics-snapshot.json) · [Jina v3.5 滑窗对照](benchmarks/results/jina-v35-dl19-p100-sliding-ab.md)

新增结果：[GPT‑6.2 Astra（medium）](benchmarks/results/codex-pro-astra-v1-results.md) · [Qwen3‑8B（V100 FP16）](benchmarks/results/official-v1-qwen3-8b-v100-results.md)。两者使用相同的 43 道 DL19 和 54 道 DL20 官方有标注题，每题保留完整候选。

[GPT‑6.2 Astra Medium、Astra Max 与 Sol Max 对比](benchmarks/results/gpt-6.2-trec-dl-comparison.md) · [下载 GPT‑6.2 系列和 Qwen3‑8B 的逐题预测](benchmarks/predictions/trec_dl/README.md)。

六个首轮模型按每年 200 道题推理。Jina v3 和 v3.5 推理官方 Qrels 对应的 43 道 DL19 题和 54 道 DL20 题。每题均保留原始候选。nDCG@10、MRR@10 和 MAP 已与 NIST trec_eval 对照。

将六个[官方 Passage Ranking 文件](https://microsoft.github.io/TREC-2020-Deep-Learning/#data)放到 `data/raw/trec_dl/2019-2020/`。评测入口按 [protocol.py](src/benchmark/trec_dl/protocol.py) 的 SHA-256 验证输入。从仓库根目录运行：

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.benchmark.trec_dl.run_trec_dl --config configs/trec_dl.yaml
```

首轮历史六模型入口为 `scripts/benchmark/launch_round.py`。与报告同口径的 Jina v3 独立入口为 `python -m src.benchmark.suite.jina_trec --year 2019 --physical 0`，DL20 的年份参数为 2020。固定版本在 `configs/models.yaml` 和各运行入口中。

## CoIR

一阶段用 `jinaai/jina-code-embeddings-0.5b` 做完整语料的余弦 Top-100 召回。二阶段只用 `jinaai/jina-reranker-v3.5` 重排。指标快照只列已完成的阶段，正式重排指标要求子集的全部 Test Query 完成。已知部分输入超出原模型限制或遇到设备显存限制，失败状态保留在运行日志中。

按 [CoIR 文件清单](benchmarks/manifests/coir-jina-code-v1-raw.json) 将 [CoIR 官方数据](https://huggingface.co/CoIR-Retrieval)放到 `data/raw/`，保留清单里的相对结构。召回模型需放到 `models/jina-code-embeddings-0.5b`，其中 `REVISION` 文件包含 `4db235132dafbe56a8b9c5f59b59795ecf58a4a7`。Jina v3.5 使用 revision `e8a93f33f0b22108f8c2364f8484ce3422552fbc`。用对应 revision 下载 Hugging Face snapshot，保留下载校验元数据。

从仓库根目录分别运行两个进程。两个命令使用相同的任务列表和状态目录，GPU UUID 由 `nvidia-smi --query-gpu=index,uuid --format=csv` 查询。

```sh
CUDA_VISIBLE_DEVICES="$EMBED_GPU_UUID" PYTHONPATH=. python scripts/benchmark/run_coir_jina.py --physical 0 --stage retrieve --state outputs/logs/coir/coir-jina-code-v35-v1/pipeline-v1 --catalog benchmarks/manifests/coir-jina-code-v1-raw.json --dataset cosqa
CUDA_VISIBLE_DEVICES="$RERANK_GPU_UUID" PYTHONPATH=. python scripts/benchmark/run_coir_jina.py --physical 1 --stage rerank --state outputs/logs/coir/coir-jina-code-v35-v1/pipeline-v1 --catalog benchmarks/manifests/coir-jina-code-v1-raw.json --dataset cosqa
```

## Ateve 自建测试集

[Qwen4‑35B‑A3B FP8 四卡 A10 结果](benchmarks/results/qwen4-fp8-a10-results.md) · [自建集及 TREC DL19/20 逐题预测](benchmarks/predictions/qwen4-fp8-a10/README.md)。

[Mac GPU 九模型评测报告](benchmarks/results/ateve-local-nine-mps-v1.md) · [逐题预测和机器可读指标](benchmarks/predictions/ateve/local-nine-mps-v1/README.md)。九个模型均覆盖 638 道题和 6,173 条有标注候选。

## 测试与数据

从根目录运行 `PYTHONPATH=. python -m pytest -q`。P100 依赖见 `requirements-p100.txt` 和 `requirements-models.txt`。此仓库包含结果与校验清单，原始数据、模型权重和逐候选预测由各自的数据存储保存。

[大模型标注实验汇总与抽样结果](src/labeling/results/2026-12-16/)（27B Pairwise 为重试中快照）。
