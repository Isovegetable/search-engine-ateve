# Ateve 自建测试集逐题预测

本次在 Apple M5 Metal 上完成九个模型。每个模型覆盖 638 道 Query 和 6,173 条有标注候选。
TSV 包含 Query ID、候选 ID、原始名次、重排名次和模型分数，名次从 1 开始。

[完整报告](../../../results/ateve-local-nine-mps-v1.md) · [机器可读指标及 SHA256](manifest.json)

| 模型 | nDCG@10 × 100 | 逐题预测 |
| --- | ---: | --- |
| qwen3_8b | 82.73 | [下载 TSV.GZ](qwen3_8b.tsv.gz) |
| jina_v3 | 82.11 | [下载 TSV.GZ](jina_v3.tsv.gz) |
| jina_v35 | 81.95 | [下载 TSV.GZ](jina_v35.tsv.gz) |
| qwen3_4b | 81.02 | [下载 TSV.GZ](qwen3_4b.tsv.gz) |
| jina_v2 | 80.60 | [下载 TSV.GZ](jina_v2.tsv.gz) |
| bge_v2_m3 | 80.56 | [下载 TSV.GZ](bge_v2_m3.tsv.gz) |
| mxbai_large_v2 | 80.32 | [下载 TSV.GZ](mxbai_large_v2.tsv.gz) |
| qwen3_06b | 78.80 | [下载 TSV.GZ](qwen3_06b.tsv.gz) |
| mxbai_base_v2 | 78.80 | [下载 TSV.GZ](mxbai_base_v2.tsv.gz) |
