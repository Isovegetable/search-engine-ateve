# Ateve 自建集模型对比

同一份自建测试集，638 道题、6,173 条有标注候选。所有模型使用相同的 nDCG@10 评分规则。原始排序基线为 66.20。

| 排名 | 模型 | nDCG@10 × 100 | 逐题预测 |
| ---: | --- | ---: | --- |
| 1 | GPT-6.2 Astra Max (P0) | **89.66** | [TSV.GZ](../predictions/ateve/ateve-astra-max-p0-v1/gpt-6.2-astra-max-p0.tsv.gz) |
| 2 | Qwen4-35B-A3B-FP8 | 86.71 | [TSV.GZ](../predictions/qwen4-fp8-a10/ateve-listwise.tsv.gz) |
| 3 | Qwen3 8B | 82.73 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/qwen3_8b.tsv.gz) |
| 4 | Jina v3 | 82.11 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/jina_v3.tsv.gz) |
| 5 | Jina v3.5 | 81.95 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/jina_v35.tsv.gz) |
| 6 | Qwen3 4B | 81.02 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/qwen3_4b.tsv.gz) |
| 7 | Jina v2 | 80.60 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/jina_v2.tsv.gz) |
| 8 | BGE v2-m3 | 80.56 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/bge_v2_m3.tsv.gz) |
| 9 | mxbai Large v2 | 80.32 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/mxbai_large_v2.tsv.gz) |
| 10 | Qwen3 0.6B | 78.80 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/qwen3_06b.tsv.gz) |
| 11 | mxbai Base v2 | 78.80 | [TSV.GZ](../predictions/ateve/local-nine-mps-v1/mxbai_base_v2.tsv.gz) |

排名按未舍入分数计算。逐题预测沿用测试集已有的哈希 ID，名次从 1 开始。GPT 和 Qwen4 导出排序结果。其余九个模型的文件也含相关性分数。

[机器可读汇总](ateve-model-comparison.json) · [GPT P0 指标及预测文件校验值](../predictions/ateve/ateve-astra-max-p0-v1/manifest.json)
