# RTEB · Jina v2 · 四张 V100

对照 Jina v3.5 报告表 2 的 15 个公开任务。候选由同款 Jina v5 Text Small 重新召回，本轮使用独立生成的候选。nDCG@10 × 100 使用原始 Qrels。

| 任务 | Query | 候选 | 召回 | Jina v2 |
| --- | ---: | ---: | ---: | ---: |
| AILACasedocs | 50 | 5000 | 43.83 | 29.40 |
| AILAStatutes | 50 | 4100 | 52.63 | 25.45 |
| LegalSummarization | 284 | 28400 | 64.66 | 66.32 |
| LegalQuAD | 200 | 20000 | 63.66 | 51.65 |
| FinanceBenchRetrieval | 150 | 15000 | 80.76 | 75.35 |
| HC3FinanceRetrieval | 415 | 41500 | 62.13 | 49.35 |
| FinQARetrieval | 1138 | 113800 | 55.56 | 78.29 |
| ChatDoctorRetrieval | 5591 | 559100 | 71.16 | 61.42 |
| AppsRetrieval | 3765 | 376500 | 73.28 | 30.43 |
| DS1000Retrieval | 1998 | 199800 | 61.34 | 54.94 |
| HumanEvalRetrieval | 158 | 15800 | 96.08 | 68.80 |
| MBPPRetrieval | 974 | 97400 | 90.61 | 77.19 |
| WikiSQLRetrieval | 2048 | 204800 | 93.72 | 94.65 |
| FreshStackRetrieval | 672 | 67200 | 39.35 | 30.81 |
| CUREv1-en | 2000 | 200000 | 58.86 | 62.11 |
| CUREv1-es | 2000 | 200000 | 53.83 | 57.23 |
| CUREv1-fr | 2000 | 200000 | 52.15 | 56.07 |

已完成 17/17 个测试单元。
按 15 个公开任务等权平均（CUREv1 先按语言平均），nDCG@10 × 100 为 **56.83**。

## 核验与复现

- 召回基准为 **66.91**，重排结果为 **56.83**，均使用同一组候选与原始 Qrels 计算。全部 23,493 道题、2,348,400 条候选预测及逐题指标已重新核验。
- 四张 Tesla V100 使用 FP16。召回模型 `jinaai/jina-embeddings-v5-text-small` 固定在 `dd76d535f5447ca3897a9c893fb1e612ead98192`，重排模型 `jinaai/jina-reranker-v2-base-multilingual` 固定在 `9cfeff2df7d40d1b78e75e5e9cebec92a99813c9`。
- AILACasedocs、LegalQuAD 和 AppsRetrieval 的初始召回遇到 CUDA OOM，续跑使用 Volta 上的显存优化全注意力计算。模型权重和输入配置沿用初始运行，已完成的其他子集保留原结果。
- 各任务使用 Top-100，AILAStatutes 语料只有 82 篇，保留全部 82 篇。AppsRetrieval 的指标使用有官方判定的 3,765 道题。15 个任务等权汇总前，先对 CUREv1 的三种语言取平均。
