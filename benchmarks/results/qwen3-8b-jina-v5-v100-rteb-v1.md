# RTEB · Qwen3-Reranker-8B · 四张 V100

北京时间 2026 年 12 月 12 日 06:59 完成 **17/17 个测试单元、23,493 道题、2,348,400 条候选预测**。
15 个任务等权宏平均 nDCG@10 × 100 从仅召回的 **66.91** 提升到重排后的 **80.35**。

- 重排使用 `Qwen/Qwen3-Reranker-8B`，revision `77d193c791ed757ca307ee72715aa132723da912`，FP16，输入上限 8,192 token。
- 召回复用 `jinaai/jina-embeddings-v5-text-small` 生成的固定候选，revision `dd76d535f5447ca3897a9c893fb1e612ead98192`。
- 四张 Tesla V100 分成两组，每组两张卡运行一个模型副本。
- 完成后逐题核对候选 ID 和分数有效性，使用原始 Qrels 重算每题 nDCG@10。
- DS1000 有一次显存不足，运行器缩小批次后重试成功，保留该题完整候选。
- CUREv1 的英语、西语和法语先等权平均，再和其他任务等权平均。

| 测试单元 | 题数 | 候选数 | 仅召回 | Qwen3 8B 重排 |
| --- | ---: | ---: | ---: | ---: |
| AILACasedocs | 50 | 5,000 | 43.83 | 51.47 |
| AILAStatutes | 50 | 4,100 | 52.63 | 90.98 |
| LegalSummarization | 284 | 28,400 | 64.66 | 72.43 |
| LegalQuAD | 200 | 20,000 | 63.66 | 91.65 |
| FinanceBenchRetrieval | 150 | 15,000 | 80.76 | 92.41 |
| HC3FinanceRetrieval | 415 | 41,500 | 62.13 | 69.24 |
| FinQARetrieval | 1,138 | 113,800 | 55.56 | 85.22 |
| ChatDoctorRetrieval | 5,591 | 559,100 | 71.16 | 77.44 |
| AppsRetrieval | 3,765 | 376,500 | 73.28 | 92.60 |
| DS1000Retrieval | 1,998 | 199,800 | 61.34 | 70.33 |
| HumanEvalRetrieval | 158 | 15,800 | 96.08 | 99.30 |
| MBPPRetrieval | 974 | 97,400 | 90.61 | 93.83 |
| WikiSQLRetrieval | 2,048 | 204,800 | 93.72 | 98.37 |
| FreshStackRetrieval | 672 | 67,200 | 39.35 | 49.08 |
| CUREv1-en | 2,000 | 200,000 | 58.86 | 73.84 |
| CUREv1-es | 2,000 | 200,000 | 53.83 | 69.68 |
| CUREv1-fr | 2,000 | 200,000 | 52.15 | 69.34 |

[机器可读指标及候选 SHA256](qwen3-8b-jina-v5-v100-rteb-v1.json)
