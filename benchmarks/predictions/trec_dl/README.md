# TREC DL19/20 逐题预测

这些 gzip 压缩的 TSV 文件包含官方有人工判定的全部 43 道 DL19 题和 54 道 DL20 题，每题保留完整官方候选。

| 模型 | DL19 · 41,042 条候选 | DL20 · 50,024 条候选 |
| --- | --- | --- |
| GPT-6.2 Astra（medium） | [下载](gpt-6.2-astra-dl19.tsv.gz) | [下载](gpt-6.2-astra-dl20.tsv.gz) |
| GPT-6.2 Astra（max） | [下载](gpt-6.2-astra-max-dl19.tsv.gz) | [下载](gpt-6.2-astra-max-dl20.tsv.gz) |
| GPT-6.2 Sol（max） | [下载](gpt-6.2-sol-max-dl19.tsv.gz) | [下载](gpt-6.2-sol-max-dl20.tsv.gz) |
| Qwen3-Reranker-8B（V100 FP16） | [下载](qwen3-8b-dl19.tsv.gz) | [下载](qwen3-8b-dl20.tsv.gz) |

每行是一条候选预测，按题和重排位置排列。字段为 `qid`、`pid`、`original_rank`、`reranked_rank`，排名从 1 开始。Qwen 文件额外保留 `relevance_score`。GPT 输出完整排名，文档 ID 已映射回原始 Passage ID。

[文件校验和、题数、候选数和复算指标](manifest.json) · [GPT 系列对比](../../results/gpt-6.2-trec-dl-comparison.md) · [Qwen 评测报告](../../results/official-v1-qwen3-8b-v100-results.md)
