# GPT‑6.2 系列 · TREC DL19/20 重排对比

三组配置均使用 Codex 标准速度，按原始 Qrels 评测有人工判定的 Query。DL19 有 43 题和 41,042 条候选，DL20 有 54 题和 50,024 条候选。每题保留完整的原始候选。

| 模型 | 数据集 | nDCG@10 × 100 | MRR@10 | MAP | 推理耗时 |
| --- | --- | ---: | ---: | ---: | ---: |
| GPT-6.2 Astra Medium | DL19 | 73.37 | 0.88760 | 0.50075 | — |
| GPT-6.2 Astra Medium | DL20 | **78.00** | 0.89506 | 0.56680 | — |
| GPT-6.2 Astra Max | DL19 | **74.36** | 0.89535 | 0.49978 | 6 小时 21 分 |
| GPT-6.2 Astra Max | DL20 | 77.93 | 0.87654 | 0.56204 | 7 小时 19 分 |
| GPT-6.2 Sol Max | DL19 | 73.29 | 0.87486 | 0.49438 | 4 小时 23 分 |
| GPT-6.2 Sol Max | DL20 | 77.68 | 0.87963 | 0.55785 | 5 小时 14 分 |

推理耗时为已保存的有效逐题请求耗时之和。Medium 的结果及个别题的补跑说明见 [原评测报告](codex-pro-astra-v1-results.md)。

六组结果均与 NIST `trec_eval` 逐题及聚合指标对照。

[完整精度与核验记录](gpt-6.2-trec-dl-verification.json) · [逐题预测及 SHA-256](../predictions/trec_dl/README.md)
