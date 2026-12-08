# RTEB · BGE v2-m3 · Jina Embeddings v4

固定召回模型 revision `853c867b65b749f3c3c72a06868140d842e04f06`。所有任务在 Tesla V100 上使用原始 Qrels。BGE 重排采用 FP16。
第一阶段用 v4 生成候选并保留 Top-100，第二阶段用 BGE 重排。

| 测试单元 | Query | 候选 | 召回 nDCG@10 × 100 | BGE nDCG@10 × 100 |
| --- | ---: | ---: | ---: | ---: |
| AILACasedocs | 50 | 5000 | 45.96 | 26.96 |
| AILAStatutes | 50 | 4100 | 48.98 | 30.83 |
| LegalSummarization | 284 | 28400 | 58.46 | 68.26 |
| LegalQuAD | 200 | 20000 | 63.24 | 60.07 |
| FinanceBenchRetrieval | 150 | 15000 | 79.62 | 74.12 |
| HC3FinanceRetrieval | 415 | 41500 | 63.63 | 46.20 |
| FinQARetrieval | 1138 | 113800 | 68.31 | 66.02 |
| ChatDoctorRetrieval | 5591 | 559100 | 63.98 | 64.57 |
| AppsRetrieval | 3765 | 376500 | 48.49 | 11.96 |
| DS1000Retrieval | 1998 | 199800 | 56.44 | 22.85 |
| HumanEvalRetrieval | 158 | 15800 | 92.40 | 48.80 |
| MBPPRetrieval | 974 | 97400 | 88.23 | 76.67 |
| WikiSQLRetrieval | 2048 | 204800 | 44.37 | 83.45 |
| FreshStackRetrieval | 672 | 67200 | 37.85 | 18.22 |
| CUREv1-en | 2000 | 200000 | 56.55 | 63.76 |
| CUREv1-es | 2000 | 200000 | 51.77 | 57.21 |
| CUREv1-fr | 2000 | 200000 | 51.02 | 56.52 |

已完成 17/17 个测试单元。
15 个公开任务等权宏平均（CUREv1 先按语言平均）为 **50.54**。

## 核验与复现

- Jina v4 仅召回为 **60.87**，BGE 重排后为 **50.54**，差值为 **-10.33** 分。两列基于同一候选集合和同一版原始 Qrels。已重新核验全部 23,493 道题、2,348,400 条候选预测和逐题指标。
- `jinaai/jina-embeddings-v4` 以固定 revision、原始 Query/Passage 提示词及 32,768 token 上限生成 2,048 维向量。重排模型 `BAAI/bge-reranker-v2-m3` 使用 revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`。
- 14 个单元沿用原生 Jina v4 包装器的 autocast 和 FP16 权重。AILACasedocs、LegalQuAD 与 AppsRetrieval 的长文本触发显存不足，恢复时使用明确的 FP16 autocast，只执行 GPU 文本骨干与原有单向量池化，长序列使用保持完整掩码的 SDPA。最长文档预检最高 CUDA 分配显存为 9,549 MiB。
- 新路径与同为 FP16 的对照在 Query、Passage 和带 padding 的长文本样例中向量一致。新 FP16 路径与原生 autocast 路径的两个短样例最大逐元素差异为 0.000981，结果包含两种 autocast 路径。首轮已落盘的十个候选文件通过 SHA256 回读核对。
- AILAStatutes 的语料只有 82 篇，全部进入候选。AppsRetrieval 的指标使用有官方判定的 3,765 道题。这是独立生成候选的 Jina v4 复现实验，Jina v2 的 RTEB 结果使用单独生成的 Jina v5 候选。
