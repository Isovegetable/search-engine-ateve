# Qwen4‑35B‑A3B FP8 逐题重排结果

[评测报告](../../results/qwen4-fp8-a10-results.md) · [机器可读分数和 SHA256](manifest.json)

名次从 1 开始。TREC 整组重排文件保存每题前 10 名，模型输入覆盖全部固定候选。Ateve 每题最多 10 条有标注候选，整组重排文件保存完整排名。逐篇打分文件另含相关性分数。

| 评测 | 方法 | Query | 输入候选 | 预测行数 | nDCG@10 × 100 | 下载 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Ateve | listwise | 638 | 6,173 | 6,173 | 86.71 | [TSV.GZ](ateve-listwise.tsv.gz) |
| TREC DL19 | pointwise | 43 | 41,042 | 41,042 | 64.44 | [TSV.GZ](trec-dl19-pointwise.tsv.gz) |
| TREC DL19 | listwise-top10 | 43 | 41,042 | 425 | 71.23 | [TSV.GZ](trec-dl19-listwise-top10.tsv.gz) |
| TREC DL20 | pointwise | 54 | 50,024 | 50,024 | 65.85 | [TSV.GZ](trec-dl20-pointwise.tsv.gz) |
| TREC DL20 | listwise-top10 | 54 | 50,024 | 540 | 73.42 | [TSV.GZ](trec-dl20-listwise-top10.tsv.gz) |
