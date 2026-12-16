# 搜索相关性标注

从仓库根目录使用 Python 3.10+ 运行。准备数据和生成任务清单只依赖标准库，适用于 Linux 和 macOS。此入口不加载模型、不上传数据，也不执行推理。

## 导入一个版本

```sh
python3 -m src.labeling --source /path/to/results.jsonl --dataset demo-v1 --plan pointwise
python3 -m src.labeling --source /path/to/results.jsonl --dataset demo-v1 --plan pairwise
python3 -m src.labeling --source /path/to/results.jsonl --dataset demo-v1 --plan listwise
```

每行是一个 UTF-8 JSON 对象，必须有非空 query 和 snippet 或 chunk。可选 title、url、human_grade。原人工分限整数 −1 至 3，缺失标签可省略或填 null。其他评分体系先增加显式转换协议。snippet 与 chunk 同时出现时必须一致。格式错误会报告行号并中止，不跳行。

| 本机目录 | 内容 |
|---|---|
| data/labeling/数据集版本/raw.jsonl | 原始字节副本，保留顺序、重复行和额外字段 |
| data/labeling/数据集版本/manifest.json | SHA-256、行数、查询数、原始评分分布 |
| data/labeling/数据集版本/inputs.jsonl | 仅有 input_index、query、title、url、snippet |
| data/labeling/数据集版本/gold.jsonl | 原始分与加一编码，按从零开始的 input_index 关联 |
| outputs/labeling/数据集版本/plans/模式/ | 逐请求的 tasks.jsonl 与汇总 plan.json |
| outputs/labeling/数据集版本/runs/运行编号/ | 为后续推理、检查点和报告预留，当前不会生成 |

同名同内容可重复执行。同名异内容会拒绝覆盖，请使用新版本名。模型只读取 inputs 与计划，禁止将 gold 或 raw 加入提示词。实际数据、逐行输出和内部规范留在私有环境。Git 忽略规则无法防止强制提交，请在推送前运行测试并检查 git diff --cached --name-only。

## 计划与扩展

- Pointwise 每行一次，按原始编号生成。Pairwise 对相同查询下的不同记录生成双向组合，单候选查询保留在输入和统计中。
- Listwise 在每个查询内用固定种子打散。优先分成四条或三条，超长片段按长度均衡分组。三条做全部六种排列，四条做四种位置均衡排列，两条交换顺序，单条标为 Pointwise。实际推理前还需按模型检查上下文长度。
- 任务编号是计划内的局部编号。与历史运行比对时使用数据哈希和有序文档编号，避免把不同执行顺序当成同一任务。
- 在 src/labeling/ 内增加提示词版本、模型后端和评价模块。用数据哈希、方法、模型版本与提示词哈希隔离运行。重排器仍由 src/rerankers/ 管理，TREC 和 suite 各自保留评价规则，共用基础排序函数。
