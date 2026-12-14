# 设备编号取证与跨知识库问数

2026-12-14，基线为 `88480382557da289c42d095f4cdd7f1e887afd1a`。本轮测量未指定文档时的设备检索和自动选择发布版本。上一轮的[指定来源测试](ontology_evidence_performance.md)使用不同输入，两个结果不能相乘。

## 未指定文档时按设备编号查询

25,000 份合成文档都含设备实体，每份有一个分块和一条带原文指纹的证据。两侧在同一个隔离 PostgreSQL 数据库上运行，每轮交换新旧代码的运行顺序。共 5 轮，每轮预热一次后计时两次。单位为毫秒，表格列出中位数及最小、最大样本。

| 请求 | 基线 | 当前 | 中位数比值 | SQL 执行次数 |
| --- | ---: | ---: | ---: | ---: |
| 目标在最旧文档 | 10,788.26（9,114.47 至 14,965.16） | 58.00（50.15 至 76.36） | 186.0× | 608 → 11 |
| 目标在最新文档 | 12,316.41（9,828.55 至 20,141.86） | 54.74（35.68 至 72.19） | 225.0× | 608 → 11 |
| 没有这个编号 | 10,695.75（9,225.35 至 14,505.27） | 39.29（30.24 至 53.04） | 272.2× | 608 → 6 |
| 20 个库自动选择版本 | 318.94（207.00 至 445.22） | 36.51（28.61 至 58.38） | 8.74× | 130 → 10 |

每次都经 HTTPX 的 ASGI 传输、JWT、权限判断、SQL、证据校验和响应序列化。对象问题使用固定规划输出，制度问题走确定性概念匹配。计时不含模型推理、公网延迟、数据准备、结果核对及剖析。各场景都校验 HTTP 状态、发布版本、业务编号或制度标识、引用或缺失反馈，并核对完整响应摘要。

原逻辑按对象类型找到全部设备。最多可返回八条引用，所以即使第一份文档命中，也要查找后续证据。现在 PostgreSQL 先用原文中最长的连续 ASCII 数字段筛选候选。对 `E-102` 的样本，子串匹配产生 5,141 份候选，数字边界匹配留下 1 份。原文匹配复用迁移 `0033` 的 `pg_trgm` 索引。本次没有增加索引、持久缓存和写入步骤。

只有普通对象取证满足这项前提。少于三位连续数字、显式选择文档、概念来源、多跳路径和非 PostgreSQL 环境沿用原先的候选选择。SQL 命中后仍复核成员、文档权限、版本、启停状态、人工修订、来源指纹和引文区间。同一数字段被很多设备共用时，候选仍然可能很多。

## 小库和并发

24 份文档，7 轮，每侧每轮 10 个计时样本。4 个请求同时发出，记录这一批全部完成的时间。

| 请求 | 基线毫秒 | 当前毫秒 | 结论 |
| --- | ---: | ---: | --- |
| 单库制度单问 | 49.79（28.22 至 186.83） | 43.10（23.69 至 64.79） | 范围重叠，5 轮更快 |
| 单库 4 个请求整批 | 153.49（103.44 至 1,906.58） | 153.34（91.40 至 301.16） | 4 轮更快，未测出稳定提升 |
| 20 个库自动选择版本 | 302.50（197.39 至 1,519.79） | 42.55（28.44 至 78.63） | 7 轮均更快，中位数比值 7.11× |

20 个库共用一个发布版本，只有一个库保存目标文档。数据集授权和版本解析分阶段批量执行。单库入口从 12 条 SQL 降到 10 条。模型规划期间归还只读连接，取证时重新检查授权和版本。独立 PostgreSQL 测试在模型等待期间撤回读权限，验证没有返回已撤回的引用。

## 从原文补全关系

在单个分块内按对象类型和单字段业务键建立索引。已有关系、多个同键候选、自引用和复合键分别处理。使用固定的文字边界检查，避免为每一对编号编译新的正则表达式。对“编号不是”“可能是”“并非”等不确定表述，回归用例要求不补出确定关系。该规则只覆盖已测试的表达方式。

7 轮交替测量，1,425 个实体补出 1,125 条关系时，局部中位数从 5,320.05 毫秒降到 52.76 毫秒。范围分别为 3,626.80 至 7,834.91 毫秒和 45.02 至 118.42 毫秒。该测量只覆盖关系补全函数，使用不同编号模拟新文档。3,000 组固定种子输入的关系顺序与原文一致。另有四个原先误连的反例单独验证。

## 复跑

在仓库根目录使用 Python 3.11、项目开发依赖和现有本地 PostgreSQL 测试容器。脚本默认连接本机 `55590` 端口，在独立随机库中准备数据，运行完检查清理结果。每个 JSON 报告保留样本、摘要和诊断记录。测试机为 Windows 和 Core Ultra 7 155U。机器有其他负载，波动范围随运行环境而变化。

```powershell
$run = Join-Path 'runs/perf' ('equipment-' + [guid]::NewGuid().ToString('N'))
$base = Join-Path $run 'before'
New-Item -ItemType Directory -Path $base -Force
git archive --format=tar --output="$run/base.tar" 884803825 -- app scripts
tar.exe -xf "$run/base.tar" -C $base
python scripts/perf/pstack_ontology_evidence_bench.py --baseline-root $base --output "$run/dense.json" --dense --documents 25000 --pairs 5 --iterations 2 --cases key_hit key_miss key_recent auto_many
python scripts/perf/pstack_ontology_evidence_bench.py --baseline-root $base --output "$run/small.json" --documents 24 --pairs 7 --iterations 10 --cases policy policy_concurrent auto_many
python scripts/perf/pstack_mapped_mentions.py --before $base --sizes 10 100 600 --rounds 7 --fuzz 3000 --out "$run/mentions.json"
$env:RAGVIA_ONTOLOGY_POSTGRES = '1'
python -m pytest -q tests/test_enterprise_ontology_evidence_postgres.py tests/test_enterprise_ontology_citation_batches.py tests/test_enterprise_ontology_mapped_mentions.py tests/test_enterprise_ontology_entity_grounding.py
```
