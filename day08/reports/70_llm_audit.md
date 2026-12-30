# 大模型审核模块审计

## 1. 旧实现（基线）

- 200 条：Acc 0.825，Macro-F1 0.8091
- evidence 非空 96/200，是原文子串 96/200，**命中该类关键词 56/200**
- 真值非 normal 条数 107，不同写法 46 种

## 2. 新实现

- 200 条：Acc 0.885，Macro-F1 0.8788
- **证据可回溯（quote 非空 + text[start:end]==quote + 含关键词）200/200**
- 证据平均长度 6.39 字，不同写法 38 种
- 耗时 0.0 s，调用统计 {"calls": 200, "retries": 0, "parse_fail": 0, "degraded": 0, "evidence_relocated": 0, "evidence_missing": 0}

### 置信度分布（旧实现恒 0.62）

| label | 置信度均值 | 不同取值数 |
|---|---|---|
| privacy | 0.76 | 1 |
| abuse | 0.76 | 1 |
| ad | 0.845 | 3 |
| normal | 0.683 | 12 |

## 3. 解析健壮性

| 用例 | 修复成功 | 解析出的 label |
|---|---|---|
| 带markdown围栏 | True | ad |
| 前后有解释文字 | True | abuse |
| 截断缺右括号 | True | privacy |
| 尾随逗号 | True | ad |
| 中文引号 | True | ad |
| 完全非JSON | False | None |
| 远程不可达降级 | True | ad |

## 4. 逐类别的精确率/召回（新实现）

| label | P | R | F1 | 样本数 |
|---|---|---|---|---|
| normal | 0.9032 | 0.9032 | 0.9032 | 93 |
| ad | 0.8913 | 0.9318 | 0.9111 | 44 |
| abuse | 0.8 | 0.7568 | 0.7778 | 37 |
| privacy | 0.9231 | 0.9231 | 0.9231 | 26 |
