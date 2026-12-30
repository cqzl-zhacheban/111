# 111

《人工智能》课程综合项目。

## 目录

- `day01/`：工程读通、接口约定与实现偏差清单
- `day02/`：数据与特征工程
- `day03/`：逻辑回归超参数实验
- `day04/`：K-Means 网格搜索 + 四模型统一对比
- `day05/`：推荐基线复现（ItemKNN / MF）+ 切分口径修正
- `day06/`：SocialMF 接入 + 冷启动 P@10≈0.01 归因
- `day07/`：社交推荐改进方案与对比
- `day08/`：大模型审核模块改造
- `day09/`：工程性能优化（预计算 + LRU + 批处理 + 延迟分解）
- `day10/`：可解释性理由链 + Web 闭环 + 最终报告
- `ml/` `app/` `scripts/` `data/` `docs/` `reports/`：基线工程代码

## 运行

```bash
cd day01
pip install -r requirements.txt
python scripts/smoke.py
```

大模型后端默认 `mock`，离线规则实现，无 GPU、无网络也能跑通。
