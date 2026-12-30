# 校园社群大模型推荐与内容审核平台（最终版）

两人一组的课程综合项目，十天内按「先读通、再体检、逐块优化、最后闭环」推进。本目录是**最终快照**，可直接运行。

- 只做任务书 **3.1 的五条必做项**（超参验证 / 推荐算法对比 + SocialMF 冷启动 / 大模型模块改造 / 工程性能优化 / 可解释性），未做 3.2 选做。
- 零第三方依赖：Python 3.13 + numpy。Web 用标准库 `http.server`，图表用自写 SVG（本机无 fastapi / pandas / sklearn / matplotlib）。
- 数据固定 seed 20260101，全部为合成数据，未重建。

## 快速开始

```bash
# 可解释性审计（0.1 s）
python scripts\explain_audit.py

# Web 平台（另开一个终端跑冒烟）
python app\server.py 8000
python scripts\web_smoke.py 8000
```

浏览器打开 <http://127.0.0.1:8000>：① 登录 ② 发布（先审核再入池）③ 推荐流（理由链）④ 审核记录（证据高亮）。

## 目录

```
ml/        data 数据层 · features 特征 · supervised 四个分类器 · cluster KMeans
           recommend 推荐(Popularity/ItemKNN/MF/SocialMF/SocialKNN/SocialHybrid)
           llm_client 大模型审核 · explain 理由链 · service 缓存/批处理 · train 一键流程
app/       server.py 标准库 HTTP 服务 · static/index.html 四页面前端
scripts/   gen_data 造数 · smoke 探针 · data_audit/feature_ablation/grid_logreg/l2_sweep/
           kmeans_grid/model_compare/recommend_baseline/socialmf_diagnose/socialmf_improve/
           socialmf_alpha/llm_audit/bench/explain_audit/web_smoke · viz 自写 SVG
data/      users/items/social/inter/texts/context 六张表
docs/      实验任务书 + 01–13 专题文档
reports/   00–92 实验产物（json/md/svg）
```

## 十日结论速览（详见 `reports/92_final_report.md`）

| 模块 | 结论 |
|---|---|
| 分类 | 逻辑回归 lr=0.1/L2=1e-2/480 轮，测试 Macro-F1 **0.9299**；KNN15 同分 |
| 聚类 | k=2 轮廓系数最优但两簇同质（都以计算机学院为主），只做画像、不进推荐 |
| 推荐 | **ItemKNN30 P@10 0.2141**（任务书 0.2153，误差 0.0000）；MF/SocialMF 均打不过它 |
| 冷启动 | SocialMF 冷启动 0.01 精确复现；归因：社交项符号反（已修，+0.0534），且「社交图稀疏」不成立 |
| 审核 | 证据从 56/200 真可用提到 **200/200**，Macro-F1 0.8091→**0.8788** |
| 性能 | P50 143.6→0.5 µs（×287），审核 LLM 调用 −78.2% |
| 可解释 | 1000 条推荐 100% 有依据，**2861/2861 事实可复算**；代价是接口 16.95 ms |

## 十日快照

每个目录都是独立可运行的项目副本，对应一天的工作量：

| 日 | 主题 |
|---|---|
| day01 | 工程读通 + 接口冻结 + 12 条不一致清单（B01–B12） |
| day02 | 数据体检 + 特征工程（idf 是最大单点收益） |
| day03 | 逻辑回归超参（60 组网格 + 1-SE） |
| day04 | K-Means 网格 + 四模型对比（发现 B13 口径不一致） |
| day05 | 推荐基线复现（同步 SGD 修 B09，两套切分） |
| day06 | SocialMF 接入 + 冷启动 0.01 归因 |
| day07 | 社交改进方案（只采纳符号修正，其余否决） |
| day08 | 大模型审核改造（结构化证据 + 健壮性） |
| day09 | 性能优化（预计算 + LRU + 批处理 + 延迟分解） |
| day10 | 可解释性 + Web 闭环 + 最终报告 |
