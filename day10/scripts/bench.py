"""性能基准：原始请求路径 vs 优化路径（预计算 + LRU + 批处理）。

用法: python scripts/bench.py
产物: reports/80_bench.{json,md} + reports/80_curve_latency.svg
"""
import json
import os
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D              # noqa: E402
import llm_client as LC       # noqa: E402
import recommend as RC        # noqa: E402
import service as SV          # noqa: E402
from viz import line_chart    # noqa: E402

REP = os.path.join(BASE, "reports")
N_REQ = 2000


def make_workload(n_u, seed=7):
    """模拟请求流：70% 来自 20% 热门用户（齐夫分布），30% 均匀随机。"""
    rng = np.random.default_rng(seed)
    hot = rng.choice(n_u, size=max(1, n_u // 5), replace=False)
    users = []
    for _ in range(N_REQ):
        if rng.random() < 0.7:
            users.append(int(rng.choice(hot)))
        else:
            users.append(int(rng.integers(0, n_u)))
    return users


def run_rec(users, R, items, model, optimized):
    svc = SV.RecService(R, items, model, cache_size=512, optimized=optimized)
    lat = []
    for i in users:
        t0 = time.perf_counter()
        svc.recommend(i, 10)
        lat.append((time.perf_counter() - t0) * 1e6)   # µs
    return svc, lat


def main():
    d = D.load_all(os.path.join(BASE, "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    items = d["items"]
    model = RC.ItemKNN(topk=30).fit(R)

    users = make_workload(n_u)
    distinct = len(set(users))
    print(f"workload: {N_REQ} 次请求 / {distinct} 个不同用户")

    t0 = time.perf_counter()
    svc_raw, lat_raw = run_rec(users, R, items, model, optimized=False)
    raw_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    svc_opt, lat_opt = run_rec(users, R, items, model, optimized=True)
    opt_sec = time.perf_counter() - t0

    # 批处理：一次请求返回 20 个用户（模拟首页聚合）
    t0 = time.perf_counter()
    for _ in range(20):
        svc_opt.recommend_batch(users[:20], 10)
    batch_ms = (time.perf_counter() - t0) * 1e3 / 20

    # 审核：500 次发布，文本池 900 条（重复率自然发生）
    rng = np.random.default_rng(11)
    texts = [t["text"] for t in d["texts"]]
    stream = [texts[int(rng.integers(0, len(texts)))] for _ in range(500)]
    cli = LC.LLMClient()
    svc_no = SV.AuditService(LC.LLMClient())
    lat_no = []
    for t in stream:
        t0 = time.perf_counter()
        cli.moderate(t)
        lat_no.append((time.perf_counter() - t0) * 1e6)
    lat_ca = []
    for t in stream:
        t0 = time.perf_counter()
        svc_no.moderate(t)
        lat_ca.append((time.perf_counter() - t0) * 1e6)

    res = {
        "workload": {"n_req": N_REQ, "distinct_users": distinct,
                     "model": "ItemKNN30", "k": 10},
        "unit": "us",
        "rec_raw": {"sec_total": round(raw_sec, 3), **SV.pct(lat_raw),
                    "mean_us": round(float(np.mean(lat_raw)), 1)},
        "rec_opt": {"sec_total": round(opt_sec, 3), **SV.pct(lat_opt),
                    "mean_us": round(float(np.mean(lat_opt)), 1),
                    "warm_sec": svc_opt.warm_sec,
                    "cache": svc_opt.cache.stats(),
                    "stage": svc_opt.stage_stats()},
        "batch20_ms": round(batch_ms, 3),
        "audit_raw": {**SV.pct(lat_no), "mean_us": round(float(np.mean(lat_no)), 1)},
        "audit_cached": {**SV.pct(lat_ca), "mean_us": round(float(np.mean(lat_ca)), 1),
                         **svc_no.stats()},
        "speedup": {"p50": round(np.percentile(lat_raw, 50) / max(np.percentile(lat_opt, 50), 1e-6), 1),
                    "p95": round(np.percentile(lat_raw, 95) / max(np.percentile(lat_opt, 95), 1e-6), 1),
                    "total_sec": round(raw_sec / opt_sec, 1)},
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))

    from viz import bar_chart
    bar_chart([{"name": "原始 p50", "value": res["rec_raw"]["p50"], "color": "#94a3b8"},
               {"name": "优化 p50", "value": res["rec_opt"]["p50"], "color": "#2563eb"},
               {"name": "原始 p95", "value": res["rec_raw"]["p95"], "color": "#cbd5e1"},
               {"name": "优化 p95", "value": res["rec_opt"]["p95"], "color": "#1d4ed8"},
               {"name": "原始 p99", "value": res["rec_raw"]["p99"], "color": "#e5e7eb"},
               {"name": "优化 p99", "value": res["rec_opt"]["p99"], "color": "#1e3a8a"}],
               os.path.join(REP, "80_curve_latency.svg"),
               title="推荐接口延迟对比（µs）", ylabel="µs")

    with open(os.path.join(REP, "80_bench.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    md = ["# 性能基准", "",
          f"负载：{N_REQ} 次推荐请求，{distinct} 个不同用户（70% 请求来自 20% 热门用户），"
          "k=10，模型 ItemKNN30。单位 µs。", "",
          "## 推荐接口", "",
          "| 实现 | 总耗时s | P50 | P95 | P99 | 均值 |", "|---|---|---|---|---|---|"]
    for name, key in (("原始（每次重算 score）", "rec_raw"), ("优化（预计算+LRU）", "rec_opt")):
        r = res[key]
        md.append(f"| {name} | {r['sec_total']} | {r['p50']} | {r['p95']} | {r['p99']} | "
                  f"{r['mean_us']} |")
    md += ["", f"加速：P50 ×{res['speedup']['p50']}，P95 ×{res['speedup']['p95']}，"
           f"总耗时 ×{res['speedup']['total_sec']}",
           f"预热（离线预计算 S + Top-50）耗时 {res['rec_opt']['warm_sec']} s；"
           f"缓存 {json.dumps(res['rec_opt']['cache'], ensure_ascii=False)}",
           "", "阶段分解（优化路径，均值 µs）：", "",
           "| 阶段 | 均值 µs | 累计 ms | 次数 |", "|---|---|---|---|"]
    for k, v in res["rec_opt"]["stage"].items():
        md.append(f"| {k} | {v['mean_us']} | {v['total_ms']} | {v['n']} |")
    md += ["", "## 审核接口（500 次发布，文本池 900 条）", "",
           "| 实现 | P50 | P95 | P99 | 均值 µs | LLM 调用 |", "|---|---|---|---|---|---|"]
    md.append(f"| 无缓存 | {res['audit_raw']['p50']} | {res['audit_raw']['p95']} | "
              f"{res['audit_raw']['p99']} | {res['audit_raw']['mean_us']} | 500 |")
    md.append(f"| LRU 缓存 | {res['audit_cached']['p50']} | {res['audit_cached']['p95']} | "
              f"{res['audit_cached']['p99']} | {res['audit_cached']['mean_us']} | "
              f"{res['audit_cached']['llm_calls']} |")
    md += ["", f"缓存命中率 {res['audit_cached']['cache']['hit_rate']}", "",
           f"批处理（20 用户一次）{res['batch20_ms']} ms / 批。"]

    with open(os.path.join(REP, "80_bench.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("done")


if __name__ == "__main__":
    main()
