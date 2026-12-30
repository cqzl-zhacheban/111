"""社交推荐改进方案对比。

用法: python scripts/socialmf_improve.py
产物: reports/60_socialmf_improve.{json,md,csv} + reports/60_curve_bar.svg

流程：同一数据、同一留出集，比较 10 个变体在 random / time 两种切分下的
P@10 / R@10 / 冷启动 P@10，最后给出混合权重 beta 的敏感性。
"""
import json
import os
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D          # noqa: E402
import recommend as RC    # noqa: E402

REP = os.path.join(BASE, "reports")
K, EPOCHS, LR, LAM, ALPHA = 16, 40, 0.01, 0.05, 0.6
COLD_C = 3.0


def build_W(social, n_u):
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(social, n_u):
        W[a, b] = W[b, a] = w
    return W


def evaluate(Rtr, Rte, S):
    p10 = RC.precision_at_k(Rtr, Rte, S, 10)
    r10 = RC.recall_at_k(Rtr, Rte, S, 10)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
    return round(p10, 4), round(r10, 4), round(cp, 4), nc


def variants():
    """按顺序返回 (名称, 工厂函数)。工厂只造未训练的对象。"""
    return [
        ("ItemKNN30", lambda: RC.ItemKNN(topk=30)),
        ("MF", lambda: RC.MF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, seed=42)),
        ("SocialMF-legacy(+)", lambda: RC.SocialMFLegacy(
            k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42)),
        ("SocialMF-fixed", lambda: RC.SocialMF(
            k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42)),
        ("SocialMF+degnorm", lambda: RC.SocialMF(
            k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42,
            degree_norm=True)),
        ("SocialMF+coldscale", lambda: RC.SocialMF(
            k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42,
            degree_norm=True, cold_scale=COLD_C)),
        ("SocialKNN", lambda: RC.SocialKNN()),
        ("Hybrid(MF+social)", lambda: RC.SocialHybrid(
            RC.MF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, seed=42), cold_scale=COLD_C)),
        ("Hybrid(SocialMF+social)", lambda: RC.SocialHybrid(
            RC.SocialMF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42,
                        degree_norm=True, cold_scale=COLD_C), cold_scale=COLD_C)),
        ("Hybrid(ItemKNN+social)", lambda: RC.SocialHybrid(
            RC.ItemKNN(topk=30), cold_scale=COLD_C)),
    ]


def run_split(name, Rtr, Rte, W, rows):
    out = {}
    for vname, factory in variants():
        t0 = time.time()
        m = factory()
        try:
            m.fit(Rtr, W)
        except TypeError:
            m.fit(Rtr)
        p10, r10, cp, nc = evaluate(Rtr, Rte, m.score(Rtr))
        out[vname] = {"p@10": p10, "r@10": r10, "cold_p@10": cp, "cold_users": nc,
                      "sec": round(time.time() - t0, 1)}
        rows.append({"split": name, "variant": vname, **out[vname]})
        print(f"[{name}] {vname:26s} P@10={p10:.4f} R@10={r10:.4f} "
              f"cold={cp:.4f} ({out[vname]['sec']}s)")
    return out


def main():
    d = D.load_all(os.path.join(BASE, "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = build_W(d["social"], n_u)
    Rtr_r, Rte_r = D.leave_out_random(R, 0.2, seed=42)
    Rtr_t, Rte_t = D.leave_out_by_time(R, d["inter"], 0.2)

    rows = []
    res = {"random": run_split("random", Rtr_r, Rte_r, W, rows),
           "time": run_split("time", Rtr_t, Rte_t, W, rows)}

    # beta 敏感性：Hybrid(ItemKNN) 在不同 mix_max / cold_scale 下的 time 口径指标
    sens = []
    for mix in (0.2, 0.4, 0.6, 0.8, 1.0):
        for c in (1.0, 3.0, 10.0):
            h = RC.SocialHybrid(RC.ItemKNN(topk=30), cold_scale=c, mix_max=mix)
            h.fit(Rtr_t, W)
            p10, r10, cp, _ = evaluate(Rtr_t, Rte_t, h.score(Rtr_t))
            sens.append({"mix_max": mix, "cold_scale": c, "p@10": p10,
                         "r@10": r10, "cold_p@10": cp})
    sens.sort(key=lambda x: -x["p@10"])
    print("[sens] 最优:", sens[0], " 原 Hybrid(ItemKNN):",
          res["time"]["Hybrid(ItemKNN+social)"]["p@10"])

    out = {"config": {"k": K, "epochs": EPOCHS, "lr": LR, "lam": LAM, "alpha": ALPHA,
                      "cold_scale": COLD_C, "topk": 30},
           "results": res, "beta_sensitivity": sens,
           "doc_baseline": {"socialmf_p10": 0.1528, "socialmf_cold_p10": 0.01,
                            "itemknn_p10": 0.2153}}
    with open(os.path.join(REP, "60_socialmf_improve.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    import csv
    with open(os.path.join(REP, "60_socialmf_improve.csv"), "w", encoding="utf-8",
              newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=["split", "variant", "p@10", "r@10",
                                            "cold_p@10", "cold_users", "sec"])
        wtr.writeheader()
        wtr.writerows(rows)

    # 文本表格
    md = ["# 社交推荐改进对比", "",
          f"配置：k={K}, epochs={EPOCHS}, lr={LR}, lam={LAM}, alpha={ALPHA}, "
          f"cold_scale={COLD_C}", ""]
    for name in ("random", "time"):
        md += [f"## {name} 切分", "", "| 变体 | P@10 | R@10 | 冷启动 P@10 | 耗时s |",
               "|---|---|---|---|---|"]
        for v, r in res[name].items():
            md.append(f"| {v} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} | {r['sec']} |")
        md.append("")
    md += ["## beta 敏感性（time 口径，Hybrid(ItemKNN)）", "",
           "| mix_max | cold_scale | P@10 | R@10 | 冷启动 P@10 |", "|---|---|---|---|---|"]
    for r in sens:
        md.append(f"| {r['mix_max']} | {r['cold_scale']} | {r['p@10']} | {r['r@10']} | "
                  f"{r['cold_p@10']} |")
    with open(os.path.join(REP, "60_socialmf_improve.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("done")


if __name__ == "__main__":
    main()
