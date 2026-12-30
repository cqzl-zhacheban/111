"""修正符号后的 alpha 重新标定（对照缺陷版的单调恶化）。

用法: python scripts/socialmf_alpha.py
产物: reports/61_socialmf_alpha.{json,md} + reports/61_curve_alpha_fixed.svg
"""
import json
import os
import sys

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D          # noqa: E402
import recommend as RC    # noqa: E402
from viz import line_chart  # noqa: E402

REP = os.path.join(BASE, "reports")
K, EPOCHS, LR, LAM = 16, 40, 0.01, 0.05
GRID = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5]


def main():
    d = D.load_all(os.path.join(BASE, "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    Rtr, Rte = D.leave_out_by_time(R, d["inter"], 0.2)

    rows = []
    for alpha in GRID:
        with np.errstate(all="ignore"):
            m = RC.SocialMF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=alpha, seed=42).fit(Rtr, W)
        if not np.isfinite(m.P_).all():
            rows.append({"alpha": alpha, "diverged": True})
            print(f"alpha={alpha} 发散")
            continue
        S = m.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cp, _ = RC.cold_start_users(Rtr, Rte, S, 10)
        sd = float(np.mean([float((W[i] * np.linalg.norm(m.P_ - m.P_[i], axis=1)).sum()
                                  / max(W[i].sum(), 1e-9))
                            for i in range(n_u) if W[i].sum() > 0]))
        rows.append({"alpha": alpha, "diverged": False, "p@10": round(p10, 4),
                     "r@10": round(r10, 4), "cold_p@10": round(cp, 4),
                     "social_dist": round(sd, 4),
                     "p_norm": round(float(np.linalg.norm(m.P_, axis=1).mean()), 4)})
        print(f"alpha={alpha}: P@10={p10:.4f} cold={cp:.4f} dist={sd:.4f}")

    ok = [r for r in rows if not r["diverged"]]
    best = max(ok, key=lambda r: r["p@10"])
    line_chart([{"name": "P@10", "x": [r["alpha"] for r in ok],
                 "y": [r["p@10"] for r in ok], "color": "#2563eb"},
                {"name": "冷启动 P@10", "x": [r["alpha"] for r in ok],
                 "y": [r["cold_p@10"] for r in ok], "color": "#dc2626"}],
               os.path.join(REP, "61_curve_alpha_fixed.svg"),
               title="修正符号后 alpha 对 P@10 的影响（time 口径）",
               xlabel="alpha", ylabel="P@10")

    with open(os.path.join(REP, "61_socialmf_alpha.json"), "w", encoding="utf-8") as f:
        json.dump({"grid": GRID, "rows": rows, "best": best}, f, ensure_ascii=False, indent=2)

    md = ["# 修正符号后的 alpha 标定", "",
          f"配置：k={K}, epochs={EPOCHS}, lr={LR}, lam={LAM}, time 切分", "",
          "| alpha | P@10 | R@10 | 冷启动 P@10 | 邻居平均距离 | P 平均范数 |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["diverged"]:
            md.append(f"| {r['alpha']} | 发散 | — | — | — | — |")
        else:
            md.append(f"| {r['alpha']} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} | "
                      f"{r['social_dist']} | {r['p_norm']} |")
    md += ["", f"最优 alpha = {best['alpha']}（P@10 {best['p@10']}）。",
           "对照缺陷版：alpha 0→1.0 时 P@10 从 0.1791 单调掉到 0.1194、alpha=2 发散。"]
    with open(os.path.join(REP, "61_socialmf_alpha.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("best:", best)


if __name__ == "__main__":
    main()
