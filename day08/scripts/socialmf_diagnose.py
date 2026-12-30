"""SocialMF 接入 + 冷启动 P@10≈0.01 现象复现与归因。

用法: python scripts/socialmf_diagnose.py
产物: reports/50_socialmf_diagnose.json / .md

做了四组实验：
  E1 现象复现：SocialMF(基线缺陷版) 在 random/time 两种切分下的 P@10 与冷启动 P@10
  E2 归因①社交正则强度：alpha ∈ {0, 0.2, 0.6, 1.0, 2.0}，看冷启动 P@10 是否单调恶化
  E3 归因②符号：同一配置下 缺陷版(+) vs 修正版(-)，看邻居距离与冷启动指标
  E4 归因③用户结构：冷启动用户的社交度、社交邻居的活跃度、向量范数、热门榜重合度
"""
import json
import os
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D          # noqa: E402
import recommend as RC    # noqa: E402
from viz import line_chart  # noqa: E402

REP = os.path.join(BASE, "reports")
K, EPOCHS, LR, LAM = 16, 40, 0.01, 0.05
ALPHA = 0.6


def build_W(social, n_u):
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(social, n_u):
        W[a, b] = W[b, a] = w
    return W


def metrics(Rtr, Rte, model):
    S = model.score(Rtr)
    p10 = RC.precision_at_k(Rtr, Rte, S, 10)
    r10 = RC.recall_at_k(Rtr, Rte, S, 10)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
    return {"p@10": round(p10, 4), "r@10": round(r10, 4),
            "cold_p@10": round(cp, 4), "cold_users": nc}


def main():
    t0 = time.time()
    d = D.load_all(os.path.join(BASE, "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = build_W(d["social"], n_u)
    Rtr_r, Rte_r = D.leave_out_random(R, 0.2, seed=42)
    Rtr_t, Rte_t = D.leave_out_by_time(R, d["inter"], 0.2)

    # ---------- E1 现象复现 ----------
    e1 = {}
    for tag, (Rtr, Rte) in (("random", (Rtr_r, Rte_r)), ("time", (Rtr_t, Rte_t))):
        leg = RC.SocialMFLegacy(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42)
        leg.fit(Rtr, W)
        e1[tag] = metrics(Rtr, Rte, leg)
        e1[tag]["sec"] = round(time.time() - t0, 1)
        print(f"[E1] {tag}: {e1[tag]}")

    # ---------- E2 alpha 扫描（缺陷版）----------
    e2 = []
    for alpha in (0.0, 0.2, 0.6, 1.0, 2.0):
        with np.errstate(all="ignore"):
            m = RC.SocialMFLegacy(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=alpha, seed=42)
            m.fit(Rtr_r, W)
        if not np.isfinite(m.P_).all():
            e2.append({"alpha": alpha, "p@10": None, "r@10": None, "cold_p@10": None,
                       "diverged": True})
            print(f"[E2] alpha={alpha}: 数值发散（P 出现 inf/nan）")
            continue
        r = metrics(Rtr_r, Rte_r, m)
        r["alpha"] = alpha
        r["diverged"] = False
        e2.append(r)
        print(f"[E2] alpha={alpha}: P@10={r['p@10']} cold={r['cold_p@10']}")

    # ---------- E3 符号对照 ----------
    def social_dist(P, Wm, Dm):
        n = P.shape[0]
        out = np.zeros(n)
        for i in range(n):
            if Dm[i] > 0:
                dist = np.linalg.norm(P - P[i], axis=1)
                out[i] = float((Wm[i] * dist).sum() / max(Wm[i].sum(), 1e-9))
        return float(out.mean())

    e3 = {}
    Dsum = W.sum(axis=1)
    for name, cls in (("legacy(+)", RC.SocialMFLegacy), ("fixed(-)", RC.SocialMF)):
        with np.errstate(all="ignore"):
            m = cls(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42)
            m.fit(Rtr_r, W)
        r = metrics(Rtr_r, Rte_r, m)
        r["social_dist_mean"] = round(social_dist(m.P_, W, Dsum), 4)
        r["p_norm_mean"] = round(float(np.linalg.norm(m.P_, axis=1).mean()), 4)
        e3[name] = r
        print(f"[E3] {name}: {r}")

    # 批评测口径：训练前后邻居距离（用 MF 作参照基线）
    mf = RC.MF(k=K, epochs=EPOCHS, seed=42).fit(Rtr_r)
    e3["mf_ref"] = metrics(Rtr_r, Rte_r, mf)

    # ---------- E4 冷启动用户结构 ----------
    cnt = (Rtr_r > 0).sum(axis=1)
    deg = (W > 0).sum(axis=1)
    cold = np.where(cnt < 3)[0]
    warm = np.where(cnt >= 3)[0]
    nb_active = np.array([
        cnt[np.where(W[i] > 0)[0]].mean() if (W[i] > 0).any() else 0.0 for i in range(n_u)])
    pop = Rtr_r.sum(axis=0)
    pop_top = set(np.argsort(-pop)[:10])
    S_leg = RC.SocialMFLegacy(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42).fit(
        Rtr_r, W).score(Rtr_r)
    S_fix = RC.SocialMF(k=K, epochs=EPOCHS, lr=LR, lam=LAM, alpha=ALPHA, seed=42).fit(
        Rtr_r, W).score(Rtr_r)
    overlap = {}
    for name, S in (("legacy", S_leg), ("fixed", S_fix)):
        ov = []
        for i in cold:
            s = S[i].copy()
            s[Rtr_r[i] > 0] = -np.inf
            cand = set(np.argsort(-s)[:10])
            ov.append(len(cand & pop_top) / 10)
        overlap[name] = round(float(np.mean(ov)), 4)
    e4 = {
        "cold_n": int(len(cold)), "warm_n": int(len(warm)),
        "cold_cnt_mean": round(float(cnt[cold].mean()), 2),
        "warm_cnt_mean": round(float(cnt[warm].mean()), 2),
        "cold_degree_mean": round(float(deg[cold].mean()), 2),
        "warm_degree_mean": round(float(deg[warm].mean()), 2),
        "cold_neighbor_active_mean": round(float(nb_active[cold].mean()), 2),
        "warm_neighbor_active_mean": round(float(nb_active[warm].mean()), 2),
        "cold_degree_zero_n": int((deg[cold] == 0).sum()),
        "cold_top10_popularity_overlap": overlap,
        "pop_top10": sorted(int(j) for j in pop_top),
    }
    print("[E4]", json.dumps(e4, ensure_ascii=False))

    # ---------- 曲线 ----------
    ok = [r for r in e2 if not r["diverged"]]
    line_chart([{"name": "冷启动 P@10", "x": [r["alpha"] for r in ok],
                 "y": [r["cold_p@10"] for r in ok], "color": "#dc2626"},
                {"name": "全量 P@10", "x": [r["alpha"] for r in ok],
                 "y": [r["p@10"] for r in ok], "color": "#2563eb"}],
               os.path.join(REP, "50_curve_alpha.svg"),
               title="社交正则强度 alpha 对 P@10 的影响（缺陷版 SocialMF）",
               xlabel="alpha", ylabel="P@10")

    out = {"config": {"k": K, "epochs": EPOCHS, "lr": LR, "lam": LAM, "alpha": ALPHA,
                      "split_random": "leave_out_random(0.2, seed=42)",
                      "split_time": "leave_out_by_time(0.2)"},
           "E1_reproduce": e1, "E2_alpha_sweep": e2, "E3_sign": e3, "E4_user_structure": e4,
           "doc_baseline": {"socialmf_p10": 0.1528, "socialmf_cold_p10": 0.01},
           "elapsed_sec": round(time.time() - t0, 1)}
    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(REP, "50_socialmf_diagnose.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# SocialMF 冷启动诊断", "",
          f"配置：k={K}, epochs={EPOCHS}, lr={LR}, lam={LAM}, alpha={ALPHA}, seed=42", "",
          "## E1 现象复现（缺陷版 SocialMF）", "",
          "| 切分 | P@10 | R@10 | 冷启动 P@10 | 冷启动用户 |", "|---|---|---|---|---|"]
    for tag, v in e1.items():
        md.append(f"| {tag} | {v['p@10']} | {v['r@10']} | {v['cold_p@10']} | {v['cold_users']} |")
    md += ["", f"任务书记录：SocialMF P@10 0.1528、冷启动 P@10 0.01", "",
           "## E2 社交正则强度扫描（缺陷版）", "",
           "| alpha | P@10 | R@10 | 冷启动 P@10 |", "|---|---|---|---|"]
    for r in e2:
        if r["diverged"]:
            md.append(f"| {r['alpha']} | 发散 | 发散 | 发散 |")
        else:
            md.append(f"| {r['alpha']} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} |")
    md += ["", "## E3 符号对照（同一 alpha=0.6）", "",
           "| 版本 | P@10 | 冷启动 P@10 | 邻居平均距离 | P 向量平均范数 |", "|---|---|---|---|---|"]
    for name in ("legacy(+)", "fixed(-)", "mf_ref"):
        v = e3[name]
        md.append(f"| {name} | {v['p@10']} | {v['cold_p@10']} | "
                  f"{v.get('social_dist_mean', '-')} | {v.get('p_norm_mean', '-')} |")
    md += ["", "## E4 冷启动用户结构", "", "| 指标 | 冷启动用户 | 活跃用户 |", "|---|---|---|",
           f"| 人数 | {e4['cold_n']} | {e4['warm_n']} |",
           f"| 训练集交互数均值 | {e4['cold_cnt_mean']} | {e4['warm_cnt_mean']} |",
           f"| 社交度均值 | {e4['cold_degree_mean']} | {e4['warm_degree_mean']} |",
           f"| 邻居训练交互数均值 | {e4['cold_neighbor_active_mean']} | "
           f"{e4['warm_neighbor_active_mean']} |",
           f"| 社交度为 0 的人数 | {e4['cold_degree_zero_n']} | — |",
           f"| 冷启动 Top-10 与热门 Top-10 重合率 | legacy {e4['cold_top10_popularity_overlap']['legacy']} / "
           f"fixed {e4['cold_top10_popularity_overlap']['fixed']} | — |", "",
           "曲线：`reports/50_curve_alpha.svg`", "", "归因结论见 `docs/09_SocialMF冷启动归因.md`。"]
    with open(os.path.join(REP, "50_socialmf_diagnose.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("done", out["elapsed_sec"], "s")


if __name__ == "__main__":
    main()
