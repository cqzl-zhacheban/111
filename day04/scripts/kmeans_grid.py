"""K-Means 网格搜索：k 的轮廓系数/inertia 曲线 + 稳定性 + 业务解释。

用法: python scripts/kmeans_grid.py
产物:
  reports/30_kmeans_grid.json / .md / .csv
  reports/30_curve_silhouette.svg
  reports/30_curve_elbow.svg

两种矩阵口径都跑，因为任务书 2.2 写的 0.2712 只能在"原始 0/1 矩阵"下复现，
而 ml/train.py 实际用的是"行 L2 归一化"（0.1432）——口径不一致本身是要写进报告的发现。
"""
import csv
import json
import os
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import cluster as CL      # noqa: E402
import data as D          # noqa: E402
from viz import line_chart  # noqa: E402

KS = list(range(2, 13))
N_INIT = 10
SEEDS_STABILITY = [11, 22, 33]


def build_user_matrix(d):
    """两种口径：row_l2（train.py 实际口径）与 raw（原始 0/1）。"""
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    row_l2 = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    return R, {"row_l2": row_l2, "raw": R}


def profile(R, users, labels, k):
    out = []
    inter_cnt = (R > 0).sum(axis=1)
    for c in range(k):
        m = labels == c
        if not m.any():
            out.append({"cluster": c, "n": 0})
            continue
        dept = {}
        for u, keep in zip(users, m):
            if keep:
                dept[u["dept"]] = dept.get(u["dept"], 0) + 1
        out.append({"cluster": int(c), "n": int(m.sum()),
                    "inter_mean": round(float(inter_cnt[m].mean()), 2),
                    "inter_min": int(inter_cnt[m].min()),
                    "inter_max": int(inter_cnt[m].max()),
                    "top_dept": max(dept, key=dept.get), "dept": dept})
    return out


def grid_for(X, R, users):
    rows = []
    for k in KS:
        lab, C, inert = CL.kmeans(X, k, seed=42, n_init=N_INIT)
        sil = CL.silhouette(X, lab)
        agree = [CL.pairwise_agreement(lab, CL.kmeans(X, k, seed=s, n_init=N_INIT)[0])
                 for s in SEEDS_STABILITY]
        sizes = np.bincount(lab, minlength=k)
        rows.append({"k": k, "silhouette": round(sil, 4), "inertia": round(inert, 2),
                     "seed_agreement_mean": round(float(np.mean(agree)), 4),
                     "seed_agreement_min": round(float(np.min(agree)), 4),
                     "cluster_sizes": sizes.tolist(),
                     "min_cluster_ratio": round(float(sizes.min() / sizes.sum()), 4)})
    for i, r in enumerate(rows):
        r["inertia_drop"] = round((rows[i - 1]["inertia"] - r["inertia"]) /
                                  rows[i - 1]["inertia"], 4) if i else None
    best = max(rows, key=lambda r: r["silhouette"])
    elbow = max(rows, key=lambda r: r["inertia_drop"] or 0)["k"]
    prof = {}
    for k in sorted({best["k"], elbow, 4}):
        lab, _, _ = CL.kmeans(X, k, seed=42, n_init=N_INIT)
        prof[str(k)] = profile(R, users, lab, k)
    return rows, best, elbow, prof


def main():
    t0 = time.time()
    d = D.load_all(os.path.join(BASE, "data"))
    R, mats = build_user_matrix(d)

    res = {}
    for name, X in mats.items():
        rows, best, elbow, prof = grid_for(X, R, d["users"])
        res[name] = {"rows": rows, "best_k": best["k"], "best_silhouette": best["silhouette"],
                     "elbow_k": elbow, "profiles": prof}

    os.makedirs(os.path.join(BASE, "reports"), exist_ok=True)
    with open(os.path.join(BASE, "reports", "30_kmeans_grid.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "k", "silhouette", "inertia", "inertia_drop",
                    "seed_agreement_mean", "seed_agreement_min", "min_cluster_ratio"])
        for name, v in res.items():
            for r in v["rows"]:
                w.writerow([name, r["k"], r["silhouette"], r["inertia"], r["inertia_drop"],
                            r["seed_agreement_mean"], r["seed_agreement_min"],
                            r["min_cluster_ratio"]])

    line_chart([
        {"name": "row_l2（train.py 口径）", "x": [r["k"] for r in res["row_l2"]["rows"]],
         "y": [r["silhouette"] for r in res["row_l2"]["rows"]], "color": "#2563eb"},
        {"name": "raw 0/1（任务书口径）", "x": [r["k"] for r in res["raw"]["rows"]],
         "y": [r["silhouette"] for r in res["raw"]["rows"]], "color": "#dc2626"},
    ], os.path.join(BASE, "reports", "30_curve_silhouette.svg"),
        title=f"轮廓系数随 k 变化（k-means++, n_init={N_INIT}, seed=42）",
        xlabel="k", ylabel="silhouette")
    line_chart([
        {"name": "row_l2 inertia", "x": [r["k"] for r in res["row_l2"]["rows"]],
         "y": [r["inertia"] for r in res["row_l2"]["rows"]], "color": "#2563eb"},
        {"name": "raw inertia", "x": [r["k"] for r in res["raw"]["rows"]],
         "y": [r["inertia"] for r in res["raw"]["rows"]], "color": "#dc2626", "dash": True},
    ], os.path.join(BASE, "reports", "30_curve_elbow.svg"),
        title="簇内平方和（肘部法则）", xlabel="k", ylabel="inertia")

    out = {"grid": {"k": KS, "n_init": N_INIT, "seed": 42, "iters": 100},
           "results": res,
           "baseline_reference": {"k": 2, "silhouette_in_doc": 0.2712,
                                  "reproduced_raw": res["raw"]["best_silhouette"],
                                  "reproduced_row_l2": res["row_l2"]["rows"][0]["silhouette"],
                                  "note": "任务书 2.2 的 0.2712 只在原始 0/1 矩阵下可复现；"
                                          "train.py 实际用行 L2 归一化"},
           "elapsed_sec": round(time.time() - t0, 1)}
    with open(os.path.join(BASE, "reports", "30_kmeans_grid.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# K-Means 网格搜索", "",
          f"- k-means++ 初始化，n_init={N_INIT}，iters=100，seed=42；候选 k = {KS[0]}–{KS[-1]}",
          "- 两种矩阵口径：`row_l2`（行 L2 归一化，`ml/train.py` 实际口径）与 `raw`（原始 0/1）", ""]
    for name in ("row_l2", "raw"):
        v = res[name]
        md += [f"## 口径 {name}", "",
               "| k | 轮廓系数 | inertia | inertia 降幅 | 种子一致率(均值/最差) | 最小簇占比 |",
               "|---|---|---|---|---|---|"]
        for r in v["rows"]:
            md.append(f"| {r['k']} | {r['silhouette']} | {r['inertia']} | "
                      f"{r['inertia_drop'] if r['inertia_drop'] is not None else '-'} | "
                      f"{r['seed_agreement_mean']}/{r['seed_agreement_min']} | "
                      f"{r['min_cluster_ratio']} |")
        md += ["", f"**轮廓系数最优 k={v['best_k']}（{v['best_silhouette']}）**，肘部拐点 k={v['elbow_k']}", ""]
    md += ["## 簇画像（row_l2，选定 k 与 k=4）", ""]
    for k, ps in res["row_l2"]["profiles"].items():
        md += [f"### k={k}", "", "| 簇 | 人数 | 平均交互 | 交互区间 | 主导院系 |",
               "|---|---|---|---|---|"]
        for p in ps:
            md.append(f"| {p['cluster']} | {p['n']} | {p.get('inter_mean')} | "
                      f"{p.get('inter_min')}–{p.get('inter_max')} | {p.get('top_dept')} |")
        md.append("")
    md += ["## 曲线", "- 轮廓系数：`reports/30_curve_silhouette.svg`",
           "- 肘部：`reports/30_curve_elbow.svg`", "",
           "结论见 `docs/07_KMeans与四模型对比.md`。"]
    with open(os.path.join(BASE, "reports", "30_kmeans_grid.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(json.dumps({n: {"best_k": v["best_k"], "best_sil": v["best_silhouette"],
                          "elbow": v["elbow_k"],
                          "sil_by_k": {r["k"]: r["silhouette"] for r in v["rows"]}}
                      for n, v in res.items()}, ensure_ascii=False, indent=1))
    print("elapsed", out["elapsed_sec"])


if __name__ == "__main__":
    main()
