"""推荐基线复现 + 切分口径对照（Popularity / ItemKNN / MF）。

用法: python scripts/recommend_baseline.py
产物: reports/40_recommend_baseline.json / .md / .csv

两套切分：
  random —— 复现任务书 2.2 的基线口径（每个用户随机留出 20%）
  time   —— 按时间留出（取每个用户最晚 20%），更接近线上真实评测
"""
import csv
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
DOC_BASELINE = {"popularity": None, "itemknn_top30": 0.2153, "mf_k16": 0.1709,
                "cold_itemknn": 0.045, "cold_socialmf": 0.01}


class MFBuggy(RC.MF):
    """基线 MF（B09：用已更新的 P_i 更新 Q_j），仅用于对照。"""

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self


def run_all(Rtr, Rte, tag):
    out = {}
    t0 = time.time()
    models = [
        ("popularity", RC.Popularity(), False),
        ("itemknn_top10", RC.ItemKNN(topk=10), False),
        ("itemknn_top30", RC.ItemKNN(topk=30), False),
        ("itemknn_top50", RC.ItemKNN(topk=50), False),
        ("mf_k8", RC.MF(k=8, epochs=40, seed=42), False),
        ("mf_k16", RC.MF(k=16, epochs=40, seed=42), False),
        ("mf_k32", RC.MF(k=32, epochs=40, seed=42), False),
        ("mf_buggy_k16", MFBuggy(k=16, epochs=40, seed=42), False),
    ]
    for name, model, _ in models:
        t1 = time.time()
        model.fit(Rtr)
        S = model.score(Rtr)
        p10 = RC.precision_at_k(Rtr, Rte, S, 10)
        r10 = RC.recall_at_k(Rtr, Rte, S, 10)
        cov = RC.coverage(Rtr, S, 10)
        cp, nc = RC.cold_start_users(Rtr, Rte, S, 10)
        n_train = int((Rtr > 0).sum())
        out[name] = {"split": tag, "p@10": round(p10, 4), "r@10": round(r10, 4),
                     "coverage@10": round(cov, 4), "cold_p@10": round(cp, 4),
                     "cold_users": nc, "n_train": n_train,
                     "sec": round(time.time() - t1, 2)}
        print(f"  [{tag}] {name:14s} P@10={out[name]['p@10']:.4f} R@10={r10:.4f} "
              f"cov={cov:.3f} coldP@10={cp:.4f} (n={nc}) {out[name]['sec']}s")
    return out


def main():
    t0 = time.time()
    d = D.load_all(os.path.join(BASE, "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)

    Rtr_r, Rte_r = D.leave_out_random(R, 0.2, seed=42)
    Rtr_t, Rte_t = D.leave_out_by_time(R, d["inter"], 0.2)

    res = {}
    print("== 随机留出（基线口径）==")
    res["random"] = run_all(Rtr_r, Rte_r, "random")
    print("== 按时间留出（主口径）==")
    res["time"] = run_all(Rtr_t, Rte_t, "time")

    splits = {
        "random": {"n_train": int((Rtr_r > 0).sum()), "n_test": int((Rte_r > 0).sum()),
                   "cold_users_lt3": int(((Rtr_r > 0).sum(axis=1) < 3).sum())},
        "time": {"n_train": int((Rtr_t > 0).sum()), "n_test": int((Rte_t > 0).sum()),
                 "cold_users_lt3": int(((Rtr_t > 0).sum(axis=1) < 3).sum())},
    }
    repro = {}
    base = res["random"]
    for k, v in DOC_BASELINE.items():
        if v is None or k not in base:
            continue
        got = base[k]["p@10"]
        repro[k] = {"doc": v, "ours_random": got, "diff": round(got - v, 4),
                    "ours_time": res["time"][k]["p@10"]}
    repro["cold_itemknn"] = {"doc": DOC_BASELINE["cold_itemknn"],
                             "ours_random": base["itemknn_top30"]["cold_p@10"],
                             "diff": round(base["itemknn_top30"]["cold_p@10"] -
                                           DOC_BASELINE["cold_itemknn"], 4),
                             "ours_time": res["time"]["itemknn_top30"]["cold_p@10"]}

    out = {"splits": splits, "results": res, "reproduce_vs_doc": repro,
           "topk_note": "P@10 理论上限 ≈ 每用户测试集命中数/10，本数据约 0.22",
           "elapsed_sec": round(time.time() - t0, 1)}
    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(REP, "40_recommend_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(REP, "40_recommend_baseline.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "p@10", "r@10", "coverage@10", "cold_p@10",
                    "cold_users", "n_train", "sec"])
        for tag, items in res.items():
            for name, v in items.items():
                w.writerow([name, v["split"], v["p@10"], v["r@10"], v["coverage@10"],
                            v["cold_p@10"], v["cold_users"], v["n_train"], v["sec"]])

    md = ["# 推荐基线复现", "",
          f"- 切分统计：{json.dumps(splits, ensure_ascii=False)}",
          "- 指标：P@10 / R@10 / 覆盖率@10 / 冷启动 P@10（训练集交互 <3 的用户）", "",
          "| 模型 | 切分 | P@10 | R@10 | 覆盖率@10 | 冷启动 P@10 | 冷启动用户数 | 耗时(s) |",
          "|---|---|---|---|---|---|---|---|"]
    for tag, items in res.items():
        for name, v in items.items():
            md.append(f"| {name} | {v['split']} | {v['p@10']} | {v['r@10']} | "
                      f"{v['coverage@10']} | {v['cold_p@10']} | {v['cold_users']} | {v['sec']} |")
    md += ["", "## 与任务书 2.2 的对账", "", "| 指标 | 任务书 | 本次复现 | 差值 |",
           "|---|---|---|---|"]
    for k, v in repro.items():
        md.append(f"| {k} | {v['doc']} | {v['ours_random']}（random）/ {v['ours_time']}（time） | {v['diff']} |")
    md += ["", "结论见 `docs/08_推荐基线复现.md`。"]
    with open(os.path.join(REP, "40_recommend_baseline.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps({"splits": splits, "reproduce_vs_doc": repro}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
