"""逻辑回归超参数搜索（网格搜索 + 5 折分组交叉验证 + 收敛曲线）。

用法:
  python scripts/grid_logreg.py
  python scripts/grid_logreg.py --quick

实验设计（三段，报告必须照这个顺序讲）:
  ① epoch 预算扫描：在训练集内部再切 20% 调参集，扫 epoch ∈ [10,900]，
     定下统一训练预算 E*（所有配置共用，保证可比）。
  ② 网格：lr ∈ {0.1,0.25,0.5} × L2 ∈ {1e-4,1e-3,1e-2,1e-1}，固定 E*，5 折分组 CV。
  ③ 用 1-SE（一倍标准误）规则从"平台"里选最终参数，并用测试集报最终结果。

产物:
  reports/20_epoch_sweep.csv / 20_grid_logreg.csv   搜索日志
  reports/20_grid_logreg.json / .md                 聚合结果 + 结论
  reports/20_curve_epoch.svg                        验证集 Macro-F1 随 epoch 变化（收敛曲线）
  reports/20_curve_loss.svg                         训练损失收敛曲线
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D          # noqa: E402
import supervised as SV   # noqa: E402
from viz import line_chart  # noqa: E402

REP = os.path.join(BASE, "reports")
SWEEP_MAX = 900
SWEEP_STEP = 10
LR_GRID = [0.1, 0.25, 0.5]
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def fit_eval(X, y, tr, va, lr, l2, epochs, record=False):
    m = SV.LogisticRegression(lr=lr, epochs=epochs, l2=l2,
                              record_every=SWEEP_STEP if record else epochs)
    t0 = time.time()
    if record:
        m.fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
    else:
        m.fit(X[tr], y[tr])
    p = m.predict(X[va])
    return {"acc": round(float((p == y[va]).mean()), 4),
            "macro_f1": round(SV.macro_f1(y[va], p), 4),
            "train_loss": round(m.loss_history[-1][1], 4),
            "w_norm": round(float(np.linalg.norm(m.w_)), 3),
            "sec": round(time.time() - t0, 2),
            "model": m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    lrs = [0.25, 0.5] if a.quick else LR_GRID
    l2s = [1e-3, 1e-1] if a.quick else L2_GRID

    d = D.load_all(os.path.join(BASE, "data"))
    texts = d["texts"]
    X, y, vocab, labels = D.build_text_matrix(texts)
    tr, te = D.group_split_by_text(texts, 0.25, seed=a.seed)
    tr_sub, tune = D.group_split_by_text(texts, 0.2, seed=a.seed + 1, indices=tr)
    folds = D.group_kfold_by_text(texts, k=5, seed=a.seed, indices=tr)
    print(f"特征 {X.shape[1]} 维 | 训练 {len(tr)}（其中调参 {len(tr_sub)} / 预算 {len(tune)}）"
          f" | 测试 {len(te)} | 5 折")

    # ---------- ① epoch 预算扫描 ----------
    sweep_rows = []
    best_ep, best_f1 = SWEEP_STEP, -1.0
    sweep_models = {}
    for l2 in (1e-3, 1e-1):
        r = fit_eval(X, y, tr_sub, tune, 0.25, l2, SWEEP_MAX, record=True)
        m = r["model"]
        sweep_models[l2] = m
        for ep, f1 in m.val_history:
            sweep_rows.append({"l2": l2, "epoch": ep, "macro_f1": round(float(f1), 4)})
        if l2 == 1e-3:
            for ep, f1 in m.val_history:
                if f1 > best_f1 + 1e-9:
                    best_f1, best_ep = float(f1), int(ep)
    epochs_budget = best_ep
    print(f"epoch 预算扫描: 最优 epoch={best_ep}（调参集 Macro-F1={round(best_f1, 4)}）")

    # ---------- ② 网格搜索 ----------
    rows, summary = [], []
    for lr in lrs:
        for l2 in l2s:
            fs, secs = [], []
            for fi, (ftr, fva) in enumerate(folds):
                r = fit_eval(X, y, ftr, fva, lr, l2, epochs_budget)
                rows.append({"lr": lr, "l2": l2, "fold": fi, "epochs": epochs_budget,
                             "acc": r["acc"], "macro_f1": r["macro_f1"],
                             "train_loss": r["train_loss"], "w_norm": r["w_norm"],
                             "sec": r["sec"]})
                fs.append(r["macro_f1"])
                secs.append(r["sec"])
            summary.append({"lr": lr, "l2": l2,
                            "cv_mean": round(float(np.mean(fs)), 4),
                            "cv_std": round(float(np.std(fs)), 4),
                            "cv_min": round(float(np.min(fs)), 4),
                            "sec_mean": round(float(np.mean(secs)), 3)})
    summary.sort(key=lambda s: (-s["cv_mean"], s["cv_std"]))
    best = summary[0]

    thr = best["cv_mean"] - best["cv_std"]
    plate = [s for s in summary if s["cv_mean"] >= thr]
    chosen = sorted(plate, key=lambda s: (-s["l2"], s["lr"]))[0]

    # ---------- ③ 测试集与对照 ----------
    final = fit_eval(X, y, tr, te, chosen["lr"], chosen["l2"], epochs_budget)
    no_l2 = fit_eval(X, y, tr, te, chosen["lr"], 0.0, epochs_budget)
    # "固定 300 轮"陷阱：强正则配置在 300 轮远未收敛
    trap = {"cfg": "lr=0.5, L2=0.1",
            "f300": fit_eval(X, y, tr, te, 0.5, 0.1, 300),
            "f900": fit_eval(X, y, tr, te, 0.5, 0.1, 900)}

    # 训练预算敏感性：把同一张网格压缩到 60 轮，看排名是否还成立
    early_budget = 60
    early = []
    for lr in lrs:
        for l2 in l2s:
            fs = [fit_eval(X, y, ftr, fva, lr, l2, early_budget)["macro_f1"]
                  for ftr, fva in folds]
            early.append({"lr": lr, "l2": l2, "cv_mean": round(float(np.mean(fs)), 4)})
    early.sort(key=lambda s: -s["cv_mean"])
    rank_480 = {(s["lr"], s["l2"]): i + 1 for i, s in enumerate(summary)}
    rank_60 = {(s["lr"], s["l2"]): i + 1 for i, s in enumerate(early)}
    budget_sensitivity = {
        "early_budget": early_budget,
        "early_best": early[0],
        "full_best": {"lr": best["lr"], "l2": best["l2"], "cv_mean": best["cv_mean"]},
        "top1_changed": (early[0]["lr"], early[0]["l2"]) != (best["lr"], best["l2"]),
        "rank_changes": sum(1 for k in rank_480 if rank_480[k] != rank_60[k]),
        "n_cfgs": len(rank_480),
        "early_table": early,
    }

    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(REP, "20_epoch_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["l2", "epoch", "macro_f1"])
        w.writeheader()
        w.writerows(sweep_rows)
    with open(os.path.join(REP, "20_grid_logreg.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    line_chart([
        {"name": f"L2=1e-3 验证F1", "x": [e for e, _ in sweep_models[1e-3].val_history],
         "y": [v for _, v in sweep_models[1e-3].val_history], "color": "#2563eb"},
        {"name": "L2=1e-1 验证F1", "x": [e for e, _ in sweep_models[1e-1].val_history],
         "y": [v for _, v in sweep_models[1e-1].val_history], "color": "#dc2626"},
    ], os.path.join(REP, "20_curve_epoch.svg"),
        title=f"验证集 Macro-F1 收敛曲线（lr=0.25，选定预算 epoch={epochs_budget}）",
        xlabel="epoch", ylabel="验证集 macro-F1")
    line_chart([
        {"name": "L2=1e-3 训练损失", "x": [e for e, _ in sweep_models[1e-3].loss_history],
         "y": [v for _, v in sweep_models[1e-3].loss_history], "color": "#2563eb"},
        {"name": "L2=1e-1 训练损失", "x": [e for e, _ in sweep_models[1e-1].loss_history],
         "y": [v for _, v in sweep_models[1e-1].loss_history], "color": "#dc2626", "dash": True},
    ], os.path.join(REP, "20_curve_loss.svg"),
        title="训练损失收敛曲线（lr=0.25）", xlabel="epoch", ylabel="train loss")

    out = {
        "split": f"group_split_by_text(test=0.25, seed={a.seed}) | "
                 f"tuning: group_split_by_text(0.2, seed={a.seed+1}, on train) | group_kfold(k=5)",
        "n_features": int(X.shape[1]), "n_train": len(tr), "n_test": len(te),
        "n_train_sub": len(tr_sub), "n_tune": len(tune),
        "epoch_budget": epochs_budget,
        "epoch_sweep_best_f1": round(best_f1, 4),
        "lr_grid": lrs, "l2_grid": l2s, "n_runs": len(rows),
        "summary": summary, "best_by_cv": best, "chosen": chosen, "plateau": plate,
        "test_with_chosen": {k: final[k] for k in ("acc", "macro_f1", "train_loss", "w_norm")},
        "test_without_l2": {k: no_l2[k] for k in ("acc", "macro_f1", "w_norm")},
        "fixed_epoch_trap": {
            "cfg": trap["cfg"],
            "300": {k: trap["f300"][k] for k in ("acc", "macro_f1", "train_loss")},
            "900": {k: trap["f900"][k] for k in ("acc", "macro_f1", "train_loss")},
        },
        "budget_sensitivity": budget_sensitivity,
    }
    with open(os.path.join(REP, "20_grid_logreg.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# 逻辑回归超参数搜索", "",
          f"- 切分：{out['split']}",
          f"- 特征 {out['n_features']} 维；训练 {len(tr)}（调参 {len(tr_sub)} / 预算 {len(tune)}）；测试 {len(te)}",
          f"- 训练预算：epoch={epochs_budget}（由 ① epoch 扫描在独立调参集上定，"
          f"该点验证 Macro-F1={round(best_f1, 4)}）",
          f"- 网格：lr ∈ {lrs} × L2 ∈ {l2s}，共 {len(rows)} 次拟合（{len(folds)} 折 × "
          f"{len(lrs)*len(l2s)} 组）", "",
          "## 搜索日志（按 CV 均值排序）", "",
          "| lr | L2 | CV Macro-F1 均值 | 折间标准差 | 最差折 | 单折耗时(s) |",
          "|---|---|---|---|---|---|"]
    for s in summary:
        md.append(f"| {s['lr']} | {s['l2']:g} | {s['cv_mean']} | {s['cv_std']} | "
                  f"{s['cv_min']} | {s['sec_mean']} |")
    md += ["", f"**CV 最高**：lr={best['lr']}, L2={best['l2']:g} → {best['cv_mean']}±{best['cv_std']}",
           f"**1-σ 平台**（CV ≥ {round(thr, 4)}）：" +
           "、".join(f"(lr={s['lr']}, L2={s['l2']:g}, CV={s['cv_mean']})" for s in plate),
           f"**最终选择**：lr={chosen['lr']}, L2={chosen['l2']:g} → {chosen['cv_mean']}±{chosen['cv_std']}",
           f"**测试集**：Acc {final['acc']}，Macro-F1 {final['macro_f1']}，‖w‖ {final['w_norm']}",
           f"**无 L2 对照**：Macro-F1 {no_l2['macro_f1']}，‖w‖ {no_l2['w_norm']}", "",
           "## 固定训练轮次的陷阱", "",
           "| 口径 | Macro-F1 | 训练损失 |", "|---|---|---|",
           f"| lr=0.5, L2=0.1，300 轮 | {trap['f300']['macro_f1']} | {trap['f300']['train_loss']} |",
           f"| lr=0.5, L2=0.1，900 轮 | {trap['f900']['macro_f1']} | {trap['f900']['train_loss']} |"]
    bs = budget_sensitivity
    md += ["", "## 训练预算敏感性（固定 60 轮 vs 480 轮）", "",
           f"- 60 轮时 CV 最高：lr={bs['early_best']['lr']}, L2={bs['early_best']['l2']:g}"
           f"（CV={bs['early_best']['cv_mean']}）",
           f"- 480 轮时 CV 最高：lr={bs['full_best']['lr']}, L2={bs['full_best']['l2']:g}"
           f"（CV={bs['full_best']['cv_mean']}）",
           f"- 第一名是否变化：{'是' if bs['top1_changed'] else '否'}；"
           f"{bs['n_cfgs']} 组配置中排名发生变化的有 {bs['rank_changes']} 组", "",
           "⇒ 超参数结论对训练预算敏感，所以本实验先把预算钉死再比超参；"
           "否则比的只是「谁没训完」。", "",
           "## 曲线", "",
           "- 验证集 Macro-F1 收敛曲线：`reports/20_curve_epoch.svg`",
           "- 训练损失收敛曲线：`reports/20_curve_loss.svg`", "",
           "## 结论", "", "见 `docs/06_超参数实验_逻辑回归.md`。"]
    with open(os.path.join(REP, "20_grid_logreg.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(json.dumps({"epoch_budget": epochs_budget, "best_by_cv": best, "chosen": chosen,
                      "test_with_chosen": out["test_with_chosen"],
                      "test_without_l2": out["test_without_l2"],
                      "fixed_epoch_trap": out["fixed_epoch_trap"]},
                     ensure_ascii=False, indent=2))
    print("plateau:", [(s["lr"], s["l2"]) for s in plate])


if __name__ == "__main__":
    main()
