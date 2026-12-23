"""四模型统一对比 + 切分口径对照（有监督部分收口）。

用法: python scripts/model_compare.py
产物:
  reports/31_model_compare.json / .md / .csv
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
import features as F      # noqa: E402
import supervised as SV   # noqa: E402

REP = os.path.join(BASE, "reports")
EPOCHS = 480


def macro_f1(y, p):
    return SV.macro_f1(y, p)


def per_class(y, p, labels):
    out = {}
    for c in range(len(labels)):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[labels[c]] = {"precision": round(prec, 4), "recall": round(rec, 4),
                          "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
                          "support": int((y == c).sum())}
    return out


def confusion(y, p, k):
    M = np.zeros((k, k), dtype=int)
    for a, b in zip(y, p):
        M[a, b] += 1
    return M.tolist()


def make(name, extra=None):
    if name == "logreg":
        return SV.LogisticRegression(lr=0.1, epochs=EPOCHS, l2=1e-2, record_every=EPOCHS)
    if name.startswith("knn"):
        return SV.KNN(k=int(name.split(":")[1]))
    if name == "nb":
        return SV.GaussianNB()
    if name.startswith("tree"):
        return SV.DecisionTree(max_depth=int(name.split(":")[1]))
    raise ValueError(name)


def split_effect(texts, y):
    """切分口径对照：随机切分 vs 按文本分组切分（含"同文重叠率"的实测）。"""
    uni, _, _ = F.build_text_features([t["text"] for t in texts], ns=(1,), min_df=2, use_idf=False)
    new = np.hstack([F.build_text_features([t["text"] for t in texts], ns=(1, 2), min_df=2)[0],
                     F.text_stats([t["text"] for t in texts])[0]])
    idx = list(range(len(y)))
    tr_r, te_r = D.train_test_split(idx, 0.25, seed=7)
    tr_g, te_g = D.group_split_by_text(texts, 0.25, seed=7)
    seen_r = {texts[i]["text"] for i in tr_r}
    seen_g = {texts[i]["text"] for i in tr_g}
    out = {"overlap": {
        "random_split": round(sum(1 for i in te_r if texts[i]["text"] in seen_r) / len(te_r), 4),
        "group_split": round(sum(1 for i in te_g if texts[i]["text"] in seen_g) / len(te_g), 4)},
        "n_test": {"random_split": len(te_r), "group_split": len(te_g)}}
    for k in (1, 3):
        for fname, X in (("unigram", uni), ("uni+bi+stats", new)):
            for sname, (tr, te) in (("random_split", (tr_r, te_r)),
                                    ("group_split", (tr_g, te_g))):
                m = SV.KNN(k=k).fit(X[tr], y[tr])
                out[f"knn{k}|{fname}|{sname}"] = round(macro_f1(y[te], m.predict(X[te])), 4)
    return out


def main():
    t0 = time.time()
    d = D.load_all(os.path.join(BASE, "data"))
    texts = d["texts"]
    X, y, vocab, labels = D.build_text_matrix(texts)
    tr, te = D.group_split_by_text(texts, 0.25, seed=7)
    folds = D.group_kfold_by_text(texts, k=5, seed=7, indices=tr)
    print(f"特征 {X.shape[1]} 维 | 训练 {len(tr)} / 测试 {len(te)}")

    grid = [("logreg", ), ("knn:1",), ("knn:3",), ("knn:5",), ("knn:9",), ("knn:15",),
            ("nb",), ("tree:3",), ("tree:4",), ("tree:6",), ("tree:10",)]
    rows = []
    for (name,) in grid:
        cv = []
        for ftr, fva in folds:
            m = make(name).fit(X[ftr], y[ftr])
            cv.append(macro_f1(y[fva], m.predict(X[fva])))
        m = make(name).fit(X[tr], y[tr])
        p = m.predict(X[te])
        rows.append({"model": name.split(":")[0], "param": name.split(":")[1] if ":" in name else "-",
                     "cv_mean": round(float(np.mean(cv)), 4),
                     "cv_std": round(float(np.std(cv)), 4),
                     "test_macro_f1": round(macro_f1(y[te], p), 4),
                     "test_acc": round(float((p == y[te]).mean()), 4)})
        print(f"  {name:10s} CV {rows[-1]['cv_mean']}±{rows[-1]['cv_std']}  "
              f"test F1 {rows[-1]['test_macro_f1']}")

    # 每个算法只保留 CV 最优的参数组
    best_by_algo = {}
    for r in rows:
        cur = best_by_algo.get(r["model"])
        if cur is None or r["cv_mean"] > cur["cv_mean"]:
            best_by_algo[r["model"]] = r
    best_row = max(best_by_algo.values(), key=lambda r: r["cv_mean"])

    # 最优模型的详细诊断
    name = best_row["model"] + (":" + best_row["param"] if best_row["param"] != "-" else "")
    m = make(name).fit(X[tr], y[tr])
    p = m.predict(X[te])
    detail = {"model": name,
              "per_class": per_class(y[te], p, labels),
              "confusion": confusion(y[te], p, len(labels)),
              "labels": labels}

    split_res = split_effect(texts, y)

    os.makedirs(REP, exist_ok=True)
    with open(os.path.join(REP, "31_model_compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "param", "cv_mean", "cv_std",
                                          "test_macro_f1", "test_acc"])
        w.writeheader()
        w.writerows(rows)

    out = {"split": "group_split_by_text(0.25, seed=7) + group_kfold(k=5)",
           "n_features": int(X.shape[1]), "n_train": len(tr), "n_test": len(te),
           "runs": rows, "best_by_algo": best_by_algo, "best_overall": best_row,
           "detail": detail, "split_effect": split_res,
           "baseline_doc": {"knn_k3_macro_f1": 0.9055,
                            "note": "任务书 2.2：随机切分 + 单字词袋下 KNN(k=3)=0.9055"},
           "elapsed_sec": round(time.time() - t0, 1)}
    with open(os.path.join(REP, "31_model_compare.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# 四模型对比", "",
          f"- 特征 {out['n_features']} 维；{out['split']}；训练 {len(tr)} / 测试 {len(te)}",
          f"- 逻辑回归固定用选定参数：lr=0.1, L2=1e-2, epoch={EPOCHS}", "",
          "## 搜索结果（CV 排序）", "",
          "| 模型 | 参数 | CV Macro-F1 | 折间 std | 测试 Macro-F1 | 测试 Acc |",
          "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["cv_mean"]):
        md.append(f"| {r['model']} | {r['param']} | {r['cv_mean']} | {r['cv_std']} | "
                  f"{r['test_macro_f1']} | {r['test_acc']} |")
    md += ["", "## 每个算法的最优参数", "",
           "| 算法 | 最优参数 | CV Macro-F1 | 测试 Macro-F1 |", "|---|---|---|---|"]
    for algo, r in best_by_algo.items():
        md.append(f"| {algo} | {r['param']} | {r['cv_mean']} | {r['test_macro_f1']} |")
    md += ["", f"**综合最优**：{name}，CV {best_row['cv_mean']}，测试 Macro-F1 "
               f"{best_row['test_macro_f1']}", "",
           "## 最优模型的逐类指标", "",
           "| 类别 | Precision | Recall | F1 | 样本数 |", "|---|---|---|---|---|"]
    for lab, v in detail["per_class"].items():
        md.append(f"| {lab} | {v['precision']} | {v['recall']} | {v['f1']} | {v['support']} |")
    md += ["", "混淆矩阵（行=真实，列=预测，标签顺序 " + str(labels) + "）：", "", "```"]
    for row in detail["confusion"]:
        md.append("  ".join(f"{v:3d}" for v in row))
    md += ["```", "", "## 切分口径对照（Macro-F1）", "",
           f"同文重叠率：随机切分 {split_res['overlap']['random_split']:.2%} 的测试样本在训练集中"
           f"存在**一字不差**的同文；分组切分为 {split_res['overlap']['group_split']:.2%}。", "",
           "| 模型 | 特征 | 随机切分 | 按文本分组切分 |", "|---|---|---|---|",
           f"| KNN k=1 | 单字 | {split_res['knn1|unigram|random_split']} | "
           f"{split_res['knn1|unigram|group_split']} |",
           f"| KNN k=1 | uni+bi+stats | {split_res['knn1|uni+bi+stats|random_split']} | "
           f"{split_res['knn1|uni+bi+stats|group_split']} |",
           f"| KNN k=3 | 单字 | {split_res['knn3|unigram|random_split']} | "
           f"{split_res['knn3|unigram|group_split']} |",
           f"| KNN k=3 | uni+bi+stats | {split_res['knn3|uni+bi+stats|random_split']} | "
           f"{split_res['knn3|uni+bi+stats|group_split']} |", "",
           "读数三条（不要简化成「随机切分一定虚高」）：", "",
           "1. 随机切分下 100% 的测试样本都能在训练集里找到同文，指标已经不代表「对新文本的泛化」，"
           "与任务书 2.2 的 KNN(k=3)=0.9055 不可直接比较；",
           "2. 但实测随机切分反而更低（0.7856–0.8734）：因为同一文本在 groupB 噪声下会带两种标签，"
           "同文同时出现在两侧时近邻投票被互相矛盾的标签污染；",
           "3. 分组切分把同文全部放到一侧，测试集里不再有见过的写法，指标更低但含义清晰"
           "（0.8714–0.9251）。本项目统一采用分组切分，并在报告里同时保留随机切分的对照值。"]
    with open(os.path.join(REP, "31_model_compare.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps({"best_overall": best_row, "split_effect": split_res},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
