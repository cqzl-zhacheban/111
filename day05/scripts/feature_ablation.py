"""特征消融：单字 vs 单字+二元 vs 单字+二元+统计特征。

用法: python scripts/feature_ablation.py
产物: reports/11_feature_ablation.json / .md

切分口径: 按文本内容分组切分（同一条模板只落在一侧），避免模板重复带来的泄漏。
"""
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


def macro_f1(y, p):
    f1s = []
    for c in sorted(set(y)):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def run(texts, cfg):
    """cfg: dict(ns, min_df, stats, idf)"""
    Xg, vocab, _ = F.build_text_features([t["text"] for t in texts], ns=cfg["ns"],
                                         min_df=cfg["min_df"], use_idf=cfg["idf"])
    parts = [Xg]
    if cfg["stats"]:
        Xs, _ = F.text_stats([t["text"] for t in texts])
        parts.append(Xs)
    X = np.hstack(parts)
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    tr, te = D.group_split_by_text(texts, 0.25, seed=7)
    out = {"n_features": int(X.shape[1]), "n_train": len(tr), "n_test": len(te)}
    for name, model in [("nb", SV.GaussianNB()),
                        ("knn3", SV.KNN(k=3)),
                        ("logreg", SV.LogisticRegression(lr=0.5, epochs=200, l2=0.001))]:
        t0 = time.time()
        model.fit(X[tr], y[tr])
        p = model.predict(X[te])
        out[name] = {"acc": round(float((p == y[te]).mean()), 4),
                     "macro_f1": round(macro_f1(y[te], p), 4),
                     "sec": round(time.time() - t0, 2)}
    return out


def main():
    d = D.load_all(os.path.join(BASE, "data"))
    texts = d["texts"]
    cfgs = {
        "A. 基线单字(unigram)": dict(ns=(1,), min_df=2, stats=False, idf=False),
        "B. 单字+二元(uni+bi)": dict(ns=(1, 2), min_df=2, stats=False, idf=False),
        "C. uni+bi+idf": dict(ns=(1, 2), min_df=2, stats=False, idf=True),
        "D. uni+bi+idf+统计特征(采用方案)": dict(ns=(1, 2), min_df=2, stats=True, idf=True),
        "E. 只二元(bigram)": dict(ns=(2,), min_df=2, stats=False, idf=True),
    }
    out = {k: run(texts, v) for k, v in cfgs.items()}
    res = {"split": "group_split_by_text(test_ratio=0.25, seed=7)",
           "unique_texts": len({t["text"] for t in texts}),
           "n_texts": len(texts), "results": out}
    with open(os.path.join(BASE, "reports", "11_feature_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    md = ["# 特征消融", "",
          f"数据: {res['n_texts']} 条文本 / {res['unique_texts']} 种唯一写法；切分: {res['split']}", "",
          "| 特征方案 | 维度 | NB Macro-F1 | KNN(k=3) Macro-F1 | 逻辑回归 Macro-F1 |",
          "|---|---|---|---|---|"]
    for k, v in out.items():
        md.append(f"| {k} | {v['n_features']} | {v['nb']['macro_f1']} | "
                  f"{v['knn3']['macro_f1']} | {v['logreg']['macro_f1']} |")
    md += ["", "结论见 docs/05_特征工程说明.md"]
    with open(os.path.join(BASE, "reports", "11_feature_ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
