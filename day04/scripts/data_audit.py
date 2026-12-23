"""数据体检 + 标注一致性分析（只读数据，不改实现）。

用法: python scripts/data_audit.py
产物: reports/10_data_audit.json, reports/10_data_audit.md
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D          # noqa: E402
import features as F      # noqa: E402
import supervised as SV   # noqa: E402

SCHEMA = {
    "users": ["user_id", "age", "dept", "device", "group_id", "signup_day"],
    "items": ["item_id", "title", "category", "owner_id", "created_ts"],
    "social": ["src", "dst", "weight"],
    "interactions": ["user_id", "item_id", "ts", "hour", "device", "action", "dwell_sec", "is_noise"],
    "texts": ["text_id", "text", "label", "label_source"],
    "context": ["user_id", "item_id", "hour", "device", "is_weekend"],
}

RULE = [
    ("ad", r"微信|代写|刷单|返利|私聊|免费领|出售"),
    ("privacy", r"手机号|身份证|住址|钥匙"),
    ("abuse", r"脑子|笑死|滚|配问|上过学|丢人"),
]


def gini(x):
    """活动量集中度: 0 完全均匀, 1 极端长尾。"""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * (idx * x).sum()) / (n * x.sum()) - (n + 1) / n)


def schema_check(d):
    alias = {"interactions": "inter"}
    out = {}
    for k, cols in SCHEMA.items():
        rows = d[alias.get(k, k)]
        missing = [c for c in cols if c not in rows[0]]
        blanks = sum(1 for r in rows for c in cols if str(r.get(c, "")).strip() == "")
        out[k] = {"rows": len(rows), "cols": cols, "missing_cols": missing, "blank_cells": blanks}
    return out


def id_checks(d):
    users = {u["user_id"] for u in d["users"]}
    items = {i["item_id"] for i in d["items"]}
    inter = d["inter"]
    dup = len(inter) - len({(r["user_id"], r["item_id"]) for r in inter})
    orphan_u = sum(1 for r in inter if r["user_id"] not in users)
    orphan_i = sum(1 for r in inter if r["item_id"] not in items)
    hour_bad = sum(1 for r in inter if not (0 <= int(r["hour"]) <= 23))
    return {"dup_user_item": dup, "orphan_user": orphan_u, "orphan_item": orphan_i,
            "hour_out_of_range": hour_bad,
            "social_self_loop": sum(1 for e in d["social"] if e["src"] == e["dst"]),
            "social_weight_range": [min(float(e["weight"]) for e in d["social"]),
                                    max(float(e["weight"]) for e in d["social"])]}


def activity_stats(d):
    per_user = np.bincount([int(r["user_id"][1:]) - 1 for r in d["inter"]],
                           minlength=len(d["users"]))
    per_item = np.bincount([int(r["item_id"][1:]) - 1 for r in d["inter"]],
                           minlength=len(d["items"]))
    q = np.percentile(per_user, [0, 10, 25, 50, 75, 90, 100]).round(1).tolist()
    return {
        "per_user_quantiles(p0,p10,p25,p50,p75,p90,p100)": q,
        "per_user_gini": round(gini(per_user), 4),
        "per_item_min_max": [int(per_item.min()), int(per_item.max())],
        "per_item_gini": round(gini(per_item), 4),
        "cold_lt3": int((per_user < 3).sum()),
        "cold_lt5": int((per_user < 5).sum()),
        "zero_inter_users": int((per_user == 0).sum()),
        "noise_ratio": round(sum(int(r["is_noise"]) for r in d["inter"]) / len(d["inter"]), 4),
        "action_dist": dict(Counter(r["action"] for r in d["inter"])),
        "dwell_mean": round(float(np.mean([float(r["dwell_sec"]) for r in d["inter"]])), 1),
    }


def context_stats(d):
    ctx = d["context"]
    return {"is_evening_ratio": round(sum(int(c["is_weekend"]) for c in ctx) / len(ctx), 4),
            "device_dist": dict(Counter(c["device"] for c in ctx)),
            "hour_hist": {str(h): sum(1 for c in ctx if int(c["hour"]) == h) for h in range(24)
                          if sum(1 for c in ctx if int(c["hour"]) == h) > 0}}


def rule_label(text):
    for lab, pat in RULE:
        if __import__("re").search(pat, text):
            return lab
    return "normal"


def cohen_kappa(a, b, labels):
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    return round((po - pe) / (1 - pe), 4)


def annotation_consistency(d):
    texts = d["texts"]
    gold = [t["label"] for t in texts]
    rule = [rule_label(t["text"]) for t in texts]
    labels = sorted(set(gold))
    out = {"overall_kappa_rule_vs_gold": cohen_kappa(gold, rule, labels),
           "overall_agree": round(sum(1 for a, b in zip(gold, rule) if a == b) / len(gold), 4),
           "per_class_recall_of_rule": {}}
    for c in labels:
        idx = [i for i, g in enumerate(gold) if g == c]
        out["per_class_recall_of_rule"][c] = round(
            sum(1 for i in idx if rule[i] == c) / len(idx), 4)
    # 按标注组拆分
    for src in ("groupA", "groupB"):
        sub = [i for i, t in enumerate(texts) if t["label_source"] == src]
        g = [gold[i] for i in sub]
        r = [rule[i] for i in sub]
        out[f"{src}_n"] = len(sub)
        out[f"{src}_kappa"] = cohen_kappa(g, r, labels)
        out[f"{src}_agree"] = round(sum(1 for a, b in zip(g, r) if a == b) / len(sub), 4)
    # 交叉验证: 只在 groupA 上训练, 分别看 groupA / groupB 的准确率
    X, y, _, labels2 = D.build_text_matrix(texts)
    idxA = np.array([i for i, t in enumerate(texts) if t["label_source"] == "groupA"])
    idxB = np.array([i for i, t in enumerate(texts) if t["label_source"] == "groupB"])
    tr, _ = D.train_test_split(list(idxA), 0.2, seed=7)   # 80% 的 A 组做训练
    m = SV.GaussianNB().fit(X[tr], y[tr])
    accA = float((m.predict(X[idxA]) == y[idxA]).mean())
    accB = float((m.predict(X[idxB]) == y[idxB]).mean())
    out.update({"nb_train_on_A_n": len(tr), "nb_acc_on_A": round(accA, 4),
                "nb_acc_on_B": round(accB, 4),
                "estimated_B_noise": round(1 - accB, 4),
                "labels": labels2})
    return out


def class_overlap(d):
    """类间 2-gram 集合 Jaccard，说明"为什么存在难分样本"。"""
    per = {}
    for lab in sorted({t["label"] for t in d["texts"]}):
        s = set()
        for t in d["texts"]:
            if t["label"] == lab:
                s |= {g for g in F.char_ngrams(t["text"], (2,))}
        per[lab] = s
    labs = sorted(per)
    mat = {}
    for a in labs:
        mat[a] = {b: round(len(per[a] & per[b]) / len(per[a] | per[b]), 4) for b in labs}
    return mat


def main():
    t0 = time.time()
    d = D.load_all(os.path.join(BASE, "data"))
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "schema": schema_check(d),
        "id_checks": id_checks(d),
        "activity": activity_stats(d),
        "context": context_stats(d),
        "annotation": annotation_consistency(d),
        "class_ngram_jaccard": class_overlap(d),
        "text_dup": len(d["texts"]) - len({t["text"] for t in d["texts"]}),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.join(BASE, "reports"), exist_ok=True)
    with open(os.path.join(BASE, "reports", "10_data_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    a, an = out["activity"], out["annotation"]
    md = [
        "# 数据体检报告（脚本自动生成）", "",
        f"生成时间 {out['generated_at']}，耗时 {out['elapsed_sec']}s", "",
        "## 规模", "",
        "| 表 | 行数 | 字段 | 空值 |", "|---|---|---|---|",
    ]
    for k, v in out["schema"].items():
        md.append(f"| {k} | {v['rows']} | {len(v['cols'])} | {v['blank_cells']} |")
    md += ["", "## 主键与取值", "", f"```\n{json.dumps(out['id_checks'], ensure_ascii=False)}\n```",
           "", "## 活跃度长尾", "",
           f"- 每用户交互分位 (p0/p10/p25/p50/p75/p90/p100): {a['per_user_quantiles(p0,p10,p25,p50,p75,p90,p100)']}",
           f"- 每用户 Gini: {a['per_user_gini']}；每物品 Gini: {a['per_item_gini']}",
           f"- 冷启动用户(<3 条): {a['cold_lt3']}；零交互用户: {a['zero_inter_users']}",
           f"- 误点噪声比例: {a['noise_ratio']}；行为分布 {a['action_dist']}", "",
           "## 标注一致性", "",
           f"- 规则标注器 vs 金标 Kappa: {an['overall_kappa_rule_vs_gold']}，一致率 {an['overall_agree']}",
           f"- groupA 一致率 {an['groupA_agree']} / Kappa {an['groupA_kappa']}（n={an['groupA_n']}）",
           f"- groupB 一致率 {an['groupB_agree']} / Kappa {an['groupB_kappa']}（n={an['groupB_n']}）",
           f"- 仅在 A 组训练的高斯 NB：A 组 Acc {an['nb_acc_on_A']}，B 组 Acc {an['nb_acc_on_B']}"
           f" → 估计 B 组噪声率 {an['estimated_B_noise']}", "",
           "## 类间 2-gram 重叠（Jaccard）", "",
           "| | " + " | ".join(sorted(out["class_ngram_jaccard"])) + " |",
           "|---|" + "---|" * len(out["class_ngram_jaccard"])]
    for lab, row in out["class_ngram_jaccard"].items():
        md.append(f"| {lab} | " + " | ".join(str(row[c]) for c in sorted(row)) + " |")
    with open(os.path.join(BASE, "reports", "10_data_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
