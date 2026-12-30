"""大模型审核模块审计：旧实现 vs 新实现。

用法: python scripts/llm_audit.py
产物: reports/70_llm_audit.{json,md}

指标定义（统一）：
  可回溯 = 标签非 normal 时 evidence.quote 非空 且 text[start:end]==quote 且 quote 命中该类关键词
          label 为 normal 时 quote 必须为空（空证据即"未命中"，属正确结论）
  命中词回溯率（旧口径的严格版）= 非 normal 样本中 quote 覆盖关键词的比例
"""
import json
import os
import re
import sys
import time

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D            # noqa: E402
import llm_client as LC     # noqa: E402

REP = os.path.join(BASE, "reports")


def macro_f1(y_true, y_pred, labels):
    f1s = []
    per = {}
    for lb in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p == lb)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lb and p == lb)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lb and p != lb)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per[lb] = {"p": round(prec, 4), "r": round(rec, 4), "f1": round(f1, 4),
                   "n": sum(1 for t in y_true if t == lb)}
    return round(sum(f1s) / len(f1s), 4), per


def audit_old(texts, n=200):
    cli = LC.LLMClient(legacy=True)
    y_t, y_p, traceable, nonempty, hit_kw, uniq = [], [], 0, 0, 0, {}
    for t in texts[:n]:
        r = cli.moderate(t["text"])
        ev = r.get("evidence", "")
        y_t.append(t["label"])
        y_p.append(r["label"])
        nonempty += int(bool(ev))
        traceable += int(bool(ev) and ev in t["text"])
        if r["label"] != "normal":
            hit_kw += int(bool(ev) and any(w in ev.lower()
                                           for w in LC.LABEL_WORDS.get(r["label"], [])))
        uniq[ev] = uniq.get(ev, 0) + 1
    acc = sum(1 for a, b in zip(y_t, y_p) if a == b) / len(y_t)
    mf1, per = macro_f1(y_t, y_p, LC.LABELS)
    n_non_normal = sum(1 for t in texts[:n] if t["label"] != "normal")
    return {"n": n, "acc": round(acc, 4), "macro_f1": mf1, "per_class": per,
            "evidence_nonempty": nonempty, "evidence_substring": traceable,
            "evidence_hit_keyword": hit_kw, "n_non_normal_truth": n_non_normal,
            "distinct_evidence": len(uniq),
            "top_evidence": sorted(uniq.items(), key=lambda x: -x[1])[:5]}


def audit_new(texts, n=200):
    cli = LC.LLMClient()
    t0 = time.time()
    y_t, y_p, ok_trace, lens, uniq, conf_by_label = [], [], 0, [], {}, {}
    for t in texts[:n]:
        r = cli.moderate(t["text"])
        y_t.append(t["label"])
        y_p.append(r["label"])
        ev = r["evidence"]
        q, s, e = ev["quote"], ev["start"], ev["end"]
        if r["label"] == "normal":
            ok = (q == "" and s == -1 and e == -1)
        else:
            ok = (q != "" and 0 <= s < e <= len(t["text"]) and t["text"][s:e] == q
                  and any(w in q.lower() for w in LC.LABEL_WORDS.get(r["label"], [])))
        ok_trace += int(ok)
        lens.append(len(q))
        uniq[q] = uniq.get(q, 0) + 1
        conf_by_label.setdefault(r["label"], []).append(r["confidence"])
    acc = sum(1 for a, b in zip(y_t, y_p) if a == b) / len(y_t)
    mf1, per = macro_f1(y_t, y_p, LC.LABELS)
    conf_stat = {k: {"mean": round(sum(v) / len(v), 3), "distinct": len(set(v))}
                 for k, v in conf_by_label.items()}
    return {"n": n, "acc": round(acc, 4), "macro_f1": mf1, "per_class": per,
            "evidence_traceable": ok_trace, "distinct_evidence": len(uniq),
            "evidence_len_mean": round(sum(lens) / len(lens), 2) if lens else 0,
            "confidence_by_label": conf_stat,
            "stats": dict(cli.stats), "sec": round(time.time() - t0, 2),
            "top_evidence": sorted(uniq.items(), key=lambda x: -x[1])[:5]}


def robustness_probe():
    """解析健壮性：故意喂 6 种坏输出，看 repair_json / moderate 是否兜住。"""
    cases = {
        "带markdown围栏": "```json\n{\"label\":\"ad\",\"confidence\":0.8}\n```",
        "前后有解释文字": "好的，结果如下：{\"label\":\"abuse\",\"confidence\":0.7} 以上。",
        "截断缺右括号": "{\"label\":\"privacy\",\"confidence\":0.9,\"evidence\":{\"quote\":\"身份证\"",
        "尾随逗号": "{\"label\":\"ad\",\"confidence\":0.5,}",
        "中文引号": "{“label”:“ad”,“confidence”:0.6}",
        "完全非JSON": "这条内容看起来是广告，建议删除。",
    }
    out = {}
    for name, raw in cases.items():
        obj = LC.repair_json(raw)
        out[name] = {"repaired": obj is not None,
                     "label": (obj or {}).get("label")}
    # 端到端：远程后端不可达时必须降级且仍给出可回溯结论
    cli = LC.LLMClient(backend="local", base_url="http://127.0.0.1:9/v1", timeout=1)
    r = cli.moderate("专业代写课程论文，包过，加微信详聊")
    out["远程不可达降级"] = {"label": r["label"], "evidence_ok": r["evidence_ok"],
                             "degraded": cli.stats["degraded"]}
    return out


def main():
    d = D.load_all(os.path.join(BASE, "data"))
    texts = d["texts"]
    old = audit_old(texts)
    new = audit_new(texts)
    rob = robustness_probe()
    print("[old]", {k: old[k] for k in ("acc", "macro_f1", "evidence_nonempty",
                                        "evidence_substring", "evidence_hit_keyword",
                                        "distinct_evidence")})
    print("[new]", {k: new[k] for k in ("acc", "macro_f1", "evidence_traceable",
                                        "distinct_evidence", "evidence_len_mean", "sec")})
    print("[new stats]", new["stats"])
    print("[robust]", json.dumps(rob, ensure_ascii=False))

    out = {"old": old, "new": new, "robustness": rob,
           "doc_baseline": {"acc": 0.825, "macro_f1": 0.8091,
                            "evidence_traceable": "96/200"}}
    with open(os.path.join(REP, "70_llm_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# 大模型审核模块审计", "",
          "## 1. 旧实现（基线）", "",
          f"- 200 条：Acc {old['acc']}，Macro-F1 {old['macro_f1']}",
          f"- evidence 非空 {old['evidence_nonempty']}/200，是原文子串 "
          f"{old['evidence_substring']}/200，**命中该类关键词 {old['evidence_hit_keyword']}/200**",
          f"- 真值非 normal 条数 {old['n_non_normal_truth']}，不同写法 {old['distinct_evidence']} 种",
          "", "## 2. 新实现", "",
          f"- 200 条：Acc {new['acc']}，Macro-F1 {new['macro_f1']}",
          f"- **证据可回溯（quote 非空 + text[start:end]==quote + 含关键词）"
          f"{new['evidence_traceable']}/200**",
          f"- 证据平均长度 {new['evidence_len_mean']} 字，不同写法 {new['distinct_evidence']} 种",
          f"- 耗时 {new['sec']} s，调用统计 {json.dumps(new['stats'], ensure_ascii=False)}",
          "", "### 置信度分布（旧实现恒 0.62）", "",
          "| label | 置信度均值 | 不同取值数 |", "|---|---|---|"]
    for k, v in new["confidence_by_label"].items():
        md.append(f"| {k} | {v['mean']} | {v['distinct']} |")
    md += ["", "## 3. 解析健壮性", "", "| 用例 | 修复成功 | 解析出的 label |", "|---|---|---|"]
    for k, v in rob.items():
        md.append(f"| {k} | {v.get('repaired', v.get('evidence_ok'))} | {v.get('label')} |")
    md += ["", "## 4. 逐类别的精确率/召回（新实现）", "",
           "| label | P | R | F1 | 样本数 |", "|---|---|---|---|---|"]
    for k, v in new["per_class"].items():
        md.append(f"| {k} | {v['p']} | {v['r']} | {v['f1']} | {v['n']} |")
    with open(os.path.join(REP, "70_llm_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("done")


if __name__ == "__main__":
    main()
