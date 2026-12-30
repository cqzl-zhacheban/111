"""可解释性审计 + Web 闭环冒烟。

用法: python scripts/explain_audit.py
产物: reports/90_explain_audit.{json,md} + reports/90_reason_types.svg
"""
import json
import os
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D           # noqa: E402
import explain as EX       # noqa: E402
import llm_client as LC    # noqa: E402
import recommend as RC     # noqa: E402
from viz import bar_chart  # noqa: E402

REP = os.path.join(BASE, "reports")
K = 10
N_USER = 100


def main():
    d = D.load_all(os.path.join(BASE, "data"))
    n_u, n_i = len(d["users"]), len(d["items"])
    R = D.build_matrix(d["inter"], n_u, n_i)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    model = RC.ItemKNN(topk=30).fit(R)
    S = model.score(R)
    S[R > 0] = -np.inf
    order = np.argsort(-S, axis=1)[:, :K]

    rng = np.random.default_rng(3)
    users = rng.choice(n_u, size=N_USER, replace=False)
    plain = EX.Reasoner(R, d["items"], model.S_, W)
    withllm = EX.Reasoner(R, d["items"], model.S_, W, llm=LC.LLMClient())

    t0 = time.perf_counter()
    n_items, has_fact, covered = 0, 0, 0
    types = {"co_view": 0, "social": 0, "popularity": 0}
    fact_n = []
    verified, verify_total = 0, 0
    empty = 0
    sample = []
    for i in users:
        for j in order[i]:
            e = plain.explain(i, int(j))
            n_items += 1
            f = e["facts"]
            fact_n.append(len(f))
            has_fact += int(len(f) > 0)
            covered += int(len(e["reason_types"]) >= 2)
            for x in f:
                types[x["type"]] += 1
            if not f:
                empty += 1
            ok = plain.verify(i, int(j), f)
            verified += sum(1 for v in ok if v)
            verify_total += len(ok)
            if len(sample) < 3:
                sample.append({"user": d["users"][i]["user_id"], "item": e["title"],
                               "reason": e["reason"], "facts": f,
                               "reason_types": e["reason_types"]})
    explain_sec = time.perf_counter() - t0

    # LLM 润色：一致率与回落率
    polished, fallback, guard_block = 0, 0, 0
    for i in users[:20]:
        for j in order[i][:5]:
            e = withllm.explain(i, int(j))
            if e["polished"]:
                polished += 1
            else:
                fallback += 1
    polish_total = polished + fallback

    out = {
        "config": {"k": K, "n_users": N_USER, "n_items": n_items,
                   "model": "ItemKNN30"},
        "coverage": {"has_any_fact": f"{has_fact}/{n_items}",
                     "has_any_fact_rate": round(has_fact / n_items, 4),
                     "two_or_more_types": f"{covered}/{n_items}",
                     "two_or_more_types_rate": round(covered / n_items, 4),
                     "no_fact": empty},
        "fact_types": types,
        "facts_per_item_mean": round(float(np.mean(fact_n)), 2),
        "verifiable": {"ok": verified, "total": verify_total,
                       "rate": round(verified / max(verify_total, 1), 4)},
        "polish": {"total": polish_total, "polished": polished,
                   "fallback_template": fallback,
                   "polish_rate": round(polished / max(polish_total, 1), 4)},
        "explain_sec": round(explain_sec, 2),
        "samples": sample,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2)[:2000])

    bar_chart([{"name": "共同阅读", "value": types["co_view"], "color": "#2563eb"},
               {"name": "社交邻居", "value": types["social"], "color": "#059669"},
               {"name": "全站热度", "value": types["popularity"], "color": "#d97706"}],
              os.path.join(REP, "90_reason_types.svg"),
              title=f"理由链证据类型分布（{n_items} 条推荐）", ylabel="条数")

    with open(os.path.join(REP, "90_explain_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    md = ["# 可解释性审计", "",
          f"{N_USER} 个随机用户 × Top-{K} = {n_items} 条推荐，模型 ItemKNN30，"
          f"生成理由耗时 {out['explain_sec']} s", "",
          "## 1. 覆盖", "",
          f"- 至少 1 条依据：**{has_fact}/{n_items}"
          f"（{out['coverage']['has_any_fact_rate'] * 100:.1f}%）**",
          f"- 至少 2 类依据：**{covered}/{n_items}"
          f"（{out['coverage']['two_or_more_types_rate'] * 100:.1f}%）**",
          f"- 无依据（只能输出「暂无足够依据」）：{empty} 条",
          f"- 每条推荐平均 {out['facts_per_item_mean']} 条事实", "",
          "## 2. 证据类型分布", "",
          "| 类型 | 条数 |", "|---|---|"]
    for k, v in types.items():
        md.append(f"| {k} | {v} |")
    md += ["", "## 3. 可复算性", "",
           f"用交互矩阵逐条重算（共读人数 / 邻居命中数 / 全局热度），"
           f"**{verified}/{verify_total} 成立（{out['verifiable']['rate'] * 100:.1f}%）**", "",
           f"## 4. LLM 润色", "",
           f"抽样 {polish_total} 条：润色通过守卫 {polished} 条，回退模板句 {fallback} 条"
           f"（润色率 {out['polish']['polish_rate'] * 100:.1f}%）。",
           "守卫规则：润色文本里的书名号内容必须属于事实中的锚点物品，否则判为编造并回退。", "",
           "## 5. 示例", ""]
    for s in sample:
        md.append(f"- **{s['item']}**（{s['user']}）：{s['reason']}")
        md.append(f"  - 依据类型：{' / '.join(s['reason_types']) or '无'}")
        for f in s["facts"]:
            md.append(f"  - `{json.dumps(f, ensure_ascii=False)}`")
    with open(os.path.join(REP, "90_explain_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("done")


if __name__ == "__main__":
    main()
