"""推荐可解释性：理由链。

三条证据线，全部是「可以用数据复算」的事实，不是模型自述：
  1) 共同交互（co_view）：你读过的物品 a 与候选 j 被同一批人共读，给出共读人数；
  2) 社交邻居（social）：你的社交邻居中有多少人交互过候选 j；
  3) 热门支撑（popularity）：候选 j 的全局交互人数与排名分位。

渲染分两层：
  facts  —— 结构化、可复算（页面/报告直接展示，评审可对账）
  text   —— 模板句；若传了 llm，则请它润色，但润色结果要过「不引入新书名号」的守卫，
            失败就退回模板句（part 3 必做项要求"解释可信"，宁可朴素也不要编造）。
"""
import numpy as np

TYPE_NAMES = {"co_view": "共同阅读", "social": "社交邻居", "popularity": "热门度"}


class Reasoner:
    def __init__(self, R, items, S_item, W, pop=None, llm=None):
        """R: (n_u, n_m) 交互矩阵；S_item: 物品-物品相似度（ItemKNN 的 S_）；
        W: 社交邻接；pop: 每物品交互人数（默认从 R 现算）。"""
        self.R = (R > 0).astype(np.int8)
        self.items = items
        self.S = S_item
        self.W = W
        self.pop = R.sum(axis=0) if pop is None else pop
        self.order = np.argsort(-self.pop)
        self.rank = np.empty_like(self.order)
        self.rank[self.order] = np.arange(len(self.order))
        self.n_u = R.shape[0]
        self.llm = llm

    # ---------- 三类事实 ----------
    def co_view(self, i, j, topn=1):
        """在用户 i 读过的物品里，找与 j 共读人数最多的一批（用共现次数，不用相似度猜）。"""
        seen = np.where(self.R[i] > 0)[0]
        seen = seen[seen != j]
        if len(seen) == 0:
            return []
        inter = (self.R[:, seen].T @ self.R[:, j]).astype(int)   # 每个已读物品与 j 的共读人数
        if inter.max() <= 0:
            return []
        idx = np.argsort(-inter)[:topn]
        out = []
        for t in idx:
            a = int(seen[t])
            cnt = int(inter[t])
            if cnt <= 0:
                continue
            out.append({"type": "co_view",
                        "anchor_item": self.items[a]["item_id"],
                        "anchor_title": self.items[a]["title"],
                        "co_count": cnt,
                        "sim": round(float(self.S[a, j]), 4)})
        return out

    def social(self, i, j):
        nb = np.where(self.W[i] > 0)[0]
        if len(nb) == 0:
            return []
        hit = int(self.R[nb, j].sum())
        if hit <= 0:
            return []
        return [{"type": "social", "neighbor_n": int(len(nb)), "neighbor_hit": hit,
                 "ratio": round(hit / len(nb), 3)}]

    def popularity(self, j):
        n = int(self.pop[j])
        if n <= 0:
            return []
        return [{"type": "popularity", "pop": n, "rank": int(self.rank[j]) + 1,
                 "total_items": len(self.pop),
                 "percentile": round(1 - float(self.rank[j]) / len(self.pop), 3)}]

    # ---------- 组装 ----------
    def facts(self, i, j):
        f = self.co_view(i, j) + self.social(i, j) + self.popularity(j)
        return f

    @staticmethod
    def template_text(facts):
        parts = []
        for f in facts:
            if f["type"] == "co_view" and len(parts) < 2:
                parts.append(f"你读过《{f['anchor_title']}》，它与本条被 {f['co_count']} 人共读")
            elif f["type"] == "social":
                parts.append(f"你的 {f['neighbor_hit']}/{f['neighbor_n']} 位同学也看过")
            elif f["type"] == "popularity":
                parts.append(f"全站 {f['pop']} 人看过（热度前 {round(f['percentile'] * 100)}%）")
        return "；".join(parts[:3]) + "。" if parts else "暂无足够依据。"

    def explain(self, i, j, item=None):
        it = item or self.items[j]
        facts = self.facts(i, j)
        tpl = self.template_text(facts)
        text, polished = tpl, False
        if self.llm is not None and facts:
            cand = self.llm.explain("", it["title"], tpl)
            titles = {f["anchor_title"] for f in facts if f["type"] == "co_view"}
            # 守卫：润色不得引入事实之外的书名号内容（否则视为编造，回退模板句）
            import re
            quoted = set(re.findall(r"《(.+?)》", cand))
            if cand and quoted <= titles:
                text, polished = cand, True
        return {"item_id": it["item_id"], "title": it["title"], "category": it["category"],
                "facts": facts, "reason": text,
                "reason_types": sorted({TYPE_NAMES[f["type"]] for f in facts}),
                "polished": polished}

    # ---------- 复核 ----------
    def verify(self, i, j, facts):
        """用矩阵原值复算每条事实，返回逐条是否成立。"""
        ok = []
        for f in facts:
            if f["type"] == "co_view":
                a = int(f["anchor_item"][1:]) - 1
                cnt = int(((self.R[:, a] > 0) & (self.R[:, j] > 0)).sum())
                ok.append(cnt == f["co_count"] and cnt > 0)
            elif f["type"] == "social":
                nb = np.where(self.W[i] > 0)[0]
                ok.append(int(self.R[nb, j].sum()) == f["neighbor_hit"])
            elif f["type"] == "popularity":
                ok.append(int(self.pop[j]) == f["pop"])
        return ok
