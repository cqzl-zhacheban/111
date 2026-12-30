"""环境与基线自检（只读，不改任何实现）。

用法: python scripts/smoke.py
产物: reports/00_smoke.json
作用: 记录环境、数据规模、基线可运行性，并对 5 处可疑实现做最小化复现，
      为 docs/03_与注释不一致清单.md 提供可复算的证据。
"""
import json
import os
import platform
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D          # noqa: E402
import llm_client as LC   # noqa: E402
import recommend as RC    # noqa: E402
import supervised as SV   # noqa: E402
import cluster as CL      # noqa: E402


def env_check():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("numpy", "fastapi", "uvicorn"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[m] = "MISSING"
    return out


def data_check(d):
    inter = d["inter"]
    per_user = np.bincount([int(r["user_id"][1:]) - 1 for r in inter], minlength=len(d["users"]))
    lbl = {}
    for t in d["texts"]:
        lbl[t["label"]] = lbl.get(t["label"], 0) + 1
    return {
        "users": len(d["users"]), "items": len(d["items"]),
        "interactions": len(inter), "social_edges": len(d["social"]),
        "texts": len(d["texts"]), "context": len(d["context"]),
        "noise_ratio": round(sum(int(r["is_noise"]) for r in inter) / len(inter), 4),
        "label_dist": lbl,
        "label_source_b": sum(1 for t in d["texts"] if t["label_source"] == "groupB"),
        "inter_per_user_min": int(per_user.min()), "inter_per_user_max": int(per_user.max()),
        "inter_per_user_median": float(np.median(per_user)),
        "cold_users_lt3": int((per_user < 3).sum()),
        "cold_users_lt5": int((per_user < 5).sum()),
    }


def probe_mock_backend():
    """疑点1: PROFILES 中没有 mock 键，get 的默认值表达式会被立刻求值。"""
    c = LC.LLMClient(backend="mock")
    return {"backend": c.backend, "base_url": c.base_url, "model": c.model,
            "expect": "mock 后端应为离线替身，base_url/model 不应指向 local 部署"}


def probe_evidence():
    """疑点2: extract_evidence 是否返回命中关键词所在片段。"""
    text = "专业代写，第三章课后题包过，加微信详聊"
    ev = LC.extract_evidence(text, "ad")
    hit_kw = [k for k in ("微信", "代写", "包过", "加微信") if k in text]
    return {"text": text, "evidence": ev,
            "is_substring": ev in text,
            "code_says": "抽证据: 命中关键词所在的连续片段",
            "actual": "text[:12] 固定截断",
            "keyword_hit": [k for k in hit_kw if k in ev],
            "keyword_missed": [k for k in hit_kw if k not in ev]}


def probe_llm_evidence_rate(d, n=200):
    """疑点3: 审核结果的证据片段与标签是否真的有关联，回溯率多少。"""
    cli = LC.LLMClient()
    texts = d["texts"][:n]
    ok, uniq = 0, {}
    for t in texts:
        r = cli.moderate(t["text"])
        ev = r.get("evidence", "")
        if isinstance(ev, dict):
            ev = ev.get("quote", "")
        ok += int(bool(ev) and isinstance(ev, str) and ev in t["text"])
        uniq[ev] = uniq.get(ev, 0) + 1
    return {"n": n, "evidence_in_text": f"{ok}/{n}",
            "distinct_evidence": len(uniq),
            "top_evidence": sorted(uniq.items(), key=lambda x: -x[1])[:5]}


def probe_socialmf_sign(d, epochs=15, alpha=2.0):
    """疑点4: 社交正则更新符号。用 R 全 0（无数据项）隔离社交项，观察邻居向量距离。"""
    n_u = len(d["users"])
    Z = np.zeros((n_u, len(d["items"])), dtype=np.float32)
    W = np.zeros((n_u, n_u), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n_u):
        W[a, b] = W[b, a] = w
    m = RC.SocialMF(k=16, epochs=epochs, alpha=alpha, seed=42)

    def edge_dist(P):
        num = den = 0.0
        for a, b in zip(*np.where(W > 0)):
            if a < b:
                num += float(np.linalg.norm(P[a] - P[b]))
                den += 1
        return num / max(den, 1)

    rng = np.random.default_rng(42)
    P0 = rng.normal(0, 0.1, (n_u, 16))
    d0 = edge_dist(P0)
    m.fit(Z, W)
    d1 = edge_dist(m.P_)
    return {"epochs": epochs, "alpha": alpha,
            "edge_dist_init": round(d0, 4), "edge_dist_after": round(d1, 4),
            "comment_says": "让关系紧密的用户向量彼此靠近",
            "verdict": "距离变大 → 符号与注释相反" if d1 > d0 * 1.05 else "距离变小 → 符合注释"}


def probe_logreg_l2(d):
    """疑点5: L2 强度对权重尺度与 Macro-F1 的影响。"""
    X, y, _, _ = D.build_text_matrix(d["texts"])
    tr, te = D.train_test_split(list(range(len(y))), 0.25, seed=7)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    rows = []
    for l2 in (0.0, 0.01, 0.1, 1.0, 10.0):
        m = SV.LogisticRegression(lr=0.5, epochs=200, l2=l2).fit(Xtr, ytr)
        p = m.predict(Xte)
        f1s = []
        for c in set(yte):
            tp = int(((yte == c) & (p == c)).sum())
            fp = int(((yte != c) & (p == c)).sum())
            fn = int(((yte == c) & (p != c)).sum())
            f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        rows.append({"l2": l2, "w_norm": round(float(np.linalg.norm(m.w_)), 4),
                     "acc": round(float((p == yte).mean()), 4),
                     "macro_f1": round(float(np.mean(f1s)), 4)})
    return rows


def probe_choose_k(d):
    """疑点6: choose_k 对同一 k 连跑两次 kmeans，silhouette 与 inertia 不同源。"""
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    k = 4
    lab1, _, in1 = CL.kmeans(X, k, seed=42)
    s1 = CL.silhouette(X, lab1)
    lab2, _, in2 = CL.kmeans(X, k, seed=42)
    s2 = CL.silhouette(X, lab2)
    res = CL.choose_k(X, ks=(2, 3, 4))
    return {"k": k, "run1": [round(s1, 4), round(in1, 1)], "run2": [round(s2, 4), round(in2, 1)],
            "same_run": bool(np.array_equal(lab1, lab2)),
            "choose_k": [(a, round(b, 4), round(c, 1)) for a, b, c in res],
            "note": "choose_k 每个 k 调两次 kmeans，返回的 silhouette 与 inertia 来自不同次运行"}


def probe_text_features(d):
    """疑点7: build_text_matrix 注释称「词袋 + 二元特征」，实际只有字符 unigram。"""
    X, y, vocab, labels = D.build_text_matrix(d["texts"][:50])
    grams = list(vocab)[:10]
    has_bigram = any(len(g) > 1 for g in vocab)
    return {"n_features": len(vocab), "sample_tokens": grams,
            "has_bigram": has_bigram, "comment": "词袋 + 二元特征"}


def main():
    t0 = time.time()
    d = D.load_all(os.path.join(BASE, "data"))
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env": env_check(),
        "data": data_check(d),
        "probe_mock_backend": probe_mock_backend(),
        "probe_evidence": probe_evidence(),
        "probe_llm_evidence_rate": probe_llm_evidence_rate(d),
        "probe_socialmf_sign": probe_socialmf_sign(d),
        "probe_logreg_l2": probe_logreg_l2(d),
        "probe_choose_k": probe_choose_k(d),
        "probe_text_features": probe_text_features(d),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.join(BASE, "reports"), exist_ok=True)
    with open(os.path.join(BASE, "reports", "00_smoke.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
