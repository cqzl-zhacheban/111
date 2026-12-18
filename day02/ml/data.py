"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import defaultdict

import numpy as np

import features as F


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def group_split_by_text(texts, test_ratio=0.25, seed=7):
    """按文本内容分组切分: 同一写法只落在一侧。

    体检发现 900 条语料只有 121 种唯一写法（模板合成），
    随机切分会让同一条文本同时出现在训练/测试两侧，指标虚高。
    """
    uniq = sorted({t["text"] for t in texts})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    cut = int(len(uniq) * (1 - test_ratio))
    tr_set = {uniq[i] for i in order[:cut]}
    tr = [i for i, t in enumerate(texts) if t["text"] in tr_set]
    te = [i for i, t in enumerate(texts) if t["text"] not in tr_set]
    return tr, te


def build_text_matrix(texts, ns=(1, 2), min_df=2, with_stats=True):
    """词袋(字符 1-gram) + 二元特征(字符 2-gram) + 可解释统计特征。

    修正 B06: 基线只做了单字 unigram，与注释"词袋 + 二元特征"不符。
    返回 X, y, vocab, labels，签名与冻结接口保持一致（向后兼容）。
    """
    return F.build_text_matrix_v2(texts, ns=ns, min_df=min_df, with_stats=with_stats)


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)