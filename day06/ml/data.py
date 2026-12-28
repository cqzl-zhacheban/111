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


def group_split_by_text(texts, test_ratio=0.25, seed=7, indices=None):
    """按文本内容分组切分: 同一写法只落在一侧。

    体检发现 900 条语料只有 121 种唯一写法（模板合成），
    随机切分会让同一条文本同时出现在训练/测试两侧，指标虚高。
    indices 可传入候选下标子集，用于在训练集内部再切一份调参集。
    """
    idx_all = list(range(len(texts))) if indices is None else list(indices)
    uniq = sorted({texts[i]["text"] for i in idx_all})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    cut = int(len(uniq) * (1 - test_ratio))
    tr_set = {uniq[i] for i in order[:cut]}
    tr = [i for i in idx_all if texts[i]["text"] in tr_set]
    te = [i for i in idx_all if texts[i]["text"] not in tr_set]
    return tr, te


def group_kfold_by_text(texts, k=5, seed=7, indices=None):
    """按文本分组 + 按主导标签分层的 K 折切分。

    返回 [(train_idx, val_idx), ...]。同一写法的样本永远落在同一折，
    避免模板重复造成折间泄漏；分层保证每折里 4 个类别都出现。
    """
    idx_all = list(range(len(texts))) if indices is None else list(indices)
    groups = {}
    for i in idx_all:
        groups.setdefault(texts[i]["text"], []).append(i)
    glabel = {}
    for g, idx in groups.items():
        cnt = defaultdict(int)
        for i in idx:
            cnt[texts[i]["label"]] += 1
        glabel[g] = max(cnt, key=cnt.get)
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(k)]
    for lab in sorted(set(glabel.values())):
        gs = [g for g, l in glabel.items() if l == lab]
        gs = [gs[i] for i in rng.permutation(len(gs))]
        for j, g in enumerate(gs):
            buckets[j % k].append(g)
    out = []
    for j in range(k):
        val_g = set(buckets[j])
        va = [i for g in val_g for i in groups[g]]
        tr = [i for g, idx in groups.items() if g not in val_g for i in idx]
        out.append((tr, va))
    return out


def build_text_matrix(texts, ns=(1, 2), min_df=2, with_stats=True):
    """词袋(字符 1-gram) + 二元特征(字符 2-gram) + 可解释统计特征。

    修正 B06: 基线只做了单字 unigram，与注释"词袋 + 二元特征"不符。
    返回 X, y, vocab, labels，签名与冻结接口保持一致（向后兼容）。
    """
    return F.build_text_matrix_v2(texts, ns=ns, min_df=min_df, with_stats=with_stats)


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


# ---------------- 推荐评测切分（修 B11） ----------------
def leave_out_random(R, ratio=0.2, seed=42):
    """基线口径：每个用户随机留出一部分交互作为测试集。"""
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


def leave_out_by_time(R, inter, ratio=0.2):
    """按时间留出（推荐系统更真实的评测口径）：每个用户把最晚的 ratio 交互作为测试集。

    基线 _leave_out 是随机留出，不读 ts 列，存在"用未来行为预测过去"的泄漏（B11）。
    """
    uid = {f"u{i + 1:04d}": i for i in range(R.shape[0])}
    iid = {f"i{j + 1:04d}": j for j in range(R.shape[1])}
    hist = {}
    for r in inter:
        hist.setdefault(uid[r["user_id"]], []).append((r["ts"], iid[r["item_id"]]))
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for u, rows in hist.items():
        rows.sort()
        if len(rows) < 2:
            for _, j in rows:
                Rtr[u, j] = 1.0
            continue
        cut = max(1, int(len(rows) * ratio))
        for _, j in rows[:-cut]:
            Rtr[u, j] = 1.0
        for _, j in rows[-cut:]:
            Rte[u, j] = 1.0
    return Rtr, Rte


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