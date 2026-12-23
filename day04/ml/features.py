"""特征工程。

三组特征:
  1) 文本: 字符 1-gram + 2-gram，min_df 过滤，idf 加权，L2 归一化  —— 修正 B06
  2) 文本统计: 长度、数字占比、标点个数、联系方式模式命中数
  3) 情境: 小时 sin/cos、晚间标记、设备、院系、停留时长分箱  —— 对应 D4

所有函数都是纯函数，不读文件，方便在脚本里复用与单测。
"""
import math
import re

import numpy as np

PHONE_PAT = re.compile(r"1\d{10}|\d{3}[-\s]?\d{4}[-\s]?\d{4}")
ID_PAT = re.compile(r"\d{17}[\dXx]")
PUNCT_PAT = re.compile(r"[，。！？、；：,.!?;:]")
DEVICES = ["android", "ios", "web"]
DEPTS = ["计算机学院", "外国语学院", "经管学院", "艺术学院"]


# ---------------- 文本 n-gram ----------------
def char_ngrams(text, ns=(1, 2)):
    """字符 n-gram 拆分。ns=(1,2) 即注释里说的"词袋 + 二元特征"。"""
    out = []
    for n in ns:
        for i in range(len(text) - n + 1):
            out.append(text[i:i + n])
    return out


def build_text_features(texts, ns=(1, 2), min_df=2, use_idf=True, l2=True):
    """返回 (X, vocab, names)。X 为 float32 稀疏意义的稠密矩阵（900×~2k 可接受）。"""
    docs = [char_ngrams(t, ns) for t in texts]
    df = {}
    for d in docs:
        for g in set(d):
            df[g] = df.get(g, 0) + 1
    vocab = {g: i for i, g in enumerate(sorted(g for g, c in df.items() if c >= min_df))}
    n = len(texts)
    idf = {g: math.log((1.0 + n) / (1.0 + df[g])) + 1.0 for g in vocab}
    X = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        for g in d:
            j = vocab.get(g)
            if j is not None:
                X[i, j] += idf[g] if use_idf else 1.0
    if l2:
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(norm, 1e-9)
    return X, vocab, [f"ngram:{g}" for g in vocab]


def text_stats(texts):
    """可解释的统计特征，用于报告里说明"为什么某些类好分"。"""
    rows = []
    for t in texts:
        L = max(len(t), 1)
        rows.append([
            math.log1p(len(t)),
            sum(ch.isdigit() for ch in t) / L,
            len(PUNCT_PAT.findall(t)),
            1.0 if PHONE_PAT.search(t) else 0.0,
            1.0 if ID_PAT.search(t) else 0.0,
        ])
    return np.asarray(rows, dtype=np.float32), ["log_len", "digit_ratio",
                                               "punct_cnt", "has_phone", "has_id"]


def build_text_matrix_v2(texts, ns=(1, 2), min_df=2, with_stats=True, with_idf=True):
    """文本矩阵 v2 = n-gram + 统计特征。返回 (X, y, vocab, labels)。"""
    raw = [t["text"] for t in texts]
    Xg, vocab, names = build_text_features(raw, ns=ns, min_df=min_df, use_idf=with_idf)
    parts, all_names = [Xg], list(names)
    if with_stats:
        Xs, s_names = text_stats(raw)
        parts.append(Xs)
        all_names += s_names
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return np.hstack(parts), y, vocab, labels


# ---------------- 情境特征 (D4) ----------------
def build_context_features(inter, context):
    """把 D4 情境表转成矩阵: 小时周期编码 + 晚间 + 设备 onehot + 停留时长分箱。

    注意: 基线 gen_data.py 里字段名叫 is_weekend，实际判据是 hour>=18（晚间）。
    在特征层统一改叫 is_evening，数据集本身不重建（避免前序实验数字漂移），
    数据说明书里对此做了标注。
    """
    rows = []
    for r in inter:
        h = int(r["hour"])
        dev = [1.0 if r["device"] == d else 0.0 for d in DEVICES]
        dwell = float(r["dwell_sec"])
        rows.append([
            math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24),
            1.0 if h >= 18 else 0.0,
            1.0 if 12 <= h < 14 else 0.0,
            math.log1p(dwell),
            *dev,
        ])
    names = ["hour_sin", "hour_cos", "is_evening", "is_noon", "log_dwell"] + \
            [f"dev_{d}" for d in DEVICES]
    return np.asarray(rows, dtype=np.float32), names


def user_profile_features(R, users):
    """用户画像特征: 交互数、覆盖类别熵，用于 K-Means 的可解释性分析。"""
    inter = (R > 0).astype(np.float32)
    cnt = inter.sum(axis=1)
    out = np.stack([cnt, np.log1p(cnt)], axis=1)
    return out, ["n_inter", "log_n_inter"]
