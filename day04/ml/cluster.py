"""K-Means 与轮廓系数。

修正清单 B08：
  基线 choose_k 对每个 k 调用两次 kmeans（一次算 silhouette、一次取 inertia），
  计算量翻倍；本版一次训练同时产出 (labels, inertia, silhouette)。

其它工程改进：
  - k-means++ 初始化（不再纯随机抽点），并支持 n_init 次重启取最优 inertia；
  - 距离计算向量化（利用 ||x||^2 + ||c||^2 - 2x·c）；
  - 新增 pairwise_agreement 衡量不同随机种子下的分群稳定性。
接口保持向后兼容: kmeans(X, k, seed=42, iters=100) 仍可调用。
"""
import numpy as np


def kmeans_plusplus(X, k, rng):
    """k-means++ 初始化：按 D^2 采样，降低落入差局部最优的概率。"""
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = d2.sum()
        if total <= 0:
            centers.append(X[rng.integers(n)])
        else:
            probs = d2 / total
            centers.append(X[rng.choice(n, p=probs)])
        d2 = np.minimum(d2, ((X - centers[-1]) ** 2).sum(axis=1))
    return np.asarray(centers)


def _dist2(X, C):
    """(n, k) 的平方欧氏距离，避免三维临时数组。"""
    return (X ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2.0 * X @ C.T


def _kmeans_once(X, k, rng, iters=100):
    C = kmeans_plusplus(X, k, rng)
    labels = np.full(len(X), -1, dtype=int)
    for _ in range(iters):
        d = _dist2(X, C)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                C[j] = X[m].mean(axis=0)
            else:                                  # 空簇: 取离质心最远的点重启
                C[j] = X[_dist2(X, C).min(axis=1).argmax()]
        labels = _dist2(X, C).argmin(axis=1)
    inertia = float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia


def kmeans(X, k, seed=42, iters=100, n_init=1):
    """标准 K-Means（k-means++ 初始化 + 可选多次重启）。返回 (labels, centroids, inertia)。"""
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(max(1, n_init)):
        lab, C, inert = _kmeans_once(X, k, rng, iters)
        if best is None or inert < best[2]:
            best = (lab, C, inert)
    return best


def silhouette(X, labels, sample=None, seed=0):
    """轮廓系数，取值 [-1, 1]。sample 给定时随机抽样估计（大样本加速，本数据不必）。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    idx = np.arange(n) if sample is None or sample >= n else \
        np.random.default_rng(seed).choice(n, sample, replace=False)
    D = np.sqrt(np.maximum(_dist2(X[idx], X), 0.0))      # (m, n)
    s = np.zeros(len(idx))
    for r, i in enumerate(idx):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            continue
        a = D[r, same].mean()
        b = min(D[r, labels == c].mean() for c in uniq if c != labels[i])
        s[r] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, n_init=1, iters=100):
    """遍历候选 k，一次训练同时产出 silhouette 与 inertia（修正 B08 的重复训练）。"""
    out = []
    for k in ks:
        lab, C, inert = kmeans(X, k, seed=seed, iters=iters, n_init=n_init)
        out.append((k, silhouette(X, lab), inert))
    return out


def pairwise_agreement(l1, l2):
    """两个分群结果的成对一致率（Rand index），用于衡量种子稳定性。"""
    l1, l2 = np.asarray(l1), np.asarray(l2)
    n = len(l1)
    same1 = l1[:, None] == l1[None, :]
    same2 = l2[:, None] == l2[None, :]
    iu = np.triu_indices(n, 1)
    agree = (same1[iu] == same2[iu]).mean()
    return float(agree)
