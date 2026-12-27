"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。

修正:
  B09 —— MF/SocialMF 的 SGD 原实现用"已更新的 P_i"去更新 Q_j，不是标准 SGD；
         现改为用更新前的 P_i 计算 Q 的梯度（同步更新）。
  B11 —— 留出集改为支持按时间切分（见 ml/train.py 的 split 逻辑与 scripts/recommend_baseline.py），
         本文件只负责"给定 R_train/R_test 之后"的算法与指标。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        # 只保留每个物品的 topk 邻居（稀疏化，同时是推理加速的前提）
        if self.topk < self.S_.shape[0]:
            keep = np.argsort(-self.S_, axis=1)[:, :self.topk]
            M = np.zeros_like(self.S_)
            rows = np.repeat(np.arange(self.S_.shape[0]), keep.shape[1])
            M[rows, keep.ravel()] = self.S_[rows, keep.ravel()]
            self.S_ = M
        return self

    def score(self, R):
        return R @ self.S_


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    pi_old = self.P_[i].copy()          # 同步更新（B09）
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * pi_old)
                    self.Q_[j] += self.lr * (err * pi_old - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。

    注意: 当前只负责"能跑通 + 能复现基线现象"，社交正则的符号缺陷（B04）
    与改进方案后续处理；保持基线行为以便复现 0.01 的冷启动现象。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    pi_old = self.P_[i].copy()
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * pi_old)
                    self.Q_[j] += self.lr * (err * pi_old - self.lam * self.Q_[j])
                # 社交正则: 让关系紧密的用户向量彼此靠近（符号缺陷保留, 见 B04）
                if D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


# ---------------- 评测指标 ----------------
def topk_candidates(S, R_train, k=10):
    """返回每个用户的 top-k 未交互物品下标列表（排除训练集已交互）。"""
    out = []
    for i in range(S.shape[0]):
        s = S[i].copy()
        s[R_train[i] > 0] = -np.inf
        out.append(np.argsort(-s)[:k])
    return out


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i, cand in enumerate(topk_candidates(S, R_train, k)):
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i, cand in enumerate(topk_candidates(S, R_train, k)):
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def coverage(R_train, S, k=10):
    """推荐覆盖率: Top-K 里出现过的不同物品数 / 物品总数。"""
    seen = set()
    for cand in topk_candidates(S, R_train, k):
        seen.update(int(j) for j in cand)
    return len(seen) / S.shape[1]


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hits, cands = 0.0, []
    for i in cold:
        s = S[i].copy()
        s[R_train[i] > 0] = -np.inf
        cand = np.argsort(-s)[:k]
        cands.append(cand)
        hits += sum(R_test[i, j] for j in cand)
    return float(hits / (len(cold) * k)), int(len(cold))
