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


class SocialMFLegacy:
    """社交正则矩阵分解的"基线缺陷版"（清单 B04）。

    目标函数注释写的是 min ||R - P Q^T||^2 + lam*(...) + alpha*sum_ij W_ij||P_i-P_j||^2，
    但下降方向写成 `P_i += lr*alpha*diff`（diff = sum_j W_ij (P_i - P_j)），
    实际是在**最大化**社交正则项，把邻居向量越推越远。

    保留此类只为复现基线现象（冷启动 P@10 = 0.01）与做对照，不参与生产。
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
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    pi_old = self.P_[i].copy()
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * pi_old)
                    self.Q_[j] += self.lr * (err * pi_old - self.lam * self.Q_[j])
                if D[i] > 0:                     # 符号反了（B04）
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解（SocialMF, 课内社交推荐算法）——修正符号后的版本。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    梯度下降: 对 P_i 的社交项梯度是 2*alpha*sum_j W_ij (P_i - P_j)，
    因此更新方向为 **减号**（基线写成加号 = 最大化正则项，见 B04）。

    新增参数：
      degree_norm  —— 是否用 1/D_i 对社交项归一（避免高度节点被社交项支配）
      cold_scale   —— 冷启动用户的 alpha 衰减系数，实际 alpha_i = alpha * n_i/(n_i+cold_scale)
                      该项在后续改进方案里启用
    记录诊断量：P 的范数、邻居平均距离，供归因分析使用。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 degree_norm=False, cold_scale=0.0):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.degree_norm, self.cold_scale = degree_norm, cold_scale

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        D = W.sum(axis=1)
        deg = np.asarray((W > 0).sum(axis=1), dtype=np.float64)
        cnt = np.asarray((R > 0).sum(axis=1), dtype=np.float64)
        if self.cold_scale > 0:
            alpha_i = self.alpha * cnt / (cnt + self.cold_scale)
        else:
            alpha_i = np.full(n, self.alpha)
        for _ in range(self.epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    pi_old = self.P_[i].copy()
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * pi_old)
                    self.Q_[j] += self.lr * (err * pi_old - self.lam * self.Q_[j])
                if D[i] > 0 and alpha_i[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    step = self.lr * alpha_i[i] * diff
                    if self.degree_norm:
                        step = step / deg[i]
                    self.P_[i] -= step             # 正确的下降方向
        self.p_norm_ = np.linalg.norm(self.P_, axis=1)
        self.social_dist_ = np.zeros(n)
        for i in range(n):
            if D[i] > 0:
                dist = np.linalg.norm(self.P_ - self.P_[i], axis=1)
                self.social_dist_[i] = float((W[i] * dist).sum() / max(W[i].sum(), 1e-9))
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialKNN:
    """打分层社交推荐：直接拿社交邻居的交互向量当分数（社交信息只在这一层用）。

    与 SocialMF 的区别：SocialMF 把社交信息塞进训练正则，只改 P；本类完全不训练，
    分数 = W_norm @ R（邻居加权投票），冷启动用户也能直接得到分数。
    """

    def __init__(self, degree_norm=True, use_weight=True):
        self.degree_norm, self.use_weight = degree_norm, use_weight

    def fit(self, R, W):
        Wn = W.astype(np.float64).copy()
        if not self.use_weight:
            Wn = (Wn > 0).astype(np.float64)
        if self.degree_norm:
            d = Wn.sum(axis=1, keepdims=True)
            Wn = Wn / np.maximum(d, 1e-9)          # 真加权平均，不是加权求和
        self.Wn_ = Wn
        return self

    def score(self, R):
        return self.Wn_ @ R


class SocialHybrid:
    """推荐模型 + 打分层社交传播的按用户混合。

    score_i = (1-beta_i) * z(model_i) + beta_i * z(neigh_i)
      z(.)  逐用户对候选做 z-score（消除两个分数的量纲差异）
      beta_i = mix_max * c / (c + n_i)   n_i 为训练集交互数
      → 冷启动用户 beta 接近 mix_max（几乎全用邻居），活跃用户 beta 接近 0（保持模型本身）
    base 可为 MF / SocialMF / ItemKNN，只要 fit 能接受 (R, W) 或 (R)。
    """

    def __init__(self, base, cold_scale=3.0, mix_max=0.8):
        self.base, self.cold_scale, self.mix_max = base, cold_scale, mix_max

    def fit(self, R, W):
        try:
            self.base.fit(R, W)                    # SocialMF / SocialKNN
        except TypeError:
            self.base.fit(R)                       # MF / ItemKNN
        self.sknn_ = SocialKNN().fit(R, W)
        cnt = np.asarray((R > 0).sum(axis=1), dtype=np.float64)
        self.beta_ = self.mix_max * self.cold_scale / (self.cold_scale + cnt)
        return self

    @staticmethod
    def _z(S):
        mu = S.mean(axis=1, keepdims=True)
        sd = S.std(axis=1, keepdims=True) + 1e-9
        return (S - mu) / sd

    def score(self, R):
        a = self._z(self.base.score(R))
        b = self._z(self.sknn_.score(R))
        beta = self.beta_[:, None]
        return (1.0 - beta) * a + beta * b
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
