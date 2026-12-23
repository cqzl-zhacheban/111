"""课内四大有监督算法的极简实现(仅 numpy)。

约定: 输入 X (n_samples, n_features), y (n_samples,) 为整数标签。
所有模型都提供 fit / predict, 便于统一网格搜索。
"""
import numpy as np


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _onehot(y, n_cls):
    Y = np.zeros((len(y), n_cls))
    Y[np.arange(len(y)), y] = 1.0
    return Y


class LogisticRegression:
    """多分类逻辑回归(softmax)。

    损失 = 交叉熵均值 + 0.5 * l2 * ||w||^2, 用全批量梯度下降优化。

    修正清单 B05:
      - 原实现对 w 用求和梯度 X^T@err、对 b 用均值梯度 err.mean()，两者尺度不一致；
        现统一按样本数归一 (X^T@err)/n，(与"交叉熵均值"的注释对齐)。
      - 原实现的 L2 未随 n 归一，lr*l2>1 时更新因子 1-lr*l2 变负，权重指数发散；
        现梯度项为 l2*w，配合按 n 归一的交叉熵项，等价于对"平均损失"做正确惩罚。
      - 新增 loss_history / val_history，供超参实验画收敛曲线。
    """

    def __init__(self, lr=0.5, epochs=400, l2=0.01, record_every=1,
                 tol=0.0, patience=10):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.record_every = max(1, int(record_every))
        self.tol, self.patience = tol, patience
        self.stopped_epoch_ = None

    def _loss(self, X, Y):
        P = _softmax(X @ self.w_ + self.b_)
        ce = -np.mean(np.log(np.clip(P[np.arange(len(Y)), Y.argmax(axis=1)], 1e-12, 1.0)))
        return float(ce + 0.5 * self.l2 * (self.w_ ** 2).sum())

    def fit(self, X, y, X_val=None, y_val=None, callback=None):
        """全批量梯度下降。tol>0 时按训练损失的相对变化做早停（训练到收敛再比指标）。"""
        X = np.asarray(X, dtype=np.float64)
        self.n_cls_ = int(np.max(y)) + 1
        n, d = X.shape
        self.w_ = np.zeros((d, self.n_cls_))
        self.b_ = np.zeros(self.n_cls_)
        Y = _onehot(y, self.n_cls_)
        self.loss_history, self.val_history = [], []
        # 数值稳定保护: 纯 GD 下 L2 项的衰减因子为 (1-lr*l2)，
        # lr*l2>=1 会翻转符号并指数发散。这里把步长限制到 0.9/l2 以内，
        # 使衰减因子下界为 0.1；该上限会被记录，便于报告里说明。
        self.lr_effective_ = self.lr if self.l2 <= 0 else min(self.lr, 0.9 / self.l2)
        prev, stall = None, 0
        for ep in range(1, self.epochs + 1):
            P = _softmax(X @ self.w_ + self.b_)
            err = (P - Y) / n                       # 按样本数归一
            self.w_ -= self.lr_effective_ * (X.T @ err + self.l2 * self.w_)
            self.b_ -= self.lr_effective_ * err.sum(axis=0)
            if ep % self.record_every == 0 or ep == self.epochs:
                cur = self._loss(X, Y)
                self.loss_history.append((ep, cur))
                if X_val is not None:
                    pv = self.predict(X_val)
                    self.val_history.append((ep, macro_f1(y_val, pv)))
                if callback:
                    callback(ep, self)
                if self.tol > 0 and prev is not None:
                    if abs(prev - cur) / max(abs(prev), 1e-12) < self.tol:
                        stall += 1
                        if stall >= self.patience:
                            self.stopped_epoch_ = ep
                            break
                    else:
                        stall = 0
                prev = cur
        return self

    def predict(self, X):
        return (X @ self.w_ + self.b_).argmax(axis=1)

    def predict_proba(self, X):
        return _softmax(X @ self.w_ + self.b_)


def macro_f1(y, p):
    """多分类 Macro-F1（本文件内自足，避免脚本间循环依赖）。"""
    f1s = []
    for c in sorted(set(int(v) for v in y)):
        tp = int(((y == c) & (p == c)).sum())
        fp = int(((y != c) & (p == c)).sum())
        fn = int(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


class KNN:
    """K 近邻, 距离用欧氏距离, 投票时按距离倒数加权。"""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = X, np.asarray(y)
        return self

    def predict(self, X):
        out = []
        for row in X:
            d = np.sqrt(((self.X_ - row) ** 2).sum(axis=1))
            idx = np.argsort(d)[:self.k]
            w = 1.0 / (d[idx] + 1e-6)
            votes = {}
            for i, ww in zip(idx, w):
                votes[self.y_[i]] = votes.get(self.y_[i], 0) + ww
            out.append(max(votes, key=votes.get))
        return np.array(out)


class GaussianNB:
    """高斯朴素贝叶斯, 各类特征独立假设下取对数后验最大者。"""

    def fit(self, X, y):
        self.cls_ = np.unique(y)
        self.theta_, self.var_, self.prior_ = [], [], []
        for c in self.cls_:
            Xc = X[y == c]
            self.theta_.append(Xc.mean(axis=0))
            self.var_.append(Xc.var(axis=0) + 1e-9)
            self.prior_.append(len(Xc) / len(y))
        self.theta_ = np.array(self.theta_)
        self.var_ = np.array(self.var_)
        self.prior_ = np.array(self.prior_)
        return self

    def predict(self, X):
        logp = []
        for k in range(len(self.cls_)):
            t, v = self.theta_[k], self.var_[k]
            ll = -0.5 * (((X - t) ** 2) / v + np.log(v)).sum(axis=1)
            logp.append(ll + np.log(self.prior_[k]))
        return self.cls_[np.argmax(np.array(logp), axis=0)]


class DecisionTree:
    """CART 分类树, 基尼指数选择分裂点, 支持 max_depth 剪枝。"""

    def __init__(self, max_depth=6):
        self.max_depth = max_depth

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - (p ** 2).sum()

    def _best_split(self, X, y):
        n, d = X.shape
        best = (None, None, 1e9)
        base = self._gini(y)
        for f in range(d):
            vals = np.unique(X[:, f])
            for v in vals:
                left = X[:, f] <= v
                if left.sum() < 2 or (~left).sum() < 2:
                    continue
                g = (left.sum() * self._gini(y[left])
                     + (~left).sum() * self._gini(y[~left])) / n
                if g < best[2]:
                    best = (f, v, g)
        return best

    def _build(self, X, y, depth):
        node = {"pred": int(np.bincount(y).argmax())}
        if depth >= self.max_depth or len(y) < 4:
            return node
        f, v, g = self._best_split(X, y)
        if f is None or g >= self._gini(y) - 1e-12:
            return node
        left = X[:, f] <= v
        node.update({"f": f, "v": v,
                     "left": self._build(X[left], y[left], depth + 1),
                     "right": self._build(X[~left], y[~left], depth + 1)})
        return node

    def fit(self, X, y):
        self.root_ = self._build(np.asarray(X), np.asarray(y), 0)
        return self

    def _one(self, x, node):
        while "f" in node:
            node = node["left"] if x[node["f"]] <= node["v"] else node["right"]
        return node["pred"]

    def predict(self, X):
        return np.array([self._one(x, self.root_) for x in X])


MODELS = {
    "logreg": LogisticRegression,
    "knn": KNN,
    "nb": GaussianNB,
    "tree": DecisionTree,
}