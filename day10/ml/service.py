"""推荐/审核的服务层：LRU 缓存、批处理、延迟分解。

设计原则：
  1) 打分矩阵 S = R @ S_item 是「与用户无关」的重计算，启动时算一次（离线），
     在线只做「第 i 行的过滤 + Top-K」，避免每次请求重算 320×60 全矩阵；
  2) 同一用户的 Top-K 结果进 LRU（容量固定），热门用户命中率高；
  3) 审核结果按文本哈希进 LRU，社区的重复发帖（本数据 900 条文本仅 121 种写法）
     天然命中率高；
  4) 所有阶段都记耗时，供 P50/P95/P99 分解使用。
仅用标准库 + numpy。
"""
import hashlib
import time
from collections import OrderedDict

import numpy as np


class LRUCache:
    """定容 LRU，带命中统计。get 会将键移到队尾。"""

    def __init__(self, capacity=512):
        self.capacity = capacity
        self.data = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            self.hits += 1
            return True, self.data[key]
        self.misses += 1
        return False, None

    def put(self, key, value):
        if key in self.data:
            self.data.move_to_end(key)
        else:
            if len(self.data) >= self.capacity:
                self.data.popitem(last=False)
                self.evictions += 1
        self.data[key] = value

    def stats(self):
        total = self.hits + self.misses
        return {"capacity": self.capacity, "size": len(self.data), "hits": self.hits,
                "misses": self.misses, "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 4) if total else 0.0}

    def reset_stats(self):
        self.hits = self.misses = self.evictions = 0


class RecService:
    """推荐服务。

    optimized=True  —— 启动预计算 S，在线只取行 + 过滤 + Top-K，结果进 LRU
    optimized=False —— 复刻原始 app/main.py：每次请求重新 score(R) + 全列 argsort，无缓存
    """

    def __init__(self, R, items, model, cache_size=512, optimized=True, topn=50):
        self.R = R
        self.items = items
        self.model = model
        self.optimized = optimized
        self.cache = LRUCache(cache_size)
        self.topn = topn                # 预计算每用户 Top-N 候选，在线只在候选里排序
        self._topn = None
        self.stage_us = {"score": [], "mask_rank": [], "build": []}
        if optimized:
            self.warm()

    def warm(self):
        """离线预计算：S 只算一次；每用户 Top-N（排除已交互）也只算一次。"""
        t0 = time.perf_counter()
        self.S = self.model.score(self.R).astype(np.float64)
        # 已交互位置置 -inf（修正 B07：原实现写反了，保留下来的都是已读内容）
        S = self.S.copy()
        S[self.R > 0] = -np.inf
        self._topn = np.argsort(-S, axis=1)[:, : self.topn]
        self.warm_sec = round(time.perf_counter() - t0, 4)

    def recommend(self, i, k=10):
        key = (i, k)
        if self.optimized:
            hit, val = self.cache.get(key)
            if hit:
                return val
            t0 = time.perf_counter()
            if self._topn is None or k > self.topn:
                S = self.S.copy()
                S[self.R > 0] = -np.inf
                cand = np.argsort(-S[i])[:k]
            else:
                t1 = time.perf_counter()
                cand = self._topn[i][:k]
                self.stage_us["mask_rank"].append((time.perf_counter() - t1) * 1e6)
            t2 = time.perf_counter()
            out = [{"item_id": self.items[j]["item_id"], "title": self.items[j]["title"],
                    "category": self.items[j]["category"],
                    "score": round(float(self.S[i, j]), 4)} for j in cand]
            self.stage_us["build"].append((time.perf_counter() - t2) * 1e6)
            self.stage_us["score"].append(0.0)       # 预计算，在线为 0
            self.cache.put(key, out)
            return out

        # 原始实现路径：每次重算
        t1 = time.perf_counter()
        S = self.model.score(self.R)
        t2 = time.perf_counter()
        order = np.argsort(S[i])[::-1]
        cand = [j for j in order if self.R[i, j] == 0][:k]
        t3 = time.perf_counter()
        out = [{"item_id": self.items[j]["item_id"], "title": self.items[j]["title"],
                "category": self.items[j]["category"],
                "score": round(float(S[i, j]), 4)} for j in cand]
        t4 = time.perf_counter()
        self.stage_us["score"].append((t2 - t1) * 1e6)
        self.stage_us["mask_rank"].append((t3 - t2) * 1e6)
        self.stage_us["build"].append((t4 - t3) * 1e6)
        return out

    def recommend_batch(self, user_idx, k=10):
        """批处理：一次算多个用户，共享同一份 S（在线不为每个用户重复构造）。"""
        return [self.recommend(i, k) for i in user_idx]

    def stage_stats(self):
        out = {}
        for name, vals in self.stage_us.items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            out[name] = {"mean_us": round(float(arr.mean()), 1),
                         "total_ms": round(float(arr.sum() / 1000), 1), "n": len(vals)}
        return out


class AuditService:
    """审核服务：文本哈希进 LRU（社区重复发帖场景命中率天然高）+ 批处理。"""

    def __init__(self, client, cache_size=1024):
        self.llm = client
        self.cache = LRUCache(cache_size)
        self.us = []

    @staticmethod
    def key(text):
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]

    def moderate(self, text):
        t0 = time.perf_counter()
        hit, val = self.cache.get(self.key(text))
        if not hit:
            val = self.llm.moderate(text)
            self.cache.put(self.key(text), val)
        self.us.append((time.perf_counter() - t0) * 1e6)
        return val

    def moderate_batch(self, texts):
        return [self.moderate(t) for t in texts]

    def stats(self):
        return {"cache": self.cache.stats(),
                "llm_calls": self.llm.stats.get("calls", 0),
                "mean_us": round(float(np.mean(self.us)), 1) if self.us else 0.0}


def pct(vals, ps=(50, 95, 99)):
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    return {f"p{p}": round(float(np.percentile(arr, p)), 1) for p in ps}
