"""校园社群大模型推荐与内容审核平台 —— 标准库 HTTP 服务。

启动: python app/server.py            ->  http://127.0.0.1:8000
      python app/server.py 8080       ->  指定端口

为什么不用 FastAPI：本机环境 fastapi/uvicorn 均未安装（实测），
而交付要求"零依赖离线可跑"。http.server 足够支撑四页面闭环与基准演示，
代价是没有异步、没有自动参数校验（本文件手写了参数校验），并发能力弱（单进程 + GIL）。
"""
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(BASE, "ml"))

import data as D            # noqa: E402
import explain as EX        # noqa: E402
import llm_client as LC     # noqa: E402
import recommend as RC      # noqa: E402
import service as SV        # noqa: E402

DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w
USERS = {u["user_id"]: k for k, u in enumerate(DATA["users"])}

T0 = time.perf_counter()
MODEL = RC.ItemKNN(topk=30).fit(R)
REC = SV.RecService(R, DATA["items"], MODEL, cache_size=512, optimized=True)
LLM = LC.LLMClient()
AUDIT = SV.AuditService(LLM, cache_size=1024)
REASONER = EX.Reasoner(R, DATA["items"], MODEL.S_, W, llm=LLM)
WARM_SEC = round(time.perf_counter() - T0, 3)
LOGS = []
LAT = []


def rec_payload(uid, k):
    i = USERS[uid]
    t0 = time.perf_counter()
    base = REC.recommend(i, k)
    out = []
    for card in base:
        j = int(card["item_id"][1:]) - 1
        e = REASONER.explain(i, j, DATA["items"][j])
        out.append({"item_id": e["item_id"], "title": e["title"],
                    "category": e["category"], "score": card["score"],
                    "reason": e["reason"], "reasons": e["facts"],
                    "reason_types": e["reason_types"]})
    LAT.append((time.perf_counter() - t0) * 1e6)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "CampusDemo/1.0"

    # ---------- 工具 ----------
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return None

    def log_message(self, fmt, *args):
        pass                                   # 静音默认访问日志

    # ---------- 路由 ----------
    def do_GET(self):
        p = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(p.query).items()}
        if p.path in ("/", "/index.html"):
            with open(os.path.join(BASE, "app", "static", "index.html"),
                      encoding="utf-8") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if p.path == "/api/stats":
            lat = np.asarray(LAT) if LAT else np.asarray([0.0])
            return self._send(200, {
                "users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
                "texts": len(DATA["texts"]), "social_edges": len(DATA["social"]),
                "llm_backend": LLM.backend, "llm_model": LLM.model,
                "warm_sec": WARM_SEC,
                "rec_cache": REC.cache.stats(), "audit_cache": AUDIT.cache.stats(),
                "latency_us": {"p50": round(float(np.percentile(lat, 50)), 1),
                               "p95": round(float(np.percentile(lat, 95)), 1),
                               "n": int(lat.size)},
                "audit_logs": len(LOGS)})
        if p.path == "/api/recommend":
            uid = q.get("user_id", "")
            if uid not in USERS:
                return self._send(404, {"detail": "user not found"})
            try:
                k = max(1, min(int(q.get("k", 10)), 20))
            except ValueError:
                return self._send(400, {"detail": "k must be int"})
            return self._send(200, rec_payload(uid, k))
        if p.path == "/api/audit":
            try:
                limit = max(1, min(int(q.get("limit", 20)), 200))
            except ValueError:
                limit = 20
            return self._send(200, LOGS[-limit:])
        return self._send(404, {"detail": "not found"})

    def do_POST(self):
        p = urlparse(self.path)
        body = self._json_body()
        if body is None:
            return self._send(400, {"detail": "invalid json"})
        if p.path == "/api/login":
            uid = (body.get("user_id") or "").strip()
            if uid not in USERS:
                return self._send(404, {"detail": "user not found"})
            cnt = int((R[USERS[uid]] > 0).sum())
            return self._send(200, {"user_id": uid, "name": f"用户{uid[1:]}",
                                    "interactions": cnt,
                                    "cold_start": cnt < 3})
        if p.path == "/api/publish":
            text = (body.get("text") or "").strip()
            if len(text) < 4:
                return self._send(400, {"detail": "text too short"})
            if len(text) > 200:
                return self._send(400, {"detail": "text too long (<=200)"})
            res = AUDIT.moderate(text)
            LOGS.append({"ts": time.strftime("%H:%M:%S"), "text": text, **res})
            return self._send(200, {"audit": res, "published": res["label"] == "normal"})
        return self._send(404, {"detail": "not found"})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"serving http://127.0.0.1:{port}  (warm {WARM_SEC}s, "
          f"users={N_U}, items={N_I}, backend={LLM.backend})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
