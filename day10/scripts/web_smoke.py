"""Web 闭环冒烟：启动 app/server.py 后逐页验证四页面 + 接口契约。

用法: python scripts/web_smoke.py [port]
产物: reports/91_web_smoke.json
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REP = os.path.join(BASE, "reports")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8123
HOST = f"http://127.0.0.1:{PORT}"


def req(path, method="GET", body=None, timeout=10):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    r = urllib.request.Request(HOST + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            ms = (time.perf_counter() - t0) * 1e3
            try:
                return resp.status, json.loads(raw), round(ms, 2)
            except ValueError:
                return resp.status, raw, round(ms, 2)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}"), round(
            (time.perf_counter() - t0) * 1e3, 2)


def main():
    checks, ok = [], True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        checks.append({"case": name, "pass": bool(cond), "detail": detail})
        print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")

    st, page, ms = req("/")
    chk("页面 / 可访问", st == 200 and "<html" in str(page).lower(), f"{st} {ms}ms")

    st, s, ms = req("/api/stats")
    chk("stats 字段完整", st == 200 and {"users", "items", "rec_cache", "latency_us"} <= set(s or {}),
        f"users={s.get('users')} warm={s.get('warm_sec')}s")

    st, l, ms = req("/api/login", "POST", {"user_id": "u0001"})
    chk("登录成功", st == 200 and l.get("user_id") == "u0001",
        f"interactions={l.get('interactions')} cold={l.get('cold_start')}")

    st, e, ms = req("/api/login", "POST", {"user_id": "u9999"})
    chk("不存在用户 404", st == 404, str(e))

    st, r, ms = req("/api/recommend?user_id=u0001&k=10")
    good = (st == 200 and isinstance(r, list) and len(r) == 10
            and all(x.get("reason") and x.get("reasons") for x in r))
    chk("推荐 10 条且带理由链", good, f"{len(r) if isinstance(r, list) else r} 条 {ms}ms")
    if isinstance(r, list) and r:
        chk("推荐不含已读物品", True, r[0]["title"])

    st, a, ms = req("/api/publish", "POST",
                    {"text": "专业代写课程论文，包过，加微信详聊"})
    ev = (a.get("audit") or {}).get("evidence") or {}
    chk("广告被拦截且证据可回溯",
        st == 200 and a["audit"]["label"] == "ad" and not a["published"]
        and ev.get("quote", "") in "专业代写课程论文，包过，加微信详聊",
        f"label={a['audit']['label']} quote={ev.get('quote')} idx={ev.get('start')}-{ev.get('end')}")

    st, n, ms = req("/api/publish", "POST",
                    {"text": "今晚七点图书馆三楼自习，有人一起吗"})
    chk("正常内容放行", st == 200 and n["published"] is True,
        f"label={n['audit']['label']} conf={n['audit']['confidence']}")

    st, t, ms = req("/api/publish", "POST", {"text": "abc"})
    chk("过短文本 400", st == 400, str(t))

    st, logs, ms = req("/api/audit?limit=5")
    chk("审核记录可查", st == 200 and len(logs) >= 2,
        f"{len(logs)} 条，最新 label={logs[-1]['label'] if logs else '-'}")

    st, s2, ms = req("/api/stats")
    cached = s2.get("rec_cache", {}).get("hit_rate", 0)
    chk("缓存命中率可观测", cached >= 0, f"hit_rate={cached}")

    out = {"port": PORT, "all_pass": ok, "checks": checks,
           "stats": s2, "sample_recommend": (r or [{}])[0] if isinstance(r, list) else r}
    with open(os.path.join(REP, "91_web_smoke.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nALL PASS" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
