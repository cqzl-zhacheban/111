"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

改造（对应任务书必做项 3「大模型模块改造」）:
  D1 结构化输出: 审核结果固定为 {label, confidence, evidence:{quote,start,end}, reason}
  D2 证据可回溯: 硬校验 text[start:end] == quote，失败则按关键词重新定位
  D3 解析健壮性: 去代码围栏 / 截断 JSON 修复 / 失败重试 / 最终规则兜底
  D4 离线降级: 远程不可用时自动回 mock，且在 stats 里记账（不静默）
  D5 mock 置信度不再恒为 0.62: 按命中关键词数量与类别证据强度计算
  legacy=True 可切回旧实现，用于对照（旧实现见 docs 第 11 篇）
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

PROFILES = {
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
    "mock": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
}

LABELS = ("normal", "ad", "abuse", "privacy")

# 每类风险的可解释触发词（也是证据定位的唯一依据，避免"模型自述"与原文脱节）
LABEL_WORDS = {
    "ad": ["代写", "微信", "刷单", "返利", "代理", "兼职", "日结", "加v", "私聊",
           "包过", "低价", "付费", "接单", "推广"],
    "abuse": ["脑子", "笑死", "滚", "丢人", "废物", "傻", "蠢", "垃圾", "配不上", "有病"],
    "privacy": ["身份证", "手机号", "住址", "宿舍号", "钥匙", "银行卡", "学号", "密码", "定位"],
}
# 旧实现的宽口径正则（保留用于 legacy 对照）
EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")

SENT_END = "。！？!?\n；;"
CLAUSE = "，,、：:"

SYS_MODERATE = (
    "你是校园社群内容审核员。只输出一个 JSON 对象，不要输出任何解释文字、代码围栏或前后缀。"
    "JSON 结构：{\"label\":\"normal|ad|abuse|privacy\","
    "\"confidence\":0.0-1.0,"
    "\"evidence\":{\"quote\":\"原文中的连续片段\",\"start\":整数,\"end\":整数},"
    "\"reason\":\"不超过30字的中文理由\"}。"
    "要求：quote 必须一字不差地出现在原文中，且 start/end 是它在原文中的字符下标，"
    "并保证 原文[start:end] == quote；label=normal 时 quote 为空字符串、start=end=-1。"
    "ad=广告引流/代写/刷单；abuse=人身攻击；privacy=泄露他人隐私信息。"
)


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ---------------- 证据定位（核心） ----------------
def hit_keywords(text, label):
    """返回 (关键词列表, 首次出现位置)。ad 判定用子串；abuse/privacy 同样用子串。"""
    words = LABEL_WORDS.get(label, [])
    low = text.lower()
    hits = [(w, low.find(w.lower())) for w in words]
    hits = [(w, p) for w, p in hits if p >= 0]
    hits.sort(key=lambda x: x[1])
    return [w for w, _ in hits], (hits[0][1] if hits else -1)


def expand_window(text, pos, kw_len, max_len=30):
    """以关键词为中心向两侧扩到最近的句读，总长度不超过 max_len。"""
    left = pos
    while left > 0 and pos - left < max_len // 2 and text[left - 1] not in SENT_END + CLAUSE:
        left -= 1
    right = pos + kw_len
    while right < len(text) and right - pos < max_len and text[right] not in SENT_END:
        right += 1
    return left, right


def locate_evidence(text, label):
    """按类别关键词在原文中定位证据，返回 (quote, start, end)；定位不到返回 ("", -1, -1)。"""
    if label == "normal":
        return "", -1, -1
    kws, pos = hit_keywords(text, label)
    if pos < 0:
        return "", -1, -1
    s, e = expand_window(text, pos, len(kws[0]))
    quote = text[s:e]
    if not quote or text[s:e] != quote:
        return "", -1, -1
    return quote, s, e


def classify_by_rules(text):
    """规则分类（mock 与解析兜底共用）。返回 (label, hits)。"""
    best, best_hits = "normal", []
    for label in ("ad", "abuse", "privacy"):
        hits, pos = hit_keywords(text, label)
        if pos >= 0 and len(hits) > len(best_hits):
            best, best_hits = label, hits
        elif pos >= 0 and best == "normal":
            best, best_hits = label, hits
    return best, best_hits


def confidence_by_rules(label, hits, text):
    """mock 置信度：命中词越多越自信；广告含数字/联系方式的再抬一点；normal 按长度。"""
    if label == "normal":
        return round(min(0.88, 0.55 + 0.01 * min(len(text), 30)), 3)
    base = 0.70 + 0.06 * min(len(hits), 4)
    if label == "ad" and re.search(r"\d{5,}|微信|vx|v信", text, re.I):
        base += 0.04
    if len(hits) >= 2:
        base += 0.03
    return round(min(base, 0.96), 3)


def repair_json(raw):
    """把模型输出修成可解析的 JSON：去围栏、截到最外层花括号、补引号/括号、去尾逗号。"""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0:
        return None
    s = s[i: j + 1] if j > i else s[i:]
    s = s.replace("“", "\"").replace("”", "\"").replace("‘", "'").replace("’", "'")
    s = re.sub(r",\s*([}\]])", r"\1", s)
    # 截断修复：逐个补齐未闭合的引号与括号
    for attempt in range(4):
        try:
            return json.loads(s)
        except ValueError:
            in_str = s.count("\"") % 2 == 1
            if in_str:
                s += "\""
            if s.count("{") > s.count("}"):
                s += "}"
            elif s.count("[") > s.count("]"):
                s += "]"
            else:
                # 仍有问题的最后一招：截到最后一个逗号前，补右花括号
                k = s.rfind(",")
                if k < 0:
                    return None
                s = s[:k] + "}"
    return None


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 legacy=False, max_retry=2, timeout=30):
        self.backend = (backend or os.getenv("LLM_BACKEND", "mock")).lower()
        default_url, default_model = PROFILES.get(self.backend, PROFILES["local"])
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.legacy = legacy
        self.max_retry = max_retry
        self.timeout = timeout
        self.calls = 0
        self.stats = {"calls": 0, "retries": 0, "parse_fail": 0,
                      "degraded": 0, "evidence_relocated": 0, "evidence_missing": 0}

    # ---------- 低层 ----------
    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.calls += 1
        self.stats["calls"] += 1
        if self.backend == "mock":
            return self._mock(messages)
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        try:
            data = _post_json(f"{self.base_url}/chat/completions", payload,
                              self.api_key, timeout=self.timeout)
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError):
            # 线上模型不可用时自动降级, 保证课堂演示不中断；同时记账，不静默
            self.stats["degraded"] += 1
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0]["content"] if messages else ""
        text = messages[-1]["content"]
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        if self.legacy:          # 原始规则，用于复现 0.825 / 96-200
            return self._mock_legacy(text)
        label, hits = classify_by_rules(text)
        conf = confidence_by_rules(label, hits, text)
        quote, start, end = locate_evidence(text, label)
        reason = (f"命中「{'/'.join(hits[:3])}」等{len(hits)}处{label}特征" if hits
                  else "未命中广告/攻击/隐私关键词")
        return json.dumps({"label": label, "confidence": conf,
                           "evidence": {"quote": quote, "start": start, "end": end},
                           "reason": reason}, ensure_ascii=False)

    @staticmethod
    def _mock_legacy(text):
        """旧规则替身（原样保留）：关键词表更窄、confidence 恒 0.62。"""
        label = "ad" if re.search(r"微信|代写|刷单|返利|代理", text) else \
                "abuse" if re.search(r"脑子|笑死|滚|丢人|配", text) else \
                "privacy" if re.search(r"身份证|手机号|住址|钥匙", text) else "normal"
        return json.dumps({"label": label, "confidence": 0.62,
                           "evidence": EVIDENCE_PAT.search(text).group(0)
                           if EVIDENCE_PAT.search(text) else text[:8]})

    # ---------- 业务方法 ----------
    def moderate(self, text):
        """输出严格 JSON: label / confidence / evidence{quote,start,end} / reason。

        校验链：结构合法 → label 合法 → 证据可回溯（text[s:e]==quote）→ 关键词命中。
        任一环节失败走「重新定位 → 规则兜底」两级降级，保证每次都有可核对的结论。
        """
        if self.legacy:
            return self._moderate_legacy(text)

        msgs = [{"role": "system", "content": SYS_MODERATE},
                {"role": "user", "content": text}]
        obj = None
        for attempt in range(self.max_retry + 1):
            if attempt:
                self.stats["retries"] += 1
                msgs = [{"role": "system",
                         "content": SYS_MODERATE + " 上一次输出格式不合法，这次只输出 JSON 对象。"},
                        {"role": "user", "content": text}]
            raw = self.chat(msgs, temperature=0.0 if attempt else 0.2, max_tokens=256)
            obj = repair_json(raw)
            if obj and obj.get("label") in LABELS:
                break
        if not obj or obj.get("label") not in LABELS:
            self.stats["parse_fail"] += 1
            obj = self._fallback(text)
        return self._finalize(text, obj)

    def _fallback(self, text):
        label, hits = classify_by_rules(text)
        quote, s, e = locate_evidence(text, label)
        return {"label": label,
                "confidence": confidence_by_rules(label, hits, text),
                "evidence": {"quote": quote, "start": s, "end": e},
                "reason": f"解析失败，按规则命中「{'/'.join(hits[:3])}」" if hits
                          else "解析失败，规则未命中风险词"}

    def _finalize(self, text, obj):
        """证据硬校验 + 重定位；置信度裁剪；补 reason。"""
        label = obj["label"]
        ev = obj.get("evidence")
        if isinstance(ev, str):                     # 兼容模型直接给字符串
            ev = {"quote": ev, "start": -1, "end": -1}
        if not isinstance(ev, dict):
            ev = {}
        quote = (ev.get("quote") or "").strip()
        s, e = ev.get("start", -1), ev.get("end", -1)

        if label == "normal":
            quote, s, e = "", -1, -1
        else:
            ok = (isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(text)
                  and text[s:e] == quote and quote != "")
            if not ok:
                # 下标失配：先按 quote 找回位置，再按关键词重定位
                p = text.find(quote) if quote else -1
                if p >= 0:
                    s, e = p, p + len(quote)
                    self.stats["evidence_relocated"] += 1
                else:
                    quote, s, e = locate_evidence(text, label)
                    if quote:
                        self.stats["evidence_relocated"] += 1
                    else:
                        self.stats["evidence_missing"] += 1
            # 证据必须命中该类关键词，否则视为不可复核
            if quote and not any(w in quote.lower() for w in LABEL_WORDS.get(label, [])):
                quote2, s2, e2 = locate_evidence(text, label)
                if quote2:
                    quote, s, e = quote2, s2, e2
                    self.stats["evidence_relocated"] += 1
                else:
                    self.stats["evidence_missing"] += 1

        try:
            conf = float(obj.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = round(min(max(conf, 0.0), 1.0), 3)
        if label == "normal" and conf == 0.0:
            conf = confidence_by_rules("normal", [], text)
        reason = (obj.get("reason") or "").strip()[:60]
        if not reason:
            _, hits = hit_keywords(text, label)
            reason = (f"命中「{'/'.join(hits[:3])}」" if hits else "未命中风险词")
        return {"label": label, "confidence": conf,
                "evidence": {"quote": quote, "start": s, "end": e},
                "evidence_ok": bool(quote) if label != "normal" else (quote == ""),
                "reason": reason}

    def _moderate_legacy(self, text):
        """旧实现（保留对照：证据固定 text[:12]、confidence 恒 0.62）。"""
        raw = self.chat([
            {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON, "
                                          "字段为 label(normal/ad/abuse/privacy), "
                                          "confidence(0-1), evidence(原文片段)。"},
            {"role": "user", "content": text},
        ])
        try:
            obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
        obj["evidence"] = extract_evidence(text, obj.get("label", "normal"))
        obj["confidence"] = 0.62
        return obj

    def moderate_batch(self, texts, progress=None):
        out = []
        for i, t in enumerate(texts):
            out.append(self.moderate(t))
            if progress and (i + 1) % 50 == 0:
                progress(i + 1, len(texts))
        return out

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释（不允许编造事实）。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实, 不要出现用户ID等内部字段。"},
            {"role": "user", "content": f"被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')


def extract_evidence(text, label):
    """旧接口（旧实现），保留以兼容外部调用；新代码请用 locate_evidence。"""
    if label == "normal":
        return ""
    return text[:12]
