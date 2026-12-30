"""极简 SVG 折线图（不依赖 matplotlib，保证离线可跑）。

用法:
    from viz import line_chart
    line_chart([{"name": "train loss", "x": [...], "y": [...], "color": "#2563eb"}],
               "reports/xx.svg", title="...", xlabel="epoch", ylabel="loss")
"""
import os


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def line_chart(series, path, title="", xlabel="x", ylabel="y", width=720, height=420,
               y_min=None, y_max=None):
    """series: list[dict(name, x, y, color?, dash?)]"""
    W, H = width, height
    ml, mr, mt, mb = 70, 150, 46, 56
    pw, ph = W - ml - mr, H - mt - mb
    xs = [v for s in series for v in s["x"]]
    ys = [v for s in series for v in s["y"]]
    if not xs:
        return
    x0, x1 = min(xs), max(xs)
    y0 = min(ys) if y_min is None else y_min
    y1 = max(ys) if y_max is None else y_max
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1
    pad = (y1 - y0) * 0.06
    y0, y1 = y0 - pad, y1 + pad

    def px(v):
        return ml + (v - x0) / (x1 - x0) * pw

    def py(v):
        return mt + ph - (v - y0) / (y1 - y0) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{ml}" y="26" font-size="15" fill="#111827">{_esc(title)}</text>']
    # y 网格 + 刻度
    for i in range(5):
        v = y0 + (y1 - y0) * i / 4
        y = py(v)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" '
                   f'stroke="#e5e7eb" stroke-width="1"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" font-size="11" fill="#6b7280" '
                   f'text-anchor="end">{v:.3g}</text>')
    # x 刻度
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        x = px(v)
        out.append(f'<text x="{x:.1f}" y="{mt + ph + 20}" font-size="11" fill="#6b7280" '
                   f'text-anchor="middle">{v:.4g}</text>')
    out.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#9ca3af"/>')
    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#9ca3af"/>')
    out.append(f'<text x="{ml + pw / 2}" y="{H - 14}" font-size="12" fill="#374151" '
               f'text-anchor="middle">{_esc(xlabel)}</text>')
    out.append(f'<text x="16" y="{mt + ph / 2}" font-size="12" fill="#374151" '
               f'transform="rotate(-90 16 {mt + ph / 2})" text-anchor="middle">{_esc(ylabel)}</text>')
    # 折线
    for k, s in enumerate(series):
        color = s.get("color", ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"][k % 5])
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(s["x"], s["y"]))
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                   f'stroke-width="2"{dash}/>')
        ly = mt + 14 + k * 20
        out.append(f'<line x1="{ml + pw + 16}" y1="{ly}" x2="{ml + pw + 40}" y2="{ly}" '
                   f'stroke="{color}" stroke-width="2"{dash}/>')
        out.append(f'<text x="{ml + pw + 46}" y="{ly + 4}" font-size="11" fill="#374151">'
                   f'{_esc(s["name"])}</text>')
    out.append("</svg>")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def bar_chart(bars, path, title="", ylabel="ms", width=720, height=420):
    """bars: list[dict(name, value, color?)]，用于延迟对比等单指标柱状图。"""
    W, H = width, height
    ml, mr, mt, mb = 76, 24, 52, 92
    pw, ph = W - ml - mr, H - mt - mb
    if not bars:
        return
    vmax = max(b["value"] for b in bars) or 1.0
    vmax *= 1.12
    n = len(bars)
    slot = pw / n
    bw = slot * 0.62
    colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]

    def py(v):
        return mt + ph - v / vmax * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="{ml}" y="28" font-size="15" fill="#111827">{_esc(title)}</text>']
    for i in range(5):
        v = vmax * i / 4
        y = py(v)
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" '
                   f'stroke="#e5e7eb"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" font-size="11" fill="#6b7280" '
                   f'text-anchor="end">{v:.3g}</text>')
    for k, b in enumerate(bars):
        x = ml + slot * k + (slot - bw) / 2
        y = py(b["value"])
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" '
                   f'height="{mt + ph - y:.1f}" fill="{b.get("color", colors[k % 6])}" '
                   f'rx="3"/>')
        out.append(f'<text x="{x + bw / 2:.1f}" y="{y - 6:.1f}" font-size="11" '
                   f'fill="#111827" text-anchor="middle">{b["value"]:.3g}</text>')
        out.append(f'<text x="{x + bw / 2:.1f}" y="{mt + ph + 16}" font-size="10" '
                   f'fill="#374151" text-anchor="middle" '
                   f'transform="rotate(-25 {x + bw / 2:.1f} {mt + ph + 16})">'
                   f'{_esc(b["name"])}</text>')
    out.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#9ca3af"/>')
    out.append(f'<text x="18" y="{mt + ph / 2}" font-size="12" fill="#374151" '
               f'transform="rotate(-90 18 {mt + ph / 2})" text-anchor="middle">{_esc(ylabel)}</text>')
    out.append("</svg>")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
