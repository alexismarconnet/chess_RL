"""
Graphiques SVG minimalistes, sans dépendance, pour les rapports Markdown (lisibles dans VS Code et sur GitHub).
Fond blanc explicite : le rendu est identique en thème clair et sombre.
"""
import math
from html import escape

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563"]
TEXT, GRID, AXIS = "#111827", "#e5e7eb", "#6b7280"
FONT = 'font-family="Segoe UI, Helvetica, Arial, sans-serif"'


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _nice_ticks(lo: float, hi: float, n: int = 5):
    if hi <= lo:
        hi = lo + (abs(lo) or 1.0)
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=10 * mag)
    start = math.floor(lo / step + 1e-9) * step
    count = max(1, math.ceil((hi - start) / step - 1e-9))      # la dernière graduation est >= hi
    return [round(start + k * step, 12) for k in range(count + 1)]


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 10_000:
        return f"{v / 1000:.0f}k"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    if a >= 1e-2:
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return f"{v:.0e}"


def _frame(width, height, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" {FONT}>',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<text x="{width / 2}" y="22" text-anchor="middle" font-size="15" font-weight="600" fill="{TEXT}">{escape(title)}</text>']


def line_chart(series, title: str, y_label: str = "", x_label: str = "pas", log_y: bool = False,
               hlines=(), vlines=(), vline_label: str = "", width: int = 760, height: int = 320) -> str:
    """
    series : [{"name": str, "x": [...], "y": [...], "dashed": bool}] ; valeurs None / nan = trou dans la courbe.
    hlines : [(valeur, libellé)] lignes horizontales de référence.
    vlines : abscisses marquées d'un trait vertical vert (ex : promotions), légendées `vline_label`.
    """
    left, right, top, bottom = 64, 16, 36, 62
    pw, ph = width - left - right, height - top - bottom
    pts = [(x, y) for s in series for x, y in zip(s["x"], s["y"]) if _finite(x) and _finite(y) and (not log_y or y > 0)]
    ys = [p[1] for p in pts] + [h for h, _ in hlines if _finite(h) and (not log_y or h > 0)]
    out = _frame(width, height, title)
    if not pts:
        out.append(f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" fill="{AXIS}">pas de données</text></svg>')
        return "\n".join(out)
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    x1 = x1 if x1 > x0 else x0 + 1
    if log_y:
        lo, hi = math.floor(math.log10(min(ys))), math.ceil(math.log10(max(ys)))
        hi = hi if hi > lo else lo + 1
        yticks = [10.0 ** e for e in range(lo, hi + 1)]
        ty = lambda v: top + ph * (1 - (math.log10(v) - lo) / (hi - lo))  # noqa: E731
    else:
        yticks = _nice_ticks(min(ys), max(ys))
        lo, hi = yticks[0], yticks[-1]
        ty = lambda v: top + ph * (1 - (v - lo) / (hi - lo))  # noqa: E731
    tx = lambda v: left + pw * (v - x0) / (x1 - x0)  # noqa: E731
    for t in yticks:
        y = ty(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{AXIS}">{_fmt(t)}</text>')
    for t in _nice_ticks(x0, x1, 6):
        if x0 <= t <= x1:
            x = tx(t)
            out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}" stroke="{GRID}"/>')
            out.append(f'<text x="{x:.1f}" y="{top + ph + 16}" text-anchor="middle" font-size="11" fill="{AXIS}">{_fmt(t)}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{AXIS}"/>')
    for h, label in hlines:
        if _finite(h) and (not log_y or h > 0) and ty(hi if not log_y else 10.0 ** hi) <= ty(h) <= top + ph:
            y = ty(h)
            out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="#f59e0b" stroke-dasharray="6 4"/>')
            out.append(f'<text x="{left + pw - 4}" y="{y - 4:.1f}" text-anchor="end" font-size="11" fill="#b45309">{escape(label)}</text>')
    marks = [v for v in vlines if _finite(v) and x0 <= v <= x1]
    for v in marks:
        out.append(f'<line x1="{tx(v):.1f}" y1="{top}" x2="{tx(v):.1f}" y2="{top + ph}" stroke="#16a34a" '
                   f'stroke-width="1.5" stroke-dasharray="2 3"/>')
    if marks and vline_label:
        out.append(f'<text x="{left + pw - 4}" y="{top + 14}" text-anchor="end" font-size="11" fill="#15803d">'
                   f'┆ {escape(vline_label)}</text>')
    for k, s in enumerate(series):
        color = PALETTE[k % len(PALETTE)]
        dash = ' stroke-dasharray="5 3"' if s.get("dashed") else ""
        segments, cur = [], []
        for x, y in zip(s["x"], s["y"]):
            if _finite(x) and _finite(y) and (not log_y or y > 0):
                cur.append(f"{tx(x):.1f},{ty(y):.1f}")
            elif cur:
                segments.append(cur)
                cur = []
        if cur:
            segments.append(cur)
        for seg in segments:
            if len(seg) == 1:
                cx, cy = seg[0].split(",")
                out.append(f'<circle cx="{cx}" cy="{cy}" r="3" fill="{color}"/>')
            else:
                out.append(f'<polyline points="{" ".join(seg)}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        lx = left + 8 + 160 * (k % 4)
        ly = height - 26 + 14 * (k // 4)
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="3"{dash}/>')
        out.append(f'<text x="{lx + 24}" y="{ly}" font-size="12" fill="{TEXT}">{escape(s["name"])}</text>')
    out.append(f'<text x="{left + pw}" y="{top + ph + 32}" text-anchor="end" font-size="11" fill="{AXIS}">{escape(x_label)}</text>')
    if y_label:
        out.append(f'<text x="14" y="{top + ph / 2}" font-size="11" fill="{AXIS}" transform="rotate(-90 14 {top + ph / 2})" text-anchor="middle">{escape(y_label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def bar_chart(labels, values, title: str, y_label: str = "", errors=None, hlines=(), value_fmt="{:.0f}",
              width: int = 760, height: int = 320) -> str:
    """Barres verticales ; errors : demi-largeur de l'intervalle (None = pas d'intervalle) ; hlines comme line_chart."""
    left, right, top, bottom = 64, 16, 36, 48
    pw, ph = width - left - right, height - top - bottom
    errors = errors or [None] * len(values)
    lows = [v - (e or 0) for v, e in zip(values, errors) if _finite(v)] + [h for h, _ in hlines if _finite(h)]
    highs = [v + (e or 0) for v, e in zip(values, errors) if _finite(v)] + [h for h, _ in hlines if _finite(h)]
    out = _frame(width, height, title)
    if not lows:
        out.append(f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" fill="{AXIS}">pas de données</text></svg>')
        return "\n".join(out)
    yticks = _nice_ticks(min(0.0, min(lows)), max(highs) * 1.08 if max(highs) > 0 else 1.0)
    lo, hi = yticks[0], yticks[-1]
    ty = lambda v: top + ph * (1 - (v - lo) / (hi - lo))  # noqa: E731
    for t in yticks:
        y = ty(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{AXIS}">{_fmt(t)}</text>')
    slot = pw / max(1, len(values))
    bw = min(80.0, slot * 0.6)
    for k, (label, v, e) in enumerate(zip(labels, values, errors)):
        cx = left + slot * (k + 0.5)
        out.append(f'<text x="{cx:.1f}" y="{top + ph + 18}" text-anchor="middle" font-size="12" fill="{TEXT}">{escape(str(label))}</text>')
        if not _finite(v):
            continue
        y0, y1 = ty(max(0.0, lo)), ty(v)
        out.append(f'<rect x="{cx - bw / 2:.1f}" y="{min(y0, y1):.1f}" width="{bw:.1f}" height="{abs(y0 - y1):.1f}" fill="{PALETTE[0]}" rx="3"/>')
        if _finite(e) and e:
            out.append(f'<line x1="{cx:.1f}" y1="{ty(v - e):.1f}" x2="{cx:.1f}" y2="{ty(v + e):.1f}" stroke="{TEXT}" stroke-width="1.5"/>')
            for yy in (ty(v - e), ty(v + e)):
                out.append(f'<line x1="{cx - 8:.1f}" y1="{yy:.1f}" x2="{cx + 8:.1f}" y2="{yy:.1f}" stroke="{TEXT}" stroke-width="1.5"/>')
        out.append(f'<text x="{cx + bw / 2 + 4:.1f}" y="{y1 - 4:.1f}" font-size="12" fill="{TEXT}">{escape(value_fmt.format(v))}</text>')
    for h, label in hlines:
        if _finite(h):
            y = ty(h)
            out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="#f59e0b" stroke-dasharray="6 4"/>')
            out.append(f'<text x="{left + pw - 4}" y="{y - 4:.1f}" text-anchor="end" font-size="11" fill="#b45309">{escape(label)}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{AXIS}"/>')
    if y_label:
        out.append(f'<text x="14" y="{top + ph / 2}" font-size="11" fill="{AXIS}" transform="rotate(-90 14 {top + ph / 2})" text-anchor="middle">{escape(y_label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def stacked_bar_chart(x_labels, series, title: str, y_label: str = "", x_label: str = "",
                      width: int = 760, height: int = 320) -> str:
    """
    Barres empilées : series = [{"name": str, "values": [...] (une valeur par barre)}]. Une barre par x_label ;
    si les barres sont nombreuses, seule une étiquette sur k est écrite.
    """
    left, right, top, bottom = 64, 16, 36, 62
    pw, ph = width - left - right, height - top - bottom
    n = len(x_labels)
    totals = [sum(v for s in series for v in [s["values"][k]] if _finite(v)) for k in range(n)]
    out = _frame(width, height, title)
    if not n or not any(totals):
        out.append(f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" fill="{AXIS}">pas de données</text></svg>')
        return "\n".join(out)
    yticks = _nice_ticks(0.0, max(totals))
    hi = yticks[-1]
    ty = lambda v: top + ph * (1 - v / hi)  # noqa: E731
    for t in yticks:
        y = ty(t)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{AXIS}">{_fmt(t)}</text>')
    slot = pw / n
    bw = max(1.0, min(40.0, slot * 0.8))
    every = max(1, math.ceil(n / 20))
    for k in range(n):
        cx = left + slot * (k + 0.5)
        base = 0.0
        for j, s in enumerate(series):
            v = s["values"][k]
            if not _finite(v) or v <= 0:
                continue
            y0, y1 = ty(base), ty(base + v)
            out.append(f'<rect x="{cx - bw / 2:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{y0 - y1:.1f}" '
                       f'fill="{s.get("color", PALETTE[j % len(PALETTE)])}"/>')
            base += v
        if k % every == 0:
            out.append(f'<text x="{cx:.1f}" y="{top + ph + 16}" text-anchor="middle" font-size="11" fill="{AXIS}">'
                       f'{escape(str(x_labels[k]))}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="{AXIS}"/>')
    for j, s in enumerate(series):
        lx = left + 8 + 150 * (j % 5)
        ly = height - 22 + 14 * (j // 5)
        out.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="10" fill="{s.get("color", PALETTE[j % len(PALETTE)])}"/>')
        out.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="{TEXT}">{escape(s["name"])}</text>')
    if x_label:
        out.append(f'<text x="{left + pw}" y="{top + ph + 30}" text-anchor="end" font-size="11" fill="{AXIS}">{escape(x_label)}</text>')
    if y_label:
        out.append(f'<text x="14" y="{top + ph / 2}" font-size="11" fill="{AXIS}" transform="rotate(-90 14 {top + ph / 2})" text-anchor="middle">{escape(y_label)}</text>')
    out.append("</svg>")
    return "\n".join(out)
