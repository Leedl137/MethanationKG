#!/usr/bin/env python
"""V16 full-library curve digitizer: A3 tracing + auto axis calibration + VLM anchors.

Per page (checkpointed in ckpt/<pdf>_p<page>.json):
  1. render 170dpi JPEG
  2. detect plot frames (Canny quads, reading order)
  3. one VLM call: panels (axis ranges/units/chart type) + curves
     (legend name, color, axis side, anchors at tick temps)
  4. calibrate axes: VLM min/max mapped to first/last detected tick marks
     (frame edges as fallback anchors)
  5. per curve: canonical color (V6 COLOR_MAP) refined by nearest in-panel
     pixels -> tracer.trace(target_bgr=..., mask_legend=True) -> bin 5C
  6. anchor correction: offset = vlm - trace at anchor temps, clip +-12pp,
     linear interp (vlm_anchor logic)
Fallback: any failure -> calib_quality='fallback', no records (V15 kept at merge).
"""
import base64, copy, json, os, re, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.stdout.reconfigure(encoding='utf-8')
CV = os.path.join(ROOT := os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  '_cv_precision')
sys.path.insert(0, CV)
sys.path.insert(0, ROOT)
import numpy as np
import cv2
from methanation_kg.vision.tracing import tracer as T
from methanation_kg.vision import vlm_digitizer as V6
from openai import OpenAI

V16 = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(V16, 'ckpt')
os.makedirs(CKPT, exist_ok=True)
DPI = 170

_client = None


def _get_client():
    """Lazy OpenAI client. Never constructed in offline replay mode
    (V16_OFFLINE_REPLAY=1), so replay never reads the API key file."""
    global _client
    if os.environ.get('V16_OFFLINE_REPLAY'):
        raise RuntimeError('offline replay mode: VLM calls are disabled')
    if _client is None:
        _key = re.search(
            r"api_key\s*=\s*'([^']+)'",
            open(os.path.join(ROOT, 'BATCH_REEXTRACT.py'), encoding='utf-8').read()
        ).group(1)
        _client = OpenAI(api_key=_key,
                         base_url=os.environ.get('ARK_BASE_URL', 'https://ark.cn-beijing.volces.com/api/v3'))
    return _client
MODEL = os.environ.get("ARK_ENDPOINT", "")

CLIP = 12.0

VLM_PROMPT = """Analyze this page from a CO2 methanation paper. Find ALL performance chart panels
showing CO2 conversion / CH4 selectivity / CH4 yield versus temperature —
BOTH line charts AND bar charts (grouped bars at several temperatures count:
chart_type "bar", treat each bar's top as its value).
Ignore XRD/XPS/TEM/TPR/TGA/Raman/Arrhenius/stability-vs-time plots.

Return ONLY JSON:
{"panels": [{"label": "a", "chart_type": "line"|"bar",
  "x_ticks": [200, 250, 300, 350, 400], "x_unit": "C"|"K",
  "y_left": {"ticks": [0, 20, 40, 60, 80, 100], "metric": "co2_conversion"|"ch4_selectivity"|"ch4_yield"|"other"},
  "y_right": {"ticks": [...], "metric": "..."} or null,
  "curves": [{"name": "Ni/ZrO2-P (as written in legend)", "axis": "left"|"right",
    "color": "detailed color e.g. dark navy blue", "color_category": "blue",
    "anchors": [{"t": 200, "v": 3.5}, ...]}]}]}
x_ticks / y ticks: the axis tick LABEL VALUES exactly as printed, in order.
For each panel also give "legend_box": [x0, y0, x1, y1] — the legend's bounding box
as 0-1 fractions of the PANEL frame (null if no visible legend inside the panel),
and "subject": the single catalyst name the whole panel is about when the legend
lists metrics instead of catalysts (typical for bar charts; read the caption or
in-plot label), else null.
For each curve give anchors: approximate y values at every x-axis TICK temperature
(read the tick labels; t in the axis unit). 4-10 anchors per curve, best effort.
If no performance chart panel exists on this page, return {"panels": []}."""


# ---------------------------------------------------------------- frame detection
def detect_frames(img):
    """All plot-frame quads on the page, in reading order (row-clustered)."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        area = cv2.contourArea(approx)
        if len(approx) >= 4 and 0.01 * w * h < area < 0.7 * w * h:
            x, y, rw, rh = cv2.boundingRect(approx)
            if 0.6 < rw / max(rh, 1) < 5 and rw > 0.12 * w and rh > 0.08 * h:
                if rw * rh > 0.6 * w * h or (rw > 0.9 * w and rh > 0.85 * h):
                    continue
                cands.append([x, y, x + rw, y + rh])
    # dedupe nested/near-identical
    cands.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    out = []
    for b in cands:
        if any(abs(b[0] - o[0]) < 0.02 * w and abs(b[1] - o[1]) < 0.02 * h
               and abs(b[2] - o[2]) < 0.02 * w and abs(b[3] - o[3]) < 0.02 * h
               for o in out):
            continue
        out.append(b)
    # drop frames fully contained in a larger kept frame (inner content contours)
    out = [b for b in out if not any(
        b is not o and b[0] >= o[0] - 4 and b[1] >= o[1] - 4
        and b[2] <= o[2] + 4 and b[3] <= o[3] + 4 for o in out)]
    split = []
    for b in out:
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        internal = []
        if bw / max(bh, 1) > 1.8:
            reg = gray[y0:y1 + 1, x0:x1 + 1]
            profile = (reg < 160).mean(axis=0)
            xs = np.where(profile > 0.75)[0] + x0
            groups = []
            for x in xs:
                if not groups or x - groups[-1][-1] > 2:
                    groups.append([int(x)])
                else:
                    groups[-1].append(int(x))
            internal = [round(float(np.mean(g))) for g in groups
                        if x0 + 0.12 * w < np.mean(g) < x1 - 0.12 * w]
        if len(internal) >= 2:
            for a, z in zip([x0] + internal, internal + [x1]):
                if z - a > 0.12 * w:
                    split.append([int(a), y0, int(z), y1])
        else:
            split.append(b)
    out = split
    # reading order: cluster into rows by y-center, sort rows then x
    out.sort(key=lambda b: (round(((b[1] + b[3]) / 2) / (0.12 * h)), b[0]))
    return out


def _tick_evidence(gray, side, pos, frame):
    x0, y0, x1, y1 = frame
    coordinates = []
    if side in ('left', 'right'):
        for y in range(y0, y1 + 1):
            lo, hi = max(0, pos - 8), min(gray.shape[1], pos + 9)
            row = gray[y, lo:hi] < 160
            runs = np.where(np.diff(np.r_[False, row, False].astype(np.int8)) != 0)[0]
            for a, b in zip(runs[::2], runs[1::2]):
                length = b - a
                center = (a + b - 1) / 2 + lo
                if 3 <= length <= 20 and abs(center - pos) <= 2:
                    coordinates.append(y)
                    break
    else:
        for x in range(x0, x1 + 1):
            lo, hi = max(0, pos - 8), min(gray.shape[0], pos + 9)
            col = gray[lo:hi, x] < 160
            runs = np.where(np.diff(np.r_[False, col, False].astype(np.int8)) != 0)[0]
            for a, b in zip(runs[::2], runs[1::2]):
                length = b - a
                center = (a + b - 1) / 2 + lo
                if 3 <= length <= 20 and abs(center - pos) <= 2:
                    coordinates.append(x)
                    break
    groups = []
    for value in coordinates:
        if not groups or value - groups[-1][-1] > 2:
            groups.append([value])
        else:
            groups[-1].append(value)
    short = [g for g in groups if len(g) <= 5]
    span = (short[-1][-1] - short[0][0]) if short else 0
    return len(short), span


def refine_frames(img, frames):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    refined, infos = [], []
    for frame in frames:
        x0, y0, x1, y1 = map(int, frame)
        bw, bh = x1 - x0, y1 - y0
        tx = min(40, max(8, round(0.12 * min(bw, bh))))
        box = [x0, y0, x1, y1]
        border_info = {}
        for side, expected, axis in [('left', x0, 'x'), ('right', x1, 'x'),
                                     ('top', y0, 'y'), ('bottom', y1, 'y')]:
            lo = max(0, expected - tx)
            hi = min(gray.shape[1 if axis == 'x' else 0] - 1, expected + tx)
            candidates = []
            for pos in range(lo, hi + 1):
                if side in ('left', 'right'):
                    line = gray[y0:y1 + 1, pos]
                else:
                    line = gray[pos, x0:x1 + 1]
                coverage = float((line < 180).mean()) if line.size else 0.0
                distance = abs(pos - expected) / max(tx, 1)
                candidates.append((coverage - 0.03 * distance, coverage, pos))
            score, coverage, pos = max(candidates)
            groups, span = _tick_evidence(gray, side, pos, (x0, y0, x1, y1))
            span_ratio = span / max(1, (y1 - y0) if side in ('left', 'right')
                                    else (x1 - x0))
            accepted = (coverage >= 0.55 or
                        (coverage >= 0.10 and groups >= 4 and span_ratio >= 0.45))
            border_info[side] = {'position': pos, 'coverage': round(coverage, 3),
                                 'tick_groups': groups, 'tick_span_ratio': round(span_ratio, 3),
                                 'accepted': accepted, 'original': expected,
                                 'method': ('coverage' if coverage >= 0.55
                                            else 'tick_supported' if accepted else 'coarse')}
            if accepted:
                box[0 if side == 'left' else 2 if side == 'right'
                    else 1 if side == 'top' else 3] = pos
        valid = box[2] > box[0] and box[3] > box[1]
        refined.append(box if valid else list(frame))
        infos.append({'input': list(frame), 'output': box if valid else list(frame),
                      'borders': border_info,
                      'confidence': round(min(v['coverage'] for v in border_info.values()), 3),
                      'refined_sides': sum(v['accepted'] for v in border_info.values())})
    return refined, infos


# ---------------------------------------------------------------- VLM
def vlm_semantic_map(img):
    ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(enc.tobytes()).decode()
    last_err = None
    for _attempt in range(2):
        try:
            resp = _get_client().chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=6000,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
            txt = resp.choices[0].message.content
            m = re.search(r'\{.*\}', txt, re.S)
            if not m:
                raise ValueError('no json')
            return json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError) as e:
            last_err = e
            time.sleep(1)
    raise ValueError(f'vlm parse failed: {last_err}')


# ---------------------------------------------------------------- calibration
def calibrate_panel(img, frame, tick_vals, axis, s=1.0, force_frame_edge=False):
    """anchors from axis tick marks. tick_vals: VLM-read tick label values
    (sorted ascending). If the number of detected tick marks equals the number
    of tick values, map pairwise in order (x: left->right, y: top->bottom maps
    to descending values). Otherwise fall back to frame edges + min/max.
    force_frame_edge=True (ablation): skip tick matching entirely and always
    return the frame-edge fallback with quality 'degraded_no_ticks'."""
    x0, y0, x1, y1 = [int(v) for v in frame]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = max(6, int(8 * s))
    tick_vals = sorted(float(v) for v in tick_vals)
    vmin, vmax = tick_vals[0], tick_vals[-1]
    if force_frame_edge:
        if axis == 'x':
            return [[vmin, x0], [vmax, x1]], 'degraded_no_ticks'
        return [[vmax, y0], [vmin, y1]], 'degraded_no_ticks'
    ticks = []
    if axis == 'x':
        strip = gray[max(0, y1 - bw):y1 + bw + 1, x0:x1]
        dark = strip < 120
        cov = dark.sum(axis=1)
        li = int(np.argmax(cov)) if len(cov) and cov.max() >= 3 else None
        if li is not None:
            for seg in (dark[li + 1:], dark[:li]):  # below line, then above
                prof = seg.sum(axis=0)
                ticks = [t + x0 for t in T._tick_centers_1d(prof, min_h=3)]
                if len(ticks) == len(tick_vals):
                    break
        if len(ticks) == len(tick_vals):
            a = [[tick_vals[0], ticks[0]], [tick_vals[-1], ticks[-1]]]
            return a, 'ok'
        return [[vmin, x0], [vmax, x1]], 'degraded_no_ticks'
    else:
        strip = gray[y0:y1, max(0, x0 - bw):x0 + bw + 1]
        dark = strip < 120
        cov = dark.sum(axis=0)
        li = int(np.argmax(cov)) if len(cov) and cov.max() >= 3 else None
        if li is not None:
            for seg in (dark[:, :li], dark[:, li + 1:]):  # left, then right of line
                prof = seg.sum(axis=1)
                ticks = [t + y0 for t in T._tick_centers_1d(prof, min_h=3)]
                if len(ticks) == len(tick_vals):
                    break
        if len(ticks) == len(tick_vals):
            # top tick = largest value
            return [[tick_vals[-1], ticks[0]], [tick_vals[0], ticks[-1]]], 'ok'
        return [[vmax, y0], [vmin, y1]], 'degraded_no_ticks'


def _dtype_metric(dt):
    """Map a per-curve data_type string to the schema metric name."""
    d = str(dt or '').lower()
    if 'ch4' in d and 'select' in d:
        return 'ch4_selectivity'
    if 'ch4' in d and 'yield' in d:
        return 'ch4_yield'
    if 'co2' in d and 'conv' in d:
        return 'co2_conversion'
    if re.match(r'^co[\s_-]*yield', d) or (
            'co' in d and 'ch4' not in d and 'yield' in d):
        return 'co_yield'
    if re.match(r'^co[\s_-]*(sel|select)', d) or (
            'co' in d and 'ch4' not in d and 'select' in d):
        return 'co_selectivity'
    return None


def _hue_deg(px):
    """Hue in degrees for an (n, 3) colour array; channel order-agnostic."""
    p = np.asarray(px, np.float32).reshape(-1, 3)
    mx = p.max(axis=1)
    mn = p.min(axis=1)
    rng = np.where(mx - mn < 1e-6, 1e-6, mx - mn)
    c0, c1, c2 = p[:, 0], p[:, 1], p[:, 2]
    h = np.zeros(len(p), np.float32)
    m0 = mx == c0
    h[m0] = 60.0 * np.mod((c1[m0] - c2[m0]) / rng[m0], 6.0)
    m1 = (~m0) & (mx == c1)
    h[m1] = 60.0 * ((c2[m1] - c0[m1]) / rng[m1] + 2.0)
    m2 = (~m0) & (~m1)
    h[m2] = 60.0 * ((c0[m2] - c1[m2]) / rng[m2] + 4.0)
    return h


def refine_color(img, frame, canonical_bgr, radius=120.0, legacy=False):
    """Snap the palette colour to the ink core of that hue inside the frame.

    The palette entry can sit far from the printed ink (``bright magenta
    purple`` is ~110 units off the real magenta), and anti-aliasing dilutes ink
    toward the page white.  Matching the *nearest* pixels therefore returns the
    pale halo rather than the core, and the tracer then only sees the fragments
    where a stroke happened to be thin.  So match by hue over a wider radius
    and keep the least-diluted (deepest ink) subset.
    """
    x0, y0, x1, y1 = [int(v) for v in frame]
    reg = img[y0:y1, x0:x1].astype(np.float32)
    canon = np.array(canonical_bgr, np.float32)
    d = np.sqrt(((reg - canon) ** 2).sum(axis=2))
    if legacy or canon.max() - canon.min() < 25:
        # grey / black ink: the closest pixels are already the core
        ys, xs = np.where(d < 60)
        if len(ys) < 20:
            return [float(v) for v in canon]
        sel = d[ys, xs]
        keep = sel <= np.quantile(sel, 0.25)
        return [float(v) for v in np.median(reg[ys[keep], xs[keep]], axis=0)]
    ys, xs = np.where(d < radius)
    if len(ys) < 20:
        return [float(v) for v in canon]
    px = reg[ys, xs]
    hc = _hue_deg(canon)[0]
    hp = _hue_deg(px)
    dh = np.abs(hp - hc)
    hue_ok = np.minimum(dh, 360.0 - dh) < 30.0
    # near-grey pixels have a numerically defined but meaningless hue: without
    # this guard a black axis / label inside the radius wins the "deepest ink"
    # vote, and a colour that is absent from the figure is silently traced as
    # black (p37 "Ce" rode the equilibrium line this way).
    chroma_px = px.max(axis=1) - px.min(axis=1)
    chroma_ok = chroma_px >= max(30.0, 0.45 * float(canon.max() - canon.min()))
    sel = hue_ok & chroma_ok
    if sel.sum() < 20:
        sel = hue_ok
    if sel.sum() < 20:
        return [float(v) for v in canon]
    px = px[sel]
    strength = 255.0 - px.min(axis=1)
    keep = strength >= np.quantile(strength, 0.85)
    return [float(v) for v in np.median(px[keep], axis=0)]


# ------------------------------------------------------ legend re-localization
LEGEND_V2_CACHE = os.path.join(V16, 'legend_v2_cache.json')
LEGEND_V2_PROMPT = (
    "Look at this chart panel from a scientific paper. Find the COMPLETE legend "
    "including ALL its rows and the swatches (color/line/marker samples) next to "
    "each label. Return ONLY JSON: {\"legend_box\": [x0, y0, x1, y1]} with "
    "normalized 0-1 coordinates relative to this panel image. The box must "
    "tightly enclose the entire legend and must NOT include plotted curves or "
    "axis labels.")

_legend_v2_cache_memo = None


def _legend_v2_cache():
    global _legend_v2_cache_memo
    if _legend_v2_cache_memo is None:
        _legend_v2_cache_memo = (
            json.load(open(LEGEND_V2_CACHE, encoding='utf-8'))
            if os.path.exists(LEGEND_V2_CACHE) else {})
    return _legend_v2_cache_memo


def _legend_v2_key(pdf, page_num, panel_index):
    return f'{pdf}|{page_num}|{panel_index if panel_index is not None else 0}'


def _compact_color_components(region, bgr, thr=60):
    """Compact (swatch-like) components matching a target color."""
    dist = np.sqrt(
        ((region.astype(np.float32) - np.array(bgr, np.float32)) ** 2).sum(axis=2))
    mask = (dist < thr).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        if 3 <= bw <= 45 and 3 <= bh <= 45 and 5 <= area <= 600 \
                and 0.2 <= bw / max(bh, 1) <= 5:
            out.append(cent[i])
    return out


def _legend_box_stats(img, legend_px, curves):
    """(n_swatch_rows, n_text_components) of a candidate legend region."""
    x0, y0, x1, y1 = [int(round(v)) for v in legend_px]
    h, w = img.shape[:2]
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 - x0 < 10 or y1 - y0 < 8:
        return 0, 0
    region = img[y0:y1, x0:x1]
    colors = []
    for c in (curves or [])[:6]:
        try:
            colors.append(V6.color_description_to_bgr(c.get('color', ''),
                                                      c.get('color_category')))
        except Exception:
            pass
    centers = []
    for bgr in colors:
        centers.extend(_compact_color_components(region, bgr))
    rows = {round(float(cy) / 12.0) for cx, cy in centers}
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    dark = (gray < 120).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(dark, 8)
    small = sum(1 for i in range(1, n)
                if 2 <= stats[i, 4] <= 400 and stats[i, 2] <= 30
                and stats[i, 3] <= 30)
    return len(rows), small


def legend_box_plausible(img, frame, legend_px, curves):
    """Validate a candidate legend box: a real legend contains >=1 row of
    compact color swatches plus >=5 dark text components (curve-fragment /
    annotation regions lack one of the two). Returns (ok, reason)."""
    rows, small = _legend_box_stats(img, legend_px, curves)
    if rows < 1:
        return False, f'no swatch rows ({small} text comps)'
    if small < 5:
        return False, f'too few text pixels ({small})'
    if rows < 2 and len(curves or []) > 1:
        return False, f'multi-curve panel, only {rows} swatch row'
    return True, 'ok'


def sample_legend_colors(img, frame, panel, legend_px):
    """Sample trace target colors directly from legend swatches.

    Crops the (corrected) legend box, clusters colored pixels into rows
    (legend entries), takes the median color of each row's left-most color
    cluster (the swatch), and maps rows to panel curves in order. When the
    curve count is a multiple of the row count (e.g. one legend shared by
    two metric panels), rows map cyclically. Returns {curve_name: [b,g,r]}
    or None on any failure (caller falls back to canonical VLM colors).
    """
    h_img, w_img = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in legend_px]
    x0, x1 = max(0, x0), min(w_img, x1)
    y0, y1 = max(0, y0), min(h_img, y1)
    if x1 - x0 < 12 or y1 - y0 < 8:
        return None
    region = img[y0:y1, x0:x1]
    reg = region.astype(np.float32)
    mx = reg.max(axis=2)
    mn = reg.min(axis=2)
    sat = mx - mn
    colored = ((sat > 40) | (mx < 120)).astype(np.uint8)
    curves = panel.get('curves', [])
    if not curves:
        return None
    rh, rw = region.shape[:2]
    # Legend rows are defined by the swatch COLUMN on the left edge of the
    # box (swatches are vertically aligned there); text and intruding plot
    # fragments sit further right and must not define rows.
    n, lab, stats, cent = cv2.connectedComponentsWithStats(colored, 8)
    col_x = max(6, int(0.30 * rw))
    comps = []
    for i in range(1, n):
        solid = stats[i, 4] >= 8 and stats[i, 3] >= 3
        dashed = stats[i, 4] >= 5 and stats[i, 2] >= 6  # dashed-line swatches
        if not (solid or dashed):
            continue
        if cent[i][0] > col_x:
            continue
        comps.append((cent[i][1], stats[i, 0], i))
    if not comps:
        return None
    comps.sort()
    # cluster swatch components into rows by y-gap (rows are spaced much
    # further apart than intra-row fragments)
    gap_thr = max(8, min(14, rh // max(len(curves), 1) // 2))
    row_groups = [[comps[0]]]
    for c in comps[1:]:
        if c[0] - row_groups[-1][-1][0] > gap_thr:
            row_groups.append([c])
        else:
            row_groups[-1].append(c)
    # curve mapping: cyclic when a legend is shared by several metric panels
    # (curves % rows == 0), or reference-skip when reference-line curves have
    # no detectable swatch (e.g. dashed equilibrium lines)
    ref_re = re.compile(r'equilibrium|thermodynamic|reference', re.I)
    non_ref = [c for c in curves if not ref_re.search(c.get('name', '') or '')]
    if len(row_groups) == len(curves):
        targets = curves
        stride = len(row_groups)
    elif len(curves) % len(row_groups) == 0:
        targets = curves
        stride = len(row_groups)
    elif len(row_groups) == len(non_ref):
        targets = non_ref
        stride = len(row_groups)
    else:
        return None
    spread = mx - mn
    strong = (spread > 50) & (spread >= 60) & (mx > 100)
    out = {}
    for ri, grp in enumerate(row_groups):
        best_sat, best_dark = None, None
        for cy, sx, i in grp:
            sel = lab == i
            ys, xs = np.where(sel)
            sub = reg[ys, xs]
            n_sat = int(strong[ys, xs].sum())
            n_dark = int((mx[ys, xs] < 80).sum())
            if n_sat >= 5:
                score = n_sat
                if best_sat is None or score > best_sat[0]:
                    best_sat = (score, np.median(sub[strong[ys, xs]], axis=0))
            elif n_dark >= 5 and best_dark is None:
                best_dark = np.median(sub[mx[ys, xs] < 80], axis=0)
        if best_sat is None and best_dark is None:
            return None
        col = best_sat[1] if best_sat is not None else best_dark
        for ci in range(ri, len(targets), stride):
            out[targets[ci].get('name', '')] = [float(v) for v in col]
    return out


def structured_legend_colors(img, frame, blocks, panel, legend_px=None):
    ref_re = re.compile(r'equilibrium|thermodynamic|reference', re.I)
    curves = panel.get('curves', [])
    non_ref = [c for c in curves if not ref_re.search(c.get('name', '') or '')]
    ordered = sorted(enumerate(blocks),
                     key=lambda item: ((item[1]['box'][1] + item[1]['box'][3]) / 2,
                                       (item[1]['box'][0] + item[1]['box'][2]) / 2))
    if len(ordered) <= 1:
        if legend_px is None and ordered:
            block = ordered[0][1]
            legend_px = [frame[0] + block['box'][0], frame[1] + block['box'][1],
                         frame[0] + block['box'][2], frame[1] + block['box'][3]]
        if legend_px is None:
            return None, 'legend_box_unknown', {'mapping': []}
        colors = sample_legend_colors(img, frame, panel, legend_px)
        if colors:
            return colors, 'ok', {'mapping': [
                {'curve': name, 'block': ordered[0][0], 'sampled_bgr': color}
                for name, color in colors.items()]}
        return None, 'swatch_color_unknown', {'mapping': []}
    total_rows = sum(len(block.get('rows', [])) for _, block in ordered)
    if total_rows == len(curves):
        targets = curves
    elif total_rows == len(non_ref):
        targets = non_ref
    else:
        return None, 'row_count_mismatch', {
            'detected_rows': total_rows, 'curves': len(curves),
            'non_reference_curves': len(non_ref), 'mapping': []}
    colors, mapping = {}, []
    offset = 0
    for block_index, block in ordered:
        count = len(block.get('rows', []))
        subset = dict(panel, curves=targets[offset:offset + count])
        legend_px = [frame[0] + block['box'][0], frame[1] + block['box'][1],
                     frame[0] + block['box'][2], frame[1] + block['box'][3]]
        sampled = sample_legend_colors(img, frame, subset, legend_px)
        if not sampled:
            return None, 'swatch_color_unknown', {'mapping': mapping}
        for name, color in sampled.items():
            colors[name] = color
            mapping.append({'curve': name, 'block': block_index,
                            'sampled_bgr': color})
        offset += count
    return colors, 'ok', {'detected_rows': total_rows, 'mapping': mapping}


def localize_legend_vlm_ex(img, frame):
    """Status-aware variant: returns (box_or_None, status) where status is
    'ok' | 'no_legend' (VLM reports none) | 'failed' (parse/validate).
    Never writes the cache (callers persist validated boxes)."""
    if os.environ.get('V16_OFFLINE_REPLAY'):
        return None, 'failed_offline'
    try:
        client = _get_client()
    except Exception:
        return None, 'failed_no_client'
    x0, y0, x1, y1 = [int(v) for v in frame]
    crop = img[y0:y1, x0:x1]
    ok, enc = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b64 = base64.b64encode(enc.tobytes()).decode()
    for _attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=MODEL, temperature=0.0, max_tokens=500,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": LEGEND_V2_PROMPT},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
            txt = resp.choices[0].message.content
            m = re.search(r'\{.*\}', txt, re.S)
            if not m:
                raise ValueError('no json')
            box = json.loads(m.group(0)).get('legend_box')
            if box is None:
                return None, 'no_legend'
            if not (isinstance(box, list) and len(box) == 4):
                raise ValueError('bad legend_box')
            box = [float(v) for v in box]
            if any(v < -0.05 or v > 1.05 for v in box) \
                    or box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02 \
                    or box[2] - box[0] > 0.9 or box[3] - box[1] > 0.9:
                raise ValueError('legend_box out of range')
            return [min(max(v, 0.0), 1.0) for v in box], 'ok'
        except Exception:
            time.sleep(1)
    return None, 'failed'


def localize_legend_vlm(img, frame, pdf=None, page_num=None, panel_index=None):
    """Second, dedicated VLM call to re-localize the legend inside a panel.
    Returns normalized [x0,y0,x1,y1] or None; writes the result into
    _v16/legend_v2_cache.json when identifiers are given. Offline
    (V16_OFFLINE_REPLAY=1) always returns None."""
    box, status = localize_legend_vlm_ex(img, frame)
    if box is not None and pdf is not None:
        cache = _legend_v2_cache()
        cache[_legend_v2_key(pdf, page_num, panel_index)] = {
            'legend_box': box, 'source': 'localize_legend_vlm'}
        json.dump(cache, open(LEGEND_V2_CACHE, 'w', encoding='utf-8'),
                  ensure_ascii=False, indent=1)
    return box


def _resolve_legend_px(img, frame, panel, legend_px, job, log, panel_index):
    """Standard procedure: legend localization is ALWAYS the dedicated
    second-pass VLM call (cache-first), never the first-pass box. Panels
    without curves keep the original box semantics (no localization needed).

    Resolution order for curve panels:
      1. legend_v2 cache hit -> cached box (None for no_legend/watchlist)
      2. online: localize_legend_vlm (validated inside)
      3. offline / unavailable / no legend -> NO mask (safer than a wrong box)
    """
    if not panel.get('curves'):
        return legend_px
    pdf = job.get('pdf')
    page_num = job.get('page_num')
    key = _legend_v2_key(pdf, page_num, panel_index)
    nb = _legend_v2_cache().get(key)
    if nb is not None:
        nb_box = nb.get('legend_box')
        if nb_box is None:
            log['errors'].append(
                f"legend v2 ({nb.get('status', 'no_legend')}): no mask")
            return None
    else:
        nb_box = localize_legend_vlm(img, frame, pdf=pdf,
                                     page_num=page_num, panel_index=panel_index)
        if nb_box is None:
            log['errors'].append('legend v2 unavailable/offline: no mask')
            return None
    fw = frame[2] - frame[0]
    fh = frame[3] - frame[1]
    return [frame[0] + nb_box[0] * fw, frame[1] + nb_box[1] * fh,
            frame[0] + nb_box[2] * fw, frame[1] + nb_box[3] * fh]


def _reference_exclude_mask(img, frame, target, ref_targets, max_dist=70.0):
    """Ink belonging to a reference series (equilibrium / thermodynamic).

    Only built when this curve's colour is close enough to be confused with the
    reference: a red curve can never pick up a black equilibrium line, but a
    black curve can, and that is the failure this guards against.
    """
    t = np.asarray(target, np.float32)
    near = [r for r in ref_targets
            if float(np.linalg.norm(t - np.asarray(r, np.float32))) < max_dist]
    if not near:
        return None
    try:
        from methanation_kg.vision.tracing import anchor_trace as AT
    except Exception:
        return None
    mask = None
    for r in near:
        try:
            m = AT.colour_mask(img, frame, r)
        except Exception:
            continue
        mask = m if mask is None else np.maximum(mask, m)
    return mask


def prune_islands(series, gap=60.0, min_pts=8, min_frac=0.3):
    """Drop short trace fragments that are spatially cut off from the curve.

    A legend swatch or an isolated label produces its own little island of
    "target-colour ink"; merging it with the real curve (p37 "Ce" at 83% for
    175-205 °C) is worse than losing those columns.
    """
    if not series or len(series) < min_pts:
        return series
    s = sorted(series)
    islands, cur = [], [s[0]]
    for prev, nxt in zip(s, s[1:]):
        if nxt[0] - prev[0] > gap:
            islands.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)
    islands.append(cur)
    if len(islands) == 1:
        return series
    main = max(islands, key=lambda isl: isl[-1][0] - isl[0][0])
    span = main[-1][0] - main[0][0]
    keep = [isl for isl in islands
            if isl is main
            or (len(isl) >= min_pts and (isl[-1][0] - isl[0][0]) >= min_frac * span)]
    if len(keep) == len(islands):
        return series
    return [p for isl in keep for p in isl]


def prune_leading_stub(series, flat=1.2, jump=10.0, max_span=60.0):
    """Drop a flat stub at the left end that is followed by a sudden jump.

    This is the legend-swatch signature: the swatch is a short horizontal run of
    ink at the legend's own height, the real curve starts further right, and the
    two are joined by a jump (p37 Ni5Ce reads 62.5% over its first 25 degC).
    A real curve may start flat, but it does not step 10+ points in one sample.
    """
    s = sorted(series)
    if len(s) < 8:
        return series
    for i in range(4, len(s) - 3):
        dt = s[i][0] - s[i - 1][0]
        dv = abs(s[i][1] - s[i - 1][1])
        if dt <= 6.0 and dv <= jump:
            continue
        head = s[:i]
        if head[-1][0] - head[0][0] > max_span:
            return series
        vals = [v for _, v in head]
        if max(vals) - min(vals) > flat:
            continue
        after = [v for _, v in s[i:i + 3]]
        if abs(float(np.median(after)) - float(np.median(vals[-3:]))) < jump:
            continue
        return s[i:]
    return series


def make_ink_probe(img, frame, target, xa, ya):
    """Return probe(t, value) -> is target-colour ink within a small window.

    Used to arbitrate between trace and VLM anchor: the anchor is only trusted
    where its own pixel really carries that curve's colour.
    """
    try:
        from methanation_kg.vision.tracing import anchor_trace as AT
        mask = AT.colour_mask(img, frame, target)
    except Exception:
        return None
    if mask is None or mask.sum() < 30:
        return None
    x0, y0, x1, y1 = [int(v) for v in frame]
    H, W = mask.shape[:2]
    xp = np.array([p for _, p in xa], float)
    xv = np.array([v for v, _ in xa], float)
    yp = np.array([p for _, p in ya], float)
    yv = np.array([v for v, _ in ya], float)
    if xp[0] > xp[-1]:
        xp, xv = xp[::-1], xv[::-1]
    if yp[0] > yp[-1]:
        yp, yv = yp[::-1], yv[::-1]
    rx = 6
    ry = 4

    def probe(t, value):
        cx = int(round(float(np.interp(t, xv, xp)))) - x0
        cy = int(round(float(np.interp(value, yv, yp)))) - y0
        if not (0 <= cx < W and 0 <= cy < H):
            return False
        win = mask[max(0, cy - ry):min(H, cy + ry + 1),
                   max(0, cx - rx):min(W, cx + rx + 1)]
        return bool(win.size) and bool(win.any())

    return probe


def correct_with_anchors(series, anchors, ink_ok=None):
    if not series or not anchors:
        return series, 0, []
    ts = np.array([s[0] for s in series])
    vs = np.array([s[1] for s in series])
    at, offs, skipped = [], [], []
    for t, vv in sorted(anchors.items()):
        i = int(np.argmin(np.abs(ts - t)))
        if abs(ts[i] - t) <= 15:
            off = float(np.clip(vv - vs[i], -CLIP, CLIP))
            # Anchor correction is only for a trace that actually missed the
            # ink.  Small residuals are VLM rounding noise -- moving the path
            # by them just injects error.  A large residual is applied only
            # when the target colour is really present at the anchor's own
            # pixel; otherwise the anchor is the misread (wrong series, or the
            # steep flank read one step late) and must not drag the path.
            # small offsets are a genuine axis-drift correction and are kept;
            # only a large move is verified against the ink, because that is
            # where a misread anchor does its damage
            if ink_ok is not None and abs(off) > 3.0 and not ink_ok(t, vv):
                skipped.append(round(float(t), 1))
                continue
            at.append(t)
            offs.append(off)
    if not at:
        return series, 0, skipped
    d = np.interp(ts, np.array(at), np.array(offs))
    return ([(float(t), float(v + dv)) for t, v, dv in zip(ts, vs, d)],
            len(at), skipped)


def bin_series(series, step=5.0):
    bins = {}
    for t, v in series:
        bins.setdefault(round(t / step) * step, []).append(v)
    return sorted((k, float(np.median(vv))) for k, vv in bins.items())


# ---------------------------------------------------------------- per-page worker
def process_page(job):
    pdf, page_num, paper_id = job['pdf'], job['page_num'], job['paper_id']
    tag = f'p{paper_id}_pg{page_num}'
    ck = os.path.join(CKPT, f'{tag}.json')
    if os.path.exists(ck):
        return json.load(open(ck, encoding='utf-8'))
    log = dict(pdf=pdf, page_num=page_num, paper_id=paper_id, records=[],
               curves=[], calib_quality='ok', errors=[])
    try:
        img = T.render_page(os.path.join(ROOT, '参考文献', pdf), page_num, DPI)
    except Exception as e:
        log['calib_quality'] = 'fallback'
        log['errors'].append(f'render: {type(e).__name__}: {e}')
    else:
        try:
            frames = detect_frames(img)
            smap = vlm_semantic_map(img)
            log['vlm_panels'] = len(smap.get('panels', []))
            log['vlm_raw'] = smap  # full VLM response for traceability
            panels = [p for p in smap.get('panels', [])
                      if p.get('curves') and p.get('x_ticks')]
            if not panels or not frames:
                log['calib_quality'] = 'fallback'
                log['errors'].append(f'panels={len(panels)} frames={len(frames)}')
            else:
                # match VLM panels to frames in reading order
                n = min(len(panels), len(frames))
                if len(panels) > len(frames):
                    log['errors'].append(f'panel/frame mismatch {len(panels)}>{len(frames)}')
                for pi in range(n):
                    panel, frame = panels[pi], frames[pi]
                    try:
                        panel_records(img, panel, frame, job, log,
                                      all_frames=frames, panel_index=pi)
                    except Exception as e:
                        log['errors'].append(f'panel {pi}: {type(e).__name__}: {e}')
                if not log['records']:
                    log['calib_quality'] = 'fallback'
        except Exception as e:
            log['calib_quality'] = 'fallback'
            log['errors'].append(f'vlm: {type(e).__name__}: {e}')
    json.dump(log, open(ck, 'w', encoding='utf-8'), ensure_ascii=False)
    return log


def _frame_color_evidence(img, frame, target_bgr):
    x0, y0, x1, y1 = [int(v) for v in frame]
    reg = img[y0:y1, x0:x1].astype(np.float32)
    d = np.sqrt(((reg - np.array(target_bgr, np.float32)) ** 2).sum(axis=2))
    return int((d < 80).sum())


def _mask_columns(img, frame, target):
    x0, y0, x1, y1 = [int(v) for v in frame]
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return 0
    crop = img[y0:y1, x0:x1]
    dist = np.sqrt(((crop.astype(np.float32)
                     - np.array(target, dtype=np.float32)) ** 2).sum(axis=2))
    return int((dist < 70).any(axis=0).sum())


_HUE_WORDS = [('blue', 110), ('navy', 110), ('steel', 110), ('slate', 110),
              ('royal', 110), ('green', 60), ('lime', 60), ('red', 0),
              ('crimson', 0), ('scarlet', 0), ('pink', 165), ('magenta', 165),
              ('orange', 15), ('purple', 140), ('violet', 140)]


def _hue_target(desc):
    d = str(desc or '').lower()
    for word, hue in _HUE_WORDS:
        if word in d:
            return hue
    return None


def _dominant_unused_color(img, frame, used, desc='', k=8):
    x0, y0, x1, y1 = [int(v) for v in frame]
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = img[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pix = crop.reshape(-1, 3)
    hp = hsv.reshape(-1, 3)
    m = (hp[:, 1] > 60) & (hp[:, 2] > 50)
    if int(m.sum()) < 50:
        return None
    pts = pix[m][::max(1, int(m.sum()) // 5000)]
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=min(k, len(pts)), n_init=3,
                random_state=0).fit(pts)
    counts = np.bincount(km.labels_)
    hue_want = _hue_target(desc)
    cand = []
    for idx in counts.argsort()[::-1]:
        c = np.array(km.cluster_centers_[idx], dtype=np.float32)
        if any(np.linalg.norm(c - np.array(u, dtype=np.float32)) < 60
               for u in used):
            continue
        if counts[idx] < 0.01 * len(pts):
            continue
        hue = float(cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0, 0, 0])
        cand.append((c, hue, int(counts[idx])))
    if not cand:
        return None
    if hue_want is not None:
        def dh(h):
            d = abs(h - hue_want)
            return min(d, 180 - d)
        cand.sort(key=lambda x: (dh(x[1]), -x[2]))
        if dh(cand[0][1]) <= 35:
            return [float(v) for v in cand[0][0]]
    return [float(v) for v in cand[0][0]]


def panel_records(img, panel, frame, job, log, all_frames=None, abl=None,
                  panel_index=None, reference_frame=None, reference_frames=None):
    # abl: optional ablation config (offline replay). Keys:
    #   force_frame_edge, no_snap_ticks, no_anchor, no_color_refine,
    #   no_bridge, no_path_track, no_dark_component, no_legend_mask,
    #   co_selectivity_fix (legacy diagnostic: exclude CO-selectivity curves
    #   entirely; since the default fix they are rerouted to
    #   co_selectivity_percent instead of being mislabeled as ch4),
    abl = abl or {}
    h, w = img.shape[:2]
    legend_frame = reference_frame or frame
    # NOTE: a colour-evidence "re-seat" (move the panel to whichever frame
    # contains more of its first curve's colour) was removed. On the 92-paper
    # corpus it fired on 12 pages: it rescued ~118 records on 3 pages but cost
    # 198 on p71, where panels a/b were both moved onto an unrelated time-series
    # sub-figure and re-traced as temperature curves. Its colour test also
    # cannot tell a real panel from a plot of another variable on the same page.
    page_co_hint = None
    if abl.get('co_axis_fix'):
        try:
            import fitz as _fitz
            _doc = _fitz.open(os.path.join(ROOT, '参考文献', job['pdf']))
            _txt = _doc[job['page_num'] - 1].get_text('text').lower()
            _doc.close()
            page_co_hint = bool(re.search(r'co\s*selectiv', _txt))
        except Exception:
            page_co_hint = False
    x_unit = (panel.get('x_unit') or 'C').upper()
    x_off = -273.15 if x_unit.startswith('K') else 0.0
    x_ticks = panel.get('x_ticks') or []
    if len(x_ticks) < 2:
        raise ValueError('no x_ticks')
    # x-axis sanity (default behavior, NOT an ablation switch): after
    # converting tick labels to Celsius, the axis must be strictly increasing
    # within [-60, 950] degC with span >= 30. Rejects GHSV / other non-
    # temperature x-axes being digitized as temperature (audit finding:
    # _audit/annotated/p47_pg10.png, Fig.10 GHSV panels -> T=-140 etc.)
    try:
        xt = [float(v) + x_off for v in x_ticks]
    except (TypeError, ValueError):
        xt = []
    if (len(xt) != len(x_ticks)
            or any(b <= a for a, b in zip(xt, xt[1:]))
            or xt[0] < -60 or xt[-1] > 950 or (xt[-1] - xt[0]) < 30):
        raise ValueError(f'x-axis sanity failed: ticks={x_ticks}')
    # secondary guard: traced points may not extrapolate beyond the declared
    # axis range (+/-25C). Catches VLM-hallucinated temperature ticks on
    # non-temperature panels (p47_pg10 GHSV panels read as 200-450 C), which
    # pass the tick-value sanity above but produce absurd temperatures.
    x_lo, x_hi = xt[0] - 25.0, xt[-1] + 25.0
    inner_box = None
    v10 = bool(abl.get('v10_axes'))
    if v10:
        try:
            from methanation_kg.vision.calibration.tick_axes import inner_plot_box, calibrate_v10
            _gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            inner_box, _ib_diag = inner_plot_box(_gray, frame)
            log.setdefault('axis_v10', {}).setdefault('inner', []).append(_ib_diag)
        except Exception as _e:
            log['errors'].append(f'v10 inner box: {type(_e).__name__}: {_e}')
    trace_frame = (inner_box if (v10 and inner_box
                                 and abl.get('v10_inner_trace', True)) else frame)
    v10_fail = []
    if v10:
        xa, qa, _xdiag = calibrate_v10(
            img, frame, inner_box, x_ticks, 'x',
            allow_lattice=abl.get('v10_lattice', True),
            pdf_path=os.path.join(ROOT, '参考文献', job['pdf']),
            page_num=job['page_num'], use_digits=abl.get('v10_digits', False))
        if xa is None:
            v10_fail.append('x')
        if xa is None:
            xa, qa = calibrate_panel(img, inner_box or frame, x_ticks, 'x',
                                     force_frame_edge=abl.get('force_frame_edge', False))
        log.setdefault('axis_v10', {}).setdefault('x', []).append(_xdiag)
        if qa == 'digits_ok':
            _vals = (_xdiag.get('digits') or {}).get('edge')
            if _vals and len(_vals) >= 2:
                _xv = [float(v) + x_off for v in _vals]
                if _xv[1] > _xv[0] and (_xv[1] - _xv[0]) >= 30:
                    x_lo, x_hi = _xv[0] - 25.0, _xv[1] + 25.0
                    log.setdefault('axis_v10', {}).setdefault(
                        'x_digits_used', []).append(_vals)
    else:
        xa, qa = calibrate_panel(img, frame, x_ticks, 'x',
                                 force_frame_edge=abl.get('force_frame_edge', False))
    calib_q = qa
    axis_cal = {}
    for side, ydef in (('left', panel.get('y_left')), ('right', panel.get('y_right'))):
        if not ydef or not ydef.get('ticks') or len(ydef['ticks']) < 2:
            continue
        if v10:
            ya, qy, _ydiag = calibrate_v10(
                img, frame, inner_box, ydef['ticks'], 'y',
                allow_lattice=abl.get('v10_lattice', True),
                pdf_path=os.path.join(ROOT, '参考文献', job['pdf']),
                page_num=job['page_num'], use_digits=abl.get('v10_digits', False))
            if ya is None:
                v10_fail.append(side)
            if ya is None:
                ya, qy = calibrate_panel(img, inner_box or frame, ydef['ticks'], 'y',
                                         force_frame_edge=abl.get('force_frame_edge', False))
            log.setdefault('axis_v10', {}).setdefault(side, []).append(_ydiag)
        else:
            ya, qy = calibrate_panel(img, frame, ydef['ticks'], 'y',
                                     force_frame_edge=abl.get('force_frame_edge', False))
        metric = ydef.get('metric', 'other')
        ytick_vals = sorted(float(v) for v in ydef['ticks'])
        # unit normalize: fraction-scaled percent axes (0-1) -> percent
        _perf = (metric in ('co2_conversion', 'ch4_selectivity')
                 or any(_dtype_metric(c.get('data_type')) in
                        ('co2_conversion', 'ch4_selectivity')
                        for c in (panel.get('curves') or [])))
        unit_scale = 100.0 if (_perf and ytick_vals[-1] <= 1.05) else 1.0
        if qy == 'digits_ok':
            _dv = (_ydiag.get('digits') or {}).get('edge')
            if _dv:
                unit_scale = (100.0 if (_perf and max(_dv) <= 1.05) else 1.0)
                log.setdefault('axis_v10', {}).setdefault(
                    'y_digits_used', []).append(_dv)
        axis_cal[side] = (ya, metric, unit_scale)
        if qy != 'ok' and not (v10 and qy in ('label_ok', 'lattice_ok', 'digits_ok')):
            calib_q = qy
    if v10 and abl.get('v10_conservative') and v10_fail:
        # revert the whole panel to the v6 path (outer frame + tick matching)
        trace_frame = frame
        xa, qa = calibrate_panel(img, frame, x_ticks, 'x',
                                 force_frame_edge=abl.get('force_frame_edge', False))
        calib_q = qa
        axis_cal = {}
        for side, ydef in (('left', panel.get('y_left')), ('right', panel.get('y_right'))):
            if not ydef or not ydef.get('ticks') or len(ydef['ticks']) < 2:
                continue
            ya, qy = calibrate_panel(img, frame, ydef['ticks'], 'y',
                                     force_frame_edge=abl.get('force_frame_edge', False))
            metric = ydef.get('metric', 'other')
            ytick_vals = sorted(float(v) for v in ydef['ticks'])
            _perf = (metric in ('co2_conversion', 'ch4_selectivity')
                     or any(_dtype_metric(c.get('data_type')) in
                            ('co2_conversion', 'ch4_selectivity')
                            for c in (panel.get('curves') or [])))
            unit_scale = 100.0 if (_perf and ytick_vals[-1] <= 1.05) else 1.0
            axis_cal[side] = (ya, metric, unit_scale)
            if qy != 'ok':
                calib_q = qy
        log.setdefault('axis_v10', {}).setdefault('conservative_fallback', []).append(
            sorted(set(v10_fail)))
    if v10 and abl.get('v10_strict') and v10_fail:
        raise ValueError(f'v10 calibration rejected: {sorted(set(v10_fail))}')
    select_mode = bool(v10 and abl.get('v10_select'))
    base_axis_cal = None
    base_xa = None
    if select_mode:
        base_xa, _bqa = calibrate_panel(img, frame, x_ticks, 'x',
                                        force_frame_edge=abl.get('force_frame_edge', False))
        base_axis_cal = {}
        for side, ydef in (('left', panel.get('y_left')), ('right', panel.get('y_right'))):
            if not ydef or not ydef.get('ticks') or len(ydef['ticks']) < 2:
                continue
            bya, _bqy = calibrate_panel(img, frame, ydef['ticks'], 'y',
                                        force_frame_edge=abl.get('force_frame_edge', False))
            bmetric = ydef.get('metric', 'other')
            byt = sorted(float(v) for v in ydef['ticks'])
            bscale = 100.0 if (bmetric in ('co2_conversion', 'ch4_selectivity')
                               and byt[-1] <= 1.05) else 1.0
            base_axis_cal[side] = (bya, bmetric, bscale)
    _sa = abl.get('axis_anchors') or {}
    if _sa:
        if _sa.get('x') and len(_sa['x']) >= 2:
            xa = [[float(p[0]), float(p[1])] for p in _sa['x']]
            calib_q = 'solver'
        for _side in ('left', 'right'):
            if _sa.get(_side) and len(_sa[_side]) >= 2 and _side in axis_cal:
                _ya, _m, _u = axis_cal[_side]
                axis_cal[_side] = (
                    [[float(p[0]), float(p[1])] for p in _sa[_side]], _m, _u)
        log.setdefault('axis_anchors_used', []).append(panel.get('label'))

    # legend box: VLM panel-relative fractions -> absolute pixels
    legend_px = None
    lb = panel.get('legend_box')
    if lb and len(lb) == 4 and all(v is not None for v in lb):
        try:
            fx0, fy0, fx1, fy1 = [float(v) for v in lb]
            legend_px = [legend_frame[0] + fx0 * (legend_frame[2] - legend_frame[0]),
                         legend_frame[1] + fy0 * (legend_frame[3] - legend_frame[1]),
                         legend_frame[0] + fx1 * (legend_frame[2] - legend_frame[0]),
                         legend_frame[1] + fy1 * (legend_frame[3] - legend_frame[1])]
        except (TypeError, ValueError):
            legend_px = None
    # legend re-localization: validate the VLM-reported box (swatch rows +
    # text); if implausible, use the cached / second-pass VLM box instead
    if legend_px is not None and not abl.get('no_legend_mask'):
        legend_px = _resolve_legend_px(img, legend_frame, panel, legend_px, job, log,
                                       panel_index)
    legend_boxes_px = None
    legend_mask_boxes_px = None
    legend_ink_boxes_px = None
    pre_ink = panel.get('legend_ink_boxes')
    if pre_ink and not abl.get('no_legend_mask'):
        legend_ink_boxes_px = [[float(v) for v in b] for b in pre_ink]
    if abl.get('structured_legend') and not abl.get('no_legend_mask'):
        from methanation_kg.vision.legend.structured import detect_legend_blocks
        x0, y0, x1, y1 = map(int, frame)
        crop = img[y0:y1, x0:x1]
        blocks, diagnostics = detect_legend_blocks(crop)
        legend_boxes_px = [[x0 + b['box'][0], y0 + b['box'][1],
                            x0 + b['box'][2], y0 + b['box'][3]] for b in blocks]
        legend_px = legend_boxes_px[0] if len(legend_boxes_px) == 1 else None
        legend_mask_boxes_px = [[x0 + v[0], y0 + v[1], x0 + v[2], y0 + v[3]]
                                for b in blocks for v in b.get('mask_boxes', [])]
        legend_ink_boxes_px = [[x0 + v[0], y0 + v[1], x0 + v[2], y0 + v[3]]
                               for b in blocks for v in b.get('ink_boxes', [])]
        if not legend_boxes_px and diagnostics.get('direct_labels'):
            legend_boxes_px = [[x0 + b['box'][0], y0 + b['box'][1],
                                x0 + b['box'][2], y0 + b['box'][3]]
                               for b in diagnostics['direct_labels']]
            legend_mask_boxes_px = legend_boxes_px
            log['structured_direct_labels'] = legend_boxes_px
        log['structured_legend_boxes'] = legend_boxes_px
        log['structured_legend_diagnostics'] = diagnostics
        structured_colors, color_status, color_details = structured_legend_colors(
            img, frame, blocks, panel, legend_px)
        log['structured_color_status'] = color_status
        log['structured_color_details'] = color_details
        if color_status != 'ok':
            log['errors'].append(f'structured_color_unknown: {color_status}')
    # trace target colors: sample swatch colors directly from the legend
    # (priority over the VLM's natural-language color descriptions)
    legend_colors = None
    if legend_px is not None and not abl.get('no_legend_mask'):
        legend_colors = sample_legend_colors(img, frame, panel, legend_px)
        if legend_colors:
            log['errors'].append(
                f'legend colors sampled: {len(legend_colors)} swatches')
        if legend_colors and abl.get('structured_legend'):
            curves = panel.get('curves', [])
            collapsed = False
            for i, a in enumerate(curves):
                for b in curves[i + 1:]:
                    na, nb = a.get('name', ''), b.get('name', '')
                    if na not in legend_colors or nb not in legend_colors:
                        continue
                    ca = V6.color_description_to_bgr(a.get('color', ''),
                                                     a.get('color_category'))
                    cb = V6.color_description_to_bgr(b.get('color', ''),
                                                     b.get('color_category'))
                    if (np.linalg.norm(np.asarray(ca) - np.asarray(cb)) > 50
                            and np.linalg.norm(np.asarray(legend_colors[na])
                                               - np.asarray(legend_colors[nb])) < 15):
                        collapsed = True
            if collapsed:
                legend_colors = None
                log['errors'].append(
                    'structured color sampling collapsed; using VLM colors')
    if abl.get('structured_legend'):
        legend_colors = structured_colors if color_status == 'ok' else None
    cfg = T.TraceConfig(dpi=DPI, colorspace='rgb', mask_legend=True,
                        component_legend=True,
                        return_pixels=bool(abl.get('debug_pixels')))
    if abl:
        cfg.bridge = not abl.get('no_bridge', False)
        cfg.snap_ticks = not abl.get('no_snap_ticks', False)
        cfg.path_track = not abl.get('no_path_track', False)
        cfg.dark_component = not abl.get('no_dark_component', False)
        cfg.component_legend = abl.get('component_legend_mask', True)
        cfg.path_all = abl.get('path_track_all', False)
        cfg.hampel = abl.get('hampel', False)
        cfg.long_run = abl.get('long_run', False)
        cfg.role_filter = abl.get('role_filter', False)
        cfg.bar_strip = abl.get('bar_strip', False)
        cfg.frame_edge_only = abl.get('frame_edge_only', False)
        cfg.frame_guard = abl.get('frame_guard', False)
        cfg.split_runs = abl.get('split_runs', False)
        cfg.step_guard = abl.get('step_guard', False)
        cfg.guide = abl.get('guide', False)
    color_keys = {}
    for c in panel.get('curves', []):
        try:
            bgr = V6.color_description_to_bgr(c.get('color', ''), c.get('color_category'))
            k = tuple(int(v // 30) for v in bgr)
        except Exception:
            continue
        color_keys.setdefault(k, []).append(c.get('name', ''))
    identity_ambiguous = any(len(v) > 1 for v in color_keys.values())
    identity_group = None
    orange_reference = any(
        re.search(r'equilibrium|thermodynamic|reference', c.get('name', ''), re.I)
        and (c.get('color_category') == 'orange'
             or 'orange' in c.get('color', '').lower())
        for c in panel.get('curves', []))
    _curve_seq = [c for c in panel.get('curves', [])
                  if not re.search(r'equilibrium|thermodynamic|reference',
                                   c.get('name', ''), re.I)]
    ref_targets = []
    for c in panel.get('curves', []):
        if re.search(r'equilibrium|thermodynamic|reference',
                     c.get('name', ''), re.I):
            try:
                ref_targets.append(np.array(
                    V6.color_description_to_bgr(c.get('color', ''),
                                                c.get('color_category')),
                    dtype=np.float32))
            except Exception:
                pass
    for _ci, curve in enumerate(panel.get('curves', [])):
        name = curve.get('name', '')
        if re.search(r'equilibrium|thermodynamic|reference', name, re.I):
            continue  # reference lines are not catalyst records
        if abl.get('structured_legend') and color_status != 'ok':
            log['errors'].append(f'trace {name}: structured_color_unknown')
            continue
        if abl.get('co_selectivity_fix') and \
                re.search(r'\bCO\b.*selectiv', name) and \
                not re.search(r'CH4|CH₄', name, re.I):
            # diagnostic: CO-selectivity curves are NOT CH4 metrics; the
            # original pipeline has no CH4/CO disambiguation and would
            # wrongly ingest them as ch4_selectivity
            log.setdefault('excluded_curves', []).append(
                dict(name=name, reason='co_selectivity_not_ch4',
                     panel=panel.get('label')))
            continue
        side = curve.get('axis', 'left')
        if side not in axis_cal:
            side = 'left' if 'left' in axis_cal else next(iter(axis_cal), None)
        if side is None:
            continue
        ya, metric, unit_scale = axis_cal[side]
        dt_m = _dtype_metric(curve.get('data_type'))
        # a generic axis label (Value / Activity / Percentage) carries mixed
        # curves: use each curve's own VLM data_type instead of the panel vote
        if dt_m and dt_m != metric:
            _axis_def = panel.get('y_right' if side == 'right' else 'y_left') or {}
            _lbl = str(_axis_def.get('label') or '').lower()
            # generic label, or a combined label such as
            # "CO2 Conversion / CH4 Selectivity": the axis alone cannot decide
            _n_kw = sum(1 for k in ('conversion', 'selectivity', 'yield')
                        if k in _lbl)
            if _n_kw != 1:
                metric = dt_m
        if metric == 'other':
            # axis often labelled generically ("Selectivity", "Catalytic
            # Activity"): the per-curve data_type from the VLM is the most
            # reliable hint, the curve name is the fallback
            ln = name.lower()
            if dt_m:
                metric = dt_m
            elif re.search(r'\bCO\b', name) and 'yield' in ln and \
                    not re.search(r'CH4|CH₄', name, re.I):
                metric = 'co_yield'      # not a KG field; excluded below
            elif re.search(r'\bCO\b', name) and 'selectiv' in ln and \
                    not re.search(r'CH4|CH₄', name, re.I):
                # CO-selectivity curves are NOT CH4 metrics
                metric = 'co_selectivity'
            elif 'conversion' in ln:
                metric = 'co2_conversion'
            elif 'selectivity' in ln:
                metric = 'ch4_selectivity'
            elif 'yield' in ln:
                metric = 'ch4_yield'
        elif dt_m == 'co_selectivity' and metric == 'ch4_selectivity':
            # same generic "Selectivity" axis, but this trace is CO: never
            # ingest it as CH4 selectivity
            metric = 'co_selectivity'
        if metric not in ('co2_conversion', 'ch4_selectivity',
                          'co_selectivity', 'co_yield', 'ch4_yield'):
            continue
        canon = V6.color_description_to_bgr(curve.get('color', ''),
                                            curve.get('color_category'))
        if legend_colors and name in legend_colors:
            sc = legend_colors[name]
            # gray guard: for near-gray samples (all-black legends), keep the
            # darker of sampled vs canonical — hazy mid-grays lose curve cores
            if max(sc) - min(sc) < 40 and max(canon) - min(canon) < 40:
                canon = [min(a, b) for a, b in zip(sc, canon)]
            else:
                canon = sc
            log.setdefault('color_from_legend', []).append(name)
        else:
            log.setdefault('color_from_vlm_fallback', []).append(name)
        anchors = {}
        if not abl.get('no_anchor') and qa != 'digits_ok':
            for a in curve.get('anchors', []):
                try:
                    t = float(a['t']) + x_off
                    v = float(a['v'])
                    # VLM anchors are in percent; a fraction axis needs the
                    # series scaled, not the anchors.  Only rescale an anchor
                    # that is itself written as a fraction.
                    if unit_scale == 100.0 and abs(v) <= 1.5:
                        v *= 100.0
                    anchors[t] = v
                except (KeyError, TypeError, ValueError):
                    pass
        target = ([float(v) for v in canon] if abl.get('no_color_refine')
                  else refine_color(img, trace_frame, canon,
                                    legacy=not abl.get('refine_core')))
        if (metric == 'ch4_selectivity'
                and max(canon) < 80 and max(canon) - min(canon) < 30
                and curve.get('anchors')):
            target = _sample_dark_curve_color(
                img, xa, ya,
                [(float(a['t']) + x_off, float(a['v']))
                 for a in curve.get('anchors', [])
                 if a.get('t') is not None and a.get('v') is not None],
                target)
        # tracer expects anchors page-relative, box in pixels at ref_dpi
        xa_rel = [[v, p / w] for v, p in xa]
        ya_rel = [[v, p / h] for v, p in ya]
        # NOTE: subtracting reference ink also removes the curve itself when
        # both are the same colour (p37 Ni5Ce is black like its equilibrium
        # line, and the trace loses every column), so this stays off unless the
        # ablation explicitly asks for it.
        exclude_mask = (_reference_exclude_mask(img, trace_frame, target,
                                                ref_targets)
                        if (ref_targets and abl.get('ref_exclude')) else None)
        marker_shape = str(curve.get('marker_shape') or '').lower()
        trace_mode = ('bar' if panel.get('chart_type') == 'bar'
                      or marker_shape == 'bar' else 'line')
        cfg.bar_strip = trace_mode == 'bar'
        calib = dict(ref_dpi=DPI, box=[float(v) for v in trace_frame],
                     x_axis=xa_rel, y_axis=ya_rel,
                     target_bgr=target,
                     exclude_mask=exclude_mask,
                     legend_box_px=None if (abl.get('no_legend_mask') or abl.get('mask_ink_off')) else legend_px,
                     legend_boxes_px=(None if (abl.get('no_legend_mask') or abl.get('mask_ink_off'))
                                      else legend_boxes_px),
                     legend_mask_boxes_px=(None if (abl.get('no_legend_mask') or abl.get('mask_ink_off'))
                                           else legend_mask_boxes_px),
                     legend_ink_boxes_px=(None if (abl.get('no_legend_mask') or abl.get('mask_ink_off'))
                                          else legend_ink_boxes_px),
                     trace_mode=trace_mode,
                     x_offset=x_off,
                     guide_anchors=[(float(a['t']) + x_off, float(a['v']))
                                    for a in curve.get('anchors', [])
                                    if a.get('t') is not None and a.get('v') is not None])
        # hollow markers (S_CO "red outline white fill"): the ring's top and
        # bottom arcs are two separate runs, and averaging all ink in the
        # column lands between them -- centre the ring instead
        cfg.ring_center = bool(
            abl.get('ring_center')
            or re.search(r'outline|white fill|open marker|hollow',
                         str(curve.get('color') or ''), re.I))
        cfg.dist_thr = (60.0 if orange_reference
                        and curve.get('color_category') == 'red' else None)
        if abl.get('guide'):
            cfg.guide = (metric == 'ch4_selectivity')
        res = _trace_on_image(img, calib, cfg)
        if (trace_mode != 'bar' and abl.get('multiclass_trace', True)
                and anchors and len(anchors) >= 3):
            _mi = [i for i, cc in enumerate(_curve_seq)
                   if cc.get('name') == name and cc.get('color') == curve.get('color')]
            if _mi:
                _ms = _multiclass_series(img, trace_frame, panel, _mi[0], xa, ya, anchors)
                if _ms:
                    _r_m = _raw_anchor_residual(_ms, anchors)
                    _r_c = _raw_anchor_residual(res.get('series') or [], anchors)
                    if _r_m is not None and (_r_c is None or _r_m < _r_c - 1.0):
                        res = {'series': _ms, 'error': None,
                               'info': dict(method='multiclass')}
                        log.setdefault('multiclass_trace', []).append(
                            dict(name=name, r_new=round(_r_m, 1),
                                 r_std=None if _r_c is None else round(_r_c, 1)))
        if (trace_mode != 'bar' and abl.get('anchor_trace', True)
                and anchors and len(anchors) >= 3):
            _as = _anchor_series(img, trace_frame, target, xa, ya, anchors)
            if _as:
                _r_a = _raw_anchor_residual(_as, anchors)
                _r_s = _raw_anchor_residual(res.get('series') or [], anchors)
                if _r_a is not None and (_r_s is None or _r_a < _r_s - 1.0):
                    res = {'series': _as, 'error': None,
                           'info': dict(method='anchor_dp')}
                    log.setdefault('anchor_trace', []).append(
                        dict(name=name, r_anchor=round(_r_a, 1),
                             r_std=None if _r_s is None else round(_r_s, 1)))
        if trace_mode != 'bar' and abl.get('dp_select') and anchors and res.get('series'):
            cfg_dp = copy.copy(cfg)
            cfg_dp.dp_track = True
            res_dp = _trace_on_image(img, calib, cfg_dp)
            if res_dp.get('series'):
                r0 = _raw_anchor_residual(
                    [(t, v * unit_scale) for t, v in res['series']], anchors)
                r1 = _raw_anchor_residual(
                    [(t, v * unit_scale) for t, v in res_dp['series']], anchors)
                if r0 is not None and r1 is not None and r1 < r0 - 0.5:
                    res = res_dp
                    log.setdefault('dp_selected', []).append(name)
        q_used = calib_q
        if (trace_mode != 'bar' and select_mode and base_axis_cal
                and side in base_axis_cal and anchors):
            bya, _bm, _bs = base_axis_cal[side]
            calib_b = dict(calib,
                           box=[float(v) for v in frame],
                           x_axis=[[v, p / w] for v, p in base_xa],
                           y_axis=[[v, p / h] for v, p in bya])
            res_b = _trace_on_image(img, calib_b, cfg)
            if res_b.get('series'):
                r_v = _raw_anchor_residual(
                    [(t, v * unit_scale) for t, v in res.get('series', [])], anchors)
                r_b = _raw_anchor_residual(
                    [(t, v * unit_scale) for t, v in res_b['series']], anchors)
                _margin = float(abl.get('v10_select_margin', 0.5))
                if abl.get('v10_physics'):
                    def _bad(ser):
                        vals = [v for _, v in ser]
                        if not vals:
                            return 1.0
                        return sum(1 for v in vals if v > 100.0 or v < 0.0) / len(vals)
                    _lam = float(abl.get('v10_physics_lambda', 2.0))
                    r_v = r_v + _lam * _bad(
                        [(t, v * unit_scale) for t, v in res.get('series', [])])
                    r_b = r_b + _lam * _bad(
                        [(t, v * unit_scale) for t, v in res_b['series']])
                if r_v is not None and r_b is not None and r_b < r_v - _margin:
                    res = res_b
                    q_used = 'degraded_no_ticks'
                    log.setdefault('v10_select_base', []).append(name)
        if res.get('error') or not res.get('series'):
            log['errors'].append(f"trace {curve.get('name')}: {res.get('error')}")
            continue
        if abl.get('debug_pixels'):
            log.setdefault('debug_curves', []).append(dict(
                name=name, metric=metric, color=curve.get('color', ''),
                pixels=res.get('info', {}).get('pixels', []),
                series=res['series']))
        series = res['series']
        if unit_scale != 1.0:
            series = [(t, v * unit_scale) for t, v in series]
        if trace_mode == 'line' and series:
            temps = [t for t, _ in series]
            if max(temps) - min(temps) > 600.0:
                log['errors'].append(
                    f"trace {name}: temperature_span {max(temps) - min(temps):.0f}")
                continue
        if trace_mode == 'bar' and len(xt) >= 2:
            diffs = [b - a for a, b in zip(xt, xt[1:]) if b > a]
            tol = 0.35 * min(diffs) if diffs else 5.0
            candidates = defaultdict(list)
            for t, v in series:
                tick = min(xt, key=lambda x: abs(x - t))
                if abs(t - tick) <= tol:
                    candidates[tick].append((t, v))
            snapped = []
            for tick, candidates_at_tick in candidates.items():
                if tick in anchors:
                    target_value = anchors[tick]
                    chosen = min(candidates_at_tick, key=lambda p: (
                        abs(p[1] - target_value), abs(p[0] - tick)))
                else:
                    chosen = min(candidates_at_tick, key=lambda p: abs(p[0] - tick))
                snapped.append((float(tick), float(chosen[1])))
            log.setdefault('bar_tick_snap', []).append(dict(
                name=name, before=len(series), after=len(snapped)))
            series = snapped
        # extend a trace that stops just short of the declared axis end, using
        # the VLM anchor recorded at that end (no blind extrapolation)
        if trace_mode != 'bar' and series and anchors and len(xt) >= 2:
            xlo, xhi = float(xt[0]), float(xt[-1])
            ts = [t for t, _ in series]
            lo, hi = min(ts), max(ts)
            if 0 < hi - lo:
                if 0 < xhi - hi <= 15:
                    cand = [t for t in anchors if abs(t - xhi) <= 10]
                    if cand:
                        a = min(cand, key=lambda t: abs(t - xhi))
                        series.append((xhi, float(anchors[a])))
                        log.setdefault('axis_extend', []).append(
                            dict(name=name, side='high', at=xhi))
                if 0 < lo - xlo <= 15:
                    cand = [t for t in anchors if abs(t - xlo) <= 10]
                    if cand:
                        a = min(cand, key=lambda t: abs(t - xlo))
                        series.insert(0, (xlo, float(anchors[a])))
                        log.setdefault('axis_extend', []).append(
                            dict(name=name, side='low', at=xlo))
        if series and abl.get('island_prune'):
            _n0 = len(series)
            series = prune_islands(series)
            series = prune_leading_stub(series)
            if len(series) < _n0:
                log.setdefault('island_prune', []).append(
                    dict(name=name, dropped=_n0 - len(series)))
        # a trace that covers only a sliver of the x range is an axis/text
        # fragment, not a curve: skip it instead of emitting bogus points
        if series and xa and len(xa) >= 2 and not abl.get('no_span_guard'):
            xs = [t for t, _ in series]
            lo = min(v for v, _ in xa)
            hi = max(v for v, _ in xa)
            if (hi > lo and (max(xs) - min(xs)) < 0.30 * (hi - lo)
                    and not (trace_mode == 'bar' and len(anchors) >= 3)):
                log['errors'].append(
                    f"trace {name}: too_short_span "
                    f"({max(xs) - min(xs):.0f}/{hi - lo:.0f})")
                continue
        _raw_res = _raw_anchor_residual(series, anchors)
        # fractional-vs-percent axis mismatch: if the residual is huge, try
        # the two common unit factors before rejecting the curve
        if _raw_res is not None and _raw_res > 20.0 and len(anchors) >= 4:
            try:
                log.setdefault('residual_debug', []).append(dict(
                    name=name, n=len(series),
                    xmin=round(min(t for t, _ in series), 1),
                    xmax=round(max(t for t, _ in series), 1),
                    ymin=round(min(v for _, v in series), 2),
                    ymax=round(max(v for _, v in series), 2),
                    anchors_n=len(anchors)))
            except Exception:
                pass
            for _sc in (100.0, 0.01):
                _cand = [(t, v * _sc) for t, v in series]
                _r2 = _raw_anchor_residual(_cand, anchors)
                if _r2 is not None and _r2 < _raw_res and _r2 <= 20.0:
                    series = _cand
                    _raw_res = _r2
                    log.setdefault('unit_rescale', []).append(
                        dict(name=name, scale=_sc, residual=round(_r2, 1)))
                    break
        if (trace_mode != 'bar' and _raw_res is not None
                and _raw_res > 20.0 and len(anchors) >= 4
                and not abl.get('no_anchor_reject')):
            log['errors'].append(
                f"trace {name}: anchor_residual {_raw_res:.1f}")
            continue
        corr, n_anchor, _askip = correct_with_anchors(
            series, anchors,
            ink_ok=(make_ink_probe(img, trace_frame, target, xa, ya)
                    if (anchors and abl.get('anchor_ink_gate')) else None))
        if _askip:
            log.setdefault('anchor_ink_skip', []).append(
                dict(name=name, temps=_askip))
        if metric == 'ch4_selectivity' and page_co_hint:
            vals = [v for _, v in corr]
            if vals and float(np.median(vals)) < 50.0:
                metric = 'co_selectivity'
                log.setdefault('co_axis_relabel', []).append(
                    dict(name=name, median=round(float(np.median(vals)), 1)))
        if metric in ('ch4_selectivity', 'co_selectivity', 'co_yield', 'ch4_yield'):
            corr = [(t, min(100.0, max(0.0, v))) for t, v in corr]
        field = {'co2_conversion': 'co2_conversion_percent',
                 'ch4_selectivity': 'ch4_selectivity_percent',
                 'co_selectivity': 'co_selectivity_percent',
                 'co_yield': 'co_yield_percent',
                 'ch4_yield': 'ch4_yield_percent'}[metric]
        cat_name = name
        if re.search(r'conversion|selectivity|yield', name, re.I):
            # metric-labelled curve (bar charts): use panel subject if given
            cat_name = panel.get('subject') or name
        pts = bin_series(corr)
        bar_fallback_temps = set()
        if trace_mode == 'bar' and len(anchors) >= 3:
            anchored_pts = []
            for at, av in sorted(anchors.items()):
                use_anchor = not pts
                if pts:
                    nearest = min(pts, key=lambda p: abs(p[0] - at))
                    use_anchor = not (abs(nearest[0] - at) <= 12
                                      and abs(nearest[1] - av) <= 10)
                    chosen = av if use_anchor else nearest[1]
                else:
                    chosen = av
                if use_anchor:
                    bar_fallback_temps.add(at)
                anchored_pts.append((at, chosen))
            pts = anchored_pts
        _final_res = _raw_anchor_residual(pts, anchors)
        if _final_res is not None and _final_res > 20.0 and len(anchors) >= 3:
            log['errors'].append(
                f"trace {name}: final_anchor_residual {_final_res:.1f}")
            continue
        for t, v in pts:
            if not (-5.0 <= v <= 105.0):
                continue  # domain clamp: percent fields
            if not (x_lo <= t <= x_hi):
                log['errors'].append(
                    f'trace {curve.get("name")}: T={t:.0f} outside x range '
                    f'[{x_lo:.0f},{x_hi:.0f}] dropped')
                continue  # x-axis guard: no extrapolation past declared axis
            log['records'].append(dict(
                paper_id=job['paper_id'], pdf=job['pdf'], page_num=job['page_num'],
                catalyst_name=cat_name, temperature_c=round(t, 1),
                **{field: round(v, 2)},
                source='cv_v16', calib_quality=q_used,
                identity_ambiguous=identity_ambiguous,
                curve_color=curve.get('color', ''), n_anchors=n_anchor,
                curve_uid=curve.get('curve_uid'), data_type=metric,
                axis=side, marker_shape=curve.get('marker_shape'),
                trace_mode=trace_mode,
                bar_anchor_fallback=t in bar_fallback_temps,
                anchor_residual_raw=(None if _raw_res is None else round(_raw_res, 3)),
                anchor_residual_final=(None if _final_res is None else round(_final_res, 3))))
        log['curves'].append(dict(name=curve.get('name'), metric=metric,
                                  curve_uid=curve.get('curve_uid'),
                                  n_pts=len(pts), n_anchors=n_anchor,
                                  anchor_residual_raw=_raw_res,
                                  anchor_residual_final=_final_res,
                                  anchors={str(k): v for k, v in sorted(anchors.items())}))




def _sample_dark_curve_color(img, xa, ya, anchors, fallback):
    """Sample the actual curve colour near the VLM anchors.

    For near-black curves refine_color often snaps to the frame/axis instead of
    the (grey) curve. Pixels within a small window around the anchor positions,
    excluding pure black frame ink, give a much better target.
    """
    import numpy as _np
    vals = []
    for t, v in anchors:
        try:
            px = xa[0][1] + (t - xa[0][0]) / (xa[1][0] - xa[0][0]) * (xa[1][1] - xa[0][1])
            py = ya[0][1] + (v - ya[0][0]) / (ya[1][0] - ya[0][0]) * (ya[1][1] - ya[0][1])
        except Exception:
            continue
        x0, x1 = int(px) - 4, int(px) + 5
        y0, y1 = int(py) - 3, int(py) + 4
        if x1 <= 0 or y1 <= 0 or x0 >= img.shape[1] or y0 >= img.shape[0]:
            continue
        patch = img[max(0, y0):min(img.shape[0], y1),
                    max(0, x0):min(img.shape[1], x1)].reshape(-1, 3)
        if len(patch) == 0:
            continue
        g = patch.max(axis=1)
        sat = patch.max(axis=1) - patch.min(axis=1)
        keep = (g >= 25) & (g <= 170) & (sat < 60)
        if keep.sum() >= 3:
            vals.append(patch[keep])
    if not vals:
        return fallback
    allv = _np.vstack(vals)
    return [float(v) for v in _np.median(allv, axis=0)]


def _raw_anchor_residual(series, anchors, tol=12.0):
    """Median |trace - VLM anchor| at anchor temperatures (no correction)."""
    if not series or not anchors:
        return None
    ts = [p[0] for p in series]
    vs = [p[1] for p in series]
    errs = []
    for t, a in anchors.items():
        i = int(min(range(len(ts)), key=lambda k: abs(ts[k] - t)))
        if abs(ts[i] - t) <= tol:
            errs.append(abs(vs[i] - a))
    if not errs:
        return None
    return float(np.median(errs))




def _anchor_series(img, frame, target, xa, ya, anchors):
    """Anchor-seeded DP trace; returns [(T, value)] or None."""
    try:
        from methanation_kg.vision.tracing import anchor_trace as AT
    except Exception:
        return None
    x0, y0, x1, y1 = [int(v) for v in frame]
    mask = AT.colour_mask(img, frame, target)
    if mask.sum() < 50:
        return None
    xp = np.array([p for _, p in xa], float)
    xv = np.array([v for v, _ in xa], float)
    yp = np.array([p for _, p in ya], float)
    yv = np.array([v for v, _ in ya], float)
    if xp[0] > xp[-1]:
        xp, xv = xp[::-1], xv[::-1]
    if yp[0] > yp[-1]:
        yp, yv = yp[::-1], yv[::-1]
    anch_px = []
    for t, v in anchors.items():
        col = np.interp(t, xv, xp) - x0
        row = np.interp(v, yv, yp) - y0
        anch_px.append((col, row))
    path = AT.centres(mask, AT.trace(mask, anch_px))
    if len(path) < 10:
        return None
    ser = []
    for c, r in path:
        t = float(np.interp(c + x0, xp, xv))
        v = float(np.interp(r + y0, yp, yv))
        ser.append((t, v))
    # thin to 1 C bins
    ser.sort()
    out, last = [], None
    for t, v in ser:
        if last is None or t - last >= 1.0:
            out.append((t, v))
            last = t
    return out



def _multiclass_series(img, frame, panel, idx, xa, ya, anchors,
                       max_dist=48.0):
    """Multi-class colour assignment + DP over per-column runs."""
    try:
        from methanation_kg.vision.tracing import anchor_trace as AT
        from methanation_kg.vision import vlm_digitizer as _V6
    except Exception:
        return None
    curves = [c for c in panel.get('curves', [])
              if not re.search(r'equilibrium|thermodynamic|reference',
                               c.get('name', ''), re.I)]
    if not curves or idx >= len(curves):
        return None
    targets = [_V6.color_description_to_bgr(c.get('color', ''),
                                            c.get('color_category'))
               for c in curves]
    cls, _ = AT.assign_classes(img, frame, targets, max_dist=max_dist)
    own = (cls == (idx + 1)).astype(np.uint8)
    own = AT.keep_large(own, min_area=45)
    cls = np.where(own > 0, idx + 1, 0).astype(np.uint8)
    cols = AT.runs_profile(cls, idx + 1)
    if sum(1 for c in cols if c) < 10:
        return None
    x0, y0, x1, y1 = [int(v) for v in frame]
    xp = np.array([p for _, p in xa], float)
    xv = np.array([v for v, _ in xa], float)
    yp = np.array([p for _, p in ya], float)
    yv = np.array([v for v, _ in ya], float)
    if xp[0] > xp[-1]:
        xp, xv = xp[::-1], xv[::-1]
    if yp[0] > yp[-1]:
        yp, yv = yp[::-1], yv[::-1]
    anch_px = []
    for t, v in anchors.items():
        anch_px.append((np.interp(t, xv, xp) - x0, np.interp(v, yv, yp) - y0))
    # marker blobs pin the path between the sparse VLM anchors
    mk = AT.markers(own)
    if len(mk) >= 3:
        anch_px.extend(mk)
    path = AT.solve_path(cols, anch_px)
    if len(path) < 10:
        return None
    if AT.path_coverage(own, path) < 0.55:
        return None
    ser = [(float(np.interp(c + x0, xp, xv)),
            float(np.interp(r + y0, yp, yv))) for c, r in path]
    ser.sort()
    out, last = [], None
    for t, v in ser:
        if last is None or t - last >= 1.0:
            out.append((t, v))
            last = t
    return out


def _trace_on_image(img, calib, cfg):
    """tracer.trace variant that reuses an already-rendered image."""
    return T.trace_img(img, calib, cfg)
