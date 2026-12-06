#!/usr/bin/env python
"""Minimal self-contained CV curve tracer (research prototype).

Axis calibration is frozen in regression_set.json per curve ('calib' dict,
built once via calibrate.py + visual verification — figures are raster-
embedded so vector tick text is usually absent):
  box:      [x0,y0,x1,y1] plot region in pixels at ref_dpi (generous)
  x_axis:   [[val, rel_x], [val, rel_x]]  two x tick anchors (page-relative)
  y_axis:   [[val, rel_y], [val, rel_y]]  two y tick anchors
  swatch:   [rx, ry] legend color-sample point (page-relative)

Tracer: render at cfg.dpi -> scale calib -> sample target color at swatch
-> color-distance mask inside box -> column-wise median-y -> anchor mapping.

Variant switches (TraceConfig):
  dpi          170 baseline | 600 (A1)
  colorspace   'rgb' | 'lab' (A2 CIELAB)
  mask_legend  A3: knock out legend zone around swatch/text inside the box
No VLM, no OCR at eval time.
"""
import math, os, re, sys
import numpy as np
import fitz
import cv2

try:
    import dp_tracker as DPT
except Exception:  # pragma: no cover
    DPT = None

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SUBS = str.maketrans({'₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
                      '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
                      'ₓ': 'x', 'ᵧ': 'y', '–': '-', '—': '-', '−': '-'})


def norm_name(s):
    # ``15%Ni`` and ``15Ni`` are the same sample; drop wt%/at% markers too
    s = str(s or '')
    s = re.sub(r'(?<!\d)0([1-9])(\s*%)(?=\s*[A-Za-z])',
               lambda m: '0.' + m.group(1) + m.group(2), s)
    s = re.sub(r'(?:wt|at)\.?\s*%', '', s, flags=re.I)
    s = re.sub(r'[\s/%]', '', s.translate(SUBS)).lower()
    # OCR writes composition decimals such as Ba0.1Ce0.9 as Ba01Ce09.
    # Restrict the repair to element-internal tokens; never change Ni1 -> Ni0.1.
    return re.sub(r'(?<=[a-z])0([1-9])(?=[a-z])', r'0.\1', s)


class TraceConfig:
    def __init__(self, dpi=170, colorspace='rgb', mask_legend=False,
                 dist_thr=None, jpg_quality=85, png=False,
                 bridge=True, ring_center=False, smart_mask=False,
                 snap_ticks=True, path_track=True, dark_component=True,
                 component_legend=False, path_all=False, dp_track=False,
                 return_pixels=False, hampel=False, long_run=False,
                 role_filter=False, bar_strip=False, frame_edge_only=False,
                 frame_guard=False, split_runs=False, step_guard=False,
                 guide_check=True,
                 guide=False, debug_mask=False):
        self.dp_track = dp_track
        self.return_pixels = return_pixels
        self.hampel = hampel
        self.long_run = long_run
        self.role_filter = role_filter
        self.bar_strip = bar_strip
        self.frame_edge_only = frame_edge_only
        self.frame_guard = frame_guard
        self.split_runs = split_runs   # never average two blobs in one column
        self.step_guard = step_guard   # a column jumping far from the path is noise
        self.guide = guide
        self.guide_check = guide_check
        self.debug_mask = debug_mask
        self.dpi = dpi
        self.colorspace = colorspace
        self.mask_legend = mask_legend
        self.dist_thr = dist_thr
        self.jpg_quality = jpg_quality
        self.png = png
        self.bridge = bridge          # exp1: bridge gaps of <=3 columns
        self.ring_center = ring_center  # exp3: hollow-marker ring centering
        self.smart_mask = smart_mask  # exp4: component-aware legend knockout
        self.snap_ticks = snap_ticks      # ablation: anchor->tick snapping
        self.path_track = path_track      # ablation: B-DARK left->right path tracking
        self.dark_component = dark_component  # ablation: B-DARK component selection
        self.component_legend = component_legend
        self.path_all = path_all
    def name(self):
        return (f'dpi{self.dpi}_{self.colorspace}'
                f'{"_maskleg" if self.mask_legend else ""}'
                f'{"_png" if self.png else ""}'
                f'{"_bridge" if self.bridge else ""}'
                f'{"_ring" if self.ring_center else ""}'
                f'{"_smart" if self.smart_mask else ""}'
                f'{"" if self.snap_ticks else "_nosnap"}'
                f'{"" if self.path_track else "_nopath"}'
                f'{"" if self.dark_component else "_nodark"}'
                f'{"_compleg" if self.component_legend else ""}'
                f'{"_pathall" if self.path_all else ""}'
                f'{"_dp" if self.dp_track else ""}')


def _role_filter(mask, s):
    """Drop compact text/legend blobs and isolated vertical strokes.

    Curves are long and thin: they span many columns. Text, legend swatches and
    annotation arrows are either compact or vertical. Connected components that
    cannot be a curve are removed before path extraction.
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    w_img = mask.shape[1]
    keep = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 4:
            continue
        vertical = (h > 4 * w and w <= max(4, 4 * s))
        if vertical:
            continue
        keep[lab == i] = mask[lab == i]
    return keep


def _remove_vertical_strokes(mask, s):
    """Remove near-vertical error bars / arrows detected as line segments."""
    h, w = mask.shape
    binv = (mask > 0).astype(np.uint8) * 255
    min_len = max(12, int(0.10 * h))
    lines = cv2.HoughLinesP(binv, 1, np.pi / 180, threshold=18,
                            minLineLength=min_len, maxLineGap=2)
    if lines is None:
        return mask
    strokes = np.zeros_like(mask)
    for ln in lines[:, 0]:
        x1, y1, x2, y2 = [int(v) for v in ln]
        if abs(x2 - x1) > 4:
            continue
        if abs(y2 - y1) < min_len:
            continue
        cv2.line(strokes, (x1, y1), (x2, y2), 1, max(3, int(2 * s)))
    return cv2.subtract(mask, strokes)


def _hampel(ys, k=3, nsigma=5.0):
    """Remove isolated vertical spikes (arrows, error bars) from a path."""
    if len(ys) < 9:
        return ys
    out = list(ys)
    for i in range(len(ys)):
        w = ys[max(0, i - k):min(len(ys), i + k + 1)]
        med = float(np.median(w))
        mad = float(np.median(np.abs(np.array(w) - med)))
        if abs(ys[i] - med) > nsigma * max(mad, 1.5):
            out[i] = med
    return out


def _tick_centers_1d(profile, min_h=2):
    """profile: 1D dark count per position -> cluster centers."""
    idx = np.where(profile >= min_h)[0]
    if len(idx) == 0:
        return []
    groups, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] > 3:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def snap_anchors_to_ticks(img, anchors_px, axis, box, s):
    """Snap each anchor pixel to the nearest detected axis tick mark.
    axis='x': ticks are vertical marks straddling the bottom axis line (y1);
    axis='y': horizontal marks straddling the left axis line (x0).
    Falls back to the original anchor when no tick is nearby."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x0, y0, x1, y1 = box
    bw = max(2, int(3 * s))  # half-width of tick band
    out = []
    if axis == 'x':
        band = gray[int(y1) - bw:int(y1) + bw + 1, int(x0):int(x1)]
        dark = (band < 120).sum(axis=0)
        ticks = _tick_centers_1d(dark, min_h=max(2, bw))
        ticks = [t + x0 for t in ticks]
    else:
        band = gray[int(y0):int(y1), int(x0) - bw:int(x0) + bw + 1]
        dark = (band < 120).sum(axis=1)
        ticks = _tick_centers_1d(dark, min_h=max(2, bw))
        ticks = [t + y0 for t in ticks]
    if len(ticks) < 3:
        return anchors_px
    diffs = np.diff(sorted(ticks))
    step = np.median(diffs) if len(diffs) else 0
    for val, px in anchors_px:
        near = min(ticks, key=lambda t: abs(t - px))
        if step > 0 and abs(near - px) <= 0.4 * step:
            out.append([val, near])
        else:
            out.append([val, px])
    return out


def render_page(pdf_path, page_num, dpi, jpg_quality=85, png=False):
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
    buf = pix.tobytes('png') if png else pix.tobytes('jpeg', jpg_quality=jpg_quality)
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    doc.close()
    return img


def _map_fn(anchors):
    (v1, p1), (v2, p2) = anchors
    a = (v2 - v1) / (p2 - p1)
    return lambda px: v1 + a * (px - p1)


def sample_swatch(img, sx, sy, scale):
    """Dominant non-white color in a patch around (sx,sy), with growing window.
    Legend swatch = line+marker just left of text, so bias the window left."""
    h, w = img.shape[:2]
    for grow in (1.0, 2.0, 3.5):
        x0 = max(0, int(sx - 26 * scale * grow))
        x1 = min(w, int(sx + 10 * scale * grow))
        y0 = max(0, int(sy - 9 * scale * grow))
        y1 = min(h, int(sy + 9 * scale * grow))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        patch = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        mx = patch.max(axis=1); mn = patch.min(axis=1)
        sat = mx - mn
        keep = (sat > 35) | (mx < 120)
        if keep.sum() < 5:
            keep = (sat > 20) | (mx < 150)
        if keep.sum() < 3:
            continue
        q = None
        mxsat = float(sat.max())
        if mxsat > 60:
            # colored target: use only the saturated core pixels (thin legend
            # lines JPEG-wash to tints at the fringe)
            core = patch[sat > max(35.0, 0.5 * mxsat)]
            if len(core) >= 3:
                q = core
        if q is None:
            keep = (sat > 35) | (mx < 120)
            if keep.sum() < 5:
                keep = (sat > 20) | (mx < 150)
            if keep.sum() < 3:
                continue
            q = patch[keep]
        # dominant quantized color bin wins over plain median (robust to
        # mixed text/marker pixels)
        bins = (q // 32).astype(int)
        keys, counts = np.unique(bins, axis=0, return_counts=True)
        top = keys[int(np.argmax(counts))]
        inbin = np.all(bins == top, axis=1)
        return np.median(q[inbin], axis=0)  # BGR
    return None




def _drop_frame_components(mask):
    """Remove the axis line and its tick marks.

    Only components that touch the plot border and are long-and-thin (the axis
    line) or short-and-thin (a tick) are erased, so curves that merely touch the
    border (e.g. a CH4 trace along the top edge) survive.
    """
    h, w = mask.shape[:2]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = mask.copy()
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        touch = (x <= 1 or y <= 1 or x + cw >= w - 1 or y + ch >= h - 1)
        if not touch:
            continue
        line = (cw >= 0.80 * w and ch <= 8) or (ch >= 0.80 * h and cw <= 8)
        tick = (ch <= 5 and cw <= 0.035 * w) or (cw <= 5 and ch <= 0.035 * h)
        if line or tick:
            out[lab == i] = 0
    return out


def _apply_legend_mask(mask, legend_box, xa_px, ya_px, component):
    lx0 = max(0, int(legend_box[0]) - xa_px)
    lx1 = min(mask.shape[1], int(legend_box[2]) - xa_px)
    ly0 = max(0, int(legend_box[1]) - ya_px)
    ly1 = min(mask.shape[0], int(legend_box[3]) - ya_px)
    if lx1 <= lx0 or ly1 <= ly0:
        return mask
    if not component:
        mask[ly0:ly1, lx0:lx1] = 0
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    inside = np.bincount(labels[ly0:ly1, lx0:lx1].ravel(), minlength=n)
    outside = stats[:, cv2.CC_STAT_AREA] - inside
    local = ((inside > 0)
             & (outside < np.maximum(3, 0.03 * stats[:, cv2.CC_STAT_AREA])))
    local[0] = False
    mask[np.isin(labels, np.where(local)[0])] = 0
    return mask


def trace(pdf_path, page_num, calib, cfg, debug_dir=None, tag='', gt_series=None,
          img=None):
    """calib-based tracing. Returns dict(series=[(T,X)...], info) or error.
    img: pass an already-rendered page image to skip rendering (pipeline mode)."""
    if img is None:
        img = render_page(pdf_path, page_num, cfg.dpi, cfg.jpg_quality, png=cfg.png)
    h, w = img.shape[:2]
    s = cfg.dpi / calib.get('ref_dpi', 170)  # pixel scale vs calib box
    x0, y0, x1, y1 = [v * s for v in calib['box']]
    # anchors are page-relative -> pixels at this dpi
    xa = [[v, p * w] for v, p in calib['x_axis']]
    ya = [[v, p * h] for v, p in calib['y_axis']]
    # snap anchors to detected tick marks (fixes manual anchor misreads)
    if cfg.snap_ticks:
        xa = snap_anchors_to_ticks(img, xa, 'x', (x0, y0, x1, y1), s)
        ya = snap_anchors_to_ticks(img, ya, 'y', (x0, y0, x1, y1), s)
    x_of = _map_fn(xa)   # pixel -> value... careful: anchors map val<->px
    # _map_fn expects anchors (val, px): value = v1 + a*(px - p1)
    y_of = _map_fn(ya)
    guide_px = None
    if cfg.guide and calib.get('guide_anchors'):
        gp = sorted((float(t), float(v)) for t, v in calib['guide_anchors'])
        if len(gp) >= 2:
            guide_px = (np.array([x_of(t) for t, _ in gp], float),
                        np.array([y_of(v) for _, v in gp], float),
                        np.arange(len(gp)))

    def expected_y(cx):
        if guide_px is None or cx < guide_px[0][0] or cx > guide_px[0][-1]:
            return None
        gx, gy, gi = guide_px
        j = int(np.searchsorted(gx, cx))
        j = min(max(j, 1), len(gx) - 1)
        if gi[j] - gi[j - 1] != 1:
            return None   # a guide point was rejected here; do not bridge the gap
        return float(np.interp(cx, gx, gy))

    if calib.get('target_bgr') is not None:
        # pipeline mode: explicit target color (VLM-seeded), no legend swatch
        color = np.array(calib['target_bgr'], dtype=np.float32)
        sx = sy = None
    elif calib.get('swatch_gt') is not None and gt_series:
        # sample color at the pixel of a known GT point (fixture-only fallback
        # for curves where legend swatch sampling fails, e.g. hollow markers)
        gi = calib['swatch_gt']
        gt_t, gt_v = gt_series[gi]
        t_plot = gt_t - calib.get('x_offset', 0.0)
        gx = (t_plot - xa[0][0]) / (xa[1][0] - xa[0][0]) * (xa[1][1] - xa[0][1]) + xa[0][1]
        gy = (gt_v - ya[0][0]) / (ya[1][0] - ya[0][0]) * (ya[1][1] - ya[0][1]) + ya[0][1]
        color = sample_swatch(img, gx, gy, s)
        sx, sy = gx, gy
    else:
        sx, sy = calib['swatch'][0] * w, calib['swatch'][1] * h
        color = sample_swatch(img, sx, sy, s)
    if color is None:
        return dict(error='swatch_sample_failed')

    if cfg.colorspace == 'lab':
        conv = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        target = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        thr = cfg.dist_thr if cfg.dist_thr is not None else 40.0
    else:
        conv = img.astype(np.float32)
        target = color.astype(np.float32)
        thr = cfg.dist_thr if cfg.dist_thr is not None else 70.0

    xa_px, xb_px = int(x0), int(x1)
    ya_px, yb_px = int(y0), int(y1)
    region = conv[ya_px:yb_px, xa_px:xb_px]
    dist = np.sqrt(((region - target) ** 2).sum(axis=2))
    mask = (dist < thr).astype(np.uint8)
    excl = calib.get('exclude_mask')
    if excl is not None and getattr(excl, 'shape', None) == mask.shape:
        # ink that belongs to a reference series (equilibrium / thermodynamic
        # curve) is not this series' data even when the colours are identical
        mask = (mask & (excl == 0)).astype(np.uint8)
    if cfg.frame_guard:
        mask = _drop_frame_components(mask)

    ink_boxes = calib.get('legend_ink_boxes_px')
    if ink_boxes:
        for lg in ink_boxes:
            # component-aware: erase legend glyphs that sit entirely inside the
            # row box, keep curves that merely pass through it
            mask = _apply_legend_mask(mask, lg, xa_px, ya_px, True)
    else:
        boxes = calib.get('legend_mask_boxes_px') or calib.get('legend_boxes_px')
        if boxes is None:
            boxes = [calib.get('legend_box_px')]
        for lg in boxes:
            if lg is not None:
                mask = _apply_legend_mask(mask, lg, xa_px, ya_px,
                                          cfg.component_legend)

    # kill frame / long grid lines: rows or cols where target-colored pixels
    # cover a large fraction (frame lines always match dark targets)
    row_cov = mask.mean(axis=1)
    col_cov = mask.mean(axis=0)
    # a curve sitting on the top/bottom border (e.g. CH4 selectivity ~100%)
    # must not be deleted together with the frame line
    preserve_top = preserve_bottom = False
    if guide_px is not None:
        preserve_top = (float(np.min(guide_px[1])) - ya_px) < max(6, 4 * s)
        preserve_bottom = (yb_px - float(np.max(guide_px[1]))) < max(6, 4 * s)
    if cfg.frame_edge_only:
        eb = max(2, int(3 * s))
        hgt, wid = mask.shape
        for ry in np.where(row_cov > 0.85)[0]:
            if ry < eb or ry >= hgt - eb:
                mask[max(0, ry - 1):ry + 2] = 0
        for cx_ in np.where(col_cov > 0.9)[0]:
            if cx_ < eb or cx_ >= wid - eb:
                mask[:, max(0, cx_ - 1):cx_ + 2] = 0
    else:
        for ry in np.where(row_cov > 0.5)[0]:
            if preserve_top and ry < max(4, int(3 * s)):
                continue
            if preserve_bottom and ry >= mask.shape[0] - max(4, int(3 * s)):
                continue
            mask[max(0, ry - 1):ry + 2] = 0
        for cx_ in np.where(col_cov > 0.85)[0]:
            mask[:, max(0, cx_ - 1):cx_ + 2] = 0

    if cfg.role_filter:
        mask = _role_filter(mask, s)
    if cfg.bar_strip:
        mask = _remove_vertical_strokes(mask, s)
    dark_target = bool(target.max() < 120 and (target.max() - target.min()) < 30)
    if dark_target and cfg.dark_component:
        # B-DARK: separate the curve (long continuous component with large
        # y-span) from text/arrow fragments (small) and dashed equilibrium
        # lines (wide but flat, low density)
        dil = cv2.dilate(mask, np.ones((max(3, int(3 * s)),) * 2, np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(dil, 8)
        if n > 2:
            bw_box = mask.shape[1]
            cands = []
            for i in range(1, n):
                bx, by, bw_, bh, area = stats[i]
                density = area / max(1, bw_ * bh)
                cands.append(dict(i=i, w=bw_, h=bh, density=density))
            wide = [c for c in cands if c['w'] >= 0.4 * bw_box]
            if cfg.guide and guide_px is not None and wide:
                # choose the component that follows the anchor trajectory, not
                # the tallest one: plateau curves (CH4 ~100%) have tiny height
                gx = guide_px[0] - xa_px
                gy = guide_px[1] - ya_px
                best, best_score = None, None
                for c in wide:
                    ys, xs = np.where(lab == c['i'])
                    if len(xs) == 0:
                        continue
                    inside = (xs >= gx[0]) & (xs <= gx[-1])
                    if inside.sum() < 5:
                        continue
                    exp = np.interp(xs[inside], gx, gy)
                    dist = float(np.median(np.abs(ys[inside] - exp)))
                    score = dist - 0.02 * c['w']
                    if best_score is None or score < best_score:
                        best_score, best = score, c
                if best is None:
                    best = max(wide, key=lambda c: c['h'])
            elif len(wide) > 1:
                # prefer large y-span (rising curve) over flat dashed lines
                best = max(wide, key=lambda c: c['h'])
            elif wide:
                best = wide[0]
            else:
                best = max(cands, key=lambda c: c['w'])
            mask = ((lab == best['i']) & (mask > 0)).astype(np.uint8)

    if cfg.mask_legend and sx is not None:
        # knock out a legend-sized zone around the swatch (text extends right)
        r = max(6, int(10 * s))
        lx0 = max(0, int(sx - 2.5 * r) - xa_px)
        lx1 = min(mask.shape[1], int(sx + 12 * r) - xa_px)
        ly0 = max(0, int(sy - 1.5 * r) - ya_px)
        ly1 = min(mask.shape[0], int(sy + 1.5 * r) - ya_px)
        if lx1 > lx0 and ly1 > ly0:
            if cfg.smart_mask:
                # exp4: knock out only pixels NOT belonging to the widest
                # connected component (the curve) — legend text/swatch are
                # separate components, a curve passing through survives
                dil = cv2.dilate(mask, np.ones((max(3, int(3 * s)),) * 2, np.uint8))
                nn, labc, statsc, _ = cv2.connectedComponentsWithStats(dil, 8)
                if nn > 2:
                    widest_c = max(range(1, nn), key=lambda i: statsc[i, 2])
                    curve_px = (labc == widest_c) & (mask > 0)
                    zone = np.zeros_like(mask)
                    zone[ly0:ly1, lx0:lx1] = 1
                    mask = np.where((zone > 0) & curve_px, mask, mask * (1 - zone))
            else:
                mask[ly0:ly1, lx0:lx1] = 0

    # guide self-check: a VLM anchor is only a coarse prior. Project it to a
    # pixel and require target-colored ink nearby; on steep segments a few
    # pixels of value error become tens of pp, and interpolating through a
    # rejected anchor is worse than having no prior there.
    if guide_px is not None and cfg.guide_check:
        gx, gy, gi = guide_px
        rx = max(6, int(8 * s))
        ry = max(3, int(3 * s))
        edge = max(4, int(4 * s))
        mh, mw = mask.shape
        keep = np.ones(len(gx), bool)
        for k in range(len(gx)):
            cx = int(round(gx[k] - xa_px)); cy = int(round(gy[k] - ya_px))
            if (cy < edge or cy >= mh - edge or cx < edge or cx >= mw - edge):
                continue   # curve may ride the frame; frame was stripped
            c0, c1 = max(0, cx - rx), min(mw, cx + rx + 1)
            r0, r1 = max(0, cy - ry), min(mh, cy + ry + 1)
            keep[k] = bool(mask[r0:r1, c0:c1].any())
        if keep.all():
            pass
        elif keep.sum() >= 2:
            guide_px = (gx[keep], gy[keep], gi[keep])
        else:
            guide_px = None

    xs_pix, ys_pix = [], []
    bar_mode = calib.get('trace_mode') == 'bar'
    _runs_sample = []
    for _cx in range(0, mask.shape[1], max(1, mask.shape[1] // 80)):
        _col = np.where(mask[:, _cx])[0]
        if len(_col):
            _sp = np.where(np.diff(_col) > 3)[0]
            _runs_sample.extend(len(r) for r in np.split(_col, _sp + 1))
    med_run = float(np.median(_runs_sample)) if _runs_sample else 3.0
    long_thr = max(8.0 * s, 3.0 * med_run)
    if cfg.dp_track and not bar_mode and DPT is not None:
        path = DPT.track(mask, max_step=max(6.0, 10.0 * s))
        if cfg.bridge:
            path = DPT.fill_short_gaps(path, max_gap=max(3, int(3 * s)))
        xs_pix = [c + xa_px for c, _ in path]
        ys_pix = [y + ya_px for _, y in path]
    elif (dark_target or cfg.path_all) and cfg.path_track and not bar_mode:
        # Left->right path tracking; each column takes the run nearest the running y
        # nearest to the running y (rejects off-curve text/arrow blobs)
        max_step = max(6.0, 10.0 * s)
        prev_y = None
        for cx in range(mask.shape[1]):
            col = np.where(mask[:, cx])[0]
            if len(col) == 0:
                continue
            splits = np.where(np.diff(col) > 3)[0]
            runs = [r for r in np.split(col, splits + 1) if len(r)]
            if prev_y is None:
                run = max(runs, key=len)
            else:
                ey = expected_y(cx)
                ref = ey if ey is not None else prev_y
                run = min(runs, key=lambda r: abs(np.median(r) - ref))
                if abs(np.median(run) - prev_y) > max_step:
                    continue  # gap in the curve; don't jump to blobs
            if cfg.long_run and len(run) > long_thr and prev_y is not None:
                # vertical annotation / error bar: keep the pixel closest to
                # the running path instead of the run median
                prev_y = float(run[int(np.argmin(np.abs(run - prev_y)))])
            else:
                prev_y = float(np.median(run))
            xs_pix.append(cx + xa_px)
            ys_pix.append(prev_y + ya_px)
    else:
        prev_y = None
        miss = 0
        max_step = max(12.0, 25.0 * s)
        for cx in range(mask.shape[1]):
            col = np.where(mask[:, cx])[0]
            if len(col) == 0:
                continue
            splits = np.where(np.diff(col) > 3)[0]
            runs = np.split(col, splits + 1)
            if cfg.ring_center and len(runs) >= 2:
                # hollow marker: ring top/bottom arcs are two comparable
                # runs — their midpoint is the marker center
                rs = sorted(runs, key=len, reverse=True)
                if len(rs[1]) >= max(1, len(rs[0]) // 2):
                    col = np.concatenate([rs[0], rs[1]])
                    xs_pix.append(cx + xa_px)
                    ys_pix.append(float(0.5 * (col.min() + col.max()) + ya_px))
                    continue
            if cfg.split_runs and len(runs) > 1:
                # two separate blobs in one column (curve + legend glyph, or
                # two curves crossing): never average them, pick the run that
                # continues the path
                ey = expected_y(cx)
                ref = ey if ey is not None else prev_y
                if ref is not None:
                    col = min(runs, key=lambda r: abs(np.median(r) - ref))
                else:
                    col = max(runs, key=len)
            if (cfg.step_guard and prev_y is not None
                    and abs(float(np.median(col)) - prev_y) > max_step):
                # stray blob far from the path: leave a gap instead of
                # following it.  A long run of misses means the path is lost
                # (seeded on noise, or the curve ended) -> re-seed.
                miss += 1
                if miss >= 5:
                    prev_y = None
                    miss = 0
                continue
            miss = 0
            if cfg.long_run and len(col) > long_thr and prev_y is not None:
                prev_y = float(col[int(np.argmin(np.abs(col - prev_y)))])
            else:
                prev_y = float(np.median(col))
            xs_pix.append(cx + xa_px)
            ys_pix.append(prev_y + ya_px)

    if cfg.hampel and not bar_mode and len(ys_pix) >= 9:
        ys_pix = _hampel(ys_pix)
    if cfg.bridge and not bar_mode and xs_pix:
        # exp1: bridge gaps of <=3 empty columns by slope-consistent
        # interpolation between traced neighbors
        colmap = dict(zip(xs_pix, ys_pix))
        xs_sorted = sorted(colmap)
        filled = dict(colmap)
        for a, b in zip(xs_sorted[:-1], xs_sorted[1:]):
            gap = b - a - 1
            if 0 < gap <= max(3, int(3 * s)):
                for g in range(1, gap + 1):
                    filled[a + g] = colmap[a] + (colmap[b] - colmap[a]) * g / (gap + 1)
        xs_pix = sorted(filled)
        ys_pix = [filled[x] for x in xs_pix]

    min_cols = int(os.environ.get('TRACE_MIN_COLUMNS', '10'))
    if len(xs_pix) < (5 if bar_mode else min_cols):
        out = dict(error='too_few_columns', n=len(xs_pix))
        if cfg.debug_mask:
            out['mask'] = mask
            out['target_bgr'] = [float(v) for v in color]
        return out

    if bar_mode:
        # legend row around the swatch is never data: knock it out (its pixels
        # sit at the top of the box and would otherwise fake bar tops)
        if sx is not None:
            lx0 = max(0, int(sx - 32 * s) - xa_px)
            lx1 = min(mask.shape[1], int(sx + 150 * s) - xa_px)
            ly0 = max(0, int(sy - 10 * s) - ya_px)
            ly1 = min(mask.shape[0], int(sy + 10 * s) - ya_px)
            if lx1 > lx0 and ly1 > ly0:
                mask[ly0:ly1, lx0:lx1] = 0
        # fuse hatch lines / JPEG gaps inside bars
        k = max(3, int(5 * s))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        # column tops -> column groups = bars
        col_top = {}
        for cx in range(mask.shape[1]):
            col = np.where(mask[:, cx])[0]
            if len(col) >= 2:
                col_top[cx] = int(col.min())
        xs_sorted = sorted(col_top)
        groups, cur = [], []
        for cx in xs_sorted:
            if cur and cx - cur[-1] > max(12, int(18 * s)):
                groups.append(cur); cur = []
            cur.append(cx)
        if cur:
            groups.append(cur)
        bars = []
        for g in groups:
            if len(g) < 2 * s:
                continue
            tops = np.array([col_top[c] for c in g], dtype=float)
            by = float(np.percentile(tops, 10))  # robust bar top
            bars.append((float(np.mean(g) + xa_px), by + ya_px))
        bars.sort()
        series = [(float(x_of(bx)), float(y_of(by))) for bx, by in bars]
        info = dict(target_bgr=[round(float(v), 1) for v in color], n_bars=len(series))
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            vis = img.copy()
            cv2.rectangle(vis, (xa_px, ya_px), (xb_px, yb_px), (0, 255, 0), 2)
            for bx, by in bars:
                cv2.circle(vis, (int(bx), int(by)), max(3, int(2 * s)), (0, 0, 255), -1)
            if sx is not None:
                cv2.circle(vis, (int(sx), int(sy)), max(4, int(5 * s)), (255, 0, 255), 2)
            dw = min(1400, w)
            small = cv2.resize(vis, (dw, int(h * dw / w)))
            ok, enc = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])
            open(os.path.join(debug_dir, f'{tag}_{cfg.name()}.jpg'), 'wb').write(enc.tobytes())
        x_off = calib.get('x_offset', 0.0)
        if x_off:
            series = [(t + x_off, v) for t, v in series]
        if len(series) < 3:
            return dict(error='too_few_bars', n=len(series))
        return dict(series=series, info=info)

    ys_arr = np.array(ys_pix)
    k = 5
    if len(ys_arr) >= k:
        pad = k // 2
        yp = np.pad(ys_arr, pad, mode='edge')
        ys_arr = np.array([np.median(yp[i:i + k]) for i in range(len(ys_arr))])

    series = sorted((float(x_of(xp)), float(y_of(yp_)))
                    for xp, yp_ in zip(xs_pix, ys_arr))
    x_off = calib.get('x_offset', 0.0)
    if x_off:
        series = [(t + x_off, v) for t, v in series]

    info = dict(target_bgr=[round(float(v), 1) for v in color], n_cols=len(series))
    if cfg.return_pixels:
        info['pixels'] = [(int(xp), int(yp_)) for xp, yp_ in zip(xs_pix, ys_arr)]
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        vis = img.copy()
        cv2.rectangle(vis, (xa_px, ya_px), (xb_px, yb_px), (0, 255, 0), 2)
        step = max(1, len(xs_pix) // 500)
        for xp, yp_ in zip(xs_pix[::step], ys_arr[::step]):
            vis[int(yp_), int(xp)] = (0, 0, 255)
        if sx is not None:
            cv2.circle(vis, (int(sx), int(sy)), max(4, int(5 * s)), (255, 0, 255), 2)
        dw = min(1400, w)
        small = cv2.resize(vis, (dw, int(h * dw / w)))
        ok, enc = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        open(os.path.join(debug_dir, f'{tag}_{cfg.name()}.jpg'), 'wb').write(enc.tobytes())
    return dict(series=series, info=info)


def trace_img(img, calib, cfg):
    """Trace on an already-rendered BGR image (full-library pipeline)."""
    return trace(None, None, calib, cfg, img=img)


def match_mae(series, gt_series, tol_c=15.0):
    """GT points -> nearest traced T within tol_c -> MAE over matched GT points."""
    if not series:
        return None, []
    ts = np.array([s[0] for s in series])
    vs = np.array([s[1] for s in series])
    matched = []
    for gt_t, gt_v in gt_series:
        i = int(np.argmin(np.abs(ts - gt_t)))
        if abs(ts[i] - gt_t) <= tol_c:
            matched.append((gt_t, gt_v, float(vs[i])))
    if not matched:
        return None, []
    mae = float(np.mean([abs(g - e) for _, g, e in matched]))
    return mae, matched
