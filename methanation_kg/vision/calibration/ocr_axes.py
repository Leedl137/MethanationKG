"""Axis calibration prototype: tick geometry + lattice fit + range checks.

value = a * pixel + b, with the tick positions forming an arithmetic lattice.
The labelled values only anchor the lattice; the axis range at the spines is
extrapolated, never assumed.
"""
import os

import numpy as np


def _runs(mask):
    """[(start, end)] of True runs along a 1D boolean array."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def _stroke_lengths(strip, thr=140):
    """For every column of a horizontal strip (or row of a vertical one),
    the length of the dark run touching the spine edge."""
    dark = strip < thr
    lengths = np.zeros(strip.shape[1], dtype=int)
    for x in range(strip.shape[1]):
        col = dark[:, x]
        idx = np.where(col)[0]
        if len(idx) == 0:
            continue
        # run touching the edge nearest the spine (last row of the strip)
        run = 0
        for y in range(len(col) - 1, -1, -1):
            if col[y]:
                run += 1
            else:
                break
        if run == 0:  # tick pointing the other way
            for y in range(len(col)):
                if col[y]:
                    run += 1
                else:
                    break
        lengths[x] = run
    return lengths


def _cluster_1d(idx, gap=2):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= gap:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def _centroids(groups, weights):
    return [float(np.average(g, weights=weights[g] + 1e-6)) for g in groups]


def detect_ticks(img_gray, box, side, tick_len_range=(2, 14), thr=140):
    """Tick centres along one axis of a panel box (x0,y0,x1,y1)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    candidates = []
    if side in ('bottom', 'top'):
        # strips just inside and just outside the spine
        strips = []
        if side == 'bottom':
            strips.append(img_gray[max(0, y1 - 16):y1, x0:x1])
            strips.append(img_gray[y1 + 1:min(img_gray.shape[0], y1 + 17), x0:x1])
        else:
            strips.append(img_gray[y0:min(img_gray.shape[0], y0 + 16), x0:x1])
            strips.append(img_gray[max(0, y0 - 16):y0, x0:x1])
        for strip in strips:
            if strip.size == 0:
                continue
            lengths = _stroke_lengths(strip, thr)
            sel = np.where((lengths >= tick_len_range[0]) &
                           (lengths <= tick_len_range[1] + 16))[0]
            # long strokes = grid lines / neighbouring frame: drop them here
            sel = np.array([i for i in sel if lengths[i] <= tick_len_range[1]
                            or lengths[i] >= 0.8 * strip.shape[0]])
            sel = np.array([i for i in sel if lengths[i] <= tick_len_range[1]])
            groups = _cluster_1d(list(sel), gap=2)
            cents = [c + x0 for c in _centroids(groups, lengths)]
            candidates.append((cents, lengths))
    else:
        strips = []
        if side == 'left':
            strips.append(img_gray[y0:y1, max(0, x0 - 16):x0])
            strips.append(img_gray[y0:y1, x0 + 1:min(img_gray.shape[1], x0 + 17)])
        else:
            strips.append(img_gray[y0:y1, x1:x1 + 16])
            strips.append(img_gray[y0:y1, max(0, x1 - 16):x1])
        for strip in strips:
            if strip.size == 0:
                continue
            lengths = _stroke_lengths(strip.T, thr)
            sel = np.where((lengths >= tick_len_range[0]) &
                           (lengths <= tick_len_range[1]))[0]
            groups = _cluster_1d(list(sel), gap=2)
            cents = [c + y0 for c in _centroids(groups, lengths)]
            candidates.append((cents, lengths))
    # choose the strip giving the most ticks on a regular lattice
    best = None
    for cents, _ in candidates:
        if len(cents) < 2:
            continue
        score = lattice_score(cents)
        if best is None or score[0] > best[0]:
            best = (score[0], cents)
    return best[1] if best else []


def lattice_score(centres, tol=1.6):
    """(inliers, step, rms) of the best arithmetic progression."""
    c = np.array(sorted(centres), dtype=float)
    if len(c) < 3:
        return (len(c), np.nan, 0.0) if len(c) == 2 else (0, np.nan, 0.0)
    best = (0, np.nan, np.inf)
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            step = (c[j] - c[i]) / max(1, round((c[j] - c[i]) / max(1e-6, np.median(np.diff(c)))))
            if step <= 1:
                continue
            k = np.round((c - c[0]) / step)
            pred = c[0] + k * step
            resid = np.abs(c - pred)
            inl = int((resid <= tol).sum())
            if inl >= best[0]:
                best = (inl, float(step), float(np.sqrt(np.mean(resid[resid <= tol] ** 2)))
                        if inl else np.inf)
    return best


def fit_lattice(centres, values, max_resid_frac=0.35):
    """Map tick positions to labelled values (all values used).

    The labelled values are taken to cover a contiguous run of ticks, one
    label every `stride` ticks.  Candidates are scored by residual, with a
    coverage constraint: on real axes the labels span most of the tick range,
    so short windows that fit two points perfectly are rejected.
    """
    p = np.array(sorted(centres), dtype=float)
    v = np.array(values, dtype=float)
    if len(p) < 2 or len(v) < 2:
        return None
    n_p, n_v = len(p), len(v)
    best = None
    for stride in (1, 2, 3):
        if (n_v - 1) * stride + 1 > n_p:
            continue
        for rev in (False, True):
            vv = v[::-1] if rev else v
            for o in range(0, n_p - (n_v - 1) * stride):
                idx = o + np.arange(n_v) * stride
                x = p[idx]
                a, b = np.polyfit(x, vv, 1)
                pred = a * x + b
                resid = float(np.max(np.abs(pred - vv)))
                step = abs(a) * float(np.median(np.diff(p))) * stride
                if step <= 1e-9:
                    continue
                rel = resid / step
                covered = (idx[-1] - idx[0]) / max(1, n_p - 1)
                if covered < 0.45:
                    continue
                score = (round(rel, 3), -round(covered, 2))
                if best is None or score < best['score']:
                    best = dict(a=float(a), b=float(b), offset=int(o),
                                stride=stride, reverse=rev, max_resid=resid,
                                rel=rel, n=n_v, step=float(step),
                                idx=[int(i) for i in idx], score=score)
    if best is None:
        return None
    if best['rel'] > max_resid_frac:
        best['rejected'] = True
    return best


def fit_candidates(centres, values, max_rel=0.35):
    """Every (stride, offset, order) whose residual is small enough."""
    p = np.array(sorted(centres), dtype=float)
    v = np.array(values, dtype=float)
    out = []
    if len(p) < 2 or len(v) < 2:
        return out
    n_p, n_v = len(p), len(v)
    for stride in (1, 2, 3):
        if (n_v - 1) * stride + 1 > n_p:
            continue
        for rev in (False, True):
            vv = v[::-1] if rev else v
            for o in range(0, n_p - (n_v - 1) * stride):
                idx = o + np.arange(n_v) * stride
                x = p[idx]
                a, b = np.polyfit(x, vv, 1)
                resid = float(np.max(np.abs(a * x + b - vv)))
                step = abs(a) * float(np.median(np.diff(p))) * stride
                if step <= 1e-9:
                    continue
                rel = resid / step
                covered = (idx[-1] - idx[0]) / max(1, n_p - 1)
                if rel <= max_rel and covered >= 0.45:
                    out.append(dict(a=float(a), b=float(b), offset=int(o),
                                    stride=stride, reverse=rev, max_resid=resid,
                                    rel=rel, n=n_v, step=float(step),
                                    covered=float(covered),
                                    idx=[int(i) for i in idx]))
    return out


def _snap(v, step):
    """Round an extrapolated value to one decimal place that is a multiple of
    the tick step when it is close to one."""
    k = round(v / step)
    if abs(v - k * step) <= 0.45 * step:
        return k * step
    return v


def calibrate_axis(gray, box, side, values, metric=''):
    """Tick geometry -> lattice candidates -> range/semantic check."""
    ticks = detect_ticks(gray, box, side, tick_len_range=(2, 14))
    ticks = _keep_lattice(ticks)
    res = dict(side=side, ticks=[round(t, 1) for t in ticks], n_ticks=len(ticks))
    if len(ticks) < 2:
        res.update(quality='no_ticks')
        return res
    cands = fit_candidates(ticks, values) if values and len(values) >= 2 else []
    if not cands:
        res.update(quality='no_fit')
        return res

    x0, y0, x1, y1 = box
    p_first, p_last = min(ticks), max(ticks)
    scored = []
    for c in cands:
        a, b = c['a'], c['b']
        tol = 0.6 * c['step'] / abs(a)
        if side in ('bottom', 'top'):
            lo_p = x0 if abs(x0 - p_first) <= tol else p_first
            hi_p = x1 if abs(x1 - p_last) <= tol else p_last
        else:
            lo_p = y1 if abs(y1 - p_last) <= tol else p_last
            hi_p = y0 if abs(y0 - p_first) <= tol else p_first
        lo = _snap(a * lo_p + b, c['step'])
        hi = _snap(a * hi_p + b, c['step'])
        lo, hi = min(lo, hi), max(lo, hi)
        bad = _implausible(lo, hi, metric)
        scored.append((bad, round(c['rel'], 3), -round(c['covered'], 2), c,
                       (lo, hi), (lo_p, hi_p)))
    scored.sort(key=lambda t: t[:3])
    bad, rel, _cov, c, rng, dom = scored[0]
    res.update({k: c[k] for k in ('a', 'b', 'offset', 'stride', 'reverse',
                                  'max_resid', 'rel', 'n', 'step', 'covered')})
    res['range'] = [round(rng[0], 1), round(rng[1], 1)]
    res['domain_px'] = [round(dom[0], 1), round(dom[1], 1)]
    res['n_candidates'] = len(scored)
    flags = []
    if c['rel'] > 0.35:
        flags.append('resid_high')
    if bad:
        flags.append('range_implausible')
    res['flags'] = flags
    res['quality'] = 'ok' if not flags else 'check'
    return res


def extend_domain(frame_lo, frame_hi, p_first, p_last, step_px, ticks=None):
    """Axis extent: clamp to the labelled ticks unless real tick marks exist
    between the outermost label and the frame edge (a frame often includes the
    label margin, so blind extrapolation overshoots)."""
    lo, hi = p_first, p_last
    if ticks:
        left = [t for t in ticks if frame_lo - 1 <= t <= p_first - 0.5 * step_px]
        right = [t for t in ticks if p_last + 0.5 * step_px <= t <= frame_hi + 1]
        if left:
            lo = min(left)
        if right:
            hi = max(right)
    # never beyond half a step past the outer tick
    lo = max(lo, p_first - 0.5 * step_px)
    hi = min(hi, p_last + 0.5 * step_px)
    if abs(lo - p_first) < 0.5 * step_px:
        lo = p_first - 0.5 * step_px
    if abs(hi - p_last) < 0.5 * step_px:
        hi = p_last + 0.5 * step_px
    return max(frame_lo, lo), min(frame_hi, hi)


def _implausible(lo, hi, metric):
    """0 when the implied axis range is plausible for this quantity."""
    if metric in ('co2_conversion', 'ch4_selectivity', 'ch4_yield',
                  'co_selectivity'):
        return 0 if (-8 <= lo and hi <= 115 and hi - lo >= 20) else 1
    if metric == 'temperature':
        return 0 if (100 <= lo and hi <= 800 and hi - lo >= 50) else 1
    if metric == 'time':
        return 0 if (0 <= lo and hi <= 250 and hi - lo >= 3) else 1
    return 0


def metric_from_label(text):
    t = (text or '').lower()
    if 'time' in t or 'h)' in t or 'hour' in t:
        return 'time'
    if 'temp' in t or '°c' in t or '℃' in t:
        return 'temperature'
    if 'conversion' in t:
        return 'co2_conversion'
    if 'selectivity' in t and 'ch' in t:
        return 'ch4_selectivity'
    if 'yield' in t:
        return 'ch4_yield'
    return 'unknown'


def check_points_in_range(records, calib, field, lo=0.0, hi=100.0):
    """Share of traced points that fall outside the physical range after the
    calibration is applied (a wrong axis mapping pushes points out)."""
    a, b = calib.get('a'), calib.get('b')
    if a is None or not records:
        return None
    vals = [r.get(field) for r in records if r.get(field) is not None]
    if not vals:
        return None
    bad = sum(1 for v in vals if not (lo <= v <= hi))
    return bad / len(vals)


def _keep_lattice(centres, tol=1.6):
    """Drop ticks that do not sit on the dominant regular lattice."""
    if len(centres) < 3:
        return list(centres)
    c = np.array(sorted(centres), float)
    best = None
    for step in np.unique(np.round(np.diff(c), 2)):
        if step < 2:
            continue
        k = np.round((c - c[0]) / step)
        pred = c[0] + k * step
        inl = np.abs(c - pred) <= tol
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), step, inl)
    if best is None:
        return list(centres)
    return list(c[best[2]])


def detect_labels(gray, box, side, pad=(2, 42), thr=170):
    """Positions of tick labels in the margin outside the plot box.

    Labels are the one signal that always exists (many figures draw no tick
    marks at all), so positions are taken from text centroids.
    """
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = gray.shape
    if side == 'bottom':
        y_lo, y_hi = y1 + pad[0], min(H, y1 + pad[1])
        strip = gray[y_lo:y_hi, max(0, x0 - 10):min(W, x1 + 10)]
        axis = 0
    elif side == 'top':
        y_lo, y_hi = max(0, y0 - pad[1]), y0 - pad[0]
        strip = gray[y_lo:y_hi, max(0, x0 - 10):min(W, x1 + 10)]
        axis = 0
    elif side == 'left':
        strip = gray[y0:y1, max(0, x0 - pad[1]):x0 - pad[0]]
        axis = 1
    else:
        strip = gray[y0:y1, x1 + pad[0]:min(W, x1 + pad[1])]
        axis = 1
    if strip.size == 0 or strip.shape[0] < 4 or strip.shape[1] < 4:
        return []
    bw = (strip < thr).astype(np.uint8)
    # drop long runs: frames, rules, the axis line itself
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6 or h < 4 or h > 30 or w > 60:
            continue
        comps.append((x, y, w, h, area, cents[i]))
    if not comps:
        return []
    # group components into labels: for a horizontal axis group by vertical
    # overlap (a label may be several glyphs wide)
    comps.sort(key=lambda c: c[0] if axis == 0 else c[1])
    groups, cur = [], [comps[0]]
    for c in comps[1:]:
        p0, p1 = cur[-1], c
        if axis == 0:
            same = abs((p1[1]) - (p0[1])) <= max(4, p0[3] * 0.6) and \
                (p1[0] - (p0[0] + p0[2])) <= max(4, p0[3] * 0.8)
        else:
            same = abs((p1[0]) - (p0[0])) <= max(4, p0[2] * 0.6) and \
                (p1[1] - (p0[1] + p0[3])) <= max(4, p0[2] * 0.8)
        if same:
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    out = []
    for g in groups:
        h = max(c[3] for c in g)
        if len(g) > 6 or h > 26:      # axis title, not a tick label
            continue
        if axis == 0:
            xs = [c[5][0] for c in g]
            out.append(float(np.mean(xs)))
        else:
            ys = [c[5][1] for c in g]
            out.append(float(np.mean(ys)))
    if side == 'left':
        pos = [v + y0 for v in out]
    elif side == 'bottom':
        pos = [v + max(0, x0 - 10) for v in out]
    else:
        pos = [v + x1 for v in out]
    # merge fragments of the same label
    pos.sort()
    groups, cur = [], [pos[0]] if pos else []
    for v in pos[1:]:
        if v - cur[-1] <= 12:
            cur.append(v)
        else:
            groups.append(cur)
            cur = [v]
    if cur:
        groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def refine_box(gray, box, frac=0.20, thr=150):
    """Move the box edges onto the plot spines (long straight dark lines).

    Detected frames often include the label margin; the axis domain is the
    spine rectangle, not the frame.
    """
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = gray.shape
    y0c, y1c = max(0, y0), min(H, y1)
    x0c, x1c = max(0, x0), min(W, x1)
    if y1c - y0c < 20 or x1c - x0c < 20:
        return list(box)
    sub = gray[y0c:y1c, x0c:x1c] < thr
    colsum = sub.sum(0)
    rowsum = sub.sum(1)
    ww = max(6, int(frac * (x1c - x0c)))
    hh = max(6, int(frac * (y1c - y0c)))
    left = x0c + int(np.argmax(colsum[:ww]))
    right = x1c - ww + int(np.argmax(colsum[-ww:]))
    top = y0c + int(np.argmax(rowsum[:hh]))
    bot = y1c - hh + int(np.argmax(rowsum[-hh:]))
    if right - left < 0.4 * (x1c - x0c) or bot - top < 0.4 * (y1c - y0c):
        return list(box)
    return [left, top, right, bot]


def find_spines(gray, box, min_frac=0.62, thr=165):
    """Locate the plot spines (long straight lines) inside a detected frame.

    A frame from Canny contours usually includes the axis-label margin; the
    data area is bounded by four long lines.  Long-line extraction is done with
    morphological opening so curves crossing the spine do not break it.
    """
    import cv2
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = gray.shape
    sub = gray[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if sub.size == 0:
        return list(box)
    binv = (sub < thr).astype(np.uint8)
    h, w = binv.shape
    kv = max(6, int(min_frac * h))
    kh = max(6, int(min_frac * w))
    vlines = cv2.morphologyEx(binv, cv2.MORPH_OPEN, np.ones((kv, 1), np.uint8))
    hlines = cv2.morphologyEx(binv, cv2.MORPH_OPEN, np.ones((1, kh), np.uint8))

    def _positions(mask, axis):
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        out = []
        for i in range(1, n):
            x, y, ww, hh, area = stats[i]
            if axis == 'v':
                out.append((cents[i][0], hh))
            else:
                out.append((cents[i][1], ww))
        return out

    vpos = _positions(vlines, 'v')
    hpos = _positions(hlines, 'h')
    if len(vpos) < 2 or len(hpos) < 2:
        return list(box)
    left = min((p for p, ln in vpos if p <= 0.5 * w), key=lambda p: p, default=None)
    right = max((p for p, ln in vpos if p >= 0.5 * w), key=lambda p: p, default=None)
    top = min((p for p, ln in hpos if p <= 0.5 * h), key=lambda p: p, default=None)
    bot = max((p for p, ln in hpos if p >= 0.5 * h), key=lambda p: p, default=None)
    if None in (left, right, top, bot):
        return list(box)
    nx0, ny0 = int(round(x0 + left)), int(round(y0 + top))
    nx1, ny1 = int(round(x0 + right)), int(round(y0 + bot))
    if nx1 - nx0 < 0.35 * w or ny1 - ny0 < 0.35 * h:
        return list(box)
    return [nx0, ny0, nx1, ny1]


# ------------------------------------------------------------------ solver
_OCR = None


def _ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


NUMRE = r'^-?\d+(?:[.,]\d+)?$'


def _strip(img, box, side, pad):
    import numpy as _np
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = img.shape[:2]
    if side == 'bottom':
        return img[y1 + 2:min(H, y1 + pad), max(0, x0 - 15):min(W, x1 + 15)], (max(0, x0 - 15), y1 + 2)
    if side == 'left':
        return img[y0:y1, max(0, x0 - pad):max(1, x0 - 2)], (max(0, x0 - pad), y0)
    if side == 'right':
        return img[y0:y1, min(W - 1, x1 + 2):min(W, x1 + pad)], (x1 + 2, y0)
    return img[max(0, y0 - pad):max(1, y0 - 2), max(0, x0 - 15):min(W, x1 + 15)], (max(0, x0 - 15), max(0, y0 - pad))


def _label_extent(img, box, side, band_max, thr=150, pad=6):
    """Outward extent of real label glyphs on this side (0 when there are none).

    Ticks are skipped (they touch the spine); a panel tag like "(b)" is a single
    blob and is rejected by the >=3 glyphs rule.
    """
    import cv2 as _cv
    x0, y0, x1, y1 = [int(v) for v in box]
    H, W = img.shape[:2]
    vertical = side in ('bottom', 'top')
    if side == 'bottom':
        band = img[min(H, y1 + 2):min(H, y1 + 2 + band_max),
                   max(0, x0 - 8):min(W, x1 + 8)]
    elif side == 'top':
        band = img[max(0, y0 - 2 - band_max):max(0, y0 - 2),
                   max(0, x0 - 8):min(W, x1 + 8)]
    elif side == 'left':
        band = img[max(0, y0 - 4):min(H, y1 + 4),
                   max(0, x0 - 2 - band_max):max(0, x0 - 2)]
    else:
        band = img[max(0, y0 - 4):min(H, y1 + 4),
                   min(W, x1 + 2):min(W, x1 + 2 + band_max)]
    if band.size == 0:
        return 0
    bw = (band < thr).astype('uint8')
    n, _l, st, _c = _cv.connectedComponentsWithStats(bw, 8)
    best, n_ok = -1, 0
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 8:
            continue
        if vertical:
            if h < 6 or h > 34 or w > 60 or w < 2:
                continue
            if side == 'bottom':
                if y <= 2:
                    continue
                n_ok += 1
                best = max(best, y + h)
            else:
                if y + h >= band.shape[0] - 3:
                    continue
                n_ok += 1
                best = max(best, band.shape[0] - y)
        else:
            if w < 6 or w > 34 or h > 60 or h < 2:
                continue
            if side == 'left':
                if x + w >= band.shape[1] - 3:
                    continue
                n_ok += 1
                best = max(best, band.shape[1] - x)
            else:
                if x <= 2:
                    continue
                n_ok += 1
                best = max(best, x + w)
    if best < 0 or n_ok < 3:
        return 0
    return min(band_max, best + 2 + pad)


def ocr_labels(img, box, side, pads=(46, 80), min_conf=0.5):
    """Numeric labels with positions.

    Several strip widths are tried; the winner is the one whose values form
    the best arithmetic lattice (a plain count would prefer strips that pick
    up the axis title or stray glyphs).
    """
    import re
    if os.environ.get('MEASURED_PADS') == '1':
        # use the measured label extent of this side instead of the fixed
        # 46/80 guesses: on tightly packed panels the 80 px band reaches into
        # the neighbouring panel's numbers
        try:
            _ext = _label_extent(img, box, side, 96 if side == 'left' else 80)
            if _ext > 0:
                # cap the band, do not shrink it: a narrow strip clips the
                # glyph and the OCR then falls back to the slow paths
                pads = (min(pads[0], _ext), min(pads[-1], _ext + 18))
        except Exception:
            pass
    best = None
    for pad in pads:
        strip, off = _strip(img, box, side, pad)
        if strip.size == 0 or strip.shape[0] < 8 or strip.shape[1] < 8:
            continue
        import cv2 as _cv
        sc = 1.0
        if strip.shape[1] > 1000:            # bound OCR cost on wide strips
            sc = strip.shape[1] / 1000.0
            strip = _cv.resize(strip, (1000, max(8, int(strip.shape[0] / sc))),
                               interpolation=_cv.INTER_AREA)
        res, _ = _ocr()(strip)
        out = []
        for item in res or []:
            pts, txt, conf = item[0], str(item[1]).strip(), float(item[2])
            t = txt.replace('−', '-').replace(',', '.')
            if not re.match(NUMRE, t) or conf < min_conf:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if side in ('bottom', 'top'):
                pos = off[0] + float(np.mean(xs)) * sc
            else:
                pos = off[1] + float(np.mean(ys)) * sc
            out.append((float(t), pos, conf))
        out.sort(key=lambda r: r[1])
        ded = []
        for v, pos, c in out:
            if ded and abs(pos - ded[-1][1]) < 10:
                if c > ded[-1][2]:
                    ded[-1] = (v, pos, c)
            else:
                ded.append((v, pos, c))
        if side in ('bottom', 'top'):
            lo_b, hi_b = box[0] - 8, box[2] + 8
        else:
            lo_b, hi_b = box[1] - 8, box[3] + 8
        ded = [d for d in ded if lo_b <= d[1] <= hi_b]
        if len(ded) < 2:
            continue
        cand = fit_robust([p for _, p, _ in ded], [v for v, _, _ in ded])
        score = (cand['rel'] if cand else 9.9, -len(ded))
        if best is None or score < best[0]:
            best = (score, ded)
    return best[1] if best else []


def fit_robust(pos, vals, min_keep=3, max_drop=2):
    """Fit the lattice, dropping up to `max_drop` labels that disagree.

    OCR occasionally injects a spurious number (a stray '2' between the axis
    labels); a single outlier must not kill the fit.
    """
    import itertools
    n = len(vals)
    best = None
    for drop in range(0, max_drop + 1):
        if n - drop < min_keep:
            break
        for idx in itertools.combinations(range(n), n - drop):
            p = [pos[i] for i in idx]
            v = [vals[i] for i in idx]
            cands = fit_candidates(p, v, max_rel=0.4)
            for c in cands:
                c = dict(c)
                c['dropped'] = [i for i in range(n) if i not in idx]
                key = (round(c['rel'], 3), -round(c['covered'], 2), len(c['dropped']))
                if best is None or key < best[0]:
                    best = (key, c)
        if best is not None:
            break
    return best[1] if best else None


def solve_axis(img_gray, box, side, metric=''):
    """Axis model: OCR labels -> lattice fit -> range at the spines.

    Returns a dict with the fit, the implied range, residual, uncertainty and
    a quality flag.  No fallback to "the frame is the axis": if the labels do
    not support a fit the axis is reported as unsolved.
    """
    labs = ocr_labels(img_gray, box, side)
    out = dict(side=side, n_labels=len(labs),
               labels=[(round(v, 1), round(p, 1)) for v, p, _ in labs])
    if len(labs) < 2:
        out['quality'] = 'no_labels'
        return out
    pos = [p for _, p, _ in labs]
    vals = [v for v, _, _ in labs]
    x0, y0, x1, y1 = box
    scored = []
    _best = fit_robust(pos, vals)
    for c in ([_best] if _best else []):
        a, b = c['a'], c['b']
        if side in ('bottom', 'top'):
            lo, hi = a * x0 + b, a * x1 + b
        else:
            lo, hi = a * y1 + b, a * y0 + b
        lo, hi = min(lo, hi), max(lo, hi)
        bad = _implausible(lo, hi, metric)
        scored.append((bad, round(c['rel'], 3), -round(c['covered'], 2), c, lo, hi))
    if not scored:
        out['quality'] = 'no_fit'
        return out
    scored.sort(key=lambda t: t[:3])
    bad, rel, _cov, c, lo, hi = scored[0]
    a = c['a']
    step_px = c['step'] / abs(a) if a else 1.0
    # 1-sigma value uncertainty: residual (px) * units/px / sqrt(n)
    unc = (c['max_resid'] / abs(a)) / max(1.0, np.sqrt(c['n']))
    out.update(dict(a=a, b=c['b'], n=c['n'], step=c['step'], rel=c['rel'],
                    range=[round(lo, 1), round(hi, 1)], unc=round(float(unc), 2),
                    span=round(hi - lo, 1)))
    flags = []
    if c['rel'] > 0.25:
        flags.append('resid')
    if bad:
        flags.append('range')
    if out['n'] < 3:
        flags.append('few_labels')
    out['flags'] = flags
    out['quality'] = 'ok' if not flags else 'check'
    return out
