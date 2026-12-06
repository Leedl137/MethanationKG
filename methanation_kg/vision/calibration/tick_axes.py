# -*- coding: utf-8 -*-
"""V10 axis calibration: inner plot box + label-component anchors + lattice.

Why not OCR: RapidOCR needs ~20-35 s per axis strip on this machine, which makes
a 223-page replay impractical. Tick labels are nevertheless easy to localise
without reading them: they are small, isolated connected components sitting just
outside the axis line. Their centres are the pixel positions of the VLM-provided
tick values, so a robust linear fit recovers the mapping in milliseconds.

Pipeline
--------
1. inner_plot_box(): find the real plotting rectangle inside the outer figure
   frame (the frame includes axis labels/titles and biases calibration).
2. label_anchors(): connected components in the 12-20 px strip outside each
   axis, grouped into label boxes, matched to the VLM tick values by fitting
   contiguous arithmetic subsequences (handles minor ticks / skipped labels).
3. tick lattice fallback with an ambiguity check.
4. On failure return None: the caller decides whether to fall back to the old
   frame-edge mapping and mark the panel as degraded.
"""
import cv2
import numpy as np

MAX_LABEL_GAP = 5          # px between digits of one label
LABEL_STRIP = 18           # px outside the axis line


# ---------------------------------------------------------------- inner box
def inner_plot_box(gray, frame, cov_thr=0.55, min_area_ratio=0.20):
    """Innermost rectangle bounded by four long straight dark lines."""
    x0, y0, x1, y1 = [int(v) for v in frame]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gray.shape[1] - 1, x1), min(gray.shape[0] - 1, y1)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return None, dict(reason='frame_too_small')
    reg = gray[y0:y1, x0:x1] < 150
    rows = reg.mean(axis=1)
    cols = reg.mean(axis=0)
    rs = [i for i, v in enumerate(rows) if v >= cov_thr]
    cs = [i for i, v in enumerate(cols) if v >= cov_thr]
    if len(rs) < 2 or len(cs) < 2:
        return None, dict(reason='no_long_lines', n_rows=len(rs), n_cols=len(cs))
    top, bottom = y0 + rs[0], y0 + rs[-1]
    left, right = x0 + cs[0], x0 + cs[-1]
    if bottom - top < 40 or right - left < 40:
        return None, dict(reason='box_too_small')
    if (right - left) * (bottom - top) < min_area_ratio * (x1 - x0) * (y1 - y0):
        return None, dict(reason='box_area_too_small')

    def cov_row(y):
        return float((gray[y, left:right] < 150).mean())

    def cov_col(x):
        return float((gray[top:bottom, x] < 150).mean())

    sides = dict(top=cov_row(top), bottom=cov_row(bottom),
                 left=cov_col(left), right=cov_col(right))
    if min(sides.values()) < 0.55:
        return None, dict(reason='side_coverage_low', sides=sides)
    box = [left, top, right, bottom]
    diag = dict(reason='ok', sides={k: round(v, 3) for k, v in sides.items()},
                margins=[left - x0, top - y0, x1 - right, y1 - bottom],
                area_ratio=round((right - left) * (bottom - top)
                                 / max(1, (x1 - x0) * (y1 - y0)), 3))
    return box, diag


# ---------------------------------------------------------------- labels
def _label_boxes(gray, box, side, edge='low'):
    x0, y0, x1, y1 = [int(v) for v in box]
    clear = 5  # skip tick strokes immediately outside the axis line
    if side == 'x':
        if edge == 'low':
            strip = gray[y1 + clear:min(gray.shape[0], y1 + clear + LABEL_STRIP),
                         max(0, x0 - 2):min(gray.shape[1], x1 + 2)]
            ox, oy = max(0, x0 - 2), y1 + clear
        else:
            strip = gray[max(0, y0 - clear - LABEL_STRIP):max(1, y0 - clear),
                         max(0, x0 - 2):min(gray.shape[1], x1 + 2)]
            ox, oy = max(0, x0 - 2), max(0, y0 - clear - LABEL_STRIP)
    else:
        if edge == 'low':
            strip = gray[max(0, y0 - 2):min(gray.shape[0], y1 + 2),
                         max(0, x0 - clear - LABEL_STRIP):max(1, x0 - clear)]
            ox, oy = max(0, x0 - clear - LABEL_STRIP), max(0, y0 - 2)
        else:
            strip = gray[max(0, y0 - 2):min(gray.shape[0], y1 + 2),
                         min(gray.shape[1], x1 + clear):min(gray.shape[1], x1 + clear + LABEL_STRIP)]
            ox, oy = min(gray.shape[1], x1 + clear), max(0, y0 - 2)
    if strip.size == 0:
        return []
    bw = (strip < 170).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (5 <= h <= 18 and 2 <= w <= 18 and a >= 6):
            continue
        if h > 0 and w / h > 5:      # full-width rule / underline
            continue
        boxes.append((x + ox, y + oy, w, h))
    return boxes


def _group_labels(boxes, side):
    """Merge digit components into labels by text row, then return centres."""
    if not boxes:
        return []
    rows = []
    for b in sorted(boxes, key=lambda b: b[1] + b[3] / 2):
        cy = b[1] + b[3] / 2
        for r in rows:
            if abs(r['cy'] - cy) <= 2.5:
                r['boxes'].append(b)
                break
        else:
            rows.append(dict(cy=cy, boxes=[b]))
    out = []
    for r in rows:
        bs = sorted(r['boxes'], key=lambda b: b[0])
        cur = [bs[0]]
        for b in bs[1:]:
            gap = b[0] - (cur[-1][0] + cur[-1][2])
            if -2 <= gap <= MAX_LABEL_GAP:
                cur.append(b)
            else:
                out.append(cur)
                cur = [b]
        out.append(cur)
    centres = []
    for g in out:
        if side == 'x':
            x0 = min(b[0] for b in g)
            x1 = max(b[0] + b[2] for b in g)
            centres.append((x0 + x1) / 2)
        else:
            y0 = min(b[1] for b in g)
            y1 = max(b[1] + b[3] for b in g)
            centres.append((y0 + y1) / 2)
    return sorted(centres)


def label_anchors(gray, box, tick_vals, side, edge='low'):
    """Return (anchors, quality, diag) using label-component positions."""
    vals = sorted(float(v) for v in tick_vals)
    if len(vals) < 2:
        return None, 'no_ticks', {}
    centres = _group_labels(_label_boxes(gray, box, side, edge), side)
    if len(centres) < 3:
        return None, 'labels_not_found', dict(n=len(centres))
    positions = np.array(centres, float)
    best = None
    for step in (1, 2, 3):
        for start in range(step):
            seq_all = vals[start::step]
            # value sequence length m; slide over label groups (extra groups
            # are axis-title letters or neighbouring text)
            for m in range(min(len(seq_all), len(positions)), 2, -1):
                for off in range(len(seq_all) - m + 1):
                    seq = seq_all[off:off + m]
                    if len(seq) < 3 or len(set(seq)) < 3:
                        continue
                    for w0 in range(0, len(positions) - m + 1):
                        pos = positions[w0:w0 + m]
                        v = np.array(seq, float)
                        if side == 'y':
                            v = v[::-1]
                        a, b = np.polyfit(pos, v, 1)
                        resid = np.abs(v - (a * pos + b))
                        med = float(np.median(resid))
                        span = float(v.max() - v.min())
                        if span <= 0:
                            continue
                        key = (-m, -span, med, step, w0)
                        if best is None or key < best['key']:
                            best = dict(key=key, a=float(a), b=float(b),
                                        resid=med, n=m, span=span, step=step,
                                        w0=w0, vmin=float(v.min()),
                                        vmax=float(v.max()))
    if best is None or best['resid'] > 2.5:
        return None, 'label_fit_failed', dict(n_labels=len(centres), best=best)
    pmin = (vals[0] - best['b']) / best['a']
    pmax = (vals[-1] - best['b']) / best['a']
    x0, y0, x1, y1 = box
    if side == 'x':
        if not (x0 - 25 <= pmin <= x1 + 25 and x0 - 25 <= pmax <= x1 + 25):
            return None, 'label_out_of_box', dict(best=best)
    else:
        if not (y0 - 25 <= pmin <= y1 + 25 and y0 - 25 <= pmax <= y1 + 25):
            return None, 'label_out_of_box', dict(best=best)
    return [[vals[0], float(pmin)], [vals[-1], float(pmax)]], 'label_ok', dict(
        n_labels=len(centres), fit=best)


# ---------------------------------------------------------------- lattice
def _tick_positions(gray, box, side, gap=6, min_len=2):
    x0, y0, x1, y1 = [int(v) for v in box]
    if side == 'x':
        band = gray[y1 + 1:y1 + gap + 1, x0:x1] < 150
        cnt = band.sum(axis=0)
        cand = [x0 + i for i, c in enumerate(cnt) if c >= min_len]
    else:
        band = gray[y0:y1, max(0, x0 - gap):x0] < 150
        cnt = band.sum(axis=1)
        cand = [y0 + i for i, c in enumerate(cnt) if c >= min_len]
    groups, cur = [], []
    for p in cand:
        if cur and p - cur[-1] > 2:
            groups.append(cur)
            cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    return [float(np.mean(g)) for g in groups]


def _lattice_assign(ticks, values, side, tol=2.0):
    if len(ticks) < 2 or len(values) < 2:
        return None
    t = np.array(sorted(ticks), float)
    v = np.array(sorted(float(x) for x in values), float)
    if side == 'y':
        v = v[::-1]
    best = second = None
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            for a in range(len(v)):
                for b in range(a + 1, len(v)):
                    if abs(v[b] - v[a]) < 1e-9:
                        continue
                    scale = (v[b] - v[a]) / (t[j] - t[i])
                    if scale == 0:
                        continue
                    pred = t[i] + (v - v[a]) / scale
                    d = np.abs(pred[:, None] - t[None, :]).min(axis=1)
                    inl = d <= tol
                    k = int(inl.sum())
                    if k < max(3, min(4, len(v) - 1)):
                        continue
                    rec = dict(n=k, resid=float(np.median(d[inl])),
                               a=t[i], va=v[a], scale=scale)
                    key = (rec['n'], -rec['resid'])
                    if best is None or key > (best['n'], -best['resid']):
                        second = best
                        best = rec
                    elif second is None or key > (second['n'], -second['resid']):
                        second = rec
    if best is None:
        return None
    if second is not None and second['n'] >= best['n'] \
            and abs(second['resid'] - best['resid']) < 1.0:
        return dict(ambiguous=True, best=best, second=second)
    return best


def calibrate_axis_lattice(gray, box, tick_vals, side):
    ticks = _tick_positions(gray, box, side)
    fit = _lattice_assign(ticks, tick_vals, side)
    if not fit or fit.get('ambiguous'):
        return None, 'lattice_ambiguous' if fit else 'lattice_failed', dict(
            n_ticks=len(ticks), fit=fit)
    vals = sorted(float(v) for v in tick_vals)
    pmin = fit['a'] + (vals[0] - fit['va']) / fit['scale']
    pmax = fit['a'] + (vals[-1] - fit['va']) / fit['scale']
    return [[vals[0], float(pmin)], [vals[-1], float(pmax)]], 'lattice_ok', dict(
        n_ticks=len(ticks), n_inliers=fit['n'], resid=fit['resid'])


# ---------------------------------------------------------------- facade
def calibrate_v10(img, frame, inner_box, tick_vals, side, allow_lattice=True,
                  pdf_path=None, page_num=None, use_digits=False):
    """Calibrate one axis. Returns (anchors|None, quality, diagnostics).

    When use_digits is on, tick labels are read; if their values disagree with
    the VLM tick list (affine-invariant check), the digits win. Otherwise the
    VLM list is kept and only the label positions are used.
    """
    box = inner_box or frame
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dig_diag = None
    if use_digits and pdf_path is not None and page_num is not None:
        a_d, q_d, dig_diag = calibrate_axis_digits(pdf_path, page_num, box, side)
        if a_d is not None:
            vals = dig_diag.get('values') or []
            vlm = sorted(float(v) for v in tick_vals)
            if len(vals) == 2 and vlm:
                span = max(1e-9, vlm[-1] - vlm[0])
                # agreement of the digit fit with the VLM tick list: sample the
                # digit mapping at the VLM values and compare with the digits
                # actually read on this axis (positions are not re-used here;
                # we only need a scalar consistency score).
                # compare the digit mapping at the two plot edges with the
                # VLM axis range; a partial label read must not look like a
                # conflict, so evaluate at the box edges rather than at the
                # inlier extremes.
                fit = dig_diag.get('fit') or {}
                x0b, y0b, x1b, y1b = box
                a_, b_ = fit.get('a', 1), fit.get('b', 0)
                if side == 'x':
                    v_lo, v_hi = a_ * x0b + b_, a_ * x1b + b_
                else:
                    v_lo, v_hi = a_ * y1b + b_, a_ * y0b + b_
                v_lo, v_hi = min(v_lo, v_hi), max(v_lo, v_hi)
                rel = max(abs(v_lo - vlm[0]), abs(v_hi - vlm[-1])) / span
                if rel <= 0.25 or (fit.get('n', 0) < 5):
                    return None, 'digits_agree_vlm', dict(digits=dig_diag)
                return a_d, 'digits_ok', dict(digits=dig_diag)
    edges = ('low', 'high') if side in ('x', 'y') else ('low',)
    anchors = q = diag = None
    for edge in edges:
        anchors, q, diag = label_anchors(gray, box, tick_vals, side, edge)
        if anchors is not None:
            return anchors, q, diag
    label_diag = diag
    if allow_lattice:
        anchors2, q2, diag2 = calibrate_axis_lattice(gray, box, tick_vals, side)
        if anchors2 is not None:
            return anchors2, q2, dict(labels=label_diag, lattice=diag2)
        return None, q2, dict(labels=label_diag, lattice=diag2)
    return None, q, dict(labels=label_diag)


# ---------------------------------------------------------------- digit reader
def _digit_fit(pts, tol=2.0):
    """RANSAC linear fit value ~ position over (value, pos) pairs."""
    if len(pts) < 3:
        return None
    v = np.array([p[0] for p in pts], float)
    p = np.array([p[1] for p in pts], float)
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if abs(p[i] - p[j]) < 1e-6 or abs(v[i] - v[j]) < 1e-9:
                continue
            a = (v[j] - v[i]) / (p[j] - p[i])
            b = v[i] - a * p[i]
            resid = np.abs(v - (a * p + b))
            inl = resid <= tol
            k = int(inl.sum())
            if k < 3:
                continue
            if best is None or k > best[0]:
                best = (k, inl)
    if best is None:
        return None
    inl = best[1]
    a, b = np.polyfit(p[inl], v[inl], 1)
    resid = np.abs(v[inl] - (a * p[inl] + b))
    vv, pp = v[inl], p[inl]
    if len(np.unique(vv)) < 3:
        return None
    r = float(np.corrcoef(vv, pp)[0, 1])
    return dict(a=float(a), b=float(b), n=int(inl.sum()), r=abs(r),
                max_resid=float(resid.max()), vmin=float(vv.min()),
                vmax=float(vv.max()))


def calibrate_axis_digits(pdf_path, page_num, box, side, dpi=170, ocr_dpi=300):
    """Read tick labels with the glyph classifier and fit value ~ pixel."""
    try:
        import fitz
        import digit_ocr as D
    except Exception:
        return None, 'digits_unavailable', {}
    x0, y0, x1, y1 = [float(v) for v in box]
    k = 72.0 / dpi
    if side == 'y':
        rect = [(x0 - 30) * k, (y0 - 6) * k, (x0 - 0.5) * k, (y1 + 6) * k]
        off = (x0 - 30, y0 - 4)
        align = True
    else:
        rect = [(x0 - 10) * k, (y1 + 0.5) * k, (x1 + 10) * k, (y1 + 26) * k]
        off = (x0 - 10, y1 + 0.5)
        align = False
    try:
        doc = fitz.open(pdf_path)
        page = doc[page_num - 1]
        pix = page.get_pixmap(clip=fitz.Rect(*rect),
                              matrix=fitz.Matrix(ocr_dpi / 72, ocr_dpi / 72))
        import cv2
        strip = cv2.imdecode(np.frombuffer(pix.tobytes('png'), np.uint8),
                             cv2.IMREAD_COLOR)
        doc.close()
    except Exception as e:
        return None, 'digits_render_failed', dict(error=str(e))
    labels = D.read_strip(strip, side, align_right=align)
    scale = ocr_dpi / float(dpi)
    pts = []
    for v, pos, conf, margin in labels:
        pts.append((float(v), float(pos) / scale
                    + (off[1] if side == 'y' else off[0])))
    fit = _digit_fit(pts, tol=2.0)
    if not fit or fit['n'] < 3 or fit['max_resid'] > 2.0 or fit['r'] < 0.995:
        return None, 'digits_fit_failed', dict(n=len(pts), fit=fit)
    vals = [fit['vmin'], fit['vmax']]
    pmin = (vals[0] - fit['b']) / fit['a']
    pmax = (vals[1] - fit['b']) / fit['a']
    if side == 'x':
        if not (x0 - 30 <= pmin <= x1 + 30 and x0 - 30 <= pmax <= x1 + 30):
            return None, 'digits_out_of_box', dict(fit=fit)
    else:
        if not (y0 - 30 <= pmin <= y1 + 30 and y0 - 30 <= pmax <= y1 + 30):
            return None, 'digits_out_of_box', dict(fit=fit)
    a_, b_ = fit['a'], fit['b']
    if side == 'x':
        e_lo, e_hi = a_ * x0 + b_, a_ * x1 + b_
    else:
        e_lo, e_hi = a_ * y1 + b_, a_ * y0 + b_
    e_lo, e_hi = min(e_lo, e_hi), max(e_lo, e_hi)
    return ([[vals[0], float(pmin)], [vals[-1], float(pmax)]], 'digits_ok',
            dict(fit=fit, values=[vals[0], vals[-1]], edge=[e_lo, e_hi],
                 n_labels=len(pts)))
