# -*- coding: utf-8 -*-
"""Structural legend verifier (v3).

A legend is a vertical stack of rows, each row = [sample glyph][gap][text].
Components are grouped into rows, then row count, pitch regularity, left-margin
regularity, sample-glyph presence and text density are scored by a small
logistic model fitted on annotated legend boxes.

verify(img, box) -> (ok, score, features)
"""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get('LEGEND_VERIFIER_MODEL') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'models', 'verifier_v3_model.json')
DEFAULT_THR = 0.70

FEATS = ['n_comp_rows', 'pitch_cv', 'margin_mad', 'sample_frac', 'row_gap',
         'dark', 'even', 'fill', 'row_span', 'char_frac']

_MODEL = None


def read_image(path):
    """cv2.imread fails on non-ASCII Windows paths; go through imdecode."""
    p = str(path)
    if not os.path.exists(p):
        return None
    buf = np.fromfile(p, dtype=np.uint8)
    return None if buf.size == 0 else cv2.imdecode(buf, cv2.IMREAD_COLOR)


def component_rows(gray):
    h, w = gray.shape[:2]
    bw = (gray < 150).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < 6 or ch > 0.25 * h or cw > 0.5 * w:
            continue
        comps.append((x, y, cw, ch, area))
    if not comps:
        return [], [], 1.0
    ref_h = float(np.median([c[3] for c in comps]))
    comps.sort(key=lambda c: (c[1] + c[3] / 2))
    rows = []
    for x, y, cw, ch, area in comps:
        cy = y + ch / 2
        placed = False
        for r in rows:
            if abs(cy - r['cy']) <= 0.55 * max(ref_h, 4):
                r['items'].append((x, y, cw, ch))
                r['cy'] = float(np.mean([it[1] + it[3] / 2
                                         for it in r['items']]))
                placed = True
                break
        if not placed:
            rows.append({'cy': cy, 'items': [(x, y, cw, ch)]})
    out = []
    for r in rows:
        items = r['items']
        out.append({'cy': r['cy'], 'n': len(items),
                    'x0': min(it[0] for it in items),
                    'x1': max(it[0] + it[2] for it in items),
                    'items': items,
                    'h': float(np.median([it[3] for it in items]))})
    out.sort(key=lambda r: r['cy'])
    text_rows = [r for r in out if r['n'] >= 3]
    return out, text_rows, ref_h


def features(gray):
    h, w = gray.shape[:2]
    rows, text_rows, ref_h = component_rows(gray)
    f = {'h': h, 'w': w, 'n_comp_rows': len(text_rows),
         'dark': float((gray < 150).mean())}
    if len(text_rows) < 2:
        f.update(pitch_cv=1.0, margin_mad=1.0, sample_frac=0.0, row_gap=0.0,
                 even=0.0, fill=0.0, row_span=0.0, char_frac=0.0)
        return f
    cys = np.array([r['cy'] for r in text_rows])
    x0s = np.array([r['x0'] for r in text_rows], dtype=float)
    d = np.diff(cys)
    pitch = float(np.median(d)) if len(d) else 0.0
    f['pitch_cv'] = float(d.std() / max(pitch, 1e-6))
    f['margin_mad'] = float(np.median(np.abs(x0s - np.median(x0s))) / w)
    have = 0
    for r in text_rows:
        xs = sorted(it[0] for it in r['items'])
        if len(xs) < 3:
            continue
        gaps = np.diff(xs)
        char_gap = float(np.median(gaps)) if len(gaps) else 0.0
        left_gap = float(gaps[0])
        if left_gap >= max(1.8 * char_gap, 0.02 * w) and left_gap <= 0.3 * w:
            have += 1
    f['sample_frac'] = have / len(text_rows)
    f['row_gap'] = float(pitch / max(ref_h, 1e-6))
    f['even'] = float(1.0 / (1.0 + f['pitch_cv']))
    f['fill'] = float(len(text_rows) * ref_h / max(h, 1))
    f['row_span'] = float((cys[-1] - cys[0]) / max(h, 1))
    chars = sum(1 for r in rows for it in r['items'] if it[3] <= 1.6 * ref_h)
    tot = sum(len(r['items']) for r in rows)
    f['char_frac'] = chars / max(tot, 1)
    return f


def vector(f):
    return [float(f.get(k, 0.0)) for k in FEATS]


def load_model(path=MODEL_PATH):
    global _MODEL
    if _MODEL is None:
        with open(path, encoding='utf-8') as fh:
            m = json.load(fh)
        _MODEL = {
            'w': np.array([m['weights'][k] for k in FEATS], dtype=float),
            'b': float(m['bias']),
            'mu': np.array(m['mu'], dtype=float),
            'sd': np.array(m['sd'], dtype=float),
        }
    return _MODEL


def score(gray, model=None):
    m = model or load_model()
    f = features(gray)
    z = (np.array(vector(f)) - m['mu']) / m['sd']
    return float(1 / (1 + np.exp(-(z @ m['w'] + m['b'])))), f


def verify(img, box, thr=None, model=None):
    thr = DEFAULT_THR if thr is None else thr
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 24 or y1 - y0 < 16:
        return False, 0.0, {}
    crop = img[y0:y1, x0:x1]
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    s, f = score(gray, model)
    return bool(s >= thr), s, f


def _longest_run(row, max_gap=2):
    best = cur = gap = 0
    for v in row:
        if v:
            cur += 1
            gap = 0
            best = max(best, cur)
        else:
            gap += 1
            if gap > max_gap:
                cur = 0
                gap = 0
    return best


def inline_features(img, box):
    """Spectrum-overlap evidence: inline labels sit on their curves."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    H, W = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = img[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ink = (gray < 205).astype(np.uint8)
    runs = np.array([_longest_run(ink[r]) for r in range(h)], dtype=float)
    reg = crop.astype(np.float32)
    sat = reg.max(axis=2) - reg.min(axis=2)
    colored = ((sat > 45) & (reg.max(axis=2) > 60)).astype(np.uint8)

    def crossings(col):
        col = (col < 205).astype(np.uint8)
        d = np.diff(np.concatenate([[0], col, [0]]))
        return int((d == 1).sum())

    return {
        'long_run_ratio': float(runs.max() / w),
        'rows_long_frac': float((runs > 0.6 * w).mean()),
        'colored_frac': float(colored.mean()),
        'border_cross': crossings(gray[:, 0]) + crossings(gray[:, -1]),
        'ink_frac': float(ink.mean()),
    }


def looks_inline(img, box):
    """True when the box lies on top of plotted curves (not a real legend).

    Thresholds calibrated on 178 annotated legend boxes: 5/178 (2.8%) of true
    legends are rejected, versus the stacked-spectra inline labels that this
    rule is meant to catch.
    """
    f = inline_features(img, box)
    if f is None:
        return False
    return (f['rows_long_frac'] > 0.08 or f['border_cross'] > 10
            or f['colored_frac'] > 0.25)
