# -*- coding: utf-8 -*-
"""Row-wise legend swatch sampling with a consistency gate.

The stock sampler looks for colour blobs in the left 30% column of the legend
box and maps rows to curves cyclically.  Here we segment the legend into rows
with the structural row model, locate the sample glyph left of each text run,
take the median colour inside that glyph, and only accept the result when it
is structurally and semantically consistent with the panel's curve list.
"""
import cv2
import numpy as np

from methanation_kg.vision.legend import verifier as LV


def _median_color(region, mask=None):
    if region.size == 0:
        return None
    px = region.reshape(-1, 3).astype(np.float32)
    if mask is not None and mask.any():
        px = px[mask.reshape(-1)]
    if len(px) == 0:
        return None
    return np.median(px, axis=0)


def row_swatches(img, legend_px):
    """[{cy, color, sample_box, text_x0}] for one legend box (absolute px)."""
    x0, y0, x1, y1 = [int(round(v)) for v in legend_px]
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 24 or y1 - y0 < 16:
        return []
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    rows, text_rows, ref_h = LV.component_rows(gray)
    out = []
    for r in text_rows:
        items = sorted(r['items'], key=lambda it: it[0])
        if len(items) < 2:
            continue
        xs = [it[0] for it in items]
        gaps = np.diff(xs)
        char_gap = float(np.median(gaps)) if len(gaps) else 0.0
        # the sample glyph is whatever sits left of the first wide gap
        split = None
        for i, g in enumerate(gaps):
            if g >= max(1.8 * char_gap, 0.02 * crop.shape[1]) and i < len(items) - 2:
                split = i
                break
        if split is None:
            continue
        glyph = items[:split + 1]
        gx0 = min(it[0] for it in glyph)
        gy0 = min(it[1] for it in glyph)
        gx1 = max(it[0] + it[2] for it in glyph)
        gy1 = max(it[1] + it[3] for it in glyph)
        if gx1 - gx0 < 3 or gy1 - gy0 < 3:
            continue
        reg = crop[gy0:gy1, gx0:gx1]
        ggray = gray[gy0:gy1, gx0:gx1]
        # ignore the white background; keep dark marks (black swatches count)
        mask = (ggray < 235).astype(np.uint8)
        color = _median_color(reg, mask)
        if color is None:
            continue
        out.append({'cy': r['cy'], 'color': color,
                    'sample_box': [x0 + gx0, y0 + gy0, x0 + gx1, y0 + gy1],
                    'text_x0': x0 + r['x0']})
    return out


def consistent_colors(img, frame, panel, legend_px, canon_fn,
                      max_row_factor=2.0):
    """Return {curve_name: bgr} or None when the sampling is not trustworthy."""
    sw = row_swatches(img, legend_px)
    curves = panel.get('curves', [])
    names = [c.get('name') for c in curves if c.get('name')]
    if not sw or not names:
        return None
    if len(sw) < len(names) or len(sw) > max_row_factor * len(names):
        return None
    # rows are top-to-bottom; map to curves in order (cyclic when the legend
    # is shared by several panels)
    colors = {}
    for i, name in enumerate(names):
        colors[name] = sw[i % len(sw)]['color']
    arr = np.array([colors[n] for n in names], dtype=float)
    # separability: two curves must not collapse onto the same colour unless
    # the VLM also describes them identically
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if np.linalg.norm(arr[i] - arr[j]) < 18:
                return None
    # semantic agreement with the VLM's coarse colour description
    agree = 0
    for c in curves:
        name = c.get('name')
        if name not in colors:
            continue
        try:
            canon = np.asarray(canon_fn(c.get('color', ''),
                                        c.get('color_category')), dtype=float)
        except Exception:
            continue
        if np.linalg.norm(canon - colors[name]) < 95:
            agree += 1
    if agree < max(1, int(0.6 * len(names))):
        return None
    return {k: [float(v) for v in val] for k, val in colors.items()}


def gate_colors(colors, panel, canon_fn, min_sep=18.0, max_dist=95.0,
                min_agree_frac=0.6):
    """Accept sampled swatch colours only when they are self-consistent and
    broadly agree with the VLM's coarse colour descriptions."""
    curves = panel.get('curves', [])
    names = [c.get('name') for c in curves if c.get('name')]
    if not colors or not names:
        return None
    if any(n not in colors for n in names):
        return None
    arr = {n: np.asarray(colors[n], dtype=float) for n in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if np.linalg.norm(arr[names[i]] - arr[names[j]]) < min_sep:
                return None
    agree = 0
    for c in curves:
        n = c.get('name')
        if n not in arr:
            continue
        try:
            canon = np.asarray(canon_fn(c.get('color', ''),
                                        c.get('color_category')), dtype=float)
        except Exception:
            continue
        if np.linalg.norm(canon - arr[n]) < max_dist:
            agree += 1
    if agree < max(1, int(min_agree_frac * len(names))):
        return None
    return colors


def row_ink_boxes(img, legend_px):
    """Tight per-row boxes (glyph + text) for masking only the legend ink."""
    x0, y0, x1, y1 = [int(round(v)) for v in legend_px]
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 24 or y1 - y0 < 16:
        return []
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    rows, text_rows, ref_h = LV.component_rows(gray)
    out = []
    for r in text_rows:
        # the colour sample sits left of the text and is often a separate
        # component, so a text-tight box leaves it outside (p37: star marker at
        # x=690 vs row box starting at 697).  Start every row at the legend's
        # left edge instead -- the glyph is always on that side.
        bx0 = 0
        by0 = min(it[1] for it in r['items'])
        bx1 = max(it[0] + it[2] for it in r['items'])
        by1 = max(it[1] + it[3] for it in r['items'])
        pad = 2
        out.append([x0 + bx0 - pad, y0 + by0 - pad,
                    x0 + bx1 + pad, y0 + by1 + pad])
    return out


def colors_from_patches(img, panel, patches, labels=None):
    """Sample one colour per detected swatch box (absolute px), row-ordered.

    patches: list of [x0,y0,x1,y1] for legend_patch predictions.
    Returns {curve_name: [b,g,r]} or None; caller applies gate_colors.
    """
    curves = [c for c in panel.get('curves', []) if c.get('name')]
    if not patches or not curves:
        return None
    rows = sorted(patches, key=lambda b: (b[1] + b[3]) / 2)
    if len(rows) != len(curves):
        # a strict row/curve match keeps colour-name pairing unambiguous;
        # mismatches fall back to the stock sampler
        return None
    h, w = img.shape[:2]
    colors = []
    for b in rows:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        patch = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        ink = gray < 235
        if int(ink.sum()) < 3:
            return None
        v = patch[ink].astype(np.float32)
        sat = v.max(axis=1) - v.min(axis=1)
        lum = v.mean(axis=1)
        # take the curve core, not the median of the whole swatch: anti-
        # aliased edges and background pull a median towards washed-out grey
        if float(np.median(sat)) < 35:
            sel = lum <= np.percentile(lum, 15)
        else:
            sel = sat >= np.percentile(sat, 70)
        core = v[sel].mean(axis=0) if sel.any() else v.mean(axis=0)
        colors.append([float(x) for x in core])
    out = {}
    for i, c in enumerate(curves):
        out[c['name']] = colors[i % len(colors)]
    return out
