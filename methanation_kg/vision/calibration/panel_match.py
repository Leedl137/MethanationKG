# -*- coding: utf-8 -*-
"""Assign VLM panels to detected frames by x-axis evidence, not reading order.

The zip(panels, frames) assumption breaks when a page contains a non-performance
figure (UV-vis, XRD) before the performance panels: every panel shifts by one.
We read each frame's x-axis labels (digits), compare with the panel's tick list,
and use a Hungarian assignment with a rejection threshold.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), '_cv_precision'))


def _x_evidence(pdf, page, frame, img):
    import cv2
    from methanation_kg.vision.calibration import tick_axes as A
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    inner, _ = A.inner_plot_box(gray, frame)
    box = inner or frame
    anchors, q, diag = A.calibrate_axis_digits(pdf, page, box, 'x')
    if anchors:
        vals = sorted(float(a[0]) for a in anchors)
        return dict(kind='digits', lo=vals[0], hi=vals[-1])
    labels = A._group_labels(A._label_boxes(gray, box, 'x', 'low'), 'x')
    return dict(kind='count', n=len(labels))


def assign(panels, frames, pdf, page, img, max_cost=0.35):
    """Order-preserving greedy assignment.

    Frames are already in reading order. For each panel (in order), take the
    earliest unused frame whose x-axis evidence is compatible. This keeps
    panel a/b/c aligned with the first matching subplots and skips a preceding
    UV-vis/XRD figure that has a different x range.
    """
    ev = [_x_evidence(pdf, page, f, img) for f in frames]
    used = set()
    out = []
    for i, pa in enumerate(panels):
        ticks = [float(v) for v in (pa.get('x_ticks') or [])]
        if len(ticks) < 2:
            continue
        span = max(1e-9, ticks[-1] - ticks[0])
        best = None
        for j, e in enumerate(ev):
            if j in used:
                continue
            if e['kind'] == 'digits':
                c = (abs(e['lo'] - ticks[0]) + abs(e['hi'] - ticks[-1])) / span
            else:
                c = abs(e['n'] - len(ticks)) / max(1, len(ticks))
            if c <= max_cost:
                best = (j, float(c))
                break
        if best is not None:
            used.add(best[0])
            out.append((i, best[0], best[1]))
    return out, None, ev
