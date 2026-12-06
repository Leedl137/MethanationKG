# -*- coding: utf-8 -*-
"""YOLO legend-region detector with structural verification.

detect(panel_bgr) -> list of dicts {box, score, verified, n_text, n_mark}
verify() rejects axis-title / annotation boxes that contain no legend rows.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DEFAULT_WEIGHTS = os.path.join(ROOT, '_compare', 'yolo_legend', 'runs',
                               'final_v2', 'weights', 'best.pt')


def _text_lines(gray):
    """Cheap text-run detector (thin components grouped horizontally)."""
    bw = (gray < 140).astype(np.uint8)
    dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4 or h > 30 or w > 45:
            continue
        thick = float(dist[lab == i].max())
        if thick <= 3.0:
            comps.append((x, y, w, h))
    comps.sort(key=lambda c: (c[1], c[0]))
    lines = []
    for x, y, w, h in comps:
        placed = False
        for ln in lines:
            if abs((y + h / 2) - ln['cy']) <= 0.5 * max(h, ln['h']) and \
                    -1 <= x - ln['x1'] <= 8:
                ln['x1'] = max(ln['x1'], x + w)
                ln['n'] += 1
                placed = True
                break
        if not placed:
            lines.append({'x0': x, 'x1': x + w, 'cy': y + h / 2,
                          'h': h, 'n': 1})
    return [ln for ln in lines if ln['n'] >= 2 and ln['x1'] - ln['x0'] >= 8]


def _markers(gray):
    bw = (gray < 145).astype(np.uint8)
    dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    cnts, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    child = set()
    if hier is not None:
        for i in range(len(cnts)):
            if hier[0][i][3] != -1:
                child.add(hier[0][i][3])
    out = 0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (6 <= w <= 26 and 6 <= h <= 26):
            continue
        thick = float(dist[lab == i].max())
        if thick >= 3.0 or i in child:
            out += 1
    return out


def _rows_with_samples(gray):
    """Count rows that have a text line plus a sample to its left."""
    bw = (gray < 145).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 4 or h > 22 or w > 45:
            continue
        comps.append((x, y, w, h))
    lines = _text_lines(gray)
    rows = 0
    text_x0 = []
    sample_x = []
    for ln in lines:
        for x, y, w, h in comps:
            cy = y + h / 2
            if abs(cy - ln['cy']) <= 8 and 2 <= ln['x0'] - (x + w) <= 40:
                rows += 1
                text_x0.append(ln['x0'])
                sample_x.append(x + w)
                break
    aligned = (len(text_x0) >= 2
               and float(np.std(text_x0)) <= 8.0
               and float(np.std(sample_x)) <= 10.0)
    return rows, len(lines), aligned


def verify_legend(img, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 - x0 < 20 or y1 - y0 < 12:
        return False, 0, 0
    crop = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    rows, nlines, aligned = _rows_with_samples(gray)
    ok = rows >= 2 and aligned
    return ok, rows, nlines


def verify_legend_v3(img, box, thr=None):
    """Learned structural verifier: legend row stack, not line alignment."""
    from methanation_kg.vision.legend import verifier as LV
    return LV.verify(img, box, thr=thr)


class LegendDetector:
    def __init__(self, weights=DEFAULT_WEIGHTS, imgsz=None, conf=0.25,
                 device=0):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz = int(imgsz or os.environ.get('YOLO_LEGEND_IMGSZ', 640))
        self.conf = conf
        self.device = device
        self.thr = float(os.environ.get('YOLO_LEGEND_VERIFY_THR', 0.70))
        self.verifier = os.environ.get('YOLO_LEGEND_VERIFY', 'v3')
        self.names = self.model.names

    def detect(self, img, verify=True):
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf,
                               device=self.device, verbose=False)[0]
        out = []
        for i, b in enumerate(r.boxes.xyxy.cpu().numpy()):
            box = [float(v) for v in b]
            score = float(r.boxes.conf[i])
            cname = self.names.get(int(r.boxes.cls[i]), 'legend')
            if cname != 'legend':
                out.append({'box': box, 'verified': False, 'n_text': 0,
                            'n_mark': 0, 'score': score, 'verify_score': 0.0,
                            'inline_reject': False, 'cls': cname})
                continue
            vt = 0.0
            nrows = 0
            inline = False
            if not verify:
                ok = True
            elif self.verifier == 'v3':
                ok, vt, feats = verify_legend_v3(img, box, thr=self.thr)
                nrows = int(feats.get('n_comp_rows', 0)) if feats else 0
                if ok:
                    from methanation_kg.vision.legend import verifier as LV
                    if LV.looks_inline(img, box):
                        ok = False
                        inline = True
            else:
                ok, nrows, _ = verify_legend(img, box)
            out.append({'box': box, 'verified': bool(ok), 'n_text': nrows,
                        'n_mark': 0, 'score': score,
                        'verify_score': round(vt, 3),
                        'inline_reject': inline, 'cls': 'legend'})
        return out
