#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""extract_one.py — one-click extraction of temperature-resolved performance data
from a single catalysis paper PDF.

Usage:
    python extract_one.py paper.pdf -o out_dir
    python extract_one.py paper.pdf --pages 7,9 --dpi 300
    python extract_one.py paper.pdf --max-pages 12

Outputs (in out_dir):
    records.csv     one row per (catalyst, temperature, metric)
    curves.csv      long-format series points
    metadata.json   paper-level metadata and run configuration
    qa_report.json  per-page status, confidence and physics checks
    run.log         verbose pipeline log

The digitizer is the same code path used to build the corpus; this entry point
only adds page selection, error isolation, schema normalization and QA export.
"""
import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


# ---------------------------------------------------------------------------
# VLM client configuration (environment first; legacy module constants fallback)
# ---------------------------------------------------------------------------
def configure_client():
    from methanation_kg.vision import vlm_digitizer as D
    from openai import OpenAI

    key = os.environ.get('ARK_API_KEY')
    endpoint = os.environ.get('ARK_ENDPOINT')
    base_url = os.environ.get('ARK_BASE_URL')
    legacy = False
    if not key:
        key = getattr(D, 'API_KEY', None)
        legacy = True
    endpoint = endpoint or getattr(D, 'ENDPOINT', None)
    base_url = base_url or getattr(D, 'BASE_URL', None)
    if not key or not endpoint or not base_url:
        raise RuntimeError(
            'Set ARK_API_KEY / ARK_ENDPOINT / ARK_BASE_URL before running.')
    D.client = OpenAI(api_key=key, base_url=base_url, timeout=180)
    install_matcher_fix(D)
    return D, {'legacy_key_fallback': legacy, 'endpoint': endpoint,
               'base_url': base_url}


def install_matcher_fix(D):
    """Bridge the key names used by the core matcher and the page loop.

    The core matcher returns ``catalyst_name`` / ``data_type`` and does not
    attach VLM anchor values, while ``digitize_page`` reads
    ``matched_catalyst`` / ``matched_data_type`` / ``matched_approx_values``.
    Without this bridge every record is labelled 'unknown'. The wrapper also
    de-duplicates position-matched curves, which otherwise emit extra copies.
    """
    original = D.match_curves_to_vlm_v6

    def patched(extracted, vlm_curves, panel_label=''):
        matches = original(extracted, vlm_curves, panel_label)
        anchors = {}
        for vc in vlm_curves:
            name = vc.get('catalyst') or vc.get('cat') or ''
            anchors[(name, vc.get('data_type'))] = vc.get('approx_values', [])
        best = {}
        for m in matches:
            name = m.get('catalyst_name') or m.get('cat') or 'unknown'
            dtype = m.get('data_type') or 'unknown'
            m['matched_catalyst'] = name
            m['matched_data_type'] = dtype
            m['matched_approx_values'] = anchors.get((name, dtype), [])
            key = (name, dtype)
            if key in best:
                best[key]['pixels'].extend(m.get('pixels', []))
            else:
                best[key] = m
        return list(best.values())[:len(vlm_curves)]

    D.match_curves_to_vlm_v6 = patched


PERF_TYPES = {'CO2_conversion', 'CH4_selectivity', 'CH4_yield',
              'CO_selectivity', 'CO_yield'}


def detect_axis_frames(img, min_area_ratio=0.02, max_area_ratio=0.45):
    """Detect axis boxes (one per panel). Returns (x0, y0, x1, y1)."""
    frames = _detect_frames_thr(img, None, min_area_ratio, max_area_ratio)
    if not frames:
        frames = _detect_frames_thr(img, 235, min_area_ratio, max_area_ratio)
    return frames


def _detect_frames_thr(img, thr, min_area_ratio, max_area_ratio):
    import cv2
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if thr is None:
        _, bw = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 40), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 40)))
    grid = cv2.add(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk),
                   cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk))
    grid = cv2.dilate(grid, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(grid, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    page_area = h * w
    frames = []
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        if not (page_area * min_area_ratio <= area
                <= page_area * max_area_ratio):
            continue
        if not (0.35 <= ww / max(1, hh) <= 3.2):
            continue
        sub = grid[y:y + hh, x:x + ww]
        if sub.size == 0:
            continue
        pad = 2
        sides = (sub[:pad + 1, :].mean(), sub[-pad - 1:, :].mean(),
                 sub[:, :pad + 1].mean(), sub[:, -pad - 1:].mean())
        if sum(1 for s in sides if s / 255 >= 0.10) < 1:
            continue
        frames.append((x, y, x + ww, y + hh))
    frames.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    kept = []
    for b in frames:
        if not any(_iou(b, k) > 0.5 for k in kept):
            kept.append(b)
    kept.sort(key=lambda b: (round((b[1] + b[3]) / 2 / 60), b[0]))
    return kept


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = ((a[2] - a[0]) * (a[3] - a[1]) +
             (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / max(1, union)


def digitize_page_frames(D, img, vlm, frames, paper_id, page_num):
    """Run CV extraction inside each detected axis box (one panel per box)."""
    records = []
    panels = vlm.get('subpanels', [])
    for sp, box in zip(panels, frames):
        label = sp.get('label', '?')
        curves = sp.get('curves') or []
        if not curves:
            continue
        for c in curves:
            c['data_type'] = D._normalize_data_type(c.get('data_type', ''))
        if not any(c.get('data_type') in PERF_TYPES for c in curves):
            continue
        xa, ya = sp.get('x_axis') or {}, sp.get('y_axis') or {}
        if xa.get('min') is None or xa.get('max') is None:
            continue
        if ya.get('min') is None or ya.get('max') is None:
            continue
        x_range = (float(xa['min']), float(xa['max']))
        y_range = (float(ya['min']), float(ya['max']))
        xlabel = str(xa.get('label', '')).lower()
        if any(k in xlabel for k in ('1000/', 'space', 'ghsv', 'time',
                                     'cycle', 'flow')):
            continue
        if not any(k in xlabel for k in ('temp', '°c', '℃', 'celsius')):
            continue
        if 'K' in str(xa.get('unit', '')).upper() and \
                'C' not in str(xa.get('unit', '')).upper():
            x_range = (x_range[0] - 273.15, x_range[1] - 273.15)
        if not (50 <= x_range[0] < x_range[1] <= 950):
            continue
        x0, y0, x1, y1 = box
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        fg = D.remove_grid_and_axes(crop)
        seeds = D.vlm_guided_color_seeding(curves)
        extracted = D.extract_curves_v6(crop, fg, seeds, label)
        matched = D.match_curves_to_vlm_v6(extracted, curves, label)
        dominant = None
        ylabel = str((sp.get('y_axis') or {}).get('label', '')).lower()
        ylabel = (ylabel.replace('₄', '4').replace('₂', '2')
                  .replace('₃', '3').replace('₁', '1'))
        if 'conversion' in ylabel:
            dominant = 'CO2_conversion'
        elif 'ch4' in ylabel and ('select' in ylabel or 's(ch4)' in ylabel):
            dominant = 'CH4_selectivity'
        elif 'ch4' in ylabel and 'yield' in ylabel:
            dominant = 'CH4_yield'
        elif 'co' in ylabel and 'select' in ylabel:
            dominant = 'CO_selectivity'
        perf_curves = [c for c in curves if c.get('data_type') in PERF_TYPES]
        if dominant is None and len(curves) >= 3 and perf_curves:
            counts = {}
            for c in perf_curves:
                counts[c['data_type']] = counts.get(c['data_type'], 0) + 1
            dom, n = max(counts.items(), key=lambda kv: kv[1])
            if n / len(curves) >= 0.6:
                dominant = dom
        if dominant:
            for m in matched:
                if (m.get('matched_data_type') in PERF_TYPES
                        and m['matched_data_type'] != dominant):
                    m['matched_data_type'] = dominant
                    m['type_coerced'] = True
        h, w = crop.shape[:2]
        for m in matched:
            dtype = m.get('matched_data_type', 'unknown')
            if dtype not in PERF_TYPES:
                continue
            catalyst = m.get('matched_catalyst', 'unknown')
            anchors = m.get('matched_approx_values', [])
            pts = D.pixels_to_data(m.get('pixels', []), (0, 0, w, h),
                                   x_range, y_range)
            binned = D.clean_and_bin(pts, bin_size=10)
            if not binned:
                continue
            validation = D.cross_validate(binned, anchors, dtype, catalyst,
                                          x_range=x_range, panel_label=label)
            corrected = validation['data_type_corrected']
            if m.get('type_coerced') and dominant:
                corrected = dominant
            for xv, yv in binned:
                rec = {'paper_id': paper_id, 'page_num': page_num,
                       'catalyst_name': catalyst, 'temperature_c': xv,
                       'source': 'cv_frames', 'subpanel': label,
                       'data_type': corrected,
                       'data_type_original': dtype,
                       'type_coerced': bool(m.get('type_coerced')),
                       'curve_color': m.get('color_category', ''),
                       'marker_shape': m.get('detected_marker', ''),
                       'confidence': validation['confidence'],
                       'data_type_corrected': corrected,
                       'vlm_approx_values': anchors}
                if 'conv' in corrected.lower():
                    rec['co2_conversion_percent'] = yv
                elif corrected == 'CH4_selectivity':
                    rec['ch4_selectivity_percent'] = yv
                elif corrected == 'CH4_yield':
                    rec['ch4_yield_percent'] = yv
                elif corrected == 'CO_selectivity':
                    rec['co_selectivity_percent'] = yv
                elif corrected == 'CO_yield':
                    rec['co_yield_percent'] = yv
                else:
                    rec['value_percent'] = yv
                records.append(rec)
    return records




# ---------------------------------------------------------------------------
# PDF helpers (PyMuPDF; no poppler dependency)
# ---------------------------------------------------------------------------
def open_pdf(path):
    import fitz
    return fitz.open(path)


def render_page(doc, page_index, dpi):
    import cv2
    page = doc[page_index]
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8)
    img = img.reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    import base64
    return img, base64.b64encode(buf.tobytes()).decode('ascii')


def page_text(doc, page_index):
    try:
        return doc[page_index].get_text('text') or ''
    except Exception:
        return ''


def candidate_pages(doc, explicit, max_pages, all_pages=False):
    if explicit:
        return [p - 1 for p in explicit]
    n = doc.page_count
    if max_pages:
        n = min(n, max_pages)
    if all_pages:
        return [i for i in range(n) if doc[i].get_images()] or list(range(n))
    picked = []
    for i in range(n):
        text = page_text(doc, i).lower()
        has_fig = bool(doc[i].get_images())
        has_perf = any(k in text for k in (
            'conversion', 'selectivity', 'yield', 'methanation',
            'figure', 'fig.', '转化率', '选择性'))
        if has_fig and has_perf:
            picked.append(i)
    return picked or list(range(n))


def paper_metadata(doc, pdf_path):
    meta = doc.metadata or {}
    title = (meta.get('title') or '').strip()
    first = page_text(doc, 0)[:4000]
    if not title:
        for line in first.splitlines():
            line = line.strip()
            if len(line) > 25 and not line.lower().startswith(('http', 'doi')):
                title = line
                break
    doi = ''
    m = re.search(r'10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', first)
    if m:
        doi = m.group(0).rstrip('.,;)')
    return {'title': title, 'doi': doi,
            'pdf': os.path.basename(pdf_path),
            'pdf_sha256': hashlib.sha256(open(pdf_path, 'rb').read()).hexdigest()}


# ---------------------------------------------------------------------------
# Physics sanity checks
# ---------------------------------------------------------------------------
def physics_flags(rec):
    flags = []
    x = rec.get('co2_conversion_percent')
    s = rec.get('ch4_selectivity_percent')
    t = rec.get('temperature_c')
    if x is not None and x > 100:
        flags.append('X_over100')
    if s is not None and s > 100:
        flags.append('S_over100')
    if t is not None and not (50 <= t <= 900):
        flags.append('T_out_of_range')
    return flags


# ---------------------------------------------------------------------------
# Record normalization
# ---------------------------------------------------------------------------
METRIC_COLUMNS = {
    'CO2_conversion': 'co2_conversion_percent',
    'CH4_selectivity': 'ch4_selectivity_percent',
    'CH4_yield': 'ch4_yield_percent',
    'CO_selectivity': 'co_selectivity_percent',
    'CO_yield': 'co_yield_percent',
}


def normalize_record(rec, meta, page_num):
    dtype = rec.get('data_type_corrected') or rec.get('data_type') or ''
    if not dtype:
        for key, name in (('co2_conversion_percent', 'CO2_conversion'),
                          ('ch4_selectivity_percent', 'CH4_selectivity'),
                          ('ch4_yield_percent', 'CH4_yield'),
                          ('co_selectivity_percent', 'CO_selectivity'),
                          ('co_yield_percent', 'CO_yield')):
            if rec.get(key) is not None:
                dtype = name
                break
    col = METRIC_COLUMNS.get(dtype, 'value_percent')
    value = rec.get(col)
    confidence = rec.get('confidence')
    if not confidence:
        q = str(rec.get('calib_quality') or '').lower()
        confidence = ('high' if q in ('ok', 'label_ok', 'lattice_ok',
                                      'digits_ok', 'digits_agree_vlm')
                      else 'low' if q == 'fallback'
                      else 'medium')
    out = {
        'doi': meta['doi'],
        'title': meta['title'],
        'page': page_num,
        'panel': rec.get('subpanel', ''),
        'catalyst': rec.get('catalyst_name', 'unknown'),
        'temperature_c': rec.get('temperature_c'),
        'metric': dtype,
        'value_percent': value,
        'confidence': confidence,
        'curve_color': rec.get('curve_color', ''),
        'marker': rec.get('marker_shape', ''),
        'source': rec.get('source', 'cv'),
    }
    flags = []
    if rec.get('type_coerced'):
        flags.append('panel_type_coerced')
    flags.extend(physics_flags(
        {'co2_conversion_percent': rec.get('co2_conversion_percent'),
         'ch4_selectivity_percent': rec.get('ch4_selectivity_percent'),
         'temperature_c': rec.get('temperature_c')}))
    out['quality_flag'] = ';'.join(dict.fromkeys(flags))
    return out


def _infer_dtype(r):
    dtype = r.get('data_type_corrected') or r.get('data_type') or ''
    if dtype:
        return dtype
    for key, name in (('co2_conversion_percent', 'CO2_conversion'),
                      ('ch4_selectivity_percent', 'CH4_selectivity'),
                      ('ch4_yield_percent', 'CH4_yield'),
                      ('co_selectivity_percent', 'CO_selectivity'),
                      ('co_yield_percent', 'CO_yield')):
        if r.get(key) is not None:
            return name
    return ''


def _record_value(r):
    dtype = _infer_dtype(r)
    col = METRIC_COLUMNS.get(dtype)
    if col:
        return r.get(col)
    return r.get('value_percent')


def series_consistency(raw_records):
    """Compare each CV series against the VLM anchor values on the same panel."""
    groups = {}
    for r in raw_records:
        key = (r.get('page_num'), r.get('subpanel'),
               r.get('catalyst_name'), _infer_dtype(r))
        groups.setdefault(key, []).append(r)
    checks = []
    for (page, panel, cat, dtype), recs in groups.items():
        pts = sorted((r.get('temperature_c'), _record_value(r))
                     for r in recs
                     if r.get('temperature_c') is not None
                     and _record_value(r) is not None)
        anchors = {}
        for r in recs:
            for a in (r.get('vlm_approx_values') or []):
                ax, ay = a.get('temp_c'), a.get('value_percent')
                if ax is not None and ay is not None:
                    anchors[(ax, ay)] = {'temp_c': ax, 'value_percent': ay}
        anchors = list(anchors.values())
        mae = None
        if len(pts) >= 2 and anchors:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            errs = []
            for a in anchors:
                ax, ay = a.get('temp_c'), a.get('value_percent')
                if ax is None or ay is None or not (min(xs) <= ax <= max(xs)):
                    continue
                for i in range(len(xs) - 1):
                    if xs[i] <= ax <= xs[i + 1]:
                        ratio = (ax - xs[i]) / max(1e-6, xs[i + 1] - xs[i])
                        pred = ys[i] + ratio * (ys[i + 1] - ys[i])
                        errs.append(abs(pred - ay))
                        break
            if errs:
                mae = round(float(np.mean(errs)), 2)
        flags = []
        if len(pts) < 5:
            flags.append('sparse_series')
        if mae is not None and mae > 20:
            flags.append('cv_vlm_mismatch')
        bad = sum(1 for _, v in pts if v is None or v < 0 or v > 100)
        if pts and bad / len(pts) > 0.05:
            flags.append('out_of_range_values')
        checks.append({'page': page, 'panel': panel, 'catalyst': cat,
                       'metric': dtype, 'n_points': len(pts),
                       'n_anchors': len(anchors), 'cv_vlm_mae': mae,
                       'out_of_range': bad, 'flags': flags})
    return checks


def engine_score(recs):
    """Rank an engine's output by validated series count, then median MAE."""
    if not recs:
        return (-1, -1e9)
    checks = series_consistency(recs)
    ok = sum(1 for c in checks if not c['flags'])
    maes = [c['cv_vlm_mae'] for c in checks if c['cv_vlm_mae'] is not None]
    med = float(np.median(maes)) if maes else 999.0
    return (ok, -med)


def vlm_fallback_records(raw, meta, accepted_keys):
    """Emit VLM anchor points for series that the CV pass could not validate."""
    panel_counts = {}
    for r in raw:
        key = (r.get('page_num'), r.get('subpanel'))
        metric = _infer_dtype(r)
        if metric:
            panel_counts.setdefault(key, {})
            panel_counts[key][metric] = panel_counts[key].get(metric, 0) + 1

    def panel_metric(page, panel, fallback):
        counts = panel_counts.get((page, panel), {})
        total = sum(counts.values())
        if counts and total:
            dom, n = max(counts.items(), key=lambda kv: kv[1])
            if n / total >= 0.6:
                return dom
        return fallback

    anchors = {}
    for r in raw:
        key = (r.get('page_num'), r.get('subpanel'),
               r.get('catalyst_name'), _infer_dtype(r))
        for a in (r.get('vlm_approx_values') or []):
            t, v = a.get('temp_c'), a.get('value_percent')
            if t is None or v is None:
                continue
            anchors.setdefault(key, {})[float(t)] = float(v)
    out = []
    for (page, panel, cat, metric), vals in anchors.items():
        metric = panel_metric(page, panel, metric)
        if not metric:
            continue
        if (page, panel, cat, metric) in accepted_keys:
            continue
        for t, v in sorted(vals.items()):
            flags = ['vlm_anchor_only']
            flags.extend(physics_flags({
                'co2_conversion_percent': v if 'CO2' in metric else None,
                'ch4_selectivity_percent': v if 'CH4_selectivity' in metric else None,
                'temperature_c': t}))
            out.append({
                'doi': meta['doi'], 'title': meta['title'], 'page': page,
                'panel': panel, 'catalyst': cat, 'temperature_c': t,
                'metric': metric, 'value_percent': v,
                'confidence': 'medium', 'curve_color': '',
                'marker': '', 'source': 'vlm',
                'quality_flag': ';'.join(dict.fromkeys(flags)),
            })
    return out


def write_csv(path, rows, columns):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pdf', nargs='?', default=None)
    ap.add_argument('-o', '--out', default=None)
    ap.add_argument('--pages', default='',
                    help='comma-separated 1-based page numbers')
    ap.add_argument('--max-pages', type=int, default=0)
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--reuse-raw', action='store_true',
                    help='reuse raw_records.json from a previous run')
    ap.add_argument('--reuse-vlm', action='store_true',
                    help='reuse cached VLM page maps (no API calls)')
    ap.add_argument('--all-pages', action='store_true',
                    help='process every page with a figure (ignore keywords)')
    ap.add_argument('--batch', default=None,
                    help='directory of PDFs; run each into <out>/<stem>')
    ap.add_argument('--no-legend', action='store_true',
                    help='disable the YOLO legend detector (default: enabled)')
    ap.add_argument('--engine', choices=('v11', 'auto', 'frames'),
                    default='v11',
                    help='digitizer engine; v11 (default) falls back to frames '
                         'only when it returns no records')
    args = ap.parse_args()
    # legend detection is part of the default agent pipeline now: it lifts
    # recovered series on the fixed regression set and the gate keeps it safe
    if args.no_legend:
        os.environ.pop('USE_YOLO_LEGEND', None)
    else:
        os.environ['USE_YOLO_LEGEND'] = '1'

    if args.batch:
        import glob
        pdfs = sorted(glob.glob(os.path.join(args.batch, '*.pdf')))
        base_out = args.out or os.path.join(ROOT, 'extract_out')
        os.makedirs(base_out, exist_ok=True)
        rows = []
        for pdf in pdfs:
            stem = os.path.splitext(os.path.basename(pdf))[0][:60]
            out_dir = os.path.join(base_out, stem)
            cmd = [sys.executable, os.path.abspath(__file__), pdf,
                   '-o', out_dir, '--dpi', str(args.dpi),
                   '--engine', args.engine]
            if args.all_pages:
                cmd.append('--all-pages')
            if args.no_legend:
                cmd.append('--no-legend')
            if args.reuse_vlm:
                cmd.append('--reuse-vlm')
            if args.max_pages:
                cmd += ['--max-pages', str(args.max_pages)]
            print(f'[batch] {stem}', flush=True)
            subprocess.run(cmd)
            qa_p = os.path.join(out_dir, 'qa_report.json')
            row = {'pdf': os.path.basename(pdf), 'out': out_dir}
            if os.path.exists(qa_p):
                qa = json.load(open(qa_p, encoding='utf-8'))
                checks = qa.get('series_checks', [])
                maes = [c['cv_vlm_mae'] for c in checks
                        if c.get('cv_vlm_mae') is not None]
                row.update(records=qa.get('records'),
                           series=qa.get('series'),
                           ok_series=sum(1 for c in checks
                                         if not c.get('flags')),
                           median_mae=round(sorted(maes)[len(maes) // 2], 2)
                           if maes else None,
                           warnings=qa.get('warnings'))
            rows.append(row)
        tot = sum(r.get('records') or 0 for r in rows)
        print(f'[batch] done: {len(rows)} papers, {tot} records', flush=True)
        return
    pdf = os.path.abspath(args.pdf)
    stem = os.path.splitext(os.path.basename(pdf))[0][:60]
    out_dir = args.out or os.path.join(ROOT, 'extract_out', stem)
    os.makedirs(out_dir, exist_ok=True)

    D, client_info = configure_client()
    try:
        from methanation_kg.vision import page_digitizer as D11
    except Exception as exc:
        D11 = None
        warnings_v11 = f'v11 adapter unavailable: {exc}'
    else:
        warnings_v11 = None
    doc = open_pdf(pdf)
    meta = paper_metadata(doc, pdf)
    explicit = [int(x) for x in args.pages.split(',') if x.strip().isdigit()]
    pages = candidate_pages(doc, explicit, args.max_pages, args.all_pages)

    started = dt.datetime.now().isoformat(timespec='seconds')
    t0 = time.time()
    records, page_log, warnings = [], [], []
    raw = []
    if client_info['legacy_key_fallback']:
        warnings.append('API key loaded from legacy module constant; '
                        'set ARK_API_KEY for release use.')
    if warnings_v11:
        warnings.append(warnings_v11)

    log_path = os.path.join(out_dir, 'run.log')
    raw_path = os.path.join(out_dir, 'raw_records.json')
    if args.reuse_raw and os.path.exists(raw_path):
        raw = json.load(open(raw_path, encoding='utf-8'))
        print(f'reusing {len(raw)} raw records from {raw_path}')
        for p in pages:
            page_log.append({'page': p + 1, 'status': 'reused'})
    else:
        with open(log_path, 'w', encoding='utf-8') as log:
            for i, pidx in enumerate(pages, 1):
                page_num = pidx + 1
                entry = {'page': page_num, 'status': 'started', 'records': 0}
                print(f'[{i}/{len(pages)}] page {page_num} ...', flush=True)
                try:
                    img, b64 = render_page(doc, pidx, args.dpi)
                    vlm_cache = os.path.join(
                        out_dir, f'vlm_page_{page_num}.json')
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        if args.reuse_vlm and os.path.exists(vlm_cache):
                            vlm = json.load(open(vlm_cache, encoding='utf-8'))
                        else:
                            try:
                                vlm = D.vlm_semantic_map(b64)
                            except Exception as exc:
                                log.write('VLM error: '
                                          f'{type(exc).__name__}: {exc}\n')
                                vlm = None
                            if vlm and isinstance(vlm, list):
                                # some responses come back as a JSON array
                                cand = [v for v in vlm if isinstance(v, dict)
                                        and v.get('is_perf')]
                                vlm = (cand[0] if cand else
                                       vlm[0] if len(vlm) == 1
                                       and isinstance(vlm[0], dict) else None)
                                log.write('VLM returned a list; '
                                          f"salvaged: {vlm is not None}\n")
                            if vlm and not isinstance(vlm, dict):
                                log.write(f'VLM returned {type(vlm).__name__}; '
                                          'discarding\n')
                                vlm = None
                            if vlm:
                                json.dump(vlm, open(vlm_cache, 'w',
                                                   encoding='utf-8'),
                                          ensure_ascii=False)
                        mode = 'vlm_skip'
                        recs = []
                        if vlm and vlm.get('is_perf', False):
                            candidates = []
                            do_v11 = D11 is not None and args.engine in ('auto', 'v11')
                            do_frames = args.engine in ('auto', 'frames', 'v11')
                            if do_v11:
                                job = {'pdf': pdf,
                                       'page_num': page_num,
                                       'paper_id': meta['doi'] or stem}
                                try:
                                    r11, v11_log = D11.digitize_page_v11(
                                        img, vlm, job, dpi=args.dpi)
                                    candidates.append(('v11', r11))
                                except Exception as exc:
                                    v11_log = {'errors': [
                                        f'{type(exc).__name__}: {exc}']}
                                if v11_log.get('errors'):
                                    log.write('v11 errors: '
                                              + '; '.join(v11_log['errors'])
                                              + '\n')
                            if do_frames:
                                frames = detect_axis_frames(img)
                                panels = vlm.get('subpanels', [])
                                if frames and panels:
                                    try:
                                        rf = digitize_page_frames(
                                            D, img, vlm, frames,
                                            meta['doi'] or stem, page_num)
                                        candidates.append(('frames', rf))
                                    except Exception as exc:
                                        log.write('frames errors: '
                                                  f'{type(exc).__name__}: {exc}\n')
                            if candidates:
                                if args.engine == 'auto':
                                    name, recs = max(
                                        candidates,
                                        key=lambda kv: engine_score(kv[1]))
                                elif args.engine == 'v11':
                                    v11_recs = [r for n, r in candidates
                                                if n == 'v11']
                                    name = 'v11'
                                    recs = v11_recs[0] if v11_recs else []
                                    if not recs:
                                        for n, r in candidates:
                                            if n == 'frames' and r:
                                                name, recs = 'frames', r
                                                break
                                else:
                                    name, recs = 'frames', next(
                                        (r for n, r in candidates
                                         if n == 'frames'), [])
                                mode = f'{name}:{len(recs)}'
                            else:
                                recs = D.digitize_page(
                                    b64, paper_id=meta['doi'] or stem,
                                    page_num=page_num)
                                mode = 'legacy_grid'
                    log.write(f'\n===== page {page_num} =====\n')
                    log.write(f'mode: {mode}\n')
                    log.write(buf.getvalue())
                    raw.extend(recs)
                    norm = [normalize_record(r, meta, page_num) for r in recs]
                    norm = [r for r in norm if r['value_percent'] is not None]
                    records.extend(norm)
                    entry.update(status='ok' if norm else 'no_perf_records',
                                 records=len(norm), mode=mode)
                except Exception as exc:
                    entry.update(status='error',
                                 error=f'{type(exc).__name__}: {exc}')
                    warnings.append(f'page {page_num}: {entry["error"]}')
                    log.write(f'\n===== page {page_num} ERROR =====\n{exc}\n')
                page_log.append(entry)
        json.dump(raw, open(raw_path, 'w', encoding='utf-8'),
                  ensure_ascii=False)

    doc.close()

    if args.reuse_raw:
        records = [normalize_record(r, meta, r.get('page_num'))
                   for r in raw]
        records = [r for r in records if r['value_percent'] is not None]

    # series ids: same page/panel/catalyst/metric/color
    checks = series_consistency(raw)
    reason = {}
    for c in checks:
        if c['flags']:
            reason[(c['page'], c['panel'], c['catalyst'], c['metric'])] = \
                ','.join(c['flags'])
    accepted, rejected = [], []
    for r in records:
        key = (r['page'], r['panel'], r['catalyst'], r['metric'])
        if key in reason:
            r = dict(r, rejection_reason=reason[key])
            rejected.append(r)
        else:
            r = dict(r, rejection_reason='')
            accepted.append(r)

    accepted_keys = {(r['page'], r['panel'], r['catalyst'], r['metric'])
                     for r in accepted}
    fallback = vlm_fallback_records(raw, meta, accepted_keys)
    records = accepted + fallback

    series_map = {}
    for r in records:
        key = (r['page'], r['panel'], r['catalyst'], r['metric'],
               r['curve_color'])
        sid = series_map.setdefault(key, len(series_map) + 1)
        r['series_id'] = sid
    records.sort(key=lambda r: (r['page'], r['panel'], r['catalyst'],
                                r['metric'], r['temperature_c'] or 0))

    rec_cols = ['doi', 'title', 'page', 'panel', 'series_id', 'catalyst',
                'temperature_c', 'metric', 'value_percent', 'confidence',
                'curve_color', 'marker', 'quality_flag', 'source']
    write_csv(os.path.join(out_dir, 'records.csv'), records, rec_cols)
    write_csv(os.path.join(out_dir, 'rejected.csv'), rejected,
              rec_cols + ['rejection_reason'])
    curve_cols = ['series_id', 'page', 'panel', 'catalyst', 'metric',
                  'temperature_c', 'value_percent', 'confidence',
                  'curve_color', 'quality_flag']
    write_csv(os.path.join(out_dir, 'curves.csv'), records, curve_cols)

    conf = {'high': 0, 'medium': 0, 'low': 0}
    flag_counts = {}
    for r in records:
        conf[r['confidence']] = conf.get(r['confidence'], 0) + 1
        for f in (r['quality_flag'] or '').split(';'):
            if f:
                flag_counts[f] = flag_counts.get(f, 0) + 1

    by_page = {}
    for r in records:
        by_page.setdefault(r['page'], set()).add(r['series_id'])

    low_ratio = conf.get('low', 0) / max(1, len(records))
    if len(records) == 0:
        warnings.append('no performance records extracted')
    if low_ratio > 0.5:
        warnings.append(f'low-confidence share is {low_ratio:.0%}')
    if flag_counts:
        warnings.append(f'physics flags present: {flag_counts}')

    checks = series_consistency(raw)
    mismatch = [c for c in checks if 'cv_vlm_mismatch' in c['flags']]
    sparse = [c for c in checks if 'sparse_series' in c['flags']]
    if mismatch:
        warnings.append(f'{len(mismatch)} series disagree with VLM anchors '
                        f'(MAE > 20 pp)')
    if sparse:
        warnings.append(f'{len(sparse)} series have fewer than 5 points')
    if rejected:
        warnings.append(f'{len(rejected)} records withheld into rejected.csv')

    qa = {
        'pdf': pdf,
        'pages_total': len(pages),
        'pages_with_records': len(by_page),
        'records': len(records),
        'rejected_records': len(rejected),
        'series': len(series_map),
        'confidence': conf,
        'physics_flags': flag_counts,
        'series_checks': checks,
        'cv_vlm_mismatch_series': len(mismatch),
        'sparse_series': len(sparse),
        'page_log': page_log,
        'warnings': warnings,
        'runtime_s': round(time.time() - t0, 1),
    }
    json.dump(qa, open(os.path.join(out_dir, 'qa_report.json'), 'w',
                       encoding='utf-8'), ensure_ascii=False, indent=1)
    json.dump({
        **meta,
        'created': started,
        'dpi': args.dpi,
        'pages_requested': [p + 1 for p in pages],
        'client': {'endpoint': client_info['endpoint'],
                   'legacy_key_fallback': client_info['legacy_key_fallback']},
        'outputs': ['records.csv', 'curves.csv', 'rejected.csv',
                    'qa_report.json', 'raw_records.json', 'run.log'],
    }, open(os.path.join(out_dir, 'metadata.json'), 'w', encoding='utf-8'),
        ensure_ascii=False, indent=1)

    print(json.dumps({k: qa[k] for k in ('records', 'series', 'confidence',
                                         'pages_with_records', 'runtime_s')},
                     ensure_ascii=False))
    print('out:', out_dir)
    if warnings:
        print('warnings:', '; '.join(warnings))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
