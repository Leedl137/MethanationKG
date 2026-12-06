# -*- coding: utf-8 -*-
"""Single-page adapter for the V10/V11 curve digitizer.

The production pipeline (pipeline_v16 + axes_v10) was written for batch replay
from cached VLM checkpoints.  This module exposes the same per-panel logic for
one live page: it takes the page image and a VLM semantic map, pairs panels to
detected axis frames, and calls ``pipeline_v16.panel_records`` unchanged, so the
agent uses the same axis calibration (inner box + tick-label anchors) as the
corpus instead of the older V6 page-grid path.
"""
import os
import re
import sys

import numpy as np

os.environ.setdefault('V16_OFFLINE_REPLAY', '1')
# single-page mode: accept short traces, the anchor check filters bad ones
os.environ.setdefault('TRACE_MIN_COLUMNS', '6')

ROOT = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(ROOT, '_v16'),
          os.path.join(ROOT, '_cv_precision'),
          ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from methanation_kg.vision import tracing_pipeline as P


def _norm_label(s):
    s = str(s or '').lower()
    for a, b in (('₄', '4'), ('₂', '2'), ('₃', '3'), ('₁', '1')):
        s = s.replace(a, b)
    return s


def metric_from_label(label):
    s = _norm_label(label)
    if 'conversion' in s or 'conv' in s:
        return 'co2_conversion'
    if 'ch4' in s and any(k in s for k in ('select', 'sel.', 'sel ')):
        return 'ch4_selectivity'
    if 'ch4' in s and 'yield' in s:
        return 'ch4_yield'
    if 'co' in s and any(k in s for k in ('select', 'sel.', 'sel ')):
        return 'co_selectivity'
    if 'co' in s and 'yield' in s:
        return 'co_yield'
    return 'other'


def dtype_metric(dt):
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


def _ticks(axis):
    ticks = axis.get('ticks') or []
    if len(ticks) >= 2:
        return ticks
    lo, hi = axis.get('min'), axis.get('max')
    if lo is None or hi is None:
        return []
    return [lo, hi]


def _infer_y_ticks(ya, curves):
    """Recover a y-axis when the VLM omits it: explicit range, then anchors."""
    lo, hi = ya.get('min'), ya.get('max')
    if lo is not None and hi is not None and float(hi) > float(lo):
        return [float(lo), float(hi)], True
    vals = []
    for c in curves:
        for a in c.get('approx_values') or []:
            v = a.get('value_percent')
            if isinstance(v, (int, float)):
                vals.append(float(v))
    if len(vals) < 2:
        return [], False
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-6:
        hi = lo + 1.0
    pad = max(2.0, 0.05 * (hi - lo))
    return [round(max(0.0, lo - pad), 1), round(hi + pad, 1)], True


def panels_from_vlm(vlm):
    panels = []
    for sp in vlm.get('subpanels') or []:
        if not isinstance(sp, dict):
            continue
        xa = sp.get('x_axis') or sp.get('xaxis')
        ya = (sp.get('y_axis') or sp.get('y_axis_left')
              or sp.get('y_left'))
        xa = xa if isinstance(xa, dict) else {}
        ya = ya if isinstance(ya, dict) else {}
        xlabel = _norm_label(xa.get('label'))
        if any(k in xlabel for k in ('1000/', 'space', 'ghsv', 'time',
                                     'cycle', 'flow')):
            continue
        if not any(k in xlabel for k in ('temp', '°c', '℃', 'celsius')):
            continue
        xt = _ticks(xa)
        if len(xt) < 2:
            continue
        right = (sp.get('right_y_axis') or sp.get('y_axis_right')
                 or sp.get('y_right') or sp.get('y2_axis'))
        right = right if isinstance(right, dict) else None
        rticks = _ticks(right) if right else []
        rmetric = metric_from_label(right.get('label', '')) if right else 'other'
        curves = []
        for ci, c in enumerate(sp.get('curves') or []):
            if not isinstance(c, dict):
                continue
            dt = (c.get('data_type') or '').lower()
            side = c.get('axis')
            if side not in ('left', 'right'):
                if right and rticks and dt and (
                        ('ch4' in dt or 'selectivity' in dt)
                        and rmetric in ('ch4_selectivity', 'ch4_yield',
                                        'co_selectivity')):
                    side = 'right'
                else:
                    side = 'left'
            av = c.get('approx_values') or []
            anchors = []
            for a in av:
                if not isinstance(a, dict):
                    continue
                t = a.get('temp_c', a.get('t'))
                v = a.get('value_percent', a.get('v'))
                if t is None or v is None:
                    continue
                try:
                    anchors.append({'t': float(t), 'v': float(v)})
                except (TypeError, ValueError):
                    pass
            curves.append({
                'curve_uid': (f"{sp.get('label') or 'panel'}:{ci}:"
                              f"{c.get('catalyst') or ''}:{c.get('data_type') or ''}"),
                'name': c.get('catalyst'),
                'catalyst': c.get('catalyst'),
                'color': c.get('color_description') or c.get('color') or '',
                'color_category': c.get('color_category') or '',
                'marker_shape': c.get('marker_shape'),
                'data_type': c.get('data_type'),
                'axis': side,
                'anchors': anchors,
                'approx_values': av,
            })
        yt = _ticks(ya)
        y_inferred = False
        if len(yt) < 2:
            yt, y_inferred = _infer_y_ticks(ya, curves)
        if len(yt) < 2:
            continue
        metric = metric_from_label(ya.get('label'))
        # generic labels ("Value"/"Percentage"/"Activity") keep metric='other';
        # panel_records assigns every curve from its own VLM data_type.
        panel = {
            'label': sp.get('label'),
            'x_ticks': xt,
            'x_unit': xa.get('unit', 'C'),
            'y_left': {'ticks': yt,
                       'metric': metric,
                       'label': ya.get('label', '')},
            'curves': curves,
            'chart_type': 'line',
            'y_inferred': y_inferred,
        }
        if right and len(rticks) >= 2:
            panel['y_right'] = {'ticks': rticks,
                                'metric': rmetric,
                                'label': right.get('label', '')}
        panels.append(panel)
    return panels


def _record_metric(rec):
    for key, name in (('co2_conversion_percent', 'CO2_conversion'),
                      ('ch4_selectivity_percent', 'CH4_selectivity'),
                      ('ch4_yield_percent', 'CH4_yield'),
                      ('co_selectivity_percent', 'CO_selectivity'),
                      ('co_yield_percent', 'CO_yield')):
        if rec.get(key) is not None:
            return name
    return 'unknown'


_YOLO_PX = {}
_ORIG_RESOLVE = None
_ORIG_SAMPLE = None


def _guarded_sample_colors(img, frame, panel, legend_px):
    """YOLO-localised boxes feed a consistency-gated swatch sampler.

    Colour comes from the legend glyphs themselves, but only when the sampled
    rows are consistent with the panel's curve list; otherwise the VLM's
    canonical colour description is kept (masking is unaffected either way).
    """
    if panel.get('_yolo_mask_only'):
        from methanation_kg.vision.legend import swatches as LS
        patches = panel.get('legend_patches')
        cols = (LS.colors_from_patches(img, panel, patches)
                if patches else None)
        if cols is None:
            # no swatch geometry: the stock sampler is still better than a
            # language-level colour guess
            cols = _ORIG_SAMPLE(img, frame, panel, legend_px)
        if not cols:
            return None
        # sampled colours are authoritative; only reject a set that cannot
        # separate the series from each other
        names = [c.get('name') for c in panel.get('curves', []) if c.get('name')]
        vals = [np.asarray(cols[n], dtype=float) for n in names if n in cols]
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                if float(np.linalg.norm(vals[i] - vals[j])) < 18:
                    return None
        return {n: cols[n] for n in names if n in cols}
    return _ORIG_SAMPLE(img, frame, panel, legend_px)


def _legend_score(img, frame, panel, px, patches=None):
    """Downstream consistency of a legend box: swatch coverage and diversity."""
    if px is None:
        return -1.0
    cols = None
    if patches:
        try:
            from methanation_kg.vision.legend import swatches as _LS
            cols = _LS.colors_from_patches(img, panel, patches)
        except Exception:
            cols = None
    if cols is None:
        try:
            cols = P.sample_legend_colors(img, frame, panel, px)
        except Exception:
            return 0.0
    if not cols:
        return 0.0
    names = [c.get('name') for c in panel.get('curves', []) if c.get('name')]
    hit = sum(1 for n in names if n in cols)
    uniq = len({tuple(int(round(v)) for v in c) for c in cols.values()})
    return hit + 0.25 * uniq


def _patched_resolve_legend(img, frame, panel, legend_px, job, log, panel_index):
    nb = _YOLO_PX.get((job.get('pdf'), job.get('page_num'), panel_index))
    fw = frame[2] - frame[0]
    fh = frame[3] - frame[1]
    yolo_px = None if nb is None else [
        frame[0] + nb[0] * fw, frame[1] + nb[1] * fh,
        frame[0] + nb[2] * fw, frame[1] + nb[3] * fh]
    if _ORIG_RESOLVE is None:
        return yolo_px if yolo_px is not None else legend_px
    if nb is None:
        return _ORIG_RESOLVE(img, frame, panel, legend_px, job, log,
                             panel_index)
    return yolo_px


_LEGEND_DET = None


def _legend_detector(weights):
    """One detector per process: loading the YOLO weights costs ~20 s."""
    global _LEGEND_DET
    if _LEGEND_DET is None:
        from methanation_kg.vision.legend.detector import LegendDetector
        _LEGEND_DET = LegendDetector(weights=weights)
    return _LEGEND_DET


def _inject_yolo_legend(panels, frames, pairs, img, job, log):
    import os as _os
    # the dedicated legend detector is on by default; USE_YOLO_LEGEND=0 opts out
    if _os.environ.get('USE_YOLO_LEGEND') == '0':
        return
    _w = _os.environ.get('YOLO_LEGEND_WEIGHTS')
    if not _w or not _os.path.exists(_w):
        _w = _os.path.join(ROOT, '_compare', 'yolo_legend', 'runs',
                           'final_v2', 'weights', 'best.pt')
    if not _os.path.exists(_w):
        return
    try:
        det = _legend_detector(_w)
    except Exception as exc:
        log['errors'].append(f'yolo legend: {type(exc).__name__}: {exc}')
        return
    global _ORIG_RESOLVE, _ORIG_SAMPLE
    if P._resolve_legend_px is not _patched_resolve_legend:
        _ORIG_RESOLVE = P._resolve_legend_px
        P._resolve_legend_px = _patched_resolve_legend
    if _ORIG_SAMPLE is None:
        _ORIG_SAMPLE = P.sample_legend_colors
        P.sample_legend_colors = _guarded_sample_colors
    for pi, fi in pairs:
        x0, y0, x1, y1 = frames[fi]
        crop = img[y0:y1, x0:x1]
        try:
            res = det.detect(crop)
        except Exception as exc:
            log['errors'].append(f'yolo legend panel {pi}: {exc}')
            continue
        key = P._legend_v2_key(job.get('pdf'), job.get('page_num'), pi)
        if not res:
            _YOLO_PX[(job.get('pdf'), job.get('page_num'), pi)] = None
            continue
        fw0, fh0 = crop.shape[1], crop.shape[0]
        def plausible(r):
            x0, y0, x1, y1 = r['box']
            aw, ah = (x1 - x0) / fw0, (y1 - y0) / fh0
            area = aw * ah
            return (0.02 <= area <= 0.45 and 0.3 <= aw / max(ah, 1e-6) <= 6
                    and aw < 0.92 and ah < 0.92)
        cand = [r for r in res if r.get('cls', 'legend') == 'legend'
                and r['verified'] and r['score'] >= 0.5 and plausible(r)]
        if not cand:
            _YOLO_PX[(job.get('pdf'), job.get('page_num'), pi)] = None
            continue
        # A two-column legend is often predicted as two overlapping halves
        # (R010 p8: 0.61 right column, 0.52 left column).  Picking one by
        # score masks half the legend and the other half's swatches are then
        # traced as data, so intersecting boxes are merged into their union.
        groups = []
        for r in cand:
            b = list(r['box'])
            for g in groups:
                ub = g['box']
                if (min(b[2], ub[2]) - max(b[0], ub[0]) > 0
                        and min(b[3], ub[3]) - max(b[1], ub[1]) > 0):
                    g['box'] = [min(b[0], ub[0]), min(b[1], ub[1]),
                                max(b[2], ub[2]), max(b[3], ub[3])]
                    g['score'] = max(g['score'], r['score'])
                    g['verified'] = g.get('verified') and bool(r.get('verified'))
                    g['n_text'] = max(g.get('n_text', 0), r.get('n_text', 0))
                    g['verify_score'] = max(g.get('verify_score', 1.0),
                                            r.get('verify_score', 1.0))
                    break
            else:
                groups.append(dict(box=b, score=r['score'],
                                   verified=bool(r.get('verified')),
                                   n_text=r.get('n_text', 0),
                                   verify_score=r.get('verify_score', 1.0)))
        # a half legend scores just under the bar (R010: 0.61 + 0.52); the
        # merged block keeps the max score, so require the *group* to clear it
        merged = [g for g in groups if plausible(g) and g['score'] >= 0.55]
        best = max(merged or groups, key=lambda g: g['score'] *
                   g.get('verify_score', 1.0))
        b = best['box']
        nb = [b[0] / fw0, b[1] / fh0, b[2] / fw0, b[3] / fh0]
        # conservative gates: only trust a small, structured legend block
        # that sits away from the plot centre.  Inline-label figures produce
        # high-scoring false boxes over the data area; those must not mask.
        try:
            from methanation_kg.vision.legend import verifier as _LV
            _ok, _vs, _vf = _LV.verify(crop, b)
        except Exception:
            _vs, _vf = 0.0, {}
        _area = (nb[2] - nb[0]) * (nb[3] - nb[1])
        _cx = (nb[0] + nb[2]) / 2
        _cy = (nb[1] + nb[3]) / 2
        _central = (0.20 <= _cx <= 0.80 and 0.20 <= _cy <= 0.80
                    and _area > 0.15)
        _sample_frac = float(_vf.get('sample_frac', 0) or 0)
        _skip = None
        if _vs < 0.5:
            _skip = 'low_structure'
        elif _sample_frac < 0.5:
            _skip = 'few_swatches'
        if _skip:
            log.setdefault('yolo_legend', []).append(dict(
                panel=pi, score=round(best['score'], 3),
                verified=bool(best['verified']), chosen=False,
                swatch_yolo=0.0, swatch_vlm=None, skip=_skip))
            _YOLO_PX[(job.get('pdf'), job.get('page_num'), pi)] = None
            continue
        frame = frames[fi]
        fw, fh = frame[2] - frame[0], frame[3] - frame[1]
        yolo_px = [frame[0] + nb[0] * fw, frame[1] + nb[1] * fh,
                   frame[0] + nb[2] * fw, frame[1] + nb[3] * fh]
        # gate: only replace an existing VLM legend box when the YOLO box
        # yields clearly better swatch coverage / colour separation.  With no
        # VLM box, require actual swatch evidence before trusting the box at
        # all -- a zero-swatch "legend" usually means a wrong region.
        patches = _crop_patches(img, frame, panels[pi], best['box'])
        sy = _legend_score(img, frame, panels[pi], yolo_px,
                           patches=patches or None)
        sv = None
        choose = sy > 0.0
        vlm_nb = panels[pi].get('legend_box')
        if vlm_nb and len(vlm_nb) == 4 and all(v is not None for v in vlm_nb):
            vlm_px = [frame[0] + vlm_nb[0] * fw, frame[1] + vlm_nb[1] * fh,
                      frame[0] + vlm_nb[2] * fw, frame[1] + vlm_nb[3] * fh]
            sv = _legend_score(img, frame, panels[pi], vlm_px)
            choose = sy > sv + 0.25
        _YOLO_PX[(job.get('pdf'), job.get('page_num'), pi)] = nb if choose else None
        if choose:
            panels[pi]['legend_box'] = nb
            panels[pi]['_yolo_mask_only'] = True
            try:
                from methanation_kg.vision.legend import swatches as _LS
                ink = _LS.row_ink_boxes(img, yolo_px)
                if ink:
                    panels[pi]['legend_ink_boxes'] = ink
            except Exception as exc:
                log['errors'].append(f'yolo ink boxes: {exc}')
            # second stage swatch boxes computed before the gate
            if patches:
                panels[pi]['legend_patches'] = patches
        else:
            panels[pi].pop('legend_ink_boxes', None)
        log.setdefault('yolo_legend', []).append(
            dict(panel=pi, score=round(best['score'], 3),
                 verified=bool(best['verified']), chosen=bool(choose),
                 swatch_yolo=round(sy, 2),
                 swatch_vlm=None if sv is None else round(sv, 2)))


def digitize_page_v11(img, vlm, job, abl=None, dpi=300):
    """Return (records, log) using the production axis calibration."""
    cfg = {'v10_axes': True, 'v10_inner_trace': True,
           'v10_lattice': True, 'v10_conservative': True,
           'precise_frames': True, 'panel_assign': True}
    if abl:
        cfg.update(abl)
    frames = P.detect_frames(img)
    reference_frames = frames
    frame_info = []
    if cfg.get('precise_frames'):
        try:
            frames, frame_info = P.refine_frames(img, frames)
        except Exception as exc:
            frames = reference_frames
    panels = panels_from_vlm(vlm)
    log = {'errors': [], 'records': [], 'curves': [],
           'n_panels': len(panels), 'n_frames': len(frames),
           'frame_refinement': frame_info}
    anchors = {}
    for sp in panels:
        for c in sp.get('curves') or []:
            values = c.get('approx_values') or []
            anchors[c.get('curve_uid')] = values
            key = (sp.get('label'), c.get('catalyst'), c.get('data_type'))
            anchors[key] = values

    pairs = [(i, i) for i in range(min(len(panels), len(frames)))]
    if cfg.get('panel_assign') and panels and frames:
        try:
            from methanation_kg.vision.calibration.panel_match import assign as assign_panels
            got, _, ev = assign_panels(
                panels, frames, job.get('pdf'), job.get('page_num'), img)
            idx = [j for _i, j, _c in got]
            # Count-only x evidence is too weak to reorder panels: on a 2x2
            # page one noisy label count shifts every panel by one.  Only a
            # digit-read axis may move a panel off reading order.
            if got and any((ev[j] or {}).get('kind') != 'digits'
                           for _i, j, _c in got):
                got = []
                log['errors'].append(
                    'panel_assign: count-only evidence, using reading order')
                pairs = [(i, i) for i in range(min(len(panels), len(frames)))]
            plausible = (len(got) == len(panels)
                         and all(b > a for a, b in zip(idx, idx[1:]))
                         and all(j - i <= 2 for i, j in
                                 zip(range(len(got)), idx)))
            if plausible:
                pairs = [(i, j) for i, j, _c in got]
                log['panel_assign'] = [
                    dict(panel=i, frame=j, cost=round(c, 3))
                    for i, j, c in got]
            else:
                log['errors'].append(
                    f'panel_assign rejected {idx}; using reading order')
        except Exception as exc:
            log['errors'].append(
                f'panel_assign: {type(exc).__name__}: {exc}')

    if os.environ.get('AXIS_SOLVER'):
        try:
            import cv2 as _cv2
            from methanation_kg.vision.calibration import ocr_axes as _ax
            _gray = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
            log['axis_solver'] = []
            for pi, fi in pairs:
                pa = panels[pi]
                xk = _ax.metric_from_label(
                    (pa.get('x_axis') or {}).get('label') if pa.get('x_axis')
                    else 'temperature')
                yk = _ax.metric_from_label(
                    (pa.get('y_left') or {}).get('label') or
                    (pa.get('y_left') or {}).get('metric') or '')
                sx = _ax.solve_axis(_gray, frames[fi], 'bottom', xk or 'temperature')
                sy = _ax.solve_axis(_gray, frames[fi], 'left', yk or 'co2_conversion')
                log['axis_solver'].append(dict(panel=pa.get('label'),
                                               x=sx, y=sy))
        except Exception as exc:
            log['errors'].append(f'axis_solver: {type(exc).__name__}: {exc}')

    solver_anchors = {}
    if cfg.get('axis_anchors', True) and os.environ.get('AXIS_ANCHORS', '1') != '0':
        try:
            import cv2 as _cv2
            from methanation_kg.vision.calibration import ocr_axes as _ax
            _g = _cv2.cvtColor(img, _cv2.COLOR_BGR2GRAY)
            for _pi, _fi in pairs:
                _box = [int(v) for v in frames[_fi]]
                _sx = _ax.solve_axis(_g, _box, 'bottom', 'temperature')
                _sy = _ax.solve_axis(_g, _box, 'left', 'co2_conversion')
                _a = {}
                if _sx.get('a') and _sx.get('quality') in ('ok', 'check'):
                    _x0, _y0, _x1, _y1 = _box
                    _a['x'] = [[_sx['a'] * _x0 + _sx['b'], _x0],
                               [_sx['a'] * _x1 + _sx['b'], _x1]]
                if _sy.get('a') and _sy.get('quality') in ('ok', 'check'):
                    _x0, _y0, _x1, _y1 = _box
                    _a['left'] = [[_sy['a'] * _y1 + _sy['b'], _y1],
                                  [_sy['a'] * _y0 + _sy['b'], _y0]]
                solver_anchors[_pi] = _a
            log['axis_solver'] = solver_anchors
        except Exception as exc:
            log['errors'].append(f'axis_anchors: {type(exc).__name__}: {exc}')

    _inject_yolo_legend(panels, frames, pairs, img, job, log)

    for pi, fi in pairs:
        before = len(log['records'])
        log.setdefault('panel_pairs', []).append(dict(
            panel_index=pi, frame_index=fi,
            frame=[int(v) for v in frames[fi]],
            label=(panels[pi].get('label') if pi < len(panels) else None),
            has_solver=bool(solver_anchors.get(pi))))
        try:
            _abl = dict(cfg)
            if solver_anchors.get(pi):
                _abl['axis_anchors'] = solver_anchors[pi]
            P.panel_records(img, panels[pi], frames[fi], job, log,
                            all_frames=frames, abl=_abl, panel_index=pi,
                            reference_frame=reference_frames[fi],
                            reference_frames=reference_frames)
        except Exception as exc:
            log['errors'].append(
                f'panel {pi}: {type(exc).__name__}: {exc}')
        # dual-path: when a YOLO legend box was applied, a mask that clips a
        # curve passing behind the legend can cost a whole series.  Re-run the
        # panel without the mask and keep whichever result covers more records.
        if (panels[pi].get('_yolo_mask_only')
                and not cfg.get('no_legend_mask')
                and not cfg.get('no_mask_fallback')):
            masked = list(log['records'][before:])
            del log['records'][before:]
            try:
                cfg2 = dict(cfg)
                cfg2['no_legend_mask'] = True
                P.panel_records(img, panels[pi], frames[fi], job, log,
                                all_frames=frames, abl=cfg2, panel_index=pi,
                                reference_frame=reference_frames[fi],
                                reference_frames=reference_frames)
                unmasked = list(log['records'][before:])
                # only drop the mask when it costs a substantial share of the
                # records (a curve clipped behind the legend), not when it
                # merely removes legend-ink noise
                if len(unmasked) > 1.18 * len(masked):
                    log.setdefault('mask_fallback', []).append(
                        dict(panel=pi, masked=len(masked),
                             unmasked=len(unmasked)))
                else:
                    del log['records'][before:]
                    log['records'].extend(masked)
            except Exception as exc:
                del log['records'][before:]
                log['records'].extend(masked)
                log['errors'].append(f'panel {pi} mask retry: {exc}')
        for rec in log['records'][before:]:
            rec['subpanel'] = panels[pi].get('label')
            if panels[pi].get('y_inferred'):
                rec['calib_quality'] = 'inferred_y'
    for rec in log['records']:
        rec['source'] = 'cv_v11'
        legacy_key = (rec.get('subpanel'), rec.get('catalyst_name'),
                      _record_metric(rec))
        rec['vlm_approx_values'] = anchors.get(
            rec.get('curve_uid'), anchors.get(legacy_key, []))
    return log['records'], log

_CROP_MODEL = None


def _crop_model():
    global _CROP_MODEL
    if _CROP_MODEL is None:
        import os as _os
        from ultralytics import YOLO
        w = _os.environ.get('YOLO_LEGEND_CROP_WEIGHTS') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'models', 'legend_stage2_swatch_yolov8n.pt')
        _CROP_MODEL = YOLO(w)
    return _CROP_MODEL


def _crop_patches(img, frame, panel, block_box, pad=0.10, conf=0.25):
    """Detect swatch boxes inside a legend block by zooming into a crop."""
    fx0, fy0 = frame[0], frame[1]
    blk0, blk1, blk2, blk3 = block_box
    bw, bh = blk2 - blk0, blk3 - blk1
    X0 = int(max(frame[0], fx0 + blk0 - pad * bw))
    Y0 = int(max(frame[1], fy0 + blk1 - pad * bh))
    X1 = int(min(frame[2], fx0 + blk2 + pad * bw))
    Y1 = int(min(frame[3], fy0 + blk3 + pad * bh))
    if X1 - X0 < 24 or Y1 - Y0 < 16:
        return []
    crop = img[Y0:Y1, X0:X1]
    try:
        m = _crop_model()
        r = m.predict(crop, imgsz=512, conf=conf, device='cpu',
                      verbose=False)[0]
    except Exception:
        return []
    out = []
    cls = r.boxes.cls.cpu().numpy().astype(int)
    # keep only swatches whose centre sits inside the legend block (a little
    # slack on the right, where labels extend)
    bx0, by0 = fx0 + blk0, fy0 + blk1
    bx1, by1 = fx0 + blk2, fy0 + blk3
    mx, my = 0.10 * (bx1 - bx0), 0.12 * (by1 - by0)
    for i, b in enumerate(r.boxes.xyxy.cpu().numpy()):
        if cls[i] != 0:  # 0 = patch, 1 = label
            continue
        pb = [X0 + float(b[0]), Y0 + float(b[1]),
              X0 + float(b[2]), Y0 + float(b[3])]
        cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
        if not ((bx0 - mx <= cx <= bx1 + mx) and (by0 - my <= cy <= by1 + my)):
            continue
        if pb[2] - pb[0] < 6 or pb[3] - pb[1] < 4:
            continue
        out.append(pb)
    return out

digitize_page = digitize_page_v11
