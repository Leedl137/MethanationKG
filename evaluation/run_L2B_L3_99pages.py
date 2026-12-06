# -*- coding: utf-8 -*-
"""L2-B (Stepwise Legend-Anchored Identity Ablation) & L3 (2x2 Calibration x Anchor
Interaction + Tracing/Masking/Guard/DPI Multi-Metric Ablation)
on ALL 99 GT-matched pages across 74 papers from _v16/ckpt (identical VLM cache, 0 API calls).

Two-phase fast architecture:
  Phase A (GPU, main process): precompute Stage-1 & Stage-2 YOLO boxes/patches once
           for all 99 pages (both 300 dpi and 170 dpi) -> yolo_cache_99pages.json.
  Phase B (10 CPU workers): run all 15 controlled arms @ 300 dpi + Full @ 170 dpi
           in parallel with per-page checkpointing -> ckpt_99/*.json.
  Phase C (main process): unified D4 frozen-match scoring + common-intersection
           paired paper-level bootstrap 95% CI + difficulty stratification.
"""
import copy
import csv
import datetime
import glob
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np

os.environ['V16_OFFLINE_REPLAY'] = '1'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, '_ablation_v2')
CKPT_DIR = os.path.join(OUT_DIR, 'ckpt_99')
os.makedirs(CKPT_DIR, exist_ok=True)

FROZEN_MAP = os.path.join(ROOT, '_ablation_full', 'match', 'frozen_integrity_v6.json')
os.environ['ABLATION_FROZEN_MAP'] = FROZEN_MAP

for p in (os.path.join(ROOT, '_v16'),
          os.path.join(ROOT, '_cv_precision'),
          os.path.join(ROOT, '_ablation_full'),
          ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

STAGE1_W = os.path.join(ROOT, '_compare', 'yolo_legend', 'runs', 'final_v2', 'weights', 'best.pt')
STAGE2_W = os.path.join(ROOT, '_compare', 'yolo_legend', 'runs', 'l3crop_v8n', 'weights', 'best.pt')
YOLO_CACHE_PATH = os.path.join(OUT_DIR, 'yolo_cache_99pages.json')

# ------------------------------------------------------------------ Arm Specs
ARMS = {
    # === L2-B: Stepwise Legend-Anchored Identity Ablation ===
    'L2B_M0_no_legend': dict(
        group='L2B', legend_mode='none', sampler='none',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_legend_mask=True, no_mask_fallback=True)),
    'L2B_M1_vlm_legend_box': dict(
        group='L2B', legend_mode='vlm', sampler='stock',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_mask_fallback=True)),
    'L2B_M2_yolo1_box_median': dict(
        group='L2B', legend_mode='yolo_verified_nostage2', sampler='stage1_box_median',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_mask_fallback=True)),
    'L2B_M3_yolo2_naive_median': dict(
        group='L2B', legend_mode='yolo_verified', sampler='stage2_naive_median',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_mask_fallback=True)),
    'L2B_M4_yolo2_core_nover': dict(
        group='L2B', legend_mode='yolo_raw_nover', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_mask_fallback=True)),
    'L2B_M5_full_system': dict(
        group='L2B_L3_BASE', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True)),

    # === L3: 2x2 Calibration x Anchor Interaction ===
    'L3_C01_no_calib_anchor_on': dict(
        group='L3_2x2', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=False, v10_inner_trace=False, v10_lattice=False,
                 v10_conservative=False, use_solver_anchors=False,
                 force_frame_edge=True, no_snap_ticks=True,
                 no_mask_fallback=True)),
    'L3_C10_calib_on_no_anchor': dict(
        group='L3_2x2', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_anchor=True, no_mask_fallback=True)),
    'L3_C00_no_calib_no_anchor': dict(
        group='L3_2x2', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=False, v10_inner_trace=False, v10_lattice=False,
                 v10_conservative=False, use_solver_anchors=False,
                 force_frame_edge=True, no_snap_ticks=True,
                 no_anchor=True, no_mask_fallback=True)),

    # === L3: Tracing, Masking & Guard Sub-Components (on top of Full M5) ===
    'L3_no_path_track': dict(
        group='L3_sub', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_path_track=True, no_mask_fallback=True)),
    'L3_no_bridge': dict(
        group='L3_sub', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_bridge=True, no_mask_fallback=True)),
    'L3_no_ink_mask': dict(
        group='L3_sub', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 mask_ink_off=True, no_mask_fallback=True)),
    'L3_no_mask_fallback': dict(
        group='L3_sub', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_mask_fallback=True)),
    'L3_no_span_guard': dict(
        group='L3_sub', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_span_guard=True, no_mask_fallback=True)),
    'L3_no_anchor_reject': dict(
        group='L3_sub', legend_mode='yolo_verified', sampler='stage2_core_ink',
        cfg=dict(v10_axes=True, v10_inner_trace=True, v10_lattice=True,
                 v10_conservative=True, use_solver_anchors=True,
                 no_anchor_reject=True, no_mask_fallback=True)),
}


def _jdefault(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f'Not serializable: {type(o)}')


def plausible_box(box, w, h):
    x0, y0, x1, y1 = box
    aw, ah = (x1 - x0) / max(w, 1), (y1 - y0) / max(h, 1)
    area = aw * ah
    return (0.02 <= area <= 0.45 and 0.3 <= aw / max(ah, 1e-6) <= 6.0
            and aw < 0.92 and ah < 0.92)


def merge_overlapping(cand):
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
                g['verify_score'] = max(g.get('verify_score', 1.0), r.get('verify_score', 1.0))
                break
        else:
            groups.append(dict(box=b, score=r['score'],
                               verify_score=r.get('verify_score', 1.0)))
    return groups


def naive_median_from_patches(img, panel, patches):
    curves = [c for c in panel.get('curves', []) if c.get('name')]
    if not patches or not curves:
        return None
    rows = sorted(patches, key=lambda b: (b[1] + b[3]) / 2)
    if len(rows) != len(curves):
        return None
    h, w = img.shape[:2]
    colors = []
    for b in rows:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        patch = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        med = np.median(patch, axis=0)
        colors.append([float(x) for x in med])
    return {c['name']: colors[i % len(colors)] for i, c in enumerate(curves)}


# ============================================================ Phase A: GPU YOLO Cache
def precompute_yolo_cache(cks):
    if os.path.exists(YOLO_CACHE_PATH):
        cached = json.load(open(YOLO_CACHE_PATH, encoding='utf-8'))
        if len(cached) >= len(cks):
            print(f'Loaded existing YOLO cache ({len(cached)} pages)', flush=True)
            return cached
    import torch
    from ultralytics import YOLO
    import legend_swatches as LS
    import legend_verifier as LV
    import pipeline_v16 as P
    import tracer as T

    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f'Phase A: Precomputing Stage-1 & Stage-2 YOLO on device={device} for {len(cks)} pages...', flush=True)
    m1 = YOLO(STAGE1_W)
    m2 = YOLO(STAGE2_W)
    t0 = time.time()

    def run_s2(img, frame, block_box, pad=0.10, conf=0.25):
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
        r = m2.predict(crop, imgsz=512, conf=conf, device=device, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        out = []
        cls = r.boxes.cls.cpu().numpy().astype(int)
        bx0, by0 = fx0 + blk0, fy0 + blk1
        bx1, by1 = fx0 + blk2, fy0 + blk3
        mx, my = 0.10 * (bx1 - bx0), 0.12 * (by1 - by0)
        for i, b in enumerate(r.boxes.xyxy.cpu().numpy()):
            if cls[i] != 0:
                continue
            pb = [X0 + float(b[0]), Y0 + float(b[1]), X0 + float(b[2]), Y0 + float(b[3])]
            cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
            if not ((bx0 - mx <= cx <= bx1 + mx) and (by0 - my <= cy <= by1 + my)):
                continue
            if pb[2] - pb[0] < 6 or pb[3] - pb[1] < 4:
                continue
            out.append(pb)
        return out

    cache = {}
    for idx, ck in enumerate(cks, 1):
        key = f"{ck['paper_id']}_{ck['page_num']}"
        cache[key] = {}
        for dpi in (300, 170):
            try:
                img = T.render_page(os.path.join(ROOT, '参考文献', ck['pdf']), int(ck['page_num']), dpi)
                raw_frames = P.detect_frames(img)
                try:
                    frames, _ = P.refine_frames(img, raw_frames)
                except Exception:
                    frames = raw_frames
                raw_panels = (ck.get('vlm_raw') or {}).get('panels') or []
                panels = [p for p in raw_panels if p.get('curves') and p.get('x_ticks')]
                pairs = [(i, i) for i in range(min(len(panels), len(frames)))]
                yinfo = {}
                for pi, fi in pairs:
                    x0, y0, x1, y1 = [int(v) for v in frames[fi]]
                    crop = img[y0:y1, x0:x1]
                    if crop.size == 0:
                        continue
                    fh0, fw0 = crop.shape[:2]
                    res = m1.predict(crop, imgsz=512, conf=0.25, device=device, verbose=False)[0]
                    raw_cands, ver_cands = [], []
                    if res.boxes is not None and len(res.boxes):
                        xyxy = res.boxes.xyxy.cpu().numpy()
                        confs = res.boxes.conf.cpu().numpy()
                        for b, s in zip(xyxy, confs):
                            box = [float(v) for v in b]
                            if not plausible_box(box, fw0, fh0):
                                continue
                            if s >= 0.40:
                                raw_cands.append({'box': box, 'score': float(s), 'verify_score': 1.0})
                            if s >= 0.50:
                                ok3, vs3, vf3 = LV.verify(crop, box, thr=0.50)
                                sfrac = float(vf3.get('sample_frac', 0) or 0)
                                if ok3 and vs3 >= 0.50 and sfrac >= 0.50:
                                    ver_cands.append({'box': box, 'score': float(s), 'verify_score': float(vs3)})

                    def pick(cands):
                        if not cands:
                            return None
                        groups = merge_overlapping(cands)
                        best = max(groups, key=lambda g: g['score'] * g.get('verify_score', 1.0))
                        b = best['box']
                        nb = [b[0] / fw0, b[1] / fh0, b[2] / fw0, b[3] / fh0]
                        fw, fh = frames[fi][2] - frames[fi][0], frames[fi][3] - frames[fi][1]
                        abs_px = [frames[fi][0] + nb[0] * fw, frames[fi][1] + nb[1] * fh,
                                  frames[fi][0] + nb[2] * fw, frames[fi][1] + nb[3] * fh]
                        patches = run_s2(img, frames[fi], b)
                        try:
                            ink_boxes = LS.row_ink_boxes(img, abs_px)
                        except Exception:
                            ink_boxes = []
                        return {'nb': nb, 'abs_px': abs_px, 'patches': patches,
                                'ink_boxes': ink_boxes, 'score': best['score']}

                    yinfo[str(pi)] = {'raw': pick(raw_cands), 'verified': pick(ver_cands)}
                cache[key][str(dpi)] = {
                    'raw_frames': [[int(v) for v in f] for f in raw_frames],
                    'frames': [[int(v) for v in f] for f in frames],
                    'yolo_info': yinfo,
                }
            except Exception as exc:
                cache[key][str(dpi)] = {'error': str(exc)}
        if idx % 20 == 0 or idx == len(cks):
            print(f'  Phase A [{idx:2d}/{len(cks)}] {time.time()-t0:.1f}s', flush=True)

    json.dump(cache, open(YOLO_CACHE_PATH, 'w', encoding='utf-8'), ensure_ascii=False, default=_jdefault)
    print(f'Phase A done in {time.time()-t0:.1f}s -> {YOLO_CACHE_PATH}', flush=True)
    return cache


# ============================================================ Phase B: CPU Worker
def worker_process_page(task):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    cv2.setNumThreads(1)
    ck, ycache_entry = task
    key = f"{ck['paper_id']}_{ck['page_num']}"
    out_p = os.path.join(CKPT_DIR, f'p{key}.json')
    if os.path.exists(out_p):
        return key, 'cached'

    import digitizer_v11 as D11
    import legend_swatches as LS
    import pipeline_v16 as P
    import tracer as T

    orig_sample = P.sample_legend_colors

    def make_sampler(mode):
        def sampler(img, frame, panel, legend_px):
            if mode == 'none':
                return None
            if mode in ('stock', 'stage1_box_median'):
                return orig_sample(img, frame, panel, legend_px)
            if mode == 'stage2_naive_median':
                patches = panel.get('legend_patches')
                cols = naive_median_from_patches(img, panel, patches) if patches else None
                return cols if cols is not None else orig_sample(img, frame, panel, legend_px)
            if mode == 'stage2_core_ink':
                patches = panel.get('legend_patches')
                cols = LS.colors_from_patches(img, panel, patches) if patches else None
                if cols is None:
                    cols = orig_sample(img, frame, panel, legend_px)
                if not cols:
                    return None
                names = [c.get('name') for c in panel.get('curves', []) if c.get('name')]
                vals = [np.asarray(cols[n], dtype=float) for n in names if n in cols]
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        if float(np.linalg.norm(vals[i] - vals[j])) < 18:
                            return None
                return {n: cols[n] for n in names if n in cols}
            return orig_sample(img, frame, panel, legend_px)
        return sampler

    def run_pass(dpi, arm_list):
        ye = ycache_entry.get(str(dpi)) or {}
        if 'error' in ye or 'frames' not in ye:
            return {a: [] for a in arm_list}, 'simple_moderate'
        img = T.render_page(os.path.join(ROOT, '参考文献', ck['pdf']), int(ck['page_num']), dpi)
        frames = ye['frames']
        raw_frames = ye['raw_frames']
        yinfo = ye['yolo_info']
        raw_panels = (ck.get('vlm_raw') or {}).get('panels') or []
        panels = [p for p in raw_panels if p.get('curves') and p.get('x_ticks')]
        pairs = [(i, i) for i in range(min(len(panels), len(frames)))]

        # Production corpus calibration uses axes_v10 (inner_plot_box + connected-component
        # tick label anchors + lattice fit), avoiding RapidOCR 17s/panel CPU bottleneck.
        solver_anchors = {}

        max_curves = max((len(p.get('curves') or []) for p in panels), default=0)
        has_dark = any(
            any(str(c.get('color_category') or '').lower() in ('black', 'gray', 'grey')
                for c in (p.get('curves') or []))
            for p in panels)
        tier = 'hard_crowded' if (max_curves >= 4 or (max_curves >= 3 and has_dark)) else 'simple_moderate'

        job = {'pdf': ck['pdf'], 'page_num': int(ck['page_num']), 'paper_id': ck['paper_id']}
        P.DPI = dpi
        P._resolve_legend_px = (lambda img_, frame_, panel_, lpx, job_, log_, pi_: lpx)

        out = {}
        for aname in arm_list:
            spec = ARMS['L2B_M5_full_system'] if aname == 'L3_dpi_300' else ARMS[aname]
            P.sample_legend_colors = make_sampler(spec['sampler'])
            cfg_base = dict(spec['cfg'])
            use_solver = cfg_base.pop('use_solver_anchors', True)
            lmode = spec['legend_mode']
            log = {'records': [], 'curves': [], 'errors': [], 'mask_fallback': []}

            for pi, fi in pairs:
                panel = copy.deepcopy(panels[pi])
                yi = yinfo.get(str(pi)) or {}
                used_yolo = False
                if lmode == 'none':
                    panel['legend_box'] = None
                elif lmode in ('yolo_verified', 'yolo_verified_nostage2', 'yolo_raw_nover'):
                    chosen = yi.get('raw') if lmode == 'yolo_raw_nover' else yi.get('verified')
                    if chosen is not None:
                        patches = [] if lmode == 'yolo_verified_nostage2' else chosen['patches']
                        take = True
                        if lmode != 'yolo_raw_nover':
                            sy = D11._legend_score(img, frames[fi], panel, chosen['abs_px'],
                                                   patches=patches or None)
                            take = sy > 0.0
                            vlm_nb = panel.get('legend_box')
                            if vlm_nb and len(vlm_nb) == 4 and all(v is not None for v in vlm_nb):
                                fw, fh = frames[fi][2] - frames[fi][0], frames[fi][3] - frames[fi][1]
                                vpx = [frames[fi][0] + vlm_nb[0] * fw, frames[fi][1] + vlm_nb[1] * fh,
                                       frames[fi][0] + vlm_nb[2] * fw, frames[fi][1] + vlm_nb[3] * fh]
                                sv = D11._legend_score(img, frames[fi], panel, vpx)
                                take = sy > sv + 0.25
                        if take:
                            panel['legend_box'] = chosen['nb']
                            panel['_yolo_mask_only'] = True
                            used_yolo = True
                            if chosen['ink_boxes']:
                                panel['legend_ink_boxes'] = chosen['ink_boxes']
                            if patches:
                                panel['legend_patches'] = patches

                abl = dict(cfg_base)
                if use_solver and solver_anchors.get(pi):
                    abl['axis_anchors'] = solver_anchors[pi]

                before = len(log['records'])
                try:
                    P.panel_records(img, panel, frames[fi], job, log,
                                    all_frames=frames, abl=abl, panel_index=pi,
                                    reference_frame=raw_frames[fi], reference_frames=raw_frames)
                except Exception as exc:
                    log['errors'].append(f'panel {pi}: {type(exc).__name__}: {exc}')

                if (used_yolo and not abl.get('no_legend_mask')
                        and not abl.get('mask_ink_off')
                        and not abl.get('no_mask_fallback')):
                    masked = list(log['records'][before:])
                    del log['records'][before:]
                    try:
                        abl2 = dict(abl)
                        abl2['mask_ink_off'] = True
                        P.panel_records(img, panel, frames[fi], job, log,
                                        all_frames=frames, abl=abl2, panel_index=pi,
                                        reference_frame=raw_frames[fi], reference_frames=raw_frames)
                        unmasked = list(log['records'][before:])
                        if len(unmasked) <= 1.18 * len(masked):
                            del log['records'][before:]
                            log['records'].extend(masked)
                    except Exception:
                        del log['records'][before:]
                        log['records'].extend(masked)

            for r in log['records']:
                r['paper_id'] = ck['paper_id']
                r['pdf'] = ck['pdf']
                r['page_num'] = int(ck['page_num'])
                r['source'] = 'cv_v16'
            out[aname] = log['records']
        return out, tier

    res170, tier = run_pass(170, list(ARMS.keys()))
    res300, _ = run_pass(300, ['L3_dpi_300'])
    res170.update(res300)

    tmp_p = out_p + '.tmp'
    with open(tmp_p, 'w', encoding='utf-8') as fh:
        json.dump({'key': key, 'doi': ck['_doi'], 'tier': tier, 'arms': res170},
                  fh, ensure_ascii=False, default=_jdefault)
    os.replace(tmp_p, out_p)
    return key, f'ok(M5_170={len(res170["L2B_M5_full_system"])},M5_300={len(res170["L3_dpi_300"])})'


# ============================================================ Phase C: Scoring
def score_records(records, cmap, gt_subset, doi_to_pdf, ae):
    nc, det = ae.eval_numeric_curves(records, cmap, gt_subset, doi_to_pdf, collect_details=True)
    qual = ae.eval_quality(records, physics_clamp_applied=True)
    out = {
        'records': len(records),
        'matched_catalysts': nc['matched_catalysts'],
        'total_gt_catalysts': nc['total_gt_catalysts'],
        'quality_flagged_records': qual['flagged_records'],
        'quality_flagged_pct': qual['flagged_pct'],
        'quality_severe_eq': qual['severe_eq_violations'],
        'quality_by_rule': qual['by_rule'],
    }
    for field, tag in (('co2_conversion', 'co2'), ('ch4_selectivity', 'ch4')):
        pairs, gt_pts = [], 0
        for doi, cd in det['curves'].items():
            fc = cd.get(field)
            if fc:
                pairs.extend(fc['pairs'])
                gt_pts += fc['gt_points']
        if pairs:
            g = np.array([p[0] for p in pairs])
            iv = np.array([p[1] for p in pairs])
            ae_arr = np.abs(g - iv)
            out[tag] = {
                'gt_points': int(gt_pts), 'covered': int(len(pairs)),
                'coverage_pct': round(100.0 * len(pairs) / max(1, gt_pts), 2),
                'mae': round(float(ae_arr.mean()), 3),
                'median_ae': round(float(np.median(ae_arr)), 3),
                'rmse': round(float(np.sqrt(np.mean(ae_arr ** 2))), 3),
                'acc_5pp_pct': round(100.0 * float((ae_arr <= 5.0).mean()), 2),
                'acc_10pp_pct': round(100.0 * float((ae_arr <= 10.0).mean()), 2),
                'spearman': nc['curve_summary'].get(field, {}).get('spearman'),
            }
        else:
            out[tag] = {'gt_points': int(gt_pts), 'covered': 0, 'coverage_pct': 0.0,
                        'mae': None, 'median_ae': None, 'rmse': None,
                        'acc_5pp_pct': None, 'acc_10pp_pct': None, 'spearman': None}
    return out


def extract_keyed_points(records, cmap, gt_subset, doi_to_pdf, ae):
    by_pdf_cat = defaultdict(list)
    for r in records:
        pdf = os.path.basename(str(r.get('pdf') or ''))
        cat = str(r.get('catalyst_name') or '').strip()
        if pdf and cat:
            by_pdf_cat[(pdf, cat)].append(r)
    pts = {}
    for doi, gt_rows in gt_subset.items():
        pdf = os.path.basename(str(doi_to_pdf.get(doi) or ''))
        if not pdf:
            continue
        gt_by_cat = defaultdict(list)
        for gr in gt_rows:
            gt_by_cat[gr['sample']].append(gr)
        for gcat, grows in gt_by_cat.items():
            scats = cmap.get((doi, gcat))
            if not scats:
                continue
            if isinstance(scats, str):
                scats = [scats]
            srecs = []
            for sc in scats:
                srecs.extend(by_pdf_cat.get((pdf, sc), []))
            if not srecs:
                continue
            for field, sys_col in (('co2_conversion', 'co2_conversion_percent'),
                                   ('ch4_selectivity', 'ch4_selectivity_percent')):
                by_t = defaultdict(list)
                for r in srecs:
                    tv, vv = ae.sf(r.get('temperature_c')), ae.sf(r.get(sys_col))
                    if tv is not None and vv is not None:
                        by_t[round(tv, 1)].append(vv)
                if len(by_t) < 2:
                    continue
                ts = sorted(by_t)
                vs = [float(np.median(by_t[t])) for t in ts]
                for gr in grows:
                    gt_t, gt_v = ae.sf(gr.get('temperature_c')), ae.sf(gr.get(field))
                    if gt_t is None or gt_v is None:
                        continue
                    if gt_t < ts[0] - 25.0 or gt_t > ts[-1] + 25.0:
                        continue
                    pts[(doi, gcat, round(gt_t, 1), field)] = (gt_v, float(np.interp(gt_t, ts, vs)))
    return pts


def paired_common_bootstrap(base_pts, arm_pts, field='co2_conversion', n_boot=1000, seed=42):
    common = [k for k in base_pts if k[3] == field and k in arm_pts]
    if len(common) < 10:
        return None
    by_doi = defaultdict(list)
    for k in common:
        g_b, i_b = base_pts[k]
        g_a, i_a = arm_pts[k]
        by_doi[k[0]].append((abs(g_b - i_b), abs(g_a - i_a)))
    dois = sorted(by_doi)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        samp = [rng.choice(dois) for _ in dois]
        sb = sa = n = 0.0
        for d in samp:
            for eb, ea in by_doi[d]:
                sb += eb; sa += ea; n += 1
        if n > 0:
            deltas.append((sa - sb) / n)
    all_b = [e[0] for d in dois for e in by_doi[d]]
    all_a = [e[1] for d in dois for e in by_doi[d]]
    return {
        'common_points': len(common),
        'common_papers': len(dois),
        'base_mae_common': round(float(np.mean(all_b)), 3),
        'arm_mae_common': round(float(np.mean(all_a)), 3),
        'delta_mae': round(float(np.mean(all_a) - np.mean(all_b)), 3),
        'ci95': [round(float(np.percentile(deltas, 2.5)), 3),
                 round(float(np.percentile(deltas, 97.5)), 3)],
        'base_acc5_common': round(100.0 * float(np.mean([e <= 5.0 for e in all_b])), 2),
        'arm_acc5_common': round(100.0 * float(np.mean([e <= 5.0 for e in all_a])), 2),
    }


def main():
    import argparse
    import subprocess
    import ablation_eval as ae

    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default=None, help='e.g. 0/6 to run one independent shard')
    ap.add_argument('--workers', type=int, default=6, help='independent OS subprocess shards')
    ap.add_argument('--aggregate-only', action='store_true')
    args = ap.parse_args()

    t0 = time.time()
    fm = json.load(open(FROZEN_MAP, encoding='utf-8'))
    cmap = ae.frozen_lookup_map(fm)
    gt_all = ae.load_gt()
    maps = ae.load_mappings()
    doi_to_pdf = maps['doi_to_pdf']
    pdf_to_doi = {v: k for k, v in doi_to_pdf.items()}

    cks = []
    for p in sorted(glob.glob(os.path.join(ROOT, '_v16', 'ckpt', 'p*_pg*.json'))):
        d = json.load(open(p, encoding='utf-8'))
        panels = (d.get('vlm_raw') or {}).get('panels') or []
        if not any(pan.get('curves') and pan.get('x_ticks') for pan in panels):
            continue
        doi = pdf_to_doi.get(d.get('pdf'))
        if doi in gt_all:
            d['_doi'] = doi
            cks.append(d)
    bench_dois = sorted({c['_doi'] for c in cks})
    gt_subset = {d: gt_all[d] for d in bench_dois}

    if args.shard:
        si, sn = map(int, args.shard.split('/'))
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        cv2.setNumThreads(1)
        ycache = json.load(open(YOLO_CACHE_PATH, encoding='utf-8'))
        my_cks = [ck for i, ck in enumerate(cks) if i % sn == si]
        print(f'[shard {si}/{sn}] starting {len(my_cks)} pages', flush=True)
        for j, ck in enumerate(my_cks, 1):
            t1 = time.time()
            k, st = worker_process_page((ck, ycache.get(f"{ck['paper_id']}_{ck['page_num']}", {})))
            print(f'[shard {si}/{sn}] {j:2d}/{len(my_cks)} {k} {st} ({time.time()-t1:.1f}s)', flush=True)
        print(f'[shard {si}/{sn}] DONE in {time.time()-t0:.1f}s', flush=True)
        return

    print(f'=== L2-B & L3: {len(cks)} pages / {len(bench_dois)} papers ===', flush=True)
    ycache = precompute_yolo_cache(cks)

    if not args.aggregate_only:
        nw = max(1, args.workers)
        print(f'Phase B: Launching {nw} independent OS subprocess shards...', flush=True)
        procs = []
        for si in range(nw):
            cmd = [sys.executable, os.path.abspath(__file__), '--shard', f'{si}/{nw}']
            procs.append(subprocess.Popen(cmd, cwd=ROOT))
        codes = [p.wait() for p in procs]
        print(f'Phase B all {nw} shards finished with codes={codes} in {time.time()-t0:.1f}s', flush=True)
        if any(c != 0 for c in codes):
            raise RuntimeError(f'Some shards failed: {codes}')

    # Phase C: Aggregate & score
    print('Phase C: Aggregating & scoring all 16 arms...', flush=True)
    all_arm_names = list(ARMS.keys()) + ['L3_dpi_300']
    arm_records = {k: [] for k in all_arm_names}
    tier_dois = defaultdict(set)
    for ck in cks:
        key = f"{ck['paper_id']}_{ck['page_num']}"
        cp = os.path.join(CKPT_DIR, f'p{key}.json')
        if not os.path.exists(cp):
            continue
        data = json.load(open(cp, encoding='utf-8'))
        tier_dois[data['tier']].add(data['doi'])
        for aname in all_arm_names:
            arm_records[aname].extend(data['arms'].get(aname) or [])

    base_pts = extract_keyed_points(arm_records['L2B_M5_full_system'], cmap, gt_subset, doi_to_pdf, ae)
    gt_simple = {d: gt_subset[d] for d in tier_dois['simple_moderate'] if d in gt_subset}
    gt_hard = {d: gt_subset[d] for d in tier_dois['hard_crowded'] if d in gt_subset}

    summary = {}
    for aname in all_arm_names:
        recs = arm_records[aname]
        sc = score_records(recs, cmap, gt_subset, doi_to_pdf, ae)
        pts = extract_keyed_points(recs, cmap, gt_subset, doi_to_pdf, ae)
        if aname != 'L2B_M5_full_system':
            sc['common_vs_full_co2'] = paired_common_bootstrap(base_pts, pts, 'co2_conversion')
            sc['common_vs_full_ch4'] = paired_common_bootstrap(base_pts, pts, 'ch4_selectivity')
        sc_s = score_records(recs, cmap, gt_simple, doi_to_pdf, ae)
        sc_h = score_records(recs, cmap, gt_hard, doi_to_pdf, ae)
        sc['by_difficulty'] = {
            'simple_moderate': {'co2': sc_s['co2'], 'ch4': sc_s['ch4']},
            'hard_crowded': {'co2': sc_h['co2'], 'ch4': sc_h['ch4']},
        }
        summary[aname] = sc
        c2, c4 = sc['co2'], sc['ch4']
        d_co2 = (sc.get('common_vs_full_co2') or {}).get('delta_mae', 0.0)
        print(f"  [{aname:27s}] n={sc['records']:5d} "
              f"CO2={c2['mae']} (med={c2['median_ae']}, cov={c2['coverage_pct']}%, @5pp={c2['acc_5pp_pct']}%, d={d_co2:+.2f}) "
              f"CH4={c4['mae']} (cov={c4['coverage_pct']}%) flag={sc['quality_flagged_pct']}%", flush=True)

    payload = {
        'created': datetime.datetime.now().isoformat(),
        'elapsed_s': round(time.time() - t0, 1),
        'n_pages': len(cks),
        'n_papers': len(bench_dois),
        'tier_paper_counts': {k: len(v) for k, v in tier_dois.items()},
        'frozen_map': 'frozen_integrity_v6.json',
        'arms': summary,
    }
    json.dump(payload, open(os.path.join(OUT_DIR, 'L2B_L3_99pages_results.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2, default=_jdefault)

    cols = ['arm', 'records', 'matched_catalysts',
            'co2_cov', 'co2_mae', 'co2_med', 'co2_acc5', 'co2_rho',
            'co2_common_delta', 'co2_common_ci_lo', 'co2_common_ci_hi', 'co2_common_n',
            'ch4_cov', 'ch4_mae', 'ch4_med', 'ch4_acc5', 'ch4_rho',
            'ch4_common_delta', 'flagged_pct', 'severe_eq',
            'hard_co2_mae', 'hard_co2_cov', 'simple_co2_mae', 'simple_co2_cov']
    with open(os.path.join(OUT_DIR, 'L2B_L3_99pages_summary.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for aname, sc in summary.items():
            cc2 = sc.get('common_vs_full_co2') or {}
            cc4 = sc.get('common_vs_full_ch4') or {}
            ci2 = cc2.get('ci95') or [None, None]
            w.writerow({
                'arm': aname, 'records': sc['records'], 'matched_catalysts': sc['matched_catalysts'],
                'co2_cov': sc['co2']['coverage_pct'], 'co2_mae': sc['co2']['mae'],
                'co2_med': sc['co2']['median_ae'], 'co2_acc5': sc['co2']['acc_5pp_pct'],
                'co2_rho': sc['co2']['spearman'],
                'co2_common_delta': cc2.get('delta_mae'),
                'co2_common_ci_lo': ci2[0], 'co2_common_ci_hi': ci2[1],
                'co2_common_n': cc2.get('common_points'),
                'ch4_cov': sc['ch4']['coverage_pct'], 'ch4_mae': sc['ch4']['mae'],
                'ch4_med': sc['ch4']['median_ae'], 'ch4_acc5': sc['ch4']['acc_5pp_pct'],
                'ch4_rho': sc['ch4']['spearman'],
                'ch4_common_delta': cc4.get('delta_mae'),
                'flagged_pct': sc['quality_flagged_pct'], 'severe_eq': sc['quality_severe_eq'],
                'hard_co2_mae': sc['by_difficulty']['hard_crowded']['co2']['mae'],
                'hard_co2_cov': sc['by_difficulty']['hard_crowded']['co2']['coverage_pct'],
                'simple_co2_mae': sc['by_difficulty']['simple_moderate']['co2']['mae'],
                'simple_co2_cov': sc['by_difficulty']['simple_moderate']['co2']['coverage_pct'],
            })
    print(f'Done in {payload["elapsed_s"]}s -> _ablation_v2/L2B_L3_99pages_results.json', flush=True)


if __name__ == '__main__':
    main()
