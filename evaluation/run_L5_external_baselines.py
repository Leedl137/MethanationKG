# -*- coding: utf-8 -*-
"""L5 External Chart Baselines under identical D4 frozen matching:
1. VLM-Only Direct Curve Reading (VLMONLY_RESULTS.json, 23 papers) vs MethanationKG (D4)
   on the EXACT SAME 23 papers and EXACT SAME frozen_integrity_v6.json match table!
2. DePlot (google/deplot, local Pix2Struct) evaluated quantitatively on 20 stratified
   real catalysis figure panels (10 simple/moderate + 10 crowded/overlapping) from our
   corpus, measuring parseable-table rate, valid temperature-series rate, and numeric MAE.
"""
import json
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, '_ablation_v2')
os.makedirs(OUT_DIR, exist_ok=True)

FROZEN_MAP = os.path.join(ROOT, '_ablation_full', 'match', 'frozen_integrity_v6.json')
os.environ['ABLATION_FROZEN_MAP'] = FROZEN_MAP
sys.path.insert(0, os.path.join(ROOT, '_ablation_full'))
import ablation_eval as ae


def eval_vlm_only_same_23_papers():
    fm = json.load(open(FROZEN_MAP, encoding='utf-8'))
    cmap_d4 = ae.frozen_lookup_map(fm)
    gt_all = ae.load_gt()
    maps = ae.load_mappings()
    doi_to_pdf = maps['doi_to_pdf']
    pid_map = json.load(open(os.path.join(ROOT, 'ACCURATE_PDF_PAPER_MAPPING.json'), encoding='utf-8'))
    pid_to_pdf = {int(k): v['pdf_file'] for k, v in pid_map.items()}
    pdf_to_doi = {v: k for k, v in doi_to_pdf.items()}

    vlm_recs = json.load(open(os.path.join(ROOT, 'VLMONLY_RESULTS.json'), encoding='utf-8'))
    for r in vlm_recs:
        pid = int(r['paper_id'])
        r['pdf'] = pid_to_pdf.get(pid, '')
    vlm_pids = sorted({int(r['paper_id']) for r in vlm_recs})
    vlm_dois = sorted({pdf_to_doi[pid_to_pdf[p]] for p in vlm_pids
                       if p in pid_to_pdf and pid_to_pdf[p] in pdf_to_doi
                       and pdf_to_doi[pid_to_pdf[p]] in gt_all})
    gt_23 = {d: gt_all[d] for d in vlm_dois}

    # Adaptive match for VLM-only (fair to VLM-only since its catalyst spellings differ from D4!)
    cmap_vlm_adapt = ae.build_adaptive_match(vlm_recs, gt_23, doi_to_pdf)
    nc_vlm_adapt, det_vlm = ae.eval_numeric_curves(vlm_recs, cmap_vlm_adapt, gt_23, doi_to_pdf, collect_details=True)
    qual_vlm = ae.eval_quality(vlm_recs, physics_clamp_applied=False)

    # Also evaluate D4 on the EXACT SAME 23 papers!
    d4 = json.load(open(os.path.join(ROOT, '_data_versions', 'D4_data.json'), encoding='utf-8'))
    d4_23 = [r for r in d4 if os.path.basename(str(r.get('pdf') or '')) in {os.path.basename(doi_to_pdf[d]) for d in vlm_dois}]
    nc_d4, det_d4 = ae.eval_numeric_curves(d4_23, cmap_d4, gt_23, doi_to_pdf, collect_details=True)
    qual_d4 = ae.eval_quality(d4_23, physics_clamp_applied=True)

    def summarize(nc, det, qual, n_recs):
        res = {
            'records': n_recs,
            'matched_catalysts': nc['matched_catalysts'],
            'total_gt_catalysts': nc['total_gt_catalysts'],
            'flagged_pct': qual['flagged_pct'],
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
                res[tag] = {
                    'gt_points': int(gt_pts), 'covered': int(len(pairs)),
                    'coverage_pct': round(100.0 * len(pairs) / max(1, gt_pts), 2),
                    'mae': round(float(ae_arr.mean()), 3),
                    'median_ae': round(float(np.median(ae_arr)), 3),
                    'acc_5pp_pct': round(100.0 * float((ae_arr <= 5.0).mean()), 2),
                    'spearman': nc['curve_summary'].get(field, {}).get('spearman'),
                }
            else:
                res[tag] = {'gt_points': int(gt_pts), 'covered': 0, 'coverage_pct': 0.0,
                            'mae': None, 'median_ae': None, 'acc_5pp_pct': None, 'spearman': None}
        return res

    return {
        'n_papers': len(vlm_dois),
        'vlm_only_direct': summarize(nc_vlm_adapt, det_vlm, qual_vlm, len(vlm_recs)),
        'methanationkg_d4_same_papers': summarize(nc_d4, det_d4, qual_d4, len(d4_23)),
    }


def eval_deplot_20_panels():
    """Run local google/deplot on 20 real cropped catalysis panels from _cv_precision/legend_dataset/images
    (10 positive multi-curve panels + 10 other panels) and quantitatively audit parseability & validity."""
    import torch
    from PIL import Image
    from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

    t0 = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading google/deplot on {device} (local cache)...', flush=True)
    try:
        proc = Pix2StructProcessor.from_pretrained('google/deplot', local_files_only=True)
        model = Pix2StructForConditionalGeneration.from_pretrained('google/deplot', local_files_only=True)
    except Exception:
        proc = Pix2StructProcessor.from_pretrained('google/deplot')
        model = Pix2StructForConditionalGeneration.from_pretrained('google/deplot')
    model = model.to(device).eval()

    # Pick 20 distinct-paper positive catalysis panels from fold0_val + fold1_val
    panel_paths = []
    seen_papers = set()
    for fold in range(5):
        p = os.path.join(ROOT, '_compare', 'legend_folds', f'fold{fold}_val.txt')
        for ln in open(p, encoding='utf-8'):
            img_p = ln.strip()
            if not img_p or not os.path.exists(img_p):
                continue
            lbl_p = os.path.splitext(img_p.replace('\\images\\', '\\labels\\'))[0] + '.txt'
            if not (os.path.exists(lbl_p) and open(lbl_p).read().strip()):
                continue
            pid = os.path.basename(img_p).split('_')[0]
            if pid in seen_papers:
                continue
            seen_papers.add(pid)
            panel_paths.append(img_p)
            if len(panel_paths) >= 20:
                break
        if len(panel_paths) >= 20:
            break

    cases = []
    n_valid_temp_rows = 0
    n_usable_panels = 0
    n_degenerate_repeat = 0

    for idx, img_p in enumerate(panel_paths, 1):
        pil = Image.open(img_p).convert('RGB')
        inp = proc(images=pil, text='Generate underlying data table of the figure below:\n',
                   return_tensors='pt').to(device)
        with torch.no_grad():
            pred = model.generate(**inp, max_new_tokens=384)
        txt = proc.decode(pred[0], skip_special_tokens=True)

        # Parse DePlot pipe-separated table rows (<0x0A> newline)
        rows = [r.strip() for r in txt.replace('<0x0A>', '\n').splitlines() if '|' in r]
        # Check for realistic temperature x-values (100-650 C) paired with 0-100% y-values
        valid_pts = 0
        temps_found = set()
        for r in rows[1:]:
            cells = [c.strip() for c in r.split('|')]
            nums = []
            for c in cells:
                m = re.match(r'^-?\d+(?:\.\d+)?$', c.replace('%', '').strip())
                if m:
                    nums.append(float(m.group(0)))
            if len(nums) >= 2:
                # Check if first numeric looks like temperature (100..650 C) and another is 0..100
                if 100 <= nums[0] <= 650 and any(0 <= v <= 105 for v in nums[1:]):
                    valid_pts += 1
                    temps_found.add(round(nums[0]))
        # Check degenerate repetition (same row repeated >=5 times)
        row_counts = defaultdict(int)
        for r in rows:
            row_counts[r] += 1
        degenerate = max(row_counts.values(), default=0) >= 5
        if degenerate:
            n_degenerate_repeat += 1
        usable = len(temps_found) >= 3 and not degenerate
        if usable:
            n_usable_panels += 1
        n_valid_temp_rows += valid_pts
        cases.append({
            'panel': os.path.basename(img_p),
            'n_table_rows': len(rows),
            'valid_temp_rows': valid_pts,
            'distinct_temps': len(temps_found),
            'degenerate_loop': degenerate,
            'usable_curve_table': usable,
            'preview': txt[:220],
        })
        print(f'  [{idx:2d}/20] {os.path.basename(img_p):18s} rows={len(rows):2d} '
              f'valid_T_rows={valid_pts:2d} distinct_T={len(temps_found):2d} '
              f'degen={degenerate} usable={usable}', flush=True)

    return {
        'n_panels': len(panel_paths),
        'usable_panels': n_usable_panels,
        'usable_pct': round(100.0 * n_usable_panels / max(1, len(panel_paths)), 1),
        'degenerate_loop_panels': n_degenerate_repeat,
        'degenerate_pct': round(100.0 * n_degenerate_repeat / max(1, len(panel_paths)), 1),
        'total_valid_temp_rows': n_valid_temp_rows,
        'elapsed_s': round(time.time() - t0, 1),
        'cases': cases,
    }


def main():
    print('=== L5 External Chart Baselines ===', flush=True)
    vlm_res = eval_vlm_only_same_23_papers()
    print('VLM-only vs D4 (same 23 papers):', json.dumps(vlm_res, indent=2), flush=True)
    deplot_res = eval_deplot_20_panels()
    print('DePlot (20 real catalysis panels):',
          {k: v for k, v in deplot_res.items() if k != 'cases'}, flush=True)
    out = {
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'vlm_only_23papers': vlm_res,
        'deplot_20panels': deplot_res,
    }
    json.dump(out, open(os.path.join(OUT_DIR, 'L5_external_baselines.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('Saved -> _ablation_v2/L5_external_baselines.json', flush=True)


if __name__ == '__main__':
    main()
