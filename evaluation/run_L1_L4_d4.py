# -*- coding: utf-8 -*-
"""L1 (Channel-Level) & L4 (Data Governance / Strictness / Tiering / Y-Randomization)
Unified Ablation Suite anchored on D4 (integrity_full, frozen_integrity_v6.json).

Zero API calls; deterministic local replay and evaluation.
Outputs written strictly under _ablation_v2/.
"""
import copy
import csv
import datetime
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, '_ablation_v2')
os.makedirs(OUT_DIR, exist_ok=True)

FROZEN_MAP = os.path.join(ROOT, '_ablation_full', 'match', 'frozen_integrity_v6.json')
os.environ['ABLATION_FROZEN_MAP'] = FROZEN_MAP

sys.path.insert(0, os.path.join(ROOT, '_ablation_full'))
sys.path.insert(0, os.path.join(ROOT, '_cv_precision'))
import ablation_builders as B
import ablation_eval as ae
import tracer as T


def _jdefault(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f'Not serializable: {type(o)}')


def load_cmap(frozen_path=FROZEN_MAP):
    d = json.load(open(frozen_path, encoding='utf-8'))
    return ae.frozen_lookup_map(d), d


def _record_phys_tags(r):
    """Exact port of ablation_eval.eval_quality per-record tags."""
    sf = ae.sf
    t = sf(r.get('temperature_c'))
    x = sf(r.get('co2_conversion_percent'))
    s = sf(r.get('ch4_selectivity_percent'))
    p = sf(r.get('pressure_mpa'))
    ratio = sf(r.get('h2_co2_ratio'))
    tags = []
    if t is not None and x is not None:
        ce = ae._x_eq(t, p if p is not None and 0.01 <= p <= 10 else 0.1,
                      ratio if ratio is not None and 0.9 <= ratio <= 12 else 4.0)
        if x > ce + 15:
            tags.append('R1_eq_severe')
        elif x > ce + 5:
            tags.append('R1_eq_mild')
    if s is not None and s > 101:
        tags.append('R2_S_over100')
    if x is not None and x > 101:
        tags.append('R2_X_over100')
    if t is not None:
        if t > 1200:
            tags.append('R3_temp_over1200')
        elif 900 < t <= 1200:
            tags.append('R3_temp_K_confusion')
        elif t < 0:
            tags.append('R3_temp_negative')
    for f_, lim, name in [('ni_loading_wt_pct', 100, 'ni_loading'),
                          ('bet_surface_m2g', 1500, 'bet'),
                          ('ni_size_nm', 100, 'ni_size'),
                          ('dispersion_pct', 101, 'dispersion'),
                          ('degree_of_reduction_pct', 101, 'reduction_degree')]:
        v = sf(r.get(f_))
        if v is not None and (v < 0 or v > lim):
            tags.append(f'R3_{name}')
    ghsv = sf(r.get('ghsv_ml_g_h'))
    if ghsv is not None and (ghsv < 50 or ghsv > 200000):
        tags.append('R3_ghsv')
    return tags


def compute_k3_fill_map():
    """Exact diff between FINAL_COMPLETE_V14_QC and FINAL_COMPLETE_V15.backup_pre_vlmfix
    to identify exactly which fields K3 filled per (paper_id, norm_catalyst)."""
    v14 = json.load(open(os.path.join(ROOT, 'FINAL_COMPLETE_V14_QC.json'), encoding='utf-8'))
    v15 = json.load(open(os.path.join(ROOT, 'FINAL_COMPLETE_V15.backup_pre_vlmfix.json'), encoding='utf-8'))
    # Index V14 non-null fields per (paper_id, norm_name)
    v14_has = defaultdict(set)
    for r in v14:
        pid = r.get('paper_id')
        for nm in (r.get('catalyst_name'), r.get('catalyst_name_original')):
            if nm:
                k = (pid, T.norm_name(nm))
                for f in B.FILL_FIELDS:
                    if r.get(f) is not None:
                        v14_has[k].add(f)
    # Identify fields present in v15 |k3_v15 records that were absent in v14
    k3_added = defaultdict(set)
    for r in v15:
        if 'k3_v15' not in str(r.get('source') or ''):
            continue
        pid = r.get('paper_id')
        for nm in (r.get('catalyst_name'), r.get('catalyst_name_original')):
            if nm:
                k = (pid, T.norm_name(nm))
                for f in B.FILL_FIELDS:
                    if r.get(f) is not None and f not in v14_has[k]:
                        k3_added[k].add(f)
    return k3_added


def build_d4_minus_k3(d4, k3_added):
    out = []
    reverted_fields = 0
    dropped_pure = 0
    for r in d4:
        src = str(r.get('source') or '')
        if src == 'k3_fulltext_v15':
            dropped_pure += 1
            continue
        nr = copy.deepcopy(r)
        if 'k3_v15' in src:
            pid = nr.get('paper_id')
            fields_to_clear = set()
            for nm in (nr.get('catalyst_name'), nr.get('catalyst_name_original')):
                if nm:
                    fields_to_clear |= k3_added.get((pid, T.norm_name(nm)), set())
            for f in fields_to_clear:
                if nr.get(f) is not None:
                    nr[f] = None
                    reverted_fields += 1
            nr['source'] = '|'.join(p for p in src.split('|') if p != 'k3_v15')
        out.append(nr)
    print(f'  [d4_minus_k3] dropped_pure={dropped_pure}, reverted_fields={reverted_fields}')
    return out


def eval_y_randomization(records, seeds=(101, 102, 103, 104, 105)):
    """Exact same LightGBM 5-fold GroupKFold pipeline as ablation_eval.eval_ml_baseline,
    comparing true y vs shuffled y across 5 random seeds (and random-split R2)."""
    import lightgbm as lgb
    import pandas as pd
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupKFold, KFold
    from sklearn.preprocessing import LabelEncoder

    df = pd.DataFrame(records)

    def ns(x):
        if pd.isna(x):
            return 'Other'
        xl = str(x).lower()
        for k, v in [('al2o3', 'Al2O3'), ('alumina', 'Al2O3'), ('sio2', 'SiO2'),
                     ('silica', 'SiO2'), ('ceo2', 'CeO2'), ('ceria', 'CeO2'),
                     ('zro2', 'ZrO2'), ('zirconia', 'ZrO2')]:
            if k in xl:
                return v
        return 'Other'

    def np_(x):
        xl = str(x).lower()
        for k, v in [('hydrothermal', 'hydrothermal'), ('co-precip', 'co-precipitation'),
                     ('coprecip', 'co-precipitation'), ('sol-gel', 'sol-gel'),
                     ('impregn', 'impregnation')]:
            if k in xl:
                return v
        return 'other'

    df['support_norm'] = df['support'].apply(ns)
    df['prep_norm'] = df['preparation_method'].apply(np_)
    num_cols = ['promoter_1_content', 'co2_conversion_percent', 'ch4_selectivity_percent',
                'ni_loading_wt_pct', 'dispersion_pct', 'temperature_c',
                'calcination_temperature_c', 'calcination_time_h', 'reduction_temperature_c',
                'bet_surface_m2g', 'ni_size_nm', 'ghsv_ml_g_h', 'h2_co2_ratio',
                'pore_volume_cm3g', 'pore_size_nm', 'pressure_mpa']
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c), errors='coerce')
    df['s_enc'] = LabelEncoder().fit_transform(df['support_norm'])
    df['p_enc'] = LabelEncoder().fit_transform(df['prep_norm'])
    BASE = ['ni_loading_wt_pct', 's_enc', 'p_enc', 'calcination_temperature_c',
            'calcination_time_h', 'reduction_temperature_c', 'bet_surface_m2g',
            'ni_size_nm', 'dispersion_pct', 'pore_volume_cm3g', 'pore_size_nm',
            'promoter_1_content', 'temperature_c', 'ghsv_ml_g_h', 'h2_co2_ratio',
            'pressure_mpa']
    d = df[(df['co2_conversion_percent'].notna()) & (df['co2_conversion_percent'] >= 0)
           & (df['co2_conversion_percent'] <= 100) & df['paper_id'].notna()].copy()
    d = d[~((d['temperature_c'] < 250) & (d['co2_conversion_percent'] > 50))]
    d = d[~((d['temperature_c'] > 500) & (d['co2_conversion_percent'] < 5))]

    def xeq(T_):
        if pd.isna(T_):
            return None
        for lim, v in [(200, 99.0), (250, 95.0), (300, 85.0), (350, 60.0),
                       (400, 35.0), (450, 18.0)]:
            if T_ < lim:
                return v
        return 8.0

    d['Xeq'] = d['temperature_c'].apply(xeq)
    d['X_norm'] = (d['co2_conversion_percent'] / d['Xeq'] * 100).clip(0, 200)
    d = d[d['X_norm'].notna() & np.isfinite(d['X_norm'])].copy()
    params = dict(objective='regression', n_estimators=300, learning_rate=0.05,
                  num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, verbose=-1)
    X = d[BASE]
    y = d['X_norm'].values
    g = d['paper_id'].values

    # True grouped + random
    preds_g = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.LGBMRegressor(**params)
        m.fit(X.iloc[tr], y[tr])
        preds_g[te] = m.predict(X.iloc[te])
    r2_grouped = float(r2_score(y, preds_g))

    preds_r = np.zeros(len(y))
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(X):
        m = lgb.LGBMRegressor(**params)
        m.fit(X.iloc[tr], y[tr])
        preds_r[te] = m.predict(X.iloc[te])
    r2_random = float(r2_score(y, preds_r))

    # Y-randomization (shuffle y across records)
    y_rand_r2s = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        y_shuf = rng.permutation(y)
        pr = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y_shuf, g):
            m = lgb.LGBMRegressor(**params)
            m.fit(X.iloc[tr], y_shuf[tr])
            pr[te] = m.predict(X.iloc[te])
        y_rand_r2s.append(round(float(r2_score(y_shuf, pr)), 4))

    return {
        'n_samples': int(len(d)),
        'n_papers': int(d['paper_id'].nunique()),
        'grouped_r2': round(r2_grouped, 4),
        'random_r2': round(r2_random, 4),
        'y_randomization_r2s': y_rand_r2s,
        'y_randomization_mean': round(float(np.mean(y_rand_r2s)), 4),
        'y_randomization_sd': round(float(np.std(y_rand_r2s, ddof=1)), 4),
    }


def eval_arm(name, records, cmap, gt_by_doi, doi_to_pdf, norm_mode='auto', run_ml=True):
    t0 = time.time()
    if norm_mode == 'auto':
        norm_mode = ae.norm_mode_for(records, name)
    nc, nc_details = ae.eval_numeric_curves(records, cmap, gt_by_doi, doi_to_pdf, collect_details=True)
    cat, _cat_det = ae.eval_categorical(records, norm_mode=norm_mode, collect_details=True)
    qual = ae.eval_quality(records, physics_clamp_applied=True)
    prosp = ae.eval_prospective(records, norm_mode=norm_mode)
    ml = ae.eval_ml_baseline(records) if run_ml else {'status': 'skipped'}
    cov = ae.coverage_metrics(records, doi_to_pdf)

    # Extra curve metrics: Acc@5pp, Acc@10pp, RMSE, exact point pairs by doi
    extra_curves = {}
    for field, tag in (('co2_conversion', 'co2'), ('ch4_selectivity', 'ch4')):
        pairs = []
        gt_pts = 0
        for doi, cd in nc_details['curves'].items():
            fc = cd.get(field)
            if fc:
                pairs.extend(fc['pairs'])
                gt_pts += fc['gt_points']
        if pairs:
            g = np.array([p[0] for p in pairs])
            iv = np.array([p[1] for p in pairs])
            ae_arr = np.abs(g - iv)
            extra_curves[tag] = {
                'gt_points': int(gt_pts),
                'covered': int(len(pairs)),
                'coverage_pct': round(100.0 * len(pairs) / gt_pts, 2) if gt_pts else 0.0,
                'mae': round(float(ae_arr.mean()), 3),
                'median_ae': round(float(np.median(ae_arr)), 3),
                'rmse': round(float(np.sqrt(np.mean(ae_arr ** 2))), 3),
                'acc_5pp_pct': round(100.0 * float((ae_arr <= 5.0).mean()), 2),
                'acc_10pp_pct': round(100.0 * float((ae_arr <= 10.0).mean()), 2),
                'spearman': nc['curve_summary'].get(field, {}).get('spearman'),
            }
        else:
            extra_curves[tag] = {
                'gt_points': int(gt_pts), 'covered': 0, 'coverage_pct': 0.0,
                'mae': None, 'median_ae': None, 'rmse': None,
                'acc_5pp_pct': None, 'acc_10pp_pct': None, 'spearman': None,
            }

    # Count distinct temperature-resolved performance points
    perf_pts = sum(1 for r in records
                   if any(ae.sf(r.get(k)) is not None for k in (
                       'co2_conversion_percent', 'ch4_selectivity_percent',
                       'ch4_yield_percent', 'co_selectivity_percent', 'co_yield_percent'))
                   and ae.sf(r.get('temperature_c')) is not None)

    out = {
        'arm': name,
        'norm_mode': norm_mode,
        'records': len(records),
        'perf_points': perf_pts,
        'papers': cov['papers_with_pdf'],
        'matched_catalysts': nc['matched_catalysts'],
        'total_gt_catalysts': nc['total_gt_catalysts'],
        'cat_macro_f1': cat['macro_avg'],
        'cat_method_f1': cat['preparation_method']['f1'],
        'cat_support_f1': cat['support']['f1'],
        'cat_promoter_f1': cat['promoter']['f1'],
        'numeric_macro_f1': nc['macro_f1'],
        'co2': extra_curves['co2'],
        'ch4': extra_curves['ch4'],
        'quality_flagged_records': qual['flagged_records'],
        'quality_flagged_pct': qual['flagged_pct'],
        'quality_severe_eq': qual['severe_eq_violations'],
        'ml_grouped_r2': ml.get('grouped_r2'),
        'ml_n_samples': ml.get('n_samples'),
        'ml_status': ml.get('status'),
        'prospective_core': prosp.get('core'),
        'prospective_coverage': prosp.get('coverage'),
        'elapsed_s': round(time.time() - t0, 1),
    }
    print(f"  [{name:26s}] n={out['records']:5d} perf={perf_pts:5d} "
          f"match={out['matched_catalysts']:3d}/385 catF1={out['cat_macro_f1']:.3f} "
          f"numF1={out['numeric_macro_f1']:.3f} "
          f"CO2={out['co2']['mae']} ({out['co2']['coverage_pct']}%, @5pp={out['co2']['acc_5pp_pct']}%) "
          f"CH4={out['ch4']['mae']} ({out['ch4']['coverage_pct']}%) "
          f"flag={out['quality_flagged_pct']}% R2={out['ml_grouped_r2']} "
          f"({out['elapsed_s']}s)", flush=True)
    return out, nc_details


def paired_paper_bootstrap(base_det, arm_det, field='co2_conversion', n_boot=1000, seed=42):
    """Paired paper-level bootstrap delta MAE (arm - base) on ALL papers
    plus strict paper-level comparison."""
    dois = sorted(set(base_det['curves']) | set(arm_det['curves']))
    base_pp, arm_pp = {}, {}
    for d in dois:
        bp = base_det['curves'].get(d, {}).get(field, {}).get('pairs', [])
        ap = arm_det['curves'].get(d, {}).get(field, {}).get('pairs', [])
        if bp:
            ba = [abs(x - y) for x, y in bp]
            base_pp[d] = (sum(ba), len(ba))
        if ap:
            aa = [abs(x - y) for x, y in ap]
            arm_pp[d] = (sum(aa), len(aa))
    common_dois = sorted(set(base_pp) & set(arm_pp))
    if len(common_dois) < 5:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        samp = [rng.choice(common_dois) for _ in common_dois]
        bs = sum(base_pp[d][0] for d in samp)
        bn = sum(base_pp[d][1] for d in samp)
        as_ = sum(arm_pp[d][0] for d in samp)
        an = sum(arm_pp[d][1] for d in samp)
        if bn and an:
            deltas.append(as_ / an - bs / bn)
    obs = (sum(arm_pp[d][0] for d in common_dois) / sum(arm_pp[d][1] for d in common_dois)
           - sum(base_pp[d][0] for d in common_dois) / sum(base_pp[d][1] for d in common_dois))
    return {
        'common_papers': len(common_dois),
        'delta_mae': round(float(obs), 3),
        'ci95': [round(float(np.percentile(deltas, 2.5)), 3),
                 round(float(np.percentile(deltas, 97.5)), 3)],
    }


def main():
    print('=== L1 & L4 Unified Ablation on D4 (frozen_integrity_v6) ===', flush=True)
    cmap, fm_meta = load_cmap()
    gt_by_doi = ae.load_gt()
    maps = ae.load_mappings()
    doi_to_pdf = maps['doi_to_pdf']

    d4 = json.load(open(os.path.join(ROOT, '_data_versions', 'D4_data.json'), encoding='utf-8'))
    d5 = json.load(open(os.path.join(ROOT, '_data_versions', 'D5_data.json'), encoding='utf-8'))
    d3 = json.load(open(os.path.join(ROOT, '_data_versions', 'D3_data.json'), encoding='utf-8'))
    d2 = json.load(open(os.path.join(ROOT, '_data_versions', 'D2_data.json'), encoding='utf-8'))
    d1 = json.load(open(os.path.join(ROOT, '_data_versions', 'D1_data.json'), encoding='utf-8'))

    print('Computing exact K3 field-fill diff map...', flush=True)
    k3_added = compute_k3_fill_map()

    # Build L1 arms (anchored on D4)
    k3_only_rec, _ = B.build_variant('k3_only')
    tb_p3_r1, _ = B.build_p3_variant('text_bulk_only_p3', 1)
    tb_k3_p3_r1, _ = B.build_p3_variant('text_bulk_plus_k3_p3', 1)

    d4_vision_only = [r for r in d4 if ae.classify_source(r.get('source')) == 'vision']
    d4_minus_vlm_table = [r for r in d4 if 'vision_table' not in str(r.get('source') or '').lower()]
    d4_minus_text_bulk = [r for r in d4 if not (
        ae.classify_source(r.get('source')) == 'text'
        and 'k3' not in str(r.get('source') or '').lower())]
    d4_minus_k3 = build_d4_minus_k3(d4, k3_added)

    # Build L4 governance / tiering / physics arms (anchored on D4)
    d4_physics_clean = [r for r in d4 if not _record_phys_tags(r)]
    d4_no_severe = [r for r in d4 if not any(
        t in ('R1_eq_severe', 'R2_X_over100', 'R2_S_over100', 'R3_temp_over1200', 'R3_temp_negative')
        for t in _record_phys_tags(r))]
    # Core vs Coverage tiers (exact same definition as ablation_eval.eval_prospective)
    d4_core_only = [r for r in d4 if ae.classify_source(r.get('source')) != 'vision'
                    or 'vision_table' in str(r.get('source') or '').lower()
                    or str(r.get('tier') or '') == 'core']
    d4_coverage_only = [r for r in d4 if str(r.get('tier') or '') == 'coverage']
    # High-recall raw pre-selection (D4 + rejected nonselected curves from direct_evidence)
    de_path = os.path.join(ROOT, '_ablation_full', 'variants', 'full_integrity_v6_direct_evidence.json')
    d4_with_rejected = list(d4)
    if os.path.exists(de_path):
        de = json.load(open(de_path, encoding='utf-8'))
        for item in de:
            rec = item.get('record')
            if isinstance(rec, dict):
                d4_with_rejected.append(rec)

    arms = [
        # L1: Channel-level
        ('L1_text_bulk_only_p3', tb_p3_r1, 'auto', True),
        ('L1_k3_only', k3_only_rec, 'auto', True),
        ('L1_minus_cv_p3', tb_k3_p3_r1, 'auto', True),
        ('L1_vision_only_d4', d4_vision_only, 'auto', True),
        ('L1_d4_minus_k3', d4_minus_k3, 'auto', True),
        ('L1_d4_minus_vlm_table', d4_minus_vlm_table, 'auto', True),
        ('L1_d4_minus_text_bulk', d4_minus_text_bulk, 'auto', True),
        ('L1_d4_minus_norm', d4, 'raw', False),
        ('L1_d4_full', d4, 'auto', True),
        # L4: Data governance, strictness & tiering (all under same D4 frozen map!)
        ('L4_d1_reference_v9', d1, 'auto', True),
        ('L4_d2_canonical_v8', d2, 'auto', True),
        ('L4_d3_final_canon', d3, 'auto', True),
        ('L4_d4_raw_no_select', d4_with_rejected, 'auto', True),
        ('L4_d4_physics_clean', d4_physics_clean, 'auto', True),
        ('L4_d4_no_severe_phys', d4_no_severe, 'auto', True),
        ('L4_d5_strict', d5, 'auto', True),
        ('L4_d4_core_subset', d4_core_only, 'auto', False),
        ('L4_d4_coverage_subset', d4_coverage_only, 'auto', True),
    ]

    results = {}
    details = {}
    for name, recs, nmode, do_ml in arms:
        res, det = eval_arm(name, recs, cmap, gt_by_doi, doi_to_pdf, norm_mode=nmode, run_ml=do_ml)
        results[name] = res
        details[name] = det

    # Paired paper bootstrap vs L1_d4_full
    base_det = details['L1_d4_full']
    for name, det in details.items():
        if name == 'L1_d4_full':
            continue
        results[name]['paired_vs_d4_co2'] = paired_paper_bootstrap(base_det, det, 'co2_conversion')
        results[name]['paired_vs_d4_ch4'] = paired_paper_bootstrap(base_det, det, 'ch4_selectivity')

    # Add classical Dict+Regex baseline from _exp_dict_baseline.json
    dict_base = json.load(open(os.path.join(ROOT, '_exp_dict_baseline.json'), encoding='utf-8'))

    # Run Y-randomization on D4 (5 seeds) and D5 (3 seeds)
    print('\nRunning Y-randomization negative controls on D4 & D5...', flush=True)
    yr_d4 = eval_y_randomization(d4, seeds=(101, 102, 103, 104, 105))
    yr_d5 = eval_y_randomization(d5, seeds=(101, 102, 103))
    print('  D4 Y-rand:', yr_d4, flush=True)
    print('  D5 Y-rand:', yr_d5, flush=True)

    payload = {
        'created': datetime.datetime.now().isoformat(),
        'frozen_map': 'frozen_integrity_v6.json',
        'frozen_gt_catalysts_matched': fm_meta['n_matched'],
        'dict_regex_baseline': dict_base,
        'y_randomization': {'d4': yr_d4, 'd5': yr_d5},
        'arms': results,
    }
    json.dump(payload, open(os.path.join(OUT_DIR, 'L1_L4_d4_results.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2, default=_jdefault)

    # Write flat CSV
    cols = ['arm', 'records', 'perf_points', 'matched_catalysts', 'cat_macro_f1',
            'cat_method_f1', 'cat_support_f1', 'cat_promoter_f1', 'numeric_macro_f1',
            'co2_cov', 'co2_mae', 'co2_med', 'co2_acc5', 'co2_rho',
            'ch4_cov', 'ch4_mae', 'ch4_med', 'ch4_acc5', 'ch4_rho',
            'flagged_pct', 'severe_eq', 'ml_r2', 'ml_n',
            'prosp_core_pp', 'prosp_core_p', 'prosp_cov_pp', 'prosp_cov_p']
    with open(os.path.join(OUT_DIR, 'L1_L4_d4_summary.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name, r in results.items():
            pc = r.get('prospective_core') or {}
            pv = r.get('prospective_coverage') or {}
            w.writerow({
                'arm': name, 'records': r['records'], 'perf_points': r['perf_points'],
                'matched_catalysts': r['matched_catalysts'],
                'cat_macro_f1': r['cat_macro_f1'],
                'cat_method_f1': r['cat_method_f1'],
                'cat_support_f1': r['cat_support_f1'],
                'cat_promoter_f1': r['cat_promoter_f1'],
                'numeric_macro_f1': r['numeric_macro_f1'],
                'co2_cov': r['co2']['coverage_pct'], 'co2_mae': r['co2']['mae'],
                'co2_med': r['co2']['median_ae'], 'co2_acc5': r['co2']['acc_5pp_pct'],
                'co2_rho': r['co2']['spearman'],
                'ch4_cov': r['ch4']['coverage_pct'], 'ch4_mae': r['ch4']['mae'],
                'ch4_med': r['ch4']['median_ae'], 'ch4_acc5': r['ch4']['acc_5pp_pct'],
                'ch4_rho': r['ch4']['spearman'],
                'flagged_pct': r['quality_flagged_pct'], 'severe_eq': r['quality_severe_eq'],
                'ml_r2': r['ml_grouped_r2'], 'ml_n': r['ml_n_samples'],
                'prosp_core_pp': pc.get('enrichment_pp'), 'prosp_core_p': pc.get('p_value'),
                'prosp_cov_pp': pv.get('enrichment_pp'), 'prosp_cov_p': pv.get('p_value'),
            })
    print(f'Saved -> {OUT_DIR}/L1_L4_d4_results.json & L1_L4_d4_summary.csv', flush=True)


if __name__ == '__main__':
    main()
