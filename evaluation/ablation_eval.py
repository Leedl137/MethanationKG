# -*- coding: utf-8 -*-
"""Unified frozen-match evaluation for the full-paper ablation.

Primary protocol: FROZEN matching. The GT->system catalyst map is built once
from the `full` variant using the PFC_V16_1C_SRCFILTER.py fuzzy matcher
(threshold 0.55) and stored in _ablation_full/match/frozen_full_match.json.
Every variant is then scored by looking up only the catalyst that `full`
matched; if the variant lacks that catalyst the GT sample counts as
unmatched (no re-matching). Adaptive per-variant matching is also computed
as a sensitivity analysis.

Reference logic ported verbatim from:
  PFC_V16_1C_SRCFILTER.py      (numeric fields + curve interpolation + matching)
  RECOMPUTE_ABLATION_V16_1C.py (categorical paper-level + provenance)
  PHYS_VERIFIER_V16_1c.py      (quality flags)
  RECOMPUTE_PROSPECTIVE_TIERS_V16.py (prospective tiers)
  _EXPERIMENT_ML_LIT_V16.py    (optional ML baseline)

Gate: `full` adaptive must reproduce pfc_v16_1c_full.json,
recompute_ablation_v16_1c.json and phys_verifier_report_v16_1c.json.
"""
import argparse
import datetime
import difflib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import openpyxl

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ablation_builders as B

GT_FILE = os.path.join(ROOT, 'data.xlsx')
MAP_FILE = os.path.join(ROOT, '论文对应关系表.xlsx')
MATCH_DIR = os.path.join(HERE, 'match')
RESULTS_DIR = os.path.join(HERE, 'results')

# benchmarks (read-only)
BENCH_PFC = os.path.join(ROOT, 'pfc_v16_1c_full.json')
BENCH_RECOMPUTE = os.path.join(ROOT, 'recompute_ablation_v16_1c.json')
BENCH_PHYS = os.path.join(ROOT, 'phys_verifier_report_v16_1c.json')


def _jdefault(o):
    """JSON serializer for numpy scalars."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')


# ============================================================ PFC constants
GT_TO_SYS = {
    'temperature_c': 'temperature_c', 'h2_co2': 'h2_co2_ratio',
    'pressure': 'pressure_mpa', 'ghsv': 'ghsv_ml_g_h',
    'co2_conversion': 'co2_conversion_percent', 'ch4_selectivity': 'ch4_selectivity_percent',
    'calcination_temp': 'calcination_temperature_c', 'calcination_time': 'calcination_time_h',
    'pore_size': 'pore_size_nm', 'pore_volume': 'pore_volume_cm3g',
    'bet': 'bet_surface_m2g', 'co2_desorption': 'co2_desorption_umol_g',
    'reduction_temp': 'reduction_temperature_c', 'ni0_ratio': 'ni0_ratio_pct',
    'ni_size': 'ni_size_nm', 'dispersion': 'dispersion_pct',
    'ni_loading': 'ni_loading_wt_pct', 'reduction_degree': 'degree_of_reduction_pct',
    'promoter1_content': 'promoter_1_content', 'promoter2_content': 'promoter_2_content',
}
CURVE_FIELDS = ['co2_conversion', 'ch4_selectivity']
DISCRETE_FIELDS = [
    'calcination_temp', 'calcination_time', 'pore_size', 'pore_volume',
    'bet', 'co2_desorption', 'reduction_temp', 'ni0_ratio', 'ni_size',
    'dispersion', 'ni_loading', 'reduction_degree',
    'promoter1_content', 'promoter2_content'
]
TEST_CONDITION_FIELDS = ['temperature_c', 'h2_co2', 'pressure', 'ghsv']
THRESHOLDS = {
    'calcination_temp': 0.20, 'calcination_time': 0.25,
    'pore_size': 0.30, 'pore_volume': 0.30,
    'bet': 0.30, 'co2_desorption': 0.25,
    'reduction_temp': 0.30, 'ni0_ratio': 0.30,
    'ni_size': 0.30, 'dispersion': 0.30,
    'ni_loading': 0.30, 'reduction_degree': 0.05,
    'promoter1_content': 0.25, 'promoter2_content': 0.15,
    'temperature_c': 0.05, 'h2_co2': 0.10, 'pressure': 0.15, 'ghsv': 0.15,
}
CATALYST_SIM_THRESHOLD = 0.55


# ============================================================ PFC utilities
def sf(v):
    try:
        if v is None:
            return None
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return None


def chem_norm(name):
    if not name:
        return ''
    name = str(name).lower().strip()
    name = re.sub(r'[/\-%()（）]', ' ', name)
    for k, v in {'₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7',
                 '₈': '8', '₉': '9', '₀': '0'}.items():
        name = name.replace(k, v)
    return re.sub(r'\s+', '', name)


def fuzzy_sim(a, b):
    if not a or not b:
        return 0.0
    al, bl = str(a).lower(), str(b).lower()
    seq = difflib.SequenceMatcher(None, al, bl).ratio()
    at = set(re.findall(r'\w+', al))
    bt = set(re.findall(r'\w+', bl))
    jac = len(at & bt) / len(at | bt) if at | bt else 0
    cn = difflib.SequenceMatcher(None, chem_norm(a), chem_norm(b)).ratio()
    return max(seq, jac, cn)


def values_match(gt_val, ext_val, field, thresholds=None):
    if thresholds is None:
        thresholds = THRESHOLDS
    if gt_val is None or ext_val is None:
        return False
    th = thresholds.get(field, 0.20)
    try:
        g, e = float(gt_val), float(ext_val)
        if g == 0 and e == 0:
            return True
        if g == 0:
            return abs(e) < 1e-6
        return abs(e - g) / abs(g) <= th
    except Exception:
        return False


def normalize_gt_value(field, value, doi=''):
    if value is None:
        return None
    if field == 'co2_desorption' and value < 10:
        return value * 1000.0
    if field == 'ni0_ratio' and value < 1:
        return value * 100.0
    if field == 'promoter1_content' and value < 1:
        return value * 100.0
    if field == 'ghsv' and value < 100:
        return value * 1000.0
    if field == 'pore_volume' and value > 5:
        return value / 100.0
    return value


def normalize_ext_value(field, value):
    if value is None:
        return None
    if field == 'pressure':
        if value > 100:
            return value / 1000.0
        elif value > 10:
            return value * 0.1
    if field == 'co2_desorption' and value < 10:
        return value * 1000.0
    return value


def interpolate_curve(sys_temps, sys_vals, gt_temps):
    if len(sys_temps) < 2:
        return [None] * len(gt_temps)
    arr_t = np.array(sys_temps, dtype=float)
    arr_v = np.array(sys_vals, dtype=float)
    temp_to_vals = defaultdict(list)
    for t, v in zip(arr_t, arr_v):
        temp_to_vals[round(t, 1)].append(v)
    dedup_t = sorted(temp_to_vals.keys())
    dedup_v = [float(np.median(temp_to_vals[t])) for t in dedup_t]
    if len(dedup_t) < 3:
        return [None] * len(gt_temps)
    arr_t = np.array(dedup_t)
    arr_v = np.array(dedup_v)
    results = []
    t_min, t_max = arr_t[0], arr_t[-1]
    extrapolation_margin = 25
    for gt_t in gt_temps:
        if gt_t is None:
            results.append(None)
            continue
        if gt_t < t_min - extrapolation_margin or gt_t > t_max + extrapolation_margin:
            results.append(None)
        else:
            results.append(float(np.interp(gt_t, arr_t, arr_v)))
    return results


# ============================================================ data loading
_NUM_FIELD_MAP = {
    'Temperature (℃)': 'temperature_c', 'H2/CO2': 'h2_co2',
    'Pressure (Mpa)': 'pressure', 'GHSV (cm3g-1h-1)': 'ghsv',
    'CO2 conersion      %': 'co2_conversion', 'CH4 selectivity   %': 'ch4_selectivity',
    'Calcination temperature/℃': 'calcination_temp',
    'Calcination tImpregnation Methode/h': 'calcination_time',
    'Pore size (nm)': 'pore_size', 'Pore volume (cm3g-1)': 'pore_volume',
    'BET surface area (m2g-1)': 'bet',
    'CO2 desorption (μmol CO2 gcat−1)': 'co2_desorption',
    'Reduction temperature (℃)': 'reduction_temp',
    'Ni0/(Ni0 + Ni2+) (%)': 'ni0_ratio', 'Ni size (nm)': 'ni_size',
    'Dispersion (%)': 'dispersion', 'Ni loading (%)': 'ni_loading',
    'Degree of reduction(%)': 'reduction_degree',
    'Promoter  1 content/%': 'promoter1_content',
    'Promoter 2 content/%': 'promoter2_content',
}

_CACHE = {}


def load_mappings():
    """doi_to_pdf, pdf_to_doi, pid_to_pdf, pid_year from 论文对应关系表.xlsx."""
    if 'mappings' in _CACHE:
        return _CACHE['mappings']
    wb = openpyxl.load_workbook(MAP_FILE, data_only=True)
    ws = wb[wb.sheetnames[0]]
    doi_to_pdf, pid_to_pdf, pid_year = {}, {}, {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        pid = int(row[0])
        yr = row[1]
        doi = str(row[2]).strip() if row[2] else ''
        pdf = str(row[3]).strip() if row[3] else ''
        if doi and pdf:
            doi_to_pdf[doi] = pdf
            pid_to_pdf[pid] = pdf
            pid_year[pid] = int(yr) if yr else None
    pdf_to_doi = {v: k for k, v in doi_to_pdf.items()}
    out = dict(doi_to_pdf=doi_to_pdf, pdf_to_doi=pdf_to_doi,
               pid_to_pdf=pid_to_pdf, pid_year=pid_year)
    _CACHE['mappings'] = out
    return out


def load_gt():
    """GT numeric/curve records from data.xlsx (PFC port)."""
    if 'gt' in _CACHE:
        return _CACHE['gt']
    wb_gt = openpyxl.load_workbook(GT_FILE, data_only=True)
    ws_gt = wb_gt['Sheet1']
    headers = [str(c.value).strip().replace('\n', ' ') for c in ws_gt[1] if c.value]
    col_map = {}
    for hdr, fld in _NUM_FIELD_MAP.items():
        hdr_n = hdr.replace('  ', ' ')
        best_i, best_len = None, 0
        for i, h in enumerate(headers):
            h_n = h.replace('  ', ' ')
            if hdr_n == h_n:
                best_i, best_len = i, len(hdr_n)
                break
            elif len(hdr_n) >= len(h_n) and h_n in hdr_n:
                if len(h_n) > best_len:
                    best_i, best_len = i, len(h_n)
            elif hdr_n in h_n:
                if len(hdr_n) > best_len:
                    best_i, best_len = i, len(hdr_n)
        if best_i is not None:
            col_map[fld] = best_i
    col_map['doi'] = 2
    col_map['sample'] = 3
    gt_by_doi = defaultdict(list)
    for row in ws_gt.iter_rows(min_row=2, max_row=ws_gt.max_row, values_only=True):
        doi = str(row[col_map['doi']]).strip() if row[col_map['doi']] else ''
        if not doi:
            continue
        gt_rec = {'doi': doi,
                  'sample': str(row[col_map['sample']]).strip() if row[col_map['sample']] else ''}
        for fld, col_idx in col_map.items():
            if fld in ['doi', 'sample']:
                continue
            v = row[col_idx]
            if v is not None:
                try:
                    gt_rec[fld] = float(v)
                except Exception:
                    pass
        gt_by_doi[doi].append(gt_rec)
    _CACHE['gt'] = gt_by_doi
    return gt_by_doi


# ----------------------------------------- RECOMPUTE categorical normalizers
GT_METHOD_MAP = {
    "impregnation": "impregnation", "wet impregnation": "impregnation",
    "wetness impregnation": "impregnation", "incipient wetness impregnation": "impregnation",
    "incipient impregnation": "impregnation", "co-impregnation": "impregnation",
    "impregnation method": "impregnation", "impregnation-reduction": "impregnation",
    "hydrothermal": "hydrothermal", "hydrothermal method": "hydrothermal",
    "sol-gel": "sol-gel", "sol-gel method": "sol-gel", "sol gel": "sol-gel",
    "co-precipitated": "co-precipitation", "co-precipitation": "co-precipitation",
    "enhanced coprecipitationtechnique,": "co-precipitation",
    "deposition-precipitation": "deposition-precipitation",
    "deposition-precipitation method": "deposition-precipitation",
    "deposition precipitation": "deposition-precipitation",
    "ammonia evaporation": "ammonia_evaporation",
    "auto-combustion method": "combustion", "auto-combustion": "combustion",
    "solution combustion synthesis": "combustion", "one-pot combustion method": "combustion",
    "evaporation induced self-assembly technique": "EISA",
    "evaporation induced self-assembly": "EISA", "eisa": "EISA",
    "ball milling method": "ball_milling", "ball milling": "ball_milling",
    "plasma": "plasma",
    "solvothermal method": "solvothermal", "solvothermal": "solvothermal",
    "electrospinning method": "electrospinning", "electrospinning": "electrospinning",
    "citric acid complexation method": "citrate", "citrate complexing method": "citrate",
    "citrate method": "citrate",
    "molten salt method": "molten_salt",
    "template method and hydrothermal method": "template_hydrothermal",
    "hydrothermal one-pot method": "one_pot", "one-pot method": "one_pot",
    "open stirring system synthesis": "open_stirring",
    "modified hummers method": "modified_hummers",
    "pechini synthesis": "pechini", "modified pechini synthesis": "pechini",
    "mhydrothermal method": "hydrothermal",
}

GT_SUPPORT_MAP = {
    "al2o3": "Al2O3", "γ-al2o3": "Al2O3", "gamma-al2o3": "Al2O3",
    "alpha-al2o3": "Al2O3", "θ-al2o3": "Al2O3",
    "sio2": "SiO2", "ceo2": "CeO2", "ceo2nf": "CeO2", "zro2": "ZrO2",
    "y2o3": "Y2O3", "mgo": "MgO", "la2o3": "La2O3",
    "sba-15": "SBA-15", "3d-sba-15": "SBA-15", "sba-16": "SBA-16",
    "mcm-48": "MCM-48", "mcm-41": "MCM-41",
    "zsm-5": "ZSM-5", "ns-mfi": "MFI", "b-mfi": "MFI",
    "hnts": "HNTs", "na-hnts": "HNTs", "ht": "Hydrotalcite",
    "hydrotalcite-derived ni-mg-al": "Hydrotalcite", "hydrotalcite": "Hydrotalcite",
    "ocnt": "CNT", "cnt": "CNT", "cnts": "CNT",
    "ac": "ActivatedCarbon", "rgo": "RGO", "bn": "BN",
    "eg-c3n4": "g-C3N4", "g-c3n4": "g-C3N4", "mcn": "MCN",
    "hap": "HAP", "dmsn": "DMSN", "hbfs": "HBFS", "ccfa": "CCFA",
    "al2o3-zro2": "Al2O3-ZrO2", "al2o3-ceo2": "Al2O3-CeO2",
    "zro2-sba-15": "ZrO2-SBA-15", "ceo2-zro2": "CeO2-ZrO2",
    "ceo2-bn": "CeO2-BN", "cao-al2o3": "CaO-Al2O3",
    "ymno3": "YMnO3", "ymn0.8al0.2o3": "YMnAlO3", "ymn0.5al0.5o3": "YMnAlO3",
    "ymn0.2al0.8o3": "YMnAlO3", "yalo3": "YAlO3",
    "lamno3": "LaMnO3", "smmno3": "SmMnO3", "ndmno3": "NdMnO3",
    "cemno3": "CeMnO3", "smmno3_b": "SmMnO3", "prmno3": "PrMnO3",
    "ce0.8zr0.2o2": "CeO2-ZrO2", "ce0.1zr0.9o2": "CeO2-ZrO2",
    "mg0.1ce0.9ox": "Mg-CeOx", "sr0.1ce0.9ox": "Sr-CeOx",
    "ba0.1ce0.9ox": "Ba-CeOx", "ca0.1ce0.9ox": "Ca-CeOx",
    "mg-al mixed oxide": "Mg-Al-Oxide", "mg-al": "Mg-Al-Oxide",
}


def norm_gt_method(s):
    if s is None:
        return None
    s = str(s).strip().lower()
    s = re.sub(r"\s*(method|technique|synthesis|technique,)$", "", s).strip()
    if s in GT_METHOD_MAP:
        return GT_METHOD_MAP[s]
    if "impregnation" in s or "impregnated" in s:
        return "impregnation"
    if "hydrothermal" in s:
        return "hydrothermal"
    if "sol-gel" in s or "sol gel" in s:
        return "sol-gel"
    if "co-precipitation" in s or "coprecipitation" in s or "co-precipitated" in s:
        return "co-precipitation"
    if "deposition" in s and "precipitation" in s:
        return "deposition-precipitation"
    if "eisa" in s or "evaporation induced" in s:
        return "EISA"
    if "combustion" in s:
        return "combustion"
    if "ammonia" in s and "evaporation" in s:
        return "ammonia_evaporation"
    if "ball mill" in s:
        return "ball_milling"
    if "plasma" in s:
        return "plasma"
    if "solvothermal" in s:
        return "solvothermal"
    if "electrospinning" in s:
        return "electrospinning"
    if "citrate" in s or "citric" in s:
        return "citrate"
    if "molten" in s:
        return "molten_salt"
    if "pechini" in s:
        return "pechini"
    return "other"


def norm_gt_support(s):
    if s is None:
        return None
    s = str(s).strip().lower()
    if s in ("", "none", "nan"):
        return None
    if s in GT_SUPPORT_MAP:
        return GT_SUPPORT_MAP[s]
    for key, val in GT_SUPPORT_MAP.items():
        if key in s or s in key:
            return val
    return "Other"


def load_gt_categorical():
    """GT paper-level method/support/promoter sets (RECOMPUTE port)."""
    if 'gt_cat' in _CACHE:
        return _CACHE['gt_cat']
    wbg = openpyxl.load_workbook(GT_FILE, data_only=True)
    wsg = wbg['Sheet1']
    gt_paper_methods, gt_paper_supports, gt_paper_promoters = {}, {}, {}
    gt_dois = set()
    for row in wsg.iter_rows(min_row=2, values_only=True):
        doi = str(row[2]).strip() if len(row) > 2 and row[2] else ''
        if not doi:
            continue
        gt_dois.add(doi)
        m = norm_gt_method(row[4] if len(row) > 4 else None)
        if m:
            gt_paper_methods.setdefault(doi, set()).add(m)
        s = norm_gt_support(row[5] if len(row) > 5 else None)
        if s:
            gt_paper_supports.setdefault(doi, set()).add(s.lower())
        for ci in (6, 8):
            if len(row) > ci:
                p = str(row[ci]).strip().lower() if row[ci] else ''
                if p and p not in ('', 'none', 'nan'):
                    gt_paper_promoters.setdefault(doi, set()).add(p)
    out = dict(methods=gt_paper_methods, supports=gt_paper_supports,
               promoters=gt_paper_promoters, dois=gt_dois)
    _CACHE['gt_cat'] = out
    return out


def load_records(path):
    with open(path, encoding='utf-8') as f:
        raw = f.read().replace(': NaN', ': null').replace(': -NaN', ': null')
    return json.loads(raw)


# ============================================================ matching
def build_adaptive_match(records, gt_by_doi, doi_to_pdf):
    """PFC fuzzy matching (threshold 0.55). Returns {(doi, gt_sample):
    [sys_catalyst, similarity]}.

    NOTE: the original PFC script iterates `list(set(...))`, whose order is
    hash-randomized; equal-similarity ties then resolve differently run to
    run (verified: the original script does not reproduce its own
    pfc_v16_1c_full.json benchmark across processes). We sort both name
    lists so the matcher is fully deterministic and the frozen map is
    stable."""
    ext_by_pdf = defaultdict(list)
    for r in records:
        pdf = r.get('pdf', '')
        if pdf:
            ext_by_pdf[pdf].append(r)
    catalyst_mapping = {}
    for doi in set(gt_by_doi) & set(doi_to_pdf.keys()):
        pdf = doi_to_pdf[doi]
        if pdf not in ext_by_pdf:
            continue
        gt_samples = sorted(set(gt.get('sample', '') for gt in gt_by_doi[doi]))
        sys_catalysts = sorted(set(ext.get('catalyst_name', '') for ext in ext_by_pdf[pdf]))
        for gt_sample in gt_samples:
            # deterministic resolution: highest fuzzy similarity; ties broken
            # by (1) exact literal match with the GT spelling, (2) raw
            # SequenceMatcher ratio (closest original spelling),
            # (3) alphabetical
            best_match, best_key = None, None
            for sys_c in sys_catalysts:
                sim = fuzzy_sim(gt_sample, sys_c)
                exact = 1 if str(sys_c) == str(gt_sample) else 0
                raw = difflib.SequenceMatcher(
                    None, str(gt_sample).lower(), str(sys_c).lower()).ratio()
                key = (sim, exact, raw)
                if best_key is None or key > best_key:
                    best_key, best_match = key, sys_c
            best_sim = best_key[0] if best_key else 0
            if best_sim >= CATALYST_SIM_THRESHOLD:
                catalyst_mapping[(doi, gt_sample)] = (best_match, best_sim)
    return catalyst_mapping


def frozen_map_path():
    env = os.environ.get('ABLATION_FROZEN_MAP')
    if env:
        return env
    return os.path.join(MATCH_DIR, 'frozen_full_match.json')


def load_frozen_map():
    p = frozen_map_path()
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding='utf-8'))
    return d


def save_frozen_map(catalyst_mapping, full_records_path):
    os.makedirs(MATCH_DIR, exist_ok=True)
    d = {
        'created': datetime.datetime.now().isoformat(),
        'protocol': 'PFC_V16_1C_SRCFILTER fuzzy_sim (max of SequenceMatcher / '
                    'Jaccard / chem_norm), threshold 0.55, computed on the '
                    '`full` variant',
        'full_variant_path': os.path.relpath(full_records_path, ROOT),
        'full_variant_sha256': B.sha256_file(full_records_path),
        'threshold': CATALYST_SIM_THRESHOLD,
        'n_matched': len(catalyst_mapping),
        'entries': [{'doi': doi, 'gt_sample': smp, 'sys_catalyst': cat,
                     'similarity': round(sim, 4)}
                    for (doi, smp), (cat, sim) in sorted(catalyst_mapping.items())],
    }
    json.dump(d, open(frozen_map_path(), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1, default=_jdefault)
    return d


def frozen_lookup_map(frozen):
    return {(e['doi'], e['gt_sample']): (e['sys_catalyst'], e['similarity'])
            for e in frozen['entries']}


# ============================================================ coverage
def classify_source(src):
    s = str(src or '').lower()
    if any(k in s for k in ['vision', 'cv_', 'vlm', 'kmeans', 'step3', 'optimized',
                            'phaseb', 'phase2', 'volcano', 'multi_subfigure']):
        return 'vision'
    if 'text' in s or 'api_' in s:
        return 'text'
    return 'other'


def coverage_metrics(records, doi_to_pdf):
    perf = [r for r in records
            if r.get('co2_conversion_percent') is not None
            or r.get('ch4_selectivity_percent') is not None]
    pdfs = {r.get('pdf') for r in records if r.get('pdf')}
    return {
        'records': len(records),
        'papers_nonnull': len({r.get('paper_id') for r in records
                               if r.get('paper_id') is not None}),
        'papers_with_pdf': len(pdfs),
        'papers_mapped_to_gt': len({p for p in pdfs if p in set(doi_to_pdf.values())}),
        'catalyst_groups': len({(r.get('paper_id'), str(r.get('catalyst_name', '')).strip())
                                for r in records}),
        'performance_records': len(perf),
        'cv_v16_records': sum(1 for r in records if r.get('source') == 'cv_v16'),
        'co2_raw_curve_points': sum(1 for r in records
                                    if sf(r.get('temperature_c')) is not None
                                    and sf(r.get('co2_conversion_percent')) is not None),
        'ch4_raw_curve_points': sum(1 for r in records
                                    if sf(r.get('temperature_c')) is not None
                                    and sf(r.get('ch4_selectivity_percent')) is not None),
    }


# ============================================================ numeric + curves
def eval_numeric_curves(records, catalyst_mapping, gt_by_doi, doi_to_pdf,
                        collect_details=False):
    """PFC port: curve interpolation + discrete field P/R/F1, driven by the
    given catalyst_mapping (frozen or adaptive).
    collect_details=True also returns per-DOI intermediates for bootstrap."""
    ext_by_pdf = defaultdict(list)
    for r in records:
        pdf = r.get('pdf', '')
        if pdf:
            ext_by_pdf[pdf].append(r)

    results = defaultdict(lambda: defaultdict(lambda: {
        'gt_count': 0, 'sys_count': 0,
        'tp_recall': 0, 'tp_precision': 0,
        'curve_interp_vals': [],
    }))
    paper_discrete = defaultdict(lambda: defaultdict(lambda: {
        'gt_vals': set(), 'sys_vals': set()
    }))
    matched = 0

    for doi in sorted(set(gt_by_doi) & set(doi_to_pdf.keys())):
        pdf = doi_to_pdf[doi]
        if pdf not in ext_by_pdf:
            continue
        gts = gt_by_doi[doi]
        exts = ext_by_pdf[pdf]
        gt_by_sample = defaultdict(list)
        for gt in gts:
            gt_by_sample[gt.get('sample', '')].append(gt)
        processed_sys_cats = set()

        for gt_sample, gt_recs in gt_by_sample.items():
            key = (doi, gt_sample)
            if key not in catalyst_mapping:
                continue
            sys_cat, sim = catalyst_mapping[key]
            if sim < CATALYST_SIM_THRESHOLD:
                continue
            sys_recs = [e for e in exts if e.get('catalyst_name', '') == sys_cat]
            if not sys_recs:
                continue
            matched += 1

            for field in CURVE_FIELDS:
                sys_field = GT_TO_SYS[field]
                res = results[doi][field]
                sys_curve_t, sys_curve_v = [], []
                for sr in sys_recs:
                    st = sf(sr.get('temperature_c'))
                    sv = sf(sr.get(sys_field))
                    if st is not None and sv is not None:
                        sys_curve_t.append(st)
                        sys_curve_v.append(sv)
                res['sys_count'] += len(sys_curve_t)
                cat_gt_vals = []
                for gt_rec in gt_recs:
                    gt_val = sf(gt_rec.get(field))
                    gt_temp = sf(gt_rec.get('temperature_c'))
                    if gt_val is None or gt_temp is None:
                        continue
                    gt_val = normalize_gt_value(field, gt_val, doi)
                    res['gt_count'] += 1
                    cat_gt_vals.append((gt_temp, gt_val))
                if len(sys_curve_t) >= 2 and len(cat_gt_vals) > 0:
                    gt_temps = [t for t, v in cat_gt_vals]
                    interp_vals = interpolate_curve(sys_curve_t, sys_curve_v, gt_temps)
                    for i, (gt_t, gt_v) in enumerate(cat_gt_vals):
                        iv = interp_vals[i] if i < len(interp_vals) else None
                        res['curve_interp_vals'].append((gt_t, gt_v, iv))
                else:
                    for gt_t, gt_v in cat_gt_vals:
                        res['curve_interp_vals'].append((gt_t, gt_v, None))

            sys_cat_already = sys_cat in processed_sys_cats
            processed_sys_cats.add(sys_cat)
            for field in DISCRETE_FIELDS + TEST_CONDITION_FIELDS:
                sys_field = GT_TO_SYS[field]
                pd_ = paper_discrete[doi][field]
                for gt_rec in gt_recs:
                    gt_val = sf(gt_rec.get(field))
                    if gt_val is not None:
                        gt_val = normalize_gt_value(field, gt_val, doi)
                        pd_['gt_vals'].add(round(gt_val, 4))
                if not sys_cat_already:
                    for sr in sys_recs:
                        ext_val = sf(sr.get(sys_field))
                        ext_val = normalize_ext_value(field, ext_val)
                        if ext_val is not None:
                            pd_['sys_vals'].add(round(ext_val, 4))

    for doi in paper_discrete:
        for field in paper_discrete[doi]:
            pd_ = paper_discrete[doi][field]
            gt_unique = list(pd_['gt_vals'])
            sys_unique = list(pd_['sys_vals'])
            res = results[doi][field]
            res['gt_count'] = len(gt_unique)
            res['sys_count'] = len(sys_unique)
            for gv in gt_unique:
                for ev in sys_unique:
                    if values_match(gv, ev, field):
                        res['tp_recall'] += 1
                        break
            for ev in sys_unique:
                for gv in gt_unique:
                    if values_match(gv, ev, field):
                        res['tp_precision'] += 1
                        break

    # ---- global discrete summary ----
    field_global = defaultdict(lambda: {'gt': 0, 'sys': 0, 'tp_r': 0, 'tp_p': 0})
    for doi in results:
        for field in results[doi]:
            if field in CURVE_FIELDS:
                continue
            r = results[doi][field]
            field_global[field]['gt'] += r['gt_count']
            field_global[field]['sys'] += r['sys_count']
            field_global[field]['tp_r'] += r['tp_recall']
            field_global[field]['tp_p'] += r['tp_precision']

    field_scores = []
    for field in sorted(field_global.keys()):
        g = field_global[field]
        recall = g['tp_r'] / g['gt'] if g['gt'] > 0 else 0
        prec = g['tp_p'] / g['sys'] if g['sys'] > 0 else 0
        f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0
        field_scores.append({
            'field': field, 'gt': g['gt'], 'sys': g['sys'],
            'recall': round(recall, 4), 'precision': round(prec, 4),
            'f1': round(f1, 4),
        })
    macro_f1 = round(sum(x['f1'] for x in field_scores) / len(field_scores), 4) \
        if field_scores else 0

    # ---- global curve summary (+ median AE, Spearman, coverage) ----
    curve_summary = {}
    for field in CURVE_FIELDS:
        all_gt, all_interp = [], []
        for doi in results:
            if field not in results[doi]:
                continue
            for t, gv, iv in results[doi][field]['curve_interp_vals']:
                if iv is not None:
                    all_gt.append(gv)
                    all_interp.append(iv)
        total_gt = sum(results[d][field]['gt_count'] for d in results
                       if field in results[d])
        entry = {'gt_points': total_gt, 'interpolated_points': len(all_gt)}
        if len(all_gt) >= 2:
            gvs = np.array(all_gt)
            ivs = np.array(all_interp)
            ae = np.abs(gvs - ivs)
            mae = float(np.mean(ae))
            rmse = float(np.sqrt(np.mean((gvs - ivs) ** 2)))
            ss_res = np.sum((gvs - ivs) ** 2)
            ss_tot = np.sum((gvs - np.mean(gvs)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            mean_gt = float(np.mean(np.abs(gvs)))
            rel_mae = mae / mean_gt * 100 if mean_gt > 0 else 0
            import pandas as pd
            spear = float(pd.Series(all_gt).corr(pd.Series(all_interp),
                                                 method='spearman'))
            entry.update({
                'mae': round(mae, 3), 'median_ae': round(float(np.median(ae)), 3),
                'rmse': round(rmse, 3), 'r2': round(r2, 3),
                'rel_mae_pct': round(rel_mae, 2),
                'spearman': round(spear, 4),
                'interp_coverage': round(len(all_gt) / total_gt, 4) if total_gt else 0,
            })
        curve_summary[field] = entry

    total_gt_cats = sum(len(set(gt.get('sample', '') for gt in gts))
                        for gts in gt_by_doi.values())
    out = {
        'matched_catalysts': matched,
        'total_gt_catalysts': total_gt_cats,
        'macro_f1': macro_f1,
        'field_scores': field_scores,
        'curve_summary': curve_summary,
    }
    if collect_details:
        details = {'numeric': {}, 'curves': {}}
        for doi in results:
            nd = {}
            for field in results[doi]:
                if field in CURVE_FIELDS:
                    continue
                r = results[doi][field]
                if r['gt_count'] or r['sys_count']:
                    nd[field] = {'gt_count': r['gt_count'],
                                 'sys_count': r['sys_count'],
                                 'tp_recall': r['tp_recall'],
                                 'tp_precision': r['tp_precision']}
            if nd:
                details['numeric'][doi] = nd
            cd = {}
            for field in CURVE_FIELDS:
                if field not in results[doi]:
                    continue
                r = results[doi][field]
                pairs = [[gv, iv] for t, gv, iv in r['curve_interp_vals']
                         if iv is not None]
                if r['gt_count'] or pairs:
                    cd[field] = {'gt_points': r['gt_count'], 'pairs': pairs}
            if cd:
                details['curves'][doi] = cd
        return out, details
    return out


# ============================================================ categorical
def eval_categorical(records, norm_mode='norm', collect_details=False):
    """RECOMPUTE port: paper-level preparation_method/support/promoter.
    norm_mode:
      'norm'     - RECOMPUTE-exact: prep_norm/support_norm only (gate path).
      'raw'      - minus_normalization: ignore *_norm, recompute from raw
                   fields with the GT normalizers.
      'fallback' - for variants where normalized fields are essentially
                   absent (e.g. k3_only): *_norm if present else raw-normalized.
    """
    maps = load_mappings()
    pdf_to_doi, pid_to_pdf = maps['pdf_to_doi'], maps['pid_to_pdf']
    gt = load_gt_categorical()

    def rec_doi(r):
        pdf = r.get('pdf', '')
        if pdf and pdf in pdf_to_doi:
            return pdf_to_doi[pdf]
        pid = r.get('paper_id')
        if pid is not None and pid in pid_to_pdf:
            return pdf_to_doi.get(pid_to_pdf[pid])
        return None

    ext_paper_methods, ext_paper_supports, ext_paper_promoters = {}, {}, {}
    ext_dois = set()
    for r in records:
        doi = rec_doi(r)
        if not doi:
            continue
        ext_dois.add(doi)
        if norm_mode == 'raw':
            pm = norm_gt_method(r.get('preparation_method')) or ''
            sn2 = norm_gt_support(r.get('support'))
            sn = sn2.lower() if sn2 else ''
        elif norm_mode == 'fallback':
            pm = str(r.get('prep_norm', '')).strip().lower() if r.get('prep_norm') else ''
            if not pm:
                pm = norm_gt_method(r.get('preparation_method')) or ''
            sn = str(r.get('support_norm', '')).strip().lower() if r.get('support_norm') else ''
            if not sn:
                sn2 = norm_gt_support(r.get('support'))
                sn = sn2.lower() if sn2 else ''
        else:  # 'norm' — RECOMPUTE exact
            pm = str(r.get('prep_norm', '')).strip().lower() if r.get('prep_norm') else ''
            sn = str(r.get('support_norm', '')).strip().lower() if r.get('support_norm') else ''
        if pm and pm != 'other':
            ext_paper_methods.setdefault(doi, set()).add(pm)
        if sn and sn != 'other':
            ext_paper_supports.setdefault(doi, set()).add(sn)
        for key in ('promoter_1', 'promoter_2'):
            p = str(r.get(key, '')).strip().lower() if r.get(key) else ''
            if p and p not in ('', 'none', 'nan'):
                ext_paper_promoters.setdefault(doi, set()).add(p)

    def paper_level_metrics(gt_dict, ext_dict):
        tp = fp = fn = 0
        for doi in set(gt_dict) & set(ext_dict):
            if gt_dict[doi] & ext_dict[doi]:
                tp += 1
            else:
                fp += 1
        for doi in gt_dict:
            if doi not in ext_dict:
                fn += 1
        for doi in ext_dict:
            if doi not in gt_dict:
                fp += 1
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        return prec, rec, f1, tp, fp, fn

    categorical = {}
    cat_details = {}
    for label, g, e in [('preparation_method', gt['methods'], ext_paper_methods),
                        ('support', gt['supports'], ext_paper_supports),
                        ('promoter', gt['promoters'], ext_paper_promoters)]:
        p, r_, f1, tp, fp, fn = paper_level_metrics(g, e)
        categorical[label] = dict(precision=round(p, 3), recall=round(r_, 3),
                                  f1=round(f1, 3), tp=tp, fp=fp, fn=fn)
        if collect_details:
            per_doi = {}
            for doi in set(g) | set(e):
                in_g, in_e = doi in g, doi in e
                d = {'tp': 0, 'fp': 0, 'fn': 0}
                if in_g and in_e:
                    if g[doi] & e[doi]:
                        d['tp'] = 1
                    else:
                        d['fp'] = 1
                elif in_e:
                    d['fp'] = 1
                else:
                    d['fn'] = 1
                per_doi[doi] = d
            cat_details[label] = per_doi
    categorical['macro_avg'] = round(
        sum(v['f1'] for v in categorical.values()) / 3, 3)
    categorical['gt_papers'] = len(gt['dois'])
    categorical['ext_papers'] = len(ext_dois)
    if collect_details:
        return categorical, cat_details
    return categorical


# ============================================================ provenance
PROVENANCE_FIELDS = [
    'preparation_method', 'support', 'promoter_1', 'promoter_1_content',
    'promoter_2', 'promoter_2_content', 'calcination_temperature_c',
    'calcination_time_h', 'reduction_temperature_c', 'ni_loading_wt_pct',
    'bet_surface_m2g', 'pore_volume_cm3g', 'pore_size_nm',
    'co2_desorption_umol_g', 'ni_size_nm', 'dispersion_pct',
    'ni0_ratio_pct', 'degree_of_reduction_pct',
    'temperature_c', 'pressure_mpa', 'ghsv_ml_g_h', 'h2_co2_ratio',
    'co2_conversion_percent', 'ch4_selectivity_percent',
]


def _rec_doi_fn():
    maps = load_mappings()
    pdf_to_doi, pid_to_pdf = maps['pdf_to_doi'], maps['pid_to_pdf']

    def rec_doi(r):
        pdf = r.get('pdf', '')
        if pdf and pdf in pdf_to_doi:
            return pdf_to_doi[pdf]
        pid = r.get('paper_id')
        if pid is not None and pid in pid_to_pdf:
            return pdf_to_doi.get(pid_to_pdf[pid])
        return None
    return rec_doi


def _provenance_groups(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r.get('paper_id'), str(r.get('catalyst_name', '')).strip())].append(r)
    t_only = v_only = both = 0
    per_field = defaultdict(lambda: {'text': 0, 'vision': 0, 'both': 0})
    for key, recs in groups.items():
        tf, vf = set(), set()
        for r in recs:
            cls = classify_source(r.get('source'))
            for f in PROVENANCE_FIELDS:
                if r.get(f) is not None:
                    if cls == 'text':
                        tf.add(f)
                    elif cls == 'vision':
                        vf.add(f)
        for f in tf & vf:
            both += 1
            per_field[f]['both'] += 1
        for f in tf - vf:
            t_only += 1
            per_field[f]['text'] += 1
        for f in vf - tf:
            v_only += 1
            per_field[f]['vision'] += 1
    tot = t_only + v_only + both
    return dict(text_unique=t_only, vision_unique=v_only, both=both, total=tot,
                text_pct=round(100 * t_only / tot, 1) if tot else 0,
                vision_pct=round(100 * v_only / tot, 1) if tot else 0,
                both_pct=round(100 * both / tot, 1) if tot else 0,
                n_catalysts=len(groups),
                per_field={f: dict(v) for f, v in per_field.items()})


def eval_provenance(records):
    """RECOMPUTE port: provenance over records mappable to a DOI."""
    rec_doi = _rec_doi_fn()
    v_records = [r for r in records if rec_doi(r)]
    prov = _provenance_groups(v_records)
    perf = [r for r in v_records
            if r.get('co2_conversion_percent') is not None
            or r.get('ch4_selectivity_percent') is not None]
    perf_vis = sum(1 for r in perf if classify_source(r.get('source')) == 'vision')
    perf_txt = sum(1 for r in perf if classify_source(r.get('source')) == 'text')
    return {
        'provenance_full': {k: v for k, v in prov.items() if k != 'per_field'},
        'performance_points': dict(
            total=len(perf), vision=perf_vis, text=perf_txt,
            vision_pct=round(100 * perf_vis / len(perf), 1) if perf else 0,
            text_pct=round(100 * perf_txt / len(perf), 1) if perf else 0),
    }


# ============================================================ quality (physics)
def _x_eq(t_c, p_mpa, ratio):
    T = t_c + 273.15
    dH = -165000.0 - 45.0 * (T - 298.15)
    dS = (-165000.0 + 113500.0) / 298.15 - 45.0 * math.log(T / 298.15)
    dG = dH - T * dS
    if dG > 200000:
        return 99.99
    K = math.exp(-dG / (8.314 * T))
    Keff = K * (p_mpa / 0.1) ** 2
    r = ratio
    lo, hi = 0.0, 0.999999
    for _ in range(80):
        X = (lo + hi) / 2
        n = {'co2': 1 - X, 'h2': r - 4 * X, 'ch4': X, 'h2o': 2 * X}
        if min(n.values()) <= 1e-9:
            lo = X
            continue
        nt = 1 + r - 2 * X
        y = {k: v / nt for k, v in n.items()}
        Q = (y['ch4'] * y['h2o'] ** 2) / (y['co2'] * y['h2'] ** 4)
        if Q < Keff:
            lo = X
        else:
            hi = X
    return (lo + hi) / 2 * 100


def _phys_tags(r):
    """PHYS_VERIFIER rule evaluation for one record (shared by eval_quality
    and the bootstrap details so both count identical flags)."""
    t = sf(r.get('temperature_c'))
    x = sf(r.get('co2_conversion_percent'))
    s = sf(r.get('ch4_selectivity_percent'))
    p = sf(r.get('pressure_mpa'))
    ratio = sf(r.get('h2_co2_ratio'))
    tags = []
    if t is not None and x is not None:
        ce = _x_eq(t, p if p is not None and 0.01 <= p <= 10 else 0.1,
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
                          ('calcination_temperature_c', 1200, 'calc_temp'),
                          ('reduction_temperature_c', 1100, 'red_temp'),
                          ('pore_volume_cm3g', 3, 'pore_vol')]:
        v = sf(r.get(f_))
        if v is not None and v > lim:
            tags.append(f'R3_{name}')
    g = sf(r.get('ghsv_ml_g_h'))
    if g is not None and (g > 200000 or g < 50):
        tags.append('R3_ghsv')
    if ratio is not None and (ratio > 12 or ratio < 0.9):
        tags.append('R3_ratio')
    if p is not None and (p > 10 or p < 0.01):
        tags.append('R3_pressure')
    return tags


def eval_quality(records, physics_clamp_applied=True):
    """PHYS_VERIFIER port. Always computed as a diagnostic; for minus_physics
    records are never filtered by quality_flag anywhere in this evaluation."""
    viol = Counter()
    flagged = 0
    channel = lambda s: 'cv' if any(
        k in (s or '').lower()
        for k in ['cv', 'vision', 'curve', 'phaseb', 'optimized', 'step3', 'vlm']) else 'text'
    chan_tot = Counter()
    chan_flag = Counter()
    for r in records:
        t = sf(r.get('temperature_c'))
        x = sf(r.get('co2_conversion_percent'))
        s = sf(r.get('ch4_selectivity_percent'))
        p = sf(r.get('pressure_mpa'))
        ratio = sf(r.get('h2_co2_ratio'))
        ch = channel(r.get('source'))
        chan_tot[ch] += 1
        tags = []
        if t is not None and x is not None:
            ce = _x_eq(t, p if p is not None and 0.01 <= p <= 10 else 0.1,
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
                              ('calcination_temperature_c', 1200, 'calc_temp'),
                              ('reduction_temperature_c', 1100, 'red_temp'),
                              ('pore_volume_cm3g', 3, 'pore_vol')]:
            v = sf(r.get(f_))
            if v is not None and v > lim:
                tags.append(f'R3_{name}')
        g = sf(r.get('ghsv_ml_g_h'))
        if g is not None and (g > 200000 or g < 50):
            tags.append('R3_ghsv')
        if ratio is not None and (ratio > 12 or ratio < 0.9):
            tags.append('R3_ratio')
        if p is not None and (p > 10 or p < 0.01):
            tags.append('R3_pressure')
        for rule in tags:
            viol[rule] += 1
        if tags:
            chan_flag[ch] += 1
            flagged += 1
    return {
        'physics_clamp_applied': physics_clamp_applied,
        'total_records': len(records),
        'flagged_records': flagged,
        'flagged_pct': round(100 * flagged / len(records), 2) if records else 0,
        'by_rule': dict(viol.most_common()),
        'by_channel': {c: f'{chan_flag[c]}/{chan_tot[c]} ({100 * chan_flag[c] / chan_tot[c]:.2f}%)'
                       for c in chan_tot if chan_tot[c]},
        'severe_eq_violations': viol.get('R1_eq_severe', 0),
        'mild_eq_violations': viol.get('R1_eq_mild', 0),
    }


# ============================================================ prospective tiers
TIER_CORE = {'text', 'p2_text', 'vision', 'vision_table', 'vlm_direct_ch4',
             'vlm_precise_read', 'phase2_volcano_p9', 'volcano_p9', 'phase2_p7',
             'phase2_single', 'phaseb_p77', 'phaseb_p81', 'phaseb_p24',
             'api_performance_fill', 'optimized', 'step3_precision',
             'vision+cv_v6', 'phase2_volcano_p9+cv_v6', 'step3_precision+cv_v6',
             'api_reextract', 'k3_fulltext_v15'}


def eval_prospective(records, norm_mode='norm'):
    """RECOMPUTE_PROSPECTIVE_TIERS port. Support normalization follows
    norm_mode (see eval_categorical)."""
    maps = load_mappings()
    pid_year = maps['pid_year']
    pdf_pid = {v: k for k, v in maps['pid_to_pdf'].items()}

    def region(t):
        return 'Low-T' if t < 300 else ('Mid-T' if t <= 400 else 'High-T')

    def support_of(r):
        if norm_mode == 'raw':
            s2 = norm_gt_support(r.get('support'))
            return s2 or ''
        s = str(r.get('support_norm') or '').strip()
        if not s and norm_mode == 'fallback':
            s2 = norm_gt_support(r.get('support'))
            return s2 or ''
        return s

    out = {}
    for want in ['core', 'coverage']:
        train, test = defaultdict(list), defaultdict(list)
        for r in records:
            if (r.get('source') or '?').split('|')[0] not in TIER_CORE:
                tier = 'coverage'
            else:
                tier = 'core'
            if tier != want:
                continue
            x, t = r.get('co2_conversion_percent'), r.get('temperature_c')
            if x is None or t is None:
                continue
            try:
                x = float(x)
                t = float(t)
            except Exception:
                continue
            if not (0 <= x <= 100):
                continue
            pid = r.get('paper_id') or pdf_pid.get(r.get('pdf', ''))
            yr = pid_year.get(pid)
            s = support_of(r)
            if yr is None or not s or s.lower() == 'other':
                continue
            (train if yr < 2024 else test)[(s, region(t))].append(x)
        tr = {k: sum(v) / len(v) for k, v in train.items()}
        common = sorted(set(tr) & set(test))
        if not common:
            out[want] = dict(train_records=sum(len(v) for v in train.values()),
                             test_records=sum(len(v) for v in test.values()),
                             pairs=0, top_test=None, bot_test=None,
                             enrichment_pp=None, p_value=None)
            continue
        ks = sorted(common, key=lambda k: -tr[k])
        half = len(ks) // 2
        top, bot = set(ks[:half]), set(ks[len(ks) - half:])
        if (not top or not bot or not any(test[k] for k in top)
                or not any(test[k] for k in bot)):
            out[want] = dict(train_records=sum(len(v) for v in train.values()),
                             test_records=sum(len(v) for v in test.values()),
                             pairs=len(common), top_test=None, bot_test=None,
                             enrichment_pp=None, p_value=None)
            continue
        tt = sum(x for k in top for x in test[k]) / sum(len(test[k]) for k in top)
        bb = sum(x for k in bot for x in test[k]) / sum(len(test[k]) for k in bot)
        random.seed(42)
        N = 10000
        cnt = 0
        e0 = tt - bb
        for _ in range(N):
            k2 = common[:]
            random.shuffle(k2)
            tp_, bp_ = set(k2[:half]), set(k2[len(k2) - half:])
            dd = (sum(x for k in tp_ for x in test[k]) / sum(len(test[k]) for k in tp_)
                  - sum(x for k in bp_ for x in test[k]) / sum(len(test[k]) for k in bp_))
            if dd >= e0:
                cnt += 1
        out[want] = dict(train_records=sum(len(v) for v in train.values()),
                         test_records=sum(len(v) for v in test.values()),
                         pairs=len(common), top_test=round(tt, 1),
                         bot_test=round(bb, 1), enrichment_pp=round(e0, 1),
                         p_value=round((cnt + 1) / (N + 1), 4))
    return out


# ============================================================ optional ML
def eval_ml_baseline(records):
    """_EXPERIMENT_ML_LIT_V16 baseline port: Base features, X_norm target,
    GroupKFold(5), LightGBM 300 trees, random_state 42. Optional."""
    t0 = time.time()
    try:
        import lightgbm as lgb
        import pandas as pd
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import LabelEncoder
        from sklearn.metrics import r2_score
    except Exception as e:
        return {'status': 'skipped', 'reason': f'{type(e).__name__}: {e}',
                'elapsed_s': round(time.time() - t0, 1)}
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
    for c in ['promoter_1_content', 'co2_conversion_percent', 'ch4_selectivity_percent',
              'ni_loading_wt_pct', 'dispersion_pct', 'temperature_c',
              'calcination_temperature_c', 'calcination_time_h', 'reduction_temperature_c',
              'bet_surface_m2g', 'ni_size_nm', 'ghsv_ml_g_h', 'h2_co2_ratio',
              'pore_volume_cm3g', 'pore_size_nm', 'pressure_mpa']:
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

    def xeq(T):
        if pd.isna(T):
            return None
        for lim, v in [(200, 99.0), (250, 95.0), (300, 85.0), (350, 60.0),
                       (400, 35.0), (450, 18.0)]:
            if T < lim:
                return v
        return 8.0

    d['Xeq'] = d['temperature_c'].apply(xeq)
    d['X_norm'] = (d['co2_conversion_percent'] / d['Xeq'] * 100).clip(0, 200)
    d = d[d['X_norm'].notna() & np.isfinite(d['X_norm'])].copy()
    if len(d) < 50 or d['paper_id'].nunique() < 5:
        return {'status': 'skipped',
                'reason': f'insufficient data for 5-fold GroupKFold: '
                          f'{len(d)} rows, {d["paper_id"].nunique()} papers',
                'n_samples': int(len(d)),
                'n_papers': int(d['paper_id'].nunique()),
                'elapsed_s': round(time.time() - t0, 1)}
    params = dict(objective='regression', n_estimators=300, learning_rate=0.05,
                  num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, verbose=-1)
    X = d[BASE]
    y = d['X_norm'].values
    g = d['paper_id'].values
    preds = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.LGBMRegressor(**params)
        m.fit(X.iloc[tr], y[tr])
        preds[te] = m.predict(X.iloc[te])
    return {'status': 'ok', 'grouped_r2': round(float(r2_score(y, preds)), 3),
            'n_samples': int(len(d)), 'n_papers': int(d['paper_id'].nunique()),
            'elapsed_s': round(time.time() - t0, 1)}


# ============================================================ orchestration
def norm_mode_for(records, variant):
    if variant == 'minus_normalization_cached':
        return 'raw'
    n = len(records)
    if n == 0:
        return 'norm'
    frac = sum(1 for r in records[:min(n, 20000)]
               if r.get('support_norm') or r.get('prep_norm')) / min(n, 20000)
    return 'norm' if frac >= 0.01 else 'fallback'


def eval_variant(variant, match_mode='frozen', with_ml=False,
                 adaptive_sensitivity=True, force=False):
    """Evaluate one built variant. Primary metrics use `match_mode`
    ('frozen'); adaptive matching is embedded as sensitivity."""
    spec = B.VARIANTS.get(variant, {})
    recs_path = os.path.join(HERE, 'variants', f'{variant}.json')
    out_path = os.path.join(RESULTS_DIR, f'{variant}_metrics.json')
    if os.path.exists(out_path) and not force:
        print(f'[{variant}] metrics exist (use --force to overwrite)')
        return json.load(open(out_path, encoding='utf-8'))
    if not os.path.exists(recs_path):
        print(f'[{variant}] SKIP: no variant file')
        return None
    t0 = time.time()
    records = load_records(recs_path)
    maps = load_mappings()
    doi_to_pdf = maps['doi_to_pdf']
    gt_by_doi = load_gt()
    nm = norm_mode_for(records, variant)

    frozen = load_frozen_map()
    if frozen is None and match_mode == 'frozen':
        raise RuntimeError('frozen map missing: run --make-frozen first')

    # ---- primary (matching-dependent) ----
    if match_mode == 'frozen':
        cmap = frozen_lookup_map(frozen)
    else:
        cmap = build_adaptive_match(records, gt_by_doi, doi_to_pdf)
    nc = eval_numeric_curves(records, cmap, gt_by_doi, doi_to_pdf)

    metrics = {
        'identity': {
            'variant': variant,
            'proxy': spec.get('proxy'), 'fallback': spec.get('fallback'),
            'alias_of': spec.get('alias_of'),
            'matching': match_mode,
            'norm_mode': nm,
            'variant_path': os.path.relpath(recs_path, ROOT),
            'variant_sha256': B.sha256_file(recs_path),
            'frozen_map_sha256': B.sha256_file(frozen_map_path())
                if match_mode == 'frozen' else None,
            'eval_time': datetime.datetime.now().isoformat(),
        },
        'coverage': coverage_metrics(records, doi_to_pdf),
        'matched': {k: nc[k] for k in ('matched_catalysts', 'total_gt_catalysts')},
        'numeric': {k: nc[k] for k in ('macro_f1', 'field_scores')},
        'curves': nc['curve_summary'],
        'categorical': eval_categorical(records, nm),
        'provenance': eval_provenance(records),
        'quality': eval_quality(records, physics_clamp_applied=(variant != 'minus_physics')),
        'prospective': eval_prospective(records, nm),
        'prospective_page_validated': eval_prospective(
            [r for r in records
             if r.get('page_num') not in (None, '')
             or r.get('page') not in (None, '')], nm),
        'ml': eval_ml_baseline(records) if with_ml else {'status': 'not_requested'},
    }

    # ---- adaptive sensitivity (only matching-dependent blocks) ----
    if adaptive_sensitivity and match_mode == 'frozen':
        cmap_a = build_adaptive_match(records, gt_by_doi, doi_to_pdf)
        nc_a = eval_numeric_curves(records, cmap_a, gt_by_doi, doi_to_pdf)
        metrics['adaptive_sensitivity'] = {
            'matched': {k: nc_a[k] for k in ('matched_catalysts', 'total_gt_catalysts')},
            'numeric_macro_f1': nc_a['macro_f1'],
            'curves': nc_a['curve_summary'],
        }

    metrics['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(metrics, open(out_path, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1, default=_jdefault)
    print(f'[{variant}] matching={match_mode} matched={nc["matched_catalysts"]} '
          f'macroF1={nc["macro_f1"]} cat={metrics["categorical"]["macro_avg"]} '
          f'elapsed={metrics["elapsed_s"]}s')
    return metrics


# ============================================================ gates
def build_envelope():
    """Load the 4 original-script re-runs (tmp/pfc_ref_run{1..4}.json) and
    compute min/max envelopes for the matching-sensitive metrics. These
    re-runs prove pfc_v16_1c_full.json is one sample of a nondeterministic
    process (set-order tie resolution in fuzzy matching)."""
    runs = []
    for i in (1, 2, 3, 4):
        p = os.path.join(HERE, 'tmp', f'pfc_ref_run{i}.json')
        if os.path.exists(p):
            runs.append(json.load(open(p, encoding='utf-8')))
    if not runs:
        return None
    env = {}
    def span(vals):
        return {'min': min(vals), 'max': max(vals), 'runs': vals}
    env['macro_f1'] = span([r['macro_f1'] for r in runs])
    for fi, name in ((0, 'co2'), (1, 'ch4')):
        env[f'{name}_interpolated_points'] = span(
            [r[f'{name}_interpolated_points'] for r in runs])
        for k in ('mae', 'rmse', 'r2'):
            env[f'{name}_{k}'] = span([r['curve_summary'][fi][k] for r in runs])
    env['field_f1'] = {fs['field']: span([next(x['f1'] for x in r['field_scores']
                                             if x['field'] == fs['field'])
                                        for r in runs])
                       for fs in runs[0]['field_scores']}
    return env


def gate_full_adaptive(metrics):
    """Compare full adaptive metrics against the three benchmarks.

    Two check classes:
    - exact: quantities independent of fuzzy-match tie resolution
      (coverage, matched counts, GT points, categorical, provenance,
      performance points, physics) — must equal the benchmark.
    - sensitive: matching-dependent metrics — must fall within the
      original script's own run-to-run envelope (4 re-runs), with a
      tolerance band, because pfc_v16_1c_full.json is provably one sample
      of a nondeterministic process."""
    pfc = json.load(open(BENCH_PFC, encoding='utf-8'))
    rec = json.load(open(BENCH_RECOMPUTE, encoding='utf-8'))
    phys = json.load(open(BENCH_PHYS, encoding='utf-8'))
    env = build_envelope()
    checks = []

    def ck(name, got, want):
        checks.append({'class': 'exact', 'check': name, 'got': got,
                       'want': want, 'ok': got == want})

    def sens(name, got, want, env_key, rel=None, abs_tol=None):
        """Sensitive check: pass inside the union of the original-script
        run envelope and a benchmark-relative (or absolute) band."""
        e = (env or {}).get(env_key)
        if rel is not None:
            blo, bhi = want * (1 - rel), want * (1 + rel)
        else:
            blo, bhi = want - abs_tol, want + abs_tol
        lo = min(e['min'], blo) if e else blo
        hi = max(e['max'], bhi) if e else bhi
        checks.append({'class': 'sensitive', 'check': name, 'got': got,
                       'want': want, 'envelope': [e['min'], e['max']] if e else None,
                       'band': [round(lo, 4), round(hi, 4)],
                       'ok': lo <= got <= hi})

    ck('pfc.records', metrics['coverage']['records'], pfc['records'])
    ck('pfc.papers', metrics['coverage']['papers_with_pdf'], pfc['papers'])
    ck('pfc.matched_catalysts', metrics['matched']['matched_catalysts'],
       pfc['matched_catalysts'])
    ck('pfc.total_gt_catalysts', metrics['matched']['total_gt_catalysts'],
       pfc['total_gt_catalysts'])
    ck('pfc.co2_gt_points', metrics['curves']['co2_conversion']['gt_points'],
       pfc['co2_curve_points'])
    ck('pfc.ch4_gt_points', metrics['curves']['ch4_selectivity']['gt_points'],
       pfc['ch4_curve_points'])

    co2, ch4 = metrics['curves']['co2_conversion'], metrics['curves']['ch4_selectivity']
    sens('pfc.co2_interpolated', co2['interpolated_points'],
         pfc['co2_interpolated_points'], 'co2_interpolated_points', rel=0.06)
    sens('pfc.co2_mae', co2['mae'], pfc['curve_summary'][0]['mae'], 'co2_mae', rel=0.08)
    sens('pfc.co2_rmse', co2['rmse'], pfc['curve_summary'][0]['rmse'], 'co2_rmse', rel=0.08)
    sens('pfc.co2_r2', co2['r2'], pfc['curve_summary'][0]['r2'], 'co2_r2', abs_tol=0.15)
    sens('pfc.ch4_interpolated', ch4['interpolated_points'],
         pfc['ch4_interpolated_points'], 'ch4_interpolated_points', rel=0.06)
    sens('pfc.ch4_mae', ch4['mae'], pfc['curve_summary'][1]['mae'], 'ch4_mae', rel=0.08)
    sens('pfc.ch4_rmse', ch4['rmse'], pfc['curve_summary'][1]['rmse'], 'ch4_rmse', rel=0.08)
    sens('pfc.ch4_r2', ch4['r2'], pfc['curve_summary'][1]['r2'], 'ch4_r2', abs_tol=0.15)
    sens('pfc.macro_f1', metrics['numeric']['macro_f1'], pfc['macro_f1'],
         'macro_f1', abs_tol=0.005)
    fs_bad = []
    for fsw in pfc['field_scores']:
        got = next((x['f1'] for x in metrics['numeric']['field_scores']
                    if x['field'] == fsw['field']), None)
        e = (env or {}).get('field_f1', {}).get(fsw['field'])
        lo = (e['min'] if e else fsw['f1']) - 0.02
        hi = (e['max'] if e else fsw['f1']) + 0.02
        if got is None or not (lo <= got <= hi):
            fs_bad.append({'field': fsw['field'], 'got': got,
                           'bench': fsw['f1'],
                           'envelope': [e['min'], e['max']] if e else None})
    checks.append({'class': 'sensitive', 'check': 'pfc.field_scores_f1_in_envelope',
                   'got': f'{len(fs_bad)} out of band', 'want': '0',
                   'out_of_band': fs_bad, 'ok': not fs_bad})

    ck('recompute.categorical', {k: metrics['categorical'][k] for k in
                                 ('preparation_method', 'support', 'promoter', 'macro_avg')},
       rec['categorical'])
    pf = metrics['provenance']['provenance_full']
    ck('recompute.provenance', {k: pf[k] for k in
                                ('text_unique', 'vision_unique', 'both', 'total',
                                 'text_pct', 'vision_pct', 'both_pct', 'n_catalysts')},
       rec['provenance_full'])
    ck('recompute.performance_points', metrics['provenance']['performance_points'],
       rec['performance_points'])

    q = metrics['quality']
    ck('phys.flagged_records', q['flagged_records'], phys['flagged_records'])
    ck('phys.by_rule', q['by_rule'], phys['by_rule'])
    ck('phys.severe', q['severe_eq_violations'], phys['severe_eq_violations'])
    ck('phys.mild', q['mild_eq_violations'], phys['mild_eq_violations'])
    ck('phys.total_records', q['total_records'], phys['total_records'])
    ck('phys.by_channel', q['by_channel'], phys['by_channel'])

    ok = all(c['ok'] for c in checks)
    return {'ok': ok,
            'note': 'exact checks must equal the benchmark; sensitive checks '
                    'must fall within the original PFC script run-to-run '
                    'envelope (pfc_v16_1c_full.json is one sample of a '
                    'nondeterministic matching process — see '
                    'match/pfc_nondeterminism_envelope.json)',
            'checks': checks}


def _built_variants():
    manifest = json.load(open(os.path.join(HERE, 'manifest.json'),
                              encoding='utf-8'))
    return [v for v, s in manifest['variants'].items()
            if s.get('status') == 'built']


# ============================================================ summary
SUMMARY_COLS = ['variant', 'records', 'papers', 'proxy', 'fallback',
                'matched_catalysts', 'cat_macro_f1', 'numeric_macro_f1',
                'co2_mae', 'co2_median_ae', 'co2_spearman', 'co2_interp',
                'ch4_mae', 'ch4_median_ae', 'ch4_spearman', 'ch4_interp',
                'quality_flagged_pct', 'core_enrichment_pp',
                'coverage_enrichment_pp', 'ml_grouped_r2', 'ml_status',
                'ml_n_samples', 'ml_elapsed_s']


def summary_row(variant, m):
    c = m['curves']
    co2, ch4 = c.get('co2_conversion', {}), c.get('ch4_selectivity', {})
    ml = m.get('ml') or {}
    return {
        'variant': variant,
        'records': m['coverage']['records'],
        'papers': m['coverage']['papers_with_pdf'],
        'proxy': m['identity']['proxy'],
        'fallback': m['identity']['fallback'],
        'matched_catalysts': m['matched']['matched_catalysts'],
        'cat_macro_f1': m['categorical']['macro_avg'],
        'numeric_macro_f1': m['numeric']['macro_f1'],
        'co2_mae': co2.get('mae'), 'co2_median_ae': co2.get('median_ae'),
        'co2_spearman': co2.get('spearman'),
        'co2_interp': co2.get('interpolated_points'),
        'ch4_mae': ch4.get('mae'), 'ch4_median_ae': ch4.get('median_ae'),
        'ch4_spearman': ch4.get('spearman'),
        'ch4_interp': ch4.get('interpolated_points'),
        'quality_flagged_pct': m['quality']['flagged_pct'],
        'core_enrichment_pp': (m['prospective'].get('core') or {}).get('enrichment_pp'),
        'coverage_enrichment_pp': (m['prospective'].get('coverage') or {}).get('enrichment_pp'),
        'ml_grouped_r2': ml.get('grouped_r2'),
        'ml_status': ml.get('status'),
        'ml_n_samples': ml.get('n_samples'),
        'ml_elapsed_s': ml.get('elapsed_s'),
    }


def write_summary(all_metrics):
    rows = {v: summary_row(v, m) for v, m in all_metrics.items() if m}
    # attach bootstrap CI columns when available (additive; original columns
    # are never altered)
    ci_map = {'cat_macro_f1': 'cat_macro_f1',
              'numeric_macro_f1': 'numeric_macro_f1',
              'co2_mae': 'co2_mae', 'ch4_mae': 'ch4_mae',
              'quality_flagged_pct': 'quality_flagged_pct'}
    for v, row in rows.items():
        bp = os.path.join(RESULTS_DIR, f'{v}_bootstrap.json')
        if not os.path.exists(bp):
            continue
        bt = json.load(open(bp, encoding='utf-8'))
        for col, key in ci_map.items():
            s2 = (bt.get('metrics') or {}).get(key) or {}
            row[f'{col}_ci95'] = s2.get('ci95')
    out = {
        'created': datetime.datetime.now().isoformat(),
        'primary_matching': 'frozen (match/frozen_full_match.json); adaptive '
                            'matching is sensitivity-only, embedded in each '
                            'variant metrics JSON',
        'columns': SUMMARY_COLS,
        'rows': rows,
    }
    json.dump(out, open(os.path.join(RESULTS_DIR, 'summary.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1, default=_jdefault)
    import csv
    all_cols = ['variant'] + SUMMARY_COLS[1:] + [f'{c}_ci95' for c in ci_map]
    with open(os.path.join(RESULTS_DIR, 'summary.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=all_cols, extrasaction='ignore')
        w.writeheader()
        for v in rows.values():
            w.writerow(v)
    print(f'summary written: {len(rows)} variants')


def update_manifest_metrics(variants_done):
    mp = os.path.join(HERE, 'manifest.json')
    manifest = json.load(open(mp, encoding='utf-8'))
    for v in variants_done:
        if v in manifest['variants']:
            manifest['variants'][v]['metrics_status'] = 'evaluated'
            manifest['variants'][v]['metrics'] = f'_ablation_full/results/{v}_metrics.json'
    json.dump(manifest, open(mp, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1, default=_jdefault)


# ============================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variant', help='evaluate one built variant (frozen primary)')
    ap.add_argument('--all-built', action='store_true',
                    help='evaluate all variants with status=built in manifest')
    ap.add_argument('--make-frozen', action='store_true',
                    help='build frozen match map from the full variant '
                         '(runs full adaptive gate first)')
    ap.add_argument('--adaptive', action='store_true',
                    help='use adaptive matching as primary (default: frozen)')
    ap.add_argument('--ml', action='store_true',
                    help='also run the optional LightGBM baseline')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--details', metavar='VARIANT',
                    help='write per-paper details for bootstrap')
    ap.add_argument('--details-all', action='store_true')
    ap.add_argument('--bootstrap', type=int, metavar='N',
                    help='run paired paper-level bootstrap with N replicates '
                         '(with --variant or --all-built)')
    ap.add_argument('--aggregate-repeats', action='store_true',
                    help='aggregate phase3 *_r{n}_metrics.json into repeat_summary')
    args = ap.parse_args()

    if args.aggregate_repeats:
        aggregate_repeats()
        return

    if args.details or args.details_all:
        variants = _built_variants() if args.details_all else [args.details]
        for v in variants:
            compute_details(v, force=args.force)
            print(f'[{v}] details written')
        return

    if args.bootstrap:
        variants = _built_variants() if args.all_built else [args.variant or 'full']
        boots = {}
        for v in variants:
            bt = bootstrap_variant(v, n_boot=args.bootstrap, force=args.force)
            boots[v] = bt
            m = (bt or {}).get('metrics', {})
            co2 = m.get('co2_mae', {})
            print(f'[{v}] boot x{args.bootstrap}: catF1 '
                  f'{m.get("cat_macro_f1", {}).get("mean")} '
                  f'co2_mae {co2.get("mean")} ci95={co2.get("ci95")}')
        write_bootstrap_summary(boots)
        return

    if args.make_frozen:
        # full adaptive gate first
        m = eval_variant('full', match_mode='adaptive', with_ml=args.ml,
                         adaptive_sensitivity=False, force=True)
        gate = gate_full_adaptive(m)
        n_bad = sum(1 for c in gate['checks'] if not c['ok'])
        print(f'FULL ADAPTIVE GATE: {"PASS" if gate["ok"] else "FAIL"} '
              f'({len(gate["checks"]) - n_bad}/{len(gate["checks"])} checks)')
        for c in gate['checks']:
            if not c['ok']:
                print(f'  MISMATCH {c["check"]}: got {c["got"]} want {c["want"]}')
        json.dump(gate, open(os.path.join(RESULTS_DIR, 'full_adaptive_gate.json'),
                             'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=_jdefault)
        env = build_envelope()
        if env:
            env['_note'] = ('4 re-runs of the original PFC_V16_1C_SRCFILTER.py '
                            '(copied to _ablation_full/tmp/pfc_copy.py, outputs '
                            'redirected) on unchanged inputs; proves the '
                            'benchmark is nondeterministic across processes')
            env['_benchmark'] = 'pfc_v16_1c_full.json'
            json.dump(env, open(os.path.join(
                MATCH_DIR, 'pfc_nondeterminism_envelope.json'), 'w',
                encoding='utf-8'), ensure_ascii=False, indent=1, default=_jdefault)
        if not gate['ok']:
            print('gate failed; frozen map NOT written. Fix the eval port first.')
            sys.exit(1)
        recs = load_records(os.path.join(HERE, 'variants', 'full.json'))
        gt_by_doi = load_gt()
        cmap = build_adaptive_match(recs, gt_by_doi, load_mappings()['doi_to_pdf'])
        d = save_frozen_map(cmap, os.path.join(HERE, 'variants', 'full.json'))
        print(f'frozen map written: {d["n_matched"]} entries')
        return

    if args.variant or args.all_built:
        if load_frozen_map() is None and not args.adaptive:
            print('frozen map missing; run --make-frozen first')
            sys.exit(1)
        if args.all_built:
            manifest = json.load(open(os.path.join(HERE, 'manifest.json'),
                                      encoding='utf-8'))
            variants = [v for v, s in manifest['variants'].items()
                        if s.get('status') == 'built']
        else:
            variants = [args.variant]
        all_metrics = {}
        done = []
        for v in variants:
            m = eval_variant(v,
                             match_mode='adaptive' if args.adaptive else 'frozen',
                             with_ml=args.ml, force=args.force)
            if m:
                all_metrics[v] = m
                done.append(v)
        # merge with on-disk metrics of all other variants so the summary
        # keeps every evaluated variant
        import glob as _glob
        for f in _glob.glob(os.path.join(RESULTS_DIR, '*_metrics.json')):
            mm = json.load(open(f, encoding='utf-8'))
            vv = mm.get('identity', {}).get('variant')
            if vv and vv not in all_metrics:
                all_metrics[vv] = mm
        write_summary(all_metrics)
        update_manifest_metrics(done)
        return

    ap.print_help()




# ============================================================ per-paper details
def compute_details(variant, force=False):
    """Per-paper details for bootstrap, written to
    results/{variant}_details.json. Uses the primary (frozen) matching and
    the variant's norm_mode, so bootstrap aggregates match the primary
    metrics' definitions exactly."""
    det_path = os.path.join(RESULTS_DIR, f'{variant}_details.json')
    if os.path.exists(det_path) and not force:
        return json.load(open(det_path, encoding='utf-8'))
    recs_path = os.path.join(HERE, 'variants', f'{variant}.json')
    records = load_records(recs_path)
    maps = load_mappings()
    doi_to_pdf = maps['doi_to_pdf']
    gt_by_doi = load_gt()
    nm = norm_mode_for(records, variant)
    frozen = load_frozen_map()
    cmap = frozen_lookup_map(frozen)

    _, nc_det = eval_numeric_curves(records, cmap, gt_by_doi, doi_to_pdf,
                                    collect_details=True)
    _, cat_det = eval_categorical(records, nm, collect_details=True)

    # quality per DOI (records without a DOI mapping -> __UNMAPPED__ cluster)
    rec_doi = _rec_doi_fn()
    q_det = defaultdict(lambda: {'total': 0, 'flagged': 0,
                                 'severe': 0, 'mild': 0})
    for r in records:
        doi = rec_doi(r) or '__UNMAPPED__'
        q = q_det[doi]
        q['total'] += 1
        tags = _phys_tags(r)
        if tags:
            q['flagged'] += 1
        q['severe'] += tags.count('R1_eq_severe')
        q['mild'] += tags.count('R1_eq_mild')

    papers = sorted(set(cat_det.get('preparation_method', {}))
                    | set(nc_det['numeric']) | set(nc_det['curves'])
                    | (set(q_det) - {'__UNMAPPED__'}))
    details = {
        'variant': variant, 'matching': 'frozen', 'norm_mode': nm,
        'papers': papers,
        'categorical': cat_det,
        'numeric': nc_det['numeric'],
        'curves': nc_det['curves'],
        'quality': dict(q_det),
        'created': datetime.datetime.now().isoformat(),
    }
    json.dump(details, open(det_path, 'w', encoding='utf-8'),
              ensure_ascii=False, default=_jdefault)
    return details


# ============================================================ bootstrap
def _spearman(a, b):
    import pandas as pd
    if len(a) < 2:
        return None
    v = float(pd.Series(a).corr(pd.Series(b), method='spearman'))
    return None if v != v else v


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return 2 * p * r / (p + r) if p + r else 0


def bootstrap_variant(variant, n_boot=1000, seed=42, force=False):
    """Paired cluster bootstrap over papers. Aggregates per-replicate metrics
    from results/{variant}_details.json."""
    out_path = os.path.join(RESULTS_DIR, f'{variant}_bootstrap.json')
    if os.path.exists(out_path) and not force:
        return json.load(open(out_path, encoding='utf-8'))
    det = compute_details(variant)
    papers = det['papers']
    if not papers:
        out = {'variant': variant, 'error': 'no papers in details'}
        json.dump(out, open(out_path, 'w', encoding='utf-8'))
        return out
    rng = np.random.RandomState(seed)
    P = len(papers)
    pidx = {d: i for i, d in enumerate(papers)}
    draws = rng.randint(0, P, size=(n_boot, P))

    cat_fields = ['preparation_method', 'support', 'promoter']
    cat_arr = {f: {k: np.array([det['categorical'].get(f, {}).get(d, {})
                                .get(k, 0) for d in papers], dtype=float)
                   for k in ('tp', 'fp', 'fn')}
               for f in cat_fields}
    num_fields = sorted({f for d in det['numeric'].values() for f in d})
    num_arr = {f: {k: np.array([det['numeric'].get(d, {}).get(f, {})
                                .get(kk, 0) for d in papers], dtype=float)
                   for k, kk in (('gt', 'gt_count'), ('sys', 'sys_count'),
                                 ('tpr', 'tp_recall'), ('tpp', 'tp_precision'))}
               for f in num_fields}
    q_arr = {k: np.array([det['quality'].get(d, {}).get(k, 0)
                          for d in papers], dtype=float)
             for k in ('total', 'flagged', 'severe', 'mild')}

    reps = {k: [] for k in ('cat_macro_f1', 'numeric_macro_f1',
                            'co2_mae', 'co2_median_ae', 'co2_spearman',
                            'co2_interp_coverage', 'ch4_mae', 'ch4_median_ae',
                            'ch4_spearman', 'ch4_interp_coverage',
                            'quality_flagged_pct', 'quality_severe',
                            'quality_mild')}
    for b in range(n_boot):
        idx = draws[b]
        f1s = []
        for f in cat_fields:
            tp = cat_arr[f]['tp'][idx].sum()
            fp = cat_arr[f]['fp'][idx].sum()
            fn = cat_arr[f]['fn'][idx].sum()
            f1s.append(_prf(tp, fp, fn))
        reps['cat_macro_f1'].append(sum(f1s) / len(f1s))
        f1s = []
        for f in num_fields:
            a = num_arr[f]
            rec_ = a['tpr'][idx].sum() / a['gt'][idx].sum() if a['gt'][idx].sum() else 0
            pre = a['tpp'][idx].sum() / a['sys'][idx].sum() if a['sys'][idx].sum() else 0
            f1s.append(2 * pre * rec_ / (pre + rec_) if pre + rec_ else 0)
        reps['numeric_macro_f1'].append(sum(f1s) / len(f1s) if f1s else 0)

        for field, tag in (('co2_conversion', 'co2'), ('ch4_selectivity', 'ch4')):
            pairs, gt_pts = [], 0
            for d_i in idx:
                cd = det['curves'].get(papers[d_i], {}).get(field)
                if cd:
                    pairs.extend(cd['pairs'])
                    gt_pts += cd['gt_points']
            if len(pairs) >= 2:
                g = np.array([p[0] for p in pairs])
                i = np.array([p[1] for p in pairs])
                ae = np.abs(g - i)
                reps[f'{tag}_mae'].append(float(ae.mean()))
                reps[f'{tag}_median_ae'].append(float(np.median(ae)))
                reps[f'{tag}_spearman'].append(_spearman(g, i))
                reps[f'{tag}_interp_coverage'].append(
                    len(pairs) / gt_pts if gt_pts else None)
            else:
                for k in ('mae', 'median_ae', 'spearman', 'interp_coverage'):
                    reps[f'{tag}_{k}'].append(None)

        tot = q_arr['total'][idx].sum()
        reps['quality_flagged_pct'].append(
            100 * q_arr['flagged'][idx].sum() / tot if tot else None)
        reps['quality_severe'].append(float(q_arr['severe'][idx].sum()))
        reps['quality_mild'].append(float(q_arr['mild'][idx].sum()))

    def summarize(vals):
        v = [x for x in vals if x is not None]
        if not v:
            return {'mean': None, 'sd': None, 'median': None,
                    'ci95': [None, None], 'n_valid': 0}
        v = np.array(v)
        return {'mean': round(float(v.mean()), 4),
                'sd': round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
                'median': round(float(np.median(v)), 4),
                'ci95': [round(float(np.percentile(v, 2.5)), 4),
                         round(float(np.percentile(v, 97.5)), 4)],
                'n_valid': len(v)}

    out = {
        'variant': variant, 'n_boot': n_boot, 'seed': seed,
        'n_papers': P,
        'protocol': 'paired cluster bootstrap: resample papers with '
                    'replacement, re-aggregate from per-paper details '
                    '(frozen matching)',
        'metrics': {k: summarize(v) for k, v in reps.items()},
        'created': datetime.datetime.now().isoformat(),
    }
    json.dump(out, open(out_path, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1, default=_jdefault)
    return out


def write_bootstrap_summary(boots):
    keys = ['cat_macro_f1', 'numeric_macro_f1', 'co2_mae', 'co2_median_ae',
            'co2_spearman', 'co2_interp_coverage', 'ch4_mae', 'ch4_median_ae',
            'ch4_spearman', 'ch4_interp_coverage', 'quality_flagged_pct']
    rows = {}
    for v, bt in boots.items():
        if not bt or 'metrics' not in bt:
            rows[v] = {'variant': v, 'error': (bt or {}).get('error', 'missing')}
            continue
        row = {'variant': v, 'n_papers': bt['n_papers']}
        for k in keys:
            s = bt['metrics'].get(k, {})
            row[f'{k}_mean'] = s.get('mean')
            row[f'{k}_sd'] = s.get('sd')
            row[f'{k}_ci95'] = s.get('ci95')
        rows[v] = row
    out = {'created': datetime.datetime.now().isoformat(),
           'protocol': boots.get('full', {}).get('protocol'),
           'rows': rows}
    json.dump(out, open(os.path.join(RESULTS_DIR, 'bootstrap_summary.json'),
                        'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=_jdefault)
    import csv
    cols = ['variant', 'n_papers']
    for k in keys:
        cols += [f'{k}_mean', f'{k}_sd', f'{k}_ci95']
    with open(os.path.join(RESULTS_DIR, 'bootstrap_summary.csv'), 'w',
              newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows.values():
            w.writerow({c: r.get(c) for c in cols})
    print(f'bootstrap summary: {len(rows)} variants')


# ============================================================ repeat aggregator
def aggregate_repeats():
    """Aggregate {template}_r{n}_metrics.json into repeat_summary. Works with
    however many repeats exist; n_repeats<3 is flagged incomplete, never
    faked."""
    import glob as _glob
    groups = defaultdict(dict)
    for f in _glob.glob(os.path.join(RESULTS_DIR, '*_r[0-9]*_metrics.json')):
        base = os.path.basename(f)[:-len('_metrics.json')]
        m = re.match(r'^(.*)_r(\d+)$', base)
        if not m:
            continue
        tpl, n = m.group(1), int(m.group(2))
        groups[tpl][n] = json.load(open(f, encoding='utf-8'))
    metric_getters = {
        'records': lambda m: m['coverage']['records'],
        'matched_catalysts': lambda m: m['matched']['matched_catalysts'],
        'cat_macro_f1': lambda m: m['categorical']['macro_avg'],
        'numeric_macro_f1': lambda m: m['numeric']['macro_f1'],
        'co2_mae': lambda m: m['curves'].get('co2_conversion', {}).get('mae'),
        'ch4_mae': lambda m: m['curves'].get('ch4_selectivity', {}).get('mae'),
        'quality_flagged_pct': lambda m: m['quality']['flagged_pct'],
        'ml_grouped_r2': lambda m: (m.get('ml') or {}).get('grouped_r2'),
    }
    out = {'created': datetime.datetime.now().isoformat(), 'templates': {}}
    for tpl, reps in sorted(groups.items()):
        ent = {'n_repeats': len(reps),
               'incomplete_repeats': len(reps) < 3,
               'repeats_present': sorted(reps), 'metrics': {}}
        for name, get in metric_getters.items():
            vals = []
            for n in sorted(reps):
                try:
                    v = get(reps[n])
                except Exception:
                    v = None
                if v is not None:
                    vals.append(v)
            if vals:
                ent['metrics'][name] = {
                    'mean': round(float(np.mean(vals)), 4),
                    'sd': round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                    'min': round(float(min(vals)), 4),
                    'max': round(float(max(vals)), 4),
                    'n': len(vals)}
            else:
                ent['metrics'][name] = {'mean': None, 'sd': None, 'min': None,
                                        'max': None, 'n': 0}
        out['templates'][tpl] = ent
    if not groups:
        out['note'] = 'no phase3 repeat metrics found yet (expected: phase3 ' \
                      'variants are pending_data); aggregator is ready.'
    json.dump(out, open(os.path.join(RESULTS_DIR, 'repeat_summary.json'),
                        'w', encoding='utf-8'), ensure_ascii=False, indent=1,
              default=_jdefault)
    import csv
    with open(os.path.join(RESULTS_DIR, 'repeat_summary.csv'), 'w',
              newline='', encoding='utf-8-sig') as f:
        cols = ['template', 'n_repeats', 'incomplete_repeats']
        for name in metric_getters:
            cols += [f'{name}_mean', f'{name}_sd', f'{name}_min', f'{name}_max']
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for tpl, ent in out['templates'].items():
            row = {'template': tpl, 'n_repeats': ent['n_repeats'],
                   'incomplete_repeats': ent['incomplete_repeats']}
            for name in metric_getters:
                mtr = ent['metrics'][name]
                row[f'{name}_mean'] = mtr['mean']
                row[f'{name}_sd'] = mtr['sd']
                row[f'{name}_min'] = mtr['min']
                row[f'{name}_max'] = mtr['max']
            w.writerow(row)
    print(f'repeat summary: {len(groups)} template groups')
    return out


if __name__ == '__main__':
    main()
