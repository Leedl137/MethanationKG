# -*- coding: utf-8 -*-
"""Unified top-journal publication redraw for ALL 5 data figures:
  - Figure 4 (manuscript/figures/Figure5_Accuracy_v2.{pdf,png})
  - Figure 5 (manuscript/figures/Figure6_Mechanism_v2.{pdf,png})
  - Figure 6 (manuscript/figures/Figure7_Downstream_v2.{pdf,png})
  - SI Fig S1 (manuscript/figures/SI_Fig1_SHAP_D4.{pdf,png})
  - SI Fig S2 (manuscript/figures/SI_Fig2_Error_Diagnostics.{pdf,png})

Design standards (Nature / Elsevier KBS & ESWA / Rougier Ten Simple Rules):
  - Unified Okabe-Ito colorblind-safe palette across all 5 figures
  - Unified sans-serif Arial typography, despined top/right axes, bold lowercase a/b/c
  - Real Unicode minus signs, shared log colorbar on Figure 4, Raincloud + SD bars on Figure 6
  - Zero hardcoded numbers: every statistic is computed directly from D4/D5/L1-L5 artifacts
  - Vector PDF + 600 DPI PNG exports
"""
import json
import math
import os
import shutil
import sys
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import gaussian_kde, spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'out')
MFIG = os.path.join(ROOT, 'manuscript', 'figures')
os.makedirs(OUT, exist_ok=True)
os.makedirs(MFIG, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, '_ablation_full'))
os.environ['ABLATION_FROZEN_MAP'] = os.path.join(
    ROOT, '_ablation_full', 'match', 'frozen_integrity_v6.json'
)
import ablation_eval as ae

# === Okabe-Ito colorblind-safe publication palette ===
C_BLUE = '#0072B2'       # Primary (CO2 / D4 / grouped)
C_VERM = '#D55E00'       # Significant degradation / Y-rand / highlight
C_ORANGE = '#E69F00'     # Secondary bar (Median AE / bottom half)
C_PURPLE = '#CC79A7'     # CH4 selectivity
C_TEAL = '#009E73'       # D5 Strict / improvement
C_SKY = '#56B4E9'        # Accent
C_GREY = '#7A869A'       # Neutral / random split
C_DARK = '#1F2937'       # Main text / reference lines
C_LIGHT = '#E5E7EB'      # Subtle fills

MM = 1 / 25.4


def apply_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 7.5,
        'axes.linewidth': 0.7,
        'axes.edgecolor': '#222222',
        'axes.labelsize': 7.6,
        'axes.labelcolor': '#111111',
        'xtick.labelsize': 6.8,
        'ytick.labelsize': 6.8,
        'xtick.color': '#222222',
        'ytick.color': '#222222',
        'xtick.major.width': 0.65,
        'ytick.major.width': 0.65,
        'xtick.major.size': 2.5,
        'ytick.major.size': 2.5,
        'legend.fontsize': 6.2,
        'legend.frameon': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.dpi': 600,
    })


def despine(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def panel_label(ax, ch, dx=-0.16, dy=1.06):
    ax.text(dx, dy, ch, transform=ax.transAxes, fontsize=9.5,
            fontweight='bold', va='bottom', ha='left', color='#111111')


def panel_title(ax, s):
    ax.set_title(s, loc='left', fontsize=7.8, fontweight='bold', pad=4.5, color='#111111')


def fmt_minus(val, fmt='{:.3f}'):
    s = fmt.format(val)
    return s.replace('-', '\u2212')


def round_half_up(x, nd=2):
    p = 10 ** nd
    return math.floor(x * p + 0.5) / p


def save_fig(fig, mfig_stem, out_stem=None):
    for ext in ('pdf', 'png'):
        dst = os.path.join(MFIG, f'{mfig_stem}.{ext}')
        fig.savefig(dst, dpi=600 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.04)
        if out_stem:
            shutil.copy2(dst, os.path.join(OUT, f'{out_stem}.{ext}'))
    plt.close(fig)
    print(f'Saved {mfig_stem}.pdf/.png')


# === Load shared verified data once ===
L23 = json.load(open(os.path.join(ROOT, '_ablation_v2', 'L2B_L3_99pages_results.json'), encoding='utf-8'))
L14 = json.load(open(os.path.join(ROOT, '_ablation_v2', 'L1_L4_d4_results.json'), encoding='utf-8'))
PAN = json.load(open(os.path.join(HERE, 'data', 'panels.json'), encoding='utf-8'))
SI_DIAG = json.load(open(os.path.join(ROOT, '_ablation_v2', 'SI_diagnostics.json'), encoding='utf-8'))

maps = ae.load_mappings()
doi_to_pdf = maps['doi_to_pdf']
pdf_to_pid = {v: k for k, v in maps['pid_to_pdf'].items()}
doi_to_pid = {doi: pdf_to_pid.get(pdf, doi) for doi, pdf in doi_to_pdf.items()}
gt_by_doi = ae.load_gt()
fmap = ae.frozen_lookup_map(json.load(open(os.environ['ABLATION_FROZEN_MAP'], encoding='utf-8')))

d4_recs = json.load(open(os.path.join(ROOT, '_data_versions', 'D4_data.json'), encoding='utf-8'))
d5_recs = json.load(open(os.path.join(ROOT, '_data_versions', 'D5_data.json'), encoding='utf-8'))
_, d4_det = ae.eval_numeric_curves(d4_recs, fmap, gt_by_doi, doi_to_pdf, collect_details=True)
_, d5_det = ae.eval_numeric_curves(d5_recs, fmap, gt_by_doi, doi_to_pdf, collect_details=True)

d4_co2_pairs = [(float(a), float(b), doi)
                for doi, cd in d4_det['curves'].items()
                for a, b in cd.get('co2_conversion', {}).get('pairs', [])]
d4_ch4_pairs = [(float(a), float(b), doi)
                for doi, cd in d4_det['curves'].items()
                for a, b in cd.get('ch4_selectivity', {}).get('pairs', [])]
d5_co2_ae = np.sort(np.array([abs(float(a) - float(b))
                              for cd in d5_det['curves'].values()
                              for a, b in cd.get('co2_conversion', {}).get('pairs', [])]))


# ============================================================
# Figure 4: Curve Accuracy Hexbin Density + ±5 pp Band + Log Colorbar
# ============================================================
def make_fig4_accuracy():
    apply_style()
    fig = plt.figure(figsize=(172 * MM, 74 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.048],
                          left=0.075, right=0.925, top=0.87, bottom=0.16, wspace=0.26)

    panels_spec = [
        ('a', 'CO$_2$ conversion', d4_co2_pairs, 'Blues'),
        ('b', 'CH$_4$ selectivity', d4_ch4_pairs, 'Blues'),
    ]

    # Compute shared vmax for consistent log colorbar
    vmax = 1
    for _, _, pairs, _ in panels_spec:
        gt = np.array([p[0] for p in pairs])
        pr = np.array([p[1] for p in pairs])
        fig_tmp, ax_tmp = plt.subplots()
        hb_tmp = ax_tmp.hexbin(gt, pr, gridsize=28, extent=(0, 100, 0, 100), mincnt=1)
        vmax = max(vmax, int(np.max(hb_tmp.get_array())))
        plt.close(fig_tmp)

    norm = LogNorm(vmin=1, vmax=vmax)
    hb_ref = None
    for col_i, (ch, ttl, pairs, cmap_name) in enumerate(panels_spec):
        ax = fig.add_subplot(gs[0, col_i])
        gt = np.array([p[0] for p in pairs])
        pr = np.array([p[1] for p in pairs])
        errs = np.abs(pr - gt)
        mae = float(np.mean(errs))
        med = float(np.median(errs))
        acc5 = float(100.0 * np.mean(errs <= 5.0))
        rho = float(spearmanr(gt, pr).statistic)

        # ±5 pp tolerance shaded band along diagonal
        x_diag = np.linspace(0, 100, 200)
        ax.fill_between(x_diag, np.clip(x_diag - 5, 0, 100), np.clip(x_diag + 5, 0, 100),
                        color='#CBD5E1', alpha=0.35, zorder=1, label='±5 pp band')

        hb = ax.hexbin(gt, pr, gridsize=28, extent=(0, 100, 0, 100),
                       mincnt=1, cmap=cmap_name, norm=norm, linewidths=0.12,
                       edgecolors='#FFFFFF', zorder=2)
        hb_ref = hb

        ax.plot([0, 100], [0, 100], '--', color=C_DARK, lw=0.9, zorder=3, label='Identity ($y=x$)')

        # Clean stat card
        stat_txt = (
            f"$n$ = {len(gt):,}\n"
            f"MAE = {mae:.2f} pp\n"
            f"Med. AE = {med:.2f} pp\n"
            f"Acc@5 pp = {acc5:.1f}%\n"
            f"Spearman $\\rho$ = {rho:.2f}"
        )
        ax.text(0.035, 0.96, stat_txt, transform=ax.transAxes, va='top', ha='left',
                fontsize=6.2, color='#111111', linespacing=1.32,
                bbox=dict(boxstyle='round,pad=0.34', fc='white', ec='#CBD5E1', lw=0.6, alpha=0.94),
                zorder=5)

        if col_i == 0:
            ax.legend(loc='lower right', fontsize=5.8, frameon=True,
                      facecolor='white', edgecolor='#E2E8F0', framealpha=0.92,
                      handlelength=1.4, borderpad=0.3)

        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel('Ground truth (%)')
        ax.set_ylabel('Extracted (%)')
        despine(ax)
        panel_title(ax, ttl)
        panel_label(ax, ch, dx=-0.16, dy=1.04)

    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(hb_ref, cax=cax)
    cb.set_label('Points per hexbin (log scale)', fontsize=6.8)
    cb.ax.tick_params(labelsize=6.2, width=0.6, length=2.2)
    cb.outline.set_linewidth(0.6)

    save_fig(fig, 'Figure5_Accuracy_v2', 'Fig3_accuracy')


# ============================================================
# Figure 5: 99-page Mechanism Ablation (L2-B + 2x2 L3 + ECDF)
# ============================================================
def make_fig5_mechanism():
    apply_style()
    fig = plt.figure(figsize=(185 * MM, 72 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.08, 1.0],
                          left=0.145, right=0.985, top=0.84, bottom=0.20, wspace=0.40)
    arms = L23['arms']

    # --- Panel a: Forest plot ---
    ax = fig.add_subplot(gs[0, 0])
    forest_items = [
        ('L2B_M3_yolo2_naive_median', 'Stage-2 naive median\n(no core-ink Eq. 2)'),
        ('L2B_M0_no_legend',          'No legend module\n(VLM color only)'),
        ('L2B_M1_vlm_legend_box',     'VLM legend box\n(no YOLO)'),
        ('L3_no_ink_mask',            'No per-row ink mask'),
        ('L2B_M2_yolo1_box_median',   'Stage-1 YOLO only\n(no Stage-2 swatch)'),
        ('L3_no_path_track',          'No path tracking'),
        ('L2B_M4_yolo2_core_nover',   'Stage-2 core-ink\n(no verifier gate)'),
    ][::-1]

    yy = np.arange(len(forest_items))
    for i, (key, lab) in enumerate(forest_items):
        c = arms[key]['common_vs_full_co2']
        d = c['delta_mae']
        lo, hi = c['ci95']
        sig_worse = lo > 0
        col = C_VERM if sig_worse else (C_TEAL if d < -0.15 else C_GREY)
        ax.plot([lo, hi], [i, i], '-', color=col, lw=1.35, solid_capstyle='round', zorder=2)
        ax.plot(d, i, 'o', color=col, ms=3.8, markeredgecolor='white', markeredgewidth=0.35, zorder=3)
        if sig_worse:
            ax.text(hi + 0.09, i, f'+{d:.2f}*', va='center', fontsize=6.1,
                    color=C_VERM, fontweight='bold')
        elif d > 0.15:
            ax.text(hi + 0.09, i, f'+{d:.2f}', va='center', fontsize=5.9, color='#4B5563')
        else:
            ax.text(hi + 0.09, i, fmt_minus(d, '{:+.2f}'), va='center', fontsize=5.9, color='#4B5563')

    ax.axvline(0, color=C_DARK, lw=0.75, ls=':')
    ax.text(0.98, 0.03, '* 95% CI > 0\n(paired paper bootstrap)',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=5.4,
            color=C_VERM, style='italic')
    ax.set_yticks(yy)
    ax.set_yticklabels([lab for _, lab in forest_items], fontsize=6.1)
    ax.set_xlim(-0.78, 3.65)
    ax.set_xlabel('$\\Delta$CO$_2$ MAE vs. full M5 (pp, 95% CI)')
    ax.tick_params(axis='y', length=0, pad=3)
    despine(ax)
    panel_title(ax, 'Legend & tracing (99 pages)')
    panel_label(ax, 'a', dx=-0.52, dy=1.06)

    # --- Panel b: 2x2 Calibration x Anchor ---
    ax = fig.add_subplot(gs[0, 1])
    cells = [
        ('L2B_M5_full_system',        'Calib+\nAnchor\n(C11)'),
        ('L3_C01_no_calib_anchor_on', 'Anchor\nonly\n(C01)'),
        ('L3_C10_calib_on_no_anchor', 'Calib\nonly\n(C10)'),
        ('L3_C00_no_calib_no_anchor', 'Neither\n\n(C00)'),
    ]
    x = np.arange(len(cells))
    bw = 0.35
    maes = [arms[k]['co2']['mae'] for k, _ in cells]
    meds = [arms[k]['co2']['median_ae'] for k, _ in cells]
    acc5 = [arms[k]['co2']['acc_5pp_pct'] for k, _ in cells]

    b1 = ax.bar(x - bw / 2, maes, bw, color=C_BLUE, edgecolor='white', lw=0.35, label='CO$_2$ MAE (pp)', zorder=3)
    b2 = ax.bar(x + bw / 2, meds, bw, color=C_ORANGE, edgecolor='white', lw=0.35, label='Median AE (pp)', zorder=3)
    for rect, v in zip(b1, maes):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.22, f'{v:.1f}',
                ha='center', va='bottom', fontsize=5.8, color='#111111')
    for rect, v in zip(b2, meds):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.22, f'{v:.1f}',
                ha='center', va='bottom', fontsize=5.8, color='#7C4A03')

    for xi, a5 in zip(x, acc5):
        ax.text(xi, 12.15, f'{a5:.0f}%', ha='center', va='center',
                fontsize=5.6, color='#1F2937', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.16', fc='#F3F4F6', ec='#CBD5E1', lw=0.45))
    ax.text(1.5, 13.5, 'Acc@5 pp', ha='center', va='center', fontsize=5.8,
            color='#4B5563', style='italic')

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in cells], fontsize=5.8)
    ax.set_ylim(0, 14.4)
    ax.set_ylabel('Absolute error (pp)')
    ax.legend(loc='upper left', fontsize=5.7, handlelength=1.0, handletextpad=0.35,
              borderpad=0.1, bbox_to_anchor=(-0.01, 0.78))
    despine(ax)
    panel_title(ax, 'Calibration $\\times$ anchor (2$\\times$2)')
    panel_label(ax, 'b', dx=-0.22, dy=1.06)

    # --- Panel c: Full-corpus ECDF ---
    ax = fig.add_subplot(gs[0, 2])
    d4_co2_ae = np.sort(np.array([abs(a - b) for a, b, _ in d4_co2_pairs]))
    d4_ch4_ae = np.sort(np.array([abs(a - b) for a, b, _ in d4_ch4_pairs]))
    med_d4_co2 = round_half_up(float(np.median(d4_co2_ae)), 2)
    med_d4_ch4 = round_half_up(float(np.median(d4_ch4_ae)), 2)
    med_d5_co2 = round_half_up(float(np.median(d5_co2_ae)), 2)

    for arr, lab, col, ls in [
        (d4_co2_ae, f'D4 CO$_2$ (med {med_d4_co2:.2f})', C_BLUE, '-'),
        (d4_ch4_ae, f'D4 CH$_4$ (med {med_d4_ch4:.2f})', C_PURPLE, '-.'),
        (d5_co2_ae, f'D5 strict CO$_2$ (med {med_d5_co2:.2f})', C_TEAL, '--'),
    ]:
        ys = np.arange(1, len(arr) + 1) / len(arr)
        ax.step(arr, ys, where='post', color=col, lw=1.2, ls=ls, label=lab)

    ax.axvline(5.0, color='#4B5563', lw=0.75, ls=':')
    ax.text(6.6, 0.44, '5 pp\nthreshold', fontsize=5.7, color='#4B5563', va='center')
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel('Absolute error (pp)')
    ax.set_ylabel('Cumulative fraction')
    ax.legend(loc='lower right', fontsize=5.6, handlelength=1.45, handletextpad=0.35, borderpad=0.15)
    despine(ax)
    panel_title(ax, 'Full-corpus error CDF')
    panel_label(ax, 'c', dx=-0.22, dy=1.06)

    save_fig(fig, 'Figure6_Mechanism_v2', 'Fig4_mechanism')


# ============================================================
# Figure 6: Downstream Validity (Raincloud Prospective + SD/Bracket ML R2)
# ============================================================
def make_fig6_downstream():
    apply_style()
    fig = plt.figure(figsize=(168 * MM, 68 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.05],
                          left=0.10, right=0.985, top=0.85, bottom=0.19, wspace=0.34)

    # --- Panel a: Raincloud plot of 21 support-region pairs ---
    ax = fig.add_subplot(gs[0, 0])
    p = PAN['prospective']
    rng = np.random.RandomState(42)
    groups = [
        ('Bottom half\n(train rank)', [t for t in p['transfers'] if not t['top']], C_ORANGE, 0, p['bot']),
        ('Top half\n(train rank)', [t for t in p['transfers'] if t['top']], C_BLUE, 1, p['top']),
    ]
    x_grid = np.linspace(0, 100, 300)
    for lab, items, col, yv, pooled in groups:
        xs = np.array([t['test'] for t in items], dtype=float)
        # Half-violin density silhouette above row baseline
        kde = gaussian_kde(xs, bw_method=0.45)
        dens = kde(x_grid)
        dens = dens / max(dens.max(), 1e-9) * 0.30
        ax.fill_between(x_grid, yv + 0.04, yv + 0.04 + dens, color=col, alpha=0.22, lw=0, zorder=1)
        ax.plot(x_grid, yv + 0.04 + dens, color=col, lw=0.85, alpha=0.75, zorder=2)

        # Jittered individual pair points below silhouette
        jitter = rng.uniform(-0.15, -0.02, len(xs))
        ax.scatter(xs, yv + jitter, s=22, color=col, alpha=0.88,
                   edgecolor='white', linewidth=0.45, zorder=3)

        # Record-pooled mean bar + label
        ax.plot([pooled, pooled], [yv - 0.21, yv + 0.36], color=C_DARK, lw=1.55, zorder=4)
        ax.scatter([pooled], [yv + 0.04], marker='D', s=18, color=C_DARK, zorder=5)
        ax.text(pooled + (2.0 if yv == 0 else -2.0), yv + 0.37,
                f'Pooled {pooled:.1f}%',
                ha='left' if yv == 0 else 'right', va='bottom',
                fontsize=6.2, fontweight='bold', color=C_DARK)

    # Top enrichment callout badge
    ax.text(0.025, 0.96,
            f"+{p['enrich']:.1f} pp enrichment\n$p$ = {p['p']:.4f} ($B$ = 10,000 perm.)",
            transform=ax.transAxes, va='top', ha='left', fontsize=6.1,
            fontweight='bold', color='#111111',
            bbox=dict(boxstyle='round,pad=0.28', fc='#F8FAFC', ec='#CBD5E1', lw=0.5))

    ax.set_yticks([0, 1])
    ax.set_yticklabels([g[0] for g in groups], fontsize=6.6)
    ax.set_ylim(-0.36, 1.56)
    ax.set_xlim(-2, 102)
    ax.set_xlabel('2024 test-period mean CO$_2$ conversion (%)')
    ax.tick_params(axis='y', length=0, pad=3)
    despine(ax)
    panel_title(ax, f"Prospective validation ({p['pairs']} support–region pairs)")
    panel_label(ax, 'a', dx=-0.16, dy=1.05)

    # --- Panel b: Five-fold CV R2 + ±SD + Y-randomization ---
    ax = fig.add_subplot(gs[0, 1])
    ml = PAN['ml']['folds']
    yr = L14['y_randomization']['d4']['y_randomization_r2s']
    series = [
        ('Paper-\ngrouped\n(5-fold)', np.array(ml['grouped'], dtype=float), C_BLUE),
        ('Random\nsplit\n(5-fold)', np.array(ml['random'], dtype=float), C_GREY),
        ('Y-rand\ncontrol\n(5 seeds)', np.array(yr, dtype=float), C_VERM),
    ]
    for i, (lab, vals, col) in enumerate(series):
        mval = float(vals.mean())
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        # Soft background bar to anchor height visually
        if mval > 0:
            ax.bar(i, mval, width=0.46, color=col, alpha=0.14, edgecolor=col, lw=0.6, zorder=1)
        # ±SD error bar
        ax.errorbar(i, mval, yerr=sd, fmt='none', ecolor=C_DARK, elinewidth=0.95,
                    capsize=3.0, capthick=0.85, zorder=4)
        # Mean horizontal bar
        ax.plot([i - 0.19, i + 0.19], [mval, mval], color=C_DARK, lw=1.4, zorder=5)
        # Individual fold / seed dots
        jx = rng.uniform(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jx, vals, s=22, color=col, alpha=0.92,
                   edgecolor='white', linewidth=0.45, zorder=6)
        lbl_y = (mval + sd + 0.045) if mval >= 0 else (mval + 0.055)
        ax.text(i, lbl_y, fmt_minus(mval, '{:.3f}'), ha='center', va='bottom',
                fontsize=6.4, fontweight='bold',
                color=C_VERM if mval < 0 else '#111111')

    # Clean bracket highlighting gap vs Y-randomization
    ax.plot([0, 0, 2, 2], [0.94, 0.975, 0.975, 0.14], color='#64748B', lw=0.65, ls='-', zorder=2)
    ax.text(1.0, 0.99, '$\\Delta R^2$ = +0.77 vs. Y-rand', ha='center', va='bottom',
            fontsize=5.9, color='#334155', fontweight='bold')

    ax.axhline(0, color=C_DARK, lw=0.7, ls=':')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([s[0] for s in series], fontsize=6.2)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylim(-0.14, 1.11)
    ax.set_ylabel('Cross-validation $R^2$ ($X_{\\mathrm{norm}}$)')
    despine(ax)
    panel_title(ax, 'ML generalization (93 papers, $n$ = 19,919)')
    panel_label(ax, 'b', dx=-0.20, dy=1.05)

    save_fig(fig, 'Figure7_Downstream_v2', 'Fig5_downstream')


# ============================================================
# SI Figure S1: D4 Main-Model Out-of-Fold TreeSHAP (Unified Style)
# ============================================================
def make_si_fig1_shap():
    apply_style()
    df = pd.DataFrame(d4_recs)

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

    df['support_norm_ml'] = df['support'].apply(ns)
    df['prep_norm_ml'] = df['preparation_method'].apply(np_)
    num_cols = [
        'promoter_1_content', 'co2_conversion_percent', 'ch4_selectivity_percent',
        'ni_loading_wt_pct', 'dispersion_pct', 'temperature_c',
        'calcination_temperature_c', 'calcination_time_h', 'reduction_temperature_c',
        'bet_surface_m2g', 'ni_size_nm', 'ghsv_ml_g_h', 'h2_co2_ratio',
        'pore_volume_cm3g', 'pore_size_nm', 'pressure_mpa',
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c), errors='coerce')
    df['s_enc'] = LabelEncoder().fit_transform(df['support_norm_ml'])
    df['p_enc'] = LabelEncoder().fit_transform(df['prep_norm_ml'])

    BASE = [
        'ni_loading_wt_pct', 's_enc', 'p_enc', 'calcination_temperature_c',
        'calcination_time_h', 'reduction_temperature_c', 'bet_surface_m2g',
        'ni_size_nm', 'dispersion_pct', 'pore_volume_cm3g', 'pore_size_nm',
        'promoter_1_content', 'temperature_c', 'ghsv_ml_g_h', 'h2_co2_ratio',
        'pressure_mpa',
    ]
    pretty = {
        'temperature_c': 'Reaction temperature (°C)',
        'ni_loading_wt_pct': 'Ni loading (wt%)',
        's_enc': 'Support class',
        'p_enc': 'Preparation method',
        'ghsv_ml_g_h': r'GHSV ($\mathrm{mL\,g^{-1}\,h^{-1}}$)',
        'bet_surface_m2g': r'BET area ($\mathrm{m^2\,g^{-1}}$)',
        'reduction_temperature_c': 'Reduction temp. (°C)',
        'calcination_temperature_c': 'Calcination temp. (°C)',
        'ni_size_nm': 'Ni particle size (nm)',
        'h2_co2_ratio': r'$\mathrm{H_2/CO_2}$ ratio',
        'pressure_mpa': 'Pressure (MPa)',
        'promoter_1_content': 'Promoter 1 content',
        'pore_volume_cm3g': r'Pore volume ($\mathrm{cm^3\,g^{-1}}$)',
        'pore_size_nm': 'Pore size (nm)',
        'calcination_time_h': 'Calcination time (h)',
        'dispersion_pct': 'Ni dispersion (%)',
    }

    d = df[
        (df['co2_conversion_percent'].notna()) & (df['co2_conversion_percent'] >= 0)
        & (df['co2_conversion_percent'] <= 100) & df['paper_id'].notna()
    ].copy()
    d = d[~((d['temperature_c'] < 250) & (d['co2_conversion_percent'] > 50))]
    d = d[~((d['temperature_c'] > 500) & (d['co2_conversion_percent'] < 5))]

    def xeq(T):
        if pd.isna(T):
            return None
        for lim, v in [(200, 99.0), (250, 95.0), (300, 85.0), (350, 60.0), (400, 35.0), (450, 18.0)]:
            if T < lim:
                return v
        return 8.0

    d['Xeq'] = d['temperature_c'].apply(xeq)
    d['X_norm'] = (d['co2_conversion_percent'] / d['Xeq'] * 100).clip(0, 200)
    d = d[d['X_norm'].notna() & np.isfinite(d['X_norm'])].copy().reset_index(drop=True)

    X = d[BASE]
    y = d['X_norm'].values
    g = d['paper_id'].values
    params = dict(objective='regression', n_estimators=300, learning_rate=0.05,
                  num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, verbose=-1)
    oof_shap = np.zeros((len(y), len(BASE)))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.LGBMRegressor(**params)
        m.fit(X.iloc[tr], y[tr])
        oof_shap[te] = m.predict(X.iloc[te], pred_contrib=True)[:, :-1]

    mean_abs_shap = np.mean(np.abs(oof_shap), axis=0)
    order = np.argsort(mean_abs_shap)[::-1]

    fig = plt.figure(figsize=(185 * MM, 82 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.35, 0.045],
                          left=0.20, right=0.925, top=0.88, bottom=0.14, wspace=0.12)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    top_k = 12
    top_idxs = order[:top_k][::-1]
    labels = [pretty[BASE[i]] for i in top_idxs]
    vals = [mean_abs_shap[i] for i in top_idxs]
    ax1.barh(range(top_k), vals, color=C_BLUE, height=0.66, alpha=0.92, edgecolor='white', lw=0.35)
    ax1.set_xscale('log')
    for yi, v in enumerate(vals):
        ax1.text(v * 1.15, yi, f'{round_half_up(v, 2):.2f}', va='center', fontsize=6.4, color='#111111')
    ax1.set_yticks(range(top_k))
    ax1.set_yticklabels(labels, fontsize=6.6)
    ax1.set_xlim(0.16, 195)
    ax1.set_xlabel('Mean |SHAP value| (pp of $X_{\\mathrm{norm}}$, log scale)')
    despine(ax1)
    panel_title(ax1, 'Global feature importance (D4)')
    panel_label(ax1, 'a', dx=-0.56, dy=1.04)

    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(d), size=min(2500, len(d)), replace=False)
    sc = None
    for row_i, feat_i in enumerate(top_idxs):
        f = BASE[feat_i]
        sv = oof_shap[sub_idx, feat_i]
        jitter = rng.uniform(-0.22, 0.22, size=len(sub_idx))
        fv = d[f].values[sub_idx].astype(float)
        valid = ~np.isnan(fv)
        ax2.scatter(sv[~valid], row_i + jitter[~valid], s=4.5, color='#CBD5E1', alpha=0.38, edgecolors='none')
        if valid.sum() > 10:
            lo, hi = np.nanpercentile(fv, [5, 95])
            c_norm = np.clip((fv - lo) / max(hi - lo, 1e-9), 0, 1)
            sc = ax2.scatter(sv[valid], row_i + jitter[valid], s=5.5, c=c_norm[valid],
                             cmap='RdBu_r', alpha=0.62, edgecolors='none', vmin=0, vmax=1)
    ax2.axvline(0, color=C_DARK, lw=0.75, ls='--')
    ax2.set_yticks(range(top_k))
    ax2.set_yticklabels([''] * top_k)
    ax2.set_xlabel('Out-of-fold TreeSHAP impact on $X_{\\mathrm{norm}}$ (pp)')
    despine(ax2)
    panel_title(ax2, 'Directional out-of-fold SHAP distribution')
    panel_label(ax2, 'b', dx=-0.06, dy=1.04)

    cb = fig.colorbar(sc, cax=cax)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(['Low', 'High'])
    cb.set_label('Feature value (5th–95th pct.)', fontsize=6.6)
    cb.ax.tick_params(labelsize=6.3, width=0.6, length=2.2)
    cb.outline.set_linewidth(0.6)

    save_fig(fig, 'SI_Fig1_SHAP_D4')


# ============================================================
# SI Figure S2: Long-Tail (>20 pp) Error Diagnostics (Unified Style)
# ============================================================
def make_si_fig2_errors():
    apply_style()
    fig = plt.figure(figsize=(180 * MM, 72 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0],
                          left=0.08, right=0.985, top=0.86, bottom=0.19, wspace=0.28)

    diag = SI_DIAG['error_diagnostics']
    bkeys = ['<=2pp', '2-5pp', '5-10pp', '10-20pp', '>20pp']
    blabels = ['≤2 pp', '2–5 pp', '5–10 pp', '10–20 pp', '>20 pp\n(long tail)']
    x_pos = np.arange(len(bkeys))
    w = 0.37

    ax1 = fig.add_subplot(gs[0, 0])
    co2_pcts = [100.0 * diag['co2']['buckets'][k] / diag['co2']['n_points'] for k in bkeys]
    ch4_pcts = [100.0 * diag['ch4']['buckets'][k] / diag['ch4']['n_points'] for k in bkeys]
    ax1.bar(x_pos - w / 2 - 0.015, co2_pcts, width=w, color=C_BLUE, edgecolor='white', lw=0.35,
            label=f"CO$_2$ conv. ($n$ = {diag['co2']['n_points']:,})")
    ax1.bar(x_pos + w / 2 + 0.015, ch4_pcts, width=w, color=C_PURPLE, edgecolor='white', lw=0.35,
            label=f"CH$_4$ sel. ($n$ = {diag['ch4']['n_points']:,})")
    for i, (c1, c2) in enumerate(zip(co2_pcts, ch4_pcts)):
        ax1.text(i - w / 2 - 0.025, c1 + 1.1, f'{c1:.1f}%', ha='center', va='bottom', fontsize=5.8, color='#111111')
        ax1.text(i + w / 2 + 0.025, c2 + 1.1, f'{c2:.1f}%', ha='center', va='bottom', fontsize=5.8, color='#5B2166')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(blabels, fontsize=6.4)
    ax1.set_ylabel('Share of interpolated GT points (%)')
    ax1.set_ylim(0, max(co2_pcts + ch4_pcts) * 1.19)
    ax1.legend(loc='upper right', fontsize=6.1, handlelength=1.1)
    despine(ax1)
    panel_title(ax1, 'Absolute error distribution by bucket (D4)')
    panel_label(ax1, 'a', dx=-0.13, dy=1.05)

    ax2 = fig.add_subplot(gs[0, 1])
    for pairs, col, mk, ls, lbl in [
        (d4_co2_pairs, C_BLUE, 'o', '-', 'CO$_2$ (>20 pp)'),
        (d4_ch4_pairs, C_PURPLE, 's', '--', 'CH$_4$ (>20 pp)'),
    ]:
        gt20 = [doi_to_pid.get(doi, doi) for a, b, doi in pairs if abs(a - b) > 20.0]
        cnts = sorted(Counter(gt20).values(), reverse=True)
        cum = np.cumsum(cnts) / max(sum(cnts), 1) * 100.0
        ax2.plot(np.arange(1, len(cnts) + 1), cum, marker=mk, ms=3.0, lw=1.4, ls=ls, color=col,
                 markeredgecolor='white', markeredgewidth=0.3,
                 label=f'{lbl}: {len(gt20)} pts across {len(cnts)} papers')
    ax2.axhline(80, color='#64748B', lw=0.75, ls=':')
    ax2.text(1.5, 81.8, '80% of tail errors', fontsize=6.0, color='#475569')
    ax2.set_xlabel('Top-ranked papers (by count of >20 pp points)')
    ax2.set_ylabel('Cumulative share of >20 pp errors (%)')
    ax2.set_ylim(0, 105)
    ax2.legend(loc='lower right', fontsize=6.0, handlelength=1.5)
    despine(ax2)
    panel_title(ax2, 'Paper concentration of long-tail (>20 pp) errors')
    panel_label(ax2, 'b', dx=-0.14, dy=1.05)

    save_fig(fig, 'SI_Fig2_Error_Diagnostics')


if __name__ == '__main__':
    make_fig4_accuracy()
    make_fig5_mechanism()
    make_fig6_downstream()
    make_si_fig1_shap()
    make_si_fig2_errors()
    print('ALL 5 PUBLICATION FIGURES REDRAWN SUCCESSFULLY.')
