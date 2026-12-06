# -*- coding: utf-8 -*-
"""Generate upgraded Figure 6 (Mechanism & 99-page L2-B/L3 Ablation) and
Figure 7 (Downstream Validity + Y-Randomization Negative Control)
from verified _ablation_v2 JSON outputs (journal spec: 180/120 mm, Arial, 600 dpi).
"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'out')
MFIG = os.path.join(ROOT, 'manuscript', 'figures')
os.makedirs(OUT, exist_ok=True)

L23 = json.load(open(os.path.join(ROOT, '_ablation_v2', 'L2B_L3_99pages_results.json'), encoding='utf-8'))
L14 = json.load(open(os.path.join(ROOT, '_ablation_v2', 'L1_L4_d4_results.json'), encoding='utf-8'))
PAN = json.load(open(os.path.join(HERE, 'data', 'panels.json'), encoding='utf-8'))

# Compute D5 strict CO2 absolute errors directly for ECDF overlay (2s)
D5_CO2_AE = None
try:
    sys.path.insert(0, os.path.join(ROOT, '_ablation_full'))
    os.environ['ABLATION_FROZEN_MAP'] = os.path.join(ROOT, '_ablation_full', 'match', 'frozen_integrity_v6.json')
    import ablation_eval as ae
    d5_recs = json.load(open(os.path.join(ROOT, '_data_versions', 'D5_data.json'), encoding='utf-8'))
    fm = json.load(open(os.environ['ABLATION_FROZEN_MAP'], encoding='utf-8'))
    cmap = ae.frozen_lookup_map(fm)
    _, d5det = ae.eval_numeric_curves(d5_recs, cmap, ae.load_gt(), ae.load_mappings()['doi_to_pdf'], collect_details=True)
    pts = [abs(a - b) for cd in d5det['curves'].values()
           for a, b in cd.get('co2_conversion', {}).get('pairs', [])]
    if pts:
        D5_CO2_AE = np.sort(np.array(pts))
except Exception as _e:
    print('D5 ECDF skipped:', _e)

BLUE = '#3B6FB6'
ORANGE = '#E07B39'
PURPLE = '#7B5EA7'
GREY = '#8C8C8C'
RED = '#C0504D'
TEAL = '#2E8B8B'
MM = 1 / 25.4

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 7.5,
    'axes.linewidth': 0.6,
    'axes.labelsize': 7.4,
    'xtick.labelsize': 6.6,
    'ytick.labelsize': 6.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size': 2.2,
    'ytick.major.size': 2.2,
    'legend.fontsize': 6.0,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.dpi': 600,
})


def letter(ax, s, dx=-0.18, dy=1.08):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='bottom', ha='left')


def title(ax, s):
    ax.set_title(s, loc='left', fontsize=7.6, fontweight='bold', pad=4.0)


# ============================================================ Fig 6 (Mechanism: L2-B + L3 + ECDF)
def make_fig6():
    w, h = 180 * MM, 68 * MM
    fig = plt.figure(figsize=(w, h))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.0],
                          left=0.145, right=0.985, top=0.84, bottom=0.19,
                          wspace=0.42)

    arms = L23['arms']

    # --- Panel a: Forest plot of paired common-intersection delta MAE (99 pages, 74 papers)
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
        col = RED if sig_worse else (TEAL if d < -0.15 else GREY)
        ax.plot([lo, hi], [i, i], '-', color=col, lw=1.1, zorder=2)
        ax.plot(d, i, 'o', color=col, ms=3.4, zorder=3)
        if sig_worse:
            ax.text(hi + 0.08, i, f'+{d:.2f}*', va='center', fontsize=5.9,
                    color=RED, fontweight='bold')
        elif d > 0.15:
            ax.text(hi + 0.08, i, f'+{d:.2f}', va='center', fontsize=5.8, color='#555555')
        else:
            ax.text(hi + 0.08, i, f'{d:+.2f}', va='center', fontsize=5.8, color='#555555')

    ax.axvline(0, color='#333333', lw=0.7, ls=':')
    ax.set_yticks(yy)
    ax.set_yticklabels([lab for _, lab in forest_items], fontsize=6.0)
    ax.set_xlim(-0.75, 3.65)
    ax.set_xlabel('$\\Delta$CO$_2$ MAE vs full (pp, 95% CI)')
    ax.tick_params(axis='y', length=0, pad=3)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    title(ax, 'Legend & tracing (99 pages)')
    letter(ax, 'a', dx=-0.52)

    # --- Panel b: 2x2 Axis Calibration x VLM Anchor Interaction (MAE & Median AE)
    ax = fig.add_subplot(gs[0, 1])
    cells = [
        ('L2B_M5_full_system',        'Calib+\nAnchor'),
        ('L3_C01_no_calib_anchor_on', 'Anchor\nonly'),
        ('L3_C10_calib_on_no_anchor', 'Calib\nonly'),
        ('L3_C00_no_calib_no_anchor', 'Neither'),
    ]
    x = np.arange(len(cells))
    bw = 0.34
    maes = [arms[k]['co2']['mae'] for k, _ in cells]
    meds = [arms[k]['co2']['median_ae'] for k, _ in cells]
    acc5 = [arms[k]['co2']['acc_5pp_pct'] for k, _ in cells]

    b1 = ax.bar(x - bw / 2, maes, bw, color=BLUE, label='CO$_2$ MAE (pp)', zorder=3)
    b2 = ax.bar(x + bw / 2, meds, bw, color=ORANGE, label='Median AE (pp)', zorder=3)
    for rect, v in zip(b1, maes):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.25, f'{v:.1f}',
                ha='center', va='bottom', fontsize=5.6, color='#222222')
    for rect, v in zip(b2, meds):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.25, f'{v:.1f}',
                ha='center', va='bottom', fontsize=5.6, color='#7A3E12')

    # Annotate @5pp cleanly along top band (above legend, zero overlap)
    for xi, a5 in zip(x, acc5):
        ax.text(xi, 12.15, f'{a5:.0f}%', ha='center', va='center',
                fontsize=5.5, color='#333333',
                bbox=dict(boxstyle='round,pad=0.14', fc='#F3F4F6', ec='#D0D4DA', lw=0.4))
    ax.text(1.5, 13.45, 'Acc@5 pp', ha='center', va='center', fontsize=5.6,
            color='#555555', style='italic')

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in cells], fontsize=6.0)
    ax.set_ylim(0, 14.3)
    ax.set_ylabel('Absolute error (pp)')
    ax.legend(loc='upper left', fontsize=5.6, handlelength=1.0, handletextpad=0.35,
              borderpad=0.1, bbox_to_anchor=(-0.01, 0.78))
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    title(ax, 'Calibration $\\times$ anchor (2$\\times$2)')
    letter(ax, 'b', dx=-0.22)

    # --- Panel c: ECDF of D4 CO2, D4 CH4, and D5 Strict CO2
    ax = fig.add_subplot(gs[0, 2])
    for key, lab, col, ls in [('co2', 'D4 CO$_2$ (med 1.5)', BLUE, '-'),
                              ('ch4', 'D4 CH$_4$ (med 1.6)', PURPLE, '-')]:
        e = PAN['ecdf'][key]
        ax.step(e['x'], e['y'], where='post', color=col, lw=1.0, ls=ls, label=lab)
    if D5_CO2_AE is not None:
        ys = np.arange(1, len(D5_CO2_AE) + 1) / len(D5_CO2_AE)
        ax.step(D5_CO2_AE, ys, where='post', color=TEAL, lw=1.0, ls='--',
                label=f'D5 strict CO$_2$ (med {np.median(D5_CO2_AE):.2f})')
    else:
        # Fallback: compute directly from D5 metrics if details file absent
        pass
    ax.axvline(5.0, color='#666666', lw=0.65, ls=':')
    ax.text(6.5, 0.44, '5 pp\nthreshold', fontsize=5.6, color='#555555', va='center')
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel('Absolute error (pp)')
    ax.set_ylabel('Cumulative fraction')
    ax.legend(loc='lower right', fontsize=5.6, handlelength=1.2,
              handletextpad=0.35, borderpad=0.15)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    title(ax, 'Full-corpus error CDF')
    letter(ax, 'c', dx=-0.22)

    for ext in ('pdf', 'png'):
        p_out = os.path.join(OUT, f'Fig4_mechanism.{ext}')
        fig.savefig(p_out, dpi=600)
        shutil.copy2(p_out, os.path.join(MFIG, f'Figure6_Mechanism_v2.{ext}'))
    plt.close(fig)
    print('Updated Figure6_Mechanism_v2.pdf/.png')


# ============================================================ Fig 7 (Downstream + Y-rand)
def make_fig7():
    w, h = 132 * MM, 62 * MM
    fig = plt.figure(figsize=(w, h))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.15],
                          left=0.125, right=0.985, top=0.85, bottom=0.19,
                          wspace=0.40)

    ax = fig.add_subplot(gs[0, 0])
    p = PAN['prospective']
    rng = np.random.RandomState(7)
    groups = [('bottom half', [t for t in p['transfers'] if not t['top']], ORANGE, 0),
              ('top half', [t for t in p['transfers'] if t['top']], BLUE, 1)]
    for lab, items, col, yv in groups:
        xs = np.array([t['test'] for t in items])
        pooled = p['top'] if yv == 1 else p['bot']
        ax.scatter(xs, yv + rng.uniform(-0.09, 0.09, len(xs)),
                   s=14, color=col, alpha=0.78, edgecolor='white', linewidth=0.3, zorder=3)
        ax.plot([pooled] * 2, [yv - 0.18, yv + 0.18], color='#222222', lw=1.4, zorder=4)
        ax.text(pooled, yv + 0.24, f'{pooled:.1f}', ha='center', fontsize=6.4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['bottom half', 'top half'], fontsize=6.6)
    ax.set_ylim(-0.45, 1.45)
    ax.set_xlim(0, 100)
    ax.set_xlabel('2024 mean CO$_2$ conversion (%)')
    ax.tick_params(axis='y', length=0, pad=2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.text(0.02, 0.96, f"+{p['enrich']:.1f} pp, $p$ = {p['p']:.4f}",
            transform=ax.transAxes, va='top', fontsize=6.5, fontweight='bold')
    title(ax, f"{p['pairs']} support–region pairs")
    letter(ax, 'a', dx=-0.12)

    ax = fig.add_subplot(gs[0, 1])
    ml = PAN['ml']['folds']
    yr = L14['y_randomization']['d4']['y_randomization_r2s']
    series = [
        ('paper-\ngrouped', np.array(ml['grouped']), BLUE),
        ('random\nsplit', np.array(ml['random']), GREY),
        ('Y-rand\n(5 seeds)', np.array(yr), RED),
    ]
    for i, (lab, vals, col) in enumerate(series):
        ax.scatter(np.full(len(vals), i) + rng.uniform(-0.08, 0.08, len(vals)),
                   vals, s=14, color=col, alpha=0.82, edgecolor='white', linewidth=0.3, zorder=3)
        mval = vals.mean()
        ax.plot([i - 0.18, i + 0.18], [mval] * 2, color='#222222', lw=1.2, zorder=4)
        dy = 0.085 if i == 0 else (0.055 if mval >= 0 else 0.06)
        ax.text(i, mval + dy, f'{mval:.3f}', ha='center', fontsize=6.1,
                color=RED if mval < 0 else '#222222',
                fontweight='bold' if mval < 0 else 'normal')
    ax.axhline(0, color='#555555', lw=0.6, ls=':')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([s[0] for s in series], fontsize=6.2)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.14, 0.96)
    ax.set_ylabel('Five-fold $R^2$ (normalized conversion)')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    title(ax, f"{ml['papers']} papers, {ml['n']:,} records")
    letter(ax, 'b', dx=-0.22)

    for ext in ('pdf', 'png'):
        p_out = os.path.join(OUT, f'Fig5_downstream.{ext}')
        fig.savefig(p_out, dpi=600)
        shutil.copy2(p_out, os.path.join(MFIG, f'Figure7_Downstream_v2.{ext}'))
    plt.close(fig)
    print('Updated Figure7_Downstream_v2.pdf/.png')


if __name__ == '__main__':
    make_fig6()
    make_fig7()
