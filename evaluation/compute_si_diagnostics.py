from pathlib import Path
"""Compute Supporting Information diagnostics strictly from D4_data.json and L1-L5 outputs:
1. Exact reconciliation of record / performance point counts (34,910 vs 41,152).
2. Exact TreeSHAP (LightGBM pred_contrib=True) on the exact main 19,919-record, 16-feature D4 model
   (matching ablation_eval.eval_ml_baseline identically) + SI_Fig1_SHAP_D4.{pdf,png}.
3. Long-tail error (>20 pp) diagnostic breakdown on D4 CO2 and CH4 curves
   + SI_Fig2_Error_Diagnostics.{pdf,png}.
4. Clean 92-paper corpus table (paper_id, year, journal, DOI, train/test split, GT & D4 counts).
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_ablation_full"))
import ablation_eval as ae

OUT_DIR = os.path.join(ROOT, "_ablation_v2")
FIG_DIR = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_records(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d if isinstance(d, list) else d.get("records", d.get("data", []))


def main():
    d4_path = os.path.join(ROOT, "_data_versions", "D4_data.json")
    recs = load_records(d4_path)
    maps = ae.load_mappings()
    doi_to_pdf = maps["doi_to_pdf"]
    gt_by_doi = ae.load_gt()

    # 1. Exact count reconciliation
    cov_m = ae.coverage_metrics(recs, doi_to_pdf)
    has_any_perf = sum(
        1 for r in recs
        if any(r.get(k) is not None for k in (
            "co2_conversion_percent", "ch4_selectivity_percent",
            "ch4_yield_percent", "co_selectivity_percent", "co_yield_percent"
        ))
    )
    counts = {
        "total_records": len(recs),
        "co2_or_ch4_performance_records": cov_m["performance_records"],
        "any_performance_records_incl_yield_co": has_any_perf,
        "co2_raw_curve_points": cov_m["co2_raw_curve_points"],
        "ch4_raw_curve_points": cov_m["ch4_raw_curve_points"],
        "catalyst_groups": cov_m["catalyst_groups"],
    }
    print("Counts:", json.dumps(counts, indent=2))

    # 2. Exact main D4 GroupKFold LightGBM model + TreeSHAP
    df = pd.DataFrame(recs)

    def ns(x):
        if pd.isna(x):
            return "Other"
        xl = str(x).lower()
        for k, v in [("al2o3", "Al2O3"), ("alumina", "Al2O3"), ("sio2", "SiO2"),
                     ("silica", "SiO2"), ("ceo2", "CeO2"), ("ceria", "CeO2"),
                     ("zro2", "ZrO2"), ("zirconia", "ZrO2")]:
            if k in xl:
                return v
        return "Other"

    def np_(x):
        xl = str(x).lower()
        for k, v in [("hydrothermal", "hydrothermal"), ("co-precip", "co-precipitation"),
                     ("coprecip", "co-precipitation"), ("sol-gel", "sol-gel"),
                     ("impregn", "impregnation")]:
            if k in xl:
                return v
        return "other"

    df["support_norm_ml"] = df["support"].apply(ns)
    df["prep_norm_ml"] = df["preparation_method"].apply(np_)
    num_cols = [
        "promoter_1_content", "co2_conversion_percent", "ch4_selectivity_percent",
        "ni_loading_wt_pct", "dispersion_pct", "temperature_c",
        "calcination_temperature_c", "calcination_time_h", "reduction_temperature_c",
        "bet_surface_m2g", "ni_size_nm", "ghsv_ml_g_h", "h2_co2_ratio",
        "pore_volume_cm3g", "pore_size_nm", "pressure_mpa",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["s_enc"] = LabelEncoder().fit_transform(df["support_norm_ml"])
    df["p_enc"] = LabelEncoder().fit_transform(df["prep_norm_ml"])

    BASE = [
        "ni_loading_wt_pct", "s_enc", "p_enc", "calcination_temperature_c",
        "calcination_time_h", "reduction_temperature_c", "bet_surface_m2g",
        "ni_size_nm", "dispersion_pct", "pore_volume_cm3g", "pore_size_nm",
        "promoter_1_content", "temperature_c", "ghsv_ml_g_h", "h2_co2_ratio",
        "pressure_mpa",
    ]
    pretty = {
        "temperature_c": "Reaction temperature (°C)",
        "ni_loading_wt_pct": "Ni loading (wt%)",
        "s_enc": "Support class",
        "p_enc": "Preparation method",
        "ghsv_ml_g_h": r"GHSV ($\mathrm{mL\,g^{-1}\,h^{-1}}$)",
        "bet_surface_m2g": r"BET area ($\mathrm{m^2\,g^{-1}}$)",
        "reduction_temperature_c": "Reduction temp. (°C)",
        "calcination_temperature_c": "Calcination temp. (°C)",
        "ni_size_nm": "Ni particle size (nm)",
        "h2_co2_ratio": r"$\mathrm{H_2/CO_2}$ ratio",
        "pressure_mpa": "Pressure (MPa)",
        "promoter_1_content": "Promoter 1 content",
        "pore_volume_cm3g": r"Pore volume ($\mathrm{cm^3\,g^{-1}}$)",
        "pore_size_nm": "Pore size (nm)",
        "calcination_time_h": "Calcination time (h)",
        "dispersion_pct": "Ni dispersion (%)",
    }

    d = df[
        (df["co2_conversion_percent"].notna()) & (df["co2_conversion_percent"] >= 0)
        & (df["co2_conversion_percent"] <= 100) & df["paper_id"].notna()
    ].copy()
    d = d[~((d["temperature_c"] < 250) & (d["co2_conversion_percent"] > 50))]
    d = d[~((d["temperature_c"] > 500) & (d["co2_conversion_percent"] < 5))]

    def xeq(T):
        if pd.isna(T):
            return None
        for lim, v in [(200, 99.0), (250, 95.0), (300, 85.0), (350, 60.0), (400, 35.0), (450, 18.0)]:
            if T < lim:
                return v
        return 8.0

    d["Xeq"] = d["temperature_c"].apply(xeq)
    d["X_norm"] = (d["co2_conversion_percent"] / d["Xeq"] * 100).clip(0, 200)
    d = d[d["X_norm"].notna() & np.isfinite(d["X_norm"])].copy().reset_index(drop=True)

    X = d[BASE]
    y = d["X_norm"].values
    g = d["paper_id"].values
    params = dict(
        objective="regression", n_estimators=300, learning_rate=0.05,
        num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbose=-1,
    )
    preds = np.zeros(len(y))
    oof_shap = np.zeros((len(y), len(BASE)))
    fold_r2s = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = lgb.LGBMRegressor(**params)
        m.fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])
        preds[te] = p
        fold_r2s.append(float(r2_score(y[te], p)))
        contrib = m.predict(X.iloc[te], pred_contrib=True)
        oof_shap[te] = contrib[:, :-1]

    pooled_r2 = float(r2_score(y, preds))
    mean_abs_shap = np.mean(np.abs(oof_shap), axis=0)
    shap_order = np.argsort(mean_abs_shap)[::-1]
    shap_summary = []
    for idx in shap_order:
        f = BASE[idx]
        if f in ("s_enc", "p_enc"):
            avail = float(100.0 * (d["support_norm_ml"] != "Other").mean()) if f == "s_enc" else float(100.0 * (d["prep_norm_ml"] != "other").mean())
        else:
            avail = float(100.0 * d[f].notna().mean())
        shap_summary.append({
            "feature": f,
            "label": pretty[f],
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 3),
            "non_null_pct": round(avail, 1),
        })
    print(f"EXACT D4 ML: n={len(d)}, papers={d['paper_id'].nunique()}, pooled_r2={pooled_r2:.4f}, fold_r2s={[round(v,4) for v in fold_r2s]}")
    for s in shap_summary[:10]:
        print(f"  {s['feature']:28s}: mean|SHAP|={s['mean_abs_shap']:.2f} (avail {s['non_null_pct']}%)")

    # Plot SI_Fig1_SHAP_D4
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.8), gridspec_kw={"width_ratios": [1.05, 1.35], "wspace": 0.14})
    top_k = 12
    top_idxs = shap_order[:top_k][::-1]
    labels = [pretty[BASE[i]] for i in top_idxs]
    vals = [mean_abs_shap[i] for i in top_idxs]
    colors = ["#DD6B20" if BASE[i] in ("s_enc", "p_enc") else "#2B6CB0" for i in top_idxs]
    ax1.barh(range(top_k), vals, color=colors, height=0.68, alpha=0.9)
    ax1.set_xscale("log")
    for yi, v in enumerate(vals):
        ax1.text(v * 1.15, yi, f"{v:.2f}", va="center", fontsize=8)
    ax1.set_yticks(range(top_k))
    ax1.set_yticklabels(labels)
    ax1.set_xlabel(r"Mean |SHAP value| (pp of $X_{\mathrm{norm}}$, log scale)")
    ax1.set_title("(a) Global feature importance (D4)", fontweight="bold", loc="left", fontsize=9.5)
    ax1.set_xlim(0.15, 180)

    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(d), size=min(2500, len(d)), replace=False)
    sc = None
    for row_i, feat_i in enumerate(top_idxs):
        f = BASE[feat_i]
        sv = oof_shap[sub_idx, feat_i]
        jitter = rng.uniform(-0.22, 0.22, size=len(sub_idx))
        if f not in ("s_enc", "p_enc"):
            fv = d[f].values[sub_idx].astype(float)
            valid = ~np.isnan(fv)
            ax2.scatter(sv[~valid], row_i + jitter[~valid], s=4, color="#CBD5E0", alpha=0.35, edgecolors="none")
            if valid.sum() > 10:
                lo, hi = np.nanpercentile(fv, [5, 95])
                c_norm = np.clip((fv - lo) / max(hi - lo, 1e-9), 0, 1)
                sc = ax2.scatter(sv[valid], row_i + jitter[valid], s=5, c=c_norm[valid], cmap="coolwarm", alpha=0.55, edgecolors="none", vmin=0, vmax=1)
        else:
            ax2.scatter(sv, row_i + jitter, s=4, color="#DD6B20", alpha=0.35, edgecolors="none")
    ax2.axvline(0, color="#4A5568", lw=0.8, ls="--")
    ax2.set_yticks(range(top_k))
    ax2.set_yticklabels([""] * top_k)
    ax2.set_xlabel(r"Out-of-fold TreeSHAP impact on $X_{\mathrm{norm}}$ (pp)")
    ax2.set_title("(b) Directional out-of-fold SHAP distribution", fontweight="bold", loc="left", fontsize=9.5)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=ax2, fraction=0.035, pad=0.02)
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["Low", "High"])
        cbar.set_label("Feature value (5–95th pct.)", fontsize=8)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"SI_Fig1_SHAP_D4.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # 3. Long-tail error (>20 pp) diagnostics on D4
    with open(os.path.join(ROOT, "_ablation_full", "match", "frozen_integrity_v6.json"), encoding="utf-8") as f:
        fmap = ae.frozen_lookup_map(json.load(f))
    res_num, details = ae.eval_numeric_curves(recs, fmap, gt_by_doi, doi_to_pdf, collect_details=True)

    # Inspect details structure
    print("details keys:", list(details.keys()))
    pdf_to_pid = {v: k for k, v in maps["pid_to_pdf"].items()}
    doi_to_pid = {doi: pdf_to_pid.get(pdf, doi) for doi, pdf in doi_to_pdf.items()}

    # Build source lookup per (pdf, catalyst_name)
    src_by_cat = defaultdict(Counter)
    page_by_cat = defaultdict(set)
    for r in recs:
        pdf = r.get("pdf") or ""
        cn = r.get("catalyst_name") or ""
        src_by_cat[(pdf, cn)][str(r.get("source") or "unknown")] += 1
        if r.get("page_num") is not None:
            page_by_cat[(pdf, cn)].add(r.get("page_num"))

    diag = {}
    curve_map = {"co2": "co2_conversion", "ch4": "ch4_selectivity"}
    per_metric_pts = {}
    curves_dict = details.get("curves", {})
    for short, field in curve_map.items():
        pts = []
        for doi, fdict in curves_dict.items():
            if not isinstance(fdict, dict) or field not in fdict:
                continue
            vals = fdict[field].get("pairs", [])
            for item in vals:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    gt_v, pr_v = float(item[0]), float(item[1])
                    err = abs(pr_v - gt_v)
                    pts.append({"doi": doi, "pid": str(doi_to_pid.get(doi, doi)), "gt": gt_v, "pred": pr_v, "err": err})
        per_metric_pts[short] = pts
        errs = np.array([p["err"] for p in pts], dtype=float)
        buckets = {
            "<=2pp": int(np.sum(errs <= 2.0)),
            "2-5pp": int(np.sum((errs > 2.0) & (errs <= 5.0))),
            "5-10pp": int(np.sum((errs > 5.0) & (errs <= 10.0))),
            "10-20pp": int(np.sum((errs > 10.0) & (errs <= 20.0))),
            ">20pp": int(np.sum(errs > 20.0)),
        }
        gt20 = [p for p in pts if p["err"] > 20.0]
        paper_err_counts = Counter(p["pid"] for p in gt20)
        sign_pos = sum(1 for p in gt20 if (p["pred"] - p["gt"]) > 0)
        sign_neg = len(gt20) - sign_pos
        mae_all = float(np.mean(errs))
        mae_no_tail = float(np.mean(errs[errs <= 20.0])) if np.any(errs <= 20.0) else 0.0
        tail_share = float(100.0 * np.sum(errs[errs > 20.0]) / max(np.sum(errs), 1e-9))

        # Check top-10 papers share of >20pp errors
        top10_sum = sum(c for _, c in paper_err_counts.most_common(10))
        top10_share = round(100.0 * top10_sum / max(len(gt20), 1), 1)

        diag[short] = {
            "n_points": len(pts),
            "mae_all": round(mae_all, 3),
            "mae_trimmed_le20": round(mae_no_tail, 3),
            "median_ae": round(float(np.median(errs)), 3),
            "p90_ae": round(float(np.percentile(errs, 90)), 3),
            "p95_ae": round(float(np.percentile(errs, 95)), 3),
            "buckets": buckets,
            "n_gt20": len(gt20),
            "pct_gt20": round(100.0 * len(gt20) / max(len(pts), 1), 2),
            "tail_share_of_total_ae_pct": round(tail_share, 1),
            "gt20_overestimate": sign_pos,
            "gt20_underestimate": sign_neg,
            "gt20_unique_papers": len(paper_err_counts),
            "gt20_top10_share_pct": top10_share,
            "gt20_top10_papers": paper_err_counts.most_common(10),
        }
        print(f"Diag {short.upper()}: n={len(pts)}, MAE={mae_all:.2f}, MAE(<=20)={mae_no_tail:.2f}, >20pp={len(gt20)} ({diag[short]['pct_gt20']}%), share of total AE={tail_share:.1f}%, unique papers={len(paper_err_counts)}, top10 share={top10_share}%")

    # Plot SI_Fig2_Error_Diagnostics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    bkeys = ["<=2pp", "2-5pp", "5-10pp", "10-20pp", ">20pp"]
    blabels = ["≤2 pp", "2–5 pp", "5–10 pp", "10–20 pp", ">20 pp\n(long tail)"]
    x_pos = np.arange(len(bkeys))
    w = 0.36
    co2_pcts = [100.0 * diag["co2"]["buckets"][k] / max(diag["co2"]["n_points"], 1) for k in bkeys]
    ch4_pcts = [100.0 * diag["ch4"]["buckets"][k] / max(diag["ch4"]["n_points"], 1) for k in bkeys]
    ax1.bar(x_pos - w/2, co2_pcts, width=w, color="#2B6CB0", label=f"CO$_2$ conv. ($n={diag['co2']['n_points']}$)")
    ax1.bar(x_pos + w/2, ch4_pcts, width=w, color="#805AD5", label=f"CH$_4$ sel. ($n={diag['ch4']['n_points']}$)")
    for i, (c1, c2) in enumerate(zip(co2_pcts, ch4_pcts)):
        ax1.text(i - w/2, c1 + 1.0, f"{c1:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax1.text(i + w/2, c2 + 1.0, f"{c2:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(blabels)
    ax1.set_ylabel("Share of interpolated GT points (%)")
    ax1.set_ylim(0, max(co2_pcts + ch4_pcts) * 1.18)
    ax1.set_title("(a) Absolute error distribution by bucket (D4)", fontweight="bold", loc="left")
    ax1.legend(frameon=False, fontsize=8)

    for metric, col, lbl in [("co2", "#2B6CB0", "CO$_2$ (>20 pp)"), ("ch4", "#805AD5", "CH$_4$ (>20 pp)")]:
        pts = [p for p in per_metric_pts[metric] if p["err"] > 20.0]
        cnts = sorted(Counter(p["pid"] for p in pts).values(), reverse=True)
        cum = np.cumsum(cnts) / max(sum(cnts), 1) * 100.0
        ax2.plot(np.arange(1, len(cnts) + 1), cum, marker="o", ms=3.5, lw=1.8, color=col,
                 label=f"{lbl}: {len(pts)} pts across {len(cnts)} papers")
    ax2.axhline(80, color="#718096", lw=0.8, ls="--")
    ax2.text(1.5, 81.5, "80% of tail errors", fontsize=8, color="#4A5568")
    ax2.set_xlabel("Top-ranked papers (by count of >20 pp points)")
    ax2.set_ylabel("Cumulative share of >20 pp errors (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) Concentration of long-tail (>20 pp) errors", fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"SI_Fig2_Error_Diagnostics.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # 4. 92-paper corpus table
    with open(os.path.join(ROOT, "ACCURATE_PDF_PAPER_MAPPING.json"), encoding="utf-8") as f:
        pmap = json.load(f)
    d4_by_pid = Counter(str(r.get("paper_id") or "") for r in recs)
    corpus_rows = []
    for pid_str, info in sorted(pmap.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 9999):
        pdf_fn = info.get("pdf_file", "")
        doi = (info.get("doi") or "").replace("https://doi.org/", "").replace("http://dx.doi.org/", "").strip()
        m_yr = re.search(r"\((\d{4})\)|\b(199\d|20[0-2]\d)\b", pdf_fn)
        yr = int(m_yr.group(1) or m_yr.group(2)) if m_yr else maps["pid_year"].get(int(pid_str) if str(pid_str).isdigit() else pid_str)
        j = re.sub(r"^\d+\.\s*", "", pdf_fn)
        j = re.sub(r"\.pdf$", "", j, flags=re.I)
        j = re.split(r"\s+\d+\s*\(\d{4}\)|\s*\(\d{4}\)", j)[0].strip()
        corpus_rows.append({
            "paper_id": int(pid_str) if str(pid_str).isdigit() else pid_str,
            "year": yr,
            "split": "2024 Test" if yr == 2024 else ("Pre-2024 Train" if yr and yr < 2024 else "Unassigned"),
            "journal": j[:45],
            "doi": doi,
            "gt_records": int(info.get("gt_records", 0)),
            "d4_records": int(d4_by_pid.get(str(pid_str), 0)),
        })

    out = {
        "counts": counts,
        "shap": {
            "n_records": len(d),
            "n_papers": int(d["paper_id"].nunique()),
            "pooled_r2": round(pooled_r2, 4),
            "fold_r2s": [round(v, 4) for v in fold_r2s],
            "features": shap_summary,
        },
        "error_diagnostics": diag,
        "corpus_92": corpus_rows,
    }
    out_path = os.path.join(OUT_DIR, "SI_diagnostics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_path} successfully.")


if __name__ == "__main__":
    main()
