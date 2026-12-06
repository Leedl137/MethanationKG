# MethanationKG

**A Multimodal Text--Vision Pipeline with Prospective Validation for CO₂ Methanation Catalyst Literature Mining**

![Architecture](docs/figures/Figure1_Architecture_final.png)

## Overview

In heterogeneous catalysis literature, **99.7%** of temperature-resolved quantitative performance points exist only inside plotted multi-catalyst curves rather than text or tables. **MethanationKG** couples:
1. **Pipeline A (`methanation_kg.text`)**: schema-constrained bulk LLM extraction, 3-pass long-context backfill (Kimi K3), VLM bitmap-table transcription, and chemical/unit normalization.
2. **Pipeline B (`methanation_kg.vision`)**: figure-type gating, affine tick & OCR axis calibration (`calibration/`), **two-stage YOLOv8n legend & swatch detection + Eq. (2) core-ink sampling + 10-feature logistic structural verification** (`legend/`), per-row legend ink masking, and continuity-constrained curve tracing (`tracing/`).
3. **Closed-Loop Agent (`methanation_kg.agent`)**: Sabatier thermodynamic equilibrium checks, quality stratification (precision core vs. coverage layer), and a single-entry CLI (`methanation-agent`) supporting optional on-demand high-resolution re-reading (`--reread`, ≥350 dpi).

## Key Results (92-Paper Benchmark, 2,774 Frozen-Matched Ground-Truth Points)

| Release / Metric | Records | Cat. / Char. F1 | CO₂ MAE (Med / @5 pp) | CH₄ MAE (Med / @5 pp) | Grouped ML $R^2$ | 2024 Prospective Core |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D4 Reference (main)** | 43,830 | 0.876 / 0.795 | 6.37 (1.50 / 71.9%) | 8.53 (1.60 / 70.7%) | 0.752 (Y-rand −0.018) | **+35.2 pp** ($p=0.0001$) |
| **D5 Strict (precision)** | 42,258 | 0.887 / 0.801 | **5.76** (1.19 / 77.2%) | **6.50** (1.11 / 76.1%) | **0.762** (Y-rand −0.020) | +26.5 pp ($p=0.0169$) |
| **D4 Raw (unselected)** | 54,851 | 0.883 / 0.795 | 7.04 (1.55 / 70.0%) | 9.29 (1.72 / 68.3%) | 0.747 | +17.4 pp ($p=0.089$, n.s.) |

- **Same-set 224-panel legend detector ablation**: 5-fold paper-level OOF YOLOv8n reaches **91.4%** panel usability (169/185, mAP50 = 0.910), vs. **0/185** for zero-shot COCO YOLOv8n and open-vocabulary YOLO-World, and **17.8%** (33/185) for synthetic-only fine-tuning; the learned logistic verifier + production gate reduces negative-panel FPR to **5.1%** (2/39).
- **99-page controlled visual ablation**: replacing core-ink sampling (Eq. 2) with naive box medians degrades common-intersection CO₂ MAE by **+1.57 pp***; removing YOLO legend localisation degrades by **+0.65 pp***; removing per-row legend ink masking degrades by **+0.45 pp***; removing both tick calibration and VLM anchors degrades by **+2.27 pp***.
- **External chart baselines**: on an identical 23-paper subset (100 GT catalysts), MethanationKG achieves **2.6× higher CO₂ coverage** (71.5% vs. 27.1%) and **4.2× lower median error** (1.27 vs. 5.29 pp) than direct VLM curve reading; on 20 pre-cropped real panels, **DePlot** fails outright on 50% (10/20) and succeeds coherently on only 25% (5/20).

![Visual Ablation](docs/figures/Figure6_Mechanism_v2.png)

## Repository Structure

```text
MethanationKG/
├── methanation_kg/               # Clean installable Python package
│   ├── agent/                    # Single-entry CLI, contract validation, merge/verify/reread
│   ├── text/                     # Pipeline A: schema-constrained LLM text/table extractor
│   └── vision/                   # Pipeline B: legend-anchored curve digitizer
│       ├── extract_one.py        # Single-PDF vision runner
│       ├── page_digitizer.py     # Unified legend-aware page digitizer
│       ├── tracing_pipeline.py   # Colour-masked tracing, ink masking & guards
│       ├── vlm_digitizer.py      # VLM semantic map reader & fallback digitizer
│       ├── legend/               # Stage-1/2 YOLO detector, Eq. (2) swatches, logistic verifier
│       ├── calibration/          # Tick-lattice & OCR affine axis calibration, panel matching
│       └── tracing/              # Continuity & anchor-guided pixel-run curve tracers
├── models/                       # Trained YOLOv8n Stage-1 & Stage-2 weights + logistic verifier v3
├── data/                         # Released D4 & D5 datasets (.json.gz), schema, 92-paper DOIs, 224-panel boxes
├── evaluation/                   # Unified evaluator & L1-L5 ablation scripts + verified results/
├── docs/                         # Supporting Information PDF & publication figures
└── tests/                        # Offline smoke & unit tests (pytest)
```

## Quick Start

### 1. Install

```bash
git clone https://github.com/Leedl137/MethanationKG.git
cd MethanationKG
pip install -e .
```

### 2. Configure API Keys (for live PDF extraction)

Copy `.env.example` to `.env` and populate your own credentials:

```bash
export ARK_API_KEY="your_volcano_ark_key"
export ARK_ENDPOINT="your_endpoint_id"
export KIMI_API_KEY="your_kimi_key"   # optional long-context backfill
```

### 3. Run the Single-Entry Extraction Agent

```bash
# Single PDF with on-demand high-resolution re-reading on flagged pages
methanation-agent extract paper.pdf -o out_paper --dpi 300 --reread

# Batch directory of PDFs
methanation-agent extract --batch ./pdfs -o out_batch --dpi 300

# Offline contract dry-run (no API calls)
methanation-agent extract paper.pdf -o out_dry --dry-run
```

Outputs per paper: `records.jsonl`, `curves.csv`, `qa.json`, and `manifest.json`.

### 4. Load the Released Datasets

```python
import gzip, json

with gzip.open("data/D4_reference.json.gz", "rt", encoding="utf-8") as f:
    d4_records = json.load(f)
print(f"Loaded {len(d4_records):,} D4 records")
```

### 5. Run Offline Tests

```bash
pytest -q
```

## Supporting Information & Ablation Artefacts

- Complete Supporting Information (42-field schema, prompt contracts, D4 TreeSHAP attribution, long-tail >20 pp error diagnostics, Y-randomization seeds, and 92-paper DOI table): [`docs/Supporting_Information.pdf`](docs/Supporting_Information.pdf)
- All L1–L5 ablation outputs: [`evaluation/results/`](evaluation/results/)

## Citation

Please see [`CITATION.cff`](CITATION.cff) or cite:

> Li, D. (2026). *MethanationKG: A Multimodal Text--Vision Pipeline with Prospective Validation for CO₂ Methanation Catalyst Literature Mining*. GitHub: https://github.com/Leedl137/MethanationKG.

## License

Code is released under the **MIT License**. Released structured datasets (`data/`) are released under **CC-BY-4.0**. Copyrighted publisher PDFs are not redistributed; paper DOIs are listed in `data/corpus_92_papers.csv`.
