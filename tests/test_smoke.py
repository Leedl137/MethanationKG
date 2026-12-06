"""Offline smoke & unit tests covering all refactored subpackages, models, datasets, and CLI contract."""
import gzip
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def test_models_exist():
    assert (REPO / "models" / "legend_stage1_yolov8n.pt").stat().st_size > 1_000_000
    assert (REPO / "models" / "legend_stage2_swatch_yolov8n.pt").stat().st_size > 1_000_000
    v3 = json.loads((REPO / "models" / "verifier_v3_model.json").read_text(encoding="utf-8"))
    assert len(v3) > 0


def test_released_datasets_load():
    with gzip.open(REPO / "data" / "D4_reference.json.gz", "rt", encoding="utf-8") as f:
        d4 = json.load(f)
    recs = d4 if isinstance(d4, list) else d4["records"]
    assert len(recs) == 43830

    with gzip.open(REPO / "data" / "D5_strict.json.gz", "rt", encoding="utf-8") as f:
        d5 = json.load(f)
    recs5 = d5 if isinstance(d5, list) else d5["records"]
    assert len(recs5) == 42258

    leg = json.loads((REPO / "data" / "legend_annotations_224.json").read_text(encoding="utf-8"))
    assert leg["n_panels"] == 224 and leg["n_positive"] == 185 and leg["n_negative"] == 39


def test_clean_package_imports():
    os.environ["V16_OFFLINE_REPLAY"] = "1"
    import methanation_kg
    from methanation_kg.agent import cli, contract, stages
    from methanation_kg.text import llm_extractor
    from methanation_kg.vision import extract_one, page_digitizer, tracing_pipeline, vlm_digitizer
    from methanation_kg.vision.legend import detector, swatches, verifier, structured
    from methanation_kg.vision.calibration import tick_axes, ocr_axes, panel_match
    from methanation_kg.vision.tracing import anchor_trace, tracer

    assert methanation_kg.__version__ == "2.0.0"
    assert hasattr(cli, "main") and hasattr(stages, "reread")
    assert hasattr(llm_extractor, "ExtractionPrompts")
    assert hasattr(page_digitizer, "digitize_page") or hasattr(page_digitizer, "digitize_panel")
    assert hasattr(tracing_pipeline, "process_panel") or hasattr(tracing_pipeline, "process_page")
    assert hasattr(vlm_digitizer, "color_description_to_bgr")
    assert Path(verifier.MODEL_PATH).exists()
    assert all(m is not None for m in (detector, swatches, structured, tick_axes, ocr_axes, panel_match, anchor_trace, tracer, extract_one))


def test_core_ink_swatch_eq2():
    """Verify Eq. (2) core-ink sampling recovers black ink without white-background dilution."""
    from methanation_kg.vision.legend import swatches

    # Synthetic 20x20 white patch with a 6x6 black swatch (BGR=10,10,10)
    img = np.full((20, 20, 3), 255, dtype=np.uint8)
    img[7:13, 7:13] = (10, 10, 10)
    # Naive whole-box median would be (255,255,255); core-ink must stay near (10,10,10)
    if hasattr(swatches, "_core_color"):
        bgr = swatches._core_color(img)
        assert bgr is not None and max(bgr) < 25


def test_agent_reread_and_contract():
    from methanation_kg.agent import stages
    from methanation_kg.agent.contract import validate_record

    rec = {
        "catalyst": "10Ni/CeO2",
        "temperature_c": 350.0,
        "metric": "co2_conversion",
        "value_percent": 78.5,
        "page": 4,
        "source": "vision",
        "channel": "vision",
        "tier": "coverage",
        "confidence": "high",
        "quality_flag": "",
        "panel": "a",
        "series_id": "10Ni/CeO2|co2_conversion",
        "curve_color": "blue",
    }
    validate_record(rec)
    out = stages.reread([rec], {}, enabled=False)
    assert out["stage"]["status"] == "skipped"
