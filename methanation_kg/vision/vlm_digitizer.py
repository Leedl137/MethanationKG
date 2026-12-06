"""
Curve Digitizer V6 - VLM-guided semantic extraction with cross-validation

3-Phase pipeline:
  Phase 1: VLM Semantic Map - rich chart analysis (axis ticks, color descriptions,
           marker shapes, approximate data values, CH4 sel vs yield distinction)
  Phase 2: CV Extraction with VLM-guided color seeding + marker shape detection
  Phase 3: Cross-validation of VLM approximate values vs CV precise values,
           domain constraint checking, data type correction

Key improvements over V5:
  - VLM provides rich semantic info (not just color + catalyst name)
  - VLM color descriptions seed K-Means (avoids CH4/CO color confusion)
  - Marker shape detection separates curves with similar colors
  - Finer binning (10C vs 25C)
  - Cross-validation catches CH4 sel vs yield misidentification
  - Domain constraints enforce chemical knowledge

Usage: PYTHONIOENCODING=utf-8 python CURVE_DIGITIZER_V6.py <pdf_path> <page_num>
"""
import json, base64, os, sys, re, math, time, hashlib
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pdf2image import convert_from_path
from openai import OpenAI
from io import BytesIO

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# API Configuration (same as V5)
# ============================================================
API_KEY = os.environ.get("ARK_API_KEY", "")
ENDPOINT = os.environ.get("ARK_ENDPOINT", "")
BASE_URL = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")
DPI = 300

client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if (API_KEY and not os.environ.get('V16_OFFLINE_REPLAY')) else None


# ============================================================
# Phase 1: VLM Semantic Map
# ============================================================

VLM_SEMANTIC_PROMPT = """You are an expert at reading scientific charts from CO2 methanation papers.
Analyze this figure carefully and provide a detailed JSON response.

FIRST: Is this a performance chart showing catalytic performance data
(CO2 conversion, CH4 selectivity, CH4 yield, CO selectivity, CO yield vs temperature)?

If NOT a performance chart (e.g., XRD patterns, XPS spectra, TEM images, Raman spectra,
TGA/TPR/TPD profiles, BET plots, Arrhenius plots), return:
{"is_perf": false, "type": "description of what the figure shows"}

If YES it IS a performance chart, provide ALL of the following in detail:

1. CHART STRUCTURE:
   - Number of subpanels and their arrangement (rows x cols)
   - For each subpanel: the panel label (a, b, c, ...), X-axis label and range (min, max, unit),
     Y-axis label and range (min, max, unit), and tick values you can read

2. LEGEND / CURVE INFORMATION for EACH curve in EACH subpanel:
   - Catalyst name (as written in the legend, e.g., "Ni/Al2O3", "10Ni-CeO2")
   - Detailed color description (e.g., "dark navy blue", "bright red", "light green",
     "dark gray", NOT just "blue" or "red" — describe the shade and intensity)
   - Marker shape: one of "filled_circle", "open_circle", "filled_square", "open_square",
     "filled_triangle_up", "open_triangle_up", "filled_triangle_down", "open_triangle_down",
     "filled_diamond", "open_diamond", "star", "cross", "plus", "line_only", "line_with_markers"
   - Data type: EXACTLY one of:
     * "CO2_conversion" — CO2 conversion (X_CO2)
     * "CH4_selectivity" — CH4 selectivity (S_CH4) — this is the SELECTIVITY, not yield
     * "CH4_yield" — CH4 yield (Y_CH4) — this is the YIELD, not selectivity
     * "CO_selectivity" — CO selectivity (S_CO)
     * "CO_yield" — CO yield (Y_CO)
   CRITICAL DISTINCTION:
   - CH4 selectivity is typically 50-100% for good CO2 methanation catalysts (Ni-based)
   - CH4 yield is typically lower than selectivity and follows a similar S-curve shape as conversion
   - CO selectivity is typically low (<30%) for good methanation catalysts
   - If the Y-axis says "Selectivity" or "S(%)" and the curve is >50%, it is CH4_selectivity
   - If the Y-axis says "Yield" or "Y(%)", it is CH4_yield
   - CO selectivity/yield curves are usually the LOWEST curves on the chart

3. APPROXIMATE DATA VALUES: For EACH curve, read the approximate Y values at 3-5
   specific temperature points visible on the X-axis. YOU MUST report the exact
   temperature numbers shown on the X-axis ticks — do NOT use placeholder values.
   For example, if the X-axis has ticks at 200, 250, 300, 350, 400, report:
   [{"temp_c": 200, "value_percent": 5}, {"temp_c": 300, "value_percent": 35}, ...]
   Read these as carefully as possible — they will be used to validate computer vision results.

Return JSON in this EXACT format (no markdown, no backticks, just raw JSON):
{
  "is_perf": true,
  "title": "figure title if visible",
  "layout": {"rows": 1, "cols": 2},
  "subpanels": [
    {
      "label": "a",
      "x_axis": {"label": "Temperature", "unit": "C", "min": 200, "max": 500,
                  "ticks": [200, 250, 300, 350, 400, 450, 500]},
      "y_axis": {"label": "CO2 Conversion", "unit": "%", "min": 0, "max": 100,
                  "ticks": [0, 20, 40, 60, 80, 100]},
      "curves": [
        {
          "catalyst": "Ni/Al2O3",
          "color_description": "dark navy blue",
          "color_category": "blue",
          "marker_shape": "filled_circle",
          "data_type": "CO2_conversion",
          "approx_values": [
            {"temp_c": 200, "value_percent": 5},
            {"temp_c": 300, "value_percent": 35},
            {"temp_c": 400, "value_percent": 75},
            {"temp_c": 500, "value_percent": 90}
          ]
        }
      ]
    }
  ]
}

IMPORTANT RULES:
- Report EXACT numbers from the axis ticks as shown on the chart
- Use subpanel labels a, b, c, ... in order (left-to-right, top-to-bottom)
- Be very precise about CH4_selectivity vs CH4_yield vs CO_selectivity
- Read approximate values as carefully as possible from the chart
- Return ONLY the JSON, no markdown formatting, no backticks"""


_VLM_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              '_vlm_cache')
_VLM_PROMPT_VER = hashlib.sha1(
    VLM_SEMANTIC_PROMPT.encode('utf-8')).hexdigest()[:12]


def _vlm_cache_path(image_b64):
    h = hashlib.sha256(
        (_VLM_PROMPT_VER + str(ENDPOINT) + image_b64).encode('utf-8')
    ).hexdigest()
    return os.path.join(_VLM_CACHE_DIR, h + '.json')


def vlm_semantic_map(image_b64):
    """Phase 1: Use VLM to create a rich semantic map of the chart."""
    if os.environ.get('VLM_REFRESH') != '1':
        cp = _vlm_cache_path(image_b64)
        if os.path.exists(cp):
            try:
                return json.load(open(cp, encoding='utf-8'))
            except Exception:
                pass
    if os.environ.get('VLM_CACHE_ONLY') == '1':
        raise FileNotFoundError(f'VLM cache missing: {_vlm_cache_path(image_b64)}')
    print("\n" + "=" * 60)
    print("PHASE 1: VLM Semantic Map")
    print("=" * 60)
    print("  [VLM] Sending image for semantic analysis...")

    text = None
    last_err = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=ENDPOINT,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VLM_SEMANTIC_PROMPT},
                        {"type": "image_url",
                         "image_url": {"url":
                                       f"data:image/jpeg;base64,{image_b64}"}}
                    ]
                }],
                temperature=0.05,
                max_tokens=16384
            )
            text = response.choices[0].message.content
            break
        except Exception as exc:      # transient API/timeout errors
            last_err = exc
            print(f"  [VLM] attempt {attempt + 1} failed: "
                  f"{type(exc).__name__}: {exc}")
            time.sleep(2 + 3 * attempt)
    if text is None:
        print(f"  [VLM] giving up after 3 attempts: {last_err}")
        return None
    print(f"  [VLM] Raw response length: {len(text)} chars")

    # Parse JSON from response with multiple strategies
    result = _parse_vlm_json(text)
    if result:
        try:
            os.makedirs(_VLM_CACHE_DIR, exist_ok=True)
            json.dump(result, open(_vlm_cache_path(image_b64), 'w',
                                   encoding='utf-8'), ensure_ascii=False)
        except Exception:
            pass
        _print_vlm_summary(result)
    else:
        print("  [VLM] WARNING: Failed to parse VLM response as JSON")
        print(f"  [VLM] First 500 chars: {text[:500]}")
    return result


def _parse_vlm_json(text):
    """Try multiple strategies to extract JSON from VLM response."""
    # Strategy 1: Direct parse
    try:
        r = json.loads(text)
        if isinstance(r, list):
            cand = [v for v in r if isinstance(v, dict) and v.get('is_perf')]
            r = cand[0] if cand else (r[0] if len(r) == 1
                                      and isinstance(r[0], dict) else None)
        if isinstance(r, dict) and 'is_perf' in r:
            return r
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract from ```json ... ``` blocks
    if "```json" in text:
        try:
            r = json.loads(text.split("```json")[1].split("```")[0].strip())
            if isinstance(r, dict):
                return r
        except (json.JSONDecodeError, IndexError):
            pass

    # Strategy 3: Extract from ``` ... ``` blocks
    if "```" in text and text.count("```") >= 2:
        try:
            r = json.loads(text.split("```")[1].split("```")[0].strip())
            if isinstance(r, dict):
                return r
        except (json.JSONDecodeError, IndexError):
            pass

    # Strategy 4: Find first { ... last }
    start, end = text.find('{'), text.rfind('}') + 1
    if start != -1 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

    # Strategy 5: Recover truncated JSON by closing open brackets
    if start != -1:
        truncated = text[start:]
        # Try progressively closing trailing brackets
        for suffix in ['}]}]}', '}]}', '}]', '}', '}]}]}]', ']}]}',
                       '"}]}]}', '"}]}', '"}]', '"}',
                       '0}]}]}', '0}]}', '0}]', '0}']:
            try:
                r = json.loads(truncated + suffix)
                if isinstance(r, dict) and 'is_perf' in r:
                    return r
            except json.JSONDecodeError:
                continue

        # Strategy 6: Find last complete subpanel object and truncate there
        # Look backwards for the last complete "},\n    {" pattern (complete subpanel boundary)
        for marker in ['"label":', '"curves_approx":', '"curves":']:
            pos = truncated.rfind(marker)
            if pos > 200:
                # Walk back to find the start of this subpanel's {
                bracket_pos = truncated.rfind('{', 0, pos)
                if bracket_pos > 100:
                    # Take everything before this incomplete subpanel
                    fragment = truncated[:bracket_pos].rstrip().rstrip(',')
                    # Close the subpanels array and root object
                    for close_suffix in [']}', ']}', ']}]}']:
                        try:
                            r = json.loads(fragment + close_suffix)
                            if isinstance(r, dict) and 'is_perf' in r:
                                print(f"  [VLM] Recovered truncated JSON at {marker}")
                                return r
                        except json.JSONDecodeError:
                            continue

        # Strategy 7: Aggressive — just get what we can from partial data
        # Extract is_perf and any subpanels we can find
        if '"is_perf": true' in truncated:
            partial = {'is_perf': True, 'subpanels': []}
            # Try to extract axis info
            import re as _re
            for sp_match in _re.finditer(r'"label"\s*:\s*"([a-z])"', truncated):
                sp_label = sp_match.group(1)
                # Find x_axis and y_axis near this label
                sp_start = sp_match.start()
                sp_text = truncated[sp_start:sp_start+500]
                x_min = _re.search(r'"min"\s*:\s*(\d+)', sp_text)
                x_max = _re.search(r'"max"\s*:\s*(\d+)', sp_text)
                if x_min and x_max:
                    partial['subpanels'].append({
                        'label': sp_label,
                        'x_axis': {'min': int(x_min.group(1)), 'max': int(x_max.group(1))},
                        'y_axis': {'min': 0, 'max': 100},
                        'curves': [], 'curves_approx': []
                    })
            if partial['subpanels']:
                print(f"  [VLM] Partial recovery: {len(partial['subpanels'])} subpanels")
                return partial

    return None


def _print_vlm_summary(result):
    """Print a summary of VLM analysis."""
    if not result.get('is_perf', False):
        print(f"  [VLM] Not a performance chart: {result.get('type', 'unknown')}")
        return

    layout = result.get('layout', {'rows': 1, 'cols': 1})
    print(f"  [VLM] Layout: {layout.get('rows',1)}x{layout.get('cols',1)}")

    for sp in result.get('subpanels', []):
        label = sp.get('label', '?')
        x = sp.get('x_axis', {})
        y = sp.get('y_axis', {})
        print(f"  [VLM] Panel ({label}):")
        print(f"          X: {x.get('label','?')} [{x.get('min','?')}-{x.get('max','?')}] {x.get('unit','')}")
        print(f"          Y: {y.get('label','?')} [{y.get('min','?')}-{y.get('max','?')}] {y.get('unit','')}")
        if x.get('ticks'):
            print(f"          X ticks: {x['ticks']}")
        if y.get('ticks'):
            print(f"          Y ticks: {y['ticks']}")
        for curve in sp.get('curves', []):
            cat = curve.get('catalyst', '?')
            color = curve.get('color_description', '?')
            marker = curve.get('marker_shape', '?')
            dtype = curve.get('data_type', '?')
            approx = curve.get('approx_values', [])
            vals_str = ", ".join(
                f"{v.get('temp_c','?')}C:{v.get('value_percent','?')}%"
                for v in approx[:5]
            )
            print(f"          {cat} | {color} | {marker} | {dtype}")
            if vals_str:
                print(f"            approx: {vals_str}")


# ============================================================
# Color Description → BGR Mapping
# ============================================================

# Expanded color map with richer descriptions (BGR format)
COLOR_MAP_BGR = {
    # Base colors
    'red':            np.array([0, 0, 220]),
    'dark_red':       np.array([0, 0, 160]),
    'bright_red':     np.array([0, 30, 255]),
    'pink':           np.array([180, 100, 255]),
    'orange':         np.array([0, 140, 255]),
    'dark_orange':    np.array([0, 100, 200]),
    'yellow':         np.array([0, 240, 255]),
    'green':          np.array([0, 200, 0]),
    'dark_green':     np.array([0, 130, 0]),
    'light_green':    np.array([100, 230, 100]),
    'cyan':           np.array([255, 220, 0]),
    'blue':           np.array([220, 50, 0]),
    'dark_blue':      np.array([180, 20, 0]),
    'navy':           np.array([140, 10, 10]),
    'navy_blue':      np.array([150, 20, 10]),
    'light_blue':     np.array([255, 180, 80]),
    'purple':         np.array([210, 30, 140]),
    'violet':         np.array([220, 50, 150]),
    'magenta':        np.array([200, 0, 200]),
    'brown':          np.array([0, 70, 140]),
    'gray':           np.array([140, 140, 140]),
    'dark_gray':      np.array([80, 80, 80]),
    'black':          np.array([10, 10, 10]),
    # Desaturated / grayish variants (common in papers)
    'gray_blue':      np.array([160, 130, 110]),
    'gray_green':     np.array([140, 160, 100]),
    'gray_red':       np.array([120, 100, 170]),
    'olive':          np.array([0, 130, 130]),
    'teal':           np.array([160, 160, 0]),
}


def color_description_to_bgr(color_desc, color_category=None):
    """
    Convert a VLM color description to approximate BGR values.
    E.g., "dark navy blue" → navy BGR, "bright red" → red BGR.
    """
    desc = color_desc.lower().strip()

    # Direct match on category first
    if color_category:
        cat = color_category.lower().strip()
        # Check for dark/light prefix in description
        prefix = ""
        if "dark" in desc or "deep" in desc:
            prefix = "dark_"
        elif "light" in desc or "pale" in desc:
            prefix = "light_"

        # Try prefixed version
        prefixed = prefix + cat
        if prefixed in COLOR_MAP_BGR:
            return COLOR_MAP_BGR[prefixed]
        if cat in COLOR_MAP_BGR:
            return COLOR_MAP_BGR[cat]

    # Keyword matching for descriptive colors
    keywords = {
        'navy': 'navy', 'navy_blue': 'navy_blue',
        'dark blue': 'dark_blue', 'deep blue': 'dark_blue',
        'light blue': 'light_blue', 'sky blue': 'light_blue',
        'dark red': 'dark_red', 'deep red': 'dark_red',
        'bright red': 'bright_red',
        'dark green': 'dark_green', 'deep green': 'dark_green',
        'light green': 'light_green', 'pale green': 'light_green',
        'dark orange': 'dark_orange', 'deep orange': 'dark_orange',
        'dark gray': 'dark_gray', 'dark grey': 'dark_gray',
        'olive': 'olive', 'teal': 'teal',
    }

    for kw, color_name in keywords.items():
        if kw in desc:
            return COLOR_MAP_BGR[color_name]

    # Single-word fallback
    simple_colors = ['red', 'blue', 'green', 'orange', 'purple', 'pink',
                     'cyan', 'brown', 'yellow', 'gray', 'grey', 'black',
                     'violet', 'magenta']
    for sc in simple_colors:
        if sc in desc:
            if sc == 'grey':
                sc = 'gray'
            return COLOR_MAP_BGR.get(sc, COLOR_MAP_BGR['gray'])

    # Default
    return COLOR_MAP_BGR['gray']


def bgr_distance(bgr1, bgr2):
    """Euclidean distance in BGR space."""
    return np.sqrt(np.sum((bgr1.astype(float) - bgr2.astype(float)) ** 2))


def lab_distance(lab1, lab2):
    """Euclidean distance in LAB space."""
    return np.sqrt(np.sum((lab1.astype(float) - lab2.astype(float)) ** 2))


# ============================================================
# Image Processing (shared utilities)
# ============================================================

def load_image(image_b64):
    """Decode base64 JPEG to OpenCV BGR image."""
    img_bytes = base64.b64decode(image_b64)
    nparr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def detect_plot_frame(img):
    """Detect the outer plot frame using edge detection + contour analysis."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    edges = cv2.Canny(gray, 40, 120)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0
    for cnt in contours:
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        area = cv2.contourArea(approx)
        if 0.08 * w * h < area < 0.95 * w * h and len(approx) == 4 and area > best_area:
            best_area = area
            best = approx
    if best is not None:
        x, y, rw, rh = cv2.boundingRect(best)
        return (x + 5, y + 5, x + rw - 5, y + rh - 5)
    mx, my = int(w * 0.08), int(h * 0.06)
    return (mx, my, w - mx, h - my)


def remove_grid_and_axes(panel_img):
    """Remove grid lines and axes from subpanel image. Returns foreground mask."""
    h, w = panel_img.shape[:2]
    gray = cv2.cvtColor(panel_img, cv2.COLOR_BGR2GRAY)

    # Detect long straight lines via Hough
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=30, maxLineGap=10)

    line_mask = np.zeros((h, w), dtype=np.uint8)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if angle < 8 or angle > 82:  # Near-horizontal or near-vertical
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, 4)

    # Dilate to cover axis lines
    kernel = np.ones((5, 5), np.uint8)
    line_mask = cv2.dilate(line_mask, kernel, iterations=2)

    # Background mask (white/near-white pixels)
    bg_mask = cv2.inRange(panel_img, (245, 245, 245), (255, 255, 255))

    # Combined removal mask
    remove_mask = cv2.bitwise_or(line_mask, bg_mask)
    fg_mask = cv2.bitwise_not(remove_mask)
    return fg_mask


# ============================================================
# Phase 2: CV Extraction with VLM-guided Colors + Marker Detection
# ============================================================

def vlm_guided_color_seeding(vlm_curves_for_panel):
    """
    Build initial K-Means color centers from VLM color descriptions.
    Returns list of (color_name, color_desc, bgr_center, lab_center, curve_info).
    """
    seeds = []
    for curve in vlm_curves_for_panel:
        # VLM may return 'color', 'color_description', or 'color_category'
        color_desc = curve.get('color_description', '') or curve.get('color', '')
        color_cat = curve.get('color_category', '') or curve.get('color', '')

        # If still empty, try to extract from any text field
        if not color_desc:
            color_desc = _extract_color_category(str(curve.get('color', '')))

        bgr = color_description_to_bgr(color_desc, color_cat)
        # Convert to LAB
        lab = cv2.cvtColor(np.uint8([[list(bgr)]]), cv2.COLOR_BGR2LAB)[0, 0]
        seeds.append({
            'bgr': bgr,
            'lab': lab,
            'color_desc': color_desc,
            'color_category': color_cat,
            'catalyst': curve.get('cat', curve.get('catalyst', 'unknown')),
            'data_type': curve.get('data_type', 'unknown'),
            'marker_shape': curve.get('marker', curve.get('marker_shape', 'unknown')),
        })
    return seeds


def _extract_color_category(color_desc):
    """Extract a basic color category from a descriptive color string."""
    if not color_desc:
        return 'unknown'
    desc = color_desc.lower()
    # Check for color keywords in order of specificity
    color_keywords = [
        'orange', 'purple', 'violet', 'magenta', 'pink', 'cyan',
        'brown', 'yellow', 'gray', 'grey',
        'blue', 'red', 'green', 'black', 'white',
    ]
    for kw in color_keywords:
        if kw in desc:
            if kw == 'grey':
                return 'gray'
            return kw
    return 'unknown'


def _normalize_data_type(dt):
    """Normalize a VLM-reported data type to a standard ASCII form."""
    if not dt:
        return 'unknown'
    # Replace Unicode subscripts with ASCII
    norm = dt.replace('₂', '2').replace('₄', '4').replace('₃', '3')
    # Replace spaces, hyphens, underscores consistently
    norm = norm.replace(' ', '_').replace('-', '_')
    # Common variants
    mappings = {
        'CO2_conversion': 'CO2_conversion',
        'CO₂_conversion': 'CO2_conversion',
        'CH4_selectivity': 'CH4_selectivity',
        'CH₄_selectivity': 'CH4_selectivity',
        'CH4_yield': 'CH4_yield',
        'CH₄_yield': 'CH4_yield',
        'CO_selectivity': 'CO_selectivity',
        'CO_yield': 'CO_yield',
    }
    return mappings.get(norm, norm)


def detect_marker_shapes(panel_img, fg_mask, curve_pixels_list):
    """
    Attempt to detect marker shapes for each curve via contour analysis.

    For each curve's pixel cluster, extract small contours and classify them
    as circles, squares, triangles, diamonds based on shape properties.

    Returns: list of marker shape labels for each curve.
    """
    results = []
    gray = cv2.cvtColor(panel_img, cv2.COLOR_BGR2GRAY)

    for curve_pixels in curve_pixels_list:
        if len(curve_pixels) < 20:
            results.append('unknown')
            continue

        # Build a mask for this curve
        h, w = panel_img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for px, py in curve_pixels:
            if 0 <= px < w and 0 <= py < h:
                mask[py, px] = 255

        # Dilate slightly to connect marker pixels
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter for small contours (individual markers, not the whole line)
        marker_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 5 < area < 500:  # Marker-sized
                marker_contours.append(cnt)

        if not marker_contours:
            results.append('line_only')
            continue

        # Classify each marker contour
        shape_votes = {'circle': 0, 'square': 0, 'triangle': 0, 'diamond': 0, 'other': 0}
        for cnt in marker_contours[:20]:  # Sample up to 20
            peri = cv2.arcLength(cnt, True)
            area = cv2.contourArea(cnt)
            approx = cv2.approxPolyDP(cnt, 0.15 * peri, True)
            n_verts = len(approx)

            # Circularity = 4*pi*area / perimeter^2
            if peri > 0:
                circularity = 4 * math.pi * area / (peri * peri)
            else:
                circularity = 0

            if n_verts >= 8 or circularity > 0.8:
                shape_votes['circle'] += 1
            elif n_verts == 4:
                # Check if diamond (rotated square) or square
                x, y, bw, bh = cv2.boundingRect(approx)
                aspect = bw / max(bh, 1)
                # Check angles
                if 0.7 < aspect < 1.4:
                    # Check if corners are at 45 degrees (diamond)
                    cx, cy = x + bw / 2, y + bh / 2
                    pts = approx.reshape(-1, 2)
                    angles = sorted([
                        math.atan2(p[1] - cy, p[0] - cx) * 180 / math.pi
                        for p in pts
                    ])
                    # Diamond has corners near 0, 90, 180, 270 from center
                    # Square has corners near 45, 135, 225, 315
                    if any(abs(a) < 20 or abs(abs(a) - 180) < 20 for a in angles):
                        shape_votes['diamond'] += 1
                    else:
                        shape_votes['square'] += 1
                else:
                    shape_votes['other'] += 1
            elif n_verts == 3:
                shape_votes['triangle'] += 1
            elif n_verts in (5, 6):
                # Could be filled triangle or pentagon/hexagon
                if n_verts == 5:
                    shape_votes['diamond'] += 1
                else:
                    shape_votes['triangle'] += 1
            else:
                shape_votes['other'] += 1

        # Pick majority vote
        best_shape = max(shape_votes, key=shape_votes.get)
        if shape_votes[best_shape] == 0:
            best_shape = 'unknown'

        results.append(best_shape)

    return results


def extract_curves_v6(panel_img, fg_mask, vlm_seeds, panel_label=""):
    """
    V6 extraction: VLM-guided K-Means seeding + connected components + marker detection.

    Args:
        panel_img: BGR subpanel image
        fg_mask: foreground mask
        vlm_seeds: list of seed dicts from vlm_guided_color_seeding()
        panel_label: debug label

    Returns:
        list of curve dicts with pixels, color, marker info
    """
    ch, cw = panel_img.shape[:2]

    # Get foreground pixels
    fg_y, fg_x = np.where(fg_mask > 0)
    fg_pixels_bgr = panel_img[fg_mask > 0]
    if len(fg_pixels_bgr) < 50:
        print(f"    [{panel_label}] Too few foreground pixels ({len(fg_pixels_bgr)})")
        return []

    # Convert to LAB
    fg_lab = cv2.cvtColor(fg_pixels_bgr.reshape(-1, 1, 3),
                          cv2.COLOR_BGR2LAB).reshape(-1, 3)

    # Determine k from VLM seeds (number of expected unique colors)
    unique_colors = set()
    for seed in vlm_seeds:
        unique_colors.add(seed['color_category'] or seed['color_desc'])
    n_expected = len(unique_colors)
    k = min(10, max(3, n_expected + 2))  # +2 for axes/black and noise

    # Sample for speed
    sample = fg_lab if len(fg_lab) < 8000 else \
        fg_lab[np.random.choice(len(fg_lab), 8000, replace=False)]

    # ---- VLM-guided K-Means ----
    # Build initial centers from VLM seeds (deduplicated by color)
    seen_colors = set()
    unique_vlm_centers = []
    for s in vlm_seeds:
        cat = s['color_category'] or s['color_desc']
        if cat not in seen_colors:
            seen_colors.add(cat)
            unique_vlm_centers.append(s['lab'])

    # Add estimated centers for axes (black) and background (white)
    black_lab = cv2.cvtColor(np.uint8([[[0, 0, 0]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    white_lab = cv2.cvtColor(np.uint8([[[255, 255, 255]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)

    # Build init centers: unique VLM colors + black + white + random extras
    init_centers = list(unique_vlm_centers)
    init_centers.append(black_lab)
    init_centers.append(white_lab)

    # k must be at least len(init_centers)
    k = max(k, len(init_centers))

    while len(init_centers) < k:
        idx = np.random.randint(0, len(sample))
        init_centers.append(sample[idx].astype(float))

    init_centers = np.array(init_centers[:k], dtype=np.float64)

    # Run K-Means with VLM-seeded initialization (no silhouette reduction)
    # We MUST keep at least as many clusters as VLM seed colors
    km = KMeans(n_clusters=k, init=init_centers, n_init=1,
                random_state=42, max_iter=300)
    labels = km.fit_predict(fg_lab)
    centers_bgr = cv2.cvtColor(
        km.cluster_centers_.reshape(-1, 1, 3).astype(np.uint8),
        cv2.COLOR_LAB2BGR
    ).reshape(-1, 3)

    # Compute silhouette for reporting
    try:
        sil_score = silhouette_score(sample, km.predict(sample))
    except Exception:
        sil_score = -1

    print(f"    [{panel_label}] K-Means k={k}, silhouette={sil_score:.3f}")

    # Map each cluster to closest VLM seed
    cluster_to_seed = {}
    for i in range(k):
        b, g, r = centers_bgr[i]
        bgr_arr = np.array([b, g, r], dtype=float)

        # Skip pure white (background) — but be careful with light colors
        # Use LAB lightness to distinguish true white from light blue/green/etc.
        cluster_lab = km.cluster_centers_[i]
        L_star = cluster_lab[0]  # Lightness in LAB
        a_star = cluster_lab[1]  # Green-red axis
        b_star = cluster_lab[2]  # Blue-yellow axis
        # True white: L* > 92 AND near-neutral a*,b*
        chroma = math.sqrt(a_star**2 + b_star**2)
        if r > 240 and g > 240 and b > 240 and chroma < 8:
            print(f"    [{panel_label}] Cluster {i}: skipping white "
                  f"(BGR={int(r)},{int(g)},{int(b)}, L*={L_star:.0f}, C*={chroma:.1f})")
            continue
        # Skip pure black (axes)
        dist_black = bgr_distance(bgr_arr, np.array([0, 0, 0]))
        if dist_black < 20:
            print(f"    [{panel_label}] Cluster {i}: skipping black "
                  f"(BGR={int(r)},{int(g)},{int(b)})")
            continue

        # Find closest VLM seed by LAB distance (more perceptual)
        best_seed = None
        best_dist = float('inf')
        for seed in vlm_seeds:
            d = lab_distance(cluster_lab, seed['lab'].astype(float))
            if d < best_dist:
                best_dist = d
                best_seed = seed

        # Also try BGR distance
        for seed in vlm_seeds:
            d = bgr_distance(bgr_arr, seed['bgr'].astype(float))
            if d < best_dist:
                best_dist = d
                best_seed = seed

        if best_seed and best_dist < 200:
            cluster_to_seed[i] = (best_seed, best_dist)
        else:
            # Try generic color matching
            from_color_name, color_dist = _closest_generic_color(bgr_arr)
            if from_color_name != 'black' and color_dist < 150:
                # Create a pseudo-seed
                cluster_to_seed[i] = ({
                    'color_category': from_color_name,
                    'color_desc': from_color_name,
                    'catalyst': 'unknown',
                    'data_type': 'unknown',
                    'marker_shape': 'unknown',
                }, color_dist)

        if i in cluster_to_seed:
            seed, dist = cluster_to_seed[i]
            print(f"    [{panel_label}] Cluster {i}: BGR=({int(r)},{int(g)},{int(b)}) "
                  f"-> {seed.get('color_category','?')}/{seed.get('catalyst','?')} "
                  f"(dist={dist:.0f})")

    # ---- Second pass: check for missed VLM seed colors ----
    found_cats = set()
    for idx_in, (seed, _) in cluster_to_seed.items():
        found_cats.add(seed.get('color_category', ''))

    missed_seeds = [s for s in vlm_seeds
                    if (s['color_category'] or s['color_desc']) not in found_cats]

    # Collect pixels per color group (from K-Means clusters)
    color_groups = {}  # color_category -> list of (x, y)
    for i in range(k):
        if i not in cluster_to_seed:
            continue
        seed, _ = cluster_to_seed[i]
        cat = seed.get('color_category', 'unknown')

        cluster_mask = labels == i
        cx = fg_x[cluster_mask]
        cy = fg_y[cluster_mask]

        if len(cx) < 15:
            continue

        if cat not in color_groups:
            color_groups[cat] = {
                'pixels': [],
                'seed': seed,
            }
        color_groups[cat]['pixels'].extend(
            zip(cx.tolist(), cy.tolist())
        )

    # Now add missed VLM colors via direct pixel assignment
    if missed_seeds:
        print(f"    [{panel_label}] Second pass: {len(missed_seeds)} missed VLM colors")
        for missed in missed_seeds:
            missed_lab = missed['lab'].astype(float)
            missed_cat = missed['color_category'] or missed['color_desc']

            # Find foreground pixels closest to this seed's LAB color
            dists = np.sqrt(np.sum((fg_lab - missed_lab) ** 2, axis=1))
            # Take pixels within a tight LAB distance threshold
            threshold = 35  # LAB distance threshold
            close_mask = dists < threshold

            if np.sum(close_mask) < 15:
                # Try wider threshold
                threshold = 50
                close_mask = dists < threshold

            n_close = np.sum(close_mask)
            if n_close >= 15:
                cx = fg_x[close_mask]
                cy = fg_y[close_mask]
                pixels = list(zip(cx.tolist(), cy.tolist()))

                # Add to color_groups directly
                if missed_cat not in color_groups:
                    color_groups[missed_cat] = {
                        'pixels': [],
                        'seed': missed,
                    }
                color_groups[missed_cat]['pixels'].extend(pixels)
                print(f"    [{panel_label}] Recovered {missed_cat}: "
                      f"{n_close} pixels within LAB dist {threshold}")
            else:
                print(f"    [{panel_label}] Could not recover {missed_cat}: "
                      f"only {n_close} pixels within LAB dist {threshold}")

    # Connected components to separate curves within each color
    all_curves = []
    for color_cat, group in color_groups.items():
        pixels = group['pixels']
        seed = group['seed']

        if len(pixels) < 10:
            continue

        # Build binary mask
        color_mask = np.zeros((ch, cw), dtype=np.uint8)
        for px, py in pixels:
            if 0 <= px < cw and 0 <= py < ch:
                color_mask[py, px] = 255

        # Morphological close + dilate to connect fragmented curve markers
        kernel_close = np.ones((6, 6), np.uint8)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel_close)
        # Extra dilation to bridge small gaps between markers and lines
        kernel_dilate = np.ones((3, 3), np.uint8)
        color_mask = cv2.dilate(color_mask, kernel_dilate, iterations=1)

        # Connected components
        num_labels, cc_labels, stats, _ = cv2.connectedComponentsWithStats(
            color_mask, connectivity=8)

        components = []
        panel_area = ch * cw
        for j in range(1, num_labels):
            area = stats[j, cv2.CC_STAT_AREA]
            if area >= 30:  # Minimum component size
                # Reject extremely large components (likely background regions)
                if area > panel_area * 0.15:
                    print(f"    [{panel_label}] Rejecting large component {j}: "
                          f"{area}px ({area/panel_area:.1%} of panel area)")
                    continue
                comp_y, comp_x = np.where(cc_labels == j)
                comp_pixels = list(zip(comp_x.tolist(), comp_y.tolist()))
                components.append({
                    'pixels': comp_pixels,
                    'area': area,
                    'avg_y': float(np.mean(comp_y)),
                    'cx': int(stats[j, cv2.CC_STAT_LEFT] + stats[j, cv2.CC_STAT_WIDTH] / 2),
                })

        # Merge close components
        merged = _merge_components(components, cw)

        for m in merged:
            m['color_category'] = color_cat
            m['color_desc'] = seed.get('color_desc', color_cat)
            m['vlm_catalyst'] = seed.get('catalyst', 'unknown')
            m['vlm_data_type'] = seed.get('data_type', 'unknown')
            m['vlm_marker'] = seed.get('marker_shape', 'unknown')
            all_curves.append(m)

        n = len(merged)
        total_px = sum(len(m['pixels']) for m in merged)
        print(f"    [{panel_label}] {color_cat}: {n} curve(s), {total_px} total pixels")

    # Marker shape detection
    if all_curves:
        pixel_lists = [c['pixels'] for c in all_curves]
        detected_markers = detect_marker_shapes(panel_img, fg_mask, pixel_lists)
        for i, curve in enumerate(all_curves):
            curve['detected_marker'] = detected_markers[i]
            print(f"    [{panel_label}] Curve {i}: VLM marker={curve['vlm_marker']}, "
                  f"detected={curve['detected_marker']}")

    return all_curves


def _merge_components(components, img_width):
    """Merge connected components that likely belong to the same curve.

    Uses aggressive merging: components that overlap horizontally and are
    within a reasonable vertical distance are combined.
    """
    if not components:
        return []

    # Sort by area (largest first) to anchor merges on big components
    indexed = list(enumerate(components))
    indexed.sort(key=lambda x: x[1]['area'], reverse=True)

    merged = []
    used = set()

    for i, comp in indexed:
        if i in used:
            continue
        merged_pixels = list(comp['pixels'])
        merged_xs = set(px for px, _ in comp['pixels'])
        used.add(i)

        # Find components that overlap horizontally and are close vertically
        for j, other in indexed:
            if j in used:
                continue
            dy = abs(comp['avg_y'] - other['avg_y'])
            # Check if there's any horizontal overlap
            other_xs = set(px for px, _ in other['pixels'])
            x_overlap = len(merged_xs & other_xs)
            # Merge if: close vertically OR overlapping horizontally
            if dy < 150 or x_overlap > 3:
                merged_pixels.extend(other['pixels'])
                merged_xs.update(other_xs)
                used.add(j)

        merged.append({
            'pixels': merged_pixels,
            'area': len(merged_pixels),
            'avg_y': np.mean([py for _, py in merged_pixels]),
        })

    return merged


def _closest_generic_color(bgr_arr):
    """Match BGR to a generic color name (fallback when VLM seed doesn't match)."""
    best_name, best_dist = 'black', float('inf')
    skip = {'dark_red', 'bright_red', 'dark_orange', 'light_green',
            'dark_green', 'dark_blue', 'navy', 'navy_blue', 'light_blue',
            'dark_gray', 'gray_red', 'gray_blue', 'gray_green',
            'violet', 'magenta', 'teal', 'olive'}
    for name, center in COLOR_MAP_BGR.items():
        if name in skip:
            continue
        dist = bgr_distance(bgr_arr, center.astype(float))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name, best_dist


# ============================================================
# Curve Matching: assign extracted curves to VLM-identified curves
# ============================================================

def match_curves_to_vlm_v6(extracted_curves, vlm_panel_curves, panel_label=""):
    """
    Match extracted CV curves to VLM-identified curves.

    Strategy (position-based, not color-based):
    1. Sort extracted curves by avg_y (top to bottom in image = high to low values)
    2. Sort VLM curves by approximate values (if available) or assume same order
    3. Match top-to-bottom: highest extracted curve = highest VLM curve
    4. Filter out non-data curves (axes labels, legends, etc.)

    This avoids the VLM color naming problem entirely.
    """
    if not extracted_curves or not vlm_panel_curves:
        return []

    # ---- Step 1: Filter and sort extracted curves by Y position ----
    # Lower avg_y = higher in image = higher value on chart
    # Filter out very small curves (likely noise, axes labels, etc.)
    min_pixels = max(50, max(len(ec.get('pixels',[])) for ec in extracted_curves) * 0.01)
    valid_curves = [ec for ec in extracted_curves if len(ec.get('pixels',[])) >= min_pixels]

    if not valid_curves:
        valid_curves = extracted_curves

    # Sort by avg_y ascending (top of image first = highest value)
    valid_curves.sort(key=lambda c: c.get('avg_y', 999))

    # ---- Step 2: Prepare VLM curves ----
    # Sort VLM curves: if approx_values available, sort by value descending
    # Otherwise keep original order (VLM usually lists curves top-to-bottom)
    vlm_sorted = list(vlm_panel_curves)
    has_approx = any(vc.get('approx_values') for vc in vlm_sorted)
    if has_approx:
        vlm_sorted.sort(key=lambda vc: -np.mean(
            [v.get('value_percent', 50) for v in vc.get('approx_values', [])]
        ))

    # ---- Step 3: Position-based matching ----
    matches = []
    used_extracted = set()

    # If number of extracted curves roughly matches VLM curves, do 1:1 matching
    n_extracted = len(valid_curves)
    n_vlm = len(vlm_sorted)

    if n_extracted > 0 and n_vlm > 0:
        # Group extracted curves by color_category for smarter matching
        color_groups = {}
        for ec in valid_curves:
            cat = ec.get('color_category', 'unknown')
            if cat not in color_groups:
                color_groups[cat] = []
            color_groups[cat].append(ec)

        # Group VLM curves by color (for reference, not strict matching)
        vlm_colors = {}
        for vc in vlm_sorted:
            cat = vc.get('color', vc.get('color_category', 'unknown'))
            if cat not in vlm_colors:
                vlm_colors[cat] = []
            vlm_colors[cat].append(vc)

        # Try color-aware position matching first
        # For each VLM color group, find the closest extracted color group
        vlm_color_groups = {}
        for vc in vlm_sorted:
            c = vc.get('color', vc.get('color_category', 'unknown'))
            if c not in vlm_color_groups:
                vlm_color_groups[c] = []
            vlm_color_groups[c].append(vc)

        # Match color groups by trying all permutations of extracted color groups
        # For small numbers of groups, this is feasible
        extracted_color_list = list(color_groups.keys())
        vlm_color_list = list(vlm_color_groups.keys())

        # Simple approach: for each VLM color, find best extracted color by LAB distance
        color_mapping = {}
        used_ec_colors = set()

        for vlm_c in vlm_color_list:
            # Get VLM's expected BGR for this color
            vlm_bgr = color_description_to_bgr(vlm_c)
            vlm_lab = cv2.cvtColor(np.uint8([[list(vlm_bgr)]]), cv2.COLOR_BGR2LAB)[0,0]

            best_ec = None
            best_dist = float('inf')

            for ec_c in extracted_color_list:
                if ec_c in used_ec_colors:
                    continue
                # Get average BGR of extracted curves in this color group
                ec_curves = color_groups[ec_c]
                if not ec_curves:
                    continue
                # Use the cluster center BGR if available
                ec_bgr = ec_curves[0].get('cluster_bgr', None)
                if ec_bgr is not None:
                    ec_lab = cv2.cvtColor(np.uint8([[list(ec_bgr)]]), cv2.COLOR_BGR2LAB)[0,0]
                    dist = lab_distance(vlm_lab, ec_lab)
                else:
                    # Fallback: just use position-based matching
                    dist = 0

                if dist < best_dist:
                    best_dist = dist
                    best_ec = ec_c

            if best_ec is not None and best_dist < 150:
                color_mapping[vlm_c] = best_ec
                used_ec_colors.add(best_ec)

        # Now match curves within each color group by position
        for vlm_c, vlm_entries in vlm_color_groups.items():
            ec_c = color_mapping.get(vlm_c)
            if ec_c is None:
                # No color match found - try position-based fallback
                # Use the largest unmatched extracted color group
                for ec_c_try in extracted_color_list:
                    if ec_c_try not in used_ec_colors:
                        ec_c = ec_c_try
                        used_ec_colors.add(ec_c)
                        break

            if ec_c is None or ec_c not in color_groups:
                continue

            available = [ec for ec in color_groups[ec_c] if id(ec) not in used_extracted]
            available.sort(key=lambda c: c.get('avg_y', 999))

            # Match by position: top extracted curve = first VLM entry
            for i, vc in enumerate(vlm_entries):
                if i < len(available):
                    ec = available[i]
                    matched_curve = dict(ec)
                    matched_curve['cat'] = vc.get('cat', vc.get('catalyst', ''))
                    matched_curve['catalyst_name'] = matched_curve['cat']
                    matched_curve['data_type'] = vc.get('data_type', 'unknown')
                    matched_curve['vlm_color'] = vlm_c
                    matches.append(matched_curve)
                    used_extracted.add(id(ec))

        # ---- Step 4: Handle unmatched curves via pure position matching ----
        unmatched_vlm = [vc for vc in vlm_sorted
                        if not any(m.get('cat') == vc.get('cat','') and
                                  m.get('data_type') == vc.get('data_type','')
                                  for m in matches)]
        unmatched_ec = [ec for ec in valid_curves if id(ec) not in used_extracted]

        if unmatched_vlm and unmatched_ec:
            unmatched_ec.sort(key=lambda c: c.get('avg_y', 999))
            for i, vc in enumerate(unmatched_vlm):
                if i < len(unmatched_ec):
                    ec = unmatched_ec[i]
                    matched_curve = dict(ec)
                    matched_curve['cat'] = vc.get('cat', vc.get('catalyst', ''))
                    matched_curve['catalyst_name'] = matched_curve['cat']
                    matched_curve['data_type'] = vc.get('data_type', 'unknown')
                    matches.append(matched_curve)
                    used_extracted.add(id(ec))

    print(f"    [{panel_label}] Matched {len(matches)}/{len(vlm_panel_curves)} VLM curves "
          f"({len(valid_curves)} extracted, {n_extracted} valid)", flush=True)

    return matches


def _match_cost(extracted_curve, vlm_curve):
    """Compute matching cost between an extracted curve and a VLM curve."""
    cost = 0

    # Color similarity
    ec_cat = extracted_curve.get('color_category', '')
    vc_cat = vlm_curve.get('color_category', '')
    vc_desc = vlm_curve.get('color_description', '')

    if ec_cat == vc_cat:
        cost += 0  # Perfect color match
    elif ec_cat in vc_desc or vc_cat in ec_cat:
        cost += 20  # Partial color match
    else:
        cost += 100  # Color mismatch

    # Marker shape agreement
    ec_marker = extracted_curve.get('detected_marker', 'unknown')
    vc_marker = vlm_curve.get('marker_shape', 'unknown')
    if ec_marker == vc_marker:
        cost += 0
    elif ec_marker == 'unknown' or vc_marker == 'unknown':
        cost += 10  # Can't penalize if unknown
    elif _markers_compatible(ec_marker, vc_marker):
        cost += 5
    else:
        cost += 30  # Marker mismatch

    return cost


def _markers_compatible(detected, vlm):
    """Check if detected marker is compatible with VLM marker."""
    groups = {
        'circle': {'filled_circle', 'open_circle', 'circle'},
        'square': {'filled_square', 'open_square', 'square'},
        'triangle': {'filled_triangle_up', 'open_triangle_up',
                     'filled_triangle_down', 'open_triangle_down', 'triangle'},
        'diamond': {'filled_diamond', 'open_diamond', 'diamond'},
    }
    for group_name, members in groups.items():
        if detected in members and vlm in members:
            return True
        if detected == group_name and vlm in members:
            return True
        if vlm == group_name and detected in members:
            return True
    return False


# ============================================================
# Pixel → Data Conversion + Binning
# ============================================================

def pixels_to_data(pixels, subpanel_area, x_range, y_range):
    """Convert pixel coordinates to data coordinates."""
    x0, y0, x1, y1 = subpanel_area
    x_min, x_max = x_range
    y_min, y_max = y_range

    data = []
    x_span = x_max - x_min
    y_span = y_max - y_min
    for px, py in pixels:
        x_val = x_min + (px - x0) / max(1, (x1 - x0)) * x_span
        y_val = y_max - (py - y0) / max(1, (y1 - y0)) * y_span
        # Accept points within a generous range of the axis bounds
        if (x_min - x_span * 0.15 <= x_val <= x_max + x_span * 0.15
                and y_min - y_span * 0.08 <= y_val <= y_max + y_span * 0.08):
            data.append((x_val, y_val))
    return data


def clean_and_bin(data_points, bin_size=10):
    """
    Clean outliers and bin by temperature.
    V6 uses 10C bins (finer than V5's 25C).
    """
    if len(data_points) < 2:
        return []

    # Remove statistical outliers using MAD
    ys = np.array([y for _, y in data_points])
    y_median = np.median(ys)
    y_mad = np.median(np.abs(ys - y_median))
    if y_mad > 0:
        valid = [(x, y) for x, y in data_points if abs(y - y_median) < 3 * y_mad]
    else:
        valid = data_points

    if len(valid) < 2:
        return []

    # Bin by temperature (10C bins)
    bins = {}
    for xv, yv in valid:
        key = round(xv / bin_size) * bin_size
        if key not in bins:
            bins[key] = []
        bins[key].append(yv)

    cleaned = []
    for key in sorted(bins.keys()):
        vals = bins[key]
        if len(vals) > 1:
            median = np.median(vals)
            filtered = [v for v in vals if abs(v - median) < 15]
            if filtered:
                cleaned.append((key, round(np.mean(filtered), 1)))
        else:
            cleaned.append((key, round(vals[0], 1)))

    return cleaned


# ============================================================
# Phase 3: Cross-Validation
# ============================================================

def _fix_approx_temps(approx_values, x_range, cv_data):
    """
    Fix VLM approximate values that have missing or None temperature labels.

    Strategy: If VLM reported N values but no temperatures, spread them
    evenly across the X-axis range (or across the CV data range if available).
    """
    if not approx_values:
        return approx_values

    # Check if temperatures are actually present
    has_temps = all(
        v.get('temp_c') is not None and v.get('temp_c') != '?'
        for v in approx_values if v.get('value_percent') is not None
    )
    if has_temps:
        return approx_values

    # Temperatures are missing — interpolate across the FULL X-axis range
    # (not just CV data range, which may only cover part of the axis)
    if x_range:
        t_min, t_max = x_range
    elif cv_data:
        cv_temps = [t for t, _ in cv_data]
        t_min, t_max = min(cv_temps), max(cv_temps)
    else:
        return approx_values

    # Filter to valid values only
    valid_vals = [v for v in approx_values if v.get('value_percent') is not None]
    if not valid_vals:
        return approx_values

    n = len(valid_vals)
    if n == 1:
        temps = [(t_min + t_max) / 2]
    else:
        temps = [t_min + i * (t_max - t_min) / (n - 1) for i in range(n)]

    fixed = []
    for i, v in enumerate(valid_vals):
        fixed.append({
            'temp_c': round(temps[i], 1),
            'value_percent': v['value_percent'],
            '_interpolated': True,
        })

    print(f"    [cross-val] Interpolated {n} temperature labels: "
          f"{[(f['temp_c'], f['value_percent']) for f in fixed]}")
    return fixed


def cross_validate(curve_data, vlm_approx_values, data_type, catalyst_name,
                   x_range=None, panel_label=""):
    """
    Cross-validate CV-extracted data against VLM approximate values and
    domain constraints.

    Returns:
        dict with:
          - confidence: 'high' / 'medium' / 'low'
          - data_type_corrected: possibly corrected data type
          - vlm_approx_values: the VLM's readings
          - cv_values: the CV's readings
          - warnings: list of warning strings
          - corrections: list of correction strings
    """
    result = {
        'confidence': 'high',
        'data_type_corrected': data_type,
        'vlm_approx_values': vlm_approx_values,
        'cv_values': curve_data,
        'warnings': [],
        'corrections': [],
    }

    if not vlm_approx_values or not curve_data:
        result['confidence'] = 'low'
        result['warnings'].append('Insufficient data for cross-validation')
        return result

    # Fix missing temperature labels in VLM approximate values
    # If VLM didn't report temperatures, use shape-based comparison instead
    fixed_approx = _fix_approx_temps(vlm_approx_values, x_range, curve_data)

    # Build lookup for CV values at specific temperatures
    cv_lookup = {temp: val for temp, val in curve_data}

    # Compare VLM approx values with CV values at matching temperatures
    disagreements = 0
    comparisons = 0

    # If temperature interpolation was used (temps were missing), use
    # shape-based comparison instead of point-by-point
    temps_were_interpolated = any(
        v.get('_interpolated', False) for v in fixed_approx
    )

    if temps_were_interpolated and len(fixed_approx) >= 3 and len(curve_data) >= 3:
        # Shape-based comparison: compare sorted values
        vlm_vals = sorted([v['value_percent'] for v in fixed_approx
                          if v.get('value_percent') is not None])
        cv_vals = sorted([v for _, v in curve_data])

        # Compare min, max, median
        if vlm_vals and cv_vals:
            comparisons = 3
            # Min comparison
            vlm_min, cv_min = vlm_vals[0], cv_vals[0]
            if max(abs(vlm_min), abs(cv_min), 1) > 0:
                if abs(vlm_min - cv_min) / max(abs(vlm_min), abs(cv_min), 1) > 0.5:
                    disagreements += 1
                    result['warnings'].append(
                        f"Shape mismatch: min VLM={vlm_min}% vs CV={cv_min:.1f}%")

            # Max comparison
            vlm_max, cv_max = vlm_vals[-1], cv_vals[-1]
            if max(abs(vlm_max), abs(cv_max), 1) > 0:
                if abs(vlm_max - cv_max) / max(abs(vlm_max), abs(cv_max), 1) > 0.3:
                    disagreements += 1
                    result['warnings'].append(
                        f"Shape mismatch: max VLM={vlm_max}% vs CV={cv_max:.1f}%")

            # Median comparison
            vlm_med = np.median(vlm_vals)
            cv_med = np.median(cv_vals)
            if max(abs(vlm_med), abs(cv_med), 1) > 0:
                if abs(vlm_med - cv_med) / max(abs(vlm_med), abs(cv_med), 1) > 0.3:
                    disagreements += 1
                    result['warnings'].append(
                        f"Shape mismatch: median VLM={vlm_med}% vs CV={cv_med:.1f}%")
    else:
        # Point-by-point comparison when temperatures are reliable
        for vlm_point in fixed_approx:
            vlm_temp = vlm_point.get('temp_c')
            vlm_val = vlm_point.get('value_percent')
            if vlm_temp is None or vlm_val is None:
                continue

            # Find closest CV temperature (wider tolerance: 30C or 10% of range)
            x_span = (x_range[1] - x_range[0]) if x_range else 300
            tolerance = max(30, x_span * 0.08)
            closest_cv_temp = None
            closest_cv_val = None
            min_diff = float('inf')
            for cv_temp, cv_val in cv_lookup.items():
                diff = abs(cv_temp - vlm_temp)
                if diff < min_diff and diff <= tolerance:
                    min_diff = diff
                    closest_cv_temp = cv_temp
                    closest_cv_val = cv_val

            if closest_cv_val is not None:
                comparisons += 1
                # Check relative disagreement
                denominator = max(abs(vlm_val), abs(closest_cv_val), 1)
                abs_diff = abs(vlm_val - closest_cv_val)
                rel_diff = abs_diff / denominator
                if rel_diff > 0.30:  # >30% disagreement
                    disagreements += 1
                    result['warnings'].append(
                        f"Disagreement at ~{vlm_temp:.0f}C: VLM={vlm_val}%, "
                        f"CV={closest_cv_val}% (diff={rel_diff:.0%})")

    # Set confidence based on disagreements
    if comparisons > 0:
        disagreement_rate = disagreements / comparisons
        if disagreement_rate > 0.5:
            result['confidence'] = 'low'
        elif disagreement_rate > 0.25:
            result['confidence'] = 'medium'
        else:
            result['confidence'] = 'high'
    else:
        result['confidence'] = 'medium'
        result['warnings'].append('No matching temperature points for comparison')

    # ---- Domain Constraints ----
    cv_values = [v for _, v in curve_data]
    if cv_values:
        cv_min = min(cv_values)
        cv_max = max(cv_values)
        cv_mean = np.mean(cv_values)

        # Constraint 1: CH4 selectivity should be >50% for Ni catalysts
        is_ni_catalyst = 'ni' in catalyst_name.lower() if catalyst_name else False
        if data_type == 'CH4_selectivity' and is_ni_catalyst:
            if cv_max < 50:
                result['warnings'].append(
                    f"CH4 selectivity max={cv_max:.1f}% < 50% for Ni catalyst "
                    f"— might be CO selectivity or CH4 yield")
                # Check if values look more like CO selectivity
                if cv_max < 30:
                    result['data_type_corrected'] = 'CO_selectivity'
                    result['corrections'].append(
                        f"Changed CH4_selectivity -> CO_selectivity "
                        f"(max value {cv_max:.1f}% too low for CH4 sel on Ni)")
                    result['confidence'] = 'medium'
                elif cv_max < 50:
                    # Might be CH4 yield
                    result['data_type_corrected'] = 'CH4_yield'
                    result['corrections'].append(
                        f"Changed CH4_selectivity -> CH4_yield "
                        f"(max value {cv_max:.1f}% suggests yield, not selectivity)")
                    result['confidence'] = 'medium'

        # Constraint 2: If labeled CH4 but values <20%, probably CO selectivity
        if 'CH4' in data_type and cv_max < 20:
            result['data_type_corrected'] = 'CO_selectivity'
            result['corrections'].append(
                f"Changed {data_type} -> CO_selectivity "
                f"(max value {cv_max:.1f}% too low for any CH4 metric)")
            result['confidence'] = 'medium'

        # Constraint 3: CO2 conversion should increase with temperature (S-curve)
        if data_type == 'CO2_conversion':
            # Check monotonicity (should be generally increasing)
            increasing_count = 0
            total_pairs = 0
            for i in range(1, len(curve_data)):
                prev_val = curve_data[i - 1][1]
                curr_val = curve_data[i][1]
                total_pairs += 1
                if curr_val >= prev_val - 2:  # Allow small tolerance
                    increasing_count += 1
            if total_pairs > 2 and increasing_count / total_pairs < 0.5:
                result['warnings'].append(
                    f"CO2 conversion not monotonically increasing "
                    f"({increasing_count}/{total_pairs} pairs increasing)")
                result['confidence'] = 'low' if result['confidence'] == 'low' else 'medium'

        # Constraint 4: CH4 yield should be <= CO2 conversion
        # (Can't check this here without paired data, but flag extreme values)
        if data_type == 'CH4_yield' and cv_max > 100:
            result['warnings'].append(f"CH4 yield max={cv_max:.1f}% > 100% (impossible)")
            result['confidence'] = 'low'

        # Constraint 5: Selectivity should be <= 100%
        if 'selectivity' in data_type.lower() and cv_max > 105:
            result['warnings'].append(
                f"Selectivity max={cv_max:.1f}% > 100% (likely misidentified)")
            result['confidence'] = 'low'

    # Print validation results
    prefix = f"    [{panel_label}]"
    if result['corrections']:
        for c in result['corrections']:
            print(f"{prefix} CORRECTION: {c}")
    if result['warnings']:
        for w in result['warnings']:
            print(f"{prefix} WARNING: {w}")
    print(f"{prefix} Confidence: {result['confidence']}")

    return result


# ============================================================
# Main Pipeline
# ============================================================

def digitize_page(image_b64, paper_id=None, page_num=None):
    """
    Main V6 pipeline: 3-phase digitization with cross-validation.
    """
    print(f"\n{'#' * 60}")
    print(f"# CURVE DIGITIZER V6 | Paper #{paper_id or '?'} Page {page_num or '?'}")
    print(f"{'#' * 60}")

    # ============ PHASE 1: VLM Semantic Map ============
    vlm_result = vlm_semantic_map(image_b64)
    if not vlm_result or not vlm_result.get('is_perf', False):
        msg = vlm_result.get('type', 'VLM failed') if vlm_result else 'VLM failed'
        print(f"  SKIP: {msg}")
        return []

    # ============ PHASE 2: CV Extraction ============
    print(f"\n{'=' * 60}")
    print("PHASE 2: CV Extraction with VLM-guided Colors")
    print("=" * 60)

    img = load_image(image_b64)
    plot_area = detect_plot_frame(img)
    print(f"  Plot frame: {plot_area}")

    layout = vlm_result.get('layout', {'rows': 1, 'cols': 1})
    rows, cols = layout.get('rows', 1), layout.get('cols', 1)

    subpanels = vlm_result.get('subpanels', [])
    if not subpanels:
        print("  ERROR: VLM returned no subpanels")
        return []

    # ---- Layout auto-correction ----
    # VLM sometimes reports wrong layout (e.g., 1x2 instead of 2x2)
    # Cross-check: count unique panel labels vs reported rows*cols
    panel_labels = sorted(set(sp.get('label', 'a') for sp in subpanels))
    n_actual = len(panel_labels)
    n_reported = rows * cols

    if n_actual > n_reported:
        # VLM under-reported the layout — try to infer correct one
        plot_w = plot_area[2] - plot_area[0]
        plot_h = plot_area[3] - plot_area[1]
        aspect = plot_w / max(plot_h, 1)

        # Try common layouts
        best_layout = None
        for try_rows, try_cols in [(2, 2), (2, 3), (2, 4), (1, 3), (1, 4), (3, 1), (1, 2), (2, 1)]:
            if try_rows * try_cols >= n_actual:
                # Check if aspect ratio is reasonable for this layout
                panel_aspect = (plot_w / try_cols) / max(plot_h / try_rows, 1)
                if 0.4 < panel_aspect < 2.5:  # Reasonable sub-panel aspect
                    best_layout = (try_rows, try_cols)
                    break

        if best_layout:
            old = f"{rows}x{cols}"
            rows, cols = best_layout
            print(f"  Layout auto-corrected: {old} -> {rows}x{cols} "
                  f"(found {n_actual} panel labels: {panel_labels})")

    pw = (plot_area[2] - plot_area[0]) // max(cols, 1)
    ph = (plot_area[3] - plot_area[1]) // max(rows, 1)
    n_panels = rows * cols

    all_records = []

    for sp_info in subpanels:
        panel_label = sp_info.get('label', 'a')
        panel_idx = ord(panel_label) - ord('a')
        if panel_idx < 0 or panel_idx >= n_panels:
            continue

        r, c = panel_idx // cols, panel_idx % cols
        sx0 = plot_area[0] + c * pw
        sy0 = plot_area[1] + r * ph
        sx1 = sx0 + pw
        sy1 = sy0 + ph
        subpanel = (sx0, sy0, sx1, sy1)

        # Axis ranges from VLM
        x_axis = sp_info.get('x_axis', {})
        y_axis = sp_info.get('y_axis', {})
        x_range_raw = (x_axis.get('min', 200), x_axis.get('max', 600))
        y_range = (y_axis.get('min', 0), y_axis.get('max', 100))

        # Handle Kelvin to Celsius conversion
        x_unit = x_axis.get('unit', 'C').upper()
        x_is_kelvin = 'K' in x_unit and 'C' not in x_unit
        if x_is_kelvin:
            x_range = (x_range_raw[0] - 273.15, x_range_raw[1] - 273.15)
            print(f"    Converting X-axis from Kelvin to Celsius: "
                  f"{x_range_raw} K -> ({x_range[0]:.0f}, {x_range[1]:.0f}) C")
        else:
            x_range = x_range_raw

        # Normalize VLM approximate values to Celsius if needed
        vlm_curves = sp_info.get('curves', [])
        # Normalize data types (Unicode → ASCII)
        for curve in vlm_curves:
            curve['data_type'] = _normalize_data_type(curve.get('data_type', ''))
        if x_is_kelvin:
            for curve in vlm_curves:
                for av in curve.get('approx_values', []):
                    if av.get('temp_c') is not None and av['temp_c'] > 300:
                        # Likely in Kelvin, convert
                        av['temp_c'] = round(av['temp_c'] - 273.15, 1)
        if not vlm_curves:
            print(f"\n  Panel ({panel_label}): no curves identified by VLM")
            continue

        # Skip non-performance panels (Arrhenius, bar charts, etc.)
        # Normalize Unicode subscripts (CO₂ → CO2, CH₄ → CH4)
        perf_types = {'CO2_conversion', 'CH4_selectivity', 'CH4_yield',
                      'CO_selectivity', 'CO_yield',
                      'CO₂_conversion', 'CH₄_selectivity', 'CH₄_yield',
                      'CO₂_reaction_rate'}
        has_perf_data = any(
            c.get('data_type', '') in perf_types for c in vlm_curves
        )
        # Also check with normalized names
        if not has_perf_data:
            for c in vlm_curves:
                dt = c.get('data_type', '')
                dt_norm = _normalize_data_type(dt)
                if dt_norm in {'CO2_conversion', 'CH4_selectivity', 'CH4_yield',
                               'CO_selectivity', 'CO_yield'}:
                    has_perf_data = True
                    break
        if not has_perf_data:
            data_types = set(c.get('data_type', '?') for c in vlm_curves)
            print(f"\n  Panel ({panel_label}): SKIP (non-performance data: {data_types})")
            continue

        print(f"\n  Panel ({panel_label}): {len(vlm_curves)} VLM curves")
        print(f"    X: {x_range[0]}-{x_range[1]}  Y: {y_range[0]}-{y_range[1]}")

        # Extract subpanel image
        panel_img = img[sy0:sy1, sx0:sx1]

        # Remove grid and axes
        fg_mask = remove_grid_and_axes(panel_img)

        # VLM-guided color seeding
        vlm_seeds = vlm_guided_color_seeding(vlm_curves)
        print(f"    VLM seeds: {len(vlm_seeds)}")
        for s in vlm_seeds:
            print(f"      {s['catalyst']}/{s['color_desc']}/{s['marker_shape']}")

        # Extract curves
        extracted = extract_curves_v6(panel_img, fg_mask, vlm_seeds, panel_label)

        # Match extracted curves to VLM curves
        matched = match_curves_to_vlm_v6(extracted, vlm_curves, panel_label)

        # ============ PHASE 3: Cross-Validation ============
        print(f"\n  --- Phase 3: Cross-Validation for Panel ({panel_label}) ---")

        for curve in matched:
            pixels = curve['pixels']
            catalyst = curve.get('matched_catalyst', 'unknown')
            data_type = curve.get('matched_data_type', 'unknown')
            color_cat = curve.get('color_category', 'unknown')
            approx_values = curve.get('matched_approx_values', [])

            # Convert pixels to data
            data_points = pixels_to_data(pixels, subpanel, x_range, y_range)
            binned = clean_and_bin(data_points, bin_size=10)

            print(f"\n    Curve: {catalyst} / {data_type} / {color_cat}")
            print(f"      {len(pixels)} pixels -> {len(data_points)} data points "
                  f"-> {len(binned)} binned points")
            if data_points:
                xs = [x for x, _ in data_points]
                ys = [y for _, y in data_points]
                print(f"      X range: {min(xs):.1f} - {max(xs):.1f}")
                print(f"      Y range: {min(ys):.1f} - {max(ys):.1f}")
            elif pixels:
                # Debug: show why pixels_to_data returned nothing
                pxs = [p[0] for p in pixels]
                pys = [p[1] for p in pixels]
                print(f"      DEBUG: pixel X range: {min(pxs)}-{max(pxs)}, "
                      f"Y range: {min(pys)}-{max(pys)}")
                print(f"      DEBUG: subpanel: {subpanel}")
                print(f"      DEBUG: x_range: ({x_range[0]:.1f}, {x_range[1]:.1f}), "
                      f"y_range: ({y_range[0]:.1f}, {y_range[1]:.1f})")
                # Show sample conversion
                sample_px, sample_py = pixels[len(pixels) // 2]
                x0, y0, x1, y1 = subpanel
                sx = (sample_px - x0) / max(1, (x1 - x0))
                sy = (sample_py - y0) / max(1, (y1 - y0))
                print(f"      DEBUG: sample pixel ({sample_px},{sample_py}) -> "
                      f"norm ({sx:.3f},{sy:.3f}) -> "
                      f"data ({x_range[0] + sx * (x_range[1]-x_range[0]):.1f}, "
                      f"{y_range[1] - sy * (y_range[1]-y_range[0]):.1f})")
            for xv, yv in binned[:5]:
                print(f"        {xv}C: {yv}%")

            # Cross-validate
            validation = cross_validate(
                binned, approx_values, data_type, catalyst,
                x_range=x_range, panel_label=panel_label)

            corrected_type = validation['data_type_corrected']

            # Build output records
            for xv, yv in binned:
                record = {
                    'paper_id': paper_id,
                    'page_num': page_num,
                    'catalyst_name': catalyst,
                    'temperature_c': xv,
                    'source': 'cv_v6',
                    'subpanel': panel_label,
                    'data_type': corrected_type,
                    'data_type_original': data_type,
                    'curve_color': color_cat,
                    'color_description': curve.get('color_desc', ''),
                    'marker_shape': curve.get('detected_marker', 'unknown'),
                    'marker_vlm': curve.get('vlm_marker', 'unknown'),
                    'confidence': validation['confidence'],
                    'data_type_corrected': corrected_type,
                }

                # Add VLM approximate values (as metadata, same for all points in curve)
                record['vlm_approx_values'] = approx_values

                # Set the measurement field based on corrected data type
                if 'conv' in corrected_type.lower():
                    record['co2_conversion_percent'] = yv
                elif corrected_type == 'CH4_selectivity':
                    record['ch4_selectivity_percent'] = yv
                elif corrected_type == 'CH4_yield':
                    record['ch4_yield_percent'] = yv
                elif corrected_type == 'CO_selectivity':
                    record['co_selectivity_percent'] = yv
                elif corrected_type == 'CO_yield':
                    record['co_yield_percent'] = yv
                else:
                    record['value_percent'] = yv

                all_records.append(record)

    # ============ Summary ============
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total records: {len(all_records)}")

    # Confidence distribution
    conf_counts = {'high': 0, 'medium': 0, 'low': 0}
    for r in all_records:
        c = r.get('confidence', 'low')
        conf_counts[c] = conf_counts.get(c, 0) + 1
    print(f"  Confidence: high={conf_counts['high']}, "
          f"medium={conf_counts['medium']}, low={conf_counts['low']}")

    # Corrections
    corrected = set()
    for r in all_records:
        if r.get('data_type_corrected') != r.get('data_type_original'):
            key = f"{r['catalyst_name']}/{r['data_type_original']}->{r['data_type_corrected']}"
            corrected.add(key)
    if corrected:
        print(f"  Type corrections: {len(corrected)}")
        for c in corrected:
            print(f"    {c}")

    # Data types
    type_counts = {}
    for r in all_records:
        dt = r.get('data_type_corrected', 'unknown')
        type_counts[dt] = type_counts.get(dt, 0) + 1
    print(f"  Data types: {type_counts}")

    return all_records


# ============================================================
# Entry Point
# ============================================================

def pdf_page_to_b64(pdf_path, page_num):
    """Convert a PDF page to base64-encoded JPEG."""
    images = convert_from_path(pdf_path, first_page=page_num,
                               last_page=page_num, dpi=DPI)
    if not images:
        return None
    buf = BytesIO()
    images[0].save(buf, format='JPEG', quality=95)
    return base64.b64encode(buf.getvalue()).decode('utf-8')
