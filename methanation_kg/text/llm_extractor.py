#!/usr/bin/env python3
"""
=============================================================================
MethanationKG - LLM-Powered Extraction Pipeline (DeepSeek V4)
=============================================================================
Based on:
  - CATDA: Schema-governed full-document extraction
  - MaTableGPT: Few-shot learning from data.xlsx
  - CatMiner: Domain knowledge + iterative follow-up prompting

API: DeepSeek V4 (deepseek-chat) - 128K context window
Strategy: Multi-pass extraction
  Pass 1: Extract catalyst info + synthesis + characterization from full text
  Pass 2: Extract performance data from results sections
  Pass 3: Merge, deduplicate, and fill gaps with follow-up queries
=============================================================================
"""

import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from collections import defaultdict
from pathlib import Path

# Fix Windows GBK encoding for Unicode characters in filenames
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except:
    pass

import pandas as pd
import pdfplumber
import urllib.request

# =============================================================================
# CONFIGURATION
# =============================================================================

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"  # Maps to deepseek-v4-flash
MAX_TOKENS_PER_CALL = 8192
TEMPERATURE = 0.1  # Low temperature for deterministic extraction

# =============================================================================
# 1. METHANATION KNOWLEDGE SCHEMA (CATDA-inspired)
# =============================================================================

EXTRACTION_SCHEMA = {
    "catalyst_info": {
        "sample_name": "string - catalyst sample code/name as given in the paper",
        "preparation_method": "string - synthesis method (e.g., impregnation, co-precipitation, sol-gel, hydrothermal)",
        "support_material": "string - support material (e.g., Al2O3, CeO2, ZrO2, SiO2, Y2O3)",
        "promoter_1": "string or null - first promoter/dopant element",
        "promoter_1_content": "float or null - promoter 1 content in % or wt%",
        "promoter_2": "string or null - second promoter element if any",
        "promoter_2_content": "float or null - promoter 2 content in % or wt%",
    },
    "synthesis_conditions": {
        "calcination_temperature_C": "float or null - calcination temperature in °C",
        "calcination_time_h": "float or null - calcination time in hours",
        "reduction_temperature_C": "float or null - reduction temperature in °C",
        "reduction_time_h": "float or null - reduction time in hours",
    },
    "characterization": {
        "BET_surface_m2g": "float or null - BET specific surface area in m²/g",
        "pore_size_nm": "float or null - average pore diameter in nm",
        "pore_volume_cm3g": "float or null - total pore volume in cm³/g",
        "Ni_loading_pct": "float or null - Ni loading/content in wt%",
        "Ni_size_nm": "float or null - Ni particle/crystallite size in nm",
        "dispersion_pct": "float or null - Ni/metal dispersion in %",
        "Ni0_ratio_pct": "float or null - Ni⁰/(Ni⁰+Ni²⁺) ratio in %",
        "CO2_desorption_umol_g": "float or null - CO2 desorption/adsorption capacity in μmol/g",
        "degree_of_reduction_pct": "float or null - degree of reduction in %",
    },
    "reaction_conditions": {
        "H2_CO2_ratio": "float or null - H2/CO2 feed ratio",
        "pressure_MPa": "float or null - reaction pressure in MPa",
        "GHSV_cm3gh": "float or null - gas hourly space velocity in cm³/(g·h) or mL/(g·h)",
        "catalyst_mass_g": "float or null - catalyst mass used in g",
    },
    "performance": {
        "temperature_C": "float - reaction temperature in °C",
        "CO2_conversion_pct": "float - CO2 conversion in %",
        "CH4_selectivity_pct": "float - CH4 selectivity in %",
        "CO_selectivity_pct": "float or null - CO selectivity in % (if reported)",
        "CH4_yield_pct": "float or null - CH4 yield in % (if reported)",
    }
}

# Domain knowledge prompt - CatMiner style
DOMAIN_KNOWLEDGE = """
## CO2 Methanation Domain Knowledge

CO2 + 4H2 ⇌ CH4 + 2H2O  ΔH = -165 kJ/mol (exothermic)

### Common catalysts:
- Active metal: predominantly Ni (also Co, Ru, Fe, Rh)
- Supports: Al2O3, CeO2, ZrO2, SiO2, TiO2, Y2O3, MgO, zeolites, MOFs
- Promoters: La, Ce, Mg, Ca, Mn, Sr, Ba, K, Na, Fe, Co, Cu
- Ni loading typically 5-20 wt%

### Synthesis methods (look for these keywords):
- Impregnation: "impregnation", "incipient wetness", "wet impregnation", "excess solution"
- Co-precipitation: "co-precipitation", "coprecipitation", "precipitate"
- Sol-gel: "sol-gel", "sol gel", "gel"
- Hydrothermal: "hydrothermal", "autoclave", "teflon-lined"
- Citrate method: "citrate", "citric acid", "complexation"
- Solution combustion: "combustion", "glycine", "urea-nitrate"
- Deposition-precipitation: "deposition precipitation", "DP method"
- Solid-state: "solid state", "solid-state", "grinding", "ball mill"
- EISA: "evaporation induced self-assembly", "EISA"
- Plasma: "plasma", "dielectric barrier discharge", "DBD"
- Ion exchange: "ion exchange", "ion-exchange"
- Polyol: "polyol", "ethylene glycol"
- **CRITICAL: If no explicit synthesis method is stated, use null. Do NOT default to "Impregnation".**

### Key characterization:
- BET surface area: typically 20-200 m²/g
- Ni particle size: typically 3-50 nm. **IMPORTANT**: Papers report Ni size from different techniques.
  Priority order: 1) XRD (Scherrer equation, "crystallite size"), 2) TEM ("average particle size"), 3) H2-chemisorption.
  Extract the XRD-derived value when available. If multiple values given, use the one labeled "crystallite size" or from XRD.
- Ni dispersion: typically 1-30%, usually from H2-pulse chemisorption or N2O titration
- Ni0/(Ni0+Ni2+) ratio: from XPS Ni 2p peak deconvolution. Look for "Ni0", "Ni2+", "Ni 2p3/2", "XPS" in text.
- Reduction typically in H2 at 300-600°C for 1-4 h
- Calcination typically in air at 400-700°C for 2-6 h

### Reaction conditions:
- Temperature: 150-550°C (most data at 200-400°C)
- Pressure: 0.1-3.0 MPa (atmospheric to moderate)
- GHSV: 1000-60000 mL/(g·h)
- H2/CO2 ratio: typically 4:1 (stoichiometric)

### Performance:
- CO2 conversion increases with temperature (thermodynamic limit ~100% below 300°C)
- CH4 selectivity typically >90% at low temperature, decreases at high T due to CO formation
"""


# =============================================================================
# 2. FEW-SHOT GENERATOR (MaTableGPT style)
# =============================================================================

class FewShotGenerator:
    """Generate few-shot examples from data.xlsx."""

    def __init__(self, xlsx_path):
        self.df = pd.read_excel(xlsx_path)
        self.field_to_col = {
            'sample_name': 'Sample',
            'preparation_method': 'Preparation method',
            'support_material': 'Support',
            'promoter_1': 'Promoter  1',
            'promoter_1_content': 'Promoter  1 content/%',
            'promoter_2': 'Promoter 2',
            'promoter_2_content': 'Promoter 2 content/%',
            'calcination_temperature_C': 'Calcination temperature/℃',
            'calcination_time_h': 'Calcination tImpregnation Methode/h',
            'reduction_temperature_C': 'Reduction temperature\n(℃)',
            'BET_surface_m2g': 'BET surface area\n(m2g-1)',
            'pore_size_nm': 'Pore size\n(nm)',
            'pore_volume_cm3g': 'Pore volume \n(cm3g-1)',
            'Ni_loading_pct': 'Ni loading\n(%)',
            'Ni_size_nm': 'Ni size\n(nm)',
            'dispersion_pct': 'Dispersion\n(%)',
            'CO2_desorption_umol_g': 'CO2 desorption \n(μmol CO2 gcat−1)',
            'degree_of_reduction_pct': 'Degree of reduction(%)',
            'Ni0_ratio_pct': 'Ni0/(Ni0 + Ni2+)\n(%)',
            'H2_CO2_ratio': 'H2/CO2',
            'pressure_MPa': 'Pressure\n(Mpa)',
            'GHSV_cm3gh': 'GHSV\n(cm3g-1h-1)',
        }
        self.performance_cols = {
            'temperature_C': 'Temperature\n(℃)',
            'CO2_conversion_pct': 'CO2 conersion      %',
            'CH4_selectivity_pct': 'CH4 selectivity   %',
        }

    def get_few_shot_examples(self, doi=None, n=2):
        """Get n few-shot examples, optionally from the same paper."""
        if doi:
            paper_data = self.df[self.df['DOI'] == doi]
            if len(paper_data) >= n:
                sample = paper_data.sample(n)
            else:
                sample = self.df.sample(n)
        else:
            sample = self.df.sample(n)

        examples = []
        for _, row in sample.iterrows():
            ex = {"catalyst_info": {}, "synthesis_conditions": {},
                  "characterization": {}, "reaction_conditions": {}, "performance": {}}

            for field, col in self.field_to_col.items():
                if col in self.df.columns and pd.notna(row[col]):
                    val = row[col]
                    try:
                        if isinstance(val, float) and not pd.isna(val):
                            val = round(float(val), 2)
                    except:
                        pass
                    category = self._field_category(field)
                    ex[category][field] = val

            for field, col in self.performance_cols.items():
                if col in self.df.columns and pd.notna(row[col]):
                    ex["performance"][field] = round(float(row[col]), 2) if isinstance(row[col], float) else row[col]

            # Remove empty categories
            ex = {k: v for k, v in ex.items() if v}
            examples.append(ex)

        return examples

    def _field_category(self, field):
        cats = {
            'sample_name': 'catalyst_info', 'preparation_method': 'catalyst_info',
            'support_material': 'catalyst_info', 'promoter_1': 'catalyst_info',
            'promoter_1_content': 'catalyst_info', 'promoter_2': 'catalyst_info',
            'promoter_2_content': 'catalyst_info',
            'calcination_temperature_C': 'synthesis_conditions',
            'calcination_time_h': 'synthesis_conditions',
            'reduction_temperature_C': 'synthesis_conditions',
        }
        if field in cats:
            return cats[field]
        if field in ['H2_CO2_ratio', 'pressure_MPa', 'GHSV_cm3gh']:
            return 'reaction_conditions'
        return 'characterization'


# =============================================================================
# 3. PDF TEXT EXTRACTOR
# =============================================================================

def extract_pdf_text(pdf_path):
    """Extract full text from PDF, organized by sections."""
    with pdfplumber.open(pdf_path) as pdf:
        pages = []
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        full_text = "\n".join(pages)

    # Rough section splitting
    sections = {
        "abstract": "",
        "methods": "",
        "results": "",
        "full": full_text
    }

    text_lower = full_text.lower()

    # Find section boundaries
    intro_markers = ['introduction', '1. introduction']
    methods_markers = ['experimental', 'materials and methods', 'catalyst preparation',
                       '2. experimental', '2. materials', 'synthesis']
    results_markers = ['results and discussion', 'results', 'catalytic performance',
                       '3. results', 'characterization']

    for marker in intro_markers:
        pos = text_lower.find(marker)
        if pos != -1:
            sections["abstract"] = full_text[:pos]
            break

    methods_start = len(full_text)
    for marker in methods_markers:
        pos = text_lower.find(marker)
        if pos != -1:
            methods_start = min(methods_start, pos)

    results_start = len(full_text)
    for marker in results_markers:
        pos = text_lower.find(marker, methods_start)
        if pos != -1:
            results_start = min(results_start, pos)

    if methods_start < len(full_text):
        sections["methods"] = full_text[methods_start:results_start]
    if results_start < len(full_text):
        sections["results"] = full_text[results_start:]

    # Truncate sections to fit context window
    max_section_chars = 40000
    for key in sections:
        if len(sections[key]) > max_section_chars:
            sections[key] = sections[key][:max_section_chars] + "\n[TRUNCATED]"

    return sections


# =============================================================================
# 4. LLM API CLIENT
# =============================================================================

class DeepSeekClient:
    """DeepSeek API client."""

    def __init__(self, api_key=DEEPSEEK_API_KEY):
        self.api_key = api_key
        self.url = DEEPSEEK_API_URL
        self.model = DEEPSEEK_MODEL

    def chat(self, messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS_PER_CALL):
        """Send a chat completion request."""
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"}
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        req = urllib.request.Request(
            self.url,
            data=json.dumps(data).encode('utf-8'),
            headers=headers
        )

        max_retries = 3
        for attempt in range(max_retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    result = json.loads(resp.read())
                return result
            except urllib.error.HTTPError as e:
                error_body = e.read().decode() if e.fp else str(e)
                print(f"  HTTP {e.code}: {error_body[:200]}")
                if e.code == 429:  # Rate limit
                    wait = 2 ** attempt
                    print(f"  Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue
                raise
            except Exception as e:
                print(f"  API error (attempt {attempt+1}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                raise

        return None

    def extract_json(self, result):
        """Extract JSON content from API response."""
        if not result:
            return None
        try:
            content = result['choices'][0]['message']['content']
            return json.loads(content)
        except (KeyError, json.JSONDecodeError) as e:
            print(f"  JSON parse error: {e}")
            print(f"  Raw content: {content[:300]}")
            return None


# =============================================================================
# 5. EXTRACTION PROMPTS (CATDA + CatMiner style)
# =============================================================================

class ExtractionPrompts:
    """Prompt templates for each extraction pass."""

    @staticmethod
    def build_system_prompt(few_shot_examples):
        """Build the system prompt with domain knowledge + few-shot examples."""
        few_shot_text = json.dumps(few_shot_examples, indent=2, ensure_ascii=False)

        return f"""{DOMAIN_KNOWLEDGE}

## Task
You are an expert in CO2 methanation catalysis literature extraction.
Extract structured catalyst data from scientific paper text into JSON format.

## Few-Shot Examples from Ground Truth
Here are examples of correctly extracted data:
```json
{few_shot_text}
```

## Extraction Rules (CatMiner-style):
1. **Be precise, NEVER guess**: Only extract values explicitly stated in the text. If not found, use null. For preparation_method, do NOT default to "Impregnation" — check the methods section for explicit synthesis description.
2. **Synthesis method keywords**: Look for "hydrothermal", "autoclave", "co-precipitation", "coprecipitation", "sol-gel", "citrate", "citric acid", "impregnation", "incipient wetness", "deposition precipitation", "EISA", "combustion", "solid state", "ball mill", "plasma", "DBD", "ion exchange". Only use these if explicitly mentioned.
3. **Ni size priority**: Prefer XRD Scherrer crystallite size > TEM average size > H2-chemisorption size. Look for "crystallite size", "Scherrer", "XRD" vs "particle size from TEM" vs "Ni size from H2 chemisorption".
4. **Ni⁰ ratio**: From XPS Ni 2p spectra ONLY. Look for "Ni⁰/(Ni⁰+Ni²⁺)", "Ni0/(Ni0+Ni2+)", "metallic Ni fraction", "Ni 2p3/2" near "852-853 eV". Check results section XPS paragraphs carefully.
5. **Support naming**: Use the SIMPLE support name: "Al2O3" not "γ-Al2O3", "CeO2" not "Ce0.9Pr0.1O2-δ". If the support is a doped/mixed oxide, list the base oxide as support_material and the dopant as promoter_1.
6. **Mind the units**: Convert all temperatures to °C, pressure to MPa, GHSV to cm³/(g·h).
7. **Distinguish samples**: Papers often report multiple catalyst samples. Extract each one separately.
8. **Cross-reference**: Synthesis conditions may be in Methods section, characterization in Results.
9. **Watch for ranges**: If a value is given as "3-5 nm", extract the average (4.0).
10. **H2-TPR peaks**: If α1, α2, β reduction peaks are given, use the main reduction peak (usually β).
11. **GHSV note**: Distinguish between GHSV (per gram catalyst) and SV (per volume). Prefer per-gram values.
12. **Confidence**: Add a "confidence" field per catalyst: "high" (explicit table values), "medium" (clearly stated in text), "low" (inferred or ambiguous).

## Output Format
Return a compact JSON object. **CRITICAL: Keep output under 6000 tokens. Be concise.**
```json
{{
  "catalysts": [
    {{
      "catalyst_info": {{"sample_name":"...", "preparation_method":"...", "support_material":"...", "promoter_1":null, "promoter_1_content":null, "promoter_2":null, "promoter_2_content":null}},
      "synthesis_conditions": {{"calcination_temperature_C":null, "calcination_time_h":null, "reduction_temperature_C":null, "reduction_time_h":null}},
      "characterization": {{"BET_surface_m2g":null, "pore_size_nm":null, "pore_volume_cm3g":null, "Ni_loading_pct":null, "Ni_size_nm":null, "dispersion_pct":null, "Ni0_ratio_pct":null, "CO2_desorption_umol_g":null, "degree_of_reduction_pct":null}},
      "reaction_conditions": {{"H2_CO2_ratio":null, "pressure_MPa":null, "GHSV_cm3gh":null}},
      "performance_data": []
    }}
  ],
  "notes": "optional paper-level notes"
}}
```

## CRITICAL Rules
- **DO NOT output null/empty performance_data arrays.** Only include performance_data if actual numerical values (CO2_conversion_pct or CH4_selectivity_pct) are explicitly stated in the TEXT. If performance is only in figures, leave performance_data as empty array [].
- Extract ALL catalyst samples mentioned in the paper
- If a value is unclear between text and table, prefer the table value
- Use null (not 0 or "N/A") for missing values
- **Omit any field that is null** to save tokens
"""


    @staticmethod
    def build_extraction_prompt(sections):
        """Build the user prompt with the paper text."""
        methods = sections.get("methods", "")[:30000]
        results = sections.get("results", "")[:30000]
        abstract = sections.get("abstract", "")[:5000]

        return f"""Extract characterization and synthesis data from this CO2 methanation paper.

## Paper Abstract:
{abstract}

## Experimental/Methods Section (synthesis + characterization details):
{methods}

## Results and Discussion Section (characterization results):
{results}

For each catalyst sample, extract:
1. Catalyst identity (name, support, promoters, preparation method)
2. Synthesis conditions (calcination temp/time, reduction temp/time)
3. Characterization (BET, pore size, pore volume, Ni size, Ni loading, dispersion, Ni0 ratio, CO2 desorption, degree of reduction)
4. Reaction conditions (H2/CO2, pressure, GHSV)

Performance data: ONLY include if actual numerical values are stated in the TEXT (not just figures). Otherwise leave performance_data as [].

**IMPORTANT: Omit fields with null values to save space. Keep response under 6000 tokens.**

Return ONLY compact JSON. No explanations."""

    @staticmethod
    def build_performance_focus_prompt(sections):
        """Prompt specifically for performance data extraction."""
        results = sections.get("results", "")[:30000]

        return f"""Extract ONLY the catalytic performance data from this Results section.

## Results and Discussion:
{results}

For EACH catalyst sample and EACH temperature point, extract:
- temperature_C: The reaction temperature in °C
- CO2_conversion_pct: CO2 conversion percentage
- CH4_selectivity_pct: CH4 selectivity percentage
- CO_selectivity_pct: CO selectivity (if reported)

Look for these keywords: "CO2 conversion", "CH4 selectivity", "catalytic activity", "catalytic performance", "Table", "Figure".

Return a JSON array of performance records:
```json
{{
  "performance_records": [
    {{
      "catalyst_name": "<string>",
      "temperature_C": <float>,
      "CO2_conversion_pct": <float>,
      "CH4_selectivity_pct": <float>,
      "source": "<Table X or Figure Y or Text>",
      "conditions_note": "<GHSV, H2/CO2 if mentioned nearby>"
    }}
  ]
}}
```

Return ONLY valid JSON. No markdown, no explanations."""

    @staticmethod
    def build_xps_focus_prompt(sections):
        """Prompt specifically for XPS/Ni⁰ ratio extraction."""
        results = sections.get("results", "")[:30000]

        return f"""Extract XPS-derived Ni⁰/(Ni⁰+Ni²⁺) ratios and surface species data from this paper.

## Results and Discussion:
{results}

Look specifically for:
1. **Ni 2p XPS analysis**: Ni⁰/(Ni⁰+Ni²⁺) ratio, often reported as percentage or decimal
   - Keywords: "Ni 2p", "Ni2p", "Ni⁰", "Ni0", "Ni²⁺", "Ni2+", "metallic Ni", "Ni 2p3/2", "852.6 eV", "binding energy"
2. **Ce3+/(Ce3++Ce4+) ratio** if CeO2 support is present
3. **Oads/(Oads+Olatt) ratio** from O 1s XPS (surface oxygen species)
4. **Degree of reduction** if reported from H2-TPR

Return a JSON object:
```json
{{
  "xps_data": [
    {{
      "catalyst_name": "<string - exact match to catalyst sample>",
      "Ni0_ratio_pct": <float or null>,
      "Ce3_ratio_pct": <float or null>,
      "Oads_ratio_pct": <float or null>,
      "degree_of_reduction_pct": <float or null>,
      "source_text": "<brief quote from paper>"
    }}
  ]
}}
```

Return ONLY compact JSON. No explanations. If no XPS data found, return empty array."""


class LLMExtractionPipeline:
    """Multi-pass LLM extraction pipeline."""

    def __init__(self, data_xlsx="data.xlsx"):
        self.client = DeepSeekClient()
        self.few_shot = FewShotGenerator(data_xlsx)
        self.results = {}
        self.stats = defaultdict(int)

    def extract_paper(self, pdf_path, paper_id, doi=None):
        """Extract data from a single paper using LLM."""
        print(f"\n{'='*60}")
        print(f"LLM Extraction: Paper #{paper_id}")
        print(f"  PDF: {os.path.basename(pdf_path).encode('ascii','replace').decode()}")

        # Step 1: Extract text
        print("  [1/3] Extracting text from PDF...")
        try:
            sections = extract_pdf_text(pdf_path)
            print(f"    Text: {sum(len(v) for v in sections.values())} chars total")
        except Exception as e:
            print(f"    ERROR: {e}")
            return None

        # Step 2: Build prompts
        print("  [2/3] Building prompts...")
        few_shot = self.few_shot.get_few_shot_examples(doi, n=2)
        system_prompt = ExtractionPrompts.build_system_prompt(few_shot)
        extraction_prompt = ExtractionPrompts.build_extraction_prompt(sections)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": extraction_prompt}
        ]

        # Step 3: Call LLM
        print("  [3/3] Calling DeepSeek V4 API...")
        token_count = len(system_prompt) // 4 + len(extraction_prompt) // 4
        print(f"    ~{token_count} tokens in prompt")

        result = self.client.chat(messages)
        if not result:
            print("    API call failed!")
            return None

        usage = result.get('usage', {})
        print(f"    Tokens: {usage.get('prompt_tokens')} in, {usage.get('completion_tokens')} out")

        extracted = self.client.extract_json(result)
        if not extracted:
            print("    Failed to parse JSON from response!")
            raw = result['choices'][0]['message']['content']
            debug_path = f"_llm_debug_p{paper_id}.txt"
            with open(debug_path, 'w', encoding='utf-8') as f:
                f.write(raw)
            print(f"    Raw response saved to {debug_path}")
            return None

        # Step 3.5: Optional XPS pass
        full_text = sections.get("full", "")
        has_xps = bool(re.search(r'\bXPS\b|Ni\s*2p|Ni\s*2p3', full_text, re.IGNORECASE))
        has_ni0_ratio = any(c.get('characterization', {}).get('Ni0_ratio_pct') is not None
                           for c in extracted.get('catalysts', []))
        if has_xps and not has_ni0_ratio:
            print("  [3.5] XPS pass: looking for Ni0 ratios...")
            xps_prompt = ExtractionPrompts.build_xps_focus_prompt(sections)
            xps_messages = [
                {"role": "system", "content": "You extract XPS data from catalysis papers. Return ONLY valid JSON."},
                {"role": "user", "content": xps_prompt}
            ]
            time.sleep(1)  # Brief rate limit gap
            xps_result = self.client.chat(xps_messages)
            if xps_result:
                xps_data = self.client.extract_json(xps_result)
                if xps_data:
                    xps_list = xps_data.get('xps_data', [])
                    print(f"    XPS pass: {len(xps_list)} records found")
                    # Merge XPS data into main extraction
                    for xps in xps_list:
                        xname = xps.get('catalyst_name', '')
                        for cat in extracted.get('catalysts', []):
                            cname = cat.get('catalyst_info', {}).get('sample_name', '')
                            if xname.lower() in cname.lower() or cname.lower() in xname.lower():
                                char = cat.get('characterization') or {}
                                for key in ['Ni0_ratio_pct', 'degree_of_reduction_pct']:
                                    if xps.get(key) is not None and char.get(key) is None:
                                        char[key] = xps[key]
                                cat['characterization'] = char
                    usage['xps_completion_tokens'] = xps_result.get('usage', {}).get('completion_tokens', 0)

        # Step 4: Organize results
        paper_result = {
            "paper_id": paper_id,
            "doi": doi,
            "pdf": os.path.basename(pdf_path),
            "extraction_timestamp": datetime.now().isoformat(),
            "llm_model": DEEPSEEK_MODEL,
            "usage": usage,
            "extracted": extracted,
            "raw_response": result['choices'][0]['message']['content'][:200]
        }

        n_catalysts = len(extracted.get('catalysts', []))
        n_perf = sum(len(c.get('performance_data', [])) for c in extracted.get('catalysts', []))
        print(f"    Extracted: {n_catalysts} catalysts, {n_perf} performance records")

        self.results[paper_id] = paper_result
        self.stats['papers_processed'] += 1
        self.stats['total_catalysts'] += n_catalysts
        self.stats['total_performance'] += n_perf

        return paper_result

    def run_batch(self, paper_ids, pdf_map, max_papers=None):
        """Run extraction on multiple papers."""
        processed = 0
        for pid in paper_ids:
            if max_papers and processed >= max_papers:
                break

            pid_str = str(pid)
            if pid_str not in pdf_map:
                print(f"Paper #{pid}: No PDF mapping, skipping")
                continue

            mapping = pdf_map[pid_str]
            pdf_path = mapping['pdf_path']
            doi = mapping['doi']

            if not os.path.exists(pdf_path):
                print(f"Paper #{pid}: PDF not found: {pdf_path}")
                continue

            try:
                self.extract_paper(pdf_path, pid, doi)
                processed += 1
                # Rate limiting: 3s between calls
                time.sleep(3)
            except Exception as e:
                print(f"Paper #{pid}: ERROR: {e}")
                traceback.print_exc()

        return self.results

    def save_results(self, filename=None):
        """Save all results to JSON."""
        if filename is None:
            filename = f"llm_extraction_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        output = {
            "pipeline": "LLM Extraction v1.0",
            "model": DEEPSEEK_MODEL,
            "timestamp": datetime.now().isoformat(),
            "stats": dict(self.stats),
            "papers": {}
        }

        for pid, result in self.results.items():
            output["papers"][str(pid)] = {
                "paper_id": result["paper_id"],
                "doi": result["doi"],
                "pdf": result["pdf"],
                "catalysts": result["extracted"].get("catalysts", []),
                "metadata": result["extracted"].get("paper_metadata", {}),
            }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        print(f"\nResults saved to: {filename}")
        return filename


# =============================================================================
# 7. COMPARISON & VALIDATION
# =============================================================================

class LLMResultValidator:
    """Validate LLM extraction against ground truth."""

    def __init__(self, data_xlsx):
        self.gt = pd.read_excel(data_xlsx)
        self.gt_by_doi = {doi: group for doi, group in self.gt.groupby('DOI')}

    def validate_paper(self, paper_id, doi, llm_extracted):
        """Compare LLM results with ground truth for one paper."""
        if doi not in self.gt_by_doi:
            return {"error": "DOI not in ground truth"}

        gt = self.gt_by_doi[doi]
        catalysts = llm_extracted.get("catalysts", [])

        results = {
            "paper_id": paper_id,
            "gt_records": len(gt),
            "llm_catalysts": len(catalysts),
            "gt_catalysts": gt['Sample'].nunique(),
            "field_comparisons": {},
        }

        # Compare catalyst names
        gt_names = set(gt['Sample'].dropna().unique())
        llm_names = set()
        for cat in catalysts:
            name = cat.get("catalyst_info", {}).get("sample_name", "")
            if name:
                llm_names.add(name)

        # Match catalyst names
        matches = []
        for lname in llm_names:
            for gname in gt_names:
                if lname.lower() in gname.lower() or gname.lower() in lname.lower():
                    matches.append((lname, gname))

        results["catalyst_name_matches"] = len(matches)
        results["catalyst_name_match_rate"] = len(matches) / max(len(llm_names), 1)

        # Field completeness check
        total_fields = 0
        filled_fields = 0
        for cat in catalysts:
            for category in ['catalyst_info', 'synthesis_conditions',
                             'characterization', 'reaction_conditions']:
                category_data = cat.get(category) or {}
                for field, value in category_data.items():
                    total_fields += 1
                    if value is not None:
                        filled_fields += 1

        results["field_completeness"] = filled_fields / max(total_fields, 1)

        return results


# =============================================================================
# 9. POST-PROCESSING NORMALIZATION
# =============================================================================

SUPPORT_NORMALIZATION = {
    'ceo2': 'CeO2', 'ce0.9pr0.1o2': 'CeO2', 'ce0.8pr0.2o2': 'CeO2',
    'ce0.9zr0.1o2': 'CeO2', 'ce0.8zr0.2o2': 'CeO2',
    'al2o3': 'Al2O3', 'gamma-al2o3': 'Al2O3', 'α-al2o3': 'Al2O3',
    'sio2': 'SiO2', 'sba-15': 'SiO2', 'mcm-41': 'SiO2', 'kit-6': 'SiO2',
    'zro2': 'ZrO2', 'tio2': 'TiO2', 'y2o3': 'Y2O3', 'mgo': 'MgO',
    'la2o3': 'La2O3', 'fe2o3': 'Fe2O3', 'co3o4': 'Co3O4',
}

def normalize_support(name):
    if not name or not isinstance(name, str):
        return name
    clean = name.lower().strip().replace('-', '').replace(' ', '')
    for key, val in SUPPORT_NORMALIZATION.items():
        if clean == key or key in clean:
            return val
    return name
