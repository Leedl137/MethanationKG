# -*- coding: utf-8 -*-
"""Stage implementations: ingest, vision, text, merge, verify, export.

Design follows the paper's closed loop, not a generic agent template:
page triage -> text/table and figure channels -> merge -> physical and
binding verification -> tiered export.
"""
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXTRACT_ONE = os.path.join(os.path.dirname(HERE), 'vision', 'extract_one.py')

RECORD_COLUMNS = ['catalyst', 'temperature_c', 'metric', 'value_percent',
                  'page', 'source', 'confidence', 'quality_flag', 'panel',
                  'series_id', 'curve_color']


def ingest(pdf, dpi=300):
    from pypdf import PdfReader
    t0 = time.time()
    h = hashlib.sha256()
    with open(pdf, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    pages = len(PdfReader(pdf).pages)
    return {'path': os.path.abspath(pdf), 'sha256': h.hexdigest(),
            'pages': pages, 'dpi': dpi,
            'elapsed_s': round(time.time() - t0, 2)}


def _run_extract_one(pdf, out_dir, dpi=300, max_pages=0, pages=''):
    env = dict(os.environ)
    env.setdefault('USE_YOLO_LEGEND', '1')
    cmd = [sys.executable, EXTRACT_ONE, pdf, '-o', out_dir, '--dpi', str(dpi)]
    if max_pages:
        cmd += ['--max-pages', str(max_pages)]
    if pages:
        cmd += ['--pages', pages]
    return subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(HERE)), env=env, capture_output=True,
                          text=True, encoding='utf-8', errors='replace')


def _read_vision_dir(out_dir):
    records = []
    rec_path = os.path.join(out_dir, 'records.csv')
    if os.path.exists(rec_path):
        with open(rec_path, encoding='utf-8-sig') as fh:
            for row in csv.DictReader(fh):
                rec = {k: row.get(k, '') for k in RECORD_COLUMNS}
                for k in ('temperature_c', 'value_percent'):
                    try:
                        rec[k] = float(rec[k])
                    except (TypeError, ValueError):
                        rec[k] = None
                rec['page'] = int(rec['page']) if str(rec['page']).isdigit() else 0
                rec.update(source='vision', channel='vision', tier='coverage',
                           page_status='figure')
                records.append(rec)
    qa = {}
    qa_path = os.path.join(out_dir, 'qa_report.json')
    if os.path.exists(qa_path):
        qa = json.load(open(qa_path, encoding='utf-8'))
    return records, qa


def run_vision(pdf, out_dir, dpi=300, max_pages=0, pages=''):
    t0 = time.time()
    proc = _run_extract_one(pdf, out_dir, dpi=dpi, max_pages=max_pages, pages=pages)
    status = 'ok' if proc.returncode == 0 else 'failed'
    records, qa = _read_vision_dir(out_dir)
    return {'records': records, 'qa': qa,
            'stage': {'name': 'vision', 'status': status,
                      'elapsed_s': round(time.time() - t0, 1),
                      'note': (proc.stderr or '')[-400:] if status != 'ok' else ''}}


def reuse_vision(src_dir):
    t0 = time.time()
    records, qa = _read_vision_dir(src_dir)
    return {'records': records, 'qa': qa,
            'stage': {'name': 'vision', 'status': 'ok',
                      'elapsed_s': round(time.time() - t0, 1),
                      'note': f'reused {len(records)} rows from {src_dir}'}}


def _perf_records(cat, doi, source='text', channel='text'):
    info = cat.get('catalyst_info') or {}
    name = (info.get('sample_name') or '').strip()
    out = []
    for p in cat.get('performance_data') or []:
        if not isinstance(p, dict):
            continue
        t = p.get('temperature_C')
        if t is None:
            continue
        try:
            t = float(t)
        except (TypeError, ValueError):
            continue
        for metric, key in (('co2_conversion', 'CO2_conversion_pct'),
                            ('ch4_selectivity', 'CH4_selectivity_pct')):
            v = p.get(key)
            if v is None:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            out.append({
                'catalyst': name, 'metric': metric, 'temperature_c': t,
                'value_percent': v, 'page': 0, 'page_status': 'section',
                'source': source, 'channel': channel, 'tier': 'core',
                'confidence': 'medium', 'quality_flag': '',
                'series_id': f'{name}|{metric}', 'panel': '', 'curve_color': '',
                'doi': doi or '',
            })
    return out


def _json_from_content(content):
    s = (content or '').strip()
    if s.startswith('```'):
        s = s.split('```')[1]
        if s.lstrip().lower().startswith('json'):
            s = s.lstrip()[4:]
    i, j = s.find('{'), s.rfind('}')
    if i < 0 or j <= i:
        return None
    return json.loads(s[i:j + 1])


def _chat_json(model, base_url, api_key, messages, max_tokens=4096):
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(model=model, messages=messages,
                                          temperature=0, max_tokens=max_tokens)
    return _json_from_content(resp.choices[0].message.content)


def _text_route(name, pdf, model, base_url, api_key):
    from methanation_kg.text.llm_extractor import ExtractionPrompts, extract_pdf_text
    sections = extract_pdf_text(pdf)
    messages = [
        {'role': 'system', 'content': ExtractionPrompts.build_system_prompt('')},
        {'role': 'user', 'content': ExtractionPrompts.build_extraction_prompt(sections)},
    ]
    data = _chat_json(model, base_url, api_key, messages)
    cats = (data or {}).get('catalysts') or []
    return cats


def run_text(pdf, meta, paper_id=0, doi=None):
    t0 = time.time()
    ark_key = os.environ.get('ARK_API_KEY')
    kimi_key = os.environ.get('KIMI_API_KEY')
    routes = []
    if kimi_key:
        routes.append(('k3_fulltext', 'k3', 'https://api.kimi.com/coding/v1', kimi_key))
    if ark_key:
        routes.append(('doubao_lite', 'doubao-1-5-lite-32k-250115',
                       os.environ.get('ARK_BASE_URL',
                                      'https://ark.cn-beijing.volces.com/api/v3'),
                       ark_key))
    if not routes:
        return {'records': [], 'qa': {},
                'stage': {'name': 'text', 'status': 'skipped', 'elapsed_s': 0.0,
                          'note': 'set KIMI_API_KEY and/or ARK_API_KEY to enable '
                                  'the text channel (k3, doubao-lite)'}}
    records, notes, failed = [], [], 0
    for label, model, base_url, key in routes:
        try:
            cats = _text_route(label, pdf, model, base_url, key)
            rows = []
            for cat in cats:
                rows += _perf_records(cat, doi, source=label, channel='text')
            records += rows
            notes.append(f'{label}: {len(rows)} rows')
        except Exception as exc:
            failed += 1
            notes.append(f'{label}: failed {type(exc).__name__}')
    status = 'ok' if records else ('failed' if failed else 'skipped')
    return {'records': records, 'qa': {},
            'stage': {'name': 'text', 'status': status,
                      'elapsed_s': round(time.time() - t0, 1),
                      'note': '; '.join(notes)[:400]}}


def merge_records(vision, text):
    seen, merged = set(), []
    for r in list(text) + list(vision):
        key = (r.get('catalyst'), r.get('temperature_c'),
               r.get('metric'), r.get('channel'))
        if key in seen:
            continue
        seen.add(key)
        merged.append(r)
    return merged


def verify(records, qa):
    t0 = time.time()
    flags = {}
    for r in records:
        for f in str(r.get('quality_flag') or '').split(';'):
            if f:
                flags[f] = flags.get(f, 0) + 1
    checks = (qa or {}).get('series_checks') or []
    suspect = [c.get('series_id') for c in checks
               if any('cv_vlm_mismatch' in f for f in c.get('flags', []))]
    agree = {}
    for r in records:
        if r.get('channel') != 'text':
            continue
        key = (r.get('catalyst'), r.get('temperature_c'), r.get('metric'))
        for v in records:
            if v.get('channel') != 'vision':
                continue
            if (v.get('catalyst'), v.get('temperature_c'), v.get('metric')) != key:
                continue
            try:
                agree.setdefault(key, []).append(
                    abs(float(r['value_percent']) - float(v['value_percent'])))
            except (TypeError, ValueError):
                pass
    diffs = [d for v in agree.values() for d in v]
    summary = {
        'physics_flags': flags,
        'series_checked': len(checks),
        'binding_suspect_series': len(suspect),
        'binding_suspect_ids': suspect,
        'text_vision_pairs': len(diffs),
        'text_vision_median_abs_diff': round(statistics.median(diffs), 2) if diffs else None,
        'elapsed_s': round(time.time() - t0, 1),
    }
    for r in records:
        if r.get('series_id') in suspect:
            r['needs_manual_review'] = True
    return {'verification': summary, 'stage': {'name': 'verify', 'status': 'ok',
                                               'elapsed_s': summary['elapsed_s'],
                                               'note': f'{len(suspect)} suspect series'}}


def reread(records, qa, enabled=False, pdf=None, out_dir=None, dpi=300):
    """On-demand re-read loop for pages carrying suspect or severely flagged series.

    Re-extracts only flagged pages at higher resolution (min 350 dpi, fresh VLM
    call) into `<out_dir>/reread/` and accepts a replacement series only when it
    strictly reduces mismatch/physics flags; unresolved series stay queued with
    `needs_manual_review = True`.
    """
    t0 = time.time()
    severe_tokens = ('eq_severe', 'R1_eq_severe', 'X_over100', 'S_over100', 'temp_implausible')
    suspect = [r for r in records if r.get('needs_manual_review')
               or any(tok in str(r.get('quality_flag') or '') for tok in severe_tokens)]
    if not enabled:
        return {'stage': {'name': 'reread', 'status': 'skipped', 'elapsed_s': 0.0,
                          'note': f'{len(suspect)} points queued for manual review'}}
    if not suspect:
        qa['reread'] = {'pages': [], 'resolved_series': 0, 'still_flagged': 0}
        return {'stage': {'name': 'reread', 'status': 'ok', 'elapsed_s': 0.0,
                          'note': '0 suspect points; no re-read needed'}}
    pages = sorted({int(r['page']) for r in suspect if str(r.get('page') or '').isdigit() and int(r['page']) > 0})
    if not pages or not pdf or not out_dir:
        qa['reread'] = {'pages': pages, 'resolved_series': 0, 'still_flagged': len(suspect)}
        return {'stage': {'name': 'reread', 'status': 'skipped', 'elapsed_s': round(time.time() - t0, 2),
                          'note': f'{len(suspect)} suspect points without page/pdf context; queued for review'}}
    rr_dir = os.path.join(out_dir, 'reread')
    os.makedirs(rr_dir, exist_ok=True)
    env = dict(os.environ)
    env.setdefault('USE_YOLO_LEGEND', '1')
    env['VLM_REFRESH'] = '1'
    rr_dpi = max(int(dpi or 300), 350)
    cmd = [sys.executable, EXTRACT_ONE, pdf, '-o', rr_dir, '--dpi', str(rr_dpi),
           '--pages', ','.join(str(p) for p in pages)]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding='utf-8', errors='replace')
    if proc.returncode != 0:
        qa['reread'] = {'pages': pages, 'status': 'failed', 'resolved_series': 0,
                        'still_flagged': len(suspect)}
        return {'stage': {'name': 'reread', 'status': 'failed', 'elapsed_s': round(time.time() - t0, 1),
                          'note': (proc.stderr or 'reread subprocess failed')[-300:]}}
    rr_recs, rr_qa = _read_vision_dir(rr_dir)
    rr_suspect_ids = {c.get('series_id') for c in (rr_qa.get('series_checks') or [])
                      if any('cv_vlm_mismatch' in f for f in c.get('flags', []))}
    # Group candidate replacements by (page, catalyst, metric)
    cand_by_key = {}
    for r in rr_recs:
        key = (r.get('page'), r.get('catalyst'), r.get('metric'))
        cand_by_key.setdefault(key, []).append(r)

    def _badness(rows):
        return sum(1 for x in rows if x.get('series_id') in rr_suspect_ids
                   or any(tok in str(x.get('quality_flag') or '') for tok in severe_tokens))

    resolved = 0
    for key, cand_rows in cand_by_key.items():
        orig_idx = [i for i, r in enumerate(records)
                    if (r.get('page'), r.get('catalyst'), r.get('metric')) == key
                    and r.get('channel') == 'vision']
        if not orig_idx:
            continue
        orig_rows = [records[i] for i in orig_idx]
        orig_bad = sum(1 for x in orig_rows if x.get('needs_manual_review')
                       or any(tok in str(x.get('quality_flag') or '') for tok in severe_tokens))
        if orig_bad == 0:
            continue
        if _badness(cand_rows) < orig_bad:
            for idx in sorted(orig_idx, reverse=True):
                records.pop(idx)
            for cr in cand_rows:
                cr['reread_accepted'] = True
                cr['needs_manual_review'] = cr.get('series_id') in rr_suspect_ids
                records.append(cr)
            resolved += 1

    still_flagged = sum(1 for r in records if r.get('needs_manual_review'))
    qa['reread'] = {'pages': pages, 'dpi': rr_dpi, 'resolved_series': resolved,
                    'still_flagged_points': still_flagged}
    return {'stage': {'name': 'reread', 'status': 'ok', 'elapsed_s': round(time.time() - t0, 1),
                      'note': f're-read {len(pages)} page(s); resolved {resolved} series, {still_flagged} pts queued'}}


def export(out_dir, records, meta, qa, stages, config=None):
    os.makedirs(out_dir, exist_ok=True)
    for r in records:
        r.setdefault('source', 'vision')
    with open(os.path.join(out_dir, 'records.jsonl'), 'w', encoding='utf-8') as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    series = {}
    for r in records:
        sid = r.get('series_id') or f"{r.get('catalyst')}|{r.get('metric')}"
        series.setdefault(sid, []).append(r)
    with open(os.path.join(out_dir, 'curves.csv'), 'w', encoding='utf-8', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['series_id', 'catalyst', 'metric', 'temperature_c',
                    'value_percent', 'page', 'channel', 'tier', 'confidence'])
        for sid, rows in series.items():
            for r in sorted(rows, key=lambda x: (x.get('temperature_c') or -1)):
                w.writerow([sid, r.get('catalyst'), r.get('metric'),
                            r.get('temperature_c'), r.get('value_percent'),
                            r.get('page'), r.get('channel'), r.get('tier'),
                            r.get('confidence')])
    json.dump(qa or {}, open(os.path.join(out_dir, 'qa.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    flagged = sum(1 for r in records if r.get('quality_flag'))
    review = sum(1 for r in records if r.get('needs_manual_review'))
    by_tier, by_channel = {}, {}
    for r in records:
        by_tier[r.get('tier', '?')] = by_tier.get(r.get('tier', '?'), 0) + 1
        by_channel[r.get('channel', '?')] = by_channel.get(r.get('channel', '?'), 0) + 1
    manifest = {
        'schema_version': '1.2',
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'input': meta,
        'config': config or {},
        'stages': stages,
        'totals': {'records': len(records), 'series': len(series),
                   'flagged': flagged, 'needs_review': review,
                   'by_tier': by_tier, 'by_channel': by_channel},
        'outputs': ['records.jsonl', 'curves.csv', 'qa.json', 'manifest.json'],
    }
    json.dump(manifest, open(os.path.join(out_dir, 'manifest.json'), 'w',
                             encoding='utf-8'), ensure_ascii=False, indent=1)
    return manifest
