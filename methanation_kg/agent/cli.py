# -*- coding: utf-8 -*-
"""CLI: paper.pdf -> records.jsonl / curves.csv / qa.json / manifest.json."""
import argparse
import glob
import os
import sys

from . import stages
from .contract import validate_manifest, validate_record

sys.stdout.reconfigure(encoding='utf-8')


def _run_one(pdf, out_dir, args):
    meta = stages.ingest(pdf, dpi=args.dpi)
    log = [{'name': 'ingest', 'status': 'ok', 'elapsed_s': meta['elapsed_s'],
            'note': ''}]
    records, qa = [], {}

    if args.dry_run:
        for name in ('vision', 'text', 'verify', 'reread'):
            log.append({'name': name, 'status': 'skipped', 'elapsed_s': 0.0,
                        'note': 'dry run'})
    else:
        vis = {'records': [], 'qa': {}, 'stage': {'name': 'vision',
                                                  'status': 'skipped',
                                                  'elapsed_s': 0.0,
                                                  'note': 'disabled'}}
        if getattr(args, 'reuse_vision', None):
            vis = stages.reuse_vision(args.reuse_vision)
        elif not args.no_vision:
            vis = stages.run_vision(pdf, out_dir, dpi=args.dpi,
                                    max_pages=args.max_pages, pages=args.pages)
        txt = {'records': [], 'qa': {}, 'stage': {'name': 'text',
                                                  'status': 'skipped',
                                                  'elapsed_s': 0.0,
                                                  'note': 'disabled'}}
        if not args.no_text:
            txt = stages.run_text(pdf, meta, paper_id=args.paper_id, doi=args.doi)
        records = stages.merge_records(vis['records'], txt['records'])
        qa = vis['qa']
        ver = stages.verify(records, qa)
        qa.update(ver['verification'])
        rr = stages.reread(records, qa, enabled=args.reread, pdf=pdf,
                           out_dir=out_dir, dpi=args.dpi)
        log += [vis['stage'], txt['stage'], ver['stage'], rr['stage']]

    for r in records:
        validate_record(r)
    config = {'dpi': args.dpi, 'vision': not args.no_vision,
              'text': not args.no_text, 'legend': not args.no_vision,
              'pages': args.pages or 'auto', 'max_pages': args.max_pages,
              'reread': args.reread}
    manifest = stages.export(out_dir, records, meta, qa, log, config)
    validate_manifest(manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(prog='methanation-agent')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('extract', help='extract one paper or a directory')
    ex.add_argument('pdf', nargs='?', default=None)
    ex.add_argument('--batch', default=None, help='directory of PDFs')
    ex.add_argument('-o', '--out', required=True)
    ex.add_argument('--dpi', type=int, default=300)
    ex.add_argument('--pages', default='')
    ex.add_argument('--max-pages', type=int, default=0)
    ex.add_argument('--paper-id', type=int, default=0)
    ex.add_argument('--doi', default=None)
    ex.add_argument('--no-vision', action='store_true')
    ex.add_argument('--reuse-vision', default=None,
                    help='reuse an existing extract_one output directory')
    ex.add_argument('--no-text', action='store_true')
    ex.add_argument('--reread', action='store_true')
    ex.add_argument('--dry-run', action='store_true',
                    help='validate the contract without API calls')
    args = ap.parse_args(argv)

    if not args.batch and not args.pdf:
        ap.error('give a PDF or --batch DIR')

    if args.batch:
        pdfs = sorted(glob.glob(os.path.join(args.batch, '*.pdf')))
        failed = 0
        for pdf in pdfs:
            stem = os.path.splitext(os.path.basename(pdf))[0][:80]
            out = os.path.join(args.out, stem)
            m = _run_one(pdf, out, args)
            bad = [s['name'] for s in m['stages'] if s['status'] == 'failed']
            failed += bool(bad)
            print(f"{stem}: records={m['totals']['records']} "
                  f"series={m['totals']['series']} failed={bad or '-'}")
        return 2 if failed else 0

    manifest = _run_one(args.pdf, args.out, args)
    print(f"records={manifest['totals']['records']} "
          f"series={manifest['totals']['series']} out={args.out}")
    bad = [s['name'] for s in manifest['stages'] if s['status'] == 'failed']
    return 2 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
