# -*- coding: utf-8 -*-
"""Output contract for the extraction agent.

The contract mirrors the paper's data model: every record carries its source
channel, evidence tier and provenance, not just a value.
"""

SCHEMA_VERSION = '1.1'

RECORD_REQUIRED = (
    'catalyst', 'metric', 'temperature_c', 'value_percent',
    'page', 'source', 'channel', 'tier', 'confidence',
)
MANIFEST_REQUIRED = (
    'schema_version', 'created', 'input', 'config', 'stages', 'totals', 'outputs',
)

CHANNELS = ('text', 'table', 'vision', 'merged')
TIERS = ('core', 'coverage')
SOURCES = ('text', 'k3_fulltext', 'doubao_lite', 'vision_table',
           'vision', 'merged')


def validate_record(rec):
    missing = [k for k in RECORD_REQUIRED if k not in rec or rec[k] in (None, '')]
    if missing:
        raise ValueError(f'record missing {missing}: {rec}')
    if rec['source'] not in SOURCES:
        raise ValueError(f"bad source {rec['source']!r}")
    if rec['channel'] not in CHANNELS:
        raise ValueError(f"bad channel {rec['channel']!r}")
    if rec['tier'] not in TIERS:
        raise ValueError(f"bad tier {rec['tier']!r}")
    return rec


def validate_manifest(m):
    missing = [k for k in MANIFEST_REQUIRED if k not in m]
    if missing:
        raise ValueError(f'manifest missing {missing}')
    if not isinstance(m['stages'], list) or not m['stages']:
        raise ValueError('manifest.stages must be a non-empty list')
    names = [s.get('name') for s in m['stages']]
    for required in ('ingest', 'vision'):
        if required not in names:
            raise ValueError(f'missing stage {required} in manifest')
    return m
