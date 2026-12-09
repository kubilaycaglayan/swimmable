#!/usr/bin/env python3
"""Rehash private migration fixtures without changing historical expectations."""
import argparse
import collections
import hashlib
import json
import pathlib
import platform
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=pathlib.Path, default=ROOT / '.private/migration-baseline/manifest.json')
    parser.add_argument('--output', type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; use a fresh path')
    original = json.loads(args.manifest.read_text())
    records = []
    for row in original['photos']:
        record = dict(row)
        for field, label in [('raw_local_path', 'raw'), ('model_input_local_path', 'model_input')]:
            path = ROOT / row[field] if row.get(field) else None
            exists = path is not None and path.is_file()
            record[label + '_exists'] = exists
            record[label + '_sha256'] = digest(path) if exists else None
        record['raw_hash_matches'] = record['raw_sha256'] == row['sha256']
        records.append(record)
    primary = [r for r in records if r['model_version'] == 'fast-v2.2:a1a8f655' and r['preprocessing_version'] == 'fast-v2.2-coordinate:96410800']
    summary = dict(total=len(records), primary=len(primary),
                   originals_present=sum(r['raw_exists'] for r in records),
                   original_hash_matches=sum(r['raw_hash_matches'] for r in records),
                   primary_inputs_present=sum(r['model_input_exists'] for r in primary),
                   formats=dict(collections.Counter(r['format'] for r in records)))
    tools = {}
    for name in ('c++', 'cmake', 'ninja', 'pkg-config', 'python3'):
        executable = shutil.which(name)
        tools[name] = subprocess.run([executable, '--version'], text=True, capture_output=True).stdout.splitlines()[0] if executable else None
    models = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in (ROOT / '.private/model-fast-v2.2').glob('*.onnx')}
    report = dict(summary=summary, platform=platform.platform(), tools=tools, models=models,
                  source_manifest_sha256=digest(args.manifest), photos=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
        output.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'photos'}, indent=2))
    if summary['original_hash_matches'] != len(records) or summary['primary_inputs_present'] != len(primary):
        raise SystemExit('Fixture inventory is incomplete or originals changed')


if __name__ == '__main__':
    main()
