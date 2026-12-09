#!/usr/bin/env python3
"""Profile warmed native requests with detailed opt-in C++ stage timings."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def summary(values):
    values = sorted(values)
    return {'median': statistics.median(values), 'min': values[0], 'max': values[-1],
            'p90': values[int(.9 * (len(values) - 1))]}


def parse_trace(lines):
    requests, current = [], None
    for line in lines:
        if line == 'latency request_begin':
            if current is not None:
                raise ValueError('nested request trace')
            current = {}
        elif line == 'latency request_end':
            if current is None:
                raise ValueError('unpaired request end')
            requests.append(current)
            current = None
        elif line.startswith('latency ') and current is not None:
            parts = line.split()
            if len(parts) != 4 or not parts[2].startswith('wall_ms=') or not parts[3].startswith('cpu_ms='):
                raise ValueError(f'invalid trace: {line}')
            stage = parts[1]
            if stage in current:
                ordinal = 2
                while f'{stage}#{ordinal}' in current:
                    ordinal += 1
                stage = f'{stage}#{ordinal}'
            current[stage] = {'wall_ms': float(parts[2][8:]), 'cpu_ms': float(parts[3][7:])}
    if current is not None:
        raise ValueError('unfinished request trace')
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--photo-sha256', required=True)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--alternate-diagnostics', action='store_true')
    parser.add_argument('--no-profile', action='store_true')
    args = parser.parse_args()
    if args.count < 1 or args.warmup < 0:
        parser.error('count must be positive and warmup nonnegative')
    fixture = next((row for row in json.loads(args.inventory.read_text())['photos']
                    if row['sha256'] == args.photo_sha256), None)
    if fixture is None:
        parser.error('photo not found in inventory')
    args.output.mkdir(parents=True, exist_ok=False)
    stderr_lines = []
    env = {**os.environ, 'SWIMMABLE_MMAP': '1'}
    if args.no_profile:
        env.pop('SWIMMABLE_PROFILE_LATENCY', None)
    else:
        env['SWIMMABLE_PROFILE_LATENCY'] = '1'
    process = subprocess.Popen([str(args.executable.resolve()), str(args.models.resolve())],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, bufsize=1, env=env)

    def drain():
        for line in process.stderr:
            stderr_lines.append(line.rstrip('\n'))

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    cases = []
    try:
        ready = json.loads(process.stdout.readline())
        if ready != {'version': 1, 'type': 'ready', 'runtime': 'ncnn'}:
            raise RuntimeError(f'native readiness failed: {ready}')
        for index in range(args.count + args.warmup):
            folder = args.output / f'{index:03d}'
            folder.mkdir()
            request_id = uuid.uuid4().hex
            diagnostics = args.diagnostics or (args.alternate_diagnostics and index % 2 == 0)
            request = {'version': 1, 'type': 'predict', 'id': request_id,
                       'original': fixture['raw_local_path'],
                       'model_input': str(folder / 'model-input.jpg'),
                       'diagnostics': str(folder / 'diagnostics') if diagnostics else None}
            start = time.perf_counter()
            process.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
            process.stdin.flush()
            response = json.loads(process.stdout.readline())
            duration_ms = (time.perf_counter() - start) * 1000
            if response.get('id') != request_id or response.get('state') != 'ok':
                raise RuntimeError(f'native response failed: {response}')
            cases.append({'warmup': index < args.warmup, 'diagnostics': diagnostics, 'wall_ms': duration_ms,
                          'waviness': response['result']['waviness'],
                          'model_input_sha256': digest(folder / 'model-input.jpg')})
    finally:
        if process.stdin:
            process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        reader.join(timeout=10)
    if not args.no_profile:
        traces = parse_trace(stderr_lines)
        if len(traces) != len(cases):
            raise RuntimeError(f'trace count {len(traces)} differs from case count {len(cases)}')
        for case, trace in zip(cases, traces):
            case['stages'] = trace
    measured = [case for case in cases if not case['warmup']]
    if len({case['model_input_sha256'] for case in measured}) != 1 or len({case['waviness'] for case in measured}) != 1:
        raise RuntimeError('repeated predictions changed output')
    def summarize_group(group):
        stages = sorted(set.intersection(*(set(case['stages']) for case in group))) if not args.no_profile else []
        return {'count': len(group), 'wall_ms': summary([case['wall_ms'] for case in group]),
                'stage_ms': {stage: {metric: summary([case['stages'][stage][metric] for case in group])
                                     for metric in ('wall_ms', 'cpu_ms')} for stage in stages}}
    groups = {label: summarize_group([case for case in measured if case['diagnostics'] == enabled])
              for label, enabled in (('diagnostics_on', True), ('diagnostics_off', False))
              if any(case['diagnostics'] == enabled for case in measured)}
    report = {
        'fixture_sha256': fixture['sha256'], 'format': fixture.get('format'),
        'dimensions': [fixture.get('width'), fixture.get('height')],
        'executable_sha256': digest(args.executable),
        'manifest_sha256': digest(args.models / 'manifest.json'),
        'diagnostics': args.diagnostics, 'alternate_diagnostics': args.alternate_diagnostics,
        'profile_enabled': not args.no_profile, 'warmup': args.warmup, 'count': args.count,
        'groups': groups,
        'score': measured[0]['waviness'], 'model_input_sha256': measured[0]['model_input_sha256'],
        'cases': cases,
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'stderr.txt').write_text('\n'.join(stderr_lines) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}, indent=2))


if __name__ == '__main__':
    main()
