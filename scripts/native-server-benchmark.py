#!/usr/bin/env python3
"""Run the warmed native worker with production diagnostics and sample its RSS."""
import argparse
import hashlib
import itertools
import json
import os
import statistics
import threading
import time
from pathlib import Path
from backend.native_inference_service import NativeInferenceService


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def memory(pid):
    values = {}
    for line in Path(f'/proc/{pid}/status').read_text().splitlines():
        if line.startswith(('VmRSS:', 'VmHWM:')):
            name, amount, _ = line.split()
            values[name[:-1]] = int(amount)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--executable', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--repeat-first', action='store_true')
    parser.add_argument('--photo-sha256')
    parser.add_argument('--minimum-duration-seconds', type=float, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inventory = json.loads(args.inventory.read_text())['photos']
    rows = [r for r in inventory if r['sha256'] == args.photo_sha256] if args.photo_sha256 else [r for r in inventory if r['model_version'] == 'fast-v2.2:a1a8f655'][:args.count]
    if not rows:
        parser.error('photo not found')
    if args.repeat_first:
        rows = [rows[0]] * args.count
    service = NativeInferenceService(args.executable, args.models)
    samples = []
    stopped = threading.Event()
    def sample():
        while not stopped.wait(.005):
            process = service.process
            if process and process.poll() is None:
                try:
                    child = memory(process.pid)
                    parent = memory(os.getpid())
                    samples.append({'time': time.monotonic(), **child,
                                    'supervisor_VmRSS': parent.get('VmRSS', 0),
                                    'combined_supervisor_native_VmRSS': child.get('VmRSS', 0) + parent.get('VmRSS', 0)})
                except (FileNotFoundError, ProcessLookupError):
                    pass
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    report = {'executable_sha256': sha(args.executable), 'manifest_sha256': sha(args.models / 'manifest.json'), 'cases': []}
    try:
        service.start()
        report['ready_memory_kib'] = memory(service.process.pid)
        benchmark_started = time.monotonic()
        sequence = itertools.cycle(rows) if args.minimum_duration_seconds else rows
        for index, row in enumerate(sequence):
            folder = args.output / f'{index:03d}-{row["sha256"]}'
            folder.mkdir()
            before = time.monotonic()
            state, result = service.predict(row['raw_local_path'], folder / 'model-input.jpg', folder / 'diagnostics')
            duration = time.monotonic() - before
            case = {'id': row['sha256'], 'state': state, 'result': result, 'duration_seconds': duration,
                    'memory_kib': memory(service.process.pid)}
            if state == 'ok':
                if row['model_version'] == 'fast-v2.2:a1a8f655':
                    case['history_error'] = abs(result['waviness'] - float(row['waviness']))
                golden = args.reference / row['sha256'] / '0/model-input.jpg'
                case['jpeg_match'] = (folder / 'model-input.jpg').read_bytes() == golden.read_bytes() if golden.exists() else None
                case['diagnostic_files'] = sorted(p.name for p in (folder / 'diagnostics').iterdir())
            report['cases'].append(case)
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            if args.minimum_duration_seconds and index + 1 >= len(rows) and time.monotonic() - benchmark_started >= args.minimum_duration_seconds:
                break
        report['prediction_window_seconds'] = time.monotonic() - benchmark_started
        report['idle_memory_kib'] = memory(service.process.pid)
    finally:
        stopped.set()
        thread.join()
        service.stop()
    report['sample_count'] = len(samples)
    report['sampled_peak_kib'] = max((s.get('VmRSS', 0) for s in samples), default=0)
    report['os_high_water_kib'] = max((s.get('VmHWM', 0) for s in samples), default=0)
    report['supervisor_sampled_peak_kib'] = max((s['supervisor_VmRSS'] for s in samples), default=0)
    report['combined_supervisor_native_sampled_peak_kib'] = max((s['combined_supervisor_native_VmRSS'] for s in samples), default=0)
    report['maximum_sampling_gap_seconds'] = max((b['time'] - a['time'] for a, b in zip(samples, samples[1:])), default=0)
    with (args.output / 'samples.jsonl').open('w') as sample_file:
        for sample in samples:
            sample_file.write(json.dumps(sample) + '\n')
    report['median_duration_seconds'] = statistics.median(c['duration_seconds'] for c in report['cases'])
    compared = [c['jpeg_match'] for c in report['cases'] if c.get('jpeg_match') is not None]
    report['all_jpegs_match'] = all(compared) if compared else None
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}))


if __name__ == '__main__':
    main()
