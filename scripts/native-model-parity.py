#!/usr/bin/env python3
"""Run each captured model input in a fresh native process and compare outputs."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--models', required=True, type=Path)
    parser.add_argument('--probe', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=Path('native/comparison.json'))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be fresh')
    args.output.mkdir(parents=True)
    config = json.loads(args.config.read_text())
    fixtures = json.loads((args.reference / 'reference.json').read_text())['fixtures']
    if args.limit:
        fixtures = fixtures[:args.limit]
    report = {'probe_sha256': sha(args.probe), 'comparison_sha256': sha(args.config),
              'model_artifacts': {p.name: sha(p) for p in args.models.glob('*.ncnn.*')},
              'passed': True, 'cases': []}
    for fixture in fixtures:
        directory = args.reference / fixture['id'] / '0'
        for model, basename, input_name, output_name, size in [
            ('segmenter', 'segformer_b0_step1_448', 'pixel_values', 'water_mask', 448),
            ('regressor', 'regressor_fast_v2.2', 'images', 'scores', 224)]:
            source = directory / f'{model}-input-{input_name}.npy'
            if not source.exists():
                continue  # no-water fixtures do not call the regressor
            case_dir = args.output / fixture['id'] / model
            case_dir.mkdir(parents=True)
            x = np.load(source, allow_pickle=False)
            assert x.shape == (1, 3, size, size) and x.dtype == np.float32
            x.astype('<f4').tofile(case_dir / 'input.f32')
            command = [str(args.probe.resolve()), str(args.models / (basename + '.ncnn.param')),
                       str(args.models / (basename + '.ncnn.bin')), 'in0', 'out0',
                       str(size), str(size), '3', str(case_dir / 'input.f32'), str(case_dir / 'output.f32')]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=300)
            case = {'id': fixture['id'], 'model': model, 'passed': False, 'returncode': completed.returncode}
            (case_dir / 'stderr.txt').write_text(completed.stderr)
            if completed.returncode == 0:
                case['process'] = json.loads(completed.stdout)
                expected = np.load(directory / f'{model}-output-{output_name}.npy', allow_pickle=False).reshape(-1)
                actual = np.fromfile(case_dir / 'output.f32', dtype='<f4')
                if expected.shape == actual.shape and np.isfinite(actual).all():
                    absolute = np.abs(expected.astype(np.float64) - actual)
                    relative = absolute / np.maximum(np.abs(expected), config['relative_denominator_floor'])
                    case['max_absolute'] = float(absolute.max())
                    case['median_absolute'] = float(np.median(absolute))
                    case['p99_absolute'] = float(np.quantile(absolute, .99))
                    case['max_relative'] = float(relative.max())
                    if model == 'segmenter':
                        case['different_pixels'] = int(np.count_nonzero(expected != actual))
                        case['passed'] = case['different_pixels'] == 0
                    else:
                        tol = config['float_tensors']['regressor-output-scores.npy']
                        case['passed'] = bool(np.all(absolute <= tol['atol'] + tol['rtol'] * np.abs(expected)))
                else:
                    case['error'] = 'shape mismatch or nonfinite output'
            report['passed'] &= case['passed']
            report['cases'].append(case)
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(case), flush=True)
    raise SystemExit(0 if report['passed'] and report['cases'] else 1)


if __name__ == '__main__':
    main()
