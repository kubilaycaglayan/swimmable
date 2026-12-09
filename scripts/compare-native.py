#!/usr/bin/env python3
"""Compare captured pipeline directories, reporting the first divergent stage."""
import argparse
import json
from pathlib import Path
import numpy as np

STAGES = ['source.npy', 'segmenter-input-pixel_values.npy', 'segmenter-output-water_mask.npy',
          'water_448.npy', 'water_224.npy', 'selected', 'x0', 'y0', 'x1', 'y1',
          'resized_width', 'resized_height', 'offset_x', 'offset_y', 'final_mask.npy',
          'canvas.npy', 'model-input.jpg', 'regressor-input-images.npy',
          'regressor-output-scores.npy', 'state']


def compare(expected, actual, config):
    left = json.loads((expected / 'capture.json').read_text())
    right = json.loads((actual / 'capture.json').read_text())
    report = {'passed': True, 'first_divergence': None, 'stages': {}}
    required = set(STAGES) if left.get('state') == 'ok' else {'state'}
    for stage in STAGES:
        if stage.endswith('.npy'):
            a, b = expected / stage, actual / stage
            if not a.exists() and not b.exists() and stage not in required:
                continue
            detail = {'passed': False}
            if a.exists() and b.exists():
                x, y = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
                detail.update(expected_shape=list(x.shape), actual_shape=list(y.shape), expected_dtype=str(x.dtype), actual_dtype=str(y.dtype))
                if x.shape == y.shape and x.dtype == y.dtype:
                    tolerance = config['float_tensors'].get(stage)
                    if tolerance and np.issubdtype(x.dtype, np.floating):
                        absolute = np.abs(x.astype(np.float64) - y.astype(np.float64))
                        relative = absolute / np.maximum(np.abs(x.astype(np.float64)), config['relative_denominator_floor'])
                        detail['passed'] = bool(np.isfinite(x).all() and np.isfinite(y).all() and np.all(absolute <= tolerance['atol'] + tolerance['rtol'] * np.abs(x)))
                        for name, errors in [('absolute', absolute), ('relative', relative)]:
                            detail[name] = dict(zip(('median', 'p99', 'maximum'), [float(v) for v in np.quantile(errors, [0.5, 0.99, 1])]))
                    else:
                        detail['passed'] = bool(np.array_equal(x, y))
        elif stage.endswith('.jpg'):
            a, b = expected / stage, actual / stage
            if not a.exists() and not b.exists() and stage not in required:
                continue
            detail = {'passed': a.exists() and b.exists() and a.read_bytes() == b.read_bytes()}
        else:
            if stage not in left and stage not in right and stage not in required:
                continue
            detail = {'passed': stage in left and stage in right and left[stage] == right[stage]}
        report['stages'][stage] = detail
        if not detail['passed']:
            report['passed'] = False
            if report['first_divergence'] is None:
                report['first_divergence'] = stage
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected', type=Path)
    parser.add_argument('actual', type=Path)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.expected, args.actual, json.loads(args.config.read_text()))
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
