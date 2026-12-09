#!/usr/bin/env python3
"""Capture the unmodified production pipeline in an isolated CPU process.

Run in the pinned worker image, with repository mounted at /app and a fresh
private output directory. Python tracing is for golden capture, never timing.
"""
import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import inference_service as reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=ROOT / '.private/model-fast-v2.2')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 2:
        parser.error('use a fresh output directory and at least two repeats')
    import cv2
    import numpy as np
    from PIL import features
    from pillow_heif import register_heif_opener
    register_heif_opener()
    cv2.setNumThreads(4)
    args.output.mkdir(parents=True)
    _, regressor, segmenter, device = reference.load_runtime(
        args.models / 'regressor-fast-v2.2.onnx',
        args.models / 'segformer-b0-step1-448.onnx', 4, 'cpu')
    inventory = json.loads(args.inventory.read_text())
    fixtures = [r for r in inventory['photos'] if
                (r['model_version'] == 'fast-v2.2:a1a8f655' and
                 r['preprocessing_version'] == 'fast-v2.2-coordinate:96410800') or r['error_code'] == 'no_water']
    if args.limit:
        fixtures = fixtures[:args.limit]
    metadata = dict(device=device, python=platform.python_version(),
                    packages={p: importlib.metadata.version(p) for p in
                              ('numpy', 'numba', 'onnxruntime-gpu', 'Pillow', 'pillow-heif', 'opencv-python-headless')},
                    codecs={f: features.version(f) for f in features.get_supported()},
                    source_sha256={p: reference.sha256(ROOT / p) for p in
                                   ('backend/inference_service.py', 'backend/crop_selector.py')},
                    inventory_sha256=reference.sha256(args.inventory), fixtures=[])
    class CaptureSession:
        def __init__(self, session, directory, prefix):
            self.session, self.directory, self.prefix = session, directory, prefix
        def run(self, names, inputs):
            result = self.session.run(names, inputs)
            for name, value in inputs.items():
                np.save(self.directory / (self.prefix + '-input-' + name + '.npy'), value)
            for name, value in zip(names, result):
                np.save(self.directory / (self.prefix + '-output-' + name + '.npy'), value)
            return result
    array_names = ('source', 'water_448', 'water_224', 'canvas', 'final_mask', 'model_tensor')
    scalar_names = ('selected', 'x0', 'y0', 'x1', 'y1', 'resized_width', 'resized_height', 'offset_x', 'offset_y')
    for row in fixtures:
        original = ROOT / row['raw_local_path']
        if reference.sha256(original) != row['sha256']:
            raise ValueError('Original changed since inventory')
        fixture = dict(id=row['sha256'], historical_score=row['waviness'], historical_error=row['error_code'], runs=[])
        for repeat in range(args.repeats):
            directory = args.output / row['sha256'] / str(repeat)
            directory.mkdir(parents=True)
            captured = {}
            def trace(frame, event, arg):
                if frame.f_code is reference.predict_photo.__code__ and event == 'return':
                    for name in array_names:
                        if name in frame.f_locals:
                            np.save(directory / (name + '.npy'), frame.f_locals[name])
                    for name in scalar_names:
                        if name in frame.f_locals:
                            captured[name] = frame.f_locals[name]
                return trace
            sys.settrace(trace)
            try:
                result = reference.predict_photo(original, directory / 'model-input.jpg', directory / 'diagnostics',
                         CaptureSession(regressor, directory, 'regressor'), CaptureSession(segmenter, directory, 'segmenter'))
                state = 'ok'
            except reference.PreprocessingError:
                state, result = 'no_water', None
            except Exception as error:
                state, result = 'inference_failed', None
                captured['exception'] = type(error).__name__ + ': ' + str(error)
            finally:
                sys.settrace(None)
            captured.update(state=state, result=result)
            captured['artifacts'] = {str(p.relative_to(directory)): reference.sha256(p) for p in directory.rglob('*') if p.is_file()}
            (directory / 'capture.json').write_text(json.dumps(captured, indent=2) + '\n')
            fixture['runs'].append(captured)
        fixture['repeat_artifacts_exact'] = all(r['artifacts'] == fixture['runs'][0]['artifacts'] for r in fixture['runs'])
        metadata['fixtures'].append(fixture)
        (args.output / 'reference.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(json.dumps(dict(id=fixture['id'], state=state, repeats_exact=fixture['repeat_artifacts_exact'])), flush=True)


if __name__ == '__main__':
    main()
