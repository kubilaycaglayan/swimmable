#!/usr/bin/env python3
"""Convert pinned ONNX models to FP32 ncnn artifacts with a verified pnnx binary."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.inference_service import REGRESSOR_SHA256, SEGMENTER_SHA256


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--converter', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    lock = json.loads((ROOT / 'native/dependencies.json').read_text())
    if sha(args.converter) != lock['pnnx']['binary_sha256']:
        p.error('converter binary does not match dependency lock')
    if args.output.exists():
        p.error('output directory must be fresh')
    models = [('regressor-fast-v2.2', REGRESSOR_SHA256, 224), ('segformer-b0-step1-448', SEGMENTER_SHA256, 448)]
    for name, expected, _ in models:
        if sha(args.models / (name + '.onnx')) != expected:
            p.error('source model checksum mismatch: ' + name)
    args.output.mkdir(parents=True)
    manifest = {'schema_version': 1, 'dependencies': lock, 'models': []}
    for name, expected, size in models:
        source = args.output / (name + '.onnx')
        shutil.copyfile(args.models / source.name, source)
        command = [str(args.converter.resolve()), str(source.resolve()), f'inputshape=[1,3,{size},{size}]', 'fp16=0']
        with (args.output / (name + '.conversion.log')).open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        stem = name.replace('-', '_')
        param = args.output / (stem + '.ncnn.param')
        weights = args.output / (stem + '.ncnn.bin')
        lines = param.read_text().splitlines()
        layer_types = sorted({line.split()[0] for line in lines[2:] if line.strip()})
        manifest['models'].append({'source_sha256': expected, 'source_name': source.name,
            'param': param.name, 'param_sha256': sha(param), 'bin': weights.name, 'bin_sha256': sha(weights),
            'input': {'name': 'in0', 'shape': [1,3,size,size], 'dtype': 'float32'}, 'output_name': 'out0',
            'command': command, 'layer_types': layer_types,
            'custom_semantics': 'ClassArgMax over two channels; first index wins ties; uint8 0/1 represented exactly as float32' if size == 448 else None})
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
