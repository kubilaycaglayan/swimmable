#!/usr/bin/env python3
"""Generate Python crop goldens or verify them with the standalone C++ probe."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--probe',type=Path)
    args=p.parse_args()
    if args.probe:
        cases=json.loads((args.directory/'cases.json').read_text())
        for case in cases:
            result=json.loads(subprocess.check_output([str(args.probe),str(args.directory/(case['id']+'-water')),str(args.directory/(case['id']+'-black'))]))
            if result!=case['expected']:
                raise AssertionError({'case':case['id'],'expected':case['expected'],'actual':result})
        print(f'{len(cases)} exact synthetic crop comparisons passed')
        return
    # Match production initialization order, including runtime shared libraries.
    from backend.inference_service import load_runtime
    root = Path(__file__).resolve().parents[1]
    runtime = load_runtime(root / '.private/model-fast-v2.2/regressor-fast-v2.2.onnx',
                           root / '.private/model-fast-v2.2/segformer-b0-step1-448.onnx', 4, 'cpu')
    from backend.crop_selector import select_crop
    args.directory.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(87031);cases=[]
    def add(name,water,black):
        water.astype(np.uint8).tofile(args.directory/(name+'-water'))
        black.astype(np.uint8).tofile(args.directory/(name+'-black'))
        cases.append({'id':name,'expected':select_crop(water,black)})
    empty=np.zeros((224,224),dtype=bool);full=~empty
    add('empty',empty,empty);add('full',full,empty);add('full-black',full,full)
    for n in [1,31,32,33,255,256,257]:
        water=empty.copy();water[-8:,:].flat[:n]=True;add(f'sparse-{n}',water,empty)
    for width in [7,8,9,55,56,57,111,112,113,223,224]:
        water=empty.copy();water[70:,0:width]=True
        add(f'boundary-{width}',water,empty)
        black=empty.copy();black[:,::2]=True;add(f'black-stripes-{width}',water,black)
    for i in range(32):
        water=rng.random((224,224))<(0.02+i*.025)
        black=rng.random((224,224))<.15
        add(f'random-{i}',water,black)
    (args.directory/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    print(f'Generated {len(cases)} cases')


if __name__=='__main__':
    main()
