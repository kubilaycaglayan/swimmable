#!/usr/bin/env python3
"""Compare native preprocessing intermediates using the reference segmenter mask."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('reference','inventory','probe','output'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--limit',type=int)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 rows={r['sha256']:r for r in json.loads(a.inventory.read_text())['photos']}
 fixtures=json.loads((a.reference/'reference.json').read_text())['fixtures']
 if a.limit:fixtures=fixtures[:a.limit]
 results=[]
 for fixture in fixtures:
  key=fixture['id'];gold=a.reference/key/'0';source=Path(rows[key]['raw_local_path'])
  if not (gold/'water_448.npy').exists():continue
  directory=a.output/key;directory.mkdir();mask=directory/'mask.u8';np.load(gold/'water_448.npy').astype(np.uint8).tofile(mask)
  result=subprocess.run([str(a.probe),str(source),str(mask),str(directory)],text=True,capture_output=True)
  case={'id':key,'passed':result.returncode==0,'errors':[]}
  if result.returncode:case['errors'].append(result.stderr)
  else:
   actual=json.loads(result.stdout);expected=json.loads((gold/'capture.json').read_text())
   if actual['state']!=expected['state']:case['errors'].append('state')
   stages=[('source.u8','source.npy','uint8'),('segmentation.f32','segmenter-input-pixel_values.npy','float32'),('selector.u8','water_224.npy','uint8')]
   if expected['state']=='ok':
    stages.extend([('canvas.u8','canvas.npy','uint8'),('regression.f32','regressor-input-images.npy','float32')])
    for name,value in [('box',expected['selected'][0]),('fit',[expected[x] for x in ['resized_width','resized_height','offset_x','offset_y']]),('source_box',[expected[x] for x in ['x0','y0','x1','y1']])]:
     if actual.get(name)!=value:case['errors'].append(name)
    if (directory/'model-input.jpg').read_bytes()!=(gold/'model-input.jpg').read_bytes():case['errors'].append('jpeg-bytes')
   for out,ref,dtype in stages:
    x=np.fromfile(directory/out,dtype=dtype);y=np.load(gold/ref).reshape(-1)
    if not np.array_equal(x,y):case['errors'].append({'stage':out,'different':int(np.count_nonzero(x!=y)) if x.shape==y.shape else 'shape'})
  case['passed']=case['passed'] and not case['errors'];results.append(case)
  (a.output/'report.json').write_text(json.dumps({'passed':all(c['passed'] for c in results),'cases':results},indent=2)+'\n')
  print(json.dumps(case),flush=True)
 raise SystemExit(0 if results and all(c['passed'] for c in results) else 1)


if __name__=='__main__':main()
