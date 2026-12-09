#!/usr/bin/env python3
"""Check complete native photo inference against frozen reference and history."""
import argparse,hashlib,json,subprocess,os
from pathlib import Path


def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('reference','inventory','executable','models','output'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--limit',type=int)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 config=json.loads(Path('native/comparison.json').read_text())
 rows={r['sha256']:r for r in json.loads(a.inventory.read_text())['photos']}
 fixtures=json.loads((a.reference/'reference.json').read_text())['fixtures']
 if a.limit:fixtures=fixtures[:a.limit]
 report={'allocator':'mmap' if os.environ.get('SWIMMABLE_MMAP') else 'default','executable_sha256':hashlib.sha256(a.executable.read_bytes()).hexdigest(),'passed':True,'cases':[]}
 for fixture in fixtures:
  key=fixture['id'];directory=a.output/key;directory.mkdir();target=directory/'input.jpg'
  proc=subprocess.run([str(a.executable),str(a.models),rows[key]['raw_local_path'],str(target)],text=True,capture_output=True,timeout=300)
  (directory/'stderr.txt').write_text(proc.stderr)
  expected=fixture['runs'][0];case={'id':key,'passed':True,'errors':[]}
  try:
   actual=json.loads(proc.stdout);case['actual']=actual
   if actual['state']!=expected['state']:case['errors'].append('state')
   if expected['state']=='ok':
    if proc.returncode:case['errors'].append('exit')
    value=actual['result']['waviness'];reference=expected['result']['waviness'];t=config['float_tensors']['regressor-output-scores.npy']
    case['reference_error']=abs(value-reference)
    if not 0<=value<=1 or case['reference_error']>t['atol']+t['rtol']*abs(reference):case['errors'].append('reference_score')
    if fixture['historical_score']:
     historical=float(fixture['historical_score']);t=config['historical_score'];case['history_error']=abs(value-historical)
     if case['history_error']>t['atol']+t['rtol']*abs(historical):case['errors'].append('historical_score')
    if target.read_bytes()!=(a.reference/key/'0/model-input.jpg').read_bytes():case['errors'].append('jpeg')
  except Exception as error:case['errors'].append(str(error))
  case['passed']=not case['errors'];report['passed'] &= case['passed'];report['cases'].append(case)
  (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(case),flush=True)
 raise SystemExit(0 if report['passed'] and report['cases'] else 1)


if __name__=='__main__':main()
