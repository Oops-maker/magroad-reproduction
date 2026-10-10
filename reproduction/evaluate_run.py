"""Three native metric executions; never silently omit an image or a failure."""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from common import *

def evaluate(target,gt,ids,repeats=3):
    paths=ROOT/'wildroad_metrics/metrics'
    records=[]
    for repeat in range(repeats):
        output=target/f'metrics-repeat-{repeat+1}'
        output.mkdir(parents=True,exist_ok=False)
        for name,script in [('apls','compute_apls_parallel.py'),('topo','original_compute_topo_parallel.py')]:
            dest=output/name
            cmd=[sys.executable,str(paths/script),'--gt-dir',str(gt),'--prop-dir',str(target/'graph'),
                '--work-dir',str(dest),'--n-parallel',str(min(8,len(ids)))]
            cmd += ['--go-script','main.go'] if name=='apls' else ['--workers','1']
            env=os.environ.copy()
            env['GOFLAGS']='-mod=readonly'
            with (output/f'{name}.log').open('w') as log:
                subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            with (dest/'summary.csv').open() as f: rows=list(csv.DictReader(f))
            data=[r for r in rows if r['region_id'].removeprefix('data') in ids]
            if {r['region_id'].removeprefix('data') for r in data}!=set(ids) or len(data)!=len(ids):
                raise RuntimeError(f'Metric silently omitted/duplicated a scene: {name}')
            for row in data:
                if not all(math.isfinite(float(v)) for k,v in row.items() if k!='region_id'):
                    raise RuntimeError(f'Nonfinite metric: {row}')
        apls=json.loads((output/'apls/apls.json').read_text())
        topo=json.loads((output/'topo/topo.json').read_text())
        # Author wrappers exclude zero APLS and some F1 values. Preserve primary
        # numbers AND show the complete-manifest arithmetic mean transparently.
        a=apls['apls']
        prec,rec=topo['prec'],topo['recall']
        strict_f1=[2*p*r/(p+r) if p+r>0 else 0.0 for p,r in zip(prec,rec)]
        records.append({'repeat':repeat+1,'author_APLS':apls['final_APLS'],
            'author_F1':topo['mean topo'][0],'author_P':topo['mean topo'][1],'author_R':topo['mean topo'][2],
            'all_scene_APLS':statistics.mean(a),'all_scene_F1':statistics.mean(strict_f1),
            'apls_zero_count':sum(v==0 for v in a),'topo_skipped_count':topo['skipped_count']})
    report={'repeats':records,'summary':{k:{'mean':statistics.mean(r[k] for r in records),
        'std':statistics.stdev(r[k] for r in records) if len(records)>1 else 0.0,
        'min':min(r[k] for r in records),'max':max(r[k] for r in records)}
        for k in records[0] if k!='repeat'},'status':'PASS','ids':ids,
        'metric_semantics':'native unpatched APLS main.go and active original TOPO; zero-exclusion disclosed',
        'metric_source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths.rglob('*') if p.is_file() and p.suffix in ['.py','.go']}}
    write_json(target/'metrics.json',report)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--fast',action='store_true')
    args=p.parse_args()
    directory=OUT/'runs'/args.run
    config=json.loads((directory/'resolved_config.json').read_text())
    require_gate(config)
    target=directory/('inference-fast' if args.fast else 'inference')
    complete=json.loads((target/'completed.json').read_text())
    for name,value in complete['graphs'].items(): assert sha(target/'graph'/name)==value
    evaluate(target,CACHE/'wild_road/test',[str(i) for i in range(34)])

if __name__=='__main__': main()
