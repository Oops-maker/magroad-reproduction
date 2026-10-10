"""Durable serial supervisor. Stop on any failed stage; do not change protocol."""
import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from common import *

MATRIX=[('full',3407),('full',4407),('full',5407),('no_path',3407),('no_geometry',3407),('no_edge_bias',3407)]

def report():
    rows=[]
    for variant,seed in MATRIX:
        name=f'{variant}-s{seed}'
        for fast in ([False,True] if variant=='full' else [False]):
            d=OUT/'runs'/name/('inference-fast' if fast else 'inference')
            if not (d/'metrics.json').exists(): continue
            data=json.loads((d/'metrics.json').read_text())
            rows.append({'variant':variant+('-fast' if fast else ''),'seed':seed,'metrics':data['summary'],
                'inference_time':(d/'inference_time.txt').read_text(),'path':str(d)})
    summary={}
    for variant in sorted({r['variant'] for r in rows}):
        members=[r for r in rows if r['variant']==variant]
        summary[variant]={k:{'mean':statistics.mean(r['metrics'][k]['mean'] for r in members),
            'training_seed_std':statistics.stdev(r['metrics'][k]['mean'] for r in members) if len(members)>1 else None,
            'seeds':[r['seed'] for r in members]} for k in ['author_APLS','author_F1','author_P','author_R','all_scene_APLS','all_scene_F1']}
    write_json(OUT/'results.json',{'rows':rows,'summary':summary,'test_used_for_model_decisions':True})
    targets={'full':(72.56,78.85),'full-fast':(69.29,82.22),'no_path':(63.07,71.24),'no_geometry':(63.77,75.97),'no_edge_bias':(68.10,75.36)}
    lines=['# WildRoad official-code reproduction','',
        'Test patches were used for model selection and threshold calibration. These are not independent held-out estimates.',
        '','| Variant | Seeds | APLS (paper / reproduced / delta) | F1 (paper / reproduced / delta) |',
        '|---|---|---|---|']
    for v,s in summary.items():
        a,f=100*s['author_APLS']['mean'],100*s['author_F1']['mean']
        pa,pf=targets[v]
        lines.append(f'| {v} | {s["author_APLS"]["seeds"]} | {pa:.2f} / {a:.2f} / {a-pa:+.2f} | {pf:.2f} / {f:.2f} / {f-pf:+.2f} |')
    lines+=['','Full per-scene records, three metric repeats, training-seed standard deviations,',
        'native zero exclusion, complete-manifest means and inference timing are in results.json and each run directory.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    lock=open(OUT/'pipeline.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for variant,seed in MATRIX: require_gate(config_for(variant,seed))
    ledger=OUT/'pipeline.jsonl'
    current=None
    try:
        for variant,seed in MATRIX:
            run=f'{variant}-s{seed}'
            d=OUT/'runs'/run
            stages=[('train','train_run.py',['--variant',variant,'--seed',str(seed)],d/'completed.json'),
                    ('calibrate','calibrate_run.py',['--run',run],d/'calibration/thresholds.json'),
                    ('infer','inference_run.py',['--run',run],d/'inference/completed.json'),
                    ('evaluate','evaluate_run.py',['--run',run],d/'inference/metrics.json')]
            if variant=='full':
                stages += [('infer-fast','inference_run.py',['--run',run,'--fast'],d/'inference-fast/completed.json'),
                           ('evaluate-fast','evaluate_run.py',['--run',run,'--fast'],d/'inference-fast/metrics.json')]
            for stage,script,extra,done in stages:
                current={'run':run,'stage':stage,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'RUNNING','pid':os.getpid()}
                if done.exists():
                    if not args.resume: raise RuntimeError(f'Existing output requires --resume: {done}')
                    continue
                if stage=='train' and (d/'terminal.ckpt').exists():
                    if not args.resume: raise RuntimeError('Recovery exists; --resume required')
                    extra+=['--resume']
                if args.resume and stage!='train':
                    # Keep failed attempt evidence; never combine stale calibration
                    # dumps or metric chunks with a new stage execution.
                    partial=(d/'calibration') if stage=='calibrate' else (d/('inference-fast' if 'fast' in stage else 'inference'))
                    if partial.exists():
                        archived=OUT/'failed-attempts'/f'{run}-{stage}-{time.time_ns()}'
                        archived.mkdir(parents=True)
                        if stage.startswith('evaluate'):
                            for old in partial.glob('metrics-repeat-*'): old.rename(archived/old.name)
                        else:
                            partial.rename(archived/partial.name)
                write_json(OUT/'status.json',current)
                with ledger.open('a') as f:f.write(json.dumps(current)+'\n')
                logs=OUT/'logs';logs.mkdir(exist_ok=True)
                with (logs/f'{run}-{stage}-{int(time.time())}.log').open('w') as log:
                    proc=subprocess.run([sys.executable,str(ROOT/'reproduction'/script),*extra],cwd=ROOT,
                        stdout=log,stderr=subprocess.STDOUT)
                if proc.returncode or not done.exists(): raise RuntimeError(f'{run}/{stage} failed with exit {proc.returncode}')
                current['status']='COMPLETE'
                with ledger.open('a') as f:f.write(json.dumps(current)+'\n')
                report()
        write_json(OUT/'status.json',{'status':'COMPLETE','runs':len(MATRIX),'pid':os.getpid()})
        (BENCH/'docs/workstreams/magroad_wildroad_results_20261010.md').write_text(
            (OUT/'report.md').read_text()+'\nExternal audited artifacts: '+str(OUT)+'\n')
    except BaseException as e:
        write_json(OUT/'status.json',{'status':'FAILED','stage':current,'error':str(e),'traceback':traceback.format_exc()})
        with (BENCH/'docs/workstreams/magroad_wildroad_reproduction_20261010.md').open('a') as f:
            f.write('\nSupervisor stopped: '+json.dumps(current,ensure_ascii=False)+'; '+str(e)+'\n')
        raise

if __name__=='__main__': main()
