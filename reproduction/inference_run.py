"""Run the official full-scene entrypoint and preserve its artifacts."""
import argparse
import fcntl
import json
import runpy
import sys
from common import *
bootstrap()
import yaml
import torch
import pytorch_lightning as pl

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--fast',action='store_true')
    args=p.parse_args()
    directory=OUT/'runs'/args.run
    cfg=json.loads((directory/'resolved_config.json').read_text())
    require_gate(cfg)
    thresholds=json.loads((directory/'calibration/thresholds.json').read_text())
    checkpoint=directory/'best.ckpt'
    assert sha(checkpoint)==thresholds['checkpoint_sha256']
    cfg.update({k:thresholds[k] for k in ['ITSC_THRESHOLD','ROAD_THRESHOLD','TOPO_THRESHOLD']})
    cfg['USE_FAST_NMS']=args.fast
    target=directory/('inference-fast' if args.fast else 'inference')
    if target.exists(): raise RuntimeError('Refusing to overwrite inference artifacts')
    target.mkdir(parents=True)
    config_path=target/'resolved_config.yaml'
    config_path.write_text(yaml.safe_dump(cfg,sort_keys=True))
    lock=open('/tmp/highcold_benchmark_gpu0.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pl.seed_everything(cfg['SEED'],workers=True)
    # Native inference uses fp32. Preserve that, including the native matmul default.
    sys.argv=['inferencer.py','--config',str(config_path),'--checkpoint',str(checkpoint),'--output_dir',str(target),'--device','0']
    runpy.run_path(str(ROOT/'inferencer.py'),run_name='__main__')
    import pickle
    import numpy as np
    graphs=sorted((target/'graph').glob('*.p'))
    assert {p.stem for p in graphs}=={str(i) for i in range(34)}
    empty=[]
    for file in graphs:
        with file.open('rb') as f: graph=pickle.load(f)
        if not graph: empty.append(file.stem)
        for n,neighbors in graph.items():
            assert np.isfinite(n).all()
            for v in neighbors: assert v in graph and np.isfinite(v).all()
    write_json(target/'runtime_audit.json',runtime_audit(cfg))
    write_json(target/'completed.json',{'status':'PASS','graphs':{p.name:sha(p) for p in graphs},
        'empty_graphs':empty,'fast':args.fast,'checkpoint_sha256':sha(checkpoint),
        'thresholds_sha256':sha(directory/'calibration/thresholds.json'),
        'gpu_peak_allocated':torch.cuda.max_memory_allocated(),'gpu_peak_reserved':torch.cuda.max_memory_reserved()})

if __name__=='__main__': main()
