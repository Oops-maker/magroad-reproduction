"""Execute native test-patch threshold calibration on a frozen checkpoint."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from common import *
bootstrap()
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from addict import Dict
from model import MaGRoad
from datasets.datamodule import DataSetModule
from compute_threshold.compute_best_threshold import update_histograms,find_best_threshold

class ThresholdCapture(MaGRoad):
    def on_test_end(self):
        # Native on_test_end resets this metric in finally; observe first.
        self.captured_topo_curve=tuple(x.detach().clone() for x in self.topo_pr_curve.compute())
        super().on_test_end()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    directory=OUT/('smoke' if args.smoke else 'runs')/args.run
    cfg=json.loads((directory/'resolved_config.json').read_text())
    if not args.smoke: require_gate(cfg)
    checkpoint=directory/'best.ckpt'
    complete=json.loads((directory/'completed.json').read_text())
    assert sha(checkpoint)==complete['checkpoints']['best']['sha256']
    target=directory/'calibration'
    if (target/'thresholds.json').exists(): raise RuntimeError('Calibration already frozen')
    target.mkdir(parents=True,exist_ok=True)
    lock=open('/tmp/highcold_benchmark_gpu0.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ['MAGROAD_THRESHOLD_DUMP']=str(target/'dump')
    pl.seed_everything(cfg['SEED'],workers=True)
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.enabled=True
    net=ThresholdCapture(Dict(cfg))
    net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'],strict=True)
    dm=DataSetModule(Dict(cfg),dev_run=False)
    trainer=pl.Trainer(accelerator='gpu',devices=[0],precision='16-mixed',enable_checkpointing=False,
        logger=TensorBoardLogger(str(target/'logs'),name='native'),enable_progress_bar=False,
        limit_test_batches=2 if args.smoke else 1.0)
    trainer.test(net,datamodule=dm)
    assert len(dm.test_ds)==1333
    precision,recall,thresholds=net.captured_topo_curve
    if thresholds.numel()==precision.numel()-1:
        precision,recall=precision[:-1],recall[:-1]
    denom=precision+recall
    valid=torch.isfinite(precision)&torch.isfinite(recall)&(denom>0)
    assert valid.any()
    f1=torch.zeros_like(precision)
    f1[valid]=2*(precision[valid]*recall[valid])/(denom[valid]+1e-6)
    best=int(torch.argmax(f1))
    result={'TOPO_THRESHOLD':float(thresholds[best]),'checkpoint_sha256':sha(checkpoint),
        'test_used_for_calibration':True,'smoke':args.smoke,'topo_component_f1':float(f1[best])}
    for channel,key in [('kp','ITSC_THRESHOLD'),('road','ROAD_THRESHOLD')]:
        pos,neg=np.zeros(256,np.int64),np.zeros(256,np.int64)
        seen=0
        batches=sorted((target/'dump').glob('batch_*'))
        assert len(batches)==(2 if args.smoke else 334)
        for batch in batches:
            pred=np.load(batch/f'pred_{channel}_mask.npy',mmap_mode='r')
            gt=np.load(batch/f'gt_{channel}_mask.npy',mmap_mode='r')
            assert pred.shape==gt.shape
            seen+=len(pred)
            update_histograms(pred,gt,pos,neg)
        assert seen==(8 if args.smoke else 1333)
        threshold,p,r,f=find_best_threshold(pos,neg,1,254)
        result[key]=threshold/255.0
        result[channel]={'threshold_u8':threshold,'precision':p,'recall':r,'f1':f,'sample_count':seen}
        np.savez(target/f'{channel}_histograms.npz',positive=pos,negative=neg)
    assert all(np.isfinite(result[k]) and 0<=result[k]<=1 for k in ['TOPO_THRESHOLD','ITSC_THRESHOLD','ROAD_THRESHOLD'])
    result['config_sha256']=digest(cfg)
    result['data_manifest_sha256']=sha(OUT/'evidence/data_manifest.json') if not args.smoke else None
    write_json(target/'thresholds.json',result)
    write_json(target/'runtime_audit.json',runtime_audit(cfg))
    print('CALIBRATION_PASS',json.dumps(result),flush=True)

if __name__=='__main__': main()
