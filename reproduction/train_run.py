"""Official MaGRoad model/datamodule with audited two-checkpoint orchestration."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import random
import time
import sys

from common import *
bootstrap()
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from pytorch_lightning.loggers import TensorBoardLogger
from lightning_fabric.plugins.io import TorchCheckpointIO
from addict import Dict
from model import MaGRoad
from datasets.datamodule import DataSetModule

class AtomicCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(self, checkpoint, path, storage_options=None):
        path = Path(path)
        temp = path.with_suffix('.partial')
        super().save_checkpoint(checkpoint, temp, storage_options)
        with temp.open('rb') as f: os.fsync(f.fileno())
        os.replace(temp,path)

class BestTerminalCheckpoint(ModelCheckpoint):
    def on_train_epoch_end(self, trainer, pl_module):
        if self._should_skip_saving_checkpoint(trainer):
            return
        candidates = self._monitor_candidates(trainer)
        self._save_topk_checkpoint(trainer, candidates)
        # Lightning 2.6 only updates last when top-k was saved. This protocol
        # requires the actual last complete epoch even if validation got worse.
        self._save_last_checkpoint(trainer, candidates)


def checkpoint_callback(directory):
    cb = BestTerminalCheckpoint(dirpath=str(directory),filename='best',monitor='val_loss',mode='min',
        save_top_k=1,save_last=True,save_weights_only=False,every_n_epochs=1,
        save_on_train_epoch_end=True,enable_version_counter=False,auto_insert_metric_name=False)
    cb.CHECKPOINT_NAME_LAST='terminal'
    return cb

class Audit(Callback):
    def __init__(self, directory, config, stop_after=None):
        self.directory=Path(directory)
        self.config=config
        self.started=time.time()
        self.stop_after=stop_after
        self.gradient_checks=0
        self.amp_overflows=0
        self.restored=None
    def on_fit_start(self, trainer, module):
        write_json(self.directory/'runtime_audit.json',runtime_audit(self.config))
        opt=trainer.optimizers[0]
        if not isinstance(opt,torch.optim.AdamW): raise RuntimeError('Optimizer changed')
    def on_train_start(self, trainer, module):
        opt=trainer.optimizers[0]
        if self.restored:
            actual=[g['lr'] for g in opt.param_groups]
            assert actual==self.restored['lr'],(actual,self.restored['lr'])
            assert trainer.global_step==self.restored['global_step']
            write_json(self.directory/'resume_audit.json',{'status':'PASS','global_step':trainer.global_step,
                'lr':actual,'optimizer_state_entries':len(opt.state),
                'scheduler':trainer.lr_scheduler_configs[0].scheduler.state_dict(),
                'amp_state':trainer.precision_plugin.state_dict(),
                'worker_rng_note':'Native persistent workers restart on process resume; exact stochastic replay is not claimed.'})
    def on_before_optimizer_step(self,trainer,module,optimizer):
        if self.gradient_checks>=2: return
        groups={'encoder':[],'heads':[]}
        for n,p in module.named_parameters():
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    self.amp_overflows+=1
                    write_json(self.directory/'amp_overflows.json',{'count':self.amp_overflows,'global_step':trainer.global_step,'parameter':n,'action':'native GradScaler skips update and reduces scale'})
                    return
                groups['encoder' if n.startswith('image_encoder.') else 'heads'].append(p.grad.detach().abs().sum())
        norms={k:float(torch.stack(v).sum()) for k,v in groups.items()}
        assert all(math.isfinite(v) and v>0 for v in norms.values()),norms
        self.gradient_checks+=1
        write_json(self.directory/'gradient_audit.json',{'status':'PASS','checks':self.gradient_checks,'norms':norms})
    def on_train_batch_end(self,trainer,module,outputs,batch,batch_idx):
        if isinstance(outputs,dict) and not torch.isfinite(outputs['loss']): raise RuntimeError('Nonfinite loss')
        if trainer.global_step%100==0:
            write_json(self.directory/'progress.json',{'epoch':trainer.current_epoch,'global_step':trainer.global_step,
                'elapsed_seconds':time.time()-self.started,'gpu_peak_allocated':torch.cuda.max_memory_allocated(),
                'gpu_peak_reserved':torch.cuda.max_memory_reserved()})
    def on_train_epoch_end(self,trainer,module):
        metrics={k:float(v) for k,v in trainer.callback_metrics.items() if torch.is_tensor(v) and v.numel()==1}
        if any(not math.isfinite(v) for v in metrics.values()): raise RuntimeError('Nonfinite epoch metric')
        row={'epoch':trainer.current_epoch,'global_step':trainer.global_step,'metrics':metrics,
            'lr':[g['lr'] for g in trainer.optimizers[0].param_groups],'elapsed_seconds':time.time()-self.started}
        with (self.directory/'epochs.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        write_json(self.directory/'progress.json',row)
        if self.stop_after is not None and trainer.current_epoch+1>=self.stop_after:
            trainer.should_stop=True
    def on_save_checkpoint(self,trainer,module,checkpoint):
        checkpoint['reproduction']={'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
            'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),
            'resolved_config':self.config,'config_sha256':digest(self.config),
            'global_step':trainer.global_step,'lr':[g['lr'] for g in trainer.optimizers[0].param_groups]}
    def on_load_checkpoint(self,trainer,module,checkpoint):
        self.restored=checkpoint['reproduction']
        assert self.restored['config_sha256']==digest(self.config),'Resume config changed'
        random.setstate(self.restored['rng_python'])
        np.random.set_state(self.restored['rng_numpy'])
        torch.set_rng_state(self.restored['rng_torch'])
        torch.cuda.set_rng_state_all(self.restored['rng_cuda'])

def verify_cache():
    manifest=json.loads((OUT/'evidence/data_manifest.json').read_text())
    assert manifest['status']=='PASS'
    for name,value in manifest['files'].items():
        if sha(CACHE/name)!=value: raise RuntimeError('Cache changed: '+name)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--variant',default='full',choices=['full','no_path','no_geometry','no_edge_bias'])
    p.add_argument('--seed',default=3407,type=int)
    p.add_argument('--mode',choices=['formal','smoke'],default='formal')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke-epochs',type=int,default=1)
    args=p.parse_args()
    config=config_for(args.variant,args.seed)
    directory=OUT/('runs' if args.mode=='formal' else 'smoke')/f'{args.variant}-s{args.seed}'
    if args.mode=='formal': require_gate(config)
    directory.mkdir(parents=True,exist_ok=True)
    lock=open('/tmp/highcold_benchmark_gpu0.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if torch.cuda.memory_reserved()>0: raise RuntimeError('Unexpected GPU allocation')
    if args.mode=='formal': verify_cache()
    if (directory/'terminal.ckpt').exists() and not args.resume: raise RuntimeError('Existing run requires explicit resume')
    write_json(directory/'resolved_config.json',config)
    torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.enabled=True
    torch.set_float32_matmul_precision('high')
    pl.seed_everything(args.seed,workers=True)
    net=MaGRoad(Dict(config))
    dm=DataSetModule(Dict(config),dev_run=False)
    cb=checkpoint_callback(directory)
    audit=Audit(directory,config,args.smoke_epochs if args.mode=='smoke' else None)
    opts={}
    if args.mode=='smoke': opts.update(limit_train_batches=8,limit_val_batches=2)
    trainer=pl.Trainer(max_epochs=25,
        check_val_every_n_epoch=1,num_sanity_val_steps=2,callbacks=[audit,LearningRateMonitor(logging_interval='step'),cb],
        logger=TensorBoardLogger(str(directory/'logs'),name='native'),precision='16-mixed',
        log_every_n_steps=4,strategy='ddp_find_unused_parameters_true',accelerator='gpu',devices=[0],
        plugins=[AtomicCheckpointIO()],enable_progress_bar=False,**opts)
    trainer.fit(net,datamodule=dm,ckpt_path=str(directory/'terminal.ckpt') if args.resume else None)
    assert audit.gradient_checks>=2, 'Fewer than two finite nonzero-gradient optimizer attempts'
    assert len(dm.train_ds)==7941 and len(dm.val_ds)==1333
    assert sorted(p.name for p in directory.glob('*.ckpt'))==['best.ckpt','terminal.ckpt']
    checkpoints={}
    for name in ['best','terminal']:
        file=directory/f'{name}.ckpt'
        state=torch.load(file,map_location='cpu',weights_only=False)
        assert state['optimizer_states'] and state['lr_schedulers'] and state['reproduction']
        checkpoints[name]={'sha256':sha(file),'epoch':state['epoch'],'global_step':state['global_step']}
        del state
    write_json(directory/'completed.json',{'status':'PASS','mode':args.mode,'checkpoints':checkpoints,
        'best_val_loss':float(cb.best_model_score),'elapsed_seconds':time.time()-audit.started,
        'source_sha256':source_identity()['sha256'],'config_sha256':digest(config),
        'gpu_peak_allocated':torch.cuda.max_memory_allocated(),'gpu_peak_reserved':torch.cuda.max_memory_reserved()})

if __name__=='__main__': main()
