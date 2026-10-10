"""Exercise native stitching capacity and both learned graph decoders."""
import fcntl
import json
import sys
import time
from common import *
bootstrap()
import cv2
import numpy as np
import torch
from PIL import Image
from addict import Dict
from model import MaGRoad
sys.argv=['inferencer.py']
import inferencer

def main():
    lock=open('/tmp/highcold_benchmark_gpu0.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    d=OUT/'smoke/full-s3407'
    thresholds=json.loads((d/'calibration/thresholds.json').read_text())
    cfg=config_for('full',3407)
    cfg.update({k:thresholds[k] for k in ['ITSC_THRESHOLD','ROAD_THRESHOLD','TOPO_THRESHOLD']})
    net=MaGRoad(Dict(cfg)).eval().cuda()
    net.load_state_dict(torch.load(d/'best.ckpt',map_location='cpu',weights_only=False)['state_dict'],strict=True)
    inferencer.args.device=torch.device('cuda:0')
    tile=cv2.cvtColor(cv2.imread(str(CACHE/'wild_road/train_patches/train_AB/data_0.png')),cv2.COLOR_BGR2RGB)
    results=[]
    for fast in [False,True]:
        cfg['USE_FAST_NMS']=fast
        nodes,edges,kp,road=inferencer.infer_one_img(net,tile,Dict(cfg))
        assert np.isfinite(nodes).all()
        if len(nodes): assert np.all(nodes>=0) and np.all(nodes<1024)
        if len(edges): assert np.min(edges)>=0 and np.max(edges)<len(nodes)
        results.append({'fast':fast,'nodes':len(nodes),'edges':len(edges)})
    # Use image headers only for capacity shape, and repeat a TRAIN tile.
    shapes=[]
    for path in sorted((CACHE/'wild_road/test').glob('*.jpg')):
        with Image.open(path) as im: shapes.append(im.size)
    width,height=max(shapes,key=lambda s:s[0]*s[1])
    image=np.tile(tile,((height+1023)//1024,(width+1023)//1024,1))[:height,:width].copy()
    cfg.update(ITSC_THRESHOLD=1.0,ROAD_THRESHOLD=1.0,USE_FAST_NMS=False)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize();start=time.perf_counter()
    nodes,edges,kp,road=inferencer.infer_one_img(net,image,Dict(cfg))
    torch.cuda.synchronize()
    assert len(nodes)==0 and len(edges)==0
    assert kp.shape==road.shape==(height,width)
    allocated,reserved=torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
    total=torch.cuda.get_device_properties(0).total_memory
    assert reserved < .90*total,{'reserved':reserved,'total':total}
    write_json(OUT/'evidence/inference_preflight.json',{'status':'PASS','decoders':results,
        'capacity_shape':[height,width],'capacity_content':'repeated train tile; test headers only',
        'capacity_seconds':time.perf_counter()-start,'peak_allocated':allocated,'peak_reserved':reserved,
        'runtime_audit':runtime_audit(cfg)})

if __name__=='__main__': main()
