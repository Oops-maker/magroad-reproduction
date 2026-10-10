"""Validate TOS archives against RAM cache and native derived labels."""
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import tarfile
import urllib.request

from common import CACHE, ROOT, OUT, SAM, bootstrap, sha, write_json

COUNTS = {'train':6448, 'val':1493, 'test':1333}

def load_native():
    bootstrap()
    spec = importlib.util.spec_from_file_location('native_precompute', ROOT/'wildroad/preprocess_data/dataset.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def verify_tile(job):
    import cv2
    import networkx as nx
    import numpy as np
    cv2.setNumThreads(0)
    split, tile = job
    raw = CACHE/'wild_road'/f'{split}_patches'/f'{split}_AB'
    masks = CACHE/'wild_road_mask'/f'{split}_patches'/f'{split}_AB'
    glgp = CACHE/'wild_road_GLG'/f'{split}_patches'/f'all_{split}_AB_GLG'/f'tile_{tile}'/'glg_state.pkl'
    files = [raw/f'data_{tile}.png', raw/f'gt_graph_{tile}.pickle', masks/f'road_mask_{tile}.png', masks/f'keypoint_mask_{tile}.png', glgp]
    hashes = {str(p.relative_to(CACHE)):sha(p) for p in files}
    img = cv2.imread(str(files[0]))
    assert img is not None and img.shape == (1024,1024,3), str(files[0])
    with files[1].open('rb') as f:
        graph = pickle.load(f)
    assert isinstance(graph,dict) and graph, str(files[1])
    points = np.array(list(graph))
    assert np.isfinite(points).all(), str(files[1])
    with glgp.open('rb') as f:
        state = pickle.load(f)
    assert state['precompute_config'] == {'SUBDIVIDE_RESOLUTION':20,'INTERESTING_RADIUS':100.0,'INTR_SAMPLE_WEIGHT':1.0}, str(glgp)
    native = load_native()
    rebuilt = native.GraphLabelGenerator(native.build_default_config_wild_road(), graph, lambda v:v[:,::-1])
    for key in ['subdivide_points','nms_score_override','sample_weights']:
        np.testing.assert_array_equal(state[key],getattr(rebuilt,key).astype(np.float32),err_msg=str(glgp)+':'+key)
    assert state['exclude_indices'] == rebuilt.exclude_indices, str(glgp)
    assert state['full_graph_subdivide'].get_edgelist() == rebuilt.full_graph_subdivide.get_edgelist(), str(glgp)
    index = rebuilt.graph_rtee.to_state()
    for key in ['order','sorted_x']:
        np.testing.assert_array_equal(state['numpy_index_'+key],index[key])
    nxg = nx.Graph()
    for n,neighbors in graph.items():
        for v in neighbors:
            nxg.add_edge((int(n[1]),int(n[0])),(int(v[1]),int(v[0])))
    road, kp = np.zeros((1024,1024),np.uint8),np.zeros((1024,1024),np.uint8)
    for a,b in nxg.edges(): cv2.line(road,a,b,255,10)
    for p,d in nxg.degree():
        if d != 2: cv2.circle(kp,p,10,255,-1)
    np.testing.assert_array_equal(cv2.imread(str(files[2]),0),road,err_msg=str(files[2]))
    np.testing.assert_array_equal(cv2.imread(str(files[3]),0),kp,err_msg=str(files[3]))
    return {'id':f'{split}:{tile}', 'files':hashes,'nodes':len(graph)}

def archive_verify(path, split):
    expected = {}
    if split == 'fullscene':
        for p in (CACHE/'wild_road/test').iterdir():
            if p.is_file(): expected['test/'+p.name] = p
    else:
        base = CACHE/'wild_road'/f'{split}_patches'/f'{split}_AB'
        for p in base.iterdir():
            if p.name.startswith(('data_','gt_graph_')) and p.suffix in ('.png','.pickle'):
                expected[f'{split}_AB/'+p.name] = p
    seen = set()
    metadata = []
    with gzip.open(path,'rb') as gz:
        with tarfile.open(fileobj=gz,mode='r|') as tar:
            for m in tar:
                if not m.isfile(): continue
                parts = Path(m.name).parts
                key = '/'.join(parts[-2:])
                if key in expected:
                    assert key not in seen, f'duplicate archive entry: {key}'
                    h = hashlib.sha256()
                    stream = tar.extractfile(m)
                    for b in iter(lambda:stream.read(8*1024*1024),b''): h.update(b)
                    assert h.hexdigest() == sha(expected[key]), f'Archive/cache mismatch: {key}'
                    seen.add(key)
                elif m.size < 10*1024*1024 and Path(m.name).suffix in ('.json','.csv','.txt'):
                    data = tar.extractfile(m).read()
                    target = OUT/'evidence/archive_metadata'/path.name/Path(m.name).name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(data)
                    metadata.append(m.name)
        # Reach the actual gzip end; validate CRC even beyond the tar end marker.
        while gz.read(8*1024*1024): pass
    assert seen == set(expected), f'Missing archive matches: {set(expected)-seen}'
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'matched_files':len(seen),'metadata_files':metadata}

def main():
    bootstrap()
    OUT.joinpath('evidence').mkdir(parents=True,exist_ok=True)
    assert sha(SAM) == 'ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'
    assert subprocess_fstype(CACHE) == 'tmpfs'
    roots = [p/'wcl/dataset/WildRoad_hf' for p in Path('/tos-mlp-zgci').iterdir() if p.is_dir()]
    tos = next(p for p in roots if p.is_dir())
    archives = []
    for split in ['train','val','test','fullscene']:
        name = 'test.tar.gz' if split == 'fullscene' else f'{split}_patches.tar.gz'
        print('Validating TOS archive', name,flush=True)
        old_path=OUT/'evidence/archive_validation.json'
        old=json.loads(old_path.read_text()) if old_path.exists() else []
        prior=next((r for r in old if r['path']==str(tos/name)),None)
        if prior and prior['sha256']==sha(tos/name):
            result=prior
            print('Reusing completed archive-to-cache comparison',name,flush=True)
        else:
            result = archive_verify(tos/name,split)
        archives.append(result)
        write_json(OUT/'evidence/archive_validation.json',archives)
    jobs=[]
    for split,count in COUNTS.items():
        p=CACHE/'wild_road'/f'{split}_patches'/f'{split}_AB'
        ids={int(x.stem.removeprefix('data_')) for x in p.glob('data_*.png')}
        assert ids == set(range(count)), (split,len(ids))
        jobs += [(split,i) for i in sorted(ids)]
    print('Rebuilding native GLG and masks for',len(jobs),'patches',flush=True)
    records=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for i,r in enumerate(pool.map(verify_tile,jobs,chunksize=8)):
            records.append(r)
            if i%250==0: print('Derived validation',i+1,'/',len(jobs),flush=True)
    files={k:v for r in records for k,v in r['files'].items()}
    for p in sorted((CACHE/'wild_road/test').iterdir()):
        if p.is_file(): files[str(p.relative_to(CACHE))]=sha(p)
    # Metadata-only fingerprint permits a quick fail-closed check on each run;
    # file contents are additionally rehashed immediately before formal fit.
    stats={k:[(CACHE/k).stat().st_size,(CACHE/k).stat().st_mtime_ns] for k in files}
    manifest={'status':'PASS','root':str(CACHE),'counts':COUNTS,'training_count':7941,
        'validation_count':1333,'fullscene_count':34,'archives':archives,'files':files,'stats':stats,
        'derived_labels':'all GLGs reconstructed and masks rasterized with native algorithms',
        'actual_precompute':{'SUBDIVIDE_RESOLUTION':20,'INTERESTING_RADIUS':100,'INTR_SAMPLE_WEIGHT':1.0,'crossover_exclusion':4},
        'source_scene_mapping':'Original source split and archives retained; patch-to-scene mapping only as available in archived metadata',
        'test_used_for_model_decisions':True}
    write_json(OUT/'evidence/data_manifest.json',manifest)
    print('DATA_VALIDATION_PASS',flush=True)

def subprocess_fstype(path):
    import subprocess
    return subprocess.check_output(['stat','-f','-c','%T',str(path)],text=True).strip()

if __name__ == '__main__': main()
