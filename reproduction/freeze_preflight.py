"""Bind the approved matrix to completed checks and immutable evidence."""
import json
import subprocess
from common import *
from pipeline import MATRIX

def main():
    evidence=OUT/'evidence'
    manifest=json.loads((evidence/'data_manifest.json').read_text())
    assert manifest['status']=='PASS'
    assert json.loads((evidence/'engineering-tests/passed.json').read_text())['status']=='PASS'
    assert json.loads((evidence/'inference_preflight.json').read_text())['status']=='PASS'
    assert json.loads((OUT/'smoke/full-s3407/resume_audit.json').read_text())['status']=='PASS'
    identity=source_identity()
    for variant in ['full','no_path','no_geometry','no_edge_bias']:
        d=OUT/'smoke'/f'{variant}-s3407'
        complete=json.loads((d/'completed.json').read_text())
        assert complete['status']=='PASS'
        gradients=json.loads((d/'gradient_audit.json').read_text())
        assert gradients['checks']>=2
        audit=json.loads((d/'runtime_audit.json').read_text())
        # Scripts added later do not invalidate already-tested model/runner bytes.
        for path in ['model.py','datasets/wildroad.py','datasets/datamodule.py','reproduction/train_run.py','reproduction/common.py']:
            assert audit['source']['files'][path]==identity['files'][path],f'Stale smoke: {variant}/{path}'
    thresholds=json.loads((OUT/'smoke/full-s3407/calibration/thresholds.json').read_text())
    assert thresholds['smoke'] is True and thresholds['kp']['sample_count']==8
    assert json.loads((evidence/'paper_identity.json').read_text())['sha256']==sha(evidence/'paper-v3.pdf')
    remote=git('ls-remote','origin','HEAD','refs/heads/main')
    assert all(row.split()[0]==UPSTREAM for row in remote.splitlines()),'Upstream changed; review before launch'
    (evidence/'remote_ls_remote.txt').write_text(remote+'\n')
    (evidence/'github-relative.patch').write_text(subprocess.check_output(['git','-C',str(ROOT),'diff',UPSTREAM,'--'],text=True))
    write_json(evidence/'source_identity.json',identity)
    artifacts=[evidence/'data_manifest.json',evidence/'engineering-tests/passed.json',evidence/'inference_preflight.json',
        OUT/'smoke/full-s3407/resume_audit.json',OUT/'smoke/full-s3407/calibration/thresholds.json']
    gate={'status':'PASS','source_sha256':identity['sha256'],
        'data_manifest_sha256':sha(evidence/'data_manifest.json'),
        'approved_configs':[digest(config_for(v,s)) for v,s in MATRIX],
        'evidence':{str(p.relative_to(OUT)):sha(p) for p in artifacts},
        'authorization':'User explicitly approved the plan and scoped WildRoad test-use exception on 2026-10-10'}
    write_json(evidence/'preflight.json',gate)
    for variant,seed in MATRIX:
        write_json(evidence/'configs'/f'{variant}-s{seed}.json',config_for(variant,seed))
    print('FORMAL_PREFLIGHT_PASS',identity['sha256'])

if __name__=='__main__': main()
