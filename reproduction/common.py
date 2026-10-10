"""Run identities and fail-closed launch helpers; no model implementation."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT.parent / 'Highcold-Benchmark'
OUT = ROOT.parents[1] / 'outputs/magroad-reproduction-20261010'
CACHE = Path('/tmp/wildroad_hf_magroad_ready')
UPSTREAM = '765c8786d756e0b63d5385e3ddcc44f05e1dfa5f'
SAM = BENCH / 'weights/sam_vit_b_01ec64.pth'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    with temp.open('w') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)

def git(*args, root=ROOT):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()

def source_identity():
    paths = git('ls-files').splitlines()
    paths += [str(p.relative_to(ROOT)) for p in (ROOT / 'reproduction').glob('*.py')]
    paths += [str(p.relative_to(ROOT)) for p in (ROOT / 'reproduction').glob('*.sh')]
    files = {p: sha(ROOT / p) for p in sorted(set(paths)) if (ROOT / p).is_file()}
    return {'upstream': UPSTREAM, 'checkout_head': git('rev-parse', 'HEAD'),
            'files': files, 'sha256': digest(files)}

def bootstrap():
    sys.dont_write_bytecode = True
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    os.environ['MAGROAD_DATA_ROOT'] = str(CACHE)
    # The official default is NO_SAM=False. Never emulate an active operator.
    class DisabledViT:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('NO_SAM branch forbidden in this reproduction')
    pkg, mod = types.ModuleType('detectron2'), types.ModuleType('detectron2.modeling')
    pkg.__path__ = []
    mod.ViT = DisabledViT
    pkg.modeling = mod
    sys.modules.update({'detectron2': pkg, 'detectron2.modeling': mod})
    # tcod only serves the commented-out A* decoder. Fail if that branch is used.
    class DisabledAStar:
        def __getattr__(self, key):
            raise RuntimeError('A* decoder is outside the frozen official learned decoder')
    tcod = types.ModuleType('tcod')
    tcod.path = DisabledAStar()
    sys.modules['tcod'] = tcod

def runtime_audit(config):
    import torch
    import yaml
    lock = yaml.safe_load((BENCH / 'baselines.lock.yaml').read_text())
    imported = {}
    for name, mod in list(sys.modules.items()):
        p = getattr(mod, '__file__', None)
        if p and Path(p).is_file() and Path(p).resolve().is_relative_to(ROOT):
            imported[name] = {'path': str(Path(p).resolve()), 'sha256': sha(p)}
    return {'benchmark_commit': git('rev-parse', 'HEAD', root=BENCH),
            'benchmark_dirty': bool(git('status', '--porcelain', root=BENCH)),
            'submodule_commits': {k: git('rev-parse', 'HEAD', root=BENCH / v['path']) for k,v in lock['baselines'].items()},
            'source': source_identity(), 'resolved_config_sha256': digest(config),
            'environment': {'python': sys.version, 'executable': sys.executable,
                'torch': torch.__version__, 'cuda': torch.version.cuda,
                'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(),
                'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}},
            'actual_imported_files': imported,
            'compatibility_sentinels': ['detectron2.modeling.ViT: raises on use', 'tcod.path: raises on use'],
            'test_used_for_model_decisions': True,
            'protocol': 'wildroad-author-code-trainplusval-testval-20261010'}

def config_for(variant, seed):
    import yaml
    cfg = yaml.safe_load((ROOT / 'config/toponet_vitb_1024_wild_road.yaml').read_text())
    cfg.update(PROTOCOL_STATUS='approved', SEED=seed, VARIANT=variant,
        SAM_CKPT_PATH=str(SAM), OPTIMIZER='AdamW', WEIGHT_DECAY=0.01,
        DATA_ROOT=str(CACHE), OUTPUT_ROOT=str(OUT), UPSTREAM_COMMIT=UPSTREAM,
        CHECKPOINT_POLICY='best_and_terminal_full_state', TEST_ROLE='validation_and_calibration')
    flags = {'no_path':'USE_PATH_FEATURES', 'no_geometry':'USE_GEOMETRIC_FEATURES', 'no_edge_bias':'USE_EDGE_BIAS'}
    if variant in flags:
        cfg[flags[variant]] = False
    elif variant != 'full':
        raise ValueError(variant)
    return cfg

def require_gate(config):
    if config.get('PROTOCOL_STATUS') != 'approved':
        raise RuntimeError('Formal protocol is not approved')
    gate = json.loads((OUT / 'evidence/preflight.json').read_text())
    if gate['status'] != 'PASS' or gate['source_sha256'] != source_identity()['sha256']:
        raise RuntimeError('Missing/stale preflight source binding')
    if digest(config) not in gate['approved_configs']:
        raise RuntimeError('Config is not bound to the preflight')
    manifest = OUT / 'evidence/data_manifest.json'
    if sha(manifest) != gate['data_manifest_sha256']:
        raise RuntimeError('Data manifest changed')
    return gate
