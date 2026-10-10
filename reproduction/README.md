# WildRoad author-code reproduction, 2026-10-10

This is the user-approved, deliberately non-held-out author-code protocol:
train+val patches are training data; test patches select checkpoints and
thresholds; 34 original test scenes supply graph metrics. Do not describe the
result as independent generalization. The paper is arXiv:2512.10416v3.

Official upstream: `765c8786d756e0b63d5385e3ddcc44f05e1dfa5f`.
The original model/loss/optimizer/augmentation/sampler/decoder mathematics are
unchanged. `git diff 765c8786 -- datasets/wildroad.py model.py inferencer.py`
shows path configuration, missing-input failures, threshold dump failures and
CUDA-synchronized timing. Optional NO_SAM/detectron2 and A*/tcod code paths are
disabled with raising sentinels, not reimplementations.

The wrappers use the sealed Highcold cu121 environment and do not install or
inherit the historical MaGRoad environment. Every command runs through:

```bash
bash reproduction/run.sh SCRIPT.py [arguments]
```

Validation and execution order:

1. `validate_data.py`: TOS compressed-archive integrity, raw byte correspondence,
   all native GLG reconstructions and mask rasterizations, SAM hash and RAM cache.
2. `checks.py`: best/terminal independence under worsening validation, complete
   optimizer/scheduler restoration, coordinate coverage and native metric fixtures.
3. `train_run.py --mode smoke` and `--resume --smoke-epochs 2`; repeat smoke for
   `--variant no_path`, `no_geometry`, `no_edge_bias`. Diagnostics keep the native
   25-epoch LR schedule but stop after the requested diagnostic boundary.
4. `calibrate_run.py --run full-s3407 --smoke`, then `inference_checks.py`.
5. `freeze_preflight.py`: bind all six approved configs to code and data hashes.
6. `pipeline.py`: six serial train/calibration/inference/metric jobs, plus fast
   inference for all three full-model seeds. `pipeline.py --resume` explicitly
   continues a failed sequence, preserving failed-stage evidence.

Persistent artifacts are outside this repository:
`/vepfs-mlp2/queue010/20262202592/outputs/magroad-reproduction-20261010`.
Read `status.json` for supervisor state, `pipeline.jsonl` for stage transitions,
`runs/*/progress.json` for training progress, and `evidence/preflight.json` for
formal authorization and evidence hashes. `report.md` and `results.json` are
generated from completed stages; incomplete jobs are not represented as results.

Each run retains only best.ckpt and terminal.ckpt, both full-state and atomically
replaced. Terminal is saved every completed epoch even if validation worsens;
Lightning 2.6's default save_last behavior does not guarantee this. Main-process
RNG and optimizer/scheduler/AMP state are restored. Native persistent workers
restart on process recovery, so bitwise sample-sequence replay is not claimed.

The official metric wrappers exclude zero APLS and some F1 values. Both official
aggregates and all-scene means are reported. Three metric repetitions are kept
separate from training-seed variance. Native TOPO need not give exactly 1 for
an identical resampled synthetic graph; its behavior is recorded without a fix.

Existing TOS archives and RAM data were verified, so no new dataset download
was necessary. If material is missing later, first use a new TOS version prefix:
disable HTTP_PROXY/HTTPS_PROXY/ALL_PROXY and lowercase equivalents, explicitly
disable client proxy inheritance, and fail if direct download fails. Never
overwrite historical TOS objects. Stage into RAM only before a run and rerun
validation; never train against the object-store mount.
