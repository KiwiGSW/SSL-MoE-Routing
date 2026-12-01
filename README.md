# SSL-MoE-Routing

Dataset-aware routing for multi-expert audio representations: a staged self-supervised
MoE that freezes the mapper and learns **which frozen expert (BEATs vs. Whisper) to use
for each input**, plus a lightweight wav-domain gate that reproduces that routing from
raw audio.

This repository contains the architecture and training code for the `baseline3_final`
experiment. Evaluation scripts, figures, result dumps, logs and checkpoints are kept out
of version control; see [`EXPERIMENT.md`](EXPERIMENT.md) for the full experiment notes.

## Pipeline

```
Stage 1  SSL alignment (no MoE)
   └─ mapper: raw audio → two frozen expert spaces (BEATs, Whisper)

Stage 2  Feature-gate MoE
   ├─ gate_only    mapper frozen, MLP gate on pooled features + MAM   (main)
   └─ finetune     joint fine-tuning                                  (negative control)

Stage 3  Wav-Gate (mapper frozen, CNN6 sees raw waveform)
   ├─ wavgate_ssl        pure SSL / MAM only
   └─ wavgate_distill    + hard-route distillation from Stage 2      (main)

Stage 4  Dataset 4-class classifier (capacity upper bound)
```

Oracle routing: `ESC-50`, `GTZAN` → BEATs; `SpeechCommandsV1`,
`FluentSpeechCommands` → Whisper.

## Results (test split, full experiment)

| Run | ESC-50 | GTZAN | SpeechCommandsV1 | FluentSpeechCommands |
|---|---:|---:|---:|---:|
| `stage2_gate_only` (main) | **0.9100** | 0.7552 | 0.9694 | 0.9019 |
| `stage2_finetune` (negative control) | 0.6825 | 0.6931 | 0.9703 | 0.8967 |
| `wavgate_ssl` | 0.6100 | 0.7517 | 0.9555 | 0.7793 |
| `wavgate_distill` (main) | **0.9075** | 0.7552 | 0.9696 | 0.9056 |

Routing accuracy vs. oracle: `wavgate_distill` **0.9997**, `stage2_gate_only` 0.9967,
`wavgate_ssl` 0.9483. Dataset 4-class upper bound: **0.9983** test accuracy.

## Repository layout

```
config.py                 paths, dataset specs, checkpoints, hyper-parameters
model.py                  Stage1SSLAligner / Stage2MoESSL / WavGateMoESSL
tokenizer.py              frozen BEATs + Whisper feature extraction
data_loader.py            dataset readers and clip sampling
panns_cnn6_gate.py        CNN6 backbone used by the wav-domain gate
dataset_clf_common.py     shared dataset-classifier plumbing

stage1.py                 Stage 1 SSL alignment
stage2_feature_gate.py    Stage 2 feature-gate MoE
stage_wavgate.py          Stage 3 wav-gate (SSL / distillation)
stage_dataset_clf.py      Stage 4 dataset classifier

_bootstrap.py             puts this directory on sys.path
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Datasets are not included. Lay them out as siblings of this repository (or point
`MOE_SSL_DATA_ROOT` elsewhere):

```
xares_llm_data/
├── ESC-50/
├── GTZAN/
├── SpeechCommandsV1/
└── FluentSpeechCommands/
```

```bash
export MOE_SSL_DATA_ROOT=/path/to/xares_llm_data
```

`config.py` defaults to `../xares_llm_data` relative to this repository.

## Training

```bash
# Stage 1
python stage1.py --out_dir outputs/stage1

# Stage 2 — main
python stage2_feature_gate.py --gate_only \
  --stage1_ckpt outputs/stage1/best_stage1_ssl.pt \
  --out_dir outputs/stage2_gate_only

# Stage 2 — negative control
python stage2_feature_gate.py \
  --stage1_ckpt outputs/stage1/best_stage1_ssl.pt \
  --out_dir outputs/stage2_finetune

# Stage 3 — pure SSL
python stage_wavgate.py \
  --mapper_ckpt outputs/stage1/best_stage1_ssl.pt \
  --out_dir outputs/wavgate_ssl \
  --gate_balance_reg 0.0

# Stage 3 — distillation (main)
python stage_wavgate.py \
  --mapper_ckpt outputs/stage1/best_stage1_ssl.pt \
  --feature_gate_ckpt outputs/stage2_gate_only/best_stage2_ssl_moe.pt \
  --feature_gate_distill_reg 1.0 \
  --ckpt_by_route_acc \
  --out_dir outputs/wavgate_distill

# Stage 4
python stage_dataset_clf.py --out_dir outputs/dataset_clf
```

## Default hyper-parameters

- `fixed_audio_len = 160000` (10 s @ 16 kHz), used consistently in training and eval.
- Stage 2 (`gate_only` / `finetune`): `gate_entropy_reg=0.01`, `gate_balance_reg=0.03`.
- Wav-gate SSL control: `gate_entropy_reg=0.01`, `gate_balance_reg=0.003`.
- Wav-gate distillation: `feature_gate_distill_reg=1.0`, `gate_balance_reg=0.0`,
  checkpoint selected by route accuracy.

## Notes

- Checkpoints are not versioned (about 520 MB). Do not mix checkpoints trained in
  different copies of this repository; the `PannsCnn6GatingNet` layout has changed
  across versions.
- The evaluation entry points (`eval_*.py`), `extract_analysis.py`, figures, results and
  run scripts are intentionally omitted from this repository.
