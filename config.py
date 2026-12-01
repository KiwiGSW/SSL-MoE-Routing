"""Shared paths and constants for baseline3_final."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
RESULTS = ROOT / "results"

# Directory that contains ESC-50/, GTZAN/, SpeechCommandsV1/, FluentSpeechCommands/.
# Defaults to a sibling of this repo; override with MOE_SSL_DATA_ROOT if needed.
DATA_ROOT = Path(os.environ.get("MOE_SSL_DATA_ROOT", str(ROOT.parent / "xares_llm_data")))
DATASET_SPECS = [
    {"name": "ESC-50", "dir": str(DATA_ROOT / "ESC-50"), "type": "esc50_like"},
    {"name": "GTZAN", "dir": str(DATA_ROOT / "GTZAN"), "type": "esc50_like"},
    {"name": "SpeechCommandsV1", "dir": str(DATA_ROOT / "SpeechCommandsV1"), "type": "speechcommands"},
    {"name": "FluentSpeechCommands", "dir": str(DATA_ROOT / "FluentSpeechCommands"), "type": "esc50_like"},
]
DATASET_NAMES = [x["name"] for x in DATASET_SPECS]
DATASET_NAME_TO_SPEC = {x["name"].lower(): x for x in DATASET_SPECS}
DATASET_DIRS = {x["name"]: x["dir"] for x in DATASET_SPECS}

MODEL_LIST = ["beats", "whisper_large_v3"]
EXPERT_DIMS: Dict[str, int] = {"beats": 768, "whisper_large_v3": 1280}

DEFAULT_FIXED_AUDIO_LEN = 160000  # 10s @ 16kHz

# 训练超参（与 baseline3 / baseline3_valid 成功 run 对齐）
STAGE2_GATE_ENTROPY_REG = 0.01
STAGE2_GATE_BALANCE_REG = 0.03
WAVGATE_GATE_ENTROPY_REG = 0.01
WAVGATE_SSL_BALANCE_REG = 0.003      # exp2 对照
WAVGATE_DISTILL_BALANCE_REG = 0.0    # feature-gate 路由监督主方案
WAVGATE_ROUTE_SUP_REG = 1.0

# Checkpoint layout (all under outputs/)
CKPT_STAGE1 = OUTPUTS / "stage1" / "best_stage1_ssl.pt"
CKPT_STAGE2_GATE_ONLY = OUTPUTS / "stage2_gate_only" / "best_stage2_ssl_moe.pt"
CKPT_STAGE2_FINETUNE = OUTPUTS / "stage2_finetune" / "best_stage2_ssl_moe.pt"
CKPT_WAVGATE_SSL = OUTPUTS / "wavgate_ssl" / "best_wavgate.pt"
CKPT_WAVGATE_DISTILL = OUTPUTS / "wavgate_distill" / "best_wavgate.pt"
CKPT_WAVGATE_ROUTE_ONLY = OUTPUTS / "wavgate_route_only" / "best_wavgate.pt"
CKPT_DATASET_CLF = OUTPUTS / "dataset_clf" / "best_dataset_clf.pt"
