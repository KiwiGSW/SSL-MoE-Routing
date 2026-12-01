"""Audio-only 4-way dataset classifier (shared constants + dataset)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torchaudio
from torch.utils.data import Dataset

from data_loader import _build_samples_with_optional_csv, pad_crop_audio
from panns_cnn6_gate import PannsCnn6GatingNet

from config import DATASET_DIRS, DATASET_SPECS

DATASET_SPECS = DATASET_SPECS  # re-export for build_audio_only_datasets
DATASET_NAMES = [x["name"] for x in DATASET_SPECS]
DATASET_NAME_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(DATASET_NAMES)}
DATASET_ID_TO_NAME: Dict[int, str] = {i: n for n, i in DATASET_NAME_TO_ID.items()}

# Downstream expert oracle via dataset lookup
DATASET_TO_EXPERT: Dict[str, str] = {
    "ESC-50": "beats",
    "GTZAN": "beats",
    "SpeechCommandsV1": "whisper_large_v3",
    "FluentSpeechCommands": "whisper_large_v3",
}
EXPERT_NAMES = ["beats", "whisper_large_v3"]
EXPERT_TO_ID = {e: i for i, e in enumerate(EXPERT_NAMES)}


class AudioOnlyDataset(Dataset):
    """Load wav only; label = dataset_id (0..3)."""

    def __init__(
        self,
        dataset_dir: str,
        dataset_name: str,
        dataset_id: int,
        split: str = "train",
        sr: int = 16000,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.dataset_name = dataset_name
        self.dataset_id = dataset_id
        self.split = split
        self.sr = sr
        self.audio_dir = os.path.join(dataset_dir, "audio")
        feature_dirs = [os.path.join(dataset_dir, "beats")]
        self.samples: List[Tuple[str, int]] = _build_samples_with_optional_csv(
            dataset_dir, split, feature_dirs
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        n = len(self.samples)
        for step in range(n):
            j = (idx + step) % n
            audio_name, _task_label = self.samples[j]
            try:
                wav_path = os.path.join(self.audio_dir, audio_name)
                wav, wav_sr = torchaudio.load(wav_path)
                if wav.size(0) > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                if wav_sr != self.sr:
                    wav = torchaudio.transforms.Resample(orig_freq=wav_sr, new_freq=self.sr)(wav)
                return {
                    "audio": wav.view(-1).float(),
                    "dataset_id": torch.tensor(self.dataset_id, dtype=torch.long),
                    "dataset": self.dataset_name,
                }
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"[WARN] skip {self.dataset_name}:{audio_name} | {exc}")
                continue
        raise RuntimeError(f"All samples failed in {self.dataset_name}/{self.split}")


def build_audio_only_datasets(split: str) -> List[AudioOnlyDataset]:
    out = []
    for spec in DATASET_SPECS:
        out.append(
            AudioOnlyDataset(
                dataset_dir=spec["dir"],
                dataset_name=spec["name"],
                dataset_id=DATASET_NAME_TO_ID[spec["name"]],
                split=split,
            )
        )
    return out


def collate_audio_clf(batch: List[dict], fixed_audio_len: int | None) -> dict:
    audios = []
    ids = []
    names = []
    for item in batch:
        x = item["audio"]
        if fixed_audio_len is not None:
            x = pad_crop_audio(x, fixed_audio_len)
        audios.append(x)
        ids.append(item["dataset_id"])
        names.append(item["dataset"])
    if fixed_audio_len is None and audios:
        max_len = max(a.numel() for a in audios)
        audios = [pad_crop_audio(a, max_len) if a.numel() < max_len else a for a in audios]
    return {
        "audio": torch.stack(audios, dim=0),
        "dataset_id": torch.stack(ids, dim=0),
        "dataset": names,
    }


def make_audio_clf_collate(fixed_audio_len: int | None):
    def _fn(batch):
        return collate_audio_clf(batch, fixed_audio_len)

    return _fn


def build_dataset_clf(num_datasets: int = 4) -> PannsCnn6GatingNet:
    return PannsCnn6GatingNet(num_experts=num_datasets)


def dataset_id_to_expert_id(dataset_id: int) -> int:
    name = DATASET_ID_TO_NAME[int(dataset_id)]
    return EXPERT_TO_ID[DATASET_TO_EXPERT[name]]


def expert_id_to_name(expert_id: int) -> str:
    return EXPERT_NAMES[int(expert_id)]
