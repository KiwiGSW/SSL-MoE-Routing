import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset, Sampler


def _scan_rel_audio_from_feature_dir(feature_dir: str, split: str) -> List[str]:
    """
    无 CSV 时，从特征目录反推样本列表（.npy -> .wav 逻辑名）。
    优先使用对应 split 子目录；若不存在则回退全量。
    """
    split_dir = os.path.join(feature_dir, split)
    if os.path.isdir(split_dir):
        root = split_dir
        prefix = f"{split}/"
        paths = []
        for r, _, files in os.walk(root):
            for fn in files:
                if fn.lower().endswith(".npy"):
                    rel = os.path.relpath(os.path.join(r, fn), root).replace("\\", "/")
                    paths.append(prefix + rel.replace(".npy", ".wav"))
        return sorted(paths)

    paths = []
    for r, _, files in os.walk(feature_dir):
        for fn in files:
            if fn.lower().endswith(".npy"):
                rel = os.path.relpath(os.path.join(r, fn), feature_dir).replace("\\", "/")
                paths.append(rel.replace(".npy", ".wav"))
    return sorted(paths)


def _build_samples_with_optional_csv(dataset_dir: str, split: str, feature_dirs: List[str]) -> List[Tuple[str, int]]:
    """
    返回 [(rel_audio_path, label)]。
    - 有 CSV: 使用 CSV 中的 file + label
    - 无 CSV: 从特征目录扫描得到 wav 逻辑名，标签从 ``audio/<split>/*.tar.gz`` 内 JSON 读取（与 ``eval_svm_probe.NpySplitDataset`` 一致）
    """
    split_file = os.path.join(dataset_dir, f"{split}.csv")
    if os.path.exists(split_file):
        df = pd.read_csv(split_file)
        if "file" not in df.columns:
            for c in ("relpath", "path", "filename"):
                if c in df.columns:
                    df = df.rename(columns={c: "file"})
                    break
        if "label" not in df.columns:
            if "target" in df.columns:
                df = df.rename(columns={"target": "label"})
        if "file" not in df.columns or "label" not in df.columns:
            raise ValueError(f"Bad csv format: {split_file}, columns={list(df.columns)}")
        df["file"] = df["file"].astype(str).str.replace("audio/", "", regex=False)
        return list(zip(df["file"], df["label"]))

    ref_dir = feature_dirs[0]
    rel_files = _scan_rel_audio_from_feature_dir(ref_dir, split=split)
    from tar_labels import build_stem_to_label_map

    stem_to_label = build_stem_to_label_map(dataset_dir, split)
    return _pair_rel_wav_paths_with_tar_label_ids(rel_files, stem_to_label)


def _pair_rel_wav_paths_with_tar_label_ids(rel_files: List[str], stem_to_label: Dict[str, str]) -> List[Tuple[str, int]]:
    """将 ``train/xxx.wav`` 等与 tar 内 json stem 对齐，标签字符串映射为 0..C-1（与 NpySplitDataset 一致）。"""
    missing = [rel for rel in rel_files if Path(rel).stem not in stem_to_label]
    if missing:
        raise RuntimeError(
            f"{len(missing)} 条特征对应的 wav 名在 audio tar 中无 JSON 标签（前 3 条）: {missing[:3]}"
        )
    uniq = sorted({stem_to_label[Path(rel).stem] for rel in rel_files})
    label2id = {k: i for i, k in enumerate(uniq)}
    return [(rel, label2id[stem_to_label[Path(rel).stem]]) for rel in rel_files]


def pad_crop_audio(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """Pad with zeros or crop head to a fixed sample length."""
    if x.numel() < target_len:
        x = torch.cat([x, torch.zeros(target_len - x.numel(), dtype=x.dtype)], dim=0)
    elif x.numel() > target_len:
        x = x[:target_len]
    return x


def collate_fn(batch, fixed_audio_len: int | None = None):
    if len(batch) == 0:
        return {}
    out = {}
    keys = batch[0].keys()

    if "audio" in keys:
        padded = []
        for item in batch:
            if "audio" not in item:
                continue
            x = item["audio"]
            if fixed_audio_len is not None:
                x = pad_crop_audio(x, fixed_audio_len)
            padded.append(x)
        if fixed_audio_len is None:
            max_len = max(x.numel() for x in padded) if padded else 0
            padded = [
                pad_crop_audio(x, max_len) if x.numel() < max_len else x for x in padded
            ]
        out["audio"] = torch.stack(padded, dim=0) if padded else None

    for k in keys:
        if k == "audio":
            continue
        vals = [item[k] for item in batch]
        if torch.is_tensor(vals[0]):
            shapes = [tuple(v.shape) for v in vals]
            if len(set(shapes)) == 1:
                out[k] = torch.stack(vals, dim=0)
            elif all(v.dim() == 1 for v in vals):
                max_len = max(v.numel() for v in vals)
                padded = []
                for v in vals:
                    if v.numel() < max_len:
                        v = torch.cat([v, torch.zeros(max_len - v.numel(), dtype=v.dtype)], dim=0)
                    padded.append(v)
                out[k] = torch.stack(padded, dim=0)
            else:
                out[k] = vals
        else:
            out[k] = vals
    return out


def make_collate_fn(fixed_audio_len: int | None = None):
    def _collate(batch):
        return collate_fn(batch, fixed_audio_len=fixed_audio_len)

    return _collate


class ESC50LikeDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        sr: int = 16000,
        split: str = "train",
        model_list: List[str] = None,
        audio: bool = False,
        fusion: bool = False,
        dataset_name: str = None,
    ):
        self.model_list = model_list or ["beats", "whisper_large_v3"]
        self.audio = audio
        self.fusion = fusion
        self.sr = sr
        self.dataset_dir = dataset_dir
        self.dataset_name = dataset_name or dataset_dir.replace("\\", "/").rstrip("/").split("/")[-1]
        self.audio_dir = os.path.join(dataset_dir, "audio")
        self.feature_dirs = [os.path.join(dataset_dir, m) for m in self.model_list]
        self.cache: Dict[int, Dict] = {}
        self.data = _build_samples_with_optional_csv(dataset_dir, split, self.feature_dirs)
        self.num_classes = int(max((int(x[1]) for x in self.data), default=-1)) + 1 if len(self.data) > 0 else 0

    def __len__(self):
        return len(self.data)

    def _resolve_feature_path(self, feature_dir: str, audio_name: str) -> str:
        base = os.path.splitext(audio_name)[0]
        p1 = os.path.join(feature_dir, f"{base}.npy")
        if os.path.exists(p1):
            return p1
        if "__" in base:
            p2 = os.path.join(feature_dir, f"{base.split('__', 1)[1]}.npy")
            if os.path.exists(p2):
                return p2
        raise FileNotFoundError(f"Feature missing for {audio_name} in {feature_dir}")

    def __getitem__(self, idx):
        n = len(self.data)
        for step in range(n):
            j = (idx + step) % n
            if j in self.cache:
                features = dict(self.cache[j])
                features["dataset"] = self.dataset_name
                return features

            audio_name, label = self.data[j]
            features = {}
            fusion_feat = []
            try:
                for fd in self.feature_dirs:
                    mname = os.path.basename(fd)
                    feat = np.load(self._resolve_feature_path(fd, audio_name)).reshape(1, -1)
                    feat_t = torch.tensor(feat, dtype=torch.float32)
                    features[mname] = feat_t
                    fusion_feat.append(feat)

                if self.fusion:
                    features["fusion"] = torch.tensor(np.concatenate(fusion_feat, axis=-1), dtype=torch.float32)
                features["label"] = torch.tensor(label, dtype=torch.long)

                if self.audio:
                    wav, sr = torchaudio.load(os.path.join(self.audio_dir, audio_name))
                    if wav.size(0) > 1:
                        wav = wav.mean(dim=0, keepdim=True)
                    if sr != self.sr:
                        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sr)(wav)
                    features["audio"] = wav.view(-1).float()

                self.cache[j] = {k: v for k, v in features.items()}
                features["dataset"] = self.dataset_name
                return features
            except (EOFError, ValueError, OSError, FileNotFoundError) as exc:
                print(f"[WARN] skip bad sample {self.dataset_name}:{audio_name} | {exc}")
                continue

        raise RuntimeError(f"All samples failed in dataset {self.dataset_name}")


class SpeechCommandsDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        sr: int = 16000,
        split: str = "train",
        model_list: List[str] = None,
        audio: bool = False,
        fusion: bool = False,
        dataset_name: str = None,
    ):
        self.model_list = model_list or ["beats", "whisper_large_v3"]
        self.audio = audio
        self.fusion = fusion
        self.sr = sr
        self.dataset_dir = dataset_dir
        self.dataset_name = dataset_name or dataset_dir.replace("\\", "/").rstrip("/").split("/")[-1]
        self.audio_dir = os.path.join(dataset_dir, "audio")
        self.feature_dirs = [os.path.join(dataset_dir, m) for m in self.model_list]
        self.cache: Dict[int, Dict] = {}
        self.data = _build_samples_with_optional_csv(dataset_dir, split, self.feature_dirs)
        self.num_classes = int(max((int(x[1]) for x in self.data), default=-1)) + 1 if len(self.data) > 0 else 0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        n = len(self.data)
        for step in range(n):
            j = (idx + step) % n
            if j in self.cache:
                features = dict(self.cache[j])
                features["dataset"] = self.dataset_name
                return features

            audio_name, label = self.data[j]
            features = {}
            fusion_feat = []
            rel = audio_name.replace("\\", "/")
            try:
                for fd in self.feature_dirs:
                    mname = os.path.basename(fd)
                    feat_path = os.path.join(fd, rel.replace(".wav", ".npy"))
                    feat = np.load(feat_path).reshape(1, -1)
                    feat_t = torch.tensor(feat, dtype=torch.float32)
                    features[mname] = feat_t
                    fusion_feat.append(feat)

                if self.fusion:
                    features["fusion"] = torch.tensor(np.concatenate(fusion_feat, axis=-1), dtype=torch.float32)
                features["label"] = torch.tensor(label, dtype=torch.long)

                if self.audio:
                    wav, sr = torchaudio.load(os.path.join(self.audio_dir, audio_name))
                    if wav.size(0) > 1:
                        wav = wav.mean(dim=0, keepdim=True)
                    if sr != self.sr:
                        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sr)(wav)
                    features["audio"] = wav.view(-1).float()

                self.cache[j] = {k: v for k, v in features.items()}
                features["dataset"] = self.dataset_name
                return features
            except (EOFError, ValueError, OSError, FileNotFoundError) as exc:
                print(f"[WARN] skip bad sample {self.dataset_name}:{audio_name} | {exc}")
                continue

        raise RuntimeError(f"All samples failed in dataset {self.dataset_name}")


class MultiDatasetIndexDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return sum(len(d) for d in self.datasets)

    def __getitem__(self, index):
        if isinstance(index, tuple) and len(index) == 2:
            ds_idx, sample_idx = index
            return self.datasets[ds_idx][sample_idx]
        i = int(index)
        for ds in self.datasets:
            if i < len(ds):
                return ds[i]
            i -= len(ds)
        raise IndexError(index)


class UniformMultiDatasetBatchSampler(Sampler):
    def __init__(self, datasets, batch_size, drop_last=False, seed=0):
        self.datasets = datasets
        self.batch_size = int(batch_size)
        self.drop_last = drop_last
        self.seed = int(seed)
        self.num_datasets = len(datasets)
        if self.num_datasets <= 0:
            raise ValueError("datasets must be non-empty")
        if self.batch_size < self.num_datasets:
            raise ValueError("batch_size must be >= num_datasets")
        self.per_ds = self.batch_size // self.num_datasets
        self.remainder = self.batch_size % self.num_datasets
        self.num_batches = math.ceil(max(len(d) for d in datasets) / max(1, self.per_ds))
        self._epoch = 0

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        pools, ptrs = [], []
        for ds in self.datasets:
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            pools.append(idxs)
            ptrs.append(0)

        def next_indices(ds_i, k):
            out = []
            while len(out) < k:
                if ptrs[ds_i] >= len(pools[ds_i]):
                    idxs = list(range(len(self.datasets[ds_i])))
                    rng.shuffle(idxs)
                    pools[ds_i] = idxs
                    ptrs[ds_i] = 0
                out.append(pools[ds_i][ptrs[ds_i]])
                ptrs[ds_i] += 1
            return out

        for _ in range(self.num_batches):
            batch = []
            for ds_i in range(self.num_datasets):
                k = self.per_ds + (1 if ds_i < self.remainder else 0)
                for si in next_indices(ds_i, k):
                    batch.append((ds_i, si))
            rng.shuffle(batch)
            if len(batch) == self.batch_size or (not self.drop_last and len(batch) > 0):
                yield batch


def build_mixed_dataloaders(
    dataset_specs,
    split,
    model_list=("beats", "whisper_large_v3"),
    batch_size=128,
    num_workers=8,
    pin_memory=True,
    audio=False,
    fusion=False,
    seed=0,
    fixed_audio_len: int | None = None,
):
    datasets = []
    for spec in dataset_specs:
        name = spec["name"]
        ddir = spec["dir"]
        dtype = spec.get("type", "esc50_like")
        if dtype == "speechcommands":
            ds = SpeechCommandsDataset(ddir, split=split, model_list=list(model_list), audio=audio, fusion=fusion, dataset_name=name)
        else:
            ds = ESC50LikeDataset(ddir, split=split, model_list=list(model_list), audio=audio, fusion=fusion, dataset_name=name)
        datasets.append(ds)

    wrapper = MultiDatasetIndexDataset(datasets)
    sampler = UniformMultiDatasetBatchSampler(datasets, batch_size=batch_size, drop_last=False, seed=seed)
    loader = DataLoader(
        wrapper,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=make_collate_fn(fixed_audio_len=fixed_audio_len),
    )
    num_classes = {ds.dataset_name: ds.num_classes for ds in datasets}
    return loader, num_classes, datasets

