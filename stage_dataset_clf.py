"""
Audio-only 4-way dataset classifier.

训练 CNN6 判断样本来自 ESC-50 / GTZAN / SpeechCommandsV1 / FluentSpeechCommands。
推理时可查表映射到 expert：ESC/GTZAN→beats，Speech/Fluent→whisper。

示例:
  python stage_dataset_clf.py --out_dir outputs/dataset_clf
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CKPT_DATASET_CLF, DATASET_NAMES, DEFAULT_FIXED_AUDIO_LEN
from data_loader import MultiDatasetIndexDataset, UniformMultiDatasetBatchSampler
from dataset_clf_common import (
    DATASET_ID_TO_NAME,
    build_audio_only_datasets,
    build_dataset_clf,
    make_audio_clf_collate,
)


@torch.no_grad()
def evaluate(model, loader, device) -> Dict:
    model.eval()
    total = 0
    correct = 0
    per_ds = {n: {"n": 0, "correct": 0} for n in DATASET_NAMES}
    confusion = torch.zeros(len(DATASET_NAMES), len(DATASET_NAMES), dtype=torch.long)

    for batch in loader:
        audio = batch["audio"].to(device)
        target = batch["dataset_id"].to(device)
        pred = model(audio).argmax(dim=1)
        total += target.size(0)
        correct += int((pred == target).sum().item())
        for i, ds_name in enumerate(batch["dataset"]):
            per_ds[ds_name]["n"] += 1
            if int(pred[i]) == int(target[i]):
                per_ds[ds_name]["correct"] += 1
            confusion[int(target[i]), int(pred[i])] += 1

    acc = correct / max(1, total)
    per_ds_acc = {k: v["correct"] / max(1, v["n"]) for k, v in per_ds.items()}
    return {
        "acc": acc,
        "n": total,
        "per_dataset_acc": per_ds_acc,
        "confusion": confusion.tolist(),
        "confusion_labels": DATASET_NAMES,
    }


def train_dataset_clf(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fixed_audio_len = args.fixed_audio_len if args.fixed_audio_len > 0 else None
    print(f"fixed_audio_len: {fixed_audio_len or 'batch-max'}")
    print(f"datasets: {DATASET_NAMES}")

    train_datasets = build_audio_only_datasets("train")
    valid_datasets = build_audio_only_datasets("valid")
    for ds in train_datasets:
        print(f"  train {ds.dataset_name}: {len(ds)} samples")
    for ds in valid_datasets:
        print(f"  valid {ds.dataset_name}: {len(ds)} samples")

    collate = make_audio_clf_collate(fixed_audio_len)
    train_wrapper = MultiDatasetIndexDataset(train_datasets)
    valid_wrapper = MultiDatasetIndexDataset(valid_datasets)
    train_sampler = UniformMultiDatasetBatchSampler(
        train_datasets, batch_size=args.batch_size, seed=args.seed
    )
    valid_sampler = UniformMultiDatasetBatchSampler(
        valid_datasets, batch_size=args.batch_size, seed=args.seed + 1
    )
    train_loader = DataLoader(
        train_wrapper,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate,
    )
    valid_loader = DataLoader(
        valid_wrapper,
        batch_sampler=valid_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate,
    )

    model = build_dataset_clf(num_datasets=len(DATASET_NAMES)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        run_loss = 0.0
        run_acc = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"[DatasetClf] Epoch {epoch}"):
            audio = batch["audio"].to(device)
            target = batch["dataset_id"].to(device)
            logits = model(audio)
            loss = F.cross_entropy(logits, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            run_loss += float(loss.item())
            run_acc += float((logits.argmax(dim=1) == target).float().mean().item())
            n_batches += 1

        scheduler.step()
        val_metrics = evaluate(model, valid_loader, device)
        saved = False
        if val_metrics["acc"] > best_val:
            best_val = val_metrics["acc"]
            saved = True
            ckpt = {
                "model": model.state_dict(),
                "dataset_names": DATASET_NAMES,
                "args": vars(args),
            }
            torch.save(ckpt, os.path.join(args.out_dir, "best_dataset_clf.pt"))

        log = {
            "experiment": "audio_dataset_clf",
            "epoch": epoch,
            "train_loss": round(run_loss / max(1, n_batches), 6),
            "train_acc": round(run_acc / max(1, n_batches), 6),
            "val_acc": round(val_metrics["acc"], 6),
            "val_per_dataset_acc": {k: round(v, 6) for k, v in val_metrics["per_dataset_acc"].items()},
            "val_confusion": val_metrics["confusion"],
            "best_val_acc": round(best_val, 6),
        }
        with open(os.path.join(args.out_dir, "dataset_clf_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2, ensure_ascii=False)

        print(
            f"Epoch {epoch} | train_loss={log['train_loss']:.4f} train_acc={log['train_acc']:.4f} "
            f"| val_acc={val_metrics['acc']:.4f} best={best_val:.4f}"
            + (" *" if saved else "")
        )

    ckpt = {"model": model.state_dict(), "dataset_names": DATASET_NAMES, "args": vars(args)}
    torch.save(ckpt, os.path.join(args.out_dir, "last_dataset_clf.pt"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Audio-only 4-way dataset classifier")
    p.add_argument("--out_dir", type=str, default=str(CKPT_DATASET_CLF.parent))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--fixed_audio_len", type=int, default=DEFAULT_FIXED_AUDIO_LEN)
    return p


if __name__ == "__main__":
    train_dataset_clf(build_parser().parse_args())
