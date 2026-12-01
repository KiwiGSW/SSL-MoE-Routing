"""
Stage1 (baseline3):
- Multi-dataset mixed training
- SSL alignment warmup
- No MoE gating competition
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import CKPT_STAGE1, DATASET_NAME_TO_SPEC, DATASET_NAMES, EXPERT_DIMS, MODEL_LIST
from tokenizer import (
    RandomProjectionTokenizer,
    load_tokenizer_from_ssl_checkpoint,
    random_mask_indices,
    ssl_train_checkpoint_dict,
)

from data_loader import build_mixed_dataloaders
from model import Stage1SSLAligner


def _masked_ce_per_sample(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # logits: [B,T,K], targets: [B,T], mask: [B,T] -> [B]
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B,T]
    masked = nll * mask.float()
    denom = mask.sum(dim=1).clamp_min(1).float()
    return masked.sum(dim=1) / denom


def _avg_dict(sum_dict: Dict[str, float], cnt_dict: Dict[str, int]) -> Dict[str, float]:
    out = {}
    for k, v in sum_dict.items():
        c = cnt_dict.get(k, 0)
        out[k] = v / max(1, c)
    return out


@torch.no_grad()
def evaluate_ssl(model: Stage1SSLAligner, loader, tokenizer, mask_ratio: float, device: torch.device):
    model.eval()
    total_loss = {e: 0.0 for e in MODEL_LIST}
    ds_sum: Dict[str, float] = {}
    ds_cnt: Dict[str, int] = {}
    total_steps = 0
    for batch in loader:
        batch_ds: List[str] = batch["dataset"]
        expert_per_sample = {}
        for e in MODEL_LIST:
            x = batch[e].to(device)
            tokens = model.mappers[e](x)
            targets = tokenizer(tokens.detach())
            mask = random_mask_indices(tokens.size(0), tokens.size(1), mask_ratio, device)
            logits = model.ssl_head(model.apply_mask_token(tokens, mask))
            loss_e_sample = _masked_ce_per_sample(logits, targets, mask)
            expert_per_sample[e] = loss_e_sample
            total_loss[e] += float(loss_e_sample.mean().item())
        sample_mean = torch.stack([expert_per_sample[e] for e in MODEL_LIST], dim=0).mean(dim=0)  # [B]
        for i, ds in enumerate(batch_ds):
            ds_sum[ds] = ds_sum.get(ds, 0.0) + float(sample_mean[i].item())
            ds_cnt[ds] = ds_cnt.get(ds, 0) + 1
        total_steps += 1
    avg = {e: total_loss[e] / max(1, total_steps) for e in MODEL_LIST}
    avg["mean"] = sum(avg.values()) / max(1, len(MODEL_LIST))
    avg_by_dataset = _avg_dict(ds_sum, ds_cnt)
    return avg, avg_by_dataset


def train_stage1(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    selected_specs = [DATASET_NAME_TO_SPEC[n.lower()] for n in selected_names]
    print(f"Using datasets: {[x['name'] for x in selected_specs]}")

    train_loader, _, _ = build_mixed_dataloaders(
        selected_specs,
        split="train",
        model_list=MODEL_LIST,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        audio=False,
        fusion=False,
        seed=args.seed,
    )
    valid_loader, _, _ = build_mixed_dataloaders(
        selected_specs,
        split="valid",
        model_list=MODEL_LIST,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        audio=False,
        fusion=False,
        seed=args.seed + 1,
    )

    model = Stage1SSLAligner(
        expert_dims=EXPERT_DIMS,
        d_model=args.d_model,
        token_len=args.token_len,
        nhead=args.nhead,
        num_layers=args.num_layers,
        codebook_size=args.codebook_size,
        proj_layers=args.proj_layers,
    ).to(device)
    tokenizer = RandomProjectionTokenizer(
        input_dim=args.d_model,
        proj_dim=args.token_proj_dim,
        codebook_size=args.codebook_size,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = {e: 0.0 for e in MODEL_LIST}
        train_ds_sum: Dict[str, float] = {}
        train_ds_cnt: Dict[str, int] = {}
        for batch in tqdm(train_loader, desc=f"[B3-Stage1] Epoch {epoch}"):
            optimizer.zero_grad()
            batch_ds: List[str] = batch["dataset"]
            expert_losses = []
            expert_per_sample = {}
            for e in MODEL_LIST:
                x = batch[e].to(device)
                tokens = model.mappers[e](x)
                targets = tokenizer(tokens.detach())
                mask = random_mask_indices(tokens.size(0), tokens.size(1), args.mask_ratio, device)
                logits = model.ssl_head(model.apply_mask_token(tokens, mask))
                loss_e_sample = _masked_ce_per_sample(logits, targets, mask)
                loss_e = loss_e_sample.mean()
                expert_losses.append(loss_e)
                expert_per_sample[e] = loss_e_sample
                running[e] += float(loss_e.item())
            sample_mean = torch.stack([expert_per_sample[e] for e in MODEL_LIST], dim=0).mean(dim=0)  # [B]
            for i, ds in enumerate(batch_ds):
                train_ds_sum[ds] = train_ds_sum.get(ds, 0.0) + float(sample_mean[i].item())
                train_ds_cnt[ds] = train_ds_cnt.get(ds, 0) + 1
            loss = sample_mean.mean()
            loss.backward()
            optimizer.step()

        scheduler.step()
        train_loss = {e: running[e] / max(1, len(train_loader)) for e in MODEL_LIST}
        train_loss["mean"] = sum(train_loss.values()) / max(1, len(MODEL_LIST))
        train_loss_by_dataset = _avg_dict(train_ds_sum, train_ds_cnt)
        val_loss, val_loss_by_dataset = evaluate_ssl(model, valid_loader, tokenizer, args.mask_ratio, device)

        if val_loss["mean"] < best_val:
            best_val = val_loss["mean"]
            torch.save(
                ssl_train_checkpoint_dict(model, tokenizer, vars(args), EXPERT_DIMS),
                os.path.join(args.out_dir, "best_stage1_ssl.pt"),
            )

        log = {
            "epoch": epoch,
            "train_loss": {k: round(v, 6) for k, v in train_loss.items()},
            "val_loss": {k: round(v, 6) for k, v in val_loss.items()},
            "train_loss_by_dataset": {k: round(v, 6) for k, v in train_loss_by_dataset.items()},
            "val_loss_by_dataset": {k: round(v, 6) for k, v in val_loss_by_dataset.items()},
            "best_val_loss": round(best_val, 6),
        }
        with open(os.path.join(args.out_dir, "stage1_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2, ensure_ascii=False)
        msg_train = " ".join([f"{e}={train_loss[e]:.4f}" for e in MODEL_LIST])
        msg_val = " ".join([f"{e}={val_loss[e]:.4f}" for e in MODEL_LIST])
        print(
            f"Epoch {epoch} | train_mean={train_loss['mean']:.4f} ({msg_train}) "
            f"| val_mean={val_loss['mean']:.4f} ({msg_val})"
        )

    torch.save(
        ssl_train_checkpoint_dict(model, tokenizer, vars(args), EXPERT_DIMS),
        os.path.join(args.out_dir, "last_stage1_ssl.pt"),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("baseline3 stage1 ssl")
    p.add_argument("--out_dir", type=str, default=str(CKPT_STAGE1.parent))
    p.add_argument("--datasets", type=str, default=",".join(DATASET_NAMES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--token_len", type=int, default=8)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--proj_layers", type=int, default=1)
    p.add_argument("--codebook_size", type=int, default=512)
    p.add_argument("--token_proj_dim", type=int, default=256)
    p.add_argument("--mask_ratio", type=float, default=0.75)
    return p


if __name__ == "__main__":
    train_stage1(build_parser().parse_args())

