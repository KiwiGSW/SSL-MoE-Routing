"""
Stage2 feature-gate（mapper 池化特征 → MLP gate → 硬路由 + MAM SSL）

  --gate_only     只训 gate，冻结 mapper（主方案，~88% SVM）
  默认（无 flag）  mapper + gate 联合微调（negative 对比，~80% SVM）

示例:
  python stage2_feature_gate.py --gate_only --out_dir outputs/stage2_gate_only
  python stage2_feature_gate.py --out_dir outputs/stage2_finetune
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
from tqdm import tqdm

from config import CKPT_STAGE2_FINETUNE, CKPT_STAGE1, CKPT_STAGE2_GATE_ONLY, DATASET_NAME_TO_SPEC, DATASET_NAMES, EXPERT_DIMS, MODEL_LIST, STAGE2_GATE_BALANCE_REG, STAGE2_GATE_ENTROPY_REG
from data_loader import build_mixed_dataloaders
from model import Stage2MoESSL
from tokenizer import (
    RandomProjectionTokenizer,
    load_tokenizer_from_ssl_checkpoint,
    random_mask_indices,
    ssl_train_checkpoint_dict,
)


def _masked_ce_per_sample(logits, targets, mask):
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    masked = nll * mask.float()
    return masked.sum(dim=1) / mask.sum(dim=1).clamp_min(1).float()


def _avg_dict(sum_dict, cnt_dict):
    return {k: v / max(1, cnt_dict.get(k, 0)) for k, v in sum_dict.items()}


def _ratio_dict(sum_dict):
    out = {}
    for k, v in sum_dict.items():
        denom = float(v.sum().item())
        out[k] = [0.0] * len(MODEL_LIST) if denom <= 0 else (v / denom).detach().cpu().tolist()
    return out


def _extract_stage1_to_stage2(stage1_sd):
    return {
        k: v
        for k, v in stage1_sd.items()
        if k.startswith("mappers.") or k.startswith("ssl_head.") or k.startswith("mask_token")
    }


@torch.no_grad()
def evaluate_ssl(model, loader, tokenizer, mask_ratio, tau, gate_entropy_reg, gate_balance_reg, device):
    model.eval()
    total_loss = total_steps = 0
    assign_sum = torch.zeros(len(MODEL_LIST), device=device)
    ds_sum, ds_cnt, ds_assign_sum = {}, {}, {}
    for batch in loader:
        batch_ds = batch["dataset"]
        feats = {e: batch[e].to(device) for e in MODEL_LIST}
        fused_nomask, _, _, _ = model.forward_moe(feats, tau=tau, mask=None)
        mask = random_mask_indices(fused_nomask.size(0), fused_nomask.size(1), mask_ratio, device)
        fused, logits, assignment, gate_probs = model.forward_moe(feats, tau=tau, mask=mask)
        targets = tokenizer(fused.detach())
        loss_mam = _masked_ce_per_sample(logits, targets, mask)
        cof = -(gate_probs * torch.log(gate_probs + 1e-8)).sum(dim=1)
        bal = (assignment.float().mean(dim=0) * torch.log(assignment.float().mean(dim=0) + 1e-8)).sum()
        loss_sample = loss_mam + gate_entropy_reg * cof + gate_balance_reg * bal
        total_loss += float(loss_sample.mean().item())
        total_steps += 1
        assign_sum += assignment.sum(dim=0)
        for i, ds in enumerate(batch_ds):
            ds_sum[ds] = ds_sum.get(ds, 0.0) + float(loss_sample[i].item())
            ds_cnt[ds] = ds_cnt.get(ds, 0) + 1
            if ds not in ds_assign_sum:
                ds_assign_sum[ds] = torch.zeros(len(MODEL_LIST), device=device)
            ds_assign_sum[ds] += assignment[i].detach()
    ratio = (assign_sum / assign_sum.sum().clamp_min(1.0)).detach().cpu().tolist()
    return total_loss / max(1, total_steps), ratio, _avg_dict(ds_sum, ds_cnt), _ratio_dict(ds_assign_sum)


def train_stage2(args):
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = [DATASET_NAME_TO_SPEC[n.lower()] for n in args.datasets.split(",") if n.strip()]
    print(f"mode={'gate_only' if args.gate_only else 'finetune_all'} | datasets={[s['name'] for s in specs]}")

    kw = dict(model_list=MODEL_LIST, batch_size=args.batch_size, num_workers=args.num_workers, audio=False, fusion=False)
    train_loader, _, _ = build_mixed_dataloaders(specs, split="train", seed=args.seed, **kw)
    valid_loader, _, _ = build_mixed_dataloaders(specs, split="valid", seed=args.seed + 1, **kw)

    model = Stage2MoESSL(
        expert_dims=EXPERT_DIMS,
        d_model=args.d_model,
        token_len=args.token_len,
        nhead=args.nhead,
        num_layers=args.num_layers,
        codebook_size=args.codebook_size,
        proj_layers=args.proj_layers,
    ).to(device)

    stage1_bundle = None
    if os.path.isfile(args.stage1_ckpt):
        stage1_bundle = torch.load(args.stage1_ckpt, map_location="cpu")
        raw = stage1_bundle["model"] if isinstance(stage1_bundle, dict) and "model" in stage1_bundle else stage1_bundle
        missing, unexpected = model.load_state_dict(_extract_stage1_to_stage2(raw), strict=False)
        print(f"Loaded Stage1: {args.stage1_ckpt} | Missing={len(missing)} Unexpected={len(unexpected)}")
    else:
        raise FileNotFoundError(f"Stage1 ckpt not found: {args.stage1_ckpt}")

    model.set_stage2_trainable(train_gating_only=args.gate_only)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,}")

    tokenizer = RandomProjectionTokenizer(args.d_model, args.token_proj_dim, args.codebook_size).to(device)
    load_tokenizer_from_ssl_checkpoint(tokenizer, stage1_bundle)

    opt = optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        run = {"total": 0.0, "mam": 0.0, "cof": 0.0, "bal": 0.0}
        assign_sum = torch.zeros(len(MODEL_LIST), device=device)
        train_ds_sum, train_ds_cnt, train_ds_assign = {}, {}, {}

        for batch in tqdm(train_loader, desc=f"[Stage2] Epoch {epoch}"):
            feats = {e: batch[e].to(device) for e in MODEL_LIST}
            with torch.no_grad():
                fused0, _, _, _ = model.forward_moe(feats, tau=args.gumbel_tau, mask=None)
                mask = random_mask_indices(fused0.size(0), fused0.size(1), args.mask_ratio, device)
            fused, logits, assignment, gate_probs = model.forward_moe(feats, tau=args.gumbel_tau, mask=mask)
            targets = tokenizer(fused.detach())
            loss_mam = _masked_ce_per_sample(logits, targets, mask)
            loss_cof = -(gate_probs * torch.log(gate_probs + 1e-8)).sum(dim=1)
            loss_bal = (assignment.float().mean(dim=0) * torch.log(assignment.float().mean(dim=0) + 1e-8)).sum()
            loss_sample = loss_mam + args.gate_entropy_reg * loss_cof + args.gate_balance_reg * loss_bal
            loss = loss_sample.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run["total"] += float(loss.item())
            run["mam"] += float(loss_mam.mean().item())
            run["cof"] += float(loss_cof.mean().item())
            run["bal"] += float(loss_bal.item())
            assign_sum += assignment.sum(dim=0)
            for i, ds in enumerate(batch["dataset"]):
                train_ds_sum[ds] = train_ds_sum.get(ds, 0.0) + float(loss_sample[i].item())
                train_ds_cnt[ds] = train_ds_cnt.get(ds, 0) + 1
                if ds not in train_ds_assign:
                    train_ds_assign[ds] = torch.zeros(len(MODEL_LIST), device=device)
                train_ds_assign[ds] += assignment[i].detach()

        sched.step()
        nb = max(1, len(train_loader))
        val_loss, val_ratio, val_loss_ds, val_assign_ds = evaluate_ssl(
            model, valid_loader, tokenizer, args.mask_ratio, args.gumbel_tau,
            args.gate_entropy_reg, args.gate_balance_reg, device,
        )
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                ssl_train_checkpoint_dict(model, tokenizer, vars(args), EXPERT_DIMS),
                os.path.join(args.out_dir, "best_stage2_ssl_moe.pt"),
            )
        log = {
            "experiment": "stage2_feature_gate",
            "gate_only": args.gate_only,
            "epoch": epoch,
            "train_loss": round(run["total"] / nb, 6),
            "val_loss": round(val_loss, 6),
            "best_val_loss": round(best_val, 6),
            "train_assign_ratio": (assign_sum / assign_sum.sum().clamp_min(1.0)).detach().cpu().tolist(),
            "val_assign_ratio": val_ratio,
            "val_assign_ratio_by_dataset": val_assign_ds,
        }
        with open(os.path.join(args.out_dir, "stage2_log.json"), "w") as f:
            json.dump(log, f, indent=2)
        print(f"Epoch {epoch} | train={log['train_loss']:.4f} val={val_loss:.4f} assign={log['train_assign_ratio']}")

    torch.save(
        ssl_train_checkpoint_dict(model, tokenizer, vars(args), EXPERT_DIMS),
        os.path.join(args.out_dir, "last_stage2_ssl_moe.pt"),
    )


def build_parser():
    p = argparse.ArgumentParser("Stage2 feature-gate")
    p.add_argument("--out_dir", type=str, default=str(CKPT_STAGE2_FINETUNE.parent))
    p.add_argument("--stage1_ckpt", type=str, default=str(CKPT_STAGE1))
    p.add_argument("--datasets", type=str, default=",".join(DATASET_NAMES))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--token_len", type=int, default=8)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--proj_layers", type=int, default=1)
    p.add_argument("--codebook_size", type=int, default=512)
    p.add_argument("--token_proj_dim", type=int, default=256)
    p.add_argument("--mask_ratio", type=float, default=0.75)
    p.add_argument("--gumbel_tau", type=float, default=1.0)
    p.add_argument("--gate_entropy_reg", type=float, default=STAGE2_GATE_ENTROPY_REG,
                   help="熵正则；过大易路由塌缩，成功配置 0.01")
    p.add_argument("--gate_balance_reg", type=float, default=STAGE2_GATE_BALANCE_REG,
                   help="负载均衡正则；成功 gate_only 配置 0.03")
    p.add_argument("--gate_only", action="store_true")
    return p


def parse_args():
    args = build_parser().parse_args()
    if args.gate_only and args.out_dir == str(CKPT_STAGE2_FINETUNE.parent):
        args.out_dir = str(CKPT_STAGE2_GATE_ONLY.parent)
    return args


if __name__ == "__main__":
    train_stage2(parse_args())
