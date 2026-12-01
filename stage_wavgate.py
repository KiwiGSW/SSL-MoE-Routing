"""
冻结 mapper，仅训练 Wav-Gate（硬稀疏路由）。

  wavgate_ssl    : 纯 SSL（MAM），无 teacher
  wavgate_distill: Stage2 硬路由监督 + MAM（原主方案）
  wavgate_route_only: Stage2 硬路由监督，无 MAM（ablation）

示例：
  python stage_wavgate.py --mapper_ckpt outputs/stage1/best_stage1_ssl.pt --out_dir outputs/wavgate_ssl
  python stage_wavgate.py \\
    --mapper_ckpt outputs/stage1/best_stage1_ssl.pt \\
    --feature_gate_ckpt outputs/stage2_gate_only/best_stage2_ssl_moe.pt \\
    --feature_gate_distill_reg 1.0 --ckpt_by_route_acc \\
    --out_dir outputs/wavgate_distill
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data_loader import build_mixed_dataloaders
from config import (
    CKPT_STAGE1,
    CKPT_STAGE2_GATE_ONLY,
    CKPT_WAVGATE_SSL,
    DATASET_NAME_TO_SPEC,
    DATASET_NAMES,
    DEFAULT_FIXED_AUDIO_LEN,
    EXPERT_DIMS,
    MODEL_LIST,
    WAVGATE_DISTILL_BALANCE_REG,
    WAVGATE_GATE_ENTROPY_REG,
)
from model import Stage2MoESSL, WavGateMoESSL
from tokenizer import (
    RandomProjectionTokenizer,
    load_tokenizer_from_ssl_checkpoint,
    random_mask_indices,
    ssl_train_checkpoint_dict,
)


def _masked_ce_per_sample(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    masked = nll * mask.float()
    denom = mask.sum(dim=1).clamp_min(1).float()
    return masked.sum(dim=1) / denom


def _avg_dict(sum_dict: Dict[str, float], cnt_dict: Dict[str, int]) -> Dict[str, float]:
    return {k: v / max(1, cnt_dict.get(k, 0)) for k, v in sum_dict.items()}


def _ratio_dict(sum_dict: Dict[str, torch.Tensor]) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for k, v in sum_dict.items():
        denom = float(v.sum().item())
        out[k] = [0.0 for _ in range(len(MODEL_LIST))] if denom <= 0 else (v / denom).detach().cpu().tolist()
    return out


def _extract_mapper_sd(raw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in raw.items()
        if k.startswith("mappers.") or k.startswith("ssl_head.") or k.startswith("mask_token")
    }


def _load_ckpt_bundle(path: str) -> Dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 checkpoint: {path}")
    return torch.load(path, map_location="cpu")


def _per_expert_mam(
    model: WavGateMoESSL,
    feats: Dict[str, torch.Tensor],
    tokenizer,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Per-sample MAM for each expert [B, E] (mapper/ssl frozen paths only)."""
    token_rows = []
    for e in MODEL_LIST:
        x = feats[e]
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        token_rows.append(model.mappers[e](x))
    targets = [tokenizer(t.detach()) for t in token_rows]

    mam_rows = []
    for tok, target in zip(token_rows, targets):
        ssl_in = model.apply_mask_token(tok, mask)
        logits = model.ssl_head(ssl_in)
        mam_rows.append(_masked_ce_per_sample(logits, target, mask))
    return torch.stack(mam_rows, dim=1)


def _load_stage2_teacher(
    ckpt_path: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Stage2MoESSL:
    bundle = _load_ckpt_bundle(ckpt_path)
    raw = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    ckpt_args = bundle.get("args", {}) if isinstance(bundle, dict) else {}
    teacher = Stage2MoESSL(
        expert_dims=EXPERT_DIMS,
        d_model=ckpt_args.get("d_model", args.d_model),
        token_len=ckpt_args.get("token_len", args.token_len),
        nhead=ckpt_args.get("nhead", args.nhead),
        num_layers=ckpt_args.get("num_layers", args.num_layers),
        codebook_size=ckpt_args.get("codebook_size", args.codebook_size),
        proj_layers=ckpt_args.get("proj_layers", args.proj_layers),
    ).to(device)
    missing, unexpected = teacher.load_state_dict(raw, strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Loaded Stage2 feature-gate teacher: {ckpt_path}")
    print(f"Teacher keys loaded | Missing: {len(missing)} | Unexpected: {len(unexpected)}")
    return teacher


@torch.no_grad()
def _teacher_gate_targets(
    teacher: Stage2MoESSL,
    feats: Dict[str, torch.Tensor],
    routing_mode: str,
) -> torch.Tensor:
    if routing_mode != "hard":
        raise ValueError("Stage2MoESSL teacher only supports routing_mode='hard'")
    _, _, _, gate_probs = teacher.forward_moe(feats, mask=None, deterministic_gate=True)
    return gate_probs.argmax(dim=1)


def _wavgate_batch_losses(
    model: WavGateMoESSL,
    feats: Dict[str, torch.Tensor],
    audio: torch.Tensor,
    tokenizer,
    mask: torch.Tensor,
    tau: float,
    mam_ssl_reg: float,
    gate_entropy_reg: float,
    gate_balance_reg: float,
    mam_route_reg: float,
    feature_gate_route_reg: float,
    teacher: Optional[Stage2MoESSL],
    feature_gate_routing_mode: str,
    deterministic_gate: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
]:
    gate_logits, gate_probs, assignment = model._route(
        audio, tau=tau, deterministic_gate=deterministic_gate
    )

    if mam_ssl_reg > 0.0:
        fused = model._sparse_map_tokens(feats, assignment)
        ssl_in = model.apply_mask_token(fused, mask)
        logits = model.ssl_head(ssl_in)
        targets = tokenizer(fused.detach())
        loss_mam_sample = _masked_ce_per_sample(logits, targets, mask)
    else:
        loss_mam_sample = torch.zeros(gate_logits.size(0), device=gate_logits.device)

    loss_cof_sample = -(gate_probs * torch.log(gate_probs + 1e-8)).sum(dim=1)
    mean_usage = assignment.float().mean(dim=0)
    loss_bal = (mean_usage * torch.log(mean_usage + 1e-8)).sum()
    loss_route_sample = torch.zeros_like(loss_mam_sample)
    loss_route_sup_sample = torch.zeros_like(loss_mam_sample)

    route_acc = 0.0
    if feature_gate_route_reg > 0.0 and teacher is not None:
        teacher_target = _teacher_gate_targets(teacher, feats, feature_gate_routing_mode)
        loss_route_sup_sample = F.cross_entropy(gate_logits, teacher_target, reduction="none")
        hard_pick = gate_logits.argmax(dim=1)
        route_acc = float((hard_pick == teacher_target).float().mean().item())
    elif mam_route_reg > 0.0:
        with torch.no_grad():
            per_expert_mam = _per_expert_mam(model, feats, tokenizer, mask)
            mam_target = per_expert_mam.argmin(dim=1)
        loss_route_sample = F.cross_entropy(gate_logits, mam_target, reduction="none")
        hard_pick = gate_logits.argmax(dim=1)
        route_acc = float((hard_pick == mam_target).float().mean().item())

    loss_sample = (
        mam_ssl_reg * loss_mam_sample
        + gate_entropy_reg * loss_cof_sample
        + gate_balance_reg * loss_bal
        + mam_route_reg * loss_route_sample
        + feature_gate_route_reg * loss_route_sup_sample
    )
    return (
        loss_sample,
        assignment,
        loss_mam_sample,
        loss_cof_sample,
        loss_bal,
        loss_route_sample,
        loss_route_sup_sample,
        route_acc,
    )


@torch.no_grad()
def evaluate_ssl(
    model: WavGateMoESSL,
    loader,
    tokenizer,
    mask_ratio: float,
    tau: float,
    mam_ssl_reg: float,
    gate_entropy_reg: float,
    gate_balance_reg: float,
    mam_route_reg: float,
    feature_gate_route_reg: float,
    teacher: Optional[Stage2MoESSL],
    feature_gate_routing_mode: str,
    device: torch.device,
):
    model.eval()
    total_loss = 0.0
    total_route_acc = 0.0
    total_steps = 0
    assign_sum = torch.zeros(len(MODEL_LIST), device=device)
    ds_sum: Dict[str, float] = {}
    ds_cnt: Dict[str, int] = {}
    ds_assign_sum: Dict[str, torch.Tensor] = {}

    for batch in loader:
        batch_ds: List[str] = batch["dataset"]
        feats = {e: batch[e].to(device) for e in MODEL_LIST}
        audio = batch["audio"].to(device)
        mask = random_mask_indices(audio.size(0), model.token_len, mask_ratio, device)
        loss_sample, assignment, _, _, _, _, _, route_acc = _wavgate_batch_losses(
            model,
            feats,
            audio,
            tokenizer,
            mask,
            tau,
            mam_ssl_reg,
            gate_entropy_reg,
            gate_balance_reg,
            mam_route_reg,
            feature_gate_route_reg,
            teacher,
            feature_gate_routing_mode,
            deterministic_gate=True,
        )
        loss = loss_sample.mean()
        total_loss += float(loss.item())
        total_route_acc += route_acc
        total_steps += 1
        assign_sum += assignment.sum(dim=0)
        for i, ds in enumerate(batch_ds):
            ds_sum[ds] = ds_sum.get(ds, 0.0) + float(loss_sample[i].item())
            ds_cnt[ds] = ds_cnt.get(ds, 0) + 1
            if ds not in ds_assign_sum:
                ds_assign_sum[ds] = torch.zeros(len(MODEL_LIST), device=device)
            ds_assign_sum[ds] += assignment[i].detach()

    ratio = (assign_sum / assign_sum.sum().clamp_min(1.0)).detach().cpu().tolist()
    return (
        total_loss / max(1, total_steps),
        total_route_acc / max(1, total_steps),
        ratio,
        _avg_dict(ds_sum, ds_cnt),
        _ratio_dict(ds_assign_sum),
    )


def train_wavgate(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    selected_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    selected_specs = [DATASET_NAME_TO_SPEC[n.lower()] for n in selected_names]
    fixed_audio_len = args.fixed_audio_len if args.fixed_audio_len > 0 else None
    print(f"Using datasets: {[x['name'] for x in selected_specs]}")
    print(f"fixed_audio_len: {fixed_audio_len or 'batch-max'}")
    print(f"mapper_ckpt: {args.mapper_ckpt}")
    print(
        f"gate_balance_reg={args.gate_balance_reg} | mam_ssl_reg={args.mam_ssl_reg} "
        f"| mam_route_reg={args.mam_route_reg} "
        f"| feature_gate_route_reg={args.feature_gate_route_reg} "
        f"| feature_gate_ckpt={args.feature_gate_ckpt or 'none'}"
    )

    train_loader, _, _ = build_mixed_dataloaders(
        selected_specs,
        split="train",
        model_list=MODEL_LIST,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        audio=True,
        fusion=False,
        seed=args.seed,
        fixed_audio_len=fixed_audio_len,
    )
    valid_loader, _, _ = build_mixed_dataloaders(
        selected_specs,
        split="valid",
        model_list=MODEL_LIST,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        audio=True,
        fusion=False,
        seed=args.seed + 1,
        fixed_audio_len=fixed_audio_len,
    )

    model = WavGateMoESSL(
        expert_dims=EXPERT_DIMS,
        d_model=args.d_model,
        token_len=args.token_len,
        nhead=args.nhead,
        num_layers=args.num_layers,
        codebook_size=args.codebook_size,
        proj_layers=args.proj_layers,
    ).to(device)

    mapper_bundle = _load_ckpt_bundle(args.mapper_ckpt)
    mapper_raw = mapper_bundle["model"] if isinstance(mapper_bundle, dict) and "model" in mapper_bundle else mapper_bundle
    load_sd = _extract_mapper_sd(mapper_raw)
    if not load_sd:
        raise RuntimeError(f"{args.mapper_ckpt} 中未找到 mappers/ssl_head/mask_token")
    missing, unexpected = model.load_state_dict(load_sd, strict=False)
    print(f"Loaded frozen mapper from: {args.mapper_ckpt}")
    print(f"Loaded keys: {len(load_sd)} | Missing: {len(missing)} | Unexpected: {len(unexpected)}")

    model.set_trainable(gate_only=True)
    gate_params = [p for p in model.gating_net.parameters() if p.requires_grad]
    print(f"Trainable gating_net params: {sum(p.numel() for p in gate_params):,}")

    tokenizer = RandomProjectionTokenizer(
        input_dim=args.d_model,
        proj_dim=args.token_proj_dim,
        codebook_size=args.codebook_size,
    ).to(device)
    if load_tokenizer_from_ssl_checkpoint(tokenizer, mapper_bundle):
        print("Loaded tokenizer from mapper checkpoint.")

    teacher: Optional[Stage2MoESSL] = None
    if args.feature_gate_ckpt:
        teacher = _load_stage2_teacher(args.feature_gate_ckpt, args, device)

    optimizer = optim.AdamW(gate_params, lr=args.lr, weight_decay=1e-2)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_val = float("inf")
    best_route_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        run_total = run_mam = run_cof = run_bal = run_route = run_route_sup = 0.0
        run_route_acc = 0.0
        assign_sum = torch.zeros(len(MODEL_LIST), device=device)
        train_ds_sum: Dict[str, float] = {}
        train_ds_cnt: Dict[str, int] = {}
        train_ds_assign_sum: Dict[str, torch.Tensor] = {}

        for batch in tqdm(train_loader, desc=f"[WavGate] Epoch {epoch}"):
            batch_ds: List[str] = batch["dataset"]
            feats = {e: batch[e].to(device) for e in MODEL_LIST}
            audio = batch["audio"].to(device)
            mask = random_mask_indices(audio.size(0), model.token_len, args.mask_ratio, device)
            (
                loss_sample,
                assignment,
                loss_mam_sample,
                loss_cof_sample,
                loss_bal,
                loss_route_sample,
                loss_route_sup_sample,
                route_acc,
            ) = _wavgate_batch_losses(
                model,
                feats,
                audio,
                tokenizer,
                mask,
                args.gumbel_tau,
                args.mam_ssl_reg,
                args.gate_entropy_reg,
                args.gate_balance_reg,
                args.mam_route_reg,
                args.feature_gate_route_reg,
                teacher,
                args.feature_gate_routing_mode,
                deterministic_gate=False,
            )

            loss_mam = loss_mam_sample.mean()
            loss_cof = loss_cof_sample.mean()
            loss_route = loss_route_sample.mean()
            loss_route_sup = loss_route_sup_sample.mean()
            loss = loss_sample.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            run_total += float(loss.item())
            run_mam += float(loss_mam.item())
            run_cof += float(loss_cof.item())
            run_bal += float(loss_bal.item())
            run_route += float(loss_route.item())
            run_route_sup += float(loss_route_sup.item())
            run_route_acc += route_acc
            assign_sum += assignment.sum(dim=0)
            for i, ds in enumerate(batch_ds):
                train_ds_sum[ds] = train_ds_sum.get(ds, 0.0) + float(loss_sample[i].item())
                train_ds_cnt[ds] = train_ds_cnt.get(ds, 0) + 1
                if ds not in train_ds_assign_sum:
                    train_ds_assign_sum[ds] = torch.zeros(len(MODEL_LIST), device=device)
                train_ds_assign_sum[ds] += assignment[i].detach()

        scheduler.step()
        train_ratio = (assign_sum / assign_sum.sum().clamp_min(1.0)).detach().cpu().tolist()
        val_loss, val_route_acc, val_ratio, val_loss_by_ds, val_assign_by_ds = evaluate_ssl(
            model,
            valid_loader,
            tokenizer,
            args.mask_ratio,
            args.gumbel_tau,
            args.mam_ssl_reg,
            args.gate_entropy_reg,
            args.gate_balance_reg,
            args.mam_route_reg,
            args.feature_gate_route_reg,
            teacher,
            args.feature_gate_routing_mode,
            device,
        )

        use_route_ckpt = args.ckpt_by_route_acc and (
            args.mam_route_reg > 0.0 or args.feature_gate_route_reg > 0.0
        )
        saved = False
        if use_route_ckpt:
            if val_route_acc > best_route_acc:
                best_route_acc = val_route_acc
                saved = True
        elif val_loss < best_val:
            best_val = val_loss
            saved = True

        if saved:
            ckpt = ssl_train_checkpoint_dict(model, tokenizer, vars(args), EXPERT_DIMS)
            ckpt["mapper_ckpt"] = args.mapper_ckpt
            torch.save(ckpt, os.path.join(args.out_dir, "best_wavgate.pt"))

        log = {
            "experiment": "wavgate",
            "mapper_ckpt": args.mapper_ckpt,
            "fixed_audio_len": fixed_audio_len,
            "mam_ssl_reg": args.mam_ssl_reg,
            "mam_route_reg": args.mam_route_reg,
            "feature_gate_route_reg": args.feature_gate_route_reg,
            "feature_gate_distill_reg": args.feature_gate_route_reg,
            "feature_gate_ckpt": args.feature_gate_ckpt,
            "feature_gate_routing_mode": args.feature_gate_routing_mode,
            "gate_balance_reg": args.gate_balance_reg,
            "ckpt_by_route_acc": args.ckpt_by_route_acc,
            "epoch": epoch,
            "train_loss": round(run_total / max(1, len(train_loader)), 6),
            "train_mam": round(run_mam / max(1, len(train_loader)), 6),
            "train_cof": round(run_cof / max(1, len(train_loader)), 6),
            "train_bal": round(run_bal / max(1, len(train_loader)), 6),
            "train_route": round(run_route / max(1, len(train_loader)), 6),
            "train_route_sup": round(run_route_sup / max(1, len(train_loader)), 6),
            "train_distill": round(run_route_sup / max(1, len(train_loader)), 6),
            "train_route_acc": round(run_route_acc / max(1, len(train_loader)), 6),
            "train_assign_ratio": train_ratio,
            "train_assign_ratio_by_dataset": _ratio_dict(train_ds_assign_sum),
            "train_loss_by_dataset": {k: round(v, 6) for k, v in _avg_dict(train_ds_sum, train_ds_cnt).items()},
            "val_loss": round(val_loss, 6),
            "val_route_acc": round(val_route_acc, 6),
            "val_assign_ratio": val_ratio,
            "val_assign_ratio_by_dataset": val_assign_by_ds,
            "val_loss_by_dataset": {k: round(v, 6) for k, v in val_loss_by_ds.items()},
            "best_val_loss": round(best_val, 6),
            "best_val_route_acc": round(best_route_acc, 6),
        }
        with open(os.path.join(args.out_dir, "wavgate_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2, ensure_ascii=False)

        print(
            f"Epoch {epoch} | train={log['train_loss']:.4f} "
            f"(mam={log['train_mam']:.4f}, route_sup={log['train_route_sup']:.4f}, bal={log['train_bal']:.4f}) "
            f"| val={val_loss:.4f} route_acc={val_route_acc:.3f} | assign={train_ratio}"
        )

    ckpt = ssl_train_checkpoint_dict(model, tokenizer, vars(args), EXPERT_DIMS)
    ckpt["mapper_ckpt"] = args.mapper_ckpt
    torch.save(ckpt, os.path.join(args.out_dir, "last_wavgate.pt"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("baseline3_final: wav-gate (freeze mapper)")
    p.add_argument("--mapper_ckpt", type=str, default=str(CKPT_STAGE1), help="Stage1 mapper ckpt")
    p.add_argument("--out_dir", type=str, default=str(CKPT_WAVGATE_SSL.parent))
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
    p.add_argument("--gate_entropy_reg", type=float, default=WAVGATE_GATE_ENTROPY_REG)
    p.add_argument("--gate_balance_reg", type=float, default=WAVGATE_DISTILL_BALANCE_REG,
                   help="纯 SSL 对照建议 0.003；蒸馏主方案用 0.0")
    p.add_argument(
        "--mam_ssl_reg",
        type=float,
        default=1.0,
        help="融合 token MAM 自监督权重；0=完全去掉 MAM（仅训路由）",
    )
    p.add_argument(
        "--no_mam",
        action="store_true",
        help="等价于 --mam_ssl_reg 0",
    )
    p.add_argument(
        "--mam_route_reg",
        type=float,
        default=0.0,
        help="用 per-expert MAM-argmin 监督 wav-gate（训练时有 npy，推理仍只看音频）",
    )
    p.add_argument(
        "--feature_gate_ckpt",
        type=str,
        default="",
        help="冻结 Stage2 feature-gate teacher（训练时用其硬路由监督 wav-gate）",
    )
    p.add_argument(
        "--feature_gate_route_reg",
        "--feature_gate_distill_reg",
        dest="feature_gate_route_reg",
        type=float,
        default=0.0,
        help="feature-gate 硬路由监督权重（cross-entropy，非 soft 蒸馏）",
    )
    p.add_argument(
        "--feature_gate_routing_mode",
        type=str,
        default="hard",
        choices=["hard"],
        help="Stage2 teacher 路由模式（仅 hard）",
    )
    p.add_argument(
        "--ckpt_by_route_acc",
        action="store_true",
        help="mam_route 或 feature_gate 路由监督时按 val route_acc 存 best",
    )
    p.add_argument("--fixed_audio_len", type=int, default=DEFAULT_FIXED_AUDIO_LEN)
    return p


def parse_args() -> argparse.Namespace:
    args = build_parser().parse_args()
    if args.no_mam:
        args.mam_ssl_reg = 0.0
    return args


if __name__ == "__main__":
    train_wavgate(parse_args())
