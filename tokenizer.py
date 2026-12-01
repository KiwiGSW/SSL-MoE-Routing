from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RandomProjectionTokenizer(nn.Module):
    """
    BEATs iter1-style tokenizer:
    random projection + nearest codebook index.
    """

    def __init__(self, input_dim: int, proj_dim: int = 256, codebook_size: int = 512) -> None:
        super().__init__()
        self.proj_dim = proj_dim
        self.proj = nn.Linear(input_dim, proj_dim, bias=False)
        self.codebook = nn.Parameter(torch.randn(codebook_size, proj_dim))
        self._freeze_random_params()

    def _freeze_random_params(self) -> None:
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.codebook, mean=0.0, std=0.02)
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]
        returns token_ids: [B, T]
        """
        bsz, tlen, _ = x.shape
        z = F.normalize(self.proj(x), dim=-1)  # [B, T, P]
        cb = F.normalize(self.codebook, dim=-1)  # [K, P]

        flat = z.reshape(-1, self.proj_dim)  # [B*T, P]
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + cb.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * flat @ cb.t()
        )  # [B*T, K]
        return torch.argmin(dist, dim=1).view(bsz, tlen)


def random_mask_indices(
    bsz: int,
    seq_len: int,
    mask_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    """
    bool mask of shape [B, T].
    Ensure at least one masked token for each sample.
    """
    n_mask = max(1, int(seq_len * mask_ratio))
    n_mask = min(seq_len, n_mask)
    mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    for i in range(bsz):
        idx = torch.randperm(seq_len, device=device)[:n_mask]
        mask[i, idx] = True
    return mask


def masked_ce_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    logits: [B, T, K]
    targets: [B, T]
    mask: [B, T]
    """
    if int(mask.sum().item()) == 0:
        return logits.new_tensor(0.0)
    return F.cross_entropy(logits[mask], targets[mask])


def gate_regularization(gate_probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    gate_probs: [B, E]
    returns:
      cof_loss: per-sample entropy (minimize)
      bal_loss: mean usage negative entropy form (minimize)
    """
    eps = 1e-8
    cof_loss = -(gate_probs * torch.log(gate_probs + eps)).sum(dim=1).mean()
    mean_usage = gate_probs.mean(dim=0)
    bal_loss = (mean_usage * torch.log(mean_usage + eps)).sum()
    return cof_loss, bal_loss


def ssl_train_checkpoint_dict(
    model: nn.Module,
    tokenizer: nn.Module,
    args_vars: Dict[str, Any],
    expert_dims: Dict[str, int],
) -> Dict[str, Any]:
    """与 Stage1/Stage2 训练保存格式一致：model + tokenizer + args + expert_dims。"""
    return {
        "model": model.state_dict(),
        "tokenizer": tokenizer.state_dict(),
        "args": args_vars,
        "expert_dims": expert_dims,
    }


def load_tokenizer_from_ssl_checkpoint(tokenizer: RandomProjectionTokenizer, ckpt: Dict[str, Any]) -> bool:
    """若 ckpt 含 tokenizer 则加载并返回 True；否则保持当前随机初始化并返回 False。"""
    if "tokenizer" not in ckpt:
        return False
    tokenizer.load_state_dict(ckpt["tokenizer"], strict=True)
    return True


def gate_regularization_hard_balance(gate_probs: torch.Tensor, assignment: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    gate_probs: [B, E] (soft), assignment: [B, E] (hard one-hot)
    returns:
      cof_loss: per-sample entropy from soft probs (minimize)
      bal_loss: batch usage balance from hard assignment (minimize)
    """
    eps = 1e-8
    cof_loss = -(gate_probs * torch.log(gate_probs + eps)).sum(dim=1).mean()
    mean_usage = assignment.float().mean(dim=0)
    bal_loss = (mean_usage * torch.log(mean_usage + eps)).sum()
    return cof_loss, bal_loss

