from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from panns_cnn6_gate import PannsCnn6GatingNet


class ExpertTransformerMapper(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 256,
        token_len: int = 8,
        nhead: int = 8,
        num_layers: int = 2,
        proj_layers: int = 1,
    ) -> None:
        super().__init__()
        self.token_len = token_len
        self.d_model = d_model
        if proj_layers < 1:
            raise ValueError(f"proj_layers must be >=1, got {proj_layers}")
        proj_out_dim = token_len * d_model
        if proj_layers == 1:
            self.token_proj = nn.Linear(input_dim, proj_out_dim)
        else:
            blocks = [nn.Linear(input_dim, proj_out_dim), nn.GELU()]
            for _ in range(proj_layers - 1):
                blocks.extend([nn.Linear(proj_out_dim, proj_out_dim), nn.GELU()])
            self.token_proj = nn.Sequential(*blocks)
        self.pos_embed = nn.Parameter(torch.randn(1, token_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D_in] or [B, 1, D_in]
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        if x.dim() != 2:
            raise RuntimeError(f"Unexpected mapper input shape: {tuple(x.shape)}")

        h = self.token_proj(x).view(x.size(0), self.token_len, self.d_model)
        h = h + self.pos_embed
        h = self.encoder(h)
        return self.norm(h)  # [B, T, D]


class SSLHead(nn.Module):
    def __init__(self, d_model: int, codebook_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, codebook_size),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T, D] -> [B, T, K]
        return self.net(tokens)


class Stage1SSLAligner(nn.Module):
    """
    Stage1:
      Train transformer mappers + ssl head without MoE competition.
    """

    def __init__(
        self,
        expert_dims: Dict[str, int],
        d_model: int,
        token_len: int,
        nhead: int,
        num_layers: int,
        codebook_size: int,
        proj_layers: int = 1,
    ) -> None:
        super().__init__()
        self.experts: List[str] = list(expert_dims.keys())
        self.mappers = nn.ModuleDict(
            {
                e: ExpertTransformerMapper(
                    input_dim=expert_dims[e],
                    d_model=d_model,
                    token_len=token_len,
                    nhead=nhead,
                    num_layers=num_layers,
                    proj_layers=proj_layers,
                )
                for e in self.experts
            }
        )
        self.ssl_head = SSLHead(d_model=d_model, codebook_size=codebook_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

    def apply_mask_token(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # tokens: [B, T, D], mask: [B, T]
        masked = tokens.clone()
        masked[mask] = self.mask_token.expand(tokens.size(0), tokens.size(1), tokens.size(2))[mask]
        return masked

    def forward_expert(self, x: torch.Tensor, expert_name: str, mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.mappers[expert_name](x)  # [B, T, D]
        ssl_in = self.apply_mask_token(tokens, mask) if mask is not None else tokens
        logits = self.ssl_head(ssl_in)  # [B, T, K]
        return tokens, logits


class Stage2MoESSL(nn.Module):
    """
    Stage2:
      MoE gating + one-hot (hard gumbel) selection in token space.
    """

    def __init__(
        self,
        expert_dims: Dict[str, int],
        d_model: int,
        token_len: int,
        nhead: int,
        num_layers: int,
        codebook_size: int,
        proj_layers: int = 1,
    ) -> None:
        super().__init__()
        self.experts: List[str] = list(expert_dims.keys())
        self.num_experts = len(self.experts)

        self.mappers = nn.ModuleDict(
            {
                e: ExpertTransformerMapper(
                    input_dim=expert_dims[e],
                    d_model=d_model,
                    token_len=token_len,
                    nhead=nhead,
                    num_layers=num_layers,
                    proj_layers=proj_layers,
                )
                for e in self.experts
            }
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model * self.num_experts, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.num_experts),
        )
        self.ssl_head = SSLHead(d_model=d_model, codebook_size=codebook_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

    def apply_mask_token(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = tokens.clone()
        masked[mask] = self.mask_token.expand(tokens.size(0), tokens.size(1), tokens.size(2))[mask]
        return masked

    def set_stage2_trainable(self, train_gating_only: bool = False) -> None:
        """train_gating_only=True 时仅训练 gate；False 时联合微调全模型。"""
        for p in self.parameters():
            p.requires_grad = False
        if train_gating_only:
            for p in self.gate.parameters():
                p.requires_grad = True
        else:
            for p in self.parameters():
                p.requires_grad = True

    def forward_moe(
        self,
        feats: Dict[str, torch.Tensor],
        tau: float = 1.0,
        mask: torch.Tensor = None,
        deterministic_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # map all experts to token space
        mapped = [self.mappers[e](feats[e]) for e in self.experts]  # each [B, T, D]
        stack = torch.stack(mapped, dim=1)  # [B, E, T, D]

        # gate input uses pooled token summary from each expert
        pooled = [m.mean(dim=1) for m in mapped]  # each [B, D]
        gate_in = torch.cat(pooled, dim=1)  # [B, E*D]
        gate_logits = self.gate(gate_in)  # [B, E]
        gate_probs = torch.softmax(gate_logits, dim=1)
        if deterministic_gate:
            winner = gate_logits.argmax(dim=1)
            assignment = torch.zeros_like(gate_probs)
            assignment.scatter_(1, winner.unsqueeze(1), 1.0)
        else:
            assignment = F.gumbel_softmax(gate_logits, tau=tau, hard=True, dim=1)  # [B, E], one-hot

        fused = torch.sum(stack * assignment.unsqueeze(-1).unsqueeze(-1), dim=1)  # [B, T, D]
        ssl_in = self.apply_mask_token(fused, mask) if mask is not None else fused
        logits = self.ssl_head(ssl_in)  # [B, T, K]
        return fused, logits, assignment, gate_probs


class WavGateMoESSL(nn.Module):
    """Audio-only wav gate: PANNs CNN6 + sparse single-expert routing."""

    def __init__(
        self,
        expert_dims: Dict[str, int],
        d_model: int,
        token_len: int,
        nhead: int,
        num_layers: int,
        codebook_size: int,
        proj_layers: int = 1,
    ) -> None:
        super().__init__()
        self.experts: List[str] = list(expert_dims.keys())
        self.num_experts = len(self.experts)
        self.token_len = token_len
        self.d_model = d_model

        self.mappers = nn.ModuleDict(
            {
                e: ExpertTransformerMapper(
                    input_dim=expert_dims[e],
                    d_model=d_model,
                    token_len=token_len,
                    nhead=nhead,
                    num_layers=num_layers,
                    proj_layers=proj_layers,
                )
                for e in self.experts
            }
        )
        self.gating_net = PannsCnn6GatingNet(num_experts=self.num_experts)
        self.ssl_head = SSLHead(d_model=d_model, codebook_size=codebook_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

    def apply_mask_token(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = tokens.clone()
        masked[mask] = self.mask_token.expand(tokens.size(0), tokens.size(1), tokens.size(2))[mask]
        return masked

    def _route(
        self,
        audio: torch.Tensor,
        tau: float = 1.0,
        deterministic_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gate_logits = self.gating_net(audio)
        gate_probs = torch.softmax(gate_logits, dim=1)
        if deterministic_gate:
            winner = gate_logits.argmax(dim=1)
            assignment = torch.zeros_like(gate_probs)
            assignment.scatter_(1, winner.unsqueeze(1), 1.0)
        else:
            assignment = F.gumbel_softmax(gate_logits, tau=tau, hard=True, dim=1)
        return gate_logits, gate_probs, assignment

    def _sparse_map_tokens(
        self,
        feats: Dict[str, torch.Tensor],
        assignment: torch.Tensor,
    ) -> torch.Tensor:
        bsz = assignment.size(0)
        device = assignment.device
        tokens: Optional[torch.Tensor] = None

        for e_idx, e_name in enumerate(self.experts):
            sel = assignment[:, e_idx] > 0.5
            if not sel.any():
                continue
            x = feats[e_name]
            if x.dim() == 3 and x.size(1) == 1:
                x = x.squeeze(1)
            mapped = self.mappers[e_name](x[sel])
            if tokens is None:
                tokens = torch.zeros(
                    bsz, mapped.size(1), mapped.size(2), device=device, dtype=mapped.dtype
                )
            tokens[sel] = mapped

        if tokens is None:
            raise RuntimeError("No expert selected in sparse routing batch.")
        return tokens

    def set_trainable(self, gate_only: bool = True) -> None:
        for p in self.parameters():
            p.requires_grad = False
        if gate_only:
            for p in self.gating_net.parameters():
                p.requires_grad = True
        else:
            for p in self.parameters():
                p.requires_grad = True

    def forward_moe(
        self,
        feats: Dict[str, torch.Tensor],
        audio: torch.Tensor,
        tau: float = 1.0,
        mask: torch.Tensor = None,
        deterministic_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, gate_probs, assignment = self._route(audio, tau=tau, deterministic_gate=deterministic_gate)
        tokens = self._sparse_map_tokens(feats, assignment)
        ssl_in = self.apply_mask_token(tokens, mask) if mask is not None else tokens
        logits = self.ssl_head(ssl_in)
        return tokens, logits, assignment, gate_probs

