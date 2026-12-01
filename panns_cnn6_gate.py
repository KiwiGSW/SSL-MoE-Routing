"""
PANNs CNN6 backbone for wav-gate routing (Kong et al., IEEE/ACM TASLP 2020).

Adapted from: https://github.com/qiuqiangkong/audioset_tagging_cnn
Uses log-mel frontend + 4× ConvBlock5x5; outputs expert routing logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

# 16 kHz defaults (aligned with baseline3 copy audio + PANNs Cnn14_16k)
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_WINDOW_SIZE = 512
DEFAULT_HOP_SIZE = 160
DEFAULT_MEL_BINS = 64
DEFAULT_FMIN = 50
DEFAULT_FMAX = 8000


def init_layer(layer: nn.Module) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if getattr(layer, "bias", None) is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn: nn.BatchNorm2d) -> None:
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock5x5(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(5, 5),
            stride=(1, 1),
            padding=(2, 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        init_layer(self.conv1)
        init_bn(self.bn1)

    def forward(self, x: torch.Tensor, pool_size=(2, 2), pool_type: str = "avg") -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        if pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg+max":
            x = F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        else:
            raise ValueError(f"Unknown pool_type: {pool_type}")
        return x


class PannsCnn6GatingNet(nn.Module):
    """
    CNN6-style gate: waveform -> log-mel -> CNN6 trunk -> expert logits.

    Interface matches legacy AudioGatingNet: forward(audio [B, L]) -> logits [B, E].
    """

    def __init__(
        self,
        num_experts: int,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        window_size: int = DEFAULT_WINDOW_SIZE,
        hop_size: int = DEFAULT_HOP_SIZE,
        mel_bins: int = DEFAULT_MEL_BINS,
        fmin: int = DEFAULT_FMIN,
        fmax: int = DEFAULT_FMAX,
        emb_dim: int = 512,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.sample_rate = sample_rate

        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size,
            hop_length=hop_size,
            win_length=window_size,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate,
            n_fft=window_size,
            n_mels=mel_bins,
            fmin=fmin,
            fmax=fmax,
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        )

        self.bn0 = nn.BatchNorm2d(mel_bins)
        self.conv_block1 = ConvBlock5x5(1, 64)
        self.conv_block2 = ConvBlock5x5(64, 128)
        self.conv_block3 = ConvBlock5x5(128, 256)
        self.conv_block4 = ConvBlock5x5(256, 512)

        self.fc1 = nn.Linear(512, emb_dim, bias=True)
        self.fc_gate = nn.Linear(emb_dim, num_experts, bias=True)
        self.dropout = dropout

        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_gate)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: [B, L]
        x = self.spectrogram_extractor(audio)
        x = self.logmel_extractor(x)  # [B, 1, T, mel]

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = torch.mean(x, dim=3)
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc_gate(x)


# Backward-compatible alias (same interface)
AudioGatingNet = PannsCnn6GatingNet
