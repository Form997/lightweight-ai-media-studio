"""Conditioned 64-mel music generator and 22.05 kHz neural+DSP vocoder (~3.98M params)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from studio.models.blocks import pick_norm_groups


class _DilatedCondConv1D(nn.Module):
    """Conditioned 1D dilated residual conv block with FiLM modulation."""

    def __init__(self, channels: int, cond_dim: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm1 = nn.GroupNorm(pick_norm_groups(channels), channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.cond_proj = nn.Linear(cond_dim, channels * 2)
        self.norm2 = nn.GroupNorm(pick_norm_groups(channels), channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.cond_proj(F.silu(cond)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv2(F.silu(h))
        return x + h


class _TemporalCrossAttention1D(nn.Module):
    """Cross-attention from 1D audio feature timeline to prompt context tokens."""

    def __init__(self, channels: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm_q = nn.GroupNorm(pick_norm_groups(channels), channels)
        self.norm_kv = nn.LayerNorm(context_dim)
        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(context_dim, channels)
        self.v_proj = nn.Linear(context_dim, channels)
        self.out_proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        q_in = self.norm_q(x).transpose(1, 2)
        kv_in = self.norm_kv(context)

        q = self.q_proj(q_in).unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        k = self.k_proj(kv_in).unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)
        v = self.v_proj(kv_in).unflatten(-1, (self.num_heads, self.head_dim)).permute(0, 2, 1, 3)

        ctx = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(b, t, c)
        out = self.out_proj(ctx).transpose(1, 2)
        return x + out


class _MultiScaleRes1D(nn.Module):
    """Residual 1D block combining kernel 3 and kernel 7 branches."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        g = pick_norm_groups(channels)
        self.norm_a = nn.GroupNorm(g, channels)
        self.conv_k3 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm_b = nn.GroupNorm(g, channels)
        self.conv_k7 = nn.Conv1d(channels, channels, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_k3(F.silu(self.norm_a(x)))
        h = self.conv_k7(F.silu(self.norm_b(h)))
        return x + h


class MelGenerator(nn.Module):
    """Generates 64-bin log-mel spectrograms conditioned on prompt and BPM."""

    def __init__(
        self,
        n_mels: int = 64,
        cond_dim: int = 192,
        hidden_ch: int = 224,
        in_noise_ch: int = 32,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.in_noise_ch = in_noise_ch
        self.bpm_mlp = nn.Sequential(
            nn.Linear(1, 64),
            nn.SiLU(),
            nn.Linear(64, cond_dim),
        )
        self.in_proj = nn.Conv1d(in_noise_ch, hidden_ch, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList(
            [
                _DilatedCondConv1D(hidden_ch, cond_dim, kernel_size=5, dilation=1),
                _DilatedCondConv1D(hidden_ch, cond_dim, kernel_size=5, dilation=2),
                _DilatedCondConv1D(hidden_ch, cond_dim, kernel_size=5, dilation=4),
                _DilatedCondConv1D(hidden_ch, cond_dim, kernel_size=5, dilation=8),
            ]
        )
        self.cross_attn = _TemporalCrossAttention1D(hidden_ch, cond_dim, num_heads=4)
        self.out_norm = nn.GroupNorm(pick_norm_groups(hidden_ch), hidden_ch)
        self.out_conv = nn.Conv1d(hidden_ch, n_mels, kernel_size=3, padding=1)

    def forward(
        self,
        latent_seq: torch.Tensor,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
        bpm: torch.Tensor | float = 120.0,
    ) -> torch.Tensor:
        b = latent_seq.shape[0]
        if isinstance(bpm, (int, float)):
            bpm_t = torch.full((b, 1), float(bpm) / 120.0, device=latent_seq.device, dtype=latent_seq.dtype)
        else:
            bpm_t = bpm.reshape(b, 1).to(device=latent_seq.device, dtype=latent_seq.dtype) / 120.0

        cond_vec = cond_pooled + self.bpm_mlp(bpm_t)
        h = self.in_proj(latent_seq)
        for blk in self.blocks:
            h = blk(h, cond_vec)
        h = self.cross_attn(h, cond_tokens)
        return self.out_conv(F.silu(self.out_norm(h)))


class MelToWaveVocoder(nn.Module):
    """Neural 256x upsampling + harmonic-plus-noise DSP vocoder outputting 22.05 kHz audio."""

    def __init__(
        self,
        n_mels: int = 64,
        sample_rate: int = 22050,
        hop_length: int = 256,
        num_harmonics: int = 16,
        num_noise_bands: int = 16,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.num_harmonics = num_harmonics
        self.num_noise_bands = num_noise_bands

        self.in_conv = nn.Conv1d(n_mels, 256, kernel_size=7, padding=3)
        self.pre_conv = nn.Conv1d(256, 256, kernel_size=5, padding=2)

        self.up1 = nn.ConvTranspose1d(256, 128, kernel_size=16, stride=8, padding=4)
        self.res1 = _MultiScaleRes1D(128)
        self.up2 = nn.ConvTranspose1d(128, 64, kernel_size=16, stride=8, padding=4)
        self.res2 = _MultiScaleRes1D(64)
        self.up3 = nn.ConvTranspose1d(64, 32, kernel_size=8, stride=4, padding=2)
        self.res3 = _MultiScaleRes1D(32)

        self.f0_head = nn.Conv1d(256, 1, kernel_size=3, padding=1)
        self.harm_head = nn.Conv1d(256, num_harmonics, kernel_size=3, padding=1)
        self.noise_head = nn.Conv1d(256, num_noise_bands, kernel_size=3, padding=1)
        self.dsp_proj = nn.Conv1d(num_harmonics + num_noise_bands, 32, kernel_size=1)

        self.out_norm = nn.GroupNorm(pick_norm_groups(32), 32)
        self.wave_conv = nn.Conv1d(32, 1, kernel_size=7, padding=3)

    def forward(
        self,
        mel: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        b, _, t_mel = mel.shape
        t_wave = t_mel * self.hop_length

        feat = F.silu(self.pre_conv(F.silu(self.in_conv(mel))))

        f0_hz = 55.0 + 440.0 * torch.sigmoid(self.f0_head(feat))
        harm_weights = torch.softmax(self.harm_head(feat), dim=1)
        noise_env = torch.sigmoid(self.noise_head(feat))

        f0_wave = F.interpolate(f0_hz, size=t_wave, mode="linear", align_corners=False)
        harm_wave = F.interpolate(harm_weights, size=t_wave, mode="linear", align_corners=False)
        noise_wave = F.interpolate(noise_env, size=t_wave, mode="linear", align_corners=False)

        phase_inc = (2.0 * math.pi * f0_wave) / float(self.sample_rate)
        base_phase = torch.cumsum(phase_inc, dim=-1)
        harm_idx = torch.arange(1, self.num_harmonics + 1, device=mel.device, dtype=mel.dtype).view(1, -1, 1)
        harmonics = torch.sin(base_phase * harm_idx) * harm_wave

        white = torch.randn((b, self.num_noise_bands, t_wave), device=mel.device, dtype=mel.dtype, generator=generator)
        shaped_noise = white * noise_wave * 0.1
        dsp_feat = self.dsp_proj(torch.cat([harmonics, shaped_noise], dim=1))

        h = self.res1(self.up1(feat))
        h = self.res2(self.up2(h))
        h = self.res3(self.up3(h))

        combined = h + dsp_feat
        return torch.tanh(self.wave_conv(F.silu(self.out_norm(combined))))


class MusicAudioBundle(nn.Module):
    """Combined MelGenerator + MelToWaveVocoder bundle stored in music_audio.pt."""

    SAMPLE_RATE = 22050
    HOP_LENGTH = 256
    N_MELS = 64

    def __init__(self) -> None:
        super().__init__()
        self.mel_gen = MelGenerator(n_mels=self.N_MELS)
        self.vocoder = MelToWaveVocoder(
            n_mels=self.N_MELS,
            sample_rate=self.SAMPLE_RATE,
            hop_length=self.HOP_LENGTH,
        )

    def generate_mel(
        self,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
        bpm: float = 120.0,
        duration_sec: float = 4.0,
        generator: torch.Generator | None = None,
        input_mel: torch.Tensor | None = None,
        strength: float = 1.0,
    ) -> torch.Tensor:
        b = cond_pooled.shape[0]
        dev = cond_pooled.device
        dtype = cond_pooled.dtype
        if input_mel is not None:
            t_mel = input_mel.shape[-1]
        else:
            t_mel = max(8, int(round((float(duration_sec) * self.SAMPLE_RATE) / self.HOP_LENGTH)))

        noise = torch.randn(
            (b, self.mel_gen.in_noise_ch, t_mel),
            device=dev,
            dtype=dtype,
            generator=generator,
        )
        pred_mel = self.mel_gen(noise, cond_tokens, cond_pooled, bpm=bpm)
        if input_mel is not None:
            alpha = float(max(0.0, min(1.0, strength)))
            return (1.0 - alpha) * input_mel + alpha * pred_mel
        return pred_mel

    def decode_waveform(
        self,
        mel: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return self.vocoder(mel, generator=generator)

    @torch.no_grad()
    def generate_audio(
        self,
        cond_tokens: torch.Tensor,
        cond_pooled: torch.Tensor,
        bpm: float = 120.0,
        duration_sec: float = 4.0,
        generator: torch.Generator | None = None,
        input_mel: torch.Tensor | None = None,
        strength: float = 1.0,
    ) -> tuple[torch.Tensor, int]:
        mel_spec = self.generate_mel(
            cond_tokens,
            cond_pooled,
            bpm,
            duration_sec,
            generator,
            input_mel,
            strength,
        )
        waveform = self.vocoder(mel_spec, generator=generator)
        return waveform, self.SAMPLE_RATE
