# -*- coding: utf-8 -*-
"""ULUNAS-AEC training model (full-sequence batch version). **Defaults to
retraining from scratch** (random init); the DNS3 denoising checkpoint is only
an optional fine-tuning entry point (strict validation + first-layer
dual-channel surgery).

Provenance and correspondence:
* Network blocks = a **vendored copy** of traincode/ulunas/ulunas.py
  (Xiaobin-Rong ULUNAS, the DNS3 denoising model), with only two changes:
    - einops.rearrange → native reshape (this file does not depend on einops,
      so the minimal training env needs no extra package)
    - Encoder first-block in_channels parameterized (1 = original denoising /
      2 = AEC dual channel)
  Module attribute names/structure kept verbatim (ops.N Sequential indexing
  etc.) ⇒ the DNS3 ckpt's 431 tensors strict-load directly = hard validation
  of structural correctness.
* AEC adaptation (mirrors gtcrn_aec's e/y dual-channel idea, but follows
  ULUNAS's own feature convention):
    - Inputs are two waveforms (e, y): feat = cat([log10|E|, log10|Y|])
      → (B,2,T,257) (the original single-input log10|spec| expanded from 1
      to 2 channels, no mag/re/im recombination introduced)
    - First conv encoder.en_convs.0.ops.1.weight (12,1,3,3)→(12,2,3,3):
      ch0 = original DNS3 weights, **ch1 zero-initialized** — initial
      behavior is exactly the DNS3 denoiser (the y channel learns from
      zero; the gradient dL/dw_ch1 ≠ 0 so it trains normally)
    - Output remains ULUNAS's original real-valued sigmoid mask (multiplied
      onto complex spectrum re/im) — the deployment streaming version
      (models/ulunas_aec_stream.py) has state_dict keys fully identical to
      this model, so export_deploy loads it with zero remapping
* STFT/ISTFT = ULUNAS deployment convention: periodic hann
  (torch.hann_window(512), center=True reflect; istft normalized by win²)
  — note this differs from the GTCRN line's sqrt-hann; each is its own
  self-consistent system, do not mix them.

Usage:
    model, info, n_params = build_model()      # train from scratch (default, random init)
    model, ... = build_model('traincode/ulunas/model_trained_on_dns3.tar')
                                              # fine-tune mode (optional): strict validation + surgery
    out = model(e_wav, y_wav)      # (B,L)x2 -> (B,L), differentiable
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# DNS3 checkpoint search: sibling traincode/ulunas/ / repo root (can be
# overridden via build_model argument)
_HERE = Path(__file__).resolve().parent
_CKPT_CANDIDATES = [
    _HERE.parent.parent / 'ulunas' / 'model_trained_on_dns3.tar',   # traincode/ulunas/
    _HERE.parent.parent.parent / 'model_trained_on_dns3.tar',       # repo root
]


def default_ckpt():
    for p in _CKPT_CANDIDATES:
        if p.exists():
            return str(p)
    raise FileNotFoundError(
        'model_trained_on_dns3.tar not found: searched '
        + ', '.join(str(p) for p in _CKPT_CANDIDATES))


# ── Base blocks (vendored from traincode/ulunas/ulunas.py, einops removed) ──
class ERB(nn.Module):
    def __init__(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        super().__init__()
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft // 2 + 1
        self.erb_subband_1 = erb_subband_1
        self.erb_fc = nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)
        self.erb_fc.weight = nn.Parameter(erb_filters, requires_grad=False)
        self.ierb_fc.weight = nn.Parameter(erb_filters.T, requires_grad=False)

    def hz2erb(self, freq_hz):
        return 21.4 * np.log10(0.00437 * freq_hz + 1)

    def erb2hz(self, erb_f):
        return (10 ** (erb_f / 21.4) - 1) / 0.00437

    def erb_filter_banks(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        low_lim = erb_subband_1 / nfft * fs
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, erb_subband_2)
        bins = np.round(self.erb2hz(erb_points) / fs * nfft).astype(np.int32)
        erb_filters = np.zeros([erb_subband_2, nfft // 2 + 1], dtype=np.float32)

        erb_filters[0, bins[0]:bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) \
            / (bins[1] - bins[0] + 1e-12)
        for i in range(erb_subband_2 - 2):
            erb_filters[i + 1, bins[i]:bins[i + 1]] = (np.arange(bins[i], bins[i + 1]) - bins[i] + 1e-12) \
                / (bins[i + 1] - bins[i] + 1e-12)
            erb_filters[i + 1, bins[i + 1]:bins[i + 2]] = (bins[i + 2] - np.arange(bins[i + 1], bins[i + 2]) + 1e-12) \
                / (bins[i + 2] - bins[i] + 1e-12)

        erb_filters[-1, bins[-2]:bins[-1] + 1] = 1 - erb_filters[-2, bins[-2]:bins[-1] + 1]
        erb_filters = erb_filters[:, erb_subband_1:]
        return torch.from_numpy(np.abs(erb_filters))

    def bm(self, x):
        """x: (B,C,T,F)"""
        x_low = x[..., :self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1:])
        return torch.cat([x_low, x_high], dim=-1)

    def bs(self, x_erb):
        """x: (B,C,T,F_erb)"""
        x_erb_low = x_erb[..., :self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1:])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)


class AffinePReLU(nn.Module):
    def __init__(self, channels, width, init=0.25):
        super().__init__()
        self.affine_weight = nn.Parameter(torch.ones(channels, width))
        self.affine_bias = nn.Parameter(torch.zeros(channels, width))
        self.slope_weight = nn.Parameter(torch.empty(channels))
        nn.init.constant_(self.slope_weight, init)

    def forward(self, x):
        y = self.affine_weight[None, :, None, :] * x + self.affine_bias[None, :, None, :]
        y = y + torch.where(x > 0, x, self.slope_weight.view(1, -1, 1, 1) * x)
        return y


class FA(nn.Module):
    """freq attention (per-frame bidirectional GRU along F, no time state)."""

    def __init__(self, nfreq, freq_comp_ratio=4):
        super().__init__()
        self.r = freq_comp_ratio
        self.gru = nn.GRU(self.r, self.r, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * self.r, self.r)

        remainder = nfreq % self.r
        self.pad_len = self.r - remainder if remainder != 0 else 0
        self.F_pad = nfreq + self.pad_len
        self.H = self.F_pad // self.r

    def forward(self, x):
        B, C, T, F = x.shape
        x = torch.mean(x.pow(2), dim=1)                     # (B,T,F)

        x = nn.functional.pad(x, (0, self.pad_len))
        x = x.view(B, T, self.H, self.r)
        x = x.reshape(B * T, self.H, self.r)                # (BT,H,r)
        x, _ = self.gru(x)
        x = self.fc(x)
        x = x.reshape(B, T, self.H, self.r)                 # (B,T,H,r)

        x = x.reshape(B, T, self.F_pad)                     # (B,T,F)
        if self.pad_len > 0:
            x = x[..., :F]
        return x


class cTFA(nn.Module):
    """causal time-frequency attention."""

    def __init__(self, channels, width):
        super().__init__()
        self.channels = channels
        self.ta_gru = nn.GRU(channels, channels * 2, 1, batch_first=True)
        self.ta_fc = nn.Linear(channels * 2, channels)
        self.fa = FA(width)

    def forward(self, x):
        """x: (B,C,T,F)"""
        zt = torch.mean(x.pow(2), dim=-1)                   # (B,C,T)
        at = self.ta_gru(zt.transpose(1, 2))[0]
        at = self.ta_fc(at).transpose(1, 2)                 # (B,C,T)
        at = torch.sigmoid(at)

        af = self.fa(x)
        af = torch.sigmoid(af)

        return at[..., None] * x * af[:, None]


class Shuffle(nn.Module):
    def forward(self, x):
        """x: (B,2C,T,F) -> channel-interleaved shuffle (B,2C,T,F)."""
        x1, x2 = torch.chunk(x, chunks=2, dim=1)
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()                  # (B,C,2,T,F)
        x = x.reshape(x.shape[0], -1, x.shape[3], x.shape[4])   # (B,2C,T,F)
        return x


class XConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, width, kernel_size,
                 stride: int = 1, groups: int = 1, use_deconv: bool = False,
                 is_last: bool = False):
        super().__init__()
        self.g = groups
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size]
        kt = kernel_size[0]

        if use_deconv:
            pt = kt - 1
            conv_module = nn.ConvTranspose2d
        else:
            pt = 0
            conv_module = nn.Conv2d

        pf = kernel_size[1] // 2

        self.ops = nn.Sequential(
            nn.ZeroPad2d([0, 0, kt - 1, 0]),
            conv_module(in_channels, out_channels, kernel_size,
                        stride=(1, stride), padding=(pt, pf), groups=groups),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, width) if not is_last else nn.Identity(),
            cTFA(out_channels, width),
            Shuffle() if (not is_last and groups == 2) else nn.Identity()
        )

    def forward(self, x):
        return self.ops(x)


class XDWSBlock(nn.Module):
    def __init__(self, in_channels, out_channels, width, kernel_size,
                 stride: int = 1, groups: int = 1, use_deconv: bool = False,
                 is_last: bool = False):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size]
        kt = kernel_size[0]

        if use_deconv:
            pt = kt - 1
            conv_module = nn.ConvTranspose2d
        else:
            pt = 0
            conv_module = nn.Conv2d

        pf = kernel_size[1] // 2

        if stride == 2:
            in_width = width // 2 + 1 if use_deconv else width * 2 - 1
        else:
            in_width = width

        self.pconv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, groups=groups),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, in_width),
            Shuffle() if groups == 2 else nn.Identity()
        )
        self.dconv = nn.Sequential(
            nn.ZeroPad2d([0, 0, kt - 1, 0]),
            conv_module(out_channels, out_channels, kernel_size,
                        stride=(1, stride), padding=(pt, pf), groups=out_channels),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, width) if not is_last else nn.Identity(),
            cTFA(out_channels, width)
        )

    def forward(self, x):
        """x: (B, C, T, F)"""
        h = self.pconv(x)
        h = self.dconv(h)
        return h


class XMBBlocks(nn.Module):
    def __init__(self, in_channels, out_channels, width, kernel_size,
                 stride: int = 1, groups: int = 1, use_deconv: bool = False,
                 is_last: bool = False):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size]
        kt = kernel_size[0]

        if use_deconv:
            pt = kt - 1
            conv_module = nn.ConvTranspose2d
        else:
            pt = 0
            conv_module = nn.Conv2d

        pf = kernel_size[1] // 2

        if stride == 2:
            in_width = width // 2 + 1 if use_deconv else width * 2 - 1
        else:
            in_width = width

        self.pconv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, groups=groups),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, in_width),
            Shuffle() if groups == 2 else nn.Identity()
        )
        self.dconv = nn.Sequential(
            nn.ZeroPad2d([0, 0, kt - 1, 0]),
            conv_module(out_channels, out_channels, kernel_size,
                        stride=(1, stride), padding=(pt, pf), groups=out_channels),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, width)
        )
        self.pconv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, groups=groups),
            nn.BatchNorm2d(out_channels),
            cTFA(out_channels, width)
        )
        self.shuffle = Shuffle() if (not is_last and groups == 2) else nn.Identity()

    def forward(self, x):
        input = x
        x = self.pconv1(x)
        x = self.dconv(x)
        x = self.pconv2(x)

        if x.shape == input.shape:
            x = x + input

        x = self.shuffle(x)
        return x


class GRNN(nn.Module):
    """Grouped RNN."""

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True,
                 bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.rnn1 = nn.GRU(input_size // 2, hidden_size // 2, num_layers,
                           batch_first=batch_first, bidirectional=bidirectional)
        self.rnn2 = nn.GRU(input_size // 2, hidden_size // 2, num_layers,
                           batch_first=batch_first, bidirectional=bidirectional)

    def forward(self, x, h=None):
        """x: (B, seq, input_size), h: (layers, B, hidden_size)."""
        if h is None:
            n = self.num_layers * (2 if self.bidirectional else 1)
            h = torch.zeros(n, x.shape[0], self.hidden_size, device=x.device)
        x1, x2 = torch.chunk(x, chunks=2, dim=-1)
        h1, h2 = torch.chunk(h, chunks=2, dim=-1)
        h1, h2 = h1.contiguous(), h2.contiguous()
        y1, h1 = self.rnn1(x1, h1)
        y2, h2 = self.rnn2(x2, h2)
        y = torch.cat([y1, y2], dim=-1)
        h = torch.cat([h1, h2], dim=-1)
        return y, h


class DPGRNN(nn.Module):
    """Grouped Dual-path RNN."""

    def __init__(self, input_size, width, hidden_size, **kwargs):
        super(DPGRNN, self).__init__(**kwargs)
        self.input_size = input_size
        self.width = width
        self.hidden_size = hidden_size

        self.intra_rnn = GRNN(input_size=input_size, hidden_size=hidden_size // 2,
                              bidirectional=True)
        self.intra_fc = nn.Linear(hidden_size, input_size)
        self.intra_ln = nn.LayerNorm((width, input_size), eps=1e-8)

        self.inter_rnn = GRNN(input_size=input_size, hidden_size=hidden_size,
                              bidirectional=False)
        self.inter_fc = nn.Linear(hidden_size, input_size)
        self.inter_ln = nn.LayerNorm((width, input_size), eps=1e-8)

    def forward(self, x):
        """x: (B, C, T, F)"""
        # Intra RNN (along F, bidirectional, stateless per frame)
        x = x.permute(0, 2, 3, 1)                           # (B,T,F,C)
        intra_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        intra_x = self.intra_rnn(intra_x)[0]
        intra_x = self.intra_fc(intra_x)
        intra_x = intra_x.reshape(x.shape[0], -1, self.width, self.input_size)
        intra_x = self.intra_ln(intra_x)
        intra_out = torch.add(x, intra_x)

        # Inter RNN (along T, unidirectional)
        x = intra_out.permute(0, 2, 1, 3)                   # (B,F,T,C)
        inter_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        inter_x = self.inter_rnn(inter_x)[0]
        inter_x = self.inter_fc(inter_x)
        inter_x = inter_x.reshape(x.shape[0], self.width, -1, self.input_size)
        inter_x = inter_x.permute(0, 2, 1, 3)
        inter_x = self.inter_ln(inter_x)
        inter_out = torch.add(intra_out, inter_x)

        dual_out = inter_out.permute(0, 3, 1, 2)            # (B,C,T,F)
        return dual_out


# ULUNAS default geometry (same params as traincode/ulunas/ulunas.py)
TYPES = [0, 2, 1, 2, 1]
STRIDES = [2, 2, 1, 1, 1]
GROUPS = [1, 2, 2, 2, 2]
CHANNELS = [12, 24, 24, 32, 16]
KERNELS = [(3, 3), (2, 3), (2, 3), (1, 5), (1, 5)]
WIDTHS = [65, 33, 33, 33, 33]
ERB_LOW, ERB_HIGH = 65, 64


class Encoder(nn.Module):
    def __init__(self, types, channels, widths, kernels, strides, groups,
                 in_channels=1):
        super().__init__()
        block_types = [XConvBlock, XDWSBlock, XMBBlocks]
        n_blocks = len(types)
        en_convs = []
        for i in range(n_blocks):
            module = block_types[types[i]]
            out_channels = channels[i]
            en_convs.append(module(in_channels, out_channels, widths[i],
                                   kernels[i], strides[i], groups=groups[i]))
            in_channels = out_channels
        self.en_convs = nn.ModuleList(en_convs)

    def forward(self, x):
        en_outs = []
        for i in range(len(self.en_convs)):
            x = self.en_convs[i](x)
            en_outs.append(x)
        return x, en_outs


class Decoder(nn.Module):
    def __init__(self, types, channels, widths, kernels, strides, groups,
                 final_width):
        super().__init__()
        block_types = [XConvBlock, XDWSBlock, XMBBlocks]
        n_blocks = len(types)
        de_convs = []
        in_channels = channels[-1]

        for i in range(n_blocks - 1, 0, -1):
            module = block_types[types[i]]
            out_channels = channels[i - 1]
            de_convs.append(module(in_channels, out_channels, widths[i - 1],
                                   kernels[i], strides[i], groups[i],
                                   use_deconv=True))
            in_channels = out_channels

        module = block_types[types[0]]
        de_convs.append(module(in_channels, 1, final_width, kernels[0],
                               strides[0], groups[0], use_deconv=True,
                               is_last=True))
        self.de_convs = nn.ModuleList(de_convs)

    def forward(self, x, en_outs):
        n_blocks = len(self.de_convs)
        for i in range(n_blocks):
            x = self.de_convs[i](x + en_outs[n_blocks - i - 1])
        x = torch.sigmoid(x)
        return x


class ULUNAS(nn.Module):
    """Original single-input denoising model (vendored) — used only as the
    ckpt structural-validation ruler and equivalence reference."""

    def __init__(self, n_fft=512, hop_len=256, win_len=512):
        super().__init__()
        self.n_fft, self.hop_len, self.win_len = n_fft, hop_len, win_len
        self.erb = ERB(ERB_LOW, ERB_HIGH, nfft=n_fft, high_lim=8000, fs=16000)
        self.encoder = Encoder(TYPES, CHANNELS, WIDTHS, KERNELS, STRIDES, GROUPS)
        self.dpgrnn = nn.Sequential(
            *[DPGRNN(CHANNELS[-1], WIDTHS[-1], CHANNELS[-1]) for _ in range(2)])
        self.decoder = Decoder(TYPES, CHANNELS, WIDTHS, KERNELS, STRIDES, GROUPS,
                               final_width=ERB_LOW + ERB_HIGH)

    def forward(self, input):
        """input: (batch, n_samples)"""
        device = input.device
        n_samples = input.shape[1]
        stft_kwargs = {'n_fft': self.n_fft, 'hop_length': self.hop_len,
                       'win_length': self.win_len,
                       'window': torch.hann_window(self.win_len).to(device),
                       'onesided': True}
        spec = torch.stft(input, **stft_kwargs, return_complex=True)
        spec = torch.view_as_real(spec)                     # (B,F,T,2)
        spec = spec.permute(0, 3, 2, 1)                     # (B,2,T,F)
        feat = torch.log10(torch.norm(spec, dim=1, keepdim=True).clamp(1e-12))

        feat = self.erb.bm(feat)
        feat, en_outs = self.encoder(feat)
        feat = self.dpgrnn(feat)
        m_feat = self.decoder(feat, en_outs)
        m = self.erb.bs(m_feat)

        spec_enh = spec * m
        spec_enh = spec_enh.permute(0, 3, 2, 1)             # (B,F,T,2)
        spec_enh = torch.complex(spec_enh[..., 0], spec_enh[..., 1])
        output = torch.istft(spec_enh, **stft_kwargs)
        output = torch.nn.functional.pad(output, (0, n_samples - output.shape[1]))
        return output


# ── AEC training model (two waveforms -> enhanced waveform, full-sequence) ──
class TrainULUNASAEC(nn.Module):
    """(e, y) -> enhanced waveform. e = jaec LP output or raw mic (dataset
    convention), y = paired far@pin reference — same split as
    TrainGTCRNAEC (gtcrn_aec).

    feat_mode:
      'logmag' (default/original) = [log10|E|, log10|Y|] 2ch (ULUNAS's original
        feature convention, the u1/u2 variants); 'ri' = [mag,re,im]x2 6ch
        (GTCRN _feat3-style proven recipe, added 2026-11-11: u1 had large HF
        residue (3k-8k only +7.9dB vs gtcrn r10ft +22.7); with pure magnitude
        features the HF harmonics and near-end fricative envelopes overlap and
        are hard to separate → introduce complex-spectrum features; raw scale
        is not log-compressed — absorbed by BatchNorm throughout, GTCRN-style
        feeding). The two variants differ in first-layer in_channels (2/6);
        their ckpts are not interchangeable."""

    def __init__(self, n_fft=512, hop_len=256, win_len=512, feat_mode='logmag'):
        super().__init__()
        assert feat_mode in ('logmag', 'ri'), feat_mode
        self.feat_mode = feat_mode
        self.feat_ch = 2 if feat_mode == 'logmag' else 6
        self.n_fft, self.hop_len, self.win_len = n_fft, hop_len, win_len
        # ULUNAS deployment convention: periodic hann (win_length=n_fft ⇒
        # hann_window(512) is the periodic window = np.hanning(513)[:-1]);
        # persistent=False: derived constant stays out of the state_dict
        # (the ckpt has no 'win' entry; persisting it would break strict load)
        self.register_buffer('win', torch.hann_window(win_len),
                             persistent=False)

        self.erb = ERB(ERB_LOW, ERB_HIGH, nfft=n_fft, high_lim=8000, fs=16000)
        self.encoder = Encoder(TYPES, CHANNELS, WIDTHS, KERNELS, STRIDES, GROUPS,
                               in_channels=self.feat_ch)
        self.dpgrnn = nn.Sequential(
            *[DPGRNN(CHANNELS[-1], WIDTHS[-1], CHANNELS[-1]) for _ in range(2)])
        self.decoder = Decoder(TYPES, CHANNELS, WIDTHS, KERNELS, STRIDES, GROUPS,
                               final_width=ERB_LOW + ERB_HIGH)

    def _logmag(self, c):
        """(B,F,T) complex -> (B,1,T,F) log10 magnitude (original ULUNAS feature)."""
        m = torch.sqrt(c.real ** 2 + c.imag ** 2).clamp(1e-12)
        return torch.log10(m).transpose(1, 2).unsqueeze(1)

    @staticmethod
    def _feat3(c):
        """(B,F,T) complex -> (B,3,T,F) [mag,re,im] (same as gtcrn_aec._feat3)."""
        re_, im_ = c.real.transpose(1, 2), c.imag.transpose(1, 2)
        mag = torch.sqrt(re_ * re_ + im_ * im_ + 1e-12)
        return torch.stack([mag, re_, im_], dim=1)

    def forward(self, e_wav, y_wav):                        # (B,L)
        L = e_wav.shape[1]
        stft_kw = dict(n_fft=self.n_fft, hop_length=self.hop_len,
                       win_length=self.win_len, window=self.win,
                       center=True, pad_mode='reflect', return_complex=True)
        se = torch.stft(e_wav, **stft_kw)                   # (B,257,T) complex
        sy = torch.stft(y_wav, **stft_kw)

        if self.feat_mode == 'ri':
            feat = torch.cat([self._feat3(se), self._feat3(sy)], dim=1)  # (B,6,T,257)
        else:
            feat = torch.cat([self._logmag(se), self._logmag(sy)], dim=1)  # (B,2,T,257)
        feat = self.erb.bm(feat)                            # (B,feat_ch,T,129)

        feat, en_outs = self.encoder(feat)
        feat = self.dpgrnn(feat)
        m_feat = self.decoder(feat, en_outs)                # (B,1,T,129)
        m = self.erb.bs(m_feat)                             # (B,1,T,257) real sigmoid mask

        enh = (se.transpose(1, 2) * m[:, 0]).transpose(1, 2)  # complex spec × real mask
        # istft follows the original ULUNAS convention (no length + zero-pad
        # the tail): when L%256≠0, istft(length=L) would reconstruct the tail
        # whereas the original zero-pads it — the two differ only in the last
        # <256 samples; we pick bitwise alignment with the original
        # (= the "surgery≡DNS3" invariant holds down to the waveform)
        out = torch.istft(enh, n_fft=self.n_fft, hop_length=self.hop_len,
                          win_length=self.win_len, window=self.win,
                          center=True)
        out = torch.nn.functional.pad(out, (0, L - out.shape[1]))
        return out


# ── ckpt → model ───────────────────────────────────────────────────────────
def load_ckpt_sd(ckpt_path):
    """Accepts both {'model': sd, ...} training ckpts and bare state_dicts."""
    ck = torch.load(str(ckpt_path), map_location='cpu')
    if isinstance(ck, dict) and 'model' in ck:
        return ck['model'], ck
    return ck, ck


FIRST_CONV = 'encoder.en_convs.0.ops.1.weight'


def expand_first_conv(sd):
    """First-conv surgery 1ch→2ch (ch0 = original weights, ch1 = 0); returns
    the dict unchanged if it is already 2ch."""
    out = dict(sd)
    w0 = sd[FIRST_CONV]
    if w0.shape[1] == 2:
        return out
    assert w0.dim() == 4 and w0.shape[1] == 1, FIRST_CONV
    w = w0.new_zeros((w0.shape[0], 2) + tuple(w0.shape[2:]))
    w[:, :1] = w0
    out[FIRST_CONV] = w
    return out


def build_model(ckpt_path=None, feat_mode='logmag'):
    """Build TrainULUNASAEC.

    ckpt_path=None (default) -> **train from scratch** (random init; user
      decision: no fine-tuning for ulunas, retrain directly; PyTorch default
      init). feat_mode='logmag'/'ri', see the class docstring.
    ckpt_path given     -> fine-tune mode (optional entry): DNS3 ckpt strict
      load validation (single-input original) + first-layer 1→2ch surgery
      (ch1=0, initial behavior exactly = the DNS3 denoiser) — only meaningful
      for logmag (the DNS3 prior lives in the log10 magnitude domain); for
      training ckpts the variant is auto-detected from the first-layer
      channel count (2ch=logmag / 6ch=ri), overriding the feat_mode argument.

    Returns (model, info, n_params); check model.feat_mode/.feat_ch for the variant.
    """
    if ckpt_path is None:
        model = TrainULUNASAEC(feat_mode=feat_mode)
        info = {'ckpt': None, 'epoch': None, 'feat': model.feat_mode}
        return model, info, sum(p.numel() for p in model.parameters())

    sd, ck = load_ckpt_sd(ckpt_path)

    # Training ckpt (dual-input AEC model): variant detected from first-layer
    # channel count (2=logmag / 6=ri), loaded straight into the matching
    # TrainULUNASAEC (architecture validation = strict key set + per-tensor
    # shape assertions)
    if sd[FIRST_CONV].dim() == 4 and sd[FIRST_CONV].shape[1] in (2, 6):
        ckpt_mode = 'logmag' if sd[FIRST_CONV].shape[1] == 2 else 'ri'
        model = TrainULUNASAEC(feat_mode=ckpt_mode).eval()
        msd = model.state_dict()
        missing = set(msd) - set(sd)
        extra = set(sd) - set(msd)
        assert not missing and not extra, (sorted(missing), sorted(extra))
        for k in msd:
            assert tuple(sd[k].shape) == tuple(msd[k].shape), k
        model.load_state_dict(sd)
        info = {'ckpt': str(ckpt_path), 'feat': ckpt_mode,
                'epoch': ck.get('epoch') if isinstance(ck, dict) else None}
        return model, info, sum(p.numel() for p in model.parameters())

    # ① Structural validation: a single-input original strict load passing =
    #   the vendored blocks are verbatim-identical to the official ones
    #   (DNS3 ckpt path) — the DNS3 fine-tuning entry is logmag-only
    assert feat_mode == 'logmag', \
        'DNS3 init_ckpt supports logmag only (DNS3 prior lives in the log10 ' \
        'magnitude domain); ri trains from scratch'
    ref = ULUNAS().eval()
    ref.load_state_dict(sd)

    # ② Dual-channel surgery: first conv ch0=DNS3 / ch1=0 (initial behavior
    #    exactly = the DNS3 denoiser)
    model = TrainULUNASAEC(feat_mode='logmag').eval()
    mapped = expand_first_conv(sd)

    msd = model.state_dict()
    missing = set(msd) - set(mapped)
    extra = set(mapped) - set(msd)
    assert not missing and not extra, (sorted(missing), sorted(extra))
    for k in msd:
        assert tuple(mapped[k].shape) == tuple(msd[k].shape), \
            f'{k}: ckpt {tuple(mapped[k].shape)} vs module {tuple(msd[k].shape)}'
    model.load_state_dict(mapped)

    info = {'ckpt': str(ckpt_path), 'feat': 'logmag',
            'epoch': ck.get('epoch') if isinstance(ck, dict) else None}
    return model, info, sum(p.numel() for p in model.parameters())
