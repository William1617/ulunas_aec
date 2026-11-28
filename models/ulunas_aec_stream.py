# -*- coding: utf-8 -*-
"""ULUNAS-AEC deployment streaming model (frame-by-frame + state caches).

Provenance and correspondence:
* Block structure = a vendored copy of traincode/ulunas/ulunas_stream2.py,
  with changes:
    - einops.rearrange → native reshape (no einops dependency)
    - debug prints removed
    - Encoder first block in_channels=2 (AEC dual channel, matching the
      training model)
* **state_dict keys are fully identical to the training model
  models/ulunas_aec.TrainULUNASAEC** (same ops.N Sequential layout) ⇒
  export_deploy strict-loads directly with zero remapping.
* Graph interface (mirrors the feeding convention of the gtcrn-aec
  deployment ONNX):
    Inputs spec_e/spec_y: (1,1,257,2) re/im interleaved frame spectra
    (the centered-STFT framing is the driver's responsibility), log10
    magnitude computed inside the graph (ULUNAS feature);
    Outputs mask: (1,1,257,1) real-valued sigmoid mask, enh_spec:
    (1,1,257,2) = spec_e×mask, plus 18 cache copy-backs.
* Cache geometry (same as ulunas_stream2 __main__, only enconv_cache1
  channels 1→2):
    enconv1 (1,2,2,129)  enconv2 (1,24,1,65)  enconv3 (1,24,1,33)
    entra1-5 (1,1,24/48/48/64/32)
    deconv1 (1,24,1,33)  deconv2 (1,12,1,33)  deconv3 (1,12,2,65)
    detra1-5 (1,1,64/48/48/24/2)   inter1-2 (1,33,16)
"""
import torch
import torch.nn as nn

# Reuse the training model's constant blocks (ERB/AffinePReLU/FA/Shuffle/
# GRNN/DPGRNN + geometry params)
from .ulunas_aec import (ERB, AffinePReLU, FA, Shuffle as _ShuffleBase,   # noqa: F401
                         GRNN, DPGRNN,
                         TYPES, STRIDES, GROUPS, CHANNELS, KERNELS, WIDTHS,
                         ERB_LOW, ERB_HIGH)

OPSET = 11


# Cache list: (name, shape) — zero init = the full-sequence version's front
# zero-padding. The channel dim of enconv_cache1 = the training model's
# first-layer in_channels (feat_ch: logmag=2 / ri=6, see
# models/ulunas_aec.TrainULUNASAEC) — pick the list via cache_specs(feat_ch);
# CACHE_SPECS = logmag default (backward compat, old test scripts keep
# working; ri-variant ONNX drivers must switch to cache_specs(6))
def cache_specs(feat_ch=2):
    assert feat_ch in (2, 6), feat_ch
    return [
        ('enconv_cache1', (1, feat_ch, 2, 129)),
        ('enconv_cache2', (1, 24, 1, 65)),
        ('enconv_cache3', (1, 24, 1, 33)),
        ('entra_cache1', (1, 1, 24)),
        ('entra_cache2', (1, 1, 48)),
        ('entra_cache3', (1, 1, 48)),
        ('entra_cache4', (1, 1, 64)),
        ('entra_cache5', (1, 1, 32)),
        ('deconv_cache1', (1, 24, 1, 33)),
        ('deconv_cache2', (1, 12, 1, 33)),
        ('deconv_cache3', (1, 12, 2, 65)),
        ('detra_cache1', (1, 1, 64)),
        ('detra_cache2', (1, 1, 48)),
        ('detra_cache3', (1, 1, 48)),
        ('detra_cache4', (1, 1, 24)),
        ('detra_cache5', (1, 1, 2)),
        ('inter_cache1', (1, 33, 16)),
        ('inter_cache2', (1, 33, 16)),
    ]


CACHE_SPECS = cache_specs(2)
INPUT_NAMES = ['spec_e', 'spec_y'] + [n for n, _ in CACHE_SPECS]
OUTPUT_NAMES = ['mask', 'enh_spec'] + [n + '_out' for n, _ in CACHE_SPECS]


class cTFAStream(nn.Module):
    """Streaming cTFA (ta_gru hidden threaded through the cache; FA is stateless)."""

    def __init__(self, channels, width):
        super().__init__()
        self.channels = channels
        self.ta_gru = nn.GRU(channels, channels * 2, 1, batch_first=True)
        self.ta_fc = nn.Linear(channels * 2, channels)
        self.fa = FA(width)

    def forward(self, x, h_cache):
        """x: (B,C,T,F)"""
        zt = torch.mean(x.pow(2), dim=-1)                   # (B,C,T)
        at, newh_cache = self.ta_gru(zt.transpose(1, 2), h_cache)
        at = self.ta_fc(at).transpose(1, 2)
        at = torch.sigmoid(at)

        af = self.fa(x)
        af = torch.sigmoid(af)

        return at[..., None] * x * af[:, None], newh_cache


class XConvBlockStream(nn.Module):
    """Streaming XConvBlock (param keys identical to the full-sequence
    version: ops.N)."""

    def __init__(self, in_channels, out_channels, width, kernel_size,
                 stride: int = 1, groups: int = 1, use_deconv: bool = False,
                 is_last: bool = False):
        super().__init__()
        self.g = groups
        self.use_deconv = use_deconv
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
        self.kt = kt

        self.ops = nn.Sequential(
            nn.ZeroPad2d([0, 0, 0, 0]),                      # placeholder (causal pad carried by the cache)
            conv_module(in_channels, out_channels, kernel_size,
                        stride=(1, stride), padding=(pt, pf), groups=groups),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, width) if not is_last else nn.Identity(),
            cTFAStream(out_channels, width),
            _ShuffleBase() if (not is_last and groups == 2) else nn.Identity()
        )

    def forward(self, x, conv_cache=None, tra_cache=None):
        if conv_cache is not None:
            x = torch.cat([conv_cache, x], dim=2)
        new_cache = x[:, :, 1:, :]
        x = self.ops[1](x)
        x = self.ops[2](x)
        x = self.ops[3](x)
        x, newtra_cache = self.ops[4](x, tra_cache)
        x = self.ops[5](x)
        return x, new_cache, newtra_cache


class XDWSBlockStream(nn.Module):
    def __init__(self, in_channels, out_channels, width, kernel_size,
                 stride: int = 1, groups: int = 1, use_deconv: bool = False,
                 is_last: bool = False):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size]
        kt = kernel_size[0]
        self.use_deconv = use_deconv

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
            _ShuffleBase() if groups == 2 else nn.Identity()
        )
        self.dconv = nn.Sequential(
            nn.ZeroPad2d([0, 0, 0, 0]),
            conv_module(out_channels, out_channels, kernel_size,
                        stride=(1, stride), padding=(pt, pf), groups=out_channels),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, width) if not is_last else nn.Identity(),
            cTFAStream(out_channels, width)
        )

    def forward(self, x, conv_cache=None, tra_cache=None):
        """x: (B, C, T, F)"""
        h = self.pconv(x)
        if conv_cache is not None:
            h = torch.cat([conv_cache, h], dim=2)
        new_cache = h[:, :, 1:, :]
        h = self.dconv[1](h)
        h = self.dconv[2](h)
        h = self.dconv[3](h)
        h, newtra_cache = self.dconv[4](h, tra_cache)
        return h, new_cache, newtra_cache


class XMBBlocksStream(nn.Module):
    def __init__(self, in_channels, out_channels, width, kernel_size,
                 stride: int = 1, groups: int = 1, use_deconv: bool = False,
                 is_last: bool = False):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size]
        kt = kernel_size[0]
        self.use_deconv = use_deconv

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
            _ShuffleBase() if groups == 2 else nn.Identity()
        )
        self.dconv = nn.Sequential(
            nn.ZeroPad2d([0, 0, 0, 0]),
            conv_module(out_channels, out_channels, kernel_size,
                        stride=(1, stride), padding=(pt, pf), groups=out_channels),
            nn.BatchNorm2d(out_channels),
            AffinePReLU(out_channels, width)
        )
        self.pconv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, groups=groups),
            nn.BatchNorm2d(out_channels),
            cTFAStream(out_channels, width)
        )
        self.shuffle = _ShuffleBase() if (not is_last and groups == 2) else nn.Identity()

    def forward(self, x, conv_cache=None, tra_cache=None):
        input = x
        x = self.pconv1(x)
        if conv_cache is not None:
            x = torch.cat([conv_cache, x], dim=2)
        new_cache = x[:, :, 1:, :]
        x = self.dconv[1](x)
        x = self.dconv[2](x)
        x = self.dconv[3](x)
        x = self.pconv2[0](x)
        x = self.pconv2[1](x)
        x, tra_cache = self.pconv2[2](x, tra_cache)
        if x.shape == input.shape:
            x = x + input
        x = self.shuffle(x)
        return x, new_cache, tra_cache


class DPGRNNStream(DPGRNN):
    """Streaming DPGRNN (inter GRU hidden threaded through the cache; intra
    is stateless)."""

    def forward(self, x, inter_cache):
        """x: (B, C, T, F)"""
        x = x.permute(0, 2, 3, 1)                           # (B,T,F,C)
        intra_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        intra_x = self.intra_rnn(intra_x)[0]
        intra_x = self.intra_fc(intra_x)
        intra_x = intra_x.reshape(x.shape[0], -1, self.width, self.input_size)
        intra_x = self.intra_ln(intra_x)
        intra_out = torch.add(x, intra_x)

        x = intra_out.permute(0, 2, 1, 3)                   # (B,F,T,C)
        inter_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        inter_x, inter_cache = self.inter_rnn(inter_x, inter_cache)
        inter_x = self.inter_fc(inter_x)
        inter_x = inter_x.reshape(x.shape[0], self.width, -1, self.input_size)
        inter_x = inter_x.permute(0, 2, 1, 3)
        inter_x = self.inter_ln(inter_x)
        inter_out = torch.add(intra_out, inter_x)

        dual_out = inter_out.permute(0, 3, 1, 2)            # (B,C,T,F)
        return dual_out, inter_cache


class EncoderStream(nn.Module):
    def __init__(self, types, channels, widths, kernels, strides, groups,
                 in_channels=1):
        super().__init__()
        block_types = [XConvBlockStream, XDWSBlockStream, XMBBlocksStream]
        en_convs = []
        for i in range(len(types)):
            en_convs.append(block_types[types[i]](
                in_channels, channels[i], widths[i],
                kernels[i], strides[i], groups=groups[i]))
            in_channels = channels[i]
        self.en_convs = nn.ModuleList(en_convs)

    def forward(self, x, conv_cache_e0, conv_cache_e1, conv_cache_e2,
                tfa_cache_e0, tfa_cache_e1, tfa_cache_e2, tfa_cache_e3,
                tfa_cache_e4):
        en_outs = []
        x, conv_cache_e0, tfa_cache_e0 = self.en_convs[0](
            x, conv_cache_e0, tfa_cache_e0)
        en_outs.append(x)
        x, conv_cache_e1, tfa_cache_e1 = self.en_convs[1](
            x, conv_cache_e1, tfa_cache_e1)
        en_outs.append(x)
        x, conv_cache_e2, tfa_cache_e2 = self.en_convs[2](
            x, conv_cache_e2, tfa_cache_e2)
        en_outs.append(x)
        x, _, tfa_cache_e3 = self.en_convs[3](x, None, tfa_cache_e3)
        en_outs.append(x)
        x, _, tfa_cache_e4 = self.en_convs[4](x, None, tfa_cache_e4)
        en_outs.append(x)
        return (x, en_outs, conv_cache_e0, conv_cache_e1, conv_cache_e2,
                tfa_cache_e0, tfa_cache_e1, tfa_cache_e2, tfa_cache_e3,
                tfa_cache_e4)


class DecoderStream(nn.Module):
    def __init__(self, types, channels, widths, kernels, strides, groups,
                 final_width):
        super().__init__()
        block_types = [XConvBlockStream, XDWSBlockStream, XMBBlocksStream]
        de_convs = []
        in_channels = channels[-1]
        for i in range(len(types) - 1, 0, -1):
            de_convs.append(block_types[types[i]](
                in_channels, channels[i - 1], widths[i - 1],
                kernels[i], strides[i], groups[i], use_deconv=True))
            in_channels = channels[i - 1]
        de_convs.append(block_types[types[0]](
            in_channels, 1, final_width, kernels[0], strides[0], groups[0],
            use_deconv=True, is_last=True))
        self.de_convs = nn.ModuleList(de_convs)

    def forward(self, x, en_outs, conv_cache_d2, conv_cache_d3, conv_cache_d4,
                tfa_cache_5, tfa_cache_6, tfa_cache_7, tfa_cache_8,
                tfa_cache_9):
        x, _, tfa_cache_5 = self.de_convs[0](x + en_outs[4], None, tfa_cache_5)
        x, _, tfa_cache_6 = self.de_convs[1](x + en_outs[3], None, tfa_cache_6)
        x, conv_cache_d2, tfa_cache_7 = self.de_convs[2](
            x + en_outs[2], conv_cache_d2, tfa_cache_7)
        x, conv_cache_d3, tfa_cache_8 = self.de_convs[3](
            x + en_outs[1], conv_cache_d3, tfa_cache_8)
        x, conv_cache_d4, tfa_cache_9 = self.de_convs[4](
            x + en_outs[0], conv_cache_d4, tfa_cache_9)
        x = torch.sigmoid(x)
        return (x, conv_cache_d2, conv_cache_d3, conv_cache_d4,
                tfa_cache_5, tfa_cache_6, tfa_cache_7, tfa_cache_8,
                tfa_cache_9)


class StreamULUNASAEC(nn.Module):
    """Frame-by-frame streaming ULUNAS-AEC: (spec_e, spec_y, 18 caches) ->
    (mask, enh_spec, 18 caches).

    feat_mode='logmag' (default, the u1/u2 variant) / 'ri' (6ch, GTCRN
    _feat3-style) — same params as the training model TrainULUNASAEC;
    cache geometry via cache_specs(feat_ch)."""

    def __init__(self, n_fft=512, hop_len=256, win_len=512, feat_mode='logmag'):
        super().__init__()
        assert feat_mode in ('logmag', 'ri'), feat_mode
        self.feat_mode = feat_mode
        self.feat_ch = 2 if feat_mode == 'logmag' else 6
        self.n_fft, self.hop_len, self.win_len = n_fft, hop_len, win_len
        self.erb = ERB(ERB_LOW, ERB_HIGH, nfft=n_fft, high_lim=8000, fs=16000)
        self.encoder = EncoderStream(TYPES, CHANNELS, WIDTHS, KERNELS, STRIDES,
                                     GROUPS, in_channels=self.feat_ch)
        self.dpgrnn = nn.ModuleList(
            [DPGRNNStream(CHANNELS[-1], WIDTHS[-1], CHANNELS[-1]) for _ in range(2)])
        self.decoder = DecoderStream(TYPES, CHANNELS, WIDTHS, KERNELS, STRIDES,
                                     GROUPS, final_width=ERB_LOW + ERB_HIGH)

    @staticmethod
    def _logmag_frame(spec):
        """spec (B,1,257,2) re/im -> (B,1,1,257) log10 magnitude."""
        re, im = spec[..., 0], spec[..., 1]              # (B,1,257)
        m = torch.sqrt(re * re + im * im).clamp(1e-12)
        return torch.log10(m).unsqueeze(2)

    @staticmethod
    def _ri_frame(spec):
        """spec (B,1,257,2) re/im -> (B,3,1,257) [mag,re,im] (same as training _feat3)."""
        re, im = spec[..., 0], spec[..., 1]              # (B,1,257)
        mag = torch.sqrt(re * re + im * im + 1e-12)
        return torch.stack([mag, re, im], dim=1)         # (B,3,1,257)

    def forward(self, spec_e, spec_y,
                enconv_cache1, enconv_cache2, enconv_cache3,
                entra_cache1, entra_cache2, entra_cache3, entra_cache4,
                entra_cache5,
                deconv_cache1, deconv_cache2, deconv_cache3,
                detra_cache1, detra_cache2, detra_cache3, detra_cache4,
                detra_cache5,
                inter_cache1, inter_cache2):
        if self.feat_mode == 'ri':
            feat = torch.cat([self._ri_frame(spec_e),
                              self._ri_frame(spec_y)], dim=1)     # (B,6,1,257)
        else:
            feat = torch.cat([self._logmag_frame(spec_e),
                              self._logmag_frame(spec_y)], dim=1)  # (B,2,1,257)
        feat = self.erb.bm(feat)                                   # (B,feat_ch,1,129)

        (feat, en_outs,
         enconv_cache1, enconv_cache2, enconv_cache3,
         entra_cache1, entra_cache2, entra_cache3, entra_cache4,
         entra_cache5) = self.encoder(
            feat, enconv_cache1, enconv_cache2, enconv_cache3,
            entra_cache1, entra_cache2, entra_cache3, entra_cache4, entra_cache5)

        feat, inter_cache1 = self.dpgrnn[0](feat, inter_cache1)
        feat, inter_cache2 = self.dpgrnn[1](feat, inter_cache2)

        (m_feat, deconv_cache1, deconv_cache2, deconv_cache3,
         detra_cache1, detra_cache2, detra_cache3, detra_cache4,
         detra_cache5) = self.decoder(
            feat, en_outs, deconv_cache1, deconv_cache2, deconv_cache3,
            detra_cache1, detra_cache2, detra_cache3, detra_cache4, detra_cache5)

        m = self.erb.bs(m_feat)                                    # (B,1,1,257)
        mask = m.permute(0, 1, 3, 2)                               # (B,1,257,1)
        enh_spec = torch.cat([spec_e[..., 0:1] * mask,
                              spec_e[..., 1:2] * mask], dim=-1)     # (B,1,257,2)

        return (mask, enh_spec,
                enconv_cache1, enconv_cache2, enconv_cache3,
                entra_cache1, entra_cache2, entra_cache3, entra_cache4,
                entra_cache5,
                deconv_cache1, deconv_cache2, deconv_cache3,
                detra_cache1, detra_cache2, detra_cache3, detra_cache4,
                detra_cache5,
                inter_cache1, inter_cache2)
