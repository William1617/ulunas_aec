# -*- coding: utf-8 -*-
"""Trained result → deployment streaming ONNX (20 in / 20 out, dual-spectrum
e/y + 18 caches).

Usage (in this directory):
    python export_deploy.py <checkpoint.tar> [out.onnx]
    (default ckpt = ./best.tar)

The ckpt's state_dict keys are fully identical to StreamULUNASAEC (the blocks
in models/ulunas_aec_stream share the training model's layout), so it loads
strictly with zero remapping. Graph interface:
    Inputs spec_e/spec_y (1,1,257,2) re/im frame spectra (centered-STFT
    framing is done on the driver side, same as the GTCRN deployment
    convention; the ULUNAS feature is computed inside the graph);
    Outputs mask (1,1,257,1) real-valued + enh_spec (1,1,257,2) = spec_e×mask
    + 18 cache copy-backs (zero init = the full-sequence version's front
    zero-padding).
After export a parity check runs automatically:
  ① torch streaming vs full-sequence (per-frame masks on the same pair of
     random waveforms)  ② ONNX vs torch streaming — the export only counts
  as successful when both PASS.

Variant auto-detection: first-conv channel count 1/2ch = logmag (original
DNS3 ckpt expanded to 2ch via zero-padding surgery); 6ch = ri (GTCRN _feat3
style [mag,re,im]×2). The bundled best.tar is the ri variant (epoch 97) and
exports exactly the ulunas-aec-ri1-stream.onnx style.
"""
import sys
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from models.ulunas_aec import (build_model, load_ckpt_sd, expand_first_conv,   # noqa: E402
                               FIRST_CONV)
from models.ulunas_aec_stream import (StreamULUNASAEC, cache_specs,   # noqa: E402
                                      INPUT_NAMES, OUTPUT_NAMES, OPSET)

DEFAULT_CKPT = _HERE / 'best.tar'


def centered_frames(x, win):
    """Centered reflect framing (same as torch.stft center=True), → (T,257,2)."""
    L = len(x)
    assert L > 512
    T = L // 256 + 1
    pad = np.zeros(L + 512, np.float32)
    pad[256:256 + L] = x
    for j in range(256):                 # reflect: left = x[256..1], right = x[L-2..L-257]
        pad[j] = x[256 - j]
        pad[256 + L + j] = x[L - 2 - j]
    fr = np.stack([pad[t * 256:t * 256 + 512] for t in range(T)])
    spec = np.fft.rfft(win[None, :] * fr)
    out = np.zeros((T, 257, 2), np.float32)
    out[:, :, 0] = spec.real
    out[:, :, 1] = spec.imag
    return out


def _mask_from_full(model_full, e, y, win):
    """Full-sequence forward, capture the erb.bs output (real mask) → (T,257) numpy."""
    captured = []
    orig_bs = model_full.erb.bs

    def spy(x):
        out = orig_bs(x)
        captured.append(out.detach().numpy().copy())
        return out
    model_full.erb.bs = spy
    with torch.no_grad():
        model_full(e, y)
    model_full.erb.bs = orig_bs
    return captured[0][0, 0]                          # (T,257)


def _mask_from_stream_torch(model_st, spec_e, spec_y, cache_specs):
    caches = {n: torch.zeros(s) for n, s in cache_specs}
    masks = []
    with torch.no_grad():
        for t in range(spec_e.shape[0]):
            fr_e = torch.from_numpy(spec_e[t:t + 1]).reshape(1, 1, 257, 2)
            fr_y = torch.from_numpy(spec_y[t:t + 1]).reshape(1, 1, 257, 2)
            outs = model_st(fr_e, fr_y, *[caches[n] for n, _ in cache_specs])
            masks.append(outs[0][0, 0, :, 0].numpy().copy())
            for (n, _), o in zip(cache_specs, outs[2:]):
                caches[n] = o
    return np.stack(masks)                            # (T,257)


def _mask_from_onnx(sess, spec_e, spec_y, cache_specs):
    onames = [o.name for o in sess.get_outputs()]
    caches = {n: np.zeros(s, np.float32) for n, s in cache_specs}
    masks = []
    for t in range(spec_e.shape[0]):
        feeds = {'spec_e': spec_e[t:t + 1].reshape(1, 1, 257, 2),
                 'spec_y': spec_y[t:t + 1].reshape(1, 1, 257, 2)}
        feeds.update(caches)
        res = dict(zip(onames, sess.run(None, feeds)))
        masks.append(res['mask'][0, 0, :, 0].copy())
        for n, _ in cache_specs:
            caches[n] = res[n + '_out']
    return np.stack(masks)


def parity_check(ckpt_path, onnx_path):
    print('parity: torch streaming vs full-sequence ...')
    model_full, _, _ = build_model(str(ckpt_path))
    cs = cache_specs(model_full.feat_ch)              # logmag=2ch / ri=6ch
    model_st = StreamULUNASAEC(feat_mode=model_full.feat_mode).eval()
    model_st.load_state_dict(model_full.state_dict())   # keys fully identical, zero remapping

    torch.manual_seed(7)
    L = 8192
    e = torch.randn(1, L) * 0.1
    y = torch.randn(1, L) * 0.1
    win = model_full.win.numpy()

    spec_e = centered_frames(e[0].numpy(), win)
    spec_y = centered_frames(y[0].numpy(), win)

    m_full = _mask_from_full(model_full, e, y, win)     # (T,257)
    m_st = _mask_from_stream_torch(model_st, spec_e, spec_y, cs)
    d1 = np.abs(m_full - m_st).max()
    print(f'  torch streaming vs full-sequence: mask max|d| = {d1:.2e}')
    assert d1 < 5e-3, f'streaming impl not equivalent to full sequence ({d1:.2e})'

    print('parity: ONNX vs torch streaming ...')
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    m_onnx = _mask_from_onnx(sess, spec_e, spec_y, cs)
    d2 = np.abs(m_st - m_onnx).max()
    print(f'  ONNX vs torch streaming: mask max|d| = {d2:.2e}')
    assert d2 < 5e-3, f'ONNX export not equivalent to torch streaming ({d2:.2e})'
    print('  PASS')


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_CKPT)
    out_path = sys.argv[2] if len(sys.argv) > 2 else 'ulunas-aec-stream.onnx'

    sd, ck = load_ckpt_sd(ckpt_path)
    # First-layer channel variant detection: 1/2ch = logmag (original DNS3
    # ckpt expanded to 2ch via zero-padding surgery); 6ch = ri (GTCRN _feat3
    # style; no expand surgery)
    feat_ch = sd[FIRST_CONV].shape[1]
    assert feat_ch in (1, 2, 6), f'unknown first-layer channel count {feat_ch}'
    feat_mode = 'ri' if feat_ch == 6 else 'logmag'
    if feat_ch == 1:
        sd = expand_first_conv(sd)

    model = StreamULUNASAEC(feat_mode=feat_mode).eval()
    ref = model.state_dict()
    missing = set(ref) - set(sd)
    extra = set(sd) - set(ref)
    assert not missing and not extra, (sorted(missing), sorted(extra))
    for k in ref:
        assert tuple(sd[k].shape) == tuple(ref[k].shape), k
    model.load_state_dict(sd)

    cs = cache_specs(model.feat_ch)
    args = [torch.zeros(1, 1, 257, 2), torch.zeros(1, 1, 257, 2)] \
        + [torch.zeros(s) for _, s in cs]
    kw = dict(input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
              opset_version=OPSET)
    try:                    # torch>=2: use the legacy TorchScript exporter (no onnxscript needed)
        torch.onnx.export(model, tuple(args), out_path, dynamo=False, **kw)
    except TypeError:       # torch<2: no dynamo argument
        torch.onnx.export(model, tuple(args), out_path, **kw)
    ep = ck.get('epoch', '?') if isinstance(ck, dict) else '?'
    print(f'exported: {out_path}  (epoch {ep}, feat={feat_mode})')

    parity_check(ckpt_path, out_path)


if __name__ == '__main__':
    main()
