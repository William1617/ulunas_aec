# -*- coding: utf-8 -*-
"""ULUNAS-AEC deployment ONNX forward-inference demo (numpy + soundfile +
onnxruntime, no torch).

Minimal inference loop, written the way an embedded/server driver would:
    1) Driver-side framing: hop=256 / win=512 / 16 kHz periodic hann, centered
       convention (frame t is centered at 256t, i.e. it needs samples
       [256t-256, 256t+256); when processing offline files, both edges are
       reflect-padded = torch.stft center=True; a real-time driver may
       zero-pad the front instead — only the first frame's edge differs);
    2) Frame-by-frame ONNX: spec_e/spec_y (1,1,257,2) + 18 state caches
       (all zeros on the first frame), copy the 18 caches back for the
       next frame;
    3) Reconstruct the waveform from the masked spectrum (enh_spec is
       already computed inside the graph) by overlap-add: Σ(win·frame)/Σ(win²).

Usage (in this directory):
    python infer_onnx.py --near samples/mic_in.raw --far samples/mic_far.raw \
        --out enh.wav
    (inputs accept .raw = int16 mono 16k PCM, or .wav; output is always a
    16-bit wav)

ONNX graph interface (exported by export_deploy.py):
    inputs  spec_e/spec_y + 18 caches   outputs  mask/enh_spec + 18 cache copies
    The caches must be zero-initialized on the first frame (= the training
    full-sequence model's front zero-padding), then fed back frame by frame.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

SR, HOP, WIN = 16000, 256, 512


# ── Audio IO (soundfile; 16k mono) ─────────────────────────────────────────
def load_audio(path):
    """wav (or any soundfile-supported format) / raw (int16) → float32 (L,).
    Multi-channel input is collapsed to channel 0."""
    path = Path(path)
    if path.suffix.lower() == '.raw':       # bare int16 PCM: declare the layout
        x, _ = sf.read(str(path), dtype='float32', samplerate=SR,
                       channels=1, subtype='PCM_16', format='RAW')
        return x
    x, sr = sf.read(str(path), dtype='float32', always_2d=False)
    assert sr == SR, f'{path}: sample rate must be {SR}, got {sr}'
    if x.ndim > 1:                          # (L, ch) → (L,)
        x = x[:, 0]
    return x.astype(np.float32)


def save_wav(path, x):
    sf.write(str(path), np.clip(x, -1.0, 1.0), SR, subtype='PCM_16')


# ── Framing / reconstruction (aligned with torch.stft/istft center=True) ───
def hann_periodic(n=WIN):
    """Periodic hann (same as torch.hann_window(512) = np.hanning(513)[:-1])."""
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def centered_frames(x, w, hop=HOP):
    """Centered reflect framing + rfft → (T, 257, 2) re/im (same as
    torch.stft center=True)."""
    L = len(x)
    half = len(w) // 2
    assert L > half, f'audio too short ({L} samples)'
    T = L // hop + 1
    pad = np.zeros(L + 2 * half, np.float32)
    pad[half:half + L] = x
    for j in range(half):                   # reflect: left = x[256..1], right = x[L-2..L-257]
        pad[j] = x[half - j]
        pad[half + L + j] = x[L - 2 - j]
    fr = np.stack([pad[t * hop:t * hop + len(w)] for t in range(T)])
    spec = np.fft.rfft(w[None, :] * fr, axis=1)
    out = np.zeros((T, len(w) // 2 + 1, 2), np.float32)
    out[:, :, 0] = spec.real
    out[:, :, 1] = spec.imag
    return out


def overlap_add(frames_re, frames_im, w, hop=HOP, L=None):
    """Enhanced spectra re/im → waveform: irfft into frames + windowed
    overlap-add + win² normalization, then drop the centered pad."""
    T, F = frames_re.shape
    win = len(w)
    assert F == win // 2 + 1
    spec = np.fft.irfft(frames_re + 1j * frames_im, n=win, axis=1)   # (T,win)
    buf = np.zeros((T - 1) * hop + win, np.float64)
    wsum = np.zeros_like(buf)
    for t in range(T):
        buf[t * hop:t * hop + win] += spec[t] * w
        wsum[t * hop:t * hop + win] += w * w
    off = win // 2                                       # drop the centered pad
    n = (T - 1) * hop if L is None else min(L, (T - 1) * hop)
    out = buf[off:off + n] / np.maximum(wsum[off:off + n], 1e-8)
    if L is not None and n < L:      # L%hop≠0: zero-pad the tail (same as the
                                     # training model's post-istft pad)
        out = np.pad(out, (0, L - n))
    return out.astype(np.float32)


# ── ONNX frame-by-frame streaming forward ──────────────────────────────────
def stream_infer(sess, spec_e, spec_y):
    """Run the streaming graph frame by frame, return per-frame masks (T,257).
    Caches start from zeros and are fed back each frame."""
    inames = [i.name for i in sess.get_inputs()]
    onames = [o.name for o in sess.get_outputs()]
    cache_names = inames[2:]                             # everything past spec_e/spec_y is a cache
    cache_shapes = {i.name: i.shape for i in sess.get_inputs()}
    caches = {n: np.zeros(cache_shapes[n], np.float32) for n in cache_names}

    # The channel dim of the first-layer cache enconv_cache1 = the feature
    # variant (2=logmag / 6=ri), printed for information only
    feat_ch = cache_shapes['enconv_cache1'][1]
    print(f'  feat variant: {"ri [mag,re,im]x2" if feat_ch == 6 else "logmag"} '
          f'(enconv_cache1 ch={feat_ch}), {len(cache_names)} caches')

    masks = np.empty((spec_e.shape[0], 257), np.float32)
    for t in range(spec_e.shape[0]):
        feeds = {'spec_e': spec_e[t:t + 1].reshape(1, 1, 257, 2),
                 'spec_y': spec_y[t:t + 1].reshape(1, 1, 257, 2)}
        feeds.update(caches)
        res = dict(zip(onames, sess.run(None, feeds)))
        masks[t] = res['mask'][0, 0, :, 0]
        for n in cache_names:
            caches[n] = res[n + '_out']
    return masks


def main():
    ap = argparse.ArgumentParser(description='ULUNAS-AEC ONNX streaming inference demo')
    ap.add_argument('--model', default='ulunas-aec-ri1-stream.onnx',
                    help='streaming ONNX (default: ulunas-aec-ri1-stream.onnx next to this script)')
    ap.add_argument('--near', required=True, help='near-end mic input (e path), wav/raw')
    ap.add_argument('--far', required=True, help='far-end reference (y path), wav/raw')
    ap.add_argument('--out', default='enh.wav', help='output wav')
    ap.add_argument('--far-delay-ms', type=float, default=0.0,
                    help='far-end reference alignment delay (ms): y[n]=far[n-D], i.e. delay '
                         'far by D=ms×16 samples before feeding the model (compensates the '
                         'acoustic/link path delay; zero-padded at the head)')
    args = ap.parse_args()

    mic = load_audio(args.near)
    far = load_audio(args.far)
    L = min(len(mic), len(far))
    mic, far = mic[:L], far[:L]
    if args.far_delay_ms:
        D = int(round(args.far_delay_ms * SR / 1000))
        far = np.concatenate([np.zeros(D, np.float32), far[:L - D]])
        print(f'far alignment delay: {D} samples ({D / SR * 1000:.1f} ms)')
    print(f'near: {args.near} ({L/SR:.2f}s), far: {args.far}')

    win = hann_periodic()
    spec_e = centered_frames(mic, win)
    spec_y = centered_frames(far, win)

    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    t0 = time.perf_counter()
    masks = stream_infer(sess, spec_e, spec_y)
    elapsed = time.perf_counter() - t0
    print(f'  {spec_e.shape[0]} frames, inference {elapsed:.2f}s '
          f'(RTF {elapsed / (L / SR):.3f}, <1 = real-time)')

    # Multiply the mask back in the spectral domain (same formula as the
    # in-graph enh_spec), then overlap-add to rebuild the waveform
    enh = spec_e * masks[:, :, None]
    out = overlap_add(enh[:, :, 0], enh[:, :, 1], win, L=L)

    save_wav(args.out, out)
    rms = lambda x: float(np.sqrt(np.mean(x * x)) + 1e-30)
    print(f'  RMS: mic {rms(mic):.4f} -> enh {rms(out):.4f} '
          f'({20 * np.log10(rms(out) / rms(mic)):+.1f} dB)')
    print(f'done: {args.out}')


if __name__ == '__main__':
    main()
