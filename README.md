# ULUNAS-AEC · Model Export & Inference

A **two-channel acoustic echo cancellation (AEC) model** built on
[Xiaobin-Rong/ULUNAS](https://github.com/Xiaobin-Rong/ulunas) (the DNS3
noise-suppression model, Ultra-light Neural Universe of Suppression):
it takes the near-end mic (e) plus the far-end reference (far→y) spectral
features, predicts a real-valued suppression mask, and applies it to the
e-channel complex spectrum to remove echo while keeping near-end speech.
About **172K parameters**; ONNX Runtime CPU single-stream RTF ≈ 0.03.

This repository covers the two deployment-side pieces:

* **Model export** — training checkpoint → streaming ONNX
  (with an automatic two-pass parity check at export time)
* **Model forward inference** — a frame-by-frame streaming inference loop in
  numpy + soundfile + onnxruntime (no torch); embedded/server drivers can be
  ported from the same pattern

## Layout

```
├── models/
│   ├── ulunas_aec.py            # Training model (full-sequence, differentiable,
│   │                            #   e/y dual-channel) + base blocks
│   └── ulunas_aec_stream.py     # Deployment streaming model (frame-by-frame +
│                                #   18 state caches; state_dict keys identical
│                                #   to the training model)
├── export_deploy.py             # Model export: checkpoint → streaming ONNX
├── infer_onnx.py                # Forward inference: frame-by-frame streaming ONNX
│                                #   echo-cancellation demo (torch-free)
├── best.tar                     # Trained weights (epoch 97, ri variant, 6ch feats)
├── ulunas-aec-ri1-stream.onnx   # Exported deployment model (bitwise-consistent
│                                #   with best.tar)
├── samples/                     # Demo material (16k mono int16 raw)
│   ├── mic_in.raw               # Near-end mic (with echo)
│   └── mic_far.raw              # Far-end reference
└── requirements.txt
```

## Model summary

| Item | Value |
|---|---|
| Architecture | ULUNAS: ERB sub-banding → encoder (5 blocks) → DPGRNN×2 → decoder (5 blocks) → real-valued sigmoid mask |
| Input | e = near-end mic waveform, y = far-end reference waveform (16 kHz) |
| Feature variant | `ri` = [mag,re,im]×(e,y) → 6ch (a `logmag` 2ch variant also exists: distinguished by the first-conv channel count 6/2; checkpoints are not interchangeable) |
| Spectral params | n_fft=512, hop=256, 16 kHz periodic hann, 257-bin one-sided spectrum |
| Output | 257-bin real mask, enh_spec = spec_e × mask |
| Params | 171.9K |

## Export

```bash
python export_deploy.py best.tar ulunas-aec-ri1-stream.onnx
```

The checkpoint's state_dict keys are identical to `StreamULUNASAEC`, so it
loads strictly with zero remapping; the feature variant is auto-detected from
the first conv's channel count (1/2ch = logmag, 6ch = ri). After export, two
parity checks run automatically — **any failure aborts the export**:

1. torch streaming vs full-sequence (per-frame masks on the same random pair)
2. ONNX vs torch streaming

Measured on the shipped model: `torch streaming vs full-seq max|d| = 1.15e-06`,
`ONNX vs torch streaming max|d| = 2.37e-06`.

## Inference

```bash
python infer_onnx.py --near samples/mic_in.raw --far samples/mic_far.raw --out enh.wav
```

Inputs accept `.wav` or `.raw` (16k mono int16 PCM); output is a 16-bit wav.
Use `--far-delay-ms D` to delay the far reference by D milliseconds
(`y[n] = far[n−D]`, zero-padded at the head) to compensate the
acoustic/link path delay before feeding the model.

Measured on the 41.6 s sample pair (250 ms alignment): 2603 frames, RTF 0.033,
RMS 0.0570 → 0.0018 (−30.0 dB, echo suppressed). Waveform-level parity against
the full-sequence training model (`models.ulunas_aec.build_model('best.tar')`):
`max|d| = 4.1e-07`.

## ONNX graph contract (for deployment drivers)

```
Inputs (20):   spec_e, spec_y   (1,1,257,2)   per-frame re/im spectra (framing is
                                              done on the driver side, centered STFT)
               + 18 state caches (table below, all zeros on the first frame)
Outputs (20):  mask             (1,1,257,1)   real-valued sigmoid mask
               enh_spec         (1,1,257,2)   spec_e × mask
               + 18 cache copies (<name>_out, feed back into the next frame)
```

| Cache | Shape | Cache | Shape |
|---|---|---|---|
| enconv_cache1 | (1, 6, 2, 129) | deconv_cache1 | (1, 24, 1, 33) |
| enconv_cache2 | (1, 24, 1, 65) | deconv_cache2 | (1, 12, 1, 33) |
| enconv_cache3 | (1, 24, 1, 33) | deconv_cache3 | (1, 12, 2, 65) |
| entra_cache1 | (1, 1, 24) | detra_cache1 | (1, 1, 64) |
| entra_cache2 | (1, 1, 48) | detra_cache2 | (1, 1, 48) |
| entra_cache3 | (1, 1, 48) | detra_cache3 | (1, 1, 48) |
| entra_cache4 | (1, 1, 64) | detra_cache4 | (1, 1, 24) |
| entra_cache5 | (1, 1, 32) | detra_cache5 | (1, 1, 2) |
| inter_cache1 | (1, 33, 16) | inter_cache2 | (1, 33, 16) |

> The channel dim of `enconv_cache1` equals the feature variant (ri = 6 /
> logmag = 2); re-exporting with a different variant changes only this dim —
> the other 17 cache shapes are unchanged.

Framing / driver conventions (same as `infer_onnx.py`):

* hop=256, win=512, 16 kHz periodic hann (`0.5−0.5cos(2πn/512)`), centered
  convention: frame t is centered at sample 256t, i.e. it needs samples
  `[256t−256, 256t+256)` — a 256-sample (16 ms) lookahead;
* caches must be **zero-initialized** on the first frame (= the training
  model's front zero-padding), then fed back frame by frame;
* waveform reconstruction: overlap-add `Σ(win·irfft(enh_spec)) / Σ(win²)`,
  dropping the leading 256-sample offset; the tail beyond whole frames is
  zero-padded per the training convention (see the istft note in
  `models/ulunas_aec.py`).

## Dependencies

```
numpy
soundfile          # audio IO (inference demo)
onnxruntime        # inference + export parity check
onnx
torch>=2.0         # only export_deploy.py needs it
```

## Credits

* Network blocks vendored from [Xiaobin-Rong/ULUNAS](https://github.com/Xiaobin-Rong/ul-unas)
  (DNS3 suppression model): einops → native reshape, encoder first-block input
  channels parameterized for the e/y dual channel; everything else kept verbatim
* Training code modified from [Xiaobin-Rong/se-train](https://github.com/Xiaobin-Rong/SEtrain)
