# Rheed-Gaussian: notes for Claude

GaussNN, the spot-fitting CNN: 48×48 crop → 7 normalized params
`[cx, cy, sx, sy, sin2θ, cos2θ, I]`. Multiply them by `params.scaling` to get physical units.
This repo is a submodule of FastRHEED, whose `.claude/CLAUDE.md` (not in git) has the compute
rules and the benchmark method. Branches: `main`, level with `abdel_dev`.

## Environment

- Use `../.venv/bin/python` and run from this directory (config paths are relative to the cwd).
- `hls4ml` is not in the venv. `main.py` is a stub.

## Training scripts

| Script | Config | Data |
|---|---|---|
| `train_real.py` | `configs/real.yaml` | crops from `../data/RHEED_4848_test6.h5` (`spot_1..3`), split by growth 7/2/1 |
| `train_synthetic.py` | `configs/synthetic.yaml` | one rotated Gaussian per crop on a half-normal noise floor |
| `train_hybrid.py` | `configs/hybrid.yaml` | `hybrid.synthetic_fraction` (0.5) synthetic, exact after the real filter |

- Self-supervised: `make_training_model` wraps the network with a fixed layer that renders the
  predicted Gaussian. The loss is a weighted reconstruction MSE (weight = target + `bg_weight`
  0.13), evaluated on peak-normalized crops (`loss.peak_norm` 1, `loss.peak_floor` 0.2).
  Synthetic labels are used only for test plots.
- Model: QKeras, 8 bits, `integer_bits` 0, conv filters `[6, 8, 8]`, pools `[2, 2, 3]`,
  dense 28.
- Real crops with raw contrast `(max - min) / 256 < filter.min_peak` (0.05) are dropped, the same
  in both normalization modes.
- `hybrid.yaml` is `real.yaml` (sizes 100k / 10k / 10k, batch 128, `params.scaling`
  `[48, 48, 10, 10, 1, 1, 1]`) plus the `gaussian` section of `synthetic.yaml`. The user decided
  this: when real and synthetic differ, use the real one. Test sets are separate per source.
- Output: `Models/<name>/` holds the model, `config.yaml`, `history.json` and `test_metrics.json`
  (`test_loss_recon_real` / `_synthetic` for hybrid), plus `plots/`.
- Tracked models: `hybrid_minmax_model` (current default), `hybrid_flow_model` (bg256),
  `real_flow_model`, `gen_flow_model`.

## Normalization (`normalize.py`)

- `normalization.mode`:
  - `minmax`: a bit-exact NumPy port of Rheed-HW `pre_gaus_normalizer.sv`. It takes min and max
    over in-bounds pixels (zero pads excluded), uses `RECIP[r] = round(2^18 / r)`, computes
    `u = ((p - min) * RECIP + 128) >> 8`, and feeds `u / 1024`. A flat crop becomes all zeros.
    It was checked against the RTL in xsim with 0 mismatches.
  - `bg256`: the legacy `(p - min) / 256`. Synthetic crops: `p / 256`.
- A config without the key means `bg256`, so old configs and models reproduce.
- In minmax mode the synthetic intensity labels are rescaled by `255 / range`.
- `Rheed-Eval/inference.py` reads the mode from the model dir's `config.yaml`. With minmax it
  multiplies intensity back by each crop's range; with bg256 it multiplies by 256.
- Any change to `normalize.py` must stay bit-exact with the RTL. The RTL is on Rheed-HW branch
  `pre-gaus-normalizer`; it is not yet on HW `main`.

## Results so far

`hybrid_minmax_model` vs `hybrid_flow_model` through the Rheed-Eval pipeline (commit `5cd05b6`):

- on 305 synthetic frames: median centre error 0.53 → 0.22 px, θ 9.4 → 2.8°, intensity
  5.0 → 1.4%;
- on 105 real STO frames: median relative residual 25.2 → 22.3%.

There is no multi-seed GaussNN benchmark yet (`run_trials.py` varies FOLO only).

## `hls_convert.py`

- Same settings as Rheed-Folo's (Vitis, `io_stream`, Latency, 2 ns, `xcku035-fbva676-2-e`),
  project name `gaussian`. It converts only the 7-parameter network; the reconstruction layer is a
  training wrapper.
- `compare.json` reports the QKeras-vs-HLS difference per parameter in physical units.
- The input is `ap_fixed<16,6>`: the core expects crops in [0, 1), which the hardware normalizer
  provides as `u / 1024`.
- The outputs are normalized params: multiply them by `params.scaling`.
