# Rheed-Gaussian

GaussNN, the spot-fitting CNN of FastRHEED. It takes one 48×48 crop around a spot and outputs 7
parameters of a 2D Gaussian: centre x/y, widths x/y, sin 2θ, cos 2θ and intensity. It is trained
without labels: a fixed layer renders the predicted Gaussian and the loss compares it to the crop.

## Train

Run from this directory with `../.venv/bin/python` (or any env with TF 2.14 + QKeras):

```bash
python train_hybrid.py    configs/hybrid.yaml      # real + synthetic crops (the default model)
python train_real.py      configs/real.yaml        # real crops only (data/RHEED_4848_test6.h5)
python train_synthetic.py configs/synthetic.yaml   # synthetic Gaussians only
```

Each run writes `Models/<output.model_name>/`: the saved model, a copy of the config,
`history.json`, `test_metrics.json` and example plots. To evaluate a saved model without
retraining, set `training.train: false` and `training.load_from: Models/<name>`.

## Input normalization

`normalization.mode` in the config sets how each crop is scaled before the network sees it:

- `minmax` (current): `(p - min) / (max - min)`, bit-exact with the FPGA's `pre_gaus_normalizer`
  (`normalize.py`)
- `bg256` (older models): `(p - min) / 256`

The mode is saved with the model, and `Rheed-Eval/inference.py` reads it from there.

## Evaluate

The full pipeline, including this model, runs in `Rheed-Eval`:

```bash
cd ../Rheed-Eval && python inference.py --gauss ../Rheed-Gaussian/Models/<name>
```

## FPGA export

```bash
python hls_convert.py Models/hybrid_minmax_model [--build]
```

This writes a Vitis HLS project of the 7-parameter network. `--build` also runs synthesis, which
needs the Xilinx tools; the conversion also needs `hls4ml`, which is not in the shared `.venv`.
