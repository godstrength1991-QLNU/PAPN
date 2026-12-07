# PAPN and CA-PAPN — probabilistic forecasting of agricultural reservoir storage

This repository contains two models for 1–30-day probabilistic forecasts of the
daily storage rate of agricultural reservoirs:

* **CA-PAPN** (climatology-anchored PAPN, version 2.0, folder `ca_papn/`) — the
  model of the manuscript *Learning bounded corrections to seasonal climatology:
  probabilistic forecasting of agricultural reservoir storage across 403
  reservoirs* (Gao and Yang, submitted to Environmental Modelling & Software).
  It starts exactly at the seasonal dressed-persistence benchmark and learns
  bounded corrections to its median and to its lower and upper interval widths.
  The folder also contains the benchmarks, the deep-learning baselines
  (Q-Transformer, TFT, DeepAR), all ablation and sensitivity experiments, and the
  statistical analysis used in the manuscript.
* **PAPN** (persistence-anchored probabilistic network, version 1.0, files in the
  repository root) — the earlier model, kept unchanged for reproducibility.

A trained CA-PAPN checkpoint is provided in `checkpoints/` (see below). The
reservoir data are **not** included.

## What is new in version 2.0

| Folder / file | Content |
|---|---|
| `ca_papn/models.py` | PAPN, CA-PAPN and its ablation variants, Q-Transformer, TFT, DeepAR |
| `ca_papn/nonlearned.py` | persistence and the four dressed-persistence benchmarks |
| `ca_papn/train_eval.py` | training (one sample = one forecast origin x all reservoirs), split-conformal calibration, evaluation |
| `ca_papn/run_all.py`, `run_all.sh` | runs every experiment of the manuscript (memory-aware GPU scheduler, resumable) |
| `ca_papn/analyze.py` | tables, paired tests (reservoir and block bootstrap, Diebold–Mariano, Wilcoxon) and figures |
| `checkpoints/ca_papn_F3_seed42.pt` | trained CA-PAPN (51,738 parameters), test period 2018–2020 |
| `examples/predict_ca_papn.py` | forecasting with the checkpoint from a CSV of storage rates |
| `results/` | summary tables of all experiments (aggregate scores only) |

### Quick start: forecast with the trained model

```bash
pip install -r ca_papn/requirements.txt
python examples/predict_ca_papn.py --self-test
python examples/predict_ca_papn.py --storage my_storage.csv --out forecast.csv
```

`my_storage.csv` has a `date` column (YYYY-MM-DD) and one column per reservoir with
the daily storage rate in [0, 1]; the last 60 rows end on the forecast origin. The
output lists the calibrated 5 %, 50 % and 95 % quantiles for lead times of 1–30 days.
A forecast for 403 reservoirs takes about 45 ms on one CPU thread.

### Reproducing the manuscript

```bash
cd ca_papn
DATA=/path/to/mawp_dataset.pkl CKPT=/path/to/papn_trained.pt bash run_all.sh   # all phases
python analyze.py --data /path/to/mawp_dataset.pkl --out-root outputs           # tables and figures
```

Phases: P0 benchmarks and a check of the version-1 checkpoint; P1 PAPN, PAPN +
calendar input and CA-PAPN (five seeds); P2 deep-learning baselines; P3 ablations;
P4 rolling-origin test periods 2012–2014 and 2015–2017; P5 sensitivity. The full set
(65 training runs) took about 20 h on one 32 GB GPU.

### About the checkpoint

`checkpoints/ca_papn_F3_seed42.pt` holds the network weights, the seasonal change
climatology used as anchor (12 months x 30 lead times x 3 quantiles, computed from
the training years 1991–2014 and pooled over all reservoirs) and the per-lead
conformal offsets. Re-running it on CPU reproduces the reported test CRPS
(0.02221) to five decimals; individual quantiles may differ slightly from the
GPU run because of floating-point (TF32) differences.

---

# Version 1.0: PAPN

## Method in brief (PAPN)

- **Persistence anchor.** The forecast is centered on the last observed storage
  value; the network learns a bounded residual on top of it, so the model
  degrades gracefully to persistence when no signal is present.
- **Horizon-adaptive uncertainty.** The residual bound and predictive spread
  scale with the forecast horizon, reflecting that near-term storage is
  strongly inertia-dominated while longer horizons are more uncertain.
- **Quantile output + conformal calibration.** The model is trained with a
  pinball (quantile) loss and calibrated post-hoc with split conformal
  prediction to achieve nominal interval coverage.

## Repository layout

```
models/
  papn.py            PAPN model (self-contained, depends only on torch)
  decomposition.py   trend/seasonal decomposition utilities
  patching.py        patch-embedding utilities
scripts/
  conformal.py       split conformal calibration (per-horizon)
  prob_metrics.py    CRPS, interval coverage/width, Winkler, RMSE
  quantile_loss.py   multi-quantile (pinball) loss
  metrics.py         point-forecast metrics
data/
  dataset.py         windowing / normalization / DataLoader construction
train_papn.py        training + evaluation entry point
```

## Installation

```bash
pip install -r requirements.txt
```

## Data

The experiments in the paper use daily storage-rate records for agricultural
reservoirs obtained from Korea's **Rural Agricultural Water Resource Information
System (RAWRIS)**. This dataset is **not redistributed here** and must be
obtained from the original provider. `data/dataset.py` documents the expected
input format (per-reservoir daily storage series plus static attributes); once
a compatible dataset object is supplied, training runs unchanged.

## Usage

```bash
# Train PAPN (expects a prepared dataset object; see data/dataset.py)
python train_papn.py --epochs 150 --seed 42
```

Evaluation reports CRPS, 90% prediction-interval coverage and mean width,
Winkler score, and point RMSE, both before and after conformal calibration.

## Citation

If you use this code, please cite the associated paper (details to be added
upon publication).

## License

Code is released under the MIT License (see `LICENSE`). The MIT License covers
the source code in this repository only; it does **not** grant any rights to the
underlying reservoir dataset, which remains subject to the terms of its original
provider.


## Citation

If you use this code, please cite the archived software (Zenodo concept DOI
https://doi.org/10.5281/zenodo.22169712, which always resolves to the latest version)
and the associated article once published. See `CITATION.cff`.
