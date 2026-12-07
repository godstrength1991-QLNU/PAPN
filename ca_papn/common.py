"""
Shared utilities for the B1 (PAPN) supplementary experiments.

Everything here reproduces the protocol of the released repository
(train_papn.py / data/dataset.py / scripts/conformal.py / scripts/prob_metrics.py):
  * input window T_in = 60 days, horizon H = 30 days, quantiles (0.05, 0.5, 0.95)
  * every sample = one forecast origin x all 403 reservoirs
  * windows slide with stride 1 inside each split segment
  * CRPS = 2 x mean pinball loss over the three quantiles  (same as the paper)
  * split-conformal calibration per horizon on the validation segment

Folds (chronological, expanding window):
  F3 (main, = paper):  train 1991-2014 | val 2015-2017 | test 2018-2020
  F2:                  train 1991-2011 | val 2012-2014 | test 2015-2017
  F1:                  train 1991-2008 | val 2009-2011 | test 2012-2014
"""
import json
import pickle
from pathlib import Path

import numpy as np

T_IN_DEFAULT = 60
H = 30
QUANTILES = (0.05, 0.5, 0.95)

FOLDS = {
    'F1': ('2009-01-01', '2012-01-01', '2015-01-01'),
    'F2': ('2012-01-01', '2015-01-01', '2018-01-01'),
    'F3': ('2015-01-01', '2018-01-01', None),   # None = end of record
}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_data(path):
    with open(path, 'rb') as f:
        d = pickle.load(f)
    d['storage_rate'] = np.asarray(d['storage_rate'], dtype=np.float32)
    d['dates'] = np.asarray(d['dates']).astype(str)
    return d


def fold_bounds(data, fold):
    """Return (train_end, val_end, test_end) as day indices."""
    dates = data['dates']
    v0, t0, t1 = FOLDS[fold]

    def idx(s):
        hit = np.where(dates == s)[0]
        if len(hit) == 0:
            raise ValueError(f'date {s} not in record')
        return int(hit[0])

    train_end = idx(v0)
    val_end = idx(t0)
    test_end = len(dates) if t1 is None else idx(t1)
    return train_end, val_end, test_end


def segment_origins(seg_start, seg_end, T_in, horizon=H):
    """Window start indices inside [seg_start, seg_end) exactly as dataset.py:
    starts = range(0, T_seg - T_in - H + 1) shifted by seg_start."""
    T_seg = seg_end - seg_start
    return np.arange(0, T_seg - T_in - horizon + 1) + seg_start


def build_windows(storage, starts, T_in, horizon=H):
    """storage (N, T) -> hist (n, N, T_in), fut (n, N, H) for the given window starts."""
    idx_h = starts[:, None] + np.arange(T_in)[None, :]
    idx_f = starts[:, None] + T_in + np.arange(horizon)[None, :]
    hist = storage[:, idx_h].transpose(1, 0, 2)
    fut = storage[:, idx_f].transpose(1, 0, 2)
    return hist, fut


# ----------------------------------------------------------------------------
# metrics (identical definitions to scripts/prob_metrics.py)
# ----------------------------------------------------------------------------
def crps_elementwise(q, y):
    """q (..., 3), y (...) -> CRPS per element = 2 * mean_q pinball."""
    tot = np.zeros(y.shape, dtype=np.float64)
    for i, qq in enumerate(QUANTILES):
        diff = y - q[..., i]
        tot += np.maximum(qq * diff, (qq - 1.0) * diff)
    return (2.0 * tot / len(QUANTILES)).astype(np.float32)


def summary_metrics(q, y, alpha=0.10):
    """q (n, N, H, 3), y (n, N, H). Global + per-horizon + per-reservoir summaries."""
    crps = crps_elementwise(q, y)
    lo, md, hi = q[..., 0], q[..., 1], q[..., 2]
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    below = np.maximum(0.0, lo - y)
    above = np.maximum(0.0, y - hi)
    winkler = width + (2.0 / alpha) * (below + above)
    out = {
        'crps': float(crps.mean()),
        'pi_coverage_90': float(inside.mean()),
        'pi_width_mean': float(width.mean()),
        'winkler_90': float(winkler.mean()),
        'point_rmse': float(np.sqrt(((md - y) ** 2).mean())),
        'point_mae': float(np.abs(md - y).mean()),
        'per_horizon': {
            'crps': crps.mean(axis=(0, 1)).tolist(),
            'coverage': inside.mean(axis=(0, 1)).tolist(),
            'width': width.mean(axis=(0, 1)).tolist(),
            'rmse': np.sqrt(((md - y) ** 2).mean(axis=(0, 1))).tolist(),
            'mae': np.abs(md - y).mean(axis=(0, 1)).tolist(),
            # reliability: observed exceedance rates (nominal 0.05 / 0.50 / 0.05)
            'rate_below_q05': (y < lo).mean(axis=(0, 1)).tolist(),
            'rate_below_q50': (y < md).mean(axis=(0, 1)).tolist(),
            'rate_above_q95': (y > hi).mean(axis=(0, 1)).tolist(),
        },
        'per_reservoir_crps': crps.mean(axis=(0, 2)).tolist(),
    }
    return out, crps


# ----------------------------------------------------------------------------
# conformal (identical to scripts/conformal.py::per_horizon_conformal)
# ----------------------------------------------------------------------------
def _conformal_qhat(y, lo, hi, alpha=0.10):
    scores = np.maximum(lo - y, y - hi).ravel()
    n = len(scores)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method='higher'))


def per_horizon_conformal(y_cal, q_cal, q_test, alpha=0.10):
    """y_cal (..., H), q_cal (..., H, 3), q_test (..., H, 3)."""
    q_out = np.array(q_test, dtype=np.float32, copy=True)
    hdim = y_cal.shape[-1]
    qhats = np.zeros(hdim)
    for h in range(hdim):
        qh = _conformal_qhat(y_cal[..., h], q_cal[..., h, 0], q_cal[..., h, 2], alpha)
        qhats[h] = qh
        q_out[..., h, 0] -= qh
        q_out[..., h, 2] += qh
    return np.clip(q_out, 0.0, 1.0), qhats


# ----------------------------------------------------------------------------
# saving
# ----------------------------------------------------------------------------
def save_run(out_dir, record, crps_test, q_test=None, y_test=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / 'crps_test.npy', crps_test.astype(np.float16))
    if q_test is not None:
        np.save(out_dir / 'q_test.npy', q_test.astype(np.float16))
    # metrics.json is written last: its presence marks the run as complete
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(record, f, indent=1)


def run_done(out_dir):
    return (Path(out_dir) / 'metrics.json').exists()
