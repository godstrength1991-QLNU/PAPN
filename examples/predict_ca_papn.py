"""Forecast with the released CA-PAPN checkpoint.

Input : a CSV file with a 'date' column (YYYY-MM-DD) followed by one column per
        reservoir holding the daily storage rate in [0, 1]. At least the last
        60 days before the forecast origin must be present, without gaps.
Output: a CSV with one row per reservoir and lead time (1-30 days) holding the
        calibrated 5 %, 50 % and 95 % quantiles (90 % prediction interval).

Example:
    python examples/predict_ca_papn.py --storage my_storage.csv --out forecast.csv
    python examples/predict_ca_papn.py --self-test     # runs on synthetic input
"""
import argparse
import csv
import os
import sys
from datetime import date

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ca_papn'))
from models import build_model  # noqa: E402

CKPT = os.path.join(HERE, '..', 'checkpoints', 'ca_papn_F3_seed42.pt')


def load(ckpt=CKPT):
    d = torch.load(ckpt, map_location='cpu', weights_only=False)
    model, _ = build_model(d['model'], T_in=d['T_in'], H=d['H'], hidden=d['hidden'],
                           n_layers=d['n_layers'], max_residual=d['max_residual'],
                           clim_table=d['clim_table'])
    model.load_state_dict(d['state_dict'])
    model.eval()
    return model, d


@torch.no_grad()
def forecast(model, d, history, origin):
    """history: array (n_reservoirs, 60), last column = storage on the origin day.
    origin: datetime.date of the last observed day. Returns (n_reservoirs, 30, 3)."""
    x = torch.as_tensor(np.asarray(history, dtype=np.float32))[None]          # (1, N, 60)
    month = torch.tensor([origin.month])
    doy = torch.tensor([origin.timetuple().tm_yday])
    q = model(x, month=month, doy=doy)[0].numpy()                              # (N, 30, 3)
    qhat = np.asarray(d['conformal_qhat'], dtype=np.float32)
    q[..., 0] -= qhat
    q[..., 2] += qhat
    return np.clip(q, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--storage', help='CSV: date, reservoir_1, reservoir_2, ...')
    ap.add_argument('--out', default='forecast.csv')
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    model, d = load()
    if a.self_test:
        rng = np.random.default_rng(0)
        hist = np.clip(0.7 + np.cumsum(rng.normal(0, 0.005, (5, 60)), 1), 0, 1)
        q = forecast(model, d, hist, date(2019, 10, 24))
        print('self-test OK, output shape', q.shape, '| first reservoir, lead 30:', np.round(q[0, -1], 3))
        return
    with open(a.storage, newline='') as f:
        rows = list(csv.reader(f))
    names, body = rows[0][1:], rows[1:]
    hist = np.array([[float(v) for v in r[1:]] for r in body[-d['T_in']:]], dtype=np.float32).T
    origin = date.fromisoformat(body[-1][0])
    q = forecast(model, d, hist, origin)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['reservoir', 'origin', 'lead_days', 'q05', 'q50', 'q95'])
        for i, n in enumerate(names):
            for h in range(q.shape[1]):
                w.writerow([n, origin.isoformat(), h + 1] + [f'{v:.4f}' for v in q[i, h]])
    print(f'wrote {a.out}: {len(names)} reservoirs x {q.shape[1]} lead times')


if __name__ == '__main__':
    main()
