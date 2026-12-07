"""
Non-learned reference forecasts (CPU, minutes). Same windows, metric and conformal step
as the learned models, so every number is directly comparable.

  persistence  point forecast q05 = q50 = q95 = last observation (CRPS = MAE)
  dp_h         dressed persistence: last obs + empirical quantiles of the h-day change
               y(t+h) - y(t) in the training period, per horizon
  dp_hm        ... per horizon x calendar month of the forecast origin
  dp_hr        ... per horizon x reservoir
  dp_hmr       ... per horizon x month x reservoir (seasonal, site-specific climatology)

Dressed persistence answers: how much of PAPN's CRPS gain over persistence comes simply
from issuing *any* sensible distribution instead of a single value?
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (H, QUANTILES, load_data, fold_bounds, segment_origins,  # noqa: E402
                    build_windows, summary_metrics, per_horizon_conformal, save_run, run_done)

T_IN = 60
QS = np.array(QUANTILES)


def origin_info(data, starts):
    """last-history-day index and its calendar month (1..12) for each window start."""
    t_last = starts + T_IN - 1
    months = np.array([int(s[5:7]) for s in data['dates'][t_last]])
    return t_last, months


def change_quantiles(storage, tr_starts, months_tr, mode, T_in=T_IN):
    """Empirical quantiles of the h-day change, shape (H, 3, n_month_groups, n_res_groups)."""
    N = storage.shape[0]
    t_last = tr_starts + T_in - 1
    out_m = 12 if 'm' in mode else 1
    out_r = N if 'r' in mode else 1
    Q = np.zeros((H, 3, out_m, out_r), dtype=np.float32)
    for h in range(1, H + 1):
        dlt = storage[:, t_last + h] - storage[:, t_last]          # (N, n_origins)
        for mi in range(out_m):
            sel = np.ones(len(t_last), bool) if out_m == 1 else (months_tr == mi + 1)
            sub = dlt[:, sel]
            if out_r == 1:
                Q[h - 1, :, mi, 0] = np.quantile(sub.ravel(), QS)
            else:
                Q[h - 1, :, mi, :] = np.quantile(sub, QS, axis=1)
    return Q


def dp_forecast(storage, starts, months, Q, mode):
    n, N = len(starts), storage.shape[0]
    last = storage[:, starts + T_IN - 1].T                          # (n, N)
    q = np.empty((n, N, H, 3), dtype=np.float32)
    mi = (months - 1) if 'm' in mode else np.zeros(n, int)
    for h in range(H):
        for k in range(3):
            add = Q[h, k][mi]                                       # (n, out_r)
            q[:, :, h, k] = last + (add if add.shape[1] == N else add[:, :1])
    q = np.clip(q, 0.0, 1.0)
    return np.sort(q, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-root', default='outputs')
    ap.add_argument('--folds', default='F1,F2,F3')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    data = load_data(a.data)
    S = data['storage_rate']
    for fold in a.folds.split(','):
        tr_end, va_end, te_end = fold_bounds(data, fold)
        tr_s = segment_origins(0, tr_end, T_IN)
        va_s = segment_origins(tr_end, va_end, T_IN)
        te_s = segment_origins(va_end, te_end, T_IN)
        _, m_tr = origin_info(data, tr_s)
        _, m_va = origin_info(data, va_s)
        _, m_te = origin_info(data, te_s)
        _, vy = build_windows(S, va_s, T_IN)
        th, ty = build_windows(S, te_s, T_IN)
        save_q = (fold == 'F3')

        for name in ['persistence', 'dp_h', 'dp_hm', 'dp_hr', 'dp_hmr']:
            out = Path(a.out_root) / fold / name / 'seed0'
            if run_done(out) and not a.force:
                print(f'[skip] {out}'); continue
            if name == 'persistence':
                tq = np.repeat(th[:, :, -1:, None], H, axis=2).repeat(3, axis=3)
                m_before, crps = summary_metrics(tq, ty)
                m_after, rec_q = m_before, tq                       # a point forecast is not calibrated
                qh = None
            else:
                mode = name[3:]
                Q = change_quantiles(S, tr_s, m_tr, mode)
                vq = dp_forecast(S, va_s, m_va, Q, mode)
                tq = dp_forecast(S, te_s, m_te, Q, mode)
                m_before, _ = summary_metrics(tq, ty)
                rec_q, qh = per_horizon_conformal(vy, vq, tq)
                m_after, crps = summary_metrics(rec_q, ty)
                qh = qh.tolist()
            record = {'fold': fold, 'run_name': name, 'model': name, 'seed': 0, 'n_params': 0,
                      'test_origin_first_index': int(te_s[0]), 'conformal_qhat': qh,
                      'metrics_before': m_before, 'metrics_after': m_after}
            save_run(out, record, crps, rec_q if save_q else None)
            print(f'{fold} {name:12s} CRPS={m_after["crps"]:.5f} cov={m_after["pi_coverage_90"]:.3f} '
                  f'width={m_after["pi_width_mean"]:.3f} RMSE={m_after["point_rmse"]:.4f} '
                  f'(before conformal CRPS={m_before["crps"]:.5f} cov={m_before["pi_coverage_90"]:.3f})',
                  flush=True)


if __name__ == '__main__':
    main()
