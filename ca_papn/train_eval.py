"""
Train + evaluate one model on one fold with one seed (or evaluate a saved checkpoint).

Protocol = released train_papn.py:
  batch = 32 forecast origins x all reservoirs, AdamW(lr 1e-3, wd 1e-4),
  cosine LR over --epochs, grad-clip 1.0, early stopping on validation CRPS
  (patience 20), best weights restored, per-horizon split-conformal on validation.

Outputs  <out-root>/<fold>/<run-name>/seed<seed>/
  metrics.json     before/after conformal metrics, per-horizon, per-reservoir, config
  crps_test.npy    float16 (origins, reservoirs, horizons) CRPS after conformal
  q_test.npy       float16 calibrated quantiles (only with --save-quantiles)

Examples
  python train_eval.py --data DATA.pkl --model papn --seed 42 --fold F3
  python train_eval.py --data DATA.pkl --model papn --fold F3 --ckpt papn_trained.pt --run-name papn_paperckpt
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (H, QUANTILES, load_data, fold_bounds, segment_origins,  # noqa: E402
                    summary_metrics, per_horizon_conformal, save_run, run_done)
from models import build_model, n_params  # noqa: E402


def set_seed(seed, deterministic=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def gather(storage_t, starts_t, T_in):
    """storage_t (N, T) on device, starts_t (b,) long -> hist (b, N, T_in), fut (b, N, H)."""
    ih = starts_t[:, None] + torch.arange(T_in, device=storage_t.device)[None, :]
    iff = starts_t[:, None] + T_in + torch.arange(H, device=storage_t.device)[None, :]
    hist = storage_t[:, ih].permute(1, 0, 2)
    fut = storage_t[:, iff].permute(1, 0, 2)
    return hist, fut


def pinball(q, y):
    tot = 0.0
    for i, qq in enumerate(QUANTILES):
        d = y - q[..., i]
        tot = tot + torch.maximum(qq * d, (qq - 1.0) * d).mean()
    return tot / len(QUANTILES)


class Calendar:
    """month (1..12) and day-of-year of the last history day of each window."""

    def __init__(self, dates, T_in, device):
        self.T_in = T_in
        self.month = torch.as_tensor([int(x[5:7]) for x in dates], device=device)
        doy = np.array([np.datetime64(x) - np.datetime64(x[:4] + '-01-01') for x in dates],
                       dtype='timedelta64[D]').astype(int) + 1
        self.doy = torch.as_tensor(doy, device=device)

    def kw(self, model, st):
        if not getattr(model, 'needs_calendar', False):
            return {}
        t_last = st + self.T_in - 1
        return {'month': self.month[t_last], 'doy': self.doy[t_last]}


def loss_fn(model, hist, fut, cal_kw):
    if getattr(model, 'gaussian', False):
        mu, sig = model.dist(hist)
        y = fut.reshape(mu.shape)
        return (torch.log(sig) + 0.5 * ((y - mu) / sig) ** 2).mean()
    return pinball(model(hist, **cal_kw), fut)


@torch.no_grad()
def predict(model, storage_t, starts, T_in, cal, chunk=64):
    model.eval()
    qs, ys = [], []
    for i in range(0, len(starts), chunk):
        st = torch.as_tensor(starts[i:i + chunk], device=storage_t.device, dtype=torch.long)
        hist, fut = gather(storage_t, st, T_in)
        qs.append(model(hist, **cal.kw(model, st)).float().cpu().numpy())
        ys.append(fut.float().cpu().numpy())
    return np.concatenate(qs), np.concatenate(ys)


def quick_crps(q, y):
    tot = 0.0
    for i, qq in enumerate(QUANTILES):
        d = y - q[..., i]
        tot += np.maximum(qq * d, (qq - 1.0) * d).mean()
    return 2.0 * tot / len(QUANTILES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--run-name', default=None, help='output folder name (default = model)')
    ap.add_argument('--fold', default='F3', choices=['F1', 'F2', 'F3'])
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--batch-days', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--T-in', type=int, default=60)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--n-layers', type=int, default=4)
    ap.add_argument('--max-residual', type=float, default=1.0)
    ap.add_argument('--out-root', default='outputs')
    ap.add_argument('--ckpt', default=None, help='evaluate this state_dict instead of training')
    ap.add_argument('--save-quantiles', action='store_true')
    ap.add_argument('--save-model', action='store_true',
                    help='also save model.pt (weights + climatology table + conformal offsets) for release')
    ap.add_argument('--limit-batches', type=int, default=0, help='smoke test: batches per epoch')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()

    run_name = a.run_name or a.model
    out_dir = Path(a.out_root) / a.fold / run_name / f'seed{a.seed}'
    if run_done(out_dir) and not a.force:
        print(f'[skip] already done: {out_dir}')
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(a.seed)
    data = load_data(a.data)
    tr_end, va_end, te_end = fold_bounds(data, a.fold)
    storage_t = torch.as_tensor(data['storage_rate'], device=device)
    tr_starts = segment_origins(0, tr_end, a.T_in)
    va_starts = segment_origins(tr_end, va_end, a.T_in)
    te_starts = segment_origins(va_end, te_end, a.T_in)

    clim_table = None
    if a.model.startswith('papn_clim'):
        from nonlearned import change_quantiles
        months_tr = np.array([int(x[5:7]) for x in data['dates'][tr_starts + a.T_in - 1]])
        Qt = change_quantiles(data['storage_rate'], tr_starts, months_tr, 'hm', T_in=a.T_in)
        clim_table = np.transpose(Qt[:, :, :, 0], (2, 0, 1))          # (12, H, 3)
    cal = Calendar(data['dates'], a.T_in, device)
    model, cfg = build_model(a.model, T_in=a.T_in, H=H, hidden=a.hidden,
                             n_layers=a.n_layers, max_residual=a.max_residual,
                             clim_table=clim_table)
    model = model.to(device)
    k = n_params(model)
    print(f'[{a.fold}|{run_name}|seed{a.seed}] device={device} params={k:,} cfg={cfg} '
          f'origins train/val/test={len(tr_starts)}/{len(va_starts)}/{len(te_starts)}', flush=True)

    hist_log = []
    t0 = time.time()
    epochs_run = 0
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location=device))
        print(f'  evaluating checkpoint {a.ckpt}', flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        gen = torch.Generator().manual_seed(a.seed)
        best, best_state, bad = 1e9, None, 0
        for ep in range(a.epochs):
            model.train()
            perm = tr_starts[torch.randperm(len(tr_starts), generator=gen).numpy()]
            nb = 0
            for i in range(0, len(perm), a.batch_days):
                st = torch.as_tensor(perm[i:i + a.batch_days], device=device, dtype=torch.long)
                hist, fut = gather(storage_t, st, a.T_in)
                loss = loss_fn(model, hist, fut, cal.kw(model, st))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                nb += 1
                if a.limit_batches and nb >= a.limit_batches:
                    break
            sched.step()
            vq, vy = predict(model, storage_t, va_starts, a.T_in, cal)
            vc = float(quick_crps(vq, vy))
            hist_log.append(vc)
            epochs_run = ep + 1
            if vc < best:
                best, best_state, bad = vc, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            if ep == 0 or (ep + 1) % 10 == 0:
                print(f'  ep {ep + 1:3d} val_crps={vc:.5f} best={best:.5f} '
                      f'[{(time.time() - t0) / 60:.1f} min]', flush=True)
            if bad >= a.patience:
                print(f'  early stop at epoch {ep + 1}', flush=True)
                break
        model.load_state_dict(best_state)
    train_min = (time.time() - t0) / 60

    vq, vy = predict(model, storage_t, va_starts, a.T_in, cal)
    tq, ty = predict(model, storage_t, te_starts, a.T_in, cal)
    m_before, _ = summary_metrics(tq, ty)
    tq_cal, qhats = per_horizon_conformal(vy, vq, tq)
    m_after, crps_after = summary_metrics(tq_cal, ty)

    record = {
        'fold': a.fold, 'run_name': run_name, 'model': a.model, 'seed': a.seed,
        'n_params': k, 'model_cfg': cfg, 'args': vars(a),
        'epochs_run': epochs_run, 'train_minutes': round(train_min, 2),
        'val_crps_history': hist_log, 'conformal_qhat': qhats.tolist(),
        'test_origin_first_index': int(te_starts[0]),
        'metrics_before': m_before, 'metrics_after': m_after,
    }
    if a.save_model:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({'model': a.model, 'state_dict': model.state_dict(), 'T_in': a.T_in, 'H': H,
                    'hidden': a.hidden, 'n_layers': a.n_layers, 'max_residual': a.max_residual,
                    'clim_table': clim_table, 'conformal_qhat': qhats, 'fold': a.fold, 'seed': a.seed,
                    'test_metrics': m_after}, out_dir / 'model.pt')
    save_run(out_dir, record, crps_after, tq_cal if a.save_quantiles else None)
    print(f'  TEST after conformal: CRPS={m_after["crps"]:.5f} cov={m_after["pi_coverage_90"]:.3f} '
          f'width={m_after["pi_width_mean"]:.3f} RMSE={m_after["point_rmse"]:.4f} '
          f'(before: CRPS={m_before["crps"]:.5f} cov={m_before["pi_coverage_90"]:.3f}) '
          f'[{train_min:.1f} min] -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
