"""
Turn finished runs into tables, significance tests, stratified skill, figures and REPORT.md.
Safe to run at any time: models or phases that have not finished are skipped.

  python analyze.py --data /workspace/data/mawp_dataset.pkl --out-root outputs

Writes <out-root>/_summary/:
  T1_main_F3.csv            every model on the main fold (mean +- SD over seeds, after conformal)
  T2_significance.csv       paired tests vs PAPN and vs dressed persistence (dp_hm)
  T3_rolling_origin.csv     F1 / F2 / F3 results
  T4_sensitivity.csv        P5 runs
  T5_strata_F3.csv          CRPS and skill by month, season, horizon, regime, level, size, terrain
  T6_reliability_F3.csv     observed exceedance of q05 / q50 / q95 by horizon
  fig_*.png, REPORT.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_data, fold_bounds, segment_origins  # noqa: E402

T_IN = 60
REF_MAIN = 'papn_clim'     # main model of the revised paper
REF_OLD = 'papn'           # original PAPN
REF_CLIM = 'dp_hm'
NAMES = {
    'persistence': 'Persistence (point)', 'dp_h': 'Dressed persistence (horizon)',
    'dp_hm': 'Dressed persistence (horizon x month)', 'dp_hr': 'Dressed persistence (horizon x reservoir)',
    'dp_hmr': 'Dressed persistence (horizon x month x reservoir)',
    'papn_paperckpt': 'PAPN (paper checkpoint)', 'papn': 'PAPN', 'papn_season': 'PAPN + season',
    'papn_clim': 'PAPN climatology-anchored', 'papn_noanchor': 'PAPN w/o anchor',
    'papn_nobound': 'PAPN w/o residual bound', 'papn_noinit': 'PAPN w/o zero-init',
    'papn_fixsigma': 'PAPN fixed sigma', 'anchored_linear': 'Anchored linear',
    'papn_clim_noseason': 'clim-PAPN w/o calendar input', 'papn_clim_nobound': 'clim-PAPN w/o residual bound',
    'papn_clim_noinit': 'clim-PAPN w/o zero-init', 'papn_clim_fixwidth': 'clim-PAPN fixed widths',
    'papn_clim_linear': 'clim-PAPN linear encoder',
    'qt_full': 'Q-Transformer (paper size)', 'qt_matched': 'Q-Transformer (PAPN size)',
    'tft_full': 'TFT (paper size)', 'tft_matched': 'TFT (PAPN size)',
    'deepar_full': 'DeepAR (paper size)', 'deepar_matched': 'DeepAR (PAPN size)',
}
# fixed entity -> colour (validated categorical palette, fixed order)
COLORS = {'persistence': '#257de0', 'dp_hm': '#f47230', 'papn': '#00b894', 'papn_clim': '#f2a600'}
INK, INK2, GRID = '#191919', '#666666', '#e7e7e7'


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def scan(root):
    rows = []
    for mf in Path(root).glob('F*/*/seed*/metrics.json'):
        r = json.load(open(mf))
        r['_dir'] = str(mf.parent)
        rows.append(r)
    return rows


def group(rows):
    g = {}
    for r in rows:
        g.setdefault((r['fold'], r['run_name']), []).append(r)
    return g


def load_crps(root, fold, run):
    files = sorted(Path(root).glob(f'{fold}/{run}/seed*/crps_test.npy'))
    if not files:
        return None
    acc = None
    for f in files:
        x = np.load(f).astype(np.float32)
        acc = x if acc is None else acc + x
    return acc / len(files)


def msd(vals, fmt='{:.5f}'):
    v = np.array(vals, float)
    if len(v) == 1:
        return fmt.format(v[0])
    return (fmt + ' ± ' + fmt).format(v.mean(), v.std(ddof=1))


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def newey_west_var(d, lag):
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


def align(A, B):
    """Runs with a different input window (T_in) have a different number of test origins.
    The LAST origin forecasts the same dates for every T_in, so keep the common tail."""
    m = min(len(A), len(B))
    return A[-m:], B[-m:]


def compare(A, B, rng, n_boot=2000, block=30):
    """A, B: elementwise CRPS (origins, reservoirs, horizons). Negative diff = A better."""
    from scipy.stats import norm, wilcoxon
    A, B = align(A, B)
    ra, rb = A.mean(axis=(0, 2)), B.mean(axis=(0, 2))          # per reservoir
    da, db = A.mean(axis=(1, 2)), B.mean(axis=(1, 2))          # per origin (network mean)
    diff = float(A.mean() - B.mean())
    skill = 1 - A.mean() / B.mean()
    N = len(ra)
    idx = rng.integers(0, N, size=(n_boot, N))
    bd = (ra[idx] - rb[idx]).mean(axis=1)
    bs = 1 - ra[idx].mean(axis=1) / rb[idx].mean(axis=1)
    d = da - db
    n = len(d)
    dm = d.mean() / np.sqrt(newey_west_var(d, 29) / n)
    p_dm = 2 * (1 - norm.cdf(abs(dm)))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    blk = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    bm = d[blk].mean(axis=1)
    try:
        p_w = float(wilcoxon(ra, rb).pvalue)
    except ValueError:
        p_w = float('nan')
    return {
        'mean_diff': diff, 'skill_pct': 100 * skill,
        'diff_ci_res': (float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))),
        'skill_ci_res': (100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))),
        'diff_ci_time': (float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))),
        'dm_stat': float(dm), 'dm_p': float(p_dm), 'wilcoxon_p': p_w,
        'n_res_better': int((ra < rb).sum()), 'n_res': N,
    }


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def write_csv(path, header, rows):
    import csv
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fmt_p(p):
    if p != p:
        return 'n/a'
    return '<1e-16' if p < 1e-16 else f'{p:.3g}'


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#c2c2c2')
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out-root', default='outputs')
    a = ap.parse_args()
    root = Path(a.out_root)
    out = root / '_summary'
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = scan(root)
    g = group(rows)
    report = ['# B1 supplementary experiments — summary', '']

    # ---------------- T1 main table (F3) ----------------
    order = ['persistence', 'dp_h', 'dp_hm', 'dp_hr', 'dp_hmr', 'papn_paperckpt', 'papn', 'papn_season',
             'papn_clim', 'papn_clim_noseason', 'papn_clim_nobound', 'papn_clim_noinit', 'papn_clim_fixwidth',
             'papn_clim_linear', 'anchored_linear', 'papn_noanchor', 'papn_nobound', 'papn_noinit', 'papn_fixsigma',
             'qt_full', 'qt_matched', 'tft_full', 'tft_matched', 'deepar_full', 'deepar_matched']
    ref_p = g.get(('F3', 'persistence'))
    ref_c = g.get(('F3', REF_CLIM))
    hdr = ['model', 'n_seeds', 'params', 'CRPS', 'coverage90', 'width', 'Winkler', 'RMSE_q50',
           'skill_vs_persistence_%', 'skill_vs_dp_hm_%', 'CRPS_before_conformal', 'cov_before_conformal']
    T1 = []
    for run in order + sorted({k[1] for k in g if k[0] == 'F3' and k[1] not in order}):
        rs = g.get(('F3', run))
        if not rs:
            continue
        ma = [r['metrics_after'] for r in rs]
        mb = [r['metrics_before'] for r in rs]
        c = np.mean([m['crps'] for m in ma])
        sp = 100 * (1 - c / ref_p[0]['metrics_after']['crps']) if ref_p else float('nan')
        sc = 100 * (1 - c / ref_c[0]['metrics_after']['crps']) if ref_c else float('nan')
        T1.append([NAMES.get(run, run), len(rs), rs[0].get('n_params', 0),
                   msd([m['crps'] for m in ma]), msd([m['pi_coverage_90'] for m in ma], '{:.3f}'),
                   msd([m['pi_width_mean'] for m in ma], '{:.3f}'), msd([m['winkler_90'] for m in ma], '{:.4f}'),
                   msd([m['point_rmse'] for m in ma], '{:.4f}'), f'{sp:+.1f}', f'{sc:+.1f}',
                   msd([m['crps'] for m in mb]), msd([m['pi_coverage_90'] for m in mb], '{:.3f}')])
    write_csv(out / 'T1_main_F3.csv', hdr, T1)
    report += ['## T1 Main fold (test 2018–2020), after conformal calibration', '', md_table(hdr, T1), '']

    # sanity line
    if ('F3', 'papn_paperckpt') in g:
        m = g[('F3', 'papn_paperckpt')][0]['metrics_after']
        ok = abs(m['crps'] - 0.02437) < 2e-4
        report += [f"Sanity check (paper checkpoint): CRPS={m['crps']:.5f}, coverage={m['pi_coverage_90']:.3f} "
                   f"-> {'reproduces the paper' if ok else 'DOES NOT match the paper (0.02437) - check data/code'}", '']

    # ---------------- T2 significance ----------------
    crps_cache = {}

    def C(fold, run):
        if (fold, run) not in crps_cache:
            crps_cache[(fold, run)] = load_crps(root, fold, run)
        return crps_cache[(fold, run)]

    hdr2 = ['fold', 'model', 'reference', 'mean_diff(model-ref)', 'diff_95CI_reservoir_boot',
            'diff_95CI_block_boot', 'skill_%', 'skill_95CI', 'DM_stat', 'DM_p', 'Wilcoxon_p', 'reservoirs_better']
    T2 = []
    for fold in ['F3', 'F2', 'F1']:
        runs = sorted({k[1] for k in g if k[0] == fold})
        for ref in [REF_MAIN, REF_CLIM, REF_OLD, 'persistence']:
            B = C(fold, ref)
            if B is None:
                continue
            for run in runs:
                if run == ref or run == 'papn_paperckpt':
                    continue
                learned = not (run == 'persistence' or run.startswith('dp_'))
                if ref == 'persistence' and run not in ('papn', 'papn_clim', 'papn_season', REF_CLIM):
                    continue
                if ref == REF_CLIM and not learned:
                    continue
                if ref == REF_OLD and run not in ('papn_clim', 'papn_season'):
                    continue
                A = C(fold, run)
                if A is None:
                    continue
                s = compare(A, B, rng)
                T2.append([fold, NAMES.get(run, run), NAMES.get(ref, ref), f"{s['mean_diff']:+.5f}",
                           '[{:+.5f}, {:+.5f}]'.format(*s['diff_ci_res']),
                           '[{:+.5f}, {:+.5f}]'.format(*s['diff_ci_time']),
                           f"{s['skill_pct']:+.1f}", '[{:+.1f}, {:+.1f}]'.format(*s['skill_ci_res']),
                           f"{s['dm_stat']:+.2f}", fmt_p(s['dm_p']), fmt_p(s['wilcoxon_p']),
                           f"{s['n_res_better']}/{s['n_res']}"])
    write_csv(out / 'T2_significance.csv', hdr2, T2)
    report += ['## T2 Paired comparisons (negative diff / positive skill = model better)', '',
               'Reservoir bootstrap resamples reservoirs (2000x); block bootstrap resamples 30-day blocks of '
               'forecast origins; DM = Diebold–Mariano on daily network-mean CRPS, Newey–West lag 29.', '',
               md_table(hdr2, [r for r in T2 if r[0] == 'F3']), '']

    # ---------------- T3 rolling origin ----------------
    hdr3 = ['model', 'F1 (test 2012-14)', 'F2 (test 2015-17)', 'F3 (test 2018-20)', 'skill vs dp_hm F1/F2/F3 (%)']
    T3 = []
    for run in ['persistence', 'dp_hm', 'dp_hmr', 'papn', 'papn_season', 'papn_clim', 'qt_full', 'tft_full',
                'deepar_full']:
        cells, sk = [], []
        for fold in ['F1', 'F2', 'F3']:
            rs = g.get((fold, run))
            rc = g.get((fold, REF_CLIM))
            if rs:
                v = [r['metrics_after']['crps'] for r in rs]
                cells.append(msd(v))
                sk.append(f"{100 * (1 - np.mean(v) / rc[0]['metrics_after']['crps']):+.1f}" if rc else '-')
            else:
                cells.append('-'); sk.append('-')
        if any(c != '-' for c in cells):
            T3.append([NAMES.get(run, run)] + cells + ['/'.join(sk)])
    write_csv(out / 'T3_rolling_origin.csv', hdr3, T3)
    report += ['## T3 Rolling-origin evaluation (CRPS)', '', md_table(hdr3, T3), '']

    # ---------------- T4 sensitivity ----------------
    hdr4 = ['run', 'n_seeds', 'params', 'CRPS', 'coverage90', 'width', 'RMSE_q50', 'CRPS_common_period']
    T4 = []
    sens_runs = [k[1] for k in g if k[0] == 'F3' and ('__' in k[1] or k[1] == REF_MAIN)]
    lens = [len(C('F3', r)) for r in sens_runs if C('F3', r) is not None]
    n_common = min(lens) if lens else 0
    for (fold, run), rs in sorted(g.items(), key=lambda kv: (kv[0][1] != REF_MAIN, kv[0])):
        if fold == 'F3' and ('__' in run or (run == REF_MAIN and any('__' in k[1] for k in g))):
            ma = [r['metrics_after'] for r in rs]
            T4.append([run + (' (default: r0=1.0, T_in=60, L=4, hidden=64)' if run == REF_MAIN else ''), len(rs), rs[0]['n_params'], msd([m['crps'] for m in ma]),
                       msd([m['pi_coverage_90'] for m in ma], '{:.3f}'), msd([m['pi_width_mean'] for m in ma], '{:.3f}'),
                       msd([m['point_rmse'] for m in ma], '{:.4f}'),
                       f"{C('F3', run)[-n_common:].mean():.5f}" if C('F3', run) is not None else '-'])
    write_csv(out / 'T4_sensitivity.csv', hdr4, T4)
    if T4:
        report += ['## T4 Sensitivity (F3)', '',
                   f'CRPS_common_period: all runs scored on the same {n_common} forecast origins '
                   '(input windows of 30/60/90 days give slightly different test origins).', '',
                   md_table(hdr4, T4), '']

    # ---------------- T5 strata (F3) ----------------
    data = load_data(a.data)
    S = data['storage_rate']
    _, va_end, te_end = fold_bounds(data, 'F3')
    st = segment_origins(va_end, te_end, T_IN)
    tl = st + T_IN - 1
    month = np.array([int(x[5:7]) for x in data['dates'][tl]])
    level = S[:, tl].T                                   # (n, N)
    trend7 = (S[:, tl] - S[:, tl - 7]).T
    realized = np.abs(S[:, tl + 30] - S[:, tl]).T
    cap = np.asarray(data['capacity'])
    cap_t = np.digitize(cap, np.quantile(cap, [1 / 3, 2 / 3]))
    terrain = np.asarray(data['terrain_group']).astype(str)
    n, N = level.shape

    models_s = [m for m in ['persistence', 'dp_hm', 'papn', 'papn_season', 'papn_clim', 'qt_full']
                if C('F3', m) is not None]
    hdr5 = ['stratum', 'level', 'share_of_cases_%'] + [f'CRPS_{m}' for m in models_s] + \
           [f'skill_{m}_vs_dp_hm_% [95CI]' for m in models_s if m not in ('dp_hm', 'persistence')]
    T5 = []
    hz_groups = {'h 1-7': slice(0, 7), 'h 8-14': slice(7, 14), 'h 15-30': slice(14, 30)}
    on = {m: C('F3', m).mean(axis=2) for m in models_s}   # (n, N), horizon-averaged
    masks = []
    for mo in range(1, 13):
        masks.append(('origin month', str(mo), np.repeat((month == mo)[:, None], N, 1)))
    irr = np.isin(month, [4, 5, 6, 7, 8, 9])
    masks.append(('season', 'Apr-Sep (irrigation/monsoon)', np.repeat(irr[:, None], N, 1)))
    masks.append(('season', 'Oct-Mar', np.repeat(~irr[:, None], N, 1)))
    masks.append(('7-day trend at origin', 'falling (< -0.02)', trend7 < -0.02))
    masks.append(('7-day trend at origin', 'stable', np.abs(trend7) <= 0.02))
    masks.append(('7-day trend at origin', 'rising (> +0.02)', trend7 > 0.02))
    masks.append(('storage at origin', '< 0.4', level < 0.4))
    masks.append(('storage at origin', '0.4-0.8', (level >= 0.4) & (level <= 0.8)))
    masks.append(('storage at origin', '> 0.8', level > 0.8))
    masks.append(('realized 30-day change (diagnostic)', '< 0.05', realized < 0.05))
    masks.append(('realized 30-day change (diagnostic)', '0.05-0.2', (realized >= 0.05) & (realized <= 0.2)))
    masks.append(('realized 30-day change (diagnostic)', '> 0.2', realized > 0.2))
    for k, lab in enumerate(['small', 'medium', 'large']):
        masks.append(('capacity tercile', lab, np.repeat((cap_t == k)[None, :], n, 0)))
    for tg in sorted(set(terrain)):
        masks.append(('terrain proxy', tg, np.repeat((terrain == tg)[None, :], n, 0)))

    def strat_row(name, lev, mask, arrays):
        share = 100 * mask.mean()
        vals = {m: float(arrays[m][mask].mean()) for m in models_s}
        row = [name, lev, f'{share:.1f}'] + [f'{vals[m]:.5f}' for m in models_s]
        if 'dp_hm' in arrays:
            ref = arrays['dp_hm']
            cnt = mask.sum(axis=0)
            keep = cnt > 0
            rsum = (ref * mask).sum(axis=0)[keep]
            for m in models_s:
                if m in ('dp_hm', 'persistence'):
                    continue
                asum = (arrays[m] * mask).sum(axis=0)[keep]
                idx = rng.integers(0, keep.sum(), size=(1000, keep.sum()))
                bs = 100 * (1 - asum[idx].sum(1) / rsum[idx].sum(1))
                row.append(f"{100 * (1 - vals[m] / vals['dp_hm']):+.1f} "
                           f"[{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]")
        return row

    for name, lev, mask in masks:
        if mask.any():
            T5.append(strat_row(name, lev, mask, on))
    for lev, sl in hz_groups.items():
        arr = {m: C('F3', m)[:, :, sl].mean(axis=2) for m in models_s}
        T5.append(strat_row('lead time', lev, np.ones((n, N), bool), arr))
    write_csv(out / 'T5_strata_F3.csv', hdr5, T5)
    report += ['## T5 Where does each model win? (F3, horizon-averaged CRPS; skill vs dp_hm with '
               'reservoir-bootstrap 95% CI)', '', md_table(hdr5, T5), '']

    # ---------------- T6 reliability ----------------
    hdr6 = ['model', 'horizon', 'below_q05 (nominal 0.05)', 'below_q50 (nominal 0.50)', 'above_q95 (nominal 0.05)']
    T6 = []
    for m in models_s:
        rs = g[('F3', m)]
        ph = [r['metrics_after']['per_horizon'] for r in rs]
        for h in [0, 4, 9, 14, 19, 29]:
            T6.append([NAMES.get(m, m), h + 1] + [f"{np.mean([p[k][h] for p in ph]):.3f}"
                                                  for k in ('rate_below_q05', 'rate_below_q50', 'rate_above_q95')])
    write_csv(out / 'T6_reliability_F3.csv', hdr6, T6)
    report += ['## T6 Reliability (F3, after conformal)', '', md_table(hdr6, T6), '']

    # ---------------- figures ----------------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2})
        figm = [m for m in ['persistence', 'dp_hm', 'papn', 'papn_clim'] if ('F3', m) in g]

        # 1 CRPS by horizon
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        hh = np.arange(1, 31)
        ends = []
        for m in figm:
            y = np.mean([r['metrics_after']['per_horizon']['crps'] for r in g[('F3', m)]], axis=0)
            ax.plot(hh, y, color=COLORS[m], lw=2, label=NAMES[m])
            ends.append([y[-1], m])
        # direct end labels, pushed apart so they never overlap
        ends.sort()
        gap = 0.045 * (max(e[0] for e in ends) - 0 + 1e-9)
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for yv, m in ends:
            ax.text(30.6, yv, NAMES[m].split(' (')[0], color=INK, fontsize=8, va='center')
        style(ax); ax.set_xlabel('Lead time (days)'); ax.set_ylabel('CRPS (lower is better)')
        ax.set_xlim(1, 30); ax.legend(frameon=False, fontsize=8, loc='upper left')
        fig.tight_layout(); fig.savefig(out / 'fig_crps_by_horizon.png', dpi=200); plt.close(fig)

        # 2 skill vs dp_hm by origin month
        if 'dp_hm' in on:
            fig, ax = plt.subplots(figsize=(6.4, 3.8))
            for m in [x for x in ('papn', 'papn_clim') if x in on]:
                sk = [100 * (1 - on[m][month == mo].mean() / on['dp_hm'][month == mo].mean()) for mo in range(1, 13)]
                ax.plot(range(1, 13), sk, color=COLORS[m], lw=2, marker='o', ms=5, label=NAMES[m])
            ax.axhline(0, color='#c2c2c2', lw=1)
            style(ax); ax.set_xticks(range(1, 13)); ax.set_xlabel('Month of forecast origin')
            ax.set_ylabel('CRPS skill vs dressed persistence (%)')
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout(); fig.savefig(out / 'fig_skill_by_month.png', dpi=200); plt.close(fig)

        # 3 reliability small multiples
        rel = [m for m in ('papn', 'papn_clim') if ('F3', m) in g]
        if rel:
            fig, axs = plt.subplots(1, len(rel), figsize=(3.4 * len(rel), 3.4), sharey=True, squeeze=False)
            for ax, m in zip(axs[0], rel):
                ph = [r['metrics_after']['per_horizon'] for r in g[('F3', m)]]
                lo = np.mean([p['rate_below_q05'] for p in ph], axis=0)
                hi = np.mean([p['rate_above_q95'] for p in ph], axis=0)
                ax.plot(hh, lo, color=COLORS[m], lw=2)
                ax.plot(hh, hi, color=COLORS[m], lw=2, ls='--')
                ax.text(30.5, lo[-1], 'below q05', fontsize=8, va='center')
                ax.text(30.5, hi[-1], 'above q95', fontsize=8, va='center')
                ax.axhline(0.05, color='#c2c2c2', lw=1)
                style(ax); ax.set_title(NAMES[m], fontsize=9, color=INK); ax.set_xlabel('Lead time (days)')
            axs[0][0].set_ylabel('Observed exceedance rate (nominal 0.05)')
            fig.tight_layout(); fig.savefig(out / 'fig_reliability.png', dpi=200); plt.close(fig)

        # 4 delta vs PAPN with CI
        f3 = [r for r in T2 if r[0] == 'F3' and r[2] == NAMES[REF_MAIN]]
        if f3:
            lab = [r[1] for r in f3]
            dv = [float(r[3]) for r in f3]
            ci = [tuple(float(x) for x in r[4].strip('[]').split(',')) for r in f3]
            o = np.argsort(dv)
            fig, ax = plt.subplots(figsize=(7.2, 0.35 * len(o) + 1.4))
            for i, k in enumerate(o):
                ax.plot(ci[k], [i, i], color='#257de0', lw=2)
                ax.plot(dv[k], i, 'o', color='#257de0', ms=6)
            ax.axvline(0, color='#c2c2c2', lw=1)
            ax.set_yticks(range(len(o))); ax.set_yticklabels([lab[k] for k in o], fontsize=8)
            style(ax); ax.grid(axis='x', color=GRID, linewidth=0.6); ax.grid(axis='y', visible=False)
            ax.set_xlabel('CRPS difference vs climatology-anchored PAPN with 95% CI\n'
                          '(left of 0 = better than the main model)')
            fig.tight_layout(); fig.savefig(out / 'fig_delta_vs_main.png', dpi=200, bbox_inches='tight')
            plt.close(fig)
    except ImportError:
        report += ['(matplotlib not installed: figures skipped)']

    (out / 'REPORT.md').write_text('\n'.join(report))
    print('\n'.join(report[:40]))
    print(f'\n-> everything written to {out}')


if __name__ == '__main__':
    main()
