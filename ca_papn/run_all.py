"""
Job scheduler for all B1 supplementary experiments (resume-safe, parallel on one GPU).

Phases (run in this order; each phase is useful on its own):
  P0  sanity + non-learned references  (CPU, ~2 min)
      - evaluate the paper checkpoint -> must reproduce CRPS 0.02437 / cov 0.925
      - persistence and dressed persistence (dp_h, dp_hm, dp_hr, dp_hmr) on F1/F2/F3
  P1  core models, main fold F3, 5 pure seeds (r0 = 1.0 fixed)
      papn | papn_season | papn_clim
  P2  deep baselines on F3, 3 seeds, paper size ("full") and PAPN-size ("matched")
      qt | tft | deepar
  P3  ablations on F3, 3 seeds
      papn_noanchor | papn_nobound | papn_noinit | papn_fixsigma | anchored_linear
  P4  rolling origin: folds F1 (test 2012-14) and F2 (test 2015-17), 3 seeds
      papn | papn_season | papn_clim | qt_full
  P5  sensitivity on F3, 2 seeds, for --sens-model (default papn_clim)
      r0 in {0.3, 0.6, 2.0}; (T_in, layers) in {(30,4), (60,5), (90,6)}; hidden in {32, 48}

Usage
  python run_all.py --data /workspace/data/mawp_dataset.pkl --ckpt /workspace/papn_trained.pt \
                    --phases P0,P1,P2,P3,P4,P5 --parallel 4
  python run_all.py --data ... --phases P1 --dry-run        # list jobs only
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

SEEDS5 = [42, 123, 2025, 7, 99]
SEEDS3 = SEEDS5[:3]
SEEDS2 = SEEDS5[:2]
SEEDS1 = SEEDS5[:1]
SAVE_Q = {('F3', 'papn', 42), ('F3', 'papn_season', 42), ('F3', 'papn_clim', 42), ('F3', 'qt_full', 42)}


def job(phase, fold, model, seed, run_name=None, **extra):
    return dict(phase=phase, fold=fold, model=model, seed=seed,
                run_name=run_name or model, extra=extra)


def build_jobs(phases, sens_model):
    J = []
    if 'P1' in phases:
        for m in ['papn', 'papn_season', 'papn_clim']:
            J += [job('P1', 'F3', m, s) for s in SEEDS5]
    if 'P2' in phases:
        for fam in ['qt', 'tft', 'deepar']:       # baselines at the paper's sizes (all larger than PAPN)
            J += [job('P2', 'F3', f'{fam}_full', s) for s in SEEDS3]
    if 'P3' in phases:
        for m in ['papn_clim_noseason', 'papn_clim_nobound', 'papn_clim_noinit', 'papn_clim_fixwidth',
                  'papn_clim_linear']:
            J += [job('P3', 'F3', m, s) for s in SEEDS3]
    if 'P4' in phases:
        for fold in ['F1', 'F2']:
            for m in ['papn', 'papn_clim', 'qt_full']:
                J += [job('P4', fold, m, s) for s in SEEDS3]
    if 'P5' in phases:
        sm = sens_model
        for r0 in [0.3, 0.6, 2.0]:
            J += [job('P5', 'F3', sm, s, f'{sm}__r0_{r0}', max_residual=r0) for s in SEEDS1]
        for t_in, nl in [(30, 4), (60, 5), (90, 6)]:
            J += [job('P5', 'F3', sm, s, f'{sm}__Tin{t_in}_L{nl}', T_in=t_in, n_layers=nl) for s in SEEDS1]
        for hid in [32, 48]:
            J += [job('P5', 'F3', sm, s, f'{sm}__hidden{hid}', hidden=hid) for s in SEEDS1]
    return J


def cmd_for(j, a):
    c = [PY, str(HERE / 'train_eval.py'), '--data', a.data, '--model', j['model'],
         '--run-name', j['run_name'], '--fold', j['fold'], '--seed', str(j['seed']),
         '--out-root', a.out_root, '--epochs', str(a.epochs), '--patience', str(a.patience)]
    flag = {'max_residual': '--max-residual', 'T_in': '--T-in', 'n_layers': '--n-layers', 'hidden': '--hidden'}
    for k, v in j['extra'].items():
        c += [flag[k], str(v)]
    if a.smoke:
        c += ['--limit-batches', '5']
    if (j['fold'], j['run_name'], j['seed']) in SAVE_Q:
        c.append('--save-quantiles')
    return c


def done(j, a):
    return (Path(a.out_root) / j['fold'] / j['run_name'] / f"seed{j['seed']}" / 'metrics.json').exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpt', default=None, help='paper checkpoint papn_trained.pt (for the P0 sanity check)')
    ap.add_argument('--out-root', default=str(HERE / 'outputs'))
    ap.add_argument('--phases', default='P0,P1,P2,P3,P4,P5')
    ap.add_argument('--parallel', type=int, default=6, help='upper limit of jobs running at once')
    ap.add_argument('--mem-budget', type=float, default=None,
                    help='GB the jobs may use together (default: 85%% of GPU memory, from nvidia-smi)')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--sens-model', default='papn_clim')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='1 epoch x 5 batches per job, to test the setup')
    ap.add_argument('--only', default=None, help='comma list of run names to keep (testing)')
    a = ap.parse_args()
    phases = a.phases.split(',')
    logs = Path(a.out_root) / '_logs'
    logs.mkdir(parents=True, exist_ok=True)

    if 'P0' in phases and not a.dry_run:
        print('== P0: non-learned references (all folds)', flush=True)
        subprocess.run([PY, str(HERE / 'nonlearned.py'), '--data', a.data,
                        '--out-root', a.out_root], check=True)
        if a.ckpt:
            print('== P0: sanity check of the paper checkpoint', flush=True)
            subprocess.run([PY, str(HERE / 'train_eval.py'), '--data', a.data, '--model', 'papn',
                            '--run-name', 'papn_paperckpt', '--fold', 'F3', '--seed', '42',
                            '--ckpt', a.ckpt, '--out-root', a.out_root, '--save-quantiles'], check=True)
            print('   expected: CRPS=0.02437 cov=0.925 width=0.211 RMSE=0.0901', flush=True)

    if a.smoke:
        a.epochs = 1
    jobs = build_jobs(phases, a.sens_model)
    if a.only:
        keep = set(a.only.split(','))
        jobs = [j for j in jobs if j['run_name'] in keep]
    todo = [j for j in jobs if not done(j, a)]
    print(f'== {len(jobs)} training jobs in {phases}; {len(jobs) - len(todo)} already done; '
          f'{len(todo)} to run', flush=True)
    if a.dry_run:
        for j in todo:
            print('  ', j['phase'], j['fold'], j['run_name'], 'seed', j['seed'])
        return
    if not todo:
        return

    t0 = time.time()
    budget = a.mem_budget if a.mem_budget else auto_budget()
    print(f'== memory budget {budget:.0f} GB (per-job estimates: {MEM_NOTE}); max {a.parallel} jobs at once',
          flush=True)
    failed = run_batch(todo, a, logs, budget, a.parallel, t0)
    if failed:
        print(f'== retrying {len(failed)} failed job(s) one at a time (most failures are out-of-memory)', flush=True)
        failed = run_batch(failed, a, logs, budget, 1, t0, tag='retry ')
    print(f'== finished; {len(failed)} failed', flush=True)
    for j in failed:
        n = job_name(j)
        print('   FAILED:', n, '-> see', logs / f'{n}.log')


# ---------------- memory-aware scheduling ----------------
# Peak memory of one training step at batch 32 origins x 403 reservoirs, measured on CPU (GB),
# rounded up. GPU use is similar or lower. Used only to decide how many jobs run together.
MEM_GB = {'anchored_linear': 1.5, 'tft_full': 9, 'tft_matched': 8, 'deepar_full': 6, 'deepar_matched': 6,
          'qt_full': 5, 'qt_matched': 4}
MEM_DEFAULT = 4.5   # PAPN family
MEM_NOTE = 'PAPN 4.5, QT 4-5, DeepAR 6, TFT 8-9'


def job_mem(j):
    g = MEM_GB.get(j['model'], MEM_DEFAULT)
    g *= j['extra'].get('T_in', 60) / 60          # longer window -> proportionally more activations
    g *= max(1.0, j['extra'].get('hidden', 64) / 64)
    return g


def auto_budget():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, check=True).stdout.split()
        return 0.85 * float(out[0]) / 1024
    except Exception:
        try:
            kb = int([l for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0].split()[1])
            return 0.75 * kb / 1024 ** 2
        except Exception:
            return 8.0


def job_name(j):
    return f"{j['fold']}_{j['run_name']}_seed{j['seed']}"


def run_batch(todo, a, logs, budget, max_par, t0, tag=''):
    """Start jobs while their estimated memory fits in the budget; heaviest first."""
    import json
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    queue = sorted(todo, key=job_mem, reverse=True)
    running, failed, durations, finished = [], [], [], 0
    while queue or running:
        used = sum(r[3] for r in running)
        started = False
        for j in list(queue):
            need = job_mem(j)
            if len(running) < max_par and (used + need <= budget or not running):
                lf = open(logs / f'{job_name(j)}.log', 'w')
                p = subprocess.Popen(cmd_for(j, a), stdout=lf, stderr=subprocess.STDOUT, env=env)
                running.append((p, j, time.time(), need, lf))
                queue.remove(j)
                used += need
                started = True
        if not started:
            time.sleep(5)
        for r in list(running):
            p, j, ts, need, lf = r
            if p.poll() is None:
                continue
            lf.close()
            running.remove(r)
            finished += 1
            mins = (time.time() - ts) / 60
            durations.append(mins)
            rc = p.returncode
            if rc != 0:
                failed.append(j)
            tail = ''
            mf = Path(a.out_root) / j['fold'] / j['run_name'] / f"seed{j['seed']}" / 'metrics.json'
            if rc == 0 and mf.exists():
                m = json.load(open(mf))['metrics_after']
                tail = f"CRPS={m['crps']:.5f} cov={m['pi_coverage_90']:.3f}"
            conc = max(1, len(running) + 1)
            eta = sum(durations) / len(durations) * (len(queue) + len(running)) / conc / 60
            print(f"{tag}[{finished}/{len(todo)}] {'OK ' if rc == 0 else 'ERR'} {job_name(j)} {mins:.1f} min {tail} "
                  f"| elapsed {(time.time() - t0) / 3600:.1f} h, ETA ~{eta:.1f} h", flush=True)
    return failed


if __name__ == '__main__':
    main()
