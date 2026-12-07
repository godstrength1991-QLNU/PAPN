#!/bin/bash
# B1 supplementary experiments — one-command launcher for RunPod.
# Run inside tmux so a dropped connection does not stop the jobs:
#   tmux new -s b1      (detach: Ctrl-b d   re-attach: tmux attach -t b1)
#   DATA=/workspace/data/mawp_dataset.pkl CKPT=/workspace/papn_trained.pt bash run_all.sh
set -e
cd "$(dirname "$0")"
DATA=${DATA:-/workspace/data/mawp_dataset.pkl}
CKPT=${CKPT:-/workspace/papn_trained.pt}
PHASES=${PHASES:-P0,P1,P2,P3,P4,P5}
MEM=${MEM:-}   # optional: GB the jobs may use together; empty = 85% of GPU memory
pip install -q scipy matplotlib
python -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
CK=""; [ -f "$CKPT" ] && CK="--ckpt $CKPT"
MB=""; [ -n "$MEM" ] && MB="--mem-budget $MEM"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python run_all.py --data "$DATA" $CK --phases "$PHASES" $MB 2>&1 | tee -a outputs_run.log
python analyze.py --data "$DATA" --out-root outputs
python - <<'PY'
import zipfile, pathlib
root = pathlib.Path("outputs")
with zipfile.ZipFile("B1_supp_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ["_summary", "_logs"]:
        for f in (root / sub).rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(root))
    for f in root.rglob("metrics.json"):
        z.write(f, f.relative_to(root))
PY
echo "Done. Send back: $(pwd)/B1_supp_results.zip"
