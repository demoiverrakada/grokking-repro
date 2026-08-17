#!/usr/bin/env bash
# Wait for training to finish, then produce all figures + analysis.
set -e
cd "$(dirname "$0")"

# Wait until no train.py process is running.
while pgrep -f "src/train.py" >/dev/null; do sleep 30; done

echo "=== training finished; generating outputs ==="
.venv/bin/python src/plots.py
echo "--- final-checkpoint analysis ---"
.venv/bin/python src/analysis.py single
echo "--- progress-measure sweep ---"
.venv/bin/python src/analysis.py sweep
echo "=== DONE ==="
ls -1 figures/
