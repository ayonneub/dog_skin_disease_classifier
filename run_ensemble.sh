#!/usr/bin/env bash
# Run ensemble.py in the background with nohup.
#
# Examples:
#   ./run_ensemble.sh --gpu 0 --drop-test-overlap     # full run
#   ./run_ensemble.sh --smoke-test                    # quick check
#   PYTHON=/path/to/env/bin/python ./run_ensemble.sh  # use a specific Python
#
# All arguments are passed on to ensemble.py.

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
mkdir -p logs
LOG_FILE="logs/ensemble_$(date +%Y%m%d_%H%M%S).log"

nohup "$PYTHON" -u ensemble.py "$@" > "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > logs/ensemble.pid

echo "Started PID $PID"
echo "Log:  tail -f $LOG_FILE"
echo "Stop: kill $PID"
