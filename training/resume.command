#!/bin/zsh
# Double-click: start the training or continue after a pause. Finished parts are skipped.
cd "$(dirname "$0")/.."
L=data/training/runs; mkdir -p $L models
if pgrep -f "training/resume_pipeline.sh" >/dev/null; then echo "The training is already running."; exit 0; fi
rm -f $L/STOP
nohup training/resume_pipeline.sh >> /tmp/training.log 2>&1 &
echo "Training is running in the background. Pause with pause.command. You can close this window."
