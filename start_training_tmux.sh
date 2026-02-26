#!/bin/bash
# Robust Training Launcher with Auto-Resume
# Saves checkpoints every epoch and can resume from interruption

set -e

TRAIN_SCRIPT="train_research_grade.py"
SESSION_NAME="training"

echo "======================================"
echo "Starting Robust Training Session"
echo "======================================"

# Activate virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
    echo "✓ Virtual environment activated"
fi

# Check if training script exists
if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "❌ Error: $TRAIN_SCRIPT not found!"
    exit 1
fi

# Start training in tmux
echo -e "\nStarting training in tmux session: $SESSION_NAME"
echo "To detach: Ctrl+B, then D"
echo "To reattach: tmux attach -t $SESSION_NAME"
echo -e "\n======================================"

# Kill existing session if it exists
tmux kill-session -t $SESSION_NAME 2>/dev/null || true

# Start new session
tmux new-session -s $SESSION_NAME "source venv/bin/activate 2>/dev/null || true; python3 $TRAIN_SCRIPT; echo 'Training completed! Press Enter to close.'; read"

echo "Training session started!"
