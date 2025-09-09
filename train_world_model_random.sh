#!/bin/bash

# World Model Training with Random Actions
# This script trains a centralized world model using uniformly random joint actions

echo "🤖 Starting World Model Training with Random Actions for Google Research Football"

# Set default parameters
SCENARIO="academy_run_pass_and_shoot_with_keeper"
NUM_AGENTS=2
EPISODES=10000
HIDDEN_DIM=256
LATENT_DIM=128
LEARNING_RATE=1e-3
BATCH_SIZE=32
HORIZON=5
TRAIN_EPOCHS=10
DEVICE="cuda"
SAVE_DIR="./world_model_random_training"
TRAIN_EVERY=100
EVAL_EVERY=1000
SAVE_EVERY=2000
LOG_EVERY=200
N_ROLLOUT_THREADS=50

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --scenario)
            SCENARIO="$2"
            shift 2
            ;;
        --episodes)
            EPISODES="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --save_dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --quick)
            # Quick test run
            EPISODES=100
            TRAIN_EVERY=5
            EVAL_EVERY=25
            SAVE_EVERY=50
            LOG_EVERY=10
            echo "🏃 Quick test mode: $EPISODES episodes"
            shift
            ;;
        --full)
            # Full training run
            EPISODES=2000
            TRAIN_EVERY=10
            EVAL_EVERY=100
            SAVE_EVERY=200
            LOG_EVERY=20
            echo "🐌 Full training mode: $EPISODES episodes"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --scenario SCENARIO    Football scenario (default: $SCENARIO)"
            echo "  --episodes N           Number of episodes (default: $EPISODES)"
            echo "  --device DEVICE        Device to use (default: $DEVICE)"
            echo "  --save_dir DIR         Save directory (default: $SAVE_DIR)"
            echo "  --quick                Quick test run (100 episodes)"
            echo "  --full                 Full training run (2000 episodes)"
            echo "  -h, --help             Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "Configuration:"
echo "  Scenario: $SCENARIO"
echo "  Episodes: $EPISODES"
echo "  Device: $DEVICE"
echo "  Save directory: $SAVE_DIR"
echo "  Hidden dim: $HIDDEN_DIM"
echo "  Latent dim: $LATENT_DIM"
echo "  Batch size: $BATCH_SIZE"
echo "  Horizon: $HORIZON"
echo "  Train epochs per step: $TRAIN_EPOCHS"

# Create save directory
mkdir -p "$SAVE_DIR"

# Run the training
python train_world_model_random_actions.py \
    --scenario "$SCENARIO" \
    --num_agents $NUM_AGENTS \
    --episodes $EPISODES \
    --hidden_dim $HIDDEN_DIM \
    --latent_dim $LATENT_DIM \
    --learning_rate $LEARNING_RATE \
    --batch_size $BATCH_SIZE \
    --horizon $HORIZON \
    --train_epochs $TRAIN_EPOCHS \
    --device "$DEVICE" \
    --save_dir "$SAVE_DIR" \
    --train_every $TRAIN_EVERY \
    --eval_every $EVAL_EVERY \
    --save_every $SAVE_EVERY \
    --log_every $LOG_EVERY \
    --n_rollout_threads $N_ROLLOUT_THREADS

echo "✅ Training script completed!"
echo "📁 Results saved in: $SAVE_DIR"
echo "📊 Check the following files:"
echo "   - training_progress.png (training curves)"
echo "   - prediction_analysis.png (prediction quality)"
echo "   - episode_*/world_model.pt (saved models)"
echo "   - episode_*/training_stats.pkl (training statistics)"
