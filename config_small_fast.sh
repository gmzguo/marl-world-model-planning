#!/bin/bash

# Configuration 1: Small & Fast
# Focus: Quick training with small model, short horizon
# Hypothesis: Fast iteration but limited capacity, short-term predictions

echo "🏃 CONFIG 1: Small & Fast Training"
echo "   - Small model dimensions (256/128)"
echo "   - Short horizon (2 steps)"
echo "   - High learning rate for quick convergence"

CUDA_VISIBLE_DEVICES=2 python train_world_model_random_actions.py \
    --scenario "academy_run_pass_and_shoot_with_keeper" \
    --num_agents 2 \
    --episodes 10000 \
    --hidden_dim 256 \
    --latent_dim 128 \
    --learning_rate 1e-3 \
    --batch_size 32 \
    --horizon 2 \
    --train_epochs 10 \
    --device "cuda" \
    --save_dir "./results_config1_small_fast" \
    --train_every 100 \
    --eval_every 1000 \
    --save_every 2000 \
    --log_every 200 \
    --n_rollout_threads 50 &

# Wait for completion and show summary
wait
echo "✅ Small & Fast configuration completed!"
echo "📊 Check results in: ./results_config1_small_fast/"
