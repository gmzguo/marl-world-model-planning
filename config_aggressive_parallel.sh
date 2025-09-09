#!/bin/bash

# Configuration 3: Aggressive Training
# Focus: Aggressive learning parameters
# Hypothesis: Fast learning with high learning rate and large batches

echo "⚡ CONFIG 3: Aggressive Training"
echo "   - Aggressive learning rate (5e-3)"
echo "   - Large batch size (128)"
echo "   - Short horizon (2 steps)"

CUDA_VISIBLE_DEVICES=0 python train_world_model_random_actions.py \
    --scenario "academy_run_pass_and_shoot_with_keeper" \
    --num_agents 2 \
    --episodes 10000 \
    --hidden_dim 256 \
    --latent_dim 128 \
    --learning_rate 5e-3 \
    --batch_size 128 \
    --horizon 2 \
    --train_epochs 5 \
    --device "cuda" \
    --save_dir "./results_config3_aggressive" \
    --train_every 100 \
    --eval_every 1000 \
    --save_every 2000 \
    --log_every 200 \
    --n_rollout_threads 50 &

# Wait for completion and show summary
wait
echo "✅ Aggressive configuration completed!"
echo "📊 Check results in: ./results_config3_aggressive/"
