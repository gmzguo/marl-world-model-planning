#!/bin/bash

# Configuration 2: Large & Stable  
# Focus: High capacity model with stable training
# Hypothesis: Better representation but slower convergence

echo "🐘 CONFIG 2: Large & Stable Training"
echo "   - Large model dimensions (512/256)"
echo "   - Conservative learning rate (1e-4) for stability"
echo "   - Medium horizon (5 steps)"

CUDA_VISIBLE_DEVICES=1 python train_world_model_random_actions.py \
    --scenario "academy_run_pass_and_shoot_with_keeper" \
    --num_agents 2 \
    --episodes 10000 \
    --hidden_dim 512 \
    --latent_dim 256 \
    --learning_rate 1e-4 \
    --batch_size 64 \
    --horizon 5 \
    --train_epochs 20 \
    --device "cuda" \
    --save_dir "./results_config2_large_stable" \
    --train_every 100 \
    --eval_every 1000 \
    --save_every 2000 \
    --log_every 200 \
    --n_rollout_threads 50 &

# Wait for completion and show summary
wait
echo "✅ Large & Stable configuration completed!"
echo "📊 Check results in: ./results_config2_large_stable/"
