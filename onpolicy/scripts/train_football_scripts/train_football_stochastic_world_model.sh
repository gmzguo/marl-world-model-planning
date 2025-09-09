#!/bin/bash
# Training script for Google Research Football with Stochastic World Model
# This script demonstrates how to use the stochastic world model for handling
# non-deterministic environment dynamics in GRF

# Basic environment setup (matching RPS script)
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
num_agents=2
algo="rmappo"

seed=0

# Training configuration (matching RPS script)
num_env_steps=25000000
episode_length=200
n_rollout_threads=50
n_eval_rollout_threads=100

# Stochastic World Model Configuration
train_world_model="True"
use_stochastic_world_model="True"  # KEY: Enable stochastic world model

# World model architecture
world_model_hidden_dim=256
world_model_latent_dim=128
world_model_stochastic_dim=32  # NEW: Stochastic latent dimension
world_model_num_layers=2
world_model_lr=1e-3
world_model_max_seq_len=10

# Stochastic-specific parameters
world_model_beta=1.0                # KL divergence weight
world_model_beta_schedule="linear"  # Beta annealing: constant, linear, cyclical
world_model_beta_max=1.0
world_model_beta_min=0.0
wm_eval_num_samples=10              # Number of samples for evaluation


# World model training
world_model_reward_loss_weight=3.0
world_model_done_loss_weight=0.1
world_model_update_freq=1

# Reward normalization (NEW)
world_model_use_reward_norm="True"        # Enable reward normalization
world_model_reward_norm_beta=0.99999      # Beta for reward statistics (higher = slower adaptation)

# World model evaluation
wm_eval_candidates=2                # Action candidates per agent
wm_eval_deterministic_first="True" # Include deterministic action
wm_eval_max_batch_size=256         # Memory optimization

world_model_predict_done="False"
exp="fix1_stochastic_wm_num_samples_${wm_eval_num_samples}_reward_weight_${world_model_reward_loss_weight}_done_weight_${world_model_done_loss_weight}"


echo "=================================================="
echo "Training GRF with Stochastic World Model"
echo "=================================================="
echo "Environment: $env - $scenario"
echo "Agents: $num_agents"
echo "Algorithm: $algo"
echo "World Model: STOCHASTIC VAE-based"
echo "Samples per evaluation: $wm_eval_num_samples"
echo "Beta schedule: $world_model_beta_schedule"
echo "Stochastic dimension: $world_model_stochastic_dim"
echo "=================================================="

CUDA_VISIBLE_DEVICES=2 python ../train/train_football.py \
--env_name ${env} --scenario_name ${scenario} --algorithm_name ${algo} --experiment_name ${exp} --seed ${seed} \
--num_agents ${num_agents} --num_env_steps ${num_env_steps} --episode_length ${episode_length} \
--representation "simple115v2" --rewards "scoring,checkpoints" --n_rollout_threads ${n_rollout_threads} --ppo_epoch 15 --num_mini_batch 2 \
--save_interval 200000 --log_interval 5000 --use_eval --eval_interval 400000 --n_eval_rollout_threads ${n_eval_rollout_threads} --eval_episodes 100 \
--train_world_model \
--use_stochastic_world_model \
--use_joint_actions \
--world_model_hidden_dim $world_model_hidden_dim \
--world_model_latent_dim $world_model_latent_dim \
--world_model_stochastic_dim $world_model_stochastic_dim \
--world_model_num_layers $world_model_num_layers \
--world_model_lr $world_model_lr \
--world_model_max_seq_len $world_model_max_seq_len \
--world_model_beta $world_model_beta \
--world_model_beta_schedule "$world_model_beta_schedule" \
--world_model_beta_max $world_model_beta_max \
--world_model_beta_min $world_model_beta_min \
--world_model_predict_reward \
--world_model_reward_loss_weight $world_model_reward_loss_weight \
--world_model_done_loss_weight $world_model_done_loss_weight \
--world_model_update_freq $world_model_update_freq \
--world_model_use_reward_norm \
--world_model_normalize_obs \
--world_model_normalize_rewards \
--world_model_reward_norm_beta $world_model_reward_norm_beta \
--wm_eval_candidates $wm_eval_candidates \
--wm_eval_num_samples $wm_eval_num_samples \
--wm_eval_deterministic_first \
--wm_eval_max_batch_size $wm_eval_max_batch_size 
