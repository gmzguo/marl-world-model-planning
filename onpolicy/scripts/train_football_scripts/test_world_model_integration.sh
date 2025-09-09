#!/bin/sh
# Test script for world model integration - shorter run for validation
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
algo="rmappo"
world_model_reward_loss_weight=5
world_model_done_loss_weight=0.1
seed=0

# football param
num_agents=2

# train param (much shorter for testing)
num_env_steps=1000000  # Reduced from 25M to 1M for testing
episode_length=200

# world model param
world_model_hidden_dim=256
world_model_latent_dim=128
world_model_lr=0.001
world_model_update_freq=1
world_model_max_seq_len=10
wm_eval_candidates=2

# world model replay buffer param
world_model_buffer_size=1000  # Smaller buffer for testing
world_model_max_episode_length=200
world_model_frame_stack=1
world_model_use_per=true
world_model_per_alpha=0.6
world_model_per_beta=0.4
world_model_normalize_obs=true
world_model_normalize_rewards=true
world_model_batch_size=32

exp="test_world_model_integration_buffer_${world_model_buffer_size}_seed_${seed}"

echo "🧪 TESTING World Model Integration"
echo "env: ${env} \t scenario: ${scenario} \t algo: ${algo}"
echo "num_agents: ${num_agents} \t num_env_steps: ${num_env_steps} \t episode_length: ${episode_length}"
echo "🌍 World Model Training Enabled"
echo "world_model_hidden_dim: ${world_model_hidden_dim} \t world_model_latent_dim: ${world_model_latent_dim}"
echo "world_model_lr: ${world_model_lr} \t world_model_update_freq: ${world_model_update_freq}"
echo "world_model_max_seq_len: ${world_model_max_seq_len}"
echo "world_model_reward_loss_weight: ${world_model_reward_loss_weight} \t world_model_done_loss_weight: ${world_model_done_loss_weight}"
echo "wm_eval_candidates: ${wm_eval_candidates}"
echo "n_rollout_threads: 10 \t ppo_epoch: 5 \t num_mini_batch: 2"  # Reduced for testing
echo ""
echo "🌍 World Model Replay Buffer Parameters:"
echo "world_model_buffer_size: ${world_model_buffer_size}"
echo "world_model_max_episode_length: ${world_model_max_episode_length}"
echo "world_model_frame_stack: ${world_model_frame_stack}"
echo "world_model_use_per: ${world_model_use_per}"
echo "world_model_per_alpha: ${world_model_per_alpha}"
echo "world_model_per_beta: ${world_model_per_beta}"
echo "world_model_normalize_obs: ${world_model_normalize_obs}"
echo "world_model_normalize_rewards: ${world_model_normalize_rewards}"
echo "world_model_batch_size: ${world_model_batch_size}"
echo ""
echo "🎯 Testing Goals:"
echo "  1. FootballRunner collects episodes into CentralizedWorldModelReplayBuffer"
echo "  2. R_MAPPO trains world model using data from the shared buffer"
echo "  3. World model predictions are used in evaluation"
echo "  4. No import errors or runtime crashes"
echo "  5. Integration test mode and debug buffer enabled"
echo ""

CUDA_VISIBLE_DEVICES=0 python ../train/train_football.py \
--env_name ${env} --scenario_name ${scenario} --algorithm_name ${algo} --experiment_name ${exp} --seed ${seed} \
--num_agents ${num_agents} --num_env_steps ${num_env_steps} --episode_length ${episode_length} \
--representation "simple115v2" --rewards "scoring,checkpoints" --n_rollout_threads 10 --ppo_epoch 5 --num_mini_batch 2 \
--save_interval 500000 --log_interval 50000 --use_eval --eval_interval 200000 --n_eval_rollout_threads 10 --eval_episodes 10 \
--train_world_model \
--world_model_hidden_dim ${world_model_hidden_dim} \
--world_model_latent_dim ${world_model_latent_dim} \
--world_model_lr ${world_model_lr} \
--world_model_update_freq ${world_model_update_freq} \
--world_model_max_seq_len ${world_model_max_seq_len} \
--world_model_predict_reward \
--world_model_reward_loss_weight ${world_model_reward_loss_weight} \
--world_model_done_loss_weight ${world_model_done_loss_weight} \
--world_model_save_freq 500000 \
--world_model_log_interval 10000 \
--world_model_buffer_size ${world_model_buffer_size} \
--world_model_max_episode_length ${world_model_max_episode_length} \
--world_model_frame_stack ${world_model_frame_stack} \
--world_model_use_per ${world_model_use_per} \
--world_model_per_alpha ${world_model_per_alpha} \
--world_model_per_beta ${world_model_per_beta} \
--world_model_normalize_obs ${world_model_normalize_obs} \
--world_model_normalize_rewards ${world_model_normalize_rewards} \
--world_model_batch_size ${world_model_batch_size} \
--wm_eval_candidates ${wm_eval_candidates} \
--use_joint_actions \
--wm_eval_deterministic_first \
--world_model_test_mode \
--world_model_debug_buffer
