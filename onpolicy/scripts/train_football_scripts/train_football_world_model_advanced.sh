#!/bin/sh
# exp param
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
algo="rmappo" # "mappo" "ippo" - rmappo recommended for world model
exp="world_model_advanced"
seed=1

# football param
num_agents=2

# train param
num_env_steps=25000000
episode_length=200

# world model param - Advanced Configuration
world_model_hidden_dim=512      # Larger model for better capacity
world_model_latent_dim=256      # Larger latent space
world_model_num_layers=3        # More layers for better temporal modeling
world_model_lr=0.0005          # Slightly lower LR for stability
world_model_update_freq=1       # Update every PPO step for tight coupling
world_model_max_seq_len=15      # Longer sequences for better temporal understanding

echo "🏈 Google Research Football + World Model Training"
echo "=================================================="
echo "Environment: ${env} | Scenario: ${scenario} | Algorithm: ${algo}"
echo "Agents: ${num_agents} | Steps: ${num_env_steps} | Episode Length: ${episode_length}"
echo ""
echo "🌍 World Model Configuration:"
echo "  Hidden Dim: ${world_model_hidden_dim}"
echo "  Latent Dim: ${world_model_latent_dim}"
echo "  Num Layers: ${world_model_num_layers}"
echo "  Learning Rate: ${world_model_lr}"
echo "  Update Frequency: ${world_model_update_freq}"
echo "  Max Sequence Length: ${world_model_max_seq_len}"
echo "  Reward Prediction: Enabled"
echo "  Done Prediction: Disabled (fixed episode length)"
echo ""
echo "🚀 Starting Training..."

CUDA_VISIBLE_DEVICES=0 python ../train/train_football.py \
--env_name ${env} \
--scenario_name ${scenario} \
--algorithm_name ${algo} \
--experiment_name ${exp} \
--seed ${seed} \
--num_agents ${num_agents} \
--num_env_steps ${num_env_steps} \
--episode_length ${episode_length} \
--representation "simple115v2" \
--rewards "scoring,checkpoints" \
--n_rollout_threads 50 \
--ppo_epoch 15 \
--num_mini_batch 2 \
--data_chunk_length 10 \
--save_interval 200000 \
--log_interval 50000 \
--use_eval \
--eval_interval 400000 \
--n_eval_rollout_threads 50 \
--eval_episodes 50 \
--train_world_model \
--world_model_hidden_dim ${world_model_hidden_dim} \
--world_model_latent_dim ${world_model_latent_dim} \
--world_model_num_layers ${world_model_num_layers} \
--world_model_lr ${world_model_lr} \
--world_model_update_freq ${world_model_update_freq} \
--world_model_max_seq_len ${world_model_max_seq_len} \
--world_model_predict_reward \
--world_model_save_freq 50
# --user_name "your_name" --wandb_name "world_model_experiment"
