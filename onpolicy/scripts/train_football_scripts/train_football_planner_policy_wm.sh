#!/bin/sh
# exp param
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
algo="rmappo" # "mappo" "ippo"
world_model_reward_loss_weight=3
world_model_done_loss_weight=0.1
seed=0

# football param
num_agents=2

# train param
num_env_steps=12500000
episode_length=200

# world model param
world_model_hidden_dim=256
world_model_latent_dim=128
world_model_lr=0.001
world_model_update_freq=1
world_model_max_seq_len=10
world_model_train_epochs=10  # NEW: Number of epochs to train world model per training step

# MCTS eval param for world model training data collection
mcts_k_children=3
mcts_num_simulations=20
mcts_max_depth=3
mcts_c_puct=1.0
mcts_use_uncertainty=false
mcts_uncertainty_threshold=0.5

# world model replay buffer param
world_model_max_buffer_size=10000  # Buffer size for MCTS episodes
world_model_max_episode_length=200
world_model_frame_stack=1
world_model_use_per=true
world_model_per_alpha=0.6
world_model_per_beta=0.4
world_model_batch_size=32
world_model_normalize_obs=true
world_model_normalize_rewards=true
world_model_horizon=5

# NEW: MCTS-based world model training configuration
# This determines how often we collect MCTS episodes for world model training
# Every eval_interval/2 steps, an episode will use MCTS for data collection
eval_interval=400000  # Standard eval interval
# So MCTS data collection happens every 200000 steps

exp="PlannerPolicy_WM_epochs_${world_model_train_epochs}_mcts_sims_${mcts_num_simulations}_depth_${mcts_max_depth}_children_${mcts_k_children}"

echo "env: ${env} \t scenario: ${scenario} \t algo: ${algo}"
echo "num_agents: ${num_agents} \t num_env_steps: ${num_env_steps} \t episode_length: ${episode_length}"
echo ""
echo "🤖 MCTS PLANNER POLICY WORLD MODEL TRAINING 🤖"
echo "=================================================="
echo "🌍 World Model Training Configuration:"
echo "   Training Epochs per Step: ${world_model_train_epochs}"
echo "   Hidden Dim: ${world_model_hidden_dim} \t Latent Dim: ${world_model_latent_dim}"
echo "   Learning Rate: ${world_model_lr} \t Update Freq: ${world_model_update_freq}"
echo "   Max Seq Length: ${world_model_max_seq_len}"
echo "   Reward Loss Weight: ${world_model_reward_loss_weight} \t Done Loss Weight: ${world_model_done_loss_weight}"
echo ""
echo "🎯 MCTS Data Collection Configuration:"
echo "   MCTS Episodes collected every: $((eval_interval / 2)) steps"
echo "   MCTS Simulations: ${mcts_num_simulations}"
echo "   MCTS Max Depth: ${mcts_max_depth}"
echo "   MCTS Children per Node: ${mcts_k_children}"
echo "   MCTS C_PUCT: ${mcts_c_puct}"
echo "   MCTS Use Uncertainty: ${mcts_use_uncertainty}"
echo ""
echo "🗂️ World Model Replay Buffer Parameters:"
echo "   Buffer Size: ${world_model_max_buffer_size} episodes"
echo "   Max Episode Length: ${world_model_max_episode_length}"
echo "   Frame Stack: ${world_model_frame_stack}"
echo "   Use Prioritized ER: ${world_model_use_per}"
echo "   PER Alpha: ${world_model_per_alpha} \t PER Beta: ${world_model_per_beta}"
echo "   Batch Size: ${world_model_batch_size}"
echo "   Normalize Obs: ${world_model_normalize_obs} \t Normalize Rewards: ${world_model_normalize_rewards}"
echo ""
echo "🔄 Training Strategy:"
echo "   - MAPPO trains on standard policy episodes"
echo "   - World model collects data from MCTS episodes every $((eval_interval / 2)) steps"
echo "   - World model trains every ${eval_interval} steps with ${world_model_train_epochs} epochs"
echo "   - MCTS evaluation uses trained world model for planning"
echo "=================================================="

CUDA_VISIBLE_DEVICES=6 python ../train/train_football.py \
--env_name ${env} --scenario_name ${scenario} --algorithm_name ${algo} --experiment_name ${exp} --seed ${seed} \
--num_agents ${num_agents} --num_env_steps ${num_env_steps} --episode_length ${episode_length} \
--representation "simple115v2" --rewards "scoring,checkpoints" --n_rollout_threads 50 --ppo_epoch 15 --num_mini_batch 2 \
--save_interval 200000 --log_interval 200000 --use_eval --eval_interval ${eval_interval} --n_eval_rollout_threads 100 --eval_episodes 100 \
--train_world_model \
--world_model_hidden_dim ${world_model_hidden_dim} \
--world_model_latent_dim ${world_model_latent_dim} \
--world_model_lr ${world_model_lr} \
--world_model_update_freq ${world_model_update_freq} \
--world_model_max_seq_len ${world_model_max_seq_len} \
--world_model_train_epochs ${world_model_train_epochs} \
--world_model_predict_reward \
--world_model_predict_done \
--world_model_reward_loss_weight ${world_model_reward_loss_weight} \
--world_model_done_loss_weight ${world_model_done_loss_weight} \
--world_model_save_freq 200000 \
--world_model_log_interval 5000 \
--world_model_max_buffer_size ${world_model_max_buffer_size} \
--world_model_max_episode_length ${world_model_max_episode_length} \
--world_model_frame_stack ${world_model_frame_stack} \
--world_model_use_per ${world_model_use_per} \
--world_model_per_alpha ${world_model_per_alpha} \
--world_model_per_beta ${world_model_per_beta} \
--world_model_batch_size ${world_model_batch_size} \
--world_model_normalize_obs ${world_model_normalize_obs} \
--world_model_normalize_rewards ${world_model_normalize_rewards} \
--world_model_horizon ${world_model_horizon} \
--world_model_eval_candidates 3 \
--world_model_eval_deterministic_first \
--world_model_eval_use_top_k \
--use_joint_actions \
--mcts_num_simulations ${mcts_num_simulations} \
--mcts_max_depth ${mcts_max_depth} \
--mcts_k_children ${mcts_k_children} \
--mcts_c_puct ${mcts_c_puct} \
--mcts_use_uncertainty ${mcts_use_uncertainty} \
--mcts_uncertainty_threshold ${mcts_uncertainty_threshold}
# --user_name "yuchao" --wandb_name "xxx" 
