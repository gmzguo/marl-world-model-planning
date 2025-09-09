#!/bin/sh
# Experiment 3: High MCTS Intensity (Maximum Exploration)

# exp param
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
algo="rmappo"
world_model_reward_loss_weight=3
world_model_done_loss_weight=0.1
seed=0

# football param
num_agents=2

# train param
num_env_steps=12500000
episode_length=200

# world model param - ENHANCED TRAINING
world_model_hidden_dim=256
world_model_latent_dim=128
world_model_lr=0.001
world_model_update_freq=1
world_model_max_seq_len=10
world_model_train_epochs=15  # INCREASED for better convergence

# MCTS param - HIGH INTENSITY
mcts_k_children=4  # INCREASED for more exploration
mcts_num_simulations=50  # INCREASED for thorough search
mcts_max_depth=4  # INCREASED for deeper planning
mcts_c_puct=1.0
mcts_use_uncertainty=false

# buffer param
world_model_max_buffer_size=10000
world_model_max_episode_length=200
world_model_frame_stack=1
world_model_use_per=true
world_model_per_alpha=0.6
world_model_per_beta=0.4
world_model_batch_size=32
world_model_normalize_obs=true
world_model_normalize_rewards=true
world_model_horizon=5

eval_interval=400000

exp="EXP3_HighIntensity_epochs${world_model_train_epochs}_sims${mcts_num_simulations}_depth${mcts_max_depth}_children${mcts_k_children}"

echo "🧪 EXPERIMENT 3: HIGH MCTS INTENSITY"
echo "World Model Epochs: ${world_model_train_epochs} (enhanced)"
echo "MCTS Simulations: ${mcts_num_simulations} (high)"
echo "MCTS Max Depth: ${mcts_max_depth} (deep)"
echo "MCTS Children: ${mcts_k_children} (wide exploration)"

CUDA_VISIBLE_DEVICES=1 python ../train/train_football.py \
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
--world_model_predict_reward --world_model_predict_done \
--world_model_reward_loss_weight ${world_model_reward_loss_weight} \
--world_model_done_loss_weight ${world_model_done_loss_weight} \
--world_model_save_freq 200000 --world_model_log_interval 5000 \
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
--world_model_eval_candidates 3 --world_model_eval_deterministic_first --world_model_eval_use_top_k \
--use_joint_actions \
--mcts_num_simulations ${mcts_num_simulations} \
--mcts_max_depth ${mcts_max_depth} \
--mcts_k_children ${mcts_k_children} \
--mcts_c_puct ${mcts_c_puct} \
--mcts_use_uncertainty ${mcts_use_uncertainty}

