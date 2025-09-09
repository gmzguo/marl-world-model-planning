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
num_env_steps=25000000
episode_length=200

# world model param
world_model_hidden_dim=512
world_model_latent_dim=256
world_model_lr=0.001
world_model_update_freq=1
world_model_max_seq_len=10
# wm_eval_candidates=2
mcts_k_children=3

# world model replay buffer param
# world_model_buffer_size=10000
world_model_max_episode_length=200
world_model_frame_stack=1
world_model_use_per=false
world_model_per_alpha=0.6
world_model_per_beta=0.4
world_model_batch_size=32

mcts_num_simulations=50
mcts_max_depth=3
world_model_dir="/home/minzheguo/on-policy/results_config2_large_stable/episode_4000"

exp="DeepAndThrough_mcts_eval_num_simulations_${mcts_num_simulations}_mcts_max_depth_${mcts_max_depth}_top_k_${mcts_k_children}"

echo "env: ${env} \t scenario: ${scenario} \t algo: ${algo}"
echo "num_agents: ${num_agents} \t num_env_steps: ${num_env_steps} \t episode_length: ${episode_length}"
echo "🌍 World Model Training Enabled"
echo "world_model_hidden_dim: ${world_model_hidden_dim} \t world_model_latent_dim: ${world_model_latent_dim}"
echo "world_model_lr: ${world_model_lr} \t world_model_update_freq: ${world_model_update_freq}"
echo "world_model_max_seq_len: ${world_model_max_seq_len}"
echo "world_model_reward_loss_weight: ${world_model_reward_loss_weight} \t world_model_done_loss_weight: ${world_model_done_loss_weight}"
echo "mcts_k_children: ${mcts_k_children}"
echo "n_rollout_threads: 50 \t ppo_epoch: 15 \t num_mini_batch: 2"
echo ""
echo "🌍 World Model Replay Buffer Parameters:"
echo "world_model_buffer_size: ${world_model_buffer_size}"
echo "world_model_max_episode_length: ${world_model_max_episode_length}"
echo "world_model_frame_stack: ${world_model_frame_stack}"
echo "world_model_use_per: ${world_model_use_per}"
echo "world_model_per_alpha: ${world_model_per_alpha}"
echo "world_model_per_beta: ${world_model_per_beta}"
echo "world_model_batch_size: ${world_model_batch_size}"

CUDA_VISIBLE_DEVICES=6 python ../train/train_football.py \
--env_name ${env} --scenario_name ${scenario} --algorithm_name ${algo} --experiment_name ${exp} --seed ${seed} \
--num_agents ${num_agents} --num_env_steps ${num_env_steps} --episode_length ${episode_length} \
--representation "simple115v2" --rewards "scoring,checkpoints" --n_rollout_threads 50 --ppo_epoch 15 --num_mini_batch 2 \
--save_interval 200000 --log_interval 200000 --use_eval --eval_interval 400000 --n_eval_rollout_threads 100 --eval_episodes 100 \
--world_model_hidden_dim ${world_model_hidden_dim} \
--world_model_latent_dim ${world_model_latent_dim} \
--world_model_lr ${world_model_lr} \
--world_model_update_freq ${world_model_update_freq} \
--world_model_max_seq_len ${world_model_max_seq_len} \
--world_model_predict_reward \
--world_model_reward_loss_weight ${world_model_reward_loss_weight} \
--world_model_done_loss_weight ${world_model_done_loss_weight} \
--world_model_save_freq 200000 \
--world_model_log_interval 5000 \
--world_model_max_episode_length ${world_model_max_episode_length} \
--world_model_frame_stack ${world_model_frame_stack} \
--world_model_use_per ${world_model_use_per} \
--world_model_per_alpha ${world_model_per_alpha} \
--world_model_per_beta ${world_model_per_beta} \
--world_model_batch_size ${world_model_batch_size} \
--wm_eval_candidates ${wm_eval_candidates} \
--use_joint_actions \
--wm_eval_deterministic_first \
--mcts_num_simulations ${mcts_num_simulations} \
--mcts_max_depth ${mcts_max_depth} \
--mcts_k_children ${mcts_k_children} \
--mcts_c_puct 1.0 \
--mcts_use_uncertainty false \
--mcts_uncertainty_threshold 0.5 \
--eval_with_pretrained_world_model \
--world_model_dir ${world_model_dir}
# --user_name "yuchao" --wandb_name "xxx" 
