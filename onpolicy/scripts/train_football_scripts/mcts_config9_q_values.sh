#!/bin/sh
# MCTS Config 9: Q-Value Evaluation (depth=1, all actions)
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
algo="rmappo"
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

# MCTS Config 9: Q-Value Evaluation
# For 2 agents with 19 actions each: 19 * 19 = 361 joint actions
# Max nodes: 1 + 361 = 362 nodes (root + all possible actions)
# This is essentially computing Q(s,a) for all actions
mcts_num_simulations=362    # Perfect coverage for all joint actions
mcts_max_depth=1           # Single step lookahead only
mcts_k_children=361        # All possible joint actions (19*19)
mcts_c_puct=0.0           # No exploration needed (want to try ALL actions)

# world model replay buffer param
world_model_max_episode_length=200
world_model_frame_stack=1
world_model_use_per=false
world_model_per_alpha=0.6
world_model_per_beta=0.4
world_model_batch_size=32

world_model_dir="/home/minzheguo/on-policy/results_config2_large_stable/episode_4000"

exp="MCTS_Config9_QValues_sims${mcts_num_simulations}_depth${mcts_max_depth}_children${mcts_k_children}_cpuct${mcts_c_puct}"

echo "🎯 MCTS Config 9: Q-Value Evaluation (All Actions)"
echo "env: ${env} \t scenario: ${scenario} \t algo: ${algo}"
echo "mcts_num_simulations: ${mcts_num_simulations}"
echo "mcts_max_depth: ${mcts_max_depth}" 
echo "mcts_k_children: ${mcts_k_children}"
echo "mcts_c_puct: ${mcts_c_puct}"
echo "Max nodes: 362 (1 root + 361 joint actions)"
echo "Coverage: Evaluates Q(s,a) for ALL possible joint actions"
echo "Compute cost: ~7.2x baseline (comprehensive single-step)"

CUDA_VISIBLE_DEVICES=7 python ../train/train_football.py \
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
--use_joint_actions \
--wm_eval_deterministic_first \
--mcts_num_simulations ${mcts_num_simulations} \
--mcts_max_depth ${mcts_max_depth} \
--mcts_k_children ${mcts_k_children} \
--mcts_c_puct ${mcts_c_puct} \
--mcts_use_uncertainty false \
--eval_with_pretrained_world_model \
--world_model_dir ${world_model_dir}
