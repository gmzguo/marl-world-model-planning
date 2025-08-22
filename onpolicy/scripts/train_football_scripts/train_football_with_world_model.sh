#!/bin/sh
# exp param
env="Football"
scenario="academy_run_pass_and_shoot_with_keeper"
algo="rmappo" # "mappo" "ippo"
exp="world_model_test"
seed=1

# football param
num_agents=2

# train param
num_env_steps=25000000
episode_length=200

# world model param
world_model_hidden_dim=256
world_model_latent_dim=128
world_model_lr=0.001
world_model_update_freq=1
world_model_max_seq_len=10

echo "env: ${env} \t scenario: ${scenario} \t algo: ${algo}"
echo "num_agents: ${num_agents} \t num_env_steps: ${num_env_steps} \t episode_length: ${episode_length}"
echo "🌍 World Model Training Enabled"
echo "world_model_hidden_dim: ${world_model_hidden_dim} \t world_model_latent_dim: ${world_model_latent_dim}"
echo "world_model_lr: ${world_model_lr} \t world_model_update_freq: ${world_model_update_freq}"
echo "world_model_max_seq_len: ${world_model_max_seq_len}"
echo "n_rollout_threads: 50 \t ppo_epoch: 15 \t num_mini_batch: 2"

CUDA_VISIBLE_DEVICES=0 python ../train/train_football.py \
--env_name ${env} --scenario_name ${scenario} --algorithm_name ${algo} --experiment_name ${exp} --seed ${seed} \
--num_agents ${num_agents} --num_env_steps ${num_env_steps} --episode_length ${episode_length} \
--representation "simple115v2" --rewards "scoring,checkpoints" --n_rollout_threads 50 --ppo_epoch 15 --num_mini_batch 2 \
--save_interval 200000 --log_interval 200000 --use_eval --eval_interval 400000 --n_eval_rollout_threads 100 --eval_episodes 100 \
--train_world_model \
--world_model_hidden_dim ${world_model_hidden_dim} \
--world_model_latent_dim ${world_model_latent_dim} \
--world_model_lr ${world_model_lr} \
--world_model_update_freq ${world_model_update_freq} \
--world_model_max_seq_len ${world_model_max_seq_len} \
--world_model_predict_reward \
--world_model_save_freq 200000
# --user_name "yuchao" --wandb_name "xxx" 
