env="SMACv2"
map="10gen_protoss"
algo="rmappo"
units="5v5"
heads=1
lr=5e-4
exp="attention_encoding_lr${lr}_heads${heads}"

seed=0

echo "env is ${env}, map is ${map}, algo is ${algo}, exp is ${exp}, max seed is ${seed_max}"
echo "seed is ${seed}:"
CUDA_VISIBLE_DEVICES=$seed python ../train/train_smac.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
    --map_name ${map} --seed ${seed} --units ${units} --n_training_threads 1 --n_rollout_threads 8 --num_mini_batch 1 --episode_length 200 \
    --num_env_steps 10000000 --ppo_epoch 5 --use_value_active_masks --use_eval --eval_episodes 32 --attention_obs_encoding --lr ${lr} --attention_num_heads ${heads}
