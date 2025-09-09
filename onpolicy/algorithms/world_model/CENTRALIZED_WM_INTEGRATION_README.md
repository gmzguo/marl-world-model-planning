# Centralized World Model Integration for Football Runner

This document explains how to use the new CentralizedWorldModelReplayBuffer with the existing football runner for training world models alongside MAPPO.

## Overview

The centralized world model integration allows you to:

1. **Collect off-policy data** during MAPPO training
2. **Train a centralized world model** that predicts state transitions
3. **Use the world model** for improved evaluation and planning
4. **Handle multi-agent scenarios** with joint action representations

## Key Components

### 1. CentralizedWorldModelReplayBuffer
- Stores complete episodes with centralized observations
- Supports prioritized experience replay (PER)
- Handles multi-agent joint actions
- GPU storage for efficient training

### 2. GRUWorldModel
- Predicts next states, rewards, and done flags
- Handles variable sequence lengths (1-10 steps)
- Uses centralized observations for multi-agent scenarios

### 3. WorldModelTrainer
- Manages world model training with proper loss weighting
- Includes gradient clipping and learning rate scheduling

## Integration Points

The world model is integrated into the football runner at three key points:

### 1. Initialization (`__init__`)
```python
if hasattr(self.all_args, 'use_world_model') and self.all_args.use_world_model:
    self._init_world_model_components()
```

### 2. Data Collection (`collect`)
```python
if self.world_model_buffer is not None:
    self._collect_world_model_data(step, actions_env)
```

### 3. Data Insertion (`insert`)
```python
if self.world_model_buffer is not None:
    self._insert_world_model_data(obs, rewards, dones_env, infos)
```

### 4. Training (`run`)
```python
if self.world_model_buffer is not None and len(self.world_model_buffer.episodes) > 0:
    wm_train_infos = self._train_world_model()
```

## Configuration

Add these arguments to enable and configure the world model:

```python
# Enable world model
--use_world_model

# Buffer configuration
--wm_max_buffer_size 10000
--wm_use_per
--wm_per_alpha 0.6
--wm_per_beta 0.4

# Model architecture
--wm_hidden_dim 256
--wm_latent_dim 128
--wm_num_layers 2
--wm_max_seq_len 10

# Training
--wm_batch_size 32
--wm_train_steps_per_epoch 10
--wm_learning_rate 1e-3
--wm_weight_decay 1e-5
--wm_grad_clip 1.0

# Loss weights
--wm_reward_loss_weight 1.0
--wm_done_loss_weight 0.1

# Data preprocessing
--wm_normalize_obs
--wm_normalize_rewards
--wm_predict_reward
--wm_predict_done
```

## Usage Example

### 1. Basic Training
```bash
python train_football_with_centralized_wm.py \
    --scenario academy_run_pass_and_shoot_with_keeper \
    --use_world_model \
    --wm_max_buffer_size 5000 \
    --wm_batch_size 64 \
    --num_episodes 1000
```

### 2. Advanced Configuration
```bash
python train_football_with_centralized_wm.py \
    --scenario academy_run_pass_and_shoot_with_keeper \
    --use_world_model \
    --wm_hidden_dim 512 \
    --wm_latent_dim 256 \
    --wm_learning_rate 5e-4 \
    --wm_train_steps_per_epoch 20 \
    --wm_max_seq_len 15 \
    --wm_normalize_obs \
    --wm_normalize_rewards
```

## Data Flow

1. **Collection Phase**: During MAPPO training, observations and actions are collected
2. **Storage Phase**: Data is stored in CentralizedWorldModelReplayBuffer as complete episodes
3. **Training Phase**: World model is trained on sequences sampled from the buffer
4. **Evaluation Phase**: World model can be used to simulate rollouts for evaluation

## Key Features

### Off-Policy Learning
- Collects data from MAPPO policy during training
- Enables world model to learn from diverse behaviors
- Supports evaluation with different action distributions

### Multi-Agent Support
- Uses centralized observations (global state from first agent)
- Joint action representations for all agents
- Single global reward prediction

### Efficient Training
- Prioritized experience replay for sample efficiency
- GPU storage and batching
- Variable sequence lengths for flexible training

### Evaluation Integration
- World model losses are logged alongside MAPPO losses
- Separate evaluation methods for standard vs world model-based evaluation
- Checkpoint saving includes both MAPPO and world model components

## Monitoring and Debugging

### Logging
World model losses are automatically logged with the prefix `wm_`:
- `wm_state_loss`: State prediction loss
- `wm_reward_loss`: Reward prediction loss (if enabled)
- `wm_done_loss`: Done prediction loss (if enabled)
- `wm_total_loss`: Combined loss

### Buffer Statistics
The buffer provides statistics about stored data:
```python
stats = world_model_buffer.get_stats()
print(f"Episodes: {stats['num_episodes']}")
print(f"Total steps: {stats['total_steps']}")
print(f"Avg episode length: {stats['avg_episode_length']}")
```

## Troubleshooting

### Common Issues

1. **Memory Issues**: Reduce `wm_max_buffer_size` or `wm_batch_size`
2. **Training Instability**: Adjust `wm_learning_rate` or increase `wm_grad_clip`
3. **Poor Performance**: Increase `wm_train_steps_per_epoch` or adjust loss weights

### Debugging Tips

1. Check world model losses during training
2. Monitor buffer size and episode count
3. Verify observation normalization is working
4. Ensure proper GPU memory usage

## Future Extensions

1. **Multiple Policies**: Collect data from different policies for more diverse training
2. **Curriculum Learning**: Gradually increase sequence lengths during training
3. **Model-Based RL**: Use world model for planning and policy improvement
4. **Ensemble Methods**: Train multiple world models for uncertainty estimation

## Files

- `centralized_world_model_replay_buffer.py`: Main buffer implementation
- `examples/train_football_with_centralized_wm.py`: Training script
- `examples/train_grf_world_model_off_policy.py`: Standalone world model training
- `football_runner.py`: Modified runner with world model integration
