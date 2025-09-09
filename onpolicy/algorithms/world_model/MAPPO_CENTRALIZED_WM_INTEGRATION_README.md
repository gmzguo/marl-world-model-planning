# MAPPO Integration with Centralized World Model

This document explains how to use the CentralizedWorldModelReplayBuffer integrated with MAPPO training.

## Overview

The centralized world model integration allows MAPPO to:

1. **Collect experience** during normal MAPPO training
2. **Train a centralized world model** using off-policy sampling
3. **Use the world model** for improved evaluation and planning
4. **Monitor world model training** alongside MAPPO metrics

## Key Components

### 1. MAPPOCentralizedWorldModelAdapter
- Integrates with MAPPO's training loop
- Uses CentralizedWorldModelReplayBuffer for off-policy sampling
- Collects experience from MAPPO batches
- Trains world model using sequence-based learning

### 2. Integration Points in MAPPO Training

The world model is integrated at three key points in the MAPPO training loop:

#### 1. Data Collection (`train_world_model_step`)
```python
# Called during PPO updates
world_model_losses = self.world_model_adapter.train_world_model_step(
    share_obs_batch, actions_batch, rewards_batch, masks_batch,
    data_chunk_length, mini_batch_size
)
```

#### 2. Counter Updates (`update_counter`)
```python
# Track update frequency
self.world_model_adapter.update_counter()
```

#### 3. Statistics Collection (`get_world_model_stats`)
```python
# Get buffer and training statistics
world_model_stats = self.world_model_adapter.get_world_model_stats()
```

## Configuration

### Basic Configuration
```python
# Enable world model training
--train_world_model

# Basic world model settings
--world_model_hidden_dim 256
--world_model_latent_dim 128
--world_model_learning_rate 1e-3
--world_model_batch_size 32
```

### Advanced Configuration
```python
# Replay buffer settings
--world_model_buffer_size 10000
--world_model_use_per
--world_model_per_alpha 0.6
--world_model_per_beta 0.4

# Training settings
--world_model_update_freq 1
--world_model_max_seq_len 10
--world_model_normalize_obs
--world_model_normalize_rewards

# Loss settings
--world_model_predict_reward
--world_model_predict_done
--world_model_reward_loss_weight 1.0
--world_model_done_loss_weight 0.1
```

## Usage Examples

### 1. Basic Training
```bash
python train_mappo_with_centralized_wm.py \
    --env_name football \
    --scenario academy_run_pass_and_shoot_with_keeper \
    --train_world_model \
    --world_model_buffer_size 5000 \
    --world_model_batch_size 64
```

### 2. Advanced Configuration
```bash
python train_mappo_with_centralized_wm.py \
    --env_name football \
    --scenario academy_run_pass_and_shoot_with_keeper \
    --train_world_model \
    --world_model_hidden_dim 512 \
    --world_model_latent_dim 256 \
    --world_model_learning_rate 5e-4 \
    --world_model_update_freq 2 \
    --world_model_max_seq_len 15 \
    --world_model_use_per \
    --world_model_normalize_obs \
    --world_model_normalize_rewards
```

## Training Flow

1. **MAPPO Training**: Normal PPO updates on environment data
2. **Experience Collection**: World model collects experience from MAPPO batches
3. **World Model Training**: Periodic training using off-policy sampling
4. **Statistics Logging**: World model losses logged alongside MAPPO metrics

## Monitoring and Logging

### World Model Losses
World model losses are automatically logged with the prefix `wm_`:
- `wm_state_loss`: State prediction loss
- `wm_reward_loss`: Reward prediction loss (if enabled)
- `wm_done_loss`: Done prediction loss (if enabled)
- `wm_total_loss`: Combined loss

### Buffer Statistics
Buffer statistics are logged periodically:
- `wm_buffer_episodes`: Number of episodes in buffer
- `wm_buffer_steps`: Total steps in buffer
- `wm_buffer_avg_episode_length`: Average episode length
- `wm_step_counter`: Training step counter
- `wm_episode_counter`: Episode counter

### Example Log Output
```
🌍 Centralized World Model initialized: obs_dim=115, action_dim=1, num_agents=2, train=True
   Buffer size: 10000, Use PER: True
   Batch size: 32, Update freq: 1

Epoch 1/100, wm_state_loss: 0.123, wm_reward_loss: 0.045, wm_total_loss: 0.168
wm_buffer_episodes: 150, wm_buffer_steps: 15000, wm_buffer_avg_episode_length: 100.0
```

## Data Collection Strategy

### Experience Collection
- **Source**: MAPPO training batches (shared observations, joint actions, rewards)
- **Format**: Converted to centralized observations and joint actions
- **Storage**: Episodes stored in CentralizedWorldModelReplayBuffer
- **Sampling**: Off-policy sampling with prioritized experience replay

### Sequence Learning
- **Sequence Length**: Variable (1 to max_seq_len)
- **Temporal Dependencies**: GRU learns patterns across timesteps
- **Batch Processing**: Efficient mini-batch training
- **Masking**: Handles variable-length sequences

## World Model Architecture

### Model Structure
```
Centralized Observation → State Encoder → GRU → State Decoder
Joint Actions → Action Encoder → GRU
Global Reward → Reward Predictor (optional)
Done Flag → Done Predictor (optional)
```

### Key Features
- **Centralized**: Single observation per timestep (global state)
- **Temporal**: GRU captures temporal dependencies
- **Multi-Agent**: Joint action representations
- **Flexible**: Optional reward/done prediction

## Evaluation Integration

The world model integrates with existing evaluation:

### Standard Evaluation
- MAPPO policy evaluation (unchanged)
- World model can be used for additional analysis

### World Model Evaluation
```python
# Get world model predictions
predictions = trainer.world_model_adapter.get_world_model_prediction(states, actions)

# Perform rollouts
rollout = trainer.world_model_adapter.rollout_world_model(initial_state, actions)
```

## Saving and Loading

### Checkpoint Structure
```
models/
├── actor.pt (MAPPO actor)
├── critic.pt (MAPPO critic)
└── world_model/
    ├── world_model.pt (world model + optimizer)
    └── replay_buffer.pkl (experience buffer)
```

### Automatic Save/Load
- World model checkpoints saved automatically with MAPPO checkpoints
- Buffer state preserved for continued training
- Compatible with existing checkpoint system

## Performance Considerations

### Memory Usage
- **Buffer Size**: Adjust `world_model_buffer_size` based on available memory
- **Batch Size**: Smaller batches reduce memory but may slow training
- **Sequence Length**: Longer sequences improve learning but use more memory

### Training Efficiency
- **Update Frequency**: More frequent updates improve learning but slow training
- **GPU Utilization**: World model training uses same device as MAPPO
- **Data Loading**: Efficient PyTorch DataLoader for sequence sampling

## Troubleshooting

### Common Issues

1. **High Memory Usage**
   ```bash
   # Reduce buffer size and batch size
   --world_model_buffer_size 5000 --world_model_batch_size 16
   ```

2. **Training Instability**
   ```bash
   # Adjust learning rate and gradient clipping
   --world_model_learning_rate 5e-4 --world_model_grad_clip 0.5
   ```

3. **Poor World Model Performance**
   ```bash
   # Increase training frequency and sequence length
   --world_model_update_freq 1 --world_model_max_seq_len 15
   ```

### Debugging Tips

1. **Monitor Losses**: Watch world model losses during training
2. **Check Buffer Stats**: Ensure buffer is filling with episodes
3. **Verify Data Flow**: Confirm experience collection is working
4. **GPU Memory**: Monitor GPU usage during training

## Advanced Usage

### Custom Experience Collection
```python
# Override experience collection in MAPPO adapter
def collect_experience(self, share_obs_batch, joint_actions_batch, rewards_batch, masks_batch, data_chunk_length):
    # Custom logic for experience collection
    pass
```

### Custom World Model Architecture
```python
# Create custom world model class
class CustomWorldModel(nn.Module):
    # Custom architecture
    pass

# Use in adapter
self.world_model = CustomWorldModel(...)
```

### Integration with Other Algorithms
The MAPPO adapter can be extended to work with other multi-agent algorithms that use similar data formats.

## Files

- `mappo_integration.py`: MAPPO adapter implementation
- `centralized_world_model_replay_buffer.py`: Replay buffer implementation
- `examples/train_mappo_with_centralized_wm.py`: Training example
- `r_mappo.py`: Modified MAPPO trainer with world model integration
