# Centralized GRU-based World Model for Multi-Agent Environments

This package provides a complete implementation of a centralized world model that can handle variable sequence lengths (1-10 states) and joint action spaces for multi-agent reinforcement learning environments. The model is designed to work with both global observations (like Google Research Football) and local observations (like SMACv2).

## Features

- **Variable Sequence Length**: Supports sequences from 1 to 10 time steps for flexible training
- **Multi-Agent Support**: Handles joint action spaces from multiple agents
- **GRU-based Architecture**: Uses GRU for temporal modeling with encoder-decoder structure
- **Environment Agnostic**: Works with different MARL environments
- **Comprehensive Evaluation**: Built-in metrics, visualization, and analysis tools
- **Easy Integration**: Ready-to-use integration with Google Research Football

## Architecture

### Core Components

1. **GRUWorldModel**: Main neural network with:
   - State encoder: Projects observations to latent space
   - Action encoder: Projects joint actions to latent space
   - GRU core: Processes temporal sequences
   - State decoder: Predicts next states
   - Optional reward and done predictors

2. **TrajectoryBuffer**: Efficient storage and management of multi-agent trajectories

3. **DataCollector**: Handles environment interaction and data collection

4. **Training & Evaluation**: Complete training pipeline with metrics and visualization

## Quick Start

### Installation

```bash
# Make sure you have the dependencies installed
pip install torch numpy matplotlib seaborn pandas wandb
# For GRF integration
pip install gfootball
```

### Basic Usage

```python
from onpolicy.algorithms.world_model import train_world_model_on_grf

# Quick training on Google Research Football
model = train_world_model_on_grf(
    scenario_name="academy_run_pass_and_shoot_with_keeper",
    num_agents=2,
    num_collection_episodes=1000,
    num_training_epochs=100,
    device="cuda"
)
```

### Custom Training

```python
from onpolicy.algorithms.world_model import (
    GRUWorldModel, WorldModelTrainer, GRFDataCollector
)

# Create model
model = GRUWorldModel(
    obs_dim=115,  # GRF Simple115v2
    action_dim=1,  # Discrete actions  
    num_agents=2,
    hidden_dim=256,
    latent_dim=128,
    max_seq_len=10,
    predict_reward=True,
    predict_done=True
)

# Create trainer
trainer = WorldModelTrainer(model, learning_rate=1e-3)

# Collect data
collector = GRFDataCollector(
    scenario_name="academy_run_pass_and_shoot_with_keeper",
    num_agents=2
)

# Collect training data
collector.collect_episodes(1000)

# Create data loader
dataloader = collector.create_dataloader(
    batch_size=32, 
    seq_len_range=(1, 10)
)

# Training loop
for epoch in range(100):
    for batch in dataloader:
        losses = trainer.train_step(
            states=batch['states'],
            actions=batch['actions'], 
            next_states=batch['next_states'],
            rewards=batch['rewards'],
            dones=batch['dones'],
            mask=batch['mask']
        )
        print(f"Epoch {epoch}, Loss: {losses['total_loss']:.6f}")
```

### Evaluation and Visualization

```python
from onpolicy.algorithms.world_model import (
    WorldModelEvaluator, WorldModelVisualizer, generate_evaluation_report
)

# Create evaluator and visualizer
evaluator = WorldModelEvaluator(model)
visualizer = WorldModelVisualizer(save_dir="./visualizations")

# Generate comprehensive evaluation report
test_dataloader = collector.create_dataloader(batch_size=32, shuffle=False)
report = generate_evaluation_report(
    evaluator=evaluator,
    visualizer=visualizer, 
    test_dataloader=test_dataloader
)

print(f"State prediction RMSE: {report['single_step_metrics']['state_rmse_mean']:.6f}")
```

## Example Scripts

### Train on Google Research Football

```bash
cd examples/
python train_grf_world_model.py \
    --scenario academy_run_pass_and_shoot_with_keeper \
    --num_agents 2 \
    --num_episodes 1000 \
    --num_epochs 100 \
    --batch_size 32 \
    --hidden_dim 256 \
    --save_dir ./results
```

### Command Line Training

```bash
python -m onpolicy.algorithms.world_model.grf_integration \
    --scenario academy_run_pass_and_shoot_with_keeper \
    --num_episodes 1000 \
    --num_epochs 100 \
    --evaluate
```

## Model Architecture Details

### Sequence Processing
- **Variable Length**: Handles sequences of 1-10 time steps
- **Padding**: Automatic padding for batch processing with attention masks
- **Overlap**: Configurable overlap between training sequences

### State Representation
- **Observation Space**: Flexible observation dimensions (tested with GRF's 115-dim)
- **Action Space**: Supports both discrete and continuous actions
- **Multi-Agent**: Joint action processing for multiple agents

### Temporal Modeling
- **GRU Core**: Multi-layer GRU for sequence modeling
- **Hidden State**: Maintains temporal dependencies across sequences
- **Encoder-Decoder**: Separate encoding and decoding for better representation learning

## Environment Integration

### Google Research Football (GRF)
- **Observation**: Simple115v2 representation (115 dimensions)
- **Actions**: Discrete action space (19 actions per agent)
- **Scenarios**: Support for all GRF academy scenarios
- **Multi-Agent**: Configurable number of agents

### SMACv2 (Future Support)
- **Local Observations**: Designed to handle partial observability
- **Action Masking**: Support for valid action masking
- **Variable Agents**: Handle environments with different agent counts

## Evaluation Metrics

### Single-Step Prediction
- **MSE/RMSE**: Mean squared/root mean squared error
- **MAE**: Mean absolute error
- **Per-dimension Analysis**: Error analysis for each observation dimension

### Multi-Step Rollouts
- **Rollout Accuracy**: Prediction quality over multiple time steps
- **Error Accumulation**: How errors compound over time
- **Consistency**: Temporal consistency of predictions

### Visualization
- **Training Curves**: Loss progression during training
- **Trajectory Comparison**: True vs predicted trajectories
- **Error Heatmaps**: Spatial-temporal error patterns
- **Rollout Performance**: Multi-step prediction quality

## Configuration Options

### Model Configuration
```python
model_config = {
    'obs_dim': 115,           # Observation dimension
    'action_dim': 1,          # Action dimension per agent
    'num_agents': 2,          # Number of agents
    'hidden_dim': 256,        # GRU hidden dimension
    'latent_dim': 128,        # Encoder latent dimension
    'num_layers': 2,          # Number of GRU layers
    'max_seq_len': 10,        # Maximum sequence length
    'predict_reward': True,   # Whether to predict rewards
    'predict_done': True,     # Whether to predict done flags
    'dropout': 0.1           # Dropout rate
}
```

### Training Configuration
```python
training_config = {
    'learning_rate': 1e-3,    # Learning rate
    'batch_size': 32,         # Batch size
    'num_epochs': 100,        # Number of epochs
    'weight_decay': 1e-5,     # Weight decay
    'grad_clip': 1.0,         # Gradient clipping
    'seq_len_range': (1, 10), # Sequence length range
    'overlap_ratio': 0.5      # Sequence overlap ratio
}
```

### Data Collection Configuration
```python
collection_config = {
    'max_buffer_size': 100000,    # Maximum trajectories in buffer
    'max_episode_length': 1000,   # Maximum episode length
    'normalize_obs': True,        # Normalize observations
    'normalize_rewards': True,    # Normalize rewards
    'exploration_noise': 0.1      # Exploration noise for data collection
}
```

## Performance Tips

1. **Sequence Length**: Start with shorter sequences (1-5) and gradually increase
2. **Batch Size**: Use larger batches for better gradient estimates
3. **Learning Rate**: Start with 1e-3 and adjust based on loss curves
4. **Data Collection**: Collect diverse trajectories for better generalization
5. **Normalization**: Always normalize observations and rewards
6. **GPU Memory**: Reduce batch size or sequence length if running out of memory

## Troubleshooting

### Common Issues

1. **NaN Losses**: Check for proper normalization and gradient clipping
2. **Poor Convergence**: Try reducing learning rate or increasing model capacity
3. **Memory Issues**: Reduce batch size or use gradient accumulation
4. **Slow Training**: Use GPU and multiple data loader workers

### Environment-Specific Issues

1. **GRF Installation**: Make sure gfootball is properly compiled
2. **Observation Format**: Check that observations are properly formatted
3. **Action Space**: Ensure action space matches model expectations

## Future Extensions

- **Attention Mechanisms**: Add attention for better long-term dependencies
- **Variational Models**: Stochastic world models for uncertainty estimation
- **Hierarchical Models**: Multi-scale temporal modeling
- **Transfer Learning**: Pre-trained models for different environments
- **Real-time Planning**: Integration with model-based RL algorithms

## Citation

If you use this world model in your research, please cite:

```bibtex
@software{centralized_gru_world_model,
  title={Centralized GRU-based World Model for Multi-Agent Environments},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo/world-model}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.
