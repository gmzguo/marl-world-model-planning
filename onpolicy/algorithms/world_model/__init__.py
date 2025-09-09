"""
Centralized GRU-based World Model for Multi-Agent Environments

This package provides a complete implementation of a centralized world model
that can handle variable sequence lengths (1-10 states) and joint action spaces
for multi-agent reinforcement learning environments.

Main Components:
- GRUWorldModel: Core neural network model
- TrajectoryBuffer: Data collection and storage
- DataCollector: Environment interaction and data collection
- WorldModelTrainer: Training utilities
- WorldModelEvaluator: Evaluation and metrics
- WorldModelVisualizer: Visualization tools

Example Usage:
    ```python
    from onpolicy.algorithms.world_model import (
        GRUWorldModel, WorldModelTrainer, 
        GRFDataCollector, train_world_model_on_grf
    )
    
    # Quick training on Google Research Football
    model = train_world_model_on_grf(
        scenario_name="academy_run_pass_and_shoot_with_keeper",
        num_agents=2,
        num_collection_episodes=1000,
        num_training_epochs=100
    )
    
    # Custom training
    model = GRUWorldModel(
        obs_dim=115,  # GRF Simple115v2
        action_dim=1,  # Discrete actions
        num_agents=2,
        hidden_dim=256,
        latent_dim=128
    )
    
    trainer = WorldModelTrainer(model)
    collector = GRFDataCollector(num_agents=2)
    
    # Collect data and train
    collector.collect_episodes(1000)
    dataloader = collector.create_dataloader(batch_size=32)
    
    for batch in dataloader:
        losses = trainer.train_step(
            states=batch['states'],
            actions=batch['actions'],
            next_states=batch['next_states'],
            rewards=batch['rewards'],
            dones=batch['dones']
        )
    ```
"""

from .gru_world_model import GRUWorldModel, WorldModelTrainer
from .data_collector import (
    TrajectoryBuffer, 
    DataCollector, 
    WorldModelDataset, 
    collate_variable_length
)
from .grf_integration import (
    GRFDataCollector, 
    GRFObservationProcessor,
    train_world_model_on_grf,
    evaluate_world_model
)
# Optional visualization imports (requires matplotlib)
try:
    from .visualization import (
        WorldModelEvaluator,
        WorldModelVisualizer,
        generate_evaluation_report
    )
    _HAS_VISUALIZATION = True
except ImportError:
    _HAS_VISUALIZATION = False
    # Create dummy classes for missing dependencies
    class WorldModelEvaluator:
        def __init__(self, *args, **kwargs):
            raise ImportError("WorldModelEvaluator requires matplotlib. Install with: pip install matplotlib")
    
    class WorldModelVisualizer:
        def __init__(self, *args, **kwargs):
            raise ImportError("WorldModelVisualizer requires matplotlib. Install with: pip install matplotlib")
    
    def generate_evaluation_report(*args, **kwargs):
        raise ImportError("generate_evaluation_report requires matplotlib. Install with: pip install matplotlib")
from .mappo_integration import (
    MAPPOWorldModelAdapter,
    add_world_model_to_mappo_args
)
from .centralized_world_model_replay_buffer import (
    Episode,
    CentralizedWorldModelReplayBuffer,
    WorldModelDataset as WMReplayBufferDataset,
    WorldModelDataLoader,
    world_model_collate_fn,
    create_world_model_dataloader
)

__version__ = "1.0.0"

__all__ = [
    # Core model
    "GRUWorldModel",
    "WorldModelTrainer",

    # Original data collection
    "TrajectoryBuffer",
    "DataCollector",
    "WorldModelDataset",
    "collate_variable_length",

    # New centralized replay buffer for off-policy training
    "Episode",
    "CentralizedWorldModelReplayBuffer",
    "WMReplayBufferDataset",  # Renamed to avoid conflict
    "WorldModelDataLoader",
    "world_model_collate_fn",
    "create_world_model_dataloader",

    # GRF integration
    "GRFDataCollector",
    "GRFObservationProcessor",
    "train_world_model_on_grf",
    "evaluate_world_model",

    # Evaluation and visualization
    "WorldModelEvaluator",
    "WorldModelVisualizer",
    "generate_evaluation_report",

    # MAPPO integration
    "MAPPOWorldModelAdapter",
    "add_world_model_to_mappo_args"
]
