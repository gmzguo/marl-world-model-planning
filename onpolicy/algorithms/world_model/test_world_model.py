#!/usr/bin/env python3
"""
Simple test script for the world model implementation.
Tests basic functionality without requiring external environments.
"""

import torch
import numpy as np
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gru_world_model import GRUWorldModel, WorldModelTrainer
from data_collector import TrajectoryBuffer, WorldModelDataset, collate_variable_length
from torch.utils.data import DataLoader


def generate_dummy_data(
    num_episodes: int = 10,
    episode_length: int = 50,
    obs_dim: int = 115,
    action_dim: int = 1,
    num_agents: int = 2
) -> TrajectoryBuffer:
    """Generate dummy data that mimics GRF trajectories."""
    
    buffer = TrajectoryBuffer(
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_agents=num_agents,
        max_buffer_size=num_episodes,
        normalize_obs=True,
        normalize_rewards=True
    )
    
    print(f"Generating {num_episodes} dummy episodes...")
    
    for episode in range(num_episodes):
        buffer.start_episode()
        
        # Initialize state (like GRF simple115v2)
        state = np.random.randn(obs_dim).astype(np.float32)
        
        for step in range(episode_length):
            # Random action for each agent
            action = np.random.randint(0, 19, size=num_agents).astype(np.float32)
            
            # Simple dynamics: next state depends on current state and action
            next_state = state + 0.1 * np.random.randn(obs_dim) + 0.05 * np.sum(action)
            next_state = next_state.astype(np.float32)
            
            # Random reward for each agent
            reward = np.random.randn(num_agents).astype(np.float32)
            
            # Random done with low probability
            done = np.random.random() < 0.02  # 2% chance of episode end
            
            buffer.add_step(state, action, reward, done)
            
            state = next_state
            
            if done:
                break
        
        buffer.end_episode()
    
    print(f"Generated {buffer.get_trajectory_count()} trajectories")
    print(f"Total steps: {buffer.get_step_count()}")
    
    return buffer


def test_model_creation():
    """Test basic model creation and forward pass."""
    print("\n" + "="*50)
    print("Testing Model Creation")
    print("="*50)
    
    # Model parameters
    obs_dim = 115
    action_dim = 1
    num_agents = 2
    batch_size = 4
    seq_len = 5
    
    # Create model
    model = GRUWorldModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_agents=num_agents,
        hidden_dim=128,
        latent_dim=64,
        num_layers=2,
        max_seq_len=10,
        predict_reward=True,
        predict_done=True
    )
    
    print(f"Model created successfully!")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    states = torch.randn(batch_size, seq_len, obs_dim)
    actions = torch.randn(batch_size, seq_len, num_agents * action_dim)
    
    with torch.no_grad():
        outputs = model(states, actions)
    
    print(f"Forward pass successful!")
    print(f"Output keys: {list(outputs.keys())}")
    print(f"Next states shape: {outputs['next_states'].shape}")
    print(f"Rewards shape: {outputs['rewards'].shape}")
    print(f"Dones shape: {outputs['dones'].shape}")
    print(f"Hidden state shape: {outputs['hidden'].shape}")
    
    return model


def test_data_collection():
    """Test data collection and dataset creation."""
    print("\n" + "="*50)
    print("Testing Data Collection")
    print("="*50)
    
    # Generate dummy data
    buffer = generate_dummy_data(
        num_episodes=20,
        episode_length=30,
        obs_dim=115,
        action_dim=1,
        num_agents=2
    )
    
    # Create dataset
    dataset = WorldModelDataset(
        buffer,
        seq_len_range=(2, 10),  # Start from 2 to avoid edge cases
        overlap_ratio=0.5
    )
    
    print(f"Dataset created with {len(dataset)} sequences")
    
    # Test data loading
    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=collate_variable_length
    )
    
    # Test one batch
    batch = next(iter(dataloader))
    print(f"Batch keys: {list(batch.keys())}")
    print(f"States shape: {batch['states'].shape}")
    print(f"Actions shape: {batch['actions'].shape}")
    print(f"Next states shape: {batch['next_states'].shape}")
    print(f"Rewards shape: {batch['rewards'].shape}")
    print(f"Dones shape: {batch['dones'].shape}")
    print(f"Mask shape: {batch['mask'].shape}")
    print(f"Sequence lengths: {batch['seq_lens']}")
    
    return buffer, dataloader


def test_training():
    """Test training loop."""
    print("\n" + "="*50)
    print("Testing Training")
    print("="*50)
    
    # Create model
    model = GRUWorldModel(
        obs_dim=115,
        action_dim=1,
        num_agents=2,
        hidden_dim=128,
        latent_dim=64,
        predict_reward=True,
        predict_done=True
    )
    
    # Create trainer
    trainer = WorldModelTrainer(model, learning_rate=1e-3)
    
    # Generate data
    buffer = generate_dummy_data(num_episodes=50, episode_length=20)
    dataset = WorldModelDataset(buffer, seq_len_range=(2, 8))
    dataloader = DataLoader(
        dataset, 
        batch_size=16, 
        shuffle=True, 
        collate_fn=collate_variable_length
    )
    
    print(f"Training on {len(dataset)} sequences...")
    
    # Training loop
    num_epochs = 5
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for batch_idx, batch in enumerate(dataloader):
            # Training step
            losses = trainer.train_step(
                states=batch['states'],
                actions=batch['actions'],
                next_states=batch['next_states'],
                rewards=batch['rewards'],
                dones=batch['dones'],
                mask=batch['mask']
            )
            
            epoch_losses.append(losses['total_loss'])
            
            if batch_idx == 0:  # Print first batch of each epoch
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}")
                print(f"  Total Loss: {losses['total_loss']:.6f}")
                print(f"  State Loss: {losses['state_loss']:.6f}")
                print(f"  Reward Loss: {losses['reward_loss']:.6f}")
                print(f"  Done Loss: {losses['done_loss']:.6f}")
        
        avg_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch+1} Average Loss: {avg_loss:.6f}")
    
    print("Training completed successfully!")
    return model, trainer


def test_rollout():
    """Test model rollout functionality."""
    print("\n" + "="*50)
    print("Testing Model Rollout")
    print("="*50)
    
    # Create and train a simple model
    model = GRUWorldModel(
        obs_dim=115,
        action_dim=1,
        num_agents=2,
        hidden_dim=64,
        latent_dim=32,
        predict_reward=True,
        predict_done=True
    )
    
    # Test rollout
    batch_size = 3
    rollout_length = 10
    
    # Initial state and actions
    initial_state = torch.randn(batch_size, 115)
    actions = torch.randn(batch_size, rollout_length, 2)  # 2 agents
    
    with torch.no_grad():
        rollout_result = model.rollout(initial_state, actions)
    
    print(f"Rollout completed!")
    print(f"States shape: {rollout_result['states'].shape}")
    print(f"Expected shape: ({batch_size}, {rollout_length + 1}, 115)")
    
    if 'rewards' in rollout_result:
        print(f"Rewards shape: {rollout_result['rewards'].shape}")
    if 'dones' in rollout_result:
        print(f"Dones shape: {rollout_result['dones'].shape}")
    
    # Test single step prediction
    single_state = torch.randn(1, 115)
    single_action = torch.randn(1, 2)
    
    next_state, reward, done, hidden = model.predict_next_state(single_state, single_action)
    
    print(f"Single step prediction:")
    print(f"  Next state shape: {next_state.shape}")
    print(f"  Reward shape: {reward.shape}")
    print(f"  Done shape: {done.shape}")
    print(f"  Hidden shape: {hidden.shape}")


def main():
    """Run all tests."""
    print("Starting World Model Tests")
    print("="*70)
    
    try:
        # Test model creation
        model = test_model_creation()
        
        # Test data collection
        buffer, dataloader = test_data_collection()
        
        # Test training
        trained_model, trainer = test_training()
        
        # Test rollout
        test_rollout()
        
        print("\n" + "="*70)
        print("All tests passed successfully! ✅")
        print("="*70)
        
        print("\nWorld Model Implementation Summary:")
        print("- ✅ Model creation and forward pass")
        print("- ✅ Data collection and dataset creation")
        print("- ✅ Training loop with multiple losses")
        print("- ✅ Multi-step rollout functionality")
        print("- ✅ Single-step prediction")
        
        print("\nThe world model is ready for use!")
        print("Next steps:")
        print("1. Test with real environments (GRF or SMACv2)")
        print("2. Run longer training with more data")
        print("3. Evaluate prediction accuracy")
        print("4. Use for model-based planning")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
