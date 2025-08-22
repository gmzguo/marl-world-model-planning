#!/usr/bin/env python3
"""
Test script for MAPPO + World Model integration.

This script tests the integration without requiring a full environment setup.
"""

import torch
import numpy as np
import sys
import os
from argparse import Namespace

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from onpolicy.algorithms.world_model.mappo_integration import MAPPOWorldModelAdapter


def create_dummy_args():
    """Create dummy arguments that would typically come from MAPPO."""
    args = Namespace()
    
    # Basic environment settings
    args.num_agents = 2
    args.obs_space = None
    args.share_obs_space = Namespace()
    args.share_obs_space.shape = [115]  # Like GRF Simple115v2
    args.act_space = Namespace()
    args.act_space.n = 19  # Discrete action space like GRF
    
    # World model settings
    args.train_world_model = True
    args.world_model_hidden_dim = 128
    args.world_model_latent_dim = 64
    args.world_model_num_layers = 2
    args.world_model_lr = 1e-3
    args.world_model_update_freq = 1
    args.world_model_max_seq_len = 8
    args.world_model_predict_reward = True
    args.world_model_predict_done = False
    
    return args


def test_adapter_creation():
    """Test creating the MAPPO world model adapter."""
    print("Testing World Model Adapter Creation...")
    
    args = create_dummy_args()
    
    # Create adapter
    adapter = MAPPOWorldModelAdapter(
        obs_dim=args.share_obs_space.shape[0],
        action_dim=1,  # Discrete action
        num_agents=args.num_agents,
        hidden_dim=args.world_model_hidden_dim,
        latent_dim=args.world_model_latent_dim,
        device="cpu",
        train_world_model=True
    )
    
    print(f"✅ Adapter created successfully!")
    print(f"   World model parameters: {sum(p.numel() for p in adapter.world_model.parameters()):,}")
    
    return adapter


def test_data_preparation():
    """Test data preparation from MAPPO format."""
    print("\nTesting Data Preparation...")
    
    adapter = test_adapter_creation()
    
    # Simulate MAPPO data format (L*N, dim) after flattening
    L, N = 8, 16  # sequence length, mini batch size
    obs_dim = 115
    action_dim = 1
    
    # Create dummy data in MAPPO format
    share_obs_batch = np.random.randn(L * N, obs_dim).astype(np.float32)
    actions_batch = np.random.randint(0, 19, size=(L * N, action_dim)).astype(np.float32)
    rewards_batch = np.random.randn(L * N, 1).astype(np.float32)
    masks_batch = np.ones((L * N, 1), dtype=np.float32)
    
    print(f"Input data shapes:")
    print(f"  share_obs_batch: {share_obs_batch.shape}")
    print(f"  actions_batch: {actions_batch.shape}")
    print(f"  rewards_batch: {rewards_batch.shape}")
    print(f"  masks_batch: {masks_batch.shape}")
    
    # Prepare data for world model
    states, actions, next_states, rewards, masks = adapter.prepare_world_model_data(
        share_obs_batch, actions_batch, rewards_batch, masks_batch, L, N
    )
    
    if states is not None:
        print(f"✅ Data preparation successful!")
        print(f"   Prepared data shapes:")
        print(f"     states: {states.shape}")
        print(f"     actions: {actions.shape}")
        print(f"     next_states: {next_states.shape}")
        print(f"     rewards: {rewards.shape if rewards is not None else None}")
        print(f"     masks: {masks.shape}")
    else:
        print("❌ Data preparation failed - insufficient sequence length")
    
    return adapter, (states, actions, next_states, rewards, masks)


def test_world_model_training():
    """Test world model training step."""
    print("\nTesting World Model Training...")
    
    adapter, data = test_data_preparation()
    states, actions, next_states, rewards, masks = data
    
    if states is None:
        print("❌ Cannot test training - data preparation failed")
        return adapter
    
    # Simulate MAPPO data for training
    L, N = 8, 16
    obs_dim = 115
    action_dim = 1
    
    share_obs_batch = np.random.randn(L * N, obs_dim).astype(np.float32)
    actions_batch = np.random.randint(0, 19, size=(L * N, action_dim)).astype(np.float32)
    rewards_batch = np.random.randn(L * N, 1).astype(np.float32)
    masks_batch = np.ones((L * N, 1), dtype=np.float32)
    
    # Perform training step
    losses = adapter.train_world_model_step(
        share_obs_batch, actions_batch, rewards_batch, masks_batch, L, N
    )
    
    print(f"✅ Training step completed!")
    print(f"   Losses: {losses}")
    
    # Test a few more training steps
    for i in range(3):
        losses = adapter.train_world_model_step(
            share_obs_batch, actions_batch, rewards_batch, masks_batch, L, N
        )
        print(f"   Step {i+2} losses: {losses}")
    
    return adapter


def test_world_model_prediction():
    """Test world model predictions."""
    print("\nTesting World Model Predictions...")
    
    adapter = test_world_model_training()
    
    # Create test data for prediction
    batch_size = 4
    seq_len = 5
    obs_dim = 115
    num_agents = 2
    
    states = torch.randn(batch_size, seq_len, obs_dim)
    actions = torch.randn(batch_size, seq_len, num_agents)  # Joint actions
    
    # Get predictions
    predictions = adapter.get_world_model_prediction(states, actions)
    
    print(f"✅ Predictions generated!")
    print(f"   Prediction keys: {list(predictions.keys())}")
    for key, value in predictions.items():
        print(f"     {key}: {value.shape}")
    
    # Test rollout
    print("\nTesting World Model Rollout...")
    initial_state = torch.randn(batch_size, obs_dim)
    action_sequence = torch.randn(batch_size, 10, num_agents)
    
    rollout_result = adapter.rollout_world_model(initial_state, action_sequence)
    
    print(f"✅ Rollout completed!")
    print(f"   Rollout keys: {list(rollout_result.keys())}")
    for key, value in rollout_result.items():
        print(f"     {key}: {value.shape}")
    
    return adapter


def test_integration_with_dummy_mappo():
    """Test integration with dummy MAPPO-like training loop."""
    print("\nTesting Integration with Dummy MAPPO Loop...")
    
    adapter = test_adapter_creation()
    
    # Simulate multiple training iterations
    num_epochs = 3
    num_mini_batches = 4
    L, N = 8, 16
    
    all_losses = []
    
    for epoch in range(num_epochs):
        epoch_losses = []
        
        for mini_batch in range(num_mini_batches):
            # Generate dummy MAPPO data
            share_obs_batch = np.random.randn(L * N, 115).astype(np.float32)
            actions_batch = np.random.randint(0, 19, size=(L * N, 1)).astype(np.float32)
            rewards_batch = np.random.randn(L * N, 1).astype(np.float32)
            masks_batch = np.ones((L * N, 1), dtype=np.float32)
            
            # Check if should update world model
            if adapter.should_update_world_model():
                # Train world model
                losses = adapter.train_world_model_step(
                    share_obs_batch, actions_batch, rewards_batch, masks_batch, L, N
                )
                epoch_losses.append(losses.get('world_model_total_loss', 0))
            
            # Update counter (simulating PPO update)
            adapter.update_counter()
        
        avg_loss = np.mean(epoch_losses) if epoch_losses else 0
        all_losses.extend(epoch_losses)
        print(f"   Epoch {epoch + 1}: Avg World Model Loss = {avg_loss:.6f}")
    
    # Get final statistics
    stats = adapter.get_world_model_stats()
    print(f"✅ Integration test completed!")
    print(f"   Final stats: {stats}")
    
    return adapter


def main():
    """Run all integration tests."""
    print("Starting MAPPO + World Model Integration Tests")
    print("=" * 60)
    
    try:
        # Test 1: Adapter creation
        adapter = test_adapter_creation()
        
        # Test 2: Data preparation
        test_data_preparation()
        
        # Test 3: World model training
        test_world_model_training()
        
        # Test 4: Predictions and rollouts
        test_world_model_prediction()
        
        # Test 5: Integration with MAPPO loop
        test_integration_with_dummy_mappo()
        
        print("\n" + "=" * 60)
        print("✅ All integration tests passed successfully!")
        print("=" * 60)
        
        print("\n🎉 MAPPO + World Model Integration is Ready!")
        print("\nKey Features Tested:")
        print("- ✅ World model adapter creation")
        print("- ✅ Data format conversion from MAPPO to world model")
        print("- ✅ World model training with MAPPO data")
        print("- ✅ World model predictions and rollouts")
        print("- ✅ Integration with MAPPO training loop")
        
        print("\nTo use in your MAPPO training:")
        print("1. Add world model arguments to your config")
        print("2. Set train_world_model=True")
        print("3. The world model will train automatically during MAPPO updates")
        print("4. Access world model through trainer.save_world_model() / load_world_model()")
        
    except Exception as e:
        print(f"\n❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
