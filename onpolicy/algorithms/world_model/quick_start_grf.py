#!/usr/bin/env python3
"""
Quick start script for training a world model on Google Research Football.

This demonstrates the minimal code needed to train a world model.
"""

import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from grf_integration import train_world_model_on_grf
    import torch
    
    def main():
        print("🏈 Quick Start: Training World Model on Google Research Football")
        print("=" * 70)
        
        # Set device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Train the world model with minimal settings for testing
        model = train_world_model_on_grf(
            scenario_name="academy_run_pass_and_shoot_with_keeper",
            num_agents=2,
            num_collection_episodes=100,  # Small number for quick testing
            num_training_epochs=20,       # Small number for quick testing
            batch_size=16,
            learning_rate=1e-3,
            hidden_dim=128,               # Smaller model for quick testing
            latent_dim=64,
            seq_len_range=(2, 8),         # Shorter sequences for quick testing
            device=device,
            save_dir="./quick_world_model",
            use_wandb=False,              # Disable wandb for simple testing
        )
        
        print("\n🎉 Training completed!")
        print("Model saved to './quick_world_model/'")
        
        # Test the trained model
        print("\n🧪 Testing the trained model...")
        
        # Create a dummy input to test prediction
        import torch
        batch_size = 1
        obs_dim = 115
        num_agents = 2
        
        # Random initial state and actions
        initial_state = torch.randn(batch_size, obs_dim).to(device)
        actions = torch.randn(batch_size, 5, num_agents).to(device)
        
        # Perform rollout
        model.eval()
        with torch.no_grad():
            rollout_result = model.rollout(initial_state, actions)
        
        print(f"✅ Rollout successful!")
        print(f"   Predicted states shape: {rollout_result['states'].shape}")
        if 'rewards' in rollout_result:
            print(f"   Predicted rewards shape: {rollout_result['rewards'].shape}")
        if 'dones' in rollout_result:
            print(f"   Predicted dones shape: {rollout_result['dones'].shape}")
        
        print("\n🚀 Your world model is ready!")
        print("Next steps:")
        print("1. Train with more episodes for better accuracy")
        print("2. Evaluate on test scenarios")
        print("3. Use for model-based planning")
        print("4. Integrate with your RL agent")
        
        return model

    if __name__ == "__main__":
        main()

except ImportError as e:
    print("❌ Import Error:")
    print(f"   {e}")
    print("\nThis script requires:")
    print("1. Google Research Football (gfootball)")
    print("2. PyTorch")
    print("3. All dependencies in the environment")
    print("\nTo install:")
    print("   pip install gfootball torch numpy")
    print("\nMake sure you're in the correct conda environment!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
