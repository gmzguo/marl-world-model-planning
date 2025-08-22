#!/usr/bin/env python3
"""
Example script for training a world model on Google Research Football.

This script demonstrates how to:
1. Set up data collection from GRF environment
2. Train a centralized GRU-based world model
3. Evaluate the trained model
4. Generate visualizations and reports

Usage:
    python train_grf_world_model.py --scenario academy_run_pass_and_shoot_with_keeper --num_episodes 1000
"""

import os
import sys
import argparse
import torch
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from onpolicy.algorithms.world_model import (
    GRUWorldModel,
    WorldModelTrainer, 
    GRFDataCollector,
    WorldModelEvaluator,
    WorldModelVisualizer,
    generate_evaluation_report,
    train_world_model_on_grf
)


def main():
    parser = argparse.ArgumentParser(description="Train World Model on Google Research Football")
    
    # Environment settings
    parser.add_argument("--scenario", type=str, default="academy_run_pass_and_shoot_with_keeper",
                       help="GRF scenario name")
    parser.add_argument("--num_agents", type=int, default=2,
                       help="Number of agents")
    
    # Data collection settings
    parser.add_argument("--num_episodes", type=int, default=1000,
                       help="Number of episodes to collect for training")
    parser.add_argument("--test_episodes", type=int, default=200,
                       help="Number of episodes for testing")
    
    # Model settings
    parser.add_argument("--hidden_dim", type=int, default=256,
                       help="Hidden dimension for GRU")
    parser.add_argument("--latent_dim", type=int, default=128,
                       help="Latent dimension for encoders")
    parser.add_argument("--num_layers", type=int, default=2,
                       help="Number of GRU layers")
    
    # Training settings
    parser.add_argument("--num_epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--min_seq_len", type=int, default=1,
                       help="Minimum sequence length")
    parser.add_argument("--max_seq_len", type=int, default=10,
                       help="Maximum sequence length")
    
    # System settings
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (auto, cpu, cuda)")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of data loader workers")
    
    # Output settings
    parser.add_argument("--save_dir", type=str, default="./world_model_results",
                       help="Directory to save results")
    parser.add_argument("--no_wandb", action="store_true",
                       help="Disable wandb logging")
    
    # Evaluation settings
    parser.add_argument("--skip_evaluation", action="store_true",
                       help="Skip detailed evaluation")
    parser.add_argument("--rollout_lengths", nargs="+", type=int, 
                       default=[1, 5, 10, 20, 50],
                       help="Rollout lengths for evaluation")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Training World Model on GRF")
    print(f"Scenario: {args.scenario}")
    print(f"Device: {device}")
    print(f"Output directory: {args.save_dir}")
    print("-" * 50)
    
    # Create output directories
    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.save_dir, "checkpoints")
    evaluation_dir = os.path.join(args.save_dir, "evaluation")
    visualization_dir = os.path.join(args.save_dir, "visualizations")
    
    # Method 1: Using the integrated training function
    print("Training world model using integrated pipeline...")
    model = train_world_model_on_grf(
        scenario_name=args.scenario,
        num_agents=args.num_agents,
        num_collection_episodes=args.num_episodes,
        num_training_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        seq_len_range=(args.min_seq_len, args.max_seq_len),
        device=device,
        save_dir=checkpoint_dir,
        use_wandb=not args.no_wandb,
        wandb_project="world_model_grf_example"
    )
    
    if not args.skip_evaluation:
        print("\nStarting detailed evaluation...")
        
        # Create test data collector
        print("Collecting test data...")
        test_collector = GRFDataCollector(
            scenario_name=args.scenario,
            num_agents=args.num_agents,
            max_buffer_size=args.test_episodes,
            normalize_obs=True,
            normalize_rewards=True
        )
        
        # Collect test episodes
        test_stats = test_collector.collect_episodes(
            num_episodes=args.test_episodes,
            verbose=True
        )
        
        print(f"Test data collection completed:")
        print(f"  Episodes: {test_stats['num_episodes']}")
        print(f"  Total steps: {test_stats['total_steps']}")
        print(f"  Mean reward: {test_stats['mean_episode_reward']:.2f}")
        
        # Create test dataloader
        test_dataloader = test_collector.create_dataloader(
            batch_size=args.batch_size,
            seq_len_range=(args.min_seq_len, args.max_seq_len),
            shuffle=False,
            num_workers=args.num_workers
        )
        
        # Initialize evaluator and visualizer
        evaluator = WorldModelEvaluator(model, device=device)
        visualizer = WorldModelVisualizer(save_dir=visualization_dir)
        
        # Generate comprehensive evaluation report
        print("Generating evaluation report...")
        evaluation_report = generate_evaluation_report(
            evaluator=evaluator,
            visualizer=visualizer,
            test_dataloader=test_dataloader,
            save_dir=evaluation_dir
        )
        
        # Additional specific evaluations
        print("Running additional evaluations...")
        
        # Test a few sample rollouts for visualization
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(test_dataloader):
                if i >= 3:  # Just test a few batches
                    break
                    
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # Perform rollout
                initial_states = batch['states'][:1, 0]  # Take first sample, first timestep
                actions = batch['actions'][:1, :min(20, batch['actions'].shape[1])]
                
                rollout_result = model.rollout(initial_states, actions)
                
                # Get true trajectory for comparison
                true_trajectory = torch.cat([
                    batch['states'][:1, :actions.shape[1]], 
                    batch['next_states'][:1, actions.shape[1]-1:actions.shape[1]]
                ], dim=1)
                
                # Convert to numpy for visualization
                pred_traj = rollout_result['states'][0].cpu().numpy()
                true_traj = true_trajectory[0].cpu().numpy()
                
                # Plot trajectory comparison for key features
                key_features = [0, 1, 2, 10, 20]  # Ball position, player positions, etc.
                feature_names = ['Ball X', 'Ball Y', 'Player 1 X', 'Left Team Feature', 'Right Team Feature']
                
                visualizer.plot_trajectory_comparison(
                    true_trajectory=true_traj,
                    predicted_trajectory=pred_traj,
                    feature_indices=key_features,
                    feature_names=feature_names,
                    save_name=f"trajectory_comparison_sample_{i}.png"
                )
        
        print(f"Evaluation completed! Results saved to {args.save_dir}")
        print("\nEvaluation Summary:")
        single_step = evaluation_report.get('single_step_metrics', {})
        print(f"  Single-step State RMSE: {single_step.get('state_rmse_mean', 0):.6f}")
        if 'reward_rmse_mean' in single_step:
            print(f"  Single-step Reward RMSE: {single_step.get('reward_rmse_mean', 0):.6f}")
        
        rollout_metrics = evaluation_report.get('rollout_metrics', {})
        if rollout_metrics:
            print("  Multi-step RMSE:")
            for rollout_key in sorted(rollout_metrics.keys()):
                length = rollout_key.split('_')[1]
                rmse = rollout_metrics[rollout_key].get('final_rmse', 0)
                print(f"    {length} steps: {rmse:.6f}")
    
    print("\nTraining and evaluation complete!")
    print(f"Model checkpoint saved at: {checkpoint_dir}")
    if not args.skip_evaluation:
        print(f"Evaluation results saved at: {evaluation_dir}")
        print(f"Visualizations saved at: {visualization_dir}")


if __name__ == "__main__":
    main()
