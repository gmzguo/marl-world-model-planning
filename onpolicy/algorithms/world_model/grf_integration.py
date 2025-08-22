"""
Google Research Football Integration for World Model Training

This module provides:
1. GRF-specific data collection and preprocessing
2. Action space handling for football environments
3. Observation processing for Simple115v2 representation
4. Training script for world model on GRF data
"""

import torch
import numpy as np
import gfootball.env as football_env
from typing import Dict, List, Tuple, Optional
import argparse
import os
import time
import wandb
from collections import defaultdict

from .gru_world_model import GRUWorldModel, WorldModelTrainer
from .data_collector import TrajectoryBuffer, DataCollector


class GRFObservationProcessor:
    """
    Processes GRF observations for world model training.
    Handles Simple115v2 representation specifically.
    """
    
    def __init__(self, num_agents: int = 2):
        self.num_agents = num_agents
        self.obs_dim = 115  # Simple115v2 observation dimension
        
    def process_observation(self, obs) -> np.ndarray:
        """
        Process raw GRF observation to standardized format.
        
        Args:
            obs: Raw observation from GRF environment
            
        Returns:
            Processed observation as numpy array
        """
        if isinstance(obs, list):
            # Multi-agent case - use first agent's observation as global state
            # In GRF, agents typically have similar observations
            obs = obs[0]
        
        if isinstance(obs, np.ndarray):
            return obs.astype(np.float32)
        else:
            return np.array(obs, dtype=np.float32)
    
    def process_action(self, action) -> np.ndarray:
        """
        Process action to standardized format.
        
        Args:
            action: Action from policy or random sampling
            
        Returns:
            Processed action as numpy array
        """
        if isinstance(action, list):
            action = np.array(action)
        
        # Ensure action is in correct shape for multi-agent
        if len(action.shape) == 0:
            action = np.array([action] * self.num_agents)
        elif len(action) != self.num_agents:
            # Repeat action for all agents if single action provided
            if len(action) == 1:
                action = np.repeat(action, self.num_agents)
            else:
                # Take first num_agents actions
                action = action[:self.num_agents]
        
        return action.astype(np.float32)


class GRFDataCollector(DataCollector):
    """
    Specialized data collector for Google Research Football.
    """
    
    def __init__(
        self,
        scenario_name: str = "academy_run_pass_and_shoot_with_keeper",
        num_agents: int = 2,
        representation: str = "simple115v2",
        rewards: str = "scoring,checkpoints",
        **kwargs
    ):
        # Create GRF environment
        env = football_env.create_environment(
            env_name=scenario_name,
            representation=representation,
            number_of_left_players=num_agents,
            number_of_right_players=0,  # Can be adjusted
            rewards=rewards,
            write_goal_dumps=False,
            write_full_episode_dumps=False,
            render=False
        )
        
        # Create trajectory buffer
        obs_dim = 115  # Simple115v2 dimension
        action_dim = 1   # Discrete actions in GRF (0-18)
        
        trajectory_buffer = TrajectoryBuffer(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=num_agents,
            **kwargs
        )
        
        # Initialize observation processor
        self.obs_processor = GRFObservationProcessor(num_agents)
        
        super().__init__(
            env=env,
            trajectory_buffer=trajectory_buffer,
            collect_random=True  # Start with random collection
        )
    
    def collect_episode(self, render: bool = False) -> Tuple[float, int]:
        """
        Collect one episode of GRF data.
        """
        obs = self.env.reset()
        obs = self.obs_processor.process_observation(obs)
        
        self.buffer.start_episode()
        total_reward = 0
        episode_length = 0
        
        while True:
            if render:
                self.env.render()
            
            # Generate random actions (0-18 for each agent)
            action = np.random.randint(0, 19, size=self.buffer.num_agents)
            action = self.obs_processor.process_action(action)
            
            # Step environment
            next_obs, reward, done, info = self.env.step(action)
            next_obs = self.obs_processor.process_observation(next_obs)
            
            # Process reward
            if isinstance(reward, list):
                reward = np.array(reward)
            else:
                reward = np.array([reward] * self.buffer.num_agents)
            
            # Add to buffer
            self.buffer.add_step(obs, action, reward, done)
            
            total_reward += np.sum(reward)
            episode_length += 1
            obs = next_obs
            
            if done:
                break
        
        self.buffer.end_episode()
        return total_reward, episode_length


def train_world_model_on_grf(
    scenario_name: str = "academy_run_pass_and_shoot_with_keeper",
    num_agents: int = 2,
    num_collection_episodes: int = 1000,
    num_training_epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_dim: int = 256,
    latent_dim: int = 128,
    seq_len_range: Tuple[int, int] = (1, 10),
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "./world_model_checkpoints",
    use_wandb: bool = True,
    wandb_project: str = "world_model_grf",
    wandb_run_name: Optional[str] = None
) -> GRUWorldModel:
    """
    Complete training pipeline for world model on GRF.
    
    Args:
        scenario_name: GRF scenario to use
        num_agents: Number of agents
        num_collection_episodes: Number of episodes to collect for training
        num_training_epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for optimizer
        hidden_dim: Hidden dimension for GRU
        latent_dim: Latent dimension for encoders
        seq_len_range: Range of sequence lengths for training
        device: Device to use for training
        save_dir: Directory to save checkpoints
        use_wandb: Whether to use wandb for logging
        wandb_project: Wandb project name
        wandb_run_name: Wandb run name
        
    Returns:
        Trained world model
    """
    
    # Initialize wandb
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "scenario_name": scenario_name,
                "num_agents": num_agents,
                "num_collection_episodes": num_collection_episodes,
                "num_training_epochs": num_training_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "hidden_dim": hidden_dim,
                "latent_dim": latent_dim,
                "seq_len_range": seq_len_range,
                "device": device
            }
        )
    
    print(f"Training world model on GRF scenario: {scenario_name}")
    print(f"Device: {device}")
    
    # Create data collector
    print("Creating data collector...")
    collector = GRFDataCollector(
        scenario_name=scenario_name,
        num_agents=num_agents,
        max_buffer_size=num_collection_episodes,
        normalize_obs=True,
        normalize_rewards=True
    )
    
    # Collect training data
    print(f"Collecting {num_collection_episodes} episodes...")
    start_time = time.time()
    stats = collector.collect_episodes(
        num_episodes=num_collection_episodes,
        verbose=True
    )
    collection_time = time.time() - start_time
    
    print(f"Data collection completed in {collection_time:.2f}s")
    print(f"Collected {stats['total_steps']} steps across {stats['num_episodes']} episodes")
    print(f"Mean episode reward: {stats['mean_episode_reward']:.2f}")
    print(f"Mean episode length: {stats['mean_episode_length']:.1f}")
    
    if use_wandb:
        wandb.log({
            "collection_time": collection_time,
            "total_steps_collected": stats['total_steps'],
            "mean_episode_reward": stats['mean_episode_reward'],
            "mean_episode_length": stats['mean_episode_length']
        })
    
    # Create world model
    print("Creating world model...")
    model = GRUWorldModel(
        obs_dim=115,  # Simple115v2
        action_dim=1,  # Discrete actions
        num_agents=num_agents,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        max_seq_len=seq_len_range[1],
        predict_reward=True,
        predict_done=True,
        device=device
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
    trainer = WorldModelTrainer(
        model=model,
        learning_rate=learning_rate,
        weight_decay=1e-5,
        grad_clip=1.0
    )
    
    # Create data loader
    print("Creating data loader...")
    dataloader = collector.create_dataloader(
        batch_size=batch_size,
        seq_len_range=seq_len_range,
        overlap_ratio=0.5,
        shuffle=True,
        num_workers=4
    )
    
    print(f"Training dataset size: {len(dataloader.dataset)}")
    
    # Training loop
    print("Starting training...")
    os.makedirs(save_dir, exist_ok=True)
    
    best_loss = float('inf')
    train_losses = defaultdict(list)
    
    for epoch in range(num_training_epochs):
        epoch_start_time = time.time()
        epoch_losses = defaultdict(list)
        
        model.train()
        for batch_idx, batch in enumerate(dataloader):
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Training step
            losses = trainer.train_step(
                states=batch['states'],
                actions=batch['actions'],
                next_states=batch['next_states'],
                rewards=batch['rewards'],
                dones=batch['dones'],
                mask=batch['mask']
            )
            
            # Accumulate losses
            for key, value in losses.items():
                epoch_losses[key].append(value)
            
            # Log batch losses
            if use_wandb and batch_idx % 50 == 0:
                log_dict = {f"batch_{key}": value for key, value in losses.items()}
                log_dict["epoch"] = epoch
                log_dict["batch"] = batch_idx
                wandb.log(log_dict)
        
        # Compute epoch averages
        epoch_avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
        epoch_time = time.time() - epoch_start_time
        
        # Save losses
        for key, value in epoch_avg_losses.items():
            train_losses[key].append(value)
        
        # Print progress
        print(f"Epoch {epoch + 1}/{num_training_epochs} ({epoch_time:.2f}s)")
        print(f"  Total Loss: {epoch_avg_losses['total_loss']:.6f}")
        print(f"  State Loss: {epoch_avg_losses['state_loss']:.6f}")
        if 'reward_loss' in epoch_avg_losses:
            print(f"  Reward Loss: {epoch_avg_losses['reward_loss']:.6f}")
        if 'done_loss' in epoch_avg_losses:
            print(f"  Done Loss: {epoch_avg_losses['done_loss']:.6f}")
        
        # Log to wandb
        if use_wandb:
            log_dict = {f"epoch_{key}": value for key, value in epoch_avg_losses.items()}
            log_dict["epoch"] = epoch
            log_dict["epoch_time"] = epoch_time
            wandb.log(log_dict)
        
        # Save best model
        if epoch_avg_losses['total_loss'] < best_loss:
            best_loss = epoch_avg_losses['total_loss']
            best_checkpoint_path = os.path.join(save_dir, "best_model.pt")
            trainer.save_model(best_checkpoint_path)
            print(f"  New best model saved (loss: {best_loss:.6f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % 20 == 0:
            checkpoint_path = os.path.join(save_dir, f"model_epoch_{epoch + 1}.pt")
            trainer.save_model(checkpoint_path)
        
        # Update learning rate scheduler
        trainer.scheduler.step(epoch_avg_losses['total_loss'])
    
    print("Training completed!")
    print(f"Best loss: {best_loss:.6f}")
    
    # Final save
    final_checkpoint_path = os.path.join(save_dir, "final_model.pt")
    trainer.save_model(final_checkpoint_path)
    
    if use_wandb:
        wandb.finish()
    
    return model


def evaluate_world_model(
    model: GRUWorldModel,
    scenario_name: str = "academy_run_pass_and_shoot_with_keeper",
    num_agents: int = 2,
    num_eval_episodes: int = 100,
    rollout_length: int = 50,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Dict[str, float]:
    """
    Evaluate world model performance on GRF.
    
    Args:
        model: Trained world model
        scenario_name: GRF scenario to evaluate on
        num_agents: Number of agents
        num_eval_episodes: Number of episodes for evaluation
        rollout_length: Length of model rollouts to evaluate
        device: Device to use
        
    Returns:
        Dictionary with evaluation metrics
    """
    
    print(f"Evaluating world model on {num_eval_episodes} episodes...")
    
    # Create evaluation data collector
    eval_collector = GRFDataCollector(
        scenario_name=scenario_name,
        num_agents=num_agents,
        max_buffer_size=num_eval_episodes,
        normalize_obs=False  # Use same normalization as training
    )
    
    # Collect evaluation data
    eval_collector.collect_episodes(num_eval_episodes, verbose=False)
    
    model.eval()
    prediction_errors = []
    reward_errors = []
    
    with torch.no_grad():
        for traj in eval_collector.buffer.trajectories:
            if len(traj['observations']) < rollout_length + 1:
                continue
            
            # Get initial state and actions
            initial_state = torch.FloatTensor(traj['observations'][0]).unsqueeze(0).to(device)
            actions = torch.FloatTensor(traj['actions'][:rollout_length]).unsqueeze(0).to(device)
            
            # Ground truth trajectory
            true_states = torch.FloatTensor(traj['observations'][1:rollout_length+1]).to(device)
            true_rewards = torch.FloatTensor(traj['rewards'][:rollout_length]).to(device)
            
            # Model rollout
            rollout_result = model.rollout(initial_state, actions)
            pred_states = rollout_result['states'][0, 1:]  # Skip initial state
            
            # Compute errors
            state_error = torch.mean((pred_states - true_states) ** 2).item()
            prediction_errors.append(state_error)
            
            if 'rewards' in rollout_result:
                pred_rewards = rollout_result['rewards'][0]
                reward_error = torch.mean((pred_rewards - true_rewards) ** 2).item()
                reward_errors.append(reward_error)
    
    metrics = {
        'mean_prediction_mse': np.mean(prediction_errors),
        'std_prediction_mse': np.std(prediction_errors),
        'mean_reward_mse': np.mean(reward_errors) if reward_errors else 0.0,
        'std_reward_mse': np.std(reward_errors) if reward_errors else 0.0,
        'num_evaluated_trajectories': len(prediction_errors)
    }
    
    print("Evaluation Results:")
    print(f"  Mean Prediction MSE: {metrics['mean_prediction_mse']:.6f}")
    print(f"  Mean Reward MSE: {metrics['mean_reward_mse']:.6f}")
    print(f"  Evaluated Trajectories: {metrics['num_evaluated_trajectories']}")
    
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train World Model on Google Research Football")
    
    parser.add_argument("--scenario", type=str, default="academy_run_pass_and_shoot_with_keeper",
                       help="GRF scenario name")
    parser.add_argument("--num_agents", type=int, default=2,
                       help="Number of agents")
    parser.add_argument("--num_episodes", type=int, default=1000,
                       help="Number of episodes to collect")
    parser.add_argument("--num_epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--hidden_dim", type=int, default=256,
                       help="Hidden dimension")
    parser.add_argument("--latent_dim", type=int, default=128,
                       help="Latent dimension")
    parser.add_argument("--min_seq_len", type=int, default=1,
                       help="Minimum sequence length")
    parser.add_argument("--max_seq_len", type=int, default=10,
                       help="Maximum sequence length")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (auto, cpu, cuda)")
    parser.add_argument("--save_dir", type=str, default="./world_model_checkpoints",
                       help="Directory to save checkpoints")
    parser.add_argument("--no_wandb", action="store_true",
                       help="Disable wandb logging")
    parser.add_argument("--wandb_project", type=str, default="world_model_grf",
                       help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="Wandb run name")
    parser.add_argument("--evaluate", action="store_true",
                       help="Run evaluation after training")
    parser.add_argument("--eval_episodes", type=int, default=100,
                       help="Number of episodes for evaluation")
    parser.add_argument("--rollout_length", type=int, default=50,
                       help="Rollout length for evaluation")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Train world model
    model = train_world_model_on_grf(
        scenario_name=args.scenario,
        num_agents=args.num_agents,
        num_collection_episodes=args.num_episodes,
        num_training_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        seq_len_range=(args.min_seq_len, args.max_seq_len),
        device=device,
        save_dir=args.save_dir,
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name
    )
    
    # Evaluate if requested
    if args.evaluate:
        metrics = evaluate_world_model(
            model=model,
            scenario_name=args.scenario,
            num_agents=args.num_agents,
            num_eval_episodes=args.eval_episodes,
            rollout_length=args.rollout_length,
            device=device
        )
