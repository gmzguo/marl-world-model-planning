"""
Integration module for Stochastic World Model with MAPPO training.

This module provides utilities to train the stochastic world model using the same data
that MAPPO uses, with proper format conversion and integration.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
import time

from onpolicy.algorithms.world_model.stochastic_world_model import StochasticWorldModel, StochasticWorldModelTrainer


class StochasticMAPPOWorldModelAdapter:
    """
    Adapter to integrate stochastic world model training with MAPPO.
    Handles data format conversion and training logistics.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        stochastic_dim: int = 32,
        num_layers: int = 2,
        learning_rate: float = 1e-3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        train_world_model: bool = True,
        world_model_update_freq: int = 1,
        max_seq_len: int = 10,
        predict_reward: bool = True,
        predict_done: bool = False,
        reward_loss_weight: float = 1.0,
        done_loss_weight: float = 0.1,
        beta: float = 1.0,
        beta_schedule: str = "constant",
        beta_max: float = 1.0,
        beta_min: float = 0.0,
        num_samples_inference: int = 10,
        use_reward_norm: bool = True,
        reward_norm_beta: float = 0.99999,
        normalize_obs: bool = True,
        normalize_rewards: bool = True
    ):
        """
        Initialize the stochastic world model adapter.
        
        Args:
            obs_dim: Observation dimension
            action_dim: Action dimension per agent
            num_agents: Number of agents
            hidden_dim: Hidden dimension for networks
            latent_dim: Deterministic latent dimension
            stochastic_dim: Stochastic latent dimension
            num_layers: Number of GRU layers
            learning_rate: Learning rate
            device: Device to use
            train_world_model: Whether to train world model
            world_model_update_freq: Update frequency
            max_seq_len: Maximum sequence length
            predict_reward: Whether to predict rewards
            predict_done: Whether to predict done flags
            reward_loss_weight: Weight for reward loss
            done_loss_weight: Weight for done loss
            beta: Initial KL divergence weight
            beta_schedule: Beta scheduling strategy
            beta_max: Maximum beta value
            beta_min: Minimum beta value
            num_samples_inference: Number of samples for inference
            use_reward_norm: Whether to use reward normalization
            reward_norm_beta: Beta parameter for reward normalization
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.device = device
        self.train_world_model = train_world_model
        self.world_model_update_freq = world_model_update_freq
        self.max_seq_len = max_seq_len
        self.num_samples_inference = num_samples_inference
        self.normalize_obs = normalize_obs
        self.normalize_rewards = normalize_rewards
        
        # Update counter
        self.update_count = 0
        
        # Normalization statistics (for observations - rewards handled by world model internally)
        self.obs_mean = None
        self.obs_std = None
        
        if not self.train_world_model:
            self.world_model = None
            self.world_model_trainer = None
            return
        
        # Create stochastic world model
        self.world_model = StochasticWorldModel(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            stochastic_dim=stochastic_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            predict_reward=predict_reward,
            predict_done=predict_done,
            beta=beta,
            reward_loss_weight=reward_loss_weight,
            done_loss_weight=done_loss_weight,
            use_reward_norm=use_reward_norm,
            reward_norm_beta=reward_norm_beta,
            device=device
        ).to(device)
        
        # Create trainer
        self.world_model_trainer = StochasticWorldModelTrainer(
            model=self.world_model,
            learning_rate=learning_rate,
            weight_decay=1e-5,
            grad_clip=1.0,
            beta_schedule=beta_schedule,
            beta_max=beta_max,
            beta_min=beta_min
        )
        
        # Training statistics
        self.world_model_losses = []
        self.training_time = 0.0
        
    def update_normalization_stats(self, obs_batch: np.ndarray):
        """Update normalization statistics with new batch of data."""
        if self.normalize_obs:
            obs_flat = obs_batch.reshape(-1, obs_batch.shape[-1])
            if self.obs_mean is None:
                self.obs_mean = np.mean(obs_flat, axis=0)
                self.obs_std = np.std(obs_flat, axis=0) + 1e-8
            else:
                # Running average
                alpha = 0.01  # Update rate
                batch_mean = np.mean(obs_flat, axis=0)
                batch_std = np.std(obs_flat, axis=0) + 1e-8
                self.obs_mean = (1 - alpha) * self.obs_mean + alpha * batch_mean
                self.obs_std = (1 - alpha) * self.obs_std + alpha * batch_std

    def normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observation using running statistics."""
        if not self.normalize_obs or self.obs_mean is None:
            return obs
        return (obs - self.obs_mean) / self.obs_std

    def denormalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Denormalize observation."""
        if not self.normalize_obs or self.obs_mean is None:
            return obs
        return obs * self.obs_std + self.obs_mean
        
    def should_update_world_model(self) -> bool:
        """Check if world model should be updated this step."""
        return (self.train_world_model and 
                self.update_count % self.world_model_update_freq == 0)
    
    def prepare_world_model_data(
        self,
        share_obs_batch: np.ndarray,
        actions_batch: np.ndarray,
        rewards_batch: np.ndarray,
        masks_batch: np.ndarray,
        data_chunk_length: int,
        mini_batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Prepare data from MAPPO format for stochastic world model training.
        
        Args:
            share_obs_batch: (L*N, obs_dim) - flattened shared observations
            actions_batch: (L*N, action_dim) - flattened actions
            rewards_batch: (L*N, 1) - flattened rewards
            masks_batch: (L*N, 1) - flattened masks
            data_chunk_length: Length of sequence chunks (L)
            mini_batch_size: Mini batch size (N)
            
        Returns:
            Tuple of (states, actions, next_states, rewards, masks) for world model
        """
        L, N = data_chunk_length, mini_batch_size
        
        # Reshape from (L*N, dim) back to (L, N, dim) format
        states = share_obs_batch.reshape(L, N, -1)
        actions = actions_batch.reshape(L, N, -1)
        rewards = rewards_batch.reshape(L, N, -1)
        masks = masks_batch.reshape(L, N, -1)
        
        if L <= 1:
            # Not enough sequence length for world model training
            return None, None, None, None, None
        
        # Transpose to (N, L, dim) format
        states = states.transpose(1, 0, 2)
        actions = actions.transpose(1, 0, 2)
        rewards = rewards.transpose(1, 0, 2)
        masks = masks.transpose(1, 0, 2)
        
        # Update normalization statistics if enabled
        self.update_normalization_stats(states)
        
        # Extract sequences for world model
        current_states = states[:, :-1, :]
        next_states = states[:, 1:, :]
        action_sequences = actions[:, :-1, :]
        
        # Apply normalization to observations
        if self.normalize_obs:
            current_states = self.normalize_observation(current_states)
            next_states = self.normalize_observation(next_states)
        
        # Handle rewards and dones (rewards are normalized internally by stochastic world model)
        if self.world_model.predict_reward:
            reward_sequences = rewards[:, :-1, :]
        else:
            reward_sequences = None
            
        if self.world_model.predict_done:
            # Use masks to create done flags (1 - next_mask)
            # When mask is 0, it means episode ended, so done should be 1
            next_masks = masks[:, 1:, :]  # (N, L-1, 1)
            done_sequences = 1.0 - next_masks
        else:
            done_sequences = None
        
        # Handle action format - ensure it's (N, L-1, num_agents * action_dim)
        if action_sequences.shape[-1] == self.action_dim:
            # Single agent action, replicate for all agents
            action_sequences = np.repeat(action_sequences, self.num_agents, axis=-1)
        elif action_sequences.shape[-1] == self.num_agents * self.action_dim:
            # Already in correct format
            pass
        else:
            # Assume actions are already properly formatted
            pass
        
        # Create mask for valid sequences
        sequence_masks = masks[:, :-1, 0]  # (N, L-1)
        
        # Convert to tensors
        current_states = torch.FloatTensor(current_states).to(self.device)
        action_sequences = torch.FloatTensor(action_sequences).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        sequence_masks = torch.FloatTensor(sequence_masks).to(self.device)
        
        if reward_sequences is not None:
            reward_sequences = torch.FloatTensor(reward_sequences).to(self.device)
            
        if done_sequences is not None:
            done_sequences = torch.FloatTensor(done_sequences).to(self.device)
        
        return current_states, action_sequences, next_states, reward_sequences, done_sequences, sequence_masks
    
    def train_world_model_step(
        self,
        share_obs_batch: np.ndarray,
        actions_batch: np.ndarray,
        rewards_batch: np.ndarray,
        masks_batch: np.ndarray,
        data_chunk_length: int,
        mini_batch_size: int
    ) -> Dict[str, float]:
        """
        Perform one stochastic world model training step using MAPPO data.
        
        Args:
            share_obs_batch: Shared observations from MAPPO
            actions_batch: Actions from MAPPO
            rewards_batch: Rewards from MAPPO
            masks_batch: Masks from MAPPO
            data_chunk_length: Sequence length
            mini_batch_size: Batch size
            
        Returns:
            Dictionary with training losses
        """
        if not self.train_world_model:
            return {}
        
        start_time = time.time()
        
        # Prepare data
        states, actions, next_states, rewards, dones, masks = self.prepare_world_model_data(
            share_obs_batch, actions_batch, rewards_batch, masks_batch,
            data_chunk_length, mini_batch_size
        )
        
        if states is None:
            # Not enough data for training
            return {"world_model_skipped": 1.0}
        
        # Train stochastic world model
        losses = self.world_model_trainer.train_step(
            states=states,
            actions=actions,
            next_states=next_states,
            rewards=rewards,
            dones=dones,
            mask=masks,
            hidden=None
        )
        
        # Update statistics
        self.world_model_losses.append(losses['total_loss'])
        self.training_time += time.time() - start_time
        
        # Add prefix to distinguish from MAPPO losses
        world_model_losses = {f"world_model_{k}": v for k, v in losses.items()}
        world_model_losses["world_model_training_time"] = time.time() - start_time
        
        return world_model_losses
    
    def update_counter(self):
        """Increment the update counter."""
        self.update_count += 1
    
    def get_world_model_stats(self) -> Dict[str, float]:
        """Get world model training statistics."""
        if not self.train_world_model or len(self.world_model_losses) == 0:
            return {}
        
        return {
            "world_model_avg_loss": np.mean(self.world_model_losses[-100:]),
            "world_model_total_updates": len(self.world_model_losses),
            "world_model_total_training_time": self.training_time
        }
    
    def save_world_model(self, filepath: str):
        """Save world model checkpoint."""
        if self.train_world_model and self.world_model_trainer is not None:
            self.world_model_trainer.save_model(filepath)
    
    def load_world_model(self, filepath: str):
        """Load world model checkpoint."""
        if self.train_world_model and self.world_model_trainer is not None:
            self.world_model_trainer.load_model(filepath)
    
    def get_world_model_prediction(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Get stochastic world model predictions for given states and actions.
        
        Args:
            states: (batch_size, seq_len, obs_dim)
            actions: (batch_size, seq_len, num_agents * action_dim)
            num_samples: Number of samples (default: self.num_samples_inference)
            
        Returns:
            Dictionary with predictions
        """
        if not self.train_world_model:
            return {}
        
        if num_samples is None:
            num_samples = self.num_samples_inference
        
        self.world_model.eval()
        with torch.no_grad():
            predictions = self.world_model(states, actions, num_samples=num_samples)
        
        return predictions
    
    def sample_multiple_outcomes(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Sample multiple possible outcomes for the same state-action pair.
        Essential for Q-value computation under uncertainty.
        
        Args:
            state: (batch_size, obs_dim) 
            action: (batch_size, num_agents * action_dim)
            num_samples: Number of outcome samples
            
        Returns:
            Dictionary with sampled outcomes
            - next_states: (num_samples, batch_size, obs_dim)
            - rewards: (num_samples, batch_size, 1) if predicting rewards
            - dones: (num_samples, batch_size, 1) if predicting dones
        """
        if not self.train_world_model:
            return {}
        
        if num_samples is None:
            num_samples = self.num_samples_inference
        
        self.world_model.eval()
        with torch.no_grad():
            next_states, rewards, dones, hidden = self.world_model.predict_next_state(
                state, action, num_samples=num_samples
            )
        
        result = {
            'next_states': next_states,
            'hidden': hidden
        }
        
        if rewards is not None:
            # Rewards are already denormalized in predict_next_state
            result['rewards'] = rewards
        if dones is not None:
            result['dones'] = dones
        
        return result
    
    def rollout_world_model(
        self,
        initial_state: torch.Tensor,
        actions: torch.Tensor,
        num_samples: int = None
    ) -> Dict[str, torch.Tensor]:
        """
        Perform multi-step rollout with stochastic world model.
        
        Args:
            initial_state: (batch_size, obs_dim)
            actions: (batch_size, rollout_length, num_agents * action_dim)
            num_samples: Number of stochastic samples per step
            
        Returns:
            Dictionary with rollout results including uncertainty estimates
        """
        if not self.train_world_model:
            return {}
        
        if num_samples is None:
            num_samples = self.num_samples_inference
        
        batch_size, rollout_length, _ = actions.shape
        device = initial_state.device
        
        # Initialize containers
        states_samples = []  # Will store (num_samples, batch_size, obs_dim) for each step
        rewards_samples = [] if self.world_model.predict_reward else None
        dones_samples = [] if self.world_model.predict_done else None
        
        current_state = initial_state
        current_hidden = None
        
        self.world_model.eval()
        with torch.no_grad():
            for t in range(rollout_length):
                action = actions[:, t]  # (batch_size, num_agents * action_dim)
                
                # Sample multiple outcomes
                outcomes = self.sample_multiple_outcomes(
                    current_state, action, num_samples
                )
                
                next_states = outcomes['next_states']  # (num_samples, batch_size, obs_dim)
                states_samples.append(next_states)
                
                if rewards_samples is not None and 'rewards' in outcomes:
                    rewards_samples.append(outcomes['rewards'])
                if dones_samples is not None and 'dones' in outcomes:
                    dones_samples.append(outcomes['dones'])
                
                # For next iteration, use mean of samples as current state
                current_state = next_states.mean(dim=0)  # (batch_size, obs_dim)
                current_hidden = outcomes['hidden']
        
        # Stack results
        result = {
            'states': torch.stack(states_samples, dim=2),  # (num_samples, batch_size, rollout_length, obs_dim)
            'hidden': current_hidden
        }
        
        if rewards_samples is not None:
            result['rewards'] = torch.stack(rewards_samples, dim=2)
        if dones_samples is not None:
            result['dones'] = torch.stack(dones_samples, dim=2)
        
        # Add uncertainty estimates
        states_tensor = result['states']
        result['states_mean'] = states_tensor.mean(dim=0)  # (batch_size, rollout_length, obs_dim)
        result['states_std'] = states_tensor.std(dim=0)    # (batch_size, rollout_length, obs_dim)
        
        if 'rewards' in result:
            rewards_tensor = result['rewards']
            # Denormalize rewards for policy use
            if self.world_model.reward_norm is not None:
                rewards_tensor = self.world_model.denormalize_rewards(rewards_tensor)
                result['rewards'] = rewards_tensor
            
            result['rewards_mean'] = rewards_tensor.mean(dim=0)
            result['rewards_std'] = rewards_tensor.std(dim=0)
        
        return result


def add_stochastic_world_model_to_mappo_args(args):
    """
    Add stochastic world model related arguments to MAPPO args.
    Call this function to extend the argument parser.
    """
    # Basic world model settings
    args.train_world_model = getattr(args, 'train_world_model', True)
    args.world_model_hidden_dim = getattr(args, 'world_model_hidden_dim', 256)
    args.world_model_latent_dim = getattr(args, 'world_model_latent_dim', 128)
    args.world_model_stochastic_dim = getattr(args, 'world_model_stochastic_dim', 32)
    args.world_model_num_layers = getattr(args, 'world_model_num_layers', 2)
    args.world_model_lr = getattr(args, 'world_model_lr', 1e-3)
    args.world_model_update_freq = getattr(args, 'world_model_update_freq', 1)
    args.world_model_max_seq_len = getattr(args, 'world_model_max_seq_len', 10)
    args.world_model_predict_reward = getattr(args, 'world_model_predict_reward', True)
    args.world_model_predict_done = getattr(args, 'world_model_predict_done', False)
    args.world_model_reward_loss_weight = getattr(args, 'world_model_reward_loss_weight', 1.0)
    args.world_model_done_loss_weight = getattr(args, 'world_model_done_loss_weight', 0.1)
    
    # Stochastic-specific settings
    args.world_model_beta = getattr(args, 'world_model_beta', 1.0)
    args.world_model_beta_schedule = getattr(args, 'world_model_beta_schedule', 'constant')
    args.world_model_beta_max = getattr(args, 'world_model_beta_max', 1.0)
    args.world_model_beta_min = getattr(args, 'world_model_beta_min', 0.0)
    args.world_model_num_samples_inference = getattr(args, 'world_model_num_samples_inference', 10)
    
    # Reward normalization settings
    args.world_model_use_reward_norm = getattr(args, 'world_model_use_reward_norm', True)
    args.world_model_reward_norm_beta = getattr(args, 'world_model_reward_norm_beta', 0.99999)
    
    return args
