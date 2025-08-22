"""
Integration module for World Model with MAPPO training.

This module provides utilities to train the world model using the same data
that MAPPO uses, with proper format conversion and integration.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
import time

from .gru_world_model import GRUWorldModel, WorldModelTrainer


class MAPPOWorldModelAdapter:
    """
    Adapter to integrate world model training with MAPPO.
    Handles data format conversion and training logistics.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        num_layers: int = 2,
        learning_rate: float = 1e-3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        train_world_model: bool = True,
        world_model_update_freq: int = 1,
        max_seq_len: int = 10,
        predict_reward: bool = True,
        predict_done: bool = False  # Usually False for MAPPO since episodes are fixed length
    ):
        """
        Initialize the world model adapter.
        
        Args:
            obs_dim: Observation dimension (shared observation from MAPPO)
            action_dim: Action dimension per agent
            num_agents: Number of agents
            hidden_dim: Hidden dimension for GRU
            latent_dim: Latent dimension for encoders
            num_layers: Number of GRU layers
            learning_rate: Learning rate for world model
            device: Device to use
            train_world_model: Whether to train world model
            world_model_update_freq: How often to update world model (every N PPO updates)
            max_seq_len: Maximum sequence length for world model
            predict_reward: Whether to predict rewards
            predict_done: Whether to predict done flags
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.device = device
        self.train_world_model = train_world_model
        self.world_model_update_freq = world_model_update_freq
        self.max_seq_len = max_seq_len
        
        # Update counter
        self.update_count = 0
        
        if not self.train_world_model:
            self.world_model = None
            self.world_model_trainer = None
            return
        
        # Create world model
        self.world_model = GRUWorldModel(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            predict_reward=predict_reward,
            predict_done=predict_done,
            device=device
        ).to(device)
        
        # Create trainer
        self.world_model_trainer = WorldModelTrainer(
            model=self.world_model,
            learning_rate=learning_rate,
            weight_decay=1e-5,
            grad_clip=1.0
        )
        
        # Training statistics
        self.world_model_losses = []
        self.training_time = 0.0
    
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
        Prepare data from MAPPO format for world model training.
        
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
        states = share_obs_batch.reshape(L, N, -1)  # (L, N, obs_dim)
        actions = actions_batch.reshape(L, N, -1)   # (L, N, action_dim)
        rewards = rewards_batch.reshape(L, N, -1)   # (L, N, 1)
        masks = masks_batch.reshape(L, N, -1)       # (L, N, 1)
        
        # For world model, we need:
        # - Current states: (N, L-1, obs_dim)
        # - Actions: (N, L-1, num_agents * action_dim)  
        # - Next states: (N, L-1, obs_dim)
        # - Rewards: (N, L-1, num_agents) if predicting rewards
        # - Masks: (N, L-1, 1) for variable length sequences
        
        if L <= 1:
            # Not enough sequence length for world model training
            return None, None, None, None, None
        
        # Transpose to (N, L, dim) format
        states = states.transpose(1, 0, 2)      # (N, L, obs_dim)
        actions = actions.transpose(1, 0, 2)    # (N, L, action_dim)
        rewards = rewards.transpose(1, 0, 2)    # (N, L, 1)
        masks = masks.transpose(1, 0, 2)        # (N, L, 1)
        
        # Extract sequences for world model
        current_states = states[:, :-1, :]      # (N, L-1, obs_dim)
        next_states = states[:, 1:, :]          # (N, L-1, obs_dim)
        action_sequences = actions[:, :-1, :]   # (N, L-1, action_dim)
        
        # Handle rewards - convert to per-agent format if needed
        if self.world_model.predict_reward:
            reward_sequences = rewards[:, :-1, :]  # (N, L-1, 1)
            # If we have global rewards, replicate for each agent
            if reward_sequences.shape[-1] == 1:
                reward_sequences = np.repeat(reward_sequences, self.num_agents, axis=-1)  # (N, L-1, num_agents)
        else:
            reward_sequences = None
        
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
        
        return current_states, action_sequences, next_states, reward_sequences, sequence_masks
    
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
        Perform one world model training step using MAPPO data.
        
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
        states, actions, next_states, rewards, masks = self.prepare_world_model_data(
            share_obs_batch, actions_batch, rewards_batch, masks_batch,
            data_chunk_length, mini_batch_size
        )
        
        if states is None:
            # Not enough data for training
            return {"world_model_skipped": 1.0}
        
        # Train world model
        losses = self.world_model_trainer.train_step(
            states=states,
            actions=actions,
            next_states=next_states,
            rewards=rewards,
            dones=None,  # Don't predict dones for MAPPO typically
            mask=masks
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
            "world_model_avg_loss": np.mean(self.world_model_losses[-100:]),  # Last 100 updates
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
        actions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get world model predictions for given states and actions.
        
        Args:
            states: (batch_size, seq_len, obs_dim)
            actions: (batch_size, seq_len, num_agents * action_dim)
            
        Returns:
            Dictionary with predictions
        """
        if not self.train_world_model:
            return {}
        
        self.world_model.eval()
        with torch.no_grad():
            predictions = self.world_model(states, actions)
        
        return predictions
    
    def rollout_world_model(
        self,
        initial_state: torch.Tensor,
        actions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Perform multi-step rollout with world model.
        
        Args:
            initial_state: (batch_size, obs_dim)
            actions: (batch_size, rollout_length, num_agents * action_dim)
            
        Returns:
            Dictionary with rollout results
        """
        if not self.train_world_model:
            return {}
        
        self.world_model.eval()
        with torch.no_grad():
            rollout_result = self.world_model.rollout(initial_state, actions)
        
        return rollout_result


def add_world_model_to_mappo_args(args):
    """
    Add world model related arguments to MAPPO args.
    Call this function to extend the argument parser.
    """
    # World model training settings
    args.train_world_model = getattr(args, 'train_world_model', True)
    args.world_model_hidden_dim = getattr(args, 'world_model_hidden_dim', 256)
    args.world_model_latent_dim = getattr(args, 'world_model_latent_dim', 128)
    args.world_model_num_layers = getattr(args, 'world_model_num_layers', 2)
    args.world_model_lr = getattr(args, 'world_model_lr', 1e-3)
    args.world_model_update_freq = getattr(args, 'world_model_update_freq', 1)
    args.world_model_max_seq_len = getattr(args, 'world_model_max_seq_len', 10)
    args.world_model_predict_reward = getattr(args, 'world_model_predict_reward', True)
    args.world_model_predict_done = getattr(args, 'world_model_predict_done', False)
    
    return args
