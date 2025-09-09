"""
Integration module for Centralized World Model with MAPPO training.

This module provides utilities to train the centralized world model using
off-policy data collected from MAPPO training, with proper format conversion
and integration using the CentralizedWorldModelReplayBuffer.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional, Any
import time
import os

from .centralized_world_model_replay_buffer import (
    CentralizedWorldModelReplayBuffer,
    create_world_model_dataloader
)
from .gru_world_model import GRUWorldModel, WorldModelTrainer


class MAPPOCentralizedWorldModelAdapter:
    """
    Adapter to integrate CentralizedWorldModelReplayBuffer with MAPPO training.

    This adapter collects experience from MAPPO and stores it in a replay buffer
    for off-policy world model training with prioritized experience replay.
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
        predict_done: bool = False,
        reward_loss_weight: float = 1.0,
        done_loss_weight: float = 0.1,
        buffer_size: int = 10000,
        batch_size: int = 32,
        normalize_obs: bool = True,
        normalize_rewards: bool = True,
        use_per: bool = True,
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        frame_stack: int = 1,
        max_episode_length: int = 1000,
        replay_buffer: 'CentralizedWorldModelReplayBuffer' = None,  # Optional external buffer,
        horizon: int = 5,
        world_model_train_epochs: int = 10,  # Number of epochs to train world model
        vocab_size: int = 19,
        env: str = "football",
    ):
        """
        Initialize the centralized world model adapter.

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
            reward_loss_weight: Weight for reward loss in total loss
            done_loss_weight: Weight for done loss in total loss
            buffer_size: Size of replay buffer
            batch_size: Batch size for world model training
            normalize_obs: Whether to normalize observations
            normalize_rewards: Whether to normalize rewards
            use_per: Whether to use prioritized experience replay
            per_alpha: PER alpha parameter
            per_beta: PER beta parameter
            frame_stack: Number of frames to stack
            max_episode_length: Maximum episode length
            world_model_train_epochs: Number of epochs to train world model per training step
        """
        self.obs_dim = obs_dim
        self.action_dim = action_dim        
        self.num_agents = num_agents
        self.device = device
        self.train_world_model = train_world_model
        self.world_model_update_freq = world_model_update_freq
        self.batch_size = batch_size
        self.max_episode_length = max_episode_length
        self.horizon = horizon
        self.world_model_train_epochs = world_model_train_epochs
        self.vocab_size = vocab_size
        self.env = env
        # Update counter
        self.update_count = 0
        self.episode_counter = 0

        if not self.train_world_model:
            self.world_model = None
            self.world_model_trainer = None
            self.replay_buffer = None
            self.data_loader = None
            return

        # Use external replay buffer if provided, otherwise create our own
        if replay_buffer is not None:
            self.replay_buffer = replay_buffer
            self.owns_buffer = False  # Don't save/load this buffer ourselves
        else:
            # Create our own buffer
            self.replay_buffer = CentralizedWorldModelReplayBuffer(
                cfg=type('Config', (), {
                    'device': device,
                    'modality': 'state',
                    'obs_shape': (obs_dim,),
                    'action_dim': num_agents * action_dim,
                    'episode_length': max_episode_length,
                    'horizon': horizon,
                    'frame_stack': frame_stack,
                    'per_alpha': per_alpha,
                    'per_beta': per_beta,
                    'train_steps': 1000000,
                    'max_buffer_size': buffer_size
                })(),
                obs_dim=obs_dim,
                action_dim=action_dim,
                num_agents=num_agents,
                max_buffer_size=buffer_size,
                max_episode_length=max_episode_length,
                frame_stack=frame_stack,
                device=device,
                use_per=use_per,
                per_alpha=per_alpha,
                per_beta=per_beta,
                normalize_obs=normalize_obs,
                normalize_rewards=normalize_rewards
            )
            self.owns_buffer = True
        
        if env == "football":
            action_dim = vocab_size
            use_action_embedding = True
        else:
            action_dim = action_dim
            use_action_embedding = False
        # Create world model
        self.world_model = GRUWorldModel(
            obs_dim=obs_dim * frame_stack,
            action_dim=vocab_size,
            num_agents=num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            predict_reward=predict_reward,
            predict_done=predict_done,
            device=device,
            use_action_embedding=use_action_embedding,
        )

        # Create trainer
        self.world_model_trainer = WorldModelTrainer(
            model=self.world_model,
            learning_rate=learning_rate,
            weight_decay=1e-5,
            grad_clip=1.0,
            reward_loss_weight=reward_loss_weight,
            done_loss_weight=done_loss_weight
        )

        # Training components
        self.data_loader = None
        self.world_model_losses = []
        self.training_time = 0.0

        print("🧠 MAPPO-CentralizedWorldModelAdapter initialized:")
        print(f"  Buffer size: {buffer_size}, Use PER: {use_per}")
        print(f"  Update freq: {world_model_update_freq}, Batch size: {batch_size}")
        print(f"  Obs dim: {obs_dim}, Action dim: {action_dim}, Agents: {num_agents}")

    def should_update_world_model(self) -> bool:
        """Check if world model should be updated this step."""
        return (self.train_world_model and
                self.update_count % self.world_model_update_freq == 0 and
                self.replay_buffer is not None and
                len(self.replay_buffer.episodes) > 0)


    def train_world_model_step(self) -> Dict[str, float]:
        """
        Perform one world model training step using data from the replay buffer.
        The replay buffer is populated by the football runner, not MAPPO data.

        Returns:
            Dictionary with training losses
        """
        if not self.train_world_model:
            return {}

        # Check if we have enough data to train
        if len(self.replay_buffer.episodes) < 10:  # Need at least 10 episodes
            return {"wm_buffer_size": len(self.replay_buffer.episodes)}

        try:
            start_time = time.time()

            # Create data loader if needed or if buffer has grown significantly
            if self.data_loader is None or len(self.replay_buffer.episodes) % 100 == 0:
                self.data_loader = create_world_model_dataloader(
                    replay_buffer=self.replay_buffer,
                    batch_size=self.batch_size,
                    seq_len_range=(self.horizon, self.horizon),
                    shuffle=True,
                    num_workers=0,
                    pin_memory=self.device == "cuda"
                )

            # Train for multiple epochs
            all_losses = {
                'wm_state_loss': [],
                'wm_reward_loss': [],
                'wm_done_loss': [],
                'wm_total_loss': []
            }

            self.world_model_trainer.model.train()
            total_trained_steps = 0

            for epoch in range(self.world_model_train_epochs):
                epoch_losses = {
                    'wm_state_loss': [],
                    'wm_reward_loss': [],
                    'wm_done_loss': [],
                    'wm_total_loss': []
                }

                for step, batch in enumerate(self.data_loader):
                    # Move batch to device
                    batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                            for k, v in batch.items()}

                    # Training step
                    losses = self.world_model_trainer.train_step(
                        states=batch['obs'],
                        actions=batch['action'],
                        next_states=batch['next_obs'],
                        rewards=batch['reward'],
                        dones=batch['done'].float(),
                        mask=batch['mask']
                    )

                    # Accumulate losses for this epoch
                    for key in ['state_loss', 'reward_loss', 'done_loss', 'total_loss']:
                        if key in losses:
                            epoch_losses[f'wm_{key}'].append(losses[key])

                    total_trained_steps += 1

                # Add epoch losses to overall losses
                for key, values in epoch_losses.items():
                    if values:
                        all_losses[key].extend(values)

                # Print epoch progress for long training
                if self.world_model_train_epochs > 5 and (epoch + 1) % max(1, self.world_model_train_epochs // 5) == 0:
                    epoch_avg_loss = np.mean(epoch_losses['wm_total_loss']) if epoch_losses['wm_total_loss'] else 0.0
                    print(f"     Epoch {epoch + 1}/{self.world_model_train_epochs}: avg_loss={epoch_avg_loss:.6f}")

            # Compute averages across all epochs
            avg_losses = {}
            for key, values in all_losses.items():
                if values:
                    avg_losses[key] = np.mean(values)

            # Add training time and epochs info
            self.training_time += time.time() - start_time
            avg_losses["world_model_training_time"] = time.time() - start_time
            avg_losses["world_model_epochs_trained"] = self.world_model_train_epochs
            avg_losses["world_model_total_steps"] = total_trained_steps

            return avg_losses

        except Exception as e:
            print(f"World model training failed: {e}")
            return {}
    
    def update_counter(self):
        """Increment the update counter."""
        self.update_count += 1

    def get_world_model_stats(self) -> Dict[str, Any]:
        """Get world model training statistics."""
        if not self.train_world_model or self.replay_buffer is None:
            return {}

        stats = self.replay_buffer.get_stats()
        return {
            'wm_buffer_episodes': stats['num_episodes'],
            'wm_buffer_steps': stats['total_steps'],
            'wm_buffer_avg_episode_length': stats['avg_episode_length'],
            'wm_step_counter': self.update_count,
            'wm_episode_counter': self.episode_counter,
            'wm_total_training_time': self.training_time
        }
    
    def save_world_model(self, filepath: str):
        """Save world model checkpoint."""
        if self.train_world_model and self.world_model_trainer is not None:
            # Save both model and buffer
            model_dir = os.path.dirname(filepath)
            buffer_path = os.path.join(model_dir, "world_model_buffer.pkl")

            self.world_model_trainer.save_model(filepath)
            # Only save buffer if we own it
            if self.owns_buffer and self.replay_buffer is not None:
                self.replay_buffer.save(buffer_path)

    def load_world_model(self, filepath: str):
        """Load world model checkpoint."""
        if self.train_world_model and self.world_model_trainer is not None:
            # Load both model and buffer
            model_dir = os.path.dirname(filepath)
            buffer_path = os.path.join(model_dir, "world_model_buffer.pkl")

            self.world_model_trainer.load_model(filepath)
            # Only load buffer if we own it
            if self.owns_buffer and self.replay_buffer is not None and os.path.exists(buffer_path):
                self.replay_buffer.load(buffer_path)
    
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
    Add centralized world model related arguments to MAPPO args.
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
    args.world_model_reward_loss_weight = getattr(args, 'world_model_reward_loss_weight', 1.0)
    args.world_model_done_loss_weight = getattr(args, 'world_model_done_loss_weight', 0.1)

    # Replay buffer settings
    args.world_model_buffer_size = getattr(args, 'world_model_buffer_size', 10000)
    args.world_model_batch_size = getattr(args, 'world_model_batch_size', 32)
    args.world_model_normalize_obs = getattr(args, 'world_model_normalize_obs', True)
    args.world_model_normalize_rewards = getattr(args, 'world_model_normalize_rewards', True)
    args.world_model_use_per = getattr(args, 'world_model_use_per', True)
    args.world_model_per_alpha = getattr(args, 'world_model_per_alpha', 0.6)
    args.world_model_per_beta = getattr(args, 'world_model_per_beta', 0.4)
    args.world_model_frame_stack = getattr(args, 'world_model_frame_stack', 1)
    args.world_model_max_episode_length = getattr(args, 'world_model_max_episode_length', 1000)
    args.world_model_train_epochs = getattr(args, 'world_model_train_epochs', 10)

    return args


# Backward compatibility - keep the old name as an alias
MAPPOWorldModelAdapter = MAPPOCentralizedWorldModelAdapter
