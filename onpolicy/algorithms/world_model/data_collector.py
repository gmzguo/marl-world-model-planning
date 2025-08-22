"""
Data Collection Module for World Model Training

This module handles:
1. Collecting trajectory data from multi-agent environments
2. Creating training sequences with variable lengths (1-10 states)
3. Data preprocessing and normalization
4. Creating data loaders for training
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from collections import deque
import pickle
import os
from torch.utils.data import Dataset, DataLoader


class TrajectoryBuffer:
    """
    Buffer for storing multi-agent trajectories.
    Handles variable length sequences and supports both online and offline data collection.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        max_buffer_size: int = 100000,
        max_episode_length: int = 1000,
        normalize_obs: bool = True,
        normalize_rewards: bool = True
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.max_buffer_size = max_buffer_size
        self.max_episode_length = max_episode_length
        self.normalize_obs = normalize_obs
        self.normalize_rewards = normalize_rewards
        
        # Storage
        self.trajectories = deque(maxlen=max_buffer_size)
        self.current_trajectory = None
        
        # Normalization statistics
        self.obs_mean = None
        self.obs_std = None
        self.reward_mean = None
        self.reward_std = None
        
        # Episode tracking
        self.episode_count = 0
        self.step_count = 0
        
    def start_episode(self):
        """Start a new episode."""
        self.current_trajectory = {
            'observations': [],
            'actions': [],
            'rewards': [],
            'dones': [],
            'episode_id': self.episode_count
        }
        
    def add_step(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: Union[float, np.ndarray],
        done: bool
    ):
        """
        Add a step to the current trajectory.
        
        Args:
            obs: (obs_dim,) observation
            action: (num_agents * action_dim,) joint action  
            reward: scalar or (num_agents,) reward
            done: episode termination flag
        """
        if self.current_trajectory is None:
            self.start_episode()
            
        # Ensure reward is array format
        if np.isscalar(reward):
            reward = np.array([reward] * self.num_agents)
        elif len(reward.shape) == 0:
            reward = np.array([reward.item()] * self.num_agents)
        
        self.current_trajectory['observations'].append(obs.copy())
        self.current_trajectory['actions'].append(action.copy())
        self.current_trajectory['rewards'].append(reward.copy())
        self.current_trajectory['dones'].append(done)
        
        self.step_count += 1
        
        if done or len(self.current_trajectory['observations']) >= self.max_episode_length:
            self.end_episode()
    
    def end_episode(self):
        """Finish the current episode and add it to the buffer."""
        if self.current_trajectory is None or len(self.current_trajectory['observations']) == 0:
            return
            
        # Convert lists to arrays
        for key in ['observations', 'actions', 'rewards', 'dones']:
            self.current_trajectory[key] = np.array(self.current_trajectory[key])
        
        # Add to buffer
        self.trajectories.append(self.current_trajectory.copy())
        self.episode_count += 1
        
        # Reset current trajectory
        self.current_trajectory = None
        
        # Update normalization statistics periodically
        if len(self.trajectories) % 100 == 0:
            self.update_normalization_stats()
    
    def update_normalization_stats(self):
        """Update observation and reward normalization statistics."""
        if len(self.trajectories) == 0:
            return
            
        # Collect all observations and rewards
        all_obs = []
        all_rewards = []
        
        for traj in self.trajectories:
            all_obs.append(traj['observations'])
            all_rewards.append(traj['rewards'])
        
        all_obs = np.concatenate(all_obs, axis=0)
        all_rewards = np.concatenate(all_rewards, axis=0)
        
        # Update observation statistics
        if self.normalize_obs:
            self.obs_mean = np.mean(all_obs, axis=0)
            self.obs_std = np.std(all_obs, axis=0) + 1e-8
        
        # Update reward statistics
        if self.normalize_rewards:
            self.reward_mean = np.mean(all_rewards, axis=0)
            self.reward_std = np.std(all_rewards, axis=0) + 1e-8
    
    def normalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Normalize observation using running statistics."""
        if not self.normalize_obs or self.obs_mean is None:
            return obs
        return (obs - self.obs_mean) / self.obs_std
    
    def normalize_reward(self, reward: np.ndarray) -> np.ndarray:
        """Normalize reward using running statistics."""
        if not self.normalize_rewards or self.reward_mean is None:
            return reward
        return (reward - self.reward_mean) / self.reward_std
    
    def denormalize_observation(self, obs: np.ndarray) -> np.ndarray:
        """Denormalize observation."""
        if not self.normalize_obs or self.obs_mean is None:
            return obs
        return obs * self.obs_std + self.obs_mean
    
    def get_trajectory_count(self) -> int:
        """Get number of complete trajectories."""
        return len(self.trajectories)
    
    def get_step_count(self) -> int:
        """Get total number of steps collected."""
        return sum(len(traj['observations']) for traj in self.trajectories)
    
    def save(self, filepath: str):
        """Save buffer to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        data = {
            'trajectories': list(self.trajectories),
            'obs_mean': self.obs_mean,
            'obs_std': self.obs_std,
            'reward_mean': self.reward_mean,
            'reward_std': self.reward_std,
            'episode_count': self.episode_count,
            'step_count': self.step_count,
            'config': {
                'obs_dim': self.obs_dim,
                'action_dim': self.action_dim,
                'num_agents': self.num_agents,
                'max_buffer_size': self.max_buffer_size,
                'max_episode_length': self.max_episode_length,
                'normalize_obs': self.normalize_obs,
                'normalize_rewards': self.normalize_rewards
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, filepath: str):
        """Load buffer from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.trajectories = deque(data['trajectories'], maxlen=self.max_buffer_size)
        self.obs_mean = data.get('obs_mean')
        self.obs_std = data.get('obs_std')
        self.reward_mean = data.get('reward_mean')
        self.reward_std = data.get('reward_std')
        self.episode_count = data.get('episode_count', 0)
        self.step_count = data.get('step_count', 0)


class WorldModelDataset(Dataset):
    """
    PyTorch Dataset for world model training.
    Creates variable length sequences (1-10 steps) from trajectory data.
    """
    
    def __init__(
        self,
        trajectory_buffer: TrajectoryBuffer,
        seq_len_range: Tuple[int, int] = (1, 10),
        overlap_ratio: float = 0.5,
        min_trajectory_length: int = 5
    ):
        self.buffer = trajectory_buffer
        self.min_seq_len, self.max_seq_len = seq_len_range
        self.overlap_ratio = overlap_ratio
        self.min_trajectory_length = min_trajectory_length
        
        # Generate all possible sequences
        self.sequences = self._generate_sequences()
        
    def _generate_sequences(self) -> List[Dict]:
        """Generate all possible training sequences from trajectories."""
        sequences = []
        
        for traj in self.buffer.trajectories:
            traj_len = len(traj['observations'])
            
            if traj_len < self.min_trajectory_length:
                continue
            
            # Generate sequences of different lengths
            for seq_len in range(self.min_seq_len, min(self.max_seq_len + 1, traj_len)):
                # Calculate step size based on overlap ratio
                step_size = max(1, int(seq_len * (1 - self.overlap_ratio)))
                
                # Generate sequences with the given step size
                for start_idx in range(0, traj_len - seq_len, step_size):
                    end_idx = start_idx + seq_len
                    
                    # Ensure we don't go beyond trajectory bounds
                    if end_idx >= traj_len:
                        break
                    
                    obs_seq = traj['observations'][start_idx:end_idx]
                    action_seq = traj['actions'][start_idx:end_idx-1]  # Actions are one step shorter
                    next_obs_seq = traj['observations'][start_idx+1:end_idx+1]
                    reward_seq = traj['rewards'][start_idx:end_idx-1]
                    done_seq = traj['dones'][start_idx:end_idx-1]
                    
                    # Get actual sequence length
                    actual_seq_len = len(action_seq)
                    
                    sequence = {
                        'observations': obs_seq,
                        'actions': action_seq,
                        'next_observations': next_obs_seq,
                        'rewards': reward_seq,
                        'dones': done_seq,
                        'seq_len': actual_seq_len,  # Actual prediction length
                        'episode_id': traj['episode_id']
                    }
                    
                    sequences.append(sequence)
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sequence = self.sequences[idx]
        
        # Normalize if enabled
        observations = sequence['observations'].copy()
        next_observations = sequence['next_observations'].copy()
        rewards = sequence['rewards'].copy()
        
        if self.buffer.normalize_obs:
            observations = self.buffer.normalize_observation(observations)
            next_observations = self.buffer.normalize_observation(next_observations)
        
        if self.buffer.normalize_rewards:
            rewards = self.buffer.normalize_reward(rewards)
        
        # Convert to tensors and ensure proper shapes
        dones_array = sequence['dones'].astype(np.float32)
        if len(dones_array.shape) == 1:
            dones_array = dones_array.reshape(-1, 1)  # Add dimension for consistency
        
        # Ensure state sequences match the sequence length (should match actions length)
        seq_len = sequence['seq_len']
        observations = observations[:seq_len]  # Trim to match action length
        next_observations = next_observations[:seq_len]  # Trim to match action length
        
        return {
            'states': torch.FloatTensor(observations),
            'actions': torch.FloatTensor(sequence['actions']),
            'next_states': torch.FloatTensor(next_observations),
            'rewards': torch.FloatTensor(rewards),
            'dones': torch.FloatTensor(dones_array),
            'seq_len': torch.LongTensor([sequence['seq_len']]),
            'episode_id': torch.LongTensor([sequence['episode_id']])
        }


def collate_variable_length(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for variable length sequences.
    Pads sequences to the maximum length in the batch.
    """
    # Find maximum sequence length in the batch
    max_seq_len = max(item['seq_len'].item() for item in batch)
    batch_size = len(batch)
    
    # Get dimensions
    state_dim = batch[0]['states'].shape[-1]
    action_dim = batch[0]['actions'].shape[-1]
    reward_dim = batch[0]['rewards'].shape[-1]
    
    # Initialize padded tensors
    states = torch.zeros(batch_size, max_seq_len, state_dim)
    actions = torch.zeros(batch_size, max_seq_len, action_dim)
    next_states = torch.zeros(batch_size, max_seq_len, state_dim)
    rewards = torch.zeros(batch_size, max_seq_len, reward_dim)
    dones = torch.zeros(batch_size, max_seq_len, 1)
    mask = torch.zeros(batch_size, max_seq_len, dtype=torch.bool)
    
    seq_lens = []
    episode_ids = []
    
    for i, item in enumerate(batch):
        seq_len = item['seq_len'].item()
        

        states[i, :seq_len] = item['states']
        actions[i, :seq_len] = item['actions']
        next_states[i, :seq_len] = item['next_states']
        rewards[i, :seq_len] = item['rewards']
        dones[i, :seq_len] = item['dones']
        mask[i, :seq_len] = True
        
        seq_lens.append(seq_len)
        episode_ids.append(item['episode_id'].item())
    
    return {
        'states': states,
        'actions': actions,
        'next_states': next_states,
        'rewards': rewards,
        'dones': dones,
        'mask': mask,
        'seq_lens': torch.LongTensor(seq_lens),
        'episode_ids': torch.LongTensor(episode_ids)
    }


class DataCollector:
    """
    Main data collection class that handles environment interaction
    and trajectory collection for world model training.
    """
    
    def __init__(
        self,
        env,
        trajectory_buffer: TrajectoryBuffer,
        policy=None,
        collect_random: bool = True,
        exploration_noise: float = 0.1
    ):
        self.env = env
        self.buffer = trajectory_buffer
        self.policy = policy
        self.collect_random = collect_random
        self.exploration_noise = exploration_noise
        
    def collect_episodes(
        self,
        num_episodes: int,
        render: bool = False,
        verbose: bool = True
    ) -> Dict[str, float]:
        """
        Collect multiple episodes of data.
        
        Args:
            num_episodes: Number of episodes to collect
            render: Whether to render the environment
            verbose: Whether to print progress
            
        Returns:
            Dictionary with collection statistics
        """
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            episode_reward, episode_length = self.collect_episode(render=render)
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            if verbose and (episode + 1) % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                avg_length = np.mean(episode_lengths[-10:])
                print(f"Episode {episode + 1}/{num_episodes}, "
                      f"Avg Reward: {avg_reward:.2f}, "
                      f"Avg Length: {avg_length:.1f}")
        
        stats = {
            'mean_episode_reward': np.mean(episode_rewards),
            'std_episode_reward': np.std(episode_rewards),
            'mean_episode_length': np.mean(episode_lengths),
            'std_episode_length': np.std(episode_lengths),
            'total_steps': sum(episode_lengths),
            'num_episodes': num_episodes
        }
        
        return stats
    
    def collect_episode(self, render: bool = False) -> Tuple[float, int]:
        """
        Collect one episode of data.
        
        Returns:
            Tuple of (total_reward, episode_length)
        """
        obs = self.env.reset()
        
        # Handle different observation formats
        if isinstance(obs, list):
            # Multi-agent environment - use first agent's observation or global state
            if hasattr(self.env, 'get_state') and callable(self.env.get_state):
                # Use global state if available (like in SMAC)
                obs = self.env.get_state()
            else:
                # Use concatenated observations
                obs = np.concatenate(obs)
        elif isinstance(obs, dict):
            # Handle dictionary observations (some environments return dicts)
            if 'global_state' in obs:
                obs = obs['global_state']
            else:
                # Concatenate all observation values
                obs = np.concatenate([v.flatten() for v in obs.values()])
        
        obs = np.array(obs, dtype=np.float32)
        
        self.buffer.start_episode()
        total_reward = 0
        episode_length = 0
        
        while True:
            if render:
                self.env.render()
            
            # Generate action
            if self.collect_random or self.policy is None:
                # Random action
                if hasattr(self.env, 'action_space'):
                    if hasattr(self.env.action_space, 'n'):
                        # Discrete action space
                        action = np.random.randint(0, self.env.action_space.n, 
                                                 size=self.buffer.num_agents)
                    else:
                        # Continuous action space
                        action = self.env.action_space.sample()
                else:
                    # Fallback: assume discrete actions
                    action = np.random.randint(0, self.buffer.action_dim, 
                                             size=self.buffer.num_agents)
            else:
                # Use policy
                with torch.no_grad():
                    obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                    action = self.policy(obs_tensor).cpu().numpy()[0]
                    
                    # Add exploration noise
                    if self.exploration_noise > 0:
                        noise = np.random.normal(0, self.exploration_noise, action.shape)
                        action = action + noise
            
            # Ensure action is in correct format
            action = np.array(action, dtype=np.float32).flatten()
            
            # Step environment
            next_obs, reward, done, info = self.env.step(action)
            
            # Handle next observation format (same as initial obs)
            if isinstance(next_obs, list):
                if hasattr(self.env, 'get_state') and callable(self.env.get_state):
                    next_obs = self.env.get_state()
                else:
                    next_obs = np.concatenate(next_obs)
            elif isinstance(next_obs, dict):
                if 'global_state' in next_obs:
                    next_obs = next_obs['global_state']
                else:
                    next_obs = np.concatenate([v.flatten() for v in next_obs.values()])
            
            next_obs = np.array(next_obs, dtype=np.float32)
            
            # Handle reward format
            if isinstance(reward, list):
                reward = np.array(reward)
            elif np.isscalar(reward):
                reward = np.array([reward])
            
            # Add to buffer
            self.buffer.add_step(obs, action, reward, done)
            
            total_reward += np.sum(reward)
            episode_length += 1
            obs = next_obs
            
            if done:
                break
        
        self.buffer.end_episode()
        return total_reward, episode_length
    
    def create_dataloader(
        self,
        batch_size: int = 32,
        seq_len_range: Tuple[int, int] = (1, 10),
        overlap_ratio: float = 0.5,
        shuffle: bool = True,
        num_workers: int = 0
    ) -> DataLoader:
        """Create a DataLoader for training."""
        dataset = WorldModelDataset(
            self.buffer,
            seq_len_range=seq_len_range,
            overlap_ratio=overlap_ratio
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_variable_length,
            pin_memory=torch.cuda.is_available()
        )
