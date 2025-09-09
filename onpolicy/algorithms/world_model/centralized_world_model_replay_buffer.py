"""
Centralized World Model Replay Buffer for Multi-Agent Environments

This module implements a replay buffer specifically designed for training centralized
world models in multi-agent reinforcement learning scenarios. It combines:

1. Off-policy sampling and prioritized experience replay (from TD-MPC)
2. Multi-agent support with centralized observations (from SharedReplayBuffer)
3. GPU storage and efficient batch sampling
4. Frame stacking support for visual inputs
5. Variable sequence length sampling for world model training

Key Features:
- Stores episodes with centralized/global observations
- Supports joint actions from multiple agents
- Prioritized experience replay for sample efficiency
- GPU memory storage for fast training
- Frame stacking for environments with visual observations
- Variable sequence length sampling for world model training
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any, Iterator
from collections import deque
import pickle
import os
from torch.utils.data import Dataset, DataLoader


class Episode:
    """
    Container for storing a complete episode of multi-agent experience.

    Attributes:
        obs: Global/centralized observations (T, obs_dim)
        action: Joint actions from all agents (T, num_agents * action_dim)
        reward: Global rewards (T,) or per-agent rewards (T, num_agents)
        done: Episode termination flags (T,)
        info: Additional episode information
    """

    def __init__(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        info: Optional[Dict] = None
    ):
        self.obs = obs
        self.action = action
        self.reward = reward
        self.done = done
        self.info = info if info is not None else {}

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, idx):
        return {
            'obs': self.obs[idx],
            'action': self.action[idx],
            'reward': self.reward[idx],
            'done': self.done[idx]
        }


class CentralizedWorldModelReplayBuffer:
    """
    Replay buffer for training centralized world models in multi-agent environments.

    This buffer stores complete episodes and supports:
    - Off-policy sampling with prioritized experience replay
    - Centralized observations for multi-agent scenarios
    - Joint action representations
    - GPU storage for efficient training
    - Frame stacking for visual inputs
    - Variable sequence length sampling for world model training
    """

    def __init__(
        self,
        cfg: Any,
        obs_dim: int,
        action_dim: int,
        num_agents: int = 1,
        max_buffer_size: int = 100000,
        max_episode_length: int = 1000,
        frame_stack: int = 1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        use_per: bool = False,  # Prioritized Experience Replay
        per_alpha: float = 0.6,
        per_beta: float = 0.4,
        per_beta_increment: float = 1e-4,
        per_eps: float = 1e-6,
        normalize_obs: bool = False,
        normalize_rewards: bool = False
    ):
        """
        Initialize the replay buffer.

        Args:
            cfg: Configuration object containing training parameters
            obs_dim: Dimension of observations
            action_dim: Dimension of single agent actions
            num_agents: Number of agents
            max_buffer_size: Maximum number of episodes to store
            max_episode_length: Maximum length of individual episodes
            frame_stack: Number of frames to stack (for visual inputs)
            device: Device for storing tensors ('cpu' or 'cuda')
            use_per: Whether to use prioritized experience replay
            per_alpha: Alpha parameter for PER
            per_beta: Beta parameter for PER
            per_beta_increment: Increment for beta during training
            per_eps: Small epsilon for numerical stability in PER
            normalize_obs: Whether to normalize observations
            normalize_rewards: Whether to normalize rewards
        """
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.joint_action_dim = num_agents * action_dim
        self.max_buffer_size = max_buffer_size
        self.max_episode_length = max_episode_length
        self.frame_stack = frame_stack
        self.device = device
        self.use_per = use_per
        self.per_alpha = per_alpha
        self.per_beta = per_beta
        self.per_beta_increment = per_beta_increment
        self.per_eps = per_eps
        self.normalize_obs = normalize_obs
        self.normalize_rewards = normalize_rewards

        # Storage for episodes
        self.episodes = deque(maxlen=max_buffer_size)
        self.episode_lengths = deque(maxlen=max_buffer_size)

        # Normalization statistics
        self.obs_mean = None
        self.obs_std = None
        self.reward_mean = None
        self.reward_std = None

        # PER variables
        if use_per:
            self.priorities = deque(maxlen=max_buffer_size)
            self.max_priority = 1.0

        # Current episode tracking
        self.current_episode_obs = []
        self.current_episode_actions = []
        self.current_episode_rewards = []
        self.current_episode_dones = []
        self.current_episode_infos = []

        # GPU storage for efficient sampling
        self._setup_gpu_storage()

        print(f"Initialized CentralizedWorldModelReplayBuffer:")
        print(f"  Observation dim: {obs_dim}")
        print(f"  Joint action dim: {self.joint_action_dim}")
        print(f"  Number of agents: {num_agents}")
        print(f"  Max buffer size: {max_buffer_size}")
        print(f"  Device: {device}")
        print(f"  Frame stack: {frame_stack}")
        print(f"  Prioritized ER: {use_per}")

    def _setup_gpu_storage(self):
        """Setup GPU storage for efficient sampling."""
        # Pre-allocate maximum size tensors for GPU storage
        # We'll use dynamic sizing but pre-allocate for efficiency
        self._obs_storage = None
        self._action_storage = None
        self._reward_storage = None
        self._done_storage = None
        self._priority_storage = None

        # Episode boundaries for efficient sampling
        self.episode_boundaries = []

    def __len__(self) -> int:
        """Return total number of transitions stored."""
        return sum(self.episode_lengths)

    def __add__(self, episode: Episode):
        """Add an episode to the buffer."""
        self.add_episode(episode)
        return self

    def start_episode(self):
        """Start collecting a new episode."""
        self.current_episode_obs = []
        self.current_episode_actions = []
        self.current_episode_rewards = []
        self.current_episode_dones = []
        self.current_episode_infos = []

    def add_step(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: Union[float, np.ndarray],
        done: bool,
        info: Optional[Dict] = None
    ):
        """
        Add a single step to the current episode.

        Args:
            obs: Global observation (obs_dim,)
            action: Joint action (num_agents * action_dim,) or (num_agents,) for discrete
            reward: Reward (scalar or array of shape (num_agents,))
            done: Episode termination flag
            info: Additional information
        """
        # Ensure proper shapes
        obs = np.asarray(obs, dtype=np.float32).flatten()
        action = np.asarray(action, dtype=np.float32).flatten()
        reward = np.asarray(reward, dtype=np.float32).flatten()

        # Handle reward shape
        if len(reward) == 1 and self.num_agents > 1:
            reward = np.repeat(reward, self.num_agents)

        self.current_episode_obs.append(obs)
        self.current_episode_actions.append(action)
        self.current_episode_rewards.append(reward)
        self.current_episode_dones.append(done)
        self.current_episode_infos.append(info if info is not None else {})

    def end_episode(self):
        """End the current episode and add it to the buffer."""
        if len(self.current_episode_obs) == 0:
            return

        # Convert lists to arrays
        obs = np.array(self.current_episode_obs, dtype=np.float32)
        action = np.array(self.current_episode_actions, dtype=np.float32)
        reward = np.array(self.current_episode_rewards, dtype=np.float32)
        done = np.array(self.current_episode_dones, dtype=bool)

        # Create episode object
        episode = Episode(obs, action, reward, done, self.current_episode_infos)

        # Add to buffer
        self.add_episode(episode)

        # Reset for next episode
        self.start_episode()

    def add_episode(self, episode: Episode):
        """
        Add a complete episode to the buffer.

        Args:
            episode: Episode object containing the full trajectory
        """
        episode_length = len(episode)

        # Add episode to storage
        self.episodes.append(episode)
        self.episode_lengths.append(episode_length)

        # Update episode boundaries for efficient sampling
        if len(self.episode_boundaries) == 0:
            self.episode_boundaries.append(episode_length)
        else:
            self.episode_boundaries.append(self.episode_boundaries[-1] + episode_length)

        # Initialize priorities for PER
        if self.use_per:
            episode_priorities = np.full(episode_length, self.max_priority, dtype=np.float32)
            self.priorities.append(episode_priorities)

        # Update normalization statistics
        self._update_normalization_stats(episode)

    def _update_normalization_stats(self, episode: Episode):
        """Update observation and reward normalization statistics."""
        if not (self.normalize_obs or self.normalize_rewards):
            return

        # Update observation statistics
        if self.normalize_obs:
            if self.obs_mean is None:
                self.obs_mean = np.mean(episode.obs, axis=0)
                self.obs_std = np.std(episode.obs, axis=0) + 1e-8
            else:
                # Online update of mean and std
                n_prev = sum(self.episode_lengths) - len(episode)
                if n_prev > 0:
                    new_mean = (self.obs_mean * n_prev + np.sum(episode.obs, axis=0)) / (n_prev + len(episode))
                    new_std = np.sqrt(
                        (self.obs_std**2 * n_prev +
                         np.sum((episode.obs - self.obs_mean)**2, axis=0)) / (n_prev + len(episode))
                    )
                    self.obs_mean = new_mean
                    self.obs_std = new_std + 1e-8

        # Update reward statistics
        if self.normalize_rewards:
            episode_rewards = episode.reward.flatten()
            if self.reward_mean is None:
                self.reward_mean = np.mean(episode_rewards)
                self.reward_std = np.std(episode_rewards) + 1e-8
            else:
                n_prev = sum(self.episode_lengths) - len(episode)
                if n_prev > 0:
                    n_new = len(episode_rewards)
                    new_mean = (self.reward_mean * n_prev + np.sum(episode_rewards)) / (n_prev + n_new)
                    new_std = np.sqrt(
                        (self.reward_std**2 * n_prev +
                         np.sum((episode_rewards - self.reward_mean)**2)) / (n_prev + n_new)
                    )
                    self.reward_mean = new_mean
                    self.reward_std = new_std + 1e-8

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

    def normalize_reward(self, reward: np.ndarray) -> np.ndarray:
        """Normalize reward using running statistics."""
        if not self.normalize_rewards or self.reward_mean is None:
            return reward
        return (reward - self.reward_mean) / self.reward_std

    def denormalize_reward(self, reward: np.ndarray) -> np.ndarray:
        """Denormalize reward."""
        if not self.normalize_rewards or self.reward_mean is None:
            return reward
        return reward * self.reward_std + self.reward_mean

    def _get_obs_with_frame_stack(self, episode_idx: int, timestep: int) -> np.ndarray:
        """
        Get observation with frame stacking.

        Args:
            episode_idx: Index of the episode
            timestep: Timestep within the episode

        Returns:
            Stacked observation
        """
        episode = self.episodes[episode_idx]

        if self.frame_stack == 1:
            return episode.obs[timestep]

        # Handle frame stacking
        obs_frames = []
        for i in range(self.frame_stack):
            frame_idx = max(0, timestep - i)
            obs_frames.append(episode.obs[frame_idx])

        # Stack frames along channel dimension
        stacked_obs = np.concatenate(obs_frames, axis=-1)
        return stacked_obs

    def sample_batch(
        self,
        batch_size: int,
        seq_len: int = 1,
        min_seq_len: int = 1,
        use_per: Optional[bool] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Sample a batch of sequences for world model training.

        Args:
            batch_size: Number of sequences to sample
            seq_len: Fixed sequence length (if > 0) or max sequence length
            min_seq_len: Minimum sequence length for variable length sampling
            use_per: Override default PER setting

        Returns:
            Dictionary containing:
            - obs: (batch_size, seq_len, obs_dim) or (batch_size, seq_len, obs_dim * frame_stack)
            - action: (batch_size, seq_len, joint_action_dim)
            - reward: (batch_size, seq_len, num_agents)
            - next_obs: (batch_size, seq_len, obs_dim) or (batch_size, seq_len, obs_dim * frame_stack)
            - done: (batch_size, seq_len, 1)
            - mask: (batch_size, seq_len) - valid timesteps mask
            - priorities: (batch_size,) - for PER updates (if used)
            - indices: (batch_size,) - for PER updates (if used)
        """
        if use_per is None:
            use_per = self.use_per

        # Sample episode and timestep indices
        if use_per:
            indices, priorities = self._sample_with_priorities(batch_size, seq_len)
        else:
            indices = self._sample_uniform(batch_size, seq_len)

        batch_obs = []
        batch_actions = []
        batch_rewards = []
        batch_next_obs = []
        batch_dones = []
        batch_masks = []

        for episode_idx, timestep in indices:
            episode = self.episodes[episode_idx]
            episode_len = len(episode)

            # Determine actual sequence length for this sample
            if seq_len > 0:
                actual_seq_len = min(seq_len, episode_len - timestep)
            else:
                # Variable length sampling
                max_possible_len = episode_len - timestep
                actual_seq_len = np.random.randint(min_seq_len, min(max_possible_len + 1, seq_len))

            # Extract sequence
            obs_seq = []
            action_seq = []
            reward_seq = []
            next_obs_seq = []
            done_seq = []

            for t in range(actual_seq_len):
                curr_timestep = timestep + t

                # Get observation with frame stacking
                obs = self._get_obs_with_frame_stack(episode_idx, curr_timestep)
                obs_seq.append(obs)

                # Get action
                action_seq.append(episode.action[curr_timestep])

                # Get reward
                reward = episode.reward[curr_timestep]
                reward_seq.append(reward)

                # Get next observation
                if curr_timestep + 1 < episode_len:
                    next_obs = self._get_obs_with_frame_stack(episode_idx, curr_timestep + 1)
                else:
                    # Handle episode boundary - use last observation
                    next_obs = self._get_obs_with_frame_stack(episode_idx, curr_timestep)
                next_obs_seq.append(next_obs)

                # Get done flag
                done_seq.append(episode.done[curr_timestep])

            # Pad sequences to max length if needed
            if seq_len > 0:
                while len(obs_seq) < seq_len:
                    obs_seq.append(obs_seq[-1] if obs_seq else np.zeros_like(obs_seq[0]))
                    action_seq.append(action_seq[-1] if action_seq else np.zeros_like(action_seq[0]))
                    reward_seq.append(reward_seq[-1] if reward_seq else np.zeros_like(reward_seq[0]))
                    next_obs_seq.append(next_obs_seq[-1] if next_obs_seq else np.zeros_like(next_obs_seq[0]))
                    done_seq.append(True)  # Mark padded timesteps as done

            # Create mask for valid timesteps
            mask = np.ones(len(obs_seq), dtype=bool)
            if seq_len > 0 and len(obs_seq) < seq_len:
                mask[len(obs_seq):] = False

            batch_obs.append(np.array(obs_seq))
            batch_actions.append(np.array(action_seq))
            batch_rewards.append(np.array(reward_seq))
            batch_next_obs.append(np.array(next_obs_seq))
            batch_dones.append(np.array(done_seq))
            batch_masks.append(mask)

        # Convert to tensors
        result = {
            'obs': torch.FloatTensor(np.array(batch_obs)).to(self.device),
            'action': torch.FloatTensor(np.array(batch_actions)).to(self.device),
            'reward': torch.FloatTensor(np.array(batch_rewards)).to(self.device),
            'next_obs': torch.FloatTensor(np.array(batch_next_obs)).to(self.device),
            'done': torch.BoolTensor(np.array(batch_dones)).to(self.device),
            'mask': torch.BoolTensor(np.array(batch_masks)).to(self.device)
        }

        if use_per:
            result['priorities'] = torch.FloatTensor(priorities).to(self.device)
            result['indices'] = torch.LongTensor(indices).to(self.device)

        return result

    def _sample_uniform(self, batch_size: int, seq_len: int) -> List[Tuple[int, int]]:
        """Sample episode and timestep indices uniformly."""
        indices = []

        for _ in range(batch_size):
            # Sample random episode
            episode_idx = np.random.randint(len(self.episodes))
            episode_len = self.episode_lengths[episode_idx]

            # Sample random timestep (ensure we have enough steps for sequence)
            max_start_timestep = episode_len - 1  # At least 1 step
            if seq_len > 1:
                max_start_timestep = max(0, episode_len - seq_len)

            timestep = np.random.randint(0, max_start_timestep + 1)
            indices.append((episode_idx, timestep))

        return indices

    def _sample_with_priorities(
        self,
        batch_size: int,
        seq_len: int
    ) -> Tuple[List[Tuple[int, int]], np.ndarray]:
        """Sample with prioritized experience replay."""
        if not self.use_per or len(self.priorities) == 0:
            indices = self._sample_uniform(batch_size, seq_len)
            priorities = np.ones(len(indices))
            return indices, priorities

        # Collect all priorities
        all_priorities = []
        episode_timestep_map = []

        for ep_idx, ep_priorities in enumerate(self.priorities):
            episode_len = len(ep_priorities)
            max_start_timestep = max(0, episode_len - seq_len)

            for t in range(max_start_timestep + 1):
                all_priorities.append(ep_priorities[t])
                episode_timestep_map.append((ep_idx, t))

        # Convert to probabilities
        priorities = np.array(all_priorities)
        probs = priorities ** self.per_alpha
        probs /= probs.sum()

        # Sample indices
        sampled_indices = np.random.choice(
            len(episode_timestep_map),
            size=batch_size,
            p=probs,
            replace=len(episode_timestep_map) > batch_size
        )

        # Get episode and timestep indices
        sampled_ep_timesteps = [episode_timestep_map[idx] for idx in sampled_indices]
        sampled_priorities = priorities[sampled_indices]

        # Update beta for importance sampling
        self.per_beta = min(1.0, self.per_beta + self.per_beta_increment)

        return sampled_ep_timesteps, sampled_priorities

    def update_priorities(self, indices: torch.Tensor, priorities: torch.Tensor):
        """
        Update priorities for PER.

        Args:
            indices: Episode and timestep indices (batch_size, 2)
            priorities: New priority values (batch_size,)
        """
        if not self.use_per:
            return

        priorities = priorities.cpu().numpy()
        indices = indices.cpu().numpy()

        for i, (ep_idx, t_idx) in enumerate(indices):
            if ep_idx < len(self.priorities):
                self.priorities[ep_idx][t_idx] = priorities[i] + self.per_eps

                # Update max priority
                self.max_priority = max(self.max_priority, priorities[i])

    def get_stats(self) -> Dict[str, Any]:
        """Get buffer statistics."""
        num_episodes = len(self.episodes)
        total_steps = sum(self.episode_lengths)

        stats = {
            'num_episodes': num_episodes,
            'total_steps': total_steps,
            'avg_episode_length': total_steps / max(1, num_episodes),
            'max_episode_length': max(self.episode_lengths) if self.episode_lengths else 0,
            'min_episode_length': min(self.episode_lengths) if self.episode_lengths else 0,
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim,
            'num_agents': self.num_agents,
            'frame_stack': self.frame_stack,
            'device': self.device,
            'use_per': self.use_per
        }

        if self.normalize_obs and self.obs_mean is not None:
            stats['obs_mean'] = self.obs_mean.copy()
            stats['obs_std'] = self.obs_std.copy()

        if self.normalize_rewards and self.reward_mean is not None:
            stats['reward_mean'] = self.reward_mean
            stats['reward_std'] = self.reward_std

        return stats

    def save(self, filepath: str):
        """Save buffer to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        data = {
            'episodes': list(self.episodes),
            'episode_lengths': list(self.episode_lengths),
            'episode_boundaries': self.episode_boundaries,
            'obs_mean': self.obs_mean,
            'obs_std': self.obs_std,
            'reward_mean': self.reward_mean,
            'reward_std': self.reward_std,
            'config': {
                'obs_dim': self.obs_dim,
                'action_dim': self.action_dim,
                'num_agents': self.num_agents,
                'max_buffer_size': self.max_buffer_size,
                'max_episode_length': self.max_episode_length,
                'frame_stack': self.frame_stack,
                'device': self.device,
                'use_per': self.use_per,
                'per_alpha': self.per_alpha,
                'per_beta': self.per_beta,
                'normalize_obs': self.normalize_obs,
                'normalize_rewards': self.normalize_rewards
            }
        }

        if self.use_per:
            data['priorities'] = list(self.priorities)
            data['max_priority'] = self.max_priority

        with open(filepath, 'wb') as f:
            pickle.dump(data, f)

        print(f"Buffer saved to {filepath}")

    def load(self, filepath: str):
        """Load buffer from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)

        self.episodes = deque(data['episodes'], maxlen=self.max_buffer_size)
        self.episode_lengths = deque(data['episode_lengths'], maxlen=self.max_buffer_size)
        self.episode_boundaries = data.get('episode_boundaries', [])

        self.obs_mean = data.get('obs_mean')
        self.obs_std = data.get('obs_std')
        self.reward_mean = data.get('reward_mean')
        self.reward_std = data.get('reward_std')

        if self.use_per and 'priorities' in data:
            self.priorities = deque(data['priorities'], maxlen=self.max_buffer_size)
            self.max_priority = data.get('max_priority', 1.0)

        print(f"Buffer loaded from {filepath}. Episodes: {len(self.episodes)}, Steps: {sum(self.episode_lengths)}")


class WorldModelDataset(Dataset):
    """
    PyTorch Dataset for world model training with the CentralizedWorldModelReplayBuffer.

    This dataset provides efficient sampling of sequences for training GRU-based world models.
    It supports variable sequence lengths and prioritized experience replay.
    """

    def __init__(
        self,
        replay_buffer: CentralizedWorldModelReplayBuffer,
        seq_len_range: Tuple[int, int] = (1, 10),
        overlap_ratio: float = 0.5,
        min_episode_length: int = 5,
        use_per: Optional[bool] = None
    ):
        """
        Initialize the dataset.

        Args:
            replay_buffer: The replay buffer to sample from
            seq_len_range: Range of sequence lengths (min, max)
            overlap_ratio: Overlap ratio between consecutive sequences (0.0 to 1.0)
            min_episode_length: Minimum episode length to consider
            use_per: Whether to use prioritized sampling
        """
        self.buffer = replay_buffer
        self.min_seq_len, self.max_seq_len = seq_len_range
        self.overlap_ratio = overlap_ratio
        self.min_episode_length = min_episode_length
        self.use_per = use_per if use_per is not None else replay_buffer.use_per

        # Pre-compute all possible sequence indices for efficient sampling
        self.sequence_indices = self._generate_sequence_indices()

    def _generate_sequence_indices(self) -> List[Tuple[int, int, int, float]]:
        """
        Generate all possible (episode_idx, start_timestep, seq_len, priority) tuples.

        Returns:
            List of (episode_idx, start_timestep, seq_len, priority) tuples
        """
        sequence_indices = []

        for ep_idx, episode_length in enumerate(self.buffer.episode_lengths):
            if episode_length < self.min_episode_length:
                continue

            # Get episode priorities if using PER
            if self.use_per and hasattr(self.buffer, 'priorities'):
                episode_priorities = self.buffer.priorities[ep_idx]
            else:
                episode_priorities = np.ones(episode_length)

            # Generate sequences of different lengths
            for seq_len in range(self.min_seq_len, min(self.max_seq_len + 1, episode_length + 1)):
                # Calculate step size based on overlap ratio
                step_size = max(1, int(seq_len * (1 - self.overlap_ratio)))

                # Generate starting positions
                max_start = episode_length - seq_len
                for start_t in range(0, max_start + 1, step_size):
                    # For PER, use average priority over sequence
                    seq_priority = np.mean(episode_priorities[start_t:start_t + seq_len])
                    sequence_indices.append((ep_idx, start_t, seq_len, seq_priority))

        return sequence_indices

    def __len__(self) -> int:
        return len(self.sequence_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.

        Args:
            idx: Index of the sequence to retrieve

        Returns:
            Dictionary containing the training sample
        """
        ep_idx, start_t, seq_len, priority = self.sequence_indices[idx]
        episode = self.buffer.episodes[ep_idx]

        # Extract sequence data
        obs_seq = []
        action_seq = []
        reward_seq = []
        next_obs_seq = []
        done_seq = []

        for t in range(seq_len):
            timestep = start_t + t

            # Get observation with frame stacking
            obs = self.buffer._get_obs_with_frame_stack(ep_idx, timestep)
            obs_seq.append(obs)

            # Get action
            action_seq.append(episode.action[timestep])

            # Get reward
            reward = episode.reward[timestep]
            reward_seq.append(reward)

            # Get next observation
            if timestep + 1 < len(episode):
                next_obs = self.buffer._get_obs_with_frame_stack(ep_idx, timestep + 1)
            else:
                # Episode boundary - repeat last observation
                next_obs = obs
            next_obs_seq.append(next_obs)

            # Get done flag
            done_seq.append(episode.done[timestep])

        # Apply normalization if enabled
        obs_array = np.array(obs_seq)
        next_obs_array = np.array(next_obs_seq)
        reward_array = np.array(reward_seq)
        
        if self.buffer.normalize_obs:
            obs_array = self.buffer.normalize_observation(obs_array)
            next_obs_array = self.buffer.normalize_observation(next_obs_array)
        
        if self.buffer.normalize_rewards:
            reward_array = self.buffer.normalize_reward(reward_array)

        # Convert to tensors
        sample = {
            'obs': torch.FloatTensor(obs_array),
            'action': torch.FloatTensor(np.array(action_seq)),
            'reward': torch.FloatTensor(reward_array),
            'next_obs': torch.FloatTensor(next_obs_array),
            'done': torch.BoolTensor(np.array(done_seq)),
            'seq_len': torch.LongTensor([seq_len]),
            'episode_idx': torch.LongTensor([ep_idx]),
            'start_timestep': torch.LongTensor([start_t])
        }

        # Add priority information if using PER
        if self.use_per and hasattr(self.buffer, 'priorities'):
            priority = self.buffer.priorities[ep_idx][start_t]
            sample['priority'] = torch.FloatTensor([priority])

        return sample


def world_model_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for variable-length sequences in world model training.

    Args:
        batch: List of samples from WorldModelDataset

    Returns:
        Collated batch with padded sequences
    """
    if not batch:
        return {}

    # Find maximum sequence length in the batch
    max_seq_len = max(item['seq_len'].item() for item in batch)

    # Get dimensions from first sample
    batch_size = len(batch)
    obs_dim = batch[0]['obs'].shape[-1]
    action_dim = batch[0]['action'].shape[-1]
    reward_dim = batch[0]['reward'].shape[-1]
    done_dim = batch[0]['done'].shape[-1]

    # Initialize padded tensors
    obs_batch = torch.zeros(batch_size, max_seq_len, obs_dim, dtype=torch.float32)
    action_batch = torch.zeros(batch_size, max_seq_len, action_dim, dtype=torch.float32)
    reward_batch = torch.zeros(batch_size, max_seq_len, reward_dim, dtype=torch.float32)
    next_obs_batch = torch.zeros(batch_size, max_seq_len, obs_dim, dtype=torch.float32)
    done_batch = torch.zeros(batch_size, max_seq_len, done_dim, dtype=torch.bool)
    mask_batch = torch.zeros(batch_size, max_seq_len, dtype=torch.bool)

    # Collect metadata
    seq_lens = []
    episode_indices = []
    start_timesteps = []
    priorities = []

    for i, item in enumerate(batch):
        seq_len = item['seq_len'].item()

        # Copy data (no padding needed at the end since we use mask)
        obs_batch[i, :seq_len] = item['obs']
        action_batch[i, :seq_len] = item['action']
        reward_batch[i, :seq_len] = item['reward']
        next_obs_batch[i, :seq_len] = item['next_obs']
        done_batch[i, :seq_len] = item['done']
        mask_batch[i, :seq_len] = True

        # Collect metadata
        seq_lens.append(seq_len)
        episode_indices.append(item['episode_idx'].item())
        start_timesteps.append(item['start_timestep'].item())

        if 'priority' in item:
            priorities.append(item['priority'].item())

    result = {
        'obs': obs_batch,
        'action': action_batch,
        'reward': reward_batch,
        'next_obs': next_obs_batch,
        'done': done_batch,
        'mask': mask_batch,
        'seq_lens': torch.LongTensor(seq_lens),
        'episode_indices': torch.LongTensor(episode_indices),
        'start_timesteps': torch.LongTensor(start_timesteps)
    }

    if priorities:
        result['priorities'] = torch.FloatTensor(priorities)

    return result


class WorldModelDataLoader:
    """
    DataLoader wrapper for world model training with additional functionality.

    This class provides a convenient interface for creating DataLoaders with
    the appropriate collate function and sampling strategies for world model training.
    It supports prioritized experience replay (PER) by using a custom sampler
    that samples sequences based on their priorities.
    """

    def __init__(
        self,
        replay_buffer: CentralizedWorldModelReplayBuffer,
        batch_size: int = 32,
        seq_len_range: Tuple[int, int] = (1, 10),
        overlap_ratio: float = 0.5,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = False
    ):
        """
        Initialize the data loader.

        Args:
            replay_buffer: The replay buffer to sample from
            batch_size: Batch size for training
            seq_len_range: Range of sequence lengths
            overlap_ratio: Overlap ratio for sequence sampling
            shuffle: Whether to shuffle the data
            num_workers: Number of worker processes
            pin_memory: Whether to pin memory for faster GPU transfer
            drop_last: Whether to drop the last incomplete batch
        """
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.seq_len_range = seq_len_range
        self.overlap_ratio = overlap_ratio
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last

        self._dataset = None
        self._dataloader = None

    def create_dataloader(self) -> DataLoader:
        """
        Create a new DataLoader with current settings.

        Returns:
            PyTorch DataLoader for world model training
        """
        self._dataset = WorldModelDataset(
            replay_buffer=self.replay_buffer,
            seq_len_range=self.seq_len_range,
            overlap_ratio=self.overlap_ratio,
            use_per=self.replay_buffer.use_per
        )

        # Create sampler for PER if enabled
        if self.replay_buffer.use_per:
            # Convert priorities to probabilities
            priorities = np.array([idx[3] for idx in self._dataset.sequence_indices])
            probs = priorities ** self.replay_buffer.per_alpha
            probs /= probs.sum()
            
            sampler = torch.utils.data.WeightedRandomSampler(
                weights=probs,
                num_samples=len(self._dataset),
                replacement=True
            )
            shuffle = False  # Don't shuffle when using sampler
        else:
            sampler = None
            shuffle = self.shuffle

        self._dataloader = DataLoader(
            self._dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.num_workers,
            collate_fn=world_model_collate_fn,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last
        )

        return self._dataloader

    def get_dataloader(self) -> DataLoader:
        """
        Get the current DataLoader, creating it if necessary.

        Returns:
            PyTorch DataLoader
        """
        if self._dataloader is None:
            return self.create_dataloader()
        return self._dataloader

    def refresh_dataset(self):
        """Refresh the dataset (useful when buffer has been updated)."""
        self._dataset = None
        self._dataloader = None

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over the data loader."""
        return iter(self.get_dataloader())

    def __len__(self) -> int:
        """Get the number of batches."""
        return len(self.get_dataloader())


# Convenience function for creating a world model data loader
def create_world_model_dataloader(
    replay_buffer: CentralizedWorldModelReplayBuffer,
    batch_size: int = 32,
    seq_len_range: Tuple[int, int] = (1, 10),
    overlap_ratio: float = 0.5,
    **kwargs
) -> WorldModelDataLoader:
    """
    Convenience function to create a WorldModelDataLoader.

    Args:
        replay_buffer: The replay buffer to sample from
        batch_size: Batch size for training
        seq_len_range: Range of sequence lengths
        overlap_ratio: Overlap ratio for sequence sampling
        **kwargs: Additional arguments for WorldModelDataLoader

    Returns:
        Configured WorldModelDataLoader
    """
    return WorldModelDataLoader(
        replay_buffer=replay_buffer,
        batch_size=batch_size,
        seq_len_range=seq_len_range,
        overlap_ratio=overlap_ratio,
        **kwargs
    )
