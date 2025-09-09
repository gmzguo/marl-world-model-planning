#!/usr/bin/env python3
"""
Standalone World Model Training Script with Random Actions for Google Research Football

This script trains a centralized world model using uniformly random joint actions
and visualizes the training progress and prediction quality.
"""

import torch
import numpy as np
import os
import sys
import argparse
import time
from collections import defaultdict, deque
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import pickle
from render_GRF import render_from_observation

# Add the project root to path
sys.path.append('.')

from onpolicy.envs.football.Football_Env import FootballEnv
from onpolicy.envs.env_wrappers import SubprocVecEnv, DummyVecEnv
from onpolicy.algorithms.world_model.centralized_world_model_replay_buffer import (
    CentralizedWorldModelReplayBuffer,
    create_world_model_dataloader,
    Episode
)
from onpolicy.algorithms.world_model.gru_world_model import GRUWorldModel, WorldModelTrainer
from onpolicy.algorithms.world_model.mappo_integration import MAPPOCentralizedWorldModelAdapter


class RandomActionWorldModelTrainer:
    """
    Standalone trainer for centralized world model using random actions.
    
    This class collects experience from the environment using uniformly random
    joint actions and trains a GRU-based world model to predict future states.
    """
    
    def __init__(
        self,
        scenario_name: str = "academy_run_pass_and_shoot_with_keeper",
        num_agents: int = 2,
        obs_dim: int = 115,
        action_dim: int = 1,
        vocab_size: int = 19,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        num_layers: int = 2,
        learning_rate: float = 1e-3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        max_buffer_size: int = 10000,
        max_episode_length: int = 200,
        batch_size: int = 32,
        horizon: int = 5,
        world_model_train_epochs: int = 10,
        save_dir: str = "./world_model_random_training",
        n_rollout_threads: int = 4
    ):
        """
        Initialize the random action world model trainer.
        
        Args:
            scenario_name: Football scenario to use
            num_agents: Number of agents in the environment
            obs_dim: Observation dimension (115 for GRF simple115v2)
            action_dim: Action dimension per agent (1 for discrete)
            vocab_size: Size of action vocabulary (19 for GRF)
            hidden_dim: Hidden dimension for GRU
            latent_dim: Latent dimension for encoders
            num_layers: Number of GRU layers
            learning_rate: Learning rate for world model
            device: Device to use ('cpu' or 'cuda')
            max_buffer_size: Maximum number of episodes in replay buffer
            max_episode_length: Maximum length of episodes
            batch_size: Batch size for training
            horizon: Sequence length for training
            world_model_train_epochs: Number of epochs per training step
            save_dir: Directory to save models and results
        """
        self.scenario_name = scenario_name
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.vocab_size = vocab_size
        self.device = device
        self.max_episode_length = max_episode_length
        self.batch_size = batch_size
        self.horizon = horizon
        self.world_model_train_epochs = world_model_train_epochs
        self.save_dir = save_dir
        self.n_rollout_threads = n_rollout_threads
        self.episode_length = 200
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Create vectorized environments
        self.envs = self._create_vectorized_environments()
        
        # Create evaluation environment (separate from training)
        self.eval_env = self._create_single_eval_env()
        
        # Create replay buffer (without normalization)
        self.replay_buffer = self._create_replay_buffer(max_buffer_size)
        
        # Create world model adapter
        self.world_model_adapter = self._create_world_model_adapter(
            hidden_dim, latent_dim, num_layers, learning_rate
        )
        
        # Training tracking
        self.training_stats = {
            'episodes_collected': 0,
            'total_steps': 0,
            'training_iterations': 0,
            'losses': [],
            'episode_lengths': [],
            'collection_times': [],
            'training_times': []
        }
        
        # Episode tracking for vectorized environments (following football_runner pattern)
        self.world_model_current_episode_obs = []
        self.world_model_current_episode_actions = []
        self.world_model_current_episode_rewards = []
        self.world_model_current_episode_dones = []
        
        print("🤖 Random Action World Model Trainer Initialized")
        print(f"   Scenario: {scenario_name}")
        print(f"   Agents: {num_agents}, Obs dim: {obs_dim}, Action vocab: {vocab_size}")
        print(f"   Device: {device}")
        print(f"   Parallel environments: {n_rollout_threads}")
        print(f"   Buffer size: {max_buffer_size}, Episode length: {max_episode_length}")
        print(f"   Batch size: {batch_size}, Horizon: {horizon}")
        print(f"   🚫 Normalization: DISABLED (raw obs/rewards)")
        print(f"   Save directory: {save_dir}")
    
    def _create_vectorized_environments(self):
        """Create vectorized environments following the football training pattern."""
        def get_env_fn(rank):
            def init_env():
                config = type('Config', (), {})()
                config.env_name = "Football"
                config.scenario_name = self.scenario_name
                config.num_agents = self.num_agents
                config.use_centralized_V = True
                config.use_obs_instead_of_state = False
                config.representation = "simple115v2"
                config.rewards = "scoring,checkpoints"
                config.episode_length = self.max_episode_length
                
                # Additional required attributes
                config.use_render = False
                config.save_videos = False
                config.save_gifs = False
                config.use_stacked_frames = False
                config.smm_width = 96
                config.smm_height = 72
                config.dump_frequency = 0
                config.video_dir = None
                config.remove_redundancy = False
                config.zero_feature = False
                config.share_reward = False
                
                env = FootballEnv(config)
                env.seed(42 + rank * 1000)  # Different seed for each env
                return env
            return init_env
        
        if self.n_rollout_threads == 1:
            return DummyVecEnv([get_env_fn(0)])
        else:
            return SubprocVecEnv([get_env_fn(i) for i in range(self.n_rollout_threads)])
    
    def _create_single_eval_env(self):
        """Create a single environment for evaluation (separate from training environments)."""
        config = type('Config', (), {})()
        config.env_name = "Football"
        config.scenario_name = self.scenario_name
        config.num_agents = self.num_agents
        config.use_centralized_V = True
        config.use_obs_instead_of_state = False
        config.representation = "simple115v2"
        config.rewards = "scoring,checkpoints"
        config.episode_length = self.max_episode_length
        
        # Additional required attributes
        config.use_render = False
        config.save_videos = False
        config.save_gifs = False
        config.use_stacked_frames = False
        config.smm_width = 96
        config.smm_height = 72
        config.dump_frequency = 0
        config.video_dir = None
        config.remove_redundancy = False
        config.zero_feature = False
        config.share_reward = False
        
        from onpolicy.envs.football.Football_Env import FootballEnv
        env = FootballEnv(config)
        env.seed(99999)  # Different seed for evaluation
        return env
    
    def _create_replay_buffer(self, max_buffer_size: int) -> CentralizedWorldModelReplayBuffer:
        """Create the centralized replay buffer."""
        # Create a minimal config object
        cfg = type('Config', (), {
            'device': self.device,
            'modality': 'state',
            'obs_shape': (self.obs_dim,),
            'action_dim': self.num_agents * self.action_dim,
            'episode_length': self.max_episode_length,
            'horizon': self.horizon,
            'frame_stack': 1,
            'per_alpha': 0.6,
            'per_beta': 0.4,
            'train_steps': 1000000,
            'max_buffer_size': max_buffer_size
        })()
        
        buffer = CentralizedWorldModelReplayBuffer(
            cfg=cfg,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_agents=self.num_agents,
            max_buffer_size=max_buffer_size,
            max_episode_length=self.max_episode_length,
            frame_stack=1,
            device=self.device,
            use_per=False,
            per_alpha=0.6,
            per_beta=0.4,
            normalize_obs=False,
            normalize_rewards=False
        )
        
        return buffer
    
    def _create_world_model_adapter(
        self, hidden_dim: int, latent_dim: int, num_layers: int, learning_rate: float
    ) -> MAPPOCentralizedWorldModelAdapter:
        """Create the world model adapter."""
        adapter = MAPPOCentralizedWorldModelAdapter(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_agents=self.num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            learning_rate=learning_rate,
            device=self.device,
            train_world_model=True,
            world_model_update_freq=1,
            max_seq_len=self.horizon,
            predict_reward=True,
            predict_done=True,
            reward_loss_weight=0.3,
            done_loss_weight=0.1,
            buffer_size=10000,
            batch_size=self.batch_size,
            normalize_obs=False,
            normalize_rewards=False,
            use_per=True,
            per_alpha=0.6,
            per_beta=0.4,
            frame_stack=1,
            max_episode_length=self.max_episode_length,
            replay_buffer=self.replay_buffer,  # Use our external buffer
            horizon=self.horizon,
            world_model_train_epochs=self.world_model_train_epochs,
            vocab_size=self.vocab_size,
            env="football",
        )
        
        return adapter
    
    def sample_random_joint_actions(self) -> np.ndarray:
        """Sample uniformly random joint actions for all agents across all environments."""
        return np.random.randint(0, self.vocab_size, size=(self.n_rollout_threads, self.num_agents))
    
    def collect_episodes_until_target(self, target_new_episodes: int) -> Dict:
        """
        Collect episodes following football_runner pattern: run for episode_length steps then finish.
        Each episode completion adds n_envs * n_agents episodes to buffer.
        
        Returns:
            Dictionary with collection statistics
        """
        start_time = time.time()
        initial_buffer_size = len(self.replay_buffer.episodes)
        total_episode_reward = 0.0
        episodes_completed = 0
        
        while len(self.replay_buffer.episodes) - initial_buffer_size < target_new_episodes:
            # Reset environments and start new episode
            obs = self.envs.reset()  # (n_envs, n_agents, obs_dim)
            self._start_world_model_episode(obs)
            
            episode_rewards = 0.0
            
            # Run for exactly episode_length steps (like football_runner)
            for step in range(self.episode_length):
                # Sample random joint actions for all environments
                actions = self.sample_random_joint_actions()  # (n_envs, n_agents)
                
                # Take environment step
                obs, rewards, dones, infos = self.envs.step(actions)
                
                # Store step for world model
                self._store_world_model_step(obs, actions, rewards, dones)
                
                # Accumulate rewards
                episode_rewards += np.sum(rewards)
                
                self.training_stats['total_steps'] += self.n_rollout_threads
            
            # Finish episode after episode_length steps (adds n_envs * n_agents episodes to buffer)
            episodes_added = self._finish_world_model_episode()
            episodes_completed += 1
            total_episode_reward += episode_rewards
            
            print(f"✅ {episodes_added} world model episodes collected (episode {episodes_completed}), buffer_size={len(self.replay_buffer.episodes)}")
        
        # Update statistics
        collection_time = time.time() - start_time
        final_buffer_size = len(self.replay_buffer.episodes)
        episodes_collected = final_buffer_size - initial_buffer_size
        self.training_stats['episodes_collected'] += episodes_collected
        self.training_stats['collection_times'].append(collection_time)
        
        return {
            'episodes_collected': episodes_collected,
            'avg_episode_reward': total_episode_reward / max(1, episodes_completed),
            'collection_time': collection_time,
            'steps_per_episode': self.episode_length
        }
    
    def _start_world_model_episode(self, obs):
        """Start tracking a new episode for world model (following football_runner pattern)."""
        self.world_model_current_episode_obs = [obs.copy()]  # (n_envs, n_agents, obs_dim)
        self.world_model_current_episode_actions = []
        self.world_model_current_episode_rewards = []
        self.world_model_current_episode_dones = []
    
    def _store_world_model_step(self, obs, actions, rewards, dones):
        """Store a step for world model episode tracking (following football_runner pattern)."""
        self.world_model_current_episode_obs.append(obs.copy())
        self.world_model_current_episode_actions.append(actions.copy())
        self.world_model_current_episode_rewards.append(rewards.copy())
        self.world_model_current_episode_dones.append(dones.copy())
    
    def _finish_world_model_episode(self):
        """Finish the current episode and add it to the world model buffer (following football_runner pattern)."""
        if (self.replay_buffer is None or 
            not hasattr(self, 'world_model_current_episode_obs') or 
            len(self.world_model_current_episode_obs) <= 1):
            return

        try:
            # Convert lists to numpy arrays
            obs_array = np.array(self.world_model_current_episode_obs)  # (episode_length+1, n_envs, n_agents, obs_dim)
            action_array = np.array(self.world_model_current_episode_actions)  # (episode_length, n_envs, n_agents)
            reward_array = np.array(self.world_model_current_episode_rewards)  # (episode_length, n_envs, n_agents)
            done_array = np.array(self.world_model_current_episode_dones)  # (episode_length, n_envs, n_agents)
            
            # Remove the last observation to match action/reward length
            obs_array = obs_array[:-1]  # Now (episode_length, n_envs, n_agents, obs_dim)
            
            # Ensure proper shapes
            if reward_array.ndim == 3:
                reward_array = reward_array[..., np.newaxis]  # (episode_length, n_envs, n_agents, 1)
            if done_array.ndim == 3:
                done_array = done_array[..., np.newaxis]  # (episode_length, n_envs, n_agents, 1)
            
            # Process each environment and each agent separately
            n_envs = obs_array.shape[1]
            n_agents = obs_array.shape[2]
            episodes_added = 0
            
            for env_idx in range(n_envs):
                for agent_idx in range(n_agents):
                    # Extract data for this environment and agent
                    agent_obs = obs_array[:, env_idx, agent_idx, :]  # (episode_length, obs_dim)
                    env_actions = action_array[:, env_idx, :]  # (episode_length, n_agents) - joint actions
                    env_rewards = reward_array[:, env_idx, :, :]  # (episode_length, n_agents, 1)
                    env_dones = done_array[:, env_idx, :, :]  # (episode_length, n_agents, 1)
                    
                    # Convert to required format for world model
                    agent_rewards = env_rewards[:, agent_idx:agent_idx+1, :]  # (episode_length, 1, 1)
                    agent_dones = env_dones[:, agent_idx:agent_idx+1, :]      # (episode_length, 1, 1)
                    
                    # Squeeze to remove the middle dimension  
                    agent_rewards = agent_rewards.squeeze(1)  # (episode_length, 1)
                    agent_dones = agent_dones.squeeze(1).astype(np.float32)    # (episode_length, 1)
                    
                    # Create episode with this agent's observations, joint actions, and agent's rewards/dones
                    episode = Episode(
                        obs=agent_obs,      # (episode_length, obs_dim) - agent's specific observations
                        action=env_actions, # (episode_length, n_agents) - joint actions
                        reward=agent_rewards, # (episode_length, 1) - agent's specific reward
                        done=agent_dones    # (episode_length, 1) - agent's specific done
                    )
                    
                    self.replay_buffer.add_episode(episode)
                    episodes_added += 1
            
            print(f"✅ {episodes_added} world model episodes collected (length={len(obs_array)}), buffer_size={len(self.replay_buffer.episodes)}")

        except Exception as e:
            print(f"❌ Failed to finish world model episode: {e}")
            import traceback
            traceback.print_exc()

        # Reset for next episode
        self.world_model_current_episode_obs = []
        self.world_model_current_episode_actions = []
        self.world_model_current_episode_rewards = []
        self.world_model_current_episode_dones = []

        return episodes_added
    
    def train_world_model(self) -> Dict:
        """
        Train the world model on collected data.
        
        Returns:
            Dictionary with training losses
        """
        if len(self.replay_buffer.episodes) < 10:  # Need minimum episodes
            return {}
        
        start_time = time.time()
        
        # Train world model
        losses = self.world_model_adapter.train_world_model_step()
        
        if losses:
            training_time = time.time() - start_time
            self.training_stats['training_iterations'] += 1
            self.training_stats['losses'].append(losses)
            self.training_stats['training_times'].append(training_time)
        
        return losses
    
    def run_training(
        self,
        num_episodes: int = 1000,
        train_every: int = 10,
        eval_every: int = 100,
        save_every: int = 200,
        log_every: int = 20
    ):
        """
        Run the full training loop.
        
        Args:
            num_episodes: Total number of episodes to collect
            train_every: Train world model every N episodes
            eval_every: Evaluate world model every N episodes
            save_every: Save models every N episodes
            log_every: Log progress every N episodes
        """
        print(f"\n🚀 Starting training for {num_episodes} episodes...")
        print(f"   Train every: {train_every} episodes")
        print(f"   Eval every: {eval_every} episodes")
        print(f"   Save every: {save_every} episodes")
        
        recent_episode_rewards = deque(maxlen=10000)
        recent_episode_lengths = deque(maxlen=10000)
        
        episodes_collected = 0
        while episodes_collected < num_episodes:
            # Collect batch of episodes - just run environments until episodes finish
            collection_stats = self.collect_episodes_until_target(train_every)
            
            # Episodes collected = actual episodes in replay buffer
            episodes_collected = len(self.replay_buffer.episodes)
            
            recent_episode_rewards.append(collection_stats['avg_episode_reward'])
            recent_episode_lengths.append(collection_stats['steps_per_episode'])
            
            # Train world model
            if episodes_collected >= train_every and episodes_collected % train_every == 0:
                train_losses = self.train_world_model()
                
                if train_losses and log_every > 0 and episodes_collected % log_every == 0:
                    print(f"\n📊 Episodes {episodes_collected}:")
                    print(f"   Buffer: {len(self.replay_buffer.episodes)} episodes, {sum(self.replay_buffer.episode_lengths)} steps")
                    print(f"   Recent avg reward: {np.mean(recent_episode_rewards):.3f}")
                    print(f"   Recent avg length: {np.mean(recent_episode_lengths):.1f}")
                    
                    if 'wm_total_loss' in train_losses:
                        print(f"   WM total loss: {train_losses['wm_total_loss']:.6f}")
                    if 'wm_state_loss' in train_losses:
                        print(f"   WM state loss: {train_losses['wm_state_loss']:.6f}")
                    if 'wm_reward_loss' in train_losses:
                        print(f"   WM reward loss: {train_losses['wm_reward_loss']:.6f}")
                    if 'world_model_training_time' in train_losses:
                        print(f"   Training time: {train_losses['world_model_training_time']:.2f}s")
            
            # Evaluate world model
            if episodes_collected % eval_every == 0 and episodes_collected > 0:
                print(f"\n🔍 Evaluating world model at episode {episodes_collected}...")
                eval_results = self.evaluate_world_model(num_eval_episodes=3)
                self._print_evaluation_results(eval_results)
            
            # Save models
            if episodes_collected % save_every == 0 and episodes_collected > 0:
                self.save_models(episodes_collected)
            
            # Simple progress indicator  
            if log_every > 0 and episodes_collected % log_every == 0:
                buffer_size = len(self.replay_buffer.episodes)
                print(f"Buffer episodes: {buffer_size}/{num_episodes} (target), actual episodes collected from {self.n_rollout_threads} envs × {self.num_agents} agents")
        
        print(f"\n✅ Training completed!")
        print(f"   Final buffer size: {len(self.replay_buffer.episodes)} episodes")
        print(f"   Total environment steps: {self.training_stats['total_steps']}")
        print(f"   Training iterations: {self.training_stats['training_iterations']}")
        print(f"   Episodes per environment finish: {self.n_rollout_threads} envs × {self.num_agents} agents = {self.n_rollout_threads * self.num_agents} episodes")
        
        # Final save
        self.save_models(episodes_collected)
        
        # Create final visualizations
        self.create_training_visualizations()
        print("🔍 Creating simple prediction analysis...")
        self.create_simple_prediction_analysis()
    
    def evaluate_world_model(self, num_eval_episodes: int = 5) -> Dict:
        """
        Evaluate world model prediction quality.
        
        Args:
            num_eval_episodes: Number of episodes to use for evaluation
            
        Returns:
            Dictionary with evaluation results
        """
        if not self.world_model_adapter.train_world_model:
            return {}
        
        self.world_model_adapter.world_model.eval()
        
        prediction_errors = []
        state_errors = []
        reward_errors = []
        episode_results = []
        
        for episode in range(num_eval_episodes):
            try:
                # Reset evaluation environment (separate from training environments)
                obs = self.eval_env.reset()
                if isinstance(obs, list):
                    obs = obs[0]  # Remove batch dimension if present
                
                episode_errors = []
                episode_state_errors = []
                episode_reward_errors = []
                
                for step in range(min(20, self.max_episode_length)):  # Shorter evaluation
                    # Sample random action
                    actions = np.random.randint(0, self.vocab_size, size=self.num_agents)
                    
                    # Get world model prediction
                    try:
                        predicted_results = self._predict_next_state(obs, actions)
                        if not predicted_results:
                            break
                    except Exception as e:
                        print(f"Prediction failed: {e}")
                        break
                    
                    # Take actual environment step
                    try:
                        actual_next_obs, actual_rewards, dones, _ = self.eval_env.step(actions.tolist())
                        if isinstance(actual_next_obs, list):
                            actual_next_obs = actual_next_obs[0]
                        if isinstance(actual_rewards, list):
                            actual_rewards = actual_rewards[0]
                        if isinstance(dones, list):
                            dones = dones[0]
                    except Exception as e:
                        print(f"Environment step failed: {e}")
                        break
                    
                    # Compare predictions
                    global_obs = obs[0] if len(obs.shape) > 1 else obs
                    global_next_obs = actual_next_obs[0] if len(actual_next_obs.shape) > 1 else actual_next_obs
                    global_reward = np.sum(actual_rewards) if hasattr(actual_rewards, '__len__') else actual_rewards
                    
                    # Calculate prediction errors
                    if 'predicted_next_obs' in predicted_results:
                        state_error = np.mean(np.abs(predicted_results['predicted_next_obs'] - global_next_obs))
                        episode_state_errors.append(state_error)
                    
                    if 'predicted_reward' in predicted_results:
                        reward_error = abs(predicted_results['predicted_reward'] - global_reward)
                        episode_reward_errors.append(reward_error)
                    
                    overall_error = np.mean([
                        state_error if 'predicted_next_obs' in predicted_results else 0,
                        reward_error if 'predicted_reward' in predicted_results else 0
                    ])
                    episode_errors.append(overall_error)
                    
                    # Update state
                    obs = actual_next_obs
                    
                    # Check if episode is done
                    if (hasattr(dones, '__len__') and dones.any()) or (not hasattr(dones, '__len__') and dones):
                        break
                        
            except Exception as e:
                print(f"Evaluation episode {episode} failed: {e}")
                continue
            
            if episode_errors:
                prediction_errors.extend(episode_errors)
                state_errors.extend(episode_state_errors)
                reward_errors.extend(episode_reward_errors)
                
                episode_results.append({
                    'avg_error': np.mean(episode_errors),
                    'avg_state_error': np.mean(episode_state_errors) if episode_state_errors else 0,
                    'avg_reward_error': np.mean(episode_reward_errors) if episode_reward_errors else 0,
                    'episode_length': len(episode_errors)
                })
        
        return {
            'avg_prediction_error': np.mean(prediction_errors) if prediction_errors else 0,
            'std_prediction_error': np.std(prediction_errors) if prediction_errors else 0,
            'avg_state_error': np.mean(state_errors) if state_errors else 0,
            'avg_reward_error': np.mean(reward_errors) if reward_errors else 0,
            'num_predictions': len(prediction_errors),
            'episode_results': episode_results
        }
    
    def _predict_next_state(self, obs: np.ndarray, actions: np.ndarray) -> Dict:
        """Helper function to get world model predictions."""
        try:
            # Use first agent's observation as global observation
            global_obs = obs[0] if len(obs.shape) > 1 else obs
            
            # Convert to tensors
            obs_tensor = torch.FloatTensor(global_obs).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, obs_dim)
            actions_tensor = torch.FloatTensor(actions).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, num_agents)
            
            with torch.no_grad():
                predictions = self.world_model_adapter.world_model(obs_tensor, actions_tensor)
            
            results = {}
            if 'next_states' in predictions:
                results['predicted_next_obs'] = predictions['next_states'].squeeze().cpu().numpy()
            if 'rewards' in predictions:
                results['predicted_reward'] = predictions['rewards'].squeeze().cpu().numpy()
            if 'dones' in predictions:
                results['predicted_done'] = predictions['dones'].squeeze().cpu().numpy()
            
            return results
            
        except Exception as e:
            print(f"Warning: Prediction failed: {e}")
            return {}
    
    def _print_evaluation_results(self, eval_results: Dict):
        """Print evaluation results."""
        if not eval_results:
            print("   No evaluation results available")
            return
        
        print(f"   Predictions analyzed: {eval_results['num_predictions']}")
        print(f"   Avg prediction error: {eval_results['avg_prediction_error']:.6f}")
        print(f"   Std prediction error: {eval_results['std_prediction_error']:.6f}")
        print(f"   Avg state error: {eval_results['avg_state_error']:.6f}")
        print(f"   Avg reward error: {eval_results['avg_reward_error']:.6f}")
        
        # Error assessment
        avg_error = eval_results['avg_prediction_error']
        if avg_error < 0.01:
            print("   ✅ Excellent prediction quality")
        elif avg_error < 0.05:
            print("   ✅ Good prediction quality")
        elif avg_error < 0.1:
            print("   ⚠️  Moderate prediction quality")
        else:
            print("   ❌ Poor prediction quality")
    
    def save_models(self, episode: int):
        """Save world model and training statistics."""
        episode_dir = os.path.join(self.save_dir, f"episode_{episode}")
        os.makedirs(episode_dir, exist_ok=True)
        
        # Save world model
        if self.world_model_adapter.train_world_model:
            model_path = os.path.join(episode_dir, "world_model.pt")
            self.world_model_adapter.save_world_model(model_path)
        
        # Save training statistics
        stats_path = os.path.join(episode_dir, "training_stats.pkl")
        with open(stats_path, 'wb') as f:
            pickle.dump(self.training_stats, f)
        
        # Save buffer statistics
        buffer_stats = self.replay_buffer.get_stats()
        buffer_stats_path = os.path.join(episode_dir, "buffer_stats.pkl")
        with open(buffer_stats_path, 'wb') as f:
            pickle.dump(buffer_stats, f)
        
        print(f"   💾 Models saved to: {episode_dir}")
    
    def create_training_visualizations(self):
        """Create visualizations of training progress."""
        if not self.training_stats['losses']:
            print("No training data to visualize")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('World Model Training Progress (Random Actions)', fontsize=16)
        
        # Extract loss data
        total_losses = []
        state_losses = []
        reward_losses = []
        training_times = []
        
        for loss_dict in self.training_stats['losses']:
            if 'wm_total_loss' in loss_dict:
                total_losses.append(loss_dict['wm_total_loss'])
            if 'wm_state_loss' in loss_dict:
                state_losses.append(loss_dict['wm_state_loss'])
            if 'wm_reward_loss' in loss_dict:
                reward_losses.append(loss_dict['wm_reward_loss'])
            if 'world_model_training_time' in loss_dict:
                training_times.append(loss_dict['world_model_training_time'])
        
        # Plot 1: Total Loss
        if total_losses:
            axes[0, 0].plot(total_losses)
            axes[0, 0].set_title('Total Loss')
            axes[0, 0].set_xlabel('Training Iteration')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True)
        
        # Plot 2: State Loss
        if state_losses:
            axes[0, 1].plot(state_losses, color='orange')
            axes[0, 1].set_title('State Prediction Loss')
            axes[0, 1].set_xlabel('Training Iteration')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].grid(True)
        
        # Plot 3: Reward Loss
        if reward_losses:
            axes[0, 2].plot(reward_losses, color='green')
            axes[0, 2].set_title('Reward Prediction Loss')
            axes[0, 2].set_xlabel('Training Iteration')
            axes[0, 2].set_ylabel('Loss')
            axes[0, 2].grid(True)
        
        # Plot 4: Episode Length Distribution
        if self.training_stats['episode_lengths']:
            axes[1, 0].hist(self.training_stats['episode_lengths'], bins=30, alpha=0.7)
            axes[1, 0].set_title('Episode Length Distribution')
            axes[1, 0].set_xlabel('Episode Length')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].axvline(np.mean(self.training_stats['episode_lengths']), 
                             color='red', linestyle='--', 
                             label=f'Mean: {np.mean(self.training_stats["episode_lengths"]):.1f}')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Plot 5: Training Time per Iteration
        if training_times:
            axes[1, 1].plot(training_times, color='purple')
            axes[1, 1].set_title('Training Time per Iteration')
            axes[1, 1].set_xlabel('Training Iteration')
            axes[1, 1].set_ylabel('Time (seconds)')
            axes[1, 1].grid(True)
        
        # Plot 6: Buffer Growth
        episode_counts = list(range(1, len(self.training_stats['episode_lengths']) + 1))
        cumulative_steps = np.cumsum(self.training_stats['episode_lengths'])
        
        axes[1, 2].plot(episode_counts, cumulative_steps, color='brown')
        axes[1, 2].set_title('Cumulative Steps Collected')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Total Steps')
        axes[1, 2].grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.save_dir, "training_progress.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"📊 Training visualizations saved to: {plot_path}")
        plt.close()
    
    def create_prediction_analysis(self, num_test_episodes: int = 5, max_steps: int = 50):
        """
        Create detailed prediction analysis similar to analyze_world_model_predictions.py
        but using random actions instead of policy actions.
        """
        print(f"\n🔍 Creating prediction analysis with {num_test_episodes} test episodes...")
        
        if not self.world_model_adapter.train_world_model:
            print("World model training disabled, skipping analysis")
            return
        
        self.world_model_adapter.world_model.eval()
        
        all_results = []
        episode_data = []
        
        for episode in range(num_test_episodes):
            print(f"   Analyzing episode {episode + 1}/{num_test_episodes}...")
            
            # Reset environment
            obs = self.env.reset()[0]  # Remove batch dimension
            
            episode_obs = []
            episode_predicted_obs = []
            episode_actions = []
            episode_errors = []
            
            for step in range(max_steps):
                # Sample random action
                actions = self.sample_random_joint_action()
                
                # Get world model prediction
                global_obs = obs[0] if len(obs.shape) > 1 else obs
                predicted_results = self._predict_next_state(obs, actions)
                
                if not predicted_results:
                    break
                
                # Store observations for visualization
                episode_obs.append(global_obs.copy())
                if 'predicted_next_obs' in predicted_results:
                    episode_predicted_obs.append(predicted_results['predicted_next_obs'].copy())
                
                # Take actual environment step
                try:
                    actual_next_obs, actual_rewards, dones, _ = self.env.step(actions.tolist())
                    actual_next_obs = actual_next_obs[0]  # Remove batch dimension
                    actual_rewards = actual_rewards[0]    # Remove batch dimension
                except Exception as e:
                    print(f"     Environment step failed: {e}")
                    break
                
                # Calculate prediction error
                global_next_obs = actual_next_obs[0] if len(actual_next_obs.shape) > 1 else actual_next_obs
                global_reward = np.sum(actual_rewards) if hasattr(actual_rewards, '__len__') else actual_rewards
                
                # Compute errors
                result = {
                    'actions': actions,
                    'predicted_obs': predicted_results.get('predicted_next_obs', None),
                    'actual_obs': global_next_obs,
                    'predicted_reward': predicted_results.get('predicted_reward', None),
                    'actual_reward': global_reward,
                }
                
                if result['predicted_obs'] is not None:
                    state_error = np.mean(np.abs(result['predicted_obs'] - result['actual_obs']))
                    result['state_error'] = state_error
                    episode_errors.append(state_error)
                
                if result['predicted_reward'] is not None:
                    reward_error = abs(result['predicted_reward'] - result['actual_reward'])
                    result['reward_error'] = reward_error
                
                all_results.append(result)
                episode_actions.append(actions)
                
                # Update state
                obs = actual_next_obs
                
                if dones[0]:
                    break
            
            if episode_obs and episode_predicted_obs:
                episode_data.append({
                    'episode': episode,
                    'actual_obs': episode_obs,
                    'predicted_obs': episode_predicted_obs,
                    'actions': episode_actions,
                    'avg_error': np.mean(episode_errors) if episode_errors else 0
                })
        
        # Create analysis plots
        self._create_prediction_analysis_plots(all_results, episode_data)
        
        # Print summary
        self._print_prediction_analysis_summary(all_results)
    
    def _create_prediction_analysis_plots(self, all_results: List[Dict], episode_data: List[Dict]):
        """Create prediction analysis plots."""
        if not all_results:
            print("No prediction results to plot")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('World Model Prediction Analysis (Random Actions)', fontsize=16)
        
        # Extract data
        state_errors = [r['state_error'] for r in all_results if 'state_error' in r]
        reward_errors = [r['reward_error'] for r in all_results if 'reward_error' in r]
        
        # Plot 1: State prediction error distribution
        if state_errors:
            axes[0, 0].hist(state_errors, bins=30, alpha=0.7, color='blue', edgecolor='black')
            axes[0, 0].set_xlabel('State Prediction Error (MAE)')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].set_title('State Prediction Error Distribution')
            axes[0, 0].axvline(np.mean(state_errors), color='red', linestyle='--', 
                             label=f'Mean: {np.mean(state_errors):.4f}')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Reward prediction error distribution
        if reward_errors:
            axes[0, 1].hist(reward_errors, bins=30, alpha=0.7, color='green', edgecolor='black')
            axes[0, 1].set_xlabel('Reward Prediction Error (MAE)')
            axes[0, 1].set_ylabel('Frequency')
            axes[0, 1].set_title('Reward Prediction Error Distribution')
            axes[0, 1].axvline(np.mean(reward_errors), color='red', linestyle='--',
                             label=f'Mean: {np.mean(reward_errors):.4f}')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Error vs episode progress
        if episode_data:
            episode_avg_errors = [ep['avg_error'] for ep in episode_data]
            axes[0, 2].plot(range(len(episode_avg_errors)), episode_avg_errors, 'o-')
            axes[0, 2].set_xlabel('Episode')
            axes[0, 2].set_ylabel('Average State Error')
            axes[0, 2].set_title('Prediction Error per Episode')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Action distribution
        action_counts = defaultdict(int)
        for result in all_results:
            action_tuple = tuple(result['actions'])
            action_counts[action_tuple] += 1
        
        # Show top 20 most common actions
        sorted_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        if sorted_actions:
            action_labels = [str(action) for action, _ in sorted_actions]
            action_freqs = [count for _, count in sorted_actions]
            
            axes[1, 0].bar(range(len(action_labels)), action_freqs)
            axes[1, 0].set_xlabel('Action Combinations')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Most Common Random Actions')
            axes[1, 0].set_xticks(range(len(action_labels)))
            axes[1, 0].set_xticklabels(action_labels, rotation=45, ha='right')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 5: Error vs step in episode
        step_errors = defaultdict(list)
        for ep_data in episode_data:
            for step, obs in enumerate(ep_data['actual_obs']):
                if step < len(ep_data['predicted_obs']):
                    error = np.mean(np.abs(ep_data['predicted_obs'][step] - obs))
                    step_errors[step].append(error)
        
        if step_errors:
            steps = sorted(step_errors.keys())
            avg_errors_by_step = [np.mean(step_errors[step]) for step in steps]
            std_errors_by_step = [np.std(step_errors[step]) for step in steps]
            
            axes[1, 1].plot(steps, avg_errors_by_step, 'b-', label='Mean Error')
            axes[1, 1].fill_between(steps, 
                                   np.array(avg_errors_by_step) - np.array(std_errors_by_step),
                                   np.array(avg_errors_by_step) + np.array(std_errors_by_step),
                                   alpha=0.3, color='blue')
            axes[1, 1].set_xlabel('Step in Episode')
            axes[1, 1].set_ylabel('Prediction Error')
            axes[1, 1].set_title('Error vs Episode Progress')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        # Plot 6: Dimensional error analysis (simplified)
        # Analyze errors by observation dimensions for first 50 results
        if state_errors and len(all_results) > 0:
            sample_results = all_results[:50]  # Use first 50 for speed
            dim_errors = []
            
            for result in sample_results:
                if 'predicted_obs' in result and result['predicted_obs'] is not None:
                    diff = np.abs(result['predicted_obs'] - result['actual_obs'])
                    dim_errors.append(diff)
            
            if dim_errors:
                dim_errors_array = np.array(dim_errors)
                avg_dim_errors = np.mean(dim_errors_array, axis=0)
                
                # Group dimensions by GRF components (simplified)
                component_ranges = {
                    'Positions': (0, 44),
                    'Velocities': (44, 88),
                    'Ball': (88, 97),
                    'Game State': (97, 115)
                }
                
                component_errors = []
                component_names = []
                
                for name, (start, end) in component_ranges.items():
                    if end <= len(avg_dim_errors):
                        component_error = np.mean(avg_dim_errors[start:end])
                        component_errors.append(component_error)
                        component_names.append(name)
                
                if component_errors:
                    bars = axes[1, 2].bar(component_names, component_errors)
                    axes[1, 2].set_xlabel('Observation Components')
                    axes[1, 2].set_ylabel('Average Prediction Error')
                    axes[1, 2].set_title('Error by Observation Component')
                    axes[1, 2].grid(True, alpha=0.3)
                    
                    # Color bars by error level
                    max_error = max(component_errors)
                    for bar, error in zip(bars, component_errors):
                        if error > max_error * 0.7:
                            bar.set_color('red')
                        elif error > max_error * 0.4:
                            bar.set_color('orange')
                        else:
                            bar.set_color('green')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.save_dir, "prediction_analysis.png")
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"📊 Prediction analysis saved to: {plot_path}")
        plt.close()
    
    def _print_prediction_analysis_summary(self, all_results: List[Dict]):
        """Print prediction analysis summary."""
        if not all_results:
            print("No prediction results to summarize")
            return
        
        state_errors = [r['state_error'] for r in all_results if 'state_error' in r]
        reward_errors = [r['reward_error'] for r in all_results if 'reward_error' in r]
        
        print("\n" + "="*80)
        print("🔍 WORLD MODEL PREDICTION ANALYSIS SUMMARY (Random Actions)")
        print("="*80)
        
        print(f"\n📊 Overall Statistics:")
        print(f"   Total predictions analyzed: {len(all_results)}")
        
        if state_errors:
            print(f"   State prediction error (MAE): {np.mean(state_errors):.6f} ± {np.std(state_errors):.6f}")
            print(f"   State error range: {np.min(state_errors):.6f} to {np.max(state_errors):.6f}")
            print(f"   State error median: {np.median(state_errors):.6f}")
        
        if reward_errors:
            print(f"   Reward prediction error (MAE): {np.mean(reward_errors):.6f} ± {np.std(reward_errors):.6f}")
            print(f"   Reward error range: {np.min(reward_errors):.6f} to {np.max(reward_errors):.6f}")
        
        # Performance assessment
        if state_errors:
            avg_state_error = np.mean(state_errors)
            print(f"\n💡 ASSESSMENT:")
            if avg_state_error < 0.01:
                print("   ✅ Excellent: Very low prediction errors")
            elif avg_state_error < 0.05:
                print("   ✅ Good: Low prediction errors")
            elif avg_state_error < 0.1:
                print("   ⚠️  Moderate: Acceptable prediction quality")
            elif avg_state_error < 0.2:
                print("   ⚠️  Poor: High prediction errors")
            else:
                print("   ❌ Very Poor: Very high prediction errors")
        
        print("\n🎯 NOTE: This analysis uses uniformly random actions")
        print("   Real policy-based analysis may show different error patterns")
    
    def create_simple_prediction_analysis(self):
        """Create a comprehensive prediction analysis with GIF visualizations."""
        print("🔍 Running comprehensive prediction analysis with GIF creation...")
        
        try:
            # Run detailed prediction analysis with GIF creation
            analysis_results = self.analyze_random_action_predictions(
                n_episodes=3, 
                max_steps_per_episode=30,
                create_gifs=True
            )
            
            print("\n" + "="*80)
            print("🔍 WORLD MODEL PREDICTION ANALYSIS (Random Actions)")
            print("="*80)
            
            if analysis_results:
                summary = analysis_results['summary']
                print(f"\n📊 Overall Statistics:")
                print(f"   Total predictions analyzed: {summary['total_predictions']}")
                print(f"   Mean prediction error (MAE): {summary['mean_prediction_error']:.6f} ± {summary['std_prediction_error']:.6f}")
                print(f"   Min/Max error: {summary['min_error']:.6f} / {summary['max_error']:.6f}")
                
                # Assessment
                avg_error = summary['mean_prediction_error']
                print(f"\n💡 ASSESSMENT:")
                if avg_error < 0.01:
                    print("   ✅ Excellent: Very low prediction errors")
                elif avg_error < 0.05:
                    print("   ✅ Good: Low prediction errors")
                elif avg_error < 0.1:
                    print("   ⚠️  Moderate: Acceptable prediction quality")
                elif avg_error < 0.2:
                    print("   ⚠️  Poor: High prediction errors")
                else:
                    print("   ❌ Very Poor: Very high prediction errors")
                
                # Show created GIFs
                gif_files = analysis_results.get('gif_files', [])
                if gif_files:
                    print(f"\n🎬 GIF Visualizations Created:")
                    for gif_file in gif_files:
                        print(f"   📁 {gif_file}")
                
                print(f"\n🎯 NOTE: This analysis uses uniformly random actions")
                print("   Results show baseline world model performance without policy bias")
                print("   🚫 Using RAW (unnormalized) observations and rewards")
                print("   Compare actual vs predicted GIFs to see world model quality")
            else:
                print("   No analysis results available")
                
        except Exception as e:
            print(f"   Analysis failed: {e}")
            import traceback
            traceback.print_exc()
    
    def analyze_random_action_predictions(self, n_episodes: int = 3, max_steps_per_episode: int = 30, create_gifs: bool = True) -> Dict:
        """
        Analyze world model predictions using random actions and create GIF visualizations.
        Similar to analyze_world_model_predictions.py but for random actions.
        """
        print(f"🔍 Analyzing world model predictions over {n_episodes} episodes...")
        
        all_results = []
        gif_files = []
        
        for episode in range(n_episodes):
            print(f"\n📊 Episode {episode + 1}/{n_episodes}")
            
            try:
                # Reset evaluation environment
                obs = self.eval_env.reset()
                if isinstance(obs, list):
                    obs = obs[0]  # Remove batch dimension if present
                
                episode_obs_actual = []
                episode_obs_predicted = []
                episode_errors = []
                
                # Store first observation
                if len(obs.shape) > 1:
                    first_agent_obs = obs[0]  # Use first agent's observation for GIF
                else:
                    first_agent_obs = obs
                episode_obs_actual.append(first_agent_obs.copy())
                
                hidden_state = None
                
                for step in range(max_steps_per_episode):
                    # Sample random actions
                    actions = np.random.randint(0, self.vocab_size, size=self.num_agents)
                    
                    # Get world model prediction
                    try:
                        predicted_next_obs, _, new_hidden_state = self._predict_next_state_for_analysis(obs, actions, hidden_state)
                        hidden_state = new_hidden_state
                        
                        # Store predicted observation (use first agent for GIF)
                        if len(predicted_next_obs.shape) > 1:
                            pred_first_agent = predicted_next_obs[0]
                        else:
                            pred_first_agent = predicted_next_obs
                        episode_obs_predicted.append(pred_first_agent.copy())
                        
                    except Exception as e:
                        print(f"   Prediction failed at step {step}: {e}")
                        break
                    
                    # Take actual environment step
                    try:
                        actual_next_obs, actual_rewards, dones, _ = self.eval_env.step(actions.tolist())
                        if isinstance(actual_next_obs, list):
                            actual_next_obs = actual_next_obs[0]
                        if isinstance(dones, list):
                            dones = dones[0]
                    except Exception as e:
                        print(f"   Environment step failed at step {step}: {e}")
                        break
                    
                    # Store actual next observation for GIF
                    if len(actual_next_obs.shape) > 1:
                        actual_first_agent = actual_next_obs[0]
                    else:
                        actual_first_agent = actual_next_obs
                    episode_obs_actual.append(actual_first_agent.copy())
                    
                    # Calculate prediction error
                    if len(predicted_next_obs.shape) > 1 and len(actual_next_obs.shape) > 1:
                        # Per-agent comparison
                        error = np.mean([np.mean(np.abs(predicted_next_obs[i] - actual_next_obs[i])) 
                                       for i in range(min(len(predicted_next_obs), len(actual_next_obs)))])
                    else:
                        # Single observation comparison
                        error = np.mean(np.abs(pred_first_agent - actual_first_agent))
                    
                    episode_errors.append(error)
                    all_results.append({
                        'episode': episode,
                        'step': step,
                        'prediction_error': error,
                        'actions': actions
                    })
                    
                    # Update observation
                    obs = actual_next_obs
                    
                    # Check if episode is done
                    if (hasattr(dones, '__len__') and dones.any()) or (not hasattr(dones, '__len__') and dones):
                        print(f"   Episode finished at step {step}")
                        break
                
                # Create GIF files for this episode
                if create_gifs and len(episode_obs_actual) > 5 and len(episode_obs_predicted) > 5:
                    print(f"   Creating GIFs for episode {episode + 1}...")
                    
                    # Ensure same length
                    min_length = min(len(episode_obs_actual), len(episode_obs_predicted))
                    episode_obs_actual = episode_obs_actual[:min_length]
                    episode_obs_predicted = episode_obs_predicted[:min_length]
                    
                    # Create actual vs predicted GIFs
                    actual_gif_path = os.path.join(self.save_dir, f"random_episode_{episode}_actual.gif")
                    predicted_gif_path = os.path.join(self.save_dir, f"random_episode_{episode}_predicted.gif")
                    
                    try:
                        render_from_observation(episode_obs_actual, actual_gif_path, video_fps=5)
                        render_from_observation(episode_obs_predicted, predicted_gif_path, video_fps=5)
                        
                        gif_files.extend([actual_gif_path, predicted_gif_path])
                        print(f"   ✅ Created: {os.path.basename(actual_gif_path)}")
                        print(f"   ✅ Created: {os.path.basename(predicted_gif_path)}")
                        
                    except Exception as e:
                        print(f"   ❌ Failed to create GIFs for episode {episode}: {e}")
                
                avg_episode_error = np.mean(episode_errors) if episode_errors else 0.0
                print(f"   📈 Episode {episode + 1} avg error: {avg_episode_error:.6f}")
                
            except Exception as e:
                print(f"   Episode {episode + 1} failed: {e}")
                continue
        
        # Compute summary statistics
        if all_results:
            all_errors = [r['prediction_error'] for r in all_results]
            summary = {
                'total_predictions': len(all_results),
                'mean_prediction_error': np.mean(all_errors),
                'std_prediction_error': np.std(all_errors),
                'min_error': np.min(all_errors),
                'max_error': np.max(all_errors),
                'median_error': np.median(all_errors)
            }
        else:
            summary = {
                'total_predictions': 0,
                'mean_prediction_error': 0.0,
                'std_prediction_error': 0.0,
                'min_error': 0.0,
                'max_error': 0.0,
                'median_error': 0.0
            }
        
        return {
            'summary': summary,
            'all_results': all_results,
            'gif_files': gif_files
        }
    
    def _predict_next_state_for_analysis(self, obs: np.ndarray, actions: np.ndarray, hidden_state=None) -> Tuple[np.ndarray, float, any]:
        """Predict next state for analysis purposes."""
        # Handle per-agent observations
        if obs.ndim == 1:
            obs_per_agent = np.tile(obs, (self.num_agents, 1))
        else:
            obs_per_agent = obs
        
        # Use the world model to predict next state
        # For simplicity, we'll predict for the first agent and replicate
        agent_obs = obs_per_agent[0] if len(obs_per_agent.shape) > 1 else obs_per_agent
        
        # Convert to tensors
        obs_tensor = torch.FloatTensor(agent_obs).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, obs_dim)
        actions_tensor = torch.FloatTensor(actions).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, num_agents)
        
        # Initialize hidden state if needed
        if hidden_state is None:
            hidden_state = torch.zeros(
                self.world_model_adapter.world_model.num_layers,
                1,
                self.world_model_adapter.world_model.hidden_dim
            ).to(self.device)
        
        with torch.no_grad():
            self.world_model_adapter.world_model.eval()
            
            try:
                # Call world model
                predictions = self.world_model_adapter.world_model(obs_tensor, actions_tensor, hidden=hidden_state)
                
                # Extract predicted next state
                if 'next_states' in predictions:
                    predicted_obs = predictions['next_states'].squeeze().cpu().numpy()
                elif 'predictions' in predictions:
                    predicted_obs = predictions['predictions'].squeeze().cpu().numpy()
                else:
                    # Fallback: just use the input observation (no prediction available)
                    predicted_obs = agent_obs
                
                # Get new hidden state
                if 'hidden' in predictions:
                    new_hidden_state = predictions['hidden']
                else:
                    new_hidden_state = hidden_state
                
                # Replicate for all agents if needed
                if len(obs_per_agent.shape) > 1:
                    predicted_obs_all = np.tile(predicted_obs, (self.num_agents, 1))
                else:
                    predicted_obs_all = predicted_obs
                
                return predicted_obs_all, 0.0, new_hidden_state
                
            except Exception as e:
                print(f"World model prediction failed: {e}")
                # Return input observation as fallback
                return obs_per_agent, 0.0, hidden_state


def main():
    parser = argparse.ArgumentParser(description='Train centralized world model with random actions')
    parser.add_argument('--scenario', type=str, default="academy_run_pass_and_shoot_with_keeper",
                       help='Football scenario to use')
    parser.add_argument('--num_agents', type=int, default=2,
                       help='Number of agents')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of episodes to collect')
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='Hidden dimension for world model')
    parser.add_argument('--latent_dim', type=int, default=128,
                       help='Latent dimension for encoders')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate for world model')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--horizon', type=int, default=5,
                       help='Sequence length for training')
    parser.add_argument('--train_epochs', type=int, default=10,
                       help='Number of epochs per training step')
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                       help='Device to use')
    parser.add_argument('--save_dir', type=str, default="./world_model_random_training",
                       help='Directory to save results')
    parser.add_argument('--train_every', type=int, default=10,
                       help='Train world model every N episodes')
    parser.add_argument('--eval_every', type=int, default=100,
                       help='Evaluate world model every N episodes')
    parser.add_argument('--save_every', type=int, default=200,
                       help='Save models every N episodes')
    parser.add_argument('--log_every', type=int, default=20,
                       help='Log progress every N episodes')
    parser.add_argument('--n_rollout_threads', type=int, default=4,
                       help='Number of parallel environments')
    
    args = parser.parse_args()
    
    print("🤖 Starting World Model Training with Random Actions")
    print(f"   Scenario: {args.scenario}")
    print(f"   Episodes: {args.episodes}")
    print(f"   Device: {args.device}")
    print(f"   Save directory: {args.save_dir}")
    
    try:
        # Create trainer
        trainer = RandomActionWorldModelTrainer(
            scenario_name=args.scenario,
            num_agents=args.num_agents,
            hidden_dim=args.hidden_dim,
            latent_dim=args.latent_dim,
            learning_rate=args.learning_rate,
            device=args.device,
            batch_size=args.batch_size,
            horizon=args.horizon,
            world_model_train_epochs=args.train_epochs,
            save_dir=args.save_dir,
            n_rollout_threads=args.n_rollout_threads
        )
        
        # Run training
        trainer.run_training(
            num_episodes=args.episodes,
            train_every=args.train_every,
            eval_every=args.eval_every,
            save_every=args.save_every,
            log_every=args.log_every
        )
        
        print("\n🎉 Training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
