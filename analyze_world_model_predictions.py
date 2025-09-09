#!/usr/bin/env python3
"""
World Model Prediction Analysis Script

This script compares world model predictions vs actual environment states
using top-k actions from the trained policy to evaluate prediction quality.
"""

import torch
import numpy as np
import os
import sys
import argparse
from collections import defaultdict
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from render_GRF import render_from_observation

# Add the project root to path
sys.path.append('.')

from onpolicy.config import get_config
from onpolicy.envs.football.Football_Env import FootballEnv
from onpolicy.runner.shared.football_runner import FootballRunner
from onpolicy.algorithms.world_model.gru_world_model import GRUWorldModel
from onpolicy.algorithms.r_mappo.r_mappo import R_MAPPO as TrainAlgo
from onpolicy.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy as Policy


class WorldModelPredictionAnalyzer:
    """Analyzes world model prediction accuracy against actual environment states."""
    
    def __init__(self, model_dir: str, num_agents: int = 2, action_dim: int = 19):
        self.model_dir = model_dir
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load models
        self.world_model = self._load_world_model()
        self.policy = self._load_policy()
        self.env = self._create_environment()
        
        print(f"✅ Loaded models from: {model_dir}")
        print(f"   Device: {self.device}")
        print(f"   Agents: {num_agents}, Action dim: {action_dim}")
    
    def _load_world_model(self) -> GRUWorldModel:
        """Load the trained world model."""
        world_model_path = os.path.join(self.model_dir, "world_model.pt")
        
        if not os.path.exists(world_model_path):
            raise FileNotFoundError(f"World model not found: {world_model_path}")
        
        checkpoint = torch.load(world_model_path, map_location=self.device)
        
        # Extract configuration from checkpoint or infer from model structure
        obs_dim = 115  # GRF simple115v2
        
        # Infer action_dim from the saved model structure
        model_state = checkpoint.get('model_state_dict', checkpoint)
        if 'action_encoder.0.weight' in model_state:
            joint_action_dim = model_state['action_encoder.0.weight'].shape[1]  # Input size to action encoder
            action_dim = joint_action_dim // self.num_agents  # action_dim per agent
            print(f"   Inferred joint_action_dim: {joint_action_dim}, action_dim per agent: {action_dim}")
        else:
            action_dim = 1  # Fallback: single scalar action per agent
            
        hidden_dim = 256  # Inferred from model structure
        latent_dim = 128  # Inferred from model structure  
        num_layers = 2    # Inferred from GRU layers
        max_seq_len = 10  # Default
        predict_reward = 'reward_predictor.0.weight' in model_state
        predict_done = 'done_predictor.0.weight' in model_state
        
        # Create world model
        world_model = GRUWorldModel(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=self.num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            predict_reward=predict_reward,
            predict_done=predict_done,
            device=self.device
        )
        
        # Load state dict - handle different checkpoint formats
        if 'world_model' in checkpoint:
            world_model.load_state_dict(checkpoint['world_model'])
        elif 'model_state_dict' in checkpoint:
            world_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            world_model.load_state_dict(checkpoint)
        
        world_model.to(self.device)
        world_model.eval()
        
        print(f"   World model loaded: obs_dim={obs_dim}, action_dim={action_dim}")
        print(f"   Hidden: {hidden_dim}, Latent: {latent_dim}, Layers: {num_layers}")
        print(f"   Max seq len: {max_seq_len}, Predict reward: {predict_reward}, Predict done: {predict_done}")
        
        return world_model
    
    def _load_policy(self):
        """Load the trained policy."""
        actor_path = os.path.join(self.model_dir, "actor.pt")
        
        if not os.path.exists(actor_path):
            raise FileNotFoundError(f"Actor model not found: {actor_path}")
        
        # Create config matching the training configuration
        config = type('Config', (), {})()
        config.algorithm_name = "rmappo"
        config.use_centralized_V = True
        config.use_obs_instead_of_state = False
        config.share_policy = True
        config.use_render = False
        config.recurrent_N = 1
        config.hidden_size = 64  # Default from training script
        config.layer_N = 1
        config.use_ReLU = True
        config.use_popart = False
        config.use_valuenorm = True
        config.use_feature_normalization = True
        config.use_orthogonal = True
        config.gain = 0.01
        config.use_naive_recurrent_policy = False
        config.use_recurrent_policy = True
        config.lr = 5e-4
        config.critic_lr = 5e-4
        config.opti_eps = 1e-5
        config.weight_decay = 0
        config.representation = "simple115v2"  # Match training config
        
        # Add attributes required by R_Actor
        config.use_policy_active_masks = True
        config.attention_obs_encoding = False
        config.attention_num_heads = 8
        config.use_transformer_temporal = False
        config.max_sequence_length = 10
        
        # Add attributes required by MLPBase
        config.stacked_frames = 1
        config.activation_id = 1  # ReLU activation
        config.use_feature_normalization = True
        
        # Create environment to get spaces
        env = self._create_environment()
        obs_space = env.observation_space[0]
        share_obs_space = env.share_observation_space[0] 
        act_space = env.action_space[0]
        
        # Create policy
        policy = Policy(config, obs_space, share_obs_space, act_space, device=self.device)
        
        # Load actor weights
        policy_actor_state_dict = torch.load(actor_path, map_location=self.device)
        policy.actor.load_state_dict(policy_actor_state_dict)
        policy.actor.eval()
        
        print(f"   Policy loaded from: {actor_path}")
        
        return policy
    
    def _create_environment(self):
        """Create a football environment for testing."""
        # Match the exact config from training script
        config = type('Config', (), {})()
        config.env_name = "Football"
        config.scenario_name = "academy_run_pass_and_shoot_with_keeper"
        config.num_agents = self.num_agents
        config.use_centralized_V = True
        config.use_obs_instead_of_state = False
        config.representation = "simple115v2"
        config.rewards = "scoring,checkpoints"
        config.episode_length = 200
        
        # Add required attributes for FootballEnv
        config.use_render = False
        config.save_videos = False
        config.save_gifs = False
        config.use_stacked_frames = False
        config.smm_width = 96
        config.smm_height = 72
        config.dump_frequency = 0
        config.episode_length = 200
        config.video_dir = None
        config.remove_redundancy = False
        config.zero_feature = False
        config.share_reward = False
        
        env = FootballEnv(config)
        return env
    
    def get_top_k_actions(self, obs: np.ndarray, k: int = 5) -> List[np.ndarray]:
        """Get top-k most likely actions from the policy for given observation."""
        # Handle per-agent observations properly
        # obs can be either (obs_dim,) or (num_agents, obs_dim)
        
        if obs.ndim == 1:
            # Single observation - replicate for each agent (fallback)
            obs_per_agent = np.tile(obs, (self.num_agents, 1))  # (n_agents, obs_dim)
        else:
            # Per-agent observations - use as-is
            obs_per_agent = obs  # (n_agents, obs_dim)
            
        obs_reshaped = obs_per_agent.reshape(1, self.num_agents, -1)  # (1, n_agents, obs_dim)
        
        # Create RNN states and masks matching eval_with_world_model format
        # RNN states: (n_envs, n_agents, recurrent_N, hidden_size) 
        rnn_states = np.zeros((1, self.num_agents, self.policy.actor._recurrent_N, self.policy.actor.hidden_size), dtype=np.float32)
        masks = np.ones((1, self.num_agents, 1), dtype=np.float32)
        
        # Flatten for policy call (matching eval_with_world_model)
        obs_flat = np.concatenate(obs_reshaped)  # (n_agents, obs_dim)
        rnn_states_flat = np.concatenate(rnn_states)  # (n_agents, recurrent_N, hidden_size)
        masks_flat = np.concatenate(masks)  # (n_agents, 1)
        
        with torch.no_grad():
            # Use the policy.act method like in eval_with_world_model
            actions, _ = self.policy.act(
                obs_flat,
                rnn_states_flat,
                masks_flat,
                deterministic=False  # Get stochastic actions for diversity
            )
            
            # Get action probabilities for top-k selection
            obs_tensor = torch.FloatTensor(obs_flat).to(self.device)
            rnn_states_tensor = torch.FloatTensor(rnn_states_flat).to(self.device)
            masks_tensor = torch.FloatTensor(masks_flat).to(self.device)
            
            # Get actor features
            actor_features = self.policy.actor.base(obs_tensor)
            if self.policy.actor._use_recurrent_policy:
                actor_features, _ = self.policy.actor.rnn(actor_features, rnn_states_tensor, masks_tensor)
            
            # Get action probabilities using the ACT layer's get_probs method
            action_probs = self.policy.actor.act.get_probs(actor_features)  # (n_agents, action_dim)
            
            # Get top-k actions for each agent
            top_k_actions = []
            for agent_idx in range(self.num_agents):
                agent_probs = action_probs[agent_idx]  # (action_dim,)
                _, top_indices = torch.topk(agent_probs, k)  # (k,)
                top_k_actions.append(top_indices.cpu().numpy())
        
        # Generate all combinations of top-k actions
        import itertools
        action_combinations = []
        for action_combo in itertools.product(*top_k_actions):
            action_combinations.append(np.array(action_combo))
        
        return action_combinations[:k]  # Return only first k combinations
    
    def predict_next_state(self, obs: np.ndarray, actions: np.ndarray, hidden_state=None) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Predict next state using deterministic GRU world model.
        
        Args:
            obs: Per-agent observations (num_agents, obs_dim) - each agent has slightly different view
            actions: Joint actions (num_agents,)
            
        Returns:
            predicted_next_obs: Predicted next observations per agent (num_agents, obs_dim)
            uncertainty: Prediction uncertainty (0.0 for deterministic model)
            new_hidden_state: Updated hidden state for recurrent model
        """
        # Handle per-agent observations properly
        if obs.ndim == 1:
            # If single observation, replicate for all agents (fallback)
            obs_per_agent = np.tile(obs, (self.num_agents, 1))  # (num_agents, obs_dim)
        else:
            # Use per-agent observations as they are
            obs_per_agent = obs  # (num_agents, obs_dim)
        
        # Predict next state for each agent separately since their observations differ
        predicted_obs_per_agent = []
        new_hidden_states = []
        
        # Convert actions to format expected by world model (same for all agents)
        # Based on training config using --use_joint_actions, world model expects raw action indices
        # Actions are discrete indices in range [0, 18] for 19 total actions in GRF
        joint_actions = actions.astype(np.float32)  # Keep as raw indices (0, 1, 2, ..., 18)
        
        joint_actions_tensor = torch.FloatTensor(joint_actions).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, num_agents)
        
        # Initialize hidden state if not provided
        if hidden_state is None:
            hidden_state = torch.zeros(
                self.world_model.num_layers, 
                1, 
                self.world_model.hidden_dim
            ).to(self.device)
        
        # Predict for each agent separately since their observations differ
        for agent_idx in range(self.num_agents):
            agent_obs = obs_per_agent[agent_idx]  # (obs_dim,)
            obs_tensor = torch.FloatTensor(agent_obs).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, obs_dim)
            
            with torch.no_grad():
                self.world_model.eval()
                
                # Call world model exactly like in eval_with_world_model's batch processing
                predictions = self.world_model(obs_tensor, joint_actions_tensor, hidden=hidden_state)
                
                # Extract predictions using the same keys as in eval_with_world_model
                if 'next_states' in predictions:
                    predicted_obs = predictions['next_states'].squeeze(1).cpu().numpy()[0]  # (obs_dim,)
                else:
                    # Fallback for older format
                    predicted_obs = predictions['predictions'].cpu().numpy()[0, 0]  # (obs_dim,)
                
                # Get new hidden state
                if 'hidden' in predictions:
                    new_hidden_state = predictions['hidden']  # (num_layers, batch_size, hidden_dim)
                else:
                    new_hidden_state = hidden_state
                
                predicted_obs_per_agent.append(predicted_obs)
                new_hidden_states.append(new_hidden_state)
        
        # For deterministic model, uncertainty is 0
        uncertainty = 0.0
        
        # Stack predictions from all agents
        predicted_obs_all_agents = np.array(predicted_obs_per_agent)  # (num_agents, obs_dim)
        
        # Return the first agent's hidden state (they should be the same since world model is shared)
        final_hidden_state = new_hidden_states[0] if new_hidden_states else hidden_state
        
        return predicted_obs_all_agents, uncertainty, final_hidden_state
    
    def compare_prediction_vs_actual(self, obs: np.ndarray, actions: np.ndarray, hidden_state=None) -> Dict:
        """Compare world model prediction with actual environment step."""
        # Get world model prediction - now returns (num_agents, obs_dim)
        predicted_next_obs, uncertainty, new_hidden_state = self.predict_next_state(obs, actions, hidden_state)
        
        # Take actual environment step
        # Convert actions to the format expected by the environment
        actions_list = actions.tolist() if hasattr(actions, 'tolist') else list(actions)
        try:
            actual_next_obs, rewards, dones, infos = self.env.step(actions_list)
            actual_next_obs = actual_next_obs[0]  # Remove batch dimension -> (num_agents, obs_dim)
        except AssertionError as e:
            if "call reset()" in str(e):
                # Episode finished, reset environment and get initial obs
                actual_next_obs = self.env.reset()
                actual_next_obs = actual_next_obs[0]  # Remove batch dimension -> (num_agents, obs_dim)
                rewards = np.zeros((1, 1))  # Dummy reward
                dones = np.ones((1, 1), dtype=bool)  # Episode done
                infos = [{}]  # Dummy info
            else:
                raise e
        
        # Compare per-agent observations
        # predicted_next_obs: (num_agents, obs_dim)
        # actual_next_obs: (num_agents, obs_dim)
        
        # Calculate per-agent prediction errors
        per_agent_errors = []
        per_agent_dimensional_errors = []
        
        for agent_idx in range(self.num_agents):
            predicted_agent = predicted_next_obs[agent_idx]  # (obs_dim,)
            actual_agent = actual_next_obs[agent_idx]        # (obs_dim,)
            
            # Calculate prediction error for this agent
            agent_error = np.mean(np.abs(predicted_agent - actual_agent))
            per_agent_errors.append(agent_error)
            
            # Calculate per-feature error for dimensional analysis
            agent_dimensional_error = self._analyze_dimensional_errors(predicted_agent, actual_agent)
            per_agent_dimensional_errors.append(agent_dimensional_error)
        
        # Overall prediction error (average across agents)
        prediction_error = np.mean(per_agent_errors)
        
        # Average dimensional errors across agents
        avg_dimensional_errors = {}
        if per_agent_dimensional_errors:
            component_names = per_agent_dimensional_errors[0].keys()
            for component in component_names:
                component_errors = [agent_errors[component] for agent_errors in per_agent_dimensional_errors]
                avg_dimensional_errors[component] = {
                    'mean_error': np.mean([ce['mean_error'] for ce in component_errors]),
                    'max_error': np.max([ce['max_error'] for ce in component_errors]),
                    'std_error': np.mean([ce['std_error'] for ce in component_errors]),
                    'total_error': np.sum([ce['total_error'] for ce in component_errors]),
                    'dim_range': component_errors[0]['dim_range'],  # Same for all agents
                    'num_dims': component_errors[0]['num_dims']     # Same for all agents
                }
        
        # Use first agent's observations for overall analysis (they should be similar)
        predicted_centralized = predicted_next_obs[0]  # (obs_dim,)
        actual_centralized = actual_next_obs[0]        # (obs_dim,)
        
        # Calculate per-feature error
        feature_errors = np.abs(predicted_centralized - actual_centralized)
        
        return {
            'predicted_obs': predicted_next_obs,           # (num_agents, obs_dim) - per-agent predictions
            'actual_obs': actual_next_obs,                 # (num_agents, obs_dim) - per-agent actual
            'predicted_centralized': predicted_centralized, # (obs_dim,) - first agent for compatibility
            'actual_centralized': actual_centralized,       # (obs_dim,) - first agent for compatibility
            'prediction_error': prediction_error,           # Average error across agents
            'per_agent_errors': per_agent_errors,           # List of per-agent errors
            'feature_errors': feature_errors,               # Per-feature errors (first agent)
            'dimensional_errors': avg_dimensional_errors,   # Average dimensional errors across agents
            'per_agent_dimensional_errors': per_agent_dimensional_errors,  # Full per-agent dimensional errors
            'uncertainty': uncertainty,
            'rewards': rewards[0],  # Remove batch dimension
            'dones': dones[0],
            'actions': actions,
            'new_hidden_state': new_hidden_state
        }
    
    def _analyze_dimensional_errors(self, predicted_obs: np.ndarray, actual_obs: np.ndarray) -> Dict:
        """
        Analyze prediction errors by GRF simple115v2 representation components.
        
        GRF simple115v2 representation (115 dims total):
        - left pos (1 keeper + 10 player) --- 22 (0:22)
        - left vel (1 keeper + 10 player) --- 22 (22:44) 
        - right pos (1 keeper + 10 player) --- 22 (44:66)
        - right vel (1 keeper + 10 player) --- 22 (66:88)
        - ball pos --- 3 (88:91)
        - ball vel --- 3 (91:94)
        - ball ownership (none, left, right) -- 3 (94:97)
        - active player --- 11 (97:108)
        - game mode --- 7 (108:115)
        """
        errors = np.abs(predicted_obs - actual_obs)
        
        # Define dimension ranges
        dims = {
            'left_pos': (0, 22),
            'left_vel': (22, 44),
            'right_pos': (44, 66), 
            'right_vel': (66, 88),
            'ball_pos': (88, 91),
            'ball_vel': (91, 94),
            'ball_ownership': (94, 97),
            'active_player': (97, 108),
            'game_mode': (108, 115)
        }
        
        dimensional_errors = {}
        for component, (start, end) in dims.items():
            component_errors = errors[start:end]
            dimensional_errors[component] = {
                'mean_error': np.mean(component_errors),
                'max_error': np.max(component_errors),
                'std_error': np.std(component_errors),
                'total_error': np.sum(component_errors),
                'dim_range': f'{start}:{end}',
                'num_dims': end - start,
                'errors': component_errors
            }
        
        return dimensional_errors
    
    def _aggregate_dimensional_errors(self, all_results: List[Dict]) -> Dict:
        """Aggregate dimensional errors across all predictions."""
        # Component names for easy reference
        components = ['left_pos', 'left_vel', 'right_pos', 'right_vel', 
                     'ball_pos', 'ball_vel', 'ball_ownership', 'active_player', 'game_mode']
        
        aggregated = {}
        for component in components:
            all_mean_errors = [r['dimensional_errors'][component]['mean_error'] for r in all_results]
            all_max_errors = [r['dimensional_errors'][component]['max_error'] for r in all_results]
            all_total_errors = [r['dimensional_errors'][component]['total_error'] for r in all_results]
            
            aggregated[component] = {
                'avg_mean_error': np.mean(all_mean_errors),
                'std_mean_error': np.std(all_mean_errors),
                'avg_max_error': np.mean(all_max_errors),
                'worst_max_error': np.max(all_max_errors),
                'avg_total_error': np.mean(all_total_errors),
                'dim_range': all_results[0]['dimensional_errors'][component]['dim_range'],
                'num_dims': all_results[0]['dimensional_errors'][component]['num_dims']
            }
        
        # Rank components by average error
        component_ranking = sorted(aggregated.items(), key=lambda x: x[1]['avg_mean_error'], reverse=True)
        
        return {
            'by_component': aggregated,
            'worst_components': component_ranking[:3],  # Top 3 worst
            'best_components': component_ranking[-3:],  # Top 3 best
        }
    
    def analyze_action_rank_episodes(self, k: int = 5, create_videos: bool = True) -> Dict:
        """Run k episodes, each consistently using k-th most probable actions."""
        all_results = []
        episode_stats = defaultdict(list)
        video_data = []
        
        print(f"\n🔍 Analyzing {k} episodes with different action ranks (1st to {k}th most probable)...")
        
        for episode in range(k):
            action_rank = episode  # 0 = most probable, 1 = 2nd most probable, etc.
            print(f"\n📊 Episode {episode}: Using action rank {action_rank + 1} consistently")
            
            # Reset environment
            obs = self.env.reset()[0]  # Remove batch dimension -> (num_agents, obs_dim)
            episode_results = []
            
            # Handle observation format for video creation
            if len(obs.shape) > 1:
                episode_obs = [obs[0]]  # Store first agent's observations for video (obs_dim,)
            else:
                episode_obs = [obs]  # Handle case where obs is already (obs_dim,)
            
            episode_predicted_obs = []
            hidden_state = None  # Initialize hidden state for recurrent world model
            episode_errors = []
            
            for step in range(50):  # Analyze first 50 steps
                # Get top-k action combinations
                top_k_actions = self.get_top_k_actions(obs, k=k)
                
                # Use the action at the specified rank consistently throughout this episode
                if action_rank < len(top_k_actions):
                    chosen_actions = top_k_actions[action_rank]
                else:
                    # Fallback to last available action if we don't have enough combinations
                    chosen_actions = top_k_actions[-1]
                
                # Compare prediction vs actual for the chosen action
                result = self.compare_prediction_vs_actual(obs, chosen_actions, hidden_state)
                episode_results.append(result)
                all_results.append(result)
                episode_errors.append(result['prediction_error'])
                
                # Get prediction for video
                if create_videos and episode < 3:  # Only create videos for first 3 episodes
                    predicted_obs, _, new_hidden_state = self.predict_next_state(obs, chosen_actions, hidden_state)
                    # Use first agent's prediction for video (should be representative)
                    episode_predicted_obs.append(predicted_obs[0])  # (obs_dim,)
                    hidden_state = new_hidden_state
                
                # Convert actions to the format expected by the environment
                chosen_actions_list = chosen_actions.tolist() if hasattr(chosen_actions, 'tolist') else list(chosen_actions)
                try:
                    obs, _, dones, _ = self.env.step(chosen_actions_list)
                    obs = obs[0]  # Remove batch dimension
                except AssertionError as e:
                    if "call reset()" in str(e):
                        # Episode finished, break out of episode loop
                        print(f"   Episode {episode} finished early at step {step}")
                        break
                    else:
                        raise e
                
                if create_videos and episode < 3:
                    # Use first agent's observation for video
                    if len(obs.shape) > 1:
                        episode_obs.append(obs[0])  # (obs_dim,)
                    else:
                        episode_obs.append(obs)  # Handle case where obs is already (obs_dim,)
                
                if dones[0]:  # Episode finished
                    print(f"   Episode {episode} completed naturally at step {step}")
                    break
            
            # Episode statistics
            avg_error = np.mean(episode_errors)
            std_error = np.std(episode_errors)
            episode_stats['avg_error'].append(avg_error)
            episode_stats['std_error'].append(std_error)
            episode_stats['action_rank'].append(action_rank + 1)
            
            print(f"   📈 Episode {episode} stats: Avg error = {avg_error:.4f} ± {std_error:.4f} (action rank {action_rank + 1})")
            
            # Store video data for this episode
            if create_videos and episode < 3:
                video_data.append({
                    'episode': episode,
                    'action_rank': action_rank + 1,
                    'actual_obs': episode_obs,
                    'predicted_obs': episode_predicted_obs
                })
        
        # Print summary
        print(f"\n📋 SUMMARY - Action Rank vs Prediction Error:")
        print(f"{'Rank':<6} {'Avg Error':<12} {'Std Error':<12}")
        print("-" * 30)
        for i, (rank, avg_err, std_err) in enumerate(zip(
            episode_stats['action_rank'], 
            episode_stats['avg_error'], 
            episode_stats['std_error']
        )):
            print(f"{rank:<6} {avg_err:<12.6f} {std_err:<12.6f}")
        
        # Create videos if requested
        if create_videos and video_data:
            self._create_comparison_videos_with_ranks(video_data)
        
        return {
            'all_results': all_results,
            'episode_stats': episode_stats,
            'video_data': video_data
        }
    
    def analyze_top_k_predictions(self, n_episodes: int = 10, k: int = 5, create_videos: bool = True) -> Dict:
        """Analyze world model predictions for top-k actions over multiple episodes."""
        all_results = []
        episode_stats = defaultdict(list)
        video_data = []
        
        print(f"\n🔍 Analyzing {n_episodes} episodes with top-{k} actions...")
        
        for episode in range(n_episodes):
            # Reset environment
            obs = self.env.reset()[0]  # Remove batch dimension -> (num_agents, obs_dim)
            episode_results = []
            
            # Handle observation format for video creation
            if len(obs.shape) > 1:
                episode_obs = [obs[0]]  # Store first agent's observations for video (obs_dim,)
            else:
                episode_obs = [obs]  # Handle case where obs is already (obs_dim,)
            
            episode_predicted_obs = []
            hidden_state = None  # Initialize hidden state for recurrent world model
            
            for step in range(50):  # Analyze first 50 steps
                # Get top-k action combinations
                top_k_actions = self.get_top_k_actions(obs, k=k)
                
                step_results = []
                for action_combo in top_k_actions:
                    # Compare prediction vs actual
                    result = self.compare_prediction_vs_actual(obs, action_combo, hidden_state)
                    step_results.append(result)
                    all_results.append(result)
                
                # Use the first action combination for the actual step
                best_actions = top_k_actions[0]
                
                # Get prediction for the best action (for video)
                if create_videos and episode < 3:  # Only create videos for first 3 episodes
                    predicted_obs, _, new_hidden_state = self.predict_next_state(obs, best_actions, hidden_state)
                    # Use first agent's prediction for video (should be representative)
                    episode_predicted_obs.append(predicted_obs[0])  # (obs_dim,)
                    hidden_state = new_hidden_state
                
                # Convert actions to the format expected by the environment
                best_actions_list = best_actions.tolist() if hasattr(best_actions, 'tolist') else list(best_actions)
                try:
                    obs, _, dones, _ = self.env.step(best_actions_list)
                    obs = obs[0]  # Remove batch dimension
                except AssertionError as e:
                    if "call reset()" in str(e):
                        # Episode finished, break out of episode loop
                        print(f"Episode {episode} finished early at step {step}")
                        break
                    else:
                        raise e
                
                if create_videos and episode < 3:
                    # Use first agent's observation for video
                    if len(obs.shape) > 1:
                        episode_obs.append(obs[0])  # (obs_dim,)
                    else:
                        episode_obs.append(obs)  # Handle case where obs is already (obs_dim,)
                
                episode_results.append(step_results)
                
                # Record statistics
                avg_error = np.mean([r['prediction_error'] for r in step_results])
                avg_uncertainty = np.mean([r['uncertainty'] for r in step_results])
                
                episode_stats['step_errors'].append(avg_error)
                episode_stats['step_uncertainties'].append(avg_uncertainty)
                
                if dones[0].any():
                    break
            
            # Store video data for this episode
            if create_videos and episode < 3:
                video_data.append({
                    'episode': episode,
                    'actual_obs': episode_obs,
                    'predicted_obs': episode_predicted_obs
                })
            
            if (episode + 1) % 5 == 0:
                print(f"   Completed episode {episode + 1}/{n_episodes}")
        
        # Create videos if requested
        if create_videos and video_data:
            self._create_comparison_videos(video_data)
        
        # Compute summary statistics
        all_errors = [r['prediction_error'] for r in all_results]
        all_uncertainties = [r['uncertainty'] for r in all_results]
        
        # Aggregate dimensional errors
        dimensional_summary = self._aggregate_dimensional_errors(all_results)
        
        summary = {
            'total_predictions': len(all_results),
            'mean_prediction_error': np.mean(all_errors),
            'std_prediction_error': np.std(all_errors),
            'median_prediction_error': np.median(all_errors),
            'mean_uncertainty': np.mean(all_uncertainties),
            'std_uncertainty': np.std(all_uncertainties),
            'min_error': np.min(all_errors),
            'max_error': np.max(all_errors),
            'error_percentiles': {
                '25th': np.percentile(all_errors, 25),
                '75th': np.percentile(all_errors, 75),
                '90th': np.percentile(all_errors, 90),
                '95th': np.percentile(all_errors, 95)
            },
            'dimensional_errors': dimensional_summary
        }
        
        return {
            'summary': summary,
            'all_results': all_results,
            'episode_stats': episode_stats,
            'video_data': video_data
        }
    
    def _create_comparison_videos_with_ranks(self, video_data: List[Dict]):
        """Create videos comparing actual vs predicted observations with action rank info."""
        print("\n🎬 Creating comparison videos with action rank information...")
        
        for ep_data in video_data:
            episode = ep_data['episode']
            action_rank = ep_data['action_rank']
            actual_obs = ep_data['actual_obs']
            predicted_obs = ep_data['predicted_obs']
            
            print(f"   Episode {episode} (Action Rank {action_rank}): {len(actual_obs)} actual frames, {len(predicted_obs)} predicted frames")
            
            # Ensure both lists have the same length
            min_length = min(len(actual_obs), len(predicted_obs))
            actual_obs = actual_obs[:min_length]
            predicted_obs = predicted_obs[:min_length]
            
            if len(actual_obs) < 5:  # Reduced threshold for debugging
                print(f"   Skipping episode {episode}: too short ({len(actual_obs)} frames)")
                continue
            
            # Create GIF files with action rank in filename
            actual_gif_path = f"world_model_rank{action_rank}_episode_{episode}_actual.gif"
            predicted_gif_path = f"world_model_rank{action_rank}_episode_{episode}_predicted.gif"
            
            try:
                # Create GIF files only (more universally viewable)
                render_from_observation(actual_obs, actual_gif_path, video_fps=5)
                print(f"   ✅ Created actual GIF: {actual_gif_path}")
                
                render_from_observation(predicted_obs, predicted_gif_path, video_fps=5)
                print(f"   ✅ Created predicted GIF: {predicted_gif_path}")
                
            except Exception as e:
                print(f"   ❌ Failed to create video for episode {episode}: {e}")
                import traceback
                traceback.print_exc()

    def _create_comparison_videos(self, video_data: List[Dict]):
        """Create side-by-side videos comparing actual vs predicted observations."""
        print("\n🎬 Creating comparison videos...")
        
        for ep_data in video_data:
            episode = ep_data['episode']
            actual_obs = ep_data['actual_obs']
            predicted_obs = ep_data['predicted_obs']
            
            print(f"   Episode {episode}: {len(actual_obs)} actual frames, {len(predicted_obs)} predicted frames")
            
            # Ensure both lists have the same length
            min_length = min(len(actual_obs), len(predicted_obs))
            actual_obs = actual_obs[:min_length]
            predicted_obs = predicted_obs[:min_length]
            
            if len(actual_obs) < 5:  # Reduced threshold for debugging
                print(f"   Skipping episode {episode}: too short ({len(actual_obs)} frames)")
                continue
            
            # Create GIF files only
            actual_gif_path = f"world_model_analysis_episode_{episode}_actual.gif"
            predicted_gif_path = f"world_model_analysis_episode_{episode}_predicted.gif"
            
            try:
                # Create GIF files only (more universally viewable)
                render_from_observation(actual_obs, actual_gif_path, video_fps=5)
                print(f"   ✅ Created actual GIF: {actual_gif_path}")
                
                render_from_observation(predicted_obs, predicted_gif_path, video_fps=5)
                print(f"   ✅ Created predicted GIF: {predicted_gif_path}")
                
            except Exception as e:
                print(f"   ❌ Failed to create video for episode {episode}: {e}")
                import traceback
                traceback.print_exc()
    
    def plot_results(self, analysis_results: Dict, save_path: str = None):
        """Plot analysis results."""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # Plot 1: Prediction error distribution
        errors = [r['prediction_error'] for r in analysis_results['all_results']]
        axes[0, 0].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('Prediction Error (MAE)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Prediction Errors')
        axes[0, 0].axvline(np.mean(errors), color='red', linestyle='--', label=f'Mean: {np.mean(errors):.4f}')
        axes[0, 0].legend()
        
        # Plot 2: Dimensional error breakdown
        dimensional_errors = analysis_results['summary']['dimensional_errors']['by_component']
        components = ['left_pos', 'left_vel', 'right_pos', 'right_vel', 
                     'ball_pos', 'ball_vel', 'ball_ownership', 'active_player', 'game_mode']
        component_errors = [dimensional_errors[comp]['avg_mean_error'] for comp in components]
        
        bars = axes[0, 1].bar(range(len(components)), component_errors, alpha=0.7)
        axes[0, 1].set_xlabel('GRF Components')
        axes[0, 1].set_ylabel('Average Mean Error')
        axes[0, 1].set_title('Prediction Error by GRF Component')
        axes[0, 1].set_xticks(range(len(components)))
        axes[0, 1].set_xticklabels([c.replace('_', '\n') for c in components], rotation=45, ha='right')
        
        # Color bars by error level
        max_error = max(component_errors)
        for bar, error in zip(bars, component_errors):
            if error > max_error * 0.7:
                bar.set_color('red')
            elif error > max_error * 0.4:
                bar.set_color('orange') 
            else:
                bar.set_color('green')
        
        # Plot 3: Error over time (steps)
        episode_stats = analysis_results['episode_stats']
        if episode_stats['step_errors']:
            steps = range(len(episode_stats['step_errors']))
            axes[0, 2].plot(steps, episode_stats['step_errors'], alpha=0.7)
            axes[0, 2].set_xlabel('Environment Step')
            axes[0, 2].set_ylabel('Mean Prediction Error')
            axes[0, 2].set_title('Prediction Error Over Time')
        
        # Plot 4: Component error heatmap (by individual dimensions)
        # Get sample dimensional errors for visualization
        sample_result = analysis_results['all_results'][0]
        component_details = []
        for comp in components:
            # Get errors from per-agent dimensional errors since aggregated doesn't have 'errors' field
            if 'per_agent_dimensional_errors' in sample_result and len(sample_result['per_agent_dimensional_errors']) > 0:
                errors_array = sample_result['per_agent_dimensional_errors'][0][comp]['errors']
            else:
                # Fallback: generate mock errors for plotting
                errors_array = np.ones(sample_result['dimensional_errors'][comp]['num_dims']) * sample_result['dimensional_errors'][comp]['mean_error']
            component_details.extend(errors_array)
        
        # Aggregate all dimensional errors across all predictions
        all_dim_errors = np.zeros(115)  # 115 dimensions total
        for result in analysis_results['all_results'][:100]:  # Use first 100 for speed
            for i, comp in enumerate(components):
                start_idx = sum([dimensional_errors[c]['num_dims'] for c in components[:i]])
                end_idx = start_idx + dimensional_errors[comp]['num_dims']
                # Get errors from per-agent dimensional errors
                if 'per_agent_dimensional_errors' in result and len(result['per_agent_dimensional_errors']) > 0:
                    errors_array = result['per_agent_dimensional_errors'][0][comp]['errors']
                else:
                    # Fallback: generate mock errors
                    num_dims = result['dimensional_errors'][comp]['num_dims']
                    errors_array = np.ones(num_dims) * result['dimensional_errors'][comp]['mean_error']
                all_dim_errors[start_idx:end_idx] += errors_array
        
        all_dim_errors /= min(100, len(analysis_results['all_results']))  # Average
        
        # Create heatmap visualization
        heatmap_data = all_dim_errors.reshape(5, 23)  # Reshape for better visualization
        im = axes[1, 0].imshow(heatmap_data, cmap='Reds', aspect='auto')
        axes[1, 0].set_title('Dimensional Error Heatmap\n(Darker = Higher Error)')
        axes[1, 0].set_xlabel('Dimension Index')
        axes[1, 0].set_ylabel('Dimension Groups')
        plt.colorbar(im, ax=axes[1, 0])
        
        # Plot 5: Worst vs Best components comparison
        worst_components = analysis_results['summary']['dimensional_errors']['worst_components'][:5]
        best_components = analysis_results['summary']['dimensional_errors']['best_components'][-5:]
        
        comp_names = [comp[0].replace('_', ' ').title() for comp in worst_components]
        comp_errors = [comp[1]['avg_mean_error'] for comp in worst_components]
        
        axes[1, 1].barh(range(len(comp_names)), comp_errors, color='red', alpha=0.7)
        axes[1, 1].set_xlabel('Average Mean Error')
        axes[1, 1].set_ylabel('Components (Worst)')
        axes[1, 1].set_title('Worst Predicted Components')
        axes[1, 1].set_yticks(range(len(comp_names)))
        axes[1, 1].set_yticklabels(comp_names)
        
        # Plot 6: Action-specific errors
        action_errors = defaultdict(list)
        for result in analysis_results['all_results']:
            action_key = tuple(result['actions'])
            action_errors[action_key].append(result['prediction_error'])
        
        # Show top 10 most common action combinations
        common_actions = sorted(action_errors.items(), key=lambda x: len(x[1]), reverse=True)[:10]
        if common_actions:
            labels = [f"{actions}" for actions, _ in common_actions]
            mean_errors = [np.mean(errors) for _, errors in common_actions]
            
            axes[1, 2].bar(range(len(labels)), mean_errors)
            axes[1, 2].set_xlabel('Action Combinations')
            axes[1, 2].set_ylabel('Mean Prediction Error')
            axes[1, 2].set_title('Error by Action Combination')
            axes[1, 2].set_xticks(range(len(labels)))
            axes[1, 2].set_xticklabels(labels, rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 Plot saved to: {save_path}")
        else:
            plt.show()
    
    def print_summary(self, analysis_results: Dict):
        """Print analysis summary."""
        summary = analysis_results['summary']
        dimensional_errors = summary['dimensional_errors']
        
        print("\n" + "="*80)
        print("🔍 WORLD MODEL PREDICTION ANALYSIS RESULTS")
        print("="*80)
        
        print(f"\n📊 Overall Statistics:")
        print(f"   Total predictions analyzed: {summary['total_predictions']}")
        print(f"   Mean prediction error (MAE): {summary['mean_prediction_error']:.6f}")
        print(f"   Standard deviation: {summary['std_prediction_error']:.6f}")
        print(f"   Median error: {summary['median_prediction_error']:.6f}")
        print(f"   Min/Max error: {summary['min_error']:.6f} / {summary['max_error']:.6f}")
        
        print(f"\n📈 Error Percentiles:")
        for percentile, value in summary['error_percentiles'].items():
            print(f"   {percentile}: {value:.6f}")
        
        print(f"\n🎯 Uncertainty Analysis:")
        print(f"   Mean uncertainty: {summary['mean_uncertainty']:.6f}")
        print(f"   Uncertainty std: {summary['std_uncertainty']:.6f}")
        
        # Dimensional error analysis
        print(f"\n🏈 DIMENSIONAL ERROR ANALYSIS (GRF Simple115v2):")
        print("="*60)
        
        print(f"\n❌ WORST PREDICTED COMPONENTS:")
        for i, (component, stats) in enumerate(dimensional_errors['worst_components'], 1):
            print(f"   {i}. {component.upper().replace('_', ' ')}")
            print(f"      Range: dims {stats['dim_range']} ({stats['num_dims']} dimensions)")
            print(f"      Avg Mean Error: {stats['avg_mean_error']:.6f}")
            print(f"      Worst Max Error: {stats['worst_max_error']:.6f}")
            print(f"      Avg Total Error: {stats['avg_total_error']:.6f}")
            print()
        
        print(f"✅ BEST PREDICTED COMPONENTS:")
        for i, (component, stats) in enumerate(reversed(dimensional_errors['best_components']), 1):
            print(f"   {i}. {component.upper().replace('_', ' ')}")
            print(f"      Range: dims {stats['dim_range']} ({stats['num_dims']} dimensions)")
            print(f"      Avg Mean Error: {stats['avg_mean_error']:.6f}")
            print(f"      Worst Max Error: {stats['worst_max_error']:.6f}")
            print()
        
        print(f"📋 COMPLETE COMPONENT BREAKDOWN:")
        print(f"{'Component':<15} {'Dims':<8} {'Range':<10} {'Avg Error':<12} {'Max Error':<12}")
        print("-" * 70)
        
        all_components = dimensional_errors['by_component']
        for component in ['left_pos', 'left_vel', 'right_pos', 'right_vel', 
                         'ball_pos', 'ball_vel', 'ball_ownership', 'active_player', 'game_mode']:
            stats = all_components[component]
            print(f"{component:<15} {stats['num_dims']:<8} {stats['dim_range']:<10} "
                  f"{stats['avg_mean_error']:<12.6f} {stats['worst_max_error']:<12.6f}")
        
        # Performance assessment
        mean_error = summary['mean_prediction_error']
        print(f"\n💡 OVERALL ASSESSMENT:")
        if mean_error < 0.01:
            print("   ✅ Excellent: Very low prediction errors")
        elif mean_error < 0.05:
            print("   ✅ Good: Low prediction errors")
        elif mean_error < 0.1:
            print("   ⚠️  Moderate: Acceptable but could be improved")
        elif mean_error < 0.2:
            print("   ⚠️  Poor: High prediction errors")
        else:
            print("   ❌ Very Poor: Very high prediction errors")
        
        # Component-specific insights
        worst_component = dimensional_errors['worst_components'][0]
        best_component = dimensional_errors['best_components'][-1]
        
        print(f"\n🔍 KEY INSIGHTS:")
        print(f"   • BIGGEST PROBLEM: {worst_component[0].replace('_', ' ').title()}")
        print(f"     Error is {worst_component[1]['avg_mean_error']:.6f} on average")
        print(f"   • BEST PREDICTED: {best_component[0].replace('_', ' ').title()}")
        print(f"     Error is only {best_component[1]['avg_mean_error']:.6f} on average")
        
        ratio = worst_component[1]['avg_mean_error'] / best_component[1]['avg_mean_error']
        print(f"   • ERROR RATIO: {worst_component[0]} is {ratio:.1f}x worse than {best_component[0]}")
        
        # Uncertainty calibration
        mean_uncertainty = summary['mean_uncertainty']
        if mean_uncertainty > 0 and abs(mean_error - mean_uncertainty) < 0.02:
            print("   ✅ Well-calibrated: Uncertainty matches actual errors")
        elif mean_uncertainty > mean_error * 2:
            print("   ⚠️  Over-confident: Uncertainty too low for actual errors")
        elif mean_uncertainty < mean_error / 2:
            print("   ⚠️  Under-confident: Uncertainty too high for actual errors")


def main():
    parser = argparse.ArgumentParser(description='Analyze world model prediction quality')
    parser.add_argument('--model_dir', type=str, 
                       default='/home/minzheguo/on-policy/onpolicy/scripts/results/Football/academy_run_pass_and_shoot_with_keeper/rmappo/EXP1_Baseline_epochs5_sims10_depth2/wandb/latest-run/files',
                       help='Directory containing trained models')
    parser.add_argument('--episodes', type=int, default=10, 
                       help='Number of episodes to analyze')
    parser.add_argument('--top_k', type=int, default=5,
                       help='Number of top actions to test')
    parser.add_argument('--save_plot', type=str, default=None,
                       help='Path to save analysis plot')
    parser.add_argument('--create_videos', action='store_true', default=True,
                       help='Create comparison videos using render_GRF')
    parser.add_argument('--no_videos', dest='create_videos', action='store_false',
                       help='Skip video creation')
    parser.add_argument('--action_rank_analysis', action='store_true', default=False,
                       help='Run action rank analysis: k episodes using k-th most probable actions consistently')
    
    args = parser.parse_args()
    
    print("🚀 Starting World Model Prediction Analysis")
    print(f"   Model directory: {args.model_dir}")
    print(f"   Episodes: {args.episodes}")
    print(f"   Top-k actions: {args.top_k}")
    
    try:
        # Create analyzer
        analyzer = WorldModelPredictionAnalyzer(
            model_dir=args.model_dir,
            num_agents=2,
            action_dim=19
        )
        
        # Run analysis
        if args.action_rank_analysis:
            # Run action rank analysis: k episodes using k-th most probable actions
            results = analyzer.analyze_action_rank_episodes(
                k=args.top_k,
                create_videos=args.create_videos
            )
        else:
            # Run standard analysis: n episodes testing all top-k actions each step
            results = analyzer.analyze_top_k_predictions(
                n_episodes=args.episodes,
                k=args.top_k,
                create_videos=args.create_videos
            )
        
        # Print results
        if args.action_rank_analysis:
            # Simple summary for action rank analysis
            print("\n" + "="*80)
            print("🔍 ACTION RANK ANALYSIS RESULTS")
            print("="*80)
            print(f"\nAnalyzed {len(results['episode_stats']['action_rank'])} episodes with different action probability ranks")
            print(f"Total predictions: {len(results['all_results'])}")
            print(f"\n🎯 Key Finding: Action rank {results['episode_stats']['action_rank'][np.argmin(results['episode_stats']['avg_error'])]} had lowest prediction error")
            
            # Show correlation between action rank and prediction error
            ranks = results['episode_stats']['action_rank']
            errors = results['episode_stats']['avg_error']
            correlation = np.corrcoef(ranks, errors)[0, 1]
            print(f"📈 Correlation between action rank and prediction error: {correlation:.4f}")
            if abs(correlation) < 0.1:
                print("   → No significant relationship between action probability and prediction accuracy")
            elif correlation > 0.1:
                print("   → Higher probability actions tend to have WORSE predictions")
            else:
                print("   → Higher probability actions tend to have BETTER predictions")
        else:
            analyzer.print_summary(results)
        
        # Create plots (only for standard analysis for now)
        if not args.action_rank_analysis:
            if args.save_plot:
                analyzer.plot_results(results, save_path=args.save_plot)
            else:
                analyzer.plot_results(results)
        
        print("\n✅ Analysis complete!")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
