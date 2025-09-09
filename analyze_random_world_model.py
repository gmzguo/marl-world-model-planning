#!/usr/bin/env python3
"""
Random Action World Model Analysis Script

This script analyzes the prediction quality of a world model trained with random actions,
visualizing results similar to analyze_world_model_predictions.py but using uniform random 
action sampling instead of policy-based actions.
"""

import torch
import numpy as np
import os
import sys
import argparse
from collections import defaultdict
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import pickle
from PIL import Image, ImageDraw, ImageFont

# Add the project root to path
sys.path.append('.')

from onpolicy.envs.football.Football_Env import FootballEnv
from onpolicy.algorithms.world_model.gru_world_model import GRUWorldModel
try:
    from render_GRF import render_from_observation
    RENDER_AVAILABLE = True
except ImportError:
    print("Warning: render_GRF not available, videos will be skipped")
    RENDER_AVAILABLE = False


class RandomActionWorldModelAnalyzer:
    """Analyzes world model prediction accuracy using uniformly random actions."""
    
    def __init__(self, model_dir: str, num_agents: int = 2, vocab_size: int = 19):
        self.model_dir = model_dir
        self.num_agents = num_agents
        self.vocab_size = vocab_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load models
        self.world_model = self._load_world_model()
        self.env = self._create_environment()
        
        print(f"✅ Loaded model from: {model_dir}")
        print(f"   Device: {self.device}")
        print(f"   Agents: {num_agents}, Action vocab: {vocab_size}")
    
    def _load_world_model(self) -> GRUWorldModel:
        """Load the trained world model."""
        world_model_path = os.path.join(self.model_dir, "world_model.pt")
        
        if not os.path.exists(world_model_path):
            raise FileNotFoundError(f"World model not found: {world_model_path}")
        
        checkpoint = torch.load(world_model_path, map_location=self.device)
        
        # Extract configuration from checkpoint
        obs_dim = 115  # GRF simple115v2
        
        # Infer parameters from model structure
        model_state = checkpoint.get('model_state_dict', checkpoint)
        print(f"World model path: {world_model_path}")
        if 'results_config2_large_stable' in world_model_path:
            hidden_dim = 512  # Default
            latent_dim = 256  # Default
            num_layers = 2
            max_seq_len = 5
        elif 'results_config3_aggressive' in world_model_path:
            hidden_dim = 256  # Default
            latent_dim = 128  # Default
            num_layers = 2
            max_seq_len = 2
        else:
            hidden_dim = 256  # Default
            latent_dim = 128  # Default
            num_layers = 2
            max_seq_len = 2
        # latent_dim = 128  # Default  
        # num_layers = 2    # Default
        # max_seq_len = 5   # Default
        predict_reward = 'reward_predictor.0.weight' in model_state
        predict_done = 'done_predictor.0.weight' in model_state
        
        # Create world model
        world_model = GRUWorldModel(
            obs_dim=obs_dim,
            action_dim=19,  # Single discrete action per agent
            num_agents=self.num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            predict_reward=predict_reward,
            predict_done=predict_done,
            device=self.device,
            use_action_embedding=True  # For football environment
        )
        
        # Load state dict
        if 'world_model' in checkpoint:
            world_model.load_state_dict(checkpoint['world_model'])
        elif 'model_state_dict' in checkpoint:
            world_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            world_model.load_state_dict(checkpoint)
        
        world_model.to(self.device)
        world_model.eval()
        
        print(f"   World model loaded: obs_dim={obs_dim}")
        print(f"   Hidden: {hidden_dim}, Latent: {latent_dim}, Layers: {num_layers}")
        print(f"   Max seq len: {max_seq_len}, Predict reward: {predict_reward}, Predict done: {predict_done}")
        
        return world_model
    
    def _create_environment(self):
        """Create a football environment for testing."""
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
        config.video_dir = None
        config.remove_redundancy = False
        config.zero_feature = False
        config.share_reward = False
        
        env = FootballEnv(config)
        return env
    
    def sample_random_actions(self, k: int = 5) -> List[np.ndarray]:
        """Sample k random joint actions uniformly."""
        actions = []
        for _ in range(k):
            joint_action = np.random.randint(0, self.vocab_size, size=self.num_agents)
            actions.append(joint_action)
        return actions
    
    def predict_next_state(self, obs: np.ndarray, actions: np.ndarray, hidden_state=None) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Predict next state using the world model.
        
        Args:
            obs: Observations (num_agents, obs_dim) or (obs_dim,)
            actions: Joint actions (num_agents,)
            hidden_state: Hidden state for recurrent model
            
        Returns:
            predicted_next_obs: Predicted next observations
            uncertainty: Prediction uncertainty (0.0 for deterministic model)
            new_hidden_state: Updated hidden state
        """
        # Use first agent's observation as global observation
        if obs.ndim > 1:
            global_obs = obs[0]  # (obs_dim,)
        else:
            global_obs = obs
        
        # Convert to tensors
        obs_tensor = torch.FloatTensor(global_obs).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, obs_dim)
        actions_tensor = torch.FloatTensor(actions).unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, num_agents)
        
        # Initialize hidden state if not provided
        if hidden_state is None:
            hidden_state = torch.zeros(
                self.world_model.num_layers, 
                1, 
                self.world_model.hidden_dim
            ).to(self.device)
        
        with torch.no_grad():
            self.world_model.eval()
            predictions = self.world_model(obs_tensor, actions_tensor, hidden=hidden_state)
            
            # Extract predictions
            if 'next_states' in predictions:
                predicted_obs = predictions['next_states'].squeeze().cpu().numpy()
            else:
                predicted_obs = predictions['predictions'].cpu().numpy()[0, 0]
            
            # Get new hidden state
            if 'hidden' in predictions:
                new_hidden_state = predictions['hidden']
            else:
                new_hidden_state = hidden_state
        
        # For deterministic model, uncertainty is 0
        uncertainty = 0.0
        
        return predicted_obs, uncertainty, new_hidden_state
    
    def compare_prediction_vs_actual(self, obs: np.ndarray, actions: np.ndarray, hidden_state=None) -> Dict:
        """Compare world model prediction with actual environment step."""
        # Get world model prediction
        predicted_next_obs, uncertainty, new_hidden_state = self.predict_next_state(obs, actions, hidden_state)
        
        # Take actual environment step
        actions_list = actions.tolist() if hasattr(actions, 'tolist') else list(actions)
        try:
            actual_next_obs, rewards, dones, infos = self.env.step(actions_list)
            actual_next_obs = actual_next_obs[0]  # Remove batch dimension
        except AssertionError as e:
            if "call reset()" in str(e):
                # Episode finished, reset environment
                actual_next_obs = self.env.reset()
                actual_next_obs = actual_next_obs[0]  # Remove batch dimension
                rewards = np.zeros((1, 1))  # Dummy reward
                dones = np.ones((1, 1), dtype=bool)  # Episode done
                infos = [{}]  # Dummy info
            else:
                raise e
        
        # Use first agent's observation for comparison
        if actual_next_obs.ndim > 1:
            actual_centralized = actual_next_obs[0]
        else:
            actual_centralized = actual_next_obs
        
        # Calculate prediction error
        prediction_error = np.mean(np.abs(predicted_next_obs - actual_centralized))
        feature_errors = np.abs(predicted_next_obs - actual_centralized)
        
        # Dimensional error analysis
        dimensional_errors = self._analyze_dimensional_errors(predicted_next_obs, actual_centralized)
        
        return {
            'predicted_obs': predicted_next_obs,
            'actual_obs': actual_centralized,
            'prediction_error': prediction_error,
            'feature_errors': feature_errors,
            'dimensional_errors': dimensional_errors,
            'uncertainty': uncertainty,
            'rewards': rewards[0] if hasattr(rewards, '__getitem__') else rewards,
            'dones': dones[0] if hasattr(dones, '__getitem__') else dones,
            'actions': actions,
            'new_hidden_state': new_hidden_state
        }
    
    def _analyze_dimensional_errors(self, predicted_obs: np.ndarray, actual_obs: np.ndarray) -> Dict:
        """
        Analyze prediction errors by GRF simple115v2 representation components.
        """
        errors = np.abs(predicted_obs - actual_obs)
        
        # Define dimension ranges for GRF simple115v2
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
    
    def compare_prediction_vs_actual_simple(self, obs, action, predicted_obs, actual_obs, predicted_reward, actual_reward):
        """Simple comparison of predicted vs actual outcome for a single action."""
        
        # Calculate observation prediction error
        obs_error = np.mean(np.abs(predicted_obs - actual_obs))
        
        # Calculate reward prediction error  
        reward_error = abs(predicted_reward - actual_reward)
        
        # Calculate uncertainty (variance in observation prediction)
        uncertainty = np.var(predicted_obs - actual_obs)
        
        # Overall prediction error (weighted combination)
        total_error = obs_error + 0.1 * reward_error  # Weight reward error less
        
        return {
            'observation_error': obs_error,
            'reward_error': reward_error,
            'prediction_error': total_error,
            'uncertainty': uncertainty,
            'action': action.copy() if hasattr(action, 'copy') else action,
            'predicted_obs_sample': predicted_obs[:10] if len(predicted_obs) > 10 else predicted_obs,  # Store sample for debugging
            'actual_obs_sample': actual_obs[:10] if len(actual_obs) > 10 else actual_obs
        }
    
    def analyze_random_predictions(self, n_episodes: int = 10, k: int = 1, max_steps: int = 50, create_videos: bool = False) -> Dict:
        """Analyze world model predictions for random actions over multiple episodes."""
        all_results = []
        episode_stats = defaultdict(list)
        video_data = []
        
        print(f"\n🔍 Analyzing {n_episodes} episodes with random actions...")
        
        for episode in range(n_episodes):
            # Reset environment
            obs = self.env.reset()[0]  # Remove batch dimension
            
            episode_obs = []
            episode_predicted_obs = []
            hidden_state = None
            
            # Store initial observation for both sequences
            if create_videos and episode < 3:
                episode_obs.append(obs[0] if obs.ndim > 1 else obs)
                episode_predicted_obs.append(obs[0] if obs.ndim > 1 else obs)  # Start with same initial obs
            
            for step in range(max_steps):
                # Sample one random action for this step
                action = self.sample_random_actions(k=1)[0]
                
                # Get world model prediction for this action
                predicted_obs, predicted_reward, new_hidden_state = self.predict_next_state(obs, action, hidden_state)
                
                # Take actual environment step with the same action
                action_list = action.tolist() if hasattr(action, 'tolist') else list(action)
                try:
                    next_obs, actual_reward, dones, _ = self.env.step(action_list)
                    next_obs = next_obs[0]  # Remove batch dimension
                except AssertionError as e:
                    if "call reset()" in str(e):
                        print(f"Episode {episode} finished early at step {step}")
                        break
                    else:
                        raise e
                
                # Store next observations for video (aligned sequences)
                if create_videos and episode < 3:
                    episode_obs.append(next_obs[0] if next_obs.ndim > 1 else next_obs)
                    episode_predicted_obs.append(predicted_obs)
                
                # Compare prediction vs actual outcome
                result = self.compare_prediction_vs_actual_simple(
                    obs, action, predicted_obs, next_obs, predicted_reward, actual_reward[0]
                )
                all_results.append(result)
                
                # Record statistics
                episode_stats['step_errors'].append(result['prediction_error'])
                episode_stats['step_uncertainties'].append(result['uncertainty'])
                
                # Update for next step
                obs = next_obs
                hidden_state = new_hidden_state
                
                if dones[0]:
                    break
            
            # Store video data for this episode
            if create_videos and episode < 3 and episode_obs and episode_predicted_obs:
                video_data.append({
                    'episode': episode,
                    'actual_obs': episode_obs,
                    'predicted_obs': episode_predicted_obs
                })
            
            if (episode + 1) % 5 == 0:
                print(f"   Completed episode {episode + 1}/{n_episodes}")
        
        # Video creation is now handled separately in main() using create_all_visualizations_from_video_data()
        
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
    
    def _aggregate_dimensional_errors(self, all_results: List[Dict]) -> Dict:
        """Aggregate dimensional errors across all predictions."""
        if not all_results:
            return {}
        
        # For simplified results, create basic aggregation
        # Since we're not doing detailed dimensional analysis anymore,
        # just return basic statistics from the simplified comparison
        observation_errors = [r['observation_error'] for r in all_results]
        reward_errors = [r['reward_error'] for r in all_results]
        
        return {
            'observation_errors': {
                'mean': np.mean(observation_errors),
                'std': np.std(observation_errors),
                'min': np.min(observation_errors),
                'max': np.max(observation_errors),
                'num_predictions': len(observation_errors)
            },
            'reward_errors': {
                'mean': np.mean(reward_errors),
                'std': np.std(reward_errors),
                'min': np.min(reward_errors),
                'max': np.max(reward_errors),
                'num_predictions': len(reward_errors)
            }
        }
    
    def extract_frames_from_gif(self, gif_path: str, num_frames: int = 5, output_prefix: str = None) -> bool:
        """
        Extract the first N frames from a GIF as individual images.
        
        Args:
            gif_path: Path to the input GIF
            num_frames: Number of frames to extract (default: 5)
            output_prefix: Prefix for output files (default: derived from gif_path)
        """
        
        if not os.path.exists(gif_path):
            print(f"❌ Error: GIF not found: {gif_path}")
            return False
        
        # Create output prefix if not provided
        if output_prefix is None:
            base_name = os.path.splitext(os.path.basename(gif_path))[0]
            output_prefix = f"{base_name}_frame"
        
        try:
            # Open the GIF
            gif = Image.open(gif_path)
            
            print(f"🎬 Extracting first {num_frames} frames from: {gif_path}")
            
            extracted_count = 0
            frame_index = 0
            
            # Extract frames
            try:
                while extracted_count < num_frames:
                    # Save current frame
                    output_path = f"{output_prefix}_{frame_index:02d}.png"
                    
                    # Convert to RGB if necessary (GIFs might be in palette mode)
                    frame = gif.convert('RGB')
                    frame.save(output_path)
                    
                    print(f"   💾 Saved frame {frame_index}: {output_path}")
                    
                    extracted_count += 1
                    frame_index += 1
                    
                    # Move to next frame
                    gif.seek(gif.tell() + 1)
                    
            except EOFError:
                print(f"   ⚠️  Reached end of GIF after {extracted_count} frames")
            
            print(f"✅ Extracted {extracted_count} frames successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error extracting frames: {e}")
            return False

    def create_comparison_grid(self, actual_prefix: str, predicted_prefix: str, num_frames: int = 5, 
                              output_path: str = "frames_comparison.png") -> bool:
        """
        Create a comparison grid showing predicted vs actual frames.
        Predicted frames on top, actual frames on bottom.
        
        Args:
            actual_prefix: Prefix for actual frame files
            predicted_prefix: Prefix for predicted frame files  
            num_frames: Number of frames to include
            output_path: Output path for the comparison grid
        """
        
        frames_actual = []
        frames_predicted = []
        
        # Load frames
        for i in range(num_frames):
            actual_path = f"{actual_prefix}_{i:02d}.png"
            predicted_path = f"{predicted_prefix}_{i:02d}.png"
            
            if os.path.exists(actual_path) and os.path.exists(predicted_path):
                frames_actual.append(Image.open(actual_path))
                frames_predicted.append(Image.open(predicted_path))
            else:
                print(f"⚠️  Missing frame {i}: {actual_path} or {predicted_path}")
                break
        
        if not frames_actual:
            print("❌ No frames to combine")
            return False
        
        # Get dimensions
        frame_width, frame_height = frames_actual[0].size
        
        # Calculate grid dimensions
        cols = len(frames_actual)
        rows = 2  # predicted and actual
        margin = 20
        label_height = 40
        
        grid_width = cols * frame_width + (cols + 1) * margin
        grid_height = rows * frame_height + (rows + 1) * margin + 2 * label_height
        
        # Create grid image
        grid = Image.new('RGB', (grid_width, grid_height), color='white')
        
        # Add frames to grid
        for col, (actual_frame, predicted_frame) in enumerate(zip(frames_actual, frames_predicted)):
            # Calculate positions
            x = margin + col * (frame_width + margin)
            
            # Predicted frame (top row)
            y_predicted = margin + label_height
            grid.paste(predicted_frame, (x, y_predicted))
            
            # Actual frame (bottom row)  
            y_actual = margin + label_height + frame_height + margin + label_height
            grid.paste(actual_frame, (x, y_actual))
        
        # Add labels using PIL's basic drawing
        draw = ImageDraw.Draw(grid)
        
        # Try to load a font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()
        
        # Draw row labels
        draw.text((10, label_height // 2), "🤖 World Model Prediction", fill='blue', font=font)
        draw.text((10, margin + label_height + frame_height + margin + label_height // 2), 
                  "🎯 Actual Environment", fill='green', font=font)
        
        # Draw column labels (frame numbers)
        for col in range(len(frames_actual)):
            x = margin + col * (frame_width + margin) + frame_width // 2
            draw.text((x - 30, 5), f"Step {col}", fill='black', font=font)
        
        # Save grid
        grid.save(output_path)
        print(f"✅ Comparison grid saved to: {output_path}")
        print(f"📏 Grid dimensions: {grid_width}x{grid_height}")
        return True

    def combine_gifs_side_by_side(self, actual_path: str, predicted_path: str, 
                                 output_path: str, title: str = "World Model Comparison") -> bool:
        """
        Combine two GIFs side by side with labels for easy comparison.
        
        Args:
            actual_path: Path to the actual environment GIF
            predicted_path: Path to the predicted environment GIF  
            output_path: Path for the combined output GIF
            title: Title to display at the top
        """
        
        try:
            # Open both GIFs
            actual_gif = Image.open(actual_path)
            predicted_gif = Image.open(predicted_path)
            
            # Get dimensions
            actual_frames = []
            predicted_frames = []
            
            # Extract all frames from actual GIF
            try:
                while True:
                    actual_frames.append(actual_gif.copy())
                    actual_gif.seek(actual_gif.tell() + 1)
            except EOFError:
                pass
            
            # Extract all frames from predicted GIF
            try:
                while True:
                    predicted_frames.append(predicted_gif.copy())
                    predicted_gif.seek(predicted_gif.tell() + 1)
            except EOFError:
                pass
            
            # Get dimensions of first frames
            actual_width, actual_height = actual_frames[0].size
            predicted_width, predicted_height = predicted_frames[0].size
            
            # Calculate combined dimensions
            max_height = max(actual_height, predicted_height)
            combined_width = actual_width + predicted_width + 40  # 40px gap
            title_height = 60
            label_height = 30
            total_height = max_height + title_height + label_height + 20
            
            # Determine number of frames (use minimum)
            num_frames = min(len(actual_frames), len(predicted_frames))
            
            combined_frames = []
            
            for i in range(num_frames):
                # Create new frame
                combined_frame = Image.new('RGB', (combined_width, total_height), color='white')
                draw = ImageDraw.Draw(combined_frame)
                
                # Try to load a font, fallback to default if not available
                try:
                    title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
                    label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
                except:
                    try:
                        title_font = ImageFont.load_default()
                        label_font = ImageFont.load_default()
                    except:
                        title_font = None
                        label_font = None
                
                # Draw title
                if title_font:
                    title_bbox = draw.textbbox((0, 0), title, font=title_font)
                    title_x = (combined_width - (title_bbox[2] - title_bbox[0])) // 2
                    draw.text((title_x, 10), title, fill='black', font=title_font)
                
                # Draw labels
                if label_font:
                    # Actual label
                    actual_label = "🎯 Actual Environment"
                    actual_bbox = draw.textbbox((0, 0), actual_label, font=label_font)
                    actual_x = (actual_width - (actual_bbox[2] - actual_bbox[0])) // 2
                    draw.text((actual_x, title_height), actual_label, fill='green', font=label_font)
                    
                    # Predicted label
                    predicted_label = "🤖 World Model Prediction"
                    predicted_bbox = draw.textbbox((0, 0), predicted_label, font=label_font)
                    predicted_x = actual_width + 40 + (predicted_width - (predicted_bbox[2] - predicted_bbox[0])) // 2
                    draw.text((predicted_x, title_height), predicted_label, fill='blue', font=label_font)
                
                # Paste actual frame
                actual_y = title_height + label_height + 10
                combined_frame.paste(actual_frames[i], (0, actual_y))
                
                # Paste predicted frame
                predicted_x = actual_width + 40
                combined_frame.paste(predicted_frames[i], (predicted_x, actual_y))
                
                # Draw a separator line
                draw.line([(actual_width + 20, actual_y), (actual_width + 20, actual_y + max_height)], 
                          fill='gray', width=2)
                
                # Add frame number
                frame_text = f"Frame {i+1}/{num_frames}"
                if label_font:
                    frame_bbox = draw.textbbox((0, 0), frame_text, font=label_font)
                    frame_x = combined_width - (frame_bbox[2] - frame_bbox[0]) - 10
                    draw.text((frame_x, total_height - 25), frame_text, fill='gray', font=label_font)
                
                combined_frames.append(combined_frame)
            
            # Save combined GIF
            if combined_frames:
                # Get duration from original GIF (default to 100ms if not available)
                try:
                    duration = actual_gif.info.get('duration', 100)
                except:
                    duration = 100
                    
                combined_frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=combined_frames[1:],
                    duration=duration,
                    loop=0
                )
                print(f"✅ Combined GIF saved to: {output_path}")
                print(f"📊 Combined {num_frames} frames from both GIFs")
                print(f"📏 Output dimensions: {combined_width}x{total_height}")
                return True
            else:
                print("❌ Error: No frames to combine")
                return False
                
        except Exception as e:
            print(f"❌ Error combining GIFs: {e}")
            return False

    def _create_comparison_videos(self, video_data: List[Dict]):
        """Create videos comparing actual vs predicted observations."""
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
            
            if len(actual_obs) < 5:
                print(f"   Skipping episode {episode}: too short ({len(actual_obs)} frames)")
                continue
            
            # Create GIF files
            actual_gif_path = f"random_world_model_episode_{episode}_actual.gif"
            predicted_gif_path = f"random_world_model_episode_{episode}_predicted.gif"
            
            try:
                render_from_observation(actual_obs, actual_gif_path, video_fps=5)
                print(f"   ✅ Created actual GIF: {actual_gif_path}")
                
                render_from_observation(predicted_obs, predicted_gif_path, video_fps=5)
                print(f"   ✅ Created predicted GIF: {predicted_gif_path}")
                
            except Exception as e:
                print(f"   ❌ Failed to create video for episode {episode}: {e}")
    
    def plot_results(self, analysis_results: Dict, save_path: str = None):
        """Plot analysis results."""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Random Action World Model Analysis Results', fontsize=16)
        
        # Plot 1: Prediction error distribution
        errors = [r['prediction_error'] for r in analysis_results['all_results']]
        axes[0, 0].hist(errors, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('Prediction Error (MAE)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Prediction Errors\n(Random Actions)')
        axes[0, 0].axvline(np.mean(errors), color='red', linestyle='--', label=f'Mean: {np.mean(errors):.4f}')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Simplified error breakdown
        dimensional_errors = analysis_results['summary']['dimensional_errors']
        if dimensional_errors:
            error_types = ['Observation', 'Reward']
            error_means = [dimensional_errors['observation_errors']['mean'], 
                          dimensional_errors['reward_errors']['mean']]
            error_stds = [dimensional_errors['observation_errors']['std'],
                         dimensional_errors['reward_errors']['std']]
            
            bars = axes[0, 1].bar(range(len(error_types)), error_means, alpha=0.7, 
                                yerr=error_stds, capsize=5)
            axes[0, 1].set_xlabel('Error Type')
            axes[0, 1].set_ylabel('Mean Error')
            axes[0, 1].set_title('Prediction Error by Type\n(Random Actions)')
            axes[0, 1].set_xticks(range(len(error_types)))
            axes[0, 1].set_xticklabels(error_types)
            axes[0, 1].grid(True, alpha=0.3)
            
            # Color bars differently
            bars[0].set_color('skyblue')  # Observation
            bars[1].set_color('lightcoral')  # Reward
        else:
            axes[0, 1].text(0.5, 0.5, 'No dimensional\nerror data', 
                           ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Error Breakdown\n(No Data)')
        
        # Plot 3: Error over time (steps)
        episode_stats = analysis_results['episode_stats']
        if episode_stats['step_errors']:
            steps = range(len(episode_stats['step_errors']))
            axes[0, 2].plot(steps, episode_stats['step_errors'], alpha=0.7)
            axes[0, 2].set_xlabel('Environment Step')
            axes[0, 2].set_ylabel('Mean Prediction Error')
            axes[0, 2].set_title('Prediction Error Over Time\n(Random Actions)')
            axes[0, 2].grid(True, alpha=0.3)
        
        # Plot 4: Random action distribution
        action_counts = defaultdict(int)
        for result in analysis_results['all_results']:
            action_tuple = tuple(result['action'])
            action_counts[action_tuple] += 1
        
        # Show top 20 most sampled actions
        sorted_actions = sorted(action_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        if sorted_actions:
            labels = [str(action) for action, _ in sorted_actions]
            freqs = [count for _, count in sorted_actions]
            
            axes[1, 0].bar(range(len(labels)), freqs)
            axes[1, 0].set_xlabel('Random Action Combinations')
            axes[1, 0].set_ylabel('Frequency')
            axes[1, 0].set_title('Most Sampled Random Actions')
            axes[1, 0].set_xticks(range(len(labels)))
            axes[1, 0].set_xticklabels(labels, rotation=45, ha='right')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 5: Observation vs Reward error comparison
        dimensional_errors = analysis_results['summary']['dimensional_errors']
        if dimensional_errors:
            obs_errors = [r['observation_error'] for r in analysis_results['all_results']]
            reward_errors = [r['reward_error'] for r in analysis_results['all_results']]
            
            axes[1, 1].scatter(obs_errors, reward_errors, alpha=0.5, s=10)
            axes[1, 1].set_xlabel('Observation Error')
            axes[1, 1].set_ylabel('Reward Error')
            axes[1, 1].set_title('Observation vs Reward Prediction Errors\n(Random Actions)')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No error data', ha='center', va='center', 
                           transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Error Comparison\n(No Data)')
        
        # Plot 6: Error vs action diversity
        # Group results by unique actions to see if certain actions are harder to predict
        action_error_map = defaultdict(list)
        for result in analysis_results['all_results']:
            action_key = tuple(result['action'])
            action_error_map[action_key].append(result['prediction_error'])
        
        # Calculate mean error for each action
        action_mean_errors = {action: np.mean(errors) for action, errors in action_error_map.items()}
        
        # Show distribution of mean errors across actions
        if action_mean_errors:
            mean_errors_list = list(action_mean_errors.values())
            axes[1, 2].hist(mean_errors_list, bins=20, alpha=0.7, edgecolor='black')
            axes[1, 2].set_xlabel('Mean Error per Action')
            axes[1, 2].set_ylabel('Number of Actions')
            axes[1, 2].set_title('Error Distribution Across\nRandom Actions')
            axes[1, 2].axvline(np.mean(mean_errors_list), color='red', linestyle='--',
                             label=f'Overall Mean: {np.mean(mean_errors_list):.4f}')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        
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
        print("🔍 RANDOM ACTION WORLD MODEL ANALYSIS RESULTS")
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
        
        # Simplified error analysis
        print(f"\n🏈 SIMPLIFIED ERROR ANALYSIS:")
        print("="*60)
        
        if dimensional_errors:
            print(f"\n👁️ OBSERVATION PREDICTION ERRORS:")
            obs_errors = dimensional_errors['observation_errors']
            print(f"   Mean Error: {obs_errors['mean']:.6f}")
            print(f"   Std Dev: {obs_errors['std']:.6f}")
            print(f"   Min/Max: {obs_errors['min']:.6f} / {obs_errors['max']:.6f}")
            print(f"   Predictions: {obs_errors['num_predictions']}")
            
            print(f"\n🎯 REWARD PREDICTION ERRORS:")
            reward_errors = dimensional_errors['reward_errors']
            print(f"   Mean Error: {reward_errors['mean']:.6f}")
            print(f"   Std Dev: {reward_errors['std']:.6f}")
            print(f"   Min/Max: {reward_errors['min']:.6f} / {reward_errors['max']:.6f}")
            print(f"   Predictions: {reward_errors['num_predictions']}")
        else:
            print("   No dimensional error data available")
        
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
        
        print(f"\n🎯 NOTE: This analysis uses uniformly random actions")
        print("   Results show baseline world model performance without policy bias")

    def create_all_visualizations_from_video_data(self, video_data, model_dir: str = None):
        """Create all visualizations directly from video data - much simpler approach."""
        if not video_data:
            print("⚠️  No video data available for visualization")
            return
        
        # Import render function
        try:
            from render_GRF import _render_frame
            from PIL import Image
            import cv2
            
            def render_single_observation(obs):
                """Convert a single observation to a PIL Image."""
                frame_array = _render_frame(obs)
                # Convert from RGB numpy array to PIL Image
                return Image.fromarray(frame_array)
            
            def save_frames_as_gif(pil_frames, output_path, duration=100):
                """Save a list of PIL Images as a GIF."""
                if pil_frames:
                    pil_frames[0].save(
                        output_path,
                        save_all=True,
                        append_images=pil_frames[1:],
                        duration=duration,
                        loop=0
                    )
                    
        except ImportError as e:
            print(f"❌ Could not import render functions - visualization disabled: {e}")
            return
        
        # Create visualization directory
        if model_dir:
            viz_dir = os.path.join(model_dir, 'visualization')
            os.makedirs(viz_dir, exist_ok=True)
            print(f"📁 Created visualization directory: {viz_dir}")
        else:
            viz_dir = "."
        
        print(f"\n🎬 Creating all visualizations from video data...")
        
        for ep_data in video_data:
            episode = ep_data['episode']
            actual_obs = ep_data['actual_obs']
            predicted_obs = ep_data['predicted_obs']
            
            print(f"\n📊 Episode {episode}: {len(actual_obs)} frames")
            
            # Create frames for both sequences
            actual_frames = []
            predicted_frames = []
            
            for obs in actual_obs:
                frame = render_single_observation(obs)
                actual_frames.append(frame)
            
            for obs in predicted_obs:
                frame = render_single_observation(obs)
                predicted_frames.append(frame)
            
            # 1. Create individual GIFs
            actual_gif_path = os.path.join(viz_dir, f"episode_{episode}_actual.gif")
            predicted_gif_path = os.path.join(viz_dir, f"episode_{episode}_predicted.gif")
            
            save_frames_as_gif(actual_frames, actual_gif_path)
            save_frames_as_gif(predicted_frames, predicted_gif_path)
            print(f"   ✅ Created GIFs: {os.path.basename(actual_gif_path)}, {os.path.basename(predicted_gif_path)}")
            
            # 2. Create combined side-by-side GIF (show all frames up to 50)
            max_combined_frames = min(50, len(actual_frames))
            combined_gif_path = os.path.join(viz_dir, f"episode_{episode}_combined.gif")
            self._create_combined_gif_from_frames(
                actual_frames[:max_combined_frames], 
                predicted_frames[:max_combined_frames], 
                combined_gif_path, 
                f"Episode {episode} - World Model Comparison ({max_combined_frames} steps)"
            )
            print(f"   ✅ Created combined GIF: {os.path.basename(combined_gif_path)} ({max_combined_frames} frames)")
            
            # 3. Extract first 5 frames as individual images (for detailed analysis)
            num_detail_frames = min(5, len(actual_frames))
            for i in range(num_detail_frames):
                # Save actual frame
                actual_frame_path = os.path.join(viz_dir, f"episode_{episode}_actual_frame_{i:02d}.png")
                actual_frames[i].save(actual_frame_path)
                
                # Save predicted frame
                predicted_frame_path = os.path.join(viz_dir, f"episode_{episode}_predicted_frame_{i:02d}.png")
                predicted_frames[i].save(predicted_frame_path)
            
            print(f"   ✅ Extracted first {num_detail_frames} frames for detailed analysis")
            
            # 4. Create comparison grid (show only first 5 steps for clarity)
            grid_path = os.path.join(viz_dir, f"episode_{episode}_comparison_grid.png")
            self._create_comparison_grid_from_frames(
                actual_frames[:num_detail_frames], 
                predicted_frames[:num_detail_frames], 
                grid_path, 
                f"Episode {episode} - First {num_detail_frames} Steps Comparison"
            )
            print(f"   ✅ Created comparison grid: {os.path.basename(grid_path)} ({num_detail_frames} steps)")
        
        print(f"\n🎉 All visualizations created in: {viz_dir}")

    def _create_combined_gif_from_frames(self, actual_frames, predicted_frames, output_path: str, title: str = "World Model Comparison"):
        """Create a combined side-by-side GIF from frame lists."""
        try:
            # Determine number of frames (use minimum)
            num_frames = min(len(actual_frames), len(predicted_frames))
            
            if num_frames == 0:
                print("❌ No frames to combine")
                return False
                
            # Get dimensions of first frames
            actual_width, actual_height = actual_frames[0].size
            predicted_width, predicted_height = predicted_frames[0].size
            
            # Calculate combined dimensions
            max_height = max(actual_height, predicted_height)
            combined_width = actual_width + predicted_width + 40  # 40px gap
            title_height = 60
            label_height = 30
            total_height = max_height + title_height + label_height + 20
            
            combined_frames = []
            
            for i in range(num_frames):
                # Create new frame
                combined_frame = Image.new('RGB', (combined_width, total_height), color='white')
                draw = ImageDraw.Draw(combined_frame)
                
                # Try to load a font
                try:
                    title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
                    label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
                except:
                    title_font = ImageFont.load_default()
                    label_font = ImageFont.load_default()
                
                # Draw title
                if title_font:
                    title_bbox = draw.textbbox((0, 0), title, font=title_font)
                    title_x = (combined_width - (title_bbox[2] - title_bbox[0])) // 2
                    draw.text((title_x, 10), title, fill='black', font=title_font)
                
                # Draw labels
                if label_font:
                    # Actual label
                    actual_label = "🎯 Actual Environment"
                    actual_bbox = draw.textbbox((0, 0), actual_label, font=label_font)
                    actual_x = (actual_width - (actual_bbox[2] - actual_bbox[0])) // 2
                    draw.text((actual_x, title_height), actual_label, fill='green', font=label_font)
                    
                    # Predicted label
                    predicted_label = "🤖 World Model Prediction"
                    predicted_bbox = draw.textbbox((0, 0), predicted_label, font=label_font)
                    predicted_x = actual_width + 40 + (predicted_width - (predicted_bbox[2] - predicted_bbox[0])) // 2
                    draw.text((predicted_x, title_height), predicted_label, fill='blue', font=label_font)
                
                # Paste actual frame
                actual_y = title_height + label_height + 10
                combined_frame.paste(actual_frames[i], (0, actual_y))
                
                # Paste predicted frame
                predicted_x = actual_width + 40
                combined_frame.paste(predicted_frames[i], (predicted_x, actual_y))
                
                # Draw a separator line
                draw.line([(actual_width + 20, actual_y), (actual_width + 20, actual_y + max_height)], 
                          fill='gray', width=2)
                
                # Add frame number
                frame_text = f"Frame {i+1}/{num_frames}"
                if label_font:
                    frame_bbox = draw.textbbox((0, 0), frame_text, font=label_font)
                    frame_x = combined_width - (frame_bbox[2] - frame_bbox[0]) - 10
                    draw.text((frame_x, total_height - 25), frame_text, fill='gray', font=label_font)
                
                combined_frames.append(combined_frame)
            
            # Save combined GIF
            combined_frames[0].save(
                output_path,
                save_all=True,
                append_images=combined_frames[1:],
                duration=100,
                loop=0
            )
            return True
                
        except Exception as e:
            print(f"❌ Error creating combined GIF: {e}")
            return False

    def _create_comparison_grid_from_frames(self, actual_frames, predicted_frames, output_path: str, title: str = "Frame Comparison"):
        """Create a comparison grid from frame lists."""
        try:
            num_frames = min(len(actual_frames), len(predicted_frames))
            if num_frames == 0:
                return False
            
            # Get dimensions
            frame_width, frame_height = actual_frames[0].size
            
            # Calculate grid dimensions
            cols = num_frames
            rows = 2  # predicted and actual
            margin = 20
            label_height = 40
            
            grid_width = cols * frame_width + (cols + 1) * margin
            grid_height = rows * frame_height + (rows + 1) * margin + 2 * label_height
            
            # Create grid image
            grid = Image.new('RGB', (grid_width, grid_height), color='white')
            
            # Add frames to grid
            for col in range(num_frames):
                # Calculate positions
                x = margin + col * (frame_width + margin)
                
                # Predicted frame (top row)
                y_predicted = margin + label_height
                grid.paste(predicted_frames[col], (x, y_predicted))
                
                # Actual frame (bottom row)  
                y_actual = margin + label_height + frame_height + margin + label_height
                grid.paste(actual_frames[col], (x, y_actual))
            
            # Add labels
            draw = ImageDraw.Draw(grid)
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
            except:
                font = ImageFont.load_default()
            
            # Draw row labels
            draw.text((10, label_height // 2), "🤖 World Model Prediction", fill='blue', font=font)
            draw.text((10, margin + label_height + frame_height + margin + label_height // 2), 
                      "🎯 Actual Environment", fill='green', font=font)
            
            # Draw column labels (frame numbers)
            for col in range(num_frames):
                x = margin + col * (frame_width + margin) + frame_width // 2
                draw.text((x - 30, 5), f"Step {col}", fill='black', font=font)
            
            # Save grid
            grid.save(output_path)
            return True
            
        except Exception as e:
            print(f"❌ Error creating comparison grid: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description='Analyze world model trained with random actions')
    parser.add_argument('--model_dir', type=str, required=True,
                       help='Directory containing trained world model')
    parser.add_argument('--episodes', type=int, default=10, 
                       help='Number of episodes to analyze')

    parser.add_argument('--max_steps', type=int, default=50,
                       help='Maximum steps per episode to analyze')
    parser.add_argument('--save_plot', type=str, default=None,
                       help='Path to save analysis plot')
    parser.add_argument('--create_videos', action='store_true', default=False,
                       help='Create comparison videos')
    parser.add_argument('--extract_frames', type=int, default=0,
                       help='Extract first N frames from GIFs (0 to disable)')
    parser.add_argument('--combine_gifs', action='store_true', default=False,
                       help='Combine actual and predicted GIFs side by side')
    parser.add_argument('--num_agents', type=int, default=2,
                       help='Number of agents')
    parser.add_argument('--vocab_size', type=int, default=19,
                       help='Action vocabulary size')
    
    args = parser.parse_args()
    
    print("🚀 Starting Random Action World Model Analysis")
    print(f"   Model directory: {args.model_dir}")
    print(f"   Episodes: {args.episodes}")
    print(f"   Max steps per episode: {args.max_steps}")
    
    try:
        # Create analyzer
        analyzer = RandomActionWorldModelAnalyzer(
            model_dir=args.model_dir,
            num_agents=args.num_agents,
            vocab_size=args.vocab_size
        )
        
        # Run analysis
        results = analyzer.analyze_random_predictions(
            n_episodes=args.episodes,
            k=1,
            max_steps=args.max_steps,
            create_videos=args.create_videos
        )
        
        # Print results
        analyzer.print_summary(results)
        
        # Create plots
        if args.save_plot:
            analyzer.plot_results(results, save_path=args.save_plot)
        else:
            analyzer.plot_results(results)
        
        # Create all visualizations directly from video data (much simpler!)
        if args.create_videos or args.extract_frames > 0 or args.combine_gifs:
            analyzer.create_all_visualizations_from_video_data(results.get('video_data', []), args.model_dir)
        
        print("\n✅ Analysis complete!")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

