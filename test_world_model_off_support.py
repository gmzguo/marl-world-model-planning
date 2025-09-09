#!/usr/bin/env python3
"""
World Model Off-Support Testing Framework

This script systematically tests the world model's ability to predict outcomes
for joint actions that are increasingly "off-support" - meaning they are
less likely under the individual agent policies.

The goal is to understand:
1. How well the world model generalizes to unlikely joint actions
2. Whether the world model is overfitting to the policy's action distribution
3. The impact of action correlation on prediction accuracy
"""

import torch
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict
import pickle
from typing import Dict, List, Tuple, Optional

# Import your world model and related classes
from onpolicy.algorithms.world_model.stochastic_world_model import StochasticWorldModel
from onpolicy.runner.shared.football_runner import FootballRunner
from onpolicy.config import get_config


class OffSupportTester:
    """
    Tests world model performance on different types of joint actions:
    1. On-support: Actions likely under individual policies
    2. Partially off-support: Some agents use likely actions, others use unlikely
    3. Fully off-support: All agents use unlikely actions
    4. Random actions: Completely uncorrelated random actions
    """

    def __init__(self, config, world_model_path: str):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load the trained world model
        self.world_model = self._load_world_model(world_model_path)

        # Initialize environment for collecting test data
        self.runner = FootballRunner(config)
        self.runner.envs = self.runner.eval_envs  # Use eval envs for testing

        # Action space information
        self.action_dim = self.config.action_dim if hasattr(self.config, 'action_dim') else 19  # GRF action space
        self.num_agents = self.config.num_agents

    def _load_world_model(self, model_path: str) -> StochasticWorldModel:
        """Load the trained world model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=self.device)

        # Extract world model configuration from checkpoint or use defaults
        obs_dim = checkpoint.get('obs_dim', 115)  # GRF simple115v2
        action_dim = self.num_agents * (checkpoint.get('action_dim', 19))
        hidden_dim = checkpoint.get('world_model_hidden_dim', 256)
        latent_dim = checkpoint.get('world_model_latent_dim', 128)
        stochastic_dim = checkpoint.get('world_model_stochastic_dim', 32)
        num_layers = checkpoint.get('world_model_num_layers', 2)

        # Create world model instance
        world_model = StochasticWorldModel(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_agents=self.num_agents,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            stochastic_dim=stochastic_dim,
            num_layers=num_layers,
            device=self.device
        )

        # Load state dict
        if 'world_model' in checkpoint:
            world_model.load_state_dict(checkpoint['world_model'])
        else:
            world_model.load_state_dict(checkpoint)

        world_model.to(self.device)
        world_model.eval()

        print(f"Loaded world model: {model_path}")
        print(f"Model parameters: obs_dim={obs_dim}, action_dim={action_dim}, hidden_dim={hidden_dim}")
        print(f"Stochastic dim: {stochastic_dim}, Layers: {num_layers}")

        return world_model

    def collect_policy_action_distributions(self, n_episodes: int = 100) -> Dict:
        """
        Collect action distributions from the trained policies to understand
        what constitutes "on-support" vs "off-support" actions.
        """
        print(f"Collecting action distributions from {n_episodes} episodes...")

        action_distributions = {
            'individual': [defaultdict(int) for _ in range(self.num_agents)],
            'joint': defaultdict(int),
            'conditional': []  # For correlation analysis
        }

        total_actions = 0

        for episode in range(n_episodes):
            obs = self.runner.eval_envs.reset()

            for step in range(self.runner.episode_length):
                # Get actions from the trained policy
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.runner.collect(step)

                # Record individual agent actions
                for agent_idx in range(self.num_agents):
                    action = actions[0, agent_idx, 0]  # First env, agent, action dim
                    action_distributions['individual'][agent_idx][action] += 1

                # Record joint actions
                joint_action = tuple(actions[0, :, 0])  # All agents' actions
                action_distributions['joint'][joint_action] += 1

                # Record conditional probabilities for correlation analysis
                action_distributions['conditional'].append({
                    'agent_0_action': actions[0, 0, 0],
                    'agent_1_action': actions[0, 1, 0],
                    'obs': obs[0].copy()  # Store observation for context
                })

                total_actions += 1

                # Step environment
                obs, rewards, dones, infos = self.runner.eval_envs.step(actions_env)

                if np.any(dones):
                    break

        # Convert to probabilities
        for agent_idx in range(self.num_agents):
            total = sum(action_distributions['individual'][agent_idx].values())
            for action in action_distributions['individual'][agent_idx]:
                action_distributions['individual'][agent_idx][action] /= total

        total_joint = sum(action_distributions['joint'].values())
        for joint_action in action_distributions['joint']:
            action_distributions['joint'][joint_action] /= total_joint

        print(f"Collected {total_actions} action samples")
        print(f"Unique joint actions observed: {len(action_distributions['joint'])}")

        return action_distributions

    def generate_test_action_sets(self, action_distributions: Dict, n_samples: int = 1000) -> Dict[str, List]:
        """
        Generate different types of test action sets with varying degrees of "off-support".

        Returns:
            test_sets: Dict with keys like 'on_support', 'partially_off', 'fully_off', 'random'
        """
        print("Generating test action sets...")

        test_sets = {
            'on_support': [],      # Joint actions sampled from observed distribution
            'partially_off': [],   # One agent uses on-support, other uses off-support
            'fully_off': [],       # Both agents use off-support actions
            'random': []           # Completely random actions
        }

        # Get action probabilities for each agent
        agent_probs = []
        agent_actions = []
        for agent_idx in range(self.num_agents):
            actions, probs = zip(*action_distributions['individual'][agent_idx].items())
            agent_actions.append(list(actions))
            agent_probs.append(np.array(probs))

        # Generate on-support joint actions
        joint_actions, joint_probs = zip(*action_distributions['joint'].items())
        joint_probs = np.array(joint_probs)
        joint_probs = joint_probs / joint_probs.sum()  # Normalize

        for _ in range(n_samples):
            # On-support: Sample from observed joint distribution
            joint_idx = np.random.choice(len(joint_actions), p=joint_probs)
            test_sets['on_support'].append(list(joint_actions[joint_idx]))

        # Generate partially off-support actions
        for _ in range(n_samples):
            joint_action = []
            for agent_idx in range(self.num_agents):
                if agent_idx == 0:
                    # First agent: sample from observed distribution
                    action = np.random.choice(agent_actions[agent_idx], p=agent_probs[agent_idx])
                else:
                    # Other agents: sample from low-probability actions
                    probs = np.array(agent_probs[agent_idx])
                    # Invert probabilities to favor unlikely actions
                    inv_probs = 1.0 / (probs + 1e-8)  # Add small epsilon to avoid division by zero
                    inv_probs = inv_probs / inv_probs.sum()
                    action = np.random.choice(agent_actions[agent_idx], p=inv_probs)
                joint_action.append(action)
            test_sets['partially_off'].append(joint_action)

        # Generate fully off-support actions
        for _ in range(n_samples):
            joint_action = []
            for agent_idx in range(self.num_agents):
                # Sample from low-probability actions for all agents
                probs = np.array(agent_probs[agent_idx])
                inv_probs = 1.0 / (probs + 1e-8)
                inv_probs = inv_probs / inv_probs.sum()
                action = np.random.choice(agent_actions[agent_idx], p=inv_probs)
                joint_action.append(action)
            test_sets['fully_off'].append(joint_action)

        # Generate completely random actions
        for _ in range(n_samples):
            joint_action = []
            for agent_idx in range(self.num_agents):
                action = np.random.randint(0, self.action_dim)
                joint_action.append(action)
            test_sets['random'].append(joint_action)

        print(f"Generated {n_samples} samples for each test set")
        return test_sets

    def evaluate_world_model_predictions(self, test_sets: Dict[str, List], n_eval_samples: int = 10) -> Dict:
        """
        Evaluate world model predictions for each test set.

        Args:
            test_sets: Dictionary of test action sets
            n_eval_samples: Number of stochastic samples to use for each prediction
        """
        print("Evaluating world model predictions...")

        results = {}

        # Initialize world model hidden state
        hidden_state = self.world_model._initialize_world_model_hidden_states()
        if isinstance(hidden_state, torch.Tensor):
            hidden_state = hidden_state.to(self.device)

        for set_name, action_list in test_sets.items():
            print(f"Evaluating {set_name} set ({len(action_list)} samples)...")

            set_results = {
                'state_errors': [],
                'reward_errors': [],
                'done_errors': [],
                'predictions': [],
                'true_outcomes': []
            }

            # Sample a few observations to test on (use recent observations from evaluation)
            test_obs = None
            try:
                # Reset environment to get a fresh observation
                obs = self.runner.eval_envs.reset()
                test_obs = obs[0]  # Use first environment's observation
            except:
                # Fallback: use zeros if env reset fails
                print("Warning: Could not get observation from environment, using zeros")
                test_obs = np.zeros(115)  # GRF observation dimension

            # Evaluate each test action
            for i, joint_action in enumerate(action_list):
                if i % 100 == 0:
                    print(f"  Processing sample {i}/{len(action_list)}")

                # Convert to tensor format
                obs_tensor = torch.FloatTensor(test_obs).unsqueeze(0).unsqueeze(0).to(self.device)
                action_tensor = torch.FloatTensor(np.array(joint_action)).unsqueeze(0).unsqueeze(0).to(self.device)

                # Get world model prediction
                with torch.no_grad():
                    pred_next_states, pred_rewards, pred_dones, new_hidden = self.world_model.predict_next_state(
                        obs_tensor.squeeze(1), action_tensor.squeeze(1),
                        hidden=hidden_state, num_samples=n_eval_samples
                    )

                # For stochastic model, average predictions across samples
                if n_eval_samples > 1:
                    pred_next_state = pred_next_states.mean(dim=0).cpu().numpy()
                    pred_reward = pred_rewards.mean(dim=0).cpu().numpy() if pred_rewards is not None else None
                    pred_done = pred_dones.mean(dim=0).cpu().numpy() if pred_dones is not None else None
                else:
                    pred_next_state = pred_next_states.cpu().numpy()
                    pred_reward = pred_rewards.cpu().numpy() if pred_rewards is not None else None
                    pred_done = pred_dones.cpu().numpy() if pred_dones is not None else None

                # Get true outcome by stepping the environment
                env_action = [joint_action for _ in range(self.runner.n_eval_rollout_threads)]
                try:
                    true_obs, true_rewards, true_dones, true_infos = self.runner.eval_envs.step(env_action)

                    # Calculate errors
                    state_error = np.mean(np.abs(pred_next_state - true_obs[0]))
                    reward_error = abs(pred_reward - true_rewards[0].sum()) if pred_reward is not None else 0.0
                    done_error = abs(pred_done - float(true_dones[0].any())) if pred_done is not None else 0.0

                    set_results['state_errors'].append(state_error)
                    set_results['reward_errors'].append(reward_error)
                    set_results['done_errors'].append(done_error)

                    set_results['predictions'].append({
                        'next_state': pred_next_state,
                        'reward': pred_reward,
                        'done': pred_done
                    })

                    set_results['true_outcomes'].append({
                        'next_state': true_obs[0],
                        'reward': true_rewards[0].sum(),
                        'done': float(true_dones[0].any())
                    })

                except Exception as e:
                    print(f"Error evaluating action {joint_action}: {e}")
                    continue

            results[set_name] = set_results

        return results

    def analyze_results(self, results: Dict) -> Dict:
        """Analyze the results and compute summary statistics."""
        print("Analyzing results...")

        analysis = {}

        for set_name, set_results in results.items():
            if not set_results['state_errors']:
                print(f"Warning: No valid results for {set_name}")
                continue

            analysis[set_name] = {
                'n_samples': len(set_results['state_errors']),
                'state_error_mean': np.mean(set_results['state_errors']),
                'state_error_std': np.std(set_results['state_errors']),
                'state_error_median': np.median(set_results['state_errors']),
                'reward_error_mean': np.mean(set_results['reward_errors']) if set_results['reward_errors'] else None,
                'reward_error_std': np.std(set_results['reward_errors']) if set_results['reward_errors'] else None,
                'done_error_mean': np.mean(set_results['done_errors']) if set_results['done_errors'] else None,
                'done_error_std': np.std(set_results['done_errors']) if set_results['done_errors'] else None,
            }

        return analysis

    def create_visualizations(self, results: Dict, analysis: Dict, output_dir: str = "off_support_analysis"):
        """Create visualizations of the results."""
        os.makedirs(output_dir, exist_ok=True)

        # Plot error comparison across test sets
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        set_names = list(results.keys())
        state_errors = [analysis[name]['state_error_mean'] for name in set_names]
        reward_errors = [analysis[name]['reward_error_mean'] for name in set_names if analysis[name]['reward_error_mean'] is not None]
        done_errors = [analysis[name]['done_error_mean'] for name in set_names if analysis[name]['done_error_mean'] is not None]

        # State prediction errors
        axes[0].bar(set_names, state_errors)
        axes[0].set_title('State Prediction Error')
        axes[0].set_ylabel('Mean Absolute Error')
        axes[0].tick_params(axis='x', rotation=45)

        # Reward prediction errors
        if reward_errors:
            axes[1].bar(set_names[:len(reward_errors)], reward_errors)
            axes[1].set_title('Reward Prediction Error')
            axes[1].set_ylabel('Mean Absolute Error')
            axes[1].tick_params(axis='x', rotation=45)

        # Done prediction errors
        if done_errors:
            axes[2].bar(set_names[:len(done_errors)], done_errors)
            axes[2].set_title('Done Prediction Error')
            axes[2].set_ylabel('Mean Absolute Error')
            axes[2].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/error_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

        # Create detailed error distribution plots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        for i, set_name in enumerate(set_names):
            row, col = i // 2, i % 2

            if set_name in results and results[set_name]['state_errors']:
                axes[row, col].hist(results[set_name]['state_errors'], bins=30, alpha=0.7)
                axes[row, col].set_title(f'{set_name.replace("_", " ").title()}\nState Error Distribution')
                axes[row, col].set_xlabel('Absolute Error')
                axes[row, col].set_ylabel('Frequency')

                # Add statistics as text
                mean_err = analysis[set_name]['state_error_mean']
                std_err = analysis[set_name]['state_error_std']
                axes[row, col].text(0.7, 0.9, f'μ={mean_err:.3f}\nσ={std_err:.3f}',
                                  transform=axes[row, col].transAxes,
                                  bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

        plt.tight_layout()
        plt.savefig(f"{output_dir}/error_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Visualizations saved to {output_dir}")

    def run_complete_analysis(self, world_model_path: str, n_policy_episodes: int = 50,
                            n_test_samples: int = 500, output_dir: str = "off_support_analysis"):
        """
        Run the complete off-support analysis pipeline.
        """
        print("="*60)
        print("WORLD MODEL OFF-SUPPORT ANALYSIS")
        print("="*60)

        # Step 1: Collect policy action distributions
        action_distributions = self.collect_policy_action_distributions(n_policy_episodes)

        # Step 2: Generate test action sets
        test_sets = self.generate_test_action_sets(action_distributions, n_test_samples)

        # Step 3: Evaluate world model predictions
        results = self.evaluate_world_model_predictions(test_sets)

        # Step 4: Analyze results
        analysis = self.analyze_results(results)

        # Step 5: Create visualizations
        self.create_visualizations(results, analysis, output_dir)

        # Step 6: Save results
        self.save_results(results, analysis, action_distributions, output_dir)

        # Step 7: Print summary
        self.print_summary(analysis)

        return results, analysis

    def save_results(self, results: Dict, analysis: Dict, action_distributions: Dict, output_dir: str):
        """Save all results to disk."""
        os.makedirs(output_dir, exist_ok=True)

        results_dict = {
            'results': results,
            'analysis': analysis,
            'action_distributions': action_distributions,
            'metadata': {
                'timestamp': str(torch.__version__),
                'world_model_type': 'stochastic_vae',
                'num_agents': self.num_agents,
                'action_dim': self.action_dim
            }
        }

        with open(f"{output_dir}/off_support_results.pkl", 'wb') as f:
            pickle.dump(results_dict, f)

        print(f"Results saved to {output_dir}/off_support_results.pkl")

    def print_summary(self, analysis: Dict):
        """Print a summary of the analysis results."""
        print("\n" + "="*60)
        print("ANALYSIS SUMMARY")
        print("="*60)

        print("World Model Prediction Accuracy by Action Type:")
        print("-" * 50)

        for set_name, stats in analysis.items():
            print(f"\n{set_name.replace('_', ' ').title()}:")
            print(".6f")
            print(".6f")

            if stats['reward_error_mean'] is not None:
                print(".6f")
            if stats['done_error_mean'] is not None:
                print(".6f")

        print("\n" + "="*60)

        # Identify the biggest issues
        if len(analysis) >= 2:
            state_errors = [(name, stats['state_error_mean']) for name, stats in analysis.items()]
            state_errors.sort(key=lambda x: x[1], reverse=True)

            print("BIGGEST ISSUES:")
            for i, (name, error) in enumerate(state_errors):
                print(f"  {i+1}. {name.replace('_', ' ').title()}: {error:.6f} state prediction error")

            # Calculate degradation
            on_support_error = analysis.get('on_support', {}).get('state_error_mean', 0)
            random_error = analysis.get('random', {}).get('state_error_mean', 0)

            if on_support_error > 0:
                degradation = (random_error - on_support_error) / on_support_error * 100
                print(".1f")


def main():
    parser = argparse.ArgumentParser(description="Test world model off-support performance")
    parser.add_argument("--world_model_path", type=str, required=True,
                       help="Path to trained world model checkpoint")
    parser.add_argument("--config_path", type=str, default="",
                       help="Path to configuration file")
    parser.add_argument("--n_policy_episodes", type=int, default=50,
                       help="Number of episodes to collect policy action distributions")
    parser.add_argument("--n_test_samples", type=int, default=500,
                       help="Number of test samples per action set type")
    parser.add_argument("--output_dir", type=str, default="off_support_analysis",
                       help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    args = parser.parse_args()

    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load configuration
    if args.config_path:
        config = get_config(args.config_path)
    else:
        # Create a minimal config for testing
        config = type('Config', (), {})()
        config.num_agents = 2
        config.action_dim = 19  # GRF action space
        config.n_eval_rollout_threads = 1

    # Create tester and run analysis
    tester = OffSupportTester(config, args.world_model_path)
    results, analysis = tester.run_complete_analysis(
        args.world_model_path,
        args.n_policy_episodes,
        args.n_test_samples,
        args.output_dir
    )

    print("Analysis complete! Check the output directory for detailed results.")


if __name__ == "__main__":
    main()
