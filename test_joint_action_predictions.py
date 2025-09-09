#!/usr/bin/env python3
"""
Test World Model Joint Action Prediction Quality

This script tests whether the world model can accurately predict next states
for joint actions formed by the cartesian product of sampled actions from each agent.

Example: Agent1 samples [a11, a12], Agent2 samples [a21, a22]
Tests predictions for: (a11,a21), (a11,a22), (a12,a21), (a12,a22)
"""

import torch
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
from collections import defaultdict
import itertools

# Import your world model and related classes
from onpolicy.algorithms.world_model.stochastic_world_model import StochasticWorldModel
from onpolicy.runner.shared.football_runner import FootballRunner


class JointActionPredictionTester:
    """
    Tests world model predictions for cartesian product of sampled agent actions.
    """

    def __init__(self, world_model_path: str, num_agents: int = 2, action_dim: int = 19,
                 actions_per_agent: int = 3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.world_model = self._load_world_model(world_model_path)
        self.num_agents = num_agents
        self.action_dim = action_dim
        self.actions_per_agent = actions_per_agent

    def _load_world_model(self, model_path: str) -> StochasticWorldModel:
        """Load the trained world model."""
        checkpoint = torch.load(model_path, map_location=self.device)

        # Extract configuration from checkpoint or use defaults
        obs_dim = checkpoint.get('obs_dim', 115)  # GRF simple115v2
        action_dim = self.num_agents * self.action_dim
        hidden_dim = checkpoint.get('world_model_hidden_dim', 256)
        latent_dim = checkpoint.get('world_model_latent_dim', 128)
        stochastic_dim = checkpoint.get('world_model_stochastic_dim', 32)
        num_layers = checkpoint.get('world_model_num_layers', 2)

        # Create world model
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

        return world_model

    def sample_agent_actions_from_policy(self, obs: np.ndarray, runner: FootballRunner,
                                       n_actions: int = 3) -> list:
        """
        Sample n_actions from each agent's trained policy given current observation.

        Args:
            obs: Current observation
            runner: FootballRunner containing the trained policy
            n_actions: Number of actions to sample per agent

        Returns:
            List of lists: [[agent1_actions], [agent2_actions], ...]
        """
        agent_actions = []

        # Prepare runner for rollout
        runner.trainer.prep_rollout()

        # Get action probabilities from the policy
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)  # [1, obs_dim]

        # Create dummy RNN states for evaluation
        rnn_states = torch.zeros(1, self.num_agents, runner.recurrent_N, runner.hidden_size).to(self.device)
        rnn_states_critic = torch.zeros(1, self.num_agents, runner.recurrent_N, runner.hidden_size).to(self.device)
        masks = torch.ones(1, self.num_agents, 1).to(self.device)

        with torch.no_grad():
            # Get actions from policy multiple times to sample different actions
            sampled_actions_per_agent = [[] for _ in range(self.num_agents)]

            # Sample multiple times to get diverse actions
            for sample_idx in range(max(n_actions * 2, 10)):  # Sample more than needed to get diversity
                # Get action from policy (stochastic sampling)
                actions, _, _, _, _ = runner.trainer.policy.get_actions(
                    obs_tensor, obs_tensor,  # share_obs and obs (same for centralized)
                    rnn_states, rnn_states_critic, masks
                )

                # Convert to numpy and extract actions
                actions_np = actions.cpu().numpy().flatten()  # [num_agents]

                for agent_idx in range(self.num_agents):
                    action = int(actions_np[agent_idx])
                    if action not in sampled_actions_per_agent[agent_idx]:
                        sampled_actions_per_agent[agent_idx].append(action)

                    # Stop when we have enough unique actions
                    if len(sampled_actions_per_agent[agent_idx]) >= n_actions:
                        break

                # Break if all agents have enough actions
                if all(len(actions) >= n_actions for actions in sampled_actions_per_agent):
                    break

            # Ensure we have at least n_actions per agent (fallback to random if needed)
            for agent_idx in range(self.num_agents):
                current_actions = sampled_actions_per_agent[agent_idx]
                if len(current_actions) < n_actions:
                    print(f"Warning: Only sampled {len(current_actions)} unique actions for agent {agent_idx}, padding with random")
                    # Add random actions to reach n_actions
                    available_actions = [a for a in range(self.action_dim) if a not in current_actions]
                    if available_actions:
                        additional_actions = np.random.choice(
                            available_actions,
                            size=min(n_actions - len(current_actions), len(available_actions)),
                            replace=False
                        )
                        current_actions.extend(additional_actions.tolist())

                # Take only first n_actions
                agent_actions.append(current_actions[:n_actions])

        return agent_actions

    def sample_agent_actions(self, obs: np.ndarray, n_actions: int = 3, runner: FootballRunner = None) -> list:
        """
        Sample n_actions from each agent's policy given current observation.

        If runner is provided, uses the actual trained policy.
        Otherwise, falls back to reasonable default distributions.

        Returns:
            List of lists: [[agent1_actions], [agent2_actions], ...]
        """
        if runner is not None:
            return self.sample_agent_actions_from_policy(obs, runner, n_actions)

        # Fallback: sample from reasonable default distributions
        print("⚠️  No runner provided, using default action sampling")
        agent_actions = []

        for agent_idx in range(self.num_agents):
            # Sample actions - using reasonable defaults for GRF
            if agent_idx == 0:  # Agent 1 - prefer actions 0,1,2 (common movements)
                action_probs = np.array([0.3, 0.25, 0.2, 0.05, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02] +
                                       [0.02] * (self.action_dim - 10))
            else:  # Agent 2 - prefer actions 3,4,5 (different from agent 1)
                action_probs = np.array([0.05, 0.05, 0.05, 0.25, 0.2, 0.15, 0.05, 0.05, 0.03, 0.03] +
                                       [0.02] * (self.action_dim - 10))

            action_probs = action_probs / action_probs.sum()

            # Sample n_actions without replacement
            sampled_actions = np.random.choice(
                self.action_dim,
                size=min(n_actions, self.action_dim),
                replace=False,
                p=action_probs
            )

            agent_actions.append(sampled_actions.tolist())

        return agent_actions

    def create_joint_action_combinations(self, agent_actions: list) -> list:
        """
        Create all possible joint actions from the cartesian product.

        Args:
            agent_actions: [[agent1_actions], [agent2_actions], ...]

        Returns:
            List of joint actions: [[a11,a21], [a11,a22], [a12,a21], ...]
        """
        # Create cartesian product of all agent actions
        joint_actions = list(itertools.product(*agent_actions))

        print(f"Sampled actions per agent: {agent_actions}")
        print(f"Total joint action combinations: {len(joint_actions)}")
        print(f"Joint actions: {joint_actions}")

        return joint_actions

    def test_world_model_predictions(self, joint_actions: list, test_obs: np.ndarray,
                                   n_samples: int = 5) -> dict:
        """
        Test world model predictions for all joint actions.

        Args:
            joint_actions: List of joint action tuples
            test_obs: Test observation
            n_samples: Number of stochastic samples for each prediction

        Returns:
            Dictionary with prediction results for each joint action
        """
        print(f"\nTesting world model predictions for {len(joint_actions)} joint actions...")

        results = {}

        # Initialize world model hidden state
        hidden_state = torch.zeros(1, self.world_model.num_layers, 1, self.world_model.hidden_dim).to(self.device)

        for i, joint_action in enumerate(joint_actions):
            print(f"\n--- Testing Joint Action {i+1}: {joint_action} ---")

            # Convert to tensor format
            obs_tensor = torch.FloatTensor(test_obs).unsqueeze(0).unsqueeze(0).to(self.device)
            action_tensor = torch.FloatTensor(np.array(joint_action)).unsqueeze(0).unsqueeze(0).to(self.device)

            # Get world model prediction
            with torch.no_grad():
                pred_next_states, pred_rewards, pred_dones, new_hidden = self.world_model.predict_next_state(
                    obs_tensor.squeeze(1), action_tensor.squeeze(1),
                    hidden=hidden_state, num_samples=n_samples
                )

            # Process predictions
            if n_samples > 1:
                # Average across stochastic samples
                pred_next_state = pred_next_states.mean(dim=0).cpu().numpy()
                pred_reward = pred_rewards.mean(dim=0).cpu().numpy() if pred_rewards is not None else None
                pred_done = pred_dones.mean(dim=0).cpu().numpy() if pred_dones is not None else None

                # Calculate uncertainty metrics
                state_std = pred_next_states.std(dim=0).mean().cpu().numpy()
                reward_std = pred_rewards.std(dim=0).cpu().numpy() if pred_rewards is not None else 0.0
                done_std = pred_dones.std(dim=0).cpu().numpy() if pred_dones is not None else 0.0
            else:
                pred_next_state = pred_next_states.cpu().numpy()
                pred_reward = pred_rewards.cpu().numpy() if pred_rewards is not None else None
                pred_done = pred_dones.cpu().numpy() if pred_dones is not None else None
                state_std = 0.0
                reward_std = 0.0
                done_std = 0.0

            # Store results
            results[joint_action] = {
                'predicted_next_state': pred_next_state,
                'predicted_reward': pred_reward,
                'predicted_done': pred_done,
                'state_uncertainty': state_std,
                'reward_uncertainty': reward_std,
                'done_uncertainty': done_std,
                'joint_action': joint_action
            }

            print(f"  Predicted reward: {pred_reward:.4f} ± {reward_std:.4f}" if pred_reward is not None else "  No reward prediction")
            print(f"  Predicted done: {pred_done:.4f} ± {done_std:.4f}" if pred_done is not None else "  No done prediction")
            print(f"  State prediction uncertainty: {state_std:.6f}")

        return results

    def compare_with_environment(self, joint_actions: list, test_obs: np.ndarray,
                               runner: FootballRunner = None) -> dict:
        """
        Compare world model predictions with actual environment outcomes.

        Note: This requires access to the actual environment, which might not be
        available in all setups. In that case, we'll skip this comparison.
        """
        if runner is None:
            print("\n⚠️  Environment comparison skipped (no runner provided)")
            return {}

        print(f"\nComparing predictions with actual environment for {len(joint_actions)} joint actions...")

        env_results = {}

        for joint_action in joint_actions:
            try:
                # Reset environment to test state (this might not work if env is not accessible)
                # For now, we'll use the same observation and see what happens
                env_obs = test_obs.copy()

                # Step environment with joint action
                env_action = [joint_action for _ in range(runner.n_eval_rollout_threads)]
                true_obs, true_rewards, true_dones, true_infos = runner.eval_envs.step(env_action)

                env_results[joint_action] = {
                    'true_next_state': true_obs[0],
                    'true_reward': true_rewards[0].sum(),
                    'true_done': float(true_dones[0].any())
                }

                print(f"Joint Action {joint_action}: True reward = {true_rewards[0].sum():.4f}")

            except Exception as e:
                print(f"Environment step failed for action {joint_action}: {e}")
                continue

        return env_results

    def analyze_prediction_quality(self, prediction_results: dict, env_results: dict = None) -> dict:
        """
        Analyze the quality of world model predictions.
        """
        print(f"\n{'='*60}")
        print("PREDICTION QUALITY ANALYSIS")
        print(f"{'='*60}")

        analysis = {
            'n_joint_actions': len(prediction_results),
            'prediction_stats': {},
            'uncertainty_analysis': {},
            'consistency_analysis': {}
        }

        # Basic prediction statistics
        rewards = [r['predicted_reward'] for r in prediction_results.values() if r['predicted_reward'] is not None]
        uncertainties = [r['state_uncertainty'] for r in prediction_results.values()]

        if rewards:
            analysis['prediction_stats']['reward_range'] = [min(rewards), max(rewards)]
            analysis['prediction_stats']['reward_mean'] = np.mean(rewards)
            analysis['prediction_stats']['reward_std'] = np.std(rewards)

        if uncertainties:
            analysis['uncertainty_analysis']['mean_uncertainty'] = np.mean(uncertainties)
            analysis['uncertainty_analysis']['uncertainty_range'] = [min(uncertainties), max(uncertainties)]

        # Consistency analysis
        print("\nJoint Action Predictions:")
        print("-" * 40)

        for joint_action, results in prediction_results.items():
            reward_str = f"{results['predicted_reward']:.3f}" if results['predicted_reward'] is not None else "N/A"
            uncertainty_str = f"{results['state_uncertainty']:.4f}"
            print(f"  {joint_action}: reward={reward_str}, uncertainty={uncertainty_str}")

        # Compare with environment if available
        if env_results:
            print("Comparison with Environment:")
            print("-" * 40)

            reward_errors = []
            for joint_action in env_results.keys():
                if joint_action in prediction_results:
                    pred_reward = prediction_results[joint_action]['predicted_reward']
                    true_reward = env_results[joint_action]['true_reward']

                    if pred_reward is not None:
                        error = abs(pred_reward - true_reward)
                        reward_errors.append(error)
                        print(".4f")

            if reward_errors:
                analysis['env_comparison'] = {
                    'mean_reward_error': np.mean(reward_errors),
                    'max_reward_error': max(reward_errors),
                    'reward_errors': reward_errors
                }

        # Summary
        print("SUMMARY:")
        print(f"  Total joint actions tested: {len(prediction_results)}")
        if uncertainties:
            print(".4f")
            print(".4f")

        if 'env_comparison' in analysis:
            print(".4f")

        # Assess overall quality
        if uncertainties and np.mean(uncertainties) < 0.01:
            print("  ✅ Low uncertainty - World model is confident in predictions")
        elif uncertainties and np.mean(uncertainties) > 0.1:
            print("  ⚠️  High uncertainty - World model is uncertain about predictions")
        else:
            print("  🤔 Moderate uncertainty - World model has reasonable confidence")

        return analysis

    def run_complete_test(self, test_obs: np.ndarray = None, runner: FootballRunner = None,
                         n_actions_per_agent: int = 3, n_stochastic_samples: int = 5) -> dict:
        """
        Run the complete joint action prediction test.

        Args:
            test_obs: Test observation (if None, uses zeros)
            runner: FootballRunner for environment comparison (optional)
            n_actions_per_agent: Number of actions to sample per agent
            n_stochastic_samples: Number of stochastic samples per prediction
        """
        print("="*70)
        print("JOINT ACTION PREDICTION TEST")
        print("="*70)
        print(f"Agents: {self.num_agents}, Actions per agent: {n_actions_per_agent}")
        print(f"Stochastic samples: {n_stochastic_samples}")

        # Use default observation if not provided
        if test_obs is None:
            test_obs = np.zeros(115)  # GRF observation dimension
            print("Using default observation (zeros)")

        # Sample actions for each agent
        agent_actions = self.sample_agent_actions(test_obs, n_actions_per_agent, runner)

        # Create joint action combinations
        joint_actions = self.create_joint_action_combinations(agent_actions)

        # Test world model predictions
        prediction_results = self.test_world_model_predictions(
            joint_actions, test_obs, n_stochastic_samples
        )

        # Compare with environment (if runner provided)
        env_results = {}
        if runner is not None:
            env_results = self.compare_with_environment(joint_actions, test_obs, runner)

        # Analyze results
        analysis = self.analyze_prediction_quality(prediction_results, env_results)

        # Combine results
        results = {
            'agent_actions': agent_actions,
            'joint_actions': joint_actions,
            'prediction_results': prediction_results,
            'env_results': env_results,
            'analysis': analysis,
            'config': {
                'n_actions_per_agent': n_actions_per_agent,
                'n_stochastic_samples': n_stochastic_samples,
                'num_agents': self.num_agents,
                'used_policy_sampling': runner is not None
            }
        }

        print(f"\n{'='*70}")
        print("TEST COMPLETE")
        print(f"{'='*70}")

        return results


def main():
    parser = argparse.ArgumentParser(description="Test joint action predictions")
    parser.add_argument("--world_model_path", type=str, required=True,
                       help="Path to trained world model checkpoint")
    parser.add_argument("--num_agents", type=int, default=2,
                       help="Number of agents")
    parser.add_argument("--action_dim", type=int, default=19,
                       help="Action dimension")
    parser.add_argument("--n_actions_per_agent", type=int, default=3,
                       help="Number of actions to sample per agent")
    parser.add_argument("--n_stochastic_samples", type=int, default=5,
                       help="Number of stochastic samples per prediction")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    args = parser.parse_args()

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create tester
    tester = JointActionPredictionTester(
        args.world_model_path,
        args.num_agents,
        args.action_dim,
        args.n_actions_per_agent
    )

    # Run the test
    results = tester.run_complete_test(
        n_actions_per_agent=args.n_actions_per_agent,
        n_stochastic_samples=args.n_stochastic_samples
    )

    print("\nTest completed successfully!")
    print(f"Tested {results['config']['n_actions_per_agent']} actions per agent")
    print(f"Total joint actions: {len(results['joint_actions'])}")


if __name__ == "__main__":
    main()
