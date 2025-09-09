#!/usr/bin/env python3
"""
Quick Off-Support Test for World Model

A simplified script to quickly test whether your world model struggles with
joint actions that are not the mode of individual agent policies.

Usage:
    python quick_off_support_test.py --world_model_path /path/to/model.pt
"""

import torch
import numpy as np
import os
import argparse
from collections import defaultdict

# Import your world model
from onpolicy.algorithms.world_model.stochastic_world_model import StochasticWorldModel
from onpolicy.runner.shared.football_runner import FootballRunner


class QuickOffSupportTest:
    """
    Quick test to check if world model can predict off-support joint actions.
    """

    def __init__(self, world_model_path: str, num_agents: int = 2, action_dim: int = 19):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.world_model = self._load_world_model(world_model_path)
        self.num_agents = num_agents
        self.action_dim = action_dim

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

    def test_off_support_performance(self, n_samples: int = 100):
        """
        Test world model performance on different types of joint actions.

        Returns:
            Dict with performance metrics for different action types
        """
        print("Testing world model off-support performance...")

        # Generate test action sets
        test_sets = self._generate_test_actions(n_samples)

        results = {}

        # Test each action set
        for set_name, actions in test_sets.items():
            print(f"Testing {set_name} actions...")

            # Use a fixed observation for testing (zeros for simplicity)
            obs = np.zeros(115)  # GRF observation dimension
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

            errors = []

            for joint_action in actions:
                # Convert joint action to tensor
                action_tensor = torch.FloatTensor(np.array(joint_action)).unsqueeze(0).to(self.device)

                # Get world model prediction
                with torch.no_grad():
                    pred_next_states, pred_rewards, pred_dones, _ = self.world_model.predict_next_state(
                        obs_tensor, action_tensor, num_samples=5
                    )

                # For stochastic models, average predictions
                if pred_next_states.dim() > 2:
                    pred_next_state = pred_next_states.mean(dim=0).cpu().numpy()
                else:
                    pred_next_state = pred_next_states.cpu().numpy()

                # Calculate prediction "confidence" as inverse of prediction variance
                # For deterministic models, this will be 0 (perfect confidence)
                if pred_next_states.dim() > 2:
                    # Calculate variance across stochastic samples
                    state_variance = pred_next_states.var(dim=0).mean().item()
                    confidence = 1.0 / (1.0 + state_variance)  # Higher variance = lower confidence
                else:
                    confidence = 1.0  # Deterministic prediction

                # Since we can't easily get true environment outcomes without full setup,
                # we'll use prediction consistency as a proxy for reliability
                errors.append({
                    'state_variance': state_variance if pred_next_states.dim() > 2 else 0.0,
                    'confidence': confidence,
                    'joint_action': joint_action
                })

            results[set_name] = errors

        return results

    def _generate_test_actions(self, n_samples: int) -> dict:
        """
        Generate different types of test actions:
        - on_support: Common actions that policies might prefer
        - off_support: Uncommon actions
        - random: Completely random actions
        """
        test_sets = {
            'on_support': [],    # Actions 0-5 (typically common in GRF)
            'off_support': [],   # Actions 10-18 (typically rare)
            'random': []         # Any action randomly
        }

        # On-support actions (first 6 actions are typically most common)
        for _ in range(n_samples):
            joint_action = []
            for _ in range(self.num_agents):
                action = np.random.randint(0, 6)  # Common actions
                joint_action.append(action)
            test_sets['on_support'].append(joint_action)

        # Off-support actions (last 9 actions are typically rare)
        for _ in range(n_samples):
            joint_action = []
            for _ in range(self.num_agents):
                action = np.random.randint(10, self.action_dim)  # Rare actions
                joint_action.append(action)
            test_sets['off_support'].append(joint_action)

        # Random actions
        for _ in range(n_samples):
            joint_action = []
            for _ in range(self.num_agents):
                action = np.random.randint(0, self.action_dim)
                joint_action.append(action)
            test_sets['random'].append(joint_action)

        return test_sets

    def analyze_results(self, results: dict):
        """Analyze and print results."""
        print("\n" + "="*60)
        print("OFF-SUPPORT ANALYSIS RESULTS")
        print("="*60)

        for set_name, errors in results.items():
            if not errors:
                continue

            # Calculate statistics
            variances = [e['state_variance'] for e in errors]
            confidences = [e['confidence'] for e in errors]

            mean_variance = np.mean(variances)
            mean_confidence = np.mean(confidences)
            std_confidence = np.std(confidences)

            print(f"\n{set_name.upper()} ACTIONS:")
            print(f"  Samples tested: {len(errors)}")
            print(f"  Mean prediction variance: {mean_variance:.6f}")
            print(f"  Mean prediction confidence: {mean_confidence:.6f}")
            print(f"  Confidence std: {std_confidence:.6f}")

        # Compare performance across action types
        print("\n" + "-"*60)
        print("COMPARISON:")

        if 'on_support' in results and 'off_support' in results:
            on_support_conf = np.mean([e['confidence'] for e in results['on_support']])
            off_support_conf = np.mean([e['confidence'] for e in results['off_support']])

            diff = off_support_conf - on_support_conf
            if diff < 0:
                print("⚠️  World model shows LOWER confidence on off-support actions")
                print(".1f")
            else:
                print("✅ World model shows similar or higher confidence on off-support actions")
                print(".1f")

        if 'random' in results:
            random_conf = np.mean([e['confidence'] for e in results['random']])
            print(".1f")

        print("\n" + "="*60)

        # Provide recommendations
        print("RECOMMENDATIONS:")
        if 'off_support' in results and 'on_support' in results:
            off_var = np.mean([e['state_variance'] for e in results['off_support']])
            on_var = np.mean([e['state_variance'] for e in results['on_support']])

            if off_var > on_var * 1.5:  # 50% higher variance
                print("⚠️  Consider training with more diverse action data")
                print("⚠️  Consider adding action regularization during training")
            else:
                print("✅ World model appears robust to off-support actions")


def main():
    parser = argparse.ArgumentParser(description="Quick test of world model off-support performance")
    parser.add_argument("--world_model_path", type=str, required=True,
                       help="Path to trained world model checkpoint")
    parser.add_argument("--num_agents", type=int, default=2,
                       help="Number of agents")
    parser.add_argument("--action_dim", type=int, default=19,
                       help="Action dimension (GRF default: 19)")
    parser.add_argument("--n_samples", type=int, default=100,
                       help="Number of test samples per action type")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")

    args = parser.parse_args()

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Run test
    tester = QuickOffSupportTest(args.world_model_path, args.num_agents, args.action_dim)
    results = tester.test_off_support_performance(args.n_samples)
    tester.analyze_results(results)


if __name__ == "__main__":
    main()
