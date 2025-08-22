"""
Visualization and Evaluation Tools for World Model

This module provides:
1. Trajectory visualization and comparison
2. Prediction accuracy metrics
3. Rollout quality assessment
4. Performance monitoring tools
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union
import pandas as pd
from collections import defaultdict
import os

from .gru_world_model import GRUWorldModel
from .data_collector import TrajectoryBuffer


class WorldModelEvaluator:
    """
    Comprehensive evaluation tool for world models.
    """
    
    def __init__(
        self,
        model: GRUWorldModel,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        
    def evaluate_single_step_prediction(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
        rewards: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Evaluate single-step prediction accuracy.
        
        Args:
            states: (batch_size, seq_len, obs_dim)
            actions: (batch_size, seq_len, action_dim)
            next_states: (batch_size, seq_len, obs_dim)
            rewards: (batch_size, seq_len, num_agents)
            dones: (batch_size, seq_len, 1)
            
        Returns:
            Dictionary with evaluation metrics
        """
        with torch.no_grad():
            predictions = self.model(states, actions)
        
        metrics = {}
        
        # State prediction metrics
        state_mse = torch.mean((predictions['next_states'] - next_states) ** 2).item()
        state_mae = torch.mean(torch.abs(predictions['next_states'] - next_states)).item()
        
        # Per-dimension state errors
        state_errors_per_dim = torch.mean((predictions['next_states'] - next_states) ** 2, dim=(0, 1)).cpu().numpy()
        
        metrics.update({
            'state_mse': state_mse,
            'state_mae': state_mae,
            'state_rmse': np.sqrt(state_mse),
            'state_errors_per_dim': state_errors_per_dim
        })
        
        # Reward prediction metrics
        if rewards is not None and 'rewards' in predictions:
            reward_mse = torch.mean((predictions['rewards'] - rewards) ** 2).item()
            reward_mae = torch.mean(torch.abs(predictions['rewards'] - rewards)).item()
            
            metrics.update({
                'reward_mse': reward_mse,
                'reward_mae': reward_mae,
                'reward_rmse': np.sqrt(reward_mse)
            })
        
        # Done prediction metrics
        if dones is not None and 'dones' in predictions:
            done_accuracy = torch.mean((predictions['dones'] > 0.5).float() == dones).item()
            done_precision = self._compute_precision(predictions['dones'] > 0.5, dones)
            done_recall = self._compute_recall(predictions['dones'] > 0.5, dones)
            
            metrics.update({
                'done_accuracy': done_accuracy,
                'done_precision': done_precision,
                'done_recall': done_recall
            })
        
        return metrics
    
    def evaluate_multi_step_rollout(
        self,
        initial_states: torch.Tensor,
        actions: torch.Tensor,
        true_trajectories: torch.Tensor,
        rollout_lengths: List[int] = [1, 5, 10, 20, 50]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate multi-step rollout accuracy at different horizons.
        
        Args:
            initial_states: (batch_size, obs_dim)
            actions: (batch_size, max_rollout_length, action_dim)
            true_trajectories: (batch_size, max_rollout_length + 1, obs_dim)
            rollout_lengths: List of rollout lengths to evaluate
            
        Returns:
            Dictionary with metrics for each rollout length
        """
        results = {}
        
        for rollout_length in rollout_lengths:
            if rollout_length >= actions.shape[1]:
                continue
                
            # Perform rollout
            rollout_actions = actions[:, :rollout_length]
            with torch.no_grad():
                rollout_result = self.model.rollout(initial_states, rollout_actions)
            
            # Extract predicted and true trajectories
            pred_states = rollout_result['states'][:, 1:]  # Skip initial state
            true_states = true_trajectories[:, 1:rollout_length+1]
            
            # Compute metrics
            mse_per_step = torch.mean((pred_states - true_states) ** 2, dim=(0, 2)).cpu().numpy()
            cumulative_error = np.cumsum(mse_per_step)
            final_error = mse_per_step[-1]
            
            results[f'rollout_{rollout_length}'] = {
                'final_mse': final_error,
                'final_rmse': np.sqrt(final_error),
                'cumulative_error': cumulative_error.tolist(),
                'mean_mse': np.mean(mse_per_step),
                'error_growth_rate': (final_error - mse_per_step[0]) / rollout_length if rollout_length > 1 else 0.0
            }
        
        return results
    
    def evaluate_state_consistency(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        window_size: int = 5
    ) -> Dict[str, float]:
        """
        Evaluate temporal consistency of state predictions.
        
        Args:
            states: (batch_size, seq_len, obs_dim)
            actions: (batch_size, seq_len, action_dim)
            window_size: Size of temporal window for consistency check
            
        Returns:
            Dictionary with consistency metrics
        """
        consistency_scores = []
        
        with torch.no_grad():
            for start_idx in range(states.shape[1] - window_size):
                # Predict from different starting points
                predictions = []
                for offset in range(window_size):
                    if start_idx + offset >= states.shape[1] - 1:
                        break
                    
                    current_state = states[:, start_idx + offset:start_idx + offset + 1]
                    current_action = actions[:, start_idx + offset:start_idx + offset + 1]
                    
                    pred = self.model(current_state, current_action)
                    predictions.append(pred['next_states'])
                
                if len(predictions) > 1:
                    # Compute variance across predictions for the same target state
                    predictions = torch.cat(predictions, dim=1)
                    variance = torch.var(predictions, dim=1).mean().item()
                    consistency_scores.append(variance)
        
        return {
            'mean_consistency_score': np.mean(consistency_scores),
            'std_consistency_score': np.std(consistency_scores),
            'consistency_scores': consistency_scores
        }
    
    def _compute_precision(self, predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """Compute precision for binary classification."""
        tp = torch.sum((predictions == 1) & (targets == 1)).float()
        fp = torch.sum((predictions == 1) & (targets == 0)).float()
        return (tp / (tp + fp + 1e-8)).item()
    
    def _compute_recall(self, predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """Compute recall for binary classification."""
        tp = torch.sum((predictions == 1) & (targets == 1)).float()
        fn = torch.sum((predictions == 0) & (targets == 1)).float()
        return (tp / (tp + fn + 1e-8)).item()


class WorldModelVisualizer:
    """
    Visualization tools for world model analysis.
    """
    
    def __init__(self, save_dir: str = "./visualizations"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        plt.style.use('seaborn-v0_8')
    
    def plot_training_curves(
        self,
        train_losses: Dict[str, List[float]],
        val_losses: Optional[Dict[str, List[float]]] = None,
        save_name: str = "training_curves.png"
    ):
        """Plot training and validation loss curves."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        loss_types = ['total_loss', 'state_loss', 'reward_loss', 'done_loss']
        colors = ['blue', 'red', 'green', 'orange']
        
        for i, (loss_type, color) in enumerate(zip(loss_types, colors)):
            if loss_type in train_losses:
                epochs = range(1, len(train_losses[loss_type]) + 1)
                axes[i].plot(epochs, train_losses[loss_type], 
                           label=f'Train {loss_type}', color=color, linewidth=2)
                
                if val_losses and loss_type in val_losses:
                    axes[i].plot(epochs, val_losses[loss_type], 
                               label=f'Val {loss_type}', color=color, 
                               linestyle='--', linewidth=2)
                
                axes[i].set_xlabel('Epoch')
                axes[i].set_ylabel('Loss')
                axes[i].set_title(f'{loss_type.replace("_", " ").title()}')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_prediction_errors(
        self,
        errors_per_dim: np.ndarray,
        dim_names: Optional[List[str]] = None,
        save_name: str = "prediction_errors.png"
    ):
        """Plot prediction errors per observation dimension."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Error distribution
        ax1.hist(errors_per_dim, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.set_xlabel('MSE Error')
        ax1.set_ylabel('Number of Dimensions')
        ax1.set_title('Distribution of Prediction Errors per Dimension')
        ax1.grid(True, alpha=0.3)
        
        # Error per dimension
        dims = range(len(errors_per_dim))
        ax2.bar(dims, errors_per_dim, alpha=0.7, color='lightcoral')
        ax2.set_xlabel('Observation Dimension')
        ax2.set_ylabel('MSE Error')
        ax2.set_title('Prediction Error per Observation Dimension')
        ax2.grid(True, alpha=0.3)
        
        if dim_names and len(dim_names) == len(errors_per_dim):
            ax2.set_xticks(dims[::max(1, len(dims)//10)])
            ax2.set_xticklabels([dim_names[i] for i in dims[::max(1, len(dims)//10)]], 
                              rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_rollout_performance(
        self,
        rollout_results: Dict[str, Dict[str, float]],
        save_name: str = "rollout_performance.png"
    ):
        """Plot multi-step rollout performance."""
        rollout_lengths = []
        final_errors = []
        error_growth_rates = []
        
        for key, metrics in rollout_results.items():
            length = int(key.split('_')[1])
            rollout_lengths.append(length)
            final_errors.append(metrics['final_rmse'])
            error_growth_rates.append(metrics['error_growth_rate'])
        
        # Sort by rollout length
        sorted_data = sorted(zip(rollout_lengths, final_errors, error_growth_rates))
        rollout_lengths, final_errors, error_growth_rates = zip(*sorted_data)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Final error vs rollout length
        ax1.plot(rollout_lengths, final_errors, 'o-', linewidth=2, markersize=8, color='red')
        ax1.set_xlabel('Rollout Length')
        ax1.set_ylabel('Final RMSE')
        ax1.set_title('Prediction Error vs Rollout Length')
        ax1.grid(True, alpha=0.3)
        ax1.set_yscale('log')
        
        # Error growth rate
        ax2.plot(rollout_lengths, error_growth_rates, 's-', linewidth=2, markersize=8, color='blue')
        ax2.set_xlabel('Rollout Length')
        ax2.set_ylabel('Error Growth Rate')
        ax2.set_title('Error Accumulation Rate')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_trajectory_comparison(
        self,
        true_trajectory: np.ndarray,
        predicted_trajectory: np.ndarray,
        feature_indices: List[int] = [0, 1, 2],
        feature_names: Optional[List[str]] = None,
        save_name: str = "trajectory_comparison.png"
    ):
        """Compare true and predicted trajectories for selected features."""
        n_features = len(feature_indices)
        fig, axes = plt.subplots(n_features, 1, figsize=(12, 4 * n_features))
        
        if n_features == 1:
            axes = [axes]
        
        time_steps = range(len(true_trajectory))
        
        for i, (ax, feature_idx) in enumerate(zip(axes, feature_indices)):
            ax.plot(time_steps, true_trajectory[:, feature_idx], 
                   label='True', linewidth=2, color='blue')
            ax.plot(time_steps, predicted_trajectory[:, feature_idx], 
                   label='Predicted', linewidth=2, color='red', linestyle='--')
            
            feature_name = feature_names[i] if feature_names else f'Feature {feature_idx}'
            ax.set_title(f'Trajectory Comparison: {feature_name}')
            ax.set_xlabel('Time Step')
            ax.set_ylabel('Value')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_error_heatmap(
        self,
        error_matrix: np.ndarray,
        xlabel: str = "Time Step",
        ylabel: str = "Observation Dimension",
        title: str = "Prediction Error Heatmap",
        save_name: str = "error_heatmap.png"
    ):
        """Plot heatmap of prediction errors across time and dimensions."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        im = ax.imshow(error_matrix, cmap='YlOrRd', aspect='auto')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('MSE Error')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_attention_weights(
        self,
        attention_weights: np.ndarray,
        input_labels: Optional[List[str]] = None,
        save_name: str = "attention_weights.png"
    ):
        """Plot attention weights if the model uses attention."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(attention_weights, cmap='Blues', aspect='auto')
        
        if input_labels:
            ax.set_xticks(range(len(input_labels)))
            ax.set_xticklabels(input_labels, rotation=45, ha='right')
        
        ax.set_xlabel('Input Position')
        ax.set_ylabel('Output Position')
        ax.set_title('Attention Weights')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attention Weight')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, save_name), dpi=300, bbox_inches='tight')
        plt.close()


def generate_evaluation_report(
    evaluator: WorldModelEvaluator,
    visualizer: WorldModelVisualizer,
    test_dataloader,
    save_dir: str = "./evaluation_report"
) -> Dict[str, any]:
    """
    Generate a comprehensive evaluation report.
    
    Args:
        evaluator: WorldModelEvaluator instance
        visualizer: WorldModelVisualizer instance
        test_dataloader: DataLoader with test data
        save_dir: Directory to save the report
        
    Returns:
        Dictionary with all evaluation results
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print("Generating comprehensive evaluation report...")
    
    # Collect evaluation data
    all_metrics = defaultdict(list)
    rollout_data = []
    
    for batch_idx, batch in enumerate(test_dataloader):
        device = next(evaluator.model.parameters()).device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
        
        # Single-step evaluation
        metrics = evaluator.evaluate_single_step_prediction(
            states=batch['states'],
            actions=batch['actions'],
            next_states=batch['next_states'],
            rewards=batch.get('rewards'),
            dones=batch.get('dones')
        )
        
        for key, value in metrics.items():
            if key != 'state_errors_per_dim':
                all_metrics[key].append(value)
        
        # Multi-step evaluation (sample a few batches)
        if batch_idx < 5:
            # Prepare data for rollout evaluation
            initial_states = batch['states'][:, 0]  # First state in sequence
            max_len = min(20, batch['actions'].shape[1])
            actions = batch['actions'][:, :max_len]
            true_trajectories = torch.cat([batch['states'][:, :max_len], 
                                         batch['next_states'][:, max_len-1:max_len]], dim=1)
            
            rollout_metrics = evaluator.evaluate_multi_step_rollout(
                initial_states=initial_states,
                actions=actions,
                true_trajectories=true_trajectories,
                rollout_lengths=[1, 5, 10, 15, 20]
            )
            rollout_data.append(rollout_metrics)
        
        if batch_idx >= 50:  # Limit evaluation to prevent excessive computation
            break
    
    # Aggregate metrics
    final_metrics = {}
    for key, values in all_metrics.items():
        final_metrics[f'{key}_mean'] = np.mean(values)
        final_metrics[f'{key}_std'] = np.std(values)
    
    # Aggregate rollout metrics
    if rollout_data:
        aggregated_rollout = defaultdict(lambda: defaultdict(list))
        for rollout_metrics in rollout_data:
            for rollout_key, metrics in rollout_metrics.items():
                for metric_key, value in metrics.items():
                    if metric_key != 'cumulative_error':
                        aggregated_rollout[rollout_key][metric_key].append(value)
        
        # Average across batches
        final_rollout_metrics = {}
        for rollout_key, metrics in aggregated_rollout.items():
            final_rollout_metrics[rollout_key] = {
                metric_key: np.mean(values) 
                for metric_key, values in metrics.items()
            }
        
        # Generate visualizations
        visualizer.plot_rollout_performance(
            final_rollout_metrics, 
            save_name=os.path.join(save_dir, "rollout_performance.png")
        )
    
    # Save error distribution plot
    if 'state_errors_per_dim' in metrics:
        visualizer.plot_prediction_errors(
            metrics['state_errors_per_dim'],
            save_name=os.path.join(save_dir, "error_distribution.png")
        )
    
    # Create summary report
    report = {
        'single_step_metrics': final_metrics,
        'rollout_metrics': final_rollout_metrics if rollout_data else {},
        'evaluation_summary': {
            'num_batches_evaluated': min(batch_idx + 1, 50),
            'num_rollout_evaluations': len(rollout_data)
        }
    }
    
    # Save report as JSON
    import json
    with open(os.path.join(save_dir, "evaluation_report.json"), 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"Evaluation report saved to {save_dir}")
    print(f"Key metrics:")
    print(f"  - State MSE: {final_metrics.get('state_mse_mean', 0):.6f}")
    print(f"  - State RMSE: {final_metrics.get('state_rmse_mean', 0):.6f}")
    if 'reward_mse_mean' in final_metrics:
        print(f"  - Reward MSE: {final_metrics.get('reward_mse_mean', 0):.6f}")
    
    return report
