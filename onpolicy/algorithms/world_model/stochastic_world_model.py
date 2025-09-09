"""
Stochastic World Model for Multi-Agent Environments

This module implements a VAE-based stochastic world model that can:
1. Model stochastic environment dynamics 
2. Sample multiple possible outcomes for the same action
3. Capture uncertainty in next state predictions
4. Support multi-agent environments with joint actions

Architecture:
- Uses a VAE framework with encoder/decoder structure
- Combines deterministic GRU with stochastic latent variables
- Separates deterministic and stochastic components for better modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union

from onpolicy.utils.valuenorm import RewardNorm


class StochasticWorldModel(nn.Module):
    """
    VAE-based stochastic world model for multi-agent environments.
    
    Architecture:
    - Deterministic component: GRU processes state/action history
    - Stochastic component: VAE latent variables capture uncertainty
    - Combined prediction: Uses both components to predict next state
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        latent_dim: int = 64,
        stochastic_dim: int = 32,
        num_layers: int = 2,
        max_seq_len: int = 10,
        predict_reward: bool = True,
        predict_done: bool = True,
        dropout: float = 0.1,
        beta: float = 1.0,  # KL divergence weight
        reward_loss_weight: float = 1.0,
        done_loss_weight: float = 0.1,
        use_reward_norm: bool = True,  # Whether to use reward normalization
        reward_norm_beta: float = 0.99999,  # Beta for reward normalization
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super(StochasticWorldModel, self).__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.stochastic_dim = stochastic_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.predict_reward = predict_reward
        self.predict_done = predict_done
        self.beta = beta
        self.reward_loss_weight = reward_loss_weight
        self.done_loss_weight = done_loss_weight
        self.use_reward_norm = use_reward_norm
        self.device = device
        
        # Deterministic state encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        # Action encoder
        joint_action_dim = num_agents * action_dim
        self.action_encoder = nn.Sequential(
            nn.Linear(joint_action_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, latent_dim // 2)
        )
        
        # Deterministic component: GRU
        gru_input_dim = latent_dim + latent_dim // 2
        self.deterministic_gru = nn.GRU(
            input_size=gru_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Stochastic component: VAE encoder (posterior)
        # Takes current state + action + next state to infer latent
        self.posterior_encoder = nn.Sequential(
            nn.Linear(obs_dim + joint_action_dim + obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.posterior_mean = nn.Linear(hidden_dim // 2, stochastic_dim)
        self.posterior_logvar = nn.Linear(hidden_dim // 2, stochastic_dim)
        
        # Stochastic component: VAE prior
        # Takes deterministic state + action to predict prior distribution
        self.prior_encoder = nn.Sequential(
            nn.Linear(hidden_dim + joint_action_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.prior_mean = nn.Linear(hidden_dim // 4, stochastic_dim)
        self.prior_logvar = nn.Linear(hidden_dim // 4, stochastic_dim)
        
        # Decoder: combines deterministic and stochastic components
        decoder_input_dim = hidden_dim + stochastic_dim
        self.state_decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, obs_dim)
        )
        
        # Optional reward predictor (uses only deterministic GRU output, not stochastic z)
        if predict_reward:
            self.reward_predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )
        
        # Optional done predictor  
        if predict_done:
            self.done_predictor = nn.Sequential(
                nn.Linear(decoder_input_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()
            )
        
        # Reward normalization
        if predict_reward and use_reward_norm:
            self.reward_norm = RewardNorm(
                beta=reward_norm_beta,
                device=torch.device(device)
            )
        else:
            self.reward_norm = None
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.GRU):
            for param in module.parameters():
                if len(param.shape) >= 2:
                    torch.nn.init.orthogonal_(param.data)
                else:
                    torch.nn.init.normal_(param.data)
    
    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for VAE."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def encode_posterior(
        self, 
        state: torch.Tensor, 
        action: torch.Tensor, 
        next_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode posterior distribution q(z|s,a,s') for training.
        
        Args:
            state: Current state
            action: Action taken
            next_state: Resulting next state
            
        Returns:
            mean and logvar of posterior distribution
        """
        # Flatten last dimensions for processing
        state_flat = state.reshape(-1, self.obs_dim)
        action_flat = action.reshape(-1, self.num_agents * self.action_dim)
        next_state_flat = next_state.reshape(-1, self.obs_dim)
        
        # Concatenate inputs
        posterior_input = torch.cat([state_flat, action_flat, next_state_flat], dim=-1)
        
        # Encode
        h = self.posterior_encoder(posterior_input)
        mean = self.posterior_mean(h)
        logvar = self.posterior_logvar(h)
        
        # Reshape back to original batch dimensions
        original_shape = state.shape[:-1]  # All dims except last
        mean = mean.reshape(*original_shape, self.stochastic_dim)
        logvar = logvar.reshape(*original_shape, self.stochastic_dim)
        
        return mean, logvar
    
    def encode_prior(
        self, 
        deterministic_state: torch.Tensor, 
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode prior distribution p(z|s,a) for inference.
        
        Args:
            deterministic_state: Hidden state from GRU
            action: Action taken
            
        Returns:
            mean and logvar of prior distribution
        """
        # Flatten for processing
        det_state_flat = deterministic_state.reshape(-1, self.hidden_dim)
        action_flat = action.reshape(-1, self.num_agents * self.action_dim)
        
        # Concatenate inputs
        prior_input = torch.cat([det_state_flat, action_flat], dim=-1)
        
        # Encode
        h = self.prior_encoder(prior_input)
        mean = self.prior_mean(h)
        logvar = self.prior_logvar(h)
        
        # Reshape back
        original_shape = deterministic_state.shape[:-1]
        mean = mean.reshape(*original_shape, self.stochastic_dim)
        logvar = logvar.reshape(*original_shape, self.stochastic_dim)
        
        return mean, logvar
    
    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
        num_samples: int = 1
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the stochastic world model.
        
        Args:
            states: (batch_size, seq_len, obs_dim)
            actions: (batch_size, seq_len, num_agents * action_dim)
            next_states: (batch_size, seq_len, obs_dim) - for training only
            hidden: Initial hidden state for GRU
            num_samples: Number of stochastic samples to generate
            
        Returns:
            Dictionary containing predictions and latent variables
        """
        batch_size, seq_len, _ = states.shape
        
        # Encode states and actions
        state_latents = self.state_encoder(states.reshape(-1, self.obs_dim))
        state_latents = state_latents.reshape(batch_size, seq_len, self.latent_dim)
        
        action_latents = self.action_encoder(actions.reshape(-1, self.num_agents * self.action_dim))
        action_latents = action_latents.reshape(batch_size, seq_len, self.latent_dim // 2)
        
        # Combine for GRU input
        gru_input = torch.cat([state_latents, action_latents], dim=-1)
        
        # Process through deterministic GRU
        gru_output, hidden_state = self.deterministic_gru(gru_input, hidden)
        
        # Handle stochastic component
        if self.training and next_states is not None:
            # Training mode: use posterior distribution
            posterior_mean, posterior_logvar = self.encode_posterior(states, actions, next_states)
            prior_mean, prior_logvar = self.encode_prior(gru_output, actions)
            
            # Sample from posterior
            z = self.reparameterize(posterior_mean, posterior_logvar)
        else:
            # Inference mode: use prior distribution  
            prior_mean, prior_logvar = self.encode_prior(gru_output, actions)
            posterior_mean, posterior_logvar = None, None
            
            # Sample multiple times for uncertainty estimation
            z_samples = []
            for _ in range(num_samples):
                z_sample = self.reparameterize(prior_mean, prior_logvar)
                z_samples.append(z_sample)
            z = torch.stack(z_samples, dim=0)  # (num_samples, batch_size, seq_len, stochastic_dim)
        
        # Decode predictions
        if self.training:
            # Single sample during training
            decoder_input = torch.cat([gru_output, z], dim=-1)
            next_states_pred = self.state_decoder(decoder_input.reshape(-1, self.hidden_dim + self.stochastic_dim))
            next_states_pred = next_states_pred.reshape(batch_size, seq_len, self.obs_dim)
            
            result = {
                'next_states': next_states_pred,
                'hidden': hidden_state,
                'posterior_mean': posterior_mean,
                'posterior_logvar': posterior_logvar,
                'prior_mean': prior_mean,
                'prior_logvar': prior_logvar,
                'z': z
            }
            
            # Optional predictions
            if self.predict_reward:
                # Use deterministic GRU output only for reward prediction (not stochastic z)
                rewards = self.reward_predictor(gru_output.reshape(-1, self.hidden_dim))
                rewards = rewards.reshape(batch_size, seq_len, 1)
                result['rewards'] = rewards

            if self.predict_done:
                dones = self.done_predictor(decoder_input.reshape(-1, self.hidden_dim + self.stochastic_dim))
                dones = dones.reshape(batch_size, seq_len, 1)
                result['dones'] = dones
        else:
            # Multiple samples during inference
            num_samples, batch_size, seq_len, _ = z.shape
            
            # Expand gru_output to match samples
            gru_expanded = gru_output.unsqueeze(0).expand(num_samples, -1, -1, -1)
            
            # Decode all samples
            decoder_input = torch.cat([gru_expanded, z], dim=-1)
            decoder_input_flat = decoder_input.reshape(-1, self.hidden_dim + self.stochastic_dim)
            
            next_states_pred = self.state_decoder(decoder_input_flat)
            next_states_pred = next_states_pred.reshape(num_samples, batch_size, seq_len, self.obs_dim)
            
            result = {
                'next_states': next_states_pred,  # (num_samples, batch_size, seq_len, obs_dim)
                'hidden': hidden_state,
                'prior_mean': prior_mean,
                'prior_logvar': prior_logvar,
                'z': z
            }
            
            # Optional predictions
            if self.predict_reward:
                # Use deterministic GRU output only for reward prediction (not stochastic z)
                # Expand gru_output to match the sample dimension for consistency
                gru_expanded_for_reward = gru_output.unsqueeze(0).expand(num_samples, -1, -1, -1)
                rewards = self.reward_predictor(gru_expanded_for_reward.reshape(-1, self.hidden_dim))
                rewards = rewards.reshape(num_samples, batch_size, seq_len, 1)
                result['rewards'] = rewards

            if self.predict_done:
                dones = self.done_predictor(decoder_input_flat)
                dones = dones.reshape(num_samples, batch_size, seq_len, 1)
                result['dones'] = dones
        
        return result
    
    def predict_next_state(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        num_samples: int = 1
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """
        Predict next state for a single step with multiple samples.
        
        Args:
            state: (batch_size, obs_dim)
            action: (batch_size, num_agents * action_dim)
            hidden: Hidden state
            num_samples: Number of samples to generate
            
        Returns:
            Tuple of (next_states, rewards, dones, new_hidden)
            next_states: (num_samples, batch_size, obs_dim) if num_samples > 1
        """
        # Add sequence dimension
        state = state.unsqueeze(1)
        action = action.unsqueeze(1)
        
        with torch.no_grad():
            predictions = self.forward(state, action, hidden=hidden, num_samples=num_samples)
        
        if num_samples == 1:
            next_states = predictions['next_states'].squeeze(1)  # (batch_size, obs_dim)
        else:
            next_states = predictions['next_states'].squeeze(2)  # (num_samples, batch_size, obs_dim)
        
        new_hidden = predictions['hidden']
        
        reward = predictions.get('rewards', None)
        if reward is not None:
            if num_samples == 1:
                reward = reward.squeeze(1)
            else:
                reward = reward.squeeze(2)
            
            # Denormalize rewards for inference 
            reward = self.denormalize_rewards(reward)
                
        done = predictions.get('dones', None)
        if done is not None:
            if num_samples == 1:
                done = done.squeeze(1)
            else:
                done = done.squeeze(2)
        
        return next_states, reward, done, new_hidden
    
    def denormalize_rewards(self, normalized_rewards: torch.Tensor) -> torch.Tensor:
        """
        Denormalize reward predictions back to original scale.
        
        Args:
            normalized_rewards: Normalized reward predictions
            
        Returns:
            Denormalized rewards in original scale
        """
        if self.reward_norm is not None and self.predict_reward:
            return self.reward_norm.denormalize(normalized_rewards)
        else:
            return normalized_rewards
    
    def sample_multiple_outcomes(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        num_samples: int = 10
    ) -> Dict[str, torch.Tensor]:
        """
        Sample multiple possible outcomes for the same state-action pair.
        Useful for Q-value computation under uncertainty.
        
        Args:
            state: (batch_size, obs_dim) 
            action: (batch_size, num_agents * action_dim)
            hidden: Hidden state
            num_samples: Number of outcome samples
            
        Returns:
            Dictionary with sampled outcomes
        """
        return self.predict_next_state(state, action, hidden, num_samples)
    
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute VAE training losses including reconstruction and KL divergence.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            mask: Sequence mask
            
        Returns:
            Dictionary of losses
        """
        losses = {}
        
        # Reconstruction loss (state prediction)
        pred_states = predictions['next_states']
        target_states = targets['next_states']
        
        # Handle different shapes for training vs inference
        if pred_states.ndim == target_states.ndim + 1:
            # Inference mode: (num_samples, batch_size, seq_len, obs_dim) vs (batch_size, seq_len, obs_dim)
            # Expand target to match prediction shape
            target_states = target_states.unsqueeze(0).expand_as(pred_states)
        
        recon_loss = F.mse_loss(
            pred_states,
            target_states,
            reduction='none'
        )
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(recon_loss)
            recon_loss = (recon_loss * mask_expanded).sum() / mask_expanded.sum()
        else:
            recon_loss = recon_loss.mean()
        
        losses['recon_loss'] = recon_loss
        
        # KL divergence loss
        if 'posterior_mean' in predictions and 'prior_mean' in predictions:
            posterior_mean = predictions['posterior_mean']
            posterior_logvar = predictions['posterior_logvar']
            prior_mean = predictions['prior_mean'] 
            prior_logvar = predictions['prior_logvar']
            
            # KL divergence between posterior and prior
            kl_loss = 0.5 * (
                prior_logvar - posterior_logvar +
                torch.exp(posterior_logvar - prior_logvar) +
                ((posterior_mean - prior_mean) ** 2) * torch.exp(-prior_logvar) - 1
            )
            kl_loss = kl_loss.sum(dim=-1)  # Sum over latent dimensions
            
            if mask is not None:
                kl_loss = (kl_loss * mask).sum() / mask.sum()
            else:
                kl_loss = kl_loss.mean()
                
            losses['kl_loss'] = kl_loss
        
        # Reward prediction loss
        if 'rewards' in predictions and 'rewards' in targets:
            pred_rewards = predictions['rewards']
            target_rewards = targets['rewards']
            
            # Handle different shapes for training vs inference
            if pred_rewards.ndim == target_rewards.ndim + 1:
                # Inference mode: expand target to match prediction shape
                target_rewards = target_rewards.unsqueeze(0).expand_as(pred_rewards)
            
            # Normalize target rewards if reward norm is enabled
            if self.reward_norm is not None:
                # Update reward normalization statistics during training
                if self.training:
                    self.reward_norm.update(target_rewards)
                
                # Normalize targets for loss computation
                target_rewards_normalized = self.reward_norm.normalize(target_rewards)
                
                # Assume predictions are already in normalized space
                reward_loss = F.mse_loss(
                    pred_rewards,
                    target_rewards_normalized,
                    reduction='none'
                )
            else:
                # No normalization - use raw rewards
                reward_loss = F.mse_loss(
                    pred_rewards,
                    target_rewards,
                    reduction='none'
                )
            
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).expand_as(reward_loss)
                reward_loss = (reward_loss * mask_expanded).sum() / mask_expanded.sum()
            else:
                reward_loss = reward_loss.mean()
                
            losses['reward_loss'] = reward_loss
        
        # Done prediction loss
        if 'dones' in predictions and 'dones' in targets:
            pred_dones = predictions['dones']
            target_dones = targets['dones']
            
            # Handle different shapes for training vs inference
            if pred_dones.ndim == target_dones.ndim + 1:
                # Inference mode: expand target to match prediction shape
                target_dones = target_dones.unsqueeze(0).expand_as(pred_dones)
            
            done_loss = F.binary_cross_entropy(
                pred_dones,
                target_dones,
                reduction='none'
            )
            
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).expand_as(done_loss)
                done_loss = (done_loss * mask_expanded).sum() / mask_expanded.sum()
            else:
                done_loss = done_loss.mean()
                
            losses['done_loss'] = done_loss
        
        # Total loss
        total_loss = losses['recon_loss']
        if 'kl_loss' in losses:
            total_loss += self.beta * losses['kl_loss']
        if 'reward_loss' in losses:
            total_loss += self.reward_loss_weight * losses['reward_loss']
        if 'done_loss' in losses:
            total_loss += self.done_loss_weight * losses['done_loss']
        
        losses['total_loss'] = total_loss
        
        return losses


class StochasticWorldModelTrainer:
    """Trainer class for the Stochastic World Model."""
    
    def __init__(
        self,
        model: StochasticWorldModel,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        grad_clip: float = 1.0,
        beta_schedule: str = "constant",  # "constant", "linear", "cyclical"
        beta_max: float = 1.0,
        beta_min: float = 0.0,
        beta_cycles: int = 4
    ):
        self.model = model
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=10, factor=0.5
        )
        self.grad_clip = grad_clip
        
        # Beta scheduling for KL loss
        self.beta_schedule = beta_schedule
        self.beta_max = beta_max
        self.beta_min = beta_min
        self.beta_cycles = beta_cycles
        self.step_count = 0
        
    def get_beta(self) -> float:
        """Get current beta value for KL loss scheduling."""
        if self.beta_schedule == "constant":
            return self.model.beta
        elif self.beta_schedule == "linear":
            # Linear annealing
            progress = min(1.0, self.step_count / 10000)  # Anneal over 10k steps
            return self.beta_min + (self.beta_max - self.beta_min) * progress
        elif self.beta_schedule == "cyclical":
            # Cyclical annealing
            cycle_length = 2000  # Steps per cycle
            cycle_pos = (self.step_count % cycle_length) / cycle_length
            if cycle_pos < 0.5:
                # Increase beta
                return self.beta_min + 2 * cycle_pos * (self.beta_max - self.beta_min)
            else:
                # Decrease beta
                return self.beta_max - 2 * (cycle_pos - 0.5) * (self.beta_max - self.beta_min)
        else:
            return self.model.beta
    
    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
        rewards: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """Perform one training step."""
        
        self.model.train()
        self.optimizer.zero_grad()
        
        # Update beta for KL scheduling
        current_beta = self.get_beta()
        original_beta = self.model.beta
        self.model.beta = current_beta
        
        # Forward pass
        predictions = self.model(states, actions, next_states, hidden=hidden)
        
        # Prepare targets
        targets = {'next_states': next_states}
        if rewards is not None:
            targets['rewards'] = rewards
        if dones is not None:
            targets['dones'] = dones
        
        # Compute losses
        losses = self.model.compute_loss(predictions, targets, mask)
        
        # Backward pass
        losses['total_loss'].backward()
        
        # Gradient clipping
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        
        self.optimizer.step()
        self.step_count += 1
        
        # Restore original beta
        self.model.beta = original_beta
        
        # Convert to float for logging
        loss_dict = {k: v.item() for k, v in losses.items()}
        loss_dict['beta'] = current_beta
        
        return loss_dict
    
    def evaluate_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
        rewards: Optional[torch.Tensor] = None,
        dones: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """Perform one evaluation step."""
        
        self.model.eval()
        
        with torch.no_grad():
            predictions = self.model(states, actions, next_states)
            
            targets = {'next_states': next_states}
            if rewards is not None:
                targets['rewards'] = rewards
            if dones is not None:
                targets['dones'] = dones
            
            losses = self.model.compute_loss(predictions, targets, mask)
        
        loss_dict = {k: v.item() for k, v in losses.items()}
        
        return loss_dict
    
    def save_model(self, filepath: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'step_count': self.step_count
        }, filepath)
    
    def load_model(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.model.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.step_count = checkpoint.get('step_count', 0)
