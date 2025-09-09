"""
Centralized GRU-based World Model for Multi-Agent Environments

This module implements a centralized world model that can:
1. Take variable length sequences (1-10 states) 
2. Process joint action spaces from multiple agents
3. Predict next global states
4. Work with both global observations (GRF) and local observations (SMACv2)
5. Handle discrete actions using learned embeddings (e.g., 19 actions per agent in football)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union


class GRUWorldModel(nn.Module):
    """
    Centralized GRU-based world model for multi-agent environments.
    
    Architecture:
    - State encoder: Projects observations to latent space
    - Action encoder: Projects joint actions to latent space  
    - GRU core: Processes temporal sequences
    - State decoder: Predicts next state
    - Optional: Reward predictor and done predictor
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        num_agents: int,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        num_layers: int = 2,
        max_seq_len: int = 10,
        predict_reward: bool = True,
        predict_done: bool = True,
        dropout: float = 0.1,
        reward_loss_weight: float = 1.0,
        done_loss_weight: float = 0.1,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        # Action embedding parameters for discrete actions
        use_action_embedding: bool = True,
        action_embedding_dim: int = 64
    ):
        super(GRUWorldModel, self).__init__()
        
        # Convert device string to torch.device
        self.device = torch.device(device)
        
        # Move model to specified device
        self.to(self.device)
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.predict_reward = predict_reward
        self.predict_done = predict_done
        self.reward_loss_weight = reward_loss_weight
        self.done_loss_weight = done_loss_weight
        self.use_action_embedding = use_action_embedding
        self.action_embedding_dim = action_embedding_dim
        
        # State encoder: maps observations to latent space
        self.state_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim)
        ).to(self.device)
        
        # Action encoder: maps joint actions to latent space
        if use_action_embedding:
            # For discrete actions, each agent has 'action_dim' possible actions
            # action_dim represents the number of discrete actions each agent can take (e.g., 19 for football)
            # Create one embedding layer per agent, where each embedding maps action_dim discrete actions to embedding vectors
            self.action_embeddings = nn.ModuleList([
                nn.Embedding(action_dim, action_embedding_dim)  # vocab_size=action_dim (e.g., 19), embed_dim=action_embedding_dim
                for _ in range(num_agents)
            ]).to(self.device)
            
            # Combine embeddings with a linear layer
            total_action_embedding_dim = num_agents * action_embedding_dim
            self.action_encoder = nn.Sequential(
                nn.Linear(total_action_embedding_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, latent_dim // 2)
            ).to(self.device)
        else:
            # For continuous actions, use direct linear encoding
            joint_action_dim = num_agents * action_dim
            self.action_encoder = nn.Sequential(
                nn.Linear(joint_action_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, latent_dim // 2)
            ).to(self.device)
            self.action_embeddings = None
        
        # GRU core for temporal modeling
        gru_input_dim = latent_dim + latent_dim // 2  # state + action latents
        self.gru = nn.GRU(
            input_size=gru_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        ).to(self.device)
        
        # State decoder: predicts next state
        self.state_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, obs_dim)
        ).to(self.device)
        
        # Optional reward predictor
        if predict_reward:
            self.reward_predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)  # Single global reward for centralized environments
            ).to(self.device)
        
        # Optional done predictor
        if predict_done:
            self.done_predictor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()
            ).to(self.device)
        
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
    
    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the world model.
        
        Args:
            states: (batch_size, seq_len, obs_dim) - sequence of states
            actions: For discrete actions: (batch_size, seq_len, num_agents) - integer indices 0 to action_dim-1
                    For continuous actions: (batch_size, seq_len, num_agents * action_dim) - float values
                    Where action_dim is the number of possible discrete actions (e.g., 19 for football)
            hidden: (num_layers, batch_size, hidden_dim) - initial hidden state
            
        Returns:
            Dictionary containing:
            - next_states: (batch_size, seq_len, obs_dim) - predicted next states
            - rewards: (batch_size, seq_len, 1) - predicted global rewards (if enabled)
            - dones: (batch_size, seq_len, 1) - predicted done flags (if enabled)
            - hidden: (num_layers, batch_size, hidden_dim) - final hidden state
        """
        batch_size, seq_len, _ = states.shape
        
        # Encode states and actions
        state_latents = self.state_encoder(states.reshape(-1, self.obs_dim))
        state_latents = state_latents.reshape(batch_size, seq_len, self.latent_dim)
        
        # Encode actions using embeddings for discrete actions
        if self.use_action_embedding:
            # actions shape: (batch_size, seq_len, num_agents) for discrete actions
            # Each value is an integer from 0 to action_dim-1 (e.g., 0-18 for 19 possible actions)
            # Reshape to process all timesteps at once
            actions_flat = actions.reshape(batch_size * seq_len, self.num_agents).long()  # Convert to long for embedding
            
            # Get embeddings for each agent
            embedded_actions = []
            for agent_idx in range(self.num_agents):
                # Get actions for this agent: (batch_size * seq_len,)
                agent_actions = actions_flat[:, agent_idx]  # Shape: (batch_size * seq_len,)
                
                # Embed the actions (each action is an integer index 0 to action_dim-1)
                agent_embeddings = self.action_embeddings[agent_idx](agent_actions)  # Shape: (batch_size * seq_len, action_embedding_dim)
                embedded_actions.append(agent_embeddings)
            
            # Concatenate all agent embeddings
            joint_action_embeddings = torch.cat(embedded_actions, dim=-1)  # Shape: (batch_size * seq_len, num_agents * action_embedding_dim)
            
            # Pass through action encoder
            action_latents = self.action_encoder(joint_action_embeddings)
            action_latents = action_latents.reshape(batch_size, seq_len, self.latent_dim // 2)
        else:
            # For continuous actions, use direct encoding
            action_latents = self.action_encoder(actions.reshape(-1, self.num_agents * self.action_dim))
            action_latents = action_latents.reshape(batch_size, seq_len, self.latent_dim // 2)
        
        # Combine state and action latents
        gru_input = torch.cat([state_latents, action_latents], dim=-1)
        
        # Process through GRU
        gru_output, hidden_state = self.gru(gru_input, hidden)
        
        # Decode predictions
        next_states = self.state_decoder(gru_output.reshape(-1, self.hidden_dim))
        next_states = next_states.reshape(batch_size, seq_len, self.obs_dim)
        
        result = {
            'next_states': next_states,
            'hidden': hidden_state
        }
        
        # Optional predictions
        if self.predict_reward:
            rewards = self.reward_predictor(gru_output.reshape(-1, self.hidden_dim))
            rewards = rewards.reshape(batch_size, seq_len, 1)  # Single global reward
            result['rewards'] = rewards
            
        if self.predict_done:
            dones = self.done_predictor(gru_output.reshape(-1, self.hidden_dim))
            dones = dones.reshape(batch_size, seq_len, 1)
            result['dones'] = dones
            
        return result
    
    def predict_next_state(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """
        Predict next state for a single step.
        
        Args:
            state: (batch_size, obs_dim) - current state
            action: For discrete actions: (batch_size, num_agents) - integer indices 0 to action_dim-1
                   For continuous actions: (batch_size, num_agents * action_dim) - float values
                   Where action_dim is the number of possible discrete actions (e.g., 19 for football)
            hidden: (num_layers, batch_size, hidden_dim) - hidden state
            
        Returns:
            Tuple of (next_state, reward, done, new_hidden)
        """
        # Add sequence dimension
        state = state.unsqueeze(1)  # (batch_size, 1, obs_dim)
        action = action.unsqueeze(1)  # (batch_size, 1, num_agents * action_dim)
        
        with torch.no_grad():
            predictions = self.forward(state, action, hidden)
        
        next_state = predictions['next_states'].squeeze(1)
        new_hidden = predictions['hidden']
        
        reward = predictions.get('rewards', None)
        if reward is not None:
            reward = reward.squeeze(1)  # Remove sequence dimension: [batch_size, 1]
            
        done = predictions.get('dones', None)
        if done is not None:
            done = done.squeeze(1)
            
        return next_state, reward, done, new_hidden
    
    def rollout(
        self,
        initial_state: torch.Tensor,
        actions: torch.Tensor,
        hidden: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Perform multi-step rollout using the world model.
        
        Args:
            initial_state: (batch_size, obs_dim) - starting state
            actions: For discrete actions: (batch_size, rollout_length, num_agents) - integer indices 0 to action_dim-1
                    For continuous actions: (batch_size, rollout_length, num_agents * action_dim) - float values
                    Where action_dim is the number of possible discrete actions (e.g., 19 for football)
            hidden: (num_layers, batch_size, hidden_dim) - initial hidden state
            
        Returns:
            Dictionary containing predicted trajectory
        """
        batch_size, rollout_length, _ = actions.shape
        device = initial_state.device
        
        # Initialize containers
        states = [initial_state]
        rewards = [] if self.predict_reward else None
        dones = [] if self.predict_done else None
        
        current_state = initial_state
        current_hidden = hidden
        
        for t in range(rollout_length):
            action = actions[:, t]  # (batch_size, num_agents * action_dim)
            
            next_state, reward, done, new_hidden = self.predict_next_state(
                current_state, action, current_hidden
            )
            
            states.append(next_state)
            if rewards is not None:
                rewards.append(reward)
            if dones is not None:
                dones.append(done)
                
            current_state = next_state
            current_hidden = new_hidden
        
        result = {
            'states': torch.stack(states, dim=1),  # (batch_size, rollout_length + 1, obs_dim)
            'hidden': current_hidden
        }
        
        if rewards is not None:
            result['rewards'] = torch.stack(rewards, dim=1)
        if dones is not None:
            result['dones'] = torch.stack(dones, dim=1)
            
        return result
    
    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training losses.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            mask: (batch_size, seq_len) - mask for variable length sequences
            
        Returns:
            Dictionary of losses
        """
        losses = {}
        
        # State prediction loss (MSE)
        state_loss = F.mse_loss(
            predictions['next_states'], 
            targets['next_states'], 
            reduction='none'
        )
        
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).expand_as(state_loss)
            state_loss = (state_loss * mask_expanded).sum() / mask_expanded.sum()
        else:
            state_loss = state_loss.mean()
        
        losses['state_loss'] = state_loss
        
        # Reward prediction loss
        if 'rewards' in predictions and 'rewards' in targets:
            reward_loss = F.mse_loss(
                predictions['rewards'], 
                targets['rewards'], 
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
            done_loss = F.binary_cross_entropy(
                predictions['dones'], 
                targets['dones'], 
                reduction='none'
            )
            
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).expand_as(done_loss)
                done_loss = (done_loss * mask_expanded).sum() / mask_expanded.sum()
            else:
                done_loss = done_loss.mean()
                
            losses['done_loss'] = done_loss
        
        # Total loss
        total_loss = losses['state_loss']
        if 'reward_loss' in losses:
            total_loss += self.reward_loss_weight * losses['reward_loss']
        if 'done_loss' in losses:
            total_loss += self.done_loss_weight * losses['done_loss']
            
        losses['total_loss'] = total_loss
        
        return losses


class WorldModelTrainer:
    """Trainer class for the GRU World Model."""
    
    def __init__(
        self,
        model: GRUWorldModel,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        grad_clip: float = 1.0,
        reward_loss_weight: Optional[float] = None,
        done_loss_weight: Optional[float] = None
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
        
        # Override model loss weights if provided
        if reward_loss_weight is not None:
            self.model.reward_loss_weight = reward_loss_weight
        if done_loss_weight is not None:
            self.model.done_loss_weight = done_loss_weight
        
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
        """Perform one training step with proper hidden state management."""
        
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass WITH HIDDEN STATES
        # If no hidden state provided, let the model initialize with zeros
        if hidden is not None:
            predictions = self.model(states, actions, hidden=hidden)
        else:
            # For sequence training, we should maintain hidden states across sequences
            # But for mini-batch training, we can start fresh
            predictions = self.model(states, actions)
        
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
        
        # Convert to float for logging
        loss_dict = {k: v.item() for k, v in losses.items()}
        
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
            # Forward pass
            predictions = self.model(states, actions)
            
            # Prepare targets
            targets = {'next_states': next_states}
            if rewards is not None:
                targets['rewards'] = rewards
            if dones is not None:
                targets['dones'] = dones
            
            # Compute losses
            losses = self.model.compute_loss(predictions, targets, mask)
        
        # Convert to float for logging
        loss_dict = {k: v.item() for k, v in losses.items()}
        
        return loss_dict
    
    def save_model(self, filepath: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict()
        }, filepath)
    
    def load_model(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.model.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
