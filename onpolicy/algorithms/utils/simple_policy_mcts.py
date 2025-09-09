"""
Simple Policy-guided MCTS implementation.
Clean and easy to test with optional robustness features.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


def _t2n(x):
    """Convert torch tensor to numpy array."""
    return x.detach().cpu().numpy()


class SimpleMCTSNode:
    """Simple MCTS node for policy-guided search."""
    
    def __init__(
        self,
        state: np.ndarray,
        hidden_state: Optional[np.ndarray] = None,
        rnn_states_actor: Optional[np.ndarray] = None,
        rnn_states_critic: Optional[np.ndarray] = None,
        parent: Optional['SimpleMCTSNode'] = None,
        action_taken: Optional[np.ndarray] = None,
        prior_prob: float = 1.0,
        c_puct: float = 1.0
    ):
        self.state = state
        self.hidden_state = hidden_state
        self.rnn_states_actor = rnn_states_actor
        self.rnn_states_critic = rnn_states_critic
        self.parent = parent
        self.action_taken = action_taken
        self.prior_prob = prior_prob
        self.c_puct = c_puct
        
        self.children: Dict[str, SimpleMCTSNode] = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.reward = 0.0
        self.done = False
        
    def is_fully_expanded(self, max_children: int) -> bool:
        """Check if node has reached max children."""
        return len(self.children) >= max_children
    
    def expand_batch(
        self,
        policy,
        world_model,
        device: torch.device,
        k: int = 3,
        masks: Optional[torch.Tensor] = None,
        use_uncertainty_filter: bool = False,
        uncertainty_threshold: float = 0.5,
        value_normalizer = None,
        obs_normalizer = None
    ) -> List['SimpleMCTSNode']:
        """
        Expand multiple children at once using top-k actions.
        
        Args:
            policy: Policy network
            world_model: World model
            device: Torch device
            k: Number of children to create
            masks: Validity masks
            z: Whether to filter uncertain actions
            uncertainty_threshold: Uncertainty threshold (0-1)
            
        Returns:
            List of new child nodes
        """
        with torch.no_grad():
            # Denormalize state for policy evaluation (policy expects raw observations)
            state_for_policy = self.state.copy()
            if obs_normalizer is not None:
                state_for_policy = obs_normalizer.denormalize_observation(state_for_policy)
            
            state_tensor = torch.FloatTensor(state_for_policy).to(device)
            rnn_actor_tensor = torch.FloatTensor(self.rnn_states_actor).to(device)
            rnn_critic_tensor = torch.FloatTensor(self.rnn_states_critic).to(device)
            
            # Get action probabilities
            action_probs, _ = policy.get_action_probs(state_tensor, rnn_actor_tensor, masks)
            
            # Generate k diverse joint actions
            joint_actions = self._generate_top_k_joint_actions(action_probs, k)
            
            # Filter by uncertainty if enabled
            if use_uncertainty_filter:
                joint_actions = self._filter_by_uncertainty(
                    joint_actions, action_probs, uncertainty_threshold
                )
            
            # Create children for unexplored actions
            new_children = []
            for joint_action in joint_actions:
                action_hash = self._hash_action(joint_action)
                if action_hash not in self.children:
                    child = self._create_child(
                        joint_action, policy, world_model, device, masks, value_normalizer, obs_normalizer
                    )
                    if child is not None:
                        self.children[action_hash] = child
                        new_children.append(child)
                        
                        if len(new_children) >= k:
                            break
            
            return new_children
    
    def _generate_top_k_joint_actions(self, action_probs: torch.Tensor, k: int) -> List[torch.Tensor]:
        """Generate k diverse joint actions from top actions."""
        num_agents = action_probs.shape[0]
        joint_actions = []
        seen_actions = set()
        
        # Strategy 1: Start with all agents using best action
        joint_action = []
        for agent_idx in range(num_agents):
            sorted_actions = torch.argsort(action_probs[agent_idx], descending=True)
            best_action = sorted_actions[0].item()
            joint_action.append(best_action)
        
        joint_action_tensor = torch.tensor(joint_action, dtype=torch.float).unsqueeze(-1)
        joint_actions.append(joint_action_tensor)
        seen_actions.add(tuple(joint_action))
        
        # Strategy 2: Vary one agent at a time
        for agent_to_vary in range(num_agents):
            for rank in range(1, min(k, action_probs.shape[1])):  # Start from rank 1 (2nd best)
                if len(joint_actions) >= k:
                    break
                    
                # Create joint action: vary one agent, others use best
                joint_action = []
                for agent_idx in range(num_agents):
                    sorted_actions = torch.argsort(action_probs[agent_idx], descending=True)
                    
                    if agent_idx == agent_to_vary:
                        # This agent uses rank-th best action
                        if rank < len(sorted_actions):
                            action = sorted_actions[rank].item()
                        else:
                            action = sorted_actions[0].item()
                    else:
                        # Other agents use best action
                        action = sorted_actions[0].item()
                    
                    joint_action.append(action)
                
                # Check for duplicates
                joint_action_tuple = tuple(joint_action)
                if joint_action_tuple not in seen_actions:
                    joint_action_tensor = torch.tensor(joint_action, dtype=torch.float).unsqueeze(-1)
                    joint_actions.append(joint_action_tensor)
                    seen_actions.add(joint_action_tuple)
                    
                if len(joint_actions) >= k:
                    break
        
        return joint_actions[:k]
    
    def _filter_by_uncertainty(
        self, 
        joint_actions: List[torch.Tensor], 
        action_probs: torch.Tensor, 
        threshold: float
    ) -> List[torch.Tensor]:
        """Optional: filter actions by uncertainty."""
        filtered = []
        for joint_action in joint_actions:
            # Simple uncertainty: product of individual probabilities
            uncertainty = 1.0
            for agent_idx, action_idx in enumerate(joint_action.squeeze(-1)):
                prob = action_probs[agent_idx][action_idx].item()
                uncertainty *= prob
            
            # Keep if uncertainty (joint probability) is above threshold
            if uncertainty >= (1.0 - threshold):
                filtered.append(joint_action)
        
        # Always keep at least one action (highest probability)
        if not filtered and joint_actions:
            filtered = [joint_actions[0]]
        
        return filtered
    
    def _create_child(
        self, 
        joint_action: torch.Tensor, 
        policy, 
        world_model, 
        device: torch.device, 
        masks: Optional[torch.Tensor],
        value_normalizer = None,
        obs_normalizer = None
    ) -> Optional['SimpleMCTSNode']:
        """Create a child node for the given action."""
        try:
            # Ensure all tensors are on the correct device and correct dtype
            state_tensor = torch.FloatTensor(self.state).to(device)
            joint_action = joint_action.float().to(device)  # Convert to float
            
            # World model prediction
            # Ensure proper batch dimensions
            if state_tensor.dim() == 1:
                state_tensor = state_tensor.unsqueeze(0)  # Add batch dim
            
            action_flat = joint_action.flatten().unsqueeze(0).repeat(state_tensor.shape[0], 1).float().to(device)
            
            # Fix hidden state dimensions if needed
            hidden_state = self.hidden_state
            if hidden_state is not None and isinstance(hidden_state, torch.Tensor):
                # Expected: (num_layers, batch_size, hidden_dim)
                if hidden_state.dim() == 3 and hidden_state.shape[1] != state_tensor.shape[0]:
                    # Adjust batch dimension in hidden state
                    hidden_state = hidden_state.repeat(1, state_tensor.shape[0], 1)
            
            next_state, reward, done, new_hidden = world_model.predict_next_state(
                state_tensor, action_flat, hidden_state
            )
            
            # Ensure RNN states are on device
            rnn_states_actor_tensor = torch.FloatTensor(self.rnn_states_actor).to(device)
            rnn_states_critic_tensor = torch.FloatTensor(self.rnn_states_critic).to(device)
            
            # Get updated RNN states
            _, _, _, _, rnn_critic_new = policy.get_actions(
                state_tensor, state_tensor, 
                rnn_states_actor_tensor,
                rnn_states_critic_tensor,
                masks, deterministic=True
            )
            
            # Convert next_state to proper format if needed
            if next_state is not None:
                if isinstance(next_state, torch.Tensor):
                    # Remove batch dimension if it was added
                    if next_state.shape[0] == 1 and len(self.state.shape) < 2:
                        next_state = next_state.squeeze(0)
                    next_state_np = _t2n(next_state)
                else:
                    next_state_np = next_state
                    
                # Ensure proper shape matches original state
                if next_state_np.shape != self.state.shape:
                    if next_state_np.ndim > self.state.ndim:
                        next_state_np = next_state_np.squeeze(0)
            else:
                next_state_np = self.state  # Fallback
            
            # Create child
            child = SimpleMCTSNode(
                state=next_state_np,
                hidden_state=new_hidden,
                rnn_states_actor=self.rnn_states_actor,  # Keep parent's for simplicity
                rnn_states_critic=_t2n(rnn_critic_new),
                parent=self,
                action_taken=_t2n(action_flat.squeeze(0)),
                prior_prob=0.1,  # Simplified
                c_puct=self.c_puct
            )
            
            # Set reward and done safely
            # IMPORTANT: Denormalize reward for policy use (world model predicts normalized rewards)
            if reward is not None:
                if isinstance(reward, torch.Tensor):
                    reward_value = reward.mean().item() if reward.numel() > 1 else reward.item()
                else:
                    reward_value = float(reward)
                    
                # Denormalize reward if world model uses reward normalization
                # The reward from world model prediction is normalized, need to denormalize for Q-value calculation
                if obs_normalizer is not None and hasattr(obs_normalizer, 'denormalize_reward'):
                    # Try to denormalize the reward using the normalizer
                    try:
                        reward_array = np.array([[reward_value]])  # Shape: [1, 1] for denormalize_reward
                        denormalized_reward = obs_normalizer.denormalize_reward(reward_array)
                        child.reward = float(denormalized_reward[0, 0])
                    except:
                        # Fallback to original reward if denormalization fails
                        child.reward = reward_value
                else:
                    child.reward = reward_value
            else:
                child.reward = 0.0
                
            if done is not None:
                if isinstance(done, torch.Tensor):
                    child.done = done.any().item() if done.numel() > 1 else done.item()
                else:
                    child.done = bool(done)
            else:
                child.done = False
            
            # Get value estimate for child state
            # Denormalize child state for policy evaluation (policy expects raw observations)
            child_state_for_policy = child.state.copy()
            if obs_normalizer is not None:
                child_state_for_policy = obs_normalizer.denormalize_observation(child_state_for_policy)
            
            child_state_tensor = torch.FloatTensor(child_state_for_policy).to(device)
            child_rnn_actor_tensor = torch.FloatTensor(child.rnn_states_actor).to(device)
            child_rnn_critic_tensor = torch.FloatTensor(child.rnn_states_critic).to(device)
            
            child_values, _, _, _, _ = policy.get_actions(
                child_state_tensor,
                child_state_tensor,
                child_rnn_actor_tensor,
                child_rnn_critic_tensor,
                masks, deterministic=True
            )
            
            # Denormalize values 
            if value_normalizer is not None:
                denormalized_values = value_normalizer.denormalize(child_values)
            else:
                denormalized_values = child_values
            
            child.value_sum = denormalized_values.mean().item()
            
            return child
            
        except Exception as e:
            print(f"Error creating child: {e}")
            return None
    
    def _hash_action(self, action: torch.Tensor) -> str:
        """Create hash for action."""
        return str(action.flatten().tolist())
    
    def select_child(self) -> 'SimpleMCTSNode':
        """Select best child using UCB."""
        best_score = float('-inf')
        best_child = None
        
        total_visits = sum(child.visit_count for child in self.children.values())
        
        for child in self.children.values():
            if child.visit_count > 0:
                q_value = child.value_sum / child.visit_count
                exploration = self.c_puct * child.prior_prob * math.sqrt(total_visits) / (1 + child.visit_count)
                score = q_value + exploration
            else:
                score = float('inf')  # Unvisited nodes have highest priority
            
            if score > best_score:
                best_score = score
                best_child = child
        
        return best_child
    
    def backpropagate(self, value: float):
        """Update statistics."""
        self.visit_count += 1
        self.value_sum += value


class SimplePolicyMCTS:
    """Simple policy-guided MCTS."""
    
    def __init__(
        self,
        policy,
        world_model,
        num_simulations: int = 50,
        max_depth: int = 5,
        k_children: int = 3,
        c_puct: float = 1.0,
        device: torch.device = None,
        # Optional robustness features
        use_uncertainty_filter: bool = False,
        uncertainty_threshold: float = 0.5,
        # Value normalization
        value_normalizer = None,
        # World model normalization
        obs_normalizer = None
    ):
        self.policy = policy
        self.world_model = world_model
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.k_children = k_children
        self.c_puct = c_puct
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_uncertainty_filter = use_uncertainty_filter
        self.uncertainty_threshold = uncertainty_threshold
        self.value_normalizer = value_normalizer
        self.obs_normalizer = obs_normalizer
    
    
    def search(
        self,
        obs: np.ndarray,
        rnn_states_actor: np.ndarray,
        rnn_states_critic: np.ndarray,
        masks: np.ndarray,
        world_model_hidden_states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run MCTS search.
        
        Args:
            obs: Current observations [num_agents, obs_dim]
            rnn_states_actor: Actor RNN states
            rnn_states_critic: Critic RNN states  
            masks: Validity masks
            world_model_hidden_states: World model hidden states
            
        Returns:
            (best_actions, updated_hidden_states)
        """
        masks_tensor = torch.FloatTensor(masks).to(self.device)
        
        # Create root
        root = SimpleMCTSNode(
            state=obs,
            hidden_state=world_model_hidden_states,
            rnn_states_actor=rnn_states_actor,
            rnn_states_critic=rnn_states_critic,
            c_puct=self.c_puct
        )
        
        # Run simulations
        for _ in range(self.num_simulations):
            node = root
            path = [node]
            depth = 0
            
            # Selection
            while (node.is_fully_expanded(self.k_children) and 
                   node.children and 
                   depth < self.max_depth and 
                   not node.done):
                node = node.select_child()
                path.append(node)
                depth += 1
            
            # Expansion
            if (depth < self.max_depth and 
                not node.done and 
                not node.is_fully_expanded(self.k_children)):
                
                new_children = node.expand_batch(
                    self.policy, self.world_model, self.device,
                    k=self.k_children, masks=masks_tensor,
                    use_uncertainty_filter=self.use_uncertainty_filter,
                    uncertainty_threshold=self.uncertainty_threshold,
                    value_normalizer=self.value_normalizer
                )
                
                if new_children:
                    # Select highest prior child for this simulation
                    node = max(new_children, key=lambda c: c.prior_prob)
                    path.append(node)
            
            # Evaluation & Backpropagation
            value = node.value_sum
            for path_node in path:
                path_node.backpropagate(value)
        
        # Select best action
        if not root.children:
            # Fallback to greedy
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).to(self.device)
                actions, _, _, _, _ = self.policy.get_actions(
                    obs_tensor, obs_tensor,
                    torch.FloatTensor(rnn_states_actor).to(self.device),
                    torch.FloatTensor(rnn_states_critic).to(self.device),
                    masks_tensor, deterministic=True
                )
                return _t2n(actions), world_model_hidden_states
        
        # Return most visited child's action
        best_child = max(root.children.values(), key=lambda c: c.visit_count)
        return best_child.action_taken, best_child.hidden_state
