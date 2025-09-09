"""
Policy-guided Monte Carlo Tree Search implementation.
Uses trained policy for action sampling and prior probabilities.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


def _t2n(x):
    """Convert torch tensor to numpy array."""
    return x.detach().cpu().numpy()


class PolicyMCTSNode:
    """Node in the policy-guided MCTS tree."""
    
    def __init__(
        self,
        state: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
        rnn_states_actor: Optional[torch.Tensor] = None,
        rnn_states_critic: Optional[torch.Tensor] = None,
        parent: Optional['PolicyMCTSNode'] = None,
        action_taken: Optional[torch.Tensor] = None,
        prior_prob: float = 1.0,
        visit_count: int = 0,
        c_puct: float = 1.0
    ):
        """
        Initialize MCTS node.
        
        Args:
            state: Current state tensor [num_agents, obs_dim]
            hidden_state: World model hidden state [num_layers, 1, hidden_dim]
            rnn_states_actor: Actor RNN states [num_agents, recurrent_N, hidden_size]
            rnn_states_critic: Critic RNN states [num_agents, recurrent_N, hidden_size]
            parent: Parent node
            action_taken: Action that led to this node [num_agents * action_dim]
            prior_prob: Prior probability from policy
            visit_count: Number of visits to this node
            c_puct: Exploration constant for UCB
        """
        self.state = state
        self.hidden_state = hidden_state
        self.rnn_states_actor = rnn_states_actor
        self.rnn_states_critic = rnn_states_critic
        self.parent = parent
        self.action_taken = action_taken
        self.prior_prob = prior_prob
        self.visit_count = visit_count
        self.c_puct = c_puct
        
        self.children: Dict[str, PolicyMCTSNode] = {}  # Maps action hash to child nodes
        self.value_sum = 0.0  # Sum of values from all visits
        self.reward = 0.0  # Immediate reward for reaching this node
        self.done = False  # Whether this node is terminal
        self.uncertainty = 0.0  # World model uncertainty for this node
        
    def is_fully_expanded(self, action_space_size: int) -> bool:
        """Check if this node has been fully expanded.
        
        Since we expand by taking the k-th best action for each agent,
        we're fully expanded when we've tried all action ranks.
        """
        return len(self.children) >= action_space_size
    
    def expand_one_child(
        self,
        policy,
        world_model,
        device: torch.device,
        masks: Optional[torch.Tensor] = None
    ) -> 'PolicyMCTSNode':
        """
        AlphaGo-style: Expand one child node by selecting the unexplored action with highest prior.
        More efficient approach using action probabilities directly.
        
        Args:
            policy: Policy network for action sampling
            world_model: World model for state prediction
            device: Torch device
            masks: Validity masks
            
        Returns:
            The newly created child node
        """
        with torch.no_grad():
            # Get action probabilities for all agents at once
            action_probs, updated_rnn_states_actor = policy.get_action_probs(
                self.state,           # [num_agents, obs_dim]
                self.rnn_states_actor,  # [num_agents, recurrent_N, hidden_size]
                masks                 # [num_agents, 1]
            )
            # action_probs: [num_agents, action_dim]
            
            # Deterministic expansion based on number of children
            # 1st expansion: highest prob action for each agent
            # 2nd expansion: 2nd highest prob action for each agent  
            # 3rd expansion: 3rd highest prob action for each agent, etc.
            num_children = len(self.children)
            
            # Sort action indices by probability for each agent
            sorted_indices = []
            for agent_idx in range(action_probs.shape[0]):
                # Get sorted action indices (highest probability first)
                agent_sorted = torch.argsort(action_probs[agent_idx], descending=True)
                sorted_indices.append(agent_sorted)
            
            # Use the number of existing children to determine which rank to expand next
            action_rank = num_children  # 0 for first expansion, 1 for second, etc.
            
            # Make sure we don't go beyond available actions
            max_actions = min([len(sorted_idx) for sorted_idx in sorted_indices])
            if action_rank >= max_actions:
                # If we've exhausted all ranks, cycle back (shouldn't happen if is_fully_expanded works correctly)
                action_rank = action_rank % max_actions
            
            # Select the action_rank-th best action for each agent
            action_indices = []
            joint_prob = 1.0
            for agent_idx in range(action_probs.shape[0]):
                action_idx = sorted_indices[agent_idx][action_rank].item()
                action_indices.append(action_idx)
                joint_prob *= action_probs[agent_idx][action_idx].item()
            
            # Create joint action tensor
            joint_action_tensor = torch.tensor(action_indices, dtype=torch.long, device=device)
            best_joint_action = joint_action_tensor.unsqueeze(0).repeat(self.state.shape[0], 1)  # [num_agents, num_agents]
            best_prior = joint_prob
            
            # Get updated critic RNN states
            _, _, _, _, updated_rnn_states_critic = policy.get_actions(
                self.state, self.state, self.rnn_states_actor, self.rnn_states_critic, masks, deterministic=True
            )
            
            # Use world model to predict next state and reward
            # Reshape best_joint_action for world model input [num_agents, action_dim] -> [num_agents, num_agents * action_dim]
            best_joint_action_flat = best_joint_action.flatten().unsqueeze(0).repeat(self.state.shape[0], 1)
            next_state, reward, done, new_hidden = world_model.predict_next_state(
                self.state,                  # [num_agents, obs_dim]
                best_joint_action_flat,      # [num_agents, num_agents * action_dim]
                self.hidden_state
            )
            
            # Create child node with updated RNN states
            child = PolicyMCTSNode(
                state=next_state,
                hidden_state=new_hidden,
                rnn_states_actor=_t2n(updated_rnn_states_actor),    # [num_agents, recurrent_N, hidden_size]
                rnn_states_critic=_t2n(updated_rnn_states_critic),  # [num_agents, recurrent_N, hidden_size]
                parent=self,
                action_taken=_t2n(best_joint_action_flat).squeeze(0),   # [num_agents * action_dim]
                prior_prob=best_prior,
                c_puct=self.c_puct
            )
            child.reward = reward.item() if reward is not None else 0.0
            child.done = done.item() if done is not None else False
            
            # Get value for the new child node
            child_values, _, _, _, _ = policy.get_actions(
                child.state,
                child.state,
                torch.FloatTensor(child.rnn_states_actor).to(device),
                torch.FloatTensor(child.rnn_states_critic).to(device),
                masks,
                deterministic=True
            )
            child.value_sum = child_values.mean().item()  # v_theta(s') for child
            
            # Add to children using action hash as key
            action_hash = self._hash_action(best_joint_action_flat.squeeze(0))
            self.children[action_hash] = child
            
            return child
    
    def batch_expand_top_k(
        self,
        policy,
        world_model,
        device: torch.device,
        k: int = 5,
        masks: Optional[torch.Tensor] = None,
        uncertainty_threshold: float = 0.1,
        fallback_to_policy: bool = True
    ) -> List['PolicyMCTSNode']:
        """
        Expand node by creating multiple children with top-k actions in batch.
        Much more efficient than one-by-one expansion.
        
        Args:
            policy: Policy network for action sampling and evaluation
            world_model: World model for state prediction  
            device: Torch device
            k: Number of top actions to consider per agent
            masks: Validity masks
            
        Returns:
            List of newly created child nodes
        """
        with torch.no_grad():
            # Get action probabilities for all agents at once
            action_probs, updated_rnn_states_actor = policy.get_action_probs(
                self.state,           # [num_agents, obs_dim]
                self.rnn_states_actor,  # [num_agents, recurrent_N, hidden_size]
                masks                 # [num_agents, 1]
            )
            # action_probs: [num_agents, action_dim]
            
            # Get top-k actions per agent
            top_k_actions_per_agent = []
            top_k_probs_per_agent = []
            for agent_idx in range(action_probs.shape[0]):
                top_k_vals, top_k_indices = torch.topk(action_probs[agent_idx], min(k, action_probs.shape[1]))
                top_k_actions_per_agent.append(top_k_indices)
                top_k_probs_per_agent.append(top_k_vals)
            
            # Create diverse joint action combinations (not all k^n combinations)
            joint_actions, joint_probs = self._create_diverse_combinations(
                top_k_actions_per_agent, top_k_probs_per_agent, max_combinations=k
            )
            
            if len(joint_actions) == 0:
                return []
            
            # Filter out already explored actions and apply robustness checks
            unexplored_actions = []
            unexplored_probs = []
            uncertainty_scores = []
            
            for i, joint_action in enumerate(joint_actions):
                action_hash = self._hash_action(joint_action.flatten())
                if action_hash not in self.children:
                    # Calculate uncertainty score for this joint action
                    uncertainty = self._estimate_world_model_uncertainty(
                        joint_action, joint_probs[i], action_probs
                    )
                    
                    # Only expand if uncertainty is below threshold or we're being conservative
                    if uncertainty <= uncertainty_threshold or not fallback_to_policy:
                        unexplored_actions.append(joint_action)
                        unexplored_probs.append(joint_probs[i])
                        uncertainty_scores.append(uncertainty)
                    elif fallback_to_policy and len(unexplored_actions) == 0:
                        # Fallback: at least keep the highest probability action
                        if i == 0:  # First action should be highest probability
                            unexplored_actions.append(joint_action)
                            unexplored_probs.append(joint_probs[i])
                            uncertainty_scores.append(uncertainty)
            
            if len(unexplored_actions) == 0:
                return []
            
            # Batch preparation for world model prediction
            batch_size = len(unexplored_actions)
            
            # Prepare batch states: repeat current state for each action
            batch_states = self.state.unsqueeze(0).repeat(batch_size, 1, 1)  # [batch_size, num_agents, obs_dim]
            
            # Prepare batch actions
            batch_actions = torch.stack(unexplored_actions)  # [batch_size, num_agents, 1]
            # Flatten for world model: [batch_size, num_agents * action_dim]
            batch_actions_flat = batch_actions.squeeze(-1)  # [batch_size, num_agents]
            # Format for world model input
            batch_actions_formatted = batch_actions_flat.unsqueeze(-1).repeat(1, 1, self.state.shape[0])  # [batch_size, num_agents, num_agents]
            batch_actions_formatted = batch_actions_formatted.view(batch_size, -1)  # [batch_size, num_agents * num_agents]
            
            # Prepare batch hidden states
            if self.hidden_state is not None:
                batch_hidden = self.hidden_state.unsqueeze(0).repeat(batch_size, 1, 1, 1)  # [batch_size, num_layers, 1, hidden_dim]
            else:
                batch_hidden = None
            
            # Batch world model prediction - handle different batch formats
            batch_results = []
            for i in range(batch_size):
                # Single prediction per action (can be optimized further if world model supports true batching)
                next_state, reward, done, new_hidden = world_model.predict_next_state(
                    batch_states[i],  # [num_agents, obs_dim]
                    batch_actions_formatted[i],  # [num_agents * num_agents]
                    self.hidden_state
                )
                batch_results.append((next_state, reward, done, new_hidden))
            
            # Get updated critic RNN states (same for all since they start from same state)
            _, _, _, _, updated_rnn_states_critic = policy.get_actions(
                self.state, self.state, self.rnn_states_actor, self.rnn_states_critic, masks, deterministic=True
            )
            
            # Create child nodes
            new_children = []
            for i in range(batch_size):
                next_state, reward, done, new_hidden = batch_results[i]
                
                # Create child node
                child = PolicyMCTSNode(
                    state=next_state,
                    hidden_state=new_hidden,
                    rnn_states_actor=_t2n(updated_rnn_states_actor),
                    rnn_states_critic=_t2n(updated_rnn_states_critic),
                    parent=self,
                    action_taken=_t2n(unexplored_actions[i].flatten()),
                    prior_prob=unexplored_probs[i],
                    c_puct=self.c_puct
                )
                
                # Set immediate reward and done status
                child.reward = reward.item() if reward is not None else 0.0
                child.done = done.item() if done is not None else False
                
                # Store uncertainty score for this child
                child.uncertainty = uncertainty_scores[i] if i < len(uncertainty_scores) else 0.0
                
                # Get value estimate for the child's state with uncertainty adjustment
                if next_state is not None:
                    child_values, _, _, _, _ = policy.get_actions(
                        child.state,
                        child.state,
                        torch.FloatTensor(child.rnn_states_actor).to(device),
                        torch.FloatTensor(child.rnn_states_critic).to(device),
                        masks,
                        deterministic=True
                    )
                    # Apply uncertainty penalty to value estimates
                    raw_value = child_values.mean().item()
                    uncertainty_penalty = child.uncertainty * 0.5  # Tunable parameter
                    child.value_sum = raw_value - uncertainty_penalty
                else:
                    child.value_sum = 0.0
                
                # Add child to this node's children
                action_hash = self._hash_action(unexplored_actions[i].flatten())
                self.children[action_hash] = child
                new_children.append(child)
            
            return new_children
    
    def _create_diverse_combinations(
        self, 
        top_k_actions_per_agent: List[torch.Tensor], 
        top_k_probs_per_agent: List[torch.Tensor], 
        max_combinations: int = 5
    ) -> Tuple[List[torch.Tensor], List[float]]:
        """
        Create diverse joint action combinations without combinatorial explosion.
        
        Strategy:
        1. Best action for all agents
        2. 2nd best for agent 0, best for others
        3. Best for agent 0, 2nd best for agent 1, best for others
        4. 2nd best for both agent 0 and 1, best for others
        5. 3rd best actions, etc.
        
        Args:
            top_k_actions_per_agent: Top-k action indices per agent
            top_k_probs_per_agent: Top-k probabilities per agent
            max_combinations: Maximum number of combinations to return
            
        Returns:
            Tuple of (joint_actions, joint_probabilities)
        """
        num_agents = len(top_k_actions_per_agent)
        k = min(len(actions) for actions in top_k_actions_per_agent)
        
        joint_actions = []
        joint_probs = []
        
        # Generate combinations systematically
        combinations_count = 0
        
        # Start with all agents using their best action
        for primary_agent in range(num_agents + 1):  # +1 for the "all best" case
            if combinations_count >= max_combinations:
                break
                
            for action_rank in range(k):
                if combinations_count >= max_combinations:
                    break
                    
                # Create joint action
                joint_action_indices = []
                joint_prob = 1.0
                
                for agent_idx in range(num_agents):
                    if primary_agent == num_agents:  # All best case
                        rank = 0
                    elif agent_idx == primary_agent:  # This agent uses action_rank
                        rank = action_rank
                    else:  # Other agents use best action
                        rank = 0
                    
                    if rank < len(top_k_actions_per_agent[agent_idx]):
                        action_idx = top_k_actions_per_agent[agent_idx][rank]
                        prob = top_k_probs_per_agent[agent_idx][rank]
                        joint_action_indices.append(action_idx)
                        joint_prob *= prob.item()
                    else:
                        # Fallback to best action if rank exceeds available actions
                        action_idx = top_k_actions_per_agent[agent_idx][0]
                        prob = top_k_probs_per_agent[agent_idx][0]
                        joint_action_indices.append(action_idx)
                        joint_prob *= prob.item()
                
                # Convert to tensor
                joint_action = torch.tensor(joint_action_indices, dtype=torch.long).unsqueeze(-1)  # [num_agents, 1]
                joint_actions.append(joint_action)
                joint_probs.append(joint_prob)
                combinations_count += 1
                
                if primary_agent == num_agents and action_rank == 0:
                    # Only do "all best" once
                    break
        
        return joint_actions, joint_probs
    
    def _estimate_world_model_uncertainty(
        self, 
        joint_action: torch.Tensor, 
        joint_prob: float, 
        action_probs: torch.Tensor
    ) -> float:
        """
        Estimate uncertainty in world model predictions for this joint action.
        Higher uncertainty suggests the world model may be unreliable.
        
        Args:
            joint_action: The joint action tensor [num_agents, 1]
            joint_prob: Joint probability of this action
            action_probs: Individual action probabilities [num_agents, action_dim]
            
        Returns:
            Uncertainty score (0.0 = confident, 1.0 = very uncertain)
        """
        # Method 1: Joint probability penalty
        # Lower probability actions are more likely to be off-support
        prob_uncertainty = 1.0 - joint_prob
        
        # Method 2: Individual action rank penalty
        # Actions that are not top-1 for any agent are riskier
        rank_uncertainty = 0.0
        for agent_idx in range(joint_action.shape[0]):
            action_idx = joint_action[agent_idx].item()
            # Find rank of this action for this agent
            sorted_indices = torch.argsort(action_probs[agent_idx], descending=True)
            rank = (sorted_indices == action_idx).nonzero(as_tuple=True)[0].item()
            # Normalize rank to [0, 1]
            rank_penalty = rank / (action_probs.shape[1] - 1)
            rank_uncertainty += rank_penalty
        rank_uncertainty /= joint_action.shape[0]  # Average across agents
        
        # Method 3: Coordination penalty
        # Joint actions where multiple agents use non-top actions are riskier
        non_top_count = 0
        for agent_idx in range(joint_action.shape[0]):
            action_idx = joint_action[agent_idx].item()
            top_action = torch.argmax(action_probs[agent_idx]).item()
            if action_idx != top_action:
                non_top_count += 1
        coordination_uncertainty = non_top_count / joint_action.shape[0]
        
        # Combine uncertainties (weighted average)
        total_uncertainty = (
            0.4 * prob_uncertainty +
            0.3 * rank_uncertainty + 
            0.3 * coordination_uncertainty
        )
        
        return min(total_uncertainty, 1.0)  # Clamp to [0, 1]
    
    def select_child(self) -> 'PolicyMCTSNode':
        """Select child node using UCB formula."""
        best_score = float('-inf')
        best_child = None
        
        # Total visit count for UCB calculation
        total_visits = sum(child.visit_count for child in self.children.values())
        
        for child in self.children.values():
            # UCB score combines exploitation (Q-value) and exploration (prior * sqrt(N)/n)
            if child.visit_count > 0:
                q_value = child.value_sum / child.visit_count
            else:
                q_value = 0.0
                
            ucb_score = (q_value + 
                        self.c_puct * child.prior_prob * 
                        math.sqrt(total_visits) / (1 + child.visit_count))
            
            if ucb_score > best_score:
                best_score = ucb_score
                best_child = child
        
        return best_child
    
    def backpropagate(self, value: float):
        """
        Backpropagate value through the tree.
        
        Args:
            value: Value to backpropagate
        """
        node = self
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            # Include immediate reward in value for next level
            value = node.reward + value
            node = node.parent
    
    def get_best_action(self) -> torch.Tensor:
        """Get action with highest visit count."""
        best_count = -1
        best_action = None
        
        for action_hash, child in self.children.items():
            if child.visit_count > best_count:
                best_count = child.visit_count
                best_action = child.action_taken
        
        return best_action
    
    @staticmethod
    def _hash_action(action: torch.Tensor) -> str:
        """Create hash string for action tensor."""
        return str(action.cpu().numpy().tobytes())


class PolicyGuidedMCTS:
    """Policy-guided Monte Carlo Tree Search."""
    
    def __init__(
        self,
        policy,
        world_model,
        num_simulations: int = 50,
        max_depth: int = 10,
        num_actions_per_node: int = 5,
        c_puct: float = 1.0,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        # Robustness parameters
        uncertainty_threshold: float = 0.3,
        uncertainty_penalty_weight: float = 0.5,
        fallback_to_policy: bool = True
    ):
        """
        Initialize policy-guided MCTS.
        
        Args:
            policy: Policy network for action sampling
            world_model: World model for state prediction
            num_simulations: Number of MCTS simulations to run
            max_depth: Maximum simulation depth
            num_actions_per_node: Number of actions to sample per node
            c_puct: Exploration constant for UCB
            device: Torch device
        """
        self.policy = policy
        self.world_model = world_model
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.num_actions_per_node = num_actions_per_node
        self.c_puct = c_puct
        self.device = device
        # Robustness parameters
        self.uncertainty_threshold = uncertainty_threshold
        self.uncertainty_penalty_weight = uncertainty_penalty_weight
        self.fallback_to_policy = fallback_to_policy
    
    def search(
        self,
        state: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
        rnn_states_actor: Optional[torch.Tensor] = None,
        rnn_states_critic: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform MCTS search to find best action.
        
        Args:
            state: Current state
            hidden_state: World model hidden state
            rnn_states_actor: Actor RNN states
            rnn_states_critic: Critic RNN states
            masks: Validity masks
            
        Returns:
            Tuple of (best_action, new_hidden_state)
        """
        # Create root node
        root = PolicyMCTSNode(
            state=state,
            hidden_state=hidden_state,
            rnn_states_actor=rnn_states_actor,
            rnn_states_critic=rnn_states_critic,
            c_puct=self.c_puct
        )
        
        # Run simulations (AlphaGo style)
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]
            
            # Selection - use PUCT to traverse tree until we find an expandable node
            depth = 0
            while (node.is_fully_expanded(self.num_actions_per_node) and 
                   node.children and 
                   depth < self.max_depth and 
                   not node.done):
                node = node.select_child()
                search_path.append(node)
                depth += 1
            
            # Batch Expansion - if node is expandable and not terminal
            if (not node.is_fully_expanded(self.num_actions_per_node) and 
                depth < self.max_depth and 
                not node.done):
                # Use batch expansion for efficiency with robustness
                new_children = node.batch_expand_top_k(
                    self.policy,
                    self.world_model,
                    self.device,
                    k=min(3, self.num_actions_per_node),  # Limit batch size
                    masks=masks,
                    uncertainty_threshold=self.uncertainty_threshold,
                    fallback_to_policy=self.fallback_to_policy
                )
                
                # For this simulation, select the child with highest prior
                if new_children:
                    child = max(new_children, key=lambda c: c.prior_prob)
                    search_path.append(child)
                    node = child
            
            # Evaluation - use policy value for the leaf node
            value = node.value_sum  # v_theta(s) from policy
            
            # Backpropagation
            for node in reversed(search_path):
                node.backpropagate(value)
        
        # Get best action and its corresponding hidden state
        best_action = root.get_best_action()
        best_child = root.children[PolicyMCTSNode._hash_action(best_action)]
        new_hidden_state = best_child.hidden_state
        
        return best_action, new_hidden_state
    
