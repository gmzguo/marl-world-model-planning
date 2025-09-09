"""
Monte Carlo Tree Search implementation for world model-based planning.
Specifically designed for multi-agent environments with world model predictions.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class MCTSNode:
    """Node in the MCTS tree."""
    
    def __init__(
        self,
        state: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
        rnn_states_critic: Optional[torch.Tensor] = None,
        parent: Optional['MCTSNode'] = None,
        action_taken: Optional[torch.Tensor] = None,
        prior_prob: float = 1.0,
        visit_count: int = 0,
        c_puct: float = 1.0
    ):
        """
        Initialize MCTS node.
        
        Args:
            state: Current state tensor
            hidden_state: World model hidden state
            rnn_states_critic: Critic RNN states
            parent: Parent node
            action_taken: Action that led to this node
            prior_prob: Prior probability of selecting this node
            visit_count: Number of visits to this node
            c_puct: Exploration constant for UCB
        """
        self.state = state
        self.hidden_state = hidden_state
        self.rnn_states_critic = rnn_states_critic
        self.parent = parent
        self.action_taken = action_taken
        self.prior_prob = prior_prob
        self.visit_count = visit_count
        self.c_puct = c_puct
        
        self.children: Dict[str, MCTSNode] = {}  # Maps action hash to child nodes
        self.value_sum = 0.0  # Sum of values from all visits
        self.reward = 0.0  # Immediate reward for reaching this node
        self.done = False  # Whether this node is terminal
        
    def expand(
        self,
        action_candidates: List[torch.Tensor],
        world_model,
        value_net,
        device: torch.device,
        masks: Optional[torch.Tensor] = None
    ):
        """
        Expand node with all possible joint actions.
        
        Args:
            action_candidates: List of possible actions per agent
            world_model: World model for state prediction
            value_net: Value network for state evaluation
            device: Torch device
            masks: Validity masks
        """
        # Generate all joint action combinations
        joint_actions = self._generate_joint_actions(action_candidates)
        
        for joint_action in joint_actions:
            # Use world model to predict next state and reward
            next_state, reward, done, new_hidden = world_model.predict_next_state(
                self.state.unsqueeze(0),
                joint_action.unsqueeze(0),
                self.hidden_state
            )
            
            # Get value prediction for new state
            value_input = {
                'obs': next_state,
                'rnn_states': self.rnn_states_critic,
                'masks': masks if masks is not None else torch.ones(1, 1, device=device)
            }
            with torch.no_grad():
                _, value_pred = value_net.evaluate_actions(**value_input)
            
            # Create child node
            child = MCTSNode(
                state=next_state.squeeze(0),
                hidden_state=new_hidden,
                rnn_states_critic=self.rnn_states_critic,
                parent=self,
                action_taken=joint_action,
                prior_prob=1.0 / len(joint_actions),  # Uniform prior for now
                c_puct=self.c_puct
            )
            child.reward = reward.item() if reward is not None else 0.0
            child.done = done.item() if done is not None else False
            child.value_sum = value_pred.item()
            
            # Add to children using action hash as key
            action_hash = self._hash_action(joint_action)
            self.children[action_hash] = child
    
    def select_child(self) -> 'MCTSNode':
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
    def _generate_joint_actions(action_candidates: List[torch.Tensor]) -> List[torch.Tensor]:
        """Generate all possible joint action combinations."""
        if len(action_candidates) == 1:
            return [a.squeeze(0) for a in action_candidates[0]]
        
        # Recursive generation of joint actions
        sub_actions = MCTSNode._generate_joint_actions(action_candidates[1:])
        joint_actions = []
        
        for a1 in action_candidates[0]:
            for sub_a in sub_actions:
                joint_actions.append(torch.cat([a1.squeeze(0), sub_a]))
        
        return joint_actions
    
    @staticmethod
    def _hash_action(action: torch.Tensor) -> str:
        """Create hash string for action tensor."""
        return str(action.cpu().numpy().tobytes())


class WorldModelMCTS:
    """Monte Carlo Tree Search for world model-based planning."""
    
    def __init__(
        self,
        world_model,
        value_net,
        num_simulations: int = 50,
        max_depth: int = 10,
        c_puct: float = 1.0,
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ):
        """
        Initialize MCTS.
        
        Args:
            world_model: World model for state prediction
            value_net: Value network for state evaluation
            num_simulations: Number of MCTS simulations to run
            max_depth: Maximum simulation depth
            c_puct: Exploration constant for UCB
            device: Torch device
        """
        self.world_model = world_model
        self.value_net = value_net
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.c_puct = c_puct
        self.device = device
    
    def search(
        self,
        state: torch.Tensor,
        action_candidates: List[torch.Tensor],
        hidden_state: Optional[torch.Tensor] = None,
        rnn_states_critic: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform MCTS search to find best joint action.
        
        Args:
            state: Current state
            action_candidates: List of action candidates per agent
            hidden_state: World model hidden state
            rnn_states_critic: Critic RNN states
            masks: Validity masks
            
        Returns:
            Tuple of (best_action, new_hidden_state)
        """
        # Create root node
        root = MCTSNode(
            state=state,
            hidden_state=hidden_state,
            rnn_states_critic=rnn_states_critic,
            c_puct=self.c_puct
        )
        
        # Expand root with all possible actions
        root.expand(action_candidates, self.world_model, self.value_net, self.device, masks)
        
        # Run simulations
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]
            
            # Selection - traverse tree until we find a leaf node
            depth = 0
            while node.children and depth < self.max_depth:
                node = node.select_child()
                search_path.append(node)
                depth += 1
                
                if node.done:
                    break
            
            # Expansion - if node is not terminal and within depth limit
            if not node.done and depth < self.max_depth:
                node.expand(action_candidates, self.world_model, self.value_net, self.device, masks)
            
            # Simulation/Evaluation - use value network for leaf evaluation
            if node.visit_count > 0:
                value = node.value_sum / node.visit_count
            else:
                value = 0.0
            
            # Backpropagation
            for node in reversed(search_path):
                node.backpropagate(value)
        
        # Get best action and its corresponding hidden state
        best_action = root.get_best_action()
        best_child = root.children[MCTSNode._hash_action(best_action)]
        new_hidden_state = best_child.hidden_state
        
        return best_action, new_hidden_state
