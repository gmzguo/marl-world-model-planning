# MCTS Configuration Experiments for GRF

## Current Baseline
- **Simulations**: 50
- **Max Depth**: 3  
- **Children (k)**: 3
- **C_PUCT**: 1.0
- **Uncertainty**: false

## Recommended Configurations

### 1. **Increased Exploration (High C_PUCT)**
```bash
mcts_num_simulations=50
mcts_max_depth=3
mcts_k_children=3
mcts_c_puct=2.0  # Increased exploration
mcts_use_uncertainty=false
```
**Rationale**: Higher C_PUCT encourages more exploration of uncertain nodes, which could help given your world model's ~0.566 prediction error.

### 2. **Deeper Search (Extended Depth)**
```bash
mcts_num_simulations=75  # Slightly more sims to support depth
mcts_max_depth=5        # Deeper lookahead
mcts_k_children=3
mcts_c_puct=1.5
mcts_use_uncertainty=false
```
**Rationale**: GRF episodes are 200 steps, so depth=3 might be too shallow. Deeper search can find better long-term strategies.

### 3. **Wider Search (More Children)**
```bash
mcts_num_simulations=50
mcts_max_depth=3
mcts_k_children=5       # More action candidates
mcts_c_puct=1.2
mcts_use_uncertainty=false
```
**Rationale**: With 19 actions per agent, k=3 might miss good actions. More children provide better action diversity.

### 4. **Uncertainty-Guided (Enable Uncertainty)**
```bash
mcts_num_simulations=50
mcts_max_depth=3
mcts_k_children=4
mcts_c_puct=1.0
mcts_use_uncertainty=true
mcts_uncertainty_threshold=0.3  # Lower threshold for more guidance
```
**Rationale**: Your world model shows prediction inconsistencies. Uncertainty can help avoid unreliable predictions.

### 5. **High-Intensity Search**
```bash
mcts_num_simulations=100  # Double simulations
mcts_max_depth=4
mcts_k_children=4
mcts_c_puct=1.5
mcts_use_uncertainty=false
```
**Rationale**: More computational budget for better search quality.

### 6. **Balanced Exploration-Exploitation**
```bash
mcts_num_simulations=75
mcts_max_depth=4
mcts_k_children=4
mcts_c_puct=1.4
mcts_use_uncertainty=true
mcts_uncertainty_threshold=0.4
```
**Rationale**: Balanced approach combining moderate increases in all dimensions.

### 7. **Conservative Deep Search**
```bash
mcts_num_simulations=40
mcts_max_depth=6        # Very deep
mcts_k_children=2       # Narrow but deep
mcts_c_puct=0.8         # Less exploration, more exploitation
mcts_use_uncertainty=false
```
**Rationale**: Focus computational budget on depth rather than breadth.

### 8. **Dynamic Uncertainty**
```bash
mcts_num_simulations=60
mcts_max_depth=4
mcts_k_children=3
mcts_c_puct=1.2
mcts_use_uncertainty=true
mcts_uncertainty_threshold=0.5  # Standard threshold
```
**Rationale**: Use uncertainty to dynamically adjust search based on world model confidence.

## Quick Testing Priority

**Start with these 3 configs for fastest insights:**

1. **Config 2** (Deeper): Most likely to show immediate improvement
2. **Config 3** (Wider): Good for action diversity 
3. **Config 4** (Uncertainty): Leverages your world model's uncertainty

## Performance Metrics to Track

- **Episode Rewards**: Primary success metric
- **Episode Length**: Longer episodes often indicate better play
- **Win Rate**: If available in your environment
- **Action Diversity**: Entropy of chosen actions
- **Search Efficiency**: Reward per simulation

## Expected Trade-offs

- **More Simulations**: Better quality but slower inference
- **More Depth**: Better long-term planning but exponential cost
- **More Children**: Better action coverage but more world model calls
- **Higher C_PUCT**: More exploration but potentially suboptimal short-term
- **Uncertainty**: More robust but requires calibrated uncertainty estimates
