# MCTS Planner Policy World Model Experiments

## Experiment Configurations

### **Experiment 1: Baseline Configuration** 
*Quick validation with minimal compute*
```bash
# Basic setup to verify the system works
num_env_steps=12500000
world_model_train_epochs=5
mcts_num_simulations=10
mcts_max_depth=2
mcts_k_children=2
world_model_max_buffer_size=5000
eval_interval=400000  # MCTS collection every 200k steps
```

### **Experiment 2: Moderate MCTS Intensity**
*Balanced exploration vs computation*
```bash
# Your current configuration - good middle ground
num_env_steps=12500000
world_model_train_epochs=10
mcts_num_simulations=20
mcts_max_depth=3
mcts_k_children=3
world_model_max_buffer_size=10000
eval_interval=400000
```

### **Experiment 3: High MCTS Intensity** 
*Maximum exploration with more compute*
```bash
# More thorough MCTS search for higher quality data
num_env_steps=12500000
world_model_train_epochs=15
mcts_num_simulations=50
mcts_max_depth=4
mcts_k_children=4
world_model_max_buffer_size=10000
eval_interval=400000
```

### **Experiment 4: Frequent Collection**
*More frequent world model updates*
```bash
# Collect MCTS data more frequently
num_env_steps=12500000
world_model_train_epochs=10
mcts_num_simulations=20
mcts_max_depth=3
mcts_k_children=3
world_model_max_buffer_size=10000
eval_interval=200000  # MCTS collection every 100k steps
```

### **Experiment 5: Deep Training**
*Focus on world model learning quality*
```bash
# More epochs for better world model convergence
num_env_steps=12500000
world_model_train_epochs=25
mcts_num_simulations=20
mcts_max_depth=3
mcts_k_children=3
world_model_max_buffer_size=15000
eval_interval=400000
world_model_batch_size=64  # Larger batches
```

### **Experiment 6: Uncertainty-Guided MCTS**
*Use uncertainty for more robust planning*
```bash
# Enable uncertainty filtering in MCTS
num_env_steps=12500000
world_model_train_epochs=10
mcts_num_simulations=30
mcts_max_depth=3
mcts_k_children=3
mcts_use_uncertainty=true
mcts_uncertainty_threshold=0.3
world_model_max_buffer_size=10000
eval_interval=400000
```

## **Recommended Testing Order**

### **Phase 1: Validation (Run First)**
1. **Experiment 1** - Verify system works end-to-end
2. **Experiment 2** - Your current setup as baseline

### **Phase 2: MCTS Intensity Comparison**
3. **Experiment 3** - High intensity MCTS
4. Compare results: Does more MCTS search improve world model quality?

### **Phase 3: Training Frequency**
5. **Experiment 4** - More frequent collection
6. Compare: More frequent updates vs deeper training?

### **Phase 4: Advanced Features**
7. **Experiment 5** - Deep training
8. **Experiment 6** - Uncertainty-guided MCTS

## **Key Metrics to Track**

### **World Model Quality**
- World model training losses (state, reward, done)
- Training time per epoch
- Buffer utilization

### **Policy Performance**
- Standard evaluation performance (without world model)
- MCTS evaluation performance (with world model)
- Performance gap between standard and MCTS evaluation

### **Computational Efficiency**
- MCTS collection time per episode
- World model training time
- Total training time overhead

## **Expected Outcomes**

### **Hypotheses to Test**
1. **More MCTS simulations** → Better world model data → Better MCTS evaluation
2. **More training epochs** → Better world model convergence → More accurate planning
3. **More frequent collection** → Fresher data → Better alignment with current policy
4. **Uncertainty filtering** → More robust planning → More stable performance

### **Success Criteria**
- MCTS evaluation outperforms standard evaluation consistently
- World model training losses decrease over time
- Performance gap between standard and MCTS evaluation increases with training

## **Ablation Studies**

### **Component Ablations**
A. **No World Model Training** (baseline MAPPO only)
B. **World Model with MAPPO Data** (on-policy world model)
C. **World Model with MCTS Data** (your approach)
D. **Compare B vs C** to show benefit of MCTS data

### **Hyperparameter Sensitivity**
- `world_model_train_epochs`: [5, 10, 15, 25]
- `mcts_num_simulations`: [10, 20, 30, 50]
- `eval_interval`: [200k, 400k, 600k]
- `world_model_max_buffer_size`: [5k, 10k, 15k]

