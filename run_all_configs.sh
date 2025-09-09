#!/bin/bash

# Run All Training Configurations
# This script runs all 3 configurations sequentially to compare results

echo "🧪 WORLD MODEL PARAMETER COMPARISON STUDY"
echo "=========================================="
echo ""
echo "Running 3 different training configurations to test:"
echo "1. 🏃 Small & Fast: horizon=2, standard model (256/128), lr=1e-3"
echo "2. 🐘 Large & Stable: horizon=5, large model (512/256), lr=1e-4"  
echo "3. ⚡ Aggressive: horizon=2, standard model, aggressive lr=5e-3, batch=128"
echo ""
echo "📊 All configs use same timing: 10000 episodes, 50 threads, train_every=100"
echo ""

# Make scripts executable
chmod +x config_small_fast.sh
chmod +x config_large_stable.sh
chmod +x config_aggressive_parallel.sh

# Run configurations sequentially
echo "Starting Configuration 1: Small & Fast..."
./config_small_fast.sh

echo ""
echo "Starting Configuration 2: Large & Stable..."
./config_large_stable.sh

echo ""
echo "Starting Configuration 3: Aggressive & Parallel..."
./config_aggressive_parallel.sh

echo ""
echo "🎉 ALL CONFIGURATIONS COMPLETED!"
echo "=========================================="
echo ""
echo "📊 RESULTS SUMMARY:"
echo "   Config 1 (Small & Fast):    ./results_config1_small_fast/"
echo "   Config 2 (Large & Stable):  ./results_config2_large_stable/"
echo "   Config 3 (Aggressive):      ./results_config3_aggressive/"
echo ""
echo "🔍 WHAT TO COMPARE:"
echo "   - Training curves: training_progress.png"
echo "   - Prediction quality: prediction_analysis.png"
echo "   - GIF visualizations: *.gif files"
echo "   - Final loss values in logs"
echo ""
echo "💡 EXPECTED DIFFERENCES:"
echo "   Config 1: Standard baseline, short-term predictions (horizon=2)"
echo "   Config 2: Better capacity, longer predictions (horizon=5), slower learning"
echo "   Config 3: Fast/noisy learning, may be unstable but quick convergence"
