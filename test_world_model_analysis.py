#!/usr/bin/env python3
"""
Quick test script for world model analysis
"""

import os
import sys

# Add project root to path
sys.path.append('.')

from analyze_world_model_predictions import WorldModelPredictionAnalyzer

def main():
    # Test with the provided model directory
    model_dir = "/home/minzheguo/on-policy/onpolicy/scripts/results/Football/academy_run_pass_and_shoot_with_keeper/rmappo/EXP1_Baseline_epochs5_sims10_depth2/wandb/latest-run/files"
    
    print("🧪 Testing World Model Analysis")
    print(f"Model directory: {model_dir}")
    
    # Check if files exist
    required_files = ["world_model.pt", "actor.pt"]
    for file in required_files:
        file_path = os.path.join(model_dir, file)
        if os.path.exists(file_path):
            print(f"✅ Found: {file}")
        else:
            print(f"❌ Missing: {file}")
            return
    
    try:
        # Create analyzer
        analyzer = WorldModelPredictionAnalyzer(
            model_dir=model_dir,
            num_agents=2,
            action_dim=19
        )
        
        print("✅ Analyzer created successfully!")
        
        # Test with minimal analysis (1 episode, 3 actions)
        print("\n🧪 Running minimal test analysis...")
        results = analyzer.analyze_top_k_predictions(
            n_episodes=1,
            k=3,
            create_videos=False  # Skip videos for quick test
        )
        
        # Print basic results
        analyzer.print_summary(results)
        
        print("\n✅ Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
