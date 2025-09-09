#!/usr/bin/env python3
"""
Demonstration script for running off-support analysis on world models.

This script shows how to use the off-support testing tools with example configurations.
"""

import os
import sys
import argparse

def find_world_model_checkpoints(search_dir: str = "results"):
    """Find world model checkpoints in the results directory."""
    checkpoints = []

    if not os.path.exists(search_dir):
        print(f"Directory {search_dir} not found.")
        return checkpoints

    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if 'world_model' in file and (file.endswith('.pt') or file.endswith('.pth')):
                checkpoints.append(os.path.join(root, file))

    return checkpoints

def main():
    parser = argparse.ArgumentParser(description="Demo script for off-support analysis")
    parser.add_argument("--search_dir", type=str, default="results",
                       help="Directory to search for world model checkpoints")
    parser.add_argument("--auto_run", action="store_true",
                       help="Automatically run analysis on found checkpoints")
    parser.add_argument("--quick_only", action="store_true",
                       help="Only run quick test (not comprehensive)")

    args = parser.parse_args()

    print("="*70)
    print("WORLD MODEL OFF-SUPPORT ANALYSIS DEMO")
    print("="*70)

    # Find available checkpoints
    checkpoints = find_world_model_checkpoints(args.search_dir)

    if not checkpoints:
        print(f"\n❌ No world model checkpoints found in {args.search_dir}")
        print("\nSearching in common locations...")

        # Try some common locations
        common_locations = [
            ".",
            "outputs",
            "experiments",
            "logs",
            "../results",
            "~/on-policy/results"
        ]

        for location in common_locations:
            expanded_location = os.path.expanduser(location)
            if os.path.exists(expanded_location):
                checkpoints = find_world_model_checkpoints(expanded_location)
                if checkpoints:
                    print(f"Found checkpoints in: {expanded_location}")
                    break

    if not checkpoints:
        print("\n❌ No world model checkpoints found.")
        print("\nPlease ensure you have trained a world model and specify the correct path.")
        print("Typical locations:")
        print("- results/world_model_final.pt")
        print("- outputs/experiment_name/world_model_step_XXXXXX.pt")
        print("- experiments/world_model_checkpoint.pt")
        print("\nOr run training first:")
        print("bash train_football_with_world_model.sh")
        return

    print(f"\n✅ Found {len(checkpoints)} world model checkpoint(s):")
    for i, ckpt in enumerate(checkpoints):
        print(f"  {i+1}. {ckpt}")

    if not args.auto_run:
        print("\nChoose a checkpoint to analyze:")
        for i, ckpt in enumerate(checkpoints):
            print(f"  {i+1}. {os.path.basename(ckpt)}")

        try:
            choice = int(input("\nEnter checkpoint number (or 0 to exit): ")) - 1
            if choice < 0:
                return
            selected_checkpoint = checkpoints[choice]
        except (ValueError, IndexError):
            print("Invalid choice. Exiting.")
            return
    else:
        # Auto-select the most recent checkpoint
        selected_checkpoint = max(checkpoints, key=os.path.getmtime)
        print(f"\n🤖 Auto-selected most recent checkpoint: {selected_checkpoint}")

    print(f"\n🔍 Analyzing: {selected_checkpoint}")
    print("-" * 50)

    # Run quick test first
    print("\n1. Running QUICK off-support test...")
    quick_cmd = f"python quick_off_support_test.py --world_model_path '{selected_checkpoint}'"
    print(f"Command: {quick_cmd}")

    if args.auto_run:
        print("\nExecuting quick test...")
        exit_code = os.system(quick_cmd)
        if exit_code != 0:
            print("❌ Quick test failed. Check the error messages above.")
            return

    # Run comprehensive test if requested
    if not args.quick_only:
        print("\n2. Running COMPREHENSIVE off-support analysis...")
        output_dir = f"off_support_analysis_{os.path.splitext(os.path.basename(selected_checkpoint))[0]}"
        comp_cmd = f"python test_world_model_off_support.py --world_model_path '{selected_checkpoint}' --n_policy_episodes 50 --n_test_samples 500 --output_dir '{output_dir}'"
        print(f"Command: {comp_cmd}")
        print(f"Output will be saved to: {output_dir}/")

        if args.auto_run:
            print("\nExecuting comprehensive analysis...")
            exit_code = os.system(comp_cmd)
            if exit_code != 0:
                print("❌ Comprehensive analysis failed. Check the error messages above.")
                return

            print(f"\n✅ Analysis complete! Results saved to: {output_dir}")
            print("Check the following files:")
            print("- error_comparison.png: Comparison of prediction errors")
            print("- error_distributions.png: Detailed error distributions")
            print("- off_support_results.pkl: Raw analysis data")

    print("\n" + "="*70)
    print("DEMO COMPLETE")
    print("="*70)
    print("\nNext steps:")
    print("1. Review the analysis results above")
    print("2. Check the generated visualizations")
    print("3. Follow the recommendations in the output")
    print("4. If issues found, consider retraining with improved data diversity")

if __name__ == "__main__":
    main()
