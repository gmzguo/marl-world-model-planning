#!/usr/bin/env python3
"""
Script to extract the first N frames from GIFs as individual images.
Useful for analyzing world model predictions step by step.
"""

import os
import sys
from PIL import Image
import argparse

def extract_frames_from_gif(gif_path, num_frames=5, output_prefix=None):
    """
    Extract the first N frames from a GIF as individual images.
    
    Args:
        gif_path: Path to the input GIF
        num_frames: Number of frames to extract (default: 5)
        output_prefix: Prefix for output files (default: derived from gif_path)
    """
    
    if not os.path.exists(gif_path):
        print(f"❌ Error: GIF not found: {gif_path}")
        return False
    
    # Create output prefix if not provided
    if output_prefix is None:
        base_name = os.path.splitext(os.path.basename(gif_path))[0]
        output_prefix = f"{base_name}_frame"
    
    try:
        # Open the GIF
        gif = Image.open(gif_path)
        
        print(f"🎬 Extracting first {num_frames} frames from: {gif_path}")
        
        extracted_count = 0
        frame_index = 0
        
        # Extract frames
        try:
            while extracted_count < num_frames:
                # Save current frame
                output_path = f"{output_prefix}_{frame_index:02d}.png"
                
                # Convert to RGB if necessary (GIFs might be in palette mode)
                frame = gif.convert('RGB')
                frame.save(output_path)
                
                print(f"   💾 Saved frame {frame_index}: {output_path}")
                
                extracted_count += 1
                frame_index += 1
                
                # Move to next frame
                gif.seek(gif.tell() + 1)
                
        except EOFError:
            print(f"   ⚠️  Reached end of GIF after {extracted_count} frames")
        
        print(f"✅ Extracted {extracted_count} frames successfully")
        return True
        
    except Exception as e:
        print(f"❌ Error extracting frames: {e}")
        return False

def create_comparison_grid(actual_prefix, predicted_prefix, num_frames=5, output_path="frames_comparison.png"):
    """
    Create a comparison grid showing actual vs predicted frames side by side.
    
    Args:
        actual_prefix: Prefix for actual frame files
        predicted_prefix: Prefix for predicted frame files  
        num_frames: Number of frames to include
        output_path: Output path for the comparison grid
    """
    
    frames_actual = []
    frames_predicted = []
    
    # Load frames
    for i in range(num_frames):
        actual_path = f"{actual_prefix}_{i:02d}.png"
        predicted_path = f"{predicted_prefix}_{i:02d}.png"
        
        if os.path.exists(actual_path) and os.path.exists(predicted_path):
            frames_actual.append(Image.open(actual_path))
            frames_predicted.append(Image.open(predicted_path))
        else:
            print(f"⚠️  Missing frame {i}: {actual_path} or {predicted_path}")
            break
    
    if not frames_actual:
        print("❌ No frames to combine")
        return False
    
    # Get dimensions
    frame_width, frame_height = frames_actual[0].size
    
    # Calculate grid dimensions
    cols = len(frames_actual)
    rows = 2  # actual and predicted
    margin = 20
    label_height = 40
    
    grid_width = cols * frame_width + (cols + 1) * margin
    grid_height = rows * frame_height + (rows + 1) * margin + 2 * label_height
    
    # Create grid image
    grid = Image.new('RGB', (grid_width, grid_height), color='white')
    
    # Add frames to grid
    for col, (actual_frame, predicted_frame) in enumerate(zip(frames_actual, frames_predicted)):
        # Calculate positions
        x = margin + col * (frame_width + margin)
        
        # Predicted frame (top row)
        y_predicted = margin + label_height
        grid.paste(predicted_frame, (x, y_predicted))
        
        # Actual frame (bottom row)  
        y_actual = margin + label_height + frame_height + margin + label_height
        grid.paste(actual_frame, (x, y_actual))
    
    # Add labels using PIL's basic drawing
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(grid)
    
    # Try to load a font
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    # Draw row labels
    draw.text((10, label_height // 2), "🤖 World Model Prediction", fill='blue', font=font)
    draw.text((10, margin + label_height + frame_height + margin + label_height // 2), 
              "🎯 Actual Environment", fill='green', font=font)
    
    # Draw column labels (frame numbers)
    for col in range(len(frames_actual)):
        x = margin + col * (frame_width + margin) + frame_width // 2
        draw.text((x - 30, 5), f"Step {col}", fill='black', font=font)
    
    # Save grid
    grid.save(output_path)
    print(f"✅ Comparison grid saved to: {output_path}")
    print(f"📏 Grid dimensions: {grid_width}x{grid_height}")
    return True

def main():
    parser = argparse.ArgumentParser(description='Extract frames from GIFs for analysis')
    parser.add_argument('--actual', default='random_world_model_episode_0_actual.gif',
                      help='Path to actual environment GIF')
    parser.add_argument('--predicted', default='random_world_model_episode_0_predicted.gif',
                      help='Path to predicted environment GIF')
    parser.add_argument('--frames', type=int, default=5,
                      help='Number of frames to extract (default: 5)')
    parser.add_argument('--grid', action='store_true',
                      help='Create comparison grid in addition to individual frames')
    
    args = parser.parse_args()
    
    print(f"🎬 Extracting {args.frames} frames for horizon analysis...")
    
    # Extract frames from actual GIF
    actual_success = extract_frames_from_gif(args.actual, args.frames, "actual_frame")
    
    # Extract frames from predicted GIF  
    predicted_success = extract_frames_from_gif(args.predicted, args.frames, "predicted_frame")
    
    # Create comparison grid if requested and both extractions succeeded
    if args.grid and actual_success and predicted_success:
        print(f"\n🎨 Creating comparison grid...")
        create_comparison_grid("actual_frame", "predicted_frame", args.frames, 
                             f"horizon_{args.frames}_comparison_grid.png")
    
    print(f"\n🎉 Frame extraction complete!")
    print(f"📁 Individual frames: actual_frame_XX.png, predicted_frame_XX.png")
    if args.grid:
        print(f"📊 Comparison grid: horizon_{args.frames}_comparison_grid.png")

if __name__ == "__main__":
    main()
