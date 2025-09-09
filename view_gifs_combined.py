#!/usr/bin/env python3
"""
Script to create a combined side-by-side GIF from actual and predicted world model GIFs.
This allows simultaneous viewing of both GIFs for easy comparison.
"""

import os
import sys
from PIL import Image, ImageDraw, ImageFont
import argparse

def combine_gifs_side_by_side(actual_path, predicted_path, output_path, title="World Model Comparison"):
    """
    Combine two GIFs side by side with labels for easy comparison.
    
    Args:
        actual_path: Path to the actual environment GIF
        predicted_path: Path to the predicted environment GIF  
        output_path: Path for the combined output GIF
        title: Title to display at the top
    """
    
    # Open both GIFs
    actual_gif = Image.open(actual_path)
    predicted_gif = Image.open(predicted_path)
    
    # Get dimensions
    actual_frames = []
    predicted_frames = []
    
    # Extract all frames from actual GIF
    try:
        while True:
            actual_frames.append(actual_gif.copy())
            actual_gif.seek(actual_gif.tell() + 1)
    except EOFError:
        pass
    
    # Extract all frames from predicted GIF
    try:
        while True:
            predicted_frames.append(predicted_gif.copy())
            predicted_gif.seek(predicted_gif.tell() + 1)
    except EOFError:
        pass
    
    # Get dimensions of first frames
    actual_width, actual_height = actual_frames[0].size
    predicted_width, predicted_height = predicted_frames[0].size
    
    # Calculate combined dimensions
    max_height = max(actual_height, predicted_height)
    combined_width = actual_width + predicted_width + 40  # 40px gap
    title_height = 60
    label_height = 30
    total_height = max_height + title_height + label_height + 20
    
    # Determine number of frames (use minimum)
    num_frames = min(len(actual_frames), len(predicted_frames))
    
    combined_frames = []
    
    for i in range(num_frames):
        # Create new frame
        combined_frame = Image.new('RGB', (combined_width, total_height), color='white')
        draw = ImageDraw.Draw(combined_frame)
        
        # Try to load a font, fallback to default if not available
        try:
            title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
            label_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        except:
            try:
                title_font = ImageFont.load_default()
                label_font = ImageFont.load_default()
            except:
                title_font = None
                label_font = None
        
        # Draw title
        if title_font:
            title_bbox = draw.textbbox((0, 0), title, font=title_font)
            title_x = (combined_width - (title_bbox[2] - title_bbox[0])) // 2
            draw.text((title_x, 10), title, fill='black', font=title_font)
        
        # Draw labels
        if label_font:
            # Actual label
            actual_label = "🎯 Actual Environment"
            actual_bbox = draw.textbbox((0, 0), actual_label, font=label_font)
            actual_x = (actual_width - (actual_bbox[2] - actual_bbox[0])) // 2
            draw.text((actual_x, title_height), actual_label, fill='green', font=label_font)
            
            # Predicted label
            predicted_label = "🤖 World Model Prediction"
            predicted_bbox = draw.textbbox((0, 0), predicted_label, font=label_font)
            predicted_x = actual_width + 40 + (predicted_width - (predicted_bbox[2] - predicted_bbox[0])) // 2
            draw.text((predicted_x, title_height), predicted_label, fill='blue', font=label_font)
        
        # Paste actual frame
        actual_y = title_height + label_height + 10
        combined_frame.paste(actual_frames[i], (0, actual_y))
        
        # Paste predicted frame
        predicted_x = actual_width + 40
        combined_frame.paste(predicted_frames[i], (predicted_x, actual_y))
        
        # Draw a separator line
        draw.line([(actual_width + 20, actual_y), (actual_width + 20, actual_y + max_height)], 
                  fill='gray', width=2)
        
        # Add frame number
        frame_text = f"Frame {i+1}/{num_frames}"
        if label_font:
            frame_bbox = draw.textbbox((0, 0), frame_text, font=label_font)
            frame_x = combined_width - (frame_bbox[2] - frame_bbox[0]) - 10
            draw.text((frame_x, total_height - 25), frame_text, fill='gray', font=label_font)
        
        combined_frames.append(combined_frame)
    
    # Save combined GIF
    if combined_frames:
        # Get duration from original GIF (default to 100ms if not available)
        try:
            duration = actual_gif.info.get('duration', 100)
        except:
            duration = 100
            
        combined_frames[0].save(
            output_path,
            save_all=True,
            append_images=combined_frames[1:],
            duration=duration,
            loop=0
        )
        print(f"✅ Combined GIF saved to: {output_path}")
        print(f"📊 Combined {num_frames} frames from both GIFs")
        print(f"📏 Output dimensions: {combined_width}x{total_height}")
    else:
        print("❌ Error: No frames to combine")

def main():
    parser = argparse.ArgumentParser(description='Combine two GIFs side by side for comparison')
    parser.add_argument('--actual', default='random_world_model_episode_0_actual.gif',
                      help='Path to actual environment GIF')
    parser.add_argument('--predicted', default='random_world_model_episode_0_predicted.gif',
                      help='Path to predicted environment GIF')
    parser.add_argument('--output', default='combined_world_model_comparison.gif',
                      help='Output path for combined GIF')
    parser.add_argument('--title', default='World Model Comparison - Episode 0',
                      help='Title for the combined GIF')
    
    args = parser.parse_args()
    
    # Check if input files exist
    if not os.path.exists(args.actual):
        print(f"❌ Error: Actual GIF not found: {args.actual}")
        sys.exit(1)
        
    if not os.path.exists(args.predicted):
        print(f"❌ Error: Predicted GIF not found: {args.predicted}")
        sys.exit(1)
    
    print(f"🎬 Combining GIFs...")
    print(f"   Actual: {args.actual}")
    print(f"   Predicted: {args.predicted}")
    print(f"   Output: {args.output}")
    
    try:
        combine_gifs_side_by_side(args.actual, args.predicted, args.output, args.title)
        print(f"\n🎉 Success! Open {args.output} to view both GIFs simultaneously.")
    except Exception as e:
        print(f"❌ Error combining GIFs: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
