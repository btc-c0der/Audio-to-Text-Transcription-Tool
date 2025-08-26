#!/usr/bin/env python3
"""
Example usage of the Audio Transcriber tool
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import ConfigManager
from ui.cli import AudioTranscriber
from utils.logger import setup_logger

logger = setup_logger(__name__)

def example_realtime_transcription():
    """Example of real-time transcription"""
    print("=== Real-time Transcription Example ===")
    
    # Create custom config
    config = ConfigManager()
    config.set('transcription.engine', 'transformers')  # Use local transformers
    config.set('engines.transformers.model_name', 'openai/whisper-base')
    config.set('engines.transformers.device', 'cpu')
    
    # Initialize transcriber
    transcriber = AudioTranscriber()
    
    print("Starting real-time transcription (press Ctrl+C to stop)...")
    try:
        transcriber.transcribe_realtime()
    except KeyboardInterrupt:
        print("Transcription stopped by user")

def example_file_transcription():
    """Example of file transcription"""
    print("=== File Transcription Example ===")
    
    # Create a sample audio file path (you'll need to provide an actual file)
    audio_file = "sample_audio.wav"  # Replace with actual file path
    
    if not os.path.exists(audio_file):
        print(f"Audio file {audio_file} not found. Please provide a valid audio file.")
        return
    
    # Initialize transcriber with transformers engine
    config = ConfigManager()
    config.set('transcription.engine', 'transformers')
    config.set('output.format', 'json')
    
    transcriber = AudioTranscriber()
    
    print(f"Transcribing file: {audio_file}")
    transcriber.transcribe_file(audio_file)

def main():
    """Main example runner"""
    examples = {
        '1': ('Real-time Transcription', example_realtime_transcription),
        '2': ('File Transcription', example_file_transcription)
    }
    
    print("Audio Transcriber Examples")
    print("=" * 30)
    
    for key, (name, _) in examples.items():
        print(f"{key}. {name}")
    
    print("\nEnter example number (1-2) or 'q' to quit:")
    
    while True:
        choice = input("> ").strip().lower()
        
        if choice == 'q':
            break
        elif choice in examples:
            name, func = examples[choice]
            print(f"\nRunning: {name}")
            print("-" * 40)
            try:
                func()
            except Exception as e:
                print(f"Error running example: {e}")
            print("-" * 40)
            print("\nEnter another example number or 'q' to quit:")
        else:
            print("Invalid choice. Please enter 1-2 or 'q'.")

if __name__ == '__main__':
    main()