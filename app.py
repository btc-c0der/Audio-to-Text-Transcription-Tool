#!/usr/bin/env python3
"""
Gradio App for HuggingFace Spaces Deployment
Main entry point for the web interface
"""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Set environment for HuggingFace Spaces
os.environ.setdefault('TRANSFORMERS_CACHE', '/tmp/transformers_cache')
os.environ.setdefault('HF_HOME', '/tmp/hf_home')

from ui.gradio_app import create_gradio_interface

def main():
    """Main entry point for Gradio app"""
    app = create_gradio_interface()
    
    # Launch with appropriate settings for HuggingFace Spaces
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        quiet=False
    )

if __name__ == "__main__":
    main()