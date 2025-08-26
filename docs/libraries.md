# 📚 Python Libraries Guide

## 🤖 AI & Machine Learning

### Transformers
```python
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, pipeline
```
- **Purpose**: HuggingFace library for transformer models
- **Usage**: Local CPU-based speech recognition
- **Models**: OpenAI Whisper variants (tiny, base, small, medium, large)
- **Advantages**: No API calls, privacy-focused, optimized for CPU

### PyTorch
```python
import torch
```
- **Purpose**: Deep learning framework
- **Usage**: Model inference and tensor operations
- **CPU Optimization**: Uses float32 for better CPU performance
- **Memory**: Efficient memory management for large models

### OpenAI Whisper
```python
import whisper
```
- **Purpose**: State-of-the-art speech recognition
- **Models**: 6 model sizes from 39MB to 1550MB
- **Languages**: 99+ languages supported
- **Accuracy**: Industry-leading transcription quality

## 🎵 Audio Processing

### LibROSA
```python
import librosa
```
- **Purpose**: Audio analysis and feature extraction
- **Key Features**:
  - Audio loading and resampling
  - Spectral analysis
  - Feature extraction (MFCC, spectrograms)
  - Audio effects and transformations

### PyAudio
```python
import pyaudio
```
- **Purpose**: Real-time audio I/O
- **Features**:
  - Microphone capture
  - Audio streaming
  - Device enumeration
  - Cross-platform support

### WebRTC VAD
```python
import webrtcvad
```
- **Purpose**: Voice Activity Detection
- **Features**:
  - Distinguishes speech from silence
  - Multiple aggressiveness levels
  - Optimized for real-time processing
  - Used in Google Chrome

### NumPy & SciPy
```python
import numpy as np
from scipy import signal
```
- **NumPy**: Numerical computing for audio arrays
- **SciPy**: Signal processing and filtering
- **Audio Processing**: Bandpass filters, normalization, noise reduction

## 🌐 Cloud Services

### Google Speech Recognition
```python
import speech_recognition as sr
```
- **Purpose**: Google Speech-to-Text API wrapper
- **Features**:
  - 125+ languages
  - Real-time streaming
  - High accuracy
  - Requires API key

### Azure Cognitive Services
```python
import azure.cognitiveservices.speech as speechsdk
```
- **Purpose**: Microsoft Azure Speech Services
- **Features**:
  - Real-time transcription
  - Custom models
  - Speaker recognition
  - Multiple output formats

## 🖥️ User Interface

### Gradio
```python
import gradio as gr
```
- **Purpose**: Web UI for ML models
- **Features**:
  - Audio input/output components
  - File upload/download
  - Real-time updates
  - HuggingFace Spaces integration

### Rich
```python
from rich.console import Console
from rich.progress import Progress
```
- **Purpose**: Rich text and beautiful formatting
- **Features**:
  - Colored terminal output
  - Progress bars
  - Tables and panels
  - Syntax highlighting

### Click
```python
import click
```
- **Purpose**: Command-line interface creation
- **Features**:
  - Argument parsing
  - Option validation
  - Help generation
  - Command grouping

## ⚙️ Configuration & Utilities

### Python-dotenv
```python
from dotenv import load_dotenv
```
- **Purpose**: Environment variable management
- **Features**:
  - Load .env files
  - Environment variable parsing
  - Configuration management
  - Security best practices

### PyYAML
```python
import yaml
```
- **Purpose**: YAML configuration file support
- **Features**:
  - Human-readable config files
  - Complex data structures
  - Comments support
  - Cross-language compatibility

## 🔧 Installation Tips

### Platform-specific Setup

#### macOS
```bash
brew install portaudio
pip install pyaudio
```

#### Ubuntu/Debian
```bash
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio
```

#### Windows
```bash
pip install pipwin
pipwin install pyaudio
```

### Model Caching
```python
# HuggingFace models cache
export TRANSFORMERS_CACHE=/path/to/cache
export HF_HOME=/path/to/hf_home

# Whisper models cache
export WHISPER_CACHE_DIR=/path/to/whisper_cache
```

### Memory Optimization
```python
# For CPU deployment
torch.set_num_threads(4)  # Limit CPU threads
torch.set_grad_enabled(False)  # Disable gradients for inference
```