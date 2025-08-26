# Audio-to-Text Transcription Tool

A comprehensive Python tool for real-time and batch audio transcription with multiple speech recognition engines, including local HuggingFace Transformers support for CPU-based deployment.

## Features

### Core Functionality
- **Real-time microphone audio capture** with configurable settings
- **Multiple transcription engines**: OpenAI Whisper, HuggingFace Transformers, Google Speech Recognition, Azure Speech Services
- **Voice activity detection** for automatic start/stop recording
- **Audio preprocessing** with noise reduction, normalization, and silence trimming
- **Multiple output formats**: TXT, JSON, SRT, VTT, CSV
- **Batch processing** for existing audio files

### Advanced Features
- **Gradio Web Interface** for easy deployment on HuggingFace Spaces
- **Local HuggingFace Transformers** support for CPU deployment
- **Environment variable support** for secure API key management
- **Knowledge base** with tutorials and library documentation
- **Configurable audio settings** (sample rate, chunk size, channels)
- **Cross-platform support** (Windows, macOS, Linux)
- **Rich CLI interface** with progress indicators
- **Streaming transcription** with real-time updates
- **Export options** including clipboard integration

## Installation

### Prerequisites
- Python 3.8 or higher
- Audio input device (microphone)

### Install Dependencies
```bash
pip install -r requirements.txt

# Copy environment file and add your API keys
cp .env.example .env
# Edit .env with your API keys (optional)
```

### Platform-specific Setup

#### macOS
```bash
# Install PortAudio for PyAudio
brew install portaudio
pip install pyaudio
```

#### Ubuntu/Debian
```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio
```

#### Windows
```bash
# PyAudio should install directly
pip install pyaudio
```

## Quick Start

### 🌐 Web Interface (Gradio)
```bash
# Launch web interface
python app.py
# Open http://localhost:7860 in your browser
```

### 🖥️ Command Line Interface

#### 1. Test Installation
```bash
python main.py test --engine whisper
```

#### 2. List Audio Devices
```bash
python main.py devices
```

#### 3. Real-time Transcription
```bash
# Using Whisper (default)
python main.py realtime

# Using HuggingFace Transformers (local CPU)
python main.py realtime --engine transformers

# With specific language
python main.py realtime --language es --device 1
```

#### 4. Batch File Processing
```bash
# Single file
python main.py batch audio_file.wav

# Multiple files with custom output
python main.py batch *.wav --output-dir ./transcripts --format json
```

### 🚀 HuggingFace Spaces Deployment
1. Create a new Gradio Space on [HuggingFace](https://huggingface.co/spaces)
2. Upload all project files
3. Set environment variables in Space settings
4. Your app will be live at `https://huggingface.co/spaces/USERNAME/SPACE_NAME`

## Configuration

### Default Configuration
The tool uses `config/default_config.json` for default settings. You can create custom configurations:

```json
{
  "audio": {
    "sample_rate": 16000,
    "chunk_size": 1024,
    "channels": 1,
    "format": "int16"
  },
  "transcription": {
    "engine": "transformers",
    "language": "auto",
    "model_size": "base"
  },
  "engines": {
    "transformers": {
      "model_name": "openai/whisper-base",
      "device": "cpu",
      "torch_dtype": "float32"
    }
  }
}
```

### Engine-specific Configuration

#### HuggingFace Transformers (Recommended for CPU)
```json
{
  "engines": {
    "transformers": {
      "model_name": "openai/whisper-base",
      "device": "cpu",
      "torch_dtype": "float32"
    }
  }
}
```

#### OpenAI Whisper
```json
{
  "engines": {
    "whisper": {
      "model_size": "base",
      "device": "cpu"
    }
  }
}
```

#### Google Speech Recognition
```json
{
  "engines": {
    "google": {
      "api_key": "your-api-key",
      "language": "en-US"
    }
  }
}
```

#### Azure Speech Services
```json
{
  "engines": {
    "azure": {
      "subscription_key": "your-subscription-key",
      "region": "eastus",
      "language": "en-US"
    }
  }
}
```

## Usage Examples

### Command Line Interface

#### Real-time Transcription
```bash
# Basic real-time transcription
python main.py realtime

# With specific engine and language
python main.py realtime --engine transformers --language en

# Using specific audio device
python main.py realtime --device 2
```

#### Batch Processing
```bash
# Process single file
python main.py batch recording.wav

# Process multiple files
python main.py batch *.mp3 --format srt --output-dir subtitles/

# Custom configuration
python main.py --config custom_config.json batch audio_files/
```

#### Device Management
```bash
# List available audio devices
python main.py devices

# Test transcription engine
python main.py test --engine whisper
```

### Python API Usage

```python
from config.settings import ConfigManager
from ui.cli import AudioTranscriber

# Initialize transcriber
config = ConfigManager('config/default_config.json')
transcriber = AudioTranscriber()

# Real-time transcription
transcriber.transcribe_realtime()

# File transcription
transcriber.transcribe_file('audio.wav')
```

## Supported Formats

### Input Audio Formats
- WAV, MP3, FLAC, M4A, OGG, WMA, AAC

### Output Formats
- **TXT**: Plain text transcription
- **JSON**: Structured data with metadata
- **SRT**: SubRip subtitle format
- **VTT**: WebVTT subtitle format
- **CSV**: Comma-separated values for batch processing

## Performance Optimization

### For CPU-based Deployment
1. **Use HuggingFace Transformers engine** for better CPU performance
2. **Choose smaller models** (base vs large) for faster processing
3. **Adjust chunk size** based on available memory
4. **Enable voice activity detection** to reduce processing load

### Model Recommendations
- **Development/Testing**: `openai/whisper-tiny` or `openai/whisper-base`
- **Production**: `openai/whisper-small` or `openai/whisper-medium`
- **High Accuracy**: `openai/whisper-large-v3` (requires more resources)

## Troubleshooting

### Common Issues

#### PyAudio Installation Issues
```bash
# macOS
brew install portaudio
pip install pyaudio

# Ubuntu/Debian
sudo apt-get install portaudio19-dev
pip install pyaudio

# Windows - use pre-compiled wheel
pip install pipwin
pipwin install pyaudio
```

#### Microphone Access Issues
- **macOS**: Grant microphone permissions in System Preferences > Security & Privacy
- **Linux**: Check ALSA/PulseAudio configuration
- **Windows**: Check Windows privacy settings for microphone access

#### Model Loading Issues
```bash
# Clear HuggingFace cache
rm -rf ~/.cache/huggingface/

# Reinstall transformers
pip uninstall transformers torch
pip install transformers torch
```

### Performance Issues
1. **Reduce model size** for faster processing
2. **Increase chunk size** for better throughput
3. **Disable audio preprocessing** if not needed
4. **Use local engines** (Whisper/Transformers) to avoid network latency

## Development

### Project Structure
```
audio_transcriber/
├── main.py                 # Entry point
├── config/
│   ├── settings.py         # Configuration management
│   └── default_config.json # Default settings
├── audio/
│   ├── capture.py          # Audio capture
│   ├── processing.py       # Audio preprocessing
│   └── vad.py             # Voice activity detection
├── transcription/
│   ├── base_engine.py      # Base engine class
│   ├── whisper_engine.py   # OpenAI Whisper
│   ├── transformers_engine.py # HuggingFace Transformers
│   ├── google_engine.py    # Google Speech Recognition
│   └── azure_engine.py     # Azure Speech Services
├── output/
│   ├── formatters.py       # Output formatters
│   └── exporters.py        # Export utilities
├── ui/
│   └── cli.py              # Command-line interface
└── utils/
    ├── logger.py           # Logging utilities
    └── helpers.py          # Helper functions
```

### Adding New Engines
1. Create new engine class inheriting from `BaseTranscriptionEngine`
2. Implement required methods: `initialize()`, `transcribe()`, `transcribe_streaming()`
3. Add engine configuration to default config
4. Register engine in CLI interface

## License

This project is open source and available under the MIT License.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review existing GitHub issues
3. Create a new issue with detailed information about your problem