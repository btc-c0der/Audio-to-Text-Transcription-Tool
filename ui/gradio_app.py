import gradio as gr
import numpy as np
import tempfile
import os
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import ConfigManager
from audio.processing import AudioProcessor
from output.formatters import OutputFormatter
from utils.logger import setup_logger

logger = setup_logger(__name__)

class GradioTranscriber:
    def __init__(self):
        self.config = ConfigManager()
        self.engines = {}
        self.audio_processor = AudioProcessor()
        
    def get_engine(self, engine_name: str):
        if engine_name not in self.engines:
            engine_config = self.config.get(f'engines.{engine_name}', {})
            
            try:
                if engine_name == 'transformers':
                    from transcription.transformers_engine import TransformersEngine
                    self.engines[engine_name] = TransformersEngine(engine_config)
                elif engine_name == 'whisper':
                    from transcription.whisper_engine import WhisperEngine
                    self.engines[engine_name] = WhisperEngine(engine_config)
                elif engine_name == 'google':
                    from transcription.google_engine import GoogleEngine
                    self.engines[engine_name] = GoogleEngine(engine_config)
                else:
                    raise ValueError(f"Unknown engine: {engine_name}")
                
                self.engines[engine_name].initialize()
            except ImportError as e:
                raise ImportError(f"Engine {engine_name} requires additional dependencies: {e}")
        
        return self.engines[engine_name]
    
    def transcribe_audio(self, audio_file, engine_name, output_format, enable_preprocessing):
        try:
            if audio_file is None:
                return "Please upload an audio file", "", ""
            
            # Load audio
            import librosa
            audio, sample_rate = librosa.load(audio_file, sr=16000)
            
            # Preprocess if enabled
            if enable_preprocessing:
                audio = self.audio_processor.process_audio(
                    audio, normalize=True, noise_reduction=True, trim=True
                )
            
            # Get transcription engine
            engine = self.get_engine(engine_name)
            
            # Transcribe
            result = engine.transcribe(audio, sample_rate)
            
            if not result.text.strip():
                return "No speech detected in the audio file", "", ""
            
            # Format output
            metadata = {"engine": engine_name, "sample_rate": sample_rate}
            
            if output_format == "txt":
                formatted_output = OutputFormatter.format_txt(result, metadata)
            elif output_format == "json":
                formatted_output = OutputFormatter.format_json(result, metadata)
            elif output_format == "srt":
                formatted_output = OutputFormatter.format_srt(result, metadata)
            elif output_format == "vtt":
                formatted_output = OutputFormatter.format_vtt(result, metadata)
            else:
                formatted_output = result.text
            
            # Create download file
            with tempfile.NamedTemporaryFile(mode='w', suffix=f'.{output_format}', delete=False) as f:
                f.write(formatted_output)
                download_path = f.name
            
            return result.text, formatted_output, download_path
            
        except ImportError as e:
            logger.error(f"Missing dependencies: {e}")
            return f"Missing dependencies for {engine_name} engine. Please install: pip install torch transformers", "", ""
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return f"Error: {str(e)}", "", ""

def create_gradio_interface():
    transcriber = GradioTranscriber()
    
    # Custom CSS
    css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .main-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .feature-box {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    """
    
    with gr.Blocks(css=css, title="Audio Transcription Tool") as app:
        gr.HTML("""
        <div class="main-header">
            <h1>🎤 Audio-to-Text Transcription Tool</h1>
            <p>Upload audio files and get accurate transcriptions using state-of-the-art AI models</p>
        </div>
        """)
        
        with gr.Tab("🎯 Transcribe Audio"):
            with gr.Row():
                with gr.Column(scale=1):
                    audio_input = gr.Audio(
                        label="Upload Audio File",
                        type="filepath",
                        sources=["upload", "microphone"]
                    )
                    
                    engine_choice = gr.Dropdown(
                        choices=["whisper", "transformers", "google"],
                        value="whisper",
                        label="Transcription Engine",
                        info="Choose the AI model for transcription"
                    )
                    
                    output_format = gr.Dropdown(
                        choices=["txt", "json", "srt", "vtt"],
                        value="txt",
                        label="Output Format",
                        info="Select the format for the transcription output"
                    )
                    
                    enable_preprocessing = gr.Checkbox(
                        label="Enable Audio Preprocessing",
                        value=True,
                        info="Apply noise reduction and normalization"
                    )
                    
                    transcribe_btn = gr.Button("🚀 Transcribe", variant="primary")
                
                with gr.Column(scale=2):
                    transcription_output = gr.Textbox(
                        label="Transcription Result",
                        lines=8,
                        placeholder="Transcription will appear here..."
                    )
                    
                    formatted_output = gr.Code(
                        label="Formatted Output",
                        language="text",
                        lines=6
                    )
                    
                    download_file = gr.File(
                        label="Download Transcription",
                        visible=True
                    )
        
        with gr.Tab("📚 Knowledge Base"):
            gr.HTML("""
            <div class="feature-box">
                <h2>🔧 Transcription Engines</h2>
                <h3>HuggingFace Transformers (Recommended)</h3>
                <ul>
                    <li><strong>Local Processing:</strong> Runs entirely on CPU, no API calls needed</li>
                    <li><strong>Privacy:</strong> Your audio never leaves the server</li>
                    <li><strong>Models:</strong> Uses OpenAI Whisper models via Transformers library</li>
                    <li><strong>Performance:</strong> Optimized for CPU deployment on HuggingFace Spaces</li>
                </ul>
                
                <h3>OpenAI Whisper</h3>
                <ul>
                    <li><strong>Direct Implementation:</strong> Uses the original Whisper library</li>
                    <li><strong>Model Sizes:</strong> tiny, base, small, medium, large</li>
                    <li><strong>Languages:</strong> Supports 99+ languages</li>
                    <li><strong>Accuracy:</strong> State-of-the-art speech recognition</li>
                </ul>
                
                <h3>Google Speech Recognition</h3>
                <ul>
                    <li><strong>Cloud-based:</strong> Requires internet connection and API key</li>
                    <li><strong>Real-time:</strong> Fast processing with streaming support</li>
                    <li><strong>Languages:</strong> 125+ languages and variants</li>
                    <li><strong>Setup:</strong> Requires GOOGLE_API_KEY environment variable</li>
                </ul>
            </div>
            
            <div class="feature-box">
                <h2>🎵 Audio Processing Features</h2>
                <h3>Voice Activity Detection (VAD)</h3>
                <ul>
                    <li><strong>WebRTC VAD:</strong> Detects speech vs silence in audio</li>
                    <li><strong>Energy-based fallback:</strong> Works with any sample rate</li>
                    <li><strong>Automatic segmentation:</strong> Splits audio into speech segments</li>
                </ul>
                
                <h3>Audio Preprocessing</h3>
                <ul>
                    <li><strong>Noise Reduction:</strong> Spectral subtraction to remove background noise</li>
                    <li><strong>Normalization:</strong> Adjusts audio levels for optimal recognition</li>
                    <li><strong>Silence Trimming:</strong> Removes leading/trailing silence</li>
                    <li><strong>Bandpass Filtering:</strong> Focuses on speech frequencies (300-3400 Hz)</li>
                </ul>
            </div>
            
            <div class="feature-box">
                <h2>📄 Output Formats</h2>
                <h3>Text (TXT)</h3>
                <ul>
                    <li><strong>Simple:</strong> Plain text transcription</li>
                    <li><strong>Metadata:</strong> Includes confidence and language info</li>
                </ul>
                
                <h3>JSON</h3>
                <ul>
                    <li><strong>Structured:</strong> Machine-readable format</li>
                    <li><strong>Segments:</strong> Includes timestamps and confidence scores</li>
                    <li><strong>Metadata:</strong> Complete transcription information</li>
                </ul>
                
                <h3>Subtitles (SRT/VTT)</h3>
                <ul>
                    <li><strong>SRT:</strong> SubRip format for video subtitles</li>
                    <li><strong>VTT:</strong> WebVTT format for web video</li>
                    <li><strong>Timestamps:</strong> Precise timing for each segment</li>
                </ul>
            </div>
            """)
        
        with gr.Tab("🛠️ Python Libraries Used"):
            gr.HTML("""
            <div class="feature-box">
                <h2>🤖 AI & Machine Learning</h2>
                <ul>
                    <li><strong>transformers:</strong> HuggingFace library for transformer models</li>
                    <li><strong>torch:</strong> PyTorch deep learning framework</li>
                    <li><strong>openai-whisper:</strong> OpenAI's speech recognition model</li>
                    <li><strong>SpeechRecognition:</strong> Wrapper for various speech APIs</li>
                </ul>
                
                <h2>🎵 Audio Processing</h2>
                <ul>
                    <li><strong>pyaudio:</strong> Real-time audio I/O</li>
                    <li><strong>librosa:</strong> Audio analysis and feature extraction</li>
                    <li><strong>numpy:</strong> Numerical computing for audio arrays</li>
                    <li><strong>scipy:</strong> Signal processing and filtering</li>
                    <li><strong>webrtcvad:</strong> Voice activity detection</li>
                    <li><strong>pydub:</strong> Audio file manipulation</li>
                </ul>
                
                <h2>🌐 Cloud Services</h2>
                <ul>
                    <li><strong>azure-cognitiveservices-speech:</strong> Azure Speech Services</li>
                    <li><strong>google-cloud-speech:</strong> Google Speech-to-Text API</li>
                </ul>
                
                <h2>🖥️ User Interface</h2>
                <ul>
                    <li><strong>gradio:</strong> Web UI for machine learning models</li>
                    <li><strong>click:</strong> Command-line interface creation</li>
                    <li><strong>rich:</strong> Rich text and beautiful formatting</li>
                </ul>
                
                <h2>⚙️ Configuration & Utilities</h2>
                <ul>
                    <li><strong>python-dotenv:</strong> Environment variable management</li>
                    <li><strong>pyyaml:</strong> YAML configuration file support</li>
                    <li><strong>pathlib:</strong> Object-oriented filesystem paths</li>
                </ul>
            </div>
            """)
        
        with gr.Tab("🚀 Deployment Guide"):
            gr.HTML("""
            <div class="feature-box">
                <h2>🤗 HuggingFace Spaces Deployment</h2>
                <h3>1. Create a New Space</h3>
                <ul>
                    <li>Go to <a href="https://huggingface.co/spaces" target="_blank">HuggingFace Spaces</a></li>
                    <li>Click "Create new Space"</li>
                    <li>Choose "Gradio" as the SDK</li>
                    <li>Select appropriate hardware (CPU is sufficient)</li>
                </ul>
                
                <h3>2. Upload Files</h3>
                <ul>
                    <li>Upload all project files to your Space repository</li>
                    <li>Ensure <code>app.py</code> is in the root directory</li>
                    <li>Include <code>requirements.txt</code> with all dependencies</li>
                </ul>
                
                <h3>3. Environment Variables</h3>
                <ul>
                    <li>Go to Space Settings → Repository secrets</li>
                    <li>Add <code>GOOGLE_API_KEY</code> if using Google Speech</li>
                    <li>Add <code>AZURE_SUBSCRIPTION_KEY</code> if using Azure</li>
                </ul>
                
                <h3>4. Hardware Requirements</h3>
                <ul>
                    <li><strong>CPU Basic:</strong> Sufficient for small models (whisper-tiny, whisper-base)</li>
                    <li><strong>CPU Upgrade:</strong> Better for medium models</li>
                    <li><strong>GPU:</strong> Recommended for large models and faster processing</li>
                </ul>
            </div>
            
            <div class="feature-box">
                <h2>🔧 Local Development</h2>
                <h3>Setup</h3>
                <pre><code>git clone your-repo
cd audio-transcription-tool
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
python app.py</code></pre>
                
                <h3>Environment Variables</h3>
                <ul>
                    <li><code>GOOGLE_API_KEY</code>: Google Speech Recognition API key</li>
                    <li><code>AZURE_SUBSCRIPTION_KEY</code>: Azure Speech Services key</li>
                    <li><code>AZURE_REGION</code>: Azure service region</li>
                </ul>
            </div>
            """)
        
        # Event handlers
        transcribe_btn.click(
            fn=transcriber.transcribe_audio,
            inputs=[audio_input, engine_choice, output_format, enable_preprocessing],
            outputs=[transcription_output, formatted_output, download_file]
        )
    
    return app

if __name__ == "__main__":
    app = create_gradio_interface()
    app.launch()