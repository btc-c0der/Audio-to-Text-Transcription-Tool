import click
import time
import threading
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.live import Live
from rich.panel import Panel

from config.settings import ConfigManager
from audio.capture import AudioCapture
from audio.processing import AudioProcessor
from audio.vad import VoiceActivityDetector
from transcription.whisper_engine import WhisperEngine
from transcription.transformers_engine import TransformersEngine
from transcription.google_engine import GoogleEngine
from transcription.azure_engine import AzureEngine
from output.exporters import FileExporter, ClipboardExporter, ConsoleExporter
from utils.logger import setup_logger

logger = setup_logger(__name__)
console = Console()

class AudioTranscriber:
    def __init__(self, config_path: Optional[str] = None):
        self.config = ConfigManager(config_path)
        self.audio_capture = None
        self.audio_processor = None
        self.vad = None
        self.transcription_engine = None
        self.file_exporter = None
        self.is_running = False
        
        self._initialize_components()
    
    def _initialize_components(self):
        # Initialize audio components
        audio_config = self.config.get('audio', {})
        self.audio_capture = AudioCapture(
            sample_rate=audio_config.get('sample_rate', 16000),
            chunk_size=audio_config.get('chunk_size', 1024),
            channels=audio_config.get('channels', 1),
            format_type=audio_config.get('format', 'int16'),
            device_index=audio_config.get('device_index')
        )
        
        self.audio_processor = AudioProcessor(audio_config.get('sample_rate', 16000))
        
        # Initialize VAD if enabled
        processing_config = self.config.get('processing', {})
        if processing_config.get('vad_enabled', True):
            self.vad = VoiceActivityDetector(
                sample_rate=audio_config.get('sample_rate', 16000),
                aggressiveness=processing_config.get('vad_aggressiveness', 2)
            )
        
        # Initialize transcription engine
        self._initialize_transcription_engine()
        
        # Initialize file exporter
        output_config = self.config.get('output', {})
        self.file_exporter = FileExporter(output_config.get('output_dir', './output'))
    
    def _initialize_transcription_engine(self):
        engine_name = self.config.get('transcription.engine', 'whisper')
        engine_config = self.config.get(f'engines.{engine_name}', {})
        
        engines = {
            'whisper': WhisperEngine,
            'transformers': TransformersEngine,
            'google': GoogleEngine,
            'azure': AzureEngine
        }
        
        if engine_name not in engines:
            raise ValueError(f"Unknown transcription engine: {engine_name}")
        
        self.transcription_engine = engines[engine_name](engine_config)
        
        with console.status(f"Initializing {engine_name} engine..."):
            self.transcription_engine.initialize()
    
    def list_audio_devices(self):
        devices = self.audio_capture.list_devices()
        console.print("\n[bold]Available Audio Devices:[/bold]")
        for device in devices:
            console.print(f"  {device['index']}: {device['name']} "
                         f"({device['channels']} channels, {device['sample_rate']} Hz)")
    
    def transcribe_realtime(self):
        console.print("[bold green]Starting real-time transcription...[/bold green]")
        console.print("Press Ctrl+C to stop")
        
        self.is_running = True
        self.audio_capture.start_recording()
        
        try:
            audio_buffer = []
            last_transcription_time = time.time()
            transcription_interval = 2.0  # Transcribe every 2 seconds
            
            with Live(Panel("Listening...", title="Real-time Transcription"), refresh_per_second=4) as live:
                for audio_chunk in self.audio_capture.get_audio_stream():
                    if not self.is_running:
                        break
                    
                    # Check for voice activity
                    if self.vad and not self.vad.is_speech(audio_chunk):
                        continue
                    
                    audio_buffer.extend(audio_chunk)
                    
                    # Transcribe periodically
                    current_time = time.time()
                    if current_time - last_transcription_time >= transcription_interval and audio_buffer:
                        # Process audio
                        audio_array = self.audio_processor.process_audio(
                            audio_buffer,
                            normalize=self.config.get('processing.normalize_audio', True),
                            noise_reduction=self.config.get('processing.noise_reduction', True),
                            trim=self.config.get('processing.trim_silence', True)
                        )
                        
                        # Transcribe
                        result = self.transcription_engine.transcribe(audio_array)
                        
                        if result.text.strip():
                            live.update(Panel(result.text, title="Real-time Transcription"))
                            
                            # Export if configured
                            if self.config.get('output.save_to_file', False):
                                self.file_exporter.export_result(result, 
                                    self.config.get('output.format', 'txt'))
                        
                        audio_buffer = []
                        last_transcription_time = current_time
        
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopping transcription...[/yellow]")
        finally:
            self.is_running = False
            self.audio_capture.stop_recording()
    
    def transcribe_file(self, file_path: str):
        import librosa
        
        console.print(f"[bold]Transcribing file: {file_path}[/bold]")
        
        try:
            # Load audio file
            audio, sample_rate = librosa.load(file_path, sr=None)
            
            # Process audio
            processed_audio = self.audio_processor.process_audio(
                audio,
                normalize=self.config.get('processing.normalize_audio', True),
                noise_reduction=self.config.get('processing.noise_reduction', True),
                trim=self.config.get('processing.trim_silence', True)
            )
            
            # Transcribe
            with console.status("Transcribing..."):
                result = self.transcription_engine.transcribe(processed_audio, sample_rate)
            
            # Display result
            ConsoleExporter.print_result(result)
            
            # Export result
            output_format = self.config.get('output.format', 'txt')
            output_file = self.file_exporter.export_result(result, output_format)
            console.print(f"[green]Transcription saved to: {output_file}[/green]")
            
            # Copy to clipboard if requested
            if self.config.get('output.copy_to_clipboard', False):
                ClipboardExporter.copy_to_clipboard(result.text)
        
        except Exception as e:
            console.print(f"[red]Error transcribing file: {e}[/red]")
            logger.error(f"File transcription failed: {e}")

@click.group()
@click.option('--config', '-c', help='Configuration file path')
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.pass_context
def cli(ctx, config, verbose):
    """Audio-to-Text Transcription Tool"""
    ctx.ensure_object(dict)
    ctx.obj['config'] = config
    ctx.obj['verbose'] = verbose
    
    if verbose:
        logger.setLevel('DEBUG')

@cli.command()
@click.option('--engine', '-e', type=click.Choice(['whisper', 'transformers', 'google', 'azure']), 
              help='Transcription engine to use')
@click.option('--language', '-l', help='Language code (e.g., en, es, fr)')
@click.option('--device', '-d', type=int, help='Audio device index')
@click.pass_context
def realtime(ctx, engine, language, device):
    """Start real-time transcription from microphone"""
    transcriber = AudioTranscriber(ctx.obj['config'])
    
    # Override config with CLI options
    if engine:
        transcriber.config.set('transcription.engine', engine)
        transcriber._initialize_transcription_engine()
    if language:
        transcriber.config.set('transcription.language', language)
    if device is not None:
        transcriber.config.set('audio.device_index', device)
        transcriber._initialize_components()
    
    transcriber.transcribe_realtime()

@cli.command()
@click.argument('files', nargs=-1, type=click.Path(exists=True))
@click.option('--output-dir', '-o', help='Output directory')
@click.option('--format', '-f', type=click.Choice(['txt', 'json', 'srt', 'vtt']), 
              default='txt', help='Output format')
@click.pass_context
def batch(ctx, files, output_dir, format):
    """Transcribe audio files in batch"""
    if not files:
        console.print("[red]No files specified[/red]")
        return
    
    transcriber = AudioTranscriber(ctx.obj['config'])
    
    if output_dir:
        transcriber.config.set('output.output_dir', output_dir)
        transcriber.file_exporter = FileExporter(output_dir)
    
    transcriber.config.set('output.format', format)
    
    for file_path in files:
        transcriber.transcribe_file(file_path)

@cli.command()
@click.pass_context
def devices(ctx):
    """List available audio devices"""
    transcriber = AudioTranscriber(ctx.obj['config'])
    transcriber.list_audio_devices()

@cli.command()
@click.option('--engine', type=click.Choice(['whisper', 'transformers', 'google', 'azure']))
@click.pass_context
def test(ctx, engine):
    """Test transcription engine"""
    transcriber = AudioTranscriber(ctx.obj['config'])
    
    if engine:
        transcriber.config.set('transcription.engine', engine)
        transcriber._initialize_transcription_engine()
    
    console.print(f"[green]Testing {transcriber.config.get('transcription.engine')} engine...[/green]")
    
    # Create a simple test audio (sine wave)
    import numpy as np
    sample_rate = 16000
    duration = 1.0
    frequency = 440  # A4 note
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    test_audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    try:
        result = transcriber.transcription_engine.transcribe(test_audio, sample_rate)
        console.print(f"[green]Engine test successful![/green]")
        console.print(f"Result: {result.text or 'No text detected (expected for sine wave)'}")
    except Exception as e:
        console.print(f"[red]Engine test failed: {e}[/red]")

if __name__ == '__main__':
    cli()