import whisper
import numpy as np
from typing import Dict, Any, Optional, List
from .base_engine import BaseTranscriptionEngine, TranscriptionResult
from utils.logger import setup_logger

logger = setup_logger(__name__)

class WhisperEngine(BaseTranscriptionEngine):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model = None
        self.model_size = config.get('model_size', 'base')
        self.device = config.get('device', 'cpu')
        self.language = config.get('language', None)
    
    def initialize(self) -> None:
        try:
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size, device=self.device)
            self.is_initialized = True
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        if not self.is_initialized:
            self.initialize()
        
        try:
            # Whisper expects float32 audio normalized to [-1, 1]
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / np.max(np.abs(audio))
            
            # Resample if necessary (Whisper expects 16kHz)
            if sample_rate != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            
            # Transcribe
            result = self.model.transcribe(
                audio,
                language=self.language,
                task="transcribe",
                verbose=False
            )
            
            # Extract segments with timestamps
            segments = []
            if 'segments' in result:
                for seg in result['segments']:
                    segments.append({
                        'start': seg.get('start', 0),
                        'end': seg.get('end', 0),
                        'text': seg.get('text', ''),
                        'confidence': seg.get('avg_logprob', 0)
                    })
            
            return TranscriptionResult(
                text=result['text'].strip(),
                confidence=1.0,  # Whisper doesn't provide confidence scores directly
                language=result.get('language'),
                segments=segments
            )
        
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return TranscriptionResult(text="", confidence=0.0)
    
    def transcribe_streaming(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        # Whisper doesn't support true streaming, but we can transcribe chunks
        result = self.transcribe(audio_chunk, sample_rate)
        return result.text if result.confidence > 0 else None
    
    def get_supported_languages(self) -> List[str]:
        return [
            "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl",
            "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro",
            "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy",
            "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu",
            "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km",
            "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo",
            "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg",
            "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"
        ]