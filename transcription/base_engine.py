from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import numpy as np

class TranscriptionResult:
    def __init__(self, text: str, confidence: float = 1.0, 
                 language: Optional[str] = None, segments: Optional[List[Dict]] = None):
        self.text = text
        self.confidence = confidence
        self.language = language
        self.segments = segments or []

class BaseTranscriptionEngine(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.is_initialized = False
    
    @abstractmethod
    def initialize(self) -> None:
        """Initialize the transcription engine"""
        pass
    
    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        """Transcribe audio to text"""
        pass
    
    @abstractmethod
    def transcribe_streaming(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        """Transcribe audio chunk for streaming (optional)"""
        pass
    
    def supports_streaming(self) -> bool:
        """Check if engine supports streaming transcription"""
        return False
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages"""
        return ["en"]
    
    def cleanup(self) -> None:
        """Cleanup resources"""
        pass