import torch
import numpy as np
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, pipeline
from typing import Dict, Any, Optional, List
from .base_engine import BaseTranscriptionEngine, TranscriptionResult
from utils.logger import setup_logger

logger = setup_logger(__name__)

class TransformersEngine(BaseTranscriptionEngine):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get('model_name', 'openai/whisper-base')
        self.device = config.get('device', 'cpu')
        self.torch_dtype = getattr(torch, config.get('torch_dtype', 'float32'))
        self.processor = None
        self.model = None
        self.pipe = None
    
    def initialize(self) -> None:
        try:
            logger.info(f"Loading Transformers model: {self.model_name}")
            
            # Load processor and model
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_name,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True
            )
            self.model.to(self.device)
            
            # Create pipeline for easier inference
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                max_new_tokens=128,
                chunk_length_s=30,
                batch_size=16,
                return_timestamps=True,
                torch_dtype=self.torch_dtype,
                device=self.device,
            )
            
            self.is_initialized = True
            logger.info("Transformers model loaded successfully")
        
        except Exception as e:
            logger.error(f"Failed to load Transformers model: {e}")
            raise
    
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        if not self.is_initialized:
            self.initialize()
        
        try:
            # Ensure audio is float32 and normalized
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / np.max(np.abs(audio))
            
            # Resample if necessary (most models expect 16kHz)
            if sample_rate != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            
            # Transcribe using pipeline
            result = self.pipe(audio, generate_kwargs={"language": "english"})
            
            # Extract text and segments
            text = result.get('text', '').strip()
            segments = []
            
            if 'chunks' in result:
                for chunk in result['chunks']:
                    segments.append({
                        'start': chunk.get('timestamp', [0, 0])[0],
                        'end': chunk.get('timestamp', [0, 0])[1],
                        'text': chunk.get('text', ''),
                        'confidence': 1.0  # Transformers doesn't provide confidence directly
                    })
            
            return TranscriptionResult(
                text=text,
                confidence=1.0,
                language="en",  # Could be detected from model output
                segments=segments
            )
        
        except Exception as e:
            logger.error(f"Transformers transcription failed: {e}")
            return TranscriptionResult(text="", confidence=0.0)
    
    def transcribe_streaming(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        # Use the regular transcribe method for chunks
        result = self.transcribe(audio_chunk, sample_rate)
        return result.text if result.confidence > 0 else None
    
    def get_supported_languages(self) -> List[str]:
        # This depends on the specific model, returning common Whisper languages
        return [
            "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl",
            "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro",
            "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy"
        ]
    
    def cleanup(self) -> None:
        if self.model is not None:
            del self.model
        if self.processor is not None:
            del self.processor
        if self.pipe is not None:
            del self.pipe
        
        # Clear CUDA cache if using GPU
        if torch.cuda.is_available():
            torch.cuda.empty_cache()