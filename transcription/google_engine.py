import speech_recognition as sr
import numpy as np
import io
import wave
from typing import Dict, Any, Optional, List
from .base_engine import BaseTranscriptionEngine, TranscriptionResult
from utils.logger import setup_logger

logger = setup_logger(__name__)

class GoogleEngine(BaseTranscriptionEngine):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.recognizer = sr.Recognizer()
        self.api_key = config.get('api_key')
        self.language = config.get('language', 'en-US')
    
    def initialize(self) -> None:
        self.is_initialized = True
        logger.info("Google Speech Recognition engine initialized")
    
    def _numpy_to_wav_bytes(self, audio: np.ndarray, sample_rate: int) -> bytes:
        """Convert numpy array to WAV bytes"""
        # Ensure audio is int16
        if audio.dtype != np.int16:
            if audio.dtype == np.float32 or audio.dtype == np.float64:
                audio = (audio * 32767).astype(np.int16)
            else:
                audio = audio.astype(np.int16)
        
        # Create WAV file in memory
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio.tobytes())
        
        wav_buffer.seek(0)
        return wav_buffer.read()
    
    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult:
        if not self.is_initialized:
            self.initialize()
        
        try:
            # Convert numpy array to WAV bytes
            wav_data = self._numpy_to_wav_bytes(audio, sample_rate)
            
            # Create AudioData object
            audio_data = sr.AudioData(wav_data, sample_rate, 2)  # 2 bytes per sample (16-bit)
            
            # Transcribe using Google Speech Recognition
            if self.api_key:
                text = self.recognizer.recognize_google_cloud(
                    audio_data, 
                    credentials_json=self.api_key,
                    language=self.language
                )
            else:
                text = self.recognizer.recognize_google(
                    audio_data,
                    language=self.language
                )
            
            return TranscriptionResult(
                text=text.strip(),
                confidence=1.0,  # Google API doesn't return confidence in free tier
                language=self.language
            )
        
        except sr.UnknownValueError:
            logger.debug("Google Speech Recognition could not understand audio")
            return TranscriptionResult(text="", confidence=0.0)
        except sr.RequestError as e:
            logger.error(f"Google Speech Recognition request failed: {e}")
            return TranscriptionResult(text="", confidence=0.0)
        except Exception as e:
            logger.error(f"Google transcription failed: {e}")
            return TranscriptionResult(text="", confidence=0.0)
    
    def transcribe_streaming(self, audio_chunk: np.ndarray, sample_rate: int = 16000) -> Optional[str]:
        # Google Speech Recognition doesn't support true streaming in the free API
        result = self.transcribe(audio_chunk, sample_rate)
        return result.text if result.confidence > 0 else None
    
    def supports_streaming(self) -> bool:
        return False
    
    def get_supported_languages(self) -> List[str]:
        return [
            "af-ZA", "am-ET", "hy-AM", "az-AZ", "id-ID", "ms-MY", "bn-BD", "bn-IN",
            "ca-ES", "cs-CZ", "da-DK", "de-DE", "en-AU", "en-CA", "en-GH", "en-GB",
            "en-IN", "en-IE", "en-KE", "en-NZ", "en-NG", "en-PH", "en-SG", "en-ZA",
            "en-TZ", "en-US", "es-AR", "es-BO", "es-CL", "es-CO", "es-CR", "es-EC",
            "es-SV", "es-ES", "es-US", "es-GT", "es-HN", "es-MX", "es-NI", "es-PA",
            "es-PY", "es-PE", "es-PR", "es-DO", "es-UY", "es-VE", "eu-ES", "fil-PH",
            "fr-CA", "fr-FR", "gl-ES", "ka-GE", "gu-IN", "hr-HR", "zu-ZA", "is-IS",
            "it-IT", "jv-ID", "kn-IN", "km-KH", "lo-LA", "lv-LV", "lt-LT", "hu-HU",
            "ml-IN", "mr-IN", "nl-NL", "ne-NP", "nb-NO", "pl-PL", "pt-BR", "pt-PT",
            "ro-RO", "si-LK", "sk-SK", "sl-SI", "su-ID", "sw-TZ", "sw-KE", "fi-FI",
            "sv-SE", "ta-IN", "ta-SG", "ta-LK", "ta-MY", "te-IN", "vi-VN", "tr-TR",
            "ur-PK", "ur-IN", "el-GR", "bg-BG", "ru-RU", "sr-RS", "uk-UA", "he-IL",
            "ar-IL", "ar-JO", "ar-AE", "ar-BH", "ar-DZ", "ar-SA", "ar-IQ", "ar-KW",
            "ar-MA", "ar-TN", "ar-OM", "ar-PS", "ar-QA", "ar-LB", "ar-EG", "fa-IR",
            "hi-IN", "th-TH", "ko-KR", "zh-TW", "yue-Hant-HK", "ja-JP", "zh-HK", "zh"
        ]